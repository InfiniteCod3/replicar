//! The whole conversion: decode, update ticks, contact alignment, simulation, annotation, and rows.

mod plays;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use glam::{Mat3A, Quat};
use replicar_format::header::{FORMAT_VERSION, Header, PadInfo, PlayerInfo, SegmentInfo};
use replicar_format::record::{
    Ball, BallContact, Body, BoostPickup, Car, CarInternals, Controls, Event, Frame, Future, Game,
    StatEvent, State, Updates,
};
use replicar_format::resimulation::Resimulation;
use replicar_format::{
    AirControlSource, CarStatus, ClockPhase, GroundControlSource, Group, Period, PlayerIndex,
    RecordBatch, RowRate, Team, WriteOptions,
};
use rocketsim::{ArenaState, BallState, CarControls, CarState, PhysState};
use sha2::{Digest, Sha256};

use crate::annotate::scoreboard::{Decider, Scoreboard, reconstruct};
use crate::annotate::segments::{Segment, SegmentEnd, SegmentFrame, segment_frames, segments};
use crate::annotate::stats::{counters, goal_attribution, stat_events};
use crate::annotate::updates::UpdateTracker;
use crate::annotate::{Annotations, Annotator, ball_intervals};
use crate::decode::{
    ActorId, DemolitionReport, NetworkEvent, NetworkFrame, NetworkReplay, PlayerKey,
};
use crate::diagnostics_columns::{DiagnosticsRow, diagnostics_columns, frame_errors};
use crate::infer::recorded::{RecordedInference, Recorder};
use crate::infer::{FittedInference, Inference, InferenceOptions};
use crate::refine::{
    Changes, Presses, Refined, Seen, Workspace, place_changes, place_presses, place_updates,
};
use crate::resimulate::{from_group, to_group};
use crate::simulate::{
    HoldSource, SimPlayer, SimulatedFrame, Simulation, SimulationOptions, TickRecord,
};
use crate::update_ticks::{UpdateTicks, Withheld};
use crate::{Error, Meshes};

macro_rules! mk {
    (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { Self { $($f: $v,)* $(..$r)? } };
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}
macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

/// How a replay is converted.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub simulation: SimulationOptions,
    pub inference: InferenceOptions,
    pub update_ticks: bool,
    pub align_contacts: bool,
}

impl Default for Config {
    fn default() -> Self {
        mk!(Self => simulation = Default::default(); inference = Default::default();
            update_ticks = true; align_contacts = true)
    }
}

/// A converted replay: header, rows, resimulation group, and lazy column builders.
#[derive(Debug, Clone)]
pub struct Conversion {
    pub header: Header,
    pub frames: Vec<Frame>,
    pub resimulation: Resimulation,
    pub rows: RowRate,
    network: Arc<NetworkReplay>,
    players: Vec<SimPlayer>,
    diagnostics: Vec<DiagnosticsRow>,
}

impl Conversion {
    pub fn network_columns(&self) -> Result<RecordBatch, Error> {
        Ok(crate::network_columns::network_columns(
            &self.network,
            &self.players,
        )?)
    }

    pub fn diagnostics_columns(&self) -> Result<RecordBatch, Error> {
        Ok(diagnostics_columns(&self.diagnostics)?)
    }

    pub fn write(&self, path: &Path, options: &WriteOptions) -> Result<(), Error> {
        if !has_rows(self.rows, options.rows) {
            return Err(Error::RowsNotBuilt {
                built: self.rows,
                asked: options.rows,
            });
        }
        let g = |grp, f: fn(&Self) -> Result<RecordBatch, Error>| {
            options.groups.contains(&grp).then(|| f(self)).transpose()
        };
        let (net, diag) = (
            g(Group::Network, Self::network_columns)?,
            g(Group::Diagnostics, Self::diagnostics_columns)?,
        );
        let content = mk!(replicar_format::Content =>
            frames = &self.frames; resimulation = Some(&self.resimulation);
            network = net.as_ref(); diagnostics = diag.as_ref()
        );
        replicar_format::write(path, &self.header, &content, options)?;
        Ok(())
    }
}

fn platform() -> String {
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

fn has_rows(built: RowRate, asked: RowRate) -> bool {
    match (built, asked) {
        (_, RowRate::Frames) => true,
        (RowRate::Ticks(h), RowRate::Ticks(w)) => w.is_multiple_of(h.max(1)),
        (RowRate::Frames, RowRate::Ticks(_)) => false,
    }
}

/// Converts replays with one configuration.
pub struct Converter<'m> {
    meshes: &'m Meshes,
    config: Config,
    rows: RowRate,
    workers: usize,
}

impl<'m> Converter<'m> {
    #[must_use]
    pub fn new(meshes: &'m Meshes, config: Config) -> Self {
        Self {
            meshes,
            config,
            rows: RowRate::Ticks(1),
            workers: std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(6),
        }
    }

    #[must_use]
    pub fn with_rows(mut self, rows: RowRate) -> Self {
        self.rows = rows;
        self
    }

    // Folder conversion already parallelizes across files with a fixed job limit.
    pub(crate) fn serial(mut self) -> Self {
        self.workers = 1;
        self
    }

    pub fn convert(&self, bytes: &[u8]) -> Result<Conversion, Error> {
        let network = crate::decode::decode(&crate::parse(bytes)?)?;
        let mut c = self.convert_network(network)?;
        c.header.replay_sha256 = format!("{:x}", Sha256::digest(bytes));
        Ok(c)
    }

    pub fn convert_to_file(
        &self,
        bytes: &[u8],
        path: &Path,
        options: &WriteOptions,
    ) -> Result<(), Error> {
        self.convert(bytes)?.write(path, options)
    }

    pub fn convert_network(&self, network: NetworkReplay) -> Result<Conversion, Error> {
        self.convert_network_with(network, |_| {})
    }

    pub fn convert_network_with(
        &self,
        network: NetworkReplay,
        on_frame: impl FnMut(&SimulatedFrame),
    ) -> Result<Conversion, Error> {
        let (net, cfg) = (Arc::new(network), &self.config);
        let wh = Withheld(cfg.simulation.withheld.as_deref());
        let mut alignment = None;
        let mut ticks = cfg
            .update_ticks
            .then(|| crate::update_ticks::infer(&net, cfg.simulation.loadout_hitboxes, wh));
        if let Some(f) = &ticks
            && !f.lag_free
        {
            ticks = Some(crate::bridge::bridge_runs(
                &net,
                f,
                self.meshes,
                cfg.inference,
                &cfg.simulation,
            )?);
        }
        if cfg.align_contacts
            && let Some(f) = &ticks
        {
            let (al, sum) =
                crate::align::align_contacts(&net, f, self.meshes, cfg.inference, &cfg.simulation)?;
            (ticks, alignment) = (Some(al), Some(sum));
        }
        let mut fitted = FittedInference::new(&net, ticks.as_ref(), cfg.inference, wh);
        let mut rec = Recorder::new(&mut fitted);
        let mut conv = run(&net, ticks.as_ref(), &mut rec, self, cfg, on_frame)?;
        conv.resimulation = to_group(ticks.as_ref(), &rec.into_recording());
        conv.header.diagnostics = serde_json::json!({
            "decode": net.diagnostics,
            "update_ticks": ticks.as_ref().map(|t| serde_json::json!({
                "lag_free": t.lag_free, "ball_car_offset": t.ball_car_offset,
                "bridged_hits": t.bridged_hits
            })),
            "contact_alignment": alignment,
            "simulation": conv.header.diagnostics["simulation"].take(),
            "inference": fitted.diagnostics,
        });
        Ok(conv)
    }

    pub fn resimulate(&self, bytes: &[u8], file: &Path) -> Result<Conversion, Error> {
        let cols = [
            "resim_update_ticks",
            "resim_car_update_ticks",
            "resim_choices",
        ];
        let (header, batch) = replicar_format::read(file, Some(&cols))?;
        let sha = format!("{:x}", Sha256::digest(bytes));
        macro_rules! bail {
            ($c:expr; $m:expr) => {
                if $c {
                    return Err(Error::Resimulation($m));
                }
            };
        }
        let (plat, known) = (platform(), |v: &str| !v.is_empty() && v != "unknown");
        bail!(
            header.replay_sha256 != sha;
            format!("the file is of replay {}, not {sha}", header.replay_sha256)
        );
        bail!(
            !header.platform.is_empty() && header.platform != plat;
            format!(
                "the file was simulated on {}, this is {plat}: their maths libraries differ in \
                 the last bit, so the states cannot be reproduced exactly \
                 (convert the replay again here)",
                header.platform
            )
        );
        bail!(
            known(&header.rocketsim_version)
                && known(crate::ROCKETSIM_VERSION)
                && header.rocketsim_version != crate::ROCKETSIM_VERSION;
            format!(
                "the file was simulated with RocketSim {}, this build has {}",
                header.rocketsim_version,
                crate::ROCKETSIM_VERSION
            )
        );
        let cfg: Config = serde_json::from_value(header.configuration.clone())
            .map_err(|e| Error::Resimulation(format!("the file's configuration: {e}")))?;
        let group = replicar_format::resimulation::read(&batch)?;
        let net = Arc::new(crate::decode::decode(&crate::parse(bytes)?)?);
        let (ticks, rec) = from_group(&group, net.frames.len(), cfg.update_ticks)?;
        let mut conv = run(
            &net,
            ticks.as_ref(),
            &mut RecordedInference::new(&rec),
            self,
            &cfg,
            |_| {},
        )?;
        bail!(
            conv.header.state_sha256 != header.state_sha256;
            "the resimulated states differ from the file's: another build or platform".to_owned()
        );
        conv.header.replay_sha256 = sha;
        conv.header.diagnostics = header.diagnostics;
        conv.resimulation = group;
        Ok(conv)
    }
}

#[derive(Default)]
struct Refinement {
    updates: Refined,
    presses: Presses,
    changes: Changes,
    contact: crate::contact_refine::ContactRefined,
    trajectory: crate::traj_refine::TrajRefined,
}

impl Refinement {
    fn include(&mut self, part: Self) {
        macro_rules! add {
            ($group:ident, $($field:ident),+) => {
                $(self.$group.$field += part.$group.$field;)+
            };
        }
        add!(updates, updates, movable, searched, moved);
        add!(presses, presses, moved, crowded, unlike);
        add!(changes, searched, moved);
        add!(
            contact,
            updates_moved,
            presses_moved,
            changes_moved,
            analog_fitted
        );
        add!(
            trajectory,
            switches_moved,
            windows_checked,
            windows_optimized,
            intervals_edited,
            internals_propagated,
            scene_checked,
            scene_switches,
            scene_edited
        );
    }

    fn log(&self) {
        if std::env::var_os("REPLICAR_REFINE_LOG").is_some() {
            eprintln!(
                "REFINE {:?} {:?} {:?} {:?} {:?}",
                self.updates, self.presses, self.changes, self.contact, self.trajectory
            );
        }
    }
}

fn refine_frames(fr: &mut [Frame], players: &[SimPlayer]) -> Refinement {
    let env = |k| std::env::var_os(k).is_some();
    let hb: Vec<_> = players.iter().map(|p| p.hitbox).collect();
    let with_p = !env("REPLICAR_NO_PRESSES");
    let (mut sp, mut su, mut sc) = (Seen::new(), Seen::new(), Seen::new());
    let mut ws = Workspace::new(&hb, fr.len());
    let (mut chg, mut prs, mut refd, mut conv) = (
        Changes::default(),
        Presses::default(),
        Refined::default(),
        false,
    );
    for r in 0..if with_p { 3 } else { 1 } {
        let (gb, mut mv) = (ws.ver_gen(), 0usize);
        if with_p {
            let p = place_presses(fr, &hb, &mut sp, &mut ws);
            mv += p.moved;
            if r == 0 {
                prs = p;
            } else {
                prs.moved += p.moved;
            }
        }
        let p = place_updates(fr, &hb, &mut su, &mut ws);
        mv += p.moved;
        if r == 0 {
            refd = p;
        } else {
            refd.moved += p.moved;
        }
        if with_p && !env("REPLICAR_NO_CHANGES") {
            let p = place_changes(fr, &hb, &mut sc, &mut ws);
            mv += p.moved;
            (chg.searched, chg.moved) = (chg.searched.max(p.searched), chg.moved + p.moved);
        }
        if r > 0 && mv == 0 && ws.ver_gen() == gb {
            conv = true;
            break;
        }
    }
    if with_p && !conv {
        prs.moved += place_presses(fr, &hb, &mut sp, &mut ws).moved;
    }
    let teams: Vec<_> = players.iter().map(|p| p.team).collect();
    let cr = if !env("REPLICAR_NO_CONTACT_REFINE") {
        crate::contact_refine::refine_contacts(fr, &hb, &teams)
    } else {
        Default::default()
    };
    let tr = if !env("REPLICAR_NO_TRAJ_REFINE") {
        crate::traj_refine::refine_trajectories(fr, &hb, &teams)
    } else {
        Default::default()
    };
    Refinement {
        updates: refd,
        presses: prs,
        changes: chg,
        contact: cr,
        trajectory: tr,
    }
}

fn run(
    network: &Arc<NetworkReplay>,
    ticks: Option<&UpdateTicks>,
    inference: &mut dyn Inference,
    converter: &Converter<'_>,
    config: &Config,
    on_frame: impl FnMut(&SimulatedFrame),
) -> Result<Conversion, Error> {
    let wh = Withheld(config.simulation.withheld.as_deref());
    let rate = converter.rows;
    let mut rows = Rows::new(network, ticks, wh, rate);
    let sim = plays::simulate(
        converter,
        &mut rows,
        ticks,
        inference,
        config.simulation.clone(),
        on_frame,
    )?;
    let mut fr = rows.frames;
    fill_pings(network, &sim, &mut fr);
    fill_stats(network, &sim, &mut fr);
    let mut hdr = header(network, &sim, rows.last_state.as_ref(), &rows.segments);
    hdr.configuration = serde_json::to_value(config).unwrap_or_default();
    hdr.state_sha256 = state_sha256(&fr);
    hdr.diagnostics = serde_json::json!({ "simulation": sim.diagnostics });
    Ok(mk!(Conversion =>
        header = hdr; frames = fr; resimulation = Resimulation::default(); rows = rate;
        network = Arc::clone(network); players = sim.players; diagnostics = rows.diagnostics
    ))
}

fn state_sha256(frames: &[Frame]) -> String {
    let mut h = Sha256::new();
    let mut add = |b: &Body| {
        for v in b
            .position
            .iter()
            .chain(&b.velocity)
            .chain(&b.angular_velocity)
            .chain(&b.rotation)
        {
            h.update(v.to_bits().to_le_bytes());
        }
    };
    for f in frames.iter().filter(|f| f.frame_row) {
        add(&f.state.ball.body);
        f.state.cars.iter().flatten().for_each(|c| add(&c.body));
    }
    format!("{:x}", h.finalize())
}

struct Rows<'a> {
    network: &'a NetworkReplay,
    annotator: Annotator,
    scoreboard: Vec<Scoreboard>,
    decider: Decider,
    updates: UpdateTracker,
    segments: Vec<Segment>,
    segment_frames: Vec<Option<SegmentFrame>>,
    frames: Vec<Frame>,
    diagnostics: Vec<DiagnosticsRow>,
    last_state: Option<ArenaState>,
    rate: RowRate,
    jump_ticks: crate::holds::JumpTicks,
}

impl<'a> Rows<'a> {
    tblk! {
        fn new(
            network: &'a NetworkReplay, ticks: Option<&UpdateTicks>, wh: Withheld, rate: RowRate,
        ) -> Self {
            let scoreboard = reconstruct(&network.frames);
            let segments = segments(&network.frames, &scoreboard);
            let n = network.frames.len();
            let ivs = ticks.map(|t| ball_intervals(&network.frames, t, wh)).unwrap_or_default();
            mk!(Self =>
                network = network; annotator = Annotator::new(ivs);
                segment_frames = segment_frames(&network.frames, &segments);
                scoreboard = scoreboard; decider = Decider::default();
                updates = UpdateTracker::default(); segments = segments;
                frames = Vec::with_capacity(n); diagnostics = Vec::with_capacity(n);
                last_state = None; rate = rate; jump_ticks = Default::default()
            )
        }
        fn push(&mut self, sim: &SimulatedFrame) {
            let f = sim.index.get();
            let (nf, ann) = (&self.network.frames[f], self.annotator.annotate(sim));
            let errors = frame_errors(&self.network.frames, f, &sim.predictions);
            let diag = mk!(DiagnosticsRow => errors = errors; events = sim.events.clone();
                touches = ann.simulated_touches.clone());
            self.diagnostics.push(diag);
            let sb = self.decider.apply(self.scoreboard[f], &sim.events);
            let up = self.updates.frame(&self.network.frames, nf, sim);
            let seg = self.segment_frames[f];
            let cut = up.car_ticks_since_update.iter()
                .map(|&t| update_tick(sim.replay_tick, t)).collect();
            let mut fu = mk!(Updates =>
                ball_updated = up.ball_updated;
                ball_update_tick = update_tick(sim.replay_tick, up.ball_ticks_since_update);
                ball_ticks_since_update = up.ball_ticks_since_update;
                ball_seconds_since_update = up.ball_seconds_since_update;
                car_update_tick = cut; car_updated = up.car_updated.clone();
                car_ticks_since_update = up.car_ticks_since_update.clone();
                car_seconds_since_update = up.car_seconds_since_update.clone();
                ping_raw = Vec::new()
            );
            let fs = state(sim);
            let fut = seg.map(|s| mk!(Future => segment_end = s.future_segment_end;
                seconds_until_segment_end = s.future_seconds_until_segment_end));
            let app: Vec<Option<u32>> = up.car_applied_tick.iter()
                .map(|t| t.and_then(|t| u32::try_from(t).ok())).collect();
            self.push_ticks(sim, &app, seg.map(|s| s.segment), &fs, &mut fu, fut);
            self.frames.push(mk!(Frame =>
                frame = sim.index; frame_row = true; segment = seg.map(|s| s.segment);
                replay_time = nf.time; sim_tick = sim.state.tick_count;
                replay_tick = u32::try_from(sim.replay_tick).unwrap_or(u32::MAX);
                state = fs; game = game(nf, sim, &sb, ann); updates = fu; future = fut
            ));
            self.last_state = Some(sim.state.clone());
        }
        fn push_ticks(
            &mut self, sim: &SimulatedFrame, applied: &[Option<u32>], segment: Option<u32>,
            fs: &State, fu: &mut Updates, future: Option<Future>,
        ) {
            let Some((first, between)) = sim.ticks.split_first() else { return };
            let frame_time = self.network.frames[sim.index.get()].time;
            let starts = segment.is_some()
                && self.frames.last().is_none_or(|p| p.segment != segment);
            let fseg = if starts { segment } else { self.frames.last().and_then(|p| p.segment) };
            self.jump_ticks.push(fseg, first);
            for r in between { self.jump_ticks.push(segment, r); }
            if !starts && let Some(prev) = self.frames.last_mut()
                && prev.sim_tick == first.sim_tick
            {
                set_controls(&mut prev.state, first);
            }
            let ft = sim.state.tick_count;
            let (pg, pu, pc) = match self.frames.last() {
                Some(p) => (Some(p.game.clone()), Some(p.updates.clone()),
                    Some(p.state.pad_cooldowns.clone())),
                None => (None, None, None),
            };
            let nc = fu.car_updated.len();
            let (mut b_placed, mut c_placed) = (false, vec![false; nc]);
            let keep = |t: u64| matches!(self.rate, RowRate::Ticks(s)
                if t.is_multiple_of(u64::from(s.max(1))));
            let recs = std::iter::once(first)
                .filter(|_| starts && !matches!(self.rate, RowRate::Frames))
                .chain(between.iter().filter(|r| keep(r.sim_tick)));
            for r in recs {
                let to_fr = ft.saturating_sub(r.sim_tick);
                let tick = u32::try_from(sim.replay_tick.saturating_sub(to_fr))
                    .unwrap_or(u32::MAX);
                let el = r.sim_tick.saturating_sub(first.sim_tick) as f32 / 120.0;
                let mut u = mk!(Updates =>
                    car_updated = vec![None; nc]; car_update_tick = vec![None; nc];
                    car_ticks_since_update = vec![None; nc];
                    car_seconds_since_update = vec![None; nc]; ..Updates::default()
                );
                let app = fu.ball_updated && fu.ball_update_tick.is_some_and(|x| x <= tick);
                u.ball_update_tick = if app { fu.ball_update_tick }
                    else { pu.as_ref().and_then(|x| x.ball_update_tick) };
                if app && !b_placed { (u.ball_updated, b_placed) = (true, true); }
                u.ball_ticks_since_update = u.ball_update_tick.map(|x| tick.saturating_sub(x));
                for p in 0..nc {
                    let own = fu.car_update_tick.get(p).copied().flatten();
                    let capp = fu.car_updated[p] == Some(true) && own.is_some_and(|x| x <= tick);
                    u.car_update_tick[p] = if capp { own } else {
                        pu.as_ref().and_then(|x| x.car_update_tick.get(p).copied().flatten())
                    };
                    let shown = fu.car_updated[p] == Some(true)
                        && applied.get(p).copied().flatten().or(own).is_some_and(|x| x <= tick);
                    u.car_updated[p] = fu.car_updated[p].map(|_| shown && !c_placed[p]);
                    c_placed[p] |= shown;
                    u.car_ticks_since_update[p] = u.car_update_tick[p]
                        .map(|x| tick.saturating_sub(x));
                }
                let g = if let Some(p) = &pg {
                    let st = if starts && p.clock_phase == ClockPhase::Countdown {
                        ClockPhase::Kickoff
                    } else { p.clock_phase };
                    mk!(Game => period = p.period; clock_phase = st;
                        seconds_remaining = p.seconds_remaining;
                        overtime_seconds = p.overtime_seconds; scores = p.scores; ..empty_game())
                } else { empty_game() };
                let mut st = tick_state(r, fs);
                if let Some(cds) = &pc {
                    st.pad_cooldowns = cds.iter().map(|c| (c - el).max(0.0)).collect();
                }
                let dt = to_fr as f32 / 120.0;
                let fut = future.map(|f| mk!(Future =>
                    seconds_until_segment_end = f.seconds_until_segment_end + dt; ..f));
                self.frames.push(mk!(Frame =>
                    frame = sim.index; frame_row = false; segment = segment;
                    replay_time = frame_time - dt; replay_tick = tick; sim_tick = r.sim_tick;
                    state = st; game = g; updates = u; future = fut
                ));
            }
            fu.ball_updated &= !b_placed;
            for (upd, pl) in fu.car_updated.iter_mut().zip(c_placed) {
                if pl { *upd = Some(false); }
            }
        }
    }
}

tblk! {
    fn empty_game() -> Game {
        mk!(Game => period = Period::Regulation; clock_phase = ClockPhase::Other;
            seconds_remaining = None; overtime_seconds = None; scores = [None, None];
            events = Vec::new(); stat_events = Vec::new();
            ball_contacts = Vec::new(); boost_pickups = Vec::new())
    }
    fn set_controls(state: &mut State, rec: &TickRecord) {
        for (p, c) in rec.cars.iter().enumerate() {
            if let Some(Some(row)) = state.cars.get_mut(p) {
                row.controls = controls(&c.controls);
                let i = &mut row.internals;
                if !i.is_on_ground && !c.is_on_ground() && !c.has_jumped && !c.has_double_jumped
                    && !c.has_flipped && (i.has_jumped || i.has_double_jumped || i.has_flipped)
                {
                    (i.has_jumped, i.has_double_jumped, i.has_flipped) = (false, false, false);
                    i.air_time_since_jump = 0.0;
                }
            }
            if let Some(src) = rec.control_sources.get(p) {
                if let Some(a) = state.air_controls_source.get_mut(p) { *a = Some(src.0); }
                if let Some(g) = state.ground_controls_source.get_mut(p) { *g = Some(src.1); }
            }
        }
    }
    fn mk_state(
        ball: &BallState, car_status: Vec<CarStatus>, car_status_inferred: Vec<bool>,
        cars: Vec<Option<Car>>,
        srcs: (Vec<Option<AirControlSource>>, Vec<Option<GroundControlSource>>),
        pad_cooldowns: Vec<f32>,
    ) -> State {
        mk!(State =>
            ball = mk!(Ball => body = body(&ball.phys);
                ticks_since_kickoff = ball.tick_count_since_kickoff);
            car_status = car_status; car_status_inferred = car_status_inferred; cars = cars;
            air_controls_source = srcs.0; ground_controls_source = srcs.1;
            pad_cooldowns = pad_cooldowns)
    }
    fn tick_state(rec: &TickRecord, fs: &State) -> State {
        let (status, inf): (Vec<_>, Vec<_>) = rec.cars.iter().enumerate().map(|(p, c)| {
            let fstat = fs.car_status.get(p).copied().unwrap_or(CarStatus::Active);
            let s = if c.is_demoed { CarStatus::Demolished }
                else if fstat == CarStatus::Spawning { CarStatus::Spawning }
                else { CarStatus::Active };
            (s, s == fstat && fs.car_status_inferred.get(p).copied().unwrap_or(false))
        }).unzip();
        let srcs = rec.control_sources.iter().map(|s| (Some(s.0), Some(s.1))).unzip();
        let cars = rec.cars.iter().map(|c| Some(car(c))).collect();
        mk_state(&rec.ball, status, inf, cars, srcs, fs.pad_cooldowns.clone())
    }
    fn state(sim: &SimulatedFrame) -> State {
        let has = |l: &[PlayerIndex], p: usize| l.iter().any(|q| q.get() == p);
        let (status, inf): (Vec<_>, Vec<_>) = sim.state.cars.iter().enumerate().map(|(p, (_, c))| {
            let wreck = sim.wrecks_held.iter().find(|(q, _)| q.get() == p);
            if has(&sim.spawning, p) { (CarStatus::Spawning, true) }
            else if let Some((_, src)) = wreck {
                (CarStatus::Demolished, *src == HoldSource::Inferred)
            }
            else if c.is_demoed { (CarStatus::Demolished, false) }
            else { (CarStatus::Active, false) }
        }).unzip();
        let srcs = (0..sim.state.cars.len()).map(|p| {
            let s = sim.control_sources.get(p); (s.map(|x| x.0), s.map(|x| x.1))
        }).unzip();
        let pads = sim.state.boost_pads.iter().map(|(_, pad)| pad.cooldown).collect();
        let cars = sim.state.cars.iter().map(|(_, c)| Some(car(c))).collect();
        mk_state(&sim.state.ball, status, inf, cars, srcs, pads)
    }
    fn update_tick(rt: u64, since: Option<u32>) -> Option<u32> {
        since.and_then(|t| u32::try_from(rt.checked_sub(u64::from(t))?).ok())
    }
    fn quat(r: Mat3A) -> [f32; 4] {
        let q = Quat::from_mat3a(&r).normalize();
        (if q.w < 0.0 { -q } else { q }).to_array()
    }
}

pub(crate) fn body(phys: &PhysState) -> Body {
    mk!(Body =>
        position = phys.pos.to_array(); velocity = phys.vel.to_array();
        angular_velocity = phys.ang_vel.to_array(); rotation = quat(phys.rot_mat)
    )
}

fn controls(c: &CarControls) -> Controls {
    mk!(Controls =>
        throttle = c.throttle; steer = c.steer; pitch = c.pitch; yaw = c.yaw;
        roll = c.roll; jump = c.jump; boost = c.boost; handbrake = c.handbrake
    )
}

pub(crate) fn car(c: &CarState) -> Car {
    let mut internals = mk!(CarInternals =>
        is_on_ground = c.is_on_ground();
        wheels_with_contact = c.wheels_with_contact().map(|w| w.is_some());
        flip_relative_torque = c.flip_rel_torque.to_array(); handbrake_value = c.handbrake_val;
        world_contact_normal = c.world_contact_normal().map(|n| n.to_array());
        ..CarInternals::default()
    );
    macro_rules! cp { ($($f:ident)*) => { $(internals.$f = c.$f;)* }; }
    cp!(has_jumped has_double_jumped has_flipped jump_ticks flip_time is_flipping is_jumping
        air_time air_time_since_jump time_since_boosted is_boosting boosting_time is_supersonic
        supersonic_grace_timer is_auto_flipping auto_flip_timer auto_flip_torque_scale
        bump_cooldown_timer last_extra_hit_tick is_demoed demo_respawn_timer);
    mk!(Car =>
        body = body(&c.phys); boost = c.boost; controls = controls(&c.controls);
        previous_controls = controls(c.prev_controls()); internals = internals
    )
}

tblk! {
    fn game(nf: &NetworkFrame, sim: &SimulatedFrame, sb: &Scoreboard, ann: Annotations) -> Game {
        let p_of = |c: Option<ActorId>| {
            c.and_then(|c| sim.car_players.iter().find(|(a, _)| *a == c).map(|(_, p)| p.0))
        };
        let events = nf.events.iter().map(|ev| match ev {
            NetworkEvent::GoalScoredOn { team } => mk!(
                Event::Goal => scoring_team = team.opponent().number();
                scorer = None; assister = None
            ),
            NetworkEvent::Demolition { report, attacker_car, victim_car, repeat, .. } => mk!(
                Event::Demolition => attacker = p_of(*attacker_car); victim = p_of(*victim_car);
                repeat = *repeat; goal_explosion = *report == DemolitionReport::GoalExplosion
            ),
            NetworkEvent::FlipReset { car, .. } =>
                mk!(Event::FlipReset => player = p_of(Some(*car))),
        }).collect();
        let ball_contacts = ann.ball_contacts.into_iter().map(|c| mk!(BallContact =>
            replay_tick = c.replay_tick; from_tick = c.tick_from; to_tick = c.tick_to;
            player = c.player.map(|p| p.0); gap = c.gap; velocity_residual = c.velocity_residual
        )).collect();
        let boost_pickups = ann.boost_pickups.into_iter().map(|b| mk!(BoostPickup =>
            pad = b.pad_index.and_then(|i| u16::try_from(i).ok()); is_big = b.is_big;
            player = b.player.map(|p| p.0); verified = b.verified;
            suggested_player = b.suggested_player.map(|p| p.0); replay_tick = b.replay_tick
        )).collect();
        mk!(Game =>
            period = sb.period; clock_phase = sb.clock_phase;
            seconds_remaining = sb.seconds_remaining; overtime_seconds = sb.overtime_seconds;
            scores = nf.team_scores.each_ref().map(|s| s.as_ref().map(|v| v.value));
            events = events; stat_events = Vec::new();
            ball_contacts = ball_contacts; boost_pickups = boost_pickups
        )
    }
    fn fill_stats(network: &NetworkReplay, sim: &Simulation, frames: &mut [Frame]) {
        let idx = |k: &PlayerKey| sim.players.iter().find(|p| &p.key == k).map(|p| p.index.0);
        let (events, goals) = {
            let ev = stat_events(&network.frames);
            let gl = goal_attribution(&network.frames, &ev);
            (ev, gl)
        };
        for row in frames.iter_mut().filter(|r| r.frame_row) {
            let f = row.frame.get();
            row.game.stat_events = events[f].iter().filter_map(|e| Some(mk!(StatEvent =>
                updated_frame = row.frame.0; kind = e.kind;
                player = idx(&e.player)?; total = e.total
            ))).collect();
        }
        for row in frames.iter_mut() {
            let f = row.frame.get();
            for ev in &mut row.game.events {
                if let Event::Goal { scoring_team, scorer, assister } = ev
                    && let Some((s, a)) = Team::from_number(*scoring_team).map(Team::opponent)
                        .and_then(|t| goals.get(&(f, t)))
                {
                    (*scorer, *assister) = (s.as_ref().and_then(idx), a.as_ref().and_then(idx));
                }
            }
        }
    }
    fn final_stats(network: &NetworkReplay, key: &PlayerKey) -> BTreeMap<String, i32> {
        let mut latest: BTreeMap<String, (replicar_format::FrameIndex, i32)> = BTreeMap::new();
        let mut keep = |name: &str, v: &crate::decode::NetworkValue<i32>| {
            let e = latest.entry(name.to_owned()).or_insert((v.frame, v.value));
            if v.frame >= e.0 { *e = (v.frame, v.value); }
        };
        for p in network.frames.iter().flat_map(|f| &f.players).filter(|p| &p.key == key) {
            if let Some(s) = &p.stats.match_score { keep("score", s); }
            for (k, v) in counters(&p.stats) { if let Some(v) = v { keep(k.name(), v); } }
        }
        let mut out: BTreeMap<String, i32> = latest.into_iter().map(|(n, (_, v))| (n, v)).collect();
        for k in &network.header.counted_stats { out.entry(k.name().to_owned()).or_insert(0); }
        out
    }
    fn fill_pings(network: &NetworkReplay, sim: &Simulation, frames: &mut [Frame]) {
        for row in frames.iter_mut() {
            let f = if row.frame_row { row.frame.get() }
                else { row.frame.get().saturating_sub(1) };
            let nf = &network.frames[f];
            row.updates.ping_raw = sim.players.iter().map(|pl| {
                nf.players.iter().find(|p| p.key == pl.key)
                    .and_then(|p| p.ping_raw.as_ref()).map(|v| v.value)
            }).collect();
        }
    }
    fn header(
        net: &NetworkReplay, sim: &Simulation, last_st: Option<&ArenaState>, found: &[Segment],
    ) -> Header {
        let name_of = |k| {
            net.frames.iter().rev().flat_map(|f| &f.players)
                .find(|p| &p.key == k).and_then(|p| p.name.clone())
        };
        let scored = |e: SegmentEnd| found.iter().filter(|s| s.end == e).count() as i32;
        let goals = [scored(SegmentEnd::BlueGoal), scored(SegmentEnd::OrangeGoal)];
        let last = net.frames.last().map_or([None, None], |f| {
            f.team_scores.each_ref().map(|s| s.as_ref().map(|v| v.value))
        });
        let players = sim.players.iter().map(|p| mk!(PlayerInfo =>
            index = p.index.0; key = p.key.0.clone(); name = name_of(&p.key);
            team = p.team.number(); body_product_id = p.body_product_id;
            hitbox = p.hitbox.name().to_owned(); final_stats = final_stats(net, &p.key)
        )).collect();
        let pads = last_st.map_or_else(Vec::new, |s| s.boost_pads.iter().map(|(c, _)| {
            mk!(PadInfo => position = c.pos.to_array(); is_big = c.is_big)
        }).collect());
        let segments = found.iter().map(|s| mk!(SegmentInfo =>
            first_frame = s.first as u32; last_frame = s.last as u32; end = s.end.name().to_owned()
        )).collect();
        mk!(Header =>
            format_version = FORMAT_VERSION; replay_sha256 = String::new();
            replicar_version = env!("CARGO_PKG_VERSION").to_owned();
            rocketsim_version = crate::ROCKETSIM_VERSION.to_owned(); platform = platform();
            groups = Vec::new(); precision = "float32".to_owned(); all_frames = false;
            rows = "frames".to_owned(); tick_step = 1; players = players; pads = pads;
            segments = segments; final_scores = [0, 1].map(|t| last[t].or(Some(goals[t])));
            counted_stats = net.header.counted_stats.iter().map(|k| k.name().to_owned()).collect();
            state_sha256 = String::new(); configuration = serde_json::Value::Null;
            diagnostics = serde_json::Value::Null
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversion_writes_only_rows_it_kept() {
        for (a, b, ok) in [
            (RowRate::Ticks(1), RowRate::Ticks(8), true),
            (RowRate::Ticks(4), RowRate::Ticks(8), true),
            (RowRate::Ticks(8), RowRate::Ticks(4), false),
            (RowRate::Ticks(8), RowRate::Frames, true),
            (RowRate::Frames, RowRate::Ticks(1), false),
        ] {
            assert_eq!(has_rows(a, b), ok);
        }
    }
}
