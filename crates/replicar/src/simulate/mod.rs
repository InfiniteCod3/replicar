//! Simulate: the match in RocketSim between replay updates.

macro_rules! skip_if {
    ($c:expr) => {{
        if $c {
            continue;
        }
    }};
}
macro_rules! brk_if {
    ($c:expr) => {{
        if $c {
            break;
        }
    }};
}
macro_rules! bail_if {
    ($c:expr) => {{
        if $c {
            return;
        }
    }};
    ($c:expr => $r:expr) => {{
        if $c {
            return $r;
        }
    }};
}
macro_rules! when {
    ($c:expr => $e:expr) => {{
        if $c {
            $e;
        }
    }};
}
macro_rules! if_let {
    ($p:pat = $e:expr => $b:expr) => {{
        if let $p = $e {
            $b;
        }
    }};
    ($p:pat = $e:expr, $c:expr => $b:expr) => {{
        if let $p = $e
            && ($c)
        {
            $b;
        }
    }};
}
macro_rules! let_or {
    ($p:pat = $e:expr => $else:expr) => {
        let $p = $e else { $else };
    };
}

mod air_boost;
mod car;
mod pads;
mod players;
mod reports;
mod updates;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::ControlFlow::{Break, Continue};
use std::ops::Range;

use glam::Vec3A;
use replicar_format::{AirControlSource, FrameIndex, GroundControlSource, PlayerIndex};
use rocketsim::{
    Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaState, CarControls, CarState,
    DemoMode, GameMode,
};

pub use players::SimPlayer;
pub(crate) use updates::{dodge_torque, network_controls};

use air_boost::{AirBoostSchedule, AirThrottleSchedule};
use car::CarTrack;
use pads::Pads;
use players::Players;
use updates as u;
use updates::{
    active, air_fwd, cif, dodge_dir, feven, fi, fodd, fresh, fut_car, fvec, off_air, raw_v, rose,
    rquat, set_demo, tb_raw, tick_from,
};

use crate::decode::{ActorId, CarLife, GameState, NetworkCar, NetworkFrame, NetworkReplay};
use crate::infer::{AirSchedule, GroundSchedule, Inference};
use crate::update_ticks::UpdateTicks;
use crate::{Error, Meshes};

const MAX_GAP_TICKS: u64 = 1200;
const LEAD_MIN_SHIFT: i64 = 6;

fn boost_snapshot_offset(ft: i64, shift: i64, start: i64, span: u64) -> Option<u64> {
    bail_if!(shift < LEAD_MIN_SHIFT => None);
    let off = ft - 2 + shift - start;
    (off <= span as i64).then_some(off.max(0) as u64)
}
fn lead_double_jump_delay(shift: i64) -> u64 {
    shift.max(0) as u64
}
fn rule_tick(gap: u64, upd: u64, held_j: bool) -> u64 {
    ((gap / 2).saturating_sub(2).min(upd - 1)).max(u64::from(upd >= 2 && held_j))
}

/// How the simulation runs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SimulationOptions {
    pub seed: u64,
    pub loadout_hitboxes: bool,
    pub simulated_pad_pickups: bool,
    pub simulated_demolitions: bool,
    #[serde(skip)]
    pub withheld: Option<Vec<bool>>,
    #[serde(default = "enabled")]
    pub air_boost_timing: bool,
}

fn enabled() -> bool {
    true
}

impl Default for SimulationOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            loadout_hitboxes: true,
            simulated_pad_pickups: false,
            simulated_demolitions: false,
            withheld: None,
            air_boost_timing: true,
        }
    }
}

/// Why a car is held demolished as a wreck.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldSource {
    Observed,
    Inferred,
}

/// Where an applied update tick came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickSource {
    Chain,
    FrameMedian,
    Default,
    DodgeFit,
}

/// The update tick an update was applied at (`ticks` before its frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedTick {
    pub car: Option<ActorId>,
    pub ticks: u64,
    pub source: TickSource,
}

/// One of RocketSim's events, with its sim tick.
#[derive(Debug, Clone, Copy)]
pub struct SimEvent {
    pub sim_tick: u64,
    pub event: ArenaEvent,
}

/// An input the inference chose for a car, on the replay timeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedInput {
    pub player: PlayerIndex,
    pub replay_tick: u64,
    pub kind: FittedKind,
}

/// What kind of input was chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FittedKind {
    Air {
        span_ticks: u64,
    },
    Jump,
    Dodge {
        pitch: f32,
        yaw: f32,
        cancel: f32,
        activation_frame: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct PendingDodge {
    player: PlayerIndex,
    life: CarLife,
    start_tick: u64,
    end_tick: u64,
    hold_until: Option<u64>,
    pitch: f32,
    yaw: f32,
    cancel: f32,
    base: CarControls,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum EarlyKind {
    Jump,
    DoubleJump,
    Dodge { pitch: f32, yaw: f32 },
}

impl EarlyKind {
    fn from_dir(p: f32, y: f32) -> Self {
        if p == 0.0 && y == 0.0 {
            Self::DoubleJump
        } else {
            Self::Dodge { pitch: p, yaw: y }
        }
    }
    fn dir(self) -> (f32, f32) {
        if let Self::Dodge { pitch, yaw } = self {
            (pitch, yaw)
        } else {
            (0.0, 0.0)
        }
    }
    fn impulse_seen(self, st: &CarState, dv: Vec3A) -> bool {
        match self {
            Self::DoubleJump => dv.dot(st.phys.rot_mat.z_axis) > 200.0,
            Self::Dodge { .. } => dv.with_z(0.0).length() > 250.0,
            Self::Jump => false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EarlyPress {
    player: PlayerIndex,
    life: CarLife,
    kind: EarlyKind,
    tick: u64,
    update_tick: u64,
    applied: bool,
}

#[derive(Debug, Clone, Copy)]
struct DeferredDodge {
    player: PlayerIndex,
    life: CarLife,
    pitch: f32,
    yaw: f32,
    from: u64,
    until: u64,
}

/// A pickup the replay reports in a frame, matched to RocketSim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickupMatch {
    pub pad: ActorId,
    pub pad_index: Option<usize>,
    pub player: Option<PlayerIndex>,
}

/// Simulated state of a body just before an update corrected it.
#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    pub car: Option<ActorId>,
    pub phys: rocketsim::PhysState,
    pub is_on_ground: Option<bool>,
}

/// One stepped tick with each car's controls applied in the next step.
#[derive(Debug, Clone)]
pub struct TickRecord {
    pub sim_tick: u64,
    pub ball: rocketsim::BallState,
    pub cars: Vec<CarState>,
    pub control_sources: Vec<ControlSources>,
}

/// The simulation at one replay frame.
#[derive(Debug, Clone)]
pub struct SimulatedFrame {
    pub index: FrameIndex,
    pub replay_tick: u64,
    pub state: ArenaState,
    pub events: Vec<SimEvent>,
    pub applied_ticks: Vec<AppliedTick>,
    pub sleeping_velocity_zeroed: Vec<Option<ActorId>>,
    pub wrecks_inferred: Vec<ActorId>,
    pub wrecks_held: Vec<(PlayerIndex, HoldSource)>,
    pub spawning: Vec<PlayerIndex>,
    pub car_players: Vec<(ActorId, PlayerIndex)>,
    pub ball_updated: bool,
    pub updated_players: Vec<PlayerIndex>,
    pub fitted: Vec<FittedInput>,
    pub lives: Vec<(PlayerIndex, FrameIndex)>,
    pub pickups: Vec<PickupMatch>,
    pub predictions: Vec<Prediction>,
    pub control_sources: Vec<ControlSources>,
    pub ticks: Vec<TickRecord>,
}

/// Counters recorded during simulation.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct SimDiagnostics {
    pub skipped_replay_ticks: u64,
    pub player_loadout_changes: usize,
    pub unlinked_car_frames: usize,
    pub default_hitbox_players: usize,
    pub active_car_demolition_corrections: usize,
    pub flip_resets_observed: usize,
    pub flip_resets_applied: usize,
    pub flip_resets_inferred: usize,
    pub kickoffs_from_release: usize,
    pub air_boost_switches: usize,
    pub air_throttle_switches: usize,
    pub jump_releases_timed: usize,
    pub air_presses_timed: usize,
    pub sleeping_car_updates: usize,
    pub cars_started_from_spawn_pose: usize,
    pub goal_explosion_demolitions: usize,
    pub wrecks_inferred: usize,
    pub wrecks_after_demolition: usize,
    pub wrecks_released: usize,
    pub sleeping_ball_updates: usize,
    pub shadowed_car_frames: usize,
    pub ball_tick_frames: usize,
    pub car_tick_frames: usize,
    pub dodge_activations: usize,
}

/// Players and counters of a simulation run.
#[derive(Debug, Clone)]
pub struct Simulation {
    pub players: Vec<SimPlayer>,
    pub diagnostics: SimDiagnostics,
}

#[derive(Default)]
struct Holds {
    spawning: BTreeMap<PlayerIndex, CarLife>,
    wrecks: BTreeMap<PlayerIndex, (CarLife, HoldSource)>,
    demolished_until: BTreeMap<PlayerIndex, u64>,
}

struct FrameContext {
    index: FrameIndex,
    replay_tick: u64,
    gap: u64,
    simulated: bool,
    withheld: bool,
    in_play: bool,
    selected: BTreeSet<PlayerIndex>,
    sleeping_velocity_zeroed: Vec<Option<ActorId>>,
    wrecks_inferred: Vec<ActorId>,
    fitted: Vec<(PlayerIndex, u64, FittedKind)>,
    predictions: Vec<Prediction>,
}

/// What last set a car's air and ground controls.
pub type ControlSources = (AirControlSource, GroundControlSource);

fn sources(list: &mut Vec<ControlSources>, slot: usize) -> &mut ControlSources {
    when!(list.len() <= slot => list.resize(slot + 1, (AirControlSource::Unset, GroundControlSource::Network)));
    &mut list[slot]
}

fn recent_jump(fs: &[NetworkFrame], f: usize, c: &NetworkCar, ab: Option<usize>, max: f32) -> bool {
    let ru = u::raw_u8;
    let cnt = |g: usize| {
        cif(&fs[g], c.life).map(|x| {
            (
                ru(&x.inputs.jump_active_raw),
                ru(&x.inputs.double_jump_active_raw),
                ru(&x.inputs.dodge_active_raw),
            )
        })
    };
    let_or!(Some(now) = cnt(f) => return false);
    let (t0, max_s) = (fs[f].time, max / 120.0);
    for g in (1..=f).rev() {
        brk_if!(t0 - fs[g].time > max_s && f - g > 10);
        let ok = cnt(g).is_some_and(|x| {
            let j = x.0.unwrap_or(0);
            (j % 2 == 1 || cnt(g - 1).is_some_and(|b| b.0.unwrap_or(0) != j))
                && ((x.1, x.2) == (now.1, now.2) || ab.is_none_or(|a| a < g))
        });
        bail_if!(ok => true);
    }
    false
}

fn soon_jump(fs: &[NetworkFrame], wh: Option<&[bool]>, f: usize, c: &NetworkCar, max: f32) -> bool {
    let (bj, bd) = (
        raw_v(&c.inputs.jump_active_raw),
        raw_v(&c.inputs.dodge_active_raw),
    );
    let (t0, max_s) = (fs[f].time, max / 120.0);
    fut_car(fs, wh, f, c.life, true, |_, frame, o| {
        bail_if!(frame.time - t0 > max_s => Break(None));
        let (j, d) = (
            raw_v(&o.inputs.jump_active_raw),
            raw_v(&o.inputs.dodge_active_raw),
        );
        if j != bj || (d != bd && d % 2 == 1) {
            Break(Some(true))
        } else {
            Continue(())
        }
    })
    .unwrap_or(false)
}

fn fut_vel(fs: &[NetworkFrame], wh: Option<&[bool]>, f: usize, life: CarLife, mx: i64) -> bool {
    let t0 = f64::from(fs[f].time);
    fut_car(fs, wh, f, life, true, |g, frame, o| {
        if tick_from(frame.time, t0) > mx {
            Break(None)
        } else if fresh(&o.body.linear_velocity, fi(g)).is_some() {
            Break(Some(true))
        } else {
            Continue(())
        }
    })
    .unwrap_or(false)
}

type Nc<'a> = &'a NetworkCar;
type Sw<'a> = [(u64, Nc<'a>)];
type Span = (usize, u64, u64);
type SimTarget<'a> = (u64, Vec3A, Vec3A, CarLife, &'a Sw<'a>, bool);
type BoostUpdate = (u64, CarLife, FrameIndex, f32);
type IntervalPlan<'a> = (Vec<(u64, Nc<'a>)>, Vec<BoostUpdate>);
type EarlyUnchained = (usize, i64, u64, f32);
type KickoffRelease = (u64, Vec<Vec<f32>>, Vec<Vec<EarlyUnchained>>);

fn best_kickoff_before(speeds: &[f32], rel: u64, dt: i64, w: u64, speed: f32) -> Option<u32> {
    let (mut best, mut second) = (None::<(u64, f32)>, f32::INFINITY);
    for before in 0..=w {
        let since = rel as i64 + dt - before as i64;
        skip_if!(since < 1 || since as usize > speeds.len());
        let err = (speeds[since as usize - 1] - speed).abs();
        match best {
            None => best = Some((before, err)),
            Some((_, be)) if err < be => (second, best) = (be, Some((before, err))),
            Some(_) if err < second => second = err,
            _ => {}
        }
    }
    let (bb, be) = best?;
    (be <= 10.0 && (w == 0 || second >= be + 5.0)).then_some(bb as u32)
}

fn probe_speeds(
    p: &mut Arena,
    rel: &[(usize, Nc<'_>)],
    steps: usize,
    evs: &[Vec<(i64, CarControls)>],
) -> Vec<Vec<f32>> {
    let (mut sp, mut idx) = (
        vec![Vec::with_capacity(steps); rel.len()],
        vec![0usize; rel.len()],
    );
    for dt in 0..steps {
        when!(!evs.is_empty() => for (i, &(slot, _)) in rel.iter().enumerate() {
            while idx[i] < evs[i].len() && evs[i][idx[i]].0 <= dt as i64 { p.set_car_controls(slot, evs[i][idx[i]].1); idx[i] += 1; }
        });
        p.step_tick();
        for (i, &(slot, _)) in rel.iter().enumerate() {
            sp[i].push(p.get_car_state(slot).phys.vel.length());
        }
    }
    sp
}

fn pick_release<'b>(
    cands: &[&[Option<(i64, f32)>]],
    max: u64,
    tol: f32,
    sp_f: impl Fn(u64) -> &'b [Vec<f32>],
) -> Option<u64> {
    for targets in cands {
        let used = targets.iter().flatten().count();
        skip_if!(used == 0);
        let cost = |rel: u64| -> f32 {
            targets
                .iter()
                .zip(sp_f(rel))
                .filter_map(|(first, sp)| {
                    let (after, speed) = (*first)?;
                    let since = rel as i64 + after;
                    let sim = if since <= 0 {
                        0.0
                    } else {
                        sp[(since as usize - 1).min(sp.len() - 1)]
                    };
                    Some((sim - speed).abs())
                })
                .sum()
        };
        if_let!(Some(r) = (1..=max).min_by(|&a, &b| cost(a).total_cmp(&cost(b))), cost(r) / used as f32 <= tol => return Some(r));
    }
    None
}

#[derive(Clone, Copy)]
struct PressCtx<'a, 'b> {
    p: PlayerIndex,
    c: &'a NetworkCar,
    prev: &'a NetworkCar,
    f: usize,
    t0: u64,
    span: u64,
    upd: u64,
    rule: u64,
    v: Vec3A,
    st: CarState,
    sw: &'b Sw<'a>,
    ahead: bool,
}

impl<'a, 'b> PressCtx<'a, 'b> {
    fn new(
        p: PlayerIndex,
        (c, prev): (Nc<'a>, Nc<'a>),
        (f, t0, span, upd, rule): (usize, u64, u64, u64, u64),
        (v, st): (Vec3A, CarState),
        (sw, ahead): (&'b Sw<'a>, bool),
    ) -> Self {
        Self {
            p,
            c,
            prev,
            f,
            t0,
            span,
            upd,
            rule,
            v,
            st,
            sw,
            ahead,
        }
    }
}

struct Interval<'a>(u64, u64, Vec<(u64, Nc<'a>)>, usize, Vec<BoostUpdate>, usize);

struct Simulator<'a, 'i> {
    network: &'a NetworkReplay,
    inference: &'i mut dyn Inference,
    ticks: Option<&'a UpdateTicks>,
    options: SimulationOptions,
    arena: Arena,
    players: Players,
    cars: HashMap<CarLife, CarTrack>,
    holds: Holds,
    as_: Vec<AirSchedule>,
    gs: Vec<(PlayerIndex, GroundSchedule)>,
    pend: Vec<PendingDodge>,
    early: Vec<EarlyPress>,
    inf_resets: BTreeSet<usize>,
    ball_resets: BTreeSet<usize>,
    released_early: bool,
    ko_ticks: HashMap<(CarLife, FrameIndex), u32>,
    act_presses: BTreeSet<usize>,
    air_boost: Vec<(u64, usize, bool)>,
    air_throttle: Vec<(u64, usize, f32)>,
    ab: Vec<AirBoostSchedule>,
    at: Vec<AirThrottleSchedule>,
    jump_rel: Vec<(u64, usize)>,
    lead_rel: Vec<(u64, usize)>,
    def: Vec<DeferredDodge>,
    stepped: Vec<TickRecord>,
    ramp_cars: Vec<(usize, &'a NetworkCar)>,
    lead_votes: HashMap<CarLife, (u32, u32)>,
    last_shift: HashMap<CarLife, i64>,
    ramp_offset: i64,
    ramp_frame: usize,
    ctl_src: Vec<ControlSources>,
    pads: Pads,
    diag: SimDiagnostics,
    first_time: f32,
    previous_tick: u64,
    previous_in_play: bool,
    ball_initialized: bool,
}

/// Simulates the replay, calling `on_frame` for each frame in order.
pub fn simulate(
    network: &NetworkReplay,
    ticks: Option<&UpdateTicks>,
    inference: &mut dyn Inference,
    meshes: &Meshes,
    options: SimulationOptions,
    mut on_frame: impl FnMut(SimulatedFrame),
) -> Result<Simulation, Error> {
    simulate_with_roster(network, ticks, inference, meshes, options, |frame, _, _| {
        on_frame(frame)
    })
}

pub(crate) fn simulate_with_roster(
    network: &NetworkReplay,
    ticks: Option<&UpdateTicks>,
    inference: &mut dyn Inference,
    _meshes: &Meshes,
    options: SimulationOptions,
    mut on_frame: impl FnMut(SimulatedFrame, &[SimPlayer], &SimDiagnostics),
) -> Result<Simulation, Error> {
    bail_if!(network.header.game_type != "TAGame.Replay_Soccar_TA" => Err(Error::UnsupportedMode(network.header.game_type.clone())));
    let mut config = ArenaConfig::new(GameMode::Soccar);
    (config.mem_weight_mode, config.rng_seed) = (ArenaMemWeightMode::Balanced, Some(options.seed));
    when!(!options.simulated_demolitions => config.mutators.demo_mode = DemoMode::Disabled);
    let arena = Arena::new_with_config(config);
    let pads = Pads::new(&arena, &network.frames);
    let players = if options.loadout_hitboxes {
        Players::with_poses(crate::hitbox::flat_floor_poses(
            network,
            crate::update_ticks::Withheld(options.withheld.as_deref()),
        ))
    } else {
        Players::default()
    };
    let mut sim = Simulator {
        network,
        inference,
        ticks,
        options,
        arena,
        players,
        cars: HashMap::new(),
        holds: Holds::default(),
        as_: Vec::new(),
        gs: Vec::new(),
        pend: Vec::new(),
        early: Vec::new(),
        inf_resets: BTreeSet::new(),
        ball_resets: BTreeSet::new(),
        released_early: false,
        ko_ticks: HashMap::new(),
        act_presses: BTreeSet::new(),
        air_boost: Vec::new(),
        air_throttle: Vec::new(),
        ab: Vec::new(),
        at: Vec::new(),
        jump_rel: Vec::new(),
        lead_rel: Vec::new(),
        def: Vec::new(),
        stepped: Vec::new(),
        ramp_cars: Vec::new(),
        lead_votes: HashMap::new(),
        last_shift: HashMap::new(),
        ramp_offset: 0,
        ramp_frame: 0,
        ctl_src: Vec::new(),
        pads,
        diag: SimDiagnostics::default(),
        first_time: network.frames.first().map_or(0.0, |f| f.time),
        previous_tick: 0,
        previous_in_play: false,
        ball_initialized: false,
    };
    for frame in &network.frames {
        on_frame(sim.frame(frame)?, &sim.players.players, &sim.diag);
    }
    Ok(Simulation {
        players: sim.players.players,
        diagnostics: sim.diag,
    })
}

macro_rules! switch_air_control {
    ($self:expr, $t:expr, $vec:ident, $field:ident) => {
        for i in 0..$self.$vec.len() {
            let (tick, slot, val) = $self.$vec[i];
            when!(tick == $t && !$self.st(slot).is_on_ground() => $self.edit_ctl(slot, |c| c.$field = val));
        }
    };
}
macro_rules! release_jumps_at {
    ($self:expr, $t:expr, $vec:ident) => {
        for i in 0..$self.$vec.len() {
            let (tick, slot) = $self.$vec[i];
            when!(tick == $t && $self.ctl(slot).jump && $self.st(slot).prev_controls().jump => $self.edit_ctl(slot, |c| c.jump = false));
        }
    };
}

impl<'a> Simulator<'a, '_> {
    fn now(&self) -> u64 {
        self.arena.tick_count()
    }
    fn wh(&self) -> Option<&[bool]> {
        self.options.withheld.as_deref()
    }
    fn st(&self, slot: usize) -> &CarState {
        self.arena.get_car_state(slot)
    }
    fn ctl(&self, slot: usize) -> &CarControls {
        self.arena.get_car_controls(slot)
    }
    fn set_ctl(&mut self, slot: usize, c: CarControls) {
        self.arena.set_car_controls(slot, c);
    }
    fn edit_ctl(&mut self, slot: usize, f: impl FnOnce(&mut CarControls)) {
        let mut c = *self.ctl(slot);
        f(&mut c);
        self.set_ctl(slot, c);
    }
    fn track(&mut self, life: CarLife) -> &mut CarTrack {
        self.cars.entry(life).or_default()
    }
    fn tick_at(&self, idx: usize) -> i64 {
        tick_from(self.network.frames[idx].time, f64::from(self.first_time))
    }
    fn withheld_at(&self, idx: usize) -> bool {
        u::held(self.wh(), idx)
    }
    fn active_player(&self, life: CarLife) -> Option<PlayerIndex> {
        self.players
            .by_actor
            .get(&life.actor)
            .filter(|&&(_, c)| c == life.created)
            .map(|&(p, _)| p)
    }
    fn has_pend(&self, p: PlayerIndex) -> bool {
        self.pend.iter().any(|d| d.player == p)
    }
    fn has_def(&self, life: CarLife) -> bool {
        self.def.iter().any(|d| d.life == life)
    }
    fn has_early(&self, p: PlayerIndex) -> bool {
        self.early.iter().any(|e| e.player == p)
    }
    fn has_ab(&self, p: PlayerIndex, t: u64) -> bool {
        self.ab.iter().any(|s| s.player == p && s.end_tick > t)
    }
    fn has_lead_rel(&self, slot: usize) -> bool {
        self.lead_rel.iter().any(|&(_, s)| s == slot)
    }
    fn has_j_sched(&self, p: PlayerIndex, after: u64) -> bool {
        self.gs.iter().any(|(q, s)| {
            *q == p
                && s.end_tick > after
                && (s.jump_only || s.entries.iter().any(|e| e.5.is_some()))
        })
    }
    fn has_nj_sched(&self, p: PlayerIndex, after: u64) -> bool {
        self.gs
            .iter()
            .any(|(q, s)| *q == p && s.end_tick > after && !s.jump_only)
    }
    fn plans_dodge(&self, p: PlayerIndex) -> bool {
        self.has_pend(p) || self.def.iter().any(|d| d.player == p)
    }
    fn push_early(&mut self, p: PlayerIndex, life: CarLife, kind: EarlyKind, tick: u64, upd: u64) {
        self.early.push(EarlyPress {
            player: p,
            life,
            kind,
            tick,
            update_tick: upd,
            applied: false,
        });
    }

    fn frame_window(&self, f: usize, want_lo: i64, want_hi: i64) -> (usize, usize) {
        let (mut g_lo, mut g_hi) = (f, f);
        while g_lo > 0 && self.tick_at(g_lo) > want_lo {
            g_lo -= 1;
        }
        while g_hi + 1 < self.network.frames.len() && self.tick_at(g_hi) < want_hi {
            g_hi += 1;
        }
        (g_lo, g_hi)
    }

    fn net_sw(
        &self,
        ctl: &mut CarControls,
        slot: usize,
        next: CarControls,
        on_g: bool,
        leads: bool,
    ) {
        (ctl.steer, ctl.handbrake) = (next.steer, next.handbrake);
        when!(on_g || leads => (ctl.throttle, ctl.boost) = (next.throttle, next.boost));
        when!(!on_g && leads && self.ctl_src.get(slot).is_some_and(|s| s.0 == AirControlSource::Steer) => u::set_air_steer(ctl, next.handbrake, next.steer));
    }

    fn frame(&mut self, frame: &'a NetworkFrame) -> Result<SimulatedFrame, Error> {
        let f = frame.index.get();
        bail_if!(!frame.time.is_finite() || frame.time < self.first_time => Err(Error::InvalidTime { frame: frame.index, time: frame.time }));
        let replay_tick = (self.tick_at(f) as u64).max(self.previous_tick);
        let (mut gap, state) = (
            replay_tick - self.previous_tick,
            frame.game_state.as_ref().map(|s| &s.value),
        );
        let active_st = state == Some(&GameState::Active);
        let in_play =
            active_st || (self.previous_in_play && state == Some(&GameState::PostGoalScored));
        let prev_cd = f > 0
            && self.network.frames[f - 1]
                .game_state
                .as_ref()
                .is_some_and(|s| s.value == GameState::Countdown);
        let valid_gap = gap > 0 && gap <= MAX_GAP_TICKS;
        let kickoff = active_st && !self.previous_in_play && valid_gap && prev_cd;
        let mut simulated = in_play && self.previous_in_play && valid_gap;
        (self.previous_tick, self.previous_in_play) = (replay_tick, active_st);
        let current = frame.current_cars();
        self.diag.shadowed_car_frames +=
            frame.cars.iter().filter(|c| c.player.is_some()).count() - current.len();
        let frame_cars: Vec<Nc<'a>> = current
            .into_iter()
            .chain(frame.cars.iter().filter(|c| c.player.is_none()))
            .collect();
        let (withheld, from_rel) = (self.withheld_at(f), kickoff && !self.withheld_at(f));
        when!(from_rel => {
            let rel = self.release_kickoff(&frame_cars, f, gap);
            self.diag.skipped_replay_ticks += gap - rel;
            self.diag.kickoffs_from_release += 1;
            (gap, simulated) = (rel, true);
        });
        when!(!simulated => self.diag.skipped_replay_ticks += gap);
        if_let!((Some(t), true) = (self.ticks, simulated) => {
            self.diag.ball_tick_frames += usize::from(t.ball[f].is_some());
            self.diag.car_tick_frames += usize::from(t.car_median[f].is_some());
        });
        let mut ctx = FrameContext {
            index: frame.index,
            replay_tick,
            gap,
            simulated,
            withheld,
            in_play,
            selected: BTreeSet::new(),
            sleeping_velocity_zeroed: vec![],
            wrecks_inferred: vec![],
            fitted: vec![],
            predictions: vec![],
        };
        let (ball_t, applied_ticks) = (
            self.ball_ticks(f, simulated, gap),
            self.applied_ticks(frame, &frame_cars, (simulated, gap)),
        );
        let mut phases: Vec<u64> = std::iter::once(ball_t)
            .chain(
                frame_cars
                    .iter()
                    .map(|c| self.car_ticks(c, f, simulated, gap)),
            )
            .collect();
        phases.sort_unstable_by(|a, b| b.cmp(a));
        phases.dedup();
        let span = if simulated { gap } else { 0 };
        let (sw, bu) = if from_rel {
            (frame_cars.iter().map(|&c| (0, c)).collect(), vec![])
        } else {
            self.switches(&frame_cars, (f, span, gap), replay_tick, withheld)
        };
        let mut iv = Interval(span, span, sw, 0, bu, 0);
        for &car in &frame_cars {
            if let Some(shift) = self.inference.control_shift(car.life) {
                let votes = self.lead_votes.entry(car.life).or_default();
                (votes.0, votes.1) = (votes.0 + u32::from(shift >= LEAD_MIN_SHIFT), votes.1 + 1);
                self.last_shift.insert(car.life, shift);
            } else {
                self.last_shift.remove(&car.life);
            }
        }
        self.ramp_cars.clear();
        when!(simulated && !withheld && !from_rel && self.ticks.is_some() => {
            (self.ramp_frame, self.ramp_offset) = (f, replay_tick as i64 - (self.now() + span) as i64);
            for &car in &frame_cars { if_let!(Some(p) = self.active_player(car.life) => self.ramp_cars.push((p.get(), car))); }
        });
        self.early.clear();
        self.air_boost.clear();
        self.air_throttle.clear();
        self.jump_rel.clear();
        when!(simulated && !withheld && self.ticks.is_some() => {
            self.plan_early_presses(&frame_cars, (f, span, gap), &iv.2);
            self.plan_lead_releases(&frame_cars, f, gap);
            when!(self.options.air_boost_timing => {
                self.plan_air_boost(&frame_cars, (f, span, gap), &iv.2);
                self.plan_air_throttle(&frame_cars, (f, span, gap));
                self.plan_jump_release(&frame_cars, (f, span, gap), &iv.2);
            });
        });
        let mut events = Vec::new();
        when!(!self.options.simulated_pad_pickups => Pads::hold(&mut self.arena));
        for tb in phases {
            let dt = span - tb.min(iv.1);
            self.advance_to(&mut iv, dt, &mut events);
            if_let!(Some(body) = &frame.ball, ball_t == tb => self.update_ball(&mut ctx, body));
            for &car in &frame_cars {
                when!(self.car_ticks(car, f, simulated, gap) == tb => self.update_car(&mut ctx, car));
            }
        }
        self.advance_to(&mut iv, span, &mut events);
        self.released_early = false;
        when!(!self.options.simulated_pad_pickups => self.pads.recharge(gap as f32 / 120.0));
        when!(simulated && !withheld => { self.apply_demolitions(frame, &frame_cars, replay_tick); self.apply_flip_resets(frame, &frame_cars); });
        let fs = &self.network.frames;
        self.pads.apply(&mut self.arena, frame, fs, &self.players);
        when!(!self.options.simulated_pad_pickups => { self.pads.write(&mut self.arena); events.retain(|e| !matches!(e.event, ArenaEvent::CarPickupBoost(_))); });
        Ok(self.output(frame, (ctx, replay_tick), (events, applied_ticks)))
    }

    fn release_kickoff(&mut self, cars: &[Nc<'a>], f: usize, gap: u64) -> u64 {
        let (mut rel, rest) = (Vec::new(), rocketsim::consts::car::spawn::REST_Z);
        for &car in cars {
            let_or!(Some(p) = self.active_player(car.life) => continue);
            let slot = p.get();
            let mut st = *self.st(slot);
            skip_if!(st.is_demoed);
            (st.phys.vel, st.phys.ang_vel) = (Vec3A::ZERO, Vec3A::ZERO);
            when!((st.phys.pos.z - rest).abs() < 5.0 => st.phys.pos.z = rest);
            (st.controls, st.controls.jump) = (network_controls(car), false);
            self.arena.seed_car_state(slot, st);
            self.arena.refresh_car_contacts(slot);
            rel.push((slot, car));
        }
        if std::env::var_os("REPLICAR_NO_EARLY_RELEASE").is_none()
            && let Some((r, sp, unch)) = self.release_by_first_updates(&rel, (f, gap))
        {
            if_let!(Some(ticks) = self.ticks => for (i, &(_, car)) in rel.iter().enumerate() {
                for &(g, dt, w, spd) in &unch[i] {
                    let at = fi(g);
                    if !ticks.cars.contains_key(&(car.life, at)) && let Some(best) = best_kickoff_before(&sp[i], r, dt, w, spd) {
                        self.ko_ticks.insert((car.life, at), best);
                    }
                }
            });
            if r <= gap {
                if_let!(Some(ticks) = self.ticks => {
                    let at = fi(f);
                    for (i, &(_, car)) in rel.iter().enumerate() {
                        skip_if!(ticks.cars.contains_key(&(car.life, at)));
                        let_or!(Some(vel) = fvec(&car.body.linear_velocity, at) => continue);
                        let spd = vel.length();
                        skip_if!(spd < 5.0);
                        let mx = (r as usize).min(sp[i].len());
                        if_let!(Some((ko, err)) = (1..=mx).map(|k| (k, (sp[i][k - 1] - spd).abs())).min_by(|a, b| a.1.total_cmp(&b.1)), err <= 20.0 =>
                            self.ko_ticks.insert((car.life, at), (r - ko as u64) as u32));
                    }
                });
                return r;
            }
            let mut ahead = self.arena.clone();
            (0..r - gap).for_each(|_| {
                ahead.step_tick();
            });
            for &(slot, _) in &rel {
                let st = *ahead.get_car_state(slot);
                self.arena.edit_car_state(slot, |s| *s = st);
                self.arena.refresh_car_contacts(slot);
            }
            self.released_early = true;
            return gap;
        }
        let mut probe = self.arena.clone();
        let (sp, fr) = (probe_speeds(&mut probe, &rel, gap as usize, &[]), fi(f));
        let mv: Vec<_> = rel
            .iter()
            .zip(&sp)
            .filter_map(|(&(_, c), s)| {
                fvec(&c.body.linear_velocity, fr)
                    .map(|v| (c, s, v.length()))
                    .filter(|x| x.2 >= 5.0)
            })
            .collect();
        bail_if!(mv.is_empty() => (gap / 2).clamp(1, gap));
        let cost = |r: u64| {
            mv.iter()
                .map(|&(c, s, spd)| {
                    let sc = r - self.car_ticks(c, f, true, r);
                    (if sc == 0 { 0.0 } else { s[sc as usize - 1] } - spd).abs()
                })
                .sum::<f32>()
        };
        (1..=gap)
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap_or(1)
    }

    fn release_by_first_updates(
        &self,
        rel: &[(usize, Nc<'a>)],
        (f, gap): (usize, u64),
    ) -> Option<KickoffRelease> {
        const EARLY_REL: u64 = 12;
        const LOOKAHEAD: usize = 8;
        const MAX_LOOK: i64 = 40;
        const TOL: f32 = 25.0;
        let ticks = self.ticks?;
        let (fs, t_f, n, ru) = (&self.network.frames, self.tick_at(f), rel.len(), u::raw_u8);
        let cnts = |c: Nc<'_>| {
            [
                ru(&c.inputs.jump_active_raw),
                ru(&c.inputs.double_jump_active_raw),
                ru(&c.inputs.dodge_active_raw),
                ru(&c.inputs.flip_car_active_raw),
            ]
        };
        let differs = |a: CarControls, b: CarControls| {
            (a.throttle - b.throttle).abs() > 0.02
                || (a.steer - b.steer).abs() > 0.02
                || a.boost != b.boost
                || a.handbrake != b.handbrake
        };
        let [mut straight, mut any_ch, mut fast] = [(); 3].map(|_| vec![None; n]);
        type EvRow = (i64, CarControls);
        type UnchRow = (usize, i64, u64, f32);
        let (mut evs, mut unch): (Vec<Vec<EvRow>>, Vec<Vec<UnchRow>>) =
            (vec![vec![]; n], vec![vec![]; n]);
        for (i, &(_, car)) in rel.iter().enumerate() {
            let mut bc = network_controls(car);
            bc.jump = false;
            let (mut pc, bcnt) = (bc, cnts(car));
            let shift = self.inference.control_shift(car.life).unwrap_or(0);
            let (mut steered, mut b_chg) = (bc.steer.abs() > 0.35, false);
            for g in (f + 1)..fs.len() {
                let dt = self.tick_at(g) - t_f;
                brk_if!(dt > MAX_LOOK || self.withheld_at(g) || !active(&fs[g]));
                let_or!(Some(o) = cif(&fs[g], car.life) => break);
                brk_if!(cnts(o) != bcnt);
                let mut ctl = network_controls(o);
                ctl.jump = false;
                brk_if!((!bc.boost && ctl.boost) || (bc.throttle < 0.5 && ctl.throttle >= 0.5));
                let w = self.tick_at(g) - self.tick_at(g - 1);
                when!(differs(ctl, pc) => {
                    let sw = (dt - 2 - w / 2 + shift).max(0);
                    if let Some(last) = evs[i].last_mut() && last.0 == sw { last.1 = ctl; }
                    else if evs[i].last().is_none_or(|last| sw > last.0) { evs[i].push((sw, ctl)); }
                    pc = ctl;
                });
                b_chg |= ctl.boost != bc.boost;
                let was_st = steered;
                steered |= ctl.steer.abs() > 0.35;
                let at = fi(g);
                let_or!(Some(vel) = fvec(&o.body.linear_velocity, at) => continue);
                let spd = vel.length();
                brk_if!(spd > 1100.0);
                let cb = ticks.cars.get(&(car.life, at)).copied();
                when!(cb.is_none() && spd >= 30.0 => unch[i].push((g, dt, w.max(0) as u64, spd)));
                skip_if!(spd < 150.0);
                let entry = (dt - tb_raw(ticks, car.life, g, w), spd);
                fast[i].get_or_insert(entry);
                when!(cb.is_some() => { any_ch[i].get_or_insert(entry); when!(!was_st && !b_chg => straight[i].get_or_insert(entry)); break; });
            }
        }
        let firsts = |from: usize| -> Vec<Option<(i64, f32)>> {
            rel.iter()
                .map(|&(_, car)| {
                    for g in from..(f + LOOKAHEAD).min(fs.len()) {
                        bail_if!(self.withheld_at(g) || !active(&fs[g]) => None);
                        let o = cif(&fs[g], car.life)?;
                        let_or!(Some(vel) = fvec(&o.body.linear_velocity, fi(g)) => continue);
                        let w = if g == f {
                            gap as i64
                        } else {
                            self.tick_at(g) - self.tick_at(g - 1)
                        };
                        let (bef, spd) = (tb_raw(ticks, car.life, g, w), vel.length());
                        return (spd >= 5.0).then_some((self.tick_at(g) - t_f - bef, spd));
                    }
                    None
                })
                .collect()
        };
        let fb_next = firsts(f + 1);
        let fb_here = if fb_next.iter().flatten().count() == 0 {
            firsts(f)
        } else {
            vec![]
        };
        let cands: [&[Option<(i64, f32)>]; 5] = [&straight, &any_ch, &fast, &fb_next, &fb_here];
        bail_if!(cands.iter().all(|c| c.iter().flatten().count() == 0) => None);
        let c_dt = cands.iter().flat_map(|c| c.iter().flatten().map(|u| u.0));
        let max_dt = c_dt
            .chain(unch.iter().flatten().map(|u| u.1))
            .max()
            .unwrap_or(0)
            .max(0) as u64;
        let max_rel = gap + EARLY_REL;
        if !evs.iter().any(|ev| !ev.is_empty()) {
            let mut probe = self.arena.clone();
            let sp = probe_speeds(&mut probe, rel, (max_rel + max_dt).min(240) as usize, &[]);
            return pick_release(&cands, max_rel, TOL, |_| &sp).map(|r| (r, sp, unch));
        }
        let (after, mut base) = (max_dt.min(MAX_LOOK as u64) as usize, self.arena.clone());
        type SpeedGrid = Vec<Vec<Vec<f32>>>;
        let (cap, mut pfx, mut all): (usize, Vec<Vec<f32>>, SpeedGrid) =
            (max_rel as usize, vec![vec![]; n], vec![]);
        for _ in 1..=cap {
            base.step_tick();
            for (i, &(slot, _)) in rel.iter().enumerate() {
                pfx[i].push(base.get_car_state(slot).phys.vel.length());
            }
            let mut pb = base.clone();
            let tail = probe_speeds(&mut pb, rel, after, &evs);
            all.push(
                pfx.iter()
                    .zip(tail)
                    .map(|(p, t)| [p.as_slice(), &t].concat())
                    .collect(),
            );
        }
        let r = pick_release(&cands, max_rel, TOL, |r| &all[r as usize - 1])?;
        Some((r, all.swap_remove(r as usize - 1), unch))
    }

    fn ball_ticks(&self, f: usize, sim: bool, gap: u64) -> u64 {
        match (self.ticks, sim) {
            (Some(t), true) => t.ball[f].map_or(gap / 2, u64::from).min(gap),
            _ => 0,
        }
    }

    fn car_ticks(&self, car: Nc<'_>, f: usize, sim: bool, gap: u64) -> u64 {
        let (Some(t), true) = (self.ticks, sim) else {
            return 0;
        };
        let kf = fi(f);
        let fallback = || {
            self.ko_ticks
                .get(&(car.life, kf))
                .copied()
                .or_else(|| t.cars.get(&(car.life, kf)).copied())
                .or(t.car_median[f])
                .map(u64::from)
        };
        self.inference
            .ticks_override(car.life, f)
            .or_else(fallback)
            .unwrap_or(gap / 2)
            .min(gap)
    }

    fn applied_ticks(
        &self,
        frame: &NetworkFrame,
        cars: &[Nc<'_>],
        (sim, gap): (bool, u64),
    ) -> Vec<AppliedTick> {
        let_or!((Some(t), true) = (self.ticks, sim) => return vec![]);
        let (f, mut out) = (frame.index.get(), Vec::new());
        let app = |car, ticks, source| AppliedTick { car, ticks, source };
        when!(frame.ball.as_ref().is_some_and(|b| fresh(&b.position, frame.index).is_some()) =>
            out.push(app(None, self.ball_ticks(f, sim, gap), if t.ball[f].is_some() { TickSource::Chain } else { TickSource::Default })));
        for c in cars {
            skip_if!(fresh(&c.body.position, frame.index).is_none());
            let source = if self.inference.ticks_override(c.life, f).is_some() {
                TickSource::DodgeFit
            } else if t.cars.contains_key(&(c.life, frame.index)) {
                TickSource::Chain
            } else if t.car_median[f].is_some() {
                TickSource::FrameMedian
            } else {
                TickSource::Default
            };
            out.push(app(
                Some(c.life.actor),
                self.car_ticks(c, f, sim, gap),
                source,
            ));
        }
        out
    }

    fn switches(
        &self,
        cars: &[Nc<'a>],
        (f, span, gap): Span,
        rt: u64,
        wh: bool,
    ) -> IntervalPlan<'a> {
        bail_if!(self.ticks.is_none() || span == 0 || wh => (vec![], vec![]));
        let (fs, iv0, (mut sws, mut bus)) = (
            &self.network.frames,
            rt as i64 - gap as i64,
            (vec![], vec![]),
        );
        for &car in cars {
            let_or!(Some(shift) = self.inference.control_shift(car.life) => { sws.push(((gap / 2).saturating_sub(2).min(span), car)); continue; });
            let (mut eff, mut later) = (None, Vec::new());
            let (g_lo, g_hi) = self.frame_window(
                f,
                iv0 - shift.max(0) - 16,
                iv0 + span as i64 - shift.min(0) + 16,
            );
            let last_bf = self.cars.get(&car.life).and_then(|t| t.last_boost_frame);
            for g in g_lo..=g_hi {
                skip_if!(self.withheld_at(g));
                let_or!(Some(o) = cif(&fs[g], car.life) => continue);
                let (tg, gf) = (self.tick_at(g), fi(g));
                let sp = if g == 0 { 4 } else { tg - self.tick_at(g - 1) };
                let sw = tg - 2 - sp / 2 + shift - iv0;
                if sw < 0 {
                    eff = Some(o);
                } else if sw as u64 <= span {
                    later.push((sw as u64, o));
                }
                if let Some(off) = boost_snapshot_offset(tg, shift, iv0, span)
                    && let Some(&amt) = fresh(&o.boost, gf)
                    && last_bf.is_none_or(|p| gf > p)
                {
                    bus.push((off, car.life, gf, amt));
                }
            }
            if_let!(Some(o) = eff => sws.push((0, o)));
            sws.extend(later);
        }
        sws.sort_by_key(|(sw, _)| *sw);
        bus.sort_by_key(|u| (u.0, u.2));
        (sws, bus)
    }

    fn advance_to(&mut self, iv: &mut Interval<'a>, target: u64, events: &mut Vec<SimEvent>) {
        let target = target.min(iv.0);
        loop {
            let nx_sw = iv.2.get(iv.3).map(|&(t, _)| t).filter(|&t| t <= target);
            let nx_bu = iv.4.get(iv.5).map(|u| u.0).filter(|&t| t <= target);
            let_or!(Some(nt) = [nx_sw, nx_bu].into_iter().flatten().min() => break);
            let el = iv.0 - iv.1;
            when!(nt > el => { self.step(nt - el, events); iv.1 -= nt - el; });
            while iv.5 < iv.4.len() && iv.4[iv.5].0 <= nt {
                let (_, life, bf, bv) = iv.4[iv.5];
                iv.5 += 1;
                let_or!(Some(p) = self.active_player(life) => continue);
                let tr = self.track(life);
                skip_if!(tr.last_boost_frame.is_some_and(|pv| bf <= pv));
                tr.last_boost_frame = Some(bf);
                when!(!self.st(p.get()).is_demoed => self.arena.set_car_boost(p.get(), bv));
            }
            while iv.3 < iv.2.len() && iv.2[iv.3].0 <= nt {
                let (_, car) = iv.2[iv.3];
                iv.3 += 1;
                let_or!(Some(p) = self.active_player(car.life) => continue);
                let slot = p.get();
                let (next, mut ctl, on_g) = (
                    network_controls(car),
                    *self.ctl(slot),
                    self.st(slot).is_on_ground(),
                );
                self.net_sw(&mut ctl, slot, next, on_g, !on_g && self.leads(car.life));
                self.set_ctl(slot, ctl);
                when!(on_g => sources(&mut self.ctl_src, slot).1 = GroundControlSource::Network);
            }
        }
        let el = iv.0 - iv.1;
        when!(target > el => { self.step(target - el, events); iv.1 -= target - el; });
    }

    fn step(&mut self, ticks: u64, events: &mut Vec<SimEvent>) {
        for _ in 0..ticks {
            let st_t = self.now() + 1;
            self.pend.retain(|d| d.end_tick >= st_t);
            self.gs.retain(|(_, s)| s.end_tick >= st_t);
            self.as_.retain(|s| s.end_tick >= st_t);
            for i in 0..self.as_.len() {
                let_or!(Some(&(_, air)) = self.as_[i].entries.iter().rev().find(|e| e.0 <= st_t) => continue);
                let slot = self.as_[i].player.get();
                let st = self.st(slot);
                skip_if!(self.ctl(slot).jump && !st.prev_controls().jump && !st.is_on_ground());
                self.edit_ctl(slot, |c| {
                    (c.pitch, c.yaw, c.roll) = (air.pitch, air.yaw, air.roll)
                });
                sources(&mut self.ctl_src, slot).0 = AirControlSource::Schedule;
            }
            self.drive_ramps(st_t);
            self.drive_ground_schedules(st_t);
            self.drive_air_boost_schedules(st_t);
            self.drive_air_throttle_schedules(st_t);
            switch_air_control!(self, st_t, air_boost, boost);
            switch_air_control!(self, st_t, air_throttle, throttle);
            self.press_dodges(st_t);
            self.press_early(st_t);
            self.press_deferred(st_t);
            release_jumps_at!(self, st_t, jump_rel);
            release_jumps_at!(self, st_t, lead_rel);
            self.lead_rel.retain(|&(t, _)| t > st_t);
            self.release_before_presses(st_t);
            self.infer_flip_resets();
            self.record_tick();
            events.extend(self.arena.step_tick().iter().map(|&event| SimEvent {
                sim_tick: st_t,
                event,
            }));
            self.note_ball_resets();
        }
        u::limit_velocities(&mut self.arena, self.players.len());
    }

    fn note_ball_resets(&mut self) {
        let ball = self.arena.get_ball_state().phys.pos;
        for slot in 0..self.players.len() {
            let st = self.st(slot);
            when!(st.is_on_ground() && !st.is_demoed && (ball - st.phys.pos).length() < 140.0 => self.ball_resets.insert(slot));
        }
    }

    fn release_before_presses(&mut self, sim_tick: u64) {
        let nx = sim_tick + 1;
        let ps = self
            .pend
            .iter()
            .filter(|d| d.start_tick == nx)
            .map(|d| d.player.get());
        let es = self
            .early
            .iter()
            .filter(|p| p.tick == nx && p.kind != EarlyKind::Jump)
            .map(|p| p.player.get());
        for s in ps.chain(es).collect::<Vec<_>>() {
            when!(self.ctl(s).jump => self.edit_ctl(s, |c| c.jump = false));
        }
    }

    fn infer_flip_resets(&mut self) {
        for slot in std::mem::take(&mut self.act_presses) {
            let st = self.st(slot);
            let bad = !(st.controls.jump && !st.prev_controls().jump)
                || st.is_on_ground()
                || st.is_demoed
                || st.is_auto_flipping
                || st.has_flip_or_jump();
            skip_if!(bad);
            self.arena.edit_car_state(slot, reports::reset_flip);
            self.diag.flip_resets_inferred += 1;
            self.inf_resets.insert(slot);
        }
    }

    fn drive_ramps(&mut self, sim_tick: u64) {
        bail_if!(self.ramp_cars.is_empty());
        let (t, fs) = (sim_tick as i64 + self.ramp_offset, &self.network.frames);
        let dig = |v: f32| v == -1.0 || v == 0.0 || v == 1.0;
        let ramp = |a: f32, b: f32, f: f64| {
            (!(a == b || (dig(a) && dig(b)))).then(|| a + (b - a) * f.clamp(0.0, 1.0) as f32)
        };
        for i in 0..self.ramp_cars.len() {
            let (slot, car) = self.ramp_cars[i];
            let (air, shift) = (
                !self.st(slot).is_on_ground(),
                self.inference.control_shift(car.life).unwrap_or(0),
            );
            let (g_lo, g_hi) = self.frame_window(self.ramp_frame, t - shift - 16, t - shift + 16);
            let mut pts = Vec::new();
            for g in g_lo..=g_hi {
                let_or!(Some(o) = cif(&fs[g], car.life) => continue);
                let (tg, c) = (self.tick_at(g), network_controls(o));
                let sp = if g == 0 { 4 } else { tg - self.tick_at(g - 1) };
                pts.push((
                    tg - 2 - sp / 2 + shift,
                    (sp / 2).max(1),
                    (c.throttle, c.steer),
                ));
            }
            let_or!(Some(k) = pts.iter().rposition(|p| p.0 <= t) => continue);
            let mut val = pts[k].2;
            let mut lerp = |a: (f32, f32), b: (f32, f32), f: f64| {
                val = (
                    ramp(a.0, b.0, f).unwrap_or(val.0),
                    ramp(a.1, b.1, f).unwrap_or(val.1),
                )
            };
            if let Some(nx) = pts.get(k + 1)
                && t >= nx.0 - nx.1
            {
                lerp(
                    pts[k].2,
                    nx.2,
                    (t - (nx.0 - nx.1)) as f64 / (2 * nx.1) as f64,
                );
            } else if k >= 1 && t <= pts[k].0 + pts[k].1 {
                lerp(
                    pts[k - 1].2,
                    pts[k].2,
                    0.5 + (t - pts[k].0) as f64 / (2 * pts[k].1) as f64,
                );
            }
            self.edit_ctl(slot, |c| {
                when!(!air => c.throttle = val.0);
                c.steer = val.1;
            });
        }
    }

    fn finish_past_deferred(&mut self, car: Nc<'_>, p: PlayerIndex, f: FrameIndex, v: [f32; 3]) {
        let_or!(Some(i) = self.def.iter().position(|d| d.life == car.life && d.from > 0) => return);
        let (d, mut st) = (self.def[i], *self.st(p.get()));
        let kind = EarlyKind::from_dir(d.pitch, d.yaw);
        bail_if!(!kind.impulse_seen(&st, Vec3A::from(v) - st.phys.vel));
        self.def.remove(i);
        bail_if!(st.is_on_ground() && !fresh(&car.body.position, f).is_some_and(|q| q[2] > 50.0));
        if kind == EarlyKind::DoubleJump {
            self.arena.edit_car_state(p.get(), |s| {
                (s.has_jumped, s.is_jumping, s.has_double_jumped) = (true, false, true)
            });
        } else {
            (st.has_jumped, st.is_jumping, st.has_flipped, st.is_flipping) =
                (true, false, true, true);
            (st.flip_rel_torque, st.flip_time) = (Vec3A::new(-d.yaw, -d.pitch, 0.0), 0.0);
            self.arena.seed_car_state(p.get(), st);
        }
    }

    fn consume_waiting_deferred(&mut self, c: PressCtx<'a, '_>, check_zdamp: bool) -> Option<bool> {
        let i = self
            .def
            .iter()
            .position(|d| d.life == c.c.life && d.from > 0)?;
        let d = self.def[i];
        let (kind, st, dv) = (
            EarlyKind::from_dir(d.pitch, d.yaw),
            &c.st,
            c.v - c.st.phys.vel,
        );
        let timed = self
            .options
            .air_boost_timing
            .then(|| self.impulse_tick(c.c, c.f, kind, (c.upd, c.rule), c.sw, false))
            .flatten();
        if_let!(Some(tick) = timed.or(kind.impulse_seen(st, dv).then_some(c.rule)) => {
            self.def.remove(i);
            when!(timed.is_some() => self.diag.air_presses_timed += 1);
            self.push_early(c.p, c.c.life, kind, c.t0 + tick + 1, c.t0 + c.upd);
            return Some(true);
        });
        when!(check_zdamp => {
            let slot = c.p.get();
            let stale = matches!(kind, EarlyKind::Dodge { .. }) && c.upd >= 4 && !st.is_on_ground() && !u::wheels(st)
                && dv.with_z(0.0).length() < 150.0 && !self.may_touch(slot, c.v, c.upd) && {
                    let boost_up = self.ctl(slot).boost && st.phys.rot_mat.x_axis.z > 0.3;
                    let exp_vz = st.phys.vel.z - 650.0 * (c.upd as f32 / 120.0);
                    (st.phys.vel.z > 80.0 && c.v.z < exp_vz - 45.0 && c.v.z > -30.0)
                        || (!boost_up && exp_vz < -35.0 && c.v.z > exp_vz + 25.0 && (-30.0..=5.0).contains(&c.v.z))
                };
            if stale { self.def.remove(i); } else { self.def[i].from = self.def[i].from.max(c.t0 + c.span + 1); }
        });
        Some(false)
    }

    fn pick_air_press(
        &self,
        c: PressCtx<'a, '_>,
        busy: bool,
    ) -> Option<(EarlyKind, Option<(u64, bool)>)> {
        let (fr, dr, pd) = (
            fi(c.f),
            &c.c.inputs.dodge_active_raw,
            &c.prev.inputs.dodge_active_raw,
        );
        let d_odd = rose(dr, pd, fr);
        let d_even = !d_odd
            && fresh(dr, fr).is_some_and(|&v| {
                v % 2 == 0
                    && pd
                        .as_ref()
                        .is_some_and(|b| b.value != v && b.value % 2 == 0)
            });
        if d_even || d_odd {
            let skip = if c.ahead {
                self.inference.dodge_handled(c.c.life, c.f)
            } else {
                busy
            };
            let dir = dodge_torque(&self.network.frames, c.f, c.c).and_then(dodge_dir);
            if_let!(Some((pitch, yaw)) = dir.filter(|_| !skip) => {
                let kind = EarlyKind::Dodge { pitch, yaw };
                bail_if!(d_odd => Some((kind, None)));
                let timed = self.options.air_boost_timing.then(|| self.impulse_tick(c.c, c.f, kind, (c.upd, c.rule), c.sw, true)).flatten();
                if_let!(Some(k) = timed.or(((c.v - c.st.phys.vel).with_z(0.0).length() > 250.0).then_some(c.rule)) => return Some((kind, Some((k, timed.is_some())))));
            });
            bail_if!(!c.ahead => None);
        }
        let ok = rose(
            &c.c.inputs.double_jump_active_raw,
            &c.prev.inputs.double_jump_active_raw,
            fr,
        ) && (!c.ahead || !fodd(dr, fr));
        (ok && !busy).then_some((EarlyKind::DoubleJump, None))
    }

    fn finish_air_press(
        &mut self,
        c: PressCtx<'a, '_>,
        (kind, even_t): (EarlyKind, Option<(u64, bool)>),
    ) {
        if_let!(Some((k, was_t)) = even_t => {
            when!(was_t => self.diag.air_presses_timed += 1);
            self.push_early(c.p, c.c.life, kind, c.t0 + k + 1, c.t0 + c.upd);
            return;
        });
        let timed = self
            .options
            .air_boost_timing
            .then(|| self.impulse_tick(c.c, c.f, kind, (c.upd, c.rule), c.sw, false))
            .flatten();
        let st = *self.st(c.p.get());
        let dv = c.v - st.phys.vel;
        when!(timed.is_some() && !c.ahead => self.diag.air_presses_timed += 1);
        let (car_shift, leads) = (self.inference.control_shift(c.c.life), self.leads(c.c.life));
        if timed.is_none()
            && let Some(dt) = self.future_air_press_dt(c.c, c.f, kind, &st, (c.v, c.t0))
        {
            let from = c.t0 + c.upd + dt;
            self.push_def((c.p, c.c.life), kind.dir(), (from, from + 60), false);
            return;
        }
        let defer_lead = match kind {
            EarlyKind::Dodge { .. } => timed.is_none() && dv.with_z(0.0).length() <= 250.0,
            EarlyKind::DoubleJump => {
                timed.is_none() && (!c.ahead || dv.dot(st.phys.rot_mat.z_axis) <= 200.0)
            }
            EarlyKind::Jump => false,
        };
        if defer_lead
            && leads
            && let Some(shift) = car_shift
        {
            let from = c.t0 + c.rule + 1 + lead_double_jump_delay(shift);
            self.push_def((c.p, c.c.life), kind.dir(), (from, from + 60), false);
            return;
        }
        let drop = c.ahead
            && matches!(kind, EarlyKind::Dodge { .. })
            && timed.is_none()
            && dv.with_z(0.0).length() <= 250.0
            && !st.has_flip_or_jump();
        bail_if!(drop);
        when!(timed.is_some() && c.ahead => self.diag.air_presses_timed += 1);
        self.push_early(
            c.p,
            c.c.life,
            kind,
            c.t0 + timed.unwrap_or(c.rule) + 1,
            c.t0 + c.upd,
        );
    }

    fn plan_early_presses(&mut self, cars: &[Nc<'a>], (f, span, gap): Span, sw: &Sw<'a>) {
        bail_if!(f == 0);
        let (t0, fs, fr) = (self.now(), &self.network.frames, fi(f));
        for &c in cars {
            let_or!(Some(p) = self.active_player(c.life) => continue);
            skip_if!(self.has_j_sched(p, t0));
            let (df, dp) = (self.inference.dodge_handled(c.life, f), self.has_pend(p));
            let_or!(Some(prev) = cif(&fs[f - 1], c.life) => continue);
            let Some(&va) = fresh(&c.body.linear_velocity, fr) else {
                if let Some(i) = self.def.iter().position(|d| d.life == c.life && d.from > 0)
                    && t0 + span < self.def[i].until
                    && fut_vel(&self.network.frames, self.wh(), f, c.life, 16)
                {
                    self.def[i].from = self.def[i].from.max(t0 + span + 1);
                }
                continue;
            };
            let upd = span - self.car_ticks(c, f, true, gap).min(span);
            when!(upd == 0 => { self.finish_past_deferred(c, p, fr, va); continue; });
            let (st, v) = (*self.st(p.get()), Vec3A::from(va));
            let air = !st.is_on_ground() || st.phys.pos.z > 50.0;
            let rule = rule_tick(gap, upd, st.prev_controls().jump);
            let pc = PressCtx::new(p, (c, prev), (f, t0, span, upd, rule), (v, st), (sw, false));
            skip_if!(air && self.consume_waiting_deferred(pc, true) == Some(true));
            if let Some(ap) = self.pick_air_press(pc, df || dp || !air) {
                self.finish_air_press(pc, ap);
            } else if let Some(k) = self.plan_ground_jump(pc, dp || df) {
                self.push_early(p, c.life, EarlyKind::Jump, t0 + k + 1, t0 + upd);
            }
        }
        self.plan_presses_ahead(cars, (f, span, gap), sw);
    }

    fn plan_ground_jump(&self, c: PressCtx<'a, '_>, busy: bool) -> Option<u64> {
        let (fs, fr, wh) = (&self.network.frames, fi(c.f), self.wh());
        let rose_j = rose(
            &c.c.inputs.jump_active_raw,
            &c.prev.inputs.jump_active_raw,
            fr,
        ) && !busy;
        let pos_f = fresh(&c.c.body.position, fr);
        let g_unjumped = c.st.is_on_ground() && !c.st.has_jumped && pos_f.is_some();
        let ab = self.cars.get(&c.c.life).and_then(|t| t.airborne_frame);
        let recent = !rose_j
            && g_unjumped
            && recent_jump(
                fs,
                c.f,
                c.c,
                ab,
                if self.leads(c.c.life) { 80.0 } else { 40.0 },
            );
        let soon = !rose_j && !recent && g_unjumped && soon_jump(fs, wh, c.f, c.c, 24.0);
        bail_if!(!(rose_j || recent || soon) => None);
        let (up, rise) = (c.st.phys.rot_mat.z_axis, c.v.dot(c.st.phys.rot_mat.z_axis));
        bail_if!(!c.st.is_on_ground() || rise <= 150.0 => None);
        when!(soon => {
            let end_up = fresh(&c.c.body.rotation, fr).copied().and_then(u::vquat)?.z_axis;
            bail_if!(c.v.dot(end_up) <= 180.0 || (c.v - c.st.phys.vel).dot(end_up) <= 180.0 => None);
        });
        let (def_k, slot) = (
            c.upd.saturating_sub(u::jmp_ticks(rise, up.z) as u64),
            c.p.get(),
        );
        let (mut chosen_k, mut proven) = (def_k, false);
        if_let!(Some(&pos) = pos_f, c.upd >= 2 && !self.has_j_sched(c.p, c.t0) && !self.has_pend(c.p) && !self.air_boost.iter().any(|b| b.1 == slot) => {
            let tgt = (c.upd, Vec3A::from(pos), c.v, c.c.life, c.sw, self.leads(c.c.life));
            let (_, no_p) = self.best_sim(slot, &tgt, 0..1, 0, |ct, _, _| ct.jump = false);
            let js = |ct: &mut CarControls, s: u64, k: u64| ct.jump = s > k;
            let (_, def_c) = self.best_sim(slot, &tgt, def_k..def_k + 1, def_k, js);
            let (sim_k, sim_c) = self.best_sim(slot, &tgt, 0..c.upd, def_k, js);
            if soon { when!(sim_c.is_finite() && sim_c < no_p * 0.45 && sim_c < no_p - 10.0 && sim_c < 20.0 => (chosen_k, proven) = (sim_k, true)); }
            else { when!(sim_c.is_finite() && sim_c < def_c - 1.0 && sim_c < no_p - 5.0 => chosen_k = sim_k); }
        });
        (!soon || proven).then_some(chosen_k)
    }

    fn plan_presses_ahead(&mut self, cars: &[Nc<'a>], (f, span, gap): Span, sw: &Sw<'a>) {
        let_or!((Some(ticks), Some(next)) = (self.ticks, self.network.frames.get(f + 1)) => return);
        let_or!(Some(ngap) = (self.tick_at(f + 1) as u64).checked_sub(self.previous_tick).filter(|g| *g > 0 && *g <= MAX_GAP_TICKS) => return);
        let (t0, fr) = (self.now(), fi(f + 1));
        for c in next.current_cars() {
            let_or!(Some(p) = self.active_player(c.life) => continue);
            let_or!(Some(&prev) = cars.iter().find(|x| x.life == c.life) => continue);
            let_or!(Some(&va) = fresh(&c.body.linear_velocity, fr) => continue);
            skip_if!(
                self.has_pend(p)
                    || self.early.iter().any(|e| e.life == c.life)
                    || self.has_j_sched(p, t0)
            );
            let bef_t = ticks
                .cars
                .get(&(c.life, fr))
                .copied()
                .or(ticks.car_median[f + 1])
                .map(u64::from);
            let_or!(Some(bef) = bef_t.and_then(|t| t.checked_sub(ngap)) => continue);
            let upd = span.saturating_sub(bef);
            skip_if!(upd == 0);
            let (st, v) = (*self.st(p.get()), Vec3A::from(va));
            let mut pc =
                PressCtx::new(p, (c, prev), (f + 1, t0, span, upd, 0), (v, st), (sw, true));
            if st.is_on_ground()
                && !st.has_jumped
                && let Some(k) =
                    self.plan_ground_jump(pc, self.inference.dodge_handled(c.life, f + 1))
            {
                self.push_early(p, c.life, EarlyKind::Jump, t0 + k + 1, t0 + upd);
                continue;
            }
            skip_if!(st.is_on_ground() && st.phys.pos.z <= 50.0);
            pc.rule = rule_tick(gap, upd, st.prev_controls().jump);
            skip_if!(self.consume_waiting_deferred(pc, false).is_some() || self.has_def(c.life));
            if_let!(Some(ap) = self.pick_air_press(pc, false) => self.finish_air_press(pc, ap));
        }
    }

    fn future_air_press_dt(
        &self,
        car: Nc<'_>,
        from: usize,
        kind: EarlyKind,
        st: &CarState,
        (v_now, start): (Vec3A, u64),
    ) -> Option<u64> {
        let (fr, dv) = (fi(from), v_now - st.phys.vel);
        let w_now = fvec(&car.body.angular_velocity_raw, fr).map_or(st.phys.ang_vel, |w| w * 0.01);
        let up_now = u::fup(&car.body, fr, st.phys.rot_mat.z_axis);
        let (shift, leads) = (self.inference.control_shift(car.life), self.leads(car.life));
        let first_ko = start < 240 && shift.is_none();
        let (max_look, is_dj) = match kind {
            EarlyKind::DoubleJump if dv.dot(st.phys.rot_mat.z_axis) <= 100.0 => {
                (if leads || first_ko { 24 } else { 20 }, true)
            }
            EarlyKind::Dodge { .. } if first_ko && dv.with_z(0.0).length() <= 150.0 => (32, false),
            _ => return None,
        };
        car::nvj_ticks(
            (&self.network.frames, self.wh(), from, car.life),
            (v_now, w_now, up_now),
            max_look,
            |sdv, sdw, pz, up| {
                if is_dj {
                    let du = sdv.dot(up);
                    du > 200.0 && (sdv - up * du).length() < 150.0 && (pz > 30.0 || up.z < 0.7)
                } else {
                    sdv.with_z(0.0).length() > 250.0 && sdw > 2.0
                }
            },
        )
        .map(|(dt, _)| dt)
    }

    fn impulse_tick(
        &self,
        car: Nc<'_>,
        f: usize,
        kind: EarlyKind,
        (upd, rule): (u64, u64),
        sw: &Sw<'a>,
        allow_w: bool,
    ) -> Option<u64> {
        const BOOST: f32 = 2975.0 / 3.0;
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        const DOUBLE_JUMP: f32 = 875.0 / 3.0;
        let (fr, (p, _)) = (fi(f), *self.players.by_actor.get(&car.life.actor)?);
        let slot = p.get();
        let (st, ctl) = (*self.st(slot), *self.ctl(slot));
        let (p1, v1, rot) = (
            fvec(&car.body.position, fr)?,
            fvec(&car.body.linear_velocity, fr)?,
            *fresh(&car.body.rotation, fr)?,
        );
        let b_sw =
            fresh(&car.inputs.boost_active_raw, fr).is_some_and(|&v| (v % 2 == 1) != ctl.boost);
        let wc = u::wheels(&st);
        bail_if!(upd < 2 || st.is_on_ground() || (wc && !allow_w) || st.is_demoed || b_sw => None);
        let sim_path = st.is_jumping
            || st.phys.vel.length() > 2100.0
            || v1.length() > 2100.0
            || (wc && allow_w)
            || self.may_touch(slot, v1, upd);
        if sim_path {
            let other = self.has_pend(p)
                || self
                    .def
                    .iter()
                    .any(|d| d.player == p && !(d.life == car.life && d.from > 0));
            let (held_s, start_k) = (st.prev_controls().jump, u64::from(st.prev_controls().jump));
            bail_if!(other || start_k >= upd => None);
            let pressed = |c: &mut CarControls, s: u64, k: u64| {
                c.jump = (st.is_jumping && s < k) || s == k + 1;
                when!(c.jump && s == k + 1 => { let (pitch, yaw) = kind.dir(); (c.pitch, c.yaw, c.roll) = (pitch, yaw, 0.0); });
            };
            let tgt = (upd, p1, v1, car.life, sw, self.leads(car.life));
            let (_, no_p) = self.best_sim(slot, &tgt, 0..1, 0, |c, _, _| {
                c.jump = st.is_jumping && held_s
            });
            let def = rule.max(start_k).min(upd - 1);
            let (k, cost) = self.best_sim(slot, &tgt, start_k..upd, def, pressed);
            let ok = if wc && allow_w {
                cost < 25.0 && cost < no_p * 0.5 && cost < no_p - 5.0
            } else {
                cost < 10.0 && cost < no_p - 2.0
            };
            return ok.then_some(k);
        }
        let (end, n, chg) = (rquat(rot), upd as f32, v1 - st.phys.vel);
        let imp = match kind {
            EarlyKind::DoubleJump => {
                DOUBLE_JUMP * (st.phys.rot_mat.z_axis + end.z_axis).normalize_or_zero()
            }
            EarlyKind::Dodge { .. } => {
                let fwd = (st.phys.rot_mat.x_axis + end.x_axis).normalize_or_zero();
                let thr = if ctl.boost {
                    BOOST + AIR_THROTTLE
                } else {
                    ctl.throttle.clamp(-1.0, 1.0) * AIR_THROTTLE
                };
                (chg - (Vec3A::new(0.0, 0.0, -650.0) + thr * fwd) * (n / 120.0)).with_z(0.0)
            }
            EarlyKind::Jump => return None,
        };
        bail_if!(imp.length() < 250.0 => None);
        let off = (p1 - st.phys.pos) * 120.0 - ((n - 1.0) * st.phys.vel + (n + 1.0) * v1) / 2.0;
        let steps = off.dot(imp) / imp.length_squared();
        let (k, rest) = ((n - 1.0) / 2.0 - steps, (off - steps * imp).length());
        ((-0.6..=n - 0.4).contains(&k) && rest <= 0.5 * imp.length())
            .then_some((k.round().max(0.0) as u64).min(upd - 1))
    }

    fn has_lead_majority(&self, life: CarLife) -> bool {
        self.lead_votes.get(&life).is_some_and(|&(l, a)| 2 * l > a)
    }
    fn leads(&self, life: CarLife) -> bool {
        self.has_lead_majority(life)
            && self
                .inference
                .control_shift(life)
                .is_some_and(|s| s >= LEAD_MIN_SHIFT)
    }

    fn may_touch(&self, slot: usize, v1: Vec3A, ticks: u64) -> bool {
        const BALL_R: f32 = 91.25;
        const MARGIN: f32 = 10.0;
        let secs = ticks as f32 / 120.0;
        let rad = |s: usize| {
            let c = &self.arena.get_car_info(s).config;
            c.hitbox_size().length() * 0.5 + c.hitbox_pos_offset().length()
        };
        let st = self.st(slot);
        let reach = rad(slot) + st.phys.vel.length().max(v1.length()) * secs + MARGIN;
        let near_o = |o: usize| {
            let os = self.st(o);
            o != slot
                && !os.is_demoed
                && (os.phys.pos - st.phys.pos).length()
                    < reach + (rad(o) + (os.phys.vel.length() + 1100.0 * secs) * secs)
        };
        let others: Vec<usize> = (0..self.players.len()).filter(|&o| near_o(o)).collect();
        let ball = self.arena.get_ball_state().phys;
        let near_b = (st.phys.pos - ball.pos).length()
            < reach + (BALL_R + (ball.vel.length() + 650.0 * secs) * secs);
        bail_if!(others.is_empty() && !near_b => false);
        let cfg = self.arena.get_car_info(slot).config;
        let touches = |a: &Arena| {
            let car = a.get_car_state(slot).phys;
            let q = (car.rot_mat.transpose() * (a.get_ball_state().phys.pos - car.pos)
                - cfg.hitbox_pos_offset())
            .abs()
                - cfg.hitbox_size() * 0.5;
            let gap = q.max(Vec3A::ZERO).length() + q.max_element().min(0.0) - BALL_R;
            (near_b && gap < 15.0)
                || others.iter().any(|&o| {
                    (a.get_car_state(o).phys.pos - car.pos).length() < rad(slot) + rad(o) + MARGIN
                })
        };
        let mut copy = self.arena.clone();
        for _ in 0..ticks {
            bail_if!(touches(&copy) => true);
            copy.step_tick();
        }
        touches(&copy)
    }

    fn plan_air_boost(&mut self, cars: &[Nc<'a>], (f, span, gap): Span, sws: &Sw<'a>) {
        const BOOST: f32 = 2975.0 / 3.0;
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        let (start, fr) = (self.now(), fi(f));
        for &car in cars {
            let_or!(Some(p) = self.active_player(car.life) => continue);
            skip_if!(self.leads(car.life) || self.has_nj_sched(p, start) || self.has_ab(p, start));
            let (slot, st, ctl) = (p.get(), *self.st(p.get()), *self.ctl(p.get()));
            let_or!(Some(&cnt) = fresh(&car.inputs.boost_active_raw, fr) => continue);
            let boost = cnt % 2 == 1;
            let_or!((Some(v1), Some(&rot)) = (fvec(&car.body.linear_velocity, fr), fresh(&car.body.rotation, fr)) => continue);
            skip_if!(boost == ctl.boost || off_air(&st) || st.boost <= 1.0);
            let upd = span - self.car_ticks(car, f, true, gap).min(span);
            skip_if!(upd < 2);
            if st.phys.vel.length() > 2200.0
                || v1.length() > 2200.0
                || self.may_touch(slot, v1, upd)
            {
                skip_if!(self.plans_dodge(p) || self.has_early(p));
                let_or!(Some(pos) = fvec(&car.body.position, fr) => continue);
                let tgt = (upd, pos, v1, car.life, sws, false);
                if_let!(Some(k) = self.sw_sim(slot, &tgt, 0..upd, upd, |c, s, k| c.boost = boost == (s > k)) => {
                    self.air_boost.push((start + k + 1, slot, boost));
                    self.diag.air_boost_switches += 1;
                });
                continue;
            }
            let (fwd, n, secs) = (air_fwd(&st, rot), upd as f32, upd as f32 / 120.0);
            let (chg, thr) = (
                v1 - st.phys.vel - Vec3A::new(0.0, 0.0, -650.0) * secs,
                ctl.throttle.clamp(-1.0, 1.0),
            );
            let k = ((chg.dot(fwd) * 120.0 - n * thr * AIR_THROTTLE)
                / (BOOST + AIR_THROTTLE - thr * AIR_THROTTLE))
                .round()
                .clamp(0.0, n) as u64;
            let sw = if boost { upd - k } else { k };
            when!(sw < upd => { self.air_boost.push((start + sw + 1, slot, boost)); self.diag.air_boost_switches += 1; });
        }
    }

    fn plan_air_throttle(&mut self, cars: &[Nc<'a>], (f, span, gap): Span) {
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        let (start, fr) = (self.now(), fi(f));
        for &car in cars {
            let_or!(Some(p) = self.active_player(car.life) => continue);
            skip_if!(
                self.leads(car.life)
                    || self.has_nj_sched(p, start)
                    || self.has_ab(p, start)
                    || self.at.iter().any(|s| s.player == p && s.end_tick > start)
            );
            let (slot, st, ctl) = (p.get(), *self.st(p.get()), *self.ctl(p.get()));
            let_or!((Some(v1), Some(&rot)) = (fvec(&car.body.linear_velocity, fr), fresh(&car.body.rotation, fr)) => continue);
            let next = network_controls(car);
            let (old, new) = (
                ctl.throttle.clamp(-1.0, 1.0),
                next.throttle.clamp(-1.0, 1.0),
            );
            let bad = (new - old).abs() < 0.5
                || next.boost
                || ctl.boost
                || st.is_boosting
                || st.is_flipping
                || off_air(&st)
                || st.phys.vel.length() > 2200.0
                || v1.length() > 2200.0
                || self.has_early(p)
                || self.air_boost.iter().any(|b| b.1 == slot);
            skip_if!(bad);
            let upd = span - self.car_ticks(car, f, true, gap).min(span);
            skip_if!(upd < 2 || self.may_touch(slot, v1, upd));
            let (fwd, n) = (air_fwd(&st, rot), upd as f32);
            let chg = v1 - st.phys.vel - Vec3A::new(0.0, 0.0, -650.0) * n / 120.0;
            let k = ((chg.dot(fwd) * 120.0 / AIR_THROTTLE - n * new) / (old - new))
                .round()
                .clamp(0.0, n) as u64;
            when!(k < upd => { self.air_throttle.push((start + k + 1, slot, next.throttle)); self.diag.air_throttle_switches += 1; });
        }
    }

    fn plan_jump_release(&mut self, cars: &[Nc<'a>], (f, span, gap): Span, sws: &Sw<'a>) {
        const HOLD: f32 = 4375.0 / 3.0;
        let (start, fr) = (self.now(), fi(f));
        for &car in cars {
            let_or!(Some(p) = self.active_player(car.life) => continue);
            let (slot, st, ctl) = (p.get(), *self.st(p.get()), *self.ctl(p.get()));
            skip_if!(!ctl.jump || !st.is_jumping || st.is_demoed);
            let (leads, upd) = (
                self.leads(car.life),
                span - self.car_ticks(car, f, true, gap).min(span),
            );
            let rel = car.inputs.jump_active_raw.as_ref().is_some_and(|v| {
                let d = fr.get().saturating_sub(v.frame.get());
                v.value % 2 == 0
                    && (v.frame == fr || (leads && d <= 20) || (!leads && upd >= 3 && d <= 16))
            });
            let_or!((Some(v1), Some(&rot)) = (fvec(&car.body.linear_velocity, fr), fresh(&car.body.rotation, fr)) => continue);
            let hold_p = self
                .pend
                .iter()
                .any(|d| d.player == p && d.hold_until.is_some_and(|h| h > start));
            skip_if!(!rel || self.has_j_sched(p, start) || hold_p);
            let end = start + upd;
            let press_in = self
                .pend
                .iter()
                .any(|d| d.player == p && d.start_tick <= end)
                || self.def.iter().any(|d| d.player == p && d.from <= end)
                || self.early.iter().any(|x| x.player == p && x.tick <= end);
            skip_if!(leads && press_in);
            let (left, least) = (
                u64::from(24u32.saturating_sub(st.jump_ticks)),
                u64::from(3u32.saturating_sub(st.jump_ticks)),
            );
            skip_if!(upd < 1 || left == 0);
            let chosen = if st.is_on_ground() || u::wheels(&st) || self.may_touch(slot, v1, upd) {
                skip_if!(press_in || self.air_boost.iter().any(|b| b.1 == slot));
                let_or!(Some(pos) = fvec(&car.body.position, fr) => continue);
                let tgt = (upd, pos, v1, car.life, sws, leads);
                self.sw_sim(slot, &tgt, least..upd.min(left), upd, |c, s, k| {
                    c.jump = s <= k
                })
            } else if least < upd {
                let (up, n) = (
                    (st.phys.rot_mat.z_axis + rquat(rot).z_axis).normalize_or_zero(),
                    upd as f32,
                );
                let k = (((v1 - st.phys.vel).dot(up) * 120.0 + n * 650.0 * up.z) / HOLD)
                    .round()
                    .clamp(least as f32, n) as u64;
                (k < upd && k < left).then_some(k)
            } else {
                None
            };
            if let Some(k) = chosen {
                self.jump_rel.push((start + k + 1, slot));
                when!(leads => self.lead_rel.retain(|&(_, s)| s != slot));
                self.diag.jump_releases_timed += 1;
            } else if leads {
                self.lead_rel.retain(|&(t, s)| s != slot || t > end);
            }
        }
    }

    fn sw_sim(
        &self,
        slot: usize,
        tgt: &SimTarget<'a>,
        c: Range<u64>,
        def: u64,
        set: impl Fn(&mut CarControls, u64, u64),
    ) -> Option<u64> {
        let (k, cost) = self.best_sim(slot, tgt, c, def, set);
        (k != def && cost < 10.0).then_some(k)
    }

    fn best_sim(
        &self,
        slot: usize,
        tgt: &SimTarget<'a>,
        c: Range<u64>,
        def: u64,
        set: impl Fn(&mut CarControls, u64, u64),
    ) -> (u64, f32) {
        let (start, (upd, t_pos, t_vel, life, sw, leads)) = (self.now(), *tgt);
        let as_ = self
            .as_
            .iter()
            .rev()
            .find(|s| s.player.get() == slot && s.end_tick > start);
        let gs = self
            .gs
            .iter()
            .rev()
            .find(|(p, s)| p.get() == slot && s.end_tick > start && !s.jump_only);
        let cost = |k: u64| {
            let mut copy = self.arena.clone();
            for step in 1..=upd {
                let (mut ctl, on_g) = (
                    *copy.get_car_controls(slot),
                    copy.get_car_state(slot).is_on_ground(),
                );
                for &(_, c) in sw
                    .iter()
                    .filter(|&&(at, xc)| xc.life == life && step == at + 1)
                {
                    self.net_sw(&mut ctl, slot, network_controls(c), on_g, leads);
                }
                if let Some((_, g)) = gs
                    && g.end_tick >= start + step
                    && let Some(e) = g.entries.iter().rev().find(|e| e.0 <= start + step)
                {
                    (ctl.throttle, ctl.steer, ctl.handbrake, ctl.boost) = (e.1, e.2, e.3, e.4);
                }
                if let Some(s) = as_
                    && s.end_tick >= start + step
                    && let Some(&(_, air)) = s.entries.iter().rev().find(|e| e.0 <= start + step)
                {
                    (ctl.pitch, ctl.yaw, ctl.roll) = (air.pitch, air.yaw, air.roll);
                }
                set(&mut ctl, step, k);
                copy.set_car_controls(slot, ctl);
                copy.step_tick();
            }
            let phys = copy.get_car_state(slot).phys;
            (phys.pos - t_pos).length() + 0.1 * (phys.vel - t_vel).length()
        };
        let mut best = (def, cost(def));
        for k in c.filter(|&k| k != def) {
            let c = cost(k);
            when!(c < best.1 - 1e-4 => best = (k, c));
        }
        best
    }

    fn plan_lead_releases(&mut self, cars: &[Nc<'a>], f: usize, gap: u64) {
        let (start, fr) = (self.now(), fi(f));
        for &car in cars {
            let_or!(Some(p) = self.active_player(car.life) => continue);
            skip_if!(!self.leads(car.life));
            let (slot, st) = (p.get(), self.st(p.get()));
            skip_if!(
                !feven(&car.inputs.jump_active_raw, fr)
                    || !self.ctl(slot).jump
                    || !st.is_jumping
                    || st.is_demoed
            );
            let_or!(Some(shift) = self.inference.control_shift(car.life) => continue);
            let at = (gap / 2).saturating_sub(2) + shift as u64;
            self.lead_rel.retain(|&(_, s)| s != slot);
            self.lead_rel.push((start + at + 1, slot));
        }
    }

    fn press_early(&mut self, sim_tick: u64) {
        for i in 0..self.early.len() {
            let press = self.early[i];
            let (slot, mut ctl) = (press.player.get(), *self.ctl(press.player.get()));
            let st = *self.st(slot);
            if sim_tick + 1 == press.tick {
                ctl.jump = false;
            } else if sim_tick == press.tick {
                let ready = match press.kind {
                    EarlyKind::Jump => st.is_on_ground() && !st.has_jumped,
                    EarlyKind::DoubleJump => {
                        !st.is_on_ground() && !st.has_double_jumped && !st.has_flipped
                    }
                    EarlyKind::Dodge { .. } => !st.is_on_ground() && !st.has_flipped,
                };
                when!(ready && press.kind != EarlyKind::Jump && st.prev_controls().jump => {
                    self.edit_ctl(slot, |c| c.jump = false);
                    self.early[i].tick += 1;
                    continue;
                });
                skip_if!(!ready);
                ctl.jump = true;
                when!(press.kind != EarlyKind::Jump => { let (p, y) = press.kind.dir(); (ctl.pitch, ctl.yaw, ctl.roll) = (p, y, 0.0); });
                sources(&mut self.ctl_src, slot).0 = AirControlSource::Press;
                self.early[i].applied = true;
                when!(press.kind != EarlyKind::Jump => self.act_presses.insert(slot));
            } else if press.applied
                && press.kind == EarlyKind::Jump
                && sim_tick > press.tick
                && sim_tick <= press.update_tick
            {
                ctl.jump = true;
            } else if press.applied && sim_tick == press.tick + 1 && press.kind != EarlyKind::Jump {
                ctl.jump = false;
            } else {
                continue;
            }
            self.set_ctl(slot, ctl);
        }
    }

    fn press_deferred(&mut self, sim_tick: u64) {
        self.def.retain(|d| d.until >= sim_tick);
        let mut done = Vec::new();
        for i in 0..self.def.len() {
            let d = self.def[i];
            skip_if!(sim_tick < d.from);
            let (slot, st) = (d.player.get(), *self.st(d.player.get()));
            skip_if!(st.is_on_ground() || st.has_flipped || st.is_demoed);
            when!(d.pitch == 0.0 && d.yaw == 0.0 && st.has_double_jumped => { done.push(i); continue; });
            when!(st.prev_controls().jump => { self.edit_ctl(slot, |c| c.jump = false); continue; });
            when!(!st.has_jumped => self.arena.edit_car_state(slot, |s| s.has_jumped = true));
            self.edit_ctl(slot, |c| {
                (c.jump, c.pitch, c.yaw, c.roll) = (true, d.pitch, d.yaw, 0.0)
            });
            sources(&mut self.ctl_src, slot).0 = AirControlSource::Press;
            self.act_presses.insert(slot);
            done.push(i);
        }
        done.into_iter().rev().for_each(|i| {
            self.def.remove(i);
        });
    }

    fn record_tick(&mut self) {
        let slots = self.players.len();
        let cars = (0..slots).map(|slot| {
            let mut car = *self.st(slot);
            car.controls = *self.ctl(slot);
            when!(u8::try_from(slot).is_ok_and(|p| self.holds.spawning.contains_key(&PlayerIndex(p))) => set_demo(&mut car, false));
            car
        }).collect();
        let control_sources = (0..slots)
            .map(|slot| *sources(&mut self.ctl_src, slot))
            .collect();
        self.stepped.push(TickRecord {
            sim_tick: self.now(),
            ball: *self.arena.get_ball_state(),
            cars,
            control_sources,
        });
    }

    fn drive_ground_schedules(&mut self, sim_tick: u64) {
        for i in 0..self.gs.len() {
            let (player, sched) = &self.gs[i];
            skip_if!(
                self.pend
                    .iter()
                    .any(|d| d.player == *player && sim_tick >= d.start_tick)
            );
            let_or!(Some(&e) = sched.entries.iter().rev().find(|e| e.0 <= sim_tick) => continue);
            let slot = player.get();
            let (st, mut ctl) = (*self.st(slot), *self.ctl(slot));
            let sj =
                |j: bool| j && (st.is_on_ground() || (st.is_jumping && st.prev_controls().jump));
            when!(sched.jump_only => { ctl.jump = e.5.map(sj).unwrap_or(ctl.jump); self.set_ctl(slot, ctl); continue; });
            (ctl.throttle, ctl.steer, ctl.handbrake, ctl.boost) = (e.1, e.2, e.3, e.4);
            if_let!(Some(j) = e.5 => ctl.jump = sj(j));
            self.set_ctl(slot, ctl);
            sources(&mut self.ctl_src, slot).1 = GroundControlSource::Schedule;
        }
    }

    fn press_dodges(&mut self, sim_tick: u64) {
        let mut pressed = Vec::new();
        for i in 0..self.pend.len() {
            let slot = self.pend[i].player.get();
            when!(sim_tick == self.pend[i].start_tick && self.st(slot).prev_controls().jump && !self.st(slot).is_on_ground() => {
                let d = &mut self.pend[i];
                (d.start_tick, d.end_tick) = (d.start_tick + 1, d.end_tick.max(d.start_tick + 1));
                self.edit_ctl(slot, |c| c.jump = false);
            });
        }
        for i in 0..self.pend.len() {
            let d = self.pend[i];
            let slot = d.player.get();
            when!(sim_tick == d.start_tick && self.st(slot).is_on_ground() => {
                self.def.push(DeferredDodge { player: d.player, life: d.life, pitch: d.pitch, yaw: d.yaw, from: 0, until: sim_tick + 60 });
                continue;
            });
            let st = self.st(slot);
            let keep_h = d.hold_until.is_some_and(|h| sim_tick <= h)
                && sim_tick + 1 < d.start_tick
                && st.is_jumping
                && st.jump_ticks < 24
                && st.prev_controls().jump;
            when!(sim_tick != d.start_tick && self.as_.iter().any(|s| s.player == d.player) => {
                when!(sim_tick < d.start_tick => self.edit_ctl(slot, |c| c.jump = keep_h));
                continue;
            });
            let cur = *self.ctl(slot);
            let mut ctl = CarControls {
                throttle: cur.throttle,
                steer: cur.steer,
                boost: cur.boost,
                handbrake: cur.handbrake,
                jump: keep_h,
                ..d.base
            };
            if sim_tick < d.start_tick {
                skip_if!(self.gs.iter().any(|(p, _)| *p == d.player));
            } else if sim_tick == d.start_tick {
                skip_if!(st.is_flipping);
                (ctl.jump, ctl.pitch, ctl.yaw, ctl.roll) = (true, d.pitch, d.yaw, 0.0);
                pressed.push(slot);
            } else {
                ctl.pitch = d.cancel * st.flip_rel_torque.y.signum();
            }
            self.set_ctl(slot, ctl);
            *sources(&mut self.ctl_src, slot) =
                (AirControlSource::Dodge, GroundControlSource::Dodge);
        }
        self.act_presses.extend(pressed);
    }

    fn update_ball(&mut self, ctx: &mut FrameContext, body: &crate::decode::NetworkBody) {
        let mut ball = *self.arena.get_ball_state();
        when!(ctx.simulated && self.ball_initialized => ctx.predictions.push(Prediction { car: None, phys: ball.phys, is_on_ground: None }));
        let new = !self.ball_initialized;
        let mut applied = u::apply_update(&mut ball.phys, body, ctx.index, new);
        if body
            .linear_velocity
            .as_ref()
            .is_some_and(|v| new || v.frame == ctx.index)
        {
            ball.phys.vel = u::packet_ball_velocity(ball.phys.vel);
        }
        if_let!(Some(chg) = u::zero_sleep(&mut ball.phys, body, ctx.index) => {
            applied |= chg;
            ctx.sleeping_velocity_zeroed.push(None);
            self.diag.sleeping_ball_updates += 1;
        });
        when!(applied => self.arena.set_ball_state(ball));
        self.ball_initialized = true;
    }

    fn output(
        &mut self,
        f: &NetworkFrame,
        (ctx, replay_tick): (FrameContext, u64),
        (events, applied_ticks): (Vec<SimEvent>, Vec<AppliedTick>),
    ) -> SimulatedFrame {
        let (off, index) = (replay_tick as i64 - self.now() as i64, f.index);
        let tick_r = |t| (t as i64 + off).max(0) as u64;
        let fitted = ctx
            .fitted
            .iter()
            .map(|&(player, t, kind)| FittedInput {
                player,
                replay_tick: tick_r(t),
                kind,
            })
            .collect();
        let mut state = self.arena.get_arena_state();
        for (info, car) in &mut state.cars {
            when!(u8::try_from(info.idx).is_ok_and(|p| self.holds.spawning.contains_key(&PlayerIndex(p))) => set_demo(car, false));
        }
        let lives = f
            .current_cars()
            .into_iter()
            .chain(f.cars.iter().filter(|c| c.player.is_none()))
            .filter_map(|c| self.active_player(c.life).map(|p| (p, c.life.created)))
            .collect();
        let pickups = f
            .pad_records
            .iter()
            .filter(|r| !r.repeat && r.picked_up_raw != 255)
            .filter_map(|r| {
                let player = self
                    .players
                    .by_actor
                    .get(&r.instigator_car?)
                    .map(|&(p, _)| p);
                Some(PickupMatch {
                    pad: r.pad,
                    pad_index: self.pads.index_of(r.pad),
                    player,
                })
            })
            .collect();
        let car_players = f
            .cars
            .iter()
            .filter_map(|c| Some((c.life.actor, self.players.index_of(c.player.as_ref()?)?)))
            .collect();
        let mut updated_players: Vec<_> = f
            .current_cars()
            .into_iter()
            .filter(|c| fresh(&c.body.position, index).is_some())
            .filter_map(|c| self.players.index_of(c.player.as_ref()?))
            .collect();
        updated_players.sort_unstable();
        updated_players.dedup();
        let ball_updated = f
            .ball
            .as_ref()
            .is_some_and(|b| fresh(&b.position, index).is_some());
        let wrecks_held = self
            .holds
            .wrecks
            .iter()
            .map(|(&p, &(_, s))| (p, s))
            .collect();
        let spawning = self.holds.spawning.keys().copied().collect();
        let (control_sources, ticks) = (self.ctl_src.clone(), std::mem::take(&mut self.stepped));
        SimulatedFrame {
            index,
            replay_tick,
            state,
            events,
            applied_ticks,
            sleeping_velocity_zeroed: ctx.sleeping_velocity_zeroed,
            wrecks_inferred: ctx.wrecks_inferred,
            wrecks_held,
            spawning,
            car_players,
            ball_updated,
            updated_players,
            fitted,
            lives,
            pickups,
            predictions: ctx.predictions,
            control_sources,
            ticks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LEAD_MIN_SHIFT, best_kickoff_before, boost_snapshot_offset};

    #[test]
    fn best_kickoff_before_matches_unique_tick_and_rejects_ambiguous() {
        let sp: Vec<f32> = (1..=20).map(|k| k as f32 * 20.0).collect();
        for (dt, w, spd, want) in [
            (9, 5, 261.0, Some(1)),
            (9, 5, 250.0, None),
            (9, 5, 50.0, None),
            (8, 0, 263.0, Some(0)),
        ] {
            assert_eq!(best_kickoff_before(&sp, 5, dt, w, spd), want);
        }
    }

    #[test]
    fn boost_snapshot_offset_gates_and_aligns_leading_cars() {
        for (ft, sh, want) in [
            (92, LEAD_MIN_SHIFT - 1, None),
            (96, 0, None),
            (96, 8, Some(2)),
            (90, 8, Some(0)),
            (104, LEAD_MIN_SHIFT, None),
            (108, 8, None),
        ] {
            assert_eq!(boost_snapshot_offset(ft, sh, 100, 4), want);
        }
    }

    #[test]
    fn in_place_edits_preserve_unstarted_flip_clock_and_jump_blocked() {
        use glam::{Mat3A, Vec3A};
        use rocketsim::{Arena, ArenaConfig, CarControls, CarState, GameMode, Team};

        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.rng_seed = Some(0);
        let step = |arenas: &mut [&mut Arena], ctl| {
            for a in arenas.iter_mut() {
                a.set_car_controls(0, ctl);
                a.step_tick();
            }
        };
        let oct = || crate::hitbox::Hitbox::Octane.config();
        let mk = |void: bool, pos: Vec3A, vel: Vec3A, g: bool| {
            let mut a = if void {
                let mut a = Arena::new_with_config(cfg.clone());
                a.add_car(Team::Blue, oct());
                a
            } else {
                crate::testkit::make_arena(GameMode::Soccar, oct(), false)
            };
            let mut st = CarState::DEFAULT;
            st.set_contact_flags(g, [g; 4]);
            (st.phys.pos, st.phys.vel, st.phys.rot_mat) = (pos, vel, Mat3A::IDENTITY);
            a.seed_car_state(0, st);
            a.refresh_car_sticky_gate(0);
            a
        };
        let [mut clean, mut ed, mut rs] = [(); 3].map(|_| {
            mk(
                true,
                Vec3A::new(0.0, 0.0, 800.0),
                Vec3A::new(400.0, 0.0, 100.0),
                false,
            )
        });
        let pctl = CarControls {
            pitch: 1.0,
            ..CarControls::default()
        };
        for t in 1..=35 {
            step(&mut [&mut clean, &mut ed, &mut rs], pctl);
            when!(t == 4 => { ed.set_car_boost(0, 50.0); let mut s = *rs.get_car_state(0); s.boost = 50.0; rs.seed_car_state(0, s); });
            when!(t == 8 => { let se = *ed.get_car_state(0); ed.edit_car_state(0, |s| s.phys.vel = se.phys.vel); });
        }
        let [ay_c, ay_e, ay_r] = [&clean, &ed, &rs].map(|a| a.get_car_state(0).phys.ang_vel.y);
        assert_eq!(ay_e.to_bits(), ay_c.to_bits());
        assert!(ay_e.abs() > 1.0 && (ay_r - ay_c).abs() > 1.0);

        bail_if!(!crate::testkit::load_soccar_meshes());
        let (sp, sv) = (Vec3A::new(0.0, 0.0, 22.0), Vec3A::new(500.0, 0.0, -340.0));
        let (mut ge, mut gs) = (mk(false, sp, sv, true), mk(false, sp, sv, true));
        let mut ctrl = CarControls {
            throttle: 1.0,
            ..CarControls::default()
        };
        for t in 0..=10 {
            ctrl.jump = t == 0 || t == 10;
            when!(t == 9 => {
                assert!(!ge.get_car_state(0).has_jumped && ge.get_car_state(0).is_on_ground());
                ge.set_car_boost(0, 77.0);
                let cur = *ge.get_car_state(0);
                ge.edit_car_state(0, |s| s.phys.pos = cur.phys.pos);
                let mut cs = *gs.get_car_state(0);
                cs.boost = 77.0;
                gs.seed_car_state(0, cs);
            });
            step(&mut [&mut ge, &mut gs], ctrl);
        }
        assert!(!ge.get_car_state(0).is_jumping && !ge.get_car_state(0).has_jumped);
        assert!(gs.get_car_state(0).is_jumping && gs.get_car_state(0).has_jumped);
    }
}
