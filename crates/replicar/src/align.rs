//! Contact alignment: shifting car/ball update runs so simulated hits match the next ball update.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::{Mat3A, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarControls, CarState,
    GameMode, Team,
};

use crate::annotate::{Annotator, ball_intervals};
use crate::decode::{CarLife, NetworkBody, NetworkFrame, NetworkInputs, NetworkReplay, PlayerKey};
use crate::hitbox::Hitbox;
use crate::infer::{FittedInference, InferenceOptions};
use crate::simulate::{Simulation, SimulationOptions, simulate};
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};
use crate::{Error, Meshes};

macro_rules! blk { ($($t:tt)*) => { $($t)* }; }
blk! {
    const SHIFTS: std::ops::RangeInclusive<i64> = -3..=3;
    const TIE: f32 = 10.0; const SOFT_MIN_GAIN: f32 = 80.0; const MAX_RESIDUAL: f32 = 100.0;
    const POS_W: f32 = 8.0; const ANG_W: f32 = 6.0; const CTL_BASE: i64 = 64;
}

macro_rules! tstructs {
    ($($(#[$d:meta])* $s:ident $(<$lt:lifetime>)? ($($t:ty),+ $(,)?));+ $(;)?) => {
        $($(#[$d])* struct $s $(<$lt>)? ($($t),+);)+
    };
}
macro_rules! mk {
    ($s:ident; $($f:ident: $v:expr),+; ..$d:expr) => { $s { $($f: $v,)+ ..$d } };
    ($s:ident; $($f:ident: $v:expr),+) => { $s { $($f: $v),+ } };
}

/// What the alignment did.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AlignmentSummary {
    pub contacts: usize,
    pub fitted: usize,
    pub shifted: usize,
    pub shifts: BTreeMap<i64, usize>,
    pub moved_runs: usize,
}

type Contact = (usize, usize, i64, i64, i64, usize);
type BStats = (usize, i64, f64, f64);

tstructs! {
    #[derive(Debug, Clone, Copy)] Update(Vec3A, Vec3A, Mat3A, Vec3A, bool);
    CarSnap(
        usize, CarLife, usize, Hitbox, bool, i64, u64, Option<u64>, CarState, CarControls
    );
    Scene<'a>(
        i64, i64, Update, Update, BallState, CarState, &'a [CarSnap], &'a [usize], &'a CtlLookup
    );
    Vote(Option<usize>, Option<usize>, bool, CarLife, usize, i64, i64, f32, f32);
    SimData(
        Simulation, Vec<Contact>, Vec<(u64, Vec<CarState>)>, CtlLookup,
        Vec<Vec<(i64, u64, CarState)>>,
    );
    Ctx<'a>(&'a [NetworkFrame], &'a UpdateTicks, &'a SimData, f64);
    CtlLookup(usize, Vec<Vec<Option<CarControls>>>, Vec<HashMap<i64, CarControls>>);
}

blk! {
impl Update {
    fn at(body: &NetworkBody, fr: usize) -> Option<Self> {
        macro_rules! fv { ($o:expr) => {
            $o.as_ref().filter(|v| v.frame.get() == fr).map(|v| v.value)
        }; }
        let (p, v, r, a) = (fv!(body.position)?, fv!(body.linear_velocity)?,
            fv!(body.rotation)?, fv!(body.angular_velocity_raw));
        Some(Self(p.into(), v.into(), Mat3A::from_quat(quaternion(r)?),
            Vec3A::from(a.unwrap_or([0.0; 3])) * 0.01, a.is_some()))
    }
    fn ball(self) -> BallState {
        let mut b = BallState::default();
        (b.phys.pos, b.phys.vel, b.phys.rot_mat, b.phys.ang_vel) = (self.0, self.1, self.2, self.3);
        b
    }
    fn on_car(self, mut c: CarState) -> CarState {
        (c.phys.pos, c.phys.vel, c.phys.rot_mat, c.phys.ang_vel) = (self.0, self.1, self.2, self.3);
        c
    }
}
fn fb_ctl(i: &NetworkInputs) -> CarControls {
    mk!(CarControls; throttle: i.throttle.as_ref().map_or(0.0, |v| v.value),
        steer: i.steer.as_ref().map_or(0.0, |v| v.value),
        handbrake: i.handbrake.as_ref().is_some_and(|v| v.value),
        boost: i.boost_active_raw.as_ref().is_some_and(|v| v.value % 2 == 1);
        ..CarControls::default())
}
fn consensus_median(sh: &mut [i64]) -> Option<i64> {
    sh.sort_unstable();
    let m = sh[sh.len() / 2];
    (m != 0 && sh.iter().filter(|&&s| (s - m).abs() <= 1).count() * 4 >= sh.len() * 3).then_some(m)
}
fn clamp_before(tf: i64, prev: Option<i64>, st: i64) -> u32 {
    (tf - st).clamp(0, prev.map_or(i64::MAX, |p| (tf - p).max(0))) as u32
}
fn ball_residual(end: &BallState, tgt: Update) -> Option<(f32, f32)> {
    let ve = (end.phys.vel - tgt.1).length();
    let ae = if tgt.4 { (end.phys.ang_vel - tgt.3).length() } else { 0.0 };
    let cost = ve + POS_W * (end.phys.pos - tgt.0).length() + ANG_W * ae;
    (ve.is_finite() && cost.is_finite()).then_some((cost, ve))
}
fn can_early_exit(c: f32) -> bool { c.is_finite() && c <= TIE }
fn select_shift(res: &[(i64, f32, f32, i64)]) -> Option<(i64, f32, f32)> {
    res.iter().any(|r| r.3 == 0).then_some(())?;
    let s0 = res.iter().filter(|r| r.0 == 0).map(|r| r.1).min_by(f32::total_cmp)?;
    let &(_, bc, bv, _) = res.iter().min_by(|a, b| a.1.total_cmp(&b.1))?;
    (bv <= MAX_RESIDUAL).then_some(())?;
    let ch = if s0 <= bc + TIE { 0 } else if s0 - bc >= 30.0 {
        res.iter().filter(|r| r.1 <= bc + TIE).min_by(|a, b| {
            a.3.cmp(&b.3).then(a.0.abs().cmp(&b.0.abs())).then(a.1.total_cmp(&b.1))
        }).map_or(0, |r| r.0)
    } else { return None };
    Some((ch, bv, if ch == 0 { 0.0 } else { s0 - bc }))
}
fn select_secondary(joint: &[(i64, i64, f32, f32)]) -> Option<(i64, f32, f32)> {
    let proj: Vec<_> = joint.iter().map(|&(s0, s1, c, v)| (s1, c, v, s0.abs() + s1.abs()))
        .collect();
    let (ch, bv, gain) = select_shift(&proj)?;
    if ch != 0 { return Some((ch, bv, gain)); }
    let nb = |t: i64| joint.iter().filter(|r| r.1 == t).map(|r| r.2).min_by(f32::total_cmp);
    let (z, l, r) = (nb(0)?, nb(-1)?, nb(1)?);
    (l > z + TIE && r > z + TIE).then_some((0, bv, 0.0))
}
fn light_cfg(mode: GameMode) -> ArenaConfig {
    let mut cfg = ArenaConfig::new(mode);
    (cfg.mem_weight_mode, cfg.mutators.boost_pads_enabled) = (ArenaMemWeightMode::Balanced, false);
    if !matches!(mode, GameMode::TheVoid) { cfg.custom_boost_pads = Some(vec![
        mk!(BoostPadConfig; pos: Vec3A::new(0.0, 0.0, -10_000.0), is_big: false),
    ]); }
    cfg
}
fn warmed_arena(mode: GameMode, cars: &[(Hitbox, bool)]) -> Arena {
    let mut a = Arena::new_with_config(light_cfg(mode));
    for _ in 0..crate::restore::EXTRA_HIT_WARMUP_TICKS { a.step_tick(); }
    for &(hb, same) in cars {
        a.add_car(if same { Team::Blue } else { Team::Orange }, hb.config());
    }
    a
}
fn cached_arena<'a>(
    cache: &'a mut HashMap<Vec<(Hitbox, bool)>, Arena>, key: &[(Hitbox, bool)], mode: GameMode,
) -> &'a mut Arena {
    cache.entry(key.to_vec()).or_insert_with(|| warmed_arena(mode, key))
}
fn rebase_hit(hit: Option<u64>, src: u64, tick: u64) -> Option<u64> {
    hit.and_then(|lt| tick.checked_sub(src.checked_sub(lt)?))
}
fn remap_bump(cs: &mut CarState, local: &[usize]) {
    let Some(gv) = cs.bump_cooldown_victim else { return };
    if let Some(lv) = local.iter().position(|&p| p == gv) { cs.bump_cooldown_victim = Some(lv); }
    else { (cs.bump_cooldown_victim, cs.bump_cooldown_timer) = (None, 0.0); }
}
fn ball_pref(ba: &mut Arena, pref: &mut Vec<BallState>, ball_a: Update, ta: i64, tgt: i64) {
    if tgt < ta { return; }
    let need = (tgt - ta) as usize + 1;
    if pref.is_empty() {
        ba.clear_persistent_manifolds(); ba.set_ball_state(ball_a.ball());
        pref.push(*ba.get_ball_state());
    }
    while pref.len() < need { ba.step_tick(); pref.push(*ba.get_ball_state()); }
}
fn bstats(
    entries: &[(FrameIndex, i64)], start: i64,
    rt: impl Fn(usize) -> f64, win: impl Fn(usize) -> f64,
) -> BStats {
    let (mut oob, mut mo, mut mr, mut viol) = (0usize, 0i64, f64::INFINITY, 0.0f64);
    for &(fr, k) in entries {
        let f = fr.get();
        let tf = rt(f).round() as i64;
        let gap = if f == 0 { win(0).round() as i64 }
            else { (tf - rt(f - 1).round() as i64).max(0) };
        let lag = tf - (start + k);
        if lag < 0 { (oob, mo) = (oob + 1, mo.max(-lag)); }
        else if lag > gap { (oob, mo) = (oob + 1, mo.max(lag - gap)); }
        let rl = rt(f) - (start + k) as f64;
        (mr, viol) = (mr.min(rl), viol + (-rl).max(0.0) + (rl - win(f)).max(0.0));
    }
    (oob, mo, mr, viol)
}
impl CtlLookup {
    fn get(&self, p: usize, key: i64, fb: CarControls) -> CarControls {
        match usize::try_from(key + CTL_BASE).ok().filter(|&i| i < self.0) {
            Some(i) => self.1.get(p).and_then(|v| v[i]).unwrap_or(fb),
            None => self.2.get(p).and_then(|m| m.get(&key).copied()).unwrap_or(fb),
        }
    }
}
fn prep_arena(a: &mut Arena, n: usize) {
    a.clear_persistent_manifolds();
    for i in 0..n { a.reset_car_transient_contacts(i); }
}
fn seed_car(a: &mut Arena, i: usize, c: &CarSnap, loc: Option<&[usize]>) {
    let mut cs = c.8;
    cs.last_extra_hit_tick = rebase_hit(c.7, c.6, a.tick_count());
    if let Some(l) = loc { remap_bump(&mut cs, l); }
    a.seed_car_state(i, cs); a.refresh_car_sticky_gate(i);
}
fn eval_multi(ma: &mut Arena, sc: &Scene<'_>, sh: &[i64]) -> Option<(f32, f32)> {
    let sh_i = |i: usize| sh.get(i).copied().unwrap_or(0);
    let mut t0 = sc.0;
    for (i, c) in sc.6.iter().enumerate() {
        let ot = c.5 + sh_i(i); (ot < sc.1).then_some(())?; t0 = t0.min(ot);
    }
    (sc.1 - t0 <= 64).then_some(())?;
    prep_arena(ma, sc.6.len());
    if t0 < sc.0 { ma.set_ball_state(sc.4); }
    for (i, c) in sc.6.iter().enumerate() {
        if t0 < c.5 + sh_i(i) {
            let mut pc = sc.5;
            if i > 0 { pc.phys.pos.x += 250.0 * i as f32 * if pc.phys.pos.x > 0.0 { -1.0 }
                else { 1.0 }; }
            ma.seed_car_state(i, pc);
        }
    }
    for t in t0..sc.1 {
        if t == sc.0 { ma.set_ball_state(sc.2.ball()); }
        for (i, c) in sc.6.iter().enumerate() {
            let s = sh_i(i);
            if t == c.5 + s { seed_car(ma, i, c, Some(sc.7)); }
            ma.set_car_controls(i, if t >= c.5 + s { sc.8.get(c.0, t - s, c.9) }
                else { CarControls::default() });
        }
        ma.step_tick();
    }
    ball_residual(ma.get_ball_state(), sc.3)
}
fn eval_single(
    a: &mut Arena, pref: &[BallState], sc: &Scene<'_>, shift: i64,
) -> Option<(f32, f32)> {
    let (p, tc) = (&sc.6[0], sc.6[0].5 + shift);
    (tc < sc.1).then_some(())?;
    prep_arena(a, 1);
    a.set_ball_state(if sc.0 <= tc { pref[(tc - sc.0) as usize] } else { sc.4 });
    seed_car(a, 0, p, None);
    for t in tc..sc.1 {
        if t == sc.0 && sc.0 > tc { a.set_ball_state(sc.2.ball()); }
        a.set_car_controls(0, sc.8.get(p.0, t - shift, p.9));
        a.step_tick();
    }
    ball_residual(a.get_ball_state(), sc.3)
}
fn strong_soft(votes: &[(i64, f32, f32)]) -> Option<i64> {
    let mut sh: Vec<i64> = votes.iter().map(|v| v.0).collect();
    let med = consensus_median(&mut sh)?;
    votes.iter().any(|&(s, vel, gain)| (s - med).abs() <= 1 && vel <= 60.0
        && gain >= SOFT_MIN_GAIN).then_some(med.signum())
}
fn collect_data(
    net: &NetworkReplay, ticks: &UpdateTicks, meshes: &Meshes,
    inf: InferenceOptions, opts: &SimulationOptions,
) -> Result<SimData, Error> {
    let wh = Withheld(opts.withheld.as_deref());
    let first_inf = mk!(InferenceOptions; air_schedules: false, input_fits: false; ..inf);
    let mut first = FittedInference::new(net, Some(ticks), first_inf, wh);
    let mut ann = Annotator::new(ball_intervals(&net.frames, ticks, wh));
    let frs = &net.frames;
    let t0 = f64::from(frs.first().map_or(0.0, |f| f.time));
    let t1 = f64::from(frs.last().map_or(0.0, |f| f.time));
    let slots = (((t1 - t0) * 120.0).round() as i64 + CTL_BASE + 256).max(256) as usize;
    let (mut contacts, mut states, mut upd) =
        (Vec::new(), Vec::with_capacity(frs.len()), Vec::new());
    let (mut dense, mut oob) = (Vec::new(), Vec::new());
    let sim = simulate(net, Some(ticks), &mut first, meshes, opts.clone(), |fr| {
        contacts.extend(ann.annotate(&fr).ball_contacts.into_iter().filter_map(|c| {
            c.player.map(|p| (c.frame_a, fr.index.get(), c.replay_tick as i64,
                c.tick_from as i64, c.tick_to as i64, usize::from(p.0)))
        }));
        let off = fr.replay_tick as i64 - fr.state.tick_count as i64;
        if upd.len() < fr.state.cars.len() { upd.resize_with(fr.state.cars.len(), Vec::new); }
        for rec in &fr.ticks {
            let (rt, nc) = (rec.sim_tick as i64 + off, rec.cars.len());
            if dense.len() < nc {
                dense.resize_with(nc, || vec![None; slots]);
                oob.resize_with(nc, HashMap::new);
            }
            let slot = usize::try_from(rt + CTL_BASE).ok().filter(|&i| i < slots);
            for (p, c) in rec.cars.iter().enumerate() {
                if let Some(i) = slot { dense[p][i] = Some(c.controls); }
                else { oob[p].insert(rt, c.controls); }
            }
            for &pl in &fr.updated_players {
                if let Some(c) = rec.cars.get(pl.get()) {
                    upd[pl.get()].push((rt, rec.sim_tick, *c));
                }
            }
        }
        for &pl in &fr.updated_players {
            if let Some((_, c)) = fr.state.cars.get(pl.get()) {
                upd[pl.get()].push((fr.replay_tick as i64, fr.state.tick_count, *c));
            }
        }
        states.push((fr.state.tick_count, fr.state.cars.iter().map(|(_, c)| *c).collect()));
    })?;
    upd.iter_mut().for_each(|v: &mut Vec<(i64, u64, CarState)>| v.sort_by_key(|e| e.0));
    Ok(SimData(sim, contacts, states, CtlLookup(slots, dense, oob), upd))
}
impl Ctx<'_> {
    fn rtick(&self, f: usize) -> f64 { (f64::from(self.0[f].time) - self.3) * 120.0 }
    fn tl(&self, f: usize) -> i64 { self.rtick(f).round() as i64 }
    fn win(&self, f: usize) -> f64 {
        if f == 0 { f64::from(self.0[0].delta * 120.0).max(1.0) }
        else { self.rtick(f) - self.rtick(f - 1) }
    }
    fn bef_at(&self, f: usize, st: i64) -> u32 {
        clamp_before(self.tl(f), f.checked_sub(1).map(|p| self.tl(p)), st)
    }
    fn cur_life(&self, fb: usize, k: &PlayerKey) -> Option<CarLife> {
        self.0[fb].current_cars().into_iter().find(|c| c.player.as_ref() == Some(k)).map(|c| c.life)
    }
    fn find_upd(
        &self, life: CarLife, fa: usize, fb: usize, hit: i64, cap: Option<i64>,
    ) -> Option<(usize, i64, &crate::decode::NetworkCar, Update)> {
        let mut g = fb;
        loop {
            if let Some(c) = self.0[g].cars.iter().find(|c| c.life == life)
                && let Some(u) = Update::at(&c.body, g)
            {
                let gap = (self.tl(g) - self.tl(g.saturating_sub(1))).max(0) as u32;
                let bef = self.1.cars.get(&(life, FrameIndex(g as u32))).copied()
                    .or(self.1.car_median.get(g).copied().flatten()).unwrap_or(gap / 2);
                let tk = self.tl(g) - i64::from(bef);
                if tk <= hit + 1 && cap.is_none_or(|tb| tk < tb) {
                    return (hit - tk <= 14).then_some((g, tk, c, u));
                }
            }
            if g == 0 || self.tl(fa) - self.tl(g) > 24 { return None; }
            g -= 1;
        }
    }
    fn get_exp(&self, p: usize, tk: i64, g: usize) -> Option<(u64, CarState)> {
        let (st, exp) = self.2.4.get(p).and_then(|v| {
            let i = v.partition_point(|e| e.0 <= tk).checked_sub(1)?;
            (v[i].0 == tk).then_some((v[i].1, v[i].2))
        }).or_else(|| self.2.2.get(g).and_then(|(st, cs)| Some((*st, *cs.get(p)?))))
            .unwrap_or((0, CarState::default()));
        (!(st == 0 && exp.phys.pos == Vec3A::ZERO) && !exp.is_demoed).then_some((st, exp))
    }
    fn soft_cand(
        &self, entries: &[(FrameIndex, i64)], start: i64, vs: &[(i64, f32, f32)], is_car: bool,
    ) -> Option<i64> {
        let step = strong_soft(vs)?;
        if is_car && !entries.iter().all(|&(fr, _)|
            fr.get() == 0 || self.tl(fr.get()) - self.tl(fr.get() - 1) >= 2) { return None; }
        let (cand, n) = (start + step, entries.len());
        let (bs, cs) = (bstats(entries, start, |f| self.rtick(f), |f| self.win(f)),
            bstats(entries, cand, |f| self.rtick(f), |f| self.win(f)));
        let ok = cs.1 <= 1 && cs.2 >= -0.85 && if is_car {
            (cs.0 * 16 <= n || (n >= 8 && cs.0 <= 1)) && cs.3 <= bs.3 + 0.15 * n as f64
        } else { cs.0 * 25 <= n && cs.3 <= bs.3 + 0.05 * n as f64 };
        ok.then_some(cand)
    }
}
}
macro_rules! istructs { ($($s:ident { $($f:ident: $t:ty),+ $(,)? })+) => {
    $(struct $s { $($f: $t),+ })+
}; }
istructs! {
    Out { al: UpdateTicks, cd: Vec<i64>, bd: Vec<i64>, mf: BTreeSet<FrameIndex>,
        sum: AlignmentSummary }
    Work { ba_arena: Arena, single_a: HashMap<Hitbox, Arena>,
        multi_a: HashMap<Vec<(Hitbox, bool)>, Arena>, votes: Vec<Vote>, cars: Vec<CarSnap>,
        mkey: Vec<(Hitbox, bool)>, local: Vec<usize>, res: Vec<(i64, f32, f32, i64)>,
        jres: Vec<(i64, i64, f32, f32)>, pref: Vec<BallState> }
}
blk! {
impl Out {
    fn move_run(&mut self, ctx: &Ctx<'_>, i: usize, ns: i64, ball: bool) {
        self.sum.moved_runs += 1;
        if ball {
            let r = &mut self.al.ball_runs[i];
            (self.bd[i], r.start) = (self.bd[i] + ns - r.start, ns);
            for &(fr, k) in &r.entries {
                if self.al.ball_run_of.get(fr.get()).copied().flatten() == Some(i) {
                    self.al.ball[fr.get()] = Some(ctx.bef_at(fr.get(), ns + k));
                }
            }
        } else {
            let r = &mut self.al.car_runs[i];
            (self.cd[i], r.start) = (self.cd[i] + ns - r.start, ns);
            for &(fr, k) in &r.entries {
                if self.al.car_run_of.get(&(r.life, fr)) == Some(&i) {
                    self.al.cars.insert((r.life, fr), ctx.bef_at(fr.get(), ns + k));
                }
                self.mf.insert(fr);
            }
        }
    }
    fn adj<T>(
        &mut self, ctx: &Ctx<'_>, map: BTreeMap<usize, Vec<T>>, ball: bool,
        pick: impl Fn(&[(FrameIndex, i64)], i64, i64, i64, Vec<T>) -> Option<i64>,
    ) {
        for (i, vs) in map {
            let (entries, st, lo, hi) = if ball {
                let r = &self.al.ball_runs[i]; (&r.entries[..], r.start, r.lo, r.hi)
            } else {
                let r = &self.al.car_runs[i]; (&r.entries[..], r.start, r.lo, r.hi)
            };
            if let Some(ns) = pick(entries, st, lo, hi, vs) { self.move_run(ctx, i, ns, ball); }
        }
    }
    fn adj_med(&mut self, ctx: &Ctx<'_>, map: BTreeMap<usize, Vec<i64>>, ball: bool) {
        self.adj(ctx, map, ball, |_, st, lo, hi, mut sh| {
            consensus_median(&mut sh).map(|m| (st + m).clamp(lo, hi)).filter(|&s| s != st)
        });
    }
    fn adj_soft(&mut self, ctx: &Ctx<'_>, map: BTreeMap<usize, Vec<(i64, f32, f32)>>, ball: bool) {
        self.adj(ctx, map, ball, |e, st, _, _, vs| ctx.soft_cand(e, st, &vs, !ball));
    }
}
impl Work {
    fn reset_fit(&mut self) {
        self.mkey.clear(); self.local.clear(); self.res.clear(); self.jres.clear();
    }
    fn push_snap(
        &mut self, ctx: &Ctx<'_>, sp: (usize, &PlayerKey, Hitbox, bool),
        win: (usize, usize, i64), cap: Option<i64>,
    ) -> Option<()> {
        let life = ctx.cur_life(win.1, sp.1)?;
        let (g, tk, car, u) = ctx.find_upd(life, win.0, win.1, win.2, cap)?;
        let (src, exp) = ctx.get_exp(sp.0, tk, g)?;
        let hit_tk = exp.last_extra_hit_tick;
        self.cars.push(CarSnap(sp.0, life, g, sp.2, sp.3, tk, src, hit_tk,
            u.on_car(exp), fb_ctl(&car.inputs)));
        Some(())
    }
    fn push_vote(
        &mut self, ticks: &UpdateTicks, br: Option<usize>, ci: usize, prim: bool,
        pick: (i64, f32, f32),
    ) {
        let c = &self.cars[ci];
        let cr = ticks.car_run_of.get(&(c.1, FrameIndex(c.2 as u32))).copied();
        self.votes.push(Vote(cr, br, prim, c.1, c.2, c.5, pick.0, pick.1, pick.2));
    }
}
fn fit_contact(
    ctx: &Ctx<'_>, w: &mut Work, out: &mut Out, &(fa, fb, hit, ta, tb, pl): &Contact,
) -> Option<()> {
    let sp = ctx.2.0.players.get(pl)?;
    (tb > ta && tb - ta <= 40).then_some(())?;
    let ba = ctx.0[fa].ball.as_ref().and_then(|b| Update::at(b, fa))?;
    let bb = ctx.0[fb].ball.as_ref().and_then(|b| Update::at(b, fb))?;
    w.cars.clear();
    w.push_snap(ctx, (pl, &sp.key, sp.hitbox, true), (fa, fb, hit), None)?;
    let ct = w.cars[0].5;
    for (q, os) in ctx.2.0.players.iter().enumerate() {
        let near = |f: usize, bp: Vec3A| ctx.2.2.get(f).and_then(|(_, cs)| cs.get(q))
            .is_some_and(|c| !c.is_demoed && (c.phys.pos - bp).length() < 550.0);
        if q != pl && (near(fa, ba.0) || near(fb, bb.0)) {
            let _ = w.push_snap(ctx, (q, &os.key, os.hitbox, os.team == sp.team),
                (fa, fb, hit), Some(tb));
        }
    }
    let (mut parked, mut parked_car) = (BallState::default(), CarState::default());
    parked.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
    if w.cars.iter().any(|c| (c.8.phys.pos - parked.phys.pos).length() < 600.0) {
        parked.phys.pos = Vec3A::new(3000.0, 4000.0, 300.0);
    }
    let sy = if ba.0.y + bb.0.y < 0.0 { 1.0 } else { -1.0 };
    parked_car.phys.pos = Vec3A::new(3200.0 * sy, 4200.0 * sy, 1600.0);
    w.reset_fit();
    w.mkey.extend(w.cars.iter().map(|c| (c.3, c.4)));
    w.local.extend(w.cars.iter().map(|c| c.0));
    let sc = Scene(ta, tb, ba, bb, parked, parked_car, &w.cars, &w.local, &ctx.2.3);
    macro_rules! scan1 { ($uc:expr, $uv:expr, |$s:ident| $e:expr) => {
        for $s in SHIFTS {
            if let Some((c, v)) = if $s == 0 { Some(($uc, $uv)) } else { $e } {
                w.res.push(($s, c, v, $s.abs()));
            }
        }
    }; }
    if w.cars.len() > 1 {
        let ma = cached_arena(&mut w.multi_a, &w.mkey, GameMode::Soccar);
        let (uc, uv) = eval_multi(ma, &sc, &[0, 0])?;
        if can_early_exit(uc) { w.res.push((0, uc, uv, 0)); } else if w.cars.len() == 2 {
            for s0 in -2..=2 {
                for s1 in -2..=2 {
                    let ev = if s0 == 0 && s1 == 0 { Some((uc, uv)) }
                        else { eval_multi(ma, &sc, &[s0, s1]) };
                    if let Some((c, v)) = ev {
                        w.res.push((s0, c, v, s0.abs() + s1.abs())); w.jres.push((s0, s1, c, v));
                    }
                }
            }
        } else { scan1!(uc, uv, |s| eval_multi(ma, &sc, &[s])); }
    } else {
        (ct < tb).then_some(())?;
        let a = w.single_a.entry(sp.hitbox)
            .or_insert_with(|| warmed_arena(GameMode::Soccar, &[(sp.hitbox, true)]));
        w.pref.clear(); ball_pref(&mut w.ba_arena, &mut w.pref, ba, ta, ct);
        let (uc, uv) = eval_single(a, &w.pref, &sc, 0)?;
        if can_early_exit(uc) { w.res.push((0, uc, uv, 0)); } else {
            ball_pref(&mut w.ba_arena, &mut w.pref, ba, ta, (ct + *SHIFTS.end()).min(tb - 1));
            scan1!(uc, uv, |s| eval_single(a, &w.pref, &sc, s));
        }
    }
    out.sum.fitted += 1;
    let br = ctx.1.ball_run_of.get(fa).copied().flatten()
        .filter(|a| ctx.1.ball_run_of.get(fb).copied().flatten() == Some(*a));
    if let Some((ch, bv, gain)) = select_shift(&w.res) {
        w.push_vote(ctx.1, br, 0, true, (ch, bv, gain));
        if ch != 0 { out.sum.shifted += 1; *out.sum.shifts.entry(ch).or_default() += 1; }
    }
    if w.cars.len() == 2 && !w.jres.is_empty()
        && !ctx.2.1.iter().any(|c| c.0 == fa && c.1 == fb && c.5 == w.cars[1].0)
        && let Some((s1, bv, gain)) = select_secondary(&w.jres)
    { w.push_vote(ctx.1, br, 1, false, (s1, bv, gain)); }
    Some(())
}
fn group_votes<T>(
    votes: &[Vote], f: impl Fn(&Vote) -> Option<(usize, T)>,
) -> BTreeMap<usize, Vec<T>> {
    let mut m: BTreeMap<usize, Vec<T>> = BTreeMap::new();
    for v in votes { if let Some((k, val)) = f(v) { m.entry(k).or_default().push(val); } }
    m
}
}

/// `ticks` with the car updates before ball contacts moved by their fitted shifts.
pub fn align_contacts(
    network: &NetworkReplay,
    ticks: &UpdateTicks,
    meshes: &Meshes,
    inference: InferenceOptions,
    options: &SimulationOptions,
) -> Result<(UpdateTicks, AlignmentSummary), Error> {
    let mut out = mk!(Out;
        al: ticks.clone(), cd: vec![0i64; ticks.car_runs.len()],
        bd: vec![0i64; ticks.ball_runs.len()], mf: BTreeSet::new(), sum: AlignmentSummary::default()
    );
    if ticks.lag_free || ticks.cars.values().all(|&t| t == 0) {
        return Ok((out.al, out.sum));
    }
    let sd = collect_data(network, ticks, meshes, inference, options)?;
    let ctx = Ctx(
        &network.frames,
        ticks,
        &sd,
        f64::from(network.frames.first().map_or(0.0, |f| f.time)),
    );
    let mut w = mk!(Work;
        ba_arena: Arena::new_with_config(light_cfg(GameMode::Soccar)),
        single_a: HashMap::new(), multi_a: HashMap::new(), votes: Vec::new(),
        cars: Vec::new(), mkey: Vec::new(), local: Vec::new(),
        res: Vec::new(), jres: Vec::new(), pref: Vec::new()
    );
    for ct in &sd.1 {
        out.sum.contacts += 1;
        let _ = fit_contact(&ctx, &mut w, &mut out, ct);
    }
    let bv = |v: &Vote| v.2.then_some(v.1).flatten();
    let cd = |o: &Out, v: &Vote| v.0.map_or(0, |r| o.cd[r]);
    let vs = &w.votes;
    let g1 = group_votes(vs, |v| Some((v.0?, v.6)));
    out.adj_med(&ctx, g1, false);
    let g2 = group_votes(vs, |v| bv(v).map(|br| (br, -(v.6 - cd(&out, v)))));
    out.adj_med(&ctx, g2, true);
    let g3 = group_votes(vs, |v| {
        bv(v).map(|br| (br, (-(v.6 - cd(&out, v)) - out.bd[br], v.7, v.8)))
    });
    out.adj_soft(&ctx, g3, true);
    let g4 = group_votes(vs, |v| {
        v.0.map(|cr| {
            (
                cr,
                (v.6 - out.cd[cr] + v.1.map_or(0, |b| out.bd[b]), v.7, v.8),
            )
        })
    });
    out.adj_soft(&ctx, g4, false);
    for v in &w.votes {
        if v.0.is_some() || v.6 == 0 {
            continue;
        }
        let rem = v.6 + v.1.map_or(0, |b| out.bd[b]);
        if rem == 0 {
            continue;
        }
        let (g, gap) = (v.4, (ctx.tl(v.4) - ctx.tl(v.4.saturating_sub(1))).max(0));
        let nb = ctx.tl(g) - (v.5 + rem);
        if (0..=gap).contains(&nb) {
            let fi = FrameIndex(g as u32);
            out.al.cars.insert((v.3, fi), nb as u32);
            out.mf.insert(fi);
        }
    }
    let mut per_f: BTreeMap<FrameIndex, Vec<u32>> = BTreeMap::new();
    for (&(_, fr), &bef) in &out.al.cars {
        if out.mf.contains(&fr) {
            per_f.entry(fr).or_default().push(bef);
        }
    }
    for (fr, mut vs) in per_f {
        vs.sort_unstable();
        out.al.car_median[fr.get()] = Some(vs[vs.len() / 2]);
    }
    Ok((out.al, out.sum))
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! chk {
        ($f:ident; $($w:expr => [$($e:expr),+]);+ $(;)?) => { $(assert_eq!($f(&[$($e),+]), $w);)+ };
    }
    macro_rules! cases {
        ($f:ident; $($($a:expr),+ => $w:expr);+ $(;)?) => { $(assert_eq!($f($($a),+), $w);)+ };
    }
    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        #[test] fn clamp_before_bounds_lag_to_frame_gap() {
            cases!(clamp_before;
                20, Some(16), 15 => 4; 20, Some(16), 18 => 2;
                20, Some(16), 21 => 0; 4, None, 0 => 4);
        }
        #[test] fn run_boundary_stats_counts_oob_and_min_rlag() {
            let e = [(1, 0), (2, 4), (3, 7), (4, 12)].map(|(f, k)| (FrameIndex(f), k));
            let rt = |f: usize| 4.0 * f as f64 + if f == 3 { 0.4 } else { 0.0 };
            let w = |f: usize| if f == 0 { 4.0 } else { rt(f) - rt(f - 1) };
            let (s0, s1) = (bstats(&e, 2, rt, w), bstats(&e, 5, rt, w));
            assert!(s0.0 == 0 && s0.1 == 0 && s0.2 >= 2.0);
            assert!(s1.0 == 3 && s1.1 == 1 && (s1.2 + 1.0).abs() < 1e-6);
        }
        #[test] fn can_early_exit_unshifted_respects_tie_and_finiteness() {
            cases!(can_early_exit;
                0.0 => true; TIE - 0.5 => true; TIE => true; TIE + 0.001 => false;
                MAX_RESIDUAL => false; f32::NAN => false; f32::INFINITY => false;
                f32::NEG_INFINITY => false);
        }
        #[test] fn select_contact_shift_compares_against_best_s0_zero() {
            let c1 = select_shift(&[(0, 300.0, 200.0, 0), (0, 5.0, 3.0, 1)]);
            assert!(c1 == Some((0, 3.0, 0.0)) && c1.is_some_and(|(_, _, g)| g < SOFT_MIN_GAIN));
            chk!(select_shift;
                None => [(0, 300.0, 200.0, 0), (0, 18.0, 10.0, 1), (-1, 7.0, 4.0, 2)];
                Some((-1, 3.0, 245.0)) =>
                    [(0, 300.0, 200.0, 0), (0, 250.0, 150.0, 1), (-1, 5.0, 3.0, 2)];
                None => [(0, 5.0, 3.0, 1)];
                None => [(0, 300.0, 200.0, 0), (-1, 120.0, MAX_RESIDUAL + 1.0, 1)];
            );
        }
        #[test] fn select_secondary_contact_shift_isolates_s1_from_s0() {
            let s0_only: Vec<_> = (-2..=2).flat_map(|s0| (-2..=2).map(move |s1| {
                let (c, v) = if s0 == -1 { (4.0, 2.0) } else { (260.0, 180.0) };
                (s0, s1, c, v)
            })).collect();
            assert_eq!(select_secondary(&s0_only), None);
            let proj = |a: &[(i64, i64, f32, f32)]| -> Vec<_> {
                a.iter().map(|&(s0, s1, c, v)| (s0, c, v, s0.abs() + s1.abs())).collect()
            };
            let s1_only = [
                (0, 0, 280.0, 190.0), (-1, 0, 250.0, 170.0),
                (0, -1, 6.0, 3.0), (-1, -1, 200.0, 140.0),
            ];
            let both = [
                (0, 0, 320.0, 220.0), (0, 2, 210.0, 150.0),
                (-1, 0, 195.0, 130.0), (-1, 2, 8.0, 4.0),
            ];
            assert_eq!((select_shift(&proj(&s1_only)), select_secondary(&s1_only)),
                (Some((0, 3.0, 0.0)), Some((-1, 3.0, 244.0))));
            assert_eq!((select_shift(&proj(&both)), select_secondary(&both)),
                (Some((-1, 4.0, 202.0)), Some((2, 4.0, 187.0))));
            chk!(select_secondary;
                None => [(0, -1, 15.0, 8.0), (0, 0, 15.0, 8.0), (0, 1, 190.0, 140.0)];
                None => [(0, 0, 12.0, 6.0), (0, 1, 200.0, 120.0)];
                Some((0, 6.0, 0.0)) =>
                    [(0, -1, 60.0, 40.0), (0, 0, 12.0, 6.0), (0, 1, 75.0, 50.0)];
                None => [(0, 0, 40.0, 20.0), (0, 1, 20.0, 10.0)];
                None => [(0, 1, 5.0, 2.0)];
                None => [(0, 0, 300.0, 200.0), (0, 1, 130.0, MAX_RESIDUAL + 1.0)];
            );
        }
        #[test] fn ball_contact_residual_includes_spin_only_when_observed() {
            let mut eb = BallState::default();
            eb.phys.pos = Vec3A::new(10.0, 0.0, 200.0);
            eb.phys.vel = Vec3A::new(1000.0, 0.0, 0.0);
            eb.phys.ang_vel = Vec3A::new(0.0, 4.0, 0.0);
            let u = Update(Vec3A::new(11.0, 0.0, 200.0), Vec3A::new(1005.0, 0.0, 0.0),
                Mat3A::IDENTITY, Vec3A::new(0.0, 1.0, 0.0), true);
            let (cw, vw) = ball_residual(&eb, u).unwrap();
            let (cwo, vwo) = ball_residual(&eb, Update(u.0, u.1, u.2, u.3, false)).unwrap();
            assert!((vw - 5.0).abs() < 1e-4 && (cw - (5.0 + POS_W + ANG_W * 3.0)).abs() < 1e-4);
            assert!((vwo - 5.0).abs() < 1e-4 && (cwo - (5.0 + POS_W)).abs() < 1e-4);
        }
        #[test] fn remap_bump_cooldown_maps_present_clears_absent_and_keeps_none() {
            let lp = [4usize, 1, 7];
            for (v, t, wv, wt) in [(Some(7), 0.25, Some(2), 0.25), (Some(4), 0.25, Some(0), 0.25),
                (Some(3), 0.25, None, 0.0), (None, 0.125, None, 0.125)] {
                let mut cs = CarState::DEFAULT;
                (cs.bump_cooldown_victim, cs.bump_cooldown_timer) = (v, t);
                remap_bump(&mut cs, &lp);
                assert_eq!((cs.bump_cooldown_victim, cs.bump_cooldown_timer), (wv, wt));
            }
        }
        #[test] fn warmed_cached_multi_arena_preserves_extra_hit_age() {
            use Hitbox::*;
            let cfg = light_cfg(GameMode::Soccar);
            assert!(!cfg.mutators.boost_pads_enabled
                && cfg.custom_boost_pads.as_ref().map(Vec::len) == Some(1));
            let (mut cache, key, alt) = (HashMap::new(),
                [(Octane, true), (Dominus, false), (Octane, true)],
                [(Octane, true), (Dominus, true), (Octane, false)]);
            let teams = |a: &Arena| [0, 1, 2].map(|i| a.get_car_info(i).team);
            let ma = cached_arena(&mut cache, &key, GameMode::TheVoid);
            assert!(ma.num_cars() == 3 && teams(ma) == [Team::Blue, Team::Orange, Team::Blue]);
            assert!(ma.tick_count() >= crate::restore::EXTRA_HIT_WARMUP_TICKS);
            let src = 1_000u64;
            for ci in 0..3 {
                for age in [0u64, 1, 12, 24] {
                    let (now, reb) =
                        (ma.tick_count(), rebase_hit(Some(src - age), src, ma.tick_count()));
                    assert_eq!(reb, Some(now - age));
                    let mut cs = CarState::DEFAULT;
                    cs.last_extra_hit_tick = reb;
                    ma.seed_car_state(ci, cs);
                    assert_eq!(ma.get_car_state(ci).last_extra_hit_tick, Some(now - age));
                }
                assert_eq!(rebase_hit(None, src, ma.tick_count()), None);
                assert_eq!(rebase_hit(Some(src + 1), src, ma.tick_count()), None);
            }
            let tb = ma.tick_count();
            assert_eq!(cached_arena(&mut cache, &key, GameMode::TheVoid).tick_count(), tb);
            let ma2 = cached_arena(&mut cache, &alt, GameMode::TheVoid);
            assert!(teams(ma2) == [Team::Blue, Team::Blue, Team::Orange] && cache.len() == 2);
        }
        #[test] fn ensure_ball_prefix_matches_individual_ball_arena_steps() {
            let (mut ba, mut ra, mut pref) = (Arena::new_with_config(light_cfg(GameMode::TheVoid)),
                Arena::new_with_config(light_cfg(GameMode::TheVoid)), Vec::new());
            let b = Update(Vec3A::new(100.0, -200.0, 500.0), Vec3A::new(600.0, 300.0, 400.0),
                Mat3A::IDENTITY, Vec3A::new(1.0, -0.5, 0.25), true);
            ball_pref(&mut ba, &mut pref, b, 100, 103); assert_eq!(pref.len(), 4);
            ball_pref(&mut ba, &mut pref, b, 100, 106); assert_eq!(pref.len(), 7);
            let bits = |s: &BallState| {
                (s.phys.pos.to_array().map(f32::to_bits), s.phys.vel.to_array().map(f32::to_bits))
            };
            for (steps, cached) in pref.iter().enumerate() {
                ra.clear_persistent_manifolds(); ra.set_ball_state(b.ball());
                for _ in 0..steps { ra.step_tick(); }
                assert_eq!(bits(cached), bits(ra.get_ball_state()));
            }
        }
    }
}
