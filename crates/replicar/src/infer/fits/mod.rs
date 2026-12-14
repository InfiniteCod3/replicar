//! Input fits: offline choices made by simulating candidates in scratch arenas (docs/glossary.md, "Fit").

mod dodge_start;
mod flip_cancel;
mod ground_controls;
mod ground_flip;
mod ground_timing;
mod jump_timing;

use std::collections::HashMap;

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, BallState, CarBodyConfig, CarControls, CarState, Team};

pub(super) use super::{FitQuery, clamp_omega, frame_in_play, frame_tick, same_car};
pub(super) use dodge_start::fit_dodge_start;
pub(super) use flip_cancel::fit_flip_cancel;
pub(super) use ground_flip::fit_ground_flip;
pub(super) use ground_timing::fit_ground_timing;
pub(super) use jump_timing::fit_jump_timing;

use crate::decode::{CarLife, NetworkCar, NetworkFrame, NetworkValue};
use crate::fast_air::{
    FreeAirCar, ball_can_touch_any_surface, ball_can_touch_tight, ball_sweep_radius_sq,
    in_free_air_oriented,
};
use crate::fast_mesh::SoccarStaticWorld;
use crate::fast_plane::FastPlaneConfig;
use crate::fast_roll::{
    ExactBallCache, FastSurfaceCar as FastCar, MAX_FAST_BALL_STEPS, is_soccar_fast_arena,
    make_no_pads_soccar_config, soccar_world_for,
};
use crate::hitbox::Hitbox;
use crate::update_ticks::{UpdateTicks, Withheld};

pub(super) type SchedEntry = (u64, f32, f32, bool, bool, Option<bool>);
type Ctl4 = (f32, f32, bool, bool);
type Ctl5 = (f32, f32, bool, bool, bool);
type BeforeRaw = (Option<u32>, Option<u32>, i64);
type PressSpec = Option<(usize, f32, f32)>;
type FastSim = (bool, FastEnv, ExactBallCache);

/// A dodge to press: `jump` with dodge direction `start_offset` ticks after planning, then
/// `cancel` of flip pitch torque until `duration` ticks after planning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DodgePlan {
    pub activation_frame: usize,
    pub start_offset: u64,
    pub duration: u64,
    pub pitch: f32,
    pub yaw: f32,
    pub cancel: f32,
    pub first_update: Option<(usize, u64)>,
    pub hold_offset: Option<u64>,
}

/// Ground controls tick by tick for one car until `end_tick`: (first sim tick, throttle, steer,
/// handbrake, boost, jump); a jump of `None` leaves the jump control unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundSchedule {
    pub end_tick: u64,
    pub entries: Vec<SchedEntry>,
    pub shift: Option<i64>,
    pub jump_only: bool,
}

/// A ground jump followed by a dodge, fitted together.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundFlip {
    pub schedule: GroundSchedule,
    pub dodge: Option<DodgePlan>,
    pub first_update: Option<(usize, u64)>,
}

pub(super) struct SchedOut(pub(super) Vec<SchedEntry>, Option<Ctl5>);
impl SchedOut {
    pub(super) fn new() -> Self {
        Self(Vec::new(), None)
    }
    pub(super) fn push(&mut self, tick: u64, c: Ctl5) {
        if self.1 != Some(c) {
            self.0.push((tick, c.0, c.1, c.2, c.3, Some(c.4)));
            self.1 = Some(c);
        }
    }
    pub(super) fn finish(self, end: u64, shift: Option<i64>, jo: bool) -> GroundSchedule {
        GroundSchedule {
            end_tick: end,
            entries: self.0,
            shift,
            jump_only: jo,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct TickCtrl {
    pub(super) throttle: f32,
    pub(super) steer: f32,
    pub(super) handbrake: bool,
    pub(super) boost: bool,
}

impl TickCtrl {
    pub(super) const ZERO: Self = Self::new(0.0, 0.0, false, false);
    pub(super) const fn new(throttle: f32, steer: f32, handbrake: bool, boost: bool) -> Self {
        Self {
            throttle,
            steer,
            handbrake,
            boost,
        }
    }
    #[inline]
    pub(super) fn to_car_controls(self, jump: bool) -> CarControls {
        car_controls(self.throttle, self.steer, self.handbrake, self.boost, jump)
    }
}

#[derive(Clone, Copy)]
pub(super) struct FastEnv {
    pub(super) cfg: FastPlaneConfig,
    pub(super) world: Option<&'static SoccarStaticWorld>,
    pub(super) init: Option<FastCar>,
}

impl FastEnv {
    pub(super) fn new(sc: &Arena, st: &CarState, c_in: CarBodyConfig) -> Self {
        let (cfg, world) = (FastPlaneConfig::for_config(c_in), soccar_world_for(sc));
        let init = FastCar::init(st, &cfg, is_soccar_fast_arena(sc), world);
        Self { cfg, world, init }
    }
    #[inline]
    pub(super) fn step<const P: bool>(&self, fast: &mut FastCar, c: CarControls) -> bool {
        fast.step_tick_mode::<P>(&self.cfg, self.world, c)
    }
}

pub(super) struct SimBall<'a> {
    pub(super) scratch: &'a mut Arena,
    pub(super) parked: &'a mut bool,
    pub(super) cache: &'a mut ExactBallCache,
}

impl<'a> SimBall<'a> {
    pub(super) fn new(
        scratch: &'a mut Arena,
        parked: &'a mut bool,
        cache: &'a mut ExactBallCache,
    ) -> Self {
        Self {
            scratch,
            parked,
            cache,
        }
    }
    #[inline]
    pub(super) fn check(&mut self, pos: &[Vec3A], step: usize, ue: &mut bool) -> bool {
        self.cache
            .check_step(self.scratch, self.parked, pos, step, ue)
    }
}

pub(super) struct FastRoll {
    pub(super) car: FastCar,
    pub(super) pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
    pub(super) using_exact: bool,
}

impl FastRoll {
    pub(super) fn new(fe: &FastEnv, sb: &mut SimBall<'_>) -> Option<Self> {
        let car = fe.init?;
        let mut pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        pos[0] = car.state().phys.pos;
        let mut using_exact = false;
        sb.check(&pos, 0, &mut using_exact).then_some(Self {
            car,
            pos,
            using_exact,
        })
    }
    pub(super) fn from_prefix(car: FastCar, pfx: &[Vec3A], using_exact: bool) -> Self {
        let mut pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        pos[..pfx.len()].copy_from_slice(pfx);
        Self {
            car,
            pos,
            using_exact,
        }
    }
    #[inline]
    pub(super) fn step<const P: bool>(
        &mut self,
        fe: &FastEnv,
        sb: &mut SimBall<'_>,
        k: usize,
        c: CarControls,
    ) -> Result<(), bool> {
        if !fe.step::<P>(&mut self.car, c) {
            return Err(false);
        }
        self.pos[k] = self.car.state().phys.pos;
        if !sb.check(&self.pos, k, &mut self.using_exact) {
            return Err(true);
        }
        Ok(())
    }
}

pub(super) struct ReleaseCfg {
    pub(super) fe: FastEnv,
    pub(super) st: CarState,
    pub(super) ball: BallState,
    pub(super) nb: bool,
    pub(super) tick: u64,
    pub(super) cfg: CarBodyConfig,
    pub(super) can_b: bool,
    pub(super) dodge_j: bool,
    pub(super) cache_ball: bool,
}

impl ReleaseCfg {
    pub(super) fn prepare(
        sc: &mut Arena,
        pk: &mut bool,
        q: &FitQuery,
        (h, can_b, dodge_j, cache_ball): (usize, bool, bool, bool),
    ) -> (Self, ExactBallCache) {
        let cfg = q.hitbox.config();
        let (nb, fe, bc) = prepare_fast_sim(sc, pk, q.state, q.ball, (h, can_b, true), cfg);
        let rc = Self {
            fe,
            st: *q.state,
            ball: q.ball,
            nb,
            tick: q.now,
            cfg,
            can_b,
            dodge_j,
            cache_ball,
        };
        (rc, bc)
    }
}

pub(super) fn roll_seq<const P: bool, S: Copy>(
    sb: &mut SimBall<'_>,
    rc: &ReleaseCfg,
    n: usize,
    s0: S,
    mut ctl_at: impl FnMut(usize, &CarState, &mut S) -> Option<CarControls>,
    mut on_step: impl FnMut(usize, &CarState, &mut S),
) -> Option<(CarState, S)> {
    if let Some(mut r) = FastRoll::new(&rc.fe, sb) {
        let (mut acc, mut ok) = (s0, true);
        for k in 0..n {
            let c = ctl_at(k + 1, r.car.state(), &mut acc)?;
            if r.step::<P>(&rc.fe, sb, k + 1, c).is_err() {
                ok = false;
                break;
            }
            on_step(k + 1, r.car.state(), &mut acc);
        }
        if ok {
            return Some((r.car.into_state(), acc));
        }
    }
    let sc = &mut *sb.scratch;
    seed_arena(sc, rc.nb.then_some(rc.ball), rc.st, rc.tick);
    let mut acc = s0;
    for k in 0..n {
        let c = ctl_at(k + 1, sc.get_car_state(0), &mut acc)?;
        step_arena::<P>(sc, c);
        on_step(k + 1, sc.get_car_state(0), &mut acc);
    }
    Some((*sc.get_car_state(0), acc))
}

pub(super) struct PathBufs {
    pub(super) car: Vec<CarState>,
    pub(super) tick: Vec<u64>,
    pub(super) ball: Vec<BallState>,
    pub(super) fast: Vec<FastCar>,
    pub(super) pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
    pub(super) cap: usize,
    pub(super) using_exact: bool,
    pub(super) used_fast: bool,
    pub(super) valid: bool,
    pub(super) failed: bool,
}

impl PathBufs {
    pub(super) fn new(cap: usize, hf: bool) -> Self {
        Self {
            car: Vec::with_capacity(cap),
            tick: Vec::with_capacity(cap),
            ball: Vec::with_capacity(cap),
            fast: Vec::with_capacity(if hf { cap } else { 0 }),
            pos: [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1],
            cap,
            using_exact: false,
            used_fast: false,
            valid: hf,
            failed: false,
        }
    }
    pub(super) fn clear_all(&mut self) {
        self.car.clear();
        self.tick.clear();
        self.ball.clear();
        self.fast.clear();
        (self.using_exact, self.used_fast, self.failed) = (false, false, false);
    }
    pub(super) fn ensure_nj<const P: bool>(
        &mut self,
        need: usize,
        st0: &CarState,
        ctls: &[Ctl4],
        fe: &FastEnv,
        sb: &mut SimBall<'_>,
    ) -> bool {
        if !self.valid {
            return false;
        }
        if self.fast.is_empty() {
            if self.failed {
                return false;
            }
            let Some(r) = FastRoll::new(fe, sb) else {
                self.valid = false;
                return false;
            };
            (self.pos, self.using_exact) = (r.pos, r.using_exact);
            self.car.reserve(self.cap.saturating_sub(self.car.len()));
            self.fast.reserve(self.cap.saturating_sub(self.fast.len()));
            self.car.push(*st0);
            self.fast.push(r.car);
        }
        if self.fast.len() > need {
            return true;
        }
        if self.failed {
            return false;
        }
        let n = self.fast.len();
        let mut r = FastRoll::from_prefix(self.fast[n - 1], &self.pos[..n], self.using_exact);
        while self.fast.len() <= need {
            let (s, we) = (self.fast.len(), r.using_exact);
            if let Err(bf) = r.step::<P>(fe, sb, s, ctl4(ctls[s - 1], false)) {
                if bf && !we {
                    self.clear_all();
                } else {
                    self.failed = true;
                }
                return false;
            }
            (self.pos[s], self.using_exact) = (r.pos[s], r.using_exact);
            self.car.push(*r.car.state());
            self.fast.push(r.car);
        }
        true
    }
    pub(super) fn roll_release<const P: bool, S: Copy>(
        &self,
        sb: &mut SimBall<'_>,
        rc: &ReleaseCfg,
        (rel, end_s, pre_m, press, s0, sfull): (usize, usize, u64, PressSpec, S, S),
        ctl4_at: impl Fn(usize) -> Ctl4,
        mut on_step: impl FnMut(&mut S, usize, &CarState),
    ) -> Option<(CarState, S)> {
        let idx = rel - 1;
        let sc_car = self.car[idx];
        let sc_tick = if self.used_fast {
            rc.tick + idx as u64
        } else {
            self.tick[idx]
        };
        let mk_ctl = |s: usize, cur: &CarState| -> Option<CarControls> {
            let mut c = ctl4(ctl4_at(s), false);
            if let Some((ps, p, y)) = press
                && s == ps
            {
                if cur.is_on_ground() {
                    return None;
                }
                (c.jump, c.pitch, c.yaw) = (true, p, y);
            }
            Some(c)
        };
        if self.used_fast {
            let (mut acc, mut ok) = (s0, true);
            let mut r = FastRoll::from_prefix(self.fast[idx], &self.pos[..rel], self.using_exact);
            for s in rel..=end_s {
                let c = mk_ctl(s, r.car.state())?;
                if r.step::<P>(&rc.fe, sb, s, c).is_err() {
                    ok = false;
                    break;
                }
                on_step(&mut acc, s, r.car.state());
            }
            if ok {
                return Some((*r.car.state(), acc));
            }
        }
        let sball = if !rc.nb {
            None
        } else if !self.used_fast {
            Some(self.ball[idx])
        } else {
            let mut pe = false;
            let ok = rc.cache_ball
                && sb.cache.state_at(idx).is_some()
                && sb.check(&self.pos, idx, &mut pe);
            ok.then(|| sb.cache.state_at(idx).copied()).flatten()
        };
        let nbj = (end_s - idx, rc.can_b, rc.dodge_j);
        if (!rc.nb || sball.is_some())
            && let Some(mut f) = FreeAirGuard::try_new(&sc_car, rc.cfg, sball.as_ref(), nbj)
        {
            let (mut acc, mut ok) = (s0, true);
            for s in rel..=end_s {
                let c = mk_ctl(s, &f.car.state)?;
                if !f.step::<P>(c) {
                    ok = false;
                    break;
                }
                on_step(&mut acc, s, &f.car.state);
            }
            if ok {
                return Some((f.car.state, acc));
            }
        }
        let mut acc = if rc.nb && sball.is_none() {
            let mut a = sfull;
            seed_arena(sb.scratch, Some(rc.ball), rc.st, rc.tick);
            for s in 1..rel {
                let c = ctl4(ctl4_at(s), (pre_m & (1u64 << (s - 1))) != 0);
                step_arena::<P>(sb.scratch, c);
                on_step(&mut a, s, sb.scratch.get_car_state(0));
            }
            a
        } else {
            seed_arena(sb.scratch, sball, sc_car, sc_tick);
            s0
        };
        for s in rel..=end_s {
            let c = mk_ctl(s, sb.scratch.get_car_state(0))?;
            step_arena::<P>(sb.scratch, c);
            on_step(&mut acc, s, sb.scratch.get_car_state(0));
        }
        Some((*sb.scratch.get_car_state(0), acc))
    }
}

/// What every fit reads: frames, update ticks, withheld frames, and fit switches.
#[derive(Clone, Copy)]
pub(super) struct FitContext<'a> {
    pub(super) frames: &'a [NetworkFrame],
    pub(super) ticks: Option<&'a UpdateTicks>,
    pub(super) withheld: Withheld<'a>,
    pub(super) fit_on_next_update: bool,
    pub(super) flip_cancel_holdout: bool,
    pub(super) dodge_first_update_tick: bool,
}

impl FitContext<'_> {
    pub(super) fn timeline(&self, f: usize) -> i64 {
        frame_tick(self.frames, f)
    }
    pub(super) fn in_play(&self, f: usize) -> bool {
        frame_in_play(self.frames, f)
    }
    pub(super) fn withheld(&self, f: usize) -> bool {
        self.withheld.contains(f)
    }
    /// Replay tick from which controls first seen in frame `g` act: `2 + spacing / 2` ticks before frame time.
    pub(super) fn control_change_tick(&self, g: usize) -> i64 {
        let sp = if g == 0 {
            4
        } else {
            self.timeline(g) - self.timeline(g - 1)
        };
        self.timeline(g) - 2 - sp / 2
    }
    pub(super) fn before_raw(&self, life: CarLife, g: usize) -> Option<BeforeRaw> {
        let ticks = self.ticks?;
        let gap = (self.timeline(g) - self.timeline(g - 1)).max(0);
        let car_t = ticks.cars.get(&(life, FrameIndex(g as u32))).copied();
        Some((car_t, ticks.car_median[g], gap))
    }
    /// Walks back from `index` while `in_play(g - 1)` and `pred` holds on the same car.
    pub(super) fn find_rising_edge(
        &self,
        i: usize,
        c: &NetworkCar,
        p: impl Fn(&NetworkCar) -> bool,
    ) -> usize {
        let (same, mut g0) = (same_car(c), i);
        while g0 > 0
            && self.in_play(g0 - 1)
            && self.frames[g0 - 1].cars.iter().find(&same).is_some_and(&p)
        {
            g0 -= 1;
        }
        g0
    }
    pub(super) fn jump_odd_ok(
        &self,
        i: usize,
        c: &NetworkCar,
        s: &CarState,
        ta: i64,
        age: i64,
    ) -> bool {
        let odd = |x: &NetworkCar| raw_u8(&x.inputs.jump_active_raw).is_some_and(|v| v % 2 == 1);
        if !odd(c) {
            return true;
        }
        let g0 = self.find_rising_edge(i, c, odd);
        !s.has_jumped && !s.is_jumping && self.timeline(g0) > ta - age
    }
    pub(super) fn car_at(
        &self,
        g: usize,
        same: &impl Fn(&&NetworkCar) -> bool,
    ) -> Option<&NetworkCar> {
        (self.in_play(g) && !self.withheld(g))
            .then(|| self.frames[g].cars.iter().find(same))
            .flatten()
    }
    /// Scans `index + 1..` for dodge activation inside 60 ticks from `t0` while `ok_others` holds.
    pub(super) fn find_dodge_activation(
        &self,
        i: usize,
        c: &NetworkCar,
        t0: i64,
        ok: impl Fn(&NetworkCar) -> bool,
    ) -> Option<(usize, [f32; 3])> {
        let same = same_car(c);
        for g in i + 1..self.frames.len() {
            if self.timeline(g) - t0 > 60 {
                break;
            }
            let o = self.car_at(g, &same)?;
            if !ok(o) {
                return None;
            }
            if fresh_u8(&o.inputs.dodge_active_raw, g).is_some_and(|v| v % 2 == 1)
                && let Some(t) = crate::simulate::dodge_torque(self.frames, g, o)
            {
                return Some((g, t));
            }
        }
        None
    }
}

pub(super) fn network_controls(car: &NetworkCar) -> CarControls {
    crate::simulate::network_controls(car)
}
pub(super) fn vec3(value: [f32; 3]) -> Vec3A {
    Vec3A::from(value)
}
pub(super) fn raw_u8(v: &Option<NetworkValue<u8>>) -> Option<u8> {
    v.as_ref().map(|x| x.value)
}
pub(super) fn fresh_u8(v: &Option<NetworkValue<u8>>, g: usize) -> Option<u8> {
    v.as_ref().filter(|x| x.frame.get() == g).map(|x| x.value)
}
pub(super) fn all_counters(c: &NetworkCar) -> [Option<u8>; 4] {
    let i = &c.inputs;
    [
        raw_u8(&i.jump_active_raw),
        raw_u8(&i.double_jump_active_raw),
        raw_u8(&i.dodge_active_raw),
        raw_u8(&i.flip_car_active_raw),
    ]
}
pub(super) fn fresh_pv(c: &NetworkCar, g: usize) -> Option<(Vec3A, Vec3A)> {
    let p = c.body.position.as_ref().filter(|x| x.frame.get() == g)?;
    let v = c
        .body
        .linear_velocity
        .as_ref()
        .filter(|x| x.frame.get() == g)?;
    Some((vec3(p.value), vec3(v.value)))
}
pub(super) fn fresh_pvw(c: &NetworkCar, g: usize) -> Option<(Vec3A, Vec3A, Vec3A)> {
    let (p, v) = fresh_pv(c, g)?;
    let w = c
        .body
        .angular_velocity_raw
        .as_ref()
        .filter(|x| x.frame.get() == g)?;
    Some((p, v, vec3(w.value) * 0.01))
}
pub(in crate::infer) fn car_controls(t: f32, s: f32, hb: bool, b: bool, j: bool) -> CarControls {
    let mut c = CarControls::default();
    (c.throttle, c.steer, c.handbrake, c.boost, c.jump) = (t, s, hb, b, j);
    c
}
pub(super) fn ctl4(c: Ctl4, jump: bool) -> CarControls {
    car_controls(c.0, c.1, c.2, c.3, jump)
}

pub(super) fn prepare_fast_sim(
    sc: &mut Arena,
    pk: &mut bool,
    st: &CarState,
    b: BallState,
    (h, bst, jmp): (usize, bool, bool),
    cfg: CarBodyConfig,
) -> FastSim {
    let near = ball_can_touch_any_surface(st, &b, h, bst, jmp);
    prepare_ball_mode(sc, pk, near.then_some(b));
    let fe = FastEnv::new(sc, st, cfg);
    (near, fe, ExactBallCache::new(sc, st, b, h, near, bst, jmp))
}

pub(super) fn seed_arena(sc: &mut Arena, ball: Option<BallState>, car: CarState, tick: u64) {
    if let Some(b) = ball {
        sc.set_ball_state(b);
    }
    seed_car(sc, car, tick);
}

#[inline]
pub(super) fn step_arena<const P: bool>(sc: &mut Arena, c: CarControls) {
    sc.set_car_controls(0, c);
    if P {
        sc.step_tick_probe();
    } else {
        sc.step_tick();
    }
}

pub(super) fn pos_vel_err(st: &CarState, pos: Vec3A, vel: Vec3A) -> f32 {
    (st.phys.pos - pos).length() + 0.1 * (st.phys.vel - vel).length()
}
pub(super) fn dodge_pitch_yaw(torque: [f32; 3]) -> Option<(f32, f32)> {
    let (p, y) = (
        (-torque[1] / 2.24).clamp(-1.0, 1.0),
        (-torque[0] / 2.60).clamp(-1.0, 1.0),
    );
    ((p * p + y * y).sqrt() > 0.01).then_some((p, y))
}
pub(super) fn wide_shift_bounds(s: Option<i64>, lo: i64, hi: i64) -> (Option<i64>, i64, i64, i64) {
    let w = s.filter(|&v| v >= jump_timing::WIDE_MIN_SHIFT);
    (
        w,
        w.map_or(lo, |v| (v - 14).max(lo)),
        w.map_or(hi, |v| (v + 18).clamp(hi, 44)),
        w.unwrap_or(0),
    )
}

pub(super) struct FreeAirGuard {
    pub(super) car: FreeAirCar,
    cfg: CarBodyConfig,
    bpos: Vec3A,
    r2: f32,
}

impl FreeAirGuard {
    pub(super) fn ball_clear_bounds(
        st: &CarState,
        b: Option<&BallState>,
        (n, bst, j): (usize, bool, bool),
    ) -> (Vec3A, f32) {
        match b {
            Some(b) if ball_can_touch_tight(st, b, n, bst, j) => {
                (b.phys.pos, ball_sweep_radius_sq(b, n))
            }
            Some(b) => (b.phys.pos, -1.0),
            None => (Vec3A::ZERO, -1.0),
        }
    }
    pub(super) fn try_new_with_bounds(
        st: &CarState,
        cfg: CarBodyConfig,
        bpos: Vec3A,
        r2: f32,
    ) -> Option<Self> {
        let ok = FreeAirCar::can_start(st)
            && in_free_air_oriented(st.phys.pos, st.phys.rot_mat, &cfg)
            && (r2 < 0.0 || (st.phys.pos - bpos).length_squared() > r2);
        ok.then(|| Self {
            car: FreeAirCar::new(*st, cfg),
            cfg,
            bpos,
            r2,
        })
    }
    pub(super) fn try_new(
        st: &CarState,
        c: CarBodyConfig,
        b: Option<&BallState>,
        nbj: (usize, bool, bool),
    ) -> Option<Self> {
        let (bp, r2) = Self::ball_clear_bounds(st, b, nbj);
        Self::try_new_with_bounds(st, c, bp, r2)
    }
    #[inline]
    pub(super) fn step<const P: bool>(&mut self, c: CarControls) -> bool {
        if P {
            self.car.step_tick_probe(c);
        } else {
            self.car.step_tick(c);
        }
        let p = &self.car.state.phys;
        in_free_air_oriented(p.pos, p.rot_mat, &self.cfg)
            && (self.r2 < 0.0 || (p.pos - self.bpos).length_squared() > self.r2)
    }
}

/// Three-stage search over flip pitch cancel in `[0.0, 1.0]` (0.25 -> 0.05 -> 0.01 resolution).
pub(super) fn refine_cancel(mut eval: impl FnMut(f32) -> f32) -> Option<f32> {
    let mut best: Option<(f32, f32)> = None;
    let mut consider = |best: &mut Option<(f32, f32)>, c: f32| {
        let e = eval(c);
        if e.is_finite() && best.is_none_or(|(_, x)| e < x - 1e-4) {
            *best = Some((c, e));
        }
    };
    for s in 0..=4 {
        consider(&mut best, s as f32 * 0.25);
    }
    for ds in [
        [-0.20f32, -0.15, -0.10, -0.05, 0.05, 0.10, 0.15, 0.20],
        [-0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04],
    ] {
        let base = best?.0;
        for d in ds {
            let c = (base + d).clamp(0.0, 1.0);
            if (c - base).abs() > 1e-4 {
                consider(&mut best, c);
            }
        }
    }
    best.map(|(c, _)| c)
}

fn scratch_arena(seed: u64, hb: Hitbox) -> Arena {
    let mut cfg = make_no_pads_soccar_config();
    cfg.rng_seed = Some(seed);
    let mut a = Arena::new_with_config(cfg);
    a.add_car(Team::Blue, hb.config());
    a
}

pub(in crate::infer) fn prepare_ball_mode(sc: &mut Arena, pk: &mut bool, ball: Option<BallState>) {
    if let Some(b) = ball {
        if *pk {
            *pk = false;
            sc.set_ball_state(b);
            sc.refresh_car_contact_state(0);
        }
    } else if !*pk {
        let mut b = BallState::default();
        b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
        sc.set_ball_state(b);
        sc.sleep_ball();
        *pk = true;
    }
}

fn rebase_tick(tick: Option<u64>, src: u64, dst: u64) -> Option<u64> {
    dst.checked_sub(src.checked_sub(tick?)?)
}

/// Seeds scratch car 0 while preserving the age of `last_extra_hit_tick`.
pub(super) fn seed_car(sc: &mut Arena, mut st: CarState, src_tick: u64) {
    st.last_extra_hit_tick = rebase_tick(st.last_extra_hit_tick, src_tick, sc.tick_count());
    sc.seed_car_state(0, st);
    sc.refresh_car_sticky_gate(0);
}

pub(super) struct ScratchArenas {
    seed: u64,
    ground: HashMap<Hitbox, (Arena, bool)>,
    flip: HashMap<Hitbox, (Arena, bool)>,
}

impl ScratchArenas {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            seed,
            ground: HashMap::new(),
            flip: HashMap::new(),
        }
    }
    fn slot(m: &mut HashMap<Hitbox, (Arena, bool)>, s: u64, hb: Hitbox) -> (&mut Arena, &mut bool) {
        let (a, p) = m.entry(hb).or_insert_with(|| (scratch_arena(s, hb), false));
        (a, p)
    }
    pub(super) fn ground_slot(&mut self, hb: Hitbox) -> (&mut Arena, &mut bool) {
        Self::slot(&mut self.ground, self.seed, hb)
    }
    pub(super) fn flip_slot(&mut self, hb: Hitbox) -> (&mut Arena, &mut bool) {
        Self::slot(&mut self.flip, self.seed, hb)
    }
    pub(super) fn flip_active(&mut self, hb: Hitbox, ball: BallState) -> &mut Arena {
        let (a, p) = self.flip_slot(hb);
        prepare_ball_mode(a, p, Some(ball));
        a
    }
}

#[cfg(test)]
pub(in crate::infer) fn test_mk_soccar() -> Arena {
    let mut a = Arena::new_with_config(make_no_pads_soccar_config());
    a.add_car(Team::Blue, Hitbox::Octane.config());
    a
}

#[cfg(test)]
pub(in crate::infer) fn test_roll_arena(
    a: &mut Arena,
    st: CarState,
    c: impl IntoIterator<Item = CarControls>,
) -> CarState {
    seed_car(a, st, 0);
    for ctl in c {
        a.set_car_controls(0, ctl);
        a.step_tick();
    }
    *a.get_car_state(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_hit_tick_keeps_its_age_in_another_arena() {
        let r = (
            rebase_tick(Some(90), 100, 20),
            rebase_tick(Some(90), 100, 5),
            rebase_tick(Some(110), 100, 50),
            rebase_tick(None, 100, 50),
        );
        assert_eq!(r, (Some(10), None, None, None));
    }
}
