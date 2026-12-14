//! Air schedules: an airborne car's air controls over the interval to its next update,
//! solved as a boundary-value problem on rotation and angular velocity (offline).

use std::collections::HashMap;

use glam::{Mat3A, Vec3A};
use replicar_format::{FrameIndex, PlayerIndex};
use rocketsim::{Arena, BallState, CarBodyConfig, CarControls, CarState};

use super::fits::{car_controls, fresh_u8, prepare_ball_mode, seed_car};
use super::{PressInFlight, clamp_omega, frame_in_play, frame_tick, same_car};
use crate::air::{self, AirControls};
use crate::decode::{CarLife, NetworkCar, NetworkFrame};
use crate::fast_air::{FreeAirCar, in_free_air_oriented};
use crate::fast_mesh::{SoccarStaticWorld, soccar_static_world};
use crate::fast_plane::FastPlaneConfig;
use crate::fast_roll::{FastSurfaceCar, is_soccar_fast_arena};
use crate::hitbox::Hitbox;
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};

const MIN_Z: f32 = 30.0;
const ROTATION_TOLERANCE_DEGREES: f32 = 3.0;
const ANGULAR_VELOCITY_TOLERANCE: f32 = 0.5;
const MAX_FRAMES_AHEAD: usize = 24;
const MAX_SEGMENTS: usize = 24;
const MAX_FLIP_SEGMENTS: u32 = 8;
const SPAN_REFINEMENTS: usize = 1;
const FLIP_START_SHIFTS: [i32; 7] = [0, -1, 1, -2, 2, -3, 3];
const SHIFT_PRUNE_SLACK: f32 = 0.15;
const SHIFT_BAILOUT_ERR: f32 = 15.0;
const FREE_RETRY_ROT_DEGREES: f32 = 0.50;
const FREE_RETRY_OMEGA: f32 = 0.08;

/// A car's air controls tick by tick until `end_tick`: (first sim tick, controls), in order.
#[derive(Debug, Clone, PartialEq)]
pub struct AirSchedule {
    pub player: PlayerIndex,
    pub end_tick: u64,
    pub entries: Vec<(u64, AirControls)>,
}

/// What the simulator knows when it asks for an air schedule.
pub struct AirScheduleQuery<'q> {
    pub index: usize,
    pub car: &'q NetworkCar,
    pub state: &'q CarState,
    pub ticks_before: u64,
    pub player: PlayerIndex,
    pub hitbox: Hitbox,
    pub now: u64,
}

#[derive(Clone, Copy)]
struct FlipFastCtx<'a>(&'a FastPlaneConfig, Option<&'a SoccarStaticWorld>);

#[derive(Default)]
struct ShiftPruner {
    zero_within: bool,
    err: [Option<f32>; 7],
    lin: [Option<f32>; 7],
    pruned: [bool; 2],
}

impl ShiftPruner {
    fn skip(&mut self, off: i32) -> bool {
        let side = usize::from(off > 0);
        if self.zero_within {
            let max_off = 1 + i32::from(self.lin[3].is_some_and(|l0| l0 >= 6.0));
            let prev = self.lin[if off < 0 { 2 } else { 4 }];
            return off.abs() > max_off
                || (off.abs() == 2 && self.lin[3].zip(prev).is_some_and(|(l0, lp)| lp >= l0));
        }
        if off.abs() == 2
            && let Some(e0) = self.err[3]
            && e0 > SHIFT_BAILOUT_ERR
            && self.err[2].is_none_or(|e| e > e0 * 0.90)
            && self.err[4].is_none_or(|e| e > e0 * 0.90)
        {
            self.pruned = [true, true];
            return true;
        }
        if self.pruned[side] || !(2..=3).contains(&off.abs()) {
            return self.pruned[side];
        }
        let s = off.signum();
        let outer = self.err[(3 + s * (off.abs() - 1)) as usize];
        let inner = self.err[(3 + s * (off.abs() - 2)) as usize];
        if let (Some(ei), Some(eo)) = (inner, outer)
            && eo > ei + SHIFT_PRUNE_SLACK
        {
            if off.abs() == 2 {
                self.pruned[side] = true;
            }
            return true;
        }
        false
    }

    fn record(&mut self, off: i32, within: bool, norm_err: f32, cand_lin: f32) {
        if !(-3..=3).contains(&off) {
            return;
        }
        let idx = (off + 3) as usize;
        let e = if norm_err.is_finite() {
            norm_err
        } else {
            f32::INFINITY
        };
        self.err[idx] = Some(e);
        if within && cand_lin.is_finite() {
            self.lin[idx] = Some(cand_lin);
        }
    }
}

fn rotation_at(car: &NetworkCar, frame: usize) -> Option<(Mat3A, Vec3A, Vec3A, Option<Vec3A>)> {
    let b = &car.body;
    let p = b.position.as_ref().filter(|v| v.frame.get() == frame)?;
    let r = b.rotation.as_ref().filter(|v| v.frame.get() == frame)?;
    let w = b
        .angular_velocity_raw
        .as_ref()
        .filter(|v| v.frame.get() == frame)?;
    let v = b
        .linear_velocity
        .as_ref()
        .filter(|v| v.frame.get() == frame);
    let lv = v.map(|v| Vec3A::from(v.value));
    Some((
        Mat3A::from_quat(quaternion(r.value)?),
        Vec3A::from(w.value) * 0.01,
        Vec3A::from(p.value),
        lv,
    ))
}

struct ScanEnd(Mat3A, Vec3A, Vec3A, Option<Vec3A>, Option<f32>, i64, bool);

fn scan_end(
    frames: &[NetworkFrame],
    ticks: &UpdateTicks,
    overrides: &HashMap<(CarLife, usize), u64>,
    withheld: Withheld,
    q: &AirScheduleQuery,
    press: Option<PressInFlight>,
) -> Option<ScanEnd> {
    let same = same_car(q.car);
    let mut prev_d = q.car.inputs.dodge_active_raw.as_ref().map(|d| d.value);
    let mut bsw = false;
    for g in q.index + 1..=(q.index + MAX_FRAMES_AHEAD).min(frames.len() - 1) {
        if !frame_in_play(frames, g) || withheld.contains(g) {
            return None;
        }
        let other = frames[g].cars.iter().find(&same)?;
        bsw |= fresh_u8(&other.inputs.boost_active_raw, g)
            .is_some_and(|v| (v % 2 == 1) != q.state.controls.boost);
        let dnow = other
            .inputs
            .dodge_active_raw
            .as_ref()
            .map(|d| (d.frame.get() == g, d.value));
        if dnow.is_some_and(|(fr, v)| fr && v % 2 == 1 && prev_d.is_none_or(|p| p % 2 == 0))
            && press.is_none()
        {
            return None;
        }
        prev_d = dnow.map(|(_, v)| v);
        if let Some((rot, omega, pos, vel)) = rotation_at(other, g) {
            let (tg, life) = (frame_tick(frames, g), q.car.life);
            let gap = (tg - frame_tick(frames, g - 1)).max(0);
            let def_b = || {
                ticks
                    .cars
                    .get(&(life, FrameIndex(g as u32)))
                    .copied()
                    .or(ticks.car_median[g])
                    .map_or(gap / 2, i64::from)
            };
            let before = overrides
                .get(&(life, g))
                .map_or_else(def_b, |&f| f as i64)
                .min(gap);
            let bf = other
                .boost
                .as_ref()
                .filter(|b| b.frame.get() == g)
                .map(|b| b.value);
            return Some(ScanEnd(rot, omega, pos, vel, bf, tg - before, bsw));
        }
    }
    None
}

type PlanRes = ([u32; MAX_SEGMENTS], usize, Vec<AirControls>, f32, f32, i32);

fn solve_flip_plan(
    q: &AirScheduleQuery,
    (rot_a, omega_a): (Mat3A, Vec3A),
    end: &ScanEnd,
    total: u32,
    (press, tol): (Option<PressInFlight>, f32),
    (sc, parked): (&mut Arena, &mut bool),
) -> Option<PlanRes> {
    const FLIP_DIFF: f32 = 0.04;
    let hb_cfg = q.hitbox.config();
    prepare_ball_mode(sc, parked, None);
    let fast_cfg = FastPlaneConfig::for_config(hb_cfg);
    let fast_ctx = is_soccar_fast_arena(sc).then(|| FlipFastCtx(&fast_cfg, soccar_static_world()));
    let parts = total.div_ceil(4).clamp(2, MAX_FLIP_SEGMENTS);
    let mut seg_buf = [0u32; MAX_SEGMENTS];
    let seg_len = split_segments_into(total, parts, &mut seg_buf);
    let segs = &seg_buf[..seg_len];
    let constant = (!q.state.is_flipping)
        .then(|| air::solve_span(rot_a, omega_a, end.1, total, SPAN_REFINEMENTS));
    let bsteady = end.4.is_none_or(|b| b <= q.state.boost + 1.0);
    let zdamp = (q.state.is_flipping && press.is_none() && !q.state.is_jumping && bsteady)
        .then(|| {
            end.3.and_then(|vb| {
                calibrate_flip_time_zdamp(q.state, rot_a, omega_a, (end.2, vb), total, sc)
            })
        })
        .flatten();
    let (mut s_order, mut slen) = ([0i32; 8], 0usize);
    if let Some(off) = zdamp {
        (s_order[0], slen) = (off, 1);
    }
    for &off in &FLIP_START_SHIFTS {
        if !s_order[..slen].contains(&off) {
            (s_order[slen], slen) = (off, slen + 1);
        }
    }
    let chk_lin = press.is_some() && !q.state.is_jumping && bsteady && !end.6 && end.3.is_some();
    let mut pruner = ShiftPruner::default();
    let mut prior = [AirControls::default(); MAX_SEGMENTS];
    let mut bounds = [(-1.0f32, 1.0f32); MAX_SEGMENTS * 3];
    let mut best: Option<(Vec<AirControls>, f32, f32, i32, f32)> = None;
    let mut fenv = FlipStepEnv {
        scratch: sc,
        seq: 0,
        parked: None,
        hb: hb_cfg,
        fctx: fast_ctx,
        press,
        ptick: None,
        boost: q.state.controls.boost,
        thr: q.state.controls.throttle,
    };

    for &off in &s_order[..slen] {
        if pruner.skip(off) {
            continue;
        }
        let (mut start, mut ptick) = (*q.state, press.map(|d| d.start_tick));
        (start.phys.rot_mat, start.phys.ang_vel) = (rot_a, omega_a);
        if let Some(t) = &mut ptick {
            let sh = *t as i64 + i64::from(off);
            if sh <= q.now as i64 || sh > q.now as i64 + i64::from(total) {
                continue;
            }
            *t = sh as u64;
        } else {
            let sh = start.flip_time + off as f32 / 120.0;
            if sh < 0.0 {
                continue;
            }
            start.flip_time = sh;
        }
        fenv.ptick = ptick;
        flip_prior_and_bounds_into(
            &start,
            (q.now, press, ptick, segs, constant),
            (&mut prior, &mut bounds),
        );
        let init = FlipStepState::new_with_fast(start, q.now, hb_cfg, fast_ctx);
        let mut step_seg =
            |st: &mut FlipStepState, c: AirControls, n: u32| fenv.step_segment(st, c, n);
        let (solved, rerr, oerr) = air::solve_bvp_stepped_bounded(
            init.clone(),
            &mut step_seg,
            end.0,
            end.1,
            segs,
            &prior[..seg_len],
            FLIP_DIFF,
            Some(&bounds[..seg_len * 3]),
        );
        let within = rerr <= tol && oerr <= ANGULAR_VELOCITY_TOLERANCE;
        let nerr = rerr / tol + oerr / ANGULAR_VELOCITY_TOLERANCE;
        let clin = if chk_lin && within {
            let mut st = init;
            for (&c, &n) in solved.iter().zip(segs) {
                let _ = step_seg(&mut st, c, n);
            }
            (st.car.phys.pos - end.2).length() + 0.1 * (st.car.phys.vel - end.3.unwrap()).length()
        } else {
            f32::INFINITY
        };
        pruner.record(off, within, nerr, clin);
        let z_imp =
            clin.is_finite() && pruner.lin[3].is_some_and(|l0| clin < l0 - 1.5 && clin < l0 * 0.70);
        let better = rerr.is_finite()
            && oerr.is_finite()
            && best.as_ref().is_none_or(|b| {
                let bw = b.1 <= tol && b.2 <= ANGULAR_VELOCITY_TOLERANCE;
                if pruner.zero_within && within {
                    z_imp && clin < b.4 - 1e-4
                } else {
                    (within && !bw)
                        || (within == bw && nerr < b.1 / tol + b.2 / ANGULAR_VELOCITY_TOLERANCE)
                }
            });
        if better {
            best = Some((solved, rerr, oerr, off, clin));
        }
        if within {
            if chk_lin && off == 0 && clin >= 2.0 {
                pruner.zero_within = true;
            } else if !pruner.zero_within || (clin < 1.5 && z_imp) {
                break;
            }
        }
    }
    let (solved, rerr, oerr, shift, _) = best?;
    Some((seg_buf, seg_len, solved, rerr, oerr, shift))
}

/// Plans tick-by-tick air controls from `query.index` to the next rotation/angular-velocity update.
pub(super) fn plan(
    frames: &[NetworkFrame],
    ticks: &UpdateTicks,
    overrides: &HashMap<(CarLife, usize), u64>,
    withheld: Withheld,
    q: &AirScheduleQuery,
    press: Option<PressInFlight>,
    scratch: Option<(&mut Arena, &mut bool)>,
) -> Option<(AirSchedule, i32)> {
    if q.state.is_on_ground() || ((q.state.is_flipping || press.is_some()) && scratch.is_none()) {
        return None;
    }
    let (rot_a, omega_a, pos_a, _) = rotation_at(q.car, q.index)?;
    if pos_a.z < MIN_Z || !frame_in_play(frames, q.index) {
        return None;
    }
    let t_a = frame_tick(frames, q.index) - q.ticks_before as i64;
    let end = scan_end(frames, ticks, overrides, withheld, q, press)?;
    let total = end.5 - t_a;
    if end.2.z < MIN_Z || !(2..=90).contains(&total) {
        return None;
    }
    let (total, tol) = (total as u32, ROTATION_TOLERANCE_DEGREES.to_radians());
    let lock =
        air::state_pitch_lock_ticks(q.state.flip_time, q.state.is_flipping, q.state.has_flipped);
    let ok = |r: f32, o: f32| r <= tol && o <= ANGULAR_VELOCITY_TOLERANCE;
    let mk = |sb: &[u32], sv: &[AirControls]| build_schedule(q.player, q.now, total, sb, sv);

    if !q.state.is_flipping && press.is_some_and(|p| p.start_tick > q.now + u64::from(total)) {
        let (sb, sl, solved, re, oe) =
            solve_free_flight((rot_a, omega_a, end.0, end.1), total, lock, tol);
        if ok(re, oe) {
            return Some((mk(&sb[..sl], &solved), 0));
        }
        if press.is_some_and(|p| p.start_tick > q.now + u64::from(total) + 3) {
            return None;
        }
    }

    let (sb, sl, solved, re, oe, shift) = match scratch {
        Some((sc, pk)) if q.state.is_flipping || press.is_some() => {
            solve_flip_plan(q, (rot_a, omega_a), &end, total, (press, tol), (sc, pk))?
        }
        _ => {
            let (sb, sl, solved, re, oe) =
                solve_free_flight((rot_a, omega_a, end.0, end.1), total, lock, tol);
            (sb, sl, solved, re, oe, 0)
        }
    };
    ok(re, oe).then(|| (mk(&sb[..sl], &solved), shift))
}

#[inline]
fn split_segments_into(total: u32, parts: u32, out: &mut [u32; MAX_SEGMENTS]) -> usize {
    for i in 0..parts {
        out[i as usize] = total * (i + 1) / parts - total * i / parts;
    }
    parts as usize
}

fn build_schedule(
    player: PlayerIndex,
    now: u64,
    total: u32,
    segs: &[u32],
    solved: &[AirControls],
) -> AirSchedule {
    let (mut entries, mut tick) = (Vec::with_capacity(segs.len()), now + 1);
    for (c, n) in solved.iter().zip(segs) {
        entries.push((tick, *c));
        tick += u64::from(*n);
    }
    AirSchedule {
        player,
        end_tick: now + u64::from(total),
        entries,
    }
}

fn solve_free_flight(
    (ra, wa, rb, wb): (Mat3A, Vec3A, Mat3A, Vec3A),
    total: u32,
    lock: u32,
    tol: f32,
) -> ([u32; MAX_SEGMENTS], usize, Vec<AirControls>, f32, f32) {
    let parts = total.div_ceil(4).max(1);
    let mut sb = [0u32; MAX_SEGMENTS];
    let sl = split_segments_into(total, parts, &mut sb);
    let constant = air::solve_span(ra, wa, wb, total, SPAN_REFINEMENTS);
    let prior = [constant; MAX_SEGMENTS];
    let (solved, re, oe) = air::solve_bvp(ra, wa, rb, wb, &sb[..sl], &prior[..sl], lock);
    let fin = re.is_finite() && oe.is_finite();
    if parts == 1
        && total >= 2
        && (!fin || re > FREE_RETRY_ROT_DEGREES.to_radians() || oe > FREE_RETRY_OMEGA)
    {
        let mut s2 = [0u32; MAX_SEGMENTS];
        let l2 = split_segments_into(total, 2, &mut s2);
        let (sv2, r2, o2) = air::solve_bvp(ra, wa, rb, wb, &s2[..l2], &[constant; 2], lock);
        if r2.is_finite() && o2.is_finite() {
            let (w1, w2) = (
                re <= tol && oe <= ANGULAR_VELOCITY_TOLERANCE,
                r2 <= tol && o2 <= ANGULAR_VELOCITY_TOLERANCE,
            );
            let lt = r2 / tol + o2 / ANGULAR_VELOCITY_TOLERANCE
                < re / tol + oe / ANGULAR_VELOCITY_TOLERANCE;
            if (w2 && !w1) || (w2 == w1 && (!fin || lt)) {
                return (s2, l2, sv2, r2, o2);
            }
        }
    }
    (sb, sl, solved, re, oe)
}

fn flip_prior_and_bounds_into(
    start: &CarState,
    (now, press, ptick, segs, free_prior): (
        u64,
        Option<PressInFlight>,
        Option<u64>,
        &[u32],
        Option<AirControls>,
    ),
    (prior, bounds): (
        &mut [AirControls; MAX_SEGMENTS],
        &mut [(f32, f32); MAX_SEGMENTS * 3],
    ),
) {
    use rocketsim::consts::car::flip as fc;
    let lock_end = fc::TORQUE_TIME + fc::PITCHLOCK_EXTRA_TIME;
    let hb = |s: f32| (-1.0 + f32::from(s > 0.0), 1.0 - f32::from(s < 0.0));
    let ap = |pitch: f32| AirControls {
        pitch,
        ..AirControls::default()
    };
    let mut set_row = |i: usize, p: AirControls, pb: (f32, f32)| {
        prior[i] = p;
        bounds[i * 3..i * 3 + 3].copy_from_slice(&[pb, (-1.0, 1.0), (-1.0, 1.0)]);
    };
    if start.is_flipping {
        let sign = if start.flip_rel_torque.y != 0.0 {
            start.flip_rel_torque.y.signum()
        } else {
            0.0
        };
        let mut el = 0u32;
        for (i, &n) in segs.iter().enumerate() {
            let t0 = start.flip_time + el as f32 / 120.0;
            el += n;
            let t1 = start.flip_time + el as f32 / 120.0;
            let act = sign != 0.0 && t0 < fc::TORQUE_TIME && t1 < lock_end;
            set_row(
                i,
                ap(if act { 0.5 * sign } else { 0.0 }),
                if act { hb(sign) } else { (-1.0, 1.0) },
            );
        }
        return;
    }
    let cs = press.map_or(0.0, |p| {
        if p.pitch.abs() > 0.1 {
            (-p.pitch).signum()
        } else {
            0.0
        }
    });
    let (bc, mut tick) = (free_prior.unwrap_or_default(), now);
    for (i, &n) in segs.iter().enumerate() {
        let (s0, s1) = (tick, tick + u64::from(n));
        tick = s1;
        let (sa, ta) = (
            ptick.is_some_and(|at| s0 >= at),
            ptick.is_some_and(|at| s1 > at),
        );
        let wl = ptick.is_some_and(|at| (s1.saturating_sub(at)) as f32 / 120.0 < lock_end);
        set_row(
            i,
            if ta { ap(0.5 * cs) } else { bc },
            if sa && cs != 0.0 && wl {
                hb(cs)
            } else {
                (-1.0, 1.0)
            },
        );
    }
}

/// Active pure-Rust bit-exact stepper carried across BVP segments and Jacobian rewinds.
#[derive(Clone, Copy)]
enum FlipFast {
    Air(FreeAirCar),
    Surface(FastSurfaceCar),
}

impl FlipFast {
    #[inline]
    fn init_air(car: &CarState, clock: bool, cfg: CarBodyConfig) -> Option<Self> {
        (FreeAirCar::can_start(car) && in_free_air_oriented(car.phys.pos, car.phys.rot_mat, &cfg))
            .then(|| Self::Air(FreeAirCar::with_flip_clock_started(*car, cfg, clock)))
    }
    #[inline]
    fn init_surface(car: &CarState, clock: bool, ctx: FlipFastCtx<'_>) -> Option<Self> {
        let derived = car.flip_time > 0.0 || car.is_flipping || car.has_flipped;
        (clock == derived)
            .then(|| FastSurfaceCar::init(car, ctx.0, true, ctx.1).map(Self::Surface))
            .flatten()
    }
    #[inline]
    fn init(
        car: &CarState,
        clock: bool,
        cfg: CarBodyConfig,
        ctx: Option<FlipFastCtx<'_>>,
    ) -> Option<Self> {
        Self::init_air(car, clock, cfg)
            .or_else(|| ctx.and_then(|c| Self::init_surface(car, clock, c)))
    }
}

#[derive(Clone)]
struct FlipStepState {
    car: CarState,
    tick: u64,
    flip_clock_started: bool,
    fast: Option<FlipFast>,
    scratch_seq: Option<u64>,
}

impl FlipStepState {
    fn new_with_fast(
        car: CarState,
        tick: u64,
        cfg: CarBodyConfig,
        ctx: Option<FlipFastCtx<'_>>,
    ) -> Self {
        let clock = car.flip_time > 0.0 || car.is_flipping || car.has_flipped;
        Self {
            car,
            tick,
            flip_clock_started: clock,
            fast: FlipFast::init(&car, clock, cfg, ctx),
            scratch_seq: None,
        }
    }
    #[inline]
    fn commit(
        &mut self,
        car: CarState,
        tick: u64,
        clock: bool,
        fast: Option<FlipFast>,
        seq: Option<u64>,
    ) -> (Mat3A, Vec3A) {
        (
            self.car,
            self.tick,
            self.flip_clock_started,
            self.fast,
            self.scratch_seq,
        ) = (car, tick, clock, fast, seq);
        (self.car.phys.rot_mat, clamp_omega(self.car.phys.ang_vel))
    }
}

struct FlipStepEnv<'a> {
    scratch: &'a mut Arena,
    seq: u64,
    parked: Option<BallState>,
    hb: CarBodyConfig,
    fctx: Option<FlipFastCtx<'a>>,
    press: Option<PressInFlight>,
    ptick: Option<u64>,
    boost: bool,
    thr: f32,
}

impl<'a> FlipStepEnv<'a> {
    fn step_segment(
        &mut self,
        state: &mut FlipStepState,
        c: AirControls,
        n: u32,
    ) -> (Mat3A, Vec3A) {
        let base = |p, y, r, j| CarControls {
            pitch: p,
            yaw: y,
            roll: r,
            ..car_controls(self.thr, 0.0, false, self.boost, j)
        };
        let const_ctl = base(c.pitch, c.yaw, c.roll, false);
        let press_ctl = self
            .press
            .zip(self.ptick)
            .filter(|&(_, at)| at > state.tick && at <= state.tick + u64::from(n))
            .map(|(d, at)| (at, base(d.pitch, d.yaw, 0.0, true)));
        let cfor = |t: u64| match press_ctl {
            Some((at, pc)) if t == at => pc,
            _ => const_ctl,
        };

        if self.parked.is_none() {
            let air = match state.fast {
                Some(FlipFast::Air(f)) => Some(f),
                None => match FlipFast::init_air(&state.car, state.flip_clock_started, self.hb) {
                    Some(FlipFast::Air(f)) => Some(f),
                    _ => None,
                },
                Some(FlipFast::Surface(_)) => None,
            };
            if let Some(mut f) = air {
                let mut tick = state.tick;
                if (0..n).all(|_| {
                    tick += 1;
                    f.step_tick(cfor(tick));
                    in_free_air_oriented(f.state.phys.pos, f.state.phys.rot_mat, &self.hb)
                }) {
                    return state.commit(
                        f.state,
                        tick,
                        f.flip_clock_started(),
                        Some(FlipFast::Air(f)),
                        None,
                    );
                }
            }
            if let Some(ctx) = self.fctx
                && let Some(FlipFast::Surface(mut stp)) = match state.fast {
                    Some(s @ FlipFast::Surface(_)) => Some(s),
                    _ => FlipFast::init_surface(&state.car, state.flip_clock_started, ctx),
                }
            {
                let (mut tick, mut clock) = (state.tick, state.flip_clock_started);
                if (0..n).all(|_| {
                    tick += 1;
                    stp.step_tick(ctx.0, ctx.1, cfor(tick)) && {
                        let s = stp.state();
                        clock |= s.is_flipping || s.has_flipped;
                        true
                    }
                }) {
                    return state.commit(
                        stp.into_state(),
                        tick,
                        clock,
                        Some(FlipFast::Surface(stp)),
                        None,
                    );
                }
            }
        }

        if state.scratch_seq != Some(self.seq) {
            self.scratch.clear_persistent_manifolds();
            self.scratch.reset_car_transient_contacts(0);
            if let Some(p) = self.parked {
                self.scratch.set_ball_state(p);
            }
            let saved_ft = state.car.flip_time;
            let pres = !state.flip_clock_started
                && !state.car.is_flipping
                && !state.car.has_flipped
                && saved_ft > 0.0;
            let mut seed = state.car;
            if pres {
                seed.flip_time = 0.0;
            }
            seed_car(self.scratch, seed, state.tick);
            if pres {
                self.scratch.edit_car_state(0, |s| s.flip_time = saved_ft);
            }
        }
        let (mut tick, mut clock) = (state.tick, state.flip_clock_started);
        for _ in 0..n {
            tick += 1;
            self.scratch.set_car_controls(0, cfor(tick));
            self.scratch.step_tick();
            let cur = self.scratch.get_car_state(0);
            clock |= cur.is_flipping || cur.has_flipped;
        }
        self.seq += 1;
        state.commit(
            *self.scratch.get_car_state(0),
            tick,
            clock,
            None,
            Some(self.seq),
        )
    }
}

/// Calibrates an ongoing flip's `flip_time` (in integer ticks) from vertical Z-damping.
fn calibrate_flip_time_zdamp(
    st: &CarState,
    rot_a: Mat3A,
    omega_a: Vec3A,
    (pos_b, vel_b): (Vec3A, Vec3A),
    total: u32,
    scratch: &Arena,
) -> Option<i32> {
    use rocketsim::consts::{TICK_TIME, car as cc};
    if st.flip_time >= 0.30
        || st.flip_time + total as f32 * TICK_TIME < 0.10
        || (st.phys.vel.z.abs() <= 30.0 && vel_b.z.abs() <= 30.0)
    {
        return None;
    }
    let m = &scratch.get_config().mutators;
    let (gz, ba, bu) = (m.gravity.z, m.boost_accel_ground, m.boost_used_per_second);
    let ac = AirControls {
        pitch: st.controls.pitch,
        yaw: st.controls.yaw,
        roll: st.controls.roll,
    };
    let fk = air::FlipKinematics {
        is_flipping: st.is_flipping,
        has_flipped: st.has_flipped,
        flip_time: st.flip_time,
        flip_rel_torque: st.flip_rel_torque,
    };
    let axes = air::fly_flip_axes(rot_a, omega_a, &[(ac, total)], fk);
    let clamp_spd = |vel: &mut Vec3A| {
        let sp = vel.length();
        if sp > cc::MAX_SPEED {
            *vel *= cc::MAX_SPEED / sp;
        }
    };
    let sim = |offset: i32| -> Option<(Vec3A, Vec3A)> {
        let mut ft = st.flip_time + offset as f32 * TICK_TIME;
        if ft < 0.0 {
            return None;
        }
        let (mut pos, mut vel) = (st.phys.pos, st.phys.vel);
        let (mut bamt, mut ib, mut bt, mut iflip) =
            (st.boost, st.is_boosting, st.boosting_time, st.is_flipping);
        let (wb, thr_in) = (st.controls.boost, st.controls.throttle.clamp(-1.0, 1.0));
        for &(fwd, _) in &axes {
            clamp_spd(&mut vel);
            if iflip
                && (cc::flip::Z_DAMP_START..=cc::flip::TORQUE_TIME).contains(&ft)
                && (vel.z < 0.0 || ft < cc::flip::Z_DAMP_END)
            {
                let dv = (-vel.z) * cc::flip::Z_DAMP_120;
                if dv.abs() >= cc::flip::Z_DAMP_MIN_SPEED {
                    vel.z += dv;
                }
            }
            if iflip {
                let still = st.has_flipped && ft < cc::flip::TORQUE_TIME;
                iflip = still;
                ft = if still { ft + TICK_TIME } else { TICK_TIME };
            } else {
                ft += TICK_TIME;
            }
            let ts = if ib { 1.0 } else { thr_in };
            if ts != 0.0 {
                vel += fwd * (cc::drive::THROTTLE_AIR_ACCEL * ts * TICK_TIME);
            }
            if ib {
                bamt = (bamt - bu * TICK_TIME).max(0.0);
                ib = bamt != 0.0 && (wb || bt < cc::boost::MIN_TIME);
            } else {
                ib = wb && bamt > 0.0;
            }
            if ib {
                bt += TICK_TIME;
                vel += fwd * (ba * TICK_TIME);
            } else {
                bt = 0.0;
            }
            vel.z += gz * TICK_TIME;
            pos += vel * TICK_TIME;
        }
        clamp_spd(&mut vel);
        Some((pos, vel))
    };
    let (p0, v0) = sim(0)?;
    if !(p0.is_finite() && v0.is_finite())
        || (v0 - vel_b).truncate().length() >= 35.0
        || (v0.z - vel_b.z).abs() <= 20.0
    {
        return None;
    }
    let zc = |p: Vec3A, v: Vec3A| (p.z - pos_b.z).abs() + 0.1 * (v.z - vel_b.z).abs();
    let bz = zc(p0, v0);
    let mut best: Option<(i32, f32, f32, f32)> = None;
    for off in -4i32..=12 {
        let Some((p, v)) = sim(off) else { continue };
        let (c, sc) = (zc(p, v), zc(p, v) + 0.02 * off.abs() as f32);
        if c.is_finite() && best.is_none_or(|b| sc < b.1 - 1e-4) {
            best = Some((off, sc, c, (v.z - vel_b.z).abs()));
        }
    }
    let (off, _, bc, dvz) = best?;
    (off != 0 && bc < 4.5 && bc < bz * 0.45 && dvz < 15.0).then_some(off)
}

#[cfg(test)]
mod tests {
    use rocketsim::{ArenaConfig, GameMode, Team};

    use super::*;
    use crate::fast_plane::select_plane_for_pos;
    use crate::fast_roll::make_no_pads_soccar_config;
    use crate::testkit::{assert_vec_bits, load_soccar_meshes, seed_arena_car};

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    fn mkc(pv: ([f32; 3], [f32; 3], [f32; 3]), b: f32, fl: Option<(f32, f32, f32)>) -> CarState {
        blk! {
            let mut s = CarState::DEFAULT; s.set_contact_flags(false, [false; 4]);
            (s.phys.pos, s.phys.vel, s.phys.ang_vel, s.phys.rot_mat, s.boost, s.has_jumped) = (Vec3A::from(pv.0), Vec3A::from(pv.1), Vec3A::from(pv.2), Mat3A::IDENTITY, b, true);
            if let Some((ft, rx, ry)) = fl { (s.has_flipped, s.is_flipping, s.flip_time, s.flip_rel_torque) = (true, true, ft, Vec3A::new(rx, ry, 0.0)); }
            s
        }
    }
    fn ac(pitch: f32, yaw: f32, roll: f32) -> AirControls {
        AirControls { pitch, yaw, roll }
    }
    fn mk_arena(mode: GameMode, hb: CarBodyConfig) -> Arena {
        blk! {
            let mut cfg = if mode == GameMode::Soccar { make_no_pads_soccar_config() } else { ArenaConfig::new(mode) }; cfg.rng_seed = Some(0);
            let mut a = Arena::new_with_config(cfg); a.add_car(Team::Blue, hb);
            let mut b = BallState::default(); b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0); a.set_ball_state(b); a.sleep_ball(); a
        }
    }
    fn roll_truth(
        mh: (GameMode, CarBodyConfig),
        st: CarState,
        segs: &[(AirControls, u32)],
        (pt, bst, thr): (Option<u64>, bool, f32),
    ) -> (CarState, (Mat3A, Vec3A)) {
        blk! {
            let (mut truth, mut t, mut seg1) = (mk_arena(mh.0, mh.1), 0u64, (Mat3A::IDENTITY, Vec3A::ZERO)); seed_arena_car(&mut truth, st, false);
            for (i, &(ctrl, n)) in segs.iter().enumerate() {
                for _ in 0..n {
                    t += 1;
                    let mut c = car_controls(thr, 0.0, false, bst, false);
                    if Some(t) == pt { c = CarControls { pitch: -1.0, jump: true, ..CarControls::default() }; } else { (c.pitch, c.yaw, c.roll) = (ctrl.pitch, ctrl.yaw, ctrl.roll); }
                    truth.set_car_controls(0, c); truth.step_tick();
                }
                if i == 1 { let s = truth.get_car_state(0); seg1 = (s.phys.rot_mat, clamp_omega(s.phys.ang_vel)); }
            }
            (*truth.get_car_state(0), seg1)
        }
    }

    #[test]
    fn calibrate_flip_time_zdamp_recovers_offsets() {
        blk! {
            let mut a = mk_arena(GameMode::TheVoid, Hitbox::Octane.config());
            let ts = mkc(([0.0, 0.0, 600.0], [1000.0, -400.0, -900.0], [0.0, 4.0, 0.0]), 0.0, Some((0.117, 0.0, 1.0)));
            a.seed_car_state(0, ts); a.refresh_car_contacts(0);
            for _ in 0..8 { a.set_car_controls(0, CarControls::default()); a.step_tick(); }
            let end = a.get_car_state(0); let pv = (end.phys.pos, end.phys.vel);
            for ws in [-3i32, 2] { let mut st = ts; st.flip_time += ws as f32 / 120.0; assert_eq!(calibrate_flip_time_zdamp(&st, st.phys.rot_mat, st.phys.ang_vel, pv, 8, &a), Some(-ws)); }
        }
    }

    #[test]
    fn flip_step_segment_preserves_unstarted_flip_clock_across_segments() {
        blk! {
            let (hb, press) = (Hitbox::Octane.config(), Some(PressInFlight { start_tick: 9, pitch: -1.0, yaw: 0.0 }));
            let segs = [(ac(1.0, 0.25, 0.0), 4u32), (ac(1.0, -0.25, 0.0), 4), (ac(0.5, 0.0, 0.2), 4)];
            for (lbl, pos) in [("free_air", [0.0, 0.0, 700.0]), ("scratch_fallback", [0.0, 0.0, 1980.0])] {
                let start = mkc((pos, [400.0, 0.0, 100.0], [0.0; 3]), 0.0, None);
                let (te, s1t) = roll_truth((GameMode::TheVoid, hb), start, &segs, (Some(9), false, 0.0));
                let tw = clamp_omega(te.phys.ang_vel); assert!(te.is_flipping && te.has_flipped, "{lbl}");
                let mut sc = mk_arena(GameMode::TheVoid, hb);
                let mut env = FlipStepEnv { scratch: &mut sc, seq: 0, parked: None, hb, fctx: None, press, ptick: Some(9), boost: false, thr: 0.0 };
                let mut st = FlipStepState::new_with_fast(start, 0, hb, None); let (mut s1_st, mut out) = (st.clone(), (Mat3A::IDENTITY, Vec3A::ZERO));
                for (i, &(c, n)) in segs.iter().enumerate() {
                    if i == 1 { assert!(!st.flip_clock_started && st.car.flip_time > 0.0, "{lbl}"); s1_st = st.clone(); }
                    out = env.step_segment(&mut st, c, n);
                    if i == 1 { assert!(out == s1t && !st.flip_clock_started, "{lbl}: seg 1"); }
                }
                assert!(st.flip_clock_started && out == (te.phys.rot_mat, tw), "{lbl}: final");
                let mut ro = (Mat3A::IDENTITY, Vec3A::ZERO); for &(c, n) in &segs[1..] { ro = env.step_segment(&mut s1_st, c, n); }
                assert_eq!(ro, (te.phys.rot_mat, tw), "{lbl}: rewound");
            }
        }
    }

    #[test]
    fn flip_step_segment_fast_paths_match_arena_step_tick() {
        blk! {
            let (hb, segs) = (Hitbox::Octane.config(), [(ac(0.6, 0.3, -0.4), 4u32), (ac(0.2, -0.5, 0.25), 4)]);
            let fcfg = FastPlaneConfig::for_config(hb);
            macro_rules! fp { ($($l:expr, $m:expr, $fc:expr, $st:expr, $sg:expr, $b:expr, $th:expr => $p:pat_param,)*) => {{$(
                let (lbl, m, fctx, st0, sg, boost, thr) = ($l, $m, $fc, $st, $sg, $b, $th);
                let (te, _) = roll_truth((m, hb), st0, sg, (None, boost, thr));
                let mut sc = mk_arena(m, hb);
                let mut env = FlipStepEnv { scratch: &mut sc, seq: 0, parked: None, hb, fctx, press: None, ptick: None, boost, thr };
                let (mut fst, mut out) = (FlipStepState::new_with_fast(st0, 0, hb, fctx), (Mat3A::IDENTITY, Vec3A::ZERO));
                for &(c, n) in sg { out = env.step_segment(&mut fst, c, n); }
                let e = &te.phys;
                for (a, b, k) in [(out.0.x_axis, e.rot_mat.x_axis, "rot.x"), (out.0.y_axis, e.rot_mat.y_axis, "rot.y"), (out.0.z_axis, e.rot_mat.z_axis, "rot.z"), (out.1, clamp_omega(e.ang_vel), "omega"), (fst.car.phys.pos, e.pos, "pos"), (fst.car.phys.vel, e.vel, "vel")] {
                    assert_vec_bits(a, b, &format!("{lbl} {k}"));
                }
                assert!(env.seq == 0 && matches!(fst.fast, $p));
            )*}}; }
            let air = mkc(([0.0, 0.0, 650.0], [800.0, -250.0, 120.0], [0.4, 2.5, -0.8]), 45.0, Some((0.14, 0.3, 0.95)));
            fp! { "free_air_active_flip", GameMode::TheVoid, None, air, &segs, true, 1.0 => Some(FlipFast::Air(_)), }
            if !load_soccar_meshes() { return; }
            let ctx = Some(FlipFastCtx(&fcfg, Some(soccar_static_world().expect("soccar static world"))));
            let low = mkc(([0.0, 0.0, 36.0], [500.0, 0.0, 260.0], [0.0; 3]), 30.0, Some((0.12, 0.0, 1.0)));
            let wall = mkc(([1750.0, 5025.0, 450.0], [0.0, -200.0, 100.0], [0.0, 1.0, 0.0]), 30.0, Some((0.15, 0.0, 1.0)));
            assert!(!in_free_air_oriented(low.phys.pos, low.phys.rot_mat, &hb) && !in_free_air_oriented(wall.phys.pos, wall.phys.rot_mat, &hb) && select_plane_for_pos(wall.phys.pos).is_none());
            fp! {
                "low_floor_plane_flip", GameMode::Soccar, ctx, low, &segs[..1], false, 1.0 => Some(FlipFast::Surface(FastSurfaceCar::Plane(_))),
                "near_backwall_mesh_flip", GameMode::Soccar, ctx, wall, &segs, false, 0.5 => Some(FlipFast::Surface(FastSurfaceCar::Mesh(_))),
            }
        }
    }
}
