//! DP shortest-path placement of car update ticks (`+/- REACH` ticks per update) using exact/fast
//! forward rollout matching; keeps near-car or unreproducible intervals pinned.

use std::collections::HashMap;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::CarStatus;
use replicar_format::record::{Body, Car, Controls, Frame};
use rocketsim::{
    ActivationState, Arena, ArenaSnapshot, BallState, CarBodyConfig, CarState, GameMode, Team,
};

use crate::air::{self, AirControls};
use crate::fast_air::{
    BallClearance, FreeAirCar, aabb_in_free_air_interior, ball_can_touch_any_surface,
    ball_can_touch_tight, car_motion_aabb, in_free_air_oriented, quantize_axis_byte,
};
use crate::fast_mesh::{SoccarStaticWorld, soccar_static_world};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig};
use crate::fast_roll::{
    BallCacheKey, EXACT_BALL_CLEAR_R_SQ, FastSurfaceCar as FastCar, axis_differs_quantized,
    ball_phys_finite as ball_state_is_finite, car_state_bits_eq,
    controls_bits_eq as control_bits_eq, controls_differ_quantized,
    first_tape_diff as first_diff_controls,
    make_no_pads_soccar_config as make_scratch_arena_config, pitch_differs_quantized,
    tapes_bits_eq as controls_eq,
};
use crate::hitbox::Hitbox;
use crate::opt::{
    broyden_rank1_col_f32 as broyden_rank1_update, invalidate_broyden,
    lm_predicted_reduction_col_f32 as lm_predicted_reduction,
    solve_lm_step_col_f32 as solve_lm_step,
};
use crate::restore;
use crate::traj_refine::probe_has_zero_physics_effect;

const REACH: i64 = 4;
const MOVES: usize = (2 * REACH + 1) as usize;
const RIGID_BRIDGE_PAD: usize = 2;
const RIGID_CLEAN_ERR: f32 = 0.25;
const ADAPTIVE_REACH: i64 = 2;
// A two-tick search covers ordinary timing jitter. Retain the wider
// search for large discontinuities. A move that reaches the limit is
// revisited on the next pass even when its neighbours have not changed.
const ADAPTIVE_REACH_ERR: f32 = 40.0;
const FAR_BALL: f32 = 0.0;
const FAR_CAR: f32 = 180.0;
const LONGEST: usize = 40;
const SHORTEST: usize = 1;
const WORTH: f32 = 0.75;
const AGAIN: usize = 48;
const JOINT_WORTH: f32 = 2.0;
const PRICE: f32 = 0.1;
const PRICE_STEP: f32 = 0.08;
const PRICE_SHIFT: f32 = 0.005;
const ROBUST_KNEE: f32 = 12.0;
const ROBUST_KNEE_JUMP: f32 = 30.0;
const SAME: f32 = 1.0;
const BALL_GUARD_DIST: f32 = 240.0;
const PRESS_REACH: usize = 8;
const PRESS_WORTH: f32 = 0.75;
const FOLLOW: usize = 16;
const CHANGE_REACH: usize = 4;
const CHANGE_WORTH: f32 = 0.25;
const CHANGE_MOVES: usize = 3;
const ANALOG_EDGE_EPS: f32 = 0.025;
const LM_FD_STEP: f32 = 0.08;

fn set_slice<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

fn robust_cost(c: f32, knee: f32) -> f32 {
    if !c.is_finite() {
        return f32::INFINITY;
    }
    let c = c.max(0.0);
    if c <= knee {
        c
    } else {
        knee + knee * (1.0 + (c - knee) / knee).ln()
    }
}

fn flip_dir_ok(state: &CarState, target: &Car) -> bool {
    if !state.is_flipping || !target.internals.is_flipping {
        return true;
    }
    let a = Vec3A::new(state.flip_rel_torque.x, state.flip_rel_torque.y, 0.0);
    let b = Vec3A::new(
        target.internals.flip_relative_torque[0],
        target.internals.flip_relative_torque[1],
        0.0,
    );
    a.length_squared() <= 1e-4 || b.length_squared() <= 1e-4 || a.dot(b) >= 0.0
}

fn car_at(frames: &[Frame], row: usize, p: usize) -> Option<&Car> {
    frames.get(row)?.state.cars.get(p)?.as_ref()
}

fn min_ball_dist(frames: &[Frame], p: usize, a: usize, b: usize) -> f32 {
    frames[a..=b].iter().fold(f32::INFINITY, |best, f| {
        f.state
            .cars
            .get(p)
            .and_then(Option::as_ref)
            .map_or(best, |c| {
                let d = Vec3A::from(f.state.ball.body.position) - Vec3A::from(c.body.position);
                best.min(d.length())
            })
    })
}

fn min_car_dist(frames: &[Frame], p: usize, a: usize, b: usize) -> f32 {
    let mut best = f32::INFINITY;
    for f in &frames[a..=b] {
        let Some(Some(car)) = f.state.cars.get(p) else {
            continue;
        };
        let pos = Vec3A::from(car.body.position);
        for (o, oc) in f.state.cars.iter().enumerate() {
            if o != p
                && let Some(oc) = oc
            {
                best = best.min((Vec3A::from(oc.body.position) - pos).length());
            }
        }
    }
    best
}

fn no_boost_pickup(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    (a..b).all(|r| {
        car_at(frames, r, p)
            .zip(car_at(frames, r + 1, p))
            .is_some_and(|(cur, nxt)| nxt.boost <= cur.boost + 0.01)
    })
}

fn ball_error(ball: &BallState, frame: &Frame) -> f32 {
    (ball.phys.pos - Vec3A::from(frame.state.ball.body.position)).length()
        + 0.1 * (ball.phys.vel - Vec3A::from(frame.state.ball.body.velocity)).length()
}

fn error(state: &CarState, target: &Car) -> f32 {
    (state.phys.pos - Vec3A::from(target.body.position)).length()
        + 0.1 * (state.phys.vel - Vec3A::from(target.body.velocity)).length()
}

fn rot_mat(car: &Car) -> Mat3A {
    let q = Quat::from_array(car.body.rotation);
    if q.is_finite() && q.length_squared() > 1e-8 {
        Mat3A::from_quat(q.normalize())
    } else {
        Mat3A::IDENTITY
    }
}

fn rot_error_rad(a: Mat3A, b: Mat3A) -> f32 {
    let d = a * b.transpose();
    ((d.x_axis.x + d.y_axis.y + d.z_axis.z - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos()
}

fn clamped_omega(omega: Vec3A) -> Vec3A {
    let speed = omega.length();
    if speed > 5.5 {
        omega * (5.5 / speed)
    } else {
        omega
    }
}

#[inline]
fn pose_errors(state: &CarState, target: &Car, clamp_flip: bool) -> (f32, f32, f32, f32) {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let rot = rot_error_rad(state.phys.rot_mat, rot_mat(target));
    let w = state.phys.ang_vel;
    let omega = if clamp_flip && state.is_flipping {
        clamped_omega(w)
    } else {
        w
    };
    (
        pos,
        vel,
        rot,
        (omega - Vec3A::from(target.body.angular_velocity)).length(),
    )
}

fn update_error(state: &CarState, target: &Car) -> f32 {
    if !state.is_on_ground() || !target.internals.is_on_ground {
        return error(state, target);
    }
    let (pos, vel, rot, ang) = pose_errors(state, target, false);
    pos + 0.1 * vel + 8.0 * rot + 0.8 * ang
}

fn press_error(state: &CarState, target: &Car) -> f32 {
    let (pos, vel, rot, ang) = pose_errors(state, target, true);
    pos + 0.1 * vel + 20.0 * rot + 2.0 * ang
}

fn change_error(state: &CarState, target: &Car, check_boost: bool) -> f32 {
    let (pos, vel, rot, ang) = pose_errors(state, target, false);
    let boost = if check_boost {
        (state.boost - target.boost).abs()
    } else {
        0.0
    };
    pos + 0.1 * vel + 30.0 * rot + 3.0 * ang + 2.6 * boost
}

fn jump_flags(state: &CarState) -> [bool; 3] {
    [state.has_jumped, state.has_flipped, state.has_double_jumped]
}

fn car_jumps(car: &Car) -> [bool; 3] {
    [
        car.internals.has_jumped,
        car.internals.has_flipped,
        car.internals.has_double_jumped,
    ]
}

#[inline]
fn car_ends(s: &CarState) -> ([bool; 3], bool, bool) {
    (jump_flags(s), s.is_on_ground(), s.is_jumping)
}

#[inline]
fn target_flags(c: &Car) -> ([bool; 3], bool, bool) {
    (
        car_jumps(c),
        c.internals.is_on_ground,
        c.internals.is_jumping,
    )
}

#[inline]
fn free_air_all(rolled: &[CarState]) -> bool {
    rolled
        .iter()
        .all(|s| !s.is_on_ground() && s.wheels_with_contact().iter().all(Option::is_none))
}

#[inline]
fn jump_knee(start: &Car, target: &Car) -> f32 {
    if car_jumps(start) != car_jumps(target) {
        ROBUST_KNEE_JUMP
    } else {
        ROBUST_KNEE
    }
}

#[inline]
fn ground_poly(u: &[f32], ch: usize, dim: usize, t: f32) -> f32 {
    match (ch, dim) {
        (0, 5) => u[0] + u[2] * t + u[4] * (1.5 * t * t - 0.5),
        (0, 4) => u[0] + u[2] * t,
        (0, _) => u[0],
        (_, 4 | 5) => u[1] + u[3] * t,
        _ => u[1],
    }
}

#[inline]
fn broyden_group_ok(changed: bool, saturated: bool, active: bool, masked: bool) -> Option<bool> {
    if !changed {
        if active && saturated {
            None
        } else {
            Some(true)
        }
    } else if saturated || masked {
        None
    } else {
        Some(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn air_broyden_step_mask<const N: usize>(
    st: &[Controls],
    ot: &[Controls],
    nt: &[Controls],
    uo: &[f32],
    un: &[f32],
    zm: &[bool],
    dim: usize,
    span: (usize, usize, usize),
    skip_rising: bool,
) -> Option<[bool; N]> {
    let ((span_lo, mid, span_hi), mut step_mask) = (span, [false; N]);
    let n = zm.len().min(N);
    step_mask[..n].copy_from_slice(&zm[..n]);
    for j in 0..dim {
        if un[j] == uo[j] {
            continue;
        }
        let (slo, shi) = match (dim == 6, j >= 3) {
            (true, true) => (mid, span_hi),
            (true, false) => (span_lo, mid),
            (false, _) => (span_lo, span_hi),
        };
        let (axis, mut changed, mut saturated) = (j % 3, false, false);
        for k in slo..shi {
            if skip_rising && st[k].jump && (k == 0 || !st[k - 1].jump) {
                continue;
            }
            let (base, ov, nv) = match axis {
                0 => (st[k].pitch, ot[k].pitch, nt[k].pitch),
                1 => (st[k].yaw, ot[k].yaw, nt[k].yaw),
                _ => (st[k].roll, ot[k].roll, nt[k].roll),
            };
            changed |= if axis == 0 {
                pitch_differs_quantized(ov, nv)
            } else {
                axis_differs_quantized(ov, nv)
            };
            saturated |= !((base + uo[j]).abs() <= 1.0 && (base + un[j]).abs() <= 1.0);
        }
        if broyden_group_ok(changed, saturated, !zm[j], zm[j])? {
            step_mask[j] = true;
        }
    }
    Some(step_mask)
}

fn ground_broyden_step_mask<const N: usize>(
    st: &[Controls],
    ot: &[Controls],
    nt: &[Controls],
    uo: &[f32],
    un: &[f32],
    zm: &[bool],
    dim: usize,
) -> Option<[bool; N]> {
    let (len, mut step_mask) = (st.len(), [false; N]);
    let n = zm.len().min(N);
    step_mask[..n].copy_from_slice(&zm[..n]);
    if len == 0 {
        return Some(step_mask);
    }
    let inv_len = 1.0 / len as f32;
    for ch in 0..2usize {
        let (mut moved, mut active, mut masked) = (false, false, false);
        for j in (ch..dim).step_by(2) {
            if un[j] != uo[j] {
                moved = true;
                active |= !zm[j];
                masked |= zm[j];
            }
        }
        if !moved {
            continue;
        }
        let (mut changed, mut saturated) = (false, false);
        for k in 0..len {
            let t = 2.0 * (k as f32 + 0.5) * inv_len - 1.0;
            let (base, ov, nv) = if ch == 0 {
                (st[k].steer, ot[k].steer, nt[k].steer)
            } else {
                (st[k].throttle, ot[k].throttle, nt[k].throttle)
            };
            changed |= axis_differs_quantized(ov, nv);
            let (do_, dn) = (ground_poly(uo, ch, dim, t), ground_poly(un, ch, dim, t));
            saturated |= !((base + do_).abs() <= 1.0 && (base + dn).abs() <= 1.0);
        }
        if broyden_group_ok(changed, saturated, active, masked)? {
            for j in (ch..dim).step_by(2) {
                step_mask[j] = true;
            }
        }
    }
    Some(step_mask)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeBackend {
    FreeAir,
    Surface,
    Bullet,
}

#[derive(Clone, Copy)]
enum FdBase {
    Uninit,
    Probe(ProbeBackend, [f32; 12]),
    Exact,
}

#[derive(Default)]
struct LmBufs {
    seed_tape: Vec<Controls>,
    cur_tape: Vec<Controls>,
    probe_tape: Vec<Controls>,
    cand_buf: Vec<Controls>,
    cur_rolled: Vec<CarState>,
    rolled_buf: Vec<CarState>,
    best_tape: Vec<Controls>,
    best_rolled: Vec<CarState>,
    seen_cliff: Vec<[u8; LONGEST]>,
}

impl LmBufs {
    fn seed(&mut self, tape: &[Controls], rolled: &[CarState]) {
        set_slice(&mut self.seed_tape, tape);
        set_slice(&mut self.cur_rolled, &rolled[..tape.len()]);
    }

    fn commit(&mut self, from_cur: bool) {
        set_slice(&mut self.cur_rolled, &self.rolled_buf);
        set_slice(
            &mut self.best_tape,
            if from_cur {
                &self.cur_tape
            } else {
                &self.seed_tape
            },
        );
        set_slice(&mut self.best_rolled, &self.rolled_buf);
    }

    fn accept_seed(&mut self, from_probe: bool) {
        set_slice(
            &mut self.seed_tape,
            if from_probe {
                &self.probe_tape
            } else {
                &self.cand_buf
            },
        );
        self.commit(false);
    }
}

fn res_sq(r: &[f32; 12], n: usize) -> f32 {
    r[..n].iter().map(|x| x * x).sum()
}

fn count_ground_transitions(start_on_ground: bool, rolled: &[CarState]) -> (usize, usize) {
    let r = rolled
        .iter()
        .fold((start_on_ground, 0usize, 0usize), |(prev, l, t), s| {
            let g = s.is_on_ground();
            (g, l + usize::from(!prev && g), t + usize::from(prev && !g))
        });
    (r.1, r.2)
}

#[derive(Clone, Copy)]
enum AirValid {
    Flip([bool; 3]),
    FreeAir(([bool; 3], bool, bool)),
    Mixed {
        flags: ([bool; 3], bool, bool),
        start_gnd: bool,
        max_l: usize,
        max_t: usize,
    },
}

enum LmMode {
    Air {
        lo: usize,
        mid: usize,
        hi: usize,
        cancel: f32,
        skip_jump: bool,
        val: AirValid,
    },
    Ground {
        flags: ([bool; 3], bool, bool),
        inv_len: f32,
    },
}

#[derive(Clone, Copy)]
struct ChangeLmCtx<'a> {
    frames: &'a [Frame],
    a: usize,
    start: &'a Car,
    start_seed: SeedState,
    target: &'a Car,
    base_tape: &'a [Controls],
    cur_rolled: &'a [CarState],
    flags: ([bool; 3], bool, bool),
    check_boost: bool,
    cur_cost: f32,
    ball_limit: Option<f32>,
}

struct LmCfg<'a, const N: usize> {
    lc: ChangeLmCtx<'a>,
    target_rot: Mat3A,
    target_ang: Vec3A,
    len: usize,
    dim: usize,
    res_dim: usize,
    budget: (usize, usize),
    prior_w: [f32; N],
    mode: LmMode,
}

impl<'a, const N: usize> LmCfg<'a, N> {
    fn new(
        lc: &ChangeLmCtx<'a>,
        pose: Option<(Mat3A, Vec3A)>,
        dims: (usize, usize),
        budget: (usize, usize),
        prior_w: [f32; N],
        mode: LmMode,
    ) -> Self {
        let (target_rot, target_ang) = pose.unwrap_or_else(|| {
            (
                rot_mat(lc.target),
                Vec3A::from(lc.target.body.angular_velocity),
            )
        });
        Self {
            lc: *lc,
            target_rot,
            target_ang,
            len: lc.base_tape.len(),
            dim: dims.0,
            res_dim: dims.1,
            budget,
            prior_w,
            mode,
        }
    }

    fn build_tape(&self, seed_tape: &[Controls], u: &[f32; N], out: &mut Vec<Controls>) {
        set_slice(out, seed_tape);
        match self.mode {
            LmMode::Air {
                lo,
                mid,
                hi,
                skip_jump,
                ..
            } => {
                for k in lo..hi {
                    if skip_jump && seed_tape[k].jump && (k == 0 || !seed_tape[k - 1].jump) {
                        continue;
                    }
                    let (off, c) = (if self.dim == 6 && k >= mid { 3 } else { 0 }, &mut out[k]);
                    c.pitch = (c.pitch + u[off]).clamp(-1.0, 1.0);
                    c.yaw = (c.yaw + u[off + 1]).clamp(-1.0, 1.0);
                    c.roll = (c.roll + u[off + 2]).clamp(-1.0, 1.0);
                }
            }
            LmMode::Ground { inv_len, .. } => {
                for (k, c) in out.iter_mut().enumerate() {
                    let t = 2.0 * (k as f32 + 0.5) * inv_len - 1.0;
                    c.steer = (c.steer + ground_poly(u, 0, self.dim, t)).clamp(-1.0, 1.0);
                    c.throttle = (c.throttle + ground_poly(u, 1, self.dim, t)).clamp(-1.0, 1.0);
                }
            }
        }
    }

    fn eval_res(&self, s: &CarState) -> Option<[f32; 12]> {
        let dr = air::rotation_vector(s.phys.rot_mat, self.target_rot) * (1.0 / 0.008_726_646);
        let w = s.phys.ang_vel;
        let omega = if self.res_dim == 6 || s.is_flipping {
            clamped_omega(w)
        } else {
            w
        };
        let dw = (omega - self.target_ang) * 20.0;
        let r = if self.res_dim == 12 {
            let dp = (s.phys.pos - Vec3A::from(self.lc.target.body.position)) * 2.0;
            let dv = (s.phys.vel - Vec3A::from(self.lc.target.body.velocity)) * 0.2;
            [
                dp.x, dp.y, dp.z, dv.x, dv.y, dv.z, dr.x, dr.y, dr.z, dw.x, dw.y, dw.z,
            ]
        } else {
            [
                dr.x, dr.y, dr.z, dw.x, dw.y, dw.z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        };
        r.iter().all(|v| v.is_finite()).then_some(r)
    }

    fn eval_exact(
        &self,
        s: &mut Scratch,
        tape: &[Controls],
        out: &mut Vec<CarState>,
    ) -> Option<[f32; 12]> {
        let bl = self.lc.ball_limit;
        s.roll_tape_opt::<false>(self.lc.start_seed, tape, self.len, bl.is_some(), out);
        let ball_ok = bl.is_none_or(|l| {
            ball_error(&s.ball_state(), &self.lc.frames[self.lc.a + self.len]) <= l
        });
        (self.valid(out, true) && ball_ok)
            .then(|| self.eval_res(&out[self.len - 1]))
            .flatten()
    }

    fn valid(&self, rolled: &[CarState], check_flip_dir: bool) -> bool {
        let end = &rolled[self.len - 1];
        let dir = || flip_dir_ok(end, self.lc.target);
        match self.mode {
            LmMode::Air {
                val: AirValid::Flip(w),
                ..
            } => free_air_all(rolled) && jump_flags(end) == w && (!check_flip_dir || dir()),
            LmMode::Air {
                val: AirValid::FreeAir(f),
                ..
            } => car_ends(end) == f && dir() && free_air_all(rolled),
            LmMode::Air {
                val:
                    AirValid::Mixed {
                        flags,
                        start_gnd,
                        max_l,
                        max_t,
                    },
                ..
            } => {
                car_ends(end) == flags && dir() && {
                    let (l, t) = count_ground_transitions(start_gnd, rolled);
                    l <= max_l && t <= max_t
                }
            }
            LmMode::Ground { flags, .. } => car_ends(end) == flags && (!check_flip_dir || dir()),
        }
    }
}

/// Shared probe-pinned LM solver used by `refine_flip_air`, `refine_air_span_12d`, and
/// `refine_ground_analog` with strict `ProbeBackend` / `FdBase` isolation.
fn run_probe_lm<const N: usize>(
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    cfg: &LmCfg<'_, N>,
    cur_r: &mut [f32; 12],
    has_best: &mut bool,
) {
    let (len, dim, res_dim) = (cfg.len, cfg.dim, cfg.res_dim);
    let (diff_lo, diff_hi) = match cfg.mode {
        LmMode::Air { lo, hi, .. } => (lo, hi),
        LmMode::Ground { .. } => (0, len),
    };
    let seed = cfg.lc.start_seed;
    let loss_of = |u: &[f32; N], r: &[f32; 12]| -> f32 {
        let pri: f32 = if matches!(cfg.mode, LmMode::Air { .. }) {
            cfg.prior_w[0] * cfg.prior_w[0] * u[..dim].iter().map(|x| x * x).sum::<f32>()
        } else {
            (0..dim)
                .map(|j| cfg.prior_w[j] * cfg.prior_w[j] * u[j] * u[j])
                .sum()
        };
        res_sq(r, res_dim) + pri
    };
    let (mut u, mut jac, mut zero_mask) = ([0.0f32; N], [[0.0f32; 12]; N], [false; N]);
    let (mut cur_loss, mut lambda, mut jac_valid, mut jac_is_broyden) =
        (loss_of(&u, cur_r), 1.0f32, false, false);
    cfg.build_tape(&bufs.seed_tape, &u, &mut bufs.cur_tape);
    let (mut accepted_steps, mut trials, mut broyden_refreshes) = (0usize, 0usize, 0usize);

    while trials < cfg.budget.1 && accepted_steps < cfg.budget.0 && res_sq(cur_r, res_dim) >= 0.005
    {
        trials += 1;
        if !jac_valid {
            let mut fd_base = FdBase::Uninit;
            (jac, zero_mask) = ([[0.0; 12]; N], [true; N]);
            for j in 0..dim {
                let scale = match cfg.mode {
                    LmMode::Air { cancel, .. } if j % 3 == 0 && cancel != 0.0 => cancel,
                    _ => 1.0,
                };
                let fd = scale * LM_FD_STEP;
                let step = [fd, -fd].into_iter().find(|&dir| {
                    let mut up = u;
                    up[j] += dir;
                    cfg.build_tape(&bufs.seed_tape, &up, &mut bufs.probe_tape);
                    controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, diff_lo, diff_hi)
                });
                let Some(step) = step.filter(|_| {
                    !probe_has_zero_physics_effect(
                        &seed.car,
                        &bufs.cur_rolled,
                        &bufs.cur_tape,
                        &bufs.probe_tape,
                        diff_lo,
                        diff_hi,
                    )
                }) else {
                    continue;
                };
                if matches!(fd_base, FdBase::Uninit) {
                    let (rec, saved) = match cfg.mode {
                        LmMode::Air { lo, mid, .. } => {
                            (lo > 0 || dim == 6, 3 * lo + usize::from(dim == 6) * 3 * mid)
                        }
                        _ => (false, 0),
                    };
                    let b = scratch
                        .roll_tape_core::<true>(
                            seed,
                            &bufs.cur_tape,
                            (len, false, rec, false),
                            None,
                            &mut bufs.rolled_buf,
                        )
                        .expect("unpinned roll");
                    fd_base = if cfg.valid(&bufs.rolled_buf, false)
                        && let Some(rb) = cfg.eval_res(&bufs.rolled_buf[len - 1])
                    {
                        FdBase::Probe(b, rb)
                    } else {
                        if saved > len && !scratch.has_prefix::<false>(&seed, &bufs.cur_tape) {
                            scratch.roll_prefix::<false>(
                                seed,
                                &bufs.cur_tape,
                                &mut bufs.rolled_buf,
                            );
                        }
                        FdBase::Exact
                    };
                }
                let base_r = if let FdBase::Probe(bk, rb) = fd_base
                    && scratch
                        .roll_tape_core::<true>(
                            seed,
                            &bufs.probe_tape,
                            (len, false, false, false),
                            Some(bk),
                            &mut bufs.rolled_buf,
                        )
                        .is_some()
                {
                    rb
                } else {
                    scratch.roll_pin::<false>(seed, &bufs.probe_tape, &mut bufs.rolled_buf);
                    *cur_r
                };
                if cfg.valid(&bufs.rolled_buf, false)
                    && let Some(rp) = cfg.eval_res(&bufs.rolled_buf[len - 1])
                {
                    for i in 0..res_dim {
                        jac[j][i] = (rp[i] - base_r[i]) / step;
                        zero_mask[j] &= jac[j][i] == 0.0;
                    }
                    if zero_mask[j] {
                        jac[j] = [0.0; 12];
                    }
                }
            }
            (jac_valid, jac_is_broyden) = (true, false);
        }
        let delta = solve_lm_step(&jac, cur_r, &u, &cfg.prior_w, lambda, res_dim, dim);
        let mut accepted = false;
        if let Some(delta) = delta {
            let ground = matches!(cfg.mode, LmMode::Ground { .. });
            let mut u_new = u;
            for j in 0..dim {
                let b = if ground && j == 4 { 1.0 } else { 2.0 };
                u_new[j] = (u[j] + delta[j]).clamp(-b, b);
            }
            cfg.build_tape(&bufs.seed_tape, &u_new, &mut bufs.probe_tape);
            if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, diff_lo, diff_hi)
                && let Some(r_new) = cfg.eval_exact(scratch, &bufs.probe_tape, &mut bufs.rolled_buf)
            {
                let new_loss = loss_of(&u_new, &r_new);
                if new_loss.is_finite() && new_loss < cur_loss {
                    let (prev_loss, actual_red, u_old, r_old) =
                        (cur_loss, cur_loss - new_loss, u, *cur_r);
                    (u, *cur_r, cur_loss) = (u_new, r_new, new_loss);
                    std::mem::swap(&mut bufs.cur_tape, &mut bufs.probe_tape);
                    bufs.commit(true);
                    (*has_best, accepted_steps, lambda) =
                        (true, accepted_steps + 1, (lambda * 0.5).max(1e-3));
                    if res_sq(&r_new, res_dim) < 0.005
                        || (actual_red < 0.001 && lambda <= 4.0)
                        || (actual_red < prev_loss * 1e-2 && actual_red < 0.005)
                    {
                        break;
                    }
                    let s =
                        std::array::from_fn(|j| if j < dim { u_new[j] - u_old[j] } else { 0.0 });
                    let pred = lm_predicted_reduction(
                        &jac,
                        res_dim,
                        dim,
                        &u_old,
                        &u_new,
                        &r_old,
                        &cfg.prior_w,
                    );
                    let updated = (pred.is_finite() && pred > 1e-9 && actual_red > 0.15 * pred)
                        .then(|| {
                            let (st, ot, nt) = (&bufs.seed_tape, &bufs.probe_tape, &bufs.cur_tape);
                            match cfg.mode {
                                LmMode::Air {
                                    lo,
                                    mid,
                                    hi,
                                    skip_jump,
                                    ..
                                } => air_broyden_step_mask(
                                    st,
                                    ot,
                                    nt,
                                    &u_old,
                                    &u_new,
                                    &zero_mask,
                                    dim,
                                    (lo, mid, hi),
                                    skip_jump,
                                ),
                                LmMode::Ground { .. } => ground_broyden_step_mask(
                                    st, ot, nt, &u_old, &u_new, &zero_mask, dim,
                                ),
                            }
                        })
                        .flatten()
                        .is_some_and(|m| {
                            broyden_rank1_update(&mut jac, dim, &s, &r_old, &r_new, &m)
                        });
                    (jac_valid, jac_is_broyden, accepted) = (updated, updated, true);
                }
            }
        }
        if !accepted {
            if jac_is_broyden {
                invalidate_broyden(
                    &mut jac_valid,
                    &mut jac_is_broyden,
                    &mut broyden_refreshes,
                    &mut trials,
                );
            } else if delta.is_none() || {
                lambda *= 4.0;
                lambda > 1e3
            } {
                break;
            }
        }
    }
}

fn refine_flip_air(
    lc: &ChangeLmCtx<'_>,
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    pose: (Mat3A, Vec3A),
    freeze_prefix: usize,
    cancel_rel_y: f32,
) -> bool {
    let total = lc.base_tape.len();
    let Some(span) = total
        .checked_sub(freeze_prefix)
        .filter(|&s| total > 0 && lc.cur_rolled.len() >= total && s >= 2)
    else {
        return false;
    };
    let (plain_end, has_boost) = (
        &lc.cur_rolled[total - 1],
        lc.base_tape.iter().any(|c| c.boost),
    );
    let dim = if span >= 6 || (has_boost && span >= 4) {
        6
    } else {
        3
    };
    let res_dim = if has_boost { 12 } else { 6 };
    let cancel = if cancel_rel_y.abs() > 0.01 {
        cancel_rel_y.signum()
    } else {
        0.0
    };
    let cfg = LmCfg::new(
        lc,
        Some(pose),
        (dim, res_dim),
        (5, 9),
        [0.25; 6],
        LmMode::Air {
            lo: freeze_prefix,
            mid: freeze_prefix + span / 2,
            hi: total,
            cancel,
            skip_jump: false,
            val: AirValid::Flip(car_jumps(lc.target)),
        },
    );
    let Some(mut cur_r) = cfg.eval_res(plain_end) else {
        return false;
    };
    let mut cur_res_sq = res_sq(&cur_r, res_dim);
    bufs.seed(lc.base_tape, lc.cur_rolled);
    let mut has_best = false;
    if cancel != 0.0 {
        for mag in [0.5_f32, 1.0_f32] {
            set_slice(&mut bufs.probe_tape, lc.base_tape);
            bufs.probe_tape[freeze_prefix..]
                .iter_mut()
                .for_each(|c| c.pitch = cancel * mag);
            if controls_differ_quantized(&bufs.probe_tape, lc.base_tape, freeze_prefix, total)
                && let Some(rp) = cfg.eval_exact(scratch, &bufs.probe_tape, &mut bufs.rolled_buf)
            {
                let sq = res_sq(&rp, res_dim);
                if sq.is_finite() && sq < cur_res_sq - 1.0 {
                    (cur_res_sq, cur_r, has_best) = (sq, rp, true);
                    bufs.accept_seed(true);
                }
            }
        }
    }
    run_probe_lm(scratch, bufs, &cfg, &mut cur_r, &mut has_best);
    if !has_best {
        return false;
    }
    let err = |s: &CarState| {
        let r = rot_error_rad(s.phys.rot_mat, pose.0);
        let w = (clamped_omega(s.phys.ang_vel) - pose.1).length();
        let ang = r / 0.008_726_646 + w / 0.05;
        (
            r,
            w,
            error(s, lc.target),
            change_error(s, lc.target, false),
            ang,
        )
    };
    let (p_rot, _, p_lin, p_full, p_ang) = err(plain_end);
    let (n_rot, n_w, n_lin, n_full, n_ang) = err(&bufs.best_rolled[total - 1]);
    let imp = n_ang < p_ang - 1.0 || (has_boost && n_full.is_finite() && n_full < p_full - 0.15);
    n_rot.is_finite()
        && n_w.is_finite()
        && n_lin.is_finite()
        && imp
        && n_rot <= p_rot + 0.005
        && n_lin <= p_lin + if has_boost { 0.10 } else { 0.25 }
}

fn finish_change_lm<const N: usize>(
    lc: &ChangeLmCtx<'_>,
    s: &mut Scratch,
    b: &mut LmBufs,
    cfg: &LmCfg<'_, N>,
    mut r: [f32; 12],
    mut has_best: bool,
    thresh: (f32, f32),
) -> bool {
    run_probe_lm(s, b, cfg, &mut r, &mut has_best);
    if !has_best {
        return false;
    }
    let (cur_end, new_end) = (&lc.cur_rolled[cfg.len - 1], &b.best_rolled[cfg.len - 1]);
    let nc = change_error(new_end, lc.target, lc.check_boost);
    let (ol, nl) = (error(cur_end, lc.target), error(new_end, lc.target));
    let or = rot_error_rad(cur_end.phys.rot_mat, cfg.target_rot);
    let nr = rot_error_rad(new_end.phys.rot_mat, cfg.target_rot);
    nc.is_finite()
        && nl.is_finite()
        && nr.is_finite()
        && nc < lc.cur_cost - thresh.0
        && nl <= ol + 0.15
        && nr <= or + thresh.1
}

fn refine_air_span_12d(
    lc: &ChangeLmCtx<'_>,
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    lo: usize,
    hi: usize,
    stay_air: bool,
    two_seg_min: usize,
) -> bool {
    let len = lc.base_tape.len();
    let cur_end = lc.cur_rolled.get(len.wrapping_sub(1));
    let pose_cost = cur_end.map_or(f32::INFINITY, |e| change_error(e, lc.target, false));
    if lc.cur_cost < 0.20
        || len == 0
        || lc.cur_rolled.len() < len
        || hi <= lo
        || hi > len
        || hi - lo < 2
        || !pose_cost.is_finite()
        || pose_cost < 0.20
    {
        return false;
    }
    let (span, cur_end) = (hi - lo, cur_end.unwrap());
    let budget = if pose_cost >= 1.20 {
        (6, 10)
    } else if pose_cost >= 0.50 {
        (5, 8)
    } else {
        (4, 6)
    };
    let val = if stay_air {
        AirValid::FreeAir(lc.flags)
    } else {
        let start_gnd = lc.start.internals.is_on_ground;
        let (max_l, max_t) = count_ground_transitions(start_gnd, lc.cur_rolled);
        AirValid::Mixed {
            flags: lc.flags,
            start_gnd,
            max_l,
            max_t,
        }
    };
    let mode = LmMode::Air {
        lo,
        mid: lo + span / 2,
        hi,
        cancel: 0.0,
        skip_jump: true,
        val,
    };
    let cfg = LmCfg::new(
        lc,
        None,
        (if span >= two_seg_min { 6 } else { 3 }, 12),
        budget,
        [0.4; 6],
        mode,
    );
    let Some(r) = cfg.eval_res(cur_end) else {
        return false;
    };
    bufs.seed(lc.base_tape, lc.cur_rolled);
    finish_change_lm(
        lc,
        scratch,
        bufs,
        &cfg,
        r,
        false,
        (0.06, if stay_air { 0.005 } else { 0.01 }),
    )
}

fn braking_cliff_seed(
    lc: &ChangeLmCtx<'_>,
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    cfg: &LmCfg<'_, 5>,
    pose_cost: f32,
    r: &mut [f32; 12],
) -> bool {
    let len = lc.base_tape.len();
    let cur_end = &lc.cur_rolled[len - 1];
    if pose_cost < 0.40 || lc.base_tape.iter().all(|c| c.boost) {
        return false;
    }
    let v_fwd = Vec3A::from(lc.start.body.velocity).dot(rot_mat(lc.start).x_axis);
    let dv_fwd =
        (Vec3A::from(lc.target.body.velocity) - cur_end.phys.vel).dot(cur_end.phys.rot_mat.x_axis);
    let thr = |s: f32| lc.base_tape.iter().any(|c| c.throttle * s > 0.0);
    let alt_val = if dv_fwd < -50.0 && (v_fwd > 120.0 || (v_fwd < -120.0 && thr(1.0))) {
        -1.0_f32
    } else if dv_fwd > 50.0 && (v_fwd < -120.0 || (v_fwd > 120.0 && thr(-1.0))) {
        1.0_f32
    } else {
        return false;
    };
    if len >= 2 && !scratch.has_prefix::<true>(&lc.start_seed, lc.base_tape) {
        scratch.roll_prefix::<true>(lc.start_seed, lc.base_tape, &mut bufs.rolled_buf);
    }
    let mut base_thr = [0u8; LONGEST];
    lc.base_tape
        .iter()
        .enumerate()
        .for_each(|(k, c)| base_thr[k] = quantize_axis_byte(c.throttle));
    bufs.seen_cliff.clear();
    bufs.seen_cliff.push(base_thr);
    let (mut cand_thr, mut sc, mut spc, mut has_best) =
        ([0u8; LONGEST], lc.cur_cost, pose_cost, false);
    let min_c = (lc.cur_cost - 0.25).min(lc.cur_cost * 0.80);
    let beat = |c: f32, prev: f32, sl: f32, eps: f32| {
        c.is_finite() && c < min_c + sl && c < prev + sl - eps
    };
    let mut eval_s = |b: &mut LmBufs, split: usize, vp: Option<f32>, vs: Option<f32>, rec: bool| {
        set_slice(&mut b.cand_buf, lc.base_tape);
        let (qp, qs) = (vp.map(quantize_axis_byte), vs.map(quantize_axis_byte));
        for (k, c) in b.cand_buf.iter_mut().enumerate() {
            if let Some(v) = if k < split { vp } else { vs } {
                c.throttle = v;
            }
            cand_thr[k] = if k < split { qp } else { qs }.unwrap_or(base_thr[k]);
        }
        if spc < 0.12 || b.seen_cliff.iter().any(|s| s[..len] == cand_thr[..len]) {
            return None;
        }
        b.seen_cliff.push(cand_thr);
        scratch.roll_tape_core::<true>(
            lc.start_seed,
            &b.cand_buf,
            (len, lc.ball_limit.is_some(), rec, false),
            None,
            &mut b.rolled_buf,
        );
        if ball_over(scratch, lc.ball_limit, &lc.frames[lc.a + len], 0.25) {
            return None;
        }
        let cp = change_error(&b.rolled_buf[len - 1], lc.target, lc.check_boost);
        if !beat(cp, sc, 0.12, 0.0) {
            return cp.is_finite().then_some(cp);
        }
        let rc = cfg.eval_exact(scratch, &b.cand_buf, &mut b.rolled_buf)?;
        let end = &b.rolled_buf[len - 1];
        let c = change_error(end, lc.target, lc.check_boost);
        if beat(c, sc, 0.0, 1e-4) {
            (sc, spc, *r, has_best) = (c, change_error(end, lc.target, false), rc, true);
            b.accept_seed(false);
        }
        c.is_finite().then_some(c)
    };
    let mut run_split =
        |en: bool, whole: Option<bool>, vp: Option<f32>, vs: Option<f32>, bufs: &mut LmBufs| {
            if let Some(rec) = whole {
                let _ = eval_s(bufs, len, vp, None, rec);
            }
            if !en || len < 2 {
                return;
            }
            let (mut best, step) = ((0usize, f32::INFINITY), if len <= 8 { 1 } else { 2 });
            let tail = (len > 8 && len % 2 == 1).then_some(len - 1);
            for split in (1..len).step_by(step).chain(tail) {
                if let Some(c) = eval_s(bufs, split, vp, vs, false)
                    && len > 8
                    && c < best.1
                {
                    best = (split, c);
                }
            }
            if best.1.is_finite() {
                for s in [best.0.saturating_sub(1), best.0 + 1] {
                    if s >= 1 && s < len && s != best.0 {
                        let _ = eval_s(bufs, s, vp, vs, false);
                    }
                }
            }
        };
    let has_nz = lc.base_tape.iter().any(|c| c.throttle.abs() > 0.05);
    let has_opp = lc.base_tape.iter().any(|c| c.throttle * alt_val < -0.05);
    run_split(true, None, None, Some(alt_val), bufs);
    run_split(has_nz, None, None, Some(0.0), bufs);
    for (val, rec, c1, s2, c2) in [
        (alt_val, len >= 2, true, Some(0.0), has_opp),
        (
            0.0_f32,
            len >= 2 && (has_nz || has_opp),
            has_nz,
            Some(alt_val),
            has_opp,
        ),
    ] {
        run_split(c1, Some(rec), Some(val), None, bufs);
        run_split(c2, None, Some(val), s2, bufs);
    }
    has_best
}

fn refine_ground_analog(lc: &ChangeLmCtx<'_>, scratch: &mut Scratch, bufs: &mut LmBufs) -> bool {
    let len = lc.base_tape.len();
    if lc.cur_cost < 0.16 || len == 0 || lc.cur_rolled.len() < len {
        return false;
    }
    let pose_cost = change_error(&lc.cur_rolled[len - 1], lc.target, false);
    if !pose_cost.is_finite() || pose_cost < 0.16 {
        return false;
    }
    let budget = if pose_cost >= 1.00 {
        (6, 11)
    } else if pose_cost >= 0.35 {
        (5, 9)
    } else {
        (4, 7)
    };
    let dim = if len >= 8 {
        5
    } else if len >= 4 {
        4
    } else {
        2
    };
    let cfg = LmCfg::new(
        lc,
        None,
        (dim, 12),
        budget,
        [0.40, 0.40, 0.45, 0.45, 0.65],
        LmMode::Ground {
            flags: lc.flags,
            inv_len: 1.0 / len as f32,
        },
    );
    let Some(mut r) = cfg.eval_res(&lc.cur_rolled[len - 1]) else {
        return false;
    };
    bufs.seed(lc.base_tape, lc.cur_rolled);
    let has_best = braking_cliff_seed(lc, scratch, bufs, &cfg, pose_cost, &mut r);
    finish_change_lm(lc, scratch, bufs, &cfg, r, has_best, (0.05, 0.01))
}

#[allow(clippy::too_many_arguments)]
fn rigid_interval_ok(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    from: usize,
    to: usize,
    start: &Car,
    target: &Car,
) -> bool {
    if min_ball_dist(frames, p, from, to) < BALL_GUARD_DIST
        || min_car_dist(frames, p, a.min(from), b.max(to)) < 300.0
        || !no_boost_pickup(frames, p, a.min(from), b.max(to))
    {
        return false;
    }
    let (Some(af), Some(at)) = (car_at(frames, from, p), car_at(frames, to, p)) else {
        return false;
    };
    let jc = |r: usize| car_at(frames, r, p).is_some_and(|c| c.controls.jump);
    if car_jumps(af) != car_jumps(start)
        || car_jumps(at) != car_jumps(target)
        || a.checked_sub(1).is_some_and(jc) != from.checked_sub(1).is_some_and(jc)
        || jc(b - 1) != jc(to - 1)
    {
        return false;
    }
    let same_b = (0..b - a).all(|k| {
        car_at(frames, a + k, p)
            .zip(car_at(frames, from + k, p))
            .is_some_and(|(x, y)| x.controls.boost == y.controls.boost)
    });
    same_b
        || (af.internals.is_boosting == start.internals.is_boosting
            && at.internals.is_boosting == target.internals.is_boosting
            && (af.boost - start.boost).abs() < 0.05
            && (at.boost - target.boost).abs() < 0.05)
}

fn try_air_interval(
    frames: &mut [Frame],
    p: usize,
    ws: &mut Workspace,
    a: usize,
    b: usize,
    plain_buf: &mut Vec<CarState>,
) -> bool {
    if !alone(frames, p, a, b, CHANGES) {
        return false;
    }
    let (Some(&start), Some(&target)) = (car_at(frames, a, p), car_at(frames, b, p)) else {
        return true;
    };
    let (si, ti) = (&start.internals, &target.internals);
    let both_j = si.has_jumped && ti.has_jumped && !si.has_flipped && !si.has_double_jumped;
    let is_air_dodge = both_j && ti.has_flipped && !ti.has_double_jumped;
    let is_air_djump = both_j && ti.has_double_jumped && !ti.has_flipped;
    if si.is_on_ground
        || ti.is_on_ground
        || start.body.position[2] <= 30.0
        || target.body.position[2] <= 30.0
        || si.wheels_with_contact.iter().any(|w| *w)
        || ti.wheels_with_contact.iter().any(|w| *w)
        || (car_jumps(&start) != car_jumps(&target) && !is_air_dodge && !is_air_djump)
        || (a + 1..b).any(|r| car_at(frames, r, p).is_none_or(|c| c.internals.is_on_ground))
    {
        return false;
    }
    let any_flip = is_air_dodge
        || si.is_flipping
        || ti.is_flipping
        || (a + 1..b).any(|r| car_at(frames, r, p).is_some_and(|c| c.internals.is_flipping));
    let (rot_a, omega_a) = (rot_mat(&start), Vec3A::from(start.body.angular_velocity));
    let (rot_b, omega_b) = (rot_mat(&target), Vec3A::from(target.body.angular_velocity));
    let lock = if !any_flip && !is_air_djump {
        let lk = air::state_pitch_lock_ticks(si.flip_time, si.is_flipping, si.has_flipped);
        let Some(segs) = (a..b)
            .map(|r| {
                let c = car_at(frames, r, p)?.controls;
                Some((
                    AirControls {
                        pitch: c.pitch,
                        yaw: c.yaw,
                        roll: c.roll,
                    },
                    1u32,
                ))
            })
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let (fly_rot, fly_w) = air::fly_locked(rot_a, omega_a, &segs, lk);
        if rot_error_rad(fly_rot, rot_b) < 0.08_f32.to_radians()
            && (fly_w - omega_b).length() < 0.015
        {
            return false;
        }
        lk
    } else {
        0
    };
    let mut tape = Vec::new();
    let Some(start_seed) = (if read_controls_into(frames, p, a, b, &mut tape) {
        Scratch::prepare_seed(frames, &start, a)
    } else {
        None
    }) else {
        return false;
    };
    let (total, need_ball) = (
        b - a,
        any_flip && min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST,
    );
    if any_flip {
        ws.scratches[p].roll_tape_prefix::<false>(start_seed, &tape, total, need_ball, plain_buf);
    } else {
        ws.scratches[p].roll_pin::<false>(start_seed, &tape, plain_buf);
    }
    let (last, plain_end) = (
        car_at(frames, b - 1, p).expect("alone"),
        plain_buf[total - 1],
    );
    if (plain_buf[total - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME
        || !free_air_all(plain_buf)
        || jump_flags(&plain_end) != car_jumps(&target)
        || (any_flip && !flip_dir_ok(&plain_end, &target))
        || (!any_flip && plain_buf.iter().any(|s| s.is_flipping))
    {
        return false;
    }
    let plain_rot = rot_error_rad(plain_end.phys.rot_mat, rot_b);
    if any_flip {
        let (freeze_prefix, cancel_rel_y) = if is_air_dodge {
            let Some(pk) = plain_buf.iter().position(|s| s.has_flipped) else {
                return false;
            };
            (pk + 1, plain_buf[pk].flip_rel_torque.y)
        } else {
            (0, si.flip_relative_torque[1])
        };
        let plain_omega = (clamped_omega(plain_end.phys.ang_vel) - omega_b).length();
        let any_boost = tape.iter().any(|c| c.boost);
        if total.saturating_sub(freeze_prefix) < 2
            || (plain_rot < 0.30_f32.to_radians()
                && plain_omega < 0.06
                && (!any_boost || error(&plain_end, &target) < 0.35))
        {
            return false;
        }
        let ball_limit =
            need_ball.then(|| ball_error(&ws.scratches[p].ball_state(), &frames[b]) + 1.0);
        let lc = ChangeLmCtx {
            frames,
            a,
            start: &start,
            start_seed,
            target: &target,
            base_tape: &tape,
            cur_rolled: plain_buf,
            flags: car_ends(&plain_end),
            check_boost: any_boost,
            cur_cost: 0.0,
            ball_limit,
        };
        let (s, bufs) = (&mut ws.scratches[p], &mut ws.bufs.lm_bufs);
        if !refine_flip_air(&lc, s, bufs, (rot_b, omega_b), freeze_prefix, cancel_rel_y) {
            return false;
        }
        write_controls(frames, p, a, &bufs.best_tape);
        write_rows(frames, p, a, b, &bufs.best_rolled, &target, true);
        return true;
    }
    let (rot_tol, omega_tol) = (3.0_f32.to_radians(), 0.5_f32);
    let ang_score = |r: f32, w: f32| r / 0.008_726_646 + w / 0.05;
    let (plain_omega, plain_lin) = (
        (plain_end.phys.ang_vel - omega_b).length(),
        error(&plain_end, &target),
    );
    let lin_slack = if tape.iter().any(|c| c.boost) {
        0.02
    } else {
        0.15
    };
    let djump_seed = is_air_djump
        .then(|| {
            plain_buf
                .iter()
                .position(|s| s.has_double_jumped)
                .map(|pk| (pk, plain_buf[pk].phys.rot_mat, plain_buf[pk].phys.ang_vel))
        })
        .flatten();
    let scratch = &mut ws.scratches[p];
    let mut try_bvp = |rot_s: Mat3A, omega_s: Vec3A, suffix: usize, parts: u32, lk: u32| {
        let su = (total - suffix) as u32;
        let constant = air::solve_span(rot_s, omega_s, omega_b, su, 1);
        let segs: Vec<u32> = (0..parts)
            .map(|i| su * (i + 1) / parts - su * i / parts)
            .collect();
        let (solved, rot_err, omega_err) = air::solve_bvp(
            rot_s,
            omega_s,
            rot_b,
            omega_b,
            &segs,
            &vec![constant; segs.len()],
            lk,
        );
        if !rot_err.is_finite()
            || !omega_err.is_finite()
            || rot_err > rot_tol
            || omega_err > omega_tol
            || solved
                .iter()
                .any(|c| !c.pitch.is_finite() || !c.yaw.is_finite() || !c.roll.is_finite())
        {
            return None;
        }
        let (mut tried, mut idx) = (tape.clone(), suffix);
        for (ctrl, &n) in solved.iter().zip(&segs) {
            let v = (
                ctrl.pitch.clamp(-1.0, 1.0),
                ctrl.yaw.clamp(-1.0, 1.0),
                ctrl.roll.clamp(-1.0, 1.0),
            );
            for slot in &mut tried[idx..idx + n as usize] {
                (slot.pitch, slot.yaw, slot.roll) = v;
            }
            idx += n as usize;
        }
        scratch.roll_pin::<false>(start_seed, &tried, plain_buf);
        if !free_air_all(plain_buf)
            || plain_buf.iter().any(|s| s.is_flipping)
            || jump_flags(&plain_buf[total - 1]) != car_jumps(&target)
        {
            return None;
        }
        let ne = &plain_buf[total - 1];
        let (nr, nw, nl) = (
            rot_error_rad(ne.phys.rot_mat, rot_b),
            (ne.phys.ang_vel - omega_b).length(),
            error(ne, &target),
        );
        let sc = ang_score(nr, nw);
        (nr.is_finite()
            && nw.is_finite()
            && nl.is_finite()
            && nr <= rot_tol
            && nw <= omega_tol
            && sc < ang_score(plain_rot, plain_omega) - 0.5
            && nl <= plain_lin + lin_slack)
            .then(|| (sc, nr, nw, tried, plain_buf.clone()))
    };
    let best = if is_air_djump {
        let Some((pk, r_d, w_d)) = djump_seed else {
            return false;
        };
        let span = total.saturating_sub(pk + 1);
        if span < 2 || (plain_rot < 0.15_f32.to_radians() && plain_omega < 0.03) {
            return false;
        }
        try_bvp(r_d, w_d, pk + 1, (span as u32).div_ceil(4).max(1), 0)
    } else {
        if plain_rot < 0.08_f32.to_radians() && plain_omega < 0.015 {
            return false;
        }
        let parts = (total as u32).div_ceil(4).max(1);
        let mut best = try_bvp(rot_a, omega_a, 0, parts, lock);
        if total >= 2
            && parts == 1
            && best
                .as_ref()
                .is_none_or(|b| b.1 > 0.25_f32.to_radians() || b.2 > 0.04)
            && let Some(cand) = try_bvp(rot_a, omega_a, 0, 2, lock)
            && best.as_ref().is_none_or(|b| cand.0 < b.0 - 0.2)
        {
            best = Some(cand);
        }
        best
    };
    let Some((_, _, _, tried, rolled)) = best else {
        return false;
    };
    write_controls(frames, p, a, &tried);
    write_rows(frames, p, a, b, &rolled, &target, true);
    true
}

/// Re-solves free-flight air controls (`air::solve_bvp`) or flipping air controls
/// (`refine_flip_air`) on airborne intervals of player `p`.
fn re_solve_air_player(
    frames: &mut [Frame],
    p: usize,
    ws: &mut Workspace,
    updates: &[usize],
    seen: Option<&Vec<u8>>,
    now: &[u8],
    force_all: bool,
) {
    let mut plain_buf = Vec::new();
    for pair in updates.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if !force_all
            && !changed(
                seen,
                now,
                a.saturating_sub(REACH as usize),
                b + REACH as usize,
            )
        {
            continue;
        }
        let ver = ws.max_ver_all(a, b);
        if ws.air_tried[p].get(&(a, b)) == Some(&ver) {
            continue;
        }
        if try_air_interval(frames, p, ws, a, b, &mut plain_buf) {
            ws.touch(p, a, b);
        } else {
            ws.air_tried[p].insert((a, b), ver);
        }
    }
}

#[derive(Clone, Copy)]
struct Near {
    ball: f32,
    car: f32,
    shortest: usize,
    margin: usize,
}

const UPDATES: Near = Near {
    ball: FAR_BALL,
    car: FAR_CAR,
    shortest: SHORTEST,
    margin: REACH as usize,
};
const PRESSES: Near = Near {
    ball: 0.0,
    car: FAR_CAR,
    shortest: 2,
    margin: 0,
};
const CHANGES: Near = Near {
    ball: FAR_BALL,
    car: FAR_CAR,
    shortest: 2,
    margin: 0,
};

fn update_rows_into(frames: &[Frame], p: usize, out: &mut Vec<usize>) {
    out.clear();
    out.extend(frames.iter().enumerate().filter_map(|(row, f)| {
        (f.updates.car_updated.get(p) == Some(&Some(true))
            && f.state.cars.get(p).and_then(Option::as_ref).is_some())
        .then_some(row)
    }));
}

#[cfg(test)]
fn update_rows(frames: &[Frame], p: usize) -> Vec<usize> {
    let mut out = Vec::new();
    update_rows_into(frames, p, &mut out);
    out
}

fn on_time(frames: &[Frame], p: usize, row: usize) -> bool {
    frames[row].updates.car_ticks_since_update.get(p) != Some(&Some(1))
}

pub(crate) type Seen = Vec<Vec<u8>>;

#[inline]
fn mark_row(frame: &Frame, p: usize) -> u8 {
    let controls = frame
        .state
        .cars
        .get(p)
        .and_then(Option::as_ref)
        .map(|c| c.controls);
    let driving = controls.map_or(0, |c| {
        let fold = |v: f32| (v * 127.0) as i32 as u32;
        fold(c.throttle)
            .wrapping_mul(31)
            .wrapping_add(fold(c.steer))
            .wrapping_mul(31)
            .wrapping_add(fold(c.pitch) ^ (fold(c.yaw) << 3) ^ (fold(c.roll) << 5))
            .wrapping_mul(31)
            .wrapping_add(u32::from(c.boost) | (u32::from(c.handbrake) << 1))
    });
    u8::from(controls.is_some_and(|c| c.jump))
        | (u8::from(frame.updates.car_updated.get(p) == Some(&Some(true))) << 1)
        | (((driving ^ (driving >> 6) ^ (driving >> 12)) as u8 & 0x3f) << 2)
}

fn marks_into(frames: &[Frame], p: usize, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(frames.len());
    out.extend(frames.iter().map(|f| mark_row(f, p)));
}

fn refresh_marks_from_ver(
    frames: &[Frame],
    p: usize,
    ws: &Workspace,
    gen_before: u32,
    buf: &mut Vec<u8>,
) {
    let cur_gen = ws.ver_gen;
    if cur_gen == gen_before {
        return;
    }
    let Some(rv) = ws
        .row_ver
        .get(p)
        .filter(|rv| rv.len() == frames.len() && buf.len() == frames.len())
    else {
        marks_into(frames, p, buf);
        return;
    };
    let (delta, start_gen) = (cur_gen.wrapping_sub(gen_before), gen_before.wrapping_add(1));
    for (row, (&v, slot)) in rv.iter().zip(buf.iter_mut()).enumerate() {
        if v.wrapping_sub(start_gen) < delta {
            *slot = mark_row(&frames[row], p);
        }
    }
}

fn changed(seen: Option<&Vec<u8>>, now: &[u8], lo: usize, hi: usize) -> bool {
    let hi = hi.min(now.len() - 1);
    seen.is_none_or(|seen| seen.len() != now.len() || seen[lo..=hi] != now[lo..=hi])
}

#[derive(Clone, Copy)]
struct SeedState {
    car: CarState,
    ball: BallState,
    sim_tick: u64,
    extra_hit_age: Option<u64>,
}

#[derive(Clone, Copy)]
struct DpEdgeEntry {
    reach: u8,
    fixed_n1: bool,
    max_to_end: usize,
    is_poor: bool,
    rigid_ok_ab: bool,
    ver: u32,
    computed_mask: u16,
    phys_min: f32,
    costs: [[f32; MOVES]; MOVES],
    rigid_costs: [[f32; MOVES]; MOVES],
}

type ChangesCache = HashMap<(usize, usize), (Option<usize>, u32)>;

#[derive(Default)]
struct RollBufs {
    states: Vec<CarState>,
    rolled: Vec<CarState>,
    tape: Vec<Controls>,
    tried: Vec<Controls>,
    best_tape: Vec<Controls>,
    best_states: Vec<CarState>,
}

#[derive(Default)]
struct WorkBufs {
    roll: RollBufs,
    marks_buf: Vec<u8>,
    marks_after_buf: Vec<u8>,
    updates_buf: Vec<usize>,
    updated_buf: Vec<usize>,
    plain_buf: Vec<CarState>,
    kept_buf: Vec<CarState>,
    plain_costs: Vec<Option<f32>>,
    plain_rigid_ok: Vec<bool>,
    free_buf: Vec<bool>,
    moves_buf: Vec<i64>,
    rigid_chain_buf: Vec<bool>,
    used_reach_buf: Vec<i64>,
    lm_bufs: LmBufs,
}

pub(crate) struct Workspace {
    scratches: Vec<Scratch>,
    row_ver: Vec<Vec<u32>>,
    ver_gen: u32,
    dp_edges: Vec<HashMap<(usize, usize), DpEdgeEntry>>,
    air_tried: Vec<HashMap<(usize, usize), u32>>,
    changes_tried: Vec<ChangesCache>,
    bufs: WorkBufs,
    #[cfg(test)]
    dp_rows_rolled: usize,
}

impl Workspace {
    pub(crate) fn new(hitboxes: &[Hitbox], n_frames: usize) -> Self {
        let n = hitboxes.len();
        Self {
            scratches: hitboxes.iter().map(|&h| Scratch::new(h)).collect(),
            row_ver: vec![vec![0u32; n_frames]; n],
            ver_gen: 0,
            dp_edges: vec![HashMap::new(); n],
            air_tried: vec![HashMap::new(); n],
            changes_tried: vec![HashMap::new(); n],
            bufs: WorkBufs::default(),
            #[cfg(test)]
            dp_rows_rolled: 0,
        }
    }

    pub(crate) fn ver_gen(&self) -> u32 {
        self.ver_gen
    }

    fn touch(&mut self, p: usize, lo: usize, hi: usize) {
        self.ver_gen = self.ver_gen.wrapping_add(1);
        let v = self.ver_gen;
        if let Some(rv) = self.row_ver.get_mut(p)
            && lo < rv.len()
        {
            let end = hi.min(rv.len() - 1);
            rv[lo..=end].fill(v);
        }
    }

    fn max_ver_all(&self, lo: usize, hi: usize) -> u32 {
        self.row_ver.iter().fold(0u32, |m, rv| {
            if lo < rv.len() {
                rv[lo..=hi.min(rv.len() - 1)]
                    .iter()
                    .fold(m, |m, &v| m.max(v))
            } else {
                m
            }
        })
    }
}

#[inline]
fn step_arena_car<const PROBE: bool>(
    arena: &mut Arena,
    controls: &Controls,
    dst_tick: u64,
    orig_hit: Option<u64>,
) -> CarState {
    arena.set_car_controls(0, restore::controls(controls));
    if PROBE {
        arena.step_tick_probe();
    } else {
        arena.step_tick();
    }
    let mut st = *arena.get_car_state(0);
    st.last_extra_hit_tick = restore::rebase_last_extra_hit(
        st.last_extra_hit_tick,
        arena.tick_count(),
        dst_tick,
        orig_hit,
    );
    st
}

fn park_sleeping_ball(arena: &mut Arena) {
    let mut b = BallState::default();
    b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
    arena.set_ball_state(b);
    arena.sleep_ball();
}

#[inline]
fn tape_action_flags(tape: &[Controls]) -> (bool, bool) {
    tape.iter()
        .fold((false, false), |(b, j), c| (b | c.boost, j | c.jump))
}

#[inline]
fn ball_cache_clear_at(ball_cache: &[BallState], car_pos: Vec3A, step: usize) -> bool {
    ball_cache.get(step).is_some_and(|ball| {
        ball.activation_state != ActivationState::WantsDeactivation
            && (car_pos - ball.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
    })
}

#[derive(Clone, Copy)]
struct BallGuard {
    clr: BallClearance,
    exact: bool,
    cache_steps: usize,
}

#[derive(Clone, Copy)]
struct FastStartEntry {
    sim_tick: u64,
    car: CarState,
    fast: Option<FastCar>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum PrefixKind {
    #[default]
    None,
    Air,
    Surface,
}

/// Per-mode (`probe: bool`) memo of fast-stepper states or deterministic bailout tick.
#[derive(Default)]
struct PrefixCache {
    valid: bool,
    probe: bool,
    sim_tick: u64,
    car: CarState,
    tape: Vec<Controls>,
    states: Vec<CarState>,
    kind: PrefixKind,
    air_snaps: Vec<FreeAirCar>,
    surface_snaps: Vec<FastCar>,
    air_bail_step: Option<usize>,
    fast_bail_step: Option<usize>,
}

impl PrefixCache {
    #[inline]
    fn match_prefix(&self, probe: bool, seed: &SeedState, tape: &[Controls]) -> Option<usize> {
        (self.valid
            && self.probe == probe
            && self.sim_tick == seed.sim_tick
            && car_state_bits_eq(&self.car, &seed.car))
        .then(|| first_diff_controls(&self.tape, tape))
    }

    fn store(
        &mut self,
        probe: bool,
        seed: &SeedState,
        tape: &[Controls],
        states: &[CarState],
        kind: PrefixKind,
        bails: (Option<usize>, Option<usize>),
    ) {
        (self.valid, self.probe, self.sim_tick, self.car) = (true, probe, seed.sim_tick, seed.car);
        (self.kind, self.air_bail_step, self.fast_bail_step) = (kind, bails.0, bails.1);
        set_slice(&mut self.tape, tape);
        set_slice(&mut self.states, states);
    }
}

struct BulletBaseSnap {
    valid: bool,
    sim_tick: u64,
    extra_hit_age: Option<u64>,
    car: CarState,
    ball_key: Option<BallCacheKey>,
    use_sleep: bool,
    snap: ArenaSnapshot,
}

#[derive(Clone, Copy)]
struct FastCont {
    car: FastCar,
    seed: SeedState,
    total_steps: usize,
    guard: BallGuard,
    need_ball: bool,
    step_idx: usize,
    probe: bool,
}

const DUMMY_BALL_ARENA_CAR_POS: Vec3A = Vec3A::new(0.0, 20_000.0, 1000.0);

/// Builds `Scratch::ball_arena` with 1 permanently demoed dummy car (`demo_respawn_timer =
/// f32::MAX` + `refresh_car_contacts(0)`) so `ball_only == false` matches 1-car arenas bit-exact.
fn make_ball_cache_arena(hitbox_config: CarBodyConfig) -> Arena {
    let mut arena = Arena::new_with_config(make_scratch_arena_config());
    arena.add_car(Team::Blue, hitbox_config);
    let mut dummy = CarState::DEFAULT;
    (dummy.phys.pos, dummy.phys.vel, dummy.phys.ang_vel) =
        (DUMMY_BALL_ARENA_CAR_POS, Vec3A::ZERO, Vec3A::ZERO);
    (dummy.is_demoed, dummy.demo_respawn_timer) = (true, f32::MAX);
    arena.seed_car_state(0, dummy);
    arena.refresh_car_contacts(0);
    arena.clear_persistent_manifolds();
    arena
}

struct Scratch {
    arena: Arena,
    ball_arena: Option<Arena>,
    ball_cache_key: Option<BallCacheKey>,
    ball_cache: Vec<BallState>,
    cached_ball_end: Option<BallState>,
    hitbox_config: CarBodyConfig,
    fast_plane_cfg: FastPlaneConfig,
    mesh_world: Option<&'static SoccarStaticWorld>,
    ball_parked: bool,
    fast_car: Option<FreeAirCar>,
    fast_car_probe: bool,
    fast_cont: Option<FastCont>,
    fast_prefix: Vec<Controls>,
    fast_start_cache: [Option<FastStartEntry>; 2],
    prefix: PrefixCache,
    probe_prefix: PrefixCache,
    bullet_base_snap: BulletBaseSnap,
    arena_probe: bool,
    last_sim_tick: u64,
    last_orig_hit: Option<u64>,
    seed_tape_tmp: Vec<Controls>,
}

impl Scratch {
    fn new(hitbox: Hitbox) -> Self {
        let hitbox_config = hitbox.config();
        let mut arena = Arena::new_with_config(make_scratch_arena_config());
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        arena.add_car(Team::Blue, hitbox_config);
        let mesh_world = (arena.game_mode() == GameMode::Soccar)
            .then(soccar_static_world)
            .flatten();
        Self {
            arena,
            ball_arena: None,
            ball_cache_key: None,
            ball_cache: Vec::new(),
            cached_ball_end: None,
            hitbox_config,
            fast_plane_cfg: FastPlaneConfig::for_config(hitbox_config),
            mesh_world,
            ball_parked: false,
            fast_car: None,
            fast_car_probe: false,
            fast_cont: None,
            fast_prefix: Vec::new(),
            fast_start_cache: [None; 2],
            prefix: PrefixCache::default(),
            probe_prefix: PrefixCache {
                probe: true,
                ..Default::default()
            },
            bullet_base_snap: BulletBaseSnap {
                valid: false,
                sim_tick: 0,
                extra_hit_age: None,
                car: CarState::DEFAULT,
                ball_key: None,
                use_sleep: false,
                snap: ArenaSnapshot::new(),
            },
            arena_probe: false,
            last_sim_tick: 0,
            last_orig_hit: None,
            seed_tape_tmp: Vec::new(),
        }
    }

    #[inline]
    fn clear_fast(&mut self) {
        (self.fast_car, self.fast_cont, self.cached_ball_end) = (None, None, None);
    }

    #[inline]
    fn fast_start(&mut self, seed: &SeedState) -> Option<FastCar> {
        for i in 0..2 {
            if let Some(e) = self.fast_start_cache[i]
                && e.sim_tick == seed.sim_tick
                && car_state_bits_eq(&e.car, &seed.car)
            {
                if i == 1 {
                    self.fast_start_cache.swap(0, 1);
                }
                return e.fast;
            }
        }
        let fast = FastCar::init(&seed.car, &self.fast_plane_cfg, true, self.mesh_world);
        self.fast_start_cache = [
            Some(FastStartEntry {
                sim_tick: seed.sim_tick,
                car: seed.car,
                fast,
            }),
            self.fast_start_cache[0],
        ];
        fast
    }

    #[inline]
    fn prefix_ref<const PROBE: bool>(&self) -> &PrefixCache {
        if PROBE {
            &self.probe_prefix
        } else {
            &self.prefix
        }
    }

    #[inline]
    fn prefix_mut<const PROBE: bool>(&mut self) -> &mut PrefixCache {
        if PROBE {
            &mut self.probe_prefix
        } else {
            &mut self.prefix
        }
    }

    #[inline]
    fn has_prefix<const PROBE: bool>(&self, seed: &SeedState, tape: &[Controls]) -> bool {
        let p = self.prefix_ref::<PROBE>();
        p.kind != PrefixKind::None
            && p.tape.len() >= tape.len()
            && p.match_prefix(PROBE, seed, tape) == Some(tape.len())
    }

    #[inline]
    fn prefix_ball_ok(&mut self, s: &SeedState, g: &mut BallGuard, out: &[CarState]) -> bool {
        (matches!(g.clr, BallClearance::Clear) && !g.exact)
            || (0..out.len())
                .all(|i| self.check_ball_clear(s, g, &out[..i], out[i].phys.pos, i + 1))
    }

    fn ensure_ball_cache(&mut self, ball: BallState, steps: usize) {
        let (key, needed, cfg) = (
            BallCacheKey::from_ball(&ball),
            steps + 1,
            self.hitbox_config,
        );
        let hit = self.ball_cache_key == Some(key);
        if hit && self.ball_cache.len() >= needed {
            return;
        }
        let mut fresh = false;
        let arena = self.ball_arena.get_or_insert_with(|| {
            fresh = true;
            make_ball_cache_arena(cfg)
        });
        self.ball_cache
            .reserve(needed.saturating_sub(if hit { self.ball_cache.len() } else { 0 }));
        if !hit {
            self.ball_cache_key = None;
            if !fresh {
                arena.set_ball_state(BallState::DEFAULT);
                arena.refresh_car_contacts(0);
            }
            arena.clear_persistent_manifolds();
            arena.set_ball_state(ball);
            self.ball_cache.clear();
            self.ball_cache.push(*arena.get_ball_state());
        }
        while self.ball_cache.len() < needed {
            arena.step_tick();
            self.ball_cache.push(*arena.get_ball_state());
        }
        self.ball_cache_key = Some(key);
    }

    #[inline]
    fn try_enable_exact_ball(&mut self, ball: &BallState, pos: Vec3A, steps: usize) -> bool {
        let dist_sq = (pos - ball.phys.pos).length_squared();
        if !ball_state_is_finite(ball)
            || !dist_sq.is_finite()
            || ball.activation_state == ActivationState::WantsDeactivation
            || dist_sq <= EXACT_BALL_CLEAR_R_SQ
        {
            return false;
        }
        self.ensure_ball_cache(*ball, steps);
        ball_cache_clear_at(&self.ball_cache, pos, 0)
    }

    fn init_ball_guard(
        &mut self,
        seed: &SeedState,
        cache_steps: usize,
        need_ball: bool,
        can_bj: (bool, bool),
        may_use_mesh: bool,
    ) -> Option<BallGuard> {
        let ((can_b, can_j), pos) = (can_bj, seed.car.phys.pos);
        if need_ball {
            return self
                .try_enable_exact_ball(&seed.ball, pos, cache_steps)
                .then_some(BallGuard {
                    clr: BallClearance::Unknown,
                    exact: true,
                    cache_steps,
                });
        }
        let mut clr = BallClearance::new(&seed.car, &seed.ball, cache_steps, can_b, can_j);
        if matches!(clr, BallClearance::Clear)
            && may_use_mesh
            && ball_can_touch_any_surface(&seed.car, &seed.ball, cache_steps, can_b, can_j)
        {
            clr = BallClearance::Expanding {
                bp: seed.ball.phys.pos,
                spd: seed.ball.phys.vel.length().min(6000.0),
            };
        }
        if matches!(clr, BallClearance::Clear) {
            return Some(BallGuard {
                clr,
                exact: false,
                cache_steps,
            });
        }
        let warm = self.ball_cache.len() > cache_steps
            && self.ball_cache_key == Some(BallCacheKey::from_ball(&seed.ball));
        let exact = if warm {
            ball_cache_clear_at(&self.ball_cache, pos, 0)
        } else if clr.is_clear_at(pos, 0) {
            return Some(BallGuard {
                clr,
                exact: false,
                cache_steps,
            });
        } else {
            self.try_enable_exact_ball(&seed.ball, pos, cache_steps)
        };
        exact.then_some(BallGuard {
            clr,
            exact: true,
            cache_steps,
        })
    }

    #[inline]
    fn check_ball_clear(
        &mut self,
        seed: &SeedState,
        guard: &mut BallGuard,
        prev: &[CarState],
        car_pos: Vec3A,
        step: usize,
    ) -> bool {
        if guard.exact {
            return ball_cache_clear_at(&self.ball_cache, car_pos, step);
        }
        if guard.clr.is_clear_at(car_pos, step) {
            return true;
        }
        if !self.try_enable_exact_ball(&seed.ball, seed.car.phys.pos, guard.cache_steps)
            || prev.len() != step.saturating_sub(1)
        {
            return false;
        }
        let ok = prev
            .iter()
            .enumerate()
            .all(|(i, s)| ball_cache_clear_at(&self.ball_cache, s.phys.pos, i + 1))
            && ball_cache_clear_at(&self.ball_cache, car_pos, step);
        guard.exact |= ok;
        ok
    }

    fn prepare_seed(frames: &[Frame], start: &Car, from: usize) -> Option<SeedState> {
        let fr = frames.get(from)?;
        let car = restore::car_state(start).ok()?;
        let extra_hit_age = car
            .last_extra_hit_tick
            .and_then(|t| fr.sim_tick.checked_sub(t));
        let mut ball = BallState::default();
        ball.phys = restore::phys(&fr.state.ball.body);
        Some(SeedState {
            car,
            ball,
            sim_tick: fr.sim_tick,
            extra_hit_age,
        })
    }

    fn seed_for_roll(
        &mut self,
        seed: SeedState,
        total_steps: usize,
        need_ball: bool,
        can_bj: (bool, bool),
        save_snap: bool,
    ) -> &mut Arena {
        self.clear_fast();
        (self.last_sim_tick, self.last_orig_hit) = (seed.sim_tick, seed.car.last_extra_hit_tick);
        let use_sleep = !need_ball
            && !ball_can_touch_any_surface(&seed.car, &seed.ball, total_steps, can_bj.0, can_bj.1);
        let ball_key = (!use_sleep).then(|| BallCacheKey::from_ball(&seed.ball));
        let s = &mut self.bullet_base_snap;
        if s.valid
            && (s.use_sleep, s.sim_tick, s.extra_hit_age, s.ball_key)
                == (use_sleep, seed.sim_tick, seed.extra_hit_age, ball_key)
            && car_state_bits_eq(&s.car, &seed.car)
        {
            self.arena.restore_snapshot(&s.snap);
            self.ball_parked = use_sleep;
            return &mut self.arena;
        }
        let now = self.arena.tick_count();
        let mut car = seed.car;
        car.last_extra_hit_tick = seed.extra_hit_age.and_then(|age| now.checked_sub(age));
        self.arena.clear_persistent_manifolds();
        self.arena.reset_car_transient_contacts(0);
        if use_sleep {
            if !self.ball_parked {
                park_sleeping_ball(&mut self.arena);
                self.ball_parked = true;
            }
        } else {
            self.arena.set_ball_state(seed.ball);
            if self.ball_parked {
                self.ball_parked = false;
                self.arena.refresh_car_contact_state(0);
            }
        }
        self.arena.seed_car_state(0, car);
        self.arena.refresh_car_sticky_gate(0);
        if save_snap {
            self.arena.save_snapshot(&mut s.snap);
            (
                s.valid,
                s.sim_tick,
                s.extra_hit_age,
                s.car,
                s.ball_key,
                s.use_sleep,
            ) = (
                true,
                seed.sim_tick,
                seed.extra_hit_age,
                seed.car,
                ball_key,
                use_sleep,
            );
        }
        &mut self.arena
    }

    fn roll(
        &mut self,
        frames: &[Frame],
        p: usize,
        start: &Car,
        from: usize,
        steps: usize,
    ) -> Option<Vec<CarState>> {
        let seed = Self::prepare_seed(frames, start, from)?;
        let mut states = Vec::with_capacity(steps);
        self.roll_seed_into::<false>(frames, p, seed, from, steps, &mut states)
            .then_some(states)
    }

    fn roll_seed_into<const PROBE: bool>(
        &mut self,
        frames: &[Frame],
        p: usize,
        seed: SeedState,
        from: usize,
        steps: usize,
        out: &mut Vec<CarState>,
    ) -> bool {
        let mut tape = std::mem::take(&mut self.seed_tape_tmp);
        let ok = read_controls_into(frames, p, from, from + steps, &mut tape);
        if ok {
            self.roll_tape_core::<PROBE>(seed, &tape, (steps, false, false, true), None, out);
        }
        self.seed_tape_tmp = tape;
        ok
    }

    fn roll_pin<const P: bool>(&mut self, s: SeedState, t: &[Controls], o: &mut Vec<CarState>) {
        self.roll_tape_core::<P>(s, t, (t.len(), false, false, false), None, o);
    }

    fn roll_tape_prefix<const P: bool>(
        &mut self,
        s: SeedState,
        t: &[Controls],
        tot: usize,
        nb: bool,
        o: &mut Vec<CarState>,
    ) {
        self.roll_tape_core::<P>(s, t, (tot, nb, true, false), None, o);
    }

    fn roll_prefix<const P: bool>(&mut self, s: SeedState, t: &[Controls], o: &mut Vec<CarState>) {
        self.roll_tape_prefix::<P>(s, t, t.len(), false, o);
    }

    fn roll_tape_opt<const P: bool>(
        &mut self,
        s: SeedState,
        t: &[Controls],
        tot: usize,
        nb: bool,
        o: &mut Vec<CarState>,
    ) {
        self.roll_tape_core::<P>(s, t, (tot, nb, false, false), None, o);
    }

    fn init_prefix_out<const PROBE: bool>(
        &mut self,
        kind: Option<PrefixKind>,
        prefix_diff: Option<usize>,
        tape_len: usize,
        record: bool,
        out: &mut Vec<CarState>,
    ) -> usize {
        out.clear();
        out.reserve(tape_len);
        let Some(kind) = kind else {
            return 0;
        };
        let p = self.prefix_mut::<PROBE>();
        let k = if p.kind == kind {
            let slen = if kind == PrefixKind::Air {
                p.air_snaps.len()
            } else {
                p.surface_snaps.len()
            };
            prefix_diff.map_or(0, |d| d.min(slen).min(tape_len))
        } else {
            0
        };
        if record {
            // Clear the active snapshot buffer when recording a fresh prefix tape.
            if kind == PrefixKind::Air {
                p.air_snaps.clear();
                p.air_snaps.reserve(tape_len);
            } else {
                p.surface_snaps.clear();
                p.surface_snaps.reserve(tape_len);
            }
        }
        if k > 0 {
            out.extend_from_slice(&p.states[..k]);
        }
        k
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_bullet_tapes<const PROBE: bool>(
        &mut self,
        seed: SeedState,
        prefix: &[Controls],
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        can_bj: (bool, bool),
        save_snap: bool,
        out: &mut Vec<CarState>,
    ) {
        let (orig_hit, sim_start) = (seed.car.last_extra_hit_tick, seed.sim_tick);
        let arena = self.seed_for_roll(seed, total_steps, need_ball, can_bj, save_snap);
        out.reserve(prefix.len() + tape.len());
        let mut step = 0usize;
        for controls in prefix.iter().chain(tape.iter()) {
            step += 1;
            out.push(step_arena_car::<PROBE>(
                arena,
                controls,
                sim_start + step as u64,
                orig_hit,
            ));
        }
        (self.arena_probe, self.last_sim_tick) = (PROBE, sim_start + step as u64);
    }

    fn roll_air_lookahead<const PROBE: bool>(
        &mut self,
        seed: &SeedState,
        tape: &[Controls],
        prefix_diff: Option<usize>,
        out: &mut Vec<CarState>,
    ) -> ProbeBackend {
        let k = self.init_prefix_out::<PROBE>(
            Some(PrefixKind::Air),
            prefix_diff,
            tape.len(),
            false,
            out,
        );
        let mut fast = if k > 0 {
            self.prefix_ref::<PROBE>().air_snaps[k - 1]
        } else {
            FreeAirCar::new(seed.car, self.hitbox_config)
        };
        out.extend(
            tape[k..]
                .iter()
                .map(|c| step_free_air::<PROBE>(&mut fast, c)),
        );
        (
            self.fast_car,
            self.fast_car_probe,
            self.fast_cont,
            self.cached_ball_end,
        ) = (Some(fast), PROBE, None, None);
        ProbeBackend::FreeAir
    }

    fn roll_tape_core<const PROBE: bool>(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        opts: (usize, bool, bool, bool),
        pin: Option<ProbeBackend>,
        out: &mut Vec<CarState>,
    ) -> Option<ProbeBackend> {
        let (total_steps, need_ball, record_req, from_frames) = opts;
        let can_bj = if total_steps == tape.len() {
            tape_action_flags(tape)
        } else {
            (true, true)
        };
        let cache_steps = total_steps.max(tape.len());
        let exact_cached = !from_frames && record_req && self.has_prefix::<PROBE>(&seed, tape);
        let record_prefix = record_req && !from_frames && !exact_cached;
        if record_prefix {
            let p = self.prefix_mut::<PROBE>();
            (p.valid, p.kind) = (false, PrefixKind::None);
        }
        let prefix_diff = if exact_cached {
            Some(tape.len())
        } else if !from_frames && !record_prefix {
            self.prefix_ref::<PROBE>().match_prefix(PROBE, &seed, tape)
        } else {
            None
        };
        let p_ref = self.prefix_ref::<PROBE>();
        let air_doomed = prefix_diff.is_some_and(|d| p_ref.air_bail_step.is_some_and(|b| d > b));
        let fast_doomed = prefix_diff.is_some_and(|d| p_ref.fast_bail_step.is_some_and(|b| d > b));
        let (mut air_bail, mut fast_bail, mut ball_blocked) = (None, None, false);
        let in_air = matches!(pin, None | Some(ProbeBackend::FreeAir))
            && !air_doomed
            && FreeAirCar::can_start(&seed.car)
            && in_free_air_oriented(
                seed.car.phys.pos,
                seed.car.phys.rot_mat,
                &self.hitbox_config,
            );

        if in_air && total_steps == tape.len() {
            if let Some(mut guard) =
                self.init_ball_guard(&seed, cache_steps, need_ball, can_bj, false)
            {
                let kind = (!from_frames).then_some(PrefixKind::Air);
                let k = self.init_prefix_out::<PROBE>(
                    kind,
                    prefix_diff,
                    tape.len(),
                    record_prefix,
                    out,
                );
                let mut fast = if k > 0 {
                    self.prefix_ref::<PROBE>().air_snaps[k - 1]
                } else {
                    FreeAirCar::new(seed.car, self.hitbox_config)
                };
                let mut ok = k == 0 || self.prefix_ball_ok(&seed, &mut guard, out);
                ball_blocked = !ok;
                for (step, controls) in tape.iter().enumerate().skip(k).take_while(|_| ok) {
                    let st = step_free_air::<PROBE>(&mut fast, controls);
                    let (pos, rot) = (st.phys.pos, st.phys.rot_mat);
                    if !in_free_air_oriented(pos, rot, &self.hitbox_config) {
                        (ok, air_bail) = (false, Some(step));
                        break;
                    }
                    if !self.check_ball_clear(&seed, &mut guard, out, pos, step + 1) {
                        (ok, ball_blocked) = (false, true);
                        break;
                    }
                    out.push(st);
                    if record_prefix {
                        self.prefix_mut::<PROBE>().air_snaps.push(fast);
                    }
                }
                if ok {
                    if record_prefix {
                        self.prefix_mut::<PROBE>().store(
                            PROBE,
                            &seed,
                            tape,
                            out,
                            PrefixKind::Air,
                            (None, None),
                        );
                    }
                    self.clear_fast();
                    self.cached_ball_end = need_ball.then(|| self.ball_cache[tape.len()]);
                    return Some(ProbeBackend::FreeAir);
                }
            } else {
                ball_blocked = true;
            }
        } else if in_air
            && !need_ball
            && !ball_can_touch_tight(&seed.car, &seed.ball, total_steps, true, true)
            && car_motion_aabb(&seed.car, total_steps, true, true)
                .is_some_and(|(mn, mx)| aabb_in_free_air_interior(mn, mx))
        {
            return Some(self.roll_air_lookahead::<PROBE>(&seed, tape, prefix_diff, out));
        }

        if matches!(pin, None | Some(ProbeBackend::Surface)) && !ball_blocked && !fast_doomed {
            let kind = (!from_frames).then_some(PrefixKind::Surface);
            let k =
                self.init_prefix_out::<PROBE>(kind, prefix_diff, tape.len(), record_prefix, out);
            let d2 = (seed.car.phys.pos - seed.ball.phys.pos).length_squared();
            let start_fast = if k > 0 {
                Some(self.prefix_ref::<PROBE>().surface_snaps[k - 1])
            } else if (from_frames || FastPlaneCar::can_start(&seed.car))
                && !(need_ball && (!d2.is_finite() || d2 <= EXACT_BALL_CLEAR_R_SQ))
            {
                self.fast_start(&seed)
            } else {
                None
            };
            if let Some(mut fast) = start_fast
                && let Some(mut guard) = self.init_ball_guard(
                    &seed,
                    cache_steps,
                    need_ball,
                    can_bj,
                    self.mesh_world.is_some(),
                )
            {
                let mut ok = k == 0 || self.prefix_ball_ok(&seed, &mut guard, out);
                for (step, controls) in tape.iter().enumerate().skip(k).take_while(|_| ok) {
                    let ctrl = restore::controls(controls);
                    let moved =
                        fast.step_tick_mode::<PROBE>(&self.fast_plane_cfg, self.mesh_world, ctrl);
                    let pos = fast.state().phys.pos;
                    if !moved || !self.check_ball_clear(&seed, &mut guard, out, pos, step + 1) {
                        ok = false;
                        if !moved {
                            fast_bail = Some(step);
                        }
                        break;
                    }
                    out.push(*fast.state());
                    if record_prefix {
                        self.prefix_mut::<PROBE>().surface_snaps.push(fast);
                    }
                }
                if ok {
                    if record_prefix {
                        self.prefix_mut::<PROBE>().store(
                            PROBE,
                            &seed,
                            tape,
                            out,
                            PrefixKind::Surface,
                            (air_bail, None),
                        );
                    }
                    self.fast_car = None;
                    self.cached_ball_end = need_ball.then(|| self.ball_cache[tape.len()]);
                    self.fast_cont = (total_steps > tape.len()).then(|| {
                        set_slice(&mut self.fast_prefix, tape);
                        FastCont {
                            car: fast,
                            seed,
                            total_steps,
                            guard,
                            need_ball,
                            step_idx: tape.len(),
                            probe: PROBE,
                        }
                    });
                    return Some(ProbeBackend::Surface);
                }
            }
        }

        if record_prefix && (air_bail.is_some() || fast_bail.is_some()) {
            self.prefix_mut::<PROBE>().store(
                PROBE,
                &seed,
                tape,
                &[],
                PrefixKind::None,
                (air_bail, fast_bail),
            );
        }
        if !matches!(pin, None | Some(ProbeBackend::Bullet)) {
            return None;
        }
        out.clear();
        self.roll_bullet_tapes::<PROBE>(
            seed,
            &[],
            tape,
            total_steps,
            need_ball,
            can_bj,
            !from_frames,
            out,
        );
        Some(ProbeBackend::Bullet)
    }

    fn continue_tape<const PROBE: bool>(&mut self, tape: &[Controls], out: &mut Vec<CarState>) {
        out.reserve(tape.len());
        if let Some(fast) = &mut self.fast_car {
            assert_eq!(
                self.fast_car_probe, PROBE,
                "mixed probe/exact continue_tape"
            );
            out.extend(tape.iter().map(|c| step_free_air::<PROBE>(fast, c)));
            return;
        }
        if let Some(mut cont) = self.fast_cont {
            assert_eq!(cont.probe, PROBE, "mixed probe/exact continue_tape");
            let prefix_len = out.len();
            let cache_steps = cont.total_steps.max(cont.step_idx + tape.len());
            let base_out = prefix_len.checked_sub(self.fast_prefix.len());
            if cache_steps > cont.total_steps
                && matches!(
                    cont.guard.clr,
                    BallClearance::Clear | BallClearance::Parabolic { .. }
                )
            {
                cont.guard.clr = BallClearance::Expanding {
                    bp: cont.seed.ball.phys.pos,
                    spd: cont.seed.ball.phys.vel.length().min(6000.0),
                };
            }
            (cont.total_steps, cont.guard.cache_steps) = (cache_steps, cache_steps);
            if cont.guard.exact {
                self.ensure_ball_cache(cont.seed.ball, cache_steps);
            }
            let mut ok = true;
            for controls in tape {
                cont.step_idx += 1;
                let ctrl = restore::controls(controls);
                let moved =
                    cont.car
                        .step_tick_mode::<PROBE>(&self.fast_plane_cfg, self.mesh_world, ctrl);
                let prev = base_out.map_or(&[][..], |b| &out[b..]);
                let pos = cont.car.state().phys.pos;
                if !moved
                    || !self.check_ball_clear(&cont.seed, &mut cont.guard, prev, pos, cont.step_idx)
                {
                    ok = false;
                    break;
                }
                out.push(*cont.car.state());
            }
            if ok {
                self.fast_cont = Some(cont);
                self.fast_prefix.extend_from_slice(tape);
                self.cached_ball_end = cont.need_ball.then(|| self.ball_cache[cont.step_idx]);
                return;
            }
            out.truncate(prefix_len.saturating_sub(self.fast_prefix.len()));
            let total_steps = cont.total_steps.max(self.fast_prefix.len() + tape.len());
            let mut prefix = std::mem::take(&mut self.fast_prefix);
            self.roll_bullet_tapes::<PROBE>(
                cont.seed,
                &prefix,
                tape,
                total_steps,
                cont.need_ball,
                (true, true),
                true,
                out,
            );
            prefix.clear();
            self.fast_prefix = prefix;
            return;
        }
        debug_assert!(self.cached_ball_end.is_none());
        assert_eq!(self.arena_probe, PROBE, "mixed probe/exact continue_tape");
        let orig_hit = self.last_orig_hit;
        for controls in tape {
            self.last_sim_tick += 1;
            out.push(step_arena_car::<PROBE>(
                &mut self.arena,
                controls,
                self.last_sim_tick,
                orig_hit,
            ));
        }
    }

    fn ball_state(&self) -> BallState {
        if let Some(ball) = self.cached_ball_end {
            return ball;
        }
        debug_assert!(self.fast_car.is_none() && self.fast_cont.is_none() && !self.ball_parked);
        *self.arena.get_ball_state()
    }
}

#[inline]
fn step_free_air<const PROBE: bool>(fast: &mut FreeAirCar, controls: &Controls) -> CarState {
    let ctrl = restore::controls(controls);
    if PROBE {
        fast.step_tick_probe(ctrl);
    } else {
        fast.step_tick(ctrl);
    }
    fast.state
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Presses {
    pub presses: usize,
    pub moved: usize,
    pub crowded: usize,
    pub unlike: usize,
}

fn moved_tape_into(
    tape: &[Controls],
    at: usize,
    to: usize,
    before: Controls,
    after: Controls,
    out: &mut Vec<Controls>,
) {
    set_slice(out, tape);
    let mut fill = if to > at {
        if at == 0 { before } else { tape[at - 1] }
    } else {
        tape.get(at + 1).copied().unwrap_or(after)
    };
    fill.jump = false;
    if to > at {
        out[at..to].fill(fill);
    } else {
        out[to + 1..=at].fill(fill);
        if to > 0 {
            out[to - 1].jump = false;
        }
    }
    out[to] = tape[at];
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    Air,
    Jump,
}

fn edge_at(frames: &[Frame], p: usize, r: usize) -> Option<Edge> {
    let before = car_at(frames, r.checked_sub(1)?, p)?;
    let (here, after) = (car_at(frames, r, p)?, car_at(frames, r + 1, p)?);
    if !here.controls.jump {
        return (before.controls.jump && here.internals.is_jumping).then_some(Edge::Jump);
    }
    if before.controls.jump {
        return None;
    }
    if (after.internals.has_flipped && !here.internals.has_flipped)
        || (after.internals.has_double_jumped && !here.internals.has_double_jumped)
    {
        return Some(Edge::Air);
    }
    (here.internals.is_on_ground && !here.internals.is_jumping && after.internals.is_jumping)
        .then_some(Edge::Jump)
}

fn first_edge(frames: &[Frame], p: usize, a: usize, b: usize) -> Option<(usize, Edge)> {
    (a..b).find_map(|r| edge_at(frames, p, r).map(|e| (r, e)))
}

fn moved_edge_into(tape: &[Controls], at: usize, to: usize, out: &mut Vec<Controls>) {
    let after = tape[at].jump;
    set_slice(out, tape);
    let (range, val) = if to > at {
        (at..to, !after)
    } else {
        (to..at, after)
    };
    out[range].iter_mut().for_each(|slot| slot.jump = val);
}

#[inline]
fn ball_over(s: &Scratch, bl: Option<f32>, f: &Frame, slack: f32) -> bool {
    bl.is_some_and(|l| ball_error(&s.ball_state(), f) > l + slack)
}

#[allow(clippy::too_many_arguments)]
fn prep_lookahead_bc(
    frames: &[Frame],
    span: (usize, usize, usize, Option<usize>),
    press_mode: bool,
    start_seed: SeedState,
    target: &Car,
    tape: &[Controls],
    scratch: &mut Scratch,
    tape_bc: &mut Vec<Controls>,
    rolled_buf: &mut Vec<CarState>,
) -> Option<(usize, Car, CarState, Option<f32>)> {
    let (p, a, b, next_c) = span;
    let (c, near) = (next_c?, if press_mode { PRESSES } else { CHANGES });
    if c - a > LONGEST
        || !alone(frames, p, b, c, near)
        || (press_mode && first_edge(frames, p, b, c).is_some())
        || !read_controls_into(frames, p, b, c, tape_bc)
    {
        return None;
    }
    let (&target_c, last_c) = (car_at(frames, c, p)?, car_at(frames, c - 1, p)?);
    let t_seed = Scratch::prepare_seed(frames, target, b)?;
    scratch.roll_pin::<false>(t_seed, tape_bc, rolled_buf);
    let end_bc = rolled_buf[c - b - 1];
    let ok_pos =
        (rolled_buf[c - b - 2].phys.pos - Vec3A::from(last_c.body.position)).length() < SAME;
    let ok_flags = if press_mode {
        jump_flags(&end_bc) == car_jumps(&target_c) && flip_dir_ok(&end_bc, &target_c)
    } else {
        car_ends(&end_bc) == target_flags(&target_c)
    };
    if !ok_pos || !ok_flags {
        return None;
    }
    let need_ball_c = min_ball_dist(frames, p, a, c) < BALL_GUARD_DIST;
    scratch.roll_tape_opt::<false>(start_seed, tape, c - a, need_ball_c, rolled_buf);
    scratch.continue_tape::<false>(tape_bc, rolled_buf);
    let ball_limit_c = need_ball_c.then(|| ball_error(&scratch.ball_state(), &frames[c]) + 1.0);
    Some((c, target_c, end_bc, ball_limit_c))
}

struct PressLookahead {
    c: usize,
    tape_bc: Vec<Controls>,
    target_c: Car,
    wanted_c: [bool; 3],
    ball_limit_c: Option<f32>,
}

struct PressBest {
    cost: f32,
    tape: Vec<Controls>,
    states: Vec<CarState>,
}

struct PressCtx<'a> {
    frames: &'a [Frame],
    a: usize,
    b: usize,
    start_seed: SeedState,
    target: &'a Car,
    kind: [bool; 3],
    ball_limit_b: Option<f32>,
    lookahead: Option<PressLookahead>,
}

impl PressCtx<'_> {
    fn eval(
        &self,
        s: &mut Scratch,
        cand: &[Controls],
        max_c: f32,
        out: &mut Vec<CarState>,
    ) -> Option<f32> {
        let (tot, nb) = self
            .lookahead
            .as_ref()
            .map_or((self.b - self.a, self.ball_limit_b.is_some()), |l| {
                (l.c - self.a, l.ball_limit_c.is_some())
            });
        s.roll_tape_opt::<false>(self.start_seed, cand, tot, nb, out);
        let end_b = &out[self.b - self.a - 1];
        if jump_flags(end_b) != self.kind || !flip_dir_ok(end_b, self.target) {
            return None;
        }
        let cost_b = press_error(end_b, self.target);
        if !cost_b.is_finite() {
            return None;
        }
        let Some(la) = &self.lookahead else {
            return (!ball_over(s, self.ball_limit_b, &self.frames[self.b], 0.0)).then_some(cost_b);
        };
        if cost_b > max_c + 1e-4 {
            return None;
        }
        s.continue_tape::<false>(&la.tape_bc, out);
        let end_c = &out[la.c - self.a - 1];
        if ball_over(s, la.ball_limit_c, &self.frames[la.c], 0.0)
            || jump_flags(end_c) != la.wanted_c
            || !flip_dir_ok(end_c, &la.target_c)
        {
            return None;
        }
        let cost = cost_b + 0.5 * press_error(end_c, &la.target_c);
        out.truncate(self.b - self.a);
        cost.is_finite().then_some(cost)
    }

    fn search(
        &self,
        s: &mut Scratch,
        roll: &mut RollBufs,
        range: (usize, usize),
        best_cur: &mut PressBest,
        mut build: impl FnMut(usize, &[Controls], &mut Vec<Controls>) -> Option<usize>,
    ) -> Option<usize> {
        let (mut best, mut least) = (None, best_cur.cost - PRESS_WORTH);
        for to in range.0..range.1 {
            let Some(dist) = build(to, &best_cur.tape, &mut roll.tried) else {
                continue;
            };
            let pen = PRICE * dist as f32;
            if let Some(raw) = self.eval(s, &roll.tried, least - pen, &mut roll.rolled)
                && raw + pen < least
            {
                least = raw + pen;
                set_slice(&mut roll.best_tape, &roll.tried);
                set_slice(&mut roll.best_states, &roll.rolled);
                best = Some((to, raw));
            }
        }
        let (to, raw) = best?;
        best_cur.cost = raw;
        set_slice(&mut best_cur.tape, &roll.best_tape);
        set_slice(&mut best_cur.states, &roll.best_states);
        Some(to)
    }

    fn search_jump_span(
        &self,
        s: &mut Scratch,
        roll: &mut RollBufs,
        range: (usize, usize),
        best_cur: &mut PressBest,
        span: (usize, usize, bool),
    ) -> bool {
        self.search(s, roll, range, best_cur, |to, cur, buf| {
            let (lo, hi) = if span.2 { (0, to) } else { (to, span.1) };
            set_slice(buf, cur);
            buf[lo..hi].iter_mut().for_each(|slot| slot.jump = span.2);
            Some(if span.2 { to } else { span.1 - to })
        })
        .is_some()
    }
}

pub(crate) fn place_presses(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    seen: &mut Seen,
    ws: &mut Workspace,
) -> Presses {
    let (mut done, mut b) = (Presses::default(), std::mem::take(&mut ws.bufs));
    let (mut tape_bc, mut found) = (Vec::new(), Vec::new());
    let mut best = PressBest {
        cost: 0.0,
        tape: Vec::new(),
        states: Vec::new(),
    };
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut b.updates_buf);
        marks_into(frames, p, &mut b.marks_buf);
        let (p_gen, mut moved_any) = (ws.ver_gen(), false);
        for i in 0..b.updates_buf.len().saturating_sub(1) {
            let (pa, pb) = (b.updates_buf[i], b.updates_buf[i + 1]);
            let (lo_c, hi_c) = (pa.saturating_sub(PRESS_REACH), pb + PRESS_REACH);
            if !changed(seen.get(p), &b.marks_buf, lo_c, hi_c) {
                continue;
            }
            found.clear();
            found.extend((pa..pb).filter_map(|r| edge_at(frames, p, r).map(|e| (r, e))));
            let prev_c = pa.checked_sub(1).and_then(|r| car_at(frames, r, p));
            let left_rel = prev_c.is_some_and(|c| c.controls.jump)
                && car_at(frames, pa, p)
                    .is_some_and(|c| !c.controls.jump && c.internals.is_jumping);
            let right_rel = pb > pa
                && car_at(frames, pb - 1, p).is_some_and(|c| c.controls.jump)
                && car_at(frames, pb, p).is_some_and(|c| !c.controls.jump)
                && [pb - 1, pb]
                    .into_iter()
                    .any(|r| car_at(frames, r, p).is_some_and(|c| c.internals.is_jumping));
            if found.is_empty() && !left_rel && !right_rel {
                continue;
            }
            if !alone(frames, p, pa, pb, PRESSES) {
                done.crowded += 1;
                continue;
            }
            read_controls_into(frames, p, pa, pb, &mut best.tape);
            let (&start, &target) = (
                car_at(frames, pa, p).expect("alone"),
                car_at(frames, pb, p).expect("alone"),
            );
            let Some(start_seed) = Scratch::prepare_seed(frames, &start, pa) else {
                continue;
            };
            let (len, need_ball_b) = (pb - pa, min_ball_dist(frames, p, pa, pb) < BALL_GUARD_DIST);
            let scratch = &mut ws.scratches[p];
            scratch.roll_tape_prefix::<false>(
                start_seed,
                &best.tape,
                len,
                need_ball_b,
                &mut b.roll.rolled,
            );
            set_slice(&mut best.states, &b.roll.rolled);
            let ball_limit_b =
                need_ball_b.then(|| ball_error(&scratch.ball_state(), &frames[pb]) + 1.0);
            let last = car_at(frames, pb - 1, p).expect("alone");
            let kind = jump_flags(&best.states[len - 1]);
            let far =
                (best.states[len - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME;
            if far || kind != car_jumps(&target) || !flip_dir_ok(&best.states[len - 1], &target) {
                done.unlike += 1;
                continue;
            }
            done.presses += 1;
            let next_c = b.updates_buf.get(i + 2).copied();
            let (mut lookahead, mut la_init) = (None, None);
            if let Some((c, target_c, _, ball_limit_c)) = prep_lookahead_bc(
                frames,
                (p, pa, pb, next_c),
                true,
                start_seed,
                &target,
                &best.tape,
                scratch,
                &mut tape_bc,
                &mut b.roll.rolled,
            ) {
                let wanted_c = car_jumps(&target_c);
                let (eb, ec) = (&b.roll.rolled[len - 1], &b.roll.rolled[c - pa - 1]);
                let ok = jump_flags(eb) == kind
                    && flip_dir_ok(eb, &target)
                    && ball_limit_c.is_none_or(f32::is_finite)
                    && jump_flags(ec) == wanted_c
                    && flip_dir_ok(ec, &target_c);
                la_init = ok
                    .then(|| press_error(eb, &target) + 0.5 * press_error(ec, &target_c))
                    .filter(|t| t.is_finite());
                lookahead = Some(PressLookahead {
                    c,
                    tape_bc: std::mem::take(&mut tape_bc),
                    target_c,
                    wanted_c,
                    ball_limit_c,
                });
            }
            best.cost = la_init.unwrap_or_else(|| press_error(&best.states[len - 1], &target));
            if best.cost <= PRESS_WORTH {
                if let Some(la) = lookahead {
                    tape_bc = la.tape_bc;
                }
                continue;
            }
            let pctx = PressCtx {
                frames,
                a: pa,
                b: pb,
                start_seed,
                target: &target,
                kind,
                ball_limit_b,
                lookahead,
            };
            let (orig_last_jump, before) = (
                best.tape[len - 1].jump,
                prev_c.map_or(best.tape[0], |c| c.controls),
            );
            let mut places: Vec<usize> = found.iter().map(|(r, _)| r - pa).collect();
            let mut changed = false;
            for (k, (_, edge)) in found.iter().enumerate() {
                let at = places[k];
                let lo =
                    if k == 0 { 0 } else { places[k - 1] + 1 }.max(at.saturating_sub(PRESS_REACH));
                let can_b = *edge == Edge::Jump
                    && !best.tape[at].jump
                    && !target.controls.jump
                    && k + 1 == places.len();
                let hi = (if k + 1 == places.len() {
                    len + usize::from(can_b)
                } else {
                    places[k + 1]
                })
                .min(at + PRESS_REACH + 1);
                let res = pctx.search(scratch, &mut b.roll, (lo, hi), &mut best, |to, cur, buf| {
                    if to == at {
                        return None;
                    }
                    match edge {
                        Edge::Air => moved_tape_into(cur, at, to, before, target.controls, buf),
                        Edge::Jump => moved_edge_into(cur, at, to, buf),
                    }
                    (!(target.controls.jump && orig_last_jump && !buf[len - 1].jump))
                        .then(|| to.abs_diff(at))
                });
                if let Some(to) = res {
                    (places[k], changed, done.moved) = (to, true, done.moved + 1);
                    if k + 1 < found.len() {
                        scratch.roll_prefix::<false>(start_seed, &best.tape, &mut b.roll.rolled);
                    }
                }
            }
            if best.tape[len - 1].jump && !target.controls.jump && best.states[len - 1].is_jumping {
                if changed && !scratch.has_prefix::<false>(&start_seed, &best.tape) {
                    scratch.roll_prefix::<false>(start_seed, &best.tape, &mut b.roll.rolled);
                }
                let rs = (0..len - 1)
                    .rfind(|&k| !best.tape[k].jump)
                    .map_or(0, |k| k + 1);
                let lo = (if rs > 0 || !before.jump { rs + 1 } else { 0 })
                    .max(len.saturating_sub(PRESS_REACH));
                if pctx.search_jump_span(
                    scratch,
                    &mut b.roll,
                    (lo, len),
                    &mut best,
                    (0, len, false),
                ) {
                    (changed, done.moved) = (true, done.moved + 1);
                }
            }
            if before.jump && !best.tape[0].jump && start.internals.is_jumping {
                let run_end = best.tape.iter().position(|c| c.jump).unwrap_or(len);
                let max_to = if run_end < len {
                    run_end - 1
                } else {
                    len - usize::from(target.controls.jump)
                };
                let hi = max_to.min(PRESS_REACH) + 1;
                if pctx.search_jump_span(scratch, &mut b.roll, (1, hi), &mut best, (0, len, true)) {
                    (changed, done.moved) = (true, done.moved + 1);
                }
            }
            if let Some(la) = pctx.lookahead {
                tape_bc = la.tape_bc;
            }
            if !changed {
                continue;
            }
            moved_any = true;
            write_controls(frames, p, pa, &best.tape);
            let mut written = vec![(pa, pb, best.states.clone(), target)];
            for j in i + 1..(i + FOLLOW).min(b.updates_buf.len() - 1) {
                let (from, to) = (b.updates_buf[j], b.updates_buf[j + 1]);
                let (_, _, ws_prev, at) = written.last().expect("interval");
                let prev_end = ws_prev.last().expect("states");
                let mut s = crate::convert::car(prev_end);
                (s.body, s.controls, s.previous_controls, s.boost) =
                    (at.body, at.controls, at.previous_controls, at.boost);
                let idle =
                    s.internals.is_on_ground && !s.internals.is_jumping && !s.internals.has_jumped;
                let can_f =
                    !idle && flip_dir_ok(prev_end, at) && alone(frames, p, from, to, PRESSES);
                let Some(ns) = can_f
                    .then(|| scratch.roll(frames, p, &s, from, to - from))
                    .flatten()
                else {
                    break;
                };
                written.push((from, to, ns, *car_at(frames, to, p).expect("update car")));
            }
            let (last_idx, mut max_to) = (written.len() - 1, pb);
            for (n, (from, to, w_states, tgt)) in written.iter().enumerate() {
                let end = w_states.last().expect("states");
                let landed = end.is_on_ground() && !end.is_jumping && !end.has_jumped;
                let write_flags = (n < last_idx || landed) && flip_dir_ok(end, tgt);
                write_rows(frames, p, *from, *to, w_states, tgt, write_flags);
                if !write_flags
                    && !end.is_jumping
                    && !tgt.controls.jump
                    && let Some(Some(car)) = frames[*to].state.cars.get_mut(p)
                {
                    car.internals.is_jumping = false;
                }
                max_to = max_to.max(*to);
            }
            ws.touch(p, pa, max_to);
        }
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        if moved_any {
            set_slice(&mut b.marks_after_buf, &b.marks_buf);
            refresh_marks_from_ver(frames, p, ws, p_gen, &mut b.marks_after_buf);
            let air_gen = ws.ver_gen();
            re_solve_air_player(
                frames,
                p,
                ws,
                &b.updates_buf,
                Some(&b.marks_buf),
                &b.marks_after_buf,
                false,
            );
            refresh_marks_from_ver(frames, p, ws, air_gen, &mut b.marks_after_buf);
            set_slice(&mut seen[p], &b.marks_after_buf);
        } else {
            set_slice(&mut seen[p], &b.marks_buf);
        }
    }
    ws.bufs = b;
    done
}

fn write_controls(frames: &mut [Frame], p: usize, start: usize, tape: &[Controls]) {
    for (step, controls) in tape.iter().enumerate() {
        if let Some(Some(car)) = frames[start + step].state.cars.get_mut(p) {
            car.controls = *controls;
        }
        if let Some(Some(car)) = frames[start + step + 1].state.cars.get_mut(p) {
            car.previous_controls = *controls;
        }
    }
}

fn write_rows(
    frames: &mut [Frame],
    p: usize,
    a: usize,
    b: usize,
    states: &[CarState],
    target: &Car,
    flags_at_b: bool,
) {
    for (step, state) in states.iter().enumerate().take(b - a) {
        let new = crate::convert::car(state);
        if let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) {
            if a + step + 1 != b || flags_at_b {
                car.internals = new.internals;
            }
            car.body = if a + step + 1 == b {
                target.body
            } else {
                new.body
            };
        }
    }
}

fn row_clear(frame: &Frame, p: usize, ball_min: f32, car_min: f32) -> bool {
    let Some(car) = frame.state.cars.get(p).and_then(|c| c.as_ref()) else {
        return false;
    };
    let pos = Vec3A::from(car.body.position);
    let far = |b: &Body, d: f32| (Vec3A::from(b.position) - pos).length() > d;
    far(&frame.state.ball.body, ball_min)
        && frame
            .state
            .cars
            .iter()
            .enumerate()
            .all(|(o, other)| o == p || other.as_ref().is_none_or(|c| far(&c.body, car_min)))
}

fn alone_margins(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    near: Near,
    left_m: usize,
    right_m: usize,
) -> bool {
    if a < left_m || b + right_m >= frames.len() || b - a < near.shortest || b - a > LONGEST {
        return false;
    }
    let Some(segment) = frames[a].segment else {
        return false;
    };
    let (lo, hi) = (a - left_m, b + right_m);
    (lo..=hi).all(|row| {
        let frame = &frames[row];
        frame.segment == Some(segment)
            && (row == lo || frame.sim_tick == frames[row - 1].sim_tick + 1)
            && frame.state.car_status.get(p) == Some(&CarStatus::Active)
            && car_at(frames, row, p).is_some_and(|c| !c.internals.is_demoed)
            && row_clear(frame, p, near.ball, near.car)
    })
}

fn alone(frames: &[Frame], p: usize, a: usize, b: usize, near: Near) -> bool {
    alone_margins(frames, p, a, b, near, near.margin, near.margin)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Refined {
    pub updates: usize,
    pub movable: usize,
    pub searched: usize,
    pub moved: usize,
}

fn read_controls_into(
    frames: &[Frame],
    p: usize,
    from: usize,
    to: usize,
    out: &mut Vec<Controls>,
) -> bool {
    out.clear();
    for r in from..to {
        let Some(c) = car_at(frames, r, p) else {
            return false;
        };
        out.push(c.controls);
    }
    true
}

#[derive(Clone, Copy)]
struct DpBounds {
    reach_u: usize,
    x_lo: usize,
    x_hi: usize,
    free_end: bool,
    prune: f32,
}

fn reset_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

#[derive(Default)]
struct DpScratch {
    active: Vec<bool>,
    plain_robust: Vec<f32>,
    edge_phys_min: Vec<f32>,
    suffix_phys_min: Vec<f32>,
    best: Vec<[f32; MOVES]>,
    back: Vec<[usize; MOVES]>,
    best_r: Vec<[f32; MOVES]>,
    back_r: Vec<[usize; MOVES]>,
}

#[inline]
fn clear_at(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    min_ball_dist(frames, p, lo, hi) >= BALL_GUARD_DIST && min_car_dist(frames, p, lo, hi) >= 300.0
}

#[inline]
fn contact_flags(
    frames: &[Frame],
    p: usize,
    lo: usize,
    ab: (usize, usize),
    max_to: usize,
) -> (bool, bool) {
    let all = clear_at(frames, p, lo, max_to);
    let near = !all
        && (min_ball_dist(frames, p, ab.0, ab.1) < BALL_GUARD_DIST
            || min_car_dist(frames, p, ab.0, ab.1) < 300.0);
    (all, near)
}

#[inline]
fn interval_clear(f: &[Frame], p: usize, lo: usize, hi: usize, flags: (bool, bool)) -> bool {
    flags.0 || (!flags.1 && clear_at(f, p, lo, hi))
}

impl DpScratch {
    fn reset_tables(&mut self, n_nodes: usize, zero: usize) {
        reset_vec(&mut self.best, n_nodes, [f32::INFINITY; MOVES]);
        reset_vec(&mut self.best_r, n_nodes, [f32::INFINITY; MOVES]);
        reset_vec(&mut self.back, n_nodes, [zero; MOVES]);
        reset_vec(&mut self.back_r, n_nodes, [zero; MOVES]);
        (self.best[0][zero], self.best_r[0][zero]) = (0.0, 0.0);
    }

    #[inline]
    fn row_live(&self, n: usize, x: usize, wb: DpBounds) -> Option<(f32, f32, f32, f32)> {
        let (cur_b, cur_r) = (self.best[n][x], self.best_r[n][x]);
        let (cur_best, dx) = (cur_b.min(cur_r), x as i64 - REACH);
        let step_lb = if !wb.free_end {
            PRICE_STEP * dx.unsigned_abs() as f32
        } else {
            0.0
        };
        let pruned =
            wb.prune.is_finite() && cur_best + self.suffix_phys_min[n] + step_lb >= wb.prune + 1e-4;
        (cur_best.is_finite() && !pruned).then_some((cur_b, cur_r, cur_best, step_lb))
    }

    #[inline]
    fn relax_pair(&mut self, n: usize, x: usize, y: usize, cb: f32, cr: f32) {
        if cb.is_finite() && cb < self.best[n + 1][y] {
            (self.best[n + 1][y], self.back[n + 1][y]) = (cb, x);
        }
        if cr.is_finite() && cr < self.best_r[n + 1][y] {
            (self.best_r[n + 1][y], self.back_r[n + 1][y]) = (cr, x);
        }
    }

    fn try_clean_rigid(
        &mut self,
        frames: &[Frame],
        p: usize,
        n: usize,
        m: EdgeMeta,
        wb: DpBounds,
    ) -> Option<u16> {
        let mut nz_mask = 0u16;
        for x in wb.x_lo..=wb.x_hi {
            let dx = x as i64 - REACH;
            if (!m.fixed_n || dx == 0)
                && let Some((cur_b, cur_r, _, _)) = self.row_live(n, x, wb)
            {
                if dx == 0 {
                    let pr = self.plain_robust[n];
                    self.relax_pair(n, x, x, cur_b + pr, cur_r + pr);
                } else {
                    nz_mask |= 1u16 << x;
                }
            }
        }
        if nz_mask == 0 {
            return None;
        }
        let (&start, &target) = (
            car_at(frames, m.a, p).expect("car"),
            car_at(frames, m.b, p).expect("car"),
        );
        let flags = contact_flags(
            frames,
            p,
            m.a.saturating_sub(wb.reach_u),
            (m.a, m.b),
            m.max_to_end,
        );
        let mut fb_mask = 0u16;
        for x in wb.x_lo..=wb.x_hi {
            let (bit, dx) = (1u16 << x, x as i64 - REACH);
            if (nz_mask & bit) == 0 {
                continue;
            }
            let Some(from) = m.a.checked_add_signed(dx as isize) else {
                fb_mask |= bit;
                continue;
            };
            let to = from + (m.b - m.a);
            if to > m.max_to_end
                || !interval_clear(frames, p, from, to, flags)
                || !rigid_interval_ok(frames, p, m.a, m.b, from, to, &start, &target)
            {
                fb_mask |= bit;
                continue;
            }
            let (cur_b, cur_r) = (self.best[n][x], self.best_r[n][x]);
            let same = (0..m.b - m.a).all(|k| {
                car_at(frames, m.a + k, p)
                    .zip(car_at(frames, from + k, p))
                    .is_some_and(|(ca, cf)| control_bits_eq(&ca.controls, &cf.controls))
            });
            let dc = self.plain_robust[n] + PRICE_SHIFT * dx.unsigned_abs() as f32;
            self.relax_pair(
                n,
                x,
                x,
                if same { cur_b + dc } else { f32::INFINITY },
                cur_r + dc,
            );
            if cur_b.is_finite() && !same && !cur_r.is_finite() {
                fb_mask |= bit;
            }
        }
        (fb_mask != 0).then_some(fb_mask)
    }
}

#[derive(Clone, Copy)]
struct EdgeMeta {
    u_n: usize,
    a: usize,
    b: usize,
    fixed_n: bool,
    fixed_n1: bool,
    max_to_end: usize,
    is_poor: bool,
    rigid_ok_ab: bool,
}

struct EdgeCtx {
    m: EdgeMeta,
    wb: DpBounds,
    start: Car,
    target: Car,
    knee: f32,
    there_jumps: [Option<[bool; 3]>; MOVES],
    orig_e: f32,
    flags: (bool, bool),
    rigid_cost_ab: Option<f32>,
}

impl EdgeCtx {
    fn new(frames: &[Frame], p: usize, m: EdgeMeta, plain_ab: Option<f32>, wb: DpBounds) -> Self {
        let clo = if m.fixed_n {
            m.a
        } else {
            m.a.saturating_sub(wb.reach_u)
        };
        let (&start, &target) = (
            car_at(frames, m.a, p).expect("car"),
            car_at(frames, m.b, p).expect("car"),
        );
        let there_jumps = std::array::from_fn(|y| {
            let to = (m.b as i64 + y as i64 - REACH) as usize;
            let ok = y >= wb.x_lo
                && y <= wb.x_hi
                && !(m.fixed_n1 && y as i64 != REACH)
                && to <= m.max_to_end;
            ok.then(|| car_at(frames, to, p).map(car_jumps)).flatten()
        });
        let knee = jump_knee(&start, &target);
        Self {
            m,
            wb,
            start,
            target,
            knee,
            there_jumps,
            orig_e: plain_ab.unwrap_or(f32::INFINITY),
            flags: contact_flags(frames, p, clo, (m.a, m.b), m.max_to_end),
            rigid_cost_ab: plain_ab.map(|e| robust_cost(e, knee)),
        }
    }
}

impl DpEdgeEntry {
    fn load_or_init(
        cache: &HashMap<(usize, usize), DpEdgeEntry>,
        m: EdgeMeta,
        active_reach: i64,
        ver: u32,
    ) -> Self {
        if let Some(e) = cache.get(&(m.a, m.b)).copied()
            && (
                e.reach,
                e.fixed_n1,
                e.max_to_end,
                e.is_poor,
                e.rigid_ok_ab,
                e.ver,
            ) == (
                active_reach as u8,
                m.fixed_n1,
                m.max_to_end,
                m.is_poor,
                m.rigid_ok_ab,
                ver,
            )
        {
            return e;
        }
        Self {
            reach: active_reach as u8,
            fixed_n1: m.fixed_n1,
            max_to_end: m.max_to_end,
            is_poor: m.is_poor,
            rigid_ok_ab: m.rigid_ok_ab,
            ver,
            computed_mask: 0,
            phys_min: 0.0,
            costs: [[f32::INFINITY; MOVES]; MOVES],
            rigid_costs: [[f32::INFINITY; MOVES]; MOVES],
        }
    }

    fn phys_min_range(&self, xs: usize, xe: usize, wb: DpBounds) -> f32 {
        (xs..=xe).fold(f32::INFINITY, |m, x| {
            m.min(row_phys_min(&self.costs[x], x, wb)).min(row_phys_min(
                &self.rigid_costs[x],
                x,
                wb,
            ))
        })
    }
}

#[inline]
fn row_phys_min(row: &[f32; MOVES], x: usize, wb: DpBounds) -> f32 {
    let dx = x as i64 - REACH;
    let m = (wb.x_lo..=wb.x_hi)
        .filter(|&y| row[y].is_finite())
        .fold(f32::INFINITY, |m, y| {
            m.min((row[y] - PRICE_STEP * (y as i64 - REACH - dx).unsigned_abs() as f32).max(0.0))
        });
    if m.is_finite() { m } else { 0.0 }
}

fn try_edge_places<const PROBE: bool>(
    scratch: &mut Scratch,
    seed: SeedState,
    info: (Edge, usize, Option<usize>, bool),
    ctrls: (Controls, Controls),
    roll: &mut RollBufs,
    mut on_roll: impl FnMut(usize, &[CarState]),
) {
    let (edge, at, rp, wide) = info;
    let (lo, hi) = if wide {
        (
            at.saturating_sub(PRESS_REACH),
            (at + PRESS_REACH + 1).min(roll.tape.len()),
        )
    } else {
        let p = rp.expect("rp");
        (p, p + 1)
    };
    for place in lo..hi {
        if place == at {
            continue;
        }
        match edge {
            Edge::Air => moved_tape_into(&roll.tape, at, place, ctrls.0, ctrls.1, &mut roll.tried),
            Edge::Jump => moved_edge_into(&roll.tape, at, place, &mut roll.tried),
        }
        if !controls_eq(&roll.tried, &roll.tape) {
            scratch.roll_pin::<PROBE>(seed, &roll.tried, &mut roll.rolled);
            on_roll(place, &roll.rolled);
        }
    }
}

fn eval_dp_row(
    frames: &[Frame],
    p: usize,
    ws: &mut Workspace,
    roll: &mut RollBufs,
    ctx: &EdgeCtx,
    x: usize,
    need_non_rigid: bool,
) -> ([f32; MOVES], [f32; MOVES], bool) {
    let (dx, mut row_c, mut row_r, mut row_complete) = (
        x as i64 - REACH,
        [f32::INFINITY; MOVES],
        [f32::INFINITY; MOVES],
        true,
    );
    let from = (ctx.m.a as i64 + dx) as usize;
    if ctx.m.max_to_end <= from {
        return (row_c, row_r, true);
    }
    let longest = ctx.m.max_to_end - from;
    let mut moved = ctx.start;
    if let Some(there) = car_at(frames, from, p) {
        moved.internals = there.internals;
    }
    let Some(moved_seed) = Scratch::prepare_seed(frames, &moved, from) else {
        return (row_c, row_r, true);
    };
    let edge_info = (dx != 0)
        .then(|| first_edge(frames, p, from, ctx.m.b.min(ctx.m.max_to_end)))
        .flatten()
        .and_then(|(row, edge)| {
            let at = row - from;
            let rp = row
                .checked_sub(ctx.m.a)
                .filter(|&pl| pl != at && pl < longest);
            let bf = ((ctx.m.is_poor || rp.is_some()) && from > 0)
                .then(|| car_at(frames, from - 1, p))
                .flatten()?
                .controls;
            Some((at, edge, bf, rp))
        });
    let will_eval =
        edge_info.is_some_and(|(_, _, _, rp)| (ctx.m.is_poor && need_non_rigid) || rp.is_some());
    #[cfg(test)]
    {
        ws.dp_rows_rolled += 1;
    }
    let scratch = &mut ws.scratches[p];
    let ok = if will_eval {
        debug_assert!(dx != 0);
        let has = read_controls_into(frames, p, from, from + longest, &mut roll.tape);
        if has {
            scratch.roll_prefix::<true>(moved_seed, &roll.tape, &mut roll.states);
        }
        has
    } else if dx != 0 {
        scratch.roll_seed_into::<true>(frames, p, moved_seed, from, longest, &mut roll.states)
    } else {
        scratch.roll_seed_into::<false>(frames, p, moved_seed, from, longest, &mut roll.states)
    };
    if !ok {
        return (row_c, row_r, true);
    }
    let max_rigid_err = (ctx.orig_e * 1.15 + 4.0).max(6.0);
    let (mut best_base, mut best_cap) = ([f32::INFINITY; MOVES], [f32::INFINITY; MOVES]);
    let y_to = |y: usize| {
        let to = (ctx.m.b as i64 + y as i64 - REACH) as usize;
        (!(ctx.m.fixed_n1 && y as i64 != REACH) && to > from && to <= ctx.m.max_to_end)
            .then_some(to)
    };
    let mut record = |states: &[CarState], same_pen: f32, diff_pen: f32| {
        for y in ctx.wb.x_lo..=ctx.wb.x_hi {
            let Some(to) = y_to(y) else {
                continue;
            };
            let (dy, arrived) = (y as i64 - REACH, &states[to - from - 1]);
            if (dx == 0 && dy == 0) || ctx.there_jumps[y] == Some(jump_flags(arrived)) {
                let raw = update_error(arrived, &ctx.target);
                let pen = if dy == dx { same_pen } else { diff_pen };
                let c = robust_cost(raw, ctx.knee);
                let cand = if pen == 0.0 { c } else { c + pen };
                best_base[y] = best_base[y].min(cand);
                if (dx == 0 && dy == 0) || raw <= max_rigid_err {
                    best_cap[y] = best_cap[y].min(cand);
                }
            }
        }
    };
    record(&roll.states, 0.0, 0.0);
    if let Some((at, edge, before, rp)) = edge_info {
        row_complete = will_eval && (!ctx.m.is_poor || need_non_rigid);
        if will_eval {
            let pw = robust_cost(PRESS_WORTH, ctx.knee);
            try_edge_places::<true>(
                scratch,
                moved_seed,
                (edge, at, rp, ctx.m.is_poor && need_non_rigid),
                (before, ctx.target.controls),
                roll,
                |place, st| record(st, if Some(place) == rp { 0.05 } else { pw }, pw),
            );
        }
    }
    for y in ctx.wb.x_lo..=ctx.wb.x_hi {
        let Some(to) = y_to(y) else {
            continue;
        };
        let dy = y as i64 - REACH;
        let mp =
            PRICE_STEP * (dy - dx).unsigned_abs() as f32 + PRICE_SHIFT * dy.unsigned_abs() as f32;
        if best_base[y].is_finite() {
            row_c[y] = best_base[y] + mp;
        }
        if (dx == 0 && dy == 0) || interval_clear(frames, p, from, to, ctx.flags) {
            let rok = dx == dy
                && dx != 0
                && ctx.m.rigid_ok_ab
                && rigid_interval_ok(
                    frames,
                    p,
                    ctx.m.a,
                    ctx.m.b,
                    from,
                    to,
                    &ctx.start,
                    &ctx.target,
                );
            let re = if rok { ctx.rigid_cost_ab } else { None }.unwrap_or(f32::INFINITY);
            let lr = best_cap[y].min(re);
            if lr.is_finite() {
                row_r[y] = lr + mp;
            }
        }
    }
    (row_c, row_r, row_complete)
}

fn active_seg_end(frames: &[Frame], p: usize, start: usize, seg: Option<u32>) -> usize {
    let mut r = start;
    while r + 1 < frames.len()
        && frames[r + 1].segment == seg
        && frames[r + 1].sim_tick == frames[r].sim_tick + 1
        && frames[r + 1].state.car_status.get(p) == Some(&CarStatus::Active)
        && car_at(frames, r + 1, p).is_some_and(|c| !c.internals.is_demoed)
    {
        r += 1;
    }
    r
}

fn run_dp_window(
    frames: &[Frame],
    p: usize,
    ws: &mut Workspace,
    dp: &mut DpScratch,
    b: &mut WorkBufs,
    win: (usize, usize, bool, usize),
) -> usize {
    let (w_first, w_end, win_free_end, seg_end) = win;
    let max_plain = (w_first..=w_end)
        .filter_map(|j| b.plain_costs[j - 1])
        .fold(0.0f32, |m, c| {
            if c.is_finite() {
                m.max(c)
            } else {
                f32::INFINITY
            }
        });
    let active_reach = if max_plain <= ADAPTIVE_REACH_ERR {
        ADAPTIVE_REACH
    } else {
        REACH
    };
    let reach_u = active_reach as usize;
    let (x_lo, x_hi) = (
        (REACH - active_reach) as usize,
        (REACH + active_reach) as usize,
    );
    let active_x_mask = ((1u16 << (2 * active_reach + 1)) - 1) << x_lo;
    let (zero, last, n_nodes) = (REACH as usize, w_end - w_first + 1, w_end - w_first + 2);
    let fixed = |n: usize| n == 0 || (n == last && !win_free_end);
    let poor = |idx: usize| {
        b.plain_costs
            .get(idx)
            .copied()
            .flatten()
            .is_some_and(|c| c > JOINT_WORTH)
    };
    let load_meta = |ws: &Workspace, n: usize| {
        let u_n = w_first - 1 + n;
        let (a, b_idx) = (b.updates_buf[u_n], b.updates_buf[u_n + 1]);
        let max_to_end = if n + 1 < last {
            b_idx + reach_u
        } else if win_free_end {
            (b_idx + reach_u).min(seg_end)
        } else {
            b_idx
        };
        let m = EdgeMeta {
            u_n,
            a,
            b: b_idx,
            fixed_n: fixed(n),
            fixed_n1: fixed(n + 1),
            max_to_end,
            is_poor: poor(u_n) || (u_n > 0 && poor(u_n - 1)),
            rigid_ok_ab: b.plain_rigid_ok[u_n],
        };
        let ver = ws.max_ver_all(
            a.saturating_sub(reach_u + 1),
            max_to_end.min(frames.len() - 1),
        );
        (
            m,
            DpEdgeEntry::load_or_init(&ws.dp_edges[p], m, active_reach, ver),
        )
    };

    reset_vec(&mut dp.active, last, false);
    if last > 0 {
        (dp.active[0], dp.active[last - 1]) = (true, true);
    }
    for m in 0..last {
        if b.plain_costs[w_first - 1 + m].is_some_and(|c| c > WORTH) {
            dp.active[m.saturating_sub(RIGID_BRIDGE_PAD)..=(m + RIGID_BRIDGE_PAD).min(last - 1)]
                .fill(true);
        }
    }
    dp.plain_robust.clear();
    dp.plain_robust.extend((0..last).map(|n| {
        let u = w_first - 1 + n;
        let sa = car_at(frames, b.updates_buf[u], p).expect("car");
        let sb = car_at(frames, b.updates_buf[u + 1], p).expect("car");
        robust_cost(b.plain_costs[u].expect("free chain"), jump_knee(sa, sb))
    }));
    let as_converted = dp.plain_robust.iter().fold(0.0f32, |acc, &rc| acc + rc);
    let budget = as_converted - robust_cost(WORTH, ROBUST_KNEE);
    let prune = budget + 0.5;
    let wb = DpBounds {
        reach_u,
        x_lo,
        x_hi,
        free_end: win_free_end,
        prune,
    };

    reset_vec(&mut dp.edge_phys_min, last, 0.0);
    if last >= 3 && budget.is_finite() {
        for n in 0..last {
            let (m, mut entry) = load_meta(ws, n);
            let need_mask = if n == 0 { 1u16 << zero } else { active_x_mask };
            if (entry.computed_mask & need_mask) == need_mask {
                dp.edge_phys_min[n] = if n == 0 {
                    entry.phys_min_range(zero, zero, wb)
                } else {
                    entry.phys_min
                };
                continue;
            }
            if dp.plain_robust[n] <= 1.5 {
                continue;
            }
            let ctx = EdgeCtx::new(frames, p, m, b.plain_costs[m.u_n], wb);
            let (xs, xe) = if n == 0 { (zero, zero) } else { (x_lo, x_hi) };
            for x in xs..=xe {
                let bit = 1u16 << x;
                if (entry.computed_mask & bit) == 0 {
                    let row = eval_dp_row(frames, p, ws, &mut b.roll, &ctx, x, true);
                    (entry.costs[x], entry.rigid_costs[x]) = (row.0, row.1);
                    entry.computed_mask |= bit;
                }
            }
            let pm = entry.phys_min_range(xs, xe, wb);
            if n > 0 {
                entry.phys_min = pm;
            }
            dp.edge_phys_min[n] = pm;
            ws.dp_edges[p].insert((m.a, m.b), entry);
        }
    }
    reset_vec(&mut dp.suffix_phys_min, n_nodes, 0.0);
    for n in (0..last).rev() {
        dp.suffix_phys_min[n] = dp.suffix_phys_min[n + 1] + dp.edge_phys_min[n];
    }
    if prune.is_finite() && dp.suffix_phys_min[0] >= prune + 1e-4 {
        return (0..(w_end - w_first))
            .filter(|&k| dp.active[k] || dp.active[k + 1])
            .count();
    }

    dp.reset_tables(n_nodes, zero);
    let min_nz = if !win_free_end {
        2.0 * PRICE_STEP + PRICE_SHIFT
    } else {
        PRICE_STEP + PRICE_SHIFT
    };
    for n in 0..last {
        let (m, mut entry) = load_meta(ws, n);
        let can_clean = !dp.active[n]
            && b.plain_costs[m.u_n].unwrap_or(f32::INFINITY) <= RIGID_CLEAN_ERR
            && m.rigid_ok_ab;
        let row_mask = if can_clean {
            let Some(fb) = dp.try_clean_rigid(frames, p, n, m, wb) else {
                continue;
            };
            dp.active[n] = true;
            fb
        } else {
            dp.active[n] = true;
            active_x_mask
        };
        let ctx = EdgeCtx::new(frames, p, m, b.plain_costs[m.u_n], wb);
        let mut entry_dirty = false;
        for x in x_lo..=x_hi {
            let (bit, dx) = (1u16 << x, x as i64 - REACH);
            if (row_mask & bit) == 0 || (m.fixed_n && dx != 0) {
                continue;
            }
            let Some((cur_b, cur_r, cur_best, step_lb)) = dp.row_live(n, x, wb) else {
                continue;
            };
            let (rc, rr) = if (entry.computed_mask & bit) != 0 {
                (entry.costs[x], entry.rigid_costs[x])
            } else if dx == 0
                && (m.fixed_n1
                    || (prune.is_finite()
                        && cur_best + dp.suffix_phys_min[n + 1] + min_nz >= prune + 1e-4))
            {
                let pr = dp.plain_robust[n];
                dp.relax_pair(n, zero, zero, cur_b + pr, cur_r + pr);
                continue;
            } else {
                let nr = !prune.is_finite()
                    || cur_best
                        + dp.suffix_phys_min[n + 1]
                        + step_lb
                        + robust_cost(PRESS_WORTH, ctx.knee)
                        < prune + 1e-4;
                let (rc, rr, complete) = eval_dp_row(frames, p, ws, &mut b.roll, &ctx, x, nr);
                if complete {
                    (entry.costs[x], entry.rigid_costs[x], entry_dirty) = (rc, rr, true);
                    entry.computed_mask |= bit;
                }
                (rc, rr)
            };
            for y in x_lo..=x_hi {
                dp.relax_pair(n, x, y, cur_b + rc[y], cur_r + rr[y]);
            }
        }
        if entry_dirty {
            if (entry.computed_mask & active_x_mask) == active_x_mask {
                entry.phys_min = entry.phys_min_range(x_lo, x_hi, wb);
            }
            ws.dp_edges[p].insert((m.a, m.b), entry);
        }
    }

    let best_end = |row: &[f32; MOVES]| {
        if !win_free_end {
            zero
        } else {
            (x_lo..=x_hi)
                .min_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap_or(zero)
        }
    };
    let (base_y, rigid_y) = (best_end(&dp.best[last]), best_end(&dp.best_r[last]));
    let (base_score, rigid_score) = (dp.best[last][base_y], dp.best_r[last][rigid_y]);
    let use_rigid =
        rigid_score.is_finite() && rigid_score < budget && rigid_score < base_score - 0.5;
    if use_rigid || (base_score.is_finite() && base_score < budget) {
        let (mut y, back) = if use_rigid {
            (rigid_y, &dp.back_r)
        } else {
            (base_y, &dp.back)
        };
        for n in (1..=last).rev() {
            let u_idx = w_first - 1 + n;
            (b.moves_buf[u_idx], b.used_reach_buf[u_idx]) = (y as i64 - REACH, active_reach);
            b.rigid_chain_buf[u_idx] |= use_rigid;
            y = back[n][y];
        }
        b.rigid_chain_buf[w_first - 1] |= use_rigid;
    }
    (0..(w_end - w_first))
        .filter(|&k| dp.active[k] || dp.active[k + 1])
        .count()
}

pub(crate) fn place_updates(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    seen: &mut Seen,
    ws: &mut Workspace,
) -> Refined {
    #[cfg(test)]
    {
        ws.dp_rows_rolled = 0;
    }
    let (mut done, mut b, mut dp) = (
        Refined::default(),
        std::mem::take(&mut ws.bufs),
        DpScratch::default(),
    );
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut b.updates_buf);
        done.updates += b.updates_buf.len();
        if b.updates_buf.len() < 3 {
            continue;
        }
        marks_into(frames, p, &mut b.marks_buf);
        let first_run = seen.get(p).is_none_or(Vec::is_empty);
        b.plain_costs.clear();
        b.plain_rigid_ok.clear();
        for (idx, pair) in b.updates_buf.windows(2).enumerate() {
            let (ua, ub, seg) = (pair[0], pair[1], frames[pair[0]].segment);
            let (mut cost, mut rigid_ok_ab, len) = (None, false, pair[1] - pair[0]);
            let m = |o: usize| {
                if frames[b.updates_buf[o]].segment == seg {
                    REACH as usize
                } else {
                    0
                }
            };
            let left_m = if idx == 0 { 0 } else { m(idx - 1) };
            let right_m = if idx + 2 == b.updates_buf.len() {
                0
            } else {
                m(idx + 2)
            };
            let span = (ua.saturating_sub(AGAIN), ub + AGAIN);
            if (first_run || changed(seen.get(p), &b.marks_buf, span.0, span.1))
                && alone_margins(frames, p, ua, ub, UPDATES, left_m, right_m)
                && let Some((start, target)) = car_at(frames, ua, p).zip(car_at(frames, ub, p))
                && let Some(seed) = Scratch::prepare_seed(frames, start, ua)
                && ws.scratches[p].roll_seed_into::<false>(
                    frames,
                    p,
                    seed,
                    ua,
                    len,
                    &mut b.roll.states,
                )
            {
                let near_ball = min_ball_dist(frames, p, ua, ub) < BALL_GUARD_DIST;
                let same = if len >= 2 {
                    let (before, row) = (
                        &b.roll.states[len - 2],
                        car_at(frames, ub - 1, p).expect("alone"),
                    );
                    (before.phys.pos - Vec3A::from(row.body.position)).length() < SAME
                        && jump_flags(before) == car_jumps(row)
                } else {
                    !near_ball
                };
                if same {
                    let end = &b.roll.states[len - 1];
                    cost = Some(update_error(end, target));
                    rigid_ok_ab = !near_ball
                        && jump_flags(end) == car_jumps(target)
                        && flip_dir_ok(end, target);
                }
            }
            b.plain_costs.push(cost);
            b.plain_rigid_ok.push(rigid_ok_ab);
        }
        b.free_buf.clear();
        b.free_buf.extend((0..b.updates_buf.len()).map(|idx| {
            idx > 0
                && idx + 1 < b.updates_buf.len()
                && b.plain_costs[idx - 1].is_some()
                && b.plain_costs[idx].is_some()
        }));
        done.movable += b.free_buf.iter().filter(|f| **f).count();
        reset_vec(&mut b.moves_buf, b.updates_buf.len(), 0);
        reset_vec(&mut b.rigid_chain_buf, b.updates_buf.len(), false);
        reset_vec(&mut b.used_reach_buf, b.updates_buf.len(), REACH);
        let (frames_ref, mut i): (&[Frame], usize) = (frames, 0);
        while i < b.updates_buf.len() {
            if !b.free_buf[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < b.updates_buf.len() && b.free_buf[i] {
                i += 1;
            }
            if !(first..=i).any(|j| b.plain_costs[j - 1].is_some_and(|c| c > WORTH)) {
                continue;
            }
            let end_upd = b.updates_buf[i];
            let end_seg = frames_ref[end_upd].segment;
            let seg_end = if end_seg.is_some() {
                active_seg_end(frames_ref, p, end_upd, end_seg)
            } else {
                end_upd
            };
            let no_next =
                i + 1 == b.updates_buf.len() || frames_ref[b.updates_buf[i + 1]].segment != end_seg;
            let free_end = end_seg.is_some()
                && no_next
                && (end_upd..=seg_end)
                    .all(|r| row_clear(&frames_ref[r], p, BALL_GUARD_DIST, FAR_CAR));
            let args = (first, i, free_end, seg_end);
            done.searched += run_dp_window(frames_ref, p, ws, &mut dp, &mut b, args);
        }
        let gen_before_rw = ws.ver_gen();
        if b.moves_buf.iter().any(|m| *m != 0) {
            rewrite(frames, p, ws, &mut b);
            done.moved += b.moves_buf.iter().filter(|m| **m != 0).count();
        }
        let rewrote = ws.ver_gen() != gen_before_rw;
        let air_gen = ws.ver_gen();
        if rewrote {
            update_rows_into(frames, p, &mut b.updated_buf);
            set_slice(&mut b.marks_after_buf, &b.marks_buf);
            refresh_marks_from_ver(frames, p, ws, gen_before_rw, &mut b.marks_after_buf);
        }
        let upd = if rewrote {
            &b.updated_buf
        } else {
            &b.updates_buf
        };
        let mrk = if rewrote {
            &b.marks_after_buf
        } else {
            &b.marks_buf
        };
        re_solve_air_player(frames, p, ws, upd, seen.get(p), mrk, first_run);
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        if !rewrote && ws.ver_gen() == air_gen {
            set_slice(&mut seen[p], &b.marks_buf);
        } else {
            if !rewrote {
                set_slice(&mut b.marks_after_buf, &b.marks_buf);
            }
            refresh_marks_from_ver(frames, p, ws, air_gen, &mut b.marks_after_buf);
            set_slice(&mut seen[p], &b.marks_after_buf);
        }
        for (k, &m) in b.moves_buf.iter().enumerate() {
            if m != 0
                && m.abs() == b.used_reach_buf[k]
                && let Some(slot) = seen[p].get_mut((b.updates_buf[k] as i64 + m) as usize)
            {
                *slot ^= 0xff;
            }
        }
    }
    ws.bufs = b;
    done
}

fn best_joint_interval_cost(
    frames: &[Frame],
    p: usize,
    scratch: &mut Scratch,
    b: &mut WorkBufs,
    cars: &[Car],
    cand: (usize, Car, usize, usize, f32, f32),
) -> f32 {
    let (idx, istart, from, to, knee, base_cost) = cand;
    let (ua, ub, eq_move) = (
        b.updates_buf[idx],
        b.updates_buf[idx + 1],
        b.moves_buf[idx + 1] == b.moves_buf[idx],
    );
    let Some(((row, edge), before, seed)) = (|| {
        let e = first_edge(frames, p, from, ub)?;
        let bf = from
            .checked_sub(1)
            .and_then(|r| car_at(frames, r, p))?
            .controls;
        let sd = Scratch::prepare_seed(frames, &istart, from)?;
        Some((e, bf, sd))
    })() else {
        return base_cost;
    };
    let (span, at) = (to - from, row - from);
    let max_len = span
        .max(ub.saturating_sub(from))
        .max(row.saturating_sub(ua) + 1);
    let is_poor = b.plain_costs[idx].is_some_and(|c| c > JOINT_WORTH)
        || (idx > 0 && b.plain_costs[idx - 1].is_some_and(|c| c > JOINT_WORTH));
    let rigid_place = row.checked_sub(ua).filter(|&pl| pl != at && pl < max_len);
    if (!is_poor && rigid_place.is_none())
        || !read_controls_into(frames, p, from, from + max_len, &mut b.roll.tape)
    {
        return base_cost;
    }
    scratch.roll_prefix::<false>(seed, &b.roll.tape, &mut b.roll.rolled);
    let (target_i, want_jumps) = (&cars[idx + 1], car_at(frames, to, p).map(car_jumps));
    let (mut best_c, pw) = (base_cost, robust_cost(PRESS_WORTH, knee));
    try_edge_places::<false>(
        scratch,
        seed,
        (edge, at, rigid_place, is_poor),
        (before, target_i.controls),
        &mut b.roll,
        |place, states| {
            let arrived = &states[span - 1];
            if want_jumps == Some(jump_flags(arrived)) {
                let pen = if Some(place) == rigid_place && eq_move {
                    0.05
                } else {
                    pw
                };
                best_c = best_c.min(robust_cost(update_error(arrived, target_i), knee) + pen);
            }
        },
    );
    best_c
}

fn try_rigid_rewrite(
    frames: &[Frame],
    p: usize,
    scratch: &mut Scratch,
    otape: &[Controls],
    span: (usize, usize, usize, usize),
    cars: (&Car, &Car, &Car),
    base_states: Option<&[CarState]>,
) -> Option<(Vec<CarState>, Option<Vec<f32>>)> {
    let ((upd_a, upd_b, from, to), (start, orig_a, target_i)) = (span, cars);
    if otape.len() != to - from
        || car_jumps(start) != car_jumps(orig_a)
        || min_ball_dist(frames, p, upd_a, upd_b) < BALL_GUARD_DIST
        || !rigid_interval_ok(frames, p, upd_a, upd_b, from, to, orig_a, target_i)
    {
        return None;
    }
    let rigid_seed = Scratch::prepare_seed(frames, start, from)?;
    let mut rigid_states = Vec::with_capacity(otape.len());
    scratch.roll_pin::<false>(rigid_seed, otape, &mut rigid_states);
    let (want_jumps, rigid_end) = (car_jumps(target_i), &rigid_states[to - from - 1]);
    let better = jump_flags(rigid_end) == want_jumps
        && flip_dir_ok(rigid_end, target_i)
        && base_states.is_none_or(|bs| {
            let be = &bs[to - from - 1];
            jump_flags(be) != want_jumps
                || !flip_dir_ok(be, target_i)
                || update_error(rigid_end, target_i) < update_error(be, target_i) - 1e-4
        });
    if !better {
        return None;
    }
    let boost_ch = (0..otape.len())
        .any(|k| car_at(frames, from + k, p).is_some_and(|fc| fc.controls.boost != otape[k].boost));
    let bs = boost_ch.then(|| {
        rigid_states[..to - from - 1]
            .iter()
            .map(|s| s.boost)
            .collect()
    });
    Some((rigid_states, bs))
}

fn rewrite(frames: &mut [Frame], p: usize, ws: &mut Workspace, b: &mut WorkBufs) {
    let cars: Vec<Car> = b
        .updates_buf
        .iter()
        .map(|&r| *car_at(frames, r, p).expect("car"))
        .collect();
    let orig_tapes: Vec<Option<Vec<Controls>>> = b
        .updates_buf
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let (ua, ub, m) = (w[0], w[1], b.moves_buf[i]);
            let ok = b.rigid_chain_buf[i]
                && b.rigid_chain_buf[i + 1]
                && m != 0
                && m == b.moves_buf[i + 1]
                && frames[ua].segment.is_some()
                && frames[ua].segment == frames[ub].segment
                && ub > ua
                && ub - ua <= LONGEST;
            ok.then(|| {
                (ua..ub)
                    .map(|r| car_at(frames, r, p).map(|c| c.controls))
                    .collect()
            })
            .flatten()
        })
        .collect();
    let lates: Vec<u32> = b
        .updates_buf
        .iter()
        .map(|&r| u32::from(!on_time(frames, p, r)))
        .collect();
    let ticks: Vec<Option<u32>> = b
        .updates_buf
        .iter()
        .map(|&r| frames[r].updates.car_update_tick.get(p).copied().flatten())
        .collect();

    let mut first = 0;
    while first + 1 < b.updates_buf.len() {
        if b.moves_buf[first + 1] == 0 {
            first += 1;
            continue;
        }
        let seg = frames[b.updates_buf[first]].segment;
        let mut last = first + 1;
        while last + 1 < b.updates_buf.len()
            && b.moves_buf[last] != 0
            && frames[b.updates_buf[last + 1]].segment == seg
        {
            last += 1;
        }
        let tail_moved = b.moves_buf[last] != 0;
        let (mut rows, mut control_writes, mut joint_cands) = (Vec::new(), Vec::new(), Vec::new());
        let (mut start, mut whole, mut orig_total, mut exact_total, mut has_orig) =
            (cars[first], true, 0.0f32, 0.0f32, true);
        for i in first..last {
            let from = (b.updates_buf[i] as i64 + b.moves_buf[i]) as usize;
            let to = (b.updates_buf[i + 1] as i64 + b.moves_buf[i + 1]) as usize;
            let mut chosen = ws.scratches[p].roll(frames, p, &start, from, to - from);
            let mut tape_opt = None;
            if let Some(ref ot) = orig_tapes[i]
                && let Some((rs, bs)) = try_rigid_rewrite(
                    frames,
                    p,
                    &mut ws.scratches[p],
                    ot,
                    (b.updates_buf[i], b.updates_buf[i + 1], from, to),
                    (&start, &cars[i], &cars[i + 1]),
                    chosen.as_deref(),
                )
            {
                (chosen, tape_opt) = (Some(rs), Some((ot.clone(), bs)));
            }
            let Some(states) = chosen else {
                whole = false;
                break;
            };
            let rigid = tape_opt.is_some();
            if let Some((tape, boosts)) = tape_opt {
                control_writes.push((from, tape, boosts));
            }
            for (k, s) in states[..to - from - 1].iter().enumerate() {
                rows.push((from + k + 1, crate::convert::car(s)));
            }
            let (end_st, knee) = (&states[to - from - 1], jump_knee(&cars[i], &cars[i + 1]));
            match b.plain_costs[i] {
                Some(pe) => orig_total += robust_cost(pe, knee),
                None => has_orig = false,
            }
            let pen = PRICE_STEP * (b.moves_buf[i + 1] - b.moves_buf[i]).unsigned_abs() as f32
                + PRICE_SHIFT * b.moves_buf[i + 1].unsigned_abs() as f32;
            let icost = robust_cost(update_error(end_st, &cars[i + 1]), knee);
            exact_total += icost + pen;
            if b.moves_buf[i] != 0
                && !rigid
                && first_edge(frames, p, from, b.updates_buf[i + 1]).is_some()
            {
                joint_cands.push((i, start, from, to, knee, icost));
            }
            let mut second = crate::convert::car(end_st);
            (second.body, second.boost) = (cars[i + 1].body, cars[i + 1].boost);
            whole = flip_dir_ok(end_st, &cars[i + 1])
                && (i + 1 < last || tail_moved || car_jumps(&second) == car_jumps(&cars[last]));
            rows.push((to, second));
            start = second;
            if !whole {
                break;
            }
        }
        if whole && has_orig && orig_total.is_finite() && exact_total >= orig_total {
            let adj = if exact_total.is_finite() && !joint_cands.is_empty() {
                let s = &mut ws.scratches[p];
                joint_cands.into_iter().fold(exact_total, |acc, c| {
                    acc - (c.5 - best_joint_interval_cost(frames, p, s, b, &cars, c))
                })
            } else {
                f32::INFINITY
            };
            whole = adj.is_finite() && adj < orig_total;
        }
        if whole && tail_moved {
            let from = (b.updates_buf[last] as i64 + b.moves_buf[last]) as usize;
            let seg_end = active_seg_end(frames, p, b.updates_buf[last].max(from), seg);
            if seg_end > from {
                whole = ws.scratches[p]
                    .roll(frames, p, &start, from, seg_end - from)
                    .is_some_and(|st| {
                        for (k, s) in st.iter().enumerate() {
                            rows.push((from + k + 1, crate::convert::car(s)));
                        }
                        true
                    });
            }
        }
        if whole {
            let (mut min_r, mut max_r) = (usize::MAX, 0usize);
            for (row, new) in rows {
                if let Some(Some(car)) = frames[row].state.cars.get_mut(p) {
                    (car.body, car.internals) = (new.body, new.internals);
                    (min_r, max_r) = (min_r.min(row), max_r.max(row));
                }
            }
            for (from, tape, boosts) in control_writes {
                write_controls(frames, p, from, &tape);
                if !tape.is_empty() {
                    (min_r, max_r) = (min_r.min(from), max_r.max(from + tape.len()));
                }
                for (step, &bv) in boosts.iter().flatten().enumerate() {
                    let row = from + step + 1;
                    if let Some(Some(car)) = frames[row].state.cars.get_mut(p) {
                        car.boost = bv;
                        (min_r, max_r) = (min_r.min(row), max_r.max(row));
                    }
                }
            }
            if min_r <= max_r {
                ws.touch(p, min_r, max_r);
            }
        } else {
            b.moves_buf[first + 1..if tail_moved { last + 1 } else { last }].fill(0);
        }
        first = if tail_moved { last + 1 } else { last };
    }

    let (updates, moves) = (&b.updates_buf, &b.moves_buf);
    let placed = |i: usize| (updates[i] as i64 + moves[i]) as usize;
    for i in 0..updates.len() {
        if moves[i] == 0 {
            continue;
        }
        let seg = frames[updates[i]].segment;
        let has_next = i + 1 < updates.len() && frames[updates[i + 1]].segment == seg;
        let hi = if has_next {
            placed(i + 1).max(updates[i + 1])
        } else {
            let mut r = updates[i].max(placed(i));
            while r + 1 < frames.len()
                && frames[r + 1].segment == seg
                && frames[r + 1].sim_tick == frames[r].sim_tick + 1
            {
                r += 1;
            }
            r + 1
        };
        let lo = placed(i).min(updates[i]);
        for row in lo..hi {
            let owner = if row < placed(i) {
                i - 1
            } else if has_next && row >= placed(i + 1) {
                i + 1
            } else {
                i
            };
            let tick = if moves[owner] == 0 {
                ticks[owner]
            } else {
                Some(
                    frames[placed(owner)]
                        .replay_tick
                        .saturating_sub(lates[owner]),
                )
            };
            if car_at(frames, row, p).is_some() {
                set_update(&mut frames[row], p, tick, row == placed(owner));
            }
        }
        if lo < hi {
            ws.touch(p, lo, hi - 1);
        }
    }
}

fn set_update(frame: &mut Frame, p: usize, update_tick: Option<u32>, updated: bool) {
    let since = update_tick.map(|tick| frame.replay_tick.saturating_sub(tick));
    if let Some(slot) = frame.updates.car_update_tick.get_mut(p) {
        *slot = update_tick;
    }
    if let Some(slot) = frame.updates.car_ticks_since_update.get_mut(p) {
        *slot = since;
    }
    if let (Some(slot), Some(since)) = (frame.updates.car_seconds_since_update.get_mut(p), since)
        && slot.is_some()
    {
        *slot = Some(since as f32 / 120.0);
    }
    if let Some(slot) = frame.updates.car_updated.get_mut(p)
        && slot.is_some()
    {
        *slot = Some(updated);
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Changes {
    pub searched: usize,
    pub moved: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Throttle,
    Steer,
    Drive,
    Handbrake,
    Boost,
}

impl Channel {
    fn same(self, a: &Controls, b: &Controls) -> bool {
        match self {
            Self::Throttle => {
                let d = (a.throttle - b.throttle).abs();
                d <= 1e-4
                    || (a.throttle * b.throttle > 0.0
                        && a.throttle.abs() >= 0.05
                        && b.throttle.abs() >= 0.05
                        && d <= ANALOG_EDGE_EPS)
            }
            Self::Steer => (a.steer - b.steer).abs() <= ANALOG_EDGE_EPS,
            Self::Drive => Self::Throttle.same(a, b) && Self::Steer.same(a, b),
            Self::Handbrake => a.handbrake == b.handbrake,
            Self::Boost => a.boost == b.boost,
        }
    }

    fn apply(self, d: &mut Controls, s: &Controls) {
        match self {
            Self::Throttle => d.throttle = s.throttle,
            Self::Steer => d.steer = s.steer,
            Self::Drive => (d.throttle, d.steer) = (s.throttle, s.steer),
            Self::Handbrake => d.handbrake = s.handbrake,
            Self::Boost => d.boost = s.boost,
        }
    }
}

#[inline]
fn bool_edge(t: &[Controls], adj: [Option<Controls>; 2], f: fn(&Controls) -> bool) -> bool {
    t.windows(2).any(|w| f(&w[0]) != f(&w[1]))
        || adj[0].is_some_and(|c| f(&c) != f(&t[0]))
        || adj[1].is_some_and(|c| f(&c) != f(&t[t.len() - 1]))
}

#[inline]
fn pack_driving_tape(t: &[Controls], dst: &mut [u32; LONGEST]) -> u64 {
    t.iter()
        .enumerate()
        .fold(0xcbf29ce484222325u64, |h, (k, c)| {
            let v = u32::from(quantize_axis_byte(c.throttle))
                | (u32::from(quantize_axis_byte(c.steer)) << 8)
                | (u32::from(c.handbrake) << 16)
                | (u32::from(c.boost) << 17);
            dst[k] = v;
            (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
        })
}

const PROBE_GAIN_MARGIN: f32 = 0.12;
const PROBE_MIN_GAIN: f32 = CHANGE_WORTH * 0.6;
const PROBE_BALL_SLACK: f32 = 0.25;
const WORTH_MARGIN: f32 = CHANGE_WORTH + 0.02;

struct ChangeLookahead {
    c: usize,
    target_c: Car,
    flags_c: ([bool; 3], bool, bool),
    check_boost_c: bool,
    ball_limit_c: Option<f32>,
    base_boost_err_c: f32,
    costs_2: Option<(f32, f32)>,
}

#[derive(Clone, Copy)]
enum CachedEval {
    Invalid,
    Exact(f32),
    Probe(f32),
    LowerBound(f32),
}

impl CachedEval {
    fn from_cost<const P: bool>(c: f32) -> Self {
        if !c.is_finite() {
            Self::Invalid
        } else if P {
            Self::Probe(c)
        } else {
            Self::Exact(c)
        }
    }
}

struct ChangeCtx<'a> {
    frames: &'a [Frame],
    a: usize,
    start: &'a Car,
    start_seed: SeedState,
    target: &'a Car,
    flags: ([bool; 3], bool, bool),
    check_boost: bool,
    ball_limit: Option<f32>,
    p: usize,
    len: usize,
    adj: [Option<Controls>; 2],
    any_ground: bool,
    has_boost: bool,
    has_hb: bool,
}

struct ChangeState {
    least: f32,
    pose_least: f32,
    has_kept: bool,
    la: Option<ChangeLookahead>,
    tape_bc: Vec<Controls>,
    seen: Vec<(u64, bool, [u32; LONGEST], CachedEval)>,
    best_gain: f32,
    has_best: bool,
    best_tape: Vec<Controls>,
    best_rolled: Vec<CarState>,
    rolled_buf: Vec<CarState>,
    cur_hash: u64,
    cur_q: [u32; LONGEST],
    try_q: [u32; LONGEST],
}

impl Default for ChangeState {
    fn default() -> Self {
        Self {
            least: 0.0,
            pose_least: 0.0,
            has_kept: false,
            la: None,
            tape_bc: Vec::new(),
            seen: Vec::new(),
            best_gain: 0.0,
            has_best: false,
            best_tape: Vec::new(),
            best_rolled: Vec::new(),
            rolled_buf: Vec::new(),
            cur_hash: 0,
            cur_q: [0; LONGEST],
            try_q: [0; LONGEST],
        }
    }
}

impl ChangeState {
    fn cur<'b>(&self, b: &'b WorkBufs) -> &'b [CarState] {
        if self.has_kept {
            &b.kept_buf
        } else {
            &b.plain_buf
        }
    }

    fn lm_ctx<'b>(
        &self,
        cx: &'b ChangeCtx<'_>,
        base_tape: &'b [Controls],
        cur_rolled: &'b [CarState],
    ) -> ChangeLmCtx<'b> {
        ChangeLmCtx {
            frames: cx.frames,
            a: cx.a,
            start: cx.start,
            start_seed: cx.start_seed,
            target: cx.target,
            base_tape,
            cur_rolled,
            flags: cx.flags,
            check_boost: cx.check_boost,
            cur_cost: self.least,
            ball_limit: cx.ball_limit,
        }
    }

    fn ch_bases(&self, ch: Channel) -> (bool, f32, f32) {
        let can = matches!(ch, Channel::Handbrake | Channel::Boost);
        match self.la.as_ref().and_then(|la| la.costs_2).filter(|_| can) {
            Some((l2, p2)) => (true, l2, p2),
            None => (false, self.least, self.pose_least),
        }
    }

    fn accept(&mut self, cx: &ChangeCtx<'_>, b: &mut WorkBufs, from_lm: bool) {
        let (bt, br) = if from_lm {
            (&mut b.lm_bufs.best_tape, &mut b.lm_bufs.best_rolled)
        } else {
            (&mut self.best_tape, &mut self.best_rolled)
        };
        std::mem::swap(&mut b.roll.tape, bt);
        std::mem::swap(&mut b.kept_buf, br);
        self.has_kept = true;
        let end = &b.kept_buf[cx.len - 1];
        self.least = change_error(end, cx.target, cx.check_boost);
        self.pose_least = change_error(end, cx.target, false);
    }

    fn eval_roll<const P: bool>(
        &mut self,
        cx: &ChangeCtx<'_>,
        s: &mut Scratch,
        cand: &[Controls],
        opt: (bool, bool, f32, f32),
    ) -> (CachedEval, Option<(f32, f32)>) {
        let (use_la, flip_dir, boost_lb, max_cost) = opt;
        let la = use_la.then_some(self.la.as_ref()).flatten();
        let (tot, nb) = la.map_or((cx.len, cx.ball_limit.is_some()), |l| {
            (l.c - cx.a, l.ball_limit_c.is_some())
        });
        s.roll_tape_opt::<P>(cx.start_seed, cand, tot, nb, &mut self.rolled_buf);
        let eb = &self.rolled_buf[cx.len - 1];
        let cost_b = change_error(eb, cx.target, cx.check_boost);
        let bad_end = !P
            && (car_ends(eb) != cx.flags
                || (la.is_none() && flip_dir && !flip_dir_ok(eb, cx.target)));
        if !cost_b.is_finite() || bad_end {
            return (CachedEval::Invalid, None);
        }
        let slack = if P { PROBE_BALL_SLACK } else { 0.0 };
        let Some(la) = la else {
            let bad = ball_over(s, cx.ball_limit, &cx.frames[cx.a + cx.len], slack);
            let ev = if bad {
                CachedEval::Invalid
            } else {
                CachedEval::from_cost::<P>(cost_b)
            };
            return (ev, None);
        };
        let lb = cost_b + 0.5 * boost_lb;
        if lb > max_cost + 1e-4 {
            let v = if P {
                (lb - PROBE_GAIN_MARGIN).max(0.0)
            } else {
                lb
            };
            return (CachedEval::LowerBound(v), None);
        }
        s.continue_tape::<P>(&self.tape_bc, &mut self.rolled_buf);
        let ec = &self.rolled_buf[tot - 1];
        if ball_over(s, la.ball_limit_c, &cx.frames[la.c], slack)
            || (!P && car_ends(ec) != la.flags_c)
        {
            return (CachedEval::Invalid, None);
        }
        let cost = cost_b + 0.5 * change_error(ec, &la.target_c, la.check_boost_c);
        let meta = (!P && cost.is_finite())
            .then(|| {
                let eb = &self.rolled_buf[cx.len - 1];
                let p2 = change_error(eb, cx.target, false)
                    + 0.5 * change_error(ec, &la.target_c, false);
                let be = if la.check_boost_c {
                    2.6 * (ec.boost - la.target_c.boost).abs()
                } else {
                    0.0
                };
                p2.is_finite().then_some((p2, be))
            })
            .flatten();
        self.rolled_buf.truncate(cx.len);
        (CachedEval::from_cost::<P>(cost), meta)
    }

    fn build_la(&mut self, cx: &ChangeCtx<'_>, nc: Option<usize>, t: &[Controls], s: &mut Scratch) {
        self.la = None;
        let b = cx.a + cx.len;
        let Some((c, target_c, end_bc, ball_limit_c)) = prep_lookahead_bc(
            cx.frames,
            (cx.p, cx.a, b, nc),
            false,
            cx.start_seed,
            cx.target,
            t,
            s,
            &mut self.tape_bc,
            &mut self.rolled_buf,
        ) else {
            return;
        };
        let flags_c = target_flags(&target_c);
        let (eb, ec) = (&self.rolled_buf[cx.len - 1], &self.rolled_buf[c - cx.a - 1]);
        if car_ends(ec) != flags_c {
            return;
        }
        let check_boost_c =
            no_boost_pickup(cx.frames, cx.p, b, c) && (end_bc.boost - target_c.boost).abs() < 3.0;
        let c2 = change_error(eb, cx.target, cx.check_boost)
            + 0.5 * change_error(ec, &target_c, check_boost_c);
        let p2 = change_error(eb, cx.target, false) + 0.5 * change_error(ec, &target_c, false);
        let costs_2 = (ball_limit_c.is_none_or(f32::is_finite) && c2.is_finite() && p2.is_finite())
            .then_some((c2, p2));
        let base_boost_err_c = if check_boost_c {
            2.6 * (ec.boost - target_c.boost).abs()
        } else {
            0.0
        };
        self.la = Some(ChangeLookahead {
            c,
            target_c,
            flags_c,
            check_boost_c,
            ball_limit_c,
            base_boost_err_c,
            costs_2,
        });
    }

    fn refresh_la(&mut self, cx: &ChangeCtx<'_>, s: &mut Scratch, t: &[Controls]) {
        if self.la.is_none() {
            return;
        }
        let (ev, meta) = self.eval_roll::<false>(cx, s, t, (true, false, 0.0, f32::INFINITY));
        let la = self.la.as_mut().unwrap();
        la.costs_2 = if let (CachedEval::Exact(c), Some((p2, be))) = (ev, meta) {
            la.base_boost_err_c = be;
            Some((c, p2))
        } else {
            None
        };
    }

    fn eval_cand(
        &mut self,
        cx: &ChangeCtx<'_>,
        s: &mut Scratch,
        r: &RollBufs,
        cur: Option<&[CarState]>,
        ch: Channel,
        dist: usize,
    ) {
        let dp = 0.02 * dist as f32;
        let (use_la, bv, pb) = self.ch_bases(ch);
        let max_pos = if ch == Channel::Boost {
            bv - dp
        } else {
            pb - dp
        };
        if !max_pos.is_finite() || max_pos + 1e-4 <= self.best_gain {
            return;
        }
        let max_cost = bv - self.best_gain - dp;
        let min_pg = (self.best_gain - PROBE_GAIN_MARGIN).max(PROBE_MIN_GAIN);
        let ok = |c: f32, thr: f32| {
            let g = bv - (c + dp);
            g.is_finite() && g > thr
        };
        let (mut h, mut slot, mut skip_probe) = (0u64, None, false);
        if let Some(cur) = cur {
            h = pack_driving_tape(&r.tried, &mut self.try_q);
            let axis = matches!(ch, Channel::Throttle | Channel::Steer | Channel::Drive);
            if (h == self.cur_hash && self.try_q[..cx.len] == self.cur_q[..cx.len])
                || (axis
                    && probe_has_zero_physics_effect(
                        &cx.start_seed.car,
                        cur,
                        &r.tape,
                        &r.tried,
                        0,
                        cx.len,
                    ))
            {
                return;
            }
            slot = self.seen.iter().position(|(sh, sla, sq, _)| {
                *sh == h && *sla == use_la && sq[..cx.len] == self.try_q[..cx.len]
            });
            match slot.map(|i| self.seen[i].3) {
                Some(CachedEval::Exact(c)) if ok(c, self.best_gain) => skip_probe = true,
                Some(CachedEval::Probe(pc)) if ok(pc, min_pg) => skip_probe = true,
                Some(CachedEval::LowerBound(lb)) if lb <= max_cost + 1e-4 => {}
                Some(_) => return,
                None => {}
            }
        }
        let bl = self
            .la
            .as_ref()
            .filter(|_| use_la && ch != Channel::Boost)
            .map_or(0.0, |l| l.base_boost_err_c);
        let (flip, mut ev) = (cur.is_none(), None);
        if !skip_probe {
            if first_diff_controls(&r.tape, &r.tried) >= 2
                && !s.has_prefix::<true>(&cx.start_seed, &r.tape)
            {
                s.roll_prefix::<true>(cx.start_seed, &r.tape, &mut self.rolled_buf);
            }
            let r_p = self
                .eval_roll::<true>(cx, s, &r.tried, (use_la, flip, bl, bv - min_pg - dp))
                .0;
            if !matches!(r_p, CachedEval::Probe(pc) if ok(pc, min_pg)) {
                ev = Some(r_p);
            }
        }
        let eval = ev.unwrap_or_else(|| {
            self.eval_roll::<false>(cx, s, &r.tried, (use_la, flip, bl, max_cost))
                .0
        });
        if let Some(i) = slot {
            self.seen[i].3 = eval;
        } else if cur.is_some() {
            self.seen.push((h, use_la, self.try_q, eval));
        }
        if let CachedEval::Exact(cost) = eval
            && ok(cost, self.best_gain)
        {
            (self.best_gain, self.has_best) = (bv - (cost + dp), true);
            set_slice(&mut self.best_tape, &r.tried);
            set_slice(&mut self.best_rolled, &self.rolled_buf);
        }
    }

    fn slide_eval(
        &mut self,
        cx: &ChangeCtx<'_>,
        s: &mut Scratch,
        roll: &mut RollBufs,
        cur: Option<&[CarState]>,
        ch: Channel,
    ) {
        let len = roll.tape.len();
        let reach = if matches!(ch, Channel::Handbrake | Channel::Boost) {
            6
        } else {
            CHANGE_REACH
        };
        let skip = |a: &Controls, b: &Controls| {
            ch.same(a, b)
                || (ch == Channel::Drive
                    && (Channel::Throttle.same(a, b) || Channel::Steer.same(a, b)))
        };
        let mut try_slice =
            |roll: &mut RollBufs, lo: usize, hi: usize, src: Controls, dist: usize| {
                set_slice(&mut roll.tried, &roll.tape);
                roll.tried[lo..hi]
                    .iter_mut()
                    .for_each(|row| ch.apply(row, &src));
                self.eval_cand(cx, s, roll, cur, ch, dist);
            };
        for at in 1..len {
            if !skip(&roll.tape[at], &roll.tape[at - 1]) {
                for to in at.saturating_sub(reach)..=(at + reach).min(len) {
                    if to != at {
                        let (lo, hi, s_idx) = if to > at {
                            (at, to, at - 1)
                        } else {
                            (to, at, at)
                        };
                        let src = roll.tape[s_idx];
                        try_slice(roll, lo, hi, src, hi - lo);
                    }
                }
            }
        }
        let (head, tail) = (roll.tape[0], roll.tape[len - 1]);
        if let Some(src) = cx.adj[0].filter(|src| !skip(src, &head)) {
            (1..=reach.min(len)).for_each(|to| try_slice(roll, 0, to, src, to));
        }
        if let Some(src) = cx.adj[1].filter(|src| !skip(src, &tail)) {
            (len.saturating_sub(reach)..len).for_each(|to| try_slice(roll, to, len, src, len - to));
        }
    }

    fn run_moves(&mut self, cx: &ChangeCtx<'_>, s: &mut Scratch, b: &mut WorkBufs) -> usize {
        const BPT: f32 = 100.0 / 3.0 / 120.0;
        if self.least < CHANGE_WORTH {
            return 0;
        }
        self.seen.clear();
        let mut moved = 0usize;
        let chans = [
            (Channel::Steer, cx.any_ground),
            (Channel::Throttle, true),
            (Channel::Drive, cx.any_ground),
            (Channel::Handbrake, cx.any_ground && cx.has_hb),
            (Channel::Boost, cx.has_boost),
        ];
        let can_more =
            |st: &Self| st.pose_least > WORTH_MARGIN || (cx.has_boost && st.least > WORTH_MARGIN);
        for move_iter in 0..CHANGE_MOVES {
            let can_la = self
                .la
                .as_ref()
                .and_then(|la| la.costs_2)
                .is_some_and(|(l2, p2)| {
                    (cx.has_boost && l2 > WORTH_MARGIN) || (cx.has_hb && p2 > WORTH_MARGIN)
                });
            if !can_more(self) && !can_la {
                break;
            }
            (self.best_gain, self.has_best) = (CHANGE_WORTH, false);
            self.cur_hash = pack_driving_tape(&b.roll.tape, &mut self.cur_q);
            let cur: &[CarState] = if self.has_kept {
                &b.kept_buf
            } else {
                &b.plain_buf
            };
            for (ch, en) in chans {
                let (_, bv, pv) = self.ch_bases(ch);
                if en && (if ch == Channel::Boost { bv } else { pv }) > WORTH_MARGIN - 1e-4 {
                    self.slide_eval(cx, s, &mut b.roll, Some(cur), ch);
                }
            }
            if cx.has_boost && cx.check_boost {
                let diff = cur[cx.len - 1].boost - cx.target.boost;
                let want = diff > 0.25 && b.roll.tape.iter().all(|c| !c.boost);
                if want || (diff < -0.25 && b.roll.tape.iter().all(|c| c.boost)) {
                    let w = ((diff.abs() / BPT).round() as usize).clamp(1, cx.len.min(6));
                    let step = if cx.len > 12 { 2 } else { 1 };
                    for pos in (0..=cx.len.saturating_sub(w)).step_by(step) {
                        let tail = !cx.target.controls.boost && pos + w == cx.len && w < 12;
                        if !(want && self.la.is_none() && tail) {
                            set_slice(&mut b.roll.tried, &b.roll.tape);
                            b.roll.tried[pos..pos + w]
                                .iter_mut()
                                .for_each(|r| r.boost = want);
                            self.eval_cand(cx, s, &b.roll, Some(cur), Channel::Boost, w);
                        }
                    }
                }
            }
            if !self.has_best {
                break;
            }
            self.accept(cx, b, false);
            if move_iter + 1 < CHANGE_MOVES && (can_more(self) || self.la.is_some()) {
                s.roll_prefix::<false>(cx.start_seed, &b.roll.tape, &mut self.rolled_buf);
            }
            self.refresh_la(cx, s, &b.roll.tape);
            moved += 1;
        }
        moved
    }

    fn run_lm(&mut self, cx: &ChangeCtx<'_>, s: &mut Scratch, b: &mut WorkBufs) -> usize {
        let mut moved = 0usize;
        let do_air = |st: &mut Self,
                      s: &mut Scratch,
                      b: &mut WorkBufs,
                      moved: &mut usize,
                      lo,
                      hi,
                      cb,
                      ml| {
            let cur: &[CarState] = if st.has_kept {
                &b.kept_buf
            } else {
                &b.plain_buf
            };
            let lc = st.lm_ctx(cx, &b.roll.tape, cur);
            if refine_air_span_12d(&lc, s, &mut b.lm_bufs, lo, hi, cb, ml) {
                st.accept(cx, b, true);
                *moved += 1;
            }
        };
        let (st, tg) = (&cx.start.internals, &cx.target.internals);
        if cx.any_ground {
            if !st.is_on_ground {
                let gnd = self.cur(b).iter().take_while(|r| !r.is_on_ground()).count();
                do_air(self, s, b, &mut moved, 0, (1 + gnd).min(cx.len), false, 6);
            }
            let cur: &[CarState] = if self.has_kept {
                &b.kept_buf
            } else {
                &b.plain_buf
            };
            let lc = self.lm_ctx(cx, &b.roll.tape, cur);
            if refine_ground_analog(&lc, s, &mut b.lm_bufs) {
                self.accept(cx, b, true);
                moved += 1;
                if cx.has_hb
                    && bool_edge(&b.roll.tape, cx.adj, |c| c.handbrake)
                    && (self.la.is_some() || self.pose_least > WORTH_MARGIN)
                {
                    s.roll_prefix::<false>(cx.start_seed, &b.roll.tape, &mut self.rolled_buf);
                    self.refresh_la(cx, s, &b.roll.tape);
                    if self.ch_bases(Channel::Handbrake).2 > WORTH_MARGIN {
                        (self.best_gain, self.has_best) = (CHANGE_WORTH, false);
                        self.slide_eval(cx, s, &mut b.roll, None, Channel::Handbrake);
                        if self.has_best {
                            self.accept(cx, b, false);
                            moved += 1;
                        }
                    }
                }
            }
            if st.is_on_ground
                && !tg.is_on_ground
                && let Some(k) = self.cur(b).iter().position(|r| {
                    if tg.is_flipping {
                        r.has_flipped
                    } else {
                        !r.is_on_ground()
                    }
                })
            {
                do_air(self, s, b, &mut moved, k + 1, cx.len, false, 6);
            }
        } else if !st.is_flipping
            && !tg.is_flipping
            && cx.len >= 4
            && b.roll.tape.iter().any(|c| c.boost)
        {
            let (sj, tj) = (car_jumps(cx.start), car_jumps(cx.target));
            let lo = if sj == tj {
                Some(0)
            } else if sj == [true, false, false] && tj == [true, false, true] {
                self.cur(b)
                    .iter()
                    .position(|r| r.has_double_jumped)
                    .map(|k| k + 1)
            } else {
                None
            };
            if let Some(lo) = lo {
                do_air(self, s, b, &mut moved, lo, cx.len, true, 4);
            }
        }
        moved
    }
}

pub(crate) fn place_changes(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    seen: &mut Seen,
    ws: &mut Workspace,
) -> Changes {
    let (mut done, mut b) = (Changes::default(), std::mem::take(&mut ws.bufs));
    let mut cs = ChangeState {
        rolled_buf: std::mem::take(&mut b.roll.rolled),
        ..Default::default()
    };
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut b.updates_buf);
        marks_into(frames, p, &mut b.marks_buf);
        let (p_gen, mut prev_orig) = (ws.ver_gen(), None::<(usize, Car)>);
        for i in 0..b.updates_buf.len().saturating_sub(1) {
            let (ca, cb) = (b.updates_buf[i], b.updates_buf[i + 1]);
            let prop = prev_orig
                .take()
                .filter(|(row, _)| *row == ca)
                .map(|(_, o)| o);
            let next_c = b.updates_buf.get(i + 2).copied();
            let ver = if prop.is_none() {
                let (lo, hi) = (ca.saturating_sub(CHANGE_REACH), cb + CHANGE_REACH);
                let v = (
                    next_c,
                    ws.max_ver_all(ca.saturating_sub(1), next_c.unwrap_or(cb)),
                );
                if !changed(seen.get(p), &b.marks_buf, lo, hi)
                    || ws.changes_tried[p].get(&(ca, cb)) == Some(&v)
                {
                    continue;
                }
                Some(v)
            } else {
                None
            };
            let mut ran = || -> Option<()> {
                alone(frames, p, ca, cb, CHANGES).then_some(())?;
                read_controls_into(frames, p, ca, cb, &mut b.roll.tape).then_some(())?;
                let (start, target) = (
                    *car_at(frames, ca, p).expect("alone"),
                    *car_at(frames, cb, p).expect("alone"),
                );
                let (len, last) = (cb - ca, *car_at(frames, cb - 1, p).expect("alone"));
                let far = |r: &[CarState]| {
                    (r[len - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME
                };
                if let Some(orig) = prop {
                    let os = Scratch::prepare_seed(frames, &orig, ca)?;
                    ws.scratches[p].roll_pin::<false>(os, &b.roll.tape, &mut cs.rolled_buf);
                    (!far(&cs.rolled_buf)).then_some(())?;
                }
                let start_seed = Scratch::prepare_seed(frames, &start, ca)?;
                let need_ball = min_ball_dist(frames, p, ca, cb) < BALL_GUARD_DIST;
                ws.scratches[p].roll_tape_prefix::<false>(
                    start_seed,
                    &b.roll.tape,
                    len,
                    need_ball,
                    &mut b.plain_buf,
                );
                (!(prop.is_none() && far(&b.plain_buf))).then_some(())?;
                let ball_limit =
                    need_ball.then(|| ball_error(&ws.scratches[p].ball_state(), &frames[cb]) + 1.0);
                let plain_end = &b.plain_buf[len - 1];
                let check_boost = no_boost_pickup(frames, p, ca, cb)
                    && (plain_end.boost - target.boost).abs() < 3.0;
                let flags = car_ends(plain_end);
                (flags == target_flags(&target)).then_some(())?;
                cs.least = change_error(plain_end, &target, check_boost);
                cs.pose_least = change_error(plain_end, &target, false);
                cs.has_kept = false;
                let any_ground = start.internals.is_on_ground
                    || target.internals.is_on_ground
                    || b.plain_buf.iter().any(|s| {
                        s.is_on_ground() || s.wheels_with_contact().iter().any(Option::is_some)
                    });
                let adj = [
                    ca.checked_sub(1)
                        .and_then(|r| car_at(frames, r, p))
                        .map(|c| c.controls),
                    car_at(frames, cb, p).map(|c| c.controls),
                ];
                let has_boost = start.boost > 0.0;
                let has_hb = any_ground
                    && (start.internals.handbrake_value > 0.01
                        || target.internals.handbrake_value > 0.01
                        || b.roll.tape.iter().any(|c| c.handbrake)
                        || adj.into_iter().flatten().any(|c| c.handbrake));
                let disc_edge = (has_hb && bool_edge(&b.roll.tape, adj, |c| c.handbrake))
                    || (has_boost && (check_boost || bool_edge(&b.roll.tape, adj, |c| c.boost)));
                if cs.least >= 0.16
                    && (cs.pose_least >= 0.16 || (cs.least >= CHANGE_WORTH && disc_edge))
                {
                    done.searched += 1;
                    let cx = ChangeCtx {
                        frames,
                        a: ca,
                        start: &start,
                        start_seed,
                        target: &target,
                        flags,
                        check_boost,
                        ball_limit,
                        p,
                        len,
                        adj,
                        any_ground,
                        has_boost,
                        has_hb,
                    };
                    cs.la = None;
                    if cs.least >= CHANGE_WORTH && disc_edge {
                        cs.build_la(&cx, next_c, &b.roll.tape, &mut ws.scratches[p]);
                    }
                    let scratch = &mut ws.scratches[p];
                    done.moved += cs.run_moves(&cx, scratch, &mut b);
                    done.moved += cs.run_lm(&cx, scratch, &mut b);
                }
                let rolled: &[CarState] = if cs.has_kept {
                    write_controls(frames, p, ca, &b.roll.tape);
                    &b.kept_buf
                } else if prop.is_some() && ball_limit.is_none() {
                    &b.plain_buf
                } else {
                    return None;
                };
                let end_b = &rolled[len - 1];
                let ok_at_b = flip_dir_ok(end_b, &target);
                if ok_at_b
                    && (cs.has_kept
                        || (end_b.handbrake_val - target.internals.handbrake_value).abs() > 1e-3
                        || (end_b.boosting_time - target.internals.boosting_time).abs() > 1e-3
                        || end_b.is_supersonic != target.internals.is_supersonic
                        || end_b.is_boosting != target.internals.is_boosting)
                {
                    prev_orig = Some((cb, target));
                }
                write_rows(frames, p, ca, cb, rolled, &target, ok_at_b);
                ws.touch(p, ca, cb);
                Some(())
            };
            if ran().is_none()
                && let Some(v) = ver
            {
                ws.changes_tried[p].insert((ca, cb), v);
            }
        }
        refresh_marks_from_ver(frames, p, ws, p_gen, &mut b.marks_buf);
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        set_slice(&mut seen[p], &b.marks_buf);
    }
    b.roll.rolled = cs.rolled_buf;
    ws.bufs = b;
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{
        ALL_HITBOXES, Lcg, assert_ball_bits, assert_car_bits, assert_vec_bits,
        basis_from_up_and_fwd, load_soccar_meshes,
    };
    use replicar_format::record::{Ball, Game, State, Updates};
    use replicar_format::{ClockPhase, FrameIndex, Period};

    macro_rules! v { {$x:expr,$y:expr,$z:expr} => { Vec3A::new($x, $y, $z) }; }
    macro_rules! c { {$($f:ident:$val:expr),*} => { Controls { $($f: $val,)* ..Controls::default() } }; }
    macro_rules! bl { {$p:expr,$vl:expr,$w:expr} => { mk_ball($p, $vl, $w) }; }
    macro_rules! sd { {$p:expr,$vl:expr,$w:expr,$r:expr,$b:expr} => { seed_car($p, $vl, $w, $r, $b) }; }
    macro_rules! ae { {$a:expr,$b:expr} => { assert_eq!($a, $b); }; {$a:expr,$b:expr,$($t:tt)+} => { assert_eq!($a, $b, $($t)+); }; }
    macro_rules! ok { {$e:expr} => { assert!($e); }; {$e:expr,$($t:tt)+} => { assert!($e, $($t)+); }; }
    macro_rules! ab { {$a:expr,$b:expr,$tag:expr} => { assert_ball_bits($a, $b, $tag); }; }
    macro_rules! acf { {$a:expr,$b:expr,$tag:expr} => { assert_car_bits_full($a, $b, $tag); }; }
    macro_rules! abm { {$st:expr,$ot:expr,$nt:expr,$uo:expr,$un:expr,$zm:expr,$dim:expr,$axes:expr,$ar:expr} => { air_broyden_step_mask::<6>($st, $ot, $nt, $uo, $un, $zm, $dim, $axes, $ar) }; }
    macro_rules! gbm { {$st:expr,$ot:expr,$nt:expr,$uo:expr,$un:expr,$zm:expr,$dim:expr} => { ground_broyden_step_mask::<5>($st, $ot, $nt, $uo, $un, $zm, $dim) }; }

    fn assert_car_bits_full(a: &CarState, b: &CarState, tag: &str) {
        assert_car_bits(a, b, tag);
        let cb = |x: rocketsim::CarControls| {
            [x.throttle, x.steer, x.pitch, x.yaw, x.roll].map(f32::to_bits)
        };
        ae! {cb(a.controls), cb(b.controls), "{tag} controls axes"}
        ae! {(a.controls.jump, a.controls.boost, a.controls.handbrake), (b.controls.jump, b.controls.boost, b.controls.handbrake), "{tag} controls btns"}
        ae! {a.auto_flip_torque_scale.to_bits(), b.auto_flip_torque_scale.to_bits(), "{tag} af"}
        ae! {a.bump_cooldown_victim, b.bump_cooldown_victim, "{tag} victim"}
        ae! {a.last_extra_hit_tick, b.last_extra_hit_tick, "{tag} hit_tick"}
        ae! {a.is_demoed, b.is_demoed, "{tag} demoed"}
        ae! {a.demo_respawn_timer.to_bits(), b.demo_respawn_timer.to_bits(), "{tag} respawn"}
        match (a.world_contact_normal(), b.world_contact_normal()) {
            (Some(na), Some(nb)) => assert_vec_bits(na, nb, &format!("{tag} wcn")),
            (None, None) => {}
            (x, y) => panic!("{tag} wcn mismatch: {x:?} vs {y:?}"),
        }
    }

    fn ref_arena(h: Hitbox) -> Arena {
        let mut a = Arena::new_with_config(make_scratch_arena_config());
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            a.step_tick();
        }
        a.add_car(Team::Blue, h.config());
        a
    }

    fn roll_ref<const P: bool>(
        arena: &mut Arena,
        parked: &mut bool,
        seed: SeedState,
        tape: &[Controls],
        sleep_ball: bool,
    ) -> (Vec<CarState>, Vec<BallState>) {
        let (now, mut car) = (arena.tick_count(), seed.car);
        car.last_extra_hit_tick = seed.extra_hit_age.and_then(|age| now.checked_sub(age));
        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        if sleep_ball {
            if !*parked {
                park_sleeping_ball(arena);
                *parked = true;
            }
        } else {
            arena.set_ball_state(seed.ball);
            if *parked {
                *parked = false;
                arena.refresh_car_contact_state(0);
            }
        }
        arena.seed_car_state(0, car);
        arena.refresh_car_sticky_gate(0);
        let (mut cs, mut bs) = (
            Vec::with_capacity(tape.len()),
            Vec::with_capacity(tape.len() + 1),
        );
        bs.push(*arena.get_ball_state());
        for (k, c) in tape.iter().enumerate() {
            cs.push(step_arena_car::<P>(
                arena,
                c,
                seed.sim_tick + k as u64 + 1,
                seed.car.last_extra_hit_tick,
            ));
            bs.push(*arena.get_ball_state());
        }
        (cs, bs)
    }

    fn mk_ball(pos: Vec3A, vel: Vec3A, ang_vel: Vec3A) -> BallState {
        let mut b = BallState::default();
        (b.phys.pos, b.phys.vel, b.phys.ang_vel) = (pos, vel, ang_vel);
        b
    }

    fn seed_car(pos: Vec3A, vel: Vec3A, ang: Vec3A, rot: Mat3A, ball: BallState) -> SeedState {
        let mut car = CarState::DEFAULT;
        (
            car.phys.pos,
            car.phys.vel,
            car.phys.ang_vel,
            car.phys.rot_mat,
            car.boost,
        ) = (pos, vel, ang, rot, 100.0);
        SeedState {
            car,
            ball,
            sim_tick: 100,
            extra_hit_age: None,
        }
    }

    fn rand_tape(rng: &mut Lcg, len: usize, air: bool) -> Vec<Controls> {
        (0..len)
            .map(|_| Controls {
                throttle: if air { 0.0 } else { rng.f32(-1.0, 1.0) },
                steer: if air { 0.0 } else { rng.f32(-1.0, 1.0) },
                pitch: rng.f32(-1.0, 1.0),
                yaw: rng.f32(-1.0, 1.0),
                roll: rng.f32(-1.0, 1.0),
                jump: !air && rng.bool(0.15),
                boost: rng.bool(0.3),
                handbrake: !air && rng.bool(0.2),
            })
            .collect()
    }

    fn mk_frame(i: usize, car: Car, ball: &BallState, upd: bool, last_upd: usize) -> Frame {
        let q = Quat::from_mat3a(&ball.phys.rot_mat);
        let body = Body {
            position: ball.phys.pos.into(),
            velocity: ball.phys.vel.into(),
            angular_velocity: ball.phys.ang_vel.into(),
            rotation: [q.x, q.y, q.z, q.w],
        };
        let (du, sec) = ((i - last_upd) as u32, (i - last_upd) as f32 / 120.0);
        let state = State {
            ball: Ball {
                body,
                ticks_since_kickoff: ball.tick_count_since_kickoff,
            },
            car_status: vec![CarStatus::Active],
            car_status_inferred: vec![false],
            cars: vec![Some(car)],
            ..Default::default()
        };
        let game = Game {
            period: Period::Regulation,
            clock_phase: ClockPhase::Running,
            seconds_remaining: None,
            overtime_seconds: None,
            scores: [None, None],
            events: Vec::new(),
            stat_events: Vec::new(),
            ball_contacts: Vec::new(),
            boost_pickups: Vec::new(),
        };
        let updates = Updates {
            car_updated: vec![Some(upd)],
            car_update_tick: vec![Some(last_upd as u32)],
            car_ticks_since_update: vec![Some(du)],
            car_seconds_since_update: vec![Some(sec)],
            ..Default::default()
        };
        Frame {
            frame: FrameIndex(i as u32),
            frame_row: true,
            segment: Some(0),
            replay_time: i as f32 / 120.0,
            replay_tick: i as u32,
            sim_tick: 30 + i as u64,
            state,
            game,
            updates,
            future: None,
        }
    }

    #[test]
    fn robust_cost_is_linear_below_knee_concave_above_and_rejects_non_finite() {
        let k = ROBUST_KNEE;
        for &(c, e) in &[(-1.0, 0.0), (0.0, 0.0), (0.75, 0.75), (k, k)] {
            ae! {robust_cost(c, k), e}
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            ae! {robust_cost(bad, k), f32::INFINITY}
        }
        let slope = (robust_cost(k + 1e-3, k) - robust_cost(k, k)) / 1e-3;
        ok! {(slope - 1.0).abs() < 1e-3, "slope = {slope}"}
        ok! {robust_cost(12.0, k) - robust_cost(0.05, k) > 5.0 * (robust_cost(90.0, k) - robust_cost(78.0, k))}
    }

    #[test]
    fn controls_differ_quantized_tracks_axis_quantization_bounds_and_buttons() {
        let base = vec![c! {throttle:0.5, steer:0.5, pitch:0.5, yaw:0.5, roll:0.5}; 3];
        let mut sub_q = base.clone();
        (
            sub_q[1].throttle,
            sub_q[1].steer,
            sub_q[1].yaw,
            sub_q[1].roll,
        ) = (0.505, 0.505, 0.505, 0.505);
        ok! {!controls_differ_quantized(&base, &sub_q, 0, 3)}
        let mut asym = base.clone();
        asym[1].pitch = 0.505;
        ok! {controls_differ_quantized(&base, &asym, 0, 3)}
        ok! {!controls_differ_quantized(&base, &asym, 0, 1) && !controls_differ_quantized(&base, &asym, 2, 3)}
        let (mut s, mut j, mut bo, mut hb, mut nan, mut one) = (
            base.clone(),
            base.clone(),
            base.clone(),
            base.clone(),
            base.clone(),
            base.clone(),
        );
        (
            s[1].steer,
            j[1].jump,
            bo[1].boost,
            hb[1].handbrake,
            nan[1].throttle,
            one[1].throttle,
        ) = (1.0, true, true, true, f32::NAN, 1.0);
        for c in [&s, &j, &bo, &hb, &nan] {
            ok! {controls_differ_quantized(&base, c, 0, 3)}
        }
        ok! {controls_differ_quantized(&nan, &one, 1, 2)}
    }

    #[test]
    fn broyden_step_masks_classify_air_and_ground_clamp_and_quantization() {
        let mk = |p, j| c! {pitch:p, throttle:p, steer:p, jump:j};
        let st = vec![
            mk(0.0, false),
            mk(0.0, true),
            mk(0.95, false),
            mk(0.0, false),
        ];
        let ot = st.clone();
        let (mut nt, mut nt_r, mut nt_c) = (ot.clone(), ot.clone(), ot.clone());
        (nt[0].pitch, nt_r[1].pitch, nt_c[0].pitch) = (0.001, 0.4, 0.4);
        let (z0, u0) = ([false; 6], [0.0; 6]);
        let m =
            abm! {&st, &ot, &nt, &u0, &[0.001, 0.0, 0.0, 0.0, 0.0, 0.0], &z0, 6, (0, 2, 4), true}
                .unwrap();
        ok! {m[0] && !m[3]}
        ok! {abm!{&st, &ot, &ot, &u0, &[0.0, 0.0, 0.0, 0.2, 0.0, 0.0], &z0, 6, (0, 2, 4), true}.is_none()}
        let mr =
            abm! {&st, &ot, &nt_r, &u0, &[0.2, 0.0, 0.0, 0.0, 0.0, 0.0], &z0, 6, (0, 2, 4), true}
                .unwrap();
        ok! {mr[0]}
        ok! {abm!{&st, &ot, &nt_c, &u0, &[0.4, 0.0, 0.0, 0.0, 0.0, 0.0], &[true, false, false, false, false, false], 3, (0, 1, 2), false}.is_none()}
        let gm =
            gbm! {&st, &ot, &ot, &[0.0; 5], &[0.001, 0.0, 0.0, 0.0, 0.0], &[false; 5], 5}.unwrap();
        ae! {gm, [true, false, true, false, true]}
        ok! {gbm!{&st, &ot, &ot, &[0.0; 5], &[0.0, 0.2, 0.0, 0.0, 0.0], &[false; 5], 5}.is_none()}
    }

    #[test]
    fn scratch_exact_ball_cache_matches_bullet_bit_for_bit() {
        if !load_soccar_meshes() {
            return;
        }
        let mut rng = Lcg(0xba11_cacc_0001);
        for &h in &ALL_HITBOXES {
            let bc = make_ball_cache_arena(h.config());
            let dc = bc.get_car_state(0);
            ok! {dc.is_demoed && dc.demo_respawn_timer == f32::MAX}
            let (mut scratch, mut arena, mut parked) = (Scratch::new(h), ref_arena(h), false);
            let ball = bl! {v!{-1450.,-2200.,600.}, v!{300.,-100.,50.}, v!{0.2,0.1,-0.3}};
            let rot = basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y);
            let seed = sd! {v!{-1800.,-2200.,600.}, v!{100.,200.,50.}, v!{0.3,-0.4,0.2}, rot, ball};
            let (tape, mut out) = (rand_tape(&mut rng, 20, true), Vec::new());
            let (rc, rb) = roll_ref::<false>(&mut arena, &mut parked, seed, &tape, false);
            scratch.roll_tape_prefix::<false>(seed, &tape[..10], 10, true, &mut out);
            ab! {&scratch.ball_state(), &rb[10], &format!("{h:?} cache_10")}
            scratch.roll_tape_prefix::<false>(seed, &tape, 20, true, &mut out);
            for k in 0..20 {
                acf! {&out[k], &rc[k], &format!("{h:?} exact_20[{k}]")}
            }
            ab! {&scratch.ball_state(), &rb[20], &format!("{h:?} cache_20")}
            let bc2 = scratch
                .ball_arena
                .as_ref()
                .expect("ball_arena")
                .get_car_state(0);
            ok! {bc2.is_demoed && bc2.demo_respawn_timer == f32::MAX}
            scratch.roll_tape_prefix::<true>(seed, &tape, 20, true, &mut out);
            let (rp, _) = roll_ref::<true>(&mut arena, &mut parked, seed, &tape, false);
            ab! {&scratch.ball_state(), &rb[20], &format!("{h:?} probe_ball")}
            ok! {(out[19].phys.pos - rp[19].phys.pos).length() < 1e-2, "{h:?} probe_car pos"}
            let near_b = bl! {v!{-1800.,-2060.,600.}, v!{0.,-600.,0.}, Vec3A::ZERO};
            let near_s = sd! {seed.car.phys.pos, Vec3A::ZERO, Vec3A::ZERO, rot, near_b};
            let (rc_n, rb_n) =
                roll_ref::<false>(&mut arena, &mut parked, near_s, &tape[..12], false);
            scratch.roll_tape_prefix::<false>(near_s, &tape[..12], 12, true, &mut out);
            for k in 0..12 {
                acf! {&out[k], &rc_n[k], &format!("{h:?} near[{k}]")}
            }
            ab! {&scratch.ball_state(), &rb_n[12], &format!("{h:?} near_ball")}
        }
    }

    #[test]
    fn scratch_ball_cache_matches_one_car_arena_on_multi_static_seam_bounce() {
        if !load_soccar_meshes() {
            return;
        }
        let h = Hitbox::Octane;
        let (mut scratch, mut arena, mut parked) = (Scratch::new(h), ref_arena(h), false);
        let ball = bl! {v!{-3820.,-4080.,140.}, v!{-1100.,-900.,-700.}, v!{2.0,-3.0,1.5}};
        let seed = sd! {v!{2200.,2400.,500.}, v!{-100.,100.,0.}, Vec3A::ZERO, basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y), ball};
        let tape = rand_tape(&mut Lcg(0x5ea3_b00c), 36, true);
        let (rc, rb) = roll_ref::<false>(&mut arena, &mut parked, seed, &tape, false);
        let mut out = Vec::new();
        scratch.roll_tape_prefix::<false>(seed, &tape, 36, true, &mut out);
        ab! {&scratch.ball_state(), &rb[36], "seam_ball"}
        for k in 0..36 {
            acf! {&out[k], &rc[k], &format!("seam[{k}]")}
        }
    }

    #[test]
    fn scratch_fast_mesh_promotion_and_continue_tape_match_bullet_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let (h, mut arena, mut parked) = (Hitbox::Octane, ref_arena(Hitbox::Octane), false);
        let (mut scratch, mut out) = (Scratch::new(h), Vec::new());
        let far_b = bl! {v!{-4000.,-4000.,500.}, Vec3A::ZERO, Vec3A::ZERO};
        let gnd_seed = sd! {v!{3650.,0.,17.01}, v!{1800.,0.,0.}, Vec3A::ZERO, basis_from_up_and_fwd(Vec3A::Z, Vec3A::X), far_b};
        let (g_cars, _) = roll_ref::<false>(
            &mut arena,
            &mut parked,
            gnd_seed,
            &[c! {throttle:1.}; 6],
            true,
        );
        let wall_seed = SeedState {
            car: g_cars[5],
            ball: far_b,
            sim_tick: 106,
            extra_hit_age: None,
        };
        let tape = rand_tape(&mut Lcg(0xf457_3e54), 28, false);
        let (rc, _) = roll_ref::<false>(&mut arena, &mut parked, wall_seed, &tape, true);
        let (rp, _) = roll_ref::<true>(&mut arena, &mut parked, wall_seed, &tape, true);
        scratch.roll_tape_opt::<false>(wall_seed, &tape[..14], 28, false, &mut out);
        scratch.continue_tape::<false>(&tape[14..], &mut out);
        for k in 0..28 {
            acf! {&out[k], &rc[k], &format!("mesh_cont[{k}]")}
        }
        scratch.roll_tape_opt::<true>(wall_seed, &tape[..14], 28, false, &mut out);
        scratch.continue_tape::<true>(&tape[14..], &mut out);
        for k in 0..28 {
            acf! {&out[k], &rp[k], &format!("mesh_cont_probe[{k}]")}
        }
        let air_s = sd! {v!{0.,0.,700.}, v!{150.,200.,80.}, v!{0.4,-0.3,0.2}, basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y), far_b};
        let air_t = rand_tape(&mut Lcg(0xa1f1_c047), 22, true);
        let (ra, _) = roll_ref::<false>(&mut arena, &mut parked, air_s, &air_t, true);
        scratch.roll_tape_opt::<false>(air_s, &air_t[..10], 22, false, &mut out);
        scratch.continue_tape::<false>(&air_t[10..], &mut out);
        for k in 0..22 {
            acf! {&out[k], &ra[k], &format!("air_cont[{k}]")}
        }
    }

    #[test]
    fn scratch_prefix_resume_and_fast_start_cache_match_bullet_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let mut rng = Lcg(0x5eed_cafe_1234_5678);
        let (far_b, rot) = (
            bl! {v!{4500.,4500.,500.}, Vec3A::ZERO, Vec3A::ZERO},
            basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y),
        );
        for &h in &ALL_HITBOXES {
            let (mut scratch, mut arena, mut parked) = (Scratch::new(h), ref_arena(h), false);
            let mut s_air = sd! {v!{0.,0.,600.}, v!{100.,200.,50.}, v!{0.2,-0.3,0.1}, rot, far_b};
            s_air.car.set_contact_flags(false, [false; 4]);
            let tape_a = rand_tape(&mut rng, 14, true);
            let (mut tape_b, mut tape_c) = (tape_a.clone(), tape_a.clone());
            (tape_b[7].pitch, tape_c[3].yaw) = (-tape_b[7].pitch, -tape_c[3].yaw);
            let mut out = Vec::new();
            scratch.roll_tape_prefix::<false>(s_air, &tape_a, 14, false, &mut out);
            ok! {scratch.prefix.valid && scratch.prefix.kind == PrefixKind::Air}
            scratch.roll_pin::<false>(s_air, &tape_b, &mut out);
            let (rb, _) = roll_ref::<false>(&mut arena, &mut parked, s_air, &tape_b, true);
            for k in 0..14 {
                acf! {&out[k], &rb[k], &format!("{h:?} prefix_b[{k}]")}
            }
            scratch.roll_tape_prefix::<true>(s_air, &tape_c, 14, false, &mut out);
            ok! {scratch.prefix.tape[3].yaw == tape_a[3].yaw && scratch.probe_prefix.valid}
            let mut s_bail = sd! {v!{0.,0.,130.}, v!{0.,300.,-1100.}, v!{0.1,0.,0.4}, rot, far_b};
            s_bail.car.set_contact_flags(false, [false; 4]);
            let b_tape = rand_tape(&mut rng, 16, true);
            scratch.roll_tape_prefix::<false>(s_bail, &b_tape, 16, false, &mut out);
            let bail = scratch.prefix.air_bail_step.expect("air bail");
            let mut b_after = b_tape.clone();
            b_after[(bail + 2).min(15)].pitch = 0.99;
            scratch.roll_pin::<false>(s_bail, &b_after, &mut out);
            let (r_ba, _) = roll_ref::<false>(&mut arena, &mut parked, s_bail, &b_after, true);
            acf! {&out[15], &r_ba[15], &format!("{h:?} bail_after")}
            let g_seed = sd! {v!{0.,-1000.,17.01}, v!{0.,900.,0.}, Vec3A::ZERO, rot, far_b};
            let (gs, _) = roll_ref::<false>(
                &mut arena,
                &mut parked,
                g_seed,
                &[c! {throttle:1.}; 6],
                true,
            );
            let [s0, s1, s2] = [gs[1], gs[3], gs[5]].map(|car| SeedState {
                car,
                ball: far_b,
                sim_tick: 110,
                extra_hit_age: None,
            });
            let g_tape = rand_tape(&mut rng, 10, false);
            for (idx, s) in [s0, s1, s0, s2].into_iter().enumerate() {
                scratch.roll_pin::<false>(s, &g_tape, &mut out);
                let (rg, _) = roll_ref::<false>(&mut arena, &mut parked, s, &g_tape, true);
                acf! {&out[9], &rg[9], &format!("{h:?} fsc[{idx}]")}
            }
            ok! {car_state_bits_eq(&scratch.fast_start_cache[0].unwrap().car, &s2.car)}
        }
    }

    #[test]
    fn place_updates_long_chain_fixes_interior_and_whole_chain_shifts() {
        if !load_soccar_meshes() {
            return;
        }
        let (h, ctrl) = (Hitbox::Octane, c! {throttle:1., steer:0.35});
        let far_b = bl! {v!{4200.,4200.,500.}, Vec3A::ZERO, Vec3A::ZERO};
        let init = sd! {v!{0.,-2500.,17.01}, v!{0.,1100.,0.}, Vec3A::ZERO, basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y), far_b};
        let (mut arena, mut parked) = (ref_arena(h), false);
        let (warmup, _) = roll_ref::<false>(&mut arena, &mut parked, init, &[ctrl; 8], true);
        let warm_seed = SeedState {
            car: warmup[7],
            ball: far_b,
            sim_tick: 30,
            extra_hit_age: None,
        };
        let (truth, _) = roll_ref::<false>(&mut arena, &mut parked, warm_seed, &[ctrl; 67], true);
        let mut scratch = Scratch::new(h);
        let mut make_frames = |n: usize, upds: &[usize], shift: &[usize], delta: usize| {
            let mut frames: Vec<Frame> = (0..n)
                .map(|i| {
                    let src = if i == 0 {
                        &warmup[7]
                    } else if shift.contains(&i) {
                        &truth[i + delta - 1]
                    } else {
                        &truth[i - 1]
                    };
                    let prev = upds.iter().copied().filter(|&u| u <= i).max().unwrap_or(0);
                    mk_frame(i, crate::convert::car(src), &far_b, upds.contains(&i), prev)
                })
                .collect();
            for w in upds.windows(2) {
                let (ua, ub) = (w[0], w[1]);
                let start = *car_at(&frames, ua, 0).unwrap();
                let rolled = scratch.roll(&frames, 0, &start, ua, ub - ua).unwrap();
                for (k, st) in rolled[..ub - ua - 1].iter().enumerate() {
                    let (dst, c) = (
                        frames[ua + k + 1].state.cars[0].as_mut().unwrap(),
                        crate::convert::car(st),
                    );
                    (dst.body, dst.internals, dst.boost) = (c.body, c.internals, c.boost);
                }
            }
            frames
        };
        let mut frames_a = make_frames(51, &[0, 10, 20, 30, 40, 50], &[20], 2);
        let mut ws_a = Workspace::new(&[h], frames_a.len());
        let res_a = place_updates(&mut frames_a, &[h], &mut Seen::new(), &mut ws_a);
        ae! {res_a.moved, 1}
        ok! {ws_a.dp_rows_rolled > 0}
        ae! {update_rows(&frames_a, 0), vec![0, 10, 22, 30, 40, 50]}
        let p22 = Vec3A::from(frames_a[22].state.cars[0].unwrap().body.position);
        ok! {(p22 - truth[21].phys.pos).length() < 1e-2}
        let upds_b = [0, 8, 16, 24, 32, 40, 48, 56, 64];
        let mut frames_b = make_frames(65, &upds_b, &upds_b[1..8], 2);
        let mut ws_b = Workspace::new(&[h], frames_b.len());
        let res_b = place_updates(&mut frames_b, &[h], &mut Seen::new(), &mut ws_b);
        ae! {res_b.moved, 7}
        ok! {ws_b.dp_rows_rolled > 0 && ws_b.dp_rows_rolled < 8 * MOVES}
        ae! {update_rows(&frames_b, 0), vec![0, 10, 18, 26, 34, 42, 50, 58, 64]}
        ae! {frames_b[10].updates.car_ticks_since_update[0], Some(0)}
        ae! {frames_b[8].updates.car_updated[0], Some(false)}
    }
}
