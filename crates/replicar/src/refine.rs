//! Update ticks placed by simulation, after the conversion. A car's update is known to a tick or two (a client's
//! replay places short runs of updates on their own), and an update a tick off shows as a jump of the car at it.
//! Here each car update may move up to `REACH` ticks: for two neighbouring updates and each pair of moves, the car
//! is simulated from the first update's state with the rows' own controls to the second update's tick and compared
//! with it, and the moves of a chain of updates that leave the least error in total are taken (a shortest path,
//! with a small price per tick moved so that an update stays where nothing speaks against it). The controls stay
//! at their ticks; the car's rows between two moved updates are simulated again.
//!
//! Only where the car is alone: an interval near another car, or one the rows' own controls do not reproduce from
//! its first update (a state set inside it, a touch the ball's updates changed), keeps both its updates. And a
//! moved update sets its body on the car the rows have at its new tick, so a jump or a flip stays the work of the
//! controls: a move is taken only when the car simulated to the new tick has jumped and flipped as the rows have
//! there, and a chain of moves is written only when it ends so at the update that stays.

use std::collections::HashMap;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::CarStatus;
use replicar_format::record::{Car, Controls, Frame};
use rocketsim::{
    ActivationState, Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState,
    BoostPadConfig, CarBodyConfig, CarControls, CarState, GameMode, Team,
};

use crate::air::{self, AirControls};
use crate::fast_air::{
    BallClearance, FreeAirCar, aabb_in_free_air_interior, ball_can_touch_any_surface,
    ball_can_touch_tight, car_motion_aabb, in_free_air_oriented, quantize_axis_byte,
};
use crate::fast_mesh::{FastMeshCar, SoccarStaticWorld, soccar_static_world};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};
use crate::hitbox::Hitbox;
use crate::restore;

/// How far an update may move (ticks).
const REACH: i64 = 4;
const MOVES: usize = (2 * REACH + 1) as usize;
/// Half-width (edges) padded around each active (`plain > WORTH`) interval; clean interior edges
/// outside this pad (`orig_e <= RIGID_CLEAN_ERR` and `plain_rigid_ok`) glide along `dx == dy` with
/// zero rollouts.
const RIGID_BRIDGE_PAD: usize = 2;
/// Maximum baseline error (UU) for an inactive interior edge to use a zero-rollout rigid super-edge.
const RIGID_CLEAN_ERR: f32 = 0.25;
/// Adaptive reach for low-error chains (`max plain <= ADAPTIVE_REACH_ERR`).
const ADAPTIVE_REACH: i64 = 2;
const ADAPTIVE_REACH_ERR: f32 = 1.5;
/// Another car stays at least this far (UU) from the car over an interval that may move. The ball may be near:
/// the scratch arena has it, and an interval its own updates changed is not reproduced and stays.
const FAR_BALL: f32 = 0.0;
const FAR_CAR: f32 = 180.0;
/// The longest interval simulated (ticks) and the shortest that may move.
const LONGEST: usize = 40;
const SHORTEST: usize = 1;
/// The error (UU, with a tenth of the velocity's in UU/s) at an update from which its neighbourhood is searched.
const WORTH: f32 = 0.75;
/// Rows around a change of the other pass within which the update pass searches again.
const AGAIN: usize = 48;
/// The error of an interval (as `WORTH`) from which an update and the press after it are searched together.
const JOINT_WORTH: f32 = 2.0;
/// The price of changing an interval's spacing by a tick (UU), and the tie-break price per shifted update (UU).
const PRICE: f32 = 0.1;
const PRICE_STEP: f32 = 0.08;
const PRICE_SHIFT: f32 = 0.005;
/// Smooth C1 log-Huber knee (UU) for `place_updates` DP edge costs: linear up to `knee` so normal
/// timing fixes retain full sensitivity, logarithmic above so a single stale/duplicate packet or outlier never
/// outweighs breaking clean neighboring intervals. Jump/dodge transition intervals use a wider knee so genuine
/// impulse mismatches keep full weight.
const ROBUST_KNEE: f32 = 12.0;
const ROBUST_KNEE_JUMP: f32 = 30.0;
/// A simulated row this far (UU) from the conversion's is not the conversion's interval.
const SAME: f32 = 1.0;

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
/// Ball proximity threshold (UU) below which single-car edits verify ball-state non-regression.
const BALL_GUARD_DIST: f32 = 240.0;

/// Checks that a simulated flipping state does not contradict `target`'s recorded flip direction (opposite
/// half-space `dot < 0`, e.g. from a stale/phantom dodge overriding a true flip in `write_rows`/`FOLLOW`).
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
    if a.length_squared() <= 1e-4 || b.length_squared() <= 1e-4 {
        return true;
    }
    a.dot(b) >= 0.0
}

fn car_at(frames: &[Frame], row: usize, p: usize) -> Option<&Car> {
    frames.get(row)?.state.cars.get(p)?.as_ref()
}

fn min_ball_dist(frames: &[Frame], p: usize, a: usize, b: usize) -> f32 {
    let mut best = f32::INFINITY;
    for frame in frames.iter().take(b + 1).skip(a) {
        if let Some(car) = frame.state.cars.get(p).and_then(Option::as_ref) {
            let d = (Vec3A::from(frame.state.ball.body.position) - Vec3A::from(car.body.position))
                .length();
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn ball_error(ball: &BallState, frame: &Frame) -> f32 {
    (ball.phys.pos - Vec3A::from(frame.state.ball.body.position)).length()
        + 0.1 * (ball.phys.vel - Vec3A::from(frame.state.ball.body.velocity)).length()
}

fn error(state: &CarState, target: &Car) -> f32 {
    (state.phys.pos - Vec3A::from(target.body.position)).length()
        + 0.1 * (state.phys.vel - Vec3A::from(target.body.velocity)).length()
}

fn update_error(state: &CarState, target: &Car) -> f32 {
    let base = error(state, target);
    if !state.is_on_ground() || !target.internals.is_on_ground {
        return base;
    }
    let rot = rot_error_rad(state.phys.rot_mat, rot_mat(target));
    let ang = (state.phys.ang_vel - Vec3A::from(target.body.angular_velocity)).length();
    base + 8.0 * rot + 0.8 * ang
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
    let cos = ((d.x_axis.x + d.y_axis.y + d.z_axis.z - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos.acos()
}

fn clamped_omega(omega: Vec3A) -> Vec3A {
    const MAX_ANGULAR_SPEED: f32 = 5.5;
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        omega * (MAX_ANGULAR_SPEED / speed)
    } else {
        omega
    }
}

fn press_error(state: &CarState, target: &Car) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let rot = rot_error_rad(state.phys.rot_mat, rot_mat(target));
    let omega = if state.is_flipping {
        clamped_omega(state.phys.ang_vel)
    } else {
        state.phys.ang_vel
    };
    let ang = (omega - Vec3A::from(target.body.angular_velocity)).length();
    pos + 0.1 * vel + 20.0 * rot + 2.0 * ang
}

fn flip_residual(state: &CarState, rot_b: Mat3A, omega_b: Vec3A) -> Option<[f32; 6]> {
    let dr = air::rotation_vector(state.phys.rot_mat, rot_b) * (1.0 / 0.008_726_646);
    let dw = (clamped_omega(state.phys.ang_vel) - omega_b) * 20.0;
    let r = [dr.x, dr.y, dr.z, dw.x, dw.y, dw.z];
    r.iter().all(|v| v.is_finite()).then_some(r)
}

/// Returns `true` if two analog control axes differ after RocketSim's 8-bit quantization,
/// treating any `NaN` as differing so `f32::NAN` is never collapsed onto `1.0`
/// (`quantize_axis_byte(f32::NAN) == 255 == quantize_axis_byte(1.0)`).
#[inline]
fn axis_differs_quantized(x: f32, y: f32) -> bool {
    x.is_nan() || y.is_nan() || quantize_axis_byte(x) != quantize_axis_byte(y)
}

/// Like [`axis_differs_quantized`], plus `-pitch` which RocketSim 0.4.0 quantizes asymmetrically
/// for flip cancel and dodge input.
#[inline]
fn pitch_differs_quantized(x: f32, y: f32) -> bool {
    axis_differs_quantized(x, y) || quantize_axis_byte(-x) != quantize_axis_byte(-y)
}

/// Returns `true` if `a[lo..hi]` and `b[lo..hi]` differ in any discrete button, contain `NaN`, or
/// differ after RocketSim's 8-bit axis quantization (including asymmetric `-pitch`).
#[inline]
fn controls_differ_quantized(a: &[Controls], b: &[Controls], lo: usize, hi: usize) -> bool {
    let hi = hi.min(a.len()).min(b.len());
    if lo >= hi {
        return false;
    }
    for (x, y) in a[lo..hi].iter().zip(&b[lo..hi]) {
        if x == y {
            continue;
        }
        if x.jump != y.jump
            || x.boost != y.boost
            || x.handbrake != y.handbrake
            || axis_differs_quantized(x.throttle, y.throttle)
            || axis_differs_quantized(x.steer, y.steer)
            || pitch_differs_quantized(x.pitch, y.pitch)
            || axis_differs_quantized(x.yaw, y.yaw)
            || axis_differs_quantized(x.roll, y.roll)
        {
            return true;
        }
    }
    false
}

/// Safeguarded good-Broyden rank-1 Jacobian update for column-major `jac: [[f32; M]; N]`:
/// `J_new = J + ((r_new - r_old) - J * s_eff) * s_eff^T / ||s_eff||^2` over active columns
/// `0..dim`, where `s_eff[j] = if zero_phys_mask[j] { 0.0 } else { s[j] }`.
/// Leaves masked zero-effect/unchanged columns, columns with `s[j] == 0.0`, and columns `>= dim`
/// untouched so prior-weight pulls on dead columns never smear active nonlinear residuals into
/// them or inflate `||s_eff||^2`. Returns `false` without modifying `jac` if `dim > N`,
/// `||s_eff||^2 <= 1e-10`, or any input (`s[0..dim]`, `r_old`, `r_new`) or updated entry is
/// non-finite.
fn broyden_rank1_update<const M: usize, const N: usize>(
    jac: &mut [[f32; M]; N],
    dim: usize,
    s: &[f32; N],
    r_old: &[f32; M],
    r_new: &[f32; M],
    zero_phys_mask: &[bool; N],
) -> bool {
    if dim > N {
        return false;
    }
    let mut s_eff = [0.0f32; N];
    let mut s_norm2 = 0.0f32;
    for j in 0..dim {
        let sj = s[j];
        if !sj.is_finite() {
            return false;
        }
        if zero_phys_mask[j] {
            continue;
        }
        s_eff[j] = sj;
        s_norm2 += sj * sj;
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    if !inv_s_norm2.is_finite() {
        return false;
    }
    let mut diff = [0.0f32; M];
    for i in 0..M {
        let mut js = 0.0f32;
        for j in 0..dim {
            let sj = s_eff[j];
            if sj != 0.0 {
                js += jac[j][i] * sj;
            }
        }
        let d = (r_new[i] - r_old[i]) - js;
        if !d.is_finite() {
            return false;
        }
        diff[i] = d;
    }
    let mut updated = *jac;
    for j in 0..dim {
        let sj = s_eff[j];
        if sj == 0.0 {
            continue;
        }
        let w = sj * inv_s_norm2;
        if !w.is_finite() {
            return false;
        }
        for i in 0..M {
            let v = updated[j][i] + diff[i] * w;
            if !v.is_finite() {
                return false;
            }
            updated[j][i] = v;
        }
    }
    *jac = updated;
    true
}

/// Classifies each air-control LM column (`pitch/yaw/roll`, 1 or 2 segments) after an accepted
/// step `u_old -> u_new` (`old_tape -> new_tape`). Masks columns whose quantized axis did not
/// change, and returns `None` to trigger an exact FD refresh whenever `[-1, 1]` clamping
/// saturation alters the applied control delta, saturates a previously active column, or a
/// `zero_phys_mask` column moves under prior pullback and changes the quantized axis without
/// proving zero physics effect.
#[allow(clippy::too_many_arguments)]
fn air_broyden_step_mask(
    seed_tape: &[Controls],
    old_tape: &[Controls],
    new_tape: &[Controls],
    u_old: &[f32; 6],
    u_new: &[f32; 6],
    zero_phys_mask: &[bool; 6],
    dim: usize,
    span_lo: usize,
    mid: usize,
    span_hi: usize,
    skip_rising_jump: bool,
) -> Option<[bool; 6]> {
    let mut step_mask = *zero_phys_mask;
    for j in 0..dim {
        if u_new[j] == u_old[j] {
            continue;
        }
        let (seg_lo, seg_hi) = if dim == 6 {
            if j < 3 {
                (span_lo, mid)
            } else {
                (mid, span_hi)
            }
        } else {
            (span_lo, span_hi)
        };
        let axis = j % 3;
        let mut changed = false;
        let mut saturated = false;
        for k in seg_lo..seg_hi {
            if skip_rising_jump && seed_tape[k].jump && (k == 0 || !seed_tape[k - 1].jump) {
                continue;
            }
            let (base, old_v, new_v) = match axis {
                0 => (seed_tape[k].pitch, old_tape[k].pitch, new_tape[k].pitch),
                1 => (seed_tape[k].yaw, old_tape[k].yaw, new_tape[k].yaw),
                _ => (seed_tape[k].roll, old_tape[k].roll, new_tape[k].roll),
            };
            let raw_old = base + u_old[j];
            let raw_new = base + u_new[j];
            if axis == 0 {
                changed |= pitch_differs_quantized(old_v, new_v);
            } else {
                changed |= axis_differs_quantized(old_v, new_v);
            }
            saturated |= !(raw_old.abs() <= 1.0 && raw_new.abs() <= 1.0);
        }
        if !changed {
            if !zero_phys_mask[j] && saturated {
                return None;
            }
            step_mask[j] = true;
        } else if saturated || zero_phys_mask[j] {
            return None;
        }
    }
    Some(step_mask)
}

/// Classifies each ground-analog Legendre LM column (`[s0, t0, s1, t1, s2]`) after an accepted
/// step `u_old -> u_new` (`old_tape -> new_tape`). Masks channels whose quantized axis did not
/// change, and returns `None` to trigger an exact FD refresh whenever `[-1, 1]` clamping
/// saturation bends the applied Legendre offset, saturates a previously active column, or a
/// `zero_phys_mask` column moves on a channel whose quantized axis changed without proving zero
/// physics effect.
fn ground_broyden_step_mask(
    seed_tape: &[Controls],
    old_tape: &[Controls],
    new_tape: &[Controls],
    u_old: &[f32; 5],
    u_new: &[f32; 5],
    zero_phys_mask: &[bool; 5],
    dim: usize,
) -> Option<[bool; 5]> {
    let len = seed_tape.len();
    if len == 0 {
        return Some(*zero_phys_mask);
    }
    let inv_len = 1.0 / len as f32;
    let mut step_mask = *zero_phys_mask;
    for channel in 0..2usize {
        let mut any_moved = false;
        let mut any_active_moved = false;
        let mut any_masked_moved = false;
        for j in (channel..dim).step_by(2) {
            if u_new[j] != u_old[j] {
                any_moved = true;
                if zero_phys_mask[j] {
                    any_masked_moved = true;
                } else {
                    any_active_moved = true;
                }
            }
        }
        if !any_moved {
            continue;
        }
        let mut changed = false;
        let mut saturated = false;
        for k in 0..len {
            let t = 2.0 * (k as f32 + 0.5) * inv_len - 1.0;
            let (base, old_v, new_v, d_old, d_new) = if channel == 0 {
                let ds = |u: &[f32; 5]| {
                    if dim == 5 {
                        u[0] + u[2] * t + u[4] * (1.5 * t * t - 0.5)
                    } else if dim == 4 {
                        u[0] + u[2] * t
                    } else {
                        u[0]
                    }
                };
                (
                    seed_tape[k].steer,
                    old_tape[k].steer,
                    new_tape[k].steer,
                    ds(u_old),
                    ds(u_new),
                )
            } else {
                let dt = |u: &[f32; 5]| if dim >= 4 { u[1] + u[3] * t } else { u[1] };
                (
                    seed_tape[k].throttle,
                    old_tape[k].throttle,
                    new_tape[k].throttle,
                    dt(u_old),
                    dt(u_new),
                )
            };
            let raw_old = base + d_old;
            let raw_new = base + d_new;
            changed |= axis_differs_quantized(old_v, new_v);
            saturated |= !(raw_old.abs() <= 1.0 && raw_new.abs() <= 1.0);
        }
        if !changed {
            if any_active_moved && saturated {
                return None;
            }
            for j in (channel..dim).step_by(2) {
                step_mask[j] = true;
            }
        } else if saturated || any_masked_moved {
            return None;
        }
    }
    Some(step_mask)
}

/// Linear-model predicted reduction `m(u_old) - m(u_new)` for column-major `jac: [[f32; M]; N]`
/// over active rows `0..r_len` and parameters `0..dim`, including diagonal prior `prior_w[j]^2 * u[j]^2`.
fn lm_predicted_reduction<const M: usize, const N: usize>(
    jac: &[[f32; M]; N],
    r_len: usize,
    dim: usize,
    u_old: &[f32; N],
    u_new: &[f32; N],
    r_old: &[f32; M],
    prior_w: &[f32; N],
) -> f32 {
    let r_len = r_len.min(M);
    let dim = dim.min(N);
    let mut pred_red = 0.0f32;
    for i in 0..r_len {
        let mut js = 0.0f32;
        for j in 0..dim {
            let sj = u_new[j] - u_old[j];
            if sj != 0.0 {
                js += jac[j][i] * sj;
            }
        }
        pred_red -= js * (2.0 * r_old[i] + js);
    }
    for j in 0..dim {
        let sj = u_new[j] - u_old[j];
        if sj != 0.0 {
            let pw2 = prior_w[j] * prior_w[j];
            pred_red -= pw2 * sj * (u_old[j] + u_new[j]);
        }
    }
    pred_red
}

#[inline]
fn invalidate_broyden(
    jac_valid: &mut bool,
    jac_is_broyden: &mut bool,
    refreshes: &mut usize,
    trials: &mut usize,
) {
    *jac_valid = false;
    *jac_is_broyden = false;
    if *refreshes < 1 {
        *refreshes += 1;
        *trials -= 1;
    }
}

fn solve_lm_step<const M: usize, const N: usize>(
    jac: &[[f32; M]; N],
    r: &[f32; M],
    u: &[f32; N],
    prior_w: &[f32; N],
    lambda: f32,
    res_dim: usize,
    dim: usize,
) -> Option<[f32; N]> {
    let mut h = [[0.0f32; N]; N];
    let mut g = [0.0f32; N];
    for i in 0..dim {
        let pw2 = prior_w[i] * prior_w[i];
        let mut gi = pw2 * u[i];
        for k in 0..res_dim {
            gi += jac[i][k] * r[k];
        }
        g[i] = -gi;
        for j in 0..dim {
            let mut hij = if i == j { pw2 + lambda } else { 0.0 };
            for k in 0..res_dim {
                hij += jac[i][k] * jac[j][k];
            }
            h[i][j] = hij;
        }
    }
    solve_small(h, g, dim).filter(|delta| {
        let step_sq: f32 = delta[..dim].iter().map(|x| x * x).sum();
        step_sq.is_finite() && step_sq >= 1e-6
    })
}

/// Which physics stepper executed an unquantized `step_tick_probe` rollout so LM finite-difference
/// columns never subtract `FreeAir`, `Surface` (`FastPlane`/`FastMesh`), and `Bullet` probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeBackend {
    FreeAir,
    Surface,
    Bullet,
}

/// Lazy baseline selector for LM finite-difference Jacobian columns: computes a matching
/// unquantized `step_tick_probe` baseline (tagged with its [`ProbeBackend`]) on the first active
/// column so `(r_probe(u + eps*e_j) - r_probe(u)) / eps` has zero quantization or cross-backend
/// bias, falling back cleanly to exact `step_tick` whenever `probe_base` fails eligibility,
/// produces a non-finite residual, or a perturbed column exits `backend`.
#[derive(Clone, Copy)]
enum FdBase {
    Uninit,
    Probe(ProbeBackend, [f32; 12]),
    Exact,
}

/// Regularized LM fit of `(pitch, yaw, roll)` during an airborne flipping interval `[a, b)`, directly through
/// RocketSim (`Scratch::roll_tape`). Keeps `0..freeze_prefix` untouched (e.g. a dodge press inside `[a, b)`),
/// probes the flip-cancel half-space so `pitch` cancel is never trapped in the zero-gradient region, and includes
/// 12D `(pos, vel)` residuals whenever boosting during the flip so thrust steers cleanly onto `(pos_b, vel_b)`.
#[allow(clippy::too_many_arguments)]
fn refine_flip_air(
    frames: &[Frame],
    scratch: &mut Scratch,
    a: usize,
    start_seed: SeedState,
    target: &Car,
    base_tape: &[Controls],
    plain_rolled: &[CarState],
    rot_b: Mat3A,
    omega_b: Vec3A,
    freeze_prefix: usize,
    cancel_rel_y: f32,
    ball_limit: Option<f32>,
) -> Option<(Vec<Controls>, Vec<CarState>)> {
    const FD_STEP: f32 = 0.08;
    const PRIOR_W: f32 = 0.25;
    const MAX_ACCEPT: usize = 5;
    const MAX_TRIALS: usize = 9;

    let total = base_tape.len();
    if total == 0 || plain_rolled.len() < total {
        return None;
    }
    let span = total.checked_sub(freeze_prefix)?;
    if span < 2 {
        return None;
    }
    let plain_end = &plain_rolled[total - 1];
    let has_boost = base_tape.iter().any(|c| c.boost);
    let mid = freeze_prefix + span / 2;
    let dim: usize = if span >= 6 || (has_boost && span >= 4) {
        6
    } else {
        3
    };
    let res_dim: usize = if has_boost { 12 } else { 6 };
    let wanted_jumps = car_jumps(target);
    let target_pos = Vec3A::from(target.body.position);
    let target_vel = Vec3A::from(target.body.velocity);
    let ang_score = |r: f32, w: f32| r / 0.008_726_646 + w / 0.05;
    let plain_rot = rot_error_rad(plain_end.phys.rot_mat, rot_b);
    let plain_omega = (clamped_omega(plain_end.phys.ang_vel) - omega_b).length();
    let plain_lin = error(plain_end, target);
    let plain_full = change_error(plain_end, target, false);

    let eval_res = |state: &CarState| -> Option<[f32; 12]> {
        if has_boost {
            ground_residual(state, target_pos, target_vel, rot_b, omega_b)
        } else {
            let r6 = flip_residual(state, rot_b, omega_b)?;
            Some([
                r6[0], r6[1], r6[2], r6[3], r6[4], r6[5], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ])
        }
    };

    let mut seed_tape = base_tape.to_vec();
    let mut active_rolled: Vec<CarState> = plain_rolled[..total].to_vec();
    let mut cur_r = eval_res(plain_end)?;
    let mut cur_res_sq: f32 = cur_r[..res_dim].iter().map(|x| x * x).sum();
    let mut best_tape: Option<Vec<Controls>> = None;
    let mut best_rolled: Option<Vec<CarState>> = None;

    let mut rolled_buf: Vec<CarState> = Vec::with_capacity(total);
    let mut probe_tape: Vec<Controls> = Vec::with_capacity(total);
    // Probe the active flip-cancel half-space if the existing pitch is zero or opposite sign.
    let cancel_sign = if cancel_rel_y.abs() > 0.01 {
        cancel_rel_y.signum()
    } else {
        0.0
    };
    if cancel_sign != 0.0 {
        for mag in [0.5_f32, 1.0_f32] {
            probe_tape.clear();
            probe_tape.extend_from_slice(base_tape);
            for c in &mut probe_tape[freeze_prefix..] {
                c.pitch = cancel_sign * mag;
            }
            if !controls_differ_quantized(&probe_tape, base_tape, freeze_prefix, total) {
                continue;
            }
            scratch.roll_tape_opt(
                start_seed,
                &probe_tape,
                total,
                ball_limit.is_some(),
                &mut rolled_buf,
            );
            if rolled_buf
                .iter()
                .all(|s| !s.is_on_ground() && s.wheels_with_contact().iter().all(Option::is_none))
                && jump_flags(&rolled_buf[total - 1]) == wanted_jumps
                && flip_dir_ok(&rolled_buf[total - 1], target)
                && ball_limit
                    .is_none_or(|lim| ball_error(&scratch.ball_state(), &frames[a + total]) <= lim)
                && let Some(rp) = eval_res(&rolled_buf[total - 1])
            {
                let sq: f32 = rp[..res_dim].iter().map(|x| x * x).sum();
                if sq.is_finite() && sq < cur_res_sq - 1.0 {
                    cur_res_sq = sq;
                    cur_r = rp;
                    seed_tape.clone_from(&probe_tape);
                    active_rolled.clone_from(&rolled_buf);
                    best_tape.get_or_insert_default().clone_from(&probe_tape);
                    best_rolled.get_or_insert_default().clone_from(&rolled_buf);
                }
            }
        }
    }

    let build_tape_into = |u: &[f32; 6], out: &mut Vec<Controls>| {
        out.clear();
        out.extend_from_slice(&seed_tape);
        for (k, c) in out.iter_mut().enumerate().skip(freeze_prefix) {
            let off = if dim == 6 && k >= mid { 3 } else { 0 };
            c.pitch = (c.pitch + u[off]).clamp(-1.0, 1.0);
            c.yaw = (c.yaw + u[off + 1]).clamp(-1.0, 1.0);
            c.roll = (c.roll + u[off + 2]).clamp(-1.0, 1.0);
        }
    };

    let mut u = [0.0f32; 6];
    let loss_of = |u: &[f32; 6], r: &[f32; 12]| -> f32 {
        let res: f32 = r[..res_dim].iter().map(|x| x * x).sum();
        let pri: f32 = u[..dim].iter().map(|x| x * x).sum();
        res + PRIOR_W * PRIOR_W * pri
    };
    let mut cur_loss = loss_of(&u, &cur_r);
    let mut lambda = 1.0f32;
    let mut jac_valid = false;
    let mut jac_is_broyden = false;
    let mut jac = [[0.0f32; 12]; 6];
    let mut zero_phys_mask = [false; 6];
    let prior_w = [PRIOR_W; 6];
    let mut cur_tape: Vec<Controls> = Vec::with_capacity(total);
    build_tape_into(&u, &mut cur_tape);

    let mut accepted_steps = 0usize;
    let mut trials = 0usize;
    let mut broyden_refreshes = 0usize;
    while trials < MAX_TRIALS {
        if accepted_steps >= MAX_ACCEPT {
            break;
        }
        if cur_r[..res_dim].iter().map(|x| x * x).sum::<f32>() < 0.005 {
            break;
        }
        trials += 1;
        if !jac_valid {
            let saved_ticks = 3 * freeze_prefix + if dim == 6 { 3 * mid } else { 0 };
            let record_probe_prefix = freeze_prefix > 0 || dim == 6;
            let mut fd_base = FdBase::Uninit;
            zero_phys_mask = [false; 6];
            for j in 0..dim {
                let first_dir = if j % 3 == 0 && cancel_sign != 0.0 {
                    cancel_sign * FD_STEP
                } else {
                    FD_STEP
                };
                let mut up = u;
                up[j] += first_dir;
                build_tape_into(&up, &mut probe_tape);
                let step =
                    if controls_differ_quantized(&probe_tape, &cur_tape, freeze_prefix, total) {
                        first_dir
                    } else {
                        up = u;
                        up[j] -= first_dir;
                        build_tape_into(&up, &mut probe_tape);
                        if controls_differ_quantized(&probe_tape, &cur_tape, freeze_prefix, total) {
                            -first_dir
                        } else {
                            0.0
                        }
                    };
                if step == 0.0
                    || crate::traj_refine::probe_has_zero_physics_effect(
                        &start_seed.car,
                        &active_rolled,
                        &cur_tape,
                        &probe_tape,
                        freeze_prefix,
                        total,
                    )
                {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if matches!(fd_base, FdBase::Uninit) {
                    let backend = if record_probe_prefix {
                        scratch.roll_tape_record_prefix_probe(
                            start_seed,
                            &cur_tape,
                            total,
                            false,
                            &mut rolled_buf,
                        )
                    } else {
                        scratch.roll_tape_seed_into_probe(start_seed, &cur_tape, &mut rolled_buf)
                    };
                    let base_end = &rolled_buf[total - 1];
                    let base_ok = rolled_buf.iter().all(|s| {
                        !s.is_on_ground() && s.wheels_with_contact().iter().all(Option::is_none)
                    }) && jump_flags(base_end) == wanted_jumps;
                    if base_ok && let Some(rb) = eval_res(base_end) {
                        fd_base = FdBase::Probe(backend, rb);
                    } else {
                        fd_base = FdBase::Exact;
                        if saved_ticks > total && !scratch.has_prefix(&start_seed, &cur_tape) {
                            scratch.roll_tape_record_prefix(
                                start_seed,
                                &cur_tape,
                                total,
                                false,
                                &mut rolled_buf,
                            );
                        }
                    }
                }
                let base_r = match fd_base {
                    FdBase::Probe(backend, rb)
                        if scratch.roll_tape_seed_into_probe_pinned(
                            start_seed,
                            &probe_tape,
                            backend,
                            &mut rolled_buf,
                        ) =>
                    {
                        rb
                    }
                    _ => {
                        scratch.roll_tape_seed_into(start_seed, &probe_tape, &mut rolled_buf);
                        cur_r
                    }
                };
                let end = &rolled_buf[total - 1];
                if rolled_buf.iter().any(|s| {
                    s.is_on_ground() || s.wheels_with_contact().iter().any(Option::is_some)
                }) || jump_flags(end) != wanted_jumps
                {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if let Some(rp) = eval_res(end) {
                    let mut all_zero = true;
                    for i in 0..res_dim {
                        let d = (rp[i] - base_r[i]) / step;
                        jac[j][i] = d;
                        if d != 0.0 {
                            all_zero = false;
                        }
                    }
                    if all_zero {
                        jac[j] = [0.0; 12];
                    } else {
                        jac[j][res_dim..].fill(0.0);
                    }
                    zero_phys_mask[j] = all_zero;
                } else {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                }
            }
            jac_valid = true;
            jac_is_broyden = false;
        }
        let Some(delta) = solve_lm_step(&jac, &cur_r, &u, &prior_w, lambda, res_dim, dim) else {
            if jac_is_broyden {
                invalidate_broyden(
                    &mut jac_valid,
                    &mut jac_is_broyden,
                    &mut broyden_refreshes,
                    &mut trials,
                );
                continue;
            }
            break;
        };
        let mut u_new = u;
        for j in 0..dim {
            u_new[j] = (u[j] + delta[j]).clamp(-2.0, 2.0);
        }
        build_tape_into(&u_new, &mut probe_tape);
        let mut accepted = false;
        if controls_differ_quantized(&probe_tape, &cur_tape, freeze_prefix, total) {
            scratch.roll_tape_opt(
                start_seed,
                &probe_tape,
                total,
                ball_limit.is_some(),
                &mut rolled_buf,
            );
            if rolled_buf
                .iter()
                .all(|s| !s.is_on_ground() && s.wheels_with_contact().iter().all(Option::is_none))
                && jump_flags(&rolled_buf[total - 1]) == wanted_jumps
                && flip_dir_ok(&rolled_buf[total - 1], target)
                && ball_limit
                    .is_none_or(|lim| ball_error(&scratch.ball_state(), &frames[a + total]) <= lim)
                && let Some(r_new) = eval_res(&rolled_buf[total - 1])
            {
                let new_loss = loss_of(&u_new, &r_new);
                if new_loss.is_finite() && new_loss < cur_loss {
                    let prev_loss = cur_loss;
                    let actual_red = prev_loss - new_loss;
                    let u_old = u;
                    let r_old = cur_r;
                    u = u_new;
                    cur_r = r_new;
                    cur_loss = new_loss;
                    std::mem::swap(&mut cur_tape, &mut probe_tape);
                    active_rolled.clone_from(&rolled_buf);
                    best_tape.get_or_insert_default().clone_from(&cur_tape);
                    best_rolled.get_or_insert_default().clone_from(&rolled_buf);
                    lambda = (lambda * 0.5).max(1e-3);
                    accepted_steps += 1;
                    let new_res_sq: f32 = r_new[..res_dim].iter().map(|x| x * x).sum();
                    if new_res_sq < 0.005
                        || (actual_red < 0.001 && lambda <= 4.0)
                        || (actual_red < prev_loss * 1e-2 && actual_red < 0.005)
                    {
                        break;
                    }
                    let mut s = [0.0f32; 6];
                    for j in 0..dim {
                        s[j] = u_new[j] - u_old[j];
                    }
                    let pred_red = lm_predicted_reduction(
                        &jac, res_dim, dim, &u_old, &u_new, &r_old, &prior_w,
                    );
                    let updated = pred_red.is_finite()
                        && pred_red > 1e-9
                        && actual_red > 0.15 * pred_red
                        && air_broyden_step_mask(
                            &seed_tape,
                            &probe_tape,
                            &cur_tape,
                            &u_old,
                            &u_new,
                            &zero_phys_mask,
                            dim,
                            freeze_prefix,
                            mid,
                            total,
                            false,
                        )
                        .is_some_and(|step_mask| {
                            broyden_rank1_update(&mut jac, dim, &s, &r_old, &r_new, &step_mask)
                        });
                    jac_valid = updated;
                    jac_is_broyden = updated;
                    accepted = true;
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
            } else {
                lambda *= 4.0;
                if lambda > 1e3 {
                    break;
                }
            }
        }
    }

    let (tried, rolled) = (best_tape?, best_rolled?);
    let new_end = &rolled[total - 1];
    let new_rot = rot_error_rad(new_end.phys.rot_mat, rot_b);
    let new_omega = (clamped_omega(new_end.phys.ang_vel) - omega_b).length();
    let new_lin = error(new_end, target);
    let new_full = change_error(new_end, target, false);
    let improved = ang_score(new_rot, new_omega) < ang_score(plain_rot, plain_omega) - 1.0
        || (has_boost && new_full.is_finite() && new_full < plain_full - 0.15);
    let lin_slack = if has_boost { 0.10 } else { 0.25 };
    if new_rot.is_finite()
        && new_omega.is_finite()
        && new_lin.is_finite()
        && improved
        && new_rot <= plain_rot + 0.005
        && new_lin <= plain_lin + lin_slack
    {
        Some((tried, rolled))
    } else {
        None
    }
}

fn min_car_dist(frames: &[Frame], p: usize, a: usize, b: usize) -> f32 {
    let mut best = f32::INFINITY;
    for frame in frames.iter().take(b + 1).skip(a) {
        if let Some(car) = frame.state.cars.get(p).and_then(Option::as_ref) {
            let pos = Vec3A::from(car.body.position);
            for (o, other) in frame.state.cars.iter().enumerate() {
                if o != p
                    && let Some(oc) = other
                {
                    let d = (Vec3A::from(oc.body.position) - pos).length();
                    if d < best {
                        best = d;
                    }
                }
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

/// Whether shifting `[a, b]` rigidly with its controls onto `[from, to]` (`to - from == b - a`) keeps
/// jump/flip flags, jump-edge transitions, and boost continuous at both boundaries.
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
    let Some(at_from) = car_at(frames, from, p) else {
        return false;
    };
    let Some(at_to) = car_at(frames, to, p) else {
        return false;
    };
    if car_jumps(at_from) != car_jumps(start) || car_jumps(at_to) != car_jumps(target) {
        return false;
    }
    let prev_a_jump = a
        .checked_sub(1)
        .and_then(|r| car_at(frames, r, p))
        .is_some_and(|c| c.controls.jump);
    let prev_from_jump = from
        .checked_sub(1)
        .and_then(|r| car_at(frames, r, p))
        .is_some_and(|c| c.controls.jump);
    let last_a_jump = car_at(frames, b - 1, p).is_some_and(|c| c.controls.jump);
    let last_from_jump = car_at(frames, to - 1, p).is_some_and(|c| c.controls.jump);
    if prev_a_jump != prev_from_jump || last_a_jump != last_from_jump {
        return false;
    }
    let boost_same = (0..b - a).all(|k| {
        car_at(frames, a + k, p)
            .zip(car_at(frames, from + k, p))
            .is_some_and(|(ca, cf)| ca.controls.boost == cf.controls.boost)
    });
    boost_same
        || (at_from.internals.is_boosting == start.internals.is_boosting
            && at_to.internals.is_boosting == target.internals.is_boosting
            && (at_from.boost - start.boost).abs() < 0.05
            && (at_to.boost - target.boost).abs() < 0.05)
}

/// Re-solves free-flight air controls (`air::solve_bvp`) on airborne intervals of player `p` whose rotation or
/// angular velocity no longer matches the end update (e.g., after `place_updates` or `place_presses` moved an
/// update or press, or where `air_schedule` originally used a misplaced interval).
fn re_solve_air_player(
    frames: &mut [Frame],
    p: usize,
    ws: &mut Workspace,
    updates: &[usize],
    seen: Option<&Vec<u8>>,
    now: &[u8],
    force_all: bool,
) {
    let rot_tol = 3.0_f32.to_radians();
    let omega_tol = 0.5_f32;
    let ang_score = |r: f32, w: f32| r / 0.008726646 + w / 0.05;
    let mut plain_buf: Vec<CarState> = Vec::new();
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
        if !alone(frames, p, a, b, CHANGES) {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let Some(&start) = car_at(frames, a, p) else {
            continue;
        };
        let Some(&target) = car_at(frames, b, p) else {
            continue;
        };
        let is_air_dodge = start.internals.has_jumped
            && target.internals.has_jumped
            && !start.internals.has_flipped
            && target.internals.has_flipped
            && !start.internals.has_double_jumped
            && !target.internals.has_double_jumped;
        let is_air_djump = start.internals.has_jumped
            && target.internals.has_jumped
            && !start.internals.has_double_jumped
            && target.internals.has_double_jumped
            && !start.internals.has_flipped
            && !target.internals.has_flipped;
        if start.internals.is_on_ground
            || target.internals.is_on_ground
            || start.body.position[2] <= 30.0
            || target.body.position[2] <= 30.0
            || start.internals.wheels_with_contact.iter().any(|w| *w)
            || target.internals.wheels_with_contact.iter().any(|w| *w)
            || (car_jumps(&start) != car_jumps(&target) && !is_air_dodge && !is_air_djump)
        {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let any_flip = is_air_dodge
            || start.internals.is_flipping
            || target.internals.is_flipping
            || (a + 1..b).any(|r| car_at(frames, r, p).is_some_and(|c| c.internals.is_flipping));
        if (a + 1..b).any(|r| car_at(frames, r, p).is_none_or(|c| c.internals.is_on_ground)) {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let rot_a = rot_mat(&start);
        let omega_a = Vec3A::from(start.body.angular_velocity);
        let rot_b = rot_mat(&target);
        let omega_b = Vec3A::from(target.body.angular_velocity);
        if any_flip {
            let tape: Vec<Controls> = (a..b)
                .map(|r| car_at(frames, r, p).expect("alone").controls)
                .collect();
            let Some(start_seed) = Scratch::prepare_seed(frames, &start, a) else {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            };
            let need_ball = min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST;
            ws.scratches[p].roll_tape_record_prefix(
                start_seed,
                &tape,
                b - a,
                need_ball,
                &mut plain_buf,
            );
            let total = b - a;
            let last = car_at(frames, b - 1, p).expect("alone");
            if (plain_buf[total - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            if plain_buf
                .iter()
                .any(|s| s.is_on_ground() || s.wheels_with_contact().iter().any(Option::is_some))
                || jump_flags(&plain_buf[total - 1]) != car_jumps(&target)
                || !flip_dir_ok(&plain_buf[total - 1], &target)
            {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let (freeze_prefix, cancel_rel_y) = if is_air_dodge {
                let Some(press_k) = plain_buf.iter().position(|s| s.has_flipped) else {
                    ws.air_tried[p].insert((a, b), ver);
                    continue;
                };
                (press_k + 1, plain_buf[press_k].flip_rel_torque.y)
            } else {
                (0, start.internals.flip_relative_torque[1])
            };
            if total.saturating_sub(freeze_prefix) < 2 {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let plain_end = plain_buf[total - 1];
            let plain_rot = rot_error_rad(plain_end.phys.rot_mat, rot_b);
            let plain_omega = (clamped_omega(plain_end.phys.ang_vel) - omega_b).length();
            let any_boost = tape.iter().any(|c| c.boost);
            if plain_rot < 0.30_f32.to_radians()
                && plain_omega < 0.06
                && (!any_boost || error(&plain_end, &target) < 0.35)
            {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let ball_limit =
                need_ball.then(|| ball_error(&ws.scratches[p].ball_state(), &frames[b]) + 1.0);
            if let Some((tried, rolled)) = refine_flip_air(
                frames,
                &mut ws.scratches[p],
                a,
                start_seed,
                &target,
                &tape,
                &plain_buf,
                rot_b,
                omega_b,
                freeze_prefix,
                cancel_rel_y,
                ball_limit,
            ) {
                write_controls(frames, p, a, &tried);
                write_rows(frames, p, a, b, &rolled, &target, true);
                ws.touch(p, a, b);
            } else {
                ws.air_tried[p].insert((a, b), ver);
            }
            continue;
        }
        if is_air_djump {
            let tape: Vec<Controls> = (a..b)
                .map(|r| car_at(frames, r, p).expect("alone").controls)
                .collect();
            let Some(start_seed) = Scratch::prepare_seed(frames, &start, a) else {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            };
            ws.scratches[p].roll_tape_seed_into(start_seed, &tape, &mut plain_buf);
            let total = b - a;
            let last = car_at(frames, b - 1, p).expect("alone");
            if (plain_buf[total - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            if plain_buf.iter().any(|s| {
                s.is_on_ground()
                    || s.is_flipping
                    || s.wheels_with_contact().iter().any(Option::is_some)
            }) || jump_flags(&plain_buf[total - 1]) != car_jumps(&target)
            {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let Some(press_k) = plain_buf.iter().position(|s| s.has_double_jumped) else {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            };
            let suffix = press_k + 1;
            let span = total.saturating_sub(suffix);
            if span < 2 {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let plain_end = plain_buf[total - 1];
            let plain_rot = rot_error_rad(plain_end.phys.rot_mat, rot_b);
            let plain_omega = (plain_end.phys.ang_vel - omega_b).length();
            if plain_rot < 0.15_f32.to_radians() && plain_omega < 0.03 {
                ws.air_tried[p].insert((a, b), ver);
                continue;
            }
            let plain_lin = error(&plain_end, &target);
            let rot_p = plain_buf[press_k].phys.rot_mat;
            let omega_p = plain_buf[press_k].phys.ang_vel;
            let span_u32 = span as u32;
            let constant = air::solve_span(rot_p, omega_p, omega_b, span_u32, 1);
            let parts = span_u32.div_ceil(4).max(1);
            let segments: Vec<u32> = (0..parts)
                .map(|i| span_u32 * (i + 1) / parts - span_u32 * i / parts)
                .collect();
            let prior = vec![constant; segments.len()];
            let (solved, rot_err, omega_err) =
                air::solve_bvp(rot_p, omega_p, rot_b, omega_b, &segments, &prior, 0);
            let mut edited = false;
            if rot_err.is_finite()
                && omega_err.is_finite()
                && rot_err <= rot_tol
                && omega_err <= omega_tol
                && solved
                    .iter()
                    .all(|c| c.pitch.is_finite() && c.yaw.is_finite() && c.roll.is_finite())
            {
                let mut tried = tape.clone();
                let mut idx = suffix;
                for (ctrl, &n) in solved.iter().zip(&segments) {
                    for _ in 0..n {
                        tried[idx].pitch = ctrl.pitch.clamp(-1.0, 1.0);
                        tried[idx].yaw = ctrl.yaw.clamp(-1.0, 1.0);
                        tried[idx].roll = ctrl.roll.clamp(-1.0, 1.0);
                        idx += 1;
                    }
                }
                ws.scratches[p].roll_tape_seed_into(start_seed, &tried, &mut plain_buf);
                if plain_buf.iter().all(|s| {
                    !s.is_on_ground()
                        && !s.is_flipping
                        && s.wheels_with_contact().iter().all(Option::is_none)
                }) && jump_flags(&plain_buf[total - 1]) == car_jumps(&target)
                {
                    let new_end = &plain_buf[total - 1];
                    let new_rot = rot_error_rad(new_end.phys.rot_mat, rot_b);
                    let new_omega = (new_end.phys.ang_vel - omega_b).length();
                    let new_lin = error(new_end, &target);
                    let lin_slack = if tape.iter().any(|c| c.boost) {
                        0.02
                    } else {
                        0.15
                    };
                    if new_rot.is_finite()
                        && new_omega.is_finite()
                        && new_lin.is_finite()
                        && new_rot <= rot_tol
                        && new_omega <= omega_tol
                        && ang_score(new_rot, new_omega) < ang_score(plain_rot, plain_omega) - 0.5
                        && new_lin <= plain_lin + lin_slack
                    {
                        write_controls(frames, p, a, &tried);
                        write_rows(frames, p, a, b, &plain_buf, &target, true);
                        ws.touch(p, a, b);
                        edited = true;
                    }
                }
            }
            if !edited {
                ws.air_tried[p].insert((a, b), ver);
            }
            continue;
        }
        let lock = air::state_pitch_lock_ticks(
            start.internals.flip_time,
            start.internals.is_flipping,
            start.internals.has_flipped,
        );
        let cur_segs: Vec<(AirControls, u32)> = (a..b)
            .filter_map(|r| {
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
            .collect();
        if cur_segs.len() != b - a {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let (fly_rot, fly_omega) = air::fly_locked(rot_a, omega_a, &cur_segs, lock);
        if rot_error_rad(fly_rot, rot_b) < 0.08_f32.to_radians()
            && (fly_omega - omega_b).length() < 0.015
        {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let tape: Vec<Controls> = (a..b)
            .map(|r| car_at(frames, r, p).expect("alone").controls)
            .collect();
        let Some(start_seed) = Scratch::prepare_seed(frames, &start, a) else {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        };
        ws.scratches[p].roll_tape_seed_into(start_seed, &tape, &mut plain_buf);
        let total = b - a;
        let last = car_at(frames, b - 1, p).expect("alone");
        if (plain_buf[total - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        if plain_buf.iter().any(|s| {
            s.is_on_ground() || s.is_flipping || s.wheels_with_contact().iter().any(Option::is_some)
        }) || jump_flags(&plain_buf[total - 1]) != car_jumps(&target)
        {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let plain_end = plain_buf[total - 1];
        let plain_rot = rot_error_rad(plain_end.phys.rot_mat, rot_b);
        let plain_omega = (plain_end.phys.ang_vel - omega_b).length();
        if plain_rot < 0.08_f32.to_radians() && plain_omega < 0.015 {
            ws.air_tried[p].insert((a, b), ver);
            continue;
        }
        let plain_lin = error(&plain_end, &target);
        let total_u32 = total as u32;
        let constant = air::solve_span(rot_a, omega_a, omega_b, total_u32, 1);
        struct AirFit {
            score: f32,
            rot: f32,
            omega: f32,
            tape: Vec<Controls>,
            rolled: Vec<CarState>,
        }
        let scratch = &mut ws.scratches[p];
        let mut try_parts = |parts: u32| -> Option<AirFit> {
            let segments: Vec<u32> = (0..parts)
                .map(|i| total_u32 * (i + 1) / parts - total_u32 * i / parts)
                .collect();
            let prior = vec![constant; segments.len()];
            let (solved, rot_err, omega_err) =
                air::solve_bvp(rot_a, omega_a, rot_b, omega_b, &segments, &prior, lock);
            if !(rot_err.is_finite()
                && omega_err.is_finite()
                && rot_err <= rot_tol
                && omega_err <= omega_tol)
            {
                return None;
            }
            if solved
                .iter()
                .any(|c| !(c.pitch.is_finite() && c.yaw.is_finite() && c.roll.is_finite()))
            {
                return None;
            }
            let mut tried = tape.clone();
            let mut idx = 0usize;
            for (ctrl, &n) in solved.iter().zip(&segments) {
                for _ in 0..n {
                    tried[idx].pitch = ctrl.pitch.clamp(-1.0, 1.0);
                    tried[idx].yaw = ctrl.yaw.clamp(-1.0, 1.0);
                    tried[idx].roll = ctrl.roll.clamp(-1.0, 1.0);
                    idx += 1;
                }
            }
            scratch.roll_tape_seed_into(start_seed, &tried, &mut plain_buf);
            if plain_buf.iter().any(|s| {
                s.is_on_ground()
                    || s.is_flipping
                    || s.wheels_with_contact().iter().any(Option::is_some)
            }) || jump_flags(&plain_buf[total - 1]) != car_jumps(&target)
            {
                return None;
            }
            let new_end = &plain_buf[total - 1];
            let new_rot = rot_error_rad(new_end.phys.rot_mat, rot_b);
            let new_omega = (new_end.phys.ang_vel - omega_b).length();
            let new_lin = error(new_end, &target);
            if !(new_rot.is_finite() && new_omega.is_finite() && new_lin.is_finite()) {
                return None;
            }
            let lin_slack = if tape.iter().any(|c| c.boost) {
                0.02
            } else {
                0.15
            };
            if new_rot <= rot_tol
                && new_omega <= omega_tol
                && ang_score(new_rot, new_omega) < ang_score(plain_rot, plain_omega) - 0.5
                && new_lin <= plain_lin + lin_slack
            {
                Some(AirFit {
                    score: ang_score(new_rot, new_omega),
                    rot: new_rot,
                    omega: new_omega,
                    tape: tried,
                    rolled: plain_buf.clone(),
                })
            } else {
                None
            }
        };
        let parts = total_u32.div_ceil(4).max(1);
        let mut best = try_parts(parts);
        let need_two = total >= 2
            && parts == 1
            && best
                .as_ref()
                .is_none_or(|b| b.rot > 0.25_f32.to_radians() || b.omega > 0.04);
        if need_two
            && let Some(cand) = try_parts(2)
            && best.as_ref().is_none_or(|b| cand.score < b.score - 0.2)
        {
            best = Some(cand);
        }
        if let Some(AirFit {
            tape: tried,
            rolled,
            ..
        }) = best
        {
            write_controls(frames, p, a, &tried);
            write_rows(frames, p, a, b, &rolled, &target, true);
            ws.touch(p, a, b);
        } else {
            ws.air_tried[p].insert((a, b), ver);
        }
    }
}

/// How close the ball and another car may come (UU) to a car that counts as alone, its shortest interval,
/// and the tick margin outside `[a, b]` that must also stay in the same segment and alone.
#[derive(Clone, Copy)]
struct Near {
    ball: f32,
    car: f32,
    shortest: usize,
    margin: usize,
}

/// For moving updates: needs `REACH` ticks of clean margin on each side.
const UPDATES: Near = Near {
    ball: FAR_BALL,
    car: FAR_CAR,
    shortest: SHORTEST,
    margin: REACH as usize,
};
/// For moving presses: update ticks stay fixed, and the scratch arena has the ball, so only `[a, b]` matters.
const PRESSES: Near = Near {
    ball: 0.0,
    car: FAR_CAR,
    shortest: 2,
    margin: 0,
};
/// For in-place driving/air control refinement: update ticks stay fixed, so only `[a, b]` matters.
const CHANGES: Near = Near {
    ball: FAR_BALL,
    car: FAR_CAR,
    shortest: 2,
    margin: 0,
};

/// The rows that first show each update of car `p`: the update's own row, or the row after it for an update at the
/// tick of the frame before its own (its state was set after that row was written, so the row shows it a tick on).
fn update_rows_into(frames: &[Frame], p: usize, out: &mut Vec<usize>) {
    out.clear();
    for (row, frame) in frames.iter().enumerate() {
        if frame.updates.car_updated.get(p) == Some(&Some(true))
            && frame.state.cars.get(p).and_then(Option::as_ref).is_some()
        {
            out.push(row);
        }
    }
}

#[cfg(test)]
fn update_rows(frames: &[Frame], p: usize) -> Vec<usize> {
    let mut out = Vec::new();
    update_rows_into(frames, p, &mut out);
    out
}

/// Whether the update first shown at `row` is shown at its own tick (one whose tick was not inferred is).
fn on_time(frames: &[Frame], p: usize, row: usize) -> bool {
    frames[row].updates.car_ticks_since_update.get(p) != Some(&Some(1))
}

/// What a pass saw of each car's rows at the start of its last run (`marks_into`): it searches again only where they
/// changed since, by either pass. Empty before its first run.
pub(crate) type Seen = Vec<Vec<u8>>;

/// Per row of car `p`, what the passes move: its jump control, whether the row shows an update, and (folded into
/// the other bits) its driving controls.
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
    for frame in frames {
        out.push(mark_row(frame, p));
    }
}

/// Updates only rows of `buf` touched in `ws.row_ver[p]` since `gen_before`, falling back to a full scan
/// when `row_ver` or `buf` lengths differ from `frames`.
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
    let Some(rv) = ws.row_ver.get(p) else {
        marks_into(frames, p, buf);
        return;
    };
    if rv.len() != frames.len() || buf.len() != frames.len() {
        marks_into(frames, p, buf);
        return;
    }
    let delta = cur_gen.wrapping_sub(gen_before);
    let start_gen = gen_before.wrapping_add(1);
    for (row, (&v, slot)) in rv.iter().zip(buf.iter_mut()).enumerate() {
        if v.wrapping_sub(start_gen) < delta {
            *slot = mark_row(&frames[row], p);
        }
    }
}

/// Whether the rows `lo..=hi` differ from what the pass saw last.
fn changed(seen: Option<&Vec<u8>>, now: &[u8], lo: usize, hi: usize) -> bool {
    let hi = hi.min(now.len() - 1);
    seen.is_none_or(|seen| seen.len() != now.len() || seen[lo..=hi] != now[lo..=hi])
}

/// Cached prepared seed state (`CarState` + `BallState`) so inner search loops do not repeatedly
/// reconstruct `restore::car_state` / `restore::phys` for the same start car and ball.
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

/// Reusable scratch vectors for `refine_ground_analog` and `refine_air_span_12d`.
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

/// Reusable arenas and exact dirty-tracking caches shared across `REFINE_ROUNDS`.
pub(crate) struct Workspace {
    scratches: Vec<Scratch>,
    row_ver: Vec<Vec<u32>>,
    ver_gen: u32,
    dp_edges: Vec<HashMap<(usize, usize), DpEdgeEntry>>,
    air_tried: Vec<HashMap<(usize, usize), u32>>,
    changes_tried: Vec<ChangesCache>,
    marks_buf: Vec<u8>,
    marks_after_buf: Vec<u8>,
    updates_buf: Vec<usize>,
    updated_buf: Vec<usize>,
    states_buf: Vec<CarState>,
    rolled_buf: Vec<CarState>,
    plain_buf: Vec<CarState>,
    kept_buf: Vec<CarState>,
    tape_buf: Vec<Controls>,
    tried_buf: Vec<Controls>,
    plain_costs: Vec<Option<f32>>,
    plain_rigid_ok: Vec<bool>,
    free_buf: Vec<bool>,
    moves_buf: Vec<i64>,
    rigid_chain_buf: Vec<bool>,
    used_reach_buf: Vec<i64>,
    lm_bufs: LmBufs,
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
            marks_buf: Vec::new(),
            marks_after_buf: Vec::new(),
            updates_buf: Vec::new(),
            updated_buf: Vec::new(),
            states_buf: Vec::new(),
            rolled_buf: Vec::new(),
            plain_buf: Vec::new(),
            kept_buf: Vec::new(),
            tape_buf: Vec::new(),
            tried_buf: Vec::new(),
            plain_costs: Vec::new(),
            plain_rigid_ok: Vec::new(),
            free_buf: Vec::new(),
            moves_buf: Vec::new(),
            rigid_chain_buf: Vec::new(),
            used_reach_buf: Vec::new(),
            lm_bufs: LmBufs::default(),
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
            let hi = hi.min(rv.len() - 1);
            rv[lo..=hi].fill(v);
        }
    }

    fn max_ver_all(&self, lo: usize, hi: usize) -> u32 {
        let mut m = 0u32;
        for rv in &self.row_ver {
            if lo >= rv.len() {
                continue;
            }
            for &v in &rv[lo..=hi.min(rv.len() - 1)] {
                m = m.max(v);
            }
        }
        m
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
    let mut boost = false;
    let mut jump = false;
    for c in tape {
        boost |= c.boost;
        jump |= c.jump;
    }
    (boost, jump)
}

/// Sound exact-position center-to-center ball clearance radius (UU) in Soccar.
///
/// Derived against `rocketsim-0.4.0`:
/// - Soccar ball radius: `RADIUS_SOCCAR = 91.24999 UU` (`sim/consts.rs:506`).
/// - Largest stock car hitbox corner distance from local origin across all 7 presets
///   (`Octane`, `Dominus`, `Plank`, `Breakout`, `Hybrid`, `Merc`, `Psyclops`), including
///   `HITBOX_PADDING_UU = 2.5 UU`: `Hybrid` with `(|offset| + half_size).length() = 97.489 UU`
///   (`sim/car/car_body_config.rs:13-39`; wheel ray sources and tips peak at `66.403 UU` on
///   `Dominus`, strictly inside the hitbox sphere, `sim/car/setup.rs:42-60`, `wheel_info.rs:139-141`).
/// - Narrowphase `sphere_obb_collision_alg` (`sphere_obb_collision_alg.rs:102-104`) requires
///   `dist_to_implicit_box <= radius + box_margin + contact_breaking_threshold`, where
///   `box_margin <= CONVEX_DISTANCE_MARGIN = 0.04 BT = 2.0 UU`,
///   `SPHERE_RADIUS_MARGIN = 0.08 BT = 4.0 UU`, and
///   `ball_cbt = (91.24999 + 4.0) * 0.02 = 1.905 UU` (`collision_shape.rs:58-59,84-86`).
/// - Tick-start UE3 position quantization moves each body by `< 0.01 UU` (`< 0.02 UU` combined).
/// - Sum: `91.250 + 97.489 + 2.000 + 4.000 + 1.905 + 0.020 = 196.664 UU`, rounded up to `200.0 UU`.
const EXACT_BALL_CLEAR_R: f32 = 200.0;
const EXACT_BALL_CLEAR_R_SQ: f32 = EXACT_BALL_CLEAR_R * EXACT_BALL_CLEAR_R;

fn make_scratch_arena_config() -> ArenaConfig {
    let mut config = ArenaConfig::new(GameMode::Soccar);
    config.mem_weight_mode = ArenaMemWeightMode::Balanced;
    config.mutators.boost_pads_enabled = false;
    config.custom_boost_pads = Some(vec![BoostPadConfig {
        pos: Vec3A::new(0.0, 0.0, -10_000.0),
        is_big: false,
    }]);
    config
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BallCacheKey {
    pos: [u32; 3],
    vel: [u32; 3],
    ang_vel: [u32; 3],
    rot_mat: [[u32; 3]; 3],
    tick_count_since_kickoff: u64,
    activation_state: ActivationState,
    deactivation_time: u32,
}

impl BallCacheKey {
    #[inline]
    fn from_ball(ball: &BallState) -> Self {
        let v_bits = |v: Vec3A| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        Self {
            pos: v_bits(ball.phys.pos),
            vel: v_bits(ball.phys.vel),
            ang_vel: v_bits(ball.phys.ang_vel),
            rot_mat: [
                v_bits(ball.phys.rot_mat.x_axis),
                v_bits(ball.phys.rot_mat.y_axis),
                v_bits(ball.phys.rot_mat.z_axis),
            ],
            tick_count_since_kickoff: ball.tick_count_since_kickoff,
            activation_state: ball.activation_state,
            deactivation_time: ball.deactivation_time.to_bits(),
        }
    }
}

#[inline]
fn ball_state_is_finite(ball: &BallState) -> bool {
    ball.phys.pos.is_finite()
        && ball.phys.vel.is_finite()
        && ball.phys.ang_vel.is_finite()
        && ball.phys.rot_mat.x_axis.is_finite()
        && ball.phys.rot_mat.y_axis.is_finite()
        && ball.phys.rot_mat.z_axis.is_finite()
        && ball.deactivation_time.is_finite()
}

#[inline]
fn ball_cache_clear_at(ball_cache: &[BallState], car_pos: Vec3A, step: usize) -> bool {
    let Some(ball) = ball_cache.get(step) else {
        return false;
    };
    // Guard `WantsDeactivation`: an active car overlapping the ball's swept broadphase AABB
    // suppresses `WantsDeactivation -> Sleeping` in `simulation_island_manager.rs:76-78`.
    ball.activation_state != ActivationState::WantsDeactivation
        && (car_pos - ball.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
}

#[derive(Clone, Copy)]
struct BallGuard {
    clr: BallClearance,
    exact: bool,
    cache_steps: usize,
}

#[derive(Clone, Copy)]
enum FastCar {
    Plane(FastPlaneCar),
    Mesh(FastMeshCar),
}

impl FastCar {
    #[inline]
    fn start(
        car: CarState,
        cfg: &FastPlaneConfig,
        mesh_world: Option<&SoccarStaticWorld>,
    ) -> Option<Self> {
        if FastPlaneCar::can_start(&car)
            && cfg.within_plane_margin()
            && let Some(plane) = select_plane_for_pos(car.phys.pos)
        {
            return Some(Self::Plane(FastPlaneCar::new(car, cfg, plane)));
        }
        let world = mesh_world?;
        FastMeshCar::new_refreshed(car, cfg, world).map(Self::Mesh)
    }

    #[inline]
    fn step_tick_impl<const PROBE: bool>(
        &mut self,
        cfg: &FastPlaneConfig,
        mesh_world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        match self {
            Self::Plane(fast) => {
                let Some(world) = mesh_world else {
                    return if PROBE {
                        fast.step_tick_probe(cfg, controls)
                    } else {
                        fast.step_tick(cfg, controls)
                    };
                };
                let prev_fast = *fast;
                let stepped = if PROBE {
                    fast.step_tick_probe(cfg, controls)
                } else {
                    fast.step_tick(cfg, controls)
                };
                if stepped {
                    return true;
                }
                if !FastMeshCar::can_start(&prev_fast.state) {
                    return false;
                }
                let mut mesh = FastMeshCar::new_from_plane(prev_fast);
                let mesh_stepped = if PROBE {
                    mesh.step_tick_probe(cfg, world, controls)
                } else {
                    mesh.step_tick(cfg, world, controls)
                };
                if mesh_stepped {
                    *self = Self::Mesh(mesh);
                    true
                } else {
                    false
                }
            }
            Self::Mesh(mesh) => mesh_world.is_some_and(|world| {
                if PROBE {
                    mesh.step_tick_probe(cfg, world, controls)
                } else {
                    mesh.step_tick(cfg, world, controls)
                }
            }),
        }
    }

    #[inline]
    fn state(&self) -> &CarState {
        match self {
            Self::Plane(fast) => &fast.state,
            Self::Mesh(mesh) => &mesh.state,
        }
    }
}

#[inline]
fn vec3_bits_eq(a: Vec3A, b: Vec3A) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline]
fn car_controls_bits_eq(a: &CarControls, b: &CarControls) -> bool {
    a.throttle.to_bits() == b.throttle.to_bits()
        && a.steer.to_bits() == b.steer.to_bits()
        && a.pitch.to_bits() == b.pitch.to_bits()
        && a.yaw.to_bits() == b.yaw.to_bits()
        && a.roll.to_bits() == b.roll.to_bits()
        && a.jump == b.jump
        && a.boost == b.boost
        && a.handbrake == b.handbrake
}

#[inline]
fn control_bits_eq(a: &Controls, b: &Controls) -> bool {
    a.throttle.to_bits() == b.throttle.to_bits()
        && a.steer.to_bits() == b.steer.to_bits()
        && a.pitch.to_bits() == b.pitch.to_bits()
        && a.yaw.to_bits() == b.yaw.to_bits()
        && a.roll.to_bits() == b.roll.to_bits()
        && a.jump == b.jump
        && a.boost == b.boost
        && a.handbrake == b.handbrake
}

#[inline]
fn first_diff_controls(a: &[Controls], b: &[Controls]) -> usize {
    let n = a.len().min(b.len());
    let mut k = 0;
    while k < n && control_bits_eq(&a[k], &b[k]) {
        k += 1;
    }
    k
}

#[inline]
fn car_state_bits_eq(a: &CarState, b: &CarState) -> bool {
    vec3_bits_eq(a.phys.pos, b.phys.pos)
        && vec3_bits_eq(a.phys.vel, b.phys.vel)
        && vec3_bits_eq(a.phys.ang_vel, b.phys.ang_vel)
        && vec3_bits_eq(a.phys.rot_mat.x_axis, b.phys.rot_mat.x_axis)
        && vec3_bits_eq(a.phys.rot_mat.y_axis, b.phys.rot_mat.y_axis)
        && vec3_bits_eq(a.phys.rot_mat.z_axis, b.phys.rot_mat.z_axis)
        && car_controls_bits_eq(&a.controls, &b.controls)
        && car_controls_bits_eq(a.prev_controls(), b.prev_controls())
        && a.has_jumped == b.has_jumped
        && a.has_double_jumped == b.has_double_jumped
        && a.has_flipped == b.has_flipped
        && vec3_bits_eq(a.flip_rel_torque, b.flip_rel_torque)
        && a.jump_ticks == b.jump_ticks
        && a.flip_time.to_bits() == b.flip_time.to_bits()
        && a.is_flipping == b.is_flipping
        && a.is_jumping == b.is_jumping
        && a.jump_hold_broken == b.jump_hold_broken
        && a.air_time.to_bits() == b.air_time.to_bits()
        && a.air_time_since_jump.to_bits() == b.air_time_since_jump.to_bits()
        && a.boost.to_bits() == b.boost.to_bits()
        && a.handbrake_val.to_bits() == b.handbrake_val.to_bits()
        && a.is_supersonic == b.is_supersonic
        && a.supersonic_grace_timer.to_bits() == b.supersonic_grace_timer.to_bits()
        && a.time_since_boosted.to_bits() == b.time_since_boosted.to_bits()
        && a.boosting_time.to_bits() == b.boosting_time.to_bits()
        && a.is_boosting == b.is_boosting
        && a.is_auto_flipping == b.is_auto_flipping
        && a.auto_flip_timer.to_bits() == b.auto_flip_timer.to_bits()
        && a.auto_flip_torque_scale.to_bits() == b.auto_flip_torque_scale.to_bits()
        && a.bump_cooldown_timer.to_bits() == b.bump_cooldown_timer.to_bits()
        && a.bump_cooldown_victim == b.bump_cooldown_victim
        && a.last_extra_hit_tick == b.last_extra_hit_tick
        && a.is_demoed == b.is_demoed
        && a.demo_respawn_timer.to_bits() == b.demo_respawn_timer.to_bits()
        && a.is_on_ground() == b.is_on_ground()
        && a.wheels_with_contact().map(|w| w.is_some())
            == b.wheels_with_contact().map(|w| w.is_some())
        && match (a.world_contact_normal(), b.world_contact_normal()) {
            (Some(na), Some(nb)) => vec3_bits_eq(na, nb),
            (None, None) => true,
            _ => false,
        }
}

#[derive(Clone, Copy)]
struct FastStartEntry {
    sim_tick: u64,
    car: CarState,
    fast: Option<FastCar>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixKind {
    None,
    Air,
    Surface,
}

/// Per-mode (`probe: bool`) memo of a pinned base rollout's per-tick fast-stepper states (or
/// deterministic car-vs-world bailout tick) so candidate tapes sharing prefix `0..first_diff`
/// resume directly at `first_diff` (or skip doomed `FastCar` prefix steps before Bullet fallback).
/// Tagged strictly by `probe` so unquantized probe snapshots are never returned to exact rollouts.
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
    fn new(probe: bool) -> Self {
        Self {
            valid: false,
            probe,
            sim_tick: 0,
            car: CarState::DEFAULT,
            tape: Vec::new(),
            states: Vec::new(),
            kind: PrefixKind::None,
            air_snaps: Vec::new(),
            surface_snaps: Vec::new(),
            air_bail_step: None,
            fast_bail_step: None,
        }
    }

    fn store_success(
        &mut self,
        probe: bool,
        seed: &SeedState,
        tape: &[Controls],
        states: &[CarState],
        kind: PrefixKind,
        air_bail_step: Option<usize>,
    ) {
        self.valid = true;
        self.probe = probe;
        self.sim_tick = seed.sim_tick;
        self.car = seed.car;
        self.tape.clear();
        self.tape.extend_from_slice(tape);
        self.states.clear();
        self.states.extend_from_slice(states);
        self.kind = kind;
        self.air_bail_step = air_bail_step;
        self.fast_bail_step = None;
    }

    fn store_bail(
        &mut self,
        probe: bool,
        seed: &SeedState,
        tape: &[Controls],
        air_bail_step: Option<usize>,
        fast_bail_step: Option<usize>,
    ) {
        self.valid = true;
        self.probe = probe;
        self.sim_tick = seed.sim_tick;
        self.car = seed.car;
        self.tape.clear();
        self.tape.extend_from_slice(tape);
        self.states.clear();
        self.kind = PrefixKind::None;
        self.air_bail_step = air_bail_step;
        self.fast_bail_step = fast_bail_step;
    }
}

/// Zero-allocation reusable tick-0 Bullet [`ArenaSnapshot`] cache keyed by `(seed, use_sleep)`.
/// Captured right after seeding and before any physics step, so it restores cleanly for both
/// exact `step_tick()` and unquantized `step_tick_probe()` rollouts without re-seeding bodies,
/// clearing manifolds, or re-casting sticky-gate rays.
struct BulletBaseSnap {
    valid: bool,
    sim_tick: u64,
    extra_hit_age: Option<u64>,
    car: CarState,
    ball_key: Option<BallCacheKey>,
    use_sleep: bool,
    snap: ArenaSnapshot,
}

impl BulletBaseSnap {
    fn new() -> Self {
        Self {
            valid: false,
            sim_tick: 0,
            extra_hit_age: None,
            car: CarState::DEFAULT,
            ball_key: None,
            use_sleep: false,
            snap: ArenaSnapshot::new(),
        }
    }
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

/// Parking position (UU) for `ball_arena`'s permanently demoed dummy car:
/// `(0, 400, 20)` BT is well inside `AxisSweep3`'s `AXIS_SWEEP_WORLD_HALF_EXTENT` (~10,486 BT)
/// and strictly clear of Soccar's infinite `Floor` (`z = 0`), `Ceiling` (`z = 2048`),
/// `LeftWall`/`RightWall` (`|x| = 4096`), bounded goal floors (`|y| = 5584 ± 442.4`), and all
/// 16 `.cmf` collision meshes (`|y| <= 6000`), since Soccar has no infinite `|y|` static plane.
const DUMMY_BALL_ARENA_CAR_POS: Vec3A = Vec3A::new(0.0, 20_000.0, 1000.0);

/// Builds `Scratch::ball_arena` with 1 permanently demoed dummy car so `ball_only` is `false` and
/// `dynamic_body_idcs.len() == 2`, matching a 1-car `Arena` on simultaneous 2+ static-body ball
/// contacts:
/// - In `rocketsim-0.4.0`, a 0-car Soccar `Arena` sets `ball_only = true` (`sim/arena/base.rs:436`),
///   which sets `ball_only_ball_idx = Some(ball_idx)` (`collision_world.rs:167-172`, sorting static
///   contact pairs by body index in `overlapping_pair_cache.rs:224-259` instead of dispatching in
///   retained `AxisSweep3` insertion order) and `skip_separated_special_rows = true`
///   (`discrete_dynamics_world.rs:409-414`, retiring split-impulse rows early in
///   `seq_impulse_constraint_solver.rs:442-476`).
/// - A non-demoed car cannot stay sleeping because `Car::activate_for_tick` unconditionally calls
///   `rb.force_activate()` every tick (`sim/car/tick.rs:361`). Setting `is_demoed = true` with
///   `demo_respawn_timer = f32::MAX` (`f32::MAX - TICK_TIME == f32::MAX` in `f32`, so it never
///   reaches `0.0` in `sim/car/tick.rs:344-358`) keeps the dummy car in `DisableSimulation` +
///   `NoContactResponse` permanently with zero gravity, zero wheel raycasts, zero island coupling
///   (`simulation_island_manager.rs:50-51`), and zero boost-pad membership (`boost_pads_enabled =
///   false`, and `is_demoed` skips acquisition in `boost_pad_grid.rs:401`).
fn make_ball_cache_arena(hitbox_config: CarBodyConfig) -> Arena {
    let mut arena = Arena::new_with_config(make_scratch_arena_config());
    arena.add_car(Team::Blue, hitbox_config);
    let mut dummy = CarState::DEFAULT;
    dummy.phys.pos = DUMMY_BALL_ARENA_CAR_POS;
    dummy.phys.vel = Vec3A::ZERO;
    dummy.phys.ang_vel = Vec3A::ZERO;
    dummy.is_demoed = true;
    dummy.demo_respawn_timer = f32::MAX;
    arena.seed_car_state(0, dummy);
    // Moves the dummy car proxy out of spawn (dropping initial overlap pairs) with zero raycasts
    // (`Car::refresh_contacts` returns immediately when `is_demoed`, `sim/car/contacts.rs:41-45`).
    arena.refresh_car_contacts(0);
    arena.clear_persistent_manifolds();
    arena
}

/// One car's scratch arena (`Soccar/Balanced`) paired with a lazy 1-demoed-car ball trajectory
/// cache (`ball_only = false`, matching 1-car `Arena` multi-contact dispatch and solver paths),
/// pure-Rust free-air (`FreeAirCar`), single-plane (`FastPlaneCar`), and full-arena Soccar static
/// mesh (`FastMeshCar`) steppers:
/// - Airborne rollouts that stay strictly inside the Soccar interior and away from the ball execute directly
///   in `FreeAirCar` with zero Bullet overhead (bit-exact to `Arena::step_tick()`).
/// - Flat-floor/wall/ceiling rollouts clear of corners, meshes, and the ball execute directly in
///   `FastPlaneCar`, promoting seamlessly to `FastMeshCar` when leaving an exclusive flat plane
///   onto curved ramps/walls/corners (including across `continue_tape` lookaheads).
/// - Rollouts starting outside exclusive plane interiors (backwalls, 45° corners, curved ramps,
///   goal mouths, and goal interiors) start directly in `FastMeshCar` when `mesh_world` is loaded
///   (`GameMode::Soccar`), falling back to `Arena` on chassis contact or ambiguous ray ties.
/// - When conservative `BallClearance` bounds fail (e.g. floor-rolling ball `Expanding` sphere) or
///   `need_ball` is requested, `ball_arena` lazily caches the ball trajectory `[ball_0..=ball_n]`
///   so non-touching rollouts (`> EXACT_BALL_CLEAR_R`) still execute on `FreeAirCar` / `FastPlaneCar` / `FastMeshCar`.
/// - Chassis-contact or near-ball rollouts use `arena`, parking the ball sleeping whenever tight directional
///   motion bounds prove the car stays on a single surface and cannot contact the ball.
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
}

impl Scratch {
    fn new(hitbox: Hitbox) -> Self {
        let hitbox_config = hitbox.config();
        let fast_plane_cfg = FastPlaneConfig::for_config(hitbox_config);
        let mut arena = Arena::new_with_config(make_scratch_arena_config());
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        arena.add_car(Team::Blue, hitbox_config);
        let mesh_world = if arena.game_mode() == GameMode::Soccar {
            soccar_static_world()
        } else {
            None
        };

        Self {
            arena,
            ball_arena: None,
            ball_cache_key: None,
            ball_cache: Vec::new(),
            cached_ball_end: None,
            hitbox_config,
            fast_plane_cfg,
            mesh_world,
            ball_parked: false,
            fast_car: None,
            fast_car_probe: false,
            fast_cont: None,
            fast_prefix: Vec::new(),
            fast_start_cache: [None; 2],
            prefix: PrefixCache::new(false),
            probe_prefix: PrefixCache::new(true),
            bullet_base_snap: BulletBaseSnap::new(),
            arena_probe: false,
            last_sim_tick: 0,
            last_orig_hit: None,
        }
    }

    #[inline]
    fn fast_start(&mut self, seed: &SeedState) -> Option<FastCar> {
        if let Some(entry) = self.fast_start_cache[0]
            && entry.sim_tick == seed.sim_tick
            && car_state_bits_eq(&entry.car, &seed.car)
        {
            return entry.fast;
        }
        if let Some(entry) = self.fast_start_cache[1]
            && entry.sim_tick == seed.sim_tick
            && car_state_bits_eq(&entry.car, &seed.car)
        {
            self.fast_start_cache.swap(0, 1);
            return entry.fast;
        }
        let fast = FastCar::start(seed.car, &self.fast_plane_cfg, self.mesh_world);
        self.fast_start_cache[1] = self.fast_start_cache[0];
        self.fast_start_cache[0] = Some(FastStartEntry {
            sim_tick: seed.sim_tick,
            car: seed.car,
            fast,
        });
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
    fn has_prefix_impl<const PROBE: bool>(&self, seed: &SeedState, tape: &[Controls]) -> bool {
        let p = self.prefix_ref::<PROBE>();
        p.valid
            && p.probe == PROBE
            && p.kind != PrefixKind::None
            && p.sim_tick == seed.sim_tick
            && p.tape.len() >= tape.len()
            && car_state_bits_eq(&p.car, &seed.car)
            && first_diff_controls(&p.tape, tape) == tape.len()
    }

    #[inline]
    fn has_prefix(&self, seed: &SeedState, tape: &[Controls]) -> bool {
        self.has_prefix_impl::<false>(seed, tape)
    }

    #[inline]
    fn has_prefix_probe(&self, seed: &SeedState, tape: &[Controls]) -> bool {
        self.has_prefix_impl::<true>(seed, tape)
    }

    #[inline]
    fn verify_prefix_ball_clear(
        &mut self,
        seed: &SeedState,
        guard: &mut BallGuard,
        out: &[CarState],
    ) -> bool {
        if guard.exact {
            return out
                .iter()
                .enumerate()
                .all(|(idx, st)| ball_cache_clear_at(&self.ball_cache, st.phys.pos, idx + 1));
        }
        if matches!(guard.clr, BallClearance::Clear) {
            return true;
        }
        for (idx, st) in out.iter().enumerate() {
            if !self.check_ball_clear(seed, guard, &out[..idx], st.phys.pos, idx + 1) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn has_warm_ball_cache(&self, ball: &BallState, steps: usize) -> bool {
        self.ball_cache.len() > steps
            && self
                .ball_cache_key
                .is_some_and(|key| key == BallCacheKey::from_ball(ball))
    }

    fn ensure_ball_cache(&mut self, ball: BallState, steps: usize) {
        let key = BallCacheKey::from_ball(&ball);
        let needed = steps + 1;
        let hitbox_config = self.hitbox_config;
        if self.ball_cache_key == Some(key) {
            if self.ball_cache.len() >= needed {
                return;
            }
            let arena = self
                .ball_arena
                .get_or_insert_with(|| make_ball_cache_arena(hitbox_config));
            self.ball_cache.reserve(needed - self.ball_cache.len());
            while self.ball_cache.len() < needed {
                arena.step_tick();
                self.ball_cache.push(*arena.get_ball_state());
            }
            return;
        }
        self.ball_cache_key = None;
        let mut fresh = false;
        let arena = self.ball_arena.get_or_insert_with(|| {
            fresh = true;
            make_ball_cache_arena(hitbox_config)
        });
        if !fresh {
            // `clear_persistent_manifolds()` does not clear `AxisSweep3`'s retained
            // `overlapping_pair_array`. Resetting the ball proxy to `BallState::DEFAULT`
            // (`(0, 0, REST_Z)`, clear of all 16 Soccar `.cmf` AABBs) drops stale corner/mesh
            // pairs from prior cached trajectories so every cache miss sweeps from the same
            // canonical `[(ball, Floor)]` pair list as a fresh arena.
            // Note: in a 1-car `Arena`, an active car's simultaneous broadphase pair removal uses
            // swap-with-last (`overlapping_pair_cache.rs:74-107`), and teleporting from a different
            // prior ball pose directly onto a 2+ static-body seam sweeps `X -> Y -> Z` in
            // pose-dependent order (`axis_sweep.rs:289-321`), which can still affect retained pair
            // order on simultaneous multi-static overlaps.
            arena.set_ball_state(BallState::DEFAULT);
            arena.refresh_car_contacts(0);
        }
        arena.clear_persistent_manifolds();
        arena.set_ball_state(ball);
        self.ball_cache.clear();
        self.ball_cache.reserve(needed);
        self.ball_cache.push(*arena.get_ball_state());
        for _ in 0..steps {
            arena.step_tick();
            self.ball_cache.push(*arena.get_ball_state());
        }
        self.ball_cache_key = Some(key);
    }

    #[inline]
    fn try_enable_exact_ball(
        &mut self,
        ball: &BallState,
        start_car_pos: Vec3A,
        steps: usize,
    ) -> bool {
        let dist_sq = (start_car_pos - ball.phys.pos).length_squared();
        if !ball_state_is_finite(ball)
            || !dist_sq.is_finite()
            || ball.activation_state == ActivationState::WantsDeactivation
            || dist_sq <= EXACT_BALL_CLEAR_R_SQ
        {
            return false;
        }
        self.ensure_ball_cache(*ball, steps);
        ball_cache_clear_at(&self.ball_cache, start_car_pos, 0)
    }

    fn init_ball_guard(
        &mut self,
        seed: &SeedState,
        total_steps: usize,
        need_ball: bool,
        can_boost: bool,
        can_jump: bool,
        may_use_mesh: bool,
    ) -> Option<BallGuard> {
        if need_ball {
            return self
                .try_enable_exact_ball(&seed.ball, seed.car.phys.pos, total_steps)
                .then_some(BallGuard {
                    clr: BallClearance::Unknown,
                    exact: true,
                    cache_steps: total_steps,
                });
        }
        let mut clr = BallClearance::new(&seed.car, &seed.ball, total_steps, can_boost, can_jump);
        if matches!(clr, BallClearance::Clear) {
            if !may_use_mesh
                || !ball_can_touch_any_surface(
                    &seed.car,
                    &seed.ball,
                    total_steps,
                    can_boost,
                    can_jump,
                )
            {
                return Some(BallGuard {
                    clr,
                    exact: false,
                    cache_steps: total_steps,
                });
            }
            // Directional `car_motion_aabb` does not capture centripetal velocity redirection on
            // curved ramps/corners (e.g. horizontal `vx` turned into `vz` up a ramp), so guard
            // per tick against the isotropic ball bound using the actual simulated `car_pos`.
            clr = BallClearance::Expanding {
                bp: seed.ball.phys.pos,
                spd: seed.ball.phys.vel.length().min(6000.0),
            };
        }
        if self.has_warm_ball_cache(&seed.ball, total_steps) {
            return ball_cache_clear_at(&self.ball_cache, seed.car.phys.pos, 0).then_some(
                BallGuard {
                    clr,
                    exact: true,
                    cache_steps: total_steps,
                },
            );
        }
        if clr.is_clear_at(seed.car.phys.pos, 0) {
            return Some(BallGuard {
                clr,
                exact: false,
                cache_steps: total_steps,
            });
        }
        self.try_enable_exact_ball(&seed.ball, seed.car.phys.pos, total_steps)
            .then_some(BallGuard {
                clr,
                exact: true,
                cache_steps: total_steps,
            })
    }

    #[inline]
    fn check_ball_clear(
        &mut self,
        seed: &SeedState,
        guard: &mut BallGuard,
        prev_states: &[CarState],
        car_pos: Vec3A,
        step: usize,
    ) -> bool {
        if guard.exact {
            return ball_cache_clear_at(&self.ball_cache, car_pos, step);
        }
        if guard.clr.is_clear_at(car_pos, step) {
            return true;
        }
        if !self.try_enable_exact_ball(&seed.ball, seed.car.phys.pos, guard.cache_steps) {
            return false;
        }
        if prev_states.len() != step.saturating_sub(1) {
            return false;
        }
        for (idx, st) in prev_states.iter().enumerate() {
            if !ball_cache_clear_at(&self.ball_cache, st.phys.pos, idx + 1) {
                return false;
            }
        }
        if !ball_cache_clear_at(&self.ball_cache, car_pos, step) {
            return false;
        }
        guard.exact = true;
        true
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
        can_boost: bool,
        can_jump: bool,
        save_snap: bool,
    ) -> &mut Arena {
        self.fast_car = None;
        self.fast_cont = None;
        self.cached_ball_end = None;
        self.last_sim_tick = seed.sim_tick;
        self.last_orig_hit = seed.car.last_extra_hit_tick;
        let use_sleep = !need_ball
            && !ball_can_touch_any_surface(&seed.car, &seed.ball, total_steps, can_boost, can_jump);
        let ball_key = (!use_sleep).then(|| BallCacheKey::from_ball(&seed.ball));
        if self.bullet_base_snap.valid
            && self.bullet_base_snap.use_sleep == use_sleep
            && self.bullet_base_snap.sim_tick == seed.sim_tick
            && self.bullet_base_snap.extra_hit_age == seed.extra_hit_age
            && self.bullet_base_snap.ball_key == ball_key
            && car_state_bits_eq(&self.bullet_base_snap.car, &seed.car)
        {
            self.arena.restore_snapshot(&self.bullet_base_snap.snap);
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
            self.arena.seed_car_state(0, car);
        } else {
            self.arena.set_ball_state(seed.ball);
            if self.ball_parked {
                self.ball_parked = false;
                // Refresh ball broadphase AABB immediately after unparking so tick-0 wheel rays see it.
                self.arena.refresh_car_contact_state(0);
            }
            self.arena.seed_car_state(0, car);
        }
        self.arena.refresh_car_sticky_gate(0);
        if save_snap {
            self.arena.save_snapshot(&mut self.bullet_base_snap.snap);
            self.bullet_base_snap.valid = true;
            self.bullet_base_snap.sim_tick = seed.sim_tick;
            self.bullet_base_snap.extra_hit_age = seed.extra_hit_age;
            self.bullet_base_snap.car = seed.car;
            self.bullet_base_snap.ball_key = ball_key;
            self.bullet_base_snap.use_sleep = use_sleep;
        }
        &mut self.arena
    }

    /// The car's states after each of `steps` ticks from `start` (an update's car, body and all) placed at row
    /// `from`, with the rows' controls; `None` when a row is missing.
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
        self.roll_seed_into(frames, p, seed, from, steps, &mut states)
            .then_some(states)
    }

    fn roll_seed_into(
        &mut self,
        frames: &[Frame],
        p: usize,
        seed: SeedState,
        from: usize,
        steps: usize,
        out: &mut Vec<CarState>,
    ) -> bool {
        self.roll_seed_into_inner::<false>(frames, p, seed, from, steps, out)
    }

    fn roll_seed_into_probe(
        &mut self,
        frames: &[Frame],
        p: usize,
        seed: SeedState,
        from: usize,
        steps: usize,
        out: &mut Vec<CarState>,
    ) -> bool {
        self.roll_seed_into_inner::<true>(frames, p, seed, from, steps, out)
    }

    fn roll_seed_into_inner<const PROBE: bool>(
        &mut self,
        frames: &[Frame],
        p: usize,
        seed: SeedState,
        from: usize,
        steps: usize,
        out: &mut Vec<CarState>,
    ) -> bool {
        let mut can_boost = false;
        let mut can_jump = false;
        for step in 0..steps {
            let Some(car) = car_at(frames, from + step, p) else {
                return false;
            };
            can_boost |= car.controls.boost;
            can_jump |= car.controls.jump;
        }
        let mut ball_blocked = false;
        if FreeAirCar::can_start(&seed.car)
            && in_free_air_oriented(
                seed.car.phys.pos,
                seed.car.phys.rot_mat,
                &self.hitbox_config,
            )
        {
            if let Some(mut guard) =
                self.init_ball_guard(&seed, steps, false, can_boost, can_jump, false)
            {
                let mut fast = FreeAirCar::new(seed.car, self.hitbox_config);
                out.clear();
                out.reserve(steps);
                let mut ok = true;
                for step in 0..steps {
                    let car = car_at(frames, from + step, p).expect("checked above");
                    let ctrl = restore::controls(&car.controls);
                    if PROBE {
                        fast.step_tick_probe(ctrl);
                    } else {
                        fast.step_tick(ctrl);
                    }
                    if !in_free_air_oriented(
                        fast.state.phys.pos,
                        fast.state.phys.rot_mat,
                        &self.hitbox_config,
                    ) {
                        ok = false;
                        break;
                    }
                    if !self.check_ball_clear(&seed, &mut guard, out, fast.state.phys.pos, step + 1)
                    {
                        ok = false;
                        ball_blocked = true;
                        break;
                    }
                    out.push(fast.state);
                }
                if ok {
                    self.fast_car = None;
                    self.fast_cont = None;
                    self.cached_ball_end = None;
                    return true;
                }
            } else {
                ball_blocked = true;
            }
        }
        if !ball_blocked
            && let Some(mut fast) = self.fast_start(&seed)
            && let Some(mut guard) = self.init_ball_guard(
                &seed,
                steps,
                false,
                can_boost,
                can_jump,
                self.mesh_world.is_some(),
            )
        {
            out.clear();
            out.reserve(steps);
            let mut ok = true;
            for step in 0..steps {
                let car = car_at(frames, from + step, p).expect("checked above");
                if !fast.step_tick_impl::<PROBE>(
                    &self.fast_plane_cfg,
                    self.mesh_world,
                    restore::controls(&car.controls),
                ) || !self.check_ball_clear(
                    &seed,
                    &mut guard,
                    out,
                    fast.state().phys.pos,
                    step + 1,
                ) {
                    ok = false;
                    break;
                }
                out.push(*fast.state());
            }
            if ok {
                self.fast_car = None;
                self.fast_cont = None;
                self.cached_ball_end = None;
                return true;
            }
        }
        let orig_hit = seed.car.last_extra_hit_tick;
        let sim_start = seed.sim_tick;
        let arena = self.seed_for_roll(seed, steps, false, can_boost, can_jump, false);
        out.clear();
        out.reserve(steps);
        for step in 0..steps {
            let car = car_at(frames, from + step, p).expect("checked above");
            let dst_tick = sim_start + step as u64 + 1;
            out.push(step_arena_car::<PROBE>(
                arena,
                &car.controls,
                dst_tick,
                orig_hit,
            ));
        }
        self.arena_probe = PROBE;
        self.last_sim_tick = sim_start + steps as u64;
        true
    }

    fn roll_tape_seed_into(&mut self, seed: SeedState, tape: &[Controls], out: &mut Vec<CarState>) {
        self.roll_tape_opt(seed, tape, tape.len(), false, out);
    }

    fn roll_tape_seed_into_probe(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        out: &mut Vec<CarState>,
    ) -> ProbeBackend {
        self.roll_tape_opt_inner::<true>(seed, tape, tape.len(), false, false, None, out)
            .expect("unpinned probe roll always completes")
    }

    fn roll_tape_seed_into_probe_pinned(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        backend: ProbeBackend,
        out: &mut Vec<CarState>,
    ) -> bool {
        self.roll_tape_opt_inner::<true>(seed, tape, tape.len(), false, false, Some(backend), out)
            .is_some()
    }

    fn roll_tape_record_prefix(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        out: &mut Vec<CarState>,
    ) {
        self.roll_tape_opt_inner::<false>(seed, tape, total_steps, need_ball, true, None, out);
    }

    fn roll_tape_record_prefix_probe(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        out: &mut Vec<CarState>,
    ) -> ProbeBackend {
        self.roll_tape_opt_inner::<true>(seed, tape, total_steps, need_ball, true, None, out)
            .expect("unpinned probe roll always completes")
    }

    fn roll_tape_opt(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        out: &mut Vec<CarState>,
    ) {
        self.roll_tape_opt_inner::<false>(seed, tape, total_steps, need_ball, false, None, out);
    }

    fn roll_tape_opt_probe(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        out: &mut Vec<CarState>,
    ) {
        self.roll_tape_opt_inner::<true>(seed, tape, total_steps, need_ball, false, None, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_tape_opt_inner<const PROBE: bool>(
        &mut self,
        seed: SeedState,
        tape: &[Controls],
        total_steps: usize,
        need_ball: bool,
        record_prefix: bool,
        pin: Option<ProbeBackend>,
        out: &mut Vec<CarState>,
    ) -> Option<ProbeBackend> {
        let allow_air = matches!(pin, None | Some(ProbeBackend::FreeAir));
        let allow_surface = matches!(pin, None | Some(ProbeBackend::Surface));
        let allow_bullet = matches!(pin, None | Some(ProbeBackend::Bullet));
        let (can_boost, can_jump) = if total_steps == tape.len() {
            tape_action_flags(tape)
        } else {
            (true, true)
        };
        let cache_steps = total_steps.max(tape.len());
        let exact_cached = record_prefix && self.has_prefix_impl::<PROBE>(&seed, tape);
        let record_prefix = record_prefix && !exact_cached;
        if record_prefix {
            let p = self.prefix_mut::<PROBE>();
            p.valid = false;
            p.kind = PrefixKind::None;
        }
        let (prefix_match, first_diff) = if exact_cached {
            (true, tape.len())
        } else if !record_prefix {
            let p = self.prefix_ref::<PROBE>();
            if p.valid
                && p.probe == PROBE
                && p.sim_tick == seed.sim_tick
                && car_state_bits_eq(&p.car, &seed.car)
            {
                (true, first_diff_controls(&p.tape, tape))
            } else {
                (false, 0)
            }
        } else {
            (false, 0)
        };
        let air_doomed = prefix_match
            && self
                .prefix_ref::<PROBE>()
                .air_bail_step
                .is_some_and(|b| first_diff > b);
        let fast_doomed = prefix_match
            && self
                .prefix_ref::<PROBE>()
                .fast_bail_step
                .is_some_and(|b| first_diff > b);
        let mut air_bail: Option<usize> = None;
        let mut fast_bail: Option<usize> = None;
        let mut ball_blocked = false;
        if allow_air
            && !air_doomed
            && FreeAirCar::can_start(&seed.car)
            && in_free_air_oriented(
                seed.car.phys.pos,
                seed.car.phys.rot_mat,
                &self.hitbox_config,
            )
        {
            if total_steps == tape.len() {
                if let Some(mut guard) =
                    self.init_ball_guard(&seed, cache_steps, need_ball, can_boost, can_jump, false)
                {
                    let resume_k =
                        if prefix_match && self.prefix_ref::<PROBE>().kind == PrefixKind::Air {
                            first_diff
                                .min(self.prefix_ref::<PROBE>().air_snaps.len())
                                .min(tape.len())
                        } else {
                            0
                        };
                    let mut fast = if resume_k > 0 {
                        self.prefix_ref::<PROBE>().air_snaps[resume_k - 1]
                    } else {
                        FreeAirCar::new(seed.car, self.hitbox_config)
                    };
                    out.clear();
                    out.reserve(tape.len());
                    if resume_k > 0 {
                        out.extend_from_slice(&self.prefix_ref::<PROBE>().states[..resume_k]);
                    }
                    if record_prefix {
                        let p = self.prefix_mut::<PROBE>();
                        p.air_snaps.clear();
                        p.air_snaps.reserve(tape.len());
                    }
                    let mut ok =
                        resume_k == 0 || self.verify_prefix_ball_clear(&seed, &mut guard, out);
                    if !ok {
                        ball_blocked = true;
                    } else {
                        for (step, controls) in tape.iter().enumerate().skip(resume_k) {
                            let ctrl = restore::controls(controls);
                            if PROBE {
                                fast.step_tick_probe(ctrl);
                            } else {
                                fast.step_tick(ctrl);
                            }
                            if !in_free_air_oriented(
                                fast.state.phys.pos,
                                fast.state.phys.rot_mat,
                                &self.hitbox_config,
                            ) {
                                ok = false;
                                air_bail = Some(step);
                                break;
                            }
                            if !self.check_ball_clear(
                                &seed,
                                &mut guard,
                                out,
                                fast.state.phys.pos,
                                step + 1,
                            ) {
                                ok = false;
                                ball_blocked = true;
                                break;
                            }
                            out.push(fast.state);
                            if record_prefix {
                                self.prefix_mut::<PROBE>().air_snaps.push(fast);
                            }
                        }
                    }
                    if ok {
                        if record_prefix {
                            self.prefix_mut::<PROBE>().store_success(
                                PROBE,
                                &seed,
                                tape,
                                out,
                                PrefixKind::Air,
                                None,
                            );
                        }
                        self.fast_car = None;
                        self.fast_cont = None;
                        self.cached_ball_end = need_ball.then(|| self.ball_cache[tape.len()]);
                        return Some(ProbeBackend::FreeAir);
                    }
                } else {
                    ball_blocked = true;
                }
            } else if !need_ball
                && !ball_can_touch_tight(&seed.car, &seed.ball, total_steps, true, true)
                && car_motion_aabb(&seed.car, total_steps, true, true)
                    .is_some_and(|(mn, mx)| aabb_in_free_air_interior(mn, mx))
            {
                let resume_k = if prefix_match && self.prefix_ref::<PROBE>().kind == PrefixKind::Air
                {
                    first_diff
                        .min(self.prefix_ref::<PROBE>().air_snaps.len())
                        .min(tape.len())
                } else {
                    0
                };
                let mut fast = if resume_k > 0 {
                    self.prefix_ref::<PROBE>().air_snaps[resume_k - 1]
                } else {
                    FreeAirCar::new(seed.car, self.hitbox_config)
                };
                out.clear();
                out.reserve(tape.len());
                if resume_k > 0 {
                    out.extend_from_slice(&self.prefix_ref::<PROBE>().states[..resume_k]);
                }
                for controls in tape.iter().skip(resume_k) {
                    let ctrl = restore::controls(controls);
                    if PROBE {
                        fast.step_tick_probe(ctrl);
                    } else {
                        fast.step_tick(ctrl);
                    }
                    out.push(fast.state);
                }
                self.fast_car = Some(fast);
                self.fast_car_probe = PROBE;
                self.fast_cont = None;
                self.cached_ball_end = None;
                return Some(ProbeBackend::FreeAir);
            }
        }
        if allow_surface && !ball_blocked && !fast_doomed {
            let resume_k = if prefix_match && self.prefix_ref::<PROBE>().kind == PrefixKind::Surface
            {
                first_diff
                    .min(self.prefix_ref::<PROBE>().surface_snaps.len())
                    .min(tape.len())
            } else {
                0
            };
            let start_fast = if resume_k > 0 {
                Some(self.prefix_ref::<PROBE>().surface_snaps[resume_k - 1])
            } else if !FastPlaneCar::can_start(&seed.car) {
                None
            } else {
                let d2 = (seed.car.phys.pos - seed.ball.phys.pos).length_squared();
                if need_ball && (!d2.is_finite() || d2 <= EXACT_BALL_CLEAR_R_SQ) {
                    None
                } else {
                    self.fast_start(&seed)
                }
            };
            if let Some(mut fast) = start_fast
                && let Some(mut guard) = self.init_ball_guard(
                    &seed,
                    cache_steps,
                    need_ball,
                    can_boost,
                    can_jump,
                    self.mesh_world.is_some(),
                )
            {
                out.clear();
                out.reserve(tape.len());
                if resume_k > 0 {
                    out.extend_from_slice(&self.prefix_ref::<PROBE>().states[..resume_k]);
                }
                if record_prefix {
                    let p = self.prefix_mut::<PROBE>();
                    p.surface_snaps.clear();
                    p.surface_snaps.reserve(tape.len());
                }
                let mut ok = resume_k == 0 || self.verify_prefix_ball_clear(&seed, &mut guard, out);
                if ok {
                    for (step, controls) in tape.iter().enumerate().skip(resume_k) {
                        if !fast.step_tick_impl::<PROBE>(
                            &self.fast_plane_cfg,
                            self.mesh_world,
                            restore::controls(controls),
                        ) {
                            ok = false;
                            fast_bail = Some(step);
                            break;
                        }
                        if !self.check_ball_clear(
                            &seed,
                            &mut guard,
                            out,
                            fast.state().phys.pos,
                            step + 1,
                        ) {
                            ok = false;
                            break;
                        }
                        out.push(*fast.state());
                        if record_prefix {
                            self.prefix_mut::<PROBE>().surface_snaps.push(fast);
                        }
                    }
                }
                if ok {
                    if record_prefix {
                        self.prefix_mut::<PROBE>().store_success(
                            PROBE,
                            &seed,
                            tape,
                            out,
                            PrefixKind::Surface,
                            air_bail,
                        );
                    }
                    self.fast_car = None;
                    self.cached_ball_end = need_ball.then(|| self.ball_cache[tape.len()]);
                    if total_steps > tape.len() {
                        self.fast_prefix.clear();
                        self.fast_prefix.extend_from_slice(tape);
                        self.fast_cont = Some(FastCont {
                            car: fast,
                            seed,
                            total_steps,
                            guard,
                            need_ball,
                            step_idx: tape.len(),
                            probe: PROBE,
                        });
                    } else {
                        self.fast_cont = None;
                    }
                    return Some(ProbeBackend::Surface);
                }
            }
        }
        if record_prefix && (air_bail.is_some() || fast_bail.is_some()) {
            self.prefix_mut::<PROBE>()
                .store_bail(PROBE, &seed, tape, air_bail, fast_bail);
        }
        if !allow_bullet {
            return None;
        }
        let orig_hit = seed.car.last_extra_hit_tick;
        let sim_start = seed.sim_tick;
        let arena = self.seed_for_roll(seed, total_steps, need_ball, can_boost, can_jump, true);
        out.clear();
        out.reserve(tape.len());
        for (step, controls) in tape.iter().enumerate() {
            let dst_tick = sim_start + step as u64 + 1;
            out.push(step_arena_car::<PROBE>(arena, controls, dst_tick, orig_hit));
        }
        self.arena_probe = PROBE;
        self.last_sim_tick = sim_start + tape.len() as u64;
        Some(ProbeBackend::Bullet)
    }

    fn continue_tape(&mut self, tape: &[Controls], out: &mut Vec<CarState>) {
        self.continue_tape_inner::<false>(tape, out);
    }

    fn continue_tape_probe(&mut self, tape: &[Controls], out: &mut Vec<CarState>) {
        self.continue_tape_inner::<true>(tape, out);
    }

    fn continue_tape_inner<const PROBE: bool>(
        &mut self,
        tape: &[Controls],
        out: &mut Vec<CarState>,
    ) {
        out.reserve(tape.len());
        if let Some(fast) = &mut self.fast_car {
            assert_eq!(
                self.fast_car_probe, PROBE,
                "mixed probe/exact continue_tape"
            );
            for controls in tape {
                let ctrl = restore::controls(controls);
                if PROBE {
                    fast.step_tick_probe(ctrl);
                } else {
                    fast.step_tick(ctrl);
                }
                out.push(fast.state);
            }
            return;
        }
        if let Some(mut cont) = self.fast_cont {
            assert_eq!(cont.probe, PROBE, "mixed probe/exact continue_tape");
            let prefix_len = out.len();
            let base_out = prefix_len.checked_sub(self.fast_prefix.len());
            let cache_steps = cont.total_steps.max(cont.step_idx + tape.len());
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
            cont.total_steps = cache_steps;
            cont.guard.cache_steps = cache_steps;
            if cont.guard.exact {
                self.ensure_ball_cache(cont.seed.ball, cache_steps);
            }
            let mut ok = true;
            for controls in tape {
                cont.step_idx += 1;
                if !cont.car.step_tick_impl::<PROBE>(
                    &self.fast_plane_cfg,
                    self.mesh_world,
                    restore::controls(controls),
                ) {
                    ok = false;
                    break;
                }
                let prev: &[CarState] = match base_out {
                    Some(b) => &out[b..],
                    None => &[],
                };
                if !self.check_ball_clear(
                    &cont.seed,
                    &mut cont.guard,
                    prev,
                    cont.car.state().phys.pos,
                    cont.step_idx,
                ) {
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
            // Rare bailout mid-continuation: replay prefix + suffix on Bullet arena.
            out.truncate(prefix_len.saturating_sub(self.fast_prefix.len()));
            let seed = cont.seed;
            let orig_hit = seed.car.last_extra_hit_tick;
            let sim_start = seed.sim_tick;
            let total_steps = cont.total_steps.max(self.fast_prefix.len() + tape.len());
            let mut prefix = std::mem::take(&mut self.fast_prefix);
            let arena = self.seed_for_roll(seed, total_steps, cont.need_ball, true, true, true);
            let mut step = 0usize;
            for controls in prefix.iter().chain(tape.iter()) {
                step += 1;
                let dst_tick = sim_start + step as u64;
                out.push(step_arena_car::<PROBE>(arena, controls, dst_tick, orig_hit));
            }
            self.arena_probe = PROBE;
            self.last_sim_tick = sim_start + step as u64;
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

/// How far a dodge or double-jump press may move (ticks), and the gain (UU, with a tenth of the velocity's) a
/// move must bring.
const PRESS_REACH: usize = 8;
const PRESS_WORTH: f32 = 0.75;
/// Intervals after a moved edge that are simulated again (a flip lasts about 80 ticks).
const FOLLOW: usize = 16;

/// What `place_presses` did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Presses {
    /// Intervals with a jump edge searched, and edges moved.
    pub presses: usize,
    pub moved: usize,
    /// Intervals with a jump edge left as they are: the car not alone, the rows not reproduced.
    pub crowded: usize,
    pub unlike: usize,
}

/// A press in the air at row `r`: the jump control rises and the car flips or double-jumps in the next row.
fn air_press(frames: &[Frame], p: usize, r: usize) -> bool {
    let (Some(before), Some(here), Some(after)) = (
        r.checked_sub(1).and_then(|b| car_at(frames, b, p)),
        car_at(frames, r, p),
        car_at(frames, r + 1, p),
    ) else {
        return false;
    };
    here.controls.jump
        && !before.controls.jump
        && ((after.internals.has_flipped && !here.internals.has_flipped)
            || (after.internals.has_double_jumped && !here.internals.has_double_jumped))
}

/// Writes `tape` with its press at index `at` moved to index `to` into `out`: the rows between take the controls
/// from before the press (a later press) or from after it (an earlier one), without the jump.
fn moved_tape_into(
    tape: &[Controls],
    at: usize,
    to: usize,
    before: Controls,
    after: Controls,
    out: &mut Vec<Controls>,
) {
    out.clear();
    out.extend_from_slice(tape);
    let released = |mut c: Controls| {
        c.jump = false;
        c
    };
    if to > at {
        let fill = released(if at == 0 { before } else { tape[at - 1] });
        for slot in &mut out[at..to] {
            *slot = fill;
        }
    } else {
        let fill = released(tape.get(at + 1).copied().unwrap_or(after));
        for slot in &mut out[to + 1..=at] {
            *slot = fill;
        }
        if to > 0 {
            out[to - 1].jump = false;
        }
    }
    out[to] = tape[at];
}

/// An edge of the jump control that may move.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    /// A dodge or double-jump press (`air_press`): one tick of jump, with the dodge's direction.
    Air,
    /// The press of a jump from the ground, or its release while the jump still pushes.
    Jump,
}

fn edge_at(frames: &[Frame], p: usize, r: usize) -> Option<Edge> {
    if air_press(frames, p, r) {
        return Some(Edge::Air);
    }
    let (before, here, after) = (
        car_at(frames, r.checked_sub(1)?, p)?,
        car_at(frames, r, p)?,
        car_at(frames, r + 1, p)?,
    );
    let press = here.controls.jump
        && !before.controls.jump
        && here.internals.is_on_ground
        && !here.internals.is_jumping
        && after.internals.is_jumping;
    let release = !here.controls.jump && before.controls.jump && here.internals.is_jumping;
    (press || release).then_some(Edge::Jump)
}

/// The first edge of the rows `a..b` of car `p`, without allocating.
fn first_edge(frames: &[Frame], p: usize, a: usize, b: usize) -> Option<(usize, Edge)> {
    (a..b).find_map(|r| edge_at(frames, p, r).map(|edge| (r, edge)))
}

/// The edges of the rows `a..b` of car `p`, in order.
fn edges(frames: &[Frame], p: usize, a: usize, b: usize) -> Vec<(usize, Edge)> {
    (a..b)
        .filter_map(|r| edge_at(frames, p, r).map(|edge| (r, edge)))
        .collect()
}

/// Writes `tape` with the jump edge at index `at` moved to index `to` into `out`: only the jump control changes.
fn moved_edge_into(tape: &[Controls], at: usize, to: usize, out: &mut Vec<Controls>) {
    let after = tape[at].jump;
    out.clear();
    out.extend_from_slice(tape);
    if to > at {
        for slot in &mut out[at..to] {
            slot.jump = !after;
        }
    } else {
        for slot in &mut out[to..at] {
            slot.jump = after;
        }
    }
}

fn jump_flags(state: &CarState) -> [bool; 3] {
    [state.has_jumped, state.has_flipped, state.has_double_jumped]
}

/// Places the jump presses and releases of a car that is alone between two updates (a jump from the ground, a
/// dodge, a double jump) at the ticks that bring the car closest to the second update (its position, and a tenth
/// of its velocity), one edge after the other: the conversion's fits place some of them from an update further
/// back, or not at all. The interval's rows are simulated again with the moved edges, and the rows of the
/// following intervals while the jump or the flight lasts and the car stays alone.
pub(crate) fn place_presses(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    seen: &mut Seen,
    ws: &mut Workspace,
) -> Presses {
    let mut done = Presses::default();
    let mut rolled_buf = std::mem::take(&mut ws.rolled_buf);
    let mut tried_buf = std::mem::take(&mut ws.tried_buf);
    let mut updates = std::mem::take(&mut ws.updates_buf);
    let mut now = std::mem::take(&mut ws.marks_buf);
    let mut now_after = std::mem::take(&mut ws.marks_after_buf);
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut updates);
        marks_into(frames, p, &mut now);
        let p_gen = ws.ver_gen();
        let mut moved_any = false;
        for i in 0..updates.len().saturating_sub(1) {
            let (a, b) = (updates[i], updates[i + 1]);
            if !changed(
                seen.get(p),
                &now,
                a.saturating_sub(PRESS_REACH),
                b + PRESS_REACH,
            ) {
                continue;
            }
            let found = edges(frames, p, a, b);
            let left_rel = a
                .checked_sub(1)
                .and_then(|r| car_at(frames, r, p))
                .is_some_and(|c| c.controls.jump)
                && car_at(frames, a, p).is_some_and(|c| !c.controls.jump && c.internals.is_jumping);
            let right_rel = b > a
                && car_at(frames, b - 1, p).is_some_and(|c| c.controls.jump)
                && car_at(frames, b, p).is_some_and(|c| !c.controls.jump)
                && (car_at(frames, b - 1, p).is_some_and(|c| c.internals.is_jumping)
                    || car_at(frames, b, p).is_some_and(|c| c.internals.is_jumping));
            if found.is_empty() && !left_rel && !right_rel {
                continue;
            }
            if !alone(frames, p, a, b, PRESSES) {
                done.crowded += 1;
                continue;
            }
            let mut tape: Vec<Controls> = (a..b)
                .map(|row| car_at(frames, row, p).expect("alone").controls)
                .collect();
            let start = *car_at(frames, a, p).expect("alone");
            let target = *car_at(frames, b, p).expect("alone");
            let Some(start_seed) = Scratch::prepare_seed(frames, &start, a) else {
                continue;
            };
            let need_ball_b = min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST;
            ws.scratches[p].roll_tape_record_prefix(
                start_seed,
                &tape,
                b - a,
                need_ball_b,
                &mut rolled_buf,
            );
            let mut states = rolled_buf.clone();
            let ball_limit_b =
                need_ball_b.then(|| ball_error(&ws.scratches[p].ball_state(), &frames[b]) + 1.0);
            let last = car_at(frames, b - 1, p).expect("alone");
            let kind = jump_flags(&states[b - a - 1]);
            let wanted = car_jumps(&target);
            if (states[b - a - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME
                || kind != wanted
                || !flip_dir_ok(&states[b - a - 1], &target)
            {
                done.unlike += 1;
                continue;
            }
            done.presses += 1;
            struct PressLookahead {
                c: usize,
                tape_bc: Vec<Controls>,
                target_c: Car,
                wanted_c: [bool; 3],
                ball_limit_c: Option<f32>,
            }
            // Optional 2-interval open-loop lookahead `[a -> b -> c]` when `[b, c]` is clean and press-free.
            let lookahead_built: Option<(PressLookahead, Option<f32>)> = (|| {
                let c = *updates.get(i + 2)?;
                if c - a > LONGEST
                    || !alone(frames, p, b, c, PRESSES)
                    || !edges(frames, p, b, c).is_empty()
                {
                    return None;
                }
                let tape_bc: Vec<Controls> = (b..c)
                    .map(|row| car_at(frames, row, p).expect("alone").controls)
                    .collect();
                let target_c = *car_at(frames, c, p)?;
                let target_seed = Scratch::prepare_seed(frames, &target, b)?;
                ws.scratches[p].roll_tape_seed_into(target_seed, &tape_bc, &mut rolled_buf);
                let last_c = car_at(frames, c - 1, p)?;
                if (rolled_buf[c - b - 2].phys.pos - Vec3A::from(last_c.body.position)).length()
                    >= SAME
                {
                    return None;
                }
                let wanted_c = car_jumps(&target_c);
                if jump_flags(&rolled_buf[c - b - 1]) != wanted_c
                    || !flip_dir_ok(&rolled_buf[c - b - 1], &target_c)
                {
                    return None;
                }
                let need_ball_c = min_ball_dist(frames, p, a, c) < BALL_GUARD_DIST;
                ws.scratches[p].roll_tape_opt(
                    start_seed,
                    &tape,
                    c - a,
                    need_ball_c,
                    &mut rolled_buf,
                );
                ws.scratches[p].continue_tape(&tape_bc, &mut rolled_buf);
                let ball_limit_c = need_ball_c
                    .then(|| ball_error(&ws.scratches[p].ball_state(), &frames[c]) + 1.0);
                let end_b = &rolled_buf[b - a - 1];
                let end_c = &rolled_buf[c - a - 1];
                let init_cost = if jump_flags(end_b) == kind
                    && flip_dir_ok(end_b, &target)
                    && ball_limit_c.is_none_or(f32::is_finite)
                    && jump_flags(end_c) == wanted_c
                    && flip_dir_ok(end_c, &target_c)
                {
                    let cb = press_error(end_b, &target);
                    let cc = press_error(end_c, &target_c);
                    let tot = cb + 0.5 * cc;
                    (cb.is_finite() && tot.is_finite()).then_some(tot)
                } else {
                    None
                };
                Some((
                    PressLookahead {
                        c,
                        tape_bc,
                        target_c,
                        wanted_c,
                        ball_limit_c,
                    },
                    init_cost,
                ))
            })();
            let (lookahead, la_init_cost) = match lookahead_built {
                Some((la, ic)) => (Some(la), ic),
                None => (None, None),
            };
            let mut cur_cost = if lookahead.is_some() {
                la_init_cost.unwrap_or_else(|| press_error(&states[b - a - 1], &target))
            } else {
                press_error(&states[b - a - 1], &target)
            };
            if cur_cost <= PRESS_WORTH {
                continue;
            }
            let eval_press = |scratch: &mut Scratch,
                              candidate: &[Controls],
                              max_cost: f32,
                              out: &mut Vec<CarState>|
             -> Option<f32> {
                let (tot_steps, nb) = match &lookahead {
                    Some(la) => (la.c - a, la.ball_limit_c.is_some()),
                    None => (b - a, ball_limit_b.is_some()),
                };
                scratch.roll_tape_opt(start_seed, candidate, tot_steps, nb, out);
                let end_b = &out[b - a - 1];
                if jump_flags(end_b) != kind || !flip_dir_ok(end_b, &target) {
                    return None;
                }
                let cost_b = press_error(end_b, &target);
                if !cost_b.is_finite() {
                    return None;
                }
                if let Some(la) = &lookahead {
                    if cost_b > max_cost + 1e-4 {
                        return None;
                    }
                    scratch.continue_tape(&la.tape_bc, out);
                    if let Some(lim) = la.ball_limit_c
                        && ball_error(&scratch.ball_state(), &frames[la.c]) > lim
                    {
                        return None;
                    }
                    let end_c = &out[la.c - a - 1];
                    if jump_flags(end_c) != la.wanted_c || !flip_dir_ok(end_c, &la.target_c) {
                        return None;
                    }
                    let cost = cost_b + 0.5 * press_error(end_c, &la.target_c);
                    out.truncate(b - a);
                    cost.is_finite().then_some(cost)
                } else {
                    if let Some(lim) = ball_limit_b
                        && ball_error(&scratch.ball_state(), &frames[b]) > lim
                    {
                        return None;
                    }
                    Some(cost_b)
                }
            };
            let orig_last_jump = tape[b - a - 1].jump;
            let before = a
                .checked_sub(1)
                .and_then(|r| car_at(frames, r, p))
                .map_or(tape[0], |c| c.controls);
            let mut places: Vec<usize> = found.iter().map(|(r, _)| r - a).collect();
            let mut changed = false;
            for (k, (_, edge)) in found.iter().enumerate() {
                let at = places[k];
                // An edge stays between its neighbours; a trailing jump release may reach `b` if jump is off at `b`.
                let lo =
                    if k == 0 { 0 } else { places[k - 1] + 1 }.max(at.saturating_sub(PRESS_REACH));
                let can_reach_b = *edge == Edge::Jump
                    && !tape[at].jump
                    && !target.controls.jump
                    && k + 1 == places.len();
                let hi_bound = if k + 1 == places.len() {
                    b - a + usize::from(can_reach_b)
                } else {
                    places[k + 1]
                };
                let hi = hi_bound.min(at + PRESS_REACH + 1);
                let mut best: Option<(usize, f32, Vec<Controls>, Vec<CarState>)> = None;
                let mut least = cur_cost - PRESS_WORTH;
                for to in lo..hi {
                    if to == at {
                        continue;
                    }
                    match edge {
                        Edge::Air => {
                            moved_tape_into(&tape, at, to, before, target.controls, &mut tried_buf);
                        }
                        Edge::Jump => moved_edge_into(&tape, at, to, &mut tried_buf),
                    }
                    // Never create a phantom rising jump edge at `b`.
                    if target.controls.jump && orig_last_jump && !tried_buf[b - a - 1].jump {
                        continue;
                    }
                    let pen = PRICE * to.abs_diff(at) as f32;
                    let Some(raw_cost) = eval_press(
                        &mut ws.scratches[p],
                        &tried_buf,
                        least - pen,
                        &mut rolled_buf,
                    ) else {
                        continue;
                    };
                    let cost = raw_cost + pen;
                    if cost < least {
                        least = cost;
                        best = Some((to, raw_cost, tried_buf.clone(), rolled_buf.clone()));
                    }
                }
                if let Some((to, raw_cost, moved, rolled)) = best {
                    places[k] = to;
                    cur_cost = raw_cost;
                    tape = moved;
                    states = rolled;
                    changed = true;
                    done.moved += 1;
                    if k + 1 < found.len() {
                        ws.scratches[p].roll_tape_record_prefix(
                            start_seed,
                            &tape,
                            b - a,
                            false,
                            &mut rolled_buf,
                        );
                    }
                }
            }
            // Right-boundary jump release pull: when jump is still held at `b - 1` and drops at `b` while
            // `is_jumping`, try releasing earlier inside `[a, b)` without touching the jump press itself.
            let len = b - a;
            if tape[len - 1].jump && !target.controls.jump && states[len - 1].is_jumping {
                if changed && !ws.scratches[p].has_prefix(&start_seed, &tape) {
                    ws.scratches[p].roll_tape_record_prefix(
                        start_seed,
                        &tape,
                        len,
                        false,
                        &mut rolled_buf,
                    );
                }
                let mut run_start = len - 1;
                while run_start > 0 && tape[run_start - 1].jump {
                    run_start -= 1;
                }
                let min_to = if run_start > 0 || !before.jump {
                    run_start + 1
                } else {
                    0
                };
                let lo = min_to.max(len.saturating_sub(PRESS_REACH));
                let mut best: Option<(f32, Vec<Controls>, Vec<CarState>)> = None;
                let mut least = cur_cost - PRESS_WORTH;
                for to in lo..len {
                    tried_buf.clear();
                    tried_buf.extend_from_slice(&tape);
                    for slot in &mut tried_buf[to..len] {
                        slot.jump = false;
                    }
                    let pen = PRICE * (len - to) as f32;
                    let Some(raw_cost) = eval_press(
                        &mut ws.scratches[p],
                        &tried_buf,
                        least - pen,
                        &mut rolled_buf,
                    ) else {
                        continue;
                    };
                    let cost = raw_cost + pen;
                    if cost < least {
                        least = cost;
                        best = Some((raw_cost, tried_buf.clone(), rolled_buf.clone()));
                    }
                }
                if let Some((raw_cost, moved, rolled)) = best {
                    cur_cost = raw_cost;
                    tape = moved;
                    states = rolled;
                    changed = true;
                    done.moved += 1;
                }
            }
            // Left-boundary jump release push: when jump dropped right at `a` while `is_jumping`, try holding
            // it longer into `0..to` without merging into a later jump/dodge press.
            if before.jump && !tape[0].jump && start.internals.is_jumping {
                let mut run_end = 0;
                while run_end < len && !tape[run_end].jump {
                    run_end += 1;
                }
                let max_to = if run_end < len {
                    run_end.saturating_sub(1)
                } else if target.controls.jump {
                    len.saturating_sub(1)
                } else {
                    len
                };
                let hi = max_to.min(PRESS_REACH);
                let mut best: Option<(f32, Vec<Controls>, Vec<CarState>)> = None;
                let mut least = cur_cost - PRESS_WORTH;
                for to in 1..=hi {
                    tried_buf.clear();
                    tried_buf.extend_from_slice(&tape);
                    for slot in &mut tried_buf[0..to] {
                        slot.jump = true;
                    }
                    let pen = PRICE * to as f32;
                    let Some(raw_cost) = eval_press(
                        &mut ws.scratches[p],
                        &tried_buf,
                        least - pen,
                        &mut rolled_buf,
                    ) else {
                        continue;
                    };
                    let cost = raw_cost + pen;
                    if cost < least {
                        least = cost;
                        best = Some((raw_cost, tried_buf.clone(), rolled_buf.clone()));
                    }
                }
                if let Some((_, moved, rolled)) = best {
                    tape = moved;
                    states = rolled;
                    changed = true;
                    done.moved += 1;
                }
            }
            if !changed {
                continue;
            }
            moved_any = true;
            write_controls(frames, p, a, &tape);
            // The following intervals from the new flags, while the jump, the flip or the flight lasts. Where that
            // stops, the update row keeps its flags: the rows after it are the simulation of that state.
            let target = *car_at(frames, b, p).expect("alone");
            let mut written = vec![(a, b, states, target)];
            for j in i + 1..(i + FOLLOW).min(updates.len() - 1) {
                let (from, to) = (updates[j], updates[j + 1]);
                let (_, _, before, at) = written.last().expect("the interval itself");
                let prev_end = before.last().expect("an interval's states");
                if !flip_dir_ok(prev_end, at) {
                    break;
                }
                let mut start = crate::convert::car(prev_end);
                start.body = at.body;
                start.controls = at.controls;
                start.previous_controls = at.previous_controls;
                start.boost = at.boost;
                let flags = &start.internals;
                if (flags.is_on_ground && !flags.is_jumping && !flags.has_jumped)
                    || !alone(frames, p, from, to, PRESSES)
                {
                    break;
                }
                let Some(states) = ws.scratches[p].roll(frames, p, &start, from, to - from) else {
                    break;
                };
                written.push((
                    from,
                    to,
                    states,
                    *car_at(frames, to, p).expect("an update's car"),
                ));
            }
            let last = written.len() - 1;
            let mut max_to = b;
            for (n, (from, to, states, target)) in written.iter().enumerate() {
                // The update row where the simulation stopped while the car is still up keeps its own flags.
                let end = states.last().expect("an interval's states");
                let landed = end.is_on_ground() && !end.is_jumping && !end.has_jumped;
                let write_flags = (n < last || landed) && flip_dir_ok(end, target);
                write_rows(frames, p, *from, *to, states, target, write_flags);
                if !write_flags
                    && !end.is_jumping
                    && !target.controls.jump
                    && let Some(Some(car)) = frames[*to].state.cars.get_mut(p)
                {
                    car.internals.is_jumping = false;
                }
                max_to = max_to.max(*to);
            }
            ws.touch(p, a, max_to);
        }
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        if moved_any {
            now_after.clone_from(&now);
            refresh_marks_from_ver(frames, p, ws, p_gen, &mut now_after);
            let air_gen = ws.ver_gen();
            re_solve_air_player(frames, p, ws, &updates, Some(&now), &now_after, false);
            refresh_marks_from_ver(frames, p, ws, air_gen, &mut now_after);
            seen[p].clone_from(&now_after);
        } else {
            seen[p].clone_from(&now);
        }
    }
    ws.rolled_buf = rolled_buf;
    ws.tried_buf = tried_buf;
    ws.updates_buf = updates;
    ws.marks_buf = now;
    ws.marks_after_buf = now_after;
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

/// Sets the car's rows after the update row `a` up to the update row `b` from `states` (one per tick after `a`):
/// the body and the flags between the two, and at `b` the flags only (its body is the update's).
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
        let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) else {
            continue;
        };
        if a + step + 1 == b {
            if flags_at_b {
                car.internals = new.internals;
            }
            car.body = target.body;
        } else {
            car.internals = new.internals;
            car.body = new.body;
        }
    }
}

/// Whether the interval between the update rows `a` and `b` of car `p` may be refined: the rows within
/// `left_margin` before `a` and `right_margin` after `b` are consecutive ticks of one segment with the car
/// active and alone.
fn alone_margins(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    near: Near,
    left_margin: usize,
    right_margin: usize,
) -> bool {
    if a < left_margin
        || b + right_margin >= frames.len()
        || b - a < near.shortest
        || b - a > LONGEST
    {
        return false;
    }
    let segment = frames[a].segment;
    if segment.is_none() {
        return false;
    }
    let lo = a - left_margin;
    let hi = b + right_margin;
    (lo..=hi).all(|row| {
        let frame = &frames[row];
        let Some(car) = car_at(frames, row, p) else {
            return false;
        };
        let pos = Vec3A::from(car.body.position);
        frame.segment == segment
            && (row == lo || frame.sim_tick == frames[row - 1].sim_tick + 1)
            && frame.state.car_status.get(p) == Some(&CarStatus::Active)
            && !car.internals.is_demoed
            && (Vec3A::from(frame.state.ball.body.position) - pos).length() > near.ball
            && frame.state.cars.iter().enumerate().all(|(o, other)| {
                o == p
                    || other
                        .as_ref()
                        .is_none_or(|c| (Vec3A::from(c.body.position) - pos).length() > near.car)
            })
    })
}

fn alone(frames: &[Frame], p: usize, a: usize, b: usize, near: Near) -> bool {
    alone_margins(frames, p, a, b, near, near.margin, near.margin)
}

/// What the pass did, for the diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Refined {
    /// Car updates looked at, in intervals that may move, actively searched (incident to at least
    /// one non-rigid-skipped DP edge), and moved.
    pub updates: usize,
    pub movable: usize,
    pub searched: usize,
    pub moved: usize,
}

struct UpdateRollBufs<'a> {
    states: &'a mut Vec<CarState>,
    rolled: &'a mut Vec<CarState>,
    tape: &'a mut Vec<Controls>,
    tried: &'a mut Vec<Controls>,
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

struct EdgeCtx<'a> {
    a: usize,
    b: usize,
    start: &'a Car,
    target: &'a Car,
    knee: f32,
    fixed_n1: bool,
    max_to_end: usize,
    is_poor: bool,
    there_jumps: &'a [Option<[bool; 3]>; MOVES],
    orig_e: f32,
    all_clear_contact: bool,
    near_contact_ab: bool,
    rigid_ok_ab: bool,
    rigid_cost_ab: Option<f32>,
    y_lo: usize,
    y_hi: usize,
}

#[inline]
fn row_phys_min(row: &[f32; MOVES], x: usize, y_lo: usize, y_hi: usize) -> f32 {
    let dx = x as i64 - REACH;
    let mut m = f32::INFINITY;
    for y in y_lo..=y_hi {
        let c = row[y];
        if c.is_finite() {
            let dy = y as i64 - REACH;
            let p_cost = (c - PRICE_STEP * (dy - dx).unsigned_abs() as f32).max(0.0);
            if p_cost < m {
                m = p_cost;
            }
        }
    }
    if m.is_finite() { m } else { 0.0 }
}

#[inline]
fn edge_phys_min_range(costs: &[[f32; MOVES]; MOVES], x_lo: usize, x_hi: usize) -> f32 {
    let mut m = f32::INFINITY;
    for x in x_lo..=x_hi {
        let dx = x as i64 - REACH;
        for y in x_lo..=x_hi {
            let c = costs[x][y];
            if c.is_finite() {
                let dy = y as i64 - REACH;
                let p_cost = (c - PRICE_STEP * (dy - dx).unsigned_abs() as f32).max(0.0);
                if p_cost < m {
                    m = p_cost;
                }
            }
        }
    }
    if m.is_finite() { m } else { 0.0 }
}

fn eval_dp_row(
    frames: &[Frame],
    p: usize,
    ws: &mut Workspace,
    bufs: &mut UpdateRollBufs<'_>,
    ctx: &EdgeCtx<'_>,
    x: usize,
    need_non_rigid: bool,
) -> ([f32; MOVES], [f32; MOVES], bool) {
    let dx = x as i64 - REACH;
    let mut row_costs = [f32::INFINITY; MOVES];
    let mut row_rigid = [f32::INFINITY; MOVES];
    let mut row_complete = true;
    let from = (ctx.a as i64 + dx) as usize;
    if ctx.max_to_end <= from {
        return (row_costs, row_rigid, true);
    }
    let longest = ctx.max_to_end - from;
    let mut moved = *ctx.start;
    if let Some(there) = car_at(frames, from, p) {
        moved.internals = there.internals;
    }
    let Some(moved_seed) = Scratch::prepare_seed(frames, &moved, from) else {
        return (row_costs, row_rigid, true);
    };
    let edge_info = if dx != 0 {
        first_edge(frames, p, from, ctx.b.min(ctx.max_to_end)).and_then(|(row, edge)| {
            let at = row - from;
            let rigid_place = row
                .checked_sub(ctx.a)
                .filter(|&pl| pl != at && pl < longest);
            if !ctx.is_poor && rigid_place.is_none() {
                return None;
            }
            let before = from
                .checked_sub(1)
                .and_then(|r| car_at(frames, r, p))
                .map(|c| c.controls)?;
            Some((at, edge, before, rigid_place))
        })
    } else {
        None
    };
    let will_eval_place = edge_info.is_some_and(|(_, _, _, rigid_place)| {
        (ctx.is_poor && need_non_rigid) || rigid_place.is_some()
    });
    #[cfg(test)]
    {
        ws.dp_rows_rolled += 1;
    }
    if will_eval_place {
        debug_assert!(dx != 0);
        bufs.tape.clear();
        for r in from..from + longest {
            let Some(c) = car_at(frames, r, p) else {
                return (row_costs, row_rigid, true);
            };
            bufs.tape.push(c.controls);
        }
        ws.scratches[p].roll_tape_record_prefix_probe(
            moved_seed,
            bufs.tape,
            longest,
            false,
            bufs.states,
        );
    } else {
        let ok = if dx != 0 {
            ws.scratches[p].roll_seed_into_probe(frames, p, moved_seed, from, longest, bufs.states)
        } else {
            ws.scratches[p].roll_seed_into(frames, p, moved_seed, from, longest, bufs.states)
        };
        if !ok {
            return (row_costs, row_rigid, true);
        }
    }
    let max_rigid_edge_err = (ctx.orig_e * 1.15 + 4.0).max(6.0);
    let mut as_is_arr = [None::<(f32, f32)>; MOVES];
    let mut again_base = [None::<f32>; MOVES];
    let mut again_capped = [None::<f32>; MOVES];
    let raw_and_cost = |arrived: &CarState, y: usize| -> Option<(f32, f32)> {
        let dy = y as i64 - REACH;
        ((dy == 0 && dx == 0) || ctx.there_jumps[y] == Some(jump_flags(arrived))).then(|| {
            let raw = update_error(arrived, ctx.target);
            (raw, robust_cost(raw, ctx.knee))
        })
    };
    for y in ctx.y_lo..=ctx.y_hi {
        let dy = y as i64 - REACH;
        if ctx.fixed_n1 && dy != 0 {
            continue;
        }
        let to = (ctx.b as i64 + dy) as usize;
        if to < from + 1 || to > ctx.max_to_end {
            continue;
        }
        as_is_arr[y] = raw_and_cost(&bufs.states[to - from - 1], y);
    }
    // With the first jump edge after the moved update placed again, as the press pass will.
    // Resumes from `Scratch::probe_prefix` snapshots recorded during the base rollout above.
    if let Some((at, edge, before, rigid_place)) = edge_info {
        if !will_eval_place {
            row_complete = false;
        } else {
            let tape_slice = bufs.tape.as_slice();
            let tried_buf = &mut *bufs.tried;
            let rolled_buf = &mut *bufs.rolled;
            let scratch = &mut ws.scratches[p];
            let mut eval_place = |place: usize, is_rigid: bool| {
                match edge {
                    Edge::Air => moved_tape_into(
                        tape_slice,
                        at,
                        place,
                        before,
                        ctx.target.controls,
                        tried_buf,
                    ),
                    Edge::Jump => moved_edge_into(tape_slice, at, place, tried_buf),
                }
                if controls_eq(tried_buf, tape_slice) {
                    return;
                }
                scratch.roll_tape_seed_into_probe(moved_seed, tried_buf, rolled_buf);
                for y in ctx.y_lo..=ctx.y_hi {
                    let dy = y as i64 - REACH;
                    if ctx.fixed_n1 && dy != 0 {
                        continue;
                    }
                    let to = (ctx.b as i64 + dy) as usize;
                    if to < from + 1 || to > ctx.max_to_end {
                        continue;
                    }
                    let Some((raw, c)) = raw_and_cost(&rolled_buf[to - from - 1], y) else {
                        continue;
                    };
                    let pen = if is_rigid && dy == dx {
                        0.05
                    } else {
                        robust_cost(PRESS_WORTH, ctx.knee)
                    };
                    let cand = c + pen;
                    if again_base[y].is_none_or(|b_val| cand < b_val) {
                        again_base[y] = Some(cand);
                    }
                    if ((dx == 0 && dy == 0) || raw <= max_rigid_edge_err)
                        && again_capped[y].is_none_or(|b_val| cand < b_val)
                    {
                        again_capped[y] = Some(cand);
                    }
                }
            };
            if ctx.is_poor {
                if need_non_rigid {
                    for place in
                        at.saturating_sub(PRESS_REACH)..(at + PRESS_REACH + 1).min(tape_slice.len())
                    {
                        if place == at {
                            continue;
                        }
                        eval_place(place, Some(place) == rigid_place);
                    }
                } else {
                    row_complete = false;
                    if let Some(place) = rigid_place {
                        eval_place(place, true);
                    }
                }
            } else if let Some(place) = rigid_place {
                eval_place(place, true);
            }
        }
    }
    for y in ctx.y_lo..=ctx.y_hi {
        let dy = y as i64 - REACH;
        if ctx.fixed_n1 && dy != 0 {
            continue;
        }
        let to = (ctx.b as i64 + dy) as usize;
        if to < from + 1 || to > ctx.max_to_end {
            continue;
        }
        let move_pen =
            PRICE_STEP * (dy - dx).unsigned_abs() as f32 + PRICE_SHIFT * dy.unsigned_abs() as f32;
        if let Some(least) = [as_is_arr[y].map(|(_, c)| c), again_base[y]]
            .into_iter()
            .flatten()
            .min_by(f32::total_cmp)
        {
            row_costs[y] = least + move_pen;
        }
        if (dx != 0 || dy != 0)
            && !ctx.all_clear_contact
            && (ctx.near_contact_ab
                || min_ball_dist(frames, p, from, to) < BALL_GUARD_DIST
                || min_car_dist(frames, p, from, to) < 300.0)
        {
            continue;
        }
        let as_is_capped = as_is_arr[y]
            .filter(|&(raw, _)| (dx == 0 && dy == 0) || raw <= max_rigid_edge_err)
            .map(|(_, c)| c);
        let rigid_edge = (dx == dy
            && dx != 0
            && ctx.rigid_ok_ab
            && rigid_interval_ok(frames, p, ctx.a, ctx.b, from, to, ctx.start, ctx.target))
        .then_some(ctx.rigid_cost_ab)
        .flatten();
        if let Some(least_r) = [as_is_capped, again_capped[y], rigid_edge]
            .into_iter()
            .flatten()
            .min_by(f32::total_cmp)
        {
            row_rigid[y] = least_r + move_pen;
        }
    }
    (row_costs, row_rigid, row_complete)
}

#[inline]
fn jump_knee(start: &Car, target: &Car) -> f32 {
    if car_jumps(start) != car_jumps(target) {
        ROBUST_KNEE_JUMP
    } else {
        ROBUST_KNEE
    }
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

#[allow(clippy::too_many_arguments)]
fn run_dp_window(
    frames: &[Frame],
    p: usize,
    ws: &mut Workspace,
    bufs: &mut UpdateRollBufs<'_>,
    dp: &mut DpScratch,
    updates: &[usize],
    plain: &[Option<f32>],
    plain_rigid_ok: &[bool],
    w_first: usize,
    w_end: usize,
    win_free_end: bool,
    seg_end: usize,
    moves: &mut [i64],
    rigid_chain: &mut [bool],
    used_reach: &mut [i64],
) -> usize {
    let mut max_plain = 0.0f32;
    for j in w_first..=w_end {
        if let Some(c) = plain[j - 1] {
            if !c.is_finite() {
                max_plain = f32::INFINITY;
                break;
            }
            if c > max_plain {
                max_plain = c;
            }
        }
    }
    let active_reach = if max_plain <= ADAPTIVE_REACH_ERR {
        ADAPTIVE_REACH
    } else {
        REACH
    };
    let reach_usize = active_reach as usize;
    let x_lo = (REACH - active_reach) as usize;
    let x_hi = (REACH + active_reach) as usize;
    let active_x_mask: u16 = ((1u16 << (2 * active_reach + 1)) - 1) << x_lo;
    let zero = REACH as usize;
    let last = w_end - w_first + 1;
    let n_nodes = last + 1;
    let fixed = |n: usize| n == 0 || (n == last && !win_free_end);
    let poor = |idx: usize| {
        plain
            .get(idx)
            .copied()
            .flatten()
            .is_some_and(|c| c > JOINT_WORTH)
    };

    dp.active.clear();
    dp.active.resize(last, false);
    if last > 0 {
        dp.active[0] = true;
        dp.active[last - 1] = true;
    }
    for m in 0..last {
        if plain[w_first - 1 + m].is_some_and(|c| c > WORTH) {
            let lo = m.saturating_sub(RIGID_BRIDGE_PAD);
            let hi = (m + RIGID_BRIDGE_PAD).min(last - 1);
            dp.active[lo..=hi].fill(true);
        }
    }

    let max_to_end_for = |n: usize, b: usize| {
        if n + 1 == last && win_free_end {
            (b + reach_usize).min(seg_end)
        } else if n + 1 == last {
            b
        } else {
            b + reach_usize
        }
    };
    let load_dp_entry = |cache: &HashMap<(usize, usize), DpEdgeEntry>,
                         a: usize,
                         b: usize,
                         fixed_n1: bool,
                         max_to_end: usize,
                         is_poor: bool,
                         rigid_ok_ab: bool,
                         ver: u32| match cache.get(&(a, b)).copied() {
        Some(e)
            if e.reach == active_reach as u8
                && e.fixed_n1 == fixed_n1
                && e.max_to_end == max_to_end
                && e.is_poor == is_poor
                && e.rigid_ok_ab == rigid_ok_ab
                && e.ver == ver =>
        {
            e
        }
        _ => DpEdgeEntry {
            reach: active_reach as u8,
            fixed_n1,
            max_to_end,
            is_poor,
            rigid_ok_ab,
            ver,
            computed_mask: 0,
            phys_min: 0.0,
            costs: [[f32::INFINITY; MOVES]; MOVES],
            rigid_costs: [[f32::INFINITY; MOVES]; MOVES],
        },
    };
    let contact_flags = |contact_lo: usize, a: usize, b: usize, max_to_end: usize| {
        let all_clear = min_ball_dist(frames, p, contact_lo, max_to_end) >= BALL_GUARD_DIST
            && min_car_dist(frames, p, contact_lo, max_to_end) >= 300.0;
        let near_ab = !all_clear
            && (min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST
                || min_car_dist(frames, p, a, b) < 300.0);
        (all_clear, near_ab)
    };
    let build_there_jumps =
        |b: usize, fixed_n1: bool, max_to_end: usize| -> [Option<[bool; 3]>; MOVES] {
            std::array::from_fn(|y| {
                if y < x_lo || y > x_hi {
                    return None;
                }
                let dy = y as i64 - REACH;
                if fixed_n1 && dy != 0 {
                    return None;
                }
                let to = (b as i64 + dy) as usize;
                (to <= max_to_end)
                    .then(|| car_at(frames, to, p).map(car_jumps))
                    .flatten()
            })
        };
    let relax_zero = |dp: &mut DpScratch, n: usize, cur_b: f32, cur_r: f32| {
        if cur_b.is_finite() {
            let total = cur_b + dp.plain_robust[n];
            if total < dp.best[n + 1][zero] {
                dp.best[n + 1][zero] = total;
                dp.back[n + 1][zero] = zero;
            }
        }
        if cur_r.is_finite() {
            let total = cur_r + dp.plain_robust[n];
            if total < dp.best_r[n + 1][zero] {
                dp.best_r[n + 1][zero] = total;
                dp.back_r[n + 1][zero] = zero;
            }
        }
    };
    let relax_row = |dp: &mut DpScratch,
                     n: usize,
                     x: usize,
                     cur_b: f32,
                     cur_r: f32,
                     rc: &[f32; MOVES],
                     rr: &[f32; MOVES]| {
        for y in x_lo..=x_hi {
            if cur_b.is_finite() {
                let total = cur_b + rc[y];
                if total < dp.best[n + 1][y] {
                    dp.best[n + 1][y] = total;
                    dp.back[n + 1][y] = x;
                }
            }
            if cur_r.is_finite() {
                let total = cur_r + rr[y];
                if total < dp.best_r[n + 1][y] {
                    dp.best_r[n + 1][y] = total;
                    dp.back_r[n + 1][y] = x;
                }
            }
        }
    };

    dp.plain_robust.clear();
    dp.plain_robust.reserve(last);
    let mut as_converted = 0.0f32;
    for n in 0..last {
        let u_n = w_first - 1 + n;
        let (a, b) = (updates[u_n], updates[u_n + 1]);
        let start = car_at(frames, a, p).expect("an update's car");
        let target = car_at(frames, b, p).expect("an update's car");
        let rc = robust_cost(plain[u_n].expect("free chain"), jump_knee(start, target));
        dp.plain_robust.push(rc);
        as_converted += rc;
    }
    let budget = as_converted - robust_cost(WORTH, ROBUST_KNEE);
    // Keep `+ 0.5` margin so any `base_score < budget + 0.5` stays unpruned for the
    // `rigid_score < base_score - 0.5` comparison below.
    let prune_limit = budget + 0.5;

    dp.edge_phys_min.clear();
    dp.edge_phys_min.resize(last, 0.0);
    if last >= 3 && budget.is_finite() {
        for n in 0..last {
            let u_n = w_first - 1 + n;
            let (a, b) = (updates[u_n], updates[u_n + 1]);
            let fixed_n1 = fixed(n + 1);
            let max_to_end = max_to_end_for(n, b);
            let is_poor = poor(u_n) || (u_n > 0 && poor(u_n - 1));
            let rigid_ok_ab = plain_rigid_ok[u_n];
            let lo_ver = a.saturating_sub(reach_usize + 1);
            let hi_ver = max_to_end.min(frames.len() - 1);
            let ver = ws.max_ver_all(lo_ver, hi_ver);
            let mut entry = load_dp_entry(
                &ws.dp_edges[p],
                a,
                b,
                fixed_n1,
                max_to_end,
                is_poor,
                rigid_ok_ab,
                ver,
            );
            if n == 0 {
                let zbit = 1u16 << zero;
                if (entry.computed_mask & zbit) != 0 {
                    dp.edge_phys_min[0] = row_phys_min(&entry.costs[zero], zero, x_lo, x_hi)
                        .min(row_phys_min(&entry.rigid_costs[zero], zero, x_lo, x_hi));
                    continue;
                }
                if dp.plain_robust[0] <= 1.5 {
                    continue;
                }
            } else {
                if (entry.computed_mask & active_x_mask) == active_x_mask {
                    dp.edge_phys_min[n] = entry.phys_min;
                    continue;
                }
                if dp.plain_robust[n] <= 1.5 {
                    continue;
                }
            }
            let start = *car_at(frames, a, p).expect("an update's car");
            let target = *car_at(frames, b, p).expect("an update's car");
            let knee = jump_knee(&start, &target);
            let orig_e = plain[u_n].unwrap_or(f32::INFINITY);
            let contact_lo = if n == 0 {
                a
            } else {
                a.saturating_sub(reach_usize)
            };
            let (all_clear_contact, near_contact_ab) = contact_flags(contact_lo, a, b, max_to_end);
            let rigid_cost_ab = plain[u_n].map(|e| robust_cost(e, knee));
            let there_jumps = build_there_jumps(b, fixed_n1, max_to_end);
            let ctx = EdgeCtx {
                a,
                b,
                start: &start,
                target: &target,
                knee,
                fixed_n1,
                max_to_end,
                is_poor,
                there_jumps: &there_jumps,
                orig_e,
                all_clear_contact,
                near_contact_ab,
                rigid_ok_ab,
                rigid_cost_ab,
                y_lo: x_lo,
                y_hi: x_hi,
            };
            if n == 0 {
                let (row_costs, row_rigid, _) = eval_dp_row(frames, p, ws, bufs, &ctx, zero, true);
                entry.costs[zero] = row_costs;
                entry.rigid_costs[zero] = row_rigid;
                entry.computed_mask |= 1u16 << zero;
                dp.edge_phys_min[0] = row_phys_min(&entry.costs[zero], zero, x_lo, x_hi)
                    .min(row_phys_min(&entry.rigid_costs[zero], zero, x_lo, x_hi));
            } else {
                for x in x_lo..=x_hi {
                    let bit = 1u16 << x;
                    if (entry.computed_mask & bit) != 0 {
                        continue;
                    }
                    let (row_costs, row_rigid, _) = eval_dp_row(frames, p, ws, bufs, &ctx, x, true);
                    entry.costs[x] = row_costs;
                    entry.rigid_costs[x] = row_rigid;
                    entry.computed_mask |= bit;
                }
                entry.phys_min = edge_phys_min_range(&entry.costs, x_lo, x_hi)
                    .min(edge_phys_min_range(&entry.rigid_costs, x_lo, x_hi));
                dp.edge_phys_min[n] = entry.phys_min;
            }
            ws.dp_edges[p].insert((a, b), entry);
        }
    }
    dp.suffix_phys_min.clear();
    dp.suffix_phys_min.resize(n_nodes, 0.0);
    for n in (0..last).rev() {
        dp.suffix_phys_min[n] = dp.suffix_phys_min[n + 1] + dp.edge_phys_min[n];
    }
    if prune_limit.is_finite() && dp.suffix_phys_min[0] >= prune_limit + 1e-4 {
        return (0..(w_end - w_first))
            .filter(|&k| dp.active[k] || dp.active[k + 1])
            .count();
    }

    dp.best.clear();
    dp.best.resize(n_nodes, [f32::INFINITY; MOVES]);
    dp.back.clear();
    dp.back.resize(n_nodes, [zero; MOVES]);
    dp.best_r.clear();
    dp.best_r.resize(n_nodes, [f32::INFINITY; MOVES]);
    dp.back_r.clear();
    dp.back_r.resize(n_nodes, [zero; MOVES]);
    dp.best[0][zero] = 0.0;
    dp.best_r[0][zero] = 0.0;
    for n in 0..last {
        let u_n = w_first - 1 + n;
        let (a, b) = (updates[u_n], updates[u_n + 1]);
        let fixed_n = fixed(n);
        let fixed_n1 = fixed(n + 1);
        let max_to_end = max_to_end_for(n, b);
        let orig_e = plain[u_n].unwrap_or(f32::INFINITY);
        let rigid_ok_ab = plain_rigid_ok[u_n];
        let clean_rigid = !dp.active[n] && orig_e <= RIGID_CLEAN_ERR && rigid_ok_ab;
        let mut row_mask = active_x_mask;
        if clean_rigid {
            let mut nonzero_mask = 0u16;
            for x in x_lo..=x_hi {
                let dx = x as i64 - REACH;
                if fixed_n && dx != 0 {
                    continue;
                }
                let cur_b = dp.best[n][x];
                let cur_r = dp.best_r[n][x];
                let cur_best = cur_b.min(cur_r);
                if !cur_best.is_finite() {
                    continue;
                }
                let step_lb = if !win_free_end {
                    PRICE_STEP * dx.unsigned_abs() as f32
                } else {
                    0.0
                };
                let rem_lb = dp.suffix_phys_min[n] + step_lb;
                if prune_limit.is_finite() && cur_best + rem_lb >= prune_limit + 1e-4 {
                    continue;
                }
                if dx == 0 {
                    relax_zero(dp, n, cur_b, cur_r);
                } else {
                    nonzero_mask |= 1u16 << x;
                }
            }
            if nonzero_mask == 0 {
                continue;
            }
            let start = *car_at(frames, a, p).expect("an update's car");
            let target = *car_at(frames, b, p).expect("an update's car");
            let (all_clear_contact, near_contact_ab) =
                contact_flags(a.saturating_sub(reach_usize), a, b, max_to_end);
            let mut fallback_mask = 0u16;
            for x in x_lo..=x_hi {
                let bit = 1u16 << x;
                if (nonzero_mask & bit) == 0 {
                    continue;
                }
                let dx = x as i64 - REACH;
                let Some(from) = a.checked_add_signed(dx as isize) else {
                    continue;
                };
                let to = from + (b - a);
                if to <= max_to_end
                    && (all_clear_contact
                        || (!near_contact_ab
                            && min_ball_dist(frames, p, from, to) >= BALL_GUARD_DIST
                            && min_car_dist(frames, p, from, to) >= 300.0))
                    && rigid_interval_ok(frames, p, a, b, from, to, &start, &target)
                {
                    let cur_b = dp.best[n][x];
                    let cur_r = dp.best_r[n][x];
                    let controls_same = (0..b - a).all(|k| {
                        car_at(frames, a + k, p)
                            .zip(car_at(frames, from + k, p))
                            .is_some_and(|(ca, cf)| control_bits_eq(&ca.controls, &cf.controls))
                    });
                    let diag_cost = dp.plain_robust[n] + PRICE_SHIFT * dx.unsigned_abs() as f32;
                    if cur_r.is_finite() {
                        let total = cur_r + diag_cost;
                        if total < dp.best_r[n + 1][x] {
                            dp.best_r[n + 1][x] = total;
                            dp.back_r[n + 1][x] = x;
                        }
                    }
                    if cur_b.is_finite() && controls_same {
                        let total = cur_b + diag_cost;
                        if total < dp.best[n + 1][x] {
                            dp.best[n + 1][x] = total;
                            dp.back[n + 1][x] = x;
                        }
                    }
                    // When `cur_r` is already finite across a mid-chain control change, advance
                    // only the rigid lane without falling back to exact rollouts; `rewrite` still
                    // exact-verifies every interval (`rigid_end` vs `base_end`) and total cost.
                    if cur_b.is_finite() && !cur_r.is_finite() && !controls_same {
                        fallback_mask |= bit;
                    }
                } else {
                    fallback_mask |= bit;
                }
            }
            if fallback_mask == 0 {
                continue;
            }
            dp.active[n] = true;
            row_mask = fallback_mask;
        } else {
            dp.active[n] = true;
        }
        let is_poor = poor(u_n) || (u_n > 0 && poor(u_n - 1));
        let lo_ver = a.saturating_sub(reach_usize + 1);
        let hi_ver = max_to_end.min(frames.len() - 1);
        let ver = ws.max_ver_all(lo_ver, hi_ver);
        let mut entry = load_dp_entry(
            &ws.dp_edges[p],
            a,
            b,
            fixed_n1,
            max_to_end,
            is_poor,
            rigid_ok_ab,
            ver,
        );
        let start = *car_at(frames, a, p).expect("an update's car");
        let target = *car_at(frames, b, p).expect("an update's car");
        let knee = jump_knee(&start, &target);
        let contact_lo = if fixed_n {
            a
        } else {
            a.saturating_sub(reach_usize)
        };
        let (all_clear_contact, near_contact_ab) = contact_flags(contact_lo, a, b, max_to_end);
        let rigid_cost_ab = plain[u_n].map(|e| robust_cost(e, knee));
        let there_jumps = build_there_jumps(b, fixed_n1, max_to_end);
        let ctx = EdgeCtx {
            a,
            b,
            start: &start,
            target: &target,
            knee,
            fixed_n1,
            max_to_end,
            is_poor,
            there_jumps: &there_jumps,
            orig_e,
            all_clear_contact,
            near_contact_ab,
            rigid_ok_ab,
            rigid_cost_ab,
            y_lo: x_lo,
            y_hi: x_hi,
        };
        let mut entry_dirty = false;
        for x in x_lo..=x_hi {
            let bit = 1u16 << x;
            if (row_mask & bit) == 0 {
                continue;
            }
            let dx = x as i64 - REACH;
            if fixed_n && dx != 0 {
                continue;
            }
            let cur_b = dp.best[n][x];
            let cur_r = dp.best_r[n][x];
            let cur_best = cur_b.min(cur_r);
            if !cur_best.is_finite() {
                continue;
            }
            let step_lb = if !win_free_end {
                PRICE_STEP * dx.unsigned_abs() as f32
            } else {
                0.0
            };
            let rem_lb = dp.suffix_phys_min[n] + step_lb;
            if prune_limit.is_finite() && cur_best + rem_lb >= prune_limit + 1e-4 {
                continue;
            }
            if (entry.computed_mask & bit) == 0 {
                let min_nonzero_dy_pen = if !win_free_end {
                    2.0 * PRICE_STEP + PRICE_SHIFT
                } else {
                    PRICE_STEP + PRICE_SHIFT
                };
                if dx == 0
                    && (fixed_n1
                        || (prune_limit.is_finite()
                            && cur_best + dp.suffix_phys_min[n + 1] + min_nonzero_dy_pen
                                >= prune_limit + 1e-4))
                {
                    relax_zero(dp, n, cur_b, cur_r);
                    continue;
                }
                let need_non_rigid = !prune_limit.is_finite()
                    || cur_best
                        + dp.suffix_phys_min[n + 1]
                        + step_lb
                        + robust_cost(PRESS_WORTH, knee)
                        < prune_limit + 1e-4;
                let (row_costs, row_rigid, row_complete) =
                    eval_dp_row(frames, p, ws, bufs, &ctx, x, need_non_rigid);
                if row_complete {
                    entry.costs[x] = row_costs;
                    entry.rigid_costs[x] = row_rigid;
                    entry.computed_mask |= bit;
                    entry_dirty = true;
                } else {
                    relax_row(dp, n, x, cur_b, cur_r, &row_costs, &row_rigid);
                    continue;
                }
            }
            relax_row(
                dp,
                n,
                x,
                cur_b,
                cur_r,
                &entry.costs[x],
                &entry.rigid_costs[x],
            );
        }
        if entry_dirty {
            if (entry.computed_mask & active_x_mask) == active_x_mask {
                entry.phys_min = edge_phys_min_range(&entry.costs, x_lo, x_hi)
                    .min(edge_phys_min_range(&entry.rigid_costs, x_lo, x_hi));
            }
            ws.dp_edges[p].insert((a, b), entry);
        }
    }
    let base_y = if win_free_end {
        (x_lo..=x_hi)
            .min_by(|&y1, &y2| dp.best[last][y1].total_cmp(&dp.best[last][y2]))
            .unwrap_or(zero)
    } else {
        zero
    };
    let rigid_y = if win_free_end {
        (x_lo..=x_hi)
            .min_by(|&y1, &y2| dp.best_r[last][y1].total_cmp(&dp.best_r[last][y2]))
            .unwrap_or(zero)
    } else {
        zero
    };
    let base_score = dp.best[last][base_y];
    let rigid_score = dp.best_r[last][rigid_y];
    // Take the rigid-assisted path only when it clearly beats both `as_converted` and the baseline path
    // without creating any new cliff; otherwise keep the baseline path identically.
    if rigid_score.is_finite() && rigid_score < budget && rigid_score < base_score - 0.5 {
        let mut y = rigid_y;
        for n in (1..=last).rev() {
            let u_idx = w_first - 1 + n;
            moves[u_idx] = y as i64 - REACH;
            rigid_chain[u_idx] = true;
            used_reach[u_idx] = active_reach;
            y = dp.back_r[n][y];
        }
        rigid_chain[w_first - 1] = true;
    } else if base_score.is_finite() && base_score < budget {
        let mut y = base_y;
        for n in (1..=last).rev() {
            let u_idx = w_first - 1 + n;
            moves[u_idx] = y as i64 - REACH;
            used_reach[u_idx] = active_reach;
            y = dp.back[n][y];
        }
    }
    (0..(w_end - w_first))
        .filter(|&k| dp.active[k] || dp.active[k + 1])
        .count()
}

/// Moves the car updates of `frames` (a row per tick) to their best ticks; `hitboxes` per player.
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
    let mut done = Refined::default();
    let mut states_buf = std::mem::take(&mut ws.states_buf);
    let mut rolled_buf = std::mem::take(&mut ws.rolled_buf);
    let mut tape_buf = std::mem::take(&mut ws.tape_buf);
    let mut tried_buf = std::mem::take(&mut ws.tried_buf);
    let mut updates = std::mem::take(&mut ws.updates_buf);
    let mut updated = std::mem::take(&mut ws.updated_buf);
    let mut now = std::mem::take(&mut ws.marks_buf);
    let mut now_after = std::mem::take(&mut ws.marks_after_buf);
    let mut plain = std::mem::take(&mut ws.plain_costs);
    let mut plain_rigid_ok = std::mem::take(&mut ws.plain_rigid_ok);
    let mut free = std::mem::take(&mut ws.free_buf);
    let mut moves = std::mem::take(&mut ws.moves_buf);
    let mut rigid_chain = std::mem::take(&mut ws.rigid_chain_buf);
    let mut used_reach = std::mem::take(&mut ws.used_reach_buf);
    let mut dp = DpScratch::default();
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut updates);
        done.updates += updates.len();
        if updates.len() < 3 {
            continue;
        }
        marks_into(frames, p, &mut now);
        let first_run = seen.get(p).is_none_or(Vec::is_empty);
        // Per interval (updates[i], updates[i + 1]): the error at its second update as converted, when the
        // interval may move and its rows are the simulation of its controls.
        plain.clear();
        plain.reserve(updates.len() - 1);
        plain_rigid_ok.clear();
        plain_rigid_ok.reserve(updates.len() - 1);
        for (idx, pair) in updates.windows(2).enumerate() {
            let (a, b) = (pair[0], pair[1]);
            let mut cost = None;
            let mut rigid_ok_ab = false;
            let seg = frames[a].segment;
            let is_seg_head = idx == 0 || frames[updates[idx - 1]].segment != seg;
            let is_seg_tail = idx + 2 == updates.len() || frames[updates[idx + 2]].segment != seg;
            let left_margin = if is_seg_head { 0 } else { REACH as usize };
            let right_margin = if is_seg_tail { 0 } else { REACH as usize };
            if (first_run || changed(seen.get(p), &now, a.saturating_sub(AGAIN), b + AGAIN))
                && alone_margins(frames, p, a, b, UPDATES, left_margin, right_margin)
                && let Some(start) = car_at(frames, a, p)
                && let Some(target) = car_at(frames, b, p)
                && let Some(seed) = Scratch::prepare_seed(frames, start, a)
                && ws.scratches[p].roll_seed_into(frames, p, seed, a, b - a, &mut states_buf)
            {
                let near_ball = min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST;
                let same = if b - a >= 2 {
                    let before = &states_buf[b - a - 2];
                    let row = car_at(frames, b - 1, p).expect("alone");
                    (before.phys.pos - Vec3A::from(row.body.position)).length() < SAME
                        && jump_flags(before) == car_jumps(row)
                } else {
                    !near_ball
                };
                if same {
                    let end = &states_buf[b - a - 1];
                    cost = Some(update_error(end, target));
                    rigid_ok_ab = !near_ball
                        && jump_flags(end) == car_jumps(target)
                        && flip_dir_ok(end, target);
                }
            }
            plain.push(cost);
            plain_rigid_ok.push(rigid_ok_ab);
        }
        // An update may move when both its intervals may.
        free.clear();
        free.reserve(updates.len());
        for idx in 0..updates.len() {
            free.push(
                idx > 0
                    && idx + 1 < updates.len()
                    && plain[idx - 1].is_some()
                    && plain[idx].is_some(),
            );
        }
        done.movable += free.iter().filter(|f| **f).count();
        moves.clear();
        moves.resize(updates.len(), 0i64);
        rigid_chain.clear();
        rigid_chain.resize(updates.len(), false);
        used_reach.clear();
        used_reach.resize(updates.len(), REACH);
        {
            let frames_ref: &[Frame] = frames;
            let mut roll_bufs = UpdateRollBufs {
                states: &mut states_buf,
                rolled: &mut rolled_buf,
                tape: &mut tape_buf,
                tried: &mut tried_buf,
            };
            let mut i = 0;
            while i < updates.len() {
                if !free[i] {
                    i += 1;
                    continue;
                }
                let first = i;
                while i < updates.len() && free[i] {
                    i += 1;
                }
                // The chain first..i is free; first - 1 and i are its fixed ends. Searched when an interval is worth it.
                if !(first..=i).any(|j| plain[j - 1].is_some_and(|c| c > WORTH)) {
                    continue;
                }
                let end_upd = updates[i];
                let end_seg = frames_ref[end_upd].segment;
                let seg_end = if end_seg.is_some() {
                    active_seg_end(frames_ref, p, end_upd, end_seg)
                } else {
                    end_upd
                };
                let free_end = end_seg.is_some()
                    && (i + 1 == updates.len() || frames_ref[updates[i + 1]].segment != end_seg)
                    && (end_upd..=seg_end).all(|row| {
                        car_at(frames_ref, row, p).is_some_and(|c| {
                            let pos = Vec3A::from(c.body.position);
                            (Vec3A::from(frames_ref[row].state.ball.body.position) - pos).length()
                                > BALL_GUARD_DIST
                                && frames_ref[row].state.cars.iter().enumerate().all(
                                    |(o, other)| {
                                        o == p
                                            || other.as_ref().is_none_or(|oc| {
                                                (Vec3A::from(oc.body.position) - pos).length()
                                                    > FAR_CAR
                                            })
                                    },
                                )
                        })
                    });

                done.searched += run_dp_window(
                    frames_ref,
                    p,
                    ws,
                    &mut roll_bufs,
                    &mut dp,
                    &updates,
                    &plain,
                    &plain_rigid_ok,
                    first,
                    i,
                    free_end,
                    seg_end,
                    &mut moves,
                    &mut rigid_chain,
                    &mut used_reach,
                );
            }
        }
        let gen_before_rewrite = ws.ver_gen();
        if moves.iter().any(|m| *m != 0) {
            rewrite(frames, p, &updates, &mut moves, &rigid_chain, &plain, ws);
            done.moved += moves.iter().filter(|m| **m != 0).count();
        }
        let rewrote = ws.ver_gen() != gen_before_rewrite;
        if rewrote {
            update_rows_into(frames, p, &mut updated);
            now_after.clone_from(&now);
            refresh_marks_from_ver(frames, p, ws, gen_before_rewrite, &mut now_after);
        }
        let air_gen = ws.ver_gen();
        if rewrote {
            re_solve_air_player(frames, p, ws, &updated, seen.get(p), &now_after, first_run);
        } else {
            re_solve_air_player(frames, p, ws, &updates, seen.get(p), &now, first_run);
        }
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        if rewrote {
            refresh_marks_from_ver(frames, p, ws, air_gen, &mut now_after);
            seen[p].clone_from(&now_after);
        } else if ws.ver_gen() != air_gen {
            now_after.clone_from(&now);
            refresh_marks_from_ver(frames, p, ws, air_gen, &mut now_after);
            seen[p].clone_from(&now_after);
        } else {
            seen[p].clone_from(&now);
        }
        // Any update that hit its active reach clamp stays marked unsettled so the next round can complete larger shifts.
        for (k, &m) in moves.iter().enumerate() {
            if m != 0 && m.abs() == used_reach[k] {
                let row = (updates[k] as i64 + m) as usize;
                if let Some(slot) = seen[p].get_mut(row) {
                    *slot ^= 0xff;
                }
            }
        }
    }
    ws.states_buf = states_buf;
    ws.rolled_buf = rolled_buf;
    ws.tape_buf = tape_buf;
    ws.tried_buf = tried_buf;
    ws.updates_buf = updates;
    ws.updated_buf = updated;
    ws.marks_buf = now;
    ws.marks_after_buf = now_after;
    ws.plain_costs = plain;
    ws.plain_rigid_ok = plain_rigid_ok;
    ws.free_buf = free;
    ws.moves_buf = moves;
    ws.rigid_chain_buf = rigid_chain;
    ws.used_reach_buf = used_reach;
    done
}

fn car_jumps(car: &Car) -> [bool; 3] {
    [
        car.internals.has_jumped,
        car.internals.has_flipped,
        car.internals.has_double_jumped,
    ]
}

/// Sets the car's rows for the moved updates: every interval with a moved end is simulated again
/// with exact `step_tick()` from its first update at its new tick, and its second update is set at
/// its new tick. Rejects a moved sub-chain when jumps/flip direction fail or exact total robust
/// cost fails to beat the `as_converted` baseline.
fn rewrite(
    frames: &mut [Frame],
    p: usize,
    updates: &[usize],
    moves: &mut [i64],
    rigid_chain: &[bool],
    plain: &[Option<f32>],
    ws: &mut Workspace,
) {
    // The updates' cars and original interval controls as converted: the rows change below.
    let cars: Vec<Car> = updates
        .iter()
        .map(|&row| *car_at(frames, row, p).expect("an update's car"))
        .collect();
    let orig_tapes: Vec<Option<Vec<Controls>>> = updates
        .windows(2)
        .enumerate()
        .map(|(idx, w)| {
            let (a, b) = (w[0], w[1]);
            (rigid_chain[idx]
                && rigid_chain[idx + 1]
                && moves[idx] == moves[idx + 1]
                && moves[idx] != 0
                && frames[a].segment.is_some()
                && frames[a].segment == frames[b].segment
                && b > a
                && b - a <= LONGEST)
                .then(|| {
                    (a..b)
                        .map(|r| car_at(frames, r, p).map(|c| c.controls))
                        .collect()
                })
                .flatten()
        })
        .collect();
    let lates: Vec<u32> = updates
        .iter()
        .map(|&row| u32::from(!on_time(frames, p, row)))
        .collect();
    // Their own ticks as converted.
    let ticks: Vec<Option<u32>> = updates
        .iter()
        .map(|&row| {
            frames[row]
                .updates
                .car_update_tick
                .get(p)
                .copied()
                .flatten()
        })
        .collect();
    // A chain of moved updates between two that stay: written when its last interval ends with the jumps and
    // flips of the update that stays, and left as converted otherwise.
    let mut first = 0;
    while first + 1 < updates.len() {
        if moves[first + 1] == 0 {
            first += 1;
            continue;
        }
        let seg = frames[updates[first]].segment;
        let mut last = first + 1;
        while last + 1 < updates.len()
            && moves[last] != 0
            && frames[updates[last + 1]].segment == seg
        {
            last += 1;
        }
        let tail_moved = moves[last] != 0;
        let mut rows: Vec<(usize, Car)> = Vec::new();
        let mut control_writes: Vec<(usize, Vec<Controls>, Option<Vec<f32>>)> = Vec::new();
        let mut start = cars[first];
        let mut whole = true;
        let mut orig_total = 0.0f32;
        let mut exact_total = 0.0f32;
        let mut has_orig_total = true;
        let mut joint_candidates: Vec<(usize, Car, usize, usize, f32, f32)> = Vec::new();
        for i in first..last {
            if !whole {
                break;
            }
            let interval_start = start;
            let from = (updates[i] as i64 + moves[i]) as usize;
            let to = (updates[i + 1] as i64 + moves[i + 1]) as usize;
            let base_states = ws.scratches[p].roll(frames, p, &start, from, to - from);
            let mut chosen_states = base_states;
            let mut chosen_tape: Option<(Vec<Controls>, Option<Vec<f32>>)> = None;
            if let Some(ref otape) = orig_tapes[i]
                && otape.len() == to - from
                && car_jumps(&start) == car_jumps(&cars[i])
                && min_ball_dist(frames, p, updates[i], updates[i + 1]) >= BALL_GUARD_DIST
                && rigid_interval_ok(
                    frames,
                    p,
                    updates[i],
                    updates[i + 1],
                    from,
                    to,
                    &cars[i],
                    &cars[i + 1],
                )
                && let Some(rigid_seed) = Scratch::prepare_seed(frames, &start, from)
            {
                let mut rigid_states = Vec::with_capacity(otape.len());
                ws.scratches[p].roll_tape_seed_into(rigid_seed, otape, &mut rigid_states);
                let target_i = &cars[i + 1];
                let want_jumps = car_jumps(target_i);
                let rigid_end = &rigid_states[to - from - 1];
                let rigid_valid =
                    jump_flags(rigid_end) == want_jumps && flip_dir_ok(rigid_end, target_i);
                let use_rigid = if !rigid_valid {
                    false
                } else if let Some(ref bs) = chosen_states {
                    let b_end = &bs[to - from - 1];
                    let base_valid =
                        jump_flags(b_end) == want_jumps && flip_dir_ok(b_end, target_i);
                    !base_valid
                        || update_error(rigid_end, target_i) < update_error(b_end, target_i) - 1e-4
                } else {
                    true
                };
                if use_rigid {
                    let boost_changed = otape.iter().enumerate().any(|(k, c)| {
                        car_at(frames, from + k, p).is_some_and(|fc| fc.controls.boost != c.boost)
                    });
                    let sim_boosts = boost_changed.then(|| {
                        rigid_states
                            .iter()
                            .take(to - from - 1)
                            .map(|s| s.boost)
                            .collect::<Vec<_>>()
                    });
                    chosen_states = Some(rigid_states);
                    chosen_tape = Some((otape.clone(), sim_boosts));
                }
            }
            let Some(states) = chosen_states else {
                whole = false;
                break;
            };
            let used_rigid_tape = chosen_tape.is_some();
            if let Some((tape, boosts)) = chosen_tape {
                control_writes.push((from, tape, boosts));
            }
            for (step, state) in states.iter().enumerate().take(to - from - 1) {
                rows.push((from + step + 1, crate::convert::car(state)));
            }
            // The second update: its own body and boost, the simulation's internals.
            let end_state = &states[to - from - 1];
            let knee = jump_knee(&cars[i], &cars[i + 1]);
            if let Some(pe) = plain[i] {
                orig_total += robust_cost(pe, knee);
            } else {
                has_orig_total = false;
            }
            let move_pen = PRICE_STEP * (moves[i + 1] - moves[i]).unsigned_abs() as f32
                + PRICE_SHIFT * moves[i + 1].unsigned_abs() as f32;
            let interval_cost = robust_cost(update_error(end_state, &cars[i + 1]), knee);
            exact_total += interval_cost + move_pen;
            if moves[i] != 0
                && !used_rigid_tape
                && first_edge(frames, p, from, updates[i + 1]).is_some()
            {
                joint_candidates.push((i, interval_start, from, to, knee, interval_cost));
            }
            let mut second = crate::convert::car(end_state);
            second.body = cars[i + 1].body;
            second.boost = cars[i + 1].boost;
            whole = flip_dir_ok(end_state, &cars[i + 1])
                && (i + 1 < last || tail_moved || car_jumps(&second) == car_jumps(&cars[last]));
            rows.push((to, second));
            start = second;
        }
        if whole && has_orig_total && orig_total.is_finite() {
            if !exact_total.is_finite()
                || (exact_total >= orig_total && joint_candidates.is_empty())
            {
                whole = false;
            } else if exact_total >= orig_total {
                let mut adjusted_total = exact_total;
                let mut tape_buf = Vec::new();
                let mut tried_buf = Vec::new();
                let mut rolled_buf = Vec::new();
                for (idx, istart, from, to, knee, base_cost) in &joint_candidates {
                    let (idx, from, to, knee, base_cost) = (*idx, *from, *to, *knee, *base_cost);
                    let (a, b) = (updates[idx], updates[idx + 1]);
                    let Some((row, edge)) = first_edge(frames, p, from, b) else {
                        continue;
                    };
                    let Some(before) = from
                        .checked_sub(1)
                        .and_then(|r| car_at(frames, r, p))
                        .map(|c| c.controls)
                    else {
                        continue;
                    };
                    let Some(seed) = Scratch::prepare_seed(frames, istart, from) else {
                        continue;
                    };
                    let span = to - from;
                    let at = row - from;
                    let max_len = span
                        .max(b.saturating_sub(from))
                        .max(row.saturating_sub(a) + 1);
                    let is_poor = plain[idx].is_some_and(|c| c > JOINT_WORTH)
                        || (idx > 0 && plain[idx - 1].is_some_and(|c| c > JOINT_WORTH));
                    let rigid_place = row.checked_sub(a).filter(|&pl| pl != at && pl < max_len);
                    if !is_poor && rigid_place.is_none() {
                        continue;
                    }
                    tape_buf.clear();
                    let mut complete = true;
                    for r in from..from + max_len {
                        let Some(c) = car_at(frames, r, p) else {
                            complete = false;
                            break;
                        };
                        tape_buf.push(c.controls);
                    }
                    if !complete {
                        continue;
                    }
                    ws.scratches[p].roll_tape_record_prefix(
                        seed,
                        &tape_buf,
                        max_len,
                        false,
                        &mut rolled_buf,
                    );
                    let target_i = &cars[idx + 1];
                    let want_jumps = car_at(frames, to, p).map(car_jumps);
                    let mut best_c = base_cost;
                    let (lo_p, hi_p) = if is_poor {
                        (
                            at.saturating_sub(PRESS_REACH),
                            (at + PRESS_REACH + 1).min(tape_buf.len()),
                        )
                    } else {
                        let rp = rigid_place.expect("checked above");
                        (rp, rp + 1)
                    };
                    for place in lo_p..hi_p {
                        if place == at {
                            continue;
                        }
                        match edge {
                            Edge::Air => moved_tape_into(
                                &tape_buf,
                                at,
                                place,
                                before,
                                target_i.controls,
                                &mut tried_buf,
                            ),
                            Edge::Jump => moved_edge_into(&tape_buf, at, place, &mut tried_buf),
                        }
                        if controls_eq(&tried_buf, &tape_buf) {
                            continue;
                        }
                        ws.scratches[p].roll_tape_seed_into(seed, &tried_buf, &mut rolled_buf);
                        let arrived = &rolled_buf[span - 1];
                        if want_jumps != Some(jump_flags(arrived)) {
                            continue;
                        }
                        let pen = if Some(place) == rigid_place && moves[idx + 1] == moves[idx] {
                            0.05
                        } else {
                            robust_cost(PRESS_WORTH, knee)
                        };
                        let cand = robust_cost(update_error(arrived, target_i), knee) + pen;
                        if cand < best_c {
                            best_c = cand;
                        }
                    }
                    adjusted_total -= base_cost - best_c;
                }
                if !adjusted_total.is_finite() || adjusted_total >= orig_total {
                    whole = false;
                }
            }
        }
        if whole && tail_moved {
            let from = (updates[last] as i64 + moves[last]) as usize;
            let seg_end = active_seg_end(frames, p, updates[last].max(from), seg);
            if seg_end > from {
                if let Some(states) = ws.scratches[p].roll(frames, p, &start, from, seg_end - from)
                {
                    for (step, state) in states.iter().enumerate() {
                        rows.push((from + step + 1, crate::convert::car(state)));
                    }
                } else {
                    whole = false;
                }
            }
        }
        if whole {
            let mut min_r = usize::MAX;
            let mut max_r = 0usize;
            for (row, new) in rows {
                if let Some(Some(car)) = frames[row].state.cars.get_mut(p) {
                    car.body = new.body;
                    car.internals = new.internals;
                    min_r = min_r.min(row);
                    max_r = max_r.max(row);
                }
            }
            for (from, tape, boosts) in control_writes {
                for (step, controls) in tape.iter().enumerate() {
                    if let Some(Some(car)) = frames[from + step].state.cars.get_mut(p) {
                        car.controls = *controls;
                        min_r = min_r.min(from + step);
                        max_r = max_r.max(from + step);
                    }
                    if let Some(Some(car)) = frames[from + step + 1].state.cars.get_mut(p) {
                        car.previous_controls = *controls;
                        min_r = min_r.min(from + step + 1);
                        max_r = max_r.max(from + step + 1);
                    }
                }
                if let Some(boosts) = boosts {
                    for (step, &b) in boosts.iter().enumerate() {
                        if let Some(Some(car)) = frames[from + step + 1].state.cars.get_mut(p) {
                            car.boost = b;
                            min_r = min_r.min(from + step + 1);
                            max_r = max_r.max(from + step + 1);
                        }
                    }
                }
            }
            if min_r <= max_r {
                ws.touch(p, min_r, max_r);
            }
        } else {
            let end_clear = if tail_moved { last + 1 } else { last };
            for m in &mut moves[first + 1..end_clear] {
                *m = 0;
            }
        }
        first = if tail_moved { last + 1 } else { last };
    }
    let moves = &*moves;
    let placed = |i: usize| (updates[i] as i64 + moves[i]) as usize;
    // The `updates` group around each moved update: the rows between its old and new tick, and up to the next.
    let tick_of = |frames: &[Frame], i: usize| {
        // A late update's row shows it a tick after its own.
        if moves[i] == 0 {
            ticks[i]
        } else {
            Some(frames[placed(i)].replay_tick.saturating_sub(lates[i]))
        }
    };
    for i in 0..updates.len() {
        if moves[i] == 0 {
            continue;
        }
        let seg = frames[updates[i]].segment;
        let has_next_in_seg = i + 1 < updates.len() && frames[updates[i + 1]].segment == seg;
        let hi = if has_next_in_seg {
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
            } else if has_next_in_seg && row >= placed(i + 1) {
                i + 1
            } else {
                i
            };
            let tick = tick_of(frames, owner);
            if car_at(frames, row, p).is_some() {
                set_update(&mut frames[row], p, tick);
            }
            if let Some(slot) = frames[row].updates.car_updated.get_mut(p)
                && slot.is_some()
            {
                *slot = Some(row == placed(owner));
            }
        }
        if lo < hi {
            ws.touch(p, lo, hi - 1);
        }
    }
}

/// The car's last update at this row: its tick, or `None` for one whose tick was not inferred.
fn set_update(frame: &mut Frame, p: usize, update_tick: Option<u32>) {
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
}

/// How far a change of the driving controls may move (ticks), the gain (as `WORTH`) a move must bring, and the
/// moves tried per interval.
const CHANGE_REACH: usize = 4;
const CHANGE_WORTH: f32 = 0.25;
const CHANGE_MOVES: usize = 3;
/// Minimum analog step treated as a discrete edge (away from the `throttle == 0` coast/brake cliff) so
/// smooth Legendre curves written in earlier rounds do not trigger dozens of futile step-smearing shifts.
const ANALOG_EDGE_EPS: f32 = 0.025;

/// What `place_changes` did: intervals searched, and changes moved.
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

fn same_channel(ch: Channel, a: &Controls, b: &Controls) -> bool {
    match ch {
        Channel::Throttle => {
            let diff = (a.throttle - b.throttle).abs();
            if diff <= 1e-4 {
                true
            } else {
                // Preserve every coast/brake zero-crossing cliff; skip tiny smooth ramp steps.
                a.throttle * b.throttle > 0.0
                    && a.throttle.abs() >= 0.05
                    && b.throttle.abs() >= 0.05
                    && diff <= ANALOG_EDGE_EPS
            }
        }
        Channel::Steer => (a.steer - b.steer).abs() <= ANALOG_EDGE_EPS,
        Channel::Drive => {
            same_channel(Channel::Throttle, a, b) && same_channel(Channel::Steer, a, b)
        }
        Channel::Handbrake => a.handbrake == b.handbrake,
        Channel::Boost => a.boost == b.boost,
    }
}

fn apply_channel(ch: Channel, dst: &mut Controls, src: &Controls) {
    match ch {
        Channel::Throttle => dst.throttle = src.throttle,
        Channel::Steer => dst.steer = src.steer,
        Channel::Drive => {
            dst.throttle = src.throttle;
            dst.steer = src.steer;
        }
        Channel::Handbrake => dst.handbrake = src.handbrake,
        Channel::Boost => dst.boost = src.boost,
    }
}

fn change_error(state: &CarState, target: &Car, check_boost: bool) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let rot = rot_error_rad(state.phys.rot_mat, rot_mat(target));
    let ang = (state.phys.ang_vel - Vec3A::from(target.body.angular_velocity)).length();
    let boost = if check_boost {
        (state.boost - target.boost).abs()
    } else {
        0.0
    };
    pos + 0.1 * vel + 30.0 * rot + 3.0 * ang + 2.6 * boost
}

/// Residual vector for continuous 12D `(pos, vel, rot, ang_vel)` optimization: 3 pos (0.5 UU), 3 vel (5 UU/s),
/// 3 rot (0.5 deg), 3 ang_vel (0.05 rad/s).
fn ground_residual(
    state: &CarState,
    target_pos: Vec3A,
    target_vel: Vec3A,
    target_rot: Mat3A,
    target_ang: Vec3A,
) -> Option<[f32; 12]> {
    let dp = (state.phys.pos - target_pos) * 2.0;
    let dv = (state.phys.vel - target_vel) * 0.2;
    let dr = air::rotation_vector(state.phys.rot_mat, target_rot) * (1.0 / 0.008_726_646);
    let omega = if state.is_flipping {
        clamped_omega(state.phys.ang_vel)
    } else {
        state.phys.ang_vel
    };
    let dw = (omega - target_ang) * 20.0;
    let r = [
        dp.x, dp.y, dp.z, dv.x, dv.y, dv.z, dr.x, dr.y, dr.z, dw.x, dw.y, dw.z,
    ];
    r.iter().all(|v| v.is_finite()).then_some(r)
}

/// Solves a small symmetric positive-definite `dim x dim` linear system (`dim <= N`) via Gaussian elimination
/// with partial pivoting. Returns `None` if singular or non-finite.
fn solve_small<const N: usize>(
    mut a: [[f32; N]; N],
    mut b: [f32; N],
    dim: usize,
) -> Option<[f32; N]> {
    for col in 0..dim {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().take(dim).skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-9 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..dim {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..dim {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f32; N];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for k in (row + 1)..dim {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Regularized 1- or 2-segment `(pitch, yaw, roll)` Levenberg-Marquardt refinement over `span_lo..span_hi`
/// (landing pre-touchdown, post-takeoff air ticks, or airborne boosting orientation paths), directly through
/// RocketSim against full 12D `(pos, vel, rot, ang_vel)` at `b`. Never alters rising-jump press ticks.
#[allow(clippy::too_many_arguments)]
fn refine_air_span_12d(
    frames: &[Frame],
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    a: usize,
    start: &Car,
    start_seed: SeedState,
    target: &Car,
    base_tape: &[Controls],
    cur_rolled: &[CarState],
    flags: ([bool; 3], bool, bool),
    check_boost: bool,
    cur_cost: f32,
    ball_limit: Option<f32>,
    span_lo: usize,
    span_hi: usize,
    stay_air: bool,
    two_seg_min: usize,
) -> bool {
    const TRIGGER: f32 = 0.20;
    const GAIN: f32 = 0.06;
    const PRIOR_W: f32 = 0.4;
    const FD_STEP: f32 = 0.08;

    let len = base_tape.len();
    if cur_cost < TRIGGER
        || len == 0
        || cur_rolled.len() < len
        || span_hi <= span_lo
        || span_hi > len
    {
        return false;
    }
    let span = span_hi - span_lo;
    if span < 2 {
        return false;
    }
    let cur_end = &cur_rolled[len - 1];
    // Boost is invariant to `(pitch, yaw, roll)` in `Scratch` (`boost_pads_enabled = false`),
    // so skip and budget purely against pose error.
    let pose_cost = change_error(cur_end, target, false);
    if !pose_cost.is_finite() || pose_cost < TRIGGER {
        return false;
    }
    let max_accept: usize = if pose_cost >= 1.20 {
        6
    } else if pose_cost >= 0.50 {
        5
    } else {
        4
    };
    let max_trials: usize = if pose_cost >= 1.20 {
        10
    } else if pose_cost >= 0.50 {
        8
    } else {
        6
    };
    let mid = span_lo + span / 2;
    let dim: usize = if span >= two_seg_min { 6 } else { 3 };
    let count_transitions = |rolled: &[CarState]| -> (usize, usize) {
        let mut prev_gnd = start.internals.is_on_ground;
        let mut landings = 0usize;
        let mut takeoffs = 0usize;
        for s in rolled {
            let gnd = s.is_on_ground();
            if !prev_gnd && gnd {
                landings += 1;
            } else if prev_gnd && !gnd {
                takeoffs += 1;
            }
            prev_gnd = gnd;
        }
        (landings, takeoffs)
    };
    let (base_landings, base_takeoffs) = count_transitions(cur_rolled);
    let target_pos = Vec3A::from(target.body.position);
    let target_vel = Vec3A::from(target.body.velocity);
    let target_rot = rot_mat(target);
    let target_ang = Vec3A::from(target.body.angular_velocity);
    let ends = |s: &CarState| (jump_flags(s), s.is_on_ground(), s.is_jumping);
    let valid_roll = |rolled: &[CarState]| -> bool {
        let end = &rolled[len - 1];
        if ends(end) != flags || !flip_dir_ok(end, target) {
            return false;
        }
        if stay_air {
            rolled
                .iter()
                .all(|s| !s.is_on_ground() && s.wheels_with_contact().iter().all(Option::is_none))
        } else {
            let (l, t) = count_transitions(rolled);
            l <= base_landings && t <= base_takeoffs
        }
    };

    let build_tape_into = |u: &[f32; 6], out: &mut Vec<Controls>| {
        out.clear();
        out.extend_from_slice(base_tape);
        for k in span_lo..span_hi {
            // Never alter `(pitch, yaw, roll)` on a rising jump/dodge press tick.
            if base_tape[k].jump && (k == 0 || !base_tape[k - 1].jump) {
                continue;
            }
            let off = if dim == 6 && k >= mid { 3 } else { 0 };
            let c = &mut out[k];
            c.pitch = (c.pitch + u[off]).clamp(-1.0, 1.0);
            c.yaw = (c.yaw + u[off + 1]).clamp(-1.0, 1.0);
            c.roll = (c.roll + u[off + 2]).clamp(-1.0, 1.0);
        }
    };

    let mut u = [0.0f32; 6];
    let Some(mut r) = ground_residual(cur_end, target_pos, target_vel, target_rot, target_ang)
    else {
        return false;
    };
    let loss_of = |u: &[f32; 6], r: &[f32; 12]| -> f32 {
        let res: f32 = r.iter().map(|x| x * x).sum();
        let pri: f32 = u[..dim].iter().map(|x| x * x).sum();
        res + PRIOR_W * PRIOR_W * pri
    };
    let mut cur_loss = loss_of(&u, &r);
    let mut lambda = 1.0f32;
    let mut has_best = false;
    let mut jac_valid = false;
    let mut jac_is_broyden = false;
    let mut jac = [[0.0f32; 12]; 6];
    let mut zero_phys_mask = [false; 6];
    let prior_w = [PRIOR_W; 6];
    bufs.cur_rolled.clear();
    bufs.cur_rolled.extend_from_slice(&cur_rolled[..len]);
    build_tape_into(&u, &mut bufs.cur_tape);

    let mut accepted_steps = 0usize;
    let mut trials = 0usize;
    let mut broyden_refreshes = 0usize;
    while trials < max_trials {
        if accepted_steps >= max_accept {
            break;
        }
        if r.iter().map(|x| x * x).sum::<f32>() < 0.005 {
            break;
        }
        trials += 1;
        if !jac_valid {
            let saved_ticks = 3 * span_lo + if dim == 6 { 3 * mid } else { 0 };
            let record_probe_prefix = span_lo > 0 || dim == 6;
            let mut fd_base = FdBase::Uninit;
            zero_phys_mask = [false; 6];
            for j in 0..dim {
                let mut up = u;
                up[j] += FD_STEP;
                build_tape_into(&up, &mut bufs.probe_tape);
                let step = if controls_differ_quantized(
                    &bufs.probe_tape,
                    &bufs.cur_tape,
                    span_lo,
                    span_hi,
                ) {
                    FD_STEP
                } else {
                    up = u;
                    up[j] -= FD_STEP;
                    build_tape_into(&up, &mut bufs.probe_tape);
                    if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, span_lo, span_hi)
                    {
                        -FD_STEP
                    } else {
                        0.0
                    }
                };
                if step == 0.0
                    || crate::traj_refine::probe_has_zero_physics_effect(
                        &start_seed.car,
                        &bufs.cur_rolled,
                        &bufs.cur_tape,
                        &bufs.probe_tape,
                        span_lo,
                        span_hi,
                    )
                {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if matches!(fd_base, FdBase::Uninit) {
                    let backend = if record_probe_prefix {
                        scratch.roll_tape_record_prefix_probe(
                            start_seed,
                            &bufs.cur_tape,
                            len,
                            false,
                            &mut bufs.rolled_buf,
                        )
                    } else {
                        scratch.roll_tape_seed_into_probe(
                            start_seed,
                            &bufs.cur_tape,
                            &mut bufs.rolled_buf,
                        )
                    };
                    if valid_roll(&bufs.rolled_buf)
                        && let Some(rb) = ground_residual(
                            &bufs.rolled_buf[len - 1],
                            target_pos,
                            target_vel,
                            target_rot,
                            target_ang,
                        )
                    {
                        fd_base = FdBase::Probe(backend, rb);
                    } else {
                        fd_base = FdBase::Exact;
                        if saved_ticks > len && !scratch.has_prefix(&start_seed, &bufs.cur_tape) {
                            scratch.roll_tape_record_prefix(
                                start_seed,
                                &bufs.cur_tape,
                                len,
                                false,
                                &mut bufs.rolled_buf,
                            );
                        }
                    }
                }
                let base_r = match fd_base {
                    FdBase::Probe(backend, rb)
                        if scratch.roll_tape_seed_into_probe_pinned(
                            start_seed,
                            &bufs.probe_tape,
                            backend,
                            &mut bufs.rolled_buf,
                        ) =>
                    {
                        rb
                    }
                    _ => {
                        scratch.roll_tape_seed_into(
                            start_seed,
                            &bufs.probe_tape,
                            &mut bufs.rolled_buf,
                        );
                        r
                    }
                };
                if !valid_roll(&bufs.rolled_buf) {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if let Some(rp) = ground_residual(
                    &bufs.rolled_buf[len - 1],
                    target_pos,
                    target_vel,
                    target_rot,
                    target_ang,
                ) {
                    let mut all_zero = true;
                    for i in 0..12 {
                        let d = (rp[i] - base_r[i]) / step;
                        jac[j][i] = d;
                        if d != 0.0 {
                            all_zero = false;
                        }
                    }
                    if all_zero {
                        jac[j] = [0.0; 12];
                    }
                    zero_phys_mask[j] = all_zero;
                } else {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                }
            }
            jac_valid = true;
            jac_is_broyden = false;
        }
        let Some(delta) = solve_lm_step(&jac, &r, &u, &prior_w, lambda, 12, dim) else {
            if jac_is_broyden {
                invalidate_broyden(
                    &mut jac_valid,
                    &mut jac_is_broyden,
                    &mut broyden_refreshes,
                    &mut trials,
                );
                continue;
            }
            break;
        };
        let mut u_new = u;
        for j in 0..dim {
            u_new[j] = (u[j] + delta[j]).clamp(-2.0, 2.0);
        }
        build_tape_into(&u_new, &mut bufs.probe_tape);
        let mut accepted = false;
        if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, span_lo, span_hi) {
            scratch.roll_tape_opt(
                start_seed,
                &bufs.probe_tape,
                len,
                ball_limit.is_some(),
                &mut bufs.rolled_buf,
            );
            if valid_roll(&bufs.rolled_buf)
                && ball_limit
                    .is_none_or(|lim| ball_error(&scratch.ball_state(), &frames[a + len]) <= lim)
                && let Some(r_new) = ground_residual(
                    &bufs.rolled_buf[len - 1],
                    target_pos,
                    target_vel,
                    target_rot,
                    target_ang,
                )
            {
                let new_loss = loss_of(&u_new, &r_new);
                if new_loss.is_finite() && new_loss < cur_loss {
                    let prev_loss = cur_loss;
                    let actual_red = prev_loss - new_loss;
                    let u_old = u;
                    let r_old = r;
                    u = u_new;
                    r = r_new;
                    cur_loss = new_loss;
                    std::mem::swap(&mut bufs.cur_tape, &mut bufs.probe_tape);
                    bufs.cur_rolled.clone_from(&bufs.rolled_buf);
                    bufs.best_tape.clone_from(&bufs.cur_tape);
                    bufs.best_rolled.clone_from(&bufs.rolled_buf);
                    has_best = true;
                    lambda = (lambda * 0.5).max(1e-3);
                    accepted_steps += 1;
                    let new_res_sq: f32 = r_new.iter().map(|x| x * x).sum();
                    if new_res_sq < 0.005
                        || (actual_red < 0.001 && lambda <= 4.0)
                        || (actual_red < prev_loss * 1e-2 && actual_red < 0.005)
                    {
                        break;
                    }
                    let mut s = [0.0f32; 6];
                    for j in 0..dim {
                        s[j] = u_new[j] - u_old[j];
                    }
                    let pred_red =
                        lm_predicted_reduction(&jac, 12, dim, &u_old, &u_new, &r_old, &prior_w);
                    let updated = pred_red.is_finite()
                        && pred_red > 1e-9
                        && actual_red > 0.15 * pred_red
                        && air_broyden_step_mask(
                            base_tape,
                            &bufs.probe_tape,
                            &bufs.cur_tape,
                            &u_old,
                            &u_new,
                            &zero_phys_mask,
                            dim,
                            span_lo,
                            mid,
                            span_hi,
                            true,
                        )
                        .is_some_and(|step_mask| {
                            broyden_rank1_update(&mut jac, dim, &s, &r_old, &r_new, &step_mask)
                        });
                    jac_valid = updated;
                    jac_is_broyden = updated;
                    accepted = true;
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
            } else {
                lambda *= 4.0;
                if lambda > 1e3 {
                    break;
                }
            }
        }
    }

    if !has_best {
        return false;
    }
    let new_end = &bufs.best_rolled[len - 1];
    let new_cost = change_error(new_end, target, check_boost);
    let old_lin = error(cur_end, target);
    let new_lin = error(new_end, target);
    let old_rot = rot_error_rad(cur_end.phys.rot_mat, target_rot);
    let new_rot = rot_error_rad(new_end.phys.rot_mat, target_rot);
    let rot_slack = if stay_air { 0.005 } else { 0.01 };
    new_cost.is_finite()
        && new_lin.is_finite()
        && new_rot.is_finite()
        && new_cost < cur_cost - GAIN
        && new_lin <= old_lin + 0.15
        && new_rot <= old_rot + rot_slack
}

/// Regularized continuous `(steer, throttle)` Levenberg-Marquardt refinement on a grounded/wall interval `[a, b)`:
/// fits an orthogonal Legendre polynomial offset `[d_s0, d_t0, d_s1, d_t1, d_s2]` (`dim = 2` for `len < 4`,
/// `4` for `len >= 4`, `5` with quadratic steer for `len >= 8`) plus bidirectional braking-cliff seeding against
/// full 12D `(pos, vel, rot, ang_vel)` at `b`, staying close to recorded controls via per-mode prior regularization.
#[allow(clippy::too_many_arguments)]
fn refine_ground_analog(
    frames: &[Frame],
    scratch: &mut Scratch,
    bufs: &mut LmBufs,
    a: usize,
    start: &Car,
    start_seed: SeedState,
    target: &Car,
    base_tape: &[Controls],
    base_rolled: &[CarState],
    flags: ([bool; 3], bool, bool),
    check_boost: bool,
    cur_cost: f32,
    ball_limit: Option<f32>,
) -> bool {
    const ANALOG_TRIGGER: f32 = 0.16;
    const ANALOG_GAIN: f32 = 0.05;
    const PRIOR_W: [f32; 5] = [0.40, 0.40, 0.45, 0.45, 0.65];
    const FD_STEP: f32 = 0.08;

    let len = base_tape.len();
    if cur_cost < ANALOG_TRIGGER || len == 0 || base_rolled.len() < len {
        return false;
    }
    let cur_end = &base_rolled[len - 1];
    // Boost is invariant to `(steer, throttle)` in `Scratch` (`boost_pads_enabled = false`),
    // so skip pure boost-quantization errors and budget LM purely against pose error.
    let pose_cost = change_error(cur_end, target, false);
    if !pose_cost.is_finite() || pose_cost < ANALOG_TRIGGER {
        return false;
    }
    let max_accept: usize = if pose_cost >= 1.00 {
        6
    } else if pose_cost >= 0.35 {
        5
    } else {
        4
    };
    let max_trials: usize = if pose_cost >= 1.00 {
        11
    } else if pose_cost >= 0.35 {
        9
    } else {
        7
    };
    let dim: usize = if len >= 8 {
        5
    } else if len >= 4 {
        4
    } else {
        2
    };
    let target_pos = Vec3A::from(target.body.position);
    let target_vel = Vec3A::from(target.body.velocity);
    let target_rot = rot_mat(target);
    let target_ang = Vec3A::from(target.body.angular_velocity);
    let ends = |s: &CarState| (jump_flags(s), s.is_on_ground(), s.is_jumping);

    let Some(mut r) = ground_residual(cur_end, target_pos, target_vel, target_rot, target_ang)
    else {
        return false;
    };
    bufs.seed_tape.clear();
    bufs.seed_tape.extend_from_slice(base_tape);
    bufs.cur_rolled.clear();
    bufs.cur_rolled.extend_from_slice(&base_rolled[..len]);
    let mut has_best = false;
    let mut seed_cost = cur_cost;
    let mut seed_pose_cost = pose_cost;

    // Bidirectional braking-cliff seed & prefix-grouped split search: RocketSim jumps discontinuously across
    // `throttle == 0` between drive (+1600 UU/s^2), coast (-525 UU/s^2), and braking (-3500 UU/s^2), so
    // local FD cannot cross into/out of braking or place mid-interval brake<->coast transitions.
    if pose_cost >= 0.40 && !base_tape.iter().all(|c| c.boost) {
        let start_fwd = rot_mat(start).x_axis;
        let v_fwd = Vec3A::from(start.body.velocity).dot(start_fwd);
        let dv_fwd = (target_vel - cur_end.phys.vel).dot(cur_end.phys.rot_mat.x_axis);
        let alt_val = if (v_fwd > 120.0 && dv_fwd < -50.0)
            || (v_fwd < -120.0 && dv_fwd < -50.0 && base_tape.iter().any(|c| c.throttle > 0.0))
        {
            Some(-1.0_f32)
        } else if (v_fwd < -120.0 && dv_fwd > 50.0)
            || (v_fwd > 120.0 && dv_fwd > 50.0 && base_tape.iter().any(|c| c.throttle < 0.0))
        {
            Some(1.0_f32)
        } else {
            None
        };
        if let Some(alt_val) = alt_val {
            const CLIFF_PROBE_SLACK: f32 = 0.12;
            const CLIFF_BALL_SLACK: f32 = 0.25;
            if len >= 2 && !scratch.has_prefix_probe(&start_seed, base_tape) {
                scratch.roll_tape_record_prefix_probe(
                    start_seed,
                    base_tape,
                    len,
                    false,
                    &mut bufs.rolled_buf,
                );
            }
            let seen_cliff = &mut bufs.seen_cliff;
            seen_cliff.clear();
            let mut base_thr = [0u8; LONGEST];
            for (k, c) in base_tape.iter().enumerate() {
                base_thr[k] = quantize_axis_byte(c.throttle);
            }
            seen_cliff.push(base_thr);
            let mut cand_thr = [0u8; LONGEST];
            let cand_buf = &mut bufs.cand_buf;
            let rolled_buf = &mut bufs.rolled_buf;
            let seed_tape = &mut bufs.seed_tape;
            let cur_rolled = &mut bufs.cur_rolled;
            let best_tape = &mut bufs.best_tape;
            let best_rolled = &mut bufs.best_rolled;
            let mut try_seed =
                |cand: &[Controls], q_thr: &[u8; LONGEST], record_prefix: bool| -> Option<f32> {
                    if seed_pose_cost < 0.12 || seen_cliff.iter().any(|s| s[..len] == q_thr[..len])
                    {
                        return None;
                    }
                    seen_cliff.push(*q_thr);
                    if record_prefix {
                        scratch.roll_tape_record_prefix_probe(
                            start_seed,
                            cand,
                            len,
                            ball_limit.is_some(),
                            rolled_buf,
                        );
                    } else {
                        scratch.roll_tape_opt_probe(
                            start_seed,
                            cand,
                            len,
                            ball_limit.is_some(),
                            rolled_buf,
                        );
                    }
                    if ball_limit.is_some_and(|lim| {
                        ball_error(&scratch.ball_state(), &frames[a + len]) > lim + CLIFF_BALL_SLACK
                    }) {
                        return None;
                    }
                    let c_probe = change_error(&rolled_buf[len - 1], target, check_boost);
                    if !c_probe.is_finite() {
                        return None;
                    }
                    let promising = c_probe < cur_cost - 0.25 + CLIFF_PROBE_SLACK
                        && c_probe < cur_cost * 0.80 + CLIFF_PROBE_SLACK
                        && c_probe < seed_cost + CLIFF_PROBE_SLACK;
                    if !promising {
                        return Some(c_probe);
                    }
                    // Verify every promising braking-cliff candidate with exact `step_tick()`.
                    scratch.roll_tape_opt(start_seed, cand, len, ball_limit.is_some(), rolled_buf);
                    if ends(&rolled_buf[len - 1]) == flags
                        && flip_dir_ok(&rolled_buf[len - 1], target)
                        && ball_limit.is_none_or(|lim| {
                            ball_error(&scratch.ball_state(), &frames[a + len]) <= lim
                        })
                        && let Some(rc) = ground_residual(
                            &rolled_buf[len - 1],
                            target_pos,
                            target_vel,
                            target_rot,
                            target_ang,
                        )
                    {
                        let c = change_error(&rolled_buf[len - 1], target, check_boost);
                        if c.is_finite() {
                            if c < cur_cost - 0.25 && c < cur_cost * 0.80 && c < seed_cost - 1e-4 {
                                seed_cost = c;
                                seed_pose_cost = change_error(&rolled_buf[len - 1], target, false);
                                r = rc;
                                seed_tape.clear();
                                seed_tape.extend_from_slice(cand);
                                cur_rolled.clone_from(rolled_buf);
                                best_tape.clone_from(seed_tape);
                                best_rolled.clone_from(rolled_buf);
                                has_best = true;
                            }
                            return Some(c);
                        }
                    }
                    None
                };
            fn run_split_dir<F>(
                base_tape: &[Controls],
                base_thr: &[u8; LONGEST],
                v_pre: Option<f32>,
                v_suf: Option<f32>,
                cand_buf: &mut Vec<Controls>,
                cand_thr: &mut [u8; LONGEST],
                try_seed: &mut F,
            ) where
                F: FnMut(&[Controls], &[u8; LONGEST], bool) -> Option<f32>,
            {
                let len = base_tape.len();
                let q_pre = v_pre.map(quantize_axis_byte);
                let q_suf = v_suf.map(quantize_axis_byte);
                let mut eval_split = |split: usize| -> Option<f32> {
                    cand_buf.clear();
                    cand_buf.extend_from_slice(base_tape);
                    for (k, c) in cand_buf.iter_mut().enumerate() {
                        let (v, q) = if k < split {
                            (v_pre, q_pre)
                        } else {
                            (v_suf, q_suf)
                        };
                        if let Some(val) = v {
                            c.throttle = val;
                            cand_thr[k] = q.unwrap_or(base_thr[k]);
                        } else {
                            cand_thr[k] = base_thr[k];
                        }
                    }
                    try_seed(cand_buf, cand_thr, false)
                };
                if len <= 8 {
                    for split in 1..len {
                        let _ = eval_split(split);
                    }
                } else {
                    let mut best_split: Option<(usize, f32)> = None;
                    let mut split = 1usize;
                    while split < len {
                        if let Some(c) = eval_split(split)
                            && best_split.is_none_or(|(_, bc)| c < bc)
                        {
                            best_split = Some((split, c));
                        }
                        split += 2;
                    }
                    if let Some(c) = eval_split(len - 1)
                        && best_split.is_none_or(|(_, bc)| c < bc)
                    {
                        best_split = Some((len - 1, c));
                    }
                    if let Some((bs, _)) = best_split {
                        if bs > 1 {
                            let _ = eval_split(bs - 1);
                        }
                        if bs + 1 < len {
                            let _ = eval_split(bs + 1);
                        }
                    }
                }
            }
            let fill_const =
                |val: f32, cand_buf: &mut Vec<Controls>, cand_thr: &mut [u8; LONGEST]| {
                    cand_buf.clear();
                    cand_buf.extend_from_slice(base_tape);
                    let qv = quantize_axis_byte(val);
                    for (k, c) in cand_buf.iter_mut().enumerate() {
                        c.throttle = val;
                        cand_thr[k] = qv;
                    }
                };
            let has_nonzero = base_tape.iter().any(|c| c.throttle.abs() > 0.05);
            let has_opposite = base_tape.iter().any(|c| c.throttle * alt_val < -0.05);
            // Group 1: `base_tape` prefix (already pinned in `Scratch::probe_prefix`).
            if len >= 2 {
                run_split_dir(
                    base_tape,
                    &base_thr,
                    None,
                    Some(alt_val),
                    cand_buf,
                    &mut cand_thr,
                    &mut try_seed,
                );
                if has_nonzero {
                    run_split_dir(
                        base_tape,
                        &base_thr,
                        None,
                        Some(0.0),
                        cand_buf,
                        &mut cand_thr,
                        &mut try_seed,
                    );
                }
            }
            // Group 2: all-`alt_val` seed (pinned) + `alt_val`-prefix splits.
            fill_const(alt_val, cand_buf, &mut cand_thr);
            let _ = try_seed(cand_buf, &cand_thr, len >= 2);
            if len >= 2 {
                run_split_dir(
                    base_tape,
                    &base_thr,
                    Some(alt_val),
                    None,
                    cand_buf,
                    &mut cand_thr,
                    &mut try_seed,
                );
                if has_opposite {
                    run_split_dir(
                        base_tape,
                        &base_thr,
                        Some(alt_val),
                        Some(0.0),
                        cand_buf,
                        &mut cand_thr,
                        &mut try_seed,
                    );
                }
            }
            // Group 3: all-`0.0` seed (pinned) + `0.0`-prefix splits.
            fill_const(0.0_f32, cand_buf, &mut cand_thr);
            let _ = try_seed(
                cand_buf,
                &cand_thr,
                len >= 2 && (has_nonzero || has_opposite),
            );
            if len >= 2 {
                if has_nonzero {
                    run_split_dir(
                        base_tape,
                        &base_thr,
                        Some(0.0),
                        None,
                        cand_buf,
                        &mut cand_thr,
                        &mut try_seed,
                    );
                }
                if has_opposite {
                    run_split_dir(
                        base_tape,
                        &base_thr,
                        Some(0.0),
                        Some(alt_val),
                        cand_buf,
                        &mut cand_thr,
                        &mut try_seed,
                    );
                }
            }
        }
    }

    let inv_len = 1.0 / len as f32;
    let build_tape_into = |seed_tape: &[Controls], u: &[f32; 5], out: &mut Vec<Controls>| {
        out.clear();
        out.extend_from_slice(seed_tape);
        for (k, c) in out.iter_mut().enumerate() {
            let t = 2.0 * (k as f32 + 0.5) * inv_len - 1.0;
            let ds = if dim == 5 {
                u[0] + u[2] * t + u[4] * (1.5 * t * t - 0.5)
            } else if dim == 4 {
                u[0] + u[2] * t
            } else {
                u[0]
            };
            let dt = if dim >= 4 { u[1] + u[3] * t } else { u[1] };
            c.steer = (c.steer + ds).clamp(-1.0, 1.0);
            c.throttle = (c.throttle + dt).clamp(-1.0, 1.0);
        }
    };

    let mut u = [0.0f32; 5];
    let loss_of = |u: &[f32; 5], r: &[f32; 12]| -> f32 {
        let res: f32 = r.iter().map(|x| x * x).sum();
        let pri: f32 = (0..dim)
            .map(|j| PRIOR_W[j] * PRIOR_W[j] * u[j] * u[j])
            .sum();
        res + pri
    };
    let mut cur_loss = loss_of(&u, &r);
    let mut lambda = 1.0f32;
    let mut jac_valid = false;
    let mut jac_is_broyden = false;
    let mut jac = [[0.0f32; 12]; 5];
    let mut zero_phys_mask = [false; 5];
    build_tape_into(&bufs.seed_tape, &u, &mut bufs.cur_tape);

    let mut accepted_steps = 0usize;
    let mut trials = 0usize;
    let mut broyden_refreshes = 0usize;
    while trials < max_trials {
        if accepted_steps >= max_accept {
            break;
        }
        if r.iter().map(|x| x * x).sum::<f32>() < 0.005 {
            break;
        }
        trials += 1;
        if !jac_valid {
            let mut fd_base = FdBase::Uninit;
            zero_phys_mask = [false; 5];
            for j in 0..dim {
                let mut up = u;
                up[j] += FD_STEP;
                build_tape_into(&bufs.seed_tape, &up, &mut bufs.probe_tape);
                let step = if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, 0, len) {
                    FD_STEP
                } else {
                    up = u;
                    up[j] -= FD_STEP;
                    build_tape_into(&bufs.seed_tape, &up, &mut bufs.probe_tape);
                    if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, 0, len) {
                        -FD_STEP
                    } else {
                        0.0
                    }
                };
                if step == 0.0
                    || crate::traj_refine::probe_has_zero_physics_effect(
                        &start_seed.car,
                        &bufs.cur_rolled,
                        &bufs.cur_tape,
                        &bufs.probe_tape,
                        0,
                        len,
                    )
                {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if matches!(fd_base, FdBase::Uninit) {
                    let backend = scratch.roll_tape_seed_into_probe(
                        start_seed,
                        &bufs.cur_tape,
                        &mut bufs.rolled_buf,
                    );
                    let base_end = &bufs.rolled_buf[len - 1];
                    if ends(base_end) == flags
                        && let Some(rb) = ground_residual(
                            base_end, target_pos, target_vel, target_rot, target_ang,
                        )
                    {
                        fd_base = FdBase::Probe(backend, rb);
                    } else {
                        fd_base = FdBase::Exact;
                    }
                }
                let base_r = match fd_base {
                    FdBase::Probe(backend, rb)
                        if scratch.roll_tape_seed_into_probe_pinned(
                            start_seed,
                            &bufs.probe_tape,
                            backend,
                            &mut bufs.rolled_buf,
                        ) =>
                    {
                        rb
                    }
                    _ => {
                        scratch.roll_tape_seed_into(
                            start_seed,
                            &bufs.probe_tape,
                            &mut bufs.rolled_buf,
                        );
                        r
                    }
                };
                let end = &bufs.rolled_buf[len - 1];
                if ends(end) != flags {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                    continue;
                }
                if let Some(rp) =
                    ground_residual(end, target_pos, target_vel, target_rot, target_ang)
                {
                    let mut all_zero = true;
                    for i in 0..12 {
                        let d = (rp[i] - base_r[i]) / step;
                        jac[j][i] = d;
                        if d != 0.0 {
                            all_zero = false;
                        }
                    }
                    if all_zero {
                        jac[j] = [0.0; 12];
                    }
                    zero_phys_mask[j] = all_zero;
                } else {
                    jac[j] = [0.0; 12];
                    zero_phys_mask[j] = true;
                }
            }
            jac_valid = true;
            jac_is_broyden = false;
        }
        let Some(delta) = solve_lm_step(&jac, &r, &u, &PRIOR_W, lambda, 12, dim) else {
            if jac_is_broyden {
                invalidate_broyden(
                    &mut jac_valid,
                    &mut jac_is_broyden,
                    &mut broyden_refreshes,
                    &mut trials,
                );
                continue;
            }
            break;
        };
        let mut u_new = u;
        for j in 0..dim {
            let bound = if j == 4 { 1.0 } else { 2.0 };
            u_new[j] = (u[j] + delta[j]).clamp(-bound, bound);
        }
        build_tape_into(&bufs.seed_tape, &u_new, &mut bufs.probe_tape);
        let mut accepted = false;
        if controls_differ_quantized(&bufs.probe_tape, &bufs.cur_tape, 0, len) {
            scratch.roll_tape_opt(
                start_seed,
                &bufs.probe_tape,
                len,
                ball_limit.is_some(),
                &mut bufs.rolled_buf,
            );
            if ends(&bufs.rolled_buf[len - 1]) == flags
                && flip_dir_ok(&bufs.rolled_buf[len - 1], target)
                && ball_limit
                    .is_none_or(|lim| ball_error(&scratch.ball_state(), &frames[a + len]) <= lim)
                && let Some(r_new) = ground_residual(
                    &bufs.rolled_buf[len - 1],
                    target_pos,
                    target_vel,
                    target_rot,
                    target_ang,
                )
            {
                let new_loss = loss_of(&u_new, &r_new);
                if new_loss.is_finite() && new_loss < cur_loss {
                    let prev_loss = cur_loss;
                    let actual_red = prev_loss - new_loss;
                    let u_old = u;
                    let r_old = r;
                    u = u_new;
                    r = r_new;
                    cur_loss = new_loss;
                    std::mem::swap(&mut bufs.cur_tape, &mut bufs.probe_tape);
                    bufs.cur_rolled.clone_from(&bufs.rolled_buf);
                    bufs.best_tape.clone_from(&bufs.cur_tape);
                    bufs.best_rolled.clone_from(&bufs.rolled_buf);
                    has_best = true;
                    lambda = (lambda * 0.5).max(1e-3);
                    accepted_steps += 1;
                    let new_res_sq: f32 = r_new.iter().map(|x| x * x).sum();
                    if new_res_sq < 0.005
                        || (actual_red < 0.001 && lambda <= 4.0)
                        || (actual_red < prev_loss * 1e-2 && actual_red < 0.005)
                    {
                        break;
                    }
                    let mut s = [0.0f32; 5];
                    for j in 0..dim {
                        s[j] = u_new[j] - u_old[j];
                    }
                    let pred_red =
                        lm_predicted_reduction(&jac, 12, dim, &u_old, &u_new, &r_old, &PRIOR_W);
                    let updated = pred_red.is_finite()
                        && pred_red > 1e-9
                        && actual_red > 0.15 * pred_red
                        && ground_broyden_step_mask(
                            &bufs.seed_tape,
                            &bufs.probe_tape,
                            &bufs.cur_tape,
                            &u_old,
                            &u_new,
                            &zero_phys_mask,
                            dim,
                        )
                        .is_some_and(|step_mask| {
                            broyden_rank1_update(&mut jac, dim, &s, &r_old, &r_new, &step_mask)
                        });
                    jac_valid = updated;
                    jac_is_broyden = updated;
                    accepted = true;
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
            } else {
                lambda *= 4.0;
                if lambda > 1e3 {
                    break;
                }
            }
        }
    }

    if !has_best {
        return false;
    }
    let new_end = &bufs.best_rolled[len - 1];
    let new_cost = change_error(new_end, target, check_boost);
    let old_lin = error(cur_end, target);
    let new_lin = error(new_end, target);
    let old_rot = rot_error_rad(cur_end.phys.rot_mat, target_rot);
    let new_rot = rot_error_rad(new_end.phys.rot_mat, target_rot);
    new_cost.is_finite()
        && new_lin.is_finite()
        && new_rot.is_finite()
        && new_cost < cur_cost - ANALOG_GAIN
        && new_lin <= old_lin + 0.15
        && new_rot <= old_rot + 0.01
}

#[inline]
fn controls_eq(a: &[Controls], b: &[Controls]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| control_bits_eq(x, y))
}

/// Exact RocketSim quantized driving-control key for `place_changes` (`pitch/yaw/roll/jump` are unchanged
/// during discrete driving moves; RocketSim quantizes `throttle` and `steer` to 8-bit before physics).
#[inline]
fn pack_driving_tape(tape: &[Controls], dst: &mut [u32; LONGEST]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for (k, c) in tape.iter().enumerate() {
        let v = u32::from(quantize_axis_byte(c.throttle))
            | (u32::from(quantize_axis_byte(c.steer)) << 8)
            | (u32::from(c.handbrake) << 16)
            | (u32::from(c.boost) << 17);
        dst[k] = v;
        h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
    }
    h
}

/// Places the changes of the driving controls (throttle, steer, handbrake, boost) of a car alone between two
/// updates, moving each channel independently (including across interval boundaries) against full state error
/// (position, velocity, rotation, angular velocity, and boost consistency). Cross-interval stateful channels
/// (`handbrake`, `boost`) use 2-interval open-loop lookahead `[a -> b -> c]` when `[b, c]` is clean, and updated
/// `internals` propagate cleanly across intervals without breaking the `SAME` check. Air controls are left to
/// BVP re-solve, and the jump control stays.
pub(crate) fn place_changes(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    seen: &mut Seen,
    ws: &mut Workspace,
) -> Changes {
    const HANDBRAKE_REACH: usize = 6;
    const BOOST_REACH: usize = 6;
    const BOOST_PER_TICK: f32 = 100.0 / 3.0 / 120.0;
    const PROBE_GAIN_MARGIN: f32 = 0.12;
    const PROBE_MIN_GAIN: f32 = CHANGE_WORTH * 0.6;
    const PROBE_BALL_SLACK: f32 = 0.25;
    struct ChangeLookahead {
        c: usize,
        target_c: Car,
        flags_c: ([bool; 3], bool, bool),
        check_boost_c: bool,
        ball_limit_c: Option<f32>,
        base_boost_err_c: f32,
    }
    #[derive(Clone, Copy)]
    enum CachedEval {
        Invalid,
        Exact(f32),
        Probe(f32),
        LowerBound(f32),
    }

    let mut done = Changes::default();
    let ends = |s: &CarState| (jump_flags(s), s.is_on_ground(), s.is_jumping);
    let mut rolled_buf = std::mem::take(&mut ws.rolled_buf);
    let mut tried_buf = std::mem::take(&mut ws.tried_buf);
    let mut updates = std::mem::take(&mut ws.updates_buf);
    let mut now = std::mem::take(&mut ws.marks_buf);
    let mut tape = std::mem::take(&mut ws.tape_buf);
    let mut plain = std::mem::take(&mut ws.plain_buf);
    let mut kept = std::mem::take(&mut ws.kept_buf);
    let mut lm_bufs = std::mem::take(&mut ws.lm_bufs);
    let mut best_tape: Vec<Controls> = Vec::new();
    let mut best_rolled: Vec<CarState> = Vec::new();
    let mut tape_bc_buf: Vec<Controls> = Vec::new();
    let mut seen_tapes: Vec<(u64, bool, [u32; LONGEST], CachedEval)> = Vec::new();
    let mut cur_q = [0u32; LONGEST];
    let mut try_q = [0u32; LONGEST];
    for p in 0..hitboxes.len() {
        update_rows_into(frames, p, &mut updates);
        marks_into(frames, p, &mut now);
        let p_gen = ws.ver_gen();
        let mut prev_orig: Option<(usize, Car)> = None;
        for i in 0..updates.len().saturating_sub(1) {
            let (a, b) = (updates[i], updates[i + 1]);
            let propagated = prev_orig
                .take()
                .filter(|(row, _)| *row == a)
                .map(|(_, orig)| orig);
            let next_c = updates.get(i + 2).copied();
            let changes_ver = if propagated.is_none() {
                if !changed(
                    seen.get(p),
                    &now,
                    a.saturating_sub(CHANGE_REACH),
                    b + CHANGE_REACH,
                ) {
                    continue;
                }
                let hi_read = next_c.unwrap_or(b);
                let v = (next_c, ws.max_ver_all(a.saturating_sub(1), hi_read));
                if ws.changes_tried[p].get(&(a, b)) == Some(&v) {
                    continue;
                }
                Some(v)
            } else {
                None
            };
            if !alone(frames, p, a, b, CHANGES) {
                if let Some(v) = changes_ver {
                    ws.changes_tried[p].insert((a, b), v);
                }
                continue;
            }
            tape.clear();
            for row in a..b {
                tape.push(car_at(frames, row, p).expect("alone").controls);
            }
            let start = *car_at(frames, a, p).expect("alone");
            let target = *car_at(frames, b, p).expect("alone");
            let len = b - a;
            let last = car_at(frames, b - 1, p).expect("alone");
            if let Some(orig_start) = propagated {
                let Some(orig_seed) = Scratch::prepare_seed(frames, &orig_start, a) else {
                    continue;
                };
                ws.scratches[p].roll_tape_seed_into(orig_seed, &tape, &mut rolled_buf);
                if (rolled_buf[len - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME
                {
                    continue;
                }
            }
            let Some(start_seed) = Scratch::prepare_seed(frames, &start, a) else {
                if let Some(v) = changes_ver {
                    ws.changes_tried[p].insert((a, b), v);
                }
                continue;
            };
            let need_ball = min_ball_dist(frames, p, a, b) < BALL_GUARD_DIST;
            ws.scratches[p].roll_tape_record_prefix(start_seed, &tape, len, need_ball, &mut plain);
            if propagated.is_none()
                && (plain[len - 2].phys.pos - Vec3A::from(last.body.position)).length() >= SAME
            {
                if let Some(v) = changes_ver {
                    ws.changes_tried[p].insert((a, b), v);
                }
                continue;
            }
            let ball_limit =
                need_ball.then(|| ball_error(&ws.scratches[p].ball_state(), &frames[b]) + 1.0);
            let no_pad = no_boost_pickup(frames, p, a, b);
            let plain_end = &plain[len - 1];
            let check_boost = no_pad && (plain_end.boost - target.boost).abs() < 3.0;
            let shown = &target.internals;
            let expected_flags = (car_jumps(&target), shown.is_on_ground, shown.is_jumping);
            let flags = ends(plain_end);
            if flags != expected_flags {
                if let Some(v) = changes_ver {
                    ws.changes_tried[p].insert((a, b), v);
                }
                continue;
            }
            let mut least = change_error(plain_end, &target, check_boost);
            let mut pose_least = change_error(plain_end, &target, false);
            let mut has_kept = false;
            if least >= 0.16 {
                let any_ground = start.internals.is_on_ground
                    || target.internals.is_on_ground
                    || plain.iter().any(|s| {
                        s.is_on_ground() || s.wheels_with_contact().iter().any(Option::is_some)
                    });
                // `Scratch` disables boost pads, so `start.boost <= 0.0` can never boost inside `[a, b)`.
                let has_boost = start.boost > 0.0;
                let prev_ctrl = a
                    .checked_sub(1)
                    .and_then(|r| car_at(frames, r, p))
                    .map(|c| c.controls);
                let next_ctrl = car_at(frames, b, p).map(|c| c.controls);
                let has_hb = any_ground
                    && (start.internals.handbrake_value > 0.01
                        || target.internals.handbrake_value > 0.01
                        || tape.iter().any(|c| c.handbrake)
                        || next_ctrl.is_some_and(|c| c.handbrake)
                        || prev_ctrl.is_some_and(|c| c.handbrake));
                let hb_has_edge = has_hb
                    && (tape.windows(2).any(|w| w[0].handbrake != w[1].handbrake)
                        || prev_ctrl.is_some_and(|c| c.handbrake != tape[0].handbrake)
                        || next_ctrl.is_some_and(|c| c.handbrake != tape[len - 1].handbrake));
                let boost_has_edge = has_boost
                    && (tape.windows(2).any(|w| w[0].boost != w[1].boost)
                        || prev_ctrl.is_some_and(|c| c.boost != tape[0].boost)
                        || next_ctrl.is_some_and(|c| c.boost != tape[len - 1].boost));
                let boost_all_same = has_boost
                    && check_boost
                    && (tape.iter().all(|c| !c.boost) || tape.iter().all(|c| c.boost));
                let worth_search = pose_least >= 0.16
                    || (least >= CHANGE_WORTH && (boost_has_edge || boost_all_same || hb_has_edge));
                if worth_search {
                    done.searched += 1;
                    let mut channels = [Channel::Throttle; 5];
                    let mut n_channels = 0usize;
                    if any_ground {
                        channels[n_channels] = Channel::Steer;
                        n_channels += 1;
                        channels[n_channels] = Channel::Throttle;
                        n_channels += 1;
                        channels[n_channels] = Channel::Drive;
                        n_channels += 1;
                        if has_hb {
                            channels[n_channels] = Channel::Handbrake;
                            n_channels += 1;
                        }
                    } else {
                        channels[n_channels] = Channel::Throttle;
                        n_channels += 1;
                    }
                    if has_boost {
                        channels[n_channels] = Channel::Boost;
                        n_channels += 1;
                    }
                    let scratch = &mut ws.scratches[p];
                    // Optional 2-interval open-loop lookahead `[a -> b -> c]` for stateful `Handbrake` & `Boost`,
                    // built only when a Handbrake or Boost move could be generated, reusing `Scratch::prefix`
                    // for `[a -> b]` on the `[a -> c]` rollout.
                    let (mut lookahead, mut least_2, mut pose_least_2): (
                        Option<ChangeLookahead>,
                        Option<f32>,
                        Option<f32>,
                    ) = if least >= CHANGE_WORTH
                        && (hb_has_edge || boost_has_edge || boost_all_same)
                    {
                        let built = (|| {
                            let c = next_c?;
                            if c - a > LONGEST || !alone(frames, p, b, c, CHANGES) {
                                return None;
                            }
                            tape_bc_buf.clear();
                            for row in b..c {
                                tape_bc_buf.push(car_at(frames, row, p).expect("alone").controls);
                            }
                            let target_c = *car_at(frames, c, p)?;
                            let target_seed = Scratch::prepare_seed(frames, &target, b)?;
                            scratch.roll_tape_seed_into(target_seed, &tape_bc_buf, &mut rolled_buf);
                            let last_c = car_at(frames, c - 1, p)?;
                            if (rolled_buf[c - b - 2].phys.pos - Vec3A::from(last_c.body.position))
                                .length()
                                >= SAME
                            {
                                return None;
                            }
                            let end_bc = &rolled_buf[c - b - 1];
                            let shown_c = &target_c.internals;
                            let flags_c = (
                                car_jumps(&target_c),
                                shown_c.is_on_ground,
                                shown_c.is_jumping,
                            );
                            if ends(end_bc) != flags_c {
                                return None;
                            }
                            let check_boost_c = no_boost_pickup(frames, p, b, c)
                                && (end_bc.boost - target_c.boost).abs() < 3.0;
                            let need_ball_c = min_ball_dist(frames, p, a, c) < BALL_GUARD_DIST;
                            scratch.roll_tape_opt(
                                start_seed,
                                &tape,
                                c - a,
                                need_ball_c,
                                &mut rolled_buf,
                            );
                            scratch.continue_tape(&tape_bc_buf, &mut rolled_buf);
                            let end_c = &rolled_buf[c - a - 1];
                            if ends(end_c) != flags_c {
                                return None;
                            }
                            let ball_limit_c = need_ball_c
                                .then(|| ball_error(&scratch.ball_state(), &frames[c]) + 1.0);
                            let cost_b = change_error(&rolled_buf[len - 1], &target, check_boost);
                            let pose_b = change_error(&rolled_buf[len - 1], &target, false);
                            let cost_c = change_error(end_c, &target_c, check_boost_c);
                            let pose_c = change_error(end_c, &target_c, false);
                            let base_boost_err_c = if check_boost_c {
                                2.6 * (end_c.boost - target_c.boost).abs()
                            } else {
                                0.0
                            };
                            let (cost_2, pose_2) =
                                if ball_limit_c.is_none_or(f32::is_finite) && cost_b.is_finite() {
                                    let c2 = cost_b + 0.5 * cost_c;
                                    let p2 = pose_b + 0.5 * pose_c;
                                    if c2.is_finite() && p2.is_finite() {
                                        (Some(c2), Some(p2))
                                    } else {
                                        (None, None)
                                    }
                                } else {
                                    (None, None)
                                };
                            Some((
                                ChangeLookahead {
                                    c,
                                    target_c,
                                    flags_c,
                                    check_boost_c,
                                    ball_limit_c,
                                    base_boost_err_c,
                                },
                                cost_2,
                                pose_2,
                            ))
                        })();
                        match built {
                            Some((la, l2, p2)) => (Some(la), l2, p2),
                            None => (None, None, None),
                        }
                    } else {
                        (None, None, None)
                    };
                    let eval_lookahead = |scratch: &mut Scratch,
                                          candidate: &[Controls],
                                          la: &ChangeLookahead,
                                          tape_bc: &[Controls],
                                          boost_c_lb: f32,
                                          max_cost: f32,
                                          probe: bool,
                                          out: &mut Vec<CarState>|
                     -> (CachedEval, Option<(f32, f32)>) {
                        if probe {
                            scratch.roll_tape_opt_probe(
                                start_seed,
                                candidate,
                                la.c - a,
                                la.ball_limit_c.is_some(),
                                out,
                            );
                        } else {
                            scratch.roll_tape_opt(
                                start_seed,
                                candidate,
                                la.c - a,
                                la.ball_limit_c.is_some(),
                                out,
                            );
                        }
                        let end_b = &out[len - 1];
                        if !probe && ends(end_b) != flags {
                            return (CachedEval::Invalid, None);
                        }
                        let cost_b = change_error(end_b, &target, check_boost);
                        if !cost_b.is_finite() {
                            return (CachedEval::Invalid, None);
                        }
                        let lb = cost_b + 0.5 * boost_c_lb;
                        if lb > max_cost + 1e-4 {
                            let cached_lb = if probe {
                                (lb - PROBE_GAIN_MARGIN).max(0.0)
                            } else {
                                lb
                            };
                            return (CachedEval::LowerBound(cached_lb), None);
                        }
                        if probe {
                            scratch.continue_tape_probe(tape_bc, out);
                        } else {
                            scratch.continue_tape(tape_bc, out);
                        }
                        let ball_slack = if probe { PROBE_BALL_SLACK } else { 0.0 };
                        if let Some(lim) = la.ball_limit_c
                            && ball_error(&scratch.ball_state(), &frames[la.c]) > lim + ball_slack
                        {
                            return (CachedEval::Invalid, None);
                        }
                        let end_c = &out[la.c - a - 1];
                        if !probe && ends(end_c) != la.flags_c {
                            return (CachedEval::Invalid, None);
                        }
                        let cost =
                            cost_b + 0.5 * change_error(end_c, &la.target_c, la.check_boost_c);
                        if probe {
                            out.truncate(len);
                            return if cost.is_finite() {
                                (CachedEval::Probe(cost), None)
                            } else {
                                (CachedEval::Invalid, None)
                            };
                        }
                        let pose_2 = change_error(&out[len - 1], &target, false)
                            + 0.5 * change_error(end_c, &la.target_c, false);
                        let boost_err_c = if la.check_boost_c {
                            2.6 * (end_c.boost - la.target_c.boost).abs()
                        } else {
                            0.0
                        };
                        out.truncate(len);
                        if cost.is_finite() {
                            (
                                CachedEval::Exact(cost),
                                pose_2.is_finite().then_some((pose_2, boost_err_c)),
                            )
                        } else {
                            (CachedEval::Invalid, None)
                        }
                    };
                    let ensure_probe_prefix =
                        |scratch: &mut Scratch,
                         tape: &[Controls],
                         tried: &[Controls],
                         out: &mut Vec<CarState>| {
                            if first_diff_controls(tape, tried) >= 2
                                && !scratch.has_prefix_probe(&start_seed, tape)
                            {
                                scratch.roll_tape_record_prefix_probe(
                                    start_seed, tape, len, false, out,
                                );
                            }
                        };
                    let refresh_lookahead =
                        |scratch: &mut Scratch,
                         tape: &[Controls],
                         la: &mut ChangeLookahead,
                         tape_bc: &[Controls],
                         rolled_buf: &mut Vec<CarState>| {
                            match eval_lookahead(
                                scratch,
                                tape,
                                la,
                                tape_bc,
                                0.0,
                                f32::INFINITY,
                                false,
                                rolled_buf,
                            ) {
                                (CachedEval::Exact(c), Some((p2, be_c))) => {
                                    la.base_boost_err_c = be_c;
                                    (Some(c), Some(p2))
                                }
                                _ => (None, None),
                            }
                        };
                    seen_tapes.clear();
                    let max_moves = if least >= CHANGE_WORTH {
                        CHANGE_MOVES
                    } else {
                        0
                    };
                    for move_iter in 0..max_moves {
                        let can_non_boost_1 = pose_least > CHANGE_WORTH + 0.02;
                        let can_boost_1 = has_boost && least > CHANGE_WORTH + 0.02;
                        let can_la = lookahead.is_some()
                            && least_2.is_some_and(|l2| {
                                (has_boost && l2 > CHANGE_WORTH + 0.02)
                                    || (has_hb
                                        && pose_least_2.is_some_and(|p2| p2 > CHANGE_WORTH + 0.02))
                            });
                        if !can_non_boost_1 && !can_boost_1 && !can_la {
                            break;
                        }
                        let mut best_gain = CHANGE_WORTH;
                        let mut has_best = false;
                        let cur_hash = pack_driving_tape(&tape, &mut cur_q);
                        {
                            let cur_rolled_ref: &[CarState] = if has_kept { &kept } else { &plain };
                            let la_ref = lookahead.as_ref();
                            let tape_bc_ref = tape_bc_buf.as_slice();
                            let mut try_tape = |ch: Channel, tried: &[Controls], dist: usize| {
                                let dist_pen = 0.02 * dist as f32;
                                let (use_la, base_val, pose_base) = match (
                                    matches!(ch, Channel::Handbrake | Channel::Boost),
                                    la_ref,
                                    least_2,
                                    pose_least_2,
                                ) {
                                    (true, Some(_), Some(l2), Some(p2)) => (true, l2, p2),
                                    _ => (false, least, pose_least),
                                };
                                let max_possible_gain = if ch == Channel::Boost {
                                    base_val - dist_pen
                                } else {
                                    pose_base - dist_pen
                                };
                                if !max_possible_gain.is_finite()
                                    || max_possible_gain + 1e-4 <= best_gain
                                {
                                    return;
                                }
                                let h = pack_driving_tape(tried, &mut try_q);
                                if h == cur_hash && try_q[..len] == cur_q[..len] {
                                    return;
                                }
                                if matches!(ch, Channel::Throttle | Channel::Steer | Channel::Drive)
                                    && crate::traj_refine::probe_has_zero_physics_effect(
                                        &start_seed.car,
                                        cur_rolled_ref,
                                        &tape,
                                        tried,
                                        0,
                                        len,
                                    )
                                {
                                    return;
                                }
                                let max_cost = base_val - best_gain - dist_pen;
                                let min_probe_gain =
                                    (best_gain - PROBE_GAIN_MARGIN).max(PROBE_MIN_GAIN);
                                let slot_idx = seen_tapes.iter().position(|(sh, sla, sq, _)| {
                                    *sh == h && *sla == use_la && sq[..len] == try_q[..len]
                                });
                                let mut skip_probe = false;
                                if let Some(idx) = slot_idx {
                                    match seen_tapes[idx].3 {
                                        CachedEval::Invalid => return,
                                        CachedEval::Exact(c) => {
                                            let gain = base_val - (c + dist_pen);
                                            if !gain.is_finite() || gain <= best_gain {
                                                return;
                                            }
                                            skip_probe = true;
                                        }
                                        CachedEval::Probe(pc) => {
                                            let pg = base_val - (pc + dist_pen);
                                            if !pg.is_finite() || pg <= min_probe_gain {
                                                return;
                                            }
                                            skip_probe = true;
                                        }
                                        CachedEval::LowerBound(lb) => {
                                            if lb > max_cost + 1e-4 {
                                                return;
                                            }
                                        }
                                    }
                                }
                                if !skip_probe {
                                    ensure_probe_prefix(scratch, &tape, tried, &mut rolled_buf);
                                }
                                let record_seen =
                                    |seen_tapes: &mut Vec<(
                                        u64,
                                        bool,
                                        [u32; LONGEST],
                                        CachedEval,
                                    )>,
                                     ev: CachedEval| {
                                        if let Some(idx) = slot_idx {
                                            seen_tapes[idx].3 = ev;
                                        } else {
                                            seen_tapes.push((h, use_la, try_q, ev));
                                        }
                                    };
                                let eval = if use_la && let Some(la) = la_ref {
                                    let boost_c_lb = if ch == Channel::Boost {
                                        0.0
                                    } else {
                                        la.base_boost_err_c
                                    };
                                    if !skip_probe {
                                        let max_cost_probe = base_val - min_probe_gain - dist_pen;
                                        let (probe_eval, _) = eval_lookahead(
                                            scratch,
                                            tried,
                                            la,
                                            tape_bc_ref,
                                            boost_c_lb,
                                            max_cost_probe,
                                            true,
                                            &mut rolled_buf,
                                        );
                                        let competitive = match probe_eval {
                                            CachedEval::Probe(pc) => {
                                                let pg = base_val - (pc + dist_pen);
                                                pg.is_finite() && pg > min_probe_gain
                                            }
                                            CachedEval::Exact(_) => true,
                                            CachedEval::Invalid | CachedEval::LowerBound(_) => {
                                                false
                                            }
                                        };
                                        if !competitive {
                                            record_seen(&mut seen_tapes, probe_eval);
                                            return;
                                        }
                                    }
                                    eval_lookahead(
                                        scratch,
                                        tried,
                                        la,
                                        tape_bc_ref,
                                        boost_c_lb,
                                        max_cost,
                                        false,
                                        &mut rolled_buf,
                                    )
                                    .0
                                } else {
                                    if !skip_probe {
                                        scratch.roll_tape_opt_probe(
                                            start_seed,
                                            tried,
                                            len,
                                            ball_limit.is_some(),
                                            &mut rolled_buf,
                                        );
                                        let probe_eval = if ball_limit.is_some_and(|lim| {
                                            ball_error(&scratch.ball_state(), &frames[b])
                                                > lim + PROBE_BALL_SLACK
                                        }) {
                                            CachedEval::Invalid
                                        } else {
                                            let pc = change_error(
                                                &rolled_buf[len - 1],
                                                &target,
                                                check_boost,
                                            );
                                            if pc.is_finite() {
                                                CachedEval::Probe(pc)
                                            } else {
                                                CachedEval::Invalid
                                            }
                                        };
                                        let competitive = matches!(probe_eval, CachedEval::Probe(pc) if {
                                            let pg = least - (pc + dist_pen);
                                            pg.is_finite() && pg > min_probe_gain
                                        });
                                        if !competitive {
                                            record_seen(&mut seen_tapes, probe_eval);
                                            return;
                                        }
                                    }
                                    scratch.roll_tape_opt(
                                        start_seed,
                                        tried,
                                        len,
                                        ball_limit.is_some(),
                                        &mut rolled_buf,
                                    );
                                    if ball_limit.is_some_and(|lim| {
                                        ball_error(&scratch.ball_state(), &frames[b]) > lim
                                    }) || ends(&rolled_buf[len - 1]) != flags
                                    {
                                        CachedEval::Invalid
                                    } else {
                                        let cost = change_error(
                                            &rolled_buf[len - 1],
                                            &target,
                                            check_boost,
                                        );
                                        if cost.is_finite() {
                                            CachedEval::Exact(cost)
                                        } else {
                                            CachedEval::Invalid
                                        }
                                    }
                                };
                                record_seen(&mut seen_tapes, eval);
                                if let CachedEval::Exact(cost) = eval {
                                    let gain = base_val - (cost + dist_pen);
                                    if gain > best_gain {
                                        best_gain = gain;
                                        has_best = true;
                                        best_tape.clear();
                                        best_tape.extend_from_slice(tried);
                                        best_rolled.clone_from(&rolled_buf);
                                    }
                                }
                            };
                            for &ch in &channels[..n_channels] {
                                let ch_possible =
                                    if matches!(ch, Channel::Handbrake | Channel::Boost)
                                        && la_ref.is_some()
                                        && let (Some(l2), Some(p2)) = (least_2, pose_least_2)
                                    {
                                        if ch == Channel::Boost { l2 } else { p2 }
                                    } else if ch == Channel::Boost {
                                        least
                                    } else {
                                        pose_least
                                    };
                                if ch_possible <= CHANGE_WORTH + 0.02 - 1e-4 {
                                    continue;
                                }
                                let reach = match ch {
                                    Channel::Handbrake => HANDBRAKE_REACH,
                                    Channel::Boost => BOOST_REACH,
                                    _ => CHANGE_REACH,
                                };
                                // Interior transitions.
                                for at in 1..len {
                                    if same_channel(ch, &tape[at], &tape[at - 1]) {
                                        continue;
                                    }
                                    if ch == Channel::Drive
                                        && (same_channel(
                                            Channel::Throttle,
                                            &tape[at],
                                            &tape[at - 1],
                                        ) || same_channel(
                                            Channel::Steer,
                                            &tape[at],
                                            &tape[at - 1],
                                        ))
                                    {
                                        continue;
                                    }
                                    let lo = at.saturating_sub(reach);
                                    let hi = (at + reach).min(len);
                                    for to in lo..=hi {
                                        if to == at {
                                            continue;
                                        }
                                        tried_buf.clear();
                                        tried_buf.extend_from_slice(&tape);
                                        let (rows, src) = if to > at {
                                            (at..to, tape[at - 1])
                                        } else {
                                            (to..at, tape[at])
                                        };
                                        for row in rows {
                                            apply_channel(ch, &mut tried_buf[row], &src);
                                        }
                                        try_tape(ch, &tried_buf, to.abs_diff(at));
                                    }
                                }
                                // Left boundary pull: slide an existing transition at `a` right into 0..to.
                                if let Some(src) = prev_ctrl
                                    && !same_channel(ch, &src, &tape[0])
                                    && (ch != Channel::Drive
                                        || (!same_channel(Channel::Throttle, &src, &tape[0])
                                            && !same_channel(Channel::Steer, &src, &tape[0])))
                                {
                                    let max_to = reach.min(len);
                                    for to in 1..=max_to {
                                        tried_buf.clear();
                                        tried_buf.extend_from_slice(&tape);
                                        for row in 0..to {
                                            apply_channel(ch, &mut tried_buf[row], &src);
                                        }
                                        try_tape(ch, &tried_buf, to);
                                    }
                                }
                                // Right boundary pull: slide an existing transition at `b` left into to..len.
                                if let Some(src) = next_ctrl
                                    && !same_channel(ch, &src, &tape[len - 1])
                                    && (ch != Channel::Drive
                                        || (!same_channel(Channel::Throttle, &src, &tape[len - 1])
                                            && !same_channel(Channel::Steer, &src, &tape[len - 1])))
                                {
                                    let min_to = len.saturating_sub(reach);
                                    for to in min_to..len {
                                        tried_buf.clear();
                                        tried_buf.extend_from_slice(&tape);
                                        for row in to..len {
                                            apply_channel(ch, &mut tried_buf[row], &src);
                                        }
                                        try_tape(ch, &tried_buf, len - to);
                                    }
                                }
                            }
                            // Missing boost feather / brief pause inside an all-off or all-on interval when `target.boost`
                            // directly evidences a boost delta (no pad pickup).
                            if has_boost && check_boost {
                                let cur_b = cur_rolled_ref[len - 1].boost;
                                let diff = cur_b - target.boost;
                                let want_on = diff > 0.25 && tape.iter().all(|c| !c.boost);
                                let want_off = diff < -0.25 && tape.iter().all(|c| c.boost);
                                if want_on || want_off {
                                    let width = ((diff.abs() / BOOST_PER_TICK).round() as usize)
                                        .clamp(1, len.min(6));
                                    let step = if len > 12 { 2 } else { 1 };
                                    let mut pos = 0usize;
                                    while pos + width <= len {
                                        // Without 2-interval lookahead, avoid starting a brand-new min-boost overhang right
                                        // before `b` if boost is off at `b`.
                                        let risky_tail = want_on
                                            && la_ref.is_none()
                                            && !target.controls.boost
                                            && pos + width == len
                                            && width < 12;
                                        if !risky_tail {
                                            tried_buf.clear();
                                            tried_buf.extend_from_slice(&tape);
                                            for slot in &mut tried_buf[pos..pos + width] {
                                                slot.boost = want_on;
                                            }
                                            try_tape(Channel::Boost, &tried_buf, width);
                                        }
                                        pos += step;
                                    }
                                }
                            }
                        }
                        if !has_best {
                            break;
                        }
                        std::mem::swap(&mut tape, &mut best_tape);
                        std::mem::swap(&mut kept, &mut best_rolled);
                        has_kept = true;
                        least = change_error(&kept[len - 1], &target, check_boost);
                        pose_least = change_error(&kept[len - 1], &target, false);
                        if move_iter + 1 < max_moves
                            && (pose_least > CHANGE_WORTH + 0.02
                                || (has_boost && least > CHANGE_WORTH + 0.02)
                                || lookahead.is_some())
                        {
                            scratch.roll_tape_record_prefix(
                                start_seed,
                                &tape,
                                len,
                                false,
                                &mut rolled_buf,
                            );
                        }
                        if let Some(la) = &mut lookahead {
                            (least_2, pose_least_2) = refresh_lookahead(
                                scratch,
                                &tape,
                                la,
                                &tape_bc_buf,
                                &mut rolled_buf,
                            );
                        }
                        done.moved += 1;
                    }
                    if any_ground {
                        if !start.internals.is_on_ground {
                            let cur_rolled = if has_kept { &kept } else { &plain };
                            let air_end =
                                (1 + cur_rolled.iter().take_while(|s| !s.is_on_ground()).count())
                                    .min(len);
                            if refine_air_span_12d(
                                frames,
                                scratch,
                                &mut lm_bufs,
                                a,
                                &start,
                                start_seed,
                                &target,
                                &tape,
                                cur_rolled,
                                flags,
                                check_boost,
                                least,
                                ball_limit,
                                0,
                                air_end,
                                false,
                                6,
                            ) {
                                std::mem::swap(&mut tape, &mut lm_bufs.best_tape);
                                std::mem::swap(&mut kept, &mut lm_bufs.best_rolled);
                                has_kept = true;
                                least = change_error(&kept[len - 1], &target, check_boost);
                                pose_least = change_error(&kept[len - 1], &target, false);
                                done.moved += 1;
                            }
                        }
                        let cur_rolled_slice: &[CarState] = if has_kept { &kept } else { &plain };
                        if refine_ground_analog(
                            frames,
                            scratch,
                            &mut lm_bufs,
                            a,
                            &start,
                            start_seed,
                            &target,
                            &tape,
                            cur_rolled_slice,
                            flags,
                            check_boost,
                            least,
                            ball_limit,
                        ) {
                            std::mem::swap(&mut tape, &mut lm_bufs.best_tape);
                            std::mem::swap(&mut kept, &mut lm_bufs.best_rolled);
                            has_kept = true;
                            least = change_error(&kept[len - 1], &target, check_boost);
                            pose_least = change_error(&kept[len - 1], &target, false);
                            done.moved += 1;
                            // Re-couple handbrake timing once after analog (steer, throttle) changed on powerslides.
                            let hb_edge_now = has_hb
                                && (tape.windows(2).any(|w| w[0].handbrake != w[1].handbrake)
                                    || prev_ctrl.is_some_and(|c| c.handbrake != tape[0].handbrake)
                                    || next_ctrl
                                        .is_some_and(|c| c.handbrake != tape[len - 1].handbrake));
                            if hb_edge_now
                                && (lookahead.is_some() || pose_least > CHANGE_WORTH + 0.02)
                            {
                                scratch.roll_tape_record_prefix(
                                    start_seed,
                                    &tape,
                                    len,
                                    false,
                                    &mut rolled_buf,
                                );
                                if let Some(la) = &mut lookahead {
                                    (least_2, pose_least_2) = refresh_lookahead(
                                        scratch,
                                        &tape,
                                        la,
                                        &tape_bc_buf,
                                        &mut rolled_buf,
                                    );
                                }
                                let can_hb = match (&lookahead, least_2, pose_least_2) {
                                    (Some(_), Some(_), Some(p2)) => p2 > CHANGE_WORTH + 0.02,
                                    _ => pose_least > CHANGE_WORTH + 0.02,
                                };
                                if can_hb {
                                    let mut best_hb_gain = CHANGE_WORTH;
                                    let mut has_best_hb = false;
                                    {
                                        let la_ref = lookahead.as_ref();
                                        let tape_bc_ref = tape_bc_buf.as_slice();
                                        let mut try_hb = |tried: &[Controls], dist: usize| {
                                            let dist_pen = 0.02 * dist as f32;
                                            let min_probe_gain = (best_hb_gain - PROBE_GAIN_MARGIN)
                                                .max(PROBE_MIN_GAIN);
                                            if let (Some(la), Some(base_2), Some(p2)) =
                                                (la_ref, least_2, pose_least_2)
                                            {
                                                if !p2.is_finite()
                                                    || p2 - dist_pen + 1e-4 <= best_hb_gain
                                                {
                                                    return;
                                                }
                                                ensure_probe_prefix(
                                                    scratch,
                                                    &tape,
                                                    tried,
                                                    &mut rolled_buf,
                                                );
                                                let max_cost_probe =
                                                    base_2 - min_probe_gain - dist_pen;
                                                let (probe_ev, _) = eval_lookahead(
                                                    scratch,
                                                    tried,
                                                    la,
                                                    tape_bc_ref,
                                                    la.base_boost_err_c,
                                                    max_cost_probe,
                                                    true,
                                                    &mut rolled_buf,
                                                );
                                                let CachedEval::Probe(pc) = probe_ev else {
                                                    return;
                                                };
                                                let pg = base_2 - (pc + dist_pen);
                                                if !pg.is_finite() || pg <= min_probe_gain {
                                                    return;
                                                }
                                                let max_cost = base_2 - best_hb_gain - dist_pen;
                                                if let (CachedEval::Exact(cost_2), _) =
                                                    eval_lookahead(
                                                        scratch,
                                                        tried,
                                                        la,
                                                        tape_bc_ref,
                                                        la.base_boost_err_c,
                                                        max_cost,
                                                        false,
                                                        &mut rolled_buf,
                                                    )
                                                {
                                                    let gain = base_2 - (cost_2 + dist_pen);
                                                    if gain > best_hb_gain {
                                                        best_hb_gain = gain;
                                                        has_best_hb = true;
                                                        best_tape.clear();
                                                        best_tape.extend_from_slice(tried);
                                                        best_rolled.clone_from(&rolled_buf);
                                                    }
                                                }
                                            } else {
                                                if !pose_least.is_finite()
                                                    || pose_least - dist_pen + 1e-4 <= best_hb_gain
                                                {
                                                    return;
                                                }
                                                ensure_probe_prefix(
                                                    scratch,
                                                    &tape,
                                                    tried,
                                                    &mut rolled_buf,
                                                );
                                                scratch.roll_tape_opt_probe(
                                                    start_seed,
                                                    tried,
                                                    len,
                                                    ball_limit.is_some(),
                                                    &mut rolled_buf,
                                                );
                                                if ball_limit.is_some_and(|lim| {
                                                    ball_error(&scratch.ball_state(), &frames[b])
                                                        > lim + PROBE_BALL_SLACK
                                                }) {
                                                    return;
                                                }
                                                let pc = change_error(
                                                    &rolled_buf[len - 1],
                                                    &target,
                                                    check_boost,
                                                );
                                                let pg = least - (pc + dist_pen);
                                                if !pc.is_finite()
                                                    || !pg.is_finite()
                                                    || pg <= min_probe_gain
                                                {
                                                    return;
                                                }
                                                scratch.roll_tape_opt(
                                                    start_seed,
                                                    tried,
                                                    len,
                                                    ball_limit.is_some(),
                                                    &mut rolled_buf,
                                                );
                                                if ball_limit.is_none_or(|lim| {
                                                    ball_error(&scratch.ball_state(), &frames[b])
                                                        <= lim
                                                }) && ends(&rolled_buf[len - 1]) == flags
                                                    && flip_dir_ok(&rolled_buf[len - 1], &target)
                                                {
                                                    let cost = change_error(
                                                        &rolled_buf[len - 1],
                                                        &target,
                                                        check_boost,
                                                    );
                                                    let gain = least - (cost + dist_pen);
                                                    if cost.is_finite() && gain > best_hb_gain {
                                                        best_hb_gain = gain;
                                                        has_best_hb = true;
                                                        best_tape.clear();
                                                        best_tape.extend_from_slice(tried);
                                                        best_rolled.clone_from(&rolled_buf);
                                                    }
                                                }
                                            }
                                        };
                                        for at in 1..len {
                                            if tape[at].handbrake == tape[at - 1].handbrake {
                                                continue;
                                            }
                                            for to in at.saturating_sub(HANDBRAKE_REACH)
                                                ..=(at + HANDBRAKE_REACH).min(len)
                                            {
                                                if to == at {
                                                    continue;
                                                }
                                                tried_buf.clear();
                                                tried_buf.extend_from_slice(&tape);
                                                let (rows, val) = if to > at {
                                                    (at..to, tape[at - 1].handbrake)
                                                } else {
                                                    (to..at, tape[at].handbrake)
                                                };
                                                for row in rows {
                                                    tried_buf[row].handbrake = val;
                                                }
                                                try_hb(&tried_buf, to.abs_diff(at));
                                            }
                                        }
                                        if let Some(src) = prev_ctrl.map(|c| c.handbrake)
                                            && src != tape[0].handbrake
                                        {
                                            for to in 1..=HANDBRAKE_REACH.min(len) {
                                                tried_buf.clear();
                                                tried_buf.extend_from_slice(&tape);
                                                for row in 0..to {
                                                    tried_buf[row].handbrake = src;
                                                }
                                                try_hb(&tried_buf, to);
                                            }
                                        }
                                        if let Some(src) = next_ctrl.map(|c| c.handbrake)
                                            && src != tape[len - 1].handbrake
                                        {
                                            for to in len.saturating_sub(HANDBRAKE_REACH)..len {
                                                tried_buf.clear();
                                                tried_buf.extend_from_slice(&tape);
                                                for row in to..len {
                                                    tried_buf[row].handbrake = src;
                                                }
                                                try_hb(&tried_buf, len - to);
                                            }
                                        }
                                    }
                                    if has_best_hb {
                                        std::mem::swap(&mut tape, &mut best_tape);
                                        std::mem::swap(&mut kept, &mut best_rolled);
                                        has_kept = true;
                                        least = change_error(&kept[len - 1], &target, check_boost);
                                        done.moved += 1;
                                    }
                                }
                            }
                        }
                        // Post-takeoff airborne ticks after leaving the ground (or after a ground-to-flip dodge) inside `[a, b)`.
                        if start.internals.is_on_ground && !target.internals.is_on_ground {
                            let cur_rolled = if has_kept { &kept } else { &plain };
                            let span_lo = if target.internals.is_flipping {
                                cur_rolled.iter().position(|s| s.has_flipped).map(|k| k + 1)
                            } else {
                                cur_rolled
                                    .iter()
                                    .position(|s| !s.is_on_ground())
                                    .map(|k| k + 1)
                            };
                            if let Some(span_lo) = span_lo
                                && refine_air_span_12d(
                                    frames,
                                    scratch,
                                    &mut lm_bufs,
                                    a,
                                    &start,
                                    start_seed,
                                    &target,
                                    &tape,
                                    cur_rolled,
                                    flags,
                                    check_boost,
                                    least,
                                    ball_limit,
                                    span_lo,
                                    len,
                                    false,
                                    6,
                                )
                            {
                                std::mem::swap(&mut tape, &mut lm_bufs.best_tape);
                                std::mem::swap(&mut kept, &mut lm_bufs.best_rolled);
                                has_kept = true;
                                done.moved += 1;
                            }
                        }
                    } else if tape.iter().any(|c| c.boost)
                        && !start.internals.is_flipping
                        && !target.internals.is_flipping
                        && len >= 4
                    {
                        let same_jumps = car_jumps(&start) == car_jumps(&target);
                        let is_air_djump = start.internals.has_jumped
                            && target.internals.has_jumped
                            && !start.internals.has_double_jumped
                            && target.internals.has_double_jumped
                            && !start.internals.has_flipped
                            && !target.internals.has_flipped;
                        let cur_rolled = if has_kept { &kept } else { &plain };
                        let span_lo = if same_jumps {
                            Some(0)
                        } else if is_air_djump {
                            cur_rolled
                                .iter()
                                .position(|s| s.has_double_jumped)
                                .map(|k| k + 1)
                        } else {
                            None
                        };
                        // Airborne boosting orientation-path refinement: 2-segment `(pitch, yaw, roll)` steers
                        // mid-interval boost thrust directly onto `(pos_b, vel_b)` while preserving `(rot_b, omega_b)`.
                        if let Some(span_lo) = span_lo
                            && refine_air_span_12d(
                                frames,
                                scratch,
                                &mut lm_bufs,
                                a,
                                &start,
                                start_seed,
                                &target,
                                &tape,
                                cur_rolled,
                                flags,
                                check_boost,
                                least,
                                ball_limit,
                                span_lo,
                                len,
                                true,
                                4,
                            )
                        {
                            std::mem::swap(&mut tape, &mut lm_bufs.best_tape);
                            std::mem::swap(&mut kept, &mut lm_bufs.best_rolled);
                            has_kept = true;
                            done.moved += 1;
                        }
                    }
                }
            }
            let edited = has_kept;
            let rolled: &[CarState] = if has_kept {
                write_controls(frames, p, a, &tape);
                &kept
            } else if propagated.is_some() && ball_limit.is_none() {
                &plain
            } else {
                if let Some(v) = changes_ver {
                    ws.changes_tried[p].insert((a, b), v);
                }
                continue;
            };
            let end_b = &rolled[len - 1];
            let ok_at_b = flip_dir_ok(end_b, &target);
            let internals_shifted = ok_at_b
                && (edited
                    || (end_b.handbrake_val - target.internals.handbrake_value).abs() > 1e-3
                    || (end_b.boosting_time - target.internals.boosting_time).abs() > 1e-3
                    || end_b.is_supersonic != target.internals.is_supersonic
                    || end_b.is_boosting != target.internals.is_boosting);
            if internals_shifted {
                prev_orig = Some((b, target));
            }
            write_rows(frames, p, a, b, rolled, &target, ok_at_b);
            ws.touch(p, a, b);
        }
        refresh_marks_from_ver(frames, p, ws, p_gen, &mut now);
        if seen.len() <= p {
            seen.resize(p + 1, Vec::new());
        }
        seen[p].clone_from(&now);
    }
    ws.rolled_buf = rolled_buf;
    ws.tried_buf = tried_buf;
    ws.updates_buf = updates;
    ws.marks_buf = now;
    ws.tape_buf = tape;
    ws.plain_buf = plain;
    ws.kept_buf = kept;
    ws.lm_bufs = lm_bufs;
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_soccar_meshes(label: &str) -> bool {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping {label}: local collision_meshes/soccar missing");
            return false;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        true
    }

    fn basis_from_up_and_fwd(up: Vec3A, fwd_hint: Vec3A) -> Mat3A {
        let up = up.normalize();
        let fwd = (fwd_hint - up * fwd_hint.dot(up)).normalize();
        let right = up.cross(fwd).normalize();
        let fwd = right.cross(up).normalize();
        Mat3A::from_cols(fwd, right, up)
    }

    fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
            "{label}: got={a:?} vs ref={b:?}"
        );
    }

    fn assert_car_bits_core(a: &CarState, b: &CarState, tag: &str) {
        assert_vec_bits(a.phys.pos, b.phys.pos, &format!("{tag} pos"));
        assert_vec_bits(a.phys.vel, b.phys.vel, &format!("{tag} vel"));
        assert_vec_bits(a.phys.ang_vel, b.phys.ang_vel, &format!("{tag} ang_vel"));
        assert_vec_bits(
            a.phys.rot_mat.x_axis,
            b.phys.rot_mat.x_axis,
            &format!("{tag} rot.x"),
        );
        assert_vec_bits(
            a.phys.rot_mat.y_axis,
            b.phys.rot_mat.y_axis,
            &format!("{tag} rot.y"),
        );
        assert_vec_bits(
            a.phys.rot_mat.z_axis,
            b.phys.rot_mat.z_axis,
            &format!("{tag} rot.z"),
        );
        assert_eq!(a.is_on_ground(), b.is_on_ground(), "{tag} on_ground");
        assert_eq!(a.has_jumped, b.has_jumped, "{tag} has_jumped");
        assert_eq!(
            a.has_double_jumped, b.has_double_jumped,
            "{tag} has_double_jumped"
        );
        assert_eq!(a.has_flipped, b.has_flipped, "{tag} has_flipped");
        assert_eq!(a.is_flipping, b.is_flipping, "{tag} is_flipping");
        assert_eq!(a.is_jumping, b.is_jumping, "{tag} is_jumping");
        assert_eq!(a.jump_ticks, b.jump_ticks, "{tag} jump_ticks");
        assert_eq!(
            a.jump_hold_broken, b.jump_hold_broken,
            "{tag} jump_hold_broken"
        );
        assert_vec_bits(
            a.flip_rel_torque,
            b.flip_rel_torque,
            &format!("{tag} flip_rel_torque"),
        );
        assert_eq!(
            a.flip_time.to_bits(),
            b.flip_time.to_bits(),
            "{tag} flip_time"
        );
        assert_eq!(a.air_time.to_bits(), b.air_time.to_bits(), "{tag} air_time");
        assert_eq!(
            a.air_time_since_jump.to_bits(),
            b.air_time_since_jump.to_bits(),
            "{tag} air_time_since_jump"
        );
        assert_eq!(a.boost.to_bits(), b.boost.to_bits(), "{tag} boost");
        assert_eq!(
            a.handbrake_val.to_bits(),
            b.handbrake_val.to_bits(),
            "{tag} handbrake_val"
        );
        assert_eq!(a.is_supersonic, b.is_supersonic, "{tag} is_supersonic");
        assert_eq!(
            a.supersonic_grace_timer.to_bits(),
            b.supersonic_grace_timer.to_bits(),
            "{tag} supersonic_grace_timer"
        );
        assert_eq!(
            a.time_since_boosted.to_bits(),
            b.time_since_boosted.to_bits(),
            "{tag} time_since_boosted"
        );
        assert_eq!(
            a.boosting_time.to_bits(),
            b.boosting_time.to_bits(),
            "{tag} boosting_time"
        );
        assert_eq!(a.is_boosting, b.is_boosting, "{tag} is_boosting");
    }

    fn assert_ball_bits(a: &BallState, b: &BallState, tag: &str) {
        assert_vec_bits(a.phys.pos, b.phys.pos, &format!("{tag} ball.pos"));
        assert_vec_bits(a.phys.vel, b.phys.vel, &format!("{tag} ball.vel"));
        assert_vec_bits(
            a.phys.ang_vel,
            b.phys.ang_vel,
            &format!("{tag} ball.ang_vel"),
        );
        assert_vec_bits(
            a.phys.rot_mat.x_axis,
            b.phys.rot_mat.x_axis,
            &format!("{tag} ball.rot.x"),
        );
        assert_vec_bits(
            a.phys.rot_mat.y_axis,
            b.phys.rot_mat.y_axis,
            &format!("{tag} ball.rot.y"),
        );
        assert_vec_bits(
            a.phys.rot_mat.z_axis,
            b.phys.rot_mat.z_axis,
            &format!("{tag} ball.rot.z"),
        );
        assert_eq!(
            a.tick_count_since_kickoff, b.tick_count_since_kickoff,
            "{tag} ball.tick_count_since_kickoff"
        );
        assert_eq!(
            a.activation_state, b.activation_state,
            "{tag} ball.activation_state"
        );
        assert_eq!(
            a.deactivation_time.to_bits(),
            b.deactivation_time.to_bits(),
            "{tag} ball.deactivation_time"
        );
    }

    fn roll_ref_octane(seed: SeedState, tape: &[Controls]) -> (Vec<CarState>, Vec<BallState>) {
        let mut arena = Arena::new_with_config(make_scratch_arena_config());
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        arena.add_car(Team::Blue, Hitbox::Octane.config());
        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        arena.set_ball_state(seed.ball);
        arena.seed_car_state(0, seed.car);
        arena.refresh_car_sticky_gate(0);
        let mut cars = Vec::with_capacity(tape.len());
        let mut balls = Vec::with_capacity(tape.len());
        for c in tape {
            arena.set_car_controls(0, restore::controls(c));
            arena.step_tick();
            cars.push(*arena.get_car_state(0));
            balls.push(*arena.get_ball_state());
        }
        (cars, balls)
    }

    #[test]
    fn robust_cost_is_linear_below_knee_concave_above_and_rejects_non_finite() {
        let k = ROBUST_KNEE;
        assert_eq!(robust_cost(0.0, k), 0.0);
        assert_eq!(robust_cost(-1.0, k), 0.0);
        assert_eq!(robust_cost(0.75, k), 0.75);
        assert_eq!(robust_cost(k, k), k);
        assert!(robust_cost(f32::NAN, k).is_infinite());
        assert!(robust_cost(f32::INFINITY, k).is_infinite());
        // C1 continuity at the knee: right-hand slope matches 1.0.
        let eps = 1e-3;
        let slope = (robust_cost(k + eps, k) - robust_cost(k, k)) / eps;
        assert!((slope - 1.0).abs() < 1e-3, "slope at knee = {slope}");
        // Saving 12 UU on a 90 UU outlier must never outweigh breaking a 0.05 UU interval to 12 UU.
        let outlier_gain = robust_cost(90.0, k) - robust_cost(78.0, k);
        let clean_break = robust_cost(12.0, k) - robust_cost(0.05, k);
        assert!(clean_break > 5.0 * outlier_gain);
    }

    #[test]
    fn controls_differ_quantized_tracks_axis_quantization_bounds_and_buttons() {
        let base = Controls {
            throttle: 0.0,
            steer: -0.5,
            pitch: 1.0,
            yaw: 0.0,
            roll: -0.5,
            jump: false,
            boost: false,
            handbrake: false,
        };
        let a = [base; 4];

        // Identical floats and empty/inverted spans -> false.
        assert!(!controls_differ_quantized(&a, &a, 0, a.len()));
        assert!(!controls_differ_quantized(&a, &a, 2, 2));
        assert!(!controls_differ_quantized(&a, &a, 3, 1));

        // Sub-quantization float tweaks on every analog axis that map to the same byte -> false.
        assert_eq!(quantize_axis_byte(0.0), quantize_axis_byte(0.001));
        assert_eq!(quantize_axis_byte(-0.5), quantize_axis_byte(-0.501));
        assert_eq!(quantize_axis_byte(1.0), quantize_axis_byte(0.999));
        assert_eq!(quantize_axis_byte(-1.0), quantize_axis_byte(-0.999));
        let mut sub_q = a;
        sub_q[1].throttle = 0.001;
        sub_q[1].steer = -0.501;
        sub_q[1].pitch = 0.999;
        sub_q[2].yaw = 0.001;
        sub_q[2].roll = -0.501;
        assert_ne!(a, sub_q);
        assert!(!controls_differ_quantized(&a, &sub_q, 0, a.len()));

        // Asymmetric negated-pitch quantization (RocketSim quantizes `-pitch` for flip cancel/dodge).
        for (p1, p2) in [
            (0.5_f32, 0.505_f32),
            (-0.75_f32, -0.753_f32),
            (0.0_f32, 0.00392_f32),
        ] {
            assert_eq!(quantize_axis_byte(p1), quantize_axis_byte(p2));
            assert_ne!(quantize_axis_byte(-p1), quantize_axis_byte(-p2));
            let mut pa = a;
            let mut pb = a;
            pa[1].pitch = p1;
            pb[1].pitch = p2;
            assert!(controls_differ_quantized(&pa, &pb, 1, 2));
            assert!(!controls_differ_quantized(&pa, &pb, 2, 4));
        }

        // Crossing a quantization boundary on each analog axis inside [lo, hi) -> true.
        assert_ne!(quantize_axis_byte(0.0), quantize_axis_byte(0.01));
        assert_ne!(quantize_axis_byte(-0.5), quantize_axis_byte(-0.51));
        assert_ne!(quantize_axis_byte(1.0), quantize_axis_byte(0.99));
        for axis in 0..5 {
            let mut b = a;
            match axis {
                0 => b[1].throttle = 0.01,
                1 => b[1].steer = -0.51,
                2 => b[1].pitch = 0.99,
                3 => b[1].yaw = 0.01,
                _ => b[1].roll = -0.51,
            }
            assert!(controls_differ_quantized(&a, &b, 1, 3));
            // Change outside [lo, hi) -> false.
            assert!(!controls_differ_quantized(&a, &b, 2, 4));
            assert!(!controls_differ_quantized(&a, &b, 0, 1));
        }

        // Changes strictly outside [lo, hi) (before `lo` and at/after `hi`) -> false.
        let mut outside = a;
        outside[0].pitch = -1.0;
        outside[3].throttle = 1.0;
        outside[0].jump = true;
        outside[3].boost = true;
        assert!(!controls_differ_quantized(&a, &outside, 1, 3));
        assert!(controls_differ_quantized(&a, &outside, 0, 4));

        // Discrete bool changes inside [lo, hi) -> true, outside -> false.
        for btn in 0..3 {
            let mut b = a;
            match btn {
                0 => b[2].jump = true,
                1 => b[2].boost = true,
                _ => b[2].handbrake = true,
            }
            assert!(controls_differ_quantized(&a, &b, 1, 3));
            assert!(!controls_differ_quantized(&a, &b, 0, 2));
            assert!(!controls_differ_quantized(&a, &b, 3, 4));
        }

        // NaN on any analog axis must never be treated as equal to `1.0` (where
        // `quantize_axis_byte(NAN) == 255 == quantize_axis_byte(1.0)`), any other value, or NaN.
        for ref_val in [1.0_f32, 0.0_f32, -1.0_f32] {
            let ref_ctrl = Controls {
                throttle: ref_val,
                steer: ref_val,
                pitch: ref_val,
                yaw: ref_val,
                roll: ref_val,
                ..base
            };
            let ra = [ref_ctrl; 4];
            for axis in 0..5 {
                let mut nb = ra;
                match axis {
                    0 => nb[1].throttle = f32::NAN,
                    1 => nb[1].steer = f32::NAN,
                    2 => nb[1].pitch = f32::NAN,
                    3 => nb[1].yaw = f32::NAN,
                    _ => nb[1].roll = f32::NAN,
                }
                assert!(controls_differ_quantized(&ra, &nb, 1, 3));
                assert!(controls_differ_quantized(&nb, &ra, 1, 3));
                assert!(controls_differ_quantized(&nb, &nb, 1, 3));
                assert!(!controls_differ_quantized(&ra, &nb, 2, 4));
                assert!(!controls_differ_quantized(&ra, &nb, 0, 1));
            }
        }
    }

    #[test]
    fn broyden_rank1_update_satisfies_secant_equation_and_guards_nonfinite() {
        fn assert_jac_bits<const M: usize, const N: usize>(
            a: &[[f32; M]; N],
            b: &[[f32; M]; N],
            label: &str,
        ) {
            for j in 0..N {
                for i in 0..M {
                    assert_eq!(
                        a[j][i].to_bits(),
                        b[j][i].to_bits(),
                        "{label}: mismatch at [{j}][{i}]: {} vs {}",
                        a[j][i],
                        b[j][i]
                    );
                }
            }
        }

        let mut jac: [[f32; 6]; 4] = [
            [1.5, -0.5, 2.0, 0.25, -1.25, 0.75],
            [3.2, -1.7, 0.4, 2.1, -0.9, 1.3],
            [-0.8, 1.4, -0.3, 1.9, 0.6, -2.2],
            [7.0, -8.0, 9.0, -10.0, 11.0, -12.0],
        ];
        let orig = jac;
        let dim = 3;
        let s = [0.25, 0.0, -0.5, 99.0];
        let no_mask = [false; 4];
        let r_old = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25];
        let r_new = [0.4, -0.8, 1.2, 1.1, -0.3, -0.75];

        // Predicted reduction matches explicit `m(u_old) - m(u_new)` (including non-uniform prior).
        let u_old = [0.4, -0.2, 0.6, 5.0];
        let u_new = [u_old[0] + s[0], u_old[1] + s[1], u_old[2] + s[2], 104.0];
        let prior_w = [0.40, 0.45, 0.65, 9.0];
        let pred = lm_predicted_reduction(&jac, 4, dim, &u_old, &u_new, &r_old, &prior_w);
        let mut m_old = 0.0f32;
        let mut m_new = 0.0f32;
        for i in 0..4 {
            m_old += r_old[i] * r_old[i];
            let rp = r_old[i] + jac[0][i] * s[0] + jac[1][i] * s[1] + jac[2][i] * s[2];
            m_new += rp * rp;
        }
        for j in 0..dim {
            let pw2 = prior_w[j] * prior_w[j];
            m_old += pw2 * u_old[j] * u_old[j];
            m_new += pw2 * u_new[j] * u_new[j];
        }
        assert!(
            (pred - (m_old - m_new)).abs() < 1e-5,
            "pred={pred} vs direct={}",
            m_old - m_new
        );

        assert!(broyden_rank1_update(
            &mut jac, dim, &s, &r_old, &r_new, &no_mask
        ));

        // Secant equation: J_new * s == r_new - r_old.
        for i in 0..6 {
            let js: f32 = (0..dim).map(|j| jac[j][i] * s[j]).sum();
            let y = r_new[i] - r_old[i];
            assert!((js - y).abs() < 1e-5, "row {i}: J_new*s={js} vs y={y}");
        }
        // Zero component of `s` (col 1) and inactive column (col 3 >= dim) stay bit-identical.
        assert_eq!(
            jac[1].map(f32::to_bits),
            orig[1].map(f32::to_bits),
            "zero-step column modified"
        );
        assert_eq!(
            jac[3].map(f32::to_bits),
            orig[3].map(f32::to_bits),
            "inactive column modified"
        );

        let snap = jac;
        // Zero step and sub-threshold step return false without mutating `jac`.
        assert!(!broyden_rank1_update(
            &mut jac, dim, &[0.0; 4], &r_old, &r_new, &no_mask
        ));
        assert_jac_bits(&jac, &snap, "zero step");
        assert!(!broyden_rank1_update(
            &mut jac,
            dim,
            &[1e-6, 0.0, 0.0, 0.0],
            &r_old,
            &r_new,
            &no_mask
        ));
        assert_jac_bits(&jac, &snap, "tiny step");
        assert!(!broyden_rank1_update(
            &mut jac, 5, &s, &r_old, &r_new, &no_mask
        ));
        assert_jac_bits(&jac, &snap, "out-of-range dim");

        // Non-finite `r_new` and `s` return false without mutating `jac`.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_r = r_new;
            bad_r[2] = bad;
            assert!(!broyden_rank1_update(
                &mut jac, dim, &s, &r_old, &bad_r, &no_mask
            ));
            assert_jac_bits(&jac, &snap, "non-finite r_new");

            let mut bad_s = s;
            bad_s[0] = bad;
            assert!(!broyden_rank1_update(
                &mut jac, dim, &bad_s, &r_old, &r_new, &no_mask
            ));
            assert_jac_bits(&jac, &snap, "non-finite s");
        }

        // Mid-update overflow rolls back cleanly without partially mutating earlier columns.
        let mut big = [[0.0f32; 6]; 4];
        big[0][0] = 1.0;
        big[1][0] = f32::MAX;
        let big_orig = big;
        let big_r_new = [f32::MAX, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(!broyden_rank1_update(
            &mut big,
            2,
            &[0.5, 0.5, 0.0, 0.0],
            &[0.0; 6],
            &big_r_new,
            &no_mask
        ));
        assert_jac_bits(&big, &big_orig, "overflow rollback");
    }

    #[test]
    fn broyden_rank1_update_masks_zero_phys_columns_and_concentrates_secant_update() {
        let mut jac_masked: [[f32; 6]; 4] = [
            [1.5, -0.5, 2.0, 0.25, -1.25, 0.75],
            [0.0; 6],
            [-0.8, 1.4, -0.3, 1.9, 0.6, -2.2],
            [7.0, -8.0, 9.0, -10.0, 11.0, -12.0],
        ];
        let mut jac_ref = jac_masked;
        let dim = 3;
        let s_with_dead_pull = [0.25, -0.6, -0.5, 99.0];
        let s_active_only = [0.25, 0.0, -0.5, 99.0];
        let mask = [false, true, false, false];
        let no_mask = [false; 4];
        let r_old = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25];
        let r_new = [0.4, -0.8, 1.2, 1.1, -0.3, -0.75];

        assert!(broyden_rank1_update(
            &mut jac_masked,
            dim,
            &s_with_dead_pull,
            &r_old,
            &r_new,
            &mask,
        ));
        assert!(broyden_rank1_update(
            &mut jac_ref,
            dim,
            &s_active_only,
            &r_old,
            &r_new,
            &no_mask,
        ));

        // Masked zero-effect column remains strictly zero even though `s[1] != 0`.
        assert_eq!(
            jac_masked[1].map(f32::to_bits),
            [0.0f32.to_bits(); 6],
            "masked zero-effect column was smeared"
        );
        // Active columns (and inactive col 3) match bit-for-bit an update with `s[1] == 0`,
        // proving `s[1]` neither receives residual nor inflates `||s||^2`.
        for j in 0..4 {
            assert_eq!(
                jac_masked[j].map(f32::to_bits),
                jac_ref[j].map(f32::to_bits),
                "column {j} diverged from active-only secant update"
            );
        }
        // Exact secant equation holds over active columns alone.
        for i in 0..6 {
            let js =
                jac_masked[0][i] * s_with_dead_pull[0] + jac_masked[2][i] * s_with_dead_pull[2];
            let y = r_new[i] - r_old[i];
            assert!((js - y).abs() < 1e-5, "row {i}: active J*s={js} vs y={y}");
        }

        // Masking a nonzero column (e.g. unchanged quantized axis) leaves it untouched and
        // excludes it from both `J * s_eff` and `||s_eff||^2`.
        let nonzero_col = [3.2, -1.7, 0.4, 2.1, -0.9, 1.3];
        let mut jac_nz: [[f32; 6]; 4] = [
            [1.5, -0.5, 2.0, 0.25, -1.25, 0.75],
            nonzero_col,
            [-0.8, 1.4, -0.3, 1.9, 0.6, -2.2],
            [7.0, -8.0, 9.0, -10.0, 11.0, -12.0],
        ];
        assert!(broyden_rank1_update(
            &mut jac_nz,
            dim,
            &s_with_dead_pull,
            &r_old,
            &r_new,
            &mask,
        ));
        assert_eq!(
            jac_nz[1].map(f32::to_bits),
            nonzero_col.map(f32::to_bits),
            "masked nonzero column modified"
        );
        assert_eq!(jac_nz[0].map(f32::to_bits), jac_ref[0].map(f32::to_bits));
        assert_eq!(jac_nz[2].map(f32::to_bits), jac_ref[2].map(f32::to_bits));

        // If every moving column in `0..dim` is masked, or a masked step is non-finite, return
        // `false` without modifying `jac`.
        let snap = jac_masked;
        assert!(!broyden_rank1_update(
            &mut jac_masked,
            dim,
            &[0.0, -0.6, 0.0, 0.0],
            &r_old,
            &r_new,
            &mask,
        ));
        assert!(!broyden_rank1_update(
            &mut jac_masked,
            dim,
            &[0.25, f32::NAN, -0.5, 0.0],
            &r_old,
            &r_new,
            &mask,
        ));
        for j in 0..4 {
            assert_eq!(jac_masked[j].map(f32::to_bits), snap[j].map(f32::to_bits));
        }

        // Step-mask clamping/quantization classification for air and ground LM loops.
        let zero = Controls::default();
        // Sub-LSB prior pullback on a `zero_phys_mask` column (and sub-LSB active roll) stays
        // masked without invalidating `jac`.
        let seed_air = [zero; 4];
        let mut old_air = seed_air;
        let mut new_air_sub = seed_air;
        for k in 0..4 {
            old_air[k].pitch = -0.3;
            new_air_sub[k].pitch = -0.299;
            new_air_sub[k].yaw = 0.2;
            new_air_sub[k].roll = 0.001;
        }
        assert!(!pitch_differs_quantized(-0.3, -0.299));
        assert_eq!(
            air_broyden_step_mask(
                &seed_air,
                &old_air,
                &new_air_sub,
                &[-0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[-0.299, 0.2, 0.001, 0.0, 0.0, 0.0],
                &[true, false, false, false, false, false],
                3,
                0,
                2,
                4,
                false,
            ),
            Some([true, false, true, false, false, false])
        );
        // Unsaturated `zero_phys_mask` pitch moving across a quantization boundary under prior
        // pullback invalidates `jac` for an exact FD refresh instead of staying silently masked.
        let mut new_air_moved = new_air_sub;
        for k in 0..4 {
            new_air_moved[k].pitch = -0.2;
        }
        assert!(pitch_differs_quantized(-0.3, -0.2));
        assert_eq!(
            air_broyden_step_mask(
                &seed_air,
                &old_air,
                &new_air_moved,
                &[-0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[-0.2, 0.2, 0.001, 0.0, 0.0, 0.0],
                &[true, false, false, false, false, false],
                3,
                0,
                2,
                4,
                false,
            ),
            None
        );
        // Active yaw saturating into `+1.0` invalidates the Jacobian.
        let mut sat_seed = seed_air;
        let mut sat_new = seed_air;
        for k in 0..4 {
            sat_seed[k].yaw = 0.9;
            sat_new[k].yaw = 1.0;
        }
        assert_eq!(
            air_broyden_step_mask(
                &sat_seed,
                &sat_seed,
                &sat_new,
                &[0.0; 6],
                &[0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
                &[false; 6],
                3,
                0,
                2,
                4,
                false,
            ),
            None
        );
        // Already-dead yaw staying clamped at `+1.0` stays masked without invalidating.
        assert_eq!(
            air_broyden_step_mask(
                &sat_new,
                &sat_new,
                &sat_new,
                &[0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
                &[0.0, 0.15, 0.0, 0.0, 0.0, 0.0],
                &[false, true, false, false, false, false],
                3,
                0,
                2,
                4,
                false,
            ),
            Some([false, true, false, false, false, false])
        );
        // Ground Legendre: sub-LSB dead throttle pullback stays masked; quantized dead throttle
        // pullback, shared-channel masked movement, and active clamp all invalidate `jac`.
        let mut g_old = [zero; 4];
        let mut g_new_sub = [zero; 4];
        for k in 0..4 {
            g_old[k].throttle = 0.3;
            g_new_sub[k].steer = 0.2;
            g_new_sub[k].throttle = 0.299;
        }
        assert!(!axis_differs_quantized(0.3, 0.299));
        assert_eq!(
            ground_broyden_step_mask(
                &[zero; 4],
                &g_old,
                &g_new_sub,
                &[0.0, 0.3, 0.0, 0.0, 0.0],
                &[0.2, 0.299, 0.0, 0.0, 0.0],
                &[false, true, false, true, false],
                4,
            ),
            Some([false, true, false, true, false])
        );
        let mut g_new_moved = g_new_sub;
        for k in 0..4 {
            g_new_moved[k].throttle = 0.2;
        }
        assert!(axis_differs_quantized(0.3, 0.2));
        assert_eq!(
            ground_broyden_step_mask(
                &[zero; 4],
                &g_old,
                &g_new_moved,
                &[0.0, 0.3, 0.0, 0.0, 0.0],
                &[0.2, 0.2, 0.0, 0.0, 0.0],
                &[false, true, false, true, false],
                4,
            ),
            None
        );
        let mut g_mix_old = [zero; 4];
        let mut g_mix_new = [zero; 4];
        for k in 0..4 {
            let t = 2.0 * (k as f32 + 0.5) / 4.0 - 1.0;
            g_mix_old[k].steer = 0.3 * t;
            g_mix_new[k].steer = 0.2 + 0.2 * t;
        }
        assert_eq!(
            ground_broyden_step_mask(
                &[zero; 4],
                &g_mix_old,
                &g_mix_new,
                &[0.0, 0.0, 0.3, 0.0, 0.0],
                &[0.2, 0.0, 0.2, 0.0, 0.0],
                &[false, false, true, false, false],
                4,
            ),
            None
        );
        let mut g_sat_seed = [zero; 4];
        let mut g_sat_new = [zero; 4];
        for k in 0..4 {
            g_sat_seed[k].throttle = 0.95;
            g_sat_new[k].steer = 0.1;
            g_sat_new[k].throttle = 1.0;
        }
        assert_eq!(
            ground_broyden_step_mask(
                &g_sat_seed,
                &g_sat_seed,
                &g_sat_new,
                &[0.0; 5],
                &[0.1, 0.15, 0.0, 0.0, 0.0],
                &[false; 5],
                4,
            ),
            None
        );
        // Already-dead throttle staying clamped at `+1.0` stays masked without invalidating.
        assert_eq!(
            ground_broyden_step_mask(
                &g_sat_new,
                &g_sat_new,
                &g_sat_new,
                &[0.0, 0.2, 0.0, 0.0, 0.0],
                &[0.0, 0.15, 0.0, 0.0, 0.0],
                &[false, true, false, true, false],
                4,
            ),
            Some([false, true, false, true, false])
        );
    }

    #[test]
    fn scratch_exact_ball_cache_matches_bullet_bit_for_bit() {
        if !load_soccar_meshes("exact ball cache test") {
            return;
        }

        let mut scratch = Scratch::new(Hitbox::Octane);
        let mut out = Vec::new();

        // 1. Free-air car with a bouncing floor ball where `BallClearance::new` yields `Expanding`.
        let mut air_car = CarState::DEFAULT;
        air_car.set_contact_flags(false, [false; 4]);
        air_car.phys.pos = Vec3A::new(-280.0, 0.0, 320.0);
        air_car.phys.vel = Vec3A::new(0.0, 0.0, 150.0);
        air_car.phys.ang_vel = Vec3A::new(0.3, -0.5, 0.2);
        air_car.boost = 50.0;
        let mut air_ball = BallState::DEFAULT;
        air_ball.phys.pos = Vec3A::new(0.0, 0.0, 100.0);
        air_ball.phys.vel = Vec3A::new(900.0, -300.0, -250.0);
        air_ball.phys.ang_vel = Vec3A::new(1.0, -0.5, 0.25);
        assert!(FreeAirCar::can_start(&air_car));
        assert!(in_free_air_oriented(
            air_car.phys.pos,
            air_car.phys.rot_mat,
            &Hitbox::Octane.config()
        ));
        assert!(matches!(
            BallClearance::new(&air_car, &air_ball, 24, false, false),
            BallClearance::Expanding { .. }
        ));
        let air_seed = SeedState {
            car: air_car,
            ball: air_ball,
            sim_tick: 100,
            extra_hit_age: None,
        };
        let air_ctrl = Controls {
            pitch: 0.4,
            yaw: -0.3,
            roll: 0.2,
            ..Controls::default()
        };
        let air_tape = [air_ctrl; 24];
        let (air_ref_cars, air_ref_balls) = roll_ref_octane(air_seed, &air_tape);

        // Initial 12-tick rollout with `need_ball = true` populates the cache prefix.
        scratch.roll_tape_opt(air_seed, &air_tape[..12], 12, true, &mut out);
        assert_eq!(scratch.ball_cache.len(), 13);
        assert!(scratch.cached_ball_end.is_some());
        for t in 0..12 {
            assert_car_bits_core(&out[t], &air_ref_cars[t], &format!("air12 t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &air_ref_balls[11], "air12");

        // 24-tick rollout with `need_ball = false` fails `Expanding` mid-rollout and extends prefix.
        scratch.roll_tape_opt(air_seed, &air_tape, 24, false, &mut out);
        assert_eq!(scratch.ball_cache.len(), 25);
        assert!(scratch.cached_ball_end.is_none());
        for t in 0..24 {
            assert_car_bits_core(&out[t], &air_ref_cars[t], &format!("air24_nb0 t={t}"));
        }

        // 24-tick rollout with `need_ball = true` reuses the warm cache hit bit-for-bit.
        scratch.roll_tape_opt(air_seed, &air_tape, 24, true, &mut out);
        assert_eq!(scratch.ball_cache.len(), 25);
        assert!(scratch.cached_ball_end.is_some());
        for t in 0..24 {
            assert_car_bits_core(&out[t], &air_ref_cars[t], &format!("air24_nb1 t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &air_ref_balls[23], "air24_nb1");

        // 2. Grounded `FastPlaneCar` with a floor-rolling ball between `EXACT_BALL_CLEAR_R` and 235 UU,
        // including `continue_tape` lookahead and Bullet fallback cache invalidation.
        let mut settle = Arena::new_with_config(make_scratch_arena_config());
        settle.add_car(Team::Blue, Hitbox::Octane.config());
        park_sleeping_ball(&mut settle);
        let mut init_gnd = CarState::DEFAULT;
        init_gnd.phys.pos = Vec3A::new(240.0, 0.0, 17.0);
        init_gnd.phys.vel = Vec3A::new(600.0, 0.0, 0.0);
        settle.seed_car_state(0, init_gnd);
        settle.refresh_car_sticky_gate(0);
        let settle_ctrl = Controls {
            throttle: 1.0,
            ..Controls::default()
        };
        for _ in 0..10 {
            settle.set_car_controls(0, restore::controls(&settle_ctrl));
            settle.step_tick();
        }
        let gnd_car = *settle.get_car_state(0);
        let mut gnd_ball = BallState::DEFAULT;
        gnd_ball.phys.pos = Vec3A::new(gnd_car.phys.pos.x - 220.0, 0.0, 93.15);
        gnd_ball.phys.vel = Vec3A::new(-800.0, 200.0, 0.0);
        gnd_ball.phys.ang_vel = Vec3A::new(0.0, -2.0, 0.5);
        assert!((gnd_car.phys.pos - gnd_ball.phys.pos).length() > EXACT_BALL_CLEAR_R);
        assert!(matches!(
            BallClearance::new(&gnd_car, &gnd_ball, 16, false, false),
            BallClearance::Expanding { .. }
        ));
        let gnd_seed = SeedState {
            car: gnd_car,
            ball: gnd_ball,
            sim_tick: 200,
            extra_hit_age: None,
        };
        let gnd_ctrl = Controls {
            throttle: 1.0,
            steer: 0.15,
            ..Controls::default()
        };
        let gnd_tape = [gnd_ctrl; 16];
        let (gnd_ref_cars, gnd_ref_balls) = roll_ref_octane(gnd_seed, &gnd_tape);

        scratch.roll_tape_opt(gnd_seed, &gnd_tape[..8], 16, false, &mut out);
        scratch.continue_tape(&gnd_tape[8..], &mut out);
        assert!(scratch.cached_ball_end.is_none());
        for t in 0..16 {
            assert_car_bits_core(&out[t], &gnd_ref_cars[t], &format!("gnd16_nb0 t={t}"));
        }

        scratch.roll_tape_opt(gnd_seed, &gnd_tape[..8], 16, true, &mut out);
        if FastPlaneCar::can_start(&gnd_car) && select_plane_for_pos(gnd_car.phys.pos).is_some() {
            assert_eq!(scratch.ball_cache.len(), 17);
            assert!(scratch.cached_ball_end.is_some());
        }
        assert_ball_bits(&scratch.ball_state(), &gnd_ref_balls[7], "gnd8_nb1");
        scratch.continue_tape(&gnd_tape[8..], &mut out);
        for t in 0..16 {
            assert_car_bits_core(&out[t], &gnd_ref_cars[t], &format!("gnd16_nb1 t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &gnd_ref_balls[15], "gnd16_nb1");

        // Closer ball (`<= EXACT_BALL_CLEAR_R`) falls back to Bullet and clears `cached_ball_end`.
        let mut close_seed = gnd_seed;
        close_seed.ball.phys.pos = Vec3A::new(gnd_car.phys.pos.x - 175.0, 0.0, 93.15);
        assert!(
            (close_seed.car.phys.pos - close_seed.ball.phys.pos).length() <= EXACT_BALL_CLEAR_R
        );
        let (close_ref_cars, close_ref_balls) = roll_ref_octane(close_seed, &gnd_tape[..8]);
        scratch.roll_tape_opt(close_seed, &gnd_tape[..8], 8, true, &mut out);
        assert!(scratch.cached_ball_end.is_none());
        for t in 0..8 {
            assert_car_bits_core(&out[t], &close_ref_cars[t], &format!("close8 t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &close_ref_balls[7], "close8");
    }

    #[test]
    fn scratch_ball_cache_matches_one_car_arena_on_multi_static_seam_bounce() {
        if !load_soccar_meshes("multi-static seam test") {
            return;
        }

        let roll_settled_ref = |seed: SeedState, tape: &[Controls]| -> Vec<BallState> {
            let mut arena = Arena::new_with_config(make_scratch_arena_config());
            arena.add_car(Team::Blue, Hitbox::Octane.config());
            arena.seed_car_state(0, seed.car);
            arena.refresh_car_contacts(0);
            arena.clear_persistent_manifolds();
            arena.set_ball_state(seed.ball);
            arena.refresh_car_sticky_gate(0);
            let mut balls = Vec::with_capacity(tape.len());
            for c in tape {
                arena.set_car_controls(0, restore::controls(c));
                arena.step_tick();
                balls.push(*arena.get_ball_state());
            }
            balls
        };

        let mut car = CarState::DEFAULT;
        car.set_contact_flags(false, [false; 4]);
        car.phys.pos = Vec3A::new(0.0, 0.0, 1200.0);
        car.phys.vel = Vec3A::new(0.0, 0.0, 130.0);
        car.phys.ang_vel = Vec3A::ZERO;
        car.boost = 50.0;
        assert!(FreeAirCar::can_start(&car));
        assert!(in_free_air_oriented(
            car.phys.pos,
            car.phys.rot_mat,
            &Hitbox::Octane.config()
        ));

        let neutral = Controls::default();
        const STEPS: usize = 48;
        let tape = [neutral; STEPS];
        let mut scratch = Scratch::new(Hitbox::Octane);
        let mut out = Vec::new();

        // Prime `ball_arena` with an opposite-corner trajectory to verify the cache-miss
        // `AxisSweep3` broadphase reset drops stale corner/mesh overlapping pairs.
        let mut pollute_ball = BallState::DEFAULT;
        pollute_ball.phys.pos = Vec3A::new(-3780.0, -3720.0, 100.0);
        pollute_ball.phys.vel = Vec3A::new(-1400.0, -900.0, -700.0);
        pollute_ball.phys.ang_vel = Vec3A::new(1.5, -2.0, 0.5);
        scratch.roll_tape_opt(
            SeedState {
                car,
                ball: pollute_ball,
                sim_tick: 100,
                extra_hit_age: None,
            },
            &tape[..40],
            40,
            true,
            &mut out,
        );
        assert!(scratch.cached_ball_end.is_some());

        // Trajectories hitting simultaneous 2+ static-body seams in Soccar:
        // - `side_mid_seam`: Floor + RightWall + `mesh_10` (`y >= 0`) + `mesh_11` (`y <= 0`).
        // - `corner_ramp_seam`: Floor + RightWall + `mesh_2` (corner) + `mesh_10` (ramp).
        // - `backwall_corner_seam`: Floor + `mesh_2` (corner) + `mesh_4` (goal/backwall frame).
        // - `seeded_in_corner_seam`: seeded overlapping `mesh_2` + `mesh_10` + Floor on tick 0.
        // - `ceiling_side_seam`: Ceiling + RightWall + `mesh_8` (`y <= 0`) + `mesh_9` (`y >= 0`).
        let cases = [
            (
                "side_mid_seam",
                Vec3A::new(3450.0, 0.0, 95.0),
                Vec3A::new(2200.0, 15.0, -350.0),
                Vec3A::new(2.0, -3.0, 1.0),
            ),
            (
                "corner_ramp_seam",
                Vec3A::new(3450.0, 3450.0, 110.0),
                Vec3A::new(1900.0, 1100.0, -550.0),
                Vec3A::new(-1.5, 2.5, 0.75),
            ),
            (
                "backwall_corner_seam",
                Vec3A::new(2550.0, 4450.0, 105.0),
                Vec3A::new(120.0, 2100.0, -450.0),
                Vec3A::new(1.0, 1.5, -2.0),
            ),
            (
                "seeded_in_corner_seam",
                Vec3A::new(3780.0, 3720.0, 100.0),
                Vec3A::new(1400.0, 900.0, -700.0),
                Vec3A::new(-2.0, 1.25, -0.5),
            ),
            (
                "ceiling_side_seam",
                Vec3A::new(3400.0, 0.0, 1920.0),
                Vec3A::new(2200.0, -20.0, 450.0),
                Vec3A::new(-1.0, 2.0, 0.5),
            ),
        ];

        for (idx, &(tag, pos, vel, ang_vel)) in cases.iter().enumerate() {
            let mut ball = BallState::DEFAULT;
            ball.phys.pos = pos;
            ball.phys.vel = vel;
            ball.phys.ang_vel = ang_vel;
            let seed = SeedState {
                car,
                ball,
                sim_tick: 300 + idx as u64,
                extra_hit_age: None,
            };
            let ref_balls = roll_settled_ref(seed, &tape);
            scratch.roll_tape_opt(seed, &tape, STEPS, true, &mut out);
            assert!(
                scratch.cached_ball_end.is_some(),
                "{tag}: expected FreeAirCar + ball_arena cache path"
            );
            assert_eq!(scratch.ball_cache.len(), STEPS + 1);
            for t in 0..STEPS {
                assert_ball_bits(
                    &scratch.ball_cache[t + 1],
                    &ref_balls[t],
                    &format!("{tag} t={t}"),
                );
            }
            assert_ball_bits(&scratch.ball_state(), &ref_balls[STEPS - 1], tag);

            if tag == "side_mid_seam" {
                // Starts strictly clear of all `.cmf` AABBs on tick 0, so it also matches a
                // warmed-up 1-car `Arena` whose car sweeps out of spawn on tick 0.
                let (_, warm_balls) = roll_ref_octane(seed, &tape);
                for (t, wb) in warm_balls.iter().enumerate() {
                    assert_ball_bits(&scratch.ball_cache[t + 1], wb, &format!("{tag}_warm t={t}"));
                }
            }
        }

        // Verify the dummy car stayed permanently demoed and stationary across all cached ticks.
        let ba = scratch.ball_arena.as_ref().expect("ball_arena initialized");
        assert_eq!(ba.num_cars(), 1);
        let dummy = ba.get_car_state(0);
        assert!(dummy.is_demoed);
        assert_eq!(dummy.demo_respawn_timer.to_bits(), f32::MAX.to_bits());
        assert_vec_bits(dummy.phys.pos, DUMMY_BALL_ARENA_CAR_POS, "dummy pos");
        assert_vec_bits(dummy.phys.vel, Vec3A::ZERO, "dummy vel");
        assert_vec_bits(dummy.phys.ang_vel, Vec3A::ZERO, "dummy ang_vel");
    }

    #[test]
    fn scratch_fast_mesh_promotion_and_continue_tape_match_bullet_bit_exact() {
        if !load_soccar_meshes("fast_mesh refine test") {
            return;
        }

        fn drive_ctrl(throttle: f32, steer: f32) -> Controls {
            Controls {
                throttle,
                steer,
                ..Controls::default()
            }
        }

        fn assert_car_bits(a: &CarState, b: &CarState, tag: &str) {
            assert_car_bits_core(a, b, tag);
            assert_eq!(
                a.wheels_with_contact().map(|w| w.is_some()),
                b.wheels_with_contact().map(|w| w.is_some()),
                "{tag} wheels_with_contact"
            );
            assert_eq!(
                a.is_auto_flipping, b.is_auto_flipping,
                "{tag} is_auto_flipping"
            );
            assert_eq!(
                a.auto_flip_timer.to_bits(),
                b.auto_flip_timer.to_bits(),
                "{tag} auto_flip_timer"
            );
            assert_eq!(
                a.bump_cooldown_timer.to_bits(),
                b.bump_cooldown_timer.to_bits(),
                "{tag} bump_cooldown_timer"
            );
            assert_eq!(a.prev_controls(), b.prev_controls(), "{tag} prev_controls");
            assert_eq!(
                a.last_extra_hit_tick, b.last_extra_hit_tick,
                "{tag} last_extra_hit_tick"
            );
        }

        let mut scratch = Scratch::new(Hitbox::Octane);
        assert!(
            scratch.mesh_world.is_some(),
            "Soccar Scratch must populate mesh_world"
        );
        let mut out = Vec::new();

        // (a) Direct `FastMeshCar` starts outside exclusive flat planes: backwall, 45° corner
        // wall, and curved ramp, each continuing across `roll_tape_opt` + `continue_tape`.
        let corner_up = Vec3A::new(
            -std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
            0.0,
        );
        let corner_rot = basis_from_up_and_fwd(
            corner_up,
            Vec3A::new(
                -std::f32::consts::FRAC_1_SQRT_2,
                std::f32::consts::FRAC_1_SQRT_2,
                0.35,
            ),
        );
        let direct_cases = [
            (
                "backwall",
                Vec3A::new(1750.0, 5099.0, 650.0),
                basis_from_up_and_fwd(Vec3A::NEG_Y, Vec3A::new(0.25, 0.0, 1.0)),
                Vec3A::new(200.0, 0.0, 900.0),
                drive_ctrl(1.0, 0.25),
            ),
            (
                "corner_wall",
                Vec3A::new(3532.0, 4532.0, 820.0) + corner_up * 21.0,
                corner_rot,
                corner_rot.x_axis * 900.0,
                drive_ctrl(1.0, -0.2),
            ),
            (
                "curved_ramp",
                Vec3A::new(3920.0, 250.0, 36.0),
                basis_from_up_and_fwd(
                    Vec3A::new(-0.297, 0.0, 0.955),
                    Vec3A::new(0.955, 0.0, 0.297),
                ),
                Vec3A::new(500.0, 0.0, 155.0),
                drive_ctrl(0.8, 0.0),
            ),
            // (c) Deep goal interior drives exercising non-identity component `local_frame` and
            // `soccar_goal_floors` clearance.
            (
                "goal_sidewall_local_frame",
                Vec3A::new(875.0, 5480.0, 320.0),
                basis_from_up_and_fwd(Vec3A::NEG_X, Vec3A::new(0.0, 1.0, 0.2)),
                Vec3A::new(0.0, 500.0, 100.0),
                drive_ctrl(1.0, 0.15),
            ),
            (
                "goal_floor_deep_local_frame",
                Vec3A::new(-180.0, 5450.0, 25.0),
                basis_from_up_and_fwd(Vec3A::new(0.0, -0.039, 0.999), Vec3A::new(0.4, 0.9, 0.0)),
                Vec3A::new(250.0, 550.0, 0.0),
                drive_ctrl(1.0, -0.15),
            ),
        ];
        for (idx, &(tag, pos, rot, vel, ctrl)) in direct_cases.iter().enumerate() {
            assert!(
                select_plane_for_pos(pos).is_none(),
                "{tag}: expected direct FastMeshCar start outside flat plane interiors"
            );
            let mut car = CarState::DEFAULT;
            car.phys.pos = pos;
            car.phys.rot_mat = rot;
            car.phys.vel = vel;
            car.set_contact_flags(true, [true; 4]);
            car.boost = 80.0;
            let seed = SeedState {
                car,
                ball: BallState::DEFAULT,
                sim_tick: 100 + idx as u64,
                extra_hit_age: None,
            };
            let tape = [ctrl; 16];
            let (ref_cars, _) = roll_ref_octane(seed, &tape);

            scratch.roll_tape_opt(seed, &tape[..8], tape.len(), false, &mut out);
            assert!(
                matches!(scratch.fast_cont.map(|c| c.car), Some(FastCar::Mesh(_))),
                "{tag}: expected FastCont::Mesh after roll_tape_opt"
            );
            assert!(scratch.cached_ball_end.is_none());
            scratch.continue_tape(&tape[8..], &mut out);
            assert!(
                matches!(scratch.fast_cont.map(|c| c.car), Some(FastCar::Mesh(_))),
                "{tag}: expected FastCont::Mesh after continue_tape"
            );
            assert_eq!(out.len(), tape.len());
            for t in 0..tape.len() {
                assert_car_bits(&out[t], &ref_cars[t], &format!("{tag} t={t}"));
            }
        }

        // (b) Seamless `FastPlaneCar -> FastMeshCar` promotion driving floor -> curved ramp ->
        // flat sidewall (`RightWall`), tested both mid-`continue_tape` and mid-`roll_tape_opt`.
        let mut promo_car = CarState::DEFAULT;
        promo_car.phys.pos = Vec3A::new(3560.0, 250.0, 20.0);
        promo_car.phys.rot_mat = Mat3A::IDENTITY;
        promo_car.phys.vel = Vec3A::new(600.0, 0.0, 0.0);
        promo_car.set_contact_flags(true, [true; 4]);
        promo_car.boost = 80.0;
        assert!(select_plane_for_pos(promo_car.phys.pos).is_some());
        let promo_seed = SeedState {
            car: promo_car,
            ball: BallState::DEFAULT,
            sim_tick: 200,
            extra_hit_age: None,
        };
        let mut promo_tape = [drive_ctrl(0.75, 0.0); 190];
        for c in &mut promo_tape[..48] {
            c.throttle = 0.15;
        }
        let (promo_ref_cars, _) = roll_ref_octane(promo_seed, &promo_tape);
        assert!(
            promo_ref_cars[189].phys.pos.x > 4060.0 && promo_ref_cars[189].phys.pos.z > 478.0,
            "promotion scenario did not reach RightWall interior: {:?}",
            promo_ref_cars[189].phys.pos
        );

        // Promote inside `continue_tape`, then stay on `FastMeshCar` across the ramp onto the wall.
        scratch.roll_tape_opt(
            promo_seed,
            &promo_tape[..3],
            promo_tape.len(),
            false,
            &mut out,
        );
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Plane(_))
        ));
        scratch.continue_tape(&promo_tape[3..16], &mut out);
        assert!(select_plane_for_pos(out[15].phys.pos).is_none());
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        scratch.continue_tape(&promo_tape[16..], &mut out);
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        assert!(select_plane_for_pos(out[189].phys.pos).is_some());
        assert_eq!(out.len(), promo_tape.len());
        for t in 0..promo_tape.len() {
            assert_car_bits(&out[t], &promo_ref_cars[t], &format!("promo_cont t={t}"));
        }

        // Promote mid-`roll_tape_opt` onto the curved ramp, then finish onto the sidewall via
        // `continue_tape` lookahead.
        scratch.roll_tape_opt(
            promo_seed,
            &promo_tape[..80],
            promo_tape.len(),
            false,
            &mut out,
        );
        assert!(select_plane_for_pos(out[79].phys.pos).is_none());
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        scratch.continue_tape(&promo_tape[80..], &mut out);
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        assert_eq!(out.len(), promo_tape.len());
        for t in 0..promo_tape.len() {
            assert_car_bits(&out[t], &promo_ref_cars[t], &format!("promo_roll t={t}"));
        }

        // (d) Non-touching rolling ball (`need_ball = true`, `> EXACT_BALL_CLEAR_R`) on a curved
        // ramp using `FastMeshCar` + lazy `ball_cache`.
        let mut ramp_car = CarState::DEFAULT;
        ramp_car.phys.pos = Vec3A::new(3920.0, 250.0, 36.0);
        ramp_car.phys.rot_mat = basis_from_up_and_fwd(
            Vec3A::new(-0.297, 0.0, 0.955),
            Vec3A::new(0.955, 0.0, 0.297),
        );
        ramp_car.phys.vel = Vec3A::new(500.0, 0.0, 155.0);
        ramp_car.set_contact_flags(true, [true; 4]);
        ramp_car.boost = 80.0;
        let mut ramp_ball = BallState::DEFAULT;
        ramp_ball.phys.pos = Vec3A::new(3600.0, 250.0, 93.15);
        ramp_ball.phys.vel = Vec3A::new(-900.0, 150.0, 0.0);
        ramp_ball.phys.ang_vel = Vec3A::new(0.0, -3.0, 0.5);
        assert!((ramp_car.phys.pos - ramp_ball.phys.pos).length() > EXACT_BALL_CLEAR_R);
        assert!(matches!(
            BallClearance::new(&ramp_car, &ramp_ball, 16, false, false),
            BallClearance::Expanding { .. }
        ));
        let ramp_ball_seed = SeedState {
            car: ramp_car,
            ball: ramp_ball,
            sim_tick: 300,
            extra_hit_age: None,
        };
        let ramp_tape = [drive_ctrl(0.8, 0.0); 16];
        let (ramp_ref_cars, ramp_ref_balls) = roll_ref_octane(ramp_ball_seed, &ramp_tape);

        scratch.roll_tape_opt(ramp_ball_seed, &ramp_tape[..8], 16, true, &mut out);
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        assert!(scratch.cached_ball_end.is_some());
        assert_ball_bits(&scratch.ball_state(), &ramp_ref_balls[7], "ramp_ball8");
        scratch.continue_tape(&ramp_tape[8..], &mut out);
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        assert!(scratch.cached_ball_end.is_some());
        assert_eq!(out.len(), 16);
        for t in 0..16 {
            assert_car_bits(&out[t], &ramp_ref_cars[t], &format!("ramp_ball16 t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &ramp_ref_balls[15], "ramp_ball16");

        // (e) Chassis nose-dive into Orange backwall falls back cleanly to Bullet (both in
        // `continue_tape` and in `roll_tape_opt`) with bit-exact state and invalidated
        // `cached_ball_end`.
        let mut crash_car = CarState::DEFAULT;
        crash_car.phys.pos = Vec3A::new(1800.0, 5005.0, 700.0);
        crash_car.phys.rot_mat = basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y);
        crash_car.phys.vel = Vec3A::new(0.0, 1200.0, 0.0);
        crash_car.set_contact_flags(false, [false; 4]);
        assert!(select_plane_for_pos(crash_car.phys.pos).is_none());
        let mut crash_ball = BallState::DEFAULT;
        crash_ball.phys.pos = Vec3A::new(0.0, 0.0, 93.15);
        crash_ball.phys.vel = Vec3A::new(500.0, 200.0, 0.0);
        let crash_seed = SeedState {
            car: crash_car,
            ball: crash_ball,
            sim_tick: 400,
            extra_hit_age: None,
        };
        let crash_tape = [drive_ctrl(1.0, 0.0); 16];
        let (crash_ref_cars, crash_ref_balls) = roll_ref_octane(crash_seed, &crash_tape);
        assert!(
            crash_ref_cars
                .iter()
                .any(|s| s.world_contact_normal().is_some()),
            "expected actual backwall chassis contact in reference rollout"
        );

        // Fallback mid-`continue_tape` from an active `FastCar::Mesh` with cached ball end.
        scratch.roll_tape_opt(crash_seed, &crash_tape[..2], 16, true, &mut out);
        assert!(matches!(
            scratch.fast_cont.map(|c| c.car),
            Some(FastCar::Mesh(_))
        ));
        assert!(scratch.cached_ball_end.is_some());
        scratch.continue_tape(&crash_tape[2..], &mut out);
        assert!(scratch.fast_cont.is_none());
        assert!(scratch.fast_car.is_none());
        assert!(scratch.cached_ball_end.is_none());
        assert_eq!(out.len(), 16);
        for t in 0..16 {
            assert_car_bits(&out[t], &crash_ref_cars[t], &format!("crash_cont t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &crash_ref_balls[15], "crash_cont");

        // Re-prime `cached_ball_end`, then verify direct `roll_tape_opt` Bullet fallback clears it.
        scratch.roll_tape_opt(ramp_ball_seed, &ramp_tape[..8], 8, true, &mut out);
        assert!(scratch.cached_ball_end.is_some());
        scratch.roll_tape_opt(crash_seed, &crash_tape, 16, true, &mut out);
        assert!(scratch.fast_cont.is_none());
        assert!(scratch.fast_car.is_none());
        assert!(scratch.cached_ball_end.is_none());
        assert_eq!(out.len(), 16);
        for t in 0..16 {
            assert_car_bits(&out[t], &crash_ref_cars[t], &format!("crash_roll t={t}"));
        }
        assert_ball_bits(&scratch.ball_state(), &crash_ref_balls[15], "crash_roll");
    }

    #[test]
    fn scratch_prefix_resume_and_fast_start_cache_match_bullet_bit_exact() {
        if !load_soccar_meshes("prefix resume test") {
            return;
        }

        let roll_ref = |seed: SeedState, tape: &[Controls]| roll_ref_octane(seed, tape).0;

        let mut scratch = Scratch::new(Hitbox::Octane);
        let mut out = Vec::new();
        let base_ctrl = Controls {
            throttle: 0.8,
            ..Controls::default()
        };

        // 1. Curved-ramp `FastMeshCar` pinned prefix + resumed suffix differing at tick 7.
        let mut ramp_car = CarState::DEFAULT;
        ramp_car.phys.pos = Vec3A::new(3920.0, 250.0, 36.0);
        ramp_car.phys.rot_mat = basis_from_up_and_fwd(
            Vec3A::new(-0.297, 0.0, 0.955),
            Vec3A::new(0.955, 0.0, 0.297),
        );
        ramp_car.phys.vel = Vec3A::new(500.0, 0.0, 155.0);
        ramp_car.set_contact_flags(true, [true; 4]);
        ramp_car.boost = 80.0;
        let mut ball = BallState::DEFAULT;
        ball.phys.pos = Vec3A::new(-2500.0, -2500.0, 93.15);
        let ramp_seed = SeedState {
            car: ramp_car,
            ball,
            sim_tick: 500,
            extra_hit_age: None,
        };
        let base_tape = [base_ctrl; 14];
        scratch.roll_tape_record_prefix(ramp_seed, &base_tape, 14, false, &mut out);
        assert!(scratch.has_prefix(&ramp_seed, &base_tape));
        assert_eq!(scratch.prefix.kind, PrefixKind::Surface);

        let mut mod_tape = base_tape;
        for c in &mut mod_tape[7..] {
            c.steer = 0.45;
            c.boost = true;
        }
        let ref_mod = roll_ref(ramp_seed, &mod_tape);
        scratch.roll_tape_opt(ramp_seed, &mod_tape, 14, false, &mut out);
        assert_eq!(out.len(), 14);
        for t in 0..14 {
            assert!(
                car_state_bits_eq(&out[t], &ref_mod[t]),
                "ramp resumed mismatch at t={t}"
            );
        }

        // Changing tick 0 exercises the 2-slot `FastStartCache` hit directly.
        let mut mod0_tape = base_tape;
        mod0_tape[0].steer = -0.35;
        let ref_mod0 = roll_ref(ramp_seed, &mod0_tape);
        scratch.roll_tape_opt(ramp_seed, &mod0_tape, 14, false, &mut out);
        for t in 0..14 {
            assert!(
                car_state_bits_eq(&out[t], &ref_mod0[t]),
                "ramp fast_start mismatch at t={t}"
            );
        }

        // 2. `FreeAirCar` pinned prefix + resumed suffix differing at tick 6.
        let mut air_car = CarState::DEFAULT;
        air_car.set_contact_flags(false, [false; 4]);
        air_car.phys.pos = Vec3A::new(0.0, 0.0, 900.0);
        air_car.phys.vel = Vec3A::new(200.0, -100.0, 150.0);
        air_car.phys.ang_vel = Vec3A::new(0.2, -0.4, 0.3);
        air_car.boost = 60.0;
        let air_seed = SeedState {
            car: air_car,
            ball,
            sim_tick: 600,
            extra_hit_age: None,
        };
        let mut air_base = [base_ctrl; 12];
        for c in &mut air_base {
            c.pitch = 0.3;
            c.yaw = -0.2;
        }
        scratch.roll_tape_record_prefix(air_seed, &air_base, 12, false, &mut out);
        assert_eq!(scratch.prefix.kind, PrefixKind::Air);
        let mut air_mod = air_base;
        for c in &mut air_mod[6..] {
            c.roll = 0.7;
            c.boost = true;
        }
        let ref_air = roll_ref(air_seed, &air_mod);
        scratch.roll_tape_opt(air_seed, &air_mod, 12, false, &mut out);
        for t in 0..12 {
            assert!(
                car_state_bits_eq(&out[t], &ref_air[t]),
                "air resumed mismatch at t={t}"
            );
        }

        // 3. Probe/exact `PrefixCache` isolation: recording a probe prefix populates only
        // `probe_prefix` (`probe == true`) and never leaks unquantized states to exact rollouts,
        // even if `prefix.probe` is forcibly tagged `true`.
        scratch.roll_tape_record_prefix_probe(air_seed, &air_base, 12, false, &mut out);
        assert!(scratch.has_prefix_probe(&air_seed, &air_base));
        assert!(scratch.probe_prefix.probe);
        assert!(scratch.has_prefix(&air_seed, &air_base));
        assert!(!scratch.prefix.probe);
        scratch.prefix.probe = true;
        scratch.prefix.states[0].phys.pos.x += 999.0;
        scratch
            .prefix
            .air_snaps
            .clone_from(&scratch.probe_prefix.air_snaps);
        assert!(!scratch.has_prefix(&air_seed, &air_base));
        scratch.roll_tape_opt(air_seed, &air_mod, 12, false, &mut out);
        for t in 0..12 {
            assert!(
                car_state_bits_eq(&out[t], &ref_air[t]),
                "exact rollout leaked probe-tagged prefix at t={t}"
            );
        }

        // 4. Bullet tick-0 `ArenaSnapshot` reuse stays bit-exact across interleaved probe and exact rollouts.
        let mut close_seed = ramp_seed;
        close_seed.ball.phys.pos =
            Vec3A::new(ramp_car.phys.pos.x - 175.0, ramp_car.phys.pos.y, 93.15);
        assert!(
            (close_seed.car.phys.pos - close_seed.ball.phys.pos).length() <= EXACT_BALL_CLEAR_R
        );
        let ref_close_base = roll_ref(close_seed, &base_tape);
        let ref_close_mod = roll_ref(close_seed, &mod_tape);
        scratch.roll_tape_opt(close_seed, &base_tape, 14, true, &mut out);
        assert!(scratch.bullet_base_snap.valid);
        for t in 0..14 {
            assert!(
                car_state_bits_eq(&out[t], &ref_close_base[t]),
                "bullet cold seed mismatch at t={t}"
            );
        }
        scratch.roll_tape_opt_probe(close_seed, &mod_tape, 14, true, &mut out);
        scratch.roll_tape_opt(close_seed, &mod_tape, 14, true, &mut out);
        for t in 0..14 {
            assert!(
                car_state_bits_eq(&out[t], &ref_close_mod[t]),
                "bullet snapshot restore after probe mismatch at t={t}"
            );
        }
    }

    #[test]
    fn place_updates_long_chain_fixes_interior_and_whole_chain_shifts() {
        use replicar_format::record::{Ball, Game, State, Updates};
        use replicar_format::{ClockPhase, FrameIndex, Period};

        if !load_soccar_meshes("long-chain place_updates test") {
            return;
        }

        const TOTAL_TICKS: usize = 168;
        const NUM_UPDATES: usize = 26;
        let true_updates: Vec<usize> = (0..NUM_UPDATES).map(|k| 8 + 6 * k).collect();
        let make_ctrl = |steer: f32| Controls {
            throttle: 1.0,
            steer,
            ..Controls::default()
        };
        let truth_ctrls: Vec<Controls> = (0..TOTAL_TICKS)
            .map(|t| make_ctrl(if t < 80 { 0.05 } else { -0.15 }))
            .collect();

        let mut arena = Arena::new_with_config(make_scratch_arena_config());
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        arena.add_car(Team::Blue, Hitbox::Octane.config());
        let mut ball = BallState::DEFAULT;
        ball.phys.pos = Vec3A::new(2000.0, 2500.0, 93.15);
        arena.set_ball_state(ball);
        let mut init = CarState::DEFAULT;
        init.phys.pos = Vec3A::new(-1800.0, -500.0, 17.0);
        init.phys.vel = Vec3A::new(900.0, 0.0, 0.0);
        arena.seed_car_state(0, init);
        arena.refresh_car_sticky_gate(0);
        for _ in 0..10 {
            arena.set_car_controls(0, restore::controls(&truth_ctrls[0]));
            arena.step_tick();
        }
        let mut truth_states = Vec::with_capacity(TOTAL_TICKS);
        truth_states.push(*arena.get_car_state(0));
        for ctrl in truth_ctrls.iter().take(TOTAL_TICKS - 1) {
            arena.set_car_controls(0, restore::controls(ctrl));
            arena.step_tick();
            truth_states.push(*arena.get_car_state(0));
        }
        let ball_record = Ball {
            body: crate::convert::body(&ball.phys),
            ticks_since_kickoff: 0,
        };

        let build_frames =
            |placed: &[usize], shift_ctrl_range: Option<std::ops::Range<usize>>| -> Vec<Frame> {
                let mut row_ctrls = truth_ctrls.clone();
                if let Some(range) = shift_ctrl_range {
                    for k in range {
                        let span = true_updates[k + 1] - true_updates[k];
                        for off in 0..span {
                            row_ctrls[placed[k] + off] = truth_ctrls[true_updates[k] + off];
                        }
                    }
                }
                let mut cars: Vec<Car> = (0..TOTAL_TICKS)
                    .map(|r| {
                        let mut c = crate::convert::car(&truth_states[r]);
                        c.controls = row_ctrls[r];
                        c.previous_controls = row_ctrls[r.saturating_sub(1)];
                        c
                    })
                    .collect();
                for k in 0..NUM_UPDATES {
                    let row = placed[k];
                    let mut c = crate::convert::car(&truth_states[true_updates[k]]);
                    c.controls = row_ctrls[row];
                    c.previous_controls = row_ctrls[row.saturating_sub(1)];
                    cars[row] = c;
                }
                let mut scratch = Scratch::new(Hitbox::Octane);
                let mut rolled = Vec::new();
                for k in 0..(NUM_UPDATES - 1) {
                    let (u0, u1) = (placed[k], placed[k + 1]);
                    let seed = SeedState {
                        car: restore::car_state(&cars[u0]).expect("seed car"),
                        ball,
                        sim_tick: 100 + u0 as u64,
                        extra_hit_age: None,
                    };
                    scratch.roll_tape_seed_into(seed, &row_ctrls[u0..u1], &mut rolled);
                    for (step, st) in rolled.iter().enumerate().take(u1 - u0 - 1) {
                        let r = u0 + step + 1;
                        let mut c = crate::convert::car(st);
                        c.controls = row_ctrls[r];
                        c.previous_controls = row_ctrls[r - 1];
                        cars[r] = c;
                    }
                }
                // Break `SAME` on the trailing interval (`24 -> 25`) so update `24` is a fixed right end
                // (`free_end == false`), giving a 23-update free chain `1..24` (`last = 24` edges).
                cars[placed[NUM_UPDATES - 1] - 1].body.position[0] += 10.0;

                let mut frames = Vec::with_capacity(TOTAL_TICKS);
                let mut last_upd_row = placed[0];
                for row in 0..TOTAL_TICKS {
                    let is_upd = placed.binary_search(&row).is_ok();
                    if is_upd {
                        last_upd_row = row;
                    }
                    let since = row.saturating_sub(last_upd_row) as u32;
                    let upd_tick = 100 + last_upd_row as u32;
                    frames.push(Frame {
                        frame: FrameIndex(row as u32),
                        frame_row: is_upd,
                        segment: Some(0),
                        replay_time: row as f32 / 120.0,
                        replay_tick: 100 + row as u32,
                        sim_tick: 100 + row as u64,
                        state: State {
                            ball: ball_record,
                            car_status: vec![CarStatus::Active],
                            car_status_inferred: vec![false],
                            cars: vec![Some(cars[row])],
                            air_controls_source: vec![None],
                            ground_controls_source: vec![None],
                            pad_cooldowns: Vec::new(),
                        },
                        game: Game {
                            period: Period::Regulation,
                            clock_phase: ClockPhase::Running,
                            seconds_remaining: Some(300.0),
                            overtime_seconds: None,
                            scores: [Some(0), Some(0)],
                            events: Vec::new(),
                            stat_events: Vec::new(),
                            ball_contacts: Vec::new(),
                            boost_pickups: Vec::new(),
                        },
                        updates: Updates {
                            car_updated: vec![Some(is_upd)],
                            car_update_tick: vec![Some(upd_tick)],
                            car_ticks_since_update: vec![Some(since)],
                            car_seconds_since_update: vec![Some(since as f32 / 120.0)],
                            ping_raw: vec![None],
                            ..Updates::default()
                        },
                        future: None,
                    });
                }
                frames
            };

        let hitboxes = [Hitbox::Octane];
        let full_chain_rows = 1 + (NUM_UPDATES - 3) * MOVES;

        // 1. Isolated interior +1 shift in the middle of a 26-update chain (23 movable updates):
        // rigid super-edges skip clean interior intervals with zero rollouts and restore the exact tick.
        let mut interior_placed = true_updates.clone();
        interior_placed[12] += 1;
        let mut interior_frames = build_frames(&interior_placed, None);
        let mut seen = Seen::new();
        let mut ws = Workspace::new(&hitboxes, interior_frames.len());
        let res = place_updates(&mut interior_frames, &hitboxes, &mut seen, &mut ws);
        assert_eq!(res.movable, NUM_UPDATES - 3);
        assert!(
            res.searched < res.movable,
            "expected rigid super-edges to actively search fewer than {} movable updates, got {}",
            res.movable,
            res.searched
        );
        // Only 8 of 24 edges are active (`0`, `9..=14`, `23`), so `dp_rows_rolled <= 1 + 7 * MOVES`.
        assert!(
            ws.dp_rows_rolled <= 1 + 7 * MOVES && ws.dp_rows_rolled < full_chain_rows / 2,
            "expected rigid super-edges to cut eval_dp_row rollouts far below {full_chain_rows}, got {}",
            ws.dp_rows_rolled
        );
        assert_eq!(update_rows(&interior_frames, 0), true_updates);

        // 2. Interior 10-update shifted run (`8..18` shifted +1 and -1 inside the 26-update chain,
        // spanning the tick-80 steering change): bends at active edges 7 and 17 while gliding across
        // clean interior edges `10..=14` along `dx == dy` with zero rollouts.
        for shift in [1i64, -1i64] {
            let mut run_placed = true_updates.clone();
            for slot in &mut run_placed[8..18] {
                *slot = (*slot as i64 + shift) as usize;
            }
            let mut run_frames = build_frames(&run_placed, Some(8..17));
            let mut seen_r = Seen::new();
            let mut ws_r = Workspace::new(&hitboxes, run_frames.len());
            let res_r = place_updates(&mut run_frames, &hitboxes, &mut seen_r, &mut ws_r);
            assert_eq!(res_r.movable, NUM_UPDATES - 3);
            assert!(
                res_r.searched < res_r.movable,
                "interior run shift={shift}: expected fewer than {} searched updates, got {}",
                res_r.movable,
                res_r.searched
            );
            // Only 12 of 24 edges are active (`0`, `5..=9`, `15..=19`, `23`).
            assert!(
                ws_r.dp_rows_rolled <= 1 + 11 * MOVES,
                "interior run shift={shift}: expected <= {} rolled rows, got {}",
                1 + 11 * MOVES,
                ws_r.dp_rows_rolled
            );
            assert_eq!(
                update_rows(&run_frames, 0),
                true_updates,
                "interior 10-update shifted run (shift={shift}) was not restored"
            );
            let steer_79 = car_at(&run_frames, 79, 0).expect("car").controls.steer;
            let steer_80 = car_at(&run_frames, 80, 0).expect("car").controls.steer;
            assert!(
                (steer_79 - 0.05).abs() < 1e-4 && (steer_80 - (-0.15)).abs() < 1e-4,
                "interior run shift={shift} failed to restore tick-79/80 steer: {steer_79} / {steer_80}"
            );
        }

        // 3. Whole-chain +1 and -1 rigid shifts (with controls shifted rigidly across the mid-chain
        // steering change at tick 80): full-chain DP glides across clean interior edges `3..=20`
        // with zero rollouts and restores every update tick and the tick-80 steering transition.
        for shift in [1i64, -1i64] {
            let mut shifted_placed = true_updates.clone();
            for slot in &mut shifted_placed[1..(NUM_UPDATES - 2)] {
                *slot = (*slot as i64 + shift) as usize;
            }
            let mut shifted_frames = build_frames(&shifted_placed, Some(1..(NUM_UPDATES - 3)));
            let mut seen_s = Seen::new();
            let mut ws_s = Workspace::new(&hitboxes, shifted_frames.len());
            let res_s = place_updates(&mut shifted_frames, &hitboxes, &mut seen_s, &mut ws_s);
            assert_eq!(res_s.movable, NUM_UPDATES - 3);
            assert!(
                res_s.searched < res_s.movable,
                "whole-chain shift={shift}: expected fewer than {} searched updates, got {}",
                res_s.movable,
                res_s.searched
            );
            // Only 6 of 24 edges are active (`0..=2`, `21..=23`).
            assert!(
                ws_s.dp_rows_rolled <= 1 + 5 * MOVES,
                "whole-chain shift={shift}: expected <= {} rolled rows, got {}",
                1 + 5 * MOVES,
                ws_s.dp_rows_rolled
            );
            assert_eq!(
                update_rows(&shifted_frames, 0),
                true_updates,
                "whole-chain shift={shift} was not restored"
            );
            let steer_79 = car_at(&shifted_frames, 79, 0).expect("car").controls.steer;
            let steer_80 = car_at(&shifted_frames, 80, 0).expect("car").controls.steer;
            assert!(
                (steer_79 - 0.05).abs() < 1e-4 && (steer_80 - (-0.15)).abs() < 1e-4,
                "whole-chain shift={shift} failed to restore tick-79/80 steer: {steer_79} / {steer_80}"
            );
        }
    }
}
