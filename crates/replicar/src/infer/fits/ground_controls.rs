//! Continuous analog steer and throttle refinement for grounded intervals.
//!
//! Replays replicate `ReplicatedSteer` and `ReplicatedThrottle` intermittently (often 10-30 Hz),
//! leaving analog stick motion between updates unobserved. Starting from a timed control tape,
//! this fits a weakly regularized Legendre polynomial offset `(d_s0, d_s1, d_t0, d_t1, d_s2)`
//! via Levenberg-Marquardt in a single-car scratch arena so position, velocity, heading and
//! angular velocity at the next update agree with the server packet.

use glam::{Mat3A, Quat, Vec3A};
use rocketsim::{Arena, BallState, CarControls, CarState};

use super::ground_timing::TickCtrl;
use super::seed_car;
use crate::fast_air::{BallClearance, quantize_axis_byte};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};

/// Number of continuous control parameters `[d_s0, d_s1, d_t0, d_t1, d_s2]`.
const PARAMS: usize = 5;

/// Total residual entries (`12` physics + `5` prior).
const RESIDUALS: usize = 12 + PARAMS;

/// Minimum physics cost before invoking continuous control fitting.
const SKIP_COST: f32 = 0.10;

/// Finite-difference step (large enough to span ~10 RocketSim int8 quantization steps).
const FD_EPS: f32 = 0.08;

/// Maximum Levenberg-Marquardt iterations per interval.
const MAX_ITERS: usize = 4;

/// Residual scales matching `ground_timing.rs`.
const VEL_SCALE: f32 = 1.0 / 50.0;
const ROT_SCALE: f32 = 1.0 / 0.02;
const ANG_SCALE: f32 = 1.0 / 0.3;

/// Prior weights regularizing `(d_s0, d_s1, d_t0, d_t1, d_s2)` toward the network/shifted tape.
const REG: [f32; PARAMS] = [0.06, 0.14, 0.06, 0.14, 0.35];

/// Parameter bounds `[mean_steer, slope_steer, mean_throttle, slope_throttle, quad_steer]`.
const BOUNDS: [f32; PARAMS] = [2.0, 1.5, 2.0, 1.5, 1.0];

/// Target state and weights at the end of a grounded interval.
pub(super) struct GroundTarget {
    pub(super) pos: Vec3A,
    pub(super) vel: Vec3A,
    pub(super) ang_vel: Vec3A,
    pub(super) rot: Option<Quat>,
    pub(super) pos_weight: f32,
    pub(super) known_tick: bool,
}

struct EvalResult {
    r: [f32; RESIDUALS],
    obj: f32,
    phys: f32,
    on_ground: bool,
    all_on_ground: bool,
    min_v_fwd: f32,
    max_v_fwd: f32,
    end_vel: Vec3A,
    end_fwd: Vec3A,
}

/// Exact geodesic rotation error vector (`rot_mat` -> `target`) in radians, NaN-safe everywhere.
pub(super) fn rot_err_vec(rot_mat: &Mat3A, target: Option<Quat>) -> Vec3A {
    let Some(target_q) = target else {
        return Vec3A::ZERO;
    };
    let q_end = Quat::from_mat3a(rot_mat);
    let q_rel = q_end.conjugate() * target_q;
    let sign = if q_rel.w < 0.0 { -1.0 } else { 1.0 };
    let v = Vec3A::new(q_rel.x, q_rel.y, q_rel.z) * sign;
    let w = q_rel.w * sign;
    let v_len = v.length();
    if v_len > 1e-7 {
        v * (2.0 * v_len.atan2(w) / v_len)
    } else {
        v * 2.0
    }
}

/// Refines `tape`'s `steer` and `throttle` in place when doing so genuinely improves the end state.
/// Returns `true` if `tape` was modified.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_ground_controls(
    scratch: &mut Arena,
    ball: BallState,
    near_ball: bool,
    state: CarState,
    now_tick: u64,
    target: &GroundTarget,
    tape: &mut [TickCtrl],
    base_phys: f32,
) -> bool {
    let n = tape.len();
    if n < 2 || !base_phys.is_finite() || base_phys <= SKIP_COST {
        return false;
    }
    let all_boost = tape.iter().all(|c| c.boost);
    let active = [
        true,
        n >= 4,
        !all_boost,
        !all_boost && n >= 4 && target.known_tick,
        n >= 8 && target.known_tick,
    ];
    if n > 32 {
        return false;
    }
    let mut orig_base_arr = [TickCtrl {
        throttle: 0.0,
        steer: 0.0,
        handbrake: false,
        boost: false,
    }; 32];
    let mut base_arr = orig_base_arr;
    let mut work_arr = orig_base_arr;
    let mut cur_arr = orig_base_arr;
    let mut probe_arr = orig_base_arr;
    let mut cand_arr = orig_base_arr;
    let mut best_step_arr = orig_base_arr;
    orig_base_arr[..n].copy_from_slice(tape);
    base_arr[..n].copy_from_slice(tape);
    let orig_base = &orig_base_arr[..n];
    let base = &mut base_arr[..n];
    let work = &mut work_arr[..n];
    let cur_tape = &mut cur_arr[..n];
    let probe_tape = &mut probe_arr[..n];
    let cand = &mut cand_arr[..n];
    let best_step_buf = &mut best_step_arr[..n];

    let fast_cfg = FastPlaneConfig::new(*scratch.cars()[0].get_config());
    let can_boost = state.is_boosting || tape.iter().any(|c| c.boost);
    let ball_clr = BallClearance::new(&state, &ball, n, can_boost, false);
    let fast_init = (FastPlaneCar::can_start(&state) && ball_clr.is_clear_at(state.phys.pos, 0))
        .then(|| select_plane_for_pos(state.phys.pos))
        .flatten()
        .map(|plane| FastPlaneCar::new(state, &fast_cfg, plane));

    let eval_buf =
        |scratch: &mut Arena, buf: &[TickCtrl], p: &[f32; PARAMS]| -> Option<EvalResult> {
            let v0 = state.phys.vel.dot(state.phys.rot_mat.x_axis);
            let fast_end = fast_init.and_then(|mut fast| {
                let mut all_gnd = state.is_on_ground();
                let mut min_vf = v0;
                let mut max_vf = v0;
                for (k, c) in buf.iter().enumerate() {
                    let ctrl = CarControls {
                        throttle: c.throttle,
                        steer: c.steer,
                        handbrake: c.handbrake,
                        boost: c.boost,
                        ..CarControls::default()
                    };
                    if !fast.step_tick(&fast_cfg, ctrl)
                        || !ball_clr.is_clear_at(fast.state.phys.pos, k + 1)
                    {
                        return None;
                    }
                    all_gnd &= fast.state.is_on_ground();
                    if k + 1 < buf.len() {
                        let vf = fast.state.phys.vel.dot(fast.state.phys.rot_mat.x_axis);
                        min_vf = min_vf.min(vf);
                        max_vf = max_vf.max(vf);
                    }
                }
                Some((fast.state, all_gnd, min_vf, max_vf))
            });
            let (end, all_on_ground, min_v_fwd, max_v_fwd) = if let Some(res) = fast_end {
                res
            } else {
                if near_ball {
                    scratch.set_ball_state(ball);
                }
                seed_car(scratch, state, now_tick);
                let mut all_gnd = state.is_on_ground();
                let mut min_vf = v0;
                let mut max_vf = v0;
                for (k, c) in buf.iter().enumerate() {
                    scratch.set_car_controls(
                        0,
                        CarControls {
                            throttle: c.throttle,
                            steer: c.steer,
                            handbrake: c.handbrake,
                            boost: c.boost,
                            ..CarControls::default()
                        },
                    );
                    scratch.step_tick();
                    let st = scratch.get_car_state(0);
                    all_gnd &= st.is_on_ground();
                    if k + 1 < buf.len() {
                        let vf = st.phys.vel.dot(st.phys.rot_mat.x_axis);
                        min_vf = min_vf.min(vf);
                        max_vf = max_vf.max(vf);
                    }
                }
                (*scratch.get_car_state(0), all_gnd, min_vf, max_vf)
            };
            let r_pos = (end.phys.pos - target.pos) * target.pos_weight;
            let r_vel = (end.phys.vel - target.vel) * VEL_SCALE;
            let r_rot = rot_err_vec(&end.phys.rot_mat, target.rot) * ROT_SCALE;
            let r_ang = (end.phys.ang_vel - target.ang_vel) * ANG_SCALE;
            let r = [
                r_pos.x,
                r_pos.y,
                r_pos.z,
                r_vel.x,
                r_vel.y,
                r_vel.z,
                r_rot.x,
                r_rot.y,
                r_rot.z,
                r_ang.x,
                r_ang.y,
                r_ang.z,
                REG[0] * p[0],
                REG[1] * p[1],
                REG[2] * p[2],
                REG[3] * p[3],
                REG[4] * p[4],
            ];
            if !r.iter().all(|v| v.is_finite()) {
                return None;
            }
            let obj: f32 = r.iter().map(|v| v * v).sum();
            let phys = r_pos.length() + r_vel.length() + r_rot.length() + r_ang.length();
            Some(EvalResult {
                r,
                obj,
                phys,
                on_ground: end.is_on_ground(),
                all_on_ground,
                min_v_fwd,
                max_v_fwd,
                end_vel: end.phys.vel,
                end_fwd: end.phys.rot_mat.x_axis,
            })
        };

    let apply_params = |base: &[TickCtrl], p: &[f32; PARAMS], out: &mut [TickCtrl]| {
        let inv_n = 1.0 / (n as f32);
        for (k, (b, o)) in base.iter().zip(out.iter_mut()).enumerate() {
            let u = 2.0 * (k as f32 + 0.5) * inv_n - 1.0;
            let p2 = 1.5 * u * u - 0.5;
            o.steer = (b.steer + p[0] + p[1] * u + p[4] * p2).clamp(-1.0, 1.0);
            o.throttle = (b.throttle + p[2] + p[3] * u).clamp(-1.0, 1.0);
            o.handbrake = b.handbrake;
            o.boost = b.boost;
        }
    };

    let mut p = [0.0f32; PARAMS];
    let Some(base_res) = eval_buf(scratch, base, &p) else {
        return false;
    };
    let base_on_ground = base_res.on_ground;
    let base_obj = base_res.obj;
    let start_phys = base_res.phys;
    let mut cur_res = base_res;
    cur_tape.copy_from_slice(base);

    // Braking-cliff seed & exact 1-tick throttle-step search: RocketSim jumps discontinuously
    // between drive (+1600 UU/s^2), coast (-525 UU/s^2), and brake (-3500 UU/s^2) across
    // throttle = 0, so local FD cannot cross into/out of braking or place mid-interval
    // brake<->coast transitions. Require strong physics drop so noisy low-speed landings never
    // trigger spurious braking steps.
    if !all_boost {
        let v_fwd = state.phys.vel.dot(state.phys.rot_mat.x_axis);
        let dv_fwd = (target.vel - cur_res.end_vel).dot(cur_res.end_fwd);
        let alt_val = if (v_fwd > 120.0 && dv_fwd < -50.0)
            || (v_fwd < -120.0 && dv_fwd < -50.0 && orig_base.iter().any(|c| c.throttle > 0.0))
        {
            Some(-1.0f32)
        } else if (v_fwd < -120.0 && dv_fwd > 50.0)
            || (v_fwd > 120.0 && dv_fwd > 50.0 && orig_base.iter().any(|c| c.throttle < 0.0))
        {
            Some(1.0f32)
        } else {
            None
        };
        if let Some(alt_val) = alt_val {
            let mut seen_cliff: Vec<[u8; 32]> = Vec::with_capacity(32);
            let mut base_thr = [0u8; 32];
            for (k, c) in orig_base.iter().enumerate() {
                base_thr[k] = quantize_axis_byte(c.throttle);
            }
            seen_cliff.push(base_thr);
            let mut cand_thr = [0u8; 32];
            let mut best_step: Option<EvalResult> = None;
            for &val in &[alt_val, 0.0f32] {
                cand.copy_from_slice(orig_base);
                let qv = quantize_axis_byte(val);
                for (k, c) in cand.iter_mut().enumerate() {
                    c.throttle = val;
                    cand_thr[k] = qv;
                }
                if seen_cliff.iter().any(|s| s[..n] == cand_thr[..n]) {
                    continue;
                }
                seen_cliff.push(cand_thr);
                if let Some(res) = eval_buf(scratch, cand, &[0.0; PARAMS])
                    && res.on_ground == base_on_ground
                    && res.phys < start_phys * 0.78
                    && res.phys < start_phys - 0.25
                    && res.obj
                        < best_step
                            .as_ref()
                            .map_or(cur_res.obj - 0.15, |b| b.obj - 1e-4)
                {
                    best_step_buf.copy_from_slice(cand);
                    best_step = Some(res);
                }
            }
            if n >= 2 {
                let has_nonzero = orig_base.iter().any(|c| c.throttle.abs() > 0.05);
                let has_opposite = orig_base.iter().any(|c| c.throttle * alt_val < -0.05);
                let mut try_split_pair = |v_a: Option<f32>, v_b: Option<f32>| {
                    let qa = v_a.map(quantize_axis_byte);
                    let qb = v_b.map(quantize_axis_byte);
                    for split in 1..n {
                        for start_a in [false, true] {
                            cand.copy_from_slice(orig_base);
                            for (k, c) in cand.iter_mut().enumerate() {
                                let (v, q) = if (k < split) == start_a {
                                    (v_a, qa)
                                } else {
                                    (v_b, qb)
                                };
                                if let Some(val) = v {
                                    c.throttle = val;
                                    cand_thr[k] = q.unwrap_or(base_thr[k]);
                                } else {
                                    cand_thr[k] = base_thr[k];
                                }
                            }
                            if seen_cliff.iter().any(|s| s[..n] == cand_thr[..n]) {
                                continue;
                            }
                            seen_cliff.push(cand_thr);
                            if let Some(res) = eval_buf(scratch, cand, &[0.0; PARAMS])
                                && res.on_ground == base_on_ground
                                && res.phys < start_phys * 0.75
                                && res.phys < start_phys - 0.30
                                && res.obj
                                    < best_step
                                        .as_ref()
                                        .map_or(cur_res.obj - 0.20, |b| b.obj - 1e-4)
                            {
                                best_step_buf.copy_from_slice(cand);
                                best_step = Some(res);
                            }
                        }
                    }
                };
                try_split_pair(Some(alt_val), None);
                if has_nonzero {
                    try_split_pair(Some(0.0), None);
                }
                if has_opposite {
                    try_split_pair(Some(alt_val), Some(0.0));
                }
            }
            if let Some(res) = best_step {
                base.copy_from_slice(best_step_buf);
                cur_tape.copy_from_slice(best_step_buf);
                cur_res = res;
            }
        }
    }

    let mut lambda = 1e-2f32;

    'outer: for _ in 0..MAX_ITERS {
        let phys_sq: f32 = cur_res.r[..12].iter().map(|v| v * v).sum();
        if phys_sq < 0.004 {
            break;
        }
        // Build finite-difference Jacobian with inward probing at +/-1 saturation.
        let mut jac = [[0.0f32; PARAMS]; RESIDUALS];
        let mut any_col = false;
        for j in 0..PARAMS {
            if !active[j] {
                continue;
            }
            let mut chosen_step = 0.0f32;
            let mut p_try = p;
            for dir in [1.0f32, -1.0f32] {
                let mut pt = p;
                pt[j] = (p[j] + dir * FD_EPS).clamp(-BOUNDS[j], BOUNDS[j]);
                let step = pt[j] - p[j];
                if step.abs() < 1e-3 {
                    continue;
                }
                apply_params(base, &pt, probe_tape);
                let max_diff = probe_tape
                    .iter()
                    .zip(cur_tape.iter())
                    .map(|(a, b)| {
                        (a.steer - b.steer)
                            .abs()
                            .max((a.throttle - b.throttle).abs())
                    })
                    .fold(0.0f32, f32::max);
                if max_diff >= 0.02 {
                    chosen_step = step;
                    p_try = pt;
                    break;
                }
            }
            if chosen_step == 0.0 {
                continue;
            }
            if (j == 2 || j == 3)
                && cur_res.all_on_ground
                && ((cur_res.min_v_fwd >= 1420.0
                    && cur_tape.iter().zip(probe_tape.iter()).all(|(a, b)| {
                        quantize_axis_byte(a.throttle) > 135 && quantize_axis_byte(b.throttle) > 135
                    }))
                    || (cur_res.max_v_fwd <= -1420.0
                        && cur_tape.iter().zip(probe_tape.iter()).all(|(a, b)| {
                            quantize_axis_byte(a.throttle) < 121
                                && quantize_axis_byte(b.throttle) < 121
                        })))
            {
                jac[12 + j][j] = REG[j];
                any_col = true;
                continue;
            }
            let Some(try_res) = eval_buf(scratch, probe_tape, &p_try) else {
                continue;
            };
            let inv_step = 1.0 / chosen_step;
            for i in 0..RESIDUALS {
                jac[i][j] = (try_res.r[i] - cur_res.r[i]) * inv_step;
            }
            any_col = true;
        }
        if !any_col {
            break;
        }
        // Normal equations: H = J^T J, g = J^T r.
        let mut h = [[0.0f32; PARAMS]; PARAMS];
        let mut g = [0.0f32; PARAMS];
        for i in 0..RESIDUALS {
            let ri = cur_res.r[i];
            for j in 0..PARAMS {
                let jij = jac[i][j];
                if jij == 0.0 {
                    continue;
                }
                g[j] += jij * ri;
                for k in j..PARAMS {
                    h[j][k] += jij * jac[i][k];
                }
            }
        }
        for j in 0..PARAMS {
            for k in 0..j {
                h[j][k] = h[k][j];
            }
        }

        let mut accepted = false;
        for _ in 0..3 {
            let mut a = h;
            let mut rhs = [0.0f32; PARAMS];
            for j in 0..PARAMS {
                if active[j] {
                    a[j][j] += lambda * h[j][j].max(1e-3);
                    rhs[j] = -g[j];
                } else {
                    a[j][j] = 1.0;
                    rhs[j] = 0.0;
                }
            }
            let Some(delta) = solve_linear(a, rhs) else {
                lambda = (lambda * 8.0).min(1e3);
                continue;
            };
            let mut p_new = p;
            for j in 0..PARAMS {
                if active[j] {
                    p_new[j] = (p[j] + delta[j]).clamp(-BOUNDS[j], BOUNDS[j]);
                }
            }
            apply_params(base, &p_new, work);
            if let Some(new_res) = eval_buf(scratch, work, &p_new)
                && new_res.on_ground == base_on_ground
                && new_res.obj < cur_res.obj - 1e-5
            {
                let step_norm: f32 = (0..PARAMS)
                    .map(|j| (p_new[j] - p[j]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                p = p_new;
                cur_res = new_res;
                cur_tape.copy_from_slice(work);
                lambda = (lambda * 0.4).max(1e-5);
                accepted = true;
                if step_norm < 0.015 {
                    break 'outer;
                }
                break;
            }
            lambda = (lambda * 8.0).min(1e3);
        }
        if !accepted {
            break;
        }
    }

    // Acceptance, ground-contact preservation, and unmodelled-bump guard.
    let genuine = cur_res.phys.is_finite()
        && cur_res.on_ground == base_on_ground
        && cur_res.obj < base_obj - 1e-4
        && cur_res.phys < start_phys - 0.03
        && cur_res.phys < start_phys * 0.92;
    let bump_safe = start_phys <= 5.0 || cur_res.phys < start_phys * 0.60;
    if !genuine || !bump_safe {
        return false;
    }
    let changed = cur_tape
        .iter()
        .zip(orig_base.iter())
        .any(|(a, b)| (a.steer - b.steer).abs() > 1e-4 || (a.throttle - b.throttle).abs() > 1e-4);
    if !changed {
        return false;
    }
    tape.copy_from_slice(cur_tape);
    true
}

/// Solves a small linear system with partial pivoting; returns `None` if singular or non-finite.
fn solve_linear<const N: usize>(mut a: [[f32; N]; N], mut b: [f32; N]) -> Option<[f32; N]> {
    for col in 0..N {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, r) in a.iter().enumerate().skip(col + 1) {
            let val = r[col].abs();
            if val > best {
                best = val;
                pivot = row;
            }
        }
        if !best.is_finite() || best < 1e-10 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in col + 1..N {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in col + 1..N {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f32; N];
    for col in (0..N).rev() {
        let mut sum = b[col];
        for k in col + 1..N {
            sum -= a[col][k] * x[k];
        }
        let val = sum / a[col][col];
        if !val.is_finite() {
            return None;
        }
        x[col] = val;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_linear_recovers_known_solution() {
        let a = [
            [4.0, 1.0, 0.0, 0.0, 0.5],
            [1.0, 3.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 2.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 2.0, 0.5],
            [0.5, 0.0, 0.0, 0.5, 3.0],
        ];
        let expected = [1.5, -0.5, 2.0, -1.0, 0.75];
        let mut b = [0.0; 5];
        for i in 0..5 {
            for j in 0..5 {
                b[i] += a[i][j] * expected[j];
            }
        }
        let got = solve_linear(a, b).expect("invertible");
        for i in 0..5 {
            assert!((got[i] - expected[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn rot_err_vec_zero_for_identity_and_exact_for_yaw() {
        let q0 = Quat::IDENTITY;
        let m0 = Mat3A::from_quat(q0);
        assert!(rot_err_vec(&m0, Some(q0)).length() < 1e-6);

        let angle = 0.35f32;
        let q1 = Quat::from_rotation_z(angle);
        let err = rot_err_vec(&m0, Some(q1));
        assert!((err.length() - angle).abs() < 1e-5);
        assert!((err.z - angle).abs() < 1e-5);
    }
}
