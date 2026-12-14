//! Multi-interval receding-horizon discrete + continuous LM trajectory refinement.

use std::sync::OnceLock;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::consts::BT_TO_UU;
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState, CarBodyConfig, CarControls,
    CarState, DemoMode, GameMode,
};

use crate::air;
use crate::fast_air::{
    BallClearance, FreeAirCar, ball_can_touch_any_surface, in_free_air_oriented, quantize_axis_byte,
};
use crate::fast_mesh::{FastMeshCar, SoccarStaticWorld, soccar_static_world};
use crate::fast_pads::{FastBoostPads, SOCCAR_NUM_PADS};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};
use crate::fast_roll::{
    BallCacheKey, EXACT_BALL_CLEAR_R, EXACT_BALL_CLEAR_R_SQ, ball_phys_finite,
    ball_slice_wants_deactivation, ball_wants_deactivation, make_ball_arena,
    make_no_pads_soccar_config, tapes_equal_quantized,
};
use crate::hitbox::Hitbox;
use crate::opt::{
    broyden_rank1_flat_f64, clamp_side, lm_predicted_reduction_delta_f64, solve_small,
};
use crate::restore;

/// Maximum ticks in a single eligible update interval.
pub(crate) const MAX_INTERVAL_TICKS: usize = 40;
/// Multi-interval window bounds for discrete switches.
pub(crate) const DISC_MAX_UPDATES: usize = 4;
pub(crate) const DISC_MAX_TICKS: usize = 48;
pub(crate) const DISC_REACH: usize = 6;
pub(crate) const DISC_MOVES: usize = 2;
pub(crate) const BOOST_PER_TICK: f32 = 100.0 / 3.0 / 120.0;
/// Multi-interval window bounds for continuous trajectory LM.
const CONT_MAX_UPDATES: usize = 6;
const CONT_MAX_TICKS: usize = 64;
const CONT_COMPACT_UPDATES: usize = 4;
const CONT_COMPACT_TICKS: usize = 42;
/// Compact horizon bounds for the Pass-0 pure-Rust fast-stepper median (`p50`) polish tier.
const FAST_POLISH_UPDATES: usize = 3;
const FAST_POLISH_TICKS: usize = 34;
/// Minimum distance (UU) to any other active car for single-car trajectory refinement.
pub(crate) const FAR_CAR: f32 = 200.0;
/// Ball proximity radius (UU) below which ball non-regression is strictly verified.
pub(crate) const BALL_GUARD_DIST: f32 = 260.0;
/// Squared car-pad distance threshold (UU^2) with safety margin.
pub(crate) const PAD_SKIP_DIST_SQ: f32 = 360.0 * 360.0;
/// Flip-reset exclusion margin (ticks) around any interval so flip-reset rows stay untouched.
pub(crate) const FLIP_RESET_MARGIN: usize = 20;
/// Maximum single-tick car displacement (UU) on interior ticks (`40 UU/tick = 4800 UU/s`).
pub(crate) const MAX_TICK_STEP: f32 = 40.0;
/// Maximum displacement across an update snap tick before treating the interval as a teleport.
pub(crate) const MAX_UPDATE_STEP: f32 = 80.0;
/// Maximum per-update position error included in a window before truncating the window horizon.
const MAX_WINDOW_POS_ERR: f32 = 30.0;
/// Fast-skip tolerances on `k = 1..=w_valid` (checks `vel` for `k >= 2` to ignore restore shock).
pub(crate) const SKIP_POS_UU: f32 = 0.13;
pub(crate) const SKIP_VEL_TAIL_UUS: f32 = 2.5;
pub(crate) const SKIP_ROT_RAD: f32 = 0.20 * std::f32::consts::PI / 180.0;
pub(crate) const SKIP_ANG_RADS: f32 = 0.08;
/// Private fast-skip tolerances for pure-Rust fast-stepper windows.
const FAST_SKIP_POS_UU: f32 = 0.045;
const FAST_SKIP_VEL_TAIL_UUS: f32 = 0.90;
const FAST_SKIP_ROT_RAD: f32 = 0.09 * std::f32::consts::PI / 180.0;
const FAST_SKIP_ANG_RADS: f32 = 0.035;
/// Lowered `SteerRamp` / `ThrottleRamp` thresholds for pure-Rust fast windows (`!need_pads`).
const FAST_RAMP_POS_UU: f32 = 0.18;
const FAST_RAMP_ROT_RAD: f32 = 0.30 * std::f32::consts::PI / 180.0;
/// Separating compact (`dim <= 4`, 2 iters) vs high-error (`dim <= 8`, 3 iters) windows.
pub(crate) const HIGH_ERR_POS: f32 = 0.45;
pub(crate) const HIGH_ERR_ROT_RAD: f32 = 0.65 * std::f32::consts::PI / 180.0;
pub(crate) const THREE_ITER_POS: f32 = 0.75;
pub(crate) const THREE_ITER_ROT_RAD: f32 = 0.90 * std::f32::consts::PI / 180.0;
/// Mid-interval consistency (`SAME`) thresholds against `frames[b - 1]`.
const SAME_POS_UU: f32 = 0.10;
const SAME_VEL_UUS: f32 = 3.0;
/// Huber knee on each update's 12D weighted residual norm.
pub(crate) const HUBER_KNEE: f32 = 24.0;
/// Finite-difference step.
pub(crate) const FD_STEP: f32 = 0.08;
/// Maximum optimization parameters per window.
pub(crate) const MAX_DIM: usize = 8;
/// Per-update lookahead weights across `k = 1..=CONT_MAX_UPDATES`.
pub(crate) const UPDATE_WEIGHTS: [f32; CONT_MAX_UPDATES] = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50];
/// Minimum improvement required to accept a continuous LM edit.
pub(crate) const MIN_LOSS_GAIN: f32 = 0.05;
pub(crate) const MIN_ERR_GAIN: f32 = 0.02;
pub(crate) const MIN_REL_GAIN: f32 = 0.02;
/// Lowered acceptance gates for the Pass-0 pure-Rust fast-stepper median (`p50`) polish band.
const FAST_MIN_LOSS_GAIN: f32 = 0.008;
const FAST_MIN_ERR_GAIN: f32 = 0.004;
const FAST_MIN_REL_GAIN: f32 = 0.03;
/// Stage 1 discrete probe-screening threshold fraction relative to `best_gain.max(min_gain)`.
const STAGE1_PROBE_GAIN_FRAC: f32 = 0.65;
/// Strict boost tolerance for both continuous LM and Stage 1 discrete boost moves.
pub(crate) const PARETO_BOOST_STRICT: f32 = 1e-4;
/// Minimum improvement required to accept a discrete `boost`/`handbrake` switch move.
pub(crate) const DISC_MIN_GAIN: f32 = 0.18;
/// Minimum improvement required to invent a handbrake pulse when no nearby handbrake is observed.
const DISC_HB_INVENT_MIN_GAIN: f32 = 0.45;
/// Pre-touch post-contact ball residual scales (`2 UU` / `20 UU/s` = 1 unit, capped by Huber).
pub(crate) const BALL_RES_POS: f32 = 0.50;
pub(crate) const BALL_RES_VEL: f32 = 0.05;
const BALL_ERR_POS: f32 = 0.40;
const BALL_ERR_VEL: f32 = 0.04;

/// Summary counters for `REPLICAR_REFINE_LOG`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct TrajRefined {
    pub switches_moved: usize,
    pub windows_checked: usize,
    pub windows_optimized: usize,
    pub intervals_edited: usize,
    pub internals_propagated: usize,
    pub scene_checked: usize,
    pub scene_switches: usize,
    pub scene_edited: usize,
}

pub(crate) fn car_at(frames: &[Frame], row: usize, p: usize) -> Option<&Car> {
    frames.get(row)?.state.cars.get(p)?.as_ref()
}

pub(crate) fn body_finite(car: &Car) -> bool {
    [
        &car.body.position,
        &car.body.velocity,
        &car.body.angular_velocity,
    ]
    .into_iter()
    .all(|a| a.iter().all(|v| v.is_finite()))
        && car.body.rotation.iter().all(|v| v.is_finite())
        && car.boost.is_finite()
}

pub(crate) fn rot_mat(car: &Car) -> Mat3A {
    let q = Quat::from_array(car.body.rotation);
    if q.is_finite() && q.length_squared() > 1e-8 {
        Mat3A::from_quat(q.normalize())
    } else {
        Mat3A::IDENTITY
    }
}

pub(crate) fn rot_error_rad(a: Mat3A, b: Mat3A) -> f32 {
    let d = a * b.transpose();
    ((d.x_axis.x + d.y_axis.y + d.z_axis.z - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos()
}

fn clamped_omega(omega: Vec3A) -> Vec3A {
    let s = omega.length();
    if s > 5.5 { omega * (5.5 / s) } else { omega }
}

#[inline]
pub(crate) fn flags(s: &CarState) -> ([bool; 3], bool, bool) {
    (
        [s.has_jumped, s.has_flipped, s.has_double_jumped],
        s.is_on_ground(),
        s.is_jumping,
    )
}

#[inline]
pub(crate) fn car_flags(car: &Car) -> ([bool; 3], bool, bool) {
    let i = &car.internals;
    (
        [i.has_jumped, i.has_flipped, i.has_double_jumped],
        i.is_on_ground,
        i.is_jumping,
    )
}

pub(crate) fn flip_dir_ok(state: &CarState, target: &Car) -> bool {
    if !state.is_flipping || !target.internals.is_flipping {
        return true;
    }
    let a = Vec3A::new(state.flip_rel_torque.x, state.flip_rel_torque.y, 0.0);
    let tr = target.internals.flip_relative_torque;
    let b = Vec3A::new(tr[0], tr[1], 0.0);
    if a.length_squared() <= 1e-4 || b.length_squared() <= 1e-4 {
        return true;
    }
    let d = a.dot(b);
    d.is_finite() && d >= 0.0
}

fn count_ground_step(prev: &mut bool, cur: bool, takeoffs: &mut usize, landings: &mut usize) {
    if *prev && !cur {
        *takeoffs += 1;
    } else if !*prev && cur {
        *landings += 1;
    }
    *prev = cur;
}

#[inline]
pub(crate) fn ground_transitions(first_ground: bool, states: &[CarState]) -> (usize, usize) {
    let (mut prev, mut t, mut l) = (first_ground, 0usize, 0usize);
    for s in states {
        count_ground_step(&mut prev, s.is_on_ground(), &mut t, &mut l);
    }
    (t, l)
}

pub(crate) fn orig_rows_transitions(
    frames: &[Frame],
    p: usize,
    lo: usize,
    hi: usize,
) -> (usize, usize) {
    let Some(first) = car_at(frames, lo, p) else {
        return (0, 0);
    };
    let (mut prev, mut t, mut l) = (first.internals.is_on_ground, 0usize, 0usize);
    for row in lo + 1..=hi {
        if let Some(c) = car_at(frames, row, p) {
            count_ground_step(&mut prev, c.internals.is_on_ground, &mut t, &mut l);
        }
    }
    (t, l)
}

pub(crate) fn ground_seq_matches(
    frames: &[Frame],
    p: usize,
    a: usize,
    states: &[CarState],
) -> bool {
    states.iter().enumerate().all(|(k, s)| {
        car_at(frames, a + k + 1, p).is_some_and(|c| c.internals.is_on_ground == s.is_on_ground())
    })
}

pub(crate) fn no_boost_pickup(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    let Some(first) = car_at(frames, lo, p) else {
        return false;
    };
    let mut prev = first.boost;
    for row in lo + 1..=hi {
        let Some(c) = car_at(frames, row, p) else {
            return false;
        };
        if c.boost > prev + 0.25 {
            return false;
        }
        prev = c.boost;
    }
    true
}

pub(crate) fn has_flip_reset(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    let hi = hi.min(frames.len().saturating_sub(1));
    (lo + 1..=hi).any(|r| {
        let (Some(a), Some(b)) = (car_at(frames, r - 1, p), car_at(frames, r, p)) else {
            return false;
        };
        let (ai, bi) = (&a.internals, &b.internals);
        !ai.is_on_ground
            && !bi.is_on_ground
            && ((ai.has_jumped && !bi.has_jumped)
                || (ai.has_flipped && !bi.has_flipped)
                || (ai.has_double_jumped && !bi.has_double_jumped))
    })
}

pub(crate) fn update_rows(frames: &[Frame], p: usize) -> Vec<usize> {
    (0..frames.len())
        .filter(|&r| {
            frames[r].updates.car_updated.get(p) == Some(&Some(true))
                && car_at(frames, r, p).is_some()
        })
        .collect()
}

pub(crate) fn min_ball_dist(frames: &[Frame], p: usize, lo: usize, hi: usize) -> f32 {
    frames[lo..=hi]
        .iter()
        .filter_map(|fr| {
            car_at_fr(fr, p).map(|c| {
                (Vec3A::from(fr.state.ball.body.position) - Vec3A::from(c.body.position)).length()
            })
        })
        .fold(f32::INFINITY, f32::min)
}

fn car_at_fr(fr: &Frame, p: usize) -> Option<&Car> {
    fr.state.cars.get(p)?.as_ref()
}

fn ball_state_of(fr: &Frame) -> BallState {
    BallState {
        phys: restore::phys(&fr.state.ball.body),
        tick_count_since_kickoff: fr.state.ball.ticks_since_kickoff,
        ..BallState::default()
    }
}

pub(crate) fn has_own_ball_contact(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    frames[lo..=hi].iter().any(|fr| {
        fr.game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) == p))
    })
}

fn fill_preview_ball_targets(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    end: usize,
    tot: usize,
    out: &mut Vec<BallTarget>,
) {
    out.clear();
    let Some(t_row) = (b + 1..=end).find(|&r| has_own_ball_contact(frames, p, r, r)) else {
        return;
    };
    for (r, fr) in frames.iter().enumerate().take(end + 1).skip(t_row) {
        if fr.updates.ball_ticks_since_update == Some(0)
            && let Some(idx) = r.checked_sub(a + 1)
            && idx < tot
        {
            let body = fr.state.ball.body;
            out.push(BallTarget {
                idx,
                pos: Vec3A::from(body.position),
                vel: Vec3A::from(body.velocity),
                body,
            });
            if out.len() >= 3 {
                break;
            }
        }
    }
}

pub(crate) fn ball_body_error(ball: &BallState, body: &Body) -> f32 {
    let dp = (ball.phys.pos - Vec3A::from(body.position)).length();
    let dv = (ball.phys.vel - Vec3A::from(body.velocity)).length();
    let tot = BALL_ERR_POS * dp + BALL_ERR_VEL * dv;
    if tot.is_finite() { tot } else { f32::INFINITY }
}

pub(crate) fn ball_untouched_ok(cand: &BallState, base: &BallState) -> bool {
    let dp = (cand.phys.pos - base.phys.pos).length();
    let dv = (cand.phys.vel - base.phys.vel).length();
    dp.is_finite() && dv.is_finite() && dp <= 1e-4 && dv <= 1e-3
}

#[inline]
pub(crate) fn comp_errors(state: &CarState, target: &Car) -> (f32, f32, f32, f32) {
    (
        (state.phys.pos - Vec3A::from(target.body.position)).length(),
        (state.phys.vel - Vec3A::from(target.body.velocity)).length(),
        rot_error_rad(state.phys.rot_mat, rot_mat(target)),
        (clamped_omega(state.phys.ang_vel) - Vec3A::from(target.body.angular_velocity)).length(),
    )
}

#[inline]
pub(crate) fn state_error(state: &CarState, target: &Car, boost_weight: f32) -> f32 {
    let (pos, vel, rot, ang) = comp_errors(state, target);
    let boost = if boost_weight > 0.0 {
        boost_weight * (state.boost - target.boost).abs()
    } else {
        0.0
    };
    let total = pos + 0.1 * vel + 30.0 * rot + 3.0 * ang + boost;
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

pub(crate) fn residual_12(
    s: &CarState,
    tp: Vec3A,
    tv: Vec3A,
    tr: Mat3A,
    ta: Vec3A,
) -> Option<[f32; 12]> {
    let dp = (s.phys.pos - tp) * 2.0;
    let dv = (s.phys.vel - tv) * 0.2;
    let dr = air::rotation_vector(s.phys.rot_mat, tr) * (1.0 / 0.008_726_646);
    let dw = (clamped_omega(s.phys.ang_vel) - ta) * 20.0;
    let r = [
        dp.x, dp.y, dp.z, dv.x, dv.y, dv.z, dr.x, dr.y, dr.z, dw.x, dw.y, dw.z,
    ];
    r.iter().all(|v| v.is_finite()).then_some(r)
}

#[inline]
pub(crate) fn huber_scale(norm: f32, knee: f32) -> f32 {
    if !norm.is_finite() || norm <= knee || norm <= 0.0 {
        1.0
    } else {
        (knee * (2.0 * norm - knee)).sqrt() / norm
    }
}

fn interval_eligible(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    if b <= a || b - a > MAX_INTERVAL_TICKS || b >= frames.len() {
        return false;
    }
    let Some(seg) = frames[a].segment else {
        return false;
    };
    let (lo, hi) = (
        a.saturating_sub(FLIP_RESET_MARGIN),
        (b + FLIP_RESET_MARGIN).min(frames.len() - 1),
    );
    if has_flip_reset(frames, p, lo, hi) {
        return false;
    }
    let mut prev_pos: Option<Vec3A> = None;
    for row in a..=b {
        let fr = &frames[row];
        let Some(car) = car_at_fr(fr, p) else {
            return false;
        };
        if fr.segment != Some(seg)
            || (row > a && fr.sim_tick != frames[row - 1].sim_tick + 1)
            || fr.state.car_status.get(p) != Some(&CarStatus::Active)
            || car.internals.is_demoed
            || !body_finite(car)
        {
            return false;
        }
        let pos = Vec3A::from(car.body.position);
        let lim = if row == b {
            MAX_UPDATE_STEP
        } else {
            MAX_TICK_STEP
        };
        let near = fr.state.cars.iter().enumerate().any(|(o, oc)| {
            o != p && oc.is_some_and(|c| (Vec3A::from(c.body.position) - pos).length() < FAR_CAR)
        });
        let other = fr
            .game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) != p));
        if prev_pos.is_some_and(|prev| (pos - prev).length() > lim) || near || other {
            return false;
        }
        prev_pos = Some(pos);
    }
    true
}

pub(crate) const MAX_PADS: usize = 34;

#[derive(Clone, Copy)]
pub(crate) struct PadSpec {
    pub(crate) pos: Vec3A,
    sweep_z: f32,
    rad_sq: f32,
}

pub(crate) fn soccar_pad_specs() -> &'static [PadSpec] {
    static SPECS: OnceLock<Vec<PadSpec>> = OnceLock::new();
    SPECS.get_or_init(|| {
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let arena = Arena::new_with_config(cfg);
        (0..arena.num_boost_pads())
            .map(|i| {
                let pc = arena.get_boost_pad_config(i);
                let (r, sw) = if pc.is_big {
                    (rocketsim::consts::boost_pads::CYL_RAD_BIG + 2.0, 1.0)
                } else {
                    (rocketsim::consts::boost_pads::CYL_RAD_SMALL + 2.0, 5.92)
                };
                PadSpec {
                    pos: pc.pos,
                    sweep_z: pc.pos.z - sw,
                    rad_sq: r * r,
                }
            })
            .collect()
    })
}

pub(crate) fn soccar_pad_positions() -> &'static [Vec3A] {
    static PADS: OnceLock<Vec<Vec3A>> = OnceLock::new();
    PADS.get_or_init(|| soccar_pad_specs().iter().map(|s| s.pos).collect())
}

#[inline]
fn parked_ball() -> BallState {
    let mut b = BallState::default();
    b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
    b
}

#[inline]
fn next_pad_sweep(prev_pos: Vec3A, pos: Vec3A, prev_frame: Option<Vec3A>) -> (Vec3A, Vec3A) {
    let (delta, frame) = (pos - prev_pos, prev_pos + (pos - prev_pos) * 0.5);
    let from = match prev_frame {
        Some(pf) if (frame - pf).length_squared() <= 240.0 * 240.0 => pf,
        _ => frame - delta,
    };
    (from, frame)
}

#[inline]
fn state_touches_active_pad(
    pad_specs: &[PadSpec],
    mut mask: u64,
    from_uu: Vec3A,
    to_uu: Vec3A,
    end_z: f32,
) -> bool {
    if end_z > 172.0 || mask == 0 {
        return false;
    }
    let (sx, sy) = (to_uu.x - from_uu.x, to_uu.y - from_uu.y);
    let len_sq = sx * sx + sy * sy;
    let (z_lo, z_hi) = (from_uu.z.min(to_uu.z) - 98.0, from_uu.z.max(to_uu.z) + 98.0);
    while mask != 0 {
        let spec = pad_specs[mask.trailing_zeros() as usize];
        mask &= mask - 1;
        if spec.sweep_z < z_lo || spec.sweep_z > z_hi {
            continue;
        }
        let t = if len_sq > 1e-12 {
            let proj = (spec.pos.x - from_uu.x) * sx + (spec.pos.y - from_uu.y) * sy;
            (proj / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (dx, dy) = (
            from_uu.x + sx * t - spec.pos.x,
            from_uu.y + sy * t - spec.pos.y,
        );
        if dx * dx + dy * dy < spec.rad_sq {
            return true;
        }
    }
    false
}

#[inline]
fn tape_action_flags(tape: &[Controls]) -> (bool, bool) {
    let (mut cb, mut cj) = (false, false);
    for c in tape {
        (cb, cj) = (cb | c.boost, cj | c.jump);
        if cb && cj {
            break;
        }
    }
    (cb, cj)
}

#[inline]
fn axis_diff(a: f32, b: f32) -> (bool, u8, u8) {
    let (qa, qb) = (quantize_axis_byte(a), quantize_axis_byte(b));
    (a.is_nan() != b.is_nan() || qa != qb, qa, qb)
}

pub(crate) fn probe_has_zero_physics_effect(
    start_car: &CarState,
    cur_rolled: &[CarState],
    cur_tape: &[Controls],
    probe_tape: &[Controls],
    lo: usize,
    hi: usize,
) -> bool {
    let hi = hi
        .min(cur_tape.len())
        .min(probe_tape.len())
        .min(cur_rolled.len());
    if lo >= hi {
        return true;
    }
    let mut flip_started = start_car.flip_time > 0.0
        || start_car.is_flipping
        || start_car.has_flipped
        || cur_rolled[..lo]
            .iter()
            .any(|p| p.is_flipping || p.has_flipped);
    for t in lo..hi {
        let st = if t == 0 {
            start_car
        } else {
            &cur_rolled[t - 1]
        };
        flip_started |= st.is_flipping || st.has_flipped;
        let (a, b) = (&cur_tape[t], &probe_tape[t]);
        if a == b {
            continue;
        }
        if a.jump != b.jump || a.boost != b.boost || a.handbrake != b.handbrake {
            return false;
        }
        let d_thr = axis_diff(a.throttle, b.throttle);
        let d_str = axis_diff(a.steer, b.steer).0;
        let d_pit = axis_diff(a.pitch, b.pitch).0
            || quantize_axis_byte(-a.pitch) != quantize_axis_byte(-b.pitch);
        let (d_yaw, d_rol) = (axis_diff(a.yaw, b.yaw).0, axis_diff(a.roll, b.roll).0);
        if !(d_thr.0 || d_str || d_pit || d_yaw || d_rol) {
            continue;
        }
        let no_w = st.wheels_with_contact().iter().all(Option::is_none)
            && cur_rolled[t]
                .wheels_with_contact()
                .iter()
                .all(Option::is_none);
        if d_thr.0 {
            let (vf, (_, ta, tb)) = (st.phys.vel.dot(st.phys.rot_mat.x_axis), d_thr);
            let gnd_sat = st.is_on_ground()
                && cur_rolled[t].is_on_ground()
                && !a.throttle.is_nan()
                && !b.throttle.is_nan()
                && vf.abs() >= 1420.0
                && ((vf > 0.0 && ta > 135 && tb > 135) || (vf < 0.0 && ta < 121 && tb < 121));
            let air_b = !st.is_on_ground() && no_w && st.is_boosting && st.boost > 0.5;
            if !gnd_sat && !air_b {
                return false;
            }
        }
        let gnd_nj = st.is_on_ground() && !a.jump;
        let pitchlock = !st.is_on_ground()
            && !st.is_flipping
            && (st.has_flipped || flip_started)
            && st.flip_time < rocketsim::consts::car::flip::PITCHLOCK_EXTRA_TIME - 0.01
            && !a.jump;
        if (d_str && !no_w) || (d_pit && !gnd_nj && !pitchlock) || ((d_yaw || d_rol) && !gnd_nj) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
enum PadMode {
    None,
    Fast(FastBoostPads),
    Conservative(Option<Vec3A>),
}

impl PadMode {
    #[inline]
    fn snapped_end_position(&self, pos_bt: Vec3A) -> Option<Vec3A> {
        match self {
            Self::Fast(pads) => pads.snapped_end_position(pos_bt * BT_TO_UU),
            _ => None,
        }
    }
    #[inline]
    fn after_step(
        &mut self,
        state: &mut CarState,
        ba: &mut f32,
        cfg: &FastCfg,
        start_uu: Vec3A,
        mask: u64,
    ) -> (bool, bool) {
        match self {
            Self::None => (false, false),
            Self::Fast(pads) => (
                pads.after_car_step(state, ba, cfg.hb, start_uu).is_some(),
                false,
            ),
            Self::Conservative(prev) => {
                let end = state.phys.pos;
                let (from_uu, to_uu) = next_pad_sweep(start_uu, end, *prev);
                *prev = Some(to_uu);
                (
                    false,
                    state_touches_active_pad(cfg.pads, mask, from_uu, to_uu, end.z),
                )
            }
        }
    }
    #[inline]
    const fn fast_state(&self) -> Option<FastBoostPads> {
        if let Self::Fast(p) = *self {
            Some(p)
        } else {
            None
        }
    }
}

struct RollBallState {
    ball: BallState,
    clr: BallClearance,
    cache_ready: bool,
    used_exact: bool,
}

enum FastLoopOutcome {
    Completed,
    AbortedAtGuard(Option<BallState>),
    Fallback { wants_deactivation: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeMode {
    Fast,
    Bullet,
}

enum FastPathResult {
    Completed {
        ball_end: BallState,
        used_free_air: bool,
    },
    AbortedAtGuard(BallState),
    Fallback,
}

#[derive(Clone, Copy)]
enum RollMode {
    Full([usize; 2]),
    FastOnly,
    BulletOnly,
}

struct RollBufs<'a> {
    car: &'a mut Vec<CarState>,
    ball: Option<&'a mut Vec<BallState>>,
    snaps: Option<&'a mut FastRollSnaps>,
}
impl<'a> RollBufs<'a> {
    fn new(
        car: &'a mut Vec<CarState>,
        ball: Option<&'a mut Vec<BallState>>,
        snaps: Option<&'a mut FastRollSnaps>,
    ) -> Self {
        Self { car, ball, snaps }
    }
}

#[derive(Default)]
struct BulletWindowCache {
    armed: bool,
    base: [[ArenaSnapshot; 2]; 2],
    base_valid: [[bool; 2]; 2],
    prefix: Vec<ArenaSnapshot>,
    prefix_len: usize,
    prefix_tag: (bool, bool, bool),
    ckpt_steps: [usize; 2],
    ckpt_snaps: [ArenaSnapshot; 2],
    ckpt_count: usize,
    ckpt_tag: (bool, bool, bool),
    last_roll_used_bullet: bool,
}

impl BulletWindowCache {
    #[inline]
    fn reset(&mut self, armed: bool) {
        self.armed = armed;
        self.base_valid = [[false; 2]; 2];
        (self.prefix_len, self.ckpt_count) = (0, 0);
    }
    #[inline]
    fn find_ckpt(&self, step: usize, tag: (bool, bool, bool)) -> Option<&ArenaSnapshot> {
        (self.ckpt_count > 0 && self.ckpt_tag == tag)
            .then(|| (0..self.ckpt_count).find(|&i| self.ckpt_steps[i] == step))
            .flatten()
            .map(|i| &self.ckpt_snaps[i])
    }
}

#[derive(Clone, Copy)]
struct FastCfg {
    hb: CarBodyConfig,
    fp: FastPlaneConfig,
    mesh: Option<&'static SoccarStaticWorld>,
    pads: &'static [PadSpec],
    n_pads: usize,
    is_soccar: bool,
    rs_team: rocketsim::Team,
}

impl FastCfg {
    #[inline(always)]
    fn step_one<const PROBE: bool, S: FastCarStepper>(
        &self,
        fast: &mut S,
        pad_mode: &mut PadMode,
        c: &Controls,
        mask: u64,
    ) -> (bool, bool) {
        let start_uu = fast.car_state().phys.pos;
        let snap = if PROBE {
            None
        } else {
            pad_mode.snapped_end_position(fast.world_pos_bt())
        };
        if !fast.step_fast::<PROBE>(self, restore::controls(c), snap) {
            return (false, false);
        }
        if PROBE {
            return (true, false);
        }
        let mut ba = fast.boost_amount();
        let (picked, hit) =
            pad_mode.after_step(fast.car_state_mut(), &mut ba, self, start_uu, mask);
        if picked {
            let b = fast.car_state().boost;
            fast.set_boost_amount(ba);
            fast.car_state_mut().boost = b;
        }
        (true, hit)
    }
}

struct ArenaSlot {
    arena: Arena,
    tick: u64,
    ball_parked: bool,
}
impl ArenaSlot {
    fn new(cfg: ArenaConfig, team: rocketsim::Team, hb: CarBodyConfig, warmup: bool) -> Self {
        let mut arena = Arena::new_with_config(cfg);
        if warmup {
            for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
                arena.step_tick();
            }
        }
        arena.add_car(team, hb);
        let tick = if warmup {
            restore::EXTRA_HIT_WARMUP_TICKS
        } else {
            0
        };
        Self {
            arena,
            tick,
            ball_parked: false,
        }
    }
    #[inline(always)]
    fn step<const P: bool>(&mut self) {
        if P {
            self.arena.step_tick_probe();
        } else {
            self.arena.step_tick();
        }
    }
    fn seed_car_with_ball(
        &mut self,
        mut st: CarState,
        age: Option<u64>,
        ball: Option<BallState>,
        need_pads: bool,
    ) -> u64 {
        let base_tick = self.arena.tick_count();
        self.tick = base_tick;
        st.last_extra_hit_tick = age.and_then(|a| base_tick.checked_sub(a));
        if need_pads {
            self.arena.reset_boost_pad_car_samples();
        }
        self.arena.clear_persistent_manifolds();
        self.arena.reset_car_transient_contacts(0);
        if let Some(b) = ball {
            self.arena.set_ball_state(b);
            if self.ball_parked {
                self.ball_parked = false;
                self.arena.refresh_car_contact_state(0);
            }
        } else if !self.ball_parked {
            self.arena.set_ball_state(parked_ball());
            self.arena.sleep_ball();
            self.ball_parked = true;
        }
        self.arena.seed_car_state(0, st);
        self.arena.refresh_car_sticky_gate(0);
        base_tick
    }
    fn prepare(
        &mut self,
        snap: &FrameSnap,
        snaps: &mut [ArenaSnapshot; 2],
        valid: &mut [bool; 2],
        armed: bool,
        need_pads: bool,
        park_ball: bool,
    ) {
        let s = usize::from(park_ball);
        if armed && valid[s] {
            self.arena.restore_snapshot(&snaps[s]);
            (self.tick, self.ball_parked) = (self.arena.tick_count(), park_ball);
            return;
        }
        let b = (!park_ball).then_some(snap.ball);
        self.seed_car_with_ball(snap.car, snap.extra_hit_age, b, need_pads);
        if need_pads {
            for (idx, &cd) in snap.pads[..snap.n_pads].iter().enumerate() {
                self.arena.set_boost_pad_cooldown_fast(idx, cd);
            }
        }
        if armed {
            self.arena.save_snapshot(&mut snaps[s]);
            valid[s] = true;
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn step_loop<const PROBE: bool, F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        start: usize,
        car_out: &mut Vec<CarState>,
        mut ball_out: Option<&mut Vec<BallState>>,
        l0_stop: Option<usize>,
        mut check_l0: F,
        mut save_ckpt: impl FnMut(usize, &Arena),
    ) -> (BallState, bool) {
        let (orig_hit, mut cur_tick) = (snap.car.last_extra_hit_tick, self.tick);
        for (off, c) in tape[start..].iter().enumerate() {
            let (step, next) = (start + off, start + off + 1);
            self.arena.set_car_controls(0, restore::controls(c));
            self.step::<PROBE>();
            cur_tick += 1;
            let mut st = *self.arena.get_car_state(0);
            st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                st.last_extra_hit_tick,
                cur_tick,
                snap.sim_tick + step as u64 + 1,
                orig_hit,
            );
            car_out.push(st);
            let bs = ball_out.as_deref_mut().map(|bo| {
                let b = *self.arena.get_ball_state();
                bo.push(b);
                b
            });
            save_ckpt(next, &self.arena);
            if l0_stop == Some(next) && !check_l0(car_out, bs.as_ref()) {
                self.tick = cur_tick;
                return (bs.unwrap_or_else(|| *self.arena.get_ball_state()), false);
            }
        }
        self.tick = cur_tick;
        (*self.arena.get_ball_state(), true)
    }
}

#[derive(Default)]
struct BallCache {
    arena: Option<Arena>,
    clean_snap: Option<ArenaSnapshot>,
    key: Option<BallCacheKey>,
    states: Vec<BallState>,
}

impl BallCache {
    /// Ensures 1-car-path ball cache covers `0..=steps`, keeping 1 demoed dummy car (`!ball_only`).
    fn ensure(&mut self, ball: BallState, steps: usize, cfg: &FastCfg) {
        let key = BallCacheKey::from_ball(&ball);
        if self.key == Some(key) {
            self.extend(steps);
            return;
        }
        if let Some(a) = &mut self.arena {
            a.restore_snapshot(self.clean_snap.as_ref().expect("clean"));
        } else {
            let created = make_ball_arena(make_no_pads_soccar_config(), cfg.rs_team, cfg.hb);
            let mut clean = ArenaSnapshot::new();
            created.save_snapshot(&mut clean);
            (self.clean_snap, self.arena) = (Some(clean), Some(created));
        }
        let a = self.arena.as_mut().expect("ball_arena");
        a.set_ball_state(ball);
        self.states.clear();
        self.states.push(*a.get_ball_state());
        self.key = Some(key);
        self.extend(steps);
    }
    #[inline]
    fn extend(&mut self, steps: usize) {
        if self.states.len() <= steps {
            let a = self.arena.as_mut().expect("ball_arena");
            self.states.reserve(steps + 1 - self.states.len());
            while self.states.len() <= steps {
                a.step_tick();
                self.states.push(*a.get_ball_state());
            }
        }
    }
    #[inline]
    fn step_state(
        &mut self,
        ball: BallState,
        step: usize,
        ready: &mut bool,
        cfg: &FastCfg,
    ) -> BallState {
        if !*ready {
            self.ensure(ball, step, cfg);
            *ready = true;
        } else {
            self.extend(step);
        }
        self.states[step]
    }
    #[inline]
    fn cached_slice(&self, ball: &BallState, steps: usize) -> Option<&[BallState]> {
        (self.states.len() > steps && self.key == Some(BallCacheKey::from_ball(ball)))
            .then_some(&self.states)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn is_clear_at(
        &mut self,
        ball: BallState,
        clr: &BallClearance,
        pos: Vec3A,
        step: usize,
        ready: &mut bool,
        used_exact: &mut bool,
        cfg: &FastCfg,
    ) -> bool {
        if ball_wants_deactivation(&ball) {
            return false;
        }
        if clr.is_clear_at(pos, step) {
            return true;
        }
        if !ball_phys_finite(&ball)
            || !pos.is_finite()
            || (step == 0
                && ball.phys.pos.abs().max_element() < 100_000.0
                && (pos - ball.phys.pos).length_squared() <= (EXACT_BALL_CLEAR_R - 1.0).powi(2))
        {
            return false;
        }
        let bs = self.step_state(ball, step, ready, cfg);
        *used_exact = true;
        !ball_wants_deactivation(&bs)
            && (pos - bs.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
    }
}

#[derive(Clone, Copy)]
struct RollMeta {
    steps: usize,
    nb: bool,
    np: bool,
    cb: bool,
    cj: bool,
    l0: Option<usize>,
}
impl RollMeta {
    #[inline]
    fn new(snap: &FrameSnap, tape: &[Controls], nb: bool, bo: bool, l0: Option<usize>) -> Self {
        let ((cb, cj), steps) = (tape_action_flags(tape), tape.len());
        let l0 = l0.filter(|&k| k > 0 && k < steps);
        Self {
            steps,
            nb: nb || bo,
            np: snap.need_pads(cb),
            cb,
            cj,
            l0,
        }
    }
    #[inline]
    fn park_ball(self, snap: &FrameSnap) -> bool {
        !self.nb
            && if self.np && self.cb && snap.car.boost <= 0.0 && !snap.car.is_boosting {
                let mut b = snap.car;
                b.boost = 100.0;
                !ball_can_touch_any_surface(&b, &snap.ball, self.steps, true, self.cj)
            } else {
                !ball_can_touch_any_surface(&snap.car, &snap.ball, self.steps, self.cb, self.cj)
            }
    }
}

#[derive(Clone, Copy)]
struct RollEnv<'a> {
    cfg: &'a FastCfg,
    snap: &'a FrameSnap,
    meta: RollMeta,
}
impl RollEnv<'_> {
    fn clr(self, is_mesh: bool) -> BallClearance {
        let (c, b, m) = (&self.snap.car, &self.snap.ball, self.meta);
        if is_mesh {
            ball_clearance_for_mesh(c, b, m.steps, m.cb, m.cj, m.np)
        } else {
            ball_clearance_for_car(c, b, m.steps, m.cb, m.cj, m.np)
        }
    }
}

enum FastBallCtx<'a> {
    Live {
        ball: &'a mut BallCache,
        rbs: &'a mut RollBallState,
        want_ball0: bool,
        cfg: &'a FastCfg,
    },
    Slice {
        clr: BallClearance,
        exact: Option<&'a [BallState]>,
        l0_ball: Option<&'a BallState>,
    },
}

impl FastBallCtx<'_> {
    #[inline(always)]
    fn clear_at(&mut self, pos: Vec3A, step: usize) -> bool {
        match self {
            Self::Live { ball, rbs, cfg, .. } => ball.is_clear_at(
                rbs.ball,
                &rbs.clr,
                pos,
                step,
                &mut rbs.cache_ready,
                &mut rbs.used_exact,
                cfg,
            ),
            Self::Slice { clr, exact, .. } => {
                clr.is_clear_at(pos, step)
                    || exact.is_some_and(|bs| {
                        !ball_wants_deactivation(&bs[step])
                            && (pos - bs[step].phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
                    })
            }
        }
    }
    fn check_l0<F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &mut self,
        next_step: usize,
        car_out: &[CarState],
        check: &mut F,
    ) -> Option<FastLoopOutcome> {
        match self {
            Self::Live {
                ball,
                rbs,
                want_ball0,
                cfg,
            } => {
                let b0 = (*want_ball0)
                    .then(|| ball.step_state(rbs.ball, next_step, &mut rbs.cache_ready, cfg));
                if rbs.cache_ready && ball_slice_wants_deactivation(&ball.states, next_step) {
                    return Some(FastLoopOutcome::Fallback {
                        wants_deactivation: true,
                    });
                }
                (!check(car_out, b0.as_ref())).then_some(FastLoopOutcome::AbortedAtGuard(b0))
            }
            Self::Slice { l0_ball, .. } => (!check(car_out, *l0_ball))
                .then(|| FastLoopOutcome::AbortedAtGuard(l0_ball.copied())),
        }
    }
    fn set_clr(&mut self, c: BallClearance) {
        match self {
            Self::Live { rbs, .. } => rbs.clr = c,
            Self::Slice { clr, .. } => *clr = c,
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum FastStepOut {
    Done(FastLoopOutcome),
    PromoteMesh(usize, FastMeshCar),
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_fast_tail_core<
    const PROBE: bool,
    S: FastCarStepper,
    F: FnMut(&[CarState], Option<&BallState>) -> bool,
>(
    env: RollEnv<'_>,
    bctx: &mut FastBallCtx<'_>,
    fast: &mut S,
    pad_mode: &mut PadMode,
    tail: &[Controls],
    start_step: usize,
    force_init_clear: bool,
    car_out: &mut Vec<CarState>,
    mut fast_snaps: Option<&mut FastRollSnaps>,
    check_l0: &mut F,
) -> FastStepOut {
    if (start_step > 0 || force_init_clear) && !bctx.clear_at(fast.car_state().phys.pos, start_step)
    {
        return FastStepOut::Done(FastLoopOutcome::Fallback {
            wants_deactivation: false,
        });
    }
    let cfg = env.cfg;
    for (off, c) in tail.iter().enumerate() {
        let prev = *fast;
        let (stepped, pad_hit) =
            cfg.step_one::<PROBE, _>(fast, pad_mode, c, env.snap.check_pad_mask);
        if !stepped {
            return match prev.promote_mesh(fast, cfg) {
                Some(mesh) => FastStepOut::PromoteMesh(start_step + off, mesh),
                None => FastStepOut::Done(FastLoopOutcome::Fallback {
                    wants_deactivation: false,
                }),
            };
        }
        let next = start_step + off + 1;
        if !fast.stay_ok(&cfg.hb) || pad_hit || !bctx.clear_at(fast.car_state().phys.pos, next) {
            return FastStepOut::Done(FastLoopOutcome::Fallback {
                wants_deactivation: S::IS_FREE_AIR && !pad_hit && fast.stay_ok(&cfg.hb),
            });
        }
        car_out.push(*fast.car_state());
        if let Some(fs) = fast_snaps.as_deref_mut() {
            S::snap_vec_mut(fs).push(*fast);
            if !PROBE && let Some(ps) = pad_mode.fast_state() {
                fs.pads.push(ps);
            }
        }
        if env.meta.l0 == Some(next)
            && let Some(out) = bctx.check_l0(next, car_out, check_l0)
        {
            return FastStepOut::Done(out);
        }
    }
    FastStepOut::Done(FastLoopOutcome::Completed)
}

#[allow(clippy::too_many_arguments)]
fn step_fast_with_promo<
    const PROBE: bool,
    S: FastCarStepper,
    F: FnMut(&[CarState], Option<&BallState>) -> bool,
>(
    env: RollEnv<'_>,
    bctx: &mut FastBallCtx<'_>,
    fast: &mut S,
    pad_mode: &mut PadMode,
    tail: &[Controls],
    start_step: usize,
    car_out: &mut Vec<CarState>,
    mut fast_snaps: Option<&mut FastRollSnaps>,
    check_l0: &mut F,
) -> FastLoopOutcome {
    match step_fast_tail_core::<PROBE, S, _>(
        env,
        bctx,
        fast,
        pad_mode,
        tail,
        start_step,
        false,
        car_out,
        fast_snaps.as_deref_mut(),
        check_l0,
    ) {
        FastStepOut::Done(out) => out,
        FastStepOut::PromoteMesh(start, mut mesh) => {
            bctx.set_clr(env.clr(true));
            if let Some(fs) = fast_snaps.as_deref_mut() {
                fs.mesh.clear();
                fs.mesh.reserve(env.meta.steps);
                fs.mesh
                    .extend(fs.plane.drain(..).map(FastMeshCar::new_from_plane));
            }
            match step_fast_tail_core::<PROBE, FastMeshCar, _>(
                env,
                bctx,
                &mut mesh,
                pad_mode,
                &tail[start - start_step..],
                start,
                true,
                car_out,
                fast_snaps,
                check_l0,
            ) {
                FastStepOut::Done(out) => out,
                FastStepOut::PromoteMesh(..) => FastLoopOutcome::Fallback {
                    wants_deactivation: false,
                },
            }
        }
    }
}

#[inline]
fn ball_clearance_for_car(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    cb: bool,
    cj: bool,
    allow_pickup: bool,
) -> BallClearance {
    if allow_pickup && cb && car.boost <= 0.0 && !car.is_boosting {
        let mut b = *car;
        b.boost = 100.0;
        BallClearance::new(&b, ball, steps, true, cj)
    } else {
        BallClearance::new(car, ball, steps, cb, cj)
    }
}

#[inline]
fn ball_clearance_for_mesh(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    cb: bool,
    cj: bool,
    allow_pickup: bool,
) -> BallClearance {
    let clr = ball_clearance_for_car(car, ball, steps, cb, cj, allow_pickup);
    if !matches!(clr, BallClearance::Clear) {
        return clr;
    }
    let (cp, bp, bv) = (car.phys.pos, ball.phys.pos, ball.phys.vel);
    if !cp.is_finite() || !bp.is_finite() || !bv.is_finite() {
        return BallClearance::Unknown;
    }
    let dt = steps as f32 * rocketsim::consts::TICK_TIME;
    let spd = bv.length().min(6000.0);
    let b_disp = (spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt);
    let r = rocketsim::consts::car::MAX_SPEED * dt + b_disp + 235.0;
    if (cp - bp).length_squared() > r * r {
        BallClearance::Clear
    } else {
        BallClearance::Expanding { bp, spd }
    }
}

fn copy_prefix_slice<T: Copy>(dst: &mut Vec<T>, src: &[T], len: usize) -> bool {
    let ok = src.len() >= len;
    if ok {
        dst.extend_from_slice(&src[..len]);
    }
    ok
}

struct FastRollSnaps {
    air: Vec<FreeAirCar>,
    plane: Vec<FastPlaneCar>,
    mesh: Vec<FastMeshCar>,
    pads: Vec<FastBoostPads>,
    pads_checked: bool,
    ball_clear_exact: bool,
}

impl Default for FastRollSnaps {
    fn default() -> Self {
        let c = CONT_MAX_TICKS;
        Self {
            air: Vec::with_capacity(c),
            plane: Vec::with_capacity(c),
            mesh: Vec::with_capacity(c),
            pads: Vec::with_capacity(c),
            pads_checked: false,
            ball_clear_exact: false,
        }
    }
}

impl FastRollSnaps {
    #[inline]
    fn clear(&mut self) {
        self.air.clear();
        self.plane.clear();
        self.mesh.clear();
        self.pads.clear();
        (self.pads_checked, self.ball_clear_exact) = (false, false);
    }
    #[inline]
    fn snap_len(&self) -> usize {
        self.air.len().max(self.plane.len()).max(self.mesh.len())
    }
    fn copy_prefix_from(&mut self, src: &Self, len: usize) {
        self.clear();
        if len == 0
            || !(copy_prefix_slice(&mut self.air, &src.air, len)
                || copy_prefix_slice(&mut self.plane, &src.plane, len)
                || copy_prefix_slice(&mut self.mesh, &src.mesh, len))
        {
            return;
        }
        copy_prefix_slice(&mut self.pads, &src.pads, len);
        self.pads_checked = src.pads_checked && (src.pads.is_empty() || self.pads.len() == len);
        self.ball_clear_exact = src.ball_clear_exact;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixRoll {
    Completed,
    AbortedAtGuard,
    Fallback,
}

#[derive(Clone, Copy)]
struct FrameSnap {
    car: CarState,
    sim_tick: u64,
    extra_hit_age: Option<u64>,
    ball: BallState,
    pads: [f32; MAX_PADS],
    n_pads: usize,
    use_pads: bool,
    check_pad_mask: u64,
    fast_plane_init: Option<FastPlaneCar>,
    fast_mesh_init: Option<FastMeshCar>,
}

impl FrameSnap {
    fn need_pads(&self, can_boost: bool) -> bool {
        self.use_pads && (can_boost || self.car.is_boosting || self.car.boost < 100.0)
    }
}

macro_rules! fast_stepper_accessors {
    ($field:ident) => {
        #[inline(always)]
        fn car_state(&self) -> &CarState {
            &self.state
        }
        #[inline(always)]
        fn car_state_mut(&mut self) -> &mut CarState {
            &mut self.state
        }
        #[inline(always)]
        fn world_pos_bt(&self) -> Vec3A {
            self.world_pos_bt()
        }
        #[inline(always)]
        fn boost_amount(&self) -> f32 {
            self.boost_amount()
        }
        #[inline(always)]
        fn set_boost_amount(&mut self, ba: f32) {
            self.set_boost_amount(ba);
        }
        #[inline(always)]
        fn snap_slice(fs: &FastRollSnaps) -> &[Self] {
            &fs.$field
        }
        #[inline(always)]
        fn snap_vec_mut(fs: &mut FastRollSnaps) -> &mut Vec<Self> {
            &mut fs.$field
        }
    };
}

trait FastCarStepper: Copy {
    const IS_FREE_AIR: bool = false;
    const IS_MESH: bool = false;
    fn car_state(&self) -> &CarState;
    fn car_state_mut(&mut self) -> &mut CarState;
    fn world_pos_bt(&self) -> Vec3A;
    fn boost_amount(&self) -> f32;
    fn set_boost_amount(&mut self, ba: f32);
    fn step_fast<const P: bool>(&mut self, c: &FastCfg, u: CarControls, s: Option<Vec3A>) -> bool;
    fn stay_ok(&self, _hb: &CarBodyConfig) -> bool {
        true
    }
    fn promote_mesh(&self, _after: &Self, _cfg: &FastCfg) -> Option<FastMeshCar> {
        None
    }
    fn snap_slice(fs: &FastRollSnaps) -> &[Self];
    fn snap_vec_mut(fs: &mut FastRollSnaps) -> &mut Vec<Self>;
}

impl FastCarStepper for FreeAirCar {
    const IS_FREE_AIR: bool = true;
    fast_stepper_accessors!(air);
    #[inline(always)]
    fn step_fast<const P: bool>(&mut self, _: &FastCfg, c: CarControls, s: Option<Vec3A>) -> bool {
        if P {
            self.step_tick_probe(c);
        } else {
            self.step_tick_with_snap(c, s);
        }
        true
    }
    #[inline(always)]
    fn stay_ok(&self, hb: &CarBodyConfig) -> bool {
        in_free_air_oriented(self.state.phys.pos, self.state.phys.rot_mat, hb)
    }
}

impl FastCarStepper for FastPlaneCar {
    fast_stepper_accessors!(plane);
    #[inline(always)]
    fn step_fast<const P: bool>(&mut self, f: &FastCfg, c: CarControls, s: Option<Vec3A>) -> bool {
        if P {
            self.step_tick_probe(&f.fp, c)
        } else {
            self.step_tick_with_snap(&f.fp, c, s)
        }
    }
    fn promote_mesh(&self, after: &Self, cfg: &FastCfg) -> Option<FastMeshCar> {
        (cfg.mesh.is_some()
            && cfg.fp.within_plane_margin()
            && !after.plane().contains_pos(after.world_pos_bt() * BT_TO_UU)
            && FastMeshCar::can_start(&self.state))
        .then(|| FastMeshCar::new_from_plane(*self))
    }
}

impl FastCarStepper for FastMeshCar {
    const IS_MESH: bool = true;
    fast_stepper_accessors!(mesh);
    #[inline(always)]
    fn step_fast<const P: bool>(&mut self, f: &FastCfg, c: CarControls, s: Option<Vec3A>) -> bool {
        let w = f.mesh.expect("mesh world");
        if P {
            self.step_tick_probe(&f.fp, w, c)
        } else {
            self.step_tick_with_snap(&f.fp, w, c, s)
        }
    }
}

/// Reusable 1-car arenas, lazy ball cache, pure-Rust fast steppers, and parked ball.
struct TrajArena {
    cfg: FastCfg,
    pads: Option<ArenaSlot>,
    nopads: ArenaSlot,
    ball: BallCache,
    bullet_cache: BulletWindowCache,
}

fn reset_vec<T>(v: &mut Vec<T>, cap: usize) {
    v.clear();
    v.reserve(cap);
}

impl TrajArena {
    fn new(hitbox: Hitbox, team: Team) -> Self {
        let hb = hitbox.config();
        let rs_team = match team {
            Team::Blue => rocketsim::Team::Blue,
            Team::Orange => rocketsim::Team::Orange,
        };
        let pads = soccar_pad_specs();
        let cfg = FastCfg {
            hb,
            fp: FastPlaneConfig::for_config(hb),
            mesh: soccar_static_world(),
            pads,
            n_pads: pads.len().min(MAX_PADS),
            is_soccar: true,
            rs_team,
        };
        Self {
            cfg,
            pads: None,
            nopads: ArenaSlot::new(make_no_pads_soccar_config(), rs_team, hb, true),
            ball: BallCache {
                states: Vec::with_capacity(CONT_MAX_TICKS + 1),
                ..Default::default()
            },
            bullet_cache: BulletWindowCache::default(),
        }
    }
    #[inline]
    fn begin_window(&mut self) {
        self.bullet_cache.reset(true);
    }
    #[inline]
    fn end_window(&mut self) {
        self.bullet_cache.reset(false);
    }
    #[inline]
    fn last_roll_used_bullet(&self) -> bool {
        self.bullet_cache.last_roll_used_bullet
    }
    #[cfg(test)]
    fn ensure_ball_cache(&mut self, ball: BallState, steps: usize) {
        let cfg = self.cfg;
        self.ball.ensure(ball, steps, &cfg);
    }
    fn slot_and_cache(&mut self, np: bool) -> (&mut ArenaSlot, &mut BulletWindowCache) {
        if np && self.pads.is_none() {
            let mut c = ArenaConfig::new(GameMode::Soccar);
            c.mem_weight_mode = ArenaMemWeightMode::Balanced;
            c.mutators.demo_mode = DemoMode::Disabled;
            self.pads = Some(ArenaSlot::new(c, self.cfg.rs_team, self.cfg.hb, true));
        }
        let slot = if np {
            self.pads.as_mut().expect("ensured")
        } else {
            &mut self.nopads
        };
        (slot, &mut self.bullet_cache)
    }
    fn prepare_bullet(&mut self, snap: &FrameSnap, np: bool, park_ball: bool) {
        let (slot, bc) = self.slot_and_cache(np);
        let p = usize::from(np);
        slot.prepare(
            snap,
            &mut bc.base[p],
            &mut bc.base_valid[p],
            bc.armed,
            np,
            park_ball,
        );
    }
    fn snap_from_frame(
        &self,
        frames: &[Frame],
        row: usize,
        end_row: usize,
        p: usize,
    ) -> Option<FrameSnap> {
        let fr = frames.get(row)?;
        let car = restore::car_state(car_at(frames, row, p)?).ok()?;
        let extra_hit_age = car
            .last_extra_hit_tick
            .and_then(|t| fr.sim_tick.checked_sub(t));
        let (ball, hi) = (
            ball_state_of(fr),
            end_row.min(frames.len().saturating_sub(1)),
        );
        let max_dt = (hi.saturating_sub(row)) as f32 / 120.0 + 0.10;
        let avail = (0..self.cfg.n_pads.min(64)).fold(0u64, |acc, i| {
            acc | (u64::from(fr.state.pad_cooldowns.get(i).copied().unwrap_or(0.0) <= max_dt) << i)
        });
        let (mut use_m, mut chk_m) = (0u64, 0u64);
        for r in row..=hi {
            if avail == 0 {
                break;
            }
            let Some(c) = car_at(frames, r, p) else {
                continue;
            };
            let pos = Vec3A::from(c.body.position);
            if pos.z > 700.0 {
                continue;
            }
            let mut m = avail & !use_m;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let d2 = pos.distance_squared(self.cfg.pads[i].pos);
                if d2 < 620.0 * 620.0 {
                    chk_m |= 1u64 << i;
                    use_m |= u64::from(d2 < PAD_SKIP_DIST_SQ) << i;
                }
            }
        }
        let (use_pads, mut pads) = (use_m != 0, [0.0f32; MAX_PADS]);
        if use_pads {
            for (i, s) in pads.iter_mut().take(self.cfg.n_pads).enumerate() {
                *s = fr.state.pad_cooldowns.get(i).copied().unwrap_or(0.0);
            }
        }
        let fp = (self.cfg.fp.within_plane_margin() && FastPlaneCar::can_start(&car))
            .then(|| select_plane_for_pos(car.phys.pos))
            .flatten()
            .map(|pl| FastPlaneCar::new(car, &self.cfg.fp, pl));
        let fm = fp
            .is_none()
            .then(|| {
                self.cfg
                    .mesh
                    .and_then(|w| FastMeshCar::new_refreshed(car, &self.cfg.fp, w))
            })
            .flatten();
        Some(FrameSnap {
            car,
            sim_tick: fr.sim_tick,
            extra_hit_age,
            ball,
            pads,
            n_pads: self.cfg.n_pads,
            use_pads,
            check_pad_mask: if use_pads { chk_m } else { 0 },
            fast_plane_init: fp,
            fast_mesh_init: fm,
        })
    }
    #[inline]
    fn init_roll_pads(&self, snap: &FrameSnap, np: bool) -> Option<PadMode> {
        if !np {
            return Some(PadMode::None);
        }
        if self.cfg.is_soccar && snap.n_pads == SOCCAR_NUM_PADS {
            let tick = self
                .pads
                .as_ref()
                .map_or(restore::EXTRA_HIT_WARMUP_TICKS, |s| s.tick);
            FastBoostPads::new_soccar_from_cooldowns(
                &snap.pads[..SOCCAR_NUM_PADS],
                tick,
                &snap.car,
                self.cfg.hb,
            )
            .map(PadMode::Fast)
        } else {
            Some(PadMode::Conservative(None))
        }
    }
    #[inline]
    fn init_prefix_pads(
        &self,
        snap: &FrameSnap,
        cur: &[CarState],
        snaps: &FastRollSnaps,
        from: usize,
        np: bool,
    ) -> Option<PadMode> {
        if !np {
            return (!snaps
                .pads
                .get(from - 1)
                .is_some_and(FastBoostPads::picked_up_any))
            .then_some(PadMode::None);
        }
        if !snaps.pads_checked {
            return None;
        }
        if self.cfg.is_soccar && snap.n_pads == SOCCAR_NUM_PADS {
            return snaps.pads.get(from - 1).copied().map(PadMode::Fast);
        }
        snaps.pads.is_empty().then(|| {
            let p0 = if from == 1 {
                snap.car.phys.pos
            } else {
                cur[from - 2].phys.pos
            };
            PadMode::Conservative(Some(p0 + (cur[from - 1].phys.pos - p0) * 0.5))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn run_fast_car_path<
        const P: bool,
        S: FastCarStepper,
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    >(
        &mut self,
        env: RollEnv<'_>,
        mut fast: S,
        mut pm: PadMode,
        tape: &[Controls],
        bufs: &mut RollBufs<'_>,
        check_l0: &mut F,
        can_fast_ball: &mut bool,
    ) -> Option<FastPathResult> {
        let (snap, meta, cfg) = (env.snap, env.meta, env.cfg);
        let mut rbs = RollBallState {
            ball: snap.ball,
            clr: env.clr(S::IS_MESH),
            cache_ready: false,
            used_exact: false,
        };
        if !self.ball.is_clear_at(
            snap.ball,
            &rbs.clr,
            fast.car_state().phys.pos,
            0,
            &mut rbs.cache_ready,
            &mut rbs.used_exact,
            cfg,
        ) {
            *can_fast_ball &= !S::IS_FREE_AIR;
            return None;
        }
        reset_vec(bufs.car, meta.steps);
        if let Some(fs) = bufs.snaps.as_deref_mut() {
            reset_vec(S::snap_vec_mut(fs), meta.steps);
            fs.pads.clear();
            if !P && pm.fast_state().is_some() {
                fs.pads.reserve(meta.steps);
            }
        }
        let mut bctx = FastBallCtx::Live {
            ball: &mut self.ball,
            rbs: &mut rbs,
            want_ball0: bufs.ball.is_some(),
            cfg,
        };
        match step_fast_with_promo::<P, S, _>(
            env,
            &mut bctx,
            &mut fast,
            &mut pm,
            tape,
            0,
            bufs.car,
            bufs.snaps.as_deref_mut(),
            check_l0,
        ) {
            FastLoopOutcome::Completed => {
                let b_end = if meta.nb {
                    self.ball
                        .step_state(rbs.ball, meta.steps, &mut rbs.cache_ready, cfg)
                } else {
                    if rbs.used_exact {
                        self.ball.extend(meta.steps);
                    }
                    snap.ball
                };
                if !rbs.cache_ready || !ball_slice_wants_deactivation(&self.ball.states, meta.steps)
                {
                    if let Some(fs) = bufs.snaps.as_deref_mut() {
                        (fs.pads_checked, fs.ball_clear_exact) = (meta.np, rbs.used_exact);
                    }
                    if meta.nb
                        && let Some(bo) = bufs.ball.as_deref_mut()
                    {
                        copy_slice(bo, &self.ball.states[1..1 + meta.steps]);
                    }
                    return Some(FastPathResult::Completed {
                        ball_end: b_end,
                        used_free_air: S::IS_FREE_AIR,
                    });
                }
                *can_fast_ball = false;
            }
            FastLoopOutcome::AbortedAtGuard(b0) => {
                if let Some(fs) = bufs.snaps.as_deref_mut() {
                    fs.clear();
                }
                return Some(FastPathResult::AbortedAtGuard(b0.unwrap_or(snap.ball)));
            }
            FastLoopOutcome::Fallback { wants_deactivation } => {
                *can_fast_ball &= !wants_deactivation;
            }
        }
        if let Some(fs) = bufs.snaps.as_deref_mut() {
            fs.clear();
        }
        None
    }
    /// Tries `FreeAirCar`, `FastPlaneCar` (with seamless mesh promotion), and `FastMeshCar`.
    fn roll_fast_paths_guarded<
        const PROBE: bool,
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    >(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        meta: RollMeta,
        bufs: &mut RollBufs<'_>,
        mut check_l0: F,
    ) -> FastPathResult {
        if PROBE && meta.np {
            return FastPathResult::Fallback;
        }
        let steps = tape.len();
        let mut ok_ball = !ball_wants_deactivation(&snap.ball)
            && (!meta.nb || ball_phys_finite(&snap.ball))
            && self
                .ball
                .cached_slice(&snap.ball, steps)
                .is_none_or(|bs| !ball_slice_wants_deactivation(bs, steps));
        let Some(pad_mode) = ok_ball
            .then(|| {
                if PROBE {
                    Some(PadMode::None)
                } else {
                    self.init_roll_pads(snap, meta.np)
                }
            })
            .flatten()
        else {
            return FastPathResult::Fallback;
        };
        let cfg = self.cfg;
        let env = RollEnv {
            cfg: &cfg,
            snap,
            meta,
        };
        if FreeAirCar::can_start(&snap.car)
            && in_free_air_oriented(snap.car.phys.pos, snap.car.phys.rot_mat, &cfg.hb)
            && let Some(r) = self.run_fast_car_path::<PROBE, _, _>(
                env,
                FreeAirCar::new(snap.car, cfg.hb),
                pad_mode,
                tape,
                bufs,
                &mut check_l0,
                &mut ok_ball,
            )
        {
            return r;
        }
        if ok_ball
            && let Some(fast) = snap.fast_plane_init
            && let Some(r) = self.run_fast_car_path::<PROBE, _, _>(
                env,
                fast,
                pad_mode,
                tape,
                bufs,
                &mut check_l0,
                &mut ok_ball,
            )
        {
            return r;
        }
        if ok_ball
            && snap.fast_plane_init.is_none()
            && cfg.mesh.is_some()
            && let Some(fast) = snap.fast_mesh_init
            && let Some(r) = self.run_fast_car_path::<PROBE, _, _>(
                env,
                fast,
                pad_mode,
                tape,
                bufs,
                &mut check_l0,
                &mut ok_ball,
            )
        {
            return r;
        }
        FastPathResult::Fallback
    }

    fn roll_bullet_auto<const PROBE: bool, F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        meta: RollMeta,
        bufs: &mut RollBufs<'_>,
        check_l0: F,
        ckpts: [usize; 2],
    ) -> (BallState, bool) {
        self.bullet_cache.last_roll_used_bullet = true;
        let (steps, park) = (tape.len(), meta.park_ball(snap));
        self.prepare_bullet(snap, meta.np, park);
        let c0 = if ckpts[0] > 0 && ckpts[0] < steps {
            ckpts[0]
        } else {
            0
        };
        let c1 = if ckpts[1] > c0 && ckpts[1] < steps {
            ckpts[1]
        } else {
            0
        };
        let rec = self.bullet_cache.armed && (c0 != 0 || c1 != 0);
        reset_vec(bufs.car, steps);
        if let Some(bo) = bufs.ball.as_deref_mut() {
            reset_vec(bo, steps);
        }
        let (slot, bc) = self.slot_and_cache(meta.np);
        if rec {
            (bc.ckpt_count, bc.ckpt_tag) = (0, (meta.np, park, PROBE));
        }
        let (cs, csn, cc) = (&mut bc.ckpt_steps, &mut bc.ckpt_snaps, &mut bc.ckpt_count);
        slot.step_loop::<PROBE, _>(
            snap,
            tape,
            0,
            bufs.car,
            bufs.ball.as_deref_mut(),
            meta.l0,
            check_l0,
            |n, a| {
                if rec && (n == c0 || n == c1) && *cc < 2 {
                    a.save_snapshot(&mut csn[*cc]);
                    (cs[*cc], *cc) = (n, *cc + 1);
                }
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn roll_guarded<const PROBE: bool, F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        mut bufs: RollBufs<'_>,
        guard_l0: Option<usize>,
        mode: RollMode,
        mut check_l0: F,
    ) -> (PrefixRoll, BallState, bool) {
        if let Some(fs) = bufs.snaps.as_deref_mut() {
            fs.clear();
        }
        let meta = RollMeta::new(snap, tape, need_ball, bufs.ball.is_some(), guard_l0);
        if !matches!(mode, RollMode::BulletOnly) {
            let r = self.roll_fast_paths_guarded::<PROBE, _>(
                snap,
                tape,
                meta,
                &mut bufs,
                &mut check_l0,
            );
            let clear_b = !PROBE || matches!(mode, RollMode::Full(_));
            if !matches!(r, FastPathResult::Fallback) && clear_b {
                self.bullet_cache.last_roll_used_bullet = false;
            }
            match r {
                FastPathResult::Completed {
                    ball_end,
                    used_free_air,
                } => {
                    return (PrefixRoll::Completed, ball_end, used_free_air);
                }
                FastPathResult::AbortedAtGuard(b0) => {
                    return (PrefixRoll::AbortedAtGuard, b0, false);
                }
                FastPathResult::Fallback if matches!(mode, RollMode::FastOnly) => {
                    return (PrefixRoll::Fallback, snap.ball, false);
                }
                FastPathResult::Fallback => {}
            }
        }
        let ckpts = if let RollMode::Full(c) = mode {
            c
        } else {
            [0, 0]
        };
        let (be, ok) =
            self.roll_bullet_auto::<PROBE, _>(snap, tape, meta, &mut bufs, check_l0, ckpts);
        (
            if ok {
                PrefixRoll::Completed
            } else {
                PrefixRoll::AbortedAtGuard
            },
            be,
            false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn roll_into_probe_base(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car: &mut Vec<CarState>,
        mut ball: Option<&mut Vec<BallState>>,
        snaps: &mut FastRollSnaps,
        ckpts: [usize; 2],
        fast_only: bool,
    ) -> Option<ProbeMode> {
        snaps.clear();
        let meta = RollMeta::new(snap, tape, need_ball, ball.is_some(), None);
        let fbuf = RollBufs::new(car, ball.as_deref_mut(), Some(snaps));
        if !meta.np {
            let r = self.roll_guarded::<true, _>(
                snap,
                tape,
                meta.nb,
                fbuf,
                None,
                RollMode::FastOnly,
                |_, _| true,
            );
            if r.0 == PrefixRoll::Completed {
                self.bullet_cache.last_roll_used_bullet = false;
                return Some(ProbeMode::Fast);
            }
        }
        snaps.clear();
        if fast_only {
            return None;
        }
        let mut b = RollBufs::new(car, ball, None);
        let _ = self.roll_bullet_auto::<true, _>(snap, tape, meta, &mut b, |_, _| true, ckpts);
        Some(ProbeMode::Bullet)
    }
    fn ensure_bullet_prefix<const PROBE: bool>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        prefix_steps: usize,
        need_ball: bool,
    ) {
        let count = prefix_steps.min(tape.len());
        if count == 0 {
            return;
        }
        let meta = RollMeta::new(snap, tape, need_ball, false, None);
        let tag = (meta.np, meta.park_ball(snap), PROBE);
        if self.bullet_cache.prefix_len >= count && self.bullet_cache.prefix_tag == tag {
            return;
        }
        self.prepare_bullet(snap, tag.0, tag.1);
        let (slot, bc) = self.slot_and_cache(tag.0);
        if bc.prefix.len() < count {
            bc.prefix.resize_with(count, ArenaSnapshot::new);
        }
        let mut tick = slot.tick;
        for (step, c) in tape.iter().take(count).enumerate() {
            slot.arena.set_car_controls(0, restore::controls(c));
            slot.step::<PROBE>();
            tick += 1;
            slot.arena.save_snapshot(&mut bc.prefix[step]);
        }
        (slot.tick, bc.prefix_len, bc.prefix_tag) = (tick, count, tag);
    }
    #[allow(clippy::too_many_arguments)]
    fn try_roll_bullet_saved_guarded<
        const PROBE: bool,
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    >(
        &mut self,
        snap: &FrameSnap,
        prefix_car: &[CarState],
        prefix_ball: Option<&[BallState]>,
        tape: &[Controls],
        from: usize,
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        mut ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        mut check_l0: F,
        use_ckpt: bool,
    ) -> (PrefixRoll, BallState) {
        let (bc, steps) = (&self.bullet_cache, tape.len());
        let empty = if use_ckpt {
            bc.ckpt_count == 0
        } else {
            from > bc.prefix_len
        };
        if from == 0
            || empty
            || from > steps
            || from > prefix_car.len()
            || (ball_out.is_some() && prefix_ball.is_none_or(|pb| pb.len() < from))
        {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let meta = RollMeta::new(snap, tape, need_ball, ball_out.is_some(), guard_l0);
        let tag = (meta.np, meta.park_ball(snap), PROBE);
        if meta.np && self.pads.is_none() {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let has_saved = if use_ckpt {
            bc.find_ckpt(from, tag).is_some()
        } else {
            bc.prefix_tag == tag
        };
        if !has_saved {
            return (PrefixRoll::Fallback, snap.ball);
        }
        seed_prefix_out(
            car_out,
            ball_out.as_deref_mut(),
            prefix_car,
            prefix_ball,
            from,
            steps,
        );
        if let Some(l0) = meta.l0
            && l0 <= from
        {
            let l0_b = prefix_ball.map(|pb| &pb[l0 - 1]);
            if !check_l0(&car_out[..l0], l0_b) {
                return (
                    PrefixRoll::AbortedAtGuard,
                    l0_b.copied().unwrap_or(snap.ball),
                );
            }
        }
        let (slot, bc) = self.slot_and_cache(tag.0);
        let saved = if use_ckpt {
            bc.find_ckpt(from, tag).expect("checked")
        } else {
            &bc.prefix[from - 1]
        };
        slot.arena.restore_snapshot(saved);
        (slot.tick, slot.ball_parked) = (slot.arena.tick_count(), tag.1);
        let (be, ok) = slot.step_loop::<PROBE, _>(
            snap,
            tape,
            from,
            car_out,
            ball_out,
            meta.l0,
            check_l0,
            |_, _| {},
        );
        (
            if ok {
                PrefixRoll::Completed
            } else {
                PrefixRoll::AbortedAtGuard
            },
            be,
        )
    }
    fn resume_fast<
        const P: bool,
        S: FastCarStepper,
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    >(
        &self,
        env: RollEnv<'_>,
        pin: &PrefixIn<'_>,
        car_out: &mut Vec<CarState>,
        mut check_l0: F,
    ) -> PrefixRoll {
        if S::IS_MESH && env.cfg.mesh.is_none() {
            return PrefixRoll::Fallback;
        }
        let (snap, meta, from) = (env.snap, env.meta, pin.from);
        let Some(start) = from
            .checked_sub(1)
            .and_then(|i| S::snap_slice(pin.snaps).get(i))
        else {
            return PrefixRoll::Fallback;
        };
        let mut pad_mode = if P {
            PadMode::None
        } else if let Some(pm) = self.init_prefix_pads(snap, pin.cur, pin.snaps, from, meta.np) {
            pm
        } else {
            return PrefixRoll::Fallback;
        };
        let clr = env.clr(S::IS_MESH);
        if pin.snaps.ball_clear_exact && !matches!(clr, BallClearance::Clear) && pin.exact.is_none()
        {
            return PrefixRoll::Fallback;
        }
        let (mut fast, mut bctx) = (
            *start,
            FastBallCtx::Slice {
                clr,
                exact: pin.exact,
                l0_ball: pin.l0_b,
            },
        );
        if !bctx.clear_at(fast.car_state().phys.pos, from) {
            return PrefixRoll::Fallback;
        }
        seed_prefix_out(car_out, None, pin.cur, None, from, meta.steps);
        if let Some(l0) = meta.l0
            && l0 <= from
            && !check_l0(&car_out[..l0], pin.l0_b)
        {
            return PrefixRoll::AbortedAtGuard;
        }
        match step_fast_with_promo::<P, S, _>(
            env,
            &mut bctx,
            &mut fast,
            &mut pad_mode,
            &pin.tape[from..],
            from,
            car_out,
            None,
            &mut check_l0,
        ) {
            FastLoopOutcome::Completed => PrefixRoll::Completed,
            FastLoopOutcome::AbortedAtGuard(_) => PrefixRoll::AbortedAtGuard,
            FastLoopOutcome::Fallback { .. } => PrefixRoll::Fallback,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn try_roll_prefix_guarded<const P: bool, F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &self,
        snap: &FrameSnap,
        cur: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from: usize,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (PrefixRoll, BallState) {
        let (steps, meta) = (
            tape.len(),
            RollMeta::new(snap, tape, false, false, guard_l0),
        );
        if from == 0
            || from > steps
            || from > cur.len()
            || steps > cur.len()
            || (P && meta.np)
            || ball_wants_deactivation(&snap.ball)
        {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let exact = self.ball.cached_slice(&snap.ball, steps);
        if exact.is_some_and(|bs| ball_slice_wants_deactivation(bs, steps))
            || (ball_out.is_some() && (!ball_phys_finite(&snap.ball) || exact.is_none()))
        {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let (l0_b, want_b) = (
            meta.l0.and_then(|l0| exact.map(|bs| &bs[l0])),
            ball_out.is_some(),
        );
        let env = RollEnv {
            cfg: &self.cfg,
            snap,
            meta,
        };
        let pin = PrefixIn {
            cur,
            snaps,
            tape,
            from,
            exact,
            l0_b,
        };
        let res = if snaps.air.len() >= steps {
            self.resume_fast::<P, FreeAirCar, _>(env, &pin, car_out, check_l0)
        } else if snaps.plane.len() >= steps {
            self.resume_fast::<P, FastPlaneCar, _>(env, &pin, car_out, check_l0)
        } else if snaps.mesh.len() >= steps {
            self.resume_fast::<P, FastMeshCar, _>(env, &pin, car_out, check_l0)
        } else {
            PrefixRoll::Fallback
        };
        if res == PrefixRoll::Completed
            && want_b
            && let Some(bs) = exact
        {
            if let Some(bo) = ball_out {
                copy_slice(bo, &bs[1..1 + steps]);
            }
            return (PrefixRoll::Completed, bs[steps]);
        }
        (res, snap.ball)
    }
    fn roll_into(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
    ) -> BallState {
        let (nb, bufs) = (ball_out.is_some(), RollBufs::new(car_out, ball_out, None));
        self.roll_guarded::<false, _>(
            snap,
            tape,
            nb,
            bufs,
            None,
            RollMode::Full([0, 0]),
            |_, _| true,
        )
        .1
    }
    fn try_one_tick_fast<S: FastCarStepper>(
        &self,
        mut fast: S,
        ball: &BallState,
        ctrl: CarControls,
    ) -> Option<CarState> {
        let clr = if S::IS_MESH {
            ball_clearance_for_mesh(fast.car_state(), ball, 1, ctrl.boost, ctrl.jump, false)
        } else {
            BallClearance::new(fast.car_state(), ball, 1, ctrl.boost, ctrl.jump)
        };
        let ok = clr.is_clear_at(fast.car_state().phys.pos, 0)
            && fast.step_fast::<false>(&self.cfg, ctrl, None);
        (ok && fast.stay_ok(&self.cfg.hb) && clr.is_clear_at(fast.car_state().phys.pos, 1))
            .then(|| *fast.car_state())
    }
    fn step_one_tick_fast(
        &self,
        st: CarState,
        ball: &BallState,
        ctrl: CarControls,
    ) -> Option<CarState> {
        if ball_wants_deactivation(ball) {
            return None;
        }
        if FreeAirCar::can_start(&st)
            && in_free_air_oriented(st.phys.pos, st.phys.rot_mat, &self.cfg.hb)
            && let Some(out) = self.try_one_tick_fast(FreeAirCar::new(st, self.cfg.hb), ball, ctrl)
        {
            return Some(out);
        }
        if self.cfg.fp.within_plane_margin()
            && FastPlaneCar::can_start(&st)
            && let Some(pl) = select_plane_for_pos(st.phys.pos)
        {
            return self.try_one_tick_fast(FastPlaneCar::new(st, &self.cfg.fp, pl), ball, ctrl);
        }
        self.cfg
            .mesh
            .and_then(|w| FastMeshCar::new_refreshed(st, &self.cfg.fp, w))
            .and_then(|f| self.try_one_tick_fast(f, ball, ctrl))
    }
    fn post_boundary_internals_ok(
        &mut self,
        frames: &[Frame],
        b: usize,
        p: usize,
        new_b: &CarState,
    ) -> bool {
        let (Some(fr_b), Some(next_fr), Some(car_b), Some(car_next)) = (
            frames.get(b),
            frames.get(b + 1),
            car_at(frames, b, p),
            car_at(frames, b + 1, p),
        ) else {
            return true;
        };
        if next_fr.segment != fr_b.segment
            || next_fr.sim_tick != fr_b.sim_tick + 1
            || fr_b.state.car_status.get(p) != Some(&CarStatus::Active)
            || next_fr.state.car_status.get(p) != Some(&CarStatus::Active)
        {
            return true;
        }
        let (ball, ctrl) = (ball_state_of(fr_b), restore::controls(&car_b.controls));
        let Ok(orig_st) = restore::car_state(car_b) else {
            return false;
        };
        let mut mod_b = *car_b;
        mod_b.internals = crate::convert::car(new_b).internals;
        let Ok(sim_st) = restore::car_state(&mod_b) else {
            return false;
        };
        let pair_ok = |op: &CarState, sp: &CarState| {
            let dp = (sp.phys.pos - op.phys.pos).length();
            let dv = (sp.phys.vel - op.phys.vel).length();
            let dr = rot_error_rad(sp.phys.rot_mat, op.phys.rot_mat);
            flags(sp) == car_flags(car_next)
                && dp.is_finite()
                && dv.is_finite()
                && dr.is_finite()
                && dp <= 1e-4
                && dv <= 1e-3
                && dr <= 1e-4
        };
        if let (Some(op), Some(sp)) = (
            self.step_one_tick_fast(orig_st, &ball, ctrl),
            self.step_one_tick_fast(sim_st, &ball, ctrl),
        ) {
            return pair_ok(&op, &sp);
        }
        let mut step_once = |st: CarState| {
            let age = st
                .last_extra_hit_tick
                .and_then(|t| fr_b.sim_tick.checked_sub(t));
            self.nopads.seed_car_with_ball(st, age, Some(ball), false);
            self.nopads.arena.set_car_controls(0, ctrl);
            self.nopads.arena.step_tick();
            self.nopads.tick += 1;
            (
                *self.nopads.arena.get_car_state(0),
                *self.nopads.arena.get_ball_state(),
            )
        };
        let ((op, ob), (sp, sb)) = (step_once(orig_st), step_once(sim_st));
        pair_ok(&op, &sp) && ball_untouched_ok(&sb, &ob)
    }
}

fn seed_prefix_out(
    car_out: &mut Vec<CarState>,
    ball_out: Option<&mut Vec<BallState>>,
    p_car: &[CarState],
    p_ball: Option<&[BallState]>,
    from: usize,
    steps: usize,
) {
    car_out.clear();
    car_out.reserve(steps);
    car_out.extend_from_slice(&p_car[..from]);
    if let (Some(bo), Some(pb)) = (ball_out, p_ball) {
        bo.clear();
        bo.reserve(steps);
        bo.extend_from_slice(&pb[..from]);
    }
}

struct PrefixIn<'a> {
    cur: &'a [CarState],
    snaps: &'a FastRollSnaps,
    tape: &'a [Controls],
    from: usize,
    exact: Option<&'a [BallState]>,
    l0_b: Option<&'a BallState>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ParamKind {
    Steer,
    SteerRamp,
    Throttle,
    ThrottleRamp,
    AirThrottle,
    Pitch,
    Yaw,
    Roll,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Param {
    pub(crate) kind: ParamKind,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) prior_w: f32,
    pub(crate) first_fd_sign: f32,
    /// Caps `|roll|` below the `0.30` `air_roll` tag threshold when original span had zero roll.
    pub(crate) cap_roll_no_tag: bool,
}

fn param_target_slot(
    param: Param,
    c: &mut Controls,
    gnd: bool,
    jump_edge: bool,
) -> Option<(&mut f32, f32)> {
    match param.kind {
        ParamKind::Steer | ParamKind::SteerRamp if gnd => Some((&mut c.steer, 1.0)),
        ParamKind::Throttle | ParamKind::ThrottleRamp if gnd => Some((&mut c.throttle, 1.0)),
        ParamKind::AirThrottle if !gnd && !c.boost => Some((&mut c.throttle, 1.0)),
        ParamKind::Pitch if !gnd && !jump_edge => Some((&mut c.pitch, 1.0)),
        ParamKind::Yaw if !gnd && !jump_edge => Some((&mut c.yaw, 1.0)),
        ParamKind::Roll if !gnd && !jump_edge => {
            Some((&mut c.roll, if param.cap_roll_no_tag { 0.28 } else { 1.0 }))
        }
        _ => None,
    }
}

pub(crate) fn apply_params_into(
    base_tape: &[Controls],
    params: &[Param],
    u: &[f32; MAX_DIM],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
    out: &mut Vec<Controls>,
) {
    out.clear();
    out.extend_from_slice(base_tape);
    for (j, param) in params.iter().enumerate() {
        let (val, span) = (u[j], param.hi.saturating_sub(param.lo));
        if val == 0.0 || span == 0 {
            continue;
        }
        let inv_span = 1.0 / span as f32;
        let is_ramp = matches!(param.kind, ParamKind::SteerRamp | ParamKind::ThrottleRamp);
        for k in param.lo..param.hi {
            let (gm, jm) = (gnd_mask[k], jump_edge_mask[k]);
            if let Some((slot, lim)) = param_target_slot(*param, &mut out[k], gm, jm) {
                let delta = if is_ramp {
                    val * (2.0 * ((k - param.lo) as f32 + 0.5) * inv_span - 1.0)
                } else {
                    val
                };
                *slot = (*slot + delta).clamp(-lim, lim);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_params(
    l0: usize,
    l1: usize,
    total: usize,
    base_tape: &[Controls],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
    end0_gnd: bool,
    cancel_sign: f32,
    want_air_rot: bool,
    want_air_throttle: bool,
    high_err: bool,
) -> (Vec<Param>, usize) {
    let mut params = Vec::with_capacity(MAX_DIM);
    let interval0_params = build_params_into(
        l0,
        l1,
        total,
        base_tape,
        gnd_mask,
        jump_edge_mask,
        end0_gnd,
        cancel_sign,
        want_air_rot,
        want_air_throttle,
        high_err,
        high_err,
        &mut params,
    );
    (params, interval0_params)
}

#[allow(clippy::too_many_arguments)]
fn build_params_into(
    l0: usize,
    l1: usize,
    total: usize,
    base_tape: &[Controls],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
    end0_gnd: bool,
    cancel_sign: f32,
    want_air_rot: bool,
    want_air_throttle: bool,
    high_err: bool,
    want_ramps: bool,
    params: &mut Vec<Param>,
) -> usize {
    params.clear();
    let count_gnd = |lo: usize, hi: usize| (lo..hi).filter(|&k| gnd_mask[k]).count();
    let count_air = |lo: usize, hi: usize| {
        (lo..hi)
            .filter(|&k| !gnd_mask[k] && !jump_edge_mask[k])
            .count()
    };
    let count_air_nob = |lo: usize, hi: usize| {
        (lo..hi)
            .filter(|&k| !gnd_mask[k] && !base_tape[k].boost)
            .count()
    };
    let push = |params: &mut Vec<Param>, kind, lo, hi, prior_w, first_fd_sign, cap_roll_no_tag| {
        params.push(Param {
            kind,
            lo,
            hi,
            prior_w,
            first_fd_sign,
            cap_roll_no_tag,
        });
    };
    let push_gnd = |params: &mut Vec<Param>, lo: usize, hi: usize, pw: f32| {
        push(params, ParamKind::Steer, lo, hi, pw, 1.0, false);
        push(params, ParamKind::Throttle, lo, hi, pw, 1.0, false);
    };
    let push_air = |params: &mut Vec<Param>, lo: usize, hi: usize, pw: f32, pitch_sign: f32| {
        let zero_r = base_tape[lo..hi].iter().all(|c| c.roll.abs() < 0.05);
        push(params, ParamKind::Pitch, lo, hi, pw, pitch_sign, false);
        push(params, ParamKind::Yaw, lo, hi, pw, 1.0, false);
        push(
            params,
            ParamKind::Roll,
            lo,
            hi,
            if zero_r { 0.50 } else { pw },
            1.0,
            zero_r,
        );
    };

    let (gnd_0, air_0) = (count_gnd(0, l0), count_air(0, l0));
    let pitch_sign = if cancel_sign != 0.0 { cancel_sign } else { 1.0 };
    if gnd_0 >= 2 {
        push_gnd(params, 0, l0, 0.25);
        if want_ramps && gnd_0 >= 6 && air_0 == 0 {
            push(params, ParamKind::SteerRamp, 0, l0, 0.35, 1.0, false);
            push(params, ParamKind::ThrottleRamp, 0, l0, 0.35, 1.0, false);
        }
    }
    if air_0 >= 2 && want_air_rot && params.len() + 3 <= MAX_DIM {
        push_air(params, 0, l0, 0.30, pitch_sign);
    }
    if want_air_throttle && gnd_0 == 0 && count_air_nob(0, l0) >= 2 && params.len() < MAX_DIM {
        push(params, ParamKind::AirThrottle, 0, l0, 0.35, 1.0, false);
    }
    let interval0_params = params.len();
    if interval0_params == 0 {
        return 0;
    }

    if air_0 == 0 {
        if high_err {
            if count_gnd(l0, l1) >= 2 && params.len() + 2 <= MAX_DIM {
                push_gnd(params, l0, l1, 0.30);
            }
            if total > l1 && count_gnd(l1, total) >= 2 && params.len() + 2 <= MAX_DIM {
                push_gnd(params, l1, total, 0.32);
            }
        } else if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            push_gnd(params, l0, total, 0.30);
        }
    } else if gnd_0 == 0 {
        if want_air_rot && count_air(l0, total) >= 2 && params.len() + 3 <= MAX_DIM {
            push_air(params, l0, total, 0.34, 1.0);
        }
        if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            push_gnd(params, l0, total, 0.32);
        }
        if want_air_throttle && count_air_nob(l0, total) >= 2 && params.len() < MAX_DIM {
            push(params, ParamKind::AirThrottle, l0, total, 0.38, 1.0, false);
        }
    } else if end0_gnd {
        if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            push_gnd(params, l0, total, 0.32);
        }
    } else if want_air_rot && count_air(l0, total) >= 2 && params.len() + 3 <= MAX_DIM {
        push_air(params, l0, total, 0.34, 1.0);
    }
    interval0_params
}

#[allow(clippy::too_many_arguments)]
fn broyden_step_zero_mask(
    (seed, cur, probe): (&[Controls], &[Controls], &[Controls]),
    params: &[Param],
    (u_old, u_new): (&[f32; MAX_DIM], &[f32; MAX_DIM]),
    (gnd, jmp): (&[bool], &[bool]),
    start_car: &CarState,
    trial: &[CarState],
    z_phys: u8,
    scratch: &mut Vec<Controls>,
) -> Option<u8> {
    let dim = params.len();
    if dim > MAX_DIM {
        return None;
    }
    let (mut mask, mut active, mut pinned) = (z_phys, [0usize; MAX_DIM], [0usize; MAX_DIM]);
    for (k, &seed_c) in seed.iter().enumerate() {
        let (mut c_old, mut c_new) = (seed_c, seed_c);
        for (j, &pr) in params.iter().enumerate() {
            if k < pr.lo || k >= pr.hi {
                continue;
            }
            let sc = if matches!(pr.kind, ParamKind::SteerRamp | ParamKind::ThrottleRamp) {
                let inv_span = 1.0 / (pr.hi - pr.lo) as f32;
                2.0 * ((k - pr.lo) as f32 + 0.5) * inv_span - 1.0
            } else {
                1.0
            };
            let (Some((so, lim)), Some((sn, _))) = (
                param_target_slot(pr, &mut c_old, gnd[k], jmp[k]),
                param_target_slot(pr, &mut c_new, gnd[k], jmp[k]),
            ) else {
                continue;
            };
            let (uo, un, col_m) = (u_old[j], u_new[j], (mask & (1u8 << j)) != 0);
            let (ro, rn) = (*so + uo * sc, *sn + un * sc);
            if !ro.is_finite() || !rn.is_finite() {
                return None;
            }
            let (side_o, side_n) = (clamp_side(ro, lim), clamp_side(rn, lim));
            if uo != 0.0 {
                *so = ro.clamp(-lim, lim);
            }
            if un != 0.0 {
                *sn = rn.clamp(-lim, lim);
            }
            if !col_m && side_o != side_n {
                return None;
            }
            if un != uo && sc != 0.0 {
                active[j] += 1;
                pinned[j] += usize::from(side_o != 0 && side_o == side_n);
            }
        }
    }
    for j in 0..dim {
        if u_new[j] == u_old[j] || (mask & (1u8 << j)) != 0 {
            continue;
        }
        let mut us = *u_old;
        us[j] = u_new[j];
        if active[j] == 0 || pinned[j] == active[j] || {
            apply_params_into(seed, params, &us, gnd, jmp, scratch);
            tapes_equal_quantized(cur, scratch)
        } {
            mask |= 1u8 << j;
        }
    }
    if (0..dim).any(|j| (mask & (1u8 << j)) != 0 && u_new[j] != u_old[j]) {
        let mut um = *u_new;
        for j in 0..dim {
            if (mask & (1u8 << j)) != 0 {
                um[j] = u_old[j];
            }
        }
        apply_params_into(seed, params, &um, gnd, jmp, scratch);
        if !probe_has_zero_physics_effect(start_car, trial, probe, scratch, 0, probe.len()) {
            return None;
        }
    }
    Some(mask)
}

pub(crate) struct WindowTarget {
    pub(crate) idx: usize,
    pub(crate) car: Car,
    pub(crate) pos: Vec3A,
    pub(crate) vel: Vec3A,
    pub(crate) rot: Mat3A,
    pub(crate) ang: Vec3A,
    pub(crate) flags: ([bool; 3], bool, bool),
    pub(crate) base_boost: f32,
    pub(crate) check_boost: bool,
    pub(crate) weight: f32,
}

pub(crate) struct BallTarget {
    pub(crate) idx: usize,
    pub(crate) pos: Vec3A,
    pub(crate) vel: Vec3A,
    pub(crate) body: Body,
}

fn push_huber_res<const N: usize>(r: [f32; N], w: f32, out: &mut Vec<f32>) {
    let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
    let sc = w * huber_scale(n, HUBER_KNEE);
    out.extend(r.into_iter().map(|v| v * sc));
}

pub(crate) fn eval_window_cont(
    rolled: &[CarState],
    targets: &[WindowTarget],
    ball_rolled: &[BallState],
    ball_targets: &[BallTarget],
    start_gnd: bool,
    orig_tr: (usize, usize),
    res_out: &mut Vec<f32>,
) -> Option<f32> {
    if ground_transitions(start_gnd, rolled) != orig_tr {
        return None;
    }
    res_out.clear();
    let mut err = 0.0f32;
    for t in targets {
        let s = rolled.get(t.idx)?;
        if flags(s) != t.flags
            || !flip_dir_ok(s, &t.car)
            || (s.boost - t.base_boost).abs() > PARETO_BOOST_STRICT
        {
            return None;
        }
        let r12 = residual_12(s, t.pos, t.vel, t.rot, t.ang)?;
        push_huber_res(r12, t.weight, res_out);
        let e = state_error(s, &t.car, 0.0);
        err += t.weight * e.is_finite().then_some(e)?;
    }
    if !ball_targets.is_empty() {
        let bw = 0.70 / (ball_targets.len() as f32).sqrt();
        for bt in ball_targets {
            let bs = ball_rolled.get(bt.idx)?;
            let (dp, dv) = (
                (bs.phys.pos - bt.pos) * BALL_RES_POS,
                (bs.phys.vel - bt.vel) * BALL_RES_VEL,
            );
            let r6 = [dp.x, dp.y, dp.z, dv.x, dv.y, dv.z];
            if !r6.iter().all(|v| v.is_finite()) {
                return None;
            }
            push_huber_res(r6, bw, res_out);
            let be = ball_body_error(bs, &bt.body);
            err += bw * be.is_finite().then_some(be)?;
        }
    }
    err.is_finite().then_some(err)
}

pub(crate) fn eval_window_disc(
    rolled: &[CarState],
    targets: &[WindowTarget],
    start_gnd: bool,
    orig_tr: (usize, usize),
) -> Option<(f32, f32)> {
    if ground_transitions(start_gnd, rolled) != orig_tr {
        return None;
    }
    let (mut err, mut b_sum) = (0.0f32, 0.0f32);
    for t in targets {
        let s = rolled.get(t.idx)?;
        if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
            return None;
        }
        let bw = if t.check_boost {
            b_sum += (s.boost - t.car.boost).abs();
            2.6
        } else {
            0.0
        };
        let e = state_error(s, &t.car, bw);
        err += t.weight * e.is_finite().then_some(e)?;
    }
    (err.is_finite() && b_sum.is_finite()).then_some((err, b_sum))
}

fn piece_lim(b: f32, tiers: &[(f32, f32, f32, f32)], (fm, fa): (f32, f32)) -> f32 {
    for &(hi, mul, add, cap) in tiers {
        if b < hi {
            return (if mul == 1.0 { b + add } else { b * mul + add }).min(cap);
        }
    }
    b * fm + fa
}

fn pareto_end0_core(
    cand: &CarState,
    base: &CarState,
    target: &Car,
    check_boost: bool,
    relax_valley: bool,
    (ps, vs, rs, ans, es, bs): (f32, f32, f32, f32, f32, f32),
    piecewise: bool,
) -> bool {
    let (cp, cv, cr, ca) = comp_errors(cand, target);
    let (bp, bv, br, ba) = comp_errors(base, target);
    let bw = if check_boost { 2.6 } else { 0.0 };
    let (ce, be) = (state_error(cand, target, bw), state_error(base, target, bw));
    let b_ok =
        !check_boost || (cand.boost - target.boost).abs() <= (base.boost - target.boost).abs() + bs;
    let add = |v: f32, s: f32| if s == 0.0 { v } else { v + s };
    if !relax_valley {
        let rl = if br < 0.02_f32.to_radians() {
            0.0005_f32
        } else {
            0.025_f32
        }
        .to_radians();
        let al = if ba < 0.02 {
            ba * 1.02 + 0.0001
        } else {
            ba * 1.05 + 0.010
        };
        return ce.is_finite()
            && b_ok
            && cp <= add(bp * 1.02 + 0.004, ps)
            && cv <= add(bv + if bv < 1.0 { 0.08 } else { 0.25 }, vs)
            && cr <= add(br + rl, rs)
            && ca <= add(al, ans)
            && ce <= add(be + 0.008, es);
    }
    if !piecewise {
        return ce.is_finite()
            && b_ok
            && cp <= bp * 1.08 + 0.040 + ps
            && cv <= bv * 1.08 + 0.80 + vs
            && cr <= br * 1.15 + 0.06_f32.to_radians() + rs
            && ca <= ba * 1.15 + 0.08 + ans
            && ce <= be * 1.12 + 0.08 + es;
    }
    let p_ok = cp
        <= piece_lim(
            bp,
            &[
                (0.015, 1.0, 0.008, 0.018),
                (0.070, 1.08, 0.010, 0.080),
                (0.110, 1.03, 0.005, f32::INFINITY),
                (0.160, 1.08, 0.010, 0.175),
                (0.300, 1.03, 0.006, f32::INFINITY),
            ],
            (1.08, 0.040),
        );
    let v_ok = cv
        <= piece_lim(
            bv,
            &[
                (0.25, 1.0, 0.08, 0.32),
                (0.60, 1.0, 0.02, f32::INFINITY),
                (1.20, 1.0, 0.08, f32::INFINITY),
                (4.50, 1.08, 0.45, 4.80),
                (8.50, 1.03, 0.25, f32::INFINITY),
            ],
            (1.08, 0.80),
        );
    let r_ok = cr
        <= piece_lim(
            br,
            &[
                (
                    0.001_f32.to_radians(),
                    1.0,
                    0.0005_f32.to_radians(),
                    f32::INFINITY,
                ),
                (
                    0.15_f32.to_radians(),
                    1.15,
                    0.025_f32.to_radians(),
                    0.17_f32.to_radians(),
                ),
                (
                    0.28_f32.to_radians(),
                    1.03,
                    0.015_f32.to_radians(),
                    f32::INFINITY,
                ),
            ],
            (1.08, 0.06_f32.to_radians()),
        );
    let a_ok = ca
        <= piece_lim(
            ba,
            &[
                (0.0022, 1.05, 0.0004, 0.0026),
                (0.008, 1.02, 0.0002, f32::INFINITY),
                (1.0, 1.15, 0.035, 1.15),
                (1.7, 1.03, 0.02, f32::INFINITY),
            ],
            (1.08, 0.08),
        );
    ce.is_finite() && b_ok && p_ok && v_ok && r_ok && a_ok && ce <= be * 1.12 + 0.08
}

pub(crate) fn pareto_end0_ok(
    cand: &CarState,
    base: &CarState,
    target: &Car,
    check_boost: bool,
    relax_valley: bool,
) -> bool {
    let slack = (0.0, 0.0, 0.0, 0.0, 0.0, PARETO_BOOST_STRICT);
    pareto_end0_core(cand, base, target, check_boost, relax_valley, slack, true)
}

fn pareto_end0_probe_ok(
    cand: &CarState,
    base: &CarState,
    target: &Car,
    check_boost: bool,
    relax_valley: bool,
) -> bool {
    let slack = (
        0.06,
        1.5,
        0.08 * std::f32::consts::PI / 180.0,
        0.04,
        0.15,
        0.01,
    );
    pareto_end0_core(cand, base, target, check_boost, relax_valley, slack, false)
}

fn has_nearby_handbrake(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    let Some(anchor) = frames.get(a) else {
        return false;
    };
    let lo = a.saturating_sub(DISC_REACH);
    let hi = b.saturating_add(DISC_REACH).min(frames.len() - 1);
    (lo..=hi).any(|r| {
        frames[r].segment == anchor.segment
            && car_at(frames, r, p)
                .is_some_and(|c| c.controls.handbrake || c.internals.handbrake_value > 0.01)
    })
}

#[derive(Clone, Copy, Default, Debug)]
struct HbPulseSignals {
    start_gnd: bool,
    end0_gnd: bool,
    hb_active: bool,
    hb_near: bool,
    lat_speed0: f32,
    lat_vel_err: f32,
    rot_err0: f32,
    ang_err0: f32,
}

impl HbPulseSignals {
    fn has_hb_evidence(self) -> bool {
        self.hb_active || self.hb_near
    }
    fn has_unobserved_slip_evidence(self) -> bool {
        self.lat_speed0 > 180.0
            || (self.lat_vel_err > 25.0
                && (self.rot_err0 > 1.2_f32.to_radians() || self.ang_err0 > 0.35))
    }
    fn may_search(self) -> bool {
        self.start_gnd
            && self.end0_gnd
            && (self.has_hb_evidence() || self.has_unobserved_slip_evidence())
    }
    fn allow_pulse(self, cur_cost: f32) -> bool {
        self.start_gnd
            && self.end0_gnd
            && if self.has_hb_evidence() {
                self.hb_active || cur_cost > 0.45
            } else {
                cur_cost > 0.85 && self.has_unobserved_slip_evidence()
            }
    }
    fn pulse_min_gain(self) -> f32 {
        if self.has_hb_evidence() {
            DISC_MIN_GAIN
        } else {
            DISC_HB_INVENT_MIN_GAIN
        }
    }
    fn relax_pareto_valley(self, is_boost: bool) -> bool {
        !is_boost && self.has_hb_evidence()
    }
}

pub(crate) fn internals_shifted(old: &Car, ns: &CarState) -> bool {
    let o = &old.internals;
    (ns.handbrake_val - o.handbrake_value).abs() > 1e-3
        || (ns.boosting_time - o.boosting_time).abs() > 1e-3
        || (ns.supersonic_grace_timer - o.supersonic_grace_timer).abs() > 1e-3
        || (ns.air_time - o.air_time).abs() > 1e-3
        || ns.is_supersonic != o.is_supersonic
        || ns.is_boosting != o.is_boosting
        || ns.wheels_with_contact().map(|w| w.is_some()) != o.wheels_with_contact
}

pub(crate) fn interval_moved(new_s: &[CarState], orig_s: &[CarState], tape: &[Controls]) -> bool {
    if new_s
        .iter()
        .zip(orig_s)
        .any(|(n, o)| !n.is_on_ground() || !o.is_on_ground())
    {
        return true;
    }
    let (pt, vt, rt, at) = if tape.iter().any(|c| c.boost) {
        (2e-4_f32, 5e-3_f32, 0.035_f32.to_radians(), 2e-3_f32)
    } else {
        (2e-3_f32, 0.06_f32, 0.045_f32.to_radians(), 5e-3_f32)
    };
    let (psq, vsq, asq) = (pt * pt, vt * vt, at * at);
    new_s.iter().zip(orig_s).any(|(n, o)| {
        (n.phys.pos - o.phys.pos).length_squared() > psq
            || (n.phys.vel - o.phys.vel).length_squared() > vsq
            || rot_error_rad(n.phys.rot_mat, o.phys.rot_mat) > rt
            || (n.phys.ang_vel - o.phys.ang_vel).length_squared() > asq
            || (n.boost - o.boost).abs() > 1e-3
            || (n.handbrake_val - o.handbrake_val).abs() > 1e-3
            || (n.boosting_time - o.boosting_time).abs() > 1e-3
            || n.is_supersonic != o.is_supersonic
            || n.is_boosting != o.is_boosting
            || flags(n) != flags(o)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_interval_rows(
    frames: &mut [Frame],
    p: usize,
    a: usize,
    b: usize,
    states: &[CarState],
    target: &Car,
    write_b_int: bool,
    write_mid_b: bool,
) {
    for (step, state) in states.iter().enumerate().take(b - a) {
        let new = crate::convert::car(state);
        let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) else {
            continue;
        };
        if a + step + 1 == b {
            if write_b_int {
                car.internals = new.internals;
            }
            car.body = target.body;
        } else {
            (car.internals, car.body) = (new.internals, new.body);
            if write_mid_b {
                car.boost = new.boost;
            }
        }
    }
}

pub(crate) fn span_has_wall(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    (lo..=hi).any(|r| {
        car_at(frames, r, p).is_some_and(|c| c.internals.is_on_ground && rot_mat(c).z_axis.z < 0.75)
    })
}

#[allow(clippy::too_many_arguments)]
fn propagate_interval(
    frames: &mut [Frame],
    arena: &mut TrajArena,
    p: usize,
    a: usize,
    b: usize,
    next_elig: bool,
    tape_buf: &mut Vec<Controls>,
    roll_buf: &mut Vec<CarState>,
) -> Option<bool> {
    let l0 = b - a;
    tape_buf.clear();
    for r in a..b {
        tape_buf.push(car_at(frames, r, p)?.controls);
    }
    let (sc, tb) = (*car_at(frames, a, p)?, *car_at(frames, b, p)?);
    let snap = arena.snap_from_frame(frames, a, b, p)?;
    arena.roll_into(&snap, tape_buf, roll_buf, None);
    if tape_buf.len() != l0 || !interval_same_ok(frames, p, b, roll_buf) {
        return None;
    }
    let (end0, otr) = (
        *roll_buf.get(l0 - 1)?,
        orig_rows_transitions(frames, p, a, b),
    );
    if flags(&end0) != car_flags(&tb)
        || !flip_dir_ok(&end0, &tb)
        || ground_transitions(sc.internals.is_on_ground, roll_buf) != otr
    {
        return None;
    }
    let shifted = internals_shifted(&tb, &end0);
    let safe_b = next_elig || arena.post_boundary_internals_ok(frames, b, p, &end0);
    write_interval_rows(frames, p, a, b, roll_buf, &tb, safe_b, false);
    Some(shifted && safe_b)
}

pub(crate) fn interval_same_ok(frames: &[Frame], p: usize, b: usize, rolled0: &[CarState]) -> bool {
    let l0 = rolled0.len();
    if l0 < 2 {
        return true;
    }
    let Some(pr) = car_at(frames, b - 1, p) else {
        return false;
    };
    let sp = &rolled0[l0 - 2];
    let (dp, dv) = (
        (sp.phys.pos - Vec3A::from(pr.body.position)).length(),
        (sp.phys.vel - Vec3A::from(pr.body.velocity)).length(),
    );
    dp.is_finite()
        && dv.is_finite()
        && dp < SAME_POS_UU
        && dv < SAME_VEL_UUS
        && flags(sp) == car_flags(pr)
}

#[inline]
fn copy_slice<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

fn ball0_ok(ref_b0: Option<BallState>, b0: Option<&BallState>) -> bool {
    ref_b0.is_none_or(|rb| b0.is_some_and(|bs| ball_untouched_ok(bs, &rb)))
}

fn ground_window_ok(
    frames: &[Frame],
    p: usize,
    a: usize,
    start_gnd: bool,
    orig_tr0: (usize, usize),
    strict_wall: bool,
    car0: &[CarState],
) -> bool {
    ground_transitions(start_gnd, car0) == orig_tr0
        && (!strict_wall || ground_seq_matches(frames, p, a, car0))
}

#[allow(clippy::too_many_arguments)]
fn ball_window_ok(
    frames: &[Frame],
    cb: bool,
    l0: usize,
    has_touch: bool,
    end_tick: usize,
    tb: &[BallState],
    ball_end: &BallState,
    ref_ball: &[BallState],
    end_idx: usize,
    tol: f32,
    pre_be: Option<f32>,
) -> bool {
    if !cb {
        return true;
    }
    if !ball_untouched_ok(&tb[l0 - 1], &ref_ball[l0 - 1]) {
        return false;
    }
    if !has_touch {
        return ball_untouched_ok(ball_end, &ref_ball[end_idx]);
    }
    let body = &frames[end_tick].state.ball.body;
    let be = pre_be.unwrap_or_else(|| ball_body_error(&ref_ball[end_idx], body));
    let ce = ball_body_error(ball_end, body);
    ce.is_finite() && ce <= be + tol
}

fn loss_of(params: &[Param], u: &[f32; MAX_DIM], r: &[f32]) -> f32 {
    let reg: f32 = params
        .iter()
        .enumerate()
        .map(|(j, pr)| pr.prior_w * pr.prior_w * u[j] * u[j])
        .sum();
    r.iter().map(|x| x * x).sum::<f32>() + reg
}

#[allow(clippy::too_many_arguments)]
fn scan_window_errors(
    frames: &[Frame],
    p: usize,
    a: usize,
    updates: &[usize],
    rolled: &[CarState],
    ball_rolled: &[BallState],
    ball_targets: &[BallTarget],
    errs_out: &mut [(f32, f32, f32, f32); CONT_MAX_UPDATES],
) -> (f32, f32, f32, f32, bool) {
    let (mut mp, mut mvt, mut mr, mut ma) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (k_off, &tk) in updates.iter().enumerate() {
        let e = comp_errors(
            &rolled[tk - a - 1],
            car_at(frames, tk, p).expect("eligible"),
        );
        errs_out[k_off] = e;
        (mp, mr, ma) = (mp.max(e.0), mr.max(e.2), ma.max(e.3));
        if k_off >= 1 {
            mvt = mvt.max(e.1);
        }
    }
    let bw = !ball_targets.is_empty()
        && ball_targets
            .iter()
            .any(|bt| ball_body_error(&ball_rolled[bt.idx], &bt.body) > 0.5);
    (mp, mvt, mr, ma, bw)
}

fn fill_window_targets(
    frames: &[Frame],
    p: usize,
    a: usize,
    updates: &[usize],
    rolled: &[CarState],
    errs: Option<&[(f32, f32, f32, f32)]>,
    out: &mut Vec<WindowTarget>,
) -> bool {
    let w_norm = UPDATE_WEIGHTS[..updates.len()]
        .iter()
        .map(|w| w * w)
        .sum::<f32>()
        .sqrt()
        .max(1e-6);
    out.clear();
    let mut worthy = errs.is_none();
    for (k_off, &tk) in updates.iter().enumerate() {
        let idx = tk - a - 1;
        let (tc, st) = (*car_at(frames, tk, p).expect("eligible"), &rolled[idx]);
        let check_boost = errs.is_some()
            && no_boost_pickup(frames, p, a, tk)
            && (st.boost - tc.boost).abs() < 4.0;
        if let Some(errs) = errs {
            let (pe, ve, re, ae) = errs[k_off];
            worthy |= pe >= SKIP_POS_UU
                || (k_off >= 1 && ve >= SKIP_VEL_TAIL_UUS)
                || re >= SKIP_ROT_RAD
                || ae >= SKIP_ANG_RADS
                || (check_boost && (st.boost - tc.boost).abs() > 0.25);
        }
        out.push(WindowTarget {
            idx,
            car: tc,
            pos: Vec3A::from(tc.body.position),
            vel: Vec3A::from(tc.body.velocity),
            rot: rot_mat(&tc),
            ang: Vec3A::from(tc.body.angular_velocity),
            flags: car_flags(&tc),
            base_boost: st.boost,
            check_boost,
            weight: UPDATE_WEIGHTS[k_off] / w_norm,
        });
    }
    worthy
}

struct EditMasks {
    pass0_ctrl: Vec<Vec<bool>>,
    pass2_car: Vec<Vec<bool>>,
    scene_car: Vec<Vec<bool>>,
    scene_ball: Vec<bool>,
    pass2_any: Vec<bool>,
}
impl EditMasks {
    fn new(n: usize, pl: usize) -> Self {
        let mk = || vec![vec![false; n]; pl];
        Self {
            pass0_ctrl: mk(),
            pass2_car: mk(),
            scene_car: mk(),
            scene_ball: vec![false; n],
            pass2_any: vec![false; n],
        }
    }
    fn clean_window(&self, p: usize, a: usize, em: usize, pu: usize, u2: usize) -> bool {
        let any = |s: &[bool]| s.iter().any(|&e| e);
        !any(&self.scene_car[p][a..=em])
            && !any(&self.scene_ball[a..=em])
            && !any(&self.pass0_ctrl[p][pu..u2])
    }
    fn mark(&mut self, pass2: bool, p: usize, lo: usize, hi: usize) {
        if pass2 {
            self.pass2_car[p][lo..=hi].fill(true);
            self.pass2_any[lo..=hi].fill(true);
        } else {
            self.pass0_ctrl[p][lo..hi].fill(true);
        }
    }
}

#[derive(Default)]
struct RollPools {
    base_buf: Vec<CarState>,
    base_ball_buf: Vec<BallState>,
    base_rolled: Vec<CarState>,
    base_ball_rolled: Vec<BallState>,
    trial_buf: Vec<CarState>,
    trial_ball_buf: Vec<BallState>,
    cur_rolled: Vec<CarState>,
    seed_rolled: Vec<CarState>,
    cont_rolled0: Vec<CarState>,
    probe_rolled: Vec<CarState>,
    probe_ball: Vec<BallState>,
    base_snaps: FastRollSnaps,
    cur_snaps: FastRollSnaps,
    trial_snaps: FastRollSnaps,
    probe_snaps: FastRollSnaps,
    full_tape: Vec<Controls>,
}
impl RollPools {
    fn roll_base(
        &mut self,
        arena: &mut TrajArena,
        snap: &FrameSnap,
        len: usize,
        cb: bool,
        ck: [usize; 2],
    ) -> bool {
        self.base_snaps.clear();
        let b = cb.then_some(&mut self.base_ball_buf);
        let bufs = RollBufs::new(&mut self.base_buf, b, Some(&mut self.base_snaps));
        let _ = arena.roll_guarded::<false, _>(
            snap,
            &self.full_tape[..len],
            cb,
            bufs,
            None,
            RollMode::Full(ck),
            |_, _| true,
        );
        arena.last_roll_used_bullet()
    }
    fn copy_base_rolled(&mut self, total: usize, cb: bool) {
        copy_slice(&mut self.base_rolled, &self.base_buf[..total]);
        self.base_ball_rolled.clear();
        if cb {
            self.base_ball_rolled
                .extend_from_slice(&self.base_ball_buf[..total]);
        }
    }
    fn roll_cand<const P: bool, F: FnMut(&[CarState], Option<&BallState>) -> bool>(
        &mut self,
        arena: &mut TrajArena,
        snap: &FrameSnap,
        tape: &[Controls],
        (from, cb, stop, [uc, pfx, bul, ckpt, fast, sn]): (usize, bool, Option<usize>, [bool; 6]),
        ensure: Option<(&[Controls], &mut bool)>,
        mut guard: F,
    ) -> (PrefixRoll, BallState, bool) {
        if from > 0 {
            let (rc, rb, rs) = match (P, uc) {
                (true, _) => (
                    &self.probe_rolled,
                    cb.then(|| &self.probe_ball[..]),
                    &self.probe_snaps,
                ),
                (false, true) => (
                    &self.cur_rolled,
                    cb.then(|| &self.base_ball_rolled[..self.cur_rolled.len()]),
                    &self.cur_snaps,
                ),
                (false, false) => (
                    &self.base_rolled,
                    cb.then(|| &self.base_ball_rolled[..]),
                    &self.base_snaps,
                ),
            };
            let tried_fast_pfx = pfx && rs.snap_len() >= tape.len();
            let (mut r, mut be) = if tried_fast_pfx {
                let tb = cb.then_some(&mut self.trial_ball_buf);
                arena.try_roll_prefix_guarded::<P, _>(
                    snap,
                    rc,
                    rs,
                    tape,
                    from,
                    &mut self.trial_buf,
                    tb,
                    stop,
                    &mut guard,
                )
            } else {
                (PrefixRoll::Fallback, snap.ball)
            };
            if r == PrefixRoll::Fallback && P && fast && tried_fast_pfx {
                return (PrefixRoll::Fallback, snap.ball, false);
            }
            if r == PrefixRoll::Fallback && bul {
                if let Some((pt, tried)) = ensure
                    && !*tried
                    && !ckpt
                    && let Some(l) = stop
                    && l > 1
                {
                    *tried = true;
                    arena.ensure_bullet_prefix::<P>(snap, pt, l - 1, cb);
                }
                let tb = cb.then_some(&mut self.trial_ball_buf);
                (r, be) = arena.try_roll_bullet_saved_guarded::<P, _>(
                    snap,
                    rc,
                    rb,
                    tape,
                    from,
                    cb,
                    &mut self.trial_buf,
                    tb,
                    stop,
                    &mut guard,
                    ckpt,
                );
            }
            if r != PrefixRoll::Fallback {
                return (r, be, false);
            }
        }
        let rm = match (P, fast) {
            (_, true) => RollMode::FastOnly,
            (true, false) => RollMode::BulletOnly,
            (false, false) => RollMode::Full([0, 0]),
        };
        let bufs = RollBufs::new(
            &mut self.trial_buf,
            cb.then_some(&mut self.trial_ball_buf),
            sn.then_some(&mut self.trial_snaps),
        );
        let r = arena.roll_guarded::<P, _>(snap, tape, cb, bufs, stop, rm, guard);
        (r.0, r.1, !P && arena.last_roll_used_bullet())
    }
}

#[derive(Default)]
struct LmBufs {
    targets: Vec<WindowTarget>,
    ball_targets: Vec<BallTarget>,
    params: Vec<Param>,
    jac: Vec<f32>,
    res: Vec<f32>,
    probe_res: Vec<f32>,
    trial_res: Vec<f32>,
    seed_tape: Vec<Controls>,
    cur_tape: Vec<Controls>,
    cont_tape: Vec<Controls>,
    probe_tape: Vec<Controls>,
    broyden_scratch: Vec<Controls>,
}

struct TrajScratch {
    roll: RollPools,
    lm: LmBufs,
    cand_tape: Vec<Controls>,
    masks: EditMasks,
    done: TrajRefined,
}
impl TrajScratch {
    fn new(n: usize, pl: usize) -> Self {
        Self {
            roll: RollPools::default(),
            lm: LmBufs::default(),
            cand_tape: Vec::new(),
            masks: EditMasks::new(n, pl),
            done: TrajRefined::default(),
        }
    }
}

/// Runs unified multi-interval open-loop trajectory refinement across all players in `frames`.
pub(crate) fn refine_trajectories(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    teams: &[Team],
) -> TrajRefined {
    if hitboxes.is_empty() || hitboxes.len() != teams.len() || frames.len() < 16 {
        return TrajRefined::default();
    }
    let n_passes = if std::env::var_os("REPLICAR_NO_TRAJ_PASS2").is_some() {
        1
    } else {
        2
    };
    let (players, mut s) = (
        hitboxes.len(),
        TrajScratch::new(frames.len(), hitboxes.len()),
    );
    let updates: Vec<Vec<usize>> = (0..players).map(|p| update_rows(frames, p)).collect();
    let elig: Vec<Vec<bool>> = (0..players)
        .map(|p| {
            let (u, n) = (&updates[p], updates[p].len());
            (0..if n < 3 { 0 } else { n - 1 })
                .map(|i| interval_eligible(frames, p, u[i], u[i + 1]))
                .collect()
        })
        .collect();
    let mut arenas: Vec<Option<TrajArena>> = (0..players)
        .map(|p| (updates[p].len() >= 3).then(|| TrajArena::new(hitboxes[p], teams[p])))
        .collect();
    let mut sa = std::env::var_os("REPLICAR_NO_SCENE_TRAJ")
        .is_none()
        .then(|| crate::scene_traj::SceneTrajArena::new(hitboxes, teams));
    for pass in 0..n_passes {
        for (p, u) in updates.iter().enumerate() {
            if let Some(ar) = arenas[p].as_mut() {
                run_player_pass(frames, ar, p, u, &elig[p], pass > 0, &mut s);
            }
        }
        if let Some(sa) = sa.as_mut() {
            let m = &mut s.masks;
            crate::scene_traj::refine_scene_trajectories(
                sa,
                frames,
                pass > 0,
                &updates,
                &m.pass2_car,
                &mut m.scene_car,
                &mut m.scene_ball,
                &mut m.pass2_any,
                &mut s.done,
            );
        }
    }
    s.done
}

fn run_player_pass(
    frames: &mut [Frame],
    arena: &mut TrajArena,
    p: usize,
    updates: &[usize],
    elig: &[bool],
    pass2: bool,
    s: &mut TrajScratch,
) {
    let (n_int, mut dirty_at, mut i) = (updates.len() - 1, None, 0usize);
    while i < n_int {
        if !elig[i] {
            (dirty_at, i) = (None, i + 1);
            continue;
        }
        let (a, b, was_dirty) = (updates[i], updates[i + 1], dirty_at == Some(updates[i]));
        let (next_elig, mut w_max) = (i + 1 < n_int && elig[i + 1], 1usize);
        dirty_at = None;
        while w_max < CONT_MAX_UPDATES
            && i + w_max < n_int
            && elig[i + w_max]
            && updates[i + w_max + 1] - a <= CONT_MAX_TICKS
        {
            w_max += 1;
        }
        let (edited, step_i) = if !has_own_ball_contact(frames, p, a, b)
            && w_max >= 2
            && !(pass2
                && !was_dirty
                && s.masks.clean_window(
                    p,
                    a,
                    updates[i + w_max],
                    updates[i.saturating_sub(1)],
                    updates[i + 2],
                )) {
            refine_window(
                frames,
                arena,
                (p, i, w_max, next_elig, was_dirty, pass2),
                updates,
                elig,
                s,
                &mut dirty_at,
            )
        } else {
            (false, 1)
        };
        if was_dirty
            && !edited
            && let Some(sd) = propagate_interval(
                frames,
                arena,
                p,
                a,
                b,
                next_elig,
                &mut s.lm.probe_tape,
                &mut s.roll.trial_buf,
            )
        {
            s.done.internals_propagated += 1;
            if pass2 {
                s.masks.mark(true, p, a, b);
            }
            dirty_at = sd.then_some(b);
        }
        i += step_i;
    }
}

fn end_matches_car(st: &CarState, tc: &Car) -> bool {
    flags(st) == car_flags(tc) && flip_dir_ok(st, tc)
}

fn boost_within(a: &[CarState], b: &[CarState]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x.boost - y.boost).abs() <= PARETO_BOOST_STRICT)
}

fn refine_window(
    frames: &mut [Frame],
    arena: &mut TrajArena,
    (p, i, w_max, next_elig, was_dirty, pass2): (usize, usize, usize, bool, bool, bool),
    updates: &[usize],
    elig: &[bool],
    s: &mut TrajScratch,
    dirty_at: &mut Option<usize>,
) -> (bool, usize) {
    let (a, b, end_max) = (updates[i], updates[i + 1], updates[i + w_max]);
    let (Some(&start_car), Some(&target_b)) = (car_at(frames, a, p), car_at(frames, b, p)) else {
        return (false, 1);
    };
    s.roll.full_tape.clear();
    for r in a..end_max {
        let Some(c) = car_at(frames, r, p) else {
            return (false, 1);
        };
        s.roll.full_tape.push(c.controls);
    }
    let Some(snap) = arena.snap_from_frame(frames, a, end_max, p) else {
        return (false, 1);
    };
    let (l0, l1) = (b - a, updates[i + 2] - a);
    let cb_max = min_ball_dist(frames, p, a, end_max) < BALL_GUARD_DIST;
    arena.begin_window();
    let base_used_bullet = s
        .roll
        .roll_base(arena, &snap, s.roll.full_tape.len(), cb_max, [l0, l1]);
    let mut w_valid = 0usize;
    for k in 1..=w_max {
        let Some(tc) = car_at(frames, updates[i + k], p) else {
            break;
        };
        let st = &s.roll.base_buf[updates[i + k] - a - 1];
        let pe = (st.phys.pos - Vec3A::from(tc.body.position)).length();
        if !end_matches_car(st, tc) || !pe.is_finite() || pe > MAX_WINDOW_POS_ERR {
            break;
        }
        w_valid = k;
    }
    if w_valid < 2 || !interval_same_ok(frames, p, b, &s.roll.base_buf[..l0]) {
        arena.end_window();
        return (false, 1);
    }
    s.done.windows_checked += 1;
    let (end, start_gnd) = (updates[i + w_valid], start_car.internals.is_on_ground);
    let (total, orig_tr, orig_tr0) = (
        end - a,
        orig_rows_transitions(frames, p, a, end),
        orig_rows_transitions(frames, p, a, b),
    );
    let check_ball = cb_max && min_ball_dist(frames, p, a, end) < BALL_GUARD_DIST;
    let strict_wall_gnd = orig_tr0.0 > 0
        && start_car.body.position[2] > 150.0
        && !s.roll.full_tape[..l0].iter().any(|c| c.jump);
    s.roll.copy_base_rolled(total, check_ball);
    s.lm.ball_targets.clear();
    if check_ball && has_own_ball_contact(frames, p, b + 1, end) {
        fill_preview_ball_targets(frames, p, a, b, end, total, &mut s.lm.ball_targets);
    }
    let mut comp_errs = [(0.0f32, 0.0, 0.0, 0.0); CONT_MAX_UPDATES];
    let errs = scan_window_errors(
        frames,
        p,
        a,
        &updates[i + 1..=i + w_valid],
        &s.roll.base_rolled,
        &s.roll.base_ball_rolled,
        &s.lm.ball_targets,
        &mut comp_errs,
    );
    let prev_ctrl = a
        .checked_sub(1)
        .and_then(|r| car_at(frames, r, p))
        .map(|x| x.controls);
    let mut ctx = WindowCtx {
        pass2,
        p,
        a,
        b,
        l0,
        l1,
        i,
        w_valid,
        total,
        next_elig,
        updates,
        snap,
        start_car,
        target_b,
        prev_ctrl,
        start_gnd,
        orig_tr,
        orig_tr0,
        strict_wall_gnd,
        check_ball,
        comp_errs,
        errs,
        base_end0: s.roll.base_rolled[l0 - 1],
        base_used_bullet,
        was_dirty,
    };
    let disc = if pass2 {
        (false, false)
    } else {
        run_stage1_discrete(frames, arena, &mut ctx, s)
    };
    let lm_out = run_stage2_lm(frames, arena, &ctx, disc.0, s);
    let out = commit_window(frames, arena, &ctx, disc, lm_out, elig, s, dirty_at);
    arena.end_window();
    out
}

fn df_edge(is_b: bool, t: &[Controls], prev: Option<Controls>, tgt: Controls) -> bool {
    let g = |c: &Controls| if is_b { c.boost } else { c.handbrake };
    (1..t.len()).any(|k| g(&t[k]) != g(&t[k - 1]))
        || prev.is_some_and(|c| g(&c) != g(&t[0]))
        || g(&tgt) != g(&t[t.len() - 1])
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
enum Stage1Probe {
    Uninit,
    Ready(ProbeMode, f32, f32, CarState),
    Exact,
}

struct DiscRun<'a> {
    frames: &'a [Frame],
    ctx: &'a WindowCtx<'a>,
    s: &'a mut TrajScratch,
    disc_len: usize,
    disc_orig_tr: (usize, usize),
    disc_has_touch: bool,
    use_base_prefix: bool,
    hb_pulse: HbPulseSignals,
    cur_cost: f32,
    base_boost_sum: f32,
    probe: Stage1Probe,
    saw_bullet: bool,
    pfx_tried: [bool; 2],
    best_cand: Option<(f32, f32, CarState, bool)>,
}

impl<'a> DiscRun<'a> {
    fn eval_cand<const P: bool>(
        &mut self,
        arena: &mut TrajArena,
        (is_b, relax): (bool, bool),
        dist: usize,
        lo: usize,
        min_g: f32,
    ) -> Option<bool> {
        let (frames, c, roll, lm) = (self.frames, self.ctx, &mut self.s.roll, &mut self.s.lm);
        let (l0, cb, chk_b0, mut pf) = (c.l0, c.check_ball, lm.targets[0].check_boost, false);
        let (ref_e0, ref_bs, ref_c, rb_l0, [pfx, bul, fast]) = if P {
            let Stage1Probe::Ready(m, pc0, pbs0, pe0) = self.probe else {
                return None;
            };
            let f = matches!(m, ProbeMode::Fast);
            (
                pe0,
                pbs0,
                pc0,
                cb.then(|| roll.probe_ball[l0 - 1]),
                [f, !f, f],
            )
        } else {
            let pfx = self.use_base_prefix && lo > 0;
            let bul = pfx && self.saw_bullet && matches!(self.probe, Stage1Probe::Exact);
            (
                c.base_end0,
                self.base_boost_sum,
                self.cur_cost,
                cb.then(|| roll.base_ball_rolled[l0 - 1]),
                [pfx, bul, false],
            )
        };
        let cfg = (lo, cb, Some(l0), [false, pfx, bul, false, fast, false]);
        let ens = Some((&lm.cur_tape[..], &mut self.pfx_tried[usize::from(P)]));
        let (r, be, fb_bul) =
            roll.roll_cand::<P, _>(arena, &c.snap, &self.s.cand_tape, cfg, ens, |c0, b| {
                ball0_ok(rb_l0, b) && c.s1_car_ok::<P>(frames, c0, &ref_e0, chk_b0, relax, &mut pf)
            });
        self.saw_bullet |= fb_bul;
        if r != PrefixRoll::Completed {
            return if P {
                (r == PrefixRoll::AbortedAtGuard).then_some(pf)
            } else {
                Some(pf)
            };
        }
        let be = if P && cb {
            roll.trial_ball_buf[self.disc_len - 1]
        } else {
            be
        };
        let (rc, rb) = if P {
            (&roll.probe_rolled[..], &roll.probe_ball[..])
        } else {
            (&roll.base_rolled[..], &roll.base_ball_rolled[..])
        };
        let (tb, dl, tol) = (
            &roll.trial_buf,
            roll.trial_buf.len(),
            if P { 0.20 } else { 0.05 },
        );
        let ok = ball_window_ok(
            frames,
            cb,
            l0,
            self.disc_has_touch,
            c.a + self.disc_len,
            &roll.trial_ball_buf,
            &be,
            rb,
            dl - 1,
            tol,
            None,
        );
        pf = false;
        if !ok || !c.s1_car_ok::<P>(frames, &tb[..l0], &ref_e0, chk_b0, relax, &mut pf) {
            return Some(ok && pf);
        }
        if is_b && tb[dl - 1].is_boosting && !rc[dl - 1].is_boosting {
            return Some(true);
        }
        let Some((cost, b_sum)) = eval_window_disc(tb, &lm.targets, c.start_gnd, self.disc_orig_tr)
        else {
            return Some(false);
        };
        if is_b && b_sum > ref_bs + if P { 1e-2 } else { PARETO_BOOST_STRICT } {
            return Some(true);
        }
        let pen = cost + 0.02 * dist as f32;
        if P {
            let bg = self.best_cand.map_or(min_g, |b| b.0.max(min_g));
            return (ref_c - pen <= bg * STAGE1_PROBE_GAIN_FRAC).then_some(cost > ref_c + 0.5);
        }
        let gain = ref_c - pen;
        if gain > min_g && self.best_cand.is_none_or(|b| gain > b.0) {
            copy_slice(&mut lm.seed_tape, &self.s.cand_tape);
            self.best_cand = Some((gain, cost, tb[l0 - 1], is_b));
        }
        Some(cost > ref_c + 0.5)
    }

    fn try_span(
        &mut self,
        arena: &mut TrajArena,
        is_b: bool,
        lo: usize,
        hi: usize,
        val: bool,
        min_g: f32,
    ) -> bool {
        copy_slice(&mut self.s.cand_tape, &self.s.lm.cur_tape);
        self.s.cand_tape[lo..hi]
            .iter_mut()
            .for_each(|t| *if is_b { &mut t.boost } else { &mut t.handbrake } = val);
        let (dist, c, relax) = (hi - lo, self.ctx, self.hb_pulse.relax_pareto_valley(is_b));
        if self.use_base_prefix && !c.snap.need_pads(tape_action_flags(&self.s.cand_tape).0) {
            if matches!(self.probe, Stage1Probe::Uninit) {
                let (r, lm) = (&mut self.s.roll, &self.s.lm);
                let pb = c.check_ball.then_some(&mut r.probe_ball);
                let m = arena
                    .roll_into_probe_base(
                        &c.snap,
                        &lm.cur_tape,
                        c.check_ball,
                        &mut r.probe_rolled,
                        pb,
                        &mut r.probe_snaps,
                        [0, 0],
                        false,
                    )
                    .expect("bullet fallback");
                let d =
                    eval_window_disc(&r.probe_rolled, &lm.targets, c.start_gnd, self.disc_orig_tr);
                self.probe = d.map_or(Stage1Probe::Exact, |(cost, bs)| {
                    Stage1Probe::Ready(m, cost, bs, r.probe_rolled[c.l0 - 1])
                });
            }
            if matches!(self.probe, Stage1Probe::Ready(..))
                && let Some(e) = self.eval_cand::<true>(arena, (is_b, relax), dist, lo, min_g)
            {
                return e;
            }
        }
        self.eval_cand::<false>(arena, (is_b, relax), dist, lo, min_g)
            .unwrap_or(false)
    }

    fn edge_step(&mut self, ar: &mut TrajArena, bv: (bool, bool), s: [usize; 3], bad: &mut u8) {
        let ct = &self.s.lm.cur_tape[s[2]];
        if *bad < 2 && (if bv.0 { ct.boost } else { ct.handbrake }) != bv.1 {
            let f = self.try_span(ar, bv.0, s[0], s[1], bv.1, DISC_MIN_GAIN);
            *bad = if f { *bad + 1 } else { 0 };
        }
    }

    fn sweep_edges(&mut self, arena: &mut TrajArena, is_b: bool) {
        let l0 = self.ctx.l0;
        let get = |c: &Controls| if is_b { c.boost } else { c.handbrake };
        for at in 1..l0 {
            let (vp, vn) = (
                get(&self.s.lm.cur_tape[at - 1]),
                get(&self.s.lm.cur_tape[at]),
            );
            if vp == vn {
                continue;
            }
            let (mut pb, mut nb) = (0u8, 0u8);
            for d in 1..=DISC_REACH {
                if pb >= 2 && nb >= 2 {
                    break;
                }
                if at + d <= l0 {
                    self.edge_step(arena, (is_b, vp), [at, at + d, at + d - 1], &mut pb);
                }
                if d <= at {
                    self.edge_step(arena, (is_b, vn), [at - d, at, at - d], &mut nb);
                }
            }
        }
        for (beg, opt) in [
            (true, self.ctx.prev_ctrl),
            (false, Some(self.ctx.target_b.controls)),
        ] {
            let cur_v = get(&self.s.lm.cur_tape[if beg { 0 } else { l0 - 1 }]);
            let Some(val) = opt.map(|c| get(&c)).filter(|&v| v != cur_v) else {
                continue;
            };
            let mut bad = 0u8;
            for d in 1..=DISC_REACH.min(l0) {
                if bad >= 2 {
                    break;
                }
                let seg = if beg {
                    [0, d, d - 1]
                } else {
                    [l0 - d, l0, l0 - d]
                };
                self.edge_step(arena, (is_b, val), seg, &mut bad);
            }
        }
    }

    fn sweep_windows(
        &mut self,
        arena: &mut TrajArena,
        is_b: bool,
        step: usize,
        want: bool,
        widths: &[usize],
        min_g: f32,
    ) {
        let (l0, mut prev_w) = (self.ctx.l0, 0usize);
        for w in widths.iter().map(|&x| x.min(l0)).filter(|&w| w > 0) {
            if std::mem::replace(&mut prev_w, w) != w {
                for pos in (0..=l0 - w).step_by(step) {
                    let _ = self.try_span(arena, is_b, pos, pos + w, want, min_g);
                }
            }
        }
    }
}

fn run_stage1_discrete(
    frames: &[Frame],
    arena: &mut TrajArena,
    c: &mut WindowCtx<'_>,
    s: &mut TrajScratch,
) -> (bool, bool) {
    let ((a, b, l0, p), (mp, mvt, mr, ma, bw)) = ((c.a, c.b, c.l0, c.p), c.errs);
    let pvw = mp >= 0.22 || mvt >= 3.5;
    let boost_w = (c.base_end0.boost - c.target_b.boost).abs() >= 0.08 || pvw || bw;
    let hb_w = pvw || mr >= 0.30_f32.to_radians() || ma >= 0.12;
    if !boost_w && !hb_w {
        return (false, false);
    }
    let (ft0, prev_c, tgt_c) = (&s.roll.full_tape[..l0], c.prev_ctrl, c.target_b.controls);
    let same_b = ft0.iter().all(|t| t.boost == ft0[0].boost);
    let drain = if same_b && ft0[0].boost {
        l0 as f32 * BOOST_PER_TICK
    } else {
        0.0
    };
    let may_feather = boost_w
        && (c.start_car.boost > 0.0 || c.target_b.boost > 0.0)
        && no_boost_pickup(frames, p, a, b)
        && same_b
        && ((c.start_car.boost - drain).max(0.0) - c.target_b.boost).abs() > 0.30;
    let boost_edge = boost_w && df_edge(true, ft0, prev_c, tgt_c);
    let act = c.start_car.internals.handbrake_value > 0.01 || ft0.iter().any(|t| t.handbrake);
    let near = hb_w && (act || has_nearby_handbrake(frames, p, a, b));
    let gnd0 = c.base_end0.is_on_ground();
    let hb_pulse = if hb_w && c.start_gnd && gnd0 && !near {
        let (sc, tbv) = (&c.start_car, Vec3A::from(c.target_b.body.velocity));
        let dv = c.base_end0.phys.vel - tbv;
        HbPulseSignals {
            start_gnd: true,
            end0_gnd: true,
            hb_active: act,
            hb_near: false,
            lat_speed0: Vec3A::from(sc.body.velocity).dot(rot_mat(sc).y_axis).abs(),
            lat_vel_err: dv.dot(c.base_end0.phys.rot_mat.y_axis).abs(),
            rot_err0: c.comp_errs[0].2,
            ang_err0: c.comp_errs[0].3,
        }
    } else {
        HbPulseSignals {
            start_gnd: c.start_gnd,
            end0_gnd: gnd0,
            hb_active: act,
            hb_near: near,
            ..Default::default()
        }
    };
    let hb_edge = hb_w && df_edge(false, ft0, prev_c, tgt_c);
    if !((boost_edge || hb_edge || may_feather || (hb_w && hb_pulse.may_search()))
        && ground_transitions(c.start_gnd, &s.roll.base_rolled) == c.orig_tr)
    {
        return (false, false);
    }
    let mut w_disc = c.w_valid.min(DISC_MAX_UPDATES);
    while w_disc > 2 && c.updates[c.i + w_disc] - a > DISC_MAX_TICKS {
        w_disc -= 1;
    }
    let (disc_end, disc_len) = (c.updates[c.i + w_disc], c.updates[c.i + w_disc] - a);
    let disc_orig_tr = orig_rows_transitions(frames, p, a, disc_end);
    let (up, br) = (
        &c.updates[c.i + 1..=c.i + w_disc],
        &s.roll.base_rolled[..disc_len],
    );
    let init = fill_window_targets(frames, p, a, up, br, Some(&c.comp_errs), &mut s.lm.targets)
        .then(|| eval_window_disc(br, &s.lm.targets, c.start_gnd, disc_orig_tr))
        .flatten();
    let Some((cur_cost, base_boost_sum)) = init else {
        return (false, false);
    };
    copy_slice(&mut s.lm.cur_tape, &s.roll.full_tape[..disc_len]);
    let all_b_chk = disc_len >= 14 && s.lm.targets.iter().all(|t| t.check_boost);
    let (mut cur_end0, max_moves) = (c.base_end0, if mp < 1.0 { 1 } else { DISC_MOVES });
    let saw_bullet = s.roll.base_snaps.snap_len() == 0 && disc_len == s.roll.full_tape.len();
    let (mut edited, mut boost_changed) = (false, false);
    let disc_has_touch = c.check_ball && has_own_ball_contact(frames, p, b + 1, disc_end);
    let mut dr = DiscRun {
        frames,
        ctx: c,
        s,
        disc_len,
        disc_orig_tr,
        disc_has_touch,
        use_base_prefix: true,
        hb_pulse,
        cur_cost,
        base_boost_sum,
        probe: Stage1Probe::Exact,
        saw_bullet,
        pfx_tried: [false; 2],
        best_cand: None,
    };
    for move_idx in 0..max_moves {
        dr.use_base_prefix = move_idx == 0;
        let np = c.snap.need_pads(tape_action_flags(&dr.s.lm.cur_tape).0);
        dr.probe = if dr.use_base_prefix && !np {
            Stage1Probe::Uninit
        } else {
            Stage1Probe::Exact
        };
        dr.best_cand = None;
        if boost_w && all_b_chk {
            if boost_edge {
                dr.sweep_edges(arena, true);
            }
            let diff = cur_end0.boost - c.target_b.boost;
            if may_feather
                && dr.s.lm.targets[0].check_boost
                && diff.abs() > 0.25
                && dr.s.lm.cur_tape[..l0]
                    .iter()
                    .all(|t| t.boost == (diff < 0.0))
            {
                let w = ((diff.abs() / BOOST_PER_TICK).round() as usize).clamp(1, l0.min(6));
                let stp = if l0 > 12 { 2 } else { 1 };
                dr.sweep_windows(arena, true, stp, diff > 0.0, &[w], DISC_MIN_GAIN);
            }
        }
        if hb_w {
            if hb_edge || df_edge(false, &dr.s.lm.cur_tape[..l0], prev_c, tgt_c) {
                dr.sweep_edges(arena, false);
            }
            let fh = dr.s.lm.cur_tape[0].handbrake;
            if dr.hb_pulse.allow_pulse(dr.cur_cost)
                && dr.s.lm.cur_tape[..l0].iter().all(|t| t.handbrake == fh)
            {
                let (stp, mg) = (if l0 > 10 { 2 } else { 1 }, dr.hb_pulse.pulse_min_gain());
                dr.sweep_windows(arena, false, stp, !fh, &[1, 2, 4, 6, l0], mg);
            }
        }
        let Some((_, cost, end0, is_b)) = dr.best_cand else {
            break;
        };
        (dr.cur_cost, cur_end0) = (cost, end0);
        std::mem::swap(&mut dr.s.lm.cur_tape, &mut dr.s.lm.seed_tape);
        (boost_changed, edited) = (boost_changed | is_b, true);
        dr.s.done.switches_moved += 1;
    }
    if edited {
        let roll = &mut s.roll;
        roll.full_tape[..l0].copy_from_slice(&s.lm.cur_tape[..l0]);
        (arena.bullet_cache.prefix_len, arena.bullet_cache.ckpt_count) = (0, 0);
        c.base_used_bullet = roll.roll_base(arena, &c.snap, c.total, c.check_ball, [l0, c.l1]);
        roll.copy_base_rolled(c.total, c.check_ball);
        c.base_end0 = roll.base_rolled[l0 - 1];
        c.errs = scan_window_errors(
            frames,
            p,
            a,
            &c.updates[c.i + 1..=c.i + c.w_valid],
            &roll.base_rolled,
            &roll.base_ball_rolled,
            &s.lm.ball_targets,
            &mut c.comp_errs,
        );
    }
    (edited, boost_changed)
}

struct WindowCtx<'a> {
    pass2: bool,
    p: usize,
    a: usize,
    b: usize,
    l0: usize,
    l1: usize,
    i: usize,
    w_valid: usize,
    total: usize,
    next_elig: bool,
    updates: &'a [usize],
    snap: FrameSnap,
    start_car: Car,
    target_b: Car,
    prev_ctrl: Option<Controls>,
    start_gnd: bool,
    orig_tr: (usize, usize),
    orig_tr0: (usize, usize),
    strict_wall_gnd: bool,
    check_ball: bool,
    comp_errs: [(f32, f32, f32, f32); CONT_MAX_UPDATES],
    errs: (f32, f32, f32, f32, bool),
    base_end0: CarState,
    base_used_bullet: bool,
    was_dirty: bool,
}

impl WindowCtx<'_> {
    fn l0_gnd_ok(&self, frames: &[Frame], car0: &[CarState]) -> bool {
        ground_window_ok(
            frames,
            self.p,
            self.a,
            self.start_gnd,
            self.orig_tr0,
            self.strict_wall_gnd,
            car0,
        )
    }
    fn pok(&self, car: &[CarState]) -> bool {
        pareto_end0_ok(
            &car[self.l0 - 1],
            &self.base_end0,
            &self.target_b,
            false,
            true,
        )
    }
    fn s1_car_ok<const PROBE: bool>(
        &self,
        frames: &[Frame],
        car0: &[CarState],
        ref_e0: &CarState,
        chk_b: bool,
        relax: bool,
        pf: &mut bool,
    ) -> bool {
        if !self.l0_gnd_ok(frames, car0) {
            return false;
        }
        let c = &car0[self.l0 - 1];
        let ok = if PROBE {
            pareto_end0_probe_ok(c, ref_e0, &self.target_b, chk_b, relax)
        } else {
            pareto_end0_ok(c, ref_e0, &self.target_b, chk_b, relax)
        };
        *pf |= !ok;
        ok
    }
}

struct LmRunState {
    u: [f32; MAX_DIM],
    cur_loss: f32,
    best_loss: f32,
    best_err: f32,
    lambda: f64,
    jac_valid: bool,
    jac_is_broyden: bool,
    has_cont: bool,
}

struct LmWin<'a> {
    frames: &'a [Frame],
    ctx: &'a WindowCtx<'a>,
    roll: &'a mut RollPools,
    lm: &'a mut LmBufs,
    gnd_mask: &'a [bool],
    jump_edge_mask: &'a [bool],
    orig_tr_lm: (usize, usize),
    total_lm: usize,
    has_touch_lm: bool,
    base_ball_end_err: f32,
    need_pads_lm: bool,
    median_polish: bool,
}

impl<'a> LmWin<'a> {
    fn post_ok(&self, be: &BallState) -> bool {
        let (c, tm, trb) = (self.ctx, self.total_lm, &self.roll.trial_ball_buf);
        ball_window_ok(
            self.frames,
            c.check_ball,
            c.l0,
            self.has_touch_lm,
            c.a + tm,
            trb,
            be,
            &self.roll.base_ball_rolled,
            tm.saturating_sub(1),
            0.05,
            Some(self.base_ball_end_err),
        ) && c.l0_gnd_ok(self.frames, &self.roll.trial_buf[..c.l0])
    }
    fn eval_cont(&mut self, probe: bool) -> Option<f32> {
        let (r, lm) = (&*self.roll, &mut *self.lm);
        let (car, ball, res) = if probe {
            (&r.probe_rolled, &r.probe_ball, &mut lm.probe_res)
        } else {
            (&r.trial_buf, &r.trial_ball_buf, &mut lm.trial_res)
        };
        eval_window_cont(
            car,
            &lm.targets,
            ball,
            &lm.ball_targets,
            self.ctx.start_gnd,
            self.orig_tr_lm,
            res,
        )
    }
    fn apply_probe(&mut self, u: &[f32; MAX_DIM]) -> bool {
        let lm = &mut self.lm;
        apply_params_into(
            &lm.seed_tape,
            &lm.params,
            u,
            self.gnd_mask,
            self.jump_edge_mask,
            &mut lm.probe_tape,
        );
        tapes_equal_quantized(&lm.probe_tape, &lm.cur_tape)
    }
    fn fd_step<const P: bool>(
        &mut self,
        ar: &mut TrajArena,
        lo: usize,
        flags: [bool; 6],
    ) -> PrefixRoll {
        let (c, cb) = (self.ctx, self.ctx.check_ball);
        let br = if P {
            &self.roll.probe_ball
        } else {
            &self.roll.base_ball_rolled
        };
        let (rb0, cfg) = (
            cb.then(|| br[c.l0 - 1]),
            (lo, cb, cb.then_some(c.l0), flags),
        );
        self.roll
            .roll_cand::<P, _>(ar, &c.snap, &self.lm.probe_tape, cfg, None, |_, b| {
                !cb || ball0_ok(rb0, b)
            })
            .0
    }
    fn braking_cliff_seed(
        &mut self,
        arena: &mut TrajArena,
        best_err: &mut f32,
        base_loss_0: &mut f32,
    ) -> bool {
        let (c, l0, sc) = (self.ctx, self.ctx.l0, &self.ctx.start_car);
        let vf = Vec3A::from(sc.body.velocity).dot(rot_mat(sc).x_axis);
        let dvf =
            (self.lm.targets[0].vel - c.base_end0.phys.vel).dot(c.base_end0.phys.rot_mat.x_axis);
        let has_t = |s: f32| {
            self.roll.full_tape[..l0]
                .iter()
                .any(|t| t.throttle * s > 0.0)
        };
        let alt = match (dvf < -35.0, dvf > 35.0) {
            (true, _) if vf > 120.0 || (vf < -120.0 && has_t(1.0)) => -1.0_f32,
            (_, true) if vf < -120.0 || (vf > 120.0 && has_t(-1.0)) => 1.0_f32,
            _ => return false,
        };
        let mut seeded = false;
        for val in [alt, 0.0_f32] {
            copy_slice(
                &mut self.lm.probe_tape,
                &self.roll.full_tape[..self.total_lm],
            );
            for t in &mut self.lm.probe_tape[..l0] {
                t.throttle = val;
            }
            let tb = c.check_ball.then_some(&mut self.roll.trial_ball_buf);
            let be = arena.roll_into(&c.snap, &self.lm.probe_tape, &mut self.roll.trial_buf, tb);
            let Some(err) = (self.post_ok(&be) && c.pok(&self.roll.trial_buf))
                .then(|| self.eval_cont(false))
                .flatten()
            else {
                continue;
            };
            let l_sq: f32 = self.lm.trial_res.iter().map(|x| x * x).sum();
            if err < *best_err - 0.15 && l_sq < *base_loss_0 * 0.90 {
                (*best_err, *base_loss_0, seeded) = (err, l_sq, true);
                let (lm, roll) = (&mut self.lm, &mut self.roll);
                std::mem::swap(&mut lm.res, &mut lm.trial_res);
                copy_slice(&mut lm.seed_tape, &lm.probe_tape);
                copy_slice(&mut lm.cont_tape, &lm.probe_tape);
                copy_slice(&mut roll.seed_rolled, &roll.trial_buf);
                copy_slice(&mut roll.cont_rolled0, &roll.trial_buf[..l0]);
                roll.base_snaps.clear();
                arena.bullet_cache.ckpt_count = 0;
            }
        }
        seeded
    }
    fn eval_fd_jacobian(&mut self, arena: &mut TrajArena, u: &[f32; MAX_DIM]) -> u8 {
        let (c, dim, res_dim) = (self.ctx, self.lm.params.len(), self.lm.res.len());
        let (l0, cb, mut fd_state, mut zmask) = (c.l0, c.check_ball, None, 0u8);
        for j in 0..dim {
            let (pr, first_step) = (self.lm.params[j], self.lm.params[j].first_fd_sign * FD_STEP);
            let (mut found_col, mut col_nz) = (false, false);
            for step in [first_step, -first_step] {
                let mut up = *u;
                up[j] += step;
                if self.apply_probe(&up) {
                    continue;
                }
                if probe_has_zero_physics_effect(
                    &c.snap.car,
                    &self.roll.cur_rolled,
                    &self.lm.cur_tape,
                    &self.lm.probe_tape,
                    pr.lo,
                    pr.hi,
                ) {
                    break;
                }
                if fd_state.is_none() {
                    let (r, mp) = (&self.roll, self.median_polish);
                    let ok = (mp || j + 1 < dim)
                        && (!self.need_pads_lm
                            || (r.cur_snaps.snap_len() < self.total_lm
                                && self.total_lm == r.full_tape.len()));
                    let ck = if mp { [0, 0] } else { [l0, c.l1] };
                    let m = ok.then(|| {
                        arena.roll_into_probe_base(
                            &c.snap,
                            &self.lm.cur_tape,
                            cb,
                            &mut self.roll.probe_rolled,
                            cb.then_some(&mut self.roll.probe_ball),
                            &mut self.roll.probe_snaps,
                            ck,
                            mp,
                        )
                    });
                    fd_state = Some(m.flatten().filter(|_| self.eval_cont(true).is_some()));
                }
                let (mut used_p, mut ex_ckpt) = (false, Some(true));
                if let Some(Some(mode)) = fd_state {
                    let f = matches!(mode, ProbeMode::Fast);
                    let r = self.fd_step::<true>(arena, pr.lo, [false, f, !f, true, f, false]);
                    used_p = r == PrefixRoll::Completed;
                    ex_ckpt = (f && r == PrefixRoll::Fallback).then_some(false);
                }
                let fd_ok = ex_ckpt.map_or(used_p, |ckpt| {
                    let fl = [true, true, ckpt, ckpt, self.median_polish, false];
                    self.fd_step::<false>(arena, pr.lo, fl) == PrefixRoll::Completed
                });
                let rb = if used_p {
                    &self.roll.probe_ball
                } else {
                    &self.roll.base_ball_rolled
                };
                let bu_ok =
                    !cb || ball_untouched_ok(&self.roll.trial_ball_buf[l0 - 1], &rb[l0 - 1]);
                if !fd_ok || !bu_ok || self.eval_cont(false).is_none() {
                    continue;
                }
                let rr = if used_p {
                    &self.lm.probe_res
                } else {
                    &self.lm.res
                };
                let (col, inv) = (&mut self.lm.jac[j * res_dim..(j + 1) * res_dim], 1.0 / step);
                for k in 0..res_dim {
                    let v = (self.lm.trial_res[k] - rr[k]) * inv;
                    (col[k], col_nz) = (v, col_nz | (v != 0.0));
                }
                found_col = true;
                break;
            }
            if !found_col {
                self.lm.jac[j * res_dim..(j + 1) * res_dim].fill(0.0);
            }
            zmask |= u8::from(!col_nz) << j;
        }
        zmask
    }
    fn try_lm_alphas(
        &mut self,
        arena: &mut TrajArena,
        ls: &mut LmRunState,
        delta: &[f64; MAX_DIM],
        alphas: &[f32],
        (last_proj, need_snaps, zmask): (bool, bool, u8),
    ) -> (bool, bool, bool) {
        let (c, frames) = (self.ctx, self.frames);
        let (dim, res_dim, l0, cb) = (self.lm.params.len(), self.lm.res.len(), c.l0, c.check_ball);
        let (med, mut pf) = (self.median_polish, false);
        for &alpha in alphas {
            let mut u_new = ls.u;
            (0..dim).for_each(|j| u_new[j] = (ls.u[j] + alpha * delta[j] as f32).clamp(-2.0, 2.0));
            if self.apply_probe(&u_new) {
                break;
            }
            let (ref_b0, mut l0_pf) = (cb.then(|| self.roll.base_ball_rolled[l0 - 1]), false);
            let cfg = (
                0,
                cb,
                Some(l0),
                [false, false, false, false, med, need_snaps],
            );
            let (r, be, _) = self.roll.roll_cand::<false, _>(
                arena,
                &c.snap,
                &self.lm.probe_tape,
                cfg,
                None,
                |c0, b0| {
                    if !c.pok(c0) {
                        l0_pf = true;
                        false
                    } else {
                        ball0_ok(ref_b0, b0) && c.l0_gnd_ok(frames, c0)
                    }
                },
            );
            if r != PrefixRoll::Completed || !c.pok(&self.roll.trial_buf) {
                if r == PrefixRoll::Completed || l0_pf {
                    pf = true;
                    if !last_proj {
                        break;
                    }
                }
                continue;
            }
            let Some(new_err) = self.post_ok(&be).then(|| self.eval_cont(false)).flatten() else {
                continue;
            };
            let new_loss = loss_of(&self.lm.params, &u_new, &self.lm.trial_res);
            if !new_loss.is_finite() || new_loss >= ls.cur_loss {
                continue;
            }
            let actual_red = f64::from(ls.cur_loss) - f64::from(new_loss);
            let converged = actual_red < 0.10 * f64::from(ls.cur_loss);
            (ls.jac_valid, ls.jac_is_broyden) = (false, false);
            let (roll, lm) = (&mut *self.roll, &mut *self.lm);
            if need_snaps && !converged {
                let mut s = [0.0f32; MAX_DIM];
                (0..dim).for_each(|j| s[j] = u_new[j] - ls.u[j]);
                let jac = &mut lm.jac[..dim * res_dim];
                let pred = lm_predicted_reduction_delta_f64(
                    jac,
                    dim,
                    res_dim,
                    |j| lm.params[j].prior_w,
                    &ls.u,
                    &s,
                    &lm.res,
                );
                let keep = (if pred > 1e-9 { actual_red / pred } else { 0.0 }) > 0.25
                    || actual_red >= 0.15 * f64::from(ls.cur_loss);
                let b_ok = keep
                    && broyden_step_zero_mask(
                        (&lm.seed_tape, &lm.cur_tape, &lm.probe_tape),
                        &lm.params,
                        (&ls.u, &u_new),
                        (self.gnd_mask, self.jump_edge_mask),
                        &c.snap.car,
                        &roll.trial_buf,
                        zmask,
                        &mut lm.broyden_scratch,
                    )
                    .is_some_and(|sm| {
                        broyden_rank1_flat_f64(
                            jac,
                            dim,
                            res_dim,
                            MAX_DIM,
                            &s[..dim],
                            sm,
                            &lm.res,
                            &lm.trial_res,
                        )
                    });
                (ls.jac_valid, ls.jac_is_broyden) = (b_ok, b_ok);
            }
            (ls.u, ls.cur_loss) = (u_new, new_loss);
            std::mem::swap(&mut lm.res, &mut lm.trial_res);
            std::mem::swap(&mut lm.cur_tape, &mut lm.probe_tape);
            if need_snaps {
                std::mem::swap(&mut roll.cur_snaps, &mut roll.trial_snaps);
            } else {
                roll.cur_snaps.clear();
            }
            arena.bullet_cache.ckpt_count = 0;
            copy_slice(&mut roll.cur_rolled, &roll.trial_buf);
            if ls.cur_loss < ls.best_loss && new_err < ls.best_err {
                (ls.best_loss, ls.best_err, ls.has_cont) = (ls.cur_loss, new_err, true);
                copy_slice(&mut lm.cont_tape, &lm.cur_tape);
                copy_slice(&mut roll.cont_rolled0, &roll.trial_buf[..l0]);
            }
            ls.lambda = (ls.lambda * 0.5).max(1e-3);
            return (true, converged, pf);
        }
        (false, false, pf)
    }
    fn run_loop(
        &mut self,
        arena: &mut TrajArena,
        (lm_iters, high_err, has_seed): (usize, bool, bool),
        (min_lg, best_err): (f32, f32),
    ) -> (bool, f32, f32) {
        let roll = &mut self.roll;
        roll.cur_snaps
            .copy_prefix_from(&roll.base_snaps, self.total_lm);
        let br = if has_seed {
            &roll.seed_rolled
        } else {
            &roll.base_rolled[..self.total_lm]
        };
        copy_slice(&mut roll.cur_rolled, br);
        let init_loss = loss_of(&self.lm.params, &[0.0; MAX_DIM], &self.lm.res);
        let mut ls = LmRunState {
            u: [0.0; MAX_DIM],
            cur_loss: init_loss,
            best_loss: init_loss,
            best_err,
            lambda: 1.0,
            jac_valid: false,
            jac_is_broyden: false,
            has_cont: has_seed,
        };
        copy_slice(&mut self.lm.cur_tape, &self.lm.seed_tape);
        let (dim, res_dim) = (self.lm.params.len(), self.lm.res.len());
        self.lm.jac.resize(dim * res_dim, 0.0);
        let (mut w0, mut zmask, r0_end, max_proj) = (
            1.0f64,
            0u8,
            12usize.min(res_dim),
            if high_err { 3 } else { 2 },
        );
        for iter in 0..lm_iters {
            let prev_w0 = w0;
            if !ls.jac_valid {
                zmask = self.eval_fd_jacobian(arena, &ls.u);
                (ls.jac_valid, ls.jac_is_broyden) = (true, false);
            }
            let (mut acc, mut conv, mut ng) = (false, false, false);
            for p_try in 0..max_proj {
                let Ok(delta) =
                    solve_normal_eq(self.lm, &ls, r0_end, w0, p_try, min_lg).map_err(|e| ng = e)
                else {
                    break;
                };
                let last = p_try + 1 >= max_proj || w0 >= 15.0;
                let alphas: &[f32] = match (high_err, last) {
                    (true, true) => &[1.0, 0.5, 0.25],
                    (false, false) => &[1.0],
                    _ => &[1.0, 0.5],
                };
                let fl = (last, iter + 1 < lm_iters, zmask);
                let (a, cv, pf) = self.try_lm_alphas(arena, &mut ls, &delta, alphas, fl);
                if a {
                    (acc, conv) = (true, cv);
                    break;
                }
                if !pf || w0 >= 15.0 {
                    break;
                }
                w0 = if high_err { (w0 * 4.0).min(16.0) } else { 6.0 };
            }
            if (acc && conv) || (!acc && ng) {
                break;
            }
            if !acc && ls.jac_is_broyden {
                (ls.jac_valid, ls.jac_is_broyden, w0) = (false, false, prev_w0);
            } else if !acc {
                ls.lambda *= 4.0;
                if ls.lambda > 1e4 {
                    break;
                }
            }
        }
        (ls.has_cont, ls.best_err, ls.best_loss)
    }
}

fn solve_normal_eq(
    lm: &LmBufs,
    ls: &LmRunState,
    r0_end: usize,
    w0_s: f64,
    p_try: usize,
    min_lg: f32,
) -> Result<[f64; MAX_DIM], bool> {
    let (dim, rd, w0_sq) = (lm.params.len(), lm.res.len(), w0_s * w0_s);
    let (jac, res) = (&lm.jac[..dim * rd], &lm.res);
    let (mut h, mut g) = ([[0.0f64; MAX_DIM]; MAX_DIM], [0.0f64; MAX_DIM]);
    let w = |k: usize| if k < r0_end { w0_sq } else { 1.0 };
    for r_i in 0..dim {
        let (pw2, ci) = (
            f64::from(lm.params[r_i].prior_w).powi(2),
            &jac[r_i * rd..(r_i + 1) * rd],
        );
        let mut gi = pw2 * f64::from(ls.u[r_i]);
        for k in 0..rd {
            gi += w(k) * f64::from(ci[k]) * f64::from(res[k]);
        }
        g[r_i] = -gi;
        for c_j in r_i..dim {
            let mut hij = if r_i == c_j { pw2 + ls.lambda } else { 0.0 };
            let cj = &jac[c_j * rd..(c_j + 1) * rd];
            for k in 0..rd {
                hij += w(k) * f64::from(ci[k]) * f64::from(cj[k]);
            }
            (h[r_i][c_j], h[c_j][r_i]) = (hij, hij);
        }
    }
    let Some(d) = solve_small(h, g, dim) else {
        return Err(false);
    };
    let sq: f64 = d[..dim].iter().map(|x| x * x).sum();
    if !sq.is_finite() || sq < 1e-6 {
        return Err(false);
    }
    if p_try == 0 && w0_s <= 1.0 && !ls.jac_is_broyden {
        let gd: f64 = (0..dim).map(|j| g[j] * d[j]).sum();
        if !gd.is_finite() || 0.5 * gd < 0.25 * f64::from(min_lg) {
            return Err(true);
        }
    }
    Ok(d)
}

fn run_stage2_lm(
    frames: &[Frame],
    arena: &mut TrajArena,
    c: &WindowCtx<'_>,
    disc_ed: bool,
    s: &mut TrajScratch,
) -> (bool, bool, usize, usize, usize) {
    let (roll, lm, (mp, mvt, mr, ma, bw)) = (&mut s.roll, &mut s.lm, c.errs);
    let any_b = roll.full_tape[..c.total].iter().any(|t| t.boost);
    let nopads = !c.base_used_bullet && !c.snap.need_pads(any_b);
    let std_w = if c.pass2 {
        bw || mp >= 0.35 || mvt >= 5.5 || mr >= 0.45_f32.to_radians()
    } else {
        disc_ed
            || bw
            || mp >= SKIP_POS_UU
            || mvt >= SKIP_VEL_TAIL_UUS
            || mr >= SKIP_ROT_RAD
            || ma >= SKIP_ANG_RADS
    };
    let med = !c.pass2
        && !std_w
        && nopads
        && !c.check_ball
        && (mp >= FAST_SKIP_POS_UU
            || mvt >= FAST_SKIP_VEL_TAIL_UUS
            || mr >= FAST_SKIP_ROT_RAD
            || ma >= FAST_SKIP_ANG_RADS);
    let skip_step = if std_w || med || c.was_dirty {
        1
    } else {
        (c.w_valid / 2).max(1)
    };
    let high_err = mp >= HIGH_ERR_POS || mr >= HIGH_ERR_ROT_RAD || bw;
    let (mut w_lm, cap) = match (high_err, med) {
        (true, _) => (c.w_valid, usize::MAX),
        (_, true) => (c.w_valid.min(FAST_POLISH_UPDATES), FAST_POLISH_TICKS),
        _ => (c.w_valid.min(CONT_COMPACT_UPDATES), CONT_COMPACT_TICKS),
    };
    while w_lm > 2 && c.updates[c.i + w_lm] - c.a > cap {
        w_lm -= 1;
    }
    let (end_lm, total_lm) = (c.updates[c.i + w_lm], c.updates[c.i + w_lm] - c.a);
    let (base_tape, base_r) = (&roll.full_tape[..total_lm], &roll.base_rolled[..total_lm]);
    let base_b: &[BallState] = if c.check_ball {
        &roll.base_ball_rolled[..total_lm]
    } else {
        &[]
    };
    let orig_tr_lm = if w_lm == c.w_valid {
        c.orig_tr
    } else {
        orig_rows_transitions(frames, c.p, c.a, end_lm)
    };
    let has_touch_lm = c.check_ball && has_own_ball_contact(frames, c.p, c.b + 1, end_lm);
    lm.ball_targets.retain(|bt| bt.idx < total_lm);
    let mut out = (false, med, w_lm, total_lm, skip_step);
    if !((std_w || med)
        && (!med || total_lm <= FAST_POLISH_TICKS)
        && ground_transitions(c.start_gnd, base_r) == orig_tr_lm)
    {
        return out;
    }
    let l0 = c.l0;
    fill_window_targets(
        frames,
        c.p,
        c.a,
        &c.updates[c.i + 1..=c.i + w_lm],
        base_r,
        None,
        &mut lm.targets,
    );
    let (mut gnd_arr, mut jmp_arr) = ([false; CONT_MAX_TICKS], [false; CONT_MAX_TICKS]);
    let pj = c.prev_ctrl.is_some_and(|x| x.jump);
    for k in 0..total_lm {
        gnd_arr[k] = if k == 0 {
            c.start_gnd
        } else {
            base_r[k - 1].is_on_ground()
        };
        jmp_arr[k] = base_tape[k].jump && !if k == 0 { pj } else { base_tape[k - 1].jump };
    }
    let (gnd_mask, jump_edge_mask) = (&gnd_arr[..total_lm], &jmp_arr[..total_lm]);
    let flip_s = |ok: bool, y: f32| (ok && y.abs() > 0.01).then(|| y.signum());
    let sci = &c.start_car.internals;
    let cancel_sign = flip_s(sci.is_flipping, sci.flip_relative_torque[1])
        .or_else(|| {
            base_r[..l0]
                .iter()
                .find_map(|r| flip_s(r.is_flipping, r.flip_rel_torque.y))
        })
        .unwrap_or(0.0);
    let any_boost = base_tape.iter().any(|t| t.boost);
    let want_air_rot = any_boost
        || gnd_mask.iter().any(|&g| g)
        || bw
        || mr
            >= if med {
                FAST_SKIP_ROT_RAD
            } else {
                0.25_f32.to_radians()
            }
        || ma >= if med { FAST_SKIP_ANG_RADS } else { 0.08 };
    let want_air_t = mp >= 0.20 || mvt >= 4.0;
    let want_ramps = high_err || (nopads && (mp >= FAST_RAMP_POS_UU || mr >= FAST_RAMP_ROT_RAD));
    let one = (c.pass2 && mp < 1.0 && !bw) || med;
    let three = mp >= THREE_ITER_POS || mr >= THREE_ITER_ROT_RAD || bw;
    let lm_iters = if one { 1 } else { 2 + usize::from(three) };
    let (min_lg, min_eg, min_rg) = if med {
        (FAST_MIN_LOSS_GAIN, FAST_MIN_ERR_GAIN, FAST_MIN_REL_GAIN)
    } else {
        (MIN_LOSS_GAIN, MIN_ERR_GAIN, MIN_REL_GAIN)
    };
    let int0_p = build_params_into(
        l0,
        c.l1,
        total_lm,
        base_tape,
        gnd_mask,
        jump_edge_mask,
        c.base_end0.is_on_ground(),
        cancel_sign,
        want_air_rot,
        want_air_t,
        high_err,
        want_ramps,
        &mut lm.params,
    );
    if lm.params.is_empty() || int0_p == 0 {
        return out;
    }
    let Some(base_err) = eval_window_cont(
        base_r,
        &lm.targets,
        base_b,
        &lm.ball_targets,
        c.start_gnd,
        orig_tr_lm,
        &mut lm.res,
    )
    .filter(|&e| e > min_eg) else {
        return out;
    };
    let orig_loss: f32 = lm.res.iter().map(|x| x * x).sum();
    if orig_loss <= min_lg {
        return out;
    }
    s.done.windows_optimized += 1;
    copy_slice(&mut lm.seed_tape, base_tape);
    let (mut best_err, mut base_loss_0) = (base_err, orig_loss);
    let base_ball_end_err = if has_touch_lm {
        ball_body_error(&base_b[total_lm - 1], &frames[end_lm].state.ball.body)
    } else {
        0.0
    };
    let can_seed = gnd_mask[..l0].iter().all(|&g| g)
        && high_err
        && !base_tape[..l0].iter().all(|t| t.boost)
        && (mp >= 0.45 || mvt >= 10.0);
    let mut win = LmWin {
        frames,
        ctx: c,
        roll,
        lm,
        gnd_mask,
        jump_edge_mask,
        orig_tr_lm,
        total_lm,
        has_touch_lm,
        base_ball_end_err,
        need_pads_lm: c.snap.need_pads(any_boost),
        median_polish: med,
    };
    let has_seed = can_seed && win.braking_cliff_seed(arena, &mut best_err, &mut base_loss_0);
    let (has_cont, end_err, end_loss) =
        win.run_loop(arena, (lm_iters, high_err, has_seed), (min_lg, best_err));
    let rel = (base_err - end_err) / base_err.max(1e-4);
    out.0 =
        has_cont && end_err < base_err - min_eg && rel >= min_rg && end_loss < orig_loss - min_lg;
    out
}

#[allow(clippy::too_many_arguments)]
fn write_committed_interval(
    frames: &mut [Frame],
    arena: &mut TrajArena,
    c: &WindowCtx<'_>,
    (lo, hi, next_elig): (usize, usize, bool),
    tape: &[Controls],
    rolled: &[CarState],
    target: &Car,
    write_mid_b: bool,
    masks: &mut EditMasks,
    dirty_at: &mut Option<usize>,
) {
    let new_end = &rolled[rolled.len() - 1];
    let write_hi = next_elig || arena.post_boundary_internals_ok(frames, hi, c.p, new_end);
    for (step, &ctl) in tape.iter().enumerate() {
        if let Some(Some(car)) = frames[lo + step].state.cars.get_mut(c.p) {
            car.controls = ctl;
        }
        if let Some(Some(car)) = frames[lo + step + 1].state.cars.get_mut(c.p) {
            car.previous_controls = ctl;
        }
    }
    write_interval_rows(frames, c.p, lo, hi, rolled, target, write_hi, write_mid_b);
    *dirty_at = (write_hi && internals_shifted(target, new_end)).then_some(hi);
    masks.mark(c.pass2, c.p, lo, hi);
}

#[allow(clippy::too_many_arguments)]
fn commit_window(
    frames: &mut [Frame],
    arena: &mut TrajArena,
    ctx: &WindowCtx<'_>,
    (disc_ed, boost_chg): (bool, bool),
    lm_out: (bool, bool, usize, usize, usize),
    eligible: &[bool],
    s: &mut TrajScratch,
    dirty_at: &mut Option<usize>,
) -> (bool, usize) {
    let (has_cont, med, w_lm, tm, skip) = lm_out;
    let (roll, cont, s1_tape, masks, done) = (
        &mut s.roll,
        &s.lm.cont_tape,
        &mut s.cand_tape,
        &mut s.masks,
        &mut s.done,
    );
    let (l0, l1, c) = (ctx.l0, ctx.l1, ctx.updates[ctx.i + 2]);
    let use_cont = has_cont
        && cont[..l0] != roll.full_tape[..l0]
        && interval_moved(
            &roll.cont_rolled0[..l0],
            &roll.base_rolled[..l0],
            &cont[..l0],
        );
    let (ft, fr) = if use_cont {
        done.intervals_edited += 1;
        (&cont[..tm], &roll.cont_rolled0[..l0])
    } else if disc_ed {
        (&roll.full_tape[..tm], &roll.base_rolled[..l0])
    } else {
        return (false, skip);
    };
    if !boost_chg && !boost_within(fr, &roll.base_rolled[..l0]) {
        return (false, skip);
    }
    write_committed_interval(
        frames,
        arena,
        ctx,
        (ctx.a, ctx.b, ctx.next_elig),
        &ft[..l0],
        fr,
        &ctx.target_b,
        boost_chg && no_boost_pickup(frames, ctx.p, ctx.a, ctx.b),
        masks,
        dirty_at,
    );
    if w_lm < 3
        || ft[l0..l1] == roll.full_tape[l0..l1]
        || has_own_ball_contact(frames, ctx.p, ctx.b, c)
    {
        return (true, 1);
    }
    let (Some(&tc), Some(sb)) = (
        car_at(frames, c, ctx.p),
        arena.snap_from_frame(frames, ctx.b, c, ctx.p),
    ) else {
        return (true, 1);
    };
    arena.begin_window();
    let (len1, cb1) = (
        c - ctx.b,
        min_ball_dist(frames, ctx.p, ctx.b, c) < BALL_GUARD_DIST,
    );
    let cfg = (0, cb1, None, [false, false, false, false, med, false]);
    copy_slice(s1_tape, &roll.full_tape[l0..l1]);
    let (r0, ob1, _) = roll.roll_cand::<false, _>(arena, &sb, s1_tape, cfg, None, |_, _| true);
    std::mem::swap(&mut roll.base_buf, &mut roll.trial_buf);
    if r0 != PrefixRoll::Completed || !interval_same_ok(frames, ctx.p, c, &roll.base_buf[..len1]) {
        return (true, 1);
    }
    let (oe1, otr1) = (
        roll.base_buf[len1 - 1],
        orig_rows_transitions(frames, ctx.p, ctx.b, c),
    );
    let (r1, nb1, _) =
        roll.roll_cand::<false, _>(arena, &sb, &cont[l0..l1], cfg, None, |_, _| true);
    let tb = &roll.trial_buf[..len1];
    let wg1 =
        otr1.0 > 0 && ctx.target_b.body.position[2] > 150.0 && !cont[l0..l1].iter().any(|x| x.jump);
    if r1 == PrefixRoll::Completed
        && interval_moved(tb, &roll.base_buf[..len1], &cont[l0..l1])
        && end_matches_car(&tb[len1 - 1], &tc)
        && ground_window_ok(frames, ctx.p, ctx.b, sb.car.is_on_ground(), otr1, wg1, tb)
        && boost_within(tb, &roll.base_buf[..len1])
        && (!cb1 || ball_untouched_ok(&nb1, &ob1))
        && pareto_end0_ok(&tb[len1 - 1], &oe1, &tc, false, true)
    {
        let ne_c = ctx.i + 2 < eligible.len() && eligible[ctx.i + 2];
        write_committed_interval(
            frames,
            arena,
            ctx,
            (ctx.b, c, ne_c),
            &cont[l0..l1],
            tb,
            &tc,
            false,
            masks,
            dirty_at,
        );
        done.intervals_edited += 1;
        return (true, 2);
    }
    (true, 1)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

    use replicar_format::{ClockPhase, FrameIndex, Period, record as rec};
    use rocketsim::{ActivationState, BoostPadConfig, BoostPadState};

    use super::*;
    use crate::testkit::{
        assert_ball_bits, assert_car_bits, basis_from_up_and_fwd, load_soccar_meshes,
    };

    const REST_Z: f32 = rocketsim::consts::ball::REST_Z;
    const PFX: u8 = 1;
    const BAL: u8 = 2;
    const EXT: u8 = 4;
    const CDS: u8 = 8;

    #[derive(Clone, Copy)]
    enum RefSeed {
        Std,
        SleepBall,
        FlushContacts,
    }

    macro_rules! v { {$x:expr,$y:expr,$z:expr} => { Vec3A::new($x, $y, $z) }; }
    macro_rules! c { {$($f:ident:$val:expr),*} => { Controls { $($f: $val,)* ..Controls::default() } }; }
    macro_rules! mc { {$p:expr,$vel:expr,$up:expr,$fwd:expr,$b:expr} => { mk_car($p, $vel, basis_from_up_and_fwd($up, $fwd), true, $b) }; }
    macro_rules! g { {$p:expr,$vl:expr,$gd:expr,$b:expr} => { mk_car($p, $vl, Mat3A::IDENTITY, $gd, $b) }; }
    macro_rules! z { {$p:expr,$vl:expr,$az:expr,$gd:expr,$b:expr} => { mk_car($p, $vl, Mat3A::from_rotation_z($az), $gd, $b) }; }
    macro_rules! bl { {$p:expr,$vl:expr,$w:expr,$t:expr} => { { let mut b = BallState::DEFAULT; (b.phys.pos, b.phys.vel, b.phys.ang_vel, b.tick_count_since_kickoff) = ($p, $vl, $w, $t); b } }; }
    macro_rules! pm { {$k:expr,$h:expr,$w:expr,$cp:expr} => { Param { kind: $k, lo: 0, hi: $h, prior_w: $w, first_fd_sign: 1.0, cap_roll_no_tag: $cp } }; }
    macro_rules! ed { {$b:expr,$lo:expr,$hi:expr,$f:expr} => { { let mut out = $b.to_vec(); out[$lo..$hi].iter_mut().for_each($f); out } }; }
    macro_rules! s0 { {$tr:expr,$c:expr,$b:expr,$f:expr} => { mk_snap($tr, $c, $b, [0.0; MAX_PADS], 0, 0, $f) }; }
    macro_rules! psn { {$tr:expr,$c:expr,$b:expr,$cds:expr} => { mk_snap($tr, $c, $b, $cds, SOCCAR_NUM_PADS, (1u64 << SOCCAR_NUM_PADS) - 1, true) }; }
    macro_rules! rgm { {$tr:expr,$s:expr,$t:expr,$nb:expr,$co:expr,$bo:expr,$sn:expr,$l0:expr,$g:expr} => { $tr.roll_guarded::<false, _>($s, $t, $nb, RollBufs::new($co, $bo, $sn), $l0, RollMode::Full([0, 0]), $g) }; }
    macro_rules! pgm { {$tr:expr,$s:expr,$b:expr,$sn:expr,$t:expr,$fr:expr,$k:expr,$po:expr,$l0:expr,$g:expr} => { { let kind_u8: u8 = $k; if [$sn.air.len(), $sn.plane.len(), $sn.mesh.len()][usize::from(kind_u8).min(2)] < $t.len() { PrefixRoll::Fallback } else { $tr.try_roll_prefix_guarded::<false, _>($s, $b, $sn, $t, $fr, $po, None, $l0, $g).0 } } }; }
    macro_rules! ap { {$a:expr,$b:expr,$ba:expr,$ex:expr,$tag:expr} => { assert_pair_seq($a, $b, $ba, $ex, $tag); }; }
    macro_rules! ab { {$a:expr,$b:expr,$tag:expr} => { assert_ball_bits($a, $b, $tag); }; }
    macro_rules! ok { {$e:expr} => { assert!($e); }; {$e:expr,$($t:tt)+} => { assert!($e, $($t)+); }; }
    macro_rules! ae { {$a:expr,$b:expr} => { assert_eq!($a, $b); }; {$a:expr,$b:expr,$($t:tt)+} => { assert_eq!($a, $b, $($t)+); }; }
    macro_rules! hb_case { {$bf:expr,$nf:expr,$cs:expr,$ex:expr,$mg:expr,$i:expr} => { chk_hb($bf, $nf, $cs, $ex, $mg, $i); }; }
    macro_rules! bzm { {$sd:expr,$ps:expr,$m:expr,$pm:expr,$st:expr,$r:expr,$uv:expr,$w:expr,$i:expr} => { chk_bzm($sd, $ps, ($m, $pm), ($st, $r), $uv, $w, $i); }; }
    macro_rules! hb_fr { {} => { Frame { frame: FrameIndex(0), frame_row: true, segment: Some(0), replay_time: 0.0, replay_tick: 0, sim_tick: 0, state: rec::State { cars: vec![Some(Car { controls: c!{steer:0.5}, internals: rec::CarInternals { is_on_ground: true, ..Default::default() }, ..Car::default() })], ..Default::default() }, game: rec::Game { period: Period::Regulation, clock_phase: ClockPhase::Running, seconds_remaining: None, overtime_seconds: None, scores: [None, None], events: vec![], stat_events: vec![], ball_contacts: vec![], boost_pickups: vec![] }, updates: rec::Updates::default(), future: None } }; }

    fn mk_car(pos: Vec3A, vel: Vec3A, rot: Mat3A, gnd: bool, boost: f32) -> CarState {
        let mut s = CarState::DEFAULT;
        (s.phys.pos, s.phys.vel, s.phys.rot_mat, s.boost) = (pos, vel, rot, boost);
        s.set_contact_flags(gnd, [gnd; 4]);
        s
    }
    fn mk_void_traj(with_pads: bool, pads: &'static [PadSpec]) -> TrajArena {
        let (hb, mut cfg) = (Hitbox::Octane.config(), ArenaConfig::new(GameMode::TheVoid));
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let ps = with_pads.then(|| ArenaSlot::new(cfg.clone(), rocketsim::Team::Blue, hb, false));
        cfg.mutators.boost_pads_enabled = false;
        let ba = make_ball_arena(cfg.clone(), rocketsim::Team::Blue, hb);
        let mut snap = ArenaSnapshot::new();
        ba.save_snapshot(&mut snap);
        let fp = FastPlaneConfig::new(hb);
        let fast_cfg = FastCfg {
            hb,
            fp,
            mesh: None,
            pads,
            n_pads: 0,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
        };
        let ball = BallCache {
            arena: Some(ba),
            clean_snap: Some(snap),
            ..Default::default()
        };
        TrajArena {
            cfg: fast_cfg,
            pads: ps,
            nopads: ArenaSlot::new(cfg, rocketsim::Team::Blue, hb, false),
            ball,
            bullet_cache: BulletWindowCache::default(),
        }
    }
    fn mk_snap(
        tr: &TrajArena,
        car: CarState,
        ball: BallState,
        pads: [f32; MAX_PADS],
        np: usize,
        mask: u64,
        fast: bool,
    ) -> FrameSnap {
        let fp = fast
            .then(|| select_plane_for_pos(car.phys.pos))
            .flatten()
            .map(|p| FastPlaneCar::new(car, &tr.cfg.fp, p));
        let fm = (fast && fp.is_none())
            .then(|| {
                tr.cfg
                    .mesh
                    .and_then(|w| FastMeshCar::new_refreshed(car, &tr.cfg.fp, w))
            })
            .flatten();
        FrameSnap {
            car,
            sim_tick: 0,
            extra_hit_age: None,
            ball,
            pads,
            n_pads: np,
            use_pads: np > 0 || mask != 0,
            check_pad_mask: mask,
            fast_plane_init: fp,
            fast_mesh_init: fm,
        }
    }
    fn mk_soccar_ref(pads: bool) -> Arena {
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        (cfg.mem_weight_mode, cfg.mutators.demo_mode) =
            (ArenaMemWeightMode::Balanced, DemoMode::Disabled);
        if !pads {
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: v! {0.,0.,-10_000.},
                is_big: false,
            }]);
        }
        let mut a = Arena::new_with_config(cfg);
        if pads {
            (0..restore::EXTRA_HIT_WARMUP_TICKS).for_each(|_| {
                a.step_tick();
            });
        }
        a.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        a
    }
    fn roll_ref(
        a: &mut Arena,
        mut car: CarState,
        ball: BallState,
        cds: Option<&[f32; MAX_PADS]>,
        tape: &[Controls],
        seed: RefSeed,
        rebase: Option<(u64, Option<u64>)>,
    ) -> (Vec<CarState>, Vec<BallState>) {
        let (orig_hit, base_tick) = (car.last_extra_hit_tick, a.tick_count());
        if let Some((_, age)) = rebase {
            car.last_extra_hit_tick = age.and_then(|dt| base_tick.checked_sub(dt));
        }
        match seed {
            RefSeed::FlushContacts => {
                a.seed_car_state(0, car);
                a.refresh_car_contact_state(0);
                a.clear_persistent_manifolds();
                a.set_ball_state(ball);
            }
            RefSeed::SleepBall => {
                a.set_ball_state(ball);
                a.sleep_ball();
                a.clear_persistent_manifolds();
                a.reset_car_transient_contacts(0);
                a.seed_car_state(0, car);
            }
            RefSeed::Std => {
                a.clear_persistent_manifolds();
                a.reset_car_transient_contacts(0);
                a.set_ball_state(ball);
                a.seed_car_state(0, car);
            }
        }
        a.refresh_car_sticky_gate(0);
        if let Some(cs) = cds {
            for (i, &cd) in cs[..SOCCAR_NUM_PADS].iter().enumerate() {
                a.set_boost_pad_state(
                    i,
                    BoostPadState {
                        cooldown: cd,
                        ..Default::default()
                    },
                );
            }
        }
        let (mut cars, mut balls) = (
            Vec::with_capacity(tape.len()),
            Vec::with_capacity(tape.len()),
        );
        for (step, ctrl) in tape.iter().enumerate() {
            a.set_car_controls(0, restore::controls(ctrl));
            a.step_tick();
            let mut st = *a.get_car_state(0);
            if let Some((ss, _)) = rebase {
                st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st.last_extra_hit_tick,
                    base_tick + step as u64 + 1,
                    ss + step as u64 + 1,
                    orig_hit,
                );
            }
            cars.push(st);
            balls.push(*a.get_ball_state());
        }
        (cars, balls)
    }
    fn assert_pair_seq(
        ca: &[CarState],
        cb: &[CarState],
        ba: Option<(&[BallState], &[BallState])>,
        extra: bool,
        tag: &str,
    ) {
        ae! {ca.len(), cb.len(), "{tag} len"}
        for (k, (a, b)) in ca.iter().zip(cb).enumerate() {
            assert_car_bits(a, b, &format!("{tag} {k}"));
            if extra {
                ae! {a.last_extra_hit_tick, b.last_extra_hit_tick, "{tag} {k} extra"}
            }
        }
        if let Some((x, y)) = ba {
            ae! {x.len(), y.len(), "{tag} ball len"}
            for (k, (a, b)) in x.iter().zip(y).enumerate() {
                ab! {a, b, &format!("{tag} {k}")}
            }
        }
    }
    fn chk_hb(bf: [bool; 3], nf: [f32; 4], cs: [f32; 2], ex: [bool; 4], mg: f32, i: usize) {
        let sg = HbPulseSignals {
            start_gnd: true,
            end0_gnd: bf[2],
            hb_active: bf[0],
            hb_near: bf[1],
            lat_speed0: nf[0],
            lat_vel_err: nf[1],
            rot_err0: nf[2].to_radians(),
            ang_err0: nf[3],
        };
        ae! {(sg.may_search(), sg.allow_pulse(cs[0]), sg.allow_pulse(cs[1])), (ex[0], ex[1], ex[2]), "c{i}"}
        if ex[0] {
            ae! {(sg.pulse_min_gain(), sg.relax_pareto_valley(false)), (mg, ex[3]), "g{i}"}
        }
        ok! {!sg.relax_pareto_valley(true), "lock{i}"}
    }
    fn chk_bzm(
        seed: &[Controls],
        ps: &[Param],
        mb: (&[bool], u8),
        st: (&CarState, &[CarState]),
        uv: [f32; 4],
        want: Option<u8>,
        i: usize,
    ) {
        let (mut uo, mut un, mut cur, mut probe, mut scr) = (
            [0.0; MAX_DIM],
            [0.0; MAX_DIM],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        ((uo[0], uo[1]), (un[0], un[1])) = ((uv[0], uv[1]), (uv[2], uv[3]));
        let nj = [false; 4];
        apply_params_into(seed, ps, &uo, mb.0, &nj, &mut cur);
        apply_params_into(seed, ps, &un, mb.0, &nj, &mut probe);
        ae! {broyden_step_zero_mask((seed, &cur, &probe), ps, (&uo, &un), (mb.0, &nj), st.0, st.1, mb.1, &mut scr), want, "case {i}"}
    }

    struct Env {
        traj: TrajArena,
        ra: Arena,
        co: Vec<CarState>,
        bo: Vec<BallState>,
        pc: Vec<CarState>,
        pb: Vec<BallState>,
        sn: FastRollSnaps,
    }
    impl Env {
        fn new(pads: bool) -> Self {
            Self {
                traj: TrajArena::new(Hitbox::Octane, Team::Blue),
                ra: mk_soccar_ref(pads),
                co: Vec::new(),
                bo: Vec::new(),
                pc: Vec::new(),
                pb: Vec::new(),
                sn: FastRollSnaps::default(),
            }
        }
        fn ro(&mut self, s: &FrameSnap, tp: &[Controls], nb: bool) -> (BallState, bool) {
            let (_, be, ua) = rgm! {&mut self.traj, s, tp, nb, &mut self.co, nb.then_some(&mut self.bo), Some(&mut self.sn), None, |_, _| true};
            (be, ua)
        }
        fn ro_p(&mut self, s: &FrameSnap, tp: &[Controls], nb: bool) -> (BallState, bool) {
            let (_, be, ua) = rgm! {&mut self.traj, s, tp, nb, &mut self.pc, nb.then_some(&mut self.pb), None, None, |_, _| true};
            (be, ua)
        }
        fn rg(&mut self, s: &FrameSnap, tp: &[Controls], nb: bool) -> (BallState, bool, bool) {
            let (r, be, ua) = rgm! {&mut self.traj, s, tp, nb, &mut self.co, nb.then_some(&mut self.bo), Some(&mut self.sn), None, |_, _| true};
            (be, ua, r == PrefixRoll::Completed)
        }
        fn pg(
            &mut self,
            s: &FrameSnap,
            tp: &[Controls],
            from: usize,
            kind: u8,
            l0: Option<usize>,
        ) -> PrefixRoll {
            pgm! {&self.traj, s, &self.co, &self.sn, tp, from, kind, &mut self.pc, l0, |_, _| true}
        }
        fn pfx_b(
            &mut self,
            s: &FrameSnap,
            tp: &[Controls],
            from: usize,
            l0: usize,
        ) -> (PrefixRoll, BallState) {
            self.traj.try_roll_prefix_guarded::<false, _>(
                s,
                &self.co,
                &self.sn,
                tp,
                from,
                &mut self.pc,
                Some(&mut self.pb),
                Some(l0),
                |_, b| b.is_some(),
            )
        }
        fn ckpt(
            &mut self,
            s: &FrameSnap,
            tp: &[Controls],
            from: usize,
            uc: bool,
        ) -> (PrefixRoll, BallState) {
            self.traj.try_roll_bullet_saved_guarded::<false, _>(
                s,
                &self.co,
                Some(&self.bo),
                tp,
                from,
                true,
                &mut self.pc,
                Some(&mut self.pb),
                None,
                |_, _| true,
                uc,
            )
        }
        fn cmp(
            &mut self,
            s: &FrameSnap,
            tp: &[Controls],
            seed: RefSeed,
            m: u8,
            tag: &str,
        ) -> (Vec<CarState>, Vec<BallState>) {
            let (cds, rebase) = (
                (m & CDS != 0).then_some(&s.pads),
                (m & EXT != 0).then_some((s.sim_tick, s.extra_hit_age)),
            );
            let (rc, rb) = roll_ref(&mut self.ra, s.car, s.ball, cds, tp, seed, rebase);
            let (ca, bs) = if m & PFX != 0 {
                (&self.pc[..], &self.pb[..])
            } else {
                (&self.co[..], &self.bo[..])
            };
            ap! {ca, &rc, (m & BAL != 0).then_some((bs, &rb[..])), m & EXT != 0, tag}
            (rc, rb)
        }
    }

    #[test]
    fn huber_scale_is_identity_below_knee_and_linearizes_outliers() {
        for x in [0.0, 10.0, HUBER_KNEE] {
            ae! {huber_scale(x, HUBER_KNEE), 1.0}
        }
        let n = 100.0f32;
        ok! {((huber_scale(n, HUBER_KNEE) * n).powi(2) - HUBER_KNEE * (2.0 * n - HUBER_KNEE)).abs() < 1e-3}
    }

    #[test]
    fn apply_params_respects_masks_clamps_and_protects_jump_edges() {
        let mut base = vec![Controls::default(); 6];
        (base[0].throttle, base[3].jump, base[3].pitch) = (0.8, true, -1.0);
        let (gm, jm) = (
            [true, true, false, false, false, false],
            [false, false, false, true, false, false],
        );
        let ps = [
            pm! {ParamKind::Throttle, 6, 0.3, false},
            pm! {ParamKind::Pitch, 6, 0.3, false},
            pm! {ParamKind::Roll, 6, 0.5, true},
        ];
        let (mut u, mut out) = ([0.0f32; MAX_DIM], Vec::new());
        (u[0], u[1], u[2]) = (0.5, 0.4, 0.6);
        apply_params_into(&base, &ps, &u, &gm, &jm, &mut out);
        ok! {(out[0].throttle - 1.0).abs() < 1e-6 && (out[1].throttle - 0.5).abs() < 1e-6}
        ae! {(out[2].throttle, out[0].pitch, out[3].pitch), (0.0, 0.0, -1.0)}
        ok! {(out[2].pitch - 0.4).abs() < 1e-6 && (out[4].pitch - 0.4).abs() < 1e-6 && (out[2].roll - 0.28).abs() < 1e-6}
    }

    #[test]
    fn reusable_roll_into_is_bit_exact_across_repeated_calls() {
        let mut traj = mk_void_traj(true, &[]);
        let snap = s0! {&traj, mk_car(v!{0.,-1000.,400.}, v!{0.,600.,200.}, Mat3A::from_rotation_z(FRAC_PI_2), false, 80.), BallState::default(), false};
        let (tape, mut o1, mut o2) = (
            vec![c! {pitch:-0.2, yaw:0.35, roll:-0.1, boost:true}; 24],
            Vec::new(),
            Vec::new(),
        );
        traj.roll_into(&snap, &tape, &mut o1, None);
        traj.roll_into(&snap, &tape, &mut o2, None);
        ap! {&o1, &o2, None, false, "reuse"}
    }

    #[test]
    fn pareto_end0_locks_p50_vel_boundary_but_allows_safe_valley() {
        let mut base = g! {v!{0.,0.,17.}, v!{500.40,0.,0.}, false, 0.};
        base.phys.ang_vel.z = 0.05;
        let mut tgt = crate::convert::car(&base);
        (tgt.body.velocity, tgt.body.angular_velocity) = ([500.0, 0.0, 0.0], [0.0; 3]);
        let (mut worse, mut valley) = (base, base);
        (worse.phys.vel.x, valley.phys.ang_vel.z) = (500.43, 0.075);
        ok! {!pareto_end0_ok(&worse, &base, &tgt, false, true)}
        ok! {pareto_end0_ok(&valley, &base, &tgt, false, true) && !pareto_end0_ok(&valley, &base, &tgt, false, false)}
    }

    #[test]
    fn interval_moved_rejects_ground_noop_and_keeps_air_or_material_delta() {
        let a = g! {v!{100.,200.,17.01}, v!{2200.,0.,0.}, true, 0.};
        let (mut tiny, mut moved, mut air) = (a, a, a);
        (tiny.phys.pos.x, tiny.phys.vel.x, moved.phys.pos.x) = (
            a.phys.pos.x + 0.001,
            a.phys.vel.x + 0.03,
            a.phys.pos.x + 0.01,
        );
        air.set_contact_flags(false, [false; 4]);
        let (gc, bc) = ([c! {throttle:1.}], [c! {throttle:1., boost:true}]);
        ok! {!interval_moved(&[tiny], &[a], &gc) && interval_moved(&[tiny], &[a], &bc)}
        ok! {interval_moved(&[moved], &[a], &gc) && interval_moved(&[air], &[air], &gc)}
    }

    #[test]
    fn arena_nopads_matches_pads_bit_for_bit_in_void() {
        let mut traj = mk_void_traj(true, &[]);
        let snap_np = s0! {&traj, g!{v!{0.,-500.,400.}, v!{0.,900.,0.}, false, 50.}, BallState::default(), false};
        let snap_p = FrameSnap {
            use_pads: true,
            ..snap_np
        };
        let (tape, mut op, mut onp) = (
            vec![c! {throttle:1., pitch:0.25, boost:true}; 12],
            Vec::new(),
            Vec::new(),
        );
        traj.roll_into(&snap_p, &tape, &mut op, None);
        traj.roll_into(&snap_np, &tape, &mut onp, None);
        ap! {&op, &onp, None, false, "void_pads"}
    }

    #[test]
    fn probe_has_zero_physics_effect_matches_rocketsim_dead_channels() {
        let gnd = g! {v!{0.,0.,17.01}, v!{1500.,0.,0.}, true, 0.};
        let base = vec![c! {throttle:1., steer:0.2}; 4];
        let gr = vec![gnd; 4];
        for (f, dead) in [
            (
                (|x: &mut Controls| x.throttle = 0.85) as fn(&mut Controls),
                true,
            ),
            (|x| x.throttle = -0.2, false),
            (|x| x.pitch = 0.5, true),
            (|x| x.steer = 0.3, false),
        ] {
            ae! {probe_has_zero_physics_effect(&gnd, &gr, &base, &ed!{base, 0, 4, f}, 0, 4), dead}
        }
        let mut air = g! {v!{0.,0.,500.}, v!{800.,0.,0.}, false, 50.};
        (air.is_boosting, air.flip_time) = (true, 0.2);
        let ab = vec![c! {throttle:1., boost:true}; 4];
        let at = ed! {ab, 1, 2, |x| (x.throttle, x.steer, x.pitch) = (-0.5, 0.6, 0.4)};
        ok! {probe_has_zero_physics_effect(&air, &vec![air; 4], &ab, &at, 0, 4)}
        air.flip_time = 0.35;
        ok! {!probe_has_zero_physics_effect(&air, &vec![air; 4], &ab, &at, 0, 4)}
        let mut unst = air;
        (unst.flip_time, unst.is_flipping, unst.has_flipped) = (0., false, false);
        let mut ur = vec![unst; 4];
        for (k, st) in ur.iter_mut().enumerate() {
            st.flip_time = (k + 1) as f32 * rocketsim::consts::TICK_TIME;
        }
        ok! {!probe_has_zero_physics_effect(&unst, &ur, &ab, &at, 1, 4)}
    }

    #[test]
    fn free_air_prefix_skip_preserves_unstarted_flip_clock_and_boost_bits() {
        let mut traj = mk_void_traj(false, &[]);
        let snap =
            s0! {&traj, g!{v!{0.,0.,900.}, v!{400.,0.,200.}, false, 47.3}, parked_ball(), false};
        let base_t = vec![c! {boost:true}; 12];
        let (mut bo, mut po, mut fo) = (Vec::new(), Vec::new(), Vec::new());
        let mut sn = FastRollSnaps::default();
        let (_, _, ua) = rgm! {&mut traj, &snap, &base_t, false, &mut bo, None, Some(&mut sn), None, |_, _| true};
        ok! {ua && sn.air.len() == 12}
        let pt = ed! {base_t, 4, 12, |x| x.pitch = 0.8};
        ae! {pgm!{&traj, &snap, &bo, &sn, &pt, 4, 0, &mut po, None, |_, _| true}, PrefixRoll::Completed}
        let (_, _, fa) =
            rgm! {&mut traj, &snap, &pt, false, &mut fo, None, None, None, |_, _| true};
        ok! {fa && (fo[11].phys.ang_vel - bo[11].phys.ang_vel).length() > 0.5}
        ap! {&po, &fo, None, false, "air_pfx"}
    }

    #[test]
    fn hb_pulse_gating_rejects_plain_turns_and_gates_unobserved_slip() {
        let (dm, di, b) = (
            DISC_MIN_GAIN,
            DISC_HB_INVENT_MIN_GAIN,
            [80.0, 10.0, 0.4, 0.10],
        );
        let (ok_r, ok_s, bad_g) = (
            [true, false, true, true],
            [true, false, true, false],
            [false, false, false, true],
        );
        hb_case! {[false, false, true], b, [0.55, 1.50], [false; 4], di, 0}
        hb_case! {[false, true, true], b, [0.45, 0.50], ok_r, dm, 1}
        hb_case! {[true, false, true], b, [0.0, 0.10], [true; 4], dm, 2}
        hb_case! {[true, false, false], b, [2.0, 2.0], bad_g, dm, 3}
        hb_case! {[false, false, true], [185.0, 10.0, 0.4, 0.10], [0.85, 0.90], ok_s, di, 4}
        hb_case! {[false, false, true], [80.0, 30.0, 1.1, 0.30], [1.50, 1.50], [false; 4], di, 5}
        hb_case! {[false, false, true], [80.0, 24.0, 2.0, 0.50], [1.50, 1.50], [false; 4], di, 6}
        hb_case! {[false, false, true], [80.0, 26.0, 1.3, 0.10], [0.85, 0.90], ok_s, di, 7}
        hb_case! {[false, false, true], [80.0, 26.0, 0.4, 0.36], [0.85, 0.90], ok_s, di, 8}
        let mut frames = vec![hb_fr! {}; 30];
        let nb = |fs: &[Frame]| has_nearby_handbrake(fs, 0, 10, 16);
        let set_c = |fs: &mut [Frame], i: usize, hb: bool, val: f32| {
            let x = fs[i].state.cars[0].as_mut().unwrap();
            (x.controls.handbrake, x.internals.handbrake_value) = (hb, val);
        };
        ok! {!nb(&frames)}
        set_c(&mut frames, 3, true, 0.0);
        set_c(&mut frames, 23, false, 0.5);
        set_c(&mut frames, 12, false, 0.01);
        ok! {!nb(&frames)}
        set_c(&mut frames, 22, true, 0.0);
        ok! {nb(&frames)}
        set_c(&mut frames, 22, false, 0.0);
        set_c(&mut frames, 4, false, 0.02);
        ok! {nb(&frames)}
        frames[4].segment = None;
        ok! {!nb(&frames)}
        frames[19].segment = Some(1);
        set_c(&mut frames, 19, true, 0.0);
        ok! {!nb(&frames)}
        frames[19].segment = Some(0);
        ok! {nb(&frames)}
        ok! {!has_nearby_handbrake(&frames, 0, frames.len(), frames.len() + 2) && !has_nearby_handbrake(&[], 0, 0, 0)}
    }

    #[test]
    fn stage1_prefix_snapshot_rollout_is_bit_exact_for_plane_and_air() {
        let mut traj = mk_void_traj(false, &[]);
        let (mut bo, mut po, mut fo, mut ao) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut sn = FastRollSnaps::default();
        macro_rules! chk_abt { {$s:expr,$base:expr,$t:expr,$f:expr,$k:expr,$l0:expr,$tag:expr} => { {
            ae!{pgm!{&traj, $s, $base, &sn, $t, $f, $k, &mut po, Some($l0), |c0, _| c0.len() == $l0}, PrefixRoll::Completed, "{}", $tag}
            ae!{rgm!{&mut traj, $s, $t, false, &mut fo, None, None, Some($l0), |_, _| true}.0, PrefixRoll::Completed, "{}", $tag}
            ap!{&po, &fo, None, false, $tag}
            let ab = pgm!{&traj, $s, $base, &sn, $t, $f, $k, &mut ao, Some($l0), |c0, _| { assert_eq!(c0.len(), $l0); false }};
            ae!{ab, PrefixRoll::AbortedAtGuard, "{}_abt", $tag}
            ap!{&ao, &fo[..$l0], None, false, &format!("{}_abt", $tag)}
        } }; }
        let gnd = g! {v!{0.,0.,17.01}, v!{900.,0.,0.}, true, 55.};
        let mut gs = s0! {&traj, gnd, parked_ball(), false};
        gs.fast_plane_init = Some(FastPlaneCar::new(
            gnd,
            &traj.cfg.fp,
            select_plane_for_pos(gnd.phys.pos).expect("floor"),
        ));
        let gb = vec![c! {throttle:1., steer:0.45}; 24];
        let (_, _, ua) =
            rgm! {&mut traj, &gs, &gb, false, &mut bo, None, Some(&mut sn), None, |_, _| true};
        ok! {!ua && sn.plane.len() == 24}
        chk_abt! {&gs, &bo, &ed!{gb, 4, 8, |x| x.handbrake = true}, 4, 1, 10, "hb_pfx"}
        ok! {fo[7].handbrake_val > 0.0 && fo[23].phys.pos != bo[23].phys.pos}
        let bt = ed! {gb, 5, 9, |x| x.boost = true};
        ae! {pgm!{&traj, &gs, &bo, &sn, &bt, 5, 1, &mut po, Some(10), |_, _| true}, PrefixRoll::Completed}
        ae! {rgm!{&mut traj, &gs, &bt, false, &mut fo, None, None, Some(10), |_, _| true}.0, PrefixRoll::Completed}
        ok! {fo[8].is_boosting && fo[8].boost < bo[8].boost}
        ap! {&po, &fo, None, false, "gnd_boost_pfx"}

        let asnp =
            s0! {&traj, g!{v!{0.,0.,900.}, v!{400.,0.,200.}, false, 60.}, parked_ball(), false};
        let ab = vec![c! {pitch:0.25, yaw:-0.15}; 20];
        let mut abo = Vec::new();
        let (_, _, ua2) =
            rgm! {&mut traj, &asnp, &ab, false, &mut abo, None, Some(&mut sn), None, |_, _| true};
        ok! {ua2 && sn.air.len() == 20}
        chk_abt! {&asnp, &abo, &ed!{ab, 3, 8, |x| x.boost = true}, 3, 0, 8, "air_pfx"}
        ok! {fo[7].is_boosting && fo[19].phys.pos != abo[19].phys.pos}
    }

    #[test]
    fn prefix_snapshot_falls_back_when_boost_flips_on_without_pad_check() {
        const RAD: f32 = rocketsim::consts::boost_pads::CYL_RAD_SMALL + 2.0;
        static PADS: [PadSpec; 1] = [PadSpec {
            pos: Vec3A::new(0., 0., 70.),
            sweep_z: 70. - 5.92,
            rad_sq: RAD * RAD,
        }];
        let mut traj = mk_void_traj(true, &PADS);
        let (mut bo, mut po, mut sn) = (Vec::new(), Vec::new(), FastRollSnaps::default());
        macro_rules! chk { {$s:expr,$cs:expr,$tp:expr,$alt:expr,$bt:expr,$kind:expr} => { {
            let k: u8 = $kind;
            let len_of = |q: &FastRollSnaps| if k == 1 { q.plane.len() } else { q.air.len() };
            let (_, _, ua) = rgm!{&mut traj, &$s, $tp, false, &mut bo, None, Some(&mut sn), None, |_, _| true};
            ok!{ua == (k == 0) && len_of(&sn) == 12 && !sn.pads_checked}
            let (f0, t0) = next_pad_sweep($s.car.phys.pos, bo[0].phys.pos, None);
            ok!{state_touches_active_pad(&PADS, 1, f0, t0, bo[0].phys.pos.z) && bo[4].phys.pos.x > RAD}
            ae!{pgm!{&traj, &$s, &bo, &sn, $alt, 6, k, &mut po, Some(10), |_, _| true}, PrefixRoll::Completed}
            ae!{pgm!{&traj, &$s, &bo, &sn, $bt, 6, k, &mut po, Some(10), |_, _| true}, PrefixRoll::Fallback}
            let (_, _, uac) = rgm!{&mut traj, &$cs, $tp, false, &mut bo, None, Some(&mut sn), None, |_, _| true};
            ok!{uac == (k == 0) && len_of(&sn) == 12 && sn.pads_checked}
            ae!{pgm!{&traj, &$cs, &bo, &sn, $bt, 6, k, &mut po, Some(10), |_, _| true}, PrefixRoll::Completed}
            rgm!{&mut traj, &$s, $bt, false, &mut bo, None, Some(&mut sn), None, |_, _| true};
            ok!{len_of(&sn) == 0 && !sn.pads_checked}
        } }; }
        let mut gnd = g! {v!{RAD-10.,0.,17.01}, v!{900.,0.,0.}, true, 100.};
        gnd.is_boosting = false;
        let pl = select_plane_for_pos(gnd.phys.pos).expect("floor plane");
        let mut gs = mk_snap(&traj, gnd, parked_ball(), [0.0; MAX_PADS], 0, 1, false);
        gs.fast_plane_init = Some(FastPlaneCar::new(gnd, &traj.cfg.fp, pl));
        let mut gclr = gnd;
        (gclr.phys.pos.x, gclr.boost) = (RAD + 30.0, 99.0);
        let mut gcs = mk_snap(&traj, gclr, parked_ball(), [0.0; MAX_PADS], 0, 1, false);
        gcs.fast_plane_init = Some(FastPlaneCar::new(gclr, &traj.cfg.fp, pl));
        let gt = vec![c! {throttle:1.}; 12];
        chk! {gs, gcs, &gt, &ed!{gt, 6, 10, |x| x.handbrake = true}, &ed!{gt, 6, 10, |x| x.boost = true}, 1}
        let mut air = g! {v!{RAD-10.,0.,110.}, v!{900.,0.,80.}, false, 100.};
        air.is_boosting = false;
        let asnp = mk_snap(&traj, air, parked_ball(), [0.0; MAX_PADS], 0, 1, false);
        let mut aclr = air;
        (aclr.phys.pos.x, aclr.boost) = (RAD + 30.0, 99.0);
        let (ac_s, at) = (
            FrameSnap { car: aclr, ..asnp },
            vec![Controls::default(); 12],
        );
        chk! {asnp, ac_s, &at, &ed!{at, 6, 12, |x| x.yaw = 0.4}, &ed!{at, 6, 10, |x| x.boost = true}, 0}
        (sn.pads_checked, sn.ball_clear_exact) = (true, true);
        sn.clear();
        ok! {!sn.pads_checked && !sn.ball_clear_exact}
    }

    #[test]
    fn exact_ball_cache_matches_one_car_soccar_bit_for_bit() {
        if !load_soccar_meshes() {
            return;
        }
        let mut h = Env::new(false);
        let bouncing = bl! {v!{-200.,0.,140.}, v!{-1800.,200.,-500.}, v!{1.2,-0.8,0.4}, 42};
        let rolling = bl! {v!{-200.,0.,REST_Z}, v!{-1800.,150.,0.}, v!{0.,0.,0.5}, 99};
        let (gnd, air) = (
            g! {v!{260.,0.,17.01}, v!{450.,0.,0.}, true, 55.},
            g! {v!{260.,0.,500.}, v!{400.,0.,200.}, false, 60.},
        );
        let (gt, at) = (
            vec![c! {throttle:0.25, steer:0.15}; 36],
            vec![c! {pitch:0.25, yaw:-0.2, roll:0.1}; 36],
        );
        for (name, ball, bounce) in [("bouncing", bouncing, true), ("rolling", rolling, false)] {
            h.traj.ball.key = None;
            h.traj.ball.states.clear();
            ok! {matches!(BallClearance::new(&gnd, &ball, 36, false, false), BallClearance::Expanding { .. })}
            let gs = s0! {&h.traj, gnd, ball, true};
            let _ = h.ro(&gs, &gt[..18], true);
            ae! {(h.traj.ball.states.len(), h.sn.plane.len()), (19, 18)}
            let (be, ua) = h.ro(&gs, &gt, true);
            ok! {!ua && h.sn.plane.len() == 36 && h.sn.ball_clear_exact && h.traj.ball.states.len() == 37}
            if bounce {
                ok! {h.bo.iter().any(|b| b.phys.vel.z > 0.0)}
            }
            let (rc, rb) = h.cmp(&gs, &gt, RefSeed::Std, BAL, &format!("{name} gnd"));
            ab! {&be, &rb[35], &format!("{name} gnd_end")}
            let (_, ua_nb) = h.ro(&gs, &gt, false);
            ok! {!ua_nb && h.sn.plane.len() == 36 && h.sn.ball_clear_exact}
            ap! {&h.co, &rc, None, false, &format!("{name} gnd_nb")}
            let hb_t = ed! {gt, 10, 16, |x| x.handbrake = true};
            ae! {h.pg(&gs, &hb_t, 10, 1, Some(16)), PrefixRoll::Completed}
            h.cmp(&gs, &hb_t, RefSeed::Std, PFX, &format!("{name} gnd_pfx"));
            h.traj.ball.key = None;
            ae! {h.pg(&gs, &hb_t, 10, 1, Some(16)), PrefixRoll::Fallback}
            ok! {matches!(BallClearance::new(&air, &ball, 36, false, false), BallClearance::Expanding { .. })}
            let asnp = s0! {&h.traj, air, ball, false};
            let (abe, ua2) = h.ro(&asnp, &at, true);
            ok! {ua2 && h.sn.air.len() == 36 && h.sn.ball_clear_exact && h.traj.ball.states.len() == 37}
            let (_, rab) = h.cmp(&asnp, &at, RefSeed::Std, BAL, &format!("{name} air"));
            ab! {&abe, &rab[35], &format!("{name} air_end")}
            let ac = ed! {at, 10, 18, |x| x.yaw = 0.45};
            ae! {h.pg(&asnp, &ac, 10, 0, Some(16)), PrefixRoll::Completed}
            h.cmp(&asnp, &ac, RefSeed::Std, PFX, &format!("{name} air_pfx"));
        }
    }

    #[test]
    fn broyden_step_zero_mask_handles_clamps_sub_lsb_and_zero_effect_wakeup() {
        let gp = [
            pm! {ParamKind::Steer, 4, 0.25, false},
            pm! {ParamKind::Throttle, 4, 0.25, false},
        ];
        let ap = [
            pm! {ParamKind::Pitch, 4, 0.30, false},
            pm! {ParamKind::Yaw, 4, 0.30, false},
        ];
        let gnd = g! {v!{0.,0.,17.01}, v!{1500.,0.,0.}, true, 0.};
        let mut air = g! {v!{0.,0.,500.}, Vec3A::ZERO, false, 0.};
        (air.has_flipped, air.flip_time) = (true, 0.1);
        let (gr, ar, gm, am) = (vec![gnd; 4], vec![air; 4], [true; 4], [false; 4]);
        let (s_pin, s_z, s_clip) = (
            vec![c! {throttle:1.}; 4],
            vec![Controls::default(); 4],
            vec![c! {steer:0.8}; 4],
        );
        bzm! {&s_pin, &gp, &gm, 0, &gnd, &gr, [0.0, 0.2, 0.15, 0.4], Some(2), 0}
        bzm! {&s_clip, &gp, &gm, 0, &gnd, &gr, [0.0, 0.0, 0.5, 0.0], None, 1}
        bzm! {&s_z, &gp, &gm, 0, &gnd, &gr, [0.0, 0.0, 0.2, 0.001], Some(2), 2}
        bzm! {&s_pin, &gp, &gm, 2, &gnd, &gr, [0.0, 0.0, 0.1, -1.0], None, 3}
        bzm! {&s_z, &ap, &am, 1, &air, &ar, [0.2, 0.0, 0.1, 0.2], Some(1), 4}
    }

    #[test]
    fn probe_has_zero_physics_effect_detects_asymmetric_negated_pitch() {
        ae! {quantize_axis_byte(0.5), quantize_axis_byte(0.505)}
        assert_ne!(quantize_axis_byte(-0.5), quantize_axis_byte(-0.505));
        ae! {quantize_axis_byte(f32::NAN), quantize_axis_byte(1.0)}
        let mut flip = g! {v!{0.,0.,500.}, v!{800.,0.,0.}, false, 0.};
        (flip.is_flipping, flip.has_flipped, flip.flip_time) = (true, true, 0.15);
        let (base, sa, one_t) = (
            vec![c! {pitch:0.5}; 4],
            vec![c! {steer:0.5}; 4],
            vec![c! {throttle:1.}; 4],
        );
        let (probe, nan_t) = (
            ed! {base, 1, 2, |x| x.pitch = 0.505},
            ed! {one_t, 1, 2, |x| x.throttle = f32::NAN},
        );
        ok! {!tapes_equal_quantized(&base, &probe) && !probe_has_zero_physics_effect(&flip, &vec![flip; 4], &base, &probe, 0, 4)}
        ok! {tapes_equal_quantized(&sa, &ed!{sa, 1, 2, |x| x.steer = 0.505})}
        let gnd = g! {v!{0.,0.,17.01}, v!{1500.,0.,0.}, true, 0.};
        let gnd_r = vec![gnd; 4];
        ok! {probe_has_zero_physics_effect(&gnd, &gnd_r, &base, &probe, 0, 4)}
        ok! {!tapes_equal_quantized(&one_t, &nan_t) && tapes_equal_quantized(&nan_t, &nan_t)}
        ok! {!probe_has_zero_physics_effect(&gnd, &gnd_r, &one_t, &nan_t, 0, 4)}
    }

    #[test]
    fn ball_arena_matches_one_car_soccar_on_multi_static_seam_bounces() {
        if !load_soccar_meshes() {
            return;
        }
        let mut h = Env::new(false);
        ok! {h.traj.ball.arena.is_none()}
        h.traj.ensure_ball_cache(
            bl! {v!{-3900.,-4000.,120.}, v!{-1200.,-1200.,-300.}, Vec3A::ZERO, 0},
            16,
        );
        ok! {h.traj.ball.arena.is_some()}
        h.traj.ensure_ball_cache(
            bl! {v!{0.,4900.,1950.}, v!{300.,900.,400.}, Vec3A::ZERO, 0},
            12,
        );
        let dummy = h
            .traj
            .ball
            .arena
            .as_ref()
            .expect("ensured")
            .get_car_state(0);
        ok! {dummy.is_demoed && dummy.demo_respawn_timer.to_bits() == 1.0e9f32.to_bits()}
        ae! {dummy.phys.pos.to_array().map(f32::to_bits), [0.0f32, 20_000.0, 1000.0].map(f32::to_bits)}
        let far = g! {v!{-500.,-2000.,17.01}, Vec3A::ZERO, true, 55.};
        let seams = [
            (
                "side_ramp_y0_seam",
                bl! {v!{3300.,0.,150.}, v!{2200.,15.,-240.}, v!{0.3,1.4,-0.5}, 0},
                50,
            ),
            (
                "corner_side_seam",
                bl! {v!{2200.,3100.,220.}, v!{3800.,1400.,-450.}, v!{-0.8,0.6,1.1}, 0},
                64,
            ),
        ];
        for (tag, ball, steps) in seams {
            let tape = vec![Controls::default(); steps];
            let (be, ua) = h.ro(&s0! {&h.traj, far, ball, true}, &tape, true);
            ok! {!ua && h.sn.plane.len() == steps && h.bo.iter().any(|b| b.phys.vel.z > 0.0), "{tag}"}
            let mut ra = mk_soccar_ref(false);
            let (_, rb) = roll_ref(&mut ra, far, ball, None, &tape, RefSeed::Std, None);
            for (k, (a, b)) in h.bo.iter().zip(&rb).enumerate() {
                ab! {a, b, &format!("{tag} {k}")}
            }
            ab! {&be, &rb[steps - 1], &format!("{tag} end")}
        }
        let direct = bl! {v!{3900.,0.,96.}, v!{1600.,10.,-400.}, v!{0.2,0.9,-0.3}, 0};
        h.traj.ensure_ball_cache(direct, 24);
        let mut fresh = TrajArena::new(Hitbox::Octane, Team::Blue);
        fresh.ensure_ball_cache(direct, 24);
        let (_, rb) = roll_ref(
            &mut h.ra,
            far,
            direct,
            None,
            &[Controls::default(); 24],
            RefSeed::FlushContacts,
            None,
        );
        for k in 1..=24 {
            ab! {&h.traj.ball.states[k], &fresh.ball.states[k], &format!("df {k}")}
            ab! {&h.traj.ball.states[k], &rb[k - 1], &format!("direct_ref {k}")}
        }
        ok! {h.traj.ball.states[1..=24].iter().any(|b| b.phys.vel.z > 0.0)}
    }

    #[test]
    fn wants_deactivation_overlapping_aabb_falls_back_to_bullet_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let (mut h, tape) = (Env::new(false), vec![Controls::default(); 4]);
        let (act, wants) = (ActivationState::Active, ActivationState::WantsDeactivation);
        let gnd = g! {v!{-145.,128.,17.01}, Vec3A::ZERO, true, 0.};
        let mut gw = bl! {v!{0.,0.,REST_Z}, v!{15.,0.,0.}, Vec3A::ZERO, 0};
        (gw.activation_state, gw.deactivation_time) = (wants, 2.05);
        ok! {(gnd.phys.pos - gw.phys.pos).length() > EXACT_BALL_CLEAR_R}
        let gd = BallState {
            activation_state: act,
            deactivation_time: 2.0,
            ..gw
        };
        let air = g! {v!{-152.,130.,368.}, Vec3A::ZERO, false, 0.};
        let mut aw = bl! {v!{0.,0.,500.}, v!{10.,0.,0.}, Vec3A::ZERO, 0};
        (aw.activation_state, aw.deactivation_time) = (wants, 2.05);
        ok! {(air.phys.pos - aw.phys.pos).length() > 235.0}
        let ad = BallState {
            activation_state: act,
            deactivation_time: 2.0,
            ..aw
        };
        for (tag, car, ball, awake_tick, is_gnd) in [
            ("gnd_tick0_wants", gnd, gw, 0usize, true),
            ("gnd_delayed_wants", gnd, gd, 1usize, true),
            ("air_tick0_wants", air, aw, 0usize, false),
            ("air_delayed_wants", air, ad, 1usize, false),
        ] {
            let snap = s0! {&h.traj, car, ball, is_gnd};
            let (be, ua, ok) = h.rg(&snap, &tape, true);
            ok! {ok && !ua && h.sn.plane.is_empty() && h.sn.air.is_empty(), "{tag}"}
            let (_, rb) = h.cmp(&snap, &tape, RefSeed::Std, BAL, tag);
            ae! {rb[awake_tick].activation_state, wants, "{tag}"}
            ab! {&be, &rb[3], &format!("{tag} end")}
        }
        for (car, del, is_gnd, kind) in [(gnd, gd, true, 1u8), (air, ad, false, 0u8)] {
            let fs = s0! {&h.traj, car, parked_ball(), is_gnd};
            let (_, ua) = h.ro(&fs, &tape, false);
            ae! {ua, kind == 0}
            h.traj.ensure_ball_cache(del, 4);
            for ball in [if is_gnd { gw } else { aw }, del] {
                ae! {h.pg(&FrameSnap { ball, ..fs }, &tape, 2, kind, None), PrefixRoll::Fallback}
            }
        }
    }

    #[test]
    fn traj_arena_fast_mesh_and_plane_promotion_match_bullet_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let mut h = Env::new(false);
        ok! {h.traj.cfg.is_soccar && h.traj.cfg.mesh.is_some()}
        let cup = v! {-FRAC_1_SQRT_2,-FRAC_1_SQRT_2,0.};
        let crot = basis_from_up_and_fwd(cup, v! {-FRAC_1_SQRT_2,FRAC_1_SQRT_2,0.25});
        let thr_t = vec![c! {throttle:1.}; 24];
        macro_rules! mcase { {$tag:expr,$car:expr,$st:expr,$n:expr,$mm:expr} => { {
            let snap = s0!{&h.traj, $car, parked_ball(), true};
            ok!{snap.fast_plane_init.is_none() && snap.fast_mesh_init.is_some(), "{}", $tag}
            let tape = ed!{thr_t[..$n], 0, $n, |x| x.steer = $st};
            let (_, ua, ok) = h.rg(&snap, &tape, false);
            ok!{ok && !ua, "{}", $tag}
            if $tag == "backwall" { ok!{h.sn.mesh.len() == 24 && h.sn.plane.is_empty() && h.sn.air.is_empty()} }
            let (rc, _) = h.cmp(&snap, &tape, RefSeed::SleepBall, 0, $tag);
            if let Some(mm) = $mm {
                let ml = (1..=tape.len()).rev().find(|&n| { let _ = h.rg(&snap, &tape[..n], false); h.sn.mesh.len() == n }).unwrap_or(0);
                ok!{ml >= mm, "{} mesh len {ml}", $tag}
                ap!{&h.co[..ml], &rc[..ml], None, false, &format!("{}_m", $tag)}
                if $tag == "ramp" {
                    let rf = ml / 2;
                    let rcand = ed!{tape[..ml], rf, ml, |x| x.throttle = 0.4};
                    ae!{h.pg(&snap, &rcand, rf, 2, Some(rf + 1)), PrefixRoll::Completed}
                    h.cmp(&snap, &rcand, RefSeed::SleepBall, PFX, "ramp_pfx");
                    ae!{pgm!{&h.traj, &snap, &h.co, &h.sn, &rcand, rf, 2, &mut h.pc, Some(rf + 1), |_, _| false}, PrefixRoll::AbortedAtGuard}
                }
            }
        } }; }
        mcase! {"backwall", mc!{v!{1750.,5099.,650.}, v!{200.,0.,900.}, Vec3A::NEG_Y, v!{0.25,0.,1.}, 80.}, 0.2, 24, Some(24usize)}
        mcase! {"corner", mk_car(v!{3532.,4532.,820.} + cup * 21.0, crot.x_axis * 800.0, crot, true, 80.), 0.15, 24, Some(12usize)}
        mcase! {"ramp", mc!{v!{3920.,0.,36.}, v!{700.,0.,220.}, v!{-0.297,0.,0.955}, v!{0.955,0.,0.297}, 80.}, 0.0, 24, Some(6usize)}
        mcase! {"goal_sidewall", mc!{v!{875.,5480.,320.}, v!{0.,500.,100.}, Vec3A::NEG_X, v!{0.,1.,0.2}, 60.}, 0.0, 20, Some(10usize)}
        mcase! {"goal_floor", mc!{v!{-180.,5450.,25.}, v!{250.,550.,0.}, v!{0.,-0.039,0.999}, v!{0.4,0.9,0.}, 60.}, 0.0, 20, None::<usize>}
        let p_snap =
            s0! {&h.traj, g!{v!{3540.,0.,20.}, v!{1150.,0.,0.}, true, 80.}, parked_ball(), true};
        ok! {p_snap.fast_plane_init.is_some() && p_snap.fast_mesh_init.is_none()}
        let p_t = vec![c! {throttle:1.}; 55];
        let (_, ua, ok) = h.rg(&p_snap, &p_t, false);
        ok! {ok && !ua}
        let (p_ref, _) = h.cmp(&p_snap, &p_t, RefSeed::SleepBall, 0, "promo_55");
        let (_, _, ok16) = h.rg(&p_snap, &p_t[..16], false);
        ok! {ok16 && select_plane_for_pos(h.co[15].phys.pos).is_none() && h.sn.mesh.len() == 16 && h.sn.plane.is_empty() && h.sn.air.is_empty()}
        ap! {&h.co, &p_ref[..16], None, false, "promo_16"}
        let p_cand = ed! {p_t[..16], 8, 16, |x| x.steer = 0.25};
        ae! {h.pg(&p_snap, &p_cand, 8, 2, None), PrefixRoll::Completed}
        h.cmp(&p_snap, &p_cand, RefSeed::SleepBall, PFX, "promo_pfx");

        let s_snap =
            s0! {&h.traj, g!{v!{3520.,0.,17.01}, v!{600.,0.,0.}, true, 80.}, parked_ball(), true};
        let s_base = vec![c! {throttle:-1.}; 20];
        let _ = h.ro(&s_snap, &s_base, false);
        ok! {s_snap.fast_plane_init.is_some() && h.sn.plane.len() == 20 && h.sn.mesh.is_empty()}
        let s_cand = ed! {s_base, 4, 20, |x| (x.throttle, x.boost) = (1.0, true)};
        ae! {h.pg(&s_snap, &s_cand, 4, 1, None), PrefixRoll::Completed}
        ok! {select_plane_for_pos(h.pc[19].phys.pos).is_none()}
        h.cmp(&s_snap, &s_cand, RefSeed::SleepBall, PFX, "suffix_promo");
    }

    #[test]
    fn traj_arena_fast_pads_and_prefix_resume_match_bullet_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let (mut h, zc) = (Env::new(true), [0.0f32; MAX_PADS]);
        let ss = psn! {&h.traj, z!{v!{0.,-1244.,17.01}, v!{0.,1100.,0.}, FRAC_PI_2, true, 45.}, bl!{v!{260.,-1024.,105.}, v!{0.,0.,-400.}, Vec3A::ZERO, 0}, zc};
        let st = vec![c! {throttle:1., boost:true}; 20];
        let (be, ua, ok) = h.rg(&ss, &st, true);
        ok! {ok && !ua && h.sn.plane.len() == 20 && h.sn.pads.len() == 20 && h.sn.pads_checked && h.sn.ball_clear_exact && h.sn.pads[19].picked_up_any()}
        ok! {h.co.windows(2).any(|w| w[1].boost > w[0].boost)}
        let (_, rb) = h.cmp(&ss, &st, RefSeed::Std, BAL | CDS, "small_pad");
        ab! {&be, &rb[19], "small_pad end"}
        for (tag, fs, bt) in [("before_pickup", 3usize, true), ("after_pickup", 10, false)] {
            let cand = ed! {st, fs, 20, |x| (x.throttle, x.boost) = (0.25, bt)};
            let (res, pe) = h.pfx_b(&ss, &cand, fs, 12);
            ae! {res, PrefixRoll::Completed, "{tag}"}
            let (_, rb2) = h.cmp(&ss, &cand, RefSeed::Std, PFX | BAL | CDS, tag);
            ab! {&pe, &rb2[19], &format!("{tag} end")}
        }
        let atp = vec![c! {boost:true}; 12];
        for (tag, car, tp, air) in [
            (
                "big_pad_mesh",
                z! {v!{-3620.,-250.,17.01}, v!{0.,1100.,0.}, FRAC_PI_2, true, 20.},
                &st[..],
                false,
            ),
            (
                "air_pad",
                z! {v!{0.,-1214.,120.}, v!{0.,1100.,80.}, FRAC_PI_2, false, 30.},
                &atp[..],
                true,
            ),
        ] {
            let bs = psn! {&h.traj, car, parked_ball(), zc};
            let (_, ua, ok) = h.rg(&bs, tp, false);
            let sl = if air { h.sn.air.len() } else { h.sn.mesh.len() };
            ok! {ok && ua == air && sl == tp.len() && h.sn.pads.len() == tp.len() && h.sn.pads_checked && h.sn.pads[tp.len() - 1].picked_up_any(), "{tag}"}
            if !air {
                ok! {bs.fast_plane_init.is_none() && bs.fast_mesh_init.is_some() && h.co.iter().any(|s| s.boost == 100.0)}
            }
            h.cmp(&bs, tp, RefSeed::Std, CDS, tag);
        }
        let mut fc = z! {v!{-3449.,135.,19.}, v!{300.,300.,0.}, FRAC_PI_4, true, 100.};
        fc.is_boosting = false;
        let fs = psn! {&h.traj, fc, parked_ball(), zc};
        let nb_t = vec![c! {throttle:0.5}; 20];
        let (_, _, ok) = h.rg(&fs, &nb_t, false);
        ok! {ok && fs.fast_plane_init.is_some() && h.sn.plane.len() == 20 && !h.sn.pads_checked && h.sn.pads.is_empty()}
        let late_b = ed! {nb_t, 6, 20, |x| x.boost = true};
        ae! {h.pg(&fs, &late_b, 6, 1, None), PrefixRoll::Fallback}
        let mut sn_b = FastRollSnaps::default();
        let (r_b, _, _) = rgm! {&mut h.traj, &fs, &late_b, false, &mut h.co, None, Some(&mut sn_b), None, |_, _| true};
        ok! {r_b == PrefixRoll::Completed && sn_b.plane.len() == 20 && sn_b.pads.len() == 20 && sn_b.pads_checked && sn_b.pads[5].touching_mask() != 0 && sn_b.pads[19].picked_up_any()}
        h.cmp(&fs, &late_b, RefSeed::Std, CDS, "full_boost_retain");
        let late_s = ed! {late_b, 6, 20, |x| x.steer = 0.25};
        ae! {pgm!{&h.traj, &fs, &h.co, &sn_b, &late_s, 6, 1, &mut h.pc, None, |_, _| true}, PrefixRoll::Completed}
        h.cmp(&fs, &late_s, RefSeed::Std, PFX | CDS, "full_boost_pfx");
        let mut del_b = bl! {v!{0.,0.,REST_Z}, v!{15.,0.,0.}, Vec3A::ZERO, 0};
        (del_b.activation_state, del_b.deactivation_time) = (ActivationState::Active, 2.0);
        let aps =
            s0! {&h.traj, g!{v!{-215.,148.,17.01}, v!{1400.,-1000.,0.}, true, 0.}, del_b, true};
        let (apt, mut gc) = (vec![Controls::default(); 8], 0usize);
        let (r_l0, _, _) = rgm! {&mut h.traj, &aps, &apt, false, &mut h.co, None, Some(&mut h.sn), Some(4), |_, b0| { assert!(b0.is_none()); gc += 1; false }};
        ok! {r_l0 == PrefixRoll::AbortedAtGuard && gc == 1 && h.sn.plane.is_empty() && h.sn.mesh.is_empty() && h.co.len() == 4}
        h.cmp(&aps, &apt[..4], RefSeed::Std, CDS, "l0_deact");
    }

    #[test]
    fn arena_snapshot_bullet_reuse_matches_fresh_arena_bit_exact() {
        if !load_soccar_meshes() {
            return;
        }
        let mut h = Env::new(true);
        let mut car = z! {v!{0.,-1204.,17.01}, v!{0.,1200.,0.}, FRAC_PI_2, true, 35.};
        car.last_extra_hit_tick = Some(restore::EXTRA_HIT_WARMUP_TICKS - 20);
        let mut cds = [0.0f32; MAX_PADS];
        (cds[0], cds[1]) = (3.5, 1.25);
        let mut snap =
            psn! {&h.traj, car, bl!{v!{0.,-954.,REST_Z}, Vec3A::ZERO, Vec3A::ZERO, 0}, cds};
        (snap.sim_tick, snap.extra_hit_age) = (restore::EXTRA_HIT_WARMUP_TICKS, Some(20));
        let ta = vec![c! {throttle:1., boost:true}; 24];
        let tb = ed! {ta, 0, 24, |x| x.steer = 0.25};
        let tc = ed! {ta, 8, 24, |x| (x.steer, x.throttle) = (-0.45, 0.8)};
        let td = ed! {ta, 5, 24, |x| x.steer = 0.55};
        h.traj.begin_window();
        let (_, end_a, _) = h.traj.roll_guarded::<false, _>(
            &snap,
            &ta,
            true,
            RollBufs::new(&mut h.co, Some(&mut h.bo), Some(&mut h.sn)),
            None,
            RollMode::Full([8, 16]),
            |_, _| true,
        );
        let bc = &h.traj.bullet_cache;
        ok! {h.traj.last_roll_used_bullet() && bc.base_valid[1][0] && bc.ckpt_count == 2 && h.co.iter().any(|s| s.boost > car.boost) && h.bo[23].phys.vel.length() > 200.0}
        let (rca, rba) = h.cmp(&snap, &ta, RefSeed::Std, BAL | EXT | CDS, "snap_a");
        ab! {&end_a, &rba[23], "snap_a end"}
        let (end_b, _) = h.ro_p(&snap, &tb, true);
        ok! {h.traj.last_roll_used_bullet()}
        let (_, rbb) = h.cmp(&snap, &tb, RefSeed::Std, PFX | BAL | EXT | CDS, "snap_b");
        ab! {&end_b, &rbb[23], "snap_b end"}
        let (ck_res, end_c) = h.ckpt(&snap, &tc, 8, true);
        ae! {ck_res, PrefixRoll::Completed}
        let (_, rbc) = h.cmp(&snap, &tc, RefSeed::Std, PFX | BAL | EXT | CDS, "ckpt_c");
        ab! {&end_c, &rbc[23], "ckpt_c end"}
        h.traj.ensure_bullet_prefix::<false>(&snap, &ta, 7, true);
        let (pfx_res, end_d) = h.ckpt(&snap, &td, 5, false);
        ae! {pfx_res, PrefixRoll::Completed}
        let (_, rbd) = h.cmp(&snap, &td, RefSeed::Std, PFX | BAL | EXT | CDS, "pfx_d");
        ab! {&end_d, &rbd[23], "pfx_d end"}
        let pm = h.traj.roll_into_probe_base(
            &snap,
            &ta,
            true,
            &mut h.pc,
            Some(&mut h.pb),
            &mut h.sn,
            [8, 16],
            false,
        );
        ae! {pm, Some(ProbeMode::Bullet)}
        let (end_a2, _) = h.ro_p(&snap, &ta, true);
        ap! {&h.pc, &rca, Some((&h.pb, &rba)), true, "post_probe"}
        ab! {&end_a2, &rba[23], "post_probe end"}
        h.traj.end_window();
        ok! {!h.traj.bullet_cache.armed}
    }
}
