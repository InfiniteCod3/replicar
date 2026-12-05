//! Multi-interval open-loop trajectory refinement after single-interval `refine` and `contact_refine`.
//!
//! Single-interval passes (`simulate`, `refine`, `contact_refine`) optimize controls over one server-update
//! interval `[a, b]` at a time, resetting RocketSim at `a`. Small residual velocity, heading, boost-latch
//! (`0.1s` = 12 ticks), handbrake-ramp (`handbrake_val`), air-throttle, and pre-landing/pre-touch errors
//! accumulate across 16-120 tick open-loop rollouts.
//!
//! This pass runs a unified forward receding-horizon sweep over each player's contiguous alone runs using a
//! single reusable RocketSim `Arena` (with ball and all 34 boost pads, no `Arena::clone`, and cached `CarState`
//! snapshots):
//! 1. Multi-interval discrete switch search (`boost`, `handbrake`): slides interior/boundary edges and
//!    boost feathers over 2-4 update windows (up to 48 ticks) under strict car + boost Pareto guards.
//! 2. Multi-interval continuous trajectory LM: jointly optimizes interval 0 + preview blocks over 2-6 update
//!    open-loop windows (up to 60 ticks), immediately re-coupling continuous controls after any discrete switch
//!    move, using adaptive basis dimension and LM iterations, braking-cliff seeds on high-error ground
//!    windows, air throttle when unboosted, and post-touch ball residuals on pre-touch approach windows.
//!
//! Hard invariants:
//! - Truth ticks (`car_updated` / `ball_ticks_since_update`) and server `body`/`boost` on update rows are
//!   never modified.
//! - Intervals containing a ball touch or adjacent to a flip reset are left untouched so `ball` and `flip_reset`
//!   `RESTORE =1` stay bit-exact; pre-touch approach intervals enforce exact non-disturbance (`1e-4 UU`) on the
//!   ball through `b`.
//! - Every committed interval satisfies strict Pareto non-regression at `b`, exact `ground_transitions` (and
//!   exact per-tick wall ground state on non-jump wall takeoffs), and a 1-tick post-boundary check at `b -> b+1`.

use std::sync::OnceLock;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::consts::BT_TO_UU;
use rocketsim::{
    ActivationState, Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState,
    BoostPadConfig, CarBodyConfig, CarControls, CarState, DemoMode, GameMode,
};

use crate::air;
use crate::fast_air::{
    BallClearance, FreeAirCar, ball_can_touch_any_surface, in_free_air_oriented, quantize_axis_byte,
};
use crate::fast_mesh::{FastMeshCar, SoccarStaticWorld, soccar_static_world};
use crate::fast_pads::{FastBoostPads, SOCCAR_NUM_PADS};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};
use crate::hitbox::Hitbox;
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
/// Provably sound center-to-center car-ball clearance radius (UU) for stock [`Hitbox`] presets
/// against a pre-rolled exact RocketSim 0.4.0 ball trajectory checked at every discrete tick
/// `0..=steps` (matching `refine.rs`).
///
/// Derivation in RocketSim 0.4.0 (`BT_TO_UU = 50.0`; both wheel rays and `sphere_obb_collision_alg`
/// run discretely at tick-start pose `k - 1`, with no car-ball CCD/TOI):
/// - Soccar ball sphere radius `consts::ball::RADIUS_SOCCAR = 91.24999 UU`.
/// - Max stock car hitbox corner reach across all 7 presets (`HITBOX_UNPADDED_SIZES_UU + 2.5 UU`
///   padding, `Hybrid` is largest): `(|hitbox_pos_offset| + hitbox_size * 0.5).length() = 97.489 UU`
///   (`TrajArena` accepts stock [`Hitbox`] presets only; `in_free_air_oriented` and
///   `FastPlaneConfig::within_plane_margin` also enforce stock reach).
/// - Narrowphase `sphere_obb_collision_alg` (`sphere_obb_collision_alg.rs:98-104`) requires
///   `dist_to_implicit_box <= radius + box_margin + contact_breaking_threshold`, where
///   `box_margin <= CONVEX_DISTANCE_MARGIN = 0.04 BT = 2.0 UU` (`BoxShape::new` shrinks
///   `implicit_dim = half_extents - box_margin`) and `PersistentManifold::new` takes the minimum
///   body threshold: for `SphereShape`, `get_bounding_sphere` returns
///   `(ZERO, radius + SPHERE_RADIUS_MARGIN)` directly with no `sqrt(3)` factor
///   (`collision_shape.rs:58-59, 84-86`), so `ball_cbt = (91.24999 + 4.0) * 0.02 = 1.905 UU`.
/// - Max stock narrowphase center distance is `189.473 UU` with shrunk `implicit_dim`
///   (`192.644 UU` unshrunk; `196.664 UU` even if adding `SPHERE_RADIUS_MARGIN = 4.0 UU` and
///   `< 0.02 UU` combined UE3 quantization).
/// - Wheel rays (`ball_ray.rs`, `setup.rs`, `wheel_info.rs`): max stock ray reach is `157.703 UU`
///   (`66.403 + 91.250 + 0.05 UU`), strictly below the narrowphase bound.
/// - Island sleep suppression (`ActivationState::WantsDeactivation`) can trigger via overlapping
///   swept broadphase AABBs beyond `200.0 UU` on diagonals and is guarded separately.
const EXACT_BALL_CLEAR_R: f32 = 200.0;
const EXACT_BALL_CLEAR_R_SQ: f32 = EXACT_BALL_CLEAR_R * EXACT_BALL_CLEAR_R;
/// Squared distance threshold (UU^2) below which a car can interact with a boost pad during a window
/// (big-pad pickup + hitbox radius is ~273 UU; 360 UU leaves wide safety margin for trial shifts).
pub(crate) const PAD_SKIP_DIST_SQ: f32 = 360.0 * 360.0;
/// Flip-reset exclusion margin (ticks) around any interval so flip-reset rows stay untouched.
pub(crate) const FLIP_RESET_MARGIN: usize = 20;
/// Maximum single-tick car displacement (UU) on interior ticks (`40 UU/tick = 4800 UU/s`).
pub(crate) const MAX_TICK_STEP: f32 = 40.0;
/// Maximum displacement across an update snap tick before treating the interval as a teleport.
pub(crate) const MAX_UPDATE_STEP: f32 = 80.0;
/// Maximum per-update position error included in a window before truncating the window horizon.
const MAX_WINDOW_POS_ERR: f32 = 30.0;
/// Fast-skip tolerances across `k = 1..=w_valid` (checks `vel` on settled `k >= 2` to ignore `k=1` restore shock).
pub(crate) const SKIP_POS_UU: f32 = 0.13;
pub(crate) const SKIP_VEL_TAIL_UUS: f32 = 2.5;
pub(crate) const SKIP_ROT_RAD: f32 = 0.20 * std::f32::consts::PI / 180.0;
pub(crate) const SKIP_ANG_RADS: f32 = 0.08;
/// Private fast-skip tolerances for Pass-0 pure-Rust fast-stepper windows
/// (`!last_roll_used_bullet && !need_pads && !check_ball`, zero Bullet calls).
const FAST_SKIP_POS_UU: f32 = 0.045;
const FAST_SKIP_VEL_TAIL_UUS: f32 = 0.90;
const FAST_SKIP_ROT_RAD: f32 = 0.09 * std::f32::consts::PI / 180.0;
const FAST_SKIP_ANG_RADS: f32 = 0.035;
/// Lowered `SteerRamp` / `ThrottleRamp` basis thresholds for pure-Rust fast-stepper windows (`!need_pads`).
const FAST_RAMP_POS_UU: f32 = 0.18;
const FAST_RAMP_ROT_RAD: f32 = 0.30 * std::f32::consts::PI / 180.0;
/// Threshold separating compact polishing windows (`dim <= 4`, 2 iters) from full high-error windows (`dim <= 8`, 3 iters).
pub(crate) const HIGH_ERR_POS: f32 = 0.45;
pub(crate) const HIGH_ERR_ROT_RAD: f32 = 0.65 * std::f32::consts::PI / 180.0;
pub(crate) const THREE_ITER_POS: f32 = 0.75;
pub(crate) const THREE_ITER_ROT_RAD: f32 = 0.90 * std::f32::consts::PI / 180.0;
/// Mid-interval consistency (`SAME`) thresholds against `frames[b - 1]` so we never overwrite inconsistent spans.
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
/// Pre-touch post-contact ball residual scales (`2 UU` pos / `20 UU/s` vel = 1 unit, capped by Huber).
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
    car.body.position.iter().all(|v| v.is_finite())
        && car.body.velocity.iter().all(|v| v.is_finite())
        && car.body.angular_velocity.iter().all(|v| v.is_finite())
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
    let cos = ((d.x_axis.x + d.y_axis.y + d.z_axis.z - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos.acos()
}

/// Clamps RocketSim's post-tick angular velocity to UE3's 5.5 rad/s cap for server-truth comparisons.
fn clamped_omega(omega: Vec3A) -> Vec3A {
    const MAX_ANGULAR_SPEED: f32 = 5.5;
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        omega * (MAX_ANGULAR_SPEED / speed)
    } else {
        omega
    }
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

pub(crate) fn flags(state: &CarState) -> ([bool; 3], bool, bool) {
    (jump_flags(state), state.is_on_ground(), state.is_jumping)
}

pub(crate) fn car_flags(car: &Car) -> ([bool; 3], bool, bool) {
    (
        car_jumps(car),
        car.internals.is_on_ground,
        car.internals.is_jumping,
    )
}

pub(crate) fn flip_dir_ok(state: &CarState, target: &Car) -> bool {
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
    let d = a.dot(b);
    d.is_finite() && d >= 0.0
}

pub(crate) fn ground_transitions(first_ground: bool, states: &[CarState]) -> (usize, usize) {
    let mut prev = first_ground;
    let (mut takeoffs, mut landings) = (0usize, 0usize);
    for s in states {
        let cur = s.is_on_ground();
        if prev && !cur {
            takeoffs += 1;
        } else if !prev && cur {
            landings += 1;
        }
        prev = cur;
    }
    (takeoffs, landings)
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
    let mut prev = first.internals.is_on_ground;
    let (mut takeoffs, mut landings) = (0usize, 0usize);
    for row in lo + 1..=hi {
        if let Some(c) = car_at(frames, row, p) {
            let cur = c.internals.is_on_ground;
            if prev && !cur {
                takeoffs += 1;
            } else if !prev && cur {
                landings += 1;
            }
            prev = cur;
        }
    }
    (takeoffs, landings)
}

/// Checks exact tick-by-tick `is_on_ground` agreement on `(a, b]` (used on non-jump high-wall takeoffs).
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
    for row in lo + 1..=hi {
        let (Some(a), Some(b)) = (car_at(frames, row - 1, p), car_at(frames, row, p)) else {
            continue;
        };
        if !a.internals.is_on_ground
            && !b.internals.is_on_ground
            && ((a.internals.has_jumped && !b.internals.has_jumped)
                || (a.internals.has_flipped && !b.internals.has_flipped)
                || (a.internals.has_double_jumped && !b.internals.has_double_jumped))
        {
            return true;
        }
    }
    false
}

pub(crate) fn update_rows(frames: &[Frame], p: usize) -> Vec<usize> {
    (0..frames.len())
        .filter(|&row| {
            frames[row].updates.car_updated.get(p) == Some(&Some(true))
                && car_at(frames, row, p).is_some()
        })
        .collect()
}

pub(crate) fn min_ball_dist(frames: &[Frame], p: usize, lo: usize, hi: usize) -> f32 {
    let mut best = f32::INFINITY;
    for frame in frames.iter().take(hi + 1).skip(lo) {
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

pub(crate) fn has_own_ball_contact(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    frames.iter().take(hi + 1).skip(lo).any(|fr| {
        fr.game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) == p))
    })
}

/// Populates ball truth update rows inside `(first_touch_row ..= end]` into `out` for pre-touch approach windows.
fn fill_preview_ball_targets(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    end: usize,
    total: usize,
    out: &mut Vec<BallTarget>,
) {
    out.clear();
    let first_touch = (b + 1..=end).find(|&r| {
        frames[r]
            .game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) == p))
    });
    let Some(t_row) = first_touch else {
        return;
    };
    for r in t_row..=end {
        if frames[r].updates.ball_ticks_since_update == Some(0) {
            if let Some(idx) = r.checked_sub(a + 1)
                && idx < total
            {
                let body = frames[r].state.ball.body;
                out.push(BallTarget {
                    idx,
                    pos: Vec3A::from(body.position),
                    vel: Vec3A::from(body.velocity),
                    body,
                });
            }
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

/// Component-wise errors `(pos_uu, vel_uus, rot_rad, ang_rads)` against server truth.
pub(crate) fn comp_errors(state: &CarState, target: &Car) -> (f32, f32, f32, f32) {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let rot = rot_error_rad(state.phys.rot_mat, rot_mat(target));
    let ang =
        (clamped_omega(state.phys.ang_vel) - Vec3A::from(target.body.angular_velocity)).length();
    (pos, vel, rot, ang)
}

/// Scalar car error used for acceptance checks and Pareto guards.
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

/// 12D weighted residual at one target update: pos (`0.5 UU`), vel (`5 UU/s`), rot (`0.5 deg`), ang (`0.05 rad/s`).
pub(crate) fn residual_12(
    state: &CarState,
    target_pos: Vec3A,
    target_vel: Vec3A,
    target_rot: Mat3A,
    target_ang: Vec3A,
) -> Option<[f32; 12]> {
    let dp = (state.phys.pos - target_pos) * 2.0;
    let dv = (state.phys.vel - target_vel) * 0.2;
    let dr = air::rotation_vector(state.phys.rot_mat, target_rot) * (1.0 / 0.008_726_646);
    let dw = (clamped_omega(state.phys.ang_vel) - target_ang) * 20.0;
    let r = [
        dp.x, dp.y, dp.z, dv.x, dv.y, dv.z, dr.x, dr.y, dr.z, dw.x, dw.y, dw.z,
    ];
    r.iter().all(|v| v.is_finite()).then_some(r)
}

pub(crate) fn huber_scale(norm: f32, knee: f32) -> f32 {
    if !norm.is_finite() || norm <= knee || norm <= 0.0 {
        1.0
    } else {
        (knee * (2.0 * norm - knee)).sqrt() / norm
    }
}

/// Checks whether interval `[a, b]` of car `p` is clean, alone from other cars, and away from flip resets.
fn interval_eligible(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    if b <= a || b - a > MAX_INTERVAL_TICKS || b >= frames.len() {
        return false;
    }
    let Some(segment) = frames[a].segment else {
        return false;
    };
    if has_flip_reset(
        frames,
        p,
        a.saturating_sub(FLIP_RESET_MARGIN),
        (b + FLIP_RESET_MARGIN).min(frames.len() - 1),
    ) {
        return false;
    }
    let mut prev_pos: Option<Vec3A> = None;
    for row in a..=b {
        let fr = &frames[row];
        if fr.segment != Some(segment) {
            return false;
        }
        if row > a && fr.sim_tick != frames[row - 1].sim_tick + 1 {
            return false;
        }
        if fr.state.car_status.get(p) != Some(&CarStatus::Active) {
            return false;
        }
        let Some(car) = car_at(frames, row, p) else {
            return false;
        };
        if car.internals.is_demoed || !body_finite(car) {
            return false;
        }
        let pos = Vec3A::from(car.body.position);
        if let Some(prev) = prev_pos {
            let limit = if row == b {
                MAX_UPDATE_STEP
            } else {
                MAX_TICK_STEP
            };
            if (pos - prev).length() > limit {
                return false;
            }
        }
        prev_pos = Some(pos);
        for (o, other) in fr.state.cars.iter().enumerate() {
            if o == p {
                continue;
            }
            if let Some(oc) = other
                && (Vec3A::from(oc.body.position) - pos).length() < FAR_CAR
            {
                return false;
            }
        }
        if fr
            .game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) != p))
        {
            return false;
        }
    }
    true
}

/// Maximum number of Soccar boost pads.
pub(crate) const MAX_PADS: usize = 34;

/// Cached Soccar boost pad geometry for conservative swept-cylinder checks in `FreeAirCar` / `FastPlaneCar`.
#[derive(Clone, Copy)]
pub(crate) struct PadSpec {
    pub(crate) pos: Vec3A,
    sweep_z: f32,
    rad_sq: f32,
}

/// Cached Soccar boost pad specs with +2 UU radius margin over RocketSim 0.4.0's sweep trigger cylinder.
pub(crate) fn soccar_pad_specs() -> &'static [PadSpec] {
    static SPECS: OnceLock<Vec<PadSpec>> = OnceLock::new();
    SPECS.get_or_init(|| {
        const SWEEP_OFFSET_BIG: f32 = 1.0;
        const SWEEP_OFFSET_SMALL: f32 = 5.92;
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let arena = Arena::new_with_config(cfg);
        (0..arena.num_boost_pads())
            .map(|i| {
                let pc = arena.get_boost_pad_config(i);
                let (r, sweep_offset) = if pc.is_big {
                    (
                        rocketsim::consts::boost_pads::CYL_RAD_BIG + 2.0,
                        SWEEP_OFFSET_BIG,
                    )
                } else {
                    (
                        rocketsim::consts::boost_pads::CYL_RAD_SMALL + 2.0,
                        SWEEP_OFFSET_SMALL,
                    )
                };
                PadSpec {
                    pos: pc.pos,
                    sweep_z: pc.pos.z - sweep_offset,
                    rad_sq: r * r,
                }
            })
            .collect()
    })
}

/// Cached Soccar boost pad positions (initialized once per process from a Light Soccar arena).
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

/// Computes RocketSim 0.4.0's swept boost-pad render-frame segment `(from_uu, frame_uu)` for one tick.
#[inline]
fn next_pad_sweep(prev_pos: Vec3A, pos: Vec3A, prev_frame: Option<Vec3A>) -> (Vec3A, Vec3A) {
    const MAX_SWEEP_TRAVEL_SQ: f32 = 240.0 * 240.0;
    let delta = pos - prev_pos;
    let frame = prev_pos + delta * 0.5;
    let from = match prev_frame {
        Some(pf) if (frame - pf).length_squared() <= MAX_SWEEP_TRAVEL_SQ => pf,
        _ => frame - delta,
    };
    (from, frame)
}

/// Conservative RocketSim 0.4.0 swept boost-pad discovery check for `FreeAirCar` / `FastPlaneCar`.
/// Because `FrameSnap` arenas start with empty pad membership, a car can only pick up a pad
/// if `end_z <= max_pad_z` (`168 UU`, +4 UU margin) and its swept render-frame segment
/// `[from_uu, to_uu]` intersects the pad's sweep cylinder (`SWEEP_HALF_HEIGHT = 96 UU`, +2 UU margin).
#[inline]
fn state_touches_active_pad(
    pad_specs: &[PadSpec],
    mut mask: u64,
    from_uu: Vec3A,
    to_uu: Vec3A,
    end_z: f32,
) -> bool {
    const HALF_Z_MARGIN: f32 = 98.0;
    if end_z > 172.0 || mask == 0 {
        return false;
    }
    let seg_x = to_uu.x - from_uu.x;
    let seg_y = to_uu.y - from_uu.y;
    let seg_len_sq = seg_x * seg_x + seg_y * seg_y;
    let z_lo = from_uu.z.min(to_uu.z) - HALF_Z_MARGIN;
    let z_hi = from_uu.z.max(to_uu.z) + HALF_Z_MARGIN;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let spec = pad_specs[idx];
        if spec.sweep_z < z_lo || spec.sweep_z > z_hi {
            continue;
        }
        let ax = spec.pos.x - from_uu.x;
        let ay = spec.pos.y - from_uu.y;
        let t = if seg_len_sq > 1e-12 {
            ((ax * seg_x + ay * seg_y) / seg_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = from_uu.x + seg_x * t - spec.pos.x;
        let dy = from_uu.y + seg_y * t - spec.pos.y;
        if dx * dx + dy * dy < spec.rad_sq {
            return true;
        }
    }
    false
}

#[inline]
fn tape_action_flags(tape: &[Controls]) -> (bool, bool) {
    let mut can_boost = false;
    let mut can_jump = false;
    for c in tape {
        can_boost |= c.boost;
        can_jump |= c.jump;
        if can_boost && can_jump {
            break;
        }
    }
    (can_boost, can_jump)
}

#[inline]
fn axis_differs_quantized(a: f32, b: f32) -> bool {
    a.is_nan() != b.is_nan() || quantize_axis_byte(a) != quantize_axis_byte(b)
}

/// Returns `true` when `a` and `b` have identical discrete buttons and identical RocketSim 0.4.0
/// 8-bit quantized analog axes (including `-pitch` for flip-cancel/dodge asymmetry and `.is_nan()`,
/// matching `ground_timing::pack_quantized_ctrl` since `quantize_axis_byte(f32::NAN) == 255 ==
/// quantize_axis_byte(1.0)`).
#[inline]
fn tapes_equal_quantized(a: &[Controls], b: &[Controls]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x == y
                || (x.jump == y.jump
                    && x.boost == y.boost
                    && x.handbrake == y.handbrake
                    && !axis_differs_quantized(x.throttle, y.throttle)
                    && !axis_differs_quantized(x.steer, y.steer)
                    && !axis_differs_quantized(x.pitch, y.pitch)
                    && !axis_differs_quantized(-x.pitch, -y.pitch)
                    && !axis_differs_quantized(x.yaw, y.yaw)
                    && !axis_differs_quantized(x.roll, y.roll))
        })
}

/// Returns `true` when perturbing `cur_tape[lo..hi]` to `probe_tape[lo..hi]` is guaranteed to produce
/// bit-identical RocketSim physics on every tick in `lo..hi`, so the FD probe rollout can be skipped
/// and its Jacobian column set to `0.0` with zero accuracy loss.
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
    let mut flip_clock_started =
        start_car.flip_time > 0.0 || start_car.is_flipping || start_car.has_flipped;
    if !flip_clock_started {
        for prev in &cur_rolled[..lo] {
            if prev.is_flipping || prev.has_flipped {
                flip_clock_started = true;
                break;
            }
        }
    }
    for t in lo..hi {
        let st = if t == 0 {
            start_car
        } else {
            &cur_rolled[t - 1]
        };
        flip_clock_started |= st.is_flipping || st.has_flipped;
        let a = &cur_tape[t];
        let b = &probe_tape[t];
        if a == b {
            continue;
        }
        if a.jump != b.jump || a.boost != b.boost || a.handbrake != b.handbrake {
            return false;
        }
        let thr_a = quantize_axis_byte(a.throttle);
        let thr_b = quantize_axis_byte(b.throttle);
        let str_a = quantize_axis_byte(a.steer);
        let str_b = quantize_axis_byte(b.steer);
        let pit_a = quantize_axis_byte(a.pitch);
        let pit_b = quantize_axis_byte(b.pitch);
        let yaw_a = quantize_axis_byte(a.yaw);
        let yaw_b = quantize_axis_byte(b.yaw);
        let rol_a = quantize_axis_byte(a.roll);
        let rol_b = quantize_axis_byte(b.roll);
        let d_thr = a.throttle.is_nan() != b.throttle.is_nan() || thr_a != thr_b;
        let d_str = a.steer.is_nan() != b.steer.is_nan() || str_a != str_b;
        let d_pit = a.pitch.is_nan() != b.pitch.is_nan()
            || pit_a != pit_b
            || quantize_axis_byte(-a.pitch) != quantize_axis_byte(-b.pitch);
        let d_yaw = a.yaw.is_nan() != b.yaw.is_nan() || yaw_a != yaw_b;
        let d_rol = a.roll.is_nan() != b.roll.is_nan() || rol_a != rol_b;
        if !(d_thr || d_str || d_pit || d_yaw || d_rol) {
            continue;
        }
        let post = &cur_rolled[t];
        let no_wheels_both = st.wheels_with_contact().iter().all(Option::is_none)
            && post.wheels_with_contact().iter().all(Option::is_none);
        if d_thr {
            let gnd_saturated = if st.is_on_ground() && post.is_on_ground() {
                let v_fwd = st.phys.vel.dot(st.phys.rot_mat.x_axis);
                !a.throttle.is_nan()
                    && !b.throttle.is_nan()
                    && v_fwd.abs() >= 1420.0
                    && ((v_fwd > 0.0 && thr_a > 135 && thr_b > 135)
                        || (v_fwd < 0.0 && thr_a < 121 && thr_b < 121))
            } else {
                false
            };
            let air_boosting =
                !st.is_on_ground() && no_wheels_both && st.is_boosting && st.boost > 0.5;
            if !gnd_saturated && !air_boosting {
                return false;
            }
        }
        if d_str && !no_wheels_both {
            return false;
        }
        if d_pit {
            let gnd_dead = st.is_on_ground() && !a.jump;
            let pitchlock_dead = !st.is_on_ground()
                && !st.is_flipping
                && (st.has_flipped || flip_clock_started)
                && st.flip_time < rocketsim::consts::car::flip::PITCHLOCK_EXTRA_TIME - 0.01
                && !a.jump;
            if !gnd_dead && !pitchlock_dead {
                return false;
            }
        }
        if (d_yaw || d_rol) && !(st.is_on_ground() && !a.jump) {
            return false;
        }
    }
    true
}

/// Boost-pad tracking strategy for pure-Rust fast-stepper rollouts.
#[derive(Clone, Copy)]
enum PadMode {
    None,
    Fast(FastBoostPads),
    Conservative(Option<Vec3A>),
}

impl PadMode {
    #[inline]
    fn snapped_end_position(&self, body_pos_bt: Vec3A) -> Option<Vec3A> {
        match self {
            Self::Fast(pads) => pads.snapped_end_position(body_pos_bt * BT_TO_UU),
            Self::None | Self::Conservative(_) => None,
        }
    }

    /// Runs post-physics boost-pad tracking for one tick, returning `(picked_up, conservative_hit)`.
    #[inline]
    fn after_step(
        &mut self,
        state: &mut CarState,
        boost_amount: &mut f32,
        body_cfg: CarBodyConfig,
        tick_start_pos_uu: Vec3A,
        pad_specs: &[PadSpec],
        check_pad_mask: u64,
    ) -> (bool, bool) {
        match self {
            Self::None => (false, false),
            Self::Fast(pads) => {
                let picked_up = pads
                    .after_car_step(state, boost_amount, body_cfg, tick_start_pos_uu)
                    .is_some();
                (picked_up, false)
            }
            Self::Conservative(prev_frame) => {
                let end_pos = state.phys.pos;
                let (from_uu, to_uu) = next_pad_sweep(tick_start_pos_uu, end_pos, *prev_frame);
                *prev_frame = Some(to_uu);
                let hit =
                    state_touches_active_pad(pad_specs, check_pad_mask, from_uu, to_uu, end_pos.z);
                (false, hit)
            }
        }
    }

    #[inline]
    const fn fast_state(&self) -> Option<FastBoostPads> {
        match *self {
            Self::Fast(pads) => Some(pads),
            Self::None | Self::Conservative(_) => None,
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

/// Reusable zero-allocation Bullet `ArenaSnapshot` cache for one window anchor `a`.
#[derive(Default)]
struct BulletWindowCache {
    armed: bool,
    /// Cached tick-0 snapshots for `arena` (pads): index `0` = unparked ball, `1` = parked ball.
    pads_base: [ArenaSnapshot; 2],
    pads_valid: [bool; 2],
    /// Cached tick-0 snapshots for `arena_nopads`: index `0` = unparked ball, `1` = parked ball.
    nopads_base: [ArenaSnapshot; 2],
    nopads_valid: [bool; 2],
    /// Lazy Stage 1 per-tick prefix snapshots (`prefix[k]` = arena state after `k + 1` ticks).
    prefix: Vec<ArenaSnapshot>,
    prefix_len: usize,
    prefix_need_pads: bool,
    prefix_park_ball: bool,
    prefix_is_probe: bool,
    /// Sparse Stage 2 LM checkpoint snapshots at up to 2 split ticks (`l0`, `l1`).
    ckpt_steps: [usize; 2],
    ckpt_snaps: [ArenaSnapshot; 2],
    ckpt_count: usize,
    ckpt_need_pads: bool,
    ckpt_park_ball: bool,
    ckpt_is_probe: bool,
    /// Whether the most recent `roll_into_guarded*` call fell back to Bullet `Arena`.
    last_roll_used_bullet: bool,
}

impl BulletWindowCache {
    #[inline]
    fn begin_window(&mut self) {
        self.armed = true;
        self.pads_valid = [false, false];
        self.nopads_valid = [false, false];
        self.prefix_len = 0;
        self.ckpt_count = 0;
    }

    #[inline]
    fn end_window(&mut self) {
        self.armed = false;
        self.pads_valid = [false, false];
        self.nopads_valid = [false, false];
        self.prefix_len = 0;
        self.ckpt_count = 0;
    }

    #[inline]
    fn invalidate_tape(&mut self) {
        self.prefix_len = 0;
        self.ckpt_count = 0;
    }

    #[inline]
    fn invalidate_ckpts(&mut self) {
        self.ckpt_count = 0;
    }

    #[inline]
    fn find_ckpt(
        &self,
        step: usize,
        need_pads: bool,
        park_ball: bool,
        is_probe: bool,
    ) -> Option<&ArenaSnapshot> {
        if self.ckpt_count == 0
            || self.ckpt_need_pads != need_pads
            || self.ckpt_park_ball != park_ball
            || self.ckpt_is_probe != is_probe
        {
            return None;
        }
        for idx in 0..self.ckpt_count {
            if self.ckpt_steps[idx] == step {
                return Some(&self.ckpt_snaps[idx]);
            }
        }
        None
    }
}

#[inline]
fn compute_park_ball(
    snap: &FrameSnap,
    steps: usize,
    need_ball: bool,
    need_pads: bool,
    can_boost: bool,
    can_jump: bool,
) -> bool {
    !need_ball
        && if need_pads && can_boost && snap.car.boost <= 0.0 && !snap.car.is_boosting {
            let mut boosted = snap.car;
            boosted.boost = 100.0;
            !ball_can_touch_any_surface(&boosted, &snap.ball, steps, true, can_jump)
        } else {
            !ball_can_touch_any_surface(&snap.car, &snap.ball, steps, can_boost, can_jump)
        }
}

#[allow(clippy::too_many_arguments)]
fn prepare_bullet_base(
    arena: &mut Arena,
    tick_slot: &mut u64,
    ball_parked: &mut bool,
    base_snaps: &mut [ArenaSnapshot; 2],
    base_valid: &mut [bool; 2],
    armed: bool,
    snap: &FrameSnap,
    need_pads: bool,
    park_ball: bool,
) {
    let slot = usize::from(park_ball);
    if armed && base_valid[slot] {
        arena.restore_snapshot(&base_snaps[slot]);
        *tick_slot = arena.tick_count();
        *ball_parked = park_ball;
        return;
    }
    let base_tick = arena.tick_count();
    *tick_slot = base_tick;
    let mut state = snap.car;
    state.last_extra_hit_tick = snap
        .extra_hit_age
        .and_then(|age| base_tick.checked_sub(age));
    if need_pads {
        // Clear retained boost-pad sweep samples in place without triggering kickoff reset.
        arena.reset_boost_pad_car_samples();
    }
    arena.clear_persistent_manifolds();
    arena.reset_car_transient_contacts(0);
    if park_ball {
        if !*ball_parked {
            arena.set_ball_state(parked_ball());
            arena.sleep_ball();
            *ball_parked = true;
        }
        arena.seed_car_state(0, state);
    } else {
        arena.set_ball_state(snap.ball);
        if *ball_parked {
            *ball_parked = false;
            arena.refresh_car_contact_state(0);
        }
        arena.seed_car_state(0, state);
    }
    arena.refresh_car_sticky_gate(0);
    if need_pads {
        for (idx, &cd) in snap.pads[..snap.n_pads].iter().enumerate() {
            arena.set_boost_pad_cooldown_fast(idx, cd);
        }
    }
    if armed {
        arena.save_snapshot(&mut base_snaps[slot]);
        base_valid[slot] = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn step_bullet_loop<const PROBE: bool, F>(
    arena: &mut Arena,
    tick_slot: &mut u64,
    snap: &FrameSnap,
    tape: &[Controls],
    start_step: usize,
    car_out: &mut Vec<CarState>,
    ball_out: Option<&mut Vec<BallState>>,
    l0_stop: Option<usize>,
    mut check_l0: F,
    mut save_ckpt: impl FnMut(usize, &Arena),
) -> (BallState, bool)
where
    F: FnMut(&[CarState], Option<&BallState>) -> bool,
{
    let orig_hit = snap.car.last_extra_hit_tick;
    let mut cur_tick = *tick_slot;
    if let Some(bo) = ball_out {
        for (off, c) in tape[start_step..].iter().enumerate() {
            let step = start_step + off;
            arena.set_car_controls(0, restore::controls(c));
            if PROBE {
                arena.step_tick_probe();
            } else {
                arena.step_tick();
            }
            cur_tick += 1;
            let mut st = *arena.get_car_state(0);
            st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                st.last_extra_hit_tick,
                cur_tick,
                snap.sim_tick + step as u64 + 1,
                orig_hit,
            );
            car_out.push(st);
            let bs = *arena.get_ball_state();
            bo.push(bs);
            let next_step = step + 1;
            save_ckpt(next_step, arena);
            if l0_stop == Some(next_step) && !check_l0(car_out, Some(&bs)) {
                *tick_slot = cur_tick;
                return (bs, false);
            }
        }
    } else {
        for (off, c) in tape[start_step..].iter().enumerate() {
            let step = start_step + off;
            arena.set_car_controls(0, restore::controls(c));
            if PROBE {
                arena.step_tick_probe();
            } else {
                arena.step_tick();
            }
            cur_tick += 1;
            let mut st = *arena.get_car_state(0);
            st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                st.last_extra_hit_tick,
                cur_tick,
                snap.sim_tick + step as u64 + 1,
                orig_hit,
            );
            car_out.push(st);
            let next_step = step + 1;
            save_ckpt(next_step, arena);
            if l0_stop == Some(next_step) && !check_l0(car_out, None) {
                *tick_slot = cur_tick;
                return (*arena.get_ball_state(), false);
            }
        }
    }
    *tick_slot = cur_tick;
    (*arena.get_ball_state(), true)
}

#[allow(clippy::too_many_arguments)]
fn resume_bullet_snapshot_guarded<const PROBE: bool, F>(
    arena: &mut Arena,
    tick_slot: &mut u64,
    ball_parked: &mut bool,
    saved: &ArenaSnapshot,
    snap: &FrameSnap,
    prefix_car: &[CarState],
    prefix_ball: Option<&[BallState]>,
    tape: &[Controls],
    from_step: usize,
    park_ball: bool,
    car_out: &mut Vec<CarState>,
    mut ball_out: Option<&mut Vec<BallState>>,
    guard_l0: Option<usize>,
    mut check_l0: F,
) -> (PrefixRoll, BallState)
where
    F: FnMut(&[CarState], Option<&BallState>) -> bool,
{
    let steps = tape.len();
    if from_step == 0 || from_step > steps || from_step > prefix_car.len() {
        return (PrefixRoll::Fallback, snap.ball);
    }
    if ball_out.is_some() && prefix_ball.is_none_or(|pb| pb.len() < from_step) {
        return (PrefixRoll::Fallback, snap.ball);
    }
    car_out.clear();
    car_out.reserve(steps);
    car_out.extend_from_slice(&prefix_car[..from_step]);
    if let (Some(bo), Some(pb)) = (ball_out.as_deref_mut(), prefix_ball) {
        bo.clear();
        bo.reserve(steps);
        bo.extend_from_slice(&pb[..from_step]);
    }
    let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
    if let Some(l0) = l0_stop
        && l0 <= from_step
    {
        let l0_ball = prefix_ball.map(|pb| &pb[l0 - 1]);
        if !check_l0(&car_out[..l0], l0_ball) {
            return (
                PrefixRoll::AbortedAtGuard,
                l0_ball.copied().unwrap_or(snap.ball),
            );
        }
    }
    arena.restore_snapshot(saved);
    *tick_slot = arena.tick_count();
    *ball_parked = park_ball;
    let (ball_end, completed) = step_bullet_loop::<PROBE, _>(
        arena,
        tick_slot,
        snap,
        tape,
        from_step,
        car_out,
        ball_out,
        l0_stop,
        check_l0,
        |_, _| {},
    );
    if completed {
        (PrefixRoll::Completed, ball_end)
    } else {
        (PrefixRoll::AbortedAtGuard, ball_end)
    }
}

/// Computes `BallClearance`, accounting for possible mid-rollout boost-pad pickup from `0.0` boost.
#[inline]
fn ball_clearance_for_car(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    can_boost: bool,
    can_jump: bool,
    allow_boost_pickup: bool,
) -> BallClearance {
    if allow_boost_pickup && can_boost && car.boost <= 0.0 && !car.is_boosting {
        let mut boosted = *car;
        boosted.boost = 100.0;
        BallClearance::new(&boosted, ball, steps, true, can_jump)
    } else {
        BallClearance::new(car, ball, steps, can_boost, can_jump)
    }
}

/// Sound `BallClearance` for full-arena mesh stepping (downgrades flat-plane `Clear` unless the
/// isotropic `MAX_SPEED * dt` bound clears the ball, so curved-ramp centripetal redirection is safe).
#[inline]
fn ball_clearance_for_mesh(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    can_boost: bool,
    can_jump: bool,
    allow_boost_pickup: bool,
) -> BallClearance {
    let clr = ball_clearance_for_car(car, ball, steps, can_boost, can_jump, allow_boost_pickup);
    if !matches!(clr, BallClearance::Clear) {
        return clr;
    }
    let cp = car.phys.pos;
    let bp = ball.phys.pos;
    let bv = ball.phys.vel;
    if !cp.is_finite() || !bp.is_finite() || !bv.is_finite() {
        return BallClearance::Unknown;
    }
    let dt = steps as f32 * rocketsim::consts::TICK_TIME;
    let ball_spd = bv.length().min(6000.0);
    let b_disp = (ball_spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt);
    let r = rocketsim::consts::car::MAX_SPEED * dt + b_disp + 235.0;
    if (cp - bp).length_squared() > r * r {
        BallClearance::Clear
    } else {
        BallClearance::Expanding { bp, spd: ball_spd }
    }
}

/// Per-tick fast-stepper snapshots recorded during a rollout so Stage 1 discrete candidates and
/// Stage 2 LM preview FD columns (`from_step > 0`) can skip the unchanged prefix bit-exactly
/// without losing hidden RocketSim 0.4.0 state (`flip_clock_started`, `boost_amount`,
/// Bullet-meter rounding, wheel/jump timers, or exact Soccar boost-pad retention/cooldowns).
struct FastRollSnaps {
    air: Vec<FreeAirCar>,
    plane: Vec<FastPlaneCar>,
    mesh: Vec<FastMeshCar>,
    pads: Vec<FastBoostPads>,
    pads_checked: bool,
    ball_clear_exact: bool,
}

impl FastRollSnaps {
    fn with_capacity(cap: usize) -> Self {
        Self {
            air: Vec::with_capacity(cap),
            plane: Vec::with_capacity(cap),
            mesh: Vec::with_capacity(cap),
            pads: Vec::with_capacity(cap),
            pads_checked: false,
            ball_clear_exact: false,
        }
    }

    fn clear(&mut self) {
        self.air.clear();
        self.plane.clear();
        self.mesh.clear();
        self.pads.clear();
        self.pads_checked = false;
        self.ball_clear_exact = false;
    }

    #[inline]
    fn snap_len(&self) -> usize {
        self.air.len().max(self.plane.len()).max(self.mesh.len())
    }

    fn copy_prefix_from(&mut self, src: &Self, len: usize) {
        self.clear();
        if len == 0 {
            return;
        }
        if src.air.len() >= len {
            self.air.extend_from_slice(&src.air[..len]);
        } else if src.plane.len() >= len {
            self.plane.extend_from_slice(&src.plane[..len]);
        } else if src.mesh.len() >= len {
            self.mesh.extend_from_slice(&src.mesh[..len]);
        } else {
            return;
        }
        if src.pads.len() >= len {
            self.pads.extend_from_slice(&src.pads[..len]);
        }
        self.pads_checked = src.pads_checked && (src.pads.is_empty() || self.pads.len() == len);
        self.ball_clear_exact = src.ball_clear_exact;
    }
}

/// Outcome of a prefix-skipping fast-stepper rollout with an optional interval-0 guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixRoll {
    /// Rollout completed through `tape.len()` bit-exact to a full rollout.
    Completed,
    /// Prefix and `[from_step..l0)` stayed bit-exact, and `check_l0` rejected the candidate at `l0`.
    AbortedAtGuard,
    /// Fast stepper could not cover the rollout (bounds, pad sweep, ball clearance, or domain exit).
    Fallback,
}

/// Cached arena snapshot for a window anchor `a` to avoid repeated `restore::car_state` (`serde_json`) and `Arena::clone`.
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

/// Bit-exact cache key for [`TrajArena`]'s reusable ball-only trajectory cache.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BallCacheKey {
    pos: [u32; 3],
    vel: [u32; 3],
    ang_vel: [u32; 3],
    rot_x: [u32; 3],
    rot_y: [u32; 3],
    rot_z: [u32; 3],
    tick_count_since_kickoff: u64,
    activation_state: ActivationState,
    deactivation_time: u32,
}

impl BallCacheKey {
    #[inline]
    fn from_ball(ball: &BallState) -> Self {
        Self {
            pos: ball.phys.pos.to_array().map(f32::to_bits),
            vel: ball.phys.vel.to_array().map(f32::to_bits),
            ang_vel: ball.phys.ang_vel.to_array().map(f32::to_bits),
            rot_x: ball.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
            rot_y: ball.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
            rot_z: ball.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
            tick_count_since_kickoff: ball.tick_count_since_kickoff,
            activation_state: ball.activation_state,
            deactivation_time: ball.deactivation_time.to_bits(),
        }
    }
}

#[inline]
fn ball_phys_finite(ball: &BallState) -> bool {
    ball.phys.pos.is_finite()
        && ball.phys.vel.is_finite()
        && ball.phys.ang_vel.is_finite()
        && ball.phys.rot_mat.x_axis.is_finite()
        && ball.phys.rot_mat.y_axis.is_finite()
        && ball.phys.rot_mat.z_axis.is_finite()
        && ball.deactivation_time.is_finite()
}

#[inline]
fn ball_wants_deactivation(ball: &BallState) -> bool {
    ball.activation_state == ActivationState::WantsDeactivation
}

#[inline]
fn ball_slice_wants_deactivation(states: &[BallState], steps: usize) -> bool {
    states.iter().take(steps + 1).any(ball_wants_deactivation)
}

/// Permanently demolished dummy car placed strictly outside all Soccar static planes (`z = 0`,
/// `z = 2048`, `|x| = 4096`) and all 16 collision meshes (`|y| <= 6000` UU; there is no infinite
/// `|y|` plane in Soccar).
///
/// Verified against `rocketsim-0.4.0`:
/// - Adding this car keeps `dynamic_body_idcs.len() == 2` and `arena.ball_only == false`, so
///   `collision_world.rs:167-172` sets `ball_only_ball_idx = None` (retained broadphase pair order,
///   not static-index sort) and `discrete_dynamics_world.rs:409-414` sets `single_ball = false`
///   (`skip_separated_special_rows = false`), matching 1-car arenas on simultaneous 2+ static-body
///   ball contacts.
/// - `sim/car/tick.rs:343-358` keeps a demoed car in `ActivationState::DisableSimulation` with
///   `CollisionFlags::NoContactResponse` whenever `demo_respawn_timer > TICK_TIME`; at `1.0e9_f32`
///   (ULP `64.0 >> TICK_TIME`), `(timer - TICK_TIME).max(0.0) == timer` forever so it never
///   respawns, skips `prepare_tick_start`/`apply_flip_zdamp_prepass`/wheel rays/integration/
///   `finish_physics_tick`, never builds contact manifolds (`collision_dispatcher.rs:702-705`),
///   and never joins any simulation island (`simulation_island_manager.rs:50-51`).
/// - `(0, 20_000, 1000)` UU = `(0, 400, 20)` BT lies well inside `AXIS_SWEEP_WORLD_HALF_EXTENT`
///   (`~10_485.74` BT) and converts cleanly in `CellGrid::get_cell_indices`.
#[inline]
fn dummy_demoed_car() -> CarState {
    let mut car = CarState::DEFAULT;
    car.phys.pos = Vec3A::new(0.0, 20_000.0, 1000.0);
    car.phys.vel = Vec3A::ZERO;
    car.phys.ang_vel = Vec3A::ZERO;
    car.phys.rot_mat = Mat3A::IDENTITY;
    car.is_demoed = true;
    car.demo_respawn_timer = 1.0e9;
    car
}

fn make_ball_arena(
    cfg: ArenaConfig,
    rs_team: rocketsim::Team,
    hitbox_config: CarBodyConfig,
) -> Arena {
    let mut arena = Arena::new_with_config(cfg);
    arena.add_car(rs_team, hitbox_config);
    arena.seed_car_state(0, dummy_demoed_car());
    // Flush the dummy car's initial `(0, 0, 0)` broadphase proxy to `(0, 20_000, 1000)` so it
    // holds zero overlapping pairs before the first cached ball rollout.
    arena.refresh_car_contact_state(0);
    arena.clear_persistent_manifolds();
    arena
}

/// Reusable 1-car Balanced RocketSim arenas (`arena_nopads` + lazy pad-enabled `arena`) paired with
/// a lazy ball-trajectory cache arena (`ball_arena`, holding one far-parked demoed dummy car so
/// RocketSim takes the non-`ball_only` 1-car dispatch/solver path), pure-Rust bit-exact
/// `FreeAirCar` / `FastPlaneCar` / `FastMeshCar` + `FastBoostPads`, and AABB-safe sleeping ball
/// (zero `Arena::clone` in inner loops).
struct TrajArena {
    arena: Option<Arena>,
    arena_nopads: Arena,
    ball_arena: Option<Arena>,
    ball_arena_clean_snap: Option<ArenaSnapshot>,
    cached_ball_key: Option<BallCacheKey>,
    cached_ball_states: Vec<BallState>,
    bullet_cache: BulletWindowCache,
    hitbox_config: CarBodyConfig,
    fast_plane_cfg: FastPlaneConfig,
    mesh_world: Option<&'static SoccarStaticWorld>,
    is_soccar: bool,
    rs_team: rocketsim::Team,
    tick: u64,
    tick_nopads: u64,
    pads_ball_parked: bool,
    nopads_ball_parked: bool,
    pad_specs: &'static [PadSpec],
    n_pads: usize,
}

impl TrajArena {
    fn new(hitbox: Hitbox, team: Team) -> Self {
        let hitbox_config = hitbox.config();
        let fast_plane_cfg = FastPlaneConfig::for_config(hitbox_config);
        let rs_team = match team {
            Team::Blue => rocketsim::Team::Blue,
            Team::Orange => rocketsim::Team::Orange,
        };
        let mut cfg_np = ArenaConfig::new(GameMode::Soccar);
        cfg_np.mem_weight_mode = ArenaMemWeightMode::Balanced;
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        cfg_np.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena_nopads.step_tick();
        }
        arena_nopads.add_car(rs_team, hitbox_config);
        let pad_specs = soccar_pad_specs();
        let n_pads = pad_specs.len().min(MAX_PADS);
        Self {
            arena: None,
            arena_nopads,
            ball_arena: None,
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::with_capacity(CONT_MAX_TICKS + 1),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config,
            fast_plane_cfg,
            mesh_world: soccar_static_world(),
            is_soccar: true,
            rs_team,
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            tick_nopads: restore::EXTRA_HIT_WARMUP_TICKS,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs,
            n_pads,
        }
    }

    #[inline]
    fn begin_window(&mut self) {
        self.bullet_cache.begin_window();
    }

    #[inline]
    fn end_window(&mut self) {
        self.bullet_cache.end_window();
    }

    #[inline]
    fn invalidate_bullet_tape_cache(&mut self) {
        self.bullet_cache.invalidate_tape();
    }

    #[inline]
    fn invalidate_bullet_ckpts(&mut self) {
        self.bullet_cache.invalidate_ckpts();
    }

    #[inline]
    fn last_roll_used_bullet(&self) -> bool {
        self.bullet_cache.last_roll_used_bullet
    }

    /// Ensures the exact 1-car-path ball cache covers `0..=steps`.
    ///
    /// Keeps the dummy demoed car instead of `Arena::step_ball_only_fast` because `step_ball_only_fast`
    /// asserts `arena.ball_only == true` (no cars), which sorts broadphase pairs by static index and
    /// sets `skip_separated_special_rows = true`, diverging from 1-car arenas on simultaneous multi-static
    /// seam contacts (`ball_arena_matches_one_car_soccar_on_multi_static_seam_bounces`). Rewinds via a
    /// cached clean `ArenaSnapshot` instead of re-teleporting through `BallState::DEFAULT` + refreshing.
    fn ensure_ball_cache(&mut self, ball: BallState, steps: usize) {
        let key = BallCacheKey::from_ball(&ball);
        if self.cached_ball_key != Some(key) {
            let start_ball = {
                let needs_sweep_reset = self.ball_arena.is_some();
                if !needs_sweep_reset {
                    let mut cfg = ArenaConfig::new(GameMode::Soccar);
                    cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
                    cfg.mutators.demo_mode = DemoMode::Disabled;
                    cfg.mutators.boost_pads_enabled = false;
                    cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                        pos: Vec3A::new(0.0, 0.0, -10_000.0),
                        is_big: false,
                    }]);
                    let created = make_ball_arena(cfg, self.rs_team, self.hitbox_config);
                    let mut clean = ArenaSnapshot::new();
                    created.save_snapshot(&mut clean);
                    self.ball_arena_clean_snap = Some(clean);
                    self.ball_arena = Some(created);
                }
                let ball_arena = self.ball_arena.as_mut().expect("ball_arena initialized");
                if needs_sweep_reset {
                    if let Some(clean) = self.ball_arena_clean_snap.as_ref() {
                        ball_arena.restore_snapshot(clean);
                    } else {
                        ball_arena.set_ball_state(BallState::DEFAULT);
                        ball_arena.refresh_car_contact_state(0);
                        ball_arena.clear_persistent_manifolds();
                    }
                }
                ball_arena.set_ball_state(ball);
                *ball_arena.get_ball_state()
            };
            self.cached_ball_states.clear();
            self.cached_ball_states.push(start_ball);
            self.cached_ball_key = Some(key);
        }
        self.extend_ball_cache(steps);
    }

    #[inline]
    fn extend_ball_cache(&mut self, steps: usize) {
        if self.cached_ball_states.len() <= steps {
            let ball_arena = self
                .ball_arena
                .as_mut()
                .expect("ball_arena initialized before extend_ball_cache");
            self.cached_ball_states
                .reserve(steps + 1 - self.cached_ball_states.len());
            while self.cached_ball_states.len() <= steps {
                ball_arena.step_tick();
                self.cached_ball_states.push(*ball_arena.get_ball_state());
            }
        }
    }

    #[inline]
    fn ball_step_state(
        &mut self,
        ball: BallState,
        step: usize,
        cache_ready: &mut bool,
    ) -> BallState {
        if !*cache_ready {
            self.ensure_ball_cache(ball, step);
            *cache_ready = true;
        } else {
            self.extend_ball_cache(step);
        }
        self.cached_ball_states[step]
    }

    #[inline]
    fn is_ball_clear_at(
        &mut self,
        ball: BallState,
        ball_clr: &BallClearance,
        pos: Vec3A,
        step: usize,
        cache_ready: &mut bool,
        used_exact_ball: &mut bool,
    ) -> bool {
        // An active car overlapping a `WantsDeactivation` ball's swept broadphase AABB suppresses
        // `WantsDeactivation -> Sleeping` (`simulation_island_manager.rs:76-78`), even beyond
        // `EXACT_BALL_CLEAR_R` on diagonals.
        if ball_wants_deactivation(&ball) {
            return false;
        }
        if ball_clr.is_clear_at(pos, step) {
            return true;
        }
        if !ball_phys_finite(&ball) || !pos.is_finite() {
            return false;
        }
        if step == 0
            && ball.phys.pos.abs().max_element() < 100_000.0
            && (pos - ball.phys.pos).length_squared()
                <= (EXACT_BALL_CLEAR_R - 1.0) * (EXACT_BALL_CLEAR_R - 1.0)
        {
            return false;
        }
        let bs = self.ball_step_state(ball, step, cache_ready);
        *used_exact_ball = true;
        !ball_wants_deactivation(&bs)
            && (pos - bs.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
    }

    #[inline]
    fn cached_ball_slice(&self, ball: &BallState, steps: usize) -> Option<&[BallState]> {
        if self.cached_ball_states.len() > steps
            && self.cached_ball_key == Some(BallCacheKey::from_ball(ball))
        {
            Some(&self.cached_ball_states)
        } else {
            None
        }
    }

    fn ensure_pads_arena(&mut self) -> &mut Arena {
        let rs_team = self.rs_team;
        let hitbox_config = self.hitbox_config;
        self.arena.get_or_insert_with(|| {
            let mut config = ArenaConfig::new(GameMode::Soccar);
            config.mem_weight_mode = ArenaMemWeightMode::Balanced;
            config.mutators.demo_mode = DemoMode::Disabled;
            let mut arena = Arena::new_with_config(config);
            for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
                arena.step_tick();
            }
            arena.add_car(rs_team, hitbox_config);
            arena
        })
    }

    fn snap_from_frame(
        &self,
        frames: &[Frame],
        row: usize,
        end_row: usize,
        p: usize,
    ) -> Option<FrameSnap> {
        let fr = frames.get(row)?;
        let car_row = car_at(frames, row, p)?;
        let car = restore::car_state(car_row).ok()?;
        let extra_hit_age = car
            .last_extra_hit_tick
            .and_then(|t| fr.sim_tick.checked_sub(t));
        let ball = BallState {
            phys: restore::phys(&fr.state.ball.body),
            tick_count_since_kickoff: fr.state.ball.ticks_since_kickoff,
            ..BallState::default()
        };
        let hi = end_row.min(frames.len().saturating_sub(1));
        let max_dt = (hi.saturating_sub(row)) as f32 / 120.0 + 0.10;
        let mut avail_mask = 0u64;
        for idx in 0..self.n_pads.min(64) {
            if fr.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0) <= max_dt {
                avail_mask |= 1u64 << idx;
            }
        }
        const CHECK_PAD_DIST_SQ: f32 = 620.0 * 620.0;
        let mut use_pad_mask = 0u64;
        let mut check_pad_mask = 0u64;
        if avail_mask != 0 {
            for r in row..=hi {
                if let Some(c) = car_at(frames, r, p) {
                    let pos = Vec3A::from(c.body.position);
                    if pos.z > 700.0 {
                        continue;
                    }
                    let mut m = avail_mask & !use_pad_mask;
                    while m != 0 {
                        let idx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let d2 = pos.distance_squared(self.pad_specs[idx].pos);
                        if d2 < CHECK_PAD_DIST_SQ {
                            check_pad_mask |= 1u64 << idx;
                            if d2 < PAD_SKIP_DIST_SQ {
                                use_pad_mask |= 1u64 << idx;
                            }
                        }
                    }
                }
            }
        }
        let use_pads = use_pad_mask != 0;
        if !use_pads {
            check_pad_mask = 0;
        }
        let mut pads = [0.0f32; MAX_PADS];
        if use_pads {
            for (idx, slot) in pads.iter_mut().take(self.n_pads).enumerate() {
                *slot = fr.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0);
            }
        }
        let fast_plane_init = (self.fast_plane_cfg.within_plane_margin()
            && FastPlaneCar::can_start(&car))
        .then(|| select_plane_for_pos(car.phys.pos))
        .flatten()
        .map(|plane| FastPlaneCar::new(car, &self.fast_plane_cfg, plane));
        let fast_mesh_init = if fast_plane_init.is_none()
            && let Some(world) = self.mesh_world
        {
            FastMeshCar::new_refreshed(car, &self.fast_plane_cfg, world)
        } else {
            None
        };
        Some(FrameSnap {
            car,
            sim_tick: fr.sim_tick,
            extra_hit_age,
            ball,
            pads,
            n_pads: self.n_pads,
            use_pads,
            check_pad_mask,
            fast_plane_init,
            fast_mesh_init,
        })
    }

    #[inline]
    fn init_roll_pads(&self, snap: &FrameSnap, need_pads: bool) -> Option<PadMode> {
        if !need_pads {
            return Some(PadMode::None);
        }
        if self.is_soccar && snap.n_pads == SOCCAR_NUM_PADS {
            FastBoostPads::new_soccar_from_cooldowns(
                &snap.pads[..SOCCAR_NUM_PADS],
                self.tick,
                &snap.car,
                self.hitbox_config,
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
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        from_step: usize,
        need_pads: bool,
    ) -> Option<PadMode> {
        if !need_pads {
            if snaps
                .pads
                .get(from_step - 1)
                .is_some_and(FastBoostPads::picked_up_any)
            {
                return None;
            }
            return Some(PadMode::None);
        }
        if !snaps.pads_checked {
            return None;
        }
        if self.is_soccar && snap.n_pads == SOCCAR_NUM_PADS {
            snaps.pads.get(from_step - 1).copied().map(PadMode::Fast)
        } else if snaps.pads.is_empty() {
            let prev_start = if from_step == 1 {
                snap.car.phys.pos
            } else {
                cur_rolled[from_step - 2].phys.pos
            };
            let prev_end = cur_rolled[from_step - 1].phys.pos;
            Some(PadMode::Conservative(Some(
                prev_start + (prev_end - prev_start) * 0.5,
            )))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_mesh_roll_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        world: &SoccarStaticWorld,
        fast: &mut FastMeshCar,
        pad_mode: &mut PadMode,
        ball_state: &mut RollBallState,
        tail: &[Controls],
        start_step: usize,
        want_ball0: bool,
        car_out: &mut Vec<CarState>,
        mut fast_snaps: Option<&mut FastRollSnaps>,
        l0_stop: Option<usize>,
        check_l0: &mut F,
    ) -> FastLoopOutcome
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if !self.is_ball_clear_at(
            ball_state.ball,
            &ball_state.clr,
            fast.state.phys.pos,
            start_step,
            &mut ball_state.cache_ready,
            &mut ball_state.used_exact,
        ) {
            return FastLoopOutcome::Fallback {
                wants_deactivation: false,
            };
        }
        for (off, c) in tail.iter().enumerate() {
            let tick_start_pos_uu = fast.state.phys.pos;
            let stepped = if PROBE {
                fast.step_tick_probe(&self.fast_plane_cfg, world, restore::controls(c))
            } else {
                let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                fast.step_tick_with_snap(
                    &self.fast_plane_cfg,
                    world,
                    restore::controls(c),
                    snap_pos,
                )
            };
            if !stepped {
                return FastLoopOutcome::Fallback {
                    wants_deactivation: false,
                };
            }
            let pad_hit = if PROBE {
                false
            } else {
                let mut ba = fast.boost_amount();
                let (picked_up, hit) = pad_mode.after_step(
                    &mut fast.state,
                    &mut ba,
                    self.hitbox_config,
                    tick_start_pos_uu,
                    self.pad_specs,
                    snap.check_pad_mask,
                );
                if picked_up {
                    let boost_after = fast.state.boost;
                    fast.set_boost_amount(ba);
                    fast.state.boost = boost_after;
                }
                hit
            };
            let next_step = start_step + off + 1;
            if pad_hit
                || !self.is_ball_clear_at(
                    ball_state.ball,
                    &ball_state.clr,
                    fast.state.phys.pos,
                    next_step,
                    &mut ball_state.cache_ready,
                    &mut ball_state.used_exact,
                )
            {
                return FastLoopOutcome::Fallback {
                    wants_deactivation: false,
                };
            }
            car_out.push(fast.state);
            if let Some(fs) = fast_snaps.as_deref_mut() {
                fs.mesh.push(*fast);
                if !PROBE && let Some(p) = pad_mode.fast_state() {
                    fs.pads.push(p);
                }
            }
            if l0_stop == Some(next_step) {
                let ball0 = if want_ball0 {
                    Some(self.ball_step_state(
                        ball_state.ball,
                        next_step,
                        &mut ball_state.cache_ready,
                    ))
                } else {
                    None
                };
                if ball_state.cache_ready
                    && ball_slice_wants_deactivation(&self.cached_ball_states, next_step)
                {
                    return FastLoopOutcome::Fallback {
                        wants_deactivation: true,
                    };
                }
                if !check_l0(car_out, ball0.as_ref()) {
                    return FastLoopOutcome::AbortedAtGuard(ball0);
                }
            }
        }
        FastLoopOutcome::Completed
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mesh_prefix_guarded<const PROBE: bool, F>(
        &self,
        snap: &FrameSnap,
        world: &SoccarStaticWorld,
        fast: &mut FastMeshCar,
        pad_mode: &mut PadMode,
        ball_clr: &BallClearance,
        exact_ball: Option<&[BallState]>,
        tail: &[Controls],
        start_step: usize,
        car_out: &mut Vec<CarState>,
        l0_stop: Option<usize>,
        mut check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        let is_ball_clear = |pos: Vec3A, step: usize| {
            ball_clr.is_clear_at(pos, step)
                || exact_ball.is_some_and(|bs| {
                    !ball_wants_deactivation(&bs[step])
                        && (pos - bs[step].phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
                })
        };
        if !is_ball_clear(fast.state.phys.pos, start_step) {
            return PrefixRoll::Fallback;
        }
        for (off, c) in tail.iter().enumerate() {
            let tick_start_pos_uu = fast.state.phys.pos;
            let stepped = if PROBE {
                fast.step_tick_probe(&self.fast_plane_cfg, world, restore::controls(c))
            } else {
                let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                fast.step_tick_with_snap(
                    &self.fast_plane_cfg,
                    world,
                    restore::controls(c),
                    snap_pos,
                )
            };
            if !stepped {
                return PrefixRoll::Fallback;
            }
            let pad_hit = if PROBE {
                false
            } else {
                let mut ba = fast.boost_amount();
                let (picked_up, hit) = pad_mode.after_step(
                    &mut fast.state,
                    &mut ba,
                    self.hitbox_config,
                    tick_start_pos_uu,
                    self.pad_specs,
                    snap.check_pad_mask,
                );
                if picked_up {
                    let boost_after = fast.state.boost;
                    fast.set_boost_amount(ba);
                    fast.state.boost = boost_after;
                }
                hit
            };
            let next_step = start_step + off + 1;
            if pad_hit || !is_ball_clear(fast.state.phys.pos, next_step) {
                return PrefixRoll::Fallback;
            }
            car_out.push(fast.state);
            if l0_stop == Some(next_step) && !check_l0(car_out) {
                return PrefixRoll::AbortedAtGuard;
            }
        }
        PrefixRoll::Completed
    }

    /// Tries the pure-Rust `FreeAirCar`, `FastPlaneCar` (with seamless mesh promotion), and
    /// `FastMeshCar` steppers from tick 0. When `PROBE` is `true` (FD Jacobian columns only,
    /// requiring `!need_pads`), calls unquantized `step_tick_probe`.
    #[allow(clippy::too_many_arguments)]
    fn roll_fast_paths_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        need_pads: bool,
        can_boost: bool,
        can_jump: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        mut fast_snaps: Option<&mut FastRollSnaps>,
        l0_stop: Option<usize>,
        mut check_l0: F,
    ) -> FastPathResult
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if PROBE && need_pads {
            return FastPathResult::Fallback;
        }
        let steps = tape.len();
        let mut can_fast_ball = !ball_wants_deactivation(&snap.ball)
            && (!need_ball || ball_phys_finite(&snap.ball))
            && self
                .cached_ball_slice(&snap.ball, steps)
                .is_none_or(|bs| !ball_slice_wants_deactivation(bs, steps));
        let init_pad_mode = if can_fast_ball {
            if PROBE {
                Some(PadMode::None)
            } else {
                self.init_roll_pads(snap, need_pads)
            }
        } else {
            None
        };

        if can_fast_ball
            && let Some(mut pad_mode) = init_pad_mode
            && FreeAirCar::can_start(&snap.car)
            && in_free_air_oriented(
                snap.car.phys.pos,
                snap.car.phys.rot_mat,
                &self.hitbox_config,
            )
        {
            let ball_clr = ball_clearance_for_car(
                &snap.car, &snap.ball, steps, can_boost, can_jump, need_pads,
            );
            let mut ball_cache_ready = false;
            let mut used_exact_ball = false;
            if self.is_ball_clear_at(
                snap.ball,
                &ball_clr,
                snap.car.phys.pos,
                0,
                &mut ball_cache_ready,
                &mut used_exact_ball,
            ) {
                let mut fast = FreeAirCar::new(snap.car, self.hitbox_config);
                car_out.clear();
                car_out.reserve(steps);
                if let Some(fs) = fast_snaps.as_deref_mut() {
                    fs.air.clear();
                    fs.air.reserve(steps);
                    fs.pads.clear();
                    if !PROBE && pad_mode.fast_state().is_some() {
                        fs.pads.reserve(steps);
                    }
                }
                let mut ok = true;
                for (step, c) in tape.iter().enumerate() {
                    let tick_start_pos_uu = fast.state.phys.pos;
                    if PROBE {
                        fast.step_tick_probe(restore::controls(c));
                    } else {
                        let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                        fast.step_tick_with_snap(restore::controls(c), snap_pos);
                    }
                    let pad_hit = if PROBE {
                        false
                    } else {
                        let mut ba = fast.boost_amount();
                        let (picked_up, hit) = pad_mode.after_step(
                            &mut fast.state,
                            &mut ba,
                            self.hitbox_config,
                            tick_start_pos_uu,
                            self.pad_specs,
                            snap.check_pad_mask,
                        );
                        if picked_up {
                            let boost_after = fast.state.boost;
                            fast.set_boost_amount(ba);
                            fast.state.boost = boost_after;
                        }
                        hit
                    };
                    let p = fast.state.phys.pos;
                    let next_step = step + 1;
                    let out_of_air =
                        !in_free_air_oriented(p, fast.state.phys.rot_mat, &self.hitbox_config);
                    if out_of_air || pad_hit {
                        ok = false;
                        break;
                    }
                    if !self.is_ball_clear_at(
                        snap.ball,
                        &ball_clr,
                        p,
                        next_step,
                        &mut ball_cache_ready,
                        &mut used_exact_ball,
                    ) {
                        can_fast_ball = false;
                        ok = false;
                        break;
                    }
                    car_out.push(fast.state);
                    if let Some(fs) = fast_snaps.as_deref_mut() {
                        fs.air.push(fast);
                        if !PROBE && let Some(pad_state) = pad_mode.fast_state() {
                            fs.pads.push(pad_state);
                        }
                    }
                    if l0_stop == Some(next_step) {
                        let ball0 = if ball_out.is_some() {
                            Some(self.ball_step_state(snap.ball, next_step, &mut ball_cache_ready))
                        } else {
                            None
                        };
                        if ball_cache_ready
                            && ball_slice_wants_deactivation(&self.cached_ball_states, next_step)
                        {
                            can_fast_ball = false;
                            ok = false;
                            break;
                        }
                        if !check_l0(car_out, ball0.as_ref()) {
                            if let Some(fs) = fast_snaps {
                                fs.clear();
                            }
                            return FastPathResult::AbortedAtGuard(ball0.unwrap_or(snap.ball));
                        }
                    }
                }
                if ok {
                    let ball_end = if need_ball {
                        self.ball_step_state(snap.ball, steps, &mut ball_cache_ready)
                    } else {
                        if used_exact_ball {
                            self.extend_ball_cache(steps);
                        }
                        snap.ball
                    };
                    if ball_cache_ready
                        && ball_slice_wants_deactivation(&self.cached_ball_states, steps)
                    {
                        can_fast_ball = false;
                    } else {
                        if let Some(fs) = fast_snaps {
                            debug_assert_eq!(
                                fs.pads.len(),
                                if !PROBE && pad_mode.fast_state().is_some() {
                                    steps
                                } else {
                                    0
                                }
                            );
                            fs.pads_checked = need_pads;
                            fs.ball_clear_exact = used_exact_ball;
                        }
                        if need_ball && let Some(bo) = ball_out {
                            bo.clear();
                            bo.extend_from_slice(&self.cached_ball_states[1..1 + steps]);
                        }
                        return FastPathResult::Completed {
                            ball_end,
                            used_free_air: true,
                        };
                    }
                }
                if let Some(fs) = fast_snaps.as_deref_mut() {
                    fs.clear();
                }
            } else {
                can_fast_ball = false;
            }
        }

        if can_fast_ball
            && let Some(mut pad_mode) = init_pad_mode
            && let Some(mut fast) = snap.fast_plane_init
        {
            let mut ball_state = RollBallState {
                ball: snap.ball,
                clr: ball_clearance_for_car(
                    &snap.car, &snap.ball, steps, can_boost, can_jump, need_pads,
                ),
                cache_ready: false,
                used_exact: false,
            };
            if self.is_ball_clear_at(
                ball_state.ball,
                &ball_state.clr,
                fast.state.phys.pos,
                0,
                &mut ball_state.cache_ready,
                &mut ball_state.used_exact,
            ) {
                car_out.clear();
                car_out.reserve(steps);
                if let Some(fs) = fast_snaps.as_deref_mut() {
                    fs.plane.clear();
                    fs.plane.reserve(steps);
                    fs.pads.clear();
                    if !PROBE && pad_mode.fast_state().is_some() {
                        fs.pads.reserve(steps);
                    }
                }
                let mut ok = true;
                let mut promoted: Option<(usize, FastMeshCar)> = None;
                for (step, c) in tape.iter().enumerate() {
                    let tick_start_pos_uu = fast.state.phys.pos;
                    let prev_fast = fast;
                    let stepped = if PROBE {
                        fast.step_tick_probe(&self.fast_plane_cfg, restore::controls(c))
                    } else {
                        let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                        fast.step_tick_with_snap(
                            &self.fast_plane_cfg,
                            restore::controls(c),
                            snap_pos,
                        )
                    };
                    if !stepped {
                        if self.mesh_world.is_some()
                            && self.fast_plane_cfg.within_plane_margin()
                            && !fast.plane().contains_pos(fast.world_pos_bt() * BT_TO_UU)
                            && FastMeshCar::can_start(&prev_fast.state)
                        {
                            promoted = Some((step, FastMeshCar::new_from_plane(prev_fast)));
                        }
                        ok = false;
                        break;
                    }
                    let pad_hit = if PROBE {
                        false
                    } else {
                        let mut ba = fast.boost_amount();
                        let (picked_up, hit) = pad_mode.after_step(
                            &mut fast.state,
                            &mut ba,
                            self.hitbox_config,
                            tick_start_pos_uu,
                            self.pad_specs,
                            snap.check_pad_mask,
                        );
                        if picked_up {
                            let boost_after = fast.state.boost;
                            fast.set_boost_amount(ba);
                            fast.state.boost = boost_after;
                        }
                        hit
                    };
                    let next_step = step + 1;
                    if pad_hit
                        || !self.is_ball_clear_at(
                            ball_state.ball,
                            &ball_state.clr,
                            fast.state.phys.pos,
                            next_step,
                            &mut ball_state.cache_ready,
                            &mut ball_state.used_exact,
                        )
                    {
                        ok = false;
                        break;
                    }
                    car_out.push(fast.state);
                    if let Some(fs) = fast_snaps.as_deref_mut() {
                        fs.plane.push(fast);
                        if !PROBE && let Some(pad_state) = pad_mode.fast_state() {
                            fs.pads.push(pad_state);
                        }
                    }
                    if l0_stop == Some(next_step) {
                        let ball0 = if ball_out.is_some() {
                            Some(self.ball_step_state(
                                ball_state.ball,
                                next_step,
                                &mut ball_state.cache_ready,
                            ))
                        } else {
                            None
                        };
                        if ball_state.cache_ready
                            && ball_slice_wants_deactivation(&self.cached_ball_states, next_step)
                        {
                            can_fast_ball = false;
                            ok = false;
                            break;
                        }
                        if !check_l0(car_out, ball0.as_ref()) {
                            if let Some(fs) = fast_snaps {
                                fs.clear();
                            }
                            return FastPathResult::AbortedAtGuard(ball0.unwrap_or(snap.ball));
                        }
                    }
                }
                if let Some((start_step, mut mesh_fast)) = promoted {
                    let world = self.mesh_world.expect("checked before promotion");
                    ball_state.clr = ball_clearance_for_mesh(
                        &snap.car, &snap.ball, steps, can_boost, can_jump, need_pads,
                    );
                    if let Some(fs) = fast_snaps.as_deref_mut() {
                        fs.mesh.clear();
                        fs.mesh.reserve(steps);
                        fs.mesh
                            .extend(fs.plane.drain(..).map(FastMeshCar::new_from_plane));
                    }
                    match self.step_mesh_roll_guarded::<PROBE, _>(
                        snap,
                        world,
                        &mut mesh_fast,
                        &mut pad_mode,
                        &mut ball_state,
                        &tape[start_step..],
                        start_step,
                        ball_out.is_some(),
                        car_out,
                        fast_snaps.as_deref_mut(),
                        l0_stop,
                        &mut check_l0,
                    ) {
                        FastLoopOutcome::Completed => ok = true,
                        FastLoopOutcome::AbortedAtGuard(ball0) => {
                            if let Some(fs) = fast_snaps {
                                fs.clear();
                            }
                            return FastPathResult::AbortedAtGuard(ball0.unwrap_or(snap.ball));
                        }
                        FastLoopOutcome::Fallback { wants_deactivation } => {
                            if wants_deactivation {
                                can_fast_ball = false;
                            }
                            ok = false;
                        }
                    }
                }
                if ok {
                    let ball_end = if need_ball {
                        self.ball_step_state(ball_state.ball, steps, &mut ball_state.cache_ready)
                    } else {
                        if ball_state.used_exact {
                            self.extend_ball_cache(steps);
                        }
                        snap.ball
                    };
                    if ball_state.cache_ready
                        && ball_slice_wants_deactivation(&self.cached_ball_states, steps)
                    {
                        can_fast_ball = false;
                    } else {
                        if let Some(fs) = fast_snaps {
                            debug_assert_eq!(
                                fs.pads.len(),
                                if !PROBE && pad_mode.fast_state().is_some() {
                                    steps
                                } else {
                                    0
                                }
                            );
                            fs.pads_checked = need_pads;
                            fs.ball_clear_exact = ball_state.used_exact;
                        }
                        if need_ball && let Some(bo) = ball_out {
                            bo.clear();
                            bo.extend_from_slice(&self.cached_ball_states[1..1 + steps]);
                        }
                        return FastPathResult::Completed {
                            ball_end,
                            used_free_air: false,
                        };
                    }
                }
                if let Some(fs) = fast_snaps.as_deref_mut() {
                    fs.clear();
                }
            }
        }

        if can_fast_ball
            && snap.fast_plane_init.is_none()
            && let Some(world) = self.mesh_world
            && let Some(mut pad_mode) = init_pad_mode
            && let Some(mut fast) = snap.fast_mesh_init
        {
            let mut ball_state = RollBallState {
                ball: snap.ball,
                clr: ball_clearance_for_mesh(
                    &snap.car, &snap.ball, steps, can_boost, can_jump, need_pads,
                ),
                cache_ready: false,
                used_exact: false,
            };
            car_out.clear();
            car_out.reserve(steps);
            if let Some(fs) = fast_snaps.as_deref_mut() {
                fs.mesh.clear();
                fs.mesh.reserve(steps);
                fs.pads.clear();
                if !PROBE && pad_mode.fast_state().is_some() {
                    fs.pads.reserve(steps);
                }
            }
            match self.step_mesh_roll_guarded::<PROBE, _>(
                snap,
                world,
                &mut fast,
                &mut pad_mode,
                &mut ball_state,
                tape,
                0,
                ball_out.is_some(),
                car_out,
                fast_snaps.as_deref_mut(),
                l0_stop,
                &mut check_l0,
            ) {
                FastLoopOutcome::Completed => {
                    let ball_end = if need_ball {
                        self.ball_step_state(ball_state.ball, steps, &mut ball_state.cache_ready)
                    } else {
                        if ball_state.used_exact {
                            self.extend_ball_cache(steps);
                        }
                        snap.ball
                    };
                    if !(ball_state.cache_ready
                        && ball_slice_wants_deactivation(&self.cached_ball_states, steps))
                    {
                        if let Some(fs) = fast_snaps {
                            debug_assert_eq!(
                                fs.pads.len(),
                                if !PROBE && pad_mode.fast_state().is_some() {
                                    steps
                                } else {
                                    0
                                }
                            );
                            fs.pads_checked = need_pads;
                            fs.ball_clear_exact = ball_state.used_exact;
                        }
                        if need_ball && let Some(bo) = ball_out {
                            bo.clear();
                            bo.extend_from_slice(&self.cached_ball_states[1..1 + steps]);
                        }
                        return FastPathResult::Completed {
                            ball_end,
                            used_free_air: false,
                        };
                    }
                }
                FastLoopOutcome::AbortedAtGuard(ball0) => {
                    if let Some(fs) = fast_snaps {
                        fs.clear();
                    }
                    return FastPathResult::AbortedAtGuard(ball0.unwrap_or(snap.ball));
                }
                FastLoopOutcome::Fallback { .. } => {}
            }
            if let Some(fs) = fast_snaps {
                fs.clear();
            }
        }

        FastPathResult::Fallback
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_bullet_from_zero<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_pads: bool,
        park_ball: bool,
        car_out: &mut Vec<CarState>,
        mut ball_out: Option<&mut Vec<BallState>>,
        l0_stop: Option<usize>,
        check_l0: F,
        ckpts: [usize; 2],
    ) -> (BallState, bool)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if need_pads && self.arena.is_none() {
            let _ = self.ensure_pads_arena();
        }
        let steps = tape.len();
        let armed = self.bullet_cache.armed;
        let save_c0 = if ckpts[0] > 0 && ckpts[0] < steps {
            ckpts[0]
        } else {
            0
        };
        let save_c1 = if ckpts[1] > save_c0 && ckpts[1] < steps {
            ckpts[1]
        } else {
            0
        };
        let record_ckpts = armed && (save_c0 != 0 || save_c1 != 0);
        let (arena, tick_slot, ball_parked) = if need_pads {
            (
                self.arena.as_mut().expect("ensured"),
                &mut self.tick,
                &mut self.pads_ball_parked,
            )
        } else {
            (
                &mut self.arena_nopads,
                &mut self.tick_nopads,
                &mut self.nopads_ball_parked,
            )
        };
        {
            let (base_snaps, base_valid) = if need_pads {
                (
                    &mut self.bullet_cache.pads_base,
                    &mut self.bullet_cache.pads_valid,
                )
            } else {
                (
                    &mut self.bullet_cache.nopads_base,
                    &mut self.bullet_cache.nopads_valid,
                )
            };
            prepare_bullet_base(
                arena,
                tick_slot,
                ball_parked,
                base_snaps,
                base_valid,
                armed,
                snap,
                need_pads,
                park_ball,
            );
        }
        car_out.clear();
        car_out.reserve(steps);
        if let Some(bo) = ball_out.as_deref_mut() {
            bo.clear();
            bo.reserve(steps);
        }
        if record_ckpts {
            self.bullet_cache.ckpt_count = 0;
            self.bullet_cache.ckpt_need_pads = need_pads;
            self.bullet_cache.ckpt_park_ball = park_ball;
            self.bullet_cache.ckpt_is_probe = PROBE;
        }
        let ckpt_steps = &mut self.bullet_cache.ckpt_steps;
        let ckpt_snaps = &mut self.bullet_cache.ckpt_snaps;
        let ckpt_count = &mut self.bullet_cache.ckpt_count;
        step_bullet_loop::<PROBE, _>(
            arena,
            tick_slot,
            snap,
            tape,
            0,
            car_out,
            ball_out,
            l0_stop,
            check_l0,
            |next_step, a| {
                if record_ckpts && (next_step == save_c0 || next_step == save_c1) && *ckpt_count < 2
                {
                    a.save_snapshot(&mut ckpt_snaps[*ckpt_count]);
                    ckpt_steps[*ckpt_count] = next_step;
                    *ckpt_count += 1;
                }
            },
        )
    }

    /// Rolls `tape` from `snap` into reusable `car_out` and optional `ball_out` buffers.
    /// Returns `(ball_end, used_free_air)`. Uses `FreeAirCar` / `FastPlaneCar` / `FastMeshCar` +
    /// `FastBoostPads` / sleeping ball / `arena_nopads` whenever bit-identical to Soccar.
    fn roll_into_opt(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
    ) -> (BallState, bool) {
        self.roll_into_opt_snaps(snap, tape, need_ball, car_out, ball_out, None)
    }

    /// Like [`Self::roll_into_opt`], additionally recording per-tick `FreeAirCar` / `FastPlaneCar` /
    /// `FastMeshCar` (and `FastBoostPads` when active) snapshots into `fast_snaps` (when `Some`) so
    /// both Stage 1 discrete candidates (`first_diff > 0`) and Stage 2 LM preview FD columns
    /// (`pr.lo > 0`) can skip the unchanged prefix bit-exactly.
    fn roll_into_opt_snaps(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        fast_snaps: Option<&mut FastRollSnaps>,
    ) -> (BallState, bool) {
        self.roll_into_opt_snaps_ckpts(snap, tape, need_ball, car_out, ball_out, fast_snaps, [0, 0])
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_into_opt_snaps_ckpts(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        fast_snaps: Option<&mut FastRollSnaps>,
        ckpts: [usize; 2],
    ) -> (BallState, bool) {
        let (ball_end, used_free_air, _) = self.roll_into_guarded_ckpts(
            snap,
            tape,
            need_ball,
            car_out,
            ball_out,
            fast_snaps,
            None,
            |_, _| true,
            ckpts,
        );
        (ball_end, used_free_air)
    }

    /// Like [`Self::roll_into_opt_snaps`], optionally checking an interval-0 guard `check_l0` right
    /// after tick `l0` (`step + 1 == l0 < steps`) so rejected Stage 1 and Stage 2 line-search trials
    /// abort after `l0` (~6-10) ticks instead of rolling the entire 42-64 tick preview horizon.
    /// Returns `(ball_end, used_free_air, completed)`.
    #[allow(clippy::too_many_arguments)]
    fn roll_into_guarded<F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        fast_snaps: Option<&mut FastRollSnaps>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (BallState, bool, bool)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        self.roll_into_guarded_ckpts(
            snap,
            tape,
            need_ball,
            car_out,
            ball_out,
            fast_snaps,
            guard_l0,
            check_l0,
            [0, 0],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_into_guarded_ckpts<F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        mut ball_out: Option<&mut Vec<BallState>>,
        mut fast_snaps: Option<&mut FastRollSnaps>,
        guard_l0: Option<usize>,
        mut check_l0: F,
        ckpts: [usize; 2],
    ) -> (BallState, bool, bool)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if let Some(fs) = fast_snaps.as_deref_mut() {
            fs.clear();
        }
        let need_ball = need_ball || ball_out.is_some();
        let steps = tape.len();
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);

        match self.roll_fast_paths_guarded::<false, _>(
            snap,
            tape,
            need_ball,
            need_pads,
            can_boost,
            can_jump,
            car_out,
            ball_out.as_deref_mut(),
            fast_snaps,
            l0_stop,
            &mut check_l0,
        ) {
            FastPathResult::Completed {
                ball_end,
                used_free_air,
            } => {
                self.bullet_cache.last_roll_used_bullet = false;
                return (ball_end, used_free_air, true);
            }
            FastPathResult::AbortedAtGuard(ball0) => {
                self.bullet_cache.last_roll_used_bullet = false;
                return (ball0, false, false);
            }
            FastPathResult::Fallback => {}
        }

        self.bullet_cache.last_roll_used_bullet = true;
        let park_ball = compute_park_ball(snap, steps, need_ball, need_pads, can_boost, can_jump);
        let (ball_end, completed) = self.roll_bullet_from_zero::<false, _>(
            snap, tape, need_pads, park_ball, car_out, ball_out, l0_stop, check_l0, ckpts,
        );
        (ball_end, false, completed)
    }

    /// Rolls an exact (`PROBE = false`) pure-Rust fast-stepper trajectory without falling back to
    /// Bullet (guaranteeing zero Bullet cost for the Pass-0 median-polish tier).
    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_exact_guarded<F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        mut fast_snaps: Option<&mut FastRollSnaps>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (BallState, bool)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if let Some(fs) = fast_snaps.as_deref_mut() {
            fs.clear();
        }
        let need_ball = need_ball || ball_out.is_some();
        let steps = tape.len();
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        match self.roll_fast_paths_guarded::<false, _>(
            snap, tape, need_ball, need_pads, can_boost, can_jump, car_out, ball_out, fast_snaps,
            l0_stop, check_l0,
        ) {
            FastPathResult::Completed { ball_end, .. } => {
                self.bullet_cache.last_roll_used_bullet = false;
                (ball_end, true)
            }
            FastPathResult::AbortedAtGuard(ball0) => {
                self.bullet_cache.last_roll_used_bullet = false;
                (ball0, false)
            }
            FastPathResult::Fallback => (snap.ball, false),
        }
    }

    /// Tries rolling an unquantized (`step_tick_probe`) base trajectory purely on the Rust fast
    /// stepper (`!need_pads`), recording per-tick `fast_snaps` with zero Bullet fallback.
    fn try_roll_fast_probe_base(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        fast_snaps: &mut FastRollSnaps,
    ) -> bool {
        fast_snaps.clear();
        let need_ball = need_ball || ball_out.is_some();
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        if !need_pads
            && matches!(
                self.roll_fast_paths_guarded::<true, _>(
                    snap,
                    tape,
                    need_ball,
                    false,
                    can_boost,
                    can_jump,
                    car_out,
                    ball_out,
                    Some(fast_snaps),
                    None,
                    |_, _| true,
                ),
                FastPathResult::Completed { .. }
            )
        {
            self.bullet_cache.last_roll_used_bullet = false;
            true
        } else {
            fast_snaps.clear();
            false
        }
    }

    /// Rolls the consistent unquantized FD/screening base trajectory (`step_tick_probe`), recording
    /// either per-tick `fast_snaps` (`ProbeMode::Fast`, `!need_pads`) or sparse Bullet
    /// `ArenaSnapshot` checkpoints at `ckpts` (`ProbeMode::Bullet`).
    #[allow(clippy::too_many_arguments)]
    fn roll_into_probe_base(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        mut ball_out: Option<&mut Vec<BallState>>,
        fast_snaps: &mut FastRollSnaps,
        ckpts: [usize; 2],
    ) -> ProbeMode {
        if self.try_roll_fast_probe_base(
            snap,
            tape,
            need_ball,
            car_out,
            ball_out.as_deref_mut(),
            fast_snaps,
        ) {
            return ProbeMode::Fast;
        }
        let need_ball = need_ball || ball_out.is_some();
        let steps = tape.len();
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        self.bullet_cache.last_roll_used_bullet = true;
        let park_ball = compute_park_ball(snap, steps, need_ball, need_pads, can_boost, can_jump);
        let _ = self.roll_bullet_from_zero::<true, _>(
            snap,
            tape,
            need_pads,
            park_ball,
            car_out,
            ball_out,
            None,
            |_, _| true,
            ckpts,
        );
        ProbeMode::Bullet
    }

    /// Tries a full-length unquantized pure-Rust fast-stepper probe from tick 0 without falling back
    /// to Bullet (so a `ProbeMode::Fast` Jacobian never mixes fast and Bullet probe residuals).
    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_probe_from_0<F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        let need_ball = need_ball || ball_out.is_some();
        let steps = tape.len();
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        match self.roll_fast_paths_guarded::<true, _>(
            snap, tape, need_ball, need_pads, can_boost, can_jump, car_out, ball_out, None,
            l0_stop, check_l0,
        ) {
            FastPathResult::Completed { .. } => PrefixRoll::Completed,
            FastPathResult::AbortedAtGuard(_) => PrefixRoll::AbortedAtGuard,
            FastPathResult::Fallback => PrefixRoll::Fallback,
        }
    }

    /// Rolls directly on the cached Bullet `Arena` (skipping doomed fast-stepper attempts once
    /// `ProbeMode::Bullet` was established for the current iteration).
    #[allow(clippy::too_many_arguments)]
    fn roll_bullet_only_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (BallState, bool)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        let need_ball = need_ball || ball_out.is_some();
        let steps = tape.len();
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        let park_ball = compute_park_ball(snap, steps, need_ball, need_pads, can_boost, can_jump);
        self.bullet_cache.last_roll_used_bullet = true;
        self.roll_bullet_from_zero::<PROBE, _>(
            snap,
            tape,
            need_pads,
            park_ball,
            car_out,
            ball_out,
            l0_stop,
            check_l0,
            [0, 0],
        )
    }

    /// Lazily records per-tick Bullet `ArenaSnapshot`s for ticks `1..=prefix_steps` tagged with
    /// `PROBE` so probe and exact Stage 1 prefixes are strictly isolated.
    fn ensure_bullet_prefix<const PROBE: bool>(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        prefix_steps: usize,
        need_ball: bool,
    ) {
        let steps = tape.len();
        let count = prefix_steps.min(steps);
        if count == 0 {
            return;
        }
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        let park_ball = compute_park_ball(snap, steps, need_ball, need_pads, can_boost, can_jump);
        if self.bullet_cache.prefix_len >= count
            && self.bullet_cache.prefix_need_pads == need_pads
            && self.bullet_cache.prefix_park_ball == park_ball
            && self.bullet_cache.prefix_is_probe == PROBE
        {
            return;
        }
        if need_pads && self.arena.is_none() {
            let _ = self.ensure_pads_arena();
        }
        let armed = self.bullet_cache.armed;
        let (arena, tick_slot, ball_parked) = if need_pads {
            (
                self.arena.as_mut().expect("ensured"),
                &mut self.tick,
                &mut self.pads_ball_parked,
            )
        } else {
            (
                &mut self.arena_nopads,
                &mut self.tick_nopads,
                &mut self.nopads_ball_parked,
            )
        };
        {
            let (base_snaps, base_valid) = if need_pads {
                (
                    &mut self.bullet_cache.pads_base,
                    &mut self.bullet_cache.pads_valid,
                )
            } else {
                (
                    &mut self.bullet_cache.nopads_base,
                    &mut self.bullet_cache.nopads_valid,
                )
            };
            prepare_bullet_base(
                arena,
                tick_slot,
                ball_parked,
                base_snaps,
                base_valid,
                armed,
                snap,
                need_pads,
                park_ball,
            );
        }
        if self.bullet_cache.prefix.len() < count {
            self.bullet_cache
                .prefix
                .resize_with(count, ArenaSnapshot::new);
        }
        let mut cur_tick = *tick_slot;
        for (step, c) in tape.iter().take(count).enumerate() {
            arena.set_car_controls(0, restore::controls(c));
            if PROBE {
                arena.step_tick_probe();
            } else {
                arena.step_tick();
            }
            cur_tick += 1;
            arena.save_snapshot(&mut self.bullet_cache.prefix[step]);
        }
        *tick_slot = cur_tick;
        self.bullet_cache.prefix_len = count;
        self.bullet_cache.prefix_need_pads = need_pads;
        self.bullet_cache.prefix_park_ball = park_ball;
        self.bullet_cache.prefix_is_probe = PROBE;
    }

    #[allow(clippy::too_many_arguments)]
    fn try_roll_bullet_prefix_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        prefix_car: &[CarState],
        prefix_ball: Option<&[BallState]>,
        tape: &[Controls],
        from_step: usize,
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (PrefixRoll, BallState)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if from_step == 0 || from_step > self.bullet_cache.prefix_len {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let need_ball = need_ball || ball_out.is_some();
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        let park_ball =
            compute_park_ball(snap, tape.len(), need_ball, need_pads, can_boost, can_jump);
        if self.bullet_cache.prefix_need_pads != need_pads
            || self.bullet_cache.prefix_park_ball != park_ball
            || self.bullet_cache.prefix_is_probe != PROBE
            || (need_pads && self.arena.is_none())
        {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let saved = &self.bullet_cache.prefix[from_step - 1];
        let (arena, tick_slot, ball_parked) = if need_pads {
            (
                self.arena.as_mut().expect("checked"),
                &mut self.tick,
                &mut self.pads_ball_parked,
            )
        } else {
            (
                &mut self.arena_nopads,
                &mut self.tick_nopads,
                &mut self.nopads_ball_parked,
            )
        };
        resume_bullet_snapshot_guarded::<PROBE, _>(
            arena,
            tick_slot,
            ball_parked,
            saved,
            snap,
            prefix_car,
            prefix_ball,
            tape,
            from_step,
            park_ball,
            car_out,
            ball_out,
            guard_l0,
            check_l0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_roll_bullet_ckpt_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &FrameSnap,
        prefix_car: &[CarState],
        prefix_ball: Option<&[BallState]>,
        tape: &[Controls],
        from_step: usize,
        need_ball: bool,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> (PrefixRoll, BallState)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        if from_step == 0 || self.bullet_cache.ckpt_count == 0 {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let need_ball = need_ball || ball_out.is_some();
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        let park_ball =
            compute_park_ball(snap, tape.len(), need_ball, need_pads, can_boost, can_jump);
        if need_pads && self.arena.is_none() {
            return (PrefixRoll::Fallback, snap.ball);
        }
        let Some(saved) = self
            .bullet_cache
            .find_ckpt(from_step, need_pads, park_ball, PROBE)
        else {
            return (PrefixRoll::Fallback, snap.ball);
        };
        let (arena, tick_slot, ball_parked) = if need_pads {
            (
                self.arena.as_mut().expect("checked"),
                &mut self.tick,
                &mut self.pads_ball_parked,
            )
        } else {
            (
                &mut self.arena_nopads,
                &mut self.tick_nopads,
                &mut self.nopads_ball_parked,
            )
        };
        resume_bullet_snapshot_guarded::<PROBE, _>(
            arena,
            tick_slot,
            ball_parked,
            saved,
            snap,
            prefix_car,
            prefix_ball,
            tape,
            from_step,
            park_ball,
            car_out,
            ball_out,
            guard_l0,
            check_l0,
        )
    }

    /// Prefix-skipping pure-Rust `FreeAirCar` rollout for `from_step > 0`, reusing the already-verified
    /// free-air snapshot `snaps.air[from_step - 1]` (and `snaps.pads[from_step - 1]` when Soccar
    /// `FastBoostPads` is active) plus prefix `cur_rolled[..from_step]`, with an optional interval-0
    /// guard `check_l0` evaluated right after tick `l0` (`step + 1 == l0 < steps`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn try_roll_free_air_from_guarded<F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        self.try_roll_free_air_from_guarded_impl::<false, _>(
            snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, check_l0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_roll_free_air_from_guarded_impl<const PROBE: bool, F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        mut check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        let steps = tape.len();
        if from_step == 0
            || from_step > steps
            || from_step > cur_rolled.len()
            || from_step > snaps.air.len()
            || steps > cur_rolled.len()
        {
            return PrefixRoll::Fallback;
        }
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        if PROBE && need_pads {
            return PrefixRoll::Fallback;
        }
        let Some(mut pad_mode) = (if PROBE {
            Some(PadMode::None)
        } else {
            self.init_prefix_pads(snap, cur_rolled, snaps, from_step, need_pads)
        }) else {
            return PrefixRoll::Fallback;
        };
        if ball_wants_deactivation(&snap.ball) {
            return PrefixRoll::Fallback;
        }
        let mut fast = snaps.air[from_step - 1];
        let ball_clr =
            ball_clearance_for_car(&snap.car, &snap.ball, steps, can_boost, can_jump, need_pads);
        let exact_ball = self.cached_ball_slice(&snap.ball, steps);
        if exact_ball.is_some_and(|bs| ball_slice_wants_deactivation(bs, steps)) {
            return PrefixRoll::Fallback;
        }
        if snaps.ball_clear_exact
            && !matches!(ball_clr, BallClearance::Clear)
            && exact_ball.is_none()
        {
            return PrefixRoll::Fallback;
        }
        let is_ball_clear = |pos: Vec3A, step: usize| {
            ball_clr.is_clear_at(pos, step)
                || exact_ball.is_some_and(|bs| {
                    !ball_wants_deactivation(&bs[step])
                        && (pos - bs[step].phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
                })
        };
        if !is_ball_clear(fast.state.phys.pos, from_step) {
            return PrefixRoll::Fallback;
        }
        car_out.clear();
        car_out.reserve(steps);
        car_out.extend_from_slice(&cur_rolled[..from_step]);
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        if let Some(l0) = l0_stop
            && l0 <= from_step
            && !check_l0(&car_out[..l0])
        {
            return PrefixRoll::AbortedAtGuard;
        }
        for (off, c) in tape[from_step..].iter().enumerate() {
            let tick_start_pos_uu = fast.state.phys.pos;
            if PROBE {
                fast.step_tick_probe(restore::controls(c));
            } else {
                let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                fast.step_tick_with_snap(restore::controls(c), snap_pos);
            }
            let pad_hit = if PROBE {
                false
            } else {
                let mut ba = fast.boost_amount();
                let (picked_up, hit) = pad_mode.after_step(
                    &mut fast.state,
                    &mut ba,
                    self.hitbox_config,
                    tick_start_pos_uu,
                    self.pad_specs,
                    snap.check_pad_mask,
                );
                if picked_up {
                    let boost_after = fast.state.boost;
                    fast.set_boost_amount(ba);
                    fast.state.boost = boost_after;
                }
                hit
            };
            let p = fast.state.phys.pos;
            if !in_free_air_oriented(p, fast.state.phys.rot_mat, &self.hitbox_config)
                || pad_hit
                || !is_ball_clear(p, from_step + off + 1)
            {
                return PrefixRoll::Fallback;
            }
            car_out.push(fast.state);
            if l0_stop == Some(from_step + off + 1) && !check_l0(car_out) {
                return PrefixRoll::AbortedAtGuard;
            }
        }
        PrefixRoll::Completed
    }

    /// Prefix-skipping pure-Rust `FreeAirCar` rollout helper (un-guarded wrapper used by unit tests).
    #[cfg(test)]
    fn try_roll_free_air_from(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
    ) -> bool {
        self.try_roll_free_air_from_guarded(
            snap,
            cur_rolled,
            snaps,
            tape,
            from_step,
            car_out,
            None,
            |_| true,
        ) == PrefixRoll::Completed
    }

    /// Prefix-skipping pure-Rust `FastPlaneCar` rollout for `from_step > 0`, reusing the already-verified
    /// flat-plane snapshot `snaps.plane[from_step - 1]` (and `snaps.pads[from_step - 1]` when Soccar
    /// `FastBoostPads` is active) plus prefix `cur_rolled[..from_step]`, seamlessly promoting to
    /// `FastMeshCar` mid-suffix if the perturbed trajectory exits the flat plane on a Soccar arena.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_plane_from_guarded<F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        self.try_roll_fast_plane_from_guarded_impl::<false, _>(
            snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, check_l0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_plane_from_guarded_impl<const PROBE: bool, F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        mut check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        let steps = tape.len();
        if from_step == 0
            || from_step > steps
            || from_step > cur_rolled.len()
            || from_step > snaps.plane.len()
            || steps > cur_rolled.len()
        {
            return PrefixRoll::Fallback;
        }
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        if PROBE && need_pads {
            return PrefixRoll::Fallback;
        }
        let Some(mut pad_mode) = (if PROBE {
            Some(PadMode::None)
        } else {
            self.init_prefix_pads(snap, cur_rolled, snaps, from_step, need_pads)
        }) else {
            return PrefixRoll::Fallback;
        };
        if ball_wants_deactivation(&snap.ball) {
            return PrefixRoll::Fallback;
        }
        let mut fast = snaps.plane[from_step - 1];
        let ball_clr =
            ball_clearance_for_car(&snap.car, &snap.ball, steps, can_boost, can_jump, need_pads);
        let exact_ball = self.cached_ball_slice(&snap.ball, steps);
        if exact_ball.is_some_and(|bs| ball_slice_wants_deactivation(bs, steps)) {
            return PrefixRoll::Fallback;
        }
        if snaps.ball_clear_exact
            && !matches!(ball_clr, BallClearance::Clear)
            && exact_ball.is_none()
        {
            return PrefixRoll::Fallback;
        }
        let is_ball_clear = |pos: Vec3A, step: usize| {
            ball_clr.is_clear_at(pos, step)
                || exact_ball.is_some_and(|bs| {
                    !ball_wants_deactivation(&bs[step])
                        && (pos - bs[step].phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
                })
        };
        if !is_ball_clear(fast.state.phys.pos, from_step) {
            return PrefixRoll::Fallback;
        }
        car_out.clear();
        car_out.reserve(steps);
        car_out.extend_from_slice(&cur_rolled[..from_step]);
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        if let Some(l0) = l0_stop
            && l0 <= from_step
            && !check_l0(&car_out[..l0])
        {
            return PrefixRoll::AbortedAtGuard;
        }
        for (off, c) in tape[from_step..].iter().enumerate() {
            let cur_step = from_step + off;
            let tick_start_pos_uu = fast.state.phys.pos;
            let prev_fast = fast;
            let stepped = if PROBE {
                fast.step_tick_probe(&self.fast_plane_cfg, restore::controls(c))
            } else {
                let snap_pos = pad_mode.snapped_end_position(fast.world_pos_bt());
                fast.step_tick_with_snap(&self.fast_plane_cfg, restore::controls(c), snap_pos)
            };
            if !stepped {
                if let Some(world) = self.mesh_world
                    && self.fast_plane_cfg.within_plane_margin()
                    && !fast.plane().contains_pos(fast.world_pos_bt() * BT_TO_UU)
                    && FastMeshCar::can_start(&prev_fast.state)
                {
                    let mesh_ball_clr = ball_clearance_for_mesh(
                        &snap.car, &snap.ball, steps, can_boost, can_jump, need_pads,
                    );
                    let mut mesh_fast = FastMeshCar::new_from_plane(prev_fast);
                    return self.finish_mesh_prefix_guarded::<PROBE, _>(
                        snap,
                        world,
                        &mut mesh_fast,
                        &mut pad_mode,
                        &mesh_ball_clr,
                        exact_ball,
                        &tape[cur_step..],
                        cur_step,
                        car_out,
                        l0_stop,
                        check_l0,
                    );
                }
                return PrefixRoll::Fallback;
            }
            let pad_hit = if PROBE {
                false
            } else {
                let mut ba = fast.boost_amount();
                let (picked_up, hit) = pad_mode.after_step(
                    &mut fast.state,
                    &mut ba,
                    self.hitbox_config,
                    tick_start_pos_uu,
                    self.pad_specs,
                    snap.check_pad_mask,
                );
                if picked_up {
                    let boost_after = fast.state.boost;
                    fast.set_boost_amount(ba);
                    fast.state.boost = boost_after;
                }
                hit
            };
            if pad_hit || !is_ball_clear(fast.state.phys.pos, cur_step + 1) {
                return PrefixRoll::Fallback;
            }
            car_out.push(fast.state);
            if l0_stop == Some(cur_step + 1) && !check_l0(car_out) {
                return PrefixRoll::AbortedAtGuard;
            }
        }
        PrefixRoll::Completed
    }

    /// Prefix-skipping pure-Rust `FastPlaneCar` rollout helper (un-guarded wrapper used by unit tests).
    #[cfg(test)]
    fn try_roll_fast_plane_from(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
    ) -> bool {
        self.try_roll_fast_plane_from_guarded(
            snap,
            cur_rolled,
            snaps,
            tape,
            from_step,
            car_out,
            None,
            |_| true,
        ) == PrefixRoll::Completed
    }

    /// Prefix-skipping pure-Rust `FastMeshCar` rollout for `from_step > 0`, reusing the already-verified
    /// full-arena mesh snapshot `snaps.mesh[from_step - 1]` (and `snaps.pads[from_step - 1]` when Soccar
    /// `FastBoostPads` is active) plus prefix `cur_rolled[..from_step]`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_mesh_from_guarded<F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        self.try_roll_fast_mesh_from_guarded_impl::<false, _>(
            snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, check_l0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_roll_fast_mesh_from_guarded_impl<const PROBE: bool, F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        guard_l0: Option<usize>,
        mut check_l0: F,
    ) -> PrefixRoll
    where
        F: FnMut(&[CarState]) -> bool,
    {
        let Some(world) = self.mesh_world else {
            return PrefixRoll::Fallback;
        };
        let steps = tape.len();
        if from_step == 0
            || from_step > steps
            || from_step > cur_rolled.len()
            || from_step > snaps.mesh.len()
            || steps > cur_rolled.len()
        {
            return PrefixRoll::Fallback;
        }
        let (can_boost, can_jump) = tape_action_flags(tape);
        let need_pads =
            snap.use_pads && (can_boost || snap.car.is_boosting || snap.car.boost < 100.0);
        if PROBE && need_pads {
            return PrefixRoll::Fallback;
        }
        let Some(mut pad_mode) = (if PROBE {
            Some(PadMode::None)
        } else {
            self.init_prefix_pads(snap, cur_rolled, snaps, from_step, need_pads)
        }) else {
            return PrefixRoll::Fallback;
        };
        if ball_wants_deactivation(&snap.ball) {
            return PrefixRoll::Fallback;
        }
        let mut fast = snaps.mesh[from_step - 1];
        let ball_clr =
            ball_clearance_for_mesh(&snap.car, &snap.ball, steps, can_boost, can_jump, need_pads);
        let exact_ball = self.cached_ball_slice(&snap.ball, steps);
        if exact_ball.is_some_and(|bs| ball_slice_wants_deactivation(bs, steps)) {
            return PrefixRoll::Fallback;
        }
        if snaps.ball_clear_exact
            && !matches!(ball_clr, BallClearance::Clear)
            && exact_ball.is_none()
        {
            return PrefixRoll::Fallback;
        }
        let start_clear = ball_clr.is_clear_at(fast.state.phys.pos, from_step)
            || exact_ball.is_some_and(|bs| {
                !ball_wants_deactivation(&bs[from_step])
                    && (fast.state.phys.pos - bs[from_step].phys.pos).length_squared()
                        > EXACT_BALL_CLEAR_R_SQ
            });
        if !start_clear {
            return PrefixRoll::Fallback;
        }
        car_out.clear();
        car_out.reserve(steps);
        car_out.extend_from_slice(&cur_rolled[..from_step]);
        let l0_stop = guard_l0.filter(|&l0| l0 > 0 && l0 < steps);
        if let Some(l0) = l0_stop
            && l0 <= from_step
            && !check_l0(&car_out[..l0])
        {
            return PrefixRoll::AbortedAtGuard;
        }
        self.finish_mesh_prefix_guarded::<PROBE, _>(
            snap,
            world,
            &mut fast,
            &mut pad_mode,
            &ball_clr,
            exact_ball,
            &tape[from_step..],
            from_step,
            car_out,
            l0_stop,
            check_l0,
        )
    }

    /// Dispatches prefix-skipping `FreeAirCar` / `FastPlaneCar` / `FastMeshCar` resumption, also
    /// supporting `ball_out.is_some()` (`check_ball == true`) whenever `cached_ball_states` covers
    /// `0..=tape.len()` with no `WantsDeactivation`.
    #[allow(clippy::too_many_arguments)]
    fn try_roll_prefix_guarded<const PROBE: bool, F>(
        &self,
        snap: &FrameSnap,
        cur_rolled: &[CarState],
        snaps: &FastRollSnaps,
        tape: &[Controls],
        from_step: usize,
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
        guard_l0: Option<usize>,
        mut check_l0: F,
    ) -> (PrefixRoll, BallState)
    where
        F: FnMut(&[CarState], Option<&BallState>) -> bool,
    {
        let steps = tape.len();
        let exact_ball = if ball_out.is_some() {
            if !ball_phys_finite(&snap.ball) {
                return (PrefixRoll::Fallback, snap.ball);
            }
            let Some(bs) = self.cached_ball_slice(&snap.ball, steps) else {
                return (PrefixRoll::Fallback, snap.ball);
            };
            if ball_slice_wants_deactivation(bs, steps) {
                return (PrefixRoll::Fallback, snap.ball);
            }
            Some(bs)
        } else {
            None
        };
        let l0_ball = guard_l0
            .filter(|&l0| l0 > 0 && l0 < steps)
            .and_then(|l0| exact_ball.map(|bs| &bs[l0]));
        let car_guard = |car0: &[CarState]| check_l0(car0, l0_ball);
        let res = if snaps.air.len() >= steps {
            self.try_roll_free_air_from_guarded_impl::<PROBE, _>(
                snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, car_guard,
            )
        } else if snaps.plane.len() >= steps {
            self.try_roll_fast_plane_from_guarded_impl::<PROBE, _>(
                snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, car_guard,
            )
        } else if snaps.mesh.len() >= steps {
            self.try_roll_fast_mesh_from_guarded_impl::<PROBE, _>(
                snap, cur_rolled, snaps, tape, from_step, car_out, guard_l0, car_guard,
            )
        } else {
            PrefixRoll::Fallback
        };
        if res == PrefixRoll::Completed
            && let Some(bs) = exact_ball
        {
            if let Some(bo) = ball_out {
                bo.clear();
                bo.extend_from_slice(&bs[1..1 + steps]);
            }
            return (PrefixRoll::Completed, bs[steps]);
        }
        (res, snap.ball)
    }

    /// Rolls `tape` from `snap` into reusable `car_out` and optional `ball_out` buffers (recording `ball` at
    /// every tick only when `ball_out` is `Some`).
    fn roll_into(
        &mut self,
        snap: &FrameSnap,
        tape: &[Controls],
        car_out: &mut Vec<CarState>,
        ball_out: Option<&mut Vec<BallState>>,
    ) -> BallState {
        let need_ball = ball_out.is_some();
        self.roll_into_opt(snap, tape, need_ball, car_out, ball_out)
            .0
    }

    /// Bit-exact 1-tick fast-stepper helper (no pads) for `post_boundary_internals_ok` when clear of the ball.
    fn step_one_tick_fast(
        &self,
        state: CarState,
        ball: &BallState,
        ctrl: CarControls,
    ) -> Option<CarState> {
        if ball_wants_deactivation(ball) {
            return None;
        }
        if FreeAirCar::can_start(&state)
            && in_free_air_oriented(state.phys.pos, state.phys.rot_mat, &self.hitbox_config)
        {
            let clr = BallClearance::new(&state, ball, 1, ctrl.boost, ctrl.jump);
            if clr.is_clear_at(state.phys.pos, 0) {
                let mut fast = FreeAirCar::new(state, self.hitbox_config);
                fast.step_tick_with_snap(ctrl, None);
                if in_free_air_oriented(
                    fast.state.phys.pos,
                    fast.state.phys.rot_mat,
                    &self.hitbox_config,
                ) && clr.is_clear_at(fast.state.phys.pos, 1)
                {
                    return Some(fast.state);
                }
            }
        }
        if self.fast_plane_cfg.within_plane_margin()
            && FastPlaneCar::can_start(&state)
            && let Some(plane) = select_plane_for_pos(state.phys.pos)
        {
            let clr = BallClearance::new(&state, ball, 1, ctrl.boost, ctrl.jump);
            if clr.is_clear_at(state.phys.pos, 0) {
                let mut fast = FastPlaneCar::new(state, &self.fast_plane_cfg, plane);
                if fast.step_tick_with_snap(&self.fast_plane_cfg, ctrl, None)
                    && clr.is_clear_at(fast.state.phys.pos, 1)
                {
                    return Some(fast.state);
                }
            }
        } else if let Some(world) = self.mesh_world
            && let Some(mut fast) = FastMeshCar::new_refreshed(state, &self.fast_plane_cfg, world)
        {
            let clr = ball_clearance_for_mesh(&state, ball, 1, ctrl.boost, ctrl.jump, false);
            if clr.is_clear_at(state.phys.pos, 0)
                && fast.step_tick_with_snap(&self.fast_plane_cfg, world, ctrl, None)
                && clr.is_clear_at(fast.state.phys.pos, 1)
            {
                return Some(fast.state);
            }
        }
        None
    }

    /// Verifies that writing `new_b_state`'s internals onto `frames[b]` preserves exact 1-step flags,
    /// pose, velocity, and ball trajectory at `b -> b+1` (used when `[b, c]` is not propagated).
    fn post_boundary_internals_ok(
        &mut self,
        frames: &[Frame],
        b: usize,
        p: usize,
        new_b_state: &CarState,
    ) -> bool {
        let (Some(fr_b), Some(next_fr)) = (frames.get(b), frames.get(b + 1)) else {
            return true;
        };
        if next_fr.segment != fr_b.segment
            || next_fr.sim_tick != fr_b.sim_tick + 1
            || fr_b.state.car_status.get(p) != Some(&CarStatus::Active)
            || next_fr.state.car_status.get(p) != Some(&CarStatus::Active)
        {
            return true;
        }
        let (Some(car_b), Some(car_next)) = (car_at(frames, b, p), car_at(frames, b + 1, p)) else {
            return true;
        };
        let ball = BallState {
            phys: restore::phys(&fr_b.state.ball.body),
            tick_count_since_kickoff: fr_b.state.ball.ticks_since_kickoff,
            ..BallState::default()
        };
        let ctrl = restore::controls(&car_b.controls);
        let Ok(orig_state) = restore::car_state(car_b) else {
            return false;
        };
        let mut mod_b = *car_b;
        mod_b.internals = crate::convert::car(new_b_state).internals;
        let Ok(sim_state) = restore::car_state(&mod_b) else {
            return false;
        };
        if let (Some(orig_p), Some(sim_p)) = (
            self.step_one_tick_fast(orig_state, &ball, ctrl),
            self.step_one_tick_fast(sim_state, &ball, ctrl),
        ) {
            let dp = (sim_p.phys.pos - orig_p.phys.pos).length();
            let dv = (sim_p.phys.vel - orig_p.phys.vel).length();
            let dr = rot_error_rad(sim_p.phys.rot_mat, orig_p.phys.rot_mat);
            return flags(&sim_p) == car_flags(car_next)
                && dp.is_finite()
                && dv.is_finite()
                && dr.is_finite()
                && dp <= 1e-4
                && dv <= 1e-3
                && dr <= 1e-4;
        }
        let mut step_once = |mut state: CarState| -> (CarState, BallState) {
            let cur_tick = self.arena_nopads.tick_count();
            self.tick_nopads = cur_tick;
            state.last_extra_hit_tick = state
                .last_extra_hit_tick
                .and_then(|t| cur_tick.checked_sub(fr_b.sim_tick.checked_sub(t)?));
            self.arena_nopads.clear_persistent_manifolds();
            self.arena_nopads.reset_car_transient_contacts(0);
            self.arena_nopads.set_ball_state(ball);
            if self.nopads_ball_parked {
                self.nopads_ball_parked = false;
                self.arena_nopads.refresh_car_contact_state(0);
            }
            self.arena_nopads.seed_car_state(0, state);
            self.arena_nopads.refresh_car_sticky_gate(0);
            self.arena_nopads.set_car_controls(0, ctrl);
            self.arena_nopads.step_tick();
            self.tick_nopads += 1;
            (
                *self.arena_nopads.get_car_state(0),
                *self.arena_nopads.get_ball_state(),
            )
        };
        let (orig_p, orig_ball) = step_once(orig_state);
        let (sim_p, sim_ball) = step_once(sim_state);
        let dp = (sim_p.phys.pos - orig_p.phys.pos).length();
        let dv = (sim_p.phys.vel - orig_p.phys.vel).length();
        let dr = rot_error_rad(sim_p.phys.rot_mat, orig_p.phys.rot_mat);
        flags(&sim_p) == car_flags(car_next)
            && dp.is_finite()
            && dv.is_finite()
            && dr.is_finite()
            && dp <= 1e-4
            && dv <= 1e-3
            && dr <= 1e-4
            && ball_untouched_ok(&sim_ball, &orig_ball)
    }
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
    /// Caps `|roll|` below the `0.30` `air_roll` tag threshold when the original span had zero roll.
    pub(crate) cap_roll_no_tag: bool,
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
        let val = u[j];
        if val == 0.0 {
            continue;
        }
        let span = param.hi.saturating_sub(param.lo);
        if span == 0 {
            continue;
        }
        let inv_span = 1.0 / span as f32;
        for k in param.lo..param.hi {
            match param.kind {
                ParamKind::Steer => {
                    if gnd_mask[k] {
                        out[k].steer = (out[k].steer + val).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::SteerRamp => {
                    if gnd_mask[k] {
                        let t = 2.0 * ((k - param.lo) as f32 + 0.5) * inv_span - 1.0;
                        out[k].steer = (out[k].steer + val * t).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::Throttle => {
                    if gnd_mask[k] {
                        out[k].throttle = (out[k].throttle + val).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::ThrottleRamp => {
                    if gnd_mask[k] {
                        let t = 2.0 * ((k - param.lo) as f32 + 0.5) * inv_span - 1.0;
                        out[k].throttle = (out[k].throttle + val * t).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::AirThrottle => {
                    if !gnd_mask[k] && !out[k].boost {
                        out[k].throttle = (out[k].throttle + val).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::Pitch => {
                    if !gnd_mask[k] && !jump_edge_mask[k] {
                        out[k].pitch = (out[k].pitch + val).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::Yaw => {
                    if !gnd_mask[k] && !jump_edge_mask[k] {
                        out[k].yaw = (out[k].yaw + val).clamp(-1.0, 1.0);
                    }
                }
                ParamKind::Roll => {
                    if !gnd_mask[k] && !jump_edge_mask[k] {
                        let lim = if param.cap_roll_no_tag { 0.28 } else { 1.0 };
                        out[k].roll = (out[k].roll + val).clamp(-lim, lim);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn apply_params(
    base_tape: &[Controls],
    params: &[Param],
    u: &[f32; MAX_DIM],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
) -> Vec<Controls> {
    let mut out = Vec::with_capacity(base_tape.len());
    apply_params_into(base_tape, params, u, gnd_mask, jump_edge_mask, &mut out);
    out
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

    let gnd_0 = count_gnd(0, l0);
    let air_0 = count_air(0, l0);
    let pitch_sign = if cancel_sign != 0.0 { cancel_sign } else { 1.0 };
    let zero_roll_0 = base_tape[..l0].iter().all(|c| c.roll.abs() < 0.05);

    if gnd_0 >= 2 {
        params.push(Param {
            kind: ParamKind::Steer,
            lo: 0,
            hi: l0,
            prior_w: 0.25,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
        params.push(Param {
            kind: ParamKind::Throttle,
            lo: 0,
            hi: l0,
            prior_w: 0.25,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
        if want_ramps && gnd_0 >= 6 && air_0 == 0 {
            params.push(Param {
                kind: ParamKind::SteerRamp,
                lo: 0,
                hi: l0,
                prior_w: 0.35,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::ThrottleRamp,
                lo: 0,
                hi: l0,
                prior_w: 0.35,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
        }
    }
    if air_0 >= 2 && want_air_rot && params.len() + 3 <= MAX_DIM {
        params.push(Param {
            kind: ParamKind::Pitch,
            lo: 0,
            hi: l0,
            prior_w: 0.30,
            first_fd_sign: pitch_sign,
            cap_roll_no_tag: false,
        });
        params.push(Param {
            kind: ParamKind::Yaw,
            lo: 0,
            hi: l0,
            prior_w: 0.30,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
        params.push(Param {
            kind: ParamKind::Roll,
            lo: 0,
            hi: l0,
            prior_w: if zero_roll_0 { 0.50 } else { 0.30 },
            first_fd_sign: 1.0,
            cap_roll_no_tag: zero_roll_0,
        });
    }
    if want_air_throttle && gnd_0 == 0 && count_air_nob(0, l0) >= 2 && params.len() < MAX_DIM {
        params.push(Param {
            kind: ParamKind::AirThrottle,
            lo: 0,
            hi: l0,
            prior_w: 0.35,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
    }
    let interval0_params = params.len();
    if interval0_params == 0 {
        return 0;
    }

    // Preview blocks on `[l0, total)`: compact (1 tail block) for low-error polish, 2 blocks on high-error windows.
    if air_0 == 0 {
        if high_err {
            if count_gnd(l0, l1) >= 2 && params.len() + 2 <= MAX_DIM {
                params.push(Param {
                    kind: ParamKind::Steer,
                    lo: l0,
                    hi: l1,
                    prior_w: 0.30,
                    first_fd_sign: 1.0,
                    cap_roll_no_tag: false,
                });
                params.push(Param {
                    kind: ParamKind::Throttle,
                    lo: l0,
                    hi: l1,
                    prior_w: 0.30,
                    first_fd_sign: 1.0,
                    cap_roll_no_tag: false,
                });
            }
            if total > l1 && count_gnd(l1, total) >= 2 && params.len() + 2 <= MAX_DIM {
                params.push(Param {
                    kind: ParamKind::Steer,
                    lo: l1,
                    hi: total,
                    prior_w: 0.32,
                    first_fd_sign: 1.0,
                    cap_roll_no_tag: false,
                });
                params.push(Param {
                    kind: ParamKind::Throttle,
                    lo: l1,
                    hi: total,
                    prior_w: 0.32,
                    first_fd_sign: 1.0,
                    cap_roll_no_tag: false,
                });
            }
        } else if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            params.push(Param {
                kind: ParamKind::Steer,
                lo: l0,
                hi: total,
                prior_w: 0.30,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::Throttle,
                lo: l0,
                hi: total,
                prior_w: 0.30,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
        }
    } else if gnd_0 == 0 {
        if want_air_rot && count_air(l0, total) >= 2 && params.len() + 3 <= MAX_DIM {
            let zero_roll_tail = base_tape[l0..total].iter().all(|c| c.roll.abs() < 0.05);
            params.push(Param {
                kind: ParamKind::Pitch,
                lo: l0,
                hi: total,
                prior_w: 0.34,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::Yaw,
                lo: l0,
                hi: total,
                prior_w: 0.34,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::Roll,
                lo: l0,
                hi: total,
                prior_w: if zero_roll_tail { 0.50 } else { 0.34 },
                first_fd_sign: 1.0,
                cap_roll_no_tag: zero_roll_tail,
            });
        }
        if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            params.push(Param {
                kind: ParamKind::Steer,
                lo: l0,
                hi: total,
                prior_w: 0.32,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::Throttle,
                lo: l0,
                hi: total,
                prior_w: 0.32,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
        }
        if want_air_throttle && count_air_nob(l0, total) >= 2 && params.len() < MAX_DIM {
            params.push(Param {
                kind: ParamKind::AirThrottle,
                lo: l0,
                hi: total,
                prior_w: 0.38,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
        }
    } else if end0_gnd {
        if count_gnd(l0, total) >= 2 && params.len() + 2 <= MAX_DIM {
            params.push(Param {
                kind: ParamKind::Steer,
                lo: l0,
                hi: total,
                prior_w: 0.32,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
            params.push(Param {
                kind: ParamKind::Throttle,
                lo: l0,
                hi: total,
                prior_w: 0.32,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            });
        }
    } else if want_air_rot && count_air(l0, total) >= 2 && params.len() + 3 <= MAX_DIM {
        let zero_roll_tail = base_tape[l0..total].iter().all(|c| c.roll.abs() < 0.05);
        params.push(Param {
            kind: ParamKind::Pitch,
            lo: l0,
            hi: total,
            prior_w: 0.34,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
        params.push(Param {
            kind: ParamKind::Yaw,
            lo: l0,
            hi: total,
            prior_w: 0.34,
            first_fd_sign: 1.0,
            cap_roll_no_tag: false,
        });
        params.push(Param {
            kind: ParamKind::Roll,
            lo: l0,
            hi: total,
            prior_w: if zero_roll_tail { 0.50 } else { 0.34 },
            first_fd_sign: 1.0,
            cap_roll_no_tag: zero_roll_tail,
        });
    }

    interval0_params
}

pub(crate) fn solve_small<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
    dim: usize,
) -> Option<[f64; N]> {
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
        if !max_val.is_finite() || max_val < 1e-12 {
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
    let mut x = [0.0f64; N];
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

/// Linear-model predicted reduction of `||r||^2 + sum_j (prior_w[j] * u[j])^2` for step
/// `s = u_new - u_old` using the un-updated column-major physics Jacobian `jac` (`dim * res_dim`).
fn lm_predicted_reduction(
    jac: &[f32],
    dim: usize,
    res_dim: usize,
    params: &[Param],
    u_old: &[f32; MAX_DIM],
    s: &[f32; MAX_DIM],
    r_old: &[f32],
) -> f64 {
    let mut delta_res = 0.0f64;
    for k in 0..res_dim {
        let mut js_k = 0.0f64;
        for j in 0..dim {
            let sj = s[j];
            if sj != 0.0 {
                js_k += f64::from(jac[j * res_dim + k]) * f64::from(sj);
            }
        }
        delta_res += js_k * (2.0 * f64::from(r_old[k]) + js_k);
    }
    let mut delta_pri = 0.0f64;
    for j in 0..dim {
        let sj = f64::from(s[j]);
        if sj != 0.0 {
            let pw = f64::from(params[j].prior_w);
            delta_pri += pw * pw * sj * (2.0 * f64::from(u_old[j]) + sj);
        }
    }
    let pred = -(delta_res + delta_pri);
    if pred.is_finite() { pred } else { 0.0 }
}

#[inline]
fn clamp_side(raw: f32, lim: f32) -> i8 {
    if raw <= -lim {
        -1
    } else if raw >= lim {
        1
    } else {
        0
    }
}

/// Classifies parameter columns across an accepted LM step `u_old -> u_new` for Good Broyden.
///
/// Returns `None` (caller should invalidate `jac`) if:
/// - Any unmasked column encounters a non-finite control or changes its active clamped set against
///   `[-lim, lim]` (e.g. clips mid-step or leaves a bound).
/// - Any masked column (from `zero_phys_mask`, pinned at a clamp, or sub-LSB quantized step),
///   alone or combined with a shared-axis ramp parameter, cannot be proved to have zero physics
///   effect across `u_old -> u_new` on `trial_rolled`.
///
/// Otherwise returns `Some(mask)` with bit `j` set for every column whose `s[j]` must be zeroed
/// inside [`broyden_rank1_update`].
#[allow(clippy::too_many_arguments)]
fn broyden_step_zero_mask(
    seed_tape: &[Controls],
    cur_tape: &[Controls],
    probe_tape: &[Controls],
    params: &[Param],
    u_old: &[f32; MAX_DIM],
    u_new: &[f32; MAX_DIM],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
    start_car: &CarState,
    trial_rolled: &[CarState],
    zero_phys_mask: u8,
    scratch: &mut Vec<Controls>,
) -> Option<u8> {
    let dim = params.len();
    if dim > MAX_DIM {
        return None;
    }
    let mut mask = zero_phys_mask;
    let mut active_ticks = [0usize; MAX_DIM];
    let mut pinned_ticks = [0usize; MAX_DIM];

    for k in 0..seed_tape.len() {
        let mut c_old = seed_tape[k];
        let mut c_new = seed_tape[k];
        for (j, param) in params.iter().enumerate() {
            if k < param.lo || k >= param.hi {
                continue;
            }
            let scale = match param.kind {
                ParamKind::SteerRamp | ParamKind::ThrottleRamp => {
                    let inv_span = 1.0 / (param.hi - param.lo) as f32;
                    2.0 * ((k - param.lo) as f32 + 0.5) * inv_span - 1.0
                }
                _ => 1.0,
            };
            let uo = u_old[j];
            let un = u_new[j];
            let col_masked = (mask & (1u8 << j)) != 0;
            let mut check_slot = |slot_old: &mut f32, slot_new: &mut f32, lim: f32| -> bool {
                let raw_old = *slot_old + uo * scale;
                let raw_new = *slot_new + un * scale;
                if !raw_old.is_finite() || !raw_new.is_finite() {
                    return false;
                }
                let side_old = clamp_side(raw_old, lim);
                let side_new = clamp_side(raw_new, lim);
                if uo != 0.0 {
                    *slot_old = raw_old.clamp(-lim, lim);
                }
                if un != 0.0 {
                    *slot_new = raw_new.clamp(-lim, lim);
                }
                if !col_masked && side_old != side_new {
                    return false;
                }
                if un != uo && scale != 0.0 {
                    active_ticks[j] += 1;
                    if side_old != 0 && side_old == side_new {
                        pinned_ticks[j] += 1;
                    }
                }
                true
            };
            let ok = match param.kind {
                ParamKind::Steer | ParamKind::SteerRamp if gnd_mask[k] => {
                    check_slot(&mut c_old.steer, &mut c_new.steer, 1.0)
                }
                ParamKind::Throttle | ParamKind::ThrottleRamp if gnd_mask[k] => {
                    check_slot(&mut c_old.throttle, &mut c_new.throttle, 1.0)
                }
                ParamKind::AirThrottle if !gnd_mask[k] && !seed_tape[k].boost => {
                    check_slot(&mut c_old.throttle, &mut c_new.throttle, 1.0)
                }
                ParamKind::Pitch if !gnd_mask[k] && !jump_edge_mask[k] => {
                    check_slot(&mut c_old.pitch, &mut c_new.pitch, 1.0)
                }
                ParamKind::Yaw if !gnd_mask[k] && !jump_edge_mask[k] => {
                    check_slot(&mut c_old.yaw, &mut c_new.yaw, 1.0)
                }
                ParamKind::Roll if !gnd_mask[k] && !jump_edge_mask[k] => {
                    let lim = if param.cap_roll_no_tag { 0.28 } else { 1.0 };
                    check_slot(&mut c_old.roll, &mut c_new.roll, lim)
                }
                _ => true,
            };
            if !ok {
                return None;
            }
        }
    }

    for j in 0..dim {
        if u_new[j] == u_old[j] || (mask & (1u8 << j)) != 0 {
            continue;
        }
        if active_ticks[j] == 0 || pinned_ticks[j] == active_ticks[j] {
            mask |= 1u8 << j;
            continue;
        }
        let mut u_single = *u_old;
        u_single[j] = u_new[j];
        apply_params_into(
            seed_tape,
            params,
            &u_single,
            gnd_mask,
            jump_edge_mask,
            scratch,
        );
        if tapes_equal_quantized(cur_tape, scratch) {
            mask |= 1u8 << j;
        }
    }

    let any_masked_moved = (0..dim).any(|j| (mask & (1u8 << j)) != 0 && u_new[j] != u_old[j]);
    if any_masked_moved {
        let mut u_masked = *u_new;
        for (j, (dst, &old)) in u_masked[..dim].iter_mut().zip(&u_old[..dim]).enumerate() {
            if (mask & (1u8 << j)) != 0 {
                *dst = old;
            }
        }
        apply_params_into(
            seed_tape,
            params,
            &u_masked,
            gnd_mask,
            jump_edge_mask,
            scratch,
        );
        if !probe_has_zero_physics_effect(
            start_car,
            trial_rolled,
            probe_tape,
            scratch,
            0,
            probe_tape.len(),
        ) {
            return None;
        }
    }

    Some(mask)
}

/// Applies a safeguarded Good Broyden rank-1 update to column-major physics Jacobian `jac`
/// (`dim * res_dim`): `J_new = J + ((y - J * s_eff) / ||s_eff||^2) * s_eff^T`, where
/// `y = r_new - r_old` and `s_eff[j] = 0` for any column `j` marked in `zero_phys_mask`
/// (keeping zero-effect / pinned columns untouched without stealing `s[j]^2 / ||s||^2` weight
/// from active columns).
///
/// Leaves `jac` untouched and returns `false` if `dim > MAX_DIM`, `||s_eff||^2 <= 1e-10`, or any
/// input/updated entry is non-finite.
pub(crate) fn broyden_rank1_update(
    jac: &mut [f32],
    dim: usize,
    res_dim: usize,
    s: &[f32],
    zero_phys_mask: u8,
    r_old: &[f32],
    r_new: &[f32],
) -> bool {
    if dim == 0
        || dim > MAX_DIM
        || res_dim == 0
        || s.len() < dim
        || r_old.len() < res_dim
        || r_new.len() < res_dim
        || jac.len() < dim * res_dim
    {
        return false;
    }
    let mut s_eff = [0.0f64; MAX_DIM];
    let mut s_norm2 = 0.0f64;
    for (j, (&sj_raw, slot)) in s[..dim].iter().zip(&mut s_eff[..dim]).enumerate() {
        let d = f64::from(sj_raw);
        if !d.is_finite() {
            return false;
        }
        if (zero_phys_mask & (1u8 << j)) == 0 {
            *slot = d;
            s_norm2 += d * d;
        }
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    if !inv_s_norm2.is_finite() {
        return false;
    }
    let mut scales_stack = [0.0f64; 128];
    let mut scales_heap = Vec::new();
    let scales: &mut [f64] = if res_dim <= scales_stack.len() {
        &mut scales_stack[..res_dim]
    } else {
        scales_heap.resize(res_dim, 0.0);
        &mut scales_heap
    };
    for (k, scale_slot) in scales.iter_mut().enumerate() {
        let ro = f64::from(r_old[k]);
        let rn = f64::from(r_new[k]);
        if !ro.is_finite() || !rn.is_finite() {
            return false;
        }
        let mut js_k = 0.0f64;
        for (j, &sj) in s_eff[..dim].iter().enumerate() {
            if sj != 0.0 {
                js_k += f64::from(jac[j * res_dim + k]) * sj;
            }
        }
        let scale = ((rn - ro) - js_k) * inv_s_norm2;
        if !scale.is_finite() {
            return false;
        }
        for (j, &sj) in s_eff[..dim].iter().enumerate() {
            if sj != 0.0 {
                let updated = (f64::from(jac[j * res_dim + k]) + scale * sj) as f32;
                if !updated.is_finite() {
                    return false;
                }
            }
        }
        *scale_slot = scale;
    }
    for (j, &sj) in s_eff[..dim].iter().enumerate() {
        if sj != 0.0 {
            let col = &mut jac[j * res_dim..(j + 1) * res_dim];
            for (entry, &scale) in col.iter_mut().zip(scales.iter()) {
                *entry = (f64::from(*entry) + scale * sj) as f32;
            }
        }
    }
    true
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
    /// Index into `ball_buf` (`target_row - a - 1`).
    pub(crate) idx: usize,
    pub(crate) pos: Vec3A,
    pub(crate) vel: Vec3A,
    pub(crate) body: Body,
}

pub(crate) fn eval_window_cont(
    rolled: &[CarState],
    targets: &[WindowTarget],
    ball_rolled: &[BallState],
    ball_targets: &[BallTarget],
    start_gnd: bool,
    orig_transitions: (usize, usize),
    res_out: &mut Vec<f32>,
) -> Option<f32> {
    if ground_transitions(start_gnd, rolled) != orig_transitions {
        return None;
    }
    res_out.clear();
    let mut weighted_err = 0.0f32;
    for t in targets {
        let s = rolled.get(t.idx)?;
        if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
            return None;
        }
        if (s.boost - t.base_boost).abs() > PARETO_BOOST_STRICT {
            return None;
        }
        let r12 = residual_12(s, t.pos, t.vel, t.rot, t.ang)?;
        let norm = r12.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = t.weight * huber_scale(norm, HUBER_KNEE);
        for v in r12 {
            res_out.push(v * scale);
        }
        let e = state_error(s, &t.car, 0.0);
        if !e.is_finite() {
            return None;
        }
        weighted_err += t.weight * e;
    }
    if !ball_targets.is_empty() {
        let bw = 0.70 / (ball_targets.len() as f32).sqrt();
        for bt in ball_targets {
            let bs = ball_rolled.get(bt.idx)?;
            let dp = (bs.phys.pos - bt.pos) * BALL_RES_POS;
            let dv = (bs.phys.vel - bt.vel) * BALL_RES_VEL;
            let r6 = [dp.x, dp.y, dp.z, dv.x, dv.y, dv.z];
            if !r6.iter().all(|v| v.is_finite()) {
                return None;
            }
            let norm = r6.iter().map(|x| x * x).sum::<f32>().sqrt();
            let scale = bw * huber_scale(norm, HUBER_KNEE);
            for v in r6 {
                res_out.push(v * scale);
            }
            let be = ball_body_error(bs, &bt.body);
            if !be.is_finite() {
                return None;
            }
            weighted_err += bw * be;
        }
    }
    weighted_err.is_finite().then_some(weighted_err)
}

pub(crate) fn eval_window_disc(
    rolled: &[CarState],
    targets: &[WindowTarget],
    start_gnd: bool,
    orig_transitions: (usize, usize),
) -> Option<(f32, f32)> {
    if ground_transitions(start_gnd, rolled) != orig_transitions {
        return None;
    }
    let mut weighted_err = 0.0f32;
    let mut boost_sum = 0.0f32;
    for t in targets {
        let s = rolled.get(t.idx)?;
        if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
            return None;
        }
        let bw = if t.check_boost { 2.6 } else { 0.0 };
        if t.check_boost {
            boost_sum += (s.boost - t.car.boost).abs();
        }
        let e = state_error(s, &t.car, bw);
        if !e.is_finite() {
            return None;
        }
        weighted_err += t.weight * e;
    }
    (weighted_err.is_finite() && boost_sum.is_finite()).then_some((weighted_err, boost_sum))
}

/// Piecewise proportional Pareto non-regression check at interval 0's end update `b`:
/// ultra-tight near `k=1` p50/p90 quantiles (protecting `pos_p90@1`, `angvel_p50@1`),
/// and proportional on high-error intervals so multi-interval open-loop fixes are not choked.
pub(crate) fn pareto_end0_ok(
    cand: &CarState,
    base: &CarState,
    target: &Car,
    check_boost: bool,
    relax_valley: bool,
) -> bool {
    let (cp, cv, cr, ca) = comp_errors(cand, target);
    let (bp, bv, br, ba) = comp_errors(base, target);
    let bw = if check_boost { 2.6 } else { 0.0 };
    let ce = state_error(cand, target, bw);
    let be = state_error(base, target, bw);
    let boost_ok = !check_boost
        || (cand.boost - target.boost).abs()
            <= (base.boost - target.boost).abs() + PARETO_BOOST_STRICT;
    if !relax_valley {
        let pos_ok = cp <= bp * 1.02 + 0.004;
        let vel_ok = if bv < 1.0 {
            cv <= bv + 0.08
        } else {
            cv <= bv + 0.25
        };
        let rot_ok = if br < 0.02_f32.to_radians() {
            cr <= br + 0.0005_f32.to_radians()
        } else {
            cr <= br + 0.025_f32.to_radians()
        };
        let ang_ok = if ba < 0.02 {
            ca <= ba * 1.02 + 0.0001
        } else {
            ca <= ba * 1.05 + 0.010
        };
        let err_ok = ce <= be + 0.008;
        return ce.is_finite() && boost_ok && pos_ok && vel_ok && rot_ok && ang_ok && err_ok;
    }
    let pos_ok = if bp < 0.015 {
        cp <= (bp + 0.008).min(0.018)
    } else if bp < 0.070 {
        cp <= (bp * 1.08 + 0.010).min(0.080)
    } else if bp < 0.110 {
        cp <= bp * 1.03 + 0.005
    } else if bp < 0.160 {
        cp <= (bp * 1.08 + 0.010).min(0.175)
    } else if bp < 0.300 {
        cp <= bp * 1.03 + 0.006
    } else {
        cp <= bp * 1.08 + 0.040
    };
    let vel_ok = if bv < 0.25 {
        cv <= (bv + 0.08).min(0.32)
    } else if bv < 0.60 {
        cv <= bv + 0.02
    } else if bv < 1.20 {
        cv <= bv + 0.08
    } else if bv < 4.50 {
        cv <= (bv * 1.08 + 0.45).min(4.80)
    } else if bv < 8.50 {
        cv <= bv * 1.03 + 0.25
    } else {
        cv <= bv * 1.08 + 0.80
    };
    let rot_ok = if br < 0.001_f32.to_radians() {
        cr <= br + 0.0005_f32.to_radians()
    } else if br < 0.15_f32.to_radians() {
        cr <= (br * 1.15 + 0.025_f32.to_radians()).min(0.17_f32.to_radians())
    } else if br < 0.28_f32.to_radians() {
        cr <= br * 1.03 + 0.015_f32.to_radians()
    } else {
        cr <= br * 1.08 + 0.06_f32.to_radians()
    };
    let ang_ok = if ba < 0.0022 {
        ca <= (ba * 1.05 + 0.0004).min(0.0026)
    } else if ba < 0.008 {
        ca <= ba * 1.02 + 0.0002
    } else if ba < 1.0 {
        ca <= (ba * 1.15 + 0.035).min(1.15)
    } else if ba < 1.7 {
        ca <= ba * 1.03 + 0.02
    } else {
        ca <= ba * 1.08 + 0.08
    };
    let err_ok = ce <= be * 1.12 + 0.08;
    ce.is_finite() && boost_ok && pos_ok && vel_ok && rot_ok && ang_ok && err_ok
}

/// Relaxed superset of [`pareto_end0_ok`] with probe quantization slack for Stage 1 discrete
/// `step_tick_probe` screening; every competitive candidate is still verified with exact
/// [`pareto_end0_ok`] on an exact `step_tick()` rollout.
fn pareto_end0_probe_ok(
    cand: &CarState,
    base: &CarState,
    target: &Car,
    check_boost: bool,
    relax_valley: bool,
) -> bool {
    const POS_SLACK: f32 = 0.06;
    const VEL_SLACK: f32 = 1.5;
    const ROT_SLACK: f32 = 0.08 * std::f32::consts::PI / 180.0;
    const ANG_SLACK: f32 = 0.04;
    const ERR_SLACK: f32 = 0.15;
    let (cp, cv, cr, ca) = comp_errors(cand, target);
    let (bp, bv, br, ba) = comp_errors(base, target);
    let bw = if check_boost { 2.6 } else { 0.0 };
    let ce = state_error(cand, target, bw);
    let be = state_error(base, target, bw);
    let boost_ok = !check_boost
        || (cand.boost - target.boost).abs() <= (base.boost - target.boost).abs() + 0.01;
    if !relax_valley {
        let pos_ok = cp <= bp * 1.02 + 0.004 + POS_SLACK;
        let vel_ok = cv <= bv + if bv < 1.0 { 0.08 } else { 0.25 } + VEL_SLACK;
        let rot_ok = cr
            <= br
                + if br < 0.02_f32.to_radians() {
                    0.0005_f32.to_radians()
                } else {
                    0.025_f32.to_radians()
                }
                + ROT_SLACK;
        let ang_ok = if ba < 0.02 {
            ca <= ba * 1.02 + 0.0001 + ANG_SLACK
        } else {
            ca <= ba * 1.05 + 0.010 + ANG_SLACK
        };
        let err_ok = ce <= be + 0.008 + ERR_SLACK;
        return ce.is_finite() && boost_ok && pos_ok && vel_ok && rot_ok && ang_ok && err_ok;
    }
    let pos_ok = cp <= bp * 1.08 + 0.040 + POS_SLACK;
    let vel_ok = cv <= bv * 1.08 + 0.80 + VEL_SLACK;
    let rot_ok = cr <= br * 1.15 + 0.06_f32.to_radians() + ROT_SLACK;
    let ang_ok = ca <= ba * 1.15 + 0.08 + ANG_SLACK;
    let err_ok = ce <= be * 1.12 + 0.08 + ERR_SLACK;
    ce.is_finite() && boost_ok && pos_ok && vel_ok && rot_ok && ang_ok && err_ok
}

/// Returns whether handbrake is active or observed in `frames` for player `p` within
/// `[a.saturating_sub(DISC_REACH) ..= (b + DISC_REACH).min(frames.len() - 1)]` in the same segment
/// as `frames[a]`.
fn has_nearby_handbrake(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    let Some(anchor) = frames.get(a) else {
        return false;
    };
    let seg = anchor.segment;
    let lo = a.saturating_sub(DISC_REACH);
    let hi = b.saturating_add(DISC_REACH).min(frames.len() - 1);
    (lo..=hi).any(|r| {
        frames[r].segment == seg
            && car_at(frames, r, p)
                .is_some_and(|c| c.controls.handbrake || c.internals.handbrake_value > 0.01)
    })
}

/// Kinematic and replay-observation signals gating Stage 1 handbrake pulse search and Pareto slack.
#[derive(Clone, Copy, Debug)]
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
    /// Whether handbrake is active in interval 0 or observed nearby in the replay.
    #[inline]
    fn has_hb_evidence(self) -> bool {
        self.hb_active || self.hb_near
    }

    /// Whether kinematics show clear lateral slip or heading/yaw mismatch without nearby handbrake.
    #[inline]
    fn has_unobserved_slip_evidence(self) -> bool {
        self.lat_speed0 > 180.0
            || (self.lat_vel_err > 25.0
                && (self.rot_err0 > 1.2_f32.to_radians() || self.ang_err0 > 0.35))
    }

    /// Cost-independent eligibility check before entering Stage 1 discrete search.
    #[inline]
    fn may_search(self) -> bool {
        self.start_gnd
            && self.end0_gnd
            && (self.has_hb_evidence() || self.has_unobserved_slip_evidence())
    }

    /// Full gate (including current window cost) for attempting a Stage 1 handbrake pulse.
    #[inline]
    fn allow_pulse(self, cur_cost: f32) -> bool {
        if !(self.start_gnd && self.end0_gnd) {
            return false;
        }
        if self.has_hb_evidence() {
            self.hb_active || cur_cost > 0.45
        } else {
            cur_cost > 0.85 && self.has_unobserved_slip_evidence()
        }
    }

    /// Minimum Stage 1 gain required to accept a handbrake pulse candidate.
    #[inline]
    fn pulse_min_gain(self) -> f32 {
        if self.has_hb_evidence() {
            DISC_MIN_GAIN
        } else {
            DISC_HB_INVENT_MIN_GAIN
        }
    }

    /// Whether Stage 1 `pareto_end0_ok` may relax valley tolerances for this discrete candidate.
    #[inline]
    fn relax_pareto_valley(self, is_boost: bool) -> bool {
        !is_boost && self.has_hb_evidence()
    }
}

pub(crate) fn internals_shifted(old: &Car, new_state: &CarState) -> bool {
    let o = &old.internals;
    (new_state.handbrake_val - o.handbrake_value).abs() > 1e-3
        || (new_state.boosting_time - o.boosting_time).abs() > 1e-3
        || (new_state.supersonic_grace_timer - o.supersonic_grace_timer).abs() > 1e-3
        || (new_state.air_time - o.air_time).abs() > 1e-3
        || new_state.is_supersonic != o.is_supersonic
        || new_state.is_boosting != o.is_boosting
        || new_state.wheels_with_contact().map(|w| w.is_some()) != o.wheels_with_contact
}

/// Returns `true` when committing `new_states` over `orig_states` materially changes the interval's
/// trajectory, boost, or hidden internals. Always returns `true` for airborne intervals (which have
/// no cold-manifold ground-suspension bounce); on grounded intervals, filters out no-op parameter
/// nudges (e.g. `throttle` while boosting/supersonic, or sub-millimeter drift when all multi-interval
/// LM gain came from later intervals) that would otherwise overwrite warm-manifold ground rows with
/// a cold-manifold suspension bounce for zero improvement.
pub(crate) fn interval_moved(
    new_states: &[CarState],
    orig_states: &[CarState],
    tape: &[Controls],
) -> bool {
    if new_states
        .iter()
        .zip(orig_states)
        .any(|(n, o)| !n.is_on_ground() || !o.is_on_ground())
    {
        return true;
    }
    let has_boost = tape.iter().any(|c| c.boost);
    let (pos_thr, vel_thr, rot_thr, ang_thr) = if has_boost {
        (2e-4_f32, 5e-3_f32, 0.035_f32.to_radians(), 2e-3_f32)
    } else {
        (2e-3_f32, 0.06_f32, 0.045_f32.to_radians(), 5e-3_f32)
    };
    let pos_sq = pos_thr * pos_thr;
    let vel_sq = vel_thr * vel_thr;
    let ang_sq = ang_thr * ang_thr;
    new_states.iter().zip(orig_states).any(|(n, o)| {
        (n.phys.pos - o.phys.pos).length_squared() > pos_sq
            || (n.phys.vel - o.phys.vel).length_squared() > vel_sq
            || rot_error_rad(n.phys.rot_mat, o.phys.rot_mat) > rot_thr
            || (n.phys.ang_vel - o.phys.ang_vel).length_squared() > ang_sq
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
    write_b_internals: bool,
    write_mid_boost: bool,
) {
    for (step, state) in states.iter().enumerate().take(b - a) {
        let new = crate::convert::car(state);
        let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) else {
            continue;
        };
        if a + step + 1 == b {
            if write_b_internals {
                car.internals = new.internals;
            }
            car.body = target.body;
        } else {
            car.internals = new.internals;
            car.body = new.body;
            if write_mid_boost {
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
    next_eligible: bool,
    tape_buf: &mut Vec<Controls>,
    roll_buf: &mut Vec<CarState>,
) -> Option<bool> {
    let l0 = b - a;
    tape_buf.clear();
    for r in a..b {
        let c = car_at(frames, r, p)?;
        tape_buf.push(c.controls);
    }
    if tape_buf.len() != l0 {
        return None;
    }
    let start_car = *car_at(frames, a, p)?;
    let target_b = *car_at(frames, b, p)?;
    let snap = arena.snap_from_frame(frames, a, b, p)?;
    arena.roll_into(&snap, tape_buf, roll_buf, None);
    if !interval_same_ok(frames, p, b, roll_buf) {
        return None;
    }
    let end0 = *roll_buf.get(l0 - 1)?;
    let orig_tr = orig_rows_transitions(frames, p, a, b);
    if flags(&end0) != car_flags(&target_b)
        || !flip_dir_ok(&end0, &target_b)
        || ground_transitions(start_car.internals.is_on_ground, roll_buf) != orig_tr
    {
        return None;
    }
    let shifted = internals_shifted(&target_b, &end0);
    let safe_b = next_eligible || arena.post_boundary_internals_ok(frames, b, p, &end0);
    write_interval_rows(frames, p, a, b, roll_buf, &target_b, safe_b, false);
    Some(shifted && safe_b)
}

/// Checks `SAME` consistency of a rolled interval `[a, b)` against `frames[b - 1]` so we never overwrite
/// mid-interval trajectories that differ from a truth-anchored rollout from `a`.
pub(crate) fn interval_same_ok(frames: &[Frame], p: usize, b: usize, rolled0: &[CarState]) -> bool {
    let l0 = rolled0.len();
    if l0 < 2 {
        return true;
    }
    let Some(prev_row) = car_at(frames, b - 1, p) else {
        return false;
    };
    let sim_prev = &rolled0[l0 - 2];
    let pos_diff = (sim_prev.phys.pos - Vec3A::from(prev_row.body.position)).length();
    let vel_diff = (sim_prev.phys.vel - Vec3A::from(prev_row.body.velocity)).length();
    pos_diff.is_finite()
        && vel_diff.is_finite()
        && pos_diff < SAME_POS_UU
        && vel_diff < SAME_VEL_UUS
        && flags(sim_prev) == car_flags(prev_row)
}

/// Runs unified multi-interval open-loop trajectory refinement across all players in `frames` (120 Hz tick rows).
pub(crate) fn refine_trajectories(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    teams: &[Team],
) -> TrajRefined {
    let mut done = TrajRefined::default();
    if hitboxes.is_empty() || hitboxes.len() != teams.len() || frames.len() < 16 {
        return done;
    }

    let run_scene = std::env::var_os("REPLICAR_NO_SCENE_TRAJ").is_none();
    let n_passes = if std::env::var_os("REPLICAR_NO_TRAJ_PASS2").is_some() {
        1
    } else {
        2
    };

    let players = hitboxes.len();
    let all_updates: Vec<Vec<usize>> = (0..players).map(|p| update_rows(frames, p)).collect();
    let all_eligible: Vec<Vec<bool>> = (0..players)
        .map(|p| {
            let u = &all_updates[p];
            if u.len() < 3 {
                Vec::new()
            } else {
                (0..u.len() - 1)
                    .map(|i| interval_eligible(frames, p, u[i], u[i + 1]))
                    .collect()
            }
        })
        .collect();
    let mut arenas: Vec<Option<TrajArena>> = (0..players)
        .map(|p| (all_updates[p].len() >= 3).then(|| TrajArena::new(hitboxes[p], teams[p])))
        .collect();
    let mut scene_arena =
        run_scene.then(|| crate::scene_traj::SceneTrajArena::new(hitboxes, teams));

    let mut base_buf: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut base_ball_buf: Vec<BallState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut base_rolled: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut base_ball_rolled: Vec<BallState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut trial_buf: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut trial_ball_buf: Vec<BallState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut cur_rolled_buf: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut seed_rolled_buf: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut cont_rolled0_buf: Vec<CarState> = Vec::with_capacity(MAX_INTERVAL_TICKS);
    let mut probe_base_rolled: Vec<CarState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut probe_base_ball: Vec<BallState> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut base_fast_snaps = FastRollSnaps::with_capacity(CONT_MAX_TICKS);
    let mut cur_fast_snaps = FastRollSnaps::with_capacity(CONT_MAX_TICKS);
    let mut trial_fast_snaps = FastRollSnaps::with_capacity(CONT_MAX_TICKS);
    let mut probe_fast_snaps = FastRollSnaps::with_capacity(CONT_MAX_TICKS);
    let mut full_tape: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut disc_cur_tape: Vec<Controls> = Vec::with_capacity(DISC_MAX_TICKS);
    let mut disc_best_tape: Vec<Controls> = Vec::with_capacity(DISC_MAX_TICKS);
    let mut seed_tape: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut cur_tape: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut cont_tape_buf: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut probe_tape: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut broyden_scratch: Vec<Controls> = Vec::with_capacity(CONT_MAX_TICKS);
    let mut cand_tape: Vec<Controls> = Vec::with_capacity(DISC_MAX_TICKS);
    let mut d_targets: Vec<WindowTarget> = Vec::with_capacity(DISC_MAX_UPDATES);
    let mut targets: Vec<WindowTarget> = Vec::with_capacity(CONT_MAX_UPDATES);
    let mut ball_targets: Vec<BallTarget> = Vec::with_capacity(3);
    let mut params_buf: Vec<Param> = Vec::with_capacity(MAX_DIM);
    let mut jac_buf: Vec<f32> = Vec::with_capacity(MAX_DIM * (12 * CONT_MAX_UPDATES + 18));
    let mut res_buf: Vec<f32> = Vec::with_capacity(12 * CONT_MAX_UPDATES + 18);
    let mut probe_res_buf: Vec<f32> = Vec::with_capacity(12 * CONT_MAX_UPDATES + 18);
    let mut trial_res: Vec<f32> = Vec::with_capacity(12 * CONT_MAX_UPDATES + 18);
    let mut pass0_ctrl_edited: Vec<Vec<bool>> = vec![vec![false; frames.len()]; players];
    let mut pass2_traj_car_edited: Vec<Vec<bool>> = vec![vec![false; frames.len()]; players];
    let mut scene_car_edited: Vec<Vec<bool>> = vec![vec![false; frames.len()]; players];
    let mut scene_ball_edited: Vec<bool> = vec![false; frames.len()];
    let mut pass2_any_edited: Vec<bool> = vec![false; frames.len()];

    for pass in 0..n_passes {
        let pass2 = pass > 0;
        for p in 0..players {
            let updates = &all_updates[p];
            if updates.len() < 3 {
                continue;
            }
            let eligible = &all_eligible[p];
            let n_int = updates.len() - 1;
            let Some(arena) = arenas[p].as_mut() else {
                continue;
            };
            let mut dirty_at: Option<usize> = None;

            let mut i = 0usize;
            while i < n_int {
                let mut step_i = 1usize;
                let a = updates[i];
                let b = updates[i + 1];
                let l0 = b - a;
                if !eligible[i] {
                    dirty_at = None;
                    i += 1;
                    continue;
                }
                let was_dirty = dirty_at == Some(a);
                dirty_at = None;
                let next_elig = i + 1 < n_int && eligible[i + 1];

                // Never edit an interval containing a ball touch by `p` (leaves `ball` RESTORE =1 bit-exact;
                // pre-touch approach intervals before the touch still optimize through the touch).
                let own_touch_int0 = has_own_ball_contact(frames, p, a, b);

                let mut w_max = 1usize;
                while w_max < CONT_MAX_UPDATES
                    && i + w_max < n_int
                    && eligible[i + w_max]
                    && updates[i + w_max + 1] - a <= CONT_MAX_TICKS
                {
                    w_max += 1;
                }

                let mut edited_this = false;
                if !own_touch_int0
                    && w_max >= 2
                    && let end_max = updates[i + w_max]
                    && (!pass2
                        || was_dirty
                        || scene_car_edited[p][a..=end_max].iter().any(|&e| e)
                        || scene_ball_edited[a..=end_max].iter().any(|&e| e)
                        || pass0_ctrl_edited[p]
                            [if i > 0 { updates[i - 1] } else { a }..updates[i + 2]]
                            .iter()
                            .any(|&e| e))
                    && let (Some(&start_car), Some(&target_b)) =
                        (car_at(frames, a, p), car_at(frames, b, p))
                {
                    full_tape.clear();
                    for r in a..end_max {
                        if let Some(c) = car_at(frames, r, p) {
                            full_tape.push(c.controls);
                        }
                    }
                    if full_tape.len() == end_max - a
                        && let Some(snap) = arena.snap_from_frame(frames, a, end_max, p)
                    {
                        arena.begin_window();
                        let l1_max = updates[i + 2] - a;
                        let check_ball_max = min_ball_dist(frames, p, a, end_max) < BALL_GUARD_DIST;
                        base_fast_snaps.clear();
                        let _ = arena.roll_into_opt_snaps_ckpts(
                            &snap,
                            &full_tape,
                            check_ball_max,
                            &mut base_buf,
                            check_ball_max.then_some(&mut base_ball_buf),
                            Some(&mut base_fast_snaps),
                            [l0, l1_max],
                        );
                        let mut base_used_bullet = arena.last_roll_used_bullet();

                        let mut w_valid = 0usize;
                        for k in 1..=w_max {
                            let tk = updates[i + k];
                            let idx = tk - a - 1;
                            let Some(tc) = car_at(frames, tk, p) else {
                                break;
                            };
                            let st = &base_buf[idx];
                            let pos_e = (st.phys.pos - Vec3A::from(tc.body.position)).length();
                            if flags(st) != car_flags(tc)
                                || !flip_dir_ok(st, tc)
                                || !pos_e.is_finite()
                                || pos_e > MAX_WINDOW_POS_ERR
                            {
                                break;
                            }
                            w_valid = k;
                        }

                        if w_valid >= 2 && interval_same_ok(frames, p, b, &base_buf[..l0]) {
                            done.windows_checked += 1;
                            let end = updates[i + w_valid];
                            let total = end - a;
                            let l1 = l1_max;
                            let start_gnd = start_car.internals.is_on_ground;
                            let orig_tr = orig_rows_transitions(frames, p, a, end);
                            let orig_tr0 = orig_rows_transitions(frames, p, a, b);
                            let strict_wall_gnd = orig_tr0.0 > 0
                                && start_car.body.position[2] > 150.0
                                && !full_tape[..l0].iter().any(|c| c.jump);
                            let check_ball = check_ball_max
                                && min_ball_dist(frames, p, a, end) < BALL_GUARD_DIST;
                            let has_touch_preview =
                                check_ball && has_own_ball_contact(frames, p, b + 1, end);

                            base_rolled.clear();
                            base_rolled.extend_from_slice(&base_buf[..total]);
                            base_ball_rolled.clear();
                            if check_ball {
                                base_ball_rolled.extend_from_slice(&base_ball_buf[..total]);
                            }
                            let mut base_end0 = base_rolled[l0 - 1];
                            let mut boost_changed = false;
                            let mut disc_edited = false;

                            // Single error scan shared between Stage 1 gating and Stage 2 LM.
                            let mut comp_errs =
                                [(0.0f32, 0.0f32, 0.0f32, 0.0f32); CONT_MAX_UPDATES];
                            let mut max_pos = 0.0f32;
                            let mut max_vel_tail = 0.0f32;
                            let mut max_rot = 0.0f32;
                            let mut max_ang = 0.0f32;
                            for k in 1..=w_valid {
                                let tk = updates[i + k];
                                let idx = tk - a - 1;
                                let tc = car_at(frames, tk, p).expect("eligible");
                                let errs = comp_errors(&base_rolled[idx], tc);
                                comp_errs[k - 1] = errs;
                                max_pos = max_pos.max(errs.0);
                                if k >= 2 {
                                    max_vel_tail = max_vel_tail.max(errs.1);
                                }
                                max_rot = max_rot.max(errs.2);
                                max_ang = max_ang.max(errs.3);
                            }

                            // Pre-touch ball targets when `p` touches the ball in preview `(b..=end]`.
                            if has_touch_preview {
                                fill_preview_ball_targets(
                                    frames,
                                    p,
                                    a,
                                    b,
                                    end,
                                    total,
                                    &mut ball_targets,
                                );
                            } else {
                                ball_targets.clear();
                            }
                            let mut ball_worthy = !ball_targets.is_empty()
                                && ball_targets.iter().any(|bt| {
                                    ball_body_error(&base_ball_rolled[bt.idx], &bt.body) > 0.5
                                });

                            // Stage 1 (in-loop): Discrete `boost` / `handbrake` multi-interval search on `[a .. disc_end]` (Pass 0 only).
                            let boost_err_b = (base_end0.boost - target_b.boost).abs();
                            let stage1_boost_worthy = boost_err_b >= 0.08
                                || max_pos >= 0.22
                                || max_vel_tail >= 3.5
                                || ball_worthy;
                            let stage1_hb_worthy = max_pos >= 0.22
                                || max_vel_tail >= 3.5
                                || max_rot >= 0.30_f32.to_radians()
                                || max_ang >= 0.12;
                            if !pass2 && (stage1_boost_worthy || stage1_hb_worthy) {
                                let prev_ctrl = a
                                    .checked_sub(1)
                                    .and_then(|r| car_at(frames, r, p))
                                    .map(|c| c.controls);
                                let (has_boost_edge, may_feather) = if stage1_boost_worthy {
                                    let edge = (1..l0)
                                        .any(|k| full_tape[k].boost != full_tape[k - 1].boost)
                                        || prev_ctrl.is_some_and(|c| c.boost != full_tape[0].boost)
                                        || target_b.controls.boost != full_tape[l0 - 1].boost;
                                    let all_b_on = full_tape[..l0].iter().all(|c| c.boost);
                                    let all_b_off = full_tape[..l0].iter().all(|c| !c.boost);
                                    let expected_drain = if all_b_on {
                                        l0 as f32 * BOOST_PER_TICK
                                    } else {
                                        0.0
                                    };
                                    let feather = (start_car.boost > 0.0 || target_b.boost > 0.0)
                                        && no_boost_pickup(frames, p, a, b)
                                        && (all_b_on || all_b_off)
                                        && ((start_car.boost - expected_drain).max(0.0)
                                            - target_b.boost)
                                            .abs()
                                            > 0.30;
                                    (edge, feather)
                                } else {
                                    (false, false)
                                };
                                let (has_hb_edge, hb_pulse, may_hb_pulse) = if stage1_hb_worthy {
                                    let edge = (1..l0).any(|k| {
                                        full_tape[k].handbrake != full_tape[k - 1].handbrake
                                    }) || prev_ctrl
                                        .is_some_and(|c| c.handbrake != full_tape[0].handbrake)
                                        || target_b.controls.handbrake
                                            != full_tape[l0 - 1].handbrake;
                                    let hb_active = start_car.internals.handbrake_value > 0.01
                                        || full_tape[..l0].iter().any(|c| c.handbrake);
                                    let hb_near =
                                        hb_active || has_nearby_handbrake(frames, p, a, b);
                                    let (lat_speed0, lat_vel_err, rot_err0, ang_err0) = if start_gnd
                                        && base_end0.is_on_ground()
                                        && !hb_near
                                    {
                                        let lat_speed0 = Vec3A::from(start_car.body.velocity)
                                            .dot(rot_mat(&start_car).y_axis)
                                            .abs();
                                        let lat_vel_err = (base_end0.phys.vel
                                            - Vec3A::from(target_b.body.velocity))
                                        .dot(base_end0.phys.rot_mat.y_axis)
                                        .abs();
                                        (lat_speed0, lat_vel_err, comp_errs[0].2, comp_errs[0].3)
                                    } else {
                                        (0.0, 0.0, 0.0, 0.0)
                                    };
                                    let sig = HbPulseSignals {
                                        start_gnd,
                                        end0_gnd: base_end0.is_on_ground(),
                                        hb_active,
                                        hb_near,
                                        lat_speed0,
                                        lat_vel_err,
                                        rot_err0,
                                        ang_err0,
                                    };
                                    (edge, sig, sig.may_search())
                                } else {
                                    (
                                        false,
                                        HbPulseSignals {
                                            start_gnd: false,
                                            end0_gnd: false,
                                            hb_active: false,
                                            hb_near: false,
                                            lat_speed0: 0.0,
                                            lat_vel_err: 0.0,
                                            rot_err0: 0.0,
                                            ang_err0: 0.0,
                                        },
                                        false,
                                    )
                                };

                                if (has_boost_edge || has_hb_edge || may_feather || may_hb_pulse)
                                    && ground_transitions(start_gnd, &base_rolled) == orig_tr
                                {
                                    let mut w_disc = w_valid.min(DISC_MAX_UPDATES);
                                    while w_disc > 2 && updates[i + w_disc] - a > DISC_MAX_TICKS {
                                        w_disc -= 1;
                                    }
                                    let disc_end = updates[i + w_disc];
                                    let disc_len = disc_end - a;
                                    let disc_orig_tr =
                                        orig_rows_transitions(frames, p, a, disc_end);
                                    let disc_check_ball = check_ball;
                                    let disc_has_touch = check_ball
                                        && has_own_ball_contact(frames, p, b + 1, disc_end);
                                    let w_norm_d = UPDATE_WEIGHTS[..w_disc]
                                        .iter()
                                        .map(|w| w * w)
                                        .sum::<f32>()
                                        .sqrt()
                                        .max(1e-6);
                                    d_targets.clear();
                                    let mut d_worthy = false;
                                    for k in 1..=w_disc {
                                        let tk = updates[i + k];
                                        let idx = tk - a - 1;
                                        let tc = *car_at(frames, tk, p).expect("eligible");
                                        let st = &base_rolled[idx];
                                        let no_pad_k = no_boost_pickup(frames, p, a, tk);
                                        let check_b = no_pad_k && (st.boost - tc.boost).abs() < 4.0;
                                        let (pe, ve, re, ae) = comp_errs[k - 1];
                                        if pe >= SKIP_POS_UU
                                            || (k >= 2 && ve >= SKIP_VEL_TAIL_UUS)
                                            || re >= SKIP_ROT_RAD
                                            || ae >= SKIP_ANG_RADS
                                            || (check_b && (st.boost - tc.boost).abs() > 0.25)
                                        {
                                            d_worthy = true;
                                        }
                                        d_targets.push(WindowTarget {
                                            idx,
                                            car: tc,
                                            pos: Vec3A::from(tc.body.position),
                                            vel: Vec3A::from(tc.body.velocity),
                                            rot: rot_mat(&tc),
                                            ang: Vec3A::from(tc.body.angular_velocity),
                                            flags: car_flags(&tc),
                                            base_boost: st.boost,
                                            check_boost: check_b,
                                            weight: UPDATE_WEIGHTS[k - 1] / w_norm_d,
                                        });
                                    }
                                    let all_boost_checked =
                                        disc_len >= 14 && d_targets.iter().all(|t| t.check_boost);
                                    if d_worthy
                                        && let Some((mut cur_cost, base_boost_sum)) =
                                            eval_window_disc(
                                                &base_rolled[..disc_len],
                                                &d_targets,
                                                start_gnd,
                                                disc_orig_tr,
                                            )
                                    {
                                        disc_cur_tape.clear();
                                        disc_cur_tape.extend_from_slice(&full_tape[..disc_len]);
                                        let mut cur_end0 = base_end0;
                                        #[derive(Clone, Copy)]
                                        struct DiscCandMeta {
                                            gain: f32,
                                            cost: f32,
                                            end0: CarState,
                                            is_boost: bool,
                                        }
                                        let max_disc_moves =
                                            if max_pos < 1.0 { 1 } else { DISC_MOVES };
                                        let mut stage1_saw_bullet = base_fast_snaps.snap_len() == 0
                                            && disc_len == full_tape.len();
                                        let mut bullet_prefix_tried = false;
                                        let mut probe_bullet_prefix_tried = false;
                                        for move_idx in 0..max_disc_moves {
                                            let use_base_prefix = move_idx == 0;
                                            #[allow(clippy::large_enum_variant)]
                                            #[derive(Clone, Copy)]
                                            enum Stage1Probe {
                                                Uninit,
                                                Ready {
                                                    mode: ProbeMode,
                                                    cost: f32,
                                                    base_boost_sum: f32,
                                                    end0: CarState,
                                                },
                                                Exact,
                                            }
                                            let cur_need_pads = snap.use_pads
                                                && (tape_action_flags(&disc_cur_tape).0
                                                    || snap.car.is_boosting
                                                    || snap.car.boost < 100.0);
                                            let mut stage1_probe =
                                                if use_base_prefix && !cur_need_pads {
                                                    Stage1Probe::Uninit
                                                } else {
                                                    Stage1Probe::Exact
                                                };
                                            let mut best_cand: Option<DiscCandMeta> = None;
                                            let mut try_cand = |cand: &[Controls],
                                                                dist: usize,
                                                                is_boost: bool,
                                                                min_gain: f32,
                                                                first_diff: usize|
                                             -> bool {
                                                if is_boost && !all_boost_checked {
                                                    return false;
                                                }
                                                let relax_valley =
                                                    hb_pulse.relax_pareto_valley(is_boost);
                                                let cand_need_pads = snap.use_pads
                                                    && (tape_action_flags(cand).0
                                                        || snap.car.is_boosting
                                                        || snap.car.boost < 100.0);
                                                // Screen Stage 1 discrete candidates with unquantized `PROBE = true`
                                                // when `!need_pads`, running exact `step_tick()` only when
                                                // `probe_gain > best_gain.max(min_gain) * 0.65`.
                                                if use_base_prefix && !cand_need_pads {
                                                    if matches!(stage1_probe, Stage1Probe::Uninit) {
                                                        let mode = arena.roll_into_probe_base(
                                                            &snap,
                                                            &disc_cur_tape,
                                                            disc_check_ball,
                                                            &mut probe_base_rolled,
                                                            disc_check_ball
                                                                .then_some(&mut probe_base_ball),
                                                            &mut probe_fast_snaps,
                                                            [0, 0],
                                                        );
                                                        stage1_probe = if let Some((
                                                            p_cost,
                                                            p_bsum,
                                                        )) =
                                                            eval_window_disc(
                                                                &probe_base_rolled,
                                                                &d_targets,
                                                                start_gnd,
                                                                disc_orig_tr,
                                                            ) {
                                                            Stage1Probe::Ready {
                                                                mode,
                                                                cost: p_cost,
                                                                base_boost_sum: p_bsum,
                                                                end0: probe_base_rolled[l0 - 1],
                                                            }
                                                        } else {
                                                            Stage1Probe::Exact
                                                        };
                                                    }
                                                    if let Stage1Probe::Ready {
                                                        mode,
                                                        cost: p_base_cost,
                                                        base_boost_sum: p_base_bsum,
                                                        end0: p_base_end0,
                                                    } = stage1_probe
                                                    {
                                                        let check_l0_car_probe =
                                                            |car0: &[CarState],
                                                             pareto_hit: &mut bool| {
                                                                if ground_transitions(
                                                                    start_gnd, car0,
                                                                ) != orig_tr0
                                                                    || (strict_wall_gnd
                                                                        && !ground_seq_matches(
                                                                            frames, p, a, car0,
                                                                        ))
                                                                {
                                                                    return false;
                                                                }
                                                                if !pareto_end0_probe_ok(
                                                                    &car0[l0 - 1],
                                                                    &p_base_end0,
                                                                    &target_b,
                                                                    d_targets[0].check_boost,
                                                                    relax_valley,
                                                                ) {
                                                                    *pareto_hit = true;
                                                                    return false;
                                                                }
                                                                true
                                                            };
                                                        let mut p_pareto_failed = false;
                                                        let p_roll = match mode {
                                                            ProbeMode::Fast => {
                                                                if first_diff > 0 {
                                                                    arena
                                                                        .try_roll_prefix_guarded::<true, _>(
                                                                            &snap,
                                                                            &probe_base_rolled,
                                                                            &probe_fast_snaps,
                                                                            cand,
                                                                            first_diff,
                                                                            &mut trial_buf,
                                                                            disc_check_ball
                                                                                .then_some(
                                                                                    &mut trial_ball_buf,
                                                                                ),
                                                                            Some(l0),
                                                                            |car0, ball0| {
                                                                                (!disc_check_ball
                                                                                    || ball0
                                                                                        .is_some_and(
                                                                                            |bs| {
                                                                                                ball_untouched_ok(
                                                                                                    bs,
                                                                                                    &probe_base_ball[l0 - 1],
                                                                                                )
                                                                                            },
                                                                                        ))
                                                                                    && check_l0_car_probe(
                                                                                        car0,
                                                                                        &mut p_pareto_failed,
                                                                                    )
                                                                            },
                                                                        )
                                                                        .0
                                                                } else {
                                                                    arena.try_roll_fast_probe_from_0(
                                                                        &snap,
                                                                        cand,
                                                                        disc_check_ball,
                                                                        &mut trial_buf,
                                                                        disc_check_ball.then_some(
                                                                            &mut trial_ball_buf,
                                                                        ),
                                                                        Some(l0),
                                                                        |car0, ball0| {
                                                                            (!disc_check_ball
                                                                                || ball0
                                                                                    .is_some_and(
                                                                                        |bs| {
                                                                                            ball_untouched_ok(
                                                                                                bs,
                                                                                                &probe_base_ball[l0 - 1],
                                                                                            )
                                                                                        },
                                                                                    ))
                                                                                && check_l0_car_probe(
                                                                                    car0,
                                                                                    &mut p_pareto_failed,
                                                                                )
                                                                        },
                                                                    )
                                                                }
                                                            }
                                                            ProbeMode::Bullet => {
                                                                let bp = if first_diff > 0 {
                                                                    if !probe_bullet_prefix_tried
                                                                        && l0 > 1
                                                                    {
                                                                        probe_bullet_prefix_tried =
                                                                            true;
                                                                        arena.ensure_bullet_prefix::<true>(
                                                                            &snap,
                                                                            &disc_cur_tape,
                                                                            l0 - 1,
                                                                            disc_check_ball,
                                                                        );
                                                                    }
                                                                    arena
                                                                        .try_roll_bullet_prefix_guarded::<true, _>(
                                                                            &snap,
                                                                            &probe_base_rolled,
                                                                            disc_check_ball
                                                                                .then_some(
                                                                                    probe_base_ball
                                                                                        .as_slice(),
                                                                                ),
                                                                            cand,
                                                                            first_diff,
                                                                            disc_check_ball,
                                                                            &mut trial_buf,
                                                                            disc_check_ball
                                                                                .then_some(
                                                                                    &mut trial_ball_buf,
                                                                                ),
                                                                            Some(l0),
                                                                            |car0, ball0| {
                                                                                (!disc_check_ball
                                                                                    || ball0
                                                                                        .is_some_and(
                                                                                            |bs| {
                                                                                                ball_untouched_ok(
                                                                                                    bs,
                                                                                                    &probe_base_ball[l0 - 1],
                                                                                                )
                                                                                            },
                                                                                        ))
                                                                                    && check_l0_car_probe(
                                                                                        car0,
                                                                                        &mut p_pareto_failed,
                                                                                    )
                                                                            },
                                                                        )
                                                                        .0
                                                                } else {
                                                                    PrefixRoll::Fallback
                                                                };
                                                                match bp {
                                                                    PrefixRoll::Fallback => {
                                                                        if arena
                                                                            .roll_bullet_only_guarded::<true, _>(
                                                                                &snap,
                                                                                cand,
                                                                                disc_check_ball,
                                                                                &mut trial_buf,
                                                                                disc_check_ball
                                                                                    .then_some(
                                                                                        &mut trial_ball_buf,
                                                                                    ),
                                                                                Some(l0),
                                                                                |car0, ball0| {
                                                                                    (!disc_check_ball
                                                                                        || ball0.is_some_and(|bs| {
                                                                                            ball_untouched_ok(
                                                                                                bs,
                                                                                                &probe_base_ball[l0 - 1],
                                                                                            )
                                                                                        }))
                                                                                        && check_l0_car_probe(
                                                                                            car0,
                                                                                            &mut p_pareto_failed,
                                                                                        )
                                                                                },
                                                                            )
                                                                            .1
                                                                        {
                                                                            PrefixRoll::Completed
                                                                        } else {
                                                                            PrefixRoll::AbortedAtGuard
                                                                        }
                                                                    }
                                                                    other => other,
                                                                }
                                                            }
                                                        };
                                                        match p_roll {
                                                            PrefixRoll::AbortedAtGuard => {
                                                                return p_pareto_failed;
                                                            }
                                                            PrefixRoll::Completed => {
                                                                if disc_check_ball {
                                                                    if !ball_untouched_ok(
                                                                        &trial_ball_buf[l0 - 1],
                                                                        &probe_base_ball[l0 - 1],
                                                                    ) {
                                                                        return false;
                                                                    }
                                                                    if disc_has_touch {
                                                                        let base_e = ball_body_error(
                                                                            &probe_base_ball
                                                                                [disc_len - 1],
                                                                            &frames[disc_end]
                                                                                .state
                                                                                .ball
                                                                                .body,
                                                                        );
                                                                        let cand_e = ball_body_error(
                                                                            &trial_ball_buf
                                                                                [disc_len - 1],
                                                                            &frames[disc_end]
                                                                                .state
                                                                                .ball
                                                                                .body,
                                                                        );
                                                                        if !cand_e.is_finite()
                                                                            || cand_e
                                                                                > base_e + 0.20
                                                                        {
                                                                            return false;
                                                                        }
                                                                    } else if !ball_untouched_ok(
                                                                        &trial_ball_buf
                                                                            [disc_len - 1],
                                                                        &probe_base_ball
                                                                            [disc_len - 1],
                                                                    ) {
                                                                        return false;
                                                                    }
                                                                }
                                                                if !check_l0_car_probe(
                                                                    &trial_buf[..l0],
                                                                    &mut p_pareto_failed,
                                                                ) {
                                                                    return p_pareto_failed;
                                                                }
                                                                if is_boost
                                                                    && trial_buf[disc_len - 1]
                                                                        .is_boosting
                                                                    && !probe_base_rolled
                                                                        [disc_len - 1]
                                                                        .is_boosting
                                                                {
                                                                    return true;
                                                                }
                                                                let Some((p_cost, p_bsum)) =
                                                                    eval_window_disc(
                                                                        &trial_buf,
                                                                        &d_targets,
                                                                        start_gnd,
                                                                        disc_orig_tr,
                                                                    )
                                                                else {
                                                                    return false;
                                                                };
                                                                if is_boost
                                                                    && p_bsum > p_base_bsum + 1e-2
                                                                {
                                                                    return true;
                                                                }
                                                                let best_gain = best_cand
                                                                    .map_or(0.0, |b| b.gain);
                                                                let probe_gain = p_base_cost
                                                                    - (p_cost
                                                                        + 0.02 * dist as f32);
                                                                if probe_gain
                                                                    <= best_gain.max(min_gain)
                                                                        * STAGE1_PROBE_GAIN_FRAC
                                                                {
                                                                    return p_cost
                                                                        > p_base_cost + 0.5;
                                                                }
                                                            }
                                                            // `ProbeMode::Fast` domain exit: fall through to
                                                            // exact `PROBE = false` without mixing steppers.
                                                            PrefixRoll::Fallback => {}
                                                        }
                                                    }
                                                }
                                                let check_l0_car =
                                                    |car0: &[CarState], pareto_hit: &mut bool| {
                                                        if ground_transitions(start_gnd, car0)
                                                            != orig_tr0
                                                            || (strict_wall_gnd
                                                                && !ground_seq_matches(
                                                                    frames, p, a, car0,
                                                                ))
                                                        {
                                                            return false;
                                                        }
                                                        if !pareto_end0_ok(
                                                            &car0[l0 - 1],
                                                            &base_end0,
                                                            &target_b,
                                                            d_targets[0].check_boost,
                                                            relax_valley,
                                                        ) {
                                                            *pareto_hit = true;
                                                            return false;
                                                        }
                                                        true
                                                    };
                                                let mut l0_pareto_failed = false;
                                                let (mut prefix_res, mut prefix_ball_end) =
                                                    if use_base_prefix && first_diff > 0 {
                                                        debug_assert_eq!(
                                                            &cand[..first_diff],
                                                            &disc_cur_tape[..first_diff]
                                                        );
                                                        arena.try_roll_prefix_guarded::<false, _>(
                                                            &snap,
                                                            &base_rolled,
                                                            &base_fast_snaps,
                                                            cand,
                                                            first_diff,
                                                            &mut trial_buf,
                                                            disc_check_ball
                                                                .then_some(&mut trial_ball_buf),
                                                            Some(l0),
                                                            |car0, ball0| {
                                                                (!disc_check_ball
                                                                    || ball0.is_some_and(|bs| {
                                                                        ball_untouched_ok(
                                                                            bs,
                                                                            &base_ball_rolled
                                                                                [l0 - 1],
                                                                        )
                                                                    }))
                                                                    && check_l0_car(
                                                                        car0,
                                                                        &mut l0_pareto_failed,
                                                                    )
                                                            },
                                                        )
                                                    } else {
                                                        (PrefixRoll::Fallback, snap.ball)
                                                    };
                                                if prefix_res == PrefixRoll::Fallback
                                                    && use_base_prefix
                                                    && first_diff > 0
                                                    && stage1_saw_bullet
                                                    && matches!(stage1_probe, Stage1Probe::Exact)
                                                {
                                                    if !bullet_prefix_tried && l0 > 1 {
                                                        bullet_prefix_tried = true;
                                                        arena.ensure_bullet_prefix::<false>(
                                                            &snap,
                                                            &disc_cur_tape,
                                                            l0 - 1,
                                                            disc_check_ball,
                                                        );
                                                    }
                                                    let (bp_res, bp_ball) = arena
                                                        .try_roll_bullet_prefix_guarded::<false, _>(
                                                            &snap,
                                                            &base_rolled,
                                                            disc_check_ball.then_some(
                                                                base_ball_rolled.as_slice(),
                                                            ),
                                                            cand,
                                                            first_diff,
                                                            disc_check_ball,
                                                            &mut trial_buf,
                                                            disc_check_ball
                                                                .then_some(&mut trial_ball_buf),
                                                            Some(l0),
                                                            |car0, ball0| {
                                                                (!disc_check_ball
                                                                    || ball0.is_some_and(|bs| {
                                                                        ball_untouched_ok(
                                                                            bs,
                                                                            &base_ball_rolled
                                                                                [l0 - 1],
                                                                        )
                                                                    }))
                                                                    && check_l0_car(
                                                                        car0,
                                                                        &mut l0_pareto_failed,
                                                                    )
                                                            },
                                                        );
                                                    prefix_res = bp_res;
                                                    prefix_ball_end = bp_ball;
                                                }
                                                let ball_end = match prefix_res {
                                                    PrefixRoll::AbortedAtGuard => {
                                                        return l0_pareto_failed;
                                                    }
                                                    PrefixRoll::Completed => prefix_ball_end,
                                                    PrefixRoll::Fallback => {
                                                        let (be, _, completed) = arena
                                                            .roll_into_guarded(
                                                                &snap,
                                                                cand,
                                                                disc_check_ball,
                                                                &mut trial_buf,
                                                                disc_check_ball
                                                                    .then_some(&mut trial_ball_buf),
                                                                None,
                                                                Some(l0),
                                                                |car0, ball0| {
                                                                    (!disc_check_ball
                                                                        || ball0.is_some_and(
                                                                            |bs| {
                                                                                ball_untouched_ok(
                                                                                    bs,
                                                                                    &base_ball_rolled
                                                                                        [l0 - 1],
                                                                                )
                                                                            },
                                                                        ))
                                                                        && check_l0_car(
                                                                            car0,
                                                                            &mut l0_pareto_failed,
                                                                        )
                                                                },
                                                            );
                                                        stage1_saw_bullet |=
                                                            arena.last_roll_used_bullet();
                                                        if !completed {
                                                            return l0_pareto_failed;
                                                        }
                                                        be
                                                    }
                                                };
                                                if disc_check_ball {
                                                    if !ball_untouched_ok(
                                                        &trial_ball_buf[l0 - 1],
                                                        &base_ball_rolled[l0 - 1],
                                                    ) {
                                                        return false;
                                                    }
                                                    if disc_has_touch {
                                                        let base_e = ball_body_error(
                                                            &base_ball_rolled[disc_len - 1],
                                                            &frames[disc_end].state.ball.body,
                                                        );
                                                        let cand_e = ball_body_error(
                                                            &ball_end,
                                                            &frames[disc_end].state.ball.body,
                                                        );
                                                        if !cand_e.is_finite()
                                                            || cand_e > base_e + 0.05
                                                        {
                                                            return false;
                                                        }
                                                    } else if !ball_untouched_ok(
                                                        &ball_end,
                                                        &base_ball_rolled[disc_len - 1],
                                                    ) {
                                                        return false;
                                                    }
                                                }
                                                if !check_l0_car(
                                                    &trial_buf[..l0],
                                                    &mut l0_pareto_failed,
                                                ) {
                                                    return l0_pareto_failed;
                                                }
                                                let cand_end0 = trial_buf[l0 - 1];
                                                // Guard against unmonitored boost-latch spillover past `disc_end`.
                                                if is_boost {
                                                    let cand_last = &trial_buf[disc_len - 1];
                                                    let base_last = &base_rolled[disc_len - 1];
                                                    if cand_last.is_boosting
                                                        && !base_last.is_boosting
                                                    {
                                                        return true;
                                                    }
                                                }
                                                let Some((cost, b_sum)) = eval_window_disc(
                                                    &trial_buf,
                                                    &d_targets,
                                                    start_gnd,
                                                    disc_orig_tr,
                                                ) else {
                                                    return false;
                                                };
                                                if is_boost
                                                    && b_sum
                                                        > base_boost_sum + PARETO_BOOST_STRICT
                                                {
                                                    return true;
                                                }
                                                let gain = cur_cost - (cost + 0.02 * dist as f32);
                                                if gain > min_gain
                                                    && best_cand.is_none_or(|b| gain > b.gain)
                                                {
                                                    disc_best_tape.clear();
                                                    disc_best_tape.extend_from_slice(cand);
                                                    best_cand = Some(DiscCandMeta {
                                                        gain,
                                                        cost,
                                                        end0: cand_end0,
                                                        is_boost,
                                                    });
                                                }
                                                cost > cur_cost + 0.5
                                            };

                                            if stage1_boost_worthy
                                                && all_boost_checked
                                                && has_boost_edge
                                            {
                                                for at in 1..l0 {
                                                    if disc_cur_tape[at].boost
                                                        == disc_cur_tape[at - 1].boost
                                                    {
                                                        continue;
                                                    }
                                                    let val_pos = disc_cur_tape[at - 1].boost;
                                                    let val_neg = disc_cur_tape[at].boost;
                                                    let mut pos_bad = 0u8;
                                                    let mut neg_bad = 0u8;
                                                    for d in 1..=DISC_REACH {
                                                        if pos_bad < 2 && at + d <= l0 {
                                                            let to = at + d;
                                                            if d == 1
                                                                || disc_cur_tape[to - 1].boost
                                                                    != val_pos
                                                            {
                                                                cand_tape.clear();
                                                                cand_tape.extend_from_slice(
                                                                    &disc_cur_tape,
                                                                );
                                                                for slot in &mut cand_tape[at..to] {
                                                                    slot.boost = val_pos;
                                                                }
                                                                if try_cand(
                                                                    &cand_tape,
                                                                    d,
                                                                    true,
                                                                    DISC_MIN_GAIN,
                                                                    at,
                                                                ) {
                                                                    pos_bad += 1;
                                                                } else {
                                                                    pos_bad = 0;
                                                                }
                                                            }
                                                        }
                                                        if neg_bad < 2 && d <= at {
                                                            let to = at - d;
                                                            if d == 1
                                                                || disc_cur_tape[to].boost
                                                                    != val_neg
                                                            {
                                                                cand_tape.clear();
                                                                cand_tape.extend_from_slice(
                                                                    &disc_cur_tape,
                                                                );
                                                                for slot in &mut cand_tape[to..at] {
                                                                    slot.boost = val_neg;
                                                                }
                                                                if try_cand(
                                                                    &cand_tape,
                                                                    d,
                                                                    true,
                                                                    DISC_MIN_GAIN,
                                                                    to,
                                                                ) {
                                                                    neg_bad += 1;
                                                                } else {
                                                                    neg_bad = 0;
                                                                }
                                                            }
                                                        }
                                                        if pos_bad >= 2 && neg_bad >= 2 {
                                                            break;
                                                        }
                                                    }
                                                }
                                                if let Some(prev_c) = prev_ctrl
                                                    && prev_c.boost != disc_cur_tape[0].boost
                                                {
                                                    let mut bad = 0u8;
                                                    for d in 1..=DISC_REACH.min(l0) {
                                                        if bad >= 2 {
                                                            break;
                                                        }
                                                        if d > 1
                                                            && disc_cur_tape[d - 1].boost
                                                                == prev_c.boost
                                                        {
                                                            continue;
                                                        }
                                                        cand_tape.clear();
                                                        cand_tape.extend_from_slice(&disc_cur_tape);
                                                        for slot in &mut cand_tape[..d] {
                                                            slot.boost = prev_c.boost;
                                                        }
                                                        if try_cand(
                                                            &cand_tape,
                                                            d,
                                                            true,
                                                            DISC_MIN_GAIN,
                                                            0,
                                                        ) {
                                                            bad += 1;
                                                        } else {
                                                            bad = 0;
                                                        }
                                                    }
                                                }
                                                if target_b.controls.boost
                                                    != disc_cur_tape[l0 - 1].boost
                                                {
                                                    let val = target_b.controls.boost;
                                                    let mut bad = 0u8;
                                                    for d in 1..=DISC_REACH.min(l0) {
                                                        if bad >= 2 {
                                                            break;
                                                        }
                                                        let to = l0 - d;
                                                        if d > 1 && disc_cur_tape[to].boost == val {
                                                            continue;
                                                        }
                                                        cand_tape.clear();
                                                        cand_tape.extend_from_slice(&disc_cur_tape);
                                                        for slot in &mut cand_tape[to..l0] {
                                                            slot.boost = val;
                                                        }
                                                        if try_cand(
                                                            &cand_tape,
                                                            d,
                                                            true,
                                                            DISC_MIN_GAIN,
                                                            to,
                                                        ) {
                                                            bad += 1;
                                                        } else {
                                                            bad = 0;
                                                        }
                                                    }
                                                }
                                            }

                                            if stage1_boost_worthy
                                                && all_boost_checked
                                                && may_feather
                                                && d_targets[0].check_boost
                                            {
                                                let diff = cur_end0.boost - target_b.boost;
                                                let want_on = diff > 0.25
                                                    && disc_cur_tape[..l0].iter().all(|c| !c.boost);
                                                let want_off = diff < -0.25
                                                    && disc_cur_tape[..l0].iter().all(|c| c.boost);
                                                if want_on || want_off {
                                                    let width = ((diff.abs() / BOOST_PER_TICK)
                                                        .round()
                                                        as usize)
                                                        .clamp(1, l0.min(6));
                                                    let step = if l0 > 12 { 2 } else { 1 };
                                                    let mut pos = 0usize;
                                                    while pos + width <= l0 {
                                                        cand_tape.clear();
                                                        cand_tape.extend_from_slice(&disc_cur_tape);
                                                        for slot in &mut cand_tape[pos..pos + width]
                                                        {
                                                            slot.boost = want_on;
                                                        }
                                                        let _ = try_cand(
                                                            &cand_tape,
                                                            width,
                                                            true,
                                                            DISC_MIN_GAIN,
                                                            pos,
                                                        );
                                                        pos += step;
                                                    }
                                                }
                                            }

                                            let cur_has_hb_edge = stage1_hb_worthy
                                                && (has_hb_edge
                                                    || (1..l0).any(|k| {
                                                        disc_cur_tape[k].handbrake
                                                            != disc_cur_tape[k - 1].handbrake
                                                    })
                                                    || prev_ctrl.is_some_and(|c| {
                                                        c.handbrake != disc_cur_tape[0].handbrake
                                                    })
                                                    || target_b.controls.handbrake
                                                        != disc_cur_tape[l0 - 1].handbrake);
                                            if cur_has_hb_edge {
                                                for at in 1..l0 {
                                                    if disc_cur_tape[at].handbrake
                                                        == disc_cur_tape[at - 1].handbrake
                                                    {
                                                        continue;
                                                    }
                                                    let val_pos = disc_cur_tape[at - 1].handbrake;
                                                    let val_neg = disc_cur_tape[at].handbrake;
                                                    let mut pos_bad = 0u8;
                                                    let mut neg_bad = 0u8;
                                                    for d in 1..=DISC_REACH {
                                                        if pos_bad < 2 && at + d <= l0 {
                                                            let to = at + d;
                                                            if d == 1
                                                                || disc_cur_tape[to - 1].handbrake
                                                                    != val_pos
                                                            {
                                                                cand_tape.clear();
                                                                cand_tape.extend_from_slice(
                                                                    &disc_cur_tape,
                                                                );
                                                                for slot in &mut cand_tape[at..to] {
                                                                    slot.handbrake = val_pos;
                                                                }
                                                                if try_cand(
                                                                    &cand_tape,
                                                                    d,
                                                                    false,
                                                                    DISC_MIN_GAIN,
                                                                    at,
                                                                ) {
                                                                    pos_bad += 1;
                                                                } else {
                                                                    pos_bad = 0;
                                                                }
                                                            }
                                                        }
                                                        if neg_bad < 2 && d <= at {
                                                            let to = at - d;
                                                            if d == 1
                                                                || disc_cur_tape[to].handbrake
                                                                    != val_neg
                                                            {
                                                                cand_tape.clear();
                                                                cand_tape.extend_from_slice(
                                                                    &disc_cur_tape,
                                                                );
                                                                for slot in &mut cand_tape[to..at] {
                                                                    slot.handbrake = val_neg;
                                                                }
                                                                if try_cand(
                                                                    &cand_tape,
                                                                    d,
                                                                    false,
                                                                    DISC_MIN_GAIN,
                                                                    to,
                                                                ) {
                                                                    neg_bad += 1;
                                                                } else {
                                                                    neg_bad = 0;
                                                                }
                                                            }
                                                        }
                                                        if pos_bad >= 2 && neg_bad >= 2 {
                                                            break;
                                                        }
                                                    }
                                                }
                                                if let Some(prev_c) = prev_ctrl
                                                    && prev_c.handbrake
                                                        != disc_cur_tape[0].handbrake
                                                {
                                                    let mut bad = 0u8;
                                                    for d in 1..=DISC_REACH.min(l0) {
                                                        if bad >= 2 {
                                                            break;
                                                        }
                                                        if d > 1
                                                            && disc_cur_tape[d - 1].handbrake
                                                                == prev_c.handbrake
                                                        {
                                                            continue;
                                                        }
                                                        cand_tape.clear();
                                                        cand_tape.extend_from_slice(&disc_cur_tape);
                                                        for slot in &mut cand_tape[..d] {
                                                            slot.handbrake = prev_c.handbrake;
                                                        }
                                                        if try_cand(
                                                            &cand_tape,
                                                            d,
                                                            false,
                                                            DISC_MIN_GAIN,
                                                            0,
                                                        ) {
                                                            bad += 1;
                                                        } else {
                                                            bad = 0;
                                                        }
                                                    }
                                                }
                                                if target_b.controls.handbrake
                                                    != disc_cur_tape[l0 - 1].handbrake
                                                {
                                                    let val = target_b.controls.handbrake;
                                                    let mut bad = 0u8;
                                                    for d in 1..=DISC_REACH.min(l0) {
                                                        if bad >= 2 {
                                                            break;
                                                        }
                                                        let to = l0 - d;
                                                        if d > 1
                                                            && disc_cur_tape[to].handbrake == val
                                                        {
                                                            continue;
                                                        }
                                                        cand_tape.clear();
                                                        cand_tape.extend_from_slice(&disc_cur_tape);
                                                        for slot in &mut cand_tape[to..l0] {
                                                            slot.handbrake = val;
                                                        }
                                                        if try_cand(
                                                            &cand_tape,
                                                            d,
                                                            false,
                                                            DISC_MIN_GAIN,
                                                            to,
                                                        ) {
                                                            bad += 1;
                                                        } else {
                                                            bad = 0;
                                                        }
                                                    }
                                                }
                                            }

                                            if stage1_hb_worthy && hb_pulse.allow_pulse(cur_cost) {
                                                let all_hb_off = disc_cur_tape[..l0]
                                                    .iter()
                                                    .all(|c| !c.handbrake);
                                                let all_hb_on =
                                                    disc_cur_tape[..l0].iter().all(|c| c.handbrake);
                                                if all_hb_off || all_hb_on {
                                                    let want_on = all_hb_off;
                                                    let pulse_min_gain = hb_pulse.pulse_min_gain();
                                                    let step = if l0 > 10 { 2 } else { 1 };
                                                    let mut prev_w = 0usize;
                                                    for width in [1usize, 2, 4, 6, l0] {
                                                        let w = width.min(l0);
                                                        if w == 0 || w == prev_w {
                                                            continue;
                                                        }
                                                        prev_w = w;
                                                        let mut pos = 0usize;
                                                        while pos + w <= l0 {
                                                            cand_tape.clear();
                                                            cand_tape
                                                                .extend_from_slice(&disc_cur_tape);
                                                            for slot in &mut cand_tape[pos..pos + w]
                                                            {
                                                                slot.handbrake = want_on;
                                                            }
                                                            let _ = try_cand(
                                                                &cand_tape,
                                                                w,
                                                                false,
                                                                pulse_min_gain,
                                                                pos,
                                                            );
                                                            pos += step;
                                                        }
                                                    }
                                                }
                                            }

                                            let Some(DiscCandMeta {
                                                cost: new_cost,
                                                end0,
                                                is_boost,
                                                ..
                                            }) = best_cand
                                            else {
                                                break;
                                            };
                                            cur_cost = new_cost;
                                            std::mem::swap(&mut disc_cur_tape, &mut disc_best_tape);
                                            cur_end0 = end0;
                                            boost_changed |= is_boost;
                                            disc_edited = true;
                                            done.switches_moved += 1;
                                        }

                                        if disc_edited {
                                            full_tape[..l0].copy_from_slice(&disc_cur_tape[..l0]);
                                            arena.invalidate_bullet_tape_cache();
                                            base_fast_snaps.clear();
                                            let _ = arena.roll_into_opt_snaps_ckpts(
                                                &snap,
                                                &full_tape[..total],
                                                check_ball,
                                                &mut base_buf,
                                                check_ball.then_some(&mut base_ball_buf),
                                                Some(&mut base_fast_snaps),
                                                [l0, l1],
                                            );
                                            base_used_bullet = arena.last_roll_used_bullet();
                                            base_rolled.clear();
                                            base_rolled.extend_from_slice(&base_buf[..total]);
                                            if check_ball {
                                                base_ball_rolled.clear();
                                                base_ball_rolled
                                                    .extend_from_slice(&base_ball_buf[..total]);
                                            }
                                            base_end0 = base_rolled[l0 - 1];
                                            max_pos = 0.0;
                                            max_vel_tail = 0.0;
                                            max_rot = 0.0;
                                            max_ang = 0.0;
                                            for k in 1..=w_valid {
                                                let tk = updates[i + k];
                                                let idx = tk - a - 1;
                                                let tc = car_at(frames, tk, p).expect("eligible");
                                                let (pe, ve, re, ae) =
                                                    comp_errors(&base_rolled[idx], tc);
                                                max_pos = max_pos.max(pe);
                                                if k >= 2 {
                                                    max_vel_tail = max_vel_tail.max(ve);
                                                }
                                                max_rot = max_rot.max(re);
                                                max_ang = max_ang.max(ae);
                                            }
                                            ball_worthy = !ball_targets.is_empty()
                                                && ball_targets.iter().any(|bt| {
                                                    ball_body_error(
                                                        &base_ball_rolled[bt.idx],
                                                        &bt.body,
                                                    ) > 0.5
                                                });
                                        }
                                    }
                                }
                            }

                            // Stage 2 (in-loop): Continuous multi-interval LM (re-couples immediately after Stage 1).
                            let mut has_cont = false;
                            let base_need_pads = snap.use_pads
                                && (full_tape[..total].iter().any(|c| c.boost)
                                    || snap.car.is_boosting
                                    || snap.car.boost < 100.0);
                            let base_fast_nopads = !base_used_bullet && !base_need_pads;

                            let std_cont_worthy = if pass2 {
                                ball_worthy
                                    || max_pos >= 0.35
                                    || max_vel_tail >= 5.5
                                    || max_rot >= 0.45_f32.to_radians()
                            } else {
                                disc_edited
                                    || ball_worthy
                                    || max_pos >= SKIP_POS_UU
                                    || max_vel_tail >= SKIP_VEL_TAIL_UUS
                                    || max_rot >= SKIP_ROT_RAD
                                    || max_ang >= SKIP_ANG_RADS
                            };
                            let median_polish = !pass2
                                && !std_cont_worthy
                                && base_fast_nopads
                                && !check_ball
                                && (max_pos >= FAST_SKIP_POS_UU
                                    || max_vel_tail >= FAST_SKIP_VEL_TAIL_UUS
                                    || max_rot >= FAST_SKIP_ROT_RAD
                                    || max_ang >= FAST_SKIP_ANG_RADS);
                            let cont_worthy = std_cont_worthy || median_polish;
                            if !cont_worthy && !was_dirty {
                                step_i = (w_valid / 2).max(1);
                            }
                            let high_err = max_pos >= HIGH_ERR_POS
                                || max_rot >= HIGH_ERR_ROT_RAD
                                || ball_worthy;
                            // High-error windows use the full 6-update (64-tick) lookahead; compact polishing
                            // windows truncate to 4 updates (42 ticks); Pass-0 fast-stepper median-polish
                            // windows truncate to 3 updates (`<= 34` ticks).
                            let mut w_lm = if high_err {
                                w_valid
                            } else if median_polish {
                                w_valid.min(FAST_POLISH_UPDATES)
                            } else {
                                w_valid.min(CONT_COMPACT_UPDATES)
                            };
                            if median_polish {
                                while w_lm > 2 && updates[i + w_lm] - a > FAST_POLISH_TICKS {
                                    w_lm -= 1;
                                }
                            } else if !high_err {
                                while w_lm > 2 && updates[i + w_lm] - a > CONT_COMPACT_TICKS {
                                    w_lm -= 1;
                                }
                            }
                            let end_lm = updates[i + w_lm];
                            let total_lm = end_lm - a;
                            let base_tape = &full_tape[..total_lm];
                            let base_rolled_lm = &base_rolled[..total_lm];
                            let base_ball_lm: &[BallState] = if check_ball {
                                &base_ball_rolled[..total_lm]
                            } else {
                                &[]
                            };
                            let orig_tr_lm = if w_lm == w_valid {
                                orig_tr
                            } else {
                                orig_rows_transitions(frames, p, a, end_lm)
                            };
                            let has_touch_lm =
                                check_ball && has_own_ball_contact(frames, p, b + 1, end_lm);
                            ball_targets.retain(|bt| bt.idx < total_lm);

                            if cont_worthy
                                && (!median_polish || total_lm <= FAST_POLISH_TICKS)
                                && ground_transitions(start_gnd, base_rolled_lm) == orig_tr_lm
                            {
                                let w_norm = UPDATE_WEIGHTS[..w_lm]
                                    .iter()
                                    .map(|w| w * w)
                                    .sum::<f32>()
                                    .sqrt()
                                    .max(1e-6);
                                targets.clear();
                                for k in 1..=w_lm {
                                    let tk = updates[i + k];
                                    let idx = tk - a - 1;
                                    let tc = *car_at(frames, tk, p).expect("eligible");
                                    targets.push(WindowTarget {
                                        idx,
                                        car: tc,
                                        pos: Vec3A::from(tc.body.position),
                                        vel: Vec3A::from(tc.body.velocity),
                                        rot: rot_mat(&tc),
                                        ang: Vec3A::from(tc.body.angular_velocity),
                                        flags: car_flags(&tc),
                                        base_boost: base_rolled_lm[idx].boost,
                                        check_boost: false,
                                        weight: UPDATE_WEIGHTS[k - 1] / w_norm,
                                    });
                                }

                                let mut gnd_mask_arr = [false; CONT_MAX_TICKS];
                                for (k, slot) in gnd_mask_arr[..total_lm].iter_mut().enumerate() {
                                    *slot = if k == 0 {
                                        start_gnd
                                    } else {
                                        base_rolled_lm[k - 1].is_on_ground()
                                    };
                                }
                                let gnd_mask = &gnd_mask_arr[..total_lm];
                                let prev_jump_before_a = a
                                    .checked_sub(1)
                                    .and_then(|r| car_at(frames, r, p))
                                    .is_some_and(|c| c.controls.jump);
                                let mut jump_edge_mask_arr = [false; CONT_MAX_TICKS];
                                for (k, slot) in
                                    jump_edge_mask_arr[..total_lm].iter_mut().enumerate()
                                {
                                    let prev_j = if k == 0 {
                                        prev_jump_before_a
                                    } else {
                                        base_tape[k - 1].jump
                                    };
                                    *slot = base_tape[k].jump && !prev_j;
                                }
                                let jump_edge_mask = &jump_edge_mask_arr[..total_lm];
                                let cancel_sign = if start_car.internals.is_flipping
                                    && start_car.internals.flip_relative_torque[1].abs() > 0.01
                                {
                                    start_car.internals.flip_relative_torque[1].signum()
                                } else {
                                    base_rolled_lm[..l0]
                                        .iter()
                                        .find(|s| s.is_flipping && s.flip_rel_torque.y.abs() > 0.01)
                                        .map_or(0.0, |s| s.flip_rel_torque.y.signum())
                                };
                                let end0_gnd = base_end0.is_on_ground();
                                let any_boost = base_tape.iter().any(|c| c.boost);
                                let any_land = gnd_mask.iter().any(|&g| g);
                                let want_air_rot = any_boost
                                    || any_land
                                    || ball_worthy
                                    || max_rot
                                        >= if median_polish {
                                            FAST_SKIP_ROT_RAD
                                        } else {
                                            0.25_f32.to_radians()
                                        }
                                    || max_ang
                                        >= if median_polish {
                                            FAST_SKIP_ANG_RADS
                                        } else {
                                            0.08
                                        };
                                let want_air_throttle = max_pos >= 0.20 || max_vel_tail >= 4.0;
                                let want_ramps = high_err
                                    || (base_fast_nopads
                                        && (max_pos >= FAST_RAMP_POS_UU
                                            || max_rot >= FAST_RAMP_ROT_RAD));
                                let lm_iters =
                                    if (pass2 && max_pos < 1.0 && !ball_worthy) || median_polish {
                                        1
                                    } else if max_pos >= THREE_ITER_POS
                                        || max_rot >= THREE_ITER_ROT_RAD
                                        || ball_worthy
                                    {
                                        3
                                    } else {
                                        2
                                    };
                                let (min_loss_gain, min_err_gain, min_rel_gain) = if median_polish {
                                    (FAST_MIN_LOSS_GAIN, FAST_MIN_ERR_GAIN, FAST_MIN_REL_GAIN)
                                } else {
                                    (MIN_LOSS_GAIN, MIN_ERR_GAIN, MIN_REL_GAIN)
                                };

                                let int0_params = build_params_into(
                                    l0,
                                    l1,
                                    total_lm,
                                    base_tape,
                                    gnd_mask,
                                    jump_edge_mask,
                                    end0_gnd,
                                    cancel_sign,
                                    want_air_rot,
                                    want_air_throttle,
                                    high_err,
                                    want_ramps,
                                    &mut params_buf,
                                );
                                let dim = params_buf.len();

                                if dim > 0
                                    && int0_params > 0
                                    && let Some(base_err) = eval_window_cont(
                                        base_rolled_lm,
                                        &targets,
                                        base_ball_lm,
                                        &ball_targets,
                                        start_gnd,
                                        orig_tr_lm,
                                        &mut res_buf,
                                    )
                                    && base_err > min_err_gain
                                {
                                    let orig_loss = res_buf.iter().map(|x| x * x).sum::<f32>();
                                    if orig_loss > min_loss_gain {
                                        done.windows_optimized += 1;
                                        let res_dim = res_buf.len();
                                        seed_tape.clear();
                                        seed_tape.extend_from_slice(base_tape);
                                        let mut best_err = base_err;
                                        let mut base_loss_0 = orig_loss;
                                        let base_ball_end_err = if has_touch_lm {
                                            ball_body_error(
                                                &base_ball_lm[total_lm - 1],
                                                &frames[end_lm].state.ball.body,
                                            )
                                        } else {
                                            0.0
                                        };
                                        let need_pads_lm = snap.use_pads
                                            && (any_boost
                                                || snap.car.is_boosting
                                                || snap.car.boost < 100.0);

                                        let ball_trial_ok =
                                            |trial_ball: &[BallState],
                                             ball_end: &BallState|
                                             -> bool {
                                                if !check_ball {
                                                    return true;
                                                }
                                                if !ball_untouched_ok(
                                                    &trial_ball[l0 - 1],
                                                    &base_ball_lm[l0 - 1],
                                                ) {
                                                    return false;
                                                }
                                                if has_touch_lm {
                                                    let ce = ball_body_error(
                                                        ball_end,
                                                        &frames[end_lm].state.ball.body,
                                                    );
                                                    ce.is_finite() && ce <= base_ball_end_err + 0.05
                                                } else {
                                                    ball_untouched_ok(
                                                        ball_end,
                                                        &base_ball_lm[total_lm - 1],
                                                    )
                                                }
                                            };

                                        let mut has_seed_rolled = false;
                                        // Optional braking-cliff seed on high-error pure-ground interval 0.
                                        let all_gnd0 = gnd_mask[..l0].iter().all(|&g| g);
                                        if all_gnd0
                                            && high_err
                                            && !base_tape[..l0].iter().all(|c| c.boost)
                                            && (max_pos >= 0.45 || max_vel_tail >= 10.0)
                                        {
                                            let fwd = rot_mat(&start_car).x_axis;
                                            let v_fwd =
                                                Vec3A::from(start_car.body.velocity).dot(fwd);
                                            let dv_fwd = (targets[0].vel - base_end0.phys.vel)
                                                .dot(base_end0.phys.rot_mat.x_axis);
                                            let alt_val = if (v_fwd > 120.0 && dv_fwd < -35.0)
                                                || (v_fwd < -120.0
                                                    && dv_fwd < -35.0
                                                    && base_tape[..l0]
                                                        .iter()
                                                        .any(|c| c.throttle > 0.0))
                                            {
                                                Some(-1.0_f32)
                                            } else if (v_fwd < -120.0 && dv_fwd > 35.0)
                                                || (v_fwd > 120.0
                                                    && dv_fwd > 35.0
                                                    && base_tape[..l0]
                                                        .iter()
                                                        .any(|c| c.throttle < 0.0))
                                            {
                                                Some(1.0_f32)
                                            } else {
                                                None
                                            };
                                            if let Some(alt_val) = alt_val {
                                                for val in [alt_val, 0.0_f32] {
                                                    probe_tape.clear();
                                                    probe_tape.extend_from_slice(base_tape);
                                                    for c in &mut probe_tape[..l0] {
                                                        c.throttle = val;
                                                    }
                                                    let ball_end = arena.roll_into(
                                                        &snap,
                                                        &probe_tape,
                                                        &mut trial_buf,
                                                        check_ball.then_some(&mut trial_ball_buf),
                                                    );
                                                    if ball_trial_ok(&trial_ball_buf, &ball_end)
                                                        && ground_transitions(
                                                            start_gnd,
                                                            &trial_buf[..l0],
                                                        ) == orig_tr0
                                                        && (!strict_wall_gnd
                                                            || ground_seq_matches(
                                                                frames,
                                                                p,
                                                                a,
                                                                &trial_buf[..l0],
                                                            ))
                                                        && pareto_end0_ok(
                                                            &trial_buf[l0 - 1],
                                                            &base_end0,
                                                            &target_b,
                                                            false,
                                                            true,
                                                        )
                                                        && let Some(err) = eval_window_cont(
                                                            &trial_buf,
                                                            &targets,
                                                            &trial_ball_buf,
                                                            &ball_targets,
                                                            start_gnd,
                                                            orig_tr_lm,
                                                            &mut trial_res,
                                                        )
                                                    {
                                                        let l_sq: f32 =
                                                            trial_res.iter().map(|x| x * x).sum();
                                                        if err < best_err - 0.15
                                                            && l_sq < base_loss_0 * 0.90
                                                        {
                                                            best_err = err;
                                                            base_loss_0 = l_sq;
                                                            std::mem::swap(
                                                                &mut res_buf,
                                                                &mut trial_res,
                                                            );
                                                            seed_tape.clear();
                                                            seed_tape
                                                                .extend_from_slice(&probe_tape);
                                                            seed_rolled_buf.clear();
                                                            seed_rolled_buf
                                                                .extend_from_slice(&trial_buf);
                                                            has_seed_rolled = true;
                                                            cont_tape_buf.clear();
                                                            cont_tape_buf
                                                                .extend_from_slice(&probe_tape);
                                                            cont_rolled0_buf.clear();
                                                            cont_rolled0_buf.extend_from_slice(
                                                                &trial_buf[..l0],
                                                            );
                                                            has_cont = true;
                                                            base_fast_snaps.clear();
                                                            arena.invalidate_bullet_ckpts();
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        cur_fast_snaps.copy_prefix_from(&base_fast_snaps, total_lm);
                                        cur_rolled_buf.clear();
                                        if has_seed_rolled {
                                            cur_rolled_buf.extend_from_slice(&seed_rolled_buf);
                                        } else {
                                            cur_rolled_buf.extend_from_slice(base_rolled_lm);
                                        }
                                        let mut u = [0.0f32; MAX_DIM];
                                        let loss_of = |u: &[f32; MAX_DIM], r: &[f32]| -> f32 {
                                            let res_sq: f32 = r.iter().map(|x| x * x).sum();
                                            let pri_sq: f32 = params_buf
                                                .iter()
                                                .enumerate()
                                                .map(|(j, pr)| {
                                                    pr.prior_w * pr.prior_w * u[j] * u[j]
                                                })
                                                .sum();
                                            res_sq + pri_sq
                                        };
                                        let mut cur_loss = loss_of(&u, &res_buf);
                                        let mut best_loss = cur_loss;
                                        cur_tape.clear();
                                        cur_tape.extend_from_slice(&seed_tape);
                                        let mut lambda = 1.0f64;
                                        let mut w0_scale = 1.0f64;
                                        let mut jac_valid = false;
                                        let mut jac_is_broyden = false;
                                        let mut zero_phys_mask = 0u8;
                                        jac_buf.resize(dim * res_dim, 0.0);
                                        let jac = &mut jac_buf[..dim * res_dim];
                                        let r0_end = 12usize.min(res_dim);

                                        let mut iter = 0usize;
                                        while iter < lm_iters {
                                            let prev_w0_scale = w0_scale;
                                            if !jac_valid {
                                                #[derive(Clone, Copy)]
                                                enum FdProbeState {
                                                    Uninit,
                                                    Ready(ProbeMode),
                                                    Exact,
                                                }
                                                let mut fd_probe_state = FdProbeState::Uninit;
                                                zero_phys_mask = 0;
                                                for j in 0..dim {
                                                    let pr = params_buf[j];
                                                    let first_step = pr.first_fd_sign * FD_STEP;
                                                    let mut found_col = false;
                                                    let mut col_nonzero = false;
                                                    for step_try in [first_step, -first_step] {
                                                        let mut up = u;
                                                        up[j] += step_try;
                                                        apply_params_into(
                                                            &seed_tape,
                                                            &params_buf,
                                                            &up,
                                                            gnd_mask,
                                                            jump_edge_mask,
                                                            &mut probe_tape,
                                                        );
                                                        if tapes_equal_quantized(
                                                            &probe_tape,
                                                            &cur_tape,
                                                        ) {
                                                            continue;
                                                        }
                                                        if probe_has_zero_physics_effect(
                                                            &snap.car,
                                                            &cur_rolled_buf,
                                                            &cur_tape,
                                                            &probe_tape,
                                                            pr.lo,
                                                            pr.hi,
                                                        ) {
                                                            break;
                                                        }
                                                        if matches!(
                                                            fd_probe_state,
                                                            FdProbeState::Uninit
                                                        ) {
                                                            let can_try_probe = (median_polish
                                                                || j + 1 < dim)
                                                                && (!need_pads_lm
                                                                    || (cur_fast_snaps.snap_len()
                                                                        < total_lm
                                                                        && total_lm
                                                                            == full_tape.len()));
                                                            if can_try_probe {
                                                                let mode_opt = if median_polish {
                                                                    arena
                                                                        .try_roll_fast_probe_base(
                                                                            &snap,
                                                                            &cur_tape,
                                                                            check_ball,
                                                                            &mut probe_base_rolled,
                                                                            check_ball.then_some(
                                                                                &mut probe_base_ball,
                                                                            ),
                                                                            &mut probe_fast_snaps,
                                                                        )
                                                                        .then_some(ProbeMode::Fast)
                                                                } else {
                                                                    Some(
                                                                        arena.roll_into_probe_base(
                                                                            &snap,
                                                                            &cur_tape,
                                                                            check_ball,
                                                                            &mut probe_base_rolled,
                                                                            check_ball.then_some(
                                                                                &mut probe_base_ball,
                                                                            ),
                                                                            &mut probe_fast_snaps,
                                                                            [l0, l1],
                                                                        ),
                                                                    )
                                                                };
                                                                if let Some(mode) = mode_opt
                                                                    && eval_window_cont(
                                                                        &probe_base_rolled,
                                                                        &targets,
                                                                        &probe_base_ball,
                                                                        &ball_targets,
                                                                        start_gnd,
                                                                        orig_tr_lm,
                                                                        &mut probe_res_buf,
                                                                    )
                                                                    .is_some()
                                                                {
                                                                    fd_probe_state =
                                                                        FdProbeState::Ready(mode);
                                                                } else {
                                                                    fd_probe_state =
                                                                        FdProbeState::Exact;
                                                                }
                                                            } else {
                                                                fd_probe_state =
                                                                    FdProbeState::Exact;
                                                            }
                                                        }
                                                        let mut used_probe_res = false;
                                                        let fd_completed = match fd_probe_state {
                                                            FdProbeState::Ready(
                                                                ProbeMode::Fast,
                                                            ) => {
                                                                let probe_l0_guard =
                                                                |_: &[CarState],
                                                                 ball0: Option<&BallState>| {
                                                                    ball0.is_some_and(|bs| {
                                                                        ball_untouched_ok(
                                                                            bs,
                                                                            &probe_base_ball
                                                                                [l0 - 1],
                                                                        )
                                                                    })
                                                                };
                                                                let p_res = if pr.lo > 0
                                                                    && probe_fast_snaps.snap_len()
                                                                        >= probe_tape.len()
                                                                {
                                                                    arena
                                                                    .try_roll_prefix_guarded::<true, _>(
                                                                        &snap,
                                                                        &probe_base_rolled,
                                                                        &probe_fast_snaps,
                                                                        &probe_tape,
                                                                        pr.lo,
                                                                        &mut trial_buf,
                                                                        check_ball.then_some(
                                                                            &mut trial_ball_buf,
                                                                        ),
                                                                        check_ball.then_some(l0),
                                                                        probe_l0_guard,
                                                                    )
                                                                    .0
                                                                } else {
                                                                    arena
                                                                        .try_roll_fast_probe_from_0(
                                                                            &snap,
                                                                            &probe_tape,
                                                                            check_ball,
                                                                            &mut trial_buf,
                                                                            check_ball.then_some(
                                                                                &mut trial_ball_buf,
                                                                            ),
                                                                            check_ball
                                                                                .then_some(l0),
                                                                            probe_l0_guard,
                                                                        )
                                                                };
                                                                match p_res {
                                                                    PrefixRoll::Completed => {
                                                                        used_probe_res = true;
                                                                        true
                                                                    }
                                                                    PrefixRoll::AbortedAtGuard => {
                                                                        false
                                                                    }
                                                                    PrefixRoll::Fallback => {
                                                                        let exact_l0_guard =
                                                                        |_: &[CarState],
                                                                         ball0: Option<
                                                                            &BallState,
                                                                        >| {
                                                                            ball0.is_some_and(
                                                                                |bs| {
                                                                                    ball_untouched_ok(
                                                                                        bs,
                                                                                        &base_ball_lm
                                                                                            [l0 - 1],
                                                                                    )
                                                                                },
                                                                            )
                                                                        };
                                                                        let e_res = if pr.lo > 0
                                                                            && cur_fast_snaps
                                                                                .snap_len()
                                                                                >= probe_tape.len()
                                                                        {
                                                                            arena
                                                                            .try_roll_prefix_guarded::<false, _>(
                                                                                &snap,
                                                                                &cur_rolled_buf,
                                                                                &cur_fast_snaps,
                                                                                &probe_tape,
                                                                                pr.lo,
                                                                                &mut trial_buf,
                                                                                check_ball.then_some(
                                                                                    &mut trial_ball_buf,
                                                                                ),
                                                                                check_ball
                                                                                    .then_some(l0),
                                                                                exact_l0_guard,
                                                                            )
                                                                            .0
                                                                        } else {
                                                                            PrefixRoll::Fallback
                                                                        };
                                                                        match e_res {
                                                                        PrefixRoll::Completed => {
                                                                            true
                                                                        }
                                                                        PrefixRoll::AbortedAtGuard => {
                                                                            false
                                                                        }
                                                                        PrefixRoll::Fallback => {
                                                                            if median_polish {
                                                                                arena
                                                                                    .try_roll_fast_exact_guarded(
                                                                                        &snap,
                                                                                        &probe_tape,
                                                                                        check_ball,
                                                                                        &mut trial_buf,
                                                                                        check_ball.then_some(
                                                                                            &mut trial_ball_buf,
                                                                                        ),
                                                                                        None,
                                                                                        check_ball.then_some(l0),
                                                                                        exact_l0_guard,
                                                                                    )
                                                                                    .1
                                                                            } else {
                                                                                arena
                                                                                    .roll_into_guarded(
                                                                                        &snap,
                                                                                        &probe_tape,
                                                                                        check_ball,
                                                                                        &mut trial_buf,
                                                                                        check_ball.then_some(
                                                                                            &mut trial_ball_buf,
                                                                                        ),
                                                                                        None,
                                                                                        check_ball
                                                                                            .then_some(
                                                                                                l0,
                                                                                            ),
                                                                                        exact_l0_guard,
                                                                                    )
                                                                                    .2
                                                                            }
                                                                        }
                                                                    }
                                                                    }
                                                                }
                                                            }
                                                            FdProbeState::Ready(
                                                                ProbeMode::Bullet,
                                                            ) => {
                                                                used_probe_res = true;
                                                                let probe_l0_guard =
                                                                |_: &[CarState],
                                                                 ball0: Option<&BallState>| {
                                                                    ball0.is_some_and(|bs| {
                                                                        ball_untouched_ok(
                                                                            bs,
                                                                            &probe_base_ball
                                                                                [l0 - 1],
                                                                        )
                                                                    })
                                                                };
                                                                let ck_res = if pr.lo > 0 {
                                                                    arena
                                                                    .try_roll_bullet_ckpt_guarded::<true, _>(
                                                                        &snap,
                                                                        &probe_base_rolled,
                                                                        check_ball.then_some(
                                                                            probe_base_ball
                                                                                .as_slice(),
                                                                        ),
                                                                        &probe_tape,
                                                                        pr.lo,
                                                                        check_ball,
                                                                        &mut trial_buf,
                                                                        check_ball.then_some(
                                                                            &mut trial_ball_buf,
                                                                        ),
                                                                        check_ball.then_some(l0),
                                                                        probe_l0_guard,
                                                                    )
                                                                    .0
                                                                } else {
                                                                    PrefixRoll::Fallback
                                                                };
                                                                match ck_res {
                                                                PrefixRoll::Completed => true,
                                                                PrefixRoll::AbortedAtGuard => false,
                                                                PrefixRoll::Fallback => {
                                                                    arena
                                                                        .roll_bullet_only_guarded::<true, _>(
                                                                            &snap,
                                                                            &probe_tape,
                                                                            check_ball,
                                                                            &mut trial_buf,
                                                                            check_ball.then_some(
                                                                                &mut trial_ball_buf,
                                                                            ),
                                                                            check_ball
                                                                                .then_some(l0),
                                                                            probe_l0_guard,
                                                                        )
                                                                        .1
                                                                }
                                                            }
                                                            }
                                                            FdProbeState::Exact
                                                            | FdProbeState::Uninit => {
                                                                let fd_l0_guard =
                                                                |_: &[CarState],
                                                                 ball0: Option<&BallState>| {
                                                                    ball0.is_some_and(|bs| {
                                                                        ball_untouched_ok(
                                                                            bs,
                                                                            &base_ball_lm[l0 - 1],
                                                                        )
                                                                    })
                                                                };
                                                                let mut prefix_res = if pr.lo > 0
                                                                    && cur_fast_snaps.snap_len()
                                                                        >= probe_tape.len()
                                                                {
                                                                    arena
                                                                        .try_roll_prefix_guarded::<false, _>(
                                                                            &snap,
                                                                            &cur_rolled_buf,
                                                                            &cur_fast_snaps,
                                                                            &probe_tape,
                                                                            pr.lo,
                                                                            &mut trial_buf,
                                                                            check_ball.then_some(
                                                                                &mut trial_ball_buf,
                                                                            ),
                                                                            check_ball
                                                                                .then_some(l0),
                                                                            fd_l0_guard,
                                                                        )
                                                                        .0
                                                                } else {
                                                                    PrefixRoll::Fallback
                                                                };
                                                                if prefix_res
                                                                    == PrefixRoll::Fallback
                                                                    && pr.lo > 0
                                                                {
                                                                    prefix_res = arena
                                                                    .try_roll_bullet_ckpt_guarded::<false, _>(
                                                                        &snap,
                                                                        &cur_rolled_buf,
                                                                        check_ball.then_some(
                                                                            base_ball_lm,
                                                                        ),
                                                                        &probe_tape,
                                                                        pr.lo,
                                                                        check_ball,
                                                                        &mut trial_buf,
                                                                        check_ball.then_some(
                                                                            &mut trial_ball_buf,
                                                                        ),
                                                                        check_ball.then_some(l0),
                                                                        fd_l0_guard,
                                                                    )
                                                                    .0;
                                                                }
                                                                match prefix_res {
                                                                    PrefixRoll::Completed => true,
                                                                    PrefixRoll::AbortedAtGuard => {
                                                                        false
                                                                    }
                                                                    PrefixRoll::Fallback => {
                                                                        if median_polish {
                                                                            arena
                                                                                .try_roll_fast_exact_guarded(
                                                                                    &snap,
                                                                                    &probe_tape,
                                                                                    check_ball,
                                                                                    &mut trial_buf,
                                                                                    check_ball.then_some(
                                                                                        &mut trial_ball_buf,
                                                                                    ),
                                                                                    None,
                                                                                    check_ball.then_some(l0),
                                                                                    fd_l0_guard,
                                                                                )
                                                                                .1
                                                                        } else {
                                                                            arena
                                                                                .roll_into_guarded(
                                                                                    &snap,
                                                                                    &probe_tape,
                                                                                    check_ball,
                                                                                    &mut trial_buf,
                                                                                    check_ball.then_some(
                                                                                        &mut trial_ball_buf,
                                                                                    ),
                                                                                    None,
                                                                                    check_ball
                                                                                        .then_some(l0),
                                                                                    fd_l0_guard,
                                                                                )
                                                                                .2
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        };
                                                        if !fd_completed {
                                                            continue;
                                                        }
                                                        let ref_ball = if used_probe_res {
                                                            probe_base_ball.as_slice()
                                                        } else {
                                                            base_ball_lm
                                                        };
                                                        let fd_ball_ok = !check_ball
                                                            || ball_untouched_ok(
                                                                &trial_ball_buf[l0 - 1],
                                                                &ref_ball[l0 - 1],
                                                            );
                                                        let ref_res = if used_probe_res {
                                                            probe_res_buf.as_slice()
                                                        } else {
                                                            res_buf.as_slice()
                                                        };
                                                        if fd_ball_ok
                                                            && eval_window_cont(
                                                                &trial_buf,
                                                                &targets,
                                                                &trial_ball_buf,
                                                                &ball_targets,
                                                                start_gnd,
                                                                orig_tr_lm,
                                                                &mut trial_res,
                                                            )
                                                            .is_some()
                                                        {
                                                            let col = &mut jac
                                                                [j * res_dim..(j + 1) * res_dim];
                                                            let inv_step = 1.0 / step_try;
                                                            for k in 0..res_dim {
                                                                let v = (trial_res[k] - ref_res[k])
                                                                    * inv_step;
                                                                col[k] = v;
                                                                col_nonzero |= v != 0.0;
                                                            }
                                                            found_col = true;
                                                            break;
                                                        }
                                                    }
                                                    if !found_col {
                                                        jac[j * res_dim..(j + 1) * res_dim]
                                                            .fill(0.0);
                                                    }
                                                    if !col_nonzero {
                                                        zero_phys_mask |= 1u8 << j;
                                                    }
                                                }
                                                jac_valid = true;
                                                jac_is_broyden = false;
                                            }

                                            let mut accepted = false;
                                            let mut accepted_converged = false;
                                            let mut negligible_grad = false;
                                            let need_trial_snaps = iter + 1 < lm_iters;
                                            // Zero-cost Pareto-projected normal-equations solve: if `w0_scale` violates
                                            // `pareto_end0_ok` at `b`, escalate weight on `targets[0]` (first 12 residual rows)
                                            // using the already-computed `jac` (no extra FD rolls) to project into the `k=1` cone.
                                            let max_proj = if high_err { 3 } else { 2 };
                                            for proj_try in 0..max_proj {
                                                let w0_sq = w0_scale * w0_scale;
                                                let mut h = [[0.0f64; MAX_DIM]; MAX_DIM];
                                                let mut g = [0.0f64; MAX_DIM];
                                                for r_i in 0..dim {
                                                    let pw2 =
                                                        f64::from(params_buf[r_i].prior_w).powi(2);
                                                    let mut gi = pw2 * f64::from(u[r_i]);
                                                    let col_i =
                                                        &jac[r_i * res_dim..(r_i + 1) * res_dim];
                                                    for k in 0..res_dim {
                                                        let wk =
                                                            if k < r0_end { w0_sq } else { 1.0 };
                                                        gi += wk
                                                            * f64::from(col_i[k])
                                                            * f64::from(res_buf[k]);
                                                    }
                                                    g[r_i] = -gi;
                                                    for c_j in r_i..dim {
                                                        let mut hij = if r_i == c_j {
                                                            pw2 + lambda
                                                        } else {
                                                            0.0
                                                        };
                                                        let col_j = &jac
                                                            [c_j * res_dim..(c_j + 1) * res_dim];
                                                        for k in 0..res_dim {
                                                            let wk = if k < r0_end {
                                                                w0_sq
                                                            } else {
                                                                1.0
                                                            };
                                                            hij += wk
                                                                * f64::from(col_i[k])
                                                                * f64::from(col_j[k]);
                                                        }
                                                        h[r_i][c_j] = hij;
                                                        h[c_j][r_i] = hij;
                                                    }
                                                }
                                                let Some(delta) = solve_small(h, g, dim) else {
                                                    break;
                                                };
                                                let step_sq: f64 =
                                                    delta[..dim].iter().map(|x| x * x).sum();
                                                if !step_sq.is_finite() || step_sq < 1e-6 {
                                                    break;
                                                }
                                                if proj_try == 0
                                                    && w0_scale <= 1.0
                                                    && !jac_is_broyden
                                                {
                                                    let g_dot_delta: f64 =
                                                        (0..dim).map(|j| g[j] * delta[j]).sum();
                                                    if !g_dot_delta.is_finite()
                                                        || 0.5 * g_dot_delta
                                                            < 0.25 * f64::from(min_loss_gain)
                                                    {
                                                        negligible_grad = true;
                                                        break;
                                                    }
                                                }
                                                let mut pareto_failed = false;
                                                let last_proj =
                                                    proj_try + 1 >= max_proj || w0_scale >= 15.0;
                                                let alphas: &[f32] = if high_err {
                                                    if last_proj {
                                                        &[1.0, 0.5, 0.25]
                                                    } else {
                                                        &[1.0, 0.5]
                                                    }
                                                } else if last_proj {
                                                    &[1.0, 0.5]
                                                } else {
                                                    &[1.0]
                                                };
                                                for &alpha in alphas {
                                                    let mut u_new = u;
                                                    for j in 0..dim {
                                                        u_new[j] = (u[j] + alpha * delta[j] as f32)
                                                            .clamp(-2.0, 2.0);
                                                    }
                                                    apply_params_into(
                                                        &seed_tape,
                                                        &params_buf,
                                                        &u_new,
                                                        gnd_mask,
                                                        jump_edge_mask,
                                                        &mut probe_tape,
                                                    );
                                                    if tapes_equal_quantized(&probe_tape, &cur_tape)
                                                    {
                                                        break;
                                                    }
                                                    let mut l0_pareto_failed = false;
                                                    let trial_guard =
                                                        |car0: &[CarState],
                                                         ball0: Option<&BallState>| {
                                                            if !pareto_end0_ok(
                                                                &car0[l0 - 1],
                                                                &base_end0,
                                                                &target_b,
                                                                false,
                                                                true,
                                                            ) {
                                                                l0_pareto_failed = true;
                                                                return false;
                                                            }
                                                            (!check_ball
                                                                || ball0.is_some_and(|bs| {
                                                                    ball_untouched_ok(
                                                                        bs,
                                                                        &base_ball_lm[l0 - 1],
                                                                    )
                                                                }))
                                                                && ground_transitions(
                                                                    start_gnd, car0,
                                                                ) == orig_tr0
                                                                && (!strict_wall_gnd
                                                                    || ground_seq_matches(
                                                                        frames, p, a, car0,
                                                                    ))
                                                        };
                                                    let (ball_end, completed) = if median_polish {
                                                        arena.try_roll_fast_exact_guarded(
                                                            &snap,
                                                            &probe_tape,
                                                            check_ball,
                                                            &mut trial_buf,
                                                            check_ball
                                                                .then_some(&mut trial_ball_buf),
                                                            need_trial_snaps
                                                                .then_some(&mut trial_fast_snaps),
                                                            Some(l0),
                                                            trial_guard,
                                                        )
                                                    } else {
                                                        let (be, _, ok) = arena.roll_into_guarded(
                                                            &snap,
                                                            &probe_tape,
                                                            check_ball,
                                                            &mut trial_buf,
                                                            check_ball
                                                                .then_some(&mut trial_ball_buf),
                                                            need_trial_snaps
                                                                .then_some(&mut trial_fast_snaps),
                                                            Some(l0),
                                                            trial_guard,
                                                        );
                                                        (be, ok)
                                                    };
                                                    if !completed {
                                                        if l0_pareto_failed {
                                                            pareto_failed = true;
                                                            if !last_proj {
                                                                break;
                                                            }
                                                        }
                                                        continue;
                                                    }
                                                    let pareto_ok = pareto_end0_ok(
                                                        &trial_buf[l0 - 1],
                                                        &base_end0,
                                                        &target_b,
                                                        false,
                                                        true,
                                                    );
                                                    if !pareto_ok {
                                                        pareto_failed = true;
                                                        if !last_proj {
                                                            break;
                                                        }
                                                        continue;
                                                    }
                                                    if ball_trial_ok(&trial_ball_buf, &ball_end)
                                                        && ground_transitions(
                                                            start_gnd,
                                                            &trial_buf[..l0],
                                                        ) == orig_tr0
                                                        && (!strict_wall_gnd
                                                            || ground_seq_matches(
                                                                frames,
                                                                p,
                                                                a,
                                                                &trial_buf[..l0],
                                                            ))
                                                        && let Some(new_err) = eval_window_cont(
                                                            &trial_buf,
                                                            &targets,
                                                            &trial_ball_buf,
                                                            &ball_targets,
                                                            start_gnd,
                                                            orig_tr_lm,
                                                            &mut trial_res,
                                                        )
                                                    {
                                                        let new_loss = loss_of(&u_new, &trial_res);
                                                        if new_loss.is_finite()
                                                            && new_loss < cur_loss
                                                        {
                                                            let mut s = [0.0f32; MAX_DIM];
                                                            for j in 0..dim {
                                                                s[j] = u_new[j] - u[j];
                                                            }
                                                            let actual_red = f64::from(cur_loss)
                                                                - f64::from(new_loss);
                                                            let converged = actual_red
                                                                < 0.10 * f64::from(cur_loss);
                                                            if iter + 1 < lm_iters && !converged {
                                                                let pred_red =
                                                                    lm_predicted_reduction(
                                                                        jac,
                                                                        dim,
                                                                        res_dim,
                                                                        &params_buf,
                                                                        &u,
                                                                        &s,
                                                                        &res_buf,
                                                                    );
                                                                let rho = if pred_red > 1e-9 {
                                                                    actual_red / pred_red
                                                                } else {
                                                                    0.0
                                                                };
                                                                let keep_broyden = rho > 0.25
                                                                    || actual_red
                                                                        >= 0.15
                                                                            * f64::from(cur_loss);
                                                                if keep_broyden
                                                                    && let Some(step_mask) =
                                                                        broyden_step_zero_mask(
                                                                            &seed_tape,
                                                                            &cur_tape,
                                                                            &probe_tape,
                                                                            &params_buf,
                                                                            &u,
                                                                            &u_new,
                                                                            gnd_mask,
                                                                            jump_edge_mask,
                                                                            &snap.car,
                                                                            &trial_buf,
                                                                            zero_phys_mask,
                                                                            &mut broyden_scratch,
                                                                        )
                                                                    && broyden_rank1_update(
                                                                        jac,
                                                                        dim,
                                                                        res_dim,
                                                                        &s[..dim],
                                                                        step_mask,
                                                                        &res_buf,
                                                                        &trial_res,
                                                                    )
                                                                {
                                                                    jac_valid = true;
                                                                    jac_is_broyden = true;
                                                                } else {
                                                                    jac_valid = false;
                                                                    jac_is_broyden = false;
                                                                }
                                                            } else {
                                                                jac_valid = false;
                                                                jac_is_broyden = false;
                                                            }
                                                            u = u_new;
                                                            std::mem::swap(
                                                                &mut res_buf,
                                                                &mut trial_res,
                                                            );
                                                            cur_loss = new_loss;
                                                            std::mem::swap(
                                                                &mut cur_tape,
                                                                &mut probe_tape,
                                                            );
                                                            if need_trial_snaps {
                                                                std::mem::swap(
                                                                    &mut cur_fast_snaps,
                                                                    &mut trial_fast_snaps,
                                                                );
                                                            } else {
                                                                cur_fast_snaps.clear();
                                                            }
                                                            arena.invalidate_bullet_ckpts();
                                                            cur_rolled_buf.clear();
                                                            cur_rolled_buf
                                                                .extend_from_slice(&trial_buf);
                                                            if cur_loss < best_loss
                                                                && new_err < best_err
                                                            {
                                                                best_loss = cur_loss;
                                                                best_err = new_err;
                                                                cont_tape_buf.clear();
                                                                cont_tape_buf
                                                                    .extend_from_slice(&cur_tape);
                                                                cont_rolled0_buf.clear();
                                                                cont_rolled0_buf.extend_from_slice(
                                                                    &trial_buf[..l0],
                                                                );
                                                                has_cont = true;
                                                            }
                                                            lambda = (lambda * 0.5).max(1e-3);
                                                            accepted = true;
                                                            accepted_converged = converged;
                                                            break;
                                                        }
                                                    }
                                                }
                                                if accepted {
                                                    break;
                                                }
                                                if pareto_failed && w0_scale < 15.0 {
                                                    w0_scale = if high_err {
                                                        (w0_scale * 4.0).min(16.0)
                                                    } else {
                                                        6.0
                                                    };
                                                    continue;
                                                }
                                                break;
                                            }
                                            if accepted {
                                                if accepted_converged {
                                                    break;
                                                }
                                                iter += 1;
                                            } else if negligible_grad {
                                                break;
                                            } else if jac_is_broyden {
                                                // 0 FD refresh refunds: rebuild FD only if another iteration remains.
                                                jac_valid = false;
                                                jac_is_broyden = false;
                                                w0_scale = prev_w0_scale;
                                                iter += 1;
                                            } else {
                                                lambda *= 4.0;
                                                if lambda > 1e4 {
                                                    break;
                                                }
                                                iter += 1;
                                            }
                                        }

                                        let rel_gain = (base_err - best_err) / base_err.max(1e-4);
                                        if !(best_err < base_err - min_err_gain
                                            && rel_gain >= min_rel_gain
                                            && best_loss < orig_loss - min_loss_gain)
                                        {
                                            has_cont = false;
                                        }
                                    }
                                }
                            }

                            // Commit interval 0 `[a, b)` if either Stage 1 (discrete) or Stage 2 (continuous)
                            // materially changed the trajectory on `[a, b)`.
                            let commit_src: Option<(&[Controls], &[CarState])> = if has_cont {
                                if cont_tape_buf[..l0] != full_tape[..l0]
                                    && interval_moved(
                                        &cont_rolled0_buf[..l0],
                                        &base_rolled[..l0],
                                        &cont_tape_buf[..l0],
                                    )
                                {
                                    done.intervals_edited += 1;
                                    Some((&cont_tape_buf[..total_lm], &cont_rolled0_buf[..l0]))
                                } else if disc_edited {
                                    Some((&full_tape[..total_lm], &base_rolled[..l0]))
                                } else {
                                    None
                                }
                            } else if disc_edited {
                                Some((&full_tape[..total_lm], &base_rolled[..l0]))
                            } else {
                                None
                            };

                            if let Some((ft, fr)) = commit_src {
                                let mid_boost_ok = boost_changed
                                    || (0..l0).all(|k| {
                                        (fr[k].boost - base_rolled[k].boost).abs()
                                            <= PARETO_BOOST_STRICT
                                    });
                                if mid_boost_ok {
                                    let new_end0 = &fr[l0 - 1];
                                    let shifted = internals_shifted(&target_b, new_end0);
                                    let write_b_int = next_elig
                                        || arena.post_boundary_internals_ok(frames, b, p, new_end0);
                                    for (step, controls) in ft.iter().take(l0).enumerate() {
                                        if let Some(Some(car)) =
                                            frames[a + step].state.cars.get_mut(p)
                                        {
                                            car.controls = *controls;
                                        }
                                        if let Some(Some(car)) =
                                            frames[a + step + 1].state.cars.get_mut(p)
                                        {
                                            car.previous_controls = *controls;
                                        }
                                    }
                                    let write_mid_boost =
                                        boost_changed && no_boost_pickup(frames, p, a, b);
                                    write_interval_rows(
                                        frames,
                                        p,
                                        a,
                                        b,
                                        fr,
                                        &target_b,
                                        write_b_int,
                                        write_mid_boost,
                                    );
                                    if shifted && write_b_int {
                                        dirty_at = Some(b);
                                    }
                                    if pass2 {
                                        pass2_traj_car_edited[p][a..=b].fill(true);
                                        pass2_any_edited[a..=b].fill(true);
                                    } else {
                                        pass0_ctrl_edited[p][a..b].fill(true);
                                    }
                                    edited_this = true;

                                    // Overlapping block commit (`stride = 2`): when `w_lm >= 3` and interval 1
                                    // `[b, c)` was also optimized jointly, commit interval 1 if it passes its own
                                    // truth-anchored `SAME` + Pareto + ball + boundary guards.
                                    if w_lm >= 3
                                        && ft[l0..l1] != full_tape[l0..l1]
                                        && let c = updates[i + 2]
                                        && !has_own_ball_contact(frames, p, b, c)
                                        && let Some(&target_c) = car_at(frames, c, p)
                                        && let Some(snap_b) = arena.snap_from_frame(frames, b, c, p)
                                    {
                                        arena.begin_window();
                                        let len1 = c - b;
                                        let check_b1 =
                                            min_ball_dist(frames, p, b, c) < BALL_GUARD_DIST;
                                        let (orig_ball1, orig1_ok) = if median_polish {
                                            arena.try_roll_fast_exact_guarded(
                                                &snap_b,
                                                &full_tape[l0..l1],
                                                check_b1,
                                                &mut base_buf,
                                                None,
                                                None,
                                                None,
                                                |_, _| true,
                                            )
                                        } else {
                                            (
                                                arena
                                                    .roll_into_opt(
                                                        &snap_b,
                                                        &full_tape[l0..l1],
                                                        check_b1,
                                                        &mut base_buf,
                                                        None,
                                                    )
                                                    .0,
                                                true,
                                            )
                                        };
                                        if orig1_ok
                                            && interval_same_ok(frames, p, c, &base_buf[..len1])
                                        {
                                            let orig_end1 = base_buf[len1 - 1];
                                            let (new_ball1, new1_ok) = if median_polish {
                                                arena.try_roll_fast_exact_guarded(
                                                    &snap_b,
                                                    &ft[l0..l1],
                                                    check_b1,
                                                    &mut trial_buf,
                                                    None,
                                                    None,
                                                    None,
                                                    |_, _| true,
                                                )
                                            } else {
                                                (
                                                    arena
                                                        .roll_into_opt(
                                                            &snap_b,
                                                            &ft[l0..l1],
                                                            check_b1,
                                                            &mut trial_buf,
                                                            None,
                                                        )
                                                        .0,
                                                    true,
                                                )
                                            };
                                            if new1_ok {
                                                let new_end1 = trial_buf[len1 - 1];
                                                let start1_gnd = snap_b.car.is_on_ground();
                                                let orig_tr1 =
                                                    orig_rows_transitions(frames, p, b, c);
                                                let strict_wall_1 = orig_tr1.0 > 0
                                                    && target_b.body.position[2] > 150.0
                                                    && !ft[l0..l1].iter().any(|x| x.jump);
                                                let mid_boost1_ok = (0..len1).all(|k| {
                                                    (trial_buf[k].boost - base_buf[k].boost).abs()
                                                        <= PARETO_BOOST_STRICT
                                                });
                                                let next_elig_1 = i + 2 < n_int && eligible[i + 2];
                                                let shifted_1 =
                                                    internals_shifted(&target_c, &new_end1);
                                                if interval_moved(
                                                    &trial_buf[..len1],
                                                    &base_buf[..len1],
                                                    &ft[l0..l1],
                                                ) && flags(&new_end1) == car_flags(&target_c)
                                                    && flip_dir_ok(&new_end1, &target_c)
                                                    && ground_transitions(
                                                        start1_gnd,
                                                        &trial_buf[..len1],
                                                    ) == orig_tr1
                                                    && (!strict_wall_1
                                                        || ground_seq_matches(
                                                            frames,
                                                            p,
                                                            b,
                                                            &trial_buf[..len1],
                                                        ))
                                                    && mid_boost1_ok
                                                    && (!check_b1
                                                        || ball_untouched_ok(
                                                            &new_ball1,
                                                            &orig_ball1,
                                                        ))
                                                    && pareto_end0_ok(
                                                        &new_end1, &orig_end1, &target_c, false,
                                                        true,
                                                    )
                                                {
                                                    let write_c_int = next_elig_1
                                                        || arena.post_boundary_internals_ok(
                                                            frames, c, p, &new_end1,
                                                        );
                                                    for (step, controls) in
                                                        ft[l0..l1].iter().enumerate()
                                                    {
                                                        if let Some(Some(car)) =
                                                            frames[b + step].state.cars.get_mut(p)
                                                        {
                                                            car.controls = *controls;
                                                        }
                                                        if let Some(Some(car)) = frames
                                                            [b + step + 1]
                                                            .state
                                                            .cars
                                                            .get_mut(p)
                                                        {
                                                            car.previous_controls = *controls;
                                                        }
                                                    }
                                                    write_interval_rows(
                                                        frames,
                                                        p,
                                                        b,
                                                        c,
                                                        &trial_buf[..len1],
                                                        &target_c,
                                                        write_c_int,
                                                        false,
                                                    );
                                                    dirty_at = if shifted_1 && write_c_int {
                                                        Some(c)
                                                    } else {
                                                        None
                                                    };
                                                    if pass2 {
                                                        pass2_traj_car_edited[p][b..=c].fill(true);
                                                        pass2_any_edited[b..=c].fill(true);
                                                    } else {
                                                        pass0_ctrl_edited[p][b..c].fill(true);
                                                    }
                                                    done.intervals_edited += 1;
                                                    step_i = 2;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        arena.end_window();
                    }
                }

                if was_dirty
                    && !edited_this
                    && let Some(still_dirty) = propagate_interval(
                        frames,
                        arena,
                        p,
                        a,
                        b,
                        next_elig,
                        &mut probe_tape,
                        &mut trial_buf,
                    )
                {
                    done.internals_propagated += 1;
                    if pass2 {
                        pass2_traj_car_edited[p][a..=b].fill(true);
                        pass2_any_edited[a..=b].fill(true);
                    }
                    if still_dirty {
                        dirty_at = Some(b);
                    }
                }
                i += step_i;
            }
        }

        if let Some(sa) = scene_arena.as_mut() {
            crate::scene_traj::refine_scene_trajectories(
                sa,
                frames,
                pass2,
                &all_updates,
                &pass2_traj_car_edited,
                &mut scene_car_edited,
                &mut scene_ball_edited,
                &mut pass2_any_edited,
                &mut done,
            );
        }
    }

    done
}

#[cfg(test)]
mod tests {
    use rocketsim::BoostPadState;

    use super::*;

    #[test]
    fn huber_scale_is_identity_below_knee_and_linearizes_outliers() {
        assert_eq!(huber_scale(0.0, HUBER_KNEE), 1.0);
        assert_eq!(huber_scale(10.0, HUBER_KNEE), 1.0);
        assert_eq!(huber_scale(HUBER_KNEE, HUBER_KNEE), 1.0);
        let norm = 100.0f32;
        let s = huber_scale(norm, HUBER_KNEE);
        let eff_sq = (s * norm).powi(2);
        let expected = HUBER_KNEE * (2.0 * norm - HUBER_KNEE);
        assert!((eff_sq - expected).abs() < 1e-3);
    }

    #[test]
    fn solve_small_solves_spd_and_rejects_singular() {
        let mut a = [[0.0f64; MAX_DIM]; MAX_DIM];
        a[0][0] = 5.0;
        a[0][1] = 2.0;
        a[1][0] = 2.0;
        a[1][1] = 4.0;
        let mut b = [0.0f64; MAX_DIM];
        b[0] = 9.0;
        b[1] = 8.0;
        let x = solve_small(a, b, 2).expect("nonsingular");
        assert!((x[0] - 1.25).abs() < 1e-9);
        assert!((x[1] - 1.375).abs() < 1e-9);

        let singular = [[0.0f64; MAX_DIM]; MAX_DIM];
        assert!(solve_small(singular, b, 2).is_none());
    }

    #[test]
    fn apply_params_respects_masks_clamps_and_protects_jump_edges() {
        let mut base = vec![Controls::default(); 6];
        base[0].throttle = 0.8;
        base[3].jump = true;
        base[3].pitch = -1.0;
        let gnd_mask = [true, true, false, false, false, false];
        let jump_edge_mask = [false, false, false, true, false, false];
        let params = vec![
            Param {
                kind: ParamKind::Throttle,
                lo: 0,
                hi: 6,
                prior_w: 0.3,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Pitch,
                lo: 0,
                hi: 6,
                prior_w: 0.3,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Roll,
                lo: 0,
                hi: 6,
                prior_w: 0.5,
                first_fd_sign: 1.0,
                cap_roll_no_tag: true,
            },
        ];
        let mut u = [0.0f32; MAX_DIM];
        u[0] = 0.5;
        u[1] = 0.4;
        u[2] = 0.6;
        let out = apply_params(&base, &params, &u, &gnd_mask, &jump_edge_mask);
        assert!((out[0].throttle - 1.0).abs() < 1e-6);
        assert!((out[1].throttle - 0.5).abs() < 1e-6);
        assert_eq!(out[2].throttle, 0.0);
        assert_eq!(out[0].pitch, 0.0);
        assert!((out[2].pitch - 0.4).abs() < 1e-6);
        assert_eq!(out[3].pitch, -1.0);
        assert!((out[4].pitch - 0.4).abs() < 1e-6);
        // Zero-roll span stays capped below air_roll's 0.30 threshold.
        assert!((out[2].roll - 0.28).abs() < 1e-6);
    }

    #[test]
    fn reusable_roll_into_is_bit_exact_across_repeated_calls() {
        let mut config = ArenaConfig::new(GameMode::TheVoid);
        config.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(config);
        arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        let mut cfg_np = ArenaConfig::new(GameMode::TheVoid);
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        let ball_arena = make_ball_arena(
            cfg_np.clone(),
            rocketsim::Team::Blue,
            Hitbox::Octane.config(),
        );
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        arena_nopads.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        let mut traj = TrajArena {
            arena: Some(arena),
            arena_nopads,
            ball_arena: Some(ball_arena),
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::new(),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config: Hitbox::Octane.config(),
            fast_plane_cfg: FastPlaneConfig::new(Hitbox::Octane.config()),
            mesh_world: None,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
            tick: 0,
            tick_nopads: 0,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs: &[],
            n_pads: 0,
        };
        let mut start = CarState::DEFAULT;
        start.phys.pos = Vec3A::new(0.0, -1000.0, 400.0);
        start.phys.vel = Vec3A::new(0.0, 600.0, 200.0);
        start.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        start.boost = 80.0;
        let snap = FrameSnap {
            car: start,
            sim_tick: 0,
            extra_hit_age: None,
            ball: BallState::default(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let tape = vec![
            Controls {
                pitch: -0.2,
                yaw: 0.35,
                roll: -0.1,
                boost: true,
                ..Controls::default()
            };
            24
        ];
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        traj.roll_into(&snap, &tape, &mut out1, None);
        traj.roll_into(&snap, &tape, &mut out2, None);
        for (a, b) in out1.iter().zip(&out2) {
            assert_eq!(a.phys.pos.to_array(), b.phys.pos.to_array());
            assert_eq!(a.phys.vel.to_array(), b.phys.vel.to_array());
            assert_eq!(a.boost, b.boost);
        }
    }

    #[test]
    fn pareto_end0_locks_p50_vel_boundary_but_allows_safe_valley() {
        let mut base = CarState::DEFAULT;
        base.phys.pos = Vec3A::new(0.0, 0.0, 17.0);
        base.phys.vel = Vec3A::new(500.40, 0.0, 0.0);
        base.phys.ang_vel = Vec3A::new(0.0, 0.0, 0.05);
        let mut target = crate::convert::car(&base);
        target.body.velocity = [500.0, 0.0, 0.0];
        target.body.angular_velocity = [0.0, 0.0, 0.0];

        // Velocity drift inside [0.25, 0.60] (k=5-8 p50 zone) is strictly rejected even with valley unlock.
        let mut worse_vel = base;
        worse_vel.phys.vel.x = 500.43;
        assert!(!pareto_end0_ok(&worse_vel, &base, &target, false, true));

        // Angular velocity trade inside the safe valley [0.008, 1.0] passes with valley unlock, fails strict.
        let mut ang_valley = base;
        ang_valley.phys.ang_vel.z = 0.075;
        assert!(pareto_end0_ok(&ang_valley, &base, &target, false, true));
        assert!(!pareto_end0_ok(&ang_valley, &base, &target, false, false));
    }

    #[test]
    fn interval_moved_rejects_ground_noop_and_keeps_air_or_material_delta() {
        let mut a = CarState::DEFAULT;
        a.set_contact_flags(true, [true; 4]);
        a.phys.pos = Vec3A::new(100.0, 200.0, 17.01);
        a.phys.vel = Vec3A::new(2200.0, 0.0, 0.0);
        let mut tiny = a;
        tiny.phys.pos.x += 0.001;
        tiny.phys.vel.x += 0.03;
        let gnd_ctl = [Controls {
            throttle: 1.0,
            ..Controls::default()
        }];
        let boost_ctl = [Controls {
            throttle: 1.0,
            boost: true,
            ..Controls::default()
        }];
        assert!(!interval_moved(&[tiny], &[a], &gnd_ctl));
        assert!(interval_moved(&[tiny], &[a], &boost_ctl));

        let mut moved = a;
        moved.phys.pos.x += 0.01;
        assert!(interval_moved(&[moved], &[a], &gnd_ctl));

        let mut air = a;
        air.set_contact_flags(false, [false; 4]);
        assert!(interval_moved(&[air], &[air], &gnd_ctl));
    }

    #[test]
    fn arena_nopads_matches_pads_bit_for_bit_in_void() {
        let mut config = ArenaConfig::new(GameMode::TheVoid);
        config.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(config);
        arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        let mut cfg_np = ArenaConfig::new(GameMode::TheVoid);
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        let ball_arena = make_ball_arena(
            cfg_np.clone(),
            rocketsim::Team::Blue,
            Hitbox::Octane.config(),
        );
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        arena_nopads.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        let mut traj = TrajArena {
            arena: Some(arena),
            arena_nopads,
            ball_arena: Some(ball_arena),
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::new(),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config: Hitbox::Octane.config(),
            fast_plane_cfg: FastPlaneConfig::new(Hitbox::Octane.config()),
            mesh_world: None,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
            tick: 0,
            tick_nopads: 0,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs: &[],
            n_pads: 0,
        };
        let mut start = CarState::DEFAULT;
        start.phys.pos = Vec3A::new(0.0, -500.0, 400.0);
        start.phys.vel = Vec3A::new(0.0, 900.0, 0.0);
        start.boost = 50.0;
        let snap_pads = FrameSnap {
            car: start,
            sim_tick: 0,
            extra_hit_age: None,
            ball: BallState::default(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: true,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let snap_nopads = FrameSnap {
            car: start,
            sim_tick: 0,
            extra_hit_age: None,
            ball: BallState::default(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let tape = vec![
            Controls {
                throttle: 1.0,
                pitch: 0.25,
                boost: true,
                ..Controls::default()
            };
            12
        ];
        let mut out_pads = Vec::new();
        let mut out_nopads = Vec::new();
        traj.roll_into(&snap_pads, &tape, &mut out_pads, None);
        traj.roll_into(&snap_nopads, &tape, &mut out_nopads, None);
        assert_eq!(out_pads.len(), out_nopads.len());
        for (a, b) in out_pads.iter().zip(&out_nopads) {
            assert_eq!(a.phys.pos, b.phys.pos);
            assert_eq!(a.phys.vel, b.phys.vel);
            assert_eq!(a.phys.rot_mat, b.phys.rot_mat);
            assert_eq!(a.boost, b.boost);
        }
    }

    #[test]
    fn probe_has_zero_physics_effect_matches_rocketsim_dead_channels() {
        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(1500.0, 0.0, 0.0);
        gnd.set_contact_flags(true, [true; 4]);
        let rolled = vec![gnd; 4];
        let base = vec![
            Controls {
                throttle: 1.0,
                steer: 0.2,
                ..Controls::default()
            };
            4
        ];
        // Saturated ground throttle (> 1420 UU/s, same sign) is dead.
        let mut p_thr = base.clone();
        for c in &mut p_thr {
            c.throttle = 0.85;
        }
        assert!(probe_has_zero_physics_effect(
            &gnd, &rolled, &base, &p_thr, 0, 4
        ));
        // Crossing into braking is NOT dead.
        let mut p_brk = base.clone();
        for c in &mut p_brk {
            c.throttle = -0.2;
        }
        assert!(!probe_has_zero_physics_effect(
            &gnd, &rolled, &base, &p_brk, 0, 4
        ));
        // Grounded pitch without jump is dead.
        let mut p_pit = base.clone();
        for c in &mut p_pit {
            c.pitch = 0.5;
        }
        assert!(probe_has_zero_physics_effect(
            &gnd, &rolled, &base, &p_pit, 0, 4
        ));
        // Steer on ground is NOT dead.
        let mut p_str = base.clone();
        for c in &mut p_str {
            c.steer = 0.3;
        }
        assert!(!probe_has_zero_physics_effect(
            &gnd, &rolled, &base, &p_str, 0, 4
        ));

        // Airborne while boosting: throttle and steer are dead; pitch is dead only in pitchlock.
        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(0.0, 0.0, 500.0);
        air.phys.vel = Vec3A::new(800.0, 0.0, 0.0);
        air.set_contact_flags(false, [false; 4]);
        air.is_boosting = true;
        air.boost = 50.0;
        air.flip_time = 0.2;
        let air_rolled = vec![air; 4];
        let air_base = vec![
            Controls {
                throttle: 1.0,
                boost: true,
                ..Controls::default()
            };
            4
        ];
        let mut air_thr = air_base.clone();
        air_thr[1].throttle = -0.5;
        air_thr[1].steer = 0.6;
        air_thr[1].pitch = 0.4;
        assert!(probe_has_zero_physics_effect(
            &air,
            &air_rolled,
            &air_base,
            &air_thr,
            0,
            4
        ));
        // Outside pitchlock (`flip_time >= PITCHLOCK_EXTRA_TIME = 0.30`), pitch is NOT dead.
        let mut air_unlocked = air;
        air_unlocked.flip_time = 0.35;
        let air_unlocked_rolled = vec![air_unlocked; 4];
        assert!(!probe_has_zero_physics_effect(
            &air_unlocked,
            &air_unlocked_rolled,
            &air_base,
            &air_thr,
            0,
            4
        ));
        // RocketSim 0.4.0: a zero `flip_time` with no prior flip never started the flip clock, so pitch
        // stays live even on later ticks once `flip_time` ticks above 0.
        let mut air_unstarted = air;
        air_unstarted.flip_time = 0.0;
        air_unstarted.is_flipping = false;
        air_unstarted.has_flipped = false;
        let mut air_unstarted_rolled = vec![air_unstarted; 4];
        for (k, st) in air_unstarted_rolled.iter_mut().enumerate() {
            st.flip_time = (k + 1) as f32 * rocketsim::consts::TICK_TIME;
        }
        assert!(!probe_has_zero_physics_effect(
            &air_unstarted,
            &air_unstarted_rolled,
            &air_base,
            &air_thr,
            1,
            4
        ));
    }

    #[test]
    fn free_air_prefix_skip_preserves_unstarted_flip_clock_and_boost_bits() {
        let hitbox = Hitbox::Octane;
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let ball_arena = make_ball_arena(cfg.clone(), rocketsim::Team::Blue, hitbox.config());
        let mut arena_nopads = Arena::new_with_config(cfg);
        arena_nopads.add_car(rocketsim::Team::Blue, hitbox.config());
        let mut traj = TrajArena {
            arena: None,
            arena_nopads,
            ball_arena: Some(ball_arena),
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::new(),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config: hitbox.config(),
            fast_plane_cfg: FastPlaneConfig::new(hitbox.config()),
            mesh_world: None,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
            tick: 0,
            tick_nopads: 0,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs: &[],
            n_pads: 0,
        };
        let mut car = CarState::DEFAULT;
        car.phys.pos = Vec3A::new(0.0, 0.0, 900.0);
        car.phys.vel = Vec3A::new(400.0, 0.0, 200.0);
        car.set_contact_flags(false, [false; 4]);
        car.flip_time = 0.0;
        car.is_flipping = false;
        car.has_flipped = false;
        car.boost = 47.3;
        let snap = FrameSnap {
            car,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let base_tape = vec![
            Controls {
                boost: true,
                ..Controls::default()
            };
            12
        ];
        let mut base_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(12);
        let (_, used_air) = traj.roll_into_opt_snaps(
            &snap,
            &base_tape,
            false,
            &mut base_out,
            None,
            Some(&mut snaps),
        );
        assert!(used_air);
        assert_eq!(snaps.air.len(), 12);

        let mut probe_tape = base_tape.clone();
        for c in &mut probe_tape[4..] {
            c.pitch = 0.8;
        }
        let mut prefix_out = Vec::new();
        assert!(traj.try_roll_free_air_from(
            &snap,
            &base_out,
            &snaps,
            &probe_tape,
            4,
            &mut prefix_out,
        ));
        let mut full_out = Vec::new();
        let (_, full_air) = traj.roll_into_opt(&snap, &probe_tape, false, &mut full_out, None);
        assert!(full_air);
        assert_eq!(prefix_out.len(), full_out.len());
        // Pitch must actually move angular velocity (unstarted flip clock is NOT pitch-locked).
        assert!((full_out[11].phys.ang_vel - base_out[11].phys.ang_vel).length() > 0.5);
        for (k, (a, b)) in prefix_out.iter().zip(&full_out).enumerate() {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "pos tick {k}"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "vel tick {k}"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "ang_vel tick {k}"
            );
            assert_eq!(a.boost.to_bits(), b.boost.to_bits(), "boost tick {k}");
        }
    }

    #[test]
    fn hb_pulse_gating_rejects_plain_turns_and_gates_unobserved_slip() {
        // Plain ground turning without nearby handbrake is rejected even at moderate cost.
        let plain_turn = HbPulseSignals {
            start_gnd: true,
            end0_gnd: true,
            hb_active: false,
            hb_near: false,
            lat_speed0: 80.0,
            lat_vel_err: 10.0,
            rot_err0: 0.4_f32.to_radians(),
            ang_err0: 0.10,
        };
        assert!(!plain_turn.may_search());
        assert!(!plain_turn.allow_pulse(0.55));
        assert!(!plain_turn.allow_pulse(1.50));
        assert_eq!(plain_turn.pulse_min_gain(), DISC_HB_INVENT_MIN_GAIN);
        assert!(!plain_turn.relax_pareto_valley(false));
        assert!(!plain_turn.relax_pareto_valley(true));

        // Nearby handbrake accepts above cur_cost > 0.45 with standard min_gain and relaxed valley.
        let near_hb = HbPulseSignals {
            hb_near: true,
            ..plain_turn
        };
        assert!(near_hb.may_search());
        assert!(!near_hb.allow_pulse(0.45));
        assert!(near_hb.allow_pulse(0.50));
        assert_eq!(near_hb.pulse_min_gain(), DISC_MIN_GAIN);
        assert!(near_hb.relax_pareto_valley(false));
        assert!(!near_hb.relax_pareto_valley(true));

        // Active handbrake accepts at any cost when grounded, but never when airborne.
        let active_hb = HbPulseSignals {
            hb_active: true,
            ..plain_turn
        };
        assert!(active_hb.may_search());
        assert!(active_hb.allow_pulse(0.10));
        assert_eq!(active_hb.pulse_min_gain(), DISC_MIN_GAIN);
        assert!(active_hb.relax_pareto_valley(false));

        let airborne_hb = HbPulseSignals {
            end0_gnd: false,
            ..active_hb
        };
        assert!(!airborne_hb.may_search());
        assert!(!airborne_hb.allow_pulse(2.0));

        // Without nearby handbrake, high lateral slip passes only when cur_cost > 0.85,
        // with strict Pareto and elevated min_gain = 0.45.
        let high_lat_speed = HbPulseSignals {
            lat_speed0: 185.0,
            ..plain_turn
        };
        assert!(high_lat_speed.may_search());
        assert!(!high_lat_speed.allow_pulse(0.85));
        assert!(high_lat_speed.allow_pulse(0.90));
        assert_eq!(high_lat_speed.pulse_min_gain(), DISC_HB_INVENT_MIN_GAIN);
        assert!(!high_lat_speed.relax_pareto_valley(false));

        // Lateral velocity error alone (below yaw/ang thresholds) is rejected.
        let lat_vel_only = HbPulseSignals {
            lat_vel_err: 30.0,
            rot_err0: 1.1_f32.to_radians(),
            ang_err0: 0.30,
            ..plain_turn
        };
        assert!(!lat_vel_only.may_search());
        assert!(!lat_vel_only.allow_pulse(1.50));

        // Yaw/angular error alone (below lat_vel_err > 25) is rejected.
        let rot_only = HbPulseSignals {
            lat_vel_err: 24.0,
            rot_err0: 2.0_f32.to_radians(),
            ang_err0: 0.50,
            ..plain_turn
        };
        assert!(!rot_only.may_search());
        assert!(!rot_only.allow_pulse(1.50));

        // Combined lateral velocity error + rotation error above thresholds passes only for cur_cost > 0.85.
        let slip_rot = HbPulseSignals {
            lat_vel_err: 26.0,
            rot_err0: 1.3_f32.to_radians(),
            ..plain_turn
        };
        assert!(slip_rot.may_search());
        assert!(!slip_rot.allow_pulse(0.85));
        assert!(slip_rot.allow_pulse(0.90));

        // Combined lateral velocity error + angular velocity error above thresholds passes only for cur_cost > 0.85.
        let slip_ang = HbPulseSignals {
            lat_vel_err: 26.0,
            ang_err0: 0.36,
            ..plain_turn
        };
        assert!(slip_ang.may_search());
        assert!(!slip_ang.allow_pulse(0.85));
        assert!(slip_ang.allow_pulse(0.90));

        // Verify `has_nearby_handbrake` window bounds [a - DISC_REACH ..= b + DISC_REACH].
        let make_frame = |handbrake: bool, hb_val: f32| Frame {
            frame: replicar_format::FrameIndex(0),
            frame_row: true,
            segment: Some(0),
            replay_time: 0.0,
            replay_tick: 0,
            sim_tick: 0,
            state: replicar_format::record::State {
                cars: vec![Some(Car {
                    controls: Controls {
                        steer: 0.5,
                        handbrake,
                        ..Controls::default()
                    },
                    internals: replicar_format::record::CarInternals {
                        is_on_ground: true,
                        handbrake_value: hb_val,
                        ..Default::default()
                    },
                    ..Car::default()
                })],
                ..Default::default()
            },
            game: replicar_format::record::Game {
                period: replicar_format::Period::Regulation,
                clock_phase: replicar_format::ClockPhase::Running,
                seconds_remaining: None,
                overtime_seconds: None,
                scores: [None, None],
                events: Vec::new(),
                stat_events: Vec::new(),
                ball_contacts: Vec::new(),
                boost_pickups: Vec::new(),
            },
            updates: replicar_format::record::Updates::default(),
            future: None,
        };
        let mut frames = vec![make_frame(false, 0.0); 30];
        assert!(!has_nearby_handbrake(&frames, 0, 10, 16));
        frames[3].state.cars[0].as_mut().unwrap().controls.handbrake = true;
        frames[23].state.cars[0]
            .as_mut()
            .unwrap()
            .internals
            .handbrake_value = 0.5;
        assert!(!has_nearby_handbrake(&frames, 0, 10, 16));
        frames[12].state.cars[0]
            .as_mut()
            .unwrap()
            .internals
            .handbrake_value = 0.01;
        assert!(!has_nearby_handbrake(&frames, 0, 10, 16));
        frames[22].state.cars[0]
            .as_mut()
            .unwrap()
            .controls
            .handbrake = true;
        assert!(has_nearby_handbrake(&frames, 0, 10, 16));
        frames[22].state.cars[0]
            .as_mut()
            .unwrap()
            .controls
            .handbrake = false;
        frames[4].state.cars[0]
            .as_mut()
            .unwrap()
            .internals
            .handbrake_value = 0.02;
        assert!(has_nearby_handbrake(&frames, 0, 10, 16));
        // Ignore handbrake from a different segment (e.g. post-goal celebration or reset gap).
        frames[4].segment = None;
        assert!(!has_nearby_handbrake(&frames, 0, 10, 16));
        frames[19].segment = Some(1);
        frames[19].state.cars[0]
            .as_mut()
            .unwrap()
            .controls
            .handbrake = true;
        assert!(!has_nearby_handbrake(&frames, 0, 10, 16));
        frames[19].segment = Some(0);
        assert!(has_nearby_handbrake(&frames, 0, 10, 16));
        assert!(!has_nearby_handbrake(
            &frames,
            0,
            frames.len(),
            frames.len() + 2
        ));
        assert!(!has_nearby_handbrake(&[], 0, 0, 0));
    }

    #[test]
    fn stage1_prefix_snapshot_rollout_is_bit_exact_for_plane_and_air() {
        let hitbox = Hitbox::Octane;
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let ball_arena = make_ball_arena(cfg.clone(), rocketsim::Team::Blue, hitbox.config());
        let mut arena_nopads = Arena::new_with_config(cfg);
        arena_nopads.add_car(rocketsim::Team::Blue, hitbox.config());
        let mut traj = TrajArena {
            arena: None,
            arena_nopads,
            ball_arena: Some(ball_arena),
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::new(),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config: hitbox.config(),
            fast_plane_cfg: FastPlaneConfig::new(hitbox.config()),
            mesh_world: None,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
            tick: 0,
            tick_nopads: 0,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs: &[],
            n_pads: 0,
        };
        let assert_bit_exact_states = |prefix: &[CarState], full: &[CarState]| {
            assert_eq!(prefix.len(), full.len());
            for (k, (a, b)) in prefix.iter().zip(full).enumerate() {
                assert_eq!(
                    a.phys.pos.to_array().map(f32::to_bits),
                    b.phys.pos.to_array().map(f32::to_bits),
                    "pos tick {k}"
                );
                assert_eq!(
                    a.phys.vel.to_array().map(f32::to_bits),
                    b.phys.vel.to_array().map(f32::to_bits),
                    "vel tick {k}"
                );
                assert_eq!(
                    a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                    b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                    "rot.x tick {k}"
                );
                assert_eq!(
                    a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                    b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                    "rot.y tick {k}"
                );
                assert_eq!(
                    a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                    b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                    "rot.z tick {k}"
                );
                assert_eq!(
                    a.phys.ang_vel.to_array().map(f32::to_bits),
                    b.phys.ang_vel.to_array().map(f32::to_bits),
                    "ang_vel tick {k}"
                );
                assert_eq!(a.boost.to_bits(), b.boost.to_bits(), "boost tick {k}");
                assert_eq!(
                    a.handbrake_val.to_bits(),
                    b.handbrake_val.to_bits(),
                    "handbrake_val tick {k}"
                );
                assert_eq!(a.is_boosting, b.is_boosting, "is_boosting tick {k}");
                assert_eq!(
                    a.boosting_time.to_bits(),
                    b.boosting_time.to_bits(),
                    "boosting_time tick {k}"
                );
                assert_eq!(a.is_on_ground(), b.is_on_ground(), "is_on_ground tick {k}");
            }
        };

        // Grounded flat-plane rollout: handbrake pulse and boost feather at first_diff > 0.
        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(900.0, 0.0, 0.0);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        gnd.boost = 55.0;
        let plane = select_plane_for_pos(gnd.phys.pos).expect("floor plane");
        let gnd_snap = FrameSnap {
            car: gnd,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: Some(FastPlaneCar::new(gnd, &traj.fast_plane_cfg, plane)),
            fast_mesh_init: None,
        };
        let gnd_base_tape = vec![
            Controls {
                throttle: 1.0,
                steer: 0.45,
                ..Controls::default()
            };
            24
        ];
        let mut gnd_base_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(24);
        let (_, used_air) = traj.roll_into_opt_snaps(
            &gnd_snap,
            &gnd_base_tape,
            false,
            &mut gnd_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(!used_air);
        assert_eq!(snaps.plane.len(), 24);

        let mut hb_tape = gnd_base_tape.clone();
        for c in &mut hb_tape[4..8] {
            c.handbrake = true;
        }
        let mut prefix_out = Vec::new();
        let res = traj.try_roll_fast_plane_from_guarded(
            &gnd_snap,
            &gnd_base_out,
            &snaps,
            &hb_tape,
            4,
            &mut prefix_out,
            Some(10),
            |car0| {
                assert_eq!(car0.len(), 10);
                true
            },
        );
        assert_eq!(res, PrefixRoll::Completed);
        let mut full_out = Vec::new();
        let (_, _, completed) = traj.roll_into_guarded(
            &gnd_snap,
            &hb_tape,
            false,
            &mut full_out,
            None,
            None,
            Some(10),
            |_, _| true,
        );
        assert!(completed);
        assert!(full_out[7].handbrake_val > 0.0);
        assert_ne!(full_out[23].phys.pos, gnd_base_out[23].phys.pos);
        assert_bit_exact_states(&prefix_out, &full_out);

        let mut abort_out = Vec::new();
        let abort_res = traj.try_roll_fast_plane_from_guarded(
            &gnd_snap,
            &gnd_base_out,
            &snaps,
            &hb_tape,
            4,
            &mut abort_out,
            Some(10),
            |car0| {
                assert_eq!(car0.len(), 10);
                false
            },
        );
        assert_eq!(abort_res, PrefixRoll::AbortedAtGuard);
        assert_bit_exact_states(&abort_out, &full_out[..10]);

        let mut boost_tape = gnd_base_tape.clone();
        for c in &mut boost_tape[5..9] {
            c.boost = true;
        }
        let res_b = traj.try_roll_fast_plane_from_guarded(
            &gnd_snap,
            &gnd_base_out,
            &snaps,
            &boost_tape,
            5,
            &mut prefix_out,
            Some(10),
            |_| true,
        );
        assert_eq!(res_b, PrefixRoll::Completed);
        let (_, _, completed_b) = traj.roll_into_guarded(
            &gnd_snap,
            &boost_tape,
            false,
            &mut full_out,
            None,
            None,
            Some(10),
            |_, _| true,
        );
        assert!(completed_b);
        assert!(full_out[8].is_boosting);
        assert!(full_out[8].boost < gnd_base_out[8].boost);
        assert_bit_exact_states(&prefix_out, &full_out);

        // Airborne free-air rollout: boost edge at first_diff = 3 with l0 guard.
        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(0.0, 0.0, 900.0);
        air.phys.vel = Vec3A::new(400.0, 0.0, 200.0);
        air.set_contact_flags(false, [false; 4]);
        air.boost = 60.0;
        let air_snap = FrameSnap {
            car: air,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let air_base_tape = vec![
            Controls {
                pitch: 0.25,
                yaw: -0.15,
                ..Controls::default()
            };
            20
        ];
        let mut air_base_out = Vec::new();
        let (_, used_air2) = traj.roll_into_opt_snaps(
            &air_snap,
            &air_base_tape,
            false,
            &mut air_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(used_air2);
        assert_eq!(snaps.air.len(), 20);

        let mut air_cand = air_base_tape.clone();
        for c in &mut air_cand[3..8] {
            c.boost = true;
        }
        let air_res = traj.try_roll_free_air_from_guarded(
            &air_snap,
            &air_base_out,
            &snaps,
            &air_cand,
            3,
            &mut prefix_out,
            Some(8),
            |car0| {
                assert_eq!(car0.len(), 8);
                true
            },
        );
        assert_eq!(air_res, PrefixRoll::Completed);
        let (_, _, air_completed) = traj.roll_into_guarded(
            &air_snap,
            &air_cand,
            false,
            &mut full_out,
            None,
            None,
            Some(8),
            |_, _| true,
        );
        assert!(air_completed);
        assert!(full_out[7].is_boosting);
        assert_ne!(full_out[19].phys.pos, air_base_out[19].phys.pos);
        assert_bit_exact_states(&prefix_out, &full_out);

        let air_abort = traj.try_roll_free_air_from_guarded(
            &air_snap,
            &air_base_out,
            &snaps,
            &air_cand,
            3,
            &mut abort_out,
            Some(8),
            |car0| {
                assert_eq!(car0.len(), 8);
                false
            },
        );
        assert_eq!(air_abort, PrefixRoll::AbortedAtGuard);
        assert_bit_exact_states(&abort_out, &full_out[..8]);
    }

    #[test]
    fn prefix_snapshot_falls_back_when_boost_flips_on_without_pad_check() {
        const PAD_RAD: f32 = rocketsim::consts::boost_pads::CYL_RAD_SMALL + 2.0;
        static TEST_PADS: [PadSpec; 1] = [PadSpec {
            pos: Vec3A::new(0.0, 0.0, 70.0),
            sweep_z: 70.0 - 5.92,
            rad_sq: PAD_RAD * PAD_RAD,
        }];

        let hitbox = Hitbox::Octane;
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let mut arena_pads = Arena::new_with_config(cfg);
        arena_pads.add_car(rocketsim::Team::Blue, hitbox.config());
        let mut cfg_np = ArenaConfig::new(GameMode::TheVoid);
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        let ball_arena = make_ball_arena(cfg_np.clone(), rocketsim::Team::Blue, hitbox.config());
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        arena_nopads.add_car(rocketsim::Team::Blue, hitbox.config());
        let mut traj = TrajArena {
            arena: Some(arena_pads),
            arena_nopads,
            ball_arena: Some(ball_arena),
            ball_arena_clean_snap: None,
            cached_ball_key: None,
            cached_ball_states: Vec::new(),
            bullet_cache: BulletWindowCache::default(),
            hitbox_config: hitbox.config(),
            fast_plane_cfg: FastPlaneConfig::new(hitbox.config()),
            mesh_world: None,
            is_soccar: false,
            rs_team: rocketsim::Team::Blue,
            tick: 0,
            tick_nopads: 0,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            pad_specs: &TEST_PADS,
            n_pads: 0,
        };

        // Grounded flat-plane car crosses an active pad during `0..6` at `boost == 100.0`,
        // `!is_boosting`, and is strictly outside `cyl_radius + 2.0` at `from_step = 6`.
        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(PAD_RAD - 10.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(900.0, 0.0, 0.0);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        gnd.boost = 100.0;
        gnd.is_boosting = false;
        let plane = select_plane_for_pos(gnd.phys.pos).expect("floor plane");
        let gnd_snap = FrameSnap {
            car: gnd,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: true,
            check_pad_mask: 1,
            fast_plane_init: Some(FastPlaneCar::new(gnd, &traj.fast_plane_cfg, plane)),
            fast_mesh_init: None,
        };
        let gnd_base_tape = vec![
            Controls {
                throttle: 1.0,
                ..Controls::default()
            };
            12
        ];
        let mut gnd_base_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(12);
        let (_, used_air) = traj.roll_into_opt_snaps(
            &gnd_snap,
            &gnd_base_tape,
            false,
            &mut gnd_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(!used_air);
        assert_eq!(snaps.plane.len(), 12);
        assert!(!snaps.pads_checked);
        let (from0, to0) = next_pad_sweep(gnd.phys.pos, gnd_base_out[0].phys.pos, None);
        assert!(state_touches_active_pad(
            &TEST_PADS,
            1,
            from0,
            to0,
            gnd_base_out[0].phys.pos.z,
        ));
        assert!(gnd_base_out[4].phys.pos.x > PAD_RAD);

        let mut prefix_out = Vec::new();
        let mut gnd_hb_cand = gnd_base_tape.clone();
        for c in &mut gnd_hb_cand[6..10] {
            c.handbrake = true;
        }
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &gnd_snap,
                &gnd_base_out,
                &snaps,
                &gnd_hb_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Completed
        );

        let mut gnd_boost_cand = gnd_base_tape.clone();
        for c in &mut gnd_boost_cand[6..10] {
            c.boost = true;
        }
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &gnd_snap,
                &gnd_base_out,
                &snaps,
                &gnd_boost_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Fallback
        );
        assert!(!traj.try_roll_fast_plane_from(
            &gnd_snap,
            &gnd_base_out,
            &snaps,
            &gnd_boost_cand,
            6,
            &mut prefix_out,
        ));

        // Clear grounded prefix recorded with `need_pads == true` sets `pads_checked = true`.
        let mut gnd_clear = gnd;
        gnd_clear.phys.pos.x = PAD_RAD + 30.0;
        gnd_clear.boost = 99.0;
        let gnd_clear_snap = FrameSnap {
            car: gnd_clear,
            fast_plane_init: Some(FastPlaneCar::new(gnd_clear, &traj.fast_plane_cfg, plane)),
            ..gnd_snap
        };
        let (_, used_air_clear) = traj.roll_into_opt_snaps(
            &gnd_clear_snap,
            &gnd_base_tape,
            false,
            &mut gnd_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(!used_air_clear);
        assert_eq!(snaps.plane.len(), 12);
        assert!(snaps.pads_checked);
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &gnd_clear_snap,
                &gnd_base_out,
                &snaps,
                &gnd_boost_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Completed
        );

        // A pad hit during `roll_into_opt_snaps` clears `plane` and resets `pads_checked`.
        traj.roll_into_opt_snaps(
            &gnd_snap,
            &gnd_boost_cand,
            false,
            &mut gnd_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(snaps.plane.is_empty());
        assert!(!snaps.pads_checked);

        // Low airborne free-air car crosses the active pad during `0..6` at `boost == 100.0`,
        // `!is_boosting`, and is strictly outside `cyl_radius + 2.0` at `from_step = 6`.
        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(PAD_RAD - 10.0, 0.0, 110.0);
        air.phys.vel = Vec3A::new(900.0, 0.0, 80.0);
        air.phys.rot_mat = Mat3A::IDENTITY;
        air.set_contact_flags(false, [false; 4]);
        air.boost = 100.0;
        air.is_boosting = false;
        let air_snap = FrameSnap {
            car: air,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: true,
            check_pad_mask: 1,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let air_base_tape = vec![Controls::default(); 12];
        let mut air_base_out = Vec::new();
        let (_, used_air_base) = traj.roll_into_opt_snaps(
            &air_snap,
            &air_base_tape,
            false,
            &mut air_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(used_air_base);
        assert_eq!(snaps.air.len(), 12);
        assert!(!snaps.pads_checked);
        let (air_from0, air_to0) = next_pad_sweep(air.phys.pos, air_base_out[0].phys.pos, None);
        assert!(state_touches_active_pad(
            &TEST_PADS,
            1,
            air_from0,
            air_to0,
            air_base_out[0].phys.pos.z,
        ));
        assert!(air_base_out[4].phys.pos.x > PAD_RAD);

        let mut air_yaw_cand = air_base_tape.clone();
        for c in &mut air_yaw_cand[6..12] {
            c.yaw = 0.4;
        }
        assert_eq!(
            traj.try_roll_free_air_from_guarded(
                &air_snap,
                &air_base_out,
                &snaps,
                &air_yaw_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Completed
        );

        let mut air_boost_cand = air_base_tape.clone();
        for c in &mut air_boost_cand[6..10] {
            c.boost = true;
        }
        assert_eq!(
            traj.try_roll_free_air_from_guarded(
                &air_snap,
                &air_base_out,
                &snaps,
                &air_boost_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Fallback
        );
        assert!(!traj.try_roll_free_air_from(
            &air_snap,
            &air_base_out,
            &snaps,
            &air_boost_cand,
            6,
            &mut prefix_out,
        ));

        // Clear airborne prefix recorded with `need_pads == true` sets `pads_checked = true`.
        let mut air_clear = air;
        air_clear.phys.pos.x = PAD_RAD + 30.0;
        air_clear.boost = 99.0;
        let air_clear_snap = FrameSnap {
            car: air_clear,
            ..air_snap
        };
        let (_, used_air_clear2) = traj.roll_into_opt_snaps(
            &air_clear_snap,
            &air_base_tape,
            false,
            &mut air_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(used_air_clear2);
        assert_eq!(snaps.air.len(), 12);
        assert!(snaps.pads_checked);
        assert_eq!(
            traj.try_roll_free_air_from_guarded(
                &air_clear_snap,
                &air_base_out,
                &snaps,
                &air_boost_cand,
                6,
                &mut prefix_out,
                Some(10),
                |_| true,
            ),
            PrefixRoll::Completed
        );

        // A pad hit during `roll_into_opt_snaps` clears `air` and resets `pads_checked`.
        traj.roll_into_opt_snaps(
            &air_snap,
            &air_boost_cand,
            false,
            &mut air_base_out,
            None,
            Some(&mut snaps),
        );
        assert!(snaps.air.is_empty());
        assert!(!snaps.pads_checked);

        snaps.pads_checked = true;
        snaps.ball_clear_exact = true;
        snaps.clear();
        assert!(!snaps.pads_checked);
        assert!(!snaps.ball_clear_exact);
    }

    #[test]
    fn exact_ball_cache_matches_one_car_soccar_bit_for_bit() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping exact_ball_cache test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        let mut ref_cfg = ArenaConfig::new(GameMode::Soccar);
        ref_cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
        ref_cfg.mutators.demo_mode = DemoMode::Disabled;
        ref_cfg.mutators.boost_pads_enabled = false;
        ref_cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut ref_arena = Arena::new_with_config(ref_cfg);
        ref_arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());

        let roll_ref = |arena: &mut Arena,
                        car: CarState,
                        ball: BallState,
                        tape: &[Controls]|
         -> (Vec<CarState>, Vec<BallState>) {
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.set_ball_state(ball);
            arena.seed_car_state(0, car);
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
        };
        let assert_car_bits = |a: &CarState, b: &CarState, tag: &str| {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "{tag} car pos"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "{tag} car vel"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "{tag} car ang_vel"
            );
            assert_eq!(
                a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                "{tag} car rot.x"
            );
            assert_eq!(
                a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                "{tag} car rot.y"
            );
            assert_eq!(
                a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                "{tag} car rot.z"
            );
            assert_eq!(a.boost.to_bits(), b.boost.to_bits(), "{tag} car boost");
            assert_eq!(
                a.handbrake_val.to_bits(),
                b.handbrake_val.to_bits(),
                "{tag} car handbrake_val"
            );
            assert_eq!(a.is_on_ground(), b.is_on_ground(), "{tag} car ground");
        };
        let assert_ball_bits = |a: &BallState, b: &BallState, tag: &str| {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "{tag} ball pos"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "{tag} ball vel"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "{tag} ball ang_vel"
            );
            assert_eq!(
                a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.x"
            );
            assert_eq!(
                a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.y"
            );
            assert_eq!(
                a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.z"
            );
            assert_eq!(
                a.tick_count_since_kickoff, b.tick_count_since_kickoff,
                "{tag} ball kickoff ticks"
            );
        };

        let mut bouncing = BallState::DEFAULT;
        bouncing.phys.pos = Vec3A::new(-200.0, 0.0, 140.0);
        bouncing.phys.vel = Vec3A::new(-1800.0, 200.0, -500.0);
        bouncing.phys.ang_vel = Vec3A::new(1.2, -0.8, 0.4);
        bouncing.tick_count_since_kickoff = 42;

        let mut rolling = BallState::DEFAULT;
        rolling.phys.pos = Vec3A::new(-200.0, 0.0, rocketsim::consts::ball::REST_Z);
        rolling.phys.vel = Vec3A::new(-1800.0, 150.0, 0.0);
        rolling.phys.ang_vel = Vec3A::new(0.0, 0.0, 0.5);
        rolling.tick_count_since_kickoff = 99;

        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(260.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(450.0, 0.0, 0.0);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        gnd.boost = 55.0;
        let plane = select_plane_for_pos(gnd.phys.pos).expect("floor plane");
        let gnd_tape = vec![
            Controls {
                throttle: 0.25,
                steer: 0.15,
                ..Controls::default()
            };
            36
        ];

        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(260.0, 0.0, 500.0);
        air.phys.vel = Vec3A::new(400.0, 0.0, 200.0);
        air.phys.rot_mat = Mat3A::IDENTITY;
        air.set_contact_flags(false, [false; 4]);
        air.boost = 60.0;
        let air_tape = vec![
            Controls {
                pitch: 0.25,
                yaw: -0.2,
                roll: 0.1,
                ..Controls::default()
            };
            36
        ];

        let mut car_out = Vec::new();
        let mut ball_out = Vec::new();
        let mut prefix_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(36);

        for (name, ball, expect_bounce) in
            [("bouncing", bouncing, true), ("rolling", rolling, false)]
        {
            traj.cached_ball_key = None;
            traj.cached_ball_states.clear();

            assert!(matches!(
                BallClearance::new(&gnd, &ball, 36, false, false),
                BallClearance::Expanding { .. }
            ));
            let gnd_snap = FrameSnap {
                car: gnd,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init: Some(FastPlaneCar::new(gnd, &traj.fast_plane_cfg, plane)),
                fast_mesh_init: None,
            };

            // Warm first 18 ticks, then monotonically extend to 36 ticks with `need_ball == true`.
            let _ = traj.roll_into_opt_snaps(
                &gnd_snap,
                &gnd_tape[..18],
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
            );
            assert_eq!(traj.cached_ball_states.len(), 19);
            assert_eq!(snaps.plane.len(), 18);

            let (ball_end, used_air) = traj.roll_into_opt_snaps(
                &gnd_snap,
                &gnd_tape,
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
            );
            assert!(!used_air);
            assert_eq!(snaps.plane.len(), 36);
            assert!(snaps.ball_clear_exact);
            assert_eq!(traj.cached_ball_states.len(), 37);
            if expect_bounce {
                assert!(ball_out.iter().any(|b| b.phys.vel.z > 0.0));
            }
            let (ref_cars, ref_balls) = roll_ref(&mut ref_arena, gnd, ball, &gnd_tape);
            assert_eq!(car_out.len(), ref_cars.len());
            assert_eq!(ball_out.len(), ref_balls.len());
            for k in 0..36 {
                let tag = format!("{name} gnd tick {k}");
                assert_car_bits(&car_out[k], &ref_cars[k], &tag);
                assert_ball_bits(&ball_out[k], &ref_balls[k], &tag);
            }
            assert_ball_bits(&ball_end, &ref_balls[35], &format!("{name} gnd ball_end"));

            // `!need_ball` with `Expanding` also takes `FastPlaneCar` via exact ball cache.
            let (_, used_air_nb) = traj.roll_into_opt_snaps(
                &gnd_snap,
                &gnd_tape,
                false,
                &mut car_out,
                None,
                Some(&mut snaps),
            );
            assert!(!used_air_nb);
            assert_eq!(snaps.plane.len(), 36);
            assert!(snaps.ball_clear_exact);
            for k in 0..36 {
                assert_car_bits(&car_out[k], &ref_cars[k], &format!("{name} gnd_nb {k}"));
            }

            // Prefix-skip reuses exact ball cache bit-exactly, and falls back if cache key mismatches.
            let mut hb_tape = gnd_tape.clone();
            for c in &mut hb_tape[10..16] {
                c.handbrake = true;
            }
            assert_eq!(
                traj.try_roll_fast_plane_from_guarded(
                    &gnd_snap,
                    &car_out,
                    &snaps,
                    &hb_tape,
                    10,
                    &mut prefix_out,
                    Some(16),
                    |_| true,
                ),
                PrefixRoll::Completed
            );
            let (ref_hb, _) = roll_ref(&mut ref_arena, gnd, ball, &hb_tape);
            for k in 0..36 {
                assert_car_bits(&prefix_out[k], &ref_hb[k], &format!("{name} gnd_pfx {k}"));
            }
            traj.cached_ball_key = None;
            assert_eq!(
                traj.try_roll_fast_plane_from_guarded(
                    &gnd_snap,
                    &car_out,
                    &snaps,
                    &hb_tape,
                    10,
                    &mut prefix_out,
                    Some(16),
                    |_| true,
                ),
                PrefixRoll::Fallback
            );

            // Free-air rollout with `need_ball == true` and `ball_out.is_some()`.
            assert!(matches!(
                BallClearance::new(&air, &ball, 36, false, false),
                BallClearance::Expanding { .. }
            ));
            let air_snap = FrameSnap {
                car: air,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init: None,
                fast_mesh_init: None,
            };
            let (air_ball_end, used_air2) = traj.roll_into_opt_snaps(
                &air_snap,
                &air_tape,
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
            );
            assert!(used_air2);
            assert_eq!(snaps.air.len(), 36);
            assert!(snaps.ball_clear_exact);
            assert_eq!(traj.cached_ball_states.len(), 37);
            let (ref_air_cars, ref_air_balls) = roll_ref(&mut ref_arena, air, ball, &air_tape);
            for k in 0..36 {
                let tag = format!("{name} air tick {k}");
                assert_car_bits(&car_out[k], &ref_air_cars[k], &tag);
                assert_ball_bits(&ball_out[k], &ref_air_balls[k], &tag);
            }
            assert_ball_bits(
                &air_ball_end,
                &ref_air_balls[35],
                &format!("{name} air ball_end"),
            );

            let mut air_cand = air_tape.clone();
            for c in &mut air_cand[10..18] {
                c.yaw = 0.45;
            }
            assert_eq!(
                traj.try_roll_free_air_from_guarded(
                    &air_snap,
                    &car_out,
                    &snaps,
                    &air_cand,
                    10,
                    &mut prefix_out,
                    Some(16),
                    |_| true,
                ),
                PrefixRoll::Completed
            );
            let (ref_air_cand, _) = roll_ref(&mut ref_arena, air, ball, &air_cand);
            for k in 0..36 {
                assert_car_bits(
                    &prefix_out[k],
                    &ref_air_cand[k],
                    &format!("{name} air_pfx {k}"),
                );
            }
        }
    }

    #[test]
    fn broyden_rank1_update_satisfies_secant_equation_and_guards_non_finite() {
        let dim = 3usize;
        let res_dim = 4usize;
        let jac_init: [f32; 12] = [
            1.0, 2.0, -1.0, 0.5, // col 0
            -0.5, 1.5, 2.0, -1.0, // col 1
            3.0, -2.0, 0.25, 4.0, // col 2
        ];
        let s = [0.25f32, -0.5, 0.0];
        let r_old = [2.0f32, -1.0, 0.5, 3.0];
        let r_new = [1.2f32, -0.4, -0.3, 2.8];

        // Verify predicted reduction matches direct objective difference (physics + prior).
        let params = [
            Param {
                kind: ParamKind::Steer,
                lo: 0,
                hi: 4,
                prior_w: 0.25,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Throttle,
                lo: 0,
                hi: 4,
                prior_w: 0.40,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Pitch,
                lo: 0,
                hi: 4,
                prior_w: 0.30,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
        ];
        let mut u_old = [0.0f32; MAX_DIM];
        u_old[0] = 0.2;
        u_old[1] = -0.1;
        let mut s_full = [0.0f32; MAX_DIM];
        s_full[..dim].copy_from_slice(&s);
        let pred =
            lm_predicted_reduction(&jac_init, dim, res_dim, &params, &u_old, &s_full, &r_old);
        let old_loss: f64 = r_old.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
            + (0..dim)
                .map(|j| (f64::from(params[j].prior_w) * f64::from(u_old[j])).powi(2))
                .sum::<f64>();
        let mut pred_loss = 0.0f64;
        for k in 0..res_dim {
            let js_k: f64 = (0..dim)
                .map(|j| f64::from(jac_init[j * res_dim + k]) * f64::from(s[j]))
                .sum();
            pred_loss += (f64::from(r_old[k]) + js_k).powi(2);
        }
        for j in 0..dim {
            pred_loss +=
                (f64::from(params[j].prior_w) * (f64::from(u_old[j]) + f64::from(s[j]))).powi(2);
        }
        assert!((pred - (old_loss - pred_loss)).abs() < 1e-6);

        // Secant equation `J_new * s == y`, orthogonal preservation, and zero-step column invariance.
        let mut jac = jac_init;
        assert!(broyden_rank1_update(
            &mut jac, dim, res_dim, &s, 0, &r_old, &r_new
        ));
        let orth = [0.5f32, 0.25, 0.0];
        for k in 0..res_dim {
            let y_k = r_new[k] - r_old[k];
            let j_new_s: f32 = (0..dim).map(|j| jac[j * res_dim + k] * s[j]).sum();
            assert!((j_new_s - y_k).abs() < 1e-5, "secant row {k}");
            let j_old_v: f32 = (0..dim).map(|j| jac_init[j * res_dim + k] * orth[j]).sum();
            let j_new_v: f32 = (0..dim).map(|j| jac[j * res_dim + k] * orth[j]).sum();
            assert!((j_new_v - j_old_v).abs() < 1e-5, "orth row {k}");
        }
        for idx in 8..12 {
            assert_eq!(jac[idx].to_bits(), jac_init[idx].to_bits());
        }

        // Zero-effect column with nonzero prior pull stays identically zero and does not steal
        // `s[j]^2 / ||s||^2` secant weight from active columns.
        let mut jac_zero_init = jac_init;
        jac_zero_init[8..12].fill(0.0);
        let mut jac_masked = jac_zero_init;
        let s_with_prior = [0.25f32, -0.5, 0.35];
        assert!(broyden_rank1_update(
            &mut jac_masked,
            dim,
            res_dim,
            &s_with_prior,
            1u8 << 2,
            &r_old,
            &r_new,
        ));
        let mut jac_active_ref = jac_zero_init;
        assert!(broyden_rank1_update(
            &mut jac_active_ref,
            dim,
            res_dim,
            &s,
            0,
            &r_old,
            &r_new,
        ));
        assert_eq!(
            jac_masked.map(f32::to_bits),
            jac_active_ref.map(f32::to_bits)
        );
        for &entry in &jac_masked[8..12] {
            assert_eq!(entry.to_bits(), 0.0f32.to_bits());
        }
        for k in 0..res_dim {
            let y_k = r_new[k] - r_old[k];
            let j_new_s: f32 = (0..2)
                .map(|j| jac_masked[j * res_dim + k] * s_with_prior[j])
                .sum();
            assert!((j_new_s - y_k).abs() < 1e-5, "masked secant row {k}");
        }
        let mut jac_all_masked = jac_zero_init;
        assert!(!broyden_rank1_update(
            &mut jac_all_masked,
            dim,
            res_dim,
            &[0.0, 0.0, 0.35],
            1u8 << 2,
            &r_old,
            &r_new,
        ));
        assert_eq!(
            jac_all_masked.map(f32::to_bits),
            jac_zero_init.map(f32::to_bits)
        );

        // Tiny step and non-finite / f32-overflow inputs must fail without mutating `jac`.
        let snapshot = jac_init.map(f32::to_bits);
        let assert_rejected = |s_bad: &[f32], ro: &[f32], rn: &[f32]| {
            let mut j = jac_init;
            assert!(!broyden_rank1_update(
                &mut j, dim, res_dim, s_bad, 0, ro, rn
            ));
            assert_eq!(j.map(f32::to_bits), snapshot);
        };
        assert_rejected(&[1e-6, 0.0, 0.0], &r_old, &r_new);
        assert_rejected(&[f32::NAN, 0.2, 0.0], &r_old, &r_new);
        assert_rejected(&s, &[f32::INFINITY, -1.0, 0.5, 3.0], &r_new);
        assert_rejected(&s, &r_old, &[1.2, f32::NAN, -0.3, 2.8]);
        assert_rejected(
            &[1e-4, 0.0, 0.0],
            &[-f32::MAX, 0.0, 0.0, 0.0],
            &[f32::MAX, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn broyden_step_zero_mask_handles_clamps_sub_lsb_and_zero_effect_wakeup() {
        let gnd_params = [
            Param {
                kind: ParamKind::Steer,
                lo: 0,
                hi: 4,
                prior_w: 0.25,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Throttle,
                lo: 0,
                hi: 4,
                prior_w: 0.25,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
        ];
        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(1500.0, 0.0, 0.0);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        let gnd_rolled = vec![gnd; 4];
        let gnd_mask = [true; 4];
        let no_jump = [false; 4];
        let mut cur = Vec::new();
        let mut probe = Vec::new();
        let mut scratch = Vec::new();

        // Pinned throttle clamp (`1.0 + 0.2 -> 1.0 + 0.4`, both clamped to `1.0`) masks col 1.
        let seed_pinned = vec![
            Controls {
                steer: 0.0,
                throttle: 1.0,
                ..Controls::default()
            };
            4
        ];
        let mut u_old = [0.0f32; MAX_DIM];
        let mut u_new = [0.0f32; MAX_DIM];
        u_old[1] = 0.2;
        u_new[0] = 0.15;
        u_new[1] = 0.4;
        apply_params_into(
            &seed_pinned,
            &gnd_params,
            &u_old,
            &gnd_mask,
            &no_jump,
            &mut cur,
        );
        apply_params_into(
            &seed_pinned,
            &gnd_params,
            &u_new,
            &gnd_mask,
            &no_jump,
            &mut probe,
        );
        assert_eq!(
            broyden_step_zero_mask(
                &seed_pinned,
                &cur,
                &probe,
                &gnd_params,
                &u_old,
                &u_new,
                &gnd_mask,
                &no_jump,
                &gnd,
                &gnd_rolled,
                0,
                &mut scratch,
            ),
            Some(1u8 << 1)
        );

        // Active steer clipping mid-step (`0.8 -> 1.3` clamped to `1.0`) invalidates `jac`.
        let seed_clip = vec![
            Controls {
                steer: 0.8,
                throttle: 0.0,
                ..Controls::default()
            };
            4
        ];
        let u_zero = [0.0f32; MAX_DIM];
        let mut u_clip = [0.0f32; MAX_DIM];
        u_clip[0] = 0.5;
        apply_params_into(
            &seed_clip,
            &gnd_params,
            &u_zero,
            &gnd_mask,
            &no_jump,
            &mut cur,
        );
        apply_params_into(
            &seed_clip,
            &gnd_params,
            &u_clip,
            &gnd_mask,
            &no_jump,
            &mut probe,
        );
        assert_eq!(
            broyden_step_zero_mask(
                &seed_clip,
                &cur,
                &probe,
                &gnd_params,
                &u_zero,
                &u_clip,
                &gnd_mask,
                &no_jump,
                &gnd,
                &gnd_rolled,
                0,
                &mut scratch,
            ),
            None
        );

        // Sub-LSB throttle step (`0.0 -> 0.001`, both byte 128) masks col 1 cleanly.
        let seed_zero = vec![Controls::default(); 4];
        let mut u_sub = [0.0f32; MAX_DIM];
        u_sub[0] = 0.2;
        u_sub[1] = 0.001;
        apply_params_into(
            &seed_zero,
            &gnd_params,
            &u_zero,
            &gnd_mask,
            &no_jump,
            &mut cur,
        );
        apply_params_into(
            &seed_zero,
            &gnd_params,
            &u_sub,
            &gnd_mask,
            &no_jump,
            &mut probe,
        );
        assert_eq!(
            broyden_step_zero_mask(
                &seed_zero,
                &cur,
                &probe,
                &gnd_params,
                &u_zero,
                &u_sub,
                &gnd_mask,
                &no_jump,
                &gnd,
                &gnd_rolled,
                0,
                &mut scratch,
            ),
            Some(1u8 << 1)
        );

        // Previously ground-saturated throttle pulling back out of saturation (`1.0 -> 0.0`,
        // byte `128 <= 135`) invalidates `jac`.
        let mut u_wake = [0.0f32; MAX_DIM];
        u_wake[0] = 0.1;
        u_wake[1] = -1.0;
        apply_params_into(
            &seed_pinned,
            &gnd_params,
            &u_zero,
            &gnd_mask,
            &no_jump,
            &mut cur,
        );
        apply_params_into(
            &seed_pinned,
            &gnd_params,
            &u_wake,
            &gnd_mask,
            &no_jump,
            &mut probe,
        );
        assert_eq!(
            broyden_step_zero_mask(
                &seed_pinned,
                &cur,
                &probe,
                &gnd_params,
                &u_zero,
                &u_wake,
                &gnd_mask,
                &no_jump,
                &gnd,
                &gnd_rolled,
                1u8 << 1,
                &mut scratch,
            ),
            None
        );

        // Pitchlock zero-effect pitch with nonzero prior pull stays masked (`Some(1 << 0)`).
        let air_params = [
            Param {
                kind: ParamKind::Pitch,
                lo: 0,
                hi: 4,
                prior_w: 0.30,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
            Param {
                kind: ParamKind::Yaw,
                lo: 0,
                hi: 4,
                prior_w: 0.30,
                first_fd_sign: 1.0,
                cap_roll_no_tag: false,
            },
        ];
        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(0.0, 0.0, 500.0);
        air.set_contact_flags(false, [false; 4]);
        air.is_flipping = false;
        air.has_flipped = true;
        air.flip_time = 0.1;
        let air_rolled = vec![air; 4];
        let air_mask = [false; 4];
        let mut ua_old = [0.0f32; MAX_DIM];
        let mut ua_new = [0.0f32; MAX_DIM];
        ua_old[0] = 0.2;
        ua_new[0] = 0.1;
        ua_new[1] = 0.2;
        apply_params_into(
            &seed_zero,
            &air_params,
            &ua_old,
            &air_mask,
            &no_jump,
            &mut cur,
        );
        apply_params_into(
            &seed_zero,
            &air_params,
            &ua_new,
            &air_mask,
            &no_jump,
            &mut probe,
        );
        assert_eq!(
            broyden_step_zero_mask(
                &seed_zero,
                &cur,
                &probe,
                &air_params,
                &ua_old,
                &ua_new,
                &air_mask,
                &no_jump,
                &air,
                &air_rolled,
                1u8,
                &mut scratch,
            ),
            Some(1u8)
        );
    }

    #[test]
    fn probe_has_zero_physics_effect_detects_asymmetric_negated_pitch() {
        assert_eq!(quantize_axis_byte(0.5), quantize_axis_byte(0.505));
        assert_ne!(quantize_axis_byte(-0.5), quantize_axis_byte(-0.505));
        assert_eq!(quantize_axis_byte(f32::NAN), quantize_axis_byte(1.0));

        let mut flip = CarState::DEFAULT;
        flip.phys.pos = Vec3A::new(0.0, 0.0, 500.0);
        flip.phys.vel = Vec3A::new(800.0, 0.0, 0.0);
        flip.set_contact_flags(false, [false; 4]);
        flip.is_flipping = true;
        flip.has_flipped = true;
        flip.flip_time = 0.15;
        let rolled = vec![flip; 4];

        let base = vec![
            Controls {
                pitch: 0.5,
                ..Controls::default()
            };
            4
        ];
        let mut probe = base.clone();
        probe[1].pitch = 0.505;
        assert!(!tapes_equal_quantized(&base, &probe));
        assert!(!probe_has_zero_physics_effect(
            &flip, &rolled, &base, &probe, 0, 4
        ));

        let steer_a = vec![
            Controls {
                steer: 0.5,
                ..Controls::default()
            };
            4
        ];
        let mut steer_b = steer_a.clone();
        steer_b[1].steer = 0.505;
        assert!(tapes_equal_quantized(&steer_a, &steer_b));

        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        gnd.phys.vel = Vec3A::new(1500.0, 0.0, 0.0);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        let gnd_rolled = vec![gnd; 4];
        assert!(probe_has_zero_physics_effect(
            &gnd,
            &gnd_rolled,
            &base,
            &probe,
            0,
            4
        ));

        // `NaN` vs `1.0` both yield byte `255`, yet must remain distinct even at saturated speed.
        let one_thr = vec![
            Controls {
                throttle: 1.0,
                ..Controls::default()
            };
            4
        ];
        let mut nan_thr = one_thr.clone();
        nan_thr[1].throttle = f32::NAN;
        assert!(!tapes_equal_quantized(&one_thr, &nan_thr));
        assert!(tapes_equal_quantized(&nan_thr, &nan_thr));
        assert!(!probe_has_zero_physics_effect(
            &gnd,
            &gnd_rolled,
            &one_thr,
            &nan_thr,
            0,
            4
        ));
    }

    #[test]
    fn ball_arena_matches_one_car_soccar_on_multi_static_seam_bounces() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping ball_arena seam bounce test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let make_ref_arena = || {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
            arena
        };
        let assert_ball_bits = |a: &BallState, b: &BallState, tag: &str| {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "{tag} ball pos"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "{tag} ball vel"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "{tag} ball ang_vel"
            );
            assert_eq!(
                a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.x"
            );
            assert_eq!(
                a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.y"
            );
            assert_eq!(
                a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.z"
            );
            assert_eq!(a.activation_state, b.activation_state, "{tag} activation");
            assert_eq!(
                a.deactivation_time.to_bits(),
                b.deactivation_time.to_bits(),
                "{tag} deactivation_time"
            );
        };

        // `ball_arena` is constructed lazily on first cache use.
        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        assert!(traj.ball_arena.is_none());

        // Warm with unrelated corner/ceiling teleports to exercise `AxisSweep3` pair-order reset.
        let mut warmup_corner = BallState::DEFAULT;
        warmup_corner.phys.pos = Vec3A::new(-3900.0, -4000.0, 120.0);
        warmup_corner.phys.vel = Vec3A::new(-1200.0, -1200.0, -300.0);
        traj.ensure_ball_cache(warmup_corner, 16);
        assert!(traj.ball_arena.is_some());

        let mut warmup_ceil = BallState::DEFAULT;
        warmup_ceil.phys.pos = Vec3A::new(0.0, 4900.0, 1950.0);
        warmup_ceil.phys.vel = Vec3A::new(300.0, 900.0, 400.0);
        traj.ensure_ball_cache(warmup_ceil, 12);

        let dummy = traj.ball_arena.as_ref().expect("ensured").get_car_state(0);
        assert!(dummy.is_demoed);
        assert_eq!(
            dummy.phys.pos.to_array().map(f32::to_bits),
            [0.0f32, 20_000.0, 1000.0].map(f32::to_bits)
        );
        assert_eq!(dummy.demo_respawn_timer.to_bits(), 1.0e9f32.to_bits());

        let mut far_car = CarState::DEFAULT;
        far_car.phys.pos = Vec3A::new(-500.0, -2000.0, 17.01);
        far_car.phys.rot_mat = Mat3A::IDENTITY;
        far_car.set_contact_flags(true, [true; 4]);
        far_car.boost = 55.0;
        let plane = select_plane_for_pos(far_car.phys.pos).expect("floor plane");

        let mut side_seam = BallState::DEFAULT;
        side_seam.phys.pos = Vec3A::new(3300.0, 0.0, 150.0);
        side_seam.phys.vel = Vec3A::new(2200.0, 15.0, -240.0);
        side_seam.phys.ang_vel = Vec3A::new(0.3, 1.4, -0.5);

        let mut corner_seam = BallState::DEFAULT;
        corner_seam.phys.pos = Vec3A::new(2200.0, 3100.0, 220.0);
        corner_seam.phys.vel = Vec3A::new(3800.0, 1400.0, -450.0);
        corner_seam.phys.ang_vel = Vec3A::new(-0.8, 0.6, 1.1);

        let mut car_out = Vec::new();
        let mut ball_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(64);

        for (tag, ball, steps) in [
            ("side_ramp_y0_seam", side_seam, 50usize),
            ("corner_side_seam", corner_seam, 64usize),
        ] {
            let tape = vec![Controls::default(); steps];
            let snap = FrameSnap {
                car: far_car,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init: Some(FastPlaneCar::new(far_car, &traj.fast_plane_cfg, plane)),
                fast_mesh_init: None,
            };
            let (ball_end, used_air) = traj.roll_into_opt_snaps(
                &snap,
                &tape,
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
            );
            assert!(!used_air, "{tag}");
            assert_eq!(snaps.plane.len(), steps, "{tag} used FastPlaneCar");
            assert!(
                ball_out.iter().any(|b| b.phys.vel.z > 0.0),
                "{tag} bounced upward"
            );

            let mut ref_arena = make_ref_arena();
            ref_arena.clear_persistent_manifolds();
            ref_arena.reset_car_transient_contacts(0);
            ref_arena.set_ball_state(ball);
            ref_arena.seed_car_state(0, far_car);
            ref_arena.refresh_car_sticky_gate(0);
            for (k, c) in tape.iter().enumerate() {
                ref_arena.set_car_controls(0, restore::controls(c));
                ref_arena.step_tick();
                assert_ball_bits(
                    &ball_out[k],
                    ref_arena.get_ball_state(),
                    &format!("{tag} {k}"),
                );
            }
            assert_ball_bits(&ball_end, ref_arena.get_ball_state(), &format!("{tag} end"));
        }

        // Direct tick-0 teleport straight onto the 4-body `y = 0` seam (`mesh_10` + `mesh_11` +
        // `Floor` + `RightWall`) after prior teleports matches both a fresh `TrajArena` and a
        // fresh broadphase-flushed 1-car `Arena` bit-for-bit.
        let mut direct_seam = BallState::DEFAULT;
        direct_seam.phys.pos = Vec3A::new(3900.0, 0.0, 96.0);
        direct_seam.phys.vel = Vec3A::new(1600.0, 10.0, -400.0);
        direct_seam.phys.ang_vel = Vec3A::new(0.2, 0.9, -0.3);
        let direct_steps = 24usize;
        traj.ensure_ball_cache(direct_seam, direct_steps);
        let mut fresh_traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        fresh_traj.ensure_ball_cache(direct_seam, direct_steps);
        let mut flushed_ref = make_ref_arena();
        flushed_ref.seed_car_state(0, far_car);
        flushed_ref.refresh_car_contact_state(0);
        flushed_ref.clear_persistent_manifolds();
        flushed_ref.set_ball_state(direct_seam);
        flushed_ref.refresh_car_sticky_gate(0);
        for k in 1..=direct_steps {
            flushed_ref.step_tick();
            assert_ball_bits(
                &traj.cached_ball_states[k],
                &fresh_traj.cached_ball_states[k],
                &format!("direct_seam reused_vs_fresh {k}"),
            );
            assert_ball_bits(
                &traj.cached_ball_states[k],
                flushed_ref.get_ball_state(),
                &format!("direct_seam vs_ref {k}"),
            );
        }
        assert!(
            traj.cached_ball_states[1..=direct_steps]
                .iter()
                .any(|b| b.phys.vel.z > 0.0)
        );
    }

    #[test]
    fn wants_deactivation_overlapping_aabb_falls_back_to_bullet_bit_exact() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping wants_deactivation test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let roll_fresh_ref = |car: CarState,
                              ball: BallState,
                              tape: &[Controls]|
         -> (Vec<CarState>, Vec<BallState>) {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.set_ball_state(ball);
            arena.seed_car_state(0, car);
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
        };
        let assert_exact_pair =
            |c: &CarState, rc: &CarState, b: &BallState, rb: &BallState, tag: &str| {
                assert_eq!(
                    c.phys.pos.to_array().map(f32::to_bits),
                    rc.phys.pos.to_array().map(f32::to_bits),
                    "{tag} car pos"
                );
                assert_eq!(
                    c.phys.vel.to_array().map(f32::to_bits),
                    rc.phys.vel.to_array().map(f32::to_bits),
                    "{tag} car vel"
                );
                assert_eq!(
                    b.phys.pos.to_array().map(f32::to_bits),
                    rb.phys.pos.to_array().map(f32::to_bits),
                    "{tag} ball pos"
                );
                assert_eq!(
                    b.phys.vel.to_array().map(f32::to_bits),
                    rb.phys.vel.to_array().map(f32::to_bits),
                    "{tag} ball vel"
                );
                assert_eq!(
                    b.phys.ang_vel.to_array().map(f32::to_bits),
                    rb.phys.ang_vel.to_array().map(f32::to_bits),
                    "{tag} ball ang_vel"
                );
                assert_eq!(b.activation_state, rb.activation_state, "{tag} activation");
                assert_eq!(
                    b.deactivation_time.to_bits(),
                    rb.deactivation_time.to_bits(),
                    "{tag} deactivation_time"
                );
            };

        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        let tape = vec![Controls::default(); 4];
        let mut car_out = Vec::new();
        let mut ball_out = Vec::new();
        let mut prefix_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(4);
        let mut valid_snaps = FastRollSnaps::with_capacity(4);
        let mut valid_rolled = Vec::new();

        // Grounded diagonal overlap: `dist ≈ 207.86 UU > EXACT_BALL_CLEAR_R (200.0)`, yet
        // broadphase AABBs overlap on all 3 axes so the active car suppresses ball sleep.
        let mut gnd = CarState::DEFAULT;
        gnd.phys.pos = Vec3A::new(-145.0, 128.0, 17.01);
        gnd.phys.rot_mat = Mat3A::IDENTITY;
        gnd.set_contact_flags(true, [true; 4]);
        let plane = select_plane_for_pos(gnd.phys.pos).expect("floor plane");

        let mut gnd_wants = BallState::DEFAULT;
        gnd_wants.phys.pos = Vec3A::new(0.0, 0.0, rocketsim::consts::ball::REST_Z);
        gnd_wants.phys.vel = Vec3A::new(15.0, 0.0, 0.0);
        gnd_wants.activation_state = ActivationState::WantsDeactivation;
        gnd_wants.deactivation_time = 2.05;
        assert!((gnd.phys.pos - gnd_wants.phys.pos).length() > EXACT_BALL_CLEAR_R);

        let mut gnd_delayed = gnd_wants;
        gnd_delayed.activation_state = ActivationState::Active;
        gnd_delayed.deactivation_time = 2.0;

        for (tag, ball, awake_tick) in [
            ("gnd_tick0_wants", gnd_wants, 0usize),
            ("gnd_delayed_wants", gnd_delayed, 1usize),
        ] {
            let snap = FrameSnap {
                car: gnd,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init: Some(FastPlaneCar::new(gnd, &traj.fast_plane_cfg, plane)),
                fast_mesh_init: None,
            };
            let (ball_end, used_air, completed) = traj.roll_into_guarded(
                &snap,
                &tape,
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
                None,
                |_, _| true,
            );
            assert!(completed && !used_air, "{tag}");
            assert!(
                snaps.plane.is_empty() && snaps.air.is_empty(),
                "{tag} fell back"
            );
            let (ref_cars, ref_balls) = roll_fresh_ref(gnd, ball, &tape);
            assert_eq!(
                ref_balls[awake_tick].activation_state,
                ActivationState::WantsDeactivation,
                "{tag} active car suppressed sleep"
            );
            for k in 0..tape.len() {
                assert_exact_pair(
                    &car_out[k],
                    &ref_cars[k],
                    &ball_out[k],
                    &ref_balls[k],
                    &format!("{tag} {k}"),
                );
            }
            assert_eq!(ball_end.activation_state, ref_balls[3].activation_state);
            assert_eq!(
                ball_end.phys.pos.to_array().map(f32::to_bits),
                ref_balls[3].phys.pos.to_array().map(f32::to_bits)
            );
        }

        // Prefix-skip `FastPlaneCar` also rejects tick-0 and mid-cache `WantsDeactivation`.
        let gnd_far_snap = FrameSnap {
            car: gnd,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: Some(FastPlaneCar::new(gnd, &traj.fast_plane_cfg, plane)),
            fast_mesh_init: None,
        };
        let _ = traj.roll_into_opt_snaps(
            &gnd_far_snap,
            &tape,
            false,
            &mut valid_rolled,
            None,
            Some(&mut valid_snaps),
        );
        assert_eq!(valid_snaps.plane.len(), 4);
        traj.ensure_ball_cache(gnd_delayed, 4);
        for ball in [gnd_wants, gnd_delayed] {
            let s = FrameSnap {
                ball,
                ..gnd_far_snap
            };
            assert_eq!(
                traj.try_roll_fast_plane_from_guarded(
                    &s,
                    &valid_rolled,
                    &valid_snaps,
                    &tape,
                    2,
                    &mut prefix_out,
                    None,
                    |_| true,
                ),
                PrefixRoll::Fallback
            );
        }

        // Airborne 3D diagonal overlap: `dist ≈ 239.64 UU > 235.0` (so `BallClearance::Parabolic`
        // reports clear at tick 0), yet broadphase AABBs overlap on all 3 axes.
        let mut air = CarState::DEFAULT;
        air.phys.pos = Vec3A::new(-152.0, 130.0, 368.0);
        air.phys.rot_mat = Mat3A::IDENTITY;
        air.set_contact_flags(false, [false; 4]);

        let mut air_wants = BallState::DEFAULT;
        air_wants.phys.pos = Vec3A::new(0.0, 0.0, 500.0);
        air_wants.phys.vel = Vec3A::new(10.0, 0.0, 0.0);
        air_wants.activation_state = ActivationState::WantsDeactivation;
        air_wants.deactivation_time = 2.05;
        assert!((air.phys.pos - air_wants.phys.pos).length() > 235.0);

        let mut air_delayed = air_wants;
        air_delayed.activation_state = ActivationState::Active;
        air_delayed.deactivation_time = 2.0;

        for (tag, ball, awake_tick) in [
            ("air_tick0_wants", air_wants, 0usize),
            ("air_delayed_wants", air_delayed, 1usize),
        ] {
            let snap = FrameSnap {
                car: air,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init: None,
                fast_mesh_init: None,
            };
            let (ball_end, used_air, completed) = traj.roll_into_guarded(
                &snap,
                &tape,
                true,
                &mut car_out,
                Some(&mut ball_out),
                Some(&mut snaps),
                None,
                |_, _| true,
            );
            assert!(completed && !used_air, "{tag}");
            assert!(snaps.air.is_empty(), "{tag} fell back");
            let (ref_cars, ref_balls) = roll_fresh_ref(air, ball, &tape);
            assert_eq!(
                ref_balls[awake_tick].activation_state,
                ActivationState::WantsDeactivation,
                "{tag} active car suppressed sleep"
            );
            for k in 0..tape.len() {
                assert_exact_pair(
                    &car_out[k],
                    &ref_cars[k],
                    &ball_out[k],
                    &ref_balls[k],
                    &format!("{tag} {k}"),
                );
            }
            assert_eq!(ball_end.activation_state, ref_balls[3].activation_state);
            assert_eq!(
                ball_end.phys.pos.to_array().map(f32::to_bits),
                ref_balls[3].phys.pos.to_array().map(f32::to_bits)
            );
        }

        // Prefix-skip `FreeAirCar` also rejects tick-0 and mid-cache `WantsDeactivation`.
        let air_far_snap = FrameSnap {
            car: air,
            sim_tick: 0,
            extra_hit_age: None,
            ball: parked_ball(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: None,
            fast_mesh_init: None,
        };
        let (_, used_air_far) = traj.roll_into_opt_snaps(
            &air_far_snap,
            &tape,
            false,
            &mut valid_rolled,
            None,
            Some(&mut valid_snaps),
        );
        assert!(used_air_far);
        assert_eq!(valid_snaps.air.len(), 4);
        traj.ensure_ball_cache(air_delayed, 4);
        for ball in [air_wants, air_delayed] {
            let s = FrameSnap {
                ball,
                ..air_far_snap
            };
            assert_eq!(
                traj.try_roll_free_air_from_guarded(
                    &s,
                    &valid_rolled,
                    &valid_snaps,
                    &tape,
                    2,
                    &mut prefix_out,
                    None,
                    |_| true,
                ),
                PrefixRoll::Fallback
            );
        }
    }

    fn assert_car_state_bits_exact(a: &CarState, b: &CarState, tag: &str) {
        assert_eq!(
            a.phys.pos.to_array().map(f32::to_bits),
            b.phys.pos.to_array().map(f32::to_bits),
            "{tag} pos: fast={:?} ref={:?}",
            a.phys.pos,
            b.phys.pos
        );
        assert_eq!(
            a.phys.vel.to_array().map(f32::to_bits),
            b.phys.vel.to_array().map(f32::to_bits),
            "{tag} vel: fast={:?} ref={:?}",
            a.phys.vel,
            b.phys.vel
        );
        assert_eq!(
            a.phys.ang_vel.to_array().map(f32::to_bits),
            b.phys.ang_vel.to_array().map(f32::to_bits),
            "{tag} ang_vel"
        );
        assert_eq!(
            a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
            b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
            "{tag} rot.x"
        );
        assert_eq!(
            a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
            b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
            "{tag} rot.y"
        );
        assert_eq!(
            a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
            b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
            "{tag} rot.z"
        );
        assert_eq!(
            a.boost.to_bits(),
            b.boost.to_bits(),
            "{tag} boost: fast={} ref={}",
            a.boost,
            b.boost
        );
        assert_eq!(a.is_boosting, b.is_boosting, "{tag} is_boosting");
        assert_eq!(
            a.boosting_time.to_bits(),
            b.boosting_time.to_bits(),
            "{tag} boosting_time"
        );
        assert_eq!(
            a.time_since_boosted.to_bits(),
            b.time_since_boosted.to_bits(),
            "{tag} time_since_boosted"
        );
        assert_eq!(
            a.handbrake_val.to_bits(),
            b.handbrake_val.to_bits(),
            "{tag} handbrake_val"
        );
        assert_eq!(a.is_on_ground(), b.is_on_ground(), "{tag} is_on_ground");
        assert_eq!(
            a.wheels_with_contact().map(|w| w.is_some()),
            b.wheels_with_contact().map(|w| w.is_some()),
            "{tag} wheels_with_contact"
        );
        assert_eq!(a.has_jumped, b.has_jumped, "{tag} has_jumped");
        assert_eq!(a.has_flipped, b.has_flipped, "{tag} has_flipped");
        assert_eq!(
            a.has_double_jumped, b.has_double_jumped,
            "{tag} has_double_jumped"
        );
        assert_eq!(a.is_jumping, b.is_jumping, "{tag} is_jumping");
        assert_eq!(a.is_flipping, b.is_flipping, "{tag} is_flipping");
        assert_eq!(a.is_supersonic, b.is_supersonic, "{tag} is_supersonic");
        assert_eq!(a.jump_ticks, b.jump_ticks, "{tag} jump_ticks");
        assert_eq!(a.air_time.to_bits(), b.air_time.to_bits(), "{tag} air_time");
        assert_eq!(
            a.air_time_since_jump.to_bits(),
            b.air_time_since_jump.to_bits(),
            "{tag} air_time_since_jump"
        );
        assert_eq!(
            a.flip_time.to_bits(),
            b.flip_time.to_bits(),
            "{tag} flip_time"
        );
        assert_eq!(
            a.supersonic_grace_timer.to_bits(),
            b.supersonic_grace_timer.to_bits(),
            "{tag} supersonic_grace_timer"
        );
        assert_eq!(a.prev_controls(), b.prev_controls(), "{tag} prev_controls");
    }

    #[test]
    fn traj_arena_fast_mesh_and_plane_promotion_match_bullet_bit_exact() {
        use std::f32::consts::FRAC_1_SQRT_2;

        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_mesh traj_refine test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        let world = soccar_static_world().expect("soccar static world");

        let basis_from_up_and_fwd = |up: Vec3A, fwd_hint: Vec3A| -> Mat3A {
            let up = up.normalize();
            let fwd = (fwd_hint - up * fwd_hint.dot(up)).normalize();
            let right = up.cross(fwd).normalize();
            let fwd = right.cross(up).normalize();
            Mat3A::from_cols(fwd, right, up)
        };
        let make_car = |pos: Vec3A, rot: Mat3A, vel: Vec3A, boost: f32| -> CarState {
            let mut c = CarState::DEFAULT;
            c.phys.pos = pos;
            c.phys.rot_mat = rot;
            c.phys.vel = vel;
            c.set_contact_flags(true, [true; 4]);
            c.boost = boost;
            c
        };
        let make_snap = |traj: &TrajArena, car: CarState| -> FrameSnap {
            let fast_plane_init = select_plane_for_pos(car.phys.pos)
                .map(|plane| FastPlaneCar::new(car, &traj.fast_plane_cfg, plane));
            let fast_mesh_init = if fast_plane_init.is_none() {
                FastMeshCar::new_refreshed(car, &traj.fast_plane_cfg, world)
            } else {
                None
            };
            FrameSnap {
                car,
                sim_tick: 0,
                extra_hit_age: None,
                ball: parked_ball(),
                pads: [0.0; MAX_PADS],
                n_pads: 0,
                use_pads: false,
                check_pad_mask: 0,
                fast_plane_init,
                fast_mesh_init,
            }
        };
        let roll_fresh = |car: CarState, tape: &[Controls]| -> Vec<CarState> {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
            arena.set_ball_state(parked_ball());
            arena.sleep_ball();
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.seed_car_state(0, car);
            arena.refresh_car_sticky_gate(0);
            let mut out = Vec::with_capacity(tape.len());
            for c in tape {
                arena.set_car_controls(0, restore::controls(c));
                arena.step_tick();
                out.push(*arena.get_car_state(0));
            }
            out
        };

        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        assert!(traj.is_soccar && traj.mesh_world.is_some());
        let mut car_out = Vec::new();
        let mut pfx_out = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(64);

        // (a) Direct backwall, 45-degree corner wall, and curved ramp (`fast_plane_init.is_none()`).
        let backwall_car = make_car(
            Vec3A::new(1750.0, 5099.0, 650.0),
            basis_from_up_and_fwd(Vec3A::NEG_Y, Vec3A::new(0.25, 0.0, 1.0)),
            Vec3A::new(200.0, 0.0, 900.0),
            80.0,
        );
        let backwall_snap = make_snap(&traj, backwall_car);
        assert!(backwall_snap.fast_plane_init.is_none() && backwall_snap.fast_mesh_init.is_some());
        let backwall_tape = vec![
            Controls {
                throttle: 1.0,
                steer: 0.2,
                ..Controls::default()
            };
            24
        ];
        let (_, used_air, completed) = traj.roll_into_guarded(
            &backwall_snap,
            &backwall_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && !used_air);
        assert_eq!(snaps.mesh.len(), 24, "backwall used FastMeshCar");
        assert!(snaps.plane.is_empty() && snaps.air.is_empty());
        let backwall_ref = roll_fresh(backwall_car, &backwall_tape);
        for k in 0..backwall_tape.len() {
            assert_car_state_bits_exact(&car_out[k], &backwall_ref[k], &format!("backwall {k}"));
        }

        let corner_up = Vec3A::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 0.0);
        let corner_rot =
            basis_from_up_and_fwd(corner_up, Vec3A::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.25));
        let corner_car = make_car(
            Vec3A::new(3532.0, 4532.0, 820.0) + corner_up * 21.0,
            corner_rot,
            corner_rot.x_axis * 800.0,
            80.0,
        );
        let corner_snap = make_snap(&traj, corner_car);
        assert!(corner_snap.fast_plane_init.is_none() && corner_snap.fast_mesh_init.is_some());
        let corner_tape = vec![
            Controls {
                throttle: 1.0,
                steer: 0.15,
                ..Controls::default()
            };
            24
        ];
        let (_, used_air, completed) = traj.roll_into_guarded(
            &corner_snap,
            &corner_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && !used_air);
        let corner_ref = roll_fresh(corner_car, &corner_tape);
        for k in 0..corner_tape.len() {
            assert_car_state_bits_exact(&car_out[k], &corner_ref[k], &format!("corner {k}"));
        }
        let corner_mesh_len = (1..=corner_tape.len())
            .rev()
            .find(|&n| {
                let _ = traj.roll_into_guarded(
                    &corner_snap,
                    &corner_tape[..n],
                    false,
                    &mut car_out,
                    None,
                    Some(&mut snaps),
                    None,
                    |_, _| true,
                );
                snaps.mesh.len() == n
            })
            .unwrap_or(0);
        assert!(
            corner_mesh_len >= 12,
            "corner used FastMeshCar ({corner_mesh_len})"
        );

        let ramp_car = make_car(
            Vec3A::new(3920.0, 0.0, 36.0),
            basis_from_up_and_fwd(
                Vec3A::new(-0.297, 0.0, 0.955),
                Vec3A::new(0.955, 0.0, 0.297),
            ),
            Vec3A::new(700.0, 0.0, 220.0),
            80.0,
        );
        let ramp_snap = make_snap(&traj, ramp_car);
        assert!(ramp_snap.fast_plane_init.is_none() && ramp_snap.fast_mesh_init.is_some());
        let ramp_tape = vec![
            Controls {
                throttle: 1.0,
                ..Controls::default()
            };
            24
        ];
        let (_, _, completed) = traj.roll_into_guarded(
            &ramp_snap,
            &ramp_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed);
        let ramp_ref = roll_fresh(ramp_car, &ramp_tape);
        for k in 0..ramp_tape.len() {
            assert_car_state_bits_exact(&car_out[k], &ramp_ref[k], &format!("ramp_full {k}"));
        }
        let ramp_mesh_len = (1..=ramp_tape.len())
            .rev()
            .find(|&n| {
                let _ = traj.roll_into_guarded(
                    &ramp_snap,
                    &ramp_tape[..n],
                    false,
                    &mut car_out,
                    None,
                    Some(&mut snaps),
                    None,
                    |_, _| true,
                );
                snaps.mesh.len() == n
            })
            .unwrap_or(0);
        assert!(
            ramp_mesh_len >= 6,
            "curved ramp used FastMeshCar ({ramp_mesh_len})"
        );
        for k in 0..ramp_mesh_len {
            assert_car_state_bits_exact(&car_out[k], &ramp_ref[k], &format!("ramp_mesh {k}"));
        }

        // (d) `FastRollSnaps` prefix resume directly on the curved ramp.
        let ramp_from = ramp_mesh_len / 2;
        let mut ramp_cand = ramp_tape[..ramp_mesh_len].to_vec();
        for c in &mut ramp_cand[ramp_from..] {
            c.throttle = 0.4;
        }
        let ramp_pfx_res = traj.try_roll_fast_mesh_from_guarded(
            &ramp_snap,
            &car_out,
            &snaps,
            &ramp_cand,
            ramp_from,
            &mut pfx_out,
            Some(ramp_from + 1),
            |_| true,
        );
        assert_eq!(ramp_pfx_res, PrefixRoll::Completed);
        let ramp_cand_ref = roll_fresh(ramp_car, &ramp_cand);
        for k in 0..ramp_mesh_len {
            assert_car_state_bits_exact(&pfx_out[k], &ramp_cand_ref[k], &format!("ramp_pfx {k}"));
        }
        assert_eq!(
            traj.try_roll_fast_mesh_from_guarded(
                &ramp_snap,
                &car_out,
                &snaps,
                &ramp_cand,
                ramp_from,
                &mut pfx_out,
                Some(ramp_from + 1),
                |_| false,
            ),
            PrefixRoll::AbortedAtGuard
        );

        // (b) Floor -> curved ramp -> sidewall seamless `FastPlaneCar -> FastMeshCar` promotion.
        let promo_car = make_car(
            Vec3A::new(3540.0, 0.0, 20.0),
            Mat3A::IDENTITY,
            Vec3A::new(1150.0, 0.0, 0.0),
            80.0,
        );
        let promo_snap = make_snap(&traj, promo_car);
        assert!(promo_snap.fast_plane_init.is_some() && promo_snap.fast_mesh_init.is_none());
        let promo_tape = vec![
            Controls {
                throttle: 1.0,
                ..Controls::default()
            };
            55
        ];
        let (_, used_air, completed) = traj.roll_into_guarded(
            &promo_snap,
            &promo_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && !used_air);
        let promo_ref = roll_fresh(promo_car, &promo_tape);
        for k in 0..promo_tape.len() {
            assert_car_state_bits_exact(&car_out[k], &promo_ref[k], &format!("promo_55 {k}"));
        }
        let (_, _, completed) = traj.roll_into_guarded(
            &promo_snap,
            &promo_tape[..16],
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed);
        assert!(select_plane_for_pos(car_out[15].phys.pos).is_none());
        assert_eq!(snaps.mesh.len(), 16, "promoted plane snaps to mesh snaps");
        assert!(snaps.plane.is_empty() && snaps.air.is_empty());
        for k in 0..16 {
            assert_car_state_bits_exact(&car_out[k], &promo_ref[k], &format!("promo_16 {k}"));
        }
        let mut promo_cand = promo_tape[..16].to_vec();
        for c in &mut promo_cand[8..] {
            c.steer = 0.25;
        }
        assert_eq!(
            traj.try_roll_fast_mesh_from_guarded(
                &promo_snap,
                &car_out,
                &snaps,
                &promo_cand,
                8,
                &mut pfx_out,
                None,
                |_| true,
            ),
            PrefixRoll::Completed
        );
        let promo_cand_ref = roll_fresh(promo_car, &promo_cand);
        for k in 0..16 {
            assert_car_state_bits_exact(&pfx_out[k], &promo_cand_ref[k], &format!("promo_pfx {k}"));
        }

        // Mid-suffix `FastPlaneCar -> FastMeshCar` promotion during prefix resume.
        let suffix_car = make_car(
            Vec3A::new(3520.0, 0.0, 17.01),
            Mat3A::IDENTITY,
            Vec3A::new(600.0, 0.0, 0.0),
            80.0,
        );
        let suffix_snap = make_snap(&traj, suffix_car);
        assert!(suffix_snap.fast_plane_init.is_some());
        let suffix_base = vec![
            Controls {
                throttle: -1.0,
                ..Controls::default()
            };
            20
        ];
        let _ = traj.roll_into_opt_snaps(
            &suffix_snap,
            &suffix_base,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
        );
        assert_eq!(snaps.plane.len(), 20);
        assert!(snaps.mesh.is_empty());
        let mut suffix_cand = suffix_base.clone();
        for c in &mut suffix_cand[4..] {
            c.throttle = 1.0;
            c.boost = true;
        }
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &suffix_snap,
                &car_out,
                &snaps,
                &suffix_cand,
                4,
                &mut pfx_out,
                None,
                |_| true,
            ),
            PrefixRoll::Completed
        );
        assert!(select_plane_for_pos(pfx_out[19].phys.pos).is_none());
        let suffix_ref = roll_fresh(suffix_car, &suffix_cand);
        for k in 0..20 {
            assert_car_state_bits_exact(&pfx_out[k], &suffix_ref[k], &format!("suffix_promo {k}"));
        }

        // (c) Deep goal drives exercising component `local_frame` and `soccar_goal_floors`.
        let goal_wall_car = make_car(
            Vec3A::new(875.0, 5480.0, 320.0),
            basis_from_up_and_fwd(Vec3A::NEG_X, Vec3A::new(0.0, 1.0, 0.2)),
            Vec3A::new(0.0, 500.0, 100.0),
            60.0,
        );
        let goal_wall_snap = make_snap(&traj, goal_wall_car);
        assert!(
            goal_wall_snap.fast_plane_init.is_none() && goal_wall_snap.fast_mesh_init.is_some()
        );
        let goal_tape = vec![
            Controls {
                throttle: 1.0,
                ..Controls::default()
            };
            20
        ];
        let (_, _, completed) = traj.roll_into_guarded(
            &goal_wall_snap,
            &goal_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed);
        let goal_wall_ref = roll_fresh(goal_wall_car, &goal_tape);
        for k in 0..goal_tape.len() {
            assert_car_state_bits_exact(
                &car_out[k],
                &goal_wall_ref[k],
                &format!("goal_sidewall {k}"),
            );
        }
        let goal_mesh_len = (1..=goal_tape.len())
            .rev()
            .find(|&n| {
                let _ = traj.roll_into_guarded(
                    &goal_wall_snap,
                    &goal_tape[..n],
                    false,
                    &mut car_out,
                    None,
                    Some(&mut snaps),
                    None,
                    |_, _| true,
                );
                snaps.mesh.len() == n
            })
            .unwrap_or(0);
        assert!(
            goal_mesh_len >= 10,
            "goal sidewall used FastMeshCar ({goal_mesh_len})"
        );

        let goal_floor_car = make_car(
            Vec3A::new(-180.0, 5450.0, 25.0),
            basis_from_up_and_fwd(Vec3A::new(0.0, -0.039, 0.999), Vec3A::new(0.4, 0.9, 0.0)),
            Vec3A::new(250.0, 550.0, 0.0),
            60.0,
        );
        let goal_floor_snap = make_snap(&traj, goal_floor_car);
        assert!(
            goal_floor_snap.fast_plane_init.is_none() && goal_floor_snap.fast_mesh_init.is_some()
        );
        let (_, _, completed) = traj.roll_into_guarded(
            &goal_floor_snap,
            &goal_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed);
        let goal_floor_ref = roll_fresh(goal_floor_car, &goal_tape);
        for k in 0..goal_tape.len() {
            assert_car_state_bits_exact(
                &car_out[k],
                &goal_floor_ref[k],
                &format!("goal_floor {k}"),
            );
        }
    }

    #[test]
    fn traj_arena_fast_pads_and_prefix_resume_match_bullet_bit_exact() {
        use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_pads traj_refine test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        let world = soccar_static_world().expect("soccar static world");

        let assert_ball_bits = |a: &BallState, b: &BallState, tag: &str| {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "{tag} ball pos"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "{tag} ball vel"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "{tag} ball ang_vel"
            );
            assert_eq!(a.activation_state, b.activation_state, "{tag} ball act");
            assert_eq!(
                a.deactivation_time.to_bits(),
                b.deactivation_time.to_bits(),
                "{tag} ball deact"
            );
        };
        let roll_fresh_pads = |car: CarState,
                               ball: BallState,
                               cooldowns: &[f32; MAX_PADS],
                               tape: &[Controls]|
         -> (Vec<CarState>, Vec<BallState>) {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = true;
            let mut arena = Arena::new_with_config(cfg);
            for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
                arena.step_tick();
            }
            arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.set_ball_state(ball);
            arena.seed_car_state(0, car);
            arena.refresh_car_sticky_gate(0);
            for (idx, &cd) in cooldowns[..SOCCAR_NUM_PADS].iter().enumerate() {
                arena.set_boost_pad_state(
                    idx,
                    BoostPadState {
                        cooldown: cd,
                        ..BoostPadState::default()
                    },
                );
            }
            let mut cars = Vec::with_capacity(tape.len());
            let mut balls = Vec::with_capacity(tape.len());
            for c in tape {
                arena.set_car_controls(0, restore::controls(c));
                arena.step_tick();
                cars.push(*arena.get_car_state(0));
                balls.push(*arena.get_ball_state());
            }
            (cars, balls)
        };
        let make_pad_snap = |traj: &TrajArena,
                             car: CarState,
                             ball: BallState,
                             cooldowns: [f32; MAX_PADS]|
         -> FrameSnap {
            let fast_plane_init = select_plane_for_pos(car.phys.pos)
                .map(|plane| FastPlaneCar::new(car, &traj.fast_plane_cfg, plane));
            let fast_mesh_init = if fast_plane_init.is_none() {
                FastMeshCar::new_refreshed(car, &traj.fast_plane_cfg, world)
            } else {
                None
            };
            FrameSnap {
                car,
                sim_tick: 0,
                extra_hit_age: None,
                ball,
                pads: cooldowns,
                n_pads: SOCCAR_NUM_PADS,
                use_pads: true,
                check_pad_mask: (1u64 << SOCCAR_NUM_PADS) - 1,
                fast_plane_init,
                fast_mesh_init,
            }
        };

        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        let zero_cds = [0.0f32; MAX_PADS];
        let mut car_out = Vec::new();
        let mut ball_out = Vec::new();
        let mut pfx_car = Vec::new();
        let mut pfx_ball = Vec::new();
        let mut snaps = FastRollSnaps::with_capacity(32);

        // 1. Small pad pickup (`pad 14` at `(0, -1024, 70)`) with `check_ball == true` + exact ball
        //    cache + `try_roll_prefix_guarded` before and after pickup.
        let mut small_car = CarState::DEFAULT;
        small_car.phys.pos = Vec3A::new(0.0, -1024.0 - 220.0, 17.01);
        small_car.phys.vel = Vec3A::new(0.0, 1100.0, 0.0);
        small_car.phys.rot_mat = Mat3A::from_rotation_z(FRAC_PI_2);
        small_car.set_contact_flags(true, [true; 4]);
        small_car.boost = 45.0;
        let mut bouncing_ball = BallState::DEFAULT;
        bouncing_ball.phys.pos = Vec3A::new(260.0, -1024.0, 105.0);
        bouncing_ball.phys.vel = Vec3A::new(0.0, 0.0, -400.0);
        let small_snap = make_pad_snap(&traj, small_car, bouncing_ball, zero_cds);
        let small_tape = vec![
            Controls {
                throttle: 1.0,
                boost: true,
                ..Controls::default()
            };
            20
        ];
        let (ball_end, used_air, completed) = traj.roll_into_guarded(
            &small_snap,
            &small_tape,
            true,
            &mut car_out,
            Some(&mut ball_out),
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && !used_air);
        assert_eq!(snaps.plane.len(), 20);
        assert_eq!(snaps.pads.len(), 20);
        assert!(snaps.pads_checked);
        assert!(snaps.ball_clear_exact);
        assert!(snaps.pads[19].picked_up_any());
        assert!(car_out.windows(2).any(|w| w[1].boost > w[0].boost));
        let (ref_cars, ref_balls) =
            roll_fresh_pads(small_car, bouncing_ball, &zero_cds, &small_tape);
        for k in 0..20 {
            assert_car_state_bits_exact(&car_out[k], &ref_cars[k], &format!("small_pad {k}"));
            assert_ball_bits(&ball_out[k], &ref_balls[k], &format!("small_pad {k}"));
        }
        assert_ball_bits(&ball_end, &ref_balls[19], "small_pad ball_end");

        for (tag, from_step, boost_tail) in
            [("before_pickup", 3usize, true), ("after_pickup", 10, false)]
        {
            let mut cand = small_tape.clone();
            for c in &mut cand[from_step..] {
                c.throttle = 0.25;
                c.boost = boost_tail;
            }
            let (res, pfx_ball_end) = traj.try_roll_prefix_guarded::<false, _>(
                &small_snap,
                &car_out,
                &snaps,
                &cand,
                from_step,
                &mut pfx_car,
                Some(&mut pfx_ball),
                Some(12),
                |_, b0| b0.is_some(),
            );
            assert_eq!(res, PrefixRoll::Completed, "{tag}");
            let (rc, rb) = roll_fresh_pads(small_car, bouncing_ball, &zero_cds, &cand);
            assert_eq!(pfx_ball.len(), 20);
            for k in 0..20 {
                assert_car_state_bits_exact(&pfx_car[k], &rc[k], &format!("{tag} {k}"));
                assert_ball_bits(&pfx_ball[k], &rb[k], &format!("{tag} {k}"));
            }
            assert_ball_bits(&pfx_ball_end, &rb[19], &format!("{tag} end"));
        }

        // 2. Big pad pickup (`pad 15` at `(-3584, 0, 73)`) via `FastMeshCar` + `FastBoostPads`.
        let mut big_car = CarState::DEFAULT;
        big_car.phys.pos = Vec3A::new(-3620.0, -250.0, 17.01);
        big_car.phys.vel = Vec3A::new(0.0, 1100.0, 0.0);
        big_car.phys.rot_mat = Mat3A::from_rotation_z(FRAC_PI_2);
        big_car.set_contact_flags(true, [true; 4]);
        big_car.boost = 20.0;
        let big_snap = make_pad_snap(&traj, big_car, parked_ball(), zero_cds);
        assert!(big_snap.fast_plane_init.is_none() && big_snap.fast_mesh_init.is_some());
        let (_, used_air, completed) = traj.roll_into_guarded(
            &big_snap,
            &small_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && !used_air);
        assert_eq!(snaps.mesh.len(), 20);
        assert_eq!(snaps.pads.len(), 20);
        assert!(snaps.pads_checked && snaps.pads[19].picked_up_any());
        assert!(car_out.iter().any(|s| s.boost == 100.0));
        let (big_ref, _) = roll_fresh_pads(big_car, parked_ball(), &zero_cds, &small_tape);
        for k in 0..20 {
            assert_car_state_bits_exact(&car_out[k], &big_ref[k], &format!("big_pad_mesh {k}"));
        }

        // 3. Low airborne `FreeAirCar` small pad pickup.
        let mut air_car = CarState::DEFAULT;
        air_car.phys.pos = Vec3A::new(0.0, -1024.0 - 190.0, 120.0);
        air_car.phys.vel = Vec3A::new(0.0, 1100.0, 80.0);
        air_car.phys.rot_mat = Mat3A::from_rotation_z(FRAC_PI_2);
        air_car.set_contact_flags(false, [false; 4]);
        air_car.boost = 30.0;
        let air_snap = make_pad_snap(&traj, air_car, parked_ball(), zero_cds);
        let air_tape = vec![
            Controls {
                boost: true,
                ..Controls::default()
            };
            12
        ];
        let (_, used_air, completed) = traj.roll_into_guarded(
            &air_snap,
            &air_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed && used_air);
        assert_eq!(snaps.air.len(), 12);
        assert_eq!(snaps.pads.len(), 12);
        assert!(snaps.pads_checked && snaps.pads[11].picked_up_any());
        let (air_ref, _) = roll_fresh_pads(air_car, parked_ball(), &zero_cds, &air_tape);
        for k in 0..12 {
            assert_car_state_bits_exact(&car_out[k], &air_ref[k], &format!("air_pad {k}"));
        }

        // 4. Full-boost (`100.0`) overlap retention, then drain pickup and prefix resume.
        let mut full_car = CarState::DEFAULT;
        full_car.phys.pos = Vec3A::new(-3584.0 + 135.0, 135.0, 19.0);
        full_car.phys.vel = Vec3A::new(300.0, 300.0, 0.0);
        full_car.phys.rot_mat = Mat3A::from_rotation_z(FRAC_PI_4);
        full_car.set_contact_flags(true, [true; 4]);
        full_car.boost = 100.0;
        full_car.is_boosting = false;
        let full_snap = make_pad_snap(&traj, full_car, parked_ball(), zero_cds);
        assert!(full_snap.fast_plane_init.is_some());
        let no_boost_tape = vec![
            Controls {
                throttle: 0.5,
                ..Controls::default()
            };
            20
        ];
        let (_, _, completed) = traj.roll_into_guarded(
            &full_snap,
            &no_boost_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            None,
            |_, _| true,
        );
        assert!(completed);
        assert_eq!(snaps.plane.len(), 20);
        assert!(!snaps.pads_checked && snaps.pads.is_empty());

        let mut late_boost_tape = no_boost_tape;
        for c in &mut late_boost_tape[6..] {
            c.boost = true;
        }
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &full_snap,
                &car_out,
                &snaps,
                &late_boost_tape,
                6,
                &mut pfx_car,
                None,
                |_| true,
            ),
            PrefixRoll::Fallback
        );

        let mut snaps_b = FastRollSnaps::with_capacity(20);
        let (_, _, completed) = traj.roll_into_guarded(
            &full_snap,
            &late_boost_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps_b),
            None,
            |_, _| true,
        );
        assert!(completed);
        assert_eq!(snaps_b.plane.len(), 20);
        assert_eq!(snaps_b.pads.len(), 20);
        assert!(snaps_b.pads_checked);
        assert_ne!(snaps_b.pads[5].touching_mask(), 0, "retained pad at tick 5");
        assert!(snaps_b.pads[19].picked_up_any(), "picked up after drain");
        let (late_ref, _) = roll_fresh_pads(full_car, parked_ball(), &zero_cds, &late_boost_tape);
        for k in 0..20 {
            assert_car_state_bits_exact(
                &car_out[k],
                &late_ref[k],
                &format!("full_boost_retain {k}"),
            );
        }

        let mut late_steer = late_boost_tape;
        for c in &mut late_steer[6..] {
            c.steer = 0.25;
        }
        assert_eq!(
            traj.try_roll_fast_plane_from_guarded(
                &full_snap,
                &car_out,
                &snaps_b,
                &late_steer,
                6,
                &mut pfx_car,
                None,
                |_| true,
            ),
            PrefixRoll::Completed
        );
        let (late_steer_ref, _) = roll_fresh_pads(full_car, parked_ball(), &zero_cds, &late_steer);
        for k in 0..20 {
            assert_car_state_bits_exact(
                &pfx_car[k],
                &late_steer_ref[k],
                &format!("full_boost_pfx {k}"),
            );
        }

        // 5. `l0_stop` falls back on `WantsDeactivation` even when `ball_out.is_none()`.
        let mut approach_car = CarState::DEFAULT;
        approach_car.phys.pos = Vec3A::new(-215.0, 148.0, 17.01);
        approach_car.phys.vel = Vec3A::new(1400.0, -1000.0, 0.0);
        approach_car.set_contact_flags(true, [true; 4]);
        let mut delayed_ball = BallState::DEFAULT;
        delayed_ball.phys.pos = Vec3A::new(0.0, 0.0, rocketsim::consts::ball::REST_Z);
        delayed_ball.phys.vel = Vec3A::new(15.0, 0.0, 0.0);
        delayed_ball.activation_state = ActivationState::Active;
        delayed_ball.deactivation_time = 2.0;
        let approach_snap = FrameSnap {
            car: approach_car,
            sim_tick: 0,
            extra_hit_age: None,
            ball: delayed_ball,
            pads: zero_cds,
            n_pads: 0,
            use_pads: false,
            check_pad_mask: 0,
            fast_plane_init: select_plane_for_pos(approach_car.phys.pos)
                .map(|plane| FastPlaneCar::new(approach_car, &traj.fast_plane_cfg, plane)),
            fast_mesh_init: None,
        };
        let approach_tape = vec![Controls::default(); 8];
        let mut guard_calls = 0usize;
        let (_, _, completed) = traj.roll_into_guarded(
            &approach_snap,
            &approach_tape,
            false,
            &mut car_out,
            None,
            Some(&mut snaps),
            Some(4),
            |_, ball0| {
                assert!(ball0.is_none());
                guard_calls += 1;
                false
            },
        );
        assert!(!completed);
        assert_eq!(guard_calls, 1);
        assert!(snaps.plane.is_empty() && snaps.mesh.is_empty());
        assert_eq!(car_out.len(), 4);
        let (approach_ref, _) =
            roll_fresh_pads(approach_car, delayed_ball, &zero_cds, &approach_tape[..4]);
        for k in 0..4 {
            assert_car_state_bits_exact(&car_out[k], &approach_ref[k], &format!("l0_deact {k}"));
        }
    }

    #[test]
    fn arena_snapshot_bullet_reuse_matches_fresh_arena_bit_exact() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping arena_snapshot traj_refine test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let assert_ball_bits = |a: &BallState, b: &BallState, tag: &str| {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits),
                "{tag} ball pos"
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits),
                "{tag} ball vel"
            );
            assert_eq!(
                a.phys.ang_vel.to_array().map(f32::to_bits),
                b.phys.ang_vel.to_array().map(f32::to_bits),
                "{tag} ball ang_vel"
            );
            assert_eq!(
                a.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.x_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.x"
            );
            assert_eq!(
                a.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.y_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.y"
            );
            assert_eq!(
                a.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                b.phys.rot_mat.z_axis.to_array().map(f32::to_bits),
                "{tag} ball rot.z"
            );
            assert_eq!(a.activation_state, b.activation_state, "{tag} ball act");
            assert_eq!(
                a.deactivation_time.to_bits(),
                b.deactivation_time.to_bits(),
                "{tag} ball deact"
            );
            assert_eq!(
                a.tick_count_since_kickoff, b.tick_count_since_kickoff,
                "{tag} ball kickoff ticks"
            );
        };
        let roll_fresh_pads = |car: CarState,
                               ball: BallState,
                               cooldowns: &[f32; MAX_PADS],
                               tape: &[Controls]|
         -> (Vec<CarState>, Vec<BallState>) {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = true;
            let mut arena = Arena::new_with_config(cfg);
            for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
                arena.step_tick();
            }
            arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.set_ball_state(ball);
            arena.seed_car_state(0, car);
            arena.refresh_car_sticky_gate(0);
            for (idx, &cd) in cooldowns[..SOCCAR_NUM_PADS].iter().enumerate() {
                arena.set_boost_pad_state(
                    idx,
                    BoostPadState {
                        cooldown: cd,
                        ..BoostPadState::default()
                    },
                );
            }
            let mut cars = Vec::with_capacity(tape.len());
            let mut balls = Vec::with_capacity(tape.len());
            for c in tape {
                arena.set_car_controls(0, restore::controls(c));
                arena.step_tick();
                cars.push(*arena.get_car_state(0));
                balls.push(*arena.get_ball_state());
            }
            (cars, balls)
        };

        let mut traj = TrajArena::new(Hitbox::Octane, Team::Blue);
        // Drive over active small pad 14 `(0, -1024, 70)` and directly into the ball ahead.
        let mut car = CarState::DEFAULT;
        car.phys.pos = Vec3A::new(0.0, -1024.0 - 180.0, 17.01);
        car.phys.vel = Vec3A::new(0.0, 1200.0, 0.0);
        car.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        car.set_contact_flags(true, [true; 4]);
        car.boost = 35.0;
        car.last_extra_hit_tick = Some(restore::EXTRA_HIT_WARMUP_TICKS - 20);
        let mut ball = BallState::DEFAULT;
        ball.phys.pos = Vec3A::new(0.0, -954.0, rocketsim::consts::ball::REST_Z);
        ball.phys.vel = Vec3A::ZERO;
        let mut cooldowns = [0.0f32; MAX_PADS];
        cooldowns[0] = 3.5;
        cooldowns[1] = 1.25;
        let snap = FrameSnap {
            car,
            sim_tick: restore::EXTRA_HIT_WARMUP_TICKS,
            extra_hit_age: Some(20),
            ball,
            pads: cooldowns,
            n_pads: SOCCAR_NUM_PADS,
            use_pads: true,
            check_pad_mask: (1u64 << SOCCAR_NUM_PADS) - 1,
            fast_plane_init: select_plane_for_pos(car.phys.pos)
                .map(|plane| FastPlaneCar::new(car, &traj.fast_plane_cfg, plane)),
            fast_mesh_init: None,
        };

        let steps = 24usize;
        let tape_a = vec![
            Controls {
                throttle: 1.0,
                boost: true,
                ..Controls::default()
            };
            steps
        ];
        let mut tape_b = tape_a.clone();
        for c in &mut tape_b {
            c.steer = 0.25;
        }
        let mut tape_c = tape_a.clone();
        for c in &mut tape_c[8..] {
            c.steer = -0.45;
            c.throttle = 0.8;
        }
        let mut tape_d = tape_a.clone();
        for c in &mut tape_d[5..] {
            c.steer = 0.55;
        }

        let mut base_car = Vec::new();
        let mut base_ball = Vec::new();
        let mut trial_car = Vec::new();
        let mut trial_ball = Vec::new();
        let mut fast_snaps = FastRollSnaps::with_capacity(steps);

        traj.begin_window();

        // 1. Cold setup saves tick-0 `ArenaSnapshot` and exact `[8, 16]` checkpoints.
        let (end_a, _) = traj.roll_into_opt_snaps_ckpts(
            &snap,
            &tape_a,
            true,
            &mut base_car,
            Some(&mut base_ball),
            Some(&mut fast_snaps),
            [8, 16],
        );
        assert!(traj.last_roll_used_bullet(), "ball contact uses Bullet");
        assert!(traj.bullet_cache.pads_valid[0], "tick-0 snapshot cached");
        assert_eq!(traj.bullet_cache.ckpt_count, 2, "saved [8, 16] ckpts");
        assert!(
            base_car.iter().any(|s| s.boost > car.boost),
            "expected boost pad pickup during rollout"
        );
        assert!(
            base_ball[steps - 1].phys.vel.length() > 200.0,
            "expected ball contact impulse during rollout"
        );
        let (ref_car_a, ref_ball_a) = roll_fresh_pads(car, ball, &cooldowns, &tape_a);
        for k in 0..steps {
            assert_car_state_bits_exact(&base_car[k], &ref_car_a[k], &format!("snap_a {k}"));
            assert_eq!(
                base_car[k].last_extra_hit_tick, ref_car_a[k].last_extra_hit_tick,
                "snap_a {k} extra_hit"
            );
            assert_ball_bits(&base_ball[k], &ref_ball_a[k], &format!("snap_a {k}"));
        }
        assert_ball_bits(&end_a, &ref_ball_a[steps - 1], "snap_a end");

        // 2. Back-to-back tick-0 `ArenaSnapshot` restore on a diverging tape.
        let (end_b, _) = traj.roll_into_opt_snaps(
            &snap,
            &tape_b,
            true,
            &mut trial_car,
            Some(&mut trial_ball),
            None,
        );
        assert!(traj.last_roll_used_bullet());
        let (ref_car_b, ref_ball_b) = roll_fresh_pads(car, ball, &cooldowns, &tape_b);
        for k in 0..steps {
            assert_car_state_bits_exact(&trial_car[k], &ref_car_b[k], &format!("snap_b {k}"));
            assert_eq!(
                trial_car[k].last_extra_hit_tick, ref_car_b[k].last_extra_hit_tick,
                "snap_b {k} extra_hit"
            );
            assert_ball_bits(&trial_ball[k], &ref_ball_b[k], &format!("snap_b {k}"));
        }
        assert_ball_bits(&end_b, &ref_ball_b[steps - 1], "snap_b end");

        // 3. Stage 2 sparse checkpoint restore at `from_step = 8`.
        let (ck_res, end_c) = traj.try_roll_bullet_ckpt_guarded::<false, _>(
            &snap,
            &base_car,
            Some(&base_ball),
            &tape_c,
            8,
            true,
            &mut trial_car,
            Some(&mut trial_ball),
            None,
            |_, _| true,
        );
        assert_eq!(ck_res, PrefixRoll::Completed);
        let (ref_car_c, ref_ball_c) = roll_fresh_pads(car, ball, &cooldowns, &tape_c);
        for k in 0..steps {
            assert_car_state_bits_exact(&trial_car[k], &ref_car_c[k], &format!("ckpt_c {k}"));
            assert_eq!(
                trial_car[k].last_extra_hit_tick, ref_car_c[k].last_extra_hit_tick,
                "ckpt_c {k} extra_hit"
            );
            assert_ball_bits(&trial_ball[k], &ref_ball_c[k], &format!("ckpt_c {k}"));
        }
        assert_ball_bits(&end_c, &ref_ball_c[steps - 1], "ckpt_c end");

        // 4. Stage 1 per-tick prefix snapshot restore at `from_step = 5` (after pad pickup).
        traj.ensure_bullet_prefix::<false>(&snap, &tape_a, 7, true);
        let (pfx_res, end_d) = traj.try_roll_bullet_prefix_guarded::<false, _>(
            &snap,
            &base_car,
            Some(&base_ball),
            &tape_d,
            5,
            true,
            &mut trial_car,
            Some(&mut trial_ball),
            None,
            |_, _| true,
        );
        assert_eq!(pfx_res, PrefixRoll::Completed);
        let (ref_car_d, ref_ball_d) = roll_fresh_pads(car, ball, &cooldowns, &tape_d);
        for k in 0..steps {
            assert_car_state_bits_exact(&trial_car[k], &ref_car_d[k], &format!("pfx_d {k}"));
            assert_eq!(
                trial_car[k].last_extra_hit_tick, ref_car_d[k].last_extra_hit_tick,
                "pfx_d {k} extra_hit"
            );
            assert_ball_bits(&trial_ball[k], &ref_ball_d[k], &format!("pfx_d {k}"));
        }
        assert_ball_bits(&end_d, &ref_ball_d[steps - 1], "pfx_d end");

        // 5. Unquantized `step_tick_probe` run does not pollute the cached exact tick-0 snapshot.
        let mode = traj.roll_into_probe_base(
            &snap,
            &tape_a,
            true,
            &mut trial_car,
            Some(&mut trial_ball),
            &mut fast_snaps,
            [8, 16],
        );
        assert_eq!(mode, ProbeMode::Bullet);
        let (end_a2, _) = traj.roll_into_opt_snaps(
            &snap,
            &tape_a,
            true,
            &mut trial_car,
            Some(&mut trial_ball),
            None,
        );
        for k in 0..steps {
            assert_car_state_bits_exact(&trial_car[k], &ref_car_a[k], &format!("post_probe {k}"));
            assert_eq!(
                trial_car[k].last_extra_hit_tick, ref_car_a[k].last_extra_hit_tick,
                "post_probe {k} extra_hit"
            );
            assert_ball_bits(&trial_ball[k], &ref_ball_a[k], &format!("post_probe {k}"));
        }
        assert_ball_bits(&end_a2, &ref_ball_a[steps - 1], "post_probe end");

        traj.end_window();
        assert!(!traj.bullet_cache.armed);
    }
}
