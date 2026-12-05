//! When the observed throttle, steer, handbrake and boost changes took effect.

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{ActivationState, Arena, BallState, CarControls, CarState, GameMode};

use super::ground_controls::{GroundTarget, refine_ground_controls, rot_err_vec};
use super::jump_timing::WIDE_MIN_SHIFT;
use super::{
    FitContext, GroundSchedule, network_controls, prepare_ball_mode, same_car, seed_car, vec3,
};
use crate::decode::NetworkCar;
use crate::fast_air::{
    BallClearance, ball_can_touch_any_surface, quantize_axis_byte, stock_geometry_index,
};
use crate::fast_mesh::{FastMeshCar, SoccarStaticWorld, soccar_static_world};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};
use crate::infer::FitQuery;

/// Shifts, in ticks later than the midpoint rule, tried for the observed control changes. A client's replay
/// shows another car's control changes up to 40 ticks before their effect and some 24 after it (RESULTS.md,
/// "Client replays: the ground timing fit's shifts").
const SHIFTS: std::ops::RangeInclusive<i64> = -24..=40;

/// Early-exit cost threshold for the shift sweep: `pos * (1/3) + vel/50 + rot/0.02 + ang/0.3 < 0.004`
/// means `< 0.012 UU`, `< 0.2 UU/s`, `< 0.0046 deg`, and `< 0.0012 rad/s` simultaneously.
/// Early exit triggers only after `preferred`, every adjacent shift with `|shift - preferred| <= 1`
/// present in `SHIFTS`, and shift `0` (for the midpoint-rule tie-break) have been evaluated.
const SHIFT_EARLY_EXIT_COST: f32 = 0.004;

/// The longest boost, in midpoint-rule ticks from the frame that shows it on to the one that shows it off, whose
/// release may lie before the network's: RocketSim, like the game, keeps boosting for 0.1 s (12 ticks) after a
/// press however short, and the network's boost is that latched state; four ticks for the frames' quantization.
const LATCH_SPAN: i64 = 16;

/// RocketSim's boost latch, 0.1 s.
const LATCH_TICKS: i64 = 12;

#[derive(Clone, Copy)]
struct TargetUpdate {
    frame: usize,
    tick: i64,
    pos: Vec3A,
    vel: Vec3A,
    ang_vel: Vec3A,
    rot: Option<Quat>,
    boost: Option<f32>,
    chained: bool,
    known_tick: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct TickCtrl {
    pub(super) throttle: f32,
    pub(super) steer: f32,
    pub(super) handbrake: bool,
    pub(super) boost: bool,
}

/// Packs a [`TickCtrl`] into the exact quantized representation read by RocketSim 0.4.0 on the ground.
///
/// RocketSim quantizes `throttle` and `steer` unnegated via `quantize_axis_input` (taking a separate SIMD
/// path when either raw axis is `NaN`), so matching packed keys yield bit-identical steps.
#[inline]
fn pack_quantized_ctrl(c: TickCtrl) -> u32 {
    u32::from(quantize_axis_byte(c.throttle))
        | (u32::from(quantize_axis_byte(c.steer)) << 8)
        | (u32::from(c.handbrake) << 16)
        | (u32::from(c.boost) << 17)
        | (u32::from(c.throttle.is_nan()) << 18)
        | (u32::from(c.steer.is_nan()) << 19)
}

/// Packs `tape` into `out` and returns the FNV-1a hash of the quantized control keys.
#[inline]
fn pack_quantized_tape(tape: &[TickCtrl], out: &mut [u32]) -> u64 {
    debug_assert_eq!(tape.len(), out.len());
    let mut h = 0xcbf29ce484222325u64;
    for (&c, slot) in tape.iter().zip(out.iter_mut()) {
        let v = pack_quantized_ctrl(c);
        *slot = v;
        h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
    }
    h
}

/// Returns `true` when `a` and `b` quantize to the exact same RocketSim 0.4.0 ground controls.
#[inline]
pub(super) fn quantized_tape_eq(a: &[TickCtrl], b: &[TickCtrl]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| pack_quantized_ctrl(x) == pack_quantized_ctrl(y))
}

/// Maximum fast-rollout horizon (ticks) tracked on the stack across `infer/fits/` (`ground_timing`
/// up to 42, `ground_controls` up to 32, `ground_flip` up to 45, `jump_timing` up to 36).
pub(super) const MAX_FAST_BALL_STEPS: usize = 64;

/// Center-to-center car-ball clearance radius (UU) proven strictly above discrete narrowphase and
/// wheel-ray reach for all 7 stock RocketSim presets against an exact RocketSim 0.4.0 ball rollout.
const EXACT_BALL_CLEAR_R: f32 = 200.0;
const EXACT_BALL_CLEAR_R_SQ: f32 = EXACT_BALL_CLEAR_R * EXACT_BALL_CLEAR_R;
const EXACT_BALL_EARLY_REJECT_SQ: f32 = (EXACT_BALL_CLEAR_R - 1.0) * (EXACT_BALL_CLEAR_R - 1.0);

/// Returns `true` when `scratch` is a single-car Soccar arena without active boost pads, so
/// [`FastPlaneCar`] and [`FastMeshCar`] match `Arena::step_tick()` bit-for-bit.
#[inline]
pub(super) fn is_soccar_fast_arena(scratch: &Arena) -> bool {
    scratch.game_mode() == GameMode::Soccar
        && scratch.num_cars() == 1
        && !scratch.mutator_config().boost_pads_enabled
}

/// Returns the cached [`SoccarStaticWorld`] only when `scratch` is eligible for Soccar fast
/// stepping (never querying Soccar meshes for `TheVoid` or multi-car/pad-enabled arenas).
#[inline]
pub(super) fn soccar_world_for(scratch: &Arena) -> Option<&'static SoccarStaticWorld> {
    is_soccar_fast_arena(scratch)
        .then(soccar_static_world)
        .flatten()
}

/// Pure-Rust single-car stepper that starts on [`FastPlaneCar`] inside flat plane interiors and
/// seamlessly promotes to [`FastMeshCar`] (via [`FastMeshCar::new_from_plane`]) on boundary exit,
/// or initializes directly on [`FastMeshCar::new_refreshed`] on backwalls, corners, ramps, and
/// goals.
#[derive(Clone, Copy)]
pub(super) enum FastCar {
    Plane(FastPlaneCar),
    Mesh(FastMeshCar),
}

impl FastCar {
    #[inline]
    pub(super) fn init(
        state: &CarState,
        cfg: &FastPlaneConfig,
        soccar: bool,
        world: Option<&SoccarStaticWorld>,
    ) -> Option<Self> {
        if !soccar || !FastPlaneCar::can_start(state) {
            return None;
        }
        if cfg.within_plane_margin()
            && let Some(plane) = select_plane_for_pos(state.phys.pos)
        {
            return Some(Self::Plane(FastPlaneCar::new(*state, cfg, plane)));
        }
        FastMeshCar::new_refreshed(*state, cfg, world?).map(Self::Mesh)
    }

    #[inline]
    pub(super) const fn state(&self) -> &CarState {
        match self {
            Self::Plane(c) => &c.state,
            Self::Mesh(c) => &c.state,
        }
    }

    #[inline]
    pub(super) fn into_state(self) -> CarState {
        match self {
            Self::Plane(c) => c.state,
            Self::Mesh(c) => c.state,
        }
    }

    #[inline]
    pub(super) fn step_tick(
        &mut self,
        cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        match self {
            Self::Plane(fast) => {
                let prev = *fast;
                if fast.step_tick(cfg, controls) {
                    return true;
                }
                if let Some(w) = world
                    && FastMeshCar::can_start(&prev.state)
                {
                    let mut mesh = FastMeshCar::new_from_plane(prev);
                    if mesh.step_tick(cfg, w, controls) {
                        *self = Self::Mesh(mesh);
                        return true;
                    }
                }
                false
            }
            Self::Mesh(mesh) => world.is_some_and(|w| mesh.step_tick(cfg, w, controls)),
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum BallCacheState {
    Uninit,
    Ready,
    Invalid,
}

/// Zero-extra-arena lazy exact RocketSim 0.4.0 ball trajectory cache reused across candidate
/// rollouts in a fit interval.
///
/// Only populated on the first conservative [`BallClearance`] miss when `near_ball` is `true`,
/// reusing `scratch` directly with car 0 parked permanently demoed at `(0, 20_000, 1000)` so
/// RocketSim stays on the non-`ball_only` 1-car dispatch/solver path without allocating a second
/// [`Arena`].
pub(super) struct ExactBallCache {
    ball: BallState,
    ball_clr: BallClearance,
    max_horizon: usize,
    near_ball: bool,
    eligible: bool,
    state: BallCacheState,
    /// Contiguous valid prefix `0..states.len()` where every tick has finite physics and
    /// `activation_state != ActivationState::WantsDeactivation`.
    states: Vec<BallState>,
}

impl ExactBallCache {
    #[inline]
    pub(super) fn new(
        scratch: &Arena,
        car_state: &CarState,
        ball: BallState,
        max_horizon: usize,
        near_ball: bool,
        can_boost: bool,
        can_jump: bool,
    ) -> Self {
        let is_stock = scratch.num_cars() == 1
            && stock_geometry_index(scratch.cars()[0].get_config()).is_some();
        let default_ball_r = scratch.mutator_config().ball_radius
            <= rocketsim::consts::ball::get_radius(GameMode::Soccar);
        let eligible = near_ball && is_soccar_fast_arena(scratch) && is_stock && default_ball_r;
        let ball_clr = if !near_ball {
            BallClearance::Clear
        } else if !is_stock || !default_ball_r {
            BallClearance::Unknown
        } else {
            match BallClearance::new(car_state, &ball, max_horizon, can_boost, can_jump) {
                // `BallClearance::Clear` uses `car_motion_aabb` (`a_max <= 8500 UU/s^2`), which
                // can underestimate centripetal deflection on curved `FastMeshCar` ramps; while
                // `ball_can_touch_any_surface` (`near_ball`) is `true`, verify realized car
                // positions against the ball's isotropic `Expanding` bound instead.
                BallClearance::Clear => {
                    let bp = ball.phys.pos;
                    let bv = ball.phys.vel;
                    if bp.is_finite() && bv.is_finite() {
                        BallClearance::Expanding {
                            bp,
                            spd: bv.length().min(6000.0),
                        }
                    } else {
                        BallClearance::Unknown
                    }
                }
                other => other,
            }
        };
        let state = if !near_ball {
            BallCacheState::Ready
        } else if !eligible
            || ball.activation_state == ActivationState::WantsDeactivation
            || !ball_phys_finite(&ball)
        {
            BallCacheState::Invalid
        } else {
            BallCacheState::Uninit
        };
        Self {
            ball,
            ball_clr,
            max_horizon,
            near_ball,
            eligible,
            state,
            states: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn matches(
        &self,
        ball: &BallState,
        near_ball: bool,
        required_horizon: usize,
    ) -> bool {
        self.near_ball == near_ball
            && self.max_horizon >= required_horizon
            && self.ball.phys.pos.to_array().map(f32::to_bits)
                == ball.phys.pos.to_array().map(f32::to_bits)
            && self.ball.phys.vel.to_array().map(f32::to_bits)
                == ball.phys.vel.to_array().map(f32::to_bits)
            && self.ball.phys.ang_vel.to_array().map(f32::to_bits)
                == ball.phys.ang_vel.to_array().map(f32::to_bits)
            && self.ball.phys.rot_mat.x_axis.to_array().map(f32::to_bits)
                == ball.phys.rot_mat.x_axis.to_array().map(f32::to_bits)
            && self.ball.phys.rot_mat.y_axis.to_array().map(f32::to_bits)
                == ball.phys.rot_mat.y_axis.to_array().map(f32::to_bits)
            && self.ball.phys.rot_mat.z_axis.to_array().map(f32::to_bits)
                == ball.phys.rot_mat.z_axis.to_array().map(f32::to_bits)
            && self.ball.tick_count_since_kickoff == ball.tick_count_since_kickoff
            && self.ball.activation_state == ball.activation_state
            && self.ball.deactivation_time.to_bits() == ball.deactivation_time.to_bits()
    }

    /// Checks that `positions[step]` (and all prior `positions[..step]` when upgrading lazily to
    /// exact ball clearance) stay strictly clear of the ball with no `WantsDeactivation` tick on
    /// `0..=step`.
    #[inline]
    pub(super) fn check_step(
        &mut self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        positions: &[Vec3A],
        step: usize,
        using_exact: &mut bool,
    ) -> bool {
        if !self.near_ball {
            return true;
        }
        if self.ball.activation_state == ActivationState::WantsDeactivation {
            self.state = BallCacheState::Invalid;
            return false;
        }
        let pos = positions[step];
        if !pos.is_finite() {
            return false;
        }
        if *using_exact {
            return self.check_single_exact(pos, step);
        }
        if self.state == BallCacheState::Ready {
            *using_exact = true;
            return self.check_prefix_exact(positions, step);
        }
        if self.ball_clr.is_clear_at(pos, step) {
            return true;
        }
        if !self.ensure_populated(scratch, ball_parked, positions[0]) {
            return false;
        }
        *using_exact = true;
        self.check_prefix_exact(positions, step)
    }

    fn ensure_populated(
        &mut self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        start_pos: Vec3A,
    ) -> bool {
        match self.state {
            BallCacheState::Ready => return true,
            BallCacheState::Invalid => return false,
            BallCacheState::Uninit => {}
        }
        if !self.eligible
            || !is_soccar_fast_arena(scratch)
            || !start_pos.is_finite()
            || !ball_phys_finite(&self.ball)
        {
            self.state = BallCacheState::Invalid;
            return false;
        }
        if self.ball.phys.pos.abs().max_element() < 100_000.0
            && (start_pos - self.ball.phys.pos).length_squared() <= EXACT_BALL_EARLY_REJECT_SQ
        {
            return false;
        }
        *ball_parked = false;
        scratch.seed_car_state(0, dummy_demoed_car());
        scratch.set_ball_state(BallState::DEFAULT);
        scratch.refresh_car_contact_state(0);
        scratch.clear_persistent_manifolds();
        scratch.set_ball_state(self.ball);
        let b0 = *scratch.get_ball_state();
        if b0.activation_state == ActivationState::WantsDeactivation || !ball_phys_finite(&b0) {
            scratch.refresh_car_contact_state(0);
            scratch.clear_persistent_manifolds();
            self.state = BallCacheState::Invalid;
            return false;
        }
        self.states.clear();
        self.states.reserve(self.max_horizon + 1);
        self.states.push(b0);
        for _ in 0..self.max_horizon {
            scratch.step_tick();
            let bs = *scratch.get_ball_state();
            if bs.activation_state == ActivationState::WantsDeactivation || !ball_phys_finite(&bs) {
                break;
            }
            self.states.push(bs);
        }
        // Leave `scratch`'s ball restored at `self.ball` with refreshed broadphase AABBs and zero
        // stale manifolds so any subsequent Bullet fallback starts cleanly.
        scratch.set_ball_state(self.ball);
        scratch.refresh_car_contact_state(0);
        scratch.clear_persistent_manifolds();
        self.state = BallCacheState::Ready;
        true
    }

    #[inline]
    fn check_prefix_exact(&self, positions: &[Vec3A], step: usize) -> bool {
        let Some(slice) = self.states.get(..=step) else {
            return false;
        };
        for (&pos, bs) in positions[..=step].iter().zip(slice.iter()) {
            if bs.activation_state == ActivationState::WantsDeactivation
                || !pos.is_finite()
                || (pos - bs.phys.pos).length_squared() <= EXACT_BALL_CLEAR_R_SQ
            {
                return false;
            }
        }
        true
    }

    #[inline]
    fn check_single_exact(&self, pos: Vec3A, step: usize) -> bool {
        self.states.get(step).is_some_and(|bs| {
            bs.activation_state != ActivationState::WantsDeactivation
                && pos.is_finite()
                && (pos - bs.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
        })
    }

    #[cfg(test)]
    pub(super) fn is_populated(&self) -> bool {
        self.state == BallCacheState::Ready && !self.states.is_empty()
    }

    #[cfg(test)]
    pub(super) fn is_invalid(&self) -> bool {
        self.state == BallCacheState::Invalid
    }

    #[cfg(test)]
    pub(super) fn exact_len(&self) -> usize {
        self.states.len()
    }
}

/// Rolls `fast` forward over `tape`, seamlessly promoting `FastPlaneCar -> FastMeshCar` on plane
/// exit and checking ball clearance at ticks `0..=tape.len()` via `ball_cache`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn roll_fast_ground(
    mut fast: FastCar,
    fast_cfg: &FastPlaneConfig,
    world: Option<&SoccarStaticWorld>,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    ball_cache: &mut ExactBallCache,
    tape: &[TickCtrl],
    mut on_step: impl FnMut(usize, &CarState),
) -> Option<FastCar> {
    if tape.len() > MAX_FAST_BALL_STEPS {
        return None;
    }
    let mut positions = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
    positions[0] = fast.state().phys.pos;
    let mut using_exact = false;
    if !ball_cache.check_step(scratch, ball_parked, &positions, 0, &mut using_exact) {
        return None;
    }
    for (k, c) in tape.iter().enumerate() {
        let ctrl = CarControls {
            throttle: c.throttle,
            steer: c.steer,
            handbrake: c.handbrake,
            boost: c.boost,
            ..CarControls::default()
        };
        if !fast.step_tick(fast_cfg, world, ctrl) {
            return None;
        }
        let step = k + 1;
        positions[step] = fast.state().phys.pos;
        if !ball_cache.check_step(scratch, ball_parked, &positions, step, &mut using_exact) {
            return None;
        }
        on_step(k, fast.state());
    }
    Some(fast)
}

/// Sweeps `SHIFTS` outward from `preferred`, returning `(chosen_shift, chosen_cost, recorded_shift)`.
///
/// Early exit fires only after evaluating `preferred`, all adjacent shifts `preferred ± 1` inside
/// `SHIFTS`, and shift `0`, once the best finite cost so far is strictly below
/// [`SHIFT_EARLY_EXIT_COST`]. Preserves the midpoint-rule (`shift == 0`) tie-break unless another
/// shift improves by more than `1e-6`.
fn sweep_shifts(
    preferred: i64,
    target_chained: bool,
    mut eval_shift: impl FnMut(i64) -> f32,
) -> Option<(i64, f32, Option<i64>)> {
    const NUM_SHIFTS: usize = 65;
    let mut ordered_shifts = [0i64; NUM_SHIFTS];
    for (idx, s) in SHIFTS.enumerate() {
        ordered_shifts[idx] = s;
    }
    ordered_shifts.sort_by_key(|&s| (s.abs_diff(preferred), s.unsigned_abs(), s));

    let pref_minus = preferred.checked_sub(1).filter(|s| SHIFTS.contains(s));
    let pref_center = SHIFTS.contains(&preferred).then_some(preferred);
    let pref_plus = preferred.checked_add(1).filter(|s| SHIFTS.contains(s));
    let mut checked_minus = pref_minus.is_none();
    let mut checked_center = pref_center.is_none();
    let mut checked_plus = pref_plus.is_none();

    let mut costs = [(0i64, 0.0f32); NUM_SHIFTS];
    let mut evaluated_count = 0usize;
    let mut zero_idx: Option<usize> = None;
    let mut best_cost = f32::INFINITY;

    for &shift in &ordered_shifts {
        let cost = eval_shift(shift);
        if shift == 0 {
            zero_idx = Some(evaluated_count);
        }
        if Some(shift) == pref_minus {
            checked_minus = true;
        }
        if Some(shift) == pref_center {
            checked_center = true;
        }
        if Some(shift) == pref_plus {
            checked_plus = true;
        }
        if cost.is_finite() && cost < best_cost {
            best_cost = cost;
        }
        costs[evaluated_count] = (shift, cost);
        evaluated_count += 1;
        if checked_minus
            && checked_center
            && checked_plus
            && best_cost.is_finite()
            && best_cost < SHIFT_EARLY_EXIT_COST
        {
            // Always ensure shift 0 is evaluated before stopping so the midpoint-rule
            // tie-break (and `zero_cost` / `recorded_shift` when `target_chained`) stay exact.
            if zero_idx.is_none() {
                let c0 = eval_shift(0);
                zero_idx = Some(evaluated_count);
                costs[evaluated_count] = (0, c0);
                evaluated_count += 1;
            }
            break;
        }
    }
    // The midpoint rule (shift 0) unless another shift is strictly better.
    let mut best = zero_idx?;
    let zero_cost = costs[best].1;
    for (i, &(_, cost)) in costs[..evaluated_count].iter().enumerate() {
        if cost < costs[best].1 - 1e-6 {
            best = i;
        }
    }
    let chosen = costs[best];
    let rec = (target_chained && chosen.1 < zero_cost - 1e-6).then_some(chosen.0);
    Some((chosen.0, chosen.1, rec))
}

#[derive(Clone, Copy)]
struct BoolPattern {
    start: bool,
    s1: usize,
    s2: usize,
    is_pulse: bool,
}

impl BoolPattern {
    fn at(self, k: usize) -> bool {
        if k < self.s1 || k >= self.s2 {
            self.start
        } else {
            !self.start
        }
    }
}

/// Generates constant, single-switch, and optional coarse 2-switch pulse patterns of length `n`.
fn switch_patterns(n: usize, with_pulses: bool) -> Vec<BoolPattern> {
    let mut patterns = Vec::with_capacity(2 * n + 20);
    patterns.push(BoolPattern {
        start: false,
        s1: n,
        s2: n,
        is_pulse: false,
    });
    patterns.push(BoolPattern {
        start: true,
        s1: n,
        s2: n,
        is_pulse: false,
    });
    for k in 1..n {
        patterns.push(BoolPattern {
            start: false,
            s1: k,
            s2: n,
            is_pulse: false,
        });
        patterns.push(BoolPattern {
            start: true,
            s1: k,
            s2: n,
            is_pulse: false,
        });
    }
    if with_pulses && n >= 4 {
        let mut s1 = 1;
        while s1 + 2 < n {
            let mut s2 = s1 + 2;
            while s2 < n {
                patterns.push(BoolPattern {
                    start: false,
                    s1,
                    s2,
                    is_pulse: true,
                });
                patterns.push(BoolPattern {
                    start: true,
                    s1,
                    s2,
                    is_pulse: true,
                });
                s2 += 2;
            }
            s1 += 2;
        }
    }
    patterns
}

/// A control change is first seen in the frame after it happened, and each frame's state is 0-4 ticks older
/// than its time, so the change tick is uncertain by several ticks per event. For a car on a surface (floor,
/// wall, ramp or ceiling) with an update at `index`, one shift of every control switch (relative to the
/// midpoint rule) is chosen by simulating the span to the second next update in a scratch arena and comparing
/// angular velocity (per 0.3 rad/s) and velocity (per 50 UU/s) with it; the schedule covers the interval to
/// the next update. The scratch arena has the simulation's ball at this update, so a touch near it is simulated
/// (refusing within 400 UU of the ball, as before, left a third of the changes of a bot match to the rule;
/// RESULTS.md, "Inputs between frames"); other cars are not modelled. A boost the frames show for no longer than
/// RocketSim's 0.1 s latch (`LATCH_SPAN`) may have been released at any tick of it: the release only changes the
/// simulation through the throttle (RocketSim drives at full throttle while the boost control is down), so with
/// the chosen shift an earlier release in the span is taken when it fits strictly better (bots release the boost
/// with a throttle change). Refused without chained update ticks for
/// both later updates, with a withheld or inactive frame, an action counter change, an action in progress, or no
/// control change that a shift moves into the span.
pub(in crate::infer) fn fit_ground_timing(
    ctx: FitContext,
    query: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    car_shift: Option<i64>,
) -> Option<GroundSchedule> {
    let FitQuery {
        index,
        car,
        state,
        ticks_before,
        now: now_tick,
        ball,
        ..
    } = *query;
    let frames = ctx.frames;
    let ticks = ctx.ticks?;
    if !ctx.in_play(index) || !state.is_on_ground() {
        return None;
    }
    let same_car = same_car(car);
    let counters = |c: &NetworkCar| {
        [
            c.inputs.jump_active_raw.as_ref().map(|v| v.value),
            c.inputs.double_jump_active_raw.as_ref().map(|v| v.value),
            c.inputs.dodge_active_raw.as_ref().map(|v| v.value),
            c.inputs.flip_car_active_raw.as_ref().map(|v| v.value),
        ]
    };
    let a_counters = counters(car);
    if a_counters.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let t_a = ctx.timeline(index) - ticks_before as i64;
    let needed = if ctx.fit_on_next_update { 1 } else { 2 };
    let mut found: Vec<TargetUpdate> = Vec::new();
    for g in index + 1..=(index + 40).min(frames.len() - 1) {
        if ctx.timeline(g) - t_a > 36 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            return None;
        }
        let other = frames[g].cars.iter().find(&same_car)?;
        if counters(other) != a_counters {
            return None;
        }
        let at = |f: FrameIndex| f.get() == g;
        let b = &other.body;
        let (Some(p), Some(v), Some(w)) = (
            b.position.as_ref().filter(|x| at(x.frame)),
            b.linear_velocity.as_ref().filter(|x| at(x.frame)),
            b.angular_velocity_raw.as_ref().filter(|x| at(x.frame)),
        ) else {
            continue;
        };
        let gap = (ctx.timeline(g) - ctx.timeline(g - 1)).max(0);
        let (before, chained, known_tick) =
            if let Some(&t) = ticks.cars.get(&(car.life, FrameIndex(g as u32))) {
                (i64::from(t).min(gap), true, true)
            } else if ctx.fit_on_next_update {
                if let Some(t) = ticks.car_median[g] {
                    (i64::from(t).min(gap), false, true)
                } else {
                    (gap / 2, false, false)
                }
            } else {
                continue;
            };
        let rot = b
            .rotation
            .as_ref()
            .filter(|x| at(x.frame))
            .map(|r| {
                let [x, y, z, w] = r.value;
                Quat::from_xyzw(x, y, z, w)
            })
            .filter(|q| q.is_finite() && q.length_squared() > 0.5)
            .map(Quat::normalize);
        let boost = if car_shift.is_some_and(|s| s >= WIDE_MIN_SHIFT) {
            None
        } else {
            other
                .boost
                .as_ref()
                .filter(|x| at(x.frame))
                .map(|x| x.value)
                .filter(|&tb| tb.is_finite() && tb <= state.boost + 0.5)
        };
        found.push(TargetUpdate {
            frame: g,
            tick: ctx.timeline(g) - before,
            pos: vec3(p.value),
            vel: vec3(v.value),
            ang_vel: vec3(w.value) * 0.01,
            rot,
            boost,
            chained,
            known_tick,
        });
        if found.len() == needed {
            break;
        }
    }
    if found.len() < needed {
        return None;
    }
    let first_upd = found[0];
    let target = if ctx.fit_on_next_update {
        first_upd
    } else {
        found[1]
    };
    let t_b = first_upd.tick;
    let last_frame = target.frame;
    let t_c = target.tick;
    let target_pos = target.pos;
    let target_vel = target.vel;
    let target_ang = target.ang_vel;
    let target_rot = target.rot;
    let target_boost = target.boost;
    let target_chained = target.chained;
    let target_known_tick = target.known_tick;
    let (ticks_ab, ticks_ac) = (t_b - t_a, t_c - t_a);
    if ticks_ab < 1 || (ticks_ac <= ticks_ab && !ctx.fit_on_next_update) || ticks_ac > 24 {
        return None;
    }
    // If a takeoff impulse already happened by `last_frame` and its jump counter arrives one frame later,
    // defer to `fit_jump_timing`.
    if ctx.fit_on_next_update
        && (target_vel - state.phys.vel).dot(state.phys.rot_mat.z_axis) > 150.0
    {
        let mut g = last_frame + 1;
        while g < frames.len() && ctx.timeline(g) <= t_c + 4 {
            if let Some(other) = frames[g].cars.iter().find(&same_car)
                && other.inputs.jump_active_raw.as_ref().map(|v| v.value) != a_counters[0]
            {
                return None;
            }
            g += 1;
        }
    }
    // The observed controls of the frames around the span, at their midpoint-rule switch ticks.
    // Tick-based lookback/lookahead keeps 120fps replays aligned with 30fps ones.
    let mut entries: Vec<(i64, f32, f32, bool, bool)> = Vec::new();
    let mut first = index.saturating_sub(3);
    while first > 0 && t_a - ctx.timeline(first) < 12 {
        first -= 1;
    }
    let mut last = (last_frame + 1).min(frames.len() - 1);
    while last + 1 < frames.len() && ctx.timeline(last) - t_c < 4 {
        last += 1;
    }
    // A car that lags: every earlier frame a shift can move into the span, and the one before the earliest (the
    // controls in effect before it). The later frames stay at the one after the span: reading every frame a
    // negative shift can move into it took the host's labels away from the true inputs (RESULTS.md, "The code
    // review's findings").
    if car_shift.is_some_and(|s| s >= WIDE_MIN_SHIFT) {
        while first > 0 && ctx.control_change_tick(first) + SHIFTS.end() >= t_a {
            first -= 1;
        }
    }
    for g in first..=last {
        if !ctx.in_play(g) {
            continue;
        }
        let Some(other) = frames[g].cars.iter().find(&same_car) else {
            continue;
        };
        let controls = network_controls(other);
        let entry = (
            ctx.control_change_tick(g),
            controls.throttle,
            controls.steer,
            controls.handbrake,
            controls.boost,
        );
        if entries.last().is_none_or(|prev| {
            prev.1.to_bits() != entry.1.to_bits()
                || prev.2.to_bits() != entry.2.to_bits()
                || prev.3 != entry.3
                || prev.4 != entry.4
        }) {
            entries.push(entry);
        }
    }
    let own = network_controls(car);
    let own_entry = (t_a, own.throttle, own.steer, own.handbrake, own.boost);
    // A switch that a shift moves into the span: a frame whose controls differ from the frame before it.
    let changes = entries.windows(2).any(|w| {
        w[1].0 + SHIFTS.end() >= t_a
            && w[1].0 + SHIFTS.start() <= t_c
            && ((w[0].1 - w[1].1).abs() > 0.1
                || (w[0].2 - w[1].2).abs() > 0.1
                || w[0].3 != w[1].3
                || w[0].4 != w[1].4)
    });
    // Check nearby handbrake / boost activity for independent channel timing.
    // Tighten to a local window around the shifted span so we never invent handbrake/boost on plain driving.
    let shift_hint = car_shift.unwrap_or(0);
    let hb_lo = t_a - shift_hint - 6;
    let hb_hi = t_c - shift_hint + 6;
    let bst_lo = t_a - shift_hint - 10;
    let bst_hi = t_c - shift_hint + 10;
    let mut edge_first = first;
    while edge_first > 0 && ctx.timeline(edge_first) > bst_lo.min(hb_lo) {
        edge_first -= 1;
    }
    let mut edge_last = last;
    while edge_last + 1 < frames.len() && ctx.timeline(edge_last) < bst_hi.max(hb_hi) {
        edge_last += 1;
    }
    let mut any_hb_on = false;
    let mut any_boost_on = false;
    let mut any_boost_off = false;
    let mut first_boost_raw: Option<u8> = None;
    let mut boost_counter_changed = false;
    if ctx.fit_on_next_update {
        for g in edge_first..=edge_last {
            if !ctx.in_play(g) || ctx.withheld(g) {
                continue;
            }
            let Some(other) = frames[g].cars.iter().find(&same_car) else {
                continue;
            };
            let tg = ctx.timeline(g);
            let c = network_controls(other);
            if tg >= hb_lo && tg <= hb_hi {
                any_hb_on |= c.handbrake;
            }
            if tg >= bst_lo && tg <= bst_hi {
                any_boost_on |= c.boost;
                any_boost_off |= !c.boost;
                if let Some(raw) = other.inputs.boost_active_raw.as_ref().map(|v| v.value) {
                    if let Some(prev) = first_boost_raw {
                        if prev != raw {
                            boost_counter_changed = true;
                        }
                    } else {
                        first_boost_raw = Some(raw);
                    }
                }
            }
        }
    }
    // Only refine handbrake when the network actually shows handbrake in or right next to this interval.
    let can_refine_hb = ctx.fit_on_next_update && any_hb_on;
    let can_refine_boost = ctx.fit_on_next_update
        && state.boost > 0.5
        && ((any_boost_on && any_boost_off) || boost_counter_changed);
    if !ctx.fit_on_next_update && !changes {
        return None;
    }
    let controls_at = |shift: i64, tau: i64| {
        let i = entries.partition_point(|e| e.0 + shift <= tau);
        if i == 0 { own_entry } else { entries[i - 1] }
    };
    let pos_weight = if target_known_tick { 1.0 / 3.0 } else { 0.0 };
    // The scratch arena holds this car and the ball as the simulation has it; other cars are not modelled.
    let scratch_ball = ball;
    let max_horizon = ticks_ac as usize
        + if can_refine_hb || can_refine_boost {
            18
        } else {
            0
        };
    let can_boost = can_refine_boost
        || can_refine_hb
        || state.is_boosting
        || own.boost
        || entries.iter().any(|e| e.4);
    let near_ball = ball_can_touch_any_surface(state, &scratch_ball, max_horizon, can_boost, false);
    prepare_ball_mode(scratch, ball_parked, near_ball.then_some(scratch_ball));
    let fast_cfg = FastPlaneConfig::for_config(*scratch.cars()[0].get_config());
    let soccar_fast = is_soccar_fast_arena(scratch);
    let world = soccar_world_for(scratch);
    let mut ball_cache = ExactBallCache::new(
        scratch,
        state,
        scratch_ball,
        max_horizon,
        near_ball,
        can_boost,
        false,
    );
    let fast_init = FastCar::init(state, &fast_cfg, soccar_fast, world);
    let eval_tape = |scratch: &mut Arena,
                     ball_parked: &mut bool,
                     ball_cache: &mut ExactBallCache,
                     tape: &[TickCtrl]|
     -> (f32, f32) {
        let fast_end = fast_init.and_then(|init| {
            roll_fast_ground(
                init,
                &fast_cfg,
                world,
                scratch,
                ball_parked,
                ball_cache,
                tape,
                |_, _| {},
            )
            .map(FastCar::into_state)
        });
        let end = if let Some(st) = fast_end {
            st
        } else {
            if near_ball {
                scratch.set_ball_state(scratch_ball);
            }
            seed_car(scratch, *state, now_tick);
            for c in tape {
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
            }
            *scratch.get_car_state(0)
        };
        let phys = (end.phys.pos - target_pos).length() * pos_weight
            + (end.phys.vel - target_vel).length() / 50.0
            + rot_err_vec(&end.phys.rot_mat, target_rot).length() / 0.02
            + (end.phys.ang_vel - target_ang).length() / 0.3;
        (phys, end.boost)
    };
    const MAX_TICKS: usize = 24;
    const ZERO_CTRL: TickCtrl = TickCtrl {
        throttle: 0.0,
        steer: 0.0,
        handbrake: false,
        boost: false,
    };
    let n_ticks = ticks_ac as usize;
    let fill_tape_for_shift = |shift: i64, release: Option<(i64, i64)>, out: &mut [TickCtrl]| {
        for (k, slot) in out.iter_mut().enumerate() {
            let tau = t_a + 1 + k as i64;
            let e = controls_at(shift, tau);
            let released = release.is_some_and(|(from, to)| tau >= from && tau < to);
            *slot = TickCtrl {
                throttle: e.1,
                steer: e.2,
                handbrake: e.3,
                boost: e.4 && !released,
            };
        }
    };
    let mut cand_arr = [ZERO_CTRL; MAX_TICKS];
    let (shift, mut best_phys, recorded_shift) = if changes {
        // Shifts whose resulting quantized TickCtrl tapes are identical give bit-identical
        // RocketSim states: one rollout per unique quantized tape. Order outward from the car's
        // known shift (or 0) so ties prefer realistic shifts over -24 and early exit hits first.
        let preferred = car_shift.unwrap_or(0);
        let mut simulated: Vec<([u32; MAX_TICKS], u64, f32)> = Vec::with_capacity(16);
        let mut cand_key = [0u32; MAX_TICKS];
        sweep_shifts(preferred, target_chained, |shift| {
            fill_tape_for_shift(shift, None, &mut cand_arr[..n_ticks]);
            let h = pack_quantized_tape(&cand_arr[..n_ticks], &mut cand_key[..n_ticks]);
            if let Some(&(_, _, cost)) = simulated
                .iter()
                .find(|(k, kh, _)| *kh == h && k[..n_ticks] == cand_key[..n_ticks])
            {
                return cost;
            }
            let (cost, _) = eval_tape(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
            simulated.push((cand_key, h, cost));
            cost
        })?
    } else {
        fill_tape_for_shift(shift_hint, None, &mut cand_arr[..n_ticks]);
        let (cost, _) = eval_tape(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
        (shift_hint, cost, None)
    };
    let mut tape_arr = [ZERO_CTRL; MAX_TICKS];
    let mut best_arr = [ZERO_CTRL; MAX_TICKS];
    fill_tape_for_shift(shift, None, &mut tape_arr[..n_ticks]);
    let tape = &mut tape_arr[..n_ticks];
    // When not using fit_on_next_update, preserve the original latch-release pass over the two-update span.
    if !ctx.fit_on_next_update {
        let mut release: Option<(i64, i64)> = None;
        let mut release_cost = best_phys;
        for i in 1..entries.len() {
            if !entries[i].4 || entries[i - 1].4 {
                continue;
            }
            let to = match (i + 1..entries.len()).find(|&j| !entries[j].4) {
                Some(off) if entries[off].0 - entries[i].0 > LATCH_SPAN => continue,
                Some(off) => entries[off].0 + shift,
                None => entries[i].0 + shift + LATCH_TICKS,
            };
            let from = entries[i].0 + shift + 1;
            for tau in from.max(t_a + 1)..to.min(t_c + 1) {
                fill_tape_for_shift(shift, Some((tau, to)), &mut cand_arr[..n_ticks]);
                let (cost, _) =
                    eval_tape(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
                if cost < release_cost - 1e-6 {
                    release = Some((tau, to));
                    release_cost = cost;
                }
            }
        }
        if release.is_some() {
            fill_tape_for_shift(shift, release, tape);
        }
    }
    // Optional second grounded update for 2-interval `handbrake_val` and 12-tick boost-latch carryover lookahead.
    let lookahead_2: Option<(TargetUpdate, Vec<TickCtrl>)> = if can_refine_hb || can_refine_boost {
        let mut upd2: Option<TargetUpdate> = None;
        for g in last_frame + 1..=(last_frame + 36).min(frames.len() - 1) {
            if ctx.timeline(g) - t_c > 18 {
                break;
            }
            if !ctx.in_play(g) || ctx.withheld(g) {
                break;
            }
            let Some(other) = frames[g].cars.iter().find(&same_car) else {
                break;
            };
            if counters(other) != a_counters {
                break;
            }
            let at = |f: FrameIndex| f.get() == g;
            let b = &other.body;
            let (Some(p), Some(v), Some(w)) = (
                b.position.as_ref().filter(|x| at(x.frame)),
                b.linear_velocity.as_ref().filter(|x| at(x.frame)),
                b.angular_velocity_raw.as_ref().filter(|x| at(x.frame)),
            ) else {
                continue;
            };
            let p_vec = vec3(p.value);
            const OTHER_CAR_DIST_SQ: f32 = 220.0 * 220.0;
            let close_other = frames[g].cars.iter().any(|c| {
                c.life != car.life
                    && c.body.position.as_ref().is_some_and(|op| {
                        (vec3(op.value) - p_vec).length_squared() < OTHER_CAR_DIST_SQ
                    })
            });
            if close_other {
                break;
            }
            let gap = (ctx.timeline(g) - ctx.timeline(g - 1)).max(0);
            let (before, chained, known_tick) =
                if let Some(&t) = ticks.cars.get(&(car.life, FrameIndex(g as u32))) {
                    (i64::from(t).min(gap), true, true)
                } else if let Some(t) = ticks.car_median[g] {
                    (i64::from(t).min(gap), false, true)
                } else {
                    (gap / 2, false, false)
                };
            let t_c2 = ctx.timeline(g) - before;
            if t_c2 <= t_c || t_c2 - t_c > 18 {
                break;
            }
            let rot = b
                .rotation
                .as_ref()
                .filter(|x| at(x.frame))
                .map(|r| {
                    let [x, y, z, w] = r.value;
                    Quat::from_xyzw(x, y, z, w)
                })
                .filter(|q| q.is_finite() && q.length_squared() > 0.5)
                .map(Quat::normalize);
            let boost2 = if car_shift.is_some_and(|s| s >= WIDE_MIN_SHIFT) {
                None
            } else {
                other
                    .boost
                    .as_ref()
                    .filter(|x| at(x.frame))
                    .map(|x| x.value)
                    .filter(|&tb| tb.is_finite() && tb <= target_boost.unwrap_or(state.boost) + 0.5)
            };
            upd2 = Some(TargetUpdate {
                frame: g,
                tick: t_c2,
                pos: p_vec,
                vel: vec3(v.value),
                ang_vel: vec3(w.value) * 0.01,
                rot,
                boost: boost2,
                chained,
                known_tick,
            });
            break;
        }
        upd2.map(|u2| {
            let mut ext_entries = entries.clone();
            let mut ext_last = (u2.frame + 1).min(frames.len() - 1);
            while ext_last + 1 < frames.len() && ctx.timeline(ext_last) - u2.tick < 4 {
                ext_last += 1;
            }
            for g in (last + 1)..=ext_last {
                if !ctx.in_play(g) || ctx.withheld(g) {
                    continue;
                }
                let Some(other) = frames[g].cars.iter().find(&same_car) else {
                    continue;
                };
                let c = network_controls(other);
                ext_entries.push((
                    ctx.control_change_tick(g),
                    c.throttle,
                    c.steer,
                    c.handbrake,
                    c.boost,
                ));
            }
            let tail: Vec<TickCtrl> = (t_c + 1..=u2.tick)
                .map(|tau| {
                    let i = ext_entries.partition_point(|e| e.0 + shift <= tau);
                    let e = if i == 0 {
                        own_entry
                    } else {
                        ext_entries[i - 1]
                    };
                    TickCtrl {
                        throttle: e.1,
                        steer: e.2,
                        handbrake: e.3,
                        boost: e.4,
                    }
                })
                .collect();
            (u2, tail)
        })
    } else {
        None
    };
    #[derive(Clone, Copy)]
    struct FastMid {
        car: FastCar,
        pos_hist: [Vec3A; MAX_TICKS + 1],
        using_exact: bool,
    }
    #[derive(Clone, Copy)]
    struct Eval1 {
        phys1: f32,
        eb1: f32,
        latched1: bool,
        fast_mid: Option<FastMid>,
    }
    #[derive(Clone, Copy)]
    struct Eval2 {
        phys1: f32,
        phys2: Option<f32>,
        eb1: f32,
        eb2: Option<f32>,
        latched1: bool,
    }
    let eval_2_p1 = |scratch: &mut Arena,
                     ball_parked: &mut bool,
                     ball_cache: &mut ExactBallCache,
                     cand: &[TickCtrl]|
     -> Eval1 {
        let fast_mid = fast_init.and_then(|mut fast| {
            if cand.len() > MAX_TICKS {
                return None;
            }
            let mut pos_hist = [Vec3A::ZERO; MAX_TICKS + 1];
            pos_hist[0] = fast.state().phys.pos;
            let mut using_exact = false;
            if !ball_cache.check_step(scratch, ball_parked, &pos_hist, 0, &mut using_exact) {
                return None;
            }
            for (k, c) in cand.iter().enumerate() {
                let ctrl = CarControls {
                    throttle: c.throttle,
                    steer: c.steer,
                    handbrake: c.handbrake,
                    boost: c.boost,
                    ..CarControls::default()
                };
                if !fast.step_tick(&fast_cfg, world, ctrl) {
                    return None;
                }
                let step = k + 1;
                pos_hist[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &pos_hist, step, &mut using_exact) {
                    return None;
                }
            }
            Some(FastMid {
                car: fast,
                pos_hist,
                using_exact,
            })
        });
        let end1 = if let Some(mid) = fast_mid {
            *mid.car.state()
        } else {
            if near_ball {
                scratch.set_ball_state(scratch_ball);
            }
            seed_car(scratch, *state, now_tick);
            for c in cand {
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
            }
            *scratch.get_car_state(0)
        };
        let phys1 = (end1.phys.pos - target_pos).length() * pos_weight
            + (end1.phys.vel - target_vel).length() / 50.0
            + rot_err_vec(&end1.phys.rot_mat, target_rot).length() / 0.02
            + (end1.phys.ang_vel - target_ang).length() / 0.3;
        let eb1 = end1.boost;
        let latched1 = end1.is_boosting && end1.boosting_time < 0.095;
        Eval1 {
            phys1,
            eb1,
            latched1,
            fast_mid,
        }
    };
    let eval_2_tail = |scratch: &mut Arena,
                       ball_parked: &mut bool,
                       ball_cache: &mut ExactBallCache,
                       cand: &[TickCtrl],
                       p1: Eval1|
     -> Eval2 {
        let Some((u2, tail)) = &lookahead_2 else {
            return Eval2 {
                phys1: p1.phys1,
                phys2: None,
                eb1: p1.eb1,
                eb2: None,
                latched1: p1.latched1,
            };
        };
        let fast_end2 = p1.fast_mid.and_then(|mid| {
            let prefix_len = cand.len();
            if prefix_len + tail.len() > MAX_FAST_BALL_STEPS {
                return None;
            }
            let mut fast = mid.car;
            let mut positions = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            positions[..=prefix_len].copy_from_slice(&mid.pos_hist[..=prefix_len]);
            let mut using_exact = mid.using_exact;
            for (k, c) in tail.iter().enumerate() {
                let ctrl = CarControls {
                    throttle: c.throttle,
                    steer: c.steer,
                    handbrake: c.handbrake,
                    boost: c.boost,
                    ..CarControls::default()
                };
                if !fast.step_tick(&fast_cfg, world, ctrl) {
                    return None;
                }
                let step = prefix_len + k + 1;
                positions[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &positions, step, &mut using_exact)
                {
                    return None;
                }
            }
            Some(fast.into_state())
        });
        let end2 = if let Some(st) = fast_end2 {
            st
        } else {
            if p1.fast_mid.is_some() {
                if near_ball {
                    scratch.set_ball_state(scratch_ball);
                }
                seed_car(scratch, *state, now_tick);
                for c in cand {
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
                }
            }
            for c in tail {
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
            }
            *scratch.get_car_state(0)
        };
        let pw2 = if u2.known_tick { 1.0 / 3.0 } else { 0.0 };
        let phys2 = (end2.phys.pos - u2.pos).length() * pw2
            + (end2.phys.vel - u2.vel).length() / 50.0
            + rot_err_vec(&end2.phys.rot_mat, u2.rot).length() / 0.02
            + (end2.phys.ang_vel - u2.ang_vel).length() / 0.3;
        Eval2 {
            phys1: p1.phys1,
            phys2: Some(phys2),
            eb1: p1.eb1,
            eb2: Some(end2.boost),
            latched1: p1.latched1,
        }
    };
    let hb_total = |r: Eval2| r.phys1 + 0.30 * r.phys2.unwrap_or(0.0);
    // Independent handbrake edge/pulse timing inside [t_a + 1..=t_c] with 2-interval carryover scoring.
    let mut hb_improved = false;
    let mut hb_base_eval: Option<Eval2> = None;
    if can_refine_hb {
        let base_p1_ev = eval_2_p1(scratch, ball_parked, &mut ball_cache, tape);
        let base_eval = eval_2_tail(scratch, ball_parked, &mut ball_cache, tape, base_p1_ev);
        let base_p1 = base_eval.phys1;
        let base_total = hb_total(base_eval);
        if base_p1.is_finite() && base_total.is_finite() && base_total > 0.04 {
            let mut best_cand: Option<(f32, f32)> = None;
            for pat in switch_patterns(n_ticks, true) {
                if tape
                    .iter()
                    .enumerate()
                    .all(|(k, c)| c.handbrake == pat.at(k))
                {
                    continue;
                }
                let min_drop = if pat.is_pulse { 0.08 } else { 0.04 };
                let max_ratio = if pat.is_pulse { 0.88 } else { 0.94 };
                let limit = (base_total - min_drop)
                    .min(base_total * max_ratio)
                    .min(best_cand.map_or(base_total, |b| b.1) - 1e-6);
                if limit <= 0.0 {
                    continue;
                }
                cand_arr[..n_ticks].copy_from_slice(tape);
                for (k, c) in cand_arr[..n_ticks].iter_mut().enumerate() {
                    c.handbrake = pat.at(k);
                }
                let p1 = eval_2_p1(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
                if !p1.phys1.is_finite() || p1.phys1 > base_p1 + 0.05 || p1.phys1 >= limit {
                    continue;
                }
                let res = eval_2_tail(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &cand_arr[..n_ticks],
                    p1,
                );
                let total = hb_total(res);
                if total.is_finite() && total < limit {
                    best_arr[..n_ticks].copy_from_slice(&cand_arr[..n_ticks]);
                    best_cand = Some((res.phys1, total));
                }
            }
            if let Some((p1, _)) = best_cand {
                tape.copy_from_slice(&best_arr[..n_ticks]);
                best_phys = p1;
                hb_improved = true;
            }
        }
        if !hb_improved {
            hb_base_eval = Some(base_eval);
        }
    }
    // Independent boost edge/pulse timing inside [t_a + 1..=t_c] with 12-tick boost-latch
    // carryover guard (only when a boost edge occurs nearby).
    let mut bst_improved = false;
    if can_refine_boost {
        let boost_pen1 =
            |eb1: f32| target_boost.map_or(0.0, |tb| ((eb1 - tb).abs() - 1.0).max(0.0) / 3.0);
        let base_eval_opt = hb_base_eval.or_else(|| {
            let base_p1_ev = eval_2_p1(scratch, ball_parked, &mut ball_cache, tape);
            let couple_2 = lookahead_2.is_some() && base_p1_ev.latched1;
            let base_t1 = base_p1_ev.phys1 + boost_pen1(base_p1_ev.eb1);
            (base_p1_ev.phys1.is_finite() && (couple_2 || (base_t1.is_finite() && base_t1 > 0.04)))
                .then(|| eval_2_tail(scratch, ball_parked, &mut ball_cache, tape, base_p1_ev))
        });
        if let Some(base_eval) = base_eval_opt {
            let base_phys = base_eval.phys1;
            let boost_2 = |r: Eval2| -> f32 {
                let Some((p2, eb2, (u2, _))) = r
                    .phys2
                    .zip(r.eb2)
                    .zip(lookahead_2.as_ref())
                    .map(|((a, b), c)| (a, b, c))
                else {
                    return 0.0;
                };
                let pen2 = u2
                    .boost
                    .map_or(0.0, |tb2| ((eb2 - tb2).abs() - 1.0).max(0.0) / 3.0);
                p2 + pen2
            };
            let base_p2 = boost_2(base_eval);
            let couple_2 = lookahead_2.is_some() && base_eval.latched1;
            let base_total =
                base_phys + boost_pen1(base_eval.eb1) + if couple_2 { 0.35 * base_p2 } else { 0.0 };
            if base_phys.is_finite() && base_total.is_finite() && base_total > 0.04 {
                let next_boost_off = !controls_at(shift, t_c + 1).4;
                let mut best_cand: Option<(f32, f32)> = None;
                for pat in switch_patterns(n_ticks, boost_counter_changed) {
                    if tape.iter().enumerate().all(|(k, c)| c.boost == pat.at(k)) {
                        continue;
                    }
                    let min_drop = if pat.is_pulse { 0.08 } else { 0.04 };
                    let max_ratio = if pat.is_pulse { 0.88 } else { 0.94 };
                    let best_gain = best_cand.map_or(0.0, |b| b.1);
                    let total_limit = (base_total - min_drop)
                        .min(base_total * max_ratio)
                        .min(base_total - best_gain - 1e-6);
                    if total_limit <= 0.0 {
                        continue;
                    }
                    cand_arr[..n_ticks].copy_from_slice(tape);
                    for (k, c) in cand_arr[..n_ticks].iter_mut().enumerate() {
                        c.boost = pat.at(k);
                    }
                    let p1 = eval_2_p1(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
                    // Without 2-interval lookahead, never arm a brand-new 12-tick boost latch near `t_c`
                    // that will forcibly spill into the next interval when observed boost is off after `t_c`.
                    if lookahead_2.is_none()
                        && !state.is_boosting
                        && next_boost_off
                        && p1.latched1
                        && !base_eval.latched1
                    {
                        continue;
                    }
                    let max_slack = if couple_2 && !p1.latched1 { 0.12 } else { 0.02 };
                    if !p1.phys1.is_finite() || p1.phys1 > base_phys + max_slack {
                        continue;
                    }
                    let t1 = p1.phys1 + boost_pen1(p1.eb1);
                    if !t1.is_finite() || t1 >= total_limit {
                        continue;
                    }
                    let need_tail = lookahead_2.is_some() && (couple_2 || p1.latched1);
                    let (total, phys1_slack) = if need_tail {
                        let res = eval_2_tail(
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &cand_arr[..n_ticks],
                            p1,
                        );
                        let cand_p2 = boost_2(res);
                        if !couple_2 && res.latched1 && cand_p2 > base_p2 + 0.15 {
                            continue;
                        }
                        let unlatch_win = couple_2 && !res.latched1 && cand_p2 < base_p2 - 0.50;
                        let slack = if unlatch_win { 0.12 } else { 0.02 };
                        let tot = t1 + if couple_2 { 0.35 * cand_p2 } else { 0.0 };
                        (tot, slack)
                    } else {
                        (t1, 0.02)
                    };
                    if !total.is_finite() || p1.phys1 > base_phys + phys1_slack {
                        continue;
                    }
                    let gain = base_total - total;
                    if total < base_total - min_drop
                        && total < base_total * max_ratio
                        && gain > best_gain + 1e-6
                    {
                        best_arr[..n_ticks].copy_from_slice(&cand_arr[..n_ticks]);
                        best_cand = Some((p1.phys1, gain));
                    }
                }
                if let Some((phys, _)) = best_cand {
                    tape.copy_from_slice(&best_arr[..n_ticks]);
                    best_phys = phys;
                    bst_improved = true;
                }
            }
        }
    }
    // Continuous analog steer/throttle refinement across the grounded interval.
    let mut ctrl_improved = false;
    if ctx.fit_on_next_update {
        let ground_target = GroundTarget {
            pos: target_pos,
            vel: target_vel,
            ang_vel: target_ang,
            rot: target_rot,
            pos_weight,
            known_tick: target_known_tick,
        };
        ctrl_improved = refine_ground_controls(
            scratch,
            ball_parked,
            scratch_ball,
            near_ball,
            Some(&mut ball_cache),
            *state,
            now_tick,
            &ground_target,
            tape,
            best_phys,
        );
        // Joint handbrake <-> steer re-coupling: if LM significantly shifted steer/throttle on a
        // powerslide interval, re-check single-switch handbrake edges under the fitted controls.
        if can_refine_hb && ctrl_improved {
            let base_p1_ev = eval_2_p1(scratch, ball_parked, &mut ball_cache, tape);
            let base_eval = eval_2_tail(scratch, ball_parked, &mut ball_cache, tape, base_p1_ev);
            let base_p1 = base_eval.phys1;
            let base_total = hb_total(base_eval);
            if base_p1.is_finite() && base_total.is_finite() && base_total > 0.05 {
                let mut best_re: Option<(f32, f32)> = None;
                for pat in switch_patterns(n_ticks, false) {
                    if tape
                        .iter()
                        .enumerate()
                        .all(|(k, c)| c.handbrake == pat.at(k))
                    {
                        continue;
                    }
                    let limit = (base_total - 0.05)
                        .min(base_total * 0.92)
                        .min(best_re.map_or(base_total, |b| b.1) - 1e-6);
                    if limit <= 0.0 {
                        continue;
                    }
                    cand_arr[..n_ticks].copy_from_slice(tape);
                    for (k, c) in cand_arr[..n_ticks].iter_mut().enumerate() {
                        c.handbrake = pat.at(k);
                    }
                    let p1 = eval_2_p1(scratch, ball_parked, &mut ball_cache, &cand_arr[..n_ticks]);
                    if !p1.phys1.is_finite() || p1.phys1 > base_p1 + 0.05 || p1.phys1 >= limit {
                        continue;
                    }
                    let res = eval_2_tail(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        &cand_arr[..n_ticks],
                        p1,
                    );
                    let total = hb_total(res);
                    if total.is_finite() && total < limit {
                        best_arr[..n_ticks].copy_from_slice(&cand_arr[..n_ticks]);
                        best_re = Some((res.phys1, total));
                    }
                }
                if let Some((p1, _)) = best_re {
                    tape.copy_from_slice(&best_arr[..n_ticks]);
                    hb_improved = true;
                    refine_ground_controls(
                        scratch,
                        ball_parked,
                        scratch_ball,
                        near_ball,
                        Some(&mut ball_cache),
                        *state,
                        now_tick,
                        &ground_target,
                        tape,
                        p1,
                    );
                }
            }
        }
    }
    if !changes && !hb_improved && !bst_improved && !ctrl_improved {
        return None;
    }
    // Build the compact schedule covering [now_tick + 1..=now_tick + ticks_ab].
    let ab = ticks_ab as usize;
    let mut schedule = Vec::with_capacity(ab);
    let first_c = tape[0];
    schedule.push((
        now_tick,
        first_c.throttle,
        first_c.steer,
        first_c.handbrake,
        first_c.boost,
        None,
    ));
    for k in 1..ab {
        if tape[k] != tape[k - 1] {
            let c = tape[k];
            schedule.push((
                now_tick + 1 + k as u64,
                c.throttle,
                c.steer,
                c.handbrake,
                c.boost,
                None,
            ));
        }
    }
    Some(GroundSchedule {
        end_tick: now_tick + ticks_ab as u64,
        entries: schedule,
        shift: recorded_shift,
        jump_only: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctrl(throttle: f32, steer: f32, handbrake: bool, boost: bool) -> TickCtrl {
        TickCtrl {
            throttle,
            steer,
            handbrake,
            boost,
        }
    }

    #[test]
    fn quantized_tape_dedup_groups_sub_lsb_and_splits_boundaries_and_buttons() {
        let base = [
            ctrl(0.5039, -0.5, false, true),
            ctrl(-0.0, 1.0, true, false),
            ctrl(-1.0, 0.0, false, false),
        ];
        // Sub-quantization tweaks within the same RocketSim int8 buckets (plus -0.0/0.0 and clamp saturation).
        let same_quant = [
            ctrl(0.5045, -0.499, false, true),
            ctrl(0.0, 1.2, true, false),
            ctrl(-1.2, -0.0, false, false),
        ];
        let mut base_key = [0u32; 3];
        let mut same_key = [0u32; 3];
        let h_base = pack_quantized_tape(&base, &mut base_key);
        let h_same = pack_quantized_tape(&same_quant, &mut same_key);
        assert_eq!(base_key, same_key);
        assert_eq!(h_base, h_same);
        assert!(quantized_tape_eq(&base, &same_quant));

        // Boundary-crossing throttle, boundary-crossing steer, button toggles, and NaN vs +1.0 must differ.
        let diffs = [
            [ctrl(0.512, -0.5, false, true), base[1], base[2]],
            [ctrl(0.5039, -0.490, false, true), base[1], base[2]],
            [ctrl(0.5039, -0.5, true, true), base[1], base[2]],
            [ctrl(0.5039, -0.5, false, false), base[1], base[2]],
            [base[0], ctrl(0.0, f32::NAN, true, false), base[2]],
        ];
        for diff in &diffs {
            let mut diff_key = [0u32; 3];
            let _ = pack_quantized_tape(diff, &mut diff_key);
            assert_ne!(base_key, diff_key);
            assert!(!quantized_tape_eq(&base, diff));
        }
    }

    #[test]
    fn shift_early_exit_checks_adjacent_and_zero_and_rejects_loose_or_nan_costs() {
        // Must NOT abort on `preferred = 5` before checking `4`, `6`, and `0`.
        let mut visited = Vec::new();
        let (chosen, cost, rec) = sweep_shifts(5, true, |s| {
            visited.push(s);
            match s {
                5 => 0.003,
                4 => 0.0008,
                6 => 0.002,
                0 => 0.5,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [5, 4, 6, 0]);
        assert_eq!(chosen, 4);
        assert_eq!(cost.to_bits(), 0.0008f32.to_bits());
        assert_eq!(rec, Some(4));

        // Even when the last adjacent shift (`6`) is above threshold, `best_cost` from `5`
        // still exits early once `5, 4, 6, 0` are checked, and exact tie-breaking keeps `0`.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(5, true, |s| {
            visited.push(s);
            match s {
                5 | 0 => 0.002,
                4 | 6 => 0.05,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [5, 4, 6, 0]);
        assert_eq!(chosen, 0);
        assert_eq!(cost.to_bits(), 0.002f32.to_bits());
        assert_eq!(rec, None);

        // When `preferred == 0`, checks `0, -1, 1` (3 total evals, no duplicate `0`).
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                0 => 0.003,
                -1 => 0.05,
                1 => 0.0005,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [0, -1, 1]);
        assert_eq!(chosen, 1);
        assert_eq!(cost.to_bits(), 0.0005f32.to_bits());
        assert_eq!(rec, Some(1));

        // Boundary `preferred = 40` has no `+1` inside `SHIFTS`, so waits for `39` then `0`.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(40, true, |s| {
            visited.push(s);
            match s {
                40 => 0.002,
                39 => 0.001,
                0 => 0.5,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [40, 39, 0]);
        assert_eq!(chosen, 39);
        assert_eq!(cost.to_bits(), 0.001f32.to_bits());
        assert_eq!(rec, Some(39));

        // Rejects `cost = 0.02 >= 0.004` (and exact threshold `0.004`) without early exit.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                0 => 0.02,
                -1 | 1 => 0.03,
                12 => SHIFT_EARLY_EXIT_COST,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited.len(), 65);
        assert_eq!(chosen, 12);
        assert_eq!(cost.to_bits(), SHIFT_EARLY_EXIT_COST.to_bits());
        assert_eq!(rec, Some(12));

        // Rejects `NaN` costs without early exit or winning the sweep.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(3, true, |s| {
            visited.push(s);
            match s {
                2..=4 => f32::NAN,
                0 => 0.5,
                -10 => 0.05,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited.len(), 65);
        assert_eq!(chosen, -10);
        assert_eq!(cost.to_bits(), 0.05f32.to_bits());
        assert_eq!(rec, Some(-10));
    }

    fn load_local_soccar_meshes() -> bool {
        use std::path::{Path, PathBuf};

        let meshes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir: PathBuf = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping ground_timing mesh test: local meshes missing");
            return false;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        true
    }

    fn make_test_soccar_scratch(hitbox: crate::hitbox::Hitbox) -> Arena {
        use rocketsim::{ArenaConfig, ArenaMemWeightMode, BoostPadConfig, Team};

        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
        cfg.mutators.boost_pads_enabled = false;
        cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, hitbox.config());
        arena
    }

    fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
        assert_eq!(
            a.to_array().map(f32::to_bits),
            b.to_array().map(f32::to_bits),
            "{label}: fast={a:?} vs bullet={b:?}"
        );
    }

    fn assert_car_state_bits(fast: &CarState, bullet: &CarState, tag: &str) {
        assert_vec_bits(fast.phys.pos, bullet.phys.pos, &format!("{tag} pos"));
        assert_vec_bits(fast.phys.vel, bullet.phys.vel, &format!("{tag} vel"));
        assert_vec_bits(
            fast.phys.ang_vel,
            bullet.phys.ang_vel,
            &format!("{tag} ang_vel"),
        );
        assert_vec_bits(
            fast.phys.rot_mat.x_axis,
            bullet.phys.rot_mat.x_axis,
            &format!("{tag} rot.x"),
        );
        assert_vec_bits(
            fast.phys.rot_mat.y_axis,
            bullet.phys.rot_mat.y_axis,
            &format!("{tag} rot.y"),
        );
        assert_vec_bits(
            fast.phys.rot_mat.z_axis,
            bullet.phys.rot_mat.z_axis,
            &format!("{tag} rot.z"),
        );
        assert_eq!(fast.boost.to_bits(), bullet.boost.to_bits(), "{tag} boost");
        assert_eq!(
            fast.is_on_ground(),
            bullet.is_on_ground(),
            "{tag} is_on_ground"
        );
        assert_eq!(
            fast.handbrake_val.to_bits(),
            bullet.handbrake_val.to_bits(),
            "{tag} handbrake_val"
        );
    }

    #[test]
    fn fast_car_rejects_the_void_arena() {
        use rocketsim::{CarBodyConfig, Team};

        let mut void_arena = Arena::new(GameMode::TheVoid);
        void_arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let st = *void_arena.get_car_state(0);
        let fast_cfg = FastPlaneConfig::for_config(CarBodyConfig::OCTANE);
        assert!(!is_soccar_fast_arena(&void_arena));
        assert!(soccar_world_for(&void_arena).is_none());
        assert!(FastCar::init(&st, &fast_cfg, false, soccar_world_for(&void_arena)).is_none());
    }

    #[test]
    fn fast_mesh_promotion_and_exact_ball_cache_match_bullet_bit_for_bit() {
        if !load_local_soccar_meshes() {
            return;
        }
        let hb = crate::hitbox::Hitbox::Octane;
        let fast_cfg = FastPlaneConfig::for_config(hb.config());
        let mut scratch = make_test_soccar_scratch(hb);
        let mut ref_arena = make_test_soccar_scratch(hb);
        let mut ball_parked = false;
        let world = soccar_world_for(&scratch).expect("soccar static world");
        let soccar_fast = is_soccar_fast_arena(&scratch);
        assert!(soccar_fast);

        let mut parked_ball = BallState::DEFAULT;
        parked_ball.phys.pos = Vec3A::new(-3000.0, -4000.0, rocketsim::consts::ball::REST_Z);
        prepare_ball_mode(&mut scratch, &mut ball_parked, None);
        assert!(ball_parked);

        // 1. Seamless `FastPlaneCar -> FastMeshCar` promotion crossing from floor interior onto ramp zone.
        let mut promo_state = CarState::DEFAULT;
        promo_state.phys.pos = Vec3A::new(3540.0, 0.0, 20.0);
        promo_state.phys.rot_mat = Mat3A::IDENTITY;
        promo_state.phys.vel = Vec3A::new(1150.0, 0.0, 0.0);
        promo_state.set_contact_flags(true, [true; 4]);
        promo_state.boost = 50.0;
        let promo_init = FastCar::init(&promo_state, &fast_cfg, soccar_fast, Some(world))
            .expect("floor interior init");
        assert!(matches!(promo_init, FastCar::Plane(_)));
        let promo_tape = [ctrl(1.0, 0.0, false, false); 14];
        let mut promo_ball_cache =
            ExactBallCache::new(&scratch, &promo_state, parked_ball, 14, false, false, false);
        let promo_end = roll_fast_ground(
            promo_init,
            &fast_cfg,
            Some(world),
            &mut scratch,
            &mut ball_parked,
            &mut promo_ball_cache,
            &promo_tape,
            |_, _| {},
        )
        .expect("seamless plane->mesh promotion");
        assert!(matches!(promo_end, FastCar::Mesh(_)));
        assert!(ball_parked);

        ref_arena.set_ball_state(parked_ball);
        ref_arena.sleep_ball();
        seed_car(&mut ref_arena, promo_state, 0);
        for c in &promo_tape {
            ref_arena.set_car_controls(
                0,
                CarControls {
                    throttle: c.throttle,
                    steer: c.steer,
                    handbrake: c.handbrake,
                    boost: c.boost,
                    ..CarControls::default()
                },
            );
            ref_arena.step_tick();
        }
        assert_car_state_bits(
            promo_end.state(),
            ref_arena.get_car_state(0),
            "plane_to_mesh",
        );

        // 2. Direct `FastMeshCar::new_refreshed` on a settled curved floor-to-sidewall ramp state.
        let mut seed_ramp = CarState::DEFAULT;
        seed_ramp.phys.pos = Vec3A::new(3560.0, 0.0, 17.01);
        seed_ramp.phys.rot_mat = Mat3A::IDENTITY;
        seed_ramp.phys.vel = Vec3A::new(700.0, 0.0, 0.0);
        seed_ramp.set_contact_flags(true, [true; 4]);
        seed_ramp.boost = 60.0;
        seed_car(&mut ref_arena, seed_ramp, 0);
        let mut ramp_state = None;
        for _ in 0..120 {
            ref_arena.set_car_controls(
                0,
                CarControls {
                    throttle: 0.5,
                    ..CarControls::default()
                },
            );
            ref_arena.step_tick();
            let s = *ref_arena.get_car_state(0);
            if select_plane_for_pos(s.phys.pos).is_none()
                && s.is_on_ground()
                && s.world_contact_normal().is_none()
                && s.phys.pos.z > 30.0
            {
                ramp_state = Some(s);
                break;
            }
        }
        let ramp_state = ramp_state.expect("settled curved ramp state");
        let ramp_init = FastCar::init(&ramp_state, &fast_cfg, soccar_fast, Some(world))
            .expect("ramp FastMeshCar init");
        assert!(matches!(ramp_init, FastCar::Mesh(_)));
        let ramp_tape = [ctrl(0.5, 0.2, false, false); 6];
        let mut ramp_ball_cache =
            ExactBallCache::new(&scratch, &ramp_state, parked_ball, 6, false, false, false);
        let ramp_end = roll_fast_ground(
            ramp_init,
            &fast_cfg,
            Some(world),
            &mut scratch,
            &mut ball_parked,
            &mut ramp_ball_cache,
            &ramp_tape,
            |_, _| {},
        )
        .expect("curved ramp rollout");
        seed_car(&mut ref_arena, ramp_state, 0);
        for c in &ramp_tape {
            ref_arena.set_car_controls(
                0,
                CarControls {
                    throttle: c.throttle,
                    steer: c.steer,
                    handbrake: c.handbrake,
                    boost: c.boost,
                    ..CarControls::default()
                },
            );
            ref_arena.step_tick();
        }
        assert_car_state_bits(ramp_end.state(), ref_arena.get_car_state(0), "curved_ramp");

        // 3. Lazy exact ball cache with a floor-rolling ball (`> 200 UU`) triggering `Expanding` miss,
        //    updating `ball_parked` consistently to `false` and matching Bullet bit-for-bit.
        let mut gnd_state = CarState::DEFAULT;
        gnd_state.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        gnd_state.phys.rot_mat = Mat3A::IDENTITY;
        gnd_state.phys.vel = Vec3A::new(600.0, 0.0, 0.0);
        gnd_state.set_contact_flags(true, [true; 4]);
        gnd_state.boost = 40.0;
        let mut rolling_ball = BallState::DEFAULT;
        rolling_ball.phys.pos = Vec3A::new(0.0, 260.0, rocketsim::consts::ball::REST_Z);
        rolling_ball.phys.vel = Vec3A::new(0.0, 2500.0, 0.0);
        let near = ball_can_touch_any_surface(&gnd_state, &rolling_ball, 12, false, false);
        assert!(near);
        let gnd_init =
            FastCar::init(&gnd_state, &fast_cfg, soccar_fast, Some(world)).expect("floor car init");
        let gnd_tape = [ctrl(1.0, -0.2, false, false); 12];
        // Start with `ball_parked = true` to verify `ensure_populated` clears it when mutating `scratch`.
        assert!(ball_parked);
        let mut rolling_cache =
            ExactBallCache::new(&scratch, &gnd_state, rolling_ball, 12, true, false, false);
        assert!(!rolling_cache.is_populated());
        let gnd_end = roll_fast_ground(
            gnd_init,
            &fast_cfg,
            Some(world),
            &mut scratch,
            &mut ball_parked,
            &mut rolling_cache,
            &gnd_tape,
            |_, _| {},
        )
        .expect("rolling ball exact clearance");
        assert!(!ball_parked);
        assert!(rolling_cache.is_populated());
        assert_eq!(rolling_cache.exact_len(), 13);
        assert!(!rolling_cache.is_invalid());

        ref_arena.set_ball_state(rolling_ball);
        ref_arena.refresh_car_contact_state(0);
        ref_arena.clear_persistent_manifolds();
        seed_car(&mut ref_arena, gnd_state, 0);
        for c in &gnd_tape {
            ref_arena.set_car_controls(
                0,
                CarControls {
                    throttle: c.throttle,
                    steer: c.steer,
                    handbrake: c.handbrake,
                    boost: c.boost,
                    ..CarControls::default()
                },
            );
            ref_arena.step_tick();
        }
        assert_car_state_bits(gnd_end.state(), ref_arena.get_car_state(0), "rolling_ball");

        // Subsequent Bullet fallback on `scratch` (after car 0 was demo-parked) matches bit-for-bit.
        scratch.set_ball_state(rolling_ball);
        seed_car(&mut scratch, gnd_state, 0);
        for c in &gnd_tape {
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
        }
        assert_car_state_bits(
            scratch.get_car_state(0),
            ref_arena.get_car_state(0),
            "post_cache_bullet_restore",
        );

        // 4. Tick-0 `WantsDeactivation` falls back cleanly without populating or modifying `ball_parked`.
        prepare_ball_mode(&mut scratch, &mut ball_parked, None);
        assert!(ball_parked);
        let mut wants_t0 = rolling_ball;
        wants_t0.activation_state = ActivationState::WantsDeactivation;
        wants_t0.deactivation_time = 2.05;
        let mut wants_t0_cache =
            ExactBallCache::new(&scratch, &gnd_state, wants_t0, 4, true, false, false);
        assert!(
            roll_fast_ground(
                gnd_init,
                &fast_cfg,
                Some(world),
                &mut scratch,
                &mut ball_parked,
                &mut wants_t0_cache,
                &gnd_tape[..4],
                |_, _| {},
            )
            .is_none()
        );
        assert!(wants_t0_cache.is_invalid());
        assert!(!wants_t0_cache.is_populated());
        assert!(ball_parked);

        // 5. Mid-rollout `WantsDeactivation` (tick 1) falls back cleanly and clears `ball_parked`.
        let mut wants_mid = BallState::DEFAULT;
        wants_mid.phys.pos = Vec3A::new(0.0, 210.0, rocketsim::consts::ball::REST_Z);
        wants_mid.phys.vel = Vec3A::new(0.0, 15.0, 0.0);
        wants_mid.activation_state = ActivationState::Active;
        wants_mid.deactivation_time = 2.0;
        let mut wants_mid_cache =
            ExactBallCache::new(&scratch, &gnd_state, wants_mid, 4, true, false, false);
        assert!(
            roll_fast_ground(
                gnd_init,
                &fast_cfg,
                Some(world),
                &mut scratch,
                &mut ball_parked,
                &mut wants_mid_cache,
                &gnd_tape[..4],
                |_, _| {},
            )
            .is_none()
        );
        assert!(!ball_parked);
        assert!(wants_mid_cache.exact_len() <= 1);
    }
}
