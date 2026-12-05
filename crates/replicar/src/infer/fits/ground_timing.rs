//! When the observed throttle, steer, handbrake and boost changes took effect.

use std::mem::MaybeUninit;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{ActivationState, Arena, BallState, CarControls, CarState, GameMode};

use super::ground_controls::{GroundTarget, refine_ground_controls_with_fast, rot_err_vec};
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
const SHIFT_MIN: i64 = -24;
const SHIFT_MAX: i64 = 40;
const NUM_SHIFTS: usize = (SHIFT_MAX - SHIFT_MIN + 1) as usize;
const SHIFTS: std::ops::RangeInclusive<i64> = SHIFT_MIN..=SHIFT_MAX;

/// Immediate early-exit cost threshold for the shift sweep: `pos * (1/3) + vel/50 + rot/0.02 + ang/0.3 < 0.025`
/// means `< 0.075 UU` pos / `< 1.25 UU/s` vel combined, already well within downstream polish range.
/// Triggers only after `preferred`, every adjacent shift with `|shift - preferred| <= 1`
/// present in `SHIFTS`, and shift `0` (for the midpoint-rule tie-break) have been evaluated.
const SHIFT_EARLY_EXIT_COST: f32 = 0.025;

/// Stage-1 local half-window around `preferred`, maximum outward expansion when the best sits on
/// the `±6` edge and is still strictly improving outward, and Stage-1 stop threshold.
const STAGE1_RADIUS: i64 = 6;
const STAGE1_EXPAND_MAX: i64 = 10;
const STAGE1_STOP_COST: f32 = 0.18;

/// Stage-2 global coarse stride over `SHIFTS` (always including `SHIFT_MAX`) when Stage 1 `best_cost >= 0.18`.
const STAGE2_STRIDE: i64 = 3;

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
pub(super) fn pack_quantized_ctrl(c: TickCtrl) -> u32 {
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
    pub(super) fn step_tick_mode<const PROBE: bool>(
        &mut self,
        cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        match self {
            Self::Plane(fast) => {
                let prev = *fast;
                let stepped = if PROBE {
                    fast.step_tick_probe(cfg, controls)
                } else {
                    fast.step_tick(cfg, controls)
                };
                if stepped {
                    return true;
                }
                if let Some(w) = world
                    && FastMeshCar::can_start(&prev.state)
                {
                    let mut mesh = FastMeshCar::new_from_plane(prev);
                    let mesh_stepped = if PROBE {
                        mesh.step_tick_probe(cfg, w, controls)
                    } else {
                        mesh.step_tick(cfg, w, controls)
                    };
                    if mesh_stepped {
                        *self = Self::Mesh(mesh);
                        return true;
                    }
                }
                false
            }
            Self::Mesh(mesh) => world.is_some_and(|w| {
                if PROBE {
                    mesh.step_tick_probe(cfg, w, controls)
                } else {
                    mesh.step_tick(cfg, w, controls)
                }
            }),
        }
    }

    #[inline]
    pub(super) fn step_tick(
        &mut self,
        cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        self.step_tick_mode::<false>(cfg, world, controls)
    }

    #[inline]
    pub(super) fn step_tick_probe(
        &mut self,
        cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        self.step_tick_mode::<true>(cfg, world, controls)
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

    /// Returns the exact cached [`BallState`] at `step` once the lazy ball trajectory is ready.
    #[inline]
    pub(super) fn state_at(&self, step: usize) -> Option<&BallState> {
        (self.state == BallCacheState::Ready)
            .then(|| self.states.get(step))
            .flatten()
    }

    #[cfg(test)]
    pub(super) fn is_populated(&self) -> bool {
        self.state == BallCacheState::Ready && !self.states.is_empty()
    }

    #[cfg(test)]
    fn is_invalid(&self) -> bool {
        self.state == BallCacheState::Invalid
    }

    #[cfg(test)]
    fn exact_len(&self) -> usize {
        self.states.len()
    }
}

/// Rolls `fast` forward over `tape`, seamlessly promoting `FastPlaneCar -> FastMeshCar` on plane
/// exit and checking ball clearance at ticks `0..=tape.len()` via `ball_cache`.
///
/// When `PROBE` is `true`, steps with unquantized `step_tick_probe` for candidate screening and
/// finite-difference Jacobian columns only; `PROBE = false` matches `Arena::step_tick()` bit-for-bit.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn roll_fast_ground_mode<const PROBE: bool>(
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
        if !fast.step_tick_mode::<PROBE>(fast_cfg, world, ctrl) {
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

/// Stack-allocated [`FastCar`] trajectory prefix keyed by quantized [`TickCtrl`] words.
///
/// The `PROBE` const generic enforces strict compile-time isolation between unquantized
/// `step_tick_probe` (`PROBE = true`) prefixes and bit-exact `step_tick` (`PROBE = false`) prefixes.
/// Uses `MaybeUninit<FastCar>` so creating a slot touches zero car-state bytes on intervals that
/// exit early; `FastCar: Copy`, so no destructor logic is needed.
pub(super) struct FastPrefix<const STATES: usize, const PROBE: bool> {
    keys: [u32; STATES],
    cars: [MaybeUninit<FastCar>; STATES],
    pub(super) pos: [Vec3A; STATES],
    /// Number of initialized entries in `cars[..count]` and `pos[..count]`; when `count >= 1`,
    /// `keys[..count - 1]` are the quantized control keys transitioning `0 -> count - 1`.
    pub(super) count: usize,
    pub(super) using_exact: bool,
}

impl<const STATES: usize, const PROBE: bool> FastPrefix<STATES, PROBE> {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            keys: [0; STATES],
            cars: [const { MaybeUninit::uninit() }; STATES],
            pos: [Vec3A::ZERO; STATES],
            count: 0,
            using_exact: false,
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.count = 0;
        self.using_exact = false;
    }

    #[inline]
    pub(super) fn car(&self, idx: usize) -> FastCar {
        assert!(idx < self.count);
        // SAFETY: `cars[..self.count]` is always initialized via `set_root`, `write_step`, or
        // `copy_prefix_from`, and `FastCar: Copy`.
        unsafe { self.cars[idx].assume_init() }
    }

    #[inline]
    pub(super) fn set_root(&mut self, car: FastCar, pos: Vec3A, using_exact: bool) {
        self.cars[0].write(car);
        self.pos[0] = pos;
        self.count = 1;
        self.using_exact = using_exact;
    }

    #[inline]
    pub(super) fn write_step(
        &mut self,
        step: usize,
        key: u32,
        car: FastCar,
        pos: Vec3A,
        using_exact: bool,
    ) {
        debug_assert!(step >= 1 && step < STATES && step <= self.count);
        self.keys[step - 1] = key;
        self.cars[step].write(car);
        self.pos[step] = pos;
        self.count = step + 1;
        self.using_exact = using_exact;
    }

    #[inline]
    fn copy_prefix_from(&mut self, src: &Self, steps: usize) {
        assert!(steps < src.count && steps < STATES);
        self.keys[..steps].copy_from_slice(&src.keys[..steps]);
        self.cars[..=steps].copy_from_slice(&src.cars[..=steps]);
        self.pos[..=steps].copy_from_slice(&src.pos[..=steps]);
        self.count = steps + 1;
        self.using_exact = src.using_exact;
    }

    #[inline]
    fn lcp(&self, cand_keys: &[u32]) -> usize {
        if self.count <= 1 {
            return 0;
        }
        let limit = (self.count - 1).min(cand_keys.len());
        let mut k = 0;
        while k < limit && self.keys[k] == cand_keys[k] {
            k += 1;
        }
        k
    }

    /// Rolls `tape` reusing the longest matching cached prefix; when `UPDATE` is `true`,
    /// stores the newly stepped root/suffix entries into `self`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn roll<const UPDATE: bool>(
        &mut self,
        init: FastCar,
        fast_cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        tape: &[TickCtrl],
        keys: &[u32],
    ) -> Option<(FastCar, [Vec3A; STATES], bool)> {
        let n = tape.len();
        if n >= STATES || n > MAX_FAST_BALL_STEPS {
            return None;
        }
        let mut pos_hist = [Vec3A::ZERO; STATES];
        let (mut fast, mut using_exact, start_k) = if self.count > 0 {
            let lcp = self.lcp(keys);
            pos_hist[..=lcp].copy_from_slice(&self.pos[..=lcp]);
            (self.car(lcp), self.using_exact, lcp)
        } else {
            pos_hist[0] = init.state().phys.pos;
            let mut ue = false;
            if !ball_cache.check_step(scratch, ball_parked, &pos_hist, 0, &mut ue) {
                return None;
            }
            if UPDATE {
                self.set_root(init, pos_hist[0], ue);
            }
            (init, ue, 0)
        };
        if start_k == n {
            if !using_exact {
                if !ball_cache.check_step(scratch, ball_parked, &pos_hist, n, &mut using_exact) {
                    self.clear();
                    return None;
                }
                if UPDATE && using_exact {
                    self.count = n + 1;
                    self.using_exact = true;
                }
            }
            return Some((fast, pos_hist, using_exact));
        }
        for k in start_k..n {
            let c = tape[k];
            let ctrl = CarControls {
                throttle: c.throttle,
                steer: c.steer,
                handbrake: c.handbrake,
                boost: c.boost,
                ..CarControls::default()
            };
            if !fast.step_tick_mode::<PROBE>(fast_cfg, world, ctrl) {
                return None;
            }
            let step = k + 1;
            pos_hist[step] = fast.state().phys.pos;
            let was_exact = using_exact;
            if !ball_cache.check_step(scratch, ball_parked, &pos_hist, step, &mut using_exact) {
                if !was_exact {
                    self.clear();
                }
                return None;
            }
            if UPDATE {
                self.write_step(step, keys[k], fast, pos_hist[step], using_exact);
            }
        }
        Some((fast, pos_hist, using_exact))
    }
}

#[inline]
fn shift_index(s: i64) -> usize {
    debug_assert!(SHIFTS.contains(&s));
    (s - SHIFT_MIN) as usize
}

#[inline]
fn ordered_pair(center: i64, d: i64) -> [Option<i64>; 2] {
    let neg = center.checked_sub(d).filter(|s| SHIFTS.contains(s));
    let pos = center.checked_add(d).filter(|s| SHIFTS.contains(s));
    match (neg, pos) {
        (Some(a), Some(b)) if (b.unsigned_abs(), b) < (a.unsigned_abs(), a) => [Some(b), Some(a)],
        (a, b) => [a, b],
    }
}

/// Safety margin added to exact cost limits when screening discrete ground patterns with
/// unquantized `step_tick_probe` (`PROBE = true`) before running exact `PROBE = false` checks.
const PROBE_SCREEN_MARGIN: f32 = 0.08;

struct SweepState {
    evaluated: [bool; NUM_SHIFTS],
    cost_at: [f32; NUM_SHIFTS],
    costs: [(i64, f32); NUM_SHIFTS],
    groups: [usize; NUM_SHIFTS],
    evaluated_count: usize,
    zero_idx: Option<usize>,
    best_cost: f32,
    pref_minus: Option<i64>,
    pref_center: Option<i64>,
    pref_plus: Option<i64>,
    checked_minus: bool,
    checked_center: bool,
    checked_plus: bool,
}

impl SweepState {
    fn new(preferred: i64) -> Self {
        let pref_minus = preferred.checked_sub(1).filter(|s| SHIFTS.contains(s));
        let pref_center = SHIFTS.contains(&preferred).then_some(preferred);
        let pref_plus = preferred.checked_add(1).filter(|s| SHIFTS.contains(s));
        Self {
            evaluated: [false; NUM_SHIFTS],
            cost_at: [f32::NAN; NUM_SHIFTS],
            costs: [(0, 0.0); NUM_SHIFTS],
            groups: [0; NUM_SHIFTS],
            evaluated_count: 0,
            zero_idx: None,
            best_cost: f32::INFINITY,
            pref_minus,
            pref_center,
            pref_plus,
            checked_minus: pref_minus.is_none(),
            checked_center: pref_center.is_none(),
            checked_plus: pref_plus.is_none(),
        }
    }

    #[inline]
    fn eval_one(
        &mut self,
        shift: i64,
        eval_shift: &mut impl FnMut(i64) -> (f32, usize),
    ) -> Option<f32> {
        if !SHIFTS.contains(&shift) {
            return None;
        }
        let idx = shift_index(shift);
        if self.evaluated[idx] {
            return Some(self.cost_at[idx]);
        }
        let (cost, group) = eval_shift(shift);
        self.evaluated[idx] = true;
        self.cost_at[idx] = cost;
        if shift == 0 {
            self.zero_idx = Some(self.evaluated_count);
        }
        if Some(shift) == self.pref_minus {
            self.checked_minus = true;
        }
        if Some(shift) == self.pref_center {
            self.checked_center = true;
        }
        if Some(shift) == self.pref_plus {
            self.checked_plus = true;
        }
        if cost.is_finite() && cost < self.best_cost {
            self.best_cost = cost;
        }
        self.costs[self.evaluated_count] = (shift, cost);
        self.groups[self.evaluated_count] = group;
        self.evaluated_count += 1;
        Some(cost)
    }

    #[inline]
    fn can_early_exit(&self) -> bool {
        self.checked_minus
            && self.checked_center
            && self.checked_plus
            && self.best_cost.is_finite()
            && self.best_cost < SHIFT_EARLY_EXIT_COST
    }

    #[cfg(test)]
    fn finish(&self, target_chained: bool) -> Option<(i64, f32, Option<i64>)> {
        // The midpoint rule (shift 0) unless another shift is strictly better.
        let mut best = self.zero_idx?;
        let zero_cost = self.costs[best].1;
        for (i, &(_, cost)) in self.costs[..self.evaluated_count].iter().enumerate() {
            if cost < self.costs[best].1 - 1e-6 {
                best = i;
            }
        }
        let chosen = self.costs[best];
        let rec = (target_chained && chosen.1 < zero_cost - 1e-6).then_some(chosen.0);
        Some((chosen.0, chosen.1, rec))
    }

    /// Re-evaluates ONLY the top-2 distinct best tape-group shifts plus shift `0` using exact
    /// `eval_exact`, preserving the midpoint-rule (`shift == 0`) and earliest-visit `1e-6`
    /// tie-breaking plus exact `recorded_shift`.
    fn finish_verified(
        &self,
        target_chained: bool,
        mut eval_exact: impl FnMut(i64) -> f32,
    ) -> Option<(i64, f32, Option<i64>)> {
        let zero_idx = self.zero_idx?;
        let zero_cost = eval_exact(0);
        let zero_group = self.groups[zero_idx];
        let mut top: [Option<usize>; 2] = [None; 2];
        for (i, &(_, cost)) in self.costs[..self.evaluated_count].iter().enumerate() {
            if !cost.is_finite() {
                continue;
            }
            let grp = self.groups[i];
            match top[0] {
                None => top[0] = Some(i),
                Some(i0) => {
                    let c0 = self.costs[i0].1;
                    let g0 = self.groups[i0];
                    if cost < c0 {
                        if grp != g0 {
                            top[1] = Some(i0);
                        }
                        top[0] = Some(i);
                    } else if grp != g0 && top[1].is_none_or(|i1| cost < self.costs[i1].1) {
                        top[1] = Some(i);
                    }
                }
            }
        }
        let mut verify = [None::<usize>; 2];
        let mut vn = 0usize;
        for idx in top.into_iter().flatten() {
            if idx != zero_idx && self.groups[idx] != zero_group {
                verify[vn] = Some(idx);
                vn += 1;
            }
        }
        if vn == 2
            && let (Some(a), Some(b)) = (verify[0], verify[1])
            && b < a
        {
            verify.swap(0, 1);
        }
        let mut chosen = (0i64, zero_cost);
        for idx in verify[..vn].iter().flatten().copied() {
            let s = self.costs[idx].0;
            let c = eval_exact(s);
            if c < chosen.1 - 1e-6 {
                chosen = (s, c);
            }
        }
        let rec = (target_chained && chosen.1 < zero_cost - 1e-6).then_some(chosen.0);
        Some((chosen.0, chosen.1, rec))
    }
}

/// Coarse-to-fine sweep core over `SHIFTS` outward from `preferred`, returning the populated
/// [`SweepState`] with zero duplicate shift evaluations.
///
/// - **Immediate early exit:** once `preferred`, any `preferred ± 1` inside `SHIFTS`, and shift `0`
///   are evaluated with `best_cost < SHIFT_EARLY_EXIT_COST`, stops immediately.
/// - **Stage 1 (local window):** evaluates `|shift - preferred| <= 6` outward plus shift `0`. If
///   `best_cost < 0.18`, expands up to `±10` on any `preferred ± 6` boundary that is tied for best
///   and strictly improving outward, then stops.
/// - **Stage 2 (global coarse-to-fine):** only when Stage 1 leaves `best_cost >= 0.18`, sweeps
///   remaining shifts in `-24..=40` at stride `3` (plus endpoint `40`), takes the top `2` distinct
///   lowest-cost coarse shifts separated by `>= 3` ticks, and evaluates their `±2` neighbors.
fn run_sweep_shifts(preferred: i64, mut eval_shift: impl FnMut(i64) -> (f32, usize)) -> SweepState {
    let mut st = SweepState::new(preferred);

    // Stage 1: local window `|shift - preferred| <= STAGE1_RADIUS` outward from `preferred`.
    if st.eval_one(preferred, &mut eval_shift).is_some() && st.can_early_exit() {
        let _ = st.eval_one(0, &mut eval_shift);
        return st;
    }
    for d in 1..=STAGE1_RADIUS {
        for s in ordered_pair(preferred, d).into_iter().flatten() {
            let _ = st.eval_one(s, &mut eval_shift);
            if st.can_early_exit() {
                let _ = st.eval_one(0, &mut eval_shift);
                return st;
            }
        }
    }
    // Always include shift `0` for the midpoint-rule tie-break and `zero_cost` / `recorded_shift`.
    let _ = st.eval_one(0, &mut eval_shift);
    if st.best_cost.is_finite() && st.best_cost < STAGE1_STOP_COST {
        let dirs = if preferred < 0 {
            [1i64, -1]
        } else {
            [-1i64, 1]
        };
        for dir in dirs {
            let Some(edge) = preferred
                .checked_add(dir * STAGE1_RADIUS)
                .filter(|s| SHIFTS.contains(s))
            else {
                continue;
            };
            let c_edge = st.cost_at[shift_index(edge)];
            if !c_edge.is_finite() || c_edge > st.best_cost + 1e-6 {
                continue;
            }
            let improving_outward = preferred
                .checked_add(dir * (STAGE1_RADIUS - 1))
                .filter(|s| SHIFTS.contains(s))
                .is_none_or(|inner| {
                    let ci = st.cost_at[shift_index(inner)];
                    !ci.is_finite() || c_edge < ci - 1e-6
                });
            if !improving_outward {
                continue;
            }
            let mut prev_c = c_edge;
            for step in (STAGE1_RADIUS + 1)..=STAGE1_EXPAND_MAX {
                let Some(s) = preferred
                    .checked_add(dir * step)
                    .filter(|s| SHIFTS.contains(s))
                else {
                    break;
                };
                let Some(c) = st.eval_one(s, &mut eval_shift) else {
                    break;
                };
                if !c.is_finite() || c >= prev_c - 1e-6 {
                    break;
                }
                prev_c = c;
            }
        }
        return st;
    }

    // Stage 2: global stride-3 coarse sweep (plus endpoint `40`), then `±2` around top 2 peaks.
    const NUM_COARSE: usize = 23;
    let mut coarse = [0i64; NUM_COARSE];
    let mut ci = 0usize;
    let mut s = SHIFT_MIN;
    while s <= SHIFT_MAX {
        coarse[ci] = s;
        ci += 1;
        s += STAGE2_STRIDE;
    }
    if coarse[ci - 1] != SHIFT_MAX {
        coarse[ci] = SHIFT_MAX;
        ci += 1;
    }
    debug_assert_eq!(ci, NUM_COARSE);
    coarse[..ci].sort_by_key(|&x| (x.abs_diff(preferred), x.unsigned_abs(), x));
    for &cs in &coarse[..ci] {
        let _ = st.eval_one(cs, &mut eval_shift);
    }

    let mut cands = [0i64; NUM_COARSE];
    let mut cand_len = 0usize;
    for &cs in &coarse[..ci] {
        if !st.cost_at[shift_index(cs)].is_finite() {
            continue;
        }
        let lo = (cs - 2).max(SHIFT_MIN);
        let hi = (cs + 2).min(SHIFT_MAX);
        if (lo..=hi).any(|nb| !st.evaluated[shift_index(nb)]) {
            cands[cand_len] = cs;
            cand_len += 1;
        }
    }
    cands[..cand_len].sort_by(|&a, &b| {
        st.cost_at[shift_index(a)]
            .total_cmp(&st.cost_at[shift_index(b)])
            .then_with(|| a.abs_diff(preferred).cmp(&b.abs_diff(preferred)))
            .then_with(|| a.unsigned_abs().cmp(&b.unsigned_abs()))
            .then_with(|| a.cmp(&b))
    });
    let mut peaks: [Option<i64>; 2] = [None; 2];
    let mut peak_len = 0usize;
    for &cs in &cands[..cand_len] {
        if peak_len == 0 || peaks[0].is_none_or(|p0| cs.abs_diff(p0) >= 3) {
            peaks[peak_len] = Some(cs);
            peak_len += 1;
            if peak_len == 2 {
                break;
            }
        }
    }
    for center in peaks.into_iter().flatten() {
        for d in 1..=2 {
            for nb in ordered_pair(center, d).into_iter().flatten() {
                let _ = st.eval_one(nb, &mut eval_shift);
            }
        }
    }
    st
}

/// Screens `SHIFTS` via `eval_probe` (returning `(probe_cost, quantized_tape_group)`), then
/// re-evaluates ONLY the top-2 distinct best tape-group shifts plus shift `0` with `eval_exact`
/// to pick the final `(chosen_shift, exact_cost, recorded_shift)` with exact `1e-6` tie-breaking.
#[cfg(test)]
fn sweep_shifts_screened(
    preferred: i64,
    target_chained: bool,
    eval_probe: impl FnMut(i64) -> (f32, usize),
    eval_exact: impl FnMut(i64) -> f32,
) -> Option<(i64, f32, Option<i64>)> {
    run_sweep_shifts(preferred, eval_probe).finish_verified(target_chained, eval_exact)
}

#[cfg(test)]
fn sweep_shifts(
    preferred: i64,
    target_chained: bool,
    mut eval_shift: impl FnMut(i64) -> f32,
) -> Option<(i64, f32, Option<i64>)> {
    run_sweep_shifts(preferred, |s| (eval_shift(s), shift_index(s))).finish(target_chained)
}

#[inline]
fn controls_at_entry(
    entries: &[(i64, f32, f32, bool, bool)],
    own_entry: (i64, f32, f32, bool, bool),
    shift: i64,
    tau: i64,
) -> (i64, f32, f32, bool, bool) {
    let i = entries.partition_point(|e| e.0 + shift <= tau);
    if i == 0 { own_entry } else { entries[i - 1] }
}

const MAX_TICKS: usize = 24;
const MAX_TICK_STATES: usize = MAX_TICKS + 1;

#[derive(Clone, Copy)]
enum Channel {
    Handbrake,
    Boost,
}

impl Channel {
    #[inline]
    fn get(self, c: TickCtrl) -> bool {
        match self {
            Self::Handbrake => c.handbrake,
            Self::Boost => c.boost,
        }
    }

    #[inline]
    fn set(self, c: &mut TickCtrl, v: bool) {
        match self {
            Self::Handbrake => c.handbrake = v,
            Self::Boost => c.boost = v,
        }
    }
}

/// Visits constant, single-switch, and optional coarse 2-switch pulse patterns for `channel` on
/// `tape`, reusing two stack [`FastPrefix`] slots (`pfx0` for constant prefixes and `pfx1` for
/// the active single-switch prefix during 2-switch pulses) with zero heap allocation.
///
/// `visit` returns `false` once 2-switch pulses can no longer beat the early-exit floor.
#[allow(clippy::too_many_arguments)]
fn visit_channel_patterns<const PROBE: bool>(
    tape: &[TickCtrl],
    channel: Channel,
    with_pulses: bool,
    initial_pulses_ok: bool,
    fast_init: Option<FastCar>,
    fast_cfg: &FastPlaneConfig,
    world: Option<&SoccarStaticWorld>,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    ball_cache: &mut ExactBallCache,
    pfx0: &mut FastPrefix<MAX_TICK_STATES, PROBE>,
    pfx1: &mut FastPrefix<MAX_TICK_STATES, PROBE>,
    cand_arr: &mut [TickCtrl; MAX_TICKS],
    cand_key: &mut [u32; MAX_TICKS],
    mut visit: impl FnMut(
        &mut Arena,
        &mut bool,
        &mut ExactBallCache,
        &mut FastPrefix<MAX_TICK_STATES, PROBE>,
        &[TickCtrl],
        &[u32],
        bool,
        bool,
    ) -> bool,
) {
    let n = tape.len();
    let fill_const = |cand: &mut [TickCtrl], keys: &mut [u32], val: bool| -> bool {
        let mut differs = false;
        for (k, (&src, dst)) in tape.iter().zip(cand.iter_mut()).enumerate() {
            let mut c = src;
            differs |= channel.get(src) != val;
            channel.set(&mut c, val);
            *dst = c;
            keys[k] = pack_quantized_ctrl(c);
        }
        differs
    };
    let fill_pat =
        |cand: &mut [TickCtrl], keys: &mut [u32], start: bool, s1: usize, s2: usize| -> bool {
            let mut differs = false;
            for (k, (&src, dst)) in tape.iter().zip(cand.iter_mut()).enumerate() {
                let v = if k < s1 || k >= s2 { start } else { !start };
                let mut c = src;
                differs |= channel.get(src) != v;
                channel.set(&mut c, v);
                *dst = c;
                keys[k] = pack_quantized_ctrl(c);
            }
            differs
        };

    let mut pulses_ok = with_pulses && n >= 4 && initial_pulses_ok;
    for start in [false, true] {
        let pfx = if start { &mut *pfx1 } else { &mut *pfx0 };
        if fill_const(&mut cand_arr[..n], &mut cand_key[..n], start) {
            pulses_ok &= visit(
                scratch,
                ball_parked,
                ball_cache,
                pfx,
                &cand_arr[..n],
                &cand_key[..n],
                true,
                false,
            );
        } else if n >= 3
            && let Some(init) = fast_init
            && pfx.lcp(&cand_key[..n]) < n - 1
        {
            let _ = pfx.roll::<true>(
                init,
                fast_cfg,
                world,
                scratch,
                ball_parked,
                ball_cache,
                &cand_arr[..n - 1],
                &cand_key[..n - 1],
            );
        }
        for s1 in 1..n {
            if fill_pat(&mut cand_arr[..n], &mut cand_key[..n], start, s1, n) {
                pulses_ok &= visit(
                    scratch,
                    ball_parked,
                    ball_cache,
                    pfx,
                    &cand_arr[..n],
                    &cand_key[..n],
                    false,
                    false,
                );
            }
        }
    }

    if !pulses_ok {
        return;
    }
    let last_s1 = if (n - 3) & 1 == 1 { n - 3 } else { n - 4 };
    for start in [false, true] {
        if let Some(init) = fast_init {
            let _ = fill_const(&mut cand_arr[..n], &mut cand_key[..n], start);
            if pfx0.lcp(&cand_key[..last_s1]) < last_s1 {
                let _ = pfx0.roll::<true>(
                    init,
                    fast_cfg,
                    world,
                    scratch,
                    ball_parked,
                    ball_cache,
                    &cand_arr[..last_s1],
                    &cand_key[..last_s1],
                );
            }
        }
        let mut s1 = 1usize;
        while s1 + 2 < n {
            let has_multi_s2 = s1 + 4 < n;
            if has_multi_s2 && let Some(init) = fast_init {
                let rem = (n - 1) - (s1 + 2);
                let last_s2 = s1 + 2 + (rem & !1);
                let _ = fill_pat(&mut cand_arr[..n], &mut cand_key[..n], start, s1, n);
                let l0 = pfx0.lcp(&cand_key[..last_s2]);
                if l0 > 0 {
                    pfx1.copy_prefix_from(pfx0, l0);
                } else {
                    pfx1.clear();
                }
                let _ = pfx1.roll::<true>(
                    init,
                    fast_cfg,
                    world,
                    scratch,
                    ball_parked,
                    ball_cache,
                    &cand_arr[..last_s2],
                    &cand_key[..last_s2],
                );
            }
            let mut s2 = s1 + 2;
            while s2 < n {
                if fill_pat(&mut cand_arr[..n], &mut cand_key[..n], start, s1, s2) {
                    let pfx = if has_multi_s2 { &mut *pfx1 } else { &mut *pfx0 };
                    if !visit(
                        scratch,
                        ball_parked,
                        ball_cache,
                        pfx,
                        &cand_arr[..n],
                        &cand_key[..n],
                        false,
                        true,
                    ) {
                        return;
                    }
                }
                s2 += 2;
            }
            s1 += 2;
        }
    }
}

const MAX_TAIL_TICKS: usize = 18;

struct TailTape {
    ctrls: [TickCtrl; MAX_TAIL_TICKS],
    len: usize,
}

#[derive(Clone, Copy)]
struct FastMid<const PROBE: bool> {
    car: FastCar,
    pos_hist: [Vec3A; MAX_TICK_STATES],
    using_exact: bool,
}

#[derive(Clone, Copy)]
struct Eval1<const PROBE: bool> {
    phys1: f32,
    eb1: f32,
    latched1: bool,
    fast_mid: Option<FastMid<PROBE>>,
}

#[derive(Clone, Copy)]
struct Eval2 {
    phys1: f32,
    phys2: Option<f32>,
    eb1: f32,
    eb2: Option<f32>,
    latched1: bool,
}

struct RollCtx<'a> {
    state: &'a CarState,
    now_tick: u64,
    scratch_ball: BallState,
    near_ball: bool,
    fast_init: Option<FastCar>,
    fast_cfg: &'a FastPlaneConfig,
    world: Option<&'a SoccarStaticWorld>,
    target_pos: Vec3A,
    target_vel: Vec3A,
    target_ang: Vec3A,
    target_rot: Option<Quat>,
    pos_weight: f32,
}

impl RollCtx<'_> {
    #[inline]
    fn score_end(&self, end: &CarState) -> f32 {
        (end.phys.pos - self.target_pos).length() * self.pos_weight
            + (end.phys.vel - self.target_vel).length() / 50.0
            + rot_err_vec(&end.phys.rot_mat, self.target_rot).length() / 0.02
            + (end.phys.ang_vel - self.target_ang).length() / 0.3
    }

    #[inline]
    fn roll_bullet<const PROBE: bool>(&self, scratch: &mut Arena, tape: &[TickCtrl]) -> CarState {
        if self.near_ball {
            scratch.set_ball_state(self.scratch_ball);
        }
        seed_car(scratch, *self.state, self.now_tick);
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
            if PROBE {
                scratch.step_tick_probe();
            } else {
                scratch.step_tick();
            }
        }
        *scratch.get_car_state(0)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_2_p1_prefixed<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        pfx: &mut FastPrefix<MAX_TICK_STATES, PROBE>,
        cand: &[TickCtrl],
        keys: &[u32],
        update: bool,
    ) -> Eval1<PROBE> {
        let fast_mid = self.fast_init.and_then(|init| {
            let res = if update {
                pfx.roll::<true>(
                    init,
                    self.fast_cfg,
                    self.world,
                    scratch,
                    ball_parked,
                    ball_cache,
                    cand,
                    keys,
                )
            } else {
                pfx.roll::<false>(
                    init,
                    self.fast_cfg,
                    self.world,
                    scratch,
                    ball_parked,
                    ball_cache,
                    cand,
                    keys,
                )
            };
            res.map(|(car, pos_hist, using_exact)| FastMid {
                car,
                pos_hist,
                using_exact,
            })
        });
        let end1 = if let Some(mid) = fast_mid {
            *mid.car.state()
        } else {
            self.roll_bullet::<PROBE>(scratch, cand)
        };
        let phys1 = self.score_end(&end1);
        let eb1 = end1.boost;
        let latched1 = end1.is_boosting && end1.boosting_time < 0.095;
        Eval1 {
            phys1,
            eb1,
            latched1,
            fast_mid,
        }
    }

    #[inline]
    fn eval_2_tail<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        lookahead_2: Option<&(TargetUpdate, TailTape)>,
        cand: &[TickCtrl],
        p1: Eval1<PROBE>,
    ) -> Eval2 {
        let Some((u2, tail_tape)) = lookahead_2 else {
            return Eval2 {
                phys1: p1.phys1,
                phys2: None,
                eb1: p1.eb1,
                eb2: None,
                latched1: p1.latched1,
            };
        };
        let tail = &tail_tape.ctrls[..tail_tape.len];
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
                if !fast.step_tick_mode::<PROBE>(self.fast_cfg, self.world, ctrl) {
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
                let _ = self.roll_bullet::<PROBE>(scratch, cand);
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
                if PROBE {
                    scratch.step_tick_probe();
                } else {
                    scratch.step_tick();
                }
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
    }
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
    let mut found: [Option<TargetUpdate>; 2] = [None; 2];
    let mut found_len = 0usize;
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
        found[found_len] = Some(TargetUpdate {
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
        found_len += 1;
        if found_len == needed {
            break;
        }
    }
    if found_len < needed {
        return None;
    }
    let first_upd = found[0]?;
    let target = if ctx.fit_on_next_update {
        first_upd
    } else {
        found[1]?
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
    let rctx = RollCtx {
        state,
        now_tick,
        scratch_ball,
        near_ball,
        fast_init,
        fast_cfg: &fast_cfg,
        world,
        target_pos,
        target_vel,
        target_ang,
        target_rot,
        pos_weight,
    };
    const ZERO_CTRL: TickCtrl = TickCtrl {
        throttle: 0.0,
        steer: 0.0,
        handbrake: false,
        boost: false,
    };
    let n_ticks = ticks_ac as usize;
    let fill_tape_for_shift = |entries: &[(i64, f32, f32, bool, bool)],
                               shift: i64,
                               release: Option<(i64, i64)>,
                               out: &mut [TickCtrl]| {
        for (k, slot) in out.iter_mut().enumerate() {
            let tau = t_a + 1 + k as i64;
            let e = controls_at_entry(entries, own_entry, shift, tau);
            let released = release.is_some_and(|(from, to)| tau >= from && tau < to);
            *slot = TickCtrl {
                throttle: e.1,
                steer: e.2,
                handbrake: e.3,
                boost: e.4 && !released,
            };
        }
    };
    // Strictly isolated probe (`PROBE = true`) and exact (`PROBE = false`) prefix caches.
    let mut probe_pfx0 = FastPrefix::<MAX_TICK_STATES, true>::new();
    let mut probe_pfx1 = FastPrefix::<MAX_TICK_STATES, true>::new();
    let mut exact_pfx0 = FastPrefix::<MAX_TICK_STATES, false>::new();
    let mut cand_arr = [ZERO_CTRL; MAX_TICKS];
    let mut cand_key = [0u32; MAX_TICKS];
    let mut sim_hashes = [0u64; NUM_SHIFTS];
    let mut sim_costs = [0.0f32; NUM_SHIFTS];
    let mut sim_keys = [[0u32; MAX_TICKS]; NUM_SHIFTS];
    let (shift, mut best_phys, recorded_shift) = if changes {
        // Screen candidate shifts with `PROBE = true` (`step_tick_probe`), deduplicating identical
        // quantized `TickCtrl` tapes and reusing probe prefixes, then re-evaluate ONLY the top-2
        // distinct best tape-group shifts plus shift `0` with exact `PROBE = false` (`step_tick`).
        let preferred = car_shift.unwrap_or(0);
        let mut sim_len = 0usize;
        let sweep = run_sweep_shifts(preferred, |shift| {
            fill_tape_for_shift(&entries, shift, None, &mut cand_arr[..n_ticks]);
            let h = pack_quantized_tape(&cand_arr[..n_ticks], &mut cand_key[..n_ticks]);
            for i in 0..sim_len {
                if sim_hashes[i] == h && sim_keys[i][..n_ticks] == cand_key[..n_ticks] {
                    return (sim_costs[i], i);
                }
            }
            let tape_slice = &cand_arr[..n_ticks];
            let key_slice = &cand_key[..n_ticks];
            let fast_end = fast_init.and_then(|init| {
                let l0 = probe_pfx0.lcp(key_slice);
                let l1 = probe_pfx1.lcp(key_slice);
                let res = if probe_pfx0.count == 0 {
                    probe_pfx0.roll::<true>(
                        init,
                        &fast_cfg,
                        world,
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        tape_slice,
                        key_slice,
                    )
                } else if shift <= preferred {
                    if l1 > l0 && sim_len < 3 {
                        probe_pfx1.roll::<false>(
                            init,
                            &fast_cfg,
                            world,
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            tape_slice,
                            key_slice,
                        )
                    } else {
                        if l1 > l0 {
                            probe_pfx0.copy_prefix_from(&probe_pfx1, l1);
                        }
                        probe_pfx0.roll::<true>(
                            init,
                            &fast_cfg,
                            world,
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            tape_slice,
                            key_slice,
                        )
                    }
                } else if sim_len < 3 {
                    probe_pfx0.roll::<false>(
                        init,
                        &fast_cfg,
                        world,
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        tape_slice,
                        key_slice,
                    )
                } else {
                    if l0 > l1 {
                        probe_pfx1.copy_prefix_from(&probe_pfx0, l0);
                    }
                    probe_pfx1.roll::<true>(
                        init,
                        &fast_cfg,
                        world,
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        tape_slice,
                        key_slice,
                    )
                };
                res.map(|(car, _, _)| car.into_state())
            });
            let end = fast_end.unwrap_or_else(|| rctx.roll_bullet::<true>(scratch, tape_slice));
            let cost = rctx.score_end(&end);
            let grp = sim_len;
            if sim_len < NUM_SHIFTS {
                sim_hashes[sim_len] = h;
                sim_costs[sim_len] = cost;
                sim_keys[sim_len][..n_ticks].copy_from_slice(key_slice);
                sim_len += 1;
            }
            (cost, grp)
        });
        sweep.finish_verified(target_chained, |shift| {
            fill_tape_for_shift(&entries, shift, None, &mut cand_arr[..n_ticks]);
            let _ = pack_quantized_tape(&cand_arr[..n_ticks], &mut cand_key[..n_ticks]);
            let tape_slice = &cand_arr[..n_ticks];
            let key_slice = &cand_key[..n_ticks];
            let fast_end = fast_init.and_then(|init| {
                exact_pfx0
                    .roll::<true>(
                        init,
                        &fast_cfg,
                        world,
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        tape_slice,
                        key_slice,
                    )
                    .map(|(car, _, _)| car.into_state())
            });
            let end = fast_end.unwrap_or_else(|| rctx.roll_bullet::<false>(scratch, tape_slice));
            rctx.score_end(&end)
        })?
    } else {
        fill_tape_for_shift(&entries, shift_hint, None, &mut cand_arr[..n_ticks]);
        let _ = pack_quantized_tape(&cand_arr[..n_ticks], &mut cand_key[..n_ticks]);
        let tape_slice = &cand_arr[..n_ticks];
        let key_slice = &cand_key[..n_ticks];
        let fast_end = fast_init.and_then(|init| {
            exact_pfx0
                .roll::<true>(
                    init,
                    &fast_cfg,
                    world,
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    tape_slice,
                    key_slice,
                )
                .map(|(car, _, _)| car.into_state())
        });
        let end = fast_end.unwrap_or_else(|| rctx.roll_bullet::<false>(scratch, tape_slice));
        (shift_hint, rctx.score_end(&end), None)
    };
    let mut tape_arr = [ZERO_CTRL; MAX_TICKS];
    let mut best_arr = [ZERO_CTRL; MAX_TICKS];
    fill_tape_for_shift(&entries, shift, None, &mut tape_arr[..n_ticks]);
    let tape = &mut tape_arr[..n_ticks];
    // When not using fit_on_next_update, preserve the original latch-release pass over the two-update span,
    // deduplicating quantized tapes, screening candidates with `PROBE = true`, and verifying with exact
    // `PROBE = false` only when `probe_cost < release_cost + PROBE_SCREEN_MARGIN`.
    if !ctx.fit_on_next_update {
        let mut release: Option<(i64, i64)> = None;
        let mut release_cost = best_phys;
        let mut base_key = [0u32; MAX_TICKS];
        let base_h = pack_quantized_tape(tape, &mut base_key[..n_ticks]);
        sim_hashes[0] = base_h;
        sim_keys[0][..n_ticks].copy_from_slice(&base_key[..n_ticks]);
        let mut rel_len = 1usize;
        let mut probe_base_slot: Option<bool> = None;
        let mut exact_base_ready = false;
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
                fill_tape_for_shift(&entries, shift, Some((tau, to)), &mut cand_arr[..n_ticks]);
                let h = pack_quantized_tape(&cand_arr[..n_ticks], &mut cand_key[..n_ticks]);
                if (0..rel_len).any(|idx| {
                    sim_hashes[idx] == h && sim_keys[idx][..n_ticks] == cand_key[..n_ticks]
                }) {
                    continue;
                }
                if rel_len < NUM_SHIFTS {
                    sim_hashes[rel_len] = h;
                    sim_keys[rel_len][..n_ticks].copy_from_slice(&cand_key[..n_ticks]);
                    rel_len += 1;
                }
                let probe_fast_end = fast_init.and_then(|init| {
                    let use_pfx1 = match probe_base_slot {
                        Some(flag) => flag,
                        None => {
                            let flag = if probe_pfx0.lcp(&base_key[..n_ticks]) == n_ticks {
                                false
                            } else if probe_pfx1.lcp(&base_key[..n_ticks]) == n_ticks {
                                true
                            } else {
                                let _ = probe_pfx0.roll::<true>(
                                    init,
                                    &fast_cfg,
                                    world,
                                    scratch,
                                    ball_parked,
                                    &mut ball_cache,
                                    tape,
                                    &base_key[..n_ticks],
                                );
                                false
                            };
                            probe_base_slot = Some(flag);
                            flag
                        }
                    };
                    let base_pfx = if use_pfx1 {
                        &mut probe_pfx1
                    } else {
                        &mut probe_pfx0
                    };
                    base_pfx
                        .roll::<false>(
                            init,
                            &fast_cfg,
                            world,
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &cand_arr[..n_ticks],
                            &cand_key[..n_ticks],
                        )
                        .map(|(car, _, _)| car.into_state())
                });
                let probe_end = probe_fast_end
                    .unwrap_or_else(|| rctx.roll_bullet::<true>(scratch, &cand_arr[..n_ticks]));
                let probe_cost = rctx.score_end(&probe_end);
                if !probe_cost.is_finite() || probe_cost >= release_cost + PROBE_SCREEN_MARGIN {
                    continue;
                }
                let exact_fast_end = fast_init.and_then(|init| {
                    if !exact_base_ready {
                        if exact_pfx0.lcp(&base_key[..n_ticks]) < n_ticks {
                            let _ = exact_pfx0.roll::<true>(
                                init,
                                &fast_cfg,
                                world,
                                scratch,
                                ball_parked,
                                &mut ball_cache,
                                tape,
                                &base_key[..n_ticks],
                            );
                        }
                        exact_base_ready = true;
                    }
                    exact_pfx0
                        .roll::<false>(
                            init,
                            &fast_cfg,
                            world,
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &cand_arr[..n_ticks],
                            &cand_key[..n_ticks],
                        )
                        .map(|(car, _, _)| car.into_state())
                });
                let exact_end = exact_fast_end
                    .unwrap_or_else(|| rctx.roll_bullet::<false>(scratch, &cand_arr[..n_ticks]));
                let cost = rctx.score_end(&exact_end);
                if cost < release_cost - 1e-6 {
                    release = Some((tau, to));
                    release_cost = cost;
                }
            }
        }
        if release.is_some() {
            fill_tape_for_shift(&entries, shift, release, tape);
        }
    }
    // Optional second grounded update for 2-interval `handbrake_val` and 12-tick boost-latch carryover lookahead.
    let lookahead_2: Option<(TargetUpdate, TailTape)> = if can_refine_hb || can_refine_boost {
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
            let orig_entries_len = entries.len();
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
                entries.push((
                    ctx.control_change_tick(g),
                    c.throttle,
                    c.steer,
                    c.handbrake,
                    c.boost,
                ));
            }
            let mut tail_ctrls = [ZERO_CTRL; MAX_TAIL_TICKS];
            let tail_len = (u2.tick - t_c) as usize;
            for (k, slot) in tail_ctrls[..tail_len].iter_mut().enumerate() {
                let tau = t_c + 1 + k as i64;
                let e = controls_at_entry(&entries, own_entry, shift, tau);
                *slot = TickCtrl {
                    throttle: e.1,
                    steer: e.2,
                    handbrake: e.3,
                    boost: e.4,
                };
            }
            entries.truncate(orig_entries_len);
            (
                u2,
                TailTape {
                    ctrls: tail_ctrls,
                    len: tail_len,
                },
            )
        })
    } else {
        None
    };
    let hb_total = |r: Eval2| r.phys1 + 0.30 * r.phys2.unwrap_or(0.0);
    // Independent handbrake edge/pulse timing inside [t_a + 1..=t_c] with 2-interval carryover scoring.
    // Candidates are screened with `PROBE = true` (`probe_pfx0/1`) and verified with exact
    // `PROBE = false` (`exact_pfx0`) only when competitive (`probe_total < limit + PROBE_SCREEN_MARGIN`).
    let mut hb_improved = false;
    let mut hb_base_eval: Option<Eval2> = None;
    if can_refine_hb {
        let _ = pack_quantized_tape(tape, &mut cand_key[..n_ticks]);
        let base_p1_ev = rctx.eval_2_p1_prefixed::<false>(
            scratch,
            ball_parked,
            &mut ball_cache,
            &mut exact_pfx0,
            tape,
            &cand_key[..n_ticks],
            true,
        );
        let base_eval = rctx.eval_2_tail::<false>(
            scratch,
            ball_parked,
            &mut ball_cache,
            lookahead_2.as_ref(),
            tape,
            base_p1_ev,
        );
        let base_p1 = base_eval.phys1;
        let base_total = hb_total(base_eval);
        if base_p1.is_finite() && base_total.is_finite() && base_total > 0.04 {
            let mut best_cand: Option<(f32, f32)> = None;
            let initial_pulses_ok = (base_total - 0.08).min(base_total * 0.88) > 0.0
                && base_total >= SHIFT_EARLY_EXIT_COST;
            visit_channel_patterns::<true>(
                tape,
                Channel::Handbrake,
                true,
                initial_pulses_ok,
                fast_init,
                &fast_cfg,
                world,
                scratch,
                ball_parked,
                &mut ball_cache,
                &mut probe_pfx0,
                &mut probe_pfx1,
                &mut cand_arr,
                &mut cand_key,
                |scratch, ball_parked, ball_cache, pfx, cand, keys, update, is_pulse| {
                    let min_drop = if is_pulse { 0.08 } else { 0.04 };
                    let max_ratio = if is_pulse { 0.88 } else { 0.94 };
                    let limit = (base_total - min_drop)
                        .min(base_total * max_ratio)
                        .min(best_cand.map_or(base_total, |b| b.1) - 1e-6);
                    if limit <= 0.0 {
                        return best_cand.is_none_or(|b| b.1 >= SHIFT_EARLY_EXIT_COST);
                    }
                    let probe_limit = limit + PROBE_SCREEN_MARGIN;
                    let p1 = rctx.eval_2_p1_prefixed::<true>(
                        scratch,
                        ball_parked,
                        ball_cache,
                        pfx,
                        cand,
                        keys,
                        update,
                    );
                    if !p1.phys1.is_finite()
                        || p1.phys1 > base_p1 + 0.05 + PROBE_SCREEN_MARGIN
                        || p1.phys1 >= probe_limit
                    {
                        return true;
                    }
                    let probe_res = rctx.eval_2_tail::<true>(
                        scratch,
                        ball_parked,
                        ball_cache,
                        lookahead_2.as_ref(),
                        cand,
                        p1,
                    );
                    let probe_total = hb_total(probe_res);
                    if !probe_total.is_finite() || probe_total >= probe_limit {
                        return true;
                    }
                    let ep1 = rctx.eval_2_p1_prefixed::<false>(
                        scratch,
                        ball_parked,
                        ball_cache,
                        &mut exact_pfx0,
                        cand,
                        keys,
                        false,
                    );
                    if !ep1.phys1.is_finite() || ep1.phys1 > base_p1 + 0.05 || ep1.phys1 >= limit {
                        return true;
                    }
                    let res = rctx.eval_2_tail::<false>(
                        scratch,
                        ball_parked,
                        ball_cache,
                        lookahead_2.as_ref(),
                        cand,
                        ep1,
                    );
                    let total = hb_total(res);
                    if total.is_finite() && total < limit {
                        best_arr[..n_ticks].copy_from_slice(cand);
                        best_cand = Some((res.phys1, total));
                        return total >= SHIFT_EARLY_EXIT_COST;
                    }
                    true
                },
            );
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
            let _ = pack_quantized_tape(tape, &mut cand_key[..n_ticks]);
            let base_p1_ev = rctx.eval_2_p1_prefixed::<false>(
                scratch,
                ball_parked,
                &mut ball_cache,
                &mut exact_pfx0,
                tape,
                &cand_key[..n_ticks],
                true,
            );
            let couple_2 = lookahead_2.is_some() && base_p1_ev.latched1;
            let base_t1 = base_p1_ev.phys1 + boost_pen1(base_p1_ev.eb1);
            (base_p1_ev.phys1.is_finite() && (couple_2 || (base_t1.is_finite() && base_t1 > 0.04)))
                .then(|| {
                    rctx.eval_2_tail::<false>(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        lookahead_2.as_ref(),
                        tape,
                        base_p1_ev,
                    )
                })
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
                let next_boost_off = !controls_at_entry(&entries, own_entry, shift, t_c + 1).4;
                let mut best_cand: Option<(f32, f32)> = None;
                let initial_pulses_ok = (base_total - 0.08).min(base_total * 0.88) > 0.0
                    && base_total >= SHIFT_EARLY_EXIT_COST;
                visit_channel_patterns::<true>(
                    tape,
                    Channel::Boost,
                    boost_counter_changed,
                    initial_pulses_ok,
                    fast_init,
                    &fast_cfg,
                    world,
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &mut probe_pfx0,
                    &mut probe_pfx1,
                    &mut cand_arr,
                    &mut cand_key,
                    |scratch, ball_parked, ball_cache, pfx, cand, keys, update, is_pulse| {
                        let min_drop = if is_pulse { 0.08 } else { 0.04 };
                        let max_ratio = if is_pulse { 0.88 } else { 0.94 };
                        let best_gain = best_cand.map_or(0.0, |b| b.1);
                        let total_limit = (base_total - min_drop)
                            .min(base_total * max_ratio)
                            .min(base_total - best_gain - 1e-6);
                        if total_limit <= 0.0 {
                            return base_total - best_gain >= SHIFT_EARLY_EXIT_COST;
                        }
                        let probe_limit = total_limit + PROBE_SCREEN_MARGIN;
                        let p1 = rctx.eval_2_p1_prefixed::<true>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            pfx,
                            cand,
                            keys,
                            update,
                        );
                        // Without 2-interval lookahead, never arm a brand-new 12-tick boost latch near `t_c`
                        // that will forcibly spill into the next interval when observed boost is off after `t_c`.
                        if lookahead_2.is_none()
                            && !state.is_boosting
                            && next_boost_off
                            && p1.latched1
                            && !base_eval.latched1
                        {
                            return true;
                        }
                        let max_slack = if couple_2 && !p1.latched1 { 0.12 } else { 0.02 };
                        if !p1.phys1.is_finite()
                            || p1.phys1 > base_phys + max_slack + PROBE_SCREEN_MARGIN
                        {
                            return true;
                        }
                        let t1 = p1.phys1 + boost_pen1(p1.eb1);
                        if !t1.is_finite() || t1 >= probe_limit {
                            return true;
                        }
                        let need_tail = lookahead_2.is_some() && (couple_2 || p1.latched1);
                        let (probe_total, probe_slack) = if need_tail {
                            let res = rctx.eval_2_tail::<true>(
                                scratch,
                                ball_parked,
                                ball_cache,
                                lookahead_2.as_ref(),
                                cand,
                                p1,
                            );
                            let cand_p2 = boost_2(res);
                            if !couple_2
                                && res.latched1
                                && cand_p2 > base_p2 + 0.15 + PROBE_SCREEN_MARGIN
                            {
                                return true;
                            }
                            let unlatch_win = couple_2
                                && !res.latched1
                                && cand_p2 < base_p2 - 0.50 + PROBE_SCREEN_MARGIN;
                            let slack = if unlatch_win { 0.12 } else { 0.02 };
                            let tot = t1 + if couple_2 { 0.35 * cand_p2 } else { 0.0 };
                            (tot, slack)
                        } else {
                            (t1, 0.02)
                        };
                        if !probe_total.is_finite()
                            || p1.phys1 > base_phys + probe_slack + PROBE_SCREEN_MARGIN
                            || probe_total >= probe_limit
                        {
                            return true;
                        }
                        let ep1 = rctx.eval_2_p1_prefixed::<false>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            &mut exact_pfx0,
                            cand,
                            keys,
                            false,
                        );
                        if lookahead_2.is_none()
                            && !state.is_boosting
                            && next_boost_off
                            && ep1.latched1
                            && !base_eval.latched1
                        {
                            return true;
                        }
                        let e_max_slack = if couple_2 && !ep1.latched1 {
                            0.12
                        } else {
                            0.02
                        };
                        if !ep1.phys1.is_finite() || ep1.phys1 > base_phys + e_max_slack {
                            return true;
                        }
                        let et1 = ep1.phys1 + boost_pen1(ep1.eb1);
                        if !et1.is_finite() || et1 >= total_limit {
                            return true;
                        }
                        let e_need_tail = lookahead_2.is_some() && (couple_2 || ep1.latched1);
                        let (total, phys1_slack) = if e_need_tail {
                            let res = rctx.eval_2_tail::<false>(
                                scratch,
                                ball_parked,
                                ball_cache,
                                lookahead_2.as_ref(),
                                cand,
                                ep1,
                            );
                            let cand_p2 = boost_2(res);
                            if !couple_2 && res.latched1 && cand_p2 > base_p2 + 0.15 {
                                return true;
                            }
                            let unlatch_win = couple_2 && !res.latched1 && cand_p2 < base_p2 - 0.50;
                            let slack = if unlatch_win { 0.12 } else { 0.02 };
                            let tot = et1 + if couple_2 { 0.35 * cand_p2 } else { 0.0 };
                            (tot, slack)
                        } else {
                            (et1, 0.02)
                        };
                        if !total.is_finite() || ep1.phys1 > base_phys + phys1_slack {
                            return true;
                        }
                        let gain = base_total - total;
                        if total < base_total - min_drop
                            && total < base_total * max_ratio
                            && gain > best_gain + 1e-6
                        {
                            best_arr[..n_ticks].copy_from_slice(cand);
                            best_cand = Some((ep1.phys1, gain));
                            return total >= SHIFT_EARLY_EXIT_COST;
                        }
                        true
                    },
                );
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
        ctrl_improved = refine_ground_controls_with_fast(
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
            &fast_cfg,
            world,
            fast_init,
        );
        // Joint handbrake <-> steer re-coupling: if LM significantly shifted steer/throttle on a
        // powerslide interval, re-check single-switch handbrake edges under the fitted controls.
        if can_refine_hb && ctrl_improved {
            let _ = pack_quantized_tape(tape, &mut cand_key[..n_ticks]);
            let base_p1_ev = rctx.eval_2_p1_prefixed::<false>(
                scratch,
                ball_parked,
                &mut ball_cache,
                &mut exact_pfx0,
                tape,
                &cand_key[..n_ticks],
                true,
            );
            let base_eval = rctx.eval_2_tail::<false>(
                scratch,
                ball_parked,
                &mut ball_cache,
                lookahead_2.as_ref(),
                tape,
                base_p1_ev,
            );
            let base_p1 = base_eval.phys1;
            let base_total = hb_total(base_eval);
            if base_p1.is_finite() && base_total.is_finite() && base_total > 0.05 {
                let mut best_re: Option<(f32, f32)> = None;
                visit_channel_patterns::<true>(
                    tape,
                    Channel::Handbrake,
                    false,
                    false,
                    fast_init,
                    &fast_cfg,
                    world,
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &mut probe_pfx0,
                    &mut probe_pfx1,
                    &mut cand_arr,
                    &mut cand_key,
                    |scratch, ball_parked, ball_cache, pfx, cand, keys, update, _| {
                        let limit = (base_total - 0.05)
                            .min(base_total * 0.92)
                            .min(best_re.map_or(base_total, |b| b.1) - 1e-6);
                        if limit <= 0.0 {
                            return false;
                        }
                        let probe_limit = limit + PROBE_SCREEN_MARGIN;
                        let p1 = rctx.eval_2_p1_prefixed::<true>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            pfx,
                            cand,
                            keys,
                            update,
                        );
                        if !p1.phys1.is_finite()
                            || p1.phys1 > base_p1 + 0.05 + PROBE_SCREEN_MARGIN
                            || p1.phys1 >= probe_limit
                        {
                            return true;
                        }
                        let probe_res = rctx.eval_2_tail::<true>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            lookahead_2.as_ref(),
                            cand,
                            p1,
                        );
                        let probe_total = hb_total(probe_res);
                        if !probe_total.is_finite() || probe_total >= probe_limit {
                            return true;
                        }
                        let ep1 = rctx.eval_2_p1_prefixed::<false>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            &mut exact_pfx0,
                            cand,
                            keys,
                            false,
                        );
                        if !ep1.phys1.is_finite()
                            || ep1.phys1 > base_p1 + 0.05
                            || ep1.phys1 >= limit
                        {
                            return true;
                        }
                        let res = rctx.eval_2_tail::<false>(
                            scratch,
                            ball_parked,
                            ball_cache,
                            lookahead_2.as_ref(),
                            cand,
                            ep1,
                        );
                        let total = hb_total(res);
                        if total.is_finite() && total < limit {
                            best_arr[..n_ticks].copy_from_slice(cand);
                            best_re = Some((res.phys1, total));
                        }
                        true
                    },
                );
                if let Some((p1, _)) = best_re {
                    tape.copy_from_slice(&best_arr[..n_ticks]);
                    hb_improved = true;
                    refine_ground_controls_with_fast(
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
                        &fast_cfg,
                        world,
                        fast_init,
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
                5 => 0.03,
                4 => 0.008,
                6 => 0.02,
                0 => 0.5,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [5, 4, 6, 0]);
        assert_eq!(chosen, 4);
        assert_eq!(cost.to_bits(), 0.008f32.to_bits());
        assert_eq!(rec, Some(4));

        // Even when the last adjacent shift (`6`) is above threshold, `best_cost` from `5`
        // still exits early once `5, 4, 6, 0` are checked, and exact tie-breaking keeps `0`.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(5, true, |s| {
            visited.push(s);
            match s {
                5 | 0 => 0.02,
                4 | 6 => 0.08,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [5, 4, 6, 0]);
        assert_eq!(chosen, 0);
        assert_eq!(cost.to_bits(), 0.02f32.to_bits());
        assert_eq!(rec, None);

        // When `preferred == 0`, checks `0, -1, 1` (3 total evals, no duplicate `0`).
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                0 => 0.03,
                -1 => 0.08,
                1 => 0.005,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [0, -1, 1]);
        assert_eq!(chosen, 1);
        assert_eq!(cost.to_bits(), 0.005f32.to_bits());
        assert_eq!(rec, Some(1));

        // Boundary `preferred = 40` has no `+1` inside `SHIFTS`, so waits for `39` then `0`.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(40, true, |s| {
            visited.push(s);
            match s {
                40 => 0.02,
                39 => 0.01,
                0 => 0.5,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited, [40, 39, 0]);
        assert_eq!(chosen, 39);
        assert_eq!(cost.to_bits(), 0.01f32.to_bits());
        assert_eq!(rec, Some(39));

        // Exact threshold `SHIFT_EARLY_EXIT_COST` (`0.025`) does NOT trigger immediate exit,
        // so Stage 1 finishes the full `preferred ± 6` local window (13 evals) and stops there.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                0 => 0.12,
                -1 | 1 => 0.15,
                4 => SHIFT_EARLY_EXIT_COST,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_eq!(visited.len(), 13);
        assert_eq!(chosen, 4);
        assert_eq!(cost.to_bits(), SHIFT_EARLY_EXIT_COST.to_bits());
        assert_eq!(rec, Some(4));

        // Rejects `NaN` costs without early exit or winning the sweep, and recovers a far valley
        // via Stage-2 coarse-to-fine with zero duplicate shift evaluations.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(3, true, |s| {
            visited.push(s);
            match s {
                2..=4 => f32::NAN,
                0 => 0.5,
                -10 => 0.05,
                -11 | -9 => 0.25,
                -12 | -8 => 0.45,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert!(
            visited.len() < 45,
            "expected << 65 evals, got {}",
            visited.len()
        );
        let mut seen = [false; NUM_SHIFTS];
        for &s in &visited {
            let idx = shift_index(s);
            assert!(!seen[idx], "duplicate shift eval {s}");
            seen[idx] = true;
        }
        assert_eq!(chosen, -10);
        assert_eq!(cost.to_bits(), 0.05f32.to_bits());
        assert_eq!(rec, Some(-10));
    }

    #[test]
    fn sweep_shifts_coarse_to_fine_local_boundary_and_far_spike() {
        let assert_unique = |visited: &[i64]| {
            let mut seen = [false; NUM_SHIFTS];
            for &s in visited {
                let idx = shift_index(s);
                assert!(!seen[idx], "duplicate shift evaluation for {s}");
                seen[idx] = true;
            }
        };

        // 1. Interior minimum inside `preferred ± 6` stops at 13 evals without Stage 2.
        let mut visited = Vec::new();
        let (chosen, cost, rec) = sweep_shifts(2, true, |s| {
            visited.push(s);
            0.10 + 0.05 * (s + 3).abs() as f32
        })
        .expect("shift 0 evaluated");
        assert_unique(&visited);
        assert_eq!(visited.len(), 13);
        assert_eq!(chosen, -3);
        assert_eq!(cost.to_bits(), 0.10f32.to_bits());
        assert_eq!(rec, Some(-3));

        // 2. Boundary minimum at `preferred + 6` improving outward expands up to `±10` while dropping.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                5 => 0.22,
                6 => 0.15,
                7 => 0.12,
                8 => 0.09,
                9 => 0.14,
                _ => 0.50,
            }
        })
        .expect("shift 0 evaluated");
        assert_unique(&visited);
        assert_eq!(visited.len(), 16);
        assert_eq!(chosen, 8);
        assert_eq!(cost.to_bits(), 0.09f32.to_bits());
        assert_eq!(rec, Some(8));

        // 3. Flat plateau hitting the `preferred + 6` boundary does NOT expand outward.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            if (4..=12).contains(&s) { 0.12 } else { 0.50 }
        })
        .expect("shift 0 evaluated");
        assert_unique(&visited);
        assert_eq!(visited.len(), 13);
        assert_eq!(chosen, 4);
        assert_eq!(cost.to_bits(), 0.12f32.to_bits());
        assert_eq!(rec, Some(4));

        // 4. Far spike at `shift = +31` with `preferred = 0` recovered via stride-3 + `±2` refinement
        //    in 39 evaluations (well below 65), even with a competing coarse peak at `-15`.
        visited.clear();
        let (chosen, cost, rec) = sweep_shifts(0, true, |s| {
            visited.push(s);
            match s {
                31 => 0.01,
                30 | 32 => 0.20,
                29 | 33 => 0.45,
                -15 => 0.30,
                -16 | -14 => 0.55,
                _ => 1.0,
            }
        })
        .expect("shift 0 evaluated");
        assert_unique(&visited);
        assert_eq!(visited.len(), 39);
        assert_eq!(chosen, 31);
        assert_eq!(cost.to_bits(), 0.01f32.to_bits());
        assert_eq!(rec, Some(31));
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
        let promo_end = roll_fast_ground_mode::<false>(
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
        let ramp_end = roll_fast_ground_mode::<false>(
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
        let gnd_end = roll_fast_ground_mode::<false>(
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
            roll_fast_ground_mode::<false>(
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
            roll_fast_ground_mode::<false>(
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

    #[test]
    fn probe_screened_sweep_shifts_matches_exact_selection_and_limits_exact_evals() {
        // Probe ordering flips #1 (`s = 5`) and #2 (`s = 6`) by small quantization bias, while `s = 4`
        // shares `s = 5`'s quantized tape group. Exact re-evaluation must inspect only `{0, 5, 6}`
        // (skipping duplicate-group `4`), pick true exact winner `6`, and match `sweep_shifts`.
        let exact_cost = |s: i64| match s {
            0 => 0.40,
            4 | 5 => 0.095,
            6 => 0.088,
            _ => 0.50 + 0.02 * s.unsigned_abs() as f32,
        };
        let probe_cost = |s: i64| match s {
            4 | 5 => (0.085, 100usize),
            6 => (0.091, 101usize),
            _ => (exact_cost(s) + 0.004, shift_index(s)),
        };
        let mut exact_visited = Vec::new();
        let screened = sweep_shifts_screened(5, true, probe_cost, |s| {
            exact_visited.push(s);
            exact_cost(s)
        })
        .expect("shift 0 evaluated");
        let exact_ref = sweep_shifts(5, true, exact_cost).expect("shift 0 evaluated");
        assert_eq!(screened.0, exact_ref.0);
        assert_eq!(screened.1.to_bits(), exact_ref.1.to_bits());
        assert_eq!(screened.2, exact_ref.2);
        assert_eq!(screened.0, 6);
        assert_eq!(exact_visited.len(), 3);
        assert_eq!(exact_visited[0], 0);
        assert!(exact_visited.contains(&5) && exact_visited.contains(&6));

        // Exact `1e-6` midpoint-rule tie-break keeps shift `0` with `recorded_shift == None`,
        // even when probe slightly prefers shift `2`.
        exact_visited.clear();
        let tied = sweep_shifts_screened(
            2,
            true,
            |s| match s {
                2 => (0.015, 2),
                0 => (0.019, 0),
                _ => (0.5, shift_index(s)),
            },
            |s| {
                exact_visited.push(s);
                match s {
                    0 => 0.020,
                    2 => 0.020 - 5e-7,
                    _ => 0.5,
                }
            },
        )
        .expect("shift 0 evaluated");
        assert_eq!(exact_visited, [0, 2]);
        assert_eq!(tied.0, 0);
        assert_eq!(tied.1.to_bits(), 0.020f32.to_bits());
        assert_eq!(tied.2, None);
    }
}
