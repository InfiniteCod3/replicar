//! Shared pure-Rust surface rollout, exact ball clearance cache, and bit-exact control/state
//! comparison helpers.

use glam::{Mat3A, Vec3A};
use replicar_format::record::Controls;
use rocketsim::{
    ActivationState, Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig,
    CarBodyConfig, CarControls, CarState, DemoMode, GameMode,
};

use crate::fast_air::{BallClearance, quantize_axis_byte, stock_geometry_index};
use crate::fast_mesh::{FastMeshCar, SoccarStaticWorld, soccar_static_world};
use crate::fast_plane::{FastPlaneCar, FastPlaneConfig, select_plane_for_pos};

/// Sound exact-position center-to-center ball clearance radius (UU) in Soccar.
pub(crate) const EXACT_BALL_CLEAR_R: f32 = 200.0;
pub(crate) const EXACT_BALL_CLEAR_R_SQ: f32 = EXACT_BALL_CLEAR_R * EXACT_BALL_CLEAR_R;
const EXACT_BALL_EARLY_REJECT_SQ: f32 = (EXACT_BALL_CLEAR_R - 1.0) * (EXACT_BALL_CLEAR_R - 1.0);

/// Maximum fast-rollout horizon (ticks) tracked on the stack across `infer/fits/`.
pub(crate) const MAX_FAST_BALL_STEPS: usize = 64;

/// Builds a light-pads-disabled Soccar `ArenaConfig` (`mem_weight_mode = Balanced`, dummy far boost pad).
pub(crate) fn make_no_pads_soccar_config() -> ArenaConfig {
    let mut cfg = ArenaConfig::new(GameMode::Soccar);
    cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
    cfg.mutators.demo_mode = DemoMode::Disabled;
    cfg.mutators.boost_pads_enabled = false;
    cfg.custom_boost_pads = Some(vec![BoostPadConfig {
        pos: Vec3A::new(0.0, 0.0, -10_000.0),
        is_big: false,
    }]);
    cfg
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
pub(crate) fn controls_bits_eq(a: &Controls, b: &Controls) -> bool {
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
pub(crate) fn tapes_bits_eq(a: &[Controls], b: &[Controls]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| controls_bits_eq(x, y))
}

#[inline]
pub(crate) fn first_tape_diff(a: &[Controls], b: &[Controls]) -> usize {
    let n = a.len().min(b.len());
    let mut k = 0;
    while k < n && controls_bits_eq(&a[k], &b[k]) {
        k += 1;
    }
    k
}

#[inline]
pub(crate) fn car_state_bits_eq(a: &CarState, b: &CarState) -> bool {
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

/// Returns `true` if two analog control axes differ after RocketSim's 8-bit quantization,
/// treating any `NaN` as differing so `f32::NAN` is never collapsed onto `1.0`.
#[inline]
pub(crate) fn axis_differs_quantized(x: f32, y: f32) -> bool {
    x.is_nan() || y.is_nan() || quantize_axis_byte(x) != quantize_axis_byte(y)
}

/// Like [`axis_differs_quantized`], plus `-pitch` which RocketSim 0.4.0 quantizes asymmetrically.
#[inline]
pub(crate) fn pitch_differs_quantized(x: f32, y: f32) -> bool {
    axis_differs_quantized(x, y) || quantize_axis_byte(-x) != quantize_axis_byte(-y)
}

/// Returns `true` if `a[lo..hi]` and `b[lo..hi]` differ in any discrete button, contain `NaN`, or
/// differ after RocketSim's 8-bit axis quantization (including asymmetric `-pitch`).
#[inline]
pub(crate) fn controls_differ_quantized(
    a: &[Controls],
    b: &[Controls],
    lo: usize,
    hi: usize,
) -> bool {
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

/// Returns `true` when `a` and `b` have identical discrete buttons and identical 8-bit quantized
/// analog axes (treating matching `NaN` as equal, matching `ground_timing::pack_quantized_ctrl`).
#[inline]
pub(crate) fn tapes_equal_quantized(a: &[Controls], b: &[Controls]) -> bool {
    let axis_diff =
        |u: f32, v: f32| u.is_nan() != v.is_nan() || quantize_axis_byte(u) != quantize_axis_byte(v);
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x == y
                || (x.jump == y.jump
                    && x.boost == y.boost
                    && x.handbrake == y.handbrake
                    && !axis_diff(x.throttle, y.throttle)
                    && !axis_diff(x.steer, y.steer)
                    && !axis_diff(x.pitch, y.pitch)
                    && !axis_diff(-x.pitch, -y.pitch)
                    && !axis_diff(x.yaw, y.yaw)
                    && !axis_diff(x.roll, y.roll))
        })
}

/// Returns `true` when `arena` is a single-car Soccar arena without active boost pads, so
/// [`FastPlaneCar`] and [`FastMeshCar`] match `Arena::step_tick()` bit-for-bit.
#[inline]
pub(crate) fn is_soccar_fast_arena(scratch: &Arena) -> bool {
    scratch.game_mode() == GameMode::Soccar
        && scratch.num_cars() == 1
        && !scratch.mutator_config().boost_pads_enabled
}

/// Returns [`SoccarStaticWorld`] only when `scratch` is eligible for Soccar fast stepping.
#[inline]
pub(crate) fn soccar_world_for(scratch: &Arena) -> Option<&'static SoccarStaticWorld> {
    is_soccar_fast_arena(scratch)
        .then(soccar_static_world)
        .flatten()
}

/// Pure-Rust single-car stepper that starts on [`FastPlaneCar`] inside flat plane interiors and
/// seamlessly promotes to [`FastMeshCar`] on boundary exit, or starts on [`FastMeshCar`] directly.
#[derive(Clone, Copy)]
pub(crate) enum FastSurfaceCar {
    Plane(FastPlaneCar),
    Mesh(FastMeshCar),
}

impl FastSurfaceCar {
    #[inline]
    pub(crate) fn init(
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
    pub(crate) const fn state(&self) -> &CarState {
        match self {
            Self::Plane(c) => &c.state,
            Self::Mesh(c) => &c.state,
        }
    }

    #[inline]
    pub(crate) fn into_state(self) -> CarState {
        match self {
            Self::Plane(c) => c.state,
            Self::Mesh(c) => c.state,
        }
    }

    #[inline]
    pub(crate) fn step_tick_mode<const PROBE: bool>(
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
    pub(crate) fn step_tick(
        &mut self,
        cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        controls: CarControls,
    ) -> bool {
        self.step_tick_mode::<false>(cfg, world, controls)
    }
}

#[inline]
pub(crate) fn ball_phys_finite(ball: &BallState) -> bool {
    ball.phys.pos.is_finite()
        && ball.phys.vel.is_finite()
        && ball.phys.ang_vel.is_finite()
        && ball.phys.rot_mat.x_axis.is_finite()
        && ball.phys.rot_mat.y_axis.is_finite()
        && ball.phys.rot_mat.z_axis.is_finite()
        && ball.deactivation_time.is_finite()
}

#[inline]
pub(crate) fn ball_wants_deactivation(ball: &BallState) -> bool {
    ball.activation_state == ActivationState::WantsDeactivation
}

#[inline]
pub(crate) fn ball_slice_wants_deactivation(states: &[BallState], steps: usize) -> bool {
    states.iter().take(steps + 1).any(ball_wants_deactivation)
}

/// Permanently demolished dummy car placed outside all Soccar geometry so ball-cache rollouts stay
/// on RocketSim's 1-car (`!ball_only`) broadphase/solver path matching 1-car arenas bit-for-bit.
#[inline]
pub(crate) fn dummy_demoed_car() -> CarState {
    let mut car = CarState::DEFAULT;
    car.phys.pos = Vec3A::new(0.0, 20_000.0, 1000.0);
    car.phys.vel = Vec3A::ZERO;
    car.phys.ang_vel = Vec3A::ZERO;
    car.phys.rot_mat = Mat3A::IDENTITY;
    car.is_demoed = true;
    car.demo_respawn_timer = 1.0e9;
    car
}

pub(crate) fn make_ball_arena(
    cfg: ArenaConfig,
    rs_team: rocketsim::Team,
    hitbox_config: CarBodyConfig,
) -> Arena {
    let mut arena = Arena::new_with_config(cfg);
    arena.add_car(rs_team, hitbox_config);
    arena.seed_car_state(0, dummy_demoed_car());
    arena.refresh_car_contact_state(0);
    arena.clear_persistent_manifolds();
    arena
}

/// Bit-exact cache key for a [`BallState`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BallCacheKey {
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
    pub(crate) fn from_ball(ball: &BallState) -> Self {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum BallCacheState {
    Uninit,
    Ready,
    Invalid,
}

/// Zero-extra-arena lazy exact RocketSim 0.4.0 ball trajectory cache reused across candidate
/// rollouts in an `infer/fits` interval using `scratch` with car 0 permanently demoed.
pub(crate) struct ExactBallCache {
    ball: BallState,
    key: BallCacheKey,
    ball_clr: BallClearance,
    max_horizon: usize,
    near_ball: bool,
    eligible: bool,
    state: BallCacheState,
    states: Vec<BallState>,
}

impl ExactBallCache {
    #[inline]
    pub(crate) fn new(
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
        } else if !eligible || ball_wants_deactivation(&ball) || !ball_phys_finite(&ball) {
            BallCacheState::Invalid
        } else {
            BallCacheState::Uninit
        };
        Self {
            key: BallCacheKey::from_ball(&ball),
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
    pub(crate) fn matches(
        &self,
        ball: &BallState,
        near_ball: bool,
        required_horizon: usize,
    ) -> bool {
        self.near_ball == near_ball
            && self.max_horizon >= required_horizon
            && self.key == BallCacheKey::from_ball(ball)
    }

    #[inline]
    pub(crate) fn check_step(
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
        if ball_wants_deactivation(&self.ball) {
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
        if ball_wants_deactivation(&b0) || !ball_phys_finite(&b0) {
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
            if ball_wants_deactivation(&bs) || !ball_phys_finite(&bs) {
                break;
            }
            self.states.push(bs);
        }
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
            if ball_wants_deactivation(bs)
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
            !ball_wants_deactivation(bs)
                && pos.is_finite()
                && (pos - bs.phys.pos).length_squared() > EXACT_BALL_CLEAR_R_SQ
        })
    }

    #[inline]
    pub(crate) fn state_at(&self, step: usize) -> Option<&BallState> {
        (self.state == BallCacheState::Ready)
            .then(|| self.states.get(step))
            .flatten()
    }

    #[cfg(test)]
    pub(crate) fn is_populated(&self) -> bool {
        self.state == BallCacheState::Ready && !self.states.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn is_invalid(&self) -> bool {
        self.state == BallCacheState::Invalid
    }

    #[cfg(test)]
    pub(crate) fn exact_len(&self) -> usize {
        self.states.len()
    }
}
