//! Pure-Rust bit-exact free-air physics stepper and tight directional arena bounds matching RocketSim 0.4.0.
//!
//! When an airborne car has no wheel contacts, no world contact normal, stays strictly inside the Soccar
//! interior (away from all walls, floor, ceiling, and triangle-mesh AABBs), and cannot reach the ball,
//! RocketSim's Bullet world produces zero raycast hits and zero contact manifolds. Stepping the car directly
//! with [`FreeAirCar`] reproduces `Arena::step_tick()` bit-for-bit without Bullet broadphase, raycast, or
//! solver overhead.

use std::f32::consts::PI;

use glam::{IVec3, Mat3A, Vec3A, Vec3Swizzles};
use rocketsim::consts::{BT_TO_UU, TICK_TIME, UU_TO_BT, car as car_consts};
use rocketsim::fast_support::{
    floor_vec3a, round_ties_even, sinf, torque_delta, world_inertia_columns,
};
use rocketsim::{BallState, CarBodyConfig, CarBodyPreset, CarControls, CarState};

use crate::fast_plane::{AirBodyParams, FastCarDynamics, FreeAirSurface};

const CONVEX_DISTANCE_MARGIN: f32 = 0.04;
const ROTATOR_TO_RAD: f32 = 2.0 * PI / 65_536.0;
const TORQUE_UNIT_SCALE: f32 = 1000.0;
const AIR_TORQUE_GATE: f32 = 1.0e-4;

const HITBOX_PADDING_UU: f32 = 2.5;
const HITBOX_UNPADDED_SIZES_UU: [Vec3A; 7] = [
    Vec3A::new(118.007_38, 84.199_41, 36.159_073),
    Vec3A::new(127.926_78, 83.279_95, 31.3),
    Vec3A::new(128.819_78, 84.670_364, 29.394_402),
    Vec3A::new(131.492_36, 80.521, 30.3),
    Vec3A::new(127.019_19, 82.187_87, 34.159_073),
    Vec3A::new(120.720_23, 76.710_31, 41.659_073),
    Vec3A::new(118.007_38, 84.199_41, 36.159_073),
];

const THREE_WHEEL_SEED_SCALE: f32 = 100.0;
const THREE_WHEEL_SEED_INV_SCALE: f32 = 1.0 / THREE_WHEEL_SEED_SCALE;
const THREE_WHEEL_MIN_TORQUE: f32 = 1.0e-4;
const THREE_WHEEL_JUMP_TORQUE: [(f32, f32); 3] = [(1.0, 1.0); 3];
const THREE_WHEEL_BOOST_AIR_TORQUE: [(f32, f32); 3] = [(1.0e-4, 1.0), (2.0e-4, 1.0), (3.0e-4, 2.0)];

/// The seven stock RocketSim body configurations ordered to match `HITBOX_UNPADDED_SIZES_UU`.
pub(crate) const STOCK_CAR_CONFIGS: [CarBodyConfig; 7] = [
    CarBodyConfig::OCTANE,
    CarBodyConfig::DOMINUS,
    CarBodyConfig::PLANK,
    CarBodyConfig::BREAKOUT,
    CarBodyConfig::HYBRID,
    CarBodyConfig::MERC,
    CarBodyConfig::PSYCLOPS,
];

#[inline]
#[must_use]
fn same_body_geometry(a: &CarBodyConfig, b: &CarBodyConfig) -> bool {
    a.hitbox_size() == b.hitbox_size()
        && a.hitbox_pos_offset() == b.hitbox_pos_offset()
        && a.front_wheels() == b.front_wheels()
        && a.back_wheels() == b.back_wheels()
        && a.three_wheels() == b.three_wheels()
}

#[inline]
#[must_use]
pub(crate) fn preset_index(preset: Option<CarBodyPreset>) -> Option<usize> {
    match preset? {
        CarBodyPreset::Octane => Some(0),
        CarBodyPreset::Dominus => Some(1),
        CarBodyPreset::Plank => Some(2),
        CarBodyPreset::Breakout => Some(3),
        CarBodyPreset::Hybrid => Some(4),
        CarBodyPreset::Merc => Some(5),
        CarBodyPreset::Psyclops => Some(6),
        _ => None,
    }
}

/// Returns the stock preset index iff `config`'s collision and wheel geometry exactly match that
/// stock preset, mirroring RocketSim's `CarBodyConfig::preset_index()`.
#[inline]
#[must_use]
pub(crate) fn stock_geometry_index(config: &CarBodyConfig) -> Option<usize> {
    if let Some(idx) = preset_index(config.preset())
        && same_body_geometry(config, &STOCK_CAR_CONFIGS[idx])
    {
        return Some(idx);
    }
    STOCK_CAR_CONFIGS
        .iter()
        .position(|stock| same_body_geometry(config, stock))
}

#[inline]
#[must_use]
pub(crate) fn car_box_half_extent_bt(config: CarBodyConfig) -> Vec3A {
    if let Some(index) = stock_geometry_index(&config) {
        let unpadded = HITBOX_UNPADDED_SIZES_UU[index];
        let half_padding_bt = (HITBOX_PADDING_UU * 0.5) / BT_TO_UU;
        let setup_half = (unpadded * UU_TO_BT) * 0.5 + Vec3A::splat(half_padding_bt);
        (setup_half * BT_TO_UU) * UU_TO_BT
    } else {
        config.hitbox_size() * UU_TO_BT * 0.5
    }
}

#[inline]
#[must_use]
pub(crate) fn car_box_geometry(config: CarBodyConfig) -> (Vec3A, Vec3A) {
    let box_half = car_box_half_extent_bt(config);
    let safe_margin = 0.1 * box_half.min_element();
    let margin = safe_margin.min(CONVEX_DISTANCE_MARGIN);
    let implicit_dim = box_half - margin;
    let full_half = implicit_dim + margin;
    let l = 2.0 * full_half;
    let yxx = l.yxx();
    let zzy = l.zzy();
    let local_inertia = car_consts::MASS_BT / 12.0 * (yxx * yxx + zzy * zzy);
    let inv_inertia_local = 1.0 / local_inertia;
    (inv_inertia_local, full_half)
}

/// Exact asymmetric 8-bit input quantization byte matching RocketSim 0.4.0 `quantize_axis_input`.
#[inline(always)]
#[must_use]
pub(crate) fn quantize_axis_byte(x: f32) -> u8 {
    let clamped = x.clamp(-1.0, 1.0);
    let y = if clamped < 0.0 {
        (clamped * 128.0).max(-128.0)
    } else {
        (clamped * 127.0).min(127.0)
    };
    let w = ((y + 128.0) + (y + 128.0)) + 0.5;
    let eax = round_ties_even(w) as i32;
    ((eax >> 1) & 0xFF) as u8
}

/// Exact single-axis quantization matching RocketSim 0.4.0 `quantize_axis_input`.
#[inline(always)]
#[must_use]
pub(crate) fn quantize_axis_input(x: f32) -> f32 {
    let byte = quantize_axis_byte(x);
    let s = (byte as f32) - 128.0;
    if byte < 0x80 {
        s * (1.0 / 128.0)
    } else {
        s / 127.0
    }
}

#[inline(always)]
#[must_use]
pub(crate) fn quantize_axis_inputs(ctrls: Vec3A) -> Vec3A {
    const UPPER_BOUND: Vec3A = Vec3A::splat(128.0);
    const LOWER_BOUND: Vec3A = Vec3A::splat(127.0);

    let clamped = ctrls.clamp(Vec3A::NEG_ONE, Vec3A::ONE);
    let scale = Vec3A::select(clamped.cmplt(Vec3A::ZERO), UPPER_BOUND, LOWER_BOUND);
    let biased = clamped * scale + UPPER_BOUND;
    let w = biased + biased + Vec3A::splat(0.5);
    let byte = ((w.round().as_ivec3() >> 1i32) & IVec3::splat(0xFF)).as_vec3a();
    let s = byte - UPPER_BOUND;

    Vec3A::select(
        s.cmplt(Vec3A::ZERO),
        s * (1.0 / UPPER_BOUND),
        s / LOWER_BOUND,
    )
}

#[inline(always)]
pub(crate) fn limit_vels(lin_vel: &mut Vec3A, ang_vel: &mut Vec3A) {
    const MAX_LIN_BT: f32 = car_consts::MAX_SPEED * UU_TO_BT;
    const MAX_LIN_BT_SQ: f32 = MAX_LIN_BT * MAX_LIN_BT;
    const MAX_ANG: f32 = car_consts::MAX_ANG_SPEED;
    const MAX_ANG_SQ: f32 = MAX_ANG * MAX_ANG;

    if lin_vel.length_squared() > MAX_LIN_BT_SQ {
        *lin_vel = lin_vel.normalize_or_zero() * MAX_LIN_BT;
    }
    if ang_vel.length_squared() > MAX_ANG_SQ {
        *ang_vel = ang_vel.normalize_or_zero() * MAX_ANG;
    }
}

#[inline]
fn three_wheel_position_seed(pos_bt: Vec3A) -> f32 {
    let p = pos_bt * BT_TO_UU;
    let rounded = floor_vec3a(p * THREE_WHEEL_SEED_SCALE + 0.5) * THREE_WHEEL_SEED_INV_SCALE;
    rounded.x.abs().max(rounded.y.abs()).max(rounded.z.abs())
}

#[inline]
fn three_wheel_seeded_torque(
    pos_bt: Vec3A,
    axes: (Vec3A, Vec3A, Vec3A),
    [pitch, yaw, roll]: [(f32, f32); 3],
) -> Option<Vec3A> {
    let seed = three_wheel_position_seed(pos_bt);
    let pitch_torque = sinf(seed * pitch.0) * pitch.1;
    let yaw_torque = sinf(seed * yaw.0) * yaw.1;
    let roll_torque = sinf(seed * roll.0) * roll.1;
    let (forward, right, up) = axes;
    let torque = (up * yaw_torque + right * pitch_torque) + forward * roll_torque;
    let significant = torque.x.abs() >= THREE_WHEEL_MIN_TORQUE
        || torque.y.abs() >= THREE_WHEEL_MIN_TORQUE
        || torque.z.abs() >= THREE_WHEEL_MIN_TORQUE;
    significant.then_some(torque)
}

#[inline]
pub(crate) fn three_wheel_jump_torque_delta(
    pos_bt: Vec3A,
    tick_start_basis: Mat3A,
    inv_inertia_local: Vec3A,
    axes: (Vec3A, Vec3A, Vec3A),
) -> Vec3A {
    let Some(torque) = three_wheel_seeded_torque(pos_bt, axes, THREE_WHEEL_JUMP_TORQUE) else {
        return Vec3A::ZERO;
    };
    torque_delta(tick_start_basis, inv_inertia_local, torque)
}

#[inline]
pub(crate) fn three_wheel_air_torque(pos_bt: Vec3A, axes: (Vec3A, Vec3A, Vec3A)) -> Vec3A {
    three_wheel_seeded_torque(pos_bt, axes, THREE_WHEEL_BOOST_AIR_TORQUE).unwrap_or(Vec3A::ZERO)
}

#[inline]
#[must_use]
pub(crate) fn auto_flip_delta(
    tick_start_basis: Mat3A,
    inv_inertia_local: Vec3A,
    forward: Vec3A,
    scale: f32,
) -> Vec3A {
    let torque = Vec3A::new(
        (forward.x * car_consts::autoflip::ANG_VEL_DELTA) * scale,
        (forward.y * car_consts::autoflip::ANG_VEL_DELTA) * scale,
        (forward.z * car_consts::autoflip::ANG_VEL_DELTA) * scale,
    );
    torque_delta(tick_start_basis, inv_inertia_local, torque)
}

#[inline(always)]
#[must_use]
pub(crate) fn air_control_ang_delta(
    inv_inertia_world: Mat3A,
    axes: (Vec3A, Vec3A, Vec3A),
    ang_vel: Vec3A,
    inputs: Vec3A,
    pitch_scale: f32,
    lead_torque: Vec3A,
    deferred_torque: Vec3A,
) -> Vec3A {
    let (forward, right, up) = axes;
    let pitch_input = inputs.x * pitch_scale;
    let pitch_torque = (car_consts::air_control::TORQUE.x * -pitch_input) * ROTATOR_TO_RAD;
    let yaw_torque = (car_consts::air_control::TORQUE.y * inputs.y) * ROTATOR_TO_RAD;
    let roll_torque = (-car_consts::air_control::TORQUE.z * inputs.z) * ROTATOR_TO_RAD;

    let control = (((right * pitch_torque + Vec3A::ZERO) + up * yaw_torque)
        + forward * roll_torque)
        * TORQUE_UNIT_SCALE;

    let damping_rad = car_consts::air_control::DAMPING * ROTATOR_TO_RAD;
    let pitch_damp = (1.0 - pitch_input.abs()) * (right.dot(ang_vel) * damping_rad.x);
    let yaw_damp = (1.0 - inputs.y.abs()) * (up.dot(ang_vel) * damping_rad.y);
    let roll_damp = forward.dot(ang_vel) * damping_rad.z;

    let damping = (((Vec3A::ZERO - right * pitch_damp) - up * yaw_damp) - forward * roll_damp)
        * TORQUE_UNIT_SCALE;

    let gate = Vec3A::splat(AIR_TORQUE_GATE);
    let apply_control = control.abs().cmpge(gate).any();
    let apply_damping = damping.abs().cmpge(gate).any();
    let apply_lead = lead_torque != Vec3A::ZERO;
    let apply_deferred = deferred_torque != Vec3A::ZERO;

    if !apply_lead && !apply_control && !apply_damping && !apply_deferred {
        return Vec3A::ZERO;
    }

    let inertia = world_inertia_columns(inv_inertia_world);
    let mut torque = Vec3A::ZERO;
    if apply_lead {
        torque += inertia * lead_torque;
    }
    if apply_control {
        torque += inertia * control;
    }
    if apply_damping {
        torque += inertia * damping;
    }
    if apply_deferred {
        torque += inertia * deferred_torque;
    }
    inv_inertia_world * torque * TICK_TIME
}

/// Unquantized probe equivalent of [`air_control_ang_delta`] skipping the redundant `I^{-1} * (I * v)`
/// 3x3 inversion round-trip (agrees to `~1e-6 rad/s` for any positive-definite inertia tensor).
#[inline(always)]
#[must_use]
pub(crate) fn air_control_ang_delta_fast(
    axes: (Vec3A, Vec3A, Vec3A),
    ang_vel: Vec3A,
    inputs: Vec3A,
    pitch_scale: f32,
    lead_torque: Vec3A,
    deferred_torque: Vec3A,
) -> Vec3A {
    let (forward, right, up) = axes;
    let pitch_input = inputs.x * pitch_scale;
    let pitch_torque = (car_consts::air_control::TORQUE.x * -pitch_input) * ROTATOR_TO_RAD;
    let yaw_torque = (car_consts::air_control::TORQUE.y * inputs.y) * ROTATOR_TO_RAD;
    let roll_torque = (-car_consts::air_control::TORQUE.z * inputs.z) * ROTATOR_TO_RAD;

    let control =
        (right * pitch_torque + up * yaw_torque + forward * roll_torque) * TORQUE_UNIT_SCALE;

    let damping_rad = car_consts::air_control::DAMPING * ROTATOR_TO_RAD;
    let pitch_damp = (1.0 - pitch_input.abs()) * (right.dot(ang_vel) * damping_rad.x);
    let yaw_damp = (1.0 - inputs.y.abs()) * (up.dot(ang_vel) * damping_rad.y);
    let roll_damp = forward.dot(ang_vel) * damping_rad.z;

    let damping = (-(right * pitch_damp) - up * yaw_damp - forward * roll_damp) * TORQUE_UNIT_SCALE;

    let gate = Vec3A::splat(AIR_TORQUE_GATE);
    let mut total = lead_torque + deferred_torque;
    if control.abs().cmpge(gate).any() {
        total += control;
    }
    if damping.abs().cmpge(gate).any() {
        total += damping;
    }
    total * TICK_TIME
}

#[inline]
#[must_use]
pub(crate) fn world_torque_ang_delta(inv_inertia_world: Mat3A, torque: Vec3A) -> Vec3A {
    if torque == Vec3A::ZERO {
        return Vec3A::ZERO;
    }
    let inertia = world_inertia_columns(inv_inertia_world);
    let torque_bt = inertia * torque;
    inv_inertia_world * torque_bt * TICK_TIME
}

/// Pure-Rust mirror of a single airborne RocketSim car with no wheel or world contacts.
///
/// Stores `pos_bt` and `lin_vel` in Bullet meters so multi-tick rollouts preserve every bit of
/// IEEE-754 rounding from `Arena::step_tick()`.
#[derive(Clone, Copy)]
pub(crate) struct FreeAirCar {
    dyn_state: FastCarDynamics,
    air: AirBodyParams,
    pub(crate) state: CarState,
}

impl FreeAirCar {
    /// Returns `true` when `state` satisfies the exact preconditions for free-air stepping (not demoed,
    /// not grounded, no wheel contacts, no world contact normal, and finite physics state).
    #[inline]
    #[must_use]
    pub(crate) fn can_start(state: &CarState) -> bool {
        !state.is_demoed
            && !state.is_on_ground()
            && state.wheels_with_contact().iter().all(Option::is_none)
            && state.world_contact_normal().is_none()
            && state.phys.pos.is_finite()
            && state.phys.vel.is_finite()
            && state.phys.ang_vel.is_finite()
    }

    #[inline]
    #[must_use]
    pub(crate) fn new(state: CarState, config: CarBodyConfig) -> Self {
        let flip_clock_started = state.flip_time > 0.0 || state.is_flipping || state.has_flipped;
        Self::with_flip_clock_started(state, config, flip_clock_started)
    }

    #[inline]
    #[must_use]
    pub(crate) fn with_flip_clock_started(
        mut state: CarState,
        config: CarBodyConfig,
        flip_clock_started: bool,
    ) -> Self {
        let (inv_inertia_local, _) = car_box_geometry(config);
        let flip_clock_started = flip_clock_started || state.is_flipping || state.has_flipped;
        let dyn_state =
            FastCarDynamics::init_air(&mut state, inv_inertia_local, flip_clock_started);
        Self {
            dyn_state,
            air: AirBodyParams {
                inv_inertia_local,
                dodge_deadzone: config.dodge_deadzone(),
                three_wheels: config.three_wheels(),
            },
            state,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn flip_clock_started(&self) -> bool {
        self.dyn_state.flip_clock_started
    }

    #[inline]
    #[must_use]
    pub(crate) const fn world_pos_bt(&self) -> Vec3A {
        self.dyn_state.pos_bt
    }

    #[inline]
    #[must_use]
    pub(crate) fn boost_amount(&self) -> f32 {
        self.dyn_state.reconciled_boost_amount(self.state.boost)
    }

    #[inline]
    pub(crate) fn set_boost_amount(&mut self, amount: f32) {
        self.dyn_state.boost_amount = amount;
    }

    /// Advances the airborne car by one 120 Hz tick with Soccar default mutators (`boost_pads_enabled = false`,
    /// `unlimited_flips = false`, `unlimited_double_jumps = false`, `recharge_boost_enabled = false`).
    #[inline]
    pub(crate) fn step_tick(&mut self, controls: CarControls) {
        self.step_tick_with_snap(controls, None);
    }

    /// Fast unquantized single-tick stepper for finite-difference / LM search probes.
    #[inline]
    pub(crate) fn step_tick_probe(&mut self, controls: CarControls) {
        let _ = self.dyn_state.step_tick_impl::<FreeAirSurface, false>(
            &mut self.state,
            self.air,
            None,
            &mut FreeAirSurface,
            controls,
            None,
        );
    }

    /// Like [`Self::step_tick`], optionally substituting RocketSim's boost-pad grid
    /// `snapped_end_position` override (in UU) during `prepare_tick_start`.
    #[inline]
    pub(crate) fn step_tick_with_snap(
        &mut self,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) {
        let _ = self.dyn_state.step_tick_impl::<FreeAirSurface, true>(
            &mut self.state,
            self.air,
            None,
            &mut FreeAirSurface,
            controls,
            snapped_end_pos,
        );
    }
}

/// Convex 12-gon in the first quadrant `(ax, ay) = (|x|, |y|)`.
#[derive(Clone, Copy)]
pub(crate) struct Bevel12Gon {
    x_max: f32,
    y_max: f32,
    d11: f32,
    d12: f32,
    d21: f32,
}

impl Bevel12Gon {
    #[inline(always)]
    pub(crate) const fn new(x_max: f32, y_max: f32, d11: f32, d12: f32, d21: f32) -> Self {
        Self {
            x_max,
            y_max,
            d11,
            d12,
            d21,
        }
    }

    #[inline(always)]
    pub(crate) fn contains(self, ax: f32, ay: f32) -> bool {
        self.contains_precomputed(ax, ay, ax + ay, ax + 2.0 * ay, 2.0 * ax + ay)
    }

    #[inline(always)]
    fn contains_precomputed(self, ax: f32, ay: f32, d11: f32, d12: f32, d21: f32) -> bool {
        ax < self.x_max && ay < self.y_max && d11 < self.d11 && d12 < self.d12 && d21 < self.d21
    }
}

/// Z-layered convex prisms dual-certified strictly farther than `2.0 UU` (`min = 2.505 UU`) in 3D
/// Euclidean distance from all 8,020 triangles of all 16 Soccar `.cmf` collision meshes (both
/// exact `goal_frames` local frames and stored world vertices) over their respective closed Z
/// intervals:
/// - `S0`: `[0, 162]` (with back strip `ax < 2424, ay < 4935`)
/// - `S1`: `[162, 357]`
/// - `S2`: `[357, 1422]`
/// - `S3`: `[1422, 1648]`
/// - `S4`: `[1648, 1848]`
/// - `S5`: `[1848, 2044]`
///
/// Monotonic nesting (`S0 ⊂ S1 ⊂ S2` and `S5 ⊂ S4 ⊂ S3 ⊂ S2`) ensures testing only the outermost
/// overlapped low and high slices proves clearance across the entire `[min_z, max_z]` span.
const AIR_S0_12GON: Bevel12Gon = Bevel12Gon::new(3815.0, 4935.0, 7660.0, 12280.0, 11000.0);
const AIR_S1_12GON: Bevel12Gon = Bevel12Gon::new(4074.0, 5117.0, 8034.0, 12803.0, 11755.0);
const AIR_S2_12GON: Bevel12Gon = Bevel12Gon::new(4093.0, 5117.0, 8060.0, 12805.0, 11781.0);
const AIR_S3_12GON: Bevel12Gon = Bevel12Gon::new(4079.0, 5103.0, 8041.0, 12794.0, 11770.0);
const AIR_S4_12GON: Bevel12Gon = Bevel12Gon::new(3982.0, 5006.0, 7905.0, 12616.0, 11592.0);
const AIR_S5_12GON: Bevel12Gon = Bevel12Gon::new(3598.0, 4622.0, 7325.0, 11800.0, 10650.0);

/// Returns `true` when every point `(x, y, z)` with `|x| <= ax`, `|y| <= ay`, `|x| + |y| <= d11`,
/// `|x| + 2 * |y| <= d12`, `2 * |x| + |y| <= d21`, and `min_z <= z <= max_z` (caller must enforce
/// `0.0 < min_z <= max_z < 2044.0` and finite inputs) clears all 16 Soccar `.cmf` meshes by
/// `>= 2.505 UU` and both side wall planes `|x| = 4096` by `>= 3.0 UU`.
#[inline]
fn soccar_xy_slab_clear(
    ax: f32,
    ay: f32,
    d11: f32,
    d12: f32,
    d21: f32,
    min_z: f32,
    max_z: f32,
) -> bool {
    // Goal mouth/apron (`z in [0, 598]`) and elevated goal interior (`z in [82, 498]`).
    if max_z < 598.0
        && ((ax < 770.0 && ay < 5352.0)
            || (ax < 947.0 && ay < 4970.0)
            || (min_z > 82.0 && max_z < 498.0 && ax < 797.0 && ay < 5778.0))
    {
        return true;
    }
    if min_z < 162.0 {
        if !((ax < 2424.0 && ay < 4935.0)
            || AIR_S0_12GON.contains_precomputed(ax, ay, d11, d12, d21))
        {
            return false;
        }
    } else if min_z < 357.0 && !AIR_S1_12GON.contains_precomputed(ax, ay, d11, d12, d21) {
        return false;
    }
    if max_z > 1848.0 {
        AIR_S5_12GON.contains_precomputed(ax, ay, d11, d12, d21)
    } else if max_z > 1648.0 {
        AIR_S4_12GON.contains_precomputed(ax, ay, d11, d12, d21)
    } else if max_z > 1422.0 {
        AIR_S3_12GON.contains_precomputed(ax, ay, d11, d12, d21)
    } else if min_z >= 357.0 {
        AIR_S2_12GON.contains_precomputed(ax, ay, d11, d12, d21)
    } else {
        true
    }
}

/// Returns `true` when the oriented car `(p, rot, config)` has `>= 8 UU` vertical clearance (for
/// all 8 hitbox corners and all 4 wheel ray tips) from the floor, ceiling, and Z-layered mesh
/// slabs, and `>= 108 UU` horizontal Euclidean clearance (`>= 110.5 UU` to every `.cmf` triangle,
/// `>= 111 UU` to side walls) using tight 12-gon corner bounds and goal-mouth pockets,
/// guaranteeing zero chassis contacts and zero wheel ray hits in Soccar.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline]
#[must_use]
pub(crate) fn in_free_air_oriented(p: Vec3A, rot: Mat3A, config: &CarBodyConfig) -> bool {
    const M_XY: f32 = 108.0;
    // Rounded strictly upward above `108 * sqrt(2) = 152.7351` and `108 * sqrt(5) = 241.4953`.
    const M_XY_DIAG: f32 = 152.74;
    const M_XY_BEVEL: f32 = 241.50;
    const M_Z: f32 = 8.0;
    const MAX_STOCK_REACH_SQ: f32 = 98.0 * 98.0;
    if !p.is_finite()
        || !rot.x_axis.is_finite()
        || !rot.y_axis.is_finite()
        || !rot.z_axis.is_finite()
    {
        return false;
    }
    let ax = p.x.abs();
    let ay = p.y.abs();
    if ax >= 4093.0 - M_XY || ay >= 5778.0 - M_XY {
        return false;
    }
    let rx = rot.x_axis.z;
    let ry = rot.y_axis.z;
    let rz = rot.z_axis.z;
    let hitbox_size = config.hitbox_size();
    let off = config.hitbox_pos_offset();
    if !hitbox_size.is_finite() || !hitbox_size.cmpgt(Vec3A::ZERO).all() || !off.is_finite() {
        return false;
    }
    let half = hitbox_size * 0.5;
    let box_reach_sq = (off.abs() + half).length_squared();
    if !(box_reach_sq <= MAX_STOCK_REACH_SQ) {
        return false;
    }
    let hb_cz = p.z + rx * off.x + ry * off.y + rz * off.z;
    let hb_hz = rx.abs() * half.x + ry.abs() * half.y + rz.abs() * half.z;
    let hb_min_z = hb_cz - hb_hz;
    let hb_max_z = hb_cz + hb_hz;

    let front_wheels = config.front_wheels();
    let back_wheels = config.back_wheels();
    for wheels in [front_wheels, back_wheels] {
        if !wheels.connection_point_offset.is_finite()
            || !wheels.suspension_rest_length.is_finite()
            || wheels.suspension_rest_length < 0.0
            || !wheels.wheel_radius.is_finite()
            || wheels.wheel_radius < 0.0
        {
            return false;
        }
    }
    let ray_len = front_wheels
        .suspension_rest_length
        .max(back_wheels.suspension_rest_length)
        + front_wheels.wheel_radius.max(back_wheels.wheel_radius);
    if !ray_len.is_finite() || ray_len < 0.0 {
        return false;
    }
    let wx_max = front_wheels
        .connection_point_offset
        .x
        .abs()
        .max(back_wheels.connection_point_offset.x.abs());
    let wy_max = front_wheels
        .connection_point_offset
        .y
        .abs()
        .max(back_wheels.connection_point_offset.y.abs());
    let wz_hi = front_wheels
        .connection_point_offset
        .z
        .max(back_wheels.connection_point_offset.z)
        .max(off.z);
    let wz_lo = front_wheels
        .connection_point_offset
        .z
        .min(back_wheels.connection_point_offset.z)
        .min(off.z)
        - ray_len;
    if !wz_hi.is_finite() || !wz_lo.is_finite() {
        return false;
    }
    let wz_abs = wz_hi.abs().max(wz_lo.abs());
    let wheel_reach_sq = wx_max * wx_max + wy_max * wy_max + wz_abs * wz_abs;
    if !(wheel_reach_sq <= MAX_STOCK_REACH_SQ) {
        return false;
    }
    let w_xy = rx.abs() * wx_max + ry.abs() * wy_max;
    let w_z0 = rz * wz_hi;
    let w_z1 = rz * wz_lo;
    if !hb_min_z.is_finite()
        || !hb_max_z.is_finite()
        || !w_xy.is_finite()
        || !w_z0.is_finite()
        || !w_z1.is_finite()
    {
        return false;
    }
    let w_min_z = p.z + w_z0.min(w_z1) - w_xy;
    let w_max_z = p.z + w_z0.max(w_z1) + w_xy;
    if !w_min_z.is_finite() || !w_max_z.is_finite() {
        return false;
    }
    let min_z = hb_min_z.min(w_min_z) - M_Z;
    let max_z = hb_max_z.max(w_max_z) + M_Z;

    if !min_z.is_finite() || !max_z.is_finite() || min_z <= 0.0 || max_z >= 2044.0 {
        return false;
    }
    soccar_xy_slab_clear(
        ax + M_XY,
        ay + M_XY,
        ax + ay + M_XY_DIAG,
        ax + 2.0 * ay + M_XY_BEVEL,
        2.0 * ax + ay + M_XY_BEVEL,
        min_z,
        max_z,
    )
}

/// Returns `true` when the entire AABB `[min, max]` (which already includes the car hitbox/wheel
/// or ball sweep pad) stays strictly inside the Soccar interior (`>= 2.505 UU` clear of all 8,020
/// `.cmf` triangles and strictly inside all static planes).
#[inline]
#[must_use]
pub(crate) fn aabb_in_free_air_interior(min: Vec3A, max: Vec3A) -> bool {
    if !min.is_finite()
        || !max.is_finite()
        || !(min.x <= max.x && min.y <= max.y && min.z <= max.z)
        || min.z <= 0.0
        || max.z >= 2044.0
    {
        return false;
    }
    let ax = min.x.abs().max(max.x.abs());
    let ay = min.y.abs().max(max.y.abs());
    soccar_xy_slab_clear(ax, ay, ax + ay, ax + 2.0 * ay, 2.0 * ax + ay, min.z, max.z)
}

#[inline]
fn ball_stays_in_free_air(bp: Vec3A, b_disp: f32) -> bool {
    let r = Vec3A::splat(b_disp + 110.0);
    aabb_in_free_air_interior(bp - r, bp + r)
}

/// Sound directional AABB `[min, max]` of the car's center plus hitbox/wheel margin (`115 UU`) over `steps`
/// ticks starting from `car`. Uses a first-exit-time bound: if an airborne car's free-air AABB could reach a
/// flat plane (floor/wall/ceiling), widens to grounded drive/brake + bounce acceleration so the AABB remains
/// sound after touchdown.
#[inline]
#[must_use]
pub(crate) fn car_motion_aabb(
    car: &CarState,
    steps: usize,
    can_boost: bool,
    can_jump_or_flip: bool,
) -> Option<(Vec3A, Vec3A)> {
    let p = car.phys.pos;
    let v = car.phys.vel;
    if !p.is_finite() || !v.is_finite() {
        return None;
    }
    let dt = steps as f32 * TICK_TIME;
    let spd_sq = v.length_squared();
    let v0 = if spd_sq > car_consts::MAX_SPEED * car_consts::MAX_SPEED {
        v * (car_consts::MAX_SPEED / spd_sq.sqrt())
    } else {
        v
    };
    let on_ground = car.is_on_ground() || car.wheels_with_contact().iter().any(Option::is_some);
    let has_boost = can_boost && (car.boost > 0.0 || car.is_boosting);
    let can_dodge = can_jump_or_flip && !car.has_flipped && !car.has_double_jumped;
    let fwd_r = (v0.length() / car_consts::MAX_SPEED).min(1.0);
    let dv_xy = if can_dodge {
        600.0 * (1.0 + 1.5 * fwd_r)
    } else {
        0.0
    };
    let cap = car_consts::MAX_SPEED * dt;
    const PAD: f32 = 115.0;

    let build = |grounded: bool, bounce_z: f32| -> (Vec3A, Vec3A) {
        let a_max = if grounded {
            7500.0 + if has_boost { 1000.0 } else { 0.0 }
        } else {
            70.0 + if has_boost { 1000.0 } else { 0.0 } + if car.is_jumping { 1460.0 } else { 0.0 }
        };
        let dv_z = if can_dodge || (grounded && can_jump_or_flip) {
            310.0
        } else {
            0.0
        };
        let half_a_dt2 = 0.5 * a_max * dt * dt;
        let dx_lo = ((v0.x - dv_xy) * dt - half_a_dt2).max(-cap).min(0.0);
        let dx_hi = ((v0.x + dv_xy) * dt + half_a_dt2).min(cap).max(0.0);
        let dy_lo = ((v0.y - dv_xy) * dt - half_a_dt2).max(-cap).min(0.0);
        let dy_hi = ((v0.y + dv_xy) * dt + half_a_dt2).min(cap).max(0.0);
        let vz_down = if car.is_flipping || can_dodge {
            v0.z.min(0.0)
        } else {
            v0.z
        };
        let dz_lo = ((vz_down - dv_z) * dt - 0.5 * (650.0 + a_max) * dt * dt)
            .max(-cap)
            .min(0.0);
        let up_a = if grounded {
            a_max
        } else {
            (a_max - 650.0).max(0.0)
        };
        let dz_hi = ((v0.z.max(0.0) + dv_z + bounce_z) * dt + 0.5 * up_a * dt * dt)
            .min(cap)
            .max(0.0);
        (
            Vec3A::new(p.x + dx_lo - PAD, p.y + dy_lo - PAD, p.z + dz_lo - PAD),
            Vec3A::new(p.x + dx_hi + PAD, p.y + dy_hi + PAD, p.z + dz_hi + PAD),
        )
    };

    let (min, max) = build(on_ground, 0.0);
    if !on_ground && !aabb_in_free_air_interior(min, max) {
        // Could touch a wall/floor/ceiling before `dt`; widen for post-touchdown driving/braking + bounce.
        let bounce_z = 0.35 * (-v0.z).max(0.0);
        return Some(build(true, bounce_z));
    }
    Some((min, max))
}

/// Returns `true` when the car's motion AABB stays strictly outside all 16 Soccar triangle-mesh AABBs and
/// reaches at most one `StaticPlane`, so parking/sleeping the ball cannot reorder multi-mesh
/// `OverlappingPairCache` contacts.
#[inline]
#[must_use]
pub(crate) fn single_surface_car_tight(
    car: &CarState,
    steps: usize,
    can_boost: bool,
    can_jump_or_flip: bool,
) -> bool {
    let Some((min, max)) = car_motion_aabb(car, steps, can_boost, can_jump_or_flip) else {
        return false;
    };
    let ax = min.x.abs().max(max.x.abs());
    let ay = min.y.abs().max(max.y.abs());
    // Outside back walls/goals (`mesh_4..7`: |y| >= 4336) and corners (`mesh_0..3`: |x| >= 2426 && |y| >= 3326).
    if ay >= 4330.0 || (ax >= 2420.0 && ay >= 3320.0) {
        return false;
    }
    if ax < 3470.0 {
        // Central field: cannot touch both floor (z=0) and ceiling (z=2044) planes simultaneously.
        min.z > 50.0 || max.z < 1990.0
    } else if ax < 3710.0 {
        // Under side ceiling curve (`mesh_8,9,14,15`: z >= 1424) and outside side floor curve (`|x| < 3713`).
        max.z < 1420.0
    } else {
        // Flat side wall only (`355 < z < 1424`).
        min.z > 360.0 && max.z < 1420.0
    }
}

/// Sound conservative test: returns `true` if `ball` could possibly contact a car starting at `car` within
/// `steps` ticks. Uses the car's directional motion AABB and, when the ball stays strictly inside the Soccar
/// interior without bouncing, the ball's exact parabolic AABB instead of an isotropic `6000 UU/s` sphere.
#[inline]
#[must_use]
pub(crate) fn ball_can_touch_tight(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    can_boost: bool,
    can_jump_or_flip: bool,
) -> bool {
    let Some((c_min, c_max)) = car_motion_aabb(car, steps, can_boost, can_jump_or_flip) else {
        return true;
    };
    let bp = ball.phys.pos;
    let bv = ball.phys.vel;
    if !bp.is_finite() || !bv.is_finite() {
        return true;
    }
    let dt = steps as f32 * TICK_TIME;
    let ball_spd = bv.length().min(6000.0);
    let b_disp = (ball_spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt);
    // Check whether the ball cannot bounce off any wall, floor, ceiling, or corner during `dt`.
    let ball_free = ball_stays_in_free_air(bp, b_disp);

    // Ball radius (92.75) + drag/quantization pad. (Car margin 120 UU is already inside `c_min..c_max`.)
    const BALL_PAD: f32 = 115.0;
    if ball_free {
        // Unbounced ball trajectory: `bp + bv * t + (0, 0, -0.5 * 650 * t^2)` with 3%/s linear drag.
        // Drag shrinks velocity monotonically toward 0 over `dt`, so each axis stays between `bp` and
        // `bp + bv * dt` (plus apex for `bv.z > 0` and gravity drop `-0.5 * 650 * dt^2`).
        let bx1 = bp.x + bv.x * dt;
        let by1 = bp.y + bv.y * dt;
        let bz1 = bp.z + bv.z * dt - 0.5 * 650.0 * dt * dt;
        let z_apex = if bv.z > 0.0 {
            let t_apex = (bv.z / 650.0).min(dt);
            bp.z + bv.z * t_apex - 0.5 * 650.0 * t_apex * t_apex
        } else {
            bp.z
        };
        let drag_pad = BALL_PAD + 0.03 * ball_spd * dt * dt;
        let b_min = Vec3A::new(
            bp.x.min(bx1) - drag_pad,
            bp.y.min(by1) - drag_pad,
            bp.z.min(bz1) - drag_pad,
        );
        let b_max = Vec3A::new(
            bp.x.max(bx1) + drag_pad,
            bp.y.max(by1) + drag_pad,
            bp.z.max(bz1).max(z_apex) + drag_pad,
        );
        c_min.x <= b_max.x
            && c_max.x >= b_min.x
            && c_min.y <= b_max.y
            && c_max.y >= b_min.y
            && c_min.z <= b_max.z
            && c_max.z >= b_min.z
    } else {
        // Ball may bounce: distance from `bp` to car AABB `[c_min, c_max]` must exceed `b_disp + BALL_PAD`.
        let closest = bp.clamp(c_min, c_max);
        let r = b_disp + BALL_PAD;
        (bp - closest).length_squared() <= r * r
    }
}

/// Sound conservative test across all arena surfaces (including curved corners, ramps, and walls):
/// uses `ball_can_touch_tight` when the car stays on a single flat surface, and falls back to an
/// isotropic `MAX_SPEED * dt` wall-bounce car bound otherwise so the ball can stay safely parked
/// whenever it is too far away to ever reach the car regardless of surface deflections.
#[inline]
#[must_use]
pub(crate) fn ball_can_touch_any_surface(
    car: &CarState,
    ball: &BallState,
    steps: usize,
    can_boost: bool,
    can_jump_or_flip: bool,
) -> bool {
    if single_surface_car_tight(car, steps, can_boost, can_jump_or_flip) {
        return ball_can_touch_tight(car, ball, steps, can_boost, can_jump_or_flip);
    }
    let cp = car.phys.pos;
    let bp = ball.phys.pos;
    let bv = ball.phys.vel;
    if !cp.is_finite() || !bp.is_finite() || !bv.is_finite() {
        return true;
    }
    let dt = steps as f32 * TICK_TIME;
    let v0 = car.phys.vel.length().min(car_consts::MAX_SPEED);
    let has_boost = can_boost && (car.boost > 0.0 || car.is_boosting);
    let a_max = 7500.0 + if has_boost { 1000.0 } else { 0.0 };
    let dv_action = if can_jump_or_flip { 1800.0 } else { 0.0 };
    let car_disp = ((v0 + dv_action) * dt + 0.5 * a_max * dt * dt).min(car_consts::MAX_SPEED * dt);
    let r_car = car_disp + 115.0;
    let ball_spd = bv.length().min(6000.0);
    let r_ball = (ball_spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt) + 115.0;
    let r = r_car + r_ball;
    (cp - bp).length_squared() <= r * r
}

/// Per-tick sound ball-clearance test for [`FreeAirCar`] and [`FastPlaneCar`] rollouts.
///
/// Tighter than a single rollout-wide `ball_sweep_radius_sq` sphere:
/// - `Clear`: `ball_can_touch_tight` already proved zero contact over the whole rollout.
/// - `Parabolic`: the ball stays strictly clear of all arena walls/floor/ceiling/corners over `steps`
///   ticks, so at tick `k` (`t = k * TICK_TIME`) it is guaranteed within `235 + 0.03 * spd * t^2` UU
///   of `bp + bv * t + (0, 0, -325 * t^2)` (~245 UU moving bubble instead of a ~1400 UU static sphere).
/// - `Expanding`: the ball may bounce, so at tick `k` it is guaranteed within
///   `(spd * t + 325 * t^2).min(6000 * t) + 235` UU of `bp`.
#[derive(Clone, Copy)]
pub(crate) enum BallClearance {
    Clear,
    Parabolic { bp: Vec3A, bv: Vec3A, spd: f32 },
    Expanding { bp: Vec3A, spd: f32 },
    Unknown,
}

impl BallClearance {
    #[inline]
    #[must_use]
    pub(crate) fn new(
        car: &CarState,
        ball: &BallState,
        steps: usize,
        can_boost: bool,
        can_jump: bool,
    ) -> Self {
        if !ball_can_touch_tight(car, ball, steps, can_boost, can_jump) {
            return Self::Clear;
        }
        let bp = ball.phys.pos;
        let bv = ball.phys.vel;
        if !bp.is_finite() || !bv.is_finite() {
            return Self::Unknown;
        }
        let dt = steps as f32 * TICK_TIME;
        let spd = bv.length().min(6000.0);
        let b_disp = (spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt);
        let ball_free = ball_stays_in_free_air(bp, b_disp);
        if ball_free {
            Self::Parabolic { bp, bv, spd }
        } else {
            Self::Expanding { bp, spd }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_clear_at(&self, car_pos: Vec3A, step: usize) -> bool {
        match *self {
            Self::Clear => true,
            Self::Unknown => false,
            Self::Parabolic { bp, bv, spd } => {
                let t = step as f32 * TICK_TIME;
                let t2 = t * t;
                let center = bp + bv * t + Vec3A::new(0.0, 0.0, -325.0 * t2);
                let r = 235.0 + 0.03 * (spd + 650.0 * t) * t2;
                (car_pos - center).length_squared() > r * r
            }
            Self::Expanding { bp, spd } => {
                let t = step as f32 * TICK_TIME;
                let r = (spd * t + 325.0 * t * t).min(6000.0 * t) + 235.0;
                (car_pos - bp).length_squared() > r * r
            }
        }
    }
}

/// Returns a sound upper bound on the ball's maximum distance from `ball.phys.pos` after `steps` ticks
/// (plus ball radius + car hitbox margin), for fast per-tick ball clearance checks during [`FreeAirCar`] rollouts.
#[inline]
#[must_use]
pub(crate) fn ball_sweep_radius_sq(ball: &BallState, steps: usize) -> f32 {
    if !ball.phys.pos.is_finite() || !ball.phys.vel.is_finite() {
        return f32::INFINITY;
    }
    let dt = steps as f32 * TICK_TIME;
    let ball_spd = ball.phys.vel.length().min(6000.0);
    let r = (ball_spd * dt + 0.5 * 650.0 * dt * dt).min(6000.0 * dt) + 235.0;
    r * r
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::{Mat3A, Quat, Vec3A};
    use rocketsim::{Arena, CarBodyConfig, CarControls, CarState, GameMode};

    use super::*;
    use crate::hitbox::Hitbox;
    use crate::testkit::{
        ALL_HITBOXES, Lcg, assert_car_bits, load_soccar_meshes, make_arena, seed_arena_car,
    };

    macro_rules! tbl { ($($($x:expr),+ $(,)?);* $(;)?) => { [$(($($x),+)),*] }; }
    macro_rules! wf { ($w:expr; $($f:ident = $v:expr),+) => {{ let mut w = $w; $(w.$f = $v;)+ w }}; }
    macro_rules! set { ($s:ident; $($f:ident = $v:expr);* $(;)?) => { $($s.$f = $v;)* }; }
    macro_rules! cc { ($($f:ident : $v:expr),+ $(,)?) => {{ let mut c = CarControls::DEFAULT; $(c.$f = $v;)+ c }}; }
    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    macro_rules! ck { ($($l:expr => $r:expr);* $(;)?) => { $(assert_eq!($l, $r);)* }; (@t $($e:expr);* $(;)?) => { $(assert!($e);)* }; }
    macro_rules! m {
        (v $x:expr, $y:expr, $z:expr) => { Vec3A::new($x, $y, $z) };
        (sel $c:expr, $a:expr, $b:expr) => { if $c { $a } else { $b } };
        (r0 $c:expr, $r:ident, $a:expr, $b:expr) => { if $c { $r.f32($a, $b) } else { 0. } };
        (rv $r:ident, $x:expr, $y:expr, $z0:expr, $z1:expr) => { m!(v $r.f32(-$x, $x), $r.f32(-$y, $y), $r.f32($z0, $z1)) };
        (rq $r:ident) => {{ let mut f = || $r.f32(-1., 1.); Mat3A::from_quat(Quat::from_xyzw(f(), f(), f(), f()).normalize()) }};
    }

    fn rc(r: &mut Lcg, s: f32, j: bool, b: bool, h: bool) -> CarControls {
        let mut f = || r.f32(-s, s);
        cc! { throttle: f(), steer: f(), pitch: f(), yaw: f(), roll: f(), jump: j, boost: b, handbrake: h }
    }
    fn cmp(a: &mut Arena, f: &mut FreeAirCar, c: CarControls, tag: &str) {
        blk! { a.set_car_controls(0, c); a.step_tick(); f.step_tick(c); assert_car_bits(&f.state, a.get_car_state(0), tag); }
    }
    fn seed_void(r: &mut Lcg) -> CarState {
        blk! {
            let (mut s, mut f) = (CarState::DEFAULT, CarState::DEFAULT.phys); s.set_contact_flags(false, [false; 4]);
            set! { f; pos = m!(rv r, 2000., 3000., 300., 1600.); vel = m!(rv r, 2400., 2400., -1200., 1200.); rot_mat = m!(rq r); ang_vel = m!(rv r, 6., 6., -6., 6.); }
            s.phys = f;
            set! { s; has_jumped = r.bool(0.8); is_jumping = s.has_jumped && r.bool(0.3); jump_ticks = if s.is_jumping { (r.next_u32() % 20) + 1 } else { r.next_u32() % 40 }; jump_hold_broken = r.bool(0.2); has_flipped = s.has_jumped && !s.is_jumping && r.bool(0.4); is_flipping = s.has_flipped && r.bool(0.7); flip_time = if s.is_flipping { r.f32(0., 0.7) } else { m!(r0 s.has_flipped || !r.bool(0.35), r, 0., 1.5) }; }
            if s.has_flipped { let a = r.f32(0., TAU); s.flip_rel_torque = m!(v a.cos(), a.sin(), 0.); }
            set! { s; has_double_jumped = s.has_jumped && !s.has_flipped && !s.is_jumping && r.bool(0.2); air_time = r.f32(0., 2.); air_time_since_jump = m!(r0 s.has_jumped && !s.is_jumping, r, 0., 1.4); boost = m!(r0 !r.bool(0.15), r, 0., 100.); is_boosting = s.boost > 0. && r.bool(0.4); boosting_time = m!(r0 s.is_boosting, r, 0., 0.25); time_since_boosted = r.f32(0., 1.); handbrake_val = r.f32(0., 1.); is_supersonic = r.bool(0.3); supersonic_grace_timer = m!(r0 s.is_supersonic, r, 0., 0.99); is_auto_flipping = r.bool(0.08); auto_flip_timer = m!(r0 s.is_auto_flipping, r, 0., 0.35); auto_flip_torque_scale = m!(sel r.bool(0.5), 1., -1.); bump_cooldown_timer = r.f32(0., 0.25); }
            let pj = r.bool(0.3); s.set_prev_controls(cc! { jump: pj, boost: s.is_boosting }); s
        }
    }

    #[test]
    fn free_air_car_is_bit_exact_to_rocketsim_void() {
        blk! {
            let mut rng = Lcg(0x5eed_cafe_1234_5678);
            for (hi, &hb) in ALL_HITBOXES.iter().enumerate() {
                let mut arena = make_arena(GameMode::TheVoid, hb.config(), false);
                for trial in 0..80 {
                    let st = seed_void(&mut rng); seed_arena_car(&mut arena, st, false); let mut fast = FreeAirCar::new(st, hb.config());
                    for t in 0..30 { let (j, b, h) = (rng.bool(0.25), rng.bool(0.45), rng.bool(0.25)); let ct = rc(&mut rng, 1.1, j, b, h); cmp(&mut arena, &mut fast, ct, &format!("v {} {t}", hi * 100 + trial)); }
                }
            }
        }
    }

    #[test]
    fn free_air_car_unstarted_flip_clock_keeps_pitch_unlocked_bit_exact() {
        blk! {
            let (cfg, mut st) = (Hitbox::Octane.config(), CarState::DEFAULT); let mut arena = make_arena(GameMode::TheVoid, cfg, false);
            st.set_contact_flags(false, [false; 4]); (st.phys.pos, st.phys.vel, st.has_jumped) = (m!(v 0., 0., 800.), m!(v 500., 0., 200.), true); seed_arena_car(&mut arena, st, false);
            let (mut fast, pitch) = (FreeAirCar::new(st, cfg), cc! { pitch: 1. }); assert!(!fast.flip_clock_started());
            for t in 0..35 { cmp(&mut arena, &mut fast, pitch, &format!("u {t}")); assert!(!fast.flip_clock_started()); }
            assert!(fast.state.phys.ang_vel.y.abs() > 1.); seed_arena_car(&mut arena, st, false);
            for _ in 0..10 { arena.set_car_controls(0, pitch); arena.step_tick(); }
            let mid = *arena.get_car_state(0); assert!(mid.flip_time > 0. && mid.flip_time < 0.30);
            let (mut unstarted, mut started) = (FreeAirCar::with_flip_clock_started(mid, cfg, false), FreeAirCar::new(mid, cfg)); ck!(@t !unstarted.flip_clock_started(); started.flip_clock_started(););
            for t in 0..10 { started.step_tick(pitch); cmp(&mut arena, &mut unstarted, pitch, &format!("r {t}")); }
            assert!((started.state.phys.ang_vel.y - arena.get_car_state(0).phys.ang_vel.y).abs() > 0.5);
        }
    }

    #[test]
    fn free_air_expanded_soccar_interior_is_bit_exact_to_rocketsim() {
        blk! {
            if !load_soccar_meshes() { return; }
            let accept = tbl! {
                3700., 0., 80.; 1500., 4820., 80.; 3200., 4300., 80.; 3600., 3550., 80.; 655., 5240., 80.; 835., 4858., 80.; 685., 5665., 250.; 685., 5665., 420.; 3960., 0., 260.;
                1500., 5005., 260.; 3400., 4475., 260.; 3980., 0., 800.; 1500., 5005., 800.; 3400., 4500., 800.; 3900., 3730., 800.; 3965., 0., 1520.; 1500., 4990., 1520.;
                3400., 4480., 1520.; 3870., 0., 1740.; 1500., 4895., 1740.; 3200., 4545., 1740.; 3485., 0., 1950.; 1500., 4510., 1950.; 3100., 4065., 1950.; 3450., 3500., 1950.;
            };
            let reject = tbl! { 3710., 0., 80.; 1500., 4830., 80.; 3400., 4200., 80.; 670., 5240., 80.; 3988., 0., 800.; 1500., 5012., 800.; 3500., 4500., 800.; 0., 5675., 250.; 3495., 0., 1950.; 1500., 4520., 1950.; 3300., 3950., 1950.; };
            ck! {
                aabb_in_free_air_interior(m!(v -2800., -4900., 400.), m!(v 2800., 4900., 1400.)) => true; aabb_in_free_air_interior(m!(v 3000., 4200., 400.), m!(v 3350., 4550., 1400.)) => true;
                aabb_in_free_air_interior(m!(v 2800., 3800., 100.), m!(v 3000., 4000., 1950.)) => true; aabb_in_free_air_interior(m!(v 3000., 4000., 100.), m!(v 3500., 4000., 1950.)) => false;
                aabb_in_free_air_interior(m!(v -700., 5000., 100.), m!(v 700., 5700., 480.)) => true; aabb_in_free_air_interior(m!(v -700., 5000., 100.), m!(v 700., 5700., 620.)) => false;
                ball_stays_in_free_air(m!(v 0., 4500., 800.), 100.) => true; ball_stays_in_free_air(m!(v 3100., 4200., 800.), 100.) => true; ball_stays_in_free_air(m!(v 0., 5050., 800.), 100.) => false;
            }
            let (mut rng, mut checked) = (Lcg(0xa17c_0ffe_9876_5432), 0usize);
            for (hi, &hb) in ALL_HITBOXES.iter().enumerate() {
                let cfg = hb.config();
                for &(x, y, z) in &accept { for s in [-1., 1.] { for t in [-1., 1.] { assert!(in_free_air_oriented(m!(v s * x, t * y, z), Mat3A::IDENTITY, &cfg)); } } }
                for &(x, y, z) in &reject { assert!(!in_free_air_oriented(m!(v x, y, z), Mat3A::IDENTITY, &cfg)); }
                let mut arena = make_arena(GameMode::Soccar, cfg, false);
                for (pi, &(bx, by, bz)) in accept.iter().enumerate() {
                    let (sx, sy) = (m!(sel (hi + pi).is_multiple_of(2), 1., -1.), m!(sel (hi + pi / 2).is_multiple_of(2), 1., -1.));
                    let (pos, rand_m) = (m!(v bx * sx, by * sy, bz), m!(rq rng));
                    for (oi, rot) in [Mat3A::IDENTITY, rand_m].into_iter().enumerate() {
                        if !in_free_air_oriented(pos, rot, &cfg) { continue; }
                        let mut st = CarState::DEFAULT; st.set_contact_flags(false, [false; 4]);
                        let vz = if bz > 1800. { -200. } else if bz < 200. { 200. } else { rng.f32(-150., 150.) };
                        (st.phys.pos, st.phys.rot_mat) = (pos, rot); st.phys.vel = m!(v -sx * rng.f32(50., 400.), -sy * rng.f32(50., 400.), vz); st.phys.ang_vel = m!(rv rng, 4., 4., -4., 4.);
                        (st.boost, st.has_jumped, st.air_time, st.air_time_since_jump) = (50., true, 0.25, 0.2); seed_arena_car(&mut arena, st, false); let mut fast = FreeAirCar::new(st, cfg);
                        for t in 0usize..8 {
                            let c = rc(&mut rng, 1., t == 3, t.is_multiple_of(2), false); fast.step_tick(c);
                            if !in_free_air_oriented(fast.state.phys.pos, fast.state.phys.rot_mat, &cfg) { break; }
                            arena.set_car_controls(0, c); arena.step_tick(); assert_car_bits(&fast.state, arena.get_car_state(0), &format!("exp c={} t={t}", (hi * 100 + pi) * 2 + oi));
                            let rs = arena.get_car_state(0); ck!(@t !rs.is_on_ground(); rs.wheels_with_contact().iter().all(Option::is_none); rs.world_contact_normal().is_none();); checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 1_000, "too few expanded ticks: {checked}");
        }
    }

    #[test]
    fn in_free_air_oriented_and_aabb_reject_invalid_configs_and_bounds() {
        blk! {
            let (center, b) = (m!(v 0., 0., 800.), CarBodyConfig::OCTANE);
            for cfg in &STOCK_CAR_CONFIGS { assert!(in_free_air_oriented(center, Mat3A::IDENTITY, cfg)); }
            let (sz, off, fw, bw) = (b.hitbox_size(), b.hitbox_pos_offset(), b.front_wheels(), b.back_wheels()); let (fc, bc) = (fw.connection_point_offset, bw.connection_point_offset);
            macro_rules! bad_c { ($($e:expr);* $(;)?) => { $(assert!(!in_free_air_oriented(center, Mat3A::IDENTITY, &$e));)* }; }
            bad_c! {
                b.with_hitbox_size(Vec3A::splat(250.)); b.with_hitbox_size(Vec3A::NAN); b.with_hitbox_size(m!(v f32::INFINITY, sz.y, sz.z));
                b.with_hitbox_size(m!(v f32::NAN, sz.y, sz.z)); b.with_hitbox_size(m!(v sz.x, f32::NAN, sz.z)); b.with_hitbox_size(m!(v sz.x, sz.y, f32::NAN));
                b.with_hitbox_size(m!(v -1., sz.y, sz.z)); b.with_hitbox_size(m!(v sz.x, -1., sz.z)); b.with_hitbox_size(m!(v sz.x, sz.y, -1.));
                b.with_hitbox_pos_offset(m!(v 150., 0., 20.)).with_hitbox_size(m!(v -300., sz.y, sz.z)); b.with_hitbox_pos_offset(m!(v f32::NAN, off.y, off.z)); b.with_hitbox_pos_offset(m!(v off.x, f32::INFINITY, off.z));
                b.with_front_wheels(wf!(fw; wheel_radius = f32::NAN)); b.with_back_wheels(wf!(bw; wheel_radius = f32::NAN)); b.with_front_wheels(wf!(fw; wheel_radius = -1.));
                b.with_front_wheels(wf!(fw; suspension_rest_length = f32::NAN)); b.with_back_wheels(wf!(bw; suspension_rest_length = f32::NAN)); b.with_back_wheels(wf!(bw; suspension_rest_length = -1.));
                b.with_front_wheels(wf!(fw; suspension_rest_length = f32::MAX, wheel_radius = f32::MAX)); b.with_front_wheels(wf!(fw; connection_point_offset = m!(v f32::NAN, fc.y, fc.z)));
                b.with_back_wheels(wf!(bw; connection_point_offset = m!(v bc.x, bc.y, f32::NAN))); b.with_back_wheels(wf!(bw; connection_point_offset = m!(v bc.x, f32::INFINITY, bc.z)));
            }
            ck!(@t
                !in_free_air_oriented(m!(v f32::NAN, 0., 800.), Mat3A::IDENTITY, &b); !in_free_air_oriented(m!(v 0., f32::INFINITY, 800.), Mat3A::IDENTITY, &b); !in_free_air_oriented(m!(v 0., 0., f32::NEG_INFINITY), Mat3A::IDENTITY, &b);
                !in_free_air_oriented(center, Mat3A::from_cols(m!(v f32::NAN, 0., 0.), Vec3A::Y, Vec3A::Z), &b); !in_free_air_oriented(center, Mat3A::from_cols(Vec3A::X, m!(v 0., f32::INFINITY, 0.), Vec3A::Z), &b); !in_free_air_oriented(center, Mat3A::from_cols(Vec3A::X, Vec3A::Y, m!(v 0., 0., f32::NAN)), &b);
                aabb_in_free_air_interior(center, center); !aabb_in_free_air_interior(m!(v 100., 0., 400.), m!(v 0., 100., 500.)); !aabb_in_free_air_interior(m!(v 0., 100., 400.), m!(v 100., 0., 500.));
                !aabb_in_free_air_interior(m!(v 0., 0., 500.), m!(v 100., 100., 400.)); !aabb_in_free_air_interior(m!(v f32::NAN, 0., 400.), m!(v 100., 100., 500.)); !aabb_in_free_air_interior(m!(v 0., 0., 400.), m!(v 100., f32::INFINITY, 500.));
            );
        }
    }

    #[test]
    fn free_air_car_step_tick_probe_tracks_step_tick() {
        blk! {
            let (mut st, mut ph) = (CarState::DEFAULT, CarState::DEFAULT.phys);
            set! { ph; pos = m!(v 200., -350., 900.); vel = m!(v 850., -420., 310.); ang_vel = m!(v 1.8, -2.3, 1.5); rot_mat = Mat3A::from_euler(glam::EulerRot::ZYX, 1.1, 0.5, -0.8); }
            st.phys = ph; st.set_contact_flags(false, [false; 4]); st.boost = 80.;
            let (cfg, c) = (Hitbox::Octane.config(), cc! { throttle: 1., pitch: 0.6, yaw: -0.45, roll: 0.5, boost: true });
            let (mut exact, mut probe) = (FreeAirCar::new(st, cfg), FreeAirCar::new(st, cfg));
            for t in 0..15usize { exact.step_tick(c); probe.step_tick_probe(c); let d = (probe.state.phys.pos - exact.state.phys.pos).length(); assert!(d < 0.5, "free_air probe drifted {d} UU at tick {t}"); }
        }
    }
}
