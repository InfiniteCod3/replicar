//! Pure-Rust bit-exact single-plane vehicle physics stepper matching RocketSim 0.4.0.
//!
//! Covers a single car moving exclusively in the interior of one Soccar static plane
//! (`Floor` z=0, `Ceiling` z=2048, `LeftWall` x=-4096, `RightWall` x=4096), including driving,
//! turning, powersliding, boosting, braking, jumping, flipping, landing, partial-wheel auto-roll,
//! and airborne flight, with zero Bullet broadphase, triangle BVH, or contact manifold overhead.
//!
//! Whenever the car leaves the plane's mesh-free exclusive region or its hitbox comes within
//! Bullet's `contact_breaking_threshold` of the plane (chassis scrape / hard nose landing),
//! [`FastPlaneCar::step_tick`] returns `false` so callers cleanly fall back to `Arena::step_tick()`.

#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;
use std::f32::consts::FRAC_PI_4;
use std::sync::OnceLock;

use glam::{Affine3A, Mat3A, Quat, Vec3A, Vec4};
use rocketsim::consts::{
    BT_TO_UU, GRAVITY_Z, TICK_TIME, UU_TO_BT, bullet_vehicle, car as car_consts, curves, quantize,
};
use rocketsim::{CarBodyConfig, CarControls, CarState, LinearPieceCurve, UserInfoType};

use crate::fast_air::{
    STOCK_CAR_CONFIGS, air_control_ang_delta, air_control_ang_delta_fast, auto_flip_delta,
    basis_columns_from_quat, bullet_quat_from_basis_columns, car_box_geometry, dodge_direction,
    game_rb_state_quantize_quat, integrate_orientation_fast, integrate_orientation_inline,
    limit_length, limit_vels, preset_index, quantize_axis_input, quantize_axis_inputs,
    quantize_pos_ue3, quantize_vel_ue3, quat_from_basis_columns, reduced_sin_cosf, round_ties_even,
    round_ties_even_vec3a, stock_geometry_index, three_wheel_air_torque,
    three_wheel_jump_torque_delta, torque_delta_transposed, ucrt_cosf_all, ucrt_sinf_all,
    ue3_quat_axes, ue3_quat_rotate, uu_to_bt_round_trip_vec, world_inverse_inertia,
    world_torque_ang_delta,
};

const MASS: f32 = car_consts::MASS_BT;
const INV_MASS: f32 = 1.0 / MASS;
const FRICTION_SCALE: f32 = MASS / 3.0;
const GRAVITY_FORCE: Vec3A = Vec3A::new(0.0, 0.0, (GRAVITY_Z * UU_TO_BT) * MASS);
const CONTACT_BREAKING_THRESHOLD: f32 = 0.02;
const WHEEL_PUSHBACK_ERP: f32 = 0.1;
const AXLE_REST_HEIGHT_SCALE: f32 = 100.0;
const SOCCAR_SIDE_WALL_ORIGIN_Z_UU: f32 = 992.0;
const PLANE_CLEARANCE_UU: f32 = 122.0;
const CONVEX_DISTANCE_MARGIN_BT: f32 = 0.04;

/// Convex 12-gon in the first quadrant `(ax, ay) = (|x|, |y|)`.
#[derive(Clone, Copy)]
struct Bevel12Gon {
    x_max: f32,
    y_max: f32,
    d11: f32,
    d12: f32,
    d21: f32,
}

impl Bevel12Gon {
    #[inline(always)]
    const fn new(x_max: f32, y_max: f32, d11: f32, d12: f32, d21: f32) -> Self {
        Self {
            x_max,
            y_max,
            d11,
            d12,
            d21,
        }
    }

    #[inline(always)]
    fn contains(self, ax: f32, ay: f32) -> bool {
        ax < self.x_max
            && ay < self.y_max
            && ax + ay < self.d11
            && ax + 2.0 * ay < self.d12
            && 2.0 * ax + ay < self.d21
    }
}

/// Z-layered convex prisms dual-certified strictly farther than [`PLANE_CLEARANCE_UU`] (`122 UU`)
/// from all 8,020 triangles of all 16 Soccar `.cmf` collision meshes (both exact `goal_frames`
/// local frames and raw stored world vertices; global min certified distance `122.502 UU`).
/// Slabs nest monotonically toward mid-height (`478..=1301`).
const FP_FLOOR_12GON: Bevel12Gon = Bevel12Gon::new(3590.0, 4700.0, 7348.0, 11915.0, 10595.0);
const FP_LOW_12GON: Bevel12Gon = Bevel12Gon::new(3936.0, 4997.0, 7815.0, 12510.0, 11380.0);
const FP_LOWMID_12GON: Bevel12Gon = Bevel12Gon::new(3954.0, 4997.0, 7887.0, 12563.0, 11539.0);
const FP_MID_12GON: Bevel12Gon = Bevel12Gon::new(3973.0, 4997.0, 7890.0, 12563.0, 11539.0);
const FP_MIDHI_12GON: Bevel12Gon = Bevel12Gon::new(3959.0, 4983.0, 7880.0, 12563.0, 11539.0);
const FP_HI_12GON: Bevel12Gon = Bevel12Gon::new(3862.0, 4886.0, 7748.0, 12450.0, 11380.0);

#[inline]
fn soccar_meshes_clear_122(ax: f32, ay: f32, z: f32) -> bool {
    if z < 165.0 {
        (ax < 2304.0 && ay < 4752.0)
            || FP_FLOOR_12GON.contains(ax, ay)
            || (ax < 625.0 && ay < 5232.0)
            || (ax < 825.0 && ay < 4862.0)
    } else if z < 285.0 {
        FP_LOW_12GON.contains(ax, ay)
            || (ax < 625.0 && ay < 5232.0)
            || (z >= 205.0 && ax < 670.0 && ay < 5770.0)
    } else if z < 478.0 {
        FP_LOWMID_12GON.contains(ax, ay)
            || (z <= 475.0 && ax < 625.0 && ay < 5232.0)
            || (z <= 375.0 && ax < 670.0 && ay < 5770.0)
    } else if z <= 1301.0 {
        FP_MID_12GON.contains(ax, ay)
    } else if z <= 1525.0 {
        FP_MIDHI_12GON.contains(ax, ay)
    } else if z <= 1725.0 {
        FP_HI_12GON.contains(ax, ay)
    } else {
        ax < 3349.0 && ay < 4213.0 && ax + ay < 6846.0 && 2.0 * ax + ay < 9957.0
    }
}

const SOCCAR_CEILING_BASIS_ROWS: [Vec3A; 3] = [
    Vec3A::new(
        -1.0,
        f32::from_bits(0xb3bb_bd2e),
        f32::from_bits(0xa809_adec),
    ),
    Vec3A::new(
        f32::from_bits(0xb3bb_bd2e),
        1.0,
        f32::from_bits(0x33bb_bd2e),
    ),
    Vec3A::new(
        f32::from_bits(0x9c00_0000),
        f32::from_bits(0x33bb_bd2e),
        -1.0,
    ),
];
const SOCCAR_POS_X_NORMAL_BASIS_ROWS: [Vec3A; 3] = [Vec3A::Z, Vec3A::Y, Vec3A::NEG_X];
const SOCCAR_NEG_X_NORMAL_BASIS_ROWS: [Vec3A; 3] = [
    Vec3A::new(
        f32::from_bits(0x3440_0000),
        f32::from_bits(0x9cc0_0000),
        f32::from_bits(0xbf7f_ffff),
    ),
    Vec3A::new(f32::from_bits(0x2809_adec), 1.0, 0.0),
    Vec3A::new(
        f32::from_bits(0x3f7f_ffff),
        f32::from_bits(0xa809_adeb),
        f32::from_bits(0x3440_0000),
    ),
];
const SOCCAR_POS_X_WALL_INWARD_NORMAL: Vec3A = Vec3A::new(
    f32::from_bits(0xbf7f_ffff),
    0.0,
    f32::from_bits(0x3440_0000),
);

const STEER_ANGLE_FROM_SPEED_DEG: LinearPieceCurve<6> = LinearPieceCurve::new([
    (0.0, 30.570_51),
    (500.0, 18.294_262),
    (1000.0, 10.429_57),
    (1500.0, 6.055_888),
    (1750.0, 4.874_049),
    (3000.0, 1.979_178_7),
]);
const STEER_ANGLE_FROM_SPEED_THREEWHEEL_DEG: LinearPieceCurve<6> = LinearPieceCurve::new([
    (0.0, 19.622_27),
    (2300.0, 1.995_935_4),
    (2300.0, 1.995_935_4),
    (2300.0, 1.995_935_4),
    (2300.0, 1.995_935_4),
    (2300.0, 1.995_935_4),
]);
const PLANK_STEER_ANGLE_FROM_SPEED_DEG: LinearPieceCurve<6> = LinearPieceCurve::new([
    (0.0, 30.342_71),
    (500.0, 18.198_126),
    (1000.0, 10.394_84),
    (1500.0, 6.043_498_5),
    (1750.0, 4.865_903_4),
    (3000.0, 1.977_787_5),
]);
const POWERSLIDE_STEER_ANGLE_FROM_SPEED_DEG: LinearPieceCurve<2> =
    LinearPieceCurve::new([(0.0, 22.478_458), (2500.0, 7.224_311_4)]);
const PLANK_POWERSLIDE_STEER_ANGLE_FROM_SPEED_DEG: LinearPieceCurve<2> =
    LinearPieceCurve::new([(0.0, 22.341_326), (2500.0, 7.206_938_7)]);

/// Signed drive-torque curve matching RocketSim `sim/consts.rs`.
const DRIVE_SPEED_TORQUE_FACTOR: LinearPieceCurve<5> = LinearPieceCurve::new([
    (-1410.0, 0.0),
    (-1400.0, 0.1),
    (0.0, 1.0),
    (1400.0, 0.1),
    (1410.0, 0.0),
]);

/// Single wheel raycast hit in world Bullet coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WheelRayHit {
    pub(crate) point: Vec3A,
    pub(crate) normal: Vec3A,
}

/// Which Soccar static plane is the sole static geometry reachable in this rollout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlatPlane {
    Floor,
    Ceiling,
    LeftWall,
    RightWall,
}

impl FlatPlane {
    pub(crate) const ALL: [Self; 4] = [Self::Floor, Self::Ceiling, Self::LeftWall, Self::RightWall];

    #[inline]
    pub(crate) const fn origin_bt(self) -> Vec3A {
        match self {
            Self::Floor => Vec3A::ZERO,
            Self::Ceiling => Vec3A::new(0.0, 0.0, 2048.0 * UU_TO_BT),
            Self::LeftWall => Vec3A::new(
                -4096.0 * UU_TO_BT,
                0.0,
                SOCCAR_SIDE_WALL_ORIGIN_Z_UU * UU_TO_BT,
            ),
            Self::RightWall => Vec3A::new(
                4096.0 * UU_TO_BT,
                0.0,
                SOCCAR_SIDE_WALL_ORIGIN_Z_UU * UU_TO_BT,
            ),
        }
    }

    #[inline]
    pub(crate) const fn plane_normal(self) -> Vec3A {
        match self {
            Self::Floor => Vec3A::Z,
            Self::Ceiling => Vec3A::NEG_Z,
            Self::LeftWall => Vec3A::X,
            Self::RightWall => Vec3A::NEG_X,
        }
    }

    #[inline]
    pub(crate) const fn ray_normal(self) -> Vec3A {
        match self {
            Self::Floor => Vec3A::Z,
            Self::Ceiling => Vec3A::NEG_Z,
            Self::LeftWall => Vec3A::X,
            Self::RightWall => SOCCAR_POS_X_WALL_INWARD_NORMAL,
        }
    }

    #[inline]
    pub(crate) fn contact_frame_basis(self) -> Mat3A {
        let rows = match self {
            Self::Floor => [Vec3A::X, Vec3A::Y, Vec3A::Z],
            Self::Ceiling => SOCCAR_CEILING_BASIS_ROWS,
            Self::LeftWall => SOCCAR_POS_X_NORMAL_BASIS_ROWS,
            Self::RightWall => SOCCAR_NEG_X_NORMAL_BASIS_ROWS,
        };
        Mat3A::from_rows(rows[0], rows[1], rows[2])
    }

    #[inline]
    pub(crate) const fn is_identity_transform(self) -> bool {
        matches!(self, Self::Floor)
    }

    /// Returns `true` when a car at `pos` (in UU) is strictly farther than `122 UU` in 3D Euclidean
    /// distance from all 8,020 triangles of all 16 Soccar `.cmf` collision meshes and strictly clear
    /// of the other three static planes (`122 UU` exceeds the worst-case stock preset hitbox corner
    /// plus margin and `contact_breaking_threshold` of `101.41 UU` for Hybrid, wheel ray reach of
    /// `66.40 UU` for Dominus, plus a full `2300 / 120 = 19.17 UU` max-speed tick).
    ///
    /// For `Floor` inside the goal mouth (`|y| > 5141.63`), RocketSim's bounded `soccar_goal_floors()`
    /// planes are ignored by wheel raycasts (`contact_half_extents.is_some()`) and share the exact
    /// identity `z = 0` contact frame with `Floor`, so `chassis_clears_plane` guarantees zero goal-floor
    /// contacts as well.
    #[inline]
    #[must_use]
    pub(crate) fn contains_pos(self, pos: Vec3A) -> bool {
        if !pos.is_finite() {
            return false;
        }
        let ax = pos.x.abs();
        let ay = pos.y.abs();
        match self {
            Self::Floor => {
                ax < 4096.0 - PLANE_CLEARANCE_UU
                    && pos.z > -10.0
                    && pos.z < 2048.0 - PLANE_CLEARANCE_UU
                    && soccar_meshes_clear_122(ax, ay, pos.z)
            }
            Self::Ceiling => {
                ax < 4096.0 - PLANE_CLEARANCE_UU
                    && pos.z > PLANE_CLEARANCE_UU
                    && pos.z < 2058.0
                    && soccar_meshes_clear_122(ax, ay, pos.z)
            }
            Self::LeftWall => {
                pos.x > -4106.0
                    && pos.x < -3000.0
                    && pos.z > PLANE_CLEARANCE_UU
                    && pos.z < 2048.0 - PLANE_CLEARANCE_UU
                    && (((478.0..=1301.0).contains(&pos.z) && ay < 3203.0)
                        || soccar_meshes_clear_122(ax, ay, pos.z))
            }
            Self::RightWall => {
                pos.x > 3000.0
                    && pos.x < 4106.0
                    && pos.z > PLANE_CLEARANCE_UU
                    && pos.z < 2048.0 - PLANE_CLEARANCE_UU
                    && (((478.0..=1301.0).contains(&pos.z) && ay < 3203.0)
                        || soccar_meshes_clear_122(ax, ay, pos.z))
            }
        }
    }
}

/// Selects the unique Soccar static plane whose exclusive region contains `pos`, if any.
#[inline]
#[must_use]
pub(crate) fn select_plane_for_pos(pos: Vec3A) -> Option<FlatPlane> {
    if FlatPlane::Floor.contains_pos(pos) {
        Some(FlatPlane::Floor)
    } else if FlatPlane::LeftWall.contains_pos(pos) {
        Some(FlatPlane::LeftWall)
    } else if FlatPlane::RightWall.contains_pos(pos) {
        Some(FlatPlane::RightWall)
    } else if FlatPlane::Ceiling.contains_pos(pos) {
        Some(FlatPlane::Ceiling)
    } else {
        None
    }
}

#[inline]
fn suspension_strengths(front_x_bt: f32, rear_x_bt: f32) -> [f32; 4] {
    let mass = 1.0 / INV_MASS;
    let front_dist = front_x_bt;
    let rear_dist = -rear_x_bt;
    if front_dist < 0.0 || rear_dist < 0.0 {
        let half = mass * 0.5;
        let quarter = half * 0.5;
        [quarter, quarter, quarter, quarter]
    } else {
        let total = rear_dist + front_dist;
        let front_frac = front_dist / total;
        let front_axle = front_frac * mass;
        let rear_axle = mass - front_axle;
        let front_wheel = rear_axle * 0.5;
        let rear_wheel = front_axle * 0.5;
        [front_wheel, front_wheel, rear_wheel, rear_wheel]
    }
}

#[inline(always)]
fn steer_sin_cos_impl(x: f32) -> (f32, f32) {
    if x.abs() <= FRAC_PI_4 {
        reduced_sin_cosf(x)
    } else {
        (ucrt_sinf_all(x), ucrt_cosf_all(x))
    }
}

#[inline(always)]
fn steered_right_column_exact(car_up: Vec3A, car_right: Vec3A, steer_angle: f32) -> Vec3A {
    let half_angle = steer_angle * 0.5;
    if half_angle == 0.0 && car_up.length_squared() > 0.0 {
        let q = Quat::from_vec4((car_up * half_angle).extend(1.0));
        return basis_columns_from_quat(q) * car_right;
    }
    let (sin_value, cos_value) = steer_sin_cos_impl(half_angle);
    let sin_scale = sin_value / car_up.length();
    let cos_half = if half_angle == 0.0 { 1.0 } else { cos_value };
    let q = Quat::from_vec4((car_up * sin_scale).extend(cos_half));
    basis_columns_from_quat(q) * car_right
}

#[inline(always)]
fn steered_right_column_fast(car_up: Vec3A, car_right: Vec3A, steer_angle: f32) -> Vec3A {
    if steer_angle == 0.0 {
        return car_right;
    }
    if steer_angle.abs() > 0.7 || !steer_angle.is_finite() {
        return steered_right_column_exact(car_up, car_right, steer_angle);
    }
    const INV_6: f32 = 1.0 / 6.0;
    const INV_24: f32 = 1.0 / 24.0;
    const INV_120: f32 = 1.0 / 120.0;
    const INV_720: f32 = 1.0 / 720.0;
    const INV_5040: f32 = 1.0 / 5040.0;
    const INV_40320: f32 = 1.0 / 40_320.0;
    let t2 = steer_angle * steer_angle;
    let sin_a = steer_angle * (1.0 + t2 * (-INV_6 + t2 * (INV_120 - t2 * INV_5040)));
    let cos_a = 1.0 + t2 * (-0.5 + t2 * (INV_24 + t2 * (-INV_720 + t2 * INV_40320)));
    car_right * cos_a + car_up.cross(car_right) * sin_a
}

/// Precomputed per-hitbox physics geometry shared across all [`FastPlaneCar`] rollouts.
#[derive(Clone, Copy)]
pub(crate) struct FastPlaneConfig {
    inv_inertia_local: Vec3A,
    hitbox_offset_bt: Vec3A,
    hitbox_support_half_bt: Vec3A,
    contact_breaking_threshold: f32,
    min_hit_dist_sq: f32,
    wheel_conn_cs: [Vec3A; 4],
    wheel_rest: [f32; 4],
    wheel_radius: [f32; 4],
    wheel_sus_scale: [f32; 4],
    wheel_ray_len: [f32; 4],
    wheel_max_sus: [f32; 4],
    wheel_pushback_thresh: [f32; 4],
    three_wheels: bool,
    mesh_valid: bool,
    within_plane_margin: bool,
    dodge_deadzone: f32,
    steer_angle_curve: LinearPieceCurve<6>,
    powerslide_steer_angle_curve: LinearPieceCurve<2>,
    stock_steer_deg: Option<(LinearPieceCurve<6>, LinearPieceCurve<2>)>,
}

impl FastPlaneConfig {
    #[must_use]
    pub(crate) fn new(config: CarBodyConfig) -> Self {
        let (inv_inertia_local, full_half) = car_box_geometry(config);

        let hitbox_offset_bt = config.hitbox_pos_offset() * UU_TO_BT;
        let local_min = hitbox_offset_bt - full_half;
        let local_max = hitbox_offset_bt + full_half;
        let sphere_center = (local_min + local_max) * 0.5;
        let sphere_radius = (local_max - local_min).length() * 0.5;
        let contact_breaking_threshold =
            (sphere_radius + sphere_center.length()) * CONTACT_BREAKING_THRESHOLD;

        let min_hit_dist = (config.hitbox_size().z * 0.5 - 2.25) * UU_TO_BT;
        let min_hit_dist_sq = min_hit_dist * min_hit_dist;

        let front_wheels = config.front_wheels();
        let back_wheels = config.back_wheels();
        let wheel_sus_scale = suspension_strengths(
            front_wheels.connection_point_offset.x * UU_TO_BT,
            back_wheels.connection_point_offset.x * UU_TO_BT,
        );
        let stock = stock_geometry_index(&config).is_some();
        let hitbox_z = config.hitbox_pos_offset().z;
        let wheel_pairs = [front_wheels, back_wheels].map(|mut pair| {
            pair.suspension_rest_length -= bullet_vehicle::MAX_SUSPENSION_TRAVEL;
            if stock {
                let axle_z = hitbox_z - pair.suspension_rest_length;
                let axle_z =
                    (axle_z * AXLE_REST_HEIGHT_SCALE + 0.5).floor() / AXLE_REST_HEIGHT_SCALE;
                pair.connection_point_offset.z = hitbox_z;
                pair.suspension_rest_length = hitbox_z - axle_z;
            }
            pair
        });

        let suspension_travel = bullet_vehicle::MAX_SUSPENSION_TRAVEL * UU_TO_BT;
        let mut wheel_conn_cs = [Vec3A::ZERO; 4];
        let mut wheel_rest = [0.0f32; 4];
        let mut wheel_radius = [0.0f32; 4];
        let mut wheel_ray_len = [0.0f32; 4];
        let mut wheel_max_sus = [0.0f32; 4];
        let mut wheel_pushback_thresh = [0.0f32; 4];
        for i in 0..4 {
            let wc = wheel_pairs[i / 2];
            let mut offset = wc.connection_point_offset;
            if i % 2 == 0 {
                offset.y = -offset.y;
            }
            let rest = wc.suspension_rest_length * UU_TO_BT;
            let radius = wc.wheel_radius * UU_TO_BT;
            wheel_conn_cs[i] = offset * UU_TO_BT;
            wheel_rest[i] = rest;
            wheel_radius[i] = radius;
            wheel_ray_len[i] = (rest + radius) + suspension_travel;
            wheel_max_sus[i] = rest + suspension_travel;
            wheel_pushback_thresh[i] = rest + radius - bullet_vehicle::SUSPENSION_SUBTRACTION;
        }

        let steer_curve = *config.steer_angle_curve();
        let ps_curve = *config.powerslide_steer_angle_curve();
        let stock_steer_deg = if steer_curve == curves::STEER_ANGLE_FROM_SPEED
            && ps_curve == curves::POWERSLIDE_STEER_ANGLE_FROM_SPEED
        {
            Some((
                STEER_ANGLE_FROM_SPEED_DEG,
                POWERSLIDE_STEER_ANGLE_FROM_SPEED_DEG,
            ))
        } else if steer_curve == curves::PLANK_STEER_ANGLE_FROM_SPEED
            && ps_curve == curves::PLANK_POWERSLIDE_STEER_ANGLE_FROM_SPEED
        {
            Some((
                PLANK_STEER_ANGLE_FROM_SPEED_DEG,
                PLANK_POWERSLIDE_STEER_ANGLE_FROM_SPEED_DEG,
            ))
        } else if config.three_wheels()
            && steer_curve == curves::STEER_ANGLE_FROM_SPEED_THREEWHEEL
            && ps_curve == curves::POWERSLIDE_STEER_ANGLE_FROM_SPEED
        {
            Some((
                STEER_ANGLE_FROM_SPEED_THREEWHEEL_DEG,
                POWERSLIDE_STEER_ANGLE_FROM_SPEED_DEG,
            ))
        } else {
            None
        };

        let hitbox_size = config.hitbox_size();
        let hitbox_pos_offset = config.hitbox_pos_offset();
        let box_valid = hitbox_size.is_finite()
            && hitbox_size.cmpgt(Vec3A::ZERO).all()
            && hitbox_pos_offset.is_finite()
            && full_half.is_finite()
            && full_half.cmpgt(Vec3A::ZERO).all()
            && inv_inertia_local.is_finite()
            && inv_inertia_local.cmpgt(Vec3A::ZERO).all()
            && min_hit_dist_sq.is_finite()
            && min_hit_dist_sq >= 0.0
            && contact_breaking_threshold.is_finite()
            && contact_breaking_threshold >= 0.0;
        let box_reach_bt = (hitbox_offset_bt.abs() + full_half).length();
        let box_margin_bt = (0.1 * full_half.min_element()).min(CONVEX_DISTANCE_MARGIN_BT);
        let box_total_uu = (box_reach_bt + contact_breaking_threshold + box_margin_bt) * BT_TO_UU;
        let mut wheels_valid = wheel_sus_scale.iter().all(|s| s.is_finite())
            && [front_wheels, back_wheels].into_iter().all(|pair| {
                pair.connection_point_offset.is_finite()
                    && pair.suspension_rest_length.is_finite()
                    && pair.suspension_rest_length >= 0.0
                    && pair.wheel_radius.is_finite()
                    && pair.wheel_radius >= 0.0
            });
        let mut wheel_total_uu = 0.0f32;
        for i in 0..4 {
            let wc = wheel_pairs[i / 2];
            let src = wheel_conn_cs[i];
            let ray_len = wheel_ray_len[i];
            let tip = Vec3A::new(src.x, src.y, src.z - ray_len);
            let src_uu = src.length() * BT_TO_UU;
            let tip_uu = tip.length() * BT_TO_UU;
            if !wc.connection_point_offset.is_finite()
                || !wc.suspension_rest_length.is_finite()
                || !wc.wheel_radius.is_finite()
                || wc.wheel_radius < 0.0
                || !ray_len.is_finite()
                || ray_len < 0.0
                || !wheel_max_sus[i].is_finite()
                || !wheel_pushback_thresh[i].is_finite()
                || !src.is_finite()
                || !tip.is_finite()
                || !src_uu.is_finite()
                || !tip_uu.is_finite()
            {
                wheels_valid = false;
                break;
            }
            wheel_total_uu = wheel_total_uu.max(src_uu).max(tip_uu);
        }
        let mesh_valid = box_valid
            && wheels_valid
            && box_margin_bt.is_finite()
            && box_margin_bt >= 0.0
            && config.dodge_deadzone().is_finite();
        // `1.0 UU` absorbs UE3 quantization (`<= 0.018 UU`), GJK rounding (`0.1 UU`), and triangle
        // ray `EDGE_TOLERANCE` overhang (`<= 0.384 UU`). All 7 stock presets are `<= 102.5 UU`.
        let within_plane_margin = mesh_valid
            && box_total_uu.is_finite()
            && wheel_total_uu.is_finite()
            && box_total_uu + 1.0 <= PLANE_CLEARANCE_UU
            && wheel_total_uu + 1.0 <= PLANE_CLEARANCE_UU;

        Self {
            inv_inertia_local,
            hitbox_offset_bt,
            hitbox_support_half_bt: full_half,
            contact_breaking_threshold,
            min_hit_dist_sq,
            wheel_conn_cs,
            wheel_rest,
            wheel_radius,
            wheel_sus_scale,
            wheel_ray_len,
            wheel_max_sus,
            wheel_pushback_thresh,
            three_wheels: config.three_wheels(),
            mesh_valid,
            within_plane_margin,
            dodge_deadzone: config.dodge_deadzone(),
            steer_angle_curve: steer_curve,
            powerslide_steer_angle_curve: ps_curve,
            stock_steer_deg,
        }
    }

    /// Returns a cached [`FastPlaneConfig`] for unmodified stock presets, falling back to
    /// [`Self::new`] for custom or overridden [`CarBodyConfig`] values.
    #[inline]
    #[must_use]
    pub(crate) fn for_config(config: CarBodyConfig) -> Self {
        static CACHE: OnceLock<[FastPlaneConfig; 7]> = OnceLock::new();
        if let Some(idx) = preset_index(config.preset())
            && config == STOCK_CAR_CONFIGS[idx]
        {
            return CACHE.get_or_init(|| STOCK_CAR_CONFIGS.map(Self::new))[idx];
        }
        Self::new(config)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_valid_mesh_config(&self) -> bool {
        self.mesh_valid
    }

    #[inline]
    #[must_use]
    pub(crate) const fn within_plane_margin(&self) -> bool {
        self.within_plane_margin
    }

    #[inline]
    #[must_use]
    pub(crate) const fn hitbox_offset_bt(&self) -> Vec3A {
        self.hitbox_offset_bt
    }

    #[inline]
    #[must_use]
    pub(crate) const fn hitbox_support_half_bt(&self) -> Vec3A {
        self.hitbox_support_half_bt
    }

    #[inline]
    #[must_use]
    pub(crate) const fn contact_breaking_threshold(&self) -> f32 {
        self.contact_breaking_threshold
    }

    #[inline]
    #[must_use]
    pub(crate) const fn min_hit_dist_sq(&self) -> f32 {
        self.min_hit_dist_sq
    }
}

/// Surface query and prior-normal storage interface shared between [`FastPlaneCar`] and
/// `FastMeshCar`, monomorphized for zero runtime overhead.
pub(crate) trait WheelSurface {
    fn check_start_pose(&mut self, pos_bt: Vec3A, rot_mat: Mat3A, cfg: &FastPlaneConfig) -> bool;
    fn sum_prior_normals(&self, world_wheels_prev: u8) -> Vec3A;
    fn cast_wheel_rays(
        &self,
        pos_bt: Vec3A,
        cfg: &FastPlaneConfig,
        sources: &[Vec3A; 4],
        targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]>;
    fn record_hits(&mut self, hits: &[Option<WheelRayHit>; 4]);
    fn check_end_pose(&self, pos_uu: Vec3A, vel_uu: Vec3A, ang_vel: Vec3A) -> bool;
}

impl WheelSurface for FlatPlane {
    #[inline(always)]
    fn check_start_pose(&mut self, pos_bt: Vec3A, rot_mat: Mat3A, cfg: &FastPlaneConfig) -> bool {
        cfg.within_plane_margin
            && self.contains_pos(pos_bt * BT_TO_UU)
            && chassis_clears_plane(pos_bt, rot_mat, cfg, *self)
    }

    #[inline(always)]
    fn sum_prior_normals(&self, world_wheels_prev: u8) -> Vec3A {
        let normal = self.ray_normal();
        match world_wheels_prev {
            0 => Vec3A::ZERO,
            1 => normal,
            2 => normal + normal,
            3 => (normal + normal) + normal,
            4 => ((normal + normal) + normal) + normal,
            _ => {
                let mut sum = Vec3A::ZERO;
                for _ in 0..world_wheels_prev {
                    sum += normal;
                }
                sum
            }
        }
    }

    #[inline(always)]
    fn cast_wheel_rays(
        &self,
        _pos_bt: Vec3A,
        cfg: &FastPlaneConfig,
        sources: &[Vec3A; 4],
        targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]> {
        let normal = self.ray_normal();
        Some(
            cast_wheel_rays_plane(*self, cfg.min_hit_dist_sq, sources, targets)
                .map(|opt| opt.map(|point| WheelRayHit { point, normal })),
        )
    }

    #[inline(always)]
    fn record_hits(&mut self, _hits: &[Option<WheelRayHit>; 4]) {}

    #[inline(always)]
    fn check_end_pose(&self, pos_uu: Vec3A, _vel_uu: Vec3A, _ang_vel: Vec3A) -> bool {
        self.contains_pos(pos_uu)
    }
}

/// Compact per-tick dynamic vehicle state shared by [`FastPlaneCar`] and `FastMeshCar`.
#[derive(Clone, Copy)]
pub(crate) struct FastCarDynamics {
    pub(crate) pos_bt: Vec3A,
    pub(crate) lin_vel: Vec3A,
    pub(crate) ang_vel: Vec3A,
    pub(crate) rot_mat: Mat3A,
    pub(crate) world_quat: Quat,
    pub(crate) inv_inertia_world: Mat3A,
    pub(crate) sticky_gate_prev: bool,
    pub(crate) world_wheels_prev: u8,
    pub(crate) flip_clock_started: bool,
    pub(crate) boost_amount: f32,
    pub(crate) jump_elapsed: f32,
    pub(crate) jump_elapsed_unknown: bool,
    pub(crate) jump_inactive: f32,
    pub(crate) jump_blocked: bool,
    pub(crate) jump_cached_ground: bool,
}

impl FastCarDynamics {
    /// Initializes dynamic rigid-body state identically to `seed_car_state` and computes the
    /// unquantized 4-wheel ray endpoints matching `refresh_car_sticky_gate`.
    #[inline]
    pub(crate) fn init_from_state(
        state: &mut CarState,
        cfg: &FastPlaneConfig,
    ) -> (Self, [Vec3A; 4], [Vec3A; 4]) {
        let pos_bt = uu_to_bt_round_trip_vec(state.phys.pos);
        let lin_vel = uu_to_bt_round_trip_vec(state.phys.vel);
        state.phys.pos = pos_bt * BT_TO_UU;
        state.phys.vel = lin_vel * BT_TO_UU;
        let ang_vel = state.phys.ang_vel;
        let rot_mat = state.phys.rot_mat;
        let world_quat =
            bullet_quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        let inv_inertia_world = world_inverse_inertia(rot_mat, cfg.inv_inertia_local);

        let chassis_trans = Affine3A {
            matrix3: rot_mat,
            translation: pos_bt,
        };
        let mut sources = [Vec3A::ZERO; 4];
        let mut targets = [Vec3A::ZERO; 4];
        for i in 0..4 {
            let hp = chassis_trans.transform_point3a(cfg.wheel_conn_cs[i]);
            sources[i] = hp;
            targets[i] = hp - (rot_mat.z_axis * cfg.wheel_ray_len[i]);
        }

        let flip_clock_started = state.flip_time > 0.0 || state.is_flipping || state.has_flipped;
        let boost_amount = state.boost / 100.0;
        let jump_inactive = if state.is_jumping || state.has_jumped {
            state.jump_ticks as f32 * TICK_TIME
        } else {
            0.0
        };
        let jump_blocked = state.has_jumped;
        let jump_cached_ground = state.is_on_ground();
        let jump_elapsed_unknown = state.has_jumped || state.is_jumping;

        let dyn_state = Self {
            pos_bt,
            lin_vel,
            ang_vel,
            rot_mat,
            world_quat,
            inv_inertia_world,
            sticky_gate_prev: false,
            world_wheels_prev: 0,
            flip_clock_started,
            boost_amount,
            jump_elapsed: 0.0,
            jump_elapsed_unknown,
            jump_inactive,
            jump_blocked,
            jump_cached_ground,
        };
        (dyn_state, sources, targets)
    }

    /// Reconciles cached `0..1` boost fraction against `state.boost`, matching RocketSim's
    /// `CarState::car_boost_amount`.
    #[inline(always)]
    pub(crate) fn reconciled_boost_amount(&self, state_boost: f32) -> f32 {
        if self.boost_amount * 100.0 == state_boost {
            self.boost_amount
        } else {
            state_boost / 100.0
        }
    }

    #[inline(always)]
    pub(crate) fn set_boost_amount(&mut self, state: &mut CarState, amount: f32) {
        self.boost_amount = amount;
        state.boost = amount * 100.0;
    }
}

/// Compact per-tick dynamic state for single-plane stepping (no `CarBodyConfig` or wheel arrays).
#[derive(Clone, Copy)]
pub(crate) struct FastPlaneCar {
    plane: FlatPlane,
    dyn_state: FastCarDynamics,
    pub(crate) state: CarState,
}

#[inline]
pub(crate) fn cast_wheel_rays_plane(
    plane: FlatPlane,
    min_hit_dist_sq: f32,
    sources: &[Vec3A; 4],
    targets: &[Vec3A; 4],
) -> [Option<Vec3A>; 4] {
    let origin = plane.origin_bt();
    // All Soccar callers pass bounded finite wheel rays, so zero-normal axes contribute only `±0.0`,
    // which cannot change any `> f32::EPSILON` IEEE-754 numerator or denominator bit.
    let (numer, denom) = match plane {
        FlatPlane::Floor => {
            let sz = Vec4::new(sources[0].z, sources[1].z, sources[2].z, sources[3].z);
            let tz = Vec4::new(targets[0].z, targets[1].z, targets[2].z, targets[3].z);
            (sz, -(tz - sz))
        }
        FlatPlane::Ceiling => {
            let oz = Vec4::splat(origin.z);
            let sz = Vec4::new(sources[0].z, sources[1].z, sources[2].z, sources[3].z) - oz;
            let tz = Vec4::new(targets[0].z, targets[1].z, targets[2].z, targets[3].z) - oz;
            (-sz, tz - sz)
        }
        FlatPlane::LeftWall => {
            let ox = Vec4::splat(origin.x);
            let sx = Vec4::new(sources[0].x, sources[1].x, sources[2].x, sources[3].x) - ox;
            let tx = Vec4::new(targets[0].x, targets[1].x, targets[2].x, targets[3].x) - ox;
            (sx, -(tx - sx))
        }
        FlatPlane::RightWall => {
            let normal = plane.ray_normal();
            let ox = Vec4::splat(origin.x);
            let oz = Vec4::splat(origin.z);
            let sx = Vec4::new(sources[0].x, sources[1].x, sources[2].x, sources[3].x) - ox;
            let sz = Vec4::new(sources[0].z, sources[1].z, sources[2].z, sources[3].z) - oz;
            let tx = Vec4::new(targets[0].x, targets[1].x, targets[2].x, targets[3].x) - ox;
            let tz = Vec4::new(targets[0].z, targets[1].z, targets[2].z, targets[3].z) - oz;
            let dx = tx - sx;
            let dz = tz - sz;
            let nx = Vec4::splat(normal.x);
            let nz = Vec4::splat(normal.z);
            (sx * nx + sz * nz, -(dx * nx + dz * nz))
        }
    };
    let eps = Vec4::splat(f32::EPSILON);
    let valid = denom.cmpgt(eps) & numer.cmpgt(eps) & numer.cmple(denom);
    let mut hit_mask = valid.bitmask() as u8;
    if hit_mask == 0 {
        return [None; 4];
    }
    let hit_fracs = (numer / denom).to_array();
    let mut out = [None; 4];
    while hit_mask != 0 {
        let i = hit_mask.trailing_zeros() as usize;
        hit_mask &= hit_mask - 1;
        let rt = hit_fracs[i];
        if rt >= 1.0 {
            continue;
        }
        let s = 1.0 - rt;
        let candidate = s * sources[i] + rt * targets[i];
        if min_hit_dist_sq > 0.0 && (candidate - sources[i]).length_squared() < min_hit_dist_sq {
            continue;
        }
        out[i] = Some(candidate);
    }
    out
}

/// Exact `ConvexPlaneCollisionAlgorithm` clearance test (both the contact-frame branch and the
/// fallback `plane_normal` branch): returns `true` when the car hitbox produces ZERO contact points
/// against `plane`.
///
/// For `FlatPlane::Floor`, this also strictly guarantees zero contacts against both bounded
/// `soccar_goal_floors()` planes, which share `z = 0`, `Vec3A::Z`, and identity contact basis.
#[inline]
pub(crate) fn chassis_clears_plane(
    pos_bt: Vec3A,
    rot_mat: Mat3A,
    cfg: &FastPlaneConfig,
    plane: FlatPlane,
) -> bool {
    let thresh = cfg.contact_breaking_threshold + 1e-4;
    let child_translation = pos_bt + rot_mat * cfg.hitbox_offset_bt;
    if plane.is_identity_transform() {
        let dir_local = Vec3A::new(-rot_mat.x_axis.z, -rot_mat.y_axis.z, -rot_mat.z_axis.z);
        let support_sign = Vec3A::select(dir_local.cmplt(Vec3A::ZERO), Vec3A::NEG_ONE, Vec3A::ONE);
        let support = cfg.hitbox_support_half_bt * support_sign;
        return (rot_mat * support + child_translation).z >= thresh;
    }
    let plane_basis = plane.contact_frame_basis();
    let origin = plane.origin_bt();
    let dir_local = rot_mat.transpose_mul_vec3a(-plane_basis.z_axis);
    let support_sign = Vec3A::select(dir_local.cmplt(Vec3A::ZERO), Vec3A::NEG_ONE, Vec3A::ONE);
    let support = cfg.hitbox_support_half_bt * support_sign;
    let into_plane = Mat3A::from_cols(
        plane_basis.transpose_mul_vec3a(rot_mat.x_axis),
        plane_basis.transpose_mul_vec3a(rot_mat.y_axis),
        plane_basis.transpose_mul_vec3a(rot_mat.z_axis),
    );
    let offset = plane_basis.transpose_mul_vec3a(child_translation)
        + plane_basis.transpose_mul_vec3a(-origin);
    let in_plane = into_plane * support + offset;
    in_plane.z >= thresh && {
        let plane_normal = plane.plane_normal();
        let fb_dir = rot_mat.transpose_mul_vec3a(-plane_normal);
        let fb_sign = Vec3A::select(fb_dir.cmplt(Vec3A::ZERO), Vec3A::NEG_ONE, Vec3A::ONE);
        let fb_vtx = cfg.hitbox_support_half_bt * fb_sign;
        let fb_in_plane = rot_mat * fb_vtx + (child_translation - origin);
        plane_normal.dot(fb_in_plane) >= thresh
    }
}

impl FastPlaneCar {
    /// Returns `true` when `state` satisfies all preconditions for single-plane stepping:
    /// not demoed, no prior world-chassis contact normal, and finite physics state.
    #[inline]
    #[must_use]
    pub(crate) fn can_start(state: &CarState) -> bool {
        !state.is_demoed
            && state.world_contact_normal().is_none()
            && state.phys.pos.is_finite()
            && state.phys.vel.is_finite()
            && state.phys.ang_vel.is_finite()
            && state.phys.rot_mat.x_axis.is_finite()
            && state.phys.rot_mat.y_axis.is_finite()
            && state.phys.rot_mat.z_axis.is_finite()
    }

    /// Initializes a `FastPlaneCar` identically to `clear_persistent_manifolds` +
    /// `reset_car_transient_contacts(0)` + `seed_car_state(0, state)` +
    /// `refresh_car_sticky_gate(0)` in RocketSim 0.4.0.
    #[inline]
    #[must_use]
    pub(crate) fn new(mut state: CarState, cfg: &FastPlaneConfig, plane: FlatPlane) -> Self {
        let (mut dyn_state, sources, targets) = FastCarDynamics::init_from_state(&mut state, cfg);
        let hits = cast_wheel_rays_plane(plane, cfg.min_hit_dist_sq, &sources, &targets);
        let count = hits.iter().filter(|h| h.is_some()).count() as u8;
        dyn_state.sticky_gate_prev = count > 0;
        dyn_state.world_wheels_prev = count;

        Self {
            plane,
            dyn_state,
            state,
        }
    }

    /// Advances the car by one 120 Hz tick on `self.plane`.
    /// Returns `false` if the car leaves `self.plane`'s exclusive region or makes chassis contact
    /// with the plane (in which case the caller falls back to RocketSim `Arena::step_tick()`).
    #[inline]
    pub(crate) fn step_tick(&mut self, cfg: &FastPlaneConfig, controls: CarControls) -> bool {
        self.step_tick_with_snap(cfg, controls, None)
    }

    /// Fast unquantized single-tick stepper for finite-difference / LM search probes.
    ///
    /// Skips UE3 pose/velocity/quaternion quantization (preserving speed clamping, inertia tensor
    /// updates, and plane boundary / chassis clearance checks) and uses `integrate_orientation_fast`.
    #[inline]
    pub(crate) fn step_tick_probe(&mut self, cfg: &FastPlaneConfig, controls: CarControls) -> bool {
        let mut surface = self.plane;
        self.dyn_state.step_tick_impl::<_, false>(
            &mut self.state,
            cfg,
            &mut surface,
            controls,
            None,
        )
    }

    /// Like [`Self::step_tick`], optionally substituting RocketSim's boost-pad grid
    /// `snapped_end_position` override (in UU) during `prepare_tick_start`.
    #[inline]
    pub(crate) fn step_tick_with_snap(
        &mut self,
        cfg: &FastPlaneConfig,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        let mut surface = self.plane;
        self.dyn_state.step_tick_impl::<_, true>(
            &mut self.state,
            cfg,
            &mut surface,
            controls,
            snapped_end_pos,
        )
    }

    #[inline]
    #[must_use]
    pub(crate) const fn world_pos_bt(&self) -> Vec3A {
        self.dyn_state.pos_bt
    }

    #[inline]
    #[must_use]
    pub(crate) const fn plane(&self) -> FlatPlane {
        self.plane
    }

    #[inline]
    #[must_use]
    pub(crate) fn boost_amount(&self) -> f32 {
        self.dyn_state.reconciled_boost_amount(self.state.boost)
    }

    #[inline]
    pub(crate) fn set_boost_amount(&mut self, amount: f32) {
        self.dyn_state.set_boost_amount(&mut self.state, amount);
    }

    #[inline]
    #[must_use]
    pub(crate) const fn into_parts(self) -> (FlatPlane, FastCarDynamics, CarState) {
        (self.plane, self.dyn_state, self.state)
    }
}

impl FastCarDynamics {
    #[inline]
    pub(crate) fn step_tick_impl<S: WheelSurface, const EXACT: bool>(
        &mut self,
        state: &mut CarState,
        cfg: &FastPlaneConfig,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        if EXACT {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("fma") {
                    // SAFETY: `is_x86_feature_detected!("fma")` confirmed CPU support.
                    return unsafe {
                        self.step_tick_exact_fma(state, cfg, surface, controls, snapped_end_pos)
                    };
                }
                return self.step_tick_exact_fallback(
                    state,
                    cfg,
                    surface,
                    controls,
                    snapped_end_pos,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            return self.step_tick_core::<S, true>(state, cfg, surface, controls, snapped_end_pos);
        }
        self.step_tick_core::<S, false>(state, cfg, surface, controls, snapped_end_pos)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn step_tick_exact_fma<S: WheelSurface>(
        &mut self,
        state: &mut CarState,
        cfg: &FastPlaneConfig,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        self.step_tick_core::<S, true>(state, cfg, surface, controls, snapped_end_pos)
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn step_tick_exact_fallback<S: WheelSurface>(
        &mut self,
        state: &mut CarState,
        cfg: &FastPlaneConfig,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        self.step_tick_core::<S, true>(state, cfg, surface, controls, snapped_end_pos)
    }

    #[inline(always)]
    fn step_tick_core<S: WheelSurface, const EXACT: bool>(
        &mut self,
        state: &mut CarState,
        cfg: &FastPlaneConfig,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        use car_consts::{autoroll, boost, drive, flip, jump, supersonic};

        const BOOST_COST: f32 = (boost::USED_PER_SECOND / 100.0) * TICK_TIME;
        const START_SPEED_SQ: f32 = supersonic::START_SPEED * supersonic::START_SPEED;
        const MAINTAIN_MIN_SPEED_SQ: f32 =
            supersonic::MAINTAIN_MIN_SPEED * supersonic::MAINTAIN_MIN_SPEED;

        state.controls = controls;

        // 1. `prepare_tick_start`: limit in UU, quantize pose/velocities (no inertia refresh), reproject speeds.
        let tick_start_basis = self.rot_mat;
        let tick_start_vel = if EXACT {
            let snapped_pos =
                snapped_end_pos.unwrap_or_else(|| quantize_pos_ue3(self.pos_bt * BT_TO_UU));
            let capped_vel_uu = limit_length(self.lin_vel * BT_TO_UU, car_consts::MAX_SPEED);
            let capped_ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
            self.pos_bt = snapped_pos * UU_TO_BT;
            let v = quantize_vel_ue3(capped_vel_uu, quantize::VEL_SCALE);
            self.lin_vel = v * UU_TO_BT;
            self.ang_vel = quantize_vel_ue3(capped_ang_vel, quantize::ANG_VEL_SCALE);
            let q = game_rb_state_quantize_quat(quat_from_basis_columns(
                self.rot_mat.x_axis,
                self.rot_mat.y_axis,
                self.rot_mat.z_axis,
            ));
            self.world_quat = q;
            self.rot_mat = basis_columns_from_quat(q);
            state.phys.rot_mat = self.rot_mat;
            state.phys.vel = self.lin_vel * BT_TO_UU;
            state.phys.ang_vel = self.ang_vel;
            if !state.is_auto_flipping {
                self.lin_vel = limit_length(self.lin_vel, car_consts::MAX_SPEED * UU_TO_BT);
                self.ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
            }
            v
        } else {
            if let Some(pos) = snapped_end_pos {
                self.pos_bt = pos * UU_TO_BT;
            }
            limit_vels(&mut self.lin_vel, &mut self.ang_vel);
            let v = self.lin_vel * BT_TO_UU;
            state.phys.rot_mat = self.rot_mat;
            state.phys.vel = v;
            state.phys.ang_vel = self.ang_vel;
            v
        };
        let tick_start_vel_bt = tick_start_vel * UU_TO_BT;

        // Verify start-of-tick region, preset validity, & zero chassis-world contact.
        if !surface.check_start_pose(self.pos_bt, self.rot_mat, cfg) {
            return false;
        }

        let quantized_drive_vel = |vel_bt: Vec3A| -> Vec3A {
            if !EXACT {
                vel_bt * BT_TO_UU
            } else if vel_bt == tick_start_vel_bt {
                tick_start_vel
            } else {
                quantize_vel_ue3(vel_bt * BT_TO_UU, quantize::VEL_SCALE)
            }
        };

        // 2. Flip Z-damping prepass.
        if !state.is_on_ground()
            && state.is_flipping
            && (flip::Z_DAMP_START..=flip::TORQUE_TIME).contains(&state.flip_time)
            && (self.lin_vel.z < 0.0 || state.flip_time < flip::Z_DAMP_END)
        {
            let vel_uu = quantized_drive_vel(self.lin_vel);
            let dv_uu = (-vel_uu.z) * flip::Z_DAMP_120;
            if dv_uu.abs() >= flip::Z_DAMP_MIN_SPEED {
                let impulse = (dv_uu * UU_TO_BT) * (1.0 / INV_MASS);
                self.lin_vel.z += impulse * INV_MASS;
            }
        }

        // 3. Pre-tick update.
        let mut linear_force = Vec3A::ZERO;
        let mut accum_ang_vel = Vec3A::ZERO;

        let quant_throttle = quantize_axis_input(state.controls.throttle);
        let quant_steer = quantize_axis_input(state.controls.steer);

        let is_on_ground = state.is_on_ground();
        if is_on_ground && !self.jump_cached_ground {
            self.jump_blocked = false;
        }
        self.jump_cached_ground = is_on_ground;
        if self.jump_blocked
            && is_on_ground
            && !state.is_jumping
            && self.jump_inactive >= jump::JUMP_BLOCK_TIME
        {
            self.jump_blocked = false;
        }

        let (tick_forward, axes) = if EXACT {
            (
                ue3_quat_rotate(self.world_quat, Vec3A::X),
                ue3_quat_axes(self.world_quat),
            )
        } else {
            (
                self.rot_mat.x_axis,
                (
                    self.rot_mat.x_axis,
                    self.rot_mat.y_axis,
                    self.rot_mat.z_axis,
                ),
            )
        };
        let (axes_fwd, axes_right, axes_up) = axes;

        let lin_vel_before_jump = self.lin_vel;
        let vel_uu = quantized_drive_vel(lin_vel_before_jump);
        let forward_speed_uu = tick_forward.dot(vel_uu);
        let jump_pressed = state.controls.jump && !state.prev_controls().jump;
        let num_wheels_prev = state.num_wheels_in_contact();

        // 3a. `update_jump_and_flip`.
        let tick_start_is_flipping = state.is_flipping;
        if is_on_ground {
            if state.is_flipping {
                state.flip_time = 0.0;
            }
            state.is_flipping = false;
        }
        let auto_flip_takes_press =
            jump_pressed && !tick_start_is_flipping && state.is_auto_flipping;
        let jump_press = jump_pressed && !auto_flip_takes_press;

        // `update_jump`.
        let was_is_jumping = state.is_jumping;
        if !state.has_jumped && !self.jump_blocked && is_on_ground && jump_press {
            state.is_jumping = true;
            state.has_jumped = true;
            state.jump_ticks = 0;
            state.jump_hold_broken = false;
            self.jump_elapsed = 0.0;
            self.jump_elapsed_unknown = false;
            self.jump_inactive = 0.0;
            self.jump_blocked = true;
        }
        state.jump_ticks += 1;
        if state.is_jumping {
            if !state.controls.jump {
                state.jump_hold_broken = true;
            }
            state.is_jumping = state.jump_ticks <= jump::MIN_TICKS
                || (!state.jump_hold_broken
                    && state.controls.jump
                    && state.jump_ticks <= jump::MAX_TICKS);
            if !state.is_jumping {
                state.jump_ticks = 1;
            }
        }
        let jump_force = if state.is_jumping {
            if state.jump_ticks == 1 {
                if cfg.three_wheels {
                    self.ang_vel += three_wheel_jump_torque_delta(
                        self.pos_bt,
                        tick_start_basis,
                        cfg.inv_inertia_local,
                        axes,
                    );
                }
                let jump_impulse = (axes_up * (jump::IMMEDIATE_FORCE * MASS)) * UU_TO_BT;
                self.lin_vel += jump_impulse * INV_MASS;
                limit_vels(&mut self.lin_vel, &mut self.ang_vel);
            }
            (axes_up * (jump::ACCEL * MASS)) * UU_TO_BT
        } else {
            Vec3A::ZERO
        };

        // `update_auto_flip` (`world_contact_normal` is guaranteed `None`).
        if state.is_auto_flipping {
            if state.auto_flip_timer <= 0.0 {
                state.is_auto_flipping = false;
                state.auto_flip_timer = 0.0;
            } else {
                self.ang_vel += auto_flip_delta(
                    tick_start_basis,
                    cfg.inv_inertia_local,
                    axes_fwd,
                    state.auto_flip_torque_scale,
                );
                state.auto_flip_timer -= TICK_TIME;
            }
        }

        // `update_double_jump_or_flip`.
        let prev_is_flipping = state.is_flipping;
        let prev_flip_time = state.flip_time;
        let flip_ended = if is_on_ground {
            state.has_double_jumped = false;
            state.has_flipped = false;
            state.air_time = 0.0;
            state.air_time_since_jump = 0.0;
            state.flip_time += TICK_TIME;
            false
        } else {
            state.air_time += TICK_TIME;
            if state.has_jumped && !was_is_jumping && !state.is_jumping {
                state.air_time_since_jump += TICK_TIME;
            } else {
                state.air_time_since_jump = 0.0;
            }
            if jump_press && state.air_time_since_jump < jump::DOUBLEJUMP_MAX_DELAY {
                const PYR_SCALE: Vec3A = Vec3A::new(-1.0, 1.0, 1.0);
                let dodge_input = quantize_axis_inputs(state.controls.pyr() * PYR_SCALE);
                let input_magnitude =
                    dodge_input.x.abs() + dodge_input.y.abs() + dodge_input.z.abs();
                let is_flip_input = input_magnitude >= cfg.dodge_deadzone;
                let can_use =
                    !state.is_auto_flipping && !state.has_double_jumped && !state.has_flipped;
                if can_use {
                    state.has_jumped = true;
                    self.jump_blocked = true;
                    if is_flip_input {
                        state.flip_time = 0.0;
                        self.flip_clock_started = true;
                        state.has_flipped = true;
                        state.is_flipping = true;
                        let mut dodge_dir = dodge_input;
                        dodge_dir.y += dodge_dir.z;
                        if dodge_dir.x.abs() < 0.1 && dodge_dir.y.abs() < 0.1 {
                            dodge_dir = Vec3A::ZERO;
                        } else {
                            dodge_dir = dodge_dir.with_z(0.0).normalize_or_zero();
                        }
                        let deadzone_dodge_dir = Vec3A::select(
                            dodge_dir.abs().cmplt(Vec3A::splat(0.1)),
                            Vec3A::ZERO,
                            dodge_dir,
                        );
                        state.flip_rel_torque = Vec3A::new(-dodge_dir.y, dodge_dir.x, 0.0);
                        if deadzone_dodge_dir.length_squared() > f32::EPSILON * f32::EPSILON {
                            let should_dodge_backwards = if forward_speed_uu.abs() < 100.0 {
                                deadzone_dodge_dir.x.is_sign_negative()
                            } else {
                                deadzone_dodge_dir.x.signum() != forward_speed_uu.signum()
                            };
                            let max_speed_scale_x = if should_dodge_backwards {
                                flip::BACKWARD_IMPULSE_MAX_SPEED_SCALE
                            } else {
                                flip::FORWARD_IMPULSE_MAX_SPEED_SCALE
                            };
                            let forward_speed_ratio =
                                forward_speed_uu.abs() / car_consts::MAX_SPEED;
                            let dodge_imp = flip::INITIAL_VEL_SCALE * MASS;
                            let dodge_imp_x = if should_dodge_backwards {
                                round_ties_even(dodge_imp * flip::BACKWARD_IMPULSE_SCALE_X)
                            } else {
                                dodge_imp
                            };
                            let mut initial_dodge_vel = Vec3A::new(
                                deadzone_dodge_dir.x * dodge_imp_x,
                                deadzone_dodge_dir.y * dodge_imp,
                                0.0,
                            );
                            initial_dodge_vel.x *=
                                ((max_speed_scale_x - 1.0) * forward_speed_ratio) + 1.0;
                            initial_dodge_vel.y *= ((flip::SIDE_IMPULSE_MAX_SPEED_SCALE - 1.0)
                                * forward_speed_ratio)
                                + 1.0;
                            let forward_dir_2d = dodge_direction(axes_fwd);
                            let right_dir_2d = Vec3A::new(-forward_dir_2d.y, forward_dir_2d.x, 0.0);
                            let final_delta_vel = initial_dodge_vel.x * forward_dir_2d
                                + initial_dodge_vel.y * right_dir_2d;
                            let impulse_bt = final_delta_vel * UU_TO_BT;
                            self.lin_vel += impulse_bt * INV_MASS;
                            limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                        }
                    } else {
                        if cfg.three_wheels {
                            self.ang_vel += three_wheel_jump_torque_delta(
                                self.pos_bt,
                                tick_start_basis,
                                cfg.inv_inertia_local,
                                axes,
                            );
                        }
                        let jump_impulse = (axes_up * (jump::IMMEDIATE_FORCE * MASS)) * UU_TO_BT;
                        self.lin_vel += jump_impulse * INV_MASS;
                        limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                        state.has_double_jumped = true;
                    }
                }
            }
            if state.is_flipping {
                let flip_time_pre = state.flip_time;
                let still_flipping = state.has_flipped && flip_time_pre < flip::TORQUE_TIME;
                state.is_flipping = still_flipping;
                state.flip_time = if still_flipping {
                    flip_time_pre + TICK_TIME
                } else {
                    TICK_TIME
                };
                !still_flipping
            } else {
                state.flip_time += TICK_TIME;
                false
            }
        };

        if state.is_jumping {
            self.jump_inactive = 0.0;
        } else {
            self.jump_inactive += TICK_TIME;
        }

        let wheel_forward_speed_uu = if self.lin_vel == lin_vel_before_jump {
            forward_speed_uu
        } else if EXACT {
            tick_forward.dot(quantize_vel_ue3(
                self.lin_vel * BT_TO_UU,
                quantize::VEL_SCALE,
            ))
        } else {
            tick_forward.dot(self.lin_vel * BT_TO_UU)
        };

        // 3b. `update_wheel_controls`.
        let handbrake_delta = if state.controls.handbrake {
            drive::POWERSLIDE_RISE_RATE
        } else {
            -drive::POWERSLIDE_FALL_RATE
        } * TICK_TIME;
        state.handbrake_val = (state.handbrake_val + handbrake_delta).clamp(0.0, 1.0);

        let proc_throttle = quant_throttle;
        let proc_steer = quant_steer;
        let real_throttle = proc_throttle;
        let abs_forward_speed_uu = wheel_forward_speed_uu.abs();
        let mut real_brake = 0.0f32;
        let mut engine_throttle = real_throttle;
        if !state.controls.handbrake {
            if real_throttle.abs() > drive::THROTTLE_DEADZONE {
                if abs_forward_speed_uu > drive::STOPPING_FORWARD_VEL
                    && real_throttle.signum() != wheel_forward_speed_uu.signum()
                {
                    real_brake = 1.0;
                    if abs_forward_speed_uu > drive::BRAKING_NO_THROTTLE_SPEED_THRESH {
                        engine_throttle = 0.0;
                    }
                }
            } else {
                engine_throttle = 0.0;
                real_brake = if abs_forward_speed_uu < drive::STOPPING_FORWARD_VEL {
                    1.0
                } else {
                    drive::COASTING_BRAKE_FACTOR
                };
            }
        }
        const ENGINE_FORCE_UU: f32 = 288_000.0;
        const BRAKE_FORCE_UU: f32 = 10_500.0;
        let drive_speed_scale = if engine_throttle != 0.0 {
            DRIVE_SPEED_TORQUE_FACTOR.get_output(wheel_forward_speed_uu)
        } else {
            1.0
        };
        let drive_engine_force =
            ((drive_speed_scale * (engine_throttle * ENGINE_FORCE_UU)) * 0.25) * UU_TO_BT;
        let drive_brake_force = ((real_brake * BRAKE_FORCE_UU) * 0.25) * UU_TO_BT;
        let steer_angle = if proc_steer == 0.0 {
            0.0
        } else if let Some((steer_deg, ps_deg)) = cfg.stock_steer_deg {
            let mut angle = steer_deg.get_output(abs_forward_speed_uu);
            if state.handbrake_val != 0.0 {
                angle += (ps_deg.get_output(abs_forward_speed_uu) - angle) * state.handbrake_val;
            }
            (angle * proc_steer).to_radians()
        } else {
            let mut angle = cfg.steer_angle_curve.get_output(abs_forward_speed_uu);
            if state.handbrake_val != 0.0 {
                let ps = cfg
                    .powerslide_steer_angle_curve
                    .get_output(abs_forward_speed_uu);
                angle += (ps - angle) * state.handbrake_val;
            }
            angle * proc_steer
        };

        // 3c. Sticky force (`prior_up`).
        let prior_up = if self.sticky_gate_prev {
            let sum = surface.sum_prior_normals(self.world_wheels_prev);
            Some(sum.try_normalize().unwrap_or(self.rot_mat.z_axis))
        } else if is_on_ground {
            let hits = state.wheels_with_contact();
            let has_world = hits
                .iter()
                .flatten()
                .any(|hit| hit.user_info == UserInfoType::None);
            has_world.then(|| {
                let sum = hits
                    .iter()
                    .flatten()
                    .map(|hit| hit.hit_normal)
                    .sum::<Vec3A>();
                sum.try_normalize().unwrap_or(self.rot_mat.z_axis)
            })
        } else {
            None
        };
        if let Some(upwards_dir) = prior_up {
            let full_stick =
                proc_throttle != 0.0 || abs_forward_speed_uu > drive::STOPPING_FORWARD_VEL;
            let sticky_base = if cfg.three_wheels { 0.0 } else { 0.5 };
            let sticky_full = if cfg.three_wheels {
                1.5
            } else {
                sticky_base + 1.0
            };
            let sticky_target = if full_stick { sticky_full } else { sticky_base };
            let sticky_force_scale =
                upwards_dir.z.abs() * (sticky_base - sticky_target) + sticky_target;
            let sticky_accel = -GRAVITY_Z.abs() * sticky_force_scale;
            linear_force += ((upwards_dir * sticky_accel) * UU_TO_BT) * MASS;
        }

        // 3d. `update_air_torque`.
        if !is_on_ground {
            let allow_dodge = num_wheels_prev < 3;
            let allow_air = num_wheels_prev == 0;
            let lead_torque = if cfg.three_wheels && allow_air && state.is_boosting {
                three_wheel_air_torque(self.pos_bt, axes)
            } else {
                Vec3A::ZERO
            };
            let flip_world_torque =
                if state.is_flipping && allow_dodge && state.flip_rel_torque != Vec3A::ZERO {
                    let rel_dodge_torque = state.flip_rel_torque;
                    let mut pitch_scale = 1.0;
                    if rel_dodge_torque.y != 0.0
                        && state.controls.pitch != 0.0
                        && rel_dodge_torque.y.signum() == state.controls.pitch.signum()
                        && prev_flip_time >= flip::PITCH_CANCEL_GATE_MIN_TIME
                    {
                        pitch_scale =
                            1.0 - quantize_axis_input(-state.controls.pitch).abs().min(1.0);
                    }
                    let mut dodge_torque = round_ties_even_vec3a(Vec3A::new(
                        rel_dodge_torque.x * flip::TORQUE.x,
                        rel_dodge_torque.y * flip::TORQUE.y,
                        0.0,
                    ));
                    dodge_torque.y *= pitch_scale;
                    Some(
                        (dodge_torque.y * axes_right + dodge_torque.x * axes_fwd)
                            + dodge_torque.z * axes_up,
                    )
                } else {
                    None
                };

            if allow_air {
                let inputs = quantize_axis_inputs(state.controls.pyr());
                let pitch_locked = prev_is_flipping
                    || state.is_flipping
                    || ((state.has_flipped || self.flip_clock_started)
                        && prev_flip_time < flip::PITCHLOCK_EXTRA_TIME);
                let pitch_torque_scale = if pitch_locked { 0.0 } else { 1.0 };
                accum_ang_vel += if EXACT {
                    air_control_ang_delta(
                        self.inv_inertia_world,
                        axes,
                        state.phys.ang_vel,
                        inputs,
                        pitch_torque_scale,
                        lead_torque,
                        flip_world_torque.unwrap_or(Vec3A::ZERO),
                    )
                } else {
                    air_control_ang_delta_fast(
                        axes,
                        state.phys.ang_vel,
                        inputs,
                        pitch_torque_scale,
                        lead_torque,
                        flip_world_torque.unwrap_or(Vec3A::ZERO),
                    )
                };

                let throttle_scale = if state.is_boosting {
                    1.0
                } else {
                    quant_throttle
                };
                if throttle_scale != 0.0 {
                    linear_force += ((axes_fwd * (drive::THROTTLE_AIR_ACCEL * MASS))
                        * throttle_scale)
                        * UU_TO_BT;
                }
            } else if let Some(flip_torque) = flip_world_torque {
                accum_ang_vel += if EXACT {
                    world_torque_ang_delta(self.inv_inertia_world, flip_torque)
                } else {
                    flip_torque * TICK_TIME
                };
            }
        }

        // 3e. `update_auto_roll` (partial 1-3 wheel world contact, 4-wheel cars only).
        let world_wheels = usize::from(self.world_wheels_prev);
        let mut accum_lin_vel = Vec3A::ZERO;
        if quant_throttle != 0.0
            && !cfg.three_wheels
            && !state.is_flipping
            && !flip_ended
            && world_wheels > 0
            && world_wheels < 4
            && self.sticky_gate_prev
        {
            let ground_up_dir = prior_up.unwrap();
            let ground_down_dir = -ground_up_dir;
            let cross_right = ground_up_dir.cross(axes_fwd);
            let cross_fwd = ground_down_dir.cross(cross_right);
            let right_dot = axes_right.dot(cross_right).clamp(0.0, 1.0);
            let forward_dot = axes_fwd.dot(cross_fwd).clamp(0.0, 1.0);
            let forward_axis = if axes_right.dot(ground_up_dir) >= 0.0 {
                -axes_fwd
            } else {
                axes_fwd
            };
            let right_axis = if axes_fwd.dot(ground_up_dir) < 0.0 {
                -axes_right
            } else {
                axes_right
            };
            let right_factor = (1.0 - right_dot) * autoroll::TORQUE;
            let forward_factor = (1.0 - forward_dot) * autoroll::TORQUE;
            let torque = forward_factor * right_axis + right_factor * forward_axis;
            accum_lin_vel += ground_down_dir * const { autoroll::FORCE * UU_TO_BT * TICK_TIME };
            accum_ang_vel +=
                torque_delta_transposed(tick_start_basis, cfg.inv_inertia_local, torque)
                    * TICK_TIME;
        }

        // 3f. `update_boost`.
        let mut apply_boost = false;
        if state.is_boosting {
            let amount = (self.reconciled_boost_amount(state.boost) - BOOST_COST).max(0.0);
            self.boost_amount = amount;
            state.boost = amount * 100.0;
            let depleted = state.boost == 0.0;
            let latch_expired = !state.controls.boost && state.boosting_time >= boost::MIN_TIME;
            if depleted || latch_expired {
                state.is_boosting = false;
                state.boosting_time = 0.0;
                state.time_since_boosted += TICK_TIME;
            } else {
                state.is_boosting = true;
                state.boosting_time += TICK_TIME;
                state.time_since_boosted = 0.0;
                apply_boost = true;
            }
        } else if state.controls.boost && state.boost > 0.0 {
            state.is_boosting = true;
            state.boosting_time += TICK_TIME;
            state.time_since_boosted = 0.0;
            apply_boost = true;
        } else {
            state.is_boosting = false;
            state.boosting_time = 0.0;
            state.time_since_boosted += TICK_TIME;
        }
        if apply_boost {
            linear_force += (tick_forward * (boost::ACCEL_GROUND * MASS)) * UU_TO_BT;
        }
        if state.boost < 0.0 || state.boost > boost::MAX {
            self.boost_amount = state.boost.clamp(0.0, boost::MAX) / 100.0;
            state.boost = self.boost_amount * 100.0;
            if state.boost > boost::MAX {
                state.boost = boost::MAX;
            }
        }

        // 3g. `bullet_vehicle.update` against `surface` (array order 0..4).
        let chassis_trans = Affine3A {
            matrix3: self.rot_mat,
            translation: self.pos_bt,
        };
        let chassis_translation = self.pos_bt;
        let chassis_right = self.rot_mat.y_axis;
        let chassis_up = self.rot_mat.z_axis;
        let mut sources = [Vec3A::ZERO; 4];
        let mut targets = [Vec3A::ZERO; 4];
        for i in 0..4 {
            let hp = chassis_trans.transform_point3a(cfg.wheel_conn_cs[i]);
            sources[i] = hp;
            targets[i] = hp - (chassis_up * cfg.wheel_ray_len[i]);
        }
        let Some(hits) = surface.cast_wheel_rays(self.pos_bt, cfg, &sources, &targets) else {
            return false;
        };

        let mut wheel_bools = [false; 4];
        let mut num_wheels_in_contact = 0u8;
        let mut w_normal = [Vec3A::ZERO; 4];
        let mut w_sus_rel_vel = [0.0f32; 4];

        if hits[0].is_some() || hits[1].is_some() || hits[2].is_some() || hits[3].is_some() {
            let mut w_offset = [Vec3A::ZERO; 4];
            let mut w_axle = [Vec3A::ZERO; 4];
            let mut w_vel_cp = [Vec3A::ZERO; 4];
            let mut w_sus_len = [0.0f32; 4];
            let mut w_inv_dot = [0.0f32; 4];
            let mut w_extra_pb = [0.0f32; 4];
            let mut w_lat_f = [1.0f32; 4];
            let mut w_long_f = [1.0f32; 4];

            let mut front_axle_cached: Option<Vec3A> = None;

            for i in 0..4 {
                let Some(hit) = hits[i] else {
                    continue;
                };
                let cp = hit.point;
                let cn = hit.normal;
                w_normal[i] = cn;
                wheel_bools[i] = true;
                num_wheels_in_contact += 1;
                let axle_dir = if i < 2 {
                    *front_axle_cached.get_or_insert_with(|| {
                        if EXACT {
                            steered_right_column_exact(chassis_up, chassis_right, steer_angle)
                        } else {
                            steered_right_column_fast(chassis_up, chassis_right, steer_angle)
                        }
                    })
                } else {
                    chassis_right
                };
                w_axle[i] = axle_dir;

                let wheel_trace_len_sq = (sources[i] - cp).dot(chassis_up);
                let rel_pos = cp - chassis_translation;
                w_offset[i] = rel_pos;
                let vel_cp = self.lin_vel + self.ang_vel.cross(rel_pos);
                w_vel_cp[i] = vel_cp;
                let proj_vel = cn.dot(vel_cp);
                let denom = cn.dot(chassis_up);
                let (sus_rel_vel, inv_denom) = if denom > 0.1 {
                    let inv = 1.0 / denom;
                    (proj_vel * inv, inv)
                } else {
                    (0.0, 10.0)
                };
                w_sus_rel_vel[i] = sus_rel_vel;
                w_inv_dot[i] = inv_denom;
                w_sus_len[i] = (wheel_trace_len_sq - cfg.wheel_radius[i]).min(cfg.wheel_max_sus[i]);

                if wheel_trace_len_sq < cfg.wheel_pushback_thresh[i] {
                    let distance = wheel_trace_len_sq - cfg.wheel_pushback_thresh[i];
                    let positional_error = WHEEL_PUSHBACK_ERP * -distance / TICK_TIME;
                    let vel_error = -proj_vel;
                    let torque_axis = rel_pos.cross(cn);
                    let vec = (self.inv_inertia_world * torque_axis).cross(rel_pos);
                    let jac_diag_ab_inv = 1.0 / (INV_MASS + cn.dot(vec));
                    let normal_impulse =
                        (positional_error * jac_diag_ab_inv + vel_error * jac_diag_ab_inv).max(0.0);
                    w_extra_pb[i] = normal_impulse / 4.0;
                }

                // `refresh_friction_curves`.
                let long_dir = axle_dir.cross(cn);
                let wheel_delta = sources[i] - chassis_translation;
                let cross_vec = (self.ang_vel.cross(wheel_delta) + self.lin_vel) * BT_TO_UU;
                let base_friction = cross_vec.dot(axle_dir).abs();
                let f_in = if base_friction > 5.0 {
                    base_friction / (cross_vec.dot(long_dir).abs() + base_friction)
                } else {
                    0.0
                };
                let mut lat_f = if cfg.three_wheels {
                    curves::LAT_FRICTION_THREEWHEEL
                } else {
                    curves::LAT_FRICTION
                }
                .get_output(f_in);
                let mut long_f = 1.0f32;
                if state.handbrake_val != 0.0 {
                    lat_f *= 1.0
                        + (curves::HANDBRAKE_LAT_FRICTION_FACTOR.get_output(f_in) - 1.0)
                            * state.handbrake_val;
                    long_f *= 1.0
                        + (curves::HANDBRAKE_LONG_FRICTION_FACTOR.get_output(f_in) - 1.0)
                            * state.handbrake_val;
                }
                if quant_throttle == 0.0 {
                    let non_sticky_scale = curves::NON_STICKY_FRICTION_FACTOR.get_output(cn.z);
                    lat_f *= non_sticky_scale;
                    long_f *= non_sticky_scale;
                }
                w_lat_f[i] = lat_f;
                w_long_f[i] = long_f;
            }

            let drive_engine_force = if num_wheels_in_contact < 3 {
                drive_engine_force / 4.0
            } else {
                drive_engine_force
            };

            // 1. Suspension impulses in array order `0..4`.
            for i in 0..4 {
                if !wheel_bools[i] {
                    continue;
                }
                let force = (cfg.wheel_rest[i] - w_sus_len[i])
                    * bullet_vehicle::SUSPENSION_STIFFNESS
                    * w_inv_dot[i];
                let damp_scale = if w_sus_rel_vel[i] < 0.0 {
                    bullet_vehicle::WHEELS_DAMPING_COMPRESSION
                } else {
                    bullet_vehicle::WHEELS_DAMPING_RELAXATION
                };
                let wheels_sus = (force - (damp_scale * w_sus_rel_vel[i])) * cfg.wheel_sus_scale[i];
                if wheels_sus <= 0.0 {
                    continue;
                }
                let base_force_scale = wheels_sus * TICK_TIME + w_extra_pb[i];
                let f = w_normal[i] * base_force_scale;
                self.lin_vel += f * INV_MASS;
                self.ang_vel += self
                    .inv_inertia_world
                    .transpose_mul_vec3a(w_offset[i].cross(f));
            }

            // 2. Compute friction impulses in array order `0..4` (after all suspension impulses).
            let dt_scale = TICK_TIME * FRICTION_SCALE;
            let lin = self.lin_vel;
            let ang = self.ang_vel;
            let mut w_imp = [Vec3A::ZERO; 4];
            for i in 0..4 {
                if !wheel_bools[i] {
                    continue;
                }
                let axle_dir = w_axle[i];
                let forward_dir = w_normal[i].cross(axle_dir).normalize_or_zero();

                let rel_pos = w_offset[i];
                let ang_cross_rel = Vec3A::new(
                    ang.y * rel_pos.z - ang.z * rel_pos.y,
                    ang.z * rel_pos.x - ang.x * rel_pos.z,
                    ang.x * rel_pos.y - ang.y * rel_pos.x,
                );
                let rel_cross_normal = Vec3A::new(
                    rel_pos.y * axle_dir.z - rel_pos.z * axle_dir.y,
                    rel_pos.z * axle_dir.x - rel_pos.x * axle_dir.z,
                    rel_pos.x * axle_dir.y - rel_pos.y * axle_dir.x,
                );
                let vel = lin + ang_cross_rel;
                let aj = self.rot_mat.transpose_mul_vec3a(rel_cross_normal);
                let weighted = (cfg.inv_inertia_local * aj) * aj;
                let a_diag = INV_MASS + ((weighted.x + weighted.y) + weighted.z);
                let out_rel_vel = axle_dir.dot(vel);
                let side_impulse = (-0.2 * out_rel_vel) * (1.0 / a_diag);

                let rolling_friction = if drive_engine_force == 0.0 {
                    if drive_brake_force == 0.0 {
                        0.0
                    } else {
                        const ROLLING_FRICTION_SCALE: f32 = 113.73963;
                        let rel_vel = w_vel_cp[i].dot(forward_dir);
                        (-rel_vel * ROLLING_FRICTION_SCALE)
                            .clamp(-drive_brake_force, drive_brake_force)
                            * dt_scale
                    }
                } else {
                    -drive_engine_force * TICK_TIME
                };
                let roll = rolling_friction * w_long_f[i];
                let side = (side_impulse * dt_scale) * w_lat_f[i];
                w_imp[i] = forward_dir * roll + axle_dir * side;
            }

            // 3. Apply friction impulses in array order `0..4`.
            for i in 0..4 {
                if !wheel_bools[i] {
                    continue;
                }
                let impulse = w_imp[i];
                if (impulse.x * impulse.x + impulse.y * impulse.y) + impulse.z * impulse.z == 0.0 {
                    continue;
                }
                let contact_offset = w_offset[i];
                let contact_up_dot = chassis_up.dot(contact_offset);
                let mut wheel_rel_pos = contact_offset - chassis_up * contact_up_dot;
                if cfg.three_wheels {
                    wheel_rel_pos -= chassis_up * (4.0 * UU_TO_BT);
                }
                self.lin_vel += impulse * INV_MASS;
                self.ang_vel += self
                    .inv_inertia_world
                    .transpose_mul_vec3a(wheel_rel_pos.cross(impulse));
            }
        }

        // 3h. Combined linear force + auto-flip speed cap.
        let total_force = (linear_force + jump_force) + GRAVITY_FORCE;
        if total_force != Vec3A::ZERO {
            accum_lin_vel += (total_force * INV_MASS) * TICK_TIME;
        }
        if state.is_auto_flipping {
            self.ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
        }

        // 3i. `update_contact_state` + flat-ground jump re-arm.
        let now_on_ground = num_wheels_in_contact >= 3;
        state.set_contact_flags(now_on_ground, wheel_bools);
        self.sticky_gate_prev = num_wheels_in_contact > 0;
        self.world_wheels_prev = num_wheels_in_contact;
        surface.record_hits(&hits);

        if state.has_jumped && !state.is_jumping && now_on_ground {
            let flat_ground =
                (0..4).any(|i| wheel_bools[i] && w_normal[i].z > jump::FLAT_GROUND_NORMAL_Z);
            if flat_ground {
                if self.jump_elapsed >= jump::GROUND_REARM_TIME {
                    state.has_jumped = false;
                } else if self.jump_elapsed_unknown {
                    return false;
                }
            }
        }
        if state.is_jumping || state.has_jumped {
            self.jump_elapsed += TICK_TIME;
        } else {
            self.jump_elapsed = 0.0;
            self.jump_elapsed_unknown = false;
        }

        // 4. Bullet step (0 contact manifolds, gravity already in total_force).
        self.lin_vel += accum_lin_vel;
        self.ang_vel += accum_ang_vel;
        self.pos_bt += self.lin_vel * TICK_TIME;
        if EXACT {
            integrate_orientation_inline(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        } else {
            integrate_orientation_fast(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        }
        self.inv_inertia_world = world_inverse_inertia(self.rot_mat, cfg.inv_inertia_local);

        // 5. Post-tick update + finish_physics_tick.
        state.phys.rot_mat = self.rot_mat;
        let vel_uu = self.lin_vel * BT_TO_UU;
        let speed_squared = vel_uu.length_squared();
        if state.is_supersonic {
            if speed_squared >= START_SPEED_SQ {
                state.supersonic_grace_timer = 0.0;
            } else if speed_squared < MAINTAIN_MIN_SPEED_SQ {
                state.is_supersonic = false;
                state.supersonic_grace_timer = 0.0;
            } else {
                state.supersonic_grace_timer += TICK_TIME;
                if state.supersonic_grace_timer >= supersonic::MAINTAIN_MAX_TIME {
                    state.is_supersonic = false;
                    state.supersonic_grace_timer = 0.0;
                }
            }
        } else if speed_squared >= START_SPEED_SQ {
            state.is_supersonic = true;
            state.supersonic_grace_timer = 0.0;
        } else {
            state.supersonic_grace_timer = 0.0;
        }

        if state.has_jumped && !state.is_jumping && now_on_ground && state.air_time > 0.0 {
            let mut n_contacts = 0usize;
            let mut all_extending = true;
            for i in 0..4 {
                if wheel_bools[i] {
                    n_contacts += 1;
                    if w_sus_rel_vel[i] <= 1.0 {
                        all_extending = false;
                        break;
                    }
                }
            }
            if !(n_contacts != 0 && all_extending) {
                state.has_jumped = false;
            }
        } else if state.has_jumped
            && !state.is_jumping
            && now_on_ground
            && state.jump_ticks > jump::SETTLED_REARM_TICKS
        {
            state.has_jumped = false;
        }

        state.bump_cooldown_timer = (state.bump_cooldown_timer - TICK_TIME).max(0.0);
        state.set_prev_controls(state.controls);
        state.phys.pos = self.pos_bt * BT_TO_UU;
        state.phys.vel = vel_uu;
        state.phys.ang_vel = self.ang_vel;

        surface.check_end_pose(state.phys.pos, vel_uu, self.ang_vel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hitbox::Hitbox;
    use rocketsim::{
        Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, DemoMode, GameMode, Team,
    };

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + (hi - lo) * u
        }
        fn bool(&mut self, p: f32) -> bool {
            self.f32(0.0, 1.0) < p
        }
    }

    fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
            "{label}: fast={a:?} vs rocketsim={b:?}"
        );
    }

    fn assert_car_bit_exact(a: &CarState, b: &CarState, tag: &str) {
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
        assert_eq!(a.is_on_ground(), b.is_on_ground(), "{tag} is_on_ground");
        assert_eq!(
            a.wheels_with_contact().map(|w| w.is_some()),
            b.wheels_with_contact().map(|w| w.is_some()),
            "{tag} wheels_with_contact"
        );
        assert_eq!(a.has_jumped, b.has_jumped, "{tag} has_jumped");
        assert_eq!(
            a.has_double_jumped, b.has_double_jumped,
            "{tag} has_double_jumped"
        );
        assert_eq!(a.has_flipped, b.has_flipped, "{tag} has_flipped");
        assert_vec_bits(
            a.flip_rel_torque,
            b.flip_rel_torque,
            &format!("{tag} flip_rel_torque"),
        );
        assert_eq!(a.jump_ticks, b.jump_ticks, "{tag} jump_ticks");
        assert_eq!(
            a.flip_time.to_bits(),
            b.flip_time.to_bits(),
            "{tag} flip_time"
        );
        assert_eq!(a.is_flipping, b.is_flipping, "{tag} is_flipping");
        assert_eq!(a.is_jumping, b.is_jumping, "{tag} is_jumping");
        assert_eq!(
            a.jump_hold_broken, b.jump_hold_broken,
            "{tag} jump_hold_broken"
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
    }

    #[test]
    fn fast_plane_car_is_bit_exact_to_rocketsim_soccar() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_plane test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let mut rng = Lcg(0xfeed_face_cafe_beef);
        let hitboxes = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Plank,
            Hitbox::Breakout,
            Hitbox::Hybrid,
            Hitbox::Merc,
            Hitbox::Psyclops,
        ];
        let mut total_checked_ticks = 0usize;
        let mut wall_checked_ticks = 0usize;
        let mut ceiling_checked_ticks = 0usize;

        for (h_idx, &hb) in hitboxes.iter().enumerate() {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, hb.config());
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();
            let fast_cfg = FastPlaneConfig::new(hb.config());

            for trial in 0..80 {
                let plane = match trial % 8 {
                    0..=4 => FlatPlane::Floor,
                    5 => FlatPlane::LeftWall,
                    6 => FlatPlane::RightWall,
                    _ => FlatPlane::Ceiling,
                };
                let mut st = CarState::DEFAULT;
                let (pos, rot, vel) = match plane {
                    FlatPlane::Floor => {
                        let yaw = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let pitch = rng.f32(-0.22, 0.22);
                        let roll = rng.f32(-0.22, 0.22);
                        let z = if rng.bool(0.75) {
                            rng.f32(15.0, 26.0)
                        } else {
                            rng.f32(26.0, 120.0)
                        };
                        (
                            Vec3A::new(rng.f32(-2000.0, 2000.0), rng.f32(-2500.0, 2500.0), z),
                            Mat3A::from_euler(glam::EulerRot::ZYX, yaw, pitch, roll),
                            Vec3A::new(
                                rng.f32(-2000.0, 2000.0),
                                rng.f32(-2000.0, 2000.0),
                                rng.f32(-120.0, 80.0),
                            ),
                        )
                    }
                    FlatPlane::LeftWall => {
                        let up = Vec3A::X;
                        let ang = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let fwd = Vec3A::new(0.0, ang.cos(), ang.sin());
                        let right = up.cross(fwd);
                        (
                            Vec3A::new(
                                -4096.0 + rng.f32(16.0, 24.0),
                                rng.f32(-2000.0, 2000.0),
                                rng.f32(600.0, 1100.0),
                            ),
                            Mat3A::from_cols(fwd, right, up),
                            Vec3A::new(
                                rng.f32(-20.0, 20.0),
                                rng.f32(-1400.0, 1400.0),
                                rng.f32(-400.0, 800.0),
                            ),
                        )
                    }
                    FlatPlane::RightWall => {
                        let up = Vec3A::NEG_X;
                        let ang = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let fwd = Vec3A::new(0.0, ang.cos(), ang.sin());
                        let right = up.cross(fwd);
                        (
                            Vec3A::new(
                                4096.0 - rng.f32(16.0, 24.0),
                                rng.f32(-2000.0, 2000.0),
                                rng.f32(600.0, 1100.0),
                            ),
                            Mat3A::from_cols(fwd, right, up),
                            Vec3A::new(
                                rng.f32(-20.0, 20.0),
                                rng.f32(-1400.0, 1400.0),
                                rng.f32(-400.0, 800.0),
                            ),
                        )
                    }
                    FlatPlane::Ceiling => {
                        let up = Vec3A::NEG_Z;
                        let ang = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let fwd = Vec3A::new(ang.cos(), ang.sin(), 0.0);
                        let right = up.cross(fwd);
                        (
                            Vec3A::new(
                                rng.f32(-2000.0, 2000.0),
                                rng.f32(-2500.0, 2500.0),
                                2048.0 - rng.f32(16.0, 24.0),
                            ),
                            Mat3A::from_cols(fwd, right, up),
                            Vec3A::new(
                                rng.f32(-1500.0, 1500.0),
                                rng.f32(-1500.0, 1500.0),
                                rng.f32(-20.0, 20.0),
                            ),
                        )
                    }
                };
                st.phys.pos = pos;
                st.phys.rot_mat = rot;
                st.phys.vel = vel;
                st.phys.ang_vel =
                    Vec3A::new(rng.f32(-2.0, 2.0), rng.f32(-2.0, 2.0), rng.f32(-3.0, 3.0));
                let w_flags = [rng.bool(0.7), rng.bool(0.7), rng.bool(0.7), rng.bool(0.7)];
                let gnd = w_flags.iter().filter(|&&w| w).count() >= 3;
                st.set_contact_flags(gnd, w_flags);
                st.boost = if rng.bool(0.15) {
                    0.0
                } else {
                    rng.f32(0.0, 100.0)
                };
                st.is_boosting = st.boost > 0.0 && rng.bool(0.4);
                st.boosting_time = if st.is_boosting {
                    rng.f32(0.0, 0.2)
                } else {
                    0.0
                };
                st.handbrake_val = rng.f32(0.0, 1.0);
                st.is_supersonic = rng.bool(0.3);
                st.supersonic_grace_timer = if st.is_supersonic {
                    rng.f32(0.0, 0.9)
                } else {
                    0.0
                };
                st.has_jumped = if gnd { rng.bool(0.2) } else { rng.bool(0.6) };
                st.is_jumping = st.has_jumped && rng.bool(0.3);
                st.jump_ticks = if st.is_jumping {
                    (rng.next_u32() % 20) + 1
                } else {
                    rng.next_u32() % 30
                };
                st.jump_hold_broken = rng.bool(0.2);
                st.has_flipped = st.has_jumped && !st.is_jumping && rng.bool(0.3);
                st.is_flipping = st.has_flipped && rng.bool(0.6);
                st.flip_time = if !st.has_flipped && !st.is_flipping && rng.bool(0.35) {
                    // Explicitly cover RocketSim 0.4.0's unstarted flip clock (`flip_time == 0.0`).
                    0.0
                } else {
                    rng.f32(0.0, 0.9)
                };
                if st.has_flipped {
                    let ang = rng.f32(0.0, std::f32::consts::TAU);
                    st.flip_rel_torque = Vec3A::new(ang.cos(), ang.sin(), 0.0);
                }
                st.air_time = if gnd { 0.0 } else { rng.f32(0.0, 1.5) };
                st.air_time_since_jump = if st.has_jumped && !st.is_jumping {
                    rng.f32(0.0, 1.2)
                } else {
                    0.0
                };
                let prev_c = CarControls {
                    jump: rng.bool(0.2),
                    boost: st.is_boosting,
                    handbrake: rng.bool(0.2),
                    ..CarControls::default()
                };
                st.set_prev_controls(prev_c);

                arena.clear_persistent_manifolds();
                arena.reset_car_transient_contacts(0);
                arena.seed_car_state(0, st);
                arena.refresh_car_sticky_gate(0);
                let mut fast = FastPlaneCar::new(st, &fast_cfg, plane);

                let mut ctrl = CarControls {
                    throttle: rng.f32(-1.0, 1.0),
                    steer: rng.f32(-1.0, 1.0),
                    pitch: rng.f32(-1.0, 1.0),
                    yaw: rng.f32(-1.0, 1.0),
                    roll: rng.f32(-1.0, 1.0),
                    jump: false,
                    boost: rng.bool(0.4),
                    handbrake: rng.bool(0.25),
                };
                for tick in 0..40 {
                    if rng.bool(0.15) {
                        ctrl.throttle = if rng.bool(0.2) {
                            0.0
                        } else {
                            rng.f32(-1.0, 1.0)
                        };
                        ctrl.steer = rng.f32(-1.0, 1.0);
                        ctrl.boost = rng.bool(0.4);
                        ctrl.handbrake = rng.bool(0.25);
                    }
                    if rng.bool(0.08) {
                        ctrl.jump = !ctrl.jump;
                    }
                    if !fast.step_tick(&fast_cfg, ctrl) {
                        break;
                    }
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    let tag = format!("hb={h_idx} trial={trial} plane={plane:?} tick={tick}");
                    assert_car_bit_exact(&fast.state, arena.get_car_state(0), &tag);
                    total_checked_ticks += 1;
                    if matches!(plane, FlatPlane::LeftWall | FlatPlane::RightWall) {
                        wall_checked_ticks += 1;
                    } else if plane == FlatPlane::Ceiling {
                        ceiling_checked_ticks += 1;
                    }
                }
            }
        }
        assert!(
            total_checked_ticks > 10_000,
            "too few ticks verified: {total_checked_ticks}"
        );
        assert!(
            wall_checked_ticks > 1_000,
            "too few wall ticks verified: {wall_checked_ticks}"
        );
        assert!(
            ceiling_checked_ticks > 500,
            "too few ceiling ticks verified: {ceiling_checked_ticks}"
        );
    }

    #[test]
    fn fast_plane_car_matches_ground_rearm_vs_jump_block_and_unknown_bailout() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_plane jump rearm test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
        cfg.mutators.demo_mode = DemoMode::Disabled;
        cfg.mutators.boost_pads_enabled = false;
        cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, Hitbox::Octane.config());
        let mut b = BallState::default();
        b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
        arena.set_ball_state(b);
        arena.sleep_ball();
        let fast_cfg = FastPlaneConfig::new(Hitbox::Octane.config());

        // Part 1: Tap-jump while downward velocity keeps all 4 wheels on the flat floor (no liftoff,
        // no chassis scrape): `has_jumped` re-arms at `GROUND_REARM_TIME` (0.0499 s = tick 6), while
        // `jump_blocked` blocks a second jump until `JUMP_BLOCK_TIME` (0.125 s = 15 inactive ticks).
        let mut st = CarState::DEFAULT;
        st.phys.pos = Vec3A::new(0.0, 0.0, 22.0);
        st.phys.vel = Vec3A::new(500.0, 0.0, -340.0);
        st.phys.rot_mat = Mat3A::IDENTITY;
        st.phys.ang_vel = Vec3A::ZERO;
        st.set_contact_flags(true, [true; 4]);
        st.flip_time = 0.0;

        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        arena.seed_car_state(0, st);
        arena.refresh_car_sticky_gate(0);
        let mut fast = FastPlaneCar::new(st, &fast_cfg, FlatPlane::Floor);

        let mut saw_rearm_while_blocked = false;
        let mut blocked_press_rejected = false;
        let mut later_press_succeeded = false;
        for tick in 0..30 {
            let jump = tick == 0 || tick == 10 || tick == 22;
            let ctrl = CarControls {
                throttle: 1.0,
                jump,
                ..CarControls::default()
            };
            assert!(
                fast.step_tick(&fast_cfg, ctrl),
                "expected FastPlaneCar to stay on Floor at tick {tick}"
            );
            arena.set_car_controls(0, ctrl);
            arena.step_tick();
            let rs = arena.get_car_state(0);
            assert_car_bit_exact(&fast.state, rs, &format!("rearm_block tick={tick}"));
            if tick < 22 {
                assert!(rs.is_on_ground(), "must remain grounded at tick {tick}");
            }
            if tick == 8 {
                assert!(!rs.has_jumped && !rs.is_jumping);
                assert!(fast.dyn_state.jump_blocked);
                saw_rearm_while_blocked = true;
            }
            if tick == 10 {
                // `has_jumped` was false, yet `jump_blocked` must reject the jump press!
                assert!(!rs.is_jumping && !rs.has_jumped);
                blocked_press_rejected = true;
            }
            if tick == 22 {
                assert!(rs.is_jumping && rs.has_jumped);
                later_press_succeeded = true;
            }
        }
        assert!(saw_rearm_while_blocked && blocked_press_rejected && later_press_succeeded);

        // Part 2: `jump_elapsed_unknown` bailout when seeded with `has_jumped && !is_jumping` on flat
        // ground (RocketSim's private `jump_elapsed` cannot be read from `CarState`).
        let mut unknown = CarState::DEFAULT;
        unknown.phys.pos = Vec3A::new(0.0, 0.0, 17.01);
        unknown.phys.vel = Vec3A::new(300.0, 0.0, 0.0);
        unknown.phys.rot_mat = Mat3A::IDENTITY;
        unknown.set_contact_flags(true, [true; 4]);
        unknown.has_jumped = true;
        unknown.is_jumping = false;
        unknown.jump_ticks = 4;
        let mut fast_unknown = FastPlaneCar::new(unknown, &fast_cfg, FlatPlane::Floor);
        assert!(fast_unknown.dyn_state.jump_elapsed_unknown);
        assert!(
            !fast_unknown.step_tick(&fast_cfg, CarControls::default()),
            "FastPlaneCar must bail out to Arena when jump_elapsed_unknown on flat ground"
        );
    }

    #[test]
    fn fast_plane_config_for_config_caches_stock_and_rejects_oversized_custom() {
        let stock = [
            CarBodyConfig::OCTANE,
            CarBodyConfig::DOMINUS,
            CarBodyConfig::PLANK,
            CarBodyConfig::BREAKOUT,
            CarBodyConfig::HYBRID,
            CarBodyConfig::MERC,
            CarBodyConfig::PSYCLOPS,
        ];
        for cfg in stock {
            let direct = FastPlaneConfig::new(cfg);
            let cached = FastPlaneConfig::for_config(cfg);
            assert!(direct.within_plane_margin);
            assert!(cached.within_plane_margin);
            assert_vec_bits(direct.inv_inertia_local, cached.inv_inertia_local, "inv_i");
            assert_vec_bits(direct.hitbox_offset_bt, cached.hitbox_offset_bt, "off");
            assert_vec_bits(
                direct.hitbox_support_half_bt,
                cached.hitbox_support_half_bt,
                "half",
            );
            assert_eq!(
                direct.contact_breaking_threshold.to_bits(),
                cached.contact_breaking_threshold.to_bits()
            );
            assert_eq!(
                direct.dodge_deadzone.to_bits(),
                cached.dodge_deadzone.to_bits()
            );
            assert_eq!(
                direct.wheel_ray_len.map(f32::to_bits),
                cached.wheel_ray_len.map(f32::to_bits)
            );
        }

        // Tuned preset keeps `preset() == Some(Dominus)` in RocketSim; must bypass stock cache.
        let tuned = CarBodyConfig::DOMINUS.with_dodge_deadzone(0.35);
        let tuned_cfg = FastPlaneConfig::for_config(tuned);
        assert_eq!(tuned_cfg.dodge_deadzone.to_bits(), 0.35f32.to_bits());
        assert!(tuned_cfg.within_plane_margin);

        // Oversized custom body exceeds `PLANE_CLEARANCE_UU` (122 UU) and must bail out cleanly.
        let giant = CarBodyConfig::OCTANE.with_hitbox_size(Vec3A::splat(300.0));
        let giant_cfg = FastPlaneConfig::for_config(giant);
        assert!(!giant_cfg.within_plane_margin);
        let mut st = CarState::DEFAULT;
        st.phys.pos = Vec3A::new(0.0, 0.0, 400.0);
        st.phys.rot_mat = Mat3A::IDENTITY;
        let mut fast = FastPlaneCar::new(st, &giant_cfg, FlatPlane::Floor);
        assert!(!fast.step_tick(&giant_cfg, CarControls::default()));
    }

    #[test]
    fn fast_plane_config_rejects_non_finite_and_negative_custom_fields() {
        for (idx, cfg) in STOCK_CAR_CONFIGS.into_iter().enumerate() {
            assert!(
                FastPlaneConfig::new(cfg).within_plane_margin,
                "stock preset {idx} direct config should be within plane margin"
            );
            assert!(
                FastPlaneConfig::for_config(cfg).within_plane_margin,
                "stock preset {idx} cached config should be within plane margin"
            );
        }

        let base = CarBodyConfig::OCTANE;
        let sz = base.hitbox_size();
        let off = base.hitbox_pos_offset();
        let fw = base.front_wheels();
        let bw = base.back_wheels();

        let bad_configs = [
            base.with_hitbox_size(Vec3A::NAN),
            base.with_hitbox_size(Vec3A::new(f32::NAN, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, f32::NAN, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, sz.y, f32::NAN)),
            base.with_hitbox_size(Vec3A::new(f32::INFINITY, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(-1.0, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, -1.0, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, sz.y, -1.0)),
            base.with_hitbox_size(Vec3A::new(0.0, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, 0.0, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, sz.y, 0.0)),
            base.with_hitbox_pos_offset(Vec3A::new(f32::NAN, off.y, off.z)),
            base.with_hitbox_pos_offset(Vec3A::new(off.x, f32::INFINITY, off.z)),
            base.with_front_wheels(rocketsim::WheelPairConfig {
                wheel_radius: f32::NAN,
                ..fw
            }),
            base.with_back_wheels(rocketsim::WheelPairConfig {
                wheel_radius: f32::NAN,
                ..bw
            }),
            base.with_front_wheels(rocketsim::WheelPairConfig {
                wheel_radius: -1.0,
                ..fw
            }),
            base.with_front_wheels(rocketsim::WheelPairConfig {
                suspension_rest_length: f32::NAN,
                ..fw
            }),
            base.with_back_wheels(rocketsim::WheelPairConfig {
                suspension_rest_length: f32::NAN,
                ..bw
            }),
            base.with_back_wheels(rocketsim::WheelPairConfig {
                suspension_rest_length: -1.0,
                ..bw
            }),
            base.with_front_wheels(rocketsim::WheelPairConfig {
                suspension_rest_length: f32::MAX,
                wheel_radius: f32::MAX,
                ..fw
            }),
            base.with_front_wheels(rocketsim::WheelPairConfig {
                connection_point_offset: Vec3A::new(
                    f32::NAN,
                    fw.connection_point_offset.y,
                    fw.connection_point_offset.z,
                ),
                ..fw
            }),
            base.with_back_wheels(rocketsim::WheelPairConfig {
                connection_point_offset: Vec3A::new(
                    bw.connection_point_offset.x,
                    bw.connection_point_offset.y,
                    f32::NAN,
                ),
                ..bw
            }),
            base.with_back_wheels(rocketsim::WheelPairConfig {
                connection_point_offset: Vec3A::new(
                    bw.connection_point_offset.x,
                    f32::INFINITY,
                    bw.connection_point_offset.z,
                ),
                ..bw
            }),
        ];
        for (idx, cfg) in bad_configs.into_iter().enumerate() {
            assert!(
                !FastPlaneConfig::new(cfg).within_plane_margin,
                "bad config {idx} must be rejected by FastPlaneConfig::new"
            );
            assert!(
                !FastPlaneConfig::for_config(cfg).within_plane_margin,
                "bad config {idx} must be rejected by FastPlaneConfig::for_config"
            );
        }
    }

    #[test]
    fn fast_plane_expanded_regions_are_bit_exact_to_rocketsim_soccar() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_plane expanded region test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        // Verify key newly unlocked positions across all 4 quadrants.
        let accept_q1: &[(FlatPlane, f32, f32, f32)] = &[
            // Back kickoff, inner/outer demo respawns, corner & side big pads, back center pad.
            (FlatPlane::Floor, 0.0, 4608.0, 17.0),
            (FlatPlane::Floor, 2304.0, 4608.0, 36.0),
            (FlatPlane::Floor, 2688.0, 4608.0, 36.0),
            (FlatPlane::Floor, 3072.0, 4096.0, 17.0),
            (FlatPlane::Floor, 3584.0, 0.0, 17.0),
            (FlatPlane::Floor, 0.0, 4240.0, 17.0),
            // Floor back strip, 12-gon corner diagonal, near-sidewall.
            (FlatPlane::Floor, 1800.0, 4750.0, 17.0),
            (FlatPlane::Floor, 2303.0, 4750.0, 17.0),
            (FlatPlane::Floor, 2500.0, 4698.0, 17.0),
            (FlatPlane::Floor, 2780.0, 4565.0, 17.0),
            (FlatPlane::Floor, 3200.0, 4146.0, 17.0),
            (FlatPlane::Floor, 3450.0, 3692.0, 17.0),
            (FlatPlane::Floor, 3589.0, 3414.0, 17.0),
            (FlatPlane::Floor, 3589.0, 1000.0, 17.0),
            // Goal line, inside goal mouth (overlapping `soccar_goal_floors()`), apron, goal air.
            (FlatPlane::Floor, 0.0, 5120.0, 17.0),
            (FlatPlane::Floor, 0.0, 5230.0, 17.0),
            (FlatPlane::Floor, 623.0, 5230.0, 17.0),
            (FlatPlane::Floor, 823.0, 4860.0, 17.0),
            (FlatPlane::Floor, 668.0, 5768.0, 250.0),
            (FlatPlane::Floor, 668.0, 5768.0, 370.0),
            // Elevated Floor Z-slabs.
            (FlatPlane::Floor, 3934.0, 3500.0, 200.0),
            (FlatPlane::Floor, 3100.0, 4700.0, 200.0),
            (FlatPlane::Floor, 1500.0, 4995.0, 200.0),
            (FlatPlane::Floor, 3952.0, 3620.0, 350.0),
            (FlatPlane::Floor, 3250.0, 4635.0, 350.0),
            (FlatPlane::Floor, 1500.0, 4995.0, 350.0),
            (FlatPlane::Floor, 3971.0, 3590.0, 800.0),
            (FlatPlane::Floor, 3250.0, 4638.0, 800.0),
            (FlatPlane::Floor, 1500.0, 4995.0, 800.0),
            (FlatPlane::Floor, 3957.0, 3620.0, 1400.0),
            (FlatPlane::Floor, 3250.0, 4628.0, 1400.0),
            (FlatPlane::Floor, 1500.0, 4980.0, 1400.0),
            (FlatPlane::Floor, 3860.0, 3655.0, 1600.0),
            (FlatPlane::Floor, 3100.0, 4645.0, 1600.0),
            (FlatPlane::Floor, 1500.0, 4884.0, 1600.0),
            // Ceiling corner diagonal & drop-off interior.
            (FlatPlane::Ceiling, 2635.0, 4208.0, 2031.0),
            (FlatPlane::Ceiling, 3000.0, 3844.0, 2031.0),
            (FlatPlane::Ceiling, 3347.0, 3260.0, 2031.0),
            (FlatPlane::Ceiling, 3347.0, 0.0, 2031.0),
            (FlatPlane::Ceiling, 0.0, 4211.0, 2031.0),
            (FlatPlane::Ceiling, 3250.0, 4638.0, 800.0),
        ];
        for &(plane, x, y, z) in accept_q1 {
            for sx in [-1.0f32, 1.0] {
                for sy in [-1.0f32, 1.0] {
                    let p = Vec3A::new(sx * x, sy * y, z);
                    assert!(plane.contains_pos(p), "{plane:?} should accept {p:?}");
                    if plane == FlatPlane::Floor || z > 1926.0 {
                        assert_eq!(select_plane_for_pos(p), Some(plane));
                    }
                }
            }
        }
        for &(plane, x, y, z) in &[
            (FlatPlane::LeftWall, -4079.0f32, 3201.0f32, 480.0f32),
            (FlatPlane::LeftWall, -4079.0, 3201.0, 1299.0),
            (FlatPlane::LeftWall, -3900.0, 3650.0, 800.0),
            (FlatPlane::LeftWall, -3500.0, 3500.0, 200.0),
            (FlatPlane::LeftWall, -3800.0, 3700.0, 1600.0),
            (FlatPlane::RightWall, 4079.0, 3201.0, 480.0),
            (FlatPlane::RightWall, 4079.0, 3201.0, 1299.0),
            (FlatPlane::RightWall, 3900.0, 3650.0, 800.0),
        ] {
            for sy in [-1.0f32, 1.0] {
                let p = Vec3A::new(x, sy * y, z);
                assert!(plane.contains_pos(p), "{plane:?} should accept {p:?}");
                if x.abs() >= 3974.0 {
                    assert_eq!(select_plane_for_pos(p), Some(plane));
                }
            }
        }

        // Verify just-outside and non-finite positions are rejected.
        for &(plane, x, y, z) in &[
            (FlatPlane::Floor, 3591.0f32, 0.0f32, 17.0f32),
            (FlatPlane::Floor, 1500.0, 4755.0, 17.0),
            (FlatPlane::Floor, 3200.0, 4150.0, 17.0),
            (FlatPlane::Floor, 0.0, 5235.0, 17.0),
            (FlatPlane::Floor, 630.0, 5200.0, 17.0),
            (FlatPlane::Floor, 830.0, 4850.0, 17.0),
            (FlatPlane::Floor, 3975.0, 0.0, 800.0),
            (FlatPlane::Floor, 0.0, 5000.0, 800.0),
            (FlatPlane::Floor, 0.0, 5775.0, 300.0),
            (FlatPlane::Ceiling, 3350.0, 0.0, 2031.0),
            (FlatPlane::Ceiling, 0.0, 4215.0, 2031.0),
            (FlatPlane::Ceiling, 3100.0, 3760.0, 2031.0),
            (FlatPlane::Ceiling, 0.0, 0.0, 120.0),
            (FlatPlane::LeftWall, -4079.0, 3205.0, 800.0),
            (FlatPlane::LeftWall, -4079.0, 0.0, 476.0),
            (FlatPlane::LeftWall, -4079.0, 0.0, 1303.0),
            (FlatPlane::RightWall, 4079.0, 3205.0, 800.0),
            (FlatPlane::RightWall, 4079.0, 0.0, 476.0),
            (FlatPlane::RightWall, 4079.0, 0.0, 1303.0),
        ] {
            assert!(
                !plane.contains_pos(Vec3A::new(x, y, z)),
                "{plane:?} must reject ({x}, {y}, {z})"
            );
        }
        assert!(select_plane_for_pos(Vec3A::NAN).is_none());
        assert!(select_plane_for_pos(Vec3A::INFINITY).is_none());

        // Multi-tick bit-exact parity across all 7 stock presets inside newly unlocked regions.
        let hitboxes = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Plank,
            Hitbox::Breakout,
            Hitbox::Hybrid,
            Hitbox::Merc,
            Hitbox::Psyclops,
        ];
        let scenarios: &[(FlatPlane, Vec3A)] = &[
            // Newly unlocked Floor near-goal back strip & kickoff/respawns.
            (FlatPlane::Floor, Vec3A::new(0.0, 4608.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(2250.0, 4710.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(2688.0, 4608.0, 36.0)),
            // Newly unlocked Floor goal mouth crossing into `soccar_goal_floors()` (|y| > 5141.63).
            (FlatPlane::Floor, Vec3A::new(0.0, 5130.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(580.0, 5200.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(790.0, 4830.0, 21.0)),
            // Newly unlocked Floor 45-deg corners & corner big boost pad.
            (FlatPlane::Floor, Vec3A::new(3072.0, 4096.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(2780.0, 4540.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(3420.0, 3680.0, 21.0)),
            // Near sidewall floor edge.
            (FlatPlane::Floor, Vec3A::new(3575.0, 3380.0, 21.0)),
            (FlatPlane::Floor, Vec3A::new(3578.0, 1200.0, 21.0)),
            // Elevated Floor bands & deep goal air.
            (FlatPlane::Floor, Vec3A::new(3920.0, 3480.0, 210.0)),
            (FlatPlane::Floor, Vec3A::new(3220.0, 4620.0, 820.0)),
            (FlatPlane::Floor, Vec3A::new(3840.0, 3640.0, 1600.0)),
            (FlatPlane::Floor, Vec3A::new(630.0, 5720.0, 290.0)),
            // Newly unlocked Ceiling corner diagonal.
            (FlatPlane::Ceiling, Vec3A::new(2620.0, 4180.0, 2027.0)),
            (FlatPlane::Ceiling, Vec3A::new(2980.0, 3820.0, 2027.0)),
            (FlatPlane::Ceiling, Vec3A::new(3325.0, 3250.0, 2027.0)),
            // LeftWall / RightWall boundary & inward jump into newly unlocked volume.
            (FlatPlane::LeftWall, Vec3A::new(-4074.0, 3180.0, 490.0)),
            (FlatPlane::LeftWall, Vec3A::new(-4074.0, 3180.0, 1285.0)),
            (FlatPlane::LeftWall, Vec3A::new(-3890.0, 3640.0, 800.0)),
            (FlatPlane::RightWall, Vec3A::new(4074.0, 3180.0, 490.0)),
            (FlatPlane::RightWall, Vec3A::new(4074.0, 3180.0, 1285.0)),
            (FlatPlane::RightWall, Vec3A::new(3890.0, 3640.0, 800.0)),
        ];

        let mut rng = Lcg(0x0bad_f00d_cafe_4242);
        let mut checked_ticks = 0usize;
        let mut goal_floor_ticks = 0usize;

        for (h_idx, &hb) in hitboxes.iter().enumerate() {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, hb.config());
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();
            let fast_cfg = FastPlaneConfig::for_config(hb.config());

            for (s_idx, &(plane, base_pos)) in scenarios.iter().enumerate() {
                let sx = match plane {
                    FlatPlane::LeftWall | FlatPlane::RightWall => 1.0,
                    _ if (h_idx + s_idx) % 2 == 0 => 1.0,
                    _ => -1.0,
                };
                let sy = if (h_idx + s_idx / 2) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let pos = Vec3A::new(base_pos.x * sx, base_pos.y * sy, base_pos.z);
                assert!(
                    plane.contains_pos(pos),
                    "scenario {s_idx} {plane:?} {pos:?}"
                );

                let mut st = CarState::DEFAULT;
                let (rot, vel, grounded) = match plane {
                    FlatPlane::Floor if pos.z < 50.0 => {
                        let yaw = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let pitch = rng.f32(-0.08, 0.08);
                        let roll = rng.f32(-0.08, 0.08);
                        // Drive smoothly across goal line / inside goal box rather than immediately exiting.
                        let (vx, vy) = if pos.y.abs() > 5160.0 {
                            (-sx * 100.0, -sy * 80.0)
                        } else if pos.y.abs() > 5100.0 {
                            (rng.f32(-120.0, 120.0), sy * 400.0)
                        } else {
                            (rng.f32(-500.0, 500.0), rng.f32(-500.0, 500.0))
                        };
                        (
                            Mat3A::from_euler(glam::EulerRot::ZYX, yaw, pitch, roll),
                            Vec3A::new(vx, vy, rng.f32(-20.0, 20.0)),
                            true,
                        )
                    }
                    FlatPlane::Floor => (
                        Mat3A::from_euler(
                            glam::EulerRot::ZYX,
                            rng.f32(-std::f32::consts::PI, std::f32::consts::PI),
                            rng.f32(-1.2, 1.2),
                            rng.f32(-1.2, 1.2),
                        ),
                        Vec3A::new(
                            -sx * rng.f32(50.0, 300.0),
                            -sy * rng.f32(50.0, 300.0),
                            rng.f32(-100.0, 150.0),
                        ),
                        false,
                    ),
                    FlatPlane::Ceiling => {
                        let up = Vec3A::NEG_Z;
                        let ang = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let fwd = Vec3A::new(ang.cos(), ang.sin(), 0.0);
                        (
                            Mat3A::from_cols(fwd, up.cross(fwd), up),
                            Vec3A::new(
                                -sx * rng.f32(50.0, 400.0),
                                -sy * rng.f32(50.0, 400.0),
                                rng.f32(-10.0, 10.0),
                            ),
                            true,
                        )
                    }
                    FlatPlane::LeftWall | FlatPlane::RightWall => {
                        let up = if plane == FlatPlane::LeftWall {
                            Vec3A::X
                        } else {
                            Vec3A::NEG_X
                        };
                        let ang = rng.f32(-std::f32::consts::PI, std::f32::consts::PI);
                        let fwd = Vec3A::new(0.0, ang.cos(), ang.sin());
                        let on_wall = pos.x.abs() > 4000.0;
                        (
                            Mat3A::from_cols(fwd, up.cross(fwd), up),
                            Vec3A::new(
                                if on_wall { 0.0 } else { up.x * 150.0 },
                                -sy * rng.f32(50.0, 400.0),
                                rng.f32(-150.0, 150.0),
                            ),
                            on_wall,
                        )
                    }
                };
                st.phys.pos = pos;
                st.phys.rot_mat = rot;
                st.phys.vel = vel;
                st.phys.ang_vel =
                    Vec3A::new(rng.f32(-1.5, 1.5), rng.f32(-1.5, 1.5), rng.f32(-2.0, 2.0));
                st.set_contact_flags(grounded, [grounded; 4]);
                st.boost = 60.0;
                st.handbrake_val = if rng.bool(0.3) { 0.6 } else { 0.0 };
                st.flip_time = 0.0;

                arena.clear_persistent_manifolds();
                arena.reset_car_transient_contacts(0);
                arena.seed_car_state(0, st);
                arena.refresh_car_sticky_gate(0);
                let mut fast = FastPlaneCar::new(st, &fast_cfg, plane);

                for tick in 0..16 {
                    let ctrl = CarControls {
                        throttle: if tick % 5 == 0 { -0.5 } else { 1.0 },
                        steer: rng.f32(-1.0, 1.0),
                        pitch: rng.f32(-1.0, 1.0),
                        yaw: rng.f32(-1.0, 1.0),
                        roll: rng.f32(-1.0, 1.0),
                        jump: tick == 6 || tick == 7 || tick == 11,
                        boost: tick % 3 != 0,
                        handbrake: tick % 4 == 0,
                    };
                    if !fast.step_tick(&fast_cfg, ctrl) {
                        break;
                    }
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    let rs = arena.get_car_state(0);
                    assert!(
                        rs.world_contact_normal().is_none(),
                        "unexpected world contact hb={h_idx} s={s_idx} tick={tick} pos={:?}",
                        rs.phys.pos
                    );
                    let tag = format!("expanded hb={h_idx} s={s_idx} plane={plane:?} tick={tick}");
                    assert_car_bit_exact(&fast.state, rs, &tag);
                    checked_ticks += 1;
                    if plane == FlatPlane::Floor
                        && rs.phys.pos.y.abs() > 5141.63
                        && rs.phys.pos.z < 50.0
                    {
                        goal_floor_ticks += 1;
                    }
                }
            }
        }
        assert!(
            checked_ticks > 1_200,
            "too few expanded ticks verified: {checked_ticks}"
        );
        assert!(
            goal_floor_ticks > 50,
            "too few in-goal-floor ticks verified: {goal_floor_ticks}"
        );
    }

    #[test]
    fn fast_plane_boundary_scan_has_zero_mesh_contact() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_plane boundary scan test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        // Hybrid has the largest 3D hitbox corner reach (101.41 UU incl. margin + cbt);
        // Dominus has the longest wheel ray tip reach (66.40 UU).
        let boundary_pts: &[(FlatPlane, f32, f32, f32, bool)] = &[
            // (plane, x, y, z, allow_extreme_3d_tilt)
            (FlatPlane::Floor, 3589.5, 0.0, 20.0, false),
            (FlatPlane::Floor, 3589.5, 3415.0, 20.0, false),
            (FlatPlane::Floor, 3589.5, 3415.0, 110.0, true),
            (FlatPlane::Floor, 3247.0, 4100.0, 20.0, false),
            (FlatPlane::Floor, 3247.0, 4100.0, 110.0, true),
            (FlatPlane::Floor, 2782.0, 4565.0, 20.0, false),
            (FlatPlane::Floor, 2782.0, 4565.0, 110.0, true),
            (FlatPlane::Floor, 2516.0, 4699.0, 20.0, false),
            (FlatPlane::Floor, 2303.5, 4751.5, 20.0, false),
            (FlatPlane::Floor, 2303.5, 4751.5, 110.0, true),
            (FlatPlane::Floor, 824.5, 4861.5, 20.0, false),
            (FlatPlane::Floor, 624.5, 5231.5, 20.0, false),
            (FlatPlane::Floor, 624.5, 5231.5, 110.0, true),
            (FlatPlane::Floor, 0.0, 5231.5, 20.0, false),
            (FlatPlane::Floor, 669.5, 5769.5, 206.0, true),
            (FlatPlane::Floor, 669.5, 5769.5, 374.0, true),
            (FlatPlane::Floor, 3935.5, 3508.0, 166.0, true),
            (FlatPlane::Floor, 3953.5, 3631.0, 286.0, true),
            (FlatPlane::Floor, 3972.5, 3593.0, 479.0, true),
            (FlatPlane::Floor, 3972.5, 3593.0, 1300.5, true),
            (FlatPlane::Floor, 3250.0, 4638.0, 800.0, true),
            (FlatPlane::Floor, 3958.5, 3621.0, 1524.5, true),
            (FlatPlane::Floor, 3861.5, 3656.0, 1724.5, true),
            (FlatPlane::Ceiling, 3348.5, 3259.0, 2028.0, false),
            (FlatPlane::Ceiling, 3348.5, 3259.0, 1938.0, true),
            (FlatPlane::Ceiling, 3110.0, 3735.0, 2028.0, false),
            (FlatPlane::Ceiling, 2634.0, 4211.0, 2028.0, false),
            (FlatPlane::Ceiling, 0.0, 4212.5, 2028.0, false),
            (FlatPlane::LeftWall, -4076.0, 3202.5, 478.5, false),
            (FlatPlane::LeftWall, -4076.0, 3202.5, 1300.5, false),
            (FlatPlane::LeftWall, -3985.0, 3202.5, 478.5, true),
            (FlatPlane::RightWall, 4076.0, 3202.5, 478.5, false),
            (FlatPlane::RightWall, 4076.0, 3202.5, 1300.5, false),
            (FlatPlane::RightWall, 3985.0, 3202.5, 1300.5, true),
        ];

        let mut verified = 0usize;
        for &hb in &[Hitbox::Hybrid, Hitbox::Dominus] {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, hb.config());
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();
            let fast_cfg = FastPlaneConfig::for_config(hb.config());

            for &(plane, bx, by, bz, extreme_tilt) in boundary_pts {
                let x_signs: &[f32] = match plane {
                    FlatPlane::LeftWall | FlatPlane::RightWall => &[1.0],
                    _ if bx == 0.0 => &[1.0],
                    _ => &[-1.0, 1.0],
                };
                let y_signs: &[f32] = if by == 0.0 { &[1.0] } else { &[-1.0, 1.0] };
                for &sx in x_signs {
                    for &sy in y_signs {
                        let pos = Vec3A::new(bx * sx, by * sy, bz);
                        assert!(plane.contains_pos(pos), "boundary {plane:?} {pos:?}");
                        let orientations: [Mat3A; 4] = if extreme_tilt {
                            [
                                Mat3A::from_euler(glam::EulerRot::ZYX, 0.78, 0.65, 0.55),
                                Mat3A::from_euler(glam::EulerRot::ZYX, 2.35, -0.75, 1.10),
                                Mat3A::from_euler(glam::EulerRot::ZYX, -0.78, 0.90, -0.85),
                                Mat3A::from_euler(glam::EulerRot::ZYX, -2.35, -0.50, 2.40),
                            ]
                        } else {
                            match plane {
                                FlatPlane::Floor => [
                                    Mat3A::from_euler(glam::EulerRot::ZYX, 0.0, 0.0, 0.0),
                                    Mat3A::from_euler(glam::EulerRot::ZYX, 0.785, 0.0, 0.0),
                                    Mat3A::from_euler(glam::EulerRot::ZYX, 1.571, 0.0, 0.0),
                                    Mat3A::from_euler(glam::EulerRot::ZYX, -2.356, 0.0, 0.0),
                                ],
                                FlatPlane::Ceiling => [0.0f32, 0.785, 1.571, -2.356].map(|a| {
                                    let fwd = Vec3A::new(a.cos(), a.sin(), 0.0);
                                    Mat3A::from_cols(fwd, Vec3A::NEG_Z.cross(fwd), Vec3A::NEG_Z)
                                }),
                                FlatPlane::LeftWall | FlatPlane::RightWall => {
                                    let up = if plane == FlatPlane::LeftWall {
                                        Vec3A::X
                                    } else {
                                        Vec3A::NEG_X
                                    };
                                    [0.0f32, 0.785, 1.571, -2.356].map(|a| {
                                        let fwd = Vec3A::new(0.0, a.cos(), a.sin());
                                        Mat3A::from_cols(fwd, up.cross(fwd), up)
                                    })
                                }
                            }
                        };
                        for (o_idx, rot) in orientations.into_iter().enumerate() {
                            let mut st = CarState::DEFAULT;
                            st.phys.pos = pos;
                            st.phys.rot_mat = rot;
                            // Slight inward bias so post-step `contains_pos` also stays inside.
                            st.phys.vel = Vec3A::new(
                                if bx.abs() > 100.0 {
                                    -pos.x.signum() * 120.0
                                } else {
                                    0.0
                                },
                                if by.abs() > 100.0 {
                                    -pos.y.signum() * 120.0
                                } else {
                                    0.0
                                },
                                if extreme_tilt {
                                    if bz > 1000.0 { -60.0 } else { 60.0 }
                                } else {
                                    0.0
                                },
                            );
                            st.set_contact_flags(!extreme_tilt, [!extreme_tilt; 4]);

                            arena.clear_persistent_manifolds();
                            arena.reset_car_transient_contacts(0);
                            arena.seed_car_state(0, st);
                            arena.refresh_car_sticky_gate(0);
                            let mut fast = FastPlaneCar::new(st, &fast_cfg, plane);
                            let ok = fast.step_tick(&fast_cfg, CarControls::default());
                            if !ok {
                                continue;
                            }
                            arena.set_car_controls(0, CarControls::default());
                            arena.step_tick();
                            let rs = arena.get_car_state(0);
                            assert!(
                                rs.world_contact_normal().is_none(),
                                "mesh contact at boundary {plane:?} {pos:?} hb={hb:?} o={o_idx}"
                            );
                            let tag = format!("bnd {hb:?} {plane:?} {pos:?} o={o_idx}");
                            assert_car_bit_exact(&fast.state, rs, &tag);
                            verified += 1;
                        }
                    }
                }
            }
        }
        assert!(
            verified > 700,
            "too few boundary poses verified: {verified}"
        );
    }

    #[test]
    fn fast_plane_step_tick_probe_tracks_step_tick() {
        let fast_cfg = FastPlaneConfig::for_config(Hitbox::Octane.config());
        let cases = [
            (
                "floor_drive_steer_boost",
                FlatPlane::Floor,
                Vec3A::new(0.0, 0.0, 17.01),
                Mat3A::IDENTITY,
                Vec3A::new(1100.0, 0.0, 0.0),
                CarControls {
                    throttle: 1.0,
                    steer: 0.4,
                    boost: true,
                    ..CarControls::default()
                },
            ),
            (
                "floor_powerslide",
                FlatPlane::Floor,
                Vec3A::new(-200.0, 300.0, 17.01),
                Mat3A::from_euler(glam::EulerRot::ZYX, 0.35, 0.0, 0.0),
                Vec3A::new(950.0, 350.0, 0.0),
                CarControls {
                    throttle: 1.0,
                    steer: -0.75,
                    handbrake: true,
                    ..CarControls::default()
                },
            ),
            (
                "left_wall",
                FlatPlane::LeftWall,
                Vec3A::new(-4096.0 + 17.01, 0.0, 850.0),
                Mat3A::from_cols(Vec3A::Y, Vec3A::Z, Vec3A::X),
                Vec3A::new(0.0, 1200.0, 150.0),
                CarControls {
                    throttle: 1.0,
                    steer: 0.25,
                    boost: true,
                    ..CarControls::default()
                },
            ),
            (
                "right_wall",
                FlatPlane::RightWall,
                Vec3A::new(4096.0 - 17.01, 0.0, 850.0),
                Mat3A::from_cols(Vec3A::Y, Vec3A::NEG_Z, Vec3A::NEG_X),
                Vec3A::new(0.0, 1200.0, 150.0),
                CarControls {
                    throttle: 1.0,
                    steer: -0.25,
                    boost: true,
                    ..CarControls::default()
                },
            ),
            (
                "ceiling",
                FlatPlane::Ceiling,
                Vec3A::new(0.0, 0.0, 2048.0 - 17.01),
                Mat3A::from_cols(Vec3A::X, Vec3A::NEG_Y, Vec3A::NEG_Z),
                Vec3A::new(1400.0, 0.0, 0.0),
                CarControls {
                    throttle: 1.0,
                    steer: 0.2,
                    boost: true,
                    ..CarControls::default()
                },
            ),
        ];

        for (label, plane, pos, rot, vel, ctrl) in cases {
            let mut st = CarState::DEFAULT;
            st.phys.pos = pos;
            st.phys.rot_mat = rot;
            st.phys.vel = vel;
            st.boost = 100.0;
            st.set_contact_flags(true, [true; 4]);

            let mut exact = FastPlaneCar::new(st, &fast_cfg, plane);
            let mut probe = exact;
            for tick in 0..15usize {
                assert!(
                    exact.step_tick(&fast_cfg, ctrl),
                    "{label}: exact step_tick returned false at tick {tick}"
                );
                assert!(
                    probe.step_tick_probe(&fast_cfg, ctrl),
                    "{label}: step_tick_probe returned false at tick {tick}"
                );
                let dist = (probe.state.phys.pos - exact.state.phys.pos).length();
                assert!(
                    dist < 0.5,
                    "{label}: probe drifted {dist:.4} UU at tick {tick}"
                );
            }
        }
    }
}
