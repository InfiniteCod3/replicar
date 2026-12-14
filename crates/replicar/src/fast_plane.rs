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

use std::sync::OnceLock;

use glam::{Affine3A, Mat3A, Quat, Vec3A, Vec4};
use rocketsim::consts::{
    BT_TO_UU, GRAVITY_Z, TICK_TIME, UU_TO_BT, bullet_vehicle, car as car_consts, curves, quantize,
};
use rocketsim::fast_support::{
    basis_columns_from_quat, basis_columns_from_unit_quat, bullet_quat_from_basis_columns,
    dodge_direction, integrate_orientation_from_quat, integrate_orientation_inline_from_quat,
    limit_length, position_uu, quantize_quat, quantize_vel_ue3, quat_axes, quat_from_basis_columns,
    quat_rotate, round_ties_even, round_ties_even_vec3a, steered_right_column,
    steered_right_column_inline, torque_delta_transposed, uu_to_bt_round_trip_vec,
    world_inverse_inertia,
};
use rocketsim::{CarBodyConfig, CarControls, CarState, LinearPieceCurve, UserInfoType};

use crate::fast_air::{
    Bevel12Gon, STOCK_CAR_CONFIGS, air_control_ang_delta, air_control_ang_delta_fast,
    auto_flip_delta, car_box_geometry, limit_vels, preset_index, quantize_axis_input,
    quantize_axis_inputs, stock_geometry_index, three_wheel_air_torque,
    three_wheel_jump_torque_delta, world_torque_ang_delta,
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
fn steered_right_column_fast_probe(car_up: Vec3A, car_right: Vec3A, steer_angle: f32) -> Vec3A {
    if steer_angle == 0.0 {
        return car_right;
    }
    if steer_angle.abs() > 0.7 || !steer_angle.is_finite() {
        return steered_right_column(car_up, car_right, steer_angle);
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

#[inline(always)]
fn integrate_orientation_fast_probe(
    rot_mat: &mut Mat3A,
    q_mirror: &mut Quat,
    ang_vel_world: Vec3A,
) {
    const HALF_DT: f32 = 0.5 * TICK_TIME;
    const QUARTER_DT_SQ: f32 = 0.25 * TICK_TIME * TICK_TIME;
    const INV_6: f32 = 1.0 / 6.0;
    const INV_24: f32 = 1.0 / 24.0;
    const INV_120: f32 = 1.0 / 120.0;
    let angle_sq = ang_vel_world.length_squared();
    let x2 = QUARTER_DT_SQ * angle_sq;
    if x2 > 0.01 || !x2.is_finite() {
        let source = quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        *q_mirror = integrate_orientation_from_quat(rot_mat, source, ang_vel_world, TICK_TIME);
        return;
    }
    let o = *q_mirror;
    let f = HALF_DT * (1.0 + x2 * (-INV_6 + x2 * INV_120));
    let c = 1.0 + x2 * (-0.5 + x2 * INV_24);
    let a = ang_vel_world * f;
    let o_xyz = Vec3A::new(o.x, o.y, o.z);
    let xyz = (a * o.w + o_xyz * c) + a.cross(o_xyz);
    let w = c * o.w - a.dot(o_xyz);
    let p = Vec4::new(xyz.x, xyz.y, xyz.z, w);
    let len_sq = p.length_squared();
    if (len_sq - 1.0).abs() > 1.0e-3 || !len_sq.is_finite() {
        let source = quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        *q_mirror = integrate_orientation_from_quat(rot_mat, source, ang_vel_world, TICK_TIME);
        return;
    }
    let inv_len = 0.5 * (3.0 - len_sq);
    let rot = Quat::from_vec4(p * inv_len);
    *q_mirror = rot;
    *rot_mat = basis_columns_from_unit_quat(rot);
}

/// Body parameters needed to step an airborne car without holding wheel/hitbox surface geometry.
#[derive(Clone, Copy)]
pub(crate) struct AirBodyParams {
    pub(crate) inv_inertia_local: Vec3A,
    pub(crate) dodge_deadzone: f32,
    pub(crate) three_wheels: bool,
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
    pub(crate) const fn air_params(&self) -> AirBodyParams {
        AirBodyParams {
            inv_inertia_local: self.inv_inertia_local,
            dodge_deadzone: self.dodge_deadzone,
            three_wheels: self.three_wheels,
        }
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
    const ALWAYS_AIRBORNE: bool = false;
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

/// Marker surface for airborne cars with zero wheel or static-chassis contacts.
pub(crate) struct FreeAirSurface;

impl WheelSurface for FreeAirSurface {
    const ALWAYS_AIRBORNE: bool = true;

    #[inline(always)]
    fn check_start_pose(
        &mut self,
        _pos_bt: Vec3A,
        _rot_mat: Mat3A,
        _cfg: &FastPlaneConfig,
    ) -> bool {
        true
    }

    #[inline(always)]
    fn sum_prior_normals(&self, _world_wheels_prev: u8) -> Vec3A {
        Vec3A::ZERO
    }

    #[inline(always)]
    fn cast_wheel_rays(
        &self,
        _pos_bt: Vec3A,
        _cfg: &FastPlaneConfig,
        _sources: &[Vec3A; 4],
        _targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]> {
        None
    }

    #[inline(always)]
    fn record_hits(&mut self, _hits: &[Option<WheelRayHit>; 4]) {}

    #[inline(always)]
    fn check_end_pose(&self, _pos_uu: Vec3A, _vel_uu: Vec3A, _ang_vel: Vec3A) -> bool {
        true
    }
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
    #[inline]
    pub(crate) fn init_air(
        state: &mut CarState,
        inv_inertia_local: Vec3A,
        flip_clock_started: bool,
    ) -> Self {
        let pos_bt = uu_to_bt_round_trip_vec(state.phys.pos);
        let lin_vel = uu_to_bt_round_trip_vec(state.phys.vel);
        state.phys.pos = pos_bt * BT_TO_UU;
        state.phys.vel = lin_vel * BT_TO_UU;
        let ang_vel = state.phys.ang_vel;
        let rot_mat = state.phys.rot_mat;
        let world_quat =
            bullet_quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        let inv_inertia_world = world_inverse_inertia(rot_mat, inv_inertia_local);

        let jump_inactive = if state.is_jumping || state.has_jumped {
            state.jump_ticks as f32 * TICK_TIME
        } else {
            0.0
        };
        let boost_amount = state.boost / 100.0;

        Self {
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
            jump_elapsed_unknown: state.has_jumped || state.is_jumping,
            jump_inactive,
            jump_blocked: state.has_jumped,
            jump_cached_ground: state.is_on_ground(),
        }
    }

    /// Initializes dynamic rigid-body state identically to `seed_car_state` and computes the
    /// unquantized 4-wheel ray endpoints matching `refresh_car_sticky_gate`.
    #[inline]
    pub(crate) fn init_from_state(
        state: &mut CarState,
        cfg: &FastPlaneConfig,
    ) -> (Self, [Vec3A; 4], [Vec3A; 4]) {
        let flip_clock_started = state.flip_time > 0.0 || state.is_flipping || state.has_flipped;
        let dyn_state = Self::init_air(state, cfg.inv_inertia_local, flip_clock_started);
        let chassis_trans = Affine3A {
            matrix3: dyn_state.rot_mat,
            translation: dyn_state.pos_bt,
        };
        let mut sources = [Vec3A::ZERO; 4];
        let mut targets = [Vec3A::ZERO; 4];
        for i in 0..4 {
            let hp = chassis_trans.transform_point3a(cfg.wheel_conn_cs[i]);
            sources[i] = hp;
            targets[i] = hp - (dyn_state.rot_mat.z_axis * cfg.wheel_ray_len[i]);
        }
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
            cfg.air_params(),
            Some(cfg),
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
            cfg.air_params(),
            Some(cfg),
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
        air: AirBodyParams,
        cfg: Option<&FastPlaneConfig>,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        if EXACT {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: `is_x86_feature_detected!("fma")` confirmed CPU support.
                    return unsafe {
                        self.step_tick_exact_fma(
                            state,
                            air,
                            cfg,
                            surface,
                            controls,
                            snapped_end_pos,
                        )
                    };
                }
                return self.step_tick_exact_fallback(
                    state,
                    air,
                    cfg,
                    surface,
                    controls,
                    snapped_end_pos,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            return self.step_tick_core::<S, true>(
                state,
                air,
                cfg,
                surface,
                controls,
                snapped_end_pos,
            );
        }
        self.step_tick_core::<S, false>(state, air, cfg, surface, controls, snapped_end_pos)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn step_tick_exact_fma<S: WheelSurface>(
        &mut self,
        state: &mut CarState,
        air: AirBodyParams,
        cfg: Option<&FastPlaneConfig>,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        self.step_tick_core::<S, true>(state, air, cfg, surface, controls, snapped_end_pos)
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn step_tick_exact_fallback<S: WheelSurface>(
        &mut self,
        state: &mut CarState,
        air: AirBodyParams,
        cfg: Option<&FastPlaneConfig>,
        surface: &mut S,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        self.step_tick_core::<S, true>(state, air, cfg, surface, controls, snapped_end_pos)
    }

    #[inline(always)]
    fn step_tick_core<S: WheelSurface, const EXACT: bool>(
        &mut self,
        state: &mut CarState,
        air: AirBodyParams,
        cfg: Option<&FastPlaneConfig>,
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
                snapped_end_pos.unwrap_or_else(|| position_uu(self.pos_bt * BT_TO_UU));
            let capped_vel_uu = limit_length(self.lin_vel * BT_TO_UU, car_consts::MAX_SPEED);
            let capped_ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
            self.pos_bt = snapped_pos * UU_TO_BT;
            let v = quantize_vel_ue3(capped_vel_uu, quantize::VEL_SCALE);
            self.lin_vel = v * UU_TO_BT;
            self.ang_vel = quantize_vel_ue3(capped_ang_vel, quantize::ANG_VEL_SCALE);
            let q = quantize_quat(quat_from_basis_columns(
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

        if !S::ALWAYS_AIRBORNE {
            let cfg = cfg.expect("FastPlaneConfig required for surface stepping");
            if !surface.check_start_pose(self.pos_bt, self.rot_mat, cfg) {
                return false;
            }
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

        let is_on_ground = !S::ALWAYS_AIRBORNE && state.is_on_ground();

        // 2. Flip Z-damping prepass.
        if !is_on_ground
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
        let quant_steer = if S::ALWAYS_AIRBORNE {
            0.0
        } else {
            quantize_axis_input(state.controls.steer)
        };

        if !S::ALWAYS_AIRBORNE {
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
        }

        let (tick_forward, axes) = if EXACT {
            (
                quat_rotate(self.world_quat, Vec3A::X),
                quat_axes(self.world_quat),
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
        let num_wheels_prev = if S::ALWAYS_AIRBORNE {
            0
        } else {
            state.num_wheels_in_contact()
        };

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
        if !S::ALWAYS_AIRBORNE
            && !state.has_jumped
            && !self.jump_blocked
            && is_on_ground
            && jump_press
        {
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
                if air.three_wheels {
                    self.ang_vel += three_wheel_jump_torque_delta(
                        self.pos_bt,
                        tick_start_basis,
                        air.inv_inertia_local,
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
                    air.inv_inertia_local,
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
                let is_flip_input = input_magnitude >= air.dodge_deadzone;
                let can_use =
                    !state.is_auto_flipping && !state.has_double_jumped && !state.has_flipped;
                if can_use {
                    state.has_jumped = true;
                    if !S::ALWAYS_AIRBORNE {
                        self.jump_blocked = true;
                    }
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
                        if air.three_wheels {
                            self.ang_vel += three_wheel_jump_torque_delta(
                                self.pos_bt,
                                tick_start_basis,
                                air.inv_inertia_local,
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

        if !S::ALWAYS_AIRBORNE {
            if state.is_jumping {
                self.jump_inactive = 0.0;
            } else {
                self.jump_inactive += TICK_TIME;
            }
        }

        // 3b. `update_wheel_controls` (`handbrake_val` smoothing applies even in free air).
        let handbrake_delta = if state.controls.handbrake {
            drive::POWERSLIDE_RISE_RATE
        } else {
            -drive::POWERSLIDE_FALL_RATE
        } * TICK_TIME;
        state.handbrake_val = (state.handbrake_val + handbrake_delta).clamp(0.0, 1.0);

        let (drive_engine_force, drive_brake_force, steer_angle) = if S::ALWAYS_AIRBORNE {
            (0.0, 0.0, 0.0)
        } else {
            let cfg = cfg.expect("FastPlaneConfig required for surface stepping");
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
                    angle +=
                        (ps_deg.get_output(abs_forward_speed_uu) - angle) * state.handbrake_val;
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
                let sticky_base = if air.three_wheels { 0.0 } else { 0.5 };
                let sticky_full = if air.three_wheels {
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

            (drive_engine_force, drive_brake_force, steer_angle)
        };

        // 3d. `update_air_torque`.
        if !is_on_ground {
            let allow_dodge = num_wheels_prev < 3;
            let allow_air = num_wheels_prev == 0;
            let lead_torque = if air.three_wheels && allow_air && state.is_boosting {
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
        let mut accum_lin_vel = Vec3A::ZERO;
        if !S::ALWAYS_AIRBORNE {
            let world_wheels = usize::from(self.world_wheels_prev);
            if quant_throttle != 0.0
                && !air.three_wheels
                && !state.is_flipping
                && !flip_ended
                && world_wheels > 0
                && world_wheels < 4
                && self.sticky_gate_prev
            {
                let prior_sum = surface.sum_prior_normals(self.world_wheels_prev);
                let ground_up_dir = prior_sum.try_normalize().unwrap_or(self.rot_mat.z_axis);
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
                    torque_delta_transposed(tick_start_basis, air.inv_inertia_local, torque)
                        * TICK_TIME;
            }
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
        let (wheel_bools, w_sus_rel_vel, now_on_ground) = if S::ALWAYS_AIRBORNE {
            ([false; 4], [0.0f32; 4], false)
        } else {
            let cfg = cfg.expect("FastPlaneConfig required for surface stepping");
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
                                steered_right_column_inline(chassis_up, chassis_right, steer_angle)
                            } else {
                                steered_right_column_fast_probe(
                                    chassis_up,
                                    chassis_right,
                                    steer_angle,
                                )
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
                    w_sus_len[i] =
                        (wheel_trace_len_sq - cfg.wheel_radius[i]).min(cfg.wheel_max_sus[i]);

                    if wheel_trace_len_sq < cfg.wheel_pushback_thresh[i] {
                        let distance = wheel_trace_len_sq - cfg.wheel_pushback_thresh[i];
                        let positional_error = WHEEL_PUSHBACK_ERP * -distance / TICK_TIME;
                        let vel_error = -proj_vel;
                        let torque_axis = rel_pos.cross(cn);
                        let vec = (self.inv_inertia_world * torque_axis).cross(rel_pos);
                        let jac_diag_ab_inv = 1.0 / (INV_MASS + cn.dot(vec));
                        let normal_impulse = (positional_error * jac_diag_ab_inv
                            + vel_error * jac_diag_ab_inv)
                            .max(0.0);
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
                    let mut lat_f = if air.three_wheels {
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
                    let wheels_sus =
                        (force - (damp_scale * w_sus_rel_vel[i])) * cfg.wheel_sus_scale[i];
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
                    let weighted = (air.inv_inertia_local * aj) * aj;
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
                    if (impulse.x * impulse.x + impulse.y * impulse.y) + impulse.z * impulse.z
                        == 0.0
                    {
                        continue;
                    }
                    let contact_offset = w_offset[i];
                    let contact_up_dot = chassis_up.dot(contact_offset);
                    let mut wheel_rel_pos = contact_offset - chassis_up * contact_up_dot;
                    if air.three_wheels {
                        wheel_rel_pos -= chassis_up * (4.0 * UU_TO_BT);
                    }
                    self.lin_vel += impulse * INV_MASS;
                    self.ang_vel += self
                        .inv_inertia_world
                        .transpose_mul_vec3a(wheel_rel_pos.cross(impulse));
                }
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

            (wheel_bools, w_sus_rel_vel, now_on_ground)
        };

        // 3h. Combined linear force + auto-flip speed cap.
        let total_force = (linear_force + jump_force) + GRAVITY_FORCE;
        if total_force != Vec3A::ZERO {
            let dv = (total_force * INV_MASS) * TICK_TIME;
            accum_lin_vel = if S::ALWAYS_AIRBORNE {
                dv
            } else {
                accum_lin_vel + dv
            };
        }
        if state.is_auto_flipping {
            self.ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
        }

        // 4. Bullet step (0 contact manifolds, gravity already in total_force).
        self.lin_vel += accum_lin_vel;
        self.ang_vel += accum_ang_vel;
        self.pos_bt += self.lin_vel * TICK_TIME;
        if EXACT {
            let source = quat_from_basis_columns(
                self.rot_mat.x_axis,
                self.rot_mat.y_axis,
                self.rot_mat.z_axis,
            );
            self.world_quat = integrate_orientation_inline_from_quat(
                &mut self.rot_mat,
                source,
                self.ang_vel,
                TICK_TIME,
            );
        } else {
            integrate_orientation_fast_probe(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        }
        self.inv_inertia_world = world_inverse_inertia(self.rot_mat, air.inv_inertia_local);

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

        S::ALWAYS_AIRBORNE || surface.check_end_pose(state.phys.pos, vel_uu, self.ang_vel)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{PI, TAU};

    use rocketsim::{Arena, GameMode};

    use super::*;
    use crate::hitbox::Hitbox;
    use crate::testkit::{
        ALL_HITBOXES, Lcg, assert_car_bits, assert_vec_bits, basis_from_up_and_fwd,
        load_soccar_meshes, make_arena, seed_arena_car,
    };

    macro_rules! tbl { ($($($x:expr),+ $(,)?);* $(;)?) => { [$(($($x),+)),*] }; }
    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    macro_rules! cc { ($($f:ident : $v:expr),+ $(,)?) => {{ let mut c = CarControls::DEFAULT; $(c.$f = $v;)+ c }}; }
    macro_rules! wf { ($w:expr; $($f:ident = $v:expr),+) => {{ let mut w = $w; $(w.$f = $v;)+ w }}; }
    macro_rules! set { ($s:ident; $($f:ident = $v:expr);* $(;)?) => { $($s.$f = $v;)* }; }
    macro_rules! ck { ($($l:expr => $r:expr);* $(;)?) => { $(assert_eq!($l, $r);)* }; (@t $($e:expr);* $(;)?) => { $(assert!($e);)* }; }
    macro_rules! m {
        (v $x:expr, $y:expr, $z:expr) => { Vec3A::new($x, $y, $z) };
        (sel $c:expr, $a:expr, $b:expr) => { if $c { $a } else { $b } };
        (eul $z:expr, $y:expr, $x:expr) => { Mat3A::from_euler(glam::EulerRot::ZYX, $z, $y, $x) };
        (r0 $c:expr, $r:ident, $a:expr, $b:expr) => { if $c { $r.f32($a, $b) } else { 0. } };
        (rvs $r:ident, $x:expr, $y:expr, $z0:expr, $z1:expr) => { m!(v $r.f32(-$x, $x), $r.f32(-$y, $y), $r.f32($z0, $z1)) };
    }

    fn trot(r: &mut Lcg, up: Vec3A, wall: bool) -> Mat3A {
        blk! { let a = r.f32(-PI, PI); let f = if wall { m!(v 0., a.cos(), a.sin()) } else { m!(v a.cos(), a.sin(), 0.) }; Mat3A::from_cols(f, up.cross(f), up) }
    }
    fn rc(r: &mut Lcg, th: f32, j: bool, b: bool, h: bool) -> CarControls {
        cc!(throttle: th, steer: r.f32(-1., 1.), pitch: r.f32(-1., 1.), yaw: r.f32(-1., 1.), roll: r.f32(-1., 1.), jump: j, boost: b, handbrake: h)
    }
    fn cmp(
        a: &mut Arena,
        f: &mut FastPlaneCar,
        c: &FastPlaneConfig,
        ct: CarControls,
        s: &str,
    ) -> Option<CarState> {
        blk! { if !f.step_tick(c, ct) { return None; } a.set_car_controls(0, ct); a.step_tick(); let rs = *a.get_car_state(0); assert_car_bits(&f.state, &rs, s); Some(rs) }
    }
    fn seed_plane(r: &mut Lcg, pl: FlatPlane) -> CarState {
        blk! {
            let mut st = CarState::DEFAULT;
            let (p, rm, vel) = match pl {
                FlatPlane::Floor => { let z = if r.bool(0.75) { r.f32(15., 26.) } else { r.f32(26., 120.) }; (m!(v r.f32(-2000., 2000.), r.f32(-2500., 2500.), z), m!(eul r.f32(-PI, PI), r.f32(-0.22, 0.22), r.f32(-0.22, 0.22)), m!(rvs r, 2000., 2000., -120., 80.)) }
                FlatPlane::LeftWall | FlatPlane::RightWall => { let s = m!(sel pl == FlatPlane::LeftWall, -1., 1.); (m!(v s * (4096. - r.f32(16., 24.)), r.f32(-2000., 2000.), r.f32(600., 1100.)), trot(r, pl.plane_normal(), true), m!(rvs r, 20., 1400., -400., 800.)) }
                FlatPlane::Ceiling => (m!(v r.f32(-2000., 2000.), r.f32(-2500., 2500.), 2048. - r.f32(16., 24.)), trot(r, Vec3A::NEG_Z, false), m!(rvs r, 1500., 1500., -20., 20.)),
            };
            let mut ph = st.phys; set! { ph; pos = p; rot_mat = rm; vel = vel; ang_vel = m!(rvs r, 2., 2., -3., 3.); } st.phys = ph;
            let wf = [r.bool(0.7), r.bool(0.7), r.bool(0.7), r.bool(0.7)]; let gnd = wf.iter().filter(|&&w| w).count() >= 3; st.set_contact_flags(gnd, wf);
            set! { st; boost = m!(r0 !r.bool(0.15), r, 0., 100.); is_boosting = st.boost > 0. && r.bool(0.4); boosting_time = m!(r0 st.is_boosting, r, 0., 0.2); handbrake_val = r.f32(0., 1.); is_supersonic = r.bool(0.3); supersonic_grace_timer = m!(r0 st.is_supersonic, r, 0., 0.9); has_jumped = r.bool(m!(sel gnd, 0.2, 0.6)); is_jumping = st.has_jumped && r.bool(0.3); jump_ticks = if st.is_jumping { (r.next_u32() % 20) + 1 } else { r.next_u32() % 30 }; jump_hold_broken = r.bool(0.2); has_flipped = st.has_jumped && !st.is_jumping && r.bool(0.3); is_flipping = st.has_flipped && r.bool(0.6); flip_time = m!(r0 st.has_flipped || st.is_flipping || !r.bool(0.35), r, 0., 0.9); }
            if st.has_flipped { let a = r.f32(0., TAU); st.flip_rel_torque = m!(v a.cos(), a.sin(), 0.); }
            set! { st; air_time = m!(r0 !gnd, r, 0., 1.5); air_time_since_jump = m!(r0 st.has_jumped && !st.is_jumping, r, 0., 1.2); }
            let (pj, phb) = (r.bool(0.2), r.bool(0.2)); st.set_prev_controls(cc!(jump: pj, boost: st.is_boosting, handbrake: phb)); st
        }
    }
    fn exp_pose(r: &mut Lcg, pl: FlatPlane, pos: Vec3A, sx: f32, sy: f32) -> (Mat3A, Vec3A, bool) {
        blk! {
            match pl {
                FlatPlane::Floor if pos.z < 50. => {
                    let (vx, vy) = if pos.y.abs() > 5160. { (-sx * 100., -sy * 80.) } else if pos.y.abs() > 5100. { (r.f32(-120., 120.), sy * 400.) } else { (r.f32(-500., 500.), r.f32(-500., 500.)) };
                    (m!(eul r.f32(-PI, PI), r.f32(-0.08, 0.08), r.f32(-0.08, 0.08)), m!(v vx, vy, r.f32(-20., 20.)), true)
                }
                FlatPlane::Floor => (m!(eul r.f32(-PI, PI), r.f32(-1.2, 1.2), r.f32(-1.2, 1.2)), m!(v -sx * r.f32(50., 300.), -sy * r.f32(50., 300.), r.f32(-100., 150.)), false),
                FlatPlane::Ceiling => (trot(r, Vec3A::NEG_Z, false), m!(v -sx * r.f32(50., 400.), -sy * r.f32(50., 400.), r.f32(-10., 10.)), true),
                FlatPlane::LeftWall | FlatPlane::RightWall => { let (up, ow) = (pl.plane_normal(), pos.x.abs() > 4000.); (trot(r, up, true), m!(v m!(sel ow, 0., up.x * 150.), -sy * r.f32(50., 400.), r.f32(-150., 150.)), ow) }
            }
        }
    }
    fn scan_pose(
        a: &mut Arena,
        fc: &FastPlaneConfig,
        hb: Hitbox,
        pt: (FlatPlane, f32, f32, f32, bool),
    ) -> usize {
        blk! {
            let (pl, bx, by, bz, tilt) = pt; let (up, mut n) = (pl.plane_normal(), 0usize);
            let xs: &[f32] = if matches!(pl, FlatPlane::LeftWall | FlatPlane::RightWall) || bx == 0. { &[1.] } else { &[-1., 1.] };
            let ys: &[f32] = if by == 0. { &[1.] } else { &[-1., 1.] };
            for &sx in xs { for &sy in ys {
                let pos = m!(v bx * sx, by * sy, bz); assert!(pl.contains_pos(pos));
                let rots = if tilt { [m!(eul 0.78, 0.65, 0.55), m!(eul 2.35, -0.75, 1.1), m!(eul -0.78, 0.9, -0.85), m!(eul -2.35, -0.5, 2.4)] }
                else { [0.0f32, 0.785, 1.571, -2.356].map(|an| { let f = if matches!(pl, FlatPlane::Floor | FlatPlane::Ceiling) { m!(v an.cos(), an.sin(), 0.) } else { m!(v 0., an.cos(), an.sin()) }; Mat3A::from_cols(f, up.cross(f), up) }) };
                for (oi, rot) in rots.into_iter().enumerate() {
                    let mut st = CarState::DEFAULT; (st.phys.pos, st.phys.rot_mat) = (pos, rot); st.set_contact_flags(!tilt, [!tilt; 4]);
                    st.phys.vel = m!(v m!(sel bx.abs() > 100., -pos.x.signum() * 120., 0.), m!(sel by.abs() > 100., -pos.y.signum() * 120., 0.), m!(sel tilt, m!(sel bz > 1000., -60., 60.), 0.));
                    seed_arena_car(a, st, false); let mut f = FastPlaneCar::new(st, fc, pl);
                    if let Some(rs) = cmp(a, &mut f, fc, CarControls::default(), &format!("b {hb:?} {pl:?} {oi}")) { assert!(rs.world_contact_normal().is_none()); n += 1; }
                }
            } }
            n
        }
    }

    #[test]
    fn fast_plane_car_is_bit_exact_to_rocketsim_soccar() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (mut rng, mut tot, mut wall, mut ceil) = (Lcg(0xfeed_face_cafe_beef), 0usize, 0usize, 0usize);
            for (hi, &hb) in ALL_HITBOXES.iter().enumerate() {
                let (mut a, fc) = (make_arena(GameMode::Soccar, hb.config(), false), FastPlaneConfig::new(hb.config()));
                for tr in 0..80 {
                    let pl = match tr % 8 { 0..=4 => FlatPlane::Floor, 5 => FlatPlane::LeftWall, 6 => FlatPlane::RightWall, _ => FlatPlane::Ceiling };
                    let st = seed_plane(&mut rng, pl); seed_arena_car(&mut a, st, false);
                    let (a0, b0, c0) = (rng.f32(-1., 1.), rng.bool(0.4), rng.bool(0.25));
                    let (mut f, mut c) = (FastPlaneCar::new(st, &fc, pl), rc(&mut rng, a0, false, b0, c0));
                    for tk in 0..40 {
                        if rng.bool(0.15) { c.throttle = m!(r0 !rng.bool(0.2), rng, -1., 1.); (c.steer, c.boost, c.handbrake) = (rng.f32(-1., 1.), rng.bool(0.4), rng.bool(0.25)); }
                        c.jump ^= rng.bool(0.08);
                        if cmp(&mut a, &mut f, &fc, c, &format!("h={hi} r={tr} p={pl:?} t={tk}")).is_none() { break; }
                        tot += 1; wall += usize::from(matches!(pl, FlatPlane::LeftWall | FlatPlane::RightWall)); ceil += usize::from(pl == FlatPlane::Ceiling);
                    }
                }
            }
            assert!(tot > 10_000 && wall > 1_000 && ceil > 500);
        }
    }

    #[test]
    fn fast_plane_car_matches_ground_rearm_vs_jump_block_and_unknown_bailout() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (cfg, mut st) = (Hitbox::Octane.config(), CarState::DEFAULT); let (mut a, fc) = (make_arena(GameMode::Soccar, cfg, false), FastPlaneConfig::new(cfg));
            (st.phys.pos, st.phys.vel) = (m!(v 0., 0., 22.), m!(v 500., 0., -340.)); st.set_contact_flags(true, [true; 4]); seed_arena_car(&mut a, st, false);
            let (mut f, mut rearm, mut blocked, mut ok) = (FastPlaneCar::new(st, &fc, FlatPlane::Floor), false, false, false);
            for tk in 0..30 {
                let ct = cc!(throttle: 1., jump: tk == 0 || tk == 10 || tk == 22); let rs = cmp(&mut a, &mut f, &fc, ct, &format!("rearm {tk}")).unwrap(); assert!(tk >= 22 || rs.is_on_ground());
                if tk == 8 { ck!(@t !rs.has_jumped; !rs.is_jumping; f.dyn_state.jump_blocked;); rearm = true; } else if tk == 10 { ck!(@t !rs.is_jumping; !rs.has_jumped;); blocked = true; } else if tk == 22 { ck!(@t rs.is_jumping; rs.has_jumped;); ok = true; }
            }
            assert!(rearm && blocked && ok);
            let mut unk = CarState::DEFAULT; (unk.phys.pos, unk.phys.vel, unk.has_jumped, unk.jump_ticks) = (m!(v 0., 0., 17.01), m!(v 300., 0., 0.), true, 4); unk.set_contact_flags(true, [true; 4]);
            let mut fu = FastPlaneCar::new(unk, &fc, FlatPlane::Floor); assert!(fu.dyn_state.jump_elapsed_unknown && !fu.step_tick(&fc, CarControls::default()));
        }
    }

    #[test]
    fn fast_plane_config_for_config_caches_stock_and_rejects_oversized_custom() {
        blk! {
            for hb in ALL_HITBOXES {
                let (d, c) = (FastPlaneConfig::new(hb.config()), FastPlaneConfig::for_config(hb.config())); ck!(@t d.within_plane_margin; c.within_plane_margin;);
                assert_vec_bits(d.inv_inertia_local, c.inv_inertia_local, "inv_i"); assert_vec_bits(d.hitbox_offset_bt, c.hitbox_offset_bt, "off"); assert_vec_bits(d.hitbox_support_half_bt, c.hitbox_support_half_bt, "half");
                ck! { d.contact_breaking_threshold.to_bits() => c.contact_breaking_threshold.to_bits(); d.dodge_deadzone.to_bits() => c.dodge_deadzone.to_bits(); d.wheel_ray_len.map(f32::to_bits) => c.wheel_ray_len.map(f32::to_bits); }
            }
            let tuned = FastPlaneConfig::for_config(CarBodyConfig::DOMINUS.with_dodge_deadzone(0.35)); assert!(tuned.dodge_deadzone.to_bits() == 0.35f32.to_bits() && tuned.within_plane_margin);
            let giant = FastPlaneConfig::for_config(CarBodyConfig::OCTANE.with_hitbox_size(Vec3A::splat(300.))); let mut st = CarState::DEFAULT; st.phys.pos = m!(v 0., 0., 400.);
            assert!(!giant.within_plane_margin && !FastPlaneCar::new(st, &giant, FlatPlane::Floor).step_tick(&giant, CarControls::default()));
        }
    }

    #[test]
    fn fast_plane_config_rejects_non_finite_and_negative_custom_fields() {
        blk! {
            for c in STOCK_CAR_CONFIGS { assert!(FastPlaneConfig::new(c).within_plane_margin && FastPlaneConfig::for_config(c).within_plane_margin); }
            let b = CarBodyConfig::OCTANE; let (sz, off, fw, bw) = (b.hitbox_size(), b.hitbox_pos_offset(), b.front_wheels(), b.back_wheels()); let (fc, bc) = (fw.connection_point_offset, bw.connection_point_offset);
            macro_rules! bad_c { ($($e:expr);* $(;)?) => { $({ let c = $e; assert!(!FastPlaneConfig::new(c).within_plane_margin && !FastPlaneConfig::for_config(c).within_plane_margin); })* }; }
            bad_c! {
                b.with_hitbox_size(Vec3A::NAN); b.with_hitbox_size(m!(v f32::INFINITY, sz.y, sz.z)); b.with_hitbox_size(m!(v f32::NAN, sz.y, sz.z)); b.with_hitbox_size(m!(v sz.x, f32::NAN, sz.z)); b.with_hitbox_size(m!(v sz.x, sz.y, f32::NAN));
                b.with_hitbox_size(m!(v -1., sz.y, sz.z)); b.with_hitbox_size(m!(v sz.x, -1., sz.z)); b.with_hitbox_size(m!(v sz.x, sz.y, -1.)); b.with_hitbox_size(m!(v 0., sz.y, sz.z)); b.with_hitbox_size(m!(v sz.x, 0., sz.z)); b.with_hitbox_size(m!(v sz.x, sz.y, 0.));
                b.with_hitbox_pos_offset(m!(v f32::NAN, off.y, off.z)); b.with_hitbox_pos_offset(m!(v off.x, f32::INFINITY, off.z)); b.with_front_wheels(wf!(fw; wheel_radius = f32::NAN)); b.with_back_wheels(wf!(bw; wheel_radius = f32::NAN));
                b.with_front_wheels(wf!(fw; wheel_radius = -1.)); b.with_front_wheels(wf!(fw; suspension_rest_length = f32::NAN)); b.with_back_wheels(wf!(bw; suspension_rest_length = f32::NAN)); b.with_back_wheels(wf!(bw; suspension_rest_length = -1.));
                b.with_front_wheels(wf!(fw; suspension_rest_length = f32::MAX, wheel_radius = f32::MAX)); b.with_front_wheels(wf!(fw; connection_point_offset = m!(v f32::NAN, fc.y, fc.z)));
                b.with_back_wheels(wf!(bw; connection_point_offset = m!(v bc.x, bc.y, f32::NAN))); b.with_back_wheels(wf!(bw; connection_point_offset = m!(v bc.x, f32::INFINITY, bc.z)));
            }
        }
    }

    #[test]
    fn fast_plane_expanded_regions_are_bit_exact_to_rocketsim_soccar() {
        blk! {
            if !load_soccar_meshes() { return; }
            use FlatPlane::{Ceiling as C, Floor as F, LeftWall as L, RightWall as R};
            for &(pl, x, y, z) in &tbl! {
                F, 0., 4608., 17.; F, 2304., 4608., 36.; F, 2688., 4608., 36.; F, 3072., 4096., 17.; F, 3584., 0., 17.; F, 0., 4240., 17.; F, 1800., 4750., 17.; F, 2303., 4750., 17.; F, 2500., 4698., 17.; F, 2780., 4565., 17.;
                F, 3200., 4146., 17.; F, 3450., 3692., 17.; F, 3589., 3414., 17.; F, 3589., 1000., 17.; F, 0., 5120., 17.; F, 0., 5230., 17.; F, 623., 5230., 17.; F, 823., 4860., 17.; F, 668., 5768., 250.; F, 668., 5768., 370.;
                F, 3934., 3500., 200.; F, 3100., 4700., 200.; F, 1500., 4995., 200.; F, 3952., 3620., 350.; F, 3250., 4635., 350.; F, 1500., 4995., 350.; F, 3971., 3590., 800.; F, 3250., 4638., 800.; F, 1500., 4995., 800.;
                F, 3957., 3620., 1400.; F, 3250., 4628., 1400.; F, 1500., 4980., 1400.; F, 3860., 3655., 1600.; F, 3100., 4645., 1600.; F, 1500., 4884., 1600.; C, 2635., 4208., 2031.; C, 3000., 3844., 2031.; C, 3347., 3260., 2031.; C, 3347., 0., 2031.; C, 0., 4211., 2031.; C, 3250., 4638., 800.;
            } { for s in [-1., 1.] { for t in [-1., 1.] { let p = m!(v s * x, t * y, z); assert!(pl.contains_pos(p)); if pl == F || z > 1926. { assert_eq!(select_plane_for_pos(p), Some(pl)); } } } }
            for &(pl, x, y, z) in &tbl! { L, -4079., 3201., 480.; L, -4079., 3201., 1299.; L, -3900., 3650., 800.; L, -3500., 3500., 200.; L, -3800., 3700., 1600.; R, 4079., 3201., 480.; R, 4079., 3201., 1299.; R, 3900., 3650., 800.; } {
                for t in [-1., 1.] { let p = m!(v x, t * y, z); assert!(pl.contains_pos(p)); if x.abs() >= 3974. { assert_eq!(select_plane_for_pos(p), Some(pl)); } }
            }
            for &(pl, x, y, z) in &tbl! {
                F, 3591., 0., 17.; F, 1500., 4755., 17.; F, 3200., 4150., 17.; F, 0., 5235., 17.; F, 630., 5200., 17.; F, 830., 4850., 17.; F, 3975., 0., 800.; F, 0., 5000., 800.; F, 0., 5775., 300.;
                C, 3350., 0., 2031.; C, 0., 4215., 2031.; C, 3100., 3760., 2031.; C, 0., 0., 120.; L, -4079., 3205., 800.; L, -4079., 0., 476.; L, -4079., 0., 1303.; R, 4079., 3205., 800.; R, 4079., 0., 476.; R, 4079., 0., 1303.;
            } { assert!(!pl.contains_pos(m!(v x, y, z))); }
            ck!(@t select_plane_for_pos(Vec3A::NAN).is_none(); select_plane_for_pos(Vec3A::INFINITY).is_none(););
            let scenarios = tbl! {
                F, m!(v 0., 4608., 21.); F, m!(v 2250., 4710., 21.); F, m!(v 2688., 4608., 36.); F, m!(v 0., 5130., 21.); F, m!(v 580., 5200., 21.); F, m!(v 790., 4830., 21.); F, m!(v 3072., 4096., 21.); F, m!(v 2780., 4540., 21.);
                F, m!(v 3420., 3680., 21.); F, m!(v 3575., 3380., 21.); F, m!(v 3578., 1200., 21.); F, m!(v 3920., 3480., 210.); F, m!(v 3220., 4620., 820.); F, m!(v 3840., 3640., 1600.); F, m!(v 630., 5720., 290.);
                C, m!(v 2620., 4180., 2027.); C, m!(v 2980., 3820., 2027.); C, m!(v 3325., 3250., 2027.); L, m!(v -4074., 3180., 490.); L, m!(v -4074., 3180., 1285.); L, m!(v -3890., 3640., 800.); R, m!(v 4074., 3180., 490.); R, m!(v 4074., 3180., 1285.); R, m!(v 3890., 3640., 800.);
            };
            let (mut rng, mut checked, mut goals) = (Lcg(0x0bad_f00d_cafe_4242), 0usize, 0usize);
            for (hi, &hb) in ALL_HITBOXES.iter().enumerate() {
                let (mut a, fc) = (make_arena(GameMode::Soccar, hb.config(), false), FastPlaneConfig::for_config(hb.config()));
                for (si, &(pl, bp)) in scenarios.iter().enumerate() {
                    let (sx, sy) = (m!(sel matches!(pl, L | R) || (hi + si).is_multiple_of(2), 1., -1.), m!(sel (hi + si / 2).is_multiple_of(2), 1., -1.));
                    let pos = m!(v bp.x * sx, bp.y * sy, bp.z); assert!(pl.contains_pos(pos));
                    let (rot, vel, gnd) = exp_pose(&mut rng, pl, pos, sx, sy); let mut st = CarState::DEFAULT; (st.phys.pos, st.phys.rot_mat, st.phys.vel) = (pos, rot, vel);
                    st.phys.ang_vel = m!(rvs rng, 1.5, 1.5, -2., 2.); st.set_contact_flags(gnd, [gnd; 4]); (st.boost, st.handbrake_val) = (60., m!(sel rng.bool(0.3), 0.6, 0.));
                    seed_arena_car(&mut a, st, false); let mut f = FastPlaneCar::new(st, &fc, pl);
                    for tk in 0usize..16 {
                        let ct = rc(&mut rng, m!(sel tk.is_multiple_of(5), -0.5, 1.), tk == 6 || tk == 7 || tk == 11, !tk.is_multiple_of(3), tk.is_multiple_of(4));
                        let Some(rs) = cmp(&mut a, &mut f, &fc, ct, &format!("exp {hi} {si} {tk}")) else { break; };
                        assert!(rs.world_contact_normal().is_none()); checked += 1; goals += usize::from(pl == F && rs.phys.pos.y.abs() > 5141.63 && rs.phys.pos.z < 50.);
                    }
                }
            }
            assert!(checked > 1_200 && goals > 50);
        }
    }

    #[test]
    fn fast_plane_boundary_scan_has_zero_mesh_contact() {
        blk! {
            if !load_soccar_meshes() { return; }
            use FlatPlane::{Ceiling as C, Floor as F, LeftWall as L, RightWall as R};
            let pts = tbl! {
                F, 3589.5, 0., 20., false; F, 3589.5, 3415., 20., false; F, 3589.5, 3415., 110., true; F, 3247., 4100., 20., false; F, 3247., 4100., 110., true; F, 2782., 4565., 20., false;
                F, 2782., 4565., 110., true; F, 2516., 4699., 20., false; F, 2303.5, 4751.5, 20., false; F, 2303.5, 4751.5, 110., true; F, 824.5, 4861.5, 20., false; F, 624.5, 5231.5, 20., false;
                F, 624.5, 5231.5, 110., true; F, 0., 5231.5, 20., false; F, 669.5, 5769.5, 206., true; F, 669.5, 5769.5, 374., true; F, 3935.5, 3508., 166., true; F, 3953.5, 3631., 286., true;
                F, 3972.5, 3593., 479., true; F, 3972.5, 3593., 1300.5, true; F, 3250., 4638., 800., true; F, 3958.5, 3621., 1524.5, true; F, 3861.5, 3656., 1724.5, true; C, 3348.5, 3259., 2028., false;
                C, 3348.5, 3259., 1938., true; C, 3110., 3735., 2028., false; C, 2634., 4211., 2028., false; C, 0., 4212.5, 2028., false; L, -4076., 3202.5, 478.5, false; L, -4076., 3202.5, 1300.5, false;
                L, -3985., 3202.5, 478.5, true; R, 4076., 3202.5, 478.5, false; R, 4076., 3202.5, 1300.5, false; R, 3985., 3202.5, 1300.5, true;
            };
            let mut verified = 0usize;
            for &hb in &[Hitbox::Hybrid, Hitbox::Dominus] {
                let (mut a, fc) = (make_arena(GameMode::Soccar, hb.config(), false), FastPlaneConfig::for_config(hb.config()));
                for &pt in &pts { verified += scan_pose(&mut a, &fc, hb, pt); }
            }
            assert!(verified > 700, "too few boundary poses verified: {verified}");
        }
    }

    #[test]
    fn fast_plane_step_tick_probe_tracks_step_tick() {
        blk! {
            let fc = FastPlaneConfig::for_config(Hitbox::Octane.config());
            for (lbl, pl, pos, rot, vel, ct) in tbl! {
                "floor_drive_steer_boost", FlatPlane::Floor, m!(v 0., 0., 17.01), Mat3A::IDENTITY, m!(v 1100., 0., 0.), cc!(throttle: 1., steer: 0.4, boost: true);
                "floor_powerslide", FlatPlane::Floor, m!(v -200., 300., 17.01), m!(eul 0.35, 0., 0.), m!(v 950., 350., 0.), cc!(throttle: 1., steer: -0.75, handbrake: true);
                "left_wall", FlatPlane::LeftWall, m!(v -4096. + 17.01, 0., 850.), Mat3A::from_cols(Vec3A::Y, Vec3A::Z, Vec3A::X), m!(v 0., 1200., 150.), cc!(throttle: 1., steer: 0.25, boost: true);
                "right_wall", FlatPlane::RightWall, m!(v 4096. - 17.01, 0., 850.), Mat3A::from_cols(Vec3A::Y, Vec3A::NEG_Z, Vec3A::NEG_X), m!(v 0., 1200., 150.), cc!(throttle: 1., steer: -0.25, boost: true);
                "ceiling", FlatPlane::Ceiling, m!(v 0., 0., 2048. - 17.01), basis_from_up_and_fwd(Vec3A::NEG_Z, Vec3A::X), m!(v 1400., 0., 0.), cc!(throttle: 1., steer: 0.2, boost: true);
            } {
                let mut st = CarState::DEFAULT; (st.phys.pos, st.phys.rot_mat, st.phys.vel, st.boost) = (pos, rot, vel, 100.); st.set_contact_flags(true, [true; 4]);
                let (mut ex, mut pr) = (FastPlaneCar::new(st, &fc, pl), FastPlaneCar::new(st, &fc, pl));
                for tk in 0..15usize { assert!(ex.step_tick(&fc, ct) && pr.step_tick_probe(&fc, ct), "{lbl} t={tk}"); let d = (pr.state.phys.pos - ex.state.phys.pos).length(); assert!(d < 0.5, "{lbl}: probe drifted {d:.4} UU at t={tk}"); }
            }
        }
    }
}
