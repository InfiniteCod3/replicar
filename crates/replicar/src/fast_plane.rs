//! Pure-Rust bit-exact single-plane vehicle physics stepper matching RocketSim 0.3.7.
//!
//! Covers a single car moving exclusively in the interior of one Soccar static plane
//! (`Floor` z=0, `Ceiling` z=2048, `LeftWall` x=-4096, `RightWall` x=4096), including driving,
//! turning, powersliding, boosting, braking, jumping, flipping, landing, partial-wheel auto-roll,
//! and airborne flight, with zero Bullet broadphase, triangle BVH, or contact manifold overhead.
//!
//! Whenever the car leaves the plane's mesh-free exclusive region or its hitbox comes within
//! Bullet's `contact_breaking_threshold` of the plane (chassis scrape / hard nose landing),
//! [`FastPlaneCar::step_tick`] returns `false` so callers cleanly fall back to `Arena::step_tick()`.

use glam::{Affine3A, Mat3A, Quat, Vec3A, Vec3Swizzles, Vec4};
use rocketsim::consts::{
    BT_TO_UU, GRAVITY_Z, TICK_TIME, UU_TO_BT, bullet_vehicle, car as car_consts, curves, quantize,
};
use rocketsim::{CarBodyConfig, CarControls, CarState, LinearPieceCurve};

use crate::fast_air::{
    dodge_direction, game_rb_state_quantize_quat, integrate_orientation, limit_vels,
    quantize_axis_input, quantize_axis_inputs, quantize_pos_ue3, quantize_vel_ue3, quat_from_basis,
    round_ties_even, round_ties_even_vec3a,
};

const MASS: f32 = car_consts::MASS_BT;
const INV_MASS: f32 = 1.0 / MASS;
const FRICTION_SCALE: f32 = MASS / 3.0;
const GRAVITY_BT: Vec3A = Vec3A::new(0.0, 0.0, GRAVITY_Z * UU_TO_BT);
const CONVEX_DISTANCE_MARGIN: f32 = 0.04;
const CONTACT_BREAKING_THRESHOLD: f32 = 0.02;
const WHEEL_PUSHBACK_ERP: f32 = 0.1;
const COMBINE_ORDER: [usize; 4] = [1, 0, 3, 2];

/// Signed drive-torque curve matching RocketSim `sim/car/wheels.rs`.
const DRIVE_SPEED_TORQUE_FACTOR: LinearPieceCurve<5> = LinearPieceCurve::new([
    (-1410.0, 0.0),
    (-1400.0, 0.1),
    (0.0, 1.0),
    (1400.0, 0.1),
    (1410.0, 0.0),
]);

/// Which Soccar static plane is the sole static geometry reachable in this rollout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlatPlane {
    Floor,
    Ceiling,
    LeftWall,
    RightWall,
}

impl FlatPlane {
    #[inline]
    pub(crate) const fn origin_bt(self) -> Vec3A {
        match self {
            Self::Floor => Vec3A::ZERO,
            Self::Ceiling => Vec3A::new(0.0, 0.0, 2048.0 * UU_TO_BT),
            Self::LeftWall => Vec3A::new(-4096.0 * UU_TO_BT, 0.0, 1024.0 * UU_TO_BT),
            Self::RightWall => Vec3A::new(4096.0 * UU_TO_BT, 0.0, 1024.0 * UU_TO_BT),
        }
    }

    #[inline]
    pub(crate) const fn normal(self) -> Vec3A {
        match self {
            Self::Floor => Vec3A::Z,
            Self::Ceiling => Vec3A::NEG_Z,
            Self::LeftWall => Vec3A::X,
            Self::RightWall => Vec3A::NEG_X,
        }
    }

    #[inline]
    pub(crate) const fn is_identity_transform(self) -> bool {
        matches!(self, Self::Floor)
    }

    /// Returns `true` when a car at `pos` (in UU) is strictly outside all 16 Soccar triangle-mesh
    /// AABBs and strictly clear of the other three static planes (margin `122 UU` covers the full
    /// car hitbox plus wheel ray reach for every preset).
    #[inline]
    #[must_use]
    pub(crate) fn contains_pos(self, pos: Vec3A) -> bool {
        const M: f32 = 122.0;
        if !pos.is_finite() {
            return false;
        }
        let ax = pos.x.abs();
        let ay = pos.y.abs();
        if ay >= 4336.0 - M || (ax >= 2426.0 - M && ay >= 3326.0 - M) {
            return false;
        }
        match self {
            Self::Floor => {
                ax < 3713.0 - M
                    && pos.z > -10.0
                    && ((ax < 3472.0 - M && pos.z < 2048.0 - M) || pos.z < 1424.0 - M)
            }
            Self::Ceiling => ax < 3472.0 - M && pos.z > 355.0 + M && pos.z < 2058.0,
            Self::LeftWall => {
                pos.x < -3000.0 && pos.x > -4106.0 && pos.z > 355.0 + M && pos.z < 1424.0 - M
            }
            Self::RightWall => {
                pos.x > 3000.0 && pos.x < 4106.0 && pos.z > 355.0 + M && pos.z < 1424.0 - M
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
fn get_inertia_tensor(world_mat: Mat3A, inv_inertia_local: Vec3A) -> Mat3A {
    let mut scaled_mat = world_mat.transpose();
    scaled_mat.x_axis *= inv_inertia_local;
    scaled_mat.y_axis *= inv_inertia_local;
    scaled_mat.z_axis *= inv_inertia_local;
    world_mat * scaled_mat
}

#[inline]
fn suspension_strengths(front_x_bt: f32, rear_x_bt: f32) -> [f32; 4] {
    let front_dist = front_x_bt;
    let rear_dist = -rear_x_bt;
    if front_dist < 0.0 || rear_dist < 0.0 {
        let quarter = MASS * 0.25;
        [quarter, quarter, quarter, quarter]
    } else {
        let total = rear_dist + front_dist;
        let front_frac = front_dist / total;
        let front_axle = front_frac * MASS;
        let rear_axle = MASS - front_axle;
        let front_wheel = rear_axle * 0.5;
        let rear_wheel = front_axle * 0.5;
        [front_wheel, front_wheel, rear_wheel, rear_wheel]
    }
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
    dodge_deadzone: f32,
    steer_angle_curve: LinearPieceCurve<6>,
    powerslide_steer_angle_curve: LinearPieceCurve<2>,
}

impl FastPlaneConfig {
    #[must_use]
    pub(crate) fn new(config: CarBodyConfig) -> Self {
        let box_half = config.hitbox_size * UU_TO_BT * 0.5;
        let safe_margin = 0.1 * box_half.min_element();
        let margin = safe_margin.min(CONVEX_DISTANCE_MARGIN);
        let implicit_dim = box_half - margin;
        let full_half = implicit_dim + margin;
        let l = 2.0 * full_half;
        let yxx = l.yxx();
        let zzy = l.zzy();
        let local_inertia = MASS / 12.0 * (yxx * yxx + zzy * zzy);
        let inv_inertia_local = 1.0 / local_inertia;

        let hitbox_offset_bt = config.hitbox_pos_offset * UU_TO_BT;
        let local_min = hitbox_offset_bt - full_half;
        let local_max = hitbox_offset_bt + full_half;
        let sphere_center = (local_min + local_max) * 0.5;
        let sphere_radius = (local_max - local_min).length() * 0.5;
        let contact_breaking_threshold =
            (sphere_radius + sphere_center.length()) * CONTACT_BREAKING_THRESHOLD;

        let min_hit_dist = (config.hitbox_size.z * 0.5 - 2.25) * UU_TO_BT;
        let min_hit_dist_sq = min_hit_dist * min_hit_dist;

        let wheel_sus_scale = suspension_strengths(
            config.front_wheels.connection_point_offset.x * UU_TO_BT,
            config.back_wheels.connection_point_offset.x * UU_TO_BT,
        );
        let suspension_travel = bullet_vehicle::MAX_SUSPENSION_TRAVEL * UU_TO_BT;
        let mut wheel_conn_cs = [Vec3A::ZERO; 4];
        let mut wheel_rest = [0.0f32; 4];
        let mut wheel_radius = [0.0f32; 4];
        let mut wheel_ray_len = [0.0f32; 4];
        let mut wheel_max_sus = [0.0f32; 4];
        let mut wheel_pushback_thresh = [0.0f32; 4];
        for i in 0..4 {
            let front = i < 2;
            let left = i % 2 == 0;
            let wc = if front {
                &config.front_wheels
            } else {
                &config.back_wheels
            };
            let mut offset = wc.connection_point_offset;
            if left {
                offset.y *= -1.0;
            }
            let rest =
                (wc.suspension_rest_length - bullet_vehicle::MAX_SUSPENSION_TRAVEL) * UU_TO_BT;
            let radius = wc.wheel_radius * UU_TO_BT;
            wheel_conn_cs[i] = offset * UU_TO_BT;
            wheel_rest[i] = rest;
            wheel_radius[i] = radius;
            wheel_ray_len[i] = (rest + radius) + suspension_travel;
            wheel_max_sus[i] = rest + suspension_travel;
            wheel_pushback_thresh[i] = rest + radius - bullet_vehicle::SUSPENSION_SUBTRACTION;
        }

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
            three_wheels: config.three_wheels,
            dodge_deadzone: config.dodge_deadzone,
            steer_angle_curve: config.steer_angle_curve,
            powerslide_steer_angle_curve: config.powerslide_steer_angle_curve,
        }
    }
}

/// Compact per-tick dynamic state for single-plane stepping (no `CarBodyConfig` or wheel arrays).
#[derive(Clone, Copy)]
pub(crate) struct FastPlaneCar {
    plane: FlatPlane,
    pos_bt: Vec3A,
    lin_vel: Vec3A,
    ang_vel: Vec3A,
    rot_mat: Mat3A,
    world_quat: Quat,
    inv_inertia_world: Mat3A,
    sticky_gate_prev: bool,
    world_wheels_prev: u8,
    pub(crate) state: CarState,
}

#[inline]
fn cast_wheel_rays_plane(
    plane: FlatPlane,
    min_hit_dist_sq: f32,
    sources: &[Vec3A; 4],
    targets: &[Vec3A; 4],
) -> [Option<Vec3A>; 4] {
    let origin = plane.origin_bt();
    let normal = plane.normal();
    let (src_l, dst_l) = if plane.is_identity_transform() {
        (*sources, *targets)
    } else {
        (
            [
                sources[0] - origin,
                sources[1] - origin,
                sources[2] - origin,
                sources[3] - origin,
            ],
            [
                targets[0] - origin,
                targets[1] - origin,
                targets[2] - origin,
                targets[3] - origin,
            ],
        )
    };

    let sx = Vec4::new(src_l[0].x, src_l[1].x, src_l[2].x, src_l[3].x);
    let sy = Vec4::new(src_l[0].y, src_l[1].y, src_l[2].y, src_l[3].y);
    let sz = Vec4::new(src_l[0].z, src_l[1].z, src_l[2].z, src_l[3].z);
    let tx = Vec4::new(dst_l[0].x, dst_l[1].x, dst_l[2].x, dst_l[3].x);
    let ty = Vec4::new(dst_l[0].y, dst_l[1].y, dst_l[2].y, dst_l[3].y);
    let tz = Vec4::new(dst_l[0].z, dst_l[1].z, dst_l[2].z, dst_l[3].z);

    let dx = tx - sx;
    let dy = ty - sy;
    let dz = tz - sz;
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let inv_dist = Vec4::ONE / dist;
    let dir_x = dx * inv_dist;
    let dir_y = dy * inv_dist;
    let dir_z = dz * inv_dist;

    let dir_align = dir_x * normal.x + dir_y * normal.y + dir_z * normal.z;
    let dir_align_mask = dir_align.abs().cmpge(Vec4::splat(f32::EPSILON));
    if !dir_align_mask.any() {
        return [None; 4];
    }
    let normal_start = sx * normal.x + sy * normal.y + sz * normal.z;
    let t = -normal_start / dir_align;
    let t_mask = t.cmpge(Vec4::ZERO) & t.cmplt(dist);
    let hit_mask = (dir_align_mask & t_mask).bitmask() as u8;
    if hit_mask == 0 {
        return [None; 4];
    }
    let hit_fracs = (t / dist).to_array();
    let mut out = [None; 4];
    for i in 0..4 {
        if (hit_mask & (1 << i)) == 0 {
            continue;
        }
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
    }

    /// Initializes a `FastPlaneCar` identically to `clear_persistent_manifolds` +
    /// `reset_car_transient_contacts(0)` + `set_car_state_full(0, state)` +
    /// `refresh_car_sticky_gate(0)` in RocketSim 0.3.7.
    #[inline]
    #[must_use]
    pub(crate) fn new(state: CarState, cfg: &FastPlaneConfig, plane: FlatPlane) -> Self {
        let pos_bt = state.phys.pos * UU_TO_BT;
        let lin_vel = state.phys.vel * UU_TO_BT;
        let ang_vel = state.phys.ang_vel;
        let rot_mat = state.phys.rot_mat;
        let world_quat = quat_from_basis(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        let inv_inertia_world = get_inertia_tensor(rot_mat, cfg.inv_inertia_local);

        // Fast `refresh_car_sticky_gate`: count wheel rays hitting `plane`.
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
        let hits = cast_wheel_rays_plane(plane, cfg.min_hit_dist_sq, &sources, &targets);
        let count = hits.iter().filter(|h| h.is_some()).count() as u8;

        Self {
            plane,
            pos_bt,
            lin_vel,
            ang_vel,
            rot_mat,
            world_quat,
            inv_inertia_world,
            sticky_gate_prev: count > 0,
            world_wheels_prev: count,
            state,
        }
    }

    /// Exact `ConvexPlaneCollisionAlgorithm` clearance test: returns `true` when the car hitbox
    /// produces ZERO contact points against `self.plane`.
    #[inline]
    fn chassis_clears_plane(&self, cfg: &FastPlaneConfig) -> bool {
        let normal = self.plane.normal();
        let child_translation = self.pos_bt + self.rot_mat * cfg.hitbox_offset_bt;
        let local_dir = self.rot_mat.transpose_mul_vec3a(-normal);
        let support_sign = Vec3A::select(local_dir.cmplt(Vec3A::ZERO), Vec3A::NEG_ONE, Vec3A::ONE);
        let vtx = cfg.hitbox_support_half_bt * support_sign;
        let vtx_in_plane = (child_translation - self.plane.origin_bt()) + self.rot_mat * vtx;
        let distance = normal.dot(vtx_in_plane);
        distance >= cfg.contact_breaking_threshold + 1e-4
    }

    /// Advances the car by one 120 Hz tick on `self.plane`.
    /// Returns `false` if the car leaves `self.plane`'s exclusive region or makes chassis contact
    /// with the plane (in which case the caller falls back to RocketSim `Arena::step_tick()`).
    #[inline]
    pub(crate) fn step_tick(&mut self, cfg: &FastPlaneConfig, controls: CarControls) -> bool {
        use car_consts::{air_control, autoflip, autoroll, boost, drive, flip, jump, supersonic};

        const START_SPEED_SQ: f32 = supersonic::START_SPEED * supersonic::START_SPEED;
        const MAINTAIN_MIN_SPEED_SQ: f32 =
            supersonic::MAINTAIN_MIN_SPEED * supersonic::MAINTAIN_MIN_SPEED;

        self.state.controls = controls.clamp();

        // 1. Limit velocities, then quantize physics state (does NOT refresh inv_inertia_world).
        limit_vels(&mut self.lin_vel, &mut self.ang_vel);
        self.pos_bt = quantize_pos_ue3(self.pos_bt * BT_TO_UU) * UU_TO_BT;
        self.lin_vel = quantize_vel_ue3(self.lin_vel * BT_TO_UU, quantize::VEL_SCALE) * UU_TO_BT;
        self.ang_vel = quantize_vel_ue3(self.ang_vel, quantize::ANG_VEL_SCALE);
        let q = game_rb_state_quantize_quat(quat_from_basis(
            self.rot_mat.x_axis,
            self.rot_mat.y_axis,
            self.rot_mat.z_axis,
        ));
        self.world_quat = q;
        self.rot_mat = Mat3A::from_quat(q);
        self.state.phys.rot_mat = self.rot_mat;
        self.state.phys.vel = self.lin_vel * BT_TO_UU;
        self.state.phys.ang_vel = self.ang_vel;

        // Verify start-of-tick region & zero chassis-plane contact.
        if !self.plane.contains_pos(self.pos_bt * BT_TO_UU) || !self.chassis_clears_plane(cfg) {
            return false;
        }

        // 2. Flip Z-damping prepass.
        if !self.state.is_on_ground()
            && self.state.is_flipping
            && (flip::Z_DAMP_START..=flip::TORQUE_TIME).contains(&self.state.flip_time)
            && (self.lin_vel.z < 0.0 || self.state.flip_time < flip::Z_DAMP_END)
        {
            self.lin_vel.z *= 1.0 - flip::Z_DAMP_120;
        }

        // 3. Pre-tick update.
        let mut accum_lin_vel = Vec3A::ZERO;
        let mut accum_ang_vel = Vec3A::ZERO;

        let quant_throttle = quantize_axis_input(self.state.controls.throttle);
        let forward_speed_uu = self.lin_vel.dot(self.rot_mat.x_axis) * BT_TO_UU;
        let jump_pressed = self.state.controls.jump && !self.state.prev_controls().jump;
        let num_wheels_prev = self
            .state
            .wheels_with_contact()
            .iter()
            .filter(|w| w.is_some())
            .count();

        // 3a. `update_wheels`.
        let handbrake_delta = if self.state.controls.handbrake {
            drive::POWERSLIDE_RISE_RATE
        } else {
            -drive::POWERSLIDE_FALL_RATE
        } * TICK_TIME;
        self.state.handbrake_val = (self.state.handbrake_val + handbrake_delta).clamp(0.0, 1.0);

        let proc_throttle = quant_throttle;
        let proc_steer = quantize_axis_input(self.state.controls.steer);
        let real_throttle = proc_throttle;
        let abs_forward_speed_uu = forward_speed_uu.abs();
        let mut real_brake = 0.0f32;
        let mut engine_throttle = real_throttle;
        if !self.state.controls.handbrake {
            if real_throttle.abs() > drive::THROTTLE_DEADZONE {
                if abs_forward_speed_uu > drive::STOPPING_FORWARD_VEL
                    && real_throttle.signum() != forward_speed_uu.signum()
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
            DRIVE_SPEED_TORQUE_FACTOR.get_output(forward_speed_uu)
        } else {
            1.0
        };
        let mut drive_engine_force =
            ((drive_speed_scale * (engine_throttle * ENGINE_FORCE_UU)) * 0.25) * UU_TO_BT;
        let drive_brake_force = ((real_brake * BRAKE_FORCE_UU) * 0.25) * UU_TO_BT;
        let mut steer_angle = cfg.steer_angle_curve.get_output(abs_forward_speed_uu);
        if self.state.handbrake_val != 0.0 {
            let ps = cfg
                .powerslide_steer_angle_curve
                .get_output(abs_forward_speed_uu);
            steer_angle += (ps - steer_angle) * self.state.handbrake_val;
        }
        steer_angle *= proc_steer;

        let plane_normal = self.plane.normal();
        if self.sticky_gate_prev {
            // Every hitting wheel on a single flat plane has `contact_normal == plane_normal`,
            // whose sum normalizes bit-identically to `plane_normal` (1/1, 2/2, 3/3, 4/4 == 1.0).
            let upwards_dir = plane_normal;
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
            accum_lin_vel +=
                upwards_dir * sticky_force_scale * -GRAVITY_Z.abs() * TICK_TIME * UU_TO_BT;
        }

        let is_on_ground = self.state.is_on_ground();
        if is_on_ground {
            if self.state.is_flipping {
                self.state.flip_time = 0.0;
            }
            self.state.is_flipping = false;
        }

        // 3b. `update_jump`.
        let was_is_jumping = self.state.is_jumping;
        let (forward_dir, right_dir, up_dir) = (
            self.rot_mat.x_axis,
            self.rot_mat.y_axis,
            self.rot_mat.z_axis,
        );
        if !self.state.has_jumped && is_on_ground && jump_pressed {
            self.state.is_jumping = true;
            self.state.has_jumped = true;
            self.state.jump_ticks = 0;
            self.state.jump_hold_broken = false;
        }
        self.state.jump_ticks += 1;
        if self.state.is_jumping {
            if !self.state.controls.jump {
                self.state.jump_hold_broken = true;
            }
            self.state.is_jumping = self.state.jump_ticks <= jump::MIN_TICKS
                || (!self.state.jump_hold_broken
                    && self.state.controls.jump
                    && self.state.jump_ticks <= jump::MAX_TICKS);
            if !self.state.is_jumping {
                self.state.jump_ticks = 1;
            }
        }
        if self.state.is_jumping {
            if self.state.jump_ticks == 1 {
                let jump_impulse = (up_dir * (jump::IMMEDIATE_FORCE * MASS)) * UU_TO_BT;
                self.lin_vel += jump_impulse * INV_MASS;
                limit_vels(&mut self.lin_vel, &mut self.ang_vel);
            }
            let jump_force = (up_dir * (jump::ACCEL * MASS)) * UU_TO_BT;
            accum_lin_vel += (jump_force * INV_MASS) * TICK_TIME;
        }

        // 3c. `update_auto_flip` (`world_contact_normal` is guaranteed `None`).
        if self.state.is_auto_flipping {
            if self.state.auto_flip_timer <= 0.0 {
                self.state.is_auto_flipping = false;
                self.state.auto_flip_timer = 0.0;
            } else {
                self.ang_vel += self.state.phys.rot_mat.x_axis
                    * autoflip::ANG_VEL_DELTA
                    * self.state.auto_flip_torque_scale;
                limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                self.state.auto_flip_timer -= TICK_TIME;
            }
        }

        // 3d. `update_double_jump_or_flip`.
        let prev_is_flipping = self.state.is_flipping;
        let prev_flip_time = self.state.flip_time;
        let flip_ended = if is_on_ground {
            self.state.has_double_jumped = false;
            self.state.has_flipped = false;
            self.state.air_time = 0.0;
            self.state.air_time_since_jump = 0.0;
            self.state.flip_time += TICK_TIME;
            false
        } else {
            self.state.air_time += TICK_TIME;
            if self.state.has_jumped && !was_is_jumping && !self.state.is_jumping {
                self.state.air_time_since_jump += TICK_TIME;
            } else {
                self.state.air_time_since_jump = 0.0;
            }
            if jump_pressed && self.state.air_time_since_jump < jump::DOUBLEJUMP_MAX_DELAY {
                const PYR_SCALE: Vec3A = Vec3A::new(-1.0, 1.0, 1.0);
                let dodge_input = quantize_axis_inputs(self.state.controls.pyr() * PYR_SCALE);
                let input_magnitude =
                    dodge_input.x.abs() + dodge_input.y.abs() + dodge_input.z.abs();
                let is_flip_input = input_magnitude >= cfg.dodge_deadzone;
                let can_use = !self.state.is_auto_flipping
                    && !self.state.has_double_jumped
                    && !self.state.has_flipped;
                if can_use {
                    self.state.has_jumped = true;
                    if is_flip_input {
                        self.state.flip_time = 0.0;
                        self.state.has_flipped = true;
                        self.state.is_flipping = true;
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
                        if deadzone_dodge_dir.length_squared() > f32::EPSILON * f32::EPSILON {
                            self.state.flip_rel_torque = Vec3A::new(-dodge_dir.y, dodge_dir.x, 0.0);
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
                            let forward_dir_2d = dodge_direction(forward_dir);
                            let right_dir_2d = Vec3A::new(-forward_dir_2d.y, forward_dir_2d.x, 0.0);
                            let final_delta_vel = initial_dodge_vel.x * forward_dir_2d
                                + initial_dodge_vel.y * right_dir_2d;
                            let impulse_bt = final_delta_vel * UU_TO_BT;
                            self.lin_vel += impulse_bt * INV_MASS;
                            limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                        }
                    } else {
                        let jump_impulse = (up_dir * (jump::IMMEDIATE_FORCE * MASS)) * UU_TO_BT;
                        self.lin_vel += jump_impulse * INV_MASS;
                        limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                        self.state.has_double_jumped = true;
                    }
                }
            }
            if self.state.is_flipping {
                let flip_time_pre = self.state.flip_time;
                let still_flipping = self.state.has_flipped && flip_time_pre < flip::TORQUE_TIME;
                self.state.is_flipping = still_flipping;
                self.state.flip_time = if still_flipping {
                    flip_time_pre + TICK_TIME
                } else {
                    TICK_TIME
                };
                !still_flipping
            } else {
                self.state.flip_time += TICK_TIME;
                false
            }
        };

        // 3e. `update_air_torque`.
        if !is_on_ground {
            let allow_dodge = num_wheels_prev < 3;
            let allow_air = num_wheels_prev == 0;
            if self.state.is_flipping && allow_dodge && self.state.flip_rel_torque != Vec3A::ZERO {
                let rel_dodge_torque = self.state.flip_rel_torque;
                let mut pitch_scale = 1.0;
                if rel_dodge_torque.y != 0.0
                    && self.state.controls.pitch != 0.0
                    && rel_dodge_torque.y.signum() == self.state.controls.pitch.signum()
                    && prev_flip_time >= flip::PITCH_CANCEL_GATE_MIN_TIME
                {
                    pitch_scale = 1.0
                        - quantize_axis_input(-self.state.controls.pitch)
                            .abs()
                            .min(1.0);
                }
                let mut dodge_torque = round_ties_even_vec3a(Vec3A::new(
                    rel_dodge_torque.x * flip::TORQUE.x,
                    rel_dodge_torque.y * flip::TORQUE.y,
                    0.0,
                ));
                dodge_torque.y *= pitch_scale;
                dodge_torque *= TICK_TIME;
                let world_torque = Vec3A::new(
                    (dodge_torque.y * right_dir.x + dodge_torque.x * forward_dir.x)
                        + dodge_torque.z * up_dir.x,
                    (dodge_torque.y * right_dir.y + dodge_torque.x * forward_dir.y)
                        + dodge_torque.z * up_dir.y,
                    (dodge_torque.y * right_dir.z + dodge_torque.x * forward_dir.z)
                        + dodge_torque.z * up_dir.z,
                );
                accum_ang_vel += world_torque;
            }
            if allow_air {
                let inputs = quantize_axis_inputs(self.state.controls.pyr());
                let mut pitch_torque_scale = 1.0;
                if inputs != Vec3A::ZERO
                    && (prev_is_flipping
                        || self.state.is_flipping
                        || prev_flip_time < flip::PITCHLOCK_EXTRA_TIME)
                {
                    pitch_torque_scale = 0.0;
                }
                let dirs = Mat3A::from_cols(-right_dir, up_dir, -forward_dir);
                let scaled_inputs = inputs * Vec3A::new(pitch_torque_scale, 1.0, 1.0);
                let torque = if inputs != Vec3A::ZERO {
                    dirs * (scaled_inputs * air_control::TORQUE)
                } else {
                    Vec3A::ZERO
                };
                let retain = (Vec3A::ONE - scaled_inputs.abs()).with_z(1.0);
                let damping = dirs
                    * (dirs.transpose_mul_vec3a(self.state.phys.ang_vel)
                        * air_control::DAMPING
                        * retain);
                accum_ang_vel += (torque - damping) * air_control::TORQUE_APPLY_SCALE * TICK_TIME;

                let throttle_scale = if self.state.is_boosting {
                    1.0
                } else {
                    quant_throttle
                };
                if throttle_scale != 0.0 {
                    let force = ((forward_dir * (drive::THROTTLE_AIR_ACCEL * MASS))
                        * throttle_scale)
                        * UU_TO_BT;
                    accum_lin_vel += (force * INV_MASS) * TICK_TIME;
                }
            }
        }

        // 3f. `update_auto_roll` (partial 1-3 wheel world contact).
        let world_wheels = usize::from(self.world_wheels_prev);
        if quant_throttle != 0.0
            && !self.state.is_flipping
            && !flip_ended
            && world_wheels > 0
            && world_wheels < 4
            && self.sticky_gate_prev
        {
            let ground_up_dir = plane_normal;
            let ground_down_dir = -ground_up_dir;
            let cross_right = ground_up_dir.cross(forward_dir);
            let cross_fwd = ground_down_dir.cross(cross_right);
            let right_factor = 1.0 - right_dir.dot(cross_right).clamp(0.0, 1.0);
            let fwd_factor = 1.0 - forward_dir.dot(cross_fwd).clamp(0.0, 1.0);
            let torque_right = forward_dir * -right_dir.dot(ground_up_dir).signum() * right_factor;
            let torque_fwd = right_dir * forward_dir.dot(ground_up_dir).signum() * fwd_factor;
            accum_lin_vel += ground_down_dir * (autoroll::FORCE * UU_TO_BT * TICK_TIME);
            accum_ang_vel += (torque_fwd + torque_right) * (autoroll::TORQUE * TICK_TIME);
        }

        // 3g. `update_boost`.
        let mut apply_boost = false;
        if self.state.is_boosting {
            let cost = boost::USED_PER_SECOND * TICK_TIME;
            self.state.boost = (self.state.boost - cost).max(0.0);
            let depleted = self.state.boost == 0.0;
            let latch_expired =
                !self.state.controls.boost && self.state.boosting_time >= boost::MIN_TIME;
            if depleted || latch_expired {
                self.state.is_boosting = false;
                self.state.boosting_time = 0.0;
                self.state.time_since_boosted += TICK_TIME;
            } else {
                self.state.is_boosting = true;
                self.state.boosting_time += TICK_TIME;
                self.state.time_since_boosted = 0.0;
                apply_boost = true;
            }
        } else if self.state.controls.boost && self.state.boost > 0.0 {
            self.state.is_boosting = true;
            self.state.boosting_time += TICK_TIME;
            self.state.time_since_boosted = 0.0;
            apply_boost = true;
        } else {
            self.state.is_boosting = false;
            self.state.boosting_time = 0.0;
            self.state.time_since_boosted += TICK_TIME;
        }
        if apply_boost {
            let boost_dir = self.world_quat * Vec3A::X;
            let force = (boost_dir * (boost::ACCEL_GROUND * MASS)) * UU_TO_BT;
            accum_lin_vel += (force * INV_MASS) * TICK_TIME;
        }
        self.state.boost = self.state.boost.clamp(0.0, boost::MAX);

        // 3h. `bullet_vehicle.update` against `self.plane` (stack-only wheel locals).
        let chassis_trans = Affine3A {
            matrix3: self.rot_mat,
            translation: self.pos_bt,
        };
        let chassis_translation = self.pos_bt;
        let mut sources = [Vec3A::ZERO; 4];
        let mut targets = [Vec3A::ZERO; 4];
        for i in 0..4 {
            let hp = chassis_trans.transform_point3a(cfg.wheel_conn_cs[i]);
            sources[i] = hp;
            targets[i] = hp - (up_dir * cfg.wheel_ray_len[i]);
        }
        let hits = cast_wheel_rays_plane(self.plane, cfg.min_hit_dist_sq, &sources, &targets);

        let mut wheel_bools = [false; 4];
        let mut num_wheels_in_contact = 0u8;
        let mut w_cp = [Vec3A::ZERO; 4];
        let mut w_axle = [Vec3A::ZERO; 4];
        let mut w_vel_cp = [Vec3A::ZERO; 4];
        let mut w_sus_len = [0.0f32; 4];
        let mut w_sus_rel_vel = [0.0f32; 4];
        let mut w_inv_dot = [0.0f32; 4];
        let mut w_extra_pb = [0.0f32; 4];
        let mut w_lat_f = [1.0f32; 4];
        let mut w_long_f = [1.0f32; 4];

        let mut front_axle_cached: Option<Vec3A> = None;
        let non_sticky_scale = if quant_throttle == 0.0 {
            curves::NON_STICKY_FRICTION_FACTOR.get_output(plane_normal.z)
        } else {
            1.0
        };
        let denom = plane_normal.dot(up_dir);
        let (denom_ok, inv_denom) = if denom > 0.1 {
            (true, 1.0 / denom)
        } else {
            (false, 10.0)
        };

        for i in 0..4 {
            let Some(cp) = hits[i] else {
                continue;
            };
            wheel_bools[i] = true;
            num_wheels_in_contact += 1;
            let axle_dir = if i < 2 {
                *front_axle_cached.get_or_insert_with(|| {
                    Quat::from_axis_angle(up_dir.normalize().into(), steer_angle) * right_dir
                })
            } else {
                right_dir
            };
            w_cp[i] = cp;
            w_axle[i] = axle_dir;

            let wheel_trace_len_sq = (sources[i] - cp).dot(up_dir);
            let rel_pos = cp - chassis_translation;
            let vel_cp = self.lin_vel + self.ang_vel.cross(rel_pos);
            w_vel_cp[i] = vel_cp;
            let proj_vel = plane_normal.dot(vel_cp);
            w_sus_rel_vel[i] = if denom_ok { proj_vel * inv_denom } else { 0.0 };
            w_inv_dot[i] = inv_denom;
            w_sus_len[i] = (wheel_trace_len_sq - cfg.wheel_radius[i]).min(cfg.wheel_max_sus[i]);

            if wheel_trace_len_sq < cfg.wheel_pushback_thresh[i] {
                let distance = wheel_trace_len_sq - cfg.wheel_pushback_thresh[i];
                let positional_error = WHEEL_PUSHBACK_ERP * -distance / TICK_TIME;
                let vel_error = -proj_vel;
                let c0 = rel_pos.cross(plane_normal);
                let vec = self
                    .inv_inertia_world
                    .transpose_mul_vec3a(c0)
                    .cross(rel_pos);
                let jac_diag_ab_inv = 1.0 / (INV_MASS + plane_normal.dot(vec));
                let normal_impulse =
                    (positional_error * jac_diag_ab_inv + vel_error * jac_diag_ab_inv).max(0.0);
                w_extra_pb[i] = normal_impulse / 4.0;
            }

            // `refresh_friction_curves`.
            let long_dir = axle_dir.cross(plane_normal);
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
            if self.state.handbrake_val != 0.0 {
                lat_f *= 1.0
                    + (curves::HANDBRAKE_LAT_FRICTION_FACTOR.get_output(f_in) - 1.0)
                        * self.state.handbrake_val;
                long_f *= 1.0
                    + (curves::HANDBRAKE_LONG_FRICTION_FACTOR.get_output(f_in) - 1.0)
                        * self.state.handbrake_val;
            }
            if quant_throttle == 0.0 {
                lat_f *= non_sticky_scale;
                long_f *= non_sticky_scale;
            }
            w_lat_f[i] = lat_f;
            w_long_f[i] = long_f;
        }

        if num_wheels_in_contact < 3 {
            drive_engine_force /= 4.0;
        }

        if num_wheels_in_contact > 0 {
            // 1. Suspension impulses in `COMBINE_ORDER`.
            for i in COMBINE_ORDER {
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
                let contact_offset = w_cp[i] - chassis_translation;
                let f = plane_normal * base_force_scale;
                self.lin_vel += f * INV_MASS;
                self.ang_vel += self.inv_inertia_world * contact_offset.cross(f);
            }

            // 2. Compute friction impulses in `COMBINE_ORDER` (after all suspension impulses).
            let mut w_imp = [Vec3A::ZERO; 4];
            for i in COMBINE_ORDER {
                if !wheel_bools[i] {
                    continue;
                }
                let axle_dir = w_axle[i].normalize_or_zero();
                let forward_dir = plane_normal.cross(axle_dir).normalize_or_zero();

                let rel_pos1 = w_cp[i] - self.pos_bt;
                let vel1 = self.lin_vel + self.ang_vel.cross(rel_pos1);
                let a_j = self.rot_mat.transpose_mul_vec3a(rel_pos1.cross(axle_dir));
                let jac_diag_ab = INV_MASS + (cfg.inv_inertia_local * a_j).dot(a_j);
                let side_impulse = -0.2 * axle_dir.dot(vel1) * (1.0 / jac_diag_ab);

                let rolling_friction = if drive_engine_force == 0.0 {
                    if drive_brake_force == 0.0 {
                        0.0
                    } else {
                        const ROLLING_FRICTION_SCALE: f32 = 113.73963;
                        let rel_vel = w_vel_cp[i].dot(forward_dir);
                        (-rel_vel * ROLLING_FRICTION_SCALE)
                            .clamp(-drive_brake_force, drive_brake_force)
                    }
                } else {
                    -drive_engine_force / FRICTION_SCALE
                };
                w_imp[i] = (forward_dir * rolling_friction * w_long_f[i]
                    + axle_dir * side_impulse * w_lat_f[i])
                    * FRICTION_SCALE;
            }

            // 3. Apply friction impulses in `COMBINE_ORDER`.
            for i in COMBINE_ORDER {
                if !wheel_bools[i] {
                    continue;
                }
                let impulse = w_imp[i];
                if (impulse.x * impulse.x + impulse.y * impulse.y) + impulse.z * impulse.z == 0.0 {
                    continue;
                }
                let wheel_contact_offset = w_cp[i] - chassis_translation;
                let contact_up_dot = up_dir.dot(wheel_contact_offset);
                let mut wheel_rel_pos = wheel_contact_offset - up_dir * contact_up_dot;
                if cfg.three_wheels {
                    wheel_rel_pos -= up_dir * (4.0 * UU_TO_BT);
                }
                let v = impulse * TICK_TIME;
                self.lin_vel += v * INV_MASS;
                self.ang_vel += self.inv_inertia_world * wheel_rel_pos.cross(v);
            }
        }

        // 3i. `update_contact_state`.
        let now_on_ground = num_wheels_in_contact >= 3;
        self.state.set_contact_flags(now_on_ground, wheel_bools);
        self.sticky_gate_prev = num_wheels_in_contact > 0;
        self.world_wheels_prev = num_wheels_in_contact;

        // 4. Bullet step (0 contact manifolds).
        accum_lin_vel += GRAVITY_BT * TICK_TIME;
        self.lin_vel += accum_lin_vel;
        self.ang_vel += accum_ang_vel;
        self.pos_bt += self.lin_vel * TICK_TIME;
        integrate_orientation(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        self.inv_inertia_world = get_inertia_tensor(self.rot_mat, cfg.inv_inertia_local);

        // 5. Post-tick update + finish_physics_tick.
        self.state.phys.rot_mat = self.rot_mat;
        let speed_squared = (self.lin_vel * BT_TO_UU).length_squared();
        if self.state.is_supersonic {
            if speed_squared >= START_SPEED_SQ {
                self.state.supersonic_grace_timer = 0.0;
            } else if speed_squared < MAINTAIN_MIN_SPEED_SQ {
                self.state.is_supersonic = false;
                self.state.supersonic_grace_timer = 0.0;
            } else {
                self.state.supersonic_grace_timer += TICK_TIME;
                if self.state.supersonic_grace_timer >= supersonic::MAINTAIN_MAX_TIME {
                    self.state.is_supersonic = false;
                    self.state.supersonic_grace_timer = 0.0;
                }
            }
        } else if speed_squared >= START_SPEED_SQ {
            self.state.is_supersonic = true;
            self.state.supersonic_grace_timer = 0.0;
        } else {
            self.state.supersonic_grace_timer = 0.0;
        }

        if self.state.has_jumped
            && !self.state.is_jumping
            && now_on_ground
            && self.state.air_time > 0.0
        {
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
                self.state.has_jumped = false;
            }
        } else if self.state.has_jumped
            && !self.state.is_jumping
            && now_on_ground
            && self.state.jump_ticks > jump::SETTLED_REARM_TICKS
        {
            self.state.has_jumped = false;
        }

        self.state.bump_cooldown_timer = (self.state.bump_cooldown_timer - TICK_TIME).max(0.0);
        self.state.set_prev_controls(self.state.controls);
        self.state.phys.pos = self.pos_bt * BT_TO_UU;
        self.state.phys.vel = self.lin_vel * BT_TO_UU;
        self.state.phys.ang_vel = self.ang_vel;

        self.plane.contains_pos(self.state.phys.pos)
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
                st.has_jumped = !gnd && rng.bool(0.6);
                st.is_jumping = st.has_jumped && rng.bool(0.3);
                st.jump_ticks = if st.is_jumping {
                    (rng.next_u32() % 20) + 1
                } else {
                    rng.next_u32() % 30
                };
                st.jump_hold_broken = rng.bool(0.2);
                st.has_flipped = st.has_jumped && !st.is_jumping && rng.bool(0.3);
                st.is_flipping = st.has_flipped && rng.bool(0.6);
                st.flip_time = rng.f32(0.0, 0.9);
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
                arena.set_car_state_full(0, st);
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
}
