use glam::{Affine3A, Mat3A, Vec3A};

use crate::{
    BallRotationMode, BallState, Car, MutatorConfig,
    bullet::{
        collision::{
            broadphase::CollisionFilterGroups,
            shapes::{collision_shape::CollisionShapes, sphere_shape::SphereShape},
        },
        dynamics::{
            discrete_dynamics_world::DiscreteDynamicsWorld,
            rigid_body::{CollisionFlags, Impulse, RigidBody, RigidBodyConstructionInfo},
        },
    },
    consts::{BT_TO_UU, UU_TO_BT, uu_to_bt_round_trip_vec},
    sim::{UserInfoType, consts, quantize::position_uu, ue3},
};

#[derive(Clone, Copy)]
pub(crate) struct Ball {
    pub state: BallState,
    pub rigid_body_idx: usize,
    rotation_mode: BallRotationMode,
    locked_rot_mat: Mat3A,
}

/// Engine safe-normal: keep a unit vector, reject near-zero, scale otherwise.
#[inline]
#[must_use]
fn ue3_safe_normal(v: Vec3A) -> Vec3A {
    let len_sq = v.length_squared();
    if len_sq == 1.0 {
        return v;
    }
    if len_sq < 1e-8 {
        return Vec3A::ZERO;
    }
    v * (1.0 / len_sq.sqrt())
}

impl Ball {
    pub(crate) fn make_ball_collision_shape(
        mutator_config: &MutatorConfig,
    ) -> (CollisionShapes, Vec3A) {
        let shape = SphereShape::new(mutator_config.ball_radius * UU_TO_BT);
        let local_inertia = shape.calculate_local_inertia(mutator_config.ball_mass);
        (CollisionShapes::Sphere(shape), local_inertia)
    }

    pub fn new(
        bullet_world: &mut DiscreteDynamicsWorld,
        mutator_config: &MutatorConfig,
        no_rot: bool,
        ball_rotation: BallRotationMode,
    ) -> Self {
        let (collision_shape, local_inertia) = Self::make_ball_collision_shape(mutator_config);

        let mut info = RigidBodyConstructionInfo::new(mutator_config.ball_mass, collision_shape);
        info.start_world_trans.translation.z = consts::ball::REST_Z * UU_TO_BT;
        info.local_inertia = local_inertia;
        info.linear_damping = mutator_config.ball_drag;
        info.linear_sleeping_threshold = 0.8;
        info.friction = consts::ball::COEFS.friction;
        info.restitution = consts::ball::COEFS.restitution;

        let mut body = RigidBody::new(info);
        body.user_idx = UserInfoType::Ball;
        body.collision_flags |= CollisionFlags::CanSleep;
        body.collision_flags |= CollisionFlags::CustomMaterialCallback;
        if no_rot {
            body.collision_flags |= CollisionFlags::NoAngularMotion;
        } else if ball_rotation == BallRotationMode::Locked {
            body.collision_flags |= CollisionFlags::LockRotation;
        }
        let rotation_mode = if no_rot {
            BallRotationMode::Simulated
        } else {
            ball_rotation
        };

        let rigid_body_idx = bullet_world.add_rigid_body(
            body,
            CollisionFilterGroups::Default as u8,
            CollisionFilterGroups::ALL,
        );

        Self {
            state: BallState::DEFAULT,
            rigid_body_idx,
            rotation_mode,
            locked_rot_mat: Mat3A::IDENTITY,
        }
    }

    pub fn set_state(&mut self, rb: &mut RigidBody, state: BallState) {
        self.state = state;
        self.sync_state_to_body(rb);
    }

    pub(crate) fn sync_state_to_body(&mut self, rb: &mut RigidBody) {
        debug_assert_eq!(rb.world_array_idx, self.rigid_body_idx);
        debug_assert_eq!(rb.user_idx, UserInfoType::Ball);

        // Report the uu value that maps back to the stored BT value, as the
        // per-tick update does. This keeps an imported state stable.
        let pos_bt = uu_to_bt_round_trip_vec(self.state.phys.pos);
        let vel_bt = uu_to_bt_round_trip_vec(self.state.phys.vel);
        self.state.phys.pos = pos_bt * BT_TO_UU;
        self.state.phys.vel = vel_bt * BT_TO_UU;

        rb.set_world_trans(Affine3A {
            matrix3: self.state.phys.rot_mat,
            translation: pos_bt,
        });
        self.state.phys.rot_mat = rb.get_world_trans().matrix3;
        rb.interp_world_trans = *rb.get_world_trans();

        rb.set_lin_vel(vel_bt);
        rb.set_ang_vel(self.state.phys.ang_vel);
        rb.clear_accum_vels();
        rb.update_inertia_tensor();

        rb.restore_activation_state(self.state.activation_state);
        rb.deactivation_time = self.state.deactivation_time;
    }

    pub(crate) fn pre_tick_update(&mut self, rb: &RigidBody) {
        if self.rotation_mode == BallRotationMode::Locked {
            self.locked_rot_mat = rb.get_world_trans().matrix3;
        }
    }

    pub(crate) fn finish_physics_tick(&mut self, rb: &mut RigidBody) {
        self.state.phys.vel = rb.lin_vel * BT_TO_UU;
        self.state.phys.ang_vel = rb.ang_vel;

        let mut trans = *rb.get_world_trans();
        self.state.phys.pos = trans.translation * BT_TO_UU;
        if self.rotation_mode == BallRotationMode::Locked {
            trans.matrix3 = self.locked_rot_mat;
            rb.set_world_trans(trans);
            self.state.phys.rot_mat = self.locked_rot_mat;
        } else {
            self.state.phys.rot_mat = trans.matrix3;
        }
        self.state.activation_state = rb.activation_state();
        self.state.deactivation_time = rb.deactivation_time;

        self.state.tick_count_since_kickoff += 1;
    }

    pub(crate) fn on_hit(
        &mut self,
        car: &mut Car,
        mutator_config: &MutatorConfig,
        tick_count: u64,
        rb: &mut RigidBody,
        ball_tick_start_vel: Vec3A,
    ) {
        // An inferred prior hit blocks only the first step after the seed.
        let can_accel = car.state.last_extra_hit_tick.is_none_or(|last_hit_tick| {
            if car.state.cache.previous_extra_hit == Some(last_hit_tick) {
                last_hit_tick != tick_count
            } else {
                last_hit_tick > tick_count || tick_count - last_hit_tick > 1
            }
        });

        if can_accel {
            let car_forward = ue3::rotator_forward(car.state.phys.rot_mat.x_axis);
            let rel_pos = position_uu(self.state.phys.pos) - position_uu(car.state.phys.pos);
            let rel_vel = ball_tick_start_vel - car.state.cache.tick_start_vel;

            let rel_speed = rel_vel
                .length()
                .min(consts::ball::car_hit_impulse::MAX_DELTA_VEL_UU);

            if rel_speed > 0.0 {
                // Match the engine safe-normal steps: normalize the relative
                // position, scale Z, normalize again, then normalize the forward
                // adjustment result.
                let mut hit_dir = ue3_safe_normal(rel_pos);
                hit_dir.z *= consts::ball::car_hit_impulse::Z_SCALE_NORMAL;
                let mut hit_dir = ue3_safe_normal(hit_dir);
                let forward_dir_adjustment = car_forward
                    * hit_dir.dot(car_forward)
                    * const { 1.0 - consts::ball::car_hit_impulse::FORWARD_SCALE };
                hit_dir = ue3_safe_normal(hit_dir - forward_dir_adjustment);

                let added_hit_impulse = hit_dir
                    * rel_speed
                    * consts::curves::BALL_CAR_EXTRA_IMPULSE_FACTOR.get_output(rel_speed)
                    * mutator_config.ball_hit_extra_force_scale;
                // Convert the velocity change to a massed impulse before applying it.
                let impulse = (added_hit_impulse * UU_TO_BT) * rb.get_mass();
                rb.add_impulse(Impulse::Linear(impulse), true, false);

                car.state.last_extra_hit_tick = Some(tick_count);
                car.state.cache.previous_extra_hit = None;
            }
        }
    }
}
