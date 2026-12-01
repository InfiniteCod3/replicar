//! Pure-Rust bit-exact free-air physics stepper and tight directional arena bounds matching RocketSim 0.3.7.
//!
//! When an airborne car has no wheel contacts, no world contact normal, stays strictly inside the Soccar
//! interior (away from all walls, floor, ceiling, and triangle-mesh AABBs), and cannot reach the ball,
//! RocketSim's Bullet world produces zero raycast hits and zero contact manifolds. Stepping the car directly
//! with [`FreeAirCar`] reproduces `Arena::step_tick()` bit-for-bit without Bullet broadphase, raycast, or
//! solver overhead.

use std::f32::consts::FRAC_PI_4;

use glam::{IVec3, Mat3A, Quat, Vec3A};
use rocketsim::consts::{BT_TO_UU, GRAVITY_Z, TICK_TIME, UU_TO_BT, car as car_consts, quantize};
use rocketsim::{BallState, CarBodyConfig, CarControls, CarState};

const MAGIC_ROUND: f32 = 8_388_608.0;
const ANGULAR_MOTION_THRESHOLD: f32 = FRAC_PI_4;
const GRAVITY_BT: Vec3A = Vec3A::new(0.0, 0.0, GRAVITY_Z * UU_TO_BT);

#[inline]
#[must_use]
pub(crate) fn round_ties_even(x: f32) -> f32 {
    if x.abs() < MAGIC_ROUND {
        let magic = MAGIC_ROUND.copysign(x);
        let rounded = (x + magic) - magic;
        if rounded == 0.0 {
            0.0f32.copysign(x)
        } else {
            rounded
        }
    } else {
        x
    }
}

#[inline]
#[must_use]
pub(crate) fn round_ties_even_vec3a(v: Vec3A) -> Vec3A {
    let limit = Vec3A::splat(MAGIC_ROUND);
    if v.abs().cmplt(limit).all() {
        let magic = limit.copysign(v);
        let rounded = (v + magic) - magic;
        Vec3A::select(rounded.cmpeq(Vec3A::ZERO), rounded.copysign(v), rounded)
    } else {
        Vec3A::new(
            round_ties_even(v.x),
            round_ties_even(v.y),
            round_ties_even(v.z),
        )
    }
}

/// Exact asymmetric 8-bit input quantization byte matching RocketSim 0.3.7 `quantize_axis_input`.
#[inline]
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

/// Exact single-axis quantization matching RocketSim 0.3.7 `quantize_axis_input`.
#[inline]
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

#[inline]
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

#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline]
#[must_use]
fn game_quat_normalize_scalar(q: Quat, min_len_sq: f32) -> Quat {
    let len_sq = q.length_squared();
    if len_sq == 0.0 || !(len_sq > min_len_sq) {
        return Quat::IDENTITY;
    }
    q.normalize()
}

fn fallback_quat_from_basis(fwd: Vec3A, right: Vec3A, up: Vec3A) -> Quat {
    let axes = [Vec3A::X, Vec3A::Y, Vec3A::Z];
    let mut columns = [fwd, right, up];
    for (column, axis) in columns.iter_mut().zip(axes) {
        *column = if column.is_finite() {
            let unit = column.normalize_or_zero();
            if unit == Vec3A::ZERO { axis } else { unit }
        } else {
            axis
        };
    }
    let quat = Quat::from_mat3a(&Mat3A::from_cols(columns[0], columns[1], columns[2]));
    if !quat.is_finite() {
        return Quat::IDENTITY;
    }
    game_quat_normalize_scalar(quat, -1.0)
}

#[inline]
#[must_use]
pub(crate) fn quat_from_basis(fwd: Vec3A, right: Vec3A, up: Vec3A) -> Quat {
    if fwd.is_normalized() && right.is_normalized() && up.is_normalized() {
        let quat = Quat::from_mat3a(&Mat3A::from_cols(fwd, right, up));
        if quat.is_normalized() {
            return quat;
        }
        return game_quat_normalize_scalar(quat, 0.0);
    }
    fallback_quat_from_basis(fwd, right, up)
}

#[inline]
#[must_use]
fn vec3a_sign_3(v: Vec3A) -> Vec3A {
    let signum = v.signum();
    Vec3A::select(v.cmpeq(Vec3A::ZERO), Vec3A::ZERO, signum)
}

#[inline]
#[must_use]
fn truncate_scaled_velocity(scaled: Vec3A, inv_scale: f32) -> Vec3A {
    const INT_LIMIT: Vec3A = Vec3A::splat(2_147_483_648.0);
    if scaled.abs().cmplt(INT_LIMIT).all() {
        scaled.trunc() * inv_scale
    } else {
        let values = scaled.to_array();
        Vec3A::new(
            (values[0] as i32 as f32) * inv_scale,
            (values[1] as i32 as f32) * inv_scale,
            (values[2] as i32 as f32) * inv_scale,
        )
    }
}

#[inline]
#[must_use]
pub(crate) fn quantize_pos_ue3(vec: Vec3A) -> Vec3A {
    (vec * quantize::POS_SCALE + 0.5).floor() * (1.0 / quantize::POS_SCALE)
}

#[inline]
#[must_use]
pub(crate) fn quantize_vel_ue3(vec: Vec3A, scale: f32) -> Vec3A {
    let inv_scale = 1.0 / scale;
    let scaled = vec * scale;
    let rounded = truncate_scaled_velocity(scaled, inv_scale);
    const OFFSET_CORRECT_FRAC: f32 = 0.1;
    let offset_mag = OFFSET_CORRECT_FRAC * inv_scale;
    rounded + (vec3a_sign_3(rounded) * offset_mag)
}

#[inline]
#[must_use]
fn game_quat_quantize_component(c: f32) -> f32 {
    const MAX: i32 = (1 << 18) - 1;
    let max_f = MAX as f32;
    let mut v = ((c * std::f32::consts::SQRT_2) * 0.5 + 0.5) * max_f;
    v = (v + v) + 0.5;
    let k = ((round_ties_even(v) as i32) >> 1).clamp(0, MAX);
    let r = k as f32 / max_f - 0.5;
    (r + r) * 0.707_106_77
}

#[inline]
#[must_use]
pub(crate) fn game_rb_state_quantize_quat(q_in: Quat) -> Quat {
    let q = game_quat_normalize_scalar(q_in, 1e-8);
    let c = [q.x, q.y, q.z, q.w];
    let a = [c[0].abs(), c[1].abs(), c[2].abs(), c[3].abs()];

    let i01 = if a[0] < a[1] { 1 } else { 0 };
    let i23 = if a[2] < a[3] { 3 } else { 2 };
    let big = if a[i01] >= a[i23] { i01 } else { i23 };
    let sign = if c[big] < 0.0 { -1.0 } else { 1.0 };

    let mut d_input = [0.0; 3];
    let mut n = 0;
    for (i, &value) in c.iter().enumerate() {
        if i != big {
            d_input[n] = value * sign;
            n += 1;
        }
    }

    let d = [
        game_quat_quantize_component(d_input[0]),
        game_quat_quantize_component(d_input[1]),
        game_quat_quantize_component(d_input[2]),
    ];

    let rest = ((1.0 - d[0] * d[0]) - d[1] * d[1]) - d[2] * d[2];
    let dropped = rest.sqrt();
    let mut o = [0.0; 4];
    n = 0;
    for (i, slot) in o.iter_mut().enumerate() {
        *slot = if i == big {
            dropped
        } else {
            let value = d[n];
            n += 1;
            value
        };
    }

    game_quat_normalize_scalar(Quat::from_xyzw(o[0], o[1], o[2], o[3]), 1e-8)
}

#[inline]
#[must_use]
pub(crate) fn dodge_direction(forward: Vec3A) -> Vec3A {
    let horizontal = Vec3A::new(forward.x, forward.y, 0.0).normalize_or_zero();
    if horizontal == Vec3A::ZERO {
        let (sin, cos) = forward.y.atan2(forward.x).sin_cos();
        return Vec3A::new(cos, sin, 0.0);
    }
    horizontal
}

#[inline]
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
pub(crate) fn integrate_orientation(
    rot_mat: &mut Mat3A,
    q_mirror: &mut Quat,
    ang_vel_world: Vec3A,
) {
    let mut angle = ang_vel_world.length_squared().sqrt();
    if angle * TICK_TIME > ANGULAR_MOTION_THRESHOLD {
        angle = ANGULAR_MOTION_THRESHOLD / TICK_TIME;
    }
    let (sin_half, cos_half) = ((angle * TICK_TIME) * 0.5).sin_cos();
    let f = if angle < 0.001 {
        TICK_TIME * 0.5 - (((TICK_TIME * TICK_TIME) * TICK_TIME) * 0.020_833_334 * angle) * angle
    } else {
        sin_half / angle
    };
    let rotation = Quat::from_xyzw(
        ang_vel_world.x * f,
        ang_vel_world.y * f,
        ang_vel_world.z * f,
        cos_half,
    );
    let o = quat_from_basis(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
    *q_mirror = game_quat_normalize_scalar(rotation * o, -1.0);
    *rot_mat = Mat3A::from_quat(*q_mirror);
}

/// Pure-Rust mirror of a single airborne RocketSim car with no wheel or world contacts.
///
/// Stores `pos_bt` and `lin_vel_bt` in Bullet meters so multi-tick rollouts preserve every bit of
/// IEEE-754 rounding from `Arena::step_tick()`.
#[derive(Clone, Copy)]
pub(crate) struct FreeAirCar {
    pos_bt: Vec3A,
    lin_vel: Vec3A,
    ang_vel: Vec3A,
    rot_mat: Mat3A,
    world_quat: Quat,
    dodge_deadzone: f32,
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
        let pos_bt = state.phys.pos * UU_TO_BT;
        let lin_vel = state.phys.vel * UU_TO_BT;
        let ang_vel = state.phys.ang_vel;
        let rot_mat = state.phys.rot_mat;
        let world_quat = quat_from_basis(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        Self {
            pos_bt,
            lin_vel,
            ang_vel,
            rot_mat,
            world_quat,
            dodge_deadzone: config.dodge_deadzone,
            state,
        }
    }

    /// Advances the airborne car by one 120 Hz tick with Soccar default mutators (`boost_pads_enabled = false`,
    /// `unlimited_flips = false`, `unlimited_double_jumps = false`, `recharge_boost_enabled = false`).
    #[inline]
    pub(crate) fn step_tick(&mut self, controls: CarControls) {
        use car_consts::{air_control, boost, drive, flip, jump, supersonic};

        const MASS: f32 = car_consts::MASS_BT;
        const INV_MASS: f32 = 1.0 / MASS;
        const START_SPEED_SQ: f32 = supersonic::START_SPEED * supersonic::START_SPEED;
        const MAINTAIN_MIN_SPEED_SQ: f32 =
            supersonic::MAINTAIN_MIN_SPEED * supersonic::MAINTAIN_MIN_SPEED;

        self.state.controls = controls.clamp();

        // 1. Limit velocities, then quantize physics state.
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

        // 2. Flip Z-damping prepass.
        if self.state.is_flipping
            && (flip::Z_DAMP_START..=flip::TORQUE_TIME).contains(&self.state.flip_time)
            && (self.lin_vel.z < 0.0 || self.state.flip_time < flip::Z_DAMP_END)
        {
            self.lin_vel.z *= 1.0 - flip::Z_DAMP_120;
        }

        // 3. Pre-tick update (0 wheel contacts, no world contact normal).
        let mut accum_lin_vel = Vec3A::ZERO;
        let mut accum_ang_vel = Vec3A::ZERO;

        let quant_throttle = quantize_axis_input(self.state.controls.throttle);
        let forward_speed_uu = self.lin_vel.dot(self.rot_mat.x_axis) * BT_TO_UU;
        let jump_pressed = self.state.controls.jump && !self.state.prev_controls().jump;

        // `update_wheels`: handbrake smoothing only (no wheel contact / sticky gate).
        let handbrake_delta = if self.state.controls.handbrake {
            drive::POWERSLIDE_RISE_RATE
        } else {
            -drive::POWERSLIDE_FALL_RATE
        } * TICK_TIME;
        self.state.handbrake_val = (self.state.handbrake_val + handbrake_delta).clamp(0.0, 1.0);

        let was_is_jumping = self.state.is_jumping;

        // `update_jump` (is_on_ground == false).
        let axes_m = Mat3A::from_quat(self.world_quat);
        let (forward_dir, right_dir, up_dir) = (axes_m.x_axis, axes_m.y_axis, axes_m.z_axis);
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

        // `update_auto_flip` (world_contact_normal == None).
        if self.state.is_auto_flipping {
            if self.state.auto_flip_timer <= 0.0 {
                self.state.is_auto_flipping = false;
                self.state.auto_flip_timer = 0.0;
            } else {
                self.ang_vel += self.state.phys.rot_mat.x_axis
                    * car_consts::autoflip::ANG_VEL_DELTA
                    * self.state.auto_flip_torque_scale;
                limit_vels(&mut self.lin_vel, &mut self.ang_vel);
                self.state.auto_flip_timer -= TICK_TIME;
            }
        }

        let prev_is_flipping = self.state.is_flipping;
        let prev_flip_time = self.state.flip_time;

        // `update_double_jump_or_flip` (is_on_ground == false).
        self.state.air_time += TICK_TIME;
        if self.state.has_jumped && !was_is_jumping && !self.state.is_jumping {
            self.state.air_time_since_jump += TICK_TIME;
        } else {
            self.state.air_time_since_jump = 0.0;
        }
        if jump_pressed && self.state.air_time_since_jump < jump::DOUBLEJUMP_MAX_DELAY {
            const PYR_SCALE: Vec3A = Vec3A::new(-1.0, 1.0, 1.0);
            let dodge_input = quantize_axis_inputs(self.state.controls.pyr() * PYR_SCALE);
            let input_magnitude = dodge_input.x.abs() + dodge_input.y.abs() + dodge_input.z.abs();
            let is_flip_input = input_magnitude >= self.dodge_deadzone;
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
                        let forward_speed_ratio = forward_speed_uu.abs() / car_consts::MAX_SPEED;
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
        } else {
            self.state.flip_time += TICK_TIME;
        }

        // `update_air_torque` (allow_dodge = true, allow_air = true).
        if self.state.is_flipping && self.state.flip_rel_torque != Vec3A::ZERO {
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
            * (dirs.transpose_mul_vec3a(self.state.phys.ang_vel) * air_control::DAMPING * retain);
        let rb_torque = (torque - damping) * air_control::TORQUE_APPLY_SCALE * TICK_TIME;
        accum_ang_vel += rb_torque;

        let throttle_scale = if self.state.is_boosting {
            1.0
        } else {
            quant_throttle
        };
        if throttle_scale != 0.0 {
            let force =
                ((forward_dir * (drive::THROTTLE_AIR_ACCEL * MASS)) * throttle_scale) * UU_TO_BT;
            accum_lin_vel += (force * INV_MASS) * TICK_TIME;
        }

        // `update_boost` (`recharge_boost_enabled == false`).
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

        // 4. Bullet world step (0 contacts, linear_damping == 0.0).
        accum_lin_vel += GRAVITY_BT * TICK_TIME;
        self.lin_vel += accum_lin_vel;
        self.ang_vel += accum_ang_vel;
        self.pos_bt += self.lin_vel * TICK_TIME;
        integrate_orientation(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);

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

        self.state.bump_cooldown_timer = (self.state.bump_cooldown_timer - TICK_TIME).max(0.0);
        self.state.set_prev_controls(self.state.controls);
        self.state.phys.pos = self.pos_bt * BT_TO_UU;
        self.state.phys.vel = self.lin_vel * BT_TO_UU;
        self.state.phys.ang_vel = self.ang_vel;
    }
}

/// Returns `true` when the oriented car `(p, rot_mat, config)` has >= 6 UU vertical clearance (for all 8
/// hitbox corners and all 4 wheel ray tips) from the floor, ceiling, and side ramps, and >= 108 UU
/// horizontal clearance from all walls and corners, guaranteeing zero chassis contacts and zero wheel ray
/// hits in Soccar.
#[inline]
#[must_use]
pub(crate) fn in_free_air_oriented(p: Vec3A, rot: Mat3A, config: &CarBodyConfig) -> bool {
    const M_XY: f32 = 108.0;
    const M_Z: f32 = 8.0;
    if !p.is_finite() {
        return false;
    }
    let ax = p.x.abs();
    let ay = p.y.abs();
    if ax >= 4096.0 - M_XY || ay >= 4336.0 - M_XY {
        return false;
    }
    // Outside corner mesh AABBs (`mesh_0..3`: |x| >= 2426 && |y| >= 3326).
    if ax >= 2426.0 - M_XY && ay >= 3326.0 - M_XY {
        return false;
    }
    let rx = rot.x_axis.z;
    let ry = rot.y_axis.z;
    let rz = rot.z_axis.z;
    let half = config.hitbox_size * 0.5;
    let off = config.hitbox_pos_offset;
    let hb_cz = p.z + rx * off.x + rz * off.z;
    let hb_hz = rx.abs() * half.x + ry.abs() * half.y + rz.abs() * half.z;
    let hb_min_z = hb_cz - hb_hz;
    let hb_max_z = hb_cz + hb_hz;

    let ray_len = config
        .front_wheels
        .suspension_rest_length
        .max(config.back_wheels.suspension_rest_length)
        + config
            .front_wheels
            .wheel_radius
            .max(config.back_wheels.wheel_radius);
    let wx_max = config
        .front_wheels
        .connection_point_offset
        .x
        .abs()
        .max(config.back_wheels.connection_point_offset.x.abs());
    let wy_max = config
        .front_wheels
        .connection_point_offset
        .y
        .abs()
        .max(config.back_wheels.connection_point_offset.y.abs());
    let wz_hi = config
        .front_wheels
        .connection_point_offset
        .z
        .max(config.back_wheels.connection_point_offset.z);
    let wz_lo = config
        .front_wheels
        .connection_point_offset
        .z
        .min(config.back_wheels.connection_point_offset.z)
        - ray_len;
    let w_xy = rx.abs() * wx_max + ry.abs() * wy_max;
    let w_z0 = rz * wz_hi;
    let w_z1 = rz * wz_lo;
    let min_z = hb_min_z.min(p.z + w_z0.min(w_z1) - w_xy) - M_Z;
    let max_z = hb_max_z.max(p.z + w_z0.max(w_z1) + w_xy) + M_Z;

    if min_z <= 0.0 || max_z >= 2044.0 {
        return false;
    }
    // Outside side floor curves (`mesh_10..13`: |x| >= 3713, z <= 355) and ceiling curves
    // (`mesh_8,9,14,15`: |x| >= 3472, z >= 1424).
    if ax >= 3472.0 - M_XY && max_z >= 1424.0 {
        return false;
    }
    if ax >= 3713.0 - M_XY && min_z <= 355.0 {
        return false;
    }
    true
}

/// Returns `true` when the entire AABB `[min, max]` (which already includes the car hitbox/wheel pad) stays
/// strictly inside the Soccar interior with zero plane or triangle-mesh contacts.
#[inline]
#[must_use]
pub(crate) fn aabb_in_free_air_interior(min: Vec3A, max: Vec3A) -> bool {
    let ax = min.x.abs().max(max.x.abs());
    let ay = min.y.abs().max(max.y.abs());
    if min.z <= 0.0 || max.z >= 2044.0 || ay >= 4336.0 || ax >= 4096.0 {
        return false;
    }
    if ax >= 2426.0 && ay >= 3326.0 {
        return false;
    }
    if ax >= 3472.0 && max.z >= 1424.0 {
        return false;
    }
    if ax >= 3713.0 && min.z <= 355.0 {
        return false;
    }
    true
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
    let ball_free = bp.z - b_disp > 110.0
        && bp.z + b_disp < 2044.0 - 110.0
        && bp.x.abs() + b_disp < 3470.0 - 110.0
        && bp.y.abs() + b_disp < 4330.0 - 110.0
        && !(bp.x.abs() + b_disp >= 2420.0 - 110.0 && bp.y.abs() + b_disp >= 3320.0 - 110.0);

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
        let ball_free = bp.z - b_disp > 110.0
            && bp.z + b_disp < 2044.0 - 110.0
            && bp.x.abs() + b_disp < 3470.0 - 110.0
            && bp.y.abs() + b_disp < 4330.0 - 110.0
            && !(bp.x.abs() + b_disp >= 2420.0 - 110.0 && bp.y.abs() + b_disp >= 3320.0 - 110.0);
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
#[allow(dead_code)]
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
    use super::*;
    use crate::hitbox::Hitbox;
    use rocketsim::{Arena, ArenaConfig, ArenaMemWeightMode, BoostPadConfig, GameMode, Team};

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

    fn assert_car_bit_exact(a: &CarState, b: &CarState, case: usize, tick: usize) {
        let tag = format!("case={case} tick={tick}");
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
    fn free_air_car_is_bit_exact_to_rocketsim_void() {
        let mut rng = Lcg(0x5eed_cafe_1234_5678);
        let hitboxes = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Plank,
            Hitbox::Breakout,
            Hitbox::Hybrid,
            Hitbox::Merc,
            Hitbox::Psyclops,
        ];
        for (h_idx, &hb) in hitboxes.iter().enumerate() {
            let mut cfg = ArenaConfig::new(GameMode::TheVoid);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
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

            for trial in 0..80 {
                let case = h_idx * 100 + trial;
                let mut st = CarState::DEFAULT;
                st.set_contact_flags(false, [false; 4]);
                st.phys.pos = Vec3A::new(
                    rng.f32(-2000.0, 2000.0),
                    rng.f32(-3000.0, 3000.0),
                    rng.f32(300.0, 1600.0),
                );
                st.phys.vel = Vec3A::new(
                    rng.f32(-2400.0, 2400.0),
                    rng.f32(-2400.0, 2400.0),
                    rng.f32(-1200.0, 1200.0),
                );
                let q = Quat::from_xyzw(
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                )
                .normalize();
                st.phys.rot_mat = Mat3A::from_quat(q);
                st.phys.ang_vel =
                    Vec3A::new(rng.f32(-6.0, 6.0), rng.f32(-6.0, 6.0), rng.f32(-6.0, 6.0));
                st.has_jumped = rng.bool(0.8);
                st.is_jumping = st.has_jumped && rng.bool(0.3);
                st.jump_ticks = if st.is_jumping {
                    (rng.next_u32() % 20) + 1
                } else {
                    rng.next_u32() % 40
                };
                st.jump_hold_broken = rng.bool(0.2);
                st.has_flipped = st.has_jumped && !st.is_jumping && rng.bool(0.4);
                st.is_flipping = st.has_flipped && rng.bool(0.7);
                st.flip_time = if st.is_flipping {
                    rng.f32(0.0, 0.70)
                } else {
                    rng.f32(0.0, 1.5)
                };
                if st.has_flipped {
                    let ang = rng.f32(0.0, std::f32::consts::TAU);
                    st.flip_rel_torque = Vec3A::new(ang.cos(), ang.sin(), 0.0);
                }
                st.has_double_jumped =
                    st.has_jumped && !st.has_flipped && !st.is_jumping && rng.bool(0.2);
                st.air_time = rng.f32(0.0, 2.0);
                st.air_time_since_jump = if st.has_jumped && !st.is_jumping {
                    rng.f32(0.0, 1.4)
                } else {
                    0.0
                };
                st.boost = if rng.bool(0.15) {
                    0.0
                } else {
                    rng.f32(0.0, 100.0)
                };
                st.is_boosting = st.boost > 0.0 && rng.bool(0.4);
                st.boosting_time = if st.is_boosting {
                    rng.f32(0.0, 0.25)
                } else {
                    0.0
                };
                st.time_since_boosted = rng.f32(0.0, 1.0);
                st.handbrake_val = rng.f32(0.0, 1.0);
                st.is_supersonic = rng.bool(0.3);
                st.supersonic_grace_timer = if st.is_supersonic {
                    rng.f32(0.0, 0.99)
                } else {
                    0.0
                };
                st.is_auto_flipping = rng.bool(0.08);
                st.auto_flip_timer = if st.is_auto_flipping {
                    rng.f32(0.0, 0.35)
                } else {
                    0.0
                };
                st.auto_flip_torque_scale = if rng.bool(0.5) { 1.0 } else { -1.0 };
                st.bump_cooldown_timer = rng.f32(0.0, 0.25);
                let prev_c = CarControls {
                    jump: rng.bool(0.3),
                    boost: st.is_boosting,
                    ..CarControls::default()
                };
                st.set_prev_controls(prev_c);

                arena.clear_persistent_manifolds();
                arena.reset_car_transient_contacts(0);
                arena.set_car_state_full(0, st);
                arena.refresh_car_sticky_gate(0);
                let mut fast = FreeAirCar::new(st, hb.config());

                for tick in 0..30 {
                    let ctrl = CarControls {
                        throttle: rng.f32(-1.1, 1.1),
                        steer: rng.f32(-1.1, 1.1),
                        pitch: rng.f32(-1.1, 1.1),
                        yaw: rng.f32(-1.1, 1.1),
                        roll: rng.f32(-1.1, 1.1),
                        jump: rng.bool(0.25),
                        boost: rng.bool(0.45),
                        handbrake: rng.bool(0.25),
                    };
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    fast.step_tick(ctrl);
                    assert_car_bit_exact(&fast.state, arena.get_car_state(0), case, tick);
                }
            }
        }
    }
}
