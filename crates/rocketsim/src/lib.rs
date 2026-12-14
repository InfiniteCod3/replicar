//! Simulate Rocket League games at maximum efficiency.
//!
//! RocketSim steps a full game ([`Arena`]) at 120 Hz using Unreal units
//! (50 uu = 1 m, see [`consts::BT_TO_UU`]).
//!
//! Collision meshes must be loaded once via [`init`] before creating a Soccar [`Arena`].

#![allow(
    clippy::suboptimal_flops,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]

mod base;
mod bullet;
mod glam_inc;
mod logging;
pub mod shared;
mod sim;
///////////

pub use base::*;
pub use glam_inc::*;

pub use crate::{shared::LinearPieceCurve, sim::*};

#[doc(hidden)]
pub mod fast_support {
    use glam::Vec3A;

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    pub use crate::bullet::linear_math::has_fma;
    pub use crate::{
        bullet::{
            dynamics::vehicle::vehicle_rl::steering::{
                steered_right_column, steered_right_column_fast, steered_right_column_inline,
            },
            linear_math::{
                basis_columns_from_quat, basis_columns_from_unit_quat,
                bullet_quat_from_basis_columns, cross_unfused, integrate_orientation_basis,
                integrate_orientation_fast, integrate_orientation_from_quat,
                integrate_orientation_inline_from_quat, normalize_quat, quat_from_basis_columns,
                world_inverse_inertia,
            },
        },
        sim::{
            car::inertia::{torque_delta, torque_delta_transposed, world_inertia_columns},
            quantize::{
                floor_vec3a, limit_length, position_uu, quantize_quat, quantize_vel_ue3,
                velocity_uu,
            },
            ue3::{
                auto_flip_up, dodge_direction, dodge_yaw_units, quat_axes, quat_rotate,
                rotator_forward, rotator_sin, rotator_units, sin_tab,
            },
        },
    };

    #[inline(always)]
    pub fn round_ties_even(x: f32) -> f32 {
        crate::shared::round_ties_even(x)
    }

    #[inline(always)]
    pub fn round_ties_even_vec3a(v: Vec3A) -> Vec3A {
        crate::shared::round_ties_even_vec3a(v)
    }

    #[inline(always)]
    pub fn cosf(x: f32) -> f32 {
        crate::shared::ucrt_math::cosf(x)
    }

    #[inline(always)]
    pub fn sinf(x: f32) -> f32 {
        crate::shared::ucrt_math::sinf(x)
    }

    #[inline(always)]
    pub fn ucrt_cosf(x: f32) -> f32 {
        crate::shared::ucrt_math::ucrt_cosf(x)
    }

    #[inline(always)]
    pub fn ucrt_sinf(x: f32) -> f32 {
        crate::shared::ucrt_math::ucrt_sinf(x)
    }

    #[inline(always)]
    pub fn reduced_sin_cosf(x: f32) -> (f32, f32) {
        crate::shared::ucrt_math::reduced_sin_cosf(x)
    }

    #[inline(always)]
    pub fn uu_to_bt_round_trip(value: f32) -> f32 {
        crate::sim::consts::uu_to_bt_round_trip(value)
    }

    #[inline(always)]
    pub fn uu_to_bt_round_trip_vec(value: Vec3A) -> Vec3A {
        crate::sim::consts::uu_to_bt_round_trip_vec(value)
    }
}
