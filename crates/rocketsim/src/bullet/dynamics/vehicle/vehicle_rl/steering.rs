//! Steered axle direction for a front wheel.

use std::f32::consts::FRAC_PI_4;

use glam::{Quat, Vec3A};

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
use crate::bullet::linear_math::has_fma;
use crate::{
    bullet::linear_math::{basis_columns_from_quat, basis_columns_from_unit_quat},
    shared::math::{cosf, reduced_sin_cosf, sinf},
};

#[inline(always)]
fn has_neg_zero(v: Vec3A) -> bool {
    const NEG_ZERO: u32 = (-0.0_f32).to_bits();
    v.x.to_bits() == NEG_ZERO || v.y.to_bits() == NEG_ZERO || v.z.to_bits() == NEG_ZERO
}

/// Right column of a steered wheel, in world space.
///
/// `car_up` is the rotation axis. `car_right` is the chassis right axis in
/// world space. `steer_angle` is the steer angle in radians.
///
/// The helper builds a quaternion for `steer_angle` about `car_up`, converts
/// it to a rotation matrix, and multiplies the matrix by `car_right`. The
/// helper scales by the scalar value `2 / |q|^2`.
///
/// `car_up` must be finite and nonzero. Normalize its contribution when
/// constructing the quaternion. The caller supplies the chassis basis.
#[inline]
pub(super) fn steered_right_column(car_up: Vec3A, car_right: Vec3A, steer_angle: f32) -> Vec3A {
    steered_right_column_exact::<false>(car_up, car_right, steer_angle)
}

/// Inline exact steered right column without a `#[target_feature]` boundary.
/// Callers on `x86_64` must execute inside `#[target_feature(enable = "fma")]`.
#[inline(always)]
pub(super) fn steered_right_column_inline(
    car_up: Vec3A,
    car_right: Vec3A,
    steer_angle: f32,
) -> Vec3A {
    steered_right_column_exact::<true>(car_up, car_right, steer_angle)
}

#[inline(always)]
fn steered_right_column_exact<const INLINE_FMA: bool>(
    car_up: Vec3A,
    car_right: Vec3A,
    steer_angle: f32,
) -> Vec3A {
    let up = car_up;
    let half_angle = steer_angle * 0.5;
    if half_angle == 0.0 && up.length_squared() > 0.0 && up.is_finite() {
        // When `half_angle == 0.0` (either sign) and `up` is finite and
        // non-zero, the quaternion is `(±0, ±0, ±0, 1)` and the basis is the
        // identity with signed zeros off-diagonal. In IEEE-754 RNE, adding
        // any combination of `±0.0` to a finite lane leaves its raw bits
        // unchanged unless that lane itself is `-0.0`.
        if car_right.is_finite() && !has_neg_zero(car_right) {
            return car_right;
        }
        let q = Quat::from_vec4((up * half_angle).extend(1.0));
        return basis_columns_from_quat(q) * car_right;
    }

    let (sin_value, cos_value) = if INLINE_FMA {
        sin_cos_impl(half_angle)
    } else {
        sin_cos(half_angle)
    };

    // Use the half angle directly when it is zero and the axis is non-zero.
    // The division then has a zero numerator and no zero divisor.
    let sin_scale = if half_angle == 0.0 && up.length_squared() > 0.0 {
        half_angle
    } else {
        sin_value / up.length()
    };

    let cos_half = if half_angle == 0.0 { 1.0 } else { cos_value };

    let q = Quat::from_vec4((up * sin_scale).extend(cos_half));
    basis_columns_from_quat(q) * car_right
}

/// Fast Taylor steered right column for `step_tick_probe` (`QUANTIZE == false`).
#[inline(always)]
pub(super) fn steered_right_column_fast(
    car_up: Vec3A,
    car_right: Vec3A,
    steer_angle: f32,
) -> Vec3A {
    let half_angle = steer_angle * 0.5;
    if half_angle == 0.0 {
        return car_right;
    }

    let x2 = half_angle * half_angle;
    let up_len_sq = car_up.length_squared();
    if x2 <= 0.1 && (up_len_sq - 1.0).abs() <= 1.0e-3 {
        let x4 = x2 * x2;
        let sin_half = half_angle * (1.0 - x2 * (1.0 / 6.0) + x4 * (1.0 / 120.0));
        let cos_half = 1.0 - 0.5 * x2 + x4 * (1.0 / 24.0) - (x4 * x2) * (1.0 / 720.0);
        let inv_up_len = 0.5 * (3.0 - up_len_sq);
        let q = Quat::from_vec4((car_up * (sin_half * inv_up_len)).extend(cos_half));
        return basis_columns_from_unit_quat(q) * car_right;
    }

    steered_right_column(car_up, car_right, steer_angle)
}

#[inline]
fn sin_cos(x: f32) -> (f32, f32) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if has_fma() {
        // SAFETY: The cached runtime check reported FMA support.
        return unsafe { sin_cos_fma(x) };
    }
    sin_cos_impl(x)
}

#[inline(always)]
fn sin_cos_impl(x: f32) -> (f32, f32) {
    if x.abs() <= FRAC_PI_4 {
        reduced_sin_cosf(x)
    } else {
        sin_cos_wide(x)
    }
}

#[cold]
#[inline(never)]
fn sin_cos_wide(x: f32) -> (f32, f32) {
    (sinf(x), cosf(x))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
fn sin_cos_fma(x: f32) -> (f32, f32) {
    sin_cos_impl(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_steered_right_column(car_up: Vec3A, car_right: Vec3A, steer_angle: f32) -> Vec3A {
        let up = car_up;
        let half_angle = steer_angle * 0.5;
        let (sin_value, cos_value) = sin_cos(half_angle);
        let sin_scale = if half_angle == 0.0 && up.length_squared() > 0.0 {
            half_angle
        } else {
            sin_value / up.length()
        };
        let cos_half = if half_angle == 0.0 { 1.0 } else { cos_value };
        let q = Quat::from_vec4((up * sin_scale).extend(cos_half));
        basis_columns_from_quat(q) * car_right
    }

    fn assert_vec_bits_eq(got: Vec3A, expected: Vec3A, ctx: &str) {
        for axis in 0..3 {
            let g = got[axis];
            let e = expected[axis];
            if e.is_nan() {
                assert!(g.is_nan(), "{ctx} axis {axis}: expected NaN, got {g:?}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "{ctx} axis {axis}: got {g:?} ({:#010x}), expected {e:?} ({:#010x})",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    #[test]
    fn zero_steer_fast_path_is_bit_exact_including_neg_zero() {
        let vals = [0.0_f32, -0.0, 1.0, -1.0, 0.5, -0.25];
        let angles = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            0.15,
            -0.53,
        ];
        let ups = [
            Vec3A::new(0.0, 0.0, 1.0),
            Vec3A::new(-0.0, 0.0, -1.0),
            Vec3A::new(0.6, -0.8, 0.0),
            Vec3A::new(-0.25, 0.5, -0.8),
            Vec3A::new(0.0, 0.0, 0.0),
            Vec3A::new(-0.0, -0.0, -0.0),
            Vec3A::new(1.0e-30, 0.0, 0.0),
            Vec3A::new(1.0e30, 0.0, 0.0),
            Vec3A::new(f32::INFINITY, 0.0, 1.0),
        ];

        for &angle in &angles {
            for &up in &ups {
                for &rx in &vals {
                    for &ry in &vals {
                        for &rz in &[0.0_f32, -0.0, 1.0, -1.0] {
                            let right = Vec3A::new(rx, ry, rz);
                            let got = steered_right_column(up, right, angle);
                            let expected = reference_steered_right_column(up, right, angle);
                            assert_vec_bits_eq(
                                got,
                                expected,
                                &format!("angle={angle:?} up={up:?} right={right:?}"),
                            );
                        }
                    }
                }
            }
        }

        // Non-finite `car_right` at zero steer angle must also match.
        let right_inf = Vec3A::new(f32::INFINITY, 0.0, -0.0);
        let got = steered_right_column(Vec3A::Z, right_inf, 0.0);
        let expected = reference_steered_right_column(Vec3A::Z, right_inf, 0.0);
        assert_vec_bits_eq(got, expected, "inf car_right");
    }

    #[test]
    fn steered_right_column_fast_matches_exact() {
        let up = Vec3A::new(0.2, -0.3, 0.93).normalize();
        let right = up.cross(Vec3A::X).normalize();
        for step in -60..=60 {
            let angle = step as f32 * 0.01;
            let exact = steered_right_column(up, right, angle);
            let fast = steered_right_column_fast(up, right, angle);
            let err = (exact - fast).length();
            assert!(err < 1.0e-6, "angle={angle}: err={err} >= 1e-6");
        }
        // Wide angle triggers exact fallback.
        let wide = 1.2_f32;
        assert_vec_bits_eq(
            steered_right_column_fast(up, right, wide),
            steered_right_column(up, right, wide),
            "wide fallback",
        );
    }
}
