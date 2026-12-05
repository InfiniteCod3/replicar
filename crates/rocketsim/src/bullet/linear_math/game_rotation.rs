//! Conversions between body basis columns and quaternions.
//!
//! These routines keep a fixed operation order. Do not reorder operations or
//! change the constants; reassociation can change the output bits.
//!
//! - State import and time integration use the matrix conversion in this
//!   module.
//! - Time integration bounds the angle used by the step rotation.
//! - Quaternion normalization uses a caller-supplied minimum squared length.

use std::f32::consts::FRAC_PI_4;

use glam::{Mat3A, Quat, Vec3A, Vec3Swizzles, Vec4};

use crate::shared::math::{cosf, reduced_sin_cosf, sinf};

/// Maximum angular displacement in radians for one integration step.
const ANGULAR_MOTION_THRESHOLD: f32 = FRAC_PI_4;

/// Convert imported basis columns to a quaternion.
///
/// The columns must form a rotation matrix. This conversion keeps the scalar
/// branch order used when a rigid body imports a transform.
#[must_use]
pub(crate) fn bullet_quat_from_basis_columns(fwd: Vec3A, right: Vec3A, up: Vec3A) -> Quat {
    let m00 = fwd.x;
    let m01 = right.x;
    let m02 = up.x;
    let m10 = fwd.y;
    let m11 = right.y;
    let m12 = up.y;
    let m20 = fwd.z;
    let m21 = right.z;
    let m22 = up.z;

    let trace = m00 + m11 + m22;
    let (raw0, raw1, raw2, raw3, x);
    if trace > 0.0 {
        x = trace + 1.0;
        raw0 = m21 - m12;
        raw1 = m02 - m20;
        raw2 = m10 - m01;
        raw3 = x;
    } else if m00 < m11 {
        if m11 < m22 {
            x = m22 - m00 - m11 + 1.0;
            raw0 = m02 + m20;
            raw1 = m12 + m21;
            raw2 = x;
            raw3 = m10 - m01;
        } else {
            x = m11 - m22 - m00 + 1.0;
            raw0 = m01 + m10;
            raw1 = x;
            raw2 = m21 + m12;
            raw3 = m02 - m20;
        }
    } else if m00 < m22 {
        x = m22 - m00 - m11 + 1.0;
        raw0 = m02 + m20;
        raw1 = m12 + m21;
        raw2 = x;
        raw3 = m10 - m01;
    } else {
        x = m00 - m11 - m22 + 1.0;
        raw0 = x;
        raw1 = m10 + m01;
        raw2 = m20 + m02;
        raw3 = m21 - m12;
    }

    let s = x.sqrt();
    let scale = 0.5 / s;
    Quat::from_xyzw(raw0 * scale, raw1 * scale, raw2 * scale, raw3 * scale)
}

/// Convert current body basis columns to a quaternion.
///
/// Time integration and orientation quantization use this scalar conversion.
/// It keeps its own branch and multiplication order.
#[inline]
#[must_use]
pub(crate) fn quat_from_basis_columns(fwd: Vec3A, right: Vec3A, up: Vec3A) -> Quat {
    let m00 = fwd.x;
    let m01 = right.x;
    let m02 = up.x;
    let m10 = fwd.y;
    let m11 = right.y;
    let m12 = up.y;
    let m20 = fwd.z;
    let m21 = right.z;
    let m22 = up.z;

    let trace = (m00 + m11) + m22;
    if trace > 0.0 {
        let mut s = (trace + 1.0).sqrt();
        let w = s * 0.5;
        s = 0.5 / s;
        return Quat::from_xyzw((m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, w);
    }
    if if m00 < m11 { m11 < m22 } else { m00 < m22 } {
        let mut s = (((m22 - m00) - m11) + 1.0).sqrt();
        let z = s * 0.5;
        s = 0.5 / s;
        return Quat::from_xyzw((m02 + m20) * s, (m12 + m21) * s, z, (m10 - m01) * s);
    }
    if m00 < m11 {
        let mut s = (((m11 - m22) - m00) + 1.0).sqrt();
        let y = s * 0.5;
        s = 0.5 / s;
        return Quat::from_xyzw((m01 + m10) * s, y, (m21 + m12) * s, (m02 - m20) * s);
    }
    let mut s = (((m00 - m11) - m22) + 1.0).sqrt();
    let x = s * 0.5;
    s = 0.5 / s;
    Quat::from_xyzw(x, (m10 + m01) * s, (m20 + m02) * s, (m21 - m12) * s)
}

/// Convert a quaternion to basis columns.
///
/// Scale by the quaternion length squared before constructing the columns.
/// `q` must have a finite, nonzero length.
#[inline]
#[must_use]
pub(crate) fn basis_columns_from_quat(q: Quat) -> Mat3A {
    let quat = Vec4::from(q);
    let xyz = Vec3A::from_vec4(quat);
    let scaled = xyz * (2.0 / quat_length_squared(quat));

    let squares = xyz * scaled;
    let diagonal = 1.0 - (squares.yzx() + squares.zxy());
    let products = xyz.xxy() * scaled.yzz();
    let mixed = (scaled * q.w).zyx();
    let plus = products + mixed;
    let minus = products - mixed;

    Mat3A::from_cols(
        Vec3A::new(diagonal.x, plus.x, minus.y),
        Vec3A::new(minus.x, diagonal.y, plus.z),
        Vec3A::new(plus.y, minus.z, diagonal.z),
    )
}

/// Convert an already-normalized quaternion to basis columns without dividing
/// by squared length. Used only by `step_tick_probe` after Newton-Raphson
/// normalization guarantees `|len_sq - 1| < 1e-6`.
#[inline(always)]
#[must_use]
pub(crate) fn basis_columns_from_unit_quat(q: Quat) -> Mat3A {
    let xyz = Vec3A::from_vec4(Vec4::from(q));
    let scaled = xyz * 2.0;

    let squares = xyz * scaled;
    let diagonal = 1.0 - (squares.yzx() + squares.zxy());
    let products = xyz.xxy() * scaled.yzz();
    let mixed = (scaled * q.w).zyx();
    let plus = products + mixed;
    let minus = products - mixed;

    Mat3A::from_cols(
        Vec3A::new(diagonal.x, plus.x, minus.y),
        Vec3A::new(minus.x, diagonal.y, plus.z),
        Vec3A::new(plus.y, minus.z, diagonal.z),
    )
}

/// Convert a quaternion to the exported rotation matrix.
///
/// Normalize the quaternion, then build each column from the doubled-product
/// form. A demolished car exports this matrix form of its frozen rotation.
#[must_use]
pub(crate) fn rot_mat_from_quat(q: Quat) -> Mat3A {
    let n = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    let s = if n > 0.0 { 1.0 / n } else { 1.0 };
    let w = q.w * s;
    let x = q.x * s;
    let y = q.y * s;
    let z = q.z * s;
    Mat3A::from_cols(
        Vec3A::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        Vec3A::new(
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ),
        Vec3A::new(
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
    )
}

/// Normalize a quaternion with a fixed sum order.
///
/// Return the identity when the squared length is NaN or is not greater than
/// `min_len_sq`. Otherwise, multiply each component by the inverse length.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline]
#[must_use]
pub(crate) fn normalize_quat(q: Quat, min_len_sq: f32) -> Quat {
    let len_sq = quat_length_squared(q.into());
    if !(len_sq > min_len_sq) {
        return Quat::IDENTITY;
    }

    q * (1.0 / len_sq.sqrt())
}

#[inline]
fn quat_length_squared(q: Vec4) -> f32 {
    let [x, y, z, w] = (q * q).to_array();
    ((x + y) + z) + w
}

/// Integrate the orientation of basis columns by one time step.
///
/// `ang_vel_world` is in radians per second. `dt` is in seconds. Derive the
/// source orientation from the current columns and update `basis`.
#[inline]
pub(crate) fn integrate_orientation_basis(basis: &mut Mat3A, ang_vel_world: Vec3A, dt: f32) {
    let source = quat_from_basis_columns(basis.x_axis, basis.y_axis, basis.z_axis);
    integrate_orientation_from_quat(basis, source, ang_vel_world, dt);
}

/// Inline exact orientation integration without a `#[target_feature]` boundary
/// or atomic feature check. Callers on `x86_64` must execute with FMA enabled
/// to avoid software `fma()` calls inside `reduced_sin_cosf`.
#[inline(always)]
pub(crate) fn integrate_orientation_inline_from_quat(
    basis: &mut Mat3A,
    source: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    integrate_orientation_impl(basis, source, ang_vel_world, dt)
}

/// Fast degree-4 Taylor orientation integration for `step_tick_probe`
/// (`QUANTIZE == false`) only.
///
/// Avoids `sqrt`, `sinf`, `cosf`, division, and out-of-line FMA dispatch for
/// `x^2 = 0.25 * dt^2 * |w|^2 <= 0.01`, falling back to exact integration
/// outside that range or when the quaternion norm drifts beyond `1e-3`.
#[inline(always)]
pub(crate) fn integrate_orientation_fast(
    basis: &mut Mat3A,
    o: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    let angle_sq = ang_vel_world.length_squared();
    let half_dt = 0.5 * dt;
    let x2 = (half_dt * half_dt) * angle_sq;
    if x2 <= 0.01 {
        let x4 = x2 * x2;
        let f = half_dt * (1.0 - x2 * (1.0 / 6.0) + x4 * (1.0 / 120.0));
        let c = 1.0 - 0.5 * x2 + x4 * (1.0 / 24.0);

        let a = ang_vel_world * f;
        let o_xyz = Vec3A::from_vec4(Vec4::from(o));
        let term0 = a * o.w + o_xyz * c;
        let term1 = a.yzx() * o_xyz.zxy();
        let term2 = a.zxy() * o_xyz.yzx();
        let xyz = (term0 + term1) - term2;
        let p = Quat::from_xyzw(
            xyz.x,
            xyz.y,
            xyz.z,
            ((c * o.w - a.x * o.x) - a.y * o.y) - a.z * o.z,
        );

        let len_sq = quat_length_squared(p.into());
        if (len_sq - 1.0).abs() <= 1.0e-3 {
            let inv_len = 0.5 * (3.0 - len_sq);
            let rot = p * inv_len;
            *basis = basis_columns_from_unit_quat(rot);
            return rot;
        }
    }

    integrate_orientation_fast_fallback(basis, o, ang_vel_world, dt)
}

#[cold]
#[inline(never)]
fn integrate_orientation_fast_fallback(
    basis: &mut Mat3A,
    source: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    integrate_orientation_from_quat(basis, source, ang_vel_world, dt)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[inline(always)]
pub(crate) fn has_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};

    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_has_fma(&CACHED),
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[cold]
#[inline(never)]
fn init_has_fma(cached: &std::sync::atomic::AtomicU8) -> bool {
    let supported = std::arch::is_x86_feature_detected!("fma");
    cached.store(
        if supported { 1 } else { 2 },
        std::sync::atomic::Ordering::Relaxed,
    );
    supported
}

/// Update the basis and return its matching quaternion. The source must come
/// from converting the current basis, not the quaternion saved by the last
/// transform update. Those values can round differently.
#[inline]
pub(crate) fn integrate_orientation_from_quat(
    basis: &mut Mat3A,
    source: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if ang_vel_world != Vec3A::ZERO && has_fma() {
        // SAFETY: The cached runtime check reported FMA support.
        return unsafe { integrate_orientation_fma(basis, source, ang_vel_world, dt) };
    }

    integrate_orientation_impl(basis, source, ang_vel_world, dt)
}

#[inline(always)]
fn integrate_orientation_impl(basis: &mut Mat3A, o: Quat, ang_vel_world: Vec3A, dt: f32) -> Quat {
    let angle_sq = (ang_vel_world.x * ang_vel_world.x + ang_vel_world.y * ang_vel_world.y)
        + ang_vel_world.z * ang_vel_world.z;
    let mut angle = angle_sq.sqrt();
    if angle * dt > ANGULAR_MOTION_THRESHOLD {
        angle = ANGULAR_MOTION_THRESHOLD / dt;
    }

    let (f, c) = step_rotation_factors(angle, dt);
    let a = ang_vel_world * f;
    // Pack the three vector terms into one lane-wise operation. Each lane keeps
    // the product and addition order of the scalar form. Addition and
    // multiplication are commutative in IEEE-754, so swapping the first two
    // operands in the y and z lanes does not change the result bits.
    let o_xyz = Vec3A::from_vec4(Vec4::from(o));
    let term0 = a * o.w + o_xyz * c;
    let term1 = a.yzx() * o_xyz.zxy();
    let term2 = a.zxy() * o_xyz.yzx();
    let xyz = (term0 + term1) - term2;
    let p = Quat::from_xyzw(
        xyz.x,
        xyz.y,
        xyz.z,
        ((c * o.w - a.x * o.x) - a.y * o.y) - a.z * o.z,
    );
    let rot = normalize_quat(p, -1.0);
    *basis = basis_columns_from_quat(rot);
    rot
}

#[inline(always)]
fn step_rotation_factors(angle: f32, dt: f32) -> (f32, f32) {
    const MIN_NORMAL_BITS: u32 = f32::MIN_POSITIVE.to_bits();
    const FRAC_PI_4_BITS: u32 = FRAC_PI_4.to_bits();

    let cos_phase = (angle * dt) * 0.5;
    let abs_bits = cos_phase.to_bits() & 0x7fff_ffff;

    if angle < 0.001 {
        let series = dt * 0.5 - (((dt * dt) * dt) * 0.020_833_334 * angle) * angle;
        return (series, step_cosine(cos_phase, abs_bits));
    }

    // Scaling by a power of two commutes with rounding in the normal range.
    // Keep the original two expressions outside that range.
    if (MIN_NORMAL_BITS..=FRAC_PI_4_BITS).contains(&abs_bits) {
        let (sin, cos) = reduced_sin_cosf(cos_phase);
        (sin / angle, cos)
    } else {
        step_rotation_factors_wide(angle, dt, cos_phase)
    }
}

#[inline(always)]
fn step_cosine(phase: f32, abs_bits: u32) -> f32 {
    if abs_bits < 0x3900_0000 {
        1.0
    } else {
        step_cosine_wide(phase)
    }
}

#[cold]
#[inline(never)]
fn step_cosine_wide(phase: f32) -> f32 {
    cosf(phase)
}

#[cold]
#[inline(never)]
fn step_rotation_factors_wide(angle: f32, dt: f32, cos_phase: f32) -> (f32, f32) {
    (sinf((angle * 0.5) * dt) / angle, cosf(cos_phase))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
fn integrate_orientation_fma(
    basis: &mut Mat3A,
    source: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    integrate_orientation_impl(basis, source, ang_vel_world, dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (*state >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn quat_angle_err_rad(a: Quat, b: Quat) -> f64 {
        let to_unit_f64 = |q: Quat| {
            let v = [
                f64::from(q.x),
                f64::from(q.y),
                f64::from(q.z),
                f64::from(q.w),
            ];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            [v[0] / len, v[1] / len, v[2] / len, v[3] / len]
        };
        let ua = to_unit_f64(a);
        let ub = to_unit_f64(b);
        let dot = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3];
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        let diff_sq = (ua[0] - sign * ub[0]).powi(2)
            + (ua[1] - sign * ub[1]).powi(2)
            + (ua[2] - sign * ub[2]).powi(2)
            + (ua[3] - sign * ub[3]).powi(2);
        2.0 * (0.5 * diff_sq.sqrt()).min(1.0).asin()
    }

    #[test]
    fn integrate_orientation_fast_matches_exact_within_micro_radian() {
        let dt = 1.0 / 120.0;
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut max_ang_err = 0.0_f64;
        let mut max_mat_err = 0.0_f32;

        for i in 0..20_000 {
            let raw_q = Quat::from_xyzw(
                next_lcg(&mut seed),
                next_lcg(&mut seed),
                next_lcg(&mut seed),
                next_lcg(&mut seed),
            );
            let q = normalize_quat(raw_q, 1.0e-6);
            let ang_vel = if i == 0 {
                Vec3A::ZERO
            } else if i == 1 {
                Vec3A::new(5.5, 0.0, 0.0)
            } else {
                let raw_w = Vec3A::new(
                    next_lcg(&mut seed),
                    next_lcg(&mut seed),
                    next_lcg(&mut seed),
                );
                let mag = (next_lcg(&mut seed) * 0.5 + 0.5) * 5.5;
                raw_w.normalize_or_zero() * mag
            };

            let mut exact_basis = basis_columns_from_quat(q);
            let mut fast_basis = exact_basis;
            let exact_q = integrate_orientation_from_quat(&mut exact_basis, q, ang_vel, dt);
            let fast_q = integrate_orientation_fast(&mut fast_basis, q, ang_vel, dt);

            let ang_err = quat_angle_err_rad(exact_q, fast_q);
            max_ang_err = max_ang_err.max(ang_err);

            for (c_ex, c_fa) in [
                (exact_basis.x_axis, fast_basis.x_axis),
                (exact_basis.y_axis, fast_basis.y_axis),
                (exact_basis.z_axis, fast_basis.z_axis),
            ] {
                max_mat_err = max_mat_err.max((c_ex - c_fa).abs().max_element());
            }
        }

        assert!(
            max_ang_err < 1.0e-6,
            "integrate_orientation_fast max angular error {max_ang_err} >= 1e-6 rad"
        );
        assert!(
            max_mat_err < 1.0e-5,
            "integrate_orientation_fast max matrix error {max_mat_err} >= 1e-5"
        );

        // High angular speed and drifted norm must trigger the exact fallback.
        for (q, w) in [
            (Quat::IDENTITY, Vec3A::new(50.0, -40.0, 30.0)),
            (
                Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
                Vec3A::new(1.0, 2.0, -1.5),
            ),
        ] {
            let mut exact_basis = Mat3A::IDENTITY;
            let mut fast_basis = Mat3A::IDENTITY;
            let exact_q = integrate_orientation_from_quat(&mut exact_basis, q, w, dt);
            let fast_q = integrate_orientation_fast(&mut fast_basis, q, w, dt);
            assert_eq!(
                fast_q.to_array().map(f32::to_bits),
                exact_q.to_array().map(f32::to_bits)
            );
            assert_eq!(
                fast_basis.x_axis.to_array().map(f32::to_bits),
                exact_basis.x_axis.to_array().map(f32::to_bits)
            );
            assert_eq!(
                fast_basis.y_axis.to_array().map(f32::to_bits),
                exact_basis.y_axis.to_array().map(f32::to_bits)
            );
            assert_eq!(
                fast_basis.z_axis.to_array().map(f32::to_bits),
                exact_basis.z_axis.to_array().map(f32::to_bits)
            );
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if has_fma() {
            #[target_feature(enable = "fma")]
            fn call_inline(b: &mut Mat3A, q: Quat, w: Vec3A, dt: f32) -> Quat {
                integrate_orientation_inline_from_quat(b, q, w, dt)
            }
            let q = normalize_quat(Quat::from_xyzw(0.2, -0.4, 0.5, 0.7), 1.0e-6);
            let w = Vec3A::new(3.1, -2.7, 1.9);
            let mut b0 = basis_columns_from_quat(q);
            let mut b1 = b0;
            let q0 = integrate_orientation_from_quat(&mut b0, q, w, dt);
            // SAFETY: Checked `has_fma()` immediately above.
            let q1 = unsafe { call_inline(&mut b1, q, w, dt) };
            assert_eq!(
                q0.to_array().map(f32::to_bits),
                q1.to_array().map(f32::to_bits)
            );
            assert_eq!(
                b0.x_axis.to_array().map(f32::to_bits),
                b1.x_axis.to_array().map(f32::to_bits)
            );
            assert_eq!(
                b0.y_axis.to_array().map(f32::to_bits),
                b1.y_axis.to_array().map(f32::to_bits)
            );
            assert_eq!(
                b0.z_axis.to_array().map(f32::to_bits),
                b1.z_axis.to_array().map(f32::to_bits)
            );
        }
    }
}
