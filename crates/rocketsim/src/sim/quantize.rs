use std::f32::consts::SQRT_2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use std::{
    arch::x86_64::{__m128, _mm_cvtepi32_ps, _mm_cvttps_epi32},
    mem::transmute,
};

use glam::{Mat3A, Quat, Vec3A, Vec4, Vec4Swizzles};

use crate::{
    bullet::{
        dynamics::rigid_body::{CollisionFlags, RigidBody},
        linear_math::{
            basis_columns_from_quat, normalize_quat, quat_from_basis_columns, rot_mat_from_quat,
        },
    },
    consts::{
        BT_TO_UU, UU_TO_BT,
        car::{MAX_ANG_SPEED, MAX_SPEED},
        quantize,
    },
    sim::ue3::auto_flip_up,
};

#[derive(Clone, Copy)]
enum VecQuantizeMode {
    Position,
    Velocity,
}

/// UE3-networking-style quantization of vectors.
#[inline]
#[must_use]
fn quantize_vec_ue3(vec: Vec3A, scale: f32, quantize_mode: VecQuantizeMode) -> Vec3A {
    match quantize_mode {
        VecQuantizeMode::Position => floor_vec3a(vec * scale + 0.5) * (1.0 / scale),
        VecQuantizeMode::Velocity => {
            let inv_scale = 1.0 / scale;
            let scaled = vec * scale;

            let rounded = truncate_scaled_velocity(scaled, inv_scale);

            const OFFSET_CORRECT_FRAC: f32 = 0.1;
            let offset_mag = OFFSET_CORRECT_FRAC * inv_scale;
            let offset = Vec3A::splat(offset_mag).copysign(rounded);
            rounded + Vec3A::select(rounded.cmpeq(Vec3A::ZERO), Vec3A::ZERO, offset)
        }
    }
}

/// Branchless SSE2 floor for bounded finite vectors (`|x| < 2^23` on every lane).
///
/// Exact 0-ULP equivalence proof against IEEE-754 `f32::floor` (default
/// round-to-nearest-even mode, no FTZ/DAZ):
/// 1. Every integer in `[-2^23, 2^23]` is exact in binary32, so
///    `t = _mm_cvtepi32_ps(_mm_cvttps_epi32(x))` equals `trunc(x)` exactly for
///    `|x| < 2^23`, returning `+0.0` for `x in (-1, 1)` (including `-0.0`).
/// 2. `x >= +0.0`: `0 <= t <= x`, so `x < t` is false; `t - 0.0 == t == floor(x)`,
///    and OR-ing `x`'s sign bit (`0`) leaves `t` unchanged.
/// 3. `x == -0.0`: `t == +0.0`, `-0.0 < +0.0` is false, `t - 0.0 == +0.0`, and
///    OR-ing `x`'s sign bit (`0x8000_0000`) yields `-0.0 == floor(-0.0)`.
/// 4. `x < 0.0`, integral: `t == x <= -1.0` (sign bit `1`), `x < t` is false,
///    `t - 0.0 == x == floor(x)`, and OR-ing sign bit `1` leaves `x` unchanged.
/// 5. `x < 0.0`, non-integral (including negative subnormals):
///    `-2^23 + 1 <= t <= 0` and `x < t`, so `needs_dec` is all-ones and
///    `t - 1.0` lies in `[-2^23, -1.0]` (exact in binary32, sign bit `1`) and
///    equals `floor(x)`. OR-ing sign bit `1` leaves it unchanged.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    any(test, not(target_feature = "sse4.1"))
))]
#[inline]
#[must_use]
fn floor_vec3a_sse2_bounded(v: Vec3A) -> Vec3A {
    use std::arch::x86_64::{_mm_and_ps, _mm_cmplt_ps, _mm_or_ps, _mm_set1_ps, _mm_sub_ps};

    debug_assert!(v.abs().cmplt(Vec3A::splat(8_388_608.0)).all());

    // SAFETY: Both representations hold four f32 lanes (`16` bytes), and the
    // 4th lane is `0.0` (within `|x| < 2^23`). `sse2` is enforced by `cfg`.
    let [x, y, z, _] = unsafe {
        let raw = transmute::<[f32; 4], __m128>(v.extend(0.0).to_array());
        let trunc = _mm_cvtepi32_ps(_mm_cvttps_epi32(raw));
        let needs_dec = _mm_cmplt_ps(raw, trunc);
        let adjust = _mm_and_ps(needs_dec, _mm_set1_ps(1.0));
        let floored = _mm_sub_ps(trunc, adjust);
        let sign = _mm_and_ps(raw, _mm_set1_ps(f32::from_bits(0x8000_0000)));
        transmute::<__m128, [f32; 4]>(_mm_or_ps(floored, sign))
    };
    Vec3A::new(x, y, z)
}

/// Bit-exact lane-wise floor matching `f32::floor` without CRT `floorf` calls
/// on the fast path.
#[inline]
#[must_use]
pub fn floor_vec3a(v: Vec3A) -> Vec3A {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        use std::arch::x86_64::_mm_floor_ps;

        // SAFETY: Both representations hold four f32 lanes (`16` bytes).
        // `sse4.1` is enforced by `cfg`; `roundps` implements IEEE-754 floor.
        let [x, y, z, _] = unsafe {
            let raw = transmute::<[f32; 4], __m128>(v.extend(0.0).to_array());
            transmute::<__m128, [f32; 4]>(_mm_floor_ps(raw))
        };
        Vec3A::new(x, y, z)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "sse4.1")
    ))]
    {
        const FLOOR_LIMIT: Vec3A = Vec3A::splat(8_388_608.0);
        if v.abs().cmplt(FLOOR_LIMIT).all() {
            floor_vec3a_sse2_bounded(v)
        } else {
            Vec3A::new(v.x.floor(), v.y.floor(), v.z.floor())
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        v.floor()
    }
}

/// Truncates each scaled velocity component to `i32` and multiplies it by
/// `inv_scale`.
///
/// The vector path applies to values with a magnitude below `2^31`. In that
/// range, truncation and the saturating `as i32` cast give the same integer.
/// The scalar path keeps the saturating cast for extreme values, NaN, and
/// infinities.
#[inline]
#[must_use]
fn truncate_scaled_velocity(scaled: Vec3A, inv_scale: f32) -> Vec3A {
    const INT_LIMIT: Vec3A = Vec3A::splat(2_147_483_648.0);

    if scaled.abs().cmplt(INT_LIMIT).all() {
        // The range check already handles the exceptional cases that glam
        // checks in its general truncation path.
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let rounded = {
            // SAFETY: Both representations hold four f32 lanes. Using an
            // array also works when glam uses scalar storage.
            let [x, y, z, _] = unsafe {
                let v = transmute::<[f32; 4], __m128>(scaled.extend(0.0).to_array());
                transmute::<__m128, [f32; 4]>(_mm_cvtepi32_ps(_mm_cvttps_epi32(v)))
            };
            Vec3A::new(x, y, z)
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let rounded = scaled.trunc();

        rounded * inv_scale
    } else {
        let values = scaled.to_array();

        Vec3A::new(
            (values[0] as i32 as f32) * inv_scale,
            (values[1] as i32 as f32) * inv_scale,
            (values[2] as i32 as f32) * inv_scale,
        )
    }
}

const QUAT_COMPONENT_MAX: f32 = ((1 << 18) - 1) as f32;

#[inline]
fn quantize_quat_components(components: Vec3A) -> Vec3A {
    let v = ((components * SQRT_2) * 0.5 + 0.5) * QUAT_COMPONENT_MAX;
    let k = pack_quat_components((v + v) + 0.5);

    let r = k / QUAT_COMPONENT_MAX - 0.5;
    (r + r) * 0.707_106_77
}

#[inline]
fn pack_quat_components(doubled: Vec3A) -> Vec3A {
    // Clamp before rounding. Both endpoints are even integers. NaN and
    // negative values map to zero, as in the integer cast and clamp.
    let bounded = Vec3A::select(doubled.cmpgt(Vec3A::ZERO), doubled, Vec3A::ZERO)
        .min(Vec3A::splat(QUAT_COMPONENT_MAX * 2.0));

    // Adding 2^23 rounds a nonnegative value to the nearest even integer.
    const INTEGER_BIAS: f32 = 8_388_608.0;
    let rounded = (bounded + INTEGER_BIAS) - INTEGER_BIAS;

    // After halving, each lane is either an integer or a half-integer.
    // Subtract a quarter so rounding gives the integer part in both cases.
    let halved = rounded * 0.5 - 0.25;
    (halved + INTEGER_BIAS) - INTEGER_BIAS
}

#[inline]
pub fn quantize_quat(q_in: Quat) -> Quat {
    let q = normalize_quat(q_in, 1e-8);

    let q = Vec4::from(q);
    let abs = q.abs();

    // A tie selects the earlier component. Select a winner within each
    // pair, then compare the two winners.
    let y_wins = abs.x < abs.y;
    let w_wins = abs.z < abs.w;
    let xy = if y_wins { abs.y } else { abs.x };
    let zw = if w_wins { abs.w } else { abs.z };
    let (packed, dropped_idx) = if xy >= zw {
        if y_wins { (q.xzwy(), 1) } else { (q.yzwx(), 0) }
    } else if w_wins {
        (q, 3)
    } else {
        (q.xywz(), 2)
    };

    // Keep the other components in source order with the dropped one last.
    let sign = if packed.w < 0.0 { -1.0 } else { 1.0 };
    let d = quantize_quat_components(Vec3A::from_vec4(packed) * sign);

    // Keep the left-to-right subtraction order for the rest term.
    let sq = d * d;
    let rest = ((1.0 - sq.x) - sq.y) - sq.z;

    debug_assert!(
        rest >= 0.0,
        "largest-component decode must have non-negative rest, got {rest}"
    );

    let decoded = d.extend(rest.sqrt());
    let rotation = match dropped_idx {
        0 => decoded.wxyz(),
        1 => decoded.xwyz(),
        2 => decoded.xywz(),
        _ => decoded,
    };
    normalize_quat(Quat::from_vec4(rotation), 1e-8)
}

/// Snap a position in Unreal units to the tick-start grid.
#[inline]
pub fn position_uu(pos: Vec3A) -> Vec3A {
    quantize_vec_ue3(pos, quantize::POS_SCALE, VecQuantizeMode::Position)
}

/// Snap a velocity in Unreal units to the tick-start grid.
#[inline]
pub fn velocity_uu(vel: Vec3A) -> Vec3A {
    quantize_vec_ue3(vel, quantize::VEL_SCALE, VecQuantizeMode::Velocity)
}

/// Snap a vector with velocity-style tie-breaking at a caller-supplied scale.
#[inline]
pub fn quantize_vel_ue3(vel: Vec3A, scale: f32) -> Vec3A {
    quantize_vec_ue3(vel, scale, VecQuantizeMode::Velocity)
}

/// Quantize position, orientation, linear velocity, and angular velocity.
/// Leave orientation unchanged when angular motion is disabled. Return the
/// quantized linear velocity in Unreal units, before the unit conversion.
#[inline]
pub(super) fn quantize(body: &mut RigidBody) -> Vec3A {
    let snapped_pos = position_uu(body.get_world_pos() * BT_TO_UU);
    quantize_motion(body, snapped_pos, body.lin_vel * BT_TO_UU)
}

/// Exported rotation matrix for a car that becomes demolished in this tick.
///
/// Build the matrix from the frozen tick-start quaternion, not from the
/// tick-start basis.
pub(super) fn demolished_rot_mat(tick_start_basis: Mat3A) -> Mat3A {
    let rot = tick_start_quat(tick_start_basis);
    rot_mat_from_quat(rot)
}

/// Up direction for a grounded bump at the tick start.
///
/// Use the rotator form of the tick-start quaternion, not the basis columns.
pub(super) fn tick_start_up_axis(tick_start_basis: Mat3A) -> Vec3A {
    auto_flip_up(tick_start_quat(tick_start_basis))
}

fn tick_start_quat(tick_start_basis: Mat3A) -> Quat {
    quantize_quat(quat_from_basis_columns(
        tick_start_basis.x_axis,
        tick_start_basis.y_axis,
        tick_start_basis.z_axis,
    ))
}

/// Cap the car's speed in Unreal units before snapping to the grid.
/// A unit round trip between the cap and the snap can cross a grid boundary.
///
/// `snapped_pos` is the position already snapped in Unreal units.
/// Return the quantized velocity in Unreal units for contact callbacks.
#[inline]
pub(super) fn limit_and_quantize_car(body: &mut RigidBody, snapped_pos: Vec3A) -> Vec3A {
    let vel_uu = limit_length(body.lin_vel * BT_TO_UU, MAX_SPEED);
    body.set_ang_vel(limit_length(body.ang_vel, MAX_ANG_SPEED));

    quantize_motion(body, snapped_pos, vel_uu)
}

/// Correct speed overshoot from the quantization offset before cars interact.
#[inline]
pub(super) fn reproject_car_velocities(body: &mut RigidBody) {
    body.set_lin_vel(limit_length(body.lin_vel, MAX_SPEED * UU_TO_BT));
    body.set_ang_vel(limit_length(body.ang_vel, MAX_ANG_SPEED));
}

#[inline]
pub fn limit_length(vel: Vec3A, max: f32) -> Vec3A {
    let len_sq = vel.length_squared();
    if max * max < len_sq {
        (vel * (1.0 / len_sq.sqrt())) * max
    } else {
        vel
    }
}

#[inline]
fn quantize_motion(body: &mut RigidBody, snapped_pos: Vec3A, vel_uu: Vec3A) -> Vec3A {
    let new_pos = snapped_pos * UU_TO_BT;
    let new_vel = velocity_uu(vel_uu);
    let new_ang_vel = quantize_vec_ue3(
        body.ang_vel,
        quantize::ANG_VEL_SCALE,
        VecQuantizeMode::Velocity,
    );

    body.set_lin_vel(new_vel * UU_TO_BT);
    body.set_ang_vel(new_ang_vel);

    if body.collision_flags & CollisionFlags::NoAngularMotion != 0 {
        body.set_world_pos(new_pos);
        return new_vel;
    }

    let mut trans = *body.get_world_trans();
    let basis = trans.matrix3;
    let rot = quantize_quat(quat_from_basis_columns(
        basis.x_axis,
        basis.y_axis,
        basis.z_axis,
    ));

    trans.translation = new_pos;
    trans.matrix3 = basis_columns_from_quat(rot);
    body.set_world_trans_and_rot(trans, rot);
    new_vel
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_floor_bits_eq(input: f32, got: f32) {
        let expected = input.floor();
        if expected.is_nan() {
            assert!(
                got.is_nan(),
                "expected NaN for input {input:?} ({:#010x}), got {got:?} ({:#010x})",
                input.to_bits(),
                got.to_bits()
            );
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "floor mismatch for input {input:?} ({:#010x}): got {got:?} ({:#010x}), expected {expected:?} ({:#010x})",
                input.to_bits(),
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn next_lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 32) as u32
    }

    #[test]
    fn quantize_floor_sse2_matches_std_floor_exhaustive_edges() {
        let edges: &[f32] = &[
            0.0,
            -0.0,
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x0000_0002),
            f32::from_bits(0x8000_0002),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-12,
            -1e-12,
            0.25,
            -0.25,
            0.5,
            -0.5,
            0.75,
            -0.75,
            f32::from_bits(0x3f7f_ffff),
            f32::from_bits(0xbf7f_ffff),
            1.0,
            -1.0,
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0xbf80_0001),
            1.5,
            -1.5,
            2.0,
            -2.0,
            2.5,
            -2.5,
            3.0,
            -3.0,
            99.5,
            -99.5,
            100.0,
            -100.0,
            4_194_303.5,
            -4_194_303.5,
            4_194_304.0,
            -4_194_304.0,
            4_194_304.5,
            -4_194_304.5,
            8_388_606.5,
            -8_388_606.5,
            8_388_607.0,
            -8_388_607.0,
            8_388_607.5,
            -8_388_607.5,
            8_388_608.0,
            -8_388_608.0,
            8_388_609.0,
            -8_388_609.0,
            16_777_216.0,
            -16_777_216.0,
            1e20,
            -1e20,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_1234),
        ];

        for &x in edges {
            let v = Vec3A::splat(x);
            let got = floor_vec3a(v);
            assert_floor_bits_eq(x, got.x);
            assert_floor_bits_eq(x, got.y);
            assert_floor_bits_eq(x, got.z);

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if x.abs() < 8_388_608.0 {
                let got_sse2 = floor_vec3a_sse2_bounded(v);
                assert_floor_bits_eq(x, got_sse2.x);
                assert_floor_bits_eq(x, got_sse2.y);
                assert_floor_bits_eq(x, got_sse2.z);
            }
        }

        // Mixed-lane vectors combining bounded, boundary, and exceptional values.
        for (i, &x) in edges.iter().enumerate() {
            let y = edges[(i * 7 + 3) % edges.len()];
            let z = edges[(i * 13 + 11) % edges.len()];
            let v = Vec3A::new(x, y, z);
            let got = floor_vec3a(v);
            assert_floor_bits_eq(x, got.x);
            assert_floor_bits_eq(y, got.y);
            assert_floor_bits_eq(z, got.z);

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if x.abs() < 8_388_608.0 && y.abs() < 8_388_608.0 && z.abs() < 8_388_608.0 {
                let got_sse2 = floor_vec3a_sse2_bounded(v);
                assert_floor_bits_eq(x, got_sse2.x);
                assert_floor_bits_eq(y, got_sse2.y);
                assert_floor_bits_eq(z, got_sse2.z);
            }
        }

        // 100k LCG float vectors across raw bit patterns, wide bounded values, and near-zero values.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        for iter in 0..100_000u32 {
            let v = match iter % 3 {
                0 => Vec3A::new(
                    f32::from_bits(next_lcg(&mut seed)),
                    f32::from_bits(next_lcg(&mut seed)),
                    f32::from_bits(next_lcg(&mut seed)),
                ),
                1 => {
                    let map = |r: u32| ((r as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32 * 9e6;
                    Vec3A::new(
                        map(next_lcg(&mut seed)),
                        map(next_lcg(&mut seed)),
                        map(next_lcg(&mut seed)),
                    )
                }
                _ => {
                    let map = |r: u32| ((r as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32 * 10.0;
                    Vec3A::new(
                        map(next_lcg(&mut seed)),
                        map(next_lcg(&mut seed)),
                        map(next_lcg(&mut seed)),
                    )
                }
            };

            let got = floor_vec3a(v);
            assert_floor_bits_eq(v.x, got.x);
            assert_floor_bits_eq(v.y, got.y);
            assert_floor_bits_eq(v.z, got.z);

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if v.abs().cmplt(Vec3A::splat(8_388_608.0)).all() {
                let got_sse2 = floor_vec3a_sse2_bounded(v);
                assert_floor_bits_eq(v.x, got_sse2.x);
                assert_floor_bits_eq(v.y, got_sse2.y);
                assert_floor_bits_eq(v.z, got_sse2.z);
            }
        }

        // Verify `position_uu` matches the reference expression bit-for-bit.
        let pos_samples = [
            Vec3A::new(0.0, -0.0, 92.75),
            Vec3A::new(-0.005, 0.005, f32::from_bits((-0.005_f32).to_bits() - 1)),
            Vec3A::new(-4096.125, 5120.375, 2044.995),
            Vec3A::new(-83_886.08, 83_886.08, -1e10),
        ];
        for pos in pos_samples {
            let got = position_uu(pos);
            let shifted = pos * quantize::POS_SCALE + 0.5;
            let expected = Vec3A::new(shifted.x.floor(), shifted.y.floor(), shifted.z.floor())
                * (1.0 / quantize::POS_SCALE);
            assert_eq!(got.x.to_bits(), expected.x.to_bits());
            assert_eq!(got.y.to_bits(), expected.y.to_bits());
            assert_eq!(got.z.to_bits(), expected.z.to_bits());
        }
    }
}
