//! Pure-Rust bit-exact free-air physics stepper and tight directional arena bounds matching RocketSim 0.4.0.
//!
//! When an airborne car has no wheel contacts, no world contact normal, stays strictly inside the Soccar
//! interior (away from all walls, floor, ceiling, and triangle-mesh AABBs), and cannot reach the ball,
//! RocketSim's Bullet world produces zero raycast hits and zero contact manifolds. Stepping the car directly
//! with [`FreeAirCar`] reproduces `Arena::step_tick()` bit-for-bit without Bullet broadphase, raycast, or
//! solver overhead.

#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;
use std::f32::consts::{FRAC_PI_4, PI, SQRT_2};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use std::{
    arch::x86_64::{
        __m128, _mm_and_ps, _mm_cmpgt_ps, _mm_cvtepi32_ps, _mm_cvttps_epi32, _mm_or_ps,
        _mm_set1_ps, _mm_sub_ps,
    },
    mem::transmute,
};

use glam::{IVec3, Mat3A, Quat, Vec3A, Vec3Swizzles, Vec4, Vec4Swizzles};
use rocketsim::consts::{BT_TO_UU, GRAVITY_Z, TICK_TIME, UU_TO_BT, car as car_consts, quantize};
use rocketsim::{BallState, CarBodyConfig, CarBodyPreset, CarControls, CarState};

const MAGIC_ROUND: f32 = 8_388_608.0;
const ANGULAR_MOTION_THRESHOLD: f32 = FRAC_PI_4;
const CONVEX_DISTANCE_MARGIN: f32 = 0.04;
const QUARTER_TURN: i32 = 0x4000;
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

const ONE_SIXTH: f64 = f64::from_bits(0x3fc5555555555555);
const UCRT_SINF_LIMIT: u32 = 0x4b80_0456;
const UCRT_COSF_LIMIT: u32 = 0x4f49_0fdb;
const SIN_C1: f64 = f64::from_bits(0x3ec71de3a556c734);
const SIN_C2: f64 = f64::from_bits(0xbf2a01a01a01a01a);
const SIN_C3: f64 = f64::from_bits(0x3f81111111111111);
const SIN_C4: f64 = f64::from_bits(0xbfc5555555555555);
const COS_C1: f64 = f64::from_bits(0xbe927e4fb7789f5c);
const COS_C2: f64 = f64::from_bits(0x3efa01a01a01a019);
const COS_C3: f64 = f64::from_bits(0xbf56c16c16c16c16);
const COS_C4: f64 = f64::from_bits(0x3fa5555555555555);
const INV_PIO2: f64 = f64::from_bits(0x3fe45f306dc9c883);
const PIO2_HI: f64 = f64::from_bits(0x3ff921fb54400000);
const PIO2_LO: f64 = f64::from_bits(0x3dd0b4611a626331);

#[inline]
#[must_use]
fn abs_bits(x: f32) -> u32 {
    x.to_bits() & 0x7fff_ffff
}

#[inline(always)]
fn sin_poly(r: f64) -> f64 {
    sin_poly_squared(r, r * r)
}

#[inline(always)]
fn sin_poly_squared(r: f64, r2: f64) -> f64 {
    let p = r2.mul_add(SIN_C1, SIN_C2);
    let p = p.mul_add(r2, SIN_C3);
    let p = p.mul_add(r2, SIN_C4);
    p.mul_add(r * r2, r)
}

#[inline(always)]
fn cos_poly(r: f64) -> f64 {
    cos_poly_squared(r * r)
}

#[inline(always)]
fn cos_poly_squared(r2: f64) -> f64 {
    let base = 1.0 - r2 * 0.5;
    let p = r2.mul_add(COS_C1, COS_C2);
    let p = p.mul_add(r2, COS_C3);
    let p = p.mul_add(r2, COS_C4);
    p.mul_add(r2 * r2, base)
}

#[inline(always)]
pub(crate) fn reduced_sin_cosf(x: f32) -> (f32, f32) {
    let ax = abs_bits(x);
    if ax < 0x3900_0000 {
        return (x, 1.0);
    }
    let d = f64::from(x);
    let squared = d * d;
    if ax < 0x3c00_0000 {
        let sin = (-(squared * d)).mul_add(ONE_SIXTH, d);
        let cos = 1.0 - squared * 0.5;
        (sin as f32, cos as f32)
    } else {
        (
            sin_poly_squared(d, squared) as f32,
            cos_poly_squared(squared) as f32,
        )
    }
}

#[inline(always)]
fn reduce_pio2(a: f64, quadrant: &mut i32) -> f64 {
    let n = a.mul_add(INV_PIO2, 0.5) as i32;
    let nd = f64::from(n);
    let r1 = (-nd).mul_add(PIO2_HI, a);
    *quadrant = n & 3;
    r1 - nd * PIO2_LO
}

#[inline(always)]
#[must_use]
fn ucrt_sinf(x: f32) -> f32 {
    let ax = abs_bits(x);
    if ax < 0x3900_0000 {
        return x;
    }
    let d = f64::from(x);
    if ax <= 0x3f49_0fdb {
        if ax < 0x3c00_0000 {
            return (-((d * d) * d)).mul_add(ONE_SIXTH, d) as f32;
        }
        return sin_poly(d) as f32;
    }
    let mut q = 0;
    let r = reduce_pio2(d.abs(), &mut q);
    let y = if q & 1 != 0 { cos_poly(r) } else { sin_poly(r) };
    if (q >= 2) != (x < 0.0) {
        (-y) as f32
    } else {
        y as f32
    }
}

#[inline(always)]
#[must_use]
fn ucrt_cosf(x: f32) -> f32 {
    let ax = abs_bits(x);
    if ax < 0x3900_0000 {
        return 1.0;
    }
    let d = f64::from(x);
    if ax <= 0x3f49_0fdb {
        if ax < 0x3c00_0000 {
            return (-(d * 0.5)).mul_add(d, 1.0) as f32;
        }
        return cos_poly(d) as f32;
    }
    let mut q = 0;
    let r = reduce_pio2(d.abs(), &mut q);
    let y = if q & 1 != 0 { sin_poly(r) } else { cos_poly(r) };
    if q == 1 || q == 2 {
        (-y) as f32
    } else {
        y as f32
    }
}

#[inline(always)]
#[must_use]
pub(crate) fn ucrt_sinf_all(x: f32) -> f32 {
    if abs_bits(x) < UCRT_SINF_LIMIT {
        ucrt_sinf(x)
    } else {
        x.sin()
    }
}

#[inline(always)]
#[must_use]
pub(crate) fn ucrt_cosf_all(x: f32) -> f32 {
    if abs_bits(x) < UCRT_COSF_LIMIT {
        ucrt_cosf(x)
    } else {
        x.cos()
    }
}

#[inline]
#[must_use]
pub(crate) fn uu_to_bt_round_trip(value: f32) -> f32 {
    let bt = value * UU_TO_BT;
    if bt * BT_TO_UU == value {
        return bt;
    }
    let up = bt.next_up();
    if up * BT_TO_UU == value {
        return up;
    }
    let down = bt.next_down();
    if down * BT_TO_UU == value {
        return down;
    }
    bt
}

#[inline]
#[must_use]
pub(crate) fn uu_to_bt_round_trip_vec(value: Vec3A) -> Vec3A {
    Vec3A::new(
        uu_to_bt_round_trip(value.x),
        uu_to_bt_round_trip(value.y),
        uu_to_bt_round_trip(value.z),
    )
}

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

#[inline(always)]
#[must_use]
pub(crate) fn cross_unfused(a: Vec3A, b: Vec3A) -> Vec3A {
    a.yzx() * b.zxy() - a.zxy() * b.yzx()
}

#[inline(always)]
#[must_use]
pub(crate) fn world_inverse_inertia(basis: Mat3A, local: Vec3A) -> Mat3A {
    let mut scaled_rows = basis.transpose();
    scaled_rows.x_axis *= local;
    scaled_rows.y_axis *= local;
    scaled_rows.z_axis *= local;
    basis * scaled_rows
}

#[inline(always)]
#[must_use]
pub(crate) fn world_inertia_columns(rows: Mat3A) -> Mat3A {
    let a = rows.x_axis;
    let b = rows.y_axis;
    let c = rows.z_axis;
    let cofactors = Mat3A::from_cols(
        cross_unfused(b, c),
        cross_unfused(c, a),
        cross_unfused(a, b),
    );
    let det = a.dot(cofactors.x_axis);
    let scale = if det != 0.0 { 1.0 / det } else { 0.0 };
    cofactors * scale
}

#[inline]
#[must_use]
pub(crate) fn torque_delta(basis: Mat3A, inv_inertia_local: Vec3A, torque: Vec3A) -> Vec3A {
    let rows = world_inverse_inertia(basis, inv_inertia_local);
    let impulse = world_inertia_columns(rows) * torque;
    rows.transpose_mul_vec3a(impulse)
}

#[inline]
#[must_use]
pub(crate) fn torque_delta_transposed(
    basis: Mat3A,
    inv_inertia_local: Vec3A,
    torque: Vec3A,
) -> Vec3A {
    let rows = world_inverse_inertia(basis, inv_inertia_local);
    let impulse = world_inertia_columns(rows) * torque;
    rows * impulse
}

#[inline(always)]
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

#[inline(always)]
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
fn quat_length_squared(q: Vec4) -> f32 {
    let [x, y, z, w] = (q * q).to_array();
    ((x + y) + z) + w
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline(always)]
#[must_use]
pub(crate) fn normalize_quat(q: Quat, min_len_sq: f32) -> Quat {
    let len_sq = quat_length_squared(q.into());
    if !(len_sq > min_len_sq) {
        return Quat::IDENTITY;
    }
    q * (1.0 / len_sq.sqrt())
}

#[inline]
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

#[inline(always)]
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

#[inline(always)]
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

#[inline(always)]
#[must_use]
pub(crate) fn ue3_quat_axes(q: Quat) -> (Vec3A, Vec3A, Vec3A) {
    let z2 = q.z + q.z;
    let y2 = q.y + q.y;
    let x2x = (q.x + q.x) * q.x;
    let x2w = (q.x + q.x) * q.w;

    let fwd = Vec3A::new(
        1.0 - (z2 * q.z + y2 * q.y),
        z2 * q.w + y2 * q.x,
        z2 * q.x - y2 * q.w,
    );
    let right = Vec3A::new(y2 * q.x - z2 * q.w, 1.0 - (z2 * q.z + x2x), x2w + z2 * q.y);
    let up = Vec3A::new(y2 * q.w + z2 * q.x, z2 * q.y - x2w, 1.0 - (y2 * q.y + x2x));
    (fwd, right, up)
}

#[inline(always)]
#[must_use]
pub(crate) fn ue3_quat_rotate(q: Quat, v: Vec3A) -> Vec3A {
    let qq = (q.y * q.y + q.x * q.x) + q.z * q.z;
    let d = q.w * q.w - qq;
    let w2 = q.w + q.w;
    let dot = (v.x * q.x + v.y * q.y) + v.z * q.z;
    let t = dot + dot;
    let cx = v.z * q.y - v.y * q.z;
    let cy = v.x * q.z - v.z * q.x;
    let cz = v.y * q.x - v.x * q.y;
    (Vec3A::new(cx, cy, cz) * w2 + d * v) + t * Vec3A::new(q.x, q.y, q.z)
}

#[inline]
#[must_use]
fn ue3_sin_tab(j: i32) -> f32 {
    let j = j as f32;
    let angle = ((j + j) * PI) * (1.0 / 16384.0);
    f64::from(angle).sin() as f32
}

#[inline]
#[must_use]
fn ue3_rotator_sin(angle: i32) -> f32 {
    ue3_sin_tab((angle >> 2) & 0x3FFF)
}

#[inline]
#[must_use]
pub(crate) fn dodge_direction(forward: Vec3A) -> Vec3A {
    let units = forward.y.atan2(forward.x) * (32768.0 / PI);
    let yaw = round_ties_even(units) as i32;
    Vec3A::new(
        ue3_rotator_sin(yaw + QUARTER_TURN),
        ue3_rotator_sin(yaw),
        0.0,
    )
}

/// Branchless SSE2 `floor` matching `f32::floor` bit-for-bit (0-ULP, including `-0.0`,
/// negative fractions, subnormals, exact integers, `NaN`, and `±inf`) without CRT `floorf` calls.
#[inline(always)]
#[must_use]
pub(crate) fn floor_vec3a(v: Vec3A) -> Vec3A {
    const LIMIT: Vec3A = Vec3A::splat(MAGIC_ROUND);
    if v.abs().cmplt(LIMIT).all() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            // SAFETY: Guarded by `target_arch = "x86_64"` + `target_feature = "sse2"`; `[f32; 4]`
            // and `__m128` are both 16 bytes with all bit patterns valid, and `|v| < 2^23` keeps
            // `_mm_cvttps_epi32` strictly in `i32` range.
            let [x, y, z, _] = unsafe {
                let raw = transmute::<[f32; 4], __m128>(v.extend(0.0).to_array());
                let trunc = _mm_cvtepi32_ps(_mm_cvttps_epi32(raw));
                let adj = _mm_and_ps(_mm_cmpgt_ps(trunc, raw), _mm_set1_ps(1.0));
                let floored = _mm_sub_ps(trunc, adj);
                let sign = _mm_and_ps(raw, _mm_set1_ps(-0.0));
                transmute::<__m128, [f32; 4]>(_mm_or_ps(floored, sign))
            };
            Vec3A::new(x, y, z)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            v.floor()
        }
    } else {
        Vec3A::new(v.x.floor(), v.y.floor(), v.z.floor())
    }
}

#[inline(always)]
#[must_use]
fn truncate_scaled_velocity(scaled: Vec3A, inv_scale: f32) -> Vec3A {
    const INT_LIMIT: Vec3A = Vec3A::splat(2_147_483_648.0);
    if scaled.abs().cmplt(INT_LIMIT).all() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let rounded = {
            // SAFETY: Guarded by `target_arch = "x86_64"` + `target_feature = "sse2"`; `[f32; 4]`
            // and `__m128` are both 16 bytes with all bit patterns valid, and `|scaled| < 2^31`
            // keeps `_mm_cvttps_epi32` strictly in `i32` range.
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

#[inline(always)]
#[must_use]
pub(crate) fn quantize_pos_ue3(vec: Vec3A) -> Vec3A {
    floor_vec3a(vec * quantize::POS_SCALE + 0.5) * (1.0 / quantize::POS_SCALE)
}

#[inline(always)]
#[must_use]
pub(crate) fn quantize_vel_ue3(vec: Vec3A, scale: f32) -> Vec3A {
    let inv_scale = 1.0 / scale;
    let scaled = vec * scale;
    let rounded = truncate_scaled_velocity(scaled, inv_scale);
    const OFFSET_CORRECT_FRAC: f32 = 0.1;
    let offset_mag = OFFSET_CORRECT_FRAC * inv_scale;
    let offset = Vec3A::splat(offset_mag).copysign(rounded);
    rounded + Vec3A::select(rounded.cmpeq(Vec3A::ZERO), Vec3A::ZERO, offset)
}

const QUAT_COMPONENT_MAX: f32 = ((1 << 18) - 1) as f32;

#[inline(always)]
fn pack_quat_components(doubled: Vec3A) -> Vec3A {
    let bounded = Vec3A::select(doubled.cmpgt(Vec3A::ZERO), doubled, Vec3A::ZERO)
        .min(Vec3A::splat(QUAT_COMPONENT_MAX * 2.0));
    const INTEGER_BIAS: f32 = 8_388_608.0;
    let rounded = (bounded + INTEGER_BIAS) - INTEGER_BIAS;
    let halved = rounded * 0.5 - 0.25;
    (halved + INTEGER_BIAS) - INTEGER_BIAS
}

#[inline(always)]
fn quantize_quat_components(components: Vec3A) -> Vec3A {
    let v = ((components * SQRT_2) * 0.5 + 0.5) * QUAT_COMPONENT_MAX;
    let k = pack_quat_components((v + v) + 0.5);
    let r = k / QUAT_COMPONENT_MAX - 0.5;
    (r + r) * 0.707_106_77
}

#[inline(always)]
#[must_use]
pub(crate) fn game_rb_state_quantize_quat(q_in: Quat) -> Quat {
    let q = normalize_quat(q_in, 1e-8);
    let q = Vec4::from(q);
    let abs = q.abs();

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

    let sign = if packed.w < 0.0 { -1.0 } else { 1.0 };
    let d = quantize_quat_components(Vec3A::from_vec4(packed) * sign);
    let sq = d * d;
    let rest = ((1.0 - sq.x) - sq.y) - sq.z;
    let decoded = d.extend(rest.sqrt());
    let rotation = match dropped_idx {
        0 => decoded.wxyz(),
        1 => decoded.xwyz(),
        2 => decoded.xywz(),
        _ => decoded,
    };
    normalize_quat(Quat::from_vec4(rotation), 1e-8)
}

#[inline(always)]
#[must_use]
pub(crate) fn limit_length(vel: Vec3A, max: f32) -> Vec3A {
    let len_sq = vel.length_squared();
    if max * max < len_sq {
        (vel * (1.0 / len_sq.sqrt())) * max
    } else {
        vel
    }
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

#[inline(always)]
fn step_cosine(phase: f32) -> f32 {
    if phase.abs() < f32::from_bits(0x3900_0000) {
        1.0
    } else {
        ucrt_cosf_all(phase)
    }
}

#[inline(always)]
fn step_rotation_factors(angle: f32, dt: f32) -> (f32, f32) {
    let cos_phase = (angle * dt) * 0.5;
    let magnitude = cos_phase.abs();

    if angle < 0.001 {
        let series = dt * 0.5 - (((dt * dt) * dt) * 0.020_833_334 * angle) * angle;
        return (series, step_cosine(cos_phase));
    }

    if (f32::MIN_POSITIVE..=FRAC_PI_4).contains(&magnitude) {
        let (sin, cos) = reduced_sin_cosf(cos_phase);
        (sin / angle, cos)
    } else {
        (
            ucrt_sinf_all((angle * 0.5) * dt) / angle,
            ucrt_cosf_all(cos_phase),
        )
    }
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
    let o_xyz = Vec3A::new(o.x, o.y, o.z);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn integrate_orientation_fma(
    basis: &mut Mat3A,
    source: Quat,
    ang_vel_world: Vec3A,
    dt: f32,
) -> Quat {
    integrate_orientation_impl(basis, source, ang_vel_world, dt)
}

/// Exact inline orientation integration matching [`integrate_orientation`] bit-for-bit.
///
/// Intended for callers already executing inside `#[target_feature(enable = "fma")]` (or the
/// non-FMA fallback) to eliminate per-tick feature detection, out-of-line call overhead, and
/// VEX/SSE transitions.
#[inline(always)]
pub(crate) fn integrate_orientation_inline(
    rot_mat: &mut Mat3A,
    q_mirror: &mut Quat,
    ang_vel_world: Vec3A,
) {
    let source = quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
    *q_mirror = integrate_orientation_impl(rot_mat, source, ang_vel_world, TICK_TIME);
}

#[inline]
pub(crate) fn integrate_orientation(
    rot_mat: &mut Mat3A,
    q_mirror: &mut Quat,
    ang_vel_world: Vec3A,
) {
    let source = quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
    #[cfg(target_arch = "x86_64")]
    {
        // Below `|w|^2 < 8e-4`, `cos_phase = |w| * dt * 0.5 < 2^-13`, so `step_rotation_factors`
        // executes zero `mul_add` calls and needs neither feature detection nor FMA dispatch.
        let angle_sq = (ang_vel_world.x * ang_vel_world.x + ang_vel_world.y * ang_vel_world.y)
            + ang_vel_world.z * ang_vel_world.z;
        if angle_sq >= 8.0e-4 && is_x86_feature_detected!("fma") {
            // SAFETY: `is_x86_feature_detected!("fma")` confirmed CPU support.
            *q_mirror =
                unsafe { integrate_orientation_fma(rot_mat, source, ang_vel_world, TICK_TIME) };
            return;
        }
    }
    *q_mirror = integrate_orientation_impl(rot_mat, source, ang_vel_world, TICK_TIME);
}

/// Fast unquantized orientation integration for search/gradient probes (`|w| <= 24 rad/s`).
///
/// Uses degree-4 inline Taylor series for `sin(x)/x` and `cos(x)` (`x = 0.5 * |w| * dt`) and one
/// Newton-Raphson quaternion renormalization step — zero `sqrt`, `sinf`, `cosf`, division, or
/// out-of-line FMA call — assuming `*q_mirror` is the unit quaternion matching `*rot_mat` (as
/// maintained by [`FreeAirCar`], `FastPlaneCar`, and `FastMeshCar`). Falls back to exact
/// [`integrate_orientation`] if `x^2 > 0.01`, non-finite, or `*q_mirror` drifts from unit length.
#[inline(always)]
pub(crate) fn integrate_orientation_fast(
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
        integrate_orientation(rot_mat, q_mirror, ang_vel_world);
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
        integrate_orientation(rot_mat, q_mirror, ang_vel_world);
        return;
    }
    let inv_len = 0.5 * (3.0 - len_sq);
    let quat = p * inv_len;
    let rot = Quat::from_vec4(quat);
    *q_mirror = rot;

    let q_xyz = Vec3A::from_vec4(quat);
    let scaled = q_xyz * 2.0;
    let squares = q_xyz * scaled;
    let diagonal = 1.0 - (squares.yzx() + squares.zxy());
    let products = q_xyz.xxy() * scaled.yzz();
    let mixed = (scaled * rot.w).zyx();
    let plus = products + mixed;
    let minus = products - mixed;
    *rot_mat = Mat3A::from_cols(
        Vec3A::new(diagonal.x, plus.x, minus.y),
        Vec3A::new(minus.x, diagonal.y, plus.z),
        Vec3A::new(plus.y, minus.z, diagonal.z),
    );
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
    let pitch_torque = ucrt_sinf_all(seed * pitch.0) * pitch.1;
    let yaw_torque = ucrt_sinf_all(seed * yaw.0) * yaw.1;
    let roll_torque = ucrt_sinf_all(seed * roll.0) * roll.1;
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
    pos_bt: Vec3A,
    lin_vel: Vec3A,
    ang_vel: Vec3A,
    rot_mat: Mat3A,
    world_quat: Quat,
    inv_inertia_local: Vec3A,
    inv_inertia_world: Mat3A,
    dodge_deadzone: f32,
    three_wheels: bool,
    flip_clock_started: bool,
    boost_amount: f32,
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
        let pos_bt = uu_to_bt_round_trip_vec(state.phys.pos);
        let lin_vel = uu_to_bt_round_trip_vec(state.phys.vel);
        state.phys.pos = pos_bt * BT_TO_UU;
        state.phys.vel = lin_vel * BT_TO_UU;
        let ang_vel = state.phys.ang_vel;
        let rot_mat = state.phys.rot_mat;
        let world_quat =
            bullet_quat_from_basis_columns(rot_mat.x_axis, rot_mat.y_axis, rot_mat.z_axis);
        let (inv_inertia_local, _) = car_box_geometry(config);
        let inv_inertia_world = world_inverse_inertia(rot_mat, inv_inertia_local);
        let flip_clock_started = flip_clock_started || state.is_flipping || state.has_flipped;
        let boost_amount = state.boost / 100.0;
        Self {
            pos_bt,
            lin_vel,
            ang_vel,
            rot_mat,
            world_quat,
            inv_inertia_local,
            inv_inertia_world,
            dodge_deadzone: config.dodge_deadzone(),
            three_wheels: config.three_wheels(),
            flip_clock_started,
            boost_amount,
            state,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn flip_clock_started(&self) -> bool {
        self.flip_clock_started
    }

    #[inline]
    #[must_use]
    pub(crate) const fn world_pos_bt(&self) -> Vec3A {
        self.pos_bt
    }

    #[inline]
    #[must_use]
    pub(crate) fn boost_amount(&self) -> f32 {
        if self.boost_amount * 100.0 == self.state.boost {
            self.boost_amount
        } else {
            self.state.boost / 100.0
        }
    }

    #[inline]
    pub(crate) fn set_boost_amount(&mut self, amount: f32) {
        self.boost_amount = amount;
    }

    /// Advances the airborne car by one 120 Hz tick with Soccar default mutators (`boost_pads_enabled = false`,
    /// `unlimited_flips = false`, `unlimited_double_jumps = false`, `recharge_boost_enabled = false`).
    #[inline]
    pub(crate) fn step_tick(&mut self, controls: CarControls) {
        self.step_tick_with_snap(controls, None);
    }

    /// Fast unquantized single-tick stepper for finite-difference / LM search probes.
    ///
    /// Skips UE3 pose/velocity/quaternion quantization (preserving speed clamping and inertia
    /// updates) and uses [`integrate_orientation_fast`] with zero `sqrt`/`sin`/`cos`/FMA calls.
    #[inline]
    pub(crate) fn step_tick_probe(&mut self, controls: CarControls) {
        self.step_tick_core::<false>(controls, None);
    }

    /// Like [`Self::step_tick`], optionally substituting RocketSim's boost-pad grid
    /// `snapped_end_position` override (in UU) during `prepare_tick_start`.
    #[inline]
    pub(crate) fn step_tick_with_snap(
        &mut self,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("fma") {
                // SAFETY: `is_x86_feature_detected!("fma")` confirmed CPU support.
                unsafe { self.step_tick_exact_fma(controls, snapped_end_pos) };
                return;
            }
            self.step_tick_exact_fallback(controls, snapped_end_pos);
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.step_tick_core::<true>(controls, snapped_end_pos);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn step_tick_exact_fma(&mut self, controls: CarControls, snapped_end_pos: Option<Vec3A>) {
        self.step_tick_core::<true>(controls, snapped_end_pos);
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn step_tick_exact_fallback(&mut self, controls: CarControls, snapped_end_pos: Option<Vec3A>) {
        self.step_tick_core::<true>(controls, snapped_end_pos);
    }

    #[inline(always)]
    fn step_tick_core<const EXACT: bool>(
        &mut self,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) {
        use car_consts::{boost, drive, flip, jump, supersonic};

        const MASS: f32 = car_consts::MASS_BT;
        const INV_MASS: f32 = 1.0 / MASS;
        const BOOST_COST: f32 = (boost::USED_PER_SECOND / 100.0) * TICK_TIME;
        const GRAVITY_FORCE: Vec3A = Vec3A::new(0.0, 0.0, (GRAVITY_Z * UU_TO_BT) * MASS);
        const START_SPEED_SQ: f32 = supersonic::START_SPEED * supersonic::START_SPEED;
        const MAINTAIN_MIN_SPEED_SQ: f32 =
            supersonic::MAINTAIN_MIN_SPEED * supersonic::MAINTAIN_MIN_SPEED;

        self.state.controls = controls;

        // 1. `prepare_tick_start`: limit in UU, quantize pose/velocities, then reproject speeds.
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
            self.state.phys.rot_mat = self.rot_mat;
            self.state.phys.vel = self.lin_vel * BT_TO_UU;
            self.state.phys.ang_vel = self.ang_vel;
            if !self.state.is_auto_flipping {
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
            self.state.phys.rot_mat = self.rot_mat;
            self.state.phys.vel = v;
            self.state.phys.ang_vel = self.ang_vel;
            v
        };
        let tick_start_vel_bt = tick_start_vel * UU_TO_BT;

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
        if self.state.is_flipping
            && (flip::Z_DAMP_START..=flip::TORQUE_TIME).contains(&self.state.flip_time)
            && (self.lin_vel.z < 0.0 || self.state.flip_time < flip::Z_DAMP_END)
        {
            let vel_uu = quantized_drive_vel(self.lin_vel);
            let dv_uu = (-vel_uu.z) * flip::Z_DAMP_120;
            if dv_uu.abs() >= flip::Z_DAMP_MIN_SPEED {
                let impulse = (dv_uu * UU_TO_BT) * (1.0 / INV_MASS);
                self.lin_vel.z += impulse * INV_MASS;
            }
        }

        // 3. Pre-tick update (0 wheel contacts, no world contact normal).
        let mut linear_force = Vec3A::ZERO;
        let mut accum_ang_vel = Vec3A::ZERO;

        let quant_throttle = quantize_axis_input(self.state.controls.throttle);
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
        let (forward_dir, right_dir, up_dir) = axes;

        let vel_uu = quantized_drive_vel(self.lin_vel);
        let forward_speed_uu = tick_forward.dot(vel_uu);
        let jump_pressed = self.state.controls.jump && !self.state.prev_controls().jump;
        let auto_flip_takes_press =
            jump_pressed && !self.state.is_flipping && self.state.is_auto_flipping;
        let jump_press = jump_pressed && !auto_flip_takes_press;

        // `update_jump` (is_on_ground == false).
        let was_is_jumping = self.state.is_jumping;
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
        let jump_force = if self.state.is_jumping {
            if self.state.jump_ticks == 1 {
                if self.three_wheels {
                    self.ang_vel += three_wheel_jump_torque_delta(
                        self.pos_bt,
                        tick_start_basis,
                        self.inv_inertia_local,
                        axes,
                    );
                }
                let jump_impulse = (up_dir * (jump::IMMEDIATE_FORCE * MASS)) * UU_TO_BT;
                self.lin_vel += jump_impulse * INV_MASS;
                limit_vels(&mut self.lin_vel, &mut self.ang_vel);
            }
            (up_dir * (jump::ACCEL * MASS)) * UU_TO_BT
        } else {
            Vec3A::ZERO
        };

        // `update_auto_flip` (world_contact_normal == None).
        if self.state.is_auto_flipping {
            if self.state.auto_flip_timer <= 0.0 {
                self.state.is_auto_flipping = false;
                self.state.auto_flip_timer = 0.0;
            } else {
                self.ang_vel += auto_flip_delta(
                    tick_start_basis,
                    self.inv_inertia_local,
                    forward_dir,
                    self.state.auto_flip_torque_scale,
                );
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
        if jump_press && self.state.air_time_since_jump < jump::DOUBLEJUMP_MAX_DELAY {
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
                    self.flip_clock_started = true;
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
                    self.state.flip_rel_torque = Vec3A::new(-dodge_dir.y, dodge_dir.x, 0.0);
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
                    if self.three_wheels {
                        self.ang_vel += three_wheel_jump_torque_delta(
                            self.pos_bt,
                            tick_start_basis,
                            self.inv_inertia_local,
                            axes,
                        );
                    }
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

        // `update_wheel_controls`: handbrake smoothing only.
        let handbrake_delta = if self.state.controls.handbrake {
            drive::POWERSLIDE_RISE_RATE
        } else {
            -drive::POWERSLIDE_FALL_RATE
        } * TICK_TIME;
        self.state.handbrake_val = (self.state.handbrake_val + handbrake_delta).clamp(0.0, 1.0);

        // `update_air_torque` (allow_dodge = true, allow_air = true, world_contact_normal = None).
        let lead_torque = if self.three_wheels && self.state.is_boosting {
            three_wheel_air_torque(self.pos_bt, axes)
        } else {
            Vec3A::ZERO
        };
        let flip_world_torque = if self.state.is_flipping
            && self.state.flip_rel_torque != Vec3A::ZERO
        {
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
            (dodge_torque.y * right_dir + dodge_torque.x * forward_dir) + dodge_torque.z * up_dir
        } else {
            Vec3A::ZERO
        };

        let inputs = quantize_axis_inputs(self.state.controls.pyr());
        let pitch_locked = prev_is_flipping
            || self.state.is_flipping
            || ((self.state.has_flipped || self.flip_clock_started)
                && prev_flip_time < flip::PITCHLOCK_EXTRA_TIME);
        let pitch_torque_scale = if pitch_locked { 0.0 } else { 1.0 };
        accum_ang_vel += if EXACT {
            air_control_ang_delta(
                self.inv_inertia_world,
                axes,
                self.state.phys.ang_vel,
                inputs,
                pitch_torque_scale,
                lead_torque,
                flip_world_torque,
            )
        } else {
            air_control_ang_delta_fast(
                axes,
                self.state.phys.ang_vel,
                inputs,
                pitch_torque_scale,
                lead_torque,
                flip_world_torque,
            )
        };

        let throttle_scale = if self.state.is_boosting {
            1.0
        } else {
            quant_throttle
        };
        if throttle_scale != 0.0 {
            linear_force +=
                ((forward_dir * (drive::THROTTLE_AIR_ACCEL * MASS)) * throttle_scale) * UU_TO_BT;
        }

        // `update_boost` (`recharge_boost_enabled == false`).
        let mut apply_boost = false;
        if self.state.is_boosting {
            self.boost_amount = (self.boost_amount - BOOST_COST).max(0.0);
            self.state.boost = self.boost_amount * 100.0;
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
            linear_force += (tick_forward * (boost::ACCEL_GROUND * MASS)) * UU_TO_BT;
        }
        if self.state.boost < 0.0 || self.state.boost > boost::MAX {
            self.boost_amount = self.state.boost.clamp(0.0, boost::MAX) / 100.0;
            self.state.boost = self.boost_amount * 100.0;
            if self.state.boost > boost::MAX {
                self.state.boost = boost::MAX;
            }
        }

        let total_force = (linear_force + jump_force) + GRAVITY_FORCE;
        let accum_lin_vel = if total_force != Vec3A::ZERO {
            (total_force * INV_MASS) * TICK_TIME
        } else {
            Vec3A::ZERO
        };
        if self.state.is_auto_flipping {
            self.ang_vel = limit_length(self.ang_vel, car_consts::MAX_ANG_SPEED);
        }

        // 4. Bullet world step (0 contacts, linear_damping == 0.0, gravity already in total_force).
        self.lin_vel += accum_lin_vel;
        self.ang_vel += accum_ang_vel;
        self.pos_bt += self.lin_vel * TICK_TIME;
        if EXACT {
            integrate_orientation_inline(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        } else {
            integrate_orientation_fast(&mut self.rot_mat, &mut self.world_quat, self.ang_vel);
        }
        self.inv_inertia_world = world_inverse_inertia(self.rot_mat, self.inv_inertia_local);

        // 5. Post-tick update + finish_physics_tick.
        self.state.phys.rot_mat = self.rot_mat;
        let vel_uu = self.lin_vel * BT_TO_UU;
        let speed_squared = vel_uu.length_squared();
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
        self.state.phys.vel = vel_uu;
        self.state.phys.ang_vel = self.ang_vel;
    }
}

/// Convex 12-gon in the first quadrant `(ax, ay) = (|x|, |y|)`.
#[derive(Clone, Copy)]
struct AirBevel12Gon {
    x_max: f32,
    y_max: f32,
    d11: f32,
    d12: f32,
    d21: f32,
}

impl AirBevel12Gon {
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
    fn contains(self, ax: f32, ay: f32, d11: f32, d12: f32, d21: f32) -> bool {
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
const AIR_S0_12GON: AirBevel12Gon = AirBevel12Gon::new(3815.0, 4935.0, 7660.0, 12280.0, 11000.0);
const AIR_S1_12GON: AirBevel12Gon = AirBevel12Gon::new(4074.0, 5117.0, 8034.0, 12803.0, 11755.0);
const AIR_S2_12GON: AirBevel12Gon = AirBevel12Gon::new(4093.0, 5117.0, 8060.0, 12805.0, 11781.0);
const AIR_S3_12GON: AirBevel12Gon = AirBevel12Gon::new(4079.0, 5103.0, 8041.0, 12794.0, 11770.0);
const AIR_S4_12GON: AirBevel12Gon = AirBevel12Gon::new(3982.0, 5006.0, 7905.0, 12616.0, 11592.0);
const AIR_S5_12GON: AirBevel12Gon = AirBevel12Gon::new(3598.0, 4622.0, 7325.0, 11800.0, 10650.0);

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
        if !((ax < 2424.0 && ay < 4935.0) || AIR_S0_12GON.contains(ax, ay, d11, d12, d21)) {
            return false;
        }
    } else if min_z < 357.0 && !AIR_S1_12GON.contains(ax, ay, d11, d12, d21) {
        return false;
    }
    if max_z > 1848.0 {
        AIR_S5_12GON.contains(ax, ay, d11, d12, d21)
    } else if max_z > 1648.0 {
        AIR_S4_12GON.contains(ax, ay, d11, d12, d21)
    } else if max_z > 1422.0 {
        AIR_S3_12GON.contains(ax, ay, d11, d12, d21)
    } else if min_z >= 357.0 {
        AIR_S2_12GON.contains(ax, ay, d11, d12, d21)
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
                } else if !st.has_flipped && rng.bool(0.35) {
                    // Explicitly cover RocketSim 0.4.0's unstarted flip clock (`flip_time == 0.0`).
                    0.0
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
                arena.seed_car_state(0, st);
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

    #[test]
    fn free_air_car_unstarted_flip_clock_keeps_pitch_unlocked_bit_exact() {
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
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

        let mut st = CarState::DEFAULT;
        st.set_contact_flags(false, [false; 4]);
        st.phys.pos = Vec3A::new(0.0, 0.0, 800.0);
        st.phys.vel = Vec3A::new(500.0, 0.0, 200.0);
        st.phys.rot_mat = Mat3A::IDENTITY;
        st.phys.ang_vel = Vec3A::ZERO;
        st.has_jumped = true;
        st.is_jumping = false;
        st.has_flipped = false;
        st.is_flipping = false;
        st.flip_time = 0.0;

        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        arena.seed_car_state(0, st);
        arena.refresh_car_sticky_gate(0);
        let mut fast = FreeAirCar::new(st, Hitbox::Octane.config());
        assert!(!fast.flip_clock_started());

        let pitch_ctrl = CarControls {
            pitch: 1.0,
            ..CarControls::default()
        };
        for tick in 0..35 {
            arena.set_car_controls(0, pitch_ctrl);
            arena.step_tick();
            fast.step_tick(pitch_ctrl);
            assert_car_bit_exact(&fast.state, arena.get_car_state(0), 9001, tick);
            assert!(
                !fast.flip_clock_started(),
                "clock should stay unstarted at tick {tick}"
            );
        }
        // Pitch must have actually rotated the car (not locked during ticks 0..35).
        assert!(
            fast.state.phys.ang_vel.y.abs() > 1.0,
            "unstarted flip clock must not lock pitch: {:?}",
            fast.state.phys.ang_vel
        );

        // Resuming from a mid-flight snapshot with `flip_time > 0.0` via `with_flip_clock_started(false)`
        // must match the uninterrupted arena even when `flip_time < 0.30`.
        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        arena.seed_car_state(0, st);
        arena.refresh_car_sticky_gate(0);
        for _ in 0..10 {
            arena.set_car_controls(0, pitch_ctrl);
            arena.step_tick();
        }
        let mid = *arena.get_car_state(0);
        assert!(mid.flip_time > 0.0 && mid.flip_time < 0.30);
        let mut resumed_unstarted =
            FreeAirCar::with_flip_clock_started(mid, Hitbox::Octane.config(), false);
        let mut resumed_started = FreeAirCar::new(mid, Hitbox::Octane.config());
        assert!(!resumed_unstarted.flip_clock_started());
        assert!(resumed_started.flip_clock_started());
        for tick in 0..10 {
            arena.set_car_controls(0, pitch_ctrl);
            arena.step_tick();
            resumed_unstarted.step_tick(pitch_ctrl);
            resumed_started.step_tick(pitch_ctrl);
            assert_car_bit_exact(&resumed_unstarted.state, arena.get_car_state(0), 9002, tick);
        }
        // By contrast, `resumed_started` falsely locked pitch and diverged from RocketSim.
        assert!(
            (resumed_started.state.phys.ang_vel.y - arena.get_car_state(0).phys.ang_vel.y).abs()
                > 0.5
        );
    }

    #[test]
    fn free_air_expanded_soccar_interior_is_bit_exact_to_rocketsim() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_air expanded soccar test: local meshes missing");
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let hitboxes = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Plank,
            Hitbox::Breakout,
            Hitbox::Hybrid,
            Hitbox::Merc,
            Hitbox::Psyclops,
        ];
        // Newly unlocked boundary positions across all 6 Z-slabs and goal pockets.
        let accept_pts: &[(f32, f32, f32)] = &[
            (3700.0, 0.0, 80.0),
            (1500.0, 4820.0, 80.0),
            (3200.0, 4300.0, 80.0),
            (3600.0, 3550.0, 80.0),
            (655.0, 5240.0, 80.0),
            (835.0, 4858.0, 80.0),
            (685.0, 5665.0, 250.0),
            (685.0, 5665.0, 420.0),
            (3960.0, 0.0, 260.0),
            (1500.0, 5005.0, 260.0),
            (3400.0, 4475.0, 260.0),
            (3980.0, 0.0, 800.0),
            (1500.0, 5005.0, 800.0),
            (3400.0, 4500.0, 800.0),
            (3900.0, 3730.0, 800.0),
            (3965.0, 0.0, 1520.0),
            (1500.0, 4990.0, 1520.0),
            (3400.0, 4480.0, 1520.0),
            (3870.0, 0.0, 1740.0),
            (1500.0, 4895.0, 1740.0),
            (3200.0, 4545.0, 1740.0),
            (3485.0, 0.0, 1950.0),
            (1500.0, 4510.0, 1950.0),
            (3100.0, 4065.0, 1950.0),
            (3450.0, 3500.0, 1950.0),
        ];
        let reject_pts: &[(f32, f32, f32)] = &[
            (3710.0, 0.0, 80.0),
            (1500.0, 4830.0, 80.0),
            (3400.0, 4200.0, 80.0),
            (670.0, 5240.0, 80.0),
            (3988.0, 0.0, 800.0),
            (1500.0, 5012.0, 800.0),
            (3500.0, 4500.0, 800.0),
            (0.0, 5675.0, 250.0),
            (3495.0, 0.0, 1950.0),
            (1500.0, 4520.0, 1950.0),
            (3300.0, 3950.0, 1950.0),
        ];

        // Oversized custom body and invalid/non-finite AABBs must be rejected.
        let giant = CarBodyConfig::OCTANE.with_hitbox_size(Vec3A::splat(250.0));
        assert!(!in_free_air_oriented(
            Vec3A::new(0.0, 0.0, 800.0),
            Mat3A::IDENTITY,
            &giant
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(0.0, 0.0, 500.0),
            Vec3A::new(100.0, 100.0, 400.0)
        ));
        assert!(!aabb_in_free_air_interior(Vec3A::NAN, Vec3A::splat(500.0)));
        // Expanded `aabb_in_free_air_interior` accepts mid-air back/corner, goal air, and cross-slab `S0..S5`.
        assert!(aabb_in_free_air_interior(
            Vec3A::new(-2800.0, -4900.0, 400.0),
            Vec3A::new(2800.0, 4900.0, 1400.0)
        ));
        assert!(aabb_in_free_air_interior(
            Vec3A::new(3000.0, 4200.0, 400.0),
            Vec3A::new(3350.0, 4550.0, 1400.0)
        ));
        assert!(aabb_in_free_air_interior(
            Vec3A::new(2800.0, 3800.0, 100.0),
            Vec3A::new(3000.0, 4000.0, 1950.0)
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(3000.0, 4000.0, 100.0),
            Vec3A::new(3500.0, 4000.0, 1950.0)
        ));
        assert!(aabb_in_free_air_interior(
            Vec3A::new(-700.0, 5000.0, 100.0),
            Vec3A::new(700.0, 5700.0, 480.0)
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(-700.0, 5000.0, 100.0),
            Vec3A::new(700.0, 5700.0, 620.0)
        ));
        assert!(ball_stays_in_free_air(
            Vec3A::new(0.0, 4500.0, 800.0),
            100.0
        ));
        assert!(ball_stays_in_free_air(
            Vec3A::new(3100.0, 4200.0, 800.0),
            100.0
        ));
        assert!(!ball_stays_in_free_air(
            Vec3A::new(0.0, 5050.0, 800.0),
            100.0
        ));

        let mut rng = Lcg(0xa17c_0ffe_9876_5432);
        let mut checked_ticks = 0usize;

        for (h_idx, &hb) in hitboxes.iter().enumerate() {
            let body_cfg = hb.config();
            for &(x, y, z) in accept_pts {
                for sx in [-1.0f32, 1.0] {
                    for sy in [-1.0f32, 1.0] {
                        let p = Vec3A::new(sx * x, sy * y, z);
                        assert!(
                            in_free_air_oriented(p, Mat3A::IDENTITY, &body_cfg),
                            "{hb:?} should accept upright {p:?}"
                        );
                    }
                }
            }
            for &(x, y, z) in reject_pts {
                assert!(
                    !in_free_air_oriented(Vec3A::new(x, y, z), Mat3A::IDENTITY, &body_cfg),
                    "{hb:?} must reject upright ({x}, {y}, {z})"
                );
            }

            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = rocketsim::DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, body_cfg);
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();

            for (p_idx, &(bx, by, bz)) in accept_pts.iter().enumerate() {
                let sx = if (h_idx + p_idx) % 2 == 0 { 1.0 } else { -1.0 };
                let sy = if (h_idx + p_idx / 2) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let pos = Vec3A::new(bx * sx, by * sy, bz);

                // Test both upright and an arbitrary 3D orientation (when vertically clear).
                let rand_q = Quat::from_xyzw(
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                )
                .normalize();
                for (o_idx, rot) in [Mat3A::IDENTITY, Mat3A::from_quat(rand_q)]
                    .into_iter()
                    .enumerate()
                {
                    if !in_free_air_oriented(pos, rot, &body_cfg) {
                        continue;
                    }
                    let mut st = CarState::DEFAULT;
                    st.set_contact_flags(false, [false; 4]);
                    st.phys.pos = pos;
                    st.phys.rot_mat = rot;
                    st.phys.vel = Vec3A::new(
                        -sx * rng.f32(50.0, 400.0),
                        -sy * rng.f32(50.0, 400.0),
                        if bz > 1800.0 {
                            -200.0
                        } else if bz < 200.0 {
                            200.0
                        } else {
                            rng.f32(-150.0, 150.0)
                        },
                    );
                    st.phys.ang_vel =
                        Vec3A::new(rng.f32(-4.0, 4.0), rng.f32(-4.0, 4.0), rng.f32(-4.0, 4.0));
                    st.boost = 50.0;
                    st.has_jumped = true;
                    st.air_time = 0.25;
                    st.air_time_since_jump = 0.2;

                    arena.clear_persistent_manifolds();
                    arena.reset_car_transient_contacts(0);
                    arena.seed_car_state(0, st);
                    arena.refresh_car_sticky_gate(0);
                    let mut fast = FreeAirCar::new(st, body_cfg);

                    for tick in 0..8 {
                        let ctrl = CarControls {
                            throttle: rng.f32(-1.0, 1.0),
                            steer: rng.f32(-1.0, 1.0),
                            pitch: rng.f32(-1.0, 1.0),
                            yaw: rng.f32(-1.0, 1.0),
                            roll: rng.f32(-1.0, 1.0),
                            jump: tick == 3,
                            boost: tick % 2 == 0,
                            handbrake: false,
                        };
                        let case = (h_idx * 100 + p_idx) * 2 + o_idx;
                        fast.step_tick(ctrl);
                        if !in_free_air_oriented(
                            fast.state.phys.pos,
                            fast.state.phys.rot_mat,
                            &body_cfg,
                        ) {
                            break;
                        }
                        arena.set_car_controls(0, ctrl);
                        arena.step_tick();
                        let rs = arena.get_car_state(0);
                        assert!(
                            !rs.is_on_ground()
                                && rs.wheels_with_contact().iter().all(Option::is_none)
                                && rs.world_contact_normal().is_none(),
                            "unexpected contact case={case} tick={tick} pos={:?}",
                            rs.phys.pos
                        );
                        assert_car_bit_exact(&fast.state, rs, case, tick);
                        checked_ticks += 1;
                    }
                }
            }
        }
        assert!(
            checked_ticks > 1_000,
            "too few expanded free-air ticks verified: {checked_ticks}"
        );
    }

    #[test]
    fn in_free_air_oriented_and_aabb_reject_invalid_configs_and_bounds() {
        let center = Vec3A::new(0.0, 0.0, 800.0);
        for (idx, cfg) in STOCK_CAR_CONFIGS.iter().enumerate() {
            assert!(
                in_free_air_oriented(center, Mat3A::IDENTITY, cfg),
                "stock preset {idx} should pass in_free_air_oriented"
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
            base.with_hitbox_pos_offset(Vec3A::new(150.0, 0.0, 20.0))
                .with_hitbox_size(Vec3A::new(-300.0, sz.y, sz.z)),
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
        for (idx, cfg) in bad_configs.iter().enumerate() {
            assert!(
                !in_free_air_oriented(center, Mat3A::IDENTITY, cfg),
                "bad config {idx} must be rejected"
            );
        }

        // Non-finite positions and rotation columns must be rejected.
        for bad_pos in [
            Vec3A::new(f32::NAN, 0.0, 800.0),
            Vec3A::new(0.0, f32::INFINITY, 800.0),
            Vec3A::new(0.0, 0.0, f32::NEG_INFINITY),
        ] {
            assert!(!in_free_air_oriented(bad_pos, Mat3A::IDENTITY, &base));
        }
        for bad_rot in [
            Mat3A::from_cols(Vec3A::new(f32::NAN, 0.0, 0.0), Vec3A::Y, Vec3A::Z),
            Mat3A::from_cols(Vec3A::X, Vec3A::new(0.0, f32::INFINITY, 0.0), Vec3A::Z),
            Mat3A::from_cols(Vec3A::X, Vec3A::Y, Vec3A::new(0.0, 0.0, f32::NAN)),
        ] {
            assert!(!in_free_air_oriented(center, bad_rot, &base));
        }

        // Inverted X/Y/Z and non-finite AABB bounds must be rejected.
        assert!(aabb_in_free_air_interior(center, center));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(100.0, 0.0, 400.0),
            Vec3A::new(0.0, 100.0, 500.0),
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(0.0, 100.0, 400.0),
            Vec3A::new(100.0, 0.0, 500.0),
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(0.0, 0.0, 500.0),
            Vec3A::new(100.0, 100.0, 400.0),
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(f32::NAN, 0.0, 400.0),
            Vec3A::new(100.0, 100.0, 500.0),
        ));
        assert!(!aabb_in_free_air_interior(
            Vec3A::new(0.0, 0.0, 400.0),
            Vec3A::new(100.0, f32::INFINITY, 500.0),
        ));
    }

    #[test]
    fn floor_vec3a_matches_f32_floor_bit_exact() {
        let assert_floor_lane = |input: f32, got: f32, tag: &str| {
            let expected = input.floor();
            if expected.is_nan() {
                assert!(
                    got.is_nan(),
                    "{tag}: input={input:?} (0x{:08x}) expected NaN, got {got:?}",
                    input.to_bits()
                );
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "{tag}: input={input:?} (0x{:08x}) got={got:?} (0x{:08x}) expected={expected:?} (0x{:08x})",
                    input.to_bits(),
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        };

        let edges: [f32; 42] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            -2.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            1.0e-4,
            -1.0e-4,
            1.0_f32.next_down(),
            -1.0_f32.next_down(),
            1.0_f32.next_up(),
            -1.0_f32.next_up(),
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            4_194_303.5,
            -4_194_303.5,
            4_194_304.0,
            -4_194_304.0,
            4_194_304.5,
            -4_194_304.5,
            8_388_607.0,
            -8_388_607.0,
            8_388_607.5,
            -8_388_607.5,
            8_388_608.0,
            -8_388_608.0,
            1.0e20,
            -1.0e20,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];

        for (i, &x) in edges.iter().enumerate() {
            let out = floor_vec3a(Vec3A::splat(x));
            assert_floor_lane(x, out.x, &format!("splat[{i}].x"));
            assert_floor_lane(x, out.y, &format!("splat[{i}].y"));
            assert_floor_lane(x, out.z, &format!("splat[{i}].z"));
        }

        // Mixed-lane vectors (combining in-range fast-path values with fallback edge cases).
        for i in 0..edges.len() {
            let a = edges[i];
            let b = edges[(i * 7 + 3) % edges.len()];
            let c = edges[(i * 13 + 11) % edges.len()];
            let out = floor_vec3a(Vec3A::new(a, b, c));
            assert_floor_lane(a, out.x, &format!("mixed[{i}].x"));
            assert_floor_lane(b, out.y, &format!("mixed[{i}].y"));
            assert_floor_lane(c, out.z, &format!("mixed[{i}].z"));
        }

        // 50,000+ LCG floats spanning full in-range domain, small coordinates, fractions, and raw bits.
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        for i in 0..20_000usize {
            let v = match i % 4 {
                0 => Vec3A::new(
                    rng.f32(-8_388_608.0, 8_388_608.0),
                    rng.f32(-8_388_608.0, 8_388_608.0),
                    rng.f32(-8_388_608.0, 8_388_608.0),
                ),
                1 => Vec3A::new(
                    rng.f32(-600_000.0, 600_000.0),
                    rng.f32(-600_000.0, 600_000.0),
                    rng.f32(-250_000.0, 250_000.0),
                ),
                2 => Vec3A::new(rng.f32(-4.0, 4.0), rng.f32(-4.0, 4.0), rng.f32(-4.0, 4.0)),
                _ => Vec3A::new(
                    f32::from_bits(rng.next_u32()),
                    f32::from_bits(rng.next_u32()),
                    f32::from_bits(rng.next_u32()),
                ),
            };
            let out = floor_vec3a(v);
            assert_floor_lane(v.x, out.x, &format!("lcg[{i}].x"));
            assert_floor_lane(v.y, out.y, &format!("lcg[{i}].y"));
            assert_floor_lane(v.z, out.z, &format!("lcg[{i}].z"));
        }

        // Also verify `quantize_pos_ue3` matches reference scalar `.floor()` bit-for-bit.
        for i in 0..1_000usize {
            let p = Vec3A::new(
                rng.f32(-6000.0, 6000.0),
                rng.f32(-6000.0, 6000.0),
                rng.f32(-100.0, 2200.0),
            );
            let got = quantize_pos_ue3(p);
            let scaled = p * quantize::POS_SCALE + 0.5;
            let expected = Vec3A::new(scaled.x.floor(), scaled.y.floor(), scaled.z.floor())
                * (1.0 / quantize::POS_SCALE);
            assert_vec_bits(got, expected, &format!("quantize_pos_ue3[{i}]"));
        }
    }

    #[test]
    fn integrate_orientation_fast_matches_exact_and_falls_back() {
        let quat_angle_rad = |a: Quat, b: Quat| -> f64 {
            let rel = a.conjugate() * b;
            let sin_half =
                (f64::from(rel.x).powi(2) + f64::from(rel.y).powi(2) + f64::from(rel.z).powi(2))
                    .sqrt();
            2.0 * sin_half.atan2(f64::from(rel.w).abs())
        };

        let mut rng = Lcg(0xd1b5_4a32_d192_ed03);
        let special_ws = [
            Vec3A::ZERO,
            Vec3A::new(1.0e-4, -2.0e-4, 1.5e-4),
            Vec3A::new(0.02, 0.0, 0.0),
            Vec3A::new(5.5, 0.0, 0.0),
            Vec3A::new(3.17, -3.17, 3.17),
        ];

        for i in 0..500usize {
            let rot = Mat3A::from_euler(
                glam::EulerRot::ZYX,
                rng.f32(-PI, PI),
                rng.f32(-1.5, 1.5),
                rng.f32(-PI, PI),
            );
            let w = if i < special_ws.len() {
                special_ws[i]
            } else {
                let raw = Vec3A::new(rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0))
                    .normalize_or_zero();
                raw * rng.f32(0.0, car_consts::MAX_ANG_SPEED)
            };

            let q0 = quat_from_basis_columns(rot.x_axis, rot.y_axis, rot.z_axis);
            let mut rot_exact = rot;
            let mut q_exact = q0;
            integrate_orientation(&mut rot_exact, &mut q_exact, w);

            let mut rot_fast = rot;
            let mut q_fast = q0;
            integrate_orientation_fast(&mut rot_fast, &mut q_fast, w);

            let err = quat_angle_rad(q_exact, q_fast);
            assert!(
                err < 1.0e-6,
                "case {i}: err={err:.3e} rad >= 1e-6 for w={w:?}"
            );
            assert!((rot_fast.x_axis - rot_exact.x_axis).length() < 1.0e-5);
            assert!((rot_fast.y_axis - rot_exact.y_axis).length() < 1.0e-5);
            assert!((rot_fast.z_axis - rot_exact.z_axis).length() < 1.0e-5);
        }

        // Multi-step stability over 100 ticks at max angular speed.
        let mut rot_exact = Mat3A::from_euler(glam::EulerRot::ZYX, 0.4, -0.7, 1.2);
        let mut q_exact =
            quat_from_basis_columns(rot_exact.x_axis, rot_exact.y_axis, rot_exact.z_axis);
        let mut rot_fast = rot_exact;
        let mut q_fast = q_exact;
        let w = Vec3A::new(3.2, -2.8, 3.4);
        for step in 0..100usize {
            integrate_orientation(&mut rot_exact, &mut q_exact, w);
            integrate_orientation_fast(&mut rot_fast, &mut q_fast, w);
            assert!(
                (Vec4::from(q_fast).length_squared() - 1.0).abs() < 1.0e-5,
                "norm drift at step {step}"
            );
        }
        assert!(quat_angle_rad(q_exact, q_fast) < 1.0e-5);

        // Large |w| falls back to exact `integrate_orientation` bit-for-bit.
        let base_rot = Mat3A::from_euler(glam::EulerRot::ZYX, 1.1, 0.5, -0.8);
        let base_q = quat_from_basis_columns(base_rot.x_axis, base_rot.y_axis, base_rot.z_axis);
        for big_w in [
            Vec3A::new(30.0, 0.0, 0.0),
            Vec3A::new(-45.0, 60.0, 80.0),
            Vec3A::new(120.0, -90.0, 50.0),
        ] {
            let mut re = base_rot;
            let mut qe = base_q;
            integrate_orientation(&mut re, &mut qe, big_w);
            let mut rf = base_rot;
            let mut qf = base_q;
            integrate_orientation_fast(&mut rf, &mut qf, big_w);
            assert_vec_bits(rf.x_axis, re.x_axis, "fallback rot.x");
            assert_vec_bits(rf.y_axis, re.y_axis, "fallback rot.y");
            assert_vec_bits(rf.z_axis, re.z_axis, "fallback rot.z");
            assert_eq!(
                Vec4::from(qf).to_array().map(f32::to_bits),
                Vec4::from(qe).to_array().map(f32::to_bits)
            );
        }

        // Overflowing and non-finite angular velocities fall back without panicking.
        for bad_w in [Vec3A::new(1.0e20, 0.0, 0.0), Vec3A::splat(f32::NAN)] {
            let mut re = base_rot;
            let mut qe = base_q;
            integrate_orientation(&mut re, &mut qe, bad_w);
            let mut rf = base_rot;
            let mut qf = base_q;
            integrate_orientation_fast(&mut rf, &mut qf, bad_w);
            assert_eq!(
                rf.x_axis.to_array().map(f32::is_nan),
                re.x_axis.to_array().map(f32::is_nan)
            );
        }

        // `FreeAirCar::step_tick_probe` tracks `step_tick` within < 0.5 UU over 15 ticks.
        let mut st = CarState::DEFAULT;
        st.phys.pos = Vec3A::new(200.0, -350.0, 900.0);
        st.phys.vel = Vec3A::new(850.0, -420.0, 310.0);
        st.phys.ang_vel = Vec3A::new(1.8, -2.3, 1.5);
        st.phys.rot_mat = base_rot;
        st.set_contact_flags(false, [false; 4]);
        st.boost = 80.0;
        let mut exact = FreeAirCar::new(st, Hitbox::Octane.config());
        let mut probe = exact;
        let ctrl = CarControls {
            throttle: 1.0,
            steer: 0.0,
            pitch: 0.6,
            yaw: -0.45,
            roll: 0.5,
            jump: false,
            boost: true,
            handbrake: false,
        };
        for tick in 0..15usize {
            exact.step_tick(ctrl);
            probe.step_tick_probe(ctrl);
            let dist = (probe.state.phys.pos - exact.state.phys.pos).length();
            assert!(
                dist < 0.5,
                "free_air probe drifted {dist} UU at tick {tick}"
            );
        }
    }
}
