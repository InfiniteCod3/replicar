use std::f32::consts::FRAC_1_SQRT_2;

use glam::{Mat3A, Vec3A, Vec3Swizzles};

/// Cross product with a separate round for each product.
///
/// `Vec3A::cross` can fuse one product with the subtraction on some targets.
#[inline]
pub fn cross_unfused(a: Vec3A, b: Vec3A) -> Vec3A {
    a.yzx() * b.zxy() - a.zxy() * b.yzx()
}

/// Build `basis * diag(local) * basis.transpose()` in column order.
///
/// Scale the rows before the final product. Scaling the columns first yields
/// the transpose in exact arithmetic but can give different `f32` bits.
#[inline]
pub fn world_inverse_inertia(basis: Mat3A, local: Vec3A) -> Mat3A {
    let mut scaled_rows = basis.transpose();
    scaled_rows.x_axis *= local;
    scaled_rows.y_axis *= local;
    scaled_rows.z_axis *= local;

    basis * scaled_rows
}

#[inline]
pub fn interpolate_3(v0: Vec3A, v1: Vec3A, rt: f32) -> Vec3A {
    let s = 1.0 - rt;
    s * v0 + rt * v1
}

pub fn plane_space_1(n: Vec3A) -> Vec3A {
    if n.z.abs() > FRAC_1_SQRT_2 {
        let a = n.y * n.y + n.z * n.z;
        let k = a.sqrt().recip();
        Vec3A::new(0., -n.z * k, n.y * k)
    } else {
        let a = n.x * n.x + n.y * n.y;
        let k = a.sqrt().recip();
        Vec3A::new(-n.y * k, n.x * k, 0.)
    }
}
