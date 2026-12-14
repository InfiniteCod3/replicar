mod affine_ext;
mod game_rotation;
mod obb;
mod quat_ext;
mod transform_util;
mod util;

pub(super) use affine_ext::AffineExt;
pub use game_rotation::bullet_quat_from_basis_columns;
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
pub use game_rotation::has_fma;
pub(crate) use game_rotation::rot_mat_from_quat;
pub use game_rotation::{
    basis_columns_from_quat, basis_columns_from_unit_quat, integrate_orientation_basis,
    integrate_orientation_fast, integrate_orientation_from_quat,
    integrate_orientation_inline_from_quat, normalize_quat, quat_from_basis_columns,
};
pub(super) use obb::Obb;
pub(super) use quat_ext::QuatExt;
pub(super) use transform_util::integrate_trans_no_rot;
pub(crate) use util::interpolate_3;
pub(crate) use util::plane_space_1;
pub use util::{cross_unfused, world_inverse_inertia};
