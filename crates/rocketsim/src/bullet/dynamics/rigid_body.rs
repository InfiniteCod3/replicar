use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use glam::{Affine3A, Mat3A, Quat, Vec3A};

use super::vehicle::padded_car_ray_bounds;
use crate::{
    bullet::{
        collision::{
            narrowphase::persistent_manifold::CONTACT_BREAKING_THRESHOLD,
            shapes::collision_shape::CollisionShapes,
        },
        linear_math::{
            bullet_quat_from_basis_columns, integrate_orientation_fast,
            integrate_orientation_from_quat, integrate_orientation_inline_from_quat,
            integrate_trans_no_rot, quat_from_basis_columns, world_inverse_inertia,
        },
    },
    shared::{Aabb, math::powf},
    sim::UserInfoType,
};

pub struct RigidBodyConstructionInfo {
    pub mass: f32,
    pub start_world_trans: Affine3A,
    pub collision_shape: CollisionShapes,
    pub local_inertia: Vec3A,
    pub linear_damping: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_sleeping_threshold: f32,
    pub angular_sleeping_threshold: f32,
}

pub(crate) struct RigidBodyUpdateInfo {
    pub shape: CollisionShapes,
    pub mass: f32,
    pub local_inertia: Vec3A,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub invalidate_contacts: bool,
}

impl RigidBodyConstructionInfo {
    pub const fn new(mass: f32, collision_shape: CollisionShapes) -> Self {
        Self {
            mass,
            collision_shape,
            local_inertia: Vec3A::ZERO,
            linear_damping: 0.0,
            friction: 0.5,
            restitution: 0.0,
            linear_sleeping_threshold: 0.0,
            angular_sleeping_threshold: 1.0,
            start_world_trans: Affine3A::IDENTITY,
        }
    }
}

/// Controls whether a body participates in motion integration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ActivationState {
    /// The body is active. This is the default state.
    #[default]
    Active,
    /// The body is asleep. A collision can activate it.
    Sleeping,
    /// Motion integration is disabled. Demoed cars use this state.
    DisableSimulation,
    /// The body remains active while its simulation island waits for sleep.
    WantsDeactivation,
}

pub enum CollisionFlags {
    StaticObject = 1,
    CustomMaterialCallback = (1 << 1),
    CanSleep = (1 << 2),
    NoContactResponse = (1 << 3),
    NoWorldGravity = (1 << 4),
    /// Keep the world matrix and quaternion at identity. Keep angular velocity.
    /// Transform setters ignore supplied rotations when this bit is set.
    NoAngularMotion = (1 << 5),
    /// The world matrix is identity and its translation is zero.
    /// Transform setters maintain this bit. Signed zeros compare equal.
    IdentityTransform = (1 << 6),
    /// Do not integrate rotation from angular velocity. Keep the current
    /// world matrix and angular velocity. Transform setters accept rotations.
    LockRotation = (1 << 7),
}

impl BitOrAssign<CollisionFlags> for u8 {
    fn bitor_assign(&mut self, rhs: CollisionFlags) {
        *self |= rhs as u8;
    }
}

impl BitAndAssign<CollisionFlags> for u8 {
    fn bitand_assign(&mut self, rhs: CollisionFlags) {
        *self &= rhs as u8;
    }
}

impl BitAnd<CollisionFlags> for u8 {
    type Output = u8;

    fn bitand(self, rhs: CollisionFlags) -> Self::Output {
        self & (rhs as u8)
    }
}

impl BitOr<CollisionFlags> for u8 {
    type Output = u8;

    fn bitor(self, rhs: CollisionFlags) -> Self::Output {
        self | (rhs as u8)
    }
}

impl BitXor<CollisionFlags> for u8 {
    type Output = u8;

    fn bitxor(self, rhs: CollisionFlags) -> Self::Output {
        self ^ (rhs as u8)
    }
}

impl BitOr for CollisionFlags {
    type Output = u8;

    fn bitor(self, rhs: Self) -> Self::Output {
        self as u8 | rhs as u8
    }
}

impl BitXorAssign<CollisionFlags> for u8 {
    fn bitxor_assign(&mut self, rhs: CollisionFlags) {
        *self ^= rhs as u8;
    }
}

impl Not for CollisionFlags {
    type Output = u8;

    fn not(self) -> Self::Output {
        !(self as u8)
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Impulse {
    /// (lin_impulse)
    Linear(Vec3A),
    /// (lin_impulse, rel_pos_offset)
    #[allow(dead_code)]
    LinearRelPos(Vec3A, Vec3A),
    /// (ang_impulse)
    Angular(Vec3A),
}

/// Return `true` when every component is positive zero (`+0.0`, bits `0`).
#[inline]
#[must_use]
pub(crate) fn is_pos_zero_vec3(v: Vec3A) -> bool {
    (v.x.to_bits() | v.y.to_bits() | v.z.to_bits()) == 0
}

/// Compare vector components by raw IEEE-754 bits (distinguishes `-0.0` from `+0.0`).
#[inline]
#[must_use]
pub(crate) fn same_vec3_bits(a: Vec3A, b: Vec3A) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

/// Compare 3x3 matrix columns by raw IEEE-754 bits.
#[inline]
#[must_use]
pub(crate) fn same_mat3_bits(a: &Mat3A, b: &Mat3A) -> bool {
    same_vec3_bits(a.x_axis, b.x_axis)
        && same_vec3_bits(a.y_axis, b.y_axis)
        && same_vec3_bits(a.z_axis, b.z_axis)
}

/// Compare quaternion components by raw IEEE-754 bits.
#[inline]
#[must_use]
pub(crate) fn same_quat_bits(a: Quat, b: Quat) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
        && a.w.to_bits() == b.w.to_bits()
}

/// Compare affine transforms by raw IEEE-754 bits.
#[inline]
#[must_use]
pub(crate) fn same_affine_bits(a: &Affine3A, b: &Affine3A) -> bool {
    same_vec3_bits(a.translation, b.translation) && same_mat3_bits(&a.matrix3, &b.matrix3)
}

/// Allocation-free snapshot of every mutable field on a dynamic [`RigidBody`].
///
/// Omits the immutable `CollisionShapes` payload (avoiding `Box` clones for
/// Snowday convex hulls) and verifies body identity and shape threshold on restore.
#[derive(Clone, Copy)]
pub(crate) struct DynamicBodySnapshot {
    world_trans: Affine3A,
    world_quat: Quat,
    rotation_source: Quat,
    rotation_source_valid: bool,
    activation: ActivationState,
    broadphase_handle: usize,
    interp_world_trans: Affine3A,
    contact_processing_threshold: f32,
    contact_breaking_threshold: f32,
    collision_flags: u8,
    companion_id: Option<usize>,
    world_array_idx: usize,
    deactivation_time: f32,
    friction: f32,
    restitution: f32,
    user_pointer: usize,
    user_idx: UserInfoType,
    inv_inertia_tensor_world: Mat3A,
    inertia_basis: Mat3A,
    wheel_ray_bounds: Aabb,
    wheel_ray_bounds_valid: bool,
    sleeping_raw_aabb: Aabb,
    sleeping_aabb_valid: bool,
    lin_vel: Vec3A,
    ang_vel: Vec3A,
    mass: f32,
    inv_mass: f32,
    inv_inertia_local: Vec3A,
    accum_lin_vel: Vec3A,
    accum_ang_vel: Vec3A,
    linear_damping: f32,
    cached_linear_damping: f32,
    cached_damping_time_step: f32,
    cached_linear_damping_value: f32,
    linear_sleeping_threshold: f32,
    angular_sleeping_threshold: f32,
    inv_mass_splat: Vec3A,
}

impl DynamicBodySnapshot {
    #[inline]
    pub(crate) fn from_body(body: &RigidBody) -> Self {
        let RigidBody {
            world_trans,
            world_quat,
            rotation_source,
            rotation_source_valid,
            shape: _,
            activation,
            broadphase_handle,
            interp_world_trans,
            contact_processing_threshold,
            contact_breaking_threshold,
            collision_flags,
            companion_id,
            world_array_idx,
            deactivation_time,
            friction,
            restitution,
            user_pointer,
            user_idx,
            inv_inertia_tensor_world,
            inertia_basis,
            wheel_ray_bounds,
            wheel_ray_bounds_valid,
            sleeping_raw_aabb,
            sleeping_aabb_valid,
            lin_vel,
            ang_vel,
            mass,
            inv_mass,
            inv_inertia_local,
            accum_lin_vel,
            accum_ang_vel,
            linear_damping,
            cached_linear_damping,
            cached_damping_time_step,
            cached_linear_damping_value,
            linear_sleeping_threshold,
            angular_sleeping_threshold,
            inv_mass_splat,
        } = body;

        Self {
            world_trans: *world_trans,
            world_quat: *world_quat,
            rotation_source: *rotation_source,
            rotation_source_valid: *rotation_source_valid,
            activation: *activation,
            broadphase_handle: *broadphase_handle,
            interp_world_trans: *interp_world_trans,
            contact_processing_threshold: *contact_processing_threshold,
            contact_breaking_threshold: *contact_breaking_threshold,
            collision_flags: *collision_flags,
            companion_id: *companion_id,
            world_array_idx: *world_array_idx,
            deactivation_time: *deactivation_time,
            friction: *friction,
            restitution: *restitution,
            user_pointer: *user_pointer,
            user_idx: *user_idx,
            inv_inertia_tensor_world: *inv_inertia_tensor_world,
            inertia_basis: *inertia_basis,
            wheel_ray_bounds: *wheel_ray_bounds,
            wheel_ray_bounds_valid: *wheel_ray_bounds_valid,
            sleeping_raw_aabb: *sleeping_raw_aabb,
            sleeping_aabb_valid: *sleeping_aabb_valid,
            lin_vel: *lin_vel,
            ang_vel: *ang_vel,
            mass: *mass,
            inv_mass: *inv_mass,
            inv_inertia_local: *inv_inertia_local,
            accum_lin_vel: *accum_lin_vel,
            accum_ang_vel: *accum_ang_vel,
            linear_damping: *linear_damping,
            cached_linear_damping: *cached_linear_damping,
            cached_damping_time_step: *cached_damping_time_step,
            cached_linear_damping_value: *cached_linear_damping_value,
            linear_sleeping_threshold: *linear_sleeping_threshold,
            angular_sleeping_threshold: *angular_sleeping_threshold,
            inv_mass_splat: *inv_mass_splat,
        }
    }

    #[inline]
    pub(crate) fn apply_to(&self, body: &mut RigidBody) {
        assert!(
            !body.is_static_obj(),
            "snapshot restore targeted static body {}",
            body.world_array_idx
        );
        assert_eq!(
            body.world_array_idx, self.world_array_idx,
            "snapshot restore dynamic body index mismatch"
        );
        assert_eq!(
            body.broadphase_handle, self.broadphase_handle,
            "snapshot restore broadphase handle mismatch for body {}",
            body.world_array_idx
        );
        assert_eq!(
            body.contact_breaking_threshold.to_bits(),
            self.contact_breaking_threshold.to_bits(),
            "snapshot restore collision shape mismatch for body {}",
            body.world_array_idx
        );

        body.world_trans = self.world_trans;
        body.world_quat = self.world_quat;
        body.rotation_source = self.rotation_source;
        body.rotation_source_valid = self.rotation_source_valid;
        body.activation = self.activation;
        body.broadphase_handle = self.broadphase_handle;
        body.interp_world_trans = self.interp_world_trans;
        body.contact_processing_threshold = self.contact_processing_threshold;
        body.contact_breaking_threshold = self.contact_breaking_threshold;
        body.collision_flags = self.collision_flags;
        body.companion_id = self.companion_id;
        body.world_array_idx = self.world_array_idx;
        body.deactivation_time = self.deactivation_time;
        body.friction = self.friction;
        body.restitution = self.restitution;
        body.user_pointer = self.user_pointer;
        body.user_idx = self.user_idx;
        body.inv_inertia_tensor_world = self.inv_inertia_tensor_world;
        body.inertia_basis = self.inertia_basis;
        body.wheel_ray_bounds = self.wheel_ray_bounds;
        body.wheel_ray_bounds_valid = self.wheel_ray_bounds_valid;
        body.sleeping_raw_aabb = self.sleeping_raw_aabb;
        body.sleeping_aabb_valid = self.sleeping_aabb_valid;
        body.lin_vel = self.lin_vel;
        body.ang_vel = self.ang_vel;
        body.mass = self.mass;
        body.inv_mass = self.inv_mass;
        body.inv_inertia_local = self.inv_inertia_local;
        body.accum_lin_vel = self.accum_lin_vel;
        body.accum_ang_vel = self.accum_ang_vel;
        body.linear_damping = self.linear_damping;
        body.cached_linear_damping = self.cached_linear_damping;
        body.cached_damping_time_step = self.cached_damping_time_step;
        body.cached_linear_damping_value = self.cached_linear_damping_value;
        body.linear_sleeping_threshold = self.linear_sleeping_threshold;
        body.angular_sleeping_threshold = self.angular_sleeping_threshold;
        body.inv_mass_splat = self.inv_mass_splat;
    }
}

#[derive(Clone)]
pub struct RigidBody {
    world_trans: Affine3A,
    world_quat: Quat,
    /// Input quaternion for rotation integration. The solver can reuse it
    /// while the basis stays unchanged, even if the angular velocity changes.
    rotation_source: Quat,
    rotation_source_valid: bool,
    shape: CollisionShapes,
    activation: ActivationState,
    broadphase_handle: usize,

    pub interp_world_trans: Affine3A,
    pub contact_processing_threshold: f32,
    /// Cached shape breaking threshold (`angular_disc * 0.02`).
    /// Refresh this value when physical properties replace the shape.
    /// Read it via [`get_contact_breaking_threshold`](Self::get_contact_breaking_threshold).
    contact_breaking_threshold: f32,

    /// Preserve `IdentityTransform` when changing collision settings.
    /// Enable `NoAngularMotion` only with an identity matrix and quaternion.
    /// Transform setters maintain `IdentityTransform`.
    pub collision_flags: u8,
    pub companion_id: Option<usize>,
    /// The index of this object in `CollisionWorld`
    pub world_array_idx: usize,
    pub deactivation_time: f32,
    pub friction: f32,
    pub restitution: f32,
    pub user_pointer: usize,
    pub user_idx: UserInfoType,

    pub inv_inertia_tensor_world: Mat3A,
    /// Body basis used to build `inv_inertia_tensor_world`.
    ///
    /// Quantizing the transform does not refresh the inertia tensor, so this
    /// keeps the pre-quantize tick-start basis for row-form reuse.
    inertia_basis: Mat3A,
    /// Padded car hitbox bounds for wheel-ray rejection.
    ///
    /// [`cache_wheel_ray_bounds`](Self::cache_wheel_ray_bounds) fills this
    /// after tick-start quantization. Every transform or shape change clears
    /// it. An invalid value makes the wheel cast compute the bounds.
    wheel_ray_bounds: Aabb,
    wheel_ray_bounds_valid: bool,
    /// Cached raw world AABB from the last `update_aabbs_impl` while sleeping
    /// with `world_trans == interp_world_trans` (by raw bits).
    sleeping_raw_aabb: Aabb,
    sleeping_aabb_valid: bool,
    pub lin_vel: Vec3A,
    pub ang_vel: Vec3A,
    pub mass: f32,
    pub inv_mass: f32,
    pub inv_inertia_local: Vec3A,

    pub accum_lin_vel: Vec3A,
    pub accum_ang_vel: Vec3A,

    pub linear_damping: f32,
    /// Cached `(1 - linear_damping)^time_step` for the repeated fixed tick.
    cached_linear_damping: f32,
    cached_damping_time_step: f32,
    cached_linear_damping_value: f32,
    pub linear_sleeping_threshold: f32,
    pub angular_sleeping_threshold: f32,
    pub inv_mass_splat: Vec3A,
}

impl RigidBody {
    pub fn new(info: RigidBodyConstructionInfo) -> Self {
        let (inverse_mass, mut collision_flags) = if info.mass == 0.0 {
            (0.0, CollisionFlags::StaticObject as u8)
        } else {
            (1.0 / info.mass, 0)
        };

        if info.start_world_trans.matrix3 == Mat3A::IDENTITY {
            if info.mass == 0.0 {
                collision_flags |= CollisionFlags::NoAngularMotion;
            }

            if info.start_world_trans.translation == Vec3A::ZERO {
                collision_flags |= CollisionFlags::IdentityTransform;
            }
        }

        let linear_damping = info.linear_damping.clamp(0.0, 1.0);
        let linear_sleeping_threshold = info.linear_sleeping_threshold;
        let angular_sleeping_threshold = info.angular_sleeping_threshold;

        let inv_inertia_local = Vec3A::select(
            info.local_inertia.cmpeq(Vec3A::ZERO),
            Vec3A::ZERO,
            1.0 / info.local_inertia,
        );

        let inv_inertia_tensor_world =
            world_inverse_inertia(info.start_world_trans.matrix3, inv_inertia_local);

        // Cache the angular-disc threshold for manifold creation.
        let contact_breaking_threshold = info
            .collision_shape
            .get_contact_breaking_threshold(CONTACT_BREAKING_THRESHOLD);

        Self {
            world_trans: info.start_world_trans,
            world_quat: bullet_quat_from_basis_columns(
                info.start_world_trans.matrix3.x_axis,
                info.start_world_trans.matrix3.y_axis,
                info.start_world_trans.matrix3.z_axis,
            ),
            rotation_source: Quat::IDENTITY,
            rotation_source_valid: false,
            interp_world_trans: info.start_world_trans,
            contact_processing_threshold: f32::MAX,
            contact_breaking_threshold,
            broadphase_handle: 0,
            shape: info.collision_shape,
            collision_flags,
            companion_id: None,
            world_array_idx: 0,
            activation: ActivationState::Active,
            deactivation_time: 0.0,
            friction: info.friction,
            restitution: info.restitution,
            user_pointer: 0,
            user_idx: UserInfoType::default(),
            inv_inertia_tensor_world,
            inertia_basis: info.start_world_trans.matrix3,
            wheel_ray_bounds: Aabb::ZERO,
            wheel_ray_bounds_valid: false,
            sleeping_raw_aabb: Aabb::ZERO,
            sleeping_aabb_valid: false,
            lin_vel: Vec3A::ZERO,
            ang_vel: Vec3A::ZERO,
            mass: info.mass,
            inv_mass: inverse_mass,
            inv_inertia_local,
            accum_lin_vel: Vec3A::ZERO,
            accum_ang_vel: Vec3A::ZERO,
            linear_damping,
            cached_linear_damping: 1.0,
            cached_damping_time_step: 0.0,
            cached_linear_damping_value: linear_damping,
            linear_sleeping_threshold,
            angular_sleeping_threshold,
            inv_mass_splat: Vec3A::splat(inverse_mass),
        }
    }

    /// Cached breaking threshold for this body's current shape (see field docs).
    #[inline]
    pub const fn get_contact_breaking_threshold(&self) -> f32 {
        self.contact_breaking_threshold
    }

    /// Assert that an inserted static body does not change transform.
    ///
    /// A static proxy AABB is final after `CollisionWorld::add_collision_obj`
    /// assigns a broadphase handle. The `bullet` module is private, and the
    /// public `Arena` API exposes no mutable static body. Internal setup code
    /// must set `start_world_trans` before insertion.
    #[inline]
    fn assert_static_transform_unchanged(&self, world_trans: &Affine3A) {
        assert!(
            !self.is_static_obj()
                || self.broadphase_handle == 0
                || *world_trans == self.world_trans,
            "static collision object {} changed its world transform after broadphase insertion; its proxy AABB would be stale",
            self.world_array_idx
        );
    }

    /// Set the world transform.
    /// Ignore rotation when `NoAngularMotion` is set. Keep angular velocity.
    ///
    /// # Panics
    ///
    /// Panics when this is a static body with a broadphase handle and the new
    /// transform differs from the cached transform.
    pub fn set_world_trans(&mut self, mut world_trans: Affine3A) {
        let world_quat = if self.collision_flags & CollisionFlags::NoAngularMotion != 0 {
            world_trans.matrix3 = Mat3A::IDENTITY;
            Quat::IDENTITY
        } else {
            bullet_quat_from_basis_columns(
                world_trans.matrix3.x_axis,
                world_trans.matrix3.y_axis,
                world_trans.matrix3.z_axis,
            )
        };
        self.assert_static_transform_unchanged(&world_trans);

        self.world_quat = world_quat;
        self.world_trans = world_trans;
        self.rotation_source_valid = false;
        self.update_transform_flags();
        self.clear_wheel_ray_bounds();
    }

    #[inline]
    fn update_transform_flags(&mut self) {
        debug_assert!(
            self.collision_flags & CollisionFlags::NoAngularMotion == 0
                || self.world_trans.matrix3 == Mat3A::IDENTITY,
            "NoAngularMotion requires an identity world matrix"
        );
        self.collision_flags &= !CollisionFlags::IdentityTransform;
        if self.world_trans.translation == Vec3A::ZERO
            && (self.collision_flags & CollisionFlags::NoAngularMotion != 0
                || self.world_trans.matrix3 == Mat3A::IDENTITY)
        {
            self.collision_flags |= CollisionFlags::IdentityTransform;
        }
    }

    pub const fn get_world_trans(&self) -> &Affine3A {
        &self.world_trans
    }

    pub const fn get_world_rot(&self) -> Quat {
        self.world_quat
    }

    /// Set the world transform and its matching cached quaternion.
    ///
    /// The caller must supply a quaternion that describes the matrix.
    /// This avoids a matrix conversion when the quaternion is already known.
    /// Ignore both rotations when `NoAngularMotion` is set.
    ///
    /// # Panics
    ///
    /// Panics when an inserted static body changes its transform.
    #[inline]
    pub(crate) fn set_world_trans_and_rot(&mut self, mut world_trans: Affine3A, mut quat: Quat) {
        if self.collision_flags & CollisionFlags::NoAngularMotion != 0 {
            world_trans.matrix3 = Mat3A::IDENTITY;
            quat = Quat::IDENTITY;
        }
        self.assert_static_transform_unchanged(&world_trans);
        self.world_trans = world_trans;
        self.world_quat = quat;
        self.rotation_source_valid = false;
        self.update_transform_flags();
        self.clear_wheel_ray_bounds();
    }

    pub const fn get_collision_shape(&self) -> &CollisionShapes {
        &self.shape
    }

    /// Cache the padded car hitbox bounds for wheel-ray rejection.
    ///
    /// Bounds are in physics units. Call this after tick-start quantization.
    /// A transform or shape change clears the cache. Leave it invalid for
    /// other shapes.
    pub(crate) fn cache_wheel_ray_bounds(&mut self) {
        let CollisionShapes::Compound(compound) = &self.shape else {
            self.clear_wheel_ray_bounds();
            return;
        };

        self.wheel_ray_bounds = padded_car_ray_bounds(compound, &self.world_trans);
        self.wheel_ray_bounds_valid = true;
    }

    /// Padded car hitbox bounds from the last cache call, in physics units.
    ///
    /// Returns `None` when no valid cache exists. A transform or shape change
    /// clears the cache.
    #[inline]
    #[must_use]
    pub(crate) fn get_wheel_ray_bounds(&self) -> Option<&Aabb> {
        self.wheel_ray_bounds_valid
            .then_some(&self.wheel_ray_bounds)
    }

    #[inline]
    fn clear_wheel_ray_bounds(&mut self) {
        self.wheel_ray_bounds_valid = false;
        self.sleeping_aabb_valid = false;
    }

    /// Return the cached raw AABB when the body's `world_trans` and shape have
    /// not changed and `interp_world_trans` matches `world_trans` bit-for-bit.
    #[inline]
    #[must_use]
    pub(crate) fn cached_sleeping_raw_aabb(&self) -> Option<Aabb> {
        (self.sleeping_aabb_valid && same_affine_bits(&self.world_trans, &self.interp_world_trans))
            .then_some(self.sleeping_raw_aabb)
    }

    /// Record the raw AABB after updating the broadphase for a sleeping body.
    #[inline]
    pub(crate) fn cache_sleeping_raw_aabb(&mut self, raw_aabb: Aabb) {
        if same_affine_bits(&self.world_trans, &self.interp_world_trans) {
            self.sleeping_raw_aabb = raw_aabb;
            self.sleeping_aabb_valid = true;
        } else {
            self.sleeping_aabb_valid = false;
        }
    }

    /// Drop any cached sleeping AABB.
    #[inline]
    pub(crate) fn clear_sleeping_aabb_cache(&mut self) {
        if self.sleeping_aabb_valid {
            self.sleeping_aabb_valid = false;
        }
    }

    pub fn is_static_obj(&self) -> bool {
        (self.collision_flags & CollisionFlags::StaticObject) != 0
    }

    pub const fn is_active(&self) -> bool {
        !matches!(
            self.activation,
            ActivationState::Sleeping | ActivationState::DisableSimulation
        )
    }

    pub fn has_contact_response(&self) -> bool {
        self.collision_flags & CollisionFlags::NoContactResponse == 0
    }

    pub fn set_activation_state(&mut self, new_state: ActivationState) {
        if self.activation != ActivationState::DisableSimulation {
            self.activation = new_state;
        }
    }

    pub(crate) fn update_physical_properties(&mut self, properties: RigidBodyUpdateInfo) {
        self.shape = properties.shape;
        self.mass = properties.mass;
        self.inv_mass = if properties.mass == 0.0 {
            0.0
        } else {
            1.0 / properties.mass
        };
        self.inv_mass_splat = Vec3A::splat(self.inv_mass);
        self.inv_inertia_local = Vec3A::select(
            properties.local_inertia.cmpeq(Vec3A::ZERO),
            Vec3A::ZERO,
            1.0 / properties.local_inertia,
        );
        self.update_inertia_tensor();
        self.contact_breaking_threshold = self
            .shape
            .get_contact_breaking_threshold(CONTACT_BREAKING_THRESHOLD);
        self.friction = properties.friction;
        self.restitution = properties.restitution;
        self.linear_damping = properties.linear_damping.clamp(0.0, 1.0);
        self.cached_damping_time_step = 0.0;
        self.cached_linear_damping_value = self.linear_damping;
        self.clear_accum_vels();
        self.clear_wheel_ray_bounds();
        self.force_activate();
    }

    pub const fn force_activate(&mut self) {
        self.activation = ActivationState::Active;
        self.deactivation_time = 0.0;
    }

    pub const fn set_broadphase_handle(&mut self, handle: usize) {
        self.broadphase_handle = handle;
        self.sleeping_aabb_valid = false;
    }

    pub const fn get_broadphase_handle(&self) -> usize {
        self.broadphase_handle
    }

    pub fn set_lin_vel(&mut self, lin_vel: Vec3A) {
        debug_assert!(!lin_vel.is_nan());
        self.lin_vel = lin_vel;
    }

    pub fn set_ang_vel(&mut self, ang_vel: Vec3A) {
        debug_assert!(!ang_vel.is_nan());
        self.ang_vel = ang_vel;
    }

    #[inline]
    pub fn update_inertia_tensor(&mut self) {
        self.inertia_basis = self.get_world_trans().matrix3;
        self.inv_inertia_tensor_world = self.world_inverse_inertia_from_basis();
    }

    #[inline]
    #[must_use]
    pub(crate) const fn inertia_basis(&self) -> Mat3A {
        self.inertia_basis
    }

    /// Rebuild the tensor from the basis used at the last inertia update.
    /// This excludes any separate tensor override supplied with a body state.
    pub(crate) fn world_inverse_inertia_from_basis(&self) -> Mat3A {
        world_inverse_inertia(self.inertia_basis, self.inv_inertia_local)
    }

    /// Apply the world inverse inertia in row order.
    #[inline]
    pub(crate) fn apply_inverse_inertia_world_bt(&self, torque_world_bt: Vec3A) -> Vec3A {
        self.inv_inertia_tensor_world
            .transpose_mul_vec3a(torque_world_bt)
    }

    /// Return true when a split-impulse turn can change this body's basis.
    ///
    /// Apply split turn to cars and to the round ball. Keep the original puck
    /// behavior: the hull applies split turn unless angular motion is disabled.
    #[inline]
    pub(crate) fn applies_split_turn(&self) -> bool {
        if self.user_idx != UserInfoType::Ball {
            return true;
        }
        if self.collision_flags & CollisionFlags::NoAngularMotion != 0 {
            return false;
        }
        if self.collision_flags & CollisionFlags::LockRotation == 0 {
            return true;
        }

        let inv = self.inv_inertia_local;
        inv.x != inv.y || inv.y != inv.z
    }

    /// Add an impulse of a given type
    ///
    /// `massed`: Scale down by `self.inv_mass`
    ///
    /// `accum`: Accumulate this impulse to be applied while
    /// stepping the simulation (instead of immediately)
    #[inline(always)] // Should assure const evaluation
    pub fn add_impulse(&mut self, impulse: Impulse, massed: bool, accum: bool) {
        let mut lin_impulse = Vec3A::ZERO;
        let mut ang_impulse = Vec3A::ZERO;

        let massed_scaler = if massed { self.inv_mass } else { 1.0 };
        match impulse {
            Impulse::Linear(v) => {
                lin_impulse = v * massed_scaler;
            }
            Impulse::LinearRelPos(v, rel_pos) => {
                lin_impulse = v * massed_scaler;
                ang_impulse = self.inv_inertia_tensor_world * rel_pos.cross(v);
                if !massed {
                    ang_impulse *= self.mass; // Have to undo the effects of inv inertia tensor
                }
            }
            Impulse::Angular(av) => {
                ang_impulse = av * massed_scaler;
            }
        };

        if accum {
            self.accum_lin_vel += lin_impulse;
            self.accum_ang_vel += ang_impulse;
        } else {
            self.lin_vel += lin_impulse;
            self.ang_vel += ang_impulse;
        }
    }

    pub fn apply_damping(&mut self, time_step: f32) {
        if self.linear_damping != 0.0 {
            if self.cached_damping_time_step != time_step
                || self.cached_linear_damping_value != self.linear_damping
            {
                self.cached_linear_damping = powf((1.0 - self.linear_damping).max(0.0), time_step);
                self.cached_damping_time_step = time_step;
                self.cached_linear_damping_value = self.linear_damping;
            }

            self.lin_vel *= self.cached_linear_damping;
        }
    }

    #[inline]
    pub(crate) fn integrates_rotation(&self) -> bool {
        self.collision_flags & (CollisionFlags::NoAngularMotion | CollisionFlags::LockRotation) == 0
    }

    /// True when the body still has the basis used by rotation prediction.
    #[inline]
    pub(crate) fn rotation_source_is_cached(&self) -> bool {
        self.rotation_source_valid
    }

    /// Integrate motion without replacing the current transform.
    ///
    /// `time_step` is in seconds. Keep the result matrix and quaternion
    /// together. Converting back from the matrix can discard low bits.
    #[inline]
    pub(crate) fn integrate_motion(
        &mut self,
        lin_vel: Vec3A,
        ang_vel: Vec3A,
        time_step: f32,
        rotates: bool,
    ) -> (Affine3A, Quat) {
        self.integrate_motion_mode::<false, false>(lin_vel, ang_vel, time_step, rotates)
    }

    #[inline(always)]
    pub(crate) fn integrate_motion_mode<const FAST_PROBE: bool, const INLINE_FMA: bool>(
        &mut self,
        lin_vel: Vec3A,
        ang_vel: Vec3A,
        time_step: f32,
        rotates: bool,
    ) -> (Affine3A, Quat) {
        let mut trans = self.world_trans;
        integrate_trans_no_rot(&mut trans.translation, lin_vel, time_step);
        let quat = if rotates {
            if !self.rotation_source_valid {
                let basis = trans.matrix3;
                self.rotation_source =
                    quat_from_basis_columns(basis.x_axis, basis.y_axis, basis.z_axis);
                self.rotation_source_valid = true;
            }

            if FAST_PROBE {
                integrate_orientation_fast(
                    &mut trans.matrix3,
                    self.rotation_source,
                    ang_vel,
                    time_step,
                )
            } else if INLINE_FMA {
                integrate_orientation_inline_from_quat(
                    &mut trans.matrix3,
                    self.rotation_source,
                    ang_vel,
                    time_step,
                )
            } else {
                integrate_orientation_from_quat(
                    &mut trans.matrix3,
                    self.rotation_source,
                    ang_vel,
                    time_step,
                )
            }
        } else {
            self.world_quat
        };

        (trans, quat)
    }

    #[inline(always)]
    pub(crate) fn predict_integration_trans_and_rot<
        const FAST_PROBE: bool,
        const INLINE_FMA: bool,
    >(
        &mut self,
        time_step: f32,
    ) -> (Affine3A, Quat) {
        self.integrate_motion_mode::<FAST_PROBE, INLINE_FMA>(
            self.lin_vel,
            self.ang_vel,
            time_step,
            self.integrates_rotation(),
        )
    }

    /// Set the center-of-mass transform and its matching orientation.
    ///
    /// Use this form when the caller already has the exact integrated
    /// quaternion. It keeps the quaternion and the matrix coherent.
    #[inline]
    pub(crate) fn set_center_of_mass_trans_and_rot(&mut self, xform: Affine3A, quat: Quat) {
        self.set_world_trans_and_rot(xform, quat);
        self.interp_world_trans = self.world_trans;

        self.update_inertia_tensor();
    }

    pub fn get_vel_in_local_point(&self, rel_pos: Vec3A) -> Vec3A {
        self.lin_vel + self.ang_vel.cross(rel_pos)
    }

    pub fn update_activation_state(&mut self, time_step: f32) {
        if self.collision_flags & CollisionFlags::CanSleep == 0 {
            self.set_activation_state(ActivationState::Active);
            return;
        }

        if self.activation == ActivationState::Sleeping {
            return;
        }

        let lin_thresh_sq = self.linear_sleeping_threshold * self.linear_sleeping_threshold;
        let ang_thresh_sq = self.angular_sleeping_threshold * self.angular_sleeping_threshold;
        let within_sleep_thresh = self.lin_vel.length_squared() < lin_thresh_sq
            && self.ang_vel.length_squared() < ang_thresh_sq;

        if within_sleep_thresh {
            self.deactivation_time += time_step;
            if self.deactivation_time > 2.0 && self.activation == ActivationState::Active {
                self.set_activation_state(ActivationState::WantsDeactivation);
            }
        } else {
            self.deactivation_time = 0.0;
            self.set_activation_state(ActivationState::Active);
        }
    }

    pub(crate) const fn activation_state(&self) -> ActivationState {
        self.activation
    }

    /// Set the activation state without the `DisableSimulation` guard.
    ///
    /// Use this to restore an exact captured state. It does not change the
    /// velocity or the deactivation timer.
    pub(crate) fn restore_activation_state(&mut self, state: ActivationState) {
        self.activation = state;
    }

    pub(crate) fn sleep(&mut self) {
        self.set_activation_state(ActivationState::Sleeping);
        self.lin_vel = Vec3A::ZERO;
        self.ang_vel = Vec3A::ZERO;
    }

    pub fn clear_accum_vels(&mut self) {
        self.accum_lin_vel = Vec3A::ZERO;
        self.accum_ang_vel = Vec3A::ZERO;
    }

    pub fn get_mass(&self) -> f32 {
        if self.inv_mass == 0.0 {
            0.0
        } else {
            1.0 / self.inv_mass
        }
    }

    pub fn compute_impulse_denominator_at_offset(&self, offset: Vec3A, normal: Vec3A) -> f32 {
        let torque_axis = offset.cross(normal);
        // The tensor stores the inverse inertia with the local scale on the
        // right-hand matrix. Use its columns without transposing them. The
        // two products need not agree in the low bits.
        let vec = (self.inv_inertia_tensor_world * torque_axis).cross(offset);

        self.inv_mass + normal.dot(vec)
    }

    pub const fn get_up_vector(&self) -> Vec3A {
        self.get_world_trans().matrix3.z_axis
    }

    pub const fn get_world_pos(&self) -> Vec3A {
        self.get_world_trans().translation
    }

    /// Set the world translation.
    ///
    /// # Panics
    ///
    /// Panics when this is a static body with a broadphase handle and the new
    /// position differs from the cached position.
    pub fn set_world_pos(&mut self, pos: Vec3A) {
        let mut world_trans = self.world_trans;
        world_trans.translation = pos;
        self.assert_static_transform_unchanged(&world_trans);
        self.world_trans.translation = pos;
        self.update_transform_flags();
        self.clear_wheel_ray_bounds();
    }

    pub fn limit_vels(&mut self, max_lin_speed: f32, max_ang_speed: f32) {
        if self.lin_vel.length_squared() > max_lin_speed.powi(2) {
            self.lin_vel = self.lin_vel.normalize_or_zero() * max_lin_speed;
        }

        if self.ang_vel.length_squared() > max_ang_speed.powi(2) {
            self.ang_vel = self.ang_vel.normalize_or_zero() * max_ang_speed;
        }
    }
}
