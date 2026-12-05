//! Pure-Rust bit-exact full-arena Soccar static mesh + plane vehicle physics stepper matching
//! RocketSim 0.4.0.
//!
//! Extends [`FastPlaneCar`] across all 16 Soccar `.cmf` collision meshes (8,020 triangles, with
//! exact component-local frames for the 4 goal components), all 4 infinite static planes
//! (`Floor`, `Ceiling`, `LeftWall`, `RightWall`), and both bounded goal-floor contact planes
//! (`soccar_goal_floors()`).
//!
//! When the car lies inside an exclusive static-plane interior (`select_plane_for_pos`) and fits
//! within `FastPlaneConfig::within_plane_margin`, [`FastMeshCar`] automatically takes the O(1)
//! single-plane fast path without touching the 3D triangle grid. Outside the interior (backwalls,
//! 45° corners, curved floor-wall and wall-ceiling ramps, goal mouths, and goal interiors), it
//! queries a compact CSR 3D uniform grid (`3.0` BT = `150` UU cells) using RocketSim's exact
//! quantized BVH leaf bounds, triangle ray math, flat-floor snap, and conservative 13-axis
//! OBB-triangle SAT clearance check.
//!
//! On any chassis contact risk, ambiguous non-identical equal-fraction ray tie, slab-order edge
//! case, invalid/non-finite config or state, or unknown flat-ground jump re-arm timer,
//! [`FastMeshCar::step_tick`] returns `false` so callers cleanly fall back to `Arena::step_tick()`.

// Pending Wave 3B caller wiring in traj_refine / refine / infer.
#![allow(dead_code)]

use std::array::from_fn;
use std::sync::OnceLock;

use glam::{Mat3A, U16Vec3, Vec3A, Vec4};
use rocketsim::consts::BT_TO_UU;
use rocketsim::{CarControls, CarState, CollisionMeshFile, GameMode};

use crate::fast_plane::{
    FastCarDynamics, FastPlaneCar, FastPlaneConfig, FlatPlane, WheelRayHit, WheelSurface,
    cast_wheel_rays_plane, chassis_clears_plane, select_plane_for_pos,
};

/// Uniform 3D spatial grid cell size in Bullet units (`3.0 BT = 150 UU`).
const CELL_SIZE_BT: f32 = 3.0;
const INV_CELL_SIZE_BT: f32 = 1.0 / CELL_SIZE_BT;
/// Matches RocketSim `quad_ray_callbacks::EDGE_TOLERANCE`.
const EDGE_TOLERANCE: f32 = -0.0001;
/// Matches RocketSim `StaticPlaneShape::get_aabb` offset (`0.2 BT`).
const PLANE_AABB_OFFSET_BT: f32 = 0.2;
/// Matches RocketSim `StaticPlaneShape::offset_hit_implies_slab_hit::MAX_COORD`.
const PLANE_OFFSET_SLAB_MAX_COORD_BT: f32 = 16_384.0;
/// Conservative chassis-triangle rounding slack beyond `contact_breaking_threshold` (`0.25 UU`).
/// Note: `FastPlaneConfig::hitbox_support_half_bt` (`implicit_dim + margin`) already includes the
/// car `BoxShape` margin, and `TriangleShape` has margin `0.0` in RocketSim 0.4.0.
const CHASSIS_EPS_BT: f32 = 0.005;
/// Local AABB safety padding (`0.005 UU`) before SAT and for mesh-body bounds checks.
const LOCAL_AABB_SLACK_BT: f32 = 1.0e-4;
/// Grid insertion AABB padding (`0.05 UU`) so boundary triangles appear in both adjacent cells.
const GRID_TRI_PAD_BT: f32 = 1.0e-3;
/// Cap on grid cells visited per query (all 7 stock presets visit at most `3^3 = 27` cells).
const MAX_QUERY_CELLS: usize = 256;
/// Maximum `|y|` in UU covered by `FastMeshCar` (Soccar goal backwalls sit at `|y| = 6000 UU`).
const MAX_ARENA_Y_UU: f32 = 6_200.0;
/// Upper bound on static mesh components tracked in a `u32` active bitmask (Soccar has 16).
const MAX_MESH_COMPONENTS: usize = 32;
/// Sentinel primitive id for an unhit wheel ray.
const NO_HIT: u32 = u32::MAX;
/// Matches RocketSim `raycaster::VehicleRaycaster::cast_rays` flat-floor snap thresholds.
const FLOOR_SNAP_NORMAL_Z: f32 = 0.999;
const FLOOR_SNAP_POINT_Z: f32 = 1.0e-3;
/// Maximum allowed deviation from unit-length orthogonal basis vectors in `chassis_clears_world`.
const ORTHO_TOL: f32 = 2.0e-5;

static SOCCAR_STATIC_WORLD: OnceLock<SoccarStaticWorld> = OnceLock::new();

/// Returns the cached immutable [`SoccarStaticWorld`] once RocketSim's Soccar collision meshes
/// have been initialized, or `None` if meshes are not loaded yet (without poisoning the cache).
#[must_use]
pub(crate) fn soccar_static_world() -> Option<&'static SoccarStaticWorld> {
    if let Some(world) = SOCCAR_STATIC_WORLD.get() {
        return Some(world);
    }
    let mesh_files = rocketsim::try_get_arena_collision_mesh_files(GameMode::Soccar).ok()?;
    if mesh_files.is_empty() {
        return None;
    }
    let built = SoccarStaticWorld::build(&mesh_files)?;
    let _ = SOCCAR_STATIC_WORLD.set(built);
    SOCCAR_STATIC_WORLD.get()
}

/// Per-component rigid-body transform and bounds matching RocketSim's static `TriangleMesh` bodies.
#[derive(Clone, Copy)]
struct MeshComponent {
    translation: Vec3A,
    is_identity: bool,
    /// Exact world-space broadphase AABB (`aabb_ident_cache + translation`).
    body_aabb_min: Vec3A,
    body_aabb_max: Vec3A,
    /// Exact component-local BVH root AABB (union of all quantized leaf bounds).
    tree_aabb_min: Vec3A,
    tree_aabb_max: Vec3A,
}

/// Compact 28-byte quantized BVH leaf AABB in component-local Bullet space.
///
/// Matches RocketSim's `bvh.leaves[k].bounds` bit-for-bit for ray slab tests and strictly encloses
/// the unquantized triangle AABB for conservative chassis AABB rejection.
#[derive(Clone, Copy)]
#[repr(C)]
struct TriBounds {
    leaf_min: [f32; 3],
    leaf_max: [f32; 3],
    mesh_idx: u32,
}

/// Compact 68-byte triangle geometry in component-local Bullet space.
#[derive(Clone, Copy)]
#[repr(C)]
struct StaticTri {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    /// Exact unit normal from RocketSim `triangle_shape::triangle_normal`.
    normal: [f32; 3],
    /// Unnormalized face cross product `(v1 - v0).cross(v2 - v0)` (`TrianglePlane::face`).
    face: [f32; 3],
    /// Plane distance `v0.dot(face)`.
    dist: f32,
    /// `EDGE_TOLERANCE * face.length_squared()`.
    edge_tolerance: f32,
}

/// Exact replica of RocketSim `optimized_bvh::BvhQuantization`.
struct BvhQuantization {
    min: Vec3A,
    max: Vec3A,
    scale: Vec3A,
}

impl BvhQuantization {
    fn new(aabb_min: Vec3A, aabb_max: Vec3A) -> Self {
        const MARGIN: f32 = 1.0;
        const QUANTIZED_RANGE: f32 = 65533.0;

        let margin = Vec3A::splat(MARGIN);
        let mut result = Self {
            min: aabb_min - margin,
            max: aabb_max + margin,
            scale: Vec3A::ZERO,
        };
        result.update_scale(QUANTIZED_RANGE);

        let quantized_min = result.quantize_point(result.min, false);
        let unquantized_min = result.unquantize_point(quantized_min);
        result.min = result.min.min(unquantized_min - margin);

        let quantized_max = result.quantize_point(result.max, true);
        let unquantized_max = result.unquantize_point(quantized_max);
        result.max = result.max.max(unquantized_max + margin);
        result.update_scale(QUANTIZED_RANGE);

        result
    }

    fn update_scale(&mut self, quantized_range: f32) {
        self.scale = Vec3A::splat(quantized_range) / (self.max - self.min);
    }

    fn quantize_point(&self, point: Vec3A, is_max: bool) -> U16Vec3 {
        let value = (point - self.min) * self.scale;
        let mut result = U16Vec3::ZERO;
        for axis in 0..3 {
            result[axis] = if is_max {
                ((value[axis] + 1.0) as i32 as u16) | 1
            } else {
                (value[axis] as i32 as u16) & 0xfffe
            };
        }
        result
    }

    fn unquantize_point(&self, point: U16Vec3) -> Vec3A {
        point.as_vec3a() / self.scale + self.min
    }

    fn quantize_aabb(&self, min: Vec3A, max: Vec3A) -> (Vec3A, Vec3A) {
        (
            self.unquantize_point(self.quantize_point(min, false)),
            self.unquantize_point(self.quantize_point(max, true)),
        )
    }
}

/// Exact replica of RocketSim `optimized_bvh::update_triangle_aabb`.
#[inline]
fn update_triangle_aabb(v0: Vec3A, v1: Vec3A, v2: Vec3A) -> (Vec3A, Vec3A) {
    const MIN_AABB_DIMENSION: f32 = 0.002;
    const MIN_AABB_HALF_DIMENSION: f32 = MIN_AABB_DIMENSION / 2.0;

    let mut min = v0.min(v1).min(v2);
    let mut max = v0.max(v1).max(v2);
    let diff = (max - min).cmplt(Vec3A::splat(MIN_AABB_DIMENSION));
    if diff.any() {
        let [x, y, z]: [bool; 3] = diff.into();
        if x {
            max.x += MIN_AABB_HALF_DIMENSION;
            min.x -= MIN_AABB_HALF_DIMENSION;
        }
        if y {
            max.y += MIN_AABB_HALF_DIMENSION;
            min.y -= MIN_AABB_HALF_DIMENSION;
        }
        if z {
            max.z += MIN_AABB_HALF_DIMENSION;
            min.z -= MIN_AABB_HALF_DIMENSION;
        }
    }
    (min, max)
}

/// Exact replica of RocketSim `triangle_shape::triangle_normal` (`1 / length` multiply order).
#[inline]
fn triangle_normal(a: Vec3A, b: Vec3A, c: Vec3A) -> Vec3A {
    let e1 = b - a;
    let e2 = c - a;
    let n = e1.cross(e2);
    let inv_len = 1.0 / (n.x * n.x + n.y * n.y + n.z * n.z).sqrt();
    Vec3A::new(n.x * inv_len, n.y * inv_len, n.z * inv_len)
}

#[inline(always)]
fn same_vec3_bits(a: Vec3A, b: Vec3A) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline(always)]
fn aabb_intersects(a_min: Vec3A, a_max: Vec3A, b_min: Vec3A, b_max: Vec3A) -> bool {
    (a_min.cmple(b_max) & a_max.cmpge(b_min)).all()
}

#[inline]
fn is_orthonormal_basis(m: Mat3A) -> bool {
    let x = m.x_axis;
    let y = m.y_axis;
    let z = m.z_axis;
    x.is_finite()
        && y.is_finite()
        && z.is_finite()
        && (x.length_squared() - 1.0).abs() <= ORTHO_TOL
        && (y.length_squared() - 1.0).abs() <= ORTHO_TOL
        && (z.length_squared() - 1.0).abs() <= ORTHO_TOL
        && x.dot(y).abs() <= ORTHO_TOL
        && x.dot(z).abs() <= ORTHO_TOL
        && y.dot(z).abs() <= ORTHO_TOL
}

/// Exact replica of RocketSim `QuadRayInfo::intersect_quad_ray_aabb` with `lambda_max = Vec4::ONE`,
/// additionally returning `t_enter` to detect traversal-order slab pruning ambiguities.
#[inline(always)]
fn intersect_quad_ray_aabb_with_enter(
    origins: &[Vec4; 3],
    inv_dir: &[Vec4; 3],
    min: Vec3A,
    max: Vec3A,
) -> (u8, Vec4) {
    let t0x = (min.x - origins[0]) * inv_dir[0];
    let t1x = (max.x - origins[0]) * inv_dir[0];
    let tminx = t0x.min(t1x);
    let tmaxx = t0x.max(t1x);

    let t0y = (min.y - origins[1]) * inv_dir[1];
    let t1y = (max.y - origins[1]) * inv_dir[1];
    let tminy = t0y.min(t1y);
    let tmaxy = t0y.max(t1y);

    let t0z = (min.z - origins[2]) * inv_dir[2];
    let t1z = (max.z - origins[2]) * inv_dir[2];
    let tminz = t0z.min(t1z);
    let tmaxz = t0z.max(t1z);

    let t_enter = tminx.max(tminy).max(tminz);
    let t_exit = tmaxx.min(tmaxy).min(tmaxz);

    let cond1 = t_enter.cmple(t_exit);
    let cond2 = t_exit.cmpge(Vec4::ZERO);
    let cond3 = t_enter.cmple(Vec4::ONE);

    ((cond1 & cond2 & cond3).bitmask() as u8, t_enter)
}

#[derive(Clone, Copy)]
struct LocalRayPacket {
    from: [Vec3A; 4],
    to: [Vec3A; 4],
    origins: [Vec4; 3],
    inv_dirs: [Vec4; 3],
    union_min: Vec3A,
    union_max: Vec3A,
}

impl LocalRayPacket {
    /// Matches `QuadRayInfo::calc_pos_dir` (non-finite `1 / delta` lanes become `Vec4::MAX`).
    #[inline]
    fn new(from: [Vec3A; 4], to: [Vec3A; 4], union_min: Vec3A, union_max: Vec3A) -> Self {
        let origins = [
            Vec4::from_array([from[0].x, from[1].x, from[2].x, from[3].x]),
            Vec4::from_array([from[0].y, from[1].y, from[2].y, from[3].y]),
            Vec4::from_array([from[0].z, from[1].z, from[2].z, from[3].z]),
        ];
        let targets = [
            Vec4::from_array([to[0].x, to[1].x, to[2].x, to[3].x]),
            Vec4::from_array([to[0].y, to[1].y, to[2].y, to[3].y]),
            Vec4::from_array([to[0].z, to[1].z, to[2].z, to[3].z]),
        ];
        let mut inv_dirs = [
            Vec4::ONE / (targets[0] - origins[0]),
            Vec4::ONE / (targets[1] - origins[1]),
            Vec4::ONE / (targets[2] - origins[2]),
        ];
        for inv_dir in &mut inv_dirs {
            *inv_dir = Vec4::select(inv_dir.is_finite_mask(), *inv_dir, Vec4::MAX);
        }
        Self {
            from,
            to,
            origins,
            inv_dirs,
            union_min,
            union_max,
        }
    }
}

#[derive(Clone, Copy)]
struct HitCandidate {
    frac: f32,
    point: Vec3A,
    normal: Vec3A,
    prim_id: u32,
    t_enter: f32,
    aabb_uncertain: bool,
}

/// Tracks the closest hit per wheel ray independent of grid/BVH visitation order, flagging any
/// non-identical equal-fraction tie or potential BVH slab-order pruning ambiguity for Bullet fallback.
struct QuadHitTracker {
    best_frac: [f32; 4],
    second_best_frac: [f32; 4],
    best_t_enter: [f32; 4],
    best_point: [Vec3A; 4],
    best_normal: [Vec3A; 4],
    best_prim: [u32; 4],
    best_ambiguous: [bool; 4],
}

impl QuadHitTracker {
    #[inline]
    fn new() -> Self {
        Self {
            best_frac: [1.0; 4],
            second_best_frac: [1.0; 4],
            best_t_enter: [f32::NEG_INFINITY; 4],
            best_point: [Vec3A::ZERO; 4],
            best_normal: [Vec3A::ZERO; 4],
            best_prim: [NO_HIT; 4],
            best_ambiguous: [false; 4],
        }
    }

    #[inline(always)]
    fn record(&mut self, i: usize, cand: HitCandidate) {
        let cur = self.best_frac[i];
        if cand.frac < cur {
            if self.best_prim[i] != NO_HIT {
                self.second_best_frac[i] = cur;
            }
            self.best_frac[i] = cand.frac;
            self.best_t_enter[i] = cand.t_enter;
            self.best_point[i] = cand.point;
            self.best_normal[i] = cand.normal;
            self.best_prim[i] = cand.prim_id;
            self.best_ambiguous[i] = cand.aabb_uncertain;
        } else if cand.frac == cur {
            if cand.prim_id == self.best_prim[i] {
                return;
            }
            if cand.frac < self.second_best_frac[i] {
                self.second_best_frac[i] = cand.frac;
            }
            if cand.t_enter > self.best_t_enter[i] {
                self.best_t_enter[i] = cand.t_enter;
            }
            if cand.aabb_uncertain
                || cand.frac.to_bits() != cur.to_bits()
                || !same_vec3_bits(cand.normal, self.best_normal[i])
                || !same_vec3_bits(cand.point, self.best_point[i])
            {
                self.best_ambiguous[i] = true;
            }
        } else if cand.prim_id != self.best_prim[i] && cand.frac < self.second_best_frac[i] {
            self.second_best_frac[i] = cand.frac;
        }
    }

    #[inline]
    fn finish(
        self,
        sources: &[Vec3A; 4],
        targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]> {
        let mut out = [None; 4];
        for i in 0..4 {
            if self.best_prim[i] == NO_HIT {
                continue;
            }
            if self.best_ambiguous[i] || self.best_t_enter[i] > self.second_best_frac[i] {
                return None;
            }
            let normal = self.best_normal[i];
            let mut point = self.best_point[i];
            // Exact flat-floor snap from RocketSim `bullet/dynamics/vehicle/raycaster.rs:95-109`.
            if normal.z > FLOOR_SNAP_NORMAL_Z && point.z.abs() < FLOOR_SNAP_POINT_Z {
                let src = sources[i];
                let dst = targets[i];
                let delta = dst - src;
                let denom = -delta.z;
                let numer = src.z;
                if f32::EPSILON < denom && f32::EPSILON < numer && numer <= denom {
                    let fraction = numer / denom;
                    if (0.0..1.0).contains(&fraction) {
                        let s = 1.0 - fraction;
                        point = s * src + fraction * dst;
                    }
                }
            }
            out[i] = Some(WheelRayHit { point, normal });
        }
        Some(out)
    }
}

/// Returns `(world_min, world_max, ident_min, ident_max)` matching RocketSim `StaticPlaneShape::new`.
#[inline]
fn plane_ray_aabbs(plane: FlatPlane) -> (Vec3A, Vec3A, Vec3A, Vec3A) {
    let origin = plane.origin_bt();
    let off = PLANE_AABB_OFFSET_BT;
    match plane {
        FlatPlane::Floor => (
            Vec3A::MIN,
            Vec3A::new(f32::MAX, f32::MAX, off),
            Vec3A::MIN,
            Vec3A::new(f32::MAX, f32::MAX, off),
        ),
        FlatPlane::Ceiling => (
            Vec3A::new(f32::MIN, f32::MIN, origin.z - off),
            Vec3A::MAX,
            Vec3A::new(f32::MIN, f32::MIN, -off),
            Vec3A::MAX,
        ),
        FlatPlane::LeftWall => (
            Vec3A::MIN,
            Vec3A::new(origin.x + off, f32::MAX, f32::MAX),
            Vec3A::MIN,
            Vec3A::new(off, f32::MAX, f32::MAX),
        ),
        FlatPlane::RightWall => (
            Vec3A::new(origin.x - off, f32::MIN, f32::MIN),
            Vec3A::MAX,
            Vec3A::new(-off, f32::MIN, f32::MIN),
            Vec3A::MAX,
        ),
    }
}

#[inline]
fn test_static_planes(
    min_hit_dist_sq: f32,
    sources: &[Vec3A; 4],
    targets: &[Vec3A; 4],
    union_min: Vec3A,
    union_max: Vec3A,
    tracker: &mut QuadHitTracker,
) {
    let slab_limit = Vec3A::splat(PLANE_OFFSET_SLAB_MAX_COORD_BT);
    let eps = Vec4::splat(f32::EPSILON);

    // Note: bounded `soccar_goal_floors()` planes have `contact_half_extents.is_some()` and are
    // skipped unconditionally by `StaticPlaneShape::perform_quad_raycast`.
    for (plane_idx, plane) in FlatPlane::ALL.into_iter().enumerate() {
        let (w_min, w_max, ident_min, ident_max) = plane_ray_aabbs(plane);
        if !aabb_intersects(union_min, union_max, w_min, w_max) {
            continue;
        }
        let origin = plane.origin_bt();
        let (src_l, dst_l, loc_min, loc_max) = if plane.is_identity_transform() {
            (*sources, *targets, union_min, union_max)
        } else {
            (
                [
                    sources[0] - origin,
                    sources[1] - origin,
                    sources[2] - origin,
                    sources[3] - origin,
                ],
                [
                    targets[0] - origin,
                    targets[1] - origin,
                    targets[2] - origin,
                    targets[3] - origin,
                ],
                union_min - origin,
                union_max - origin,
            )
        };
        if !aabb_intersects(loc_min, loc_max, ident_min, ident_max) {
            continue;
        }

        let sx = Vec4::new(src_l[0].x, src_l[1].x, src_l[2].x, src_l[3].x);
        let sy = Vec4::new(src_l[0].y, src_l[1].y, src_l[2].y, src_l[3].y);
        let sz = Vec4::new(src_l[0].z, src_l[1].z, src_l[2].z, src_l[3].z);
        let tx = Vec4::new(dst_l[0].x, dst_l[1].x, dst_l[2].x, dst_l[3].x);
        let ty = Vec4::new(dst_l[0].y, dst_l[1].y, dst_l[2].y, dst_l[3].y);
        let tz = Vec4::new(dst_l[0].z, dst_l[1].z, dst_l[2].z, dst_l[3].z);
        let dx = tx - sx;
        let dy = ty - sy;
        let dz = tz - sz;

        // `RightWall` has a tilted `ray_normal != plane_normal`, so RocketSim always runs the raw
        // `Vec4::ONE / delta` slab test (`StaticPlaneShape::offset_hit_implies_slab_hit`).
        let skip_slab = plane != FlatPlane::RightWall
            && (loc_min.cmpge(-slab_limit) & loc_max.cmple(slab_limit)).all();
        let (ray_mask, t_enter) = if skip_slab {
            (0b1111u8, [f32::NEG_INFINITY; 4])
        } else {
            let (mask, enter) = intersect_quad_ray_aabb_with_enter(
                &[sx, sy, sz],
                &[Vec4::ONE / dx, Vec4::ONE / dy, Vec4::ONE / dz],
                ident_min,
                ident_max,
            );
            (mask, enter.to_array())
        };
        if ray_mask == 0 {
            continue;
        }

        let normal = plane.ray_normal();
        let nx = Vec4::splat(normal.x);
        let ny = Vec4::splat(normal.y);
        let nz = Vec4::splat(normal.z);
        // Exact Y, X, Z dot-product order from `static_plane_shape::plane_offset_terms`.
        let numer = (sy * ny + sx * nx) + sz * nz;
        let denom = -((dy * ny + dx * nx) + dz * nz);
        let valid = denom.cmpgt(eps) & numer.cmpgt(eps) & numer.cmple(denom);
        let hit_mask = ray_mask & valid.bitmask() as u8;
        if hit_mask == 0 {
            continue;
        }
        let hit_fracs = (numer / denom).to_array();
        let hit_normal_world = Mat3A::IDENTITY * normal;
        let prim_id = plane_idx as u32;
        for i in 0..4 {
            if (hit_mask & (1 << i)) == 0 {
                continue;
            }
            let rt = hit_fracs[i];
            if rt >= 1.0 || rt.is_nan() {
                continue;
            }
            let s = 1.0 - rt;
            let candidate = s * sources[i] + rt * targets[i];
            if min_hit_dist_sq > 0.0 && (candidate - sources[i]).length_squared() < min_hit_dist_sq
            {
                continue;
            }
            tracker.record(
                i,
                HitCandidate {
                    frac: rt,
                    point: candidate,
                    normal: hit_normal_world,
                    prim_id,
                    t_enter: t_enter[i],
                    aabb_uncertain: false,
                },
            );
        }
    }
}

/// Tests whether an unnormalized axis in OBB-local coordinates strictly separates `[-h_pad, +h_pad]`
/// from triangle `(a, b, c)` by at least `sqrt(eps_sq)` in Euclidean distance.
#[inline(always)]
fn sat_axis_separates(
    axis: Vec3A,
    a: Vec3A,
    b: Vec3A,
    c: Vec3A,
    h_pad: Vec3A,
    eps_sq: f32,
) -> bool {
    let len_sq = axis.length_squared();
    if len_sq <= 1.0e-12 || !len_sq.is_finite() {
        return false;
    }
    let r = axis.abs().dot(h_pad);
    let pa = axis.dot(a);
    let pb = axis.dot(b);
    let pc = axis.dot(c);
    if !(r.is_finite() && pa.is_finite() && pb.is_finite() && pc.is_finite()) {
        return false;
    }
    let t_min = pa.min(pb).min(pc);
    let t_max = pa.max(pb).max(pc);
    let gap = t_min.max(-t_max) - r;
    gap > 0.0 && gap.is_finite() && gap * gap > eps_sq * len_sq
}

/// Strictly conservative 13-axis SAT test between padded OBB `(center_local, rot_mat, h_pad)` and
/// triangle `(v0, v1, v2)` in component-local Bullet coordinates.
///
/// Since `OBB(h) ⊕ Sphere(r) ⊆ OBB(h + (r, r, r))` (as `‖u‖_∞ <= ‖u‖_2`), returning `true` proves
/// `dist(OBB(full_half), tri) > contact_breaking_threshold + CHASSIS_EPS_BT`, so Bullet's GJK/EPA
/// narrowphase cannot emit any contact point (`depth <= contact_breaking_threshold`).
#[inline]
fn obb_separated_from_tri_local(
    center_local: Vec3A,
    rot_mat: Mat3A,
    h_pad: Vec3A,
    v0: Vec3A,
    v1: Vec3A,
    v2: Vec3A,
    tri_normal: Vec3A,
) -> bool {
    let a = rot_mat.transpose_mul_vec3a(v0 - center_local);
    let b = rot_mat.transpose_mul_vec3a(v1 - center_local);
    let c = rot_mat.transpose_mul_vec3a(v2 - center_local);
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return false;
    }
    let max_coord = a.abs().max(b.abs()).max(c.abs()).max_element();
    let eps = 5.0e-4 + 1.0e-5 * max_coord;
    let eps_sq = eps * eps;
    if !eps_sq.is_finite() {
        return false;
    }

    // 1..=3: OBB face axes (X, Y, Z in OBB-local frame).
    let tri_min = a.min(b).min(c);
    let tri_max = a.max(b).max(c);
    let h_eps = h_pad + Vec3A::splat(eps);
    if (tri_min.cmpgt(h_eps) | tri_max.cmplt(-h_eps)).any() {
        return true;
    }

    // 4: Triangle face normal (project all 3 vertices for thin-triangle robustness).
    let n_local = rot_mat.transpose_mul_vec3a(tri_normal);
    if sat_axis_separates(n_local, a, b, c, h_pad, eps_sq) {
        return true;
    }

    // 5..=13: 9 cross products of triangle edges with OBB axes (X, Y, Z).
    let edges = [b - a, c - b, a - c];
    for e in edges {
        if sat_axis_separates(Vec3A::new(0.0, e.z, -e.y), a, b, c, h_pad, eps_sq)
            || sat_axis_separates(Vec3A::new(-e.z, 0.0, e.x), a, b, c, h_pad, eps_sq)
            || sat_axis_separates(Vec3A::new(e.y, -e.x, 0.0), a, b, c, h_pad, eps_sq)
        {
            return true;
        }
    }

    false
}

/// Compact CSR 3D uniform spatial grid indexing all static Soccar triangle meshes in Bullet units.
pub(crate) struct SoccarStaticWorld {
    meshes: Box<[MeshComponent]>,
    tri_bounds: Box<[TriBounds]>,
    tris: Box<[StaticTri]>,
    grid_min: Vec3A,
    grid_max: Vec3A,
    dims: [usize; 3],
    cell_offsets: Box<[u32]>,
    cell_tris: Box<[u16]>,
}

impl SoccarStaticWorld {
    /// Builds the spatial grid from RocketSim's loaded Soccar `.cmf` files.
    /// Returns `None` if counts overflow, vertices/normals are non-finite, or leaf bounds do not
    /// conservatively enclose their triangles.
    fn build(mesh_files: &[CollisionMeshFile]) -> Option<Self> {
        if mesh_files.is_empty() || mesh_files.len() > MAX_MESH_COMPONENTS {
            return None;
        }

        let total_tris_est: usize = mesh_files.iter().map(|m| m.get_indices().len() / 3).sum();
        if total_tris_est == 0 || total_tris_est > usize::from(u16::MAX) {
            return None;
        }

        let mut meshes = Vec::with_capacity(mesh_files.len());
        let mut tri_bounds = Vec::with_capacity(total_tris_est);
        let mut tris = Vec::with_capacity(total_tris_est);
        let mut tri_grid_aabbs = Vec::with_capacity(total_tris_est);

        let mut global_min = Vec3A::splat(f32::INFINITY);
        let mut global_max = Vec3A::splat(f32::NEG_INFINITY);
        let leaf_slack = Vec3A::splat(LOCAL_AABB_SLACK_BT);
        let grid_pad = Vec3A::splat(GRID_TRI_PAD_BT);

        for (mesh_idx, mesh_file) in mesh_files.iter().enumerate() {
            let translation = mesh_file.component_translation();
            if !translation.is_finite() {
                return None;
            }
            let is_identity = translation == Vec3A::ZERO;
            let owned_local: Vec<Vec3A>;
            let verts: &[Vec3A] = if let Some(frame) = mesh_file.local_frame() {
                &frame.vertices
            } else if is_identity {
                mesh_file.get_vertices()
            } else {
                owned_local = mesh_file
                    .get_vertices()
                    .iter()
                    .map(|&v| v - translation)
                    .collect();
                &owned_local
            };
            let indices = mesh_file.get_indices();
            if indices.is_empty() || !indices.len().is_multiple_of(3) {
                return None;
            }

            // Compute exact component-local AABB matching `TriangleMeshShape::calc_local_aabb`.
            let mut local_min = Vec3A::splat(f32::INFINITY);
            let mut local_max = Vec3A::splat(f32::NEG_INFINITY);
            for &vi in indices {
                let v = *verts.get(vi)?;
                if !v.is_finite() {
                    return None;
                }
                local_min = local_min.min(v);
                local_max = local_max.max(v);
            }
            let local_half = 0.5 * (local_max - local_min);
            let local_center = 0.5 * (local_max + local_min);
            let ident_min = local_center - local_half;
            let ident_max = local_center + local_half;
            let body_aabb_min = ident_min + translation;
            let body_aabb_max = ident_max + translation;

            let quant = BvhQuantization::new(local_min, local_max);
            if !(quant.min.is_finite() && quant.max.is_finite() && quant.scale.is_finite()) {
                return None;
            }

            let mut tree_aabb_min = Vec3A::splat(f32::INFINITY);
            let mut tree_aabb_max = Vec3A::splat(f32::NEG_INFINITY);

            for chunk in indices.as_chunks::<3>().0 {
                let v0 = verts[chunk[0]];
                let v1 = verts[chunk[1]];
                let v2 = verts[chunk[2]];
                let normal = triangle_normal(v0, v1, v2);
                let face = (v1 - v0).cross(v2 - v0);
                let edge_tolerance = EDGE_TOLERANCE * face.length_squared();
                let dist = v0.dot(face);
                if !(normal.is_finite()
                    && face.is_finite()
                    && edge_tolerance.is_finite()
                    && dist.is_finite())
                {
                    return None;
                }

                let tri_min = v0.min(v1).min(v2);
                let tri_max = v0.max(v1).max(v2);
                let (upd_min, upd_max) = update_triangle_aabb(v0, v1, v2);
                let (leaf_min, leaf_max) = quant.quantize_aabb(upd_min, upd_max);
                if !(leaf_min.is_finite() && leaf_max.is_finite()) {
                    return None;
                }
                if !((leaf_min - leaf_slack).cmple(tri_min).all()
                    && (leaf_max + leaf_slack).cmpge(tri_max).all())
                {
                    return None;
                }

                tree_aabb_min = tree_aabb_min.min(leaf_min);
                tree_aabb_max = tree_aabb_max.max(leaf_max);

                let w_min = leaf_min.min(tri_min) + translation - grid_pad;
                let w_max = leaf_max.max(tri_max) + translation + grid_pad;
                global_min = global_min.min(w_min);
                global_max = global_max.max(w_max);

                tri_bounds.push(TriBounds {
                    leaf_min: leaf_min.to_array(),
                    leaf_max: leaf_max.to_array(),
                    mesh_idx: mesh_idx as u32,
                });
                tris.push(StaticTri {
                    v0: v0.to_array(),
                    v1: v1.to_array(),
                    v2: v2.to_array(),
                    normal: normal.to_array(),
                    face: face.to_array(),
                    dist,
                    edge_tolerance,
                });
                tri_grid_aabbs.push((w_min, w_max));
            }

            meshes.push(MeshComponent {
                translation,
                is_identity,
                body_aabb_min,
                body_aabb_max,
                tree_aabb_min,
                tree_aabb_max,
            });
        }

        if tris.len() > usize::from(u16::MAX) || !(global_min.is_finite() && global_max.is_finite())
        {
            return None;
        }

        let grid_min = global_min.floor() - Vec3A::ONE;
        let raw_max = global_max.ceil() + Vec3A::ONE;
        let span = raw_max - grid_min;
        let dims = [
            ((span.x / CELL_SIZE_BT).ceil().max(1.0)) as usize,
            ((span.y / CELL_SIZE_BT).ceil().max(1.0)) as usize,
            ((span.z / CELL_SIZE_BT).ceil().max(1.0)) as usize,
        ];
        let grid_max = Vec3A::new(
            grid_min.x + dims[0] as f32 * CELL_SIZE_BT,
            grid_min.y + dims[1] as f32 * CELL_SIZE_BT,
            grid_min.z + dims[2] as f32 * CELL_SIZE_BT,
        );
        let num_cells = dims[0].checked_mul(dims[1])?.checked_mul(dims[2])?;
        if num_cells == 0 || num_cells > (1 << 20) {
            return None;
        }

        let cell_index =
            |cx: usize, cy: usize, cz: usize| -> usize { (cx * dims[1] + cy) * dims[2] + cz };
        let coord_to_cell = |v: f32, lo: f32, dim: usize| -> usize {
            ((v - lo) * INV_CELL_SIZE_BT)
                .floor()
                .clamp(0.0, (dim - 1) as f32) as usize
        };

        // Pass 1: count triangle references per cell.
        let mut counts = vec![0u32; num_cells];
        for &(w_min, w_max) in &tri_grid_aabbs {
            let x0 = coord_to_cell(w_min.x, grid_min.x, dims[0]);
            let x1 = coord_to_cell(w_max.x, grid_min.x, dims[0]);
            let y0 = coord_to_cell(w_min.y, grid_min.y, dims[1]);
            let y1 = coord_to_cell(w_max.y, grid_min.y, dims[1]);
            let z0 = coord_to_cell(w_min.z, grid_min.z, dims[2]);
            let z1 = coord_to_cell(w_max.z, grid_min.z, dims[2]);
            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    let row = (cx * dims[1] + cy) * dims[2];
                    for cz in z0..=z1 {
                        counts[row + cz] = counts[row + cz].checked_add(1)?;
                    }
                }
            }
        }

        // Prefix sum into CSR `cell_offsets`.
        let mut cell_offsets = vec![0u32; num_cells + 1];
        let mut total_refs = 0u32;
        for i in 0..num_cells {
            cell_offsets[i] = total_refs;
            total_refs = total_refs.checked_add(counts[i])?;
        }
        cell_offsets[num_cells] = total_refs;

        // Pass 2: scatter triangle indices into contiguous `cell_tris`.
        let mut cursor = cell_offsets[..num_cells].to_vec();
        let mut cell_tris = vec![0u16; total_refs as usize];
        for (tri_idx, &(w_min, w_max)) in tri_grid_aabbs.iter().enumerate() {
            let tid = tri_idx as u16;
            let x0 = coord_to_cell(w_min.x, grid_min.x, dims[0]);
            let x1 = coord_to_cell(w_max.x, grid_min.x, dims[0]);
            let y0 = coord_to_cell(w_min.y, grid_min.y, dims[1]);
            let y1 = coord_to_cell(w_max.y, grid_min.y, dims[1]);
            let z0 = coord_to_cell(w_min.z, grid_min.z, dims[2]);
            let z1 = coord_to_cell(w_max.z, grid_min.z, dims[2]);
            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        let cid = cell_index(cx, cy, cz);
                        let slot = cursor[cid] as usize;
                        cell_tris[slot] = tid;
                        cursor[cid] += 1;
                    }
                }
            }
        }

        Some(Self {
            meshes: meshes.into_boxed_slice(),
            tri_bounds: tri_bounds.into_boxed_slice(),
            tris: tris.into_boxed_slice(),
            grid_min,
            grid_max,
            dims,
            cell_offsets: cell_offsets.into_boxed_slice(),
            cell_tris: cell_tris.into_boxed_slice(),
        })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn tri_count(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn grid_dims(&self) -> [usize; 3] {
        self.dims
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cell_ref_count(&self) -> usize {
        self.cell_tris.len()
    }

    /// Maps a world-space Bullet AABB to inclusive `[x0..=x1, y0..=y1, z0..=z1]` cell ranges.
    /// Returns `None` when completely outside the grid.
    #[inline]
    fn cell_range(&self, q_min: Vec3A, q_max: Vec3A) -> Option<([usize; 3], [usize; 3])> {
        if !aabb_intersects(q_min, q_max, self.grid_min, self.grid_max) {
            return None;
        }
        let lo_f = ((q_min - self.grid_min) * INV_CELL_SIZE_BT).floor();
        let hi_f = ((q_max - self.grid_min) * INV_CELL_SIZE_BT).floor();
        let lo = [
            lo_f.x.clamp(0.0, (self.dims[0] - 1) as f32) as usize,
            lo_f.y.clamp(0.0, (self.dims[1] - 1) as f32) as usize,
            lo_f.z.clamp(0.0, (self.dims[2] - 1) as f32) as usize,
        ];
        let hi = [
            hi_f.x.clamp(0.0, (self.dims[0] - 1) as f32) as usize,
            hi_f.y.clamp(0.0, (self.dims[1] - 1) as f32) as usize,
            hi_f.z.clamp(0.0, (self.dims[2] - 1) as f32) as usize,
        ];
        Some((lo, hi))
    }

    /// Casts 4 wheel rays against all 4 Soccar infinite static planes and all 16 Soccar collision
    /// meshes using RocketSim 0.4.0's exact IEEE `f32` intersection math and flat-floor snap.
    ///
    /// Returns `None` (requesting a clean Bullet fallback) on non-finite inputs, oversized query
    /// bounds (`> MAX_QUERY_CELLS`), ambiguous equal-fraction ties with differing normal/point bits,
    /// or potential BVH slab-order pruning ambiguities.
    #[must_use]
    pub(crate) fn cast_wheel_rays(
        &self,
        min_hit_dist_sq: f32,
        sources: &[Vec3A; 4],
        targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]> {
        if !min_hit_dist_sq.is_finite() {
            return None;
        }
        for i in 0..4 {
            if !(sources[i].is_finite() && targets[i].is_finite()) {
                return None;
            }
        }

        let mut union_min = sources[0].min(targets[0]);
        let mut union_max = sources[0].max(targets[0]);
        for i in 1..4 {
            union_min = union_min.min(sources[i].min(targets[i]));
            union_max = union_max.max(sources[i].max(targets[i]));
        }

        let mut tracker = QuadHitTracker::new();
        test_static_planes(
            min_hit_dist_sq,
            sources,
            targets,
            union_min,
            union_max,
            &mut tracker,
        );

        // Exact broadphase body AABB + BVH root AABB gate per mesh component.
        let mut active_mesh_mask = 0u32;
        for (m_idx, mesh) in self.meshes.iter().enumerate() {
            if !aabb_intersects(union_min, union_max, mesh.body_aabb_min, mesh.body_aabb_max) {
                continue;
            }
            let (loc_min, loc_max) = if mesh.is_identity {
                (union_min, union_max)
            } else {
                (union_min - mesh.translation, union_max - mesh.translation)
            };
            if aabb_intersects(loc_min, loc_max, mesh.tree_aabb_min, mesh.tree_aabb_max) {
                active_mesh_mask |= 1u32 << m_idx;
            }
        }

        if active_mesh_mask != 0
            && let Some((lo, hi)) = self.cell_range(union_min, union_max)
        {
            let nx = hi[0] - lo[0] + 1;
            let ny = hi[1] - lo[1] + 1;
            let nz = hi[2] - lo[2] + 1;
            if nx * ny * nz > MAX_QUERY_CELLS {
                return None;
            }

            let identity_packet = LocalRayPacket::new(*sources, *targets, union_min, union_max);
            let mut cached_mesh_idx = usize::MAX;
            let mut cached_packet = identity_packet;
            let dim_y = self.dims[1];
            let dim_z = self.dims[2];

            for cx in lo[0]..=hi[0] {
                for cy in lo[1]..=hi[1] {
                    let row = (cx * dim_y + cy) * dim_z;
                    for cz in lo[2]..=hi[2] {
                        let cid = row + cz;
                        let start = self.cell_offsets[cid] as usize;
                        let end = self.cell_offsets[cid + 1] as usize;
                        if start == end {
                            continue;
                        }
                        for &tri_id_u16 in &self.cell_tris[start..end] {
                            let tri_idx = usize::from(tri_id_u16);
                            let bounds = &self.tri_bounds[tri_idx];
                            let mesh_idx = bounds.mesh_idx as usize;
                            if (active_mesh_mask & (1u32 << mesh_idx)) == 0 {
                                continue;
                            }
                            let mesh = &self.meshes[mesh_idx];
                            let packet = if mesh.is_identity {
                                &identity_packet
                            } else {
                                if cached_mesh_idx != mesh_idx {
                                    let t = mesh.translation;
                                    cached_packet = LocalRayPacket::new(
                                        [
                                            sources[0] - t,
                                            sources[1] - t,
                                            sources[2] - t,
                                            sources[3] - t,
                                        ],
                                        [
                                            targets[0] - t,
                                            targets[1] - t,
                                            targets[2] - t,
                                            targets[3] - t,
                                        ],
                                        union_min - t,
                                        union_max - t,
                                    );
                                    cached_mesh_idx = mesh_idx;
                                }
                                &cached_packet
                            };

                            let leaf_min = Vec3A::from_array(bounds.leaf_min);
                            let leaf_max = Vec3A::from_array(bounds.leaf_max);
                            let (mut mask, t_enter_vec) = intersect_quad_ray_aabb_with_enter(
                                &packet.origins,
                                &packet.inv_dirs,
                                leaf_min,
                                leaf_max,
                            );
                            if mask == 0 {
                                continue;
                            }

                            let aabb_uncertain = !aabb_intersects(
                                packet.union_min,
                                packet.union_max,
                                leaf_min,
                                leaf_max,
                            );
                            let t_enter_arr = t_enter_vec.to_array();
                            let tri = &self.tris[tri_idx];
                            let face = Vec3A::from_array(tri.face);
                            let v0 = Vec3A::from_array(tri.v0);
                            let v1 = Vec3A::from_array(tri.v1);
                            let v2 = Vec3A::from_array(tri.v2);
                            let tri_normal = Vec3A::from_array(tri.normal);
                            let prim_id = 4 + tri_idx as u32;

                            while mask != 0 {
                                let i = mask.trailing_zeros() as usize;
                                mask &= mask - 1;

                                let from_l = packet.from[i];
                                let to_l = packet.to[i];
                                let dist_a = face.dot(from_l) - tri.dist;
                                let dist_b = face.dot(to_l) - tri.dist;
                                let prod = dist_a * dist_b;
                                if prod >= 0.0 || prod.is_nan() {
                                    continue;
                                }

                                let proj_length = dist_a - dist_b;
                                let distance = dist_a / proj_length;
                                if distance >= 1.0 || distance.is_nan() {
                                    continue;
                                }
                                if distance > tracker.best_frac[i]
                                    && distance >= tracker.best_t_enter[i]
                                {
                                    continue;
                                }

                                // Exact inside test from `quad_ray_callbacks::process_triangle`.
                                let s = 1.0 - distance;
                                let point = s * from_l + distance * to_l;
                                if !point.is_finite() {
                                    return None;
                                }
                                let v0p = v0 - point;
                                let v1p = v1 - point;
                                let cp0_dot = v0p.cross(v1p).dot(face);
                                if cp0_dot.is_nan() {
                                    return None;
                                }
                                if cp0_dot < tri.edge_tolerance {
                                    continue;
                                }

                                let v2p = v2 - point;
                                let cp1_dot = v1p.cross(v2p).dot(face);
                                if cp1_dot.is_nan() {
                                    return None;
                                }
                                if cp1_dot < tri.edge_tolerance {
                                    continue;
                                }

                                let cp2_dot = v2p.cross(v0p).dot(face);
                                if cp2_dot.is_nan() {
                                    return None;
                                }
                                if cp2_dot < tri.edge_tolerance {
                                    continue;
                                }

                                let candidate = s * sources[i] + distance * targets[i];
                                if min_hit_dist_sq > 0.0
                                    && (candidate - sources[i]).length_squared() < min_hit_dist_sq
                                {
                                    continue;
                                }

                                // Multiply by `Mat3A::IDENTITY` to match RocketSim
                                // `quad_ray_callbacks.rs:220` signed-zero semantics bit-for-bit.
                                let raw_normal = if dist_a <= 0.0 {
                                    -tri_normal
                                } else {
                                    tri_normal
                                };
                                let hit_normal_world = Mat3A::IDENTITY * raw_normal;

                                tracker.record(
                                    i,
                                    HitCandidate {
                                        frac: distance,
                                        point: candidate,
                                        normal: hit_normal_world,
                                        prim_id,
                                        t_enter: t_enter_arr[i],
                                        aabb_uncertain,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }

        tracker.finish(sources, targets)
    }

    /// Strictly conservative chassis-clearance test against all 4 infinite static planes, both
    /// bounded `soccar_goal_floors()` planes, and all 8,020 Soccar mesh triangles.
    ///
    /// Returning `true` guarantees RocketSim's discrete narrowphase produces ZERO contact points
    /// (and thus ZERO persistent manifolds or world-contact callbacks) at `(pos_bt, rot_mat)`.
    #[must_use]
    pub(crate) fn chassis_clears_world(
        &self,
        pos_bt: Vec3A,
        rot_mat: Mat3A,
        cfg: &FastPlaneConfig,
    ) -> bool {
        if !(cfg.is_valid_mesh_config() && pos_bt.is_finite() && is_orthonormal_basis(rot_mat)) {
            return false;
        }

        // Clearing infinite `Floor` (`z = 0`, `Vec3A::Z`, identity contact frame) strictly implies
        // clearing both bounded `soccar_goal_floors()` planes (`y = ±5584 UU, z = 0`).
        for plane in FlatPlane::ALL {
            if !chassis_clears_plane(pos_bt, rot_mat, cfg, plane) {
                return false;
            }
        }

        let child_translation = pos_bt + rot_mat * cfg.hitbox_offset_bt();
        let h_pad = cfg.hitbox_support_half_bt()
            + Vec3A::splat(cfg.contact_breaking_threshold() + CHASSIS_EPS_BT);
        let slack = Vec3A::splat(LOCAL_AABB_SLACK_BT);
        let ext_world = rot_mat.abs() * h_pad + slack;
        let box_w_min = child_translation - ext_world;
        let box_w_max = child_translation + ext_world;
        if !(box_w_min.is_finite() && box_w_max.is_finite()) {
            return false;
        }

        let mut active_mesh_mask = 0u32;
        for (m_idx, mesh) in self.meshes.iter().enumerate() {
            let m_min = mesh.tree_aabb_min + mesh.translation - slack;
            let m_max = mesh.tree_aabb_max + mesh.translation + slack;
            if aabb_intersects(box_w_min, box_w_max, m_min, m_max) {
                active_mesh_mask |= 1u32 << m_idx;
            }
        }
        if active_mesh_mask == 0 {
            return true;
        }

        let Some((lo, hi)) = self.cell_range(box_w_min, box_w_max) else {
            return true;
        };
        let nx = hi[0] - lo[0] + 1;
        let ny = hi[1] - lo[1] + 1;
        let nz = hi[2] - lo[2] + 1;
        if nx * ny * nz > MAX_QUERY_CELLS {
            return false;
        }

        let dim_y = self.dims[1];
        let dim_z = self.dims[2];
        for cx in lo[0]..=hi[0] {
            for cy in lo[1]..=hi[1] {
                let row = (cx * dim_y + cy) * dim_z;
                for cz in lo[2]..=hi[2] {
                    let cid = row + cz;
                    let start = self.cell_offsets[cid] as usize;
                    let end = self.cell_offsets[cid + 1] as usize;
                    if start == end {
                        continue;
                    }
                    for &tri_id_u16 in &self.cell_tris[start..end] {
                        let tri_idx = usize::from(tri_id_u16);
                        let bounds = &self.tri_bounds[tri_idx];
                        let mesh_idx = bounds.mesh_idx as usize;
                        if (active_mesh_mask & (1u32 << mesh_idx)) == 0 {
                            continue;
                        }
                        let mesh = &self.meshes[mesh_idx];
                        let center_local = if mesh.is_identity {
                            child_translation
                        } else {
                            child_translation - mesh.translation
                        };
                        let leaf_min = Vec3A::from_array(bounds.leaf_min);
                        let leaf_max = Vec3A::from_array(bounds.leaf_max);
                        if !aabb_intersects(
                            center_local - ext_world,
                            center_local + ext_world,
                            leaf_min,
                            leaf_max,
                        ) {
                            continue;
                        }

                        let tri = &self.tris[tri_idx];
                        if !obb_separated_from_tri_local(
                            center_local,
                            rot_mat,
                            h_pad,
                            Vec3A::from_array(tri.v0),
                            Vec3A::from_array(tri.v1),
                            Vec3A::from_array(tri.v2),
                            Vec3A::from_array(tri.normal),
                        ) {
                            return false;
                        }
                    }
                }
            }
        }

        true
    }
}

/// Compact 52-byte storage for `[Option<Vec3A>; 4]` (avoiding 128-byte `Option<Vec3A>` alignment
/// padding so per-tick snapshots clone quickly).
#[derive(Clone, Copy)]
struct CompactWheelNormals {
    normals: [[f32; 3]; 4],
    mask: u8,
}

impl CompactWheelNormals {
    #[inline]
    fn from_hits(hits: &[Option<WheelRayHit>; 4]) -> (Self, u8) {
        let mut normals = [[0.0f32; 3]; 4];
        let mut mask = 0u8;
        let mut count = 0u8;
        for i in 0..4 {
            if let Some(hit) = hits[i] {
                normals[i] = hit.normal.to_array();
                mask |= 1 << i;
                count += 1;
            }
        }
        (Self { normals, mask }, count)
    }

    #[inline]
    fn sum_in_order(&self) -> Vec3A {
        let mut sum = Vec3A::ZERO;
        for i in 0..4 {
            if (self.mask & (1 << i)) != 0 {
                sum += Vec3A::from_array(self.normals[i]);
            }
        }
        sum
    }

    #[inline]
    fn to_options(self) -> [Option<Vec3A>; 4] {
        from_fn(|i| ((self.mask & (1 << i)) != 0).then(|| Vec3A::from_array(self.normals[i])))
    }
}

struct MeshSurface<'a> {
    world: &'a SoccarStaticWorld,
    prev_normals: &'a mut CompactWheelNormals,
    interior_plane: Option<FlatPlane>,
}

impl WheelSurface for MeshSurface<'_> {
    #[inline]
    fn check_start_pose(&mut self, pos_bt: Vec3A, rot_mat: Mat3A, cfg: &FastPlaneConfig) -> bool {
        if !(cfg.is_valid_mesh_config() && pos_bt.is_finite()) {
            return false;
        }
        let pos_uu = pos_bt * BT_TO_UU;
        if !pos_uu.is_finite() || pos_uu.y.abs() > MAX_ARENA_Y_UU {
            return false;
        }
        if cfg.within_plane_margin()
            && let Some(plane) = select_plane_for_pos(pos_uu)
        {
            self.interior_plane = Some(plane);
            return chassis_clears_plane(pos_bt, rot_mat, cfg, plane);
        }
        self.interior_plane = None;
        self.world.chassis_clears_world(pos_bt, rot_mat, cfg)
    }

    #[inline(always)]
    fn sum_prior_normals(&self, _world_wheels_prev: u8) -> Vec3A {
        self.prev_normals.sum_in_order()
    }

    #[inline]
    fn cast_wheel_rays(
        &self,
        _pos_bt: Vec3A,
        cfg: &FastPlaneConfig,
        sources: &[Vec3A; 4],
        targets: &[Vec3A; 4],
    ) -> Option<[Option<WheelRayHit>; 4]> {
        if let Some(plane) = self.interior_plane {
            let normal = plane.ray_normal();
            return Some(
                cast_wheel_rays_plane(plane, cfg.min_hit_dist_sq(), sources, targets)
                    .map(|opt| opt.map(|point| WheelRayHit { point, normal })),
            );
        }
        self.world
            .cast_wheel_rays(cfg.min_hit_dist_sq(), sources, targets)
    }

    #[inline(always)]
    fn record_hits(&mut self, hits: &[Option<WheelRayHit>; 4]) {
        let (next, _) = CompactWheelNormals::from_hits(hits);
        *self.prev_normals = next;
    }

    #[inline(always)]
    fn check_end_pose(&self, pos_uu: Vec3A, vel_uu: Vec3A, ang_vel: Vec3A) -> bool {
        pos_uu.is_finite() && vel_uu.is_finite() && ang_vel.is_finite()
    }
}

/// Compact per-tick dynamic vehicle state for full-arena Soccar stepping (planes + all 16 meshes).
#[derive(Clone, Copy)]
pub(crate) struct FastMeshCar {
    dyn_state: FastCarDynamics,
    prev_normals: CompactWheelNormals,
    pub(crate) state: CarState,
}

impl FastMeshCar {
    /// Returns `true` when `state` satisfies all preconditions for full-arena mesh stepping:
    /// not demoed, no prior world-chassis contact normal, and finite core/tuning physics fields.
    #[inline]
    #[must_use]
    pub(crate) fn can_start(state: &CarState) -> bool {
        FastPlaneCar::can_start(state)
            && state.boost.is_finite()
            && state.handbrake_val.is_finite()
            && state.flip_time.is_finite()
            && state.air_time.is_finite()
            && state.air_time_since_jump.is_finite()
            && state.flip_rel_torque.is_finite()
            && state.supersonic_grace_timer.is_finite()
            && state.time_since_boosted.is_finite()
            && state.boosting_time.is_finite()
            && state.auto_flip_timer.is_finite()
            && state.auto_flip_torque_scale.is_finite()
            && state.bump_cooldown_timer.is_finite()
    }

    /// Initializes a `FastMeshCar` identically to `clear_persistent_manifolds` +
    /// `reset_car_transient_contacts(0)` + `seed_car_state(0, state)` +
    /// `refresh_car_sticky_gate(0)` in RocketSim 0.4.0.
    ///
    /// Returns `None` if `can_start(&state)` or `cfg.is_valid_mesh_config()` is `false`, or if the
    /// initial wheel raycast encounters an ambiguous tie or non-finite ray.
    #[inline]
    #[must_use]
    pub(crate) fn new_refreshed(
        mut state: CarState,
        cfg: &FastPlaneConfig,
        world: &SoccarStaticWorld,
    ) -> Option<Self> {
        if !Self::can_start(&state) || !cfg.is_valid_mesh_config() {
            return None;
        }
        let (mut dyn_state, sources, targets) = FastCarDynamics::init_from_state(&mut state, cfg);
        let hits = if cfg.within_plane_margin()
            && let Some(plane) = select_plane_for_pos(state.phys.pos)
        {
            let normal = plane.ray_normal();
            cast_wheel_rays_plane(plane, cfg.min_hit_dist_sq(), &sources, &targets)
                .map(|opt| opt.map(|point| WheelRayHit { point, normal }))
        } else {
            world.cast_wheel_rays(cfg.min_hit_dist_sq(), &sources, &targets)?
        };
        let (prev_normals, count) = CompactWheelNormals::from_hits(&hits);
        dyn_state.sticky_gate_prev = count > 0;
        dyn_state.world_wheels_prev = count;

        Some(Self {
            dyn_state,
            prev_normals,
            state,
        })
    }

    /// Seamlessly promotes an active [`FastPlaneCar`] to a [`FastMeshCar`] with bit-identical
    /// sticky-force normal sum and world-wheel count (e.g. when approaching a curved ramp).
    #[inline]
    #[must_use]
    pub(crate) fn new_from_plane(plane_car: FastPlaneCar) -> Self {
        let (plane, dyn_state, state) = plane_car.into_parts();
        let normal = plane.ray_normal().to_array();
        let count = usize::from(dyn_state.world_wheels_prev.min(4));
        let mut normals = [[0.0f32; 3]; 4];
        let mut mask = 0u8;
        for i in 0..count {
            normals[i] = normal;
            mask |= 1 << i;
        }
        Self {
            dyn_state,
            prev_normals: CompactWheelNormals { normals, mask },
            state,
        }
    }

    /// Advances the car by one 120 Hz tick against `world` (using the O(1) plane bypass inside
    /// exclusive plane interiors). Returns `false` when the caller must fall back to
    /// `Arena::step_tick()`.
    #[inline]
    pub(crate) fn step_tick(
        &mut self,
        cfg: &FastPlaneConfig,
        world: &SoccarStaticWorld,
        controls: CarControls,
    ) -> bool {
        self.step_tick_with_snap(cfg, world, controls, None)
    }

    /// Like [`Self::step_tick`], optionally substituting RocketSim's boost-pad grid
    /// `snapped_end_position` override (in UU) during `prepare_tick_start`.
    #[inline]
    pub(crate) fn step_tick_with_snap(
        &mut self,
        cfg: &FastPlaneConfig,
        world: &SoccarStaticWorld,
        controls: CarControls,
        snapped_end_pos: Option<Vec3A>,
    ) -> bool {
        if !(controls.throttle.is_finite()
            && controls.steer.is_finite()
            && controls.pitch.is_finite()
            && controls.yaw.is_finite()
            && controls.roll.is_finite())
            || snapped_end_pos.is_some_and(|p| !p.is_finite())
        {
            return false;
        }
        let Self {
            dyn_state,
            prev_normals,
            state,
        } = self;
        let mut surface = MeshSurface {
            world,
            prev_normals,
            interior_plane: None,
        };
        dyn_state.step_tick_impl(state, cfg, &mut surface, controls, snapped_end_pos)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn state(&self) -> &CarState {
        &self.state
    }

    #[inline]
    pub(crate) const fn state_mut(&mut self) -> &mut CarState {
        &mut self.state
    }

    #[inline]
    #[must_use]
    pub(crate) const fn world_pos_bt(&self) -> Vec3A {
        self.dyn_state.pos_bt
    }

    #[inline]
    #[must_use]
    pub(crate) const fn rot_mat(&self) -> Mat3A {
        self.dyn_state.rot_mat
    }

    #[inline]
    #[must_use]
    pub(crate) fn world_wheel_normals_prev(&self) -> [Option<Vec3A>; 4] {
        self.prev_normals.to_options()
    }

    #[inline]
    #[must_use]
    pub(crate) fn boost_amount(&self) -> f32 {
        self.dyn_state.reconciled_boost_amount(self.state.boost)
    }

    #[inline]
    pub(crate) fn set_boost_amount(&mut self, amount: f32) {
        self.dyn_state.set_boost_amount(&mut self.state, amount);
    }

    #[inline]
    pub(crate) fn set_boost(&mut self, boost: f32) {
        self.dyn_state.set_boost(&mut self.state, boost);
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
    use std::path::{Path, PathBuf};

    use rocketsim::{
        Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarBodyConfig, DemoMode,
        Team, WheelPairConfig,
    };

    use super::*;
    use crate::fast_air::{STOCK_CAR_CONFIGS, quantize_pos_ue3};
    use crate::hitbox::Hitbox;

    const ALL_HITBOXES: [Hitbox; 7] = [
        Hitbox::Octane,
        Hitbox::Dominus,
        Hitbox::Plank,
        Hitbox::Breakout,
        Hitbox::Hybrid,
        Hitbox::Merc,
        Hitbox::Psyclops,
    ];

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

    fn load_local_soccar_world() -> Option<&'static SoccarStaticWorld> {
        let meshes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir: PathBuf = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_mesh test: local meshes missing");
            return None;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        Some(soccar_static_world().expect("soccar static world"))
    }

    fn make_single_car_arena(hb: Hitbox) -> Arena {
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
        cfg.mutators.demo_mode = DemoMode::Disabled;
        cfg.mutators.boost_pads_enabled = false;
        cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, hb.config());
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
        arena.set_ball_state(ball);
        arena.sleep_ball();
        arena
    }

    fn basis_from_up_and_fwd(up: Vec3A, fwd_hint: Vec3A) -> Mat3A {
        let up = up.normalize();
        let fwd = (fwd_hint - up * fwd_hint.dot(up)).normalize();
        let right = up.cross(fwd).normalize();
        let fwd = right.cross(up).normalize();
        Mat3A::from_cols(fwd, right, up)
    }

    fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
            "{label}: fast={a:?} vs rocketsim={b:?}"
        );
    }

    fn assert_car_bit_exact(fast: &FastMeshCar, rs: &CarState, tag: &str) {
        let a = fast.state();
        assert_vec_bits(a.phys.pos, rs.phys.pos, &format!("{tag} pos"));
        assert_vec_bits(a.phys.vel, rs.phys.vel, &format!("{tag} vel"));
        assert_vec_bits(a.phys.ang_vel, rs.phys.ang_vel, &format!("{tag} ang_vel"));
        assert_vec_bits(
            a.phys.rot_mat.x_axis,
            rs.phys.rot_mat.x_axis,
            &format!("{tag} rot.x"),
        );
        assert_vec_bits(
            a.phys.rot_mat.y_axis,
            rs.phys.rot_mat.y_axis,
            &format!("{tag} rot.y"),
        );
        assert_vec_bits(
            a.phys.rot_mat.z_axis,
            rs.phys.rot_mat.z_axis,
            &format!("{tag} rot.z"),
        );
        assert_eq!(a.is_on_ground(), rs.is_on_ground(), "{tag} is_on_ground");
        assert_eq!(
            a.wheels_with_contact().map(|w| w.is_some()),
            rs.wheels_with_contact().map(|w| w.is_some()),
            "{tag} wheels_with_contact"
        );
        let fast_normals = fast.world_wheel_normals_prev();
        let rs_hits = rs.wheels_with_contact();
        for w in 0..4 {
            match (fast_normals[w], rs_hits[w]) {
                (Some(fnm), Some(rh)) => {
                    assert_vec_bits(fnm, rh.hit_normal, &format!("{tag} wheel_normal[{w}]"));
                }
                (None, None) => {}
                (f_opt, r_opt) => {
                    panic!("{tag} wheel_normal[{w}] mismatch: fast={f_opt:?} vs rs={r_opt:?}");
                }
            }
        }
        assert_eq!(a.has_jumped, rs.has_jumped, "{tag} has_jumped");
        assert_eq!(
            a.has_double_jumped, rs.has_double_jumped,
            "{tag} has_double_jumped"
        );
        assert_eq!(a.has_flipped, rs.has_flipped, "{tag} has_flipped");
        assert_vec_bits(
            a.flip_rel_torque,
            rs.flip_rel_torque,
            &format!("{tag} flip_rel_torque"),
        );
        assert_eq!(a.jump_ticks, rs.jump_ticks, "{tag} jump_ticks");
        assert_eq!(
            a.flip_time.to_bits(),
            rs.flip_time.to_bits(),
            "{tag} flip_time"
        );
        assert_eq!(a.is_flipping, rs.is_flipping, "{tag} is_flipping");
        assert_eq!(a.is_jumping, rs.is_jumping, "{tag} is_jumping");
        assert_eq!(
            a.jump_hold_broken, rs.jump_hold_broken,
            "{tag} jump_hold_broken"
        );
        assert_eq!(
            a.air_time.to_bits(),
            rs.air_time.to_bits(),
            "{tag} air_time"
        );
        assert_eq!(
            a.air_time_since_jump.to_bits(),
            rs.air_time_since_jump.to_bits(),
            "{tag} air_time_since_jump"
        );
        assert_eq!(a.boost.to_bits(), rs.boost.to_bits(), "{tag} boost");
        assert_eq!(
            a.handbrake_val.to_bits(),
            rs.handbrake_val.to_bits(),
            "{tag} handbrake_val"
        );
        assert_eq!(a.is_supersonic, rs.is_supersonic, "{tag} is_supersonic");
        assert_eq!(
            a.supersonic_grace_timer.to_bits(),
            rs.supersonic_grace_timer.to_bits(),
            "{tag} supersonic_grace_timer"
        );
        assert_eq!(
            a.time_since_boosted.to_bits(),
            rs.time_since_boosted.to_bits(),
            "{tag} time_since_boosted"
        );
        assert_eq!(
            a.boosting_time.to_bits(),
            rs.boosting_time.to_bits(),
            "{tag} boosting_time"
        );
        assert_eq!(a.is_boosting, rs.is_boosting, "{tag} is_boosting");
        assert_eq!(
            a.is_auto_flipping, rs.is_auto_flipping,
            "{tag} is_auto_flipping"
        );
        assert_eq!(
            a.auto_flip_timer.to_bits(),
            rs.auto_flip_timer.to_bits(),
            "{tag} auto_flip_timer"
        );
        assert_eq!(
            a.bump_cooldown_timer.to_bits(),
            rs.bump_cooldown_timer.to_bits(),
            "{tag} bump_cooldown_timer"
        );
        assert_eq!(a.prev_controls(), rs.prev_controls(), "{tag} prev_controls");
    }

    fn seed_both(
        arena: &mut Arena,
        st: CarState,
        fast_cfg: &FastPlaneConfig,
        world: &SoccarStaticWorld,
    ) -> FastMeshCar {
        arena.clear_persistent_manifolds();
        arena.reset_car_transient_contacts(0);
        arena.seed_car_state(0, st);
        arena.refresh_car_sticky_gate(0);
        FastMeshCar::new_refreshed(st, fast_cfg, world).expect("new_refreshed")
    }

    #[derive(Clone, Copy)]
    enum SurfaceKind {
        Backwall,
        Corner,
        Ramp,
        Goal,
        JumpLand,
    }

    #[test]
    fn fast_mesh_matches_rocketsim_on_all_soccar_surfaces_bit_exact() {
        let Some(world) = load_local_soccar_world() else {
            return;
        };
        assert_eq!(world.tri_count(), 8_020);
        assert!(world.cell_ref_count() >= 8_020);
        assert!(world.grid_dims().iter().all(|&d| d > 0));

        let mut total_ticks = 0usize;
        let mut mesh_zone_ticks = 0usize;
        let mut backwall_ticks = 0usize;
        let mut corner_ticks = 0usize;
        let mut ramp_ticks = 0usize;
        let mut goal_ticks = 0usize;
        let mut jump_land_ticks = 0usize;
        let mut handoff_ticks = 0usize;

        for (h_idx, &hb) in ALL_HITBOXES.iter().enumerate() {
            let mut arena = make_single_car_arena(hb);
            let fast_cfg = FastPlaneConfig::for_config(hb.config());

            let mut scenarios: Vec<(&'static str, SurfaceKind, Vec3A, Mat3A, Vec3A, usize)> =
                Vec::new();

            // 1. Blue & Orange backwalls: up, down, sideways, turning, boosting, powersliding.
            for &sy in &[-1.0f32, 1.0] {
                let up = Vec3A::new(0.0, -sy, 0.0);
                let y = sy * 5099.0;
                scenarios.push((
                    "backwall_up",
                    SurfaceKind::Backwall,
                    Vec3A::new(1750.0 * sy, y, 650.0),
                    basis_from_up_and_fwd(up, Vec3A::new(0.25, 0.0, 1.0)),
                    Vec3A::new(200.0, 0.0, 900.0),
                    45,
                ));
                scenarios.push((
                    "backwall_side",
                    SurfaceKind::Backwall,
                    Vec3A::new(-1850.0 * sy, y, 950.0),
                    basis_from_up_and_fwd(up, Vec3A::new(sy, 0.0, -0.2)),
                    Vec3A::new(sy * 850.0, 0.0, -180.0),
                    45,
                ));
            }

            // 2. All 4 45-degree corner walls (|x| + |y| = 8064).
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    let up = Vec3A::new(-sx * FRAC_1_SQRT_2, -sy * FRAC_1_SQRT_2, 0.0);
                    let pos = Vec3A::new(sx * 3532.0, sy * 4532.0, 820.0) + up * 21.0;
                    let tangent = Vec3A::new(-sy * FRAC_1_SQRT_2, sx * FRAC_1_SQRT_2, 0.35);
                    let rot = basis_from_up_and_fwd(up, tangent);
                    scenarios.push((
                        "corner_wall",
                        SurfaceKind::Corner,
                        pos,
                        rot,
                        rot.x_axis * 900.0,
                        45,
                    ));
                }
            }

            // 3. Floor-to-sidewall curved ramp (seamless Floor interior -> ramp -> wall).
            for &sx in &[-1.0f32, 1.0] {
                let fwd = Vec3A::new(sx, 0.0, 0.0);
                scenarios.push((
                    "floor_to_sidewall_ramp",
                    SurfaceKind::Ramp,
                    Vec3A::new(sx * 3560.0, 200.0 * sx, 20.0),
                    basis_from_up_and_fwd(Vec3A::Z, fwd),
                    fwd * 1200.0,
                    55,
                ));
            }

            // 4. Floor-to-backwall curved ramp (seamless Floor interior -> ramp -> backwall).
            for &sy in &[-1.0f32, 1.0] {
                let fwd = Vec3A::new(0.0, sy, 0.0);
                scenarios.push((
                    "floor_to_backwall_ramp",
                    SurfaceKind::Ramp,
                    Vec3A::new(1800.0 * sy, sy * 4670.0, 20.0),
                    basis_from_up_and_fwd(Vec3A::Z, fwd),
                    fwd * 1200.0,
                    55,
                ));
            }

            // 5. Sidewall-to-ceiling curved ramp (seamless sidewall -> curve -> Ceiling).
            for &sx in &[-1.0f32, 1.0] {
                let up = Vec3A::new(-sx, 0.0, 0.0);
                scenarios.push((
                    "sidewall_to_ceiling_ramp",
                    SurfaceKind::Ramp,
                    Vec3A::new(sx * 4075.0, -300.0 * sx, 1280.0),
                    basis_from_up_and_fwd(up, Vec3A::Z),
                    Vec3A::new(0.0, 0.0, 1450.0),
                    55,
                ));
            }

            // 6. Corner floor-to-corner-wall transition.
            for &(sx, sy) in &[(1.0f32, 1.0f32), (-1.0, -1.0)] {
                let fwd = Vec3A::new(sx * FRAC_1_SQRT_2, sy * FRAC_1_SQRT_2, 0.0);
                scenarios.push((
                    "corner_floor_ramp",
                    SurfaceKind::Ramp,
                    Vec3A::new(sx * 3180.0, sy * 4180.0, 20.0),
                    basis_from_up_and_fwd(Vec3A::Z, fwd),
                    fwd * 1100.0,
                    50,
                ));
            }

            // 7. Goal mouth & deep inside Blue / Orange goals (exercises goal `local_frame` &
            //    `soccar_goal_floors`).
            for &sy in &[-1.0f32, 1.0] {
                let into_goal = Vec3A::new(0.0, sy, 0.0);
                scenarios.push((
                    "goal_mouth",
                    SurfaceKind::Goal,
                    Vec3A::new(150.0 * sy, sy * 5110.0, 20.0),
                    basis_from_up_and_fwd(Vec3A::Z, into_goal),
                    into_goal * 850.0,
                    50,
                ));
                scenarios.push((
                    "goal_floor_deep",
                    SurfaceKind::Goal,
                    Vec3A::new(-180.0 * sy, sy * 5450.0, 25.0),
                    basis_from_up_and_fwd(
                        Vec3A::new(0.0, -sy * 0.039, 0.999),
                        Vec3A::new(sy * 0.4, sy * 0.9, 0.0),
                    ),
                    Vec3A::new(sy * 250.0, sy * 550.0, 0.0),
                    45,
                ));
                scenarios.push((
                    "goal_sidewall",
                    SurfaceKind::Goal,
                    Vec3A::new(sy * 875.0, sy * 5480.0, 320.0),
                    basis_from_up_and_fwd(Vec3A::new(-sy, 0.0, 0.0), Vec3A::new(0.0, sy, 0.2)),
                    Vec3A::new(0.0, sy * 500.0, 100.0),
                    40,
                ));
                scenarios.push((
                    "goal_ceiling",
                    SurfaceKind::Goal,
                    Vec3A::new(0.0, sy * 5460.0, 581.0),
                    basis_from_up_and_fwd(
                        Vec3A::new(0.0, -sy * 0.305, -0.952),
                        Vec3A::new(0.25, -sy, 0.0),
                    ),
                    Vec3A::new(120.0, -sy * 450.0, 0.0),
                    40,
                ));
                scenarios.push((
                    "goal_backwall",
                    SurfaceKind::Goal,
                    Vec3A::new(-220.0, sy * 5969.0, 320.0),
                    basis_from_up_and_fwd(
                        Vec3A::new(0.0, -sy * 0.955, -0.297),
                        Vec3A::new(1.0, 0.0, 0.15),
                    ),
                    Vec3A::new(520.0, 0.0, 80.0),
                    40,
                ));
            }

            // 8. Jump off backwall/ramp, flip/air-roll, and land back on backwall/ramp.
            scenarios.push((
                "backwall_jump_flip_land",
                SurfaceKind::JumpLand,
                Vec3A::new(1800.0, 5099.0, 800.0),
                basis_from_up_and_fwd(Vec3A::NEG_Y, Vec3A::Z),
                Vec3A::new(0.0, 120.0, 500.0),
                55,
            ));
            scenarios.push((
                "ramp_jump_airroll_land",
                SurfaceKind::JumpLand,
                Vec3A::new(3920.0, 0.0, 36.0),
                basis_from_up_and_fwd(
                    Vec3A::new(-0.297, 0.0, 0.955),
                    Vec3A::new(0.955, 0.0, 0.297),
                ),
                Vec3A::new(700.0, 0.0, 220.0),
                55,
            ));

            for (name, kind, pos, rot, vel, max_ticks) in scenarios {
                let mut st = CarState::DEFAULT;
                st.phys.pos = pos;
                st.phys.rot_mat = rot;
                st.phys.vel = vel;
                st.phys.ang_vel = Vec3A::ZERO;
                st.set_contact_flags(true, [true; 4]);
                st.boost = 80.0;
                st.flip_time = 0.0;

                let mut fast = seed_both(&mut arena, st, &fast_cfg, world);

                for tick in 0..max_ticks {
                    let ctrl = match kind {
                        SurfaceKind::Backwall => CarControls {
                            throttle: if tick.is_multiple_of(12) { 0.0 } else { 1.0 },
                            steer: if tick < 15 {
                                0.45
                            } else if tick < 30 {
                                -0.35
                            } else {
                                0.0
                            },
                            boost: tick.is_multiple_of(3),
                            handbrake: (18..24).contains(&tick),
                            ..CarControls::default()
                        },
                        SurfaceKind::Corner => CarControls {
                            throttle: 1.0,
                            steer: if tick % 16 < 8 { 0.25 } else { -0.25 },
                            boost: tick.is_multiple_of(2),
                            handbrake: (10..14).contains(&tick),
                            ..CarControls::default()
                        },
                        SurfaceKind::Ramp => CarControls {
                            throttle: 1.0,
                            steer: if tick % 20 < 10 { 0.05 } else { -0.05 },
                            boost: tick.is_multiple_of(4),
                            ..CarControls::default()
                        },
                        SurfaceKind::Goal => CarControls {
                            throttle: if tick.is_multiple_of(10) { -0.3 } else { 1.0 },
                            steer: if tick % 14 < 7 { 0.2 } else { -0.2 },
                            boost: tick.is_multiple_of(5),
                            handbrake: (12..15).contains(&tick),
                            ..CarControls::default()
                        },
                        SurfaceKind::JumpLand => CarControls {
                            throttle: 1.0,
                            steer: 0.1,
                            pitch: if (12..25).contains(&tick) { -0.6 } else { 0.2 },
                            yaw: if (12..25).contains(&tick) { 0.3 } else { 0.0 },
                            roll: if (8..20).contains(&tick) { 0.4 } else { -0.4 },
                            jump: tick == 3 || tick == 4 || tick == 14,
                            boost: (20..28).contains(&tick),
                            handbrake: false,
                        },
                    };

                    // Also exercise `step_tick_with_snap` with the exact quantized end pos on
                    // alternating ticks.
                    let snapped =
                        (tick % 2 == 1).then(|| quantize_pos_ue3(fast.world_pos_bt() * BT_TO_UU));
                    let ok = if snapped.is_some() {
                        fast.step_tick_with_snap(&fast_cfg, world, ctrl, snapped)
                    } else {
                        fast.step_tick(&fast_cfg, world, ctrl)
                    };
                    if !ok {
                        break;
                    }
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    let rs = arena.get_car_state(0);
                    assert!(
                        rs.world_contact_normal().is_none(),
                        "unexpected chassis contact hb={h_idx} {name} tick={tick} pos={:?}",
                        rs.phys.pos
                    );
                    let tag = format!("hb={h_idx} {name} tick={tick}");
                    assert_car_bit_exact(&fast, rs, &tag);
                    total_ticks += 1;
                    if select_plane_for_pos(rs.phys.pos).is_none() {
                        mesh_zone_ticks += 1;
                    }
                    match kind {
                        SurfaceKind::Backwall => backwall_ticks += 1,
                        SurfaceKind::Corner => corner_ticks += 1,
                        SurfaceKind::Ramp => ramp_ticks += 1,
                        SurfaceKind::Goal => goal_ticks += 1,
                        SurfaceKind::JumpLand => jump_land_ticks += 1,
                    }
                }
            }

            // 9. Mid-rollout promotion from `FastPlaneCar` -> `FastMeshCar` crossing onto ramp.
            let mut st = CarState::DEFAULT;
            st.phys.pos = Vec3A::new(3540.0, 0.0, 20.0);
            st.phys.rot_mat = Mat3A::IDENTITY;
            st.phys.vel = Vec3A::new(1150.0, 0.0, 0.0);
            st.set_contact_flags(true, [true; 4]);
            st.boost = 50.0;
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.seed_car_state(0, st);
            arena.refresh_car_sticky_gate(0);
            let mut plane_car = FastPlaneCar::new(st, &fast_cfg, FlatPlane::Floor);
            let ctrl = CarControls {
                throttle: 1.0,
                ..CarControls::default()
            };
            assert!(plane_car.step_tick(&fast_cfg, ctrl));
            arena.set_car_controls(0, ctrl);
            arena.step_tick();
            let mut mesh_car = FastMeshCar::new_from_plane(plane_car);
            for tick in 1..40 {
                if !mesh_car.step_tick(&fast_cfg, world, ctrl) {
                    break;
                }
                arena.set_car_controls(0, ctrl);
                arena.step_tick();
                let rs = arena.get_car_state(0);
                assert_car_bit_exact(&mesh_car, rs, &format!("handoff hb={h_idx} tick={tick}"));
                handoff_ticks += 1;
            }
        }

        assert!(total_ticks > 2_000, "too few total ticks: {total_ticks}");
        assert!(
            mesh_zone_ticks > 1_000,
            "too few non-interior mesh ticks: {mesh_zone_ticks}"
        );
        assert!(
            backwall_ticks > 200,
            "too few backwall ticks: {backwall_ticks}"
        );
        assert!(corner_ticks > 300, "too few corner ticks: {corner_ticks}");
        assert!(ramp_ticks > 150, "too few ramp ticks: {ramp_ticks}");
        assert!(goal_ticks > 300, "too few goal ticks: {goal_ticks}");
        assert!(
            jump_land_ticks > 100,
            "too few jump/land ticks: {jump_land_ticks}"
        );
        assert!(handoff_ticks > 50, "too few handoff ticks: {handoff_ticks}");
    }

    #[test]
    fn fast_mesh_falls_back_cleanly_on_chassis_contact() {
        let Some(world) = load_local_soccar_world() else {
            return;
        };

        let crash_cases: &[(&str, Vec3A, Mat3A, Vec3A)] = &[
            // Upside-down car sliding into flat floor.
            (
                "upside_down_floor",
                Vec3A::new(0.0, 0.0, 50.0),
                basis_from_up_and_fwd(Vec3A::NEG_Z, Vec3A::X),
                Vec3A::new(400.0, 0.0, -250.0),
            ),
            // Upside-down car falling onto curved floor-to-sidewall ramp.
            (
                "upside_down_ramp",
                Vec3A::new(3920.0, 0.0, 100.0),
                basis_from_up_and_fwd(Vec3A::NEG_Z, Vec3A::X),
                Vec3A::new(500.0, 0.0, -350.0),
            ),
            // Nose-diving straight into Orange backwall mesh.
            (
                "nose_into_backwall",
                Vec3A::new(1800.0, 4950.0, 700.0),
                basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y),
                Vec3A::new(0.0, 1800.0, 0.0),
            ),
            // Nose-diving into 45-degree corner wall mesh.
            (
                "nose_into_corner",
                Vec3A::new(3380.0, 4380.0, 750.0),
                basis_from_up_and_fwd(Vec3A::Z, Vec3A::new(1.0, 1.0, 0.0)),
                Vec3A::new(1200.0, 1200.0, 0.0),
            ),
            // Slamming into Orange goalpost.
            (
                "nose_into_goalpost",
                Vec3A::new(925.0, 4970.0, 300.0),
                basis_from_up_and_fwd(Vec3A::Z, Vec3A::Y),
                Vec3A::new(0.0, 1800.0, 0.0),
            ),
            // Upside-down drop onto bounded goal floor (`soccar_goal_floors`).
            (
                "upside_down_goal_floor",
                Vec3A::new(0.0, 5300.0, 50.0),
                basis_from_up_and_fwd(Vec3A::NEG_Z, Vec3A::Y),
                Vec3A::new(0.0, 150.0, -250.0),
            ),
            // Upside-down drop onto sloped deep goal floor mesh.
            (
                "upside_down_goal_floor_mesh",
                Vec3A::new(0.0, 5550.0, 55.0),
                basis_from_up_and_fwd(Vec3A::NEG_Z, Vec3A::Y),
                Vec3A::new(0.0, 150.0, -250.0),
            ),
        ];

        for &hb in &[Hitbox::Octane, Hitbox::Breakout] {
            let mut arena = make_single_car_arena(hb);
            let fast_cfg = FastPlaneConfig::for_config(hb.config());

            for &(name, pos, rot, vel) in crash_cases {
                let mut st = CarState::DEFAULT;
                st.phys.pos = pos;
                st.phys.rot_mat = rot;
                st.phys.vel = vel;
                st.set_contact_flags(false, [false; 4]);

                let mut fast = seed_both(&mut arena, st, &fast_cfg, world);
                let mut fell_back = false;
                let mut arena_hit_world = false;

                for tick in 0..40 {
                    let ctrl = CarControls {
                        throttle: 1.0,
                        ..CarControls::default()
                    };
                    let ok = if fell_back {
                        false
                    } else {
                        fast.step_tick(&fast_cfg, world, ctrl)
                    };
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    let rs = arena.get_car_state(0);

                    if rs.world_contact_normal().is_some() {
                        arena_hit_world = true;
                        assert!(
                            !ok,
                            "{hb:?} {name} tick={tick}: FastMeshCar returned true on chassis contact!"
                        );
                    }
                    if ok {
                        assert_car_bit_exact(
                            &fast,
                            rs,
                            &format!("crash {hb:?} {name} tick={tick}"),
                        );
                    } else {
                        fell_back = true;
                    }
                }
                assert!(
                    arena_hit_world,
                    "{hb:?} {name}: test case failed to trigger an actual RocketSim contact"
                );
                assert!(
                    fell_back,
                    "{hb:?} {name}: FastMeshCar must fall back before/on chassis contact"
                );
            }
        }
    }

    #[test]
    fn fast_mesh_randomized_fuzz_near_curves_is_bit_exact() {
        let Some(world) = load_local_soccar_world() else {
            return;
        };

        let mut rng = Lcg(0x50cc_a43e_5412_9876);
        let mut total_checked = 0usize;
        let mut mesh_zone_checked = 0usize;

        for (h_idx, &hb) in ALL_HITBOXES.iter().enumerate() {
            let mut arena = make_single_car_arena(hb);
            let fast_cfg = FastPlaneConfig::for_config(hb.config());

            for trial in 0..30 {
                let sx = if rng.bool(0.5) { 1.0 } else { -1.0 };
                let sy = if rng.bool(0.5) { 1.0 } else { -1.0 };
                let ang = rng.f32(-PI, PI);
                let jitter = Mat3A::from_euler(
                    glam::EulerRot::ZYX,
                    rng.f32(-0.15, 0.15),
                    rng.f32(-0.18, 0.18),
                    rng.f32(-0.18, 0.18),
                );

                let (pos, rot, vel) = match trial % 6 {
                    // Backwall
                    0 => {
                        let up = Vec3A::new(0.0, -sy, 0.0);
                        let fwd = Vec3A::new(ang.cos(), 0.0, ang.sin());
                        (
                            Vec3A::new(
                                sx * rng.f32(1150.0, 2600.0),
                                sy * (5120.0 - rng.f32(18.0, 38.0)),
                                rng.f32(360.0, 1450.0),
                            ),
                            basis_from_up_and_fwd(up, fwd) * jitter,
                            Vec3A::new(
                                rng.f32(-1200.0, 1200.0),
                                rng.f32(-80.0, 80.0),
                                rng.f32(-800.0, 1000.0),
                            ),
                        )
                    }
                    // 45-degree corner wall
                    1 => {
                        let up = Vec3A::new(-sx * FRAC_1_SQRT_2, -sy * FRAC_1_SQRT_2, 0.0);
                        let t = rng.f32(-280.0, 280.0);
                        let bx = sx * (3532.0 + t);
                        let by = sy * (4532.0 - t);
                        let tang = Vec3A::new(-sy * FRAC_1_SQRT_2, sx * FRAC_1_SQRT_2, 0.0);
                        let fwd = tang * ang.cos() + Vec3A::Z * ang.sin();
                        (
                            Vec3A::new(bx, by, rng.f32(380.0, 1420.0)) + up * rng.f32(18.0, 40.0),
                            basis_from_up_and_fwd(up, fwd) * jitter,
                            tang * rng.f32(-1100.0, 1100.0)
                                + Vec3A::Z * rng.f32(-700.0, 900.0)
                                + up * rng.f32(-60.0, 60.0),
                        )
                    }
                    // Floor-to-sidewall curved ramp zone
                    2 => {
                        let theta = rng.f32(0.0, std::f32::consts::FRAC_PI_2);
                        let up = Vec3A::new(-sx * theta.sin(), 0.0, theta.cos());
                        let fwd = Vec3A::new(sx * theta.cos(), 0.0, theta.sin()) * ang.cos()
                            + Vec3A::Y * ang.sin();
                        let r = 256.0 - rng.f32(20.0, 42.0);
                        (
                            Vec3A::new(
                                sx * (4096.0 - 256.0 + r * theta.sin()),
                                rng.f32(-2800.0, 2800.0),
                                256.0 - r * theta.cos(),
                            ),
                            basis_from_up_and_fwd(up, fwd) * jitter,
                            Vec3A::new(
                                rng.f32(-800.0, 800.0),
                                rng.f32(-1100.0, 1100.0),
                                rng.f32(-500.0, 700.0),
                            ),
                        )
                    }
                    // Floor-to-backwall curved ramp zone
                    3 => {
                        let theta = rng.f32(0.0, std::f32::consts::FRAC_PI_2);
                        let up = Vec3A::new(0.0, -sy * theta.sin(), theta.cos());
                        let fwd = Vec3A::new(0.0, sy * theta.cos(), theta.sin()) * ang.cos()
                            + Vec3A::X * ang.sin();
                        let r = 256.0 - rng.f32(20.0, 42.0);
                        (
                            Vec3A::new(
                                sx * rng.f32(1150.0, 2500.0),
                                sy * (5120.0 - 256.0 + r * theta.sin()),
                                256.0 - r * theta.cos(),
                            ),
                            basis_from_up_and_fwd(up, fwd) * jitter,
                            Vec3A::new(
                                rng.f32(-900.0, 900.0),
                                rng.f32(-800.0, 800.0),
                                rng.f32(-500.0, 700.0),
                            ),
                        )
                    }
                    // Sidewall-to-ceiling curve zone
                    4 => {
                        let theta = rng.f32(0.0, std::f32::consts::FRAC_PI_2);
                        let up = Vec3A::new(-sx * theta.cos(), 0.0, -theta.sin());
                        let fwd = Vec3A::new(-sx * theta.sin(), 0.0, theta.cos()) * ang.cos()
                            + Vec3A::Y * ang.sin();
                        let r = 512.0 - rng.f32(22.0, 60.0);
                        (
                            Vec3A::new(
                                sx * (4096.0 - 512.0 + r * theta.cos()),
                                rng.f32(-2600.0, 2600.0),
                                2048.0 - 512.0 + r * theta.sin(),
                            ),
                            basis_from_up_and_fwd(up, fwd) * jitter,
                            Vec3A::new(
                                rng.f32(-800.0, 800.0),
                                rng.f32(-900.0, 900.0),
                                rng.f32(-400.0, 800.0),
                            ),
                        )
                    }
                    // Deep goal pocket (floor / sidewall / ceiling / air)
                    _ => {
                        let mode = trial % 3;
                        let (p, u, f) = match mode {
                            0 => (
                                Vec3A::new(
                                    rng.f32(-650.0, 650.0),
                                    sy * rng.f32(5250.0, 5820.0),
                                    rng.f32(18.0, 45.0),
                                ),
                                Vec3A::Z,
                                Vec3A::new(ang.cos(), ang.sin(), 0.0),
                            ),
                            1 => (
                                Vec3A::new(
                                    sx * (896.0 - rng.f32(19.0, 38.0)),
                                    sy * rng.f32(5300.0, 5800.0),
                                    rng.f32(180.0, 480.0),
                                ),
                                Vec3A::new(-sx, 0.0, 0.0),
                                Vec3A::new(0.0, ang.cos(), ang.sin()),
                            ),
                            _ => (
                                Vec3A::new(
                                    rng.f32(-550.0, 550.0),
                                    sy * rng.f32(5200.0, 5300.0),
                                    640.0 - rng.f32(21.0, 48.0),
                                ),
                                Vec3A::NEG_Z,
                                Vec3A::new(ang.cos(), ang.sin(), 0.0),
                            ),
                        };
                        (
                            p,
                            basis_from_up_and_fwd(u, f) * jitter,
                            Vec3A::new(
                                rng.f32(-600.0, 600.0),
                                rng.f32(-600.0, 600.0),
                                rng.f32(-300.0, 300.0),
                            ),
                        )
                    }
                };

                let mut st = CarState::DEFAULT;
                st.phys.pos = pos;
                st.phys.rot_mat = rot;
                st.phys.vel = vel;
                st.phys.ang_vel =
                    Vec3A::new(rng.f32(-2.0, 2.0), rng.f32(-2.0, 2.0), rng.f32(-2.5, 2.5));
                let wf = [rng.bool(0.7), rng.bool(0.7), rng.bool(0.7), rng.bool(0.7)];
                let gnd = wf.iter().filter(|&&w| w).count() >= 3;
                st.set_contact_flags(gnd, wf);
                st.boost = if rng.bool(0.15) {
                    0.0
                } else {
                    rng.f32(0.0, 100.0)
                };
                st.is_boosting = st.boost > 0.0 && rng.bool(0.4);
                st.boosting_time = if st.is_boosting {
                    rng.f32(0.0, 0.2)
                } else {
                    0.0
                };
                st.handbrake_val = rng.f32(0.0, 1.0);
                st.is_supersonic = rng.bool(0.25);
                st.supersonic_grace_timer = if st.is_supersonic {
                    rng.f32(0.0, 0.9)
                } else {
                    0.0
                };
                st.has_jumped = if gnd { rng.bool(0.2) } else { rng.bool(0.5) };
                st.is_jumping = st.has_jumped && rng.bool(0.3);
                st.jump_ticks = if st.is_jumping {
                    (rng.next_u32() % 20) + 1
                } else {
                    rng.next_u32() % 30
                };
                st.jump_hold_broken = rng.bool(0.2);
                st.has_flipped = st.has_jumped && !st.is_jumping && rng.bool(0.3);
                st.is_flipping = st.has_flipped && rng.bool(0.6);
                st.flip_time = if !st.has_flipped && !st.is_flipping && rng.bool(0.35) {
                    0.0
                } else {
                    rng.f32(0.0, 0.9)
                };
                if st.has_flipped {
                    let fa = rng.f32(0.0, TAU);
                    st.flip_rel_torque = Vec3A::new(fa.cos(), fa.sin(), 0.0);
                }
                st.air_time = if gnd { 0.0 } else { rng.f32(0.0, 1.4) };
                st.air_time_since_jump = if st.has_jumped && !st.is_jumping {
                    rng.f32(0.0, 1.2)
                } else {
                    0.0
                };
                st.set_prev_controls(CarControls {
                    jump: rng.bool(0.2),
                    boost: st.is_boosting,
                    handbrake: rng.bool(0.2),
                    ..CarControls::default()
                });

                arena.clear_persistent_manifolds();
                arena.reset_car_transient_contacts(0);
                arena.seed_car_state(0, st);
                arena.refresh_car_sticky_gate(0);
                let Some(mut fast) = FastMeshCar::new_refreshed(st, &fast_cfg, world) else {
                    continue;
                };

                let mut ctrl = CarControls {
                    throttle: rng.f32(-1.0, 1.0),
                    steer: rng.f32(-1.0, 1.0),
                    pitch: rng.f32(-1.0, 1.0),
                    yaw: rng.f32(-1.0, 1.0),
                    roll: rng.f32(-1.0, 1.0),
                    jump: false,
                    boost: rng.bool(0.4),
                    handbrake: rng.bool(0.25),
                };
                for tick in 0..15 {
                    if rng.bool(0.25) {
                        ctrl.throttle = if rng.bool(0.2) {
                            0.0
                        } else {
                            rng.f32(-1.0, 1.0)
                        };
                        ctrl.steer = rng.f32(-1.0, 1.0);
                        ctrl.pitch = rng.f32(-1.0, 1.0);
                        ctrl.yaw = rng.f32(-1.0, 1.0);
                        ctrl.roll = rng.f32(-1.0, 1.0);
                        ctrl.boost = rng.bool(0.4);
                        ctrl.handbrake = rng.bool(0.25);
                    }
                    if rng.bool(0.1) {
                        ctrl.jump = !ctrl.jump;
                    }
                    if !fast.step_tick(&fast_cfg, world, ctrl) {
                        break;
                    }
                    arena.set_car_controls(0, ctrl);
                    arena.step_tick();
                    let rs = arena.get_car_state(0);
                    assert!(
                        rs.world_contact_normal().is_none(),
                        "fuzz unexpected contact hb={h_idx} trial={trial} tick={tick} pos={:?}",
                        rs.phys.pos
                    );
                    let tag = format!("fuzz hb={h_idx} trial={trial} tick={tick}");
                    assert_car_bit_exact(&fast, rs, &tag);
                    total_checked += 1;
                    if select_plane_for_pos(rs.phys.pos).is_none() {
                        mesh_zone_checked += 1;
                    }
                }
            }
        }

        assert!(
            total_checked > 500,
            "too few fuzz ticks verified: {total_checked}"
        );
        assert!(
            mesh_zone_checked > 400,
            "too few non-interior fuzz ticks verified: {mesh_zone_checked}"
        );
    }

    #[test]
    fn fast_mesh_rejects_invalid_and_non_finite_configs() {
        if !rocketsim::is_initialized() {
            assert!(soccar_static_world().is_none());
        }

        for (idx, cfg) in STOCK_CAR_CONFIGS.into_iter().enumerate() {
            let direct = FastPlaneConfig::new(cfg);
            let cached = FastPlaneConfig::for_config(cfg);
            assert!(direct.is_valid_mesh_config(), "stock {idx} direct");
            assert!(cached.is_valid_mesh_config(), "stock {idx} cached");
        }

        // Oversized valid body fails `within_plane_margin` (122 UU) but stays valid for mesh OBB SAT.
        let giant = FastPlaneConfig::for_config(
            CarBodyConfig::OCTANE.with_hitbox_size(Vec3A::splat(300.0)),
        );
        assert!(!giant.within_plane_margin());
        assert!(giant.is_valid_mesh_config());

        let base = CarBodyConfig::OCTANE;
        let sz = base.hitbox_size();
        let off = base.hitbox_pos_offset();
        let fw = base.front_wheels();
        let bw = base.back_wheels();

        let bad_configs = [
            base.with_hitbox_size(Vec3A::NAN),
            base.with_hitbox_size(Vec3A::new(f32::INFINITY, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(-1.0, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(0.0, sz.y, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, 0.0, sz.z)),
            base.with_hitbox_size(Vec3A::new(sz.x, sz.y, 0.0)),
            base.with_hitbox_size(Vec3A::splat(1.0e30)),
            base.with_hitbox_pos_offset(Vec3A::new(f32::NAN, off.y, off.z)),
            base.with_hitbox_pos_offset(Vec3A::new(off.x, f32::NEG_INFINITY, off.z)),
            base.with_dodge_deadzone(f32::NAN),
            base.with_dodge_deadzone(f32::INFINITY),
            base.with_front_wheels(WheelPairConfig {
                wheel_radius: f32::NAN,
                ..fw
            }),
            base.with_back_wheels(WheelPairConfig {
                wheel_radius: -0.5,
                ..bw
            }),
            base.with_front_wheels(WheelPairConfig {
                suspension_rest_length: f32::NAN,
                ..fw
            }),
            base.with_back_wheels(WheelPairConfig {
                suspension_rest_length: -1.0,
                ..bw
            }),
            base.with_front_wheels(WheelPairConfig {
                suspension_rest_length: f32::MAX,
                wheel_radius: f32::MAX,
                ..fw
            }),
            base.with_front_wheels(WheelPairConfig {
                connection_point_offset: Vec3A::new(f32::NAN, 0.0, 0.0),
                ..fw
            }),
            // Zero total wheelbase yields `0.0 / 0.0 = NaN` in `suspension_strengths`.
            base.with_front_wheels(WheelPairConfig {
                connection_point_offset: Vec3A::new(
                    0.0,
                    fw.connection_point_offset.y,
                    fw.connection_point_offset.z,
                ),
                ..fw
            })
            .with_back_wheels(WheelPairConfig {
                connection_point_offset: Vec3A::new(
                    0.0,
                    bw.connection_point_offset.y,
                    bw.connection_point_offset.z,
                ),
                ..bw
            }),
        ];
        for (idx, cfg) in bad_configs.into_iter().enumerate() {
            assert!(
                !FastPlaneConfig::new(cfg).is_valid_mesh_config(),
                "bad config {idx} must be rejected by FastPlaneConfig::new"
            );
            assert!(
                !FastPlaneConfig::for_config(cfg).is_valid_mesh_config(),
                "bad config {idx} must be rejected by FastPlaneConfig::for_config"
            );
            assert!(
                !FastPlaneConfig::new(cfg).within_plane_margin(),
                "bad config {idx} must also fail within_plane_margin"
            );
        }

        // `can_start` rejects demoed, prior world contact, and non-finite state fields.
        let valid = CarState::DEFAULT;
        assert!(FastMeshCar::can_start(&valid));

        let mut demoed = valid;
        demoed.is_demoed = true;
        assert!(!FastMeshCar::can_start(&demoed));

        let mut contacted = valid;
        contacted.set_world_contact_normal(Some(Vec3A::Z));
        assert!(!FastMeshCar::can_start(&contacted));

        let mut bad_pos = valid;
        bad_pos.phys.pos.x = f32::NAN;
        assert!(!FastMeshCar::can_start(&bad_pos));

        let mut bad_vel = valid;
        bad_vel.phys.vel.y = f32::INFINITY;
        assert!(!FastMeshCar::can_start(&bad_vel));

        let mut bad_ang = valid;
        bad_ang.phys.ang_vel.z = f32::NEG_INFINITY;
        assert!(!FastMeshCar::can_start(&bad_ang));

        let mut bad_rot = valid;
        bad_rot.phys.rot_mat.z_axis.z = f32::NAN;
        assert!(!FastMeshCar::can_start(&bad_rot));

        let mut bad_boost = valid;
        bad_boost.boost = f32::NAN;
        assert!(!FastMeshCar::can_start(&bad_boost));

        let mut bad_hb = valid;
        bad_hb.handbrake_val = f32::INFINITY;
        assert!(!FastMeshCar::can_start(&bad_hb));
    }
}
