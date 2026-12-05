use glam::Vec3A;

use super::{
    BroadphasePair, BroadphaseProxy, CollisionFilterGroups,
    overlapping_pair_cache::{OverlappingPairCache, PairCacheSnapshot},
};
use crate::{
    bullet::{
        collision::{
            dispatch::collision_dispatcher::CollisionDispatcher,
            narrowphase::persistent_manifold::ContactAddedCallback,
        },
        dynamics::rigid_body::RigidBody,
    },
    shared::Aabb,
};

/// Symmetric world AABB half extent in BT
pub(super) const AXIS_SWEEP_WORLD_HALF_EXTENT: f32 = f32::from_bits(0x4623_d6f6);
const AXIS_SWEEP_HANDLE_MASK: u16 = 0xfffe;
pub(super) const AXIS_SWEEP_SENTINEL: u16 = 0xffff;
pub(super) const AXIS_SWEEP_MAX_HANDLES: u16 = 0x4000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Edge {
    pos: u16,
    handle: u16,
}

impl Edge {
    #[inline]
    const fn is_max(self) -> bool {
        self.pos & 1 != 0
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct HandleEdges {
    min: [u16; 3],
    max: [u16; 3],
    /// Cached quantized positions matching `edges[axis][min/max[axis]].pos`.
    min_pos: [u16; 3],
    max_pos: [u16; 3],
}

#[derive(Clone, Copy)]
struct PlaneBounds {
    handle: usize,
    /// Cached proxy ID so a reconcile step does not reload the proxy.
    unique_id: u32,
    min: [u16; 3],
    max: [u16; 3],
    /// The only finite axis for an axis-aligned plane. `3` means all axes.
    axis: u8,
    /// Pair-table row base for `unique_id`.
    table_base: usize,
}

impl PlaneBounds {
    #[inline]
    fn overlaps(self, min: [u16; 3], max: [u16; 3]) -> bool {
        match self.axis {
            0 => min[0] <= self.max[0] && self.min[0] <= max[0],
            1 => min[1] <= self.max[1] && self.min[1] <= max[1],
            2 => min[2] <= self.max[2] && self.min[2] <= max[2],
            _ => {
                min[0] <= self.max[0]
                    && self.min[0] <= max[0]
                    && min[1] <= self.max[1]
                    && self.min[1] <= max[1]
                    && min[2] <= self.max[2]
                    && self.min[2] <= max[2]
            }
        }
    }
}

/// Reusable allocation-free snapshot of mutable [`AxisSweep3`] state.
#[derive(Default, Clone)]
pub(super) struct AxisSweepSnapshot {
    handles_len: usize,
    num_handles: u16,
    next_new_handle: u16,
    plane_bounds_len: usize,
    free_list: Vec<u16>,
    dynamic_proxies: Vec<(usize, BroadphaseProxy)>,
    handle_edges: Vec<HandleEdges>,
    edges: [Vec<Edge>; 3],
    pair_cache: PairCacheSnapshot,
    plane_pairs_dirty: Vec<bool>,
    any_plane_pairs_dirty: bool,
}

/// Axis sweep broadphase.
///
/// Handle 0 is the sentinel. Live handles start at 1.
#[derive(Clone)]
pub(super) struct AxisSweep3 {
    handles: Vec<BroadphaseProxy>,
    handle_edges: Vec<HandleEdges>,
    edges: [Vec<Edge>; 3],
    num_handles: u16,
    free_list: Vec<u16>,
    next_new_handle: u16,
    world_aabb_min: Vec3A,
    quantize: Vec3A,
    pair_cache: OverlappingPairCache,
    plane_bounds: Vec<PlaneBounds>,
    /// Set whenever a handle's quantized bounds change or the handle/plane set changes.
    plane_pairs_dirty: Vec<bool>,
    /// True whenever at least one entry in `plane_pairs_dirty` may be set.
    any_plane_pairs_dirty: bool,
}

impl AxisSweep3 {
    pub(super) fn new() -> Self {
        let world_aabb_min = Vec3A::splat(-AXIS_SWEEP_WORLD_HALF_EXTENT);
        let world_aabb_max = Vec3A::splat(AXIS_SWEEP_WORLD_HALF_EXTENT);
        let quantize =
            Vec3A::splat(AXIS_SWEEP_SENTINEL as f32 / (world_aabb_max - world_aabb_min).x);

        let mut handles = Vec::with_capacity(64);
        handles.push(BroadphaseProxy::default());

        let mut handle_edges = Vec::with_capacity(64);
        // Handle 0 starts with the sentinel edges at indices 0 and 1.
        handle_edges.push(HandleEdges {
            min: [0; 3],
            max: [1; 3],
            min_pos: [0; 3],
            max_pos: [AXIS_SWEEP_SENTINEL; 3],
        });

        let mut plane_pairs_dirty = Vec::with_capacity(64);
        plane_pairs_dirty.push(false);

        let sentinel_edge = Edge {
            pos: AXIS_SWEEP_SENTINEL,
            handle: 0,
        };
        let edges = [
            vec![Edge { pos: 0, handle: 0 }, sentinel_edge],
            vec![Edge { pos: 0, handle: 0 }, sentinel_edge],
            vec![Edge { pos: 0, handle: 0 }, sentinel_edge],
        ];

        Self {
            handles,
            handle_edges,
            edges,
            num_handles: 0,
            free_list: Vec::with_capacity(8),
            next_new_handle: 1,
            world_aabb_min,
            quantize,
            pair_cache: OverlappingPairCache::default(),
            plane_bounds: Vec::new(),
            plane_pairs_dirty,
            any_plane_pairs_dirty: false,
        }
    }

    #[inline]
    pub(super) fn invalidate_plane_pairs(&mut self) {
        self.plane_pairs_dirty.fill(true);
        if let Some(sentinel) = self.plane_pairs_dirty.first_mut() {
            *sentinel = false;
        }
        self.any_plane_pairs_dirty = true;
    }

    pub(super) fn save_snapshot(
        &self,
        dynamic_handles: impl Iterator<Item = usize>,
        dst: &mut AxisSweepSnapshot,
    ) {
        dst.handles_len = self.handles.len();
        dst.num_handles = self.num_handles;
        dst.next_new_handle = self.next_new_handle;
        dst.plane_bounds_len = self.plane_bounds.len();

        dst.free_list.clear();
        dst.free_list.extend_from_slice(&self.free_list);

        dst.dynamic_proxies.clear();
        for handle in dynamic_handles {
            dst.dynamic_proxies.push((handle, self.handles[handle]));
        }

        dst.handle_edges.clear();
        dst.handle_edges.extend_from_slice(&self.handle_edges);

        for (dst_axis, src_axis) in dst.edges.iter_mut().zip(&self.edges) {
            dst_axis.clear();
            dst_axis.extend_from_slice(src_axis);
        }

        self.pair_cache.save_snapshot(&mut dst.pair_cache);
        dst.plane_pairs_dirty.clear();
        dst.plane_pairs_dirty
            .extend_from_slice(&self.plane_pairs_dirty);
        dst.any_plane_pairs_dirty = self.any_plane_pairs_dirty;
    }

    pub(super) fn restore_snapshot(&mut self, src: &AxisSweepSnapshot) {
        assert_eq!(
            self.handles.len(),
            src.handles_len,
            "snapshot restore broadphase handle table length mismatch"
        );
        assert_eq!(
            self.num_handles, src.num_handles,
            "snapshot restore broadphase live handle count mismatch"
        );
        assert_eq!(
            self.next_new_handle, src.next_new_handle,
            "snapshot restore broadphase next handle mismatch"
        );
        assert_eq!(
            self.plane_bounds.len(),
            src.plane_bounds_len,
            "snapshot restore static plane count mismatch"
        );
        assert_eq!(
            self.free_list, src.free_list,
            "snapshot restore broadphase free list mismatch"
        );

        for &(handle, proxy) in &src.dynamic_proxies {
            assert_eq!(
                self.handles[handle].unique_id, proxy.unique_id,
                "snapshot restore broadphase proxy id mismatch at handle {handle}"
            );
            self.handles[handle] = proxy;
        }

        self.handle_edges.clear();
        self.handle_edges.extend_from_slice(&src.handle_edges);

        for (dst_axis, src_axis) in self.edges.iter_mut().zip(&src.edges) {
            dst_axis.clear();
            dst_axis.extend_from_slice(src_axis);
        }

        self.pair_cache
            .restore_snapshot(&src.pair_cache, &self.handles);
        self.plane_pairs_dirty.clear();
        self.plane_pairs_dirty
            .extend_from_slice(&src.plane_pairs_dirty);
        debug_assert_eq!(self.plane_pairs_dirty.len(), self.handles.len());
        self.any_plane_pairs_dirty = src.any_plane_pairs_dirty;
    }

    #[inline]
    pub(super) fn handles(&self) -> &[BroadphaseProxy] {
        &self.handles
    }

    #[inline]
    pub(super) fn proxy(&self, index: usize) -> &BroadphaseProxy {
        &self.handles[index]
    }

    #[inline]
    pub(super) fn proxy_mut(&mut self, index: usize) -> &mut BroadphaseProxy {
        &mut self.handles[index]
    }

    #[inline]
    pub(super) fn retained_pairs(&self) -> &[BroadphasePair] {
        self.pair_cache.retained_pairs()
    }

    /// Add a handle and return its 1-based handle index.
    ///
    /// 1. Quantize
    /// 2. Append the two edges just inside the max sentinel
    /// 3. Sort axes 0 and 1 down without overlap events
    /// 4. Sort axis 2 down with overlap events.
    pub(super) fn add_handle(
        &mut self,
        mut proxy: BroadphaseProxy,
        dispatcher: &mut CollisionDispatcher,
    ) -> usize {
        let handle = self.alloc_handle();
        let handle_index = handle as usize;

        if handle_index >= self.handles.len() {
            self.handles
                .resize(handle_index + 1, BroadphaseProxy::default());
            self.handle_edges
                .resize(handle_index + 1, HandleEdges::default());
            self.plane_pairs_dirty.resize(handle_index + 1, false);
        }

        proxy.unique_id = handle as u32;
        let aabb = proxy.aabb;
        self.handles[handle_index] = proxy;
        self.handle_edges[handle_index] = HandleEdges::default();
        self.plane_pairs_dirty[handle_index] = true;
        self.any_plane_pairs_dirty = true;

        let quantized_min = self.quantize_point(aabb.min, 0);
        let quantized_max = self.quantize_point(aabb.max, 1);
        self.handle_edges[handle_index].min_pos = quantized_min;
        self.handle_edges[handle_index].max_pos = quantized_max;
        let limit = self.num_handles * 2;

        for axis in 0..3 {
            self.handle_edges[0].max[axis] = self.handle_edges[0].max[axis].wrapping_add(2);

            let needed = limit as usize + 2;
            if self.edges[axis].len() < needed {
                self.edges[axis].resize(
                    needed,
                    Edge {
                        pos: AXIS_SWEEP_SENTINEL,
                        handle: 0,
                    },
                );
            }

            // `limit - 1` is the old max sentinel. Move it one slot up and
            // insert the new min/max edges just before it.
            self.edges[axis][limit as usize + 1] = self.edges[axis][limit as usize - 1];
            self.edges[axis][limit as usize - 1] = Edge {
                pos: quantized_min[axis],
                handle,
            };
            self.edges[axis][limit as usize] = Edge {
                pos: quantized_max[axis],
                handle,
            };

            self.handle_edges[handle_index].min[axis] = limit - 1;
            self.handle_edges[handle_index].max[axis] = limit;
        }

        self.sort_added_handle::<0, false>(handle_index, dispatcher);
        self.sort_added_handle::<1, false>(handle_index, dispatcher);
        self.sort_added_handle::<2, true>(handle_index, dispatcher);

        handle_index
    }

    pub(super) fn remove_handle(&mut self, handle: usize) {
        assert!(handle > 0 && handle < self.handles.len());
        self.pair_cache.remove_handle(&self.handles, handle);
        self.handles[handle] = BroadphaseProxy::default();
        self.plane_bounds.retain(|plane| plane.handle != handle);
        self.free_list.push(handle as u16);
        self.num_handles -= 1;

        for edges in &mut self.edges {
            edges.retain(|edge| edge.handle as usize != handle);
        }
        self.rebuild_edge_indices();
        self.handle_edges[handle] = HandleEdges::default();
        self.invalidate_plane_pairs();
    }

    pub(super) fn remove_handles(&mut self, bodies: &[RigidBody]) {
        // Keep the same handle reuse order as reverse single-body removal.
        for body in bodies.iter().rev() {
            let handle = body.get_broadphase_handle();
            self.handles[handle] = BroadphaseProxy::default();
            self.handle_edges[handle] = HandleEdges::default();
            self.free_list.push(handle as u16);
            self.num_handles -= 1;
        }
        self.pair_cache.retain_live_handles(&self.handles);
        self.plane_bounds
            .retain(|plane| self.handles[plane.handle].unique_id != 0);
        for edges in &mut self.edges {
            edges.retain(|edge| {
                edge.handle == 0 || self.handles[edge.handle as usize].unique_id != 0
            });
        }
        self.rebuild_edge_indices();
        self.invalidate_plane_pairs();
    }

    fn rebuild_edge_indices(&mut self) {
        for axis in 0..3 {
            debug_assert_eq!(self.edges[axis].len(), self.num_handles as usize * 2 + 2);
            for (index, edge) in self.edges[axis].iter().enumerate() {
                let edges = &mut self.handle_edges[edge.handle as usize];
                if edge.is_max() {
                    edges.max[axis] = index as u16;
                    edges.max_pos[axis] = edge.pos;
                } else {
                    edges.min[axis] = index as u16;
                    edges.min_pos[axis] = edge.pos;
                }
            }
            self.handle_edges[0].min[axis] = 0;
            self.handle_edges[0].max[axis] = (self.edges[axis].len() - 1) as u16;
            self.handle_edges[0].min_pos[axis] = 0;
            self.handle_edges[0].max_pos[axis] = AXIS_SWEEP_SENTINEL;
        }
    }

    pub(super) fn remap_client_indices(&mut self, removed_body: usize) {
        for proxy in self
            .handles
            .iter_mut()
            .skip(1)
            .filter(|proxy| proxy.unique_id != 0)
        {
            if proxy.client_obj_idx as usize > removed_body {
                proxy.client_obj_idx -= 1;
            }
        }
    }

    /// Update cached bounds and sweep edges for `handle`.
    pub(super) fn set_aabb(
        &mut self,
        handle: usize,
        aabb: Aabb,
        dispatcher: &mut CollisionDispatcher,
    ) {
        self.handles[handle].aabb = aabb;

        let quantized_min = self.quantize_point(aabb.min, 0);
        let quantized_max = self.quantize_point(aabb.max, 1);

        let edges = self.handle_edges[handle];
        debug_assert_eq!(
            self.edges[0][usize::from(edges.min[0])].pos,
            edges.min_pos[0]
        );
        debug_assert_eq!(
            self.edges[0][usize::from(edges.max[0])].pos,
            edges.max_pos[0]
        );
        debug_assert_eq!(
            self.edges[1][usize::from(edges.min[1])].pos,
            edges.min_pos[1]
        );
        debug_assert_eq!(
            self.edges[1][usize::from(edges.max[1])].pos,
            edges.max_pos[1]
        );
        debug_assert_eq!(
            self.edges[2][usize::from(edges.min[2])].pos,
            edges.min_pos[2]
        );
        debug_assert_eq!(
            self.edges[2][usize::from(edges.max[2])].pos,
            edges.max_pos[2]
        );
        if edges.min_pos == quantized_min && edges.max_pos == quantized_max {
            return;
        }

        if edges.min_pos[0] != quantized_min[0] || edges.max_pos[0] != quantized_max[0] {
            self.update_axis::<0>(handle, quantized_min[0], quantized_max[0], dispatcher);
        }
        if edges.min_pos[1] != quantized_min[1] || edges.max_pos[1] != quantized_max[1] {
            self.update_axis::<1>(handle, quantized_min[1], quantized_max[1], dispatcher);
        }
        if edges.min_pos[2] != quantized_min[2] || edges.max_pos[2] != quantized_max[2] {
            self.update_axis::<2>(handle, quantized_min[2], quantized_max[2], dispatcher);
        }

        if (self.handles[handle].collision_filter_group & CollisionFilterGroups::Static as u8) != 0
        {
            self.invalidate_plane_pairs();
        } else {
            self.plane_pairs_dirty[handle] = true;
            self.any_plane_pairs_dirty = true;
        }
    }

    fn sort_added_handle<const AXIS: usize, const UPDATE_OVERLAPS: bool>(
        &mut self,
        handle: usize,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let min_edge = self.handle_edges[handle].min[AXIS];
        self.sort_min_down::<AXIS, UPDATE_OVERLAPS>(min_edge);
        let max_edge = self.handle_edges[handle].max[AXIS];
        self.sort_max_down::<AXIS, UPDATE_OVERLAPS>(max_edge, dispatcher);
    }

    fn update_axis<const AXIS: usize>(
        &mut self,
        handle: usize,
        quantized_min: u16,
        quantized_max: u16,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let min_edge = self.handle_edges[handle].min[AXIS];
        let max_edge = self.handle_edges[handle].max[AXIS];
        let dmin = i32::from(quantized_min) - i32::from(self.edges[AXIS][min_edge as usize].pos);
        let dmax = i32::from(quantized_max) - i32::from(self.edges[AXIS][max_edge as usize].pos);

        if dmin == 0 && dmax == 0 {
            return;
        }
        self.edges[AXIS][min_edge as usize].pos = quantized_min;
        self.edges[AXIS][max_edge as usize].pos = quantized_max;
        self.handle_edges[handle].min_pos[AXIS] = quantized_min;
        self.handle_edges[handle].max_pos[AXIS] = quantized_max;

        // Expand first (add overlaps),
        // then shrink (remove overlaps)
        if dmin < 0 {
            self.sort_min_down::<AXIS, true>(min_edge);
        }
        if dmax > 0 {
            self.sort_max_up::<AXIS, true>(max_edge);
        }
        if dmin > 0 {
            self.sort_min_up::<AXIS, true>(min_edge, dispatcher);
        }
        if dmax < 0 {
            self.sort_max_down::<AXIS, true>(max_edge, dispatcher);
        }
    }

    pub(super) fn cache_exact_plane_bounds(&mut self, handle: usize, exact_aabb: Aabb) {
        let unique_id = self.handles[handle].unique_id;
        let finite = [
            exact_aabb.min.x != f32::MIN || exact_aabb.max.x != f32::MAX,
            exact_aabb.min.y != f32::MIN || exact_aabb.max.y != f32::MAX,
            exact_aabb.min.z != f32::MIN || exact_aabb.max.z != f32::MAX,
        ];
        // A plane shape bounds only its normal axis. Keep the full test for
        // any other shape or an unexpected second finite axis.
        let axis = match finite {
            [true, false, false] => 0,
            [false, true, false] => 1,
            [false, false, true] => 2,
            _ => 3,
        };
        self.plane_bounds.push(PlaneBounds {
            handle,
            unique_id,
            min: self.quantize_point(exact_aabb.min, 0),
            max: self.quantize_point(exact_aabb.max, 1),
            axis,
            table_base: OverlappingPairCache::table_row_base(unique_id as usize),
        });
        self.invalidate_plane_pairs();
    }

    /// Keep the plane's contact threshold for sweep edge events. Use its exact
    /// bounds to retire the pair. Preserve the order of surviving pairs so
    /// retirement does not move an unrelated constraint ahead of another.
    #[inline]
    pub(super) fn reconcile_plane_pairs(
        &mut self,
        dynamics: impl Iterator<Item = usize>,
        dispatcher: &mut CollisionDispatcher,
    ) {
        if !self.any_plane_pairs_dirty || self.plane_bounds.is_empty() {
            return;
        }
        self.reconcile_plane_pairs_dirty(dynamics, dispatcher);
    }

    /// Reconcile dirty dynamic handles against exact static plane bounds.
    ///
    /// `dynamics` must visit every live dynamic handle because
    /// `self.any_plane_pairs_dirty` is cleared unconditionally at entry.
    fn reconcile_plane_pairs_dirty(
        &mut self,
        dynamics: impl Iterator<Item = usize>,
        dispatcher: &mut CollisionDispatcher,
    ) {
        self.any_plane_pairs_dirty = false;

        for dynamic_handle in dynamics {
            if !self.plane_pairs_dirty[dynamic_handle] {
                continue;
            }
            self.plane_pairs_dirty[dynamic_handle] = false;

            let edges = self.handle_edges[dynamic_handle];
            let min = edges.min_pos;
            let max = edges.max_pos;
            debug_assert_eq!(self.edges[0][usize::from(edges.min[0])].pos, min[0]);
            debug_assert_eq!(self.edges[1][usize::from(edges.min[1])].pos, min[1]);
            debug_assert_eq!(self.edges[2][usize::from(edges.min[2])].pos, min[2]);
            debug_assert_eq!(self.edges[0][usize::from(edges.max[0])].pos, max[0]);
            debug_assert_eq!(self.edges[1][usize::from(edges.max[1])].pos, max[1]);
            debug_assert_eq!(self.edges[2][usize::from(edges.max[2])].pos, max[2]);
            let dynamic_id = self.handles[dynamic_handle].unique_id;
            let dynamic_table_base = OverlappingPairCache::table_row_base(dynamic_id as usize);

            // Scan with immutable borrows so `plane_bounds` and `pair_indices`
            // pointers stay in registers on the common zero-mutation tick.
            let pair_cache = &self.pair_cache;
            let first_mismatch = self.plane_bounds.iter().position(|plane| {
                let overlap = plane.overlaps(min, max);
                let pair_index = if dynamic_id >= plane.unique_id {
                    dynamic_table_base + plane.unique_id as usize
                } else {
                    plane.table_base + dynamic_id as usize
                };
                overlap != pair_cache.pair_index_is_set(pair_index)
            });

            if let Some(first_idx) = first_mismatch {
                self.reconcile_plane_pairs_from(dynamic_handle, min, max, first_idx, dispatcher);
            }
        }
    }

    #[cold]
    fn reconcile_plane_pairs_from(
        &mut self,
        dynamic_handle: usize,
        min: [u16; 3],
        max: [u16; 3],
        first_idx: usize,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let dynamic_id = self.handles[dynamic_handle].unique_id;
        let dynamic_table_base = OverlappingPairCache::table_row_base(dynamic_id as usize);

        for index in first_idx..self.plane_bounds.len() {
            let plane = self.plane_bounds[index];
            let overlap = plane.overlaps(min, max);

            // The plane row is fixed. Only the dynamic ID decides which
            // side of the triangular key is the row.
            let pair_index = if dynamic_id >= plane.unique_id {
                dynamic_table_base + plane.unique_id as usize
            } else {
                plane.table_base + dynamic_id as usize
            };
            let present = self.pair_cache.pair_index_is_set(pair_index);

            if overlap && !present {
                self.add_pair(dynamic_handle as u16, plane.handle as u16);
            } else if !overlap && present {
                self.remove_pair_stable(dynamic_handle as u16, plane.handle as u16, dispatcher);
            }
        }
    }

    fn remove_pair_stable(
        &mut self,
        handle_a: u16,
        handle_b: u16,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let a = self.handles[handle_a as usize];
        let b = self.handles[handle_b as usize];
        let (id0, id1) = (a.unique_id.min(b.unique_id), a.unique_id.max(b.unique_id));

        let handles = &self.handles;
        if let Some(pair) = self
            .pair_cache
            .remove_overlapping_pair_stable(handles, id0, id1)
        {
            dispatcher.release_manifold(
                handles[pair.proxy0].client_obj_idx as usize,
                handles[pair.proxy1].client_obj_idx as usize,
            );
        }
    }

    pub(super) fn process_all_overlapping_pairs<T>(
        &mut self,
        collision_objs: &[RigidBody],
        dispatcher: &mut CollisionDispatcher,
        ball_only_ball_idx: Option<usize>,
        contact_added_callback: &mut T,
    ) where
        T: ContactAddedCallback,
    {
        self.pair_cache.process_all_overlapping_pairs(
            collision_objs,
            dispatcher,
            &self.handles,
            ball_only_ball_idx,
            contact_added_callback,
        );
    }

    fn alloc_handle(&mut self) -> u16 {
        let handle = if let Some(handle) = self.free_list.pop() {
            handle
        } else {
            let handle = self.next_new_handle;
            assert!(
                handle <= AXIS_SWEEP_MAX_HANDLES,
                "axis sweep handle capacity exceeded: {} > {}",
                handle,
                AXIS_SWEEP_MAX_HANDLES
            );
            self.next_new_handle += 1;
            handle
        };

        self.num_handles += 1;
        handle
    }

    #[inline(always)]
    fn quantize_point(&self, point: Vec3A, is_max: u16) -> [u16; 3] {
        let scaled = (point - self.world_aabb_min) * self.quantize;
        let clamped = Vec3A::select(
            scaled.cmpge(Vec3A::ZERO),
            scaled.min(Vec3A::splat(AXIS_SWEEP_SENTINEL as f32)),
            Vec3A::ZERO,
        );

        let quantized = unsafe {
            [
                clamped.x.to_int_unchecked::<i32>() as u16,
                clamped.y.to_int_unchecked::<i32>() as u16,
                clamped.z.to_int_unchecked::<i32>() as u16,
            ]
        };
        quantized.map(|value| (value & AXIS_SWEEP_HANDLE_MASK) | is_max)
    }

    /// Compare the sorted edge indices, not the quantized positions. Touching counts as overlap.
    fn test_overlap_2d(&self, handle_a: u16, handle_b: u16, axis: usize) -> bool {
        let axis1 = (1usize << axis) & 3;
        let axis2 = (1usize << axis1) & 3;
        let a = &self.handle_edges[handle_a as usize];
        let b = &self.handle_edges[handle_b as usize];

        !(a.max[axis1] < b.min[axis1]
            || b.max[axis1] < a.min[axis1]
            || a.max[axis2] < b.min[axis2]
            || b.max[axis2] < a.min[axis2])
    }

    fn add_pair(&mut self, handle_a: u16, handle_b: u16) {
        let a = &self.handles[handle_a as usize];
        let b = &self.handles[handle_b as usize];
        self.pair_cache
            .add_overlapping_pair(a, handle_a as usize, b, handle_b as usize);
    }

    fn remove_pair(&mut self, handle_a: u16, handle_b: u16, dispatcher: &mut CollisionDispatcher) {
        let a = self.handles[handle_a as usize];
        let b = self.handles[handle_b as usize];
        let (id0, id1) = (a.unique_id.min(b.unique_id), a.unique_id.max(b.unique_id));

        let handles = &self.handles;
        if let Some(pair) = self.pair_cache.remove_overlapping_pair(handles, id0, id1) {
            dispatcher.release_manifold(
                handles[pair.proxy0].client_obj_idx as usize,
                handles[pair.proxy1].client_obj_idx as usize,
            );
        }
    }

    /// A min edge moving down only adds overlaps.
    fn sort_min_down<const AXIS: usize, const UPDATE_OVERLAPS: bool>(&mut self, edge: u16) {
        let axis = AXIS;
        let mut index = edge as usize;
        let moving_handle = self.edges[axis][index].handle;

        while index > 0 && self.edges[axis][index].pos < self.edges[axis][index - 1].pos {
            let previous = self.edges[axis][index - 1];
            let previous_handle = previous.handle;

            if previous.is_max() {
                if UPDATE_OVERLAPS && self.test_overlap_2d(moving_handle, previous_handle, axis) {
                    self.add_pair(moving_handle, previous_handle);
                }
                self.handle_edges[previous_handle as usize].max[axis] =
                    self.handle_edges[previous_handle as usize].max[axis].wrapping_add(1);
            } else {
                self.handle_edges[previous_handle as usize].min[axis] =
                    self.handle_edges[previous_handle as usize].min[axis].wrapping_add(1);
            }

            self.handle_edges[moving_handle as usize].min[axis] =
                self.handle_edges[moving_handle as usize].min[axis].wrapping_sub(1);

            self.edges[axis].swap(index, index - 1);
            index -= 1;
        }
    }

    /// A max edge moving up only adds overlaps.
    fn sort_max_up<const AXIS: usize, const UPDATE_OVERLAPS: bool>(&mut self, edge: u16) {
        let axis = AXIS;
        let mut index = edge as usize;
        let moving_handle = self.edges[axis][index].handle;
        let len = self.edges[axis].len();

        while index + 1 < len
            && self.edges[axis][index + 1].handle != 0
            && self.edges[axis][index].pos >= self.edges[axis][index + 1].pos
        {
            let next = self.edges[axis][index + 1];
            let next_handle = next.handle;

            if !next.is_max() {
                if UPDATE_OVERLAPS && self.test_overlap_2d(moving_handle, next_handle, axis) {
                    self.add_pair(moving_handle, next_handle);
                }
                self.handle_edges[next_handle as usize].min[axis] =
                    self.handle_edges[next_handle as usize].min[axis].wrapping_sub(1);
            } else {
                self.handle_edges[next_handle as usize].max[axis] =
                    self.handle_edges[next_handle as usize].max[axis].wrapping_sub(1);
            }

            self.handle_edges[moving_handle as usize].max[axis] =
                self.handle_edges[moving_handle as usize].max[axis].wrapping_add(1);

            self.edges[axis].swap(index, index + 1);
            index += 1;
        }
    }

    /// A min edge moving up only removes overlaps.
    fn sort_min_up<const AXIS: usize, const UPDATE_OVERLAPS: bool>(
        &mut self,
        edge: u16,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let axis = AXIS;
        let mut index = edge as usize;
        let moving_handle = self.edges[axis][index].handle;
        let len = self.edges[axis].len();

        while index + 1 < len
            && self.edges[axis][index + 1].handle != 0
            && self.edges[axis][index].pos >= self.edges[axis][index + 1].pos
        {
            let next = self.edges[axis][index + 1];
            let next_handle = next.handle;

            if next.is_max() {
                if UPDATE_OVERLAPS && self.test_overlap_2d(moving_handle, next_handle, axis) {
                    self.remove_pair(moving_handle, next_handle, dispatcher);
                }
                self.handle_edges[next_handle as usize].max[axis] =
                    self.handle_edges[next_handle as usize].max[axis].wrapping_sub(1);
            } else {
                self.handle_edges[next_handle as usize].min[axis] =
                    self.handle_edges[next_handle as usize].min[axis].wrapping_sub(1);
            }

            self.handle_edges[moving_handle as usize].min[axis] =
                self.handle_edges[moving_handle as usize].min[axis].wrapping_add(1);

            self.edges[axis].swap(index, index + 1);
            index += 1;
        }
    }

    /// A max edge moving down only removes overlaps.
    fn sort_max_down<const AXIS: usize, const UPDATE_OVERLAPS: bool>(
        &mut self,
        edge: u16,
        dispatcher: &mut CollisionDispatcher,
    ) {
        let axis = AXIS;
        let mut index = edge as usize;
        let moving_handle = self.edges[axis][index].handle;

        while index > 0 && self.edges[axis][index].pos < self.edges[axis][index - 1].pos {
            let previous = self.edges[axis][index - 1];
            let previous_handle = previous.handle;

            if !previous.is_max() {
                if UPDATE_OVERLAPS && self.test_overlap_2d(moving_handle, previous_handle, axis) {
                    self.remove_pair(moving_handle, previous_handle, dispatcher);
                }
                self.handle_edges[previous_handle as usize].min[axis] =
                    self.handle_edges[previous_handle as usize].min[axis].wrapping_add(1);
            } else {
                self.handle_edges[previous_handle as usize].max[axis] =
                    self.handle_edges[previous_handle as usize].max[axis].wrapping_add(1);
            }

            self.handle_edges[moving_handle as usize].max[axis] =
                self.handle_edges[moving_handle as usize].max[axis].wrapping_sub(1);

            self.edges[axis].swap(index, index - 1);
            index -= 1;
        }
    }
}
