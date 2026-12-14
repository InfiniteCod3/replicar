//! Pure-Rust, zero-allocation, IEEE `f32` bit-exact single-car Soccar boost-pad tracker
//! matching RocketSim 0.4.0 (`BoostPadGrid`).
//!
//! Key `BoostPadGrid` invariants preserved here:
//! - 28 small (`z = 70`, cooldown `4 s`, `+12`) and 6 big (`z = 73`, cooldown `10 s`, `+100`) pads
//!   sorted by `(pos.y, pos.x)` via `f32::total_cmp` (`max_pad_z = 168.0 UU`).
//! - Render-frame sample `car_samples[0]` updates every tick (even when `pos.z > max_pad_z` or
//!   demoed), reusing `last_end_quantized` when `last_end_uu == tick_start_pos` and capping swept
//!   continuation to `240.0 UU` in Bullet space.
//! - Retained pad membership is rechecked before discovery without the `max_pad_z` gate via
//!   cylinder overlap or 15-axis OBB SAT; duplicate restored memberships collapse to the lowest
//!   still-overlapping pad index on the next tick.
//! - Swept discovery requires horizontal travel (`dx^2 + dy^2 >= 1e-12` BT²), visits candidates in
//!   exact SAH BVH left-to-right DFS pre-order, and acquires even at `boost == 100.0` or while on
//!   cooldown (for mid-overlap drain and respawn pickups).
//! - Cooldowns are tracked lazily from `gave_boost_rel` with the pre-increment `+0.5 * TICK_TIME`
//!   guard (first re-award at tick `481` small / `1201` big), and pickups accumulate onto the
//!   reconciled internal `0..1` `boost_amount` fraction before scaling to `0..100`.

use std::cmp::Ordering;
use std::sync::OnceLock;

use glam::{Mat3A, Vec3A, Vec4};
#[cfg(test)]
use rocketsim::BoostPadState;
use rocketsim::consts::{BT_TO_UU, TICK_RATE, TICK_TIME, UU_TO_BT, boost_pads, car as car_consts};
use rocketsim::fast_support::position_uu;
use rocketsim::shared::Aabb;
use rocketsim::{BoostPadConfig, CarBodyConfig, CarState, GameMode};

/// Number of boost pads in default RocketSim Soccar (`28` small + `6` big).
pub(crate) const SOCCAR_NUM_PADS: usize = 34;

// Constants mirrored from `rocketsim-0.4.0/src/sim/consts.rs`.
const SWEEP_HALF_HEIGHT: f32 = 96.0;
const SWEEP_HALF_HEIGHT_BT: f32 = SWEEP_HALF_HEIGHT * UU_TO_BT;
const SWEEP_CENTER_OFFSET_BIG: f32 = 1.0;
const SWEEP_CENTER_OFFSET_SMALL: f32 = 5.92;
const MAX_SWEEP_TRAVEL: f32 = 240.0;
const MAX_SWEEP_TRAVEL_BT: f32 = MAX_SWEEP_TRAVEL * UU_TO_BT;
const MAX_SWEEP_TRAVEL_SQ_BT: f32 = MAX_SWEEP_TRAVEL_BT * MAX_SWEEP_TRAVEL_BT;

const MAX_BOOST: f32 = car_consts::boost::MAX;
const MAX_BOOST_AMOUNT: f32 = MAX_BOOST / 100.0;
const MAX_COOLDOWN: [f32; 2] = [boost_pads::COOLDOWN_SMALL, boost_pads::COOLDOWN_BIG];
const BOOST_AMOUNT_FRAC: [f32; 2] = [
    boost_pads::BOOST_AMOUNT_SMALL / 100.0,
    boost_pads::BOOST_AMOUNT_BIG / 100.0,
];
/// Highest leaf AABB Z across all 34 Soccar pads (`73.0 + CYL_HEIGHT = 168.0 UU`).
const MAX_PAD_Z: f32 = 73.0 + boost_pads::CYL_HEIGHT;

const NO_PICKUP_REL: i16 = i16::MIN;
const REBASE_TICK_OFFSET: u16 = 30_000;
/// Strictly past big-pad full respawn (`1201` ticks including the `+0.5 * TICK_TIME` guard).
const EXPIRE_COOLDOWN_TICKS: i32 = 1205;

const FLAG_FRAME_VALID: u8 = 0b001;
const FLAG_LAST_END_VALID: u8 = 0b010;
const FLAG_PICKED_UP_ANY: u8 = 0b100;

const SAH_BINS: usize = 4;
/// Upper bound on 4-lane leaf chunks across 4 contiguous root BVH groups (`<= (34 + 4*3)/4 = 11`).
const MAX_LEAF_CHUNKS: usize = 12;

#[derive(Clone, Copy, Debug)]
struct PadGeom {
    config: BoostPadConfig,
    cyl_radius_sq: f32,
    cyl_radius_bt: f32,
    sweep_center_bt: Vec3A,
    pad_half: Vec3A,
    aabb: Aabb,
}

impl PadGeom {
    fn new(config: BoostPadConfig) -> Self {
        let (box_radius, cyl_radius, sweep_offset) = if config.is_big {
            (
                boost_pads::BOX_RAD_BIG,
                boost_pads::CYL_RAD_BIG,
                SWEEP_CENTER_OFFSET_BIG,
            )
        } else {
            (
                boost_pads::BOX_RAD_SMALL,
                boost_pads::CYL_RAD_SMALL,
                SWEEP_CENTER_OFFSET_SMALL,
            )
        };
        let extent = Vec3A::new(cyl_radius, cyl_radius, boost_pads::CYL_HEIGHT);
        let aabb = Aabb::new(config.pos - extent, config.pos + extent);

        Self {
            config,
            cyl_radius_sq: cyl_radius.powi(2),
            cyl_radius_bt: cyl_radius * UU_TO_BT,
            sweep_center_bt: Vec3A::new(
                config.pos.x * UU_TO_BT,
                config.pos.y * UU_TO_BT,
                (config.pos.z - sweep_offset) * UU_TO_BT,
            ),
            pad_half: Vec3A::new(box_radius, box_radius, boost_pads::BOX_HEIGHT),
            aabb,
        }
    }

    #[inline(always)]
    const fn class_index(&self) -> usize {
        self.config.is_big as usize
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct AabbChunk4 {
    min_x: Vec4,
    min_y: Vec4,
    min_z: Vec4,
    max_x: Vec4,
    max_y: Vec4,
    max_z: Vec4,
    pad_idx: [u8; 4],
    valid_mask: u32,
}

impl AabbChunk4 {
    fn set_lane(&mut self, lane: usize, aabb: Aabb, pad_idx: u8) {
        self.min_x[lane] = aabb.min.x;
        self.min_y[lane] = aabb.min.y;
        self.min_z[lane] = aabb.min.z;
        self.max_x[lane] = aabb.max.x;
        self.max_y[lane] = aabb.max.y;
        self.max_z[lane] = aabb.max.z;
        self.pad_idx[lane] = pad_idx;
        self.valid_mask |= 1u32 << lane;
    }

    #[inline(always)]
    fn intersection_mask(&self, aabb: &Aabb) -> u32 {
        let overlap = self.min_x.cmple(Vec4::splat(aabb.max.x))
            & self.max_x.cmpge(Vec4::splat(aabb.min.x))
            & self.min_y.cmple(Vec4::splat(aabb.max.y))
            & self.max_y.cmpge(Vec4::splat(aabb.min.y))
            & self.min_z.cmple(Vec4::splat(aabb.max.z))
            & self.max_z.cmpge(Vec4::splat(aabb.min.z));
        overlap.bitmask() & self.valid_mask
    }
}

struct SoccarPadLayout {
    pads: [PadGeom; SOCCAR_NUM_PADS],
    root_groups: AabbChunk4,
    group_chunk_ranges: [(u8, u8); 4],
    leaf_chunks: [AabbChunk4; MAX_LEAF_CHUNKS],
    max_pad_z: f32,
}

impl SoccarPadLayout {
    /// Returns the first pad in RocketSim's SAH BVH DFS pre-order whose leaf AABB overlaps
    /// `car_aabb` and whose Bullet sweep cylinder intersects `[from_bt, to_bt]`.
    #[inline]
    fn find_swept_pad(&self, car_aabb: &Aabb, from_bt: Vec3A, to_bt: Vec3A) -> Option<usize> {
        let mut group_mask = self.root_groups.intersection_mask(car_aabb);
        while group_mask != 0 {
            let group = group_mask.trailing_zeros() as usize;
            group_mask &= group_mask - 1;
            let (start, end) = self.group_chunk_ranges[group];
            for chunk in &self.leaf_chunks[usize::from(start)..usize::from(end)] {
                let mut hit_mask = chunk.intersection_mask(car_aabb);
                while hit_mask != 0 {
                    let lane = hit_mask.trailing_zeros() as usize;
                    hit_mask &= hit_mask - 1;
                    let pad_idx = usize::from(chunk.pad_idx[lane]);
                    if sweep_hits_cylinder(&self.pads[pad_idx], from_bt, to_bt) {
                        return Some(pad_idx);
                    }
                }
            }
        }
        None
    }
}

/// Mirrors `rocketsim::shared::bvh::Tree::calc_sah_split` so leaf traversal order matches
/// `BoostPadGeometry::default_for(GameMode::Soccar)` bit-for-bit.
fn calc_sah_split(nodes: &mut [(Aabb, usize)], start_idx: usize, end_idx: usize) -> usize {
    let count = end_idx - start_idx;
    debug_assert!(count >= 2);
    if count == 2 {
        return start_idx + 1;
    }

    let (cmin, cmax) = nodes[start_idx..end_idx]
        .iter()
        .map(|(aabb, _)| aabb.center())
        .fold(
            (Vec3A::splat(f32::INFINITY), Vec3A::splat(f32::NEG_INFINITY)),
            |(min_acc, max_acc), c| (min_acc.min(c), max_acc.max(c)),
        );
    let extents = (cmax - cmin).to_array();

    let mut best_axis = None;
    let mut best_cost = f32::INFINITY;
    let mut best_bin = 0;

    for (axis, extent) in extents.into_iter().enumerate() {
        if extent <= f32::EPSILON {
            continue;
        }

        let mut bin_counts = [0usize; SAH_BINS];
        let mut bin_bounds = [Aabb::ZERO; SAH_BINS];

        let scale = (SAH_BINS - 1) as f32 / extent;
        for &(aabb, _) in &nodes[start_idx..end_idx] {
            let c = aabb.center();
            let idx = ((c[axis] - cmin[axis]) * scale).clamp(0.0, (SAH_BINS - 1) as f32) as usize;
            if bin_counts[idx] == 0 {
                bin_bounds[idx] = aabb;
            } else {
                bin_bounds[idx] += aabb;
            }
            bin_counts[idx] += 1;
        }

        let mut prefix_area = [0.0f32; SAH_BINS];
        let mut prefix_count = [0usize; SAH_BINS];
        let mut running_aabb = Aabb::ZERO;
        let mut running_count = 0usize;
        for i in 0..SAH_BINS {
            if bin_counts[i] > 0 {
                running_aabb += bin_bounds[i];
                running_count += bin_counts[i];
            }
            prefix_area[i] = running_aabb.area();
            prefix_count[i] = running_count;
        }

        let mut suffix_area = [0.0f32; SAH_BINS];
        let mut suffix_count = [0usize; SAH_BINS];
        running_aabb = Aabb::ZERO;
        running_count = 0;
        for i in (0..SAH_BINS).rev() {
            if bin_counts[i] > 0 {
                running_aabb += bin_bounds[i];
                running_count += bin_counts[i];
            }
            suffix_area[i] = running_aabb.area();
            suffix_count[i] = running_count;
        }

        for (i, (nl, nr)) in prefix_count
            .into_iter()
            .zip(suffix_count.into_iter().skip(1))
            .enumerate()
        {
            if nl == 0 || nr == 0 {
                continue;
            }
            let cost = prefix_area[i] * nl as f32 + suffix_area[i + 1] * nr as f32;
            if cost < best_cost {
                best_cost = cost;
                best_axis = Some(axis);
                best_bin = i;
            }
        }
    }

    let axis = best_axis.expect("non-degenerate Soccar boost-pad bounds");
    let split_value = cmin[axis] + extents[axis] * ((best_bin + 1) as f32) / (SAH_BINS as f32);
    let mut mid = start_idx;
    for i in start_idx..end_idx {
        let c = nodes[i].0.center();
        if c[axis] <= split_value {
            if i != mid {
                nodes.swap(i, mid);
            }
            mid += 1;
        }
    }
    mid
}

struct BinNode {
    start: usize,
    end: usize,
    left: usize,
    right: usize,
}

fn build_binary_sah(
    nodes: &mut [(Aabb, usize)],
    start: usize,
    end: usize,
    out: &mut Vec<BinNode>,
) -> usize {
    let idx = out.len();
    if end - start == 1 {
        out.push(BinNode {
            start,
            end,
            left: usize::MAX,
            right: usize::MAX,
        });
        return idx;
    }
    let mid = calc_sah_split(nodes, start, end);
    out.push(BinNode {
        start,
        end,
        left: 0,
        right: 0,
    });
    let left = build_binary_sah(nodes, start, mid, out);
    let right = build_binary_sah(nodes, mid, end, out);
    out[idx].left = left;
    out[idx].right = right;
    idx
}

fn build_soccar_layout() -> SoccarPadLayout {
    let small = boost_pads::get_locations(GameMode::Soccar, false);
    let big = boost_pads::get_locations(GameMode::Soccar, true);
    let mut pad_vec = Vec::with_capacity(SOCCAR_NUM_PADS);
    for &pos in small {
        pad_vec.push(PadGeom::new(BoostPadConfig { pos, is_big: false }));
    }
    for &pos in big {
        pad_vec.push(PadGeom::new(BoostPadConfig { pos, is_big: true }));
    }
    pad_vec.sort_by(|a, b| {
        let a_pos = a.config.pos;
        let b_pos = b.config.pos;
        match a_pos.y.total_cmp(&b_pos.y) {
            Ordering::Equal => a_pos.x.total_cmp(&b_pos.x),
            other => other,
        }
    });
    let pads: [PadGeom; SOCCAR_NUM_PADS] = pad_vec
        .try_into()
        .expect("Soccar layout must contain exactly 34 boost pads");

    let mut all_aabb = pads[0].aabb;
    for pad in &pads[1..] {
        all_aabb = all_aabb.combine(&pad.aabb);
    }
    debug_assert_eq!(all_aabb.max.z.to_bits(), MAX_PAD_Z.to_bits());

    let mut leaves: [(Aabb, usize); SOCCAR_NUM_PADS] = std::array::from_fn(|i| (pads[i].aabb, i));
    let mut bin_nodes = Vec::with_capacity(2 * SOCCAR_NUM_PADS);
    let root = build_binary_sah(&mut leaves, 0, SOCCAR_NUM_PADS, &mut bin_nodes);

    // Expand root into 4 spatially disjoint subtrees while preserving exact DFS pre-order.
    let mut frontier = vec![root];
    while frontier.len() < 4 {
        let Some((slot, _)) = frontier
            .iter()
            .enumerate()
            .filter_map(|(slot, &node_idx)| {
                let n = &bin_nodes[node_idx];
                (n.left != usize::MAX).then_some((slot, n.end - n.start))
            })
            .max_by_key(|&(_, count)| count)
        else {
            break;
        };
        let n = &bin_nodes[frontier[slot]];
        frontier.splice(slot..=slot, [n.left, n.right]);
    }

    let mut root_groups = AabbChunk4::default();
    let mut group_chunk_ranges = [(0u8, 0u8); 4];
    let mut leaf_chunks = [AabbChunk4::default(); MAX_LEAF_CHUNKS];
    let mut chunk_cursor = 0usize;

    for (group, &node_idx) in frontier.iter().enumerate() {
        let span = &leaves[bin_nodes[node_idx].start..bin_nodes[node_idx].end];
        let mut group_aabb = span[0].0;
        for &(leaf_aabb, _) in &span[1..] {
            group_aabb += leaf_aabb;
        }
        root_groups.set_lane(group, group_aabb, group as u8);

        let chunk_start = chunk_cursor;
        for group_slice in span.chunks(4) {
            let mut chunk = AabbChunk4::default();
            for (lane, &(leaf_aabb, pad_idx)) in group_slice.iter().enumerate() {
                chunk.set_lane(lane, leaf_aabb, pad_idx as u8);
            }
            leaf_chunks[chunk_cursor] = chunk;
            chunk_cursor += 1;
        }
        group_chunk_ranges[group] = (chunk_start as u8, chunk_cursor as u8);
    }

    SoccarPadLayout {
        pads,
        root_groups,
        group_chunk_ranges,
        leaf_chunks,
        max_pad_z: all_aabb.max.z,
    }
}

#[inline]
fn soccar_layout() -> &'static SoccarPadLayout {
    static LAYOUT: OnceLock<SoccarPadLayout> = OnceLock::new();
    LAYOUT.get_or_init(build_soccar_layout)
}

/// Returns the 34 default Soccar boost-pad configs in RocketSim (`Y`, then `X`) order.
#[cfg(test)]
#[must_use]
fn soccar_pad_configs() -> [BoostPadConfig; SOCCAR_NUM_PADS] {
    let layout = soccar_layout();
    std::array::from_fn(|i| layout.pads[i].config)
}

/// Replicates `rocketsim::sim::boost_pad::boost_pad_grid::sweep_hits_cylinder` verbatim.
#[inline]
fn sweep_hits_cylinder(pad: &PadGeom, from_bt: Vec3A, to_bt: Vec3A) -> bool {
    let center = pad.sweep_center_bt;
    let radius_bt = pad.cyl_radius_bt;
    let half_z_bt = SWEEP_HALF_HEIGHT_BT;

    let mut s0 = 0.0f32;
    let mut s1 = 1.0f32;
    let z0 = from_bt.z - center.z;
    let dz = to_bt.z - from_bt.z;
    if dz.abs() < 1e-7 {
        if z0.abs() >= half_z_bt {
            return false;
        }
    } else {
        let ta = (-half_z_bt - z0) / dz;
        let tb = (half_z_bt - z0) / dz;
        s0 = s0.max(ta.min(tb));
        s1 = s1.min(ta.max(tb));
    }

    let ax = from_bt.x - center.x;
    let ay = from_bt.y - center.y;
    let dx = to_bt.x - from_bt.x;
    let dy = to_bt.y - from_bt.y;
    let a = dx * dx + dy * dy;
    let b = ax * dx + ay * dy;
    let c = ax * ax + ay * ay - radius_bt * radius_bt;
    if a < 1e-12 {
        return false;
    }
    let disc = b * b - a * c;
    if disc <= 0.0 {
        return false;
    }
    let root = disc.sqrt();
    let enter = s0.max((-b - root) / a);
    enter < s1.min((-b + root) / a)
}

/// Replicates `rocketsim::sim::boost_pad::boost_pad_grid::overlaps_values` verbatim.
#[inline]
fn overlaps_values(pad: &PadGeom, pos: Vec3A) -> bool {
    let pad_pos = pad.config.pos;
    let dist_sq_2d = pad_pos.truncate().distance_squared(pos.truncate());
    dist_sq_2d < pad.cyl_radius_sq && (pos.z - pad_pos.z).abs() <= boost_pads::CYL_HEIGHT
}

/// Replicates `rocketsim::sim::boost_pad::boost_pad_grid::hitbox_overlaps_pad_box` verbatim.
fn hitbox_overlaps_pad_box(
    pad: &PadGeom,
    car_center: Vec3A,
    rot: Mat3A,
    config: CarBodyConfig,
) -> bool {
    let center = car_center + rot * config.hitbox_pos_offset();
    let car_axes = [rot.x_axis, rot.y_axis, rot.z_axis];
    let car_half = config.hitbox_size() * 0.5;
    let pad_half = pad.pad_half;
    let delta = center - pad.config.pos;
    let world_axes = [Vec3A::X, Vec3A::Y, Vec3A::Z];

    for axis in world_axes
        .into_iter()
        .chain(car_axes)
        .chain(car_axes.into_iter().flat_map(|car_axis| {
            world_axes
                .into_iter()
                .map(move |world_axis| car_axis.cross(world_axis))
        }))
    {
        if axis.length_squared() <= f32::EPSILON {
            continue;
        }

        let pad_radius = pad_half.dot(Vec3A::new(
            world_axes[0].dot(axis).abs(),
            world_axes[1].dot(axis).abs(),
            world_axes[2].dot(axis).abs(),
        ));
        let car_radius = car_half.dot(Vec3A::new(
            car_axes[0].dot(axis).abs(),
            car_axes[1].dot(axis).abs(),
            car_axes[2].dot(axis).abs(),
        ));
        if delta.dot(axis).abs() > pad_radius + car_radius {
            return false;
        }
    }

    true
}

/// Replicates `CarState::car_boost_amount` reconciliation (`0..1` fraction vs public `0..100`).
#[inline]
fn reconcile_boost_amount(stored_amount: f32, public_boost: f32) -> f32 {
    if stored_amount * 100.0 == public_boost {
        stored_amount
    } else {
        public_boost / 100.0
    }
}

/// Encodes a cooldown in seconds as a tick offset relative to the current `gave_boost_rel` epoch.
#[inline]
fn encode_cooldown_rel(cooldown: f32, class: usize, tick_offset: u16) -> i16 {
    if cooldown > 0.0 {
        let max_cooldown = MAX_COOLDOWN[class];
        let time_since_pickup = (max_cooldown - cooldown).max(0.0);
        let ticks_since_pickup = (time_since_pickup * TICK_RATE).round() as i32;
        (i32::from(tick_offset) - ticks_since_pickup) as i16
    } else {
        NO_PICKUP_REL
    }
}

/// Compact (`<= 128` bytes, `Copy`, zero-allocation) single-car Soccar 34-pad tracker matching
/// RocketSim 0.4.0's default-mutator `BoostPadGrid` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastBoostPads {
    /// Current arena tick count (matches `Arena::tick_count()` before each `step_tick`).
    #[cfg(test)]
    arena_tick: u64,
    /// Bit `i` (`0..34`) is set iff car `0` is in `touching_car_idxs[i]`.
    touching_mask: u64,
    /// Previous render-frame sample position in Bullet units (`CarPadSample::frame_bt`).
    frame_bt: [f32; 3],
    /// Last processed tick-end car position in Unreal units (`CarPadSample::last_end_uu`).
    last_end_uu: [f32; 3],
    /// UE3-quantized `last_end_uu` (`CarPadSample::last_end_quantized`).
    last_end_quantized: [f32; 3],
    /// Per-pad pickup tick relative to `(arena_tick - tick_offset)`, or `NO_PICKUP_REL`.
    gave_boost_rel: [i16; SOCCAR_NUM_PADS],
    /// Elapsed ticks in the current `gave_boost_rel` epoch (`0..=REBASE_TICK_OFFSET`).
    tick_offset: u16,
    /// Packed `FLAG_FRAME_VALID | FLAG_LAST_END_VALID | FLAG_PICKED_UP_ANY`.
    flags: u8,
}

const _: () = assert!(std::mem::size_of::<FastBoostPads>() <= 128);

impl FastBoostPads {
    /// Constructs a tracker for default Soccar mutators seeded from 34 pad cooldowns (seconds),
    /// matching `TrajArena`'s `seed_car_state(0, car)` + `set_boost_pad_state(i, default{cooldown})`
    /// + `refresh_car_sticky_gate(0)` initialization (empty pad membership, cleared car sample).
    ///
    /// Returns `None` if `cooldowns.len() != 34`, any cooldown or car/hitbox input is non-finite,
    /// or `body_cfg.hitbox_size()` has a negative component.
    #[must_use]
    pub(crate) fn new_soccar_from_cooldowns(
        cooldowns: &[f32],
        arena_tick: u64,
        car: &CarState,
        body_cfg: CarBodyConfig,
    ) -> Option<Self> {
        if cooldowns.len() != SOCCAR_NUM_PADS {
            return None;
        }
        let rot = car.phys.rot_mat;
        let hitbox_size = body_cfg.hitbox_size();
        if !car.phys.pos.is_finite()
            || !car.phys.vel.is_finite()
            || !car.phys.ang_vel.is_finite()
            || !rot.x_axis.is_finite()
            || !rot.y_axis.is_finite()
            || !rot.z_axis.is_finite()
            || !car.boost.is_finite()
            || !hitbox_size.is_finite()
            || !hitbox_size.cmpge(Vec3A::ZERO).all()
            || !body_cfg.hitbox_pos_offset().is_finite()
        {
            return None;
        }

        let layout = soccar_layout();
        let mut gave_boost_rel = [NO_PICKUP_REL; SOCCAR_NUM_PADS];
        for (idx, &cd) in cooldowns.iter().enumerate() {
            if !cd.is_finite() {
                return None;
            }
            gave_boost_rel[idx] = encode_cooldown_rel(cd, layout.pads[idx].class_index(), 0);
        }

        #[cfg(not(test))]
        let _ = arena_tick;
        Some(Self {
            #[cfg(test)]
            arena_tick,
            touching_mask: 0,
            frame_bt: [0.0; 3],
            last_end_uu: [0.0; 3],
            last_end_quantized: [0.0; 3],
            gave_boost_rel,
            tick_offset: 0,
            flags: 0,
        })
    }

    /// Constructs a tracker from 34 full [`BoostPadState`] snapshots (restoring both cooldowns and
    /// car-`0` pad memberships with RocketSim's deduplication, invalid-index filtering, and
    /// duplicate-pad resolution rules).
    ///
    /// Returns `None` if `states.len() != 34` or any cooldown is non-finite.
    #[cfg(test)]
    #[must_use]
    fn new_from_states(states: &[BoostPadState], arena_tick: u64) -> Option<Self> {
        if states.len() != SOCCAR_NUM_PADS {
            return None;
        }
        let layout = soccar_layout();
        let mut gave_boost_rel = [NO_PICKUP_REL; SOCCAR_NUM_PADS];
        let mut touching_mask = 0u64;
        for (idx, state) in states.iter().enumerate() {
            if !state.cooldown.is_finite() {
                return None;
            }
            if state.touching_car_idxs.contains(&0) {
                touching_mask |= 1u64 << idx;
            }
            gave_boost_rel[idx] =
                encode_cooldown_rel(state.cooldown, layout.pads[idx].class_index(), 0);
        }

        Some(Self {
            arena_tick,
            touching_mask,
            frame_bt: [0.0; 3],
            last_end_uu: [0.0; 3],
            last_end_quantized: [0.0; 3],
            gave_boost_rel,
            tick_offset: 0,
            flags: 0,
        })
    }

    /// Mirrors `Arena::set_boost_pad_state(idx, state)` for a 1-car arena. Leaves the retained
    /// car sample untouched.
    #[cfg(test)]
    fn set_pad_state(&mut self, idx: usize, state: &BoostPadState) {
        let class = soccar_layout().pads[idx].class_index();
        self.gave_boost_rel[idx] = encode_cooldown_rel(state.cooldown, class, self.tick_offset);
        let bit = 1u64 << idx;
        if state.touching_car_idxs.contains(&0) {
            self.touching_mask |= bit;
        } else {
            self.touching_mask &= !bit;
        }
    }

    /// Mirrors `BoostPadGrid::reset()` (called by `Arena::reset_to_random_kickoff`). Keeps
    /// `arena_tick` unchanged.
    #[cfg(test)]
    fn reset(&mut self) {
        self.touching_mask = 0;
        self.frame_bt = [0.0; 3];
        self.last_end_uu = [0.0; 3];
        self.last_end_quantized = [0.0; 3];
        self.gave_boost_rel.fill(NO_PICKUP_REL);
        self.tick_offset = 0;
        self.flags = 0;
    }

    /// Exact single-car match to `BoostPadGrid::snapped_end_position(0, pos_uu)` for
    /// `prepare_tick_start`.
    #[inline]
    #[must_use]
    pub(crate) fn snapped_end_position(&self, pos_uu: Vec3A) -> Option<Vec3A> {
        ((self.flags & FLAG_LAST_END_VALID) != 0 && Vec3A::from(self.last_end_uu) == pos_uu)
            .then(|| Vec3A::from(self.last_end_quantized))
    }

    /// Runs RocketSim 0.4.0's post-physics boost-pad membership update, single-car boost award,
    /// and `arena_tick += 1`.
    ///
    /// Pass `tick_start_pos_uu` captured from `car.phys.pos` *before* stepping physics (after
    /// `seed_car_state`'s `uu_to_bt_round_trip_vec * BT_TO_UU` normalization on tick 0), and
    /// `boost_amount` mirroring the car's internal `0..1` boost fraction (`CarState::cache.boost_amount`).
    /// Returns `Some(pad_idx)` when boost was awarded on this tick.
    #[inline]
    pub(crate) fn after_car_step(
        &mut self,
        car: &mut CarState,
        boost_amount: &mut f32,
        body_cfg: CarBodyConfig,
        tick_start_pos_uu: Vec3A,
    ) -> Option<usize> {
        let continued = (self.flags & FLAG_LAST_END_VALID) != 0
            && Vec3A::from(self.last_end_uu) == tick_start_pos_uu;
        let start = if continued {
            Vec3A::from(self.last_end_quantized)
        } else {
            position_uu(tick_start_pos_uu)
        };
        let end = position_uu(car.phys.pos);
        self.last_end_uu = car.phys.pos.to_array();
        self.flags |= FLAG_LAST_END_VALID;
        self.last_end_quantized = end.to_array();

        let delta = end - start;
        let frame_uu = start + delta * 0.5;
        let frame_bt = frame_uu * UU_TO_BT;
        let from_bt = if (self.flags & FLAG_FRAME_VALID) != 0 && continued {
            let previous = Vec3A::from(self.frame_bt);
            let moved = frame_bt - previous;
            if moved.length_squared() <= MAX_SWEEP_TRAVEL_SQ_BT {
                previous
            } else {
                frame_bt - delta * UU_TO_BT
            }
        } else {
            frame_bt - delta * UU_TO_BT
        };
        self.frame_bt = frame_bt.to_array();
        if car.is_demoed {
            self.flags &= !FLAG_FRAME_VALID;
        } else {
            self.flags |= FLAG_FRAME_VALID;
        }

        // Cooldowns are tracked lazily from `gave_boost_rel`, so high-air/demoed ticks with no
        // retained membership skip layout lookup, retention, discovery, and boost award entirely.
        if self.touching_mask == 0 && (car.is_demoed || car.phys.pos.z > MAX_PAD_Z) {
            self.advance_tick();
            return None;
        }

        let layout = soccar_layout();

        if self.touching_mask != 0 {
            let mut m = self.touching_mask;
            let mut retained = 0u64;
            if !car.is_demoed {
                while m != 0 {
                    let pad_idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let pad = &layout.pads[pad_idx];
                    if overlaps_values(pad, frame_uu)
                        || hitbox_overlaps_pad_box(pad, frame_uu, car.phys.rot_mat, body_cfg)
                    {
                        retained = 1u64 << pad_idx;
                        break;
                    }
                }
            }
            self.touching_mask = retained;
        }

        let active_pad = if self.touching_mask != 0 {
            Some(self.touching_mask.trailing_zeros() as usize)
        } else if car.is_demoed || car.phys.pos.z > layout.max_pad_z {
            None
        } else {
            let from_uu = from_bt * BT_TO_UU;
            let car_aabb = Aabb::new(from_uu.min(frame_uu), from_uu.max(frame_uu));
            let hit = layout.find_swept_pad(&car_aabb, from_bt, frame_bt);
            if let Some(pad_idx) = hit {
                self.touching_mask = 1u64 << pad_idx;
            }
            hit
        };

        let collected = active_pad
            .and_then(|pad_idx| self.maybe_give_car_boost(pad_idx, layout, car, boost_amount));
        self.advance_tick();
        collected
    }

    #[inline]
    fn maybe_give_car_boost(
        &mut self,
        pad_idx: usize,
        layout: &SoccarPadLayout,
        car: &mut CarState,
        boost_amount: &mut f32,
    ) -> Option<usize> {
        if car.is_demoed || car.boost >= MAX_BOOST {
            return None;
        }

        let class = layout.pads[pad_idx].class_index();
        let rel = self.gave_boost_rel[pad_idx];
        if rel != NO_PICKUP_REL {
            let elapsed = (i32::from(self.tick_offset) - i32::from(rel)) as f32 * TICK_TIME;
            if elapsed <= MAX_COOLDOWN[class] + 0.5 * TICK_TIME {
                return None;
            }
        }

        let cur_amount = reconcile_boost_amount(*boost_amount, car.boost);
        let amount = (cur_amount + BOOST_AMOUNT_FRAC[class]).min(MAX_BOOST_AMOUNT);
        *boost_amount = amount;
        car.boost = amount * 100.0;
        if car.boost > MAX_BOOST {
            car.boost = MAX_BOOST;
        }

        self.gave_boost_rel[pad_idx] = self.tick_offset as i16;
        self.flags |= FLAG_PICKED_UP_ANY;
        Some(pad_idx)
    }

    #[inline]
    fn advance_tick(&mut self) {
        #[cfg(test)]
        {
            self.arena_tick = self.arena_tick.wrapping_add(1);
        }
        if self.tick_offset == REBASE_TICK_OFFSET {
            self.rebase_epoch();
        } else {
            self.tick_offset += 1;
        }
    }

    #[cold]
    fn rebase_epoch(&mut self) {
        let cur = i32::from(self.tick_offset) + 1;
        for rel in &mut self.gave_boost_rel {
            if *rel != NO_PICKUP_REL {
                let diff = cur - i32::from(*rel);
                *rel = if diff > EXPIRE_COOLDOWN_TICKS {
                    NO_PICKUP_REL
                } else {
                    (-diff) as i16
                };
            }
        }
        self.tick_offset = 0;
    }

    /// Remaining cooldown in seconds for pad `idx`, bit-identical to
    /// `Arena::get_boost_pad_state(idx).cooldown`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    fn cooldown(&self, idx: usize) -> f32 {
        let rel = self.gave_boost_rel[idx];
        if rel == NO_PICKUP_REL {
            return 0.0;
        }
        let max_cooldown = MAX_COOLDOWN[soccar_layout().pads[idx].class_index()];
        let time_since = (i32::from(self.tick_offset) - i32::from(rel)) as f32 * TICK_TIME;
        (max_cooldown - time_since).max(0.0)
    }

    /// Remaining cooldowns in seconds for all 34 Soccar pads.
    #[cfg(test)]
    #[must_use]
    fn cooldowns(&self) -> [f32; SOCCAR_NUM_PADS] {
        let layout = soccar_layout();
        let cur = i32::from(self.tick_offset);
        std::array::from_fn(|idx| {
            let rel = self.gave_boost_rel[idx];
            if rel == NO_PICKUP_REL {
                0.0
            } else {
                let max_cooldown = MAX_COOLDOWN[layout.pads[idx].class_index()];
                let time_since = (cur - i32::from(rel)) as f32 * TICK_TIME;
                (max_cooldown - time_since).max(0.0)
            }
        })
    }

    /// Full [`BoostPadState`] snapshot for pad `idx`, matching `Arena::get_boost_pad_state(idx)`.
    #[cfg(test)]
    #[must_use]
    fn pad_state(&self, idx: usize) -> BoostPadState {
        let cooldown = self.cooldown(idx);
        let touching_car_idxs = if (self.touching_mask & (1u64 << idx)) != 0 {
            vec![0]
        } else {
            Vec::new()
        };
        BoostPadState {
            cooldown,
            touching_car_idxs,
        }
    }

    /// True if at least one boost pickup occurred since construction or reset.
    #[inline]
    #[must_use]
    pub(crate) const fn picked_up_any(&self) -> bool {
        (self.flags & FLAG_PICKED_UP_ANY) != 0
    }

    /// Bitmask (`0..34`) of pads currently retaining car `0`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn touching_mask(&self) -> u64 {
        self.touching_mask
    }

    /// Current arena tick counter (incremented at the end of each [`Self::after_car_step`]).
    #[cfg(test)]
    #[inline]
    #[must_use]
    const fn arena_tick(&self) -> u64 {
        self.arena_tick
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use glam::Quat;
    use rocketsim::{Arena, ArenaEvent, BallState, CarControls, CarCore};

    use super::*;
    use crate::fast_air::FreeAirCar;
    use crate::testkit::{
        ALL_HITBOXES, Lcg, assert_vec_bits, load_soccar_meshes, make_arena, seed_arena_car,
    };

    const NP: usize = SOCCAR_NUM_PADS;
    const S8: usize = 8;
    const S7: usize = 7;
    const S14: usize = 14;
    const B15: usize = 15;
    const OCT: CarBodyConfig = CarBodyConfig::OCTANE;
    const ZC: [f32; NP] = [0.; NP];
    type Cfg = CarBodyConfig;
    type Fbp = FastBoostPads;

    macro_rules! tbl { ($($($x:expr),+ $(,)?);* $(;)?) => { [$(($($x),+)),*] }; }
    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    macro_rules! cc { ($($f:ident : $v:expr),+ $(,)?) => {{ let mut c = CarControls::DEFAULT; $(c.$f = $v;)+ c }}; }
    macro_rules! ck { ($($l:expr => $r:expr);* $(;)?) => { $(assert_eq!($l, $r);)* }; (@m $t:expr; $($l:expr => $r:expr);* $(;)?) => { $(assert_eq!($l, $r, "{}", $t);)* }; (@t $($e:expr);* $(;)?) => { $(assert!($e);)* }; }
    macro_rules! m {
        (v $x:expr, $y:expr, $z:expr) => { Vec3A::new($x, $y, $z) };
        (y2) => { Mat3A::from_rotation_z(FRAC_PI_2) };
        (ps $c:expr) => {{ let mut s = BoostPadState::DEFAULT; s.cooldown = $c; s }};
        (sfp $p:expr, $c:expr, $a:expr, $s:expr) => { $p.after_car_step(&mut $c, &mut $a, OCT, $s) };
        (oc $c:expr, $d:expr, $r:expr) => { m!(new OCT, $c, $d, $r) };
        (new $cfg:expr, $c:expr, $d:expr, $r:expr) => { ls_seed(&mut make_arena(GameMode::Soccar, $cfg, true), $cfg, $c, $d, $r, false) };
        (from $a:expr, $p:expr, $cfg:expr) => {{ let a = $a; let s = *a.get_car_state(0); Ls(a, $p, $cfg, s.boost, s.boost / 100., s.is_boosting, s.boosting_time, false, 0) }};
        (mc $p:expr, $u:expr, $r:expr, $b:expr, $g:expr) => {{ let mut ph = CarState::DEFAULT.phys; (ph.pos, ph.rot_mat, ph.vel) = ($p, $r, $u); CarState::from(if $g { CarCore::grounded(ph, $b) } else { CarCore::aerial(ph).with_boost($b) }) }};
    }

    struct Ls(Arena, Fbp, Cfg, f32, f32, bool, f32, bool, usize);
    fn rc(r: &mut Lcg) -> CarControls {
        cc!(throttle: r.f32(-1., 1.), steer: r.f32(-1., 1.), pitch: r.f32(-1., 1.), yaw: r.f32(-1., 1.), roll: r.f32(-1., 1.), jump: r.bool(0.12), boost: r.bool(0.45), handbrake: r.bool(0.15))
    }
    fn lcg_case(
        r: &mut Lcg,
        tr: usize,
        cfgs: &[BoostPadConfig],
    ) -> (Cfg, CarState, [f32; NP], bool) {
        blk! {
            let (cfg, pp, g) = (ALL_HITBOXES[tr % ALL_HITBOXES.len()].config(), cfgs[r.usize(NP)].pos, r.bool(0.55));
            let p = m!(v (pp.x + r.f32(-260., 260.)).clamp(-3750., 3750.), (pp.y + r.f32(-260., 260.)).clamp(-4750., 4750.), if g { 19. } else { r.f32(55., 210.) });
            let (tp, sp) = ((pp - p).truncate().normalize_or_zero(), if r.bool(0.1) { r.f32(0., 40.) } else { r.f32(250., 2250.) });
            let vel = m!(v tp.x * sp + r.f32(-300., 300.), tp.y * sp + r.f32(-300., 300.), if g { 0. } else { r.f32(-450., 450.) });
            let rot = if g { Mat3A::from_rotation_z(r.f32(-PI, PI)) } else { let mut f = || r.f32(-1., 1.); Mat3A::from_quat(Quat::from_xyzw(f(), f(), f(), f()).normalize()) };
            let b = if r.bool(0.35) { 100. } else { r.f32(0., 99.9) };
            let cds = std::array::from_fn(|_| { let x = r.f32(0., 1.); if x < 0.65 { 0. } else if x < 0.85 { r.f32(0.001, 0.25) } else { r.f32(0.25, 10.) } });
            (cfg, m!(mc p, vel, rot, b, g), cds, g)
        }
    }
    fn ls_assert(l: &Ls, tag: &str) {
        blk! { assert_eq!(l.1.arena_tick(), l.0.tick_count(), "{tag}: tick"); let cds = l.1.cooldowns(); for i in 0..NP { let (rs, fp) = (l.0.get_boost_pad_state(i), l.1.pad_state(i)); ck!(@m format!("{tag} pad={i}"); fp.cooldown.to_bits() => rs.cooldown.to_bits(); cds[i].to_bits() => rs.cooldown.to_bits(); fp.is_active() => rs.is_active(); &fp.touching_car_idxs => &rs.touching_car_idxs); } }
    }
    fn ls_seed(a: &mut Arena, cfg: Cfg, car: CarState, cds: &[f32; NP], r: bool, g: bool) -> Ls {
        blk! {
            if g && (a.get_car_state(0).phys.pos - car.phys.pos).length_squared() <= 1e-4 { a.reset_to_random_kickoff(Some(0)); let mut ball = BallState::default(); ball.phys.pos = m!(v 5200., 5600., 1800.); a.set_ball_state(ball); a.sleep_ball(); }
            seed_arena_car(a, car, r); for (i, &cd) in cds.iter().enumerate() { a.set_boost_pad_state(i, m!(ps cd)); }
            let p = Fbp::new_soccar_from_cooldowns(cds, a.tick_count(), a.get_car_state(0), cfg).expect("seed"); let out = m!(from a.clone(), p, cfg); ls_assert(&out, "seed"); out
        }
    }
    fn ls_step(l: &mut Ls, c: CarControls, lbl: &str) -> (Option<usize>, Vec3A, f32) {
        blk! {
            let (tag, pre) = (format!("{lbl} t={}", l.8), *l.0.get_car_state(0)); let (s, cached) = (pre.phys.pos, l.1.snapped_end_position(pre.phys.pos));
            if l.7 { assert_vec_bits(cached.unwrap_or_else(|| panic!("{tag}: snap")), position_uu(s), &tag); assert!(l.1.snapped_end_position(s + m!(v 0.5, 0., 0.)).is_none()); } else { assert!(cached.is_none(), "{tag}: init"); }
            if !pre.is_demoed {
                const COST: f32 = (car_consts::boost::USED_PER_SECOND / 100.) * TICK_TIME;
                if l.5 { l.4 = (reconcile_boost_amount(l.4, l.3) - COST).max(0.); l.3 = l.4 * 100.; (l.5, l.6) = if l.3 == 0. || (!c.boost && l.6 >= car_consts::boost::MIN_TIME) { (false, 0.) } else { (true, l.6 + TICK_TIME) }; }
                else { (l.5, l.6) = if c.boost && l.3 > 0. { (true, l.6 + TICK_TIME) } else { (false, 0.) }; }
                if l.3 < 0. || l.3 > MAX_BOOST { l.4 = l.3.clamp(0., MAX_BOOST) / 100.; l.3 = (l.4 * 100.).min(MAX_BOOST); }
            }
            let pre_b = l.3; l.0.set_car_controls(0, c); let mut ap = None;
            for ev in l.0.step_tick() { if let ArenaEvent::CarPickupBoost(p) = ev { assert!(p.car_idx == 0 && ap.is_none()); ap = Some(p.boost_pad_idx); } }
            let post = *l.0.get_car_state(0); let (sq, eq, mut m) = (position_uu(s), position_uu(post.phys.pos), post); m.boost = l.3; let fp = l.1.after_car_step(&mut m, &mut l.4, l.2, s); l.3 = m.boost;
            ck!(@m &tag; fp => ap; m.boost.to_bits() => post.boost.to_bits(); l.5 => post.is_boosting; l.6.to_bits() => post.boosting_time.to_bits());
            ls_assert(l, &tag); (l.7, l.8) = (true, l.8 + 1); (fp, sq + (eq - sq) * 0.5, pre_b)
        }
    }
    fn run_ret(
        cfg: Cfg,
        car: CarState,
        g: bool,
        idx: usize,
        th: f32,
        hz: bool,
        (cds, n): (&[f32; NP], usize),
    ) -> (bool, bool) {
        blk! {
            let (pad, mut ls, mut pr, mut ret, mut pk) = (&soccar_layout().pads[idx], m!(new cfg, car, cds, g), false, false, false);
            for _ in 0..n {
                let (ev, fuu, _) = ls_step(&mut ls, cc!(throttle: th, boost: pr), "ret"); let (out, zok) = (!overlaps_values(pad, fuu), !hz || ls.0.get_car_state(0).phys.pos.z > MAX_PAD_Z);
                if out && (ls.1.touching_mask() & (1u64 << idx)) != 0 && zok { (ret, pr) = (true, true); }
                if ev == Some(idx) { assert!(out && zok); pk = true; break; }
            }
            (ret, pk)
        }
    }

    #[test]
    fn layout_size_and_validation_match_rocketsim_soccar() {
        blk! {
            ck! { std::mem::size_of::<Fbp>() => 128; std::mem::align_of::<Fbp>() => 8; soccar_layout().max_pad_z.to_bits() => 168.0f32.to_bits(); }
            let (car, f) = (CarState::DEFAULT, Fbp::new_soccar_from_cooldowns); ck!(@t f(&ZC[..33], 0, &car, OCT).is_none(); f(&[0.; NP + 1], 0, &car, OCT).is_none(););
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] { let (mut bcds, mut bp, mut bb) = (ZC, car, car); (bcds[14], bp.phys.pos.x, bb.boost) = (bad, bad, bad); ck!(@t f(&bcds, 0, &car, OCT).is_none(); f(&ZC, 0, &bp, OCT).is_none(); f(&ZC, 0, &bb, OCT).is_none();); }
            let mut order = Vec::with_capacity(NP);
            for &(s, e) in &soccar_layout().group_chunk_ranges { for ch in &soccar_layout().leaf_chunks[usize::from(s)..usize::from(e)] { let mut m = ch.valid_mask; while m != 0 { let l = m.trailing_zeros() as usize; m &= m - 1; order.push(usize::from(ch.pad_idx[l])); } } }
            ck! { order => [1, 3, 8, 5, 10, 0, 7, 6, 2, 11, 4, 9, 12, 15, 20, 24, 29, 31, 22, 27, 16, 13, 14, 18, 17, 19, 26, 33, 23, 21, 28, 32, 30, 25]; }
            if !load_soccar_meshes() { return; }
            let (arena, cfgs) = (Arena::new(GameMode::Soccar), soccar_pad_configs()); assert_eq!(arena.num_boost_pads(), NP);
            for (i, c) in cfgs.iter().enumerate() { let rs = arena.get_boost_pad_config(i); assert_vec_bits(c.pos, rs.pos, &format!("pad {i}")); assert_eq!(c.is_big, rs.is_big, "pad {i} big"); }
            ck!(@t !cfgs[S8].is_big; !cfgs[S14].is_big; cfgs[B15].is_big;);
        }
    }

    #[test]
    fn small_and_big_pad_pickup_amounts_clamping_and_drain_ulp() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (y, drv, bdrv) = (m!(y2), cc!(throttle: 1.), cc!(throttle: 1., boost: true));
            for b in [0.0f32, 33.3, 50., 95., 99.9, 100.] {
                let mut ls = m!(oc m!(mc m!(v 0., -1234., 17.5), m!(v 0., 1200., 0.), y, b, true), &ZC, true); let pk = (0..15).fold(None, |a, _| a.or(ls_step(&mut ls, drv, &format!("s b={b}")).0));
                assert_eq!((pk, ls.1.picked_up_any()), if b < 100. { (Some(S14), true) } else { (None, false) });
            }
            for b in [0.0f32, 33.333, 99.9, 100.] {
                let mut ls = m!(oc m!(mc m!(v -3584., -240., 17.5), m!(v 0., 1200., 0.), y, b, true), &ZC, true); let pk = (0..15).fold(None, |a, _| a.or(ls_step(&mut ls, drv, &format!("b b={b}")).0));
                if b < 100. { ck! { pk => Some(B15); ls.3.to_bits() => 100.0f32.to_bits(); } } else { assert_eq!(pk, None); }
            }
            let (mut cds7, mut ulp) = (ZC, false); cds7[S7] = 4.;
            for k in 33..=44 {
                let mut ls = m!(oc m!(mc m!(v 0., -1192. - (k as f32 + 0.5) * (2300. / 120.), 17.0123), m!(v 0., 2300., 0.), y, 33.3, true), &cds7, true);
                for _ in 0..(k + 8) { let (ev, _, pb) = ls_step(&mut ls, bdrv, &format!("ulp k={k}")); ulp |= ev == Some(S14) && ((pb / 100. + 0.12).min(1.) * 100.).to_bits() != ls.3.to_bits(); }
            }
            assert!(ulp);
        }
    }

    #[test]
    fn full_boost_retention_box_then_drain_pickup() {
        blk! {
            if !load_soccar_meshes() { return; }
            let lay = soccar_layout(); let (big, sml) = (lay.pads[B15].config.pos.x, lay.pads[S14].config.pos.y);
            for (car, g, idx, th, hz) in tbl! {
                m!(mc m!(v big + 135., 135., 19.), m!(v 300., 300., 0.), Mat3A::from_rotation_z(FRAC_PI_4), 100., true), true, B15, 0.5, false;
                m!(mc m!(v 120., sml + 120., 70.), m!(v 150., 150., 150.), Mat3A::IDENTITY, 100., false), false, S14, 0., false;
                m!(mc m!(v big, 0., 160.), m!(v 100., 0., 400.), Mat3A::from_rotation_y(85.0f32.to_radians()), 100., false), false, B15, 0., true;
            } { let (ret, pk) = run_ret(OCT, car, g, idx, th, hz, (&ZC, 20)); assert!(ret && pk); }
        }
    }

    #[test]
    fn respawn_while_waiting_in_pad_half_tick_boundary_and_still_car() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (y, dc) = (m!(y2), CarControls::DEFAULT); let mut st = m!(oc m!(mc m!(v 0., -1024., 140.), Vec3A::ZERO, Mat3A::IDENTITY, 20., false), &ZC, false);
            for _ in 0..25 { assert!(ls_step(&mut st, dc, "still").0.is_none() && st.1.touching_mask() == 0); }
            let mut ls_s = m!(oc m!(mc m!(v 0., -1054., 17.0123), m!(v 0., 80., 0.), y, 20., true), &ZC, true); assert_eq!(ls_step(&mut ls_s, dc, "sr").0, Some(S14));
            for e in 1..=482 { if e == 480 { ck!(@t ls_s.1.cooldown(S14).to_bits() == 0; ls_s.1.pad_state(S14).is_active();); } assert_eq!(ls_step(&mut ls_s, dc, "sr").0, (e == 481).then_some(S14), "s e={e}"); }
            let (mut tcds, cb) = (ZC, m!(mc m!(v -3584., -30., 17.0123), m!(v 0., 80., 0.), y, 10., true)); tcds[B15] = 0.001;
            let mut lt = m!(oc cb, &tcds, true); ck! { ls_step(&mut lt, dc, "bt").0 => None; ls_step(&mut lt, dc, "bt").0 => Some(B15); }
            let mut ls_b = m!(oc cb, &ZC, true); assert_eq!(ls_step(&mut ls_b, dc, "br").0, Some(B15));
            for e in 1..=1202 {
                if e == 1200 { ck!(@t ls_b.1.cooldown(B15).to_bits() == 0; ls_b.1.pad_state(B15).is_active();); }
                let ev = ls_step(&mut ls_b, cc!(boost: e == 1198), "br").0;
                if e == 1200 { assert!(ls_b.3 < 100. && ev.is_none()); } else if e == 1201 { ck! { ev => Some(B15); ls_b.3.to_bits() => 100.0f32.to_bits(); } } else { assert_eq!(ev, None); }
            }
        }
    }

    #[test]
    fn sequential_pickups_snapped_end_position_and_free_air_pairing() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (y, dc) = (m!(y2), CarControls::DEFAULT); let mut ls = m!(oc m!(mc m!(v -3584., -2750., 17.0123), m!(v 0., 2200., 0.), y, 20., true), &ZC, true);
            let pk: Vec<_> = (0..180).filter_map(|_| ls_step(&mut ls, cc!(throttle: 1.), "seq").0).collect(); assert_eq!(pk, [S8, B15]);
            let (tb, lp) = (ls.1.arena_tick(), ls.0.get_car_state(0).phys.pos); assert!(ls.1.snapped_end_position(lp).is_some()); ls.1.reset();
            ck!(@t ls.1.arena_tick() == tb; ls.1.snapped_end_position(lp).is_none(); ls.1.touching_mask() == 0; !ls.1.picked_up_any(); ls.1.cooldowns().iter().all(|&c| c.to_bits() == 0););
            let air = m!(mc m!(v 0., -1250., 140.), m!(v 0., 1500., 200.), y, 40., false); let mut a = make_arena(GameMode::Soccar, OCT, true); seed_arena_car(&mut a, air, false);
            let (mut fast, mut fp) = (FreeAirCar::new(air, OCT), Fbp::new_soccar_from_cooldowns(&ZC, a.tick_count(), &air, OCT).expect("v")); let (mut amt, mut saw) = (fast.state.boost / 100., false);
            for t in 0..40 {
                let s = fast.state.phys.pos; if t > 0 { assert_vec_bits(fp.snapped_end_position(s).expect("snap"), position_uu(s), "snap"); }
                fast.step_tick(dc); let ev = m!(sfp fp, fast.state, amt, s); a.set_car_controls(0, dc);
                let rsev = a.step_tick().iter().find_map(|e| match e { ArenaEvent::CarPickupBoost(p) => Some(p.boost_pad_idx), _ => None });
                assert_eq!(ev, rsev, "air {t}"); saw |= ev == Some(S14); let rs = a.get_car_state(0); assert_vec_bits(fast.state.phys.pos, rs.phys.pos, &format!("air {t}")); assert_eq!(fast.state.boost.to_bits(), rs.boost.to_bits());
            }
            assert!(saw);
        }
    }

    #[test]
    fn seeded_cooldowns_traj_arena_reuse_and_duplicate_membership_restore() {
        blk! {
            if !load_soccar_meshes() { return; }
            let sc = [0., -0., -0.5, 0.001, 0.004, 0.005, 0.05, 0.25, 1.234, 3.99, 4., 5.5, 9.99, 10., 15.];
            let (cds, y, dc) = (std::array::from_fn(|i| sc[i % sc.len()]), m!(y2), CarControls::DEFAULT); let mut sh = make_arena(GameMode::Soccar, OCT, true);
            let mut ls = ls_seed(&mut sh, OCT, m!(mc m!(v -3584., -2500., 17.0123), m!(v 0., 400., 0.), y, 25., true), &cds, false, true);
            for _ in 0..20 { ls_step(&mut ls, dc, "r1"); } sh = ls.0; let sp = sh.get_car_state(0).phys.pos;
            for (tag, car, n) in tbl! { "reuse_same", m!(mc sp, m!(v 0., 300., 0.), y, 25., true), 15; "reuse_far", m!(mc m!(v 0., -1040., 17.0123), m!(v 0., 250., 0.), y, 15., true), 15; } {
                let mut l = ls_seed(&mut sh, OCT, car, &cds, false, true); for _ in 0..n { ls_step(&mut l, dc, tag); } sh = l.0;
            }
            let mut sts = vec![BoostPadState::DEFAULT; NP]; for i in [5usize, S14, 19] { sts[i].touching_car_idxs = vec![9, 0, 0, 2]; } (sts[5].cooldown, sts[19].cooldown) = (1.5, 0.25);
            let mut a = make_arena(GameMode::Soccar, OCT, true); a.seed_car_state(0, m!(mc m!(v 0., -1024., 140.), Vec3A::ZERO, Mat3A::IDENTITY, 50., false));
            for (i, st) in sts.iter().enumerate() { a.set_boost_pad_state(i, st.clone()); }
            let pads = Fbp::new_from_states(&sts, a.tick_count()).expect("valid"); let mut ld = m!(from a, pads, OCT); ls_assert(&ld, "dup_pre");
            ck! { ls_step(&mut ld, dc, "dup").0 => Some(S14); ld.1.touching_mask() => 1u64 << S14; }
            let patched = m!(ps 2.25); ld.0.set_boost_pad_state(S14, patched.clone()); ld.1.set_pad_state(S14, &patched); ls_assert(&ld, "after_set_pad_state");
            assert!(Fbp::new_from_states(&sts[..33], 0).is_none()); sts[0].cooldown = f32::NAN; assert!(Fbp::new_from_states(&sts, 0).is_none());
        }
    }

    #[test]
    fn all_seven_stock_hitboxes_parity() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (bx, y) = (soccar_layout().pads[B15].config.pos.x, m!(y2));
            for hb in ALL_HITBOXES {
                let cfg = hb.config(); assert!(run_ret(cfg, m!(mc m!(v bx + 135., 135., 19.), m!(v 300., 300., 0.), Mat3A::from_rotation_z(FRAC_PI_4), 100., true), true, B15, 0.5, false, (&ZC, 25)).1, "{hb:?} ret");
                let mut l2 = m!(new cfg, m!(mc m!(v 0., -1244., 19.), m!(v 0., 1100., 0.), y, 45., true), &ZC, true);
                assert!((0..20).any(|_| ls_step(&mut l2, cc!(throttle: 1., boost: true), "hb_s").0 == Some(S14)), "{hb:?} s");
            }
        }
    }

    #[test]
    fn randomized_lcg_trajectories_copy_branch_and_epoch_rebase() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (mut rng, cfgs, mut tp) = (Lcg(0x5eed_b005_7bad_c0de), soccar_pad_configs(), 0usize);
            for tr in 0..64 {
                let (cfg, car, cds, g) = lcg_case(&mut rng, tr, &cfgs); let (mut ls, mut snap) = (m!(new cfg, car, &cds, g), None);
                for t in 0..40 { if t == 12 && tr.is_multiple_of(8) { snap = Some(Ls(ls.0.clone(), ls.1, ls.2, ls.3, ls.4, ls.5, ls.6, ls.7, ls.8)); } tp += usize::from(ls_step(&mut ls, rc(&mut rng), &format!("lcg_{tr}")).0.is_some()); }
                if let Some(mut br) = snap { for _ in 0..20 { ls_step(&mut br, cc!(throttle: 1., boost: true), "br"); } }
            }
            assert!(tp >= 10, "too few pickups: {tp}");
            let (mut cds, mut car, mut amt) = (ZC, m!(mc m!(v 0., 0., 500.), Vec3A::ZERO, Mat3A::IDENTITY, 50., false), 0.5f32); cds[0] = 4.;
            let mut pads = Fbp::new_soccar_from_cooldowns(&cds, 100, &car, OCT).expect("v");
            for _ in 0..(usize::from(REBASE_TICK_OFFSET) - 10) { let s = car.phys.pos; assert_eq!(m!(sfp pads, car, amt, s), None); }
            pads.set_pad_state(S14, &m!(ps 0.05)); let pt = pads.arena_tick(); car.phys.pos = m!(v -3584., 10., 73.);
            ck! { m!(sfp pads, car, amt, m!(v -3584., -10., 73.)) => Some(B15); car.boost.to_bits() => 100.0f32.to_bits(); }
            car.phys.pos = m!(v 0., 0., 500.);
            for _ in 0..25 { let s = car.phys.pos; m!(sfp pads, car, amt, s); assert_eq!(pads.cooldown(B15).to_bits(), (boost_pads::COOLDOWN_BIG - (pads.arena_tick() - pt) as f32 * TICK_TIME).max(0.).to_bits()); }
            ck! { pads.gave_boost_rel[0] => NO_PICKUP_REL; pads.cooldown(0).to_bits() => 0; pads.cooldown(S14).to_bits() => 0; pads.arena_tick() => 100 + u64::from(REBASE_TICK_OFFSET) + 16; }
            let (mut demo, mut damt) = (m!(mc m!(v 0., -1014., 70.), Vec3A::ZERO, Mat3A::IDENTITY, 50., false), 0.5f32); pads.reset();
            ck! { m!(sfp pads, demo, damt, m!(v 0., -1034., 70.)) => Some(S14); pads.touching_mask() => 1u64 << S14; }
            demo.is_demoed = true; let ds = demo.phys.pos; ck!(@t m!(sfp pads, demo, damt, ds).is_none(); pads.touching_mask() == 0; pads.flags & FLAG_FRAME_VALID == 0;);
        }
    }
}
