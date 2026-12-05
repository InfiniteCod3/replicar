//! Pure-Rust, zero-allocation, IEEE `f32` bit-exact single-car Soccar boost-pad tracker
//! matching RocketSim 0.4.0 (`BoostPadGrid`).
//!
//! # Verified RocketSim 0.4.0 `BoostPadGrid` semantics
//! - **Layout & order**: 28 small pads (`z = 70`, `CYL_RAD_SMALL = 176`, `BOX_RAD_SMALL = 96`,
//!   `SWEEP_CENTER_OFFSET_SMALL = 5.92`, cooldown `4.0 s`, boost `+12.0`) and 6 big pads (`z = 73`,
//!   `CYL_RAD_BIG = 208`, `BOX_RAD_BIG = 160`, `SWEEP_CENTER_OFFSET_BIG = 1.0`, cooldown `10.0 s`,
//!   boost `+100.0`), sorted by `pos.y.total_cmp`, then `pos.x.total_cmp` (RLBot/RLGym order).
//!   `max_pad_z = 73.0 + 95.0 = 168.0 UU`.
//! - **Per-tick render-frame sample**: `car_samples[0]` is updated on *every* tick even when
//!   `car.phys.pos.z > max_pad_z` or `car.is_demoed`. `start` reuses `last_end_quantized` when
//!   `last_end_valid && last_end_uu == tick_start_pos`, else `quantize_pos_ue3(tick_start_pos)`.
//!   `end = quantize_pos_ue3(car.phys.pos)`, `delta = end - start`, `frame_uu = start + delta * 0.5`,
//!   `frame_bt = frame_uu * UU_TO_BT`. `from_bt` continues from the prior `frame_bt` iff
//!   `frame_valid && continued && (frame_bt - previous).length_squared() <= MAX_SWEEP_TRAVEL_SQ_BT`
//!   (`(240.0 * UU_TO_BT)^2`), else `frame_bt - delta * UU_TO_BT`.
//! - **Retention before discovery**: retained pad membership is validated *without* the
//!   `car.phys.pos.z > max_pad_z` gate via `overlaps_values || hitbox_overlaps_pad_box` (15-axis
//!   SAT using `CarBodyConfig::hitbox_size` and `hitbox_pos_offset`). If a car leaves retention on
//!   a tick with `car.phys.pos.z <= max_pad_z`, discovery still runs on that same tick. Duplicate
//!   restored car-0 membership across pads is preserved until the next tick, which retains only the
//!   lowest-index pad that still overlaps the car.
//! - **Swept discovery**: requires horizontal movement (`a = dx*dx + dy*dy >= 1e-12` in Bullet
//!   units), so a stationary or purely vertical car never acquires a pad. Candidates are filtered
//!   by `car_aabb = Aabb(min(from_bt * BT_TO_UU, frame_uu), max(...))` against each pad's leaf
//!   `Aabb(pos - (cyl_rad, cyl_rad, 95), pos + (cyl_rad, cyl_rad, 95))` and visited in exact SAH
//!   BVH left-to-right DFS pre-order. Acquisition happens even when `car.boost == 100.0` or the pad
//!   is on cooldown (enabling mid-overlap boost-drain and respawn pickups).
//! - **Lazy cooldowns & half-tick phase guard**: RocketSim 0.4.0 stores `gave_boost_tick_counts`
//!   (no `is_active` / `cur_locked_car` / `prev_locked_car` fields on `BoostPadState`). `set_pad_state`
//!   maps `cooldown > 0.0` to `ticks_since_pickup = ((max_cooldown - cooldown).max(0.0) * 120.0).round()`
//!   and `cooldown <= 0.0` to `NO_PICKUP`. `maybe_give_car_boost` checks `elapsed <= max_cooldown + 0.5 * TICK_TIME`
//!   at the pre-increment `arena_tick`, so a pad stays blocked at exact `k = 480` (small) / `k = 1200`
//!   (big) even though `get_boost_pad_state().cooldown` already reports `0.0`, and first re-awards at
//!   `k = 481` / `k = 1201`. `arena_tick` increments after `maybe_give_car_boost`.
//! - **Internal `0..1` boost fraction**: pickups add `boost_amount / 100.0` to the reconciled `0..1`
//!   `boost_amount` (not unconditionally `car.boost / 100.0`), clamp to `car_max_boost_amount / 100.0`,
//!   and derive `car.boost = amount * 100.0` (capped to `car_max_boost_amount`).
//! - **`TrajArena` reuse nuance**: `seed_car_state`, `reset_car_transient_contacts`,
//!   `clear_persistent_manifolds`, `refresh_car_sticky_gate`, and `refresh_car_contact_state` do not
//!   modify `boost_pad_grid`. `set_boost_pad_state` clears `touching_car_idxs` and updates
//!   `gave_boost_tick_counts`, leaving `car_samples` untouched. `TrajArena` guards reused arenas with
//!   `reset_to_random_kickoff(Some(0))` whenever `(prev_pos - state.phys.pos).length_squared() <= 1e-4`
//!   (calling `BoostPadGrid::reset()` without advancing `tick_count`), and otherwise `last_end_uu != tick_start`
//!   holds for all in-arena positions (where `uu_to_bt_round_trip_vec` differs by `< 5e-4 UU << 1e-2 UU`),
//!   so every rollout starts with `continued = false` and `touching_mask = 0`.

// Crate-internal module awaiting Stage 3B wiring into `traj_refine.rs`.
#![allow(dead_code)]

use std::cmp::Ordering;
use std::sync::OnceLock;

use glam::{Mat3A, Vec3A, Vec4};
use rocketsim::consts::{BT_TO_UU, TICK_RATE, TICK_TIME, UU_TO_BT, boost_pads, car as car_consts};
use rocketsim::shared::Aabb;
use rocketsim::{BoostPadConfig, BoostPadState, CarBodyConfig, CarState, GameMode};

use crate::fast_air::quantize_pos_ue3;

/// Number of boost pads in default RocketSim Soccar (`28` small + `6` big).
pub(crate) const SOCCAR_NUM_PADS: usize = 34;

// Crate-private constants mirrored verbatim from `rocketsim-0.4.0/src/sim/consts.rs`.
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
#[must_use]
pub(crate) fn soccar_pad_configs() -> [BoostPadConfig; SOCCAR_NUM_PADS] {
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

/// Compact (`128` bytes, `Copy`, zero-allocation) single-car Soccar 34-pad tracker matching
/// RocketSim 0.4.0's default-mutator `BoostPadGrid` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastBoostPads {
    /// Current arena tick count (matches `Arena::tick_count()` before each `step_tick`).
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

        Some(Self {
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
    #[must_use]
    pub(crate) fn new_from_states(states: &[BoostPadState], arena_tick: u64) -> Option<Self> {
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
    pub(crate) fn set_pad_state(&mut self, idx: usize, state: &BoostPadState) {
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
    pub(crate) fn reset(&mut self) {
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
            quantize_pos_ue3(tick_start_pos_uu)
        };
        let end = quantize_pos_ue3(car.phys.pos);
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
        self.arena_tick = self.arena_tick.wrapping_add(1);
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
    #[inline]
    #[must_use]
    pub(crate) fn cooldown(&self, idx: usize) -> f32 {
        let rel = self.gave_boost_rel[idx];
        if rel == NO_PICKUP_REL {
            return 0.0;
        }
        let max_cooldown = MAX_COOLDOWN[soccar_layout().pads[idx].class_index()];
        let time_since = (i32::from(self.tick_offset) - i32::from(rel)) as f32 * TICK_TIME;
        (max_cooldown - time_since).max(0.0)
    }

    /// Remaining cooldowns in seconds for all 34 Soccar pads.
    #[must_use]
    pub(crate) fn cooldowns(&self) -> [f32; SOCCAR_NUM_PADS] {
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
    #[must_use]
    pub(crate) fn pad_state(&self, idx: usize) -> BoostPadState {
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

    /// True if at least one boost pickup occurred since construction or the last [`Self::reset`].
    #[inline]
    #[must_use]
    pub(crate) const fn picked_up_any(&self) -> bool {
        (self.flags & FLAG_PICKED_UP_ANY) != 0
    }

    /// Bitmask (`0..34`) of pads currently retaining car `0`.
    #[inline]
    #[must_use]
    pub(crate) const fn touching_mask(&self) -> u64 {
        self.touching_mask
    }

    /// Current arena tick counter (incremented at the end of each [`Self::after_car_step`]).
    #[inline]
    #[must_use]
    pub(crate) const fn arena_tick(&self) -> u64 {
        self.arena_tick
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use glam::Quat;
    use rocketsim::{
        Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, BallState, CarControls, CarCore,
        DemoMode, PhysState, Team,
    };

    use super::*;
    use crate::fast_air::FreeAirCar;
    use crate::hitbox::Hitbox;

    const SMALL_PAD_8: usize = 8; // (-3584, -2484, 70)
    const SMALL_PAD_7: usize = 7; // (0, -2816, 70)
    const SMALL_PAD_14: usize = 14; // (0, -1024, 70)
    const BIG_PAD_15: usize = 15; // (-3584, 0, 73)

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
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        fn usize(&mut self, upper: usize) -> usize {
            (self.next_u32() as usize) % upper
        }

        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + (hi - lo) * u
        }

        fn bool(&mut self, p: f32) -> bool {
            self.f32(0.0, 1.0) < p
        }
    }

    fn load_soccar_meshes() -> bool {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            eprintln!("skipping fast_pads test: local meshes missing");
            return false;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");
        true
    }

    fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
            "{label}: fast={a:?} vs rocketsim={b:?}"
        );
    }

    fn make_soccar_arena(body_cfg: CarBodyConfig) -> Arena {
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Light;
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, body_cfg);
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
        arena.set_ball_state(ball);
        arena.sleep_ball();
        arena
    }

    fn make_car_state(
        pos: Vec3A,
        vel: Vec3A,
        rot_mat: Mat3A,
        boost: f32,
        grounded: bool,
    ) -> CarState {
        let phys = PhysState {
            pos,
            rot_mat,
            vel,
            ang_vel: Vec3A::ZERO,
        };
        let core = if grounded {
            CarCore::grounded(phys, boost)
        } else {
            CarCore::aerial(phys).with_boost(boost)
        };
        CarState::from(core)
    }

    /// Mirrors `Car::update_boost` (default Soccar, `recharge_boost_enabled = false`).
    fn mirror_pre_tick_boost_update(
        boost: &mut f32,
        boost_amount: &mut f32,
        is_boosting: &mut bool,
        boosting_time: &mut f32,
        controls_boost: bool,
        is_demoed: bool,
    ) {
        if is_demoed {
            return;
        }
        const BOOST_COST: f32 = (car_consts::boost::USED_PER_SECOND / 100.0) * TICK_TIME;
        if *is_boosting {
            let cur = reconcile_boost_amount(*boost_amount, *boost);
            let next = (cur - BOOST_COST).max(0.0);
            *boost_amount = next;
            *boost = next * 100.0;
            let depleted = *boost == 0.0;
            let latch_expired = !controls_boost && *boosting_time >= car_consts::boost::MIN_TIME;
            if depleted || latch_expired {
                *is_boosting = false;
                *boosting_time = 0.0;
            } else {
                *is_boosting = true;
                *boosting_time += TICK_TIME;
            }
        } else if controls_boost && *boost > 0.0 {
            *is_boosting = true;
            *boosting_time += TICK_TIME;
        } else {
            *is_boosting = false;
            *boosting_time = 0.0;
        }

        if *boost < 0.0 || *boost > MAX_BOOST {
            let clamped = boost.clamp(0.0, MAX_BOOST) / 100.0;
            *boost_amount = clamped;
            *boost = clamped * 100.0;
            if *boost > MAX_BOOST {
                *boost = MAX_BOOST;
            }
        }
    }

    struct Lockstep {
        arena: Arena,
        pads: FastBoostPads,
        body_cfg: CarBodyConfig,
        boost: f32,
        boost_amount: f32,
        is_boosting: bool,
        boosting_time: f32,
        expect_snap: bool,
        tick: usize,
    }

    impl Lockstep {
        fn new_cooldowns(
            body_cfg: CarBodyConfig,
            car: CarState,
            cooldowns: &[f32; SOCCAR_NUM_PADS],
            refresh_contacts: bool,
        ) -> Self {
            let mut arena = make_soccar_arena(body_cfg);
            Self::seed_into_arena(
                &mut arena,
                body_cfg,
                car,
                cooldowns,
                refresh_contacts,
                false,
            )
        }

        fn seed_into_arena(
            arena: &mut Arena,
            body_cfg: CarBodyConfig,
            car: CarState,
            cooldowns: &[f32; SOCCAR_NUM_PADS],
            refresh_contacts: bool,
            guard_reuse: bool,
        ) -> Self {
            if guard_reuse
                && (arena.get_car_state(0).phys.pos - car.phys.pos).length_squared() <= 1e-4
            {
                arena.reset_to_random_kickoff(Some(0));
                let mut ball = BallState::default();
                ball.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
                arena.set_ball_state(ball);
                arena.sleep_ball();
            }
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            arena.seed_car_state(0, car);
            if refresh_contacts {
                arena.refresh_car_contacts(0);
            } else {
                arena.refresh_car_sticky_gate(0);
            }
            for (idx, &cd) in cooldowns.iter().enumerate() {
                arena.set_boost_pad_state(
                    idx,
                    BoostPadState {
                        cooldown: cd,
                        ..BoostPadState::DEFAULT
                    },
                );
            }
            let seeded = *arena.get_car_state(0);
            let pads = FastBoostPads::new_soccar_from_cooldowns(
                cooldowns,
                arena.tick_count(),
                &seeded,
                body_cfg,
            )
            .expect("valid Soccar cooldown seed");
            let out = Self {
                arena: arena.clone(),
                pads,
                body_cfg,
                boost: seeded.boost,
                boost_amount: seeded.boost / 100.0,
                is_boosting: seeded.is_boosting,
                boosting_time: seeded.boosting_time,
                expect_snap: false,
                tick: 0,
            };
            out.assert_all_pads_match("seed");
            out
        }

        fn snapshot(&self) -> Self {
            Self {
                arena: self.arena.clone(),
                pads: self.pads,
                body_cfg: self.body_cfg,
                boost: self.boost,
                boost_amount: self.boost_amount,
                is_boosting: self.is_boosting,
                boosting_time: self.boosting_time,
                expect_snap: self.expect_snap,
                tick: self.tick,
            }
        }

        fn assert_all_pads_match(&self, tag: &str) {
            assert_eq!(
                self.pads.arena_tick(),
                self.arena.tick_count(),
                "{tag}: arena_tick mismatch"
            );
            let fast_cds = self.pads.cooldowns();
            for i in 0..SOCCAR_NUM_PADS {
                let rs = self.arena.get_boost_pad_state(i);
                let fp = self.pads.pad_state(i);
                assert_eq!(
                    fp.cooldown.to_bits(),
                    rs.cooldown.to_bits(),
                    "{tag} pad={i}: cooldown fast={} vs rs={}",
                    fp.cooldown,
                    rs.cooldown
                );
                assert_eq!(
                    fast_cds[i].to_bits(),
                    rs.cooldown.to_bits(),
                    "{tag} pad={i}: cooldowns() mismatch"
                );
                assert_eq!(fp.is_active(), rs.is_active(), "{tag} pad={i}: is_active");
                assert_eq!(
                    fp.touching_car_idxs, rs.touching_car_idxs,
                    "{tag} pad={i}: touching_car_idxs"
                );
            }
        }

        fn step(&mut self, controls: CarControls, label: &str) -> (Option<usize>, Vec3A, f32) {
            let tag = format!("{label} tick={}", self.tick);
            let pre = *self.arena.get_car_state(0);
            let tick_start_pos = pre.phys.pos;

            let cached = self.pads.snapped_end_position(tick_start_pos);
            if self.expect_snap {
                let snapped = cached.unwrap_or_else(|| panic!("{tag}: expected cached snap"));
                assert_vec_bits(
                    snapped,
                    quantize_pos_ue3(tick_start_pos),
                    &format!("{tag} snap"),
                );
                assert!(
                    self.pads
                        .snapped_end_position(tick_start_pos + Vec3A::new(0.5, 0.0, 0.0))
                        .is_none(),
                    "{tag}: perturbed pos must miss snap cache"
                );
            } else {
                assert!(cached.is_none(), "{tag}: unexpected initial cached snap");
            }

            mirror_pre_tick_boost_update(
                &mut self.boost,
                &mut self.boost_amount,
                &mut self.is_boosting,
                &mut self.boosting_time,
                controls.boost,
                pre.is_demoed,
            );
            let pre_pickup_boost = self.boost;

            self.arena.set_car_controls(0, controls);
            let mut arena_pickup = None;
            for ev in self.arena.step_tick() {
                if let ArenaEvent::CarPickupBoost(pickup) = ev {
                    assert_eq!(pickup.car_idx, 0, "{tag}: unexpected car_idx");
                    assert!(
                        arena_pickup.is_none(),
                        "{tag}: multiple pickups in one tick for 1 car"
                    );
                    arena_pickup = Some(pickup.boost_pad_idx);
                }
            }

            let post = *self.arena.get_car_state(0);
            let start_q = quantize_pos_ue3(tick_start_pos);
            let end_q = quantize_pos_ue3(post.phys.pos);
            let frame_uu = start_q + (end_q - start_q) * 0.5;

            let mut mirror_car = post;
            mirror_car.boost = self.boost;
            let fast_pickup = self.pads.after_car_step(
                &mut mirror_car,
                &mut self.boost_amount,
                self.body_cfg,
                tick_start_pos,
            );
            self.boost = mirror_car.boost;

            assert_eq!(fast_pickup, arena_pickup, "{tag}: pickup event mismatch");
            assert_eq!(
                mirror_car.boost.to_bits(),
                post.boost.to_bits(),
                "{tag}: boost fast={} ({:#x}) vs rs={} ({:#x})",
                mirror_car.boost,
                mirror_car.boost.to_bits(),
                post.boost,
                post.boost.to_bits()
            );
            assert_eq!(self.is_boosting, post.is_boosting, "{tag}: is_boosting");
            assert_eq!(
                self.boosting_time.to_bits(),
                post.boosting_time.to_bits(),
                "{tag}: boosting_time"
            );
            self.assert_all_pads_match(&tag);

            self.expect_snap = true;
            self.tick += 1;
            (fast_pickup, frame_uu, pre_pickup_boost)
        }
    }

    #[test]
    fn layout_size_and_validation_match_rocketsim_soccar() {
        assert_eq!(std::mem::size_of::<FastBoostPads>(), 128);
        assert_eq!(std::mem::align_of::<FastBoostPads>(), 8);
        assert_eq!(soccar_layout().max_pad_z.to_bits(), 168.0f32.to_bits());

        let valid_cds = [0.0f32; SOCCAR_NUM_PADS];
        let car = CarState::DEFAULT;
        assert!(
            FastBoostPads::new_soccar_from_cooldowns(
                &valid_cds[..33],
                0,
                &car,
                CarBodyConfig::OCTANE
            )
            .is_none()
        );
        let too_many = [0.0f32; SOCCAR_NUM_PADS + 1];
        assert!(
            FastBoostPads::new_soccar_from_cooldowns(&too_many, 0, &car, CarBodyConfig::OCTANE)
                .is_none()
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut cds = valid_cds;
            cds[14] = bad;
            assert!(
                FastBoostPads::new_soccar_from_cooldowns(&cds, 0, &car, CarBodyConfig::OCTANE)
                    .is_none()
            );
            let mut bad_car = car;
            bad_car.phys.pos.x = bad;
            assert!(
                FastBoostPads::new_soccar_from_cooldowns(
                    &valid_cds,
                    0,
                    &bad_car,
                    CarBodyConfig::OCTANE
                )
                .is_none()
            );
            let mut bad_boost = car;
            bad_boost.boost = bad;
            assert!(
                FastBoostPads::new_soccar_from_cooldowns(
                    &valid_cds,
                    0,
                    &bad_boost,
                    CarBodyConfig::OCTANE
                )
                .is_none()
            );
        }

        // Verify exact SAH BVH left-to-right DFS leaf visit order.
        let layout = soccar_layout();
        let mut order = Vec::with_capacity(SOCCAR_NUM_PADS);
        for &(start, end) in &layout.group_chunk_ranges {
            for chunk in &layout.leaf_chunks[usize::from(start)..usize::from(end)] {
                let mut mask = chunk.valid_mask;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    order.push(usize::from(chunk.pad_idx[lane]));
                }
            }
        }
        assert_eq!(order.len(), SOCCAR_NUM_PADS);
        assert_eq!(
            order,
            [
                1, 3, 8, 5, 10, 0, 7, 6, 2, 11, 4, 9, 12, 15, 20, 24, 29, 31, 22, 27, 16, 13, 14,
                18, 17, 19, 26, 33, 23, 21, 28, 32, 30, 25
            ]
        );

        if !load_soccar_meshes() {
            return;
        }
        let arena = Arena::new(GameMode::Soccar);
        assert_eq!(arena.num_boost_pads(), SOCCAR_NUM_PADS);
        let configs = soccar_pad_configs();
        for (i, cfg) in configs.iter().enumerate() {
            let rs = arena.get_boost_pad_config(i);
            assert_vec_bits(cfg.pos, rs.pos, &format!("pad {i} pos"));
            assert_eq!(cfg.is_big, rs.is_big, "pad {i} is_big");
        }
        assert!(!configs[SMALL_PAD_8].is_big);
        assert!(!configs[SMALL_PAD_14].is_big);
        assert!(configs[BIG_PAD_15].is_big);
    }

    #[test]
    fn small_and_big_pad_pickup_amounts_clamping_and_drain_ulp() {
        if !load_soccar_meshes() {
            return;
        }
        let cds = [0.0f32; SOCCAR_NUM_PADS];
        let yaw_y = Mat3A::from_rotation_z(FRAC_PI_2);
        let drive = CarControls {
            throttle: 1.0,
            ..CarControls::DEFAULT
        };

        for start_boost in [0.0f32, 33.3, 50.0, 95.0, 99.9, 100.0] {
            let car = make_car_state(
                Vec3A::new(0.0, -1024.0 - 210.0, 17.5),
                Vec3A::new(0.0, 1200.0, 0.0),
                yaw_y,
                start_boost,
                true,
            );
            let mut ls = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car, &cds, true);
            let mut picked = None;
            for _ in 0..15 {
                let (ev, _, _) = ls.step(drive, &format!("small b={start_boost}"));
                picked = picked.or(ev);
            }
            if start_boost < 100.0 {
                assert_eq!(picked, Some(SMALL_PAD_14), "small b={start_boost}");
                assert!(ls.pads.picked_up_any());
            } else {
                assert_eq!(picked, None, "small b=100 must not pick up");
                assert!(!ls.pads.picked_up_any());
            }
        }

        for start_boost in [0.0f32, 33.333, 99.9, 100.0] {
            let car = make_car_state(
                Vec3A::new(-3584.0, -240.0, 17.5),
                Vec3A::new(0.0, 1200.0, 0.0),
                yaw_y,
                start_boost,
                true,
            );
            let mut ls = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car, &cds, true);
            let mut picked = None;
            for _ in 0..15 {
                let (ev, _, _) = ls.step(drive, &format!("big b={start_boost}"));
                picked = picked.or(ev);
            }
            if start_boost < 100.0 {
                assert_eq!(picked, Some(BIG_PAD_15), "big b={start_boost}");
                assert_eq!(ls.boost.to_bits(), 100.0f32.to_bits());
            } else {
                assert_eq!(picked, None, "big b=100 must not pick up");
            }
        }

        // Sweep across small pad 14 right around drain ticks 35..43 where `(boost / 100.0) != boost_amount`
        // by 1 ULP, verifying exact `0..1` fraction preservation on pickup and subsequent drain ticks.
        let mut cds_pad7_off = cds;
        cds_pad7_off[SMALL_PAD_7] = 4.0;
        let boost_drive = CarControls {
            throttle: 1.0,
            boost: true,
            ..CarControls::DEFAULT
        };
        let step_y = 2300.0 / 120.0;
        let mut saw_ulp_sensitive_pickup = false;
        for target_tick in 33..=44 {
            let y0 = -1192.0 - (target_tick as f32 + 0.5) * step_y;
            let car = make_car_state(
                Vec3A::new(0.0, y0, 17.0123),
                Vec3A::new(0.0, 2300.0, 0.0),
                yaw_y,
                33.3,
                true,
            );
            let mut ls = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car, &cds_pad7_off, true);
            for _ in 0..(target_tick + 8) {
                let (ev, _, pre_b) = ls.step(boost_drive, &format!("drain_ulp k={target_tick}"));
                if ev == Some(SMALL_PAD_14) {
                    let naive = (pre_b / 100.0 + 12.0 / 100.0).min(1.0) * 100.0;
                    if naive.to_bits() != ls.boost.to_bits() {
                        saw_ulp_sensitive_pickup = true;
                    }
                }
            }
        }
        assert!(
            saw_ulp_sensitive_pickup,
            "expected at least one drain tick where naive `boost / 100.0` differs by 1 ULP"
        );
    }

    #[test]
    fn wave1_p1_1_full_boost_retention_box_then_drain_pickup() {
        if !load_soccar_meshes() {
            return;
        }
        let cds = [0.0f32; SOCCAR_NUM_PADS];
        let layout = soccar_layout();

        // 1) Big pad 15 grounded diagonal exit at boost = 100.0 -> boost mid-retention outside cylinder.
        let big_pad = &layout.pads[BIG_PAD_15];
        let car = make_car_state(
            Vec3A::new(big_pad.config.pos.x + 135.0, 135.0, 19.0),
            Vec3A::new(300.0, 300.0, 0.0),
            Mat3A::from_rotation_z(FRAC_PI_4),
            100.0,
            true,
        );
        let mut ls = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car, &cds, true);
        let mut press_boost = false;
        let mut saw_outside_cyl_retained = false;
        let mut picked_outside_cyl = false;
        for _ in 0..20 {
            let ctrl = CarControls {
                throttle: 0.5,
                boost: press_boost,
                ..CarControls::DEFAULT
            };
            let (ev, frame_uu, _) = ls.step(ctrl, "p1_1_big");
            let outside_cyl = !overlaps_values(big_pad, frame_uu);
            let retained = (ls.pads.touching_mask() & (1u64 << BIG_PAD_15)) != 0;
            if outside_cyl && retained {
                saw_outside_cyl_retained = true;
                press_boost = true;
            }
            if ev == Some(BIG_PAD_15) {
                assert!(outside_cyl, "pickup should occur outside inner cylinder");
                picked_outside_cyl = true;
                break;
            }
        }
        assert!(saw_outside_cyl_retained);
        assert!(picked_outside_cyl);

        // 2) Small pad 14 airborne diagonal exit (yaw = 0) at boost = 100.0.
        let small_pad = &layout.pads[SMALL_PAD_14];
        let car_small = make_car_state(
            Vec3A::new(120.0, small_pad.config.pos.y + 120.0, 70.0),
            Vec3A::new(150.0, 150.0, 150.0),
            Mat3A::IDENTITY,
            100.0,
            false,
        );
        let mut ls_small = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car_small, &cds, false);
        let mut want_boost = false;
        let mut small_picked_outside = false;
        for _ in 0..15 {
            let ctrl = CarControls {
                boost: want_boost,
                ..CarControls::DEFAULT
            };
            let (ev, frame_uu, _) = ls_small.step(ctrl, "p1_1_small");
            let outside_cyl = !overlaps_values(small_pad, frame_uu);
            let retained = (ls_small.pads.touching_mask() & (1u64 << SMALL_PAD_14)) != 0;
            if outside_cyl && retained {
                want_boost = true;
            }
            if ev == Some(SMALL_PAD_14) {
                assert!(outside_cyl, "small pickup should occur outside cylinder");
                small_picked_outside = true;
                break;
            }
        }
        assert!(small_picked_outside);

        // 3) High-Z retention above `MAX_PAD_Z` (`168.0 UU`): nose-down Octane stays overlapping big pad box.
        let car_hi = make_car_state(
            Vec3A::new(big_pad.config.pos.x, 0.0, 160.0),
            Vec3A::new(100.0, 0.0, 400.0),
            Mat3A::from_rotation_y(85.0f32.to_radians()),
            100.0,
            false,
        );
        let mut ls_hi = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car_hi, &cds, false);
        let mut hi_boost = false;
        let mut hi_picked_above_max_z = false;
        for _ in 0..15 {
            let ctrl = CarControls {
                boost: hi_boost,
                ..CarControls::DEFAULT
            };
            let (ev, frame_uu, _) = ls_hi.step(ctrl, "p1_1_high_z");
            let post_z = ls_hi.arena.get_car_state(0).phys.pos.z;
            if post_z > MAX_PAD_Z && (ls_hi.pads.touching_mask() & (1u64 << BIG_PAD_15)) != 0 {
                hi_boost = true;
            }
            if ev == Some(BIG_PAD_15) {
                assert!(
                    post_z > MAX_PAD_Z,
                    "expected pickup while pos.z ({post_z}) > MAX_PAD_Z"
                );
                assert!(!overlaps_values(big_pad, frame_uu));
                hi_picked_above_max_z = true;
                break;
            }
        }
        assert!(hi_picked_above_max_z);
    }

    #[test]
    fn respawn_while_waiting_in_pad_half_tick_boundary_and_still_car() {
        if !load_soccar_meshes() {
            return;
        }
        let cds = [0.0f32; SOCCAR_NUM_PADS];
        let yaw_y = Mat3A::from_rotation_z(FRAC_PI_2);

        // Purely vertical car falling through active small pad 14 cannot acquire (`a < 1e-12`).
        let still_car = make_car_state(
            Vec3A::new(0.0, -1024.0, 140.0),
            Vec3A::ZERO,
            Mat3A::IDENTITY,
            20.0,
            false,
        );
        let mut ls_still = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, still_car, &cds, false);
        for _ in 0..25 {
            let (ev, _, _) = ls_still.step(CarControls::DEFAULT, "still_vertical");
            assert_eq!(ev, None);
            assert_eq!(ls_still.pads.touching_mask(), 0);
        }

        // Small pad 14: pick up on tick 0, brake to rest inside, blocked at +480, re-awarded at +481.
        let car_s = make_car_state(
            Vec3A::new(0.0, -1024.0 - 30.0, 17.0123),
            Vec3A::new(0.0, 80.0, 0.0),
            yaw_y,
            20.0,
            true,
        );
        let mut ls_s = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car_s, &cds, true);
        let (first, _, _) = ls_s.step(CarControls::DEFAULT, "small_respawn");
        assert_eq!(first, Some(SMALL_PAD_14));
        for elapsed_ticks in 1..=482 {
            if elapsed_ticks == 480 {
                assert_eq!(ls_s.pads.cooldown(SMALL_PAD_14).to_bits(), 0.0f32.to_bits());
                assert!(ls_s.pads.pad_state(SMALL_PAD_14).is_active());
            }
            let (ev, _, _) = ls_s.step(CarControls::DEFAULT, "small_respawn");
            if elapsed_ticks == 480 {
                assert_eq!(ev, None, "small pad must stay blocked at exact 480 ticks");
            } else if elapsed_ticks == 481 {
                assert_eq!(
                    ev,
                    Some(SMALL_PAD_14),
                    "small pad must respawn at 481 ticks"
                );
            } else {
                assert_eq!(ev, None, "unexpected pickup at elapsed={elapsed_ticks}");
            }
        }

        // Seeded tiny cooldown `0.001 s` on big pad 15 rounds to `ticks_since_pickup = 1200`:
        // blocked on tick 0, re-awarded on tick 1.
        let mut tiny_cds = cds;
        tiny_cds[BIG_PAD_15] = 0.001;
        let car_tiny = make_car_state(
            Vec3A::new(-3584.0, -30.0, 17.0123),
            Vec3A::new(0.0, 80.0, 0.0),
            yaw_y,
            10.0,
            true,
        );
        let mut ls_tiny = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car_tiny, &tiny_cds, true);
        assert_eq!(ls_tiny.step(CarControls::DEFAULT, "big_tiny").0, None);
        assert_eq!(
            ls_tiny.step(CarControls::DEFAULT, "big_tiny").0,
            Some(BIG_PAD_15)
        );

        // Full big pad 15 respawn: pick up at tick 0, drain a sliver before +1200, blocked at +1200,
        // re-awarded at +1201.
        let car_b = make_car_state(
            Vec3A::new(-3584.0, -30.0, 17.0123),
            Vec3A::new(0.0, 80.0, 0.0),
            yaw_y,
            10.0,
            true,
        );
        let mut ls_b = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car_b, &cds, true);
        assert_eq!(
            ls_b.step(CarControls::DEFAULT, "big_respawn").0,
            Some(BIG_PAD_15)
        );
        for elapsed_ticks in 1..=1202 {
            if elapsed_ticks == 1200 {
                assert_eq!(ls_b.pads.cooldown(BIG_PAD_15).to_bits(), 0.0f32.to_bits());
                assert!(ls_b.pads.pad_state(BIG_PAD_15).is_active());
            }
            let ctrl = CarControls {
                boost: elapsed_ticks == 1198,
                ..CarControls::DEFAULT
            };
            let (ev, _, _) = ls_b.step(ctrl, "big_respawn");
            if elapsed_ticks == 1200 {
                assert!(ls_b.boost < 100.0);
                assert_eq!(ev, None, "big pad must stay blocked at exact 1200 ticks");
            } else if elapsed_ticks == 1201 {
                assert_eq!(ev, Some(BIG_PAD_15), "big pad must respawn at 1201 ticks");
                assert_eq!(ls_b.boost.to_bits(), 100.0f32.to_bits());
            } else {
                assert_eq!(ev, None, "unexpected pickup at elapsed={elapsed_ticks}");
            }
        }
    }

    #[test]
    fn sequential_pickups_snapped_end_position_and_free_air_pairing() {
        if !load_soccar_meshes() {
            return;
        }
        let cds = [0.0f32; SOCCAR_NUM_PADS];
        let yaw_y = Mat3A::from_rotation_z(FRAC_PI_2);

        // 180-tick drive along x = -3584 crossing small pad 8 (-2484) and big pad 15 (0).
        let car = make_car_state(
            Vec3A::new(-3584.0, -2750.0, 17.0123),
            Vec3A::new(0.0, 2200.0, 0.0),
            yaw_y,
            20.0,
            true,
        );
        let mut ls = Lockstep::new_cooldowns(CarBodyConfig::OCTANE, car, &cds, true);
        let drive = CarControls {
            throttle: 1.0,
            ..CarControls::DEFAULT
        };
        let mut pickups = Vec::new();
        for _ in 0..180 {
            let (ev, _, _) = ls.step(drive, "seq");
            if let Some(idx) = ev {
                pickups.push(idx);
            }
        }
        assert_eq!(pickups, [SMALL_PAD_8, BIG_PAD_15]);

        // `reset()` clears snap cache, membership, cooldowns, and `picked_up_any`, keeping `arena_tick`.
        let tick_before = ls.pads.arena_tick();
        let last_pos = ls.arena.get_car_state(0).phys.pos;
        assert!(ls.pads.snapped_end_position(last_pos).is_some());
        ls.pads.reset();
        assert_eq!(ls.pads.arena_tick(), tick_before);
        assert!(ls.pads.snapped_end_position(last_pos).is_none());
        assert_eq!(ls.pads.touching_mask(), 0);
        assert!(!ls.pads.picked_up_any());
        assert!(ls.pads.cooldowns().iter().all(|&c| c.to_bits() == 0));

        // End-to-end `FreeAirCar` + `FastBoostPads` airborne glide over small pad 14.
        let air_car = make_car_state(
            Vec3A::new(0.0, -1250.0, 140.0),
            Vec3A::new(0.0, 1500.0, 200.0),
            yaw_y,
            40.0,
            false,
        );
        let mut arena = make_soccar_arena(CarBodyConfig::OCTANE);
        arena.seed_car_state(0, air_car);
        arena.refresh_car_sticky_gate(0);
        let mut fast = FreeAirCar::new(air_car, CarBodyConfig::OCTANE);
        let mut fast_pads = FastBoostPads::new_soccar_from_cooldowns(
            &cds,
            arena.tick_count(),
            &fast.state,
            CarBodyConfig::OCTANE,
        )
        .expect("valid seed");
        let mut boost_amt = fast.state.boost / 100.0;
        let mut saw_air_pickup = false;
        for t in 0..40 {
            let tick_start = fast.state.phys.pos;
            if t > 0 {
                let snapped = fast_pads
                    .snapped_end_position(tick_start)
                    .expect("cached snap on continuous tick");
                assert_vec_bits(snapped, quantize_pos_ue3(tick_start), "air snap");
            }
            fast.step_tick(CarControls::DEFAULT);
            let ev = fast_pads.after_car_step(
                &mut fast.state,
                &mut boost_amt,
                CarBodyConfig::OCTANE,
                tick_start,
            );
            arena.set_car_controls(0, CarControls::DEFAULT);
            let rs_ev = arena.step_tick().iter().find_map(|e| match e {
                ArenaEvent::CarPickupBoost(p) => Some(p.boost_pad_idx),
                _ => None,
            });
            assert_eq!(ev, rs_ev, "air tick={t} pickup");
            if ev == Some(SMALL_PAD_14) {
                saw_air_pickup = true;
            }
            let rs_car = arena.get_car_state(0);
            assert_vec_bits(fast.state.phys.pos, rs_car.phys.pos, &format!("air t={t}"));
            assert_eq!(fast.state.boost.to_bits(), rs_car.boost.to_bits());
        }
        assert!(saw_air_pickup);
    }

    #[test]
    fn seeded_cooldowns_traj_arena_reuse_and_duplicate_membership_restore() {
        if !load_soccar_meshes() {
            return;
        }
        let sample_cds = [
            0.0, -0.0, -0.5, 0.001, 0.004, 0.005, 0.05, 0.25, 1.234, 3.99, 4.0, 5.5, 9.99, 10.0,
            15.0,
        ];
        let cds: [f32; SOCCAR_NUM_PADS] = std::array::from_fn(|i| sample_cds[i % sample_cds.len()]);
        let yaw_y = Mat3A::from_rotation_z(FRAC_PI_2);

        let mut shared_arena = make_soccar_arena(CarBodyConfig::OCTANE);
        let start_car = make_car_state(
            Vec3A::new(-3584.0, -2500.0, 17.0123),
            Vec3A::new(0.0, 400.0, 0.0),
            yaw_y,
            25.0,
            true,
        );
        // Rollout 1 on fresh arena.
        let mut ls1 = Lockstep::seed_into_arena(
            &mut shared_arena,
            CarBodyConfig::OCTANE,
            start_car,
            &cds,
            false,
            true,
        );
        for _ in 0..20 {
            ls1.step(CarControls::DEFAULT, "reuse1");
        }
        // Carry over the stepped arena end state to test same-position reuse guard.
        shared_arena = ls1.arena;
        let same_pos = shared_arena.get_car_state(0).phys.pos;
        let same_pos_car = make_car_state(same_pos, Vec3A::new(0.0, 300.0, 0.0), yaw_y, 25.0, true);
        let mut ls2 = Lockstep::seed_into_arena(
            &mut shared_arena,
            CarBodyConfig::OCTANE,
            same_pos_car,
            &cds,
            false,
            true,
        );
        for _ in 0..15 {
            ls2.step(CarControls::DEFAULT, "reuse_same_pos");
        }
        // Far-position reuse without `reset_to_random_kickoff`.
        shared_arena = ls2.arena;
        let far_car = make_car_state(
            Vec3A::new(0.0, -1040.0, 17.0123),
            Vec3A::new(0.0, 250.0, 0.0),
            yaw_y,
            15.0,
            true,
        );
        let mut ls3 = Lockstep::seed_into_arena(
            &mut shared_arena,
            CarBodyConfig::OCTANE,
            far_car,
            &cds,
            false,
            true,
        );
        for _ in 0..15 {
            ls3.step(CarControls::DEFAULT, "reuse_far_pos");
        }

        // `new_from_states` with duplicate car-0 membership across pads + invalid/repeated car IDs.
        let mut states = vec![BoostPadState::DEFAULT; SOCCAR_NUM_PADS];
        for idx in [5usize, SMALL_PAD_14, 19] {
            states[idx].touching_car_idxs = vec![9, 0, 0, 2];
        }
        states[5].cooldown = 1.5;
        states[19].cooldown = 0.25;

        let mut arena = make_soccar_arena(CarBodyConfig::OCTANE);
        let drop_car = make_car_state(
            Vec3A::new(0.0, -1024.0, 140.0),
            Vec3A::ZERO,
            Mat3A::IDENTITY,
            50.0,
            false,
        );
        arena.seed_car_state(0, drop_car);
        for (i, st) in states.iter().enumerate() {
            arena.set_boost_pad_state(i, st.clone());
        }
        let pads =
            FastBoostPads::new_from_states(&states, arena.tick_count()).expect("valid states");
        let seeded = *arena.get_car_state(0);
        let mut ls_dup = Lockstep {
            arena,
            pads,
            body_cfg: CarBodyConfig::OCTANE,
            boost: seeded.boost,
            boost_amount: seeded.boost / 100.0,
            is_boosting: seeded.is_boosting,
            boosting_time: seeded.boosting_time,
            expect_snap: false,
            tick: 0,
        };
        ls_dup.assert_all_pads_match("dup_pre_step");
        // Pure vertical drop: cannot acquire via sweep, so pickup proves pad 14 was retained while
        // pads 5 and 19 were dropped.
        let (ev, _, _) = ls_dup.step(CarControls::DEFAULT, "dup_step");
        assert_eq!(ev, Some(SMALL_PAD_14));
        assert_eq!(ls_dup.pads.touching_mask(), 1u64 << SMALL_PAD_14);

        // `set_pad_state` live update matches `Arena::set_boost_pad_state`.
        let patched = BoostPadState {
            cooldown: 2.25,
            touching_car_idxs: Vec::new(),
        };
        ls_dup
            .arena
            .set_boost_pad_state(SMALL_PAD_14, patched.clone());
        ls_dup.pads.set_pad_state(SMALL_PAD_14, &patched);
        ls_dup.assert_all_pads_match("after_set_pad_state");

        // `new_from_states` validation checks.
        assert!(FastBoostPads::new_from_states(&states[..33], 0).is_none());
        states[0].cooldown = f32::NAN;
        assert!(FastBoostPads::new_from_states(&states, 0).is_none());
    }

    #[test]
    fn all_seven_stock_hitboxes_parity() {
        if !load_soccar_meshes() {
            return;
        }
        let cds = [0.0f32; SOCCAR_NUM_PADS];
        let layout = soccar_layout();
        let big_pad = &layout.pads[BIG_PAD_15];
        let yaw_y = Mat3A::from_rotation_z(FRAC_PI_2);

        for hb in ALL_HITBOXES {
            let body_cfg = hb.config();
            // 1) Diagonal full-boost retention-box pickup (exercises per-preset `hitbox_size`/`offset`).
            let car = make_car_state(
                Vec3A::new(big_pad.config.pos.x + 135.0, 135.0, 19.0),
                Vec3A::new(300.0, 300.0, 0.0),
                Mat3A::from_rotation_z(FRAC_PI_4),
                100.0,
                true,
            );
            let mut ls = Lockstep::new_cooldowns(body_cfg, car, &cds, true);
            let mut press_boost = false;
            let mut picked_outside = false;
            for _ in 0..25 {
                let ctrl = CarControls {
                    throttle: 0.5,
                    boost: press_boost,
                    ..CarControls::DEFAULT
                };
                let (ev, frame_uu, _) = ls.step(ctrl, &format!("hb_p1_1_{}", hb.name()));
                let outside_cyl = !overlaps_values(big_pad, frame_uu);
                if outside_cyl && (ls.pads.touching_mask() & (1u64 << BIG_PAD_15)) != 0 {
                    press_boost = true;
                }
                if ev == Some(BIG_PAD_15) {
                    assert!(outside_cyl, "{hb:?} expected pickup outside cylinder");
                    picked_outside = true;
                    break;
                }
            }
            assert!(picked_outside, "{hb:?} failed retention-box pickup");

            // 2) Standard small-pad pickup while boosting.
            let car_s = make_car_state(
                Vec3A::new(0.0, -1024.0 - 220.0, 19.0),
                Vec3A::new(0.0, 1100.0, 0.0),
                yaw_y,
                45.0,
                true,
            );
            let mut ls_s = Lockstep::new_cooldowns(body_cfg, car_s, &cds, true);
            let mut got_small = false;
            for _ in 0..20 {
                let ctrl = CarControls {
                    throttle: 1.0,
                    boost: true,
                    ..CarControls::DEFAULT
                };
                if ls_s.step(ctrl, &format!("hb_small_{}", hb.name())).0 == Some(SMALL_PAD_14) {
                    got_small = true;
                }
            }
            assert!(got_small, "{hb:?} failed small-pad pickup");
        }
    }

    #[test]
    fn randomized_lcg_trajectories_copy_branch_and_epoch_rebase() {
        if !load_soccar_meshes() {
            return;
        }
        let mut rng = Lcg(0x5eed_b005_7bad_c0de);
        let configs = soccar_pad_configs();
        let mut total_pickups = 0usize;

        for trial in 0..64 {
            let hb = ALL_HITBOXES[trial % ALL_HITBOXES.len()];
            let body_cfg = hb.config();
            let target_pad = rng.usize(SOCCAR_NUM_PADS);
            let pad_pos = configs[target_pad].pos;

            let grounded = rng.bool(0.55);
            let offset_xy = Vec3A::new(rng.f32(-260.0, 260.0), rng.f32(-260.0, 260.0), 0.0);
            let z = if grounded { 19.0 } else { rng.f32(55.0, 210.0) };
            let pos = Vec3A::new(
                (pad_pos.x + offset_xy.x).clamp(-3750.0, 3750.0),
                (pad_pos.y + offset_xy.y).clamp(-4750.0, 4750.0),
                z,
            );
            // Bias velocity vaguely toward the chosen pad so trajectories produce dense interactions.
            let to_pad = (pad_pos - pos).truncate().normalize_or_zero();
            let speed = if rng.bool(0.1) {
                rng.f32(0.0, 40.0)
            } else {
                rng.f32(250.0, 2250.0)
            };
            let vel = Vec3A::new(
                to_pad.x * speed + rng.f32(-300.0, 300.0),
                to_pad.y * speed + rng.f32(-300.0, 300.0),
                if grounded {
                    0.0
                } else {
                    rng.f32(-450.0, 450.0)
                },
            );
            let rot_mat = if grounded {
                Mat3A::from_rotation_z(rng.f32(-PI, PI))
            } else {
                let q = Quat::from_xyzw(
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                    rng.f32(-1.0, 1.0),
                )
                .normalize();
                Mat3A::from_quat(q)
            };
            let boost = if rng.bool(0.35) {
                100.0
            } else {
                rng.f32(0.0, 99.9)
            };
            let cds: [f32; SOCCAR_NUM_PADS] = std::array::from_fn(|_| {
                let r = rng.f32(0.0, 1.0);
                if r < 0.65 {
                    0.0
                } else if r < 0.85 {
                    rng.f32(0.001, 0.25)
                } else {
                    rng.f32(0.25, 10.0)
                }
            });

            let car = make_car_state(pos, vel, rot_mat, boost, grounded);
            let mut ls = Lockstep::new_cooldowns(body_cfg, car, &cds, grounded);
            let mut branch_snap: Option<Lockstep> = None;

            for t in 0..40 {
                if t == 12 && trial.is_multiple_of(8) {
                    branch_snap = Some(ls.snapshot());
                }
                let ctrl = CarControls {
                    throttle: rng.f32(-1.0, 1.0),
                    steer: rng.f32(-1.0, 1.0),
                    pitch: rng.f32(-1.0, 1.0),
                    yaw: rng.f32(-1.0, 1.0),
                    roll: rng.f32(-1.0, 1.0),
                    jump: rng.bool(0.12),
                    boost: rng.bool(0.45),
                    handbrake: rng.bool(0.15),
                };
                if ls.step(ctrl, &format!("lcg_{trial}")).0.is_some() {
                    total_pickups += 1;
                }
            }

            // Verify `Copy` mid-rollout branching (mirrors `FastRollSnaps` prefix skipping).
            if let Some(mut br) = branch_snap {
                for _ in 0..20 {
                    let ctrl = CarControls {
                        throttle: 1.0,
                        boost: true,
                        ..CarControls::DEFAULT
                    };
                    br.step(ctrl, &format!("lcg_branch_{trial}"));
                }
            }
        }
        assert!(
            total_pickups >= 10,
            "randomized suite should trigger many pickups (got {total_pickups})"
        );

        // Epoch rebase across `REBASE_TICK_OFFSET` (`30_000` ticks) preserves active cooldowns bit-exact.
        let mut cds = [0.0f32; SOCCAR_NUM_PADS];
        cds[0] = 4.0;
        let mut car = make_car_state(
            Vec3A::new(0.0, 0.0, 500.0),
            Vec3A::ZERO,
            Mat3A::IDENTITY,
            50.0,
            false,
        );
        let mut boost_amt = 0.5f32;
        let mut pads =
            FastBoostPads::new_soccar_from_cooldowns(&cds, 100, &car, CarBodyConfig::OCTANE)
                .expect("valid seed");
        // Advance just shy of the rebase boundary.
        for _ in 0..(usize::from(REBASE_TICK_OFFSET) - 10) {
            let start = car.phys.pos;
            assert_eq!(
                pads.after_car_step(&mut car, &mut boost_amt, CarBodyConfig::OCTANE, start),
                None
            );
        }
        // Trigger a big-pad pickup on pad 15 and an older small-pad pickup on pad 14 right before rebase.
        pads.set_pad_state(
            SMALL_PAD_14,
            &BoostPadState {
                cooldown: 0.05,
                touching_car_idxs: Vec::new(),
            },
        );
        let pickup_tick = pads.arena_tick();
        car.phys.pos = Vec3A::new(-3584.0, 10.0, 73.0);
        let got = pads.after_car_step(
            &mut car,
            &mut boost_amt,
            CarBodyConfig::OCTANE,
            Vec3A::new(-3584.0, -10.0, 73.0),
        );
        assert_eq!(got, Some(BIG_PAD_15));
        assert_eq!(car.boost.to_bits(), 100.0f32.to_bits());

        // Step across `REBASE_TICK_OFFSET` and verify exact `f32` cooldown formula for 25 ticks.
        car.phys.pos = Vec3A::new(0.0, 0.0, 500.0);
        for _ in 0..25 {
            let start = car.phys.pos;
            pads.after_car_step(&mut car, &mut boost_amt, CarBodyConfig::OCTANE, start);
            let elapsed = (pads.arena_tick() - pickup_tick) as f32 * TICK_TIME;
            let expected = (boost_pads::COOLDOWN_BIG - elapsed).max(0.0);
            assert_eq!(pads.cooldown(BIG_PAD_15).to_bits(), expected.to_bits());
        }
        assert_eq!(pads.gave_boost_rel[0], NO_PICKUP_REL);
        assert_eq!(pads.cooldown(0).to_bits(), 0.0f32.to_bits());
        assert_eq!(pads.cooldown(SMALL_PAD_14).to_bits(), 0.0f32.to_bits());
        assert_eq!(pads.arena_tick(), 100 + u64::from(REBASE_TICK_OFFSET) + 16);

        // Demoed car drops retained membership and clears `FLAG_FRAME_VALID` so a later
        // non-demoed step does not sweep from the pre-demo frame sample.
        let mut demo_car = make_car_state(
            Vec3A::new(0.0, -1024.0 + 10.0, 70.0),
            Vec3A::ZERO,
            Mat3A::IDENTITY,
            50.0,
            false,
        );
        pads.reset();
        let mut demo_amt = 0.5f32;
        assert_eq!(
            pads.after_car_step(
                &mut demo_car,
                &mut demo_amt,
                CarBodyConfig::OCTANE,
                Vec3A::new(0.0, -1024.0 - 10.0, 70.0),
            ),
            Some(SMALL_PAD_14)
        );
        assert_eq!(pads.touching_mask(), 1u64 << SMALL_PAD_14);
        demo_car.is_demoed = true;
        let demo_start = demo_car.phys.pos;
        assert_eq!(
            pads.after_car_step(
                &mut demo_car,
                &mut demo_amt,
                CarBodyConfig::OCTANE,
                demo_start
            ),
            None
        );
        assert_eq!(pads.touching_mask(), 0);
        assert_eq!(pads.flags & FLAG_FRAME_VALID, 0);
    }
}
