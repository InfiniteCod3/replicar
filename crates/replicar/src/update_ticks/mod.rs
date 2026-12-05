//! Update-tick inference: the tick whose server state each body update shows (docs/glossary.md,
//! "Update tick"). Offline: it uses later updates.
//!
//! An update is an exact server state from 0-4 ticks before the frame that carries it. Between two updates
//! of a body in smooth motion, the displacement along the mean velocity gives the elapsed ticks, which are
//! whole: chained, they fix every update of a run up to one shared start, and each frame bounds that start
//! (an update is no later than its frame and no earlier than the previous frame). Ball runs also continue
//! across hits, and are placed against the cars with a ball-minus-car offset estimated from the hits. A
//! replay saved by the server has every update at its frame's own tick and is detected as lag-free.

mod ball;
mod chains;

use std::collections::{BTreeMap, BTreeSet};

use glam::{Quat, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::CarBodyConfig;

use crate::decode::{CarLife, GameState, NetworkBody, NetworkFrame, NetworkReplay};
use crate::hitbox::Hitbox;
use ball::{BallHit, ball_hit_interval_ticks};
use chains::{
    ChainPacket, RawRun, Timeline, ballistic_apex_interval, chain_runs, implied_interval_ticks,
    keep_owned, owned_entries,
};

/// How far before its frame's own tick each update's server state is, in ticks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UpdateTicks {
    /// The ball's update in each frame, when its tick was inferred.
    pub ball: Vec<Option<u32>>,
    /// Each car's update, by car life and frame, when its tick was inferred.
    pub cars: BTreeMap<(CarLife, FrameIndex), u32>,
    /// The median over the frame's inferred car updates.
    pub car_median: Vec<Option<u32>>,
    /// The ball-minus-car offset in ticks that placed the ball runs, when it could be estimated, and the
    /// number of ball hits the chains bridged.
    pub ball_car_offset: Option<f32>,
    pub bridged_hits: usize,
    /// The replay was saved by the server: every body updated at a frame shares the same server tick
    /// (lag 0 everywhere unless consensus clock-slip solving absorbs half-tick frame-time rounding).
    pub lag_free: bool,
    /// The cars' runs of chained updates, ordered by car life and then by frame. Contact alignment moves
    /// whole runs.
    pub car_runs: Vec<CarRun>,
    /// The run (index in `car_runs`) of each car update that belongs to one.
    pub car_run_of: BTreeMap<(CarLife, FrameIndex), usize>,
    /// The ball's runs of chained updates, ordered by frame. Contact alignment may move whole runs.
    pub ball_runs: Vec<BallRun>,
    /// The run (index in `ball_runs`) of each ball update that belongs to one.
    pub ball_run_of: Vec<Option<usize>>,
}

/// One run of the ball's chained updates on the integer tick timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct BallRun {
    /// (frame, K): the update's server tick is `start + K` on the replay tick scale.
    pub entries: Vec<(FrameIndex, i64)>,
    /// The feasible starts, and the one chosen.
    pub lo: i64,
    pub hi: i64,
    pub start: i64,
}

/// One run of a car's chained updates on the integer tick timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct CarRun {
    pub life: CarLife,
    /// (frame, K): the update's server tick is `start + K` on the replay tick scale.
    pub entries: Vec<(FrameIndex, i64)>,
    /// The feasible starts, and the one chosen.
    pub lo: i64,
    pub hi: i64,
    pub start: i64,
}

/// Which frames' updates a masked evaluation hides; every inference must refuse to look at them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Withheld<'a>(pub Option<&'a [bool]>);

impl Withheld<'_> {
    pub(crate) fn contains(self, frame: usize) -> bool {
        self.0
            .is_some_and(|w| w.get(frame).copied().unwrap_or(false))
    }
}

/// A unit quaternion from replay x, y, z, w, or `None` when it is not finite or degenerate.
#[must_use]
pub fn quaternion(xyzw: [f32; 4]) -> Option<Quat> {
    let q = Quat::from_xyzw(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
    (q.is_finite() && q.length_squared() > 1e-8).then(|| q.normalize())
}

/// Every update at its frame's own tick: for a replay recorded without network delay.
#[must_use]
pub fn lag_free(network: &NetworkReplay) -> UpdateTicks {
    let frames = &network.frames;
    let mut ticks = UpdateTicks {
        ball: vec![None; frames.len()],
        ball_run_of: vec![None; frames.len()],
        car_median: vec![None; frames.len()],
        ..UpdateTicks::default()
    };
    for frame in frames {
        let f = frame.index;
        if updated_at(frame.ball.as_ref(), f) {
            ticks.ball[f.get()] = Some(0);
        }
        for car in &frame.cars {
            if updated_at(Some(&car.body), f) {
                ticks.car_median[f.get()] = Some(0);
                ticks.cars.insert((car.life, f), 0);
            }
        }
    }
    ticks
}

fn updated_at(body: Option<&NetworkBody>, frame: FrameIndex) -> bool {
    body.and_then(|b| b.position.as_ref())
        .is_some_and(|p| p.frame == frame)
}

/// True when `life` shows active boost, jump hold, dodge, double-jump activation, or decreasing
/// boost across `fa..=fb`, making a free-air ballistic-gravity interval unreliable.
fn apex_input_active(frames: &[NetworkFrame], life: CarLife, fa: usize, fb: usize) -> bool {
    let mut prev_boost: Option<f32> = None;
    for f in fa..=fb {
        let Some(car) = frames[f].cars.iter().find(|c| c.life == life) else {
            continue;
        };
        let inputs = &car.inputs;
        if inputs
            .boost_active_raw
            .as_ref()
            .is_some_and(|v| v.value % 2 == 1)
            || inputs
                .jump_active_raw
                .as_ref()
                .is_some_and(|v| v.value % 2 == 1)
            || inputs
                .dodge_active_raw
                .as_ref()
                .is_some_and(|v| v.value % 2 == 1)
            || inputs
                .double_jump_active_raw
                .as_ref()
                .is_some_and(|v| v.frame.get() == f && v.value % 2 == 1)
        {
            return true;
        }
        if let Some(b) = car.boost.as_ref().filter(|b| b.frame.get() == f) {
            if prev_boost.is_some_and(|prev| b.value + 0.1 < prev) {
                return true;
            }
            prev_boost = Some(b.value);
        }
    }
    false
}

/// Inputs to the shared host-replay per-frame clock solver.
struct ConsensusInputs<'a> {
    network: &'a NetworkReplay,
    timeline: &'a Timeline<'a>,
    withheld: Withheld<'a>,
    ball_packets: &'a [ChainPacket],
    ball_runs: &'a [RawRun],
    ball_hits: &'a [BallHit],
    ball_bridges: &'a BTreeMap<(usize, usize), i64>,
    car_packets: &'a BTreeMap<CarLife, Vec<ChainPacket>>,
    car_runs: &'a [(CarLife, RawRun)],
    car_bridges: &'a BTreeMap<(CarLife, usize, usize), i64>,
}

const CONSENSUS_MAX_LAG: usize = 3;
const CONSENSUS_STATES: usize = CONSENSUS_MAX_LAG + 1;
const CONSENSUS_MAX_SPAN_FRAMES: usize = 6;
const CONSENSUS_MAX_ACTIVE_GAP: i64 = 32;
const CONSENSUS_MAX_SLIP_DELTA: i64 = 2;
const CONSENSUS_TIGHT_ERR: f32 = 0.15;
const CONSENSUS_MODAL_MIN_ERR: f32 = 0.08;
const CONSENSUS_SINGLE_CAR_ERR: f32 = 0.12;
const CONSENSUS_SINGLE_BALL_ERR: f32 = 0.05;
const CONSENSUS_HALF_TICK_BAND: f64 = 0.25;
const CONSENSUS_MOVING_SPEED: f32 = 150.0;

fn near_half_tick(real_tick: f64) -> bool {
    real_tick.is_finite() && (real_tick.rem_euclid(1.0) - 0.5).abs() < CONSENSUS_HALF_TICK_BAND
}

fn link_residual(
    packets: &[ChainPacket],
    f1: usize,
    f2: usize,
    d_phys: i64,
    is_ball: bool,
) -> Option<f32> {
    let i1 = packets.binary_search_by_key(&f1, |p| p.frame).ok()?;
    let i2 = packets.binary_search_by_key(&f2, |p| p.frame).ok()?;
    let (pa, pb) = (&packets[i1], &packets[i2]);
    if let Some(imp) = implied_interval_ticks(pa, pb) {
        let err = (imp - d_phys as f32).abs();
        if err <= 0.25 {
            return Some(err);
        }
    }
    if !is_ball
        && let Some((d, err)) = ballistic_apex_interval(pa, pb)
        && d == d_phys
    {
        return Some(err);
    }
    None
}

fn moving_bodies_across(prev: &NetworkFrame, cur: &NetworkFrame) -> usize {
    let mut count = 0usize;
    let body_moving = |a: &NetworkBody, b: &NetworkBody| -> bool {
        let Some(va) = a.linear_velocity.as_ref().filter(|v| v.frame == prev.index) else {
            return false;
        };
        let Some(vb) = b.linear_velocity.as_ref().filter(|v| v.frame == cur.index) else {
            return false;
        };
        norm(va.value).max(norm(vb.value)) > CONSENSUS_MOVING_SPEED
    };
    if let (Some(ba), Some(bb)) = (prev.ball.as_ref(), cur.ball.as_ref())
        && body_moving(ba, bb)
    {
        count += 1;
    }
    for cb in &cur.cars {
        if let Some(ca) = prev.cars.iter().find(|c| c.life == cb.life)
            && body_moving(&ca.body, &cb.body)
        {
            count += 1;
        }
    }
    count
}

#[derive(Clone, Copy)]
struct VoteBucket {
    d: i64,
    count: u32,
    tight: u32,
    min_err: f32,
    ball_tight: bool,
}

impl Default for VoteBucket {
    fn default() -> Self {
        Self {
            d: 0,
            count: 0,
            tight: 0,
            min_err: f32::INFINITY,
            ball_tight: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct LinkVotes {
    len: u8,
    overflow: u32,
    buckets: [VoteBucket; 4],
}

impl LinkVotes {
    fn record(&mut self, d: i64, err: f32, is_ball: bool) {
        let tight = u32::from(err <= CONSENSUS_TIGHT_ERR);
        let ball_tight = is_ball && err <= CONSENSUS_SINGLE_BALL_ERR;
        let n = usize::from(self.len);
        for b in &mut self.buckets[..n] {
            if b.d == d {
                b.count = b.count.saturating_add(1);
                b.tight = b.tight.saturating_add(tight);
                b.min_err = b.min_err.min(err);
                b.ball_tight |= ball_tight;
                return;
            }
        }
        if n < self.buckets.len() {
            self.buckets[n] = VoteBucket {
                d,
                count: 1,
                tight,
                min_err: err,
                ball_tight,
            };
            self.len += 1;
        } else {
            self.overflow = self.overflow.saturating_add(1);
        }
    }

    /// Returns `(d_phys, weight, is_slip)` when the votes on this frame pair reach consensus.
    fn resolve(
        &self,
        d_frame: i64,
        span_modal: i64,
        rt1: f64,
        rt2: f64,
    ) -> Option<(i64, u64, bool)> {
        let n = usize::from(self.len);
        if n == 0 {
            return None;
        }
        let total: u32 = self.buckets[..n]
            .iter()
            .map(|b| b.count)
            .fold(self.overflow, u32::saturating_add);
        let best = self.buckets[..n].iter().max_by(|a, b| {
            a.count
                .cmp(&b.count)
                .then_with(|| (a.d == d_frame).cmp(&(b.d == d_frame)))
                .then_with(|| b.min_err.total_cmp(&a.min_err))
                .then_with(|| b.d.cmp(&a.d))
        })?;
        let disagree = total.saturating_sub(best.count);
        if best.d == d_frame {
            return (best.count >= disagree).then_some((d_frame, u64::from(best.count), false));
        }
        let delta = (best.d - d_frame).abs();
        if best.d < 1 || delta > CONSENSUS_MAX_SLIP_DELTA {
            return None;
        }
        let non_modal = span_modal > 0 && d_frame != span_modal;
        if best.count >= 2 {
            let majority_ok = if non_modal {
                best.count >= disagree.saturating_mul(2)
            } else {
                best.count > disagree.saturating_mul(2) && best.min_err <= CONSENSUS_MODAL_MIN_ERR
            };
            return (majority_ok && best.tight >= 2).then_some((
                best.d,
                u64::from(best.count),
                true,
            ));
        }
        // Single-body disagreeing link: only trust on a non-modal ±1 frame gap when the physics
        // interval tightly restores the modal cadence. For the ball with `span_modal <= 5`, the
        // chain's 25% speed-ratio gate prevents a single-tick velocity jump from aliasing `±1`
        // tick inside `0.05` ticks even when `first_time` offsets `real_tick` away from `.5`.
        if disagree == 0
            && non_modal
            && best.d == span_modal
            && delta == 1
            && ((best.min_err <= CONSENSUS_SINGLE_CAR_ERR
                && (near_half_tick(rt1) || near_half_tick(rt2)))
                || (best.ball_tight && span_modal <= 5))
        {
            return Some((best.d, 1, true));
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DpCost {
    collapse: u64,
    primary_err: u64,
    unlinked_changes: u64,
    lag_changes: u64,
    sum_lag: u64,
}

impl DpCost {
    const ZERO: Self = Self {
        collapse: 0,
        primary_err: 0,
        unlinked_changes: 0,
        lag_changes: 0,
        sum_lag: 0,
    };
    const INF: Self = Self {
        collapse: u64::MAX,
        primary_err: u64::MAX,
        unlinked_changes: u64::MAX,
        lag_changes: u64::MAX,
        sum_lag: u64::MAX,
    };
}

/// Shared per-frame server-tick clock solver for server/host-saved replays (`lag_free = true`).
///
/// Offline and host replays snapshot the ball and every car at the same integer server tick per
/// frame, but `frame.time` float drift and UE3 sub-tick physics remainder can cross `.5`-tick
/// rounding boundaries (`4, 4, 3, 4, ..., 5, 4`). This solver runs a deterministic 1D Viterbi DP
/// over a single shared lag `lag[f] ∈ 0..=gap[f].min(3)` per frame, resetting cleanly across
/// inactive play segments (`!Active`) and large gaps while returning `lag_free(network)` unchanged
/// when no trusted consensus link disagrees with the frame timeline.
fn lag_free_consensus(inputs: &ConsensusInputs<'_>) -> UpdateTicks {
    let frames = &inputs.network.frames;
    let n = frames.len();
    if n < 2 {
        return lag_free(inputs.network);
    }

    let mut mon_tick = vec![0i64; n];
    let mut gap = vec![0i64; n];
    let mut max_lag = vec![0usize; n];
    let mut is_active = vec![false; n];
    for f in 0..n {
        is_active[f] = frames[f]
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active);
        if f > 0 {
            let raw = inputs.timeline.tick(f);
            mon_tick[f] = raw.max(mon_tick[f - 1]);
            // `mon_tick[f - 1] >= timeline.tick(f - 1)`, so `gap[f]` stays inside both the
            // simulator's monotonic gap and `(timeline.tick(f) - timeline.tick(f - 1)).max(0)`.
            gap[f] = mon_tick[f] - mon_tick[f - 1];
            max_lag[f] = gap[f].clamp(0, CONSENSUS_MAX_LAG as i64) as usize;
        }
    }

    let mut gap_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut gap_total = 0usize;
    for f in 1..n {
        if is_active[f - 1]
            && is_active[f]
            && !inputs.withheld.contains(f - 1)
            && !inputs.withheld.contains(f)
            && gap[f] > 0
        {
            *gap_counts.entry(gap[f]).or_default() += 1;
            gap_total += 1;
        }
    }
    let modal_gap = gap_counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .filter(|&(_, count)| gap_total > 0 && count * 2 >= gap_total)
        .map_or(0, |(g, _)| g);

    let hit_pairs: BTreeSet<(usize, usize)> = inputs
        .ball_hits
        .iter()
        .map(|h| (h.frame_a, h.frame_b))
        .collect();

    let mut consec_votes = vec![LinkVotes::default(); n];
    let mut span_votes: BTreeMap<(usize, usize), LinkVotes> = BTreeMap::new();
    let mut record_pair =
        |f1: usize, f2: usize, d_phys: i64, packets: &[ChainPacket], is_ball: bool| {
            if f2 <= f1 || f2 - f1 > CONSENSUS_MAX_SPAN_FRAMES || d_phys < 1 {
                return;
            }
            if inputs.timeline.tick(f1) < mon_tick[f1] || inputs.timeline.tick(f2) < mon_tick[f2] {
                return;
            }
            let d_frame = mon_tick[f2] - mon_tick[f1];
            let err = if d_phys == d_frame {
                0.0
            } else {
                let Some(e) = link_residual(packets, f1, f2, d_phys, is_ball) else {
                    return;
                };
                e
            };
            if f2 - f1 == 1 {
                consec_votes[f2].record(d_phys, err, is_ball);
            } else {
                span_votes
                    .entry((f1, f2))
                    .or_default()
                    .record(d_phys, err, is_ball);
            }
        };

    for run in inputs.ball_runs {
        for pair in run.entries.windows(2) {
            let (f1, k1) = pair[0];
            let (f2, k2) = pair[1];
            if hit_pairs.contains(&(f1, f2)) || inputs.ball_bridges.contains_key(&(f1, f2)) {
                continue;
            }
            record_pair(f1, f2, k2 - k1, inputs.ball_packets, true);
        }
    }
    for (life, run) in inputs.car_runs {
        let Some(packets) = inputs.car_packets.get(life) else {
            continue;
        };
        for pair in run.entries.windows(2) {
            let (f1, k1) = pair[0];
            let (f2, k2) = pair[1];
            if inputs.car_bridges.contains_key(&(*life, f1, f2)) {
                continue;
            }
            record_pair(f1, f2, k2 - k1, packets, false);
        }
    }

    let mut step_link: Vec<Option<(i64, u64)>> = vec![None; n];
    let mut has_slip = false;
    for f in 1..n {
        if let Some((d_phys, weight, is_slip)) = consec_votes[f].resolve(
            gap[f],
            modal_gap,
            inputs.timeline.real_tick(f - 1),
            inputs.timeline.real_tick(f),
        ) {
            step_link[f] = Some((d_phys, weight));
            has_slip |= is_slip;
        }
    }

    if !span_votes.is_empty() {
        let mut ordered_spans: Vec<_> = span_votes.into_iter().collect();
        ordered_spans.sort_by_key(|&((f1, f2), _)| (f2 - f1, f1, f2));
        for ((f1, f2), votes) in ordered_spans {
            if !(f1 + 1..=f2).all(|g| step_link[g].is_none()) {
                continue;
            }
            let d_frame = mon_tick[f2] - mon_tick[f1];
            let span_modal = modal_gap.saturating_mul((f2 - f1) as i64);
            let Some((d_phys, weight, is_slip)) = votes.resolve(
                d_frame,
                span_modal,
                inputs.timeline.real_tick(f1),
                inputs.timeline.real_tick(f2),
            ) else {
                continue;
            };
            if !is_slip {
                if modal_gap > 0 && (f1 + 1..=f2).all(|g| gap[g] == modal_gap) {
                    for g in f1 + 1..=f2 {
                        step_link[g] = Some((gap[g], weight));
                    }
                }
                continue;
            }
            if modal_gap <= 0 {
                continue;
            }
            let delta = d_phys - d_frame;
            let mut slip_frame: Option<usize> = None;
            let mut ambiguous = false;
            for g in f1 + 1..=f2 {
                if gap[g] != modal_gap {
                    if slip_frame.is_some() {
                        ambiguous = true;
                        break;
                    }
                    slip_frame = Some(g);
                }
            }
            if !ambiguous
                && let Some(sg) = slip_frame
                && gap[sg] + delta >= 1
            {
                for g in f1 + 1..=f2 {
                    let d_g = if g == sg { gap[g] + delta } else { gap[g] };
                    step_link[g] = Some((d_g, weight));
                }
                has_slip = true;
            }
        }
    }

    if !has_slip {
        return lag_free(inputs.network);
    }

    let mut prev_cost = [DpCost::INF; CONSENSUS_STATES];
    prev_cost[0] = DpCost::ZERO;
    let mut back = vec![[0u8; CONSENSUS_STATES]; n];
    let best_prev_state = |costs: &[DpCost; CONSENSUS_STATES]| -> usize {
        (0..CONSENSUS_STATES).min_by_key(|&l| costs[l]).unwrap_or(0)
    };

    for f in 1..n {
        let mut cur_cost = [DpCost::INF; CONSENSUS_STATES];
        let goal_frame = !is_active[f]
            && is_active[f - 1]
            && frames[f]
                .game_state
                .as_ref()
                .is_some_and(|s| s.value == GameState::PostGoalScored);
        if !is_active[f] && !goal_frame {
            let best_prev = best_prev_state(&prev_cost);
            cur_cost[0] = prev_cost[best_prev];
            back[f][0] = best_prev as u8;
        } else if goal_frame {
            for cur_l in 0..=max_lag[f] {
                let mut best_cost = DpCost::INF;
                let mut best_prev = 0usize;
                for prev_l in 0..=max_lag[f - 1] {
                    if prev_cost[prev_l] == DpCost::INF {
                        continue;
                    }
                    let dlag = cur_l.abs_diff(prev_l) as u64;
                    let mut cand = prev_cost[prev_l];
                    cand.unlinked_changes = cand.unlinked_changes.saturating_add(dlag);
                    cand.lag_changes = cand.lag_changes.saturating_add(u64::from(dlag > 0));
                    cand.sum_lag = cand.sum_lag.saturating_add(cur_l as u64);
                    if cand < best_cost {
                        best_cost = cand;
                        best_prev = prev_l;
                    }
                }
                cur_cost[cur_l] = best_cost;
                back[f][cur_l] = best_prev as u8;
            }
        } else if !is_active[f - 1] || gap[f] > CONSENSUS_MAX_ACTIVE_GAP {
            let best_prev = best_prev_state(&prev_cost);
            for cur_l in 0..=max_lag[f] {
                let mut cand = prev_cost[best_prev];
                cand.sum_lag = cand.sum_lag.saturating_add(cur_l as u64);
                cur_cost[cur_l] = cand;
                back[f][cur_l] = best_prev as u8;
            }
        } else {
            let d_frame = gap[f];
            let link = step_link[f];
            let is_withheld_edge = inputs.withheld.contains(f) || inputs.withheld.contains(f - 1);
            let moving = if is_withheld_edge {
                0
            } else {
                moving_bodies_across(&frames[f - 1], &frames[f])
            };
            let near_half = link.is_none()
                && !is_withheld_edge
                && (near_half_tick(inputs.timeline.real_tick(f - 1))
                    || near_half_tick(inputs.timeline.real_tick(f)));
            for cur_l in 0..=max_lag[f] {
                let mut best_cost = DpCost::INF;
                let mut best_prev = 0usize;
                for prev_l in 0..=max_lag[f - 1] {
                    if prev_cost[prev_l] == DpCost::INF {
                        continue;
                    }
                    let dlag = cur_l.abs_diff(prev_l) as u64;
                    let actual_d = d_frame + prev_l as i64 - cur_l as i64;
                    let mut cand = prev_cost[prev_l];
                    if let Some((d_phys, weight)) = link {
                        let diff = (actual_d - d_phys).unsigned_abs();
                        if diff > 0 {
                            // Unchained bodies (e.g. a flipping or touching car) still share this
                            // server tick on `lag_free` replays; do not underweight a normal-gap
                            // confirmed frame or allow multi-tick (`diff > 1`) lag dumps on it.
                            let eff_w = if d_phys == d_frame {
                                weight.max(moving as u64)
                            } else {
                                weight
                            };
                            cand.primary_err =
                                cand.primary_err.saturating_add(eff_w.saturating_mul(diff));
                            if d_phys == d_frame && d_frame == modal_gap && moving > 0 {
                                cand.collapse =
                                    cand.collapse.saturating_add(eff_w.saturating_mul(diff));
                            } else if diff > 1 && moving > 0 {
                                cand.collapse =
                                    cand.collapse.saturating_add(eff_w.saturating_mul(diff - 1));
                            }
                        }
                        if actual_d == 0 && d_frame > 0 {
                            cand.collapse = cand.collapse.saturating_add(weight);
                        }
                    } else if is_withheld_edge {
                        cand.unlinked_changes = cand.unlinked_changes.saturating_add(dlag);
                    } else if dlag > 0 {
                        let non_modal_restore = modal_gap > 0
                            && d_frame != modal_gap
                            && actual_d == modal_gap
                            && (d_frame - modal_gap).abs() == 1;
                        let restores_modal = non_modal_restore && near_half;
                        if !restores_modal && moving > 0 {
                            if non_modal_restore {
                                cand.primary_err = cand.primary_err.saturating_add(1);
                            } else {
                                // Never dump accumulated lag onto an unlinked moving frame
                                // (typically a flip or ball touch on a normal modal-gap frame).
                                // Prefer leaving one slipped frame unfixed or resetting while idle.
                                cand.collapse = cand
                                    .collapse
                                    .saturating_add(dlag.saturating_mul(moving as u64));
                            }
                        }
                        if actual_d == 0 && d_frame > 0 && moving > 0 {
                            cand.collapse = cand.collapse.saturating_add(moving as u64);
                        }
                        cand.unlinked_changes = cand.unlinked_changes.saturating_add(dlag);
                    }
                    cand.lag_changes = cand.lag_changes.saturating_add(u64::from(dlag > 0));
                    cand.sum_lag = cand.sum_lag.saturating_add(cur_l as u64);
                    if cand < best_cost {
                        best_cost = cand;
                        best_prev = prev_l;
                    }
                }
                cur_cost[cur_l] = best_cost;
                back[f][cur_l] = best_prev as u8;
            }
        }
        prev_cost = cur_cost;
    }

    let mut lags = vec![0u32; n];
    let mut cur = (0..=max_lag[n - 1])
        .min_by_key(|&l| prev_cost[l])
        .unwrap_or(0);
    for f in (0..n).rev() {
        lags[f] = cur as u32;
        cur = usize::from(back[f][cur]);
    }

    let mut ticks = UpdateTicks {
        ball: vec![None; n],
        ball_run_of: vec![None; n],
        car_median: vec![None; n],
        ..UpdateTicks::default()
    };
    for frame in frames {
        let f = frame.index;
        if inputs.withheld.contains(f.get()) {
            continue;
        }
        let lag = lags[f.get()];
        if updated_at(frame.ball.as_ref(), f) {
            ticks.ball[f.get()] = Some(lag);
        }
        for car in &frame.cars {
            if updated_at(Some(&car.body), f) {
                ticks.car_median[f.get()] = Some(lag);
                ticks.cars.insert((car.life, f), lag);
            }
        }
    }
    ticks
}

/// The update of a body at a frame with both position and velocity, as a chain link.
fn chain_packet(body: &NetworkBody, frame: FrameIndex) -> Option<ChainPacket> {
    let position = body.position.as_ref().filter(|v| v.frame == frame)?;
    let velocity = body.linear_velocity.as_ref().filter(|v| v.frame == frame)?;
    Some(ChainPacket {
        frame: frame.get(),
        pos: position.value,
        vel: velocity.value,
    })
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn cosine(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (na, nb) = (norm(a), norm(b));
    if na > 1.0 && nb > 1.0 {
        (0..3).map(|i| a[i] * b[i]).sum::<f32>() / (na * nb)
    } else {
        0.0
    }
}

/// One car update for the hit gap: position, velocity, rotation and angular velocity (rad/s).
#[derive(Debug, Clone, Copy)]
struct CarSample {
    pos: Vec3A,
    vel: Vec3A,
    rot: Quat,
    ang: Vec3A,
}

/// Infer every update's tick from the chained motion of the ball and the cars. `loadout_hitboxes` selects
/// each car's hitbox from its body (else Octane), for the ball-car offset. Chains never bridge a withheld
/// frame.
#[must_use]
pub fn infer(network: &NetworkReplay, loadout_hitboxes: bool, withheld: Withheld) -> UpdateTicks {
    infer_bridged(network, loadout_hitboxes, withheld, &BTreeMap::new())
}

/// As `infer`, with the interval in ticks of car update pairs the motion does not chain, by (car life, first
/// update's frame, second's): a pair with one joins their runs (`crate::bridge`).
#[must_use]
pub fn infer_bridged(
    network: &NetworkReplay,
    loadout_hitboxes: bool,
    withheld: Withheld,
    bridges: &BTreeMap<(CarLife, usize, usize), i64>,
) -> UpdateTicks {
    infer_with_bridges(
        network,
        loadout_hitboxes,
        withheld,
        bridges,
        &BTreeMap::new(),
    )
}

/// As `infer_bridged`, also accepting exact ball intervals (first update's frame, second's) from a ball-only
/// RocketSim rollout (`crate::bridge`) for bounces, slow motion, and multi-frame gaps.
#[must_use]
pub(crate) fn infer_with_bridges(
    network: &NetworkReplay,
    loadout_hitboxes: bool,
    withheld: Withheld,
    bridges: &BTreeMap<(CarLife, usize, usize), i64>,
    ball_bridges: &BTreeMap<(usize, usize), i64>,
) -> UpdateTicks {
    let frames = &network.frames;
    let active = |f: usize| {
        frames[f]
            .game_state
            .as_ref()
            .is_some_and(|state| state.value == GameState::Active)
    };
    let bridge_ok = |a: usize, b: usize| {
        b > a
            && (a..=b).all(active)
            && !withheld.contains(a)
            && (a + 1..b).all(|f| !withheld.contains(f))
            && !withheld.contains(b)
    };
    let timeline = chains::Timeline::new(frames);

    // The ball: smooth motion between consecutive frames, and hits bridged by the free-flight paths.
    let ball_packets: Vec<ChainPacket> = frames
        .iter()
        .filter_map(|frame| {
            frame
                .ball
                .as_ref()
                .and_then(|body| chain_packet(body, frame.index))
        })
        .collect();
    let mut ball_hits: Vec<BallHit> = Vec::new();
    let mut ball_runs = chain_runs(
        &timeline,
        &ball_packets,
        1.0,
        |a, b| {
            // The implied interval is a displacement along the mean velocity: exact for constant
            // acceleration and biased only at second order in the turn angle, so smooth motion (rolling and
            // low bounces included) is usable, sharp changes (hits, bounces) are not. Tick-based span keeps
            // high-FPS replays (e.g. 120 Hz where ball updates arrive every 2-6 frames) from shattering.
            let (na, nb) = (norm(a.vel), norm(b.vel));
            bridge_ok(a.frame, b.frame)
                && timeline.tick(b.frame) - timeline.tick(a.frame) <= 12
                && na.min(nb) > 300.0
                && cosine(a.vel, b.vel) >= 0.97
                && (na - nb).abs() <= 0.25 * na.max(nb)
        },
        |a, b, d_lo, d_hi| {
            if !bridge_ok(a.frame, b.frame) {
                return None;
            }
            if let Some(&d) = ball_bridges.get(&(a.frame, b.frame))
                && d >= d_lo.max(1)
                && d <= d_hi
            {
                return Some(d);
            }
            if timeline.tick(b.frame) - timeline.tick(a.frame) > 16 {
                return None;
            }
            let (d, ticks_after_a, ball_pos) = ball_hit_interval_ticks(a, b, d_lo, d_hi)?;
            ball_hits.push(BallHit {
                frame_a: a.frame,
                frame_b: b.frame,
                ticks_after_a,
                ball_pos,
            });
            Some(d)
        },
    );

    // The cars: fast, smooth motion between updates of one car life, dodges excluded.
    let mut chains: BTreeMap<CarLife, Vec<ChainPacket>> = BTreeMap::new();
    let mut dodging: BTreeMap<CarLife, Vec<usize>> = BTreeMap::new();
    let mut samples: BTreeMap<(CarLife, usize), CarSample> = BTreeMap::new();
    let flat_poses = if loadout_hitboxes {
        crate::hitbox::flat_floor_poses(network, withheld)
    } else {
        std::collections::HashMap::new()
    };
    let mut hitboxes: BTreeMap<CarLife, CarBodyConfig> = BTreeMap::new();
    for frame in frames {
        let f = frame.index;
        for car in &frame.cars {
            if car
                .inputs
                .dodge_active_raw
                .as_ref()
                .is_some_and(|d| d.frame == f && d.value % 2 == 1)
            {
                dodging.entry(car.life).or_default().push(f.get());
            }
            let Some(packet) = chain_packet(&car.body, f) else {
                continue;
            };
            hitboxes.entry(car.life).or_insert_with(|| {
                if loadout_hitboxes {
                    let table = car
                        .body_product_id
                        .as_ref()
                        .and_then(|body| Hitbox::of_body(body.value));
                    let pose = car
                        .player
                        .as_ref()
                        .and_then(|pk| flat_poses.get(pk).copied());
                    Hitbox::resolve_with_pose(table, pose)
                        .unwrap_or_default()
                        .config()
                } else {
                    Hitbox::default().config()
                }
            });
            if let Some(rot) = car.body.rotation.as_ref().and_then(|r| quaternion(r.value)) {
                let ang = car
                    .body
                    .angular_velocity_raw
                    .as_ref()
                    .map_or([0.0; 3], |v| v.value);
                samples.insert(
                    (car.life, f.get()),
                    CarSample {
                        pos: Vec3A::from(packet.pos),
                        vel: Vec3A::from(packet.vel),
                        rot,
                        ang: Vec3A::from(ang) * 0.01,
                    },
                );
            }
            chains.entry(car.life).or_default().push(packet);
        }
    }
    let mut car_runs: Vec<(CarLife, RawRun)> = Vec::new();
    let mut car_owned: Vec<Vec<bool>> = Vec::new();
    for (life, packets) in &chains {
        let dodges = dodging.get(life).map_or(&[][..], Vec::as_slice);
        let runs = chain_runs(
            &timeline,
            packets,
            0.75,
            |a, b| {
                let (na, nb) = (norm(a.vel), norm(b.vel));
                bridge_ok(a.frame, b.frame)
                    && timeline.tick(b.frame) - timeline.tick(a.frame) <= 32
                    && na.min(nb) > 350.0
                    && cosine(a.vel, b.vel) >= 0.95
                    && (na - nb).abs() <= 0.4 * na.max(nb)
                    && !dodges.iter().any(|f| (a.frame..=b.frame).contains(f))
            },
            |a, b, d_lo, d_hi| {
                if !bridge_ok(a.frame, b.frame) {
                    return None;
                }
                if let Some(&d) = bridges.get(&(*life, a.frame, b.frame)) {
                    return Some(d);
                }
                if timeline.tick(b.frame) - timeline.tick(a.frame) > 32 {
                    return None;
                }
                let (d, _) = ballistic_apex_interval(a, b)?;
                if !(d_lo.max(1)..=d_hi).contains(&d) {
                    return None;
                }
                (!apex_input_active(frames, *life, a.frame, b.frame)).then_some(d)
            },
        );
        car_owned.extend(owned_entries(&runs));
        car_runs.extend(runs.into_iter().map(|run| (*life, run)));
    }

    // A replay saved by the server has every update at its frame's own tick, so its chain links equal the
    // gaps of the frame timeline (99.5-99.7% on two host replays; 13-47% on 36 client replays of the corpus).
    let (mut equal, mut total) = (0usize, 0usize);
    for run in ball_runs.iter().chain(car_runs.iter().map(|(_, run)| run)) {
        for pair in run.entries.windows(2) {
            total += 1;
            equal += usize::from(
                pair[1].1 - pair[0].1 == timeline.tick(pair[1].0) - timeline.tick(pair[0].0),
            );
        }
    }
    if total >= 200 && equal as f64 >= 0.9 * total as f64 {
        let mut ticks = if equal == total {
            lag_free(network)
        } else {
            lag_free_consensus(&ConsensusInputs {
                network,
                timeline: &timeline,
                withheld,
                ball_packets: &ball_packets,
                ball_runs: &ball_runs,
                ball_hits: &ball_hits,
                ball_bridges,
                car_packets: &chains,
                car_runs: &car_runs,
                car_bridges: bridges,
            })
        };
        ticks.lag_free = true;
        return ticks;
    }

    // The offset is estimated on the updates it is applied to: an update shared by two runs counts once.
    let ball_owned = owned_entries(&ball_runs);
    let owned_car_runs: Vec<(CarLife, RawRun)> = car_runs
        .iter()
        .zip(&car_owned)
        .map(|((life, run), owned)| (*life, keep_owned(run, owned)))
        .collect();
    let offset = ball::estimate_ball_car_offset(
        &ball_hits,
        &ball_runs,
        &owned_car_runs,
        &samples,
        &hitboxes,
    );
    if let Some(offset) = offset {
        ball::place_ball_runs(&mut ball_runs, &owned_car_runs, offset);
    }

    let mut ticks = UpdateTicks {
        ball: vec![None; frames.len()],
        ball_run_of: vec![None; frames.len()],
        car_median: vec![None; frames.len()],
        ball_car_offset: offset,
        bridged_hits: ball_hits.len(),
        ..UpdateTicks::default()
    };
    let before_frame =
        |frame: usize, server_tick: i64| (timeline.tick(frame) - server_tick).max(0) as u32;
    for (run, owned) in ball_runs.iter().zip(&ball_owned) {
        let index = ticks.ball_runs.len();
        for (&(frame, k), &own) in run.entries.iter().zip(owned) {
            if own {
                ticks.ball[frame] = Some(before_frame(frame, run.start + k));
                ticks.ball_run_of[frame] = Some(index);
            }
        }
        ticks.ball_runs.push(BallRun {
            entries: run
                .entries
                .iter()
                .map(|&(f, k)| (FrameIndex(f as u32), k))
                .collect(),
            lo: run.lo,
            hi: run.hi,
            start: run.start,
        });
    }
    let mut per_frame: Vec<Vec<u32>> = vec![Vec::new(); frames.len()];
    for ((life, run), owned) in car_runs.iter().zip(&car_owned) {
        let index = ticks.car_runs.len();
        for (&(frame, k), &own) in run.entries.iter().zip(owned) {
            if own {
                let lag = before_frame(frame, run.start + k);
                per_frame[frame].push(lag);
                let key = (*life, FrameIndex(frame as u32));
                ticks.cars.insert(key, lag);
                ticks.car_run_of.insert(key, index);
            }
        }
        ticks.car_runs.push(CarRun {
            life: *life,
            entries: run
                .entries
                .iter()
                .map(|&(f, k)| (FrameIndex(f as u32), k))
                .collect(),
            lo: run.lo,
            hi: run.hi,
            start: run.start,
        });
    }
    for (frame, mut values) in per_frame.into_iter().enumerate() {
        if !values.is_empty() {
            values.sort_unstable();
            ticks.car_median[frame] = Some(values[values.len() / 2]);
        }
    }
    ticks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{frame, moving_body, replay};

    /// Updates are exact whole-tick server states from up to a frame before their frame; the frame times
    /// jitter a little, which pins the absolute tick.
    const TRUE_TICKS_BEFORE: [i64; 16] = [2, 0, 3, 1, 3, 0, 2, 1, 3, 0, 1, 2, 3, 0, 2, 1];
    const VELOCITY: [f32; 3] = [1200.0, 300.0, 0.0];

    fn frame_tick(index: usize) -> f32 {
        4.0 * index as f32 + 0.3 * (index % 3) as f32
    }

    fn ball_replay() -> NetworkReplay {
        replay(
            TRUE_TICKS_BEFORE
                .iter()
                .enumerate()
                .map(|(index, before)| {
                    let server_tick = 4.0 * index as f32 - *before as f32;
                    let position = [
                        VELOCITY[0] * server_tick / 120.0,
                        VELOCITY[1] * server_tick / 120.0,
                        400.0,
                    ];
                    let mut f = frame(index as u32, frame_tick(index) / 120.0, 4.0 / 120.0);
                    f.ball = Some(moving_body(index as u32, position, VELOCITY));
                    f
                })
                .collect(),
        )
    }

    #[test]
    fn whole_tick_updates_get_their_exact_tick() {
        let ticks = infer(&ball_replay(), true, Withheld::default());
        for (index, truth) in TRUE_TICKS_BEFORE.iter().enumerate() {
            let expected = frame_tick(index).round() as i64 - (4 * index as i64 - truth);
            assert_eq!(
                ticks.ball[index].map(i64::from),
                Some(expected),
                "frame {index}"
            );
        }
    }

    /// Half-tick offsets are not whole-tick physics: the exact chains reject them.
    #[test]
    fn fractional_ticks_are_rejected() {
        let mut network = ball_replay();
        for (index, f) in network.frames.iter_mut().enumerate() {
            let position = f.ball.as_mut().unwrap().position.as_mut().unwrap();
            position.value[0] += 0.5 * (index % 2) as f32 * VELOCITY[0] / 120.0;
        }
        let ticks = infer(&network, true, Withheld::default());
        assert!(ticks.ball.iter().all(Option::is_none));
    }

    /// A withheld frame breaks the chain: no pair bridges it.
    #[test]
    fn no_chain_bridges_a_withheld_frame() {
        let mut network = ball_replay();
        network.frames[5].ball = network.frames[4].ball.clone();
        let withheld: Vec<bool> = (0..TRUE_TICKS_BEFORE.len()).map(|i| i == 5).collect();
        let ticks = infer(&network, true, Withheld(Some(&withheld)));
        assert!(ticks.ball[5].is_none());
        assert!(ticks.ball[4].is_some() && ticks.ball[6].is_some());
    }

    /// High-FPS replays (e.g. 120 Hz, 1 tick per frame) where body updates arrive every 4 frames still chain
    /// cleanly using tick-based spans rather than 30 Hz frame-count limits.
    #[test]
    fn high_fps_updates_chain_across_multi_frame_gaps() {
        let mut frames = Vec::new();
        for f in 0..40usize {
            let mut fr = frame(f as u32, f as f32 / 120.0, 1.0 / 120.0);
            if f % 4 == 0 {
                let lag = (f / 4) % 2;
                let server_tick = (f - lag) as f32;
                let pos = [
                    VELOCITY[0] * server_tick / 120.0,
                    VELOCITY[1] * server_tick / 120.0,
                    400.0,
                ];
                fr.ball = Some(moving_body(f as u32, pos, VELOCITY));
            }
            frames.push(fr);
        }
        let ticks = infer(&replay(frames), true, Withheld::default());
        for f in (0..40).step_by(4) {
            assert_eq!(ticks.ball[f], Some(((f / 4) % 2) as u32), "frame {f}");
        }
    }

    /// A single packet whose true server tick falls half a tick earlier than the previous frame's rounded
    /// timestamp does not shatter an exact physics chain or shift the following run late.
    #[test]
    fn early_arrival_jitter_does_not_shatter_chain() {
        let mut frames = Vec::new();
        // Frame 4 arrives at 15.7 ticks (rounds to 16), and frame 5 carries tick 15 (0.7 ticks earlier than
        // frame 4's real time): the whole chain stays one run and keeps frame 6+ at their exact server ticks.
        let frame_ticks = [0.0f32, 4.0, 8.0, 12.0, 15.7, 19.8, 23.8, 27.8, 31.8, 35.8];
        let server_ticks = [0i64, 3, 7, 10, 14, 15, 22, 26, 30, 34];
        for (i, (&ft, &st)) in frame_ticks.iter().zip(&server_ticks).enumerate() {
            let delta = if i == 0 {
                4.0 / 120.0
            } else {
                (ft - frame_ticks[i - 1]) / 120.0
            };
            let pos = [
                VELOCITY[0] * st as f32 / 120.0,
                VELOCITY[1] * st as f32 / 120.0,
                400.0,
            ];
            let mut fr = frame(i as u32, ft / 120.0, delta);
            fr.ball = Some(moving_body(i as u32, pos, VELOCITY));
            frames.push(fr);
        }
        let ticks = infer(&replay(frames), true, Withheld::default());
        assert_eq!(ticks.ball_runs.len(), 1);
        for (i, (&ft, &st)) in frame_ticks.iter().zip(&server_ticks).enumerate() {
            let expected = (ft.round() as i64 - st) as u32;
            assert_eq!(ticks.ball[i], Some(expected), "frame {i}");
        }
    }

    /// The early-arrival jitter margin keeps chains intact, but the run's exposed `lo..=hi` range must stay
    /// near the minimum window violation so downstream placement cannot shift the run into clamped ticks.
    #[test]
    fn run_bounds_exclude_high_violation_jitter_starts() {
        let ticks = infer(&ball_replay(), true, Withheld::default());
        assert_eq!(ticks.ball_runs.len(), 1);
        let run = &ticks.ball_runs[0];
        assert_eq!(run.lo, run.start);
        assert_eq!(run.hi, run.start);
    }

    fn make_car(
        actor: i32,
        frame_idx: u32,
        pos: [f32; 3],
        vel: [f32; 3],
    ) -> crate::decode::NetworkCar {
        crate::decode::NetworkCar {
            life: CarLife {
                actor: crate::decode::ActorId(actor),
                created: FrameIndex(0),
            },
            player: None,
            player_link_active: false,
            team: None,
            body_product_id: None,
            body: moving_body(frame_idx, pos, vel),
            boost: None,
            boost_raw: None,
            inputs: crate::decode::NetworkInputs::default(),
            spawn_pose: None,
        }
    }

    fn build_host_replay(
        frame_real_ticks: &[f32],
        states: &[GameState],
        outlier_car1_frame: Option<usize>,
        only_car1_at_outlier: bool,
    ) -> NetworkReplay {
        let life_vel_1 = [900.0f32, 200.0, 0.0];
        let life_vel_2 = [-700.0f32, 500.0, 0.0];
        let mut frames = Vec::with_capacity(frame_real_ticks.len());
        let mut car1_offset = 0i64;
        for (i, (&rt, gs)) in frame_real_ticks.iter().zip(states).enumerate() {
            if outlier_car1_frame == Some(i) {
                car1_offset -= 1;
            }
            let delta = if i == 0 {
                4.0 / 120.0
            } else {
                (rt - frame_real_ticks[i - 1]) / 120.0
            };
            let mut fr = frame(i as u32, rt / 120.0, delta);
            fr.game_state = Some(crate::testkit::sent(gs.clone(), i as u32));
            let st = (4 * i) as f32;
            let hide_others =
                only_car1_at_outlier && outlier_car1_frame.is_some_and(|of| i == of || i + 1 == of);
            if !hide_others {
                fr.ball = Some(moving_body(
                    i as u32,
                    [VELOCITY[0] * st / 120.0, VELOCITY[1] * st / 120.0, 400.0],
                    VELOCITY,
                ));
            }
            let st1 = (4 * i as i64 + car1_offset) as f32;
            fr.cars.push(make_car(
                1,
                i as u32,
                [
                    life_vel_1[0] * st1 / 120.0,
                    life_vel_1[1] * st1 / 120.0,
                    20.0,
                ],
                life_vel_1,
            ));
            if !hide_others {
                fr.cars.push(make_car(
                    2,
                    i as u32,
                    [life_vel_2[0] * st / 120.0, life_vel_2[1] * st / 120.0, 20.0],
                    life_vel_2,
                ));
            }
            frames.push(fr);
        }
        replay(frames)
    }

    fn cumulative_ticks(gaps: &[f32]) -> Vec<f32> {
        let mut rts = Vec::with_capacity(gaps.len());
        let mut acc = 0.0f32;
        for (i, &g) in gaps.iter().enumerate() {
            if i > 0 {
                acc += g;
            }
            rts.push(acc);
        }
        rts
    }

    #[test]
    fn lag_free_consensus_fixes_half_tick_rounding_slips() {
        // 85 frames with 2 cars + ball -> ~250 links (>= 200 host detection threshold).
        // Frame 0 is Countdown; active frame gaps include `4, 4, 3, 4, 4, 5, 4` half-tick slips
        // while every body actually stepped 4 server ticks per frame.
        let n = 85usize;
        let mut gaps = vec![4.0f32; n];
        gaps[0] = 0.0;
        gaps[10] = 3.0;
        gaps[13] = 5.0;
        gaps[40] = 5.0;
        gaps[44] = 3.0;
        let rts = cumulative_ticks(&gaps);
        let mut states = vec![GameState::Active; n];
        states[0] = GameState::Countdown;

        let net = build_host_replay(&rts, &states, None, false);
        let ticks = infer(&net, false, Withheld::default());
        assert!(ticks.lag_free);
        let life1 = CarLife {
            actor: crate::decode::ActorId(1),
            created: FrameIndex(0),
        };
        let life2 = CarLife {
            actor: crate::decode::ActorId(2),
            created: FrameIndex(0),
        };
        let timeline = Timeline::new(&net.frames);
        for f in 1..n {
            let max_allowed = (timeline.tick(f) - timeline.tick(f - 1)).max(0) as u32;
            let lag = ticks.ball[f].expect("ball updated");
            assert!(lag <= max_allowed, "frame {f}: lag {lag} > {max_allowed}");
            assert_eq!(ticks.car_median[f], Some(lag), "frame {f} median");
            assert_eq!(
                ticks.cars.get(&(life1, FrameIndex(f as u32))).copied(),
                Some(lag),
                "frame {f} car1"
            );
            assert_eq!(
                ticks.cars.get(&(life2, FrameIndex(f as u32))).copied(),
                Some(lag),
                "frame {f} car2"
            );
            if f >= 2 {
                let st_prev = timeline.tick(f - 1) - i64::from(ticks.ball[f - 1].unwrap());
                let st_cur = timeline.tick(f) - i64::from(lag);
                assert_eq!(st_cur - st_prev, 4, "frame {f} server tick delta");
            }
        }
        // Slip-free host replay stays strictly `lag == 0` everywhere.
        let clean_rts: Vec<f32> = (0..n).map(|i| 4.0 * i as f32).collect();
        let clean_ticks = infer(
            &build_host_replay(&clean_rts, &states, None, false),
            false,
            Withheld::default(),
        );
        assert!(clean_ticks.lag_free);
        assert!(clean_ticks.ball.iter().all(|&b| b == Some(0)));
        assert!(clean_ticks.cars.values().all(|&l| l == 0));

        // Single-car disagreeing outlier on a normal modal-gap frame is ignored when other bodies
        // agree with `d_frame` AND when that car is the sole moving body.
        for only_car1 in [false, true] {
            let outlier_ticks = infer(
                &build_host_replay(&clean_rts, &states, Some(30), only_car1),
                false,
                Withheld::default(),
            );
            assert!(outlier_ticks.lag_free);
            assert!(
                outlier_ticks.ball.iter().flatten().all(|&l| l == 0),
                "only_car1={only_car1}"
            );
            assert!(
                outlier_ticks.cars.values().all(|&l| l == 0),
                "only_car1={only_car1}"
            );
        }
    }

    #[test]
    fn lag_free_consensus_resets_across_inactive_segments() {
        // Two active segments, each with 3 monotonic `d_frame = 3` slips (6 total > MAX_LAG = 3),
        // separated by PostGoalScored -> ReplayPlayback -> Countdown. Segment 1 also ends on a
        // `5`-slip (leaving `lag = 1`) so we verify the goal frame carries `lag = 1` before reset.
        let n = 130usize;
        let mut states = vec![GameState::Active; n];
        states[0] = GameState::Countdown;
        states[61] = GameState::PostGoalScored;
        states[62] = GameState::ReplayPlayback;
        states[63] = GameState::Countdown;

        let mut gaps = vec![4.0f32; n];
        gaps[0] = 0.0;
        for slip in [12usize, 26, 40, 76, 92, 108] {
            gaps[slip] = 3.0;
        }
        gaps[55] = 5.0;
        let rts = cumulative_ticks(&gaps);

        let net = build_host_replay(&rts, &states, None, false);
        let ticks = infer(&net, false, Withheld::default());
        assert!(ticks.lag_free);
        let timeline = Timeline::new(&net.frames);
        for f in 1..n {
            let max_allowed = (timeline.tick(f) - timeline.tick(f - 1)).max(0) as u32;
            let lag = ticks.ball[f].expect("ball updated");
            assert!(
                lag <= max_allowed && lag <= CONSENSUS_MAX_LAG as u32,
                "frame {f}: {lag}"
            );
        }
        // Every active interior step in both segments has exact 4-tick spacing.
        for range in [2..61usize, 65..n] {
            for f in range {
                let st_prev = timeline.tick(f - 1) - i64::from(ticks.ball[f - 1].unwrap());
                let st_cur = timeline.tick(f) - i64::from(ticks.ball[f].unwrap());
                assert_eq!(st_cur - st_prev, 4, "frame {f} server tick delta");
            }
        }
        // Goal frame inherits the segment's trailing lag (`1`), then inactive frames reset to `0`.
        assert_eq!(ticks.ball[60], Some(1));
        assert_eq!(ticks.ball[61], Some(1));
        assert_eq!(ticks.ball[62], Some(0));
        assert_eq!(ticks.ball[63], Some(0));
        // Segment 2 starts fresh at `lag = 3` to absorb its 3 monotonic `3`-slips cleanly.
        assert_eq!(ticks.ball[64], Some(3));
        assert_eq!(ticks.ball[108], Some(0));
    }

    #[test]
    fn ballistic_apex_chains_car_run_across_vertical_reversal() {
        const DT: f32 = 1.0 / 120.0;
        const GRAVITY_Z: f32 = -650.0;
        // Pure vertical-reversal arc from `v_z = +150` through `0` down to `-150` (`cosine < 0`
        // across the apex, total speed always `< 350 UU/s`). Bullet symplectic Euler ticks.
        let true_lags: [i64; 15] = [1, 2, 0, 3, 1, 2, 0, 1, 2, 0, 1, 2, 3, 1, 2];
        let mut p_by_tick = vec![[0.0f32, 0.0, 600.0]];
        let mut v_by_tick = vec![[0.0f32, 0.0, 150.0]];
        for _ in 0..80 {
            let prev_v = *v_by_tick.last().unwrap();
            let prev_p = *p_by_tick.last().unwrap();
            let next_v = [prev_v[0], prev_v[1], prev_v[2] + GRAVITY_Z * DT];
            let next_p = [
                prev_p[0] + next_v[0] * DT,
                prev_p[1] + next_v[1] * DT,
                prev_p[2] + next_v[2] * DT,
            ];
            v_by_tick.push(next_v);
            p_by_tick.push(next_p);
        }
        let life = CarLife {
            actor: crate::decode::ActorId(7),
            created: FrameIndex(0),
        };
        let build_arc = |boost_frame: Option<usize>, hit_frame: Option<usize>| -> NetworkReplay {
            let mut frames = Vec::with_capacity(true_lags.len());
            for (i, &before) in true_lags.iter().enumerate() {
                let ft = 4.0 * (i as f32 + 1.0) + 0.3 * (i % 3) as f32;
                let st = (4 * (i as i64 + 1) - before) as usize;
                let mut vel = v_by_tick[st];
                if hit_frame == Some(i) {
                    vel[0] += 120.0;
                    vel[2] += 40.0;
                }
                let mut car = make_car(7, i as u32, p_by_tick[st], vel);
                if boost_frame == Some(i) {
                    car.inputs.boost_active_raw = Some(crate::testkit::sent(1, i as u32));
                }
                let mut fr = frame(i as u32, ft / 120.0, 4.0 / 120.0);
                fr.cars.push(car);
                frames.push(fr);
            }
            replay(frames)
        };

        let net = build_arc(None, None);
        // Confirm the synthetic arc truly spans `+150` to `<= -150` with a `cosine < 0` reversal.
        let v_first = net.frames[0].cars[0]
            .body
            .linear_velocity
            .as_ref()
            .unwrap()
            .value;
        let v_last = net.frames[true_lags.len() - 1].cars[0]
            .body
            .linear_velocity
            .as_ref()
            .unwrap()
            .value;
        assert!(v_first[2] > 120.0 && v_last[2] < -150.0);
        assert!(net.frames.windows(2).any(|w| {
            let va = w[0].cars[0].body.linear_velocity.as_ref().unwrap().value;
            let vb = w[1].cars[0].body.linear_velocity.as_ref().unwrap().value;
            cosine(va, vb) < 0.0
        }));

        let ticks = infer(&net, false, Withheld::default());
        assert_eq!(ticks.car_runs.len(), 1);
        assert_eq!(ticks.car_runs[0].entries.len(), true_lags.len());
        let timeline = Timeline::new(&net.frames);
        for (i, &before) in true_lags.iter().enumerate() {
            let expected = (timeline.tick(i) - (4 * i as i64 - before)) as u32;
            assert_eq!(
                ticks.cars.get(&(life, FrameIndex(i as u32))).copied(),
                Some(expected),
                "frame {i}"
            );
        }

        // Boosting flag breaks the ballistic apex chain at the boosted frame.
        let boosted = infer(&build_arc(Some(7), None), false, Withheld::default());
        assert_eq!(boosted.car_runs.len(), 2);
        assert!(!boosted.cars.contains_key(&(life, FrameIndex(7))));

        // Physics perturbation (mid-air boost/hit impulse without input flag) also breaks it.
        let hit = infer(&build_arc(None, Some(7)), false, Withheld::default());
        assert_eq!(hit.car_runs.len(), 2);
        assert!(!hit.cars.contains_key(&(life, FrameIndex(7))));
    }

    #[test]
    fn lag_free_consensus_never_dumps_lag_onto_moving_modal_frame() {
        // 6 uncompensated `3`-tick slips inside one uninterrupted active segment exceed
        // `CONSENSUS_MAX_LAG = 3`, with an unlinked moving frame (velocity jump) in the middle.
        // The solver may leave excess slips at `actual_d = 3`, but must never fabricate a
        // multi-tick reset (`actual_d = 1` or `7`) on a normal `gap = 4` moving frame.
        let n = 110usize;
        let mut gaps = vec![4.0f32; n];
        gaps[0] = 0.0;
        for f in [12, 24, 36, 56, 72, 88] {
            gaps[f] = 3.0;
        }
        let rts = cumulative_ticks(&gaps);
        let mut states = vec![GameState::Active; n];
        states[0] = GameState::Countdown;

        let mut net = build_host_replay(&rts, &states, None, false);
        // Simulate a mid-play flip/touch at frame 46 breaking chain links while cars still move.
        for car in &mut net.frames[46].cars {
            if let Some(v) = car.body.linear_velocity.as_mut() {
                v.value[0] += 400.0;
            }
        }
        if let Some(ball) = net.frames[46].ball.as_mut()
            && let Some(v) = ball.linear_velocity.as_mut()
        {
            v.value[1] -= 400.0;
        }

        let ticks = infer(&net, false, Withheld::default());
        assert!(ticks.lag_free);
        let life1 = CarLife {
            actor: crate::decode::ActorId(1),
            created: FrameIndex(0),
        };
        let tl = Timeline::new(&net.frames);
        for f in 2..n {
            let prev_l = ticks.cars[&(life1, FrameIndex((f - 1) as u32))] as i64;
            let cur_l = ticks.cars[&(life1, FrameIndex(f as u32))] as i64;
            let gap = tl.tick(f) - tl.tick(f - 1);
            let actual_d = gap + prev_l - cur_l;
            assert!(
                (3..=4).contains(&actual_d),
                "frame {f}: gap={gap} prev_l={prev_l} cur_l={cur_l} actual_d={actual_d}"
            );
            if gap == 4 {
                assert_eq!(
                    actual_d, 4,
                    "frame {f} broke modal gap (lag {prev_l}->{cur_l})"
                );
            }
        }

        // When `prev_l = 3` hits an unlinked `gap = 1` (`max_lag = 1`) frame after a confirmed
        // modal `gap = 4` frame, the solver must not dump `3 -> 1` (`actual_d = 6`, `diff = 2`)
        // onto the confirmed modal frame.
        let mut gaps2 = vec![4.0f32; 90];
        gaps2[0] = 0.0;
        for f in [10, 20, 30] {
            gaps2[f] = 5.0;
        }
        gaps2[50] = 1.0;
        let rts2 = cumulative_ticks(&gaps2);
        let mut states2 = vec![GameState::Active; 90];
        states2[0] = GameState::Countdown;
        let mut net2 = build_host_replay(&rts2, &states2, None, false);
        // Break links across the `gap = 1` forced-drop frame 50 while keeping cars moving.
        for car in &mut net2.frames[50].cars {
            if let Some(v) = car.body.linear_velocity.as_mut() {
                v.value[0] += 500.0;
            }
        }
        if let Some(ball) = net2.frames[50].ball.as_mut()
            && let Some(v) = ball.linear_velocity.as_mut()
        {
            v.value[1] -= 500.0;
        }
        let ticks2 = infer(&net2, false, Withheld::default());
        assert!(ticks2.lag_free);
        let tl2 = Timeline::new(&net2.frames);
        for f in 2..90 {
            let prev_l = ticks2.cars[&(life1, FrameIndex((f - 1) as u32))] as i64;
            let cur_l = ticks2.cars[&(life1, FrameIndex(f as u32))] as i64;
            let gap = tl2.tick(f) - tl2.tick(f - 1);
            if gap == 4 {
                assert_eq!(
                    gap + prev_l - cur_l,
                    4,
                    "forced drop: frame {f} broke confirmed modal gap (lag {prev_l}->{cur_l})"
                );
            }
        }
    }
}
