//! Full-scene post-conversion refinement for contact and touch intervals.
//!
//! Runs a multi-car RocketSim arena (`crate::scene_arena::SceneArena`) on close car-car
//! interactions, 50/50 challenges, kickoffs, and ball touches:
//! 1. `place_contact_updates`: shortest-path DP moving contact-adjacent car updates up to `REACH`
//!    ticks under strict Pareto car-accuracy and discrete-flag guards.
//! 2. `place_contact_controls`: jump/dodge edge timing, independent driving-channel switch timing
//!    (`steer`, `throttle`, `handbrake`, `boost`), and regularized continuous 12D + ball LM.

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::{BallState, CarState};

use crate::hitbox::Hitbox;
use crate::opt::solve_small;
use crate::scene_arena::{SceneArena, SceneRollOut, SceneRollSpec, SceneSnap, copy_slice};
use crate::traj_refine::{
    BOOST_PER_TICK, MAX_TICK_STEP, car_at, car_flags, flags,
    ground_transitions as sim_ground_transitions, has_flip_reset, no_boost_pickup, update_rows,
};

const REACH: i64 = 3;
const MOVES: usize = (2 * REACH + 1) as usize;
const CONTACT_CAR_RADIUS: f32 = 220.0;
const CONTACT_BALL_RADIUS: f32 = 220.0;
const LONGEST: usize = 40;
const SHORTEST: usize = 2;
const CONSISTENT_POS: f32 = 4.0;
const UPDATE_WORTH: f32 = 1.5;
const UPDATE_PRICE: f32 = 0.25;
const PRESS_REACH: usize = 5;
const PRESS_WORTH: f32 = 1.0;
const CHANGE_REACH: usize = 4;
const BOOST_REACH: usize = 6;
const HANDBRAKE_REACH: usize = 6;
const CHANGE_WORTH: f32 = 0.5;
const CHANGE_MOVES: usize = 3;
const BALL_VEL_WEIGHT: f32 = 0.08;
const BALL_POS_WEIGHT: f32 = 0.8;
const BALL_ANG_WEIGHT: f32 = 1.0;
const LM_ITERS: usize = 4;
const LM_FD_STEP: f32 = 0.08;
const LM_GROUND_PRIOR: f32 = 0.6;
const LM_AIR_PRIOR: f32 = 0.5;
const LM_WORTH: f32 = 0.15;
const LM_REL_GAIN_STOP: f64 = 0.02;
const LM_TINY_SQ_STOP: f64 = 0.01;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ContactRefined {
    pub updates_moved: usize,
    pub presses_moved: usize,
    pub changes_moved: usize,
    pub analog_fitted: usize,
}

#[inline]
fn body_rot(body: &Body) -> Option<Mat3A> {
    let q = Quat::from_array(body.rotation);
    (q.is_finite() && q.length_squared() > 1e-8).then(|| Mat3A::from_quat(q.normalize()))
}

fn no_teleport(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    (a + 1..b).all(|r| {
        car_at(frames, r - 1, p)
            .zip(car_at(frames, r, p))
            .is_some_and(|(pv, cr)| {
                (Vec3A::from(cr.body.position) - Vec3A::from(pv.body.position)).length()
                    <= MAX_TICK_STEP
            })
    })
}

/// Rejects opposite-half-space flips so refinement never swaps a real flip for a phantom one.
fn flip_dir_ok(sim: &CarState, target: &Car) -> bool {
    let t = Vec3A::from(target.internals.flip_relative_torque);
    !target.internals.is_flipping || t.length_squared() <= 1e-6 || {
        let d = sim.flip_rel_torque.dot(t);
        d.is_finite() && d >= 0.0
    }
}

#[inline]
fn clamped_ang(w: Vec3A) -> Vec3A {
    let s = w.length();
    if s > 5.5 { w * (5.5 / s) } else { w }
}

/// Geodesic rotation error vector (radians, in world frame) taking `target` to `sim`, NaN-safe.
fn rot_err_vec(sim: Mat3A, target: Mat3A) -> Vec3A {
    let r = sim * target.transpose();
    let v = Vec3A::new(
        r.y_axis.z - r.z_axis.y,
        r.z_axis.x - r.x_axis.z,
        r.x_axis.y - r.y_axis.x,
    );
    let sin2 = v.length();
    if sin2 < 1e-6 {
        return Vec3A::ZERO;
    }
    let out = v * (sin2.atan2(r.x_axis.x + r.y_axis.y + r.z_axis.z - 1.0) / sin2);
    if out.is_finite() { out } else { Vec3A::ZERO }
}

#[inline]
fn car_error(state: &CarState, target: &Car) -> f32 {
    let rot = body_rot(&target.body).map_or(0.0, |r| {
        rot_err_vec(state.phys.rot_mat, r).length().to_degrees()
    });
    let dw = clamped_ang(state.phys.ang_vel) - Vec3A::from(target.body.angular_velocity);
    let tot = linear_error(state, target)
        + 0.35 * rot
        + dw.length()
        + 2.0 * (state.boost - target.boost).abs();
    if tot.is_finite() { tot } else { f32::INFINITY }
}

#[inline]
fn linear_error(state: &CarState, target: &Car) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let total = pos + 0.1 * (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

#[inline]
fn ball_error(state: &BallState, target: &Body) -> f32 {
    let total = BALL_POS_WEIGHT * (state.phys.pos - Vec3A::from(target.position)).length()
        + BALL_VEL_WEIGHT * (state.phys.vel - Vec3A::from(target.velocity)).length()
        + BALL_ANG_WEIGHT * (state.phys.ang_vel - Vec3A::from(target.angular_velocity)).length();
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

fn ball_targets_err(frames: &[Frame], bs: &[BallState], a: usize, bts: &[usize]) -> f32 {
    bts.iter()
        .filter(|&&be| be > a && be - a <= bs.len())
        .map(|&be| ball_error(&bs[be - a - 1], &frames[be].state.ball.body))
        .sum()
}

fn ball_guard_ok(
    rbs: &[BallState],
    oe: &BallState,
    oe_e: f32,
    bts: &[usize],
    fr: &[Frame],
    (a, n): (usize, usize),
) -> bool {
    if bts.is_empty() {
        rbs.get(n - 1).is_some_and(|eb| {
            let dp = (eb.phys.pos - oe.phys.pos).length();
            let dv = (eb.phys.vel - oe.phys.vel).length();
            dp.is_finite() && dv.is_finite() && dp <= 0.05 && dv <= 0.5
        })
    } else {
        let nb = ball_targets_err(fr, rbs, a, bts);
        nb.is_finite() && nb <= oe_e + 0.05
    }
}

fn ground_transitions(mut iter: impl Iterator<Item = bool>) -> (usize, usize) {
    let Some(mut prev) = iter.next() else {
        return (0, 0);
    };
    iter.fold((0usize, 0usize), |(to, la), cur| {
        let res = (
            to + usize::from(prev && !cur),
            la + usize::from(!prev && cur),
        );
        prev = cur;
        res
    })
}

fn orig_gnd_tr(fr: &[Frame], p: usize, fg: bool, lo: usize, hi: usize) -> (usize, usize) {
    ground_transitions(
        std::iter::once(fg).chain(
            (lo + 1..=hi).filter_map(|r| car_at(fr, r, p).map(|c| c.internals.is_on_ground)),
        ),
    )
}

fn scene_ok(frames: &[Frame], a: usize, b: usize, margin: usize, players: usize) -> bool {
    let Some(segment) =
        (a >= margin && b + margin < frames.len() && b - a >= SHORTEST && b - a <= LONGEST)
            .then(|| frames[a].segment)
            .flatten()
    else {
        return false;
    };
    (a - margin..=b + margin).all(|row| {
        let fr = &frames[row];
        fr.segment == Some(segment)
            && (row == a - margin || fr.sim_tick == frames[row - 1].sim_tick + 1)
            && fr.state.car_status.len() == players
            && fr.state.cars.len() == players
            && fr.state.car_status.iter().all(|s| *s == CarStatus::Active)
            && fr
                .state
                .cars
                .iter()
                .all(|c| c.as_ref().is_some_and(|c| !c.internals.is_demoed))
    })
}

fn is_contact_interval(frames: &[Frame], p: usize, a: usize, b: usize, car_r: f32) -> bool {
    let hi = (b + REACH as usize).min(frames.len().saturating_sub(1));
    let any_bc = |fr: &Frame| {
        fr.game
            .ball_contacts
            .iter()
            .any(|c| c.player == Some(p as u8))
    };
    (a.saturating_sub(REACH as usize)..=hi).any(|row| {
        let fr = &frames[row];
        any_bc(fr)
            || car_at(frames, row, p).is_some_and(|c| {
                let pos = Vec3A::from(c.body.position);
                (Vec3A::from(fr.state.ball.body.position) - pos).length() < CONTACT_BALL_RADIUS
                    || fr.state.cars.iter().enumerate().any(|(o, oc)| {
                        o != p
                            && oc.as_ref().is_some_and(|oc| {
                                (Vec3A::from(oc.body.position) - pos).length() < car_r
                            })
                    })
            })
    }) || (a..=(b + 6).min(frames.len().saturating_sub(1))).any(|r| any_bc(&frames[r]))
}

fn ball_targets(fr: &[Frame], p: usize, a: usize, b: usize, out: &mut Vec<usize>) -> Option<usize> {
    out.clear();
    let (seg, ta, tb) = (
        fr[a].segment,
        u64::from(fr[a].replay_tick),
        u64::from(fr[b].replay_tick),
    );
    let mut earliest: Option<usize> = None;
    for row in (a..=(b + 8).min(fr.len() - 1)).take_while(|&r| fr[r].segment == seg) {
        let rt = u64::from(fr[row].replay_tick);
        for bc in fr[row].game.ball_contacts.iter().filter(|bc| {
            bc.player == Some(p as u8) && bc.replay_tick + 1 >= ta && bc.replay_tick <= tb + 1
        }) {
            let cr = row.saturating_sub(rt.saturating_sub(bc.from_tick) as usize);
            earliest = Some(earliest.map_or(cr, |e| e.min(cr)));
            if let Some(be) = (row..=(row + 8).min(fr.len() - 1)).find(|&j| {
                fr[j].segment == seg
                    && fr[j].updates.ball_ticks_since_update == Some(0)
                    && u64::from(fr[j].replay_tick) >= bc.to_tick
                    && j > a
                    && j <= b + 8
            }) && !out.contains(&be)
            {
                out.push(be);
            }
        }
    }
    earliest
}

/// Runs full-scene contact/touch refinement over `frames` (120 Hz tick rows).
pub(crate) fn refine_contacts(fr: &mut [Frame], hb: &[Hitbox], tm: &[Team]) -> ContactRefined {
    if hb.is_empty() || hb.len() != tm.len() || fr.len() < 16 {
        return ContactRefined::default();
    }
    let mut scratch = SceneArena::new_no_pads(hb, tm);
    let updates_moved = place_contact_updates(fr, &mut scratch);
    let (presses_moved, changes_moved, analog_fitted) = place_contact_controls(fr, &mut scratch);
    ContactRefined {
        updates_moved,
        presses_moved,
        changes_moved,
        analog_fitted,
    }
}

type DpSlice<'a> = (
    &'a [usize],
    &'a [Option<(f32, f32)>],
    &'a [Vec<usize>],
    &'a [Option<usize>],
);

fn solve_contact_chain_dp(
    fr: &[Frame],
    sc: &mut SceneArena,
    p: usize,
    ch: DpSlice<'_>,
    mv: &mut [i64],
    rb: &mut SceneRollOut,
) {
    let ((upd, plain, b_tgts, et), last) = (ch, ch.1.len());
    let mut costs = vec![[[(f32::INFINITY, f32::INFINITY); MOVES]; MOVES]; last];
    for n in 0..last {
        let (a, b, bts) = (upd[n], upd[n + 1], &b_tgts[n]);
        let (start, target) = (*car_at(fr, a, p).expect("s"), *car_at(fr, b, p).expect("s"));
        let car_cap = plain[n].expect("p").0 + if bts.is_empty() { 0.25 } else { 0.75 };
        for x in 0..MOVES {
            let (dx, from) = (x as i64 - REACH, (a as i64 + x as i64 - REACH) as usize);
            let end = (b + REACH as usize).max(bts.iter().copied().max().unwrap_or(b));
            if (n == 0 && dx != 0)
                || end >= fr.len()
                || end <= from
                || (dx > 0 && (et[n].is_some_and(|r| from >= r) || bts.iter().any(|&e| e <= from)))
            {
                continue;
            }
            let moved = match car_at(fr, from, p) {
                Some(t) if dx != 0 && car_flags(t) != car_flags(&start) => continue,
                Some(t) => Car {
                    internals: t.internals,
                    boost: t.boost,
                    ..start
                },
                None => start,
            };
            if !sc.roll_into_from_frame(fr, from..end, p, Some(&moved), None, rb) {
                continue;
            }
            let ((cs, bs), og) = ((&rb.cars, &rb.ball), moved.internals.is_on_ground);
            let b_cost = ball_targets_err(fr, bs, from, bts);
            for y in 0..MOVES {
                let (dy, to) = (y as i64 - REACH, (b as i64 + y as i64 - REACH) as usize);
                if (n + 1 == last && dy != 0) || to < from + SHORTEST || to - from > cs.len() {
                    continue;
                }
                let (arr, ce) = (&cs[to - from - 1], car_error(&cs[to - from - 1], &target));
                let bad = (dx != 0 || dy != 0) && {
                    let (ot, ol) = orig_gnd_tr(fr, p, og, from, to);
                    let (st, sl) = sim_ground_transitions(og, &cs[..to - from]);
                    car_at(fr, to, p).map(car_flags) != Some(flags(arr))
                        || !flip_dir_ok(arr, &target)
                        || st > ot
                        || sl > ol
                        || ce > car_cap
                };
                if !bad && ce.is_finite() && (ce + b_cost).is_finite() {
                    costs[n][x][y] = (ce + b_cost + UPDATE_PRICE * dy.unsigned_abs() as f32, ce);
                }
            }
        }
    }
    let zero = REACH as usize;
    let (mut best, mut back) = (
        vec![[f32::INFINITY; MOVES]; last + 1],
        vec![[zero; MOVES]; last + 1],
    );
    best[0][zero] = 0.0;
    for n in 0..last {
        for x in 0..MOVES {
            if !best[n][x].is_finite() {
                continue;
            }
            for (y, &(cy, _)) in costs[n][x].iter().enumerate() {
                if best[n][x] + cy < best[n + 1][y] {
                    (best[n + 1][y], back[n + 1][y]) = (best[n][x] + cy, x);
                }
            }
        }
    }
    let as_conv: f32 = (0..last).map(|n| costs[n][zero][zero].0).sum();
    if best[last][zero].is_finite() && best[last][zero] < as_conv - UPDATE_WORTH {
        let (mut cm, mut y) = (vec![zero; last + 1], zero);
        (1..=last).rev().for_each(|n| (cm[n], y) = (y, back[n][y]));
        let oc: f32 = (0..last).map(|n| costs[n][zero][zero].1).sum();
        let nc: f32 = (0..last).map(|n| costs[n][cm[n]][cm[n + 1]].1).sum();
        if nc <= oc + 0.2 {
            (1..last).for_each(|n| mv[n] = cm[n] as i64 - REACH);
        }
    }
}

/// Shortest-path DP moving contact-adjacent car updates by up to `REACH` ticks.
fn place_contact_updates(fr: &mut [Frame], sc: &mut SceneArena) -> usize {
    let (pl, mut total_moved, mut rb) = (sc.players, 0, SceneRollOut::default());
    for p in 0..pl {
        let upd = update_rows(fr, p);
        if upd.len() < 3 {
            continue;
        }
        let n_int = upd.len() - 1;
        let (mut co, mut et) = (vec![false; n_int], vec![None; n_int]);
        let mut bts = vec![Vec::new(); n_int];
        let el: Vec<bool> = upd
            .iter()
            .zip(&upd[1..])
            .enumerate()
            .map(|(i, (&a, &b))| {
                let ok = scene_ok(fr, a, b, REACH as usize, pl)
                    && !has_flip_reset(fr, p, a, b)
                    && no_teleport(fr, p, a, b);
                if ok && is_contact_interval(fr, p, a, b, CONTACT_CAR_RADIUS) {
                    (co[i], et[i]) = (true, ball_targets(fr, p, a, b, &mut bts[i]));
                }
                ok
            })
            .collect();
        let free0: Vec<bool> = (0..upd.len())
            .map(|i| i > 0 && i < n_int && el[i - 1] && el[i] && (co[i - 1] || co[i]))
            .collect();
        if !free0.iter().any(|&f| f) {
            continue;
        }
        let mut plain = vec![None; n_int];
        for i in (0..n_int).filter(|&i| el[i] && (free0[i] || free0[i + 1])) {
            let (a, b) = (upd[i], upd[i + 1]);
            let end = bts[i].iter().copied().max().unwrap_or(b).max(b);
            if !scene_ok(fr, a, end.min(fr.len() - 1), 0, pl)
                || !sc.roll_into_from_frame(fr, a..end, p, None, None, &mut rb)
            {
                continue;
            }
            let (bef, row) = (&rb.cars[b - a - 2], car_at(fr, b - 1, p).expect("scene_ok"));
            if (bef.phys.pos - Vec3A::from(row.body.position)).length() < CONSISTENT_POS
                && flags(bef) == car_flags(row)
            {
                let ce = car_error(&rb.cars[b - a - 1], car_at(fr, b, p).expect("scene_ok"));
                let c = ce + ball_targets_err(fr, &rb.ball, a, &bts[i]);
                plain[i] = (ce.is_finite() && c.is_finite()).then_some((ce, c));
            }
        }
        let free: Vec<_> = (0..upd.len())
            .map(|i| free0[i] && plain[i - 1].is_some() && plain[i].is_some())
            .collect();
        let (mut mv, mut i) = (vec![0i64; upd.len()], 0);
        while i < upd.len() {
            let first = i;
            while i < upd.len() && free[i] {
                i += 1;
            }
            if i > first && (first..=i).any(|j| plain[j - 1].is_some_and(|c| c.1 > UPDATE_WORTH)) {
                let s = first - 1;
                solve_contact_chain_dp(
                    fr,
                    sc,
                    p,
                    (&upd[s..=i], &plain[s..i], &bts[s..i], &et[s..i]),
                    &mut mv[s..=i],
                    &mut rb,
                );
            }
            i += usize::from(i == first);
        }
        if mv.iter().any(|&m| m != 0) {
            rewrite_contact_moves(fr, p, &upd, &mut mv, sc, &mut rb);
            total_moved += mv.iter().filter(|&&m| m != 0).count();
        }
    }
    total_moved
}

fn rewrite_contact_moves(
    fr: &mut [Frame],
    p: usize,
    upd: &[usize],
    mv: &mut [i64],
    sc: &mut SceneArena,
    rb: &mut SceneRollOut,
) {
    let meta: Vec<(Car, u32, Option<u32>)> = upd
        .iter()
        .map(|&r| {
            let on_t = fr[r].updates.car_ticks_since_update.get(p) != Some(&Some(1));
            (
                *car_at(fr, r, p).expect("update car"),
                u32::from(!on_t),
                fr[r].updates.car_update_tick.get(p).copied().flatten(),
            )
        })
        .collect();
    let mut first = 0;
    while first + 1 < upd.len() {
        if mv[first + 1] == 0 {
            first += 1;
            continue;
        }
        let last = (first + 1..upd.len())
            .find(|&i| mv[i] == 0)
            .unwrap_or(upd.len() - 1);
        let (mut rows, mut start, mut whole) = (Vec::new(), meta[first].0, mv[last] == 0);
        for i in first..last {
            let (from, to) = (
                (upd[i] as i64 + mv[i]) as usize,
                (upd[i + 1] as i64 + mv[i + 1]) as usize,
            );
            let og = start.internals.is_on_ground;
            let rolled = whole
                && to >= from + SHORTEST
                && sc.roll_into_from_frame(fr, from..to, p, Some(&start), None, rb);
            let bad = !rolled || {
                let (o, s) = (
                    orig_gnd_tr(fr, p, og, from, to),
                    sim_ground_transitions(og, &rb.cars[..to - from]),
                );
                s.0 > o.0 || s.1 > o.1
            };
            if bad {
                whole = false;
                break;
            }
            let cs = &rb.cars;
            rows.extend((0..to - from - 1).map(|k| (from + k + 1, crate::convert::car(&cs[k]))));
            let mut second = crate::convert::car(&cs[to - from - 1]);
            (second.body, second.boost) = (meta[i + 1].0.body, meta[i + 1].0.boost);
            whole = car_flags(&second) == car_flags(&meta[i + 1].0)
                && flip_dir_ok(&cs[to - from - 1], &meta[i + 1].0);
            rows.push((to, second));
            start = second;
        }
        if whole {
            for (row, new) in rows {
                if let Some(Some(car)) = fr[row].state.cars.get_mut(p) {
                    (car.body, car.internals) = (new.body, new.internals);
                }
            }
        } else {
            mv[first + 1..last].fill(0);
        }
        first = last;
    }
    let placed: Vec<usize> = (0..upd.len())
        .map(|i| (upd[i] as i64 + mv[i]) as usize)
        .collect();
    for i in (0..upd.len()).filter(|&i| mv[i] != 0) {
        let lo = placed[i].min(upd[i]);
        let hi = upd
            .get(i + 1)
            .map_or(placed[i].max(upd[i]) + 1, |&u| placed[i + 1].max(u));
        for row in lo..hi {
            if let Some(owner) = owner_for_row(&placed, row) {
                let tick = if mv[owner] == 0 {
                    meta[owner].2
                } else {
                    Some(fr[placed[owner]].replay_tick.saturating_sub(meta[owner].1))
                };
                if car_at(fr, row, p).is_some() {
                    set_update(&mut fr[row], p, tick);
                }
                if let Some(slot) = fr[row].updates.car_updated.get_mut(p)
                    && slot.is_some()
                {
                    *slot = Some(row == placed[owner]);
                }
            }
        }
    }
}

fn owner_for_row(placed: &[usize], row: usize) -> Option<usize> {
    placed.partition_point(|&r| r <= row).checked_sub(1)
}

fn set_update(frame: &mut Frame, p: usize, update_tick: Option<u32>) {
    let since = update_tick.map(|tick| frame.replay_tick.saturating_sub(tick));
    if let Some(slot) = frame.updates.car_update_tick.get_mut(p) {
        *slot = update_tick;
    }
    if let Some(slot) = frame.updates.car_ticks_since_update.get_mut(p) {
        *slot = since;
    }
    if let (Some(slot), Some(since)) = (frame.updates.car_seconds_since_update.get_mut(p), since)
        && slot.is_some()
    {
        *slot = Some(since as f32 / 120.0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    Air,
    Jump,
}

fn edges_into(frames: &[Frame], p: usize, a: usize, b: usize, out: &mut Vec<(usize, Edge)>) {
    out.clear();
    for r in a..b {
        let (Some(prev), Some(hr), Some(af)) = (
            r.checked_sub(1).and_then(|q| car_at(frames, q, p)),
            car_at(frames, r, p),
            car_at(frames, r + 1, p),
        ) else {
            continue;
        };
        let rise = hr.controls.jump && !prev.controls.jump;
        if rise
            && ((af.internals.has_flipped && !hr.internals.has_flipped)
                || (af.internals.has_double_jumped && !hr.internals.has_double_jumped))
        {
            out.push((r, Edge::Air));
        } else if (rise
            && hr.internals.is_on_ground
            && !hr.internals.is_jumping
            && af.internals.is_jumping)
            || (!hr.controls.jump && prev.controls.jump && hr.internals.is_jumping)
        {
            out.push((r, Edge::Jump));
        }
    }
}

fn ground_seq_into(cs: &[CarState], out: &mut Vec<bool>) {
    out.clear();
    out.extend(cs.iter().map(CarState::is_on_ground));
}

fn write_air_press(
    tape: &[Controls],
    n: usize,
    at: usize,
    to: usize,
    (b, a): (Controls, Controls),
    out: &mut Vec<Controls>,
) {
    copy_slice(out, tape);
    let mut fill = if to > at {
        if at == 0 { b } else { tape[at - 1] }
    } else if at + 1 < n {
        tape[at + 1]
    } else {
        a
    };
    fill.jump = false;
    if to > at {
        out[at..to].fill(fill);
    } else {
        out[to + 1..=at].fill(fill);
        if to > 0 {
            out[to - 1].jump = false;
        }
    }
    out[to] = tape[at];
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Steer,
    Throttle,
    Handbrake,
    Boost,
}

impl Channel {
    fn changed(self, a: &Controls, b: &Controls) -> bool {
        match self {
            Self::Steer => a.steer != b.steer,
            Self::Throttle => a.throttle != b.throttle,
            Self::Handbrake => a.handbrake != b.handbrake,
            Self::Boost => a.boost != b.boost,
        }
    }

    fn copy_from(self, dst: &mut Controls, src: &Controls) {
        match self {
            Self::Steer => dst.steer = src.steer,
            Self::Throttle => dst.throttle = src.throttle,
            Self::Handbrake => dst.handbrake = src.handbrake,
            Self::Boost => dst.boost = src.boost,
        }
    }
}

#[derive(Clone, Copy)]
enum AnalogMode {
    Ground,
    Air,
}

fn apply_analog_into(
    base: &[Controls],
    (lo, hi): (usize, usize),
    mode: AnalogMode,
    p: &[f32; 6],
    (dim, pj0): (usize, bool),
    out: &mut Vec<Controls>,
) {
    copy_slice(out, base);
    let mid = lo + hi.saturating_sub(lo) / 2;
    for step in lo..hi {
        let c = &mut out[step];
        if matches!(mode, AnalogMode::Ground) {
            let g = usize::from(step >= mid);
            let (ds, dt) = if dim == 4 {
                (p[g], p[2 + g])
            } else {
                (p[0], p[1])
            };
            (c.steer, c.throttle) = (
                (c.steer + ds).clamp(-1.0, 1.0),
                (c.throttle + dt).clamp(-1.0, 1.0),
            );
        } else if !(c.jump && !if step == 0 { pj0 } else { base[step - 1].jump }) {
            let o = 3 * usize::from(dim == 6 && step >= mid);
            (c.pitch, c.yaw, c.roll) = (
                (c.pitch + p[o]).clamp(-1.0, 1.0),
                (c.yaw + p[o + 1]).clamp(-1.0, 1.0),
                (c.roll + p[o + 2]).clamp(-1.0, 1.0),
            );
        }
    }
}

fn controls_differ(a: &[Controls], b: &[Controls], lo: usize, hi: usize) -> bool {
    a[lo..hi].iter().zip(&b[lo..hi]).any(|(x, y)| {
        (x.steer - y.steer).abs() > 1e-6
            || (x.throttle - y.throttle).abs() > 1e-6
            || (x.pitch - y.pitch).abs() > 1e-6
            || (x.yaw - y.yaw).abs() > 1e-6
            || (x.roll - y.roll).abs() > 1e-6
    })
}

struct LmCtx<'a> {
    ev: &'a IntervalEval<'a>,
    span: (usize, usize),
    cancel: (usize, f32),
    orig_ground: &'a [bool],
    target_rot: Option<Mat3A>,
    fit: (AnalogMode, usize, f32),
    prev_jump0: bool,
}

fn ground_seq_matches(orig: &[bool], cs: &[CarState]) -> bool {
    cs.len() >= orig.len() && orig.iter().zip(cs).all(|(&g, s)| s.is_on_ground() == g)
}

#[derive(Default)]
struct LmScratch {
    seed_tape: Vec<Controls>,
    cur_tape: Vec<Controls>,
    pert_tape: Vec<Controls>,
    cand_tape: Vec<Controls>,
    broyden_tape: Vec<Controls>,
    cur_buf: SceneRollOut,
    trial_buf: SceneRollOut,
    cur_r: Vec<f32>,
    probe_base_r: Vec<f32>,
    trial_r: Vec<f32>,
    jac: Vec<[f64; 6]>,
    broyden_scales: Vec<f64>,
}

fn axis_crossed_clamp(old: f32, new: f32) -> bool {
    (old.abs() >= 1.0 - 1e-6) != (new.abs() >= 1.0 - 1e-6)
}

fn res_sq_f64(r: &[f32]) -> f64 {
    r.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

impl LmScratch {
    fn accept_trial(&mut self) {
        std::mem::swap(&mut self.cur_buf, &mut self.trial_buf);
        std::mem::swap(&mut self.cur_r, &mut self.trial_r);
    }

    fn step_mask(&mut self, ctx: &LmCtx<'_>, p: &[f32; 6], c: &[f32; 6], mut m: u8) -> Option<u8> {
        let ((lo, hi), (mode, dim, _)) = (ctx.span, ctx.fit);
        if (lo..hi).any(|s| {
            let (co, cn) = (&self.cur_tape[s], &self.cand_tape[s]);
            if matches!(mode, AnalogMode::Ground) {
                axis_crossed_clamp(co.steer, cn.steer)
                    || axis_crossed_clamp(co.throttle, cn.throttle)
            } else {
                let pj = if s == 0 {
                    ctx.prev_jump0
                } else {
                    self.seed_tape[s - 1].jump
                };
                !(self.seed_tape[s].jump && !pj)
                    && [co.pitch, co.yaw, co.roll]
                        .into_iter()
                        .zip([cn.pitch, cn.yaw, cn.roll])
                        .any(|(a, b)| axis_crossed_clamp(a, b))
            }
        }) {
            return None;
        }
        for k in 0..dim {
            if c[k].to_bits() == p[k].to_bits() || (m & (1 << k)) != 0 {
                continue;
            }
            let mut ps = *p;
            ps[k] = c[k];
            ctx.apply(&self.seed_tape, &ps, &mut self.broyden_tape);
            if !controls_differ(&self.broyden_tape, &self.cur_tape, lo, hi) {
                m |= 1u8 << k;
            }
        }
        if (0..dim).any(|k| (m & (1 << k)) != 0 && c[k].to_bits() != p[k].to_bits()) {
            let mut pm = *c;
            (0..dim)
                .filter(|&k| (m & (1 << k)) != 0)
                .for_each(|k| pm[k] = p[k]);
            ctx.apply(&self.seed_tape, &pm, &mut self.broyden_tape);
            if controls_differ(&self.broyden_tape, &self.cand_tape, lo, hi) {
                return None;
            }
        }
        Some(m)
    }

    fn broyden_update(&mut self, phys: usize, dim: usize, s: &[f32; 6], zm: u8) -> bool {
        if dim == 0
            || dim > 6
            || phys == 0
            || self.jac.len().min(self.cur_r.len()).min(self.trial_r.len()) < phys
        {
            return false;
        }
        let (mut se, mut sn2) = ([0.0f64; 6], 0.0f64);
        for (k, &sk_f) in s.iter().enumerate().take(dim) {
            let sk = f64::from(sk_f);
            if !sk.is_finite() {
                return false;
            }
            if (zm & (1u8 << k)) == 0 {
                (se[k], sn2) = (sk, sn2 + sk * sk);
            }
        }
        let inv = 1.0 / sn2;
        if !sn2.is_finite() || sn2 <= 1e-10 || !inv.is_finite() {
            return false;
        }
        self.broyden_scales.clear();
        self.broyden_scales.reserve(phys);
        for row in 0..phys {
            let (ro, rn) = (f64::from(self.cur_r[row]), f64::from(self.trial_r[row]));
            let js: f64 = se[..dim]
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0.0)
                .map(|(k, &v)| self.jac[row][k] * v)
                .sum();
            let sc = ((rn - ro) - js) * inv;
            if !ro.is_finite()
                || !rn.is_finite()
                || !sc.is_finite()
                || se[..dim]
                    .iter()
                    .enumerate()
                    .any(|(k, &v)| v != 0.0 && !(self.jac[row][k] + sc * v).is_finite())
            {
                return false;
            }
            self.broyden_scales.push(sc);
        }
        for (row, &sc) in self.broyden_scales.iter().enumerate() {
            (0..dim)
                .filter(|&k| se[k] != 0.0)
                .for_each(|k| self.jac[row][k] += sc * se[k]);
        }
        true
    }

    fn try_broyden(
        &mut self,
        ctx: &LmCtx<'_>,
        phys: usize,
        (p, c): (&[f32; 6], &[f32; 6]),
        (zm, red): (u8, f64),
    ) -> bool {
        let (dim, act): (usize, [f32; 6]) = (ctx.fit.1, std::array::from_fn(|k| c[k] - p[k]));
        let pred: f64 = self.cur_r[..phys + dim]
            .iter()
            .zip(&self.jac)
            .map(|(&rv_f, jr)| {
                let rv = f64::from(rv_f);
                let js: f64 = jr[..dim]
                    .iter()
                    .zip(&act)
                    .map(|(&j, &a)| j * f64::from(a))
                    .sum();
                rv * rv - (rv + js) * (rv + js)
            })
            .sum();
        pred.is_finite()
            && pred > 1e-9
            && red / pred > 0.25
            && self
                .step_mask(ctx, p, c, zm)
                .is_some_and(|sm| self.broyden_update(phys, dim, &act, sm))
    }

    fn cand_step(&self, dim: usize, lam: f64, params: &[f32; 6]) -> Option<([f32; 6], f64)> {
        let (mut jtj, mut jtr) = ([[0.0f64; 6]; 6], [0.0f64; 6]);
        for (row, &rv_f) in self.cur_r.iter().enumerate() {
            let rv = f64::from(rv_f);
            for i in 0..dim {
                jtr[i] -= self.jac[row][i] * rv;
                (0..dim).for_each(|j| jtj[i][j] += self.jac[row][i] * self.jac[row][j]);
            }
        }
        (0..dim).for_each(|i| jtj[i][i] += lam * jtj[i][i].max(1.0));
        let st = solve_small(jtj, jtr, dim)?;
        let (mut cand, mut sq) = (*params, 0.0f64);
        for (i, &si) in st.iter().enumerate().take(dim) {
            let d = (si as f32).clamp(-0.6, 0.6);
            (cand[i], sq) = (
                (cand[i] + d).clamp(-2.0, 2.0),
                sq + f64::from(d) * f64::from(d),
            );
        }
        Some((cand, sq))
    }
}

impl LmCtx<'_> {
    fn apply(&self, base: &[Controls], p: &[f32; 6], out: &mut Vec<Controls>) {
        apply_analog_into(
            base,
            self.span,
            self.fit.0,
            p,
            (self.fit.1, self.prev_jump0),
            out,
        );
    }

    fn residual(&self, cs: &[CarState], bs: &[BallState], p: &[f32; 6], r: &mut Vec<f32>) -> bool {
        let (ev, (_, dim, prior_w)) = (self.ev, self.fit);
        let ((_, a, _, _), Some(end)) = (ev.span, cs.get(ev.span.2 - 1)) else {
            return false;
        };
        let target_b = &ev.cars.1.body;
        let dp = (end.phys.pos - Vec3A::from(target_b.position)) * 1.5;
        let dv = (end.phys.vel - Vec3A::from(target_b.velocity)) * 0.15;
        let dr = self
            .target_rot
            .map_or(Vec3A::ZERO, |tr| rot_err_vec(end.phys.rot_mat, tr) * 45.0);
        let dw = (clamped_ang(end.phys.ang_vel) - Vec3A::from(target_b.angular_velocity)) * 4.0;
        r.clear();
        r.reserve(12 + ev.bts.len() * 9 + dim);
        [dp, dv, dr, dw]
            .iter()
            .for_each(|v| r.extend_from_slice(&v.to_array()));
        for &be in ev.bts.iter().filter(|&&be| be > a && be - a <= bs.len()) {
            let (sb, tb) = (&bs[be - a - 1], &ev.frames[be].state.ball.body);
            let bp = (sb.phys.pos - Vec3A::from(tb.position)) * (BALL_POS_WEIGHT * 1.5);
            let bv = (sb.phys.vel - Vec3A::from(tb.velocity)) * (BALL_VEL_WEIGHT * 1.5);
            let ba = (sb.phys.ang_vel - Vec3A::from(tb.angular_velocity)) * (BALL_ANG_WEIGHT * 1.5);
            [bp, bv, ba]
                .iter()
                .for_each(|v| r.extend_from_slice(&v.to_array()));
        }
        r.extend(p.iter().take(dim).map(|&v| prior_w * v));
        r.iter().all(|v| v.is_finite())
    }

    fn eval_trial(&self, buf: &SceneRollOut, p: &[f32; 6], r: &mut Vec<f32>) -> Option<f64> {
        (self.ev.guards_ok(buf, Some(self.orig_ground))
            && self.residual(&buf.cars, &buf.ball, p, r))
        .then(|| res_sq_f64(r))
    }

    fn jacobian(&self, sc: &mut SceneArena, params: &[f32; 6], lm: &mut LmScratch) -> u8 {
        let ((ev, m), (_, dim, _), (lo, hi)) = ((self.ev, lm.cur_r.len()), self.fit, self.span);
        let (phys, (_, _, int_len, roll_steps)) = (m.saturating_sub(dim), ev.span);
        sc.sync_exact_cache(ev.snap, &ev.cfg(int_len), &lm.cur_tape);
        lm.jac.resize(m, [0.0f64; 6]);
        let (mut p_mode, mut z_mask) = (if dim >= 2 { 0u8 } else { 2u8 }, 0u8);
        for k in 0..dim {
            lm.jac[..m].iter_mut().for_each(|r| r[k] = 0.0);
            let (h0, mut col_sq) = (
                if params[k] > 0.5 {
                    -LM_FD_STEP
                } else {
                    LM_FD_STEP
                },
                0.0f64,
            );
            for h in [h0, -h0] {
                let mut pp = *params;
                pp[k] = (pp[k] + h).clamp(-2.0, 2.0);
                let dh = pp[k] - params[k];
                self.apply(&lm.seed_tape, &pp, &mut lm.pert_tape);
                col_sq = 0.0;
                if dh.abs() < 1e-4 || !controls_differ(&lm.pert_tape, &lm.cur_tape, lo, hi) {
                    continue;
                }
                if p_mode == 0 {
                    p_mode = 2;
                    if k + 1 < dim {
                        sc.build_probe_cache(ev.snap, lo, hi, &[]);
                        let po = &sc.probe_cache.out;
                        if self.residual(&po.cars, &po.ball, params, &mut lm.probe_base_r)
                            && lm.probe_base_r.len() == m
                        {
                            p_mode = 1;
                        }
                    }
                }
                let br = if p_mode == 1 {
                    &lm.probe_base_r
                } else {
                    &lm.cur_r
                };
                if sc.roll_cached_mode(
                    (p_mode == 1, false),
                    ev.snap,
                    &ev.cfg(roll_steps),
                    &lm.pert_tape,
                    &mut lm.trial_buf,
                    |_, _, _| true,
                ) && self.residual(&lm.trial_buf.cars, &lm.trial_buf.ball, &pp, &mut lm.trial_r)
                {
                    for (row, jr) in lm.jac[..m].iter_mut().enumerate() {
                        jr[k] = f64::from(lm.trial_r[row] - br[row]) / f64::from(dh);
                        if row < phys {
                            col_sq += jr[k] * jr[k];
                        }
                    }
                }
                if col_sq > 1e-8 {
                    break;
                }
            }
            z_mask |= u8::from(col_sq <= 1e-8) << k;
        }
        z_mask
    }

    /// Regularized full-scene LM fitting over `self.span.0..self.span.1`.
    fn refine(&self, sc: &mut SceneArena, base: &[Controls], lm: &mut LmScratch) -> Option<f32> {
        let (ev, (mode, dim, _), (cancel_lo, cancel_y)) = (self.ev, self.fit, self.cancel);
        let ((_, a, int_len, roll_steps), mut params) = (ev.span, [0.0f32; 6]);
        copy_slice(&mut lm.seed_tape, base);
        if !ev.roll(sc, roll_steps, &lm.seed_tape, &mut lm.cur_buf)
            || !self.residual(&lm.cur_buf.cars, &lm.cur_buf.ball, &params, &mut lm.cur_r)
        {
            return None;
        }
        let mut cur_sq = res_sq_f64(&lm.cur_r);
        if matches!(mode, AnalogMode::Air) && cancel_y.abs() > 0.01 && cancel_lo < self.span.1 {
            let cs = cancel_y.signum();
            for mag in [0.5_f32, 1.0_f32] {
                copy_slice(&mut lm.pert_tape, base);
                for s in cancel_lo..self.span.1 {
                    let pj = if s == 0 {
                        self.prev_jump0
                    } else {
                        base[s - 1].jump
                    };
                    if !(lm.pert_tape[s].jump && !pj) {
                        lm.pert_tape[s].pitch = cs * mag;
                    }
                }
                if ev.roll(sc, roll_steps, &lm.pert_tape, &mut lm.trial_buf)
                    && let Some(sq) = self.eval_trial(&lm.trial_buf, &params, &mut lm.trial_r)
                    && sq < cur_sq
                {
                    std::mem::swap(&mut lm.seed_tape, &mut lm.pert_tape);
                    lm.accept_trial();
                    cur_sq = sq;
                }
            }
        }
        self.apply(&lm.seed_tape, &params, &mut lm.cur_tape);
        let (has_bt, mut lam) = (!ev.bts.is_empty(), 0.5f64);
        let (iters, max_broy) = (LM_ITERS + 2 * usize::from(has_bt), 1 + usize::from(has_bt));
        let (mut jac_v, mut jac_b, mut broy_ref, mut z_mask) = (false, false, 0usize, 0u8);
        for iter in 0..iters {
            if cur_sq < LM_TINY_SQ_STOP {
                break;
            }
            let phys_rows = lm.cur_r.len().saturating_sub(dim);
            if !jac_v {
                (z_mask, jac_b) = (self.jacobian(sc, &params, lm), false);
            }
            let step = lm.cand_step(dim, lam, &params);
            let (mut cand_sq, mut step_sq, mut cand) = (f64::INFINITY, 0.0f64, params);
            if let Some((c, sq)) = step.filter(|&(_, sq)| sq >= 1e-6) {
                (cand, step_sq) = (c, sq);
                self.apply(&lm.seed_tape, &cand, &mut lm.cand_tape);
                if ev.roll(sc, roll_steps, &lm.cand_tape, &mut lm.trial_buf)
                    && let Some(csq) = self.eval_trial(&lm.trial_buf, &cand, &mut lm.trial_r)
                {
                    cand_sq = csq;
                }
            }
            if cand_sq >= cur_sq {
                if jac_b && broy_ref < max_broy {
                    (jac_v, jac_b, broy_ref) = (false, false, broy_ref + 1);
                } else if step.is_some_and(|(_, sq)| sq < 1e-6) || lam * 4.0 > 1e4 {
                    break;
                } else {
                    (jac_v, jac_b, lam) = (false, false, lam * 4.0);
                }
                continue;
            }
            let (red, small) = (
                cur_sq - cand_sq,
                step_sq < 1e-4 || cand_sq < LM_TINY_SQ_STOP,
            );
            let rel_stop = red / cur_sq.max(1e-12) < LM_REL_GAIN_STOP;
            let refresh = jac_b && has_bt && rel_stop && !small && broy_ref < max_broy;
            let stop = small || (rel_stop && !refresh);
            (jac_v, jac_b) = (false, false);
            if iter + 1 < iters && !stop {
                if refresh {
                    broy_ref += 1;
                } else {
                    let ok_b = lm.try_broyden(self, phys_rows, (&params, &cand), (z_mask, red));
                    (jac_v, jac_b) = (ok_b, ok_b);
                }
            }
            params = cand;
            lm.accept_trial();
            std::mem::swap(&mut lm.cur_tape, &mut lm.cand_tape);
            (cur_sq, lam) = (cand_sq, (lam * 0.4).max(1e-3));
            if stop {
                break;
            }
        }
        self.apply(&lm.seed_tape, &params, &mut lm.cand_tape);
        let (end, target) = (&lm.cur_buf.cars[int_len - 1], &ev.cars.1);
        let (new_car, new_lin) = (car_error(end, target), linear_error(end, target));
        let new_rot = self
            .target_rot
            .map_or(0.0, |tr| rot_err_vec(end.phys.rot_mat, tr).length());
        let new_joint = new_car + ball_targets_err(ev.frames, &lm.cur_buf.ball, a, ev.bts);
        ([new_car, new_lin, new_rot, new_joint]
            .iter()
            .all(|v| v.is_finite())
            && ev.guards_ok(&lm.cur_buf, None)
            && ground_seq_matches(self.orig_ground, &lm.cur_buf.cars[..int_len])
            && new_car <= ev.orig_err[0] + 0.05
            && new_lin <= ev.orig_err[3] + if has_bt { 0.20 } else { 0.05 }
            && new_rot <= ev.orig_err[4] + if has_bt { 0.03 } else { 0.01 })
        .then_some(new_joint)
    }

    fn run_span(
        sc: &mut SceneArena,
        ev: &IntervalEval<'_>,
        (mode, lo, hi, sync): (AnalogMode, usize, usize, bool),
        cw: &mut ContactWork,
        cnt: &mut usize,
    ) {
        let ((p, a, int_len, _), span) = (ev.span, hi.saturating_sub(lo));
        if span < 2 || hi > int_len || cw.best_cost < 0.4 {
            return;
        }
        ground_seq_into(&cw.base_buf.cars[..int_len], &mut cw.ground_buf);
        let (is_air, cs) = (matches!(mode, AnalogMode::Air), &cw.base_buf.cars);
        let ty = ev.cars.0.internals.flip_relative_torque[1];
        let cancel = if is_air && lo == 0 && ev.cars.0.internals.is_flipping && ty.abs() > 0.01 {
            (0, ty)
        } else if is_air
            && let Some(i) = (lo..hi.min(cs.len()))
                .find(|&i| cs[i].is_flipping && cs[i].flip_rel_torque.y.abs() > 0.01)
        {
            (i + 1, cs[i].flip_rel_torque.y)
        } else {
            (hi, 0.0)
        };
        let fit = if is_air {
            (mode, if span >= 6 { 6 } else { 3 }, LM_AIR_PRIOR)
        } else {
            (mode, if span >= 4 { 4 } else { 2 }, LM_GROUND_PRIOR)
        };
        let ctx = LmCtx {
            ev,
            span: (lo, hi),
            cancel,
            orig_ground: &cw.ground_buf,
            fit,
            target_rot: body_rot(&ev.cars.1.body),
            prev_jump0: car_at(ev.frames, a - 1, p).expect("scene_ok").controls.jump,
        };
        if let Some(lm_j) = ctx
            .refine(sc, &cw.tape, &mut cw.lm)
            .filter(|&j| j < cw.best_cost - LM_WORTH)
        {
            std::mem::swap(&mut cw.tape, &mut cw.lm.cand_tape);
            std::mem::swap(&mut cw.base_buf.cars, &mut cw.lm.cur_buf.cars);
            (cw.best_cost, cw.modified, *cnt) = (lm_j, true, *cnt + 1);
            if sync {
                sc.sync_exact_cache(ev.snap, &ev.cfg(int_len), &cw.tape);
            }
        }
    }
}

struct IntervalEval<'a> {
    frames: &'a [Frame],
    snap: &'a SceneSnap,
    span: (usize, usize, usize, usize),
    cars: (Car, Car),
    orig_transitions: (usize, usize),
    bts: &'a [usize],
    orig_ball_end: BallState,
    orig_err: [f32; 5],
}

impl IntervalEval<'_> {
    fn cfg(&self, steps: usize) -> SceneRollSpec<'static> {
        SceneRollSpec::simple(self.span.0, self.span.3, steps)
    }

    fn roll(&self, sc: &mut SceneArena, s: usize, t: &[Controls], o: &mut SceneRollOut) -> bool {
        sc.roll_cached_guarded::<false, _>(self.snap, &self.cfg(s), t, o, false, |_, _, _| true)
    }

    fn guards_ok(&self, buf: &SceneRollOut, orig_g: Option<&[bool]>) -> bool {
        let ((_, a, l, _), (st, tg)) = (self.span, &self.cars);
        let (end, cs) = (&buf.cars[l - 1], &buf.cars[..l]);
        flags(end) == car_flags(tg)
            && flip_dir_ok(end, tg)
            && orig_g.map_or_else(
                || sim_ground_transitions(st.internals.is_on_ground, cs) == self.orig_transitions,
                |og| ground_seq_matches(og, cs),
            )
            && ball_guard_ok(
                &buf.ball,
                &self.orig_ball_end,
                self.orig_err[1],
                self.bts,
                self.frames,
                (a, l),
            )
    }
}

#[derive(Default)]
struct ContactWork {
    tape: Vec<Controls>,
    base_buf: SceneRollOut,
    best_cost: f32,
    modified: bool,
    trial_buf: SceneRollOut,
    tried_tape: Vec<Controls>,
    best_tape: Vec<Controls>,
    best_cs: Vec<CarState>,
    found_edges: Vec<(usize, Edge)>,
    ground_buf: Vec<bool>,
    lm: LmScratch,
}

impl ContactWork {
    fn eval_cand(
        &mut self,
        sc: &mut SceneArena,
        ev: &IntervalEval<'_>,
        (cg, cb, pen, thresh): (bool, bool, f32, f32),
    ) -> Option<f32> {
        let ((_, a, l, _), target, buf) = (ev.span, &ev.cars.1, &mut self.trial_buf);
        if !ev.roll(sc, l, &self.tried_tape, buf)
            || (cg && !ground_seq_matches(&self.ground_buf, &buf.cars[..l]))
            || !ev.guards_ok(buf, None)
        {
            return None;
        }
        let end = &buf.cars[l - 1];
        let ce = car_error(end, target);
        if ce > ev.orig_err[0] + 0.15
            || (cb && (end.boost - target.boost).abs() > ev.orig_err[2] + 0.02)
        {
            return None;
        }
        let raw = ce + ball_targets_err(ev.frames, &buf.ball, a, ev.bts);
        (raw + pen < thresh && (raw + pen).is_finite()).then(|| {
            copy_slice(&mut self.best_tape, &self.tried_tape);
            copy_slice(&mut self.best_cs, &buf.cars);
            raw
        })
    }

    fn accept_sync(&mut self, sc: &mut SceneArena, ev: &IntervalEval<'_>, c: f32, n: &mut usize) {
        std::mem::swap(&mut self.tape, &mut self.best_tape);
        std::mem::swap(&mut self.base_buf.cars, &mut self.best_cs);
        (self.best_cost, self.modified, *n) = (c, true, *n + 1);
        sc.sync_exact_cache(ev.snap, &ev.cfg(ev.span.2), &self.tape);
    }

    fn search_presses(&mut self, sc: &mut SceneArena, ev: &IntervalEval<'_>, cnt: &mut usize) {
        let (p, a, l, _) = ev.span;
        edges_into(ev.frames, p, a, a + l, &mut self.found_edges);
        if self.found_edges.is_empty() || self.best_cost < PRESS_WORTH {
            return;
        }
        let before = car_at(ev.frames, a - 1, p).expect("scene_ok").controls;
        self.found_edges.iter_mut().for_each(|(r, _)| *r -= a);
        for k in 0..self.found_edges.len() {
            let (at, edge) = self.found_edges[k];
            let prev = if k == 0 {
                0
            } else {
                self.found_edges[k - 1].0 + 1
            };
            let next = self.found_edges.get(k + 1).map_or(l, |e| e.0);
            let (lo, hi) = (
                prev.max(at.saturating_sub(PRESS_REACH)),
                next.min(at + PRESS_REACH + 1),
            );
            let (mut best_m, mut thresh) = (None, self.best_cost - PRESS_WORTH);
            for to in (lo..hi).filter(|&to| to != at) {
                if let Edge::Air = edge {
                    write_air_press(
                        &self.tape,
                        l,
                        at,
                        to,
                        (before, ev.cars.1.controls),
                        &mut self.tried_tape,
                    );
                } else {
                    copy_slice(&mut self.tried_tape, &self.tape);
                    let (r, v) = (at.min(to)..at.max(to), self.tape[at].jump ^ (to > at));
                    self.tried_tape[r].iter_mut().for_each(|s| s.jump = v);
                }
                let pen = UPDATE_PRICE * to.abs_diff(at) as f32;
                if let Some(raw) = self.eval_cand(sc, ev, (false, false, pen, thresh)) {
                    (thresh, best_m) = (raw + pen, Some((to, raw)));
                }
            }
            if let Some((to, raw_cost)) = best_m {
                self.found_edges[k].0 = to;
                self.accept_sync(sc, ev, raw_cost, cnt);
            }
        }
    }

    fn search_changes(&mut self, sc: &mut SceneArena, ev: &IntervalEval<'_>, cnt: &mut usize) {
        if self.best_cost < CHANGE_WORTH {
            return;
        }
        let ((p, a, l, _), tg) = (ev.span, &ev.cars.1);
        let boost_ok = no_boost_pickup(ev.frames, p, a, a + l);
        let all = [
            Channel::Steer,
            Channel::Throttle,
            Channel::Handbrake,
            Channel::Boost,
        ];
        for _ in 0..CHANGE_MOVES {
            ground_seq_into(&self.base_buf.cars[..l], &mut self.ground_buf);
            let mut best: Option<f32> = None;
            for &ch in &all[..3 + usize::from(boost_ok)] {
                let reach = [CHANGE_REACH, CHANGE_REACH, HANDBRAKE_REACH, BOOST_REACH][ch as usize];
                for at in 1..l {
                    if !ch.changed(&self.tape[at], &self.tape[at - 1]) {
                        continue;
                    }
                    let lo = at.saturating_sub(reach).max(1);
                    for to in (lo..(at + reach + 1).min(l)).filter(|&to| to != at) {
                        copy_slice(&mut self.tried_tape, &self.tape);
                        let (r, src) = if to > at {
                            (at..to, at - 1)
                        } else {
                            (to..at, at)
                        };
                        r.for_each(|k| ch.copy_from(&mut self.tried_tape[k], &self.tape[src]));
                        let (cb, th) = (
                            ch == Channel::Boost,
                            best.unwrap_or(self.best_cost - CHANGE_WORTH),
                        );
                        best = self.eval_cand(sc, ev, (true, cb, 0.0, th)).or(best);
                    }
                }
            }
            let diff = self.base_buf.cars[l - 1].boost - tg.boost;
            let on = diff > 0.25;
            if boost_ok && diff.abs() > 0.25 && self.tape[..l].iter().all(|c| c.boost != on) {
                let w = ((diff.abs() / BOOST_PER_TICK).round() as usize)
                    .clamp(1, 6)
                    .min(l);
                for p0 in (0..=l - w).step_by(1 + usize::from(l > 12)) {
                    if !(on && !tg.controls.boost && p0 + w == l && w < 12) {
                        copy_slice(&mut self.tried_tape, &self.tape);
                        self.tried_tape[p0..p0 + w]
                            .iter_mut()
                            .for_each(|s| s.boost = on);
                        let th = best.unwrap_or(self.best_cost - CHANGE_WORTH);
                        best = self.eval_cand(sc, ev, (true, true, 0.0, th)).or(best);
                    }
                }
            }
            let Some(cost) = best else {
                break;
            };
            self.accept_sync(sc, ev, cost, cnt);
        }
    }

    fn fit_analog(&mut self, sc: &mut SceneArena, ev: &IntervalEval<'_>, cnt: &mut usize) {
        let (l, cs) = (ev.span.2, &self.base_buf.cars[..ev.span.2]);
        let ((sg, sj), (tg, tj)) = (
            (
                ev.cars.0.internals.is_on_ground,
                ev.cars.0.internals.is_jumping,
            ),
            (
                ev.cars.1.internals.is_on_ground,
                ev.cars.1.internals.is_jumping,
            ),
        );
        if sg && tg && !sj && !tj {
            LmCtx::run_span(sc, ev, (AnalogMode::Ground, 0, l, false), self, cnt);
        } else if !sg {
            let hi = if tg {
                cs.iter().take_while(|s| !s.is_on_ground()).count()
            } else {
                l
            };
            LmCtx::run_span(sc, ev, (AnalogMode::Air, 0, hi, false), self, cnt);
        } else if sg && !tg {
            let lo = cs.iter().take_while(|s| s.is_on_ground()).count();
            if !sj {
                LmCtx::run_span(sc, ev, (AnalogMode::Ground, 0, lo, true), self, cnt);
            }
            LmCtx::run_span(sc, ev, (AnalogMode::Air, lo, l, false), self, cnt);
        }
    }
}

/// Full-scene jump/dodge edge timing, driving-channel switches, and continuous 12D LM.
fn place_contact_controls(fr: &mut [Frame], scratch: &mut SceneArena) -> (usize, usize, usize) {
    let (players, mut counts) = (scratch.players, (0, 0, 0));
    let (mut snap, mut bts, mut cw): (SceneSnap, Vec<usize>, ContactWork) = Default::default();
    for p in 0..players {
        for pair in update_rows(fr, p).windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if !is_contact_interval(fr, p, a, b, CONTACT_CAR_RADIUS)
                || !scene_ok(fr, a, b, 1, players)
                || has_flip_reset(fr, p, a, b)
                || !no_teleport(fr, p, a, b)
            {
                continue;
            }
            let _ = ball_targets(fr, p, a, b, &mut bts);
            let max_end = bts.iter().copied().max().unwrap_or(b).max(b);
            let (int_len, roll_steps) = (b - a, max_end - a);
            if !scene_ok(fr, a, max_end, 0, players)
                || !scratch.fill_snap_from_frame(fr, a, p, roll_steps, false, &mut snap)
            {
                continue;
            }
            let (&start, &target) = (car_at(fr, a, p).expect("s"), car_at(fr, b, p).expect("s"));
            cw.tape.clear();
            cw.tape
                .extend((a..max_end).map(|r| car_at(fr, r, p).expect("s").controls));
            if !scratch.seed_and_cache_exact(
                &snap,
                &SceneRollSpec::simple(p, roll_steps, int_len),
                &cw.tape,
                &mut cw.base_buf,
            ) {
                continue;
            }
            let (bef, end_c) = (
                car_at(fr, b - 1, p).expect("s"),
                &cw.base_buf.cars[int_len - 1],
            );
            let prev_s = &cw.base_buf.cars[int_len - 2];
            if (prev_s.phys.pos - Vec3A::from(bef.body.position)).length() >= CONSISTENT_POS
                || flags(prev_s) != car_flags(bef)
                || flags(end_c) != car_flags(&target)
                || !flip_dir_ok(end_c, &target)
            {
                continue;
            }
            let (oce, ole) = (car_error(end_c, &target), linear_error(end_c, &target));
            let obe = ball_targets_err(fr, &cw.base_buf.ball, a, &bts);
            cw.best_cost = oce + obe;
            if ![oce, ole, obe, cw.best_cost]
                .into_iter()
                .all(f32::is_finite)
                || cw.best_cost < LM_WORTH
            {
                continue;
            }
            let orr = body_rot(&target.body)
                .map_or(0.0, |tr| rot_err_vec(end_c.phys.rot_mat, tr).length());
            let ev = IntervalEval {
                frames: fr,
                snap: &snap,
                span: (p, a, int_len, roll_steps),
                cars: (start, target),
                orig_transitions: orig_gnd_tr(fr, p, start.internals.is_on_ground, a, b),
                bts: &bts,
                orig_ball_end: cw.base_buf.ball[int_len - 1],
                orig_err: [oce, obe, (end_c.boost - target.boost).abs(), ole, orr],
            };
            cw.modified = false;
            cw.search_presses(scratch, &ev, &mut counts.0);
            cw.search_changes(scratch, &ev, &mut counts.1);
            cw.fit_analog(scratch, &ev, &mut counts.2);
            if !cw.modified {
                continue;
            }
            for (s, (co, &ctrl)) in cw.base_buf.cars[..int_len].iter().zip(&cw.tape).enumerate() {
                if let Some(Some(c)) = fr[a + s].state.cars.get_mut(p) {
                    c.controls = ctrl;
                }
                let new = crate::convert::car(co);
                if let Some(Some(car)) = fr[a + s + 1].state.cars.get_mut(p) {
                    (car.previous_controls, car.internals) = (ctrl, new.internals);
                    car.body = if a + s + 1 == b {
                        target.body
                    } else {
                        new.body
                    };
                }
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::restore;
    use crate::scene_arena::test_helpers::*;
    use crate::testkit::assert_ball_bits;

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }

    #[test]
    fn contact_math_and_guards_work() {
        blk! {
            let (id, pi, fr2, v) = (Mat3A::IDENTITY, std::f32::consts::PI, std::f32::consts::FRAC_PI_2, Vec3A::new);
            let e = rot_err_vec(Mat3A::from_rotation_z(0.3 + fr2), Mat3A::from_rotation_z(0.3));
            assert!(rot_err_vec(id, id).length() < 1e-6 && (e.z - fr2).abs() < 1e-4 && e.x.abs() < 1e-4 && rot_err_vec(Mat3A::from_rotation_x(pi), id).is_finite());
            assert_eq!((ground_transitions([true, true, false, false, true].into_iter()), ground_transitions([true, false, true, false].into_iter()), ground_transitions([false, false].into_iter())), ((1, 1), (2, 1), (0, 0)));
            let (mut target, mut base) = (Car::default(), vec![Controls::default(); 4]); (base[0].throttle, base[2].jump, base[2].pitch) = (1.0, true, -1.0);
            let (mut g, mut a) = (Vec::new(), Vec::new());
            apply_analog_into(&base, (0, 4), AnalogMode::Ground, &[0.5, 0.5, -1.5, -1.5, 0.0, 0.0], (4, false), &mut g);
            apply_analog_into(&base, (1, 4), AnalogMode::Air, &[0.4, 0.2, 0.1, 0.0, 0.0, 0.0], (3, false), &mut a);
            assert!((g[0].throttle + 0.5).abs() < 1e-6 && (g[1].throttle + 1.0).abs() < 1e-6 && (g[0].steer - 0.5).abs() < 1e-6 && (a[2].pitch, a[2].yaw) == (-1.0, 0.0) && (a[0].pitch, a[1].pitch, a[3].pitch) == (0.0, 0.4, 0.4));
            (target.internals.is_flipping, target.internals.flip_relative_torque) = (true, [0.0, 1.0, 0.0]);
            let (mut same, mut opp, mut orig) = (CarState::DEFAULT, CarState::DEFAULT, BallState::DEFAULT);
            (same.flip_rel_torque, opp.flip_rel_torque) = (v(0.2, 0.9, 0.0), v(0.0, -0.8, 0.0));
            assert!(flip_dir_ok(&same, &target) && !flip_dir_ok(&opp, &target));
            (orig.phys.pos, orig.phys.vel) = (v(100.0, 200.0, 300.0), Vec3A::X * 500.0);
            let mut hit = orig; hit.phys.vel = Vec3A::X * 520.0;
            assert!(ball_guard_ok(&[orig, orig], &orig, 0.0, &[], &[], (0, 2)) && !ball_guard_ok(&[orig, hit], &orig, 0.0, &[], &[], (0, 2)));
            let mut bs = test_ball([0.0, 0.0, 93.0], [100.0, 0.0, 0.0]);
            assert_eq!([9, 10, 22, 23, 24, 25, 30].map(|r| owner_for_row(&[10, 23, 25, 30], r)), [None, Some(0), Some(0), Some(1), Some(1), Some(2), Some(3)]);
            let tb = Body { position: [0.0, 0.0, 93.0], velocity: [100.0, 0.0, 0.0], ..Body::default() };
            assert!(ball_error(&bs, &tb) < 1e-6); bs.phys.ang_vel = Vec3A::Y * 2.0; assert!((ball_error(&bs, &tb) - 2.0 * BALL_ANG_WEIGHT).abs() < 1e-5);
        }
    }

    #[test]
    fn contact_prefix_resume_matches_full_rollout_bit_exact() {
        blk! {
            let mut sc = SceneArena::new_void_test(&[Hitbox::Octane, Hitbox::Dominus], &[Team::Blue, Team::Orange], false);
            let (steps, int_len, pi) = (24usize, 16usize, std::f32::consts::PI);
            let (c0, c1, ball) = (test_car([-180.0, 0.0, 300.0], [1100.0, 0.0, 40.0], 0.0, 80.0, false), test_car([260.0, 25.0, 300.0], [-1050.0, -20.0, 40.0], pi, 60.0, false), test_ball([0.0, 0.0, 300.0], [0.0, 30.0, 50.0]));
            let (c0ctl, octl) = (test_ctl(0.0, 0.0, -0.1, 0.15, true), restore::controls(&test_ctl(0.0, 0.0, 0.1, -0.15, true)));
            let (bt, snap) = (vec![c0ctl; steps], test_snap(&[(c0, restore::controls(&c0ctl)), (c1, octl)], 400, ball, (0, 0.0), 0b11, steps));
            let (cfg, (mut base, mut cached, mut fresh)) = (SceneRollSpec::simple(0, steps, int_len), Default::default());
            assert!(sc.seed_and_cache_exact(&snap, &cfg, &bt, &mut base) && (base.ball[steps - 1].phys.vel - ball.phys.vel).length() > 100.0);
            for d in [0usize, 1, 5, 11, int_len - 1, steps] {
                let mut cand = bt.clone(); if d < int_len { cand[d..int_len].iter_mut().for_each(|r| (r.yaw, r.roll) = (-0.3, 0.2)); }
                assert!(sc.roll_cached_guarded::<false, _>(&snap, &cfg, &cand, &mut cached, false, |_, _, _| true) && sc.roll_snapshot_into(&snap, &cfg, None, Some(&cand), &mut fresh));
                assert_roll_bits(&cached, &fresh, &[], &format!("d={d}"));
            }
            let mut upd = bt; upd[6..12].iter_mut().for_each(|r| r.pitch = 0.35); sc.sync_exact_cache(&snap, &cfg, &upd);
            sc.build_probe_cache(&snap, 4, int_len, &[]); upd[10..int_len].iter_mut().for_each(|r| r.roll = -0.25);
            assert!(sc.roll_cached_guarded::<true, _>(&snap, &cfg, &upd, &mut cached, false, |_, _, _| true));
            sc.restore_full_nopads_from_exact(4);
            for (step, c) in upd[4..steps].iter().enumerate() {
                let a = sc.full_nopads_mut(); a.set_car_controls(0, restore::controls(c)); a.set_car_controls(1, octl); a.step_tick_probe();
                assert_eq!(cached.cars[4 + step].phys.pos.to_array().map(f32::to_bits), a.get_car_state(0).phys.pos.to_array().map(f32::to_bits));
                assert_ball_bits(&cached.ball[4 + step], a.get_ball_state(), &format!("p[{step}]"));
            }
        }
    }
}
