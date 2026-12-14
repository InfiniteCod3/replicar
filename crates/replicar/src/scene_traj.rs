//! Full-scene multi-interval open-loop trajectory refinement for contact and touch neighborhoods.
//!
//! Refines car-car 50/50s, bumps, dribbles, shots, and close ball interactions skipped by
//! single-car `traj_refine.rs` via `SceneTrajArena`, preserving truth ticks, update-row bodies,
//! other-car non-disturbance, and coherent post-touch ball/bump propagation.

use glam::Vec3A;
use replicar_format::CarStatus;
use replicar_format::record::{Body, Car, Controls, Frame};
use rocketsim::{BallState, CarState};

use crate::fast_roll::tapes_bits_eq;
use crate::opt::{broyden_rank1_flat_f64, lm_predicted_reduction_sq_f64, solve_small};
use crate::restore;
use crate::scene_arena::{
    OtherSample, SceneArena, SceneRollOut, SceneRollSpec, SceneSnap, copy_slice, frame_ball,
    restore_car_rebased,
};
use crate::traj_refine::{
    BALL_GUARD_DIST, BALL_RES_POS, BALL_RES_VEL, BallTarget, DISC_MAX_UPDATES, DISC_MIN_GAIN,
    DISC_MOVES, DISC_REACH, FD_STEP, FLIP_RESET_MARGIN, HIGH_ERR_POS, HIGH_ERR_ROT_RAD, MAX_DIM,
    MAX_INTERVAL_TICKS, MAX_TICK_STEP, MAX_UPDATE_STEP, MIN_ERR_GAIN, MIN_LOSS_GAIN, MIN_REL_GAIN,
    PARETO_BOOST_STRICT, Param, SKIP_ANG_RADS, SKIP_POS_UU, SKIP_ROT_RAD, SKIP_VEL_TAIL_UUS,
    THREE_ITER_POS, THREE_ITER_ROT_RAD, TrajRefined, UPDATE_WEIGHTS, WindowTarget,
    apply_params_into, ball_body_error, ball_untouched_ok, body_finite, build_params, car_at,
    car_flags, comp_errors, flags, flip_dir_ok, ground_seq_matches, ground_transitions,
    has_flip_reset, has_own_ball_contact, huber_scale, interval_moved, interval_same_ok,
    min_ball_dist, no_boost_pickup, orig_rows_transitions, pareto_end0_ok,
    probe_has_zero_physics_effect, residual_12, rot_error_rad, rot_mat, span_has_wall, state_error,
    write_interval_rows,
};

pub(crate) use crate::scene_arena::SceneArena as SceneTrajArena;

const SCENE_MAX_UPDATES: usize = 5;
const SCENE_MAX_TICKS: usize = 56;
const SCENE_NON_TOUCH_MAX_UPDATES: usize = 3;
const SCENE_NON_TOUCH_MAX_TICKS: usize = 36;
const SCENE_NON_TOUCH_POS_UU: f32 = 0.45;
const SCENE_NON_TOUCH_VEL_TAIL_UUS: f32 = 6.0;
const SCENE_NON_TOUCH_ROT_RAD: f32 = 0.65 * std::f32::consts::PI / 180.0;
const SCENE_NON_TOUCH_BALL_WORTHY: f32 = 1.0;
const SCENE_PASS2_POS_UU: f32 = 1.2;
const SCENE_PASS2_BALL_ERR: f32 = 2.0;
const SCENE_DISC_POS_UU: f32 = 1.2;
const SCENE_DISC_VEL_TAIL_UUS: f32 = 12.0;
const SCENE_DISC_BOOST_ERR: f32 = 0.15;
const SCENE_NON_TOUCH_TWO_ITER_POS_UU: f32 = 1.5;
const SCENE_NON_TOUCH_ITER0_MIN_REL_DROP: f32 = 0.15;
const SCENE_CAR_DIST: f32 = 280.0;
const BUMP_CAR_DIST: f32 = 240.0;
const SCENE_BALL_INT0_DIST: f32 = 220.0;
const SCENE_OTHER_BALL_DIST: f32 = 650.0;
const SCENE_MAX_WINDOW_POS_ERR: f32 = 120.0;
const SCENE_JUMP_REACH: usize = 4;
const SCENE_HUBER_KNEE: f32 = 36.0;
const SCENE_BALL_WEIGHT: f32 = 0.85;
const SCENE_OTHER_RES_WEIGHT: f32 = 0.35;
const SCENE_BUMP_RES_WEIGHT: f32 = 0.70;
const TOUCH_TAIL_TICKS: usize = 16;

#[derive(Default)]
struct ExactSpanRoll {
    balls: Vec<BallState>,
    car_p_0: Vec<CarState>,
    cars_steps: Vec<CarState>,
    players: usize,
}

impl ExactSpanRoll {
    #[inline]
    fn car(&self, step: usize, pl: usize) -> &CarState {
        &self.cars_steps[step * self.players + pl]
    }
}

struct OtherTarget {
    player: usize,
    idx: usize,
    car: Car,
    pos: Vec3A,
    vel: Vec3A,
    base_state: CarState,
    base_err: f32,
    base_flags: ([bool; 3], bool, bool),
    in_b_other: bool,
    include_in_res: bool,
}

struct SceneBallTarget {
    target: BallTarget,
    base_pos_err: f32,
    base_vel_err: f32,
    base_ang_err: f32,
    base_err: f32,
    in_b_ball: bool,
    active_in_res: bool,
}

fn roll_exact_span_into(
    arena: &mut SceneArena,
    fr: &[Frame],
    (a, b, end_row): (usize, usize, usize),
    p: usize,
    tape0_p: &[Controls],
    new_b: Option<&CarState>,
    out: &mut ExactSpanRoll,
) -> Option<()> {
    let l0 = b.saturating_sub(a);
    let len = end_row
        .checked_sub(a)
        .filter(|&l| l > 0 && b > a && tape0_p.len() == l0 && end_row >= b && end_row < fr.len())?;
    let (ar, tick, hits) = arena.seed_full_from_frame(&fr[a], true, false)?;
    out.balls.clear();
    out.car_p_0.clear();
    out.cars_steps.clear();
    out.players = hits.len();
    for step in 0..len {
        let row = a + step;
        for pl in 0..out.players {
            let ctrl = if pl == p && row < b {
                tape0_p[step]
            } else {
                car_at(fr, row, pl)?.controls
            };
            ar.set_car_controls(pl, restore::controls(&ctrl));
        }
        ar.step_tick();
        *tick += 1;
        let (next_row, dst_tick) = (row + 1, fr[row + 1].sim_tick);
        out.balls.push(*ar.get_ball_state());
        for (pl, orig_hit) in hits.iter().copied().enumerate() {
            let mut st = *ar.get_car_state(pl);
            st.last_extra_hit_tick =
                restore::rebase_last_extra_hit(st.last_extra_hit_tick, *tick, dst_tick, orig_hit);
            if step < l0 && pl == p {
                out.car_p_0.push(st);
            }
            out.cars_steps.push(st);
        }
        if next_row >= end_row {
            continue;
        }
        if fr[next_row].updates.ball_ticks_since_update == Some(0) {
            ar.set_ball_state(frame_ball(&fr[next_row]));
        }
        let mut snapped = 0u64;
        for pl in 0..out.players {
            let is_p = pl == p && next_row == b;
            let is_o = pl != p && fr[next_row].updates.car_updated.get(pl) == Some(&Some(true));
            if (is_p || is_o)
                && let Some(&(mut mod_row)) = car_at(fr, next_row, pl)
            {
                if is_p && let Some(st) = new_b {
                    mod_row.internals = crate::convert::car(st).internals;
                }
                let (st, orig) = restore_car_rebased(&mod_row, dst_tick, *tick)?;
                hits[pl] = orig;
                ar.reset_car_transient_contacts(pl);
                ar.seed_car_state(pl, st);
                snapped |= 1u64 << pl;
            }
        }
        (0..out.players)
            .filter(|pl| (snapped >> pl) & 1 != 0)
            .for_each(|pl| ar.refresh_car_sticky_gate(pl));
    }
    Some(())
}

fn car_untouched_ok(cand: &CarState, base: &CarState) -> bool {
    let (dp, dv, db) = (
        (cand.phys.pos - base.phys.pos).length(),
        (cand.phys.vel - base.phys.vel).length(),
        (cand.boost - base.boost).abs(),
    );
    dp.is_finite()
        && dv.is_finite()
        && db.is_finite()
        && dp <= 1e-4
        && dv <= 1e-3
        && db <= PARETO_BOOST_STRICT
}

/// Row-consistency check tolerating RocketSim's benign vertical ground-suspension restore bounce.
fn exact_same_row_ok(sim: &CarState, row: &Car) -> bool {
    if flags(sim) != car_flags(row) {
        return false;
    }
    let dp = sim.phys.pos - Vec3A::from(row.body.position);
    let (dv, dr) = (
        sim.phys.vel - Vec3A::from(row.body.velocity),
        rot_error_rad(sim.phys.rot_mat, rot_mat(row)),
    );
    dp.is_finite()
        && dv.is_finite()
        && dr.is_finite()
        && if sim.is_on_ground() && row.internals.is_on_ground {
            dp.x.hypot(dp.y) < 0.03
                && dv.x.hypot(dv.y) < 0.8
                && dp.z.abs() < 0.25
                && dv.z.abs() < 3.5
                && dr < 0.08_f32.to_radians()
        } else {
            dp.length() < 0.02 && dv.length() < 0.5 && dr < 0.05_f32.to_radians()
        }
}

fn ball_pos_vel_ang_err(ball: &BallState, body: &Body) -> (f32, f32, f32) {
    (
        (ball.phys.pos - Vec3A::from(body.position)).length(),
        (ball.phys.vel - Vec3A::from(body.velocity)).length(),
        (ball.phys.ang_vel - Vec3A::from(body.angular_velocity)).length(),
    )
}

fn ball_pareto_ok(cand: &BallState, bt: &SceneBallTarget) -> bool {
    let ((cp, cv, ca), ce) = (
        ball_pos_vel_ang_err(cand, &bt.target.body),
        ball_body_error(cand, &bt.target.body),
    );
    let (bp, bv, ba, be) = (
        bt.base_pos_err,
        bt.base_vel_err,
        bt.base_ang_err,
        bt.base_err,
    );
    let (mp, mv, ma, me) = if bp <= 0.02 && bv <= 1.0 {
        (bp + 0.0005, bv + 0.02, ba + 0.002, be + 0.001)
    } else if bp > 0.5 || bv > 10.0 {
        (bp * 1.02 + 0.02, bv * 1.02 + 0.5, ba * 1.10 + 0.20, be)
    } else {
        (bp + 0.002, bv + 0.05, ba + 0.01, be)
    };
    cp.is_finite()
        && cv.is_finite()
        && ca.is_finite()
        && ce.is_finite()
        && cp <= mp
        && cv <= mv
        && ca <= ma
        && ce <= me
}

fn ball_same_ok(frames: &[Frame], a: usize, b_ball: usize, base_balls: &[BallState]) -> bool {
    (a + 1..b_ball).all(|r| {
        frames[r].updates.ball_ticks_since_update == Some(0)
            || base_balls.get(r - a - 1).is_some_and(|sb| {
                let (dp, dv, _) = ball_pos_vel_ang_err(sb, &frames[r].state.ball.body);
                dp.is_finite() && dv.is_finite() && dp < 0.03 && dv < 0.3
            })
    })
}

fn other_ball_contact(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    frames[lo..=hi].iter().any(|fr| {
        fr.game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) != p))
    })
}

fn min_other_car_dist(frames: &[Frame], p: usize, lo: usize, hi: usize) -> f32 {
    frames[lo..=hi]
        .iter()
        .filter_map(|fr| {
            let pos = Vec3A::from(fr.state.cars.get(p)?.as_ref()?.body.position);
            fr.state
                .cars
                .iter()
                .enumerate()
                .filter(|&(o, _)| o != p)
                .filter_map(|(_, oc)| {
                    Some((Vec3A::from(oc.as_ref()?.body.position) - pos).length())
                })
                .reduce(f32::min)
        })
        .fold(f32::INFINITY, f32::min)
}

fn scene_interval_eligible(frames: &[Frame], p: usize, a: usize, b: usize, players: usize) -> bool {
    let (Some(segment), fr_lo, fr_hi) = (
        (b > a + 1 && b - a <= MAX_INTERVAL_TICKS && b < frames.len())
            .then(|| frames[a].segment)
            .flatten(),
        a.saturating_sub(FLIP_RESET_MARGIN),
        (b + FLIP_RESET_MARGIN).min(frames.len() - 1),
    ) else {
        return false;
    };
    if (0..players).any(|pl| has_flip_reset(frames, pl, fr_lo, fr_hi)) {
        return false;
    }
    let mut prev_pos: Option<Vec3A> = None;
    (a..=b).all(|row| {
        let fr = &frames[row];
        let ok = fr.segment == Some(segment)
            && (row == a || fr.sim_tick == frames[row - 1].sim_tick + 1)
            && fr.state.car_status.len() == players
            && fr.state.cars.len() == players
            && (0..players).all(|pl| {
                fr.state.car_status[pl] == CarStatus::Active
                    && fr.state.cars[pl]
                        .as_ref()
                        .is_some_and(|c| !c.internals.is_demoed && body_finite(c))
            });
        ok && {
            let pos = Vec3A::from(fr.state.cars[p].as_ref().expect("ok").body.position);
            let lim = if row == b {
                MAX_UPDATE_STEP
            } else {
                MAX_TICK_STEP
            };
            prev_pos
                .replace(pos)
                .is_none_or(|prev| (pos - prev).length() <= lim)
        }
    })
}

fn window_needs_scene(frames: &[Frame], p: usize, a: usize, b: usize, end_max: usize) -> bool {
    has_own_ball_contact(frames, p, a, b)
        || min_other_car_dist(frames, p, a, end_max) < SCENE_CAR_DIST
        || min_ball_dist(frames, p, a, b) < SCENE_BALL_INT0_DIST
        || (other_ball_contact(frames, p, a, end_max)
            && min_ball_dist(frames, p, a, end_max) < SCENE_OTHER_BALL_DIST)
}

fn jump_press_count(prev_jump: bool, tape: &[Controls]) -> usize {
    tape.iter()
        .fold((0usize, prev_jump), |(n, p), c| {
            (n + usize::from(c.jump && !p), c.jump)
        })
        .0
}

fn for_each_scene_jump_candidate(
    cur: &[Controls],
    l0: usize,
    (pj, nj, sg): (bool, bool, bool),
    base: &[CarState],
    reach: usize,
    sc: &mut Vec<Controls>,
    mut emit: impl FnMut(&[Controls], usize),
) {
    if l0 == 0 || cur.len() < l0 || base.len() < l0 {
        return;
    }
    let (orig_p, orig_br) = (jump_press_count(pj, &cur[..l0]), !cur[l0 - 1].jump && nj);
    let pyr_set =
        |r: &mut Controls, s: &Controls| (r.pitch, r.yaw, r.roll) = (s.pitch, s.yaw, s.roll);
    let mut try_j =
        |lo: usize, hi: usize, val: bool, pyr: Option<(usize, usize, usize, usize)>, d| {
            copy_slice(sc, cur);
            sc[lo..hi].iter_mut().for_each(|r| r.jump = val);
            if let Some((clo, chi, si, di)) = pyr {
                let s = cur.get(si).copied().unwrap_or_default();
                sc[clo..chi].iter_mut().for_each(|r| pyr_set(r, &s));
                pyr_set(
                    &mut sc[di],
                    &cur[if clo == 0 && si + 1 < l0 { 0 } else { si + 1 }],
                );
            }
            if sc[..l0] != cur[..l0]
                && jump_press_count(pj, &sc[..l0]) == orig_p
                && (!sc[l0 - 1].jump && nj) == orig_br
            {
                emit(sc, d);
            }
        };
    for at in (1..l0).filter(|&at| cur[at].jump != cur[at - 1].jump) {
        let air_d = cur[at].jump && !base[at - 1].is_on_ground();
        for to in (at.saturating_sub(reach)..=(at + reach).min(l0)).filter(|&t| t != at) {
            let (lo, hi, v) = if to > at {
                (at, to, cur[at - 1].jump)
            } else {
                (to, at, cur[at].jump)
            };
            let pyr = (air_d && (to < at || to < l0)).then(|| {
                if to > at {
                    (at, to, at - 1, to)
                } else {
                    (to + 1, at + 1, at - 1, to)
                }
            });
            try_j(lo, hi, v, pyr, to.abs_diff(at));
        }
    }
    if pj != cur[0].jump {
        (1..=reach.min(l0 - usize::from(!pj)))
            .for_each(|to| try_j(0, to, pj, (!pj && !sg).then_some((0, to, 1, to)), to));
    }
    if cur[l0 - 1].jump && !nj {
        (l0.saturating_sub(reach)..l0).for_each(|to| try_j(to, l0, false, None, l0 - to));
    }
}

type BoolChannel = (fn(&Controls) -> bool, fn(&mut Controls, bool));

fn for_each_bool_edge(
    cur: &[Controls],
    l0: usize,
    (pc, tc): (Option<Controls>, Controls),
    (get, set): BoolChannel,
    sc: &mut Vec<Controls>,
    mut emit: impl FnMut(&[Controls], usize),
) {
    let mut emit_r = |lo: usize, hi: usize, val: bool, d: usize| {
        copy_slice(sc, cur);
        sc[lo..hi].iter_mut().for_each(|r| set(r, val));
        emit(sc, d);
    };
    for at in (1..l0).filter(|&at| get(&cur[at]) != get(&cur[at - 1])) {
        for to in (at.saturating_sub(DISC_REACH)..=(at + DISC_REACH).min(l0)).filter(|&t| t != at) {
            emit_r(
                at.min(to),
                at.max(to),
                get(&cur[at - usize::from(to > at)]),
                to.abs_diff(at),
            );
        }
    }
    if let Some(p0) = pc
        && get(&p0) != get(&cur[0])
    {
        (1..=DISC_REACH.min(l0)).for_each(|to| emit_r(0, to, get(&p0), to));
    }
    if get(&tc) != get(&cur[l0 - 1]) {
        (l0.saturating_sub(DISC_REACH)..l0).for_each(|to| emit_r(to, l0, get(&tc), l0 - to));
    }
}

#[derive(Default)]
struct SceneBase {
    targets: Vec<WindowTarget>,
    ball_targets: Vec<SceneBallTarget>,
    other_targets: Vec<OtherTarget>,
    base_roll: SceneRollOut,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardVerdict {
    Pass,
    OtherFail,
    BallFail,
}

#[inline]
fn o0_ok(p: usize, bump: Option<(usize, usize)>, o0: &[CarState], b0: &[CarState]) -> bool {
    o0.iter().zip(b0).enumerate().all(|(pl, (co, bo))| {
        pl == p || bump.is_some_and(|(bp, _)| pl == bp) || car_untouched_ok(co, bo)
    })
}

#[inline]
fn push_huber6(res_out: &mut Vec<f32>, dp: Vec3A, dv: Vec3A, weight: f32) -> bool {
    let r6 = [dp.x, dp.y, dp.z, dv.x, dv.y, dv.z];
    if !r6.iter().all(|v| v.is_finite()) {
        return false;
    }
    let norm = r6.iter().map(|x| x * x).sum::<f32>().sqrt();
    let scale = weight * huber_scale(norm, SCENE_HUBER_KNEE);
    res_out.extend(r6.into_iter().map(|v| v * scale));
    true
}

fn sum_ball_err(bts: &[SceneBallTarget], rolled: &[BallState]) -> Option<f32> {
    let n_ab = bts
        .iter()
        .filter(|b| b.active_in_res && b.target.idx < rolled.len())
        .count();
    let bw = SCENE_BALL_WEIGHT / (n_ab.max(1) as f32).sqrt();
    bts.iter()
        .filter(|b| b.active_in_res && b.target.idx < rolled.len())
        .try_fold(0.0f32, |s, b| {
            let be = ball_body_error(&rolled[b.target.idx], &b.target.body);
            be.is_finite().then_some(s + bw * be)
        })
}

impl SceneBase {
    fn check_guards(&self, m: &WindowMeta, r: &SceneRollOut) -> GuardVerdict {
        if !o0_ok(m.p, m.allow_bump, &r.other_end0, &self.base_roll.other_end0) {
            return GuardVerdict::OtherFail;
        }
        let o_u0 = m.allow_bump.is_none_or(|(bp, _)| {
            car_untouched_ok(&r.other_end0[bp], &self.base_roll.other_end0[bp])
        });
        let Some(co) = self
            .other_targets
            .iter()
            .zip(&r.other_states)
            .try_fold(0.0, |a, (o, c)| {
                let ok = o_u0
                    || !o.in_b_other
                    || (flip_dir_ok(c, &o.car)
                        && pareto_end0_ok(c, &o.base_state, &o.car, true, false));
                let ce = state_error(c, &o.car, 0.0);
                (flags(c) == o.base_flags && ok && ce.is_finite() && ce <= o.base_err * 1.15 + 0.40)
                    .then_some(a + ce)
            })
        else {
            return GuardVerdict::OtherFail;
        };
        if !co.is_finite() || co > m.base_other_sum + 0.05 {
            return GuardVerdict::OtherFail;
        }
        let u0 = ball_untouched_ok(&r.ball[m.l0 - 1], &self.base_roll.ball[m.l0 - 1]);
        if (!u0 && m.in_touch_b_ball.is_none())
            || (!m.has_ball_int
                && (!u0
                    || !ball_untouched_ok(
                        r.ball.last().unwrap(),
                        self.base_roll.ball.last().unwrap(),
                    )))
        {
            return GuardVerdict::BallFail;
        }
        if !m.has_ball_int {
            return GuardVerdict::Pass;
        }
        let Some(cand_b) = self.ball_targets.iter().try_fold(0.0f32, |acc, bt| {
            let bs = r.ball.get(bt.target.idx)?;
            let ce = ball_body_error(bs, &bt.target.body);
            ((u0 || !bt.in_b_ball || ball_pareto_ok(bs, bt))
                && ce.is_finite()
                && ce <= bt.base_err * 1.15 + 0.40)
                .then_some(acc + ce)
        }) else {
            return GuardVerdict::BallFail;
        };
        if cand_b.is_finite() && cand_b <= m.base_ball_sum + 0.02 {
            GuardVerdict::Pass
        } else {
            GuardVerdict::BallFail
        }
    }

    fn eval_cont(&self, m: &WindowMeta, r: &SceneRollOut, out: &mut Vec<f32>) -> Option<f32> {
        if ground_transitions(m.start_gnd, &r.cars) != m.tr[0] {
            return None;
        }
        out.clear();
        let mut w_err = 0.0f32;
        for t in &self.targets {
            let s = r.cars.get(t.idx)?;
            if flags(s) != t.flags
                || !flip_dir_ok(s, &t.car)
                || (s.boost - t.base_boost).abs() > PARETO_BOOST_STRICT
            {
                return None;
            }
            let r12 = residual_12(s, t.pos, t.vel, t.rot, t.ang)?;
            let sc = t.weight
                * huber_scale(
                    r12.iter().map(|x| x * x).sum::<f32>().sqrt(),
                    SCENE_HUBER_KNEE,
                );
            out.extend(r12.into_iter().map(|v| v * sc));
            let e = state_error(s, &t.car, 0.0);
            w_err += e.is_finite().then_some(t.weight * e)?;
        }
        let n_ab = self
            .ball_targets
            .iter()
            .filter(|b| b.active_in_res)
            .count()
            .max(1);
        let bw = SCENE_BALL_WEIGHT / (n_ab as f32).sqrt();
        for bt in self.ball_targets.iter().filter(|b| b.active_in_res) {
            let bs = r.ball.get(bt.target.idx)?;
            let dp = (bs.phys.pos - bt.target.pos) * BALL_RES_POS;
            if !push_huber6(out, dp, (bs.phys.vel - bt.target.vel) * BALL_RES_VEL, bw) {
                return None;
            }
            let be = ball_body_error(bs, &bt.target.body);
            w_err += be.is_finite().then_some(bw * be)?;
        }
        let n_ao = self
            .other_targets
            .iter()
            .filter(|o| o.include_in_res)
            .count()
            .max(1);
        let ow = if m.allow_bump.is_some() {
            SCENE_BUMP_RES_WEIGHT
        } else {
            SCENE_OTHER_RES_WEIGHT
        } / (n_ao as f32).sqrt();
        for (ot, cs) in self
            .other_targets
            .iter()
            .zip(&r.other_states)
            .filter(|(o, _)| o.include_in_res)
        {
            if !push_huber6(
                out,
                (cs.phys.pos - ot.pos) * 0.5,
                (cs.phys.vel - ot.vel) * 0.05,
                ow,
            ) {
                return None;
            }
            let oe = state_error(cs, &ot.car, 0.0);
            w_err += oe.is_finite().then_some(ow * 0.4 * oe)?;
        }
        w_err.is_finite().then_some(w_err)
    }

    fn eval_disc(&self, m: &WindowMeta, r: &SceneRollOut) -> Option<(f32, f32)> {
        if ground_transitions(m.start_gnd, &r.cars) != m.tr[0] {
            return None;
        }
        let (mut weighted_err, mut boost_sum) = (0.0f32, 0.0f32);
        for t in &self.targets {
            let s = r.cars.get(t.idx)?;
            if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
                return None;
            }
            if t.check_boost {
                boost_sum += (s.boost - t.car.boost).abs();
            }
            let e = state_error(s, &t.car, if t.check_boost { 2.6 } else { 0.0 });
            weighted_err += e.is_finite().then_some(t.weight * e)?;
        }
        weighted_err += sum_ball_err(&self.ball_targets, &r.ball)?;
        (weighted_err.is_finite() && boost_sum.is_finite()).then_some((weighted_err, boost_sum))
    }

    fn refresh_errs(&mut self) -> (f32, f32) {
        let b_sum = self
            .ball_targets
            .iter_mut()
            .map(|bt| {
                let bs = &self.base_roll.ball[bt.target.idx];
                let ((bp, bv, ba), be) = (
                    ball_pos_vel_ang_err(bs, &bt.target.body),
                    ball_body_error(bs, &bt.target.body),
                );
                (
                    bt.base_pos_err,
                    bt.base_vel_err,
                    bt.base_ang_err,
                    bt.base_err,
                ) = (bp, bv, ba, be);
                be
            })
            .sum();
        let o_sum = self
            .other_targets
            .iter_mut()
            .zip(&self.base_roll.other_states)
            .map(|(ot, &bs)| {
                let (err, fl) = (state_error(&bs, &ot.car, 0.0), flags(&bs));
                (ot.base_state, ot.base_err, ot.base_flags) = (bs, err, fl);
                err
            })
            .sum();
        (b_sum, o_sum)
    }
}

#[inline]
fn axis_crossed_clamp(old: f32, new: f32, lim: f32) -> bool {
    (old.abs() >= lim - 1e-6) != (new.abs() >= lim - 1e-6)
}

impl SceneBallTarget {
    fn from_roll(idx: usize, body: Body, bs: &BallState, in_b: bool, active: bool) -> Self {
        let (bp, bv, ba) = ball_pos_vel_ang_err(bs, &body);
        Self {
            target: BallTarget {
                idx,
                pos: Vec3A::from(body.position),
                vel: Vec3A::from(body.velocity),
                body,
            },
            base_pos_err: bp,
            base_vel_err: bv,
            base_ang_err: ba,
            base_err: ball_body_error(bs, &body),
            in_b_ball: in_b,
            active_in_res: active,
        }
    }
}

fn cars_closer(frames: &[Frame], p1: usize, p2: usize, lo: usize, hi: usize) -> bool {
    (lo..=hi).any(|r| {
        car_at(frames, r, p1)
            .zip(car_at(frames, r, p2))
            .is_some_and(|(c1, c2)| {
                (Vec3A::from(c1.body.position) - Vec3A::from(c2.body.position)).length()
                    < BUMP_CAR_DIST
            })
    })
}

fn solve_weighted_gn(
    jac: &[f32],
    res: &[f32],
    ps: &[Param],
    u: &[f32; MAX_DIM],
    [w0_sq, wb_sq, wo_sq, lambda]: [f64; 4],
    [r0_end, ball_lo, ball_hi, other_hi]: [usize; 4],
) -> Option<[f64; MAX_DIM]> {
    let (dim, res_dim) = (ps.len(), res.len());
    let wk = |k: usize| {
        if k < r0_end {
            w0_sq
        } else if k >= ball_lo && k < ball_hi {
            wb_sq
        } else if k >= ball_hi && k < other_hi {
            wo_sq
        } else {
            1.0
        }
    };
    let (mut h, mut g) = ([[0.0f64; MAX_DIM]; MAX_DIM], [0.0f64; MAX_DIM]);
    for r_i in 0..dim {
        let (pw2, col_i) = (
            f64::from(ps[r_i].prior_w).powi(2),
            &jac[r_i * res_dim..(r_i + 1) * res_dim],
        );
        let mut gi = pw2 * f64::from(u[r_i]);
        (0..res_dim).for_each(|k| gi += wk(k) * f64::from(col_i[k]) * f64::from(res[k]));
        g[r_i] = -gi;
        for c_j in r_i..dim {
            let col_j = &jac[c_j * res_dim..(c_j + 1) * res_dim];
            let mut hij = if r_i == c_j { pw2 + lambda } else { 0.0 };
            (0..res_dim).for_each(|k| hij += wk(k) * f64::from(col_i[k]) * f64::from(col_j[k]));
            (h[r_i][c_j], h[c_j][r_i]) = (hij, hij);
        }
    }
    let delta = solve_small(h, g, dim)?;
    let step_sq: f64 = delta[..dim].iter().map(|x| x * x).sum();
    (step_sq.is_finite() && step_sq >= 1e-6).then_some(delta)
}

impl SceneBase {
    fn fill_targets(&mut self, fr: &[Frame], m: &WindowMeta, wu: &[usize], chk_b: bool) {
        let w_norm = UPDATE_WEIGHTS[..wu.len()]
            .iter()
            .map(|w| w * w)
            .sum::<f32>()
            .sqrt()
            .max(1e-6);
        self.targets.clear();
        for (k, &tk) in wu.iter().enumerate() {
            let (st, tc) = (
                &self.base_roll.cars[tk - m.a - 1],
                *car_at(fr, tk, m.p).expect("el"),
            );
            self.targets.push(WindowTarget {
                idx: tk - m.a - 1,
                car: tc,
                pos: Vec3A::from(tc.body.position),
                vel: Vec3A::from(tc.body.velocity),
                rot: rot_mat(&tc),
                ang: Vec3A::from(tc.body.angular_velocity),
                flags: car_flags(&tc),
                base_boost: st.boost,
                weight: UPDATE_WEIGHTS[k] / w_norm,
                check_boost: chk_b
                    && no_boost_pickup(fr, m.p, m.a, tk)
                    && (st.boost - tc.boost).abs() < 4.0,
            });
        }
    }

    fn collect_others(
        &mut self,
        fr: &[Frame],
        (p, a, em): (usize, usize, usize),
        snap: &SceneSnap,
        samples: &mut Vec<OtherSample>,
    ) {
        samples.clear();
        self.other_targets.clear();
        for r in a + 1..=em {
            for pl in (0..snap.cars.len()).filter(|&pl| pl != p && snap.is_active(pl)) {
                if fr[r].updates.car_updated.get(pl) == Some(&Some(true))
                    && let Some(&oc) = car_at(fr, r, pl)
                {
                    let idx = r - a - 1;
                    samples.push(OtherSample { player: pl, idx });
                    self.other_targets.push(OtherTarget {
                        player: pl,
                        idx,
                        car: oc,
                        pos: Vec3A::from(oc.body.position),
                        vel: Vec3A::from(oc.body.velocity),
                        base_state: CarState::DEFAULT,
                        base_err: 0.0,
                        base_flags: car_flags(&oc),
                        in_b_other: false,
                        include_in_res: false,
                    });
                }
            }
        }
    }

    fn mark_others(
        &mut self,
        fr: &[Frame],
        sp: [usize; 4],
        pl: usize,
        bump: bool,
    ) -> Option<(usize, usize)> {
        let [p, a, _, end] = sp;
        let allow_bump = bump.then(|| detect_bump(fr, sp, pl)).flatten();
        let close_o = min_other_car_dist(fr, p, a, end) < SCENE_CAR_DIST;
        for (ot, &s) in self
            .other_targets
            .iter_mut()
            .zip(&self.base_roll.other_states)
        {
            let be = state_error(&s, &ot.car, 0.0);
            let is_bp = allow_bump.is_some_and(|(bp, _)| ot.player == bp);
            ot.in_b_other = allow_bump.is_some_and(|(bp, br)| ot.player == bp && a + ot.idx < br);
            ot.include_in_res = be < 120.0 && (is_bp || (close_o && be > 1.0));
        }
        allow_bump
    }

    fn collect_balls(&mut self, fr: &[Frame], sp: [usize; 4], rec: bool) -> (Option<usize>, bool) {
        let [p, a, b, end] = sp;
        let b_ball = (b..=end).find(|&r| fr[r].updates.ball_ticks_since_update == Some(0));
        let in_touch = b_ball.filter(|&bb| {
            rec && ball_same_ok(fr, a, bb.min(b), &self.base_roll.ball)
                && !other_ball_contact(fr, p, a, bb)
        });
        let ft_row = (a..=end).find(|&r| {
            fr[r]
                .game
                .ball_contacts
                .iter()
                .any(|c| c.player.is_some_and(|q| usize::from(q) == p))
                || min_ball_dist(fr, p, r, r) < SCENE_BALL_INT0_DIST
        });
        self.ball_targets.clear();
        if ft_row.is_none() && min_ball_dist(fr, p, a, end) >= BALL_GUARD_DIST {
            return (in_touch, false);
        }
        for r in (a + 1..=end).filter(|&r| fr[r].updates.ball_ticks_since_update == Some(0)) {
            let idx = r - a - 1;
            let bt = SceneBallTarget::from_roll(
                idx,
                fr[r].state.ball.body,
                &self.base_roll.ball[idx],
                b_ball.is_some_and(|bb| r <= bb),
                ft_row.is_some_and(|ft| r >= ft) && self.ball_targets.len() < 6,
            );
            if [
                bt.base_err,
                bt.base_pos_err,
                bt.base_vel_err,
                bt.base_ang_err,
            ]
            .into_iter()
            .all(f32::is_finite)
            {
                self.ball_targets.push(bt);
            }
        }
        (in_touch, true)
    }
}

fn detect_bump(fr: &[Frame], [p, a, b, end]: [usize; 4], pl: usize) -> Option<(usize, usize)> {
    let o = (0..pl)
        .filter(|&q| q != p && cars_closer(fr, p, q, a, b))
        .try_fold(None, |acc, q| acc.is_none().then_some(Some(q)))??;
    let bo = (b..=end).find(|&r| fr[r].updates.car_updated.get(o) == Some(&Some(true)))?;
    let third = (0..pl).any(|q| q != p && q != o && cars_closer(fr, o, q, a, bo));
    (!third && !has_own_ball_contact(fr, o, a, bo) && !span_has_wall(fr, o, a, bo))
        .then_some((o, bo))
}

fn roll_checked_exact(
    ar: &mut SceneArena,
    fr: &[Frame],
    sp: (usize, usize, usize),
    p: usize,
    t: &[Controls],
    out: &mut ExactSpanRoll,
) -> bool {
    roll_exact_span_into(ar, fr, sp, p, t, None, out).is_some()
        && (0..sp.1 - sp.0 - 1).all(|k| {
            car_at(fr, sp.0 + k + 1, p).is_some_and(|r| exact_same_row_ok(&out.car_p_0[k], r))
        })
}

fn base_roll_interval_ok(
    ar: &mut SceneArena,
    fr: &[Frame],
    (a, b, p): (usize, usize, usize),
    t: &[Controls],
    bc: &[CarState],
    orig_ex: &mut ExactSpanRoll,
) -> bool {
    if interval_same_ok(fr, p, b, bc) {
        return true;
    }
    let l0 = b - a;
    let pr_ok = l0 >= 2
        && car_at(fr, b - 1, p).is_some_and(|pr| {
            let sp = &bc[l0 - 2];
            let dp = (sp.phys.pos - Vec3A::from(pr.body.position)).length();
            let dv = (sp.phys.vel - Vec3A::from(pr.body.velocity)).length();
            dp.is_finite() && dv.is_finite() && dp < 2.5 && dv < 35.0 && flags(sp) == car_flags(pr)
        });
    pr_ok && roll_checked_exact(ar, fr, (a, b, b), p, t, orig_ex)
}

fn check_other_prop(
    ar: &mut SceneArena,
    fr: &[Frame],
    a: usize,
    (oe, ce): (Option<(usize, usize)>, usize),
    (orig_ex, new_ex): (&ExactSpanRoll, &ExactSpanRoll),
    sc: &mut Vec<CarState>,
) -> Option<Option<(usize, usize, bool)>> {
    let ns = new_ex.balls.len();
    let Some((o, bo)) = oe
        .filter(|&(o, _)| (0..ns).any(|s| !car_untouched_ok(new_ex.car(s, o), orig_ex.car(s, o))))
    else {
        return Some(None);
    };
    let o_len = bo - a;
    let ok_mid = (o_len..ns).all(|s| car_untouched_ok(new_ex.car(s, o), orig_ex.car(s, o)))
        && (a + 1..bo).all(|r| {
            fr[r].updates.car_updated.get(o) == Some(&Some(true))
                || car_at(fr, r, o)
                    .is_some_and(|row| exact_same_row_ok(orig_ex.car(r - a - 1, o), row))
        })
        && (0..o_len).all(|s| {
            (new_ex.car(s, o).boost - orig_ex.car(s, o).boost).abs() <= PARETO_BOOST_STRICT
        });
    let start_o = ok_mid.then(|| car_at(fr, a, o)).flatten()?;
    sc.clear();
    sc.extend((0..o_len).map(|s| *new_ex.car(s, o)));
    let ok = ground_transitions(start_o.internals.is_on_ground, sc)
        == orig_rows_transitions(fr, o, a, bo)
        && (a + 1..=bo).all(|r| {
            fr[r].updates.car_updated.get(o) != Some(&Some(true))
                || car_at(fr, r, o).is_some_and(|to| {
                    let (s, no) = (r - a - 1, new_ex.car(r - a - 1, o));
                    flags(no) == car_flags(to)
                        && flip_dir_ok(no, to)
                        && pareto_end0_ok(no, orig_ex.car(s, o), to, true, false)
                })
        });
    if !ok {
        return None;
    }
    let w = ce == bo && ar.post_boundary_internals_ok(fr, bo, o, new_ex.car(o_len - 1, o));
    Some(Some((o, bo, w)))
}

fn check_ball_prop(
    fr: &[Frame],
    a: usize,
    be: Option<usize>,
    (oe, ne): (&ExactSpanRoll, &ExactSpanRoll),
) -> Option<Option<usize>> {
    if ne
        .balls
        .iter()
        .zip(&oe.balls)
        .all(|(nb, ob)| ball_untouched_ok(nb, ob))
    {
        return Some(None);
    }
    let bb = be?;
    let ok = (bb - a..ne.balls.len()).all(|s| ball_untouched_ok(&ne.balls[s], &oe.balls[s]))
        && (a + 1..=bb).all(|r| {
            let (idx, b) = (r - a - 1, fr[r].state.ball.body);
            let bt = SceneBallTarget::from_roll(idx, b, &oe.balls[idx], true, true);
            fr[r].updates.ball_ticks_since_update != Some(0) || ball_pareto_ok(&ne.balls[idx], &bt)
        });
    ok.then_some(Some(bb))
}

fn measure_valid_window(
    fr: &[Frame],
    upd: &[usize],
    [i, p, w_max]: [usize; 3],
    bc: &[CarState],
    (start_gnd, rec_touch, end_max): (bool, bool, usize),
) -> Option<(usize, usize, usize, [f32; 4], f32)> {
    let ((a, b), mut w_valid) = ((upd[i], upd[i + 1]), 0usize);
    let [mut mp, mut mv1, mut mv, mut mr, mut ma, mut mb] = [0.0f32; 6];
    for k in 1..=w_max {
        let (tk, Some(tc)) = (upd[i + k], car_at(fr, upd[i + k], p)) else {
            break;
        };
        let (idx, st) = (tk - a - 1, &bc[tk - a - 1]);
        let pe = (st.phys.pos - Vec3A::from(tc.body.position)).length();
        let tr = ground_transitions(start_gnd, &bc[..=idx]);
        if flags(st) != car_flags(tc)
            || !flip_dir_ok(st, tc)
            || !pe.is_finite()
            || pe > SCENE_MAX_WINDOW_POS_ERR
            || tr != orig_rows_transitions(fr, p, a, tk)
        {
            break;
        }
        w_valid = k;
        let (cpe, ve, re, ae) = comp_errors(st, tc);
        (mp, mr, ma) = (mp.max(cpe), mr.max(re), ma.max(ae));
        *(if k == 1 { &mut mv1 } else { &mut mv }) = (if k == 1 { mv1 } else { mv }).max(ve);
        if no_boost_pickup(fr, p, a, tk) && (st.boost - tc.boost).abs() < 4.0 {
            mb = mb.max((st.boost - tc.boost).abs());
        }
    }
    let (mv, end) = match w_valid {
        1 if rec_touch => (mv1, (b + TOUCH_TAIL_TICKS).min(end_max)),
        2.. => (mv, upd[i + w_valid]),
        _ => return None,
    };
    (end > b || w_valid >= 2).then_some((w_valid, end, end - a, [mp, mv, mr, ma], mb))
}

fn scene_window_worthy_and_edges(
    (pass2, rec_touch): (bool, bool),
    [mp, mv, mr, ma]: [f32; 4],
    mb: f32,
    (tape0, prev_ctrl, target_ctrl, total): (&[Controls], Option<Controls>, Controls, usize),
    bts: &[SceneBallTarget],
) -> Option<(bool, [bool; 3])> {
    let l0 = tape0.len();
    let max_b = bts
        .iter()
        .filter(|b| b.active_in_res)
        .map(|b| b.base_err)
        .fold(0.0f32, f32::max);
    let bw = max_b
        > if rec_touch {
            0.35
        } else {
            SCENE_NON_TOUCH_BALL_WORTHY
        };
    let worthy = if pass2 {
        mp >= SCENE_PASS2_POS_UU || max_b >= SCENE_PASS2_BALL_ERR
    } else if rec_touch {
        bw || mp >= SKIP_POS_UU
            || mv >= SKIP_VEL_TAIL_UUS
            || mr >= SKIP_ROT_RAD
            || ma >= SKIP_ANG_RADS
    } else {
        bw || mp >= SCENE_NON_TOUCH_POS_UU
            || mv >= SCENE_NON_TOUCH_VEL_TAIL_UUS
            || mr >= SCENE_NON_TOUCH_ROT_RAD
    };
    if !worthy {
        return None;
    }
    let edge_in = |get: fn(&Controls) -> bool| {
        (1..l0).any(|k| get(&tape0[k]) != get(&tape0[k - 1]))
            || prev_ctrl.is_some_and(|c| get(&c) != get(&tape0[0]))
            || get(&target_ctrl) != get(&tape0[l0 - 1])
    };
    let disc = !pass2
        && total <= SCENE_MAX_TICKS
        && (rec_touch
            || mp >= SCENE_DISC_POS_UU
            || mv >= SCENE_DISC_VEL_TAIL_UUS
            || mb >= SCENE_DISC_BOOST_ERR);
    let edges = if disc {
        [
            edge_in(|c| c.boost),
            edge_in(|c| c.handbrake),
            edge_in(|c| c.jump),
        ]
    } else {
        [false; 3]
    };
    Some((bw, edges))
}

#[derive(Default)]
struct SceneState {
    ev: SceneBase,
    w: SceneWork,
}

#[derive(Default)]
struct SceneWork {
    eligible: Vec<bool>,
    full_tape: Vec<Controls>,
    snap: SceneSnap,
    other_samples: Vec<OtherSample>,
    gnd_mask: Vec<bool>,
    jump_edge_mask: Vec<bool>,
    trial_roll: SceneRollOut,
    orig_other_end0: Vec<CarState>,
    probe_other_end0: Vec<CarState>,
    cur_tape: Vec<Controls>,
    cand_tape: Vec<Controls>,
    seed_tape: Vec<Controls>,
    cur_rolled_p: Vec<CarState>,
    probe_tape: Vec<Controls>,
    cont_tape_buf: Vec<Controls>,
    cont_rolled0_buf: Vec<CarState>,
    cont_other0_buf: Vec<CarState>,
    jac_buf: Vec<f32>,
    res_buf: Vec<f32>,
    probe_base_res: Vec<f32>,
    trial_res: Vec<f32>,
    orig_exact: ExactSpanRoll,
    new_exact: ExactSpanRoll,
}

impl SceneWork {
    fn record_cont_best(&mut self, l0: usize, use_cur: bool) -> BallState {
        copy_slice(
            &mut self.cont_tape_buf,
            if use_cur {
                &self.cur_tape
            } else {
                &self.cand_tape
            },
        );
        copy_slice(&mut self.cont_rolled0_buf, &self.trial_roll.cars[..l0]);
        copy_slice(&mut self.cont_other0_buf, &self.trial_roll.other_end0);
        self.trial_roll.ball[l0 - 1]
    }

    fn prep_stage2(
        &mut self,
        m: &WindowMeta,
        wu: &[usize],
        bc: &[CarState],
    ) -> Option<(Vec<Param>, bool, usize, f32)> {
        let (l0, total, pj) = (m.l0, m.total, m.prev_ctrl.is_some_and(|c| c.jump));
        let l1 = if wu.len() >= 2 { wu[1] - m.a } else { total };
        let (eg, tb, bw) = (
            m.base_end0.is_on_ground(),
            m.rec_touch || m.allow_bump.is_some(),
            m.ball_worthy,
        );
        let ([mp, mv, mr, ma], ft) = (m.errs, &self.full_tape[..total]);
        self.gnd_mask.clear();
        self.jump_edge_mask.clear();
        self.gnd_mask.extend((0..total).map(|k| {
            if k == 0 {
                m.start_gnd
            } else {
                bc[k - 1].is_on_ground()
            }
        }));
        self.jump_edge_mask
            .extend((0..total).map(|k| ft[k].jump && !if k == 0 { pj } else { ft[k - 1].jump }));
        let stq = m.start_car.internals.flip_relative_torque[1];
        let cs = if m.start_car.internals.is_flipping && stq.abs() > 0.01 {
            stq.signum()
        } else {
            bc[..l0]
                .iter()
                .find(|s| s.is_flipping && s.flip_rel_torque.y.abs() > 0.01)
                .map_or(0.0, |s| s.flip_rel_torque.y.signum())
        };
        let want_rot = ft.iter().any(|c| c.boost)
            || self.gnd_mask.iter().any(|&g| g)
            || bw
            || mr >= 0.25_f32.to_radians()
            || ma >= 0.08;
        let (want_thr, high_err) = (
            mp >= 0.20 || mv >= 4.0 || bw,
            mp >= HIGH_ERR_POS || mr >= HIGH_ERR_ROT_RAD || bw,
        );
        let lm_iters = if !tb {
            1 + usize::from(mp >= SCENE_NON_TOUCH_TWO_ITER_POS_UU)
        } else {
            2 + usize::from(mp >= THREE_ITER_POS || mr >= THREE_ITER_ROT_RAD || bw)
        };
        let (ps, int0) = build_params(
            l0,
            l1,
            total,
            ft,
            &self.gnd_mask,
            &self.jump_edge_mask,
            eg,
            cs,
            want_rot,
            want_thr,
            high_err,
        );
        (int0 > 0 && !ps.is_empty()).then_some((ps, high_err, lm_iters, cs))
    }

    fn apply_cand(&mut self, ps: &[Param], u: &[f32; MAX_DIM]) {
        apply_params_into(
            &self.seed_tape,
            ps,
            u,
            &self.gnd_mask,
            &self.jump_edge_mask,
            &mut self.cand_tape,
        );
    }

    fn broyden(
        &mut self,
        ps: &[Param],
        (u_old, u_new): (&[f32; MAX_DIM], &[f32; MAX_DIM]),
        red: f64,
        (zmask, any_cap): (u8, bool),
        res_dim: usize,
        p: usize,
    ) -> (bool, bool) {
        let (dim, mut s) = (ps.len(), [0.0f32; MAX_DIM]);
        (0..dim).for_each(|j| s[j] = u_new[j] - u_old[j]);
        let pred = lm_predicted_reduction_sq_f64(
            &self.jac_buf[..dim * res_dim],
            dim,
            res_dim,
            |j| ps[j].prior_w,
            u_old,
            &s,
            &self.res_buf,
        );
        let crossed = self.cur_tape.iter().zip(&self.probe_tape).any(|(co, cn)| {
            [co.steer, co.throttle, co.pitch, co.yaw, co.roll]
                .into_iter()
                .zip([cn.steer, cn.throttle, cn.pitch, cn.yaw, cn.roll])
                .any(|(a, b)| axis_crossed_clamp(a, b, 1.0))
                || (any_cap && axis_crossed_clamp(co.roll, cn.roll, 0.28))
        });
        if !(pred.is_finite() && pred > 1e-9 && red / pred > 0.25) || crossed {
            return (false, false);
        }
        let mut mask = zmask;
        let diff_j = |j: usize| u_new[j].to_bits() != u_old[j].to_bits();
        for j in 0..dim {
            if !diff_j(j) || mask & (1 << j) != 0 {
                continue;
            }
            let mut us = *u_old;
            us[j] = u_new[j];
            self.apply_cand(ps, &us);
            if tapes_bits_eq(&self.cur_tape, &self.cand_tape) {
                mask |= 1u8 << j;
            }
        }
        if (0..dim).any(|j| diff_j(j) && mask & (1u8 << j) != 0) {
            let mut um = *u_new;
            (0..dim)
                .filter(|&j| (mask & (1u8 << j)) != 0)
                .for_each(|j| um[j] = u_old[j]);
            self.apply_cand(ps, &um);
            if !probe_has_zero_physics_effect(
                &self.snap.cars[p].0,
                &self.trial_roll.cars,
                &self.probe_tape,
                &self.cand_tape,
                0,
                self.probe_tape.len(),
            ) {
                return (false, false);
            }
        }
        let ok = broyden_rank1_flat_f64(
            &mut self.jac_buf[..dim * res_dim],
            dim,
            res_dim,
            MAX_DIM,
            &s[..dim],
            mask,
            &self.res_buf,
            &self.trial_res,
        );
        (ok, ok)
    }
}

struct PassContext<'a> {
    pass2: bool,
    pass2_traj_car_edited: &'a [Vec<bool>],
    scene_car_edited: &'a mut [Vec<bool>],
    scene_ball_edited: &'a mut [bool],
    pass2_any_edited: &'a mut [bool],
}

fn any_ed(s: &[bool], lo: usize, hi: usize) -> bool {
    lo <= hi && s[lo..=hi].iter().any(|&e| e)
}

struct WindowMeta {
    p: usize,
    a: usize,
    b: usize,
    l0: usize,
    total: usize,
    start_car: Car,
    target_b: Car,
    start_gnd: bool,
    strict_wall_gnd: bool,
    tr: [(usize, usize); 2],
    rec_touch: bool,
    in_touch_b_ball: Option<usize>,
    has_ball_int: bool,
    allow_bump: Option<(usize, usize)>,
    base_ball_sum: f32,
    base_other_sum: f32,
    orig_end0: CarState,
    base_end0: CarState,
    orig_ball_end0: BallState,
    errs: [f32; 4],
    ball_worthy: bool,
    prev_ctrl: Option<Controls>,
    disc_edges: [bool; 3],
    boost_changed: bool,
    disc_edited: bool,
}

impl WindowMeta {
    #[inline]
    fn roll_cfg<'a>(&self, other_samples: &'a [OtherSample]) -> SceneRollSpec<'a> {
        SceneRollSpec::with_samples(self.p, self.total, self.l0, other_samples)
    }

    fn l0_disc_ok(&self, frames: &[Frame], c0: &[CarState], check_wall: bool) -> bool {
        let wall = check_wall && self.strict_wall_gnd;
        ground_transitions(self.start_gnd, c0) == self.tr[1]
            && (!wall || ground_seq_matches(frames, self.p, self.a, c0))
    }

    fn l0_reject(
        &self,
        fr: &[Frame],
        (c0, b0, o0): (&[CarState], &BallState, &[CarState]),
        (be0, br): (&CarState, &SceneRollOut),
        (cb, st, cw): (bool, bool, bool),
    ) -> Option<u8> {
        if !pareto_end0_ok(&c0[self.l0 - 1], be0, &self.target_b, cb, st) {
            Some(0)
        } else if !o0_ok(self.p, self.allow_bump, o0, &br.other_end0) {
            Some(2)
        } else if self.in_touch_b_ball.is_none() && !ball_untouched_ok(b0, &br.ball[self.l0 - 1]) {
            Some(1)
        } else {
            (!self.l0_disc_ok(fr, c0, cw)).then_some(3)
        }
    }

    fn write_commit(
        &self,
        fr: &mut [Frame],
        ft: &[Controls],
        nx: &ExactSpanRoll,
        (wb, b_chg): (bool, bool),
        other_prop: Option<(usize, usize, bool)>,
        ball_prop: Option<usize>,
    ) {
        for (step, &controls) in ft.iter().take(self.b - self.a).enumerate() {
            if let Some(Some(c)) = fr[self.a + step].state.cars.get_mut(self.p) {
                c.controls = controls;
            }
            if let Some(Some(c)) = fr[self.a + step + 1].state.cars.get_mut(self.p) {
                c.previous_controls = controls;
            }
        }
        write_interval_rows(
            fr,
            self.p,
            self.a,
            self.b,
            &nx.car_p_0,
            &self.target_b,
            wb,
            b_chg,
        );
        if let Some((o, bo, write_bo)) = other_prop {
            for r in self.a + 1..=bo {
                let nc = crate::convert::car(nx.car(r - self.a - 1, o));
                let upd = fr[r].updates.car_updated.get(o) == Some(&Some(true));
                if let Some(Some(car)) = fr[r].state.cars.get_mut(o) {
                    if r == bo && write_bo {
                        car.internals = nc.internals;
                    } else if r != bo && !upd {
                        (car.internals, car.body) = (nc.internals, nc.body);
                    }
                }
            }
        }
        if let Some(bb) = ball_prop {
            for r in self.a + 1..bb {
                if fr[r].updates.ball_ticks_since_update == Some(0) {
                    continue;
                }
                fr[r].state.ball.body = crate::convert::body(&nx.balls[r - self.a - 1].phys);
            }
        }
    }
}

struct LmRun<'a> {
    ev: &'a SceneBase,
    w: &'a mut SceneWork,
    arena: &'a mut SceneArena,
    frames: &'a [Frame],
    m: &'a WindowMeta,
    cfg: SceneRollSpec<'a>,
}

impl LmRun<'_> {
    fn eval_lm(&mut self, cand: bool, guard: bool, wall: bool) -> Result<Option<f32>, u8> {
        let (ev, w, m) = (self.ev, &mut *self.w, self.m);
        let (mut rej, fl) = (None, (false, true, wall));
        let tp = if cand { &w.cand_tape } else { &w.probe_tape };
        if !self.arena.roll_cached_guarded::<false, _>(
            &w.snap,
            &self.cfg,
            tp,
            &mut w.trial_roll,
            guard,
            |c, b, o| {
                rej = m.l0_reject(self.frames, (c, b, o), (&m.orig_end0, &ev.base_roll), fl);
                rej.is_none()
            },
        ) {
            return Err(rej.unwrap_or(3));
        }
        let tr = &w.trial_roll;
        if !guard
            && let Some(r) = m.l0_reject(
                self.frames,
                (&tr.cars[..m.l0], &tr.ball[m.l0 - 1], &tr.other_end0),
                (&m.orig_end0, &ev.base_roll),
                fl,
            )
        {
            return Err(r);
        }
        match ev.check_guards(m, tr) {
            GuardVerdict::BallFail => Err(1),
            GuardVerdict::OtherFail => Err(2),
            GuardVerdict::Pass => Ok(ev.eval_cont(m, tr, &mut w.trial_res)),
        }
    }

    fn halfspaces(&mut self, cancel_sign: f32, best: &mut (Option<BallState>, f32, f32)) {
        let (m, [mp, mv, _, _], t0) = (self.m, self.m.errs, &self.w.full_tape[..self.m.l0]);
        let gnd_seed = if self.w.gnd_mask[..m.l0].iter().all(|&g| g)
            && !t0.iter().all(|c| c.boost)
            && (mp >= 0.45 || mv >= 10.0 || m.ball_worthy)
        {
            let vf = Vec3A::from(m.start_car.body.velocity).dot(rot_mat(&m.start_car).x_axis);
            let dvf = (self.ev.targets[0].vel - m.base_end0.phys.vel)
                .dot(m.base_end0.phys.rot_mat.x_axis);
            let rev =
                dvf < -35.0 && (vf > 120.0 || (vf < -120.0 && t0.iter().any(|c| c.throttle > 0.0)));
            let fwd =
                dvf > 35.0 && (vf < -120.0 || (vf > 120.0 && t0.iter().any(|c| c.throttle < 0.0)));
            rev.then_some((-1.0_f32, true))
                .or_else(|| fwd.then_some((1.0, true)))
        } else {
            (self.w.gnd_mask[..m.l0].iter().all(|&g| !g) && cancel_sign != 0.0)
                .then_some((cancel_sign, false))
        };
        let Some((seed_val, is_gnd)) = gnd_seed else {
            return;
        };
        for val in [seed_val, 0.0] {
            copy_slice(&mut self.w.cand_tape, &self.w.full_tape[..m.total]);
            let mut chg = is_gnd;
            for (k, r) in self.w.cand_tape[..m.l0].iter_mut().enumerate() {
                if is_gnd {
                    r.throttle = val;
                } else if !self.w.jump_edge_mask[k] && (r.pitch - val).abs() > 0.05 {
                    (r.pitch, chg) = (val, true);
                }
            }
            if chg && let Ok(Some(err)) = self.eval_lm(true, false, is_gnd) {
                let l_sq: f32 = self.w.trial_res.iter().map(|x| x * x).sum();
                if err < best.1 - 0.15 && l_sq < best.2 * 0.90 {
                    (best.1, best.2) = (err, l_sq);
                    std::mem::swap(&mut self.w.res_buf, &mut self.w.trial_res);
                    copy_slice(&mut self.w.seed_tape, &self.w.cand_tape);
                    copy_slice(&mut self.w.cur_rolled_p, &self.w.trial_roll.cars);
                    best.0 = Some(self.w.record_cont_best(m.l0, false));
                }
            }
        }
    }

    fn jacobian(&mut self, ps: &[Param], u: &[f32; MAX_DIM], res_dim: usize) -> u8 {
        let ((ev, w, m), dim) = ((self.ev, &mut *self.w, self.m), ps.len());
        self.arena.sync_exact_cache(&w.snap, &self.cfg, &w.cur_tape);
        let (mut mode, mut pb0, mut zm) = (if dim >= 2 { 0u8 } else { 2 }, BallState::default(), 0);
        w.jac_buf.resize(dim * res_dim, 0.0);
        for (j, pr) in ps.iter().enumerate() {
            let (fs, mut found) = (pr.first_fd_sign * FD_STEP, false);
            for step in [fs, -fs] {
                let mut up = *u;
                up[j] += step;
                apply_params_into(
                    &w.seed_tape,
                    ps,
                    &up,
                    &w.gnd_mask,
                    &w.jump_edge_mask,
                    &mut w.probe_tape,
                );
                if tapes_bits_eq(&w.probe_tape, &w.cur_tape) {
                    continue;
                }
                if probe_has_zero_physics_effect(
                    &w.snap.cars[m.p].0,
                    &w.cur_rolled_p,
                    &w.cur_tape,
                    &w.probe_tape,
                    pr.lo,
                    pr.hi,
                ) {
                    break;
                }
                if mode == 0 {
                    mode = 2;
                    if j + 1 < dim {
                        let lo = ps[j..]
                            .iter()
                            .map(|pm| pm.lo)
                            .min()
                            .unwrap_or(0)
                            .min(m.total);
                        let hi = ps[j..]
                            .iter()
                            .map(|pm| pm.hi)
                            .max()
                            .unwrap_or(0)
                            .min(m.total);
                        self.arena
                            .build_probe_cache(&w.snap, lo, hi, self.cfg.other_samples);
                        let po = &self.arena.probe_cache.out;
                        if po.ball.len() >= m.l0
                            && po.other_end0.len() == self.arena.players
                            && ev.eval_cont(m, po, &mut w.probe_base_res).is_some()
                            && w.probe_base_res.len() == res_dim
                        {
                            pb0 = po.ball[m.l0 - 1];
                            copy_slice(&mut w.probe_other_end0, &po.other_end0);
                            mode = 1;
                        }
                    }
                }
                let (ro, rb, fdb): (&[CarState], &BallState, &[f32]) = if mode == 1 {
                    (&w.probe_other_end0, &pb0, &w.probe_base_res)
                } else {
                    (
                        &ev.base_roll.other_end0,
                        &ev.base_roll.ball[m.l0 - 1],
                        &w.res_buf,
                    )
                };
                if self.arena.roll_cached_mode(
                    (mode == 1, true),
                    &w.snap,
                    &self.cfg,
                    &w.probe_tape,
                    &mut w.trial_roll,
                    |_, b0, o0| {
                        o0_ok(m.p, m.allow_bump, o0, ro)
                            && (m.in_touch_b_ball.is_some() || ball_untouched_ok(b0, rb))
                    },
                ) && ev.eval_cont(m, &w.trial_roll, &mut w.trial_res).is_some()
                {
                    let (col, inv, mut sq) = (
                        &mut w.jac_buf[j * res_dim..(j + 1) * res_dim],
                        1.0 / step,
                        0.0f32,
                    );
                    for (ck, (&tr, &fb)) in col.iter_mut().zip(w.trial_res.iter().zip(fdb)) {
                        *ck = (tr - fb) * inv;
                        sq += *ck * *ck;
                    }
                    if sq <= 1e-12 {
                        zm |= 1u8 << j;
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                w.jac_buf[j * res_dim..(j + 1) * res_dim].fill(0.0);
                zm |= 1u8 << j;
            }
        }
        zm
    }

    fn run(
        &mut self,
        ps: &[Param],
        high_err: bool,
        is_tb: bool,
        iters: usize,
        best: &mut (Option<BallState>, f32, f32),
    ) -> f32 {
        let (m, dim, res_dim) = (self.m, ps.len(), self.w.res_buf.len());
        let mut u = [0.0f32; MAX_DIM];
        let loss_of = |u: &[f32; MAX_DIM], r: &[f32]| -> f32 {
            r.iter().map(|x| x * x).sum::<f32>()
                + ps.iter()
                    .enumerate()
                    .map(|(j, pr)| pr.prior_w * pr.prior_w * u[j] * u[j])
                    .sum::<f32>()
        };
        let (mut cur_loss, mut lam) = (loss_of(&u, &self.w.res_buf), 1.0f64);
        let (mut best_loss, mut w0_s, mut wb_s, mut wo_s) = (cur_loss, 1.0, 1.0, 1.0);
        copy_slice(&mut self.w.cur_tape, &self.w.seed_tape);
        let (mut jac_v, mut jac_b, mut b_ref, mut z_mask) = (false, false, 0usize, 0u8);
        let any_cap = ps.iter().any(|pr| pr.cap_roll_no_tag);
        let min_drop = if is_tb {
            0.10
        } else {
            SCENE_NON_TOUCH_ITER0_MIN_REL_DROP
        };
        let (ball_lo, n_ab) = (
            (12 * self.ev.targets.len()).min(res_dim),
            self.ev
                .ball_targets
                .iter()
                .filter(|b| b.active_in_res)
                .count(),
        );
        let bounds = [
            12usize.min(res_dim),
            ball_lo,
            (ball_lo + 6 * n_ab).min(res_dim),
            res_dim,
        ];
        for iter in 0..iters {
            if !jac_v {
                (z_mask, jac_v, jac_b) = (self.jacobian(ps, &u, res_dim), true, false);
            }
            let (mut accepted, prev_loss, max_proj) =
                (false, cur_loss, if high_err { 4 } else { 2 });
            for proj_try in 0..max_proj {
                let sc = [w0_s * w0_s, wb_s * wb_s, wo_s * wo_s, lam];
                let Some(delta) = solve_weighted_gn(
                    &self.w.jac_buf[..dim * res_dim],
                    &self.w.res_buf,
                    ps,
                    &u,
                    sc,
                    bounds,
                ) else {
                    break;
                };
                let (mut hit, last_p) = ([false; 3], proj_try + 1 >= max_proj || w0_s >= 15.0);
                let alphas: &[f32] = if high_err && last_p {
                    &[1.0, 0.5, 0.25]
                } else if !high_err && !last_p {
                    &[1.0]
                } else {
                    &[1.0, 0.5]
                };
                let (can_b, can_o) = (
                    bounds[2] > bounds[1] && wb_s < 8.0,
                    res_dim > bounds[2] && wo_s < 8.0,
                );
                for &alpha in alphas {
                    let mut u_new = u;
                    (0..dim)
                        .for_each(|j| u_new[j] = (u[j] + alpha * delta[j] as f32).clamp(-2.0, 2.0));
                    apply_params_into(
                        &self.w.seed_tape,
                        ps,
                        &u_new,
                        &self.w.gnd_mask,
                        &self.w.jump_edge_mask,
                        &mut self.w.probe_tape,
                    );
                    if tapes_bits_eq(&self.w.probe_tape, &self.w.cur_tape) {
                        break;
                    }
                    let new_err = match self.eval_lm(false, true, true) {
                        Ok(Some(e)) => e,
                        Ok(None) | Err(3) => continue,
                        Err(r) => {
                            hit[r as usize] = true;
                            if (r == 0 || (r == 1 && can_b) || (r == 2 && can_o)) && !last_p {
                                break;
                            }
                            continue;
                        }
                    };
                    let new_loss = loss_of(&u_new, &self.w.trial_res);
                    if new_loss.is_finite() && new_loss < cur_loss {
                        let red = f64::from(cur_loss) - f64::from(new_loss);
                        (jac_v, jac_b) = (false, false);
                        if iter + 1 < iters && red >= f64::from(min_drop) * f64::from(cur_loss) {
                            (jac_v, jac_b) = self.w.broyden(
                                ps,
                                (&u, &u_new),
                                red,
                                (z_mask, any_cap),
                                res_dim,
                                m.p,
                            );
                        }
                        (u, cur_loss, lam, accepted) =
                            (u_new, new_loss, (lam * 0.5).max(1e-3), true);
                        std::mem::swap(&mut self.w.res_buf, &mut self.w.trial_res);
                        std::mem::swap(&mut self.w.cur_tape, &mut self.w.probe_tape);
                        copy_slice(&mut self.w.cur_rolled_p, &self.w.trial_roll.cars);
                        if cur_loss < best_loss && new_err < best.1 {
                            best.0 = Some(self.w.record_cont_best(m.l0, true));
                            (best_loss, best.1) = (cur_loss, new_err);
                        }
                        break;
                    }
                }
                if accepted {
                    break;
                }
                match (hit[0] && w0_s < 15.0, hit[1] && can_b, hit[2] && can_o) {
                    (true, _, _) => {
                        w0_s = if high_err {
                            (w0_s * 4.0).min(16.0)
                        } else {
                            6.0
                        }
                    }
                    (_, true, _) => wb_s = (wb_s * 3.0).min(9.0),
                    (_, _, true) => wo_s = (wo_s * 3.0).min(9.0),
                    _ => break,
                }
            }
            if accepted {
                if iter + 1 < iters && prev_loss - cur_loss < min_drop * prev_loss {
                    break;
                }
            } else if is_tb && jac_b && b_ref < 1 {
                (jac_v, jac_b, b_ref) = (false, false, b_ref + 1);
            } else if is_tb && lam * 4.0 <= 1e4 {
                if jac_b {
                    (jac_v, jac_b) = (false, false);
                }
                lam *= 4.0;
            } else {
                break;
            }
        }
        best_loss
    }
}

impl SceneState {
    fn setup(
        &mut self,
        arena: &mut SceneArena,
        frames: &[Frame],
        pass: &PassContext<'_>,
        updates: &[usize],
        (i, p): (usize, usize),
        done: &mut TrajRefined,
    ) -> Option<(WindowMeta, usize)> {
        let ((ev, w), n_int, (a, b)) = (
            (&mut self.ev, &mut self.w),
            updates.len() - 1,
            (updates[i], updates[i + 1]),
        );
        let (players, l0, rec_touch) =
            (arena.players, b - a, has_own_ball_contact(frames, p, a, b));
        let active_bump = min_other_car_dist(frames, p, a, b) < BUMP_CAR_DIST;
        let (max_u, max_t) = if rec_touch || active_bump {
            (SCENE_MAX_UPDATES, SCENE_MAX_TICKS)
        } else {
            (SCENE_NON_TOUCH_MAX_UPDATES, SCENE_NON_TOUCH_MAX_TICKS)
        };
        let w_max = (1..max_u)
            .take_while(|&k| i + k < n_int && w.eligible[i + k] && updates[i + k + 1] - a <= max_t)
            .count()
            + 1;
        let end_max = updates[i + w_max];
        if (pass.pass2 && !any_ed(pass.pass2_any_edited, a, end_max))
            || !window_needs_scene(frames, p, a, b, end_max)
        {
            return None;
        }
        let (&start_car, &target_b) = (car_at(frames, a, p)?, car_at(frames, b, p)?);
        w.full_tape.clear();
        w.full_tape
            .extend((a..end_max).filter_map(|r| car_at(frames, r, p).map(|c| c.controls)));
        if w.full_tape.len() != end_max - a
            || !arena.fill_snap_from_frame(frames, a, p, end_max - a, true, &mut w.snap)
        {
            return None;
        }
        if pass.pass2 {
            let ed0 = rec_touch
                || any_ed(pass.scene_ball_edited, a, b)
                || (0..players)
                    .any(|pl| w.snap.is_active(pl) && any_ed(&pass.scene_car_edited[pl], a, b));
            let dep = any_ed(pass.scene_ball_edited, a, end_max)
                || (0..players).any(|pl| {
                    let lo = if pl == p { b + 1 } else { a };
                    w.snap.is_active(pl)
                        && (any_ed(&pass.pass2_traj_car_edited[pl], a, end_max)
                            || any_ed(&pass.scene_car_edited[pl], lo, end_max))
                });
            if !ed0 || !dep {
                return None;
            }
        }
        ev.collect_others(frames, (p, a, end_max), &w.snap, &mut w.other_samples);
        let cfg0 = SceneRollSpec::with_samples(p, end_max - a, l0, &w.other_samples);
        arena.seed_and_cache_exact(&w.snap, &cfg0, &w.full_tape, &mut ev.base_roll);
        if !base_roll_interval_ok(
            arena,
            frames,
            (a, b, p),
            &w.full_tape[..l0],
            &ev.base_roll.cars[..l0],
            &mut w.orig_exact,
        ) {
            return None;
        }
        let start_gnd = start_car.internals.is_on_ground;
        let (w_valid, end, total, errs, mb) = measure_valid_window(
            frames,
            updates,
            [i, p, w_max],
            &ev.base_roll.cars,
            (start_gnd, rec_touch, end_max),
        )?;
        done.scene_checked += 1;
        let keep_o = ev.other_targets.partition_point(|ot| ot.idx < total);
        ev.base_roll.truncate(total, keep_o);
        ev.other_targets.truncate(keep_o);
        w.other_samples.truncate(keep_o);
        arena.exact_cache.truncate(total, keep_o);
        let allow_bump = ev.mark_others(frames, [p, a, b, end], players, active_bump);
        let (in_touch_b_ball, has_ball_int) = ev.collect_balls(frames, [p, a, b, end], rec_touch);
        let (base_ball_sum, base_other_sum) = ev.refresh_errs();
        let tr = [
            orig_rows_transitions(frames, p, a, end),
            orig_rows_transitions(frames, p, a, b),
        ];
        if (w_valid == 1 && !ev.ball_targets.iter().any(|bt| bt.active_in_res))
            || ground_transitions(start_gnd, &ev.base_roll.cars) != tr[0]
        {
            return None;
        }
        let strict_wall_gnd = tr[1].0 > 0
            && start_car.body.position[2] > 150.0
            && !w.full_tape[..l0].iter().any(|c| c.jump);
        let (orig_ball_end0, orig_end0) = (ev.base_roll.ball[l0 - 1], ev.base_roll.cars[l0 - 1]);
        copy_slice(&mut w.orig_other_end0, &ev.base_roll.other_end0);
        let prev_ctrl = a
            .checked_sub(1)
            .and_then(|r| car_at(frames, r, p))
            .map(|c| c.controls);
        let (ball_worthy, disc_edges) = scene_window_worthy_and_edges(
            (pass.pass2, rec_touch),
            errs,
            mb,
            (&w.full_tape[..l0], prev_ctrl, target_b.controls, total),
            &ev.ball_targets,
        )?;
        Some((
            WindowMeta {
                p,
                a,
                b,
                l0,
                total,
                start_car,
                target_b,
                start_gnd,
                strict_wall_gnd,
                tr,
                rec_touch,
                in_touch_b_ball,
                has_ball_int,
                allow_bump,
                base_ball_sum,
                base_other_sum,
                orig_end0,
                base_end0: orig_end0,
                orig_ball_end0,
                errs,
                ball_worthy,
                prev_ctrl,
                disc_edges,
                boost_changed: false,
                disc_edited: false,
            },
            w_valid,
        ))
    }

    fn stage1(
        &mut self,
        arena: &mut SceneArena,
        frames: &[Frame],
        win_updates: &[usize],
        m: &mut WindowMeta,
        done: &mut TrajRefined,
    ) {
        let ((ev, w), w_disc) = (
            (&mut self.ev, &mut self.w),
            win_updates.len().min(DISC_MAX_UPDATES),
        );
        if m.disc_edges.iter().all(|&e| !e) {
            return;
        }
        ev.fill_targets(frames, m, &win_updates[..w_disc], true);
        let all_boost = m.total >= 14 && w_disc >= 2 && ev.targets.iter().all(|t| t.check_boost);
        let Some((mut cur_cost, base_b_sum)) = ev.eval_disc(m, &ev.base_roll) else {
            return;
        };
        let (cfg, mut edited) = (m.roll_cfg(&w.other_samples), false);
        copy_slice(&mut w.cur_tape, &w.full_tape[..m.total]);
        for _ in 0..DISC_MOVES {
            let mut best: Option<(f32, f32, bool)> = None;
            let mut try_c = |cand: &[Controls],
                             d: usize,
                             is_b: bool,
                             tr: &mut SceneRollOut,
                             bt: &mut Vec<Controls>| {
                let fl = (ev.targets[0].check_boost, false, true);
                if !arena.roll_cached_guarded::<false, _>(
                    &w.snap,
                    &cfg,
                    cand,
                    tr,
                    true,
                    |c, b, o| {
                        m.l0_reject(frames, (c, b, o), (&m.base_end0, &ev.base_roll), fl)
                            .is_none()
                    },
                ) || ev.check_guards(m, tr) != GuardVerdict::Pass
                {
                    return;
                }
                let b_bad = if is_b {
                    tr.cars[m.total - 1].is_boosting && !ev.base_roll.cars[m.total - 1].is_boosting
                } else {
                    ev.targets
                        .iter()
                        .any(|t| (tr.cars[t.idx].boost - t.base_boost).abs() > PARETO_BOOST_STRICT)
                };
                if !b_bad
                    && let Some((cost, bs)) = ev.eval_disc(m, tr)
                    && !(is_b && bs > base_b_sum + PARETO_BOOST_STRICT)
                {
                    let gain = cur_cost - (cost + 0.02 * d as f32);
                    if gain > DISC_MIN_GAIN && best.is_none_or(|(bg, _, _)| gain > bg) {
                        best = Some((gain, cost, is_b));
                        copy_slice(bt, cand);
                    }
                }
            };
            if m.disc_edges[0] && all_boost {
                for_each_bool_edge(
                    &w.cur_tape,
                    m.l0,
                    (m.prev_ctrl, m.target_b.controls),
                    (|c| c.boost, |c, v| c.boost = v),
                    &mut w.cand_tape,
                    |c, d| try_c(c, d, true, &mut w.trial_roll, &mut w.seed_tape),
                );
            }
            if m.disc_edges[1] {
                for_each_bool_edge(
                    &w.cur_tape,
                    m.l0,
                    (m.prev_ctrl, m.target_b.controls),
                    (|c| c.handbrake, |c, v| c.handbrake = v),
                    &mut w.cand_tape,
                    |c, d| try_c(c, d, false, &mut w.trial_roll, &mut w.seed_tape),
                );
            }
            if m.disc_edges[2] {
                let pj = m.prev_ctrl.is_some_and(|c| c.jump);
                for_each_scene_jump_candidate(
                    &w.cur_tape,
                    m.l0,
                    (pj, m.target_b.controls.jump, m.start_gnd),
                    &ev.base_roll.cars[..m.l0],
                    SCENE_JUMP_REACH,
                    &mut w.cand_tape,
                    |c, d| try_c(c, d, false, &mut w.trial_roll, &mut w.seed_tape),
                );
            }
            let Some((_, new_cost, is_b)) = best else {
                break;
            };
            cur_cost = new_cost;
            std::mem::swap(&mut w.cur_tape, &mut w.seed_tape);
            m.boost_changed |= is_b;
            (edited, m.disc_edited, done.scene_switches) = (true, true, done.scene_switches + 1);
            arena.sync_exact_cache(&w.snap, &cfg, &w.cur_tape);
        }
        if edited {
            w.full_tape[..m.l0].copy_from_slice(&w.cur_tape[..m.l0]);
            ev.base_roll.clone_from(&arena.exact_cache.out);
            m.base_end0 = ev.base_roll.cars[m.l0 - 1];
            (m.base_ball_sum, m.base_other_sum) = ev.refresh_errs();
        }
    }

    fn stage2(
        &mut self,
        arena: &mut SceneArena,
        frames: &[Frame],
        win_updates: &[usize],
        m: &WindowMeta,
    ) -> Option<BallState> {
        self.ev.fill_targets(frames, m, win_updates, false);
        let (params, high_err, lm_iters, cancel_sign) =
            self.w
                .prep_stage2(m, win_updates, &self.ev.base_roll.cars)?;
        let base_err = self
            .ev
            .eval_cont(m, &self.ev.base_roll, &mut self.w.res_buf)?;
        let orig_loss: f32 = self.w.res_buf.iter().map(|x| x * x).sum();
        copy_slice(&mut self.w.seed_tape, &self.w.full_tape[..m.total]);
        copy_slice(&mut self.w.cur_rolled_p, &self.ev.base_roll.cars);
        let (mut best, os) = (
            (None, base_err, orig_loss),
            std::mem::take(&mut self.w.other_samples),
        );
        let best_loss = {
            let mut lm = LmRun {
                ev: &self.ev,
                w: &mut self.w,
                arena,
                frames,
                m,
                cfg: m.roll_cfg(&os),
            };
            if high_err {
                lm.halfspaces(cancel_sign, &mut best);
            }
            lm.run(
                &params,
                high_err,
                m.rec_touch || m.allow_bump.is_some(),
                lm_iters,
                &mut best,
            )
        };
        self.w.other_samples = os;
        let cb0 = best.0?;
        let (ev, w) = (&self.ev, &self.w);
        (best.1 < base_err - MIN_ERR_GAIN
            && (base_err - best.1) / base_err.max(1e-4) >= MIN_REL_GAIN
            && best_loss < orig_loss - MIN_LOSS_GAIN
            && w.cont_tape_buf[..m.l0] != w.full_tape[..m.l0]
            && (interval_moved(
                &w.cont_rolled0_buf,
                &ev.base_roll.cars[..m.l0],
                &w.cont_tape_buf[..m.l0],
            ) || !ball_untouched_ok(&cb0, &ev.base_roll.ball[m.l0 - 1])
                || m.allow_bump.is_some_and(|(o, _)| {
                    !car_untouched_ok(&w.cont_other0_buf[o], &ev.base_roll.other_end0[o])
                })))
        .then_some(cb0)
    }

    fn commit(
        &mut self,
        arena: &mut SceneArena,
        frames: &mut [Frame],
        m: &WindowMeta,
        cb0: Option<BallState>,
        pass: &mut PassContext<'_>,
        done: &mut TrajRefined,
    ) -> Option<()> {
        let (ev, w) = (&self.ev, &mut self.w);
        let (ft, fb0, fo0): (&[Controls], BallState, &[CarState]) = match cb0 {
            Some(cb) => (&w.cont_tape_buf[..m.l0], cb, &w.cont_other0_buf),
            None if m.disc_edited => (
                &w.full_tape[..m.l0],
                ev.base_roll.ball[m.l0 - 1],
                &ev.base_roll.other_end0,
            ),
            None => return None,
        };
        let ball_end = if ball_untouched_ok(&fb0, &m.orig_ball_end0) {
            None
        } else {
            let bb = m.in_touch_b_ball?;
            (bb <= m.b || !has_own_ball_contact(frames, m.p, m.b + 1, bb)).then_some(bb)
        };
        let other_end = m
            .allow_bump
            .filter(|&(o, _)| !car_untouched_ok(&fo0[o], &w.orig_other_end0[o]));
        let commit_end =
            m.b.max(ball_end.unwrap_or(m.b))
                .max(other_end.map_or(m.b, |(_, bo)| bo));
        w.cand_tape.clear();
        w.cand_tape
            .extend((m.a..m.b).filter_map(|r| car_at(frames, r, m.p).map(|c| c.controls)));
        let sp = (m.a, m.b, commit_end);
        if !roll_checked_exact(arena, frames, sp, m.p, &w.cand_tape, &mut w.orig_exact)
            || ball_end.is_some_and(|bb| !ball_same_ok(frames, m.a, bb, &w.orig_exact.balls))
            || roll_exact_span_into(arena, frames, sp, m.p, ft, None, &mut w.new_exact).is_none()
        {
            return None;
        }
        let mid_b = m.boost_changed
            || (0..m.l0).all(|k| {
                (w.new_exact.car_p_0[k].boost - w.orig_exact.car_p_0[k].boost).abs()
                    <= PARETO_BOOST_STRICT
            });
        let new_end0 = w.new_exact.car_p_0[m.l0 - 1];
        if !mid_b
            || flags(&new_end0) != car_flags(&m.target_b)
            || !flip_dir_ok(&new_end0, &m.target_b)
            || !m.l0_disc_ok(frames, &w.new_exact.car_p_0, true)
            || !pareto_end0_ok(
                &new_end0,
                &w.orig_exact.car_p_0[m.l0 - 1],
                &m.target_b,
                m.boost_changed,
                !m.disc_edited,
            )
        {
            return None;
        }
        let write_b_int = arena.post_boundary_internals_ok(frames, m.b, m.p, &new_end0);
        if commit_end > m.b
            && write_b_int
            && roll_exact_span_into(
                arena,
                frames,
                sp,
                m.p,
                ft,
                Some(&new_end0),
                &mut w.new_exact,
            )
            .is_none()
        {
            return None;
        }
        let (ns, bpl) = (w.new_exact.balls.len(), other_end.map(|(o, _)| o));
        if (0..ns).any(|s| {
            (0..arena.players).any(|pl| {
                ((pl == m.p && s >= m.l0) || (pl != m.p && bpl != Some(pl)))
                    && !car_untouched_ok(w.new_exact.car(s, pl), w.orig_exact.car(s, pl))
            })
        }) {
            return None;
        }
        let other_prop = check_other_prop(
            arena,
            frames,
            m.a,
            (other_end, commit_end),
            (&w.orig_exact, &w.new_exact),
            &mut w.cur_rolled_p,
        )?;
        let ball_prop = check_ball_prop(frames, m.a, ball_end, (&w.orig_exact, &w.new_exact))?;
        if !m.disc_edited
            && ball_prop.is_none()
            && other_prop.is_none()
            && !interval_moved(&w.new_exact.car_p_0, &w.orig_exact.car_p_0, ft)
        {
            return None;
        }
        let b_chg = m.boost_changed && no_boost_pickup(frames, m.p, m.a, m.b);
        m.write_commit(
            frames,
            ft,
            &w.new_exact,
            (write_b_int, b_chg),
            other_prop,
            ball_prop,
        );
        if let Some((o, bo, _)) = other_prop {
            pass.scene_car_edited[o][m.a..=bo].fill(true);
        }
        if let Some(bb) = ball_prop {
            pass.scene_ball_edited[m.a..=bb].fill(true);
        }
        pass.scene_car_edited[m.p][m.a..=m.b].fill(true);
        pass.pass2_any_edited[m.a..=commit_end].fill(true);
        done.scene_edited += 1;
        Some(())
    }
}

/// Full-scene multi-interval open-loop refinement over contact & touch neighborhoods.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_scene_trajectories(
    arena: &mut SceneTrajArena,
    frames: &mut [Frame],
    pass2: bool,
    all_updates: &[Vec<usize>],
    pass2_traj_car_edited: &[Vec<bool>],
    scene_car_edited: &mut [Vec<bool>],
    scene_ball_edited: &mut [bool],
    pass2_any_edited: &mut [bool],
    done: &mut TrajRefined,
) {
    let players = arena.players;
    if players == 0 || frames.len() < 16 {
        return;
    }
    let (mut st, mut pass) = (
        SceneState::default(),
        PassContext {
            pass2,
            pass2_traj_car_edited,
            scene_car_edited,
            scene_ball_edited,
            pass2_any_edited,
        },
    );
    for p in 0..players {
        let updates = &all_updates[p];
        if updates.len() < 3 {
            continue;
        }
        let n_int = updates.len() - 1;
        st.w.eligible.clear();
        st.w.eligible.extend(
            (0..n_int)
                .map(|i| scene_interval_eligible(frames, p, updates[i], updates[i + 1], players)),
        );
        for i in 0..n_int {
            if !st.w.eligible[i] {
                continue;
            }
            let Some((mut meta, w_valid)) = st.setup(arena, frames, &pass, updates, (i, p), done)
            else {
                continue;
            };
            let win_updates = &updates[i + 1..=i + w_valid];
            if !pass.pass2 {
                st.stage1(arena, frames, win_updates, &mut meta, done);
            }
            let cb0 = st.stage2(arena, frames, win_updates, &meta);
            let _ = st.commit(arena, frames, &meta, cb0, &mut pass, done);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hitbox::Hitbox;
    use crate::scene_arena::test_helpers::*;
    use crate::testkit::{assert_ball_bits, assert_car_bits, load_soccar_meshes};
    use replicar_format::Team;
    use rocketsim::CarControls;

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }

    #[allow(clippy::too_many_arguments)]
    fn check_diffs(
        sc: &mut SceneTrajArena,
        snap: &SceneSnap,
        cfg: &SceneRollSpec<'_>,
        base: &[Controls],
        diffs: &[usize],
        mut edit: impl FnMut(&mut Controls),
        all: bool,
        tag: &str,
    ) {
        blk! {
            let ((mut cr, mut fr), oi): ((_, _), &[usize]) = (Default::default(), if all { &[0, 1] } else { &[1] });
            for &d in diffs {
                let mut cand = base.to_vec(); cand[d..].iter_mut().for_each(&mut edit);
                assert!(sc.roll_cached_guarded::<false, _>(snap, cfg, &cand, &mut cr, false, |_, _, _| true) && sc.roll_snapshot_into(snap, cfg, None, Some(&cand), &mut fr));
                assert_roll_bits(&cr, &fr, oi, &format!("{tag} d={d}"));
                if all { (0..2).for_each(|pl| assert_car_bits(&cr.other_states[pl], &fr.other_states[pl], "o")); }
            }
        }
    }

    #[test]
    fn scene_roll_into_is_bit_exact_with_two_cars() {
        blk! {
            let mut sc = SceneTrajArena::new_void_test(&[Hitbox::Octane; 2], &[Team::Blue, Team::Orange], false);
            let c0 = test_car([-200.0, -500.0, 300.0], [100.0, 500.0, 150.0], 0.0, 33.0, false);
            let c1 = test_car([200.0, 500.0, 300.0], [-100.0, -500.0, 150.0], 0.0, 33.0, false);
            let k1 = restore::controls(&test_ctl(0.0, 0.0, 0.25, 0.0, true));
            let snap = test_snap(&[(c0, CarControls::default()), (c1, k1)], 0, BallState::default(), (0, 0.0), 0b11, 16);
            let tape = vec![test_ctl(0.0, 0.0, 0.0, -0.3, true); 16];
            let (cfg, (mut r1, mut r2)) = (SceneRollSpec::with_samples(0, 16, 8, &[]), Default::default());
            assert!(sc.roll_snapshot_into(&snap, &cfg, None, Some(&tape), &mut r1) && sc.roll_snapshot_into(&snap, &cfg, None, Some(&tape), &mut r2));
            assert_roll_bits(&r1, &r2, &[1], "void_two");
        }
    }

    #[test]
    fn scene_subset_arena_matches_full_scene_bit_exact() {
        blk! {
            if !load_soccar_meshes() { return; }
            let mut sc = SceneTrajArena::new(&[Hitbox::Octane, Hitbox::Dominus, Hitbox::Hybrid, Hitbox::Breakout], &[Team::Blue, Team::Blue, Team::Orange, Team::Orange]);
            let (hpi, z, def) = (std::f32::consts::FRAC_PI_2, [0.0; 3], CarControls::default());
            let c0 = test_car([0.0, -500.0, 17.01], [0.0, 900.0, 0.0], hpi, 33.0, true);
            let c2 = test_car([120.0, 0.0, 17.01], [-400.0, -300.0, 0.0], 0.0, 33.0, true);
            let (ball, co) = (test_ball([0.0, -200.0, 93.0], [50.0, 100.0, 0.0]), restore::controls(&test_ctl(0.7, -0.2, 0.0, 0.0, false)));
            let sf = test_snap(&[(c0, def), (test_car([-2500.0, -3500.0, 17.01], z, 0.0, 33.0, true), co), (c2, co), (test_car([2500.0, 3500.0, 17.01], z, 0.0, 33.0, true), co)], 100, ball, (sc.n_pads, 0.0), 0b1111, 24);
            let ss = test_snap(&[(c0, def), (CarState::DEFAULT, def), (c2, co), (CarState::DEFAULT, def)], 100, ball, (sc.n_pads, 0.0), 0b0101, 24);
            let (tape, cfg, (mut rf, mut rs)) = (vec![test_ctl(1.0, 0.15, 0.0, 0.0, true); 24], SceneRollSpec::with_samples(0, 24, 12, &[]), Default::default());
            assert!(sc.roll_snapshot_into(&sf, &cfg, None, Some(&tape), &mut rf) && sc.roll_snapshot_into(&ss, &cfg, None, Some(&tape), &mut rs));
            assert_roll_bits(&rf, &rs, &[2], "subset");
        }
    }

    #[test]
    fn scene_jump_candidates_preserves_press_count_and_dodge_dir() {
        blk! {
            let mut tape = vec![test_ctl(0.0, 0.0, 0.15, 0.1, false); 8]; (tape[4].jump, tape[4].pitch, tape[4].yaw, tape[5].jump) = (true, -1.0, -0.5, true);
            let mut air = CarState::DEFAULT; air.set_contact_flags(false, [false; 4]);
            let (mut cands, mut sc) = (Vec::new(), Vec::with_capacity(8));
            for_each_scene_jump_candidate(&tape, 8, (false, true, false), &vec![air; 8], 2, &mut sc, |c, d| cands.push((c.to_vec(), d)));
            assert!(!cands.is_empty()); cands.iter().for_each(|(c, _)| assert_eq!((jump_press_count(false, c), c[7].jump), (1, false)));
            let mv = cands.iter().find(|(c, _)| c[2].jump && !c[1].jump).expect("shifted air dodge");
            assert_eq!((mv.0[2].pitch, mv.0[2].yaw), (-1.0, -0.5));
        }
    }

    #[test]
    fn ball_pareto_ok_rejects_velocity_and_spin_regressions() {
        blk! {
            let mut tb = Body::default(); (tb.position, tb.velocity) = ([0.0, 0.0, 93.0], [100.0, 0.0, 0.0]);
            let bt = SceneBallTarget::from_roll(0, tb, &test_ball([0.2, 0.0, 93.0], [104.0, 0.0, 0.0]), true, true);
            let (wv, mut wa, ok) = (test_ball([0.0, 0.0, 93.0], [104.5, 0.0, 0.0]), test_ball([0.2, 0.0, 93.0], [104.0, 0.0, 0.0]), test_ball([0.1, 0.0, 93.0], [103.5, 0.0, 0.0]));
            wa.phys.ang_vel = Vec3A::new(0.0, 0.0, 0.1);
            assert!(!ball_pareto_ok(&wv, &bt) && !ball_pareto_ok(&wa, &bt) && ball_pareto_ok(&ok, &bt));
        }
    }

    #[test]
    fn exact_same_row_tolerates_ground_z_bounce_but_rejects_xy_or_air_drift() {
        blk! {
            let gnd = test_car([100.0, 200.0, 17.08], [500.0, -300.0, 3.11], 0.0, 33.0, true);
            let mut gr = crate::convert::car(&gnd); (gr.body.position, gr.body.velocity) = ([100.0, 200.0, 17.01], [500.0, -300.0, 0.40]);
            assert!(exact_same_row_ok(&gnd, &gr)); gr.body.position[0] += 0.05;
            let air = test_car([0.0, 0.0, 400.0], [0.0, 0.0, 3.11], 0.0, 33.0, false);
            let mut ar = crate::convert::car(&air); ar.body.velocity[2] = 0.40;
            assert!(!exact_same_row_ok(&gnd, &gr) && !exact_same_row_ok(&air, &ar));
        }
    }

    #[test]
    fn arena_snapshot_prefix_resume_matches_full_rollout_bit_exact() {
        blk! {
            let mut sc = SceneTrajArena::new_void_test(&[Hitbox::Octane, Hitbox::Dominus], &[Team::Blue, Team::Orange], false);
            let ((steps, l0), pi, hpi, def) = ((28usize, 12usize), std::f32::consts::PI, std::f32::consts::FRAC_PI_2, CarControls::default());
            let (ctl1, ball) = (restore::controls(&test_ctl(0.0, 0.0, 0.15, -0.1, true)), test_ball([0.0, 0.0, 300.0], [0.0, 30.0, 50.0]));
            let snap = test_snap(&[(test_car([-180.0, 0.0, 300.0], [1100.0, 0.0, 40.0], 0.0, 80.0, false), def), (test_car([260.0, 25.0, 300.0], [-1050.0, -20.0, 40.0], pi, 60.0, false), ctl1)], 500, ball, (0, 0.0), 0b11, steps);
            let samples = [OtherSample { player: 1, idx: 5 }, OtherSample { player: 1, idx: 19 }];
            let cfg = SceneRollSpec::with_samples(0, steps, l0, &samples);
            let (mut upd, (mut bp, mut cr)) = (vec![test_ctl(0.0, 0.0, -0.1, 0.2, true); steps], Default::default());
            assert!(sc.seed_and_cache_exact(&snap, &cfg, &upd, &mut bp) && (bp.ball[steps - 1].phys.vel - ball.phys.vel).length() > 100.0);
            check_diffs(&mut sc, &snap, &cfg, &upd, &[0, 1, 6, 12, 18, steps], |r| (r.yaw, r.roll) = (-0.35, 0.25), true, "v");
            upd[7..15].iter_mut().for_each(|r| r.pitch = 0.4); sc.sync_exact_cache(&snap, &cfg, &upd);
            check_diffs(&mut sc, &snap, &cfg, &upd, &[14], |r| r.boost = false, false, "sync");
            sc.build_probe_cache(&snap, 4, 20, &samples);
            assert!(sc.roll_cached_guarded::<true, _>(&snap, &cfg, &upd, &mut cr, false, |_, _, _| true));
            assert_roll_bits(&cr, &sc.probe_cache.out, &[], "probe");
            upd[10..16].iter_mut().for_each(|r| r.yaw = -0.25);
            assert!(sc.roll_cached_guarded::<true, _>(&snap, &cfg, &upd, &mut cr, false, |_, _, _| true));
            let snap4 = sc.exact_cache.snaps[4].clone(); sc.full_nopads_mut().restore_snapshot(&snap4);
            for (step, c) in upd[4..steps].iter().enumerate() {
                let a = sc.full_nopads_mut(); a.set_car_controls(0, restore::controls(c)); a.set_car_controls(1, ctl1); a.step_tick_probe();
                assert_car_bits(&cr.cars[4 + step], a.get_car_state(0), &format!("p[{step}]"));
                assert_ball_bits(&cr.ball[4 + step], a.get_ball_state(), &format!("pb[{step}]"));
            }
            if !load_soccar_meshes() { return; }
            let mut soc = SceneTrajArena::new(&[Hitbox::Octane, Hitbox::Dominus, Hitbox::Hybrid], &[Team::Blue, Team::Orange, Team::Orange]);
            let sctl1 = restore::controls(&test_ctl(1.0, 0.1, 0.0, 0.0, true));
            let ssnap = test_snap(&[(test_car([0.0, -320.0, 17.01], [0.0, 1200.0, 0.0], hpi, 45.0, true), def), (test_car([40.0, 180.0, 17.01], [-80.0, -1100.0, 0.0], -hpi, 55.0, true), sctl1), (CarState::DEFAULT, def)], 1000, test_ball([0.0, -40.0, 93.0], [0.0, 0.0, 0.0]), (soc.n_pads, 2.5), 0b011, steps);
            let stape = vec![test_ctl(1.0, -0.05, 0.0, 0.0, true); steps];
            assert!(soc.seed_and_cache_exact(&ssnap, &cfg, &stape, &mut bp));
            check_diffs(&mut soc, &ssnap, &cfg, &stape, &[0, 5, 11, 17], |r| (r.steer, r.handbrake) = (0.4, true), false, "s");
        }
    }
}
