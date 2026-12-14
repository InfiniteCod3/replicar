//! When a jump started.

use glam::Vec3A;
use rocketsim::{Arena, CarControls, CarState};

use super::{
    FastRoll, FitContext, GroundSchedule, PathBufs, ReleaseCfg, SchedOut, SimBall, all_counters,
    ctl4, fresh_pv, network_controls, pos_vel_err, raw_u8, roll_seq, same_car, seed_arena,
    step_arena, wide_shift_bounds,
};
use crate::decode::NetworkCar;
use crate::fast_air::quantize_axis_byte;
use crate::fast_roll::MAX_FAST_BALL_STEPS;
use crate::infer::FitQuery;

/// Shifts, in ticks later than the midpoint rule, tried for the jump counter's switches.
pub(super) const SHIFTS: std::ops::RangeInclusive<i64> = -8..=16;

/// Control shift from which a leading car's fits also read earlier frames whose switches shift into the span.
pub(super) const WIDE_MIN_SHIFT: i64 = 6;

type Ctl5 = (f32, f32, bool, bool, bool);
type JumpTarget = (usize, i64, Vec3A, Vec3A);
struct EvalSpan(usize, usize, f32, Vec3A, Vec3A, Vec3A, Vec3A);

/// (replay tick, midpoint-rule switch tick, throttle, steer, handbrake, boost, jump counter odd).
pub(super) type JumpEntry = (i64, i64, f32, f32, bool, bool, bool);

#[inline]
fn ctl4_5(c: Ctl5, jump: bool) -> CarControls {
    ctl4((c.0, c.1, c.2, c.3), jump)
}

pub(super) fn has_jump_entry(
    entries: &[JumpEntry],
    st: &CarState,
    wide: bool,
    t_a: i64,
    max_s: i64,
    latest: i64,
) -> bool {
    if wide {
        !st.has_jumped
            && !st.is_jumping
            && entries
                .iter()
                .any(|e| e.6 && e.1 + max_s > t_a && e.0 <= latest)
    } else {
        entries
            .iter()
            .any(|e| e.6 && e.0 > t_a - 4 && e.0 <= latest)
    }
}

struct JtEnv<'a> {
    sb: SimBall<'a>,
    rc: ReleaseCfg,
}

impl JtEnv<'_> {
    fn fill_held(&mut self, held: &mut PathBufs, ctls: &[Ctl5], js: usize) -> bool {
        held.clear_all();
        held.pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        let mut valid = true;
        let rc = &self.rc;
        if let Some(mut r) = FastRoll::new(&rc.fe, &mut self.sb) {
            held.car.push(rc.st);
            held.tick.push(rc.tick);
            held.fast.push(r.car);
            let mut ok = true;
            for (idx, &c) in ctls.iter().enumerate() {
                let s = idx + 1;
                if s == js && (!r.car.state().is_on_ground() || r.car.state().has_jumped) {
                    valid = false;
                    break;
                }
                let ctl = ctl4_5(c, s >= js && s < js + 24);
                if r.step::<false>(&rc.fe, &mut self.sb, s, ctl).is_err() {
                    ok = false;
                    break;
                }
                if s == js && !r.car.state().is_jumping {
                    valid = false;
                    break;
                }
                held.car.push(*r.car.state());
                held.tick.push(rc.tick + s as u64);
                held.fast.push(r.car);
            }
            if valid && ok {
                (held.pos, held.using_exact, held.used_fast) = (r.pos, r.using_exact, true);
            } else if valid {
                held.clear_all();
            }
        }
        if valid && !held.used_fast {
            let sc = &mut *self.sb.scratch;
            seed_arena(sc, rc.nb.then_some(rc.ball), rc.st, rc.tick);
            held.car.push(rc.st);
            held.tick.push(rc.tick);
            if rc.nb {
                held.ball.push(rc.ball);
            }
            for (idx, &c) in ctls.iter().enumerate() {
                let (s, cur) = (idx + 1, sc.get_car_state(0));
                if s == js && (!cur.is_on_ground() || cur.has_jumped) {
                    return false;
                }
                step_arena::<false>(sc, ctl4_5(c, s >= js && s < js + 24));
                let next = *sc.get_car_state(0);
                if s == js && !next.is_jumping {
                    return false;
                }
                held.car.push(next);
                held.tick.push(sc.tick_count());
                if rc.nb {
                    held.ball.push(*sc.get_ball_state());
                }
            }
        }
        valid
    }

    fn eval_release(
        &mut self,
        held: &PathBufs,
        ctls: &[Ctl5],
        js: usize,
        hlen: usize,
        sp: &EvalSpan,
    ) -> (f32, f32) {
        let rel = js + hlen;
        let init_eb = if rel > sp.0 { sp.2 } else { f32::INFINITY };
        let pre_m = if hlen == 0 {
            0
        } else {
            ((1u64 << hlen) - 1) << (js - 1)
        };
        let args = (
            rel,
            sp.1,
            pre_m,
            None,
            (init_eb, f32::INFINITY),
            (init_eb, f32::INFINITY),
        );
        let ctl = |s: usize| {
            let c = ctls[s - 1];
            (c.0, c.1, c.2, c.3)
        };
        let rec = |st: &mut (f32, f32), s: usize, car: &CarState| {
            if s == sp.0 {
                st.0 = pos_vel_err(car, sp.3, sp.4);
            }
            if s == sp.1 {
                st.1 = pos_vel_err(car, sp.5, sp.6);
            }
        };
        let (_, (eb, ee)) = held
            .roll_release::<false, _>(&mut self.sb, &self.rc, args, ctl, rec)
            .unwrap();
        (eb, ee)
    }

    fn search_shifts(
        &mut self,
        entries: &[JumpEntry],
        own_e: (f32, f32, bool, bool),
        (min_s, max_s, base_s, wide): (i64, i64, i64, Option<i64>),
        (t_a, _t_c, ticks_ac, tgt_pos, tgt_vel): (i64, i64, i64, Vec3A, Vec3A),
    ) -> Option<(i64, bool, Option<f32>)> {
        const MAX_JT: usize = 30;
        let n = ticks_ac as usize;
        let mut buf = [(0.0, 0.0, false, false, false); MAX_JT];
        let no_jump = wide.map(|_| {
            for (k, slot) in buf[..n].iter_mut().enumerate() {
                *slot = controls_with(entries, own_e, base_s, base_s, t_a + 1 + k as i64, false);
            }
            let st = roll_seq::<false, _>(
                &mut self.sb,
                &self.rc,
                n,
                (),
                |s, _, _| Some(ctl4_5(buf[s - 1], false)),
                |_, _, _| {},
            )
            .unwrap()
            .0;
            pos_vel_err(&st, tgt_pos, tgt_vel)
        });
        let mut order: Vec<i64> = (min_s..=max_s).collect();
        if let Some(s) = wide {
            order.sort_by_key(|&x| ((x - s).abs(), x));
        }
        type JumpSeen = (u64, bool, [u32; MAX_JT], Option<f32>);
        let (mut costs, mut seen, mut kbuf): (Vec<_>, Vec<JumpSeen>, _) =
            (Vec::new(), Vec::with_capacity(24), [0u32; MAX_JT]);
        for (shift, tog) in order.into_iter().flat_map(|s| [(s, false), (s, true)]) {
            for (k, slot) in buf[..n].iter_mut().enumerate() {
                *slot = controls_with(entries, own_e, base_s, shift, t_a + 1 + k as i64, tog);
            }
            if tog
                && (0..n).all(|k| {
                    buf[k]
                        == controls_with(entries, own_e, base_s, shift, t_a + 1 + k as i64, false)
                })
            {
                continue;
            }
            let init_pj = controls_with(entries, own_e, base_s, shift, t_a, tog).4;
            let mut h = 0xcbf29ce484222325u64 ^ u64::from(init_pj);
            for (k, slot) in kbuf.iter_mut().take(n).enumerate() {
                let c = buf[k];
                let v = u32::from(quantize_axis_byte(c.0))
                    | (u32::from(quantize_axis_byte(c.1)) << 8)
                    | (u32::from(c.2) << 16)
                    | (u32::from(c.3) << 17)
                    | (u32::from(c.4) << 18);
                *slot = v;
                h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
            }
            if let Some(&(_, _, _, cached)) = seen
                .iter()
                .find(|(sh, spj, sk, _)| *sh == h && *spj == init_pj && sk[..n] == kbuf[..n])
            {
                if let Some(cost) = cached {
                    costs.push(((shift, tog), cost));
                }
                continue;
            }
            let ctl = |s: usize, st: &CarState, p: &mut bool| {
                let c = buf[s - 1];
                if c.4 && !*p && !st.is_on_ground() {
                    return None;
                }
                *p = c.4;
                Some(ctl4_5(c, c.4))
            };
            let Some((end, _)) =
                roll_seq::<false, _>(&mut self.sb, &self.rc, n, init_pj, ctl, |_, _, _| {})
            else {
                seen.push((h, init_pj, kbuf, None));
                continue;
            };
            let cost = pos_vel_err(&end, tgt_pos, tgt_vel);
            seen.push((h, init_pj, kbuf, Some(cost)));
            costs.push(((shift, tog), cost));
        }
        let min_idx = || (0..costs.len()).min_by(|&i, &j| costs[i].1.total_cmp(&costs[j].1));
        let mut best = if wide.is_some() {
            min_idx()?
        } else {
            costs
                .iter()
                .position(|(k, _)| *k == (0, false))
                .or_else(min_idx)?
        };
        for (i, (_, cost)) in costs.iter().enumerate() {
            if *cost < costs[best].1 - 1e-4 {
                best = i;
            }
        }
        if no_jump.is_some_and(|nj| costs[best].1 >= nj - 1e-4) {
            return None;
        }
        Some((costs[best].0.0, costs[best].0.1, no_jump))
    }
}

fn collect_targets(
    ctx: FitContext,
    q: &FitQuery,
    same: &impl Fn(&&NetworkCar) -> bool,
    later: bool,
    t_a: i64,
) -> Option<Vec<JumpTarget>> {
    let others = |c: &NetworkCar| {
        let a = all_counters(c);
        [a[1], a[2], a[3]]
    };
    let a_others = others(q.car);
    if a_others.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let mut found = Vec::new();
    for g in q.index + 1..ctx.frames.len() {
        if ctx.timeline(g) - t_a > 60 {
            break;
        }
        let other = ctx.car_at(g, same)?;
        if others(other) != a_others {
            if later && ctx.fit_on_next_update && !found.is_empty() {
                break;
            }
            return None;
        }
        let Some((pos, vel)) = fresh_pv(other, g) else {
            continue;
        };
        let Some((Some(before), _, _)) = ctx.before_raw(q.car.life, g) else {
            continue;
        };
        found.push((g, ctx.timeline(g) - i64::from(before), pos, vel));
        if found.len() == 2 {
            break;
        }
    }
    Some(found)
}

/// Fits a jump start tick and hold duration for a car on a surface.
pub(in crate::infer) fn fit_jump_timing(
    ctx: FitContext,
    q: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    later_action: bool,
    car_shift: Option<i64>,
) -> Option<GroundSchedule> {
    if !ctx.in_play(q.index) || !q.state.is_on_ground() {
        return None;
    }
    let _ticks = ctx.ticks?;
    let (wide, min_s, max_s, base_s) = wide_shift_bounds(car_shift, *SHIFTS.start(), *SHIFTS.end());
    let (same, t_a) = (
        same_car(q.car),
        ctx.timeline(q.index) - q.ticks_before as i64,
    );
    if !ctx.jump_odd_ok(
        q.index,
        q.car,
        q.state,
        t_a,
        if wide.is_some() { max_s + 4 } else { 4 },
    ) {
        return None;
    }
    let found = collect_targets(ctx, q, &same, later_action, t_a)?;
    let first = *found.first()?;
    let (_, t_b, pos_b, vel_b) = first;
    let (last_frame, t_c, tgt_pos, tgt_vel) = if ctx.fit_on_next_update {
        first
    } else {
        *found.get(1)?
    };
    let (ticks_ab, ticks_ac) = (t_b - t_a, t_c - t_a);
    if ticks_ab < 1 || (ticks_ac <= ticks_ab && !ctx.fit_on_next_update) || ticks_ac > 30 {
        return None;
    }
    let second_hold = ctx
        .fit_on_next_update
        .then(|| found.get(1).copied())
        .flatten()
        .filter(|&(_, t2, _, _)| t2 > t_b && t2 - t_a <= 36);
    let lf_end = second_hold.map_or(last_frame, |(f2, _, _, _)| f2);
    let entries = control_entries_wide(
        ctx,
        q.index,
        lf_end,
        q.car,
        true,
        wide.map(|_| (t_a, max_s)),
    );
    let latest = (t_c + 4).max(ctx.timeline(last_frame));
    if !has_jump_entry(&entries, q.state, wide.is_some(), t_a, max_s, latest) {
        return None;
    }
    let own = network_controls(q.car);
    let own_e = (own.throttle, own.steer, own.handbrake, own.boost);
    let ref_h = second_hold.map_or(ticks_ac, |(_, t2, _, _)| t2 - t_a) as usize;
    let can_b = q.state.is_boosting || own.boost || entries.iter().any(|e| e.5);
    let (rc, mut bc) = ReleaseCfg::prepare(scratch, ball_parked, q, (ref_h, can_b, false, false));
    let mut env = JtEnv {
        sb: SimBall::new(scratch, ball_parked, &mut bc),
        rc,
    };

    let ss_a = (min_s, max_s, base_s, wide);
    let (shift, tog, no_jump) = env.search_shifts(
        &entries,
        own_e,
        ss_a,
        (t_a, t_c, ticks_ac, tgt_pos, tgt_vel),
    )?;
    let (ab_u, ac_u) = (ticks_ab as usize, ticks_ac as usize);
    let ctls: Vec<Ctl5> = (1..=ref_h)
        .map(|s| controls_with(&entries, own_e, base_s, shift, t_a + s as i64, tog))
        .collect();
    let mut jump_out: Vec<bool> = ctls.iter().take(ab_u).map(|c| c.4).collect();
    if let Some(first_j) =
        (1..=ab_u).find(|&s| ctls[s - 1].4 && (s > 1 || !q.state.prev_controls().jump))
    {
        let (end_pos, end_vel) = second_hold.map_or((tgt_pos, tgt_vel), |(_, _, p2, v2)| (p2, v2));
        let end_step = if second_hold.is_some() { ref_h } else { ac_u };
        let ctl = |s: usize, _: &CarState, a: &mut (bool, bool, f32, f32)| {
            let c = ctls[s - 1];
            let j = if a.1 {
                false
            } else if c.4 {
                a.0 = true;
                true
            } else {
                if a.0 {
                    a.1 = true;
                }
                false
            };
            Some(ctl4_5(c, j))
        };
        let rec = |s: usize, st: &CarState, a: &mut (bool, bool, f32, f32)| {
            if s == ab_u {
                a.2 = pos_vel_err(st, pos_b, vel_b);
            }
            if s == ref_h {
                a.3 = pos_vel_err(st, end_pos, end_vel);
            }
        };
        let s0 = (false, false, f32::INFINITY, f32::INFINITY);
        let (_, (_, _, ceb, ce_end)) =
            roll_seq::<false, _>(&mut env.sb, &env.rc, ctls.len(), s0, ctl, rec).unwrap();
        let ctot = if second_hold.is_some() {
            ceb + ce_end
        } else {
            ce_end
        };
        if ctot.is_finite() && ceb.is_finite() {
            let mut best_ref: Option<(usize, usize, f32)> = None;
            let mut held = PathBufs::new(ref_h + 1, env.rc.fe.init.is_some());
            for js in first_j.saturating_sub(2).max(1)..=(first_j + 2).min(ab_u) {
                if (js == 1 && q.state.prev_controls().jump) || !env.fill_held(&mut held, &ctls, js)
                {
                    continue;
                }
                let max_h = (ref_h + 1 - js).min(24);
                let mut ev = |eb: f32, ee: f32, hlen: usize| {
                    let tot = if second_hold.is_some() { eb + ee } else { ee };
                    if tot.is_finite()
                        && eb.is_finite()
                        && eb <= ceb + 0.1
                        && no_jump.is_none_or(|nj| eb < nj - 1e-4)
                        && tot < best_ref.map_or(ctot - 0.25, |(_, _, c)| c - 1e-4)
                    {
                        best_ref = Some((js, hlen, tot));
                    }
                };
                let full_eb = pos_vel_err(&held.car[ab_u], pos_b, vel_b);
                ev(
                    full_eb,
                    pos_vel_err(&held.car[end_step], end_pos, end_vel),
                    max_h,
                );
                let sp = EvalSpan(ab_u, end_step, full_eb, pos_b, vel_b, end_pos, end_vel);
                for hl in 3..max_h {
                    let (eb, ee) = env.eval_release(&held, &ctls, js, hl, &sp);
                    ev(eb, ee, hl);
                }
            }
            if let Some((js, hl, _)) = best_ref {
                for (idx, j) in jump_out.iter_mut().enumerate() {
                    *j = idx + 1 >= js && idx + 1 < js + hl;
                }
            }
            let final_s = best_ref.map_or(first_j, |(js, _, _)| js);
            if ref_h < final_s + 3 {
                for j in &mut jump_out[final_s - 1..ab_u] {
                    *j = true;
                }
            }
        }
    }
    let mut sched = SchedOut::new();
    for step in 1..=ticks_ab {
        let b = ctls[step as usize - 1];
        sched.push(
            q.now + step as u64,
            (b.0, b.1, b.2, b.3, jump_out[step as usize - 1]),
        );
    }
    Some(sched.finish(q.now + ticks_ab as u64, None, !tog))
}

/// Collects in-play control frames from `index - 3` (or earlier when `wide` shifts switches in) to `last_frame + 1`.
pub(super) fn control_entries_wide(
    ctx: FitContext,
    index: usize,
    last_frame: usize,
    car: &NetworkCar,
    even_steps: bool,
    wide: Option<(i64, i64)>,
) -> Vec<JumpEntry> {
    let same = same_car(car);
    let mut first = index.saturating_sub(3);
    if let Some((t_a, max_s)) = wide {
        while first > 0 && ctx.control_change_tick(first) + max_s >= t_a {
            first -= 1;
        }
    }
    let mut entries = Vec::new();
    for g in first..=(last_frame + 1).min(ctx.frames.len() - 1) {
        let Some(other) = ctx
            .in_play(g)
            .then(|| ctx.frames[g].cars.iter().find(&same))
            .flatten()
        else {
            continue;
        };
        let c = network_controls(other);
        let before = (g > 0)
            .then(|| ctx.frames[g - 1].cars.iter().find(&same))
            .flatten()
            .and_then(|c| raw_u8(&c.inputs.jump_active_raw));
        let jump = raw_u8(&other.inputs.jump_active_raw).is_some_and(|v| {
            v % 2 == 1
                || (even_steps && before.is_some_and(|b| v != b && v.wrapping_sub(b) % 2 == 0))
        });
        entries.push((
            ctx.timeline(g),
            ctx.control_change_tick(g),
            c.throttle,
            c.steer,
            c.handbrake,
            c.boost,
            jump,
        ));
    }
    entries
}

/// Evaluates controls at `tau`; with `together`, the press frame's controls and later move with `shift`.
pub(super) fn controls_with(
    entries: &[JumpEntry],
    own: (f32, f32, bool, bool),
    base_shift: i64,
    shift: i64,
    tau: i64,
    together: bool,
) -> Ctl5 {
    let press = (0..entries.len()).find(|&i| entries[i].6 && !(i > 0 && entries[i - 1].6));
    let moved = |i: usize| together && press.is_some_and(|p| i >= p);
    let base = (0..entries.len())
        .rev()
        .find(|&i| entries[i].1 + if moved(i) { shift } else { base_shift } <= tau)
        .map_or(own, |i| {
            (entries[i].2, entries[i].3, entries[i].4, entries[i].5)
        });
    let j = entries.partition_point(|e| e.1 + shift <= tau);
    (base.0, base.1, base.2, base.3, j > 0 && entries[j - 1].6)
}
