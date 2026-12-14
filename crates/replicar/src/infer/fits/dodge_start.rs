//! When an airborne dodge started.

use glam::Vec3A;
use rocketsim::{Arena, BallState, CarBodyConfig, CarControls, CarState};

use super::jump_timing::{WIDE_MIN_SHIFT, control_entries_wide};
use super::{
    DodgePlan, FitContext, FreeAirGuard, clamp_omega, dodge_pitch_yaw, fresh_pvw, pos_vel_err,
    raw_u8, refine_cancel, same_car, seed_arena, step_arena,
};
use crate::infer::FitQuery;

type NoDodge = (Vec<CarState>, Vec<u64>, Vec<BallState>);
type FreshItem = (u64, Vec3A, Vec3A, Vec3A);

struct DodgeEnv<'a> {
    ctx: FitContext<'a>,
    st: CarState,
    ball: BallState,
    base: CarControls,
    now: u64,
    pitch: f32,
    yaw: f32,
    cfg: CarBodyConfig,
    fresh: &'a [FreshItem],
    max_h: u64,
    ftick: i64,
    gap: i64,
}

impl DodgeEnv<'_> {
    fn boost_at(&self, prof: Option<&[bool]>, tick: u64) -> bool {
        prof.map_or(self.base.boost, |p| p[tick as usize - 1])
    }

    fn win(&self, si: usize, hor: u64) -> Option<(u64, u64)> {
        let (lo, hi) = (
            (self.ftick - self.gap).max(1),
            self.ftick.min(hor as i64 - 1),
        );
        (si == 1 && self.ctx.fit_on_next_update && self.ctx.dodge_first_update_tick && lo <= hi)
            .then_some((lo as u64, hi as u64))
    }

    fn roll_nd(
        &self,
        sc: &mut Arena,
        pfx: Option<(&NoDodge, usize)>,
        (lim, keep_j): (u64, bool),
        prof: Option<&[bool]>,
    ) -> NoDodge {
        let (mut path, mut ticks, mut balls, lo) = match pfx {
            Some((full, h)) => (
                full.0[..=h].to_vec(),
                full.1[..=h].to_vec(),
                full.2[..=h].to_vec(),
                h as u64 + 1,
            ),
            None => (vec![self.st], vec![self.now], vec![self.ball], 1),
        };
        if lo <= lim {
            seed_arena(
                sc,
                Some(*balls.last().unwrap()),
                *path.last().unwrap(),
                *ticks.last().unwrap(),
            );
            for step in lo..=lim {
                let mut ctl = self.base;
                ctl.boost = self.boost_at(prof, step);
                if !keep_j {
                    ctl.jump = false;
                }
                step_arena::<false>(sc, ctl);
                path.push(*sc.get_car_state(0));
                ticks.push(sc.tick_count());
                balls.push(*sc.get_ball_state());
            }
        }
        (path, ticks, balls)
    }

    fn run_with(
        &self,
        sc: &mut Arena,
        nd: &NoDodge,
        prof: Option<&[bool]>,
        (dt, hor, cancel): (u64, u64, f32),
    ) -> Vec<CarState> {
        let res = dt as usize - 1;
        let held = nd.0[res].prev_controls().jump;
        if held && res == 0 {
            return Vec::new();
        }
        let sidx = if held { res - 1 } else { res };
        let (scar, steps) = (nd.0[sidx], (hor - dt + 1) as usize + usize::from(held));
        let can_b = self.base.boost || prof.is_some_and(|p| p.iter().any(|&b| b));
        let rel_ctl = |t: u64| {
            let mut c = self.base;
            (c.boost, c.jump) = (self.boost_at(prof, t), false);
            c
        };
        let post_ctl = |tick: u64, fy: f32| {
            let mut c = self.base;
            c.boost = self.boost_at(prof, tick);
            if tick == dt {
                (c.jump, c.pitch, c.yaw, c.roll) = (true, self.pitch, self.yaw, 0.0);
            } else {
                (c.jump, c.pitch) = (false, cancel * fy.signum());
            }
            c
        };
        let push_c = |out: &mut Vec<CarState>, mut st: CarState| {
            st.phys.ang_vel = clamp_omega(st.phys.ang_vel);
            out.push(st);
        };
        let nbj = (steps, can_b, true);
        if let Some(mut fast) = FreeAirGuard::try_new(&scar, self.cfg, Some(&nd.2[sidx]), nbj)
            && (!held || fast.step::<false>(rel_ctl(res as u64)))
        {
            let mut after = Vec::with_capacity((hor - dt + 1) as usize);
            if (dt..=hor).all(|t| {
                fast.step::<false>(post_ctl(t, fast.car.state.flip_rel_torque.y)) && {
                    push_c(&mut after, fast.car.state);
                    true
                }
            }) {
                return after;
            }
        }
        seed_arena(sc, Some(nd.2[sidx]), scar, nd.1[sidx]);
        if held {
            step_arena::<false>(sc, rel_ctl(res as u64));
        }
        if sc.get_car_state(0).is_on_ground() {
            return Vec::new();
        }
        let mut after = Vec::with_capacity((hor - dt + 1) as usize);
        for t in dt..=hor {
            step_arena::<false>(sc, post_ctl(t, sc.get_car_state(0).flip_rel_torque.y));
            push_c(&mut after, *sc.get_car_state(0));
        }
        after
    }

    fn first_err(
        &self,
        pre: &[CarState],
        after: Option<&[CarState]>,
        dt: u64,
        lo: u64,
        hi: u64,
    ) -> Option<(u64, f32)> {
        let mut best: Option<(u64, f32)> = None;
        for tb in lo..=hi {
            let st = match after {
                Some(a) if tb >= dt => &a[(tb - dt) as usize],
                _ => &pre[tb as usize],
            };
            let err = pos_vel_err(st, self.fresh[0].1, self.fresh[0].2);
            if best.is_none_or(|(_, e)| err < e - 1e-4) {
                best = Some((tb, err));
            }
        }
        best
    }

    fn eval_at(&self, si: usize, nd: &NoDodge, after: Option<&[CarState]>, dt: u64) -> f32 {
        let sec = self.fresh[si];
        let end = after.map_or(&nd.0[sec.0 as usize], |a| a.last().unwrap());
        let mut err = pos_vel_err(end, sec.1, sec.2);
        if let Some((lo, hi)) = self.win(si, sec.0) {
            err += self
                .first_err(&nd.0, after, dt, lo, hi)
                .map_or(0.0, |(_, x)| x);
        }
        err
    }

    fn search_profile(
        &self,
        sc: &mut Arena,
        prof: Option<&[bool]>,
    ) -> Option<(usize, u64, f32, bool, NoDodge, Option<NoDodge>)> {
        let full = self.roll_nd(sc, None, (self.max_h, true), prof);
        let rel_opt = self
            .base
            .jump
            .then(|| self.roll_nd(sc, None, (self.max_h, false), prof));
        let mut chosen = None;
        for si in 1..self.fresh.len() {
            let hor = self.fresh[si].0;
            let eval_nd = |nd: &NoDodge| self.eval_at(si, nd, None, hor + 1);
            let nd_err = rel_opt
                .as_ref()
                .map_or_else(|| eval_nd(&full), |r| eval_nd(&full).min(eval_nd(r)));
            let s0 = if si == 1 {
                1
            } else {
                self.fresh[si - 1].0.saturating_sub(2).max(1)
            };
            let mut search_nd = |nd: &NoDodge| -> Option<(u64, f32)> {
                let mut best: Option<(u64, f32)> = None;
                for dt in s0..=hor {
                    let after = self.run_with(sc, nd, prof, (dt, hor, 0.0));
                    if after.is_empty() {
                        continue;
                    }
                    let err = self.eval_at(si, nd, Some(&after), dt);
                    if err.is_finite() && best.is_none_or(|(_, e)| err < e - 1e-4) {
                        best = Some((dt, err));
                    }
                }
                best
            };
            let best = search_nd(&full);
            let fbeats = best.is_some_and(|(_, e)| e < nd_err - 1.0);
            let rbest = rel_opt
                .as_ref()
                .filter(|_| !fbeats || best.is_some_and(|(_, e)| e > 5.0))
                .and_then(&mut search_nd);
            if let Some((rdt, rerr)) = rbest
                && rerr < nd_err - 1.0
                && ((!fbeats && rerr < 12.0)
                    || best.is_some_and(|(_, ferr)| rerr < ferr * 0.50 && rerr < ferr - 3.0))
            {
                chosen = Some((si, rdt, rerr, true));
                break;
            }
            if let Some((dt, berr)) = best
                && berr < nd_err - 1.0
            {
                chosen = Some((si, dt, berr, false));
                break;
            }
        }
        chosen.map(|(si, dt, err, ur)| (si, dt, err, ur, full, rel_opt))
    }

    fn pick_hold(
        &self,
        sc: &mut Arena,
        (si, dt, used_rel): (usize, u64, bool),
        ab: Option<&[bool]>,
        full: NoDodge,
        rel_opt: Option<NoDodge>,
    ) -> (NoDodge, Option<u64>) {
        let Some(rel_nd) = rel_opt else {
            return (full, None);
        };
        let jt = u64::from(self.st.jump_ticks);
        let (min_o, max_h) = (
            3u64.saturating_sub(jt),
            dt.saturating_sub(2).min(24u64.saturating_sub(jt)),
        );
        if used_rel {
            return (rel_nd, None);
        }
        if dt < 2 || max_h <= min_o {
            return (full, None);
        }
        let sec = self.fresh[si];
        let win = self.win(si, sec.0);
        let score_pre = |sc: &mut Arena, pre: &NoDodge| -> Option<f32> {
            let after = self.run_with(sc, pre, ab, (dt, sec.0, 0.0));
            let mut err = pos_vel_err(after.last()?, sec.1, sec.2);
            if let Some((lo, hi)) = win {
                let f0 = self.fresh[0];
                let bf = (lo..=hi).fold(f32::INFINITY, |m, tb| {
                    let st = if tb < dt {
                        &pre.0[tb as usize]
                    } else {
                        &after[(tb - dt) as usize]
                    };
                    m.min(pos_vel_err(st, f0.1, f0.2))
                });
                if bf.is_finite() {
                    err += bf;
                }
            } else {
                for u in &self.fresh[1..si] {
                    if u.0 < dt {
                        err += pos_vel_err(&pre.0[u.0 as usize], u.1, u.2);
                    }
                }
            }
            err.is_finite().then_some(err)
        };
        let e0 = score_pre(sc, &rel_nd);
        let mut best_h: Option<(u64, f32)> = None;
        for h in (min_o + 1)..=max_h {
            let pfx = Some((&full, (h as usize).min(dt as usize)));
            let pre_h = self.roll_nd(sc, pfx, (dt, false), ab);
            if let Some(e) = score_pre(sc, &pre_h)
                && best_h.is_none_or(|(_, b)| e < b - 1e-4)
            {
                best_h = Some((h, e));
            }
        }
        let pick = match (e0, best_h) {
            (None, Some(_)) => true,
            (Some(x), Some((_, eh))) => eh < x - 0.5 && eh < x * 0.85,
            _ => false,
        };
        if pick && let Some((h, _)) = best_h {
            let pfx = Some((&full, (h as usize).min(self.max_h as usize)));
            (self.roll_nd(sc, pfx, (self.max_h, false), ab), Some(h))
        } else {
            (full, None)
        }
    }
}

/// Fits an airborne dodge start tick and pitch cancel against the next two updates.
pub(in crate::infer) fn fit_dodge_start(
    ctx: FitContext,
    q: &FitQuery,
    scratch: &mut Arena,
    car_shift: Option<i64>,
) -> Option<DodgePlan> {
    let frames = ctx.frames;
    if q.car.body.angular_velocity_raw.as_ref()?.frame.get() != q.index
        || (q.state.is_on_ground() && !q.state.is_jumping)
        || raw_u8(&q.car.inputs.dodge_active_raw).is_some_and(|v| v % 2 == 1)
    {
        return None;
    }
    let same = same_car(q.car);
    let (act_frame, torque) =
        ctx.find_dodge_activation(q.index, q.car, ctx.timeline(q.index), |_| true)?;
    for g in q.index + 1..act_frame {
        let other = frames[g].cars.iter().find(&same)?;
        if other
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.frame.get() == g)
        {
            return None;
        }
    }
    let origin = ctx.timeline(q.index) - q.ticks_before as i64;
    let (mut fresh, mut fframes): (Vec<FreshItem>, Vec<usize>) = (Vec::new(), Vec::new());
    for g in act_frame..frames.len() {
        if ctx.timeline(g) - origin > 64 {
            break;
        }
        let Some(other) = ctx.car_at(g, &same) else {
            break;
        };
        let Some((pos, vel, ang)) = fresh_pvw(other, g) else {
            continue;
        };
        let (chain, med, gap) = ctx.before_raw(q.car.life, g)?;
        let before = if fresh.is_empty() {
            chain.or(med).map_or(gap as f32 / 2.0, |t| t as f32)
        } else {
            let Some(b) = chain else {
                continue;
            };
            b as f32
        };
        let tick = (ctx.timeline(g) - before.round().max(0.0) as i64) - origin;
        if !(1..=45).contains(&tick) {
            break;
        }
        if fresh
            .last()
            .is_some_and(|&(prev, ..)| (tick as u64) <= prev)
        {
            continue;
        }
        fresh.push((tick as u64, pos, vel, ang));
        fframes.push(g);
        if fresh.len() == 4 {
            break;
        }
    }
    if fresh.len() < 2 {
        return None;
    }
    let (tick_b, first_frame) = (fresh[0].0, fframes[0]);
    let max_h = fresh.iter().map(|&(t, ..)| t).max().unwrap();
    let (pitch, yaw) = dodge_pitch_yaw(torque)?;
    let mut start = *q.state;
    if !start.has_flip_or_jump() {
        (
            start.has_flipped,
            start.has_double_jumped,
            start.air_time_since_jump,
        ) = (false, false, 0.05);
    }
    start.has_jumped = true;
    if !q.state.is_jumping {
        (start.is_jumping, start.air_time_since_jump) =
            (false, start.air_time_since_jump.max(0.05));
    }
    let mut base = *q.controls;
    base.jump = q.state.is_jumping && q.controls.jump;
    let ftick = ctx.timeline(first_frame) - origin;
    let gap = (ctx.timeline(first_frame) - ctx.timeline(first_frame.saturating_sub(1))).max(4);
    let env = DodgeEnv {
        ctx,
        st: start,
        ball: q.ball,
        base,
        now: q.now,
        pitch,
        yaw,
        cfg: q.hitbox.config(),
        fresh: &fresh,
        max_h,
        ftick,
        gap,
    };

    let base_fit = env.search_profile(scratch, None);
    let sh_boost = car_shift
        .filter(|&s| s >= WIDE_MIN_SHIFT && q.state.boost > 0.0)
        .and_then(|bs| {
            let wb = Some((origin, (bs + 18).min(44)));
            let entries =
                control_entries_wide(ctx, q.index, *fframes.last().unwrap(), q.car, false, wb);
            let prof: Vec<bool> = (1..=max_h)
                .map(|step| {
                    let j = entries.partition_point(|e| e.1 + bs < origin + step as i64);
                    if j > 0 && entries[j - 1].1 + bs >= origin {
                        entries[j - 1].5
                    } else {
                        base.boost
                    }
                })
                .collect();
            prof.iter().any(|&b| b != base.boost).then_some(prof)
        });
    let mut use_sh = false;
    let (si, mut dt, _, ur, full_nd, rel_nd) = if let Some(ref prof) = sh_boost {
        let sh_fit = env.search_profile(scratch, Some(prof));
        let adopt = match (&base_fit, &sh_fit) {
            (None, Some((_, _, se, ..))) => *se < 15.0,
            (Some((bi, _, be, ..)), Some((si, _, se, ..))) => {
                if si == bi {
                    *se < *be - 1.0 && *se < *be * 0.85
                } else {
                    *se < *be - 5.0 && *se < *be * 0.50
                }
            }
            _ => false,
        };
        if adopt {
            use_sh = true;
            sh_fit?
        } else {
            base_fit?
        }
    } else {
        base_fit?
    };
    let ab = use_sh.then_some(sh_boost.as_deref()).flatten();
    let sec = fresh[si];
    let (hor, win) = (sec.0, env.win(si, sec.0));
    let (nd, hold_offset) = env.pick_hold(scratch, (si, dt, ur), ab, full_nd, rel_nd);

    let any_b = base.boost || ab.is_some_and(|p| p.iter().any(|&b| b));
    if !any_b
        && let Some(&third) = fresh.get(si + 1)
        && third.0 > hor
    {
        let sc2 = |a: &[CarState], d: u64| {
            a.get(hor.checked_sub(d)? as usize)
                .map(|e| pos_vel_err(e, sec.1, sec.2))
                .filter(|e| e.is_finite())
        };
        let ba3 = env.run_with(scratch, &nd, ab, (dt, third.0, 0.0));
        let fe = |a: &[_], d| {
            win.and_then(|(lo, hi)| env.first_err(&nd.0, Some(a), d, lo, hi).map(|x| x.0))
        };
        if let Some(end3) = ba3.last()
            && !end3.is_on_ground()
            && !end3.wheels_with_contact().iter().any(Option::is_some)
            && let Some(be2) = sc2(&ba3, dt)
        {
            let btb = fe(&ba3, dt);
            let (bdef, be3, bxy3) = (
                dt > tick_b,
                pos_vel_err(end3, third.1, third.2),
                (end3.phys.pos - third.1).truncate().length(),
            );
            if be3.is_finite() && be3 < 40.0 && bxy3 < 25.0 && be3 > 1.5 {
                let min_dt = hold_offset.map_or(1, |h| h + 2);
                let (mut bdt, mut best_e3) = (dt, be3);
                for cdt in dt.saturating_sub(2).max(min_dt)..=(dt + 2).min(hor) {
                    if cdt == dt || (cdt > tick_b) != bdef {
                        continue;
                    }
                    let a3 = env.run_with(scratch, &nd, ab, (cdt, third.0, 0.0));
                    let Some(ce3) = a3.last() else { continue };
                    if ce3.is_on_ground() || ce3.wheels_with_contact().iter().any(Option::is_some) {
                        continue;
                    }
                    let Some(ce2) = sc2(&a3, cdt) else { continue };
                    if ce2 > be2 + 0.8 || btb.is_some_and(|b| fe(&a3, cdt) != Some(b)) {
                        continue;
                    }
                    let e3 = pos_vel_err(ce3, third.1, third.2);
                    if e3.is_finite() && e3 < be3 - 1.5 && e3 < be3 * 0.75 && e3 < best_e3 - 1e-4 {
                        (bdt, best_e3) = (cdt, e3);
                    }
                }
                dt = bdt;
            }
        }
    }

    let mut deferred = dt > tick_b;
    let cancel = refine_cancel(|c| {
        env.run_with(scratch, &nd, ab, (dt, hor, c))
            .last()
            .map_or(f32::INFINITY, |e| (e.phys.ang_vel - sec.3).length())
    })?;
    let mut first_upd = None;
    let (lo, hi) = ((ftick - gap).max(1), ftick.min(hor as i64 - 1));
    if ctx.dodge_first_update_tick && lo <= hi && dt <= hi as u64 {
        let after = env.run_with(scratch, &nd, ab, (dt, hor, cancel));
        if !after.is_empty()
            && let Some((tb, _)) = env.first_err(&nd.0, Some(&after), dt, lo as u64, hi as u64)
        {
            first_upd = Some((first_frame, (ftick - tb as i64).max(0) as u64, tb));
            deferred = dt > tb;
        }
    }
    Some(DodgePlan {
        activation_frame: act_frame,
        start_offset: dt,
        duration: match first_upd {
            Some((_, _, tb)) if !deferred => tb,
            _ if deferred => sec.0,
            _ => tick_b,
        },
        pitch,
        yaw,
        cancel,
        first_update: first_upd.map(|(f, b, _)| (f, b)),
        hold_offset,
    })
}
