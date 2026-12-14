//! Span-based airborne boost and throttle timing between consecutive car body updates.

use glam::Vec3A;
use replicar_format::{FrameIndex, PlayerIndex};
use rocketsim::consts::{TICK_TIME, car as cc};
use rocketsim::{CarControls, CarState};

use super::updates as u;
use super::{FrameContext, LEAD_MIN_SHIFT, Simulator};
use crate::air::{self, AirControls};
use crate::decode::NetworkCar;

#[derive(Debug, Clone, Copy)]
pub(super) struct AirBoostSchedule {
    pub(super) player: PlayerIndex,
    pub(super) end_tick: u64,
    initial: bool,
    switches: [(u64, bool); 2],
    switch_count: usize,
}

impl AirBoostSchedule {
    fn value_at(&self, t: u64) -> bool {
        self.switches[..self.switch_count]
            .iter()
            .fold(self.initial, |v, &(k, n)| if t >= k { n } else { v })
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AirThrottleSchedule {
    pub(super) player: PlayerIndex,
    pub(super) end_tick: u64,
    initial: f32,
    switch: Option<(u64, f32)>,
}

impl AirThrottleSchedule {
    fn value_at(&self, t: u64) -> f32 {
        self.switch
            .filter(|&(k, _)| t >= k)
            .map_or(self.initial, |(_, v)| v)
    }
}

type AirPhysics = (f32, f32, f32, f32);
fn air_physics(arena: &rocketsim::Arena) -> AirPhysics {
    let m = &arena.get_config().mutators;
    (
        m.gravity.z,
        m.boost_accel_ground,
        m.boost_used_per_second,
        m.jump_accel,
    )
}

fn sim_air_linear(
    st: &CarState,
    jh: bool,
    bov: Option<bool>,
    axes: &[(Vec3A, Vec3A)],
    (bs, ts): (&[bool], &[f32]),
    (gz, ba, bups, ja): AirPhysics,
) -> (Vec3A, Vec3A, f32) {
    let (mut pos, mut vel, mut amt) = (st.phys.pos, st.phys.vel, st.boost);
    let (mut bst, mut btime) = bov.map_or((st.is_boosting, st.boosting_time), |b| (b, 0.0));
    let (mut jmp, mut jticks, mut jbroken) = (st.is_jumping, st.jump_ticks, st.jump_hold_broken);
    let (mut flp, mut ftime) = (st.is_flipping, st.flip_time);
    let cap = |v: &mut Vec3A| {
        let s = v.length();
        when!(s > cc::MAX_SPEED => *v *= cc::MAX_SPEED / s);
    };
    for (i, &(fwd, up)) in axes.iter().enumerate() {
        cap(&mut vel);
        if flp
            && (cc::flip::Z_DAMP_START..=cc::flip::TORQUE_TIME).contains(&ftime)
            && (vel.z < 0.0 || ftime < cc::flip::Z_DAMP_END)
        {
            let dv = (-vel.z) * cc::flip::Z_DAMP_120;
            when!(dv.abs() >= cc::flip::Z_DAMP_MIN_SPEED => vel.z += dv);
        }
        jticks += 1;
        if jmp {
            jbroken |= !jh;
            jmp =
                jticks <= cc::jump::MIN_TICKS || (!jbroken && jh && jticks <= cc::jump::MAX_TICKS);
            if jmp {
                vel += up * (ja * TICK_TIME);
            } else {
                jticks = 1;
            }
        }
        if flp {
            let still = st.has_flipped && ftime < cc::flip::TORQUE_TIME;
            (flp, ftime) = (still, if still { ftime + TICK_TIME } else { TICK_TIME });
        } else {
            ftime += TICK_TIME;
        }
        let thr_s = if bst { 1.0 } else { ts[i].clamp(-1.0, 1.0) };
        when!(thr_s != 0.0 => vel += fwd * (cc::drive::THROTTLE_AIR_ACCEL * thr_s * TICK_TIME));
        let mut apply = false;
        if bst {
            amt = (amt - bups * TICK_TIME).max(0.0);
            if amt == 0.0 || (!bs[i] && btime >= cc::boost::MIN_TIME) {
                (bst, btime) = (false, 0.0);
            } else {
                apply = true;
            }
        } else if bs[i] && amt > 0.0 {
            (bst, apply) = (true, true);
        } else {
            (bst, btime) = (false, 0.0);
        }
        when!(apply => { btime += TICK_TIME; vel += fwd * (ba * TICK_TIME); });
        vel.z += gz * TICK_TIME;
        pos += vel * TICK_TIME;
    }
    cap(&mut vel);
    (pos, vel, amt)
}

type BoostCand = (bool, [(usize, bool); 2], usize, f32, f32);
fn bc_at((init, sw, n, _, _): BoostCand, t: usize) -> bool {
    sw[..n]
        .iter()
        .fold(init, |v, &(k, x)| if t >= k { x } else { v })
}

type Pv = (Vec3A, Vec3A);
type FitCtx<'a> = (
    &'a CarState,
    bool,
    Vec<Pv>,
    AirPhysics,
    Pv,
    (Vec<bool>, Vec<f32>),
    f32,
);
fn fit_cost(fc: &FitCtx<'_>, bo: Option<bool>, bs: &[bool], ts: &[f32]) -> (f32, f32) {
    let (p, v, b) = sim_air_linear(fc.0, fc.1, bo, &fc.2, (bs, ts), fc.3);
    ((p - fc.4.0).length() + 0.1 * (v - fc.4.1).length(), b)
}

fn any_action_rose(o: &NetworkCar, p: &NetworkCar, f: FrameIndex) -> bool {
    let (oi, pi) = (&o.inputs, &p.inputs);
    u::rose(&oi.jump_active_raw, &pi.jump_active_raw, f)
        || u::rose(&oi.double_jump_active_raw, &pi.double_jump_active_raw, f)
        || u::rose(&oi.dodge_active_raw, &pi.dodge_active_raw, f)
}

fn fresh_pv(c: &NetworkCar, f: FrameIndex) -> Option<(Vec3A, Vec3A)> {
    let (p, v) = (
        u::fvec(&c.body.position, f)?,
        u::fvec(&c.body.linear_velocity, f)?,
    );
    u::fresh(&c.body.rotation, f)?;
    Some((p, v))
}

macro_rules! drive_air_schedules {
    ($self:expr, $t:expr, $vec:ident, $field:ident) => {{
        $self.$vec.retain(|s| s.end_tick >= $t);
        for i in 0..$self.$vec.len() {
            let (s, slot) = ($self.$vec[i], $self.$vec[i].player.get());
            skip_if!(
                $self.st(slot).is_on_ground()
                    || $self.gs.iter().any(|(p, g)| *p == s.player && !g.jump_only)
            );
            $self.edit_ctl(slot, |c| c.$field = s.value_at($t));
        }
    }};
}

impl Simulator<'_, '_> {
    pub(super) fn drive_air_boost_schedules(&mut self, sim_tick: u64) {
        drive_air_schedules!(self, sim_tick, ab, boost);
    }
    pub(super) fn drive_air_throttle_schedules(&mut self, sim_tick: u64) {
        drive_air_schedules!(self, sim_tick, at, throttle);
    }

    pub(super) fn plan_air_bt(&mut self, ctx: &FrameContext, car: &NetworkCar, p: PlayerIndex) {
        let_or!(Some(ticks) = self.ticks => return);
        let (slot, now) = (p.get(), self.now());
        let (st, ctl) = (*self.st(slot), *self.ctl(slot));
        let early_pend = self.early.iter().any(|e| e.player == p && e.tick > now);
        let zflip = st.is_flipping
            && st.flip_rel_torque == Vec3A::ZERO
            && st.flip_time < cc::flip::TORQUE_TIME;
        bail_if!(u::off_air(&st) || self.plans_dodge(p) || early_pend || self.has_nj_sched(p, now));
        bail_if!(zflip || fresh_pv(car, ctx.index).is_none());
        let (f, fs) = (ctx.index.get(), &self.network.frames);
        let find_c = |k: usize| {
            fs[k]
                .cars
                .iter()
                .find(|c| c.life == car.life && c.player == car.player)
        };
        let gap_a = if f == 0 {
            ctx.gap as i64
        } else {
            (self.tick_at(f) - self.tick_at(f - 1)).max(0)
        };
        let t_a = self.tick_at(f) - u::tb_raw(ticks, car.life, f, gap_a);
        let shift = self.last_shift.get(&car.life).copied().unwrap_or(0);
        let is_lead = self.has_lead_majority(car.life) && shift >= LEAD_MIN_SHIFT;
        bail_if!(is_lead && self.has_def(car.life));
        let (mut end, mut prev_c, mut jump_rel) = (None, car, false);
        for g in f + 1..=(f + 24).min(fs.len() - 1) {
            bail_if!(!u::active(&fs[g]) || self.withheld_at(g));
            let_or!(Some(other) = find_c(g) => return);
            let gf = u::fi(g);
            when!(!is_lead => { bail_if!(any_action_rose(other, prev_c, gf)); jump_rel |= u::feven(&other.inputs.jump_active_raw, gf); });
            prev_c = other;
            if_let!(Some((p_b, v_b)) = fresh_pv(other, gf) => {
                let gg = (self.tick_at(g) - self.tick_at(g - 1)).max(0);
                end = Some((g, other, p_b, v_b, self.tick_at(g) - u::tb_raw(ticks, other.life, g, gg)));
                break;
            });
        }
        let_or!(Some((g, end_c, p_b, v_b, t_b)) = end => return);
        let total_i = t_b - t_a;
        bail_if!(!(2..=60).contains(&total_i) || p_b.z < 25.0);
        let (total, end_bf) = (total_i as usize, u::fresh(&end_c.boost, u::fi(g)).copied());
        bail_if!(end_bf.is_some_and(|b| b > st.boost + 1.0));
        let back = if is_lead { shift + 10 } else { 6 };
        let mut w_lo = f;
        while w_lo > 0
            && w_lo > f.saturating_sub(32)
            && self.tick_at(w_lo - 1) >= t_a - back
            && find_c(w_lo - 1).is_some()
        {
            w_lo -= 1;
        }
        let g1 = g + 1 < fs.len() && u::active(&fs[g + 1]) && !self.withheld_at(g + 1);
        let mut w_hi = if g1 && find_c(g + 1).is_some() {
            g + 1
        } else {
            g
        };
        when!(is_lead => { let mx = t_b - shift + 10; while w_hi > w_lo && self.tick_at(w_hi) > mx { w_hi -= 1; } });
        let (mut trans, mut prev_raw, mut first_on, mut last_on) = (0u32, None::<u8>, None, None);
        let (mut prev_wc, c0) = (None::<&NetworkCar>, ctl.throttle.clamp(-1.0, 1.0));
        let (mut thr_vals, mut min_t, mut max_t) = (Vec::<f32>::new(), c0, c0);
        for idx in w_lo..=w_hi {
            let_or!(Some(other) = find_c(idx) => continue);
            if is_lead {
                let (idx_f, eff_t) = (u::fi(idx), self.tick_at(idx) + shift);
                when!(eff_t >= t_a - 4 && eff_t <= t_b + 4 => {
                    bail_if!(prev_wc.is_some_and(|p| any_action_rose(other, p, idx_f)));
                    jump_rel |= u::feven(&other.inputs.jump_active_raw, idx_f);
                });
                prev_wc = Some(other);
            }
            let raw = u::raw_v(&other.inputs.boost_active_raw);
            let on = raw % 2 == 1;
            first_on.get_or_insert(on);
            last_on = Some(on);
            if_let!(Some(prev) = prev_raw, raw != prev => { let d = u32::from(raw.wrapping_sub(prev)); trans += if d <= 6 { d } else { 2 }; });
            prev_raw = Some(raw);
            let thr = u::network_controls(other).throttle.clamp(-1.0, 1.0);
            (min_t, max_t) = (min_t.min(thr), max_t.max(thr));
            when!(thr_vals.last().is_none_or(|&p| (p - thr).abs() > 1e-3) => thr_vals.push(thr));
        }
        let same_g_b = !is_lead && u::fresh(&end_c.inputs.boost_active_raw, u::fi(g)).is_some();
        let jump_held =
            if !st.is_jumping || st.jump_hold_broken || st.jump_ticks >= cc::jump::MAX_TICKS {
                false
            } else if ctl.jump && !jump_rel && !self.has_lead_rel(slot) {
                true
            } else {
                return;
            };
        let boost_ev = st.boost > 0.0 && (trans > 0 || st.is_boosting != ctl.boost);
        let thr_ev = !boost_ev
            && !st.is_jumping
            && !st.is_flipping
            && !ctl.boost
            && !st.is_boosting
            && (max_t - min_t) >= 0.25;
        bail_if!((!boost_ev && !thr_ev) || self.may_touch(slot, v_b, total as u64));
        let (mut base_b, mut base_t) = (vec![ctl.boost; total], vec![ctl.throttle; total]);
        let mut sws: Vec<(i64, bool, f32)> = Vec::new();
        let range = if is_lead {
            w_lo..(g + 5).min(fs.len())
        } else {
            f + 1..g
        };
        for m in range {
            let_or!(Some(other) = find_c(m) => continue);
            let gm = if m == 0 {
                4
            } else {
                self.tick_at(m) - self.tick_at(m - 1)
            };
            let at = if is_lead {
                self.tick_at(m) - 2 - gm / 2 + shift - t_a
            } else {
                self.tick_at(m) - u::tb_raw(ticks, other.life, m, gm.max(0)) - t_a
            };
            if_let!(Some(next) = (at > 0 && (at as usize) < total).then(|| u::network_controls(other)) => sws.push((at, next.boost, next.throttle)));
        }
        when!(is_lead => sws.sort_by_key(|s| s.0));
        for (at, b, thr) in sws {
            base_b[at as usize..].fill(b);
            base_t[at as usize..].fill(thr);
        }
        let axes = self.span_axes(p, (&st, &ctl), (now, total));
        let phys = air_physics(&self.arena);
        let mut fc: FitCtx<'_> = (
            &st,
            jump_held,
            axes,
            phys,
            (p_b, v_b),
            (base_b, base_t),
            0.0,
        );
        fc.6 = fit_cost(&fc, None, &fc.5.0, &fc.5.1).0;
        bail_if!(!fc.6.is_finite());
        let meta = (is_lead, same_g_b, trans, first_on, last_on, end_bf);
        if boost_ev {
            self.fit_boost_span(&fc, (p, now, ctl.boost), meta);
        } else {
            self.fit_throttle_span(&fc, (p, now, c0), &thr_vals);
        }
    }

    fn fit_boost_span(
        &mut self,
        fc: &FitCtx<'_>,
        (player, now, ctl_b): (PlayerIndex, u64, bool),
        meta: (bool, bool, u32, Option<bool>, Option<bool>, Option<f32>),
    ) {
        let ((is_lead, same_g_b, trans, first_on, last_on, end_bf), total) = (meta, fc.5.0.len());
        let (mut buf, mut best) = (vec![false; total], None::<BoostCand>);
        let mut eval = |init: bool, sw: [(usize, bool); 2], n: usize| {
            let meta = (init, sw, n, f32::INFINITY, f32::INFINITY);
            for (t, s) in buf.iter_mut().enumerate() {
                *s = bc_at(meta, t);
            }
            let (raw, b1) = fit_cost(fc, None, &buf, &fc.5.1);
            bail_if!(!raw.is_finite());
            let tie = if is_lead {
                0.0
            } else {
                end_bf.map_or(0.0, |b| 0.01 * (b1 - b).abs())
            };
            let cand = (init, sw, n, raw, raw + 0.02 * n as f32 + tie);
            when!(best.is_none_or(|b| cand.4 < b.4 - 1e-4) => best = Some(cand));
        };
        eval(false, [(0, false); 2], 0);
        eval(true, [(0, false); 2], 0);
        if trans >= 2 {
            for init in [false, true] {
                for k1 in 1..total {
                    eval(init, [(k1, !init), (0, false)], 1);
                }
                for k1 in 1..total {
                    (k1 + 1..total).for_each(|k2| eval(init, [(k1, !init), (k2, init)], 2));
                }
            }
        } else {
            let (first, last) = (
                first_on.unwrap_or(fc.0.is_boosting),
                last_on.unwrap_or(ctl_b),
            );
            let mut try_dir = |from: bool, to: bool| when!(from != to => (1..total).for_each(|k| eval(from, [(k, to), (0, false)], 1)));
            try_dir(first, last);
            when!(fc.0.is_boosting != first || ctl_b != last => { try_dir(fc.0.is_boosting, last); try_dir(fc.0.is_boosting, ctl_b); });
        }
        if_let!(Some(b) = best, b.3 < 12.0 && (b.3 < fc.6 - 0.15 || (same_g_b && b.3 <= fc.6 + 0.01)) => {
            let mut switches = [(0u64, false); 2];
            for i in 0..b.2 { switches[i] = (now + b.1[i].0 as u64 + 1, b.1[i].1); }
            when!(!fc.5.0.iter().enumerate().all(|(t, &v)| bc_at(b, t) == v) => self.diag.air_boost_switches += 1);
            self.ab.push(AirBoostSchedule { player, end_tick: now + total as u64, initial: b.0, switches, switch_count: b.2 });
        });
    }

    fn fit_throttle_span(
        &mut self,
        fc: &FitCtx<'_>,
        (player, now, c0): (PlayerIndex, u64, f32),
        tv: &[f32],
    ) {
        let (total, mut pairs) = (fc.5.1.len(), Vec::<(f32, f32)>::new());
        fn push_p(pairs: &mut Vec<(f32, f32)>, a: f32, b: f32) {
            when!((b - a).abs() >= 0.25 && !pairs.iter().any(|&(x, y)| (x - a).abs() < 1e-3 && (y - b).abs() < 1e-3) => pairs.push((a, b)));
        }
        tv.windows(2)
            .filter(|w| (w[1] - w[0]).abs() >= 0.25)
            .for_each(|w| pairs.push((w[0], w[1])));
        if_let!((Some(&first), Some(&last)) = (tv.first(), tv.last()) => push_p(&mut pairs, first, last));
        if_let!(Some(&last) = tv.last() => push_p(&mut pairs, c0, last));
        let (mut cand_t, mut best) = (
            vec![0.0f32; total],
            None::<(f32, f32, Option<(usize, f32)>, f32)>,
        );
        for (t0, t1) in pairs {
            for k in 0..=total {
                cand_t[..k].fill(t0);
                cand_t[k..].fill(t1);
                let (raw, _) = fit_cost(fc, Some(false), &fc.5.0, &cand_t);
                skip_if!(!raw.is_finite());
                let (init, sw, pen) = if k == 0 {
                    (t1, None, 0.0)
                } else if k == total {
                    (t0, None, 0.0)
                } else {
                    (t0, Some((k, t1)), 0.005)
                };
                let score = raw + pen;
                when!(best.is_none_or(|b| score < b.3 - 1e-4) => best = Some((raw, init, sw, score)));
            }
        }
        if_let!(Some((raw, initial, sw, _)) = best, raw < 5.0 && raw < fc.6 - 0.02 => {
            self.diag.air_throttle_switches += 1;
            self.at.push(AirThrottleSchedule { player, end_tick: now + total as u64, initial, switch: sw.map(|(k, v)| (now + k as u64 + 1, v)) });
        });
    }

    fn span_axes(
        &self,
        p: PlayerIndex,
        (st, ctl): (&CarState, &CarControls),
        (now, total): (u64, usize),
    ) -> Vec<(Vec3A, Vec3A)> {
        let (mut segs, tot_u) = (Vec::<(AirControls, u32)>::new(), total as u64);
        if_let!(Some(sched) = self.as_.iter().rev().find(|s| s.player == p && s.end_tick >= now + tot_u), !sched.entries.is_empty() => {
            let mut cov = 0u64;
            for (i, &(st_t, air)) in sched.entries.iter().enumerate() {
                brk_if!(cov >= tot_u);
                let next_t = sched.entries.get(i + 1).map_or(now + tot_u + 1, |e| e.0);
                let (lo, hi) = (st_t.max(now + 1 + cov), next_t.min(now + tot_u + 1));
                when!(hi > lo => { let n = (hi - lo) as u32; segs.push((air, n)); cov += u64::from(n); });
            }
            when!(cov != tot_u => segs.clear());
        });
        when!(segs.is_empty() => segs.push((AirControls { pitch: ctl.pitch, yaw: ctl.yaw, roll: ctl.roll }, total as u32)));
        let (rm, w) = (st.phys.rot_mat, st.phys.ang_vel);
        if st.is_flipping {
            let fk = air::FlipKinematics {
                is_flipping: true,
                has_flipped: st.has_flipped,
                flip_time: st.flip_time,
                flip_rel_torque: st.flip_rel_torque,
            };
            air::fly_flip_axes(rm, w, &segs, fk)
        } else {
            air::fly_locked_axes(
                rm,
                w,
                &segs,
                air::state_pitch_lock_ticks(st.flip_time, false, st.has_flipped),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3A;
    use rocketsim::{Arena, ArenaConfig, BallState, GameMode, Team};

    type JumpFlipSpec = (Option<u32>, Option<(f32, [f32; 3])>, u32);
    fn run_case(
        (p0, v0): ([f32; 3], [f32; 3]),
        (rot, a0): (Mat3A, [f32; 3]),
        (boost, av, thr, held): (f32, [f32; 3], f32, bool),
        jf: JumpFlipSpec,
        (bs, tol): (&[bool], (f32, f32)),
    ) {
        let mut s = CarState::default();
        let air = AirControls {
            pitch: av[0],
            yaw: av[1],
            roll: av[2],
        };
        (s.phys.pos, s.phys.vel, s.phys.rot_mat, s.phys.ang_vel) =
            (p0.into(), v0.into(), rot, a0.into());
        (s.flip_time, s.boost) = (1.0, boost);
        if_let!(Some(jt) = jf.0 => (s.has_jumped, s.is_jumping, s.jump_ticks, s.controls.jump) = (true, true, jt, true));
        let seg = [(air, bs.len() as u32)];
        let axes = if let Some((ft, frt)) = jf.1 {
            (
                s.has_jumped,
                s.has_flipped,
                s.is_flipping,
                s.flip_time,
                s.flip_rel_torque,
            ) = (true, true, true, ft, frt.into());
            let fk = air::FlipKinematics {
                is_flipping: true,
                has_flipped: true,
                flip_time: ft,
                flip_rel_torque: frt.into(),
            };
            air::fly_flip_axes(rot, a0.into(), &seg, fk)
        } else {
            air::fly_locked_axes(rot, a0.into(), &seg, jf.2)
        };
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.rng_seed = Some(0);
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, crate::hitbox::Hitbox::Octane.config());
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        arena.set_ball_state(ball);
        arena.seed_car_state(0, s);
        when!(jf.1.is_some() => arena.refresh_car_contacts(0));
        let (ts, mut ctl) = (vec![thr; bs.len()], CarControls::default());
        (ctl.pitch, ctl.yaw, ctl.roll, ctl.jump, ctl.throttle) =
            (air.pitch, air.yaw, air.roll, held, thr);
        for &b in bs {
            ctl.boost = b;
            arena.set_car_controls(0, ctl);
            arena.step_tick();
        }
        let rs = *arena.get_car_state(0);
        let (p, v, b) = sim_air_linear(&s, held, None, &axes, (bs, &ts), air_physics(&arena));
        let (ep, ev, eb) = (
            (p - rs.phys.pos).length(),
            (v - rs.phys.vel).length(),
            (b - rs.boost).abs(),
        );
        assert!(
            ep < tol.0 && ev < tol.1 && eb < 0.05,
            "err pos={ep} vel={ev} boost={eb}"
        );
    }

    #[test]
    fn sim_air_linear_matches_rocketsim_boost_and_latch() {
        let bs: Vec<bool> = (0..16).map(|t| (2..6).contains(&t)).collect();
        let rot = Mat3A::from_rotation_y(-0.4) * Mat3A::from_rotation_z(0.5);
        let jf = (None, None, air::pitch_lock_ticks(1.0));
        run_case(
            ([0.0, 0.0, 600.0], [800.0, 200.0, 300.0]),
            (rot, [0.5, -1.0, 1.5]),
            (35.0, [0.4, -0.3, 0.8], 0.0, false),
            jf,
            (&bs, (0.25, 1.0)),
        );
    }

    #[test]
    fn sim_air_linear_matches_rocketsim_fast_aerial_and_flip() {
        let b1: Vec<bool> = (0..12).map(|t| t >= 3).collect();
        let b2: Vec<bool> = (0..12).map(|t| t < 7).collect();
        let r1 = Mat3A::from_rotation_y(-0.35);
        let r2 = Mat3A::from_rotation_z(0.3);
        run_case(
            ([0.0, 0.0, 180.0], [700.0, 0.0, 320.0]),
            (r1, [0.0, -2.0, 0.0]),
            (50.0, [0.7, 0.0, 0.2], 1.0, true),
            (Some(16), None, 0),
            (&b1, (0.25, 1.0)),
        );
        run_case(
            ([0.0, 0.0, 400.0], [900.0, -100.0, 200.0]),
            (r2, [1.0, 3.0, -0.5]),
            (40.0, [0.6, -0.3, 0.5], 1.0, false),
            (None, Some((0.12, [-0.5, 0.866, 0.0])), 0),
            (&b2, (0.5, 1.5)),
        );
    }
}
