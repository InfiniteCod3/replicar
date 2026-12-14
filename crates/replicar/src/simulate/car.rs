//! One car's update in a frame: state, status holds, counter actions, and controls.

use std::ops::ControlFlow::{Break, Continue};

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::{AirControlSource, FrameIndex, GroundControlSource, PlayerIndex};
use rocketsim::{CarControls, CarState};

use super::updates as u;
use super::{EarlyKind, FittedKind, FrameContext, HoldSource, PendingDodge, Simulator};
use crate::decode::{
    CarLife, DemolitionReport, NetworkCar, NetworkEvent, NetworkFrame, NetworkValue,
};
use crate::infer::{AirScheduleQuery, FitQuery, PressInFlight};

#[derive(Debug, Clone, Default)]
pub(super) struct CarTrack {
    pub(super) spawn_started: bool,
    pub(super) spawn_demolished: bool,
    pub(super) jump_gate: Option<bool>,
    pub(super) jump_held: bool,
    pub(super) last_dodge_raw: Option<u8>,
    pub(super) last_double_jump_raw: Option<u8>,
    pub(super) last_counters: Option<[u8; 3]>,
    pub(super) ground_counters: Option<[u8; 3]>,
    pub(super) airborne_frame: Option<usize>,
    pub(super) last_boost_frame: Option<FrameIndex>,
}

type Press = (bool, f32, f32);

fn ensure_demo(st: &mut CarState, demoed: bool, dirty: &mut bool) {
    when!((demoed && (!st.is_demoed || st.demo_respawn_timer < 3.0)) || (!demoed && st.is_demoed) => { u::set_demo(st, demoed); *dirty = true; });
}

impl Simulator<'_, '_> {
    pub(super) fn push_def(
        &mut self,
        (player, life): (PlayerIndex, CarLife),
        (pitch, yaw): (f32, f32),
        (from, until): (u64, u64),
        clr: bool,
    ) {
        when!(clr => self.lead_rel.retain(|&(_, s)| s != player.get()));
        self.def.push(super::DeferredDodge {
            player,
            life,
            pitch,
            yaw,
            from,
            until,
        });
    }

    fn has_def_after_zero(&self, life: CarLife) -> bool {
        self.def.iter().any(|d| d.life == life && d.from > 0)
    }

    fn defer_held(
        &mut self,
        now: u64,
        k: (PlayerIndex, CarLife),
        d: (f32, f32),
        held: bool,
    ) -> bool {
        let defer = held || self.has_lead_rel(k.0.get());
        when!(defer => self.push_def(k, d, (0, now + 60), true));
        defer
    }

    pub(super) fn update_car(&mut self, ctx: &mut FrameContext, car: &NetworkCar) {
        let f = ctx.index;
        let_or!(Some((p, nl)) = self.players.resolve(car, f, &mut self.arena, self.options.loadout_hitboxes, &mut self.diag) => { self.diag.unlinked_car_frames += 1; return; });
        bail_if!(car.player.is_none() && ctx.selected.contains(&p) => { self.diag.shadowed_car_frames += 1; });
        ctx.selected.insert(p);
        let slot = p.get();
        if ctx.simulated && !nl {
            let sim = self.st(slot);
            when!(!sim.is_demoed => ctx.predictions.push(super::Prediction { car: Some(car.life.actor), phys: sim.phys, is_on_ground: Some(sim.is_on_ground()) }));
        }
        let mut st = nl.then(CarState::default).unwrap_or_else(|| *self.st(slot));
        let pre = (st.phys.vel, st.phys.rot_mat.z_axis);
        let applied = !self.released_early && u::apply_update(&mut st.phys, &car.body, f, nl);
        let pose_dirty = applied | self.spawn(car, p, &mut st) | self.wreck(ctx, car, p, &mut st);
        let lead_sh = self.ticks.is_some()
            && self
                .last_shift
                .get(&car.life)
                .is_some_and(|&s| s >= super::LEAD_MIN_SHIFT);
        let shift_b = ctx.simulated && !ctx.withheld && !nl && lead_sh;
        let mut boost_dirty = false;
        if_let!(Some(b) = &car.boost => {
            let (pickup, b_wh) = (b.value > st.boost + 0.5, u::held(self.wh(), b.frame.get()));
            let catchup = ctx.simulated && !ctx.withheld && !b_wh && self.cars.get(&car.life).and_then(|t| t.last_boost_frame).is_none_or(|pv| b.frame > pv);
            when!(nl || (b.frame == f && (!shift_b || pickup)) || (!shift_b && catchup) => {
                (st.boost, boost_dirty) = (b.value.clamp(0.0, rocketsim::consts::car::boost::MAX), true);
                self.track(car.life).last_boost_frame = Some(b.frame);
            });
        });
        let (was_hf, was_if) = (st.has_flipped, st.is_flipping);
        let (press, act_dirty) = self.actions(ctx, car, &mut st, (nl, p, pre));
        if nl || (!was_hf && st.has_flipped) || (!was_if && st.is_flipping) {
            self.arena.seed_car_state(slot, st);
            when!(nl || pose_dirty => self.arena.refresh_car_sticky_gate(slot));
        } else if pose_dirty || act_dirty {
            self.arena.edit_car_state(slot, |s| *s = st);
            when!(pose_dirty => self.arena.refresh_car_sticky_gate(slot));
        } else if boost_dirty {
            self.arena.set_car_boost(slot, st.boost);
        }
        let (ctl, airborne) = self.controls(ctx, car, &st, (nl, &press, p));
        when!((airborne || st.is_jumping) && !press.0 && !st.is_flipping && ctx.in_play && !nl && !self.plans_dodge(p) => self.plan_dodge(ctx, car, p, (&st, &ctl)));
        let prev_jump = self.ctl(slot).jump;
        self.set_ctl(slot, ctl);
        if u::fresh(&car.body.position, f).is_some() {
            let can_air = ctx.simulated && ctx.in_play && !nl && !press.0;
            when!(can_air => self.plan_air(ctx, car, p));
            when!(ctx.simulated && !nl => self.plan_ground(ctx, car, p, (&ctl, prev_jump)));
            self.ab.retain(|s| s.player != p);
            self.at.retain(|s| s.player != p);
            when!(can_air && !ctx.withheld && self.options.air_boost_timing && self.ticks.is_some() => self.plan_air_bt(ctx, car, p));
        }
    }

    fn fit_q<'q>(
        &self,
        x: &FrameContext,
        c: &'q NetworkCar,
        p: PlayerIndex,
        (state, controls, new_life): (&'q CarState, &'q CarControls, bool),
    ) -> FitQuery<'q> {
        let idx = x.index.get();
        FitQuery {
            index: idx,
            car: c,
            state,
            controls,
            ticks_before: self.car_ticks(c, idx, x.simulated, x.gap),
            now: self.now(),
            ball: *self.arena.get_ball_state(),
            hitbox: self.players.players[p.get()].hitbox,
            in_play: x.in_play,
            new_life,
        }
    }

    fn queue_dodge(
        &mut self,
        ctx: &mut FrameContext,
        (player, life): (PlayerIndex, CarLife),
        plan: &crate::infer::DodgePlan,
        (base, hold_until): (CarControls, Option<u64>),
    ) {
        let now = self.now();
        ctx.fitted.push((
            player,
            now + plan.start_offset,
            FittedKind::Dodge {
                pitch: plan.pitch,
                yaw: plan.yaw,
                cancel: plan.cancel,
                activation_frame: plan.activation_frame,
            },
        ));
        self.def
            .retain(|d| d.life != life || (d.pitch == 0.0 && d.yaw == 0.0));
        self.pend.push(PendingDodge {
            player,
            life,
            start_tick: now + plan.start_offset,
            end_tick: now + plan.duration,
            hold_until,
            pitch: plan.pitch,
            yaw: plan.yaw,
            cancel: plan.cancel,
            base,
        });
    }

    fn plan_dodge(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        p: PlayerIndex,
        (st, ctl): (&CarState, &CarControls),
    ) {
        let q = self.fit_q(ctx, car, p, (st, ctl, false));
        if_let!(Some(plan) = self.inference.dodge_start(&q) => self.queue_dodge(ctx, (p, car.life), &plan, (*ctl, plan.hold_offset.map(|h| self.now() + h))));
    }

    fn plan_ground(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        p: PlayerIndex,
        (ctl, prev_jump): (&CarControls, bool),
    ) {
        self.gs.retain(|(q, _)| *q != p);
        let (st, pend) = (*self.st(p.get()), self.has_pend(p));
        let q = self.fit_q(ctx, car, p, (&st, ctl, false));
        let_or!(Some(choice) = self.inference.ground_schedule(&q, pend) => return);
        if_let!(Some(plan) = &choice.dodge => {
            let hold = choice.schedule.entries.last().filter(|e| e.0 > choice.schedule.end_tick && e.5 == Some(false)).map(|e| e.0 - 1);
            self.queue_dodge(ctx, (p, car.life), plan, (*ctl, hold));
        });
        let mut jumping = prev_jump;
        for e in &choice.schedule.entries {
            if_let!(Some(j) = e.5 => { when!(j && !jumping => ctx.fitted.push((p, e.0, FittedKind::Jump))); jumping = j; });
        }
        self.gs.push((p, choice.schedule));
    }

    fn plan_air(&mut self, ctx: &mut FrameContext, car: &NetworkCar, player: PlayerIndex) {
        self.as_.retain(|s| s.player != player);
        let (st, now, idx) = (*self.st(player.get()), self.now(), ctx.index.get());
        let q = AirScheduleQuery {
            index: idx,
            car,
            state: &st,
            ticks_before: self.car_ticks(car, idx, ctx.simulated, ctx.gap),
            player,
            hitbox: self.players.players[player.get()].hitbox,
            now,
        };
        let press = self
            .pend
            .iter()
            .find(|d| d.player == player && d.start_tick > now)
            .map(|d| PressInFlight {
                start_tick: d.start_tick,
                pitch: d.pitch,
                yaw: d.yaw,
            });
        let_or!(Some((sched, shift)) = self.inference.air_schedule(&q, press) => return);
        if shift != 0 {
            if let Some(d) = self
                .pend
                .iter_mut()
                .find(|d| d.player == player && d.start_tick > now)
            {
                d.start_tick = (d.start_tick as i64 + i64::from(shift)).max(now as i64 + 1) as u64;
                d.end_tick = d.end_tick.max(d.start_tick);
                d.hold_until = d.hold_until.and_then(|h| {
                    (d.start_tick >= 2)
                        .then(|| h.min(d.start_tick - 2))
                        .filter(|&c| c > now)
                });
            } else if st.is_flipping {
                self.arena.edit_car_state(player.get(), |s| {
                    s.flip_time = (s.flip_time + shift as f32 / 120.0).max(0.0)
                });
            }
        }
        ctx.fitted.push((
            player,
            now,
            FittedKind::Air {
                span_ticks: sched.end_tick - now,
            },
        ));
        self.as_.push(sched);
    }

    fn spawn(&mut self, car: &NetworkCar, p: PlayerIndex, st: &mut CarState) -> bool {
        let mut dirty = false;
        let spawn_demoed = {
            let tr = self.track(car.life);
            if_let!(Some(sp) = &car.spawn_pose, car.body.position.is_none() && !tr.spawn_started => {
                (tr.spawn_started, st.phys.pos) = (true, Vec3A::from(sp.position));
                if_let!(Some([x, y, z, w]) = sp.rotation => st.phys.rot_mat = Mat3A::from_quat(Quat::from_xyzw(x, y, z, w)));
                (st.phys.vel, st.phys.ang_vel, dirty) = (Vec3A::ZERO, Vec3A::ZERO, true);
            });
            tr.spawn_demolished
        };
        if dirty {
            self.diag.cars_started_from_spawn_pose += 1;
        }
        if_let!(Some(&life) = self.holds.spawning.get(&p), life != car.life => {
            self.holds.spawning.remove(&p);
            when!(!self.holds.wrecks.contains_key(&p) => ensure_demo(st, false, &mut dirty));
        });
        if car.body.position.is_none()
            && (car.spawn_pose.is_some() || self.holds.spawning.get(&p) == Some(&car.life))
            && !spawn_demoed
        {
            self.holds.spawning.insert(p, car.life);
            ensure_demo(st, true, &mut dirty);
        } else if car.body.position.is_some() && self.holds.spawning.remove(&p).is_some() {
            ensure_demo(st, false, &mut dirty);
        }
        dirty
    }

    fn wreck(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        p: PlayerIndex,
        st: &mut CarState,
    ) -> bool {
        let (f, mut dirty) = (ctx.index, false);
        let sleeping_now = u::zero_sleep(&mut st.phys, &car.body, f);
        if_let!(Some(chg) = sleeping_now => { dirty |= chg; ctx.sleeping_velocity_zeroed.push(Some(car.life.actor)); self.diag.sleeping_car_updates += 1; });
        let live = car.player_link_active
            && u::fresh(&car.body.position, f).is_some()
            && !car.body.sleeping.as_ref().is_some_and(|s| s.value);
        if_let!(Some(&(held, _)) = self.holds.wrecks.get(&p), held != car.life || live => {
            self.holds.wrecks.remove(&p);
            when!(!self.holds.spawning.contains_key(&p) => ensure_demo(st, false, &mut dirty));
            self.diag.wrecks_released += 1;
        });
        let rep = |evs: &[NetworkEvent], pred: fn(&DemolitionReport, bool) -> bool| {
            evs.iter().any(|e| matches!(e, NetworkEvent::Demolition { report, victim_car: Some(v), repeat, .. } if pred(report, *repeat) && *v == car.life.actor))
        };
        let evs = &self.network.frames[f.get()].events;
        let demo_now = ctx.simulated
            && !ctx.withheld
            && rep(evs, |r, rp| *r != DemolitionReport::GoalExplosion && !rp);
        if sleeping_now.is_some()
            && !car.player_link_active
            && !ctx.withheld
            && !demo_now
            && !self.holds.wrecks.contains_key(&p)
        {
            let obs = rep(evs, |r, _| *r == DemolitionReport::GoalExplosion);
            self.holds
                .wrecks
                .insert(p, (car.life, HoldSource::Inferred));
            when!(!obs => { ctx.wrecks_inferred.push(car.life.actor); self.diag.wrecks_inferred += 1; });
        }
        when!(self.holds.wrecks.get(&p).is_some_and(|&(l, _)| l == car.life) => ensure_demo(st, true, &mut dirty));
        if car.player_link_active
            && st.is_demoed
            && !self.holds.wrecks.contains_key(&p)
            && !self.holds.spawning.contains_key(&p)
            && self
                .holds
                .demolished_until
                .get(&p)
                .is_none_or(|&u| ctx.replay_tick >= u)
        {
            ensure_demo(st, false, &mut dirty);
            self.diag.active_car_demolition_corrections += 1;
        }
        dirty
    }

    fn apply_air_counter(
        &mut self,
        (ctx, car, p): (&FrameContext, &NetworkCar, PlayerIndex),
        st: &mut CarState,
        (pre_v, pre_u, lead_delay, jump_held): (Vec3A, Vec3A, Option<u64>, bool),
        torque: Option<[f32; 3]>,
        (press, dirty, inf_reset): (&mut Press, &mut bool, &mut bool),
    ) {
        let (f, dir) = (
            ctx.index,
            torque.map_or((0.0, 0.0), |[tx, ty, _]| (-ty / 2.24, -tx / 2.60)),
        );
        let (air, src) = (
            !st.is_on_ground() || st.phys.pos.z > 50.0,
            (&*self.network.frames, self.wh(), f.get(), car.life),
        );
        if air && u::fresh(&car.body.linear_velocity, f).is_none() {
            let now = self.now();
            if let Some(delay) = lead_delay.filter(|&d| d > 0) {
                self.push_def((p, car.life), dir, (now + delay, now + delay + 60), true);
            } else if torque.is_some()
                && now < 240
                && self.inference.control_shift(car.life).is_none()
                && let Some((dt, true)) = nvj_ticks(
                    src,
                    (st.phys.vel, st.phys.ang_vel, st.phys.rot_mat.z_axis),
                    32,
                    |dv, dw, _, _| dv.with_z(0.0).length() > 250.0 && dw > 2.0,
                )
            {
                self.push_def((p, car.life), dir, (now + dt, now + dt + 60), true);
            } else if !self.defer_held(now, (p, car.life), dir, jump_held) {
                *press = (true, dir.0, dir.1);
            }
        } else if air {
            let up = st.phys.rot_mat.z_axis;
            let dv_now = if torque.is_some() {
                (st.phys.vel - pre_v).with_z(0.0).length()
            } else {
                (st.phys.vel - pre_v).dot(pre_u)
            };
            let pred = |dv: Vec3A| {
                if torque.is_some() {
                    dv.with_z(0.0).length() > 250.0
                } else {
                    dv.dot(up) > 200.0
                }
            };
            let later = (dv_now < 120.0)
                .then(|| any_vj_ticks(src, (st.phys.vel, 32), pred))
                .flatten();
            if_let!(Some(dt) = later => {
                let now = self.now();
                let from = now + lead_delay.unwrap_or(if now < 240 { dt } else { 1 }).max(1);
                self.push_def((p, car.life), dir, (from, from + 60), true);
            });
            if later.is_none() {
                if let Some([tx, ty, _]) = torque {
                    when!(!st.is_on_ground() && !st.has_flip_or_jump() => { super::reports::reset_flip(st); self.diag.flip_resets_inferred += 1; *inf_reset = true; });
                    (st.has_jumped, st.has_flipped, st.is_flipping, st.is_jumping) =
                        (true, true, true, false);
                    (st.flip_rel_torque, st.flip_time, *dirty) =
                        (Vec3A::new(tx / 2.60, ty / 2.24, 0.0), 0.0, true);
                } else {
                    (st.has_jumped, st.has_double_jumped, st.is_jumping, *dirty) =
                        (true, true, false, true);
                }
            }
        } else {
            self.push_def((p, car.life), dir, (0, self.now() + 60), false);
        }
    }

    fn actions(
        &mut self,
        ctx: &FrameContext,
        car: &NetworkCar,
        st: &mut CarState,
        (nl, p, (pre_v, pre_u)): (bool, PlayerIndex, (Vec3A, Vec3A)),
    ) -> (Press, bool) {
        let (f, i, mut press, mut dirty) = (ctx.index, &car.inputs, Press::default(), false);
        when!(nl => {
            self.def.retain(|d| d.player != p || d.life == car.life);
            self.pend.retain(|d| d.player != p || d.life == car.life);
            self.lead_rel.retain(|&(_, s)| s != p.get());
            self.gs.retain(|(q, _)| *q != p);
            self.as_.retain(|s| s.player != p);
        });
        let (pend_d, early_d) = (
            self.has_pend(p),
            self.early.iter().any(|x| {
                x.life == car.life && x.applied && matches!(x.kind, EarlyKind::Dodge { .. })
            }),
        );
        let early_dj = self
            .early
            .iter()
            .any(|x| x.life == car.life && x.applied && x.kind == EarlyKind::DoubleJump);
        let handled = self.inference.dodge_handled(car.life, f.get()) || early_d;
        let rising =
            |pv: Option<u8>, now: u8| pv.map_or(now % 2 == 1, |v| v % 2 == 0 && now % 2 == 1);
        let (leads_now, now_t) = (self.leads(car.life), self.now());
        when!(u::fresh(&i.dodge_active_raw, f).is_some_and(|&r| r % 2 == 0) =>
            self.def.retain(|d| d.life != car.life || (d.pitch == 0.0 && d.yaw == 0.0) || (leads_now && d.from > now_t)));
        let (mut inf_reset, ball_reset, j_held) = (
            self.inf_resets.remove(&p.get()),
            self.ball_resets.remove(&p.get()),
            st.prev_controls().jump,
        );
        let lead_act = u::fresh(&i.double_jump_active_raw, f).is_some()
            || u::fresh(&i.dodge_active_raw, f).is_some();
        let lead_d = (lead_act && leads_now)
            .then(|| self.inference.control_shift(car.life))
            .flatten()
            .map(super::lead_double_jump_delay);
        when!(!st.is_on_ground() => self.track(car.life).airborne_frame = Some(f.get()));
        let ac_pre = (pre_v, pre_u, lead_d, j_held);
        if_let!(Some(&raw) = u::fresh(&i.dodge_active_raw, f) => {
            let (act, tq) = (rising(self.track(car.life).last_dodge_raw.replace(raw), raw), u::dodge_torque(&self.network.frames, f.get(), car));
            when!(act && tq.is_some() => self.diag.dodge_activations += 1);
            if act && !handled && !self.has_def_after_zero(car.life) && let Some(t) = tq && u::dodge_dir(t).is_some() {
                self.apply_air_counter((ctx, car, p), st, ac_pre, Some(t), (&mut press, &mut dirty, &mut inf_reset));
            }
        });
        if_let!(Some(&raw) = u::fresh(&i.double_jump_active_raw, f) => {
            let prev = self.track(car.life).last_double_jump_raw.replace(raw);
            when!(rising(prev, raw) && !press.0 && !early_dj && !self.has_def_after_zero(car.life) =>
                self.apply_air_counter((ctx, car, p), st, ac_pre, None, (&mut press, &mut dirty, &mut inf_reset)));
        });
        if_let!(Some(&raw) = u::fresh(&i.jump_active_raw, f) => {
            let mut jh = false;
            if raw % 2 == 1 && !press.0 && !u::jmp_unseen(car, f, st) {
                if st.is_jumping { jh = true; }
                else if let Some(v) = u::fvec(&car.body.linear_velocity, f) && !st.has_jumped {
                    let (up, rise) = (st.phys.rot_mat.z_axis, v.dot(st.phys.rot_mat.z_axis));
                    when!(rise > 150.0 => (st.has_jumped, st.is_jumping, st.jump_ticks, jh, dirty) = (true, true, u::jmp_ticks(rise, up.z) as u32, true, true));
                }
            }
            self.track(car.life).jump_held = jh;
        });
        let cur = [
            u::raw_v(&i.jump_active_raw),
            u::raw_v(&i.double_jump_active_raw),
            u::raw_v(&i.dodge_active_raw),
        ];
        let tr = self.track(car.life);
        if nl {
            tr.ground_counters = None;
        } else if let Some(prev) = tr.last_counters
            && (st.is_on_ground() || ball_reset)
        {
            tr.ground_counters = Some(prev);
        }
        let previous = tr.last_counters.replace(cur);
        if_let!(Some(g) = tr.ground_counters, !st.is_on_ground() => {
            let (jumped, dj, flipped) = (cur[0] != g[0], cur[1] != g[1], cur[2] != g[2]);
            let (fs, time) = (&self.network.frames, self.network.frames[f.get()].time);
            let since = |v: &Option<NetworkValue<u8>>| v.as_ref().map_or(0.0, |v| (time - fs[v.frame.get()].time).max(0.0));
            let acting = press.0 || pend_d || self.has_def(car.life) || self.early.iter().any(|x| x.life == car.life && !x.applied && x.kind != EarlyKind::Jump);
            when!(!st.has_jumped && jumped => (st.has_jumped, st.air_time_since_jump, dirty) = (true, st.air_time_since_jump.max(since(&i.jump_active_raw)), true));
            when!(!st.has_jumped && !jumped && (dj || flipped) && !acting => (st.has_jumped, dirty) = (true, true));
            when!(dj && !st.has_double_jumped && !acting => (st.has_double_jumped, st.has_jumped, dirty) = (true, true, true));
            if flipped && !st.has_flipped && !acting {
                when!(st.has_double_jumped => { (st.has_double_jumped, inf_reset) = (false, true); self.diag.flip_resets_inferred += 1; });
                let (was_j, el) = (st.is_jumping, since(&i.dodge_active_raw));
                (st.has_flipped, st.has_jumped, st.is_jumping, dirty) = (true, true, false, true);
                if !was_j && !leads_now && cur[2] % 2 == 1 && el > 0.0 && el < rocketsim::consts::car::flip::TORQUE_TIME
                    && let Some([tx, ty, _]) = u::dodge_torque(fs, f.get(), car) && (tx / 2.60).hypot(ty / 2.24) > 0.01
                {
                    (st.is_flipping, st.flip_time, st.flip_rel_torque) = (true, el, Vec3A::new(tx / 2.60, ty / 2.24, 0.0));
                } else {
                    st.flip_time = (el - rocketsim::consts::car::flip::TORQUE_TIME).clamp(0.0, 1.0);
                }
            }
        });
        if_let!(Some(tr) = self.cars.get_mut(&car.life), inf_reset => tr.ground_counters = previous);
        (press, dirty)
    }

    fn controls(
        &mut self,
        ctx: &FrameContext,
        car: &NetworkCar,
        st: &CarState,
        (nl, press, p): (bool, &Press, PlayerIndex),
    ) -> (CarControls, bool) {
        let (f, mut ctl, leads, now_t) = (
            ctx.index,
            u::network_controls(car),
            self.leads(car.life),
            self.now(),
        );
        let ko_ok = now_t < 240 && !leads && self.inference.control_shift(car.life).is_none();
        let ko_early = ko_ok
            && u::fodd(&car.inputs.jump_active_raw, f)
            && u::jmp_unseen(car, f, st)
            && kickoff_jump_is_later(
                (&*self.network.frames, self.wh(), f.get(), car.life),
                (st.phys.pos, st.phys.rot_mat.z_axis),
            );
        if_let!(Some(&raw) = u::fresh(&car.inputs.jump_active_raw, f) => {
            let tr = self.track(car.life);
            tr.jump_gate = Some(raw % 2 == 1 && ((!leads && !ko_early && u::jmp_unseen(car, f, st)) || tr.jump_held));
        });
        ctl.jump &= self.track(car.life).jump_gate.unwrap_or(false);
        let (slot, imm_def) = (
            p.get(),
            self.def.iter().any(|d| d.life == car.life && d.from == 0),
        );
        when!(imm_def => ctl.jump = false);
        let already_held = self.ctl(slot).jump;
        let base_hold =
            !ctl.jump && !imm_def && !st.has_flipped && !st.has_double_jumped && already_held;
        let air_hold = base_hold && st.is_jumping && st.jump_ticks < 24;
        let can_nlh = air_hold && !leads && ctx.in_play && !ctx.withheld && !nl;
        let non_lead_h = can_nlh
            && jump_hold_continues(
                (&*self.network.frames, self.wh(), f.get(), car.life),
                self.ticks,
                self.car_ticks(car, f.get(), ctx.simulated, ctx.gap),
                st,
            );
        let nx = now_t + 1;
        let dodge_h = air_hold
            && self.pend.iter().any(|d| {
                d.player == p && d.hold_until.is_some_and(|h| nx <= h) && nx + 1 < d.start_tick
            });
        when!(base_hold && (self.has_lead_rel(slot) || (leads && st.is_jumping && st.jump_ticks < 24) || dodge_h || non_lead_h) => ctl.jump = true);
        when!(!st.is_on_ground() && (!st.is_jumping || !already_held) => ctl.jump = false);
        let airborne = !st.is_on_ground() || (nl && st.phys.pos.z > 50.0);
        when!(ctx.simulated && !ctx.withheld && !nl && leads => {
            let cur = *self.ctl(slot);
            (ctl.throttle, ctl.boost, ctl.steer, ctl.handbrake) = (cur.throttle, cur.boost, cur.steer, cur.handbrake);
        });
        let mut air_applied = None;
        if airborne
            && !press.0
            && ctx.in_play
            && let Some((air, src)) = self.inference.air_controls(f.get(), car, &ctl)
        {
            (ctl.pitch, ctl.yaw, ctl.roll, air_applied) = (air.pitch, air.yaw, air.roll, Some(src));
        }
        let q = self.fit_q(ctx, car, p, (st, &ctl, nl));
        let flip_cancel = self.inference.flip_pitch(&q, airborne, press.0);
        if_let!(Some(pitch) = flip_cancel => ctl.pitch = pitch);
        when!(air_applied.is_none() && airborne => {
            let (hb, steer) = (ctl.handbrake, ctl.steer);
            u::set_air_steer(&mut ctl, hb, steer);
        });
        when!(press.0 => { self.act_presses.insert(slot); (ctl.jump, ctl.pitch, ctl.yaw, ctl.roll) = (true, press.1, press.2, 0.0); });
        let air_src = if press.0 {
            AirControlSource::Press
        } else if flip_cancel.is_some() {
            AirControlSource::FlipCancel
        } else {
            air_applied.unwrap_or(if airborne {
                AirControlSource::Steer
            } else {
                AirControlSource::Unset
            })
        };
        *super::sources(&mut self.ctl_src, slot) = (air_src, GroundControlSource::Network);
        (ctl, airborne)
    }
}

pub(super) type Src<'a> = (&'a [NetworkFrame], Option<&'a [bool]>, usize, CarLife);

pub(super) fn nvj_ticks(
    (fs, wh, from, life): Src<'_>,
    (bv, ba, bu): (Vec3A, Vec3A, Vec3A),
    mx: i64,
    pred: impl Fn(Vec3A, f32, f32, Vec3A) -> bool,
) -> Option<(u64, bool)> {
    let (t0, mut pv, mut pa, mut quiet) = (f64::from(fs[from].time), bv, ba, false);
    u::fut_car(fs, wh, from, life, true, |g, f, o| {
        let (dt, gf) = (u::tick_from(f.time, t0), u::fi(g));
        bail_if!(dt > mx => Break(None));
        if_let!(Some(v) = u::fvec(&o.body.linear_velocity, gf) => {
            let a = u::fvec(&o.body.angular_velocity_raw, gf).map_or(pa, |w| w * 0.01);
            let pz = o.body.position.as_ref().map_or(100.0, |p| p.value[2]);
            bail_if!(pred(v - pv, (a - pa).length(), pz, u::fup(&o.body, gf, bu)) => Break(Some((dt.max(1) as u64, quiet))));
            (pv, pa, quiet) = (v, a, true);
        });
        Continue(())
    })
}

fn any_vj_ticks(
    (fs, wh, from, life): Src<'_>,
    (bv, mx): (Vec3A, i64),
    pred: impl Fn(Vec3A) -> bool,
) -> Option<u64> {
    let t0 = f64::from(fs[from].time);
    u::fut_car(fs, wh, from, life, false, |g, f, o| {
        let dt = u::tick_from(f.time, t0);
        bail_if!(dt > mx => Break(None));
        match u::fvec(&o.body.linear_velocity, u::fi(g)) {
            Some(v) if pred(v - bv) => Break(Some(dt.max(1) as u64)),
            _ => Continue(()),
        }
    })
}

fn kickoff_jump_is_later((fs, wh, from, life): Src<'_>, (bpos, bup): (Vec3A, Vec3A)) -> bool {
    let (t0, mut seen_q6) = (f64::from(fs[from].time), false);
    u::fut_car(fs, wh, from, life, true, |g, f, o| {
        let (dt, gf) = (u::tick_from(f.time, t0), u::fi(g));
        bail_if!(dt > 44 => Break(None));
        if_let!(Some(v) = u::fvec(&o.body.linear_velocity, gf) => {
            let rise = v.dot(u::fup(&o.body, gf, bup));
            if rise > 150.0 {
                bail_if!(seen_q6 => Break(Some(true)));
                if_let!(Some(p) = u::fvec(&o.body.position, gf), dt >= 10 => {
                    let (dz, dt_e) = ((p - bpos).dot(bup), (dt - 4) as f32);
                    let dz_min = (291.667 * dt_e - 0.5 * 650.0 * dt_e * dt_e / 120.0) / 120.0;
                    bail_if!(dz.is_finite() && dz < dz_min - 10.0 => Break(Some(true)));
                });
                return Break(Some(false));
            }
            seen_q6 |= dt >= 6 && rise < 120.0;
        });
        Continue(())
    })
    .unwrap_or(false)
}

fn jump_hold_continues(
    (fs, wh, from, life): Src<'_>,
    ticks: Option<&crate::update_ticks::UpdateTicks>,
    tb: u64,
    st: &CarState,
) -> bool {
    let t0 = f64::from(fs.first().map_or(0.0, |f| f.time));
    let tl = |g: usize| u::tick_from(fs[g].time, t0);
    let (t_b, bc) = (tl(from) - tb as i64, u::cif(&fs[from], life));
    let (bd, bdj) = (
        bc.and_then(|c| u::raw_u8(&c.inputs.dodge_active_raw)),
        bc.and_then(|c| u::raw_u8(&c.inputs.double_jump_active_raw)),
    );
    u::fut_car(fs, wh, from, life, true, |g, _, o| {
        bail_if!(tl(g) - t_b > 28 => Break(None));
        let (d_chg, dj_chg, gf) = (u::raw_u8(&o.inputs.dodge_active_raw) != bd, u::raw_u8(&o.inputs.double_jump_active_raw) != bdj, u::fi(g));
        let_or!(Some(v) = u::fvec(&o.body.linear_velocity, gf) => return Continue(()));
        let bef = ticks.map_or(0, |t| t.cars.get(&(life, gf)).copied().or(t.car_median[g]).map_or((tl(g) - tl(g - 1)).max(0) / 2, i64::from));
        let (dt, min_owed) = ((tl(g) - bef) - t_b, 3u32.saturating_sub(st.jump_ticks));
        bail_if!(dt < 2 || (dt as u32) <= min_owed => Continue(()));
        bail_if!(dt > 24 => Break(Some(false)));
        let up = (st.phys.rot_mat.z_axis + u::fup(&o.body, gf, st.phys.rot_mat.z_axis)).normalize_or_zero();
        let (dv, act_chg) = (v - st.phys.vel, d_chg || dj_chg);
        let (dv_up, perp) = (dv.dot(up), (dv - up * dv.dot(up)).length());
        bail_if!(!dv_up.is_finite() || !perp.is_finite() || perp > if act_chg { 200.0 } else { 300.0 } => Break(Some(false)));
        if d_chg {
            let dw = u::fvec(&o.body.angular_velocity_raw, gf).map(|w| (w * 0.01 - st.phys.ang_vel).length());
            bail_if!(dw.is_none_or(|d| !d.is_finite() || d >= 3.0) => Break(Some(false)));
        }
        let extra = (dv_up * 120.0 + (dt as f32) * 650.0 * up.z) / (4375.0 / 3.0);
        let max_left = 24u32.saturating_sub(st.jump_ticks) as f32;
        Break(Some(extra > min_owed as f32 + 0.75 && extra <= (dt as f32).min(max_left) + if act_chg { 2.0 } else { 2.5 }))
    }).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use glam::Vec3A;
    use replicar_format::FrameIndex;
    use rocketsim::CarState;

    use super::{any_vj_ticks, jump_hold_continues, kickoff_jump_is_later, nvj_ticks};
    use crate::decode::{ActorId, CarLife, GameState, NetworkCar, NetworkFrame, NetworkInputs};
    use crate::testkit::{frame as base_frame, moving_body, sent};

    fn mf(idx: u32, tick: u32, life: CarLife, pos_z: f32, vel: [f32; 3]) -> NetworkFrame {
        let mut f = base_frame(idx, tick as f32 / 120.0, 4.0 / 120.0);
        let mut body = moving_body(idx, [0.0, 0.0, pos_z], vel);
        (body.rotation, body.angular_velocity_raw) = (
            Some(sent([0.0, 0.0, 0.0, 1.0], idx)),
            Some(sent([0.0; 3], idx)),
        );
        f.cars.push(NetworkCar {
            life,
            player: None,
            player_link_active: true,
            team: None,
            body_product_id: None,
            body,
            boost: None,
            boost_raw: None,
            inputs: NetworkInputs::default(),
            spawn_pose: None,
        });
        f
    }

    #[test]
    fn next_vel_jump_tracks_consecutive_steps_and_respects_boundaries() {
        let life = CarLife {
            actor: ActorId(1),
            created: FrameIndex(0),
        };
        let fs: Vec<_> = [
            (0, 0, 80.0, 398.0),
            (1, 4, 92.0, 376.0),
            (2, 8, 104.0, 354.0),
            (3, 12, 120.0, 646.0),
        ]
        .into_iter()
        .map(|(i, t, z, vz)| mf(i, t, life, z, [0.0, 0.0, vz]))
        .collect();
        let dj = |dv: Vec3A, _dw: f32, pz: f32, up: Vec3A| {
            let u = dv.dot(up);
            u > 200.0 && (dv - up * u).length() < 150.0 && (pz > 30.0 || up.z < 0.7)
        };
        let base = (Vec3A::new(0.0, 0.0, 398.0), Vec3A::ZERO, Vec3A::Z);
        let nvj = |s: &[NetworkFrame], w| nvj_ticks((s, w, 0, life), base, 24, dj);
        assert_eq!(nvj(&fs, None), Some((12, true)));
        assert_eq!(nvj(&fs, Some(&[false, false, true, false])), None);
        let mut ended = fs.clone();
        ended[2].game_state = Some(sent(GameState::PostGoalScored, 2));
        assert_eq!(nvj(&ended, None), None);
        assert_eq!(
            any_vj_ticks((&fs, None, 0, life), (base.0, 24), |dv| dv.z > 200.0),
            Some(12)
        );
    }

    #[test]
    fn kickoff_jump_is_later_distinguishes_leading_from_immediate_takeoff() {
        let life = CarLife {
            actor: ActorId(2),
            created: FrameIndex(0),
        };
        let m = |i, t, z, vy, vz| mf(i, t, life, z, [0.0, vy, vz]);
        let chk = |fs: &[NetworkFrame], want| {
            assert_eq!(
                kickoff_jump_is_later((fs, None, 0, life), (Vec3A::new(0.0, 0.0, 17.0), Vec3A::Z)),
                want
            )
        };
        chk(
            &[
                m(0, 0, 17.0, -800.0, 0.0),
                m(1, 10, 17.0, -950.0, 0.1),
                m(2, 20, 20.0, -1020.0, 295.0),
            ],
            true,
        );
        chk(
            &[m(0, 0, 17.0, -776.0, 0.0), m(1, 14, 24.4, -948.0, 291.4)],
            true,
        );
        chk(
            &[m(0, 0, 17.0, -800.0, 0.0), m(1, 8, 25.0, -900.0, 310.0)],
            false,
        );
    }

    #[test]
    fn jump_hold_continues_detects_continued_hold_vs_release() {
        let life = CarLife {
            actor: ActorId(3),
            created: FrameIndex(0),
        };
        let mut st = CarState::default();
        (st.phys.vel, st.is_jumping, st.jump_ticks) = (Vec3A::new(-858.0, 1238.0, 300.0), true, 2);
        let jhc = |fs: &[_], s: &_| jump_hold_continues((fs, None, 0, life), None, 0, s);
        let b2 = |pz, vel| {
            [
                mf(0, 0, life, 22.0, [-858.0, 1238.0, 300.0]),
                mf(1, 9, life, pz, [-854.0, 1244.0, vel]),
            ]
        };
        assert!(jhc(&b2(46.0, 335.0), &st) && !jhc(&b2(42.0, 263.4), &st));
        (st.phys.vel, st.jump_ticks) = (Vec3A::new(1008.0, 251.0, 296.0), 1);
        let skip = vec![
            mf(0, 0, life, 19.5, [1008.0, 251.0, 296.0]),
            mf(1, 2, life, 24.5, [1023.0, 256.0, 304.0]),
            mf(2, 10, life, 46.2, [1109.0, 276.0, 346.5]),
        ];
        let mut pre_dodge = skip.clone();
        pre_dodge[2].cars[0].inputs.dodge_active_raw = Some(sent(1, 2));
        let mut mid_flip = pre_dodge.clone();
        mid_flip[2].cars[0].body.angular_velocity_raw = Some(sent([0.0, 550.0, 0.0], 2));
        let mut dj = skip.clone();
        dj[2].cars[0].inputs.double_jump_active_raw = Some(sent(1, 2));
        dj[2].cars[0].body.linear_velocity = Some(sent([1109.0, 276.0, 560.0], 2));
        for (fs, want) in [
            (skip, true),
            (pre_dodge, true),
            (mid_flip, false),
            (dj, false),
        ] {
            assert_eq!(jhc(&fs, &st), want);
        }
    }
}
