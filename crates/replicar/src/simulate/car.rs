//! One car's update in a frame: the state from its update, its status (spawning, wreck, demolished), its
//! actions (jumps, dodges, double jumps from the counters), and the controls it drives on with.

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::{AirControlSource, FrameIndex, GroundControlSource, PlayerIndex};
use rocketsim::{CarControls, CarState};

use super::updates::{
    apply_update, dodge_impulse_unseen, dodge_torque, jump_impulse_unseen, network_controls,
    zero_sleeping_velocity,
};
use super::{FittedKind, FrameContext, HoldSource, PendingDodge, Simulator};
use crate::decode::{CarLife, DemolitionReport, NetworkCar, NetworkEvent, NetworkValue};
use crate::infer::{AirScheduleQuery, FitQuery, PressInFlight};

/// What the simulation keeps per car life.
#[derive(Debug, Clone, Default)]
pub(super) struct CarTrack {
    /// The car has been placed on its spawn pose once.
    pub(super) spawn_started: bool,
    /// The car's spawn hold ended in an observed demolition: an ordinary demolition from then on.
    pub(super) spawn_demolished: bool,
    /// The jump counter's last value said a jump the updates have not shown yet.
    pub(super) jump_gate: Option<bool>,
    /// The jump counter is odd and the car is jumping (a jump the updates already show): jump is held.
    pub(super) jump_held: bool,
    pub(super) last_dodge_raw: Option<u8>,
    pub(super) last_double_jump_raw: Option<u8>,
    /// Action counters (jump, double jump, dodge) at the car's last frame, and at its last frame on the
    /// ground.
    pub(super) last_counters: Option<[u8; 3]>,
    pub(super) ground_counters: Option<[u8; 3]>,
    /// The last frame whose update found the simulated car airborne.
    pub(super) airborne_frame: Option<usize>,
    /// The last frame whose replicated boost amount was applied to this car life.
    pub(super) last_boost_frame: Option<FrameIndex>,
}

/// The input a counter says began on this frame, for the car's controls.
#[derive(Default)]
struct Press {
    /// A jump (a double jump without direction, or a dodge with one) to press now.
    jump: bool,
    pitch: f32,
    yaw: f32,
}

impl Simulator<'_, '_> {
    /// Applies one car's update at its update tick.
    pub(super) fn update_car(&mut self, ctx: &mut FrameContext, car: &NetworkCar) {
        let frame = ctx.index;
        let resolved = self.players.resolve(
            car,
            frame,
            &mut self.arena,
            self.options.loadout_hitboxes,
            &mut self.diagnostics,
        );
        let Some(resolved) = resolved else {
            self.diagnostics.unlinked_car_frames += 1;
            return;
        };
        let player = resolved.player;
        let new_life = resolved.new_life;
        if car.player.is_none() && ctx.selected.contains(&player) {
            self.diagnostics.shadowed_car_frames += 1;
            return;
        }
        ctx.selected.insert(player);
        let slot = player.get();
        if ctx.simulated && !new_life {
            // A demolished car is not simulated: comparing it with an update means nothing.
            let simulated = self.arena.get_car_state(slot);
            if !simulated.is_demoed {
                ctx.predictions.push(super::Prediction {
                    car: Some(car.life.actor),
                    phys: simulated.phys,
                    is_on_ground: Some(simulated.is_on_ground()),
                });
            }
        }
        let mut state = if new_life {
            CarState::default()
        } else {
            *self.arena.get_car_state(slot)
        };
        let pre_vel = state.phys.vel;
        let pre_up = state.phys.rot_mat.z_axis;
        let applied =
            !self.released_early && apply_update(&mut state.phys, &car.body, frame, new_life);
        let spawn_dirty = self.spawn(car, player, &mut state);
        let wreck_dirty = self.wreck(ctx, car, player, &mut state);
        let pose_dirty = applied || spawn_dirty || wreck_dirty;
        let shift_boost = ctx.simulated
            && !ctx.withheld
            && !new_life
            && self.ticks.is_some()
            && self
                .last_control_shift
                .get(&car.life)
                .is_some_and(|&s| s >= super::LEAD_MIN_SHIFT);
        let mut boost_dirty = false;
        if let Some(boost) = &car.boost {
            // Boost pad pickups are triggered by the car's server-side RBState position (unshifted),
            // whereas boost consumption on leading cars arrives with `bActive` (`+shift` ahead).
            let pickup = boost.value > state.boost + 0.5;
            let boost_withheld = self
                .options
                .withheld
                .as_ref()
                .is_some_and(|w| w.get(boost.frame.get()).copied().unwrap_or(false));
            let deferred_catchup = ctx.simulated
                && !ctx.withheld
                && !boost_withheld
                && self
                    .cars
                    .get(&car.life)
                    .and_then(|t| t.last_boost_frame)
                    .is_none_or(|prev| boost.frame > prev);
            if new_life
                || (boost.frame == frame && (!shift_boost || pickup))
                || (!shift_boost && deferred_catchup)
            {
                state.boost = boost.value.clamp(0.0, rocketsim::consts::car::boost::MAX);
                boost_dirty = true;
                self.cars.entry(car.life).or_default().last_boost_frame = Some(boost.frame);
            }
        }
        let was_has_flipped = state.has_flipped;
        let was_is_flipping = state.is_flipping;
        let (press, action_dirty) =
            self.actions(ctx, car, &mut state, new_life, player, pre_vel, pre_up);
        let flip_started =
            (!was_has_flipped && state.has_flipped) || (!was_is_flipping && state.is_flipping);
        if new_life {
            self.arena.seed_car_state(slot, state);
            // RocketSim asks for this after teleporting a car mid-drive.
            self.arena.refresh_car_sticky_gate(slot);
        } else if flip_started {
            // A newly started flip not stepped by RocketSim needs `seed_car_state` to set `flip_clock_started`.
            self.arena.seed_car_state(slot, state);
            if pose_dirty {
                self.arena.refresh_car_sticky_gate(slot);
            }
        } else if pose_dirty || action_dirty {
            self.arena.edit_car_state(slot, |s| *s = state);
            if pose_dirty {
                // RocketSim asks for this after teleporting a car mid-drive.
                self.arena.refresh_car_sticky_gate(slot);
            }
        } else if boost_dirty {
            self.arena.set_car_boost(slot, state.boost);
        }
        let (controls, airborne) = self.controls(ctx, car, &state, new_life, &press, player);
        if (airborne || state.is_jumping)
            && !press.jump
            && !state.is_flipping
            && ctx.in_play
            && !new_life
            && !self.plans_dodge(player)
        {
            self.plan_dodge(ctx, car, player, &state, &controls);
        }
        // The jump control at the end of the previous interval: a ground schedule's presses are rising edges
        // from it.
        let previous_jump = self.arena.get_car_controls(slot).jump;
        self.arena.set_car_controls(slot, controls);
        let updated_now = car.body.position.as_ref().is_some_and(|p| p.frame == frame);
        if ctx.simulated && ctx.in_play && !new_life && !press.jump && updated_now {
            self.plan_air(ctx, car, player);
        }
        if ctx.simulated && !new_life && updated_now {
            self.plan_ground(ctx, car, player, &controls, previous_jump);
        }
        if updated_now {
            self.air_boost_schedules.retain(|s| s.player != player);
            self.air_throttle_schedules.retain(|s| s.player != player);
            if ctx.simulated
                && ctx.in_play
                && !new_life
                && !press.jump
                && !ctx.withheld
                && self.options.air_boost_timing
                && self.ticks.is_some()
            {
                self.plan_air_boost_and_throttle(ctx, car, player);
            }
        }
    }

    fn dodge_pending(&self, player: PlayerIndex) -> bool {
        self.pending_dodges
            .iter()
            .any(|dodge| dodge.player == player)
    }

    /// What every fit question carries.
    fn fit_query<'q>(
        &self,
        ctx: &FrameContext,
        car: &'q NetworkCar,
        player: PlayerIndex,
        state: &'q rocketsim::CarState,
        controls: &'q CarControls,
        new_life: bool,
    ) -> FitQuery<'q> {
        FitQuery {
            index: ctx.index.get(),
            car,
            state,
            controls,
            ticks_before: self.car_ticks(car, ctx.index.get(), ctx.simulated, ctx.gap),
            now: self.arena.tick_count(),
            ball: *self.arena.get_ball_state(),
            hitbox: self.players.players[player.get()].hitbox,
            in_play: ctx.in_play,
            new_life,
        }
    }

    /// Queues a fitted dodge press and records it.
    fn queue_dodge(
        &mut self,
        ctx: &mut FrameContext,
        player: PlayerIndex,
        life: CarLife,
        plan: &crate::infer::DodgePlan,
        base: CarControls,
        hold_until: Option<u64>,
    ) {
        let now = self.arena.tick_count();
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
        self.deferred_dodges
            .retain(|d| d.life != life || (d.pitch == 0.0 && d.yaw == 0.0));
        self.pending_dodges.push(PendingDodge {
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

    /// A fitted dodge start for an airborne car about to dodge.
    fn plan_dodge(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        player: PlayerIndex,
        state: &CarState,
        controls: &CarControls,
    ) {
        let query = self.fit_query(ctx, car, player, state, controls, false);
        if let Some(plan) = self.inference.dodge_start(&query) {
            let hold_until = plan.hold_offset.map(|h| self.arena.tick_count() + h);
            self.queue_dodge(ctx, player, car.life, &plan, *controls, hold_until);
        }
    }

    /// Replaces the car's ground schedule with a fitted one: control timing, else a jump, else a jump and the
    /// dodge after it.
    fn plan_ground(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        player: PlayerIndex,
        controls: &CarControls,
        previous_jump: bool,
    ) {
        self.ground_schedules.retain(|(p, _)| *p != player);
        let state = *self.arena.get_car_state(player.get());
        let pending = self.dodge_pending(player);
        let query = self.fit_query(ctx, car, player, &state, controls, false);
        let Some(choice) = self.inference.ground_schedule(&query, pending) else {
            return;
        };
        if let Some(plan) = &choice.dodge {
            let hold_until = choice
                .schedule
                .entries
                .last()
                .filter(|e| e.0 > choice.schedule.end_tick && e.5 == Some(false))
                .map(|e| e.0 - 1);
            self.queue_dodge(ctx, player, car.life, plan, *controls, hold_until);
        }
        // Each press of the schedule is a rising edge of the jump control.
        let mut jumping = previous_jump;
        for entry in &choice.schedule.entries {
            if let Some(jump) = entry.5 {
                if jump && !jumping {
                    ctx.fitted.push((player, entry.0, FittedKind::Jump));
                }
                jumping = jump;
            }
        }
        self.ground_schedules.push((player, choice.schedule));
    }

    /// Replaces the car's air schedule with one to its next update, when the inference has one.
    fn plan_air(&mut self, ctx: &mut FrameContext, car: &NetworkCar, player: PlayerIndex) {
        self.air_schedules
            .retain(|schedule| schedule.player != player);
        let state = *self.arena.get_car_state(player.get());
        let now = self.arena.tick_count();
        let query = AirScheduleQuery {
            index: ctx.index.get(),
            car,
            state: &state,
            ticks_before: self.car_ticks(car, ctx.index.get(), ctx.simulated, ctx.gap),
            player,
            hitbox: self.players.players[player.get()].hitbox,
            now,
        };
        let press = self
            .pending_dodges
            .iter()
            .find(|d| d.player == player && d.start_tick > now)
            .map(|d| PressInFlight {
                start_tick: d.start_tick,
                pitch: d.pitch,
                yaw: d.yaw,
            });
        if let Some((schedule, shift)) = self.inference.air_schedule(&query, press) {
            if shift != 0 {
                // The solution moved the flip's start: a pending press by the shift, a flip under way by its
                // flip time.
                if let Some(d) = self
                    .pending_dodges
                    .iter_mut()
                    .find(|d| d.player == player && d.start_tick > now)
                {
                    d.start_tick =
                        (d.start_tick as i64 + i64::from(shift)).max(now as i64 + 1) as u64;
                    d.end_tick = d.end_tick.max(d.start_tick);
                    if let Some(h) = d.hold_until {
                        d.hold_until = (d.start_tick >= 2)
                            .then(|| h.min(d.start_tick - 2))
                            .filter(|&clamped| clamped > now);
                    }
                } else if state.is_flipping {
                    self.arena.edit_car_state(player.get(), |s| {
                        s.flip_time = (s.flip_time + shift as f32 / 120.0).max(0.0);
                    });
                }
            }
            ctx.fitted.push((
                player,
                now,
                FittedKind::Air {
                    span_ticks: schedule.end_tick - now,
                },
            ));
            self.air_schedules.push(schedule);
        }
    }

    /// Spawn poses. Before its first rigid-body update a car starts from the replay's spawn pose (inferred),
    /// and the car it stands for is kept out of collisions until that update (a respawned car whose real
    /// self already hit the ball before the pose was taken would hit it again). RocketSim has no
    /// per-car collision switch other than the demolished state, so the car is held demolished inside the
    /// simulation and exported as not demolished. The hold belongs to the car life that started it, and
    /// lasts while the car has no body in this frame, also when it has no spawn pose any more (in a
    /// withheld frame the body is hidden but the spawn pose's disappearance is not).
    fn spawn(&mut self, car: &NetworkCar, player: PlayerIndex, state: &mut CarState) -> bool {
        let mut dirty = false;
        let track = self.cars.entry(car.life).or_default();
        if car.body.position.is_none()
            && let Some(spawn) = &car.spawn_pose
            && !track.spawn_started
        {
            track.spawn_started = true;
            state.phys.pos = Vec3A::from(spawn.position);
            if let Some([x, y, z, w]) = spawn.rotation {
                state.phys.rot_mat = Mat3A::from_quat(Quat::from_xyzw(x, y, z, w));
            }
            state.phys.vel = Vec3A::ZERO;
            state.phys.ang_vel = Vec3A::ZERO;
            dirty = true;
            self.diagnostics.cars_started_from_spawn_pose += 1;
        }
        let spawn_demolished = track.spawn_demolished;
        // Another car life on the player ends a hold.
        if self
            .holds
            .spawning
            .get(&player)
            .is_some_and(|&life| life != car.life)
        {
            self.holds.spawning.remove(&player);
            if state.is_demoed && !self.holds.wrecks.contains_key(&player) {
                state.is_demoed = false;
                state.demo_respawn_timer = 0.0;
                dirty = true;
            }
        }
        if car.body.position.is_none()
            && (car.spawn_pose.is_some() || self.holds.spawning.get(&player) == Some(&car.life))
            && !spawn_demolished
        {
            self.holds.spawning.insert(player, car.life);
            if !state.is_demoed || state.demo_respawn_timer < 3.0 {
                state.is_demoed = true;
                state.demo_respawn_timer = 3.0;
                dirty = true;
            }
        } else if car.body.position.is_some()
            && self.holds.spawning.remove(&player).is_some()
            && state.is_demoed
        {
            state.is_demoed = false;
            state.demo_respawn_timer = 0.0;
            dirty = true;
        }
        dirty
    }

    /// Sleeping updates and wrecks. A sleeping update zeroes the omitted velocities. A wreck (a demolished
    /// car's body the replay still sends: no active player link, or a goal explosion's victim) is held
    /// demolished until the player's next car life or a live update; a sleeping update of a car whose link
    /// is inactive starts the hold (inferred). Then an active car the simulation thinks demolished is
    /// corrected, unless an observed demolition or a hold explains it.
    fn wreck(
        &mut self,
        ctx: &mut FrameContext,
        car: &NetworkCar,
        player: PlayerIndex,
        state: &mut CarState,
    ) -> bool {
        let frame = ctx.index;
        let mut dirty = false;
        let sleeping_now = zero_sleeping_velocity(&mut state.phys, &car.body, frame);
        if let Some(changed) = sleeping_now {
            dirty |= changed;
            ctx.sleeping_velocity_zeroed.push(Some(car.life.actor));
            self.diagnostics.sleeping_car_updates += 1;
        }
        let live_update = car.player_link_active
            && car.body.position.as_ref().is_some_and(|p| p.frame == frame)
            && !car.body.sleeping.as_ref().is_some_and(|s| s.value);
        if let Some(&(held, _)) = self.holds.wrecks.get(&player)
            && (held != car.life || live_update)
        {
            self.holds.wrecks.remove(&player);
            // A new car held on its spawn pose stays out of collisions.
            if state.is_demoed && !self.holds.spawning.contains_key(&player) {
                state.is_demoed = false;
                state.demo_respawn_timer = 0.0;
                dirty = true;
            }
            self.diagnostics.wrecks_released += 1;
        }
        // A wreck whose sleeping update comes with the report of the demolition that made it is held from the
        // end of the interval, where that demolition is applied, so that the bump is still simulated. The
        // demolitions are applied only in a simulated, non-withheld frame; elsewhere the sleeping update
        // starts the hold.
        let demolitions_applied = ctx.simulated && !ctx.withheld;
        let reported_now =
            |events: &[NetworkEvent], report_filter: fn(&DemolitionReport, bool) -> bool| {
                events.iter().any(|event| {
                matches!(event, NetworkEvent::Demolition { report, victim_car: Some(v), repeat, .. }
                    if report_filter(report, *repeat) && *v == car.life.actor)
            })
            };
        let frame_events = &self.network.frames[frame.get()].events;
        let demolished_now = demolitions_applied
            && reported_now(frame_events, |report, repeat| {
                *report != DemolitionReport::GoalExplosion && !repeat
            });
        if sleeping_now.is_some()
            && !car.player_link_active
            && !ctx.withheld
            && !demolished_now
            && !self.holds.wrecks.contains_key(&player)
        {
            // A goal-explosion report for this car in the frame is the observed reason (counted where it is
            // applied); only a wreck without one is inferred.
            let observed = reported_now(frame_events, |report, _| {
                *report == DemolitionReport::GoalExplosion
            });
            self.holds
                .wrecks
                .insert(player, (car.life, HoldSource::Inferred));
            if !observed {
                ctx.wrecks_inferred.push(car.life.actor);
                self.diagnostics.wrecks_inferred += 1;
            }
        }
        if self
            .holds
            .wrecks
            .get(&player)
            .is_some_and(|&(life, _)| life == car.life)
            && (!state.is_demoed || state.demo_respawn_timer < 3.0)
        {
            state.is_demoed = true;
            state.demo_respawn_timer = 3.0;
            dirty = true;
        }
        if car.player_link_active
            && state.is_demoed
            && !self.holds.wrecks.contains_key(&player)
            && !self.holds.spawning.contains_key(&player)
            && self
                .holds
                .demolished_until
                .get(&player)
                .is_none_or(|&until| ctx.replay_tick >= until)
        {
            state.is_demoed = false;
            state.demo_respawn_timer = 0.0;
            self.diagnostics.active_car_demolition_corrections += 1;
            dirty = true;
        }
        dirty
    }

    /// Actions from the counters. A dodge counter turning odd with a torque is a dodge: pressed now when its
    /// impulse is not in the updates yet, else only the flip state is set. A double-jump counter turning odd
    /// is a double jump the same way (a leading car's deferred, `lead_double_jump_delay`). When airborne, counters
    /// that changed since the car last stood on the ground set the jump, double-jump and flip flags the updates
    /// imply.
    #[allow(clippy::too_many_arguments)]
    fn actions(
        &mut self,
        ctx: &FrameContext,
        car: &NetworkCar,
        state: &mut CarState,
        new_life: bool,
        player: PlayerIndex,
        pre_vel: Vec3A,
        pre_up: Vec3A,
    ) -> (Press, bool) {
        let frame = ctx.index;
        let mut press = Press::default();
        let mut dirty = false;
        if new_life {
            self.deferred_dodges
                .retain(|d| d.player != player || d.life == car.life);
            self.pending_dodges
                .retain(|d| d.player != player || d.life == car.life);
            self.lead_releases.retain(|&(_, s)| s != player.get());
            self.ground_schedules.retain(|(p, _)| *p != player);
            self.air_schedules.retain(|s| s.player != player);
        }
        let pending_dodge = self.dodge_pending(player);
        let early = |kind: fn(&super::EarlyKind) -> bool| {
            self.early_presses
                .iter()
                .any(|p| p.life == car.life && p.applied && kind(&p.kind))
        };
        // A press RocketSim already applied in this interval: its flags are the simulation's own.
        let early_dodge = early(|k| matches!(k, super::EarlyKind::Dodge { .. }));
        let early_double = early(|k| *k == super::EarlyKind::DoubleJump);
        let handled = self.inference.dodge_handled(car.life, frame.get()) || early_dodge;
        let fresh = |value: &Option<NetworkValue<u8>>| {
            value.as_ref().filter(|v| v.frame == frame).map(|v| v.value)
        };
        let rising = |previous: Option<u8>, now: u8| {
            previous.map_or(now % 2 == 1, |p| p % 2 == 0 && now % 2 == 1)
        };
        let leads_now = self.leads(car.life);
        let now_tick = self.arena.tick_count();
        if let Some(raw) = fresh(&car.inputs.dodge_active_raw)
            && raw % 2 == 0
        {
            // Keep a leading car's deferred dodge while its delayed impulse window is still ahead
            // (protects wavedashes/walldashes whose counter turns even before the delayed body update).
            self.deferred_dodges.retain(|d| {
                d.life != car.life
                    || (d.pitch == 0.0 && d.yaw == 0.0)
                    || (leads_now && d.from > now_tick)
            });
        }
        // A flip reset inferred since the last frame (`infer_flip_resets`), or below.
        let mut inferred_reset = self.inferred_resets.remove(&player.get());
        // A reset RocketSim made on the ball since the last frame (`note_ball_resets`).
        let ball_reset = self.ball_resets.remove(&player.get());
        let jump_held_now = state.prev_controls().jump;
        // A leading car's double jump or unfitted dodge comes after its counter (`lead_double_jump_delay`).
        let lead_delay = ((fresh(&car.inputs.double_jump_active_raw).is_some()
            || fresh(&car.inputs.dodge_active_raw).is_some())
            && leads_now)
            .then(|| self.inference.control_shift(car.life))
            .flatten()
            .map(super::lead_double_jump_delay);
        let track = self.cars.entry(car.life).or_default();
        if !state.is_on_ground() {
            track.airborne_frame = Some(frame.get());
        }
        if let Some(raw) = fresh(&car.inputs.dodge_active_raw) {
            let activated = rising(track.last_dodge_raw.replace(raw), raw);
            let torque = dodge_torque(&self.network.frames, frame.get(), car);
            if activated && torque.is_some() {
                self.diagnostics.dodge_activations += 1;
            }
            let already_deferred = self
                .deferred_dodges
                .iter()
                .any(|d| d.life == car.life && d.from > 0);
            if activated
                && !handled
                && !already_deferred
                && let Some([tx, ty, _]) = torque
            {
                let (pitch, yaw) = (-ty / 2.24, -tx / 2.60);
                if (pitch * pitch + yaw * yaw).sqrt() > 0.01 {
                    if dodge_impulse_unseen(car, frame, state) {
                        let now = self.arena.tick_count();
                        if let Some(delay) = lead_delay.filter(|&d| d > 0) {
                            self.lead_releases.retain(|&(_, s)| s != player.get());
                            self.deferred_dodges.push(super::DeferredDodge {
                                player,
                                life: car.life,
                                pitch,
                                yaw,
                                from: now + delay,
                                until: now + delay + 60,
                            });
                        } else if now < 240
                            && self.inference.control_shift(car.life).is_none()
                            && let Some((dt, true)) = next_vel_jump_ticks(
                                &self.network.frames,
                                self.options.withheld.as_deref(),
                                frame.get(),
                                car.life,
                                state.phys.vel,
                                state.phys.ang_vel,
                                state.phys.rot_mat.z_axis,
                                32,
                                |dv, dw, _, _| dv.with_z(0.0).length() > 250.0 && dw > 2.0,
                            )
                        {
                            // First kickoff before `control_shift` warms up: a leading car's dodge counter
                            // turns odd frames ahead of the actual flip impulse and torque jump.
                            self.lead_releases.retain(|&(_, s)| s != player.get());
                            self.deferred_dodges.push(super::DeferredDodge {
                                player,
                                life: car.life,
                                pitch,
                                yaw,
                                from: now + dt,
                                until: now + dt + 60,
                            });
                        } else if !defer_held_press(
                            &mut self.lead_releases,
                            &mut self.deferred_dodges,
                            now,
                            (player, car.life),
                            (pitch, yaw),
                            jump_held_now,
                        ) {
                            press = Press {
                                jump: true,
                                pitch,
                                yaw,
                            };
                        }
                    } else if !state.is_on_ground() || state.phys.pos.z > 50.0 {
                        let dv_xy_now = (state.phys.vel - pre_vel).with_z(0.0).length();
                        let impulse_later = (dv_xy_now < 120.0)
                            .then(|| {
                                any_fresh_vel_jump_ticks(
                                    &self.network.frames,
                                    self.options.withheld.as_deref(),
                                    frame.get(),
                                    car.life,
                                    state.phys.vel,
                                    32,
                                    |dv| dv.with_z(0.0).length() > 250.0,
                                )
                            })
                            .flatten();
                        if let Some(dt) = impulse_later {
                            let now = self.arena.tick_count();
                            let from =
                                now + lead_delay.unwrap_or(if now < 240 { dt } else { 1 }).max(1);
                            self.lead_releases.retain(|&(_, s)| s != player.get());
                            self.deferred_dodges.push(super::DeferredDodge {
                                player,
                                life: car.life,
                                pitch,
                                yaw,
                                from,
                                until: from + 60,
                            });
                        } else {
                            if !state.is_on_ground() && !state.has_flip_or_jump() {
                                // The car could not flip in the simulation: a reset it missed (`infer_flip_resets`).
                                super::reports::reset_flip(state);
                                self.diagnostics.flip_resets_inferred += 1;
                                inferred_reset = true;
                            }
                            state.has_jumped = true;
                            state.has_flipped = true;
                            state.is_flipping = true;
                            state.is_jumping = false;
                            state.flip_rel_torque = Vec3A::new(tx / 2.60, ty / 2.24, 0.0);
                            state.flip_time = 0.0;
                            dirty = true;
                        }
                    } else {
                        // The counter leads the updates: the car is still on the ground here.
                        self.deferred_dodges.push(super::DeferredDodge {
                            player,
                            life: car.life,
                            pitch,
                            yaw,
                            from: 0,
                            until: self.arena.tick_count() + 60,
                        });
                    }
                }
            }
        }
        if let Some(raw) = fresh(&car.inputs.double_jump_active_raw) {
            let activated = rising(track.last_double_jump_raw.replace(raw), raw);
            // Already deferred before the update (`plan_early_presses`).
            let deferred = self
                .deferred_dodges
                .iter()
                .any(|d| d.life == car.life && d.from > 0);
            if activated && !press.jump && !early_double && !deferred {
                if dodge_impulse_unseen(car, frame, state) {
                    // A jump press with no direction is RocketSim's double jump.
                    let now = self.arena.tick_count();
                    if let Some(delay) = lead_delay.filter(|&d| d > 0) {
                        self.lead_releases.retain(|&(_, s)| s != player.get());
                        self.deferred_dodges.push(super::DeferredDodge {
                            player,
                            life: car.life,
                            pitch: 0.0,
                            yaw: 0.0,
                            from: now + delay,
                            until: now + delay + 60,
                        });
                    } else if !defer_held_press(
                        &mut self.lead_releases,
                        &mut self.deferred_dodges,
                        now,
                        (player, car.life),
                        (0.0, 0.0),
                        jump_held_now,
                    ) {
                        press = Press {
                            jump: true,
                            pitch: 0.0,
                            yaw: 0.0,
                        };
                    }
                } else if !state.is_on_ground() || state.phys.pos.z > 50.0 {
                    let dv_up_now = (state.phys.vel - pre_vel).dot(pre_up);
                    let up_now = state.phys.rot_mat.z_axis;
                    let impulse_later = (dv_up_now < 120.0)
                        .then(|| {
                            any_fresh_vel_jump_ticks(
                                &self.network.frames,
                                self.options.withheld.as_deref(),
                                frame.get(),
                                car.life,
                                state.phys.vel,
                                32,
                                |dv| dv.dot(up_now) > 200.0,
                            )
                        })
                        .flatten();
                    if let Some(dt) = impulse_later {
                        let now = self.arena.tick_count();
                        let from =
                            now + lead_delay.unwrap_or(if now < 240 { dt } else { 1 }).max(1);
                        self.lead_releases.retain(|&(_, s)| s != player.get());
                        self.deferred_dodges.push(super::DeferredDodge {
                            player,
                            life: car.life,
                            pitch: 0.0,
                            yaw: 0.0,
                            from,
                            until: from + 60,
                        });
                    } else {
                        // The velocity update at the activation already holds the impulse: only the flags.
                        state.has_jumped = true;
                        state.has_double_jumped = true;
                        state.is_jumping = false;
                        dirty = true;
                    }
                } else {
                    // The counter leads the updates: the car is still on the ground here. Pressed once it is in
                    // the air, as a dodge is; without it the counter rule set the flag in a later frame and the
                    // controls never showed the press.
                    self.deferred_dodges.push(super::DeferredDodge {
                        player,
                        life: car.life,
                        pitch: 0.0,
                        yaw: 0.0,
                        from: 0,
                        until: self.arena.tick_count() + 60,
                    });
                }
            }
        }
        // A jump the updates already show is held while its counter is odd: holding jump adds force for up to 24
        // ticks. The car is set jumping (no second impulse), with the ticks since the press from its rise speed:
        // the impulse of 291.7 UU/s, then 1,458.3 UU/s^2 of hold force against 650 of gravity. Releasing at the
        // update that shows the jump, as before, cut the hold short (RESULTS.md, "Inputs between frames").
        if let Some(raw) = fresh(&car.inputs.jump_active_raw) {
            track.jump_held = false;
            if raw % 2 == 1 && !press.jump && !jump_impulse_unseen(car, frame, state) {
                if state.is_jumping {
                    track.jump_held = true;
                } else if let Some(v) = car
                    .body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame)
                    && !state.has_jumped
                {
                    let up = state.phys.rot_mat.z_axis;
                    let rise = Vec3A::from(v.value).dot(up);
                    if rise > 150.0 {
                        let accel = (1458.333 - 650.0 * up.z).max(100.0);
                        let ticks = ((rise - 291.667) / accel * 120.0).round().clamp(1.0, 23.0);
                        state.has_jumped = true;
                        state.is_jumping = true;
                        state.jump_ticks = ticks as u32;
                        track.jump_held = true;
                        dirty = true;
                    }
                }
            }
        }
        let counter = |v: &Option<NetworkValue<u8>>| v.as_ref().map_or(0, |v| v.value);
        let current = [
            counter(&car.inputs.jump_active_raw),
            counter(&car.inputs.double_jump_active_raw),
            counter(&car.inputs.dodge_active_raw),
        ];
        if new_life {
            track.ground_counters = None;
        } else if (state.is_on_ground() || ball_reset)
            && let Some(previous) = track.last_counters
        {
            track.ground_counters = Some(previous);
        }
        let previous = track.last_counters.replace(current);
        if !state.is_on_ground()
            && let Some(ground) = track.ground_counters
        {
            let (jumped, double_jumped, flipped) = (
                current[0] != ground[0],
                current[1] != ground[1],
                current[2] != ground[2],
            );
            let frames = &self.network.frames;
            let time = frames[frame.get()].time;
            // Seconds since the counter last changed (the frame of its value).
            let since = |v: &Option<NetworkValue<u8>>| {
                v.as_ref()
                    .map_or(0.0, |v| (time - frames[v.frame.get()].time).max(0.0))
            };
            // An action pressed now, or a dodge planned for later, is applied by the simulation itself;
            // setting its flag first would block it (and setting `air_time_since_jump` from an old pre-reset
            // `jump_active_raw` when `!jumped` expires ceiling/wall/ball flip resets before the press fires).
            let acting = press.jump
                || pending_dodge
                || self.deferred_dodges.iter().any(|d| d.life == car.life)
                || self
                    .early_presses
                    .iter()
                    .any(|p| p.life == car.life && !p.applied && p.kind != super::EarlyKind::Jump);
            if !state.has_jumped {
                if jumped {
                    state.has_jumped = true;
                    state.air_time_since_jump = state
                        .air_time_since_jump
                        .max(since(&car.inputs.jump_active_raw));
                    dirty = true;
                } else if (double_jumped || flipped) && !acting {
                    state.has_jumped = true;
                    dirty = true;
                }
            }
            if double_jumped && !state.has_double_jumped && !acting {
                state.has_double_jumped = true;
                state.has_jumped = true;
                dirty = true;
            }
            if flipped && !state.has_flipped && !acting {
                if state.has_double_jumped {
                    // A flip after the double jump: a reset the simulation missed (`infer_flip_resets`).
                    state.has_double_jumped = false;
                    self.diagnostics.flip_resets_inferred += 1;
                    inferred_reset = true;
                }
                let was_jumping = state.is_jumping;
                state.has_flipped = true;
                state.has_jumped = true;
                state.is_jumping = false;
                let elapsed = since(&car.inputs.dodge_active_raw);
                if !was_jumping
                    && !leads_now
                    && current[2] % 2 == 1
                    && elapsed > 0.0
                    && elapsed < rocketsim::consts::car::flip::TORQUE_TIME
                    && let Some([tx, ty, _]) = dodge_torque(&self.network.frames, frame.get(), car)
                    && (tx / 2.60).hypot(ty / 2.24) > 0.01
                {
                    state.is_flipping = true;
                    state.flip_time = elapsed;
                    state.flip_rel_torque = Vec3A::new(tx / 2.60, ty / 2.24, 0.0);
                } else {
                    // RocketSim's `flip_time` counts from the end of the flip's torque (0.65 s after its start), and the
                    // pitch stays locked for 0.3 s after that: the time since the flip ended, so that the lock ends on time.
                    state.flip_time =
                        (elapsed - rocketsim::consts::car::flip::TORQUE_TIME).clamp(0.0, 1.0);
                }
                dirty = true;
            }
        }
        if inferred_reset && let Some(track) = self.cars.get_mut(&car.life) {
            // As after an observed reset: the counters before this frame are the new baseline, so the counter
            // rule does not set the flags the reset cleared again (this frame's action is the simulation's own).
            track.ground_counters = previous;
        }
        (press, dirty)
    }

    /// The controls the car drives on with: the network values; jump only while its counter says a jump the
    /// updates have not shown; in the air, the persisted air controls of the last span or the steer as yaw
    /// (roll with the handbrake); a press from this frame's counters.
    fn controls(
        &mut self,
        ctx: &FrameContext,
        car: &NetworkCar,
        state: &CarState,
        new_life: bool,
        press: &Press,
        player: PlayerIndex,
    ) -> (CarControls, bool) {
        let frame = ctx.index;
        let mut controls = network_controls(car);
        let leads = self.leads(car.life);
        let now_tick = self.arena.tick_count();
        let kickoff_early_jump = now_tick < 240
            && !leads
            && self.inference.control_shift(car.life).is_none()
            && car
                .inputs
                .jump_active_raw
                .as_ref()
                .is_some_and(|raw| raw.frame == frame && raw.value % 2 == 1)
            && jump_impulse_unseen(car, frame, state)
            && kickoff_jump_is_later(
                &self.network.frames,
                self.options.withheld.as_deref(),
                frame.get(),
                car.life,
                state.phys.pos,
                state.phys.rot_mat.z_axis,
            );
        let track = self.cars.entry(car.life).or_default();
        if let Some(raw) = car
            .inputs
            .jump_active_raw
            .as_ref()
            .filter(|raw| raw.frame == frame)
        {
            // A leading car's jump counter turns odd 10-25 ticks before takeoff: pressing immediately on
            // `jump_impulse_unseen` launches a phantom early jump that corrupts `has_jumped`/`is_jumping`.
            // Let `fit_jump_timing` / `fit_ground_flip` / `plan_early_presses` place the actual takeoff.
            let allow_unseen =
                !leads && !kickoff_early_jump && jump_impulse_unseen(car, frame, state);
            track.jump_gate = Some(raw.value % 2 == 1 && (allow_unseen || track.jump_held));
        }
        controls.jump &= track.jump_gate.unwrap_or(false);
        // A leading car's jump stays held until its release (`lead_releases`, or velocity-fitted
        // `plan_jump_release` while still pushing), unless an immediate deferred dodge is waiting;
        // an extended `ground_flip` hold or a non-leading hold confirmed by the next velocity update
        // likewise keeps jump held past this update so `plan_jump_release` times the exact release.
        let slot = player.get();
        let immediate_deferred = self
            .deferred_dodges
            .iter()
            .any(|d| d.life == car.life && d.from == 0);
        if immediate_deferred {
            controls.jump = false;
        }
        let non_lead_hold = !leads
            && ctx.in_play
            && !ctx.withheld
            && !new_life
            && state.is_jumping
            && state.jump_ticks < 24
            && self.arena.get_car_controls(slot).jump
            && !controls.jump
            && !immediate_deferred
            && !state.has_flipped
            && !state.has_double_jumped
            && jump_hold_continues(
                &self.network.frames,
                self.options.withheld.as_deref(),
                self.ticks,
                frame.get(),
                car.life,
                self.car_ticks(car, frame.get(), ctx.simulated, ctx.gap),
                state,
            );
        let next_tick = now_tick + 1;
        let dodge_hold = !immediate_deferred
            && state.is_jumping
            && state.jump_ticks < 24
            && self.pending_dodges.iter().any(|d| {
                d.player == player
                    && d.hold_until.is_some_and(|h| next_tick <= h)
                    && next_tick + 1 < d.start_tick
            });
        if !controls.jump
            && !immediate_deferred
            && !state.has_flipped
            && !state.has_double_jumped
            && self.arena.get_car_controls(slot).jump
            && (self.lead_releases.iter().any(|&(_, s)| s == slot)
                || (leads && state.is_jumping && state.jump_ticks < 24)
                || dodge_hold
                || non_lead_hold)
        {
            controls.jump = true;
        }
        // Once airborne, `jump_active_raw` may only continue an already-held ground jump, never start
        // a rising edge that RocketSim would interpret as a phantom double jump or flip.
        let already_held = self.arena.get_car_controls(slot).jump;
        if !state.is_on_ground() && (!state.is_jumping || !already_held) {
            controls.jump = false;
        }
        let airborne = !state.is_on_ground() || (new_life && state.phys.pos.z > 50.0);
        // A car showing its controls ahead of their effect keeps the boost, throttle, steer and handbrake its shifted switches set.
        if ctx.simulated && !ctx.withheld && !new_life && leads {
            let current = self.arena.get_car_controls(player.get());
            controls.throttle = current.throttle;
            controls.boost = current.boost;
            controls.steer = current.steer;
            controls.handbrake = current.handbrake;
        }
        let mut air_controls_applied = None;
        if airborne
            && !press.jump
            && ctx.in_play
            && let Some((air, source)) = self.inference.air_controls(frame.get(), car, &controls)
        {
            controls.pitch = air.pitch;
            controls.yaw = air.yaw;
            controls.roll = air.roll;
            air_controls_applied = Some(source);
        }
        let query = self.fit_query(ctx, car, player, state, &controls, new_life);
        let flip_cancel = self.inference.flip_pitch(&query, airborne, press.jump);
        if let Some(pitch) = flip_cancel {
            controls.pitch = pitch;
        }
        if air_controls_applied.is_none() && airborne {
            if controls.handbrake {
                controls.roll = controls.steer;
            } else {
                controls.yaw = controls.steer;
            }
        }
        if press.jump {
            self.action_presses.insert(player.get());
            controls.jump = true;
            controls.pitch = press.pitch;
            controls.yaw = press.yaw;
            // The dodge direction is (-pitch, yaw + roll): a roll left over would turn it.
            controls.roll = 0.0;
        }
        let air_source = if press.jump {
            AirControlSource::Press
        } else if flip_cancel.is_some() {
            AirControlSource::FlipCancel
        } else if let Some(source) = air_controls_applied {
            source
        } else if airborne {
            AirControlSource::Steer
        } else {
            AirControlSource::Unset
        };
        *super::sources(&mut self.control_sources, player.get()) =
            (air_source, GroundControlSource::Network);
        (controls, airborne)
    }
}

/// Ticks after `from_frame` to the first consecutive fresh velocity/angular-velocity step of `life`
/// within `max_ticks` (respecting active play and `withheld`) satisfying `pred(step_dv, step_dw, pos_z, up)`,
/// together with whether at least one earlier fresh velocity update did not satisfy `pred`.
#[allow(clippy::too_many_arguments)]
pub(super) fn next_vel_jump_ticks(
    frames: &[crate::decode::NetworkFrame],
    withheld: Option<&[bool]>,
    from_frame: usize,
    life: CarLife,
    base_vel: Vec3A,
    base_ang: Vec3A,
    base_up: Vec3A,
    max_ticks: i64,
    pred: impl Fn(Vec3A, f32, f32, Vec3A) -> bool,
) -> Option<(u64, bool)> {
    let t0 = f64::from(frames[from_frame].time);
    let mut prev_vel = base_vel;
    let mut prev_ang = base_ang;
    let mut seen_quiet = false;
    for (g, frame) in frames.iter().enumerate().skip(from_frame + 1) {
        let dt = ((f64::from(frame.time) - t0) * 120.0).round() as i64;
        if dt > max_ticks {
            break;
        }
        if !frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == crate::decode::GameState::Active)
            || withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false))
        {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == life) else {
            break;
        };
        if let Some(v) = other
            .body
            .linear_velocity
            .as_ref()
            .filter(|v| v.frame.get() == g)
        {
            let vel = Vec3A::from(v.value);
            let ang = other
                .body
                .angular_velocity_raw
                .as_ref()
                .filter(|w| w.frame.get() == g)
                .map_or(prev_ang, |w| Vec3A::from(w.value) * 0.01);
            let pos_z = other.body.position.as_ref().map_or(100.0, |p| p.value[2]);
            let up = other
                .body
                .rotation
                .as_ref()
                .filter(|r| r.frame.get() == g)
                .and_then(|r| {
                    let [x, y, z, w] = r.value;
                    let q = Quat::from_xyzw(x, y, z, w);
                    (q.is_finite() && q.length_squared() > 0.5)
                        .then(|| Mat3A::from_quat(q.normalize()).z_axis)
                })
                .unwrap_or(base_up);
            if pred(vel - prev_vel, (ang - prev_ang).length(), pos_z, up) {
                return Some((dt.max(1) as u64, seen_quiet));
            }
            prev_vel = vel;
            prev_ang = ang;
            seen_quiet = true;
        }
    }
    None
}

/// Ticks after `from_frame` to the first fresh velocity update of `life` within `max_ticks` ticks
/// (respecting `withheld`) satisfying `pred(vel - base_vel)`, used to detect when a dodge or
/// double-jump counter rose on a pre-impulse update (such as takeoff) before the air press fired.
fn any_fresh_vel_jump_ticks(
    frames: &[crate::decode::NetworkFrame],
    withheld: Option<&[bool]>,
    from_frame: usize,
    life: CarLife,
    base_vel: Vec3A,
    max_ticks: i64,
    pred: impl Fn(Vec3A) -> bool,
) -> Option<u64> {
    let t0 = f64::from(frames[from_frame].time);
    for (g, frame) in frames.iter().enumerate().skip(from_frame + 1) {
        let dt = ((f64::from(frame.time) - t0) * 120.0).round() as i64;
        if dt > max_ticks {
            break;
        }
        if withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false)) {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == life) else {
            break;
        };
        if let Some(v) = other
            .body
            .linear_velocity
            .as_ref()
            .filter(|v| v.frame.get() == g)
            && pred(Vec3A::from(v.value) - base_vel)
        {
            return Some(dt.max(1) as u64);
        }
    }
    None
}

/// During the first kickoff (`now < 240`, before `control_shift` warms up), checks whether a fresh
/// `jump_active_raw` rising edge on `from_frame` leads the actual takeoff: either at least one fresh
/// velocity update >= 6 ticks later still has `vel.dot(up) < 120`, followed by a takeoff (`vel.dot(up) > 150`)
/// within 44 ticks, or the first post-takeoff update lands at `dt >= 10` ticks with far too little altitude
/// gain along `base_up` for the jump to have started at `from_frame`.
fn kickoff_jump_is_later(
    frames: &[crate::decode::NetworkFrame],
    withheld: Option<&[bool]>,
    from_frame: usize,
    life: CarLife,
    base_pos: Vec3A,
    base_up: Vec3A,
) -> bool {
    let t0 = f64::from(frames[from_frame].time);
    let mut seen_quiet_after_6 = false;
    for (g, frame) in frames.iter().enumerate().skip(from_frame + 1) {
        let dt = ((f64::from(frame.time) - t0) * 120.0).round() as i64;
        if dt > 44 {
            break;
        }
        if !frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == crate::decode::GameState::Active)
            || withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false))
        {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == life) else {
            break;
        };
        if let Some(v) = other
            .body
            .linear_velocity
            .as_ref()
            .filter(|v| v.frame.get() == g)
        {
            let up = other
                .body
                .rotation
                .as_ref()
                .filter(|r| r.frame.get() == g)
                .and_then(|r| {
                    let [x, y, z, w] = r.value;
                    let q = Quat::from_xyzw(x, y, z, w);
                    (q.is_finite() && q.length_squared() > 0.5)
                        .then(|| Mat3A::from_quat(q.normalize()).z_axis)
                })
                .unwrap_or(base_up);
            let rise = Vec3A::from(v.value).dot(up);
            if rise > 150.0 {
                if seen_quiet_after_6 {
                    return true;
                }
                if dt >= 10
                    && let Some(p) = other.body.position.as_ref().filter(|p| p.frame.get() == g)
                {
                    let dz = (Vec3A::from(p.value) - base_pos).dot(base_up);
                    let dt_eff = (dt - 4) as f32;
                    let dz_min = (291.667 * dt_eff - 0.5 * 650.0 * dt_eff * dt_eff / 120.0) / 120.0;
                    if dz.is_finite() && dz < dz_min - 10.0 {
                        return true;
                    }
                }
                return false;
            }
            if dt >= 6 && rise < 120.0 {
                seen_quiet_after_6 = true;
            }
        }
    }
    false
}

/// Checks whether a non-leading car whose jump counter turned even at `from_frame` (which is
/// `ticks_before` ticks after the update tick) actually kept holding jump past this update, as
/// confirmed by the next fresh velocity update within 24 ticks.
fn jump_hold_continues(
    frames: &[crate::decode::NetworkFrame],
    withheld: Option<&[bool]>,
    ticks: Option<&crate::update_ticks::UpdateTicks>,
    from_frame: usize,
    life: CarLife,
    ticks_before: u64,
    state: &CarState,
) -> bool {
    const HOLD: f32 = 4375.0 / 3.0;
    const MIN_TICKS: u32 = 3;
    const MAX_TICKS: u32 = 24;
    let first_time = f64::from(frames.first().map_or(0.0, |f| f.time));
    let timeline = |g: usize| ((f64::from(frames[g].time) - first_time) * 120.0).round() as i64;
    let t_b = timeline(from_frame) - ticks_before as i64;
    let base_car = frames[from_frame].cars.iter().find(|c| c.life == life);
    let base_dodge = base_car.and_then(|c| c.inputs.dodge_active_raw.as_ref().map(|v| v.value));
    let base_dj = base_car.and_then(|c| c.inputs.double_jump_active_raw.as_ref().map(|v| v.value));
    for (g, frame) in frames.iter().enumerate().skip(from_frame + 1) {
        if timeline(g) - t_b > 28 {
            break;
        }
        if !frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == crate::decode::GameState::Active)
            || withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false))
        {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == life) else {
            break;
        };
        let dodge_changed = other.inputs.dodge_active_raw.as_ref().map(|v| v.value) != base_dodge;
        let dj_changed = other
            .inputs
            .double_jump_active_raw
            .as_ref()
            .map(|v| v.value)
            != base_dj;
        let Some(v) = other
            .body
            .linear_velocity
            .as_ref()
            .filter(|v| v.frame.get() == g)
        else {
            continue;
        };
        let before = match ticks {
            Some(t) => t
                .cars
                .get(&(life, FrameIndex(g as u32)))
                .copied()
                .or(t.car_median[g])
                .map_or((timeline(g) - timeline(g - 1)).max(0) / 2, i64::from),
            None => 0,
        };
        let dt = (timeline(g) - before) - t_b;
        let min_owed = MIN_TICKS.saturating_sub(state.jump_ticks);
        if dt < 2 || (dt as u32) <= min_owed {
            // Within RocketSim's `MIN_TICKS` window, held and released jumps apply the exact same push
            // and are physically indistinguishable: continue to the next update where hold is observable.
            continue;
        }
        if dt > 24 {
            return false;
        }
        let end_up = other
            .body
            .rotation
            .as_ref()
            .filter(|r| r.frame.get() == g)
            .and_then(|r| {
                let [x, y, z, w] = r.value;
                let q = Quat::from_xyzw(x, y, z, w);
                (q.is_finite() && q.length_squared() > 0.5)
                    .then(|| Mat3A::from_quat(q.normalize()).z_axis)
            })
            .unwrap_or(state.phys.rot_mat.z_axis);
        let up = (state.phys.rot_mat.z_axis + end_up).normalize_or_zero();
        let dv = Vec3A::from(v.value) - state.phys.vel;
        let dv_up = dv.dot(up);
        let perp = (dv - up * dv_up).length();
        let action_changed = dodge_changed || dj_changed;
        let max_perp = if action_changed { 200.0 } else { 300.0 };
        if !dv_up.is_finite() || !perp.is_finite() || perp > max_perp {
            return false;
        }
        if dodge_changed {
            // A leading or pre-impulse dodge counter may turn odd before the flip fires; reject if
            // angular velocity already reflects flip torque.
            let dw = other
                .body
                .angular_velocity_raw
                .as_ref()
                .filter(|w| w.frame.get() == g)
                .map(|w| (Vec3A::from(w.value) * 0.01 - state.phys.ang_vel).length());
            if dw.is_none_or(|d| !d.is_finite() || d >= 3.0) {
                return false;
            }
        }
        let extra = (dv_up * 120.0 + (dt as f32) * 650.0 * up.z) / HOLD;
        let max_left = MAX_TICKS.saturating_sub(state.jump_ticks) as f32;
        let upper = (dt as f32).min(max_left) + if action_changed { 2.0 } else { 2.5 };
        return extra > min_owed as f32 + 0.75 && extra <= upper;
    }
    false
}

/// A press now while jump is still held (`prev_controls().jump` or a pending `lead_releases`) would not
/// produce a rising edge in RocketSim: release first (`press_deferred`) and press a tick later.
fn defer_held_press(
    lead_releases: &mut Vec<(u64, usize)>,
    deferred_dodges: &mut Vec<super::DeferredDodge>,
    now: u64,
    (player, life): (PlayerIndex, CarLife),
    (pitch, yaw): (f32, f32),
    jump_held_now: bool,
) -> bool {
    let slot = player.get();
    if !jump_held_now && !lead_releases.iter().any(|&(_, s)| s == slot) {
        return false;
    }
    lead_releases.retain(|&(_, s)| s != slot);
    deferred_dodges.push(super::DeferredDodge {
        player,
        life,
        pitch,
        yaw,
        from: 0,
        until: now + 60,
    });
    true
}

#[cfg(test)]
mod tests {
    use glam::Vec3A;
    use replicar_format::FrameIndex;
    use rocketsim::CarState;

    use super::{
        any_fresh_vel_jump_ticks, jump_hold_continues, kickoff_jump_is_later, next_vel_jump_ticks,
    };
    use crate::decode::{
        ActorId, CarLife, GameState, NetworkBody, NetworkCar, NetworkFrame, NetworkInputs,
        NetworkValue, ValueSource,
    };

    fn nv<T>(value: T, frame: u32) -> NetworkValue<T> {
        NetworkValue {
            value,
            frame: FrameIndex(frame),
            source: ValueSource::Replay,
        }
    }

    fn make_frame(
        idx: u32,
        tick: u32,
        life: CarLife,
        pos_z: f32,
        vel: [f32; 3],
        ang_raw: [f32; 3],
        active: bool,
    ) -> NetworkFrame {
        let car = NetworkCar {
            life,
            player: None,
            player_link_active: true,
            team: None,
            body_product_id: None,
            body: NetworkBody {
                position: Some(nv([0.0, 0.0, pos_z], idx)),
                rotation: Some(nv([0.0, 0.0, 0.0, 1.0], idx)),
                linear_velocity: Some(nv(vel, idx)),
                angular_velocity_raw: Some(nv(ang_raw, idx)),
                sleeping: None,
            },
            boost: None,
            boost_raw: None,
            inputs: NetworkInputs::default(),
            spawn_pose: None,
        };
        NetworkFrame {
            index: FrameIndex(idx),
            time: tick as f32 / 120.0,
            delta: 4.0 / 120.0,
            ball: None,
            cars: vec![car],
            players: Vec::new(),
            team_scores: [None, None],
            seconds_remaining: None,
            overtime: None,
            game_state: Some(nv(
                if active {
                    GameState::Active
                } else {
                    GameState::PostGoalScored
                },
                idx,
            )),
            events: Vec::new(),
            pad_records: Vec::new(),
        }
    }

    #[test]
    fn next_vel_jump_tracks_consecutive_steps_and_respects_boundaries() {
        let life = CarLife {
            actor: ActorId(1),
            created: FrameIndex(0),
        };
        // Gravity pulls vel_z down 398 -> 376 -> 354 across two quiet updates, then a double jump
        // adds +292 at tick 12 (+8t after frame 1): consecutive step detects +292 even though
        // total change vs frame 0 is smaller, and marks `seen_quiet == true`.
        let frames = vec![
            make_frame(0, 0, life, 80.0, [0.0, 0.0, 398.0], [0.0; 3], true),
            make_frame(1, 4, life, 92.0, [0.0, 0.0, 376.0], [0.0; 3], true),
            make_frame(2, 8, life, 104.0, [0.0, 0.0, 354.0], [0.0; 3], true),
            make_frame(3, 12, life, 120.0, [0.0, 0.0, 646.0], [0.0; 3], true),
        ];
        let dj_pred = |dv: Vec3A, _dw: f32, pos_z: f32, up: Vec3A| {
            let dv_up = dv.dot(up);
            dv_up > 200.0 && (dv - up * dv_up).length() < 150.0 && (pos_z > 30.0 || up.z < 0.7)
        };
        assert_eq!(
            next_vel_jump_ticks(
                &frames,
                None,
                0,
                life,
                Vec3A::new(0.0, 0.0, 398.0),
                Vec3A::ZERO,
                Vec3A::Z,
                24,
                dj_pred,
            ),
            Some((12, true))
        );
        // Withheld frame blocks lookahead past it.
        let withheld = [false, false, true, false];
        assert_eq!(
            next_vel_jump_ticks(
                &frames,
                Some(&withheld),
                0,
                life,
                Vec3A::new(0.0, 0.0, 398.0),
                Vec3A::ZERO,
                Vec3A::Z,
                24,
                dj_pred,
            ),
            None
        );
        // Inactive game_state stops lookahead.
        let mut ended = frames.clone();
        ended[2].game_state = Some(nv(GameState::PostGoalScored, 2));
        assert_eq!(
            next_vel_jump_ticks(
                &ended,
                None,
                0,
                life,
                Vec3A::new(0.0, 0.0, 398.0),
                Vec3A::ZERO,
                Vec3A::Z,
                24,
                dj_pred,
            ),
            None
        );
        // `any_fresh_vel_jump_ticks` returns exact tick offset to the first matching update.
        assert_eq!(
            any_fresh_vel_jump_ticks(
                &frames,
                None,
                0,
                life,
                Vec3A::new(0.0, 0.0, 398.0),
                24,
                |dv| dv.z > 200.0,
            ),
            Some(12)
        );
    }

    #[test]
    fn kickoff_jump_is_later_distinguishes_leading_from_immediate_takeoff() {
        let life = CarLife {
            actor: ActorId(2),
            created: FrameIndex(0),
        };
        let base_pos = Vec3A::new(0.0, 0.0, 17.0);
        // Leading car: counter rises at tick 0, grounded at tick 10 (dt >= 6), takeoff at tick 20.
        let leading = vec![
            make_frame(0, 0, life, 17.0, [0.0, -800.0, 0.0], [0.0; 3], true),
            make_frame(1, 10, life, 17.0, [0.0, -950.0, 0.1], [0.0; 3], true),
            make_frame(2, 20, life, 20.0, [0.0, -1020.0, 295.0], [0.0; 3], true),
        ];
        assert!(kickoff_jump_is_later(
            &leading,
            None,
            0,
            life,
            base_pos,
            Vec3A::Z
        ));
        // Large-gap leading kickoff: no intermediate update between tick 0 and tick 14,
        // but z only rose +7.4 UU (impossible if takeoff happened at tick 0).
        let large_gap_leading = vec![
            make_frame(0, 0, life, 17.0, [0.0, -776.0, 0.0], [0.0; 3], true),
            make_frame(1, 14, life, 24.4, [0.0, -948.0, 291.4], [0.0; 3], true),
        ];
        assert!(kickoff_jump_is_later(
            &large_gap_leading,
            None,
            0,
            life,
            base_pos,
            Vec3A::Z
        ));
        // Normal car: takeoff already present on the first update after the counter (tick 8).
        let normal = vec![
            make_frame(0, 0, life, 17.0, [0.0, -800.0, 0.0], [0.0; 3], true),
            make_frame(1, 8, life, 25.0, [0.0, -900.0, 310.0], [0.0; 3], true),
        ];
        assert!(!kickoff_jump_is_later(
            &normal,
            None,
            0,
            life,
            base_pos,
            Vec3A::Z
        ));
    }

    #[test]
    fn jump_hold_continues_detects_continued_hold_vs_release() {
        let life = CarLife {
            actor: ActorId(3),
            created: FrameIndex(0),
        };
        let mut st = CarState::default();
        st.phys.vel = Vec3A::new(-858.0, 1238.0, 300.0);
        st.is_jumping = true;
        st.jump_ticks = 2;
        // 9 ticks later, vel_z = 335 -> +35 + 48.75 gravity = 83.75 UU/s (~6.9 hold ticks > 1 min_owed).
        let continued = vec![
            make_frame(0, 0, life, 22.0, [-858.0, 1238.0, 300.0], [0.0; 3], true),
            make_frame(1, 9, life, 46.0, [-854.0, 1244.0, 335.0], [0.0; 3], true),
        ];
        assert!(jump_hold_continues(&continued, None, None, 0, life, 0, &st));
        // Released after MIN_TICKS (1 owed tick): vel_z = 300 + 12.15 - 48.75 = 263.4 -> does not continue.
        let released = vec![
            make_frame(0, 0, life, 22.0, [-858.0, 1238.0, 300.0], [0.0; 3], true),
            make_frame(1, 9, life, 42.0, [-854.0, 1244.0, 263.4], [0.0; 3], true),
        ];
        assert!(!jump_hold_continues(&released, None, None, 0, life, 0, &st));
        // Intermediate update inside MIN_TICKS (`jump_ticks = 1`, `min_owed = 2`, `dt = 2`) is
        // unobservable and must be skipped so the later update at `dt = 10` confirms continued hold.
        let mut st_early = st;
        st_early.phys.vel = Vec3A::new(1008.0, 251.0, 296.0);
        st_early.jump_ticks = 1;
        let skipped_min = vec![
            make_frame(0, 0, life, 19.5, [1008.0, 251.0, 296.0], [0.0; 3], true),
            make_frame(1, 2, life, 24.5, [1023.0, 256.0, 304.0], [0.0; 3], true),
            make_frame(2, 10, life, 46.2, [1109.0, 276.0, 346.5], [0.0; 3], true),
        ];
        assert!(jump_hold_continues(
            &skipped_min,
            None,
            None,
            0,
            life,
            0,
            &st_early
        ));
        // A pre-impulse dodge counter rise before the flip fires (small dw, small perp) still confirms
        // continued jump hold, whereas an actual flip torque (dw >= 3) or double-jump impulse rejects it.
        let mut pre_dodge = skipped_min.clone();
        pre_dodge[2].cars[0].inputs.dodge_active_raw = Some(nv(1, 2));
        assert!(jump_hold_continues(
            &pre_dodge, None, None, 0, life, 0, &st_early
        ));
        let mut mid_flip = pre_dodge;
        mid_flip[2].cars[0].body.angular_velocity_raw = Some(nv([0.0, 550.0, 0.0], 2));
        assert!(!jump_hold_continues(
            &mid_flip, None, None, 0, life, 0, &st_early
        ));
        let mut double_jumped = skipped_min;
        double_jumped[2].cars[0].inputs.double_jump_active_raw = Some(nv(1, 2));
        double_jumped[2].cars[0].body.linear_velocity = Some(nv([1109.0, 276.0, 560.0], 2));
        assert!(!jump_hold_continues(
            &double_jumped,
            None,
            None,
            0,
            life,
            0,
            &st_early
        ));
    }
}
