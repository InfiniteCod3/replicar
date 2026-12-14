//! Observed demolitions and flip resets applied at the end of an interval.

use rocketsim::CarState;

use super::updates::set_demo;
use super::{HoldSource, Simulator};
use crate::decode::{ActorId, CarLife, DemolitionReport, NetworkCar, NetworkEvent, NetworkFrame};

fn active_victim<'a>(
    cars: &[&'a NetworkCar],
    actor: ActorId,
    created: replicar_format::FrameIndex,
) -> Option<&'a NetworkCar> {
    cars.iter()
        .copied()
        .find(|c| c.life.actor == actor && c.life.created == created && c.player.is_some())
}

impl Simulator<'_, '_> {
    pub(super) fn apply_demolitions(
        &mut self,
        frame: &NetworkFrame,
        frame_cars: &[&NetworkCar],
        replay_tick: u64,
    ) {
        for event in &frame.events {
            let_or!(NetworkEvent::Demolition { report, victim_car: Some(victim), repeat, .. } = event => continue);
            let goal_exp = *report == DemolitionReport::GoalExplosion;
            skip_if!((!goal_exp && *repeat) || !frame.cars.iter().any(|c| c.life.actor == *victim));
            let_or!(Some(&(player, created)) = self.players.by_actor.get(victim) => continue);
            let_or!(Some(vcar) = active_victim(frame_cars, *victim, created) => continue);
            let sleeping = vcar.body.sleeping.as_ref().is_some_and(|s| s.value);
            skip_if!(goal_exp && vcar.player_link_active && !sleeping);
            when!(self.holds.spawning.remove(&player).is_some() => self.track(vcar.life).spawn_demolished = true);
            let slot = player.get();
            when!(!self.st(slot).is_demoed || goal_exp => { self.arena.edit_car_state(slot, |s| set_demo(s, true)); self.arena.refresh_car_sticky_gate(slot); });
            if goal_exp {
                let held = self
                    .holds
                    .wrecks
                    .insert(player, (vcar.life, HoldSource::Observed))
                    .is_some_and(|(l, s)| l == vcar.life && s == HoldSource::Observed);
                when!(!held => self.diag.goal_explosion_demolitions += 1);
            } else {
                self.holds
                    .demolished_until
                    .insert(player, replay_tick + 360);
                if (!vcar.player_link_active || sleeping)
                    && !self
                        .holds
                        .wrecks
                        .get(&player)
                        .is_some_and(|&(l, _)| l == vcar.life)
                {
                    self.holds
                        .wrecks
                        .insert(player, (vcar.life, HoldSource::Observed));
                    self.diag.wrecks_after_demolition += 1;
                }
            }
        }
    }

    pub(super) fn apply_flip_resets(&mut self, frame: &NetworkFrame, frame_cars: &[&NetworkCar]) {
        for event in &frame.events {
            let_or!(NetworkEvent::FlipReset { car, .. } = event => continue);
            let_or!(Some(&(player, created)) = self.players.by_actor.get(car) => continue);
            skip_if!(active_victim(frame_cars, *car, created).is_none());
            self.diag.flip_resets_observed += 1;
            let s = self.st(player.get());
            skip_if!(
                s.is_demoed
                    || !(s.has_jumped || s.has_double_jumped || s.has_flipped || s.is_flipping)
            );
            self.arena.edit_car_state(player.get(), reset_flip);
            self.diag.flip_resets_applied += 1;
            if_let!(Some(track) = self.cars.get_mut(&CarLife { actor: *car, created }) => track.ground_counters = track.last_counters);
        }
    }
}

/// Clears jump/flip flags as wheel contact does. Starts post-flip clock at `TICK_TIME` if mid-flip.
pub(super) fn reset_flip(state: &mut CarState) {
    (state.has_jumped, state.has_double_jumped, state.has_flipped) = (false, false, false);
    when!(state.is_flipping => state.flip_time = rocketsim::consts::TICK_TIME);
    (
        state.is_flipping,
        state.is_jumping,
        state.air_time,
        state.air_time_since_jump,
    ) = (false, false, 0.0, 0.0);
}
