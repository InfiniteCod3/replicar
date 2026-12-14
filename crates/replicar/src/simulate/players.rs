//! Player table mapping car actors to persistent RocketSim player slots.

use std::collections::{BTreeSet, HashMap};

use replicar_format::{FrameIndex, PlayerIndex, Team};
use rocketsim::Arena;

use crate::decode::{ActorId, NetworkCar, PlayerKey};
use crate::hitbox::Hitbox;

/// A player of the simulation: one RocketSim car for the whole replay.
#[derive(Debug, Clone, PartialEq)]
pub struct SimPlayer {
    pub index: PlayerIndex,
    pub key: PlayerKey,
    pub team: Team,
    pub body_product_id: Option<u32>,
    pub hitbox: Hitbox,
}

#[derive(Default)]
pub(super) struct Players {
    pub(super) players: Vec<SimPlayer>,
    by_key: HashMap<PlayerKey, PlayerIndex>,
    pub(super) by_actor: HashMap<ActorId, (PlayerIndex, FrameIndex)>,
    changes_seen: BTreeSet<(PlayerIndex, Option<Team>, Option<u32>)>,
    flat_floor_poses: HashMap<PlayerKey, (f32, f32, usize)>,
}

impl Players {
    pub(super) fn with_poses(flat_floor_poses: HashMap<PlayerKey, (f32, f32, usize)>) -> Self {
        Self {
            flat_floor_poses,
            ..Self::default()
        }
    }
    pub(super) fn index_of(&self, key: &PlayerKey) -> Option<PlayerIndex> {
        self.by_key.get(key).copied()
    }
    pub(super) fn len(&self) -> usize {
        self.players.len()
    }

    pub(super) fn resolve(
        &mut self,
        car: &NetworkCar,
        frame: FrameIndex,
        arena: &mut Arena,
        loadout_hitboxes: bool,
        diag: &mut super::SimDiagnostics,
    ) -> Option<(PlayerIndex, bool)> {
        let actor = car.life.actor;
        let_or!(Some(key) = &car.player => return self.by_actor.get(&actor).filter(|(_, c)| *c == car.life.created).map(|&(p, _)| (p, false)));
        let body_now = car.body_product_id.as_ref().map(|v| v.value);
        if_let!(Some(&p) = self.by_key.get(key) => {
            self.by_actor.insert(actor, (p, car.life.created));
            let info = &self.players[p.get()];
            let chg = car.team.is_some_and(|t| t != info.team) || (body_now.is_some() && info.body_product_id.is_some() && body_now != info.body_product_id);
            when!(chg && self.changes_seen.insert((p, car.team, body_now)) => diag.player_loadout_changes += 1);
            return Some((p, car.life.created == frame));
        });
        let team = car.team?;
        let known = loadout_hitboxes
            .then(|| {
                Hitbox::resolve_with_pose(
                    body_now.and_then(Hitbox::of_body),
                    self.flat_floor_poses.get(key).copied(),
                )
            })
            .flatten();
        let hitbox = known.unwrap_or_default();
        let rs_team = match team {
            Team::Blue => rocketsim::Team::Blue,
            Team::Orange => rocketsim::Team::Orange,
        };
        let p = PlayerIndex(u8::try_from(arena.add_car(rs_team, hitbox.config())).ok()?);
        self.by_key.insert(key.clone(), p);
        self.players.push(SimPlayer {
            index: p,
            key: key.clone(),
            team,
            body_product_id: body_now,
            hitbox,
        });
        self.by_actor.insert(actor, (p, car.life.created));
        diag.default_hitbox_players += usize::from(known.is_none());
        Some((p, true))
    }
}
