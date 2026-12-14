//! Boost pads: matching replay pad records to RocketSim pads and tracking cooldowns.

use std::collections::HashMap;

use glam::Vec3A;
use rocketsim::Arena;

use super::Players;
use crate::decode::{ActorId, NetworkFrame, PadRecord};

pub(super) const HELD_COOLDOWN: f32 = 20.0;

pub(super) struct Pads {
    by_name: HashMap<String, usize>,
    by_actor: HashMap<ActorId, usize>,
    last_counter: HashMap<ActorId, u8>,
    pub(super) cooldowns: Vec<f32>,
}

fn recent_car_pos(f: &NetworkFrame, fs: &[NetworkFrame], inst: ActorId) -> Option<Vec3A> {
    let p = f
        .cars
        .iter()
        .find(|c| c.life.actor == inst)?
        .body
        .position
        .as_ref()?;
    (p.frame <= f.index && f.time - fs[p.frame.get()].time <= 0.1).then(|| Vec3A::from(p.value))
}

fn unambiguous_pad(arena: &Arena, pos: Vec3A) -> Option<usize> {
    let (mut best, mut second) = ((f32::INFINITY, None), f32::INFINITY);
    for idx in 0..arena.num_boost_pads() {
        let p = arena.get_boost_pad_config(idx).pos;
        let d2 = (p.x - pos.x).powi(2) + (p.y - pos.y).powi(2);
        if d2 < best.0 {
            (second, best) = (best.0, (d2, Some(idx)));
        } else if d2 < second {
            second = d2;
        }
    }
    (best.0 < 350.0 * 350.0 && second.sqrt() - best.0.sqrt() >= 100.0)
        .then_some(best.1)
        .flatten()
}

impl Pads {
    pub(super) fn new(arena: &Arena, frames: &[NetworkFrame]) -> Self {
        let mut votes: HashMap<&str, HashMap<usize, u32>> = HashMap::new();
        for f in frames {
            for r in &f.pad_records {
                let_or!((Some(name), Some(inst)) = (&r.pad_name, r.instigator_car) => continue);
                skip_if!(r.picked_up_raw == 255 || r.repeat);
                let_or!(Some(pos) = recent_car_pos(f, frames, inst) => continue);
                let mut ranked: Vec<(f32, usize)> = (0..arena.num_boost_pads())
                    .map(|i| {
                        let p = arena.get_boost_pad_config(i).pos;
                        ((p.x - pos.x).hypot(p.y - pos.y), i)
                    })
                    .collect();
                ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
                when!(ranked.len() >= 2 && ranked[0].0 < 350.0 && ranked[1].0 - ranked[0].0 >= 100.0 => *votes.entry(name).or_default().entry(ranked[0].1).or_default() += 1);
            }
        }
        let by_name = votes
            .into_iter()
            .filter_map(|(name, counts)| {
                let mut r: Vec<(u32, usize)> = counts.into_iter().map(|(p, n)| (n, p)).collect();
                r.sort_by(|a, b| b.cmp(a));
                let (top, sec) = (r[0], r.get(1).map_or(0, |x| x.0));
                (top.0 >= 2 && top.0 >= 2 * sec).then(|| (name.to_owned(), top.1))
            })
            .collect();
        Self {
            by_name,
            by_actor: HashMap::new(),
            last_counter: HashMap::new(),
            cooldowns: vec![0.0; arena.num_boost_pads()],
        }
    }

    pub(super) fn apply(
        &mut self,
        arena: &mut Arena,
        f: &NetworkFrame,
        fs: &[NetworkFrame],
        pl: &Players,
    ) {
        for r in &f.pad_records {
            let pad = self.pad_of(arena, r, f, fs, pl);
            let changed = self.last_counter.insert(r.pad, r.picked_up_raw) != Some(r.picked_up_raw);
            let_or!(Some(idx) = pad.filter(|_| changed) => continue);
            let cd = match r.picked_up_raw {
                255 => 0.0,
                raw if raw % 2 == 1 => {
                    if arena.get_boost_pad_config(idx).is_big {
                        10.0
                    } else {
                        4.0
                    }
                }
                _ => continue,
            };
            set_cooldown(arena, idx, cd);
            self.cooldowns[idx] = cd;
        }
    }

    fn pad_of(
        &mut self,
        arena: &Arena,
        rec: &PadRecord,
        f: &NetworkFrame,
        fs: &[NetworkFrame],
        pl: &Players,
    ) -> Option<usize> {
        if_let!(Some(&idx) = rec.pad_name.as_ref().and_then(|n| self.by_name.get(n)) => self.by_actor.insert(rec.pad, idx));
        if_let!(Some(&idx) = self.by_actor.get(&rec.pad) => return Some(idx));
        let inst = rec.instigator_car?;
        let pos = recent_car_pos(f, fs, inst).or_else(|| {
            pl.by_actor
                .get(&inst)
                .map(|&(p, _)| arena.get_car_state(p.get()).phys.pos)
        })?;
        let idx = unambiguous_pad(arena, pos)?;
        self.by_actor.insert(rec.pad, idx);
        Some(idx)
    }

    pub(super) fn index_of(&self, pad: ActorId) -> Option<usize> {
        self.by_actor.get(&pad).copied()
    }
    pub(super) fn hold(arena: &mut Arena) {
        (0..arena.num_boost_pads()).for_each(|i| set_cooldown(arena, i, HELD_COOLDOWN));
    }
    pub(super) fn recharge(&mut self, secs: f32) {
        self.cooldowns
            .iter_mut()
            .for_each(|c| *c = (*c - secs).max(0.0));
    }
    pub(super) fn write(&self, arena: &mut Arena) {
        self.cooldowns
            .iter()
            .enumerate()
            .for_each(|(i, &c)| set_cooldown(arena, i, c));
    }
}

fn set_cooldown(arena: &mut Arena, idx: usize, cooldown: f32) {
    let mut s = arena.get_boost_pad_state(idx);
    s.cooldown = cooldown;
    arena.set_boost_pad_state(idx, s);
}
