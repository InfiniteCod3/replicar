//! Annotate: simulated touches, ball contacts from ball updates, and verified boost pickups.

mod ball_evidence;
pub mod scoreboard;
pub mod segments;
pub mod stats;
pub mod updates;

use std::collections::{HashMap, VecDeque};

use glam::{Mat3A, Quat, Vec2, Vec3A};
use replicar_format::{FrameIndex, PlayerIndex};
use rocketsim::ArenaEvent;

pub use ball_evidence::{BallInterval, CONTACT_VELOCITY_THRESHOLD, ball_intervals};

use crate::decode::ActorId;
use crate::simulate::SimulatedFrame;

macro_rules! pstructs {
    ($($(#[$m:meta])* pub struct $N:ident { $($f:ident : $t:ty);* $(;)? })*) => {
        $($(#[$m])* pub struct $N { $(pub $f: $t,)* })*
    };
}
macro_rules! mk {
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}

pstructs! {
    #[derive(Debug, Clone, PartialEq)]
    pub struct SimulatedTouch { player: PlayerIndex; replay_tick: u64; contact_point: [f32; 3] }
    #[derive(Debug, Clone, PartialEq)]
    pub struct BallContact {
        frame_a: usize; replay_tick: u64; tick_from: u64; tick_to: u64;
        player: Option<PlayerIndex>; gap: Option<f32>; velocity_residual: f32;
        simulated_touch: bool;
    }
    #[derive(Debug, Clone, PartialEq)]
    pub struct BoostPickup {
        pad_index: Option<usize>; pad: ActorId; is_big: Option<bool>;
        player: Option<PlayerIndex>; verified: bool; distance: Option<f32>;
        suggested_player: Option<PlayerIndex>; replay_tick: u64;
    }
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct Annotations {
        simulated_touches: Vec<SimulatedTouch>; ball_contacts: Vec<BallContact>;
        boost_pickups: Vec<BoostPickup>;
    }
}

type Pose = (usize, Vec3A, Mat3A, bool, Option<FrameIndex>);

/// Annotates the simulated frames in order.
pub struct Annotator {
    contacts: HashMap<usize, BallInterval>,
    recent_poses: VecDeque<(u64, Vec<Pose>)>,
    recent_touch_ticks: VecDeque<u64>,
    last_contact_tick: HashMap<usize, u64>,
}

impl Annotator {
    #[must_use]
    pub fn new(intervals: Vec<BallInterval>) -> Self {
        Self {
            contacts: intervals
                .into_iter()
                .filter(|i| i.velocity_residual > CONTACT_VELOCITY_THRESHOLD)
                .map(|i| (i.frame_b, i))
                .collect(),
            recent_poses: VecDeque::new(),
            recent_touch_ticks: VecDeque::new(),
            last_contact_tick: HashMap::new(),
        }
    }

    #[must_use]
    pub fn annotate(&mut self, frame: &SimulatedFrame) -> Annotations {
        let off = frame.replay_tick as i64 - frame.state.tick_count as i64;
        let sim_t = self.touches(frame, off);
        let lives: HashMap<usize, FrameIndex> =
            frame.lives.iter().map(|&(p, c)| (p.get(), c)).collect();
        self.recent_poses.push_back((
            frame.replay_tick,
            frame
                .state
                .cars
                .iter()
                .enumerate()
                .map(|(i, (_, c))| {
                    (
                        i,
                        c.phys.pos,
                        c.phys.rot_mat,
                        c.is_demoed || frame.spawning.iter().any(|p| p.get() == i),
                        lives.get(&i).copied(),
                    )
                })
                .collect(),
        ));
        while self.recent_poses.len() > 8 {
            self.recent_poses.pop_front();
        }
        self.recent_touch_ticks
            .extend(sim_t.iter().map(|t| t.replay_tick));
        while self.recent_touch_ticks.len() > 24 {
            self.recent_touch_ticks.pop_front();
        }
        mk!(Annotations =>
            ball_contacts = self.contact(frame).into_iter().collect();
            boost_pickups = frame.pickups.iter().map(|p| self.pickup(frame, p)).collect();
            simulated_touches = sim_t
        )
    }

    fn touches(&mut self, frame: &SimulatedFrame, offset: i64) -> Vec<SimulatedTouch> {
        let mut out = Vec::new();
        for e in &frame.events {
            if let ArenaEvent::CarHitBall(h) = &e.event {
                let fresh = self
                    .last_contact_tick
                    .get(&h.car_idx)
                    .is_none_or(|&l| e.sim_tick > l + 2);
                self.last_contact_tick.insert(h.car_idx, e.sim_tick);
                if fresh && let Ok(player) = u8::try_from(h.car_idx) {
                    out.push(mk!(SimulatedTouch =>
                        player = PlayerIndex(player);
                        replay_tick = (e.sim_tick as i64 + offset).max(0) as u64;
                        contact_point = h.contact_point.to_array()
                    ));
                }
            }
        }
        out
    }

    fn pose_at(&self, player: usize, tick: u64) -> Option<(Vec3A, Mat3A, bool)> {
        let at = |k: usize| {
            self.recent_poses.get(k).and_then(|(t, cs)| {
                cs.iter()
                    .find(|c| c.0 == player)
                    .map(|c| (*t, c.1, c.2, c.3, c.4))
            })
        };
        let after = (0..self.recent_poses.len()).find(|&k| self.recent_poses[k].0 >= tick)?;
        let (t1, p1, r1, d1, l1) = at(after)?;
        if after == 0 || t1 == tick {
            return Some((p1, r1, d1));
        }
        let (t0, p0, r0, _, l0) = at(after - 1)?;
        if l0 != l1 {
            return None;
        }
        let f = (tick - t0) as f32 / (t1 - t0).max(1) as f32;
        Some((
            p0 + (p1 - p0) * f,
            Mat3A::from_quat(Quat::from_mat3a(&r0).slerp(Quat::from_mat3a(&r1), f)),
            d1,
        ))
    }

    fn contact(&self, frame: &SimulatedFrame) -> Option<BallContact> {
        let iv = self.contacts.get(&frame.index.get())?;
        let (from, to) = (iv.tick_a.max(0) as u64, iv.tick_b.max(0) as u64);
        let mut best: Option<(u64, usize, f32)> = None;
        for (k, bp) in iv.path.iter().enumerate() {
            let (tick, ball) = (from + k as u64 + 1, Vec3A::from(*bp));
            let mut here: Option<(usize, f32)> = None;
            for (p, (info, _)) in frame.state.cars.iter().enumerate() {
                let Some((pos, rot, demo)) = self.pose_at(p, tick) else {
                    continue;
                };
                if demo {
                    continue;
                }
                let q = (rot.transpose() * (ball - pos) - info.config.hitbox_pos_offset()).abs()
                    - info.config.hitbox_size() * 0.5;
                let gap = q.max(Vec3A::ZERO).length() + q.max_element().min(0.0) - 91.25;
                if here.is_none_or(|(_, g)| gap < g) {
                    here = Some((p, gap));
                }
            }
            if let Some((p, gap)) = here {
                if best.is_none_or(|(_, _, g)| gap < g) {
                    best = Some((tick, p, gap));
                }
                if gap <= 0.0 {
                    break;
                }
            }
        }
        let sim_t = self
            .recent_touch_ticks
            .iter()
            .any(|&t| t + 2 >= from && t <= to + 2);
        let near = best.filter(|&(_, _, g)| g <= 150.0);
        Some(mk!(BallContact =>
            frame_a = iv.frame_a; replay_tick = near.map_or((from + to) / 2, |b| b.0);
            tick_from = from; tick_to = to;
            player = near.and_then(|b| u8::try_from(b.1).ok()).map(PlayerIndex);
            gap = near.map(|b| b.2); velocity_residual = iv.velocity_residual;
            simulated_touch = sim_t
        ))
    }

    fn closest(&self, player: usize, pad: Vec3A) -> Option<(f32, u64)> {
        let tgt = Vec2::new(pad.x, pad.y);
        type BestCand = Option<(f32, u64)>;
        type PrevPose = Option<(u64, Vec3A)>;
        let (mut best, mut prev): (BestCand, PrevPose) = (None, None);
        for (tick, cars) in &self.recent_poses {
            let Some(&(_, pos, _, demo, _)) = cars.iter().find(|c| c.0 == player) else {
                prev = None;
                continue;
            };
            if demo {
                prev = None;
                continue;
            }
            let cand = if let Some((t0, p0)) = prev {
                let (a, b) = (Vec2::new(p0.x, p0.y), Vec2::new(pos.x, pos.y));
                let ab = b - a;
                let f = if ab.length_squared() > 1e-6 {
                    ((tgt - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (
                    (a + ab * f - tgt).length(),
                    t0 + ((*tick - t0) as f32 * f) as u64,
                )
            } else {
                ((Vec2::new(pos.x, pos.y) - tgt).length(), *tick)
            };
            if best.is_none_or(|(bd, _)| cand.0 < bd) {
                best = Some(cand);
            }
            prev = Some((*tick, pos));
        }
        best
    }

    fn pickup(&self, frame: &SimulatedFrame, p: &crate::simulate::PickupMatch) -> BoostPickup {
        let pad = p
            .pad_index
            .and_then(|i| frame.state.boost_pads.get(i))
            .map(|(c, _)| (c.pos, c.is_big));
        let rad = if pad.is_some_and(|x| x.1) {
            208.0
        } else {
            144.0
        } + 60.0;
        let own = p.player.and_then(|pl| self.closest(pl.get(), pad?.0));
        let verified = own.is_some_and(|(d, _)| d <= rad);
        let mut sug: Option<(usize, u64)> = None;
        if !verified && let Some((pp, _)) = pad {
            let mut best: Option<(f32, usize, u64)> = None;
            for pl in
                (0..frame.state.cars.len()).filter(|&pl| Some(pl) != p.player.map(PlayerIndex::get))
            {
                if let Some((d, t)) = self.closest(pl, pp)
                    && d <= rad
                    && best.is_none_or(|(bd, _, _)| d < bd)
                {
                    best = Some((d, pl, t));
                }
            }
            sug = best.map(|(_, pl, t)| (pl, t));
        }
        let rt = if verified {
            own
        } else {
            sug.map(|s| (0.0, s.1))
        }
        .map_or(frame.replay_tick, |x| x.1);
        mk!(BoostPickup =>
            pad_index = p.pad_index; pad = p.pad; is_big = pad.map(|x| x.1); player = p.player;
            verified = verified; distance = own.map(|o| o.0);
            suggested_player = sug.and_then(|s| u8::try_from(s.0).ok()).map(PlayerIndex);
            replay_tick = rt
        )
    }
}
