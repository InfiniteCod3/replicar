//! Ball contacts from the ball's own updates compared to a ball-only RocketSim rollout.

use rocketsim::{Arena, ArenaConfig, GameMode};

use crate::decode::{GameState, NetworkFrame};
use crate::restore::network_ball_state;
use crate::update_ticks::{UpdateTicks, Withheld};

/// Velocity difference (UU/s) above which an interval is treated as a contact.
pub const CONTACT_VELOCITY_THRESHOLD: f32 = 10.0;

/// One interval between two consecutive ball updates.
#[derive(Debug, Clone)]
pub struct BallInterval {
    pub frame_a: usize,
    pub frame_b: usize,
    pub tick_a: i64,
    pub tick_b: i64,
    pub best_ticks: i64,
    pub velocity_residual: f32,
    pub position_residual: f32,
    pub path: Vec<[f32; 3]>,
}

/// Rolls the ball alone between consecutive ball updates (in play, not withheld, <= 3 apart).
#[must_use]
pub fn ball_intervals(
    frames: &[NetworkFrame],
    ticks: &UpdateTicks,
    withheld: Withheld,
) -> Vec<BallInterval> {
    let mut arena = Arena::new_with_config(ArenaConfig::new(GameMode::Soccar));
    let first_t = f64::from(frames.first().map_or(0.0, |f| f.time));
    let tl = |f: usize| ((f64::from(frames[f].time) - first_t) * 120.0).round() as i64;
    let in_play = |f: usize| {
        frames[f]
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active)
    };
    let ball_st = |f: usize| {
        frames[f]
            .ball
            .as_ref()
            .and_then(|b| network_ball_state(b, f))
    };
    let upd: Vec<usize> = (0..frames.len())
        .filter(|&f| ball_st(f).is_some())
        .collect();
    let mut out = Vec::new();
    for pair in upd.windows(2) {
        let (fa, fb) = (pair[0], pair[1]);
        if fb - fa > 3 || !(fa..=fb).all(in_play) || withheld.contains(fa) || withheld.contains(fb)
        {
            continue;
        }
        let (Some(a), Some(b)) = (ball_st(fa), ball_st(fb)) else {
            continue;
        };
        let (w_lo, w_hi) = (
            tl(fb.saturating_sub(1)) - tl(fa),
            tl(fb) - tl(fa.saturating_sub(1)),
        );
        let est = ticks.ball[fa].zip(ticks.ball[fb]).map(|(ba, bb)| {
            let e = (tl(fb) - i64::from(bb)) - (tl(fa) - i64::from(ba));
            (e - 1, e + 1)
        });
        let max_d = w_hi.max(est.map_or(0, |r| r.1));
        if !(1..=60).contains(&max_d) {
            continue;
        }
        arena.set_ball_state(a);
        let mut states = Vec::with_capacity(max_d as usize);
        for _ in 1..=max_d {
            arena.step_tick();
            let s = arena.get_ball_state();
            states.push((
                (s.phys.vel - b.phys.vel).length(),
                (s.phys.pos - b.phys.pos).length(),
                s.phys.pos.to_array(),
            ));
        }
        let pick = |lo: i64, hi: i64| {
            (lo.max(1)..=hi.min(max_d))
                .map(|d| (d, states[d as usize - 1].0, states[d as usize - 1].1))
                .min_by(|x, y| x.1.total_cmp(&y.1))
        };
        let mut best = est.and_then(|(lo, hi)| pick(lo, hi));
        if best.is_none_or(|(_, v, _)| v > CONTACT_VELOCITY_THRESHOLD)
            && let Some(w) = pick(w_lo, w_hi)
            && best.is_none_or(|(_, v, _)| w.1 < v)
        {
            best = Some(w);
        }
        let Some((best_ticks, velocity_residual, position_residual)) = best else {
            continue;
        };
        let half_w = |f: usize| (tl(f) - tl(f.saturating_sub(1))) / 2;
        let (tick_a, tick_b) = (
            tl(fa) - ticks.ball[fa].map_or(half_w(fa), i64::from),
            tl(fb) - ticks.ball[fb].map_or(half_w(fb), i64::from),
        );
        let path_len = if velocity_residual > CONTACT_VELOCITY_THRESHOLD {
            (tick_b - tick_a).clamp(1, max_d)
        } else {
            best_ticks
        };
        out.push(BallInterval {
            frame_a: fa,
            frame_b: fb,
            tick_a,
            tick_b,
            best_ticks,
            velocity_residual,
            position_residual,
            path: states[..path_len as usize].iter().map(|s| s.2).collect(),
        });
    }
    out
}
