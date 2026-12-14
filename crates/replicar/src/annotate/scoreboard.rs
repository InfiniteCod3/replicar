//! The match clock and its phase, reconstructed from the replay's integer clock and game state.

pub use replicar_format::{ClockPhase, Period};
use rocketsim::ArenaEvent;

use crate::decode::{GameState, NetworkFrame};
use crate::simulate::SimEvent;

const TPS: f64 = 120.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoreboard {
    pub period: Period,
    pub clock_phase: ClockPhase,
    pub seconds_remaining: Option<f32>,
    pub overtime_seconds: Option<f32>,
}

/// The scoreboard of every frame.
#[must_use]
pub fn reconstruct(frames: &[NetworkFrame]) -> Vec<Scoreboard> {
    let t0 = f64::from(frames.first().map_or(0.0, |f| f.time));
    let tl = |f: usize| (f64::from(frames[f].time) - t0) * TPS;
    let st_of = |f: usize| frames[f].game_state.as_ref().map(|s| &s.value);
    let clk = |f: usize| frames[f].seconds_remaining.as_ref().map(|v| v.value);
    let (mut ot, mut seen_ot) = (vec![false; frames.len()], false);
    for (f, fr) in frames.iter().enumerate() {
        seen_ot |= fr.overtime.as_ref().is_some_and(|v| v.value);
        ot[f] = seen_ot;
    }
    let mut out: Vec<Scoreboard> = (0..frames.len())
        .map(|f| Scoreboard {
            period: if ot[f] {
                Period::Overtime
            } else {
                Period::Regulation
            },
            clock_phase: match st_of(f) {
                Some(GameState::Countdown) => ClockPhase::Countdown,
                Some(GameState::PostGoalScored | GameState::ReplayPlayback) => {
                    ClockPhase::GoalPause
                }
                Some(GameState::Active) => ClockPhase::Kickoff,
                None | Some(GameState::WaitingForPlayers | GameState::PreGame) => {
                    ClockPhase::Pregame
                }
                Some(GameState::Other(_)) => ClockPhase::Other,
            },
            seconds_remaining: None,
            overtime_seconds: None,
        })
        .collect();
    let mut runs: Vec<(usize, usize, bool)> = Vec::new();
    for f in (0..frames.len()).filter(|&f| st_of(f) == Some(&GameState::Active)) {
        match runs.last_mut() {
            Some(r) if r.1 + 1 == f && r.2 == ot[f] => r.1 = f,
            _ => runs.push((f, f, ot[f])),
        }
    }
    let mut reg_frozen: Option<f64> = None;
    for &(r0, r1, is_ot) in &runs {
        let (mut start, mut pieces) = (r0, Vec::new());
        for f in r0..r1 {
            if let (Some(a), Some(b)) = (clk(f), clk(f + 1))
                && b != a
                && b != if is_ot { a + 1 } else { a - 1 }
            {
                pieces.push((start, f));
                start = f + 1;
            }
        }
        pieces.push((start, r1));
        for (first, last) in pieces {
            let fit = fit_line(first, last, is_ot, &clk, &tl);
            if is_ot {
                for f in first..=last {
                    let x = fit.map_or(0.0, |st| ((tl(f) - st) / TPS).max(0.0));
                    out[f].overtime_seconds = Some(x as f32);
                    out[f].clock_phase = if x > 0.0 {
                        ClockPhase::Running
                    } else {
                        ClockPhase::Kickoff
                    };
                }
                continue;
            }
            let frozen = reg_frozen.or_else(|| clk(first).map(f64::from));
            let (mut end_v, mut exp_at) = (frozen, None::<usize>);
            for f in first..=last {
                let (x, running) = match (fit.map(|a| a - tl(f) / TPS), frozen) {
                    (Some(l), Some(fz)) if l >= fz => (fz, false),
                    (Some(l), _) => (l, true),
                    (None, Some(fz)) => (fz, false),
                    (None, None) => continue,
                };
                if x <= 0.0 {
                    (out[f].seconds_remaining, out[f].clock_phase) =
                        (Some(0.0), ClockPhase::Expired);
                    exp_at.get_or_insert(f);
                } else {
                    out[f].seconds_remaining = Some(x as f32);
                    out[f].clock_phase = if running {
                        ClockPhase::Running
                    } else {
                        ClockPhase::Kickoff
                    };
                }
                end_v = Some(x.max(0.0));
            }
            reg_frozen = end_v.or(reg_frozen);
            if let Some(exp) = exp_at
                && let Some(dec) = (exp..=last).find(|&f| {
                    frames[f]
                        .ball
                        .as_ref()
                        .and_then(|b| b.position.as_ref())
                        .is_some_and(|p| p.frame.get() == f && p.value[2] < 100.0)
                })
            {
                out[dec..=last]
                    .iter_mut()
                    .for_each(|s| s.clock_phase = ClockPhase::Decided);
            }
        }
    }
    if let Some(last) = out.last_mut()
        && last.clock_phase == ClockPhase::Expired
    {
        last.clock_phase = ClockPhase::Decided;
    }
    let (mut held, mut held_ot) = (None, None);
    for (f, s) in out.iter_mut().enumerate() {
        let paused = matches!(s.clock_phase, ClockPhase::GoalPause | ClockPhase::Countdown);
        if ot[f] {
            if let Some(v) = s.overtime_seconds {
                held_ot = Some(v);
            } else if paused {
                s.overtime_seconds = held_ot.or(Some(0.0));
            }
        } else if let Some(v) = s.seconds_remaining {
            held = Some(v);
        } else if paused {
            s.seconds_remaining = held.or_else(|| clk(f).map(|v| v as f32));
        }
    }
    out
}

fn fit_line(
    first: usize,
    last: usize,
    ot: bool,
    clk: &impl Fn(usize) -> Option<i32>,
    tl: &impl Fn(usize) -> f64,
) -> Option<f64> {
    let (mut lo, mut hi, mut mids) = (f64::NEG_INFINITY, f64::INFINITY, Vec::new());
    for f in first + 1..=last {
        let (Some(prev), Some(now)) = (clk(f - 1), clk(f)) else {
            continue;
        };
        if prev == now {
            continue;
        }
        let (t_lo, t_hi) = (tl(f - 1), tl(f));
        let (b_lo, b_hi) = if ot {
            let k = f64::from(now - 1) * TPS;
            (t_lo - k, t_hi - k)
        } else {
            let a0 = f64::from(now);
            (a0 + t_lo / TPS, a0 + t_hi / TPS)
        };
        (lo, hi) = (lo.max(b_lo), hi.min(b_hi));
        mids.push(0.5 * (b_lo + b_hi));
    }
    if mids.is_empty() {
        None
    } else if lo <= hi {
        Some(0.5 * (lo + hi))
    } else {
        mids.sort_by(f64::total_cmp);
        Some(mids[mids.len() / 2])
    }
}

/// Follows the simulation after expiry: the ball's first floor contact decides the game.
#[derive(Debug, Default)]
pub struct Decider {
    decided: bool,
}

impl Decider {
    #[must_use]
    pub fn apply(&mut self, mut scoreboard: Scoreboard, events: &[SimEvent]) -> Scoreboard {
        if matches!(
            scoreboard.clock_phase,
            ClockPhase::Expired | ClockPhase::Decided
        ) {
            if events.iter().any(
                |e| matches!(&e.event, ArenaEvent::BallHitWorld(h) if h.contact_normal.z > 0.9),
            ) {
                self.decided = true;
            }
            if self.decided {
                scoreboard.clock_phase = ClockPhase::Decided;
            }
        } else {
            self.decided = false;
        }
        scoreboard
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{frame, sent};
    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        fn cf(idx: u32, st: GameState, clk: i32, ot: bool) -> NetworkFrame {
            let mut f = frame(idx, idx as f32 / 30.0, 1.0 / 30.0);
            (f.seconds_remaining, f.overtime, f.game_state) =
                (Some(sent(clk, idx)), ot.then(|| sent(true, idx)), Some(sent(st, idx)));
            f
        }
        #[test] fn the_clock_is_recovered_to_a_few_ticks_with_its_pauses() {
            let truth = |t: f32| if t < 1.0 { 10.0 }
                else if t < 4.3 { 10.0 - f64::from(t - 1.0) }
                else if t < 9.0 { 6.7 }
                else { (6.7 - f64::from(t - 9.0)).max(0.0) };
            let frs: Vec<_> = (0..600).map(|i| {
                let t = i as f32 / 30.0;
                let st = if (4.3..9.0).contains(&t) { GameState::PostGoalScored }
                    else { GameState::Active };
                cf(i, st, truth(t).ceil() as i32, false)
            }).collect();
            let sb = reconstruct(&frs);
            let worst = sb.iter().enumerate()
                .map(|(i, s)| (f64::from(s.seconds_remaining.unwrap()) - truth(i as f32 / 30.0))
                    .abs())
                .fold(0.0, f64::max);
            assert!(worst < 0.05, "worst clock error {worst}");
            for (i, ph) in [(10, ClockPhase::Kickoff), (60, ClockPhase::Running),
                (200, ClockPhase::GoalPause), (300, ClockPhase::Running),
                (598, ClockPhase::Expired), (599, ClockPhase::Decided)] {
                assert_eq!(sb[i].clock_phase, ph);
            }
            assert_eq!(sb[599].seconds_remaining, Some(0.0));
        }
        #[test] fn the_overtime_clock_counts_up_from_the_touch() {
            let frs: Vec<_> = (0..450).map(|i| {
                let t = i as f32 / 30.0;
                if t < 0.5 { cf(i, GameState::Countdown, 0, true) }
                else { cf(i, GameState::Active, f64::from((t - 2.0).max(0.0)).ceil() as i32, true) }
            }).collect();
            let sb = reconstruct(&frs);
            assert_eq!((sb[10].clock_phase, sb[30].clock_phase, sb[300].clock_phase),
                (ClockPhase::Countdown, ClockPhase::Kickoff, ClockPhase::Running));
            for (i, s) in sb.iter().enumerate().skip(30) {
                assert!((s.overtime_seconds.unwrap() - (i as f32 / 30.0 - 2.0).max(0.0)).abs()
                    < 0.05 && s.period == Period::Overtime);
            }
        }
    }
}
