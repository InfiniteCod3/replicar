//! Play segments and the `future` group.

pub use replicar_format::SegmentEnd;
use replicar_format::Team;

use crate::annotate::scoreboard::{ClockPhase, Scoreboard};
use crate::decode::{GameState, NetworkEvent, NetworkFrame};

macro_rules! pstructs {
    ($($(#[$d:meta])+ $s:ident { $($f:ident: $t:ty),+ $(,)? })+) => {$(
        $(#[$d])+ pub struct $s { $(pub $f: $t),+ }
    )+};
}
pstructs!(
    #[derive(Debug, Clone, Copy, PartialEq)]
    SegmentFrame {
        segment: u32, future_segment_end: SegmentEnd, future_seconds_until_segment_end: f32
    }
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    Segment { first: usize, last: usize, end: SegmentEnd }
);

fn goal_of(frame: &NetworkFrame) -> Option<Team> {
    frame.events.iter().find_map(|e| match e {
        NetworkEvent::GoalScoredOn { team } => Some(team.opponent()),
        _ => None,
    })
}

/// Every play segment of the replay, in order.
#[must_use]
pub fn segments(frames: &[NetworkFrame], scoreboard: &[Scoreboard]) -> Vec<Segment> {
    let (mut found, mut open, mut after_goal) = (Vec::new(), None::<(usize, usize)>, false);
    for (f, fr) in frames.iter().enumerate() {
        let play = fr
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active);
        if let Some(team) = goal_of(fr) {
            if let Some(first) = open
                .take()
                .map(|(a, _)| a)
                .or_else(|| (play && !after_goal).then_some(f))
            {
                found.push((first, f, Some(team)));
            }
            after_goal = true;
        } else if play && !after_goal {
            open = Some((open.map_or(f, |(a, _)| a), f));
        } else if !play {
            if let Some((first, last)) = open.take() {
                found.push((first, last, None));
            }
            after_goal = false;
        }
    }
    if let Some((first, last)) = open.take() {
        found.push((first, last, None));
    }
    found
        .into_iter()
        .map(|(first, last, goal)| Segment {
            first,
            last,
            end: match goal {
                Some(Team::Blue) => SegmentEnd::BlueGoal,
                Some(Team::Orange) => SegmentEnd::OrangeGoal,
                None if matches!(
                    scoreboard.get(last).map(|s| s.clock_phase),
                    Some(ClockPhase::Expired | ClockPhase::Decided)
                ) =>
                {
                    SegmentEnd::TimeExpired
                }
                None if last + 1 == frames.len() => SegmentEnd::ReplayEnded,
                None => SegmentEnd::Other,
            },
        })
        .collect()
}

/// Each frame's segment and future; `None` outside play segments.
#[must_use]
pub fn segment_frames(frames: &[NetworkFrame], segments: &[Segment]) -> Vec<Option<SegmentFrame>> {
    let mut out = vec![None; frames.len()];
    for (idx, seg) in segments.iter().enumerate() {
        let end = f64::from(frames[seg.last].time);
        for f in seg.first..=seg.last {
            out[f] = Some(SegmentFrame {
                segment: idx as u32,
                future_segment_end: seg.end,
                future_seconds_until_segment_end: (end - f64::from(frames[f].time)) as f32,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotate::scoreboard::reconstruct;
    use crate::testkit::{frame, sent};
    use GameState::{Active as A, Countdown as C, PostGoalScored as P};
    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        fn frs(states: &[(GameState, Option<Team>, i32)]) -> Vec<NetworkFrame> {
            states.iter().enumerate().map(|(i, (st, goal, sec))| {
                let mut f = frame(i as u32, i as f32 / 30.0, 1.0 / 30.0);
                (f.game_state, f.seconds_remaining) =
                    (Some(sent(st.clone(), i as u32)), Some(sent(*sec, i as u32)));
                if let Some(t) = goal { f.events.push(NetworkEvent::GoalScoredOn { team: *t }); }
                f
            }).collect()
        }
        #[test] fn a_segment_runs_from_the_kickoff_to_its_goal_frame_and_no_goal_is_said_so() {
            let g = Some(Team::Orange);
            let frames = frs(&[(C, None, 100), (A, None, 100), (A, None, 100), (A, g, 100),
                (A, None, 100), (P, g, 100), (C, None, 100), (A, None, 100), (A, None, 100),
                (C, None, 100), (A, None, 100), (A, None, 100)]);
            let found = segments(&frames, &reconstruct(&frames));
            assert_eq!(found.iter().map(|s| (s.first, s.last, s.end)).collect::<Vec<_>>(),
                [(1, 3, SegmentEnd::BlueGoal), (7, 8, SegmentEnd::Other),
                    (10, 11, SegmentEnd::ReplayEnded)]);
            let pf = segment_frames(&frames, &found);
            assert!(pf[0].is_none() && pf[4].is_none() && pf[5].is_none());
            let first = pf[1].expect("in the first segment");
            assert!(first.segment == 0
                && (first.future_seconds_until_segment_end - 2.0 / 30.0).abs() < 1e-6);
            assert_eq!(
                (pf[3].map(|f| f.future_seconds_until_segment_end), pf[8].map(|f| f.segment)),
                (Some(0.0), Some(1)),
            );
        }
        #[test] fn a_segment_that_ends_with_the_clock_expired_is_time_expired() {
            let frames = frs(&[(A, None, 1), (A, None, 1), (A, None, 0), (C, None, 0)]);
            let sb = reconstruct(&frames);
            assert!(matches!(sb[2].clock_phase, ClockPhase::Expired | ClockPhase::Decided));
            assert_eq!(
                segments(&frames, &sb),
                [Segment { first: 0, last: 2, end: SegmentEnd::TimeExpired }],
            );
        }
    }
}
