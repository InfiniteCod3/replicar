//! Stat events: a player's match counters going up, and goal scorer/assister attribution.

use std::collections::HashMap;

use replicar_format::{StatKind, Team};

use crate::decode::{NetworkEvent, NetworkFrame, NetworkValue, PlayerKey, PlayerStats};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatEvent {
    pub kind: StatKind,
    pub player: PlayerKey,
    pub team: Option<Team>,
    pub total: i32,
}

pub(crate) fn counters(stats: &PlayerStats) -> [(StatKind, Option<&NetworkValue<i32>>); 15] {
    macro_rules! list { ($($k:ident $f:ident)*) => { [$((StatKind::$k, stats.$f.as_ref())),*] }; }
    list!(
        Goal goals Assist assists Save saves Shot shots Demolition demolitions
        EpicSave epic_saves Clear clears Center centers AerialHit aerial_hits
        FirstTouch first_touches CrossbarHit crossbar_hits BicycleHit bicycle_hits
        JuggleHit juggle_hits FlipReset flip_resets Demolished times_demolished
    )
}

/// Every frame's stat events, in frame order.
#[must_use]
pub fn stat_events(frames: &[NetworkFrame]) -> Vec<Vec<StatEvent>> {
    let mut last: HashMap<(PlayerKey, StatKind), i32> = HashMap::new();
    frames
        .iter()
        .map(|fr| {
            let mut evs = Vec::new();
            for p in &fr.players {
                for (kind, val) in counters(&p.stats) {
                    let Some(v) = val.filter(|v| v.frame == fr.index) else {
                        continue;
                    };
                    let first = match last.insert((p.key.clone(), kind), v.value) {
                        Some(prev) => prev + 1,
                        None if v.value == 1 => 1,
                        None => continue,
                    };
                    evs.extend((first..=v.value).map(|total| StatEvent {
                        kind,
                        player: p.key.clone(),
                        team: p.team,
                        total,
                    }));
                }
            }
            evs
        })
        .collect()
}

/// The scorer and assister of every goal report, by frame and by the team scored on.
#[must_use]
pub fn goal_attribution(
    frames: &[NetworkFrame],
    events: &[Vec<StatEvent>],
) -> HashMap<(usize, Team), (Option<PlayerKey>, Option<PlayerKey>)> {
    let mut out = HashMap::new();
    for (f, fr) in frames.iter().enumerate() {
        for ev in &fr.events {
            let NetworkEvent::GoalScoredOn { team } = ev else {
                continue;
            };
            let scoring = team.opponent();
            let nearest = |kind, (lo, hi): (i64, i64), not: Option<&PlayerKey>| {
                (lo..=hi)
                    .filter_map(|d| {
                        let g = usize::try_from(f as i64 + d).ok()?;
                        let found = events.get(g)?.iter().find(|e| {
                            e.kind == kind && e.team == Some(scoring) && Some(&e.player) != not
                        })?;
                        Some((d.abs(), found.player.clone()))
                    })
                    .min_by_key(|(d, _)| *d)
                    .map(|(_, p)| p)
            };
            let scorer = nearest(StatKind::Goal, (-15, 15), None);
            let assist = nearest(StatKind::Assist, (-15, 60), scorer.as_ref());
            out.insert((f, *team), (scorer, assist));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ActorId, NetworkPlayer};
    use crate::testkit::{frame, sent};
    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        fn pl(
            key: &str, team: Team, goals: Option<(i32, u32)>, assists: Option<(i32, u32)>,
        ) -> NetworkPlayer {
            let mut p = NetworkPlayer {
                actor: ActorId(0), key: PlayerKey(key.to_owned()), name: None, team: Some(team),
                body_product_ids: [None, None], stats: PlayerStats::default(), ping_raw: None,
            };
            (p.stats.goals, p.stats.assists) =
                (goals.map(|(v, f)| sent(v, f)), assists.map(|(v, f)| sent(v, f)));
            p
        }
        #[test] fn counters_going_up_are_events_and_attribute_the_goal() {
            let mut frs: Vec<NetworkFrame> =
                (0..6).map(|i| frame(i, i as f32 / 30.0, 1.0 / 30.0)).collect();
            let b = Team::Blue;
            macro_rules! set { ($($i:expr => $k:expr, $g:expr, $a:expr;)+) => {
                $(frs[$i].players = vec![pl($k, b, $g, $a)];)+
            }; }
            set!(0 => "c", Some((4, 0)), None; 1 => "a", Some((1, 1)), None;
                2 => "a", Some((1, 1)), None; 3 => "a", Some((3, 3)), None;
                5 => "b", None, Some((1, 5)););
            frs[1].events = vec![NetworkEvent::GoalScoredOn { team: b.opponent() }];
            let evs = stat_events(&frs);
            let totals = |f: usize| evs[f].iter()
                .map(|e| (e.player.0.as_str(), e.total)).collect::<Vec<_>>();
            assert!(evs[0].is_empty() && evs[2].is_empty());
            assert_eq!((totals(1), totals(3), evs[5][0].kind),
                (vec![("a", 1)], vec![("a", 2), ("a", 3)], StatKind::Assist));
            let (sc, asst) = &goal_attribution(&frs, &evs)[&(1, b.opponent())];
            assert_eq!((sc.as_ref().map(|k| k.0.as_str()), asst.as_ref().map(|k| k.0.as_str())),
                (Some("a"), Some("b")));
        }
    }
}
