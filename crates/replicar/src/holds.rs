//! How long a jump stays held where hidden, released by convention on post-sim rows.

use std::collections::HashSet;

use replicar_format::record::Frame;

use crate::simulate::TickRecord;

// (segment, sim_tick, jump, pushing, demoed)
#[derive(Debug, Clone, Copy)]
struct Tick(u32, u64, bool, bool, bool);

#[derive(Debug, Default)]
pub(crate) struct JumpTicks {
    players: Vec<Vec<Tick>>,
}

impl JumpTicks {
    pub(crate) fn push(&mut self, segment: Option<u32>, record: &TickRecord) {
        let Some(seg) = segment else { return };
        if self.players.len() < record.cars.len() {
            self.players.resize(record.cars.len(), Vec::new());
        }
        for (ticks, c) in self.players.iter_mut().zip(&record.cars) {
            ticks.push(Tick(
                seg,
                record.sim_tick,
                c.controls.jump,
                c.is_jumping && c.jump_ticks < 24,
                c.is_demoed,
            ));
        }
    }

    fn released(&self) -> Vec<HashSet<(u32, u64)>> {
        self.players
            .iter()
            .map(|tks| {
                let (mut rel, mut start) = (HashSet::new(), 0);
                while start < tks.len() {
                    let mut end = start + 1;
                    while end < tks.len()
                        && tks[end].0 == tks[start].0
                        && tks[end].1 == tks[end - 1].1 + 1
                    {
                        end += 1;
                    }
                    release_run(&tks[start..end], &mut rel);
                    start = end;
                }
                rel
            })
            .collect()
    }
}

fn release_run(run: &[Tick], rel: &mut HashSet<(u32, u64)>) {
    for press in (1..run.len()).filter(|&i| run[i].2 && !run[i - 1].2) {
        let Some(release) = (press + 1..run.len()).find(|&i| !run[i].2) else {
            continue;
        };
        let from = (press + 1..release)
            .rev()
            .find(|&i| run[i].3 || run[i].4)
            .map_or(press + 1, |i| i + 1);
        rel.extend(run[from..release].iter().map(|t| (t.0, t.1)));
    }
}

pub(crate) fn apply(frames: &mut [Frame], ticks: &JumpTicks) {
    let rel = ticks.released();
    if rel.iter().all(HashSet::is_empty) {
        return;
    }
    for fr in frames.iter_mut() {
        let Some(seg) = fr.segment else { continue };
        for (p, r) in rel.iter().enumerate() {
            let Some(Some(c)) = fr.state.cars.get_mut(p) else {
                continue;
            };
            if r.contains(&(seg, fr.sim_tick)) {
                c.controls.jump = false;
            }
            if fr.sim_tick > 0 && r.contains(&(seg, fr.sim_tick - 1)) {
                c.previous_controls.jump = false;
            }
        }
    }
}
