//! Overlap the sequential simulator with refinement of completed plays. The
//! partition depends only on replay segments, including in single-worker mode
//! and when rebuilding a file from the recorded inference choices.

use std::sync::{Mutex, mpsc};

use super::{
    Converter, Error, Frame, Inference, NetworkEvent, Refinement, RowRate, Rows, SimPlayer,
    SimulatedFrame, Simulation, SimulationOptions, UpdateTicks, refine_frames,
};
use crate::holds::JumpTicks;
use crate::simulate::simulate_with_roster;

// Keep at least one full trajectory window (64 rows) on either side. Every
// network frame contributes at least one row even during a stoppage.
fn cut_between(last: usize, first: usize) -> Option<usize> {
    (first.saturating_sub(last) > 128).then(|| last.midpoint(first))
}

struct Play {
    index: usize,
    frames: Vec<Frame>,
    jumps: JumpTicks,
    players: Vec<SimPlayer>,
}

impl Play {
    fn take(rows: &mut Rows<'_>, players: &[SimPlayer], index: usize, last: bool) -> Self {
        let mut frames = std::mem::take(&mut rows.frames);
        if !last {
            // The next frame supplies the controls and timing of the last row.
            rows.frames
                .push(frames.pop().expect("the current frame was just pushed"));
        }
        Self {
            index,
            frames,
            jumps: std::mem::take(&mut rows.jump_ticks),
            // The roster is append-only. Later arrivals have no rows here.
            players: players.to_vec(),
        }
    }

    fn finish(mut self, observed: bool) -> (usize, Vec<Frame>, Refinement) {
        crate::holds::apply(&mut self.frames, &self.jumps);
        crate::resets::backdate(&mut self.frames, observed);
        let stats = refine_frames(&mut self.frames, &self.players);
        (self.index, self.frames, stats)
    }
}

pub(super) fn simulate(
    converter: &Converter<'_>,
    rows: &mut Rows<'_>,
    ticks: Option<&UpdateTicks>,
    inference: &mut dyn Inference,
    options: SimulationOptions,
    mut on_frame: impl FnMut(&SimulatedFrame),
) -> Result<Simulation, Error> {
    let network = rows.network;
    let full =
        matches!(rows.rate, RowRate::Ticks(1)) && std::env::var_os("REPLICAR_NO_REFINE").is_none();
    let cuts: Vec<_> = rows
        .segments
        .windows(2)
        .filter_map(|pair| cut_between(pair[0].last, pair[1].first))
        .collect();
    if !full || cuts.is_empty() {
        let sim =
            crate::simulate::simulate(network, ticks, inference, converter.meshes, options, |f| {
                on_frame(&f);
                rows.push(&f);
            })?;
        crate::holds::apply(&mut rows.frames, &rows.jump_ticks);
        crate::resets::backdate(&mut rows.frames, sim.diagnostics.flip_resets_observed > 0);
        if full {
            refine_frames(&mut rows.frames, &sim.players).log();
        }
        return Ok(sim);
    }

    // One confirmed flip reset disables inferred reset backdating for the
    // whole replay. A reported reset might belong to an unresolved actor.
    let may_reset = network.frames.iter().any(|f| {
        f.events
            .iter()
            .any(|e| matches!(e, NetworkEvent::FlipReset { .. }))
    });
    let (tx, rx) = mpsc::channel::<(Play, bool)>();
    let rx = Mutex::new(rx);
    let drain = || {
        let mut finished = Vec::new();
        loop {
            // Release the lock before running any physics work.
            let next = rx.lock().unwrap().recv();
            let Ok((play, observed)) = next else { break };
            finished.push(play.finish(observed));
        }
        finished
    };
    std::thread::scope(|scope| {
        // Own the sender inside the scope. Early simulation errors must also
        // close the queue before the scope waits for its workers to finish.
        let sender = tx;
        let workers: Vec<_> = (1..converter.workers.min(cuts.len() + 1))
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, drain).ok())
            .collect();
        let mut pending = Vec::new();
        let mut next = 0;
        let sim = simulate_with_roster(
            network,
            ticks,
            inference,
            converter.meshes,
            options,
            |f, players, diag| {
                on_frame(&f);
                rows.push(&f);
                if cuts.get(next) != Some(&f.index.get()) {
                    return;
                }
                pending.push(Play::take(rows, players, next, false));
                next += 1;
                let observed = diag.flip_resets_observed > 0;
                if observed || !may_reset {
                    for play in pending.drain(..) {
                        sender.send((play, observed)).unwrap();
                    }
                }
            },
        )?;
        let observed = sim.diagnostics.flip_resets_observed > 0;
        pending.push(Play::take(rows, &sim.players, next, true));
        for play in pending {
            sender.send((play, observed)).unwrap();
        }
        drop(sender);
        let mut parts = drain();
        for worker in workers {
            parts.extend(worker.join().unwrap());
        }
        parts.sort_unstable_by_key(|part| part.0);
        let mut parts = parts.into_iter();
        // Reuse the first play's initial allocation and log once per replay.
        let (_, mut frames, mut stats) = parts.next().expect("the last play is always queued");
        frames.reserve_exact(parts.as_slice().iter().map(|part| part.1.len()).sum());
        for (_, mut more, counts) in parts {
            frames.append(&mut more);
            stats.include(counts);
        }
        rows.frames = frames;
        stats.log();
        Ok(sim)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_only_inside_a_long_stoppage() {
        assert_eq!(cut_between(200, 200), None);
        assert_eq!(cut_between(200, 328), None);
        assert_eq!(cut_between(200, 329), Some(264));
        assert_eq!(cut_between(200, 400), Some(300));
    }

    #[test]
    fn serial_and_parallel_keep_all_rows_and_late_arrivals_in_order() {
        use crate::decode::{ActorId, CarLife, GameState, NetworkCar, PlayerKey};
        use crate::testkit::{frame, moving_body, replay, sent};
        use replicar_format::{FrameIndex, Team};

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        if !dir.join("soccar").is_dir() {
            return;
        }
        let meshes = crate::Meshes::load(dir).unwrap();
        let mut frames = Vec::new();
        for i in 0..380 {
            let mut f = frame(i, i as f32 / 30., 1. / 30.);
            if (20..180).contains(&i) || (200..360).contains(&i) {
                f.game_state = Some(sent(GameState::Countdown, i));
            }
            if i == 19 {
                f.events
                    .push(NetworkEvent::GoalScoredOn { team: Team::Orange });
            }
            f.ball = Some(moving_body(i, [i as f32, 0., 300.], [30., 0., 0.]));
            for (id, start, team) in [(1, 0, Team::Blue), (2, 180, Team::Orange)] {
                if i < start {
                    continue;
                }
                let mut body = moving_body(i, [i as f32, 500. * id as f32, 17.], [30., 0., 0.]);
                body.rotation = Some(sent([0., 0., 0., 1.], i));
                f.cars.push(NetworkCar {
                    life: CarLife {
                        actor: ActorId(id),
                        created: FrameIndex(start),
                    },
                    player: Some(PlayerKey(id.to_string())),
                    player_link_active: true,
                    team: Some(team),
                    body_product_id: None,
                    body,
                    boost: None,
                    boost_raw: None,
                    inputs: Default::default(),
                    spawn_pose: None,
                });
            }
            frames.push(f);
        }
        let mut converter = Converter::new(&meshes, Default::default()).serial();
        let serial = converter.convert_network(replay(frames.clone())).unwrap();
        converter.workers = 3;
        let parallel = converter.convert_network(replay(frames)).unwrap();
        assert_eq!(serial.header.players.len(), 2);
        assert_eq!(serial.header.segments.len(), 3);
        assert_eq!(serial.frames.iter().filter(|f| f.frame_row).count(), 380);
        assert!(serial.frames.len() > 380);
        assert_eq!(serial.header.state_sha256, parallel.header.state_sha256);
        assert_eq!(serial.frames.len(), parallel.frames.len());
        for (a, b) in serial.frames.iter().zip(&parallel.frames) {
            assert_eq!(a, b);
        }
    }
}
