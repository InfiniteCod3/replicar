//! Which bodies were updated in a frame, and how old their last update is.

use replicar_format::FrameIndex;

use crate::decode::{CarLife, NetworkFrame};
use crate::simulate::{AppliedTick, SimulatedFrame, TickSource};

#[derive(Debug, Clone, PartialEq)]
pub struct Updates {
    pub ball_updated: bool,
    pub car_updated: Vec<Option<bool>>,
    pub ball_seconds_since_update: Option<f32>,
    pub car_seconds_since_update: Vec<Option<f32>>,
    pub ball_ticks_since_update: Option<u32>,
    pub car_ticks_since_update: Vec<Option<u32>>,
    pub car_applied_tick: Vec<Option<i64>>,
}

fn upd_tick(rt: u64, app: Option<&AppliedTick>) -> Option<i64> {
    app.filter(|a| a.source != TickSource::Default)
        .map(|a| rt as i64 - a.ticks as i64)
}

#[derive(Debug, Default)]
pub struct UpdateTracker {
    ball: Option<Option<i64>>,
    cars: Vec<Option<(CarLife, Option<i64>)>>,
}

impl UpdateTracker {
    pub fn frame(
        &mut self,
        frames: &[NetworkFrame],
        nf: &NetworkFrame,
        sim: &SimulatedFrame,
    ) -> Updates {
        let (idx, rt, n) = (nf.index.get(), sim.replay_tick, sim.state.cars.len());
        self.cars.resize(self.cars.len().max(n), None);
        let since = |tk: Option<i64>| tk.map(|t| (rt as i64 - t).max(0) as u32);
        let secs = |u: FrameIndex| (f64::from(nf.time) - f64::from(frames[u.get()].time)) as f32;
        if sim.ball_updated {
            self.ball = Some(upd_tick(
                rt,
                sim.applied_ticks.iter().find(|a| a.car.is_none()),
            ));
        }
        let mut pcars = vec![None; n];
        for c in nf.current_cars() {
            if let Some(slot) = sim
                .car_players
                .iter()
                .find(|(a, _)| *a == c.life.actor)
                .and_then(|&(_, pl)| pcars.get_mut(pl.get()))
            {
                *slot = Some(c);
            }
        }
        let (mut cu, mut cs, mut ct, mut ca) =
            (vec![None; n], vec![None; n], vec![None; n], vec![None; n]);
        for (p, car) in pcars.into_iter().enumerate() {
            let Some(c) = car else { continue };
            if self.cars[p].is_some_and(|(life, _)| life != c.life) {
                self.cars[p] = None;
            }
            let upd = sim.updated_players.iter().any(|q| q.get() == p);
            if upd {
                let app = sim
                    .applied_ticks
                    .iter()
                    .find(|a| a.car == Some(c.life.actor));
                self.cars[p] = Some((c.life, upd_tick(rt, app)));
                ca[p] = app.map(|a| rt as i64 - a.ticks as i64);
            }
            cu[p] = Some(upd);
            cs[p] = c
                .body
                .position
                .as_ref()
                .filter(|x| x.frame.get() <= idx)
                .map(|x| secs(x.frame));
            ct[p] = since(self.cars[p].and_then(|(_, t)| t));
        }
        Updates {
            ball_updated: sim.ball_updated,
            car_updated: cu,
            ball_seconds_since_update: nf
                .ball
                .as_ref()
                .and_then(|b| b.position.as_ref())
                .filter(|p| p.frame.get() <= idx)
                .map(|p| secs(p.frame)),
            car_seconds_since_update: cs,
            ball_ticks_since_update: since(self.ball.flatten()),
            car_ticks_since_update: ct,
            car_applied_tick: ca,
        }
    }
}
