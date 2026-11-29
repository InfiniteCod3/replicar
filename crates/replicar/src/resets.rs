//! Inferred flip resets moved back to the touch that gave them. The simulation infers a reset it missed only at
//! the press that needs it (`Simulator::infer_flip_resets`), so the rows before the press showed a car without a
//! flip while the player knew they had one. The reset changes no motion until it is used, so the rows from the
//! touch to the press only get their flags cleared: the car's closest pass with the ball under its floor since
//! its jump and flip flags last changed, when that pass is a contact.

use glam::{Quat, Vec3A};
use replicar_format::record::{Car, Frame};

/// The ball's centre from the car's, at most this far (UU), is a touch of the car's underside: the ball's radius
/// (92.75), the wheels' reach below the car's centre, and a small conversion position margin.
const TOUCH: f32 = 145.0;
/// How far back a reset is looked for (ticks).
const WINDOW: u64 = 600;

fn flags(car: &Car) -> [bool; 3] {
    let i = &car.internals;
    [i.has_jumped, i.has_double_jumped, i.has_flipped]
}

/// A car RocketSim does not count as standing on something (it does with three wheels touching, which is when it
/// makes a reset itself).
fn free(car: &Car) -> bool {
    !car.internals.is_on_ground
}

/// Moves each inferred reset back; the number moved. Not for a replay that reports its flip resets (`observed`):
/// its resets are at the frames the game gave them.
pub(crate) fn backdate(frames: &mut [Frame], observed: bool) -> usize {
    if observed {
        return 0;
    }
    let players = frames.iter().map(|f| f.state.cars.len()).max().unwrap_or(0);
    let mut moved = 0;
    for p in 0..players {
        for j in 1..frames.len() {
            let (Some(before), Some(after)) = (
                frames[j - 1].state.cars.get(p).and_then(Option::as_ref),
                frames[j].state.cars.get(p).and_then(Option::as_ref),
            ) else {
                continue;
            };
            let had = flags(before);
            // A reset RocketSim did not make itself: the flags cleared between two rows of a car in free flight.
            if frames[j].segment != frames[j - 1].segment
                || !had.iter().any(|f| *f)
                || flags(after).iter().any(|f| *f)
                || !free(before)
                || !free(after)
            {
                continue;
            }
            let mut best: Option<(f32, usize)> = None;
            let mut wheel_touch: Option<usize> = None;
            let mut k = j - 1;
            loop {
                let row = &frames[k];
                let Some(car) = row.state.cars.get(p).and_then(Option::as_ref) else {
                    break;
                };
                if row.segment != frames[j].segment || frames[j].sim_tick - row.sim_tick > WINDOW {
                    break;
                }
                let offset =
                    Vec3A::from(row.state.ball.body.position) - Vec3A::from(car.body.position);
                let up = Quat::from_array(car.body.rotation).normalize() * Vec3A::Z;
                let distance = offset.length();
                let touching = offset.dot(up) < 0.0 && distance <= TOUCH;
                if car.internals.is_on_ground {
                    // Standing on the ball for a tick: a reset RocketSim did make, which the counter rule then
                    // undid at the next frame (the counters still differ from those of the last real ground).
                    if touching {
                        best = Some((distance, k));
                    }
                    break;
                }
                if flags(car) != had {
                    break;
                }
                if touching && best.is_none_or(|(d, _)| distance < d) {
                    best = Some((distance, k));
                }
                if car.internals.wheels_with_contact.iter().any(|&w| w)
                    && !car.internals.is_flipping
                {
                    // Track the earliest tick of a partial-wheel surface skim (e.g. 2 wheels on the floor/ramp
                    // where the server reset the flip while RocketSim stayed `is_on_ground = false`).
                    wheel_touch = Some(k);
                }
                if k == 0 {
                    break;
                }
                k -= 1;
            }
            let Some(touch) = best.map(|(_, k)| k).or(wheel_touch) else {
                continue;
            };
            // From the row after the touch (the touch row's own step is the one that gives the reset), and after
            // a flip still turning: RocketSim ends a flip whose flag is cleared, which would change the motion.
            let flipping = |row: &Frame| {
                row.state
                    .cars
                    .get(p)
                    .and_then(Option::as_ref)
                    .is_some_and(|c| c.internals.is_flipping)
            };
            let from = (touch + 1..j)
                .rev()
                .find(|k| flipping(&frames[*k]))
                .map_or(touch + 1, |k| k + 1);
            if from >= j {
                continue;
            }
            for row in &mut frames[from..j] {
                if let Some(Some(car)) = row.state.cars.get_mut(p) {
                    car.internals.has_jumped = false;
                    car.internals.has_double_jumped = false;
                    car.internals.has_flipped = false;
                    car.internals.air_time_since_jump = 0.0;
                }
            }
            moved += 1;
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use replicar_format::record::{Ball, Body, Car, CarInternals, Game, State, Updates};
    use replicar_format::{ClockPhase, FrameIndex, Period};

    fn make_row(
        tick: u64,
        flipped: bool,
        wheels: [bool; 4],
        car_pos: [f32; 3],
        ball_pos: [f32; 3],
    ) -> Frame {
        let internals = CarInternals {
            has_jumped: flipped,
            has_flipped: flipped,
            wheels_with_contact: wheels,
            air_time_since_jump: if flipped { 0.8 } else { 0.0 },
            ..CarInternals::default()
        };
        let car = Car {
            body: Body {
                position: car_pos,
                rotation: [0.0, 0.0, 0.0, 1.0],
                velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
            },
            internals,
            ..Car::default()
        };
        Frame {
            frame: FrameIndex(tick as u32),
            frame_row: true,
            segment: Some(1),
            replay_time: tick as f32 / 120.0,
            replay_tick: tick as u32,
            sim_tick: tick,
            state: State {
                ball: Ball {
                    body: Body {
                        position: ball_pos,
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        velocity: [0.0; 3],
                        angular_velocity: [0.0; 3],
                    },
                    ticks_since_kickoff: tick,
                },
                cars: vec![Some(car)],
                ..State::default()
            },
            game: Game {
                period: Period::Regulation,
                clock_phase: ClockPhase::Running,
                seconds_remaining: Some(300.0),
                overtime_seconds: None,
                scores: [Some(0), Some(0)],
                events: Vec::new(),
                stat_events: Vec::new(),
                ball_contacts: Vec::new(),
                boost_pickups: Vec::new(),
            },
            updates: Updates::default(),
            future: None,
        }
    }

    #[test]
    fn backdates_partial_wheel_surface_reset_when_ball_is_far() {
        let mut frames = vec![
            make_row(10, true, [false; 4], [0.0, 0.0, 60.0], [2000.0, 0.0, 100.0]),
            make_row(
                11,
                true,
                [false, false, true, true],
                [0.0, 0.0, 34.0],
                [2000.0, 0.0, 100.0],
            ),
            make_row(
                12,
                true,
                [false, false, true, true],
                [0.0, 0.0, 33.0],
                [2000.0, 0.0, 100.0],
            ),
            make_row(
                13,
                false,
                [false, false, true, true],
                [0.0, 0.0, 32.0],
                [2000.0, 0.0, 100.0],
            ),
        ];
        assert_eq!(backdate(&mut frames, false), 1);
        assert!(frames[0].state.cars[0].unwrap().internals.has_flipped);
        assert!(frames[1].state.cars[0].unwrap().internals.has_flipped);
        assert!(!frames[2].state.cars[0].unwrap().internals.has_flipped);
        assert!(!frames[3].state.cars[0].unwrap().internals.has_flipped);
    }
}
