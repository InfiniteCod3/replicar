//! Inferred flip resets moved back to the touch that gave them.

use glam::{Quat, Vec3A};
use replicar_format::record::{Car, Frame};

macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

tblk! {
    fn flags(c: &Car) -> [bool; 3] {
        [c.internals.has_jumped, c.internals.has_double_jumped, c.internals.has_flipped]
    }
    fn car_at(fr: &Frame, p: usize) -> Option<&Car> {
        fr.state.cars.get(p).and_then(Option::as_ref)
    }
}

/// Moves each inferred reset back to the touch; returns the count moved.
pub(crate) fn backdate(frames: &mut [Frame], observed: bool) -> usize {
    if observed {
        return 0;
    }
    let players = frames.iter().map(|f| f.state.cars.len()).max().unwrap_or(0);
    let mut moved = 0;
    for p in 0..players {
        for j in 1..frames.len() {
            let (Some(bef), Some(aft)) = (car_at(&frames[j - 1], p), car_at(&frames[j], p)) else {
                continue;
            };
            let had = flags(bef);
            if frames[j].segment != frames[j - 1].segment
                || !had.iter().any(|&f| f)
                || flags(aft).iter().any(|&f| f)
                || bef.internals.is_on_ground
                || aft.internals.is_on_ground
            {
                continue;
            }
            let (mut best, mut wheel, mut k) = (None::<(f32, usize)>, None::<usize>, j - 1);
            loop {
                let row = &frames[k];
                let Some(c) = car_at(row, p) else { break };
                if row.segment != frames[j].segment || frames[j].sim_tick - row.sim_tick > 600 {
                    break;
                }
                let off = Vec3A::from(row.state.ball.body.position) - Vec3A::from(c.body.position);
                let up = Quat::from_array(c.body.rotation).normalize() * Vec3A::Z;
                let (dist, touching) = (off.length(), off.dot(up) < 0.0 && off.length() <= 145.0);
                if c.internals.is_on_ground {
                    if touching {
                        best = Some((dist, k));
                    }
                    break;
                }
                if flags(c) != had {
                    break;
                }
                if touching && best.is_none_or(|(d, _)| dist < d) {
                    best = Some((dist, k));
                }
                if c.internals.wheels_with_contact.iter().any(|&w| w) && !c.internals.is_flipping {
                    wheel = Some(k);
                }
                if k == 0 {
                    break;
                }
                k -= 1;
            }
            let Some(touch) = best.map(|(_, k)| k).or(wheel) else {
                continue;
            };
            let from = (touch + 1..j)
                .rev()
                .find(|&k| car_at(&frames[k], p).is_some_and(|c| c.internals.is_flipping))
                .map_or(touch + 1, |k| k + 1);
            if from >= j {
                continue;
            }
            for row in &mut frames[from..j] {
                if let Some(Some(c)) = row.state.cars.get_mut(p) {
                    let i = &mut c.internals;
                    (
                        i.has_jumped,
                        i.has_double_jumped,
                        i.has_flipped,
                        i.air_time_since_jump,
                    ) = (false, false, false, 0.0);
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
    use replicar_format::record::{Ball, Body, CarInternals, Game, State, Updates};
    use replicar_format::{ClockPhase, FrameIndex, Period};

    macro_rules! mk {
        (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => {
            Self { $($f: $v,)* $(..$r)? }
        };
        ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => {
            $($T)::+ { $($f: $v,)* $(..$r)? }
        };
    }

    tblk! {
        fn make_row(tick: u64, flipped: bool, wheels: [bool; 4], car_z: f32) -> Frame {
            let car = mk!(Car =>
                body = mk!(Body => position = [0.0, 0.0, car_z]; rotation = [0.0, 0.0, 0.0, 1.0]; ..Body::default());
                internals = mk!(CarInternals => has_jumped = flipped; has_flipped = flipped;
                    wheels_with_contact = wheels; air_time_since_jump = if flipped { 0.8 } else { 0.0 };
                    ..CarInternals::default());
                ..Car::default()
            );
            let b = mk!(Ball => body = mk!(Body => position = [2000.0, 0.0, 100.0];
                rotation = [0.0, 0.0, 0.0, 1.0]; ..Body::default()); ticks_since_kickoff = tick);
            let g = mk!(Game => period = Period::Regulation; clock_phase = ClockPhase::Running;
                seconds_remaining = Some(300.0); overtime_seconds = None;
                scores = [Some(0), Some(0)]; events = Vec::new(); stat_events = Vec::new();
                ball_contacts = Vec::new(); boost_pickups = Vec::new());
            mk!(Frame => frame = FrameIndex(tick as u32); frame_row = true; segment = Some(1);
                replay_time = tick as f32 / 120.0; replay_tick = tick as u32; sim_tick = tick;
                state = mk!(State => ball = b; cars = vec![Some(car)]; ..State::default());
                game = g; updates = Updates::default(); future = None)
        }
        #[test] fn backdates_partial_wheel_surface_reset_when_ball_is_far() {
            let mut frs = vec![
                make_row(10, true, [false; 4], 60.0),
                make_row(11, true, [false, false, true, true], 34.0),
                make_row(12, true, [false, false, true, true], 33.0),
                make_row(13, false, [false, false, true, true], 32.0),
            ];
            assert_eq!(backdate(&mut frs, false), 1);
            for (i, exp) in [(0, true), (1, true), (2, false), (3, false)] {
                assert_eq!(frs[i].state.cars[0].unwrap().internals.has_flipped, exp);
            }
        }
    }
}
