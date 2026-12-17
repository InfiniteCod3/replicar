//! Measure conversion time and the README's open-loop errors on local replays.
//! Run from the repository root with `cargo run --release -p replicar --example rollout -- <replay> ...`.
//! Only `Converter::convert` is timed. The test compares to fresh packets from
//! the input, never the intervening states produced by the converter.

use std::{env, error::Error, fs, time::Instant};

use glam::{Quat, Vec3A};
use replicar::{
    Conversion, Converter, Meshes,
    decode::{NetworkBody, NetworkReplay},
    hitbox::Hitbox,
    restore,
    rocketsim::{Arena, CarControls, GameMode, Team},
};
use replicar_format::StateRow;

const LAST: usize = 120;
const STRIDE: usize = 40;
const METRICS: [&str; 4] = ["car_pos_uu", "car_vel_uu_s", "car_rot_deg", "ball_pos_uu"];
const HORIZONS: [&str; 3] = ["16-30", "31-60", "61-120"];
type Errors = [[Vec<f32>; 3]; 4];

#[derive(Clone, Copy)]
struct Packet {
    position: Vec3A,
    velocity: Option<Vec3A>,
    rotation: Option<Quat>,
}

fn packets(c: &Conversion, network: &NetworkReplay) -> Vec<Vec<Option<Packet>>> {
    let players = &c.header.players;
    let mut out = vec![vec![None; players.len() + 1]; c.frames.len()];
    for row in c
        .frames
        .iter()
        .filter(|r| r.frame_row && r.segment.is_some())
    {
        let frame = &network.frames[row.frame.get()];
        let mut observe = |slot: usize, tick: Option<u32>, body: &NetworkBody| {
            let (Some(tick), Some(pos)) = (tick, &body.position) else {
                return;
            };
            if pos.frame != frame.index {
                return;
            }
            let i = c.frames.partition_point(|r| r.replay_tick < tick);
            if !c
                .frames
                .get(i)
                .is_some_and(|r| r.replay_tick == tick && r.segment == row.segment)
            {
                return;
            }
            out[i][slot] = Some(Packet {
                position: Vec3A::from_array(pos.value),
                velocity: body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame.index)
                    .map(|v| Vec3A::from_array(v.value)),
                rotation: body
                    .rotation
                    .as_ref()
                    .filter(|q| q.frame == frame.index)
                    .and_then(|q| replicar::update_ticks::quaternion(q.value)),
            });
        };
        if let Some(ball) = &frame.ball {
            observe(players.len(), row.updates.ball_update_tick, ball);
        }
        for car in frame.current_cars() {
            if let Some(key) = &car.player
                && let Some(i) = players.iter().position(|p| p.key == key.0)
            {
                observe(
                    i,
                    row.updates.car_update_tick.get(i).copied().flatten(),
                    &car.body,
                );
            }
        }
    }
    out
}

fn measure(
    c: &Conversion,
    net: &NetworkReplay,
    errors: &mut Errors,
) -> Result<usize, Box<dyn Error>> {
    let mut arena = Arena::new(GameMode::Soccar);
    let mut ids = Vec::new();
    for p in &c.header.players {
        let team = if p.team == 0 {
            Team::Blue
        } else {
            Team::Orange
        };
        let hitbox = Hitbox::from_name(&p.hitbox).ok_or("unknown hitbox")?;
        ids.push(arena.add_car(team, hitbox.config()));
    }
    let observations = packets(c, net);
    let mut starts = 0;
    for start in (0..c.frames.len().saturating_sub(LAST)).step_by(STRIDE) {
        let window = &c.frames[start..=start + LAST];
        let first = &window[0];
        // Restoring a partial roster would leave cars from a previous start in the arena.
        if first.segment.is_none()
            || window.iter().enumerate().any(|(i, r)| {
                r.segment != first.segment
                    || r.sim_tick != first.sim_tick + i as u64
                    || r.state.cars.len() != ids.len()
                    || r.state.cars.iter().any(Option::is_none)
            })
        {
            continue;
        }
        let row = StateRow {
            frame: first.frame,
            sim_tick: first.sim_tick,
            state: first.state.clone(),
        };
        restore::set_arena_state(&mut arena, &restore::arena_state(&c.header, &row)?)?;
        starts += 1;
        for step in 1..=LAST {
            for (&id, car) in ids.iter().zip(&window[step - 1].state.cars) {
                let x = &car.as_ref().expect("complete roster").controls;
                arena.set_car_controls(
                    id,
                    CarControls {
                        throttle: x.throttle,
                        steer: x.steer,
                        pitch: x.pitch,
                        yaw: x.yaw,
                        roll: x.roll,
                        jump: x.jump,
                        boost: x.boost,
                        handbrake: x.handbrake,
                    },
                );
            }
            arena.step_tick();
            let h = match step {
                1..=15 => continue,
                16..=30 => 0,
                31..=60 => 1,
                _ => 2,
            };
            let packets = &observations[start + step];
            if let Some(ball) = packets[ids.len()] {
                errors[3][h].push(arena.get_ball_state().phys.pos.distance(ball.position));
            }
            for (&id, packet) in ids.iter().zip(packets) {
                let Some(packet) = packet else {
                    continue;
                };
                let car = arena.get_car_state(id);
                if car.is_demoed {
                    continue;
                }
                errors[0][h].push(car.phys.pos.distance(packet.position));
                if let Some(v) = packet.velocity {
                    errors[1][h].push(car.phys.vel.distance(v));
                }
                if let Some(q) = packet.rotation {
                    let delta = Quat::from_mat3a(&car.phys.rot_mat).normalize().conjugate() * q;
                    errors[2][h]
                        .push((2.0 * delta.xyz().length().atan2(delta.w.abs())).to_degrees());
                }
            }
        }
    }
    Ok(starts)
}

fn main() -> Result<(), Box<dyn Error>> {
    let meshes = Meshes::load("collision_meshes")?;
    let converter = Converter::new(&meshes, Default::default());
    let mut errors = Errors::default();
    let mut starts = 0;
    let mut seconds = 0.0;
    for path in env::args_os().skip(1) {
        let bytes = fs::read(&path)?;
        let t = Instant::now();
        let conversion = converter.convert(&bytes)?;
        let elapsed = t.elapsed().as_secs_f64();
        seconds += elapsed;
        let network = replicar::decode::decode(&replicar::parse(&bytes)?)?;
        let n = measure(&conversion, &network, &mut errors)?;
        starts += n;
        println!(
            "{path:?} {elapsed:.4} s {n} starts {}",
            conversion.header.state_sha256
        );
    }
    println!("Total {seconds:.4} s {starts} starts");
    let mut all = 1.0;
    for (metric, bins) in METRICS.iter().zip(&mut errors) {
        let mut product = 1.0;
        for (ticks, samples) in HORIZONS.iter().zip(bins) {
            if samples.is_empty() {
                return Err(format!("no {metric} samples for ticks {ticks}").into());
            }
            samples.sort_unstable_by(f32::total_cmp);
            let n = samples.len();
            let (p50, p90) = (samples[n / 2], samples[n * 9 / 10]);
            product *= f64::from(p50) * f64::from(p90);
            println!("{metric} {ticks} n={n} p50={p50:.6} p90={p90:.6}");
        }
        all *= product;
        println!("{metric} geometric mean {:.6}", product.powf(1. / 6.));
    }
    println!("H_all {:.6}", all.powf(1. / 24.));
    Ok(())
}
