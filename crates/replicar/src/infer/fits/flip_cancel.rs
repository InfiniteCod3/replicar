//! How much of a flip's pitch the player cancelled.

use glam::{Mat3A, Vec3A};
use rocketsim::{Arena, CarControls};

use super::{FitContext, FreeAirGuard, clamp_omega, fresh_pvw, raw_u8, same_car, seed_car};
use crate::infer::FitQuery;
use crate::update_ticks::quaternion;

const UPDATES_SCORED: usize = 1;

/// Fits flip pitch cancel in `[0, 1]` minimizing angular-velocity error at the next flip update(s).
pub(in crate::infer) fn fit_flip_cancel(
    ctx: FitContext,
    q: &FitQuery,
    base: &CarControls,
    scratch: &mut Arena,
) -> Option<f32> {
    let frames = ctx.frames;
    if q.car.body.angular_velocity_raw.as_ref()?.frame.get() != q.index || !ctx.in_play(q.index) {
        return None;
    }
    let counter = raw_u8(&q.car.inputs.dodge_active_raw)?;
    let (t_idx, same) = (ctx.timeline(q.index), same_car(q.car));
    let mut targets: Vec<(i64, Vec3A, Vec3A, Mat3A, Vec3A)> = Vec::new();
    for cand in q.index + 1..frames.len() {
        if ctx.timeline(cand) - t_idx > 96 {
            break;
        }
        let more = !targets.is_empty();
        let Some(other) = ctx.car_at(cand, &same) else {
            if more {
                break;
            }
            return None;
        };
        let (Some((pos, vel, ang)), Some(rot)) = (
            fresh_pvw(other, cand),
            other
                .body
                .rotation
                .as_ref()
                .filter(|x| x.frame.get() == cand),
        ) else {
            continue;
        };
        if raw_u8(&other.inputs.dodge_active_raw) != Some(counter) {
            if more {
                break;
            }
            return None;
        }
        let before = ctx
            .before_raw(q.car.life, cand)
            .map_or(0, |(c, m, gap)| c.or(m).map_or(gap / 2, i64::from));
        let ticks = (ctx.timeline(cand) - before) - (t_idx - q.ticks_before as i64);
        if !(targets.last().map_or(0, |t| t.0) + 1..=80).contains(&ticks) {
            if more {
                break;
            }
            return None;
        }
        let Some(quat) = quaternion(rot.value) else {
            continue;
        };
        targets.push((ticks, pos, vel, Mat3A::from_quat(quat), ang));
        if targets.len() == UPDATES_SCORED {
            break;
        }
    }
    if targets.is_empty() {
        return None;
    }
    let sign = q.state.flip_rel_torque.y.signum();
    let first_scored = usize::from(ctx.flip_cancel_holdout && targets.len() > 1);
    let (cfg, fast_single) = (q.hitbox.config(), targets.len() == 1);
    let (bpos, br2) = if fast_single {
        let nbj = (
            targets.last().map_or(0, |t| t.0 as usize),
            base.boost,
            false,
        );
        FreeAirGuard::ball_clear_bounds(q.state, Some(&q.ball), nbj)
    } else {
        (Vec3A::ZERO, -1.0)
    };
    super::refine_cancel(|cancel| {
        let mut c = *base;
        (c.jump, c.pitch) = (false, cancel * sign);
        if fast_single
            && let Some(mut fast) = FreeAirGuard::try_new_with_bounds(q.state, cfg, bpos, br2)
            && (0..targets[0].0).all(|_| fast.step::<false>(c))
        {
            return (clamp_omega(fast.car.state.phys.ang_vel) - targets[0].4).length();
        }
        let (mut start, mut start_tick, mut prev_t, mut total) = (*q.state, q.now, 0, 0.0f32);
        scratch.set_ball_state(q.ball);
        for (j, t) in targets.iter().enumerate() {
            seed_car(scratch, start, start_tick);
            scratch.set_car_controls(0, c);
            for _ in 0..(t.0 - prev_t) {
                scratch.step_tick();
            }
            let mut end = *scratch.get_car_state(0);
            if j >= first_scored {
                total += (clamp_omega(end.phys.ang_vel) - t.4).length();
            }
            (
                end.phys.pos,
                end.phys.vel,
                end.phys.rot_mat,
                end.phys.ang_vel,
            ) = (t.1, t.2, t.3, t.4);
            (start, start_tick, prev_t) = (end, scratch.tick_count(), t.0);
        }
        total
    })
}
