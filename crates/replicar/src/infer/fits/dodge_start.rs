//! When an airborne dodge started.

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, BallState, CarState};

use super::jump_timing::{WIDE_MIN_SHIFT, control_entries_wide};
use super::{DodgePlan, FitContext, refine_cancel, same_car, seed_car, vec3};
use crate::fast_air::{
    FreeAirCar, ball_can_touch_tight, ball_sweep_radius_sq, in_free_air_oriented,
};
use crate::infer::FitQuery;

/// Given an airborne car's update at `index` and a dodge counter that turns odd (with a torque) before the
/// next update, every start tick up to the second next update (both with chained ticks) is simulated, and
/// the one whose position and velocity best match that update wins; then the pitch cancel is chosen from its
/// angular velocity. The plan drives the interval to the next update only. Refused for spans with a withheld
/// or inactive frame. The ball is simulated from its state at this update's tick; other cars are not.
pub(in crate::infer) fn fit_dodge_start(
    ctx: FitContext,
    query: &FitQuery,
    scratch: &mut Arena,
    car_shift: Option<i64>,
) -> Option<DodgePlan> {
    let FitQuery {
        index,
        car,
        state,
        controls: base_controls,
        ticks_before,
        now: now_tick,
        ..
    } = *query;
    let ball = &query.ball;
    let frames = ctx.frames;
    let ang0 = car.body.angular_velocity_raw.as_ref()?;
    if ang0.frame.get() != index || (state.is_on_ground() && !state.is_jumping) {
        return None;
    }
    // A car that has not dodged yet has no dodge counter (it gets one at its first dodge).
    let counter = car.inputs.dodge_active_raw.as_ref().map_or(0, |d| d.value);
    if counter % 2 == 1 {
        return None;
    }
    let same_car = same_car(car);
    let t_index = ctx.timeline(index);
    // The activation: the first frame with an odd dodge counter of its own and a torque.
    let mut activation = None;
    for g in index + 1..frames.len() {
        if ctx.timeline(g) - t_index > 60 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            return None;
        }
        let other = frames[g].cars.iter().find(&same_car)?;
        if let Some(dodge) = other
            .inputs
            .dodge_active_raw
            .as_ref()
            .filter(|d| d.frame.get() == g)
            && dodge.value % 2 == 1
            && let Some(torque) = crate::simulate::dodge_torque(frames, g, other)
        {
            activation = Some((g, torque));
            break;
        }
    }
    let (activation_frame, torque) = activation?;
    // Plan only from the last update before the activation: a nearer update would reset the state under a
    // plan that ignores it.
    for g in index + 1..activation_frame {
        let other = frames[g].cars.iter().find(&same_car)?;
        if other
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.frame.get() == g)
        {
            return None;
        }
    }
    // The next updates at or after the activation frame. The first is the next reset of the state, at
    // its own tick (chained or not); later ones need a chained tick. Normally the second is the fit target,
    // but on a leading car whose counter leads the dodge by 10-25 ticks, the dodge may not appear until the
    // third or fourth update within 45 ticks.
    let ticks = ctx.ticks?;
    let origin_tick = ctx.timeline(index) - ticks_before as i64;
    let mut fresh: Vec<(u64, Vec3A, Vec3A, Vec3A)> = Vec::new();
    let mut fresh_frames: Vec<usize> = Vec::new();
    for g in activation_frame..frames.len() {
        if ctx.timeline(g) - origin_tick > 64 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            break;
        }
        let Some(other) = frames[g].cars.iter().find(&same_car) else {
            break;
        };
        let at = |f: FrameIndex| f.get() == g;
        let b = &other.body;
        let (Some(p), Some(v), Some(w)) = (
            b.position.as_ref().filter(|x| at(x.frame)),
            b.linear_velocity.as_ref().filter(|x| at(x.frame)),
            b.angular_velocity_raw.as_ref().filter(|x| at(x.frame)),
        ) else {
            continue;
        };
        let chain = ticks
            .cars
            .get(&(car.life, FrameIndex(g as u32)))
            .map(|&t| t as f32);
        let before = if fresh.is_empty() {
            chain
                .or(ticks.car_median[g].map(|t| t as f32))
                .unwrap_or((ctx.timeline(g) - ctx.timeline(g - 1)).max(0) as f32 / 2.0)
        } else {
            let Some(before) = chain else {
                continue;
            };
            before
        };
        let tick = (ctx.timeline(g) - before.round().max(0.0) as i64) - origin_tick;
        if !(1..=45).contains(&tick) {
            break;
        }
        if fresh
            .last()
            .is_some_and(|&(prev, _, _, _)| (tick as u64) <= prev)
        {
            continue;
        }
        fresh.push((
            tick as u64,
            vec3(p.value),
            vec3(v.value),
            vec3(w.value) * 0.01,
        ));
        fresh_frames.push(g);
        if fresh.len() == 4 {
            break;
        }
    }
    if fresh.len() < 2 {
        return None;
    }
    let tick_b = fresh[0].0;
    let first_frame = fresh_frames[0];
    let first_fresh_state = (fresh[0].1, fresh[0].2);
    let max_horizon = fresh.iter().map(|&(t, _, _, _)| t).max().unwrap();
    let [tx, ty, _] = torque;
    let (pitch, yaw) = ((-ty / 2.24).clamp(-1.0, 1.0), (-tx / 2.60).clamp(-1.0, 1.0));
    if (pitch * pitch + yaw * yaw).sqrt() <= 0.01 {
        return None;
    }
    let mut start = *state;
    // If RocketSim thinks the flip is used/expired (a flip reset the simulation missed, which
    // `infer_flip_resets` will grant at the press), clear the used flags so the scratch arena actually flips.
    if !start.has_flip_or_jump() {
        start.has_flipped = false;
        start.has_double_jumped = false;
        start.air_time_since_jump = 0.05;
    }
    start.has_jumped = true;
    if !state.is_jumping {
        start.is_jumping = false;
        start.air_time_since_jump = start.air_time_since_jump.max(0.05);
    }
    let mut base = *base_controls;
    base.jump = state.is_jumping && base_controls.jump;
    let frame_tick = ctx.timeline(first_frame) - origin_tick;
    let gap = (ctx.timeline(first_frame) - ctx.timeline(first_frame.saturating_sub(1))).max(4);
    let boost_at = |profile: Option<&[bool]>, tick: u64| -> bool {
        profile.map_or(base.boost, |p| p[tick as usize - 1])
    };
    type NoDodge = (Vec<CarState>, Vec<u64>, Vec<BallState>);
    let build_no_dodge =
        |scratch: &mut Arena, profile: Option<&[bool]>| -> (NoDodge, Option<NoDodge>) {
            let mut path = vec![start];
            let mut path_ticks = vec![now_tick];
            let mut path_ball = vec![*ball];
            scratch.set_ball_state(*ball);
            seed_car(scratch, start, now_tick);
            for step in 1..=max_horizon {
                let mut ctl = base;
                ctl.boost = boost_at(profile, step);
                scratch.set_car_controls(0, ctl);
                scratch.step_tick();
                path.push(*scratch.get_car_state(0));
                path_ticks.push(scratch.tick_count());
                path_ball.push(*scratch.get_ball_state());
            }
            // When jump is held at the start, also compute the immediate-release path (`hold = 0`) so both
            // `no_dodge_err` and the dodge search can distinguish a released tap jump from a continued hold.
            let path_rel = if base.jump {
                let mut rel_path = vec![start];
                let mut rel_ticks = vec![now_tick];
                let mut rel_ball = vec![*ball];
                scratch.set_ball_state(*ball);
                seed_car(scratch, start, now_tick);
                for step in 1..=max_horizon {
                    let mut rel = base;
                    rel.boost = boost_at(profile, step);
                    rel.jump = false;
                    scratch.set_car_controls(0, rel);
                    scratch.step_tick();
                    rel_path.push(*scratch.get_car_state(0));
                    rel_ticks.push(scratch.tick_count());
                    rel_ball.push(*scratch.get_ball_state());
                }
                Some((rel_path, rel_ticks, rel_ball))
            } else {
                None
            };
            ((path, path_ticks, path_ball), path_rel)
        };
    let build_pre_hold = |scratch: &mut Arena,
                          full: &NoDodge,
                          profile: Option<&[bool]>,
                          hold_len: u64,
                          limit: u64|
     -> NoDodge {
        let h = (hold_len as usize).min(limit as usize);
        let mut pre_car = full.0[..=h].to_vec();
        let mut pre_ticks = full.1[..=h].to_vec();
        let mut pre_ball = full.2[..=h].to_vec();
        if (h as u64) < limit {
            scratch.set_ball_state(pre_ball[h]);
            seed_car(scratch, pre_car[h], pre_ticks[h]);
            for step in (h as u64 + 1)..=limit {
                let mut rel = base;
                rel.boost = boost_at(profile, step);
                rel.jump = false;
                scratch.set_car_controls(0, rel);
                scratch.step_tick();
                pre_car.push(*scratch.get_car_state(0));
                pre_ticks.push(scratch.tick_count());
                pre_ball.push(*scratch.get_ball_state());
            }
        }
        (pre_car, pre_ticks, pre_ball)
    };
    let hitbox_config = query.hitbox.config();
    let run_with = |scratch: &mut Arena,
                    no_dodge: (&[CarState], &[u64], &[BallState]),
                    profile: Option<&[bool]>,
                    dodge_tick: u64,
                    horizon: u64,
                    cancel: f32|
     -> Vec<CarState> {
        let (path, path_ticks, path_ball) = no_dodge;
        let resume = dodge_tick as usize - 1;
        let held_before = path[resume].prev_controls().jump;
        if held_before && resume == 0 {
            return Vec::new();
        }
        let start_idx = if held_before { resume - 1 } else { resume };
        let start_car = path[start_idx];
        let start_ball = &path_ball[start_idx];
        let total_steps = (horizon - dodge_tick + 1) as usize + usize::from(held_before);
        let can_boost = base.boost || profile.is_some_and(|p| p.iter().any(|&b| b));
        if FreeAirCar::can_start(&start_car)
            && in_free_air_oriented(start_car.phys.pos, start_car.phys.rot_mat, &hitbox_config)
        {
            let ball_r_sq =
                if !ball_can_touch_tight(&start_car, start_ball, total_steps, can_boost, true) {
                    -1.0
                } else {
                    ball_sweep_radius_sq(start_ball, total_steps)
                };
            let bp = start_ball.phys.pos;
            if ball_r_sq < 0.0 || (start_car.phys.pos - bp).length_squared() > ball_r_sq {
                let mut fast = FreeAirCar::new(start_car, hitbox_config);
                let mut ok = true;
                if held_before {
                    let mut rel = base;
                    rel.boost = boost_at(profile, resume as u64);
                    rel.jump = false;
                    fast.step_tick(rel);
                    if !in_free_air_oriented(
                        fast.state.phys.pos,
                        fast.state.phys.rot_mat,
                        &hitbox_config,
                    ) || (ball_r_sq >= 0.0
                        && (fast.state.phys.pos - bp).length_squared() <= ball_r_sq)
                    {
                        ok = false;
                    }
                }
                if ok {
                    let mut after = Vec::with_capacity((horizon - dodge_tick + 1) as usize);
                    for tick in dodge_tick..=horizon {
                        let mut controls = base;
                        controls.boost = boost_at(profile, tick);
                        controls.jump = false;
                        if tick == dodge_tick {
                            controls.jump = true;
                            controls.pitch = pitch;
                            controls.yaw = yaw;
                            controls.roll = 0.0;
                        } else {
                            let sign = fast.state.flip_rel_torque.y.signum();
                            controls.pitch = cancel * sign;
                        }
                        fast.step_tick(controls);
                        if !in_free_air_oriented(
                            fast.state.phys.pos,
                            fast.state.phys.rot_mat,
                            &hitbox_config,
                        ) || (ball_r_sq >= 0.0
                            && (fast.state.phys.pos - bp).length_squared() <= ball_r_sq)
                        {
                            ok = false;
                            break;
                        }
                        let mut end = fast.state;
                        let speed = end.phys.ang_vel.length();
                        if speed > 5.5 {
                            end.phys.ang_vel *= 5.5 / speed;
                        }
                        after.push(end);
                    }
                    if ok {
                        return after;
                    }
                }
            }
        }
        if held_before {
            scratch.set_ball_state(path_ball[resume - 1]);
            seed_car(scratch, path[resume - 1], path_ticks[resume - 1]);
            let mut rel = base;
            rel.boost = boost_at(profile, resume as u64);
            rel.jump = false;
            scratch.set_car_controls(0, rel);
            scratch.step_tick();
        } else {
            scratch.set_ball_state(path_ball[resume]);
            seed_car(scratch, path[resume], path_ticks[resume]);
        }
        if scratch.get_car_state(0).is_on_ground() {
            return Vec::new();
        }
        let mut after = Vec::with_capacity((horizon - dodge_tick + 1) as usize);
        for tick in dodge_tick..=horizon {
            let mut controls = base;
            controls.boost = boost_at(profile, tick);
            controls.jump = false;
            if tick == dodge_tick {
                controls.jump = true;
                controls.pitch = pitch;
                controls.yaw = yaw;
                controls.roll = 0.0;
            } else {
                let sign = scratch.get_car_state(0).flip_rel_torque.y.signum();
                controls.pitch = cancel * sign;
            }
            scratch.set_car_controls(0, controls);
            scratch.step_tick();
            let mut end = *scratch.get_car_state(0);
            let speed = end.phys.ang_vel.length();
            if speed > 5.5 {
                end.phys.ang_vel *= 5.5 / speed;
            }
            after.push(end);
        }
        after
    };
    let search_profile = |scratch: &mut Arena, profile: Option<&[bool]>| {
        let (full, rel_opt) = build_no_dodge(scratch, profile);
        let (ref path, ref path_ticks, ref path_ball) = full;
        let mut chosen: Option<(usize, u64, f32, bool)> = None;
        for second_idx in 1..fresh.len() {
            let second = fresh[second_idx];
            let horizon = second.0;
            let (lo, hi) = (
                (frame_tick - gap).max(1),
                frame_tick.min(second.0 as i64 - 1),
            );
            let first_err_on = |pre: &[CarState],
                                after: Option<&[CarState]>,
                                dodge_tick: u64|
             -> Option<(u64, f32)> {
                let target = &first_fresh_state;
                let mut best_tick: Option<(u64, f32)> = None;
                for tb in lo.max(1) as u64..=hi.max(0) as u64 {
                    let st = if tb < dodge_tick {
                        &pre[tb as usize]
                    } else if let Some(after) = after {
                        &after[(tb - dodge_tick) as usize]
                    } else {
                        &pre[tb as usize]
                    };
                    let error =
                        (st.phys.pos - target.0).length() + 0.1 * (st.phys.vel - target.1).length();
                    if best_tick.is_none_or(|(_, e)| error < e - 1e-4) {
                        best_tick = Some((tb, error));
                    }
                }
                best_tick
            };
            let both = second_idx == 1
                && ctx.fit_on_next_update
                && ctx.dodge_first_update_tick
                && lo <= hi;
            let no_dodge_end = &path[horizon as usize];
            let mut no_dodge_err = (no_dodge_end.phys.pos - second.1).length()
                + 0.1 * (no_dodge_end.phys.vel - second.2).length();
            if both {
                no_dodge_err += first_err_on(path, None, horizon + 1).map_or(0.0, |(_, e)| e);
            }
            if let Some((ref rel_path, _, _)) = rel_opt {
                let rel_end = &rel_path[horizon as usize];
                let mut rel_err = (rel_end.phys.pos - second.1).length()
                    + 0.1 * (rel_end.phys.vel - second.2).length();
                if both {
                    rel_err += first_err_on(rel_path, None, horizon + 1).map_or(0.0, |(_, e)| e);
                }
                no_dodge_err = no_dodge_err.min(rel_err);
            }
            let mut best: Option<(u64, f32)> = None;
            let start_search = if second_idx == 1 {
                1
            } else {
                // Earlier target matched no-dodge, so start from the prior target (minus a small margin).
                fresh[second_idx - 1].0.saturating_sub(2).max(1)
            };
            for dodge_tick in start_search..=horizon {
                let after = run_with(
                    scratch,
                    (path, path_ticks, path_ball),
                    profile,
                    dodge_tick,
                    horizon,
                    0.0,
                );
                let Some(end) = after.last() else {
                    continue;
                };
                let mut error =
                    (end.phys.pos - second.1).length() + 0.1 * (end.phys.vel - second.2).length();
                if both {
                    error += first_err_on(path, Some(&after), dodge_tick).map_or(0.0, |(_, e)| e);
                }
                if error.is_finite() && best.is_none_or(|(_, e)| error < e - 1e-4) {
                    best = Some((dodge_tick, error));
                }
            }
            let full_beats = best.is_some_and(|(_, e)| e < no_dodge_err - 1.0);
            // When `full` (holding jump through `dodge_tick - 2`) either misses the dodge or leaves a large
            // residual (>5 UU) on a short-tap flip, also search on `rel_opt` (immediate release, matching
            // `hold_offset = None`) so short-tap flips are not skipped or mis-timed.
            let mut rel_best: Option<(u64, f32)> = None;
            if let Some((ref rel_path, ref rel_ticks, ref rel_ball)) = rel_opt
                && (!full_beats || best.is_some_and(|(_, e)| e > 5.0))
            {
                for dodge_tick in start_search..=horizon {
                    let after = run_with(
                        scratch,
                        (rel_path, rel_ticks, rel_ball),
                        profile,
                        dodge_tick,
                        horizon,
                        0.0,
                    );
                    let Some(end) = after.last() else {
                        continue;
                    };
                    let mut error = (end.phys.pos - second.1).length()
                        + 0.1 * (end.phys.vel - second.2).length();
                    if both {
                        error += first_err_on(rel_path, Some(&after), dodge_tick)
                            .map_or(0.0, |(_, e)| e);
                    }
                    if error.is_finite() && rel_best.is_none_or(|(_, e)| error < e - 1e-4) {
                        rel_best = Some((dodge_tick, error));
                    }
                }
            }
            if let Some((rdt, rerr)) = rel_best
                && rerr < no_dodge_err - 1.0
                && ((!full_beats && rerr < 12.0)
                    || best.is_some_and(|(_, ferr)| rerr < ferr * 0.50 && rerr < ferr - 3.0))
            {
                chosen = Some((second_idx, rdt, rerr, true));
                break;
            }
            let Some((dodge_tick, best_err)) = best else {
                continue;
            };
            // If dodging improves meaningfully over no-dodge, this update holds the dodge.
            if best_err < no_dodge_err - 1.0 {
                chosen = Some((second_idx, dodge_tick, best_err, false));
                break;
            }
        }
        chosen.map(|(si, dt, err, used_rel)| (si, dt, err, used_rel, full, rel_opt))
    };
    let base_fit = search_profile(scratch, None);
    // For leading cars (`wide.is_some()`) with available boost, check whether a post-origin shifted
    // boost switch (`origin_tick <= e.1 + base_shift < tau`, matching `Simulator::switches`) explains
    // the flip trajectory substantially better than holding `base.boost` constant.
    let shifted_boost = car_shift
        .filter(|&s| s >= WIDE_MIN_SHIFT && state.boost > 0.0)
        .and_then(|base_shift| {
            let last_fresh_frame = *fresh_frames.last().unwrap();
            let entries = control_entries_wide(
                ctx,
                index,
                last_fresh_frame,
                car,
                false,
                Some((origin_tick, (base_shift + 18).min(44))),
            );
            let prof: Vec<bool> = (1..=max_horizon)
                .map(|step| {
                    let tau = origin_tick + step as i64;
                    let j = entries.partition_point(|e| e.1 + base_shift < tau);
                    if j > 0 && entries[j - 1].1 + base_shift >= origin_tick {
                        entries[j - 1].5
                    } else {
                        base.boost
                    }
                })
                .collect();
            prof.iter().any(|&b| b != base.boost).then_some(prof)
        });
    let mut use_shifted = false;
    let (second_idx, mut dodge_tick, used_rel, full_no_dodge, rel_no_dodge) =
        if let Some(ref prof) = shifted_boost {
            let sh_fit = search_profile(scratch, Some(prof));
            let adopt = match (&base_fit, &sh_fit) {
                (None, Some((_, _, sh_err, _, _, _))) => *sh_err < 15.0,
                (Some((bi, _, b_err, _, _, _)), Some((si, _, s_err, _, _, _))) => {
                    if si == bi {
                        *s_err < *b_err - 1.0 && *s_err < *b_err * 0.85
                    } else {
                        *s_err < *b_err - 5.0 && *s_err < *b_err * 0.50
                    }
                }
                _ => false,
            };
            if adopt {
                use_shifted = true;
                let (si, dt, _, ur, full, rel) = sh_fit.unwrap();
                (si, dt, ur, full, rel)
            } else {
                let (si, dt, _, ur, full, rel) = base_fit?;
                (si, dt, ur, full, rel)
            }
        } else {
            let (si, dt, _, ur, full, rel) = base_fit?;
            (si, dt, ur, full, rel)
        };
    let active_boost: Option<&[bool]> = if use_shifted {
        shifted_boost.as_deref()
    } else {
        None
    };
    let second = fresh[second_idx];
    let horizon = second.0;
    let (lo, hi) = (
        (frame_tick - gap).max(1),
        frame_tick.min(second.0 as i64 - 1),
    );
    let both = second_idx == 1 && ctx.fit_on_next_update && ctx.dodge_first_update_tick && lo <= hi;
    // When jump is already held at `index`, fit exact `hold_offset` at the chosen `dodge_tick` so
    // `PendingDodge::hold_until` matches the replay's jump release instead of dropping immediately or
    // over-holding into a short-tap flip. When immediate release (`h = 0`) wins on a clean `full` fit,
    // leave `dodge_tick` and the baseline pre-dodge path untouched so `first_update` / `align_contacts`
    // never drift; when the high-residual `rel` fallback rescued a short-tap flip, keep `rel_nd`.
    let mut hold_offset: Option<u64> = None;
    let (path, path_ticks, path_ball) = if let Some(rel_nd) = rel_no_dodge {
        if used_rel {
            rel_nd
        } else {
            let min_owed = 3u64.saturating_sub(u64::from(state.jump_ticks));
            let max_left = 24u64.saturating_sub(u64::from(state.jump_ticks));
            let max_h = dodge_tick.saturating_sub(2).min(max_left);
            if dodge_tick >= 2 && max_h > min_owed {
                let score_pre = |scratch: &mut Arena, pre: &NoDodge| -> Option<f32> {
                    let after = run_with(
                        scratch,
                        (&pre.0, &pre.1, &pre.2),
                        active_boost,
                        dodge_tick,
                        horizon,
                        0.0,
                    );
                    let end = after.last()?;
                    let mut err = (end.phys.pos - second.1).length()
                        + 0.1 * (end.phys.vel - second.2).length();
                    if both {
                        let mut best_first = f32::INFINITY;
                        for tb in lo.max(1) as u64..=hi.max(0) as u64 {
                            let st = if tb < dodge_tick {
                                &pre.0[tb as usize]
                            } else {
                                &after[(tb - dodge_tick) as usize]
                            };
                            let e = (st.phys.pos - first_fresh_state.0).length()
                                + 0.1 * (st.phys.vel - first_fresh_state.1).length();
                            if e < best_first {
                                best_first = e;
                            }
                        }
                        if best_first.is_finite() {
                            err += best_first;
                        }
                    } else {
                        for u in &fresh[1..second_idx] {
                            if u.0 < dodge_tick {
                                let st = &pre.0[u.0 as usize];
                                err += (st.phys.pos - u.1).length()
                                    + 0.1 * (st.phys.vel - u.2).length();
                            }
                        }
                    }
                    err.is_finite().then_some(err)
                };
                let err_zero = score_pre(scratch, &rel_nd);
                let mut best_held: Option<(u64, f32)> = None;
                for h in (min_owed + 1)..=max_h {
                    let pre_h =
                        build_pre_hold(scratch, &full_no_dodge, active_boost, h, dodge_tick);
                    if let Some(e) = score_pre(scratch, &pre_h)
                        && best_held.is_none_or(|(_, b)| e < b - 1e-4)
                    {
                        best_held = Some((h, e));
                    }
                }
                let pick_held = match (err_zero, best_held) {
                    (None, Some(_)) => true,
                    (Some(e0), Some((_, eh))) => eh < e0 - 0.5 && eh < e0 * 0.85,
                    _ => false,
                };
                if pick_held && let Some((h, _)) = best_held {
                    hold_offset = Some(h);
                    build_pre_hold(scratch, &full_no_dodge, active_boost, h, max_horizon)
                } else {
                    full_no_dodge
                }
            } else {
                full_no_dodge
            }
        }
    } else {
        full_no_dodge
    };
    let run_all =
        |scratch: &mut Arena, dodge_tick: u64, horizon: u64, cancel: f32| -> Vec<CarState> {
            run_with(
                scratch,
                (&path, &path_ticks, &path_ball),
                active_boost,
                dodge_tick,
                horizon,
                cancel,
            )
        };
    let first_error = |after: &[CarState], dodge_tick: u64| -> Option<(u64, f32)> {
        let target = &first_fresh_state;
        let mut best_tick: Option<(u64, f32)> = None;
        for tb in lo.max(1) as u64..=hi.max(0) as u64 {
            let st = if tb < dodge_tick {
                &path[tb as usize]
            } else {
                &after[(tb - dodge_tick) as usize]
            };
            let error = (st.phys.pos - target.0).length() + 0.1 * (st.phys.vel - target.1).length();
            if best_tick.is_none_or(|(_, e)| error < e - 1e-4) {
                best_tick = Some((tb, error));
            }
        }
        best_tick
    };
    // When not boosting (so orientation/flip-cancel does not confound translation) and a clean 3rd update
    // lies within `max_horizon`, use its Z-damping (`flip_time >= 0.15 s`) and continued trajectory to break
    // `+-1..2` tick ambiguities on `dodge_tick` without degrading `second`, crossing `tick_b`, or shifting
    // `first_update`'s tick.
    let any_boost = base.boost || active_boost.is_some_and(|p| p.iter().any(|&b| b));
    if !any_boost
        && let Some(&third) = fresh.get(second_idx + 1)
        && third.0 > horizon
    {
        let score_2 = |after: &[CarState], dt: u64| -> Option<f32> {
            let idx2 = (horizon.checked_sub(dt)?) as usize;
            let end = after.get(idx2)?;
            let e = (end.phys.pos - second.1).length() + 0.1 * (end.phys.vel - second.2).length();
            e.is_finite().then_some(e)
        };
        let base_after3 = run_all(scratch, dodge_tick, third.0, 0.0);
        if let Some(end3) = base_after3.last()
            && !end3.is_on_ground()
            && !end3.wheels_with_contact().iter().any(Option::is_some)
            && let Some(base_e2) = score_2(&base_after3, dodge_tick)
        {
            let base_tb = both
                .then(|| first_error(&base_after3, dodge_tick).map(|(tb, _)| tb))
                .flatten();
            let base_def = dodge_tick > tick_b;
            let base_e3 =
                (end3.phys.pos - third.1).length() + 0.1 * (end3.phys.vel - third.2).length();
            let base_xy3 = (end3.phys.pos - third.1).truncate().length();
            if base_e3.is_finite() && base_e3 < 40.0 && base_xy3 < 25.0 && base_e3 > 1.5 {
                let min_dt = hold_offset.map_or(1, |h| h + 2);
                let dt_lo = dodge_tick.saturating_sub(2).max(min_dt);
                let dt_hi = (dodge_tick + 2).min(horizon);
                let mut best_dt = dodge_tick;
                let mut best_e3 = base_e3;
                for dt in dt_lo..=dt_hi {
                    if dt == dodge_tick || (dt > tick_b) != base_def {
                        continue;
                    }
                    let after3 = run_all(scratch, dt, third.0, 0.0);
                    let Some(c_end3) = after3.last() else {
                        continue;
                    };
                    if c_end3.is_on_ground()
                        || c_end3.wheels_with_contact().iter().any(Option::is_some)
                    {
                        continue;
                    }
                    let Some(c_e2) = score_2(&after3, dt) else {
                        continue;
                    };
                    if c_e2 > base_e2 + 0.8 {
                        continue;
                    }
                    if let Some(btb) = base_tb
                        && first_error(&after3, dt).map(|(tb, _)| tb) != Some(btb)
                    {
                        continue;
                    }
                    let c_e3 = (c_end3.phys.pos - third.1).length()
                        + 0.1 * (c_end3.phys.vel - third.2).length();
                    if c_e3.is_finite()
                        && c_e3 < base_e3 - 1.5
                        && c_e3 < base_e3 * 0.75
                        && c_e3 < best_e3 - 1e-4
                    {
                        best_dt = dt;
                        best_e3 = c_e3;
                    }
                }
                dodge_tick = best_dt;
            }
        }
    }
    // A start after the next update is not driven here (that update resets the state); the trigger at the
    // activation frame applies instead.
    let mut deferred = dodge_tick > tick_b;
    let cancel = refine_cancel(|cancel| {
        let after = run_all(scratch, dodge_tick, horizon, cancel);
        let Some(end) = after.last() else {
            return f32::INFINITY;
        };
        (end.phys.ang_vel - second.3).length()
    })?;
    // The first update after the activation has no chained tick (a dodge breaks the motion the chains rely
    // on), so its tick is only known to lie within the frame gap before its frame: with the start and cancel
    // fitted on the second update, the tick in that range at which the fitted path reproduces this update
    // (position and velocity) is its tick. Only override when the dodge actually precedes the first update.
    let mut first_update = None;
    if ctx.dodge_first_update_tick && lo <= hi && dodge_tick <= hi as u64 {
        let after = run_all(scratch, dodge_tick, horizon, cancel);
        if !after.is_empty()
            && let Some((tb, _)) = first_error(&after, dodge_tick)
        {
            first_update = Some((first_frame, (frame_tick - tb as i64).max(0) as u64, tb));
            deferred = dodge_tick > tb;
        }
    }
    Some(DodgePlan {
        activation_frame,
        start_offset: dodge_tick,
        duration: match first_update {
            Some((_, _, tb)) if !deferred => tb,
            _ if deferred => second.0,
            _ => tick_b,
        },
        pitch,
        yaw,
        cancel,
        first_update: first_update.map(|(frame, before, _)| (frame, before)),
        hold_offset,
    })
}
