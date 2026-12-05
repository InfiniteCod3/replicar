//! A jump from the ground and the dodge that follows it, fitted together.

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, CarControls, CarState};

use super::ground_timing::{
    ExactBallCache, FastCar, MAX_FAST_BALL_STEPS, is_soccar_fast_arena, soccar_world_for,
};
use super::jump_timing::{SHIFTS, WIDE_MIN_SHIFT, control_entries_wide, controls_with};
use super::{
    DodgePlan, FitContext, GroundFlip, GroundSchedule, network_controls, prepare_ball_mode,
    refine_cancel, same_car, seed_car, vec3,
};
use crate::decode::{NetworkCar, NetworkValue};
use crate::fast_air::{
    FreeAirCar, ball_can_touch_any_surface, ball_can_touch_tight, ball_sweep_radius_sq,
    in_free_air_oriented,
};
use crate::fast_plane::FastPlaneConfig;
use crate::infer::FitQuery;

/// Both the jump and the dodge counter turn odd before the second next update. One shift of the jump
/// counter's switches and the dodge press tick (relative to the midpoint-rule tick of the activation frame)
/// are searched on the second next update (chained tick; position and velocity, jointly with the first
/// update when in-sample), the press from a saved no-dodge path per shift (releasing jump the tick before
/// `press` to match `Simulator::release_before_presses`), then the pitch cancel from its angular velocity.
/// The plan drives the interval to the next update (the jump per tick, and the dodge if its press falls
/// inside it). Refused for a car not on a surface, changing double-jump or flip counters, spans over 45
/// ticks, or a withheld or inactive frame. The ball is simulated from its state at this update's tick; other
/// cars are not.
pub(in crate::infer) fn fit_ground_flip(
    ctx: FitContext,
    query: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    car_shift: Option<i64>,
) -> Option<GroundFlip> {
    let FitQuery {
        index,
        car,
        state,
        ticks_before,
        now: now_tick,
        ..
    } = *query;
    let ball = &query.ball;
    let frames = ctx.frames;
    let ticks = ctx.ticks?;
    if !ctx.in_play(index) || !state.is_on_ground() {
        return None;
    }
    let wide = car_shift.filter(|&s| s >= WIDE_MIN_SHIFT);
    let max_shift = wide.map_or(*SHIFTS.end(), |s| (s + 18).clamp(*SHIFTS.end(), 44));
    let min_shift = wide.map_or(*SHIFTS.start(), |s| (s - 14).max(*SHIFTS.start()));
    let base_shift = wide.unwrap_or(0);
    let same_car = same_car(car);
    let value = |v: &Option<NetworkValue<u8>>| v.as_ref().map(|v| v.value);
    let others = |c: &NetworkCar| {
        [
            value(&c.inputs.double_jump_active_raw),
            value(&c.inputs.flip_car_active_raw),
        ]
    };
    let jump_odd = |c: &NetworkCar| value(&c.inputs.jump_active_raw).is_some_and(|v| v % 2 == 1);
    let dodge_odd = |c: &NetworkCar| value(&c.inputs.dodge_active_raw).is_some_and(|v| v % 2 == 1);
    let a_others = others(car);
    if a_others.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let t_a = ctx.timeline(index) - ticks_before as i64;
    if jump_odd(car) {
        let mut g0 = index;
        while g0 > 0
            && ctx.in_play(g0 - 1)
            && frames[g0 - 1]
                .cars
                .iter()
                .find(&same_car)
                .is_some_and(jump_odd)
        {
            g0 -= 1;
        }
        let max_age = if wide.is_some() { max_shift + 4 } else { 4 };
        if state.has_jumped || state.is_jumping || ctx.timeline(g0) <= t_a - max_age {
            return None;
        }
    }
    // The activation: the first frame with an odd dodge counter of its own and a torque. For a leading car
    // whose dodge counter already turned odd while still on the ground, walk back to its rising frame.
    let mut activation = None;
    if dodge_odd(car) {
        if wide.is_none() || state.has_jumped || state.has_flipped {
            return None;
        }
        let mut g0 = index;
        while g0 > 0
            && ctx.in_play(g0 - 1)
            && frames[g0 - 1]
                .cars
                .iter()
                .find(&same_car)
                .is_some_and(dodge_odd)
        {
            g0 -= 1;
        }
        if ctx.timeline(g0) > t_a - (max_shift + 4)
            && let Some(other) = frames[g0].cars.iter().find(&same_car)
            && let Some(torque) = crate::simulate::dodge_torque(frames, g0, other)
        {
            activation = Some((g0, torque));
        }
    } else {
        for g in index + 1..frames.len() {
            if ctx.timeline(g) - t_a > 60 {
                break;
            }
            if !ctx.in_play(g) || ctx.withheld(g) {
                return None;
            }
            let other = frames[g].cars.iter().find(&same_car)?;
            if others(other) != a_others {
                return None;
            }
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
    }
    let (activation_frame, torque) = activation?;
    let [tx, ty, _] = torque;
    let (pitch, yaw) = ((-ty / 2.24).clamp(-1.0, 1.0), (-tx / 2.60).clamp(-1.0, 1.0));
    if (pitch * pitch + yaw * yaw).sqrt() <= 0.01 {
        return None;
    }
    // The next updates after a: the first is the next reset of the state (its own tick, chained or not);
    // later ones need a chained tick and are candidate fit targets (up to 4 updates within 45 ticks, so a
    // leading car whose dodge fires 10-25 ticks after its counter does not fit prematurely against an earlier
    // pre-dodge update).
    let mut fresh: Vec<(usize, i64, Vec3A, Vec3A, Vec3A)> = Vec::new();
    let mut unchained_after_act: Vec<usize> = Vec::new();
    for g in index + 1..frames.len() {
        if ctx.timeline(g) - t_a > 64 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            if fresh.len() >= 2 {
                break;
            }
            return None;
        }
        let Some(other) = frames[g].cars.iter().find(&same_car) else {
            if fresh.len() >= 2 {
                break;
            }
            return None;
        };
        if others(other) != a_others {
            if fresh.len() >= 2 {
                break;
            }
            return None;
        }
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
                if g >= activation_frame {
                    unchained_after_act.push(g);
                }
                continue;
            };
            before
        };
        let t_u = ctx.timeline(g) - before.round().max(0.0) as i64;
        if !fresh.is_empty() && t_u - t_a > 45 {
            break;
        }
        fresh.push((g, t_u, vec3(p.value), vec3(v.value), vec3(w.value) * 0.01));
        if fresh.len() == 4 {
            break;
        }
    }
    if fresh.len() < 2 {
        return None;
    }
    let (frame_b, t_b, pos_b, vel_b, _) = fresh[0];
    let ticks_ab = t_b - t_a;
    if ticks_ab < 1 {
        return None;
    }
    let max_last_frame = fresh.last().unwrap().0;
    let entries = control_entries_wide(
        ctx,
        index,
        max_last_frame,
        car,
        true,
        wide.map(|_| (t_a, max_shift)),
    );
    // The jump counter must turn odd after a (or early enough to shift in for a leading car) and no later
    // than the activation.
    let has_jump = if wide.is_some() {
        !state.has_jumped
            && !state.is_jumping
            && entries
                .iter()
                .any(|e| e.6 && e.1 + max_shift > t_a && e.0 <= ctx.timeline(activation_frame) + 4)
    } else {
        entries
            .iter()
            .any(|e| e.6 && e.0 > t_a - 4 && e.0 <= ctx.timeline(activation_frame) + 4)
    };
    if !has_jump {
        return None;
    }
    let act_start = entries
        .iter()
        .find(|e| e.0 == ctx.timeline(activation_frame))
        .map(|e| e.1)?;
    let own = network_controls(car);
    let own_entry = (own.throttle, own.steer, own.handbrake, own.boost);
    let controls_at =
        |shift: i64, tau: i64| controls_with(&entries, own_entry, base_shift, shift, tau, false);
    let frame_tick_b = ctx.timeline(frame_b) - t_a;
    let gap_b = (ctx.timeline(frame_b) - ctx.timeline(frame_b.saturating_sub(1))).max(4);
    let first_is_chained = ticks
        .cars
        .contains_key(&(car.life, FrameIndex(frame_b as u32)));
    let mut shift_order: Vec<i64> = (min_shift..=max_shift).collect();
    if let Some(s) = wide {
        shift_order.sort_by_key(|&x| ((x - s).abs(), x));
    }
    // Line 534 discards any plan whose jump does not start in `1..=ticks_ab_eff` (at most `max_first_ab`).
    // If no shift in `shift_order` can place `jump = true` inside `1..=max_first_ab`, skip the entire
    // RocketSim sweep early (bit-exact pre-filter).
    let max_first_ab = ticks_ab.max(frame_tick_b).min(45);
    if max_first_ab < 1
        || !shift_order
            .iter()
            .any(|&s| (1..=max_first_ab).any(|step| controls_at(s, t_a + step).4))
    {
        return None;
    }
    let max_horizon = fresh[1..]
        .iter()
        .filter_map(|&(lf, tc, _, _, _)| {
            let ac = tc - t_a;
            (ac > ticks_ab && ac <= 45 && activation_frame <= lf).then_some(ac as usize)
        })
        .max()
        .unwrap_or(0);
    if max_horizon == 0 {
        return None;
    }
    let hitbox_cfg = query.hitbox.config();
    let can_boost = state.is_boosting || own.boost || entries.iter().any(|e| e.5);
    let near_ball = ball_can_touch_any_surface(state, ball, max_horizon, can_boost, true);
    prepare_ball_mode(scratch, ball_parked, near_ball.then_some(*ball));
    let fast_cfg = FastPlaneConfig::for_config(hitbox_cfg);
    let soccar_fast = is_soccar_fast_arena(scratch);
    let world = soccar_world_for(scratch);
    let mut ball_cache = ExactBallCache::new(
        scratch,
        state,
        *ball,
        max_horizon,
        near_ball,
        can_boost,
        true,
    );
    let fast_init = FastCar::init(state, &fast_cfg, soccar_fast, world);
    // Search candidate second updates in order; stop at the first update where dodging improves meaningfully
    // over jumping without dodging yet (universal guard: prevents premature dodges on pre-dodge updates).
    let mut chosen: Option<(usize, i64, i64, f32)> = None;
    for second_idx in 1..fresh.len() {
        let (last_frame, t_c, target_pos, target_vel, _) = fresh[second_idx];
        let ticks_ac = t_c - t_a;
        if ticks_ac <= ticks_ab || ticks_ac > 45 || activation_frame > last_frame {
            continue;
        }
        let horizon = ticks_ac as usize;
        // With `together == false`, `(throttle, steer, handbrake, boost)` do not depend on `shift`:
        // precompute once per `second_idx` instead of rescanning `entries` inside the inner loops.
        let base_ctls: Vec<(f32, f32, bool, bool)> = (1..=horizon)
            .map(|step| {
                let c = controls_at(base_shift, t_a + step as i64);
                (c.0, c.1, c.2, c.3)
            })
            .collect();
        let (lo_b, hi_b) = (
            (frame_tick_b - gap_b).max(1),
            frame_tick_b.min(ticks_ac - 1),
        );
        let fit_first_tick = ctx.dodge_first_update_tick
            && (frame_b >= activation_frame || !first_is_chained)
            && lo_b <= hi_b;
        let score_first =
            ctx.fit_on_next_update && (fit_first_tick || (ticks_ab >= 1 && ticks_ab < ticks_ac));
        let first_err = |states: &[CarState]| -> f32 {
            if fit_first_tick {
                let mut best_e = f32::INFINITY;
                for tb in lo_b as usize..=hi_b as usize {
                    let st = &states[tb];
                    let e = (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length();
                    if e < best_e {
                        best_e = e;
                    }
                }
                best_e
            } else {
                let st = &states[ticks_ab as usize];
                (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length()
            }
        };
        let press_lo = (act_start + min_shift - t_a).max(2);
        let press_hi = (act_start + max_shift - t_a).min(horizon as i64);
        if press_lo > press_hi {
            continue;
        }
        let mut best: Option<(i64, i64, f32)> = None;
        let mut best_no_dodge = f32::INFINITY;
        let mut seen_jumps: Vec<Vec<bool>> = Vec::new();
        let mut states_buf: Vec<CarState> = Vec::with_capacity(horizon + 1);
        for &shift in &shift_order {
            let mut jumped = false;
            let mut released = false;
            let jump_seq: Vec<bool> = (1..=horizon)
                .map(|step| {
                    if released {
                        false
                    } else {
                        let tau = t_a + step as i64;
                        let j = entries.partition_point(|e| e.1 + shift <= tau);
                        let raw = j > 0 && entries[j - 1].6;
                        if raw {
                            jumped = true;
                        } else if jumped {
                            released = true;
                        }
                        raw
                    }
                })
                .collect();
            if seen_jumps.contains(&jump_seq) {
                continue;
            }
            seen_jumps.push(jump_seq.clone());
            // The path with the jump at this shift and no dodge, saved tick by tick.
            let mut path = Vec::with_capacity(horizon + 1);
            let mut path_ticks = Vec::with_capacity(horizon + 1);
            let mut path_ball = Vec::new();
            let mut path_fast: Vec<FastCar> = Vec::new();
            let mut path_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            let mut path_using_exact = false;
            if let Some(mut fast) = fast_init {
                path_pos[0] = fast.state().phys.pos;
                if ball_cache.check_step(scratch, ball_parked, &path_pos, 0, &mut path_using_exact)
                {
                    path.push(*state);
                    path_ticks.push(now_tick);
                    path_fast.reserve(horizon + 1);
                    path_fast.push(fast);
                    let mut fp_ok = true;
                    for step in 1..=horizon {
                        let c = base_ctls[step - 1];
                        if !fast.step_tick(
                            &fast_cfg,
                            world,
                            CarControls {
                                throttle: c.0,
                                steer: c.1,
                                handbrake: c.2,
                                boost: c.3,
                                jump: jump_seq[step - 1],
                                ..CarControls::default()
                            },
                        ) {
                            fp_ok = false;
                            break;
                        }
                        path_pos[step] = fast.state().phys.pos;
                        if !ball_cache.check_step(
                            scratch,
                            ball_parked,
                            &path_pos,
                            step,
                            &mut path_using_exact,
                        ) {
                            fp_ok = false;
                            break;
                        }
                        path.push(*fast.state());
                        path_ticks.push(now_tick + step as u64);
                        path_fast.push(fast);
                    }
                    if !fp_ok {
                        path.clear();
                        path_ticks.clear();
                        path_fast.clear();
                    }
                }
            }
            if path.is_empty() {
                path.push(*state);
                path_ticks.push(now_tick);
                if near_ball {
                    path_ball.reserve(horizon + 1);
                    path_ball.push(*ball);
                    scratch.set_ball_state(*ball);
                }
                seed_car(scratch, *state, now_tick);
                for step in 1..=horizon {
                    let c = base_ctls[step - 1];
                    scratch.set_car_controls(
                        0,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: jump_seq[step - 1],
                            ..CarControls::default()
                        },
                    );
                    scratch.step_tick();
                    path.push(*scratch.get_car_state(0));
                    path_ticks.push(scratch.tick_count());
                    if near_ball {
                        path_ball.push(*scratch.get_ball_state());
                    }
                }
            }
            let path_used_fast = !path_fast.is_empty();
            let end_nd = &path[horizon];
            let mut nd_cost = (end_nd.phys.pos - target_pos).length()
                + 0.1 * (end_nd.phys.vel - target_vel).length();
            if score_first {
                nd_cost += first_err(&path);
            }
            if nd_cost < best_no_dodge {
                best_no_dodge = nd_cost;
            }
            for press_i in press_lo..=press_hi {
                let press = press_i as usize;
                if !path[press - 1].has_jumped {
                    continue;
                }
                // Match `Simulator::release_before_presses`: if jump was held on tick `press - 1`, release it on
                // tick `press - 1` so RocketSim sees a rising edge on tick `press`.
                let held_before = path[press - 1].prev_controls().jump;
                if held_before && !path[press - 2].has_jumped {
                    continue;
                }
                let start_idx = if held_before { press - 2 } else { press - 1 };
                let start_c = path[start_idx];
                let rem_steps = horizon - start_idx;
                states_buf.clear();
                states_buf.extend_from_slice(&path[..=start_idx]);
                let mut fast_ok = false;
                let mut grounded_before_press = false;
                if path_used_fast {
                    let mut fast = path_fast[start_idx];
                    let mut tail_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
                    tail_pos[..=start_idx].copy_from_slice(&path_pos[..=start_idx]);
                    let mut using_exact = path_using_exact;
                    let mut ok = true;
                    if held_before {
                        let c_prev = base_ctls[press - 2];
                        if !fast.step_tick(
                            &fast_cfg,
                            world,
                            CarControls {
                                throttle: c_prev.0,
                                steer: c_prev.1,
                                handbrake: c_prev.2,
                                boost: c_prev.3,
                                jump: false,
                                ..CarControls::default()
                            },
                        ) {
                            ok = false;
                        } else {
                            tail_pos[press - 1] = fast.state().phys.pos;
                            if !ball_cache.check_step(
                                scratch,
                                ball_parked,
                                &tail_pos,
                                press - 1,
                                &mut using_exact,
                            ) {
                                ok = false;
                            } else {
                                states_buf.push(*fast.state());
                            }
                        }
                    }
                    if ok {
                        if fast.state().is_on_ground() {
                            grounded_before_press = true;
                        } else {
                            for (offset, &c) in base_ctls[press - 1..horizon].iter().enumerate() {
                                let step = press + offset;
                                let mut controls = CarControls {
                                    throttle: c.0,
                                    steer: c.1,
                                    handbrake: c.2,
                                    boost: c.3,
                                    ..CarControls::default()
                                };
                                if step == press {
                                    controls.jump = true;
                                    controls.pitch = pitch;
                                    controls.yaw = yaw;
                                }
                                if !fast.step_tick(&fast_cfg, world, controls) {
                                    ok = false;
                                    break;
                                }
                                tail_pos[step] = fast.state().phys.pos;
                                if !ball_cache.check_step(
                                    scratch,
                                    ball_parked,
                                    &tail_pos,
                                    step,
                                    &mut using_exact,
                                ) {
                                    ok = false;
                                    break;
                                }
                                states_buf.push(*fast.state());
                            }
                        }
                    }
                    fast_ok = ok;
                }
                if !fast_ok
                    && (!path_used_fast || !near_ball)
                    && FreeAirCar::can_start(&start_c)
                    && in_free_air_oriented(start_c.phys.pos, start_c.phys.rot_mat, &hitbox_cfg)
                {
                    states_buf.truncate(start_idx + 1);
                    let (b_pos, b_r_sq) = if near_ball {
                        let pb = &path_ball[start_idx];
                        if !ball_can_touch_tight(&start_c, pb, rem_steps, can_boost, true) {
                            (pb.phys.pos, -1.0)
                        } else {
                            (pb.phys.pos, ball_sweep_radius_sq(pb, rem_steps))
                        }
                    } else {
                        (Vec3A::ZERO, -1.0)
                    };
                    if b_r_sq < 0.0 || (start_c.phys.pos - b_pos).length_squared() > b_r_sq {
                        let mut fast = FreeAirCar::new(start_c, hitbox_cfg);
                        let mut ok = true;
                        if held_before {
                            let c_prev = base_ctls[press - 2];
                            fast.step_tick(CarControls {
                                throttle: c_prev.0,
                                steer: c_prev.1,
                                handbrake: c_prev.2,
                                boost: c_prev.3,
                                jump: false,
                                ..CarControls::default()
                            });
                            if !in_free_air_oriented(
                                fast.state.phys.pos,
                                fast.state.phys.rot_mat,
                                &hitbox_cfg,
                            ) || (b_r_sq >= 0.0
                                && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                            {
                                ok = false;
                            } else {
                                states_buf.push(fast.state);
                            }
                        }
                        if ok {
                            for (offset, &c) in base_ctls[press - 1..horizon].iter().enumerate() {
                                let step = press + offset;
                                let mut controls = CarControls {
                                    throttle: c.0,
                                    steer: c.1,
                                    handbrake: c.2,
                                    boost: c.3,
                                    ..CarControls::default()
                                };
                                if step == press {
                                    controls.jump = true;
                                    controls.pitch = pitch;
                                    controls.yaw = yaw;
                                }
                                fast.step_tick(controls);
                                if !in_free_air_oriented(
                                    fast.state.phys.pos,
                                    fast.state.phys.rot_mat,
                                    &hitbox_cfg,
                                ) || (b_r_sq >= 0.0
                                    && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                                {
                                    ok = false;
                                    break;
                                }
                                states_buf.push(fast.state);
                            }
                        }
                        fast_ok = ok;
                    }
                }
                if !fast_ok {
                    if path_used_fast && near_ball {
                        states_buf.clear();
                        states_buf.push(*state);
                        scratch.set_ball_state(*ball);
                        seed_car(scratch, *state, now_tick);
                        for step in 1..=start_idx {
                            let c = base_ctls[step - 1];
                            scratch.set_car_controls(
                                0,
                                CarControls {
                                    throttle: c.0,
                                    steer: c.1,
                                    handbrake: c.2,
                                    boost: c.3,
                                    jump: jump_seq[step - 1],
                                    ..CarControls::default()
                                },
                            );
                            scratch.step_tick();
                            states_buf.push(*scratch.get_car_state(0));
                        }
                    } else {
                        states_buf.truncate(start_idx + 1);
                        if near_ball {
                            scratch.set_ball_state(path_ball[start_idx]);
                        }
                        seed_car(scratch, start_c, path_ticks[start_idx]);
                    }
                    if held_before {
                        let c_prev = base_ctls[press - 2];
                        scratch.set_car_controls(
                            0,
                            CarControls {
                                throttle: c_prev.0,
                                steer: c_prev.1,
                                handbrake: c_prev.2,
                                boost: c_prev.3,
                                jump: false,
                                ..CarControls::default()
                            },
                        );
                        scratch.step_tick();
                        states_buf.push(*scratch.get_car_state(0));
                    }
                    if scratch.get_car_state(0).is_on_ground() {
                        grounded_before_press = true;
                    } else {
                        for (offset, &c) in base_ctls[press - 1..horizon].iter().enumerate() {
                            let step = press + offset;
                            let mut controls = CarControls {
                                throttle: c.0,
                                steer: c.1,
                                handbrake: c.2,
                                boost: c.3,
                                ..CarControls::default()
                            };
                            if step == press {
                                controls.jump = true;
                                controls.pitch = pitch;
                                controls.yaw = yaw;
                            }
                            scratch.set_car_controls(0, controls);
                            scratch.step_tick();
                            states_buf.push(*scratch.get_car_state(0));
                        }
                    }
                }
                if grounded_before_press {
                    continue;
                }
                let end = &states_buf[horizon];
                let mut cost = (end.phys.pos - target_pos).length()
                    + 0.1 * (end.phys.vel - target_vel).length();
                if score_first {
                    cost += first_err(&states_buf);
                }
                if cost.is_finite() && best.is_none_or(|(_, _, c)| cost < c - 1e-4) {
                    best = Some((shift, press as i64, cost));
                }
            }
        }
        if let Some((shift, press, best_cost)) = best
            && best_cost < best_no_dodge - 1.0
        {
            chosen = Some((second_idx, shift, press, best_cost));
            break;
        }
    }
    let (second_idx, shift, mut press, coarse_cost) = chosen?;
    let (last_frame, t_c, target_pos, target_vel, target_ang) = fresh[second_idx];
    let ticks_ac = t_c - t_a;
    let horizon = ticks_ac as usize;
    let base_ctls: Vec<(f32, f32, bool, bool)> = (1..=horizon)
        .map(|step| {
            let c = controls_at(base_shift, t_a + step as i64);
            (c.0, c.1, c.2, c.3)
        })
        .collect();
    let (lo_b, hi_b) = (
        (frame_tick_b - gap_b).max(1),
        frame_tick_b.min(ticks_ac - 1),
    );
    let fit_first_tick = ctx.dodge_first_update_tick
        && (frame_b >= activation_frame || !first_is_chained)
        && lo_b <= hi_b;
    let score_first =
        ctx.fit_on_next_update && (fit_first_tick || (ticks_ab >= 1 && ticks_ab < ticks_ac));
    let first_err = |states: &[CarState]| -> f32 {
        if fit_first_tick {
            let mut best_e = f32::INFINITY;
            for tb in lo_b as usize..=hi_b as usize {
                let st = &states[tb];
                let e = (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length();
                if e < best_e {
                    best_e = e;
                }
            }
            best_e
        } else {
            let st = &states[ticks_ab as usize];
            (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length()
        }
    };
    let mut jump_seq: Vec<bool> = {
        let mut jumped = false;
        let mut released = false;
        (1..=horizon)
            .map(|step| {
                if released {
                    false
                } else {
                    let tau = t_a + step as i64;
                    let j = entries.partition_point(|e| e.1 + shift <= tau);
                    let raw = j > 0 && entries[j - 1].6;
                    if raw {
                        jumped = true;
                    } else if jumped {
                        released = true;
                    }
                    raw
                }
            })
            .collect()
    };
    // Locally refine `(jump_start, hold_ticks, press)` independently of the coarse counter width so
    // an even-step or 1-frame jump pulse does not truncate jump hold force before the flip.
    let mut press_u = press as usize;
    if let Some(first_jump) = (1..press_u).find(|&s| jump_seq[s - 1]) {
        struct HeldFast {
            cars: Vec<FastCar>,
            pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
            using_exact: bool,
        }
        let mut states_buf = Vec::with_capacity(horizon + 1);
        let eval_triple = |scratch: &mut Arena,
                           ball_parked: &mut bool,
                           ball_cache: &mut ExactBallCache,
                           held_car: &[CarState],
                           held_tick: &[u64],
                           held_ball: &[rocketsim::BallState],
                           held_fast: Option<&HeldFast>,
                           j_start: usize,
                           hold_len: usize,
                           press_c: usize,
                           states_buf: &mut Vec<CarState>|
         -> Option<f32> {
            if press_c <= j_start + 1 || press_c > horizon {
                return None;
            }
            let rel_step = (j_start + hold_len).min(press_c - 1);
            if rel_step <= j_start || !held_car[rel_step - 1].has_jumped {
                return None;
            }
            let start_c = held_car[rel_step - 1];
            let rem_steps = horizon + 1 - rel_step;
            let held_used_fast = held_fast.is_some();
            states_buf.clear();
            states_buf.extend_from_slice(&held_car[..rel_step]);
            let mut fast_ok = false;
            if let Some(hf) = held_fast {
                let mut fast = hf.cars[rel_step - 1];
                let mut tail_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
                tail_pos[..rel_step].copy_from_slice(&hf.pos[..rel_step]);
                let mut using_exact = hf.using_exact;
                let mut ok = true;
                for step in rel_step..press_c {
                    let c = base_ctls[step - 1];
                    if !fast.step_tick(
                        &fast_cfg,
                        world,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: false,
                            ..CarControls::default()
                        },
                    ) {
                        ok = false;
                        break;
                    }
                    tail_pos[step] = fast.state().phys.pos;
                    if !ball_cache.check_step(
                        scratch,
                        ball_parked,
                        &tail_pos,
                        step,
                        &mut using_exact,
                    ) {
                        ok = false;
                        break;
                    }
                    states_buf.push(*fast.state());
                }
                if ok {
                    if fast.state().is_on_ground() {
                        return None;
                    }
                    for (offset, &c) in base_ctls[press_c - 1..horizon].iter().enumerate() {
                        let step = press_c + offset;
                        let mut controls = CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            ..CarControls::default()
                        };
                        if step == press_c {
                            controls.jump = true;
                            controls.pitch = pitch;
                            controls.yaw = yaw;
                        }
                        if !fast.step_tick(&fast_cfg, world, controls) {
                            ok = false;
                            break;
                        }
                        tail_pos[step] = fast.state().phys.pos;
                        if !ball_cache.check_step(
                            scratch,
                            ball_parked,
                            &tail_pos,
                            step,
                            &mut using_exact,
                        ) {
                            ok = false;
                            break;
                        }
                        states_buf.push(*fast.state());
                    }
                }
                fast_ok = ok;
            }
            if !fast_ok
                && (!held_used_fast || !near_ball)
                && FreeAirCar::can_start(&start_c)
                && in_free_air_oriented(start_c.phys.pos, start_c.phys.rot_mat, &hitbox_cfg)
            {
                states_buf.truncate(rel_step);
                let (b_pos, b_r_sq) = if near_ball {
                    let hb = &held_ball[rel_step - 1];
                    if !ball_can_touch_tight(&start_c, hb, rem_steps, can_boost, true) {
                        (hb.phys.pos, -1.0)
                    } else {
                        (hb.phys.pos, ball_sweep_radius_sq(hb, rem_steps))
                    }
                } else {
                    (Vec3A::ZERO, -1.0)
                };
                if b_r_sq < 0.0 || (start_c.phys.pos - b_pos).length_squared() > b_r_sq {
                    let mut fast = FreeAirCar::new(start_c, hitbox_cfg);
                    let mut ok = true;
                    for step in rel_step..press_c {
                        let c = base_ctls[step - 1];
                        fast.step_tick(CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: false,
                            ..CarControls::default()
                        });
                        if !in_free_air_oriented(
                            fast.state.phys.pos,
                            fast.state.phys.rot_mat,
                            &hitbox_cfg,
                        ) || (b_r_sq >= 0.0
                            && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                        {
                            ok = false;
                            break;
                        }
                        states_buf.push(fast.state);
                    }
                    if ok {
                        for (offset, &c) in base_ctls[press_c - 1..horizon].iter().enumerate() {
                            let step = press_c + offset;
                            let mut controls = CarControls {
                                throttle: c.0,
                                steer: c.1,
                                handbrake: c.2,
                                boost: c.3,
                                ..CarControls::default()
                            };
                            if step == press_c {
                                controls.jump = true;
                                controls.pitch = pitch;
                                controls.yaw = yaw;
                            }
                            fast.step_tick(controls);
                            if !in_free_air_oriented(
                                fast.state.phys.pos,
                                fast.state.phys.rot_mat,
                                &hitbox_cfg,
                            ) || (b_r_sq >= 0.0
                                && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                            {
                                ok = false;
                                break;
                            }
                            states_buf.push(fast.state);
                        }
                    }
                    fast_ok = ok;
                }
            }
            if !fast_ok {
                if held_used_fast && near_ball {
                    states_buf.clear();
                    states_buf.push(*state);
                    scratch.set_ball_state(*ball);
                    seed_car(scratch, *state, now_tick);
                    for step in 1..rel_step {
                        let c = base_ctls[step - 1];
                        let j = step >= j_start && step < j_start + 24;
                        scratch.set_car_controls(
                            0,
                            CarControls {
                                throttle: c.0,
                                steer: c.1,
                                handbrake: c.2,
                                boost: c.3,
                                jump: j,
                                ..CarControls::default()
                            },
                        );
                        scratch.step_tick();
                        states_buf.push(*scratch.get_car_state(0));
                    }
                } else {
                    states_buf.truncate(rel_step);
                    if near_ball {
                        scratch.set_ball_state(held_ball[rel_step - 1]);
                    }
                    seed_car(scratch, start_c, held_tick[rel_step - 1]);
                }
                for step in rel_step..press_c {
                    let c = base_ctls[step - 1];
                    scratch.set_car_controls(
                        0,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: false,
                            ..CarControls::default()
                        },
                    );
                    scratch.step_tick();
                    states_buf.push(*scratch.get_car_state(0));
                }
                if scratch.get_car_state(0).is_on_ground() {
                    return None;
                }
                for (offset, &c) in base_ctls[press_c - 1..horizon].iter().enumerate() {
                    let step = press_c + offset;
                    let mut controls = CarControls {
                        throttle: c.0,
                        steer: c.1,
                        handbrake: c.2,
                        boost: c.3,
                        ..CarControls::default()
                    };
                    if step == press_c {
                        controls.jump = true;
                        controls.pitch = pitch;
                        controls.yaw = yaw;
                    }
                    scratch.set_car_controls(0, controls);
                    scratch.step_tick();
                    states_buf.push(*scratch.get_car_state(0));
                }
            }
            let end = &states_buf[horizon];
            let mut cost =
                (end.phys.pos - target_pos).length() + 0.1 * (end.phys.vel - target_vel).length();
            if score_first {
                cost += first_err(states_buf);
            }
            cost.is_finite().then_some(cost)
        };
        type HeldPath = (
            Vec<CarState>,
            Vec<u64>,
            Vec<rocketsim::BallState>,
            Option<HeldFast>,
        );
        let build_held = |scratch: &mut Arena,
                          ball_parked: &mut bool,
                          ball_cache: &mut ExactBallCache,
                          j_start: usize|
         -> Option<HeldPath> {
            if j_start == 1 && state.prev_controls().jump {
                return None;
            }
            let mut h_car = Vec::with_capacity(horizon + 1);
            let mut h_tick = Vec::with_capacity(horizon + 1);
            let mut h_ball = Vec::new();
            if let Some(mut fast) = fast_init {
                let mut h_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
                let mut h_using_exact = false;
                h_pos[0] = fast.state().phys.pos;
                if ball_cache.check_step(scratch, ball_parked, &h_pos, 0, &mut h_using_exact) {
                    let mut h_fast = Vec::with_capacity(horizon + 1);
                    h_car.push(*state);
                    h_tick.push(now_tick);
                    h_fast.push(fast);
                    let mut fp_ok = true;
                    for (idx, &c) in base_ctls.iter().enumerate() {
                        let step = idx + 1;
                        if step == j_start
                            && (!fast.state().is_on_ground() || fast.state().has_jumped)
                        {
                            return None;
                        }
                        let j = step >= j_start && step < j_start + 24;
                        if !fast.step_tick(
                            &fast_cfg,
                            world,
                            CarControls {
                                throttle: c.0,
                                steer: c.1,
                                handbrake: c.2,
                                boost: c.3,
                                jump: j,
                                ..CarControls::default()
                            },
                        ) {
                            fp_ok = false;
                            break;
                        }
                        h_pos[step] = fast.state().phys.pos;
                        if !ball_cache.check_step(
                            scratch,
                            ball_parked,
                            &h_pos,
                            step,
                            &mut h_using_exact,
                        ) {
                            fp_ok = false;
                            break;
                        }
                        if step == j_start && !fast.state().is_jumping {
                            return None;
                        }
                        h_car.push(*fast.state());
                        h_tick.push(now_tick + step as u64);
                        h_fast.push(fast);
                    }
                    if fp_ok {
                        return Some((
                            h_car,
                            h_tick,
                            h_ball,
                            Some(HeldFast {
                                cars: h_fast,
                                pos: h_pos,
                                using_exact: h_using_exact,
                            }),
                        ));
                    }
                    h_car.clear();
                    h_tick.clear();
                }
            }
            if near_ball {
                h_ball.reserve(horizon + 1);
                scratch.set_ball_state(*ball);
                h_ball.push(*ball);
            }
            seed_car(scratch, *state, now_tick);
            h_car.push(*state);
            h_tick.push(now_tick);
            for (idx, &c) in base_ctls.iter().enumerate() {
                let step = idx + 1;
                if step == j_start {
                    let cur = scratch.get_car_state(0);
                    if !cur.is_on_ground() || cur.has_jumped {
                        return None;
                    }
                }
                let j = step >= j_start && step < j_start + 24;
                scratch.set_car_controls(
                    0,
                    CarControls {
                        throttle: c.0,
                        steer: c.1,
                        handbrake: c.2,
                        boost: c.3,
                        jump: j,
                        ..CarControls::default()
                    },
                );
                scratch.step_tick();
                let next = *scratch.get_car_state(0);
                if step == j_start && !next.is_jumping {
                    return None;
                }
                h_car.push(next);
                h_tick.push(scratch.tick_count());
                if near_ball {
                    h_ball.push(*scratch.get_ball_state());
                }
            }
            Some((h_car, h_tick, h_ball, None))
        };
        let mut ref_best: Option<(usize, usize, usize, f32)> = None;
        let js_lo = first_jump.saturating_sub(1).max(1);
        let js_hi = (first_jump + 1).min(press_u.saturating_sub(2).max(1));
        for j_start in js_lo..=js_hi {
            if press_u <= j_start + 1 {
                continue;
            }
            let Some((h_car, h_tick, h_ball, h_fast)) =
                build_held(scratch, ball_parked, &mut ball_cache, j_start)
            else {
                continue;
            };
            let max_h = (press_u - 1 - j_start).min(24);
            let min_h = max_h.min(3);
            for hold_len in min_h..=max_h {
                if let Some(cost) = eval_triple(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &h_car,
                    &h_tick,
                    &h_ball,
                    h_fast.as_ref(),
                    j_start,
                    hold_len,
                    press_u,
                    &mut states_buf,
                ) {
                    let thresh = ref_best.map_or(coarse_cost - 0.5, |(_, _, _, c)| c - 1e-4);
                    if cost < thresh {
                        ref_best = Some((j_start, hold_len, press_u, cost));
                    }
                }
            }
        }
        if let Some((jb, hb, pb, _)) = ref_best
            && let Some((h_car, h_tick, h_ball, h_fast)) =
                build_held(scratch, ball_parked, &mut ball_cache, jb)
        {
            let p_lo = pb.saturating_sub(1).max(jb + 2);
            let p_hi = (pb + 1).min(horizon);
            for pc in p_lo..=p_hi {
                let h_eff = hb.min(pc - 1 - jb).max(1);
                if let Some(cost) = eval_triple(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &h_car,
                    &h_tick,
                    &h_ball,
                    h_fast.as_ref(),
                    jb,
                    h_eff,
                    pc,
                    &mut states_buf,
                ) && ref_best.is_none_or(|(_, _, _, c)| cost < c - 1e-4)
                {
                    ref_best = Some((jb, h_eff, pc, cost));
                }
            }
            if let Some((jb2, hb2, pb2, _)) = ref_best
                && pb2 != pb
            {
                let max_h = (pb2 - 1 - jb2).min(24);
                let h_lo = hb2.saturating_sub(3).max(max_h.min(3));
                let h_hi = (hb2 + 3).min(max_h);
                for hl in h_lo..=h_hi {
                    if let Some(cost) = eval_triple(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        &h_car,
                        &h_tick,
                        &h_ball,
                        h_fast.as_ref(),
                        jb2,
                        hl,
                        pb2,
                        &mut states_buf,
                    ) && ref_best.is_none_or(|(_, _, _, c)| cost < c - 1e-4)
                    {
                        ref_best = Some((jb2, hl, pb2, cost));
                    }
                }
            }
        }
        if let Some((jb, hb, pb, _)) = ref_best {
            press_u = pb;
            press = pb as i64;
            for (idx, j) in jump_seq.iter_mut().enumerate() {
                let step = idx + 1;
                *j = step >= jb && step < jb + hb && step + 1 < press_u;
            }
        }
    }
    // Simulate the cancel-independent prefix `1..=press_u` once, then step only `press_u + 1..=horizon`
    // inside `refine_cancel` (using `FastPlaneCar` / `FastMeshCar` / `FreeAirCar` whenever clear).
    #[derive(Clone, Copy)]
    struct PostPressFast {
        car: FastCar,
        pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
        using_exact: bool,
    }
    let mut pre_states: Vec<CarState> = Vec::with_capacity(press_u + 1);
    let mut post_press_fast: Option<PostPressFast> = None;
    if let Some(mut fast) = fast_init {
        let mut prefix_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        let mut prefix_using_exact = false;
        prefix_pos[0] = fast.state().phys.pos;
        if ball_cache.check_step(
            scratch,
            ball_parked,
            &prefix_pos,
            0,
            &mut prefix_using_exact,
        ) {
            pre_states.push(*state);
            let mut fp_ok = true;
            for (idx, &c) in base_ctls.iter().take(press_u).enumerate() {
                let step_tick = idx + 1;
                let mut controls = CarControls {
                    throttle: c.0,
                    steer: c.1,
                    handbrake: c.2,
                    boost: c.3,
                    jump: if step_tick + 1 == press_u {
                        false
                    } else {
                        jump_seq[idx]
                    },
                    ..CarControls::default()
                };
                if step_tick == press_u {
                    controls.jump = true;
                    controls.pitch = pitch;
                    controls.yaw = yaw;
                }
                if !fast.step_tick(&fast_cfg, world, controls) {
                    fp_ok = false;
                    break;
                }
                prefix_pos[step_tick] = fast.state().phys.pos;
                if !ball_cache.check_step(
                    scratch,
                    ball_parked,
                    &prefix_pos,
                    step_tick,
                    &mut prefix_using_exact,
                ) {
                    fp_ok = false;
                    break;
                }
                pre_states.push(*fast.state());
            }
            if fp_ok {
                post_press_fast = Some(PostPressFast {
                    car: fast,
                    pos: prefix_pos,
                    using_exact: prefix_using_exact,
                });
            } else {
                pre_states.clear();
            }
        }
    }
    let post_press_ball = if post_press_fast.is_some() {
        None
    } else {
        pre_states.push(*state);
        if near_ball {
            scratch.set_ball_state(*ball);
        }
        seed_car(scratch, *state, now_tick);
        for (idx, &c) in base_ctls.iter().take(press_u).enumerate() {
            let step_tick = idx + 1;
            let mut controls = CarControls {
                throttle: c.0,
                steer: c.1,
                handbrake: c.2,
                boost: c.3,
                jump: if step_tick + 1 == press_u {
                    false
                } else {
                    jump_seq[idx]
                },
                ..CarControls::default()
            };
            if step_tick == press_u {
                controls.jump = true;
                controls.pitch = pitch;
                controls.yaw = yaw;
            }
            scratch.set_car_controls(0, controls);
            scratch.step_tick();
            pre_states.push(*scratch.get_car_state(0));
        }
        near_ball.then(|| *scratch.get_ball_state())
    };
    let post_press_car = pre_states[press_u];
    let tail_steps = horizon.saturating_sub(press_u);
    let tail_can_fast = post_press_fast.is_none()
        && tail_steps > 0
        && FreeAirCar::can_start(&post_press_car)
        && in_free_air_oriented(
            post_press_car.phys.pos,
            post_press_car.phys.rot_mat,
            &hitbox_cfg,
        );
    let (tail_ball_pos, tail_ball_r_sq) = if let Some(pb) = post_press_ball.as_ref() {
        if !ball_can_touch_tight(&post_press_car, pb, tail_steps, can_boost, false) {
            (pb.phys.pos, -1.0)
        } else {
            (pb.phys.pos, ball_sweep_radius_sq(pb, tail_steps))
        }
    } else {
        (Vec3A::ZERO, -1.0)
    };
    let tail_start_clear = tail_can_fast
        && (tail_ball_r_sq < 0.0
            || (post_press_car.phys.pos - tail_ball_pos).length_squared() > tail_ball_r_sq);

    let run_tail = |scratch: &mut Arena,
                    ball_parked: &mut bool,
                    ball_cache: &mut ExactBallCache,
                    cancel: f32,
                    mut out: Option<&mut Vec<CarState>>|
     -> CarState {
        if let Some(buf) = out.as_deref_mut() {
            buf.clear();
            buf.extend_from_slice(&pre_states);
        }
        if tail_steps == 0 {
            return post_press_car;
        }
        if let Some(pp) = post_press_fast {
            let mut fast = pp.car;
            let mut tail_pos = pp.pos;
            let mut using_exact = pp.using_exact;
            let mut ok = true;
            for (off, &c) in base_ctls[press_u..horizon].iter().enumerate() {
                let sign = fast.state().flip_rel_torque.y.signum();
                let controls = CarControls {
                    throttle: c.0,
                    steer: c.1,
                    handbrake: c.2,
                    boost: c.3,
                    pitch: cancel * sign,
                    ..CarControls::default()
                };
                if !fast.step_tick(&fast_cfg, world, controls) {
                    ok = false;
                    break;
                }
                let step = press_u + off + 1;
                tail_pos[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &tail_pos, step, &mut using_exact) {
                    ok = false;
                    break;
                }
                if let Some(buf) = out.as_deref_mut() {
                    buf.push(*fast.state());
                }
            }
            if ok {
                return fast.into_state();
            }
        }
        if tail_start_clear {
            let mut fast = FreeAirCar::new(post_press_car, hitbox_cfg);
            let mut ok = true;
            for &c in &base_ctls[press_u..horizon] {
                let sign = fast.state.flip_rel_torque.y.signum();
                let controls = CarControls {
                    throttle: c.0,
                    steer: c.1,
                    handbrake: c.2,
                    boost: c.3,
                    pitch: cancel * sign,
                    ..CarControls::default()
                };
                fast.step_tick(controls);
                if !in_free_air_oriented(fast.state.phys.pos, fast.state.phys.rot_mat, &hitbox_cfg)
                    || (tail_ball_r_sq >= 0.0
                        && (fast.state.phys.pos - tail_ball_pos).length_squared() <= tail_ball_r_sq)
                {
                    ok = false;
                    break;
                }
                if let Some(buf) = out.as_deref_mut() {
                    buf.push(fast.state);
                }
            }
            if ok {
                return fast.state;
            }
        }
        // Fallback: replay full `1..=horizon` continuously so Bullet wheel contacts/manifolds across
        // `press_u` (wavedashes/wall-flips/ball touches) match continuous simulation bit-for-bit.
        if let Some(buf) = out.as_deref_mut() {
            buf.clear();
            buf.push(*state);
        }
        if near_ball {
            scratch.set_ball_state(*ball);
        }
        seed_car(scratch, *state, now_tick);
        for (idx, &c) in base_ctls.iter().enumerate() {
            let step_tick = idx + 1;
            let mut controls = CarControls {
                throttle: c.0,
                steer: c.1,
                handbrake: c.2,
                boost: c.3,
                jump: if step_tick + 1 == press_u {
                    false
                } else {
                    jump_seq[idx]
                },
                ..CarControls::default()
            };
            if step_tick == press_u {
                controls.jump = true;
                controls.pitch = pitch;
                controls.yaw = yaw;
            } else if step_tick > press_u {
                controls.jump = false;
                let sign = scratch.get_car_state(0).flip_rel_torque.y.signum();
                controls.pitch = cancel * sign;
            }
            scratch.set_car_controls(0, controls);
            scratch.step_tick();
            if let Some(buf) = out.as_deref_mut() {
                buf.push(*scratch.get_car_state(0));
            }
        }
        *scratch.get_car_state(0)
    };
    // The pitch cancel from the angular velocity at the chosen target update.
    let cancel = if tail_steps == 0 {
        let mut ang = post_press_car.phys.ang_vel;
        let speed = ang.length();
        if speed > 5.5 {
            ang *= 5.5 / speed;
        }
        if (ang - target_ang).length().is_finite() {
            0.0
        } else {
            return None;
        }
    } else {
        refine_cancel(|cancel| {
            let mut end = run_tail(scratch, ball_parked, &mut ball_cache, cancel, None);
            let speed = end.phys.ang_vel.length();
            if speed > 5.5 {
                end.phys.ang_vel *= 5.5 / speed;
            }
            (end.phys.ang_vel - target_ang).length()
        })?
    };
    // The first update after the activation has no chained tick: its tick is the one within 0-4 ticks before
    // its frame at which the fitted path reproduces it (position and velocity).
    let mut ticks_ab_eff = ticks_ab;
    let mut first_update = None;
    if ctx.dodge_first_update_tick && frame_b >= activation_frame && lo_b <= hi_b {
        let states_storage;
        let states: &[CarState] = if hi_b as usize <= press_u {
            &pre_states
        } else {
            let mut buf = Vec::with_capacity(horizon + 1);
            run_tail(
                scratch,
                ball_parked,
                &mut ball_cache,
                cancel,
                Some(&mut buf),
            );
            states_storage = buf;
            &states_storage
        };
        let mut best_tick: Option<(i64, f32)> = None;
        for tb in lo_b..=hi_b {
            let st = &states[tb as usize];
            let error = (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length();
            if best_tick.is_none_or(|(_, e)| error < e - 1e-4) {
                best_tick = Some((tb, error));
            }
        }
        if let Some((tb, _)) = best_tick {
            ticks_ab_eff = tb;
            first_update = Some((frame_b, (frame_tick_b - tb).max(0) as u64));
        }
    }
    // If the jump itself does not begin in this interval (`1..=ticks_ab_eff`), do not emit a jump-less
    // schedule that blocks `plan_early_presses` or plans a dodge from a stale state; let `frame_b` fit it.
    let first_limit = (press - 1).min(ticks_ab_eff);
    if first_limit < 1 || !(1..=first_limit).any(|step| jump_seq[step as usize - 1]) {
        return None;
    }
    // If the dodge fires past `frame_b` and either took >2 updates to appear or spans an unchained update at
    // or after `activation_frame`, emit only the jump schedule here so `frame_b` fits the dodge from its
    // fresh post-takeoff state (and avoids double-firing past an unchained dodge update).
    let has_unchained_between = unchained_after_act.iter().any(|&g| g < last_frame);
    let plan_dodge = press <= ticks_ab_eff || (second_idx == 1 && !has_unchained_between);
    let last_held = (1..press_u.saturating_sub(1))
        .rev()
        .find(|&s| jump_seq[s - 1])
        .map(|s| s as i64);
    let until = if press <= ticks_ab_eff {
        press - 1
    } else {
        ticks_ab_eff
    };
    let mut entries_out = Vec::new();
    let mut previous = None;
    for step in 1..=until {
        let base = base_ctls[step as usize - 1];
        let j = step != press - 1 && jump_seq[step as usize - 1];
        let c = (base.0, base.1, base.2, base.3, j);
        if previous != Some(c) {
            entries_out.push((now_tick + step as u64, c.0, c.1, c.2, c.3, Some(c.4)));
            previous = Some(c);
        }
    }
    // If the fitted jump hold continues past `t_b` into a planned dodge, record the release tick
    // (`> end_tick`, `<= press - 1`) as a trailing entry so `plan_ground` transfers it onto
    // `PendingDodge::hold_until` (preserving `resimulate` format parity).
    if let Some(lh) = last_held
        && plan_dodge
        && press > ticks_ab_eff
        && lh > ticks_ab_eff
    {
        let rel_step = (lh + 1).min(press - 1);
        let base = base_ctls[rel_step as usize - 1];
        entries_out.push((
            now_tick + rel_step as u64,
            base.0,
            base.1,
            base.2,
            base.3,
            Some(false),
        ));
    }
    let dodge = if plan_dodge {
        Some(DodgePlan {
            activation_frame,
            start_offset: press as u64,
            duration: if press <= ticks_ab_eff {
                ticks_ab_eff as u64
            } else {
                ticks_ac as u64
            },
            pitch,
            yaw,
            cancel,
            first_update: None,
            hold_offset: None,
        })
    } else {
        None
    };
    Some(GroundFlip {
        schedule: GroundSchedule {
            end_tick: now_tick + ticks_ab_eff as u64,
            entries: entries_out,
            shift: None,
            jump_only: wide.is_some(),
        },
        first_update,
        dodge,
    })
}
