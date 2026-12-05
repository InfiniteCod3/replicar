//! When a jump started.

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, CarControls};

use super::ground_timing::{
    ExactBallCache, FastCar, MAX_FAST_BALL_STEPS, is_soccar_fast_arena, soccar_world_for,
};
use super::{
    FitContext, GroundSchedule, network_controls, prepare_ball_mode, same_car, seed_car, vec3,
};
use crate::decode::NetworkCar;
use crate::fast_air::{
    FreeAirCar, ball_can_touch_any_surface, ball_can_touch_tight, ball_sweep_radius_sq,
    in_free_air_oriented, quantize_axis_byte,
};
use crate::fast_plane::FastPlaneConfig;
use crate::infer::FitQuery;

/// Shifts, in ticks later than the midpoint rule, tried for the jump counter's switches.
pub(super) const SHIFTS: std::ops::RangeInclusive<i64> = -8..=16;

/// Control shift (`Inference::control_shift`) from which a leading car's fits also read the earlier frames
/// whose changes a shift moves into the span, before the three they always read.
pub(super) const WIDE_MIN_SHIFT: i64 = 6;

/// The jump counter turns odd in the frame after the press, and each frame's state is 0-4 ticks older than its
/// time; the fitted start is 0-3 ticks after the midpoint rule in two thirds of the events and up to 12 later
/// in the rest. For a car on a surface with an update at `index` and a jump counter that turns odd (or rises by
/// an even step) no later than the frame of the update fitted to, one shift of the counter's switches (press and
/// release together) is chosen by simulating the span to that update (position error plus 0.1 x velocity
/// error); the interval to the next update is driven with it. A client's replay shows another car's counter in
/// the frame of the update with the takeoff or later, so a counter already odd at `index` is fitted too while
/// the simulated car has not jumped. The other controls stay on the midpoint rule, or those of the frame whose
/// counter switches move with it (a press of the jump with throttle, steer or handbrake, as bots do), whichever
/// fits better; on the rule, the schedule sets the jump only (`GroundSchedule::jump_only`). Refused without
/// chained update ticks for both later updates, for spans over 30 ticks, a withheld or inactive frame, or a
/// change of the double-jump, dodge or flip counter. The ball is simulated from its state at this update's
/// tick; other cars are not. With `later_action` a change of those counters after the update fitted to does not
/// refuse the fit (not for a car with a dodge already planned, whose press the schedule's jump would hold over).
pub(in crate::infer) fn fit_jump_timing(
    ctx: FitContext,
    query: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    later_action: bool,
    car_shift: Option<i64>,
) -> Option<GroundSchedule> {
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
    let others = |c: &NetworkCar| {
        [
            c.inputs.double_jump_active_raw.as_ref().map(|v| v.value),
            c.inputs.dodge_active_raw.as_ref().map(|v| v.value),
            c.inputs.flip_car_active_raw.as_ref().map(|v| v.value),
        ]
    };
    let a_others = others(car);
    let jump_odd = |c: &NetworkCar| {
        c.inputs
            .jump_active_raw
            .as_ref()
            .is_some_and(|v| v.value % 2 == 1)
    };
    if a_others.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let t_a = ctx.timeline(index) - ticks_before as i64;
    // A counter already odd at this update: a client's replay can show it in the frame of an update that still
    // has the car on the ground (and for a leading car, up to `max_shift` ticks earlier). Fitted when the
    // simulated car has not jumped and the counter turned odd recently enough to reach this span.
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
    let mut found: Vec<(usize, i64, Vec3A, Vec3A)> = Vec::new();
    for g in index + 1..frames.len() {
        if ctx.timeline(g) - t_a > 60 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            return None;
        }
        let other = frames[g].cars.iter().find(&same_car)?;
        if others(other) != a_others {
            // A dodge or double jump after the update fitted to (a jump then a flip inside two updates) is
            // outside the fitted span.
            if later_action && ctx.fit_on_next_update && !found.is_empty() {
                break;
            }
            return None;
        }
        let at = |f: FrameIndex| f.get() == g;
        let b = &other.body;
        let (Some(p), Some(v)) = (
            b.position.as_ref().filter(|x| at(x.frame)),
            b.linear_velocity.as_ref().filter(|x| at(x.frame)),
        ) else {
            continue;
        };
        let Some(&before) = ticks.cars.get(&(car.life, FrameIndex(g as u32))) else {
            continue;
        };
        found.push((
            g,
            ctx.timeline(g) - i64::from(before),
            vec3(p.value),
            vec3(v.value),
        ));
        if found.len() == 2 {
            break;
        }
    }
    let first = *found.first()?;
    let (_, t_b, pos_b, vel_b) = first;
    let (last_frame, t_c, target_pos, target_vel) = if ctx.fit_on_next_update {
        first
    } else {
        *found.get(1)?
    };
    let (ticks_ab, ticks_ac) = (t_b - t_a, t_c - t_a);
    if ticks_ab < 1 || (ticks_ac <= ticks_ab && !ctx.fit_on_next_update) || ticks_ac > 30 {
        return None;
    }
    // Optional post-takeoff update for independent jump-hold duration refinement when `t_b` lands
    // only a few ticks after takeoff (before jump release becomes observable).
    let second_hold = ctx
        .fit_on_next_update
        .then(|| found.get(1).copied())
        .flatten()
        .filter(|&(_, t2, _, _)| t2 > t_b && t2 - t_a <= 36);
    let entries_last_frame = second_hold.map_or(last_frame, |(f2, _, _, _)| f2);
    let entries = control_entries_wide(
        ctx,
        index,
        entries_last_frame,
        car,
        true,
        wide.map(|_| (t_a, max_shift)),
    );
    // The counter must turn odd after a (or, for a leading car, early enough to shift into the span)
    // and no later than the frame of the update fitted to.
    let latest = (t_c + 4).max(ctx.timeline(last_frame));
    let has_jump = if wide.is_some() {
        !state.has_jumped
            && !state.is_jumping
            && entries
                .iter()
                .any(|e| e.6 && e.1 + max_shift > t_a && e.0 <= latest)
    } else {
        entries
            .iter()
            .any(|e| e.6 && e.0 > t_a - 4 && e.0 <= latest)
    };
    if !has_jump {
        return None;
    }
    let own = network_controls(car);
    let own_entry = (own.throttle, own.steer, own.handbrake, own.boost);
    let refine_horizon = second_hold.map_or(ticks_ac, |(_, t2, _, _)| t2 - t_a) as usize;
    let can_boost = state.is_boosting || own.boost || entries.iter().any(|e| e.5);
    let near_ball = ball_can_touch_any_surface(state, ball, refine_horizon, can_boost, true);
    prepare_ball_mode(scratch, ball_parked, near_ball.then_some(*ball));
    let hitbox_cfg = query.hitbox.config();
    let fast_cfg = FastPlaneConfig::for_config(hitbox_cfg);
    let soccar_fast = is_soccar_fast_arena(scratch);
    let world = soccar_world_for(scratch);
    let mut ball_cache = ExactBallCache::new(
        scratch,
        state,
        *ball,
        refine_horizon,
        near_ball,
        can_boost,
        true,
    );
    let fast_init = FastCar::init(state, &fast_cfg, soccar_fast, world);
    let mut costs: Vec<((i64, bool), f32)> = Vec::new();
    let no_jump_cost = wide.map(|_| {
        let fast_end = fast_init.and_then(|mut fast| {
            let mut pos_buf = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            let mut using_exact = false;
            pos_buf[0] = fast.state().phys.pos;
            if !ball_cache.check_step(scratch, ball_parked, &pos_buf, 0, &mut using_exact) {
                return None;
            }
            for step in 1..=ticks_ac as usize {
                let c = controls_with(
                    &entries,
                    own_entry,
                    base_shift,
                    base_shift,
                    t_a + step as i64,
                    false,
                );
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
                    return None;
                }
                pos_buf[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &pos_buf, step, &mut using_exact) {
                    return None;
                }
            }
            Some(fast.into_state())
        });
        let end = if let Some(st) = fast_end {
            st
        } else {
            if near_ball {
                scratch.set_ball_state(*ball);
            }
            seed_car(scratch, *state, now_tick);
            for tau in t_a + 1..=t_c {
                let c = controls_with(&entries, own_entry, base_shift, base_shift, tau, false);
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
            }
            *scratch.get_car_state(0)
        };
        (end.phys.pos - target_pos).length() + 0.1 * (end.phys.vel - target_vel).length()
    });
    let mut shift_order: Vec<i64> = (min_shift..=max_shift).collect();
    if let Some(s) = wide {
        shift_order.sort_by_key(|&x| ((x - s).abs(), x));
    }
    const MAX_JT: usize = 30;
    let n_ticks = ticks_ac as usize;
    let mut seen_tapes: Vec<(u64, bool, [u32; MAX_JT], Option<f32>)> = Vec::with_capacity(24);
    let mut key_buf = [0u32; MAX_JT];
    for (shift, together) in shift_order
        .into_iter()
        .flat_map(|s| [(s, false), (s, true)])
    {
        let moved = |tau: i64| controls_with(&entries, own_entry, base_shift, shift, tau, together);
        // Moving the other controls changes nothing in the span: the same simulation as without.
        if together
            && (t_a + 1..=t_c).all(|tau| {
                moved(tau) == controls_with(&entries, own_entry, base_shift, shift, tau, false)
            })
        {
            continue;
        }
        let init_prev_jump = moved(t_a).4;
        let mut h = 0xcbf29ce484222325u64 ^ u64::from(init_prev_jump);
        for (k, slot) in key_buf.iter_mut().take(n_ticks).enumerate() {
            let c = moved(t_a + 1 + k as i64);
            let v = u32::from(quantize_axis_byte(c.0))
                | (u32::from(quantize_axis_byte(c.1)) << 8)
                | (u32::from(c.2) << 16)
                | (u32::from(c.3) << 17)
                | (u32::from(c.4) << 18);
            *slot = v;
            h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
        }
        if let Some(&(_, _, _, cached)) = seen_tapes.iter().find(|(sh, spj, sk, _)| {
            *sh == h && *spj == init_prev_jump && sk[..n_ticks] == key_buf[..n_ticks]
        }) {
            if let Some(cost) = cached {
                costs.push(((shift, together), cost));
            }
            continue;
        }
        let fast_res: Option<Option<rocketsim::CarState>> = fast_init.and_then(|mut fast| {
            let mut pos_buf = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            let mut using_exact = false;
            pos_buf[0] = fast.state().phys.pos;
            if !ball_cache.check_step(scratch, ball_parked, &pos_buf, 0, &mut using_exact) {
                return None;
            }
            let mut previous_jump = init_prev_jump;
            for step in 1..=n_ticks {
                let c = moved(t_a + step as i64);
                if c.4 && !previous_jump && !fast.state().is_on_ground() {
                    return Some(None);
                }
                previous_jump = c.4;
                if !fast.step_tick(
                    &fast_cfg,
                    world,
                    CarControls {
                        throttle: c.0,
                        steer: c.1,
                        handbrake: c.2,
                        boost: c.3,
                        jump: c.4,
                        ..CarControls::default()
                    },
                ) {
                    return None;
                }
                pos_buf[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &pos_buf, step, &mut using_exact) {
                    return None;
                }
            }
            Some(Some(fast.into_state()))
        });
        let end = match fast_res {
            Some(None) => {
                seen_tapes.push((h, init_prev_jump, key_buf, None));
                continue;
            }
            Some(Some(st)) => st,
            None => {
                if near_ball {
                    scratch.set_ball_state(*ball);
                }
                seed_car(scratch, *state, now_tick);
                // A press with the car off the ground would be a dodge or double jump, not this jump's takeoff.
                let mut previous_jump = init_prev_jump;
                let mut airborne_press = false;
                for tau in t_a + 1..=t_c {
                    let c = moved(tau);
                    if c.4 && !previous_jump && !scratch.get_car_state(0).is_on_ground() {
                        airborne_press = true;
                        break;
                    }
                    previous_jump = c.4;
                    scratch.set_car_controls(
                        0,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: c.4,
                            ..CarControls::default()
                        },
                    );
                    scratch.step_tick();
                }
                if airborne_press {
                    seen_tapes.push((h, init_prev_jump, key_buf, None));
                    continue;
                }
                *scratch.get_car_state(0)
            }
        };
        let cost =
            (end.phys.pos - target_pos).length() + 0.1 * (end.phys.vel - target_vel).length();
        seen_tapes.push((h, init_prev_jump, key_buf, Some(cost)));
        costs.push(((shift, together), cost));
    }
    // The midpoint rule (shift 0, the other controls on the rule) unless another choice is strictly better; for
    // leading cars, prefer closest to `car_shift` on ties and refuse if staying on the ground without jumping
    // is at least as good.
    let mut best = if wide.is_some() {
        (0..costs.len()).min_by(|&i, &j| costs[i].1.total_cmp(&costs[j].1))?
    } else {
        costs
            .iter()
            .position(|(key, _)| *key == (0, false))
            .or_else(|| (0..costs.len()).min_by(|&i, &j| costs[i].1.total_cmp(&costs[j].1)))?
    };
    for (i, (_, cost)) in costs.iter().enumerate() {
        if *cost < costs[best].1 - 1e-4 {
            best = i;
        }
    }
    if let Some(nj) = no_jump_cost
        && costs[best].1 >= nj - 1e-4
    {
        return None;
    }
    let (shift, together) = costs[best].0;
    // Refine `(jump_start, hold_ticks)` independently of the coarse counter pulse width, scoring
    // against `t_b` (and `second_hold` when available so holds continuing past `t_b` are observable).
    let ab_u = ticks_ab as usize;
    let ac_u = ticks_ac as usize;
    let coarse_ctls: Vec<(f32, f32, bool, bool, bool)> = (1..=refine_horizon)
        .map(|step| {
            controls_with(
                &entries,
                own_entry,
                base_shift,
                shift,
                t_a + step as i64,
                together,
            )
        })
        .collect();
    let mut jump_out: Vec<bool> = coarse_ctls.iter().take(ab_u).map(|c| c.4).collect();
    if let Some(first_jump) =
        (1..=ab_u).find(|&s| coarse_ctls[s - 1].4 && (s > 1 || !state.prev_controls().jump))
    {
        let err_at = |st: &rocketsim::CarState, pos: Vec3A, vel: Vec3A| -> f32 {
            (st.phys.pos - pos).length() + 0.1 * (st.phys.vel - vel).length()
        };
        // Evaluate the coarse jump sequence over `1..=refine_horizon` (single ground-jump hold,
        // no second airborne press past release).
        let (tp_end, tv_end) =
            second_hold.map_or((target_pos, target_vel), |(_, _, p2, v2)| (p2, v2));
        let coarse_fast = fast_init.and_then(|mut fast| {
            let mut pos_buf = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            let mut using_exact = false;
            pos_buf[0] = fast.state().phys.pos;
            if !ball_cache.check_step(scratch, ball_parked, &pos_buf, 0, &mut using_exact) {
                return None;
            }
            let mut c_jumped = false;
            let mut c_released = false;
            let mut err_b = f32::INFINITY;
            let mut err_end = f32::INFINITY;
            for (idx, c) in coarse_ctls.iter().enumerate() {
                let step = idx + 1;
                let j = if c_released {
                    false
                } else if c.4 {
                    c_jumped = true;
                    true
                } else {
                    if c_jumped {
                        c_released = true;
                    }
                    false
                };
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
                    return None;
                }
                pos_buf[step] = fast.state().phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &pos_buf, step, &mut using_exact) {
                    return None;
                }
                if step == ab_u {
                    err_b = err_at(fast.state(), pos_b, vel_b);
                }
                if step == refine_horizon {
                    err_end = err_at(fast.state(), tp_end, tv_end);
                }
            }
            Some((err_b, err_end))
        });
        let (coarse_err_b, coarse_err_end) = if let Some(pair) = coarse_fast {
            pair
        } else {
            if near_ball {
                scratch.set_ball_state(*ball);
            }
            seed_car(scratch, *state, now_tick);
            let mut c_jumped = false;
            let mut c_released = false;
            let mut err_b = f32::INFINITY;
            let mut err_end = f32::INFINITY;
            for (idx, c) in coarse_ctls.iter().enumerate() {
                let step = idx + 1;
                let j = if c_released {
                    false
                } else if c.4 {
                    c_jumped = true;
                    true
                } else {
                    if c_jumped {
                        c_released = true;
                    }
                    false
                };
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
                if step == ab_u {
                    err_b = err_at(scratch.get_car_state(0), pos_b, vel_b);
                }
                if step == refine_horizon {
                    err_end = err_at(scratch.get_car_state(0), tp_end, tv_end);
                }
            }
            (err_b, err_end)
        };
        let coarse_total = if second_hold.is_some() {
            coarse_err_b + coarse_err_end
        } else {
            coarse_err_end
        };
        if coarse_total.is_finite() && coarse_err_b.is_finite() {
            let mut best_refined: Option<(usize, usize, f32)> = None;
            let js_lo = first_jump.saturating_sub(2).max(1);
            let js_hi = (first_jump + 2).min(ab_u);
            let mut held_car = Vec::with_capacity(refine_horizon + 1);
            let mut held_tick = Vec::with_capacity(refine_horizon + 1);
            let mut held_ball = Vec::with_capacity(refine_horizon + 1);
            let mut held_fast: Vec<FastCar> = Vec::with_capacity(refine_horizon + 1);
            let end_step = if second_hold.is_some() {
                refine_horizon
            } else {
                ac_u
            };
            let (end_pos, end_vel) =
                second_hold.map_or((target_pos, target_vel), |(_, _, p2, v2)| (p2, v2));
            for j_start in js_lo..=js_hi {
                if j_start == 1 && state.prev_controls().jump {
                    continue;
                }
                held_car.clear();
                held_tick.clear();
                held_ball.clear();
                held_fast.clear();
                let mut valid = true;
                let mut held_used_fast = false;
                let mut held_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
                let mut held_using_exact = false;
                if let Some(mut fast) = fast_init {
                    held_pos[0] = fast.state().phys.pos;
                    if ball_cache.check_step(
                        scratch,
                        ball_parked,
                        &held_pos,
                        0,
                        &mut held_using_exact,
                    ) {
                        held_car.push(*state);
                        held_tick.push(now_tick);
                        held_fast.push(fast);
                        let mut fp_ok = true;
                        for (idx, c) in coarse_ctls.iter().enumerate() {
                            let step = idx + 1;
                            if step == j_start
                                && (!fast.state().is_on_ground() || fast.state().has_jumped)
                            {
                                valid = false;
                                break;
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
                            held_pos[step] = fast.state().phys.pos;
                            if !ball_cache.check_step(
                                scratch,
                                ball_parked,
                                &held_pos,
                                step,
                                &mut held_using_exact,
                            ) {
                                fp_ok = false;
                                break;
                            }
                            if step == j_start && !fast.state().is_jumping {
                                valid = false;
                                break;
                            }
                            held_car.push(*fast.state());
                            held_tick.push(now_tick + step as u64);
                            held_fast.push(fast);
                        }
                        if valid && fp_ok {
                            held_used_fast = true;
                        } else if valid {
                            held_car.clear();
                            held_tick.clear();
                            held_fast.clear();
                        }
                    }
                }
                if valid && !held_used_fast {
                    if near_ball {
                        scratch.set_ball_state(*ball);
                    }
                    seed_car(scratch, *state, now_tick);
                    held_car.push(*state);
                    held_tick.push(now_tick);
                    if near_ball {
                        held_ball.push(*ball);
                    }
                    for (idx, c) in coarse_ctls.iter().enumerate() {
                        let step = idx + 1;
                        if step == j_start {
                            let cur = scratch.get_car_state(0);
                            if !cur.is_on_ground() || cur.has_jumped {
                                valid = false;
                                break;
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
                            valid = false;
                            break;
                        }
                        held_car.push(next);
                        held_tick.push(scratch.tick_count());
                        if near_ball {
                            held_ball.push(*scratch.get_ball_state());
                        }
                    }
                }
                if !valid {
                    continue;
                }
                let max_hold = (refine_horizon + 1 - j_start).min(24);
                let eval_candidate =
                    |eb: f32,
                     e_end: f32,
                     hold_len: usize,
                     best_ref: &mut Option<(usize, usize, f32)>| {
                        let total = if second_hold.is_some() {
                            eb + e_end
                        } else {
                            e_end
                        };
                        if !total.is_finite() || !eb.is_finite() {
                            return;
                        }
                        if eb > coarse_err_b + 0.1 {
                            return;
                        }
                        if let Some(nj) = no_jump_cost
                            && eb >= nj - 1e-4
                        {
                            return;
                        }
                        let threshold = best_ref.map_or(coarse_total - 0.25, |(_, _, c)| c - 1e-4);
                        if total < threshold {
                            *best_ref = Some((j_start, hold_len, total));
                        }
                    };
                // Full hold through `refine_horizon` (or 24-tick RocketSim limit).
                let full_eb = err_at(&held_car[ab_u], pos_b, vel_b);
                let full_end = err_at(&held_car[end_step], end_pos, end_vel);
                eval_candidate(full_eb, full_end, max_hold, &mut best_refined);
                // Early releases: `hold_len = 3..max_hold` (RocketSim enforces `MIN_TICKS = 3`).
                for hold_len in 3..max_hold {
                    let rel_step = j_start + hold_len;
                    let start_c = held_car[rel_step - 1];
                    let rem_steps = end_step.saturating_sub(rel_step - 1);
                    let mut eb = if rel_step > ab_u {
                        full_eb
                    } else {
                        f32::INFINITY
                    };
                    let mut e_end = f32::INFINITY;
                    let mut fast_ok = false;
                    if held_used_fast {
                        let mut fast = held_fast[rel_step - 1];
                        let mut tail_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
                        tail_pos[..rel_step].copy_from_slice(&held_pos[..rel_step]);
                        let mut using_exact = held_using_exact;
                        let mut ok = true;
                        for (idx, c) in coarse_ctls
                            .iter()
                            .enumerate()
                            .take(end_step)
                            .skip(rel_step - 1)
                        {
                            let step = idx + 1;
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
                            if step == ab_u {
                                eb = err_at(fast.state(), pos_b, vel_b);
                            }
                            if step == end_step {
                                e_end = err_at(fast.state(), end_pos, end_vel);
                            }
                        }
                        fast_ok = ok;
                    }
                    if !fast_ok
                        && (!held_used_fast || !near_ball)
                        && FreeAirCar::can_start(&start_c)
                        && in_free_air_oriented(start_c.phys.pos, start_c.phys.rot_mat, &hitbox_cfg)
                    {
                        eb = if rel_step > ab_u {
                            full_eb
                        } else {
                            f32::INFINITY
                        };
                        e_end = f32::INFINITY;
                        let (b_pos, b_r_sq) = if near_ball {
                            let hb = &held_ball[rel_step - 1];
                            if !ball_can_touch_tight(&start_c, hb, rem_steps, can_boost, false) {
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
                            for (idx, c) in coarse_ctls
                                .iter()
                                .enumerate()
                                .take(end_step)
                                .skip(rel_step - 1)
                            {
                                let step = idx + 1;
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
                                if step == ab_u {
                                    eb = err_at(&fast.state, pos_b, vel_b);
                                }
                                if step == end_step {
                                    e_end = err_at(&fast.state, end_pos, end_vel);
                                }
                            }
                            fast_ok = ok;
                        }
                    }
                    if !fast_ok {
                        eb = if rel_step > ab_u {
                            full_eb
                        } else {
                            f32::INFINITY
                        };
                        e_end = f32::INFINITY;
                        if held_used_fast && near_ball {
                            scratch.set_ball_state(*ball);
                            seed_car(scratch, *state, now_tick);
                            for (idx, c) in coarse_ctls.iter().enumerate().take(end_step) {
                                let step = idx + 1;
                                let j = step >= j_start && step < rel_step;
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
                                if step == ab_u {
                                    eb = err_at(scratch.get_car_state(0), pos_b, vel_b);
                                }
                                if step == end_step {
                                    e_end = err_at(scratch.get_car_state(0), end_pos, end_vel);
                                }
                            }
                        } else {
                            if near_ball {
                                scratch.set_ball_state(held_ball[rel_step - 1]);
                            }
                            seed_car(scratch, start_c, held_tick[rel_step - 1]);
                            for (idx, c) in coarse_ctls
                                .iter()
                                .enumerate()
                                .take(end_step)
                                .skip(rel_step - 1)
                            {
                                let step = idx + 1;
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
                                if step == ab_u {
                                    eb = err_at(scratch.get_car_state(0), pos_b, vel_b);
                                }
                                if step == end_step {
                                    e_end = err_at(scratch.get_car_state(0), end_pos, end_vel);
                                }
                            }
                        }
                    }
                    eval_candidate(eb, e_end, hold_len, &mut best_refined);
                }
            }
            if let Some((j_start, hold_len, _)) = best_refined {
                for (idx, j) in jump_out.iter_mut().enumerate() {
                    let step = idx + 1;
                    *j = step >= j_start && step < j_start + hold_len;
                }
            }
            // In RocketSim, dropping `controls.jump` on tick 2 or 3 (`step < j_start + 3`) sets
            // `jump_hold_broken = true` permanently even though `MIN_TICKS = 3` makes ticks 1..3
            // physically identical. When no later update in `refine_horizon` could observe hold vs
            // release (`refine_horizon < final_start + 3`), keep `jump` held through `ab_u` so
            // `update_car` / `plan_jump_release` can sustain a >3-tick hold past `t_b`.
            let final_start = best_refined.map_or(first_jump, |(js, _, _)| js);
            if refine_horizon < final_start + 3 {
                for j in &mut jump_out[final_start - 1..ab_u] {
                    *j = true;
                }
            }
        }
    }
    // The schedule for the interval to the next update, in sim ticks.
    let mut schedule = Vec::new();
    let mut previous = None;
    for step in 1..=ticks_ab {
        let base = coarse_ctls[step as usize - 1];
        let c = (base.0, base.1, base.2, base.3, jump_out[step as usize - 1]);
        if previous != Some(c) {
            schedule.push((now_tick + step as u64, c.0, c.1, c.2, c.3, Some(c.4)));
            previous = Some(c);
        }
    }
    Some(GroundSchedule {
        end_tick: now_tick + ticks_ab as u64,
        entries: schedule,
        shift: None,
        jump_only: !together,
    })
}

/// A frame's controls for the jump fits: (replay tick, midpoint-rule switch tick, throttle, steer, handbrake,
/// boost, jump counter odd).
pub(super) type JumpEntry = (i64, i64, f32, f32, bool, bool, bool);

/// The controls of the frames from three before `index` (or further back when `wide` gives `(t_a, max_shift)`
/// so earlier switches can be shifted into `t_a..`) to one after `last_frame`, in play. With `even_steps`, a
/// jump counter that rose by an even step counts as pressed in that frame.
pub(super) fn control_entries_wide(
    ctx: FitContext,
    index: usize,
    last_frame: usize,
    car: &NetworkCar,
    even_steps: bool,
    wide: Option<(i64, i64)>,
) -> Vec<JumpEntry> {
    let same_car = same_car(car);
    let mut first = index.saturating_sub(3);
    if let Some((t_a, max_shift)) = wide {
        while first > 0 && ctx.control_change_tick(first) + max_shift >= t_a {
            first -= 1;
        }
    }
    let mut entries = Vec::new();
    for g in first..=(last_frame + 1).min(ctx.frames.len() - 1) {
        if !ctx.in_play(g) {
            continue;
        }
        let Some(other) = ctx.frames[g].cars.iter().find(&same_car) else {
            continue;
        };
        let controls = network_controls(other);
        let counter = |c: &NetworkCar| c.inputs.jump_active_raw.as_ref().map(|v| v.value);
        let before = (g > 0)
            .then(|| ctx.frames[g - 1].cars.iter().find(&same_car))
            .flatten()
            .and_then(counter);
        // A counter that rose by an even step: a press and its release between the frames (a client's replay
        // updates another car's counters every 10 ticks or so), held for this frame.
        let jump = counter(other).is_some_and(|v| {
            v % 2 == 1
                || (even_steps && before.is_some_and(|b| v != b && v.wrapping_sub(b) % 2 == 0))
        });
        entries.push((
            ctx.timeline(g),
            ctx.control_change_tick(g),
            controls.throttle,
            controls.steer,
            controls.handbrake,
            controls.boost,
            jump,
        ));
    }
    entries
}

/// As `controls_with` with `together`, the other controls of the press's frame and every later one move with the
/// counter (the latest frame in effect sets them), otherwise they stay at `base_shift`.
pub(super) fn controls_with(
    entries: &[JumpEntry],
    own: (f32, f32, bool, bool),
    base_shift: i64,
    shift: i64,
    tau: i64,
    together: bool,
) -> (f32, f32, bool, bool, bool) {
    // From the press on every frame's controls move with it: the frames after it (which repeat them) would
    // otherwise take over at their own rule ticks.
    let press = (0..entries.len()).find(|&i| entries[i].6 && !(i > 0 && entries[i - 1].6));
    let moved = |i: usize| together && press.is_some_and(|p| i >= p);
    let base = (0..entries.len())
        .rev()
        .find(|&i| entries[i].1 + if moved(i) { shift } else { base_shift } <= tau)
        .map_or(own, |i| {
            let e = entries[i];
            (e.2, e.3, e.4, e.5)
        });
    let j = entries.partition_point(|e| e.1 + shift <= tau);
    let jump = j > 0 && entries[j - 1].6;
    (base.0, base.1, base.2, base.3, jump)
}
