//! A jump from the ground and the dodge that follows it, fitted together.

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, BallState, CarBodyConfig, CarControls, CarState};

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
use crate::fast_mesh::SoccarStaticWorld;
use crate::fast_plane::FastPlaneConfig;
use crate::infer::FitQuery;

/// Maximum span (ticks) fitted by [`fit_ground_flip`].
const MAX_FLIP_HORIZON: usize = 45;
const MAX_FLIP_STATES: usize = MAX_FLIP_HORIZON + 1;
/// Maximum number of candidate shifts (`-8..=44` -> 53 <= 64).
const MAX_SHIFTS: usize = 64;
/// Early-exit cost (`|pos_err| + 0.1 * |vel_err|` in UU) for the per-shift `press` local window.
const PRESS_EARLY_EXIT_COST: f32 = 1.5;
/// Early-exit cost for the outer `shift` sweep once `best_shift ± 1` are checked and dodge beats
/// `best_no_dodge` by at least `5.0 UU`.
const SHIFT_EARLY_EXIT_COST: f32 = 0.8;

#[inline]
fn err_at_b(st: &CarState, pos_b: Vec3A, vel_b: Vec3A) -> f32 {
    (st.phys.pos - pos_b).length() + 0.1 * (st.phys.vel - vel_b).length()
}

#[inline]
fn jump_bit(mask: u64, idx: usize) -> bool {
    (mask & (1u64 << idx)) != 0
}

#[derive(Clone, Copy)]
struct FirstErrSpec {
    score_first: bool,
    fit_first_tick: bool,
    lo_u: usize,
    hi_u: usize,
    tb_u: usize,
    pos_b: Vec3A,
    vel_b: Vec3A,
}

impl FirstErrSpec {
    #[inline]
    fn fill_prefix(&self, states: &[CarState], out: &mut [f32; MAX_FLIP_STATES]) {
        if !self.score_first {
            return;
        }
        if self.fit_first_tick {
            let mut best_e = f32::INFINITY;
            for (s, st) in states.iter().enumerate() {
                if s >= self.lo_u && s <= self.hi_u {
                    let e = err_at_b(st, self.pos_b, self.vel_b);
                    if e < best_e {
                        best_e = e;
                    }
                }
                out[s] = best_e;
            }
        } else if self.tb_u < states.len() {
            out[self.tb_u] = err_at_b(&states[self.tb_u], self.pos_b, self.vel_b);
        }
    }

    #[inline]
    fn init_after(&self, prefix: &[f32; MAX_FLIP_STATES], start_idx: usize) -> f32 {
        if !self.score_first {
            0.0
        } else if self.fit_first_tick {
            prefix[start_idx]
        } else if self.tb_u <= start_idx {
            prefix[self.tb_u]
        } else {
            f32::INFINITY
        }
    }

    #[inline]
    fn init_full(&self) -> f32 {
        if self.score_first { f32::INFINITY } else { 0.0 }
    }

    #[inline]
    fn record(&self, step: usize, st: &CarState, acc: &mut f32) {
        if !self.score_first {
            return;
        }
        if self.fit_first_tick {
            if step >= self.lo_u && step <= self.hi_u {
                let e = err_at_b(st, self.pos_b, self.vel_b);
                if e < *acc {
                    *acc = e;
                }
            }
        } else if step == self.tb_u {
            *acc = err_at_b(st, self.pos_b, self.vel_b);
        }
    }
}

/// Lazily extended pure-Rust pre-jump (`jump = false`) trajectory reused across shifts and
/// local `(j_start, hold_len, press)` refinement paths within a single [`fit_ground_flip`] call.
///
/// The `PROBE` const generic enforces strict compile-time isolation between unquantized
/// `step_tick_probe` (`PROBE = true`) screening caches and bit-exact `step_tick` (`PROBE = false`)
/// verification/final caches.
struct NoJumpCache<const PROBE: bool> {
    car: Vec<CarState>,
    fast: Vec<FastCar>,
    cap: usize,
    pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
    using_exact: bool,
    valid: bool,
    failed: bool,
}

impl<const PROBE: bool> NoJumpCache<PROBE> {
    fn new(max_horizon: usize, has_fast: bool) -> Self {
        Self {
            car: Vec::new(),
            fast: Vec::new(),
            cap: max_horizon + 1,
            pos: [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1],
            using_exact: false,
            valid: has_fast,
            failed: false,
        }
    }

    #[inline]
    fn reset_unverified(&mut self) {
        self.car.clear();
        self.fast.clear();
        self.using_exact = false;
        self.failed = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        need_steps: usize,
        state: &CarState,
        fast_init: Option<FastCar>,
        fast_cfg: &FastPlaneConfig,
        world: Option<&SoccarStaticWorld>,
        base_ctls: &[(f32, f32, bool, bool)],
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
    ) -> bool {
        if !self.valid {
            return false;
        }
        if self.fast.is_empty() {
            if self.failed {
                return false;
            }
            let Some(init) = fast_init else {
                self.valid = false;
                return false;
            };
            self.pos[0] = init.state().phys.pos;
            self.using_exact = false;
            if !ball_cache.check_step(scratch, ball_parked, &self.pos, 0, &mut self.using_exact) {
                self.valid = false;
                return false;
            }
            if self.car.capacity() < self.cap {
                self.car.reserve(self.cap - self.car.len());
                self.fast.reserve(self.cap - self.fast.len());
            }
            self.car.push(*state);
            self.fast.push(init);
        }
        if self.fast.len() > need_steps {
            return true;
        }
        if self.failed {
            return false;
        }
        while self.fast.len() <= need_steps {
            let step = self.fast.len();
            let mut fast = self.fast[step - 1];
            let c = base_ctls[step - 1];
            if !fast.step_tick_mode::<PROBE>(
                fast_cfg,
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
                self.failed = true;
                return false;
            }
            self.pos[step] = fast.state().phys.pos;
            let was_exact = self.using_exact;
            if !ball_cache.check_step(scratch, ball_parked, &self.pos, step, &mut self.using_exact)
            {
                if !was_exact {
                    self.reset_unverified();
                } else {
                    self.failed = true;
                }
                return false;
            }
            self.car.push(*fast.state());
            self.fast.push(fast);
        }
        true
    }
}

struct FlipPathBufs {
    car: Vec<CarState>,
    ticks: Vec<u64>,
    ball: Vec<BallState>,
    fast: Vec<FastCar>,
    prefix_first_err: [f32; MAX_FLIP_STATES],
}

#[derive(Clone, Copy)]
struct PathMeta<const PROBE: bool> {
    pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
    using_exact: bool,
    used_fast: bool,
}

struct FlipEnv<'a> {
    state: &'a CarState,
    ball: &'a BallState,
    near_ball: bool,
    now_tick: u64,
    horizon: usize,
    base_ctls: &'a [(f32, f32, bool, bool)],
    base_ctls_all: &'a [(f32, f32, bool, bool)],
    hitbox_cfg: CarBodyConfig,
    fast_cfg: &'a FastPlaneConfig,
    world: Option<&'a SoccarStaticWorld>,
    fast_init: Option<FastCar>,
    can_boost: bool,
    pitch: f32,
    yaw: f32,
    target_pos: Vec3A,
    target_vel: Vec3A,
    err_spec: FirstErrSpec,
}

impl FlipEnv<'_> {
    fn build_no_dodge_path<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        no_jump: &mut NoJumpCache<PROBE>,
        bufs: &mut FlipPathBufs,
        jump_mask: u64,
    ) -> (PathMeta<PROBE>, f32) {
        bufs.car.clear();
        bufs.fast.clear();
        let mut path_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        let mut path_using_exact = false;
        let first_jump_idx = (jump_mask.trailing_zeros() as usize).min(self.horizon);
        if no_jump.ensure(
            first_jump_idx,
            self.state,
            self.fast_init,
            self.fast_cfg,
            self.world,
            self.base_ctls_all,
            scratch,
            ball_parked,
            ball_cache,
        ) {
            bufs.car.extend_from_slice(&no_jump.car[..=first_jump_idx]);
            bufs.fast
                .extend_from_slice(&no_jump.fast[..=first_jump_idx]);
            path_pos[..=first_jump_idx].copy_from_slice(&no_jump.pos[..=first_jump_idx]);
            path_using_exact = no_jump.using_exact;
            let mut fast = no_jump.fast[first_jump_idx];
            let mut fp_ok = true;
            if first_jump_idx == self.horizon {
                if !path_using_exact
                    && !ball_cache.check_step(
                        scratch,
                        ball_parked,
                        &path_pos,
                        self.horizon,
                        &mut path_using_exact,
                    )
                {
                    no_jump.reset_unverified();
                    fp_ok = false;
                }
            } else {
                for step in (first_jump_idx + 1)..=self.horizon {
                    let c = self.base_ctls[step - 1];
                    if !fast.step_tick_mode::<PROBE>(
                        self.fast_cfg,
                        self.world,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: jump_bit(jump_mask, step - 1),
                            ..CarControls::default()
                        },
                    ) {
                        fp_ok = false;
                        break;
                    }
                    path_pos[step] = fast.state().phys.pos;
                    let was_exact = path_using_exact;
                    if !ball_cache.check_step(
                        scratch,
                        ball_parked,
                        &path_pos,
                        step,
                        &mut path_using_exact,
                    ) {
                        if !was_exact {
                            no_jump.reset_unverified();
                        }
                        fp_ok = false;
                        break;
                    }
                    bufs.car.push(*fast.state());
                    bufs.fast.push(fast);
                }
            }
            if !fp_ok {
                bufs.car.clear();
                bufs.fast.clear();
            }
        }
        if bufs.car.is_empty() {
            bufs.ticks.clear();
            bufs.ball.clear();
            bufs.car.push(*self.state);
            bufs.ticks.push(self.now_tick);
            if self.near_ball {
                bufs.ball.push(*self.ball);
                scratch.set_ball_state(*self.ball);
            }
            seed_car(scratch, *self.state, self.now_tick);
            for step in 1..=self.horizon {
                let c = self.base_ctls[step - 1];
                scratch.set_car_controls(
                    0,
                    CarControls {
                        throttle: c.0,
                        steer: c.1,
                        handbrake: c.2,
                        boost: c.3,
                        jump: jump_bit(jump_mask, step - 1),
                        ..CarControls::default()
                    },
                );
                if PROBE {
                    scratch.step_tick_probe();
                } else {
                    scratch.step_tick();
                }
                bufs.car.push(*scratch.get_car_state(0));
                bufs.ticks.push(scratch.tick_count());
                if self.near_ball {
                    bufs.ball.push(*scratch.get_ball_state());
                }
            }
        }
        let used_fast = !bufs.fast.is_empty();
        self.err_spec
            .fill_prefix(&bufs.car, &mut bufs.prefix_first_err);
        let end_nd = &bufs.car[self.horizon];
        let nd_cost = (end_nd.phys.pos - self.target_pos).length()
            + 0.1 * (end_nd.phys.vel - self.target_vel).length()
            + self
                .err_spec
                .init_after(&bufs.prefix_first_err, self.horizon);
        (
            PathMeta {
                pos: path_pos,
                using_exact: path_using_exact,
                used_fast,
            },
            nd_cost,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_press<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        bufs: &FlipPathBufs,
        meta: &PathMeta<PROBE>,
        jump_mask: u64,
        press: usize,
    ) -> f32 {
        if !bufs.car[press - 1].has_jumped {
            return f32::INFINITY;
        }
        // Match `Simulator::release_before_presses`: if jump was held on tick `press - 1`, release
        // it on tick `press - 1` so RocketSim sees a rising edge on tick `press`.
        let held_before = bufs.car[press - 1].prev_controls().jump;
        if held_before && !bufs.car[press - 2].has_jumped {
            return f32::INFINITY;
        }
        let start_idx = if held_before { press - 2 } else { press - 1 };
        let start_c = bufs.car[start_idx];
        let start_tick = if meta.used_fast {
            self.now_tick + start_idx as u64
        } else {
            bufs.ticks[start_idx]
        };
        let rem_steps = self.horizon - start_idx;
        let mut fast_ok = false;
        let mut grounded_before_press = false;
        let mut end_car = start_c;
        let mut first_acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);

        if meta.used_fast {
            let mut fast = bufs.fast[start_idx];
            let mut tail_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            tail_pos[..=start_idx].copy_from_slice(&meta.pos[..=start_idx]);
            let mut using_exact = meta.using_exact;
            let mut acc = first_acc;
            let mut ok = true;
            if held_before {
                let c_prev = self.base_ctls[press - 2];
                if !fast.step_tick_mode::<PROBE>(
                    self.fast_cfg,
                    self.world,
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
                    let st = fast.state();
                    tail_pos[press - 1] = st.phys.pos;
                    if !ball_cache.check_step(
                        scratch,
                        ball_parked,
                        &tail_pos,
                        press - 1,
                        &mut using_exact,
                    ) {
                        ok = false;
                    } else {
                        self.err_spec.record(press - 1, st, &mut acc);
                    }
                }
            }
            if ok {
                if fast.state().is_on_ground() {
                    grounded_before_press = true;
                } else {
                    for (offset, &c) in self.base_ctls[press - 1..self.horizon].iter().enumerate() {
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
                            controls.pitch = self.pitch;
                            controls.yaw = self.yaw;
                        }
                        if !fast.step_tick_mode::<PROBE>(self.fast_cfg, self.world, controls) {
                            ok = false;
                            break;
                        }
                        let st = fast.state();
                        tail_pos[step] = st.phys.pos;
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
                        self.err_spec.record(step, st, &mut acc);
                    }
                    if ok {
                        end_car = fast.into_state();
                        first_acc = acc;
                    }
                }
            }
            fast_ok = ok;
        }

        // When `path` used `FastCar` with `near_ball` and the exact ball cache is already
        // populated + clear on `0..=start_idx`, resume directly at `start_idx` without
        // replaying `1..=start_idx` through Bullet.
        let start_ball = if fast_ok || !self.near_ball {
            None
        } else if !meta.used_fast {
            Some(bufs.ball[start_idx])
        } else if meta.using_exact {
            ball_cache.state_at(start_idx).copied()
        } else if ball_cache.state_at(start_idx).is_some() {
            let mut pfx_exact = false;
            ball_cache
                .check_step(scratch, ball_parked, &meta.pos, start_idx, &mut pfx_exact)
                .then(|| ball_cache.state_at(start_idx).copied())
                .flatten()
        } else {
            None
        };

        if !fast_ok
            && (!self.near_ball || start_ball.is_some())
            && FreeAirCar::can_start(&start_c)
            && in_free_air_oriented(start_c.phys.pos, start_c.phys.rot_mat, &self.hitbox_cfg)
        {
            let (b_pos, b_r_sq) = if let Some(pb) = start_ball.as_ref() {
                if !ball_can_touch_tight(&start_c, pb, rem_steps, self.can_boost, true) {
                    (pb.phys.pos, -1.0)
                } else {
                    (pb.phys.pos, ball_sweep_radius_sq(pb, rem_steps))
                }
            } else {
                (Vec3A::ZERO, -1.0)
            };
            if b_r_sq < 0.0 || (start_c.phys.pos - b_pos).length_squared() > b_r_sq {
                let mut fast = FreeAirCar::new(start_c, self.hitbox_cfg);
                let mut acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);
                let mut ok = true;
                if held_before {
                    let c_prev = self.base_ctls[press - 2];
                    let ctrl = CarControls {
                        throttle: c_prev.0,
                        steer: c_prev.1,
                        handbrake: c_prev.2,
                        boost: c_prev.3,
                        jump: false,
                        ..CarControls::default()
                    };
                    if PROBE {
                        fast.step_tick_probe(ctrl);
                    } else {
                        fast.step_tick(ctrl);
                    }
                    if !in_free_air_oriented(
                        fast.state.phys.pos,
                        fast.state.phys.rot_mat,
                        &self.hitbox_cfg,
                    ) || (b_r_sq >= 0.0
                        && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                    {
                        ok = false;
                    } else {
                        self.err_spec.record(press - 1, &fast.state, &mut acc);
                    }
                }
                if ok {
                    for (offset, &c) in self.base_ctls[press - 1..self.horizon].iter().enumerate() {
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
                            controls.pitch = self.pitch;
                            controls.yaw = self.yaw;
                        }
                        if PROBE {
                            fast.step_tick_probe(controls);
                        } else {
                            fast.step_tick(controls);
                        }
                        if !in_free_air_oriented(
                            fast.state.phys.pos,
                            fast.state.phys.rot_mat,
                            &self.hitbox_cfg,
                        ) || (b_r_sq >= 0.0
                            && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                        {
                            ok = false;
                            break;
                        }
                        self.err_spec.record(step, &fast.state, &mut acc);
                    }
                    if ok {
                        end_car = fast.state;
                        first_acc = acc;
                    }
                }
                fast_ok = ok;
            }
        }
        if !fast_ok {
            if self.near_ball && start_ball.is_none() {
                first_acc = self.err_spec.init_full();
                scratch.set_ball_state(*self.ball);
                seed_car(scratch, *self.state, self.now_tick);
                for step in 1..=start_idx {
                    let c = self.base_ctls[step - 1];
                    scratch.set_car_controls(
                        0,
                        CarControls {
                            throttle: c.0,
                            steer: c.1,
                            handbrake: c.2,
                            boost: c.3,
                            jump: jump_bit(jump_mask, step - 1),
                            ..CarControls::default()
                        },
                    );
                    if PROBE {
                        scratch.step_tick_probe();
                    } else {
                        scratch.step_tick();
                    }
                    self.err_spec
                        .record(step, scratch.get_car_state(0), &mut first_acc);
                }
            } else {
                first_acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);
                if let Some(sb) = start_ball {
                    scratch.set_ball_state(sb);
                }
                seed_car(scratch, start_c, start_tick);
            }
            if held_before {
                let c_prev = self.base_ctls[press - 2];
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
                if PROBE {
                    scratch.step_tick_probe();
                } else {
                    scratch.step_tick();
                }
                self.err_spec
                    .record(press - 1, scratch.get_car_state(0), &mut first_acc);
            }
            if scratch.get_car_state(0).is_on_ground() {
                grounded_before_press = true;
            } else {
                for (offset, &c) in self.base_ctls[press - 1..self.horizon].iter().enumerate() {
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
                        controls.pitch = self.pitch;
                        controls.yaw = self.yaw;
                    }
                    scratch.set_car_controls(0, controls);
                    if PROBE {
                        scratch.step_tick_probe();
                    } else {
                        scratch.step_tick();
                    }
                    self.err_spec
                        .record(step, scratch.get_car_state(0), &mut first_acc);
                }
                end_car = *scratch.get_car_state(0);
            }
        }
        if grounded_before_press {
            return f32::INFINITY;
        }
        (end_car.phys.pos - self.target_pos).length()
            + 0.1 * (end_car.phys.vel - self.target_vel).length()
            + first_acc
    }

    fn fill_held<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        no_jump: &mut NoJumpCache<PROBE>,
        bufs: &mut FlipPathBufs,
        j_start: usize,
    ) -> Option<PathMeta<PROBE>> {
        if j_start == 1 && self.state.prev_controls().jump {
            return None;
        }
        bufs.car.clear();
        bufs.fast.clear();
        let pre_steps = j_start - 1;
        if no_jump.ensure(
            pre_steps,
            self.state,
            self.fast_init,
            self.fast_cfg,
            self.world,
            self.base_ctls_all,
            scratch,
            ball_parked,
            ball_cache,
        ) {
            let mut h_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            bufs.car.extend_from_slice(&no_jump.car[..=pre_steps]);
            bufs.fast.extend_from_slice(&no_jump.fast[..=pre_steps]);
            h_pos[..=pre_steps].copy_from_slice(&no_jump.pos[..=pre_steps]);
            let mut h_using_exact = no_jump.using_exact;
            let mut fast = no_jump.fast[pre_steps];
            let mut fp_ok = true;
            for step in j_start..=self.horizon {
                if step == j_start && (!fast.state().is_on_ground() || fast.state().has_jumped) {
                    return None;
                }
                let c = self.base_ctls[step - 1];
                let j = step < j_start + 24;
                if !fast.step_tick_mode::<PROBE>(
                    self.fast_cfg,
                    self.world,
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
                let was_exact = h_using_exact;
                if !ball_cache.check_step(scratch, ball_parked, &h_pos, step, &mut h_using_exact) {
                    if !was_exact {
                        no_jump.reset_unverified();
                    }
                    fp_ok = false;
                    break;
                }
                if step == j_start && !fast.state().is_jumping {
                    return None;
                }
                bufs.car.push(*fast.state());
                bufs.fast.push(fast);
            }
            if fp_ok {
                self.err_spec
                    .fill_prefix(&bufs.car, &mut bufs.prefix_first_err);
                return Some(PathMeta {
                    pos: h_pos,
                    using_exact: h_using_exact,
                    used_fast: true,
                });
            }
            bufs.car.clear();
            bufs.fast.clear();
        }
        bufs.ticks.clear();
        bufs.ball.clear();
        if self.near_ball {
            scratch.set_ball_state(*self.ball);
            bufs.ball.push(*self.ball);
        }
        seed_car(scratch, *self.state, self.now_tick);
        bufs.car.push(*self.state);
        bufs.ticks.push(self.now_tick);
        for (idx, &c) in self.base_ctls.iter().enumerate() {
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
            if PROBE {
                scratch.step_tick_probe();
            } else {
                scratch.step_tick();
            }
            let next = *scratch.get_car_state(0);
            if step == j_start && !next.is_jumping {
                return None;
            }
            bufs.car.push(next);
            bufs.ticks.push(scratch.tick_count());
            if self.near_ball {
                bufs.ball.push(*scratch.get_ball_state());
            }
        }
        self.err_spec
            .fill_prefix(&bufs.car, &mut bufs.prefix_first_err);
        Some(PathMeta {
            pos: [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1],
            using_exact: false,
            used_fast: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_triple<const PROBE: bool>(
        &self,
        scratch: &mut Arena,
        ball_parked: &mut bool,
        ball_cache: &mut ExactBallCache,
        bufs: &FlipPathBufs,
        meta: &PathMeta<PROBE>,
        j_start: usize,
        hold_len: usize,
        press_c: usize,
    ) -> Option<f32> {
        if press_c <= j_start + 1 || press_c > self.horizon {
            return None;
        }
        let rel_step = (j_start + hold_len).min(press_c - 1);
        if rel_step <= j_start || !bufs.car[rel_step - 1].has_jumped {
            return None;
        }
        let start_idx = rel_step - 1;
        let start_c = bufs.car[start_idx];
        let start_tick = if meta.used_fast {
            self.now_tick + start_idx as u64
        } else {
            bufs.ticks[start_idx]
        };
        let rem_steps = self.horizon + 1 - rel_step;
        let mut fast_ok = false;
        let mut end_car = start_c;
        let mut first_acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);

        if meta.used_fast {
            let mut fast = bufs.fast[start_idx];
            let mut tail_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
            tail_pos[..rel_step].copy_from_slice(&meta.pos[..rel_step]);
            let mut using_exact = meta.using_exact;
            let mut acc = first_acc;
            let mut ok = true;
            for step in rel_step..press_c {
                let c = self.base_ctls[step - 1];
                if !fast.step_tick_mode::<PROBE>(
                    self.fast_cfg,
                    self.world,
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
                let st = fast.state();
                tail_pos[step] = st.phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &tail_pos, step, &mut using_exact) {
                    ok = false;
                    break;
                }
                self.err_spec.record(step, st, &mut acc);
            }
            if ok {
                if fast.state().is_on_ground() {
                    return None;
                }
                for (offset, &c) in self.base_ctls[press_c - 1..self.horizon].iter().enumerate() {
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
                        controls.pitch = self.pitch;
                        controls.yaw = self.yaw;
                    }
                    if !fast.step_tick_mode::<PROBE>(self.fast_cfg, self.world, controls) {
                        ok = false;
                        break;
                    }
                    let st = fast.state();
                    tail_pos[step] = st.phys.pos;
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
                    self.err_spec.record(step, st, &mut acc);
                }
                if ok {
                    end_car = fast.into_state();
                    first_acc = acc;
                }
            }
            fast_ok = ok;
        }

        let start_ball = if fast_ok || !self.near_ball {
            None
        } else if !meta.used_fast {
            Some(bufs.ball[start_idx])
        } else if meta.using_exact {
            ball_cache.state_at(start_idx).copied()
        } else if ball_cache.state_at(start_idx).is_some() {
            let mut pfx_exact = false;
            ball_cache
                .check_step(scratch, ball_parked, &meta.pos, start_idx, &mut pfx_exact)
                .then(|| ball_cache.state_at(start_idx).copied())
                .flatten()
        } else {
            None
        };

        if !fast_ok
            && (!self.near_ball || start_ball.is_some())
            && FreeAirCar::can_start(&start_c)
            && in_free_air_oriented(start_c.phys.pos, start_c.phys.rot_mat, &self.hitbox_cfg)
        {
            let (b_pos, b_r_sq) = if let Some(hb) = start_ball.as_ref() {
                if !ball_can_touch_tight(&start_c, hb, rem_steps, self.can_boost, true) {
                    (hb.phys.pos, -1.0)
                } else {
                    (hb.phys.pos, ball_sweep_radius_sq(hb, rem_steps))
                }
            } else {
                (Vec3A::ZERO, -1.0)
            };
            if b_r_sq < 0.0 || (start_c.phys.pos - b_pos).length_squared() > b_r_sq {
                let mut fast = FreeAirCar::new(start_c, self.hitbox_cfg);
                let mut acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);
                let mut ok = true;
                for step in rel_step..press_c {
                    let c = self.base_ctls[step - 1];
                    let ctrl = CarControls {
                        throttle: c.0,
                        steer: c.1,
                        handbrake: c.2,
                        boost: c.3,
                        jump: false,
                        ..CarControls::default()
                    };
                    if PROBE {
                        fast.step_tick_probe(ctrl);
                    } else {
                        fast.step_tick(ctrl);
                    }
                    if !in_free_air_oriented(
                        fast.state.phys.pos,
                        fast.state.phys.rot_mat,
                        &self.hitbox_cfg,
                    ) || (b_r_sq >= 0.0
                        && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                    {
                        ok = false;
                        break;
                    }
                    self.err_spec.record(step, &fast.state, &mut acc);
                }
                if ok {
                    for (offset, &c) in self.base_ctls[press_c - 1..self.horizon].iter().enumerate()
                    {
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
                            controls.pitch = self.pitch;
                            controls.yaw = self.yaw;
                        }
                        if PROBE {
                            fast.step_tick_probe(controls);
                        } else {
                            fast.step_tick(controls);
                        }
                        if !in_free_air_oriented(
                            fast.state.phys.pos,
                            fast.state.phys.rot_mat,
                            &self.hitbox_cfg,
                        ) || (b_r_sq >= 0.0
                            && (fast.state.phys.pos - b_pos).length_squared() <= b_r_sq)
                        {
                            ok = false;
                            break;
                        }
                        self.err_spec.record(step, &fast.state, &mut acc);
                    }
                    if ok {
                        end_car = fast.state;
                        first_acc = acc;
                    }
                }
                fast_ok = ok;
            }
        }
        if !fast_ok {
            if self.near_ball && start_ball.is_none() {
                first_acc = self.err_spec.init_full();
                scratch.set_ball_state(*self.ball);
                seed_car(scratch, *self.state, self.now_tick);
                for step in 1..rel_step {
                    let c = self.base_ctls[step - 1];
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
                    if PROBE {
                        scratch.step_tick_probe();
                    } else {
                        scratch.step_tick();
                    }
                    self.err_spec
                        .record(step, scratch.get_car_state(0), &mut first_acc);
                }
            } else {
                first_acc = self.err_spec.init_after(&bufs.prefix_first_err, start_idx);
                if let Some(sb) = start_ball {
                    scratch.set_ball_state(sb);
                }
                seed_car(scratch, start_c, start_tick);
            }
            for step in rel_step..press_c {
                let c = self.base_ctls[step - 1];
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
                if PROBE {
                    scratch.step_tick_probe();
                } else {
                    scratch.step_tick();
                }
                self.err_spec
                    .record(step, scratch.get_car_state(0), &mut first_acc);
            }
            if scratch.get_car_state(0).is_on_ground() {
                return None;
            }
            for (offset, &c) in self.base_ctls[press_c - 1..self.horizon].iter().enumerate() {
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
                    controls.pitch = self.pitch;
                    controls.yaw = self.yaw;
                }
                scratch.set_car_controls(0, controls);
                if PROBE {
                    scratch.step_tick_probe();
                } else {
                    scratch.step_tick();
                }
                self.err_spec
                    .record(step, scratch.get_car_state(0), &mut first_acc);
            }
            end_car = *scratch.get_car_state(0);
        }
        let cost = (end_car.phys.pos - self.target_pos).length()
            + 0.1 * (end_car.phys.vel - self.target_vel).length()
            + first_acc;
        cost.is_finite().then_some(cost)
    }
}

/// Evaluates `lo..=hi` with stride-2 coarse sweep + `±1` refinement around the top 2 distinct
/// coarse minima (separated by `>= 2`), when the range has `>= 7` elements; otherwise evaluates
/// exhaustively. `eval` deduplicates via `done` so no integer is ever evaluated twice.
fn sweep_stride2_usize(
    lo: usize,
    hi: usize,
    pref: usize,
    done: &mut [bool],
    costs: &mut [f32],
    mut eval: impl FnMut(usize) -> f32,
) {
    let mut coarse = [0usize; MAX_FLIP_STATES];
    let mut ci = 0usize;
    let mut x = lo;
    while x <= hi {
        coarse[ci] = x;
        ci += 1;
        x += 2;
    }
    if coarse[ci - 1] != hi {
        coarse[ci] = hi;
        ci += 1;
    }
    for &cx in &coarse[..ci] {
        if !done[cx] {
            costs[cx] = eval(cx);
            done[cx] = true;
        }
    }
    let mut cands = [0usize; MAX_FLIP_STATES];
    let mut cand_len = 0usize;
    for &cx in &coarse[..ci] {
        if !costs[cx].is_finite() {
            continue;
        }
        let n_lo = cx.saturating_sub(1).max(lo);
        let n_hi = (cx + 1).min(hi);
        if (n_lo..=n_hi).any(|nb| !done[nb]) {
            cands[cand_len] = cx;
            cand_len += 1;
        }
    }
    cands[..cand_len].sort_by(|&a, &b| {
        costs[a]
            .total_cmp(&costs[b])
            .then_with(|| a.abs_diff(pref).cmp(&b.abs_diff(pref)))
            .then_with(|| a.cmp(&b))
    });
    let mut peaks: [Option<usize>; 2] = [None; 2];
    let mut peak_len = 0usize;
    for &cx in &cands[..cand_len] {
        if peak_len == 0 || peaks[0].is_none_or(|p0| cx.abs_diff(p0) >= 2) {
            peaks[peak_len] = Some(cx);
            peak_len += 1;
            if peak_len == 2 {
                break;
            }
        }
    }
    for center in peaks.into_iter().flatten() {
        for nb in [
            center.checked_sub(1).filter(|&v| v >= lo),
            center.checked_add(1).filter(|&v| v <= hi),
        ]
        .into_iter()
        .flatten()
        {
            if !done[nb] {
                costs[nb] = eval(nb);
                done[nb] = true;
            }
        }
    }
}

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
    let mut fresh: [(usize, i64, Vec3A, Vec3A, Vec3A); 4] =
        [(0, 0, Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO); 4];
    let mut fresh_len = 0usize;
    let mut first_unchained_after_act: Option<usize> = None;
    for g in index + 1..frames.len() {
        if ctx.timeline(g) - t_a > 64 {
            break;
        }
        if !ctx.in_play(g) || ctx.withheld(g) {
            if fresh_len >= 2 {
                break;
            }
            return None;
        }
        let Some(other) = frames[g].cars.iter().find(&same_car) else {
            if fresh_len >= 2 {
                break;
            }
            return None;
        };
        if others(other) != a_others {
            if fresh_len >= 2 {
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
        let before = if fresh_len == 0 {
            chain
                .or(ticks.car_median[g].map(|t| t as f32))
                .unwrap_or((ctx.timeline(g) - ctx.timeline(g - 1)).max(0) as f32 / 2.0)
        } else {
            let Some(before) = chain else {
                if g >= activation_frame && first_unchained_after_act.is_none() {
                    first_unchained_after_act = Some(g);
                }
                continue;
            };
            before
        };
        let t_u = ctx.timeline(g) - before.round().max(0.0) as i64;
        if fresh_len > 0 && t_u - t_a > 45 {
            break;
        }
        fresh[fresh_len] = (g, t_u, vec3(p.value), vec3(v.value), vec3(w.value) * 0.01);
        fresh_len += 1;
        if fresh_len == 4 {
            break;
        }
    }
    if fresh_len < 2 {
        return None;
    }
    let fresh = &fresh[..fresh_len];
    let (frame_b, t_b, pos_b, vel_b, _) = fresh[0];
    let ticks_ab = t_b - t_a;
    if ticks_ab < 1 {
        return None;
    }
    let max_last_frame = fresh[fresh_len - 1].0;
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
    let mut shift_order_arr = [0i64; MAX_SHIFTS];
    let mut shift_len = 0usize;
    for s in min_shift..=max_shift {
        shift_order_arr[shift_len] = s;
        shift_len += 1;
    }
    let shift_order = &mut shift_order_arr[..shift_len];
    // Always order outward from `base_shift` (`0` or leading car's fitted shift) so realistic
    // shifts are checked first and early exit triggers immediately on clean flips.
    shift_order.sort_by_key(|&x| (x.abs_diff(base_shift), x.unsigned_abs(), x));
    // Discard any plan whose jump does not start in `1..=ticks_ab_eff` (at most `max_first_ab`).
    // If no shift in `shift_order` can place `jump = true` inside `1..=max_first_ab`, skip the entire
    // RocketSim sweep early (bit-exact pre-filter).
    let max_first_ab = ticks_ab.max(frame_tick_b).min(MAX_FLIP_HORIZON as i64);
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
            (ac > ticks_ab && ac <= MAX_FLIP_HORIZON as i64 && activation_frame <= lf)
                .then_some(ac as usize)
        })
        .max()
        .unwrap_or(0);
    if max_horizon == 0 {
        return None;
    }
    // With `together == false`, `(throttle, steer, handbrake, boost)` are independent of `shift`
    // and `second_idx`: precompute once on the stack for the entire `1..=max_horizon` span.
    let mut base_ctls_all = [(0.0f32, 0.0f32, false, false); MAX_FLIP_HORIZON];
    for (idx, slot) in base_ctls_all[..max_horizon].iter_mut().enumerate() {
        let c = controls_at(base_shift, t_a + idx as i64 + 1);
        *slot = (c.0, c.1, c.2, c.3);
    }
    let build_jump_mask = |shift: i64, horizon: usize| -> u64 {
        let mut jumped = false;
        let mut released = false;
        let mut mask = 0u64;
        for step in 1..=horizon {
            if released {
                break;
            }
            let tau = t_a + step as i64;
            let j = entries.partition_point(|e| e.1 + shift <= tau);
            let raw = j > 0 && entries[j - 1].6;
            if raw {
                jumped = true;
                mask |= 1u64 << (step - 1);
            } else if jumped {
                released = true;
            }
        }
        mask
    };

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

    // Reusable trajectory scratch buffers hoisted ONCE per `fit_ground_flip` call (zero per-shift
    // or per-press heap allocation, and zero `states_buf` prefix `memcpy` churn).
    let mut bufs = FlipPathBufs {
        car: Vec::with_capacity(max_horizon + 1),
        ticks: Vec::new(),
        ball: Vec::new(),
        fast: if fast_init.is_some() {
            Vec::with_capacity(max_horizon + 1)
        } else {
            Vec::new()
        },
        prefix_first_err: [f32::INFINITY; MAX_FLIP_STATES],
    };
    // Strictly isolated probe (`PROBE = true`) and exact (`PROBE = false`) pre-jump caches.
    let mut no_jump_probe = NoJumpCache::<true>::new(max_horizon, fast_init.is_some());
    let mut no_jump = NoJumpCache::<false>::new(max_horizon, fast_init.is_some());

    // Search candidate second updates in order; screen `(shift, press)` candidates with
    // `PROBE = true` (`step_tick_probe`), then verify the top-2 distinct `(shift, press)`
    // winners and best no-dodge baseline(s) with exact `PROBE = false` (`step_tick`), stopping at
    // the first update where exact dodging beats exact no-dodge by `> 1.0 UU`.
    let mut chosen: Option<(usize, i64, i64, f32)> = None;
    for second_idx in 1..fresh.len() {
        let (last_frame, t_c, target_pos, target_vel, _) = fresh[second_idx];
        let ticks_ac = t_c - t_a;
        if ticks_ac <= ticks_ab
            || ticks_ac > MAX_FLIP_HORIZON as i64
            || activation_frame > last_frame
        {
            continue;
        }
        let horizon = ticks_ac as usize;
        let base_ctls = &base_ctls_all[..horizon];
        let (lo_b, hi_b) = (
            (frame_tick_b - gap_b).max(1),
            frame_tick_b.min(ticks_ac - 1),
        );
        let fit_first_tick = ctx.dodge_first_update_tick
            && (frame_b >= activation_frame || !first_is_chained)
            && lo_b <= hi_b;
        let score_first =
            ctx.fit_on_next_update && (fit_first_tick || (ticks_ab >= 1 && ticks_ab < ticks_ac));
        let err_spec = FirstErrSpec {
            score_first,
            fit_first_tick,
            lo_u: lo_b as usize,
            hi_u: hi_b as usize,
            tb_u: ticks_ab as usize,
            pos_b,
            vel_b,
        };
        let press_lo = (act_start + min_shift - t_a).max(2);
        let press_hi = (act_start + max_shift - t_a).min(horizon as i64);
        if press_lo > press_hi {
            continue;
        }
        let env = FlipEnv {
            state,
            ball,
            near_ball,
            now_tick,
            horizon,
            base_ctls,
            base_ctls_all: &base_ctls_all[..max_horizon],
            hitbox_cfg,
            fast_cfg: &fast_cfg,
            world,
            fast_init,
            can_boost,
            pitch,
            yaw,
            target_pos,
            target_vel,
            err_spec,
        };
        let press_lo_u = press_lo as usize;
        let press_hi_u = press_hi as usize;
        let mut top_dodge: [Option<(i64, i64, f32, usize)>; 2] = [None; 2];
        let mut seq_ctr = 0usize;
        let mut best_nd_probe: [Option<(i64, f32)>; 2] = [None; 2];
        let mut best_no_dodge = f32::INFINITY;
        let mut seen_jumps = [0u64; MAX_SHIFTS];
        let mut seen_len = 0usize;
        let mut shift_done = [false; MAX_SHIFTS];

        for &shift in shift_order.iter() {
            shift_done[(shift - min_shift) as usize] = true;
            let jump_mask = build_jump_mask(shift, horizon);
            if seen_jumps[..seen_len].contains(&jump_mask) {
                if let Some((bs, _, bc, _)) = top_dodge[0]
                    && bc < SHIFT_EARLY_EXIT_COST
                    && best_no_dodge.is_finite()
                    && bc < best_no_dodge - 5.0
                {
                    let lo_ok = bs <= min_shift || shift_done[(bs - 1 - min_shift) as usize];
                    let hi_ok = bs >= max_shift || shift_done[(bs + 1 - min_shift) as usize];
                    if lo_ok && hi_ok {
                        break;
                    }
                }
                continue;
            }
            seen_jumps[seen_len] = jump_mask;
            seen_len += 1;

            let (meta, nd_cost) = env.build_no_dodge_path::<true>(
                scratch,
                ball_parked,
                &mut ball_cache,
                &mut no_jump_probe,
                &mut bufs,
                jump_mask,
            );
            if nd_cost.is_finite() {
                if nd_cost < best_no_dodge {
                    best_no_dodge = nd_cost;
                }
                match best_nd_probe[0] {
                    None => best_nd_probe[0] = Some((shift, nd_cost)),
                    Some(n0) if nd_cost < n0.1 => {
                        best_nd_probe[1] = Some(n0);
                        best_nd_probe[0] = Some((shift, nd_cost));
                    }
                    Some(_) if best_nd_probe[1].is_none_or(|n1| nd_cost < n1.1) => {
                        best_nd_probe[1] = Some((shift, nd_cost));
                    }
                    _ => {}
                }
            }

            let mut eval_press = |press: usize| -> f32 {
                let cost = env.eval_press::<true>(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &bufs,
                    &meta,
                    jump_mask,
                    press,
                );
                if cost.is_finite() {
                    let seq = seq_ctr;
                    seq_ctr += 1;
                    let cand = (shift, press as i64, cost, seq);
                    match top_dodge[0] {
                        None => top_dodge[0] = Some(cand),
                        Some(t0) if cost < t0.2 - 1e-4 => {
                            top_dodge[1] = Some(t0);
                            top_dodge[0] = Some(cand);
                        }
                        Some(t0)
                            if (t0.0, t0.1) != (cand.0, cand.1)
                                && top_dodge[1].is_none_or(|t1| cost < t1.2 - 1e-4) =>
                        {
                            top_dodge[1] = Some(cand);
                        }
                        _ => {}
                    }
                }
                cost
            };

            if press_hi_u - press_lo_u < 6 {
                for p in press_lo_u..=press_hi_u {
                    let _ = eval_press(p);
                }
            } else {
                let mut p_done = [false; MAX_FLIP_STATES];
                let mut p_costs = [f32::INFINITY; MAX_FLIP_STATES];
                let press_pref = (act_start + shift - t_a).clamp(press_lo, press_hi) as usize;
                let c_pref = eval_press(press_pref);
                p_costs[press_pref] = c_pref;
                p_done[press_pref] = true;
                let mut shift_best = if c_pref.is_finite() {
                    c_pref
                } else {
                    f32::INFINITY
                };
                for d in 1..=2 {
                    for p in [
                        press_pref.checked_sub(d).filter(|&v| v >= press_lo_u),
                        press_pref.checked_add(d).filter(|&v| v <= press_hi_u),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if !p_done[p] {
                            let c = eval_press(p);
                            p_costs[p] = c;
                            p_done[p] = true;
                            if c.is_finite() && c < shift_best {
                                shift_best = c;
                            }
                        }
                    }
                }
                if shift_best < PRESS_EARLY_EXIT_COST {
                    if let Some(edge_l) = press_pref.checked_sub(2).filter(|&v| v >= press_lo_u)
                        && p_costs[edge_l].is_finite()
                        && p_costs[edge_l] <= shift_best + 1e-4
                        && p_costs[edge_l] < p_costs[edge_l + 1] - 1e-4
                        && let Some(ext) = edge_l.checked_sub(1).filter(|&v| v >= press_lo_u)
                        && !p_done[ext]
                    {
                        let c = eval_press(ext);
                        if c.is_finite() && c < shift_best {
                            shift_best = c;
                        }
                    }
                    if let Some(edge_r) = press_pref.checked_add(2).filter(|&v| v <= press_hi_u)
                        && p_costs[edge_r].is_finite()
                        && p_costs[edge_r] <= shift_best + 1e-4
                        && p_costs[edge_r] < p_costs[edge_r - 1] - 1e-4
                        && let Some(ext) = edge_r.checked_add(1).filter(|&v| v <= press_hi_u)
                        && !p_done[ext]
                    {
                        let _ = eval_press(ext);
                    }
                } else {
                    sweep_stride2_usize(
                        press_lo_u,
                        press_hi_u,
                        press_pref,
                        &mut p_done,
                        &mut p_costs,
                        eval_press,
                    );
                }
            }

            if let Some((bs, _, bc, _)) = top_dodge[0]
                && bc < SHIFT_EARLY_EXIT_COST
                && best_no_dodge.is_finite()
                && bc < best_no_dodge - 5.0
            {
                let lo_ok = bs <= min_shift || shift_done[(bs - 1 - min_shift) as usize];
                let hi_ok = bs >= max_shift || shift_done[(bs + 1 - min_shift) as usize];
                if lo_ok && hi_ok {
                    break;
                }
            }
        }
        // Verify winning probe `(shift, press)` candidates strictly with exact `PROBE = false`
        // (`NoJumpCache<false>`, `step_tick`, and exact `first_err` / `has_jumped` / ground guards).
        if let Some(t0) = top_dodge[0]
            && t0.2 < best_no_dodge + 0.5
        {
            let mut verify = top_dodge;
            if let (Some(a), Some(b)) = (verify[0], verify[1])
                && b.3 < a.3
            {
                verify.swap(0, 1);
            }
            let mut exact_best: Option<(i64, i64, f32)> = None;
            let mut exact_best_no_dodge = f32::INFINITY;
            let mut checked_nd_shifts = [None::<i64>; 2];
            let mut checked_nd_len = 0usize;
            let mut cached_shift: Option<(i64, u64, PathMeta<false>)> = None;
            for (cand_shift, cand_press, _, _) in verify.into_iter().flatten() {
                let (mask, meta) = match cached_shift {
                    Some((s, m, meta)) if s == cand_shift => (m, meta),
                    _ => {
                        let m = build_jump_mask(cand_shift, horizon);
                        let (meta, nd_exact) = env.build_no_dodge_path::<false>(
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &mut no_jump,
                            &mut bufs,
                            m,
                        );
                        if nd_exact < exact_best_no_dodge {
                            exact_best_no_dodge = nd_exact;
                        }
                        if checked_nd_len < 2 {
                            checked_nd_shifts[checked_nd_len] = Some(cand_shift);
                            checked_nd_len += 1;
                        }
                        cached_shift = Some((cand_shift, m, meta));
                        (m, meta)
                    }
                };
                let c_exact = env.eval_press::<false>(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &bufs,
                    &meta,
                    mask,
                    cand_press as usize,
                );
                if c_exact.is_finite() && exact_best.is_none_or(|(_, _, c)| c_exact < c - 1e-4) {
                    exact_best = Some((cand_shift, cand_press, c_exact));
                }
            }
            if let Some((shift, press, best_cost)) = exact_best {
                for (nd_shift, _) in best_nd_probe.into_iter().flatten() {
                    if checked_nd_shifts[..checked_nd_len].contains(&Some(nd_shift)) {
                        continue;
                    }
                    let m = build_jump_mask(nd_shift, horizon);
                    let (_, nd_exact) = env.build_no_dodge_path::<false>(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        &mut no_jump,
                        &mut bufs,
                        m,
                    );
                    if nd_exact < exact_best_no_dodge {
                        exact_best_no_dodge = nd_exact;
                    }
                }
                if best_cost < exact_best_no_dodge - 1.0 {
                    chosen = Some((second_idx, shift, press, best_cost));
                    break;
                }
            }
        }
    }
    let (second_idx, shift, mut press, coarse_cost) = chosen?;
    let (last_frame, t_c, target_pos, target_vel, target_ang) = fresh[second_idx];
    let ticks_ac = t_c - t_a;
    let horizon = ticks_ac as usize;
    let base_ctls = &base_ctls_all[..horizon];
    let (lo_b, hi_b) = (
        (frame_tick_b - gap_b).max(1),
        frame_tick_b.min(ticks_ac - 1),
    );
    let fit_first_tick = ctx.dodge_first_update_tick
        && (frame_b >= activation_frame || !first_is_chained)
        && lo_b <= hi_b;
    let score_first =
        ctx.fit_on_next_update && (fit_first_tick || (ticks_ab >= 1 && ticks_ab < ticks_ac));
    let err_spec = FirstErrSpec {
        score_first,
        fit_first_tick,
        lo_u: lo_b as usize,
        hi_u: hi_b as usize,
        tb_u: ticks_ab as usize,
        pos_b,
        vel_b,
    };
    let mut jump_mask = build_jump_mask(shift, horizon);
    // Locally refine `(jump_start, hold_ticks, press)` independently of the coarse counter width so
    // an even-step or 1-frame jump pulse does not truncate jump hold force before the flip.
    // Screen candidates with `PROBE = true`, then verify the top-2 winners with exact `PROBE = false`.
    // Since `cost >= 0.0` and exact acceptance requires `cost < coarse_cost - 0.5`, skip when `coarse_cost <= 0.5`.
    let mut press_u = press as usize;
    if coarse_cost > 0.5
        && let Some(first_jump) = (1..press_u).find(|&s| jump_bit(jump_mask, s - 1))
    {
        const REF_PROBE_MARGIN: f32 = 0.25;
        let probe_accept_floor = coarse_cost - 0.5 + REF_PROBE_MARGIN;
        let ref_env = FlipEnv {
            state,
            ball,
            near_ball,
            now_tick,
            horizon,
            base_ctls,
            base_ctls_all: &base_ctls_all[..max_horizon],
            hitbox_cfg,
            fast_cfg: &fast_cfg,
            world,
            fast_init,
            can_boost,
            pitch,
            yaw,
            target_pos,
            target_vel,
            err_spec,
        };
        type RefCand = (usize, usize, usize, f32, usize);
        let mut top_ref: [Option<RefCand>; 2] = [None; 2];
        let mut ref_seq = 0usize;
        let record_ref = |top: &mut [Option<RefCand>; 2],
                          seq_ctr: &mut usize,
                          js: usize,
                          hl: usize,
                          pc: usize,
                          cost: f32| {
            if !cost.is_finite() || cost >= probe_accept_floor {
                return;
            }
            let seq = *seq_ctr;
            *seq_ctr += 1;
            let cand = (js, hl, pc, cost, seq);
            match top[0] {
                None => top[0] = Some(cand),
                Some(t0) if cost < t0.3 - 1e-4 => {
                    if (t0.0, t0.1, t0.2) != (cand.0, cand.1, cand.2) {
                        top[1] = Some(t0);
                    }
                    top[0] = Some(cand);
                }
                Some(t0)
                    if (t0.0, t0.1, t0.2) != (cand.0, cand.1, cand.2)
                        && top[1].is_none_or(|t1| cost < t1.3 - 1e-4) =>
                {
                    top[1] = Some(cand);
                }
                _ => {}
            }
        };

        let mut last_held: Option<(usize, PathMeta<true>)> = None;
        let js_lo = first_jump.saturating_sub(1).max(1);
        let js_hi = (first_jump + 1).min(press_u.saturating_sub(2).max(1));
        for j_start in js_lo..=js_hi {
            if press_u <= j_start + 1 {
                continue;
            }
            let Some(meta) = ref_env.fill_held::<true>(
                scratch,
                ball_parked,
                &mut ball_cache,
                &mut no_jump_probe,
                &mut bufs,
                j_start,
            ) else {
                last_held = None;
                continue;
            };
            let max_h = (press_u - 1 - j_start).min(24);
            let min_h = max_h.min(3);
            let mut eval_hold = |hold_len: usize| -> f32 {
                if let Some(cost) = ref_env.eval_triple::<true>(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &bufs,
                    &meta,
                    j_start,
                    hold_len,
                    press_u,
                ) {
                    record_ref(&mut top_ref, &mut ref_seq, j_start, hold_len, press_u, cost);
                    cost
                } else {
                    f32::INFINITY
                }
            };
            if max_h - min_h < 6 {
                for hold_len in min_h..=max_h {
                    let _ = eval_hold(hold_len);
                }
            } else {
                let mut h_done = [false; 25];
                let mut h_costs = [f32::INFINITY; 25];
                sweep_stride2_usize(min_h, max_h, min_h, &mut h_done, &mut h_costs, eval_hold);
            }
            last_held = Some((j_start, meta));
        }
        if let Some((jb, hb, pb, _, _)) = top_ref[0] {
            let meta_opt = match last_held {
                Some((j_prev, meta)) if j_prev == jb => Some(meta),
                _ => ref_env.fill_held::<true>(
                    scratch,
                    ball_parked,
                    &mut ball_cache,
                    &mut no_jump_probe,
                    &mut bufs,
                    jb,
                ),
            };
            if let Some(meta) = meta_opt {
                let p_lo = pb.saturating_sub(1).max(jb + 2);
                let p_hi = (pb + 1).min(horizon);
                for pc in p_lo..=p_hi {
                    if pc == pb {
                        continue;
                    }
                    let h_eff = hb.min(pc - 1 - jb).max(1);
                    if let Some(cost) = ref_env.eval_triple::<true>(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        &bufs,
                        &meta,
                        jb,
                        h_eff,
                        pc,
                    ) {
                        record_ref(&mut top_ref, &mut ref_seq, jb, h_eff, pc, cost);
                    }
                }
                if let Some((jb2, hb2, pb2, _, _)) = top_ref[0]
                    && pb2 != pb
                {
                    let max_h = (pb2 - 1 - jb2).min(24);
                    let h_lo = hb2.saturating_sub(3).max(max_h.min(3));
                    let h_hi = (hb2 + 3).min(max_h);
                    for hl in h_lo..=h_hi {
                        if hl == hb2 {
                            continue;
                        }
                        if let Some(cost) = ref_env.eval_triple::<true>(
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &bufs,
                            &meta,
                            jb2,
                            hl,
                            pb2,
                        ) {
                            record_ref(&mut top_ref, &mut ref_seq, jb2, hl, pb2, cost);
                        }
                    }
                }
            }
        }
        // Re-evaluate top-2 winning refined `(j_start, hold_len, press)` candidates strictly with
        // exact `PROBE = false` (`NoJumpCache<false>`, `step_tick`, and exact hard guards).
        let mut exact_ref_best: Option<(usize, usize, usize, f32)> = None;
        if top_ref[0].is_some() {
            let mut verify = top_ref;
            if let (Some(a), Some(b)) = (verify[0], verify[1])
                && b.4 < a.4
            {
                verify.swap(0, 1);
            }
            let mut cached_held: Option<(usize, PathMeta<false>)> = None;
            for (jb, hb, pb, _, _) in verify.into_iter().flatten() {
                let meta_opt = match cached_held {
                    Some((j_prev, meta)) if j_prev == jb => Some(meta),
                    _ => {
                        let m = ref_env.fill_held::<false>(
                            scratch,
                            ball_parked,
                            &mut ball_cache,
                            &mut no_jump,
                            &mut bufs,
                            jb,
                        );
                        cached_held = m.map(|meta| (jb, meta));
                        m
                    }
                };
                if let Some(meta) = meta_opt
                    && let Some(cost) = ref_env.eval_triple::<false>(
                        scratch,
                        ball_parked,
                        &mut ball_cache,
                        &bufs,
                        &meta,
                        jb,
                        hb,
                        pb,
                    )
                {
                    let thresh = exact_ref_best.map_or(coarse_cost - 0.5, |(_, _, _, c)| c - 1e-4);
                    if cost < thresh {
                        exact_ref_best = Some((jb, hb, pb, cost));
                    }
                }
            }
        }
        if let Some((jb, hb, pb, _)) = exact_ref_best {
            press_u = pb;
            press = pb as i64;
            let mut new_mask = 0u64;
            for step in 1..=horizon {
                if step >= jb && step < jb + hb && step + 1 < press_u {
                    new_mask |= 1u64 << (step - 1);
                }
            }
            jump_mask = new_mask;
        }
    }
    // Simulate the cancel-independent prefix `1..=press_u` once (reusing `bufs.car` as `pre_states`),
    // then step only `press_u + 1..=horizon` inside `refine_cancel`.
    #[derive(Clone, Copy)]
    struct PostPressFast {
        car: FastCar,
        pos: [Vec3A; MAX_FAST_BALL_STEPS + 1],
        using_exact: bool,
    }
    bufs.car.clear();
    let pre_states = &mut bufs.car;
    let mut post_press_fast: Option<PostPressFast> = None;
    let pre_no_jump = (jump_mask.trailing_zeros() as usize).min(press_u.saturating_sub(1));
    if no_jump.ensure(
        pre_no_jump,
        state,
        fast_init,
        &fast_cfg,
        world,
        &base_ctls_all[..max_horizon],
        scratch,
        ball_parked,
        &mut ball_cache,
    ) {
        let mut prefix_pos = [Vec3A::ZERO; MAX_FAST_BALL_STEPS + 1];
        pre_states.extend_from_slice(&no_jump.car[..=pre_no_jump]);
        prefix_pos[..=pre_no_jump].copy_from_slice(&no_jump.pos[..=pre_no_jump]);
        let mut prefix_using_exact = no_jump.using_exact;
        let mut fast = no_jump.fast[pre_no_jump];
        let mut fp_ok = true;
        for step_tick in (pre_no_jump + 1)..=press_u {
            let idx = step_tick - 1;
            let c = base_ctls[idx];
            let mut controls = CarControls {
                throttle: c.0,
                steer: c.1,
                handbrake: c.2,
                boost: c.3,
                jump: if step_tick + 1 == press_u {
                    false
                } else {
                    jump_bit(jump_mask, idx)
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
                    jump_bit(jump_mask, idx)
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
                    mut out: Option<&mut [(Vec3A, Vec3A); MAX_FLIP_STATES]>|
     -> CarState {
        if let Some(buf) = out.as_deref_mut() {
            for (s, st) in pre_states.iter().enumerate() {
                buf[s] = (st.phys.pos, st.phys.vel);
            }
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
                let st = fast.state();
                tail_pos[step] = st.phys.pos;
                if !ball_cache.check_step(scratch, ball_parked, &tail_pos, step, &mut using_exact) {
                    ok = false;
                    break;
                }
                if let Some(buf) = out.as_deref_mut() {
                    buf[step] = (st.phys.pos, st.phys.vel);
                }
            }
            if ok {
                return fast.into_state();
            }
        }
        if tail_start_clear {
            let mut fast = FreeAirCar::new(post_press_car, hitbox_cfg);
            let mut ok = true;
            for (off, &c) in base_ctls[press_u..horizon].iter().enumerate() {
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
                    buf[press_u + off + 1] = (fast.state.phys.pos, fast.state.phys.vel);
                }
            }
            if ok {
                return fast.state;
            }
        }
        // Fallback: replay full `1..=horizon` continuously so Bullet wheel contacts/manifolds across
        // `press_u` (wavedashes/wall-flips/ball touches) match continuous simulation bit-for-bit.
        if let Some(buf) = out.as_deref_mut() {
            buf[0] = (state.phys.pos, state.phys.vel);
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
                    jump_bit(jump_mask, idx)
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
                let st = scratch.get_car_state(0);
                buf[step_tick] = (st.phys.pos, st.phys.vel);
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
        let mut best_tick: Option<(i64, f32)> = None;
        if hi_b as usize <= press_u {
            for tb in lo_b..=hi_b {
                let error = err_at_b(&pre_states[tb as usize], pos_b, vel_b);
                if best_tick.is_none_or(|(_, e)| error < e - 1e-4) {
                    best_tick = Some((tb, error));
                }
            }
        } else {
            let mut pv_buf = [(Vec3A::ZERO, Vec3A::ZERO); MAX_FLIP_STATES];
            run_tail(
                scratch,
                ball_parked,
                &mut ball_cache,
                cancel,
                Some(&mut pv_buf),
            );
            for tb in lo_b..=hi_b {
                let (p, v) = pv_buf[tb as usize];
                let error = (p - pos_b).length() + 0.1 * (v - vel_b).length();
                if best_tick.is_none_or(|(_, e)| error < e - 1e-4) {
                    best_tick = Some((tb, error));
                }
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
    if first_limit < 1 || !(1..=first_limit).any(|step| jump_bit(jump_mask, step as usize - 1)) {
        return None;
    }
    // If the dodge fires past `frame_b` and either took >2 updates to appear or spans an unchained update at
    // or after `activation_frame`, emit only the jump schedule here so `frame_b` fits the dodge from its
    // fresh post-takeoff state (and avoids double-firing past an unchained dodge update).
    let has_unchained_between = first_unchained_after_act.is_some_and(|g| g < last_frame);
    let plan_dodge = press <= ticks_ab_eff || (second_idx == 1 && !has_unchained_between);
    let last_held = (1..press_u.saturating_sub(1))
        .rev()
        .find(|&s| jump_bit(jump_mask, s - 1))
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
        let j = step != press - 1 && jump_bit(jump_mask, step as usize - 1);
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
