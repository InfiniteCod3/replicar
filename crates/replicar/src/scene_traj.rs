//! Full-scene multi-interval open-loop trajectory refinement for contact and touch neighborhoods.
//!
//! `traj_refine.rs` runs a fast single-car arena on alone intervals (`FAR_CAR = 200 UU`, no own ball touch
//! in interval 0, no other-car ball contacts). Contact and touch neighborhoods (car-car 50/50s, bumps,
//! dribbles, shots, and close ball interactions that dominate `p90` car and ball drift across 16-120 ticks)
//! are refined here using a single reusable full-scene `Arena` (all active cars, the ball, and all 34 boost
//! pads, with cached `SceneSnap` snapshots and no `Arena::clone`).
//!
//! Hard invariants:
//! - Truth ticks (`car_updated` / `ball_ticks_since_update`) and server `body`/`boost` on update rows are
//!   never modified.
//! - Other cars remain strictly untouched (`<= 1e-4 UU`) through interval 0 `b` and non-regressing on all
//!   truth updates in `(b..=end]`.
//! - When an edit changes the ball inside `[a, b)`, non-update ball rows are propagated coherently up to the
//!   next ball truth update `b_ball` (snapping at any interior ball update without modifying it), keeping
//!   `ball` `RESTORE =1` bit-exact; pre-touch approaches enforce exact `1e-4 UU` non-disturbance through `b`.
//! - Every committed edit satisfies the strict `pareto_end0_ok`, `ground_transitions`, `strict_wall_gnd`,
//!   and full-scene 1-tick `post_boundary_internals_ok` checks at `b -> b+1`.

use std::collections::HashMap;

use glam::Vec3A;
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState, BoostPadConfig, CarControls,
    CarState, DemoMode, GameMode,
};

use crate::fast_air::ball_can_touch_any_surface;
use crate::hitbox::Hitbox;
use crate::restore;
use crate::traj_refine::{
    BALL_GUARD_DIST, BALL_RES_POS, BALL_RES_VEL, BallTarget, DISC_MAX_UPDATES, DISC_MIN_GAIN,
    DISC_MOVES, DISC_REACH, FD_STEP, FLIP_RESET_MARGIN, HIGH_ERR_POS, HIGH_ERR_ROT_RAD, MAX_DIM,
    MAX_INTERVAL_TICKS, MAX_PADS, MAX_TICK_STEP, MAX_UPDATE_STEP, MIN_ERR_GAIN, MIN_LOSS_GAIN,
    MIN_REL_GAIN, PAD_SKIP_DIST_SQ, PARETO_BOOST_STRICT, Param, SKIP_ANG_RADS, SKIP_POS_UU,
    SKIP_ROT_RAD, SKIP_VEL_TAIL_UUS, THREE_ITER_POS, THREE_ITER_ROT_RAD, TrajRefined,
    UPDATE_WEIGHTS, WindowTarget, apply_params_into, ball_body_error, ball_untouched_ok,
    body_finite, broyden_rank1_update, build_params, car_at, car_flags, comp_errors, flags,
    flip_dir_ok, ground_seq_matches, ground_transitions, has_flip_reset, has_own_ball_contact,
    huber_scale, interval_moved, interval_same_ok, min_ball_dist, no_boost_pickup,
    orig_rows_transitions, pareto_end0_ok, probe_has_zero_physics_effect, residual_12,
    rot_error_rad, rot_mat, soccar_pad_positions, solve_small, span_has_wall, state_error,
    write_interval_rows,
};

/// Full-scene multi-interval window bounds (touch / active bump windows).
const SCENE_MAX_UPDATES: usize = 5;
const SCENE_MAX_TICKS: usize = 56;
/// Tighter multi-interval window bounds for non-touch proximity windows.
const SCENE_NON_TOUCH_MAX_UPDATES: usize = 3;
const SCENE_NON_TOUCH_MAX_TICKS: usize = 36;
/// Non-touch proximity gating thresholds on pass 0.
const SCENE_NON_TOUCH_POS_UU: f32 = 0.45;
const SCENE_NON_TOUCH_VEL_TAIL_UUS: f32 = 6.0;
const SCENE_NON_TOUCH_ROT_RAD: f32 = 0.65 * std::f32::consts::PI / 180.0;
const SCENE_NON_TOUCH_BALL_WORTHY: f32 = 1.0;
/// Pass 2 error gating thresholds.
const SCENE_PASS2_POS_UU: f32 = 1.2;
const SCENE_PASS2_BALL_ERR: f32 = 2.0;
/// Discrete switch search gating thresholds on pass 0.
const SCENE_DISC_POS_UU: f32 = 1.2;
const SCENE_DISC_VEL_TAIL_UUS: f32 = 12.0;
const SCENE_DISC_BOOST_ERR: f32 = 0.15;
/// Non-touch 2nd LM iteration gating threshold and minimum iter-0 relative loss reduction.
const SCENE_NON_TOUCH_TWO_ITER_POS_UU: f32 = 1.5;
const SCENE_NON_TOUCH_ITER0_MIN_REL_DROP: f32 = 0.15;
/// Proximity thresholds selecting contact/touch neighborhoods skipped or under-modeled by single-car pass.
const SCENE_CAR_DIST: f32 = 280.0;
const BUMP_CAR_DIST: f32 = 240.0;
const SCENE_BALL_INT0_DIST: f32 = 220.0;
const SCENE_OTHER_BALL_DIST: f32 = 650.0;
/// Maximum per-update car position error tolerated inside a full-scene contact/touch window.
const SCENE_MAX_WINDOW_POS_ERR: f32 = 120.0;
/// Discrete jump edge reach inside contact/touch intervals.
const SCENE_JUMP_REACH: usize = 4;
/// Huber knee for full-scene contact/touch windows (wider so large touch/bump impulses keep strong gradient).
const SCENE_HUBER_KNEE: f32 = 36.0;
/// Ball residual weight scale relative to car targets.
const SCENE_BALL_WEIGHT: f32 = 0.85;
/// Other-car post-bump residual weight when car `p` interacts closely with another car in preview.
const SCENE_OTHER_RES_WEIGHT: f32 = 0.35;
/// Stronger residual weight for an actively bumped car `o` during in-interval bump shooting.
const SCENE_BUMP_RES_WEIGHT: f32 = 0.70;
/// Extra ticks past `b` when `w_valid == 1` to capture post-touch ball truth updates.
const TOUCH_TAIL_TICKS: usize = 16;

#[inline]
fn controls_bits_eq(a: &Controls, b: &Controls) -> bool {
    a.throttle.to_bits() == b.throttle.to_bits()
        && a.steer.to_bits() == b.steer.to_bits()
        && a.pitch.to_bits() == b.pitch.to_bits()
        && a.yaw.to_bits() == b.yaw.to_bits()
        && a.roll.to_bits() == b.roll.to_bits()
        && a.jump == b.jump
        && a.boost == b.boost
        && a.handbrake == b.handbrake
}

#[inline]
fn tapes_bits_eq(a: &[Controls], b: &[Controls]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| controls_bits_eq(x, y))
}

#[inline]
fn first_tape_diff(a: &[Controls], b: &[Controls]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| !controls_bits_eq(x, y))
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[inline]
fn ensure_snap_slot(snaps: &mut Vec<ArenaSnapshot>, idx: usize) -> &mut ArenaSnapshot {
    if idx >= snaps.len() {
        snaps.resize_with(idx + 1, ArenaSnapshot::new);
    }
    &mut snaps[idx]
}

#[derive(Default)]
struct ExactSpanRoll {
    balls: Vec<BallState>,
    car_p_0: Vec<CarState>,
    /// Flattened `len * players` car states (`step * players + pl`).
    cars_steps: Vec<CarState>,
    players: usize,
}

impl ExactSpanRoll {
    #[inline]
    fn step_count(&self) -> usize {
        self.balls.len()
    }

    #[inline]
    fn car(&self, step: usize, pl: usize) -> &CarState {
        &self.cars_steps[step * self.players + pl]
    }
}

struct SceneSnap {
    cars: Vec<(CarState, Option<u64>)>,
    sim_tick: u64,
    ball: BallState,
    pads: [f32; MAX_PADS],
    n_pads: usize,
    use_pads: bool,
    ball_parkable: bool,
    active_mask: u16,
    other_controls: Vec<Vec<CarControls>>,
}

impl Default for SceneSnap {
    fn default() -> Self {
        Self {
            cars: Vec::new(),
            sim_tick: 0,
            ball: BallState::default(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            ball_parkable: false,
            active_mask: 0,
            other_controls: Vec::new(),
        }
    }
}

impl SceneSnap {
    #[inline]
    fn is_active(&self, pl: usize) -> bool {
        pl < 16 && (self.active_mask & (1u16 << pl)) != 0
    }
}

/// Reusable per-tick `ArenaSnapshot` prefix cache (zero heap allocations after warmup).
#[derive(Default)]
struct ScenePrefixCache {
    /// Arena state immediately before stepping tick `start_step + slot`.
    /// Never cleared so inner `Vec` capacities stay allocated across windows.
    snaps: Vec<ArenaSnapshot>,
    start_step: usize,
    valid_snaps: usize,
    tape: Vec<Controls>,
    car_p: Vec<CarState>,
    ball: Vec<BallState>,
    other_end0: Vec<CarState>,
    other_states: Vec<CarState>,
    active_mask: u16,
    use_pads: bool,
    ball_parked: bool,
    l0: usize,
    steps: usize,
    p: usize,
}

impl ScenePrefixCache {
    #[inline]
    fn truncate(&mut self, steps: usize, keep_others: usize) {
        self.steps = steps;
        self.valid_snaps = self.valid_snaps.min(steps.saturating_sub(self.start_step));
        self.tape.truncate(steps);
        self.car_p.truncate(steps);
        self.ball.truncate(steps);
        self.other_states.truncate(keep_others);
    }
}

#[inline]
fn parked_ball() -> BallState {
    let mut b = BallState::default();
    b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
    b
}

struct SubsetArena {
    arena_pads: Option<Arena>,
    arena_nopads: Arena,
    tick_pads: u64,
    tick_nopads: u64,
    pads_ball_parked: bool,
    nopads_ball_parked: bool,
    local_to_global: Vec<usize>,
    global_to_local: [u8; 16],
}

impl SubsetArena {
    fn new(mask: u16, hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        let mut cfg_np = ArenaConfig::new(GameMode::Soccar);
        cfg_np.mem_weight_mode = ArenaMemWeightMode::Balanced;
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        cfg_np.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena_nopads.step_tick();
        }
        let mut local_to_global = Vec::new();
        let mut global_to_local = [u8::MAX; 16];
        for (pl, (&hb, &team)) in hitboxes.iter().zip(teams).enumerate() {
            if pl >= 16 || (mask & (1u16 << pl)) == 0 {
                continue;
            }
            let rs_team = match team {
                Team::Blue => rocketsim::Team::Blue,
                Team::Orange => rocketsim::Team::Orange,
            };
            let local_idx = local_to_global.len();
            arena_nopads.add_car(rs_team, hb.config());
            local_to_global.push(pl);
            global_to_local[pl] = local_idx as u8;
        }
        Self {
            arena_pads: None,
            arena_nopads,
            tick_pads: restore::EXTRA_HIT_WARMUP_TICKS,
            tick_nopads: restore::EXTRA_HIT_WARMUP_TICKS,
            pads_ball_parked: false,
            nopads_ball_parked: false,
            local_to_global,
            global_to_local,
        }
    }

    fn ensure_pads(&mut self, hitboxes: &[Hitbox], teams: &[Team]) -> (&mut Arena, &mut u64) {
        let l2g = &self.local_to_global;
        let arena = self.arena_pads.get_or_insert_with(|| {
            let mut config = ArenaConfig::new(GameMode::Soccar);
            config.mem_weight_mode = ArenaMemWeightMode::Balanced;
            config.mutators.demo_mode = DemoMode::Disabled;
            let mut arena = Arena::new_with_config(config);
            for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
                arena.step_tick();
            }
            for &pl in l2g {
                let rs_team = match teams[pl] {
                    Team::Blue => rocketsim::Team::Blue,
                    Team::Orange => rocketsim::Team::Orange,
                };
                arena.add_car(rs_team, hitboxes[pl].config());
            }
            arena
        });
        (arena, &mut self.tick_pads)
    }
}

struct OtherTarget {
    player: usize,
    idx: usize,
    car: Car,
    pos: Vec3A,
    vel: Vec3A,
    base_state: CarState,
    base_err: f32,
    base_flags: ([bool; 3], bool, bool),
    in_b_other: bool,
    include_in_res: bool,
}

struct SceneBallTarget {
    target: BallTarget,
    base_pos_err: f32,
    base_vel_err: f32,
    base_ang_err: f32,
    base_err: f32,
    in_b_ball: bool,
    active_in_res: bool,
}

struct SelectedArena<'a> {
    arena: &'a mut Arena,
    tick: &'a mut u64,
    ball_parked: Option<&'a mut bool>,
    l2g: Option<&'a [usize]>,
    g2l: [u8; 16],
    players: usize,
}

impl SelectedArena<'_> {
    fn seed(&mut self, snap: &SceneSnap) -> bool {
        *self.tick = self.arena.tick_count();
        if snap.use_pads {
            self.arena.reset_boost_pad_car_samples();
        }
        self.arena.clear_persistent_manifolds();
        if let Some(l2g) = self.l2g {
            let ball_parked = self.ball_parked.as_deref_mut().expect("subset ball_parked");
            if snap.ball_parkable {
                if !*ball_parked {
                    self.arena.set_ball_state(parked_ball());
                    self.arena.sleep_ball();
                    *ball_parked = true;
                }
            } else {
                self.arena.set_ball_state(snap.ball);
                if *ball_parked {
                    *ball_parked = false;
                    for local_i in 0..l2g.len() {
                        self.arena.refresh_car_contact_state(local_i);
                    }
                }
            }
            for (local_i, &pl) in l2g.iter().enumerate() {
                let (mut state, age) = snap.cars[pl];
                state.last_extra_hit_tick = age.and_then(|a| self.tick.checked_sub(a));
                self.arena.reset_car_transient_contacts(local_i);
                self.arena.seed_car_state(local_i, state);
            }
            for local_i in 0..l2g.len() {
                self.arena.refresh_car_sticky_gate(local_i);
            }
        } else {
            for (pl, &(mut state, age)) in snap.cars.iter().enumerate() {
                state.last_extra_hit_tick = age.and_then(|a| self.tick.checked_sub(a));
                self.arena.reset_car_transient_contacts(pl);
                self.arena.seed_car_state(pl, state);
            }
            self.arena.set_ball_state(snap.ball);
            for pl in 0..snap.cars.len() {
                self.arena.refresh_car_sticky_gate(pl);
            }
        }
        if snap.use_pads {
            for (idx, &cd) in snap.pads[..snap.n_pads].iter().enumerate() {
                self.arena.set_boost_pad_cooldown_fast(idx, cd);
            }
        }
        self.ball_parked.as_deref().copied().unwrap_or(false)
    }

    #[inline]
    fn restore(&mut self, arena_snap: &ArenaSnapshot, ball_parked: bool) {
        self.arena.restore_snapshot(arena_snap);
        *self.tick = self.arena.tick_count();
        if let Some(bp) = self.ball_parked.as_deref_mut() {
            *bp = ball_parked;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_range<const PROBE: bool, F>(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        from_step: usize,
        to_step: usize,
        l0: usize,
        other_targets: &[OtherTarget],
        ot_cursor: &mut usize,
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut [CarState],
        early_stop: bool,
        mut check_l0: F,
        mut save_snaps: Option<(&mut Vec<ArenaSnapshot>, usize, usize)>,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        if let Some(l2g) = self.l2g {
            let local_p = usize::from(self.g2l[p]);
            for (offset, c_p) in tape_p[from_step..to_step].iter().enumerate() {
                let step = from_step + offset;
                for (local_i, &pl) in l2g.iter().enumerate() {
                    let ctrl = if pl == p {
                        restore::controls(c_p)
                    } else {
                        snap.other_controls[pl][step]
                    };
                    self.arena.set_car_controls(local_i, ctrl);
                }
                if PROBE {
                    self.arena.step_tick_probe();
                } else {
                    self.arena.step_tick();
                }
                *self.tick += 1;
                let dst_tick = snap.sim_tick + step as u64 + 1;
                let mut st_p = *self.arena.get_car_state(local_p);
                st_p.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st_p.last_extra_hit_tick,
                    *self.tick,
                    dst_tick,
                    snap.cars[p].0.last_extra_hit_tick,
                );
                car_p_out.push(st_p);
                let bs = *self.arena.get_ball_state();
                ball_out.push(bs);
                if step + 1 == l0 {
                    for pl in 0..self.players {
                        let li = self.g2l[pl];
                        if li == u8::MAX {
                            other_end0_out.push(CarState::DEFAULT);
                        } else {
                            let mut st_pl = *self.arena.get_car_state(usize::from(li));
                            st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                                st_pl.last_extra_hit_tick,
                                *self.tick,
                                dst_tick,
                                snap.cars[pl].0.last_extra_hit_tick,
                            );
                            other_end0_out.push(st_pl);
                        }
                    }
                    if early_stop && !check_l0(&car_p_out[..l0], &bs, other_end0_out) {
                        return false;
                    }
                }
                while *ot_cursor < other_targets.len() && other_targets[*ot_cursor].idx == step {
                    let pl = other_targets[*ot_cursor].player;
                    let li = self.g2l[pl];
                    if li != u8::MAX {
                        let mut st_pl = *self.arena.get_car_state(usize::from(li));
                        st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                            st_pl.last_extra_hit_tick,
                            *self.tick,
                            dst_tick,
                            snap.cars[pl].0.last_extra_hit_tick,
                        );
                        other_states_out[*ot_cursor] = st_pl;
                    }
                    *ot_cursor += 1;
                }
                if let Some((snaps, start_step, save_end)) = save_snaps.as_mut()
                    && step + 1 < *save_end
                {
                    self.arena
                        .save_snapshot(ensure_snap_slot(snaps, step + 1 - *start_step));
                }
            }
        } else {
            for (offset, c_p) in tape_p[from_step..to_step].iter().enumerate() {
                let step = from_step + offset;
                for pl in 0..self.players {
                    let ctrl = if pl == p {
                        restore::controls(c_p)
                    } else {
                        snap.other_controls[pl][step]
                    };
                    self.arena.set_car_controls(pl, ctrl);
                }
                if PROBE {
                    self.arena.step_tick_probe();
                } else {
                    self.arena.step_tick();
                }
                *self.tick += 1;
                let dst_tick = snap.sim_tick + step as u64 + 1;
                let mut st_p = *self.arena.get_car_state(p);
                st_p.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st_p.last_extra_hit_tick,
                    *self.tick,
                    dst_tick,
                    snap.cars[p].0.last_extra_hit_tick,
                );
                car_p_out.push(st_p);
                let bs = *self.arena.get_ball_state();
                ball_out.push(bs);
                if step + 1 == l0 {
                    for pl in 0..self.players {
                        let mut st_pl = *self.arena.get_car_state(pl);
                        st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                            st_pl.last_extra_hit_tick,
                            *self.tick,
                            dst_tick,
                            snap.cars[pl].0.last_extra_hit_tick,
                        );
                        other_end0_out.push(st_pl);
                    }
                    if early_stop && !check_l0(&car_p_out[..l0], &bs, other_end0_out) {
                        return false;
                    }
                }
                while *ot_cursor < other_targets.len() && other_targets[*ot_cursor].idx == step {
                    let pl = other_targets[*ot_cursor].player;
                    let mut st_pl = *self.arena.get_car_state(pl);
                    st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                        st_pl.last_extra_hit_tick,
                        *self.tick,
                        dst_tick,
                        snap.cars[pl].0.last_extra_hit_tick,
                    );
                    other_states_out[*ot_cursor] = st_pl;
                    *ot_cursor += 1;
                }
                if let Some((snaps, start_step, save_end)) = save_snaps.as_mut()
                    && step + 1 < *save_end
                {
                    self.arena
                        .save_snapshot(ensure_snap_slot(snaps, step + 1 - *start_step));
                }
            }
        }
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn select_arena<'a>(
    full_pads: &'a mut Arena,
    full_nopads: &'a mut Arena,
    tick_pads: &'a mut u64,
    tick_nopads: &'a mut u64,
    subsets: &'a mut HashMap<u16, SubsetArena>,
    hitboxes: &[Hitbox],
    teams: &[Team],
    players: usize,
    active_mask: u16,
    use_pads: bool,
) -> SelectedArena<'a> {
    let all_mask: u16 = if players <= 16 {
        ((1u32 << players) - 1) as u16
    } else {
        u16::MAX
    };
    if players <= 16 && active_mask != all_mask && active_mask != 0 {
        let sub = subsets
            .entry(active_mask)
            .or_insert_with(|| SubsetArena::new(active_mask, hitboxes, teams));
        if use_pads && sub.arena_pads.is_none() {
            sub.ensure_pads(hitboxes, teams);
        }
        let g2l = sub.global_to_local;
        let l2g: &'a [usize] = &sub.local_to_global;
        let (arena, tick, ball_parked) = if use_pads {
            (
                sub.arena_pads.as_mut().expect("ensured"),
                &mut sub.tick_pads,
                &mut sub.pads_ball_parked,
            )
        } else {
            (
                &mut sub.arena_nopads,
                &mut sub.tick_nopads,
                &mut sub.nopads_ball_parked,
            )
        };
        SelectedArena {
            arena,
            tick,
            ball_parked: Some(ball_parked),
            l2g: Some(l2g),
            g2l,
            players,
        }
    } else {
        let (arena, tick) = if use_pads {
            (full_pads, tick_pads)
        } else {
            (full_nopads, tick_nopads)
        };
        SelectedArena {
            arena,
            tick,
            ball_parked: None,
            l2g: None,
            g2l: [0; 16],
            players,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn roll_from_cache_guarded<const PROBE: bool, F>(
    sel: &mut SelectedArena<'_>,
    cache: &ScenePrefixCache,
    snap: &SceneSnap,
    p: usize,
    tape_p: &[Controls],
    l0: usize,
    other_targets: &[OtherTarget],
    car_p_out: &mut Vec<CarState>,
    ball_out: &mut Vec<BallState>,
    other_end0_out: &mut Vec<CarState>,
    other_states_out: &mut Vec<CarState>,
    use_guard: bool,
    mut check_l0: F,
) -> bool
where
    F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
{
    let len = tape_p.len();
    debug_assert_eq!(cache.active_mask, snap.active_mask);
    debug_assert_eq!(cache.use_pads, snap.use_pads);
    debug_assert_eq!(cache.l0, l0);
    debug_assert_eq!(cache.p, p);
    debug_assert!(len <= cache.steps);
    if len == 0 {
        car_p_out.clear();
        ball_out.clear();
        other_end0_out.clear();
        other_states_out.clear();
        return true;
    }
    let early_stop = use_guard && l0 > 0 && l0 < len;
    let raw_diff = first_tape_diff(&cache.tape[..len], tape_p);
    if raw_diff == len {
        car_p_out.clear();
        car_p_out.extend_from_slice(&cache.car_p[..len]);
        ball_out.clear();
        ball_out.extend_from_slice(&cache.ball[..len]);
        other_end0_out.clear();
        if l0 > 0 && len >= l0 {
            other_end0_out.extend_from_slice(&cache.other_end0);
            if early_stop && !check_l0(&car_p_out[..l0], &ball_out[l0 - 1], other_end0_out) {
                return false;
            }
        }
        let copy_n = other_targets.len().min(cache.other_states.len());
        other_states_out.clear();
        other_states_out.extend_from_slice(&cache.other_states[..copy_n]);
        other_states_out.resize(other_targets.len(), CarState::DEFAULT);
        return true;
    }
    if raw_diff < cache.start_step || cache.valid_snaps == 0 {
        return false;
    }
    let resume_step = raw_diff.min(cache.start_step + cache.valid_snaps - 1);
    car_p_out.clear();
    car_p_out.extend_from_slice(&cache.car_p[..resume_step]);
    ball_out.clear();
    ball_out.extend_from_slice(&cache.ball[..resume_step]);
    other_end0_out.clear();
    if l0 > 0 && resume_step >= l0 {
        other_end0_out.extend_from_slice(&cache.other_end0);
        if early_stop && !check_l0(&car_p_out[..l0], &ball_out[l0 - 1], other_end0_out) {
            return false;
        }
    }
    let mut ot_cursor = other_targets.partition_point(|ot| ot.idx < resume_step);
    other_states_out.clear();
    other_states_out.extend_from_slice(&cache.other_states[..ot_cursor]);
    other_states_out.resize(other_targets.len(), CarState::DEFAULT);

    sel.restore(
        &cache.snaps[resume_step - cache.start_step],
        cache.ball_parked,
    );
    sel.step_range::<PROBE, _>(
        snap,
        p,
        tape_p,
        resume_step,
        len,
        l0,
        other_targets,
        &mut ot_cursor,
        car_p_out,
        ball_out,
        other_end0_out,
        other_states_out,
        early_stop,
        check_l0,
        None,
    )
}

pub(crate) struct SceneTrajArena {
    arena: Arena,
    arena_nopads: Arena,
    hitboxes: Vec<Hitbox>,
    teams: Vec<Team>,
    subsets: HashMap<u16, SubsetArena>,
    players: usize,
    tick: u64,
    tick_nopads: u64,
    pad_positions: &'static [Vec3A],
    n_pads: usize,
    exact_cache: ScenePrefixCache,
    probe_cache: ScenePrefixCache,
    boundary_snap: ArenaSnapshot,
    scratch_states: Vec<CarState>,
    scratch_ctrls: Vec<CarControls>,
    scratch_hits: Vec<Option<u64>>,
}

impl SceneTrajArena {
    pub(crate) fn new(hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        let mut config = ArenaConfig::new(GameMode::Soccar);
        config.mem_weight_mode = ArenaMemWeightMode::Balanced;
        config.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(config);
        let mut cfg_np = ArenaConfig::new(GameMode::Soccar);
        cfg_np.mem_weight_mode = ArenaMemWeightMode::Balanced;
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        cfg_np.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
            arena_nopads.step_tick();
        }
        for (&hitbox, &team) in hitboxes.iter().zip(teams) {
            let rs_team = match team {
                Team::Blue => rocketsim::Team::Blue,
                Team::Orange => rocketsim::Team::Orange,
            };
            let hcfg = hitbox.config();
            arena.add_car(rs_team, hcfg);
            arena_nopads.add_car(rs_team, hcfg);
        }
        let pad_positions = soccar_pad_positions();
        let n_pads = arena.num_boost_pads().min(MAX_PADS);
        let players = hitboxes.len();
        Self {
            arena,
            arena_nopads,
            hitboxes: hitboxes.to_vec(),
            teams: teams.to_vec(),
            subsets: HashMap::new(),
            players,
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            tick_nopads: restore::EXTRA_HIT_WARMUP_TICKS,
            pad_positions,
            n_pads,
            exact_cache: ScenePrefixCache::default(),
            probe_cache: ScenePrefixCache::default(),
            boundary_snap: ArenaSnapshot::new(),
            scratch_states: Vec::with_capacity(players),
            scratch_ctrls: Vec::with_capacity(players),
            scratch_hits: Vec::with_capacity(players),
        }
    }

    fn fill_snap_from_frame(
        &self,
        frames: &[Frame],
        from: usize,
        p: usize,
        steps: usize,
        out: &mut SceneSnap,
    ) -> bool {
        let Some(fr0) = frames.get(from) else {
            return false;
        };
        if from + steps >= frames.len() {
            return false;
        }
        let all_mask: u16 = if self.players <= 16 {
            ((1u32 << self.players) - 1) as u16
        } else {
            u16::MAX
        };
        let max_dt = steps as f32 / 120.0 + 0.10;
        let mut avail_pad_mask = 0u64;
        for idx in 0..self.n_pads.min(64) {
            if fr0.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0) <= max_dt {
                avail_pad_mask |= 1u64 << idx;
            }
        }
        let (active_mask, use_pads) = if self.players <= 16 && self.players > 1 {
            const BALL_LINK_DIST_SQ: f32 = 650.0 * 650.0;
            const CAR_LINK_DIST_SQ: f32 = 550.0 * 550.0;
            let mut near_ball = [false; 16];
            let mut pad_masks = [0u64; 16];
            for r in from..=from + steps {
                let fr = &frames[r];
                let bpos = Vec3A::from(fr.state.ball.body.position);
                for bc in &fr.game.ball_contacts {
                    if let Some(pl) = bc.player
                        && (pl as usize) < self.players
                    {
                        near_ball[pl as usize] = true;
                    }
                }
                for pl in 0..self.players {
                    let Some(c) = car_at(frames, r, pl) else {
                        continue;
                    };
                    let pos = Vec3A::from(c.body.position);
                    if pos.distance_squared(bpos) < BALL_LINK_DIST_SQ {
                        near_ball[pl] = true;
                    }
                    if avail_pad_mask != 0 && pos.z <= 440.0 {
                        let mut m = avail_pad_mask & !pad_masks[pl];
                        while m != 0 {
                            let idx = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if pos.distance_squared(self.pad_positions[idx]) < PAD_SKIP_DIST_SQ {
                                pad_masks[pl] |= 1u64 << idx;
                            }
                        }
                    }
                }
            }
            let mut mask: u16 = 1u16 << p;
            loop {
                let mut added = false;
                let mut active_ball = false;
                let mut active_pads = 0u64;
                for a_pl in 0..self.players {
                    if (mask & (1u16 << a_pl)) != 0 {
                        active_ball |= near_ball[a_pl];
                        active_pads |= pad_masks[a_pl];
                    }
                }
                for pl in 0..self.players {
                    if (mask & (1u16 << pl)) != 0 {
                        continue;
                    }
                    let linked = (active_ball && near_ball[pl])
                        || (pad_masks[pl] & active_pads) != 0
                        || (from..=from + steps).any(|r| {
                            let Some(co) = car_at(frames, r, pl) else {
                                return false;
                            };
                            let po = Vec3A::from(co.body.position);
                            (0..self.players).any(|a_pl| {
                                (mask & (1u16 << a_pl)) != 0
                                    && car_at(frames, r, a_pl).is_some_and(|ca| {
                                        po.distance_squared(Vec3A::from(ca.body.position))
                                            < CAR_LINK_DIST_SQ
                                    })
                            })
                        });
                    if linked {
                        mask |= 1u16 << pl;
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
            let mut final_pads = 0u64;
            for a_pl in 0..self.players {
                if (mask & (1u16 << a_pl)) != 0 {
                    final_pads |= pad_masks[a_pl];
                }
            }
            (mask, final_pads != 0)
        } else {
            let up = avail_pad_mask != 0
                && (from..=from + steps).any(|r| {
                    (0..self.players).any(|pl| {
                        car_at(frames, r, pl).is_some_and(|c| {
                            let pos = Vec3A::from(c.body.position);
                            if pos.z > 440.0 {
                                return false;
                            }
                            let mut m = avail_pad_mask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if pos.distance_squared(self.pad_positions[idx]) < PAD_SKIP_DIST_SQ
                                {
                                    return true;
                                }
                            }
                            false
                        })
                    })
                });
            (all_mask, up)
        };

        out.cars.clear();
        for pl in 0..self.players {
            let Some(car_row) = car_at(frames, from, pl) else {
                return false;
            };
            if self.players <= 16 && (active_mask & (1u16 << pl)) == 0 {
                out.cars.push((CarState::DEFAULT, None));
                continue;
            }
            let Ok(state) = restore::car_state(car_row) else {
                return false;
            };
            let age = state
                .last_extra_hit_tick
                .and_then(|t| fr0.sim_tick.checked_sub(t));
            out.cars.push((state, age));
        }
        let ball = BallState {
            phys: restore::phys(&fr0.state.ball.body),
            tick_count_since_kickoff: fr0.state.ball.ticks_since_kickoff,
            ..BallState::default()
        };
        let ball_parkable = min_ball_dist(frames, p, from, from + steps) >= BALL_GUARD_DIST
            && !has_own_ball_contact(frames, p, from, from + steps)
            && (0..self.players).all(|pl| {
                (self.players <= 16 && (active_mask & (1u16 << pl)) == 0)
                    || !ball_can_touch_any_surface(&out.cars[pl].0, &ball, steps, true, true)
            });
        if use_pads {
            for (idx, slot) in out.pads.iter_mut().take(self.n_pads).enumerate() {
                *slot = fr0.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0);
            }
        }
        if out.other_controls.len() != self.players {
            out.other_controls.resize_with(self.players, Vec::new);
        }
        for (pl, slot) in out.other_controls.iter_mut().enumerate() {
            slot.clear();
            if pl == p || (self.players <= 16 && (active_mask & (1u16 << pl)) == 0) {
                continue;
            }
            slot.reserve(steps);
            for step in 0..steps {
                let Some(c) = car_at(frames, from + step, pl) else {
                    return false;
                };
                slot.push(restore::controls(&c.controls));
            }
        }
        out.sim_tick = fr0.sim_tick;
        out.ball = ball;
        out.n_pads = self.n_pads;
        out.use_pads = use_pads;
        out.ball_parkable = ball_parkable;
        out.active_mask = active_mask;
        true
    }

    /// Seeds the target arena once for `snap`, rolls `tape_p` with exact `step_tick()`,
    /// and captures reusable per-tick `ArenaSnapshot`s (`0..tape_p.len()`) in `exact_cache`.
    #[allow(clippy::too_many_arguments)]
    fn seed_and_cache_exact(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut Vec<CarState>,
    ) {
        let len = tape_p.len();
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        let ball_parked = sel.seed(snap);
        let ec = &mut self.exact_cache;
        ec.start_step = 0;
        ec.valid_snaps = len;
        ec.active_mask = snap.active_mask;
        ec.use_pads = snap.use_pads;
        ec.ball_parked = ball_parked;
        ec.l0 = l0;
        ec.steps = len;
        ec.p = p;
        ec.tape.clear();
        ec.tape.extend_from_slice(tape_p);
        ec.car_p.clear();
        ec.ball.clear();
        ec.other_end0.clear();
        ec.other_states.clear();
        ec.other_states
            .resize(other_targets.len(), CarState::DEFAULT);
        if len > 0 {
            sel.arena.save_snapshot(ensure_snap_slot(&mut ec.snaps, 0));
            let mut ot_cursor = 0usize;
            let _ = sel.step_range::<false, _>(
                snap,
                p,
                &ec.tape[..len],
                0,
                len,
                l0,
                other_targets,
                &mut ot_cursor,
                &mut ec.car_p,
                &mut ec.ball,
                &mut ec.other_end0,
                &mut ec.other_states,
                false,
                |_, _, _| true,
                Some((&mut ec.snaps, 0, len)),
            );
        }
        car_p_out.clear();
        car_p_out.extend_from_slice(&ec.car_p);
        ball_out.clear();
        ball_out.extend_from_slice(&ec.ball);
        other_end0_out.clear();
        other_end0_out.extend_from_slice(&ec.other_end0);
        other_states_out.clear();
        other_states_out.extend_from_slice(&ec.other_states);
    }

    /// Updates `exact_cache` in place for `tape_p` by resuming from the first differing tick snapshot.
    fn sync_exact_cache(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
    ) {
        let len = tape_p.len();
        if len == 0 || self.exact_cache.valid_snaps == 0 {
            return;
        }
        debug_assert_eq!(self.exact_cache.steps, len);
        let raw_diff = first_tape_diff(&self.exact_cache.tape[..len], tape_p);
        if raw_diff == len && self.exact_cache.valid_snaps >= len {
            return;
        }
        let resume_step = raw_diff.min(self.exact_cache.valid_snaps - 1);
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        let ec = &mut self.exact_cache;
        ec.tape[raw_diff..len].copy_from_slice(&tape_p[raw_diff..len]);
        ec.car_p.truncate(resume_step);
        ec.ball.truncate(resume_step);
        if resume_step < l0 {
            ec.other_end0.clear();
        }
        let mut ot_cursor = other_targets.partition_point(|ot| ot.idx < resume_step);
        ec.other_states
            .resize(other_targets.len(), CarState::DEFAULT);
        sel.restore(&ec.snaps[resume_step], ec.ball_parked);
        let _ = sel.step_range::<false, _>(
            snap,
            p,
            &ec.tape[..len],
            resume_step,
            len,
            l0,
            other_targets,
            &mut ot_cursor,
            &mut ec.car_p,
            &mut ec.ball,
            &mut ec.other_end0,
            &mut ec.other_states,
            false,
            |_, _, _| true,
            Some((&mut ec.snaps, 0, len)),
        );
        ec.valid_snaps = len;
    }

    /// Builds a matching unquantized `step_tick_probe()` baseline and prefix snapshots over
    /// `[min_lo, max_hi)` from `exact_cache.snaps[min_lo]` so FD slopes have zero quantization bias.
    fn build_probe_cache(
        &mut self,
        snap: &SceneSnap,
        min_lo: usize,
        max_hi: usize,
        other_targets: &[OtherTarget],
    ) {
        let total = self.exact_cache.steps;
        if total == 0 || self.exact_cache.valid_snaps == 0 {
            self.probe_cache.valid_snaps = 0;
            return;
        }
        let min_lo = min_lo.min(self.exact_cache.valid_snaps - 1);
        let save_end = max_hi.clamp(min_lo + 1, total);
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        let ec = &self.exact_cache;
        let pc = &mut self.probe_cache;
        pc.start_step = min_lo;
        pc.valid_snaps = save_end - min_lo;
        pc.active_mask = ec.active_mask;
        pc.use_pads = ec.use_pads;
        pc.ball_parked = ec.ball_parked;
        pc.l0 = ec.l0;
        pc.steps = total;
        pc.p = ec.p;
        pc.tape.clear();
        pc.tape.extend_from_slice(&ec.tape[..total]);
        pc.car_p.clear();
        pc.car_p.extend_from_slice(&ec.car_p[..min_lo]);
        pc.ball.clear();
        pc.ball.extend_from_slice(&ec.ball[..min_lo]);
        pc.other_end0.clear();
        if ec.l0 > 0 && min_lo >= ec.l0 {
            pc.other_end0.extend_from_slice(&ec.other_end0);
        }
        let mut ot_cursor = other_targets.partition_point(|ot| ot.idx < min_lo);
        pc.other_states.clear();
        pc.other_states
            .extend_from_slice(&ec.other_states[..ot_cursor]);
        pc.other_states
            .resize(other_targets.len(), CarState::DEFAULT);

        sel.restore(&ec.snaps[min_lo], ec.ball_parked);
        sel.arena.save_snapshot(ensure_snap_slot(&mut pc.snaps, 0));
        let _ = sel.step_range::<true, _>(
            snap,
            ec.p,
            &pc.tape[..total],
            min_lo,
            total,
            ec.l0,
            other_targets,
            &mut ot_cursor,
            &mut pc.car_p,
            &mut pc.ball,
            &mut pc.other_end0,
            &mut pc.other_states,
            false,
            |_, _, _| true,
            Some((&mut pc.snaps, min_lo, save_end)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_exact_cached(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut Vec<CarState>,
    ) {
        let _ = self.roll_exact_cached_guarded(
            snap,
            p,
            tape_p,
            l0,
            other_targets,
            car_p_out,
            ball_out,
            other_end0_out,
            other_states_out,
            false,
            |_, _, _| true,
        );
    }

    /// Exact `step_tick()` rollout resuming from `exact_cache`'s deepest matching tick snapshot,
    /// optionally aborting right after tick `l0` when `use_guard && l0 < tape_p.len()`.
    #[allow(clippy::too_many_arguments)]
    fn roll_exact_cached_guarded<F>(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut Vec<CarState>,
        use_guard: bool,
        check_l0: F,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        roll_from_cache_guarded::<false, _>(
            &mut sel,
            &self.exact_cache,
            snap,
            p,
            tape_p,
            l0,
            other_targets,
            car_p_out,
            ball_out,
            other_end0_out,
            other_states_out,
            use_guard,
            check_l0,
        )
    }

    /// Unquantized `step_tick_probe()` rollout (for LM finite-difference Jacobian columns ONLY),
    /// resuming from `probe_cache`'s deepest matching tick snapshot.
    #[allow(clippy::too_many_arguments)]
    fn roll_probe_cached_guarded<F>(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut Vec<CarState>,
        use_guard: bool,
        check_l0: F,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        roll_from_cache_guarded::<true, _>(
            &mut sel,
            &self.probe_cache,
            snap,
            p,
            tape_p,
            l0,
            other_targets,
            car_p_out,
            ball_out,
            other_end0_out,
            other_states_out,
            use_guard,
            check_l0,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn roll_into(
        &mut self,
        snap: &SceneSnap,
        p: usize,
        tape_p: &[Controls],
        l0: usize,
        other_targets: &[OtherTarget],
        car_p_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        other_end0_out: &mut Vec<CarState>,
        other_states_out: &mut Vec<CarState>,
    ) {
        let mut sel = select_arena(
            &mut self.arena,
            &mut self.arena_nopads,
            &mut self.tick,
            &mut self.tick_nopads,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
            snap.use_pads,
        );
        sel.seed(snap);
        car_p_out.clear();
        ball_out.clear();
        other_end0_out.clear();
        other_states_out.clear();
        other_states_out.resize(other_targets.len(), CarState::DEFAULT);
        let mut ot_cursor = 0usize;
        let _ = sel.step_range::<false, _>(
            snap,
            p,
            tape_p,
            0,
            tape_p.len(),
            l0,
            other_targets,
            &mut ot_cursor,
            car_p_out,
            ball_out,
            other_end0_out,
            other_states_out,
            false,
            |_, _, _| true,
            None,
        );
    }

    /// Full-scene 1-tick post-boundary continuity check at `b -> b+1`: verifies that writing
    /// `new_b_state`'s internals onto `frames[b]` preserves exact discrete flags and does not disturb
    /// car `p` or the ball at `b+1` (keeping `RESTORE =1` and `EVENTS` bit-exact when `[b, c]` is not propagated).
    fn post_boundary_internals_ok(
        &mut self,
        frames: &[Frame],
        b: usize,
        p: usize,
        new_b_state: &CarState,
    ) -> bool {
        let (Some(fr_b), Some(next_fr)) = (frames.get(b), frames.get(b + 1)) else {
            return true;
        };
        if next_fr.segment != fr_b.segment
            || next_fr.sim_tick != fr_b.sim_tick + 1
            || fr_b.state.car_status.len() != self.players
            || next_fr.state.car_status.len() != self.players
            || fr_b
                .state
                .car_status
                .iter()
                .any(|s| *s != CarStatus::Active)
            || next_fr
                .state
                .car_status
                .iter()
                .any(|s| *s != CarStatus::Active)
        {
            return true;
        }
        let Some(car_next_p) = car_at(frames, b + 1, p) else {
            return true;
        };
        self.tick = self.arena.tick_count();
        self.scratch_states.clear();
        self.scratch_ctrls.clear();
        let mut override_state_p = None;
        for pl in 0..self.players {
            let Some(car_row) = car_at(frames, b, pl) else {
                return false;
            };
            let Ok(mut state) = restore::car_state(car_row) else {
                return false;
            };
            state.last_extra_hit_tick = state
                .last_extra_hit_tick
                .and_then(|t| self.tick.checked_sub(fr_b.sim_tick.checked_sub(t)?));
            if pl == p {
                let mut row_copy = *car_row;
                row_copy.internals = crate::convert::car(new_b_state).internals;
                let Ok(mut ov) = restore::car_state(&row_copy) else {
                    return false;
                };
                ov.last_extra_hit_tick = ov
                    .last_extra_hit_tick
                    .and_then(|t| self.tick.checked_sub(fr_b.sim_tick.checked_sub(t)?));
                override_state_p = Some(ov);
            }
            self.scratch_states.push(state);
            self.scratch_ctrls
                .push(restore::controls(&car_row.controls));
        }
        let Some(ov_p) = override_state_p else {
            return false;
        };
        if self.n_pads > 0 {
            self.arena.reset_boost_pad_car_samples();
        }
        self.arena.clear_persistent_manifolds();
        for pl in 0..self.players {
            self.arena.reset_car_transient_contacts(pl);
            self.arena.seed_car_state(pl, self.scratch_states[pl]);
            self.arena.set_car_controls(pl, self.scratch_ctrls[pl]);
        }
        let ball = BallState {
            phys: restore::phys(&fr_b.state.ball.body),
            tick_count_since_kickoff: fr_b.state.ball.ticks_since_kickoff,
            ..BallState::default()
        };
        self.arena.set_ball_state(ball);
        for pl in 0..self.players {
            self.arena.refresh_car_sticky_gate(pl);
        }
        for idx in 0..self.n_pads {
            let cd = fr_b.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0);
            self.arena.set_boost_pad_cooldown_fast(idx, cd);
        }
        self.arena.save_snapshot(&mut self.boundary_snap);
        self.arena.step_tick();
        self.tick += 1;
        let orig_p = *self.arena.get_car_state(p);
        let orig_ball = *self.arena.get_ball_state();

        self.arena.restore_snapshot(&self.boundary_snap);
        self.tick = self.arena.tick_count();
        self.arena.reset_car_transient_contacts(p);
        self.arena.seed_car_state(p, ov_p);
        self.arena.set_car_controls(p, self.scratch_ctrls[p]);
        self.arena.refresh_car_sticky_gate(p);
        self.arena.step_tick();
        self.tick += 1;
        let sim_p = *self.arena.get_car_state(p);
        let sim_ball = *self.arena.get_ball_state();

        let dp = (sim_p.phys.pos - orig_p.phys.pos).length();
        let dv = (sim_p.phys.vel - orig_p.phys.vel).length();
        let dr = rot_error_rad(sim_p.phys.rot_mat, orig_p.phys.rot_mat);
        flags(&sim_p) == car_flags(car_next_p)
            && dp.is_finite()
            && dv.is_finite()
            && dr.is_finite()
            && dp <= 1e-4
            && dv <= 1e-3
            && dr <= 1e-4
            && ball_untouched_ok(&sim_ball, &orig_ball)
    }

    /// Sequentially rolls `a..end_row` snapping EVERY interior truth update (other cars at `car_updated`,
    /// ball at `ball_ticks_since_update == Some(0)`, and car `p` at `b` when `end_row > b`).
    /// Writes into reusable `out` so commits are 100% tick-for-tick bit-exact with `RESTORE =1` across
    /// every car and ball row in `[a, end_row]` with zero per-call heap allocations.
    #[allow(clippy::too_many_arguments)]
    fn roll_exact_span_into(
        &mut self,
        frames: &[Frame],
        a: usize,
        b: usize,
        end_row: usize,
        p: usize,
        tape0_p: &[Controls],
        new_b_internals: Option<&CarState>,
        out: &mut ExactSpanRoll,
    ) -> bool {
        let Some(len) = end_row.checked_sub(a) else {
            return false;
        };
        let l0 = b.saturating_sub(a);
        if len == 0 || l0 == 0 || tape0_p.len() != l0 || end_row < b || end_row >= frames.len() {
            return false;
        }
        let fr0 = &frames[a];
        self.tick = self.arena.tick_count();
        self.scratch_hits.clear();
        self.scratch_states.clear();
        for pl in 0..self.players {
            let Some(car_row) = car_at(frames, a, pl) else {
                return false;
            };
            let Ok(mut state) = restore::car_state(car_row) else {
                return false;
            };
            self.scratch_hits.push(state.last_extra_hit_tick);
            state.last_extra_hit_tick = state
                .last_extra_hit_tick
                .and_then(|t| self.tick.checked_sub(fr0.sim_tick.checked_sub(t)?));
            self.scratch_states.push(state);
        }
        if self.n_pads > 0 {
            self.arena.reset_boost_pad_car_samples();
        }
        self.arena.clear_persistent_manifolds();
        for pl in 0..self.players {
            self.arena.reset_car_transient_contacts(pl);
            self.arena.seed_car_state(pl, self.scratch_states[pl]);
        }
        let ball = BallState {
            phys: restore::phys(&fr0.state.ball.body),
            tick_count_since_kickoff: fr0.state.ball.ticks_since_kickoff,
            ..BallState::default()
        };
        self.arena.set_ball_state(ball);
        for pl in 0..self.players {
            self.arena.refresh_car_sticky_gate(pl);
        }
        for idx in 0..self.n_pads {
            let cd = fr0.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0);
            self.arena.set_boost_pad_cooldown_fast(idx, cd);
        }

        out.balls.clear();
        out.car_p_0.clear();
        out.cars_steps.clear();
        out.players = self.players;
        out.balls.reserve(len);
        out.car_p_0.reserve(l0);
        out.cars_steps.reserve(len * self.players);
        for step in 0..len {
            let row = a + step;
            for pl in 0..self.players {
                let ctrl = if pl == p && row < b {
                    restore::controls(&tape0_p[step])
                } else {
                    let Some(car_row) = car_at(frames, row, pl) else {
                        return false;
                    };
                    restore::controls(&car_row.controls)
                };
                self.arena.set_car_controls(pl, ctrl);
            }
            self.arena.step_tick();
            self.tick += 1;
            let next_row = row + 1;
            let dst_tick = frames[next_row].sim_tick;
            out.balls.push(*self.arena.get_ball_state());
            for (pl, orig_hit) in self.scratch_hits.iter().copied().enumerate() {
                let mut st = *self.arena.get_car_state(pl);
                st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st.last_extra_hit_tick,
                    self.tick,
                    dst_tick,
                    orig_hit,
                );
                if step < l0 && pl == p {
                    out.car_p_0.push(st);
                }
                out.cars_steps.push(st);
            }
            if next_row < end_row {
                if frames[next_row].updates.ball_ticks_since_update == Some(0) {
                    let snap_b = BallState {
                        phys: restore::phys(&frames[next_row].state.ball.body),
                        tick_count_since_kickoff: frames[next_row].state.ball.ticks_since_kickoff,
                        ..BallState::default()
                    };
                    self.arena.set_ball_state(snap_b);
                }
                let mut snapped_mask = 0u64;
                for pl in 0..self.players {
                    if pl == p {
                        if next_row == b
                            && let Some(car_b) = car_at(frames, b, p)
                        {
                            let mut mod_b = *car_b;
                            if let Some(st) = new_b_internals {
                                mod_b.internals = crate::convert::car(st).internals;
                            }
                            let Ok(mut st_b) = restore::car_state(&mod_b) else {
                                return false;
                            };
                            self.scratch_hits[p] = st_b.last_extra_hit_tick;
                            st_b.last_extra_hit_tick = st_b.last_extra_hit_tick.and_then(|t| {
                                self.tick.checked_sub(frames[b].sim_tick.checked_sub(t)?)
                            });
                            self.arena.reset_car_transient_contacts(p);
                            self.arena.seed_car_state(p, st_b);
                            snapped_mask |= 1u64 << pl;
                        }
                    } else if frames[next_row].updates.car_updated.get(pl) == Some(&Some(true))
                        && let Some(car_o) = car_at(frames, next_row, pl)
                    {
                        let Ok(mut st_o) = restore::car_state(car_o) else {
                            return false;
                        };
                        self.scratch_hits[pl] = st_o.last_extra_hit_tick;
                        st_o.last_extra_hit_tick = st_o.last_extra_hit_tick.and_then(|t| {
                            self.tick
                                .checked_sub(frames[next_row].sim_tick.checked_sub(t)?)
                        });
                        self.arena.reset_car_transient_contacts(pl);
                        self.arena.seed_car_state(pl, st_o);
                        snapped_mask |= 1u64 << pl;
                    }
                }
                for pl in 0..self.players {
                    if (snapped_mask >> pl) & 1 != 0 {
                        self.arena.refresh_car_sticky_gate(pl);
                    }
                }
            }
        }
        true
    }
}

fn car_untouched_ok(cand: &CarState, base: &CarState) -> bool {
    let dp = (cand.phys.pos - base.phys.pos).length();
    let dv = (cand.phys.vel - base.phys.vel).length();
    let db = (cand.boost - base.boost).abs();
    dp.is_finite()
        && dv.is_finite()
        && db.is_finite()
        && dp <= 1e-4
        && dv <= 1e-3
        && db <= PARETO_BOOST_STRICT
}

/// Exact row-consistency check tolerating RocketSim's benign vertical ground-suspension restore bounce
/// (`~2.708 UU/s`, `~0.05..0.21 UU` in `z`) while staying strict in horizontal `(x, y)` and orientation.
fn exact_same_row_ok(sim: &CarState, row: &Car) -> bool {
    if flags(sim) != car_flags(row) {
        return false;
    }
    let dp = sim.phys.pos - Vec3A::from(row.body.position);
    let dv = sim.phys.vel - Vec3A::from(row.body.velocity);
    let dr = rot_error_rad(sim.phys.rot_mat, rot_mat(row));
    if !(dp.is_finite() && dv.is_finite() && dr.is_finite()) {
        return false;
    }
    if sim.is_on_ground() && row.internals.is_on_ground {
        let dp_xy = dp.x.hypot(dp.y);
        let dv_xy = dv.x.hypot(dv.y);
        dp_xy < 0.03
            && dv_xy < 0.8
            && dp.z.abs() < 0.25
            && dv.z.abs() < 3.5
            && dr < 0.08_f32.to_radians()
    } else {
        dp.length() < 0.02 && dv.length() < 0.5 && dr < 0.05_f32.to_radians()
    }
}

fn ball_pos_vel_ang_err(ball: &BallState, body: &Body) -> (f32, f32, f32) {
    let dp = (ball.phys.pos - Vec3A::from(body.position)).length();
    let dv = (ball.phys.vel - Vec3A::from(body.velocity)).length();
    let da = (ball.phys.ang_vel - Vec3A::from(body.angular_velocity)).length();
    (dp, dv, da)
}

fn ball_pareto_ok(cand: &BallState, bt: &SceneBallTarget) -> bool {
    let (cp, cv, ca) = ball_pos_vel_ang_err(cand, &bt.target.body);
    let ce = ball_body_error(cand, &bt.target.body);
    if !(cp.is_finite() && cv.is_finite() && ca.is_finite() && ce.is_finite()) {
        return false;
    }
    if bt.base_pos_err <= 0.02 && bt.base_vel_err <= 1.0 {
        return cp <= bt.base_pos_err + 0.0005
            && cv <= bt.base_vel_err + 0.02
            && ca <= bt.base_ang_err + 0.002
            && ce <= bt.base_err + 0.001;
    }
    if bt.base_pos_err > 0.5 || bt.base_vel_err > 10.0 {
        return cp <= bt.base_pos_err * 1.02 + 0.02
            && cv <= bt.base_vel_err * 1.02 + 0.5
            && ca <= bt.base_ang_err * 1.10 + 0.20
            && ce <= bt.base_err;
    }
    cp <= bt.base_pos_err + 0.002
        && cv <= bt.base_vel_err + 0.05
        && ca <= bt.base_ang_err + 0.01
        && ce <= bt.base_err
}

fn ball_same_ok(frames: &[Frame], a: usize, b_ball: usize, base_balls: &[BallState]) -> bool {
    for r in a + 1..b_ball {
        if frames[r].updates.ball_ticks_since_update == Some(0) {
            continue;
        }
        let Some(sb) = base_balls.get(r - a - 1) else {
            return false;
        };
        let (dp, dv, _) = ball_pos_vel_ang_err(sb, &frames[r].state.ball.body);
        if !(dp.is_finite() && dv.is_finite() && dp < 0.03 && dv < 0.3) {
            return false;
        }
    }
    true
}

fn other_ball_contact(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    frames.iter().take(hi + 1).skip(lo).any(|fr| {
        fr.game
            .ball_contacts
            .iter()
            .any(|c| c.player.is_some_and(|pl| usize::from(pl) != p))
    })
}

fn min_other_car_dist(frames: &[Frame], p: usize, lo: usize, hi: usize) -> f32 {
    let mut best = f32::INFINITY;
    for fr in frames.iter().take(hi + 1).skip(lo) {
        let Some(car) = fr.state.cars.get(p).and_then(Option::as_ref) else {
            continue;
        };
        let pos = Vec3A::from(car.body.position);
        for (o, oc) in fr.state.cars.iter().enumerate() {
            if o == p {
                continue;
            }
            if let Some(c) = oc {
                let d = (Vec3A::from(c.body.position) - pos).length();
                if d < best {
                    best = d;
                }
            }
        }
    }
    best
}

fn scene_interval_eligible(frames: &[Frame], p: usize, a: usize, b: usize, players: usize) -> bool {
    if b <= a + 1 || b - a > MAX_INTERVAL_TICKS || b >= frames.len() {
        return false;
    }
    let Some(segment) = frames[a].segment else {
        return false;
    };
    let fr_lo = a.saturating_sub(FLIP_RESET_MARGIN);
    let fr_hi = (b + FLIP_RESET_MARGIN).min(frames.len() - 1);
    for pl in 0..players {
        if has_flip_reset(frames, pl, fr_lo, fr_hi) {
            return false;
        }
    }
    let mut prev_pos: Option<Vec3A> = None;
    for row in a..=b {
        let fr = &frames[row];
        if fr.segment != Some(segment) {
            return false;
        }
        if row > a && fr.sim_tick != frames[row - 1].sim_tick + 1 {
            return false;
        }
        if fr.state.car_status.len() != players || fr.state.cars.len() != players {
            return false;
        }
        for pl in 0..players {
            if fr.state.car_status[pl] != CarStatus::Active {
                return false;
            }
            let Some(car) = fr.state.cars[pl].as_ref() else {
                return false;
            };
            if car.internals.is_demoed || !body_finite(car) {
                return false;
            }
        }
        let pos = Vec3A::from(fr.state.cars[p].as_ref().expect("checked").body.position);
        if let Some(prev) = prev_pos {
            let limit = if row == b {
                MAX_UPDATE_STEP
            } else {
                MAX_TICK_STEP
            };
            if (pos - prev).length() > limit {
                return false;
            }
        }
        prev_pos = Some(pos);
    }
    true
}

fn window_needs_scene(frames: &[Frame], p: usize, a: usize, b: usize, end_max: usize) -> bool {
    if has_own_ball_contact(frames, p, a, b) {
        return true;
    }
    if min_other_car_dist(frames, p, a, end_max) < SCENE_CAR_DIST {
        return true;
    }
    if min_ball_dist(frames, p, a, b) < SCENE_BALL_INT0_DIST {
        return true;
    }
    if other_ball_contact(frames, p, a, end_max)
        && min_ball_dist(frames, p, a, end_max) < SCENE_OTHER_BALL_DIST
    {
        return true;
    }
    false
}

fn jump_press_count(prev_jump: bool, tape: &[Controls]) -> usize {
    let mut prev = prev_jump;
    let mut count = 0usize;
    for c in tape {
        if c.jump && !prev {
            count += 1;
        }
        prev = c.jump;
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn for_each_scene_jump_candidate(
    cur_tape: &[Controls],
    l0: usize,
    prev_jump: bool,
    next_jump: bool,
    start_gnd: bool,
    base_states: &[CarState],
    reach: usize,
    scratch: &mut Vec<Controls>,
    mut emit: impl FnMut(&[Controls], usize),
) {
    if l0 == 0 || cur_tape.len() < l0 || base_states.len() < l0 {
        return;
    }
    let orig_presses = jump_press_count(prev_jump, &cur_tape[..l0]);
    let orig_b_rise = !cur_tape[l0 - 1].jump && next_jump;
    let gnd_at = |k: usize| {
        if k == 0 {
            start_gnd
        } else {
            base_states[k - 1].is_on_ground()
        }
    };
    let mut emit_if_valid = |tried: &[Controls], dist: usize| {
        if tried[..l0] != cur_tape[..l0]
            && jump_press_count(prev_jump, &tried[..l0]) == orig_presses
            && (!tried[l0 - 1].jump && next_jump) == orig_b_rise
        {
            emit(tried, dist);
        }
    };

    for at in 1..l0 {
        if cur_tape[at].jump == cur_tape[at - 1].jump {
            continue;
        }
        let is_rise = cur_tape[at].jump;
        let is_air_dodge = is_rise && !gnd_at(at);
        let lo = at.saturating_sub(reach);
        let hi = (at + reach).min(l0);
        for to in lo..=hi {
            if to == at {
                continue;
            }
            scratch.clear();
            scratch.extend_from_slice(cur_tape);
            if to > at {
                for row in &mut scratch[at..to] {
                    row.jump = cur_tape[at - 1].jump;
                }
                if is_air_dodge && to < l0 {
                    let dodge = cur_tape[at];
                    let pre = cur_tape[at - 1];
                    for row in &mut scratch[at..to] {
                        row.pitch = pre.pitch;
                        row.yaw = pre.yaw;
                        row.roll = pre.roll;
                    }
                    scratch[to].pitch = dodge.pitch;
                    scratch[to].yaw = dodge.yaw;
                    scratch[to].roll = dodge.roll;
                }
            } else {
                for row in &mut scratch[to..at] {
                    row.jump = cur_tape[at].jump;
                }
                if is_air_dodge {
                    let dodge = cur_tape[at];
                    let pre = cur_tape[at - 1];
                    scratch[to].pitch = dodge.pitch;
                    scratch[to].yaw = dodge.yaw;
                    scratch[to].roll = dodge.roll;
                    for row in &mut scratch[to + 1..=at] {
                        row.pitch = pre.pitch;
                        row.yaw = pre.yaw;
                        row.roll = pre.roll;
                    }
                }
            }
            emit_if_valid(scratch, to.abs_diff(at));
        }
    }

    if prev_jump && !cur_tape[0].jump {
        for to in 1..=reach.min(l0) {
            scratch.clear();
            scratch.extend_from_slice(cur_tape);
            for row in &mut scratch[..to] {
                row.jump = true;
            }
            emit_if_valid(scratch, to);
        }
    } else if !prev_jump && cur_tape[0].jump {
        for to in 1..=reach.min(l0.saturating_sub(1)) {
            scratch.clear();
            scratch.extend_from_slice(cur_tape);
            for row in &mut scratch[..to] {
                row.jump = false;
            }
            if !start_gnd {
                let dodge = cur_tape[0];
                let fill = cur_tape.get(1).copied().unwrap_or_default();
                for row in &mut scratch[..to] {
                    row.pitch = fill.pitch;
                    row.yaw = fill.yaw;
                    row.roll = fill.roll;
                }
                scratch[to].pitch = dodge.pitch;
                scratch[to].yaw = dodge.yaw;
                scratch[to].roll = dodge.roll;
            }
            emit_if_valid(scratch, to);
        }
    }

    if cur_tape[l0 - 1].jump && !next_jump {
        for to in l0.saturating_sub(reach)..l0 {
            scratch.clear();
            scratch.extend_from_slice(cur_tape);
            for row in &mut scratch[to..l0] {
                row.jump = false;
            }
            emit_if_valid(scratch, l0 - to);
        }
    }
}

#[cfg(test)]
fn scene_jump_candidates(
    cur_tape: &[Controls],
    l0: usize,
    prev_jump: bool,
    next_jump: bool,
    start_gnd: bool,
    base_states: &[CarState],
    reach: usize,
) -> Vec<(Vec<Controls>, usize)> {
    let mut out = Vec::new();
    let mut scratch = Vec::with_capacity(cur_tape.len());
    for_each_scene_jump_candidate(
        cur_tape,
        l0,
        prev_jump,
        next_jump,
        start_gnd,
        base_states,
        reach,
        &mut scratch,
        |cand, dist| out.push((cand.to_vec(), dist)),
    );
    out
}

struct SceneEvalCtx<'a> {
    targets: &'a [WindowTarget],
    ball_targets: &'a [SceneBallTarget],
    other_targets: &'a [OtherTarget],
    base_ball: &'a [BallState],
    base_other_end0: &'a [CarState],
    l0: usize,
    p: usize,
    start_gnd: bool,
    orig_tr: (usize, usize),
    allow_in_touch_ball: bool,
    allow_bump_other: Option<(usize, usize)>,
    has_any_ball_interaction: bool,
    base_ball_sum: f32,
    base_other_sum: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardVerdict {
    Pass,
    OtherFail,
    BallFail,
}

fn check_scene_guards(
    ctx: &SceneEvalCtx<'_>,
    trial_ball: &[BallState],
    trial_other_end0: &[CarState],
    trial_other_states: &[CarState],
) -> GuardVerdict {
    // 1. Other cars through interval 0 end `b`: all third cars strictly untouched; bumped car `o` tracked.
    let mut o_untouched0 = true;
    for (pl, (co, bo)) in trial_other_end0.iter().zip(ctx.base_other_end0).enumerate() {
        if pl == ctx.p {
            continue;
        }
        if ctx.allow_bump_other.is_some_and(|(bo_p, _)| pl == bo_p) {
            o_untouched0 = car_untouched_ok(co, bo);
        } else if !car_untouched_ok(co, bo) {
            return GuardVerdict::OtherFail;
        }
    }
    // 2. All other cars: strict Pareto on bumped car `o`'s `in_b_other` updates + aggregate non-regression.
    let mut cand_other_sum = 0.0f32;
    for (ot, cs) in ctx.other_targets.iter().zip(trial_other_states) {
        if flags(cs) != ot.base_flags {
            return GuardVerdict::OtherFail;
        }
        if !o_untouched0
            && ot.in_b_other
            && (!flip_dir_ok(cs, &ot.car)
                || !pareto_end0_ok(cs, &ot.base_state, &ot.car, true, false))
        {
            return GuardVerdict::OtherFail;
        }
        let ce = state_error(cs, &ot.car, 0.0);
        if !ce.is_finite() || ce > ot.base_err * 1.15 + 0.40 {
            return GuardVerdict::OtherFail;
        }
        cand_other_sum += ce;
    }
    if !cand_other_sum.is_finite() || cand_other_sum > ctx.base_other_sum + 0.05 {
        return GuardVerdict::OtherFail;
    }
    // 3. Ball guard: either untouched at `b`, or (in-touch mode) strict Pareto on `in_b_ball` updates,
    // plus aggregate non-regression across all ball truth updates in `(a..=end]`.
    let untouched0 = ball_untouched_ok(&trial_ball[ctx.l0 - 1], &ctx.base_ball[ctx.l0 - 1]);
    if !untouched0 && !ctx.allow_in_touch_ball {
        return GuardVerdict::BallFail;
    }
    if !ctx.has_any_ball_interaction {
        return if untouched0
            && ball_untouched_ok(
                &trial_ball[trial_ball.len() - 1],
                &ctx.base_ball[ctx.base_ball.len() - 1],
            ) {
            GuardVerdict::Pass
        } else {
            GuardVerdict::BallFail
        };
    }
    let mut cand_ball_sum = 0.0f32;
    for bt in ctx.ball_targets {
        let Some(bs) = trial_ball.get(bt.target.idx) else {
            return GuardVerdict::BallFail;
        };
        if !untouched0 && bt.in_b_ball && !ball_pareto_ok(bs, bt) {
            return GuardVerdict::BallFail;
        }
        let ce = ball_body_error(bs, &bt.target.body);
        if !ce.is_finite() || ce > bt.base_err * 1.15 + 0.40 {
            return GuardVerdict::BallFail;
        }
        cand_ball_sum += ce;
    }
    if cand_ball_sum.is_finite() && cand_ball_sum <= ctx.base_ball_sum + 0.02 {
        GuardVerdict::Pass
    } else {
        GuardVerdict::BallFail
    }
}

fn eval_scene_cont(
    ctx: &SceneEvalCtx<'_>,
    rolled_p: &[CarState],
    rolled_ball: &[BallState],
    rolled_other: &[CarState],
    res_out: &mut Vec<f32>,
) -> Option<f32> {
    if ground_transitions(ctx.start_gnd, rolled_p) != ctx.orig_tr {
        return None;
    }
    res_out.clear();
    let mut weighted_err = 0.0f32;
    for t in ctx.targets {
        let s = rolled_p.get(t.idx)?;
        if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
            return None;
        }
        if (s.boost - t.base_boost).abs() > PARETO_BOOST_STRICT {
            return None;
        }
        let r12 = residual_12(s, t.pos, t.vel, t.rot, t.ang)?;
        let norm = r12.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = t.weight * huber_scale(norm, SCENE_HUBER_KNEE);
        for v in r12 {
            res_out.push(v * scale);
        }
        let e = state_error(s, &t.car, 0.0);
        if !e.is_finite() {
            return None;
        }
        weighted_err += t.weight * e;
    }
    let n_active_ball = ctx.ball_targets.iter().filter(|b| b.active_in_res).count();
    if n_active_ball > 0 {
        let bw = SCENE_BALL_WEIGHT / (n_active_ball as f32).sqrt();
        for bt in ctx.ball_targets.iter().filter(|b| b.active_in_res) {
            let bs = rolled_ball.get(bt.target.idx)?;
            let dp = (bs.phys.pos - bt.target.pos) * BALL_RES_POS;
            let dv = (bs.phys.vel - bt.target.vel) * BALL_RES_VEL;
            let r6 = [dp.x, dp.y, dp.z, dv.x, dv.y, dv.z];
            if !r6.iter().all(|v| v.is_finite()) {
                return None;
            }
            let norm = r6.iter().map(|x| x * x).sum::<f32>().sqrt();
            let scale = bw * huber_scale(norm, SCENE_HUBER_KNEE);
            for v in r6 {
                res_out.push(v * scale);
            }
            let be = ball_body_error(bs, &bt.target.body);
            if !be.is_finite() {
                return None;
            }
            weighted_err += bw * be;
        }
    }
    let n_active_other = ctx
        .other_targets
        .iter()
        .filter(|o| o.include_in_res)
        .count();
    if n_active_other > 0 {
        let ow_base = if ctx.allow_bump_other.is_some() {
            SCENE_BUMP_RES_WEIGHT
        } else {
            SCENE_OTHER_RES_WEIGHT
        };
        let ow = ow_base / (n_active_other as f32).sqrt();
        for (ot, cs) in ctx.other_targets.iter().zip(rolled_other) {
            if !ot.include_in_res {
                continue;
            }
            let dp = (cs.phys.pos - ot.pos) * 0.5;
            let dv = (cs.phys.vel - ot.vel) * 0.05;
            let r6 = [dp.x, dp.y, dp.z, dv.x, dv.y, dv.z];
            if !r6.iter().all(|v| v.is_finite()) {
                return None;
            }
            let norm = r6.iter().map(|x| x * x).sum::<f32>().sqrt();
            let scale = ow * huber_scale(norm, SCENE_HUBER_KNEE);
            for v in r6 {
                res_out.push(v * scale);
            }
            let oe = state_error(cs, &ot.car, 0.0);
            if !oe.is_finite() {
                return None;
            }
            weighted_err += ow * 0.4 * oe;
        }
    }
    weighted_err.is_finite().then_some(weighted_err)
}

fn eval_scene_disc(
    ctx: &SceneEvalCtx<'_>,
    rolled_p: &[CarState],
    rolled_ball: &[BallState],
    d_targets: &[WindowTarget],
    disc_orig_tr: (usize, usize),
) -> Option<(f32, f32)> {
    if ground_transitions(ctx.start_gnd, rolled_p) != disc_orig_tr {
        return None;
    }
    let mut weighted_err = 0.0f32;
    let mut boost_sum = 0.0f32;
    for t in d_targets {
        let s = rolled_p.get(t.idx)?;
        if flags(s) != t.flags || !flip_dir_ok(s, &t.car) {
            return None;
        }
        let bw = if t.check_boost { 2.6 } else { 0.0 };
        if t.check_boost {
            boost_sum += (s.boost - t.car.boost).abs();
        }
        let e = state_error(s, &t.car, bw);
        if !e.is_finite() {
            return None;
        }
        weighted_err += t.weight * e;
    }
    let n_active_ball = ctx
        .ball_targets
        .iter()
        .filter(|b| b.active_in_res && b.target.idx < rolled_ball.len())
        .count();
    if n_active_ball > 0 {
        let bw = SCENE_BALL_WEIGHT / (n_active_ball as f32).sqrt();
        for bt in ctx
            .ball_targets
            .iter()
            .filter(|b| b.active_in_res && b.target.idx < rolled_ball.len())
        {
            let be = ball_body_error(&rolled_ball[bt.target.idx], &bt.target.body);
            if !be.is_finite() {
                return None;
            }
            weighted_err += bw * be;
        }
    }
    (weighted_err.is_finite() && boost_sum.is_finite()).then_some((weighted_err, boost_sum))
}

#[inline]
fn axis_crossed_clamp(old: f32, new: f32, lim: f32) -> bool {
    (old.abs() >= lim - 1e-6) != (new.abs() >= lim - 1e-6)
}

fn lm_predicted_reduction(
    jac: &[f32],
    dim: usize,
    res_dim: usize,
    params: &[Param],
    u: &[f32; MAX_DIM],
    s: &[f32; MAX_DIM],
    res: &[f32],
) -> f64 {
    let mut pred = 0.0f64;
    for k in 0..res_dim {
        let rk = f64::from(res[k]);
        let mut js = 0.0f64;
        for j in 0..dim {
            let sj = f64::from(s[j]);
            if sj != 0.0 {
                js += f64::from(jac[j * res_dim + k]) * sj;
            }
        }
        pred += rk * rk - (rk + js) * (rk + js);
    }
    for j in 0..dim {
        let pw = f64::from(params[j].prior_w);
        let uj = f64::from(u[j]);
        let un = uj + f64::from(s[j]);
        pred += pw * pw * (uj * uj - un * un);
    }
    pred
}

/// Computes the per-column zero-physics mask for a Good Broyden rank-1 update after an accepted
/// LM step `u_old -> u_new`. Returns `None` to request a fresh FD Jacobian whenever a control axis
/// crosses a clamp boundary or a previously dead column wakes up.
#[allow(clippy::too_many_arguments)]
fn scene_broyden_step_mask(
    seed_tape: &[Controls],
    cur_tape: &[Controls],
    new_tape: &[Controls],
    params: &[Param],
    u_old: &[f32; MAX_DIM],
    u_new: &[f32; MAX_DIM],
    gnd_mask: &[bool],
    jump_edge_mask: &[bool],
    start_car: &CarState,
    trial_rolled: &[CarState],
    zero_phys_mask: u8,
    any_roll_cap: bool,
    scratch: &mut Vec<Controls>,
) -> Option<u8> {
    let dim = params.len();
    for (co, cn) in cur_tape.iter().zip(new_tape) {
        if axis_crossed_clamp(co.steer, cn.steer, 1.0)
            || axis_crossed_clamp(co.throttle, cn.throttle, 1.0)
            || axis_crossed_clamp(co.pitch, cn.pitch, 1.0)
            || axis_crossed_clamp(co.yaw, cn.yaw, 1.0)
            || axis_crossed_clamp(co.roll, cn.roll, 1.0)
            || (any_roll_cap && axis_crossed_clamp(co.roll, cn.roll, 0.28))
        {
            return None;
        }
    }
    let mut mask = zero_phys_mask;
    for j in 0..dim {
        if u_new[j].to_bits() == u_old[j].to_bits() || (mask & (1u8 << j)) != 0 {
            continue;
        }
        let mut u_single = *u_old;
        u_single[j] = u_new[j];
        apply_params_into(
            seed_tape,
            params,
            &u_single,
            gnd_mask,
            jump_edge_mask,
            scratch,
        );
        if tapes_bits_eq(cur_tape, scratch) {
            mask |= 1u8 << j;
        }
    }
    let any_masked_moved =
        (0..dim).any(|j| (mask & (1u8 << j)) != 0 && u_new[j].to_bits() != u_old[j].to_bits());
    if any_masked_moved {
        let mut u_masked = *u_new;
        for j in 0..dim {
            if (mask & (1u8 << j)) != 0 {
                u_masked[j] = u_old[j];
            }
        }
        apply_params_into(
            seed_tape,
            params,
            &u_masked,
            gnd_mask,
            jump_edge_mask,
            scratch,
        );
        if !probe_has_zero_physics_effect(
            start_car,
            trial_rolled,
            new_tape,
            scratch,
            0,
            new_tape.len(),
        ) {
            return None;
        }
    }
    Some(mask)
}

/// Full-scene multi-interval open-loop refinement over contact & touch neighborhoods for all players.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_scene_trajectories(
    arena: &mut SceneTrajArena,
    frames: &mut [Frame],
    pass2: bool,
    all_updates: &[Vec<usize>],
    pass2_traj_car_edited: &[Vec<bool>],
    scene_car_edited: &mut [Vec<bool>],
    scene_ball_edited: &mut [bool],
    pass2_any_edited: &mut [bool],
    done: &mut TrajRefined,
) {
    let players = arena.players;
    if players == 0 || frames.len() < 16 {
        return;
    }

    let mut eligible: Vec<bool> = Vec::new();
    let mut full_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut snap = SceneSnap::default();
    let mut other_targets: Vec<OtherTarget> = Vec::with_capacity(16);
    let mut ball_targets: Vec<SceneBallTarget> = Vec::with_capacity(8);
    let mut d_targets: Vec<WindowTarget> = Vec::with_capacity(DISC_MAX_UPDATES);
    let mut targets: Vec<WindowTarget> = Vec::with_capacity(SCENE_MAX_UPDATES);
    let mut gnd_mask: Vec<bool> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut jump_edge_mask: Vec<bool> = Vec::with_capacity(SCENE_MAX_TICKS);

    let mut base_p_buf: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut base_ball_buf: Vec<BallState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut base_other_end0: Vec<CarState> = Vec::with_capacity(players);
    let mut base_other_states: Vec<CarState> = Vec::with_capacity(16);
    let mut base_rolled: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut base_ball_rolled: Vec<BallState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut orig_other_end0: Vec<CarState> = Vec::with_capacity(players);
    let mut base_other_end0_snap: Vec<CarState> = Vec::with_capacity(players);
    let mut probe_other_end0: Vec<CarState> = Vec::with_capacity(players);

    let mut trial_p_buf: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut trial_ball_buf: Vec<BallState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut trial_other_end0: Vec<CarState> = Vec::with_capacity(players);
    let mut trial_other_states: Vec<CarState> = Vec::with_capacity(16);

    let mut cur_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut cand_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut best_disc_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut seed_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut seed_rolled_buf: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut cur_rolled_p: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut probe_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut broyden_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut cont_tape_buf: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut cont_rolled0_buf: Vec<CarState> = Vec::with_capacity(MAX_INTERVAL_TICKS);
    let mut cont_other0_buf: Vec<CarState> = Vec::with_capacity(players);
    let mut orig_tape0: Vec<Controls> = Vec::with_capacity(MAX_INTERVAL_TICKS);
    let mut o_new_states: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);

    let mut jac_buf: Vec<f32> = Vec::with_capacity(MAX_DIM * (12 * SCENE_MAX_UPDATES + 48));
    let mut res_buf: Vec<f32> = Vec::with_capacity(12 * SCENE_MAX_UPDATES + 48);
    let mut probe_base_res: Vec<f32> = Vec::with_capacity(12 * SCENE_MAX_UPDATES + 48);
    let mut trial_res: Vec<f32> = Vec::with_capacity(12 * SCENE_MAX_UPDATES + 48);

    let mut recover_exact = ExactSpanRoll::default();
    let mut orig_exact = ExactSpanRoll::default();
    let mut new_exact = ExactSpanRoll::default();

    for p in 0..players {
        let updates = &all_updates[p];
        if updates.len() < 3 {
            continue;
        }
        let n_int = updates.len() - 1;
        eligible.clear();
        eligible.reserve(n_int);
        for i in 0..n_int {
            eligible.push(scene_interval_eligible(
                frames,
                p,
                updates[i],
                updates[i + 1],
                players,
            ));
        }

        for i in 0..n_int {
            if !eligible[i] {
                continue;
            }
            let a = updates[i];
            let b = updates[i + 1];
            let l0 = b - a;
            let recorded_touch_int0 = has_own_ball_contact(frames, p, a, b);
            let active_bump_int0 = min_other_car_dist(frames, p, a, b) < BUMP_CAR_DIST;
            let (max_updates, max_ticks) = if recorded_touch_int0 || active_bump_int0 {
                (SCENE_MAX_UPDATES, SCENE_MAX_TICKS)
            } else {
                (SCENE_NON_TOUCH_MAX_UPDATES, SCENE_NON_TOUCH_MAX_TICKS)
            };
            let mut w_max = 1usize;
            while w_max < max_updates
                && i + w_max < n_int
                && eligible[i + w_max]
                && updates[i + w_max + 1] - a <= max_ticks
            {
                w_max += 1;
            }
            let end_max = updates[i + w_max];
            if pass2 {
                if !pass2_any_edited[a..=end_max].iter().any(|&e| e) {
                    continue;
                }
                let edited_int0_any = scene_ball_edited[a..=b].iter().any(|&e| e)
                    || (0..players).any(|pl| scene_car_edited[pl][a..=b].iter().any(|&e| e));
                if !recorded_touch_int0 && !edited_int0_any {
                    continue;
                }
            }
            if !window_needs_scene(frames, p, a, b, end_max) {
                continue;
            }
            let (Some(&start_car), Some(&target_b)) = (car_at(frames, a, p), car_at(frames, b, p))
            else {
                continue;
            };
            full_tape.clear();
            for r in a..end_max {
                if let Some(c) = car_at(frames, r, p) {
                    full_tape.push(c.controls);
                }
            }
            if full_tape.len() != end_max - a {
                continue;
            }
            if !arena.fill_snap_from_frame(frames, a, p, end_max - a, &mut snap) {
                continue;
            }
            if pass2 {
                let edited_int0 = scene_ball_edited[a..=b].iter().any(|&e| e)
                    || (0..players).any(|pl| {
                        snap.is_active(pl) && scene_car_edited[pl][a..=b].iter().any(|&e| e)
                    });
                if !recorded_touch_int0 && !edited_int0 {
                    continue;
                }
                let dep_edited = scene_ball_edited[a..=end_max].iter().any(|&e| e)
                    || (0..players).any(|pl| {
                        snap.is_active(pl)
                            && (pass2_traj_car_edited[pl][a..=end_max].iter().any(|&e| e)
                                || if pl == p {
                                    b < end_max
                                        && scene_car_edited[p][b + 1..=end_max].iter().any(|&e| e)
                                } else {
                                    scene_car_edited[pl][a..=end_max].iter().any(|&e| e)
                                })
                    });
                if !dep_edited {
                    continue;
                }
            }
            // Collect other cars' truth updates inside `(a..=end_max]` upfront so a single initial rollout
            // yields exact base states for `p`, ball, and all other cars (including any bumped car `o` in `(a..=b]`).
            other_targets.clear();
            for r in a + 1..=end_max {
                let idx = r - a - 1;
                for pl in 0..players {
                    if pl == p
                        || !snap.is_active(pl)
                        || frames[r].updates.car_updated.get(pl) != Some(&Some(true))
                    {
                        continue;
                    }
                    if let Some(&oc) = car_at(frames, r, pl) {
                        other_targets.push(OtherTarget {
                            player: pl,
                            idx,
                            car: oc,
                            pos: Vec3A::from(oc.body.position),
                            vel: Vec3A::from(oc.body.velocity),
                            base_state: CarState::DEFAULT,
                            base_err: 0.0,
                            base_flags: car_flags(&oc),
                            in_b_other: false,
                            include_in_res: false,
                        });
                    }
                }
            }
            arena.seed_and_cache_exact(
                &snap,
                p,
                &full_tape,
                l0,
                &other_targets,
                &mut base_p_buf,
                &mut base_ball_buf,
                &mut base_other_end0,
                &mut base_other_states,
            );

            if !interval_same_ok(frames, p, b, &base_p_buf[..l0]) {
                // Recover contact/touch windows where open-loop `base_p_buf` drifted past `SAME_POS_UU`
                // solely due to an interior ball/other-car truth snap or benign ground suspension bounce.
                let recovered = l0 >= 2
                    && car_at(frames, b - 1, p).is_some_and(|prev_row| {
                        let sim_prev = &base_p_buf[l0 - 2];
                        let dp = (sim_prev.phys.pos - Vec3A::from(prev_row.body.position)).length();
                        let dv = (sim_prev.phys.vel - Vec3A::from(prev_row.body.velocity)).length();
                        dp.is_finite()
                            && dv.is_finite()
                            && dp < 2.5
                            && dv < 35.0
                            && flags(sim_prev) == car_flags(prev_row)
                    })
                    && arena.roll_exact_span_into(
                        frames,
                        a,
                        b,
                        b,
                        p,
                        &full_tape[..l0],
                        None,
                        &mut recover_exact,
                    )
                    && (0..l0.saturating_sub(1)).all(|k| {
                        car_at(frames, a + k + 1, p)
                            .is_some_and(|row| exact_same_row_ok(&recover_exact.car_p_0[k], row))
                    });
                if !recovered {
                    continue;
                }
            }

            let start_gnd = start_car.internals.is_on_ground;
            let mut w_valid = 0usize;
            for k in 1..=w_max {
                let tk = updates[i + k];
                let idx = tk - a - 1;
                let Some(tc) = car_at(frames, tk, p) else {
                    break;
                };
                let st = &base_p_buf[idx];
                let pos_e = (st.phys.pos - Vec3A::from(tc.body.position)).length();
                if flags(st) != car_flags(tc)
                    || !flip_dir_ok(st, tc)
                    || !pos_e.is_finite()
                    || pos_e > SCENE_MAX_WINDOW_POS_ERR
                    || ground_transitions(start_gnd, &base_p_buf[..=idx])
                        != orig_rows_transitions(frames, p, a, tk)
                {
                    break;
                }
                w_valid = k;
            }
            if w_valid == 0 || (w_valid == 1 && !recorded_touch_int0) {
                continue;
            }

            let end = if w_valid >= 2 {
                updates[i + w_valid]
            } else {
                (b + TOUCH_TAIL_TICKS).min(end_max)
            };
            let total = end - a;
            if total <= l0 && w_valid < 2 {
                continue;
            }
            let l1 = if w_valid >= 2 {
                updates[i + 2] - a
            } else {
                total
            };
            done.scene_checked += 1;

            // Truncate rollout buffers, prefix cache & other-car targets to the active horizon `total`.
            base_p_buf.truncate(total);
            base_ball_buf.truncate(total);
            let keep_others = other_targets.partition_point(|ot| ot.idx < total);
            other_targets.truncate(keep_others);
            base_other_states.truncate(keep_others);
            arena.exact_cache.truncate(total, keep_others);

            // Detect clean single-car bump neighborhood inside `[a, b]`: if exactly one other car `o` is
            // within `BUMP_CAR_DIST` of `p` in `[a, b]` and has a truth update `b_other` in `[b, end]`
            // with no third car or ball contact/wall on `o`, unlock in-interval bump shooting.
            let mut close_count = 0usize;
            let mut single_close = 0usize;
            if active_bump_int0 {
                for pl in 0..players {
                    if pl == p {
                        continue;
                    }
                    let is_close = (a..=b).any(|r| {
                        car_at(frames, r, p)
                            .zip(car_at(frames, r, pl))
                            .is_some_and(|(cp, co)| {
                                (Vec3A::from(cp.body.position) - Vec3A::from(co.body.position))
                                    .length()
                                    < BUMP_CAR_DIST
                            })
                    });
                    if is_close {
                        single_close = pl;
                        close_count += 1;
                        if close_count > 1 {
                            break;
                        }
                    }
                }
            }
            let allow_bump_other: Option<(usize, usize)> = if close_count == 1 {
                let o = single_close;
                let b_o =
                    (b..=end).find(|&r| frames[r].updates.car_updated.get(o) == Some(&Some(true)));
                b_o.and_then(|bo| {
                    let third_car_near_o = (0..players).any(|pl| {
                        pl != p
                            && pl != o
                            && (a..=bo).any(|r| {
                                car_at(frames, r, o).zip(car_at(frames, r, pl)).is_some_and(
                                    |(co, c3)| {
                                        (Vec3A::from(co.body.position)
                                            - Vec3A::from(c3.body.position))
                                        .length()
                                            < BUMP_CAR_DIST
                                    },
                                )
                            })
                    });
                    (!third_car_near_o
                        && !has_own_ball_contact(frames, o, a, bo)
                        && !span_has_wall(frames, o, a, bo))
                    .then_some((o, bo))
                })
            } else {
                None
            };

            let close_other_in_window = min_other_car_dist(frames, p, a, end) < SCENE_CAR_DIST;
            let mut base_other_sum = 0.0f32;
            for (ot, &bs) in other_targets.iter_mut().zip(&base_other_states) {
                ot.base_state = bs;
                ot.base_err = state_error(&bs, &ot.car, 0.0);
                ot.base_flags = flags(&bs);
                ot.in_b_other = allow_bump_other
                    .is_some_and(|(bo_p, bo_r)| ot.player == bo_p && a + ot.idx < bo_r);
                ot.include_in_res = if allow_bump_other.is_some_and(|(bo_p, _)| ot.player == bo_p) {
                    ot.base_err < 120.0
                } else {
                    close_other_in_window && ot.base_err > 1.0 && ot.base_err < 120.0
                };
                base_other_sum += ot.base_err;
            }

            // Collect ball truth updates inside `(a..=end]` and verify in-touch ball propagation safety.
            // Strictly require a recorded `ball_contact` for `p` inside `[a, b]` before allowing in-interval
            // ball edits (keeps `ball:free` intervals bit-exact `<= 1e-4 UU`).
            let b_ball = (b..=end).find(|&r| frames[r].updates.ball_ticks_since_update == Some(0));
            let allow_in_touch_ball = recorded_touch_int0
                && b_ball.is_some_and(|bb| {
                    ball_same_ok(frames, a, bb.min(b), &base_ball_buf)
                        && !other_ball_contact(frames, p, a, bb)
                });
            let first_touch_row = (a..=end).find(|&r| {
                frames[r]
                    .game
                    .ball_contacts
                    .iter()
                    .any(|c| c.player.is_some_and(|pl| usize::from(pl) == p))
                    || min_ball_dist(frames, p, r, r) < SCENE_BALL_INT0_DIST
            });
            let has_any_ball_interaction =
                first_touch_row.is_some() || min_ball_dist(frames, p, a, end) < BALL_GUARD_DIST;

            ball_targets.clear();
            let mut base_ball_sum = 0.0f32;
            if has_any_ball_interaction {
                for r in a + 1..=end {
                    if frames[r].updates.ball_ticks_since_update != Some(0) {
                        continue;
                    }
                    let idx = r - a - 1;
                    let body = frames[r].state.ball.body;
                    let (bp, bv, ba) = ball_pos_vel_ang_err(&base_ball_buf[idx], &body);
                    let be = ball_body_error(&base_ball_buf[idx], &body);
                    if !(be.is_finite() && bp.is_finite() && bv.is_finite() && ba.is_finite()) {
                        continue;
                    }
                    let active =
                        first_touch_row.is_some_and(|ft| r >= ft) && ball_targets.len() < 6;
                    base_ball_sum += be;
                    ball_targets.push(SceneBallTarget {
                        target: BallTarget {
                            idx,
                            pos: Vec3A::from(body.position),
                            vel: Vec3A::from(body.velocity),
                            body,
                        },
                        base_pos_err: bp,
                        base_vel_err: bv,
                        base_ang_err: ba,
                        base_err: be,
                        in_b_ball: b_ball.is_some_and(|bb| r <= bb),
                        active_in_res: active,
                    });
                }
            }
            if w_valid == 1 && !ball_targets.iter().any(|b| b.active_in_res) {
                continue;
            }

            let orig_tr = orig_rows_transitions(frames, p, a, end);
            let orig_tr0 = orig_rows_transitions(frames, p, a, b);
            if ground_transitions(start_gnd, &base_p_buf) != orig_tr {
                continue;
            }
            let strict_wall_gnd = orig_tr0.0 > 0
                && start_car.body.position[2] > 150.0
                && !full_tape[..l0].iter().any(|c| c.jump);

            base_rolled.clear();
            base_rolled.extend_from_slice(&base_p_buf);
            base_ball_rolled.clear();
            base_ball_rolled.extend_from_slice(&base_ball_buf);
            let orig_ball_end0 = base_ball_rolled[l0 - 1];
            orig_other_end0.clear();
            orig_other_end0.extend_from_slice(&base_other_end0);
            base_other_end0_snap.clear();
            base_other_end0_snap.extend_from_slice(&orig_other_end0);
            let orig_end0 = base_rolled[l0 - 1];
            let mut base_end0 = orig_end0;
            let mut boost_changed = false;
            let mut disc_edited = false;

            // Check whether window has meaningful error worth optimizing.
            let mut max_pos = 0.0f32;
            let mut max_vel_tail = 0.0f32;
            let mut max_rot = 0.0f32;
            let mut max_ang = 0.0f32;
            let mut max_boost_err = 0.0f32;
            for k in 1..=w_valid {
                let tk = updates[i + k];
                let idx = tk - a - 1;
                let tc = car_at(frames, tk, p).expect("eligible");
                let (pe, ve, re, ae) = comp_errors(&base_rolled[idx], tc);
                max_pos = max_pos.max(pe);
                if k >= 2 || w_valid == 1 {
                    max_vel_tail = max_vel_tail.max(ve);
                }
                max_rot = max_rot.max(re);
                max_ang = max_ang.max(ae);
                if no_boost_pickup(frames, p, a, tk) {
                    let be = (base_rolled[idx].boost - tc.boost).abs();
                    if be < 4.0 {
                        max_boost_err = max_boost_err.max(be);
                    }
                }
            }
            let max_ball_err = ball_targets
                .iter()
                .filter(|bt| bt.active_in_res)
                .map(|bt| bt.base_err)
                .fold(0.0f32, f32::max);
            let ball_worthy = if recorded_touch_int0 {
                max_ball_err > 0.35
            } else {
                max_ball_err > SCENE_NON_TOUCH_BALL_WORTHY
            };
            let worthy = if pass2 {
                max_pos >= SCENE_PASS2_POS_UU || max_ball_err >= SCENE_PASS2_BALL_ERR
            } else if recorded_touch_int0 {
                ball_worthy
                    || max_pos >= SKIP_POS_UU
                    || max_vel_tail >= SKIP_VEL_TAIL_UUS
                    || max_rot >= SKIP_ROT_RAD
                    || max_ang >= SKIP_ANG_RADS
            } else {
                ball_worthy
                    || max_pos >= SCENE_NON_TOUCH_POS_UU
                    || max_vel_tail >= SCENE_NON_TOUCH_VEL_TAIL_UUS
                    || max_rot >= SCENE_NON_TOUCH_ROT_RAD
            };
            if !worthy {
                continue;
            }

            let prev_ctrl = a
                .checked_sub(1)
                .and_then(|r| car_at(frames, r, p))
                .map(|c| c.controls);
            let prev_jump = prev_ctrl.is_some_and(|c| c.jump);
            let has_boost_edge = (1..l0).any(|k| full_tape[k].boost != full_tape[k - 1].boost)
                || prev_ctrl.is_some_and(|c| c.boost != full_tape[0].boost)
                || target_b.controls.boost != full_tape[l0 - 1].boost;
            let has_hb_edge = (1..l0).any(|k| full_tape[k].handbrake != full_tape[k - 1].handbrake)
                || prev_ctrl.is_some_and(|c| c.handbrake != full_tape[0].handbrake)
                || target_b.controls.handbrake != full_tape[l0 - 1].handbrake;
            let has_jump_edge = (1..l0).any(|k| full_tape[k].jump != full_tape[k - 1].jump)
                || prev_jump != full_tape[0].jump
                || target_b.controls.jump != full_tape[l0 - 1].jump;

            // Stage 1: Full-scene discrete `boost` / `handbrake` / `jump` edge search on `[a .. end]`
            // (Pass 0 only, gated to touch windows or high car/boost error).
            let run_disc = !pass2
                && (has_boost_edge || has_hb_edge || has_jump_edge)
                && total <= SCENE_MAX_TICKS
                && (recorded_touch_int0
                    || max_pos >= SCENE_DISC_POS_UU
                    || max_vel_tail >= SCENE_DISC_VEL_TAIL_UUS
                    || max_boost_err >= SCENE_DISC_BOOST_ERR);
            if run_disc {
                let w_disc = w_valid.min(DISC_MAX_UPDATES);
                let w_norm_d = UPDATE_WEIGHTS[..w_disc]
                    .iter()
                    .map(|w| w * w)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                d_targets.clear();
                for k in 1..=w_disc {
                    let tk = updates[i + k];
                    let idx = tk - a - 1;
                    let tc = *car_at(frames, tk, p).expect("eligible");
                    let st = &base_rolled[idx];
                    let no_pad_k = no_boost_pickup(frames, p, a, tk);
                    let check_b = no_pad_k && (st.boost - tc.boost).abs() < 4.0;
                    d_targets.push(WindowTarget {
                        idx,
                        car: tc,
                        pos: Vec3A::from(tc.body.position),
                        vel: Vec3A::from(tc.body.velocity),
                        rot: rot_mat(&tc),
                        ang: Vec3A::from(tc.body.angular_velocity),
                        flags: car_flags(&tc),
                        base_boost: st.boost,
                        check_boost: check_b,
                        weight: UPDATE_WEIGHTS[k - 1] / w_norm_d,
                    });
                }
                let all_boost_checked =
                    total >= 14 && w_disc >= 2 && d_targets.iter().all(|t| t.check_boost);
                let disc_ctx = SceneEvalCtx {
                    targets: &d_targets,
                    ball_targets: &ball_targets,
                    other_targets: &other_targets,
                    base_ball: &base_ball_rolled,
                    base_other_end0: &base_other_end0_snap,
                    l0,
                    p,
                    start_gnd,
                    orig_tr,
                    allow_in_touch_ball,
                    allow_bump_other,
                    has_any_ball_interaction,
                    base_ball_sum,
                    base_other_sum,
                };
                if let Some((mut cur_cost, base_boost_sum)) = eval_scene_disc(
                    &disc_ctx,
                    &base_rolled,
                    &base_ball_rolled,
                    &d_targets,
                    orig_tr,
                ) {
                    cur_tape.clear();
                    cur_tape.extend_from_slice(&full_tape[..total]);
                    let mut stage1_edited = false;
                    for _ in 0..DISC_MOVES {
                        let mut best_meta: Option<(f32, f32, bool)> = None;
                        let mut try_cand = |cand: &[Controls], dist: usize, is_boost: bool| {
                            if is_boost && !all_boost_checked {
                                return;
                            }
                            let completed = arena.roll_exact_cached_guarded(
                                &snap,
                                p,
                                cand,
                                l0,
                                &other_targets,
                                &mut trial_p_buf,
                                &mut trial_ball_buf,
                                &mut trial_other_end0,
                                &mut trial_other_states,
                                true,
                                |car0, ball0, other0| {
                                    let others_ok =
                                        other0.iter().zip(&base_other_end0_snap).enumerate().all(
                                            |(pl, (co, bo))| {
                                                pl == p
                                                    || allow_bump_other
                                                        .is_some_and(|(bo_p, _)| pl == bo_p)
                                                    || car_untouched_ok(co, bo)
                                            },
                                        );
                                    let ball0_ok = allow_in_touch_ball
                                        || ball_untouched_ok(ball0, &base_ball_rolled[l0 - 1]);
                                    others_ok
                                        && ball0_ok
                                        && ground_transitions(start_gnd, car0) == orig_tr0
                                        && (!strict_wall_gnd
                                            || ground_seq_matches(frames, p, a, car0))
                                        && pareto_end0_ok(
                                            &car0[l0 - 1],
                                            &base_end0,
                                            &target_b,
                                            d_targets[0].check_boost,
                                            false,
                                        )
                                },
                            );
                            if !completed {
                                return;
                            }
                            if check_scene_guards(
                                &disc_ctx,
                                &trial_ball_buf,
                                &trial_other_end0,
                                &trial_other_states,
                            ) != GuardVerdict::Pass
                            {
                                return;
                            }
                            if ground_transitions(start_gnd, &trial_p_buf[..l0]) != orig_tr0 {
                                return;
                            }
                            if strict_wall_gnd
                                && !ground_seq_matches(frames, p, a, &trial_p_buf[..l0])
                            {
                                return;
                            }
                            let cand_end0 = trial_p_buf[l0 - 1];
                            if !pareto_end0_ok(
                                &cand_end0,
                                &base_end0,
                                &target_b,
                                d_targets[0].check_boost,
                                false,
                            ) {
                                return;
                            }
                            if is_boost {
                                if trial_p_buf[total - 1].is_boosting
                                    && !base_rolled[total - 1].is_boosting
                                {
                                    return;
                                }
                            } else if d_targets.iter().any(|t| {
                                (trial_p_buf[t.idx].boost - t.base_boost).abs()
                                    > PARETO_BOOST_STRICT
                            }) {
                                return;
                            }
                            let Some((cost, b_sum)) = eval_scene_disc(
                                &disc_ctx,
                                &trial_p_buf,
                                &trial_ball_buf,
                                &d_targets,
                                orig_tr,
                            ) else {
                                return;
                            };
                            if is_boost && b_sum > base_boost_sum + PARETO_BOOST_STRICT {
                                return;
                            }
                            let gain = cur_cost - (cost + 0.02 * dist as f32);
                            if gain > DISC_MIN_GAIN
                                && best_meta.is_none_or(|(best_gain, _, _)| gain > best_gain)
                            {
                                best_meta = Some((gain, cost, is_boost));
                                best_disc_tape.clear();
                                best_disc_tape.extend_from_slice(cand);
                            }
                        };

                        if has_boost_edge && all_boost_checked {
                            for at in 1..l0 {
                                if cur_tape[at].boost == cur_tape[at - 1].boost {
                                    continue;
                                }
                                let lo = at.saturating_sub(DISC_REACH);
                                let hi = (at + DISC_REACH).min(l0);
                                for to in lo..=hi {
                                    if to == at {
                                        continue;
                                    }
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    let (rows, val) = if to > at {
                                        (at..to, cur_tape[at - 1].boost)
                                    } else {
                                        (to..at, cur_tape[at].boost)
                                    };
                                    for row in rows {
                                        cand_tape[row].boost = val;
                                    }
                                    try_cand(&cand_tape, to.abs_diff(at), true);
                                }
                            }
                            if let Some(prev_c) = prev_ctrl
                                && prev_c.boost != cur_tape[0].boost
                            {
                                for to in 1..=DISC_REACH.min(l0) {
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    for row in &mut cand_tape[..to] {
                                        row.boost = prev_c.boost;
                                    }
                                    try_cand(&cand_tape, to, true);
                                }
                            }
                            if target_b.controls.boost != cur_tape[l0 - 1].boost {
                                for to in l0.saturating_sub(DISC_REACH)..l0 {
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    for row in &mut cand_tape[to..l0] {
                                        row.boost = target_b.controls.boost;
                                    }
                                    try_cand(&cand_tape, l0 - to, true);
                                }
                            }
                        }

                        if has_hb_edge {
                            for at in 1..l0 {
                                if cur_tape[at].handbrake == cur_tape[at - 1].handbrake {
                                    continue;
                                }
                                let lo = at.saturating_sub(DISC_REACH);
                                let hi = (at + DISC_REACH).min(l0);
                                for to in lo..=hi {
                                    if to == at {
                                        continue;
                                    }
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    let (rows, val) = if to > at {
                                        (at..to, cur_tape[at - 1].handbrake)
                                    } else {
                                        (to..at, cur_tape[at].handbrake)
                                    };
                                    for row in rows {
                                        cand_tape[row].handbrake = val;
                                    }
                                    try_cand(&cand_tape, to.abs_diff(at), false);
                                }
                            }
                            if let Some(prev_c) = prev_ctrl
                                && prev_c.handbrake != cur_tape[0].handbrake
                            {
                                for to in 1..=DISC_REACH.min(l0) {
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    for row in &mut cand_tape[..to] {
                                        row.handbrake = prev_c.handbrake;
                                    }
                                    try_cand(&cand_tape, to, false);
                                }
                            }
                            if target_b.controls.handbrake != cur_tape[l0 - 1].handbrake {
                                for to in l0.saturating_sub(DISC_REACH)..l0 {
                                    cand_tape.clear();
                                    cand_tape.extend_from_slice(&cur_tape);
                                    for row in &mut cand_tape[to..l0] {
                                        row.handbrake = target_b.controls.handbrake;
                                    }
                                    try_cand(&cand_tape, l0 - to, false);
                                }
                            }
                        }

                        if has_jump_edge {
                            for_each_scene_jump_candidate(
                                &cur_tape,
                                l0,
                                prev_jump,
                                target_b.controls.jump,
                                start_gnd,
                                &base_rolled[..l0],
                                SCENE_JUMP_REACH,
                                &mut cand_tape,
                                |tried, dist| try_cand(tried, dist, false),
                            );
                        }

                        let Some((_, new_cost, is_boost)) = best_meta else {
                            break;
                        };
                        cur_cost = new_cost;
                        std::mem::swap(&mut cur_tape, &mut best_disc_tape);
                        boost_changed |= is_boost;
                        stage1_edited = true;
                        disc_edited = true;
                        done.scene_switches += 1;
                        arena.sync_exact_cache(&snap, p, &cur_tape, l0, &other_targets);
                    }

                    if stage1_edited {
                        full_tape[..l0].copy_from_slice(&cur_tape[..l0]);
                        base_rolled.clear();
                        base_rolled.extend_from_slice(&arena.exact_cache.car_p[..total]);
                        base_ball_rolled.clear();
                        base_ball_rolled.extend_from_slice(&arena.exact_cache.ball[..total]);
                        base_other_end0_snap.clear();
                        base_other_end0_snap.extend_from_slice(&arena.exact_cache.other_end0);
                        base_other_states.clear();
                        base_other_states.extend_from_slice(&arena.exact_cache.other_states);
                        base_end0 = base_rolled[l0 - 1];
                        // Refresh base ball/other metrics after Stage 1 edit for Stage 2 re-coupling.
                        base_ball_sum = 0.0;
                        for bt in &mut ball_targets {
                            let (bp, bv, ba) = ball_pos_vel_ang_err(
                                &base_ball_rolled[bt.target.idx],
                                &bt.target.body,
                            );
                            let be =
                                ball_body_error(&base_ball_rolled[bt.target.idx], &bt.target.body);
                            bt.base_pos_err = bp;
                            bt.base_vel_err = bv;
                            bt.base_ang_err = ba;
                            bt.base_err = be;
                            base_ball_sum += be;
                        }
                        base_other_sum = 0.0;
                        for (ot, &bs) in other_targets.iter_mut().zip(&base_other_states) {
                            ot.base_state = bs;
                            ot.base_err = state_error(&bs, &ot.car, 0.0);
                            ot.base_flags = flags(&bs);
                            base_other_sum += ot.base_err;
                        }
                    }
                }
            }

            // Stage 2: Full-scene continuous multi-interval LM jointly optimizing car `p` + post-touch ball.
            let base_tape = &full_tape[..total];
            let w_norm = UPDATE_WEIGHTS[..w_valid]
                .iter()
                .map(|w| w * w)
                .sum::<f32>()
                .sqrt()
                .max(1e-6);
            targets.clear();
            for k in 1..=w_valid {
                let tk = updates[i + k];
                let idx = tk - a - 1;
                let tc = *car_at(frames, tk, p).expect("eligible");
                targets.push(WindowTarget {
                    idx,
                    car: tc,
                    pos: Vec3A::from(tc.body.position),
                    vel: Vec3A::from(tc.body.velocity),
                    rot: rot_mat(&tc),
                    ang: Vec3A::from(tc.body.angular_velocity),
                    flags: car_flags(&tc),
                    base_boost: base_rolled[idx].boost,
                    check_boost: false,
                    weight: UPDATE_WEIGHTS[k - 1] / w_norm,
                });
            }

            gnd_mask.clear();
            for k in 0..total {
                gnd_mask.push(if k == 0 {
                    start_gnd
                } else {
                    base_rolled[k - 1].is_on_ground()
                });
            }
            jump_edge_mask.clear();
            for k in 0..total {
                let prev_j = if k == 0 {
                    prev_jump
                } else {
                    base_tape[k - 1].jump
                };
                jump_edge_mask.push(base_tape[k].jump && !prev_j);
            }
            let cancel_sign = if start_car.internals.is_flipping
                && start_car.internals.flip_relative_torque[1].abs() > 0.01
            {
                start_car.internals.flip_relative_torque[1].signum()
            } else {
                base_rolled[..l0]
                    .iter()
                    .find(|s| s.is_flipping && s.flip_rel_torque.y.abs() > 0.01)
                    .map_or(0.0, |s| s.flip_rel_torque.y.signum())
            };
            let end0_gnd = base_end0.is_on_ground();
            let any_boost = base_tape.iter().any(|c| c.boost);
            let any_land = gnd_mask.iter().any(|&g| g);
            let want_air_rot = any_boost
                || any_land
                || ball_worthy
                || max_rot >= 0.25_f32.to_radians()
                || max_ang >= 0.08;
            let want_air_throttle = max_pos >= 0.20 || max_vel_tail >= 4.0 || ball_worthy;
            let high_err = max_pos >= HIGH_ERR_POS || max_rot >= HIGH_ERR_ROT_RAD || ball_worthy;
            let is_touch_or_bump = recorded_touch_int0 || allow_bump_other.is_some();
            let lm_iters = if is_touch_or_bump {
                if max_pos >= THREE_ITER_POS || max_rot >= THREE_ITER_ROT_RAD || ball_worthy {
                    3
                } else {
                    2
                }
            } else if max_pos >= SCENE_NON_TOUCH_TWO_ITER_POS_UU {
                2
            } else {
                1
            };
            let (params, int0_params) = build_params(
                l0,
                l1,
                total,
                base_tape,
                &gnd_mask,
                &jump_edge_mask,
                end0_gnd,
                cancel_sign,
                want_air_rot,
                want_air_throttle,
                high_err,
            );
            let dim = params.len();

            let eval_ctx = SceneEvalCtx {
                targets: &targets,
                ball_targets: &ball_targets,
                other_targets: &other_targets,
                base_ball: &base_ball_rolled,
                base_other_end0: &base_other_end0_snap,
                l0,
                p,
                start_gnd,
                orig_tr,
                allow_in_touch_ball,
                allow_bump_other,
                has_any_ball_interaction,
                base_ball_sum,
                base_other_sum,
            };

            let mut has_cont = false;
            let mut cont_ball0 = BallState::default();

            if dim > 0
                && int0_params > 0
                && let Some(base_err) = eval_scene_cont(
                    &eval_ctx,
                    &base_rolled,
                    &base_ball_rolled,
                    &base_other_states,
                    &mut res_buf,
                )
            {
                let res_dim = res_buf.len();
                let orig_loss = res_buf.iter().map(|x| x * x).sum::<f32>();
                seed_tape.clear();
                seed_tape.extend_from_slice(base_tape);
                let mut has_seed_rolled = false;
                let mut best_err = base_err;
                let mut base_loss_0 = orig_loss;

                // Optional braking-cliff / flip-cancel half-space seeds on high-error contact/touch interval 0.
                let all_gnd0 = gnd_mask[..l0].iter().all(|&g| g);
                let all_air0 = gnd_mask[..l0].iter().all(|&g| !g);
                if all_gnd0
                    && high_err
                    && !base_tape[..l0].iter().all(|c| c.boost)
                    && (max_pos >= 0.45 || max_vel_tail >= 10.0 || ball_worthy)
                {
                    let fwd = rot_mat(&start_car).x_axis;
                    let v_fwd = Vec3A::from(start_car.body.velocity).dot(fwd);
                    let dv_fwd =
                        (targets[0].vel - base_end0.phys.vel).dot(base_end0.phys.rot_mat.x_axis);
                    let alt_val = if (v_fwd > 120.0 && dv_fwd < -35.0)
                        || (v_fwd < -120.0
                            && dv_fwd < -35.0
                            && base_tape[..l0].iter().any(|c| c.throttle > 0.0))
                    {
                        Some(-1.0_f32)
                    } else if (v_fwd < -120.0 && dv_fwd > 35.0)
                        || (v_fwd > 120.0
                            && dv_fwd > 35.0
                            && base_tape[..l0].iter().any(|c| c.throttle < 0.0))
                    {
                        Some(1.0_f32)
                    } else {
                        None
                    };
                    if let Some(alt_val) = alt_val {
                        for val in [alt_val, 0.0_f32] {
                            cand_tape.clear();
                            cand_tape.extend_from_slice(base_tape);
                            for c in &mut cand_tape[..l0] {
                                c.throttle = val;
                            }
                            arena.roll_exact_cached(
                                &snap,
                                p,
                                &cand_tape,
                                l0,
                                &other_targets,
                                &mut trial_p_buf,
                                &mut trial_ball_buf,
                                &mut trial_other_end0,
                                &mut trial_other_states,
                            );
                            if check_scene_guards(
                                &eval_ctx,
                                &trial_ball_buf,
                                &trial_other_end0,
                                &trial_other_states,
                            ) == GuardVerdict::Pass
                                && ground_transitions(start_gnd, &trial_p_buf[..l0]) == orig_tr0
                                && (!strict_wall_gnd
                                    || ground_seq_matches(frames, p, a, &trial_p_buf[..l0]))
                                && pareto_end0_ok(
                                    &trial_p_buf[l0 - 1],
                                    &orig_end0,
                                    &target_b,
                                    false,
                                    true,
                                )
                                && let Some(err) = eval_scene_cont(
                                    &eval_ctx,
                                    &trial_p_buf,
                                    &trial_ball_buf,
                                    &trial_other_states,
                                    &mut trial_res,
                                )
                            {
                                let l_sq: f32 = trial_res.iter().map(|x| x * x).sum();
                                if err < best_err - 0.15 && l_sq < base_loss_0 * 0.90 {
                                    best_err = err;
                                    base_loss_0 = l_sq;
                                    std::mem::swap(&mut res_buf, &mut trial_res);
                                    seed_tape.clear();
                                    seed_tape.extend_from_slice(&cand_tape);
                                    seed_rolled_buf.clear();
                                    seed_rolled_buf.extend_from_slice(&trial_p_buf);
                                    has_seed_rolled = true;
                                    cont_tape_buf.clear();
                                    cont_tape_buf.extend_from_slice(&cand_tape);
                                    cont_rolled0_buf.clear();
                                    cont_rolled0_buf.extend_from_slice(&trial_p_buf[..l0]);
                                    cont_ball0 = trial_ball_buf[l0 - 1];
                                    cont_other0_buf.clear();
                                    cont_other0_buf.extend_from_slice(&trial_other_end0);
                                    has_cont = true;
                                }
                            }
                        }
                    }
                } else if all_air0 && high_err && cancel_sign != 0.0 {
                    for val in [cancel_sign, 0.0_f32] {
                        cand_tape.clear();
                        cand_tape.extend_from_slice(base_tape);
                        let mut changed = false;
                        for k in 0..l0 {
                            if !jump_edge_mask[k] && (cand_tape[k].pitch - val).abs() > 0.05 {
                                cand_tape[k].pitch = val;
                                changed = true;
                            }
                        }
                        if !changed {
                            continue;
                        }
                        arena.roll_exact_cached(
                            &snap,
                            p,
                            &cand_tape,
                            l0,
                            &other_targets,
                            &mut trial_p_buf,
                            &mut trial_ball_buf,
                            &mut trial_other_end0,
                            &mut trial_other_states,
                        );
                        if check_scene_guards(
                            &eval_ctx,
                            &trial_ball_buf,
                            &trial_other_end0,
                            &trial_other_states,
                        ) == GuardVerdict::Pass
                            && ground_transitions(start_gnd, &trial_p_buf[..l0]) == orig_tr0
                            && pareto_end0_ok(
                                &trial_p_buf[l0 - 1],
                                &orig_end0,
                                &target_b,
                                false,
                                true,
                            )
                            && let Some(err) = eval_scene_cont(
                                &eval_ctx,
                                &trial_p_buf,
                                &trial_ball_buf,
                                &trial_other_states,
                                &mut trial_res,
                            )
                        {
                            let l_sq: f32 = trial_res.iter().map(|x| x * x).sum();
                            if err < best_err - 0.15 && l_sq < base_loss_0 * 0.90 {
                                best_err = err;
                                base_loss_0 = l_sq;
                                std::mem::swap(&mut res_buf, &mut trial_res);
                                seed_tape.clear();
                                seed_tape.extend_from_slice(&cand_tape);
                                seed_rolled_buf.clear();
                                seed_rolled_buf.extend_from_slice(&trial_p_buf);
                                has_seed_rolled = true;
                                cont_tape_buf.clear();
                                cont_tape_buf.extend_from_slice(&cand_tape);
                                cont_rolled0_buf.clear();
                                cont_rolled0_buf.extend_from_slice(&trial_p_buf[..l0]);
                                cont_ball0 = trial_ball_buf[l0 - 1];
                                cont_other0_buf.clear();
                                cont_other0_buf.extend_from_slice(&trial_other_end0);
                                has_cont = true;
                            }
                        }
                    }
                }

                let mut u = [0.0f32; MAX_DIM];
                let loss_of = |u: &[f32; MAX_DIM], r: &[f32]| -> f32 {
                    let res_sq: f32 = r.iter().map(|x| x * x).sum();
                    let pri_sq: f32 = params
                        .iter()
                        .enumerate()
                        .map(|(j, pr)| pr.prior_w * pr.prior_w * u[j] * u[j])
                        .sum();
                    res_sq + pri_sq
                };
                let mut cur_loss = loss_of(&u, &res_buf);
                let mut best_loss = cur_loss;
                cur_tape.clear();
                cur_tape.extend_from_slice(&seed_tape);
                cur_rolled_p.clear();
                if has_seed_rolled {
                    cur_rolled_p.extend_from_slice(&seed_rolled_buf);
                } else {
                    cur_rolled_p.extend_from_slice(&base_rolled);
                }
                let mut lambda = 1.0f64;
                let mut w0_scale = 1.0f64;
                let mut w_ball_scale = 1.0f64;
                let mut w_other_scale = 1.0f64;
                let mut jac_valid = false;
                let mut jac_is_broyden = false;
                let mut broyden_refreshes = 0usize;
                let mut zero_phys_mask = 0u8;
                let any_roll_cap = params.iter().any(|pr| pr.cap_roll_no_tag);
                let min_rel_drop = if is_touch_or_bump {
                    0.10
                } else {
                    SCENE_NON_TOUCH_ITER0_MIN_REL_DROP
                };
                jac_buf.resize(dim * res_dim, 0.0);
                let jac = &mut jac_buf[..dim * res_dim];
                let r0_end = 12usize.min(res_dim);
                let ball_res_lo = (12 * targets.len()).min(res_dim);
                let n_active_ball = ball_targets.iter().filter(|b| b.active_in_res).count();
                let ball_res_hi = (ball_res_lo + 6 * n_active_ball).min(res_dim);
                let other_res_lo = ball_res_hi;
                let other_res_hi = res_dim;

                for iter in 0..lm_iters {
                    if !jac_valid {
                        arena.sync_exact_cache(&snap, p, &cur_tape, l0, &other_targets);
                        // 0 = lazy uninitialized, 1 = `step_tick_probe()` ready, 2 = exact `step_tick()` fallback.
                        let mut probe_mode: u8 = if dim >= 2 { 0 } else { 2 };
                        let mut probe_ball_end0 = BallState::default();
                        zero_phys_mask = 0;
                        for (j, pr) in params.iter().enumerate() {
                            let first_step = pr.first_fd_sign * FD_STEP;
                            let mut found_col = false;
                            // Probe `+first_step`, falling back to `-first_step` on saturation or flag boundary;
                            // never reject FD probes on error-increase guards (guards apply to LM step acceptance).
                            for step_try in [first_step, -first_step] {
                                let mut up = u;
                                up[j] += step_try;
                                apply_params_into(
                                    &seed_tape,
                                    &params,
                                    &up,
                                    &gnd_mask,
                                    &jump_edge_mask,
                                    &mut probe_tape,
                                );
                                if tapes_bits_eq(&probe_tape, &cur_tape) {
                                    continue;
                                }
                                if probe_has_zero_physics_effect(
                                    &snap.cars[p].0,
                                    &cur_rolled_p,
                                    &cur_tape,
                                    &probe_tape,
                                    pr.lo,
                                    pr.hi,
                                ) {
                                    break;
                                }
                                if probe_mode == 0 {
                                    if j + 1 >= dim {
                                        probe_mode = 2;
                                    } else {
                                        let min_lo = params[j..]
                                            .iter()
                                            .map(|pm| pm.lo)
                                            .min()
                                            .unwrap_or(0)
                                            .min(total);
                                        let max_hi = params[j..]
                                            .iter()
                                            .map(|pm| pm.hi)
                                            .max()
                                            .unwrap_or(0)
                                            .min(total);
                                        arena.build_probe_cache(
                                            &snap,
                                            min_lo,
                                            max_hi,
                                            &other_targets,
                                        );
                                        if arena.probe_cache.ball.len() >= l0
                                            && arena.probe_cache.other_end0.len() == players
                                            && eval_scene_cont(
                                                &eval_ctx,
                                                &arena.probe_cache.car_p,
                                                &arena.probe_cache.ball,
                                                &arena.probe_cache.other_states,
                                                &mut probe_base_res,
                                            )
                                            .is_some()
                                            && probe_base_res.len() == res_dim
                                        {
                                            probe_ball_end0 = arena.probe_cache.ball[l0 - 1];
                                            probe_other_end0.clear();
                                            probe_other_end0
                                                .extend_from_slice(&arena.probe_cache.other_end0);
                                            probe_mode = 1;
                                        } else {
                                            probe_mode = 2;
                                        }
                                    }
                                }
                                let fd_completed = if probe_mode == 1 {
                                    arena.roll_probe_cached_guarded(
                                        &snap,
                                        p,
                                        &probe_tape,
                                        l0,
                                        &other_targets,
                                        &mut trial_p_buf,
                                        &mut trial_ball_buf,
                                        &mut trial_other_end0,
                                        &mut trial_other_states,
                                        true,
                                        |_, ball0, other0| {
                                            let fd_other0_ok = other0
                                                .iter()
                                                .zip(&probe_other_end0)
                                                .enumerate()
                                                .all(|(pl, (co, bo))| {
                                                    pl == p
                                                        || allow_bump_other
                                                            .is_some_and(|(bo_p, _)| pl == bo_p)
                                                        || car_untouched_ok(co, bo)
                                                });
                                            let fd_ball0_ok = allow_in_touch_ball
                                                || ball_untouched_ok(ball0, &probe_ball_end0);
                                            fd_other0_ok && fd_ball0_ok
                                        },
                                    )
                                } else {
                                    arena.roll_exact_cached_guarded(
                                        &snap,
                                        p,
                                        &probe_tape,
                                        l0,
                                        &other_targets,
                                        &mut trial_p_buf,
                                        &mut trial_ball_buf,
                                        &mut trial_other_end0,
                                        &mut trial_other_states,
                                        true,
                                        |_, ball0, other0| {
                                            let fd_other0_ok = other0
                                                .iter()
                                                .zip(&base_other_end0_snap)
                                                .enumerate()
                                                .all(|(pl, (co, bo))| {
                                                    pl == p
                                                        || allow_bump_other
                                                            .is_some_and(|(bo_p, _)| pl == bo_p)
                                                        || car_untouched_ok(co, bo)
                                                });
                                            let fd_ball0_ok = allow_in_touch_ball
                                                || ball_untouched_ok(
                                                    ball0,
                                                    &base_ball_rolled[l0 - 1],
                                                );
                                            fd_other0_ok && fd_ball0_ok
                                        },
                                    )
                                };
                                if !fd_completed {
                                    continue;
                                }
                                let (ref_other0, ref_ball0, fd_base_res): (
                                    &[CarState],
                                    &BallState,
                                    &[f32],
                                ) = if probe_mode == 1 {
                                    (&probe_other_end0, &probe_ball_end0, &probe_base_res)
                                } else {
                                    (&base_other_end0_snap, &base_ball_rolled[l0 - 1], &res_buf)
                                };
                                let fd_other0_ok = trial_other_end0
                                    .iter()
                                    .zip(ref_other0)
                                    .enumerate()
                                    .all(|(pl, (co, bo))| {
                                        pl == p
                                            || allow_bump_other.is_some_and(|(bo_p, _)| pl == bo_p)
                                            || car_untouched_ok(co, bo)
                                    });
                                let fd_ball0_ok = allow_in_touch_ball
                                    || ball_untouched_ok(&trial_ball_buf[l0 - 1], ref_ball0);
                                if fd_other0_ok
                                    && fd_ball0_ok
                                    && eval_scene_cont(
                                        &eval_ctx,
                                        &trial_p_buf,
                                        &trial_ball_buf,
                                        &trial_other_states,
                                        &mut trial_res,
                                    )
                                    .is_some()
                                {
                                    let col = &mut jac[j * res_dim..(j + 1) * res_dim];
                                    let inv_step = 1.0 / step_try;
                                    let mut col_sq = 0.0f32;
                                    for k in 0..res_dim {
                                        let v = (trial_res[k] - fd_base_res[k]) * inv_step;
                                        col[k] = v;
                                        col_sq += v * v;
                                    }
                                    if col_sq <= 1e-12 {
                                        zero_phys_mask |= 1u8 << j;
                                    }
                                    found_col = true;
                                    break;
                                }
                            }
                            if !found_col {
                                jac[j * res_dim..(j + 1) * res_dim].fill(0.0);
                                zero_phys_mask |= 1u8 << j;
                            }
                        }
                        jac_valid = true;
                        jac_is_broyden = false;
                    }

                    let mut accepted = false;
                    let mut prev_loss = cur_loss;
                    // Zero-cost 3-way Car+Ball+Other Pareto-projected normal-equations solve (0 extra FD rolls).
                    let max_proj = if high_err { 4 } else { 2 };
                    for proj_try in 0..max_proj {
                        let w0_sq = w0_scale * w0_scale;
                        let wb_sq = w_ball_scale * w_ball_scale;
                        let wo_sq = w_other_scale * w_other_scale;
                        let mut h = [[0.0f64; MAX_DIM]; MAX_DIM];
                        let mut g = [0.0f64; MAX_DIM];
                        for r_i in 0..dim {
                            let pw2 = f64::from(params[r_i].prior_w).powi(2);
                            let mut gi = pw2 * f64::from(u[r_i]);
                            let col_i = &jac[r_i * res_dim..(r_i + 1) * res_dim];
                            for k in 0..res_dim {
                                let wk = if k < r0_end {
                                    w0_sq
                                } else if k >= ball_res_lo && k < ball_res_hi {
                                    wb_sq
                                } else if k >= other_res_lo && k < other_res_hi {
                                    wo_sq
                                } else {
                                    1.0
                                };
                                gi += wk * f64::from(col_i[k]) * f64::from(res_buf[k]);
                            }
                            g[r_i] = -gi;
                            for c_j in r_i..dim {
                                let mut hij = if r_i == c_j { pw2 + lambda } else { 0.0 };
                                let col_j = &jac[c_j * res_dim..(c_j + 1) * res_dim];
                                for k in 0..res_dim {
                                    let wk = if k < r0_end {
                                        w0_sq
                                    } else if k >= ball_res_lo && k < ball_res_hi {
                                        wb_sq
                                    } else if k >= other_res_lo && k < other_res_hi {
                                        wo_sq
                                    } else {
                                        1.0
                                    };
                                    hij += wk * f64::from(col_i[k]) * f64::from(col_j[k]);
                                }
                                h[r_i][c_j] = hij;
                                h[c_j][r_i] = hij;
                            }
                        }
                        let Some(delta) = solve_small(h, g, dim) else {
                            break;
                        };
                        let step_sq: f64 = delta[..dim].iter().map(|x| x * x).sum();
                        if !step_sq.is_finite() || step_sq < 1e-6 {
                            break;
                        }
                        let mut hit_pareto_fail = false;
                        let mut hit_ball_fail = false;
                        let mut hit_other_fail = false;
                        let last_proj = proj_try + 1 >= max_proj || w0_scale >= 15.0;
                        let alphas: &[f32] = if high_err {
                            if last_proj {
                                &[1.0, 0.5, 0.25]
                            } else {
                                &[1.0, 0.5]
                            }
                        } else if last_proj {
                            &[1.0, 0.5]
                        } else {
                            &[1.0]
                        };
                        for &alpha in alphas {
                            let mut u_new = u;
                            for j in 0..dim {
                                u_new[j] = (u[j] + alpha * delta[j] as f32).clamp(-2.0, 2.0);
                            }
                            apply_params_into(
                                &seed_tape,
                                &params,
                                &u_new,
                                &gnd_mask,
                                &jump_edge_mask,
                                &mut probe_tape,
                            );
                            if tapes_bits_eq(&probe_tape, &cur_tape) {
                                break;
                            }
                            prev_loss = cur_loss;
                            let mut l0_pareto_fail = false;
                            let mut l0_other_fail = false;
                            let mut l0_ball_fail = false;
                            let ls_completed = arena.roll_exact_cached_guarded(
                                &snap,
                                p,
                                &probe_tape,
                                l0,
                                &other_targets,
                                &mut trial_p_buf,
                                &mut trial_ball_buf,
                                &mut trial_other_end0,
                                &mut trial_other_states,
                                true,
                                |car0, ball0, other0| {
                                    if !pareto_end0_ok(
                                        &car0[l0 - 1],
                                        &orig_end0,
                                        &target_b,
                                        false,
                                        true,
                                    ) {
                                        l0_pareto_fail = true;
                                        return false;
                                    }
                                    let others_ok =
                                        other0.iter().zip(&base_other_end0_snap).enumerate().all(
                                            |(pl, (co, bo))| {
                                                pl == p
                                                    || allow_bump_other
                                                        .is_some_and(|(bo_p, _)| pl == bo_p)
                                                    || car_untouched_ok(co, bo)
                                            },
                                        );
                                    if !others_ok {
                                        l0_other_fail = true;
                                        return false;
                                    }
                                    if !allow_in_touch_ball
                                        && !ball_untouched_ok(ball0, &base_ball_rolled[l0 - 1])
                                    {
                                        l0_ball_fail = true;
                                        return false;
                                    }
                                    ground_transitions(start_gnd, car0) == orig_tr0
                                        && (!strict_wall_gnd
                                            || ground_seq_matches(frames, p, a, car0))
                                },
                            );
                            if !ls_completed {
                                if l0_pareto_fail {
                                    hit_pareto_fail = true;
                                    if !last_proj {
                                        break;
                                    }
                                } else if l0_other_fail {
                                    hit_other_fail = true;
                                    if other_res_hi > other_res_lo
                                        && w_other_scale < 8.0
                                        && !last_proj
                                    {
                                        break;
                                    }
                                } else if l0_ball_fail {
                                    hit_ball_fail = true;
                                    if ball_res_hi > ball_res_lo && w_ball_scale < 8.0 && !last_proj
                                    {
                                        break;
                                    }
                                }
                                continue;
                            }
                            let pareto_ok = pareto_end0_ok(
                                &trial_p_buf[l0 - 1],
                                &orig_end0,
                                &target_b,
                                false,
                                true,
                            );
                            if !pareto_ok {
                                hit_pareto_fail = true;
                                if !last_proj {
                                    break;
                                }
                                continue;
                            }
                            match check_scene_guards(
                                &eval_ctx,
                                &trial_ball_buf,
                                &trial_other_end0,
                                &trial_other_states,
                            ) {
                                GuardVerdict::Pass => {}
                                GuardVerdict::BallFail => {
                                    hit_ball_fail = true;
                                    if ball_res_hi > ball_res_lo && w_ball_scale < 8.0 && !last_proj
                                    {
                                        break;
                                    }
                                    continue;
                                }
                                GuardVerdict::OtherFail => {
                                    hit_other_fail = true;
                                    if other_res_hi > other_res_lo
                                        && w_other_scale < 8.0
                                        && !last_proj
                                    {
                                        break;
                                    }
                                    continue;
                                }
                            }
                            if ground_transitions(start_gnd, &trial_p_buf[..l0]) != orig_tr0
                                || (strict_wall_gnd
                                    && !ground_seq_matches(frames, p, a, &trial_p_buf[..l0]))
                            {
                                continue;
                            }
                            if let Some(new_err) = eval_scene_cont(
                                &eval_ctx,
                                &trial_p_buf,
                                &trial_ball_buf,
                                &trial_other_states,
                                &mut trial_res,
                            ) {
                                let new_loss = loss_of(&u_new, &trial_res);
                                if new_loss.is_finite() && new_loss < cur_loss {
                                    let actual_red = f64::from(cur_loss) - f64::from(new_loss);
                                    let converged =
                                        actual_red < f64::from(min_rel_drop) * f64::from(cur_loss);
                                    if iter + 1 < lm_iters && !converged {
                                        let mut s = [0.0f32; MAX_DIM];
                                        for j in 0..dim {
                                            s[j] = u_new[j] - u[j];
                                        }
                                        let pred_red = lm_predicted_reduction(
                                            jac, dim, res_dim, &params, &u, &s, &res_buf,
                                        );
                                        let rho = if pred_red.is_finite() && pred_red > 1e-9 {
                                            actual_red / pred_red
                                        } else {
                                            0.0
                                        };
                                        if rho > 0.25
                                            && let Some(step_mask) = scene_broyden_step_mask(
                                                &seed_tape,
                                                &cur_tape,
                                                &probe_tape,
                                                &params,
                                                &u,
                                                &u_new,
                                                &gnd_mask,
                                                &jump_edge_mask,
                                                &snap.cars[p].0,
                                                &trial_p_buf,
                                                zero_phys_mask,
                                                any_roll_cap,
                                                &mut broyden_tape,
                                            )
                                            && broyden_rank1_update(
                                                jac,
                                                dim,
                                                res_dim,
                                                &s[..dim],
                                                step_mask,
                                                &res_buf,
                                                &trial_res,
                                            )
                                        {
                                            jac_valid = true;
                                            jac_is_broyden = true;
                                        } else {
                                            jac_valid = false;
                                            jac_is_broyden = false;
                                        }
                                    } else {
                                        jac_valid = false;
                                        jac_is_broyden = false;
                                    }
                                    u = u_new;
                                    std::mem::swap(&mut res_buf, &mut trial_res);
                                    cur_loss = new_loss;
                                    std::mem::swap(&mut cur_tape, &mut probe_tape);
                                    cur_rolled_p.clear();
                                    cur_rolled_p.extend_from_slice(&trial_p_buf);
                                    if cur_loss < best_loss && new_err < best_err {
                                        best_loss = cur_loss;
                                        best_err = new_err;
                                        cont_tape_buf.clear();
                                        cont_tape_buf.extend_from_slice(&cur_tape);
                                        cont_rolled0_buf.clear();
                                        cont_rolled0_buf.extend_from_slice(&trial_p_buf[..l0]);
                                        cont_ball0 = trial_ball_buf[l0 - 1];
                                        cont_other0_buf.clear();
                                        cont_other0_buf.extend_from_slice(&trial_other_end0);
                                        has_cont = true;
                                    }
                                    lambda = (lambda * 0.5).max(1e-3);
                                    accepted = true;
                                    break;
                                }
                            }
                        }
                        if accepted {
                            break;
                        }
                        if hit_pareto_fail && w0_scale < 15.0 {
                            w0_scale = if high_err {
                                (w0_scale * 4.0).min(16.0)
                            } else {
                                6.0
                            };
                            continue;
                        }
                        if hit_ball_fail && ball_res_hi > ball_res_lo && w_ball_scale < 8.0 {
                            w_ball_scale = (w_ball_scale * 3.0).min(9.0);
                            continue;
                        }
                        if hit_other_fail && other_res_hi > other_res_lo && w_other_scale < 8.0 {
                            w_other_scale = (w_other_scale * 3.0).min(9.0);
                            continue;
                        }
                        break;
                    }
                    if accepted {
                        if iter + 1 < lm_iters && prev_loss - cur_loss < min_rel_drop * prev_loss {
                            break;
                        }
                    } else if !is_touch_or_bump {
                        break;
                    } else if jac_is_broyden && broyden_refreshes < 1 {
                        jac_valid = false;
                        jac_is_broyden = false;
                        broyden_refreshes += 1;
                    } else {
                        if jac_is_broyden {
                            jac_valid = false;
                            jac_is_broyden = false;
                        }
                        lambda *= 4.0;
                        if lambda > 1e4 {
                            break;
                        }
                    }
                }

                let rel_gain = (base_err - best_err) / base_err.max(1e-4);
                if !(best_err < base_err - MIN_ERR_GAIN
                    && rel_gain >= MIN_REL_GAIN
                    && best_loss < orig_loss - MIN_LOSS_GAIN)
                {
                    has_cont = false;
                }
            }

            let use_cont = if has_cont {
                let p_moved =
                    interval_moved(&cont_rolled0_buf, &base_rolled[..l0], &cont_tape_buf[..l0]);
                let b_moved = !ball_untouched_ok(&cont_ball0, &base_ball_rolled[l0 - 1]);
                let o_moved = allow_bump_other.is_some_and(|(o, _)| {
                    !car_untouched_ok(&cont_other0_buf[o], &base_other_end0_snap[o])
                });
                cont_tape_buf[..l0] != base_tape[..l0] && (p_moved || b_moved || o_moved)
            } else {
                false
            };
            if !use_cont && !disc_edited {
                continue;
            }
            let (ft, final_ball_end0, final_other_end0): (&[Controls], BallState, &[CarState]) =
                if use_cont {
                    (&cont_tape_buf[..l0], cont_ball0, &cont_other0_buf)
                } else {
                    (
                        &base_tape[..l0],
                        base_ball_rolled[l0 - 1],
                        &base_other_end0_snap,
                    )
                };

            // Exact tick-for-tick snapped verification & commit over `[a, commit_end]` (snapping every
            // interior car/ball truth update so `RESTORE =1` is bit-exact for `p`, bumped `o`, and ball).
            let ball_changed0 = !ball_untouched_ok(&final_ball_end0, &orig_ball_end0);
            let ball_end = if ball_changed0 {
                let Some(bb) = b_ball else {
                    continue;
                };
                if !allow_in_touch_ball || (bb > b && has_own_ball_contact(frames, p, b + 1, bb)) {
                    continue;
                }
                Some(bb)
            } else {
                None
            };
            let other_changed0 = allow_bump_other
                .is_some_and(|(o, _)| !car_untouched_ok(&final_other_end0[o], &orig_other_end0[o]));
            let other_end = if other_changed0 {
                allow_bump_other
            } else {
                None
            };
            let commit_end = b
                .max(ball_end.unwrap_or(b))
                .max(other_end.map_or(b, |(_, bo)| bo));
            orig_tape0.clear();
            for r in a..b {
                if let Some(c) = car_at(frames, r, p) {
                    orig_tape0.push(c.controls);
                }
            }
            if !arena.roll_exact_span_into(
                frames,
                a,
                b,
                commit_end,
                p,
                &orig_tape0,
                None,
                &mut orig_exact,
            ) {
                continue;
            }
            // Verify every interior row of `p` in `(a, b)` matches exact snapped simulation.
            let p_exact_same = (0..l0.saturating_sub(1)).all(|k| {
                car_at(frames, a + k + 1, p)
                    .is_some_and(|row| exact_same_row_ok(&orig_exact.car_p_0[k], row))
            });
            if !p_exact_same
                || ball_end.is_some_and(|bb| !ball_same_ok(frames, a, bb, &orig_exact.balls))
            {
                continue;
            }
            // First check exact snapped roll with `new_b_internals = None` to obtain `new_exact.car_p_0[l0 - 1]`.
            if !arena.roll_exact_span_into(frames, a, b, commit_end, p, ft, None, &mut new_exact) {
                continue;
            }
            let mid_boost_ok = boost_changed
                || (0..l0).all(|k| {
                    (new_exact.car_p_0[k].boost - orig_exact.car_p_0[k].boost).abs()
                        <= PARETO_BOOST_STRICT
                });
            let new_end0 = new_exact.car_p_0[l0 - 1];
            if !mid_boost_ok
                || flags(&new_end0) != car_flags(&target_b)
                || !flip_dir_ok(&new_end0, &target_b)
                || ground_transitions(start_gnd, &new_exact.car_p_0) != orig_tr0
                || (strict_wall_gnd && !ground_seq_matches(frames, p, a, &new_exact.car_p_0))
                || !pareto_end0_ok(
                    &new_end0,
                    &orig_exact.car_p_0[l0 - 1],
                    &target_b,
                    boost_changed,
                    !disc_edited,
                )
            {
                continue;
            }
            let write_b_internals = arena.post_boundary_internals_ok(frames, b, p, &new_end0);
            if commit_end > b
                && write_b_internals
                && !arena.roll_exact_span_into(
                    frames,
                    a,
                    b,
                    commit_end,
                    p,
                    ft,
                    Some(&new_end0),
                    &mut new_exact,
                )
            {
                continue;
            }
            let n_steps = new_exact.step_count();
            // If `commit_end > b`, car `p` must remain untouched after `b` through `commit_end`.
            let p_post_b_ok = (l0..n_steps)
                .all(|step| car_untouched_ok(new_exact.car(step, p), orig_exact.car(step, p)));
            if !p_post_b_ok {
                continue;
            }
            // Verify every car `pl != p` (except allowed bumped car `o`) is untouched at every tick.
            let bumped_pl = other_end.map(|(o, _)| o);
            let third_cars_ok = (0..n_steps).all(|step| {
                (0..players).all(|pl| {
                    pl == p
                        || bumped_pl == Some(pl)
                        || car_untouched_ok(new_exact.car(step, pl), orig_exact.car(step, pl))
                })
            });
            if !third_cars_ok {
                continue;
            }
            // Verify bumped car `o` (if it moved at any tick in exact snapped roll).
            let o_exact_changed = bumped_pl.is_some_and(|o| {
                (0..n_steps)
                    .any(|step| !car_untouched_ok(new_exact.car(step, o), orig_exact.car(step, o)))
            });
            let other_prop = if o_exact_changed {
                let Some((o, bo)) = other_end else {
                    continue;
                };
                let o_len = bo - a;
                let o_post_ok = (o_len..n_steps)
                    .all(|step| car_untouched_ok(new_exact.car(step, o), orig_exact.car(step, o)));
                let o_exact_same = (a + 1..bo).all(|r| {
                    if frames[r].updates.car_updated.get(o) == Some(&Some(true)) {
                        return true;
                    }
                    let step = r - a - 1;
                    car_at(frames, r, o)
                        .is_some_and(|row| exact_same_row_ok(orig_exact.car(step, o), row))
                });
                let o_boost_ok = (0..o_len).all(|step| {
                    (new_exact.car(step, o).boost - orig_exact.car(step, o).boost).abs()
                        <= PARETO_BOOST_STRICT
                });
                let Some(start_o) = car_at(frames, a, o) else {
                    continue;
                };
                let o_start_gnd = start_o.internals.is_on_ground;
                let o_orig_tr = orig_rows_transitions(frames, o, a, bo);
                o_new_states.clear();
                for step in 0..o_len {
                    o_new_states.push(*new_exact.car(step, o));
                }
                let o_tr_ok = ground_transitions(o_start_gnd, &o_new_states) == o_orig_tr;
                let mut o_upds_ok = true;
                for r in a + 1..=bo {
                    if frames[r].updates.car_updated.get(o) != Some(&Some(true)) {
                        continue;
                    }
                    let step = r - a - 1;
                    let Some(target_o) = car_at(frames, r, o) else {
                        o_upds_ok = false;
                        break;
                    };
                    let new_o = new_exact.car(step, o);
                    let orig_o = orig_exact.car(step, o);
                    if flags(new_o) != car_flags(target_o)
                        || !flip_dir_ok(new_o, target_o)
                        || !pareto_end0_ok(new_o, orig_o, target_o, true, false)
                    {
                        o_upds_ok = false;
                        break;
                    }
                }
                if !o_post_ok || !o_exact_same || !o_boost_ok || !o_tr_ok || !o_upds_ok {
                    continue;
                }
                let new_o_end = *new_exact.car(o_len - 1, o);
                let write_bo_internals =
                    commit_end == bo && arena.post_boundary_internals_ok(frames, bo, o, &new_o_end);
                Some((o, bo, write_bo_internals))
            } else {
                None
            };
            // Verify ball: either strictly untouched at every tick, or strict ball Pareto on `(a..=bb]`.
            let ball_exact_changed = new_exact
                .balls
                .iter()
                .zip(&orig_exact.balls)
                .any(|(nb, ob)| !ball_untouched_ok(nb, ob));
            let ball_prop = if ball_exact_changed {
                let Some(bb) = ball_end else {
                    continue;
                };
                let bb_len = bb - a;
                let ball_post_ok = (bb_len..new_exact.balls.len())
                    .all(|step| ball_untouched_ok(&new_exact.balls[step], &orig_exact.balls[step]));
                if !ball_post_ok {
                    continue;
                }
                let mut prop_ok = true;
                for r in a + 1..=bb {
                    if frames[r].updates.ball_ticks_since_update != Some(0) {
                        continue;
                    }
                    let idx = r - a - 1;
                    let body = frames[r].state.ball.body;
                    let (bp, bv, ba) = ball_pos_vel_ang_err(&orig_exact.balls[idx], &body);
                    let be = ball_body_error(&orig_exact.balls[idx], &body);
                    let bt_chk = SceneBallTarget {
                        target: BallTarget {
                            idx,
                            pos: Vec3A::from(body.position),
                            vel: Vec3A::from(body.velocity),
                            body,
                        },
                        base_pos_err: bp,
                        base_vel_err: bv,
                        base_ang_err: ba,
                        base_err: be,
                        in_b_ball: true,
                        active_in_res: true,
                    };
                    if !ball_pareto_ok(&new_exact.balls[idx], &bt_chk) {
                        prop_ok = false;
                        break;
                    }
                }
                if !prop_ok {
                    continue;
                }
                Some(bb)
            } else {
                None
            };

            if !disc_edited
                && !ball_exact_changed
                && !o_exact_changed
                && !interval_moved(&new_exact.car_p_0, &orig_exact.car_p_0, ft)
            {
                continue;
            }

            // Commit car `p` controls + exact snapped non-update rows + safe `b` internals.
            for (step, controls) in ft.iter().take(l0).enumerate() {
                if let Some(Some(car)) = frames[a + step].state.cars.get_mut(p) {
                    car.controls = *controls;
                }
                if let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) {
                    car.previous_controls = *controls;
                }
            }
            let write_mid_boost = boost_changed && no_boost_pickup(frames, p, a, b);
            write_interval_rows(
                frames,
                p,
                a,
                b,
                &new_exact.car_p_0,
                &target_b,
                write_b_internals,
                write_mid_boost,
            );
            // Commit bumped car `o` non-update rows in `(a, bo)` without touching any update body or boost.
            if let Some((o, bo, write_bo_internals)) = other_prop {
                scene_car_edited[o][a..=bo].fill(true);
                for r in a + 1..=bo {
                    let step = r - a - 1;
                    let new_car = crate::convert::car(&o_new_states[step]);
                    let is_upd = frames[r].updates.car_updated.get(o) == Some(&Some(true));
                    if let Some(Some(car)) = frames[r].state.cars.get_mut(o) {
                        if r == bo {
                            if write_bo_internals {
                                car.internals = new_car.internals;
                            }
                        } else if !is_upd {
                            car.internals = new_car.internals;
                            car.body = new_car.body;
                        }
                    }
                }
            }
            // Commit non-update ball rows in `(a, b_ball)` without ever touching any ball truth update row.
            if let Some(bb) = ball_prop {
                scene_ball_edited[a..=bb].fill(true);
                for r in a + 1..bb {
                    if frames[r].updates.ball_ticks_since_update != Some(0) {
                        frames[r].state.ball.body =
                            crate::convert::body(&new_exact.balls[r - a - 1].phys);
                    }
                }
            }
            scene_car_edited[p][a..=b].fill(true);
            pass2_any_edited[a..=commit_end].fill(true);
            done.scene_edited += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3A;

    #[test]
    fn scene_roll_into_is_bit_exact_with_two_cars() {
        let mut config = ArenaConfig::new(GameMode::TheVoid);
        config.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(config);
        arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        arena.add_car(rocketsim::Team::Orange, Hitbox::Octane.config());
        let mut cfg_np = ArenaConfig::new(GameMode::TheVoid);
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        arena_nopads.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        arena_nopads.add_car(rocketsim::Team::Orange, Hitbox::Octane.config());
        let mut scene = SceneTrajArena {
            arena,
            arena_nopads,
            hitboxes: vec![Hitbox::Octane, Hitbox::Octane],
            teams: vec![Team::Blue, Team::Orange],
            subsets: HashMap::new(),
            players: 2,
            tick: 0,
            tick_nopads: 0,
            pad_positions: &[],
            n_pads: 0,
            exact_cache: ScenePrefixCache::default(),
            probe_cache: ScenePrefixCache::default(),
            boundary_snap: ArenaSnapshot::new(),
            scratch_states: Vec::new(),
            scratch_ctrls: Vec::new(),
            scratch_hits: Vec::new(),
        };
        let mut c0 = CarState::DEFAULT;
        c0.phys.pos = Vec3A::new(-200.0, -500.0, 300.0);
        c0.phys.vel = Vec3A::new(100.0, 500.0, 150.0);
        c0.phys.rot_mat = Mat3A::IDENTITY;
        let mut c1 = CarState::DEFAULT;
        c1.phys.pos = Vec3A::new(200.0, 500.0, 300.0);
        c1.phys.vel = Vec3A::new(-100.0, -500.0, 150.0);
        c1.phys.rot_mat = Mat3A::IDENTITY;
        let snap = SceneSnap {
            cars: vec![(c0, None), (c1, None)],
            sim_tick: 0,
            ball: BallState::default(),
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            ball_parkable: false,
            active_mask: 0b11,
            other_controls: vec![
                Vec::new(),
                vec![
                    CarControls {
                        pitch: 0.25,
                        boost: true,
                        ..CarControls::default()
                    };
                    16
                ],
            ],
        };
        let tape = vec![
            Controls {
                yaw: -0.3,
                boost: true,
                ..Controls::default()
            };
            16
        ];
        let (mut p1, mut b1, mut o1, mut os1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut p2, mut b2, mut o2, mut os2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        scene.roll_into(&snap, 0, &tape, 8, &[], &mut p1, &mut b1, &mut o1, &mut os1);
        scene.roll_into(&snap, 0, &tape, 8, &[], &mut p2, &mut b2, &mut o2, &mut os2);
        for (a, b) in p1.iter().zip(&p2) {
            assert_eq!(a.phys.pos.to_array(), b.phys.pos.to_array());
            assert_eq!(a.phys.vel.to_array(), b.phys.vel.to_array());
        }
        assert_eq!(o1[1].phys.pos.to_array(), o2[1].phys.pos.to_array());
    }

    #[test]
    fn scene_subset_arena_matches_full_scene_bit_exact() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let hitboxes = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Hybrid,
            Hitbox::Breakout,
        ];
        let teams = [Team::Blue, Team::Blue, Team::Orange, Team::Orange];
        let mut scene = SceneTrajArena::new(&hitboxes, &teams);

        let mut c0 = CarState::DEFAULT;
        c0.phys.pos = Vec3A::new(0.0, -500.0, 17.01);
        c0.phys.vel = Vec3A::new(0.0, 900.0, 0.0);
        c0.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        c0.set_contact_flags(true, [true; 4]);
        let mut c1 = CarState::DEFAULT;
        c1.phys.pos = Vec3A::new(-2500.0, -3500.0, 17.01);
        c1.set_contact_flags(true, [true; 4]);
        let mut c2 = CarState::DEFAULT;
        c2.phys.pos = Vec3A::new(120.0, 0.0, 17.01);
        c2.phys.vel = Vec3A::new(-400.0, -300.0, 0.0);
        c2.set_contact_flags(true, [true; 4]);
        let mut c3 = CarState::DEFAULT;
        c3.phys.pos = Vec3A::new(2500.0, 3500.0, 17.01);
        c3.set_contact_flags(true, [true; 4]);

        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, -200.0, 93.0);
        ball.phys.vel = Vec3A::new(50.0, 100.0, 0.0);

        let ctrls_other = vec![
            CarControls {
                throttle: 0.7,
                steer: -0.2,
                ..CarControls::default()
            };
            24
        ];
        let snap_full = SceneSnap {
            cars: vec![(c0, None), (c1, None), (c2, None), (c3, None)],
            sim_tick: 100,
            ball,
            pads: [0.0; MAX_PADS],
            n_pads: scene.n_pads,
            use_pads: false,
            ball_parkable: false,
            active_mask: 0b1111,
            other_controls: vec![
                Vec::new(),
                ctrls_other.clone(),
                ctrls_other.clone(),
                ctrls_other.clone(),
            ],
        };
        let snap_sub = SceneSnap {
            cars: vec![
                (c0, None),
                (CarState::DEFAULT, None),
                (c2, None),
                (CarState::DEFAULT, None),
            ],
            sim_tick: 100,
            ball,
            pads: [0.0; MAX_PADS],
            n_pads: scene.n_pads,
            use_pads: false,
            ball_parkable: false,
            active_mask: 0b0101,
            other_controls: vec![Vec::new(), Vec::new(), ctrls_other, Vec::new()],
        };
        let tape = vec![
            Controls {
                throttle: 1.0,
                boost: true,
                steer: 0.15,
                ..Controls::default()
            };
            24
        ];
        let (mut pf, mut bf, mut of, mut osf) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut ps, mut bs, mut os, mut oss) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        scene.roll_into(
            &snap_full,
            0,
            &tape,
            12,
            &[],
            &mut pf,
            &mut bf,
            &mut of,
            &mut osf,
        );
        scene.roll_into(
            &snap_sub,
            0,
            &tape,
            12,
            &[],
            &mut ps,
            &mut bs,
            &mut os,
            &mut oss,
        );
        for (a, b) in pf.iter().zip(&ps) {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits)
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits)
            );
        }
        for (a, b) in bf.iter().zip(&bs) {
            assert_eq!(
                a.phys.pos.to_array().map(f32::to_bits),
                b.phys.pos.to_array().map(f32::to_bits)
            );
            assert_eq!(
                a.phys.vel.to_array().map(f32::to_bits),
                b.phys.vel.to_array().map(f32::to_bits)
            );
        }
        assert_eq!(
            of[2].phys.pos.to_array().map(f32::to_bits),
            os[2].phys.pos.to_array().map(f32::to_bits)
        );
    }

    #[test]
    fn scene_jump_candidates_preserves_press_count_and_dodge_dir() {
        let mut tape = vec![Controls::default(); 8];
        for c in &mut tape {
            c.pitch = 0.15;
            c.yaw = 0.1;
        }
        tape[4].jump = true;
        tape[4].pitch = -1.0;
        tape[4].yaw = -0.5;
        tape[5].jump = true;
        let mut air = CarState::DEFAULT;
        air.set_contact_flags(false, [false; 4]);
        let states = vec![air; 8];
        let cands = scene_jump_candidates(&tape, 8, false, true, false, &states, 2);
        assert!(!cands.is_empty());
        for (cand, _) in &cands {
            assert_eq!(jump_press_count(false, cand), 1);
            assert!(!cand[7].jump);
        }
        let moved = cands
            .iter()
            .find(|(c, _)| c[2].jump && !c[1].jump)
            .expect("shifted earlier air dodge");
        assert_eq!(moved.0[2].pitch, -1.0);
        assert_eq!(moved.0[2].yaw, -0.5);
    }

    #[test]
    fn ball_pareto_ok_rejects_velocity_and_spin_regressions() {
        let target_body = Body {
            position: [0.0, 0.0, 93.0],
            velocity: [100.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            angular_velocity: [0.0, 0.0, 0.0],
        };
        let mut base = BallState::default();
        base.phys.pos = Vec3A::new(0.2, 0.0, 93.0);
        base.phys.vel = Vec3A::new(104.0, 0.0, 0.0);
        let (bp, bv, ba) = ball_pos_vel_ang_err(&base, &target_body);
        let be = ball_body_error(&base, &target_body);
        let bt = SceneBallTarget {
            target: BallTarget {
                idx: 0,
                pos: Vec3A::from(target_body.position),
                vel: Vec3A::from(target_body.velocity),
                body: target_body,
            },
            base_pos_err: bp,
            base_vel_err: bv,
            base_ang_err: ba,
            base_err: be,
            in_b_ball: true,
            active_in_res: true,
        };
        let mut worse_vel = base;
        worse_vel.phys.pos = Vec3A::new(0.0, 0.0, 93.0);
        worse_vel.phys.vel = Vec3A::new(104.5, 0.0, 0.0);
        assert!(!ball_pareto_ok(&worse_vel, &bt));

        let mut worse_ang = base;
        worse_ang.phys.ang_vel = Vec3A::new(0.0, 0.0, 0.1);
        assert!(!ball_pareto_ok(&worse_ang, &bt));

        let mut better = base;
        better.phys.pos = Vec3A::new(0.1, 0.0, 93.0);
        better.phys.vel = Vec3A::new(103.5, 0.0, 0.0);
        assert!(ball_pareto_ok(&better, &bt));
    }

    #[test]
    fn exact_same_row_tolerates_ground_z_bounce_but_rejects_xy_or_air_drift() {
        let mut gnd_sim = CarState::DEFAULT;
        gnd_sim.set_contact_flags(true, [true; 4]);
        gnd_sim.phys.pos = Vec3A::new(100.0, 200.0, 17.08);
        gnd_sim.phys.vel = Vec3A::new(500.0, -300.0, 3.11);
        let mut gnd_row = crate::convert::car(&gnd_sim);
        gnd_row.body.position = [100.0, 200.0, 17.01];
        gnd_row.body.velocity = [500.0, -300.0, 0.40];
        assert!(exact_same_row_ok(&gnd_sim, &gnd_row));

        let mut bad_xy = gnd_row;
        bad_xy.body.position[0] += 0.05;
        assert!(!exact_same_row_ok(&gnd_sim, &bad_xy));

        let mut air_sim = CarState::DEFAULT;
        air_sim.set_contact_flags(false, [false; 4]);
        air_sim.phys.pos = Vec3A::new(0.0, 0.0, 400.0);
        air_sim.phys.vel = Vec3A::new(0.0, 0.0, 3.11);
        let mut air_row = crate::convert::car(&air_sim);
        air_row.body.velocity[2] = 0.40;
        assert!(!exact_same_row_ok(&air_sim, &air_row));
    }

    fn assert_car_bits_eq(a: &CarState, b: &CarState, label: &str) {
        assert_eq!(
            a.phys.pos.to_array().map(f32::to_bits),
            b.phys.pos.to_array().map(f32::to_bits),
            "{label}.pos mismatch"
        );
        assert_eq!(
            a.phys.vel.to_array().map(f32::to_bits),
            b.phys.vel.to_array().map(f32::to_bits),
            "{label}.vel mismatch"
        );
        assert_eq!(
            a.phys.ang_vel.to_array().map(f32::to_bits),
            b.phys.ang_vel.to_array().map(f32::to_bits),
            "{label}.ang_vel mismatch"
        );
        for (ax_name, ax_a, ax_b) in [
            ("x", a.phys.rot_mat.x_axis, b.phys.rot_mat.x_axis),
            ("y", a.phys.rot_mat.y_axis, b.phys.rot_mat.y_axis),
            ("z", a.phys.rot_mat.z_axis, b.phys.rot_mat.z_axis),
        ] {
            assert_eq!(
                ax_a.to_array().map(f32::to_bits),
                ax_b.to_array().map(f32::to_bits),
                "{label}.rot_mat.{ax_name} mismatch"
            );
        }
        assert_eq!(
            a.boost.to_bits(),
            b.boost.to_bits(),
            "{label}.boost mismatch"
        );
        assert_eq!(
            a.last_extra_hit_tick, b.last_extra_hit_tick,
            "{label}.last_extra_hit_tick mismatch"
        );
        assert_eq!(flags(a), flags(b), "{label}.flags mismatch");
    }

    fn assert_ball_bits_eq(a: &BallState, b: &BallState, label: &str) {
        assert_eq!(
            a.phys.pos.to_array().map(f32::to_bits),
            b.phys.pos.to_array().map(f32::to_bits),
            "{label}.pos mismatch"
        );
        assert_eq!(
            a.phys.vel.to_array().map(f32::to_bits),
            b.phys.vel.to_array().map(f32::to_bits),
            "{label}.vel mismatch"
        );
        assert_eq!(
            a.phys.ang_vel.to_array().map(f32::to_bits),
            b.phys.ang_vel.to_array().map(f32::to_bits),
            "{label}.ang_vel mismatch"
        );
    }

    #[test]
    fn arena_snapshot_prefix_resume_matches_full_rollout_bit_exact() {
        // 1. Unconditional `TheVoid` two-car + ball airborne collision test (runs without meshes).
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(cfg);
        let mut cfg_np = ArenaConfig::new(GameMode::TheVoid);
        cfg_np.mutators.demo_mode = DemoMode::Disabled;
        cfg_np.mutators.boost_pads_enabled = false;
        let mut arena_nopads = Arena::new_with_config(cfg_np);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
            arena_nopads.step_tick();
        }
        arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        arena.add_car(rocketsim::Team::Orange, Hitbox::Dominus.config());
        arena_nopads.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        arena_nopads.add_car(rocketsim::Team::Orange, Hitbox::Dominus.config());
        let mut scene = SceneTrajArena {
            arena,
            arena_nopads,
            hitboxes: vec![Hitbox::Octane, Hitbox::Dominus],
            teams: vec![Team::Blue, Team::Orange],
            subsets: HashMap::new(),
            players: 2,
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            tick_nopads: restore::EXTRA_HIT_WARMUP_TICKS,
            pad_positions: &[],
            n_pads: 0,
            exact_cache: ScenePrefixCache::default(),
            probe_cache: ScenePrefixCache::default(),
            boundary_snap: ArenaSnapshot::new(),
            scratch_states: Vec::new(),
            scratch_ctrls: Vec::new(),
            scratch_hits: Vec::new(),
        };
        let steps = 28usize;
        let l0 = 12usize;
        let mut c0 = CarState::DEFAULT;
        c0.phys.pos = Vec3A::new(-180.0, 0.0, 300.0);
        c0.phys.vel = Vec3A::new(1100.0, 0.0, 40.0);
        c0.phys.rot_mat = Mat3A::IDENTITY;
        c0.boost = 80.0;
        let mut c1 = CarState::DEFAULT;
        c1.phys.pos = Vec3A::new(260.0, 25.0, 300.0);
        c1.phys.vel = Vec3A::new(-1050.0, -20.0, 40.0);
        c1.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::PI);
        c1.boost = 60.0;
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 300.0);
        ball.phys.vel = Vec3A::new(0.0, 30.0, 50.0);
        let snap = SceneSnap {
            cars: vec![(c0, None), (c1, None)],
            sim_tick: 500,
            ball,
            pads: [0.0; MAX_PADS],
            n_pads: 0,
            use_pads: false,
            ball_parkable: false,
            active_mask: 0b11,
            other_controls: vec![
                Vec::new(),
                vec![
                    CarControls {
                        pitch: 0.15,
                        yaw: -0.1,
                        boost: true,
                        ..CarControls::default()
                    };
                    steps
                ],
            ],
        };
        let other_targets = vec![
            OtherTarget {
                player: 1,
                idx: 5,
                car: Car::default(),
                pos: Vec3A::ZERO,
                vel: Vec3A::ZERO,
                base_state: CarState::DEFAULT,
                base_err: 0.0,
                base_flags: ([false; 3], false, false),
                in_b_other: false,
                include_in_res: false,
            },
            OtherTarget {
                player: 1,
                idx: 19,
                car: Car::default(),
                pos: Vec3A::ZERO,
                vel: Vec3A::ZERO,
                base_state: CarState::DEFAULT,
                base_err: 0.0,
                base_flags: ([false; 3], false, false),
                in_b_other: false,
                include_in_res: false,
            },
        ];
        let base_tape = vec![
            Controls {
                pitch: -0.1,
                yaw: 0.2,
                boost: true,
                ..Controls::default()
            };
            steps
        ];
        let (mut bp, mut bb, mut bo, mut bos) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        scene.seed_and_cache_exact(
            &snap,
            0,
            &base_tape,
            l0,
            &other_targets,
            &mut bp,
            &mut bb,
            &mut bo,
            &mut bos,
        );
        // Verify ball actually got hit so this exercises manifold & contact snapshot restore.
        assert!(
            (bb[steps - 1].phys.vel - ball.phys.vel).length() > 100.0,
            "expected multi-car + ball collision in TheVoid test"
        );
        let (mut cp, mut cb, mut co, mut cos) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut fp, mut fb, mut fo, mut fos) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for diff_at in [0usize, 1, 6, 12, 18, steps] {
            let mut cand = base_tape.clone();
            for row in cand.iter_mut().skip(diff_at) {
                row.yaw = -0.35;
                row.roll = 0.25;
            }
            scene.roll_exact_cached(
                &snap,
                0,
                &cand,
                l0,
                &other_targets,
                &mut cp,
                &mut cb,
                &mut co,
                &mut cos,
            );
            scene.roll_into(
                &snap,
                0,
                &cand,
                l0,
                &other_targets,
                &mut fp,
                &mut fb,
                &mut fo,
                &mut fos,
            );
            assert_eq!(cp.len(), steps);
            assert_eq!(fp.len(), steps);
            for k in 0..steps {
                assert_car_bits_eq(&cp[k], &fp[k], &format!("void diff={diff_at} p[{k}]"));
                assert_ball_bits_eq(&cb[k], &fb[k], &format!("void diff={diff_at} ball[{k}]"));
            }
            for pl in 0..2 {
                assert_car_bits_eq(&co[pl], &fo[pl], &format!("void diff={diff_at} end0[{pl}]"));
            }
            for oi in 0..other_targets.len() {
                assert_car_bits_eq(
                    &cos[oi],
                    &fos[oi],
                    &format!("void diff={diff_at} other[{oi}]"),
                );
            }
        }
        // Verify `sync_exact_cache` + subsequent prefix resume matches fresh from-tick-0 rollout.
        let mut updated = base_tape.clone();
        for row in &mut updated[7..15] {
            row.pitch = 0.4;
        }
        scene.sync_exact_cache(&snap, 0, &updated, l0, &other_targets);
        let mut cand2 = updated.clone();
        for row in &mut cand2[14..] {
            row.boost = false;
        }
        scene.roll_exact_cached(
            &snap,
            0,
            &cand2,
            l0,
            &other_targets,
            &mut cp,
            &mut cb,
            &mut co,
            &mut cos,
        );
        scene.roll_into(
            &snap,
            0,
            &cand2,
            l0,
            &other_targets,
            &mut fp,
            &mut fb,
            &mut fo,
            &mut fos,
        );
        for k in 0..steps {
            assert_car_bits_eq(&cp[k], &fp[k], &format!("void sync p[{k}]"));
            assert_ball_bits_eq(&cb[k], &fb[k], &format!("void sync ball[{k}]"));
        }
        // Verify `build_probe_cache` + `roll_probe_cached_guarded` matches unquantized stepping from `min_lo`
        // both for the identical tape (`raw_diff == steps`) and a mid-span perturbation (`raw_diff == 10`).
        scene.build_probe_cache(&snap, 4, 20, &other_targets);
        let probe_expected_p = scene.probe_cache.car_p.clone();
        let probe_expected_b = scene.probe_cache.ball.clone();
        assert!(scene.roll_probe_cached_guarded(
            &snap,
            0,
            &updated,
            l0,
            &other_targets,
            &mut cp,
            &mut cb,
            &mut co,
            &mut cos,
            false,
            |_, _, _| true,
        ));
        for k in 0..steps {
            assert_car_bits_eq(&cp[k], &probe_expected_p[k], &format!("probe same p[{k}]"));
            assert_ball_bits_eq(
                &cb[k],
                &probe_expected_b[k],
                &format!("probe same ball[{k}]"),
            );
        }
        let mut cand_probe = updated.clone();
        for row in &mut cand_probe[10..16] {
            row.yaw = -0.25;
        }
        assert!(scene.roll_probe_cached_guarded(
            &snap,
            0,
            &cand_probe,
            l0,
            &other_targets,
            &mut cp,
            &mut cb,
            &mut co,
            &mut cos,
            false,
            |_, _, _| true,
        ));
        let snap4 = scene.exact_cache.snaps[4].clone();
        scene.arena_nopads.restore_snapshot(&snap4);
        for step in 4..steps {
            scene
                .arena_nopads
                .set_car_controls(0, restore::controls(&cand_probe[step]));
            scene
                .arena_nopads
                .set_car_controls(1, snap.other_controls[1][step]);
            scene.arena_nopads.step_tick_probe();
            let got_p = scene.arena_nopads.get_car_state(0);
            let got_b = scene.arena_nopads.get_ball_state();
            assert_eq!(
                cp[step].phys.pos.to_array().map(f32::to_bits),
                got_p.phys.pos.to_array().map(f32::to_bits),
                "probe resume p[{step}].pos mismatch"
            );
            assert_ball_bits_eq(&cb[step], got_b, &format!("probe resume ball[{step}]"));
        }

        // 2. Full Soccar ground + sticky-gate + boost-pad + multi-car + ball collision when meshes exist.
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        let alt_meshes = std::path::Path::new(r"C:\stainless2\collision_meshes");
        let mesh_dir = if meshes.join("soccar").is_dir() {
            meshes
        } else if alt_meshes.join("soccar").is_dir() {
            alt_meshes.to_path_buf()
        } else {
            return;
        };
        crate::Meshes::load(&mesh_dir).expect("meshes");

        let hitboxes = [Hitbox::Octane, Hitbox::Dominus, Hitbox::Hybrid];
        let teams = [Team::Blue, Team::Orange, Team::Orange];
        let mut soccar = SceneTrajArena::new(&hitboxes, &teams);
        let mut sc0 = CarState::DEFAULT;
        sc0.phys.pos = Vec3A::new(0.0, -320.0, 17.01);
        sc0.phys.vel = Vec3A::new(0.0, 1200.0, 0.0);
        sc0.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        sc0.boost = 45.0;
        sc0.set_contact_flags(true, [true; 4]);
        let mut sc1 = CarState::DEFAULT;
        sc1.phys.pos = Vec3A::new(40.0, 180.0, 17.01);
        sc1.phys.vel = Vec3A::new(-80.0, -1100.0, 0.0);
        sc1.phys.rot_mat = Mat3A::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        sc1.boost = 55.0;
        sc1.set_contact_flags(true, [true; 4]);
        let mut sball = BallState::default();
        sball.phys.pos = Vec3A::new(0.0, -40.0, 93.0);
        let mut pads = [0.0f32; MAX_PADS];
        pads[0] = 2.5;
        let ssnap = SceneSnap {
            cars: vec![(sc0, None), (sc1, None), (CarState::DEFAULT, None)],
            sim_tick: 1000,
            ball: sball,
            pads,
            n_pads: soccar.n_pads,
            use_pads: true,
            ball_parkable: false,
            active_mask: 0b011,
            other_controls: vec![
                Vec::new(),
                vec![
                    CarControls {
                        throttle: 1.0,
                        boost: true,
                        steer: 0.1,
                        ..CarControls::default()
                    };
                    steps
                ],
                Vec::new(),
            ],
        };
        let stape = vec![
            Controls {
                throttle: 1.0,
                boost: true,
                steer: -0.05,
                ..Controls::default()
            };
            steps
        ];
        soccar.seed_and_cache_exact(
            &ssnap,
            0,
            &stape,
            l0,
            &other_targets,
            &mut bp,
            &mut bb,
            &mut bo,
            &mut bos,
        );
        for diff_at in [0usize, 5, 11, 17] {
            let mut cand = stape.clone();
            for row in cand.iter_mut().skip(diff_at) {
                row.steer = 0.4;
                row.handbrake = true;
            }
            soccar.roll_exact_cached(
                &ssnap,
                0,
                &cand,
                l0,
                &other_targets,
                &mut cp,
                &mut cb,
                &mut co,
                &mut cos,
            );
            soccar.roll_into(
                &ssnap,
                0,
                &cand,
                l0,
                &other_targets,
                &mut fp,
                &mut fb,
                &mut fo,
                &mut fos,
            );
            for k in 0..steps {
                assert_car_bits_eq(&cp[k], &fp[k], &format!("soccar diff={diff_at} p[{k}]"));
                assert_ball_bits_eq(&cb[k], &fb[k], &format!("soccar diff={diff_at} ball[{k}]"));
            }
            assert_car_bits_eq(&co[1], &fo[1], &format!("soccar diff={diff_at} end0[1]"));
        }
    }
}
