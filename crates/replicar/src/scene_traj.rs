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
//!   and full-scene 1-tick `post_boundary_flags_ok` checks at `b -> b+1`.

use std::collections::HashMap;

use glam::Vec3A;
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, BoostPadState, CarControls,
    CarState, DemoMode, GameMode,
};

use crate::fast_air::ball_can_touch_any_surface;
use crate::hitbox::Hitbox;
use crate::restore;
use crate::traj_refine::{
    BALL_GUARD_DIST, BALL_RES_POS, BALL_RES_VEL, BallTarget, DISC_MAX_UPDATES, DISC_MIN_GAIN,
    DISC_MOVES, DISC_REACH, FD_STEP, FLIP_RESET_MARGIN, HIGH_ERR_POS, HIGH_ERR_ROT_RAD, MAX_DIM,
    MAX_INTERVAL_TICKS, MAX_PADS, MAX_TICK_STEP, MAX_UPDATE_STEP, MIN_ERR_GAIN, MIN_LOSS_GAIN,
    MIN_REL_GAIN, PAD_SKIP_DIST_SQ, PARETO_BOOST_STRICT, SKIP_ANG_RADS, SKIP_POS_UU, SKIP_ROT_RAD,
    SKIP_VEL_TAIL_UUS, THREE_ITER_POS, THREE_ITER_ROT_RAD, TrajRefined, UPDATE_WEIGHTS,
    WindowTarget, apply_params_into, ball_body_error, ball_untouched_ok, body_finite, build_params,
    car_at, car_flags, comp_errors, flags, flip_dir_ok, ground_seq_matches, ground_transitions,
    has_flip_reset, has_own_ball_contact, huber_scale, interval_moved, interval_same_ok,
    min_ball_dist, no_boost_pickup, orig_rows_transitions, pareto_end0_ok,
    probe_has_zero_physics_effect, residual_12, rot_error_rad, rot_mat, soccar_pad_positions,
    solve_small, span_has_wall, state_error, write_interval_rows,
};

/// Full-scene multi-interval window bounds.
const SCENE_MAX_UPDATES: usize = 5;
const SCENE_MAX_TICKS: usize = 56;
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

struct ExactSpanRoll {
    balls: Vec<BallState>,
    car_p_0: Vec<CarState>,
    cars_steps: Vec<Vec<CarState>>,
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

impl SceneSnap {
    #[inline]
    fn is_active(&self, pl: usize) -> bool {
        pl < 16 && (self.active_mask & (1u16 << pl)) != 0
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
        Self {
            arena,
            arena_nopads,
            hitboxes: hitboxes.to_vec(),
            teams: teams.to_vec(),
            subsets: HashMap::new(),
            players: hitboxes.len(),
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            tick_nopads: restore::EXTRA_HIT_WARMUP_TICKS,
            pad_positions,
            n_pads,
        }
    }

    fn snap_from_frame(
        &self,
        frames: &[Frame],
        from: usize,
        p: usize,
        steps: usize,
    ) -> Option<SceneSnap> {
        let fr0 = frames.get(from)?;
        if from + steps >= frames.len() {
            return None;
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

        let mut cars = Vec::with_capacity(self.players);
        for pl in 0..self.players {
            let car_row = car_at(frames, from, pl)?;
            if self.players <= 16 && (active_mask & (1u16 << pl)) == 0 {
                cars.push((CarState::DEFAULT, None));
                continue;
            }
            let state = restore::car_state(car_row).ok()?;
            let age = state
                .last_extra_hit_tick
                .and_then(|t| fr0.sim_tick.checked_sub(t));
            cars.push((state, age));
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
                    || !ball_can_touch_any_surface(&cars[pl].0, &ball, steps, true, true)
            });
        let mut pads = [0.0f32; MAX_PADS];
        if use_pads {
            for (idx, slot) in pads.iter_mut().take(self.n_pads).enumerate() {
                *slot = fr0.state.pad_cooldowns.get(idx).copied().unwrap_or(0.0);
            }
        }
        let mut other_controls = vec![Vec::new(); self.players];
        for (pl, slot) in other_controls.iter_mut().enumerate() {
            if pl == p || (self.players <= 16 && (active_mask & (1u16 << pl)) == 0) {
                continue;
            }
            slot.reserve(steps);
            for step in 0..steps {
                let c = car_at(frames, from + step, pl)?;
                slot.push(restore::controls(&c.controls));
            }
        }
        Some(SceneSnap {
            cars,
            sim_tick: fr0.sim_tick,
            ball,
            pads,
            n_pads: self.n_pads,
            use_pads,
            ball_parkable,
            active_mask,
            other_controls,
        })
    }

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
        let _ = self.roll_into_guarded(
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

    /// Like [`Self::roll_into`], optionally running an interval-0 guard `check_l0` right after
    /// `step + 1 == l0` (when `use_guard && l0 < tape_p.len()`) so rejected Stage 1 and Stage 2
    /// trials abort after `l0` ticks instead of rolling the entire 56-tick preview horizon.
    #[allow(clippy::too_many_arguments)]
    fn roll_into_guarded<F>(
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
        mut check_l0: F,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        let early_stop = use_guard && l0 > 0 && l0 < tape_p.len();
        let all_mask: u16 = if self.players <= 16 {
            ((1u32 << self.players) - 1) as u16
        } else {
            u16::MAX
        };
        if self.players <= 16 && snap.active_mask != all_mask && snap.active_mask != 0 {
            let hitboxes = &self.hitboxes;
            let teams = &self.teams;
            let sub = self
                .subsets
                .entry(snap.active_mask)
                .or_insert_with(|| SubsetArena::new(snap.active_mask, hitboxes, teams));
            let local_p = usize::from(sub.global_to_local[p]);
            let g2l = sub.global_to_local;
            if snap.use_pads && sub.arena_pads.is_none() {
                sub.ensure_pads(hitboxes, teams);
            }
            let l2g = &sub.local_to_global;
            let (arena, tick, ball_parked) = if snap.use_pads {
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
            if snap.use_pads
                && l2g.iter().enumerate().any(|(local_i, &pl)| {
                    (arena.get_car_state(local_i).phys.pos - snap.cars[pl].0.phys.pos)
                        .length_squared()
                        <= 1e-4
                })
            {
                // Clear RocketSim 0.4.0's private `boost_pad_grid.car_samples` when any car's new
                // start pose matches the reused arena's prior end pose (avoids a stale `continued` sweep).
                arena.reset_to_random_kickoff(Some(0));
                *ball_parked = false;
            }
            arena.clear_persistent_manifolds();
            if snap.ball_parkable {
                if !*ball_parked {
                    arena.set_ball_state(parked_ball());
                    arena.sleep_ball();
                    *ball_parked = true;
                }
            } else {
                arena.set_ball_state(snap.ball);
                if *ball_parked {
                    *ball_parked = false;
                    for local_i in 0..l2g.len() {
                        arena.refresh_car_contact_state(local_i);
                    }
                }
            }
            for (local_i, &pl) in l2g.iter().enumerate() {
                let (mut state, age) = snap.cars[pl];
                state.last_extra_hit_tick = age.and_then(|a| tick.checked_sub(a));
                arena.reset_car_transient_contacts(local_i);
                arena.seed_car_state(local_i, state);
            }
            for local_i in 0..l2g.len() {
                arena.refresh_car_sticky_gate(local_i);
            }
            if snap.use_pads {
                for (idx, &cd) in snap.pads[..snap.n_pads].iter().enumerate() {
                    arena.set_boost_pad_state(
                        idx,
                        BoostPadState {
                            cooldown: cd,
                            ..BoostPadState::default()
                        },
                    );
                }
            }
            car_p_out.clear();
            ball_out.clear();
            other_end0_out.clear();
            other_states_out.clear();
            other_states_out.resize(other_targets.len(), CarState::DEFAULT);
            let mut ot_cursor = 0usize;
            for (step, c_p) in tape_p.iter().enumerate() {
                for (local_i, &pl) in l2g.iter().enumerate() {
                    let ctrl = if pl == p {
                        restore::controls(c_p)
                    } else {
                        snap.other_controls[pl][step]
                    };
                    arena.set_car_controls(local_i, ctrl);
                }
                arena.step_tick();
                *tick += 1;
                let dst_tick = snap.sim_tick + step as u64 + 1;
                let mut st_p = *arena.get_car_state(local_p);
                st_p.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st_p.last_extra_hit_tick,
                    *tick,
                    dst_tick,
                    snap.cars[p].0.last_extra_hit_tick,
                );
                car_p_out.push(st_p);
                let bs = *arena.get_ball_state();
                ball_out.push(bs);
                if step + 1 == l0 {
                    for pl in 0..self.players {
                        let li = g2l[pl];
                        if li == u8::MAX {
                            other_end0_out.push(CarState::DEFAULT);
                        } else {
                            let mut st_pl = *arena.get_car_state(usize::from(li));
                            st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                                st_pl.last_extra_hit_tick,
                                *tick,
                                dst_tick,
                                snap.cars[pl].0.last_extra_hit_tick,
                            );
                            other_end0_out.push(st_pl);
                        }
                    }
                    if early_stop && !check_l0(car_p_out, &bs, other_end0_out) {
                        return false;
                    }
                }
                while ot_cursor < other_targets.len() && other_targets[ot_cursor].idx == step {
                    let pl = other_targets[ot_cursor].player;
                    let li = g2l[pl];
                    if li != u8::MAX {
                        let mut st_pl = *arena.get_car_state(usize::from(li));
                        st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                            st_pl.last_extra_hit_tick,
                            *tick,
                            dst_tick,
                            snap.cars[pl].0.last_extra_hit_tick,
                        );
                        other_states_out[ot_cursor] = st_pl;
                    }
                    ot_cursor += 1;
                }
            }
            return true;
        }
        let (arena, tick) = if snap.use_pads {
            (&mut self.arena, &mut self.tick)
        } else {
            (&mut self.arena_nopads, &mut self.tick_nopads)
        };
        if snap.use_pads
            && snap.cars.iter().enumerate().any(|(pl, &(state, _))| {
                (arena.get_car_state(pl).phys.pos - state.phys.pos).length_squared() <= 1e-4
            })
        {
            arena.reset_to_random_kickoff(Some(0));
        }
        arena.clear_persistent_manifolds();
        for (pl, &(mut state, age)) in snap.cars.iter().enumerate() {
            state.last_extra_hit_tick = age.and_then(|a| tick.checked_sub(a));
            arena.reset_car_transient_contacts(pl);
            arena.seed_car_state(pl, state);
        }
        arena.set_ball_state(snap.ball);
        for pl in 0..snap.cars.len() {
            arena.refresh_car_sticky_gate(pl);
        }
        if snap.use_pads {
            for (idx, &cd) in snap.pads[..snap.n_pads].iter().enumerate() {
                arena.set_boost_pad_state(
                    idx,
                    BoostPadState {
                        cooldown: cd,
                        ..BoostPadState::default()
                    },
                );
            }
        }
        car_p_out.clear();
        ball_out.clear();
        other_end0_out.clear();
        other_states_out.clear();
        other_states_out.resize(other_targets.len(), CarState::DEFAULT);
        let mut ot_cursor = 0usize;
        for (step, c_p) in tape_p.iter().enumerate() {
            for pl in 0..self.players {
                let ctrl = if pl == p {
                    restore::controls(c_p)
                } else {
                    snap.other_controls[pl][step]
                };
                arena.set_car_controls(pl, ctrl);
            }
            arena.step_tick();
            *tick += 1;
            let dst_tick = snap.sim_tick + step as u64 + 1;
            let mut st_p = *arena.get_car_state(p);
            st_p.last_extra_hit_tick = restore::rebase_last_extra_hit(
                st_p.last_extra_hit_tick,
                *tick,
                dst_tick,
                snap.cars[p].0.last_extra_hit_tick,
            );
            car_p_out.push(st_p);
            let bs = *arena.get_ball_state();
            ball_out.push(bs);
            if step + 1 == l0 {
                for pl in 0..self.players {
                    let mut st_pl = *arena.get_car_state(pl);
                    st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                        st_pl.last_extra_hit_tick,
                        *tick,
                        dst_tick,
                        snap.cars[pl].0.last_extra_hit_tick,
                    );
                    other_end0_out.push(st_pl);
                }
                if early_stop && !check_l0(car_p_out, &bs, other_end0_out) {
                    return false;
                }
            }
            while ot_cursor < other_targets.len() && other_targets[ot_cursor].idx == step {
                let pl = other_targets[ot_cursor].player;
                let mut st_pl = *arena.get_car_state(pl);
                st_pl.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st_pl.last_extra_hit_tick,
                    *tick,
                    dst_tick,
                    snap.cars[pl].0.last_extra_hit_tick,
                );
                other_states_out[ot_cursor] = st_pl;
                ot_cursor += 1;
            }
        }
        true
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
        let mut step_once = |override_p: Option<&CarState>| -> Option<(CarState, BallState)> {
            let mut states = Vec::with_capacity(self.players);
            let mut ctrls = Vec::with_capacity(self.players);
            for pl in 0..self.players {
                let car_row = car_at(frames, b, pl)?;
                let mut row_copy = *car_row;
                if pl == p
                    && let Some(st) = override_p
                {
                    row_copy.internals = crate::convert::car(st).internals;
                }
                let mut state = restore::car_state(&row_copy).ok()?;
                state.last_extra_hit_tick = state
                    .last_extra_hit_tick
                    .and_then(|t| self.tick.checked_sub(fr_b.sim_tick.checked_sub(t)?));
                states.push(state);
                ctrls.push(restore::controls(&row_copy.controls));
            }
            if states.iter().enumerate().any(|(pl, state)| {
                (self.arena.get_car_state(pl).phys.pos - state.phys.pos).length_squared() <= 1e-4
            }) {
                self.arena.reset_to_random_kickoff(Some(0));
            }
            self.arena.clear_persistent_manifolds();
            for (pl, (state, ctrl)) in states.into_iter().zip(ctrls).enumerate() {
                self.arena.reset_car_transient_contacts(pl);
                self.arena.seed_car_state(pl, state);
                self.arena.set_car_controls(pl, ctrl);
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
                self.arena.set_boost_pad_state(
                    idx,
                    BoostPadState {
                        cooldown: cd,
                        ..BoostPadState::default()
                    },
                );
            }
            self.arena.step_tick();
            self.tick += 1;
            Some((*self.arena.get_car_state(p), *self.arena.get_ball_state()))
        };
        let Some((orig_p, orig_ball)) = step_once(None) else {
            return false;
        };
        let Some((sim_p, sim_ball)) = step_once(Some(new_b_state)) else {
            return false;
        };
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
    /// Returns `ExactSpanRoll` so commits are 100% tick-for-tick bit-exact with `RESTORE =1` across
    /// every car and ball row in `[a, end_row]`.
    #[allow(clippy::too_many_arguments)]
    fn roll_exact_span(
        &mut self,
        frames: &[Frame],
        a: usize,
        b: usize,
        end_row: usize,
        p: usize,
        tape0_p: &[Controls],
        new_b_internals: Option<&CarState>,
    ) -> Option<ExactSpanRoll> {
        let len = end_row.checked_sub(a)?;
        let l0 = b.saturating_sub(a);
        if len == 0 || l0 == 0 || tape0_p.len() != l0 || end_row < b || end_row >= frames.len() {
            return None;
        }
        let fr0 = &frames[a];
        let mut orig_hits = Vec::with_capacity(self.players);
        let mut start_states = Vec::with_capacity(self.players);
        for pl in 0..self.players {
            let car_row = car_at(frames, a, pl)?;
            let mut state = restore::car_state(car_row).ok()?;
            orig_hits.push(state.last_extra_hit_tick);
            state.last_extra_hit_tick = state
                .last_extra_hit_tick
                .and_then(|t| self.tick.checked_sub(fr0.sim_tick.checked_sub(t)?));
            start_states.push(state);
        }
        if start_states.iter().enumerate().any(|(pl, state)| {
            (self.arena.get_car_state(pl).phys.pos - state.phys.pos).length_squared() <= 1e-4
        }) {
            self.arena.reset_to_random_kickoff(Some(0));
        }
        self.arena.clear_persistent_manifolds();
        for (pl, state) in start_states.into_iter().enumerate() {
            self.arena.reset_car_transient_contacts(pl);
            self.arena.seed_car_state(pl, state);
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
            self.arena.set_boost_pad_state(
                idx,
                BoostPadState {
                    cooldown: cd,
                    ..BoostPadState::default()
                },
            );
        }

        let mut balls = Vec::with_capacity(len);
        let mut car_p_0 = Vec::with_capacity(l0);
        let mut cars_steps = Vec::with_capacity(len);
        for step in 0..len {
            let row = a + step;
            for pl in 0..self.players {
                let ctrl = if pl == p && row < b {
                    restore::controls(&tape0_p[step])
                } else {
                    restore::controls(&car_at(frames, row, pl)?.controls)
                };
                self.arena.set_car_controls(pl, ctrl);
            }
            self.arena.step_tick();
            self.tick += 1;
            let next_row = row + 1;
            let dst_tick = frames[next_row].sim_tick;
            balls.push(*self.arena.get_ball_state());
            let mut step_cars = Vec::with_capacity(self.players);
            for (pl, orig_hit) in orig_hits.iter().copied().enumerate() {
                let mut st = *self.arena.get_car_state(pl);
                st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st.last_extra_hit_tick,
                    self.tick,
                    dst_tick,
                    orig_hit,
                );
                step_cars.push(st);
            }
            if step < l0 {
                car_p_0.push(step_cars[p]);
            }
            cars_steps.push(step_cars);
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
                            let mut st_b = restore::car_state(&mod_b).ok()?;
                            orig_hits[p] = st_b.last_extra_hit_tick;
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
                        let mut st_o = restore::car_state(car_o).ok()?;
                        orig_hits[pl] = st_o.last_extra_hit_tick;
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
        Some(ExactSpanRoll {
            balls,
            car_p_0,
            cars_steps,
        })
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
    if l0 == 0 || cur_tape.len() < l0 || base_states.len() < l0 {
        return out;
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
    let mut push_valid = |tried: Vec<Controls>, dist: usize| {
        if tried[..l0] != cur_tape[..l0]
            && jump_press_count(prev_jump, &tried[..l0]) == orig_presses
            && (!tried[l0 - 1].jump && next_jump) == orig_b_rise
        {
            out.push((tried, dist));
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
            let mut tried = cur_tape.to_vec();
            if to > at {
                for row in &mut tried[at..to] {
                    row.jump = cur_tape[at - 1].jump;
                }
                if is_air_dodge && to < l0 {
                    let dodge = cur_tape[at];
                    let pre = cur_tape[at - 1];
                    for row in &mut tried[at..to] {
                        row.pitch = pre.pitch;
                        row.yaw = pre.yaw;
                        row.roll = pre.roll;
                    }
                    tried[to].pitch = dodge.pitch;
                    tried[to].yaw = dodge.yaw;
                    tried[to].roll = dodge.roll;
                }
            } else {
                for row in &mut tried[to..at] {
                    row.jump = cur_tape[at].jump;
                }
                if is_air_dodge {
                    let dodge = cur_tape[at];
                    let pre = cur_tape[at - 1];
                    tried[to].pitch = dodge.pitch;
                    tried[to].yaw = dodge.yaw;
                    tried[to].roll = dodge.roll;
                    for row in &mut tried[to + 1..=at] {
                        row.pitch = pre.pitch;
                        row.yaw = pre.yaw;
                        row.roll = pre.roll;
                    }
                }
            }
            push_valid(tried, to.abs_diff(at));
        }
    }

    if prev_jump && !cur_tape[0].jump {
        for to in 1..=reach.min(l0) {
            let mut tried = cur_tape.to_vec();
            for row in &mut tried[..to] {
                row.jump = true;
            }
            push_valid(tried, to);
        }
    } else if !prev_jump && cur_tape[0].jump {
        for to in 1..=reach.min(l0.saturating_sub(1)) {
            let mut tried = cur_tape.to_vec();
            for row in &mut tried[..to] {
                row.jump = false;
            }
            if !start_gnd {
                let dodge = cur_tape[0];
                let fill = cur_tape.get(1).copied().unwrap_or_default();
                for row in &mut tried[..to] {
                    row.pitch = fill.pitch;
                    row.yaw = fill.yaw;
                    row.roll = fill.roll;
                }
                tried[to].pitch = dodge.pitch;
                tried[to].yaw = dodge.yaw;
                tried[to].roll = dodge.roll;
            }
            push_valid(tried, to);
        }
    }

    if cur_tape[l0 - 1].jump && !next_jump {
        for to in l0.saturating_sub(reach)..l0 {
            let mut tried = cur_tape.to_vec();
            for row in &mut tried[to..l0] {
                row.jump = false;
            }
            push_valid(tried, l0 - to);
        }
    }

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

    let mut base_p_buf: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut base_ball_buf: Vec<BallState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut base_other_end0: Vec<CarState> = Vec::with_capacity(players);
    let mut base_other_states: Vec<CarState> = Vec::with_capacity(16);
    let mut trial_p_buf: Vec<CarState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut trial_ball_buf: Vec<BallState> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut trial_other_end0: Vec<CarState> = Vec::with_capacity(players);
    let mut trial_other_states: Vec<CarState> = Vec::with_capacity(16);
    let mut probe_tape: Vec<Controls> = Vec::with_capacity(SCENE_MAX_TICKS);
    let mut jac_buf: Vec<f32> = Vec::with_capacity(MAX_DIM * (12 * SCENE_MAX_UPDATES + 48));
    let mut res_buf: Vec<f32> = Vec::with_capacity(12 * SCENE_MAX_UPDATES + 48);
    let mut trial_res: Vec<f32> = Vec::with_capacity(12 * SCENE_MAX_UPDATES + 48);

    for p in 0..players {
        let updates = &all_updates[p];
        if updates.len() < 3 {
            continue;
        }
        let n_int = updates.len() - 1;
        let eligible: Vec<bool> = (0..n_int)
            .map(|i| scene_interval_eligible(frames, p, updates[i], updates[i + 1], players))
            .collect();

        for i in 0..n_int {
            if !eligible[i] {
                continue;
            }
            let a = updates[i];
            let b = updates[i + 1];
            let l0 = b - a;
            let mut w_max = 1usize;
            while w_max < SCENE_MAX_UPDATES
                && i + w_max < n_int
                && eligible[i + w_max]
                && updates[i + w_max + 1] - a <= SCENE_MAX_TICKS
            {
                w_max += 1;
            }
            let end_max = updates[i + w_max];
            if pass2 && !pass2_any_edited[a..=end_max].iter().any(|&e| e) {
                continue;
            }
            if !window_needs_scene(frames, p, a, b, end_max) {
                continue;
            }
            let (Some(&start_car), Some(&target_b)) = (car_at(frames, a, p), car_at(frames, b, p))
            else {
                continue;
            };
            let mut full_tape: Vec<Controls> = (a..end_max)
                .filter_map(|r| car_at(frames, r, p).map(|c| c.controls))
                .collect();
            if full_tape.len() != end_max - a {
                continue;
            }
            let Some(snap) = arena.snap_from_frame(frames, a, p, end_max - a) else {
                continue;
            };
            if pass2
                && !scene_ball_edited[a..=end_max].iter().any(|&e| e)
                && !(0..players).any(|pl| {
                    snap.is_active(pl)
                        && (pass2_traj_car_edited[pl][a..=end_max].iter().any(|&e| e)
                            || if pl == p {
                                b < end_max
                                    && scene_car_edited[p][b + 1..=end_max].iter().any(|&e| e)
                            } else {
                                scene_car_edited[pl][a..=end_max].iter().any(|&e| e)
                            })
                })
            {
                continue;
            }
            // Collect other cars' truth updates inside `(a..=end_max]` upfront so a single initial rollout
            // yields exact base states for `p`, ball, and all other cars (including any bumped car `o` in `(a..=b]`).
            let mut other_targets = Vec::new();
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
            arena.roll_into(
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
                    && arena
                        .roll_exact_span(frames, a, b, b, p, &full_tape[..l0], None)
                        .is_some_and(|exact| {
                            (0..l0.saturating_sub(1)).all(|k| {
                                car_at(frames, a + k + 1, p)
                                    .is_some_and(|row| exact_same_row_ok(&exact.car_p_0[k], row))
                            })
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
            let recorded_touch_int0 = has_own_ball_contact(frames, p, a, b);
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

            // Truncate rollout buffers & other-car targets to the active horizon `total`.
            base_p_buf.truncate(total);
            base_ball_buf.truncate(total);
            let keep_others = other_targets.partition_point(|ot| ot.idx < total);
            other_targets.truncate(keep_others);
            base_other_states.truncate(keep_others);

            // Detect clean single-car bump neighborhood inside `[a, b]`: if exactly one other car `o` is
            // within `BUMP_CAR_DIST` of `p` in `[a, b]` and has a truth update `b_other` in `[b, end]`
            // with no third car or ball contact/wall on `o`, unlock in-interval bump shooting.
            let close_int0: Vec<usize> = (0..players)
                .filter(|&pl| {
                    pl != p
                        && (a..=b).any(|r| {
                            car_at(frames, r, p).zip(car_at(frames, r, pl)).is_some_and(
                                |(cp, co)| {
                                    (Vec3A::from(cp.body.position) - Vec3A::from(co.body.position))
                                        .length()
                                        < BUMP_CAR_DIST
                                },
                            )
                        })
                })
                .collect();
            let allow_bump_other: Option<(usize, usize)> = if close_int0.len() == 1 {
                let o = close_int0[0];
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

            let mut ball_targets = Vec::new();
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

            let mut base_rolled = base_p_buf.clone();
            let mut base_ball_rolled = base_ball_buf.clone();
            let orig_ball_end0 = base_ball_rolled[l0 - 1];
            let orig_other_end0 = base_other_end0.clone();
            let mut base_other_end0_snap = orig_other_end0.clone();
            let orig_end0 = base_rolled[l0 - 1];
            let mut base_end0 = orig_end0;
            let mut boost_changed = false;
            let mut disc_edited = false;

            // Check whether window has meaningful error worth optimizing.
            let mut max_pos = 0.0f32;
            let mut max_vel_tail = 0.0f32;
            let mut max_rot = 0.0f32;
            let mut max_ang = 0.0f32;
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
            }
            let ball_worthy = ball_targets
                .iter()
                .any(|bt| bt.active_in_res && bt.base_err > 0.35);
            let worthy = if pass2 {
                ball_worthy || max_pos >= 0.45
            } else {
                ball_worthy
                    || max_pos >= SKIP_POS_UU
                    || max_vel_tail >= SKIP_VEL_TAIL_UUS
                    || max_rot >= SKIP_ROT_RAD
                    || max_ang >= SKIP_ANG_RADS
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

            // Stage 1: Full-scene discrete `boost` / `handbrake` / `jump` edge search on `[a .. end]` (Pass 0 only).
            if !pass2
                && (has_boost_edge || has_hb_edge || has_jump_edge)
                && total <= SCENE_MAX_TICKS
            {
                let w_disc = w_valid.min(DISC_MAX_UPDATES);
                let w_norm_d = UPDATE_WEIGHTS[..w_disc]
                    .iter()
                    .map(|w| w * w)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                let mut d_targets = Vec::with_capacity(w_disc);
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
                    let mut cur_tape = full_tape[..total].to_vec();
                    let mut stage1_edited = false;
                    struct DiscCand {
                        gain: f32,
                        cost: f32,
                        tape: Vec<Controls>,
                        is_boost: bool,
                    }
                    for _ in 0..DISC_MOVES {
                        let mut best_cand: Option<DiscCand> = None;
                        let mut try_cand = |cand: Vec<Controls>, dist: usize, is_boost: bool| {
                            if is_boost && !all_boost_checked {
                                return;
                            }
                            let completed = arena.roll_into_guarded(
                                &snap,
                                p,
                                &cand,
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
                                && best_cand.as_ref().is_none_or(|bc| gain > bc.gain)
                            {
                                best_cand = Some(DiscCand {
                                    gain,
                                    cost,
                                    tape: cand,
                                    is_boost,
                                });
                            }
                        };

                        if has_boost_edge {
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
                                    let mut tried = cur_tape.clone();
                                    let (rows, val) = if to > at {
                                        (at..to, cur_tape[at - 1].boost)
                                    } else {
                                        (to..at, cur_tape[at].boost)
                                    };
                                    for row in rows {
                                        tried[row].boost = val;
                                    }
                                    try_cand(tried, to.abs_diff(at), true);
                                }
                            }
                            if let Some(prev_c) = prev_ctrl
                                && prev_c.boost != cur_tape[0].boost
                            {
                                for to in 1..=DISC_REACH.min(l0) {
                                    let mut tried = cur_tape.clone();
                                    for row in &mut tried[..to] {
                                        row.boost = prev_c.boost;
                                    }
                                    try_cand(tried, to, true);
                                }
                            }
                            if target_b.controls.boost != cur_tape[l0 - 1].boost {
                                for to in l0.saturating_sub(DISC_REACH)..l0 {
                                    let mut tried = cur_tape.clone();
                                    for row in &mut tried[to..l0] {
                                        row.boost = target_b.controls.boost;
                                    }
                                    try_cand(tried, l0 - to, true);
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
                                    let mut tried = cur_tape.clone();
                                    let (rows, val) = if to > at {
                                        (at..to, cur_tape[at - 1].handbrake)
                                    } else {
                                        (to..at, cur_tape[at].handbrake)
                                    };
                                    for row in rows {
                                        tried[row].handbrake = val;
                                    }
                                    try_cand(tried, to.abs_diff(at), false);
                                }
                            }
                            if let Some(prev_c) = prev_ctrl
                                && prev_c.handbrake != cur_tape[0].handbrake
                            {
                                for to in 1..=DISC_REACH.min(l0) {
                                    let mut tried = cur_tape.clone();
                                    for row in &mut tried[..to] {
                                        row.handbrake = prev_c.handbrake;
                                    }
                                    try_cand(tried, to, false);
                                }
                            }
                            if target_b.controls.handbrake != cur_tape[l0 - 1].handbrake {
                                for to in l0.saturating_sub(DISC_REACH)..l0 {
                                    let mut tried = cur_tape.clone();
                                    for row in &mut tried[to..l0] {
                                        row.handbrake = target_b.controls.handbrake;
                                    }
                                    try_cand(tried, l0 - to, false);
                                }
                            }
                        }

                        if has_jump_edge {
                            for (tried, dist) in scene_jump_candidates(
                                &cur_tape,
                                l0,
                                prev_jump,
                                target_b.controls.jump,
                                start_gnd,
                                &base_rolled[..l0],
                                SCENE_JUMP_REACH,
                            ) {
                                try_cand(tried, dist, false);
                            }
                        }

                        let Some(DiscCand {
                            cost: new_cost,
                            tape: cand,
                            is_boost,
                            ..
                        }) = best_cand
                        else {
                            break;
                        };
                        cur_cost = new_cost;
                        cur_tape = cand;
                        boost_changed |= is_boost;
                        stage1_edited = true;
                        disc_edited = true;
                        done.scene_switches += 1;
                    }

                    if stage1_edited {
                        full_tape[..l0].copy_from_slice(&cur_tape[..l0]);
                        arena.roll_into(
                            &snap,
                            p,
                            &full_tape[..total],
                            l0,
                            &other_targets,
                            &mut base_p_buf,
                            &mut base_ball_buf,
                            &mut base_other_end0,
                            &mut base_other_states,
                        );
                        base_rolled = base_p_buf.clone();
                        base_ball_rolled = base_ball_buf.clone();
                        base_other_end0_snap = base_other_end0.clone();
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
            let mut targets = Vec::with_capacity(w_valid);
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

            let gnd_mask: Vec<bool> = (0..total)
                .map(|k| {
                    if k == 0 {
                        start_gnd
                    } else {
                        base_rolled[k - 1].is_on_ground()
                    }
                })
                .collect();
            let jump_edge_mask: Vec<bool> = (0..total)
                .map(|k| {
                    let prev_j = if k == 0 {
                        prev_jump
                    } else {
                        base_tape[k - 1].jump
                    };
                    base_tape[k].jump && !prev_j
                })
                .collect();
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
            let lm_iters =
                if max_pos >= THREE_ITER_POS || max_rot >= THREE_ITER_ROT_RAD || ball_worthy {
                    3
                } else {
                    2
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

            let mut cont_tape: Option<Vec<Controls>> = None;
            let mut cont_rolled0: Option<Vec<CarState>> = None;
            let mut cont_ball0: Option<BallState> = None;
            let mut cont_other0: Option<Vec<CarState>> = None;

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
                let mut seed_tape = base_tape.to_vec();
                let mut seed_rolled_opt: Option<Vec<CarState>> = None;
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
                            let mut cand = base_tape.to_vec();
                            for c in &mut cand[..l0] {
                                c.throttle = val;
                            }
                            arena.roll_into(
                                &snap,
                                p,
                                &cand,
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
                                    seed_tape = cand.clone();
                                    seed_rolled_opt = Some(trial_p_buf.clone());
                                    cont_tape = Some(cand);
                                    cont_rolled0 = Some(trial_p_buf[..l0].to_vec());
                                    cont_ball0 = Some(trial_ball_buf[l0 - 1]);
                                    cont_other0 = Some(trial_other_end0.clone());
                                }
                            }
                        }
                    }
                } else if all_air0 && high_err && cancel_sign != 0.0 {
                    for val in [cancel_sign, 0.0_f32] {
                        let mut cand = base_tape.to_vec();
                        let mut changed = false;
                        for k in 0..l0 {
                            if !jump_edge_mask[k] && (cand[k].pitch - val).abs() > 0.05 {
                                cand[k].pitch = val;
                                changed = true;
                            }
                        }
                        if !changed {
                            continue;
                        }
                        arena.roll_into(
                            &snap,
                            p,
                            &cand,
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
                                seed_tape = cand.clone();
                                seed_rolled_opt = Some(trial_p_buf.clone());
                                cont_tape = Some(cand);
                                cont_rolled0 = Some(trial_p_buf[..l0].to_vec());
                                cont_ball0 = Some(trial_ball_buf[l0 - 1]);
                                cont_other0 = Some(trial_other_end0.clone());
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
                let mut cur_tape = seed_tape.clone();
                let mut cur_rolled_p: Vec<CarState> =
                    seed_rolled_opt.unwrap_or_else(|| base_rolled.clone());
                let mut lambda = 1.0f64;
                let mut w0_scale = 1.0f64;
                let mut w_ball_scale = 1.0f64;
                let mut w_other_scale = 1.0f64;
                let mut jac_valid = false;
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
                                if probe_tape == cur_tape {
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
                                let fd_completed = arena.roll_into_guarded(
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
                                            || ball_untouched_ok(ball0, &base_ball_rolled[l0 - 1]);
                                        fd_other0_ok && fd_ball0_ok
                                    },
                                );
                                if !fd_completed {
                                    continue;
                                }
                                let fd_other0_ok = trial_other_end0
                                    .iter()
                                    .zip(&base_other_end0_snap)
                                    .enumerate()
                                    .all(|(pl, (co, bo))| {
                                        pl == p
                                            || allow_bump_other.is_some_and(|(bo_p, _)| pl == bo_p)
                                            || car_untouched_ok(co, bo)
                                    });
                                let fd_ball0_ok = allow_in_touch_ball
                                    || ball_untouched_ok(
                                        &trial_ball_buf[l0 - 1],
                                        &base_ball_rolled[l0 - 1],
                                    );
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
                                    for k in 0..res_dim {
                                        col[k] = (trial_res[k] - res_buf[k]) * inv_step;
                                    }
                                    found_col = true;
                                    break;
                                }
                            }
                            if !found_col {
                                jac[j * res_dim..(j + 1) * res_dim].fill(0.0);
                            }
                        }
                        jac_valid = true;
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
                            if probe_tape == cur_tape {
                                break;
                            }
                            prev_loss = cur_loss;
                            let mut l0_pareto_fail = false;
                            let mut l0_other_fail = false;
                            let mut l0_ball_fail = false;
                            let ls_completed = arena.roll_into_guarded(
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
                                    u = u_new;
                                    std::mem::swap(&mut res_buf, &mut trial_res);
                                    cur_loss = new_loss;
                                    std::mem::swap(&mut cur_tape, &mut probe_tape);
                                    cur_rolled_p.clear();
                                    cur_rolled_p.extend_from_slice(&trial_p_buf);
                                    if cur_loss < best_loss && new_err < best_err {
                                        best_loss = cur_loss;
                                        best_err = new_err;
                                        cont_tape = Some(cur_tape.clone());
                                        cont_rolled0 = Some(trial_p_buf[..l0].to_vec());
                                        cont_ball0 = Some(trial_ball_buf[l0 - 1]);
                                        cont_other0 = Some(trial_other_end0.clone());
                                    }
                                    lambda = (lambda * 0.5).max(1e-3);
                                    jac_valid = false;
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
                        if iter + 1 < lm_iters && prev_loss - cur_loss < 0.10 * prev_loss {
                            break;
                        }
                    } else {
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
                    cont_tape = None;
                    cont_rolled0 = None;
                    cont_ball0 = None;
                    cont_other0 = None;
                }
            }

            let (final_tape0, final_rolled0, final_ball_end0, final_other_end0) =
                if let (Some(ct), Some(cr), Some(cb), Some(co)) =
                    (cont_tape, cont_rolled0, cont_ball0, cont_other0)
                {
                    let p_moved = interval_moved(&cr, &base_rolled[..l0], &ct[..l0]);
                    let b_moved = !ball_untouched_ok(&cb, &base_ball_rolled[l0 - 1]);
                    let o_moved = allow_bump_other
                        .is_some_and(|(o, _)| !car_untouched_ok(&co[o], &base_other_end0_snap[o]));
                    if ct[..l0] != base_tape[..l0] && (p_moved || b_moved || o_moved) {
                        (Some(ct), Some(cr), cb, co)
                    } else if disc_edited {
                        (
                            Some(base_tape.to_vec()),
                            Some(base_rolled[..l0].to_vec()),
                            base_ball_rolled[l0 - 1],
                            base_other_end0_snap.clone(),
                        )
                    } else {
                        (
                            None,
                            None,
                            base_ball_rolled[l0 - 1],
                            base_other_end0_snap.clone(),
                        )
                    }
                } else if disc_edited {
                    (
                        Some(base_tape.to_vec()),
                        Some(base_rolled[..l0].to_vec()),
                        base_ball_rolled[l0 - 1],
                        base_other_end0_snap.clone(),
                    )
                } else {
                    (
                        None,
                        None,
                        base_ball_rolled[l0 - 1],
                        base_other_end0_snap.clone(),
                    )
                };

            let Some((ft, _fr_open)) = final_tape0.zip(final_rolled0) else {
                continue;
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
            let orig_tape0: Vec<Controls> = (a..b)
                .filter_map(|r| car_at(frames, r, p).map(|c| c.controls))
                .collect();
            let Some(ExactSpanRoll {
                balls: orig_balls,
                car_p_0: orig_p0,
                cars_steps: orig_cars_steps,
            }) = arena.roll_exact_span(frames, a, b, commit_end, p, &orig_tape0, None)
            else {
                continue;
            };
            // Verify every interior row of `p` in `(a, b)` matches exact snapped simulation.
            let p_exact_same = (0..l0.saturating_sub(1)).all(|k| {
                car_at(frames, a + k + 1, p).is_some_and(|row| exact_same_row_ok(&orig_p0[k], row))
            });
            if !p_exact_same || ball_end.is_some_and(|bb| !ball_same_ok(frames, a, bb, &orig_balls))
            {
                continue;
            }
            // First check exact snapped roll with `new_b_internals = None` to obtain `new_p0[l0 - 1]`.
            let Some(ExactSpanRoll {
                balls: mut new_balls,
                car_p_0: new_p0,
                cars_steps: mut new_cars_steps,
            }) = arena.roll_exact_span(frames, a, b, commit_end, p, &ft[..l0], None)
            else {
                continue;
            };
            let mid_boost_ok = boost_changed
                || (0..l0)
                    .all(|k| (new_p0[k].boost - orig_p0[k].boost).abs() <= PARETO_BOOST_STRICT);
            let new_end0 = new_p0[l0 - 1];
            if !mid_boost_ok
                || flags(&new_end0) != car_flags(&target_b)
                || !flip_dir_ok(&new_end0, &target_b)
                || ground_transitions(start_gnd, &new_p0) != orig_tr0
                || (strict_wall_gnd && !ground_seq_matches(frames, p, a, &new_p0))
                || !pareto_end0_ok(
                    &new_end0,
                    &orig_p0[l0 - 1],
                    &target_b,
                    boost_changed,
                    !disc_edited,
                )
            {
                continue;
            }
            let write_b_internals = arena.post_boundary_internals_ok(frames, b, p, &new_end0);
            if commit_end > b && write_b_internals {
                let Some(ExactSpanRoll {
                    balls: nb2,
                    cars_steps: nc2,
                    ..
                }) = arena.roll_exact_span(frames, a, b, commit_end, p, &ft[..l0], Some(&new_end0))
                else {
                    continue;
                };
                new_balls = nb2;
                new_cars_steps = nc2;
            }
            // If `commit_end > b`, car `p` must remain untouched after `b` through `commit_end`.
            let p_post_b_ok = (l0..new_cars_steps.len())
                .all(|step| car_untouched_ok(&new_cars_steps[step][p], &orig_cars_steps[step][p]));
            if !p_post_b_ok {
                continue;
            }
            // Verify every car `pl != p` (except allowed bumped car `o`) is untouched at every tick.
            let bumped_pl = other_end.map(|(o, _)| o);
            let third_cars_ok = new_cars_steps.iter().zip(&orig_cars_steps).all(|(ns, os)| {
                ns.iter()
                    .zip(os)
                    .enumerate()
                    .all(|(pl, (c, o))| pl == p || bumped_pl == Some(pl) || car_untouched_ok(c, o))
            });
            if !third_cars_ok {
                continue;
            }
            // Verify bumped car `o` (if it moved at any tick in exact snapped roll).
            let o_exact_changed = bumped_pl.is_some_and(|o| {
                new_cars_steps
                    .iter()
                    .zip(&orig_cars_steps)
                    .any(|(ns, os)| !car_untouched_ok(&ns[o], &os[o]))
            });
            let other_prop = if o_exact_changed {
                let Some((o, bo)) = other_end else {
                    continue;
                };
                let o_len = bo - a;
                let o_post_ok = (o_len..new_cars_steps.len()).all(|step| {
                    car_untouched_ok(&new_cars_steps[step][o], &orig_cars_steps[step][o])
                });
                let o_exact_same = (a + 1..bo).all(|r| {
                    if frames[r].updates.car_updated.get(o) == Some(&Some(true)) {
                        return true;
                    }
                    let step = r - a - 1;
                    car_at(frames, r, o)
                        .is_some_and(|row| exact_same_row_ok(&orig_cars_steps[step][o], row))
                });
                let o_boost_ok = (0..o_len).all(|step| {
                    (new_cars_steps[step][o].boost - orig_cars_steps[step][o].boost).abs()
                        <= PARETO_BOOST_STRICT
                });
                let Some(start_o) = car_at(frames, a, o) else {
                    continue;
                };
                let o_start_gnd = start_o.internals.is_on_ground;
                let o_orig_tr = orig_rows_transitions(frames, o, a, bo);
                let o_new_states: Vec<CarState> =
                    (0..o_len).map(|step| new_cars_steps[step][o]).collect();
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
                    let new_o = &new_cars_steps[step][o];
                    let orig_o = &orig_cars_steps[step][o];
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
                let new_o_end = new_cars_steps[o_len - 1][o];
                let write_bo_internals =
                    commit_end == bo && arena.post_boundary_internals_ok(frames, bo, o, &new_o_end);
                Some((o, bo, o_new_states, write_bo_internals))
            } else {
                None
            };
            // Verify ball: either strictly untouched at every tick, or strict ball Pareto on `(a..=bb]`.
            let ball_exact_changed = new_balls
                .iter()
                .zip(&orig_balls)
                .any(|(nb, ob)| !ball_untouched_ok(nb, ob));
            let ball_prop = if ball_exact_changed {
                let Some(bb) = ball_end else {
                    continue;
                };
                let bb_len = bb - a;
                let ball_post_ok = (bb_len..new_balls.len())
                    .all(|step| ball_untouched_ok(&new_balls[step], &orig_balls[step]));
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
                    let (bp, bv, ba) = ball_pos_vel_ang_err(&orig_balls[idx], &body);
                    let be = ball_body_error(&orig_balls[idx], &body);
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
                    if !ball_pareto_ok(&new_balls[idx], &bt_chk) {
                        prop_ok = false;
                        break;
                    }
                }
                if !prop_ok {
                    continue;
                }
                Some((bb, new_balls))
            } else {
                None
            };

            if !disc_edited
                && !ball_exact_changed
                && !o_exact_changed
                && !interval_moved(&new_p0, &orig_p0, &ft[..l0])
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
                &new_p0,
                &target_b,
                write_b_internals,
                write_mid_boost,
            );
            // Commit bumped car `o` non-update rows in `(a, bo)` without touching any update body or boost.
            if let Some((o, bo, o_states, write_bo_internals)) = other_prop {
                scene_car_edited[o][a..=bo].fill(true);
                for r in a + 1..=bo {
                    let step = r - a - 1;
                    let new_car = crate::convert::car(&o_states[step]);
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
            if let Some((bb, new_balls)) = ball_prop {
                scene_ball_edited[a..=bb].fill(true);
                for r in a + 1..bb {
                    if frames[r].updates.ball_ticks_since_update != Some(0) {
                        frames[r].state.ball.body =
                            crate::convert::body(&new_balls[r - a - 1].phys);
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
}
