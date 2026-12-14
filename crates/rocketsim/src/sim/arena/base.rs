use std::{
    f32::consts::PI,
    io::{Error as IoError, ErrorKind, Result as IoResult},
    iter::repeat_n,
    mem::swap,
};

use arrayvec::ArrayVec;
use fastrand::Rng;
use glam::{EulerRot, Mat3A, Vec3A};

use super::{
    ArenaContactTracker, ArenaStepBuffers, ContactGeometry,
    planes::{arena_plane, soccar_goal_floors},
};
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
use crate::bullet::linear_math::has_fma;
use crate::{
    ARENA_COLLISION_SHAPES, ActivationState, ArenaConfig,
    ArenaEvent::{BallHitWorld, CarPickupBoost},
    ArenaMemWeightMode, ArenaState, BallHitWorldEvent, BoostPadConfig, BoostPadGrid, BoostPadState,
    Car, CarBodyConfig, CarControls, CarCore, CarInfo, CarPickupBoostEvent, CarState, GameMode,
    MutatorConfig, PhysState, Team,
    bullet::{
        collision::{broadphase::GridBroadphase, shapes::collision_shape::CollisionShapes},
        dynamics::{
            discrete_dynamics_world::DiscreteDynamicsWorld,
            rigid_body::{
                RigidBody, RigidBodyConstructionInfo, is_pos_zero_vec3, same_affine_bits,
                same_mat3_bits, same_quat_bits,
            },
        },
    },
    consts::{self, BT_TO_UU, TICK_TIME, UU_TO_BT},
    sim::{
        ArenaEvent, Ball, BallState, BoostPad, CarHitBallEvent, CarHitWorldEvent, CarLandedEvent,
        UserInfoType, arena::ArenaEventList, car::CarTickConfig, quantize,
    },
};

const MAX_BROADPHASE_CELLS: usize = 1 << 20;

struct StateEditGuard<'a, T, F: FnMut(&mut T)> {
    target: &'a mut T,
    sync: F,
}

impl<T, F: FnMut(&mut T)> Drop for StateEditGuard<'_, T, F> {
    fn drop(&mut self) {
        (self.sync)(self.target);
    }
}

struct ArenaBuffersGuard<'a> {
    arena: &'a mut Arena,
    buffers: &'a mut ArenaStepBuffers,
}

impl<'a> ArenaBuffersGuard<'a> {
    fn swap_in(arena: &'a mut Arena, buffers: &'a mut ArenaStepBuffers) -> Self {
        arena.bullet_world.swap_solver(&mut buffers.solver);
        swap(&mut arena.contact_tracker, &mut buffers.contact_tracker);
        Self { arena, buffers }
    }
}

impl Drop for ArenaBuffersGuard<'_> {
    fn drop(&mut self) {
        self.arena
            .bullet_world
            .swap_solver(&mut self.buffers.solver);
        swap(
            &mut self.arena.contact_tracker,
            &mut self.buffers.contact_tracker,
        );
        self.buffers.reset();
    }
}

/// A full Rocket League game: ball, cars, boost pads/tiles, and physics.
pub struct Arena {
    pub(crate) bullet_world: DiscreteDynamicsWorld,
    pub(super) config: ArenaConfig,

    pub(crate) ball: Ball,
    pub(crate) cars: Vec<Car>,
    pub(crate) tick_count: u64,
    pub(crate) boost_pad_grid: Option<BoostPadGrid>,
    pub(crate) contact_tracker: ArenaContactTracker,
    pub(crate) events: ArenaEventList,
    pub(super) ball_only: bool,
    pub(crate) ball_quantized_clean: bool,

    pub rng: Rng,
}

impl Clone for Arena {
    fn clone(&self) -> Self {
        Self {
            bullet_world: self.bullet_world.clone(),
            config: self.config.clone(),
            ball: self.ball,
            cars: self.cars.clone(),
            tick_count: self.tick_count,
            boost_pad_grid: self.boost_pad_grid.clone(),
            contact_tracker: self.contact_tracker.clone(),
            events: self.events.clone(),
            ball_only: self.ball_only,
            ball_quantized_clean: self.ball_quantized_clean,
            rng: self.rng.clone(),
        }
    }
}

impl Arena {
    /// Creates a Soccar-defaults arena for `game_mode` (see [`ArenaConfig::new`]).
    #[must_use]
    pub fn new(game_mode: GameMode) -> Self {
        Self::new_with_config(ArenaConfig::new(game_mode))
    }

    /// Creates an arena from a full [`ArenaConfig`] (mutators, pads, RNG, ...).
    pub fn new_with_config(config: ArenaConfig) -> Self {
        Self::try_new_with_config(config)
            .unwrap_or_else(|error| panic!("could not create arena: {error}"))
    }

    /// Creates an arena from a full [`ArenaConfig`] and reports setup errors.
    pub fn try_new_with_config(config: ArenaConfig) -> IoResult<Self> {
        Self::validate_config(&config)?;
        Self::ensure_collision_meshes_available(config.game_mode)?;
        Ok(Self::build(config))
    }

    fn ensure_collision_meshes_available(game_mode: GameMode) -> IoResult<()> {
        if game_mode == GameMode::TheVoid {
            return Ok(());
        }

        if !crate::is_initialized() {
            return Err(IoError::new(
                ErrorKind::NotFound,
                format!(
                    "RocketSim collision meshes are not initialized - call init(..) first (requested {game_mode:?})"
                ),
            ));
        }

        let collision_shapes = ARENA_COLLISION_SHAPES
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(loaded) = collision_shapes.as_ref() else {
            return Err(IoError::new(
                ErrorKind::NotFound,
                format!(
                    "RocketSim collision meshes are not initialized - call init(..) first (requested {game_mode:?})"
                ),
            ));
        };
        match loaded.get(&game_mode) {
            Some(meshes) if !meshes.is_empty() => Ok(()),
            _ => Err(IoError::new(
                ErrorKind::NotFound,
                format!("no arena collision meshes are loaded for {game_mode:?}"),
            )),
        }
    }

    fn validate_config(config: &ArenaConfig) -> IoResult<()> {
        let invalid = |message: String| Err(IoError::new(ErrorKind::InvalidInput, message));

        let min_pos = config.min_pos;
        let max_pos = config.max_pos;
        if !min_pos.is_finite() || !max_pos.is_finite() {
            return invalid(format!(
                "arena bounds must be finite (min {min_pos:?}, max {max_pos:?})"
            ));
        }
        if !min_pos.cmplt(max_pos).all() {
            return invalid(format!(
                "arena min_pos {min_pos:?} must be below max_pos {max_pos:?} on every axis"
            ));
        }

        let range = max_pos - min_pos;
        let cell_size_uu = match config.mem_weight_mode {
            ArenaMemWeightMode::Light => range.max_element(),
            ArenaMemWeightMode::Balanced => config.max_aabb_len * 3.0,
            ArenaMemWeightMode::Heavy => config.max_aabb_len,
        };
        if !cell_size_uu.is_finite() || cell_size_uu <= 0.0 {
            return invalid(format!(
                "arena broadphase cell size must be finite and positive (got {cell_size_uu})"
            ));
        }

        let cells = (range / cell_size_uu).ceil();
        if !cells.is_finite() {
            return invalid("arena broadphase cell count is not finite".to_string());
        }
        let total_cells =
            f64::from(cells.x.max(1.0)) * f64::from(cells.y.max(1.0)) * f64::from(cells.z.max(1.0));
        if !total_cells.is_finite() || total_cells > MAX_BROADPHASE_CELLS as f64 {
            return invalid(format!(
                "arena broadphase would allocate {total_cells} cells; the limit is {MAX_BROADPHASE_CELLS}"
            ));
        }

        let mutators = &config.mutators;
        if !mutators.gravity.is_finite() {
            return invalid(format!(
                "arena gravity must be finite (got {:?})",
                mutators.gravity
            ));
        }
        if !(mutators.car_mass.is_finite() && mutators.car_mass > 0.0) {
            return invalid(format!(
                "car mass must be finite and positive (got {})",
                mutators.car_mass
            ));
        }
        if !(mutators.ball_mass.is_finite() && mutators.ball_mass > 0.0) {
            return invalid(format!(
                "ball mass must be finite and positive (got {})",
                mutators.ball_mass
            ));
        }
        if !(mutators.ball_radius.is_finite() && mutators.ball_radius > 0.0) {
            return invalid(format!(
                "ball radius must be finite and positive (got {})",
                mutators.ball_radius
            ));
        }

        let uses_boost_pads = config.game_mode != GameMode::TheVoid;
        if uses_boost_pads && let Some(custom_boost_pads) = &config.custom_boost_pads {
            if custom_boost_pads.is_empty() {
                return invalid("a custom boost pad layout must not be empty".to_string());
            }
            if let Some((index, pad)) = custom_boost_pads
                .iter()
                .enumerate()
                .find(|(_, pad)| !pad.pos.is_finite())
            {
                return invalid(format!(
                    "custom boost pad {index} has a non-finite position: {:?}",
                    pad.pos
                ));
            }
        }

        Ok(())
    }

    fn build(config: ArenaConfig) -> Self {
        let (cell_size, initial_handle_size) = match config.mem_weight_mode {
            ArenaMemWeightMode::Light => ((config.max_pos - config.min_pos).max_element(), 1),
            ArenaMemWeightMode::Balanced => (config.max_aabb_len * 3.0, 1),
            ArenaMemWeightMode::Heavy => (config.max_aabb_len, 8),
        };

        let broadphase = GridBroadphase::new(
            config.min_pos * UU_TO_BT,
            config.max_pos * UU_TO_BT,
            cell_size * UU_TO_BT,
            initial_handle_size,
        );

        let mut bullet_world =
            DiscreteDynamicsWorld::new(broadphase, config.mutators.gravity * UU_TO_BT);

        if config.game_mode != GameMode::TheVoid {
            Self::setup_arena_collision_shapes(&mut bullet_world, config.game_mode);
        }

        if config.mem_weight_mode == ArenaMemWeightMode::Light {
            bullet_world.finalize_static_broadphase();
        }

        let ball = Ball::new(
            &mut bullet_world,
            &config.mutators,
            config.no_ball_rot,
            config.ball_rotation,
        );

        let boost_pad_grid = if config.game_mode != GameMode::TheVoid {
            Some(config.custom_boost_pads.as_ref().map_or_else(
                || BoostPadGrid::new_default(config.game_mode, &config.mutators),
                |custom_boost_pads| BoostPadGrid::new(custom_boost_pads, &config.mutators),
            ))
        } else {
            None
        };

        let rng = config.rng_seed.map_or_else(Rng::new, Rng::with_seed);

        Self {
            rng,
            config,
            ball,
            boost_pad_grid,
            tick_count: 0,
            cars: Vec::with_capacity(6),
            bullet_world,

            contact_tracker: ArenaContactTracker::new(),
            events: ArenaEventList::new(),
            ball_only: true,
            ball_quantized_clean: false,
        }
    }

    /// Borrow the current Arena configuration, including active mutators.
    #[must_use]
    pub const fn get_config(&self) -> &ArenaConfig {
        &self.config
    }

    fn add_static_collision_shape(
        bullet_world: &mut DiscreteDynamicsWorld,
        shape: CollisionShapes,
        pos_bt: Vec3A,
    ) -> usize {
        let mut rb_info = RigidBodyConstructionInfo::new(0.0, shape);
        rb_info.restitution = consts::arena::BASE_COEFS.restitution;
        rb_info.friction = consts::arena::BASE_COEFS.friction;
        rb_info.start_world_trans.translation = pos_bt;

        let shape_rb = RigidBody::new(rb_info);
        bullet_world.add_rigid_body_default(shape_rb)
    }

    fn setup_arena_collision_shapes(bullet_world: &mut DiscreteDynamicsWorld, game_mode: GameMode) {
        debug_assert!(game_mode != GameMode::TheVoid);

        let collision_shapes = ARENA_COLLISION_SHAPES.read().unwrap();
        let collision_meshes = &collision_shapes
            .as_ref()
            .expect("Arena collision shapes are uninitialized - please call init(..) first.")
            [&game_mode];
        assert!(
            !collision_meshes.is_empty(),
            "No arena meshes found for the game mode {game_mode:?}"
        );

        for mesh in collision_meshes {
            Self::add_static_collision_shape(
                bullet_world,
                CollisionShapes::TriangleMesh(mesh.shape.clone()),
                mesh.translation,
            );
        }

        drop(collision_shapes);

        let arena_aabb = consts::arena::get_aabb(game_mode);

        let mut add_plane = |pos_uu, axis_normal| {
            let (plane_shape, pos_bt) = arena_plane(game_mode, pos_uu, axis_normal);

            Self::add_static_collision_shape(
                bullet_world,
                CollisionShapes::StaticPlane(plane_shape),
                pos_bt,
            );
        };

        add_plane(Vec3A::new(0.0, 0.0, arena_aabb.min.z), Vec3A::Z);

        add_plane(Vec3A::new(0.0, 0.0, arena_aabb.max.z), Vec3A::NEG_Z);

        add_plane(
            Vec3A::new(arena_aabb.min.x, 0.0, arena_aabb.max.z / 2.0),
            Vec3A::X,
        );
        add_plane(
            Vec3A::new(arena_aabb.max.x, 0.0, arena_aabb.max.z / 2.0),
            Vec3A::NEG_X,
        );

        if game_mode == GameMode::Soccar {
            for (plane, origin) in soccar_goal_floors() {
                Self::add_static_collision_shape(
                    bullet_world,
                    CollisionShapes::StaticPlane(plane),
                    origin,
                );
            }
        }
    }

    /// Returns `true` if the ball is fully inside a Soccar goal. Always `false` for `TheVoid`.
    #[must_use]
    pub fn is_ball_scored(&self) -> bool {
        let ball_pos = self.bullet_world.bodies()[self.ball.rigid_body_idx]
            .get_world_trans()
            .translation
            * BT_TO_UU;

        match self.config.game_mode {
            GameMode::Soccar => {
                ball_pos.y.abs()
                    > self.config.mutators.goal_base_threshold_y + self.config.mutators.ball_radius
            }
            GameMode::TheVoid => false,
        }
    }

    /// Teleports cars to kickoff spawns and resets ball and boost pads.
    pub fn reset_to_random_kickoff(&mut self, rng_seed: Option<u64>) {
        let kickoff_locs = consts::car::spawn::get_kickoff_spawn_locations(self.config.game_mode);
        let respawn_locs = consts::car::spawn::get_respawn_locations(self.config.game_mode);

        let mut kickoff_order_perm = ArrayVec::<usize, 5>::new();
        kickoff_order_perm.extend(0..kickoff_locs.len());
        let mut seeded_rng = rng_seed.map(Rng::with_seed);
        if let Some(rng) = seeded_rng.as_mut() {
            rng.shuffle(&mut kickoff_order_perm);
        } else {
            self.rng.shuffle(&mut kickoff_order_perm);
        }

        let mut num_blue_cars = 0;
        let mut num_orange_cars = 0;

        for car in &mut self.cars {
            if car.team == Team::Blue {
                num_blue_cars += 1;
            } else {
                num_orange_cars += 1;
            }
        }

        let mut num_cars_at_respawn_pos = ArrayVec::<usize, 4>::new();
        num_cars_at_respawn_pos.extend(repeat_n(0, 4));

        let kickoff_pos_amount = num_blue_cars.max(num_orange_cars);
        for i in 0..kickoff_pos_amount {
            let spawn_pos = if i < kickoff_locs.len() {
                kickoff_locs[kickoff_order_perm[i]]
            } else {
                const CAR_SPAWN_EXTRA_OFFSET_Y: f32 = 250.0;

                let respawn_pos_idx = (i - kickoff_locs.len()) % respawn_locs.len();
                let mut pos = respawn_locs[respawn_pos_idx];
                pos.y += CAR_SPAWN_EXTRA_OFFSET_Y * num_cars_at_respawn_pos[respawn_pos_idx] as f32;
                num_cars_at_respawn_pos[respawn_pos_idx] += 1;

                pos
            };

            let mut spawn_state = CarState::from(CarCore::grounded(
                PhysState {
                    pos: Vec3A::new(spawn_pos.x, spawn_pos.y, consts::car::spawn::REST_Z),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::ZERO,
                    ang_vel: Vec3A::ZERO,
                },
                self.config.mutators.car_spawn_boost_amount,
            ));
            spawn_state.cache.is_on_ground = true;

            for cur_team in Team::ALL {
                let is_blue = cur_team == Team::Blue;

                let mut team_car_count = 0;
                let mut car_idx = None;

                for car in &self.cars {
                    if car.team == cur_team {
                        team_car_count += 1;

                        if team_car_count == i + 1 {
                            car_idx = Some(car.idx);
                            break;
                        }
                    }
                }

                if let Some(car_idx) = car_idx {
                    spawn_state.phys.rot_mat = Mat3A::from_euler(
                        EulerRot::ZYX,
                        if is_blue {
                            spawn_pos.yaw_ang
                        } else {
                            spawn_state.phys.pos *= Vec3A::new(-1.0, -1.0, 1.0);
                            spawn_pos.yaw_ang + if is_blue { 0.0 } else { PI }
                        },
                        0.0,
                        0.0,
                    );

                    let car = &mut self.cars[car_idx];
                    let rb = &mut self.bullet_world.bodies_mut()[car.rigid_body_idx];
                    car.set_state(rb, &spawn_state);

                    car.bullet_vehicle.reset_transient_contacts();
                    car.sticky_gate_prev = false;
                }
            }
        }

        self.set_ball_state(BallState::DEFAULT);

        if let Some(boost_pad_grid) = self.boost_pad_grid.as_mut() {
            boost_pad_grid.reset();
        }
    }

    /// Spawns a car at a team respawn pad and returns its index.
    pub fn add_car(&mut self, team: Team, config: CarBodyConfig) -> usize {
        let idx = self.cars.len();

        let mut car = Car::new(
            idx,
            team,
            &mut self.bullet_world,
            &self.config.mutators,
            config,
        );
        car.respawn(
            &mut self.bullet_world.bodies_mut()[car.rigid_body_idx],
            &mut self.rng,
            self.config.game_mode,
            self.config.mutators.car_spawn_boost_amount,
        );

        self.bullet_world.bodies_mut()[car.rigid_body_idx].user_pointer = idx;
        self.cars.push(car);
        self.ball_only = false;
        idx
    }

    /// Removes `car_idx`, shifts later car indices down by one, and clears last-step events.
    pub fn remove_car(&mut self, car_idx: usize) {
        let body_idx = self.cars[car_idx].rigid_body_idx;
        self.bullet_world.remove_rigid_body(body_idx);
        self.cars.remove(car_idx);

        if self.ball.rigid_body_idx > body_idx {
            self.ball.rigid_body_idx -= 1;
        }
        for (idx, car) in self.cars.iter_mut().enumerate() {
            car.info.idx = idx;
            if car.rigid_body_idx > body_idx {
                car.rigid_body_idx -= 1;
            }
            self.bullet_world.bodies_mut()[car.rigid_body_idx].user_pointer = idx;
            car.bullet_vehicle.remove_body(body_idx);
            if let Some(victim) = &mut car.state.bump_cooldown_victim {
                if *victim == car_idx {
                    car.state.bump_cooldown_victim = None;
                    car.state.bump_cooldown_timer = 0.0;
                } else if *victim > car_idx {
                    *victim -= 1;
                }
            }
            if let Some(demoer) = car.state.cache.demoer_idx {
                if demoer == car_idx {
                    car.state.cache.demoer_idx = None;
                    car.state.cache.demo_tick = u64::MAX;
                } else if demoer > car_idx {
                    car.state.cache.demoer_idx = Some(demoer - 1);
                }
            }
        }

        if self.cars.iter().any(|car| {
            car.state
                .wheels_with_contact()
                .iter()
                .flatten()
                .any(|hit| hit.user_info == UserInfoType::Car)
        }) {
            self.bullet_world.refresh_aabbs();
            for car in &mut self.cars {
                if car
                    .state
                    .wheels_with_contact()
                    .iter()
                    .flatten()
                    .any(|hit| hit.user_info == UserInfoType::Car)
                {
                    car.refresh_contact_state(&self.bullet_world);
                }
            }
        }
        if let Some(grid) = &mut self.boost_pad_grid {
            grid.remove_car(
                car_idx,
                &self.cars,
                self.config.mutators.car_max_boost_amount,
            );
        }
        self.contact_tracker.clear_records();
        self.events.clear();
        self.ball_only = self.cars.is_empty();
    }

    /// Removes all cars and their physics bodies, clearing last-step events.
    pub fn remove_cars(&mut self) {
        if let Some(first_car) = self.cars.first() {
            let body_count = first_car.rigid_body_idx;
            debug_assert_eq!(
                self.bullet_world.bodies().len(),
                body_count + self.cars.len()
            );
            self.bullet_world.truncate_rigid_bodies(body_count);
            self.cars.clear();
        }
        if let Some(grid) = &mut self.boost_pad_grid {
            grid.remove_cars();
        }
        self.contact_tracker.clear_records();
        self.events.clear();
        self.ball_only = true;
    }

    /// Advances the game one tick (`1/120` s) and returns that tick's events.
    pub fn step_tick(&mut self) -> &[ArenaEvent] {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        {
            if has_fma() {
                // SAFETY: The cached runtime check reported FMA support.
                unsafe { self.step_tick_exact_fma() };
            } else {
                self.step_tick_exact_fallback();
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        {
            self.step_tick_impl::<true, true, false>();
        }
        self.get_last_step_events()
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[target_feature(enable = "fma")]
    fn step_tick_exact_fma(&mut self) {
        self.step_tick_impl::<true, true, true>();
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[cold]
    #[inline(never)]
    fn step_tick_exact_fallback(&mut self) {
        self.step_tick_impl::<true, true, false>();
    }

    /// Fast search stepper for finite-difference gradient probes (unquantized, no events).
    pub fn step_tick_probe(&mut self) {
        self.step_tick_impl::<false, false, false>();
    }

    /// Rolls a ball-only arena forward by `steps` bit-exact ticks from `start` into `out`.
    pub fn step_ball_only_fast(
        &mut self,
        start: BallState,
        steps: usize,
        out: &mut Vec<BallState>,
    ) {
        assert!(
            self.ball_only,
            "step_ball_only_fast requires a ball-only arena (no cars and no Dropshot tiles)"
        );
        out.clear();
        out.reserve(steps);
        self.clear_persistent_manifolds();
        self.set_ball_state(start);
        self.events.clear();

        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        {
            if has_fma() {
                // SAFETY: The cached runtime check reported FMA support.
                unsafe { self.step_ball_only_fast_loop_fma(steps, out) };
            } else {
                self.step_ball_only_fast_loop_fallback(steps, out);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        {
            self.step_ball_only_fast_loop::<false>(steps, out);
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[target_feature(enable = "fma")]
    fn step_ball_only_fast_loop_fma(&mut self, steps: usize, out: &mut Vec<BallState>) {
        self.step_ball_only_fast_loop::<true>(steps, out);
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[cold]
    #[inline(never)]
    fn step_ball_only_fast_loop_fallback(&mut self, steps: usize, out: &mut Vec<BallState>) {
        self.step_ball_only_fast_loop::<false>(steps, out);
    }

    #[inline(always)]
    fn step_ball_only_fast_loop<const INLINE_FMA: bool>(
        &mut self,
        steps: usize,
        out: &mut Vec<BallState>,
    ) {
        for step in 0..steps {
            if self.ball_quantized_clean && self.mode_allows_ball_clean() {
                let ball_rb = &self.bullet_world.bodies()[self.ball.rigid_body_idx];
                if ball_rb.activation_state() == ActivationState::Sleeping
                    && is_pos_zero_vec3(ball_rb.lin_vel)
                    && is_pos_zero_vec3(ball_rb.ang_vel)
                {
                    let remaining = steps - step;
                    for _ in 0..remaining {
                        self.ball.state.tick_count_since_kickoff += 1;
                        self.tick_count += 1;
                        out.push(self.ball.state);
                    }
                    break;
                }
            }
            self.step_tick_impl::<true, false, INLINE_FMA>();
            out.push(self.ball.state);
        }
    }

    #[inline]
    fn mode_allows_ball_clean(&self) -> bool {
        self.config.game_mode == GameMode::Soccar
    }

    #[inline(always)]
    fn step_tick_impl<const QUANTIZE: bool, const EMIT_EVENTS: bool, const INLINE_FMA: bool>(
        &mut self,
    ) {
        self.events.clear();

        self.bullet_world.clear_accum_forces();

        let mode_allows_ball_clean = self.mode_allows_ball_clean();
        let (ball_tick_start_vel, ball_clean_pose) = {
            use consts::ball;

            if !self.ball_only {
                if QUANTIZE {
                    let pad_grid = self.boost_pad_grid.as_ref();
                    for (car_idx, car) in self.cars.iter_mut().enumerate() {
                        car.prepare_tick_start(&mut self.bullet_world, |pos| {
                            pad_grid.and_then(|grid| grid.snapped_end_position(car_idx, pos))
                        });
                    }
                } else {
                    for car in &mut self.cars {
                        car.prepare_tick_start_probe(&mut self.bullet_world);
                    }
                }
            }

            let ball_rb = &mut self.bullet_world.bodies_mut()[self.ball.rigid_body_idx];
            let is_sleeping_stationary = mode_allows_ball_clean
                && ball_rb.activation_state() == ActivationState::Sleeping
                && is_pos_zero_vec3(ball_rb.lin_vel)
                && is_pos_zero_vec3(ball_rb.ang_vel);

            let tick_start_vel = if self.ball_quantized_clean && is_sleeping_stationary {
                self.ball.state.phys.vel = Vec3A::ZERO;
                self.ball.state.phys.ang_vel = Vec3A::ZERO;
                Vec3A::ZERO
            } else if QUANTIZE {
                let before = is_sleeping_stationary.then(|| {
                    (
                        *ball_rb.get_world_trans(),
                        ball_rb.get_world_rot(),
                        ball_rb.inv_inertia_tensor_world,
                        ball_rb.inertia_basis(),
                        ball_rb.collision_flags,
                        ball_rb.rotation_source_is_cached(),
                    )
                });

                ball_rb.limit_vels(
                    self.config.mutators.ball_max_speed * UU_TO_BT,
                    ball::MAX_ANG_SPEED,
                );
                ball_rb.update_inertia_tensor();
                let tick_start_vel = quantize::quantize(ball_rb);

                self.ball.state.phys.vel = ball_rb.lin_vel * BT_TO_UU;
                self.ball.state.phys.ang_vel = ball_rb.ang_vel;

                ball_rb.limit_vels(
                    self.config.mutators.ball_max_speed * UU_TO_BT,
                    ball::MAX_ANG_SPEED,
                );

                self.ball_quantized_clean = before.is_some_and(
                    |(trans, quat, inv_inertia, inertia_basis, flags, rot_valid)| {
                        same_affine_bits(&trans, ball_rb.get_world_trans())
                            && same_quat_bits(quat, ball_rb.get_world_rot())
                            && same_mat3_bits(&inv_inertia, &ball_rb.inv_inertia_tensor_world)
                            && same_mat3_bits(&inertia_basis, &ball_rb.inertia_basis())
                            && flags == ball_rb.collision_flags
                            && rot_valid == ball_rb.rotation_source_is_cached()
                            && is_pos_zero_vec3(ball_rb.lin_vel)
                            && is_pos_zero_vec3(ball_rb.ang_vel)
                            && is_pos_zero_vec3(tick_start_vel)
                    },
                );

                tick_start_vel
            } else {
                self.ball_quantized_clean = false;
                ball_rb.limit_vels(
                    self.config.mutators.ball_max_speed * UU_TO_BT,
                    ball::MAX_ANG_SPEED,
                );
                ball_rb.update_inertia_tensor();
                let tick_start_vel = ball_rb.lin_vel * BT_TO_UU;
                self.ball.state.phys.vel = tick_start_vel;
                self.ball.state.phys.ang_vel = ball_rb.ang_vel;
                tick_start_vel
            };

            let ball_drag_pre_applied = true;
            if ball_rb.activation_state() != ActivationState::Sleeping {
                ball_rb.apply_damping(TICK_TIME);
            }
            let clean_pose = self.ball_quantized_clean.then(|| {
                (
                    *ball_rb.get_world_trans(),
                    ball_rb.get_world_rot(),
                    ball_rb.rotation_source_is_cached(),
                )
            });
            self.bullet_world
                .set_ball_drag_pre_applied(ball_drag_pre_applied);

            (tick_start_vel, clean_pose)
        };

        if !self.ball_only {
            for car in &mut self.cars {
                car.apply_flip_zdamp_prepass(&mut self.bullet_world, self.config.mutators.car_mass);
            }

            let car_config = CarTickConfig::new(&self.config.mutators);
            for car_idx in 0..self.cars.len() {
                let was_on_ground = self.cars[car_idx].state.cache.is_on_ground;
                #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
                if QUANTIZE && INLINE_FMA {
                    // SAFETY: `INLINE_FMA` is set only by `#[target_feature(enable = "fma")]` callers.
                    unsafe {
                        self.cars[car_idx].pre_tick_update_fma(
                            &mut self.bullet_world,
                            &mut self.rng,
                            self.config.game_mode,
                            &car_config,
                        );
                    }
                } else if QUANTIZE {
                    self.cars[car_idx].pre_tick_update(
                        &mut self.bullet_world,
                        &mut self.rng,
                        self.config.game_mode,
                        &car_config,
                    );
                } else {
                    self.cars[car_idx].pre_tick_update_probe(
                        &mut self.bullet_world,
                        &mut self.rng,
                        self.config.game_mode,
                        &car_config,
                    );
                }
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
                if QUANTIZE {
                    self.cars[car_idx].pre_tick_update(
                        &mut self.bullet_world,
                        &mut self.rng,
                        self.config.game_mode,
                        &car_config,
                    );
                } else {
                    self.cars[car_idx].pre_tick_update_probe(
                        &mut self.bullet_world,
                        &mut self.rng,
                        self.config.game_mode,
                        &car_config,
                    );
                }
                if EMIT_EVENTS && !was_on_ground && self.cars[car_idx].state.cache.is_on_ground {
                    self.events.push(ArenaEvent::CarLanded(CarLandedEvent {
                        car_idx,
                        wheels: self.cars[car_idx].state.cache.wheels_with_contact,
                    }));
                }
            }
        }

        self.ball
            .pre_tick_update(&self.bullet_world.bodies()[self.ball.rigid_body_idx]);

        let ball_only = self.ball_only;
        self.contact_tracker.set_ball_only(ball_only);
        self.bullet_world.set_ball_only(ball_only);

        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if QUANTIZE && INLINE_FMA {
            // SAFETY: `INLINE_FMA` is set only by `#[target_feature(enable = "fma")]` callers.
            unsafe {
                self.bullet_world
                    .step_simulation_exact_fma(TICK_TIME, &mut self.contact_tracker);
            }
        } else if QUANTIZE {
            self.bullet_world
                .step_simulation(TICK_TIME, &mut self.contact_tracker);
        } else {
            self.bullet_world
                .step_simulation_probe(TICK_TIME, &mut self.contact_tracker);
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        if QUANTIZE {
            self.bullet_world
                .step_simulation(TICK_TIME, &mut self.contact_tracker);
        } else {
            self.bullet_world
                .step_simulation_probe(TICK_TIME, &mut self.contact_tracker);
        }

        if ball_only {
            if EMIT_EVENTS {
                let contact_count = self.contact_tracker.num_ball_world_records();
                for idx in 0..contact_count {
                    let contact = *self.contact_tracker.get_ball_world_record(idx);
                    self.on_ball_world_collision_parts::<EMIT_EVENTS>(
                        contact.contact_point,
                        contact.contact_normal,
                    );
                }
            } else if self.contact_tracker.num_ball_world_records() != 0 {
                self.ball_quantized_clean = false;
            }
        } else {
            let contact_count = self.contact_tracker.num_records();
            for idx in 0..contact_count {
                let contact = *self.contact_tracker.get_record(idx);

                let bodies = self.bullet_world.bodies();
                let rb_a = &bodies[contact.rb_idx_a];
                let rb_b = &bodies[contact.rb_idx_b];
                let user_idx_a = rb_a.user_idx;
                let user_idx_b = rb_b.user_idx;
                let user_pointer_a = rb_a.user_pointer;
                let user_pointer_b = rb_b.user_pointer;

                match user_idx_a {
                    UserInfoType::Car => match user_idx_b {
                        UserInfoType::Ball => {
                            self.on_car_ball_collision::<EMIT_EVENTS>(
                                user_pointer_a,
                                &contact.geometry,
                                contact.is_swap,
                                ball_tick_start_vel,
                            );
                        }
                        UserInfoType::Car => {
                            self.on_car_car_collision::<EMIT_EVENTS>(
                                user_pointer_a,
                                user_pointer_b,
                                &contact.geometry,
                            );
                        }
                        _ => self.on_car_world_collision::<EMIT_EVENTS>(
                            user_pointer_a,
                            &contact.geometry,
                        ),
                    },
                    UserInfoType::Ball if user_idx_b == UserInfoType::None => {
                        self.on_ball_world_collision::<EMIT_EVENTS>(&contact.geometry);
                    }
                    _ => {}
                }
            }

            self.update_world_contact_normal();
        }

        self.contact_tracker.clear_records();

        if !self.ball_only {
            for car in &mut self.cars {
                let rb = &mut self.bullet_world.bodies_mut()[car.rigid_body_idx];
                car.finish_physics_tick(rb);
            }

            if self.config.mutators.boost_pads_enabled
                && let Some(grid) = self.boost_pad_grid.as_mut()
            {
                let any_touching =
                    grid.update_membership(&self.cars, self.config.mutators.car_max_boost_amount);

                if any_touching {
                    for car_idx in 0..self.cars.len() {
                        let collected = {
                            let car = &mut self.cars[car_idx];
                            grid.maybe_give_car_boost(
                                &mut car.state,
                                &self.config.mutators,
                                self.tick_count,
                                car_idx,
                            )
                        };

                        if let Some(boost_pad_idx) = collected {
                            if EMIT_EVENTS {
                                self.events.push(CarPickupBoost(CarPickupBoostEvent {
                                    car_idx,
                                    boost_pad_idx,
                                }));
                            }
                            grid.refresh_winner(
                                boost_pad_idx,
                                &self.cars,
                                self.config.mutators.car_max_boost_amount,
                            );
                        }
                    }
                }
            }
        }

        let ball_rb = &mut self.bullet_world.bodies_mut()[self.ball.rigid_body_idx];
        self.ball.finish_physics_tick(ball_rb);

        if let Some((trans, quat, rot_valid)) = ball_clean_pose
            && (ball_rb.activation_state() != ActivationState::Sleeping
                || !is_pos_zero_vec3(ball_rb.lin_vel)
                || !is_pos_zero_vec3(ball_rb.ang_vel)
                || !same_affine_bits(&trans, ball_rb.get_world_trans())
                || !same_quat_bits(quat, ball_rb.get_world_rot())
                || rot_valid != ball_rb.rotation_source_is_cached())
        {
            self.ball_quantized_clean = false;
        }

        self.tick_count += 1;
    }

    /// Advances the game one tick with reusable caller-owned buffers.
    pub fn step_tick_with_buffers(&mut self, buffers: &mut ArenaStepBuffers) -> &[ArenaEvent] {
        let guard = ArenaBuffersGuard::swap_in(self, buffers);
        let _ = guard.arena.step_tick();
        drop(guard);
        self.get_last_step_events()
    }

    /// Ticks simulated so far (starts at 0, increments per [`Arena::step_tick`]).
    #[inline]
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// The game mode this arena was built with.
    #[inline]
    pub const fn game_mode(&self) -> GameMode {
        self.config.game_mode
    }

    /// Current mutators (physics/rules). Initially set by `ArenaConfig`.
    #[inline]
    pub const fn mutator_config(&self) -> &MutatorConfig {
        &self.config.mutators
    }

    /// Sets ball motion, activation state, and game-mode state.
    pub fn set_ball_state(&mut self, ball_state: BallState) {
        self.ball_quantized_clean = false;
        self.ball.set_state(
            &mut self.bullet_world.bodies_mut()[self.ball.rigid_body_idx],
            ball_state,
        );
    }

    /// Stops the ball and puts it to sleep while keeping its deactivation timer.
    pub fn sleep_ball(&mut self) {
        self.ball_quantized_clean = false;
        let ball = &mut self.ball;
        let rb = &mut self.bullet_world.bodies_mut()[ball.rigid_body_idx];

        ball.state.phys.vel = Vec3A::ZERO;
        ball.state.phys.ang_vel = Vec3A::ZERO;
        rb.set_lin_vel(Vec3A::ZERO);
        rb.set_ang_vel(Vec3A::ZERO);
        rb.clear_accum_vels();

        rb.restore_activation_state(ActivationState::Sleeping);
        ball.state.activation_state = ActivationState::Sleeping;
        ball.state.deactivation_time = rb.deactivation_time;
    }

    /// Activates the ball and clears its deactivation timer.
    pub fn wake_ball(&mut self) {
        self.ball_quantized_clean = false;
        self.ball.state.wake();
        self.bullet_world.bodies_mut()[self.ball.rigid_body_idx].force_activate();
    }

    /// Edits ball state in place and synchronizes its physics body.
    pub fn edit_ball_state(&mut self, edit: impl FnOnce(&mut BallState)) {
        self.ball_quantized_clean = false;
        let rb = &mut self.bullet_world.bodies_mut()[self.ball.rigid_body_idx];
        let guard = StateEditGuard {
            target: &mut self.ball,
            sync: |ball: &mut Ball| ball.sync_state_to_body(rb),
        };
        edit(&mut guard.target.state);
    }

    /// Drops cached persistent collision contact manifolds.
    pub fn clear_persistent_manifolds(&mut self) {
        self.bullet_world.clear_persistent_manifolds();
    }

    /// Current ball state (updated after every [`Arena::step_tick`]).
    pub const fn get_ball_state(&self) -> &BallState {
        &self.ball.state
    }

    /// Count cached contact manifolds for reuse diagnostics.
    #[inline]
    #[must_use]
    pub fn num_persistent_manifolds(&self) -> usize {
        self.bullet_world.num_persistent_manifolds()
    }

    /// All current cars in add order.
    #[inline]
    pub const fn cars(&self) -> &Vec<Car> {
        &self.cars
    }

    /// Number of cars currently in the arena.
    #[inline]
    pub const fn num_cars(&self) -> usize {
        self.cars.len()
    }

    /// Immutable car info (team, hitbox preset). Panics if `car_idx` is OOB.
    pub fn get_car_info(&self, car_idx: usize) -> &CarInfo {
        &self.cars[car_idx].info
    }

    /// Current car state (updated after every [`Arena::step_tick`]).
    pub fn get_car_state(&self, car_idx: usize) -> &CarState {
        self.cars[car_idx].get_state()
    }

    /// Last controls set for a car (equals applied controls after the tick).
    pub fn get_car_controls(&self, car_idx: usize) -> &CarControls {
        &self.cars[car_idx].state.controls
    }

    /// Re-syncs the sticky wheel-contact gate after externally moving a car.
    pub fn refresh_car_sticky_gate(&mut self, car_idx: usize) {
        self.cars[car_idx].refresh_sticky_gate(&self.bullet_world);
    }

    /// Seeds the prior world-wheel contact normals for the next step.
    pub fn seed_car_world_wheel_normals(&mut self, car_idx: usize, normals: [Option<Vec3A>; 4]) {
        self.cars[car_idx].seed_world_wheel_normals(normals);
    }

    /// Refreshes wheel contacts and sticky gate at the current pose without stepping.
    pub fn refresh_car_contacts(&mut self, car_idx: usize) {
        let car = &mut self.cars[car_idx];
        self.bullet_world.refresh_aabbs();
        car.refresh_contacts(&self.bullet_world);
    }

    /// Recomputes exported wheel contacts and grounding while preserving suspension history.
    pub fn refresh_car_contact_state(&mut self, car_idx: usize) {
        let car = &mut self.cars[car_idx];
        self.bullet_world.refresh_aabbs();
        car.refresh_contact_state(&self.bullet_world);
    }

    /// Seeds a car's prior extra ball-hit tick to the current arena tick.
    pub fn seed_car_previous_extra_hit(&mut self, car_idx: usize) {
        let state = &mut self.cars[car_idx].state;
        state.last_extra_hit_tick = Some(self.tick_count);
        state.cache.previous_extra_hit = Some(self.tick_count);
    }

    /// Seeds public car state and synchronizes its body without resetting wheel contacts.
    pub fn seed_car_state(&mut self, car_idx: usize, state: CarState) {
        let car = &mut self.cars[car_idx];

        car.set_state(
            &mut self.bullet_world.bodies_mut()[car.rigid_body_idx],
            &state,
        );
    }

    /// Edits public car state in place and synchronizes its body.
    pub fn edit_car_state(&mut self, car_idx: usize, edit: impl FnOnce(&mut CarState)) {
        let car = &mut self.cars[car_idx];
        let rb = &mut self.bullet_world.bodies_mut()[car.rigid_body_idx];
        let guard = StateEditGuard {
            target: car,
            sync: |car: &mut Car| car.sync_state_to_body(rb),
        };
        edit(&mut guard.target.state);
    }

    /// Clears a car's stored and Bullet transient wheel contacts.
    pub fn reset_car_transient_contacts(&mut self, car_idx: usize) {
        self.cars[car_idx].reset_transient_contacts();
    }

    /// Sets car boost clamped to `0..100`, leaving all other state unchanged.
    pub fn set_car_boost(&mut self, car_idx: usize, boost: f32) {
        self.cars[car_idx].state.boost = boost.clamp(0.0, consts::car::boost::MAX);
    }

    /// Sets the inputs applied on the next [`Arena::step_tick`].
    pub fn set_car_controls(&mut self, car_idx: usize, controls: CarControls) {
        self.cars[car_idx].state.controls = controls;
    }

    /// Returns pad cooldown and ordered touching car indices.
    #[must_use]
    pub fn get_boost_pad_state(&self, idx: usize) -> BoostPadState {
        let grid = self.boost_pad_grid.as_ref().unwrap();
        let cooldown = grid
            .gave_boost_tick_count(idx)
            .map_or(0.0, |gave_boost_tick| {
                let max_cooldown = grid.max_cooldown(idx);
                let time_since = ((self.tick_count() as i64 - gave_boost_tick) as f32) * TICK_TIME;
                (max_cooldown - time_since).max(0.0)
            });

        BoostPadState {
            cooldown,
            touching_car_idxs: grid.touching_car_idxs(idx).to_vec(),
        }
    }

    /// Restores pad cooldown and ordered car membership (`cooldown <= 0` reactivates).
    pub fn set_boost_pad_state(&mut self, idx: usize, state: BoostPadState) {
        let car_count = self.cars.len();
        let tick_count = self.tick_count;
        self.boost_pad_grid
            .as_mut()
            .unwrap()
            .set_pad_state(idx, &state, car_count, tick_count);
    }

    /// Clears retained per-car boost-pad sweep samples in place.
    #[inline]
    pub fn reset_boost_pad_car_samples(&mut self) {
        if let Some(grid) = self.boost_pad_grid.as_mut() {
            grid.clear_car_samples();
        }
    }

    /// Updates a pad's cooldown and clears its touching cars without allocating.
    #[inline]
    pub fn set_boost_pad_cooldown_fast(&mut self, idx: usize, cooldown: f32) {
        let tick_count = self.tick_count;
        self.boost_pad_grid
            .as_mut()
            .unwrap()
            .set_pad_cooldown_fast(idx, cooldown, tick_count);
    }

    /// Static pad layout (`pos`, `is_big`). Order is RLBot/RLGym (Y, then X).
    #[must_use]
    pub fn get_boost_pad_config(&self, idx: usize) -> &BoostPadConfig {
        self.boost_pads()[idx].config()
    }

    pub(crate) fn boost_pads(&self) -> &[BoostPad] {
        self.boost_pad_grid.as_ref().unwrap().pads()
    }

    /// Number of boost pads (`34` in Soccar, `0` in `TheVoid`).
    #[must_use]
    pub fn num_boost_pads(&self) -> usize {
        self.boost_pad_grid
            .as_ref()
            .map_or(0, BoostPadGrid::num_pads)
    }

    /// Copy the public arena state for replay or inspection.
    #[must_use]
    pub fn get_arena_state(&self) -> ArenaState {
        let cars = self
            .cars
            .iter()
            .map(|c| (c.info, c.state))
            .collect::<Vec<_>>();
        let ball = *self.get_ball_state();

        let boost_pads = (0..self.num_boost_pads())
            .map(|i| (*self.get_boost_pad_config(i), self.get_boost_pad_state(i)))
            .collect();

        ArenaState {
            game_mode: self.config.game_mode,
            tick_count: self.tick_count,
            cars,
            ball,
            boost_pads,
        }
    }

    /// Events from the last [`Arena::step_tick`].
    #[must_use]
    pub fn get_last_step_events(&self) -> &[ArenaEvent] {
        self.events.events()
    }
}

impl Arena {
    fn on_ball_world_collision<const EMIT_EVENTS: bool>(&mut self, geometry: &ContactGeometry) {
        self.on_ball_world_collision_parts::<EMIT_EVENTS>(
            geometry.pos_world_on_b,
            geometry.normal_world_on_b,
        );
    }

    fn on_ball_world_collision_parts<const EMIT_EVENTS: bool>(
        &mut self,
        contact_point: Vec3A,
        contact_normal: Vec3A,
    ) {
        self.ball_quantized_clean = false;

        if EMIT_EVENTS {
            let contact_point = contact_point * BT_TO_UU;
            self.events.push(BallHitWorld(BallHitWorldEvent {
                contact_point,
                contact_normal,
            }));
        }
    }

    fn on_car_ball_collision<const EMIT_EVENTS: bool>(
        &mut self,
        car_idx: usize,
        geometry: &ContactGeometry,
        ball_is_body_a: bool,
        ball_tick_start_vel: Vec3A,
    ) {
        self.ball_quantized_clean = false;
        let ball_rb = &mut self.bullet_world.bodies_mut()[self.ball.rigid_body_idx];
        let ball_lin_vel_before = ball_rb.lin_vel;
        self.ball.on_hit(
            &mut self.cars[car_idx],
            &self.config.mutators,
            self.tick_count,
            ball_rb,
            ball_tick_start_vel,
        );

        if EMIT_EVENTS {
            let contact_point = if ball_is_body_a {
                geometry.pos_world_on_a
            } else {
                geometry.pos_world_on_b
            } * BT_TO_UU;

            let extra_hit_vel = (ball_rb.lin_vel - ball_lin_vel_before) * BT_TO_UU;
            self.events.push(ArenaEvent::CarHitBall(CarHitBallEvent {
                car_idx,
                contact_point,
                extra_hit_vel,
            }));
        }
    }

    fn on_car_world_collision<const EMIT_EVENTS: bool>(
        &mut self,
        car_idx: usize,
        geometry: &ContactGeometry,
    ) {
        if EMIT_EVENTS {
            self.events.push(ArenaEvent::CarHitWorld(CarHitWorldEvent {
                car_idx,
                contact_point: geometry.pos_world_on_b * BT_TO_UU,
                contact_normal: geometry.normal_world_on_b,
            }));
        }
        self.cars[car_idx].state.cache.world_contact_normal = Some(geometry.normal_world_on_b);
    }
}
