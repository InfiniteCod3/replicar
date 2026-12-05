use fastrand::Rng;

use super::{Arena, ContactTrackerSnapshot};
use crate::{
    ArenaEvent, BoostPadGridSnapshot, Car, GameMode, MutatorConfig, TileStates,
    bullet::dynamics::{
        discrete_dynamics_world::DiscreteWorldSnapshot, rigid_body::same_vec3_bits,
    },
    sim::Ball,
};

#[derive(Clone)]
struct SnapshotRng(Rng);

impl Default for SnapshotRng {
    fn default() -> Self {
        Self(Rng::with_seed(0))
    }
}

/// Reusable, allocation-free snapshot of an [`Arena`]'s mutable simulation state.
///
/// Captures everything needed to rewind an arena to an exact prior tick without
/// cloning static collision meshes or static boost-pad geometry. Reusing one
/// `ArenaSnapshot` across repeated [`Arena::save_snapshot`] and
/// [`Arena::restore_snapshot`] calls performs zero heap allocations once
/// internal `Vec` capacities stabilize.
#[derive(Default, Clone)]
pub struct ArenaSnapshot {
    game_mode: Option<GameMode>,
    mutators: Option<MutatorConfig>,
    tick_count: u64,
    ball: Option<Ball>,
    ball_only: bool,
    ball_quantized_clean: bool,
    cars: Vec<Car>,
    world: DiscreteWorldSnapshot,
    has_boost_pad_grid: bool,
    boost_pad_grid: BoostPadGridSnapshot,
    tile_states: Option<TileStates>,
    contact_tracker: ContactTrackerSnapshot,
    events: Vec<ArenaEvent>,
    rng: SnapshotRng,
}

impl ArenaSnapshot {
    /// Create an empty snapshot buffer to be populated by [`Arena::save_snapshot`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Arena {
    /// Save all mutable simulation state into `dst`, reusing its existing heap allocations.
    ///
    /// Restoring via [`Arena::restore_snapshot`] reproduces the exact continuation
    /// of [`Arena::clone`] bit-for-bit without copying static collision geometry
    /// or static boost-pad layouts.
    pub fn save_snapshot(&self, dst: &mut ArenaSnapshot) {
        dst.game_mode = Some(self.config.game_mode);
        dst.mutators = Some(self.config.mutators);
        dst.tick_count = self.tick_count;
        dst.ball = Some(self.ball);
        dst.ball_only = self.ball_only;
        dst.ball_quantized_clean = self.ball_quantized_clean;

        dst.cars.clear();
        dst.cars.extend_from_slice(&self.cars);

        self.bullet_world.save_snapshot(&mut dst.world);

        if let Some(grid) = self.boost_pad_grid.as_ref() {
            dst.has_boost_pad_grid = true;
            grid.save_snapshot(&mut dst.boost_pad_grid);
        } else {
            dst.has_boost_pad_grid = false;
        }

        dst.tile_states = self.tile_states;
        self.contact_tracker.save_snapshot(&mut dst.contact_tracker);
        self.events.copy_to(&mut dst.events);
        dst.rng.0 = self.rng.clone();
    }

    /// Restore all mutable simulation state in place from `src`, reusing existing capacities.
    ///
    /// Keeps any attached visualizer (`self.vis`) unchanged. Both arenas must
    /// share the same static boost-pad layout (positions and sizes are not
    /// checked beyond pad count), and static bodies are assumed unmodified
    /// between [`Arena::save_snapshot`] and `restore_snapshot`.
    ///
    /// # Panics
    ///
    /// Panics if `src` has not been populated by [`Arena::save_snapshot`], or if
    /// `self` has a different game mode, ball radius, car count, car hitbox layout,
    /// boost-pad count, Dropshot tile presence, or dynamic rigid-body layout.
    pub fn restore_snapshot(&mut self, src: &ArenaSnapshot) {
        let game_mode = src
            .game_mode
            .expect("cannot restore from an uninitialized ArenaSnapshot");
        let mutators = src
            .mutators
            .expect("cannot restore from an uninitialized ArenaSnapshot");
        let ball = src
            .ball
            .expect("cannot restore from an uninitialized ArenaSnapshot");

        assert_eq!(
            self.config.game_mode, game_mode,
            "snapshot restore game mode mismatch (arena is {:?}, snapshot is {:?})",
            self.config.game_mode, game_mode
        );
        assert_eq!(
            self.config.mutators.ball_radius.to_bits(),
            mutators.ball_radius.to_bits(),
            "snapshot restore ball radius mismatch (arena has {}, snapshot has {})",
            self.config.mutators.ball_radius,
            mutators.ball_radius
        );
        assert_eq!(
            self.cars.len(),
            src.cars.len(),
            "snapshot restore car count mismatch (arena has {}, snapshot has {})",
            self.cars.len(),
            src.cars.len()
        );
        for (idx, (dst_car, src_car)) in self.cars.iter().zip(&src.cars).enumerate() {
            assert!(
                same_vec3_bits(
                    dst_car.info.config.hitbox_size(),
                    src_car.info.config.hitbox_size()
                ) && same_vec3_bits(
                    dst_car.info.config.hitbox_pos_offset(),
                    src_car.info.config.hitbox_pos_offset()
                ),
                "snapshot restore car {idx} hitbox geometry mismatch"
            );
        }
        assert_eq!(
            self.boost_pad_grid.is_some(),
            src.has_boost_pad_grid,
            "snapshot restore boost pad grid presence mismatch"
        );
        if let Some(grid) = self.boost_pad_grid.as_ref() {
            grid.assert_snapshot_compatible(&src.boost_pad_grid);
        }
        assert_eq!(
            self.tile_states.is_some(),
            src.tile_states.is_some(),
            "snapshot restore tile state presence mismatch"
        );

        self.bullet_world.restore_snapshot(&src.world);

        if let Some(grid) = self.boost_pad_grid.as_mut() {
            grid.restore_snapshot(&src.boost_pad_grid);
        }

        self.cars.copy_from_slice(&src.cars);
        self.ball = ball;
        self.tick_count = src.tick_count;
        self.ball_only = src.ball_only;
        self.config.mutators = mutators;
        self.ball_quantized_clean = src.ball_quantized_clean;

        let tiles_changed = self.tile_states != src.tile_states;
        self.tile_states = src.tile_states;
        if tiles_changed && self.tile_states.is_some() {
            self.update_tile_states();
        }

        self.contact_tracker.restore_snapshot(&src.contact_tracker);
        self.events.copy_from(&src.events);
        self.rng = src.rng.0.clone();
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use glam::{Mat3A, Vec3A};

    use super::*;
    use crate::{
        ActivationState, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadState, CarBodyConfig,
        CarControls, CarCore, CarState, PhysState, RaycastHitInfo, Team,
        bullet::dynamics::rigid_body::same_mat3_bits,
    };

    fn try_init_soccar_meshes() -> bool {
        if !crate::is_initialized() {
            for candidate in [
                "collision_meshes",
                "../../collision_meshes",
                r"C:\stainless2\collision_meshes",
            ] {
                let path = Path::new(candidate);
                if path.is_dir() && crate::init(path, true).is_ok() {
                    break;
                }
            }
        }
        crate::loaded_mesh_modes().contains(&GameMode::Soccar)
    }

    fn assert_vec3_bits_eq(a: Vec3A, b: Vec3A, label: &str) {
        assert!(
            same_vec3_bits(a, b),
            "{label} mismatch: got {a:?} ({:#010x}, {:#010x}, {:#010x}), expected {b:?} ({:#010x}, {:#010x}, {:#010x})",
            a.x.to_bits(),
            a.y.to_bits(),
            a.z.to_bits(),
            b.x.to_bits(),
            b.y.to_bits(),
            b.z.to_bits()
        );
    }

    fn assert_opt_vec3_bits_eq(a: Option<Vec3A>, b: Option<Vec3A>, label: &str) {
        match (a, b) {
            (Some(va), Some(vb)) => assert_vec3_bits_eq(va, vb, label),
            (None, None) => {}
            _ => panic!("{label} mismatch: got {a:?}, expected {b:?}"),
        }
    }

    fn assert_phys_bits_eq(a: &PhysState, b: &PhysState, label: &str) {
        assert_vec3_bits_eq(a.pos, b.pos, &format!("{label}.pos"));
        assert!(
            same_mat3_bits(&a.rot_mat, &b.rot_mat),
            "{label}.rot_mat mismatch: got {:?}, expected {:?}",
            a.rot_mat,
            b.rot_mat
        );
        assert_vec3_bits_eq(a.vel, b.vel, &format!("{label}.vel"));
        assert_vec3_bits_eq(a.ang_vel, b.ang_vel, &format!("{label}.ang_vel"));
    }

    fn assert_ball_bits_eq(a: &BallState, b: &BallState, label: &str) {
        assert_phys_bits_eq(&a.phys, &b.phys, label);
        assert_eq!(a.hs_info.y_target_dir, b.hs_info.y_target_dir);
        assert_eq!(
            a.hs_info.cur_target_speed.to_bits(),
            b.hs_info.cur_target_speed.to_bits()
        );
        assert_eq!(
            a.hs_info.time_since_hit.to_bits(),
            b.hs_info.time_since_hit.to_bits()
        );
        assert_eq!(a.ds_info.charge_level, b.ds_info.charge_level);
        assert_eq!(
            a.ds_info.accumulated_hit_force.to_bits(),
            b.ds_info.accumulated_hit_force.to_bits()
        );
        assert_eq!(a.ds_info.y_target_dir, b.ds_info.y_target_dir);
        assert_eq!(a.ds_info.last_damage_tick, b.ds_info.last_damage_tick);
        assert_eq!(a.tick_count_since_kickoff, b.tick_count_since_kickoff);
        assert_eq!(a.activation_state, b.activation_state);
        assert_eq!(a.deactivation_time.to_bits(), b.deactivation_time.to_bits());
    }

    fn assert_controls_bits_eq(a: &CarControls, b: &CarControls, label: &str) {
        assert_eq!(
            a.throttle.to_bits(),
            b.throttle.to_bits(),
            "{label}.throttle"
        );
        assert_eq!(a.steer.to_bits(), b.steer.to_bits(), "{label}.steer");
        assert_eq!(a.pitch.to_bits(), b.pitch.to_bits(), "{label}.pitch");
        assert_eq!(a.yaw.to_bits(), b.yaw.to_bits(), "{label}.yaw");
        assert_eq!(a.roll.to_bits(), b.roll.to_bits(), "{label}.roll");
        assert_eq!(a.jump, b.jump, "{label}.jump");
        assert_eq!(a.boost, b.boost, "{label}.boost");
        assert_eq!(a.handbrake, b.handbrake, "{label}.handbrake");
    }

    fn assert_hit_bits_eq(a: Option<RaycastHitInfo>, b: Option<RaycastHitInfo>, label: &str) {
        match (a, b) {
            (Some(ha), Some(hb)) => {
                assert_vec3_bits_eq(ha.hit_point, hb.hit_point, &format!("{label}.hit_point"));
                assert_vec3_bits_eq(ha.hit_normal, hb.hit_normal, &format!("{label}.hit_normal"));
                assert_eq!(ha.hit_fraction.to_bits(), hb.hit_fraction.to_bits());
                assert_eq!(ha.user_info, hb.user_info);
            }
            (None, None) => {}
            _ => panic!("{label} mismatch: got {a:?}, expected {b:?}"),
        }
    }

    fn assert_car_bits_eq(a: &CarState, b: &CarState, label: &str) {
        assert_phys_bits_eq(&a.phys, &b.phys, label);
        assert_controls_bits_eq(&a.controls, &b.controls, &format!("{label}.controls"));
        assert_eq!(a.has_jumped, b.has_jumped);
        assert_eq!(a.has_double_jumped, b.has_double_jumped);
        assert_eq!(a.has_flipped, b.has_flipped);
        assert_vec3_bits_eq(a.flip_rel_torque, b.flip_rel_torque, label);
        assert_eq!(a.jump_ticks, b.jump_ticks);
        assert_eq!(a.flip_time.to_bits(), b.flip_time.to_bits());
        assert_eq!(a.is_flipping, b.is_flipping);
        assert_eq!(a.is_jumping, b.is_jumping);
        assert_eq!(a.jump_hold_broken, b.jump_hold_broken);
        assert_eq!(a.air_time.to_bits(), b.air_time.to_bits());
        assert_eq!(
            a.air_time_since_jump.to_bits(),
            b.air_time_since_jump.to_bits()
        );
        assert_eq!(a.boost.to_bits(), b.boost.to_bits());
        assert_eq!(a.handbrake_val.to_bits(), b.handbrake_val.to_bits());
        assert_eq!(a.is_supersonic, b.is_supersonic);
        assert_eq!(
            a.supersonic_grace_timer.to_bits(),
            b.supersonic_grace_timer.to_bits()
        );
        assert_eq!(
            a.time_since_boosted.to_bits(),
            b.time_since_boosted.to_bits()
        );
        assert_eq!(a.boosting_time.to_bits(), b.boosting_time.to_bits());
        assert_eq!(a.is_boosting, b.is_boosting);
        assert_eq!(a.is_auto_flipping, b.is_auto_flipping);
        assert_eq!(a.auto_flip_timer.to_bits(), b.auto_flip_timer.to_bits());
        assert_eq!(
            a.auto_flip_torque_scale.to_bits(),
            b.auto_flip_torque_scale.to_bits()
        );
        assert_eq!(
            a.bump_cooldown_timer.to_bits(),
            b.bump_cooldown_timer.to_bits()
        );
        assert_eq!(a.bump_cooldown_victim, b.bump_cooldown_victim);
        assert_eq!(a.last_extra_hit_tick, b.last_extra_hit_tick);
        assert_eq!(a.is_demoed, b.is_demoed);
        assert_eq!(
            a.demo_respawn_timer.to_bits(),
            b.demo_respawn_timer.to_bits()
        );
        assert_eq!(a.cache.is_on_ground, b.cache.is_on_ground);
        for (w_idx, (wa, wb)) in a
            .cache
            .wheels_with_contact
            .iter()
            .zip(&b.cache.wheels_with_contact)
            .enumerate()
        {
            assert_hit_bits_eq(*wa, *wb, &format!("{label}.wheel[{w_idx}]"));
        }
        assert_opt_vec3_bits_eq(
            a.cache.world_contact_normal,
            b.cache.world_contact_normal,
            &format!("{label}.world_contact_normal"),
        );
        assert_opt_vec3_bits_eq(
            a.cache.world_contact_normal_last,
            b.cache.world_contact_normal_last,
            &format!("{label}.world_contact_normal_last"),
        );
        assert!(same_mat3_bits(
            &a.cache.tick_start_basis,
            &b.cache.tick_start_basis
        ));
        assert_controls_bits_eq(
            &a.cache.prev_controls,
            &b.cache.prev_controls,
            &format!("{label}.prev_controls"),
        );
        assert_eq!(a.cache.world_wheels_prev, b.cache.world_wheels_prev);
        assert_eq!(a.cache.demo_tick, b.cache.demo_tick);
        assert_eq!(a.cache.demoer_idx, b.cache.demoer_idx);
        assert_eq!(
            a.cache.boost_amount.to_bits(),
            b.cache.boost_amount.to_bits()
        );
        assert_vec3_bits_eq(a.cache.tick_start_pos, b.cache.tick_start_pos, label);
        assert_vec3_bits_eq(a.cache.tick_start_vel, b.cache.tick_start_vel, label);
        assert_eq!(
            a.cache.jump_elapsed.to_bits(),
            b.cache.jump_elapsed.to_bits()
        );
        assert_eq!(
            a.cache.jump_inactive.to_bits(),
            b.cache.jump_inactive.to_bits()
        );
        assert_eq!(a.cache.jump_blocked, b.cache.jump_blocked);
        assert_eq!(a.cache.jump_cached_ground, b.cache.jump_cached_ground);
        assert_eq!(a.cache.previous_extra_hit, b.cache.previous_extra_hit);
    }

    fn assert_pad_bits_eq(a: &BoostPadState, b: &BoostPadState, idx: usize) {
        assert_eq!(
            a.cooldown.to_bits(),
            b.cooldown.to_bits(),
            "boost pad {idx} cooldown mismatch"
        );
        assert_eq!(
            a.touching_car_idxs, b.touching_car_idxs,
            "boost pad {idx} touching_car_idxs mismatch"
        );
    }

    fn assert_arenas_match_bit_exact(a: &Arena, b: &Arena, step: usize) {
        assert_eq!(a.tick_count(), b.tick_count(), "tick_count at step {step}");
        assert_ball_bits_eq(
            a.get_ball_state(),
            b.get_ball_state(),
            &format!("ball@step{step}"),
        );
        assert_eq!(a.num_cars(), b.num_cars());
        for c in 0..a.num_cars() {
            assert_car_bits_eq(
                a.get_car_state(c),
                b.get_car_state(c),
                &format!("car{c}@step{step}"),
            );
            assert_eq!(
                a.cars()[c].sticky_gate_prev,
                b.cars()[c].sticky_gate_prev,
                "car{c} sticky_gate_prev at step {step}"
            );
        }
        assert_eq!(a.num_boost_pads(), b.num_boost_pads());
        for p in 0..a.num_boost_pads() {
            assert_pad_bits_eq(&a.get_boost_pad_state(p), &b.get_boost_pad_state(p), p);
        }
        assert_eq!(
            a.get_last_step_events().len(),
            b.get_last_step_events().len(),
            "event count mismatch at step {step}"
        );
    }

    fn verify_soccar_snapshot_mode(mem_mode: ArenaMemWeightMode) {
        let config = ArenaConfig::new(GameMode::Soccar)
            .with_mem_weight_mode(mem_mode)
            .with_rng_seed(42);
        let mut arena = Arena::new_with_config(config);
        let c0 = arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let c1 = arena.add_car(Team::Orange, CarBodyConfig::DOMINUS);

        // Drive car 0 straight over a flat midfield boost pad.
        let pad_idx = (0..arena.num_boost_pads())
            .find(|&i| {
                let p = arena.get_boost_pad_config(i).pos;
                p.x.abs() < 2000.0 && p.y.abs() < 2000.0
            })
            .expect("Soccar has midfield boost pads");
        let pad_pos = arena.get_boost_pad_config(pad_idx).pos;
        arena.place_car(
            c0,
            CarCore::grounded(
                PhysState {
                    pos: Vec3A::new(pad_pos.x - 160.0, pad_pos.y, 17.01),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::new(1100.0, 0.0, 0.0),
                    ang_vel: Vec3A::ZERO,
                },
                20.0,
            ),
        );
        // Drive car 1 toward a tilted wall/floor contact and ball near center.
        arena.place_car(
            c1,
            CarCore::grounded(
                PhysState {
                    pos: Vec3A::new(-220.0, 0.0, 22.0),
                    rot_mat: Mat3A::from_rotation_y(0.18),
                    vel: Vec3A::new(1400.0, 20.0, -80.0),
                    ang_vel: Vec3A::new(0.2, 0.4, -0.1),
                },
                60.0,
            ),
        );
        arena.set_ball_state(BallState {
            phys: PhysState {
                pos: Vec3A::new(0.0, 0.0, 92.75),
                rot_mat: Mat3A::IDENTITY,
                vel: Vec3A::ZERO,
                ang_vel: Vec3A::ZERO,
            },
            activation_state: ActivationState::Sleeping,
            ..BallState::DEFAULT
        });

        let mut snap = ArenaSnapshot::default();
        // Warm up snapshot once before overwriting to exercise in-place reuse.
        arena.save_snapshot(&mut snap);

        for t in 0..10 {
            arena.set_car_controls(c0, CarControls::default().with_throttle(1.0));
            arena.set_car_controls(
                c1,
                CarControls::default()
                    .with_throttle(1.0)
                    .with_boost(t < 6)
                    .with_steer(0.1),
            );
            arena.step_tick();
        }

        arena.save_snapshot(&mut snap);
        let mut cloned = arena.clone();

        // Diverge heavily: collisions, pad cooldown edits, sample resets, jumps, flips.
        for t in 0..20 {
            arena.set_car_controls(
                c0,
                CarControls::default()
                    .with_throttle(-1.0)
                    .with_steer(-0.8)
                    .with_jump(t == 2 || t == 7)
                    .with_pitch(-1.0)
                    .with_boost(true),
            );
            arena.set_car_controls(
                c1,
                CarControls::default()
                    .with_throttle(1.0)
                    .with_steer(0.9)
                    .with_handbrake(true)
                    .with_boost(true),
            );
            arena.step_tick();
        }
        arena.set_boost_pad_cooldown_fast(pad_idx, 3.5);
        arena.reset_boost_pad_car_samples();
        arena.wake_ball();
        arena.step_tick();

        arena.restore_snapshot(&snap);
        assert_arenas_match_bit_exact(&arena, &cloned, 0);

        for step in 1..=30 {
            let ctrl0 = CarControls::default()
                .with_throttle(1.0)
                .with_steer(if step % 9 < 4 { 0.35 } else { -0.25 })
                .with_boost(step % 3 == 0);
            let ctrl1 = CarControls::default()
                .with_throttle(1.0)
                .with_steer(-0.2)
                .with_jump(step == 18)
                .with_boost(step < 15);
            arena.set_car_controls(c0, ctrl0);
            arena.set_car_controls(c1, ctrl1);
            cloned.set_car_controls(c0, ctrl0);
            cloned.set_car_controls(c1, ctrl1);
            arena.step_tick();
            cloned.step_tick();
            assert_arenas_match_bit_exact(&arena, &cloned, step);
        }
    }

    #[test]
    fn snapshot_restore_matches_clone_bit_exact() {
        // Always test a 2-car + ball collision scenario in TheVoid (no external meshes needed).
        let config = ArenaConfig::new(GameMode::TheVoid).with_rng_seed(7);
        let mut arena = Arena::new_with_config(config);
        let c0 = arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let c1 = arena.add_car(Team::Orange, CarBodyConfig::DOMINUS);

        arena.place_car(
            c0,
            CarCore::aerial(PhysState {
                pos: Vec3A::new(-180.0, 0.0, 500.0),
                rot_mat: Mat3A::IDENTITY,
                vel: Vec3A::new(1400.0, 50.0, 120.0),
                ang_vel: Vec3A::new(0.4, -0.7, 0.9),
            })
            .with_boost(80.0),
        );
        arena.place_car(
            c1,
            CarCore::aerial(PhysState {
                pos: Vec3A::new(180.0, 10.0, 500.0),
                rot_mat: Mat3A::from_rotation_z(std::f32::consts::PI),
                vel: Vec3A::new(-1300.0, -40.0, 100.0),
                ang_vel: Vec3A::new(-0.3, 0.5, -0.6),
            })
            .with_boost(70.0),
        );
        arena.set_ball_state(BallState {
            phys: PhysState {
                pos: Vec3A::new(0.0, 0.0, 500.0),
                rot_mat: Mat3A::IDENTITY,
                vel: Vec3A::new(20.0, -10.0, 80.0),
                ang_vel: Vec3A::new(1.1, -0.8, 1.5),
            },
            ..BallState::DEFAULT
        });

        for _ in 0..8 {
            arena.set_car_controls(c0, CarControls::default().with_boost(true).with_pitch(0.3));
            arena.set_car_controls(c1, CarControls::default().with_boost(true).with_yaw(-0.4));
            arena.step_tick();
        }

        let mut snap = ArenaSnapshot::new();
        arena.save_snapshot(&mut snap);
        let mut cloned = arena.clone();

        // Divergent steps (including flip & car/ball collision).
        for t in 0..15 {
            arena.set_car_controls(
                c0,
                CarControls::default()
                    .with_pitch(-1.0)
                    .with_roll(0.6)
                    .with_jump(t == 1),
            );
            arena.set_car_controls(c1, CarControls::default().with_boost(false).with_yaw(1.0));
            arena.step_tick();
        }

        arena.restore_snapshot(&snap);
        assert_arenas_match_bit_exact(&arena, &cloned, 0);

        for step in 1..=30 {
            let ctrl0 = CarControls::default()
                .with_boost(step % 2 == 0)
                .with_pitch(0.25)
                .with_yaw(-0.15)
                .with_roll(0.5);
            let ctrl1 = CarControls::default()
                .with_boost(step % 3 != 0)
                .with_pitch(-0.35)
                .with_yaw(0.4);
            arena.set_car_controls(c0, ctrl0);
            arena.set_car_controls(c1, ctrl1);
            cloned.set_car_controls(c0, ctrl0);
            cloned.set_car_controls(c1, ctrl1);
            arena.step_tick();
            cloned.step_tick();
            assert_arenas_match_bit_exact(&arena, &cloned, step);
        }

        // Also verify full Soccar (single-cell Light + multi-cell Balanced) when meshes exist.
        if try_init_soccar_meshes() {
            verify_soccar_snapshot_mode(ArenaMemWeightMode::Light);
            verify_soccar_snapshot_mode(ArenaMemWeightMode::Balanced);
        }
    }

    #[test]
    fn step_tick_probe_tracks_step_tick_closely() {
        let mut arena_ref =
            Arena::new_with_config(ArenaConfig::new(GameMode::TheVoid).with_rng_seed(1));
        let c0 = arena_ref.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let c1 = arena_ref.add_car(Team::Orange, CarBodyConfig::DOMINUS);
        arena_ref.place_car(
            c0,
            CarCore::aerial(PhysState {
                pos: Vec3A::new(0.0, -400.0, 500.0),
                rot_mat: Mat3A::IDENTITY,
                vel: Vec3A::new(600.0, 200.0, 100.0),
                ang_vel: Vec3A::new(0.5, -1.0, 0.8),
            })
            .with_boost(100.0),
        );
        arena_ref.place_car(
            c1,
            CarCore::aerial(PhysState {
                pos: Vec3A::new(300.0, 400.0, 600.0),
                rot_mat: Mat3A::from_rotation_z(0.6),
                vel: Vec3A::new(-400.0, 500.0, -100.0),
                ang_vel: Vec3A::new(-0.4, 0.9, -0.5),
            })
            .with_boost(50.0),
        );
        arena_ref.set_ball_state(BallState {
            phys: PhysState {
                pos: Vec3A::new(0.0, 0.0, 400.0),
                rot_mat: Mat3A::IDENTITY,
                vel: Vec3A::new(800.0, -600.0, 300.0),
                ang_vel: Vec3A::new(2.0, 1.5, -1.0),
            },
            ..BallState::DEFAULT
        });

        let mut arena_probe = arena_ref.clone();
        for tick in 0..15 {
            let ctrl0 = CarControls::default()
                .with_throttle(1.0)
                .with_boost(true)
                .with_pitch(0.4)
                .with_yaw(-0.3)
                .with_roll(0.2);
            let ctrl1 = CarControls::default()
                .with_throttle(0.75)
                .with_boost(tick < 8)
                .with_pitch(-0.5)
                .with_yaw(0.25);
            arena_ref.set_car_controls(c0, ctrl0);
            arena_ref.set_car_controls(c1, ctrl1);
            arena_probe.set_car_controls(c0, ctrl0);
            arena_probe.set_car_controls(c1, ctrl1);
            arena_ref.step_tick();
            arena_probe.step_tick_probe();
        }

        let ball_err = arena_probe
            .get_ball_state()
            .pos
            .distance(arena_ref.get_ball_state().pos);
        assert!(
            ball_err < 0.5,
            "TheVoid ball probe drift {ball_err} >= 0.5 uu"
        );
        for c in [c0, c1] {
            let car_err = arena_probe
                .get_car_state(c)
                .pos
                .distance(arena_ref.get_car_state(c).pos);
            assert!(
                car_err < 0.5,
                "TheVoid car {c} probe drift {car_err} >= 0.5 uu"
            );
        }

        if try_init_soccar_meshes() {
            let mut s_ref =
                Arena::new_with_config(ArenaConfig::new(GameMode::Soccar).with_rng_seed(9));
            let sc0 = s_ref.add_car(Team::Blue, CarBodyConfig::OCTANE);
            s_ref.place_car(
                sc0,
                CarCore::grounded(
                    PhysState {
                        pos: Vec3A::new(0.0, -1500.0, 17.01),
                        rot_mat: Mat3A::IDENTITY,
                        vel: Vec3A::new(900.0, 0.0, 0.0),
                        ang_vel: Vec3A::ZERO,
                    },
                    80.0,
                ),
            );
            s_ref.refresh_car_contacts(sc0);
            s_ref.set_ball_state(BallState {
                phys: PhysState {
                    pos: Vec3A::new(-500.0, 500.0, 112.0),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::new(400.0, -300.0, -400.0),
                    ang_vel: Vec3A::new(1.2, -0.8, 2.0),
                },
                ..BallState::DEFAULT
            });

            let mut s_probe = s_ref.clone();
            for _ in 0..15 {
                let ctrl = CarControls::default()
                    .with_throttle(1.0)
                    .with_steer(0.2)
                    .with_boost(true);
                s_ref.set_car_controls(sc0, ctrl);
                s_probe.set_car_controls(sc0, ctrl);
                s_ref.step_tick();
                s_probe.step_tick_probe();
            }

            let ball_err = s_probe
                .get_ball_state()
                .pos
                .distance(s_ref.get_ball_state().pos);
            let car_err = s_probe
                .get_car_state(sc0)
                .pos
                .distance(s_ref.get_car_state(sc0).pos);
            assert!(
                ball_err < 0.5,
                "Soccar ball probe drift {ball_err} >= 0.5 uu"
            );
            assert!(car_err < 0.5, "Soccar car probe drift {car_err} >= 0.5 uu");
        }
    }

    #[test]
    fn step_ball_only_fast_matches_step_tick_bit_exact() {
        let mode = if try_init_soccar_meshes() {
            GameMode::Soccar
        } else {
            GameMode::TheVoid
        };
        let mut fast = Arena::new(mode);
        let mut exact = Arena::new(mode);

        let starts = [
            BallState {
                phys: PhysState {
                    pos: Vec3A::new(120.0, -340.0, 140.0),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::new(650.0, -420.0, -300.0),
                    ang_vel: Vec3A::new(1.5, -2.0, 0.7),
                },
                ..BallState::DEFAULT
            },
            BallState {
                phys: PhysState {
                    pos: Vec3A::new(0.0, -0.0, 92.75),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::splat(-0.0),
                    ang_vel: Vec3A::splat(-0.0),
                },
                activation_state: ActivationState::Sleeping,
                ..BallState::DEFAULT
            },
        ];

        let mut out = Vec::new();
        for (case_idx, start) in starts.into_iter().enumerate() {
            fast.step_ball_only_fast(start, 25, &mut out);
            exact.clear_persistent_manifolds();
            exact.set_ball_state(start);
            assert_eq!(out.len(), 25);
            for (step, got) in out.iter().enumerate() {
                exact.step_tick();
                assert_ball_bits_eq(
                    got,
                    exact.get_ball_state(),
                    &format!("case{case_idx}@step{step}"),
                );
            }
            assert_eq!(fast.tick_count(), exact.tick_count());
        }
    }

    #[test]
    #[should_panic(expected = "car count mismatch")]
    fn snapshot_restore_panics_on_car_count_mismatch() {
        let mut a = Arena::new(GameMode::TheVoid);
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let mut snap = ArenaSnapshot::new();
        a.save_snapshot(&mut snap);

        let mut b = Arena::new(GameMode::TheVoid);
        b.add_car(Team::Blue, CarBodyConfig::OCTANE);
        b.add_car(Team::Orange, CarBodyConfig::OCTANE);
        b.restore_snapshot(&snap);
    }
}
