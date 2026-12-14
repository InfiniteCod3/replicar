use fastrand::Rng;

use super::{Arena, ContactTrackerSnapshot};
use crate::{
    ArenaEvent, BoostPadGridSnapshot, Car, GameMode, MutatorConfig,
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

        self.contact_tracker.save_snapshot(&mut dst.contact_tracker);
        self.events.copy_to(&mut dst.events);
        dst.rng.0 = self.rng.clone();
    }

    /// Restore all mutable simulation state in place from `src`, reusing existing capacities.
    ///
    /// Both arenas must share the same static boost-pad layout (positions and sizes are not
    /// checked beyond pad count), and static bodies are assumed unmodified between
    /// [`Arena::save_snapshot`] and `restore_snapshot`.
    ///
    /// # Panics
    ///
    /// Panics if `src` has not been populated by [`Arena::save_snapshot`], or if
    /// `self` has a different game mode, ball radius, car count, car hitbox layout,
    /// boost-pad count, or dynamic rigid-body layout.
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

        self.contact_tracker.restore_snapshot(&src.contact_tracker);
        self.events.copy_from(&src.events);
        self.rng = src.rng.0.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ActivationState, ArenaConfig, ArenaMemWeightMode, BallState, CarBodyConfig, CarControls,
        CarCore, CarState, PhysState, RaycastHitInfo, Team,
    };
    use glam::{Mat3A, Vec3A};
    use std::path::Path;

    macro_rules! vb { {$v:expr} => { $v.to_array().map(f32::to_bits) }; }
    macro_rules! mk { {$m:expr} => { [vb!{$m.x_axis}, vb!{$m.y_axis}, vb!{$m.z_axis}] }; }
    macro_rules! pk { {$p:expr} => { [[vb!{$p.pos}, vb!{$p.vel}, vb!{$p.ang_vel}], mk!{$p.rot_mat}] }; }
    macro_rules! ck { {$c:expr} => { ([$c.throttle, $c.steer, $c.pitch, $c.yaw, $c.roll].map(f32::to_bits), [$c.jump, $c.boost, $c.handbrake]) }; }
    macro_rules! v { {$x:expr,$y:expr,$z:expr} => { Vec3A::new($x, $y, $z) }; }
    macro_rules! u { {$t:expr,$s:expr,$p:expr,$y:expr,$r:expr,$m:expr} => { { let m: u8 = $m; CarControls { throttle: $t, steer: $s, pitch: $p, yaw: $y, roll: $r, jump: m&1!=0, boost: m&2!=0, handbrake: m&4!=0 } } }; }
    macro_rules! ps { {$p:expr,$r:expr,$v:expr,$w:expr} => { PhysState { pos: $p, rot_mat: $r, vel: $v, ang_vel: $w } }; }
    macro_rules! bs { {$p:expr,$v:expr,$w:expr,$s:expr} => { BallState { phys: ps!{$p, Mat3A::IDENTITY, $v, $w}, activation_state: $s, ..BallState::DEFAULT } }; }
    macro_rules! sb { {$a:expr,$p:expr,$v:expr,$w:expr,$s:expr} => { $a.set_ball_state(bs!{$p,$v,$w,$s}); }; }
    macro_rules! put { {$a:expr,$t:expr,$o:expr,$b:expr,$r:expr,$p:expr,$v:expr,$w:expr} => { { let ar = $a; let (i, ph) = (ar.add_car($t, if $o { CarBodyConfig::OCTANE } else { CarBodyConfig::DOMINUS }), ps!{$p,$r,$v,$w}); let c = if $b < 0. { CarCore::grounded(ph, -$b) } else { CarCore::aerial(ph).with_boost($b) }; ar.seed_car_state(i, CarState::from(c)); ar.reset_car_transient_contacts(i); i } }; }
    macro_rules! s2 { {$a:expr,$n:expr,$t:ident,$u0:expr,$u1:expr} => { { let ar = $a; for $t in 0..$n { ar.set_car_controls(0, $u0); ar.set_car_controls(1, $u1); ar.step_tick(); } } }; }
    macro_rules! ar { {$soc:expr,$mw:expr,$s:expr} => { { let mut c = ArenaConfig::new([GameMode::TheVoid, GameMode::Soccar][usize::from($soc)]).with_rng_seed($s); let mw: usize = $mw; c.mem_weight_mode = [ArenaMemWeightMode::Light, ArenaMemWeightMode::Balanced][mw]; Arena::new_with_config(c) } }; }
    macro_rules! eqb { {$a:expr,$b:expr} => { { let (ba, bb) = ($a, $b); assert!(pk!{ba.phys} == pk!{bb.phys} && ba.tick_count_since_kickoff == bb.tick_count_since_kickoff && ba.activation_state == bb.activation_state && ba.deactivation_time.to_bits() == bb.deactivation_time.to_bits()); } }; }
    macro_rules! rest { {$a:expr,$s:expr,$cl:expr,$f:expr} => { { let (a, s, cl) = ($a, $s, $cl); a.restore_snapshot(s); eq_arenas(a, cl); for k in 1..=30 { let [u0, u1] = ($f)(k); for ar in [&mut *a, &mut *cl] { ar.set_car_controls(0, u0); ar.set_car_controls(1, u1); ar.step_tick(); } eq_arenas(a, cl); } } }; }

    fn meshes() -> bool {
        if !crate::is_initialized() {
            for p in [
                "collision_meshes",
                "../../collision_meshes",
                r"C:\stainless2\collision_meshes",
            ] {
                if Path::new(p).is_dir() && crate::init(p, true).is_ok() {
                    break;
                }
            }
        }
        crate::try_get_arena_collision_mesh_files(GameMode::Soccar).is_ok()
    }
    fn eq_arenas(a: &Arena, b: &Arena) {
        macro_rules! chk { {$($e:expr);+} => { $(assert!($e);)+ }; }
        chk! { a.tick_count() == b.tick_count() && a.num_cars() == b.num_cars() && a.num_boost_pads() == b.num_boost_pads() }
        eqb! { a.get_ball_state(), b.get_ball_state() }
        for c in 0..a.num_cars() {
            let (x, y) = (a.get_car_state(c), b.get_car_state(c));
            macro_rules! ev { {$($f:ident),+} => { $(assert_eq!(x.$f, y.$f);)+ }; }
            macro_rules! eb { {$($f:ident),+} => { $(assert_eq!(x.$f.to_bits(), y.$f.to_bits());)+ }; }
            macro_rules! cv { {$($f:ident),+} => { $(assert_eq!(x.cache.$f, y.cache.$f);)+ }; }
            macro_rules! cb { {$($f:ident),+} => { $(assert_eq!(x.cache.$f.to_bits(), y.cache.$f.to_bits());)+ }; }
            macro_rules! wk { {$w:expr} => { $w.map(|h: RaycastHitInfo| (vb!{h.hit_point}, vb!{h.hit_normal}, h.hit_fraction.to_bits(), h.user_info)) }; }
            chk! { pk!{x.phys} == pk!{y.phys} && ck!{x.controls} == ck!{y.controls} && vb!{x.flip_rel_torque} == vb!{y.flip_rel_torque} }
            ev! { has_jumped, has_double_jumped, has_flipped, jump_ticks, is_flipping, is_jumping, jump_hold_broken }
            ev! { is_supersonic, is_boosting, is_auto_flipping, bump_cooldown_victim, last_extra_hit_tick, is_demoed }
            eb! { flip_time, air_time, air_time_since_jump, boost, handbrake_val, supersonic_grace_timer }
            eb! { time_since_boosted, boosting_time, auto_flip_timer, auto_flip_torque_scale, bump_cooldown_timer, demo_respawn_timer }
            let (xc, yc) = (&x.cache, &y.cache);
            chk! { xc.wheels_with_contact.map(|w| wk!{w}) == yc.wheels_with_contact.map(|w| wk!{w}) }
            chk! { xc.world_contact_normal.map(|v| vb!{v}) == yc.world_contact_normal.map(|v| vb!{v}) }
            chk! { xc.world_contact_normal_last.map(|v| vb!{v}) == yc.world_contact_normal_last.map(|v| vb!{v}) }
            chk! { mk!{xc.tick_start_basis} == mk!{yc.tick_start_basis} && ck!{xc.prev_controls} == ck!{yc.prev_controls} }
            chk! { vb!{xc.tick_start_pos} == vb!{yc.tick_start_pos} && vb!{xc.tick_start_vel} == vb!{yc.tick_start_vel} }
            cv! { is_on_ground, world_wheels_prev, demo_tick, demoer_idx, jump_blocked, jump_cached_ground, previous_extra_hit }
            cb! { boost_amount, jump_elapsed, jump_inactive }
            chk! { a.cars()[c].sticky_gate_prev == b.cars()[c].sticky_gate_prev }
        }
        for p in 0..a.num_boost_pads() {
            let (pa, pb) = (a.get_boost_pad_state(p), b.get_boost_pad_state(p));
            chk! { pa.cooldown.to_bits() == pb.cooldown.to_bits() && pa.touching_car_idxs == pb.touching_car_idxs }
        }
        chk! { a.get_last_step_events().len() == b.get_last_step_events().len() }
    }
    fn near(a: &Arena, b: &Arena, n: usize) {
        assert!(a.get_ball_state().pos.distance(b.get_ball_state().pos) < 0.5);
        assert!((0..n).all(|c| a.get_car_state(c).pos.distance(b.get_car_state(c).pos) < 0.5));
    }

    #[test]
    fn snapshot_restore_matches_clone_bit_exact() {
        let (id, rz, mut snap) = (
            Mat3A::IDENTITY,
            Mat3A::from_rotation_z(std::f32::consts::PI),
            ArenaSnapshot::new(),
        );
        let mut a = ar! {false, 1, 7};
        put! { &mut a, Team::Blue, true, 80., id, v!{-180.,0.,500.}, v!{1400.,50.,120.}, v!{0.4,-0.7,0.9} };
        put! { &mut a, Team::Orange, false, 70., rz, v!{180.,10.,500.}, v!{-1300.,-40.,100.}, v!{-0.3,0.5,-0.6} };
        sb! { &mut a, v!{0.,0.,500.}, v!{20.,-10.,80.}, v!{1.1,-0.8,1.5}, ActivationState::Active }
        s2! { &mut a, 8, _t, u!{0.,0.,0.3,0.,0.,2}, u!{0.,0.,0.,-0.4,0.,2} }
        let mut cl = a.clone();
        a.save_snapshot(&mut snap);
        s2! { &mut a, 15, t, u!{0.,0.,-1.,0.,0.6,u8::from(t==1)}, u!{0.,0.,0.,1.,0.,0} }
        rest! { &mut a, &snap, &mut cl, |s| [u!{0.,0.,0.25,-0.15,0.5,2*u8::from(s%2==0)}, u!{0.,0.,-0.35,0.4,0.,2*u8::from(s%3!=0)}] }
        if !meshes() {
            return;
        }
        for mw in [0, 1] {
            let mut x = ar! {true, mw, 42};
            let pi = (0..x.num_boost_pads())
                .find(|&i| {
                    let p = x.get_boost_pad_config(i).pos;
                    p.x.abs() < 2000. && p.y.abs() < 2000.
                })
                .expect("pad");
            let pp = x.get_boost_pad_config(pi).pos;
            put! { &mut x, Team::Blue, true, -20., id, v!{pp.x-160.,pp.y,17.01}, v!{1100.,0.,0.}, Vec3A::ZERO };
            put! { &mut x, Team::Orange, false, -60., Mat3A::from_rotation_y(0.18), v!{-220.,0.,22.}, v!{1400.,20.,-80.}, v!{0.2,0.4,-0.1} };
            sb! { &mut x, v!{0.,0.,92.75}, Vec3A::ZERO, Vec3A::ZERO, ActivationState::Sleeping }
            let mut warm = ArenaSnapshot::default();
            x.save_snapshot(&mut warm);
            s2! { &mut x, 10, t, u!{1.,0.,0.,0.,0.,0}, u!{1.,0.1,0.,0.,0.,2*u8::from(t<6)} }
            x.save_snapshot(&mut snap);
            let mut cl2 = x.clone();
            s2! { &mut x, 20, t, u!{-1.,-0.8,-1.,0.,0.,2+u8::from(t==2||t==7)}, u!{1.,0.9,0.,0.,0.,6} }
            x.set_boost_pad_cooldown_fast(pi, 3.5);
            x.reset_boost_pad_car_samples();
            x.wake_ball();
            x.step_tick();
            rest! { &mut x, &snap, &mut cl2, |s| [u!{1.,if s%9<4{0.35}else{-0.25},0.,0.,0.,2*u8::from(s%3==0)}, u!{1.,-0.2,0.,0.,0.,u8::from(s==18)+2*u8::from(s<15)}] }
        }
    }

    #[test]
    fn step_tick_probe_tracks_step_tick_closely() {
        let (id, mut r) = (Mat3A::IDENTITY, ar! {false, 1, 1});
        put! { &mut r, Team::Blue, true, 100., id, v!{0.,-400.,500.}, v!{600.,200.,100.}, v!{0.5,-1.,0.8} };
        put! { &mut r, Team::Orange, false, 50., Mat3A::from_rotation_z(0.6), v!{300.,400.,600.}, v!{-400.,500.,-100.}, v!{-0.4,0.9,-0.5} };
        sb! { &mut r, v!{0.,0.,400.}, v!{800.,-600.,300.}, v!{2.,1.5,-1.}, ActivationState::Active }
        let mut p = r.clone();
        for t in 0..15 {
            for a in [&mut r, &mut p] {
                a.set_car_controls(0, u! {1.,0.,0.4,-0.3,0.2,2});
                a.set_car_controls(1, u! {0.75,0.,-0.5,0.25,0.,2*u8::from(t<8)});
            }
            r.step_tick();
            p.step_tick_probe();
        }
        near(&p, &r, 2);
        if !meshes() {
            return;
        }
        let mut sr = ar! {true, 1, 9};
        let sc0 = put! { &mut sr, Team::Blue, true, -80., id, v!{0.,-1500.,17.01}, v!{900.,0.,0.}, Vec3A::ZERO };
        sr.refresh_car_contacts(sc0);
        sb! { &mut sr, v!{-500.,500.,112.}, v!{400.,-300.,-400.}, v!{1.2,-0.8,2.}, ActivationState::Active }
        let (mut sp, cu) = (sr.clone(), u! {1.,0.2,0.,0.,0.,2});
        for _ in 0..15 {
            sr.set_car_controls(sc0, cu);
            sp.set_car_controls(sc0, cu);
            sr.step_tick();
            sp.step_tick_probe();
        }
        near(&sp, &sr, 1);
    }

    #[test]
    fn step_ball_only_fast_matches_step_tick_bit_exact() {
        let mode = [GameMode::TheVoid, GameMode::Soccar][usize::from(meshes())];
        let (mut fast, mut exact, mut out) = (Arena::new(mode), Arena::new(mode), Vec::new());
        for start in [
            bs! {v!{120.,-340.,140.}, v!{650.,-420.,-300.}, v!{1.5,-2.,0.7}, ActivationState::Active},
            bs! {v!{0.,-0.,92.75}, Vec3A::splat(-0.), Vec3A::splat(-0.), ActivationState::Sleeping},
        ] {
            fast.step_ball_only_fast(start, 25, &mut out);
            exact.clear_persistent_manifolds();
            exact.set_ball_state(start);
            assert_eq!(out.len(), 25);
            for got in &out {
                exact.step_tick();
                eqb! { got, exact.get_ball_state() }
            }
            assert_eq!(fast.tick_count(), exact.tick_count());
        }
    }

    #[test]
    #[should_panic(expected = "car count mismatch")]
    fn snapshot_restore_panics_on_car_count_mismatch() {
        let (mut a, mut b, mut snap) = (ar! {false, 1, 0}, ar! {false, 1, 0}, ArenaSnapshot::new());
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.save_snapshot(&mut snap);
        b.add_car(Team::Blue, CarBodyConfig::OCTANE);
        b.add_car(Team::Orange, CarBodyConfig::OCTANE);
        b.restore_snapshot(&snap);
    }
}
