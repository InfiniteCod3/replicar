//! Hitboxes: RocketSim's car body configurations, and which one a car body uses (docs/glossary.md,
//! "Hitbox", "Car body").

use std::collections::HashMap;
use std::sync::OnceLock;

use glam::Vec3A;
use rocketsim::CarBodyConfig;

use crate::decode::{CarLife, GameState, NetworkReplay, PlayerKey};
use crate::update_ticks::{Withheld, quaternion};

/// One of RocketSim's car body configurations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Hitbox {
    #[default]
    Octane,
    Dominus,
    Plank,
    Breakout,
    Hybrid,
    Merc,
    Psyclops,
}

impl Hitbox {
    /// The hitbox of its roster name (`octane`, `dominus`, ...).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "octane" => Self::Octane,
            "dominus" => Self::Dominus,
            "plank" => Self::Plank,
            "breakout" => Self::Breakout,
            "hybrid" => Self::Hybrid,
            "merc" => Self::Merc,
            "psyclops" => Self::Psyclops,
            _ => return None,
        })
    }

    /// The roster name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Octane => "octane",
            Self::Dominus => "dominus",
            Self::Plank => "plank",
            Self::Breakout => "breakout",
            Self::Hybrid => "hybrid",
            Self::Merc => "merc",
            Self::Psyclops => "psyclops",
        }
    }

    /// RocketSim's configuration.
    #[must_use]
    pub fn config(self) -> CarBodyConfig {
        match self {
            Self::Octane => CarBodyConfig::OCTANE,
            Self::Dominus => CarBodyConfig::DOMINUS,
            Self::Plank => CarBodyConfig::PLANK,
            Self::Breakout => CarBodyConfig::BREAKOUT,
            Self::Hybrid => CarBodyConfig::HYBRID,
            Self::Merc => CarBodyConfig::MERC,
            Self::Psyclops => CarBodyConfig::PSYCLOPS,
        }
    }

    /// The hitbox of a car body product id (from the replay's loadout), when the body is known. The table
    /// (`data/body_hitboxes.tsv`) is generated from an item catalog, the official hitbox roster and reviewed
    /// name aliases (data/README.md at the repository root); a body it marks `unmapped` has none.
    #[must_use]
    pub fn of_body(product_id: u32) -> Option<Self> {
        static TABLE: OnceLock<Vec<(u32, Hitbox)>> = OnceLock::new();
        let table = TABLE.get_or_init(|| parse_table(include_str!("../data/body_hitboxes.tsv")));
        let index = table
            .binary_search_by_key(&product_id, |&(id, _)| id)
            .ok()?;
        Some(table[index].1)
    }

    /// Steady flat-floor driving `(pos.z, (rot * X).z)` equilibrium in RocketSim 0.4.0.
    /// `Hybrid` matches `Octane`'s flat-floor equilibrium within replay noise (`~0.0002 UU`).
    fn flat_floor_profile(self) -> (f32, f32) {
        match self {
            Self::Octane | Self::Hybrid => (17.0123, -0.00958),
            Self::Dominus => (17.0527, -0.01675),
            Self::Psyclops => (17.6530, -0.00940),
            Self::Breakout => (18.3241, -0.01704),
            Self::Plank => (18.6432, -0.00599),
            Self::Merc => (18.7918, 0.00482),
        }
    }

    fn flat_floor_distance(self, z: f32, fwd_z: f32) -> f32 {
        const Z_SCALE: f32 = 0.15;
        const FZ_SCALE: f32 = 0.0020;
        let (ref_z, ref_fz) = self.flat_floor_profile();
        ((z - ref_z) / Z_SCALE).hypot((fwd_z - ref_fz) / FZ_SCALE)
    }

    /// Infers a car's hitbox from its steady flat-floor driving height `z` (UU) and forward pitch `fwd.z`
    /// (`(rot * X).z`). Every wheel/suspension preset in RocketSim has a distinct `(z, fwd.z)` equilibrium
    /// on flat ground (`Octane` and `Hybrid` share identical wheel geometry and map to `Octane`).
    #[must_use]
    pub fn from_flat_floor_pose(z: f32, fwd_z: f32) -> Option<Self> {
        const CANDIDATES: [Hitbox; 6] = [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Psyclops,
            Hitbox::Breakout,
            Hitbox::Plank,
            Hitbox::Merc,
        ];
        const MAX_DIST: f32 = 1.2;
        const MIN_MARGIN: f32 = 1.0;

        if !z.is_finite() || !fwd_z.is_finite() {
            return None;
        }
        let mut best: Option<(Hitbox, f32)> = None;
        let mut second = f32::INFINITY;
        for hitbox in CANDIDATES {
            let d = hitbox.flat_floor_distance(z, fwd_z);
            match best {
                None => best = Some((hitbox, d)),
                Some((_, bd)) if d < bd => {
                    second = second.min(bd);
                    best = Some((hitbox, d));
                }
                Some(_) => {
                    second = second.min(d);
                }
            }
        }
        let (hitbox, d) = best?;
        (d <= MAX_DIST && second >= d + MIN_MARGIN).then_some(hitbox)
    }

    /// Resolves a player's hitbox from an optional catalog lookup `table` and optional flat-floor driving
    /// median `(z, fwd_z, n_samples)`. Uses physics when the catalog has no mapping (`n >= 10`), and overrides
    /// a catalog entry only when `n >= 30` flat-floor samples strongly match another suspension preset
    /// (`d <= 0.6`) while contradicting the catalog preset (`table_d >= 2.5`).
    #[must_use]
    pub fn resolve_with_pose(table: Option<Self>, pose: Option<(f32, f32, usize)>) -> Option<Self> {
        const MIN_FALLBACK_SAMPLES: usize = 10;
        const MIN_OVERRIDE_SAMPLES: usize = 30;
        const MAX_OVERRIDE_DIST: f32 = 0.6;
        const MIN_CONTRADICTION_DIST: f32 = 2.5;

        let Some((z, fz, n)) = pose else {
            return table;
        };
        match table {
            None => (n >= MIN_FALLBACK_SAMPLES)
                .then(|| Self::from_flat_floor_pose(z, fz))
                .flatten(),
            Some(catalog) => {
                if n >= MIN_OVERRIDE_SAMPLES
                    && catalog.flat_floor_distance(z, fz) >= MIN_CONTRADICTION_DIST
                    && let Some(phys) = Self::from_flat_floor_pose(z, fz)
                    && phys.flat_floor_distance(z, fz) <= MAX_OVERRIDE_DIST
                {
                    return Some(phys);
                }
                Some(catalog)
            }
        }
    }
}

/// Collects each player's steady flat-floor driving `(z_median, fwd_z_median, n_samples)` across non-withheld
/// active frames, for fallback hitbox inference and verification against `data/body_hitboxes.tsv`.
#[must_use]
pub(crate) fn flat_floor_poses(
    network: &NetworkReplay,
    withheld: Withheld,
) -> HashMap<PlayerKey, (f32, f32, usize)> {
    let mut life_to_player: HashMap<CarLife, PlayerKey> = HashMap::new();
    for frame in &network.frames {
        if withheld.contains(frame.index.get()) {
            continue;
        }
        for car in &frame.cars {
            if let Some(player) = &car.player {
                life_to_player
                    .entry(car.life)
                    .or_insert_with(|| player.clone());
            }
        }
    }

    let mut samples: HashMap<PlayerKey, (Vec<f32>, Vec<f32>)> = HashMap::new();
    for frame in &network.frames {
        if withheld.contains(frame.index.get())
            || !frame
                .game_state
                .as_ref()
                .is_some_and(|s| s.value == GameState::Active)
        {
            continue;
        }
        for car in &frame.cars {
            let Some(player) = car
                .player
                .as_ref()
                .or_else(|| life_to_player.get(&car.life))
            else {
                continue;
            };
            let (Some(pos), Some(vel), Some(rot)) = (
                car.body
                    .position
                    .as_ref()
                    .filter(|v| v.frame == frame.index),
                car.body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame.index),
                car.body
                    .rotation
                    .as_ref()
                    .filter(|v| v.frame == frame.index)
                    .and_then(|r| quaternion(r.value)),
            ) else {
                continue;
            };
            let [x, y, z] = pos.value;
            let [vx, vy, vz] = vel.value;
            if x.abs() >= 3500.0
                || y.abs() >= 4600.0
                || !(15.5..=20.5).contains(&z)
                || vz.abs() >= 5.0
                || vx * vx + vy * vy <= 100.0 * 100.0
            {
                continue;
            }
            let up = rot * Vec3A::Z;
            if up.z <= 0.999 {
                continue;
            }
            let fwd = rot * Vec3A::X;
            let entry = samples.entry(player.clone()).or_default();
            entry.0.push(z);
            entry.1.push(fwd.z);
        }
    }

    let mut out = HashMap::new();
    for (player, (mut zs, mut fzs)) in samples {
        let n = zs.len();
        if n == 0 {
            continue;
        }
        zs.sort_by(f32::total_cmp);
        fzs.sort_by(f32::total_cmp);
        out.insert(player, (zs[n / 2], fzs[n / 2], n));
    }
    out
}

/// The rows of the body table with a hitbox, sorted by product id. A malformed row is skipped; the test
/// below checks that the embedded table has none.
fn parse_table(text: &str) -> Vec<(u32, Hitbox)> {
    let mut rows: Vec<(u32, Hitbox)> = text
        .lines()
        .skip(1)
        .filter_map(|line| {
            let mut columns = line.split('\t');
            let id = columns.next()?.parse().ok()?;
            let _name = columns.next()?;
            Some((id, Hitbox::from_name(columns.next()?)?))
        })
        .collect();
    rows.sort_by_key(|&(id, _)| id);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_of_the_embedded_table_is_read() {
        let text = include_str!("../data/body_hitboxes.tsv");
        let mapped = text
            .lines()
            .skip(1)
            .filter(|l| !l.ends_with("\tunmapped") && !l.contains("\tunmapped\t"))
            .count();
        let rows = parse_table(text);
        assert_eq!(rows.len(), mapped, "a row with a hitbox failed to parse");
        assert!(
            rows.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "product ids repeat"
        );
    }

    #[test]
    fn known_bodies_select_their_hitbox() {
        assert_eq!(Hitbox::of_body(23), Some(Hitbox::Octane));
        assert_eq!(Hitbox::of_body(22), Some(Hitbox::Breakout));
        assert_eq!(Hitbox::of_body(24), Some(Hitbox::Plank));
        assert_eq!(Hitbox::of_body(u32::MAX), None);
        for hitbox in [
            Hitbox::Octane,
            Hitbox::Dominus,
            Hitbox::Plank,
            Hitbox::Breakout,
            Hitbox::Hybrid,
            Hitbox::Merc,
            Hitbox::Psyclops,
        ] {
            assert_eq!(Hitbox::from_name(hitbox.name()), Some(hitbox));
        }
    }

    #[test]
    fn flat_floor_pose_identifies_every_distinct_suspension_profile() {
        let cases = [
            (Hitbox::Octane, 17.012, -0.00958),
            (Hitbox::Dominus, 17.053, -0.01675),
            (Hitbox::Psyclops, 17.653, -0.00940),
            (Hitbox::Breakout, 18.324, -0.01704),
            (Hitbox::Plank, 18.643, -0.00599),
            (Hitbox::Merc, 18.792, 0.00482),
        ];
        for (expected, z, fz) in cases {
            assert_eq!(Hitbox::from_flat_floor_pose(z, fz), Some(expected));
            // Small replay quantization noise still resolves cleanly.
            assert_eq!(
                Hitbox::from_flat_floor_pose(z + 0.02, fz - 0.0002),
                Some(expected)
            );
        }
        assert_eq!(Hitbox::from_flat_floor_pose(22.0, 0.0), None);
        assert_eq!(Hitbox::from_flat_floor_pose(f32::NAN, 0.0), None);
    }

    #[test]
    fn resolve_with_pose_preserves_hybrid_and_overrides_contradicted_catalog() {
        // Hybrid shares Octane's suspension equilibrium and must never be overwritten.
        assert_eq!(
            Hitbox::resolve_with_pose(Some(Hitbox::Hybrid), Some((17.010, -0.00958, 500))),
            Some(Hitbox::Hybrid)
        );
        // Unmapped body falls back to physics once enough flat-floor samples exist.
        assert_eq!(
            Hitbox::resolve_with_pose(None, Some((18.652, -0.00591, 20))),
            Some(Hitbox::Plank)
        );
        assert_eq!(
            Hitbox::resolve_with_pose(None, Some((18.652, -0.00591, 5))),
            None
        );
        // Catalog entry strongly contradicted by flat-floor physics is corrected.
        assert_eq!(
            Hitbox::resolve_with_pose(Some(Hitbox::Octane), Some((18.792, 0.00479, 100))),
            Some(Hitbox::Merc)
        );
        // Too few samples do not override a catalog entry.
        assert_eq!(
            Hitbox::resolve_with_pose(Some(Hitbox::Octane), Some((18.792, 0.00479, 15))),
            Some(Hitbox::Octane)
        );
    }

    /// Verifies `flat_floor_profile` and `from_flat_floor_pose` against live RocketSim 0.4.0 steady
    /// flat-floor driving equilibria for all 6 distinct suspension presets (plus `Hybrid`).
    #[test]
    fn live_rocketsim_flat_floor_equilibria_match_profiles() {
        use glam::Mat3A;
        use rocketsim::{
            Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarControls,
            CarState, DemoMode, GameMode, Team,
        };

        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        if !meshes.join("soccar").is_dir() {
            eprintln!("skipping hitbox equilibrium test: local meshes missing");
            return;
        }
        crate::Meshes::load(&meshes).expect("meshes");

        let cases = [
            (Hitbox::Octane, Hitbox::Octane),
            (Hitbox::Hybrid, Hitbox::Octane),
            (Hitbox::Dominus, Hitbox::Dominus),
            (Hitbox::Psyclops, Hitbox::Psyclops),
            (Hitbox::Breakout, Hitbox::Breakout),
            (Hitbox::Plank, Hitbox::Plank),
            (Hitbox::Merc, Hitbox::Merc),
        ];
        for (preset, expected) in cases {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, preset.config());
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();

            let mut st = CarState::DEFAULT;
            st.phys.pos = Vec3A::new(-1500.0, 0.0, 19.0);
            st.phys.vel = Vec3A::new(1000.0, 0.0, 0.0);
            st.phys.rot_mat = Mat3A::IDENTITY;
            arena.seed_car_state(0, st);
            arena.refresh_car_contacts(0);

            let drive = CarControls {
                throttle: 1.0,
                ..CarControls::default()
            };
            for _ in 0..240 {
                arena.set_car_controls(0, drive);
                arena.step_tick();
            }
            let end = arena.get_car_state(0);
            let z = end.phys.pos.z;
            let fwd_z = end.phys.rot_mat.x_axis.z;
            let (ref_z, ref_fz) = preset.flat_floor_profile();
            let dist = preset.flat_floor_distance(z, fwd_z);
            assert!(
                (z - ref_z).abs() < 0.01 && (fwd_z - ref_fz).abs() < 0.0002,
                "{preset:?} equilibrium drifted in RocketSim 0.4.0: measured=({z:.4}, {fwd_z:.5}) vs profile=({ref_z:.4}, {ref_fz:.5}), dist={dist:.4}"
            );
            assert_eq!(
                Hitbox::from_flat_floor_pose(z, fwd_z),
                Some(expected),
                "{preset:?}: measured=({z:.4}, {fwd_z:.5})"
            );
        }
    }
}
