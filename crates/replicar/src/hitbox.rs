//! Hitboxes: RocketSim's car body configurations and which one a car body uses.

use std::collections::HashMap;
use std::sync::OnceLock;

use glam::Vec3A;
use rocketsim::CarBodyConfig;

use crate::decode::{CarLife, GameState, NetworkReplay, PlayerKey};
use crate::update_ticks::{Withheld, quaternion};

macro_rules! define_hitboxes {
    ($( $(#[$meta:meta])* $var:ident $name:literal $cfg:ident $z:literal $fz:literal );* $(;)?) => {
        /// One of RocketSim's car body configurations.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub enum Hitbox { $($(#[$meta])* $var,)* }

        impl Hitbox {
            /// The hitbox of its roster name (`octane`, `dominus`, ...).
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$var),)* _ => None }
            }
            /// The roster name.
            #[must_use]
            pub fn name(self) -> &'static str { match self { $(Self::$var => $name,)* } }
            /// RocketSim's configuration.
            #[must_use]
            pub fn config(self) -> CarBodyConfig {
                match self { $(Self::$var => CarBodyConfig::$cfg,)* }
            }
            fn flat_floor_profile(self) -> (f32, f32) {
                match self { $(Self::$var => ($z, $fz),)* }
            }
        }
    };
}

define_hitboxes! {
    #[default] Octane "octane" OCTANE 17.0123 -0.00958; Dominus "dominus" DOMINUS 17.0527 -0.01675;
    Plank "plank" PLANK 18.6432 -0.00599; Breakout "breakout" BREAKOUT 18.3241 -0.01704;
    Hybrid "hybrid" HYBRID 17.0123 -0.00958; Merc "merc" MERC 18.7918 0.00482;
    Psyclops "psyclops" PSYCLOPS 17.6530 -0.00940;
}

impl Hitbox {
    /// The hitbox of a car body product id (from the replay's loadout), when mapped.
    #[must_use]
    pub fn of_body(product_id: u32) -> Option<Self> {
        static TABLE: OnceLock<Vec<(u32, Hitbox)>> = OnceLock::new();
        let t = TABLE.get_or_init(|| parse_table(include_str!("../data/body_hitboxes.tsv")));
        Some(t[t.binary_search_by_key(&product_id, |&(id, _)| id).ok()?].1)
    }

    fn flat_floor_distance(self, z: f32, fwd_z: f32) -> f32 {
        let (rz, rfz) = self.flat_floor_profile();
        ((z - rz) / 0.15).hypot((fwd_z - rfz) / 0.0020)
    }

    /// Infers a car's hitbox from its steady flat-floor height `z` and forward pitch `fwd_z`.
    #[must_use]
    pub fn from_flat_floor_pose(z: f32, fwd_z: f32) -> Option<Self> {
        use Hitbox::*;
        if !z.is_finite() || !fwd_z.is_finite() {
            return None;
        }
        let (mut best, mut second): (Option<(Hitbox, f32)>, f32) = (None, f32::INFINITY);
        for hb in [Octane, Dominus, Psyclops, Breakout, Plank, Merc] {
            let d = hb.flat_floor_distance(z, fwd_z);
            match best {
                None => best = Some((hb, d)),
                Some((_, bd)) if d < bd => (second, best) = (second.min(bd), Some((hb, d))),
                Some(_) => second = second.min(d),
            }
        }
        best.filter(|&(_, d)| d <= 1.2 && second >= d + 1.0)
            .map(|(hb, _)| hb)
    }

    /// Resolves a player's hitbox from optional catalog `table` and flat-floor `pose`.
    #[must_use]
    pub fn resolve_with_pose(table: Option<Self>, pose: Option<(f32, f32, usize)>) -> Option<Self> {
        let Some((z, fz, n)) = pose else { return table };
        match table {
            None => (n >= 10)
                .then(|| Self::from_flat_floor_pose(z, fz))
                .flatten(),
            Some(cat) if n >= 30 && cat.flat_floor_distance(z, fz) >= 2.5 => {
                if let Some(p) = Self::from_flat_floor_pose(z, fz)
                    && p.flat_floor_distance(z, fz) <= 0.6
                {
                    return Some(p);
                }
                Some(cat)
            }
            Some(cat) => Some(cat),
        }
    }
}

/// Collects each player's steady flat-floor driving `(z_median, fwd_z_median, n_samples)`.
#[must_use]
pub(crate) fn flat_floor_poses(
    network: &NetworkReplay,
    withheld: Withheld,
) -> HashMap<PlayerKey, (f32, f32, usize)> {
    let (mut l2p, mut samples) = (
        HashMap::<CarLife, PlayerKey>::new(),
        HashMap::<PlayerKey, (Vec<f32>, Vec<f32>)>::new(),
    );
    for fr in network
        .frames
        .iter()
        .filter(|fr| !withheld.contains(fr.index.get()))
    {
        for c in &fr.cars {
            if let Some(p) = &c.player {
                l2p.entry(c.life).or_insert_with(|| p.clone());
            }
        }
        if !fr
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active)
        {
            continue;
        }
        for c in &fr.cars {
            let Some(pl) = c.player.as_ref().or_else(|| l2p.get(&c.life)) else {
                continue;
            };
            let (Some(pos), Some(vel), Some(rot)) = (
                c.body.position.as_ref().filter(|v| v.frame == fr.index),
                c.body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == fr.index),
                c.body
                    .rotation
                    .as_ref()
                    .filter(|v| v.frame == fr.index)
                    .and_then(|r| quaternion(r.value)),
            ) else {
                continue;
            };
            let ([x, y, z], [vx, vy, vz]) = (pos.value, vel.value);
            if x.abs() >= 3500.0
                || y.abs() >= 4600.0
                || !(15.5..=20.5).contains(&z)
                || vz.abs() >= 5.0
                || vx * vx + vy * vy <= 100.0 * 100.0
                || (rot * Vec3A::Z).z <= 0.999
            {
                continue;
            }
            let e = samples.entry(pl.clone()).or_default();
            e.0.push(z);
            e.1.push((rot * Vec3A::X).z);
        }
    }
    samples
        .into_iter()
        .filter_map(|(pl, (mut zs, mut fzs))| {
            let n = zs.len();
            (n > 0).then(|| {
                zs.sort_by(f32::total_cmp);
                fzs.sort_by(f32::total_cmp);
                (pl, (zs[n / 2], fzs[n / 2], n))
            })
        })
        .collect()
}

fn parse_table(text: &str) -> Vec<(u32, Hitbox)> {
    let mut rows: Vec<_> = text
        .lines()
        .skip(1)
        .filter_map(|l| {
            let mut cs = l.split('\t');
            let (id, _) = (cs.next()?.parse().ok()?, cs.next()?);
            Some((id, Hitbox::from_name(cs.next()?)?))
        })
        .collect();
    rows.sort_by_key(|&(id, _)| id);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{ALL_HITBOXES, load_soccar_meshes, make_arena, seed_arena_car};
    use glam::Mat3A;

    macro_rules! cases {
        ($f:path; $($($a:expr),+ => $w:expr);+ $(;)?) => { $(assert_eq!($f($($a),+), $w);)+ };
    }
    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        #[test] fn every_row_of_the_embedded_table_is_read() {
            let txt = include_str!("../data/body_hitboxes.tsv");
            let mapped = txt.lines().skip(1)
                .filter(|l| !l.ends_with("\tunmapped") && !l.contains("\tunmapped\t")).count();
            let rows = parse_table(txt);
            assert_eq!(rows.len(), mapped, "a row with a hitbox failed to parse");
            assert!(rows.windows(2).all(|p| p[0].0 < p[1].0), "product ids repeat");
        }
        #[test] fn known_bodies_select_their_hitbox() {
            cases!(Hitbox::of_body; 23 => Some(Hitbox::Octane); 22 => Some(Hitbox::Breakout);
                24 => Some(Hitbox::Plank); u32::MAX => None);
            ALL_HITBOXES.iter().for_each(|&hb| assert_eq!(Hitbox::from_name(hb.name()), Some(hb)));
        }
        #[test] fn flat_floor_pose_identifies_every_distinct_suspension_profile() {
            use Hitbox::*;
            for (exp, z, fz) in [(Octane, 17.012, -0.00958), (Dominus, 17.053, -0.01675),
                (Psyclops, 17.653, -0.00940), (Breakout, 18.324, -0.01704),
                (Plank, 18.643, -0.00599), (Merc, 18.792, 0.00482)] {
                cases!(Hitbox::from_flat_floor_pose;
                    z, fz => Some(exp); z + 0.02, fz - 0.0002 => Some(exp));
            }
            cases!(Hitbox::from_flat_floor_pose; 22.0, 0.0 => None; f32::NAN, 0.0 => None);
        }
        #[test] fn resolve_with_pose_preserves_hybrid_and_overrides_contradicted_catalog() {
            use Hitbox::*;
            cases!(Hitbox::resolve_with_pose;
                Some(Hybrid), Some((17.010, -0.00958, 500)) => Some(Hybrid);
                None, Some((18.652, -0.00591, 20)) => Some(Plank);
                None, Some((18.652, -0.00591, 5)) => None;
                Some(Octane), Some((18.792, 0.00479, 100)) => Some(Merc);
                Some(Octane), Some((18.792, 0.00479, 15)) => Some(Octane);
            );
        }
        #[test] fn live_rocketsim_flat_floor_equilibria_match_profiles() {
            if !load_soccar_meshes() { return; }
            let drive = rocketsim::CarControls { throttle: 1.0, ..Default::default() };
            for pr in ALL_HITBOXES {
                let exp = if pr == Hitbox::Hybrid { Hitbox::Octane } else { pr };
                let mut arena = make_arena(rocketsim::GameMode::Soccar, pr.config(), false);
                let mut st = rocketsim::CarState::DEFAULT;
                (st.phys.pos, st.phys.vel, st.phys.rot_mat) =
                    (Vec3A::new(-1500.0, 0.0, 19.0), Vec3A::new(1000.0, 0.0, 0.0), Mat3A::IDENTITY);
                seed_arena_car(&mut arena, st, true);
                for _ in 0..240 { arena.set_car_controls(0, drive); arena.step_tick(); }
                let end = arena.get_car_state(0);
                let ((z, fz), (rz, rfz)) =
                    ((end.phys.pos.z, end.phys.rot_mat.x_axis.z), pr.flat_floor_profile());
                assert!((z - rz).abs() < 0.01 && (fz - rfz).abs() < 0.0002,
                    "{pr:?} drifted: ({z:.4},{fz:.5}) vs ({rz:.4},{rfz:.5}) d={:.4}",
                    pr.flat_floor_distance(z, fz));
                assert_eq!(
                    Hitbox::from_flat_floor_pose(z, fz), Some(exp), "{pr:?}: ({z:.4},{fz:.5})");
            }
        }
    }
}
