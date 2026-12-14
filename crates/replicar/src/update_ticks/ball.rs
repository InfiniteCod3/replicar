//! The ball's runs: free flight, hits bridged by free-flight paths, and placement against cars.

use std::collections::BTreeMap;

use glam::{Mat3A, Quat, Vec3A};
use rocketsim::CarBodyConfig;

use super::CarSample;
use super::chains::{ChainPacket, RawRun};
use crate::decode::CarLife;

const DT: f32 = 1.0 / 120.0;

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn free_step(p: [f32; 3], v: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let k = 0.97f32.powf(DT);
    let nv = [v[0] * k, v[1] * k, v[2] * k - 650.0 * DT];
    (
        [p[0] + nv[0] * DT, p[1] + nv[1] * DT, p[2] + nv[2] * DT],
        nv,
    )
}
fn free_step_back(p: [f32; 3], v: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let k = 0.97f32.powf(DT);
    (
        [p[0] - v[0] * DT, p[1] - v[1] * DT, p[2] - v[2] * DT],
        [v[0] / k, v[1] / k, (v[2] + 650.0 * DT) / k],
    )
}
fn in_free_air(p: [f32; 3]) -> bool {
    p[2] > 125.0 && p[2] < 1900.0 && p[0].abs() < 3900.0 && p[1].abs() < 4900.0
}
type StepFn = fn([f32; 3], [f32; 3]) -> ([f32; 3], [f32; 3]);
fn free_path(s: &ChainPacket, n: usize, f: StepFn) -> Vec<[f32; 3]> {
    let (mut path, mut p, mut v) = (vec![s.pos], s.pos, s.vel);
    for _ in 0..n {
        (p, v) = f(p, v);
        if !in_free_air(p) {
            break;
        }
        path.push(p);
    }
    path
}

#[derive(Debug, Clone)]
pub(super) struct BallHit {
    pub(super) frame_a: usize,
    pub(super) frame_b: usize,
    pub(super) ticks_after_a: usize,
    pub(super) ball_pos: [f32; 3],
}

/// Elapsed ticks between two ball updates with a hit between them.
pub(super) fn ball_hit_interval_ticks(
    a: &ChainPacket,
    b: &ChainPacket,
    d_lo: i64,
    d_hi: i64,
) -> Option<(i64, usize, [f32; 3])> {
    let dv = sub3(b.vel, a.vel);
    let dvn = dot3(dv, dv).sqrt();
    if dvn < 400.0 || d_hi < d_lo.max(1) || d_hi > 64 || !in_free_air(a.pos) || !in_free_air(b.pos)
    {
        return None;
    }
    let dir = [dv[0] / dvn, dv[1] / dvn, dv[2] / dvn];
    let (pre, post) = (
        free_path(a, d_hi as usize, free_step),
        free_path(b, d_hi as usize, free_step_back),
    );
    let mut costs: Vec<(i64, usize, f32)> = Vec::new();
    for d in d_lo.max(1)..=d_hi {
        let (mut best, mut bt1) = (f32::INFINITY, 0);
        for t1 in 0..=(d as usize) {
            let (Some(&pa), Some(&pb)) = (pre.get(t1), post.get(d as usize - t1)) else {
                continue;
            };
            let r = sub3(pa, pb);
            let along = dot3(r, dir);
            if !(-0.6..=1.2).contains(&(along / (dvn * DT))) {
                continue;
            }
            let ac = sub3(r, [along * dir[0], along * dir[1], along * dir[2]]);
            let across = dot3(ac, ac).sqrt();
            if across < best {
                (best, bt1) = (across, t1);
            }
        }
        costs.push((d, bt1, best));
    }
    costs.sort_by(|x, y| x.2.total_cmp(&y.2));
    let (fst, snd) = (costs.first()?, costs.get(1));
    (fst.2.is_finite() && snd.is_none_or(|s| s.2 - fst.2 > 2.0)).then(|| (fst.0, fst.1, pre[fst.1]))
}

pub(super) fn place_ball_runs(
    ball_runs: &mut [RawRun],
    car_runs: &[(CarLife, RawRun)],
    offset: f32,
) {
    let mut cticks: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
    for (_, r) in car_runs {
        for &(f, k) in &r.entries {
            let e = cticks.entry(f).or_default();
            (e.0, e.1) = (e.0 + (r.start + k) as f64, e.1 + 1);
        }
    }
    for r in ball_runs.iter_mut() {
        let (mut sum, mut count) = (0.0f64, 0usize);
        for &(f, k) in &r.entries {
            if let Some(&(tot, n)) = cticks.get(&f) {
                (sum, count) = (
                    sum + n as f64 * (tot / n as f64 + f64::from(offset) - k as f64),
                    count + n,
                );
            }
        }
        if count > 0 {
            r.start = ((sum / count as f64).round() as i64).clamp(r.lo, r.hi);
        }
    }
}

pub(super) fn estimate_ball_car_offset(
    hits: &[BallHit],
    ball_runs: &[RawRun],
    car_runs: &[(CarLife, RawRun)],
    samples: &BTreeMap<(CarLife, usize), CarSample>,
    hitboxes: &BTreeMap<CarLife, CarBodyConfig>,
) -> Option<f32> {
    const STEP: f32 = 0.5;
    let mut prev: Option<(f32, f32)> = None;
    for st in -8..=20 {
        let off = st as f32 * STEP;
        let mut placed = ball_runs.to_vec();
        place_ball_runs(&mut placed, car_runs, off);
        let gap = median_hit_gap(hits, &placed, car_runs, samples, hitboxes)?;
        if gap <= 0.0 {
            let (bef, g_bef) = prev?;
            return Some(bef + STEP * g_bef / (g_bef - gap));
        }
        prev = Some((off, gap));
    }
    None
}

fn median_hit_gap(
    hits: &[BallHit],
    ball_runs: &[RawRun],
    car_runs: &[(CarLife, RawRun)],
    samples: &BTreeMap<(CarLife, usize), CarSample>,
    hitboxes: &BTreeMap<CarLife, CarBodyConfig>,
) -> Option<f32> {
    let mut gaps: Vec<f32> = Vec::new();
    for h in hits {
        let Some(run) = ball_runs.iter().find(|r| {
            r.entries.iter().any(|e| e.0 == h.frame_a) && r.entries.iter().any(|e| e.0 == h.frame_b)
        }) else {
            continue;
        };
        let Some(&(_, ka)) = run.entries.iter().find(|e| e.0 == h.frame_a) else {
            continue;
        };
        let (tick, ball, mut best) = (
            run.start + ka + h.ticks_after_a as i64,
            Vec3A::from(h.ball_pos),
            None::<f32>,
        );
        for (life, cr) in car_runs {
            let Some(&(fr, k)) = cr
                .entries
                .iter()
                .min_by_key(|(_, k)| (cr.start + k - tick).abs())
            else {
                continue;
            };
            let delta = tick - (cr.start + k);
            if delta.abs() > 12 {
                continue;
            }
            let (Some(smp), Some(cfg)) = (samples.get(&(*life, fr)), hitboxes.get(life)) else {
                continue;
            };
            let (s, grav) = (
                delta as f32 / 120.0,
                if smp.0.z > 30.0 { -650.0 } else { 0.0 },
            );
            let pos = smp.0 + smp.1 * s + Vec3A::new(0.0, 0.0, 0.5 * grav * s * s);
            let rot = Mat3A::from_quat(Quat::from_scaled_axis((smp.3 * s).into()) * smp.2);
            let q = (rot.transpose() * (ball - pos) - cfg.hitbox_pos_offset()).abs()
                - cfg.hitbox_size() * 0.5;
            let gap = q.max(Vec3A::ZERO).length() + q.max_element().min(0.0) - 91.25;
            best = Some(best.map_or(gap, |b| b.min(gap)));
        }
        if let Some(g) = best {
            gaps.push(g);
        }
    }
    (gaps.len() >= 20).then(|| {
        gaps.sort_by(f32::total_cmp);
        gaps[gaps.len() / 2]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

    tblk! {
        #[test] fn a_free_flight_step_back_undoes_a_step() {
            let (pos, vel) = ([100.0, -200.0, 800.0], [1200.0, 300.0, -500.0]);
            let (p1, v1) = free_step(pos, vel);
            let (p0, v0) = free_step_back(p1, v1);
            assert!((0..3).all(|i| (p0[i] - pos[i]).abs() < 1e-3 && (v0[i] - vel[i]).abs() < 1e-3));
        }
        #[test] fn a_hit_between_two_updates_recovers_the_elapsed_ticks() {
            let (mut p, mut v) = ([0.0, 0.0, 600.0], [800.0, 0.0, 0.0]);
            let a = ChainPacket { frame: 0, pos: p, vel: v };
            (0..7).for_each(|_| (p, v) = free_step(p, v));
            let hit_pos = p;
            v = [v[0] - 600.0, v[1] + 900.0, v[2] + 300.0];
            (0..5).for_each(|_| (p, v) = free_step(p, v));
            let b = ChainPacket { frame: 3, pos: p, vel: v };
            let (d, t1, at) = ball_hit_interval_ticks(&a, &b, 8, 16).unwrap();
            assert_eq!((d, t1), (12, 7));
            assert!((0..3).all(|i| (at[i] - hit_pos[i]).abs() < 1e-3));
        }
    }
}
