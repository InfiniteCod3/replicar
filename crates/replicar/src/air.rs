//! Air controls: RocketSim's air torque model, analytic inverse, BVP solver, and persistence.

use glam::{Mat3A, Quat, Vec3A};
use rocketsim::consts::{TICK_TIME, car::flip as flip_consts};

use crate::decode::{GameState, NetworkCar, NetworkFrame};
use crate::update_ticks::quaternion;

macro_rules! tbl {
    ($($t:tt)*) => { $($t)* };
}
tbl! {
    const PI: f32 = std::f32::consts::PI;
    const TS: f32 = 2.0 * PI / 65536.0 * 1000.0;
    const TQ: [f32; 3] = [130.0 * TS, 95.0 * TS, 400.0 * TS];
    const DMP: [f32; 3] = [30.0 * TS, 20.0 * TS, 50.0 * TS];
    const MAX_W: f32 = 5.5;
    const ROT_SCALE: f32 = 0.5 * PI / 180.0;
    const W_SCALE: f32 = 0.05;
    const DIFF: f32 = 0.02;
}

/// Pitch, yaw and roll in RocketSim's ranges.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AirControls {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

tbl! {
    const fn ac(pitch: f32, yaw: f32, roll: f32) -> AirControls { AirControls { pitch, yaw, roll } }
    #[inline] fn ac_slice(c: &[f32]) -> AirControls { ac(c[0], c[1], c[2]) }
}

/// Constant controls taking `ang_vel_start` to `ang_vel_end` in `dt` seconds.
#[must_use]
pub fn invert(rot_start: Mat3A, ang_vel_start: Vec3A, ang_vel_end: Vec3A, dt: f32) -> AirControls {
    if dt <= 0.0 || !dt.is_finite() {
        return AirControls::default();
    }
    let (ax, tau) = (
        [-rot_start.y_axis, rot_start.z_axis, -rot_start.x_axis],
        (ang_vel_end - ang_vel_start) / dt,
    );
    let fit = |i: usize| {
        let (t, w) = (ax[i].dot(tau), ax[i].dot(ang_vel_start));
        let r = t + w * DMP[i];
        if i == 2 {
            return (r / TQ[2]).clamp(-1.0, 1.0);
        }
        let den = TQ[i] + r.signum() * w * DMP[i];
        if den.abs() > 1e-4 {
            (r / den).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };
    ac(fit(0), fit(1), fit(2))
}

/// RocketSim's free-flight rotation through consecutive `(controls, ticks)` segments.
#[must_use]
pub fn fly(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
) -> (Mat3A, Vec3A) {
    fly_locked(rot_start, ang_vel_start, segments, 0)
}

/// Ticks for which RocketSim locks pitch once the flip clock has started (`flip_time < 0.3`).
#[must_use]
pub fn pitch_lock_ticks(flip_time: f32) -> u32 {
    ((0.3 - flip_time) * 120.0 - 1e-3).ceil().max(0.0) as u32
}

/// RocketSim 0.4.0 pitch-lock duration for a non-flipping car state.
#[must_use]
pub(crate) fn state_pitch_lock_ticks(flip_time: f32, is_flipping: bool, has_flipped: bool) -> u32 {
    if flip_time > 0.0 || is_flipping || has_flipped {
        pitch_lock_ticks(flip_time)
    } else {
        0
    }
}

tbl! {
    #[inline] fn cap_w(w: &mut Vec3A) { let s = w.length(); if s > MAX_W { *w *= MAX_W / s; } }
    #[inline] fn clamp3(c: AirControls) -> [f32; 3] {
        [c.pitch, c.yaw, c.roll].map(|x| x.clamp(-1.0, 1.0))
    }
    #[inline] fn air_step(
        rot: &mut Mat3A, w: &mut Vec3A, wd: Vec3A, c: [f32; 3], lock_p: bool, dt: f32,
    ) {
        let ep = if lock_p { 0.0 } else { c[0] };
        let (dp, dy, dr) = (-rot.y_axis, rot.z_axis, -rot.x_axis);
        let tq = if c != [0.0; 3] {
            dp * (ep * TQ[0]) + dy * (c[1] * TQ[1]) + dr * (c[2] * TQ[2])
        } else { Vec3A::ZERO };
        let damp = dp * (dp.dot(wd) * DMP[0] * (1.0 - ep.abs()))
            + dy * (dy.dot(wd) * DMP[1] * (1.0 - c[1].abs())) + dr * (dr.dot(wd) * DMP[2]);
        *w += (tq - damp) * dt;
        let step = *w * dt;
        if step.length_squared() > 0.0 {
            *rot = Mat3A::from_quat(Quat::from_scaled_axis(step.into())) * *rot;
        }
    }
    fn run_segs(
        mut rot: Mat3A, mut w: Vec3A, segs: &[Segment], axes: bool,
        mut tick: impl FnMut(&mut Mat3A, &mut Vec3A, [f32; 3]),
    ) -> (Mat3A, Vec3A, Vec<(Vec3A, Vec3A)>) {
        let mut out = Vec::with_capacity(
            if axes { segs.iter().map(|&(_, n)| n as usize).sum() } else { 0 },
        );
        for &(c, ticks) in segs {
            let c3 = clamp3(c);
            for _ in 0..ticks {
                if axes { out.push((rot.x_axis, rot.z_axis)); }
                cap_w(&mut w);
                tick(&mut rot, &mut w, c3);
            }
        }
        (rot, w, out)
    }
    fn step_locked(
        rot: Mat3A, w: Vec3A, segs: &[(AirControls, u32)], mut lock: u32, axes: bool,
    ) -> (Mat3A, Vec3A, Vec<(Vec3A, Vec3A)>) {
        run_segs(rot, w, segs, axes, |r, om, c3| {
            let lp = lock > 0; lock = lock.saturating_sub(1);
            air_step(r, om, *om, c3, lp, 1.0 / 120.0);
        })
    }
}

/// `fly` with pitch locked for the first `pitch_lock` ticks.
#[must_use]
pub fn fly_locked(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    pitch_lock: u32,
) -> (Mat3A, Vec3A) {
    let (r, mut w, _) = step_locked(rot_start, ang_vel_start, segments, pitch_lock, false);
    cap_w(&mut w);
    (r, w)
}

/// Tick-start `(forward, up)` axes along `fly_locked`.
#[must_use]
pub(crate) fn fly_locked_axes(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    pitch_lock: u32,
) -> Vec<(Vec3A, Vec3A)> {
    step_locked(rot_start, ang_vel_start, segments, pitch_lock, true).2
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FlipKinematics {
    pub is_flipping: bool,
    pub has_flipped: bool,
    pub flip_time: f32,
    pub flip_rel_torque: Vec3A,
}

/// Tick-start `(forward, up)` axes for an airborne flipping or post-flip car.
#[must_use]
pub(crate) fn fly_flip_axes(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    mut flip: FlipKinematics,
) -> Vec<(Vec3A, Vec3A)> {
    let mut started = flip.flip_time > 0.0 || flip.is_flipping || flip.has_flipped;
    run_segs(rot_start, ang_vel_start, segments, true, |rot, w, c3| {
        let (was_flip, prev_t) = (flip.is_flipping, flip.flip_time);
        let still = was_flip && flip.has_flipped && prev_t < flip_consts::TORQUE_TIME;
        started |= was_flip;
        flip.is_flipping = still;
        flip.flip_time = if !was_flip || still {
            prev_t + TICK_TIME
        } else {
            TICK_TIME
        };
        let ws = *w;
        if still && flip.flip_rel_torque != Vec3A::ZERO {
            let ft = flip.flip_rel_torque;
            let cancel = ft.y != 0.0
                && c3[0] != 0.0
                && ft.y.signum() == c3[0].signum()
                && prev_t >= flip_consts::PITCH_CANCEL_GATE_MIN_TIME;
            let ps = if cancel { 1.0 - c3[0].abs() } else { 1.0 };
            let (tx, ty) = (
                (ft.x * flip_consts::TORQUE.x).round_ties_even(),
                (ft.y * flip_consts::TORQUE.y).round_ties_even() * ps,
            );
            *w += (rot.y_axis * ty + rot.x_axis * tx) * TICK_TIME;
        }
        let extra = (flip.has_flipped || started) && prev_t < flip_consts::PITCHLOCK_EXTRA_TIME;
        let lock_p = was_flip || still || extra;
        air_step(rot, w, ws, c3, lock_p, TICK_TIME);
    })
    .2
}

/// Constant controls over `ticks` carrying `ang_vel_start` to `ang_vel_end`.
#[must_use]
pub fn solve_span(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    ang_vel_end: Vec3A,
    ticks: u32,
    iterations: usize,
) -> AirControls {
    let (dt, mut target) = (ticks as f32 / 120.0, ang_vel_end);
    let mut c = invert(rot_start, ang_vel_start, target, dt);
    for _ in 0..iterations {
        target += ang_vel_end - fly(rot_start, ang_vel_start, &[(c, ticks)]).1;
        c = invert(rot_start, ang_vel_start, target, dt);
    }
    c
}

const PERSISTENCE: [[[f32; 5]; 3]; 3] = tbl! {[
    [
        [0.210, 0.547, 0.758, 0.535, 0.464], [0.119, 0.234, 0.524, 0.397, 0.268],
        [0.014, 0.020, 0.130, 0.043, 0.019],
    ],
    [
        [0.407, 0.676, 0.627, 0.562, 0.508], [0.282, 0.412, 0.407, 0.438, 0.325],
        [0.121, 0.109, 0.092, 0.093, 0.051],
    ],
    [
        [0.087, 0.547, 1.031, 0.896, 0.705], [0.162, 0.425, 1.022, 0.892, 0.699],
        [0.125, 0.272, 1.004, 0.852, 0.642],
    ],
]};

/// Median persistence of a control on `axis` (0 pitch, 1 yaw, 2 roll) after `lag` seconds.
#[must_use]
pub fn persistence(axis: usize, lag: f32, magnitude: f32) -> f32 {
    if !lag.is_finite() || !(0.0..0.2).contains(&lag) || !(0.1..=1.0 + 1e-3).contains(&magnitude) {
        return 0.0;
    }
    let band = if lag < 2.5 / 30.0 {
        0
    } else if lag < 4.0 / 30.0 {
        1
    } else {
        2
    };
    let bin = [0.3, 0.5, 0.7, 0.9]
        .iter()
        .position(|&e| magnitude < e)
        .unwrap_or(4);
    PERSISTENCE[axis][band][bin]
}

tbl! {
    fn find_car<'a>(fr: &'a NetworkFrame, car: &NetworkCar) -> Option<&'a NetworkCar> {
        let k = (car.life, &car.player, car.player_link_active);
        fr.cars.iter().find(|c| (c.life, &c.player, c.player_link_active) == k)
    }
    fn in_play(fr: &NetworkFrame) -> bool {
        fr.game_state.as_ref().is_some_and(|s| s.value == GameState::Active)
    }
    fn step_dodge(c: &NetworkCar, f: usize, prev: &mut Option<u8>) -> bool {
        let cur = c.inputs.dodge_active_raw.as_ref();
        let d = cur.is_some_and(|x| {
            x.frame.get() == f && x.value % 2 == 1 && prev.is_none_or(|p| p % 2 == 0)
        });
        *prev = cur.map(|x| x.value);
        d
    }
    fn pos_above(car: &NetworkCar, f: usize, min_z: f32) -> bool {
        car.body.position.as_ref().is_some_and(|p| p.frame.get() == f && p.value[2] > min_z)
    }
    fn solve_rot_span(rot: [f32; 4], a0: [f32; 3], a1: [f32; 3], dt: f32) -> Option<AirControls> {
        if dt.is_nan() || dt <= 0.0 { return None; }
        let (r, ticks) = (Mat3A::from_quat(quaternion(rot)?), (dt * 120.0).round().max(1.0) as u32);
        Some(solve_span(r, Vec3A::from(a0) * 0.01, Vec3A::from(a1) * 0.01, ticks, 1))
    }
    fn check_car(
        fr: &NetworkFrame, car: &NetworkCar, f: usize, prev: &mut Option<u8>, need_play: bool,
    ) -> Option<()> {
        if need_play && !in_play(fr) { return None; }
        (!step_dodge(find_car(fr, car)?, f, prev)).then_some(())
    }
}

/// Constant control over the car's two most recent angular-velocity updates up to `index`.
#[must_use]
pub fn past_controls(
    frames: &[NetworkFrame],
    index: usize,
    car: &NetworkCar,
    min_z: f32,
) -> Option<(AirControls, f32)> {
    let ang1 = car.body.angular_velocity_raw.as_ref()?;
    let end = ang1.frame.get();
    (end > 0 && end <= index && pos_above(car, end, min_z)).then_some(())?;
    let (ef, cf, before) = (
        frames.get(end)?,
        frames.get(index)?,
        find_car(frames.get(end - 1)?, car)?,
    );
    let (ang0, rot0) = (
        before.body.angular_velocity_raw.as_ref()?,
        before.body.rotation.as_ref()?,
    );
    let start = ang0.frame.get();
    (start < end && rot0.frame.get() == start && pos_above(before, start, min_z)).then_some(())?;
    let (sf, dt) = (frames.get(start)?, ef.time - frames.get(start)?.time);
    (!dt.is_nan() && dt > 0.0).then_some(())?;
    let mut prev = None;
    for (off, fr) in frames[start..=end].iter().enumerate() {
        let cand = find_car(fr, car)?;
        if step_dodge(cand, fr.index.get(), &mut prev) && off > 0 || !in_play(fr) {
            return None;
        }
    }
    let solved = solve_rot_span(rot0.value, ang0.value, ang1.value, dt)?;
    let mid = 0.5 * (sf.time + ef.time);
    let iend = frames.get(index + 1).map_or(cf.time, |f| f.time);
    Some((solved, 0.5 * (cf.time + iend) - mid))
}

/// Constant control from the latest update at/before `index` to the next one (offline).
#[must_use]
pub fn lookahead_controls(
    frames: &[NetworkFrame],
    index: usize,
    car: &NetworkCar,
    min_z: f32,
    withheld: crate::update_ticks::Withheld,
) -> Option<AirControls> {
    let (ang0, rot0) = (
        car.body.angular_velocity_raw.as_ref()?,
        car.body.rotation.as_ref()?,
    );
    let start = ang0.frame.get();
    (start <= index
        && rot0.frame.get() == start
        && index - start < 10_000
        && pos_above(car, start, min_z))
    .then_some(())?;
    let sf = frames.get(start)?;
    let sc = find_car(sf, car)?;
    in_play(sf).then_some(())?;
    let mut prev = sc.inputs.dodge_active_raw.as_ref().map(|d| d.value);
    for f in start + 1..=index {
        check_car(frames.get(f)?, car, f, &mut prev, false)?;
    }
    let last = (start + 10_000).min(frames.len() - 1);
    let mut end = None;
    for (f, fr) in frames.iter().enumerate().take(last + 1).skip(index + 1) {
        check_car(fr, car, f, &mut prev, true)?;
        let c = find_car(fr, car)?;
        if c.body
            .angular_velocity_raw
            .as_ref()
            .is_some_and(|a| a.frame.get() == f)
        {
            end = Some((f, c));
            break;
        }
    }
    let (ef_i, ec) = end?;
    if (start + 1..ef_i).any(|f| withheld.contains(f)) || !pos_above(ec, ef_i, min_z) {
        return None;
    }
    let ang1 = ec.body.angular_velocity_raw.as_ref()?;
    solve_rot_span(
        rot0.value,
        ang0.value,
        ang1.value,
        frames[ef_i].time - sf.time,
    )
}

pub type Segment = (AirControls, u32);
pub type ForwardModel<'f> = dyn FnMut(&[Segment]) -> (Mat3A, Vec3A) + 'f;
pub(crate) type SegmentStepper<'f, S> = dyn FnMut(&mut S, AirControls, u32) -> (Mat3A, Vec3A) + 'f;

/// The rotation vector (radians, world frame) taking `from` to `to`.
#[must_use]
pub fn rotation_vector(from: Mat3A, to: Mat3A) -> Vec3A {
    let (axis, angle) = Quat::from_mat3a(&(to * from.transpose()))
        .normalize()
        .to_axis_angle();
    Vec3A::from(axis) * if angle > PI { angle - 2.0 * PI } else { angle }
}

tbl! {
    const STEPPED_LM: (f32, f32, usize, bool) = (0.05, 1.0, 16, false);
    const FREE_LM: (f32, f32, usize, bool) = (0.10, 1e-2, 32, true);
    fn fd_step(v: f32, diff: f32, pref: f32, lo: f32, hi: f32) -> f32 {
        if v + diff > hi || (v - diff >= lo && pref < 0.0) { -diff } else { diff }
    }
    fn fill_segs(u: &[f32], ticks: &[u32], out: &mut Vec<Segment>) {
        out.clear();
        out.extend(
            u.as_chunks::<3>()
                .0
                .iter()
                .zip(ticks)
                .map(|(c, &n)| (ac_slice(&c[..]), n)),
        );
    }
    fn res6(rot: Mat3A, w: Vec3A, target: (Mat3A, Vec3A)) -> [f32; 6] {
        let (dr, dw) = (rotation_vector(rot, target.0) / ROT_SCALE, (target.1 - w) / W_SCALE);
        [dr.x, dr.y, dr.z, dw.x, dw.y, dw.z]
    }
    fn fd_col(rp: [f32; 6], r: &[f32; 6], s: f32) -> [f32; 6] {
        std::array::from_fn(|i| (rp[i] - r[i]) / s)
    }
    enum LmReq<'a> { Eval(&'a [f32]), Accept, Prep(&'a [f32]), Col(usize, &'a [f32]) }
    fn run_lm(
        prior: &[AirControls], target: (Mat3A, Vec3A), diff_bounds: (f32, Option<&[(f32, f32)]>),
        cfg: (f32, f32, usize, bool), mut op: impl FnMut(LmReq<'_>) -> (Mat3A, Vec3A),
    ) -> (Vec<AirControls>, f32, f32) {
        let from_u = |v: &[f32]| v.as_chunks::<3>().0.iter().map(|c| ac_slice(&c[..])).collect::<Vec<_>>();
        let u0: Vec<f32> = prior.iter().flat_map(|c| [c.pitch, c.yaw, c.roll]).collect();
        let (dim, w2, active) = (u0.len(), cfg.0 * cfg.0, cfg.3);
        let (diff, bounds) = diff_bounds;
        let bnd = |k| bounds.map_or((-1.0, 1.0), |b| b[k]);
        let cost = |u: &[f32], r: &[f32; 6]| {
            r.iter().map(|x| x * x).sum::<f32>()
                + w2 * u.iter().zip(&u0).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
        };
        let eval = |op: &mut dyn FnMut(LmReq<'_>) -> (Mat3A, Vec3A), u: &[f32]| {
            let (r, w) = op(LmReq::Eval(u));
            res6(r, w, target)
        };
        let (mut u, mut lam, mut r) = (u0.clone(), cfg.1, eval(&mut op, &u0));
        op(LmReq::Accept);
        let mut cur = cost(&u, &r);
        if !cur.is_finite() { return (from_u(&u0), f32::NAN, f32::NAN); }
        let (mut jac, mut j_ok) = (vec![[0.0f32; 6]; dim], false);
        let (mut g, mut up, mut cand) = (vec![0.0f32; dim], vec![0.0f32; dim], vec![0.0f32; dim]);
        let mut clamp = vec![false; if active || dim > 6 { dim } else { 0 }];
        for _ in 0..cfg.2 {
            if !j_ok {
                op(LmReq::Prep(&u));
                up.copy_from_slice(&u);
                for (k, col) in jac.iter_mut().enumerate() {
                    let (lo, hi) = bnd(k);
                    let step = fd_step(u[k], diff, u0[k], lo, hi);
                    let (tgt, cl) = (u[k] + step, (u[k] + step).clamp(lo, hi));
                    let actual = if cl == tgt { step } else { cl - u[k] };
                    if actual.abs() < 1e-6 { *col = [0.0; 6]; continue; }
                    up[k] = cl;
                    let (rot, w) = op(LmReq::Col(k / 3, &up));
                    up[k] = u[k];
                    *col = fd_col(res6(rot, w, target), &r, actual);
                }
                j_ok = true;
            }
            for p in 0..dim {
                g[p] = -((0..6).map(|i| jac[p][i] * r[i]).sum::<f32>() + w2 * (u[p] - u0[p]));
                if active {
                    let (lo, hi) = bnd(p);
                    clamp[p] =
                        (u[p] <= lo + 1e-6 && g[p] < 0.0) || (u[p] >= hi - 1e-6 && g[p] > 0.0);
                }
            }
            if !solve_lm_step(&jac, &mut g, &clamp, w2 + lam, &mut cand) { break; }
            for k in 0..dim { let (lo, hi) = bnd(k); cand[k] = (u[k] + cand[k]).clamp(lo, hi); }
            let cr = eval(&mut op, &cand);
            let cc = cost(&cand, &cr);
            if cc.is_finite() && cc < cur {
                let imp = cur - cc;
                std::mem::swap(&mut u, &mut cand);
                op(LmReq::Accept);
                (r, j_ok, cur, lam) = (cr, false, cc, (lam * 0.3).max(1e-4));
                if imp < 1e-4 && (!active || lam <= 1.0) { break; }
            } else {
                lam *= 4.0;
                if lam > 1e4 { break; }
            }
        }
        let re = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() * ROT_SCALE;
        let we = (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt() * W_SCALE;
        (from_u(&u), re, we)
    }
}

/// Solves free-flight BVP under the analytic air model (`fly_locked`).
#[must_use]
pub fn solve_bvp(
    rot_start: Mat3A,
    omega_start: Vec3A,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    pitch_lock: u32,
) -> (Vec<AirControls>, f32, f32) {
    let mut locks: Vec<u32> = ticks
        .iter()
        .scan(0u32, |el, &n| {
            let lk = pitch_lock.saturating_sub(*el);
            *el += n;
            Some(lk)
        })
        .collect();
    if locks.is_empty() {
        locks.push(pitch_lock);
    }
    let (mut segs, mut starts) = (
        Vec::with_capacity(ticks.len()),
        Vec::with_capacity(ticks.len()),
    );
    run_lm(
        prior,
        (rot_end, omega_end),
        (DIFF, None),
        FREE_LM,
        |req| match req {
            LmReq::Eval(u) => {
                fill_segs(u, ticks, &mut segs);
                fly_locked(rot_start, omega_start, &segs, locks[0])
            }
            LmReq::Prep(u) => {
                fill_segs(u, ticks, &mut segs);
                starts.clear();
                let mut st = (rot_start, omega_start);
                for (seg, &lk) in segs.iter().zip(&locks) {
                    starts.push(st);
                    st = fly_locked(st.0, st.1, std::slice::from_ref(seg), lk);
                }
                (Mat3A::IDENTITY, Vec3A::ZERO)
            }
            LmReq::Col(j, up) => {
                fill_segs(up, ticks, &mut segs);
                fly_locked(starts[j].0, starts[j].1, &segs[j..], locks[j])
            }
            LmReq::Accept => (Mat3A::IDENTITY, Vec3A::ZERO),
        },
    )
}

/// `solve_bvp` with an arbitrary forward model.
pub fn solve_bvp_with(
    forward: &mut ForwardModel<'_>,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
) -> (Vec<AirControls>, f32, f32) {
    let mut segs = Vec::with_capacity(ticks.len());
    run_lm(
        prior,
        (rot_end, omega_end),
        (DIFF, None),
        STEPPED_LM,
        |req| match req {
            LmReq::Eval(u) | LmReq::Col(_, u) => {
                fill_segs(u, ticks, &mut segs);
                forward(&segs)
            }
            LmReq::Accept | LmReq::Prep(_) => (Mat3A::IDENTITY, Vec3A::ZERO),
        },
    )
}

/// `solve_bvp_with` for a segment-stepped forward model with copyable state `S`.
pub fn solve_bvp_stepped<S: Clone>(
    initial: S,
    step_segment: &mut dyn FnMut(&mut S, AirControls, u32) -> (Mat3A, Vec3A),
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    diff: f32,
) -> (Vec<AirControls>, f32, f32) {
    solve_bvp_stepped_bounded(
        initial,
        step_segment,
        rot_end,
        omega_end,
        ticks,
        prior,
        diff,
        None,
    )
}

/// `solve_bvp_stepped` with optional per-parameter `(lo, hi)` bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_bvp_stepped_bounded<S: Clone>(
    initial: S,
    step_segment: &mut SegmentStepper<'_, S>,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    diff: f32,
    bounds: Option<&[(f32, f32)]>,
) -> (Vec<AirControls>, f32, f32) {
    let (mut cur, mut cand) = (
        Vec::with_capacity(ticks.len()),
        Vec::with_capacity(ticks.len()),
    );
    run_lm(
        prior,
        (rot_end, omega_end),
        (diff, bounds),
        STEPPED_LM,
        |req| match req {
            LmReq::Eval(u) => {
                cand.clear();
                let (mut st, mut out) = (initial.clone(), (Mat3A::IDENTITY, Vec3A::ZERO));
                for (i, &tk) in ticks.iter().enumerate() {
                    cand.push(st.clone());
                    out = step_segment(&mut st, ac_slice(&u[i * 3..]), tk);
                }
                out
            }
            LmReq::Accept => {
                std::mem::swap(&mut cur, &mut cand);
                (Mat3A::IDENTITY, Vec3A::ZERO)
            }
            LmReq::Prep(_) => (Mat3A::IDENTITY, Vec3A::ZERO),
            LmReq::Col(j, up) => {
                let (mut st, mut res) = (cur[j].clone(), (Mat3A::IDENTITY, Vec3A::ZERO));
                for (off, &tk) in ticks[j..].iter().enumerate() {
                    res = step_segment(&mut st, ac_slice(&up[(j + off) * 3..]), tk);
                }
                res
            }
        },
    )
}

macro_rules! gauss_flat {
    ($T:ty, $m:expr, $b:expr, $d:expr, $tol:expr, $ge:expr) => {{
        let (m, b, d) = ($m, $b, $d);
        for c in 0..d {
            let (mut piv, mut best) = (c, m[c * d + c].abs());
            for r in c + 1..d {
                let v = m[r * d + c].abs();
                if $ge(v, best) {
                    (best, piv) = (v, r);
                }
            }
            if !best.is_finite() || best < $tol {
                return false;
            }
            if piv != c {
                for k in c..d {
                    m.swap(c * d + k, piv * d + k);
                }
                b.swap(c, piv);
            }
            let (diag, pr) = (m[c * d + c], c * d);
            for r in c + 1..d {
                let (ro, f) = (r * d, m[r * d + c] / diag);
                for k in c + 1..d {
                    m[ro + k] -= f * m[pr + k];
                }
                b[r] -= f * b[c];
            }
        }
        for c in (0..d).rev() {
            let s: $T = (c + 1..d).map(|k| m[c * d + k] * b[k]).sum();
            let v = (b[c] - s) / m[c * d + c];
            if !v.is_finite() {
                return false;
            }
            b[c] = v;
        }
        true
    }};
}

tbl! {
    fn fill_normal(jac: &[[f32; 6]], clamped: &[bool], alpha: f32, a: &mut [f32], g: &mut [f32]) {
        let dim = jac.len();
        for p in 0..dim {
            for q in 0..dim { a[p * dim + q] = (0..6).map(|i| jac[p][i] * jac[q][i]).sum(); }
            a[p * dim + p] += alpha;
        }
        for (p, &cl) in clamped.iter().enumerate() {
            if !cl { continue; }
            for q in 0..dim { (a[p * dim + q], a[q * dim + p]) = (0.0, 0.0); }
            (a[p * dim + p], g[p]) = (1.0, 0.0);
        }
    }
    fn solve_lm_step(
        jac: &[[f32; 6]], g: &mut [f32], clamped: &[bool], alpha: f32, out: &mut [f32],
    ) -> bool {
        let dim = jac.len();
        if dim == 0 { return true; }
        if dim > 6 { return solve_woodbury_6(jac, g, clamped, alpha, out); }
        let mut a = [0.0f32; 36];
        fill_normal(jac, clamped, alpha, &mut a, g);
        if !solve_linear_flat(&mut a[..dim * dim], g, dim) || !g.iter().all(|d| d.is_finite()) {
            return false;
        }
        out.copy_from_slice(g);
        true
    }
    fn solve_woodbury_6(
        jac: &[[f32; 6]], g: &[f32], clamped: &[bool], alpha: f32, out: &mut [f32],
    ) -> bool {
        if !alpha.is_finite() || alpha <= 1e-12 { return false; }
        let (dim, a64) = (jac.len(), f64::from(alpha));
        let (mut m, mut rhs) = ([0.0f64; 36], [0.0f64; 6]);
        for r in 0..6 { m[r * 6 + r] = a64; }
        for p in (0..dim).filter(|&p| !clamped[p]) {
            let (jp, gp) = (jac[p], f64::from(g[p]));
            for r in 0..6 {
                let jpr = f64::from(jp[r]);
                rhs[r] += jpr * gp;
                for c in r..6 { m[r * 6 + c] += jpr * f64::from(jp[c]); }
            }
        }
        for r in 0..6 { for c in 0..r { m[r * 6 + c] = m[c * 6 + r]; } }
        if !gauss_flat!(f64, &mut m, &mut rhs, 6, 1e-15, |v: f64, b| v > b) { return false; }
        let inv = 1.0 / a64;
        for p in 0..dim {
            out[p] = if clamped[p] { 0.0 } else {
                let s: f64 = (0..6).map(|r| f64::from(jac[p][r]) * rhs[r]).sum();
                let v = ((f64::from(g[p]) - s) * inv) as f32;
                if !v.is_finite() { return false; }
                v
            };
        }
        true
    }
}

fn solve_linear_flat(m: &mut [f32], b: &mut [f32], dim: usize) -> bool {
    gauss_flat!(f32, m, b, dim, 1e-9, |v: f32, best| v.total_cmp(&best)
        != std::cmp::Ordering::Less)
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! cases {
        ($f:ident; $($($a:expr),+ => $w:expr);+ $(;)?) => { $(assert_eq!($f($($a),+), $w);)+ };
    }
    macro_rules! chk_true { ($($e:expr);+ $(;)?) => { $(assert!($e);)+ }; }
    macro_rules! blk { ($($t:tt)*) => { $($t)* }; }

    blk! {
        #[test] fn the_inverse_recovers_pure_inputs() {
            for c in [ac(0.7, 0.0, 0.0), ac(0.0, -0.4, 0.0), ac(0.0, 0.0, 1.0)] {
                let w1 = fly(Mat3A::IDENTITY, Vec3A::ZERO, &[(c, 1)]).1;
                let s = invert(Mat3A::IDENTITY, Vec3A::ZERO, w1, 1.0 / 120.0);
                chk_true!((s.pitch - c.pitch).abs() < 1e-3; (s.yaw - c.yaw).abs() < 1e-3;
                    (s.roll - c.roll).abs() < 1e-3);
            }
        }
        #[test] fn a_locked_pitch_has_no_effect_and_is_damped_in_full() {
            let r = Mat3A::from_rotation_z(0.4) * Mat3A::from_rotation_x(0.3);
            let w = Vec3A::new(0.5, -1.2, 0.8);
            let (s1, s0) = ([(ac(1.0, 0.4, -0.6), 12)], [(ac(0.0, 0.4, -0.6), 12)]);
            let (r5, w5) = fly(r, w, &[(ac(0.0, 0.4, -0.6), 5)]);
            chk_true!(fly_locked(r, w, &s1, 12) == fly(r, w, &s0);
                fly_locked(r, w, &s1, 5) == fly(r5, w5, &[(ac(1.0, 0.4, -0.6), 7)]));
            cases!(pitch_lock_ticks; 0.25 => 6; 0.3 => 0; 2.0 => 0);
            cases!(state_pitch_lock_ticks; 0.0, false, false => 0; 0.0, false, true => 36;
                0.25, false, false => 6; 0.3, false, true => 0);
        }
        #[test] fn the_span_solve_reaches_the_end_angular_velocity() {
            let (rot, s) =
                (Mat3A::from_quat(Quat::from_rotation_z(0.6)), Vec3A::new(0.5, -1.0, 2.0));
            let end = fly(rot, s, &[(ac(0.5, -0.3, 0.2), 8)]).1;
            let err = |it| (fly(rot, s, &[(solve_span(rot, s, end, 8, it), 8)]).1 - end).length();
            assert!(err(1) < err(0) && err(1) < 0.05);
        }
        #[test] fn persistence_needs_a_calibrated_magnitude_and_a_short_lag() {
            cases!(persistence; 0, 0.05, 0.05 => 0.0; 0, 0.25, 0.5 => 0.0;
                0, 0.05, 0.6 => 0.758; 2, 0.15, 0.95 => 0.642);
        }
        #[test] fn fly_locked_integrates_unclamped_omega_within_a_tick_like_rocketsim() {
            let w = Vec3A::new(-MAX_W, 0.0, 0.0);
            let ((rf, wf), (rh, wh)) = (fly(Mat3A::IDENTITY, w, &[(ac(0.0, 0.0, 1.0), 10)]),
                fly(Mat3A::IDENTITY, w, &[(ac(0.0, 0.0, 0.7), 10)]));
            chk_true!((wf.length() - MAX_W).abs() < 1e-4; (wh.length() - MAX_W).abs() < 1e-4;
                rotation_vector(rh, rf).length().to_degrees() > 0.3);
        }
        #[test] fn solve_bvp_leaves_upper_boundary_with_inward_fd() {
            let (re, we) = fly(Mat3A::IDENTITY, Vec3A::ZERO,
                &[(ac(0.4, -0.3, 0.5), 4), (ac(-0.2, 0.6, -0.4), 4)]);
            let (_, re_r, we_r) = solve_bvp(Mat3A::IDENTITY, Vec3A::ZERO, re, we, &[4, 4],
                &[ac(1.0, 1.0, 1.0); 2], 0);
            assert!(re_r.to_degrees() < 0.1 && we_r < 0.01);
        }
        #[test] fn solve_bvp_stepped_matches_solve_bvp_with() {
            let (rot, w) = (Mat3A::from_rotation_z(0.5), Vec3A::new(1.0, -2.0, 0.5));
            let (re, we) = fly(rot, w, &[(ac(0.6, -0.2, 0.8), 5), (ac(-0.3, 0.5, -0.6), 5)]);
            let prior = [AirControls::default(); 2];
            let mut fwd = |segs: &[Segment]| fly(rot, w, segs);
            let mut step = |s: &mut (Mat3A, Vec3A), c, n| { *s = fly(s.0, s.1, &[(c, n)]); *s };
            assert_eq!(solve_bvp_with(&mut fwd, re, we, &[5, 5], &prior),
                solve_bvp_stepped((rot, w), &mut step, re, we, &[5, 5], &prior, DIFF));
        }
        #[test] fn fly_locked_axes_matches_tick_start_axes() {
            let (rot, w) = (Mat3A::from_rotation_z(0.5), Vec3A::new(0.4, -1.2, 0.8));
            let segs = [(ac(0.5, -0.2, 0.7), 3), (ac(-0.3, 0.4, -0.5), 4)];
            let (axes, (r3, _)) =
                (fly_locked_axes(rot, w, &segs, 2), fly_locked(rot, w, &segs[..1], 2));
            chk_true!((axes.len(), axes[0]) == (7, (rot.x_axis, rot.z_axis));
                (axes[3].0 - r3.x_axis).length() < 1e-6; (axes[3].1 - r3.z_axis).length() < 1e-6);
        }
        #[test] fn solve_bvp_stepped_bounded_stays_in_active_half_space() {
            let mut step = |s: &mut (Mat3A, Vec3A), c: AirControls, n| {
                *s = fly(s.0, s.1, &[(ac(c.pitch.max(0.0), c.yaw, c.roll), n)]); *s
            };
            let mut t = (Mat3A::IDENTITY, Vec3A::ZERO);
            step(&mut t, ac(0.15, 0.2, -0.3), 4); step(&mut t, ac(0.75, -0.4, 0.5), 4);
            let b = [0, 1, 2, 0, 1, 2].map(|i| if i == 0 { (0.0, 1.0) } else { (-1.0, 1.0) });
            let (s, re, we) = solve_bvp_stepped_bounded((Mat3A::IDENTITY, Vec3A::ZERO),
                &mut step, t.0, t.1, &[4, 4], &[AirControls::default(); 2], 0.04, Some(&b));
            chk_true!(s.iter().all(|c| c.pitch >= 0.0); re.to_degrees() < 0.2; we < 0.02);
        }
        #[test] fn solve_woodbury_6_matches_dense_linear_solve() {
            let alpha = 1e-4f32;
            let rv: [f32; 6] = std::array::from_fn(|r| 0.05 * (1.3 * (r + 1) as f32).cos());
            let check = |dim: usize, mixed: bool| {
                let cl: Vec<_> = (0..dim).map(|p| mixed && (p % 3 == 1 || p == dim - 1)).collect();
                let jac: Vec<[f32; 6]> = (0..dim).map(|p| std::array::from_fn(|r| {
                    0.05 * (1.7 * (p + 1) as f32 + 0.9 * (r + 1) as f32).sin()
                        + 0.03 * (0.6 * (p * (r + 1)) as f32).cos()
                })).collect();
                let g: Vec<f32> = (0..dim).map(|p| -((0..6).map(|r| jac[p][r] * rv[r]).sum::<f32>()
                    + alpha * 0.3 * (2.1 * (p + 1) as f32).sin())).collect();
                let (mut da, mut db, mut got) =
                    (vec![0.0f32; dim * dim], g.clone(), vec![f32::NAN; dim]);
                fill_normal(&jac, &cl, alpha, &mut da, &mut db);
                assert!(solve_linear_flat(&mut da, &mut db, dim)
                    && solve_woodbury_6(&jac, &g, &cl, alpha, &mut got));
                let err = (0..dim).map(|p| {
                    if cl[p] { assert_eq!(got[p], 0.0); } (got[p] - db[p]).abs()
                }).fold(0.0f32, f32::max);
                assert!(err < 1e-4, "dim={dim} mixed={mixed} err={err}");
                let jtx: [f64; 6] = std::array::from_fn(|r| (0..dim).filter(|&p| !cl[p])
                    .map(|p| f64::from(jac[p][r]) * f64::from(got[p])).sum());
                for p in (0..dim).filter(|&p| !cl[p]) {
                    let lhs = (0..6).map(|r| f64::from(jac[p][r]) * jtx[r]).sum::<f64>()
                        + f64::from(alpha) * f64::from(got[p]);
                    assert!((lhs - f64::from(g[p])).abs() < 1e-7);
                }
            };
            for d in [9usize, 18, 30] { for m in [false, true] { check(d, m); } }
            let (jac, g, cl) = (vec![[1.0; 6]; 9], vec![0.5; 9], vec![true; 9]);
            let mut out = vec![1.0; 9];
            assert!(solve_woodbury_6(&jac, &g, &cl, alpha, &mut out) && out == [0.0f32; 9]);
            for bad in [0.0, -1e-2, 1e-13, f32::NAN, f32::INFINITY] {
                assert!(!solve_woodbury_6(&jac, &g, &cl, bad, &mut out));
            }
        }
    }
}
