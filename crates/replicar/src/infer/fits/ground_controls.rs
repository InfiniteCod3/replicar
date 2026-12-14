//! Continuous analog steer and throttle refinement for grounded intervals.

use glam::{Mat3A, Quat, Vec3A};
use rocketsim::{Arena, BallState, CarState};

use super::ground_timing::{
    FastPrefix, pack_quantized_ctrl, quantized_tape_eq, roll_fast_ground_mode,
};
use super::{FastEnv, FastRoll, SimBall, TickCtrl, seed_arena, step_arena};
use crate::fast_air::quantize_axis_byte;
use crate::fast_roll::ExactBallCache;
use crate::opt::{broyden_update_row_major, clamp_side, solve_small_f32};

const PARAMS: usize = 5;
const RESIDUALS: usize = 12 + PARAMS;
const MAX_CTRL_TICKS: usize = 32;
const MAX_CTRL_STATES: usize = MAX_CTRL_TICKS + 1;
const SKIP_COST: f32 = 0.10;
const FAST_SKIP_COST: f32 = 0.035;
const FAST_POLISH_MAX_ITERS: usize = 2;
const LM_EARLY_EXIT_PHYS: f32 = 0.010;
const LM_EARLY_EXIT_PHYS_SQ: f32 = 5e-5;
const LM_MIN_REL_IMPROVEMENT: f32 = 0.03;
const CLIFF_EARLY_EXIT_PHYS: f32 = 0.06;
const CLIFF_PROBE_MARGIN: f32 = 0.08;
const FD_EPS: f32 = 0.08;
const MAX_ITERS: usize = 3;
const VEL_SCALE: f32 = 1.0 / 50.0;
const ROT_SCALE: f32 = 1.0 / 0.02;
const ANG_SCALE: f32 = 1.0 / 0.3;
const REG: [f32; PARAMS] = [0.06, 0.14, 0.06, 0.14, 0.35];
const BOUNDS: [f32; PARAMS] = [2.0, 1.5, 2.0, 1.5, 1.0];

pub(super) struct GroundTarget {
    pub(super) pos: Vec3A,
    pub(super) vel: Vec3A,
    pub(super) ang_vel: Vec3A,
    pub(super) rot: Option<Quat>,
    pub(super) pos_weight: f32,
    pub(super) known_tick: bool,
}

// (r, obj, phys, on_ground, all_on_ground, min_v_fwd, max_v_fwd, end_vel, end_fwd)
struct Eval(
    [f32; RESIDUALS],
    f32,
    f32,
    bool,
    bool,
    f32,
    f32,
    Vec3A,
    Vec3A,
);
#[derive(Default)]
struct FdJac(
    [[f32; PARAMS]; RESIDUALS],
    [bool; PARAMS],
    [bool; PARAMS],
    i8,
);

/// Exact geodesic rotation error vector (`rot_mat` -> `target`) in radians, NaN-safe everywhere.
pub(super) fn rot_err_vec(rot_mat: &Mat3A, target: Option<Quat>) -> Vec3A {
    let Some(tq) = target else { return Vec3A::ZERO };
    let q = Quat::from_mat3a(rot_mat).conjugate() * tq;
    let s = if q.w < 0.0 { -1.0 } else { 1.0 };
    let (v, w) = (Vec3A::new(q.x, q.y, q.z) * s, q.w * s);
    let vl = v.length();
    if vl > 1e-7 {
        v * (2.0 * vl.atan2(w) / vl)
    } else {
        v * 2.0
    }
}

#[inline]
fn step_stats(st: &CarState, upd_vf: bool, ag: &mut bool, mn: &mut f32, mx: &mut f32) {
    *ag &= st.is_on_ground();
    if upd_vf {
        let vf = st.phys.vel.dot(st.phys.rot_mat.x_axis);
        (*mn, *mx) = (mn.min(vf), mx.max(vf));
    }
}

#[inline]
fn build_eval(
    end: CarState,
    (ag, mnv, mxv): (bool, f32, f32),
    t: &GroundTarget,
    p: &[f32; PARAMS],
) -> Option<Eval> {
    let (rp, rv, rr, ra) = (
        (end.phys.pos - t.pos) * t.pos_weight,
        (end.phys.vel - t.vel) * VEL_SCALE,
        rot_err_vec(&end.phys.rot_mat, t.rot) * ROT_SCALE,
        (end.phys.ang_vel - t.ang_vel) * ANG_SCALE,
    );
    let mut r = [0.0f32; RESIDUALS];
    for (k, v) in [rp, rv, rr, ra].into_iter().enumerate() {
        (r[k * 3], r[k * 3 + 1], r[k * 3 + 2]) = (v.x, v.y, v.z);
    }
    for j in 0..PARAMS {
        r[12 + j] = REG[j] * p[j];
    }
    r.iter().all(|v| v.is_finite()).then(|| {
        Eval(
            r,
            r.iter().map(|v| v * v).sum(),
            rp.length() + rv.length() + rr.length() + ra.length(),
            end.is_on_ground(),
            ag,
            mnv,
            mxv,
            end.phys.vel,
            end.phys.rot_mat.x_axis,
        )
    })
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

#[inline]
fn apply_params(base: &[TickCtrl], p: &[f32; PARAMS], out: &mut [TickCtrl]) {
    let inv_n = 1.0 / (base.len() as f32);
    for (k, (b, o)) in base.iter().zip(out.iter_mut()).enumerate() {
        let u = 2.0 * (k as f32 + 0.5) * inv_n - 1.0;
        let p2 = 1.5 * u * u - 0.5;
        o.steer = (b.steer + p[0] + p[1] * u + p[4] * p2).clamp(-1.0, 1.0);
        o.throttle = (b.throttle + p[2] + p[3] * u).clamp(-1.0, 1.0);
        (o.handbrake, o.boost) = (b.handbrake, b.boost);
    }
}

struct CtrlSim<'a, 'b> {
    ball: BallState,
    nb: bool,
    st: CarState,
    v0: f32,
    tick: u64,
    tgt: &'a GroundTarget,
    fe: &'a FastEnv,
    sb: &'a mut SimBall<'b>,
    allow_b: bool,
}

impl CtrlSim<'_, '_> {
    #[inline]
    fn eval_bullet<const P: bool>(&mut self, buf: &[TickCtrl], p: &[f32; PARAMS]) -> Option<Eval> {
        seed_arena(
            self.sb.scratch,
            self.nb.then_some(self.ball),
            self.st,
            self.tick,
        );
        let (mut ag, mut mn, mut mx, n) = (self.st.is_on_ground(), self.v0, self.v0, buf.len());
        for (k, c) in buf.iter().enumerate() {
            step_arena::<P>(self.sb.scratch, c.to_car_controls(false));
            step_stats(
                self.sb.scratch.get_car_state(0),
                k + 1 < n,
                &mut ag,
                &mut mn,
                &mut mx,
            );
        }
        build_eval(*self.sb.scratch.get_car_state(0), (ag, mn, mx), self.tgt, p)
    }
    #[inline]
    fn eval_fast<const P: bool>(&mut self, buf: &[TickCtrl], p: &[f32; PARAMS]) -> Option<Eval> {
        let (mut ag, mut mn, mut mx, n) = (self.st.is_on_ground(), self.v0, self.v0, buf.len());
        let end = roll_fast_ground_mode::<P>(self.fe.init?, self.fe, self.sb, buf, |k, st| {
            step_stats(st, k + 1 < n, &mut ag, &mut mn, &mut mx);
        })?;
        build_eval(end.into_state(), (ag, mn, mx), self.tgt, p)
    }
    #[inline]
    fn eval_buf<const P: bool>(
        &mut self,
        buf: &[TickCtrl],
        p: &[f32; PARAMS],
    ) -> Option<(Eval, bool)> {
        if let Some(res) = self.eval_fast::<P>(buf, p) {
            return Some((res, true));
        }
        self.allow_b
            .then(|| self.eval_bullet::<P>(buf, p).map(|r| (r, false)))
            .flatten()
    }

    fn build_fd_jacobian(
        &mut self,
        base: &[TickCtrl],
        cur_tape: &[TickCtrl],
        cur_res: &Eval,
        p: &[f32; PARAMS],
        active: [bool; PARAMS],
    ) -> Option<FdJac> {
        #[derive(Clone, Copy)]
        enum FdBase {
            Uninit,
            Fast([f32; 12]),
            Bullet([f32; 12]),
            Exact,
        }
        let (mut probe_arr, mut pbase) = ([TickCtrl::ZERO; MAX_CTRL_TICKS], FdBase::Uninit);
        let ptape = &mut probe_arr[..base.len()];
        let mut fd = FdJac::default();
        let (cur_tsat, mut any_col) = (throttle_saturated_dir(cur_res, cur_tape), false);
        for j in 0..PARAMS {
            if !active[j] {
                fd.1[j] = true;
                continue;
            }
            let (mut cstep, mut ptry) = (0.0f32, *p);
            for dir in [1.0f32, -1.0f32] {
                let mut pt = *p;
                pt[j] = (p[j] + dir * FD_EPS).clamp(-BOUNDS[j], BOUNDS[j]);
                let step = pt[j] - p[j];
                if step.abs() < 1e-3 {
                    continue;
                }
                apply_params(base, &pt, ptape);
                let md = ptape.iter().zip(cur_tape).fold(0.0f32, |m, (a, b)| {
                    m.max(
                        (a.steer - b.steer)
                            .abs()
                            .max((a.throttle - b.throttle).abs()),
                    )
                });
                if md >= 0.02 && !quantized_tape_eq(ptape, cur_tape) {
                    (cstep, ptry) = (step, pt);
                    break;
                }
            }
            if cstep == 0.0 {
                fd.1[j] = true;
                continue;
            }
            if (j == 2 || j == 3)
                && cur_tsat != 0
                && throttle_saturated_dir(cur_res, ptape) == cur_tsat
            {
                (fd.0[12 + j][j], fd.1[j], fd.2[j], fd.3, any_col) =
                    (REG[j], true, true, cur_tsat, true);
                continue;
            }
            if matches!(pbase, FdBase::Uninit) {
                let amort = self.fe.init.is_some() || active[j + 1..].iter().any(|&a| a);
                pbase = if amort && let Some((pb, uf)) = self.eval_buf::<true>(cur_tape, p) {
                    let mut r12 = [0.0f32; 12];
                    r12.copy_from_slice(&pb.0[..12]);
                    if uf {
                        FdBase::Fast(r12)
                    } else {
                        FdBase::Bullet(r12)
                    }
                } else {
                    FdBase::Exact
                };
            }
            let col_eval: Option<(Eval, &[f32])> = match pbase {
                FdBase::Fast(ref br) => {
                    if let Some(tr) = self.eval_fast::<true>(ptape, &ptry) {
                        Some((tr, br.as_slice()))
                    } else if self.allow_b {
                        self.eval_buf::<false>(ptape, &ptry)
                            .map(|(tr, _)| (tr, &cur_res.0[..12]))
                    } else {
                        None
                    }
                }
                FdBase::Bullet(ref br) => self
                    .eval_bullet::<true>(ptape, &ptry)
                    .map(|tr| (tr, br.as_slice())),
                FdBase::Exact | FdBase::Uninit => self
                    .eval_buf::<false>(ptape, &ptry)
                    .map(|(tr, _)| (tr, &cur_res.0[..12])),
            };
            let Some((try_res, ref_r)) = col_eval else {
                fd.1[j] = true;
                continue;
            };
            let (inv_s, mut col_nz) = (1.0 / cstep, false);
            for i in 0..12 {
                let d = (try_res.0[i] - ref_r[i]) * inv_s;
                fd.0[i][j] = d;
                col_nz |= d != 0.0;
            }
            if !col_nz {
                for i in 0..12 {
                    fd.0[i][j] = 0.0;
                }
                fd.1[j] = true;
            }
            (fd.0[12 + j][j], any_col) = (REG[j], true);
        }
        any_col.then_some(fd)
    }

    fn eval_cliff_probe(
        &mut self,
        pfx: &mut FastPrefix<MAX_CTRL_STATES, true>,
        ps: &[(bool, f32, f32)],
        cand: &[TickCtrl],
        split: usize,
    ) -> Option<Eval> {
        let fres = (pfx.count > split)
            .then(|| {
                let mut r =
                    FastRoll::from_prefix(pfx.car(split), &pfx.pos[..=split], pfx.using_exact);
                let ((mut ag, mut mn, mut mx), mut ok, n) = (ps[split], true, cand.len());
                for (k, c) in cand.iter().enumerate().skip(split) {
                    let we = r.using_exact;
                    if let Err(bf) =
                        r.step::<true>(self.fe, self.sb, k + 1, c.to_car_controls(false))
                    {
                        if bf && !we {
                            pfx.clear();
                        }
                        ok = false;
                        break;
                    }
                    step_stats(r.car.state(), k + 1 < n, &mut ag, &mut mn, &mut mx);
                }
                ok.then(|| (r.car.into_state(), ag, mn, mx))
            })
            .flatten();
        if let Some((end, ag, mn, mx)) = fres {
            build_eval(end, (ag, mn, mx), self.tgt, &[0.0; PARAMS])
        } else if self.allow_b {
            self.eval_bullet::<true>(cand, &[0.0; PARAMS])
        } else {
            None
        }
    }
}

struct CliffAcc<'a>(bool, f32, f32, Option<Eval>, &'a mut [TickCtrl]);

impl CliffAcc<'_> {
    fn try_accept(
        &mut self,
        sim: &mut CtrlSim<'_, '_>,
        tape: &[TickCtrl],
        (rat, pd, od): (f32, f32, f32),
    ) {
        let lim = self.3.as_ref().map_or(self.2 - od, |b| b.1 - 1e-4);
        if let Some((e, _)) = sim.eval_buf::<false>(tape, &[0.0; PARAMS])
            && e.3 == self.0
            && e.2 < self.1 * rat
            && e.2 < self.1 - pd
            && e.1 < lim
        {
            self.4.copy_from_slice(tape);
            self.3 = Some(e);
        }
    }
    fn done(&self) -> bool {
        self.3.as_ref().is_some_and(|b| b.2 < CLIFF_EARLY_EXIT_PHYS)
    }
}

/// Out-of-line braking-cliff seed and 1-tick throttle-step search with probe [`FastPrefix`] reuse.
#[inline(never)]
fn search_braking_cliff(
    sim: &mut CtrlSim<'_, '_>,
    acc: &mut CliffAcc<'_>,
    orig: &[TickCtrl],
    alt_val: f32,
    cand: &mut [TickCtrl],
) {
    const MAX_SEEN: usize = 192;
    let n = orig.len();
    let (mut seen, mut hashes, mut bthr) = (
        [[0u8; MAX_CTRL_TICKS]; MAX_SEEN],
        [0u64; MAX_SEEN],
        [0u8; MAX_CTRL_TICKS],
    );
    for (k, c) in orig.iter().enumerate() {
        bthr[k] = quantize_axis_byte(c.throttle);
    }
    (seen[0], hashes[0]) = (bthr, hash_bytes(&bthr[..n]));
    let (mut slen, mut cthr) = (1usize, [0u8; MAX_CTRL_TICKS]);
    let mut mark = |thr: &[u8; MAX_CTRL_TICKS]| {
        let h = hash_bytes(&thr[..n]);
        if (0..slen).any(|i| hashes[i] == h && seen[i][..n] == thr[..n]) {
            return false;
        }
        if slen < MAX_SEEN {
            (seen[slen], hashes[slen], slen) = (*thr, h, slen + 1);
        }
        true
    };
    for &val in &[alt_val, 0.0f32] {
        cand.copy_from_slice(orig);
        let qv = quantize_axis_byte(val);
        for (k, c) in cand.iter_mut().enumerate() {
            (c.throttle, cthr[k]) = (val, qv);
        }
        if mark(&cthr) {
            acc.try_accept(sim, cand, (0.78, 0.25, 0.15));
            if acc.done() {
                return;
            }
        }
    }
    if n < 2 {
        return;
    }

    let mut pfx = FastPrefix::<MAX_CTRL_STATES, true>::new();
    let mut ps = [(false, 0.0f32, 0.0f32); MAX_CTRL_STATES];
    let (mut top_obj, mut top_seq, mut top_buf, mut seq_ctr) = (
        [f32::INFINITY; 2],
        [usize::MAX; 2],
        [[TickCtrl::ZERO; MAX_CTRL_TICKS]; 2],
        0usize,
    );
    let has_nz = orig.iter().any(|c| c.throttle.abs() > 0.05);
    let has_opp = orig.iter().any(|c| c.throttle * alt_val < -0.05);
    let mut pairs = [(Some(alt_val), None), (None, None), (None, None)];
    let mut np = 1;
    if has_nz {
        (pairs[np], np) = ((Some(0.0), None), np + 1);
    }
    if has_opp {
        (pairs[np], np) = ((Some(alt_val), Some(0.0)), np + 1);
    }
    'search: for &(va, vb) in &pairs[..np] {
        let (qa, qb) = (va.map(quantize_axis_byte), vb.map(quantize_axis_byte));
        for sa in [false, true] {
            if acc.done() {
                break 'search;
            }
            let (vp, qp, vs, qs) = if sa {
                (va, qa, vb, qb)
            } else {
                (vb, qb, va, qa)
            };
            pfx.clear();
            if let Some(mut r) = FastRoll::new(sim.fe, sim.sb) {
                pfx.set_root(r.car, r.pos[0], r.using_exact);
                ps[0] = (sim.st.is_on_ground(), sim.v0, sim.v0);
                for (k, &oc) in orig[..n - 1].iter().enumerate() {
                    let mut c = oc;
                    if let Some(v) = vp {
                        c.throttle = v;
                    }
                    let we = r.using_exact;
                    if let Err(bf) = r.step::<true>(sim.fe, sim.sb, k + 1, c.to_car_controls(false))
                    {
                        if bf && !we {
                            pfx.clear();
                        }
                        break;
                    }
                    let (step, st) = (k + 1, r.car.state());
                    let mut s = ps[k];
                    step_stats(st, true, &mut s.0, &mut s.1, &mut s.2);
                    ps[step] = s;
                    pfx.write_step(
                        step,
                        pack_quantized_ctrl(c),
                        r.car,
                        st.phys.pos,
                        r.using_exact,
                    );
                }
            }
            for split in 1..n {
                cand.copy_from_slice(orig);
                for (k, c) in cand.iter_mut().enumerate() {
                    let (v, q) = if k < split { (vp, qp) } else { (vs, qs) };
                    if let Some(val) = v {
                        (c.throttle, cthr[k]) = (val, q.unwrap_or(bthr[k]));
                    } else {
                        cthr[k] = bthr[k];
                    }
                }
                if !mark(&cthr) {
                    continue;
                }
                let seq = seq_ctr;
                seq_ctr += 1;
                if let Some(pr) = sim.eval_cliff_probe(&mut pfx, &ps, cand, split)
                    && pr.3 == acc.0
                    && pr.2 < acc.1 * 0.75 + CLIFF_PROBE_MARGIN
                    && pr.2 < acc.1 - 0.30 + CLIFF_PROBE_MARGIN
                {
                    if pr.2 < CLIFF_EARLY_EXIT_PHYS + CLIFF_PROBE_MARGIN {
                        acc.try_accept(sim, cand, (0.75, 0.30, 0.20));
                        if acc.done() {
                            break 'search;
                        }
                    } else if pr.1 < top_obj[0] {
                        (top_obj[1], top_seq[1]) = (top_obj[0], top_seq[0]);
                        let (a, b) = top_buf.split_at_mut(1);
                        b[0][..n].copy_from_slice(&a[0][..n]);
                        (top_obj[0], top_seq[0]) = (pr.1, seq);
                        top_buf[0][..n].copy_from_slice(cand);
                    } else if pr.1 < top_obj[1] {
                        (top_obj[1], top_seq[1]) = (pr.1, seq);
                        top_buf[1][..n].copy_from_slice(cand);
                    }
                }
            }
        }
    }
    if !acc.done() {
        for slot in if top_seq[1] < top_seq[0] {
            [1, 0]
        } else {
            [0, 1]
        } {
            if top_obj[slot].is_finite() {
                acc.try_accept(sim, &top_buf[slot][..n], (0.75, 0.30, 0.20));
            }
        }
    }
}

fn normal_eq(
    jac: &[[f32; PARAMS]; RESIDUALS],
    r: &[f32; RESIDUALS],
) -> ([[f32; PARAMS]; PARAMS], [f32; PARAMS]) {
    let (mut h, mut g) = ([[0.0f32; PARAMS]; PARAMS], [0.0f32; PARAMS]);
    for i in 0..RESIDUALS {
        let ri = r[i];
        for j in 0..PARAMS {
            let jij = jac[i][j];
            if jij != 0.0 {
                g[j] += jij * ri;
                for k in j..PARAMS {
                    h[j][k] += jij * jac[i][k];
                }
            }
        }
    }
    for j in 0..PARAMS {
        for k in 0..j {
            h[j][k] = h[k][j];
        }
    }
    (h, g)
}

/// Refines `tape`'s `steer` and `throttle` in place using hoisted `fe`.
pub(super) fn refine_ground_controls_with_fast(
    (scratch, ball_parked, exact_ball): (&mut Arena, &mut bool, Option<&mut ExactBallCache>),
    (ball, nb): (BallState, bool),
    (st, tick, base_phys): (CarState, u64, f32),
    tgt: &GroundTarget,
    tape: &mut [TickCtrl],
    fe: &FastEnv,
) -> bool {
    let n = tape.len();
    let skip_cost = if fe.init.is_some() {
        FAST_SKIP_COST
    } else {
        SKIP_COST
    };
    if !(2..=MAX_CTRL_TICKS).contains(&n) || !base_phys.is_finite() || base_phys <= skip_cost {
        return false;
    }
    let fast_polish = fe.init.is_some() && base_phys <= SKIP_COST;
    let max_iters = if fast_polish {
        FAST_POLISH_MAX_ITERS
    } else {
        MAX_ITERS
    };
    let all_boost = tape.iter().all(|c| c.boost);
    let active = [
        true,
        n >= 4,
        !all_boost,
        !all_boost && n >= 4 && tgt.known_tick,
        n >= 8 && tgt.known_tick,
    ];

    let mut bufs = [[TickCtrl::ZERO; MAX_CTRL_TICKS]; 5];
    bufs[0][..n].copy_from_slice(tape);
    let [base_a, work_a, cur_a, cand_a, best_a] = &mut bufs;
    let (base, work, cur_tape, cand, best_buf) = (
        &mut base_a[..n],
        &mut work_a[..n],
        &mut cur_a[..n],
        &mut cand_a[..n],
        &mut best_a[..n],
    );

    let can_b = st.is_boosting || tape.iter().any(|c| c.boost);
    let mut local_bc;
    let bc = match exact_ball {
        Some(c) if c.matches(&ball, nb, n) => c,
        _ => {
            local_bc = ExactBallCache::new(scratch, &st, ball, n, nb, can_b, false);
            &mut local_bc
        }
    };
    let sb = &mut SimBall::new(scratch, ball_parked, bc);
    let v0 = st.phys.vel.dot(st.phys.rot_mat.x_axis);
    let mut sim = CtrlSim {
        ball,
        nb,
        st,
        v0,
        tick,
        tgt,
        fe,
        sb,
        allow_b: !fast_polish,
    };

    let mut p = [0.0f32; PARAMS];
    let Some((base_res, _)) = sim.eval_buf::<false>(base, &p) else {
        return false;
    };
    let (base_gnd, base_obj, start_phys, mut cur_res) =
        (base_res.3, base_res.1, base_res.2, base_res);
    cur_tape.copy_from_slice(base);

    if !all_boost && !fast_polish {
        let dv = (tgt.vel - cur_res.7).dot(cur_res.8);
        let alt = if (v0 > 120.0 && dv < -50.0)
            || (v0 < -120.0 && dv < -50.0 && tape.iter().any(|c| c.throttle > 0.0))
        {
            Some(-1.0f32)
        } else if (v0 < -120.0 && dv > 50.0)
            || (v0 > 120.0 && dv > 50.0 && tape.iter().any(|c| c.throttle < 0.0))
        {
            Some(1.0f32)
        } else {
            None
        };
        if let Some(av) = alt {
            let mut acc = CliffAcc(base_gnd, start_phys, cur_res.1, None, best_buf);
            search_braking_cliff(&mut sim, &mut acc, tape, av, cand);
            if let Some(res) = acc.3 {
                base.copy_from_slice(best_buf);
                cur_tape.copy_from_slice(best_buf);
                cur_res = res;
            }
        }
    }

    let (mut lambda, mut fd, mut is_broy, mut iter) = (1e-2f32, None::<FdJac>, false, 0usize);
    'outer: while iter < max_iters {
        if cur_res.2 < LM_EARLY_EXIT_PHYS
            || cur_res.0[..12].iter().map(|v| v * v).sum::<f32>() < LM_EARLY_EXIT_PHYS_SQ
        {
            break;
        }
        if fd.is_none() {
            let Some(nfd) = sim.build_fd_jacobian(base, cur_tape, &cur_res, &p, active) else {
                break;
            };
            (fd, is_broy) = (Some(nfd), false);
        }
        let fd_ref = fd.as_mut().unwrap();
        let (h, g) = normal_eq(&fd_ref.0, &cur_res.0);
        let (prev_lam, can_ref, mut accepted, mut ref_fd) =
            (lambda, iter + 1 < max_iters, false, false);
        for trial in 0..3 {
            let (mut a, mut rhs) = (h, [0.0f32; PARAMS]);
            for j in 0..PARAMS {
                if active[j] {
                    (a[j][j], rhs[j]) = (a[j][j] + lambda * h[j][j].max(1e-3), -g[j]);
                } else {
                    a[j][j] = 1.0;
                }
            }
            let Some(delta) = solve_small_f32(a, rhs, PARAMS, 1e-10) else {
                if is_broy && can_ref {
                    (fd, is_broy, ref_fd) = (None, false, true);
                    break;
                }
                lambda = (lambda * 8.0).min(1e3);
                continue;
            };
            let mut p_new = p;
            for j in 0..PARAMS {
                if active[j] {
                    p_new[j] = (p[j] + delta[j]).clamp(-BOUNDS[j], BOUNDS[j]);
                }
            }
            apply_params(base, &p_new, work);
            let same_q = quantized_tape_eq(work, cur_tape);
            if !same_q
                && let Some((nr, _)) = sim.eval_buf::<false>(work, &p_new)
                && nr.3 == base_gnd
                && nr.1 < cur_res.1 - 1e-5
            {
                let (cobj, ared, mut s, mut sn2) =
                    (cur_res.1, cur_res.1 - nr.1, [0.0f32; PARAMS], 0.0f32);
                for j in 0..PARAMS {
                    s[j] = p_new[j] - p[j];
                    sn2 += s[j] * s[j];
                }
                if nr.2 < LM_EARLY_EXIT_PHYS
                    || ared < cobj * LM_MIN_REL_IMPROVEMENT
                    || sn2.sqrt() < 0.015
                    || iter + 1 >= max_iters
                {
                    cur_res = nr;
                    cur_tape.copy_from_slice(work);
                    break 'outer;
                }
                let axes = [
                    !fd_ref.1[0] || !fd_ref.1[1] || !fd_ref.1[4],
                    !fd_ref.1[2] || !fd_ref.1[3],
                ];
                let kinked = clamp_status_changed(cur_tape, work, base, &p, &s, axes);
                let sat_chg = fd_ref.3 != 0 && throttle_saturated_dir(&nr, work) != fd_ref.3;
                let unv = (0..PARAMS).any(|j| fd_ref.1[j] && !fd_ref.2[j] && s[j].abs() > 1e-4);
                let r_old = cur_res.0;
                (p, cur_res, lambda, accepted) = (p_new, nr, (lambda * 0.4).max(1e-5), true);
                cur_tape.copy_from_slice(work);
                let pred = predicted_reduction(&fd_ref.0, &r_old, &s);
                let ok_b =
                    !kinked && !sat_chg && !unv && pred > 1e-9 && ared > 0.25 * pred && sn2 > 1e-10;
                is_broy = ok_b
                    && broyden_update_row_major::<PARAMS, RESIDUALS, 12>(
                        &mut fd_ref.0,
                        &s,
                        &fd_ref.1,
                        &r_old,
                        &cur_res.0,
                    );
                if !is_broy {
                    fd = None;
                }
                break;
            }
            if is_broy && can_ref && (same_q || trial >= 1) {
                (fd, is_broy, ref_fd) = (None, false, true);
                break;
            }
            lambda = (lambda * 8.0).min(1e3);
        }
        if ref_fd {
            (lambda, iter) = (prev_lam, iter + 1);
            continue;
        }
        if !accepted {
            break;
        }
        iter += 1;
    }

    let (min_od, min_pd, max_pr) = if fast_polish {
        (2e-5f32, 0.010f32, 0.90f32)
    } else {
        (1e-4f32, 0.03f32, 0.92f32)
    };
    let genuine = cur_res.2.is_finite()
        && cur_res.3 == base_gnd
        && cur_res.1 < base_obj - min_od
        && cur_res.2 < start_phys - min_pd
        && cur_res.2 < start_phys * max_pr;
    let bump_safe = start_phys <= 5.0 || cur_res.2 < start_phys * 0.60;
    let changed = cur_tape
        .iter()
        .zip(&*tape)
        .any(|(a, b)| (a.steer - b.steer).abs() > 1e-4 || (a.throttle - b.throttle).abs() > 1e-4);
    if !genuine || !bump_safe || !changed {
        return false;
    }
    tape.copy_from_slice(cur_tape);
    true
}

fn predicted_reduction(
    jac: &[[f32; PARAMS]; RESIDUALS],
    r_old: &[f32; RESIDUALS],
    s: &[f32; PARAMS],
) -> f32 {
    let mut pred = 0.0f32;
    for i in 0..12 {
        let js = (0..PARAMS).fold(0.0f32, |acc, j| acc + jac[i][j] * s[j]);
        pred -= js * (2.0 * r_old[i] + js);
    }
    for j in 0..PARAMS {
        let js = REG[j] * s[j];
        pred -= js * (2.0 * r_old[12 + j] + js);
    }
    pred
}

fn throttle_saturated_dir(res: &Eval, tape: &[TickCtrl]) -> i8 {
    if !res.4 {
        return 0;
    }
    if res.5 >= 1420.0
        && tape
            .iter()
            .all(|c| !c.throttle.is_nan() && quantize_axis_byte(c.throttle) > 135)
    {
        1
    } else if res.6 <= -1420.0
        && tape
            .iter()
            .all(|c| !c.throttle.is_nan() && quantize_axis_byte(c.throttle) < 121)
    {
        -1
    } else {
        0
    }
}

fn clamp_status_changed(
    prev: &[TickCtrl],
    next: &[TickCtrl],
    base: &[TickCtrl],
    p_old: &[f32; PARAMS],
    s: &[f32; PARAMS],
    ax: [bool; 2],
) -> bool {
    let inv_n = 1.0 / (prev.len() as f32);
    let kd = |pa: f32, na: f32, r: f32, d: f32| {
        let (ca, cb) = (clamp_side(pa, 1.0), clamp_side(na, 1.0));
        ca != cb || (ca != 0 && d.abs() > 1e-6 && r.abs() < 1.0 + FD_EPS)
    };
    for k in 0..prev.len() {
        let u = 2.0 * (k as f32 + 0.5) * inv_n - 1.0;
        let p2 = 1.5 * u * u - 0.5;
        let (r0, d0) = (
            base[k].steer + p_old[0] + p_old[1] * u + p_old[4] * p2,
            s[0] + s[1] * u + s[4] * p2,
        );
        let (r1, d1) = (base[k].throttle + p_old[2] + p_old[3] * u, s[2] + s[3] * u);
        if (ax[0] && kd(prev[k].steer, next[k].steer, r0, d0))
            || (ax[1] && kd(prev[k].throttle, next[k].throttle, r1, d1))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use rocketsim::consts::ball::REST_Z;
    use rocketsim::{ActivationState, CarBodyConfig, GameMode, Team};

    use super::super::{prepare_ball_mode, test_mk_soccar, test_roll_arena};
    use super::*;
    use crate::fast_plane::{FastPlaneConfig, select_plane_for_pos};
    use crate::fast_roll::FastSurfaceCar as FastCar;
    use crate::testkit::{basis_from_up_and_fwd, load_soccar_meshes};

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    fn tc(throttle: f32, steer: f32) -> TickCtrl {
        TickCtrl::new(throttle, steer, false, false)
    }
    fn tgt_from(s: &CarState) -> GroundTarget {
        blk! { GroundTarget { pos: s.phys.pos, vel: s.phys.vel, ang_vel: s.phys.ang_vel, rot: Some(Quat::from_mat3a(&s.phys.rot_mat).normalize()), pos_weight: 1.0 / 3.0, known_tick: true } }
    }
    fn phys_err(s: &CarState, t: &GroundTarget) -> f32 {
        (s.phys.pos - t.pos).length() * t.pos_weight
            + (s.phys.vel - t.vel).length() * VEL_SCALE
            + rot_err_vec(&s.phys.rot_mat, t.rot).length() * ROT_SCALE
            + (s.phys.ang_vel - t.ang_vel).length() * ANG_SCALE
    }
    fn cgrid(p: Vec3A, r: Mat3A, v: Vec3A, b: f32) -> CarState {
        blk! { let mut s = CarState::DEFAULT; (s.phys.pos, s.phys.rot_mat, s.phys.vel, s.boost) = (p, r, v, b); s.set_contact_flags(true, [true; 4]); s }
    }

    #[test]
    fn rot_err_vec_zero_for_identity_and_exact_for_yaw() {
        blk! {
            let m0 = Mat3A::from_quat(Quat::IDENTITY); let e = rot_err_vec(&m0, Some(Quat::from_rotation_z(0.35)));
            assert!(rot_err_vec(&m0, Some(Quat::IDENTITY)).length() < 1e-6 && (e.length() - 0.35).abs() < 1e-5 && (e.z - 0.35).abs() < 1e-5);
        }
    }

    #[test]
    fn predicted_reduction_matches_quadratic_model_drop() {
        blk! {
            let mut jac = [[0.0f32; PARAMS]; RESIDUALS];
            for (i, r) in jac[..12].iter_mut().enumerate() { for (j, c) in r.iter_mut().enumerate() { *c = ((i * 3 + j + 1) as f32 * 0.41).sin() * 2.0; } }
            for j in 0..PARAMS { jac[12 + j][j] = REG[j]; }
            let (s, r0) = ([0.2, -0.15, 0.0, 0.3, -0.1], std::array::from_fn(|i| (i as f32 * 0.37).cos()));
            let mut rl = r0; for (i, row) in jac.iter().enumerate() { rl[i] += (0..PARAMS).map(|j| row[j] * s[j]).sum::<f32>(); }
            let n2 = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
            assert!((predicted_reduction(&jac, &r0, &s) - (n2(&r0) - n2(&rl))).abs() < 1e-5);
        }
    }

    #[test]
    fn clamp_status_changed_detects_hit_leave_and_boundary_push() {
        macro_rules! csc { ($($p:expr, $n:expr, $b:expr, $p2:expr, $s0:expr, $s2:expr, $ax:expr => $exp:expr;)*) => {{$(assert_eq!(clamp_status_changed(&[tc($p.0, $p.1); 2], &[tc($n.0, $n.1); 2], &[tc($b.0, $b.1); 2], &[0.0, 0.0, $p2, 0.0, 0.0], &[$s0, 0.0, $s2, 0.0, 0.0], $ax), $exp);)*}}; }
        csc! {
            (1.0, 0.2), (1.0, 0.5), (1.0, 0.2), 0.0, 0.3, 0.0, [true, true] => false;
            (0.5, 0.8), (0.5, 1.0), (0.5, 0.8), 0.0, 0.3, 0.0, [true, true] => true;
            (1.0, 0.2), (0.8, 0.2), (1.0, 0.2), 0.0, 0.0, -0.2, [true, true] => true;
            (1.0, 0.2), (0.8, 0.2), (1.0, 0.2), 0.0, 0.0, -0.2, [true, false] => false;
            (1.0, 0.2), (1.0, 0.5), (1.0, 0.2), 0.0, 0.3, 0.15, [true, true] => true;
            (1.0, 0.2), (1.0, 0.5), (1.0, 0.2), 0.2, 0.3, 0.1, [true, true] => false;
        }
    }

    #[test]
    fn throttle_saturated_dir_rejects_nan_throttle() {
        blk! {
            let mk = |mn, mx| Eval([0.0; RESIDUALS], 0.0, 0.0, true, true, mn, mx, Vec3A::ZERO, Vec3A::X);
            let (fwd, rev) = (mk(1500.0, 1600.0), mk(-1600.0, -1500.0));
            for (res, t, e) in [(&fwd, [tc(1.0, 0.0), tc(0.5, 0.0)], 1), (&rev, [tc(-1.0, 0.0), tc(-0.5, 0.0)], -1), (&fwd, [tc(1.0, 0.0), tc(f32::NAN, 0.0)], 0), (&rev, [tc(-1.0, 0.0), tc(f32::NAN, 0.0)], 0)] {
                assert_eq!(throttle_saturated_dir(res, &t), e);
            }
        }
    }

    #[test]
    fn refine_ground_controls_fast_mesh_matches_bullet_on_backwall() {
        blk! {
            if !load_soccar_meshes() { return; }
            let init = cgrid(Vec3A::new(1750.0, 5099.0, 520.0), basis_from_up_and_fwd(Vec3A::new(0.0, -1.0, 0.0), Vec3A::new(0.25, 0.0, 1.0)), Vec3A::new(200.0, 0.0, 900.0), 50.0);
            let (mut ra, mut fb_pos) = (test_mk_soccar(), BallState::DEFAULT); fb_pos.phys.pos = Vec3A::new(-3500.0, -4500.0, REST_Z); ra.set_ball_state(fb_pos); ra.sleep_ball();
            let st = test_roll_arena(&mut ra, init, [tc(1.0, 0.0).to_car_controls(false); 4]);
            let fe0 = FastEnv::new(&ra, &st, *ra.cars()[0].get_config()).init;
            assert!(select_plane_for_pos(st.phys.pos).is_none() && st.is_on_ground() && st.world_contact_normal().is_none() && matches!(fe0, Some(FastCar::Mesh(_))));
            const N: usize = 10;
            let cc = |c: TickCtrl| [c.to_car_controls(false); N];
            let (tgt, init_tape) = (tgt_from(&test_roll_arena(&mut ra, st, cc(tc(0.7, 0.25)))), [tc(1.0, 0.0); N]);
            let bp = phys_err(&test_roll_arena(&mut ra, st, cc(tc(1.0, 0.0))), &tgt); assert!(bp > SKIP_COST);
            macro_rules! rt { ($a:expr, $pk:expr, $b:expr, $nb:expr, $eb:expr) => {{ let ar = $a; let (fe, mut t) = (FastEnv::new(ar, &st, *ar.cars()[0].get_config()), init_tape); (refine_ground_controls_with_fast((ar, $pk, $eb), ($b, $nb), (st, 0, bp), &tgt, &mut t, &fe), t) }}; }
            let (mut ba, mut bpk, mut fb) = (test_mk_soccar(), false, fb_pos); (fb.activation_state, fb.deactivation_time) = (ActivationState::WantsDeactivation, 2.05);
            let (imp_b, tb) = rt!(&mut ba, &mut bpk, fb, true, None);
            let (mut ma, mut mpk) = (test_mk_soccar(), false); prepare_ball_mode(&mut ma, &mut mpk, None);
            let (imp_m, tm) = rt!(&mut ma, &mut mpk, fb_pos, false, None); assert!(imp_b && imp_m && mpk);
            let mut rb = BallState::DEFAULT; (rb.phys.pos, rb.phys.vel) = (Vec3A::new(1750.0, 4820.0, REST_Z), Vec3A::new(0.0, -5800.0, 0.0));
            let mut bc = ExactBallCache::new(&ma, &st, rb, N, true, false, false);
            let (imp_ball, tmb) = rt!(&mut ma, &mut mpk, rb, true, Some(&mut bc)); assert!(imp_ball == imp_b && bc.is_populated() && !mpk);
            for k in 0..N {
                assert_eq!((tmb[k].throttle.to_bits(), tmb[k].steer.to_bits()), (tm[k].throttle.to_bits(), tm[k].steer.to_bits()), "mesh+ball {k}");
                assert!((tm[k].throttle - tb[k].throttle).abs() < 0.02 && (tm[k].steer - tb[k].steer).abs() < 0.02, "mesh vs bullet {k}");
            }
            let mut err_of = |t: &[TickCtrl]| phys_err(&test_roll_arena(&mut ra, st, t.iter().map(|c| c.to_car_controls(false))), &tgt);
            let (em, eb) = (err_of(&tm), err_of(&tb)); assert!(em < bp * 0.25 && eb < bp * 0.25 && (em - eb).abs() < 0.05);
        }
    }

    #[test]
    fn refine_ground_controls_polishes_sub_skip_cost_only_with_fast_init() {
        blk! {
            const N: usize = 8;
            let (fcfg, init) = (FastPlaneConfig::for_config(CarBodyConfig::OCTANE), cgrid(Vec3A::new(0.0, 0.0, 17.01), Mat3A::IDENTITY, Vec3A::new(800.0, 0.0, 0.0), 40.0));
            let mut settler = FastCar::init(&init, &fcfg, true, None).unwrap();
            for _ in 0..4 { assert!(settler.step_tick(&fcfg, None, tc(0.5, 0.0).to_car_controls(false))); }
            let st = settler.into_state(); let fi = FastCar::init(&st, &fcfg, true, None).unwrap();
            let roll_exact = |thr: f32| { let (mut c, ctl) = (fi, tc(thr, 0.0).to_car_controls(false)); for _ in 0..N { assert!(c.step_tick(&fcfg, None, ctl)); } c.into_state() };
            let base_st = roll_exact(0.5);
            let (tgt, bp) = (1i32..=24).find_map(|b| { let t = tgt_from(&roll_exact(0.5 + b as f32 * (2.0 / 255.0))); let p = phys_err(&base_st, &t); (0.045..0.092).contains(&p).then_some((t, p)) }).unwrap();
            assert!(st.is_on_ground() && bp > FAST_SKIP_COST && bp < SKIP_COST);
            let mut va = Arena::new(GameMode::TheVoid); va.add_car(Team::Blue, CarBodyConfig::OCTANE);
            let (mut bpk, init_tape) = (true, [tc(0.5, 0.0); N]); let (mut t_no, mut t_fast) = (init_tape, init_tape);
            let mut run = |init, t: &mut [TickCtrl]| refine_ground_controls_with_fast((&mut va, &mut bpk, None), (BallState::DEFAULT, false), (st, 0, bp), &tgt, t, &FastEnv { cfg: fcfg, world: None, init });
            assert!(!run(None, &mut t_no) && t_no == init_tape && run(Some(fi), &mut t_fast));
            let mut chk = fi; for c in &t_fast { assert!(chk.step_tick(&fcfg, None, c.to_car_controls(false))); }
            assert!(phys_err(chk.state(), &tgt) < bp * 0.5);
        }
    }
}
