//! A jump from the ground and the dodge that follows it, fitted together.

use glam::Vec3A;
use replicar_format::FrameIndex;
use rocketsim::{Arena, CarControls, CarState};

use super::FastRoll;
use super::jump_timing::{JumpEntry, SHIFTS, control_entries_wide, controls_with, has_jump_entry};
use super::{
    DodgePlan, FitContext, FreeAirGuard, GroundFlip, PathBufs, ReleaseCfg, SchedOut, SimBall,
    all_counters, clamp_omega, ctl4, dodge_pitch_yaw, fresh_pvw, network_controls, pos_vel_err,
    raw_u8, refine_cancel, same_car, seed_arena, step_arena, wide_shift_bounds,
};
use crate::decode::NetworkCar;
use crate::fast_roll::{FastSurfaceCar as FastCar, MAX_FAST_BALL_STEPS};
use crate::infer::FitQuery;

const MAX_H: usize = 45;
const MAX_ST: usize = MAX_H + 1;
const MAX_SH: usize = 64;
const PRESS_EE: f32 = 1.5;
const SHIFT_EE: f32 = 0.8;

type Ctl4 = (f32, f32, bool, bool);
type FreshEntry = (usize, i64, Vec3A, Vec3A, Vec3A);
type Top2<K> = [Option<(K, f32, usize)>; 2];

#[inline]
fn jbit(mask: u64, idx: usize) -> bool {
    (mask & (1u64 << idx)) != 0
}

fn ins_top2<K: PartialEq + Copy>(top: &mut Top2<K>, seq: &mut usize, k: K, c: f32) {
    let s = *seq;
    *seq += 1;
    let cand = (k, c, s);
    match top[0] {
        None => top[0] = Some(cand),
        Some(t0) if c < t0.1 - 1e-4 => {
            if t0.0 != k {
                top[1] = Some(t0);
            }
            top[0] = Some(cand);
        }
        Some(t0) if t0.0 != k && top[1].is_none_or(|t1| c < t1.1 - 1e-4) => top[1] = Some(cand),
        _ => {}
    }
}

fn ord_top2<K: Copy>(mut top: Top2<K>) -> [Option<K>; 2] {
    if let (Some(a), Some(b)) = (top[0], top[1])
        && b.2 < a.2
    {
        top.swap(0, 1);
    }
    [top[0].map(|x| x.0), top[1].map(|x| x.0)]
}

#[derive(Clone, Copy)]
// (score_first, fit_first_tick, lo_u, hi_u, tb_u, pos_b, vel_b)
struct FirstErrSpec(bool, bool, usize, usize, usize, Vec3A, Vec3A);

impl FirstErrSpec {
    fn fill_prefix(self, states: &[CarState], out: &mut [f32; MAX_ST]) {
        if !self.0 {
            return;
        }
        if self.1 {
            let mut best = f32::INFINITY;
            for (s, st) in states.iter().enumerate() {
                if s >= self.2 && s <= self.3 {
                    best = best.min(pos_vel_err(st, self.5, self.6));
                }
                out[s] = best;
            }
        } else if self.4 < states.len() {
            out[self.4] = pos_vel_err(&states[self.4], self.5, self.6);
        }
    }
    fn init_after(self, pfx: &[f32; MAX_ST], sidx: usize) -> f32 {
        if !self.0 {
            0.0
        } else if self.1 || self.4 <= sidx {
            pfx[if self.1 { sidx } else { self.4 }]
        } else {
            f32::INFINITY
        }
    }
    fn record(self, step: usize, st: &CarState, acc: &mut f32) {
        if self.0 && self.1 && step >= self.2 && step <= self.3 {
            *acc = (*acc).min(pos_vel_err(st, self.5, self.6));
        } else if self.0 && !self.1 && step == self.4 {
            *acc = pos_vel_err(st, self.5, self.6);
        }
    }
}

#[derive(Clone, Copy)]
struct FlipTgt(usize, Vec3A, Vec3A, FirstErrSpec);

#[derive(Clone, Copy)]
enum StepKind {
    Mask(u64),
    Held(usize),
    Press(u64, usize, f32, f32),
}

impl StepKind {
    fn pre_steps(self, end_step: usize) -> usize {
        match self {
            Self::Mask(m) => (m.trailing_zeros() as usize).min(end_step),
            Self::Held(js) => js - 1,
            Self::Press(m, p, ..) => (m.trailing_zeros() as usize).min(p.saturating_sub(1)),
        }
    }
    fn ctrl(self, base: Ctl4, step: usize) -> CarControls {
        match self {
            Self::Mask(m) => ctl4(base, jbit(m, step - 1)),
            Self::Held(js) => ctl4(base, step >= js && step < js + 24),
            Self::Press(m, p, pitch, yaw) => {
                let mut c = ctl4(base, step + 1 != p && jbit(m, step - 1));
                if step == p {
                    (c.jump, c.pitch, c.yaw) = (true, pitch, yaw);
                }
                c
            }
        }
    }
    fn valid_before(self, s: usize, st: &CarState) -> bool {
        !matches!(self, Self::Held(js) if s == js && (!st.is_on_ground() || st.has_jumped))
    }
    fn valid_after(self, s: usize, st: &CarState) -> bool {
        !matches!(self, Self::Held(js) if s == js && !st.is_jumping)
    }
}

struct FlipSim<'a> {
    sb: SimBall<'a>,
    rc: ReleaseCfg,
    nj_p: PathBufs,
    nj_e: PathBufs,
    bufs: PathBufs,
    pfx_fe: [f32; MAX_ST],
    ctls: &'a [Ctl4],
    pitch: f32,
    yaw: f32,
}

impl<'a> FlipSim<'a> {
    fn build_path<const P: bool>(
        &mut self,
        kind: StepKind,
        end_s: usize,
        err: Option<FirstErrSpec>,
    ) -> bool {
        if matches!(kind, StepKind::Held(1)) && self.rc.st.prev_controls().jump {
            return false;
        }
        let pre = kind.pre_steps(end_s);
        let (b, rc) = (&mut self.bufs, &self.rc);
        b.clear_all();
        let nj = if P { &mut self.nj_p } else { &mut self.nj_e };
        if nj.ensure_nj::<P>(pre, &rc.st, self.ctls, &rc.fe, &mut self.sb) {
            b.car.extend_from_slice(&nj.car[..=pre]);
            b.fast.extend_from_slice(&nj.fast[..=pre]);
            let mut r = FastRoll::from_prefix(nj.fast[pre], &nj.pos[..=pre], nj.using_exact);
            let mut fp_ok = true;
            if pre == end_s {
                if !r.using_exact && !self.sb.check(&r.pos, end_s, &mut r.using_exact) {
                    nj.clear_all();
                    fp_ok = false;
                }
            } else {
                for step in (pre + 1)..=end_s {
                    if !kind.valid_before(step, r.car.state()) {
                        return false;
                    }
                    let (we, ctl) = (r.using_exact, kind.ctrl(self.ctls[step - 1], step));
                    if let Err(bf) = r.step::<P>(&rc.fe, &mut self.sb, step, ctl) {
                        if bf && !we {
                            nj.clear_all();
                        }
                        fp_ok = false;
                        break;
                    }
                    if !kind.valid_after(step, r.car.state()) {
                        return false;
                    }
                    b.car.push(*r.car.state());
                    b.fast.push(r.car);
                }
            }
            if fp_ok {
                (b.pos, b.using_exact, b.used_fast) = (r.pos, r.using_exact, true);
                if let Some(es) = err {
                    es.fill_prefix(&b.car, &mut self.pfx_fe);
                }
                return true;
            }
            b.clear_all();
        }
        b.car.push(rc.st);
        b.tick.push(rc.tick);
        if rc.nb {
            b.ball.push(rc.ball);
        }
        let sc = &mut *self.sb.scratch;
        seed_arena(sc, rc.nb.then_some(rc.ball), rc.st, rc.tick);
        for (idx, &c) in self.ctls[..end_s].iter().enumerate() {
            let s = idx + 1;
            if !kind.valid_before(s, sc.get_car_state(0)) {
                return false;
            }
            step_arena::<P>(sc, kind.ctrl(c, s));
            let next = *sc.get_car_state(0);
            if !kind.valid_after(s, &next) {
                return false;
            }
            b.car.push(next);
            b.tick.push(sc.tick_count());
            if rc.nb {
                b.ball.push(*sc.get_ball_state());
            }
        }
        if let Some(es) = err {
            es.fill_prefix(&b.car, &mut self.pfx_fe);
        }
        true
    }

    fn build_no_dodge<const P: bool>(&mut self, tgt: FlipTgt, mask: u64) -> f32 {
        assert!(self.build_path::<P>(StepKind::Mask(mask), tgt.0, Some(tgt.3)));
        pos_vel_err(&self.bufs.car[tgt.0], tgt.1, tgt.2) + tgt.3.init_after(&self.pfx_fe, tgt.0)
    }

    fn eval_release<const P: bool>(
        &mut self,
        tgt: FlipTgt,
        pre_m: u64,
        (rel, press): (usize, usize),
    ) -> Option<f32> {
        let s0 = tgt.3.init_after(&self.pfx_fe, rel - 1);
        let sfull = if tgt.3.0 { f32::INFINITY } else { 0.0 };
        let args = (
            rel,
            tgt.0,
            pre_m,
            Some((press, self.pitch, self.yaw)),
            s0,
            sfull,
        );
        let ctl = |s: usize| self.ctls[s - 1];
        let rec = |a: &mut f32, s, c: &CarState| tgt.3.record(s, c, a);
        let (end, acc) = self
            .bufs
            .roll_release::<P, _>(&mut self.sb, &self.rc, args, ctl, rec)?;
        let cost = pos_vel_err(&end, tgt.1, tgt.2) + acc;
        cost.is_finite().then_some(cost)
    }

    fn eval_press<const P: bool>(&mut self, tgt: FlipTgt, mask: u64, press: usize) -> f32 {
        if !self.bufs.car[press - 1].has_jumped {
            return f32::INFINITY;
        }
        let hb = self.bufs.car[press - 1].prev_controls().jump;
        if hb && !self.bufs.car[press - 2].has_jumped {
            return f32::INFINITY;
        }
        self.eval_release::<P>(tgt, mask, (if hb { press - 1 } else { press }, press))
            .unwrap_or(f32::INFINITY)
    }

    fn eval_triple<const P: bool>(
        &mut self,
        tgt: FlipTgt,
        (js, hl, pc): (usize, usize, usize),
    ) -> Option<f32> {
        if pc <= js + 1 || pc > tgt.0 {
            return None;
        }
        let rel = (js + hl).min(pc - 1);
        if rel <= js || !self.bufs.car[rel - 1].has_jumped {
            return None;
        }
        self.eval_release::<P>(tgt, ((1u64 << 24) - 1) << (js - 1), (rel, pc))
    }

    fn probe_shift_press(
        &mut self,
        tgt: FlipTgt,
        mask: u64,
        shift: i64,
        (plo, phi, ppref): (usize, usize, usize),
        (top_d, seq_c): (&mut Top2<(i64, i64)>, &mut usize),
    ) {
        let mut ep = |sim: &mut Self, p: usize| -> f32 {
            let c = sim.eval_press::<true>(tgt, mask, p);
            if c.is_finite() {
                ins_top2(top_d, seq_c, (shift, p as i64), c);
            }
            c
        };
        if phi - plo < 6 {
            for p in plo..=phi {
                let _ = ep(self, p);
            }
            return;
        }
        let (mut pd, mut pc) = ([false; MAX_ST], [f32::INFINITY; MAX_ST]);
        let cp = ep(self, ppref);
        (pc[ppref], pd[ppref]) = (cp, true);
        let mut sb = if cp.is_finite() { cp } else { f32::INFINITY };
        let in_r = |x: isize| x >= plo as isize && x <= phi as isize;
        for d in 1isize..=2 {
            for x in [ppref as isize - d, ppref as isize + d] {
                if in_r(x) && !pd[x as usize] {
                    let p = x as usize;
                    let c = ep(self, p);
                    (pc[p], pd[p]) = (c, true);
                    if c.is_finite() && c < sb {
                        sb = c;
                    }
                }
            }
        }
        if sb >= PRESS_EE {
            sweep_stride2_usize(plo, phi, ppref, &mut pd, &mut pc, |p| ep(self, p));
            return;
        }
        for dir in [-1isize, 1] {
            let (e, ex) = (ppref as isize + 2 * dir, ppref as isize + 3 * dir);
            if in_r(e) && in_r(ex) {
                let (e, ex, prev) = (e as usize, ex as usize, (e - dir) as usize);
                if !pd[ex] && pc[e].is_finite() && pc[e] <= sb + 1e-4 && pc[e] < pc[prev] - 1e-4 {
                    let c = ep(self, ex);
                    if c.is_finite() && c < sb {
                        sb = c;
                    }
                }
            }
        }
    }

    fn search_press(
        &mut self,
        tgt: FlipTgt,
        entries: &[JumpEntry],
        shift_order: &[i64],
        (t_a, act_start, min_s, max_s): (i64, i64, i64, i64),
    ) -> Option<(i64, i64, f32)> {
        let horizon = tgt.0;
        let (plo, phi) = (
            (act_start + min_s - t_a).max(2),
            (act_start + max_s - t_a).min(horizon as i64),
        );
        if plo > phi {
            return None;
        }
        let (plo_u, phi_u) = (plo as usize, phi as usize);
        let can_exit = |top0: Option<((i64, i64), f32, usize)>, bnd: f32, done: &[bool; MAX_SH]| {
            top0.is_some_and(|((bs, _), bc, _)| {
                bc < SHIFT_EE
                    && bnd.is_finite()
                    && bc < bnd - 5.0
                    && (bs <= min_s || done[(bs - 1 - min_s) as usize])
                    && (bs >= max_s || done[(bs + 1 - min_s) as usize])
            })
        };
        let (mut top_d, mut seq_c, mut bnd_p, mut bnd) =
            ([None; 2], 0usize, [None::<(i64, f32)>; 2], f32::INFINITY);
        let (mut seen_j, mut slen, mut sdone) = ([0u64; MAX_SH], 0usize, [false; MAX_SH]);

        for &shift in shift_order {
            sdone[(shift - min_s) as usize] = true;
            let mask = build_jump_mask(entries, t_a, shift, horizon);
            if seen_j[..slen].contains(&mask) {
                if can_exit(top_d[0], bnd, &sdone) {
                    break;
                }
                continue;
            }
            (seen_j[slen], slen) = (mask, slen + 1);
            let nd_cost = self.build_no_dodge::<true>(tgt, mask);
            if nd_cost.is_finite() {
                bnd = bnd.min(nd_cost);
                match bnd_p[0] {
                    None => bnd_p[0] = Some((shift, nd_cost)),
                    Some(n0) if nd_cost < n0.1 => {
                        (bnd_p[1], bnd_p[0]) = (Some(n0), Some((shift, nd_cost)))
                    }
                    Some(_) if bnd_p[1].is_none_or(|n1| nd_cost < n1.1) => {
                        bnd_p[1] = Some((shift, nd_cost))
                    }
                    _ => {}
                }
            }
            let ppref = (act_start + shift - t_a).clamp(plo, phi) as usize;
            self.probe_shift_press(
                tgt,
                mask,
                shift,
                (plo_u, phi_u, ppref),
                (&mut top_d, &mut seq_c),
            );
            if can_exit(top_d[0], bnd, &sdone) {
                break;
            }
        }
        if top_d[0]?.1 >= bnd + 0.5 {
            return None;
        }
        let (mut ebest, mut end_best, mut chk, mut cn, mut cached_s) = (
            None::<(i64, i64, f32)>,
            f32::INFINITY,
            [None; 2],
            0usize,
            None::<(i64, u64)>,
        );
        for (cs, cp) in ord_top2(top_d).into_iter().flatten() {
            let m = match cached_s {
                Some((s, m)) if s == cs => m,
                _ => {
                    let m = build_jump_mask(entries, t_a, cs, horizon);
                    end_best = end_best.min(self.build_no_dodge::<false>(tgt, m));
                    if cn < 2 {
                        (chk[cn], cn) = (Some(cs), cn + 1);
                    }
                    cached_s = Some((cs, m));
                    m
                }
            };
            let ce = self.eval_press::<false>(tgt, m, cp as usize);
            if ce.is_finite() && ebest.is_none_or(|(_, _, c)| ce < c - 1e-4) {
                ebest = Some((cs, cp, ce));
            }
        }
        let (shift, press, best_cost) = ebest?;
        for (nds, _) in bnd_p.into_iter().flatten() {
            if !chk[..cn].contains(&Some(nds)) {
                let m = build_jump_mask(entries, t_a, nds, horizon);
                end_best = end_best.min(self.build_no_dodge::<false>(tgt, m));
            }
        }
        (best_cost < end_best - 1.0).then_some((shift, press, best_cost))
    }

    fn refine_hold(
        &mut self,
        tgt: FlipTgt,
        coarse_cost: f32,
        press_u: &mut usize,
        jump_mask: &mut u64,
    ) {
        let Some(first_j) = (1..*press_u).find(|&s| jbit(*jump_mask, s - 1)) else {
            return;
        };
        let (horizon, floor) = (tgt.0, coarse_cost - 0.5 + 0.25);
        let (mut top_r, mut rseq, mut last_h) = ([None; 2], 0usize, None::<usize>);
        for js in
            first_j.saturating_sub(1).max(1)..=(first_j + 1).min(press_u.saturating_sub(2).max(1))
        {
            if *press_u <= js + 1
                || !self.build_path::<true>(StepKind::Held(js), horizon, Some(tgt.3))
            {
                last_h = None;
                continue;
            }
            let max_h = (*press_u - 1 - js).min(24);
            let mut eh_fn = |sim: &mut Self, hl: usize| -> f32 {
                sim.eval_triple::<true>(tgt, (js, hl, *press_u))
                    .map_or(f32::INFINITY, |c| {
                        if c < floor {
                            ins_top2(&mut top_r, &mut rseq, (js, hl, *press_u), c);
                        }
                        c
                    })
            };
            let min_h = max_h.min(3);
            if max_h - min_h < 6 {
                for hl in min_h..=max_h {
                    let _ = eh_fn(self, hl);
                }
            } else {
                let (mut hd, mut hc) = ([false; 25], [f32::INFINITY; 25]);
                sweep_stride2_usize(min_h, max_h, min_h, &mut hd, &mut hc, |hl| eh_fn(self, hl));
            }
            last_h = Some(js);
        }
        if let Some(((jb, hb, pb), _, _)) = top_r[0]
            && (last_h == Some(jb)
                || self.build_path::<true>(StepKind::Held(jb), horizon, Some(tgt.3)))
        {
            for pc in pb.saturating_sub(1).max(jb + 2)..=(pb + 1).min(horizon) {
                let h_eff = hb.min(pc - 1 - jb).max(1);
                if pc != pb
                    && let Some(c) = self.eval_triple::<true>(tgt, (jb, h_eff, pc))
                    && c < floor
                {
                    ins_top2(&mut top_r, &mut rseq, (jb, h_eff, pc), c);
                }
            }
            if let Some(((jb2, hb2, pb2), _, _)) = top_r[0]
                && pb2 != pb
            {
                let max_h = (pb2 - 1 - jb2).min(24);
                for hl in hb2.saturating_sub(3).max(max_h.min(3))..=(hb2 + 3).min(max_h) {
                    if hl != hb2
                        && let Some(c) = self.eval_triple::<true>(tgt, (jb2, hl, pb2))
                        && c < floor
                    {
                        ins_top2(&mut top_r, &mut rseq, (jb2, hl, pb2), c);
                    }
                }
            }
        }
        let (mut ebest, mut cached) = (None::<(usize, usize, usize, f32)>, None::<usize>);
        for (jb, hb, pb) in ord_top2(top_r).into_iter().flatten() {
            let ok = cached == Some(jb) || {
                let ok = self.build_path::<false>(StepKind::Held(jb), horizon, Some(tgt.3));
                cached = ok.then_some(jb);
                ok
            };
            if ok
                && let Some(c) = self.eval_triple::<false>(tgt, (jb, hb, pb))
                && c < ebest.map_or(coarse_cost - 0.5, |(_, _, _, x)| x - 1e-4)
            {
                ebest = Some((jb, hb, pb, c));
            }
        }
        if let Some((jb, hb, pb, _)) = ebest {
            *press_u = pb;
            *jump_mask = (1..=horizon).fold(0u64, |m, s| {
                if s >= jb && s < jb + hb && s + 1 < *press_u {
                    m | (1u64 << (s - 1))
                } else {
                    m
                }
            });
        }
    }

    fn run_tail(
        &mut self,
        pkind: StepKind,
        (press_u, horizon, tail_steps): (usize, usize, usize),
        pp_car: CarState,
        pp_fast: Option<(FastCar, [Vec3A; MAX_FAST_BALL_STEPS + 1], bool)>,
        (t_bpos, t_br2): (Vec3A, f32),
        (cancel, mut out): (f32, Option<&mut [(Vec3A, Vec3A); MAX_ST]>),
    ) -> CarState {
        if let Some(buf) = out.as_deref_mut() {
            for (s, st) in self.bufs.car.iter().enumerate() {
                buf[s] = (st.phys.pos, st.phys.vel);
            }
        }
        if tail_steps == 0 {
            return pp_car;
        }
        let tctl = |c: Ctl4, fy: f32| {
            let mut ctl = ctl4(c, false);
            ctl.pitch = cancel * fy.signum();
            ctl
        };
        macro_rules! run_t {
            ($sp:ident, $cp:ident => $do:expr, $st:expr) => {{
                let mut ok = true;
                for (off, &c) in self.ctls[press_u..horizon].iter().enumerate() {
                    let ($sp, $cp) = (press_u + off + 1, tctl(c, $st.flip_rel_torque.y));
                    if !$do {
                        ok = false;
                        break;
                    }
                    if let Some(buf) = out.as_deref_mut() {
                        let st = $st;
                        buf[$sp] = (st.phys.pos, st.phys.vel);
                    }
                }
                ok
            }};
        }
        if let Some((f, p, ue)) = pp_fast {
            let mut r = FastRoll::from_prefix(f, &p[..=press_u], ue);
            if run_t!(s, ctl => r.step::<false>(&self.rc.fe, &mut self.sb, s, ctl).is_ok(), r.car.state())
            {
                return r.car.into_state();
            }
        }
        if pp_fast.is_none()
            && let Some(mut fast) =
                FreeAirGuard::try_new_with_bounds(&pp_car, self.rc.cfg, t_bpos, t_br2)
            && run_t!(_s, ctl => fast.step::<false>(ctl), &fast.car.state)
        {
            return fast.car.state;
        }
        if let Some(buf) = out.as_deref_mut() {
            buf[0] = (self.rc.st.phys.pos, self.rc.st.phys.vel);
        }
        let rc = &self.rc;
        seed_arena(self.sb.scratch, rc.nb.then_some(rc.ball), rc.st, rc.tick);
        for idx in 0..horizon {
            let s = idx + 1;
            let ctl = if s <= press_u {
                pkind.ctrl(self.ctls[idx], s)
            } else {
                tctl(
                    self.ctls[idx],
                    self.sb.scratch.get_car_state(0).flip_rel_torque.y,
                )
            };
            step_arena::<false>(self.sb.scratch, ctl);
            if let Some(buf) = out.as_deref_mut() {
                let st = self.sb.scratch.get_car_state(0);
                buf[s] = (st.phys.pos, st.phys.vel);
            }
        }
        *self.sb.scratch.get_car_state(0)
    }
}

/// Evaluates `lo..=hi` with stride-2 coarse sweep + `±1` refinement around top-2 distinct coarse minima.
fn sweep_stride2_usize(
    lo: usize,
    hi: usize,
    pref: usize,
    done: &mut [bool],
    costs: &mut [f32],
    mut eval: impl FnMut(usize) -> f32,
) {
    let (mut coarse, mut ci, mut x) = ([0usize; MAX_ST], 0usize, lo);
    while x <= hi {
        (coarse[ci], ci, x) = (x, ci + 1, x + 2);
    }
    if coarse[ci - 1] != hi {
        (coarse[ci], ci) = (hi, ci + 1);
    }
    for &cx in &coarse[..ci] {
        if !done[cx] {
            (costs[cx], done[cx]) = (eval(cx), true);
        }
    }
    let (mut cands, mut clen) = ([0usize; MAX_ST], 0usize);
    for &cx in &coarse[..ci] {
        if costs[cx].is_finite()
            && (cx.saturating_sub(1).max(lo)..=(cx + 1).min(hi)).any(|nb| !done[nb])
        {
            (cands[clen], clen) = (cx, clen + 1);
        }
    }
    cands[..clen].sort_by(|&a, &b| {
        costs[a]
            .total_cmp(&costs[b])
            .then_with(|| (a.abs_diff(pref), a).cmp(&(b.abs_diff(pref), b)))
    });
    let (mut p0, mut p1) = (None::<usize>, None::<usize>);
    for &cx in &cands[..clen] {
        if p0.is_none() {
            p0 = Some(cx);
        } else if p0.is_some_and(|a| cx.abs_diff(a) >= 2) {
            p1 = Some(cx);
            break;
        }
    }
    for center in [p0, p1].into_iter().flatten() {
        for x in [center as isize - 1, center as isize + 1] {
            if x >= lo as isize && x <= hi as isize && !done[x as usize] {
                let nb = x as usize;
                (costs[nb], done[nb]) = (eval(nb), true);
            }
        }
    }
}

fn collect_fresh(
    ctx: FitContext<'_>,
    car: &NetworkCar,
    same: &impl Fn(&&NetworkCar) -> bool,
    a_others: [Option<u8>; 2],
    (index, act_f, t_a): (usize, usize, i64),
) -> Option<([FreshEntry; 4], usize, Option<usize>)> {
    let ticks = ctx.ticks?;
    let others = |c: &NetworkCar| {
        let a = all_counters(c);
        [a[1], a[3]]
    };
    let (mut fresh, mut flen, mut first_unc) = (
        [(0, 0, Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO); 4],
        0usize,
        None,
    );
    for g in index + 1..ctx.frames.len() {
        if ctx.timeline(g) - t_a > 64 {
            break;
        }
        let Some(other) = ctx.car_at(g, same).filter(|o| others(o) == a_others) else {
            return (flen >= 2).then_some((fresh, flen, first_unc));
        };
        let Some((pos, vel, ang)) = fresh_pvw(other, g) else {
            continue;
        };
        let chain = ticks
            .cars
            .get(&(car.life, FrameIndex(g as u32)))
            .map(|&t| t as f32);
        let before = if flen == 0 {
            chain
                .or(ticks.car_median[g].map(|t| t as f32))
                .unwrap_or((ctx.timeline(g) - ctx.timeline(g - 1)).max(0) as f32 / 2.0)
        } else if let Some(b) = chain {
            b
        } else {
            if g >= act_f && first_unc.is_none() {
                first_unc = Some(g);
            }
            continue;
        };
        let t_u = ctx.timeline(g) - before.round().max(0.0) as i64;
        if flen > 0 && t_u - t_a > 45 {
            break;
        }
        (fresh[flen], flen) = ((g, t_u, pos, vel, ang), flen + 1);
        if flen == 4 {
            break;
        }
    }
    (flen >= 2).then_some((fresh, flen, first_unc))
}

#[inline]
fn build_jump_mask(entries: &[JumpEntry], t_a: i64, shift: i64, horizon: usize) -> u64 {
    let (mut jumped, mut released, mut mask) = (false, false, 0u64);
    for step in 1..=horizon {
        if released {
            break;
        }
        let j = entries.partition_point(|e| e.1 + shift <= t_a + step as i64);
        if j > 0 && entries[j - 1].6 {
            (jumped, mask) = (true, mask | (1u64 << (step - 1)));
        } else if jumped {
            released = true;
        }
    }
    mask
}

/// Fits a ground jump and following dodge together when both counters turn odd inside 45 ticks.
pub(in crate::infer) fn fit_ground_flip(
    ctx: FitContext,
    q: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    car_shift: Option<i64>,
) -> Option<GroundFlip> {
    let (frames, ticks) = (ctx.frames, ctx.ticks?);
    if !ctx.in_play(q.index) || !q.state.is_on_ground() {
        return None;
    }
    let (wide, min_s, max_s, base_s) = wide_shift_bounds(car_shift, *SHIFTS.start(), *SHIFTS.end());
    let same = same_car(q.car);
    let others = |c: &NetworkCar| {
        let a = all_counters(c);
        [a[1], a[3]]
    };
    let dodge_odd = |c: &NetworkCar| raw_u8(&c.inputs.dodge_active_raw).is_some_and(|v| v % 2 == 1);
    let a_others = others(q.car);
    if a_others.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let (t_a, age) = (
        ctx.timeline(q.index) - q.ticks_before as i64,
        if wide.is_some() { max_s + 4 } else { 4 },
    );
    if !ctx.jump_odd_ok(q.index, q.car, q.state, t_a, age) {
        return None;
    }
    let (act_frame, torque) = if dodge_odd(q.car) {
        if wide.is_none() || q.state.has_jumped || q.state.has_flipped {
            return None;
        }
        let g0 = ctx.find_rising_edge(q.index, q.car, dodge_odd);
        let other = (ctx.timeline(g0) > t_a - (max_s + 4))
            .then(|| frames[g0].cars.iter().find(&same))
            .flatten()?;
        (g0, crate::simulate::dodge_torque(frames, g0, other)?)
    } else {
        ctx.find_dodge_activation(q.index, q.car, t_a, |o| others(o) == a_others)?
    };
    let (pitch, yaw) = dodge_pitch_yaw(torque)?;
    let (fresh, flen, first_unc) =
        collect_fresh(ctx, q.car, &same, a_others, (q.index, act_frame, t_a))?;
    let (frame_b, t_b, pos_b, vel_b, _) = fresh[0];
    let ticks_ab = t_b - t_a;
    if ticks_ab < 1 {
        return None;
    }
    let w_bounds = wide.map(|_| (t_a, max_s));
    let entries = control_entries_wide(ctx, q.index, fresh[flen - 1].0, q.car, true, w_bounds);
    let act_t = ctx.timeline(act_frame);
    if !has_jump_entry(&entries, q.state, wide.is_some(), t_a, max_s, act_t + 4) {
        return None;
    }
    let act_start = entries.iter().find(|e| e.0 == act_t).map(|e| e.1)?;
    let own = network_controls(q.car);
    let own_e = (own.throttle, own.steer, own.handbrake, own.boost);
    let f_tick_b = ctx.timeline(frame_b) - t_a;
    let gap_b = (ctx.timeline(frame_b) - ctx.timeline(frame_b.saturating_sub(1))).max(4);
    let first_chained = ticks
        .cars
        .contains_key(&(q.car.life, FrameIndex(frame_b as u32)));

    let slen = (max_s - min_s + 1) as usize;
    let mut s_order = [0i64; MAX_SH];
    for (i, s) in (min_s..=max_s).enumerate() {
        s_order[i] = s;
    }
    s_order[..slen].sort_by_key(|&x| (x.abs_diff(base_s), x.unsigned_abs(), x));
    let max_first_ab = ticks_ab.max(f_tick_b).min(MAX_H as i64);
    let any_first = s_order[..slen].iter().any(|&s| {
        (1..=max_first_ab).any(|st| controls_with(&entries, own_e, base_s, s, t_a + st, false).4)
    });
    if max_first_ab < 1 || !any_first {
        return None;
    }
    let max_h = fresh[1..flen]
        .iter()
        .filter_map(|&(lf, tc, ..)| {
            let ac = tc - t_a;
            (ac > ticks_ab && ac <= MAX_H as i64 && act_frame <= lf).then_some(ac as usize)
        })
        .max()
        .unwrap_or(0);
    if max_h == 0 {
        return None;
    }
    let mut base_ctls = [(0.0f32, 0.0f32, false, false); MAX_H];
    for (idx, slot) in base_ctls[..max_h].iter_mut().enumerate() {
        let c = controls_with(&entries, own_e, base_s, base_s, t_a + idx as i64 + 1, false);
        *slot = (c.0, c.1, c.2, c.3);
    }
    let can_b = q.state.is_boosting || own.boost || entries.iter().any(|e| e.5);
    let (rc, mut bc) = ReleaseCfg::prepare(scratch, ball_parked, q, (max_h, can_b, true, true));
    let (nb, hf) = (rc.nb, rc.fe.init.is_some());
    let mut sim = FlipSim {
        sb: SimBall::new(scratch, ball_parked, &mut bc),
        rc,
        nj_p: PathBufs::new(max_h + 1, hf),
        nj_e: PathBufs::new(max_h + 1, hf),
        bufs: PathBufs::new(max_h + 1, hf),
        pfx_fe: [f32::INFINITY; MAX_ST],
        ctls: &base_ctls[..max_h],
        pitch,
        yaw,
    };
    let make_err = |tac: i64| {
        let (lo_b, hi_b) = ((f_tick_b - gap_b).max(1), f_tick_b.min(tac - 1));
        let fft =
            ctx.dodge_first_update_tick && (frame_b >= act_frame || !first_chained) && lo_b <= hi_b;
        let sf = ctx.fit_on_next_update && (fft || (ticks_ab >= 1 && ticks_ab < tac));
        let es = FirstErrSpec(
            sf,
            fft,
            lo_b as usize,
            hi_b as usize,
            ticks_ab as usize,
            pos_b,
            vel_b,
        );
        (lo_b, hi_b, es)
    };

    let mut chosen = None;
    let sp_args = (t_a, act_start, min_s, max_s);
    for si in 1..flen {
        let (lf, t_c, tpos, tvel, _) = fresh[si];
        let tac = t_c - t_a;
        if tac <= ticks_ab || tac > MAX_H as i64 || act_frame > lf {
            continue;
        }
        let tgt = FlipTgt(tac as usize, tpos, tvel, make_err(tac).2);
        if let Some((s, p, c)) = sim.search_press(tgt, &entries, &s_order[..slen], sp_args) {
            chosen = Some((si, s, p, c));
            break;
        }
    }
    let (second_idx, shift, press, coarse_cost) = chosen?;
    let (last_frame, t_c, tpos, tvel, target_ang) = fresh[second_idx];
    let (ticks_ac, horizon) = (t_c - t_a, (t_c - t_a) as usize);
    let (lo_b, hi_b, err_spec) = make_err(ticks_ac);
    let tgt = FlipTgt(horizon, tpos, tvel, err_spec);
    let (mut jump_mask, mut press_u) = (
        build_jump_mask(&entries, t_a, shift, horizon),
        press as usize,
    );
    if coarse_cost > 0.5 {
        sim.refine_hold(tgt, coarse_cost, &mut press_u, &mut jump_mask);
    }
    let press = press_u as i64;
    let pkind = StepKind::Press(jump_mask, press_u, pitch, yaw);
    assert!(sim.build_path::<false>(pkind, press_u, None));
    let b = &sim.bufs;
    let pp_fast = b.used_fast.then(|| (b.fast[press_u], b.pos, b.using_exact));
    let (pp_car, tail_steps) = (b.car[press_u], horizon.saturating_sub(press_u));
    let t_bounds = if pp_fast.is_none() && tail_steps > 0 {
        let ppb = nb.then(|| b.ball[press_u]);
        FreeAirGuard::ball_clear_bounds(&pp_car, ppb.as_ref(), (tail_steps, can_b, false))
    } else {
        (Vec3A::ZERO, -1.0)
    };

    let ph = (press_u, horizon, tail_steps);
    let cancel = if tail_steps == 0 {
        (clamp_omega(pp_car.phys.ang_vel) - target_ang)
            .length()
            .is_finite()
            .then_some(0.0)?
    } else {
        refine_cancel(|can| {
            let end = sim.run_tail(pkind, ph, pp_car, pp_fast, t_bounds, (can, None));
            (clamp_omega(end.phys.ang_vel) - target_ang).length()
        })?
    };

    let (mut ticks_ab_eff, mut first_update) = (ticks_ab, None);
    if ctx.dodge_first_update_tick && frame_b >= act_frame && lo_b <= hi_b {
        let mut best: Option<(i64, f32)> = None;
        let mut pv = [(Vec3A::ZERO, Vec3A::ZERO); MAX_ST];
        let use_tail = hi_b as usize > press_u;
        if use_tail {
            let _ = sim.run_tail(
                pkind,
                ph,
                pp_car,
                pp_fast,
                t_bounds,
                (cancel, Some(&mut pv)),
            );
        }
        for tb in lo_b..=hi_b {
            let e = if use_tail {
                (pv[tb as usize].0 - pos_b).length() + 0.1 * (pv[tb as usize].1 - vel_b).length()
            } else {
                pos_vel_err(&sim.bufs.car[tb as usize], pos_b, vel_b)
            };
            if best.is_none_or(|(_, x)| e < x - 1e-4) {
                best = Some((tb, e));
            }
        }
        if let Some((tb, _)) = best {
            (ticks_ab_eff, first_update) = (tb, Some((frame_b, (f_tick_b - tb).max(0) as u64)));
        }
    }
    let first_limit = (press - 1).min(ticks_ab_eff);
    if first_limit < 1 || !(1..=first_limit).any(|s| jbit(jump_mask, s as usize - 1)) {
        return None;
    }
    let plan_dodge =
        press <= ticks_ab_eff || (second_idx == 1 && !first_unc.is_some_and(|g| g < last_frame));
    let last_held = (1..press_u.saturating_sub(1))
        .rev()
        .find(|&s| jbit(jump_mask, s - 1))
        .map(|s| s as i64);
    let until = if press <= ticks_ab_eff {
        press - 1
    } else {
        ticks_ab_eff
    };
    let mut sched = SchedOut::new();
    for step in 1..=until {
        let b = base_ctls[step as usize - 1];
        let j = step != press - 1 && jbit(jump_mask, step as usize - 1);
        sched.push(q.now + step as u64, (b.0, b.1, b.2, b.3, j));
    }
    if let Some(lh) = last_held
        && plan_dodge
        && press > ticks_ab_eff
        && lh > ticks_ab_eff
    {
        let rel = (lh + 1).min(press - 1);
        let b = base_ctls[rel as usize - 1];
        sched
            .0
            .push((q.now + rel as u64, b.0, b.1, b.2, b.3, Some(false)));
    }
    let dur = if press <= ticks_ab_eff {
        ticks_ab_eff
    } else {
        ticks_ac
    } as u64;
    let dodge = plan_dodge.then_some(DodgePlan {
        activation_frame: act_frame,
        start_offset: press as u64,
        duration: dur,
        pitch,
        yaw,
        cancel,
        first_update: None,
        hold_offset: None,
    });
    Some(GroundFlip {
        schedule: sched.finish(q.now + ticks_ab_eff as u64, None, wide.is_some()),
        first_update,
        dodge,
    })
}
