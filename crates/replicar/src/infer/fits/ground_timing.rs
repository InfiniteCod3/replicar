//! When the observed throttle, steer, handbrake and boost changes took effect.

use std::mem::MaybeUninit;

use glam::{Quat, Vec3A};
use rocketsim::{Arena, BallState, CarState};

use super::ground_controls::{GroundTarget, refine_ground_controls_with_fast, rot_err_vec};
use super::jump_timing::WIDE_MIN_SHIFT;
use super::{
    FastEnv, FastRoll, FitContext, GroundSchedule, SimBall, TickCtrl, all_counters, fresh_pvw,
    network_controls, prepare_fast_sim, raw_u8, same_car, seed_arena, step_arena, vec3,
};
use crate::decode::NetworkCar;
use crate::fast_air::quantize_axis_byte;
use crate::fast_roll::{FastSurfaceCar as FastCar, MAX_FAST_BALL_STEPS};
use crate::infer::FitQuery;

const SHIFT_MIN: i64 = -24;
const SHIFT_MAX: i64 = 40;
const NUM_SHIFTS: usize = (SHIFT_MAX - SHIFT_MIN + 1) as usize;
const SHIFTS: std::ops::RangeInclusive<i64> = SHIFT_MIN..=SHIFT_MAX;
const SHIFT_EARLY_EXIT_COST: f32 = 0.025;
const STAGE1_RADIUS: i64 = 6;
const STAGE1_EXPAND_MAX: i64 = 10;
const STAGE1_STOP_COST: f32 = 0.18;
const STAGE2_STRIDE: i64 = 3;
const LATCH_SPAN: i64 = 16;
const LATCH_TICKS: i64 = 12;
const PROBE_SCREEN_MARGIN: f32 = 0.08;
const MAX_TICKS: usize = 24;
const MAX_TICK_STATES: usize = MAX_TICKS + 1;
const MAX_TAIL_TICKS: usize = 18;

type CtrlEntry = (i64, f32, f32, bool, bool);
type SeenRow = [u32; MAX_TICKS];

#[derive(Clone, Copy)]
struct TargetUpdate(
    usize,
    i64,
    [Vec3A; 3],
    Option<Quat>,
    Option<f32>,
    bool,
    bool,
);

#[inline]
fn mk_entry(t: i64, c: rocketsim::CarControls) -> CtrlEntry {
    (t, c.throttle, c.steer, c.handbrake, c.boost)
}
#[inline]
fn bpen(t: Option<f32>, eb: f32) -> f32 {
    t.map_or(0.0, |v| ((eb - v).abs() - 1.0).max(0.0) / 3.0)
}

#[inline]
pub(super) fn pack_quantized_ctrl(c: TickCtrl) -> u32 {
    u32::from(quantize_axis_byte(c.throttle))
        | (u32::from(quantize_axis_byte(c.steer)) << 8)
        | (u32::from(c.handbrake) << 16)
        | (u32::from(c.boost) << 17)
        | (u32::from(c.throttle.is_nan()) << 18)
        | (u32::from(c.steer.is_nan()) << 19)
}

#[inline]
fn pack_quantized_tape(tape: &[TickCtrl], out: &mut [u32]) -> u64 {
    debug_assert_eq!(tape.len(), out.len());
    let mut h = 0xcbf29ce484222325u64;
    for (&c, slot) in tape.iter().zip(out.iter_mut()) {
        let v = pack_quantized_ctrl(c);
        *slot = v;
        h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub(super) fn quantized_tape_eq(a: &[TickCtrl], b: &[TickCtrl]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| pack_quantized_ctrl(x) == pack_quantized_ctrl(y))
}

#[inline]
pub(super) fn roll_fast_ground_mode<const P: bool>(
    fast: FastCar,
    fe: &FastEnv,
    sb: &mut SimBall<'_>,
    tape: &[TickCtrl],
    mut on_step: impl FnMut(usize, &CarState),
) -> Option<FastCar> {
    if tape.len() > MAX_FAST_BALL_STEPS {
        return None;
    }
    let mut r = FastRoll::from_prefix(fast, &[fast.state().phys.pos], false);
    sb.check(&r.pos, 0, &mut r.using_exact).then_some(())?;
    for (k, c) in tape.iter().enumerate() {
        r.step::<P>(fe, sb, k + 1, c.to_car_controls(false)).ok()?;
        on_step(k, r.car.state());
    }
    Some(r.car)
}

/// Stack-allocated [`FastCar`] trajectory prefix keyed by quantized [`TickCtrl`] words, isolated
/// between unquantized probe (`PROBE = true`) and bit-exact (`PROBE = false`) steppers.
pub(super) struct FastPrefix<const STATES: usize, const PROBE: bool> {
    keys: [u32; STATES],
    cars: [MaybeUninit<FastCar>; STATES],
    pub(super) pos: [Vec3A; STATES],
    pub(super) count: usize,
    pub(super) using_exact: bool,
}

impl<const STATES: usize, const PROBE: bool> FastPrefix<STATES, PROBE> {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            keys: [0; STATES],
            cars: [const { MaybeUninit::uninit() }; STATES],
            pos: [Vec3A::ZERO; STATES],
            count: 0,
            using_exact: false,
        }
    }
    #[inline]
    pub(super) fn clear(&mut self) {
        (self.count, self.using_exact) = (0, false);
    }
    #[inline]
    pub(super) fn car(&self, i: usize) -> FastCar {
        assert!(i < self.count);
        // SAFETY: `cars[..self.count]` is initialized via `set_root`, `write_step`, or `copy_prefix_from`.
        unsafe { self.cars[i].assume_init() }
    }
    #[inline]
    pub(super) fn set_root(&mut self, car: FastCar, p: Vec3A, ue: bool) {
        self.cars[0].write(car);
        (self.pos[0], self.count, self.using_exact) = (p, 1, ue);
    }
    #[inline]
    pub(super) fn write_step(&mut self, s: usize, k: u32, c: FastCar, p: Vec3A, ue: bool) {
        debug_assert!(s >= 1 && s < STATES && s <= self.count);
        self.keys[s - 1] = k;
        self.cars[s].write(c);
        (self.pos[s], self.count, self.using_exact) = (p, s + 1, ue);
    }
    #[inline]
    fn copy_prefix_from(&mut self, src: &Self, steps: usize) {
        assert!(steps < src.count && steps < STATES);
        self.keys[..steps].copy_from_slice(&src.keys[..steps]);
        self.cars[..=steps].copy_from_slice(&src.cars[..=steps]);
        self.pos[..=steps].copy_from_slice(&src.pos[..=steps]);
        (self.count, self.using_exact) = (steps + 1, src.using_exact);
    }
    #[inline]
    fn lcp(&self, ck: &[u32]) -> usize {
        let lim = self.count.saturating_sub(1).min(ck.len());
        (0..lim).take_while(|&k| self.keys[k] == ck[k]).count()
    }
    #[inline]
    fn roll(
        &mut self,
        fe: &FastEnv,
        sb: &mut SimBall<'_>,
        t: &[TickCtrl],
        ks: &[u32],
        up: bool,
    ) -> Option<FastRoll> {
        let init = fe.init?;
        let n = t.len();
        if n >= STATES || n > MAX_FAST_BALL_STEPS {
            return None;
        }
        let (mut r, start_k) = if self.count > 0 {
            let lcp = self.lcp(ks);
            (
                FastRoll::from_prefix(self.car(lcp), &self.pos[..=lcp], self.using_exact),
                lcp,
            )
        } else {
            let r = FastRoll::new(fe, sb)?;
            if up {
                self.set_root(init, r.pos[0], r.using_exact);
            }
            (r, 0)
        };
        if start_k == n {
            if !r.using_exact {
                if !sb.check(&r.pos, n, &mut r.using_exact) {
                    self.clear();
                    return None;
                }
                if up && r.using_exact {
                    (self.count, self.using_exact) = (n + 1, true);
                }
            }
            return Some(r);
        }
        for k in start_k..n {
            let (step, was_exact) = (k + 1, r.using_exact);
            if let Err(bf) = r.step::<PROBE>(fe, sb, step, t[k].to_car_controls(false)) {
                if bf && !was_exact {
                    self.clear();
                }
                return None;
            }
            if up {
                self.write_step(step, ks[k], r.car, r.pos[step], r.using_exact);
            }
        }
        Some(r)
    }
}

#[inline]
fn shift_index(s: i64) -> usize {
    debug_assert!(SHIFTS.contains(&s));
    (s - SHIFT_MIN) as usize
}
#[inline]
fn shift_opt(base: i64, off: i64) -> Option<i64> {
    base.checked_add(off).filter(|s| SHIFTS.contains(s))
}
#[inline]
fn ordered_pair(center: i64, d: i64) -> [Option<i64>; 2] {
    match (shift_opt(center, -d), shift_opt(center, d)) {
        (Some(a), Some(b)) if (b.unsigned_abs(), b) < (a.unsigned_abs(), a) => [Some(b), Some(a)],
        (a, b) => [a, b],
    }
}

struct SweepState {
    ev: [bool; NUM_SHIFTS],
    cat: [f32; NUM_SHIFTS],
    costs: [(i64, f32); NUM_SHIFTS],
    grp: [usize; NUM_SHIFTS],
    n: usize,
    zidx: Option<usize>,
    best: f32,
    pnb: [Option<i64>; 3],
    cnb: [bool; 3],
}

impl SweepState {
    fn new(pref: i64) -> Self {
        let pnb = [-1, 0, 1].map(|d| shift_opt(pref, d));
        Self {
            ev: [false; NUM_SHIFTS],
            cat: [f32::NAN; NUM_SHIFTS],
            costs: [(0, 0.0); NUM_SHIFTS],
            grp: [0; NUM_SHIFTS],
            n: 0,
            zidx: None,
            best: f32::INFINITY,
            pnb,
            cnb: pnb.map(|o| o.is_none()),
        }
    }
    #[inline]
    fn eval(&mut self, s: i64, es: &mut impl FnMut(i64) -> (f32, usize)) -> Option<f32> {
        if !SHIFTS.contains(&s) {
            return None;
        }
        let idx = shift_index(s);
        if self.ev[idx] {
            return Some(self.cat[idx]);
        }
        let (c, g) = es(s);
        (self.ev[idx], self.cat[idx]) = (true, c);
        if s == 0 {
            self.zidx = Some(self.n);
        }
        for i in 0..3 {
            self.cnb[i] |= Some(s) == self.pnb[i];
        }
        if c.is_finite() && c < self.best {
            self.best = c;
        }
        let n = self.n;
        (self.costs[n], self.grp[n], self.n) = ((s, c), g, n + 1);
        Some(c)
    }
    #[inline]
    fn can_exit(&self) -> bool {
        self.cnb.iter().all(|&c| c) && self.best.is_finite() && self.best < SHIFT_EARLY_EXIT_COST
    }
    fn finish_verified(
        &self,
        chn: bool,
        mut exact: impl FnMut(i64) -> f32,
    ) -> Option<(i64, f32, Option<i64>)> {
        let (zi, zc) = (self.zidx?, exact(0));
        let zg = self.grp[zi];
        let mut top: [Option<usize>; 2] = [None; 2];
        let cc = |i: usize| self.costs[i].1;
        for (i, &(_, c)) in self.costs[..self.n].iter().enumerate() {
            if !c.is_finite() {
                continue;
            }
            let g = self.grp[i];
            match top[0] {
                None => top[0] = Some(i),
                Some(i0) if c < cc(i0) => {
                    if g != self.grp[i0] {
                        top[1] = Some(i0);
                    }
                    top[0] = Some(i);
                }
                Some(i0) if g != self.grp[i0] && top[1].is_none_or(|i1| c < cc(i1)) => {
                    top[1] = Some(i)
                }
                _ => {}
            }
        }
        let (mut v, mut vn) = ([0usize; 2], 0usize);
        for i in top.into_iter().flatten() {
            if i != zi && self.grp[i] != zg {
                (v[vn], vn) = (i, vn + 1);
            }
        }
        if vn == 2 && v[1] < v[0] {
            v.swap(0, 1);
        }
        let mut ch = (0i64, zc);
        for &i in &v[..vn] {
            let s = self.costs[i].0;
            let c = exact(s);
            if c < ch.1 - 1e-6 {
                ch = (s, c);
            }
        }
        Some((ch.0, ch.1, (chn && ch.1 < zc - 1e-6).then_some(ch.0)))
    }
}

fn run_sweep_shifts(pref: i64, mut es: impl FnMut(i64) -> (f32, usize)) -> SweepState {
    let mut st = SweepState::new(pref);
    let _ = st.eval(pref, &mut es);
    if !st.can_exit() {
        'stage1: for d in 1..=STAGE1_RADIUS {
            for s in ordered_pair(pref, d).into_iter().flatten() {
                let _ = st.eval(s, &mut es);
                if st.can_exit() {
                    break 'stage1;
                }
            }
        }
    }
    let _ = st.eval(0, &mut es);
    if st.can_exit() {
        return st;
    }
    if st.best.is_finite() && st.best < STAGE1_STOP_COST {
        for dir in if pref < 0 { [1i64, -1] } else { [-1i64, 1] } {
            let Some(edge) = shift_opt(pref, dir * STAGE1_RADIUS) else {
                continue;
            };
            let ce = st.cat[shift_index(edge)];
            let imp = shift_opt(pref, dir * (STAGE1_RADIUS - 1)).is_none_or(|i| {
                let ci = st.cat[shift_index(i)];
                !ci.is_finite() || ce < ci - 1e-6
            });
            if !ce.is_finite() || ce > st.best + 1e-6 || !imp {
                continue;
            }
            let mut prev = ce;
            for step in (STAGE1_RADIUS + 1)..=STAGE1_EXPAND_MAX {
                let Some(c) = shift_opt(pref, dir * step).and_then(|s| st.eval(s, &mut es)) else {
                    break;
                };
                if !c.is_finite() || c >= prev - 1e-6 {
                    break;
                }
                prev = c;
            }
        }
        return st;
    }
    let mut coarse: [i64; 23] =
        std::array::from_fn(|k| (SHIFT_MIN + k as i64 * STAGE2_STRIDE).min(SHIFT_MAX));
    let key = |x: i64| (x.abs_diff(pref), x.unsigned_abs(), x);
    coarse.sort_by_key(|&x| key(x));
    for cs in coarse {
        let _ = st.eval(cs, &mut es);
    }
    let (mut cands, mut cl) = ([0i64; 23], 0usize);
    for cs in coarse {
        let mut near = (cs - 2).max(SHIFT_MIN)..=(cs + 2).min(SHIFT_MAX);
        if st.cat[shift_index(cs)].is_finite() && near.any(|nb| !st.ev[shift_index(nb)]) {
            (cands[cl], cl) = (cs, cl + 1);
        }
    }
    let kc = |x: i64| st.cat[shift_index(x)];
    cands[..cl].sort_by(|&a, &b| kc(a).total_cmp(&kc(b)).then_with(|| key(a).cmp(&key(b))));
    let (mut p0, mut p1) = (None, None);
    for &cs in &cands[..cl] {
        if p0.is_none() {
            p0 = Some(cs);
        } else if p0.is_some_and(|a| cs.abs_diff(a) >= 3) {
            p1 = Some(cs);
            break;
        }
    }
    for center in [p0, p1].into_iter().flatten() {
        for d in 1..=2 {
            for nb in ordered_pair(center, d).into_iter().flatten() {
                let _ = st.eval(nb, &mut es);
            }
        }
    }
    st
}

#[inline]
fn controls_at_entry(entries: &[CtrlEntry], own: CtrlEntry, shift: i64, tau: i64) -> CtrlEntry {
    let i = entries.partition_point(|e| e.0 + shift <= tau);
    if i == 0 { own } else { entries[i - 1] }
}

#[derive(Clone, Copy)]
struct TailTape([TickCtrl; MAX_TAIL_TICKS], usize);
struct Eval1(f32, f32, bool, Option<FastRoll>);
#[derive(Clone, Copy)]
struct Eval2(f32, Option<f32>, f32, Option<f32>, bool);

#[inline]
fn score_phys(end: &CarState, u: &TargetUpdate, pw: f32) -> f32 {
    (end.phys.pos - u.2[0]).length() * pw
        + (end.phys.vel - u.2[1]).length() / 50.0
        + rot_err_vec(&end.phys.rot_mat, u.3).length() / 0.02
        + (end.phys.ang_vel - u.2[2]).length() / 0.3
}
#[inline]
fn roll_b<const P: bool>(
    sc: &mut Arena,
    ball: Option<BallState>,
    st: CarState,
    tick: u64,
    tape: &[TickCtrl],
) -> CarState {
    seed_arena(sc, ball, st, tick);
    for c in tape {
        step_arena::<P>(sc, c.to_car_controls(false));
    }
    *sc.get_car_state(0)
}

struct SeenTapes {
    h: [u64; NUM_SHIFTS],
    k: [SeenRow; NUM_SHIFTS],
    n: usize,
}
impl SeenTapes {
    fn new() -> Self {
        Self {
            h: [0; NUM_SHIFTS],
            k: [[0; MAX_TICKS]; NUM_SHIFTS],
            n: 0,
        }
    }
    fn find(&self, hash: u64, key: &[u32]) -> Option<usize> {
        (0..self.n).find(|&i| self.h[i] == hash && self.k[i][..key.len()] == *key)
    }
    fn push(&mut self, hash: u64, key: &[u32]) {
        if self.n < NUM_SHIFTS {
            (self.h[self.n], self.n) = (hash, self.n + 1);
            self.k[self.n - 1][..key.len()].copy_from_slice(key);
        }
    }
}

macro_rules! eval_pfx {
    ($s:expr, $P:expr, $pfx:expr, $t:expr, $up:expr) => {{
        let (t, n) = ($t, $t.len());
        let res = $pfx.roll(&$s.fe, &mut $s.sb, t, &$s.ck[..n], $up);
        let end = res
            .as_ref()
            .map(|r| *r.car.state())
            .unwrap_or_else(|| roll_b::<$P>($s.sb.scratch, $s.ball, *$s.st, $s.tick, t));
        Eval1(
            score_phys(&end, &$s.tgt, $s.pw),
            end.boost,
            end.is_boosting && end.boosting_time < 0.095,
            res,
        )
    }};
}

struct TimingSim<'a> {
    st: &'a CarState,
    tick: u64,
    ball: Option<BallState>,
    fe: FastEnv,
    tgt: TargetUpdate,
    pw: f32,
    sb: SimBall<'a>,
    la2: Option<(TargetUpdate, TailTape)>,
    p: [FastPrefix<MAX_TICK_STATES, true>; 2],
    e: FastPrefix<MAX_TICK_STATES, false>,
    ca: [TickCtrl; MAX_TICKS],
    ck: [u32; MAX_TICKS],
    ba: [TickCtrl; MAX_TICKS],
    seen: SeenTapes,
}

impl<'a> TimingSim<'a> {
    #[inline]
    fn copy_p(&mut self, dst: usize, lcp: usize) {
        let (p0, p1) = self.p.split_at_mut(1);
        if dst == 0 {
            p0[0].copy_prefix_from(&p1[0], lcp)
        } else {
            p1[0].copy_prefix_from(&p0[0], lcp)
        }
    }
    #[inline]
    fn pre_p(&mut self, slot: usize, n: usize) {
        let _ = self.p[slot].roll(&self.fe, &mut self.sb, &self.ca[..n], &self.ck[..n], true);
    }
    #[inline]
    fn eval_p(&mut self, slot: usize, n: usize, up: bool) -> Eval1 {
        eval_pfx!(self, true, self.p[slot], &self.ca[..n], up)
    }
    #[inline]
    fn eval_e(&mut self, t: Option<&[TickCtrl]>, n: usize, up: bool) -> Eval1 {
        eval_pfx!(self, false, self.e, t.unwrap_or(&self.ca[..n]), up)
    }
    #[inline]
    fn eval_tail<const P: bool>(
        &mut self,
        cand: Option<&[TickCtrl]>,
        n: usize,
        p1: Eval1,
    ) -> Eval2 {
        let Some((u2, TailTape(arr, len))) = self.la2 else {
            return Eval2(p1.0, None, p1.1, None, p1.2);
        };
        let (tail, had_fast) = (&arr[..len], p1.3.is_some());
        let fe2 = p1.3.and_then(|mut r| {
            for (k, c) in tail.iter().enumerate() {
                let cc = c.to_car_controls(false);
                r.step::<P>(&self.fe, &mut self.sb, n + k + 1, cc).ok()?;
            }
            Some(r.car.into_state())
        });
        let end2 = fe2.unwrap_or_else(|| {
            if had_fast {
                let src = cand.unwrap_or(&self.ca[..n]);
                let _ = roll_b::<P>(self.sb.scratch, self.ball, *self.st, self.tick, src);
            }
            for c in tail {
                step_arena::<P>(self.sb.scratch, c.to_car_controls(false));
            }
            *self.sb.scratch.get_car_state(0)
        });
        let pw2 = if u2.6 { 1.0 / 3.0 } else { 0.0 };
        Eval2(
            p1.0,
            Some(score_phys(&end2, &u2, pw2)),
            p1.1,
            Some(end2.boost),
            p1.2,
        )
    }

    fn visit_channel(
        &mut self,
        tape: &[TickCtrl],
        bst: bool,
        pulses: bool,
        p_init: bool,
        mut visit: impl FnMut(&mut Self, usize, bool, bool) -> bool,
    ) {
        let n = tape.len();
        let fill = |s: &mut Self, start: bool, s1: usize, s2: usize| -> bool {
            let mut diff = false;
            for (k, (&src, dst)) in tape.iter().zip(s.ca[..n].iter_mut()).enumerate() {
                let v = if k < s1 || k >= s2 { start } else { !start };
                let mut c = src;
                let ch = if bst { &mut c.boost } else { &mut c.handbrake };
                diff |= *ch != v;
                *ch = v;
                (*dst, s.ck[k]) = (c, pack_quantized_ctrl(c));
            }
            diff
        };
        let mut pok = pulses && n >= 4 && p_init;
        for start in [false, true] {
            let slot = usize::from(start);
            if fill(self, start, n, n) {
                pok &= visit(self, slot, true, false);
            } else if n >= 3 && self.fe.init.is_some() && self.p[slot].lcp(&self.ck[..n]) < n - 1 {
                self.pre_p(slot, n - 1);
            }
            for s1 in 1..n {
                if fill(self, start, s1, n) {
                    pok &= visit(self, slot, false, false);
                }
            }
        }
        if !pok {
            return;
        }
        let last_s1 = if (n - 3) & 1 == 1 { n - 3 } else { n - 4 };
        for start in [false, true] {
            if self.fe.init.is_some() {
                let _ = fill(self, start, n, n);
                if self.p[0].lcp(&self.ck[..last_s1]) < last_s1 {
                    self.pre_p(0, last_s1);
                }
            }
            let mut s1 = 1usize;
            while s1 + 2 < n {
                let multi = s1 + 4 < n;
                if multi && self.fe.init.is_some() {
                    let ls2 = s1 + 2 + (((n - 1) - (s1 + 2)) & !1);
                    let _ = fill(self, start, s1, n);
                    let l0 = self.p[0].lcp(&self.ck[..ls2]);
                    if l0 > 0 {
                        self.copy_p(1, l0);
                    } else {
                        self.p[1].clear();
                    }
                    self.pre_p(1, ls2);
                }
                let mut s2 = s1 + 2;
                while s2 < n {
                    if fill(self, start, s1, s2) && !visit(self, usize::from(multi), false, true) {
                        return;
                    }
                    s2 += 2;
                }
                s1 += 2;
            }
        }
    }

    fn refine_handbrake(
        &mut self,
        tape: &mut [TickCtrl],
        pulses: bool,
        (min_b, mde, mre, mdp, mrp): (f32, f32, f32, f32, f32),
        early: Option<f32>,
    ) -> (Option<f32>, Option<Eval2>) {
        let n = tape.len();
        let hb_tot = |r: Eval2| r.0 + 0.30 * r.1.unwrap_or(0.0);
        let _ = pack_quantized_tape(tape, &mut self.ck[..n]);
        let bp1 = self.eval_e(Some(tape), n, true);
        let base_eval = self.eval_tail::<false>(Some(tape), n, bp1);
        let (base_p1, base_tot) = (base_eval.0, hb_tot(base_eval));
        if !(base_p1.is_finite() && base_tot.is_finite() && base_tot > min_b) {
            return (None, Some(base_eval));
        }
        let mut best: Option<(f32, f32)> = None;
        let pok = pulses
            && (base_tot - mdp).min(base_tot * mrp) > 0.0
            && early.is_none_or(|fl| base_tot >= fl);
        self.visit_channel(tape, false, pulses, pok, |sim, slot, upd, pulse| {
            let (md, mr) = if pulse { (mdp, mrp) } else { (mde, mre) };
            let cur = best.map_or(base_tot, |b| b.1) - 1e-6;
            let lim = (base_tot - md).min(base_tot * mr).min(cur);
            if lim <= 0.0 {
                return early.is_some_and(|fl| best.is_none_or(|b| b.1 >= fl));
            }
            let plim = lim + PROBE_SCREEN_MARGIN;
            let p1 = sim.eval_p(slot, n, upd);
            if !p1.0.is_finite() || p1.0 > base_p1 + 0.05 + PROBE_SCREEN_MARGIN || p1.0 >= plim {
                return true;
            }
            let ptot = hb_tot(sim.eval_tail::<true>(None, n, p1));
            if !ptot.is_finite() || ptot >= plim {
                return true;
            }
            let ep1 = sim.eval_e(None, n, false);
            if !ep1.0.is_finite() || ep1.0 > base_p1 + 0.05 || ep1.0 >= lim {
                return true;
            }
            let res = sim.eval_tail::<false>(None, n, ep1);
            let tot = hb_tot(res);
            if tot.is_finite() && tot < lim {
                sim.ba[..n].copy_from_slice(&sim.ca[..n]);
                best = Some((res.0, tot));
                return early.is_none_or(|fl| tot >= fl);
            }
            true
        });
        if let Some((p1, _)) = best {
            tape.copy_from_slice(&self.ba[..n]);
            (Some(p1), None)
        } else {
            (None, Some(base_eval))
        }
    }

    fn refine_boost(
        &mut self,
        tape: &mut [TickCtrl],
        hb_base: Option<Eval2>,
        ctr_chg: bool,
        next_off: bool,
    ) -> Option<f32> {
        let (n, tb, la2) = (tape.len(), self.tgt.4, self.la2);
        let base = hb_base.or_else(|| {
            let _ = pack_quantized_tape(tape, &mut self.ck[..n]);
            let p1 = self.eval_e(Some(tape), n, true);
            let (c2, t1) = (la2.is_some() && p1.2, p1.0 + bpen(tb, p1.1));
            let ok = p1.0.is_finite() && (c2 || (t1.is_finite() && t1 > 0.04));
            ok.then(|| self.eval_tail::<false>(Some(tape), n, p1))
        })?;
        let b2 = |r: Eval2| {
            r.1.zip(r.3)
                .zip(la2)
                .map_or(0.0, |((p2, eb2), (u2, _))| p2 + bpen(u2.4, eb2))
        };
        let (base_phys, base_p2, couple_2) = (base.0, b2(base), la2.is_some() && base.4);
        let base_tot = base_phys + bpen(tb, base.2) + if couple_2 { 0.35 * base_p2 } else { 0.0 };
        if !(base_phys.is_finite() && base_tot.is_finite() && base_tot > 0.04) {
            return None;
        }
        let mut best: Option<(f32, f32)> = None;
        let pok = (base_tot - 0.08).min(base_tot * 0.88) > 0.0 && base_tot >= SHIFT_EARLY_EXIT_COST;
        let was_bst = self.st.is_boosting;
        let check =
            |sim: &mut Self, p1: Eval1, m: f32, lim: f32, enf: bool| -> Option<(f32, f32)> {
                let (phys1, eb1, lat1) = (p1.0, p1.1, p1.2);
                if la2.is_none() && !was_bst && next_off && lat1 && !base.4 {
                    return None;
                }
                let slack = if couple_2 && !lat1 { 0.12 } else { 0.02 };
                if !phys1.is_finite() || phys1 > base_phys + slack + m {
                    return None;
                }
                let t1 = phys1 + bpen(tb, eb1);
                if !t1.is_finite() || t1 >= lim {
                    return None;
                }
                let tail = if la2.is_some() && (couple_2 || lat1) {
                    Some(if m > 0.0 {
                        sim.eval_tail::<true>(None, n, p1)
                    } else {
                        sim.eval_tail::<false>(None, n, p1)
                    })
                } else {
                    None
                };
                let (tot, ps) = if let Some(res) = tail {
                    let cp2 = b2(res);
                    if !couple_2 && res.4 && cp2 > base_p2 + 0.15 + m {
                        return None;
                    }
                    let uw = couple_2 && !res.4 && cp2 < base_p2 - 0.50 + m;
                    let extra = if couple_2 { 0.35 * cp2 } else { 0.0 };
                    (t1 + extra, if uw { 0.12 } else { 0.02 })
                } else {
                    (t1, 0.02)
                };
                (tot.is_finite() && phys1 <= base_phys + ps + m && (!enf || tot < lim))
                    .then_some((phys1, tot))
            };
        self.visit_channel(tape, true, ctr_chg, pok, |sim, slot, upd, pulse| {
            let (md, mr) = if pulse { (0.08, 0.88) } else { (0.04, 0.94) };
            let bg = best.map_or(0.0, |b| b.1);
            let lim = (base_tot - md).min(base_tot * mr).min(base_tot - bg - 1e-6);
            if lim <= 0.0 {
                return base_tot - bg >= SHIFT_EARLY_EXIT_COST;
            }
            let p1 = sim.eval_p(slot, n, upd);
            if check(
                sim,
                p1,
                PROBE_SCREEN_MARGIN,
                lim + PROBE_SCREEN_MARGIN,
                true,
            )
            .is_none()
            {
                return true;
            }
            let ep1 = sim.eval_e(None, n, false);
            if let Some((ep1, tot)) = check(sim, ep1, 0.0, lim, false) {
                let gain = base_tot - tot;
                if tot < base_tot - md && tot < base_tot * mr && gain > bg + 1e-6 {
                    sim.ba[..n].copy_from_slice(&sim.ca[..n]);
                    best = Some((ep1, gain));
                    return tot >= SHIFT_EARLY_EXIT_COST;
                }
            }
            true
        });
        best.map(|(phys, _)| {
            tape.copy_from_slice(&self.ba[..n]);
            phys
        })
    }

    fn search_shift(
        &mut self,
        fill: &impl Fn(i64, Option<(i64, i64)>, &mut [TickCtrl]),
        (nt, pref, chained, chg): (usize, i64, bool, bool),
    ) -> Option<(i64, f32, Option<i64>)> {
        if !chg {
            fill(pref, None, &mut self.ca[..nt]);
            let _ = pack_quantized_tape(&self.ca[..nt], &mut self.ck[..nt]);
            return Some((pref, self.eval_e(None, nt, true).0, None));
        }
        let mut scosts = [0.0f32; NUM_SHIFTS];
        let sweep = run_sweep_shifts(pref, |shift| {
            fill(shift, None, &mut self.ca[..nt]);
            let h = pack_quantized_tape(&self.ca[..nt], &mut self.ck[..nt]);
            if let Some(i) = self.seen.find(h, &self.ck[..nt]) {
                return (scosts[i], i);
            }
            let (slot, up) = if self.fe.init.is_none() {
                (0, false)
            } else if self.p[0].count == 0 {
                (0, true)
            } else {
                let (l0, l1) = (self.p[0].lcp(&self.ck[..nt]), self.p[1].lcp(&self.ck[..nt]));
                if shift <= pref {
                    let up = l1 <= l0 || self.seen.n >= 3;
                    if l1 > l0 && up {
                        self.copy_p(0, l1);
                    }
                    (usize::from(!up), up)
                } else {
                    let up = self.seen.n >= 3;
                    if up && l0 > l1 {
                        self.copy_p(1, l0);
                    }
                    (usize::from(up), up)
                }
            };
            let cost = self.eval_p(slot, nt, up).0;
            let grp = self.seen.n;
            if grp < NUM_SHIFTS {
                scosts[grp] = cost;
                self.seen.push(h, &self.ck[..nt]);
            }
            (cost, grp)
        });
        sweep.finish_verified(chained, |shift| {
            fill(shift, None, &mut self.ca[..nt]);
            let _ = pack_quantized_tape(&self.ca[..nt], &mut self.ck[..nt]);
            self.eval_e(None, nt, true).0
        })
    }

    fn search_latch(
        &mut self,
        entries: &[CtrlEntry],
        fill: &impl Fn(i64, Option<(i64, i64)>, &mut [TickCtrl]),
        tape: &mut [TickCtrl],
        (shift, bp, t_a, t_c): (i64, f32, i64, i64),
    ) {
        let (n, mut rel, mut rcost, mut bk) = (tape.len(), None, bp, [0u32; MAX_TICKS]);
        let bh = pack_quantized_tape(tape, &mut bk[..n]);
        self.seen.n = 0;
        self.seen.push(bh, &bk[..n]);
        let (mut p_slot, mut e_ready) = (None, false);
        for i in 1..entries.len() {
            if !entries[i].4 || entries[i - 1].4 {
                continue;
            }
            let to = match (i + 1..entries.len()).find(|&j| !entries[j].4) {
                Some(off) if entries[off].0 - entries[i].0 > LATCH_SPAN => continue,
                Some(off) => entries[off].0 + shift,
                None => entries[i].0 + shift + LATCH_TICKS,
            };
            for tau in (entries[i].0 + shift + 1).max(t_a + 1)..to.min(t_c + 1) {
                fill(shift, Some((tau, to)), &mut self.ca[..n]);
                let h = pack_quantized_tape(&self.ca[..n], &mut self.ck[..n]);
                if self.seen.find(h, &self.ck[..n]).is_some() {
                    continue;
                }
                self.seen.push(h, &self.ck[..n]);
                let slot = if self.fe.init.is_none() {
                    0
                } else {
                    *p_slot.get_or_insert_with(|| {
                        if self.p[0].lcp(&bk[..n]) == n {
                            0
                        } else if self.p[1].lcp(&bk[..n]) == n {
                            1
                        } else {
                            let _ = self.p[0].roll(&self.fe, &mut self.sb, tape, &bk[..n], true);
                            0
                        }
                    })
                };
                let pc = self.eval_p(slot, n, false).0;
                if !pc.is_finite() || pc >= rcost + PROBE_SCREEN_MARGIN {
                    continue;
                }
                if !e_ready && self.fe.init.is_some() {
                    if self.e.lcp(&bk[..n]) < n {
                        let _ = self.e.roll(&self.fe, &mut self.sb, tape, &bk[..n], true);
                    }
                    e_ready = true;
                }
                let cost = self.eval_e(None, n, false).0;
                if cost < rcost - 1e-6 {
                    (rel, rcost) = (Some((tau, to)), cost);
                }
            }
        }
        if rel.is_some() {
            fill(shift, rel, tape);
        }
    }
}

fn read_target_update(
    ctx: FitContext,
    o: &NetworkCar,
    g: usize,
    pva: [Vec3A; 3],
    (fnu, wide, max_b): (bool, bool, f32),
) -> Option<TargetUpdate> {
    let (car_t, med_t, gap) = ctx.before_raw(o.life, g)?;
    let (before, chained, known) = match (car_t, fnu, med_t) {
        (Some(t), _, _) => (i64::from(t).min(gap), true, true),
        (None, true, Some(t)) => (i64::from(t).min(gap), false, true),
        (None, true, None) => (gap / 2, false, false),
        _ => return None,
    };
    let rot = o
        .body
        .rotation
        .as_ref()
        .filter(|x| x.frame.get() == g)
        .map(|r| Quat::from_xyzw(r.value[0], r.value[1], r.value[2], r.value[3]))
        .filter(|q| q.is_finite() && q.length_squared() > 0.5)
        .map(Quat::normalize);
    let boost = (!wide)
        .then(|| {
            o.boost
                .as_ref()
                .filter(|x| x.frame.get() == g)
                .map(|x| x.value)
                .filter(|&b| b.is_finite() && b <= max_b + 0.5)
        })
        .flatten();
    let tk = ctx.timeline(g) - before;
    Some(TargetUpdate(g, tk, pva, rot, boost, chained, known))
}

fn find_targets(
    ctx: FitContext,
    same: &impl Fn(&&NetworkCar) -> bool,
    (idx, t_a, a_ctrs, wide, max_b): (usize, i64, [Option<u8>; 4], bool, f32),
) -> Option<(TargetUpdate, TargetUpdate)> {
    let fnu = ctx.fit_on_next_update;
    let (needed, mut found, mut flen) = (if fnu { 1 } else { 2 }, [None; 2], 0usize);
    for g in idx + 1..=(idx + 40).min(ctx.frames.len() - 1) {
        if ctx.timeline(g) - t_a > 36 {
            break;
        }
        let other = ctx.car_at(g, same)?;
        if all_counters(other) != a_ctrs {
            return None;
        }
        let Some((p, v, w)) = fresh_pvw(other, g) else {
            continue;
        };
        let Some(upd) = read_target_update(ctx, other, g, [p, v, w], (fnu, wide, max_b)) else {
            continue;
        };
        (found[flen], flen) = (Some(upd), flen + 1);
        if flen == needed {
            break;
        }
    }
    if flen < needed {
        return None;
    }
    Some((found[0]?, found[needed - 1]?))
}

fn build_lookahead_2(
    ctx: FitContext,
    car: &NetworkCar,
    a_ctrs: [Option<u8>; 4],
    (lf, last, t_c, wide, base_b, shift): (usize, usize, i64, bool, f32, i64),
    entries: &mut Vec<CtrlEntry>,
    own_e: CtrlEntry,
) -> Option<(TargetUpdate, TailTape)> {
    const DIST_SQ: f32 = 220.0 * 220.0;
    let (same, frames, mut upd2) = (same_car(car), ctx.frames, None);
    for g in lf + 1..=(lf + 36).min(frames.len() - 1) {
        if ctx.timeline(g) - t_c > 18 {
            break;
        }
        let Some(other) = ctx.car_at(g, &same) else {
            break;
        };
        if all_counters(other) != a_ctrs {
            break;
        }
        let Some((p, v, w)) = fresh_pvw(other, g) else {
            continue;
        };
        let opp = |c: &NetworkCar| {
            c.life != car.life
                && c.body
                    .position
                    .as_ref()
                    .is_some_and(|op| (vec3(op.value) - p).length_squared() < DIST_SQ)
        };
        if frames[g].cars.iter().any(opp) {
            break;
        }
        let Some(u) = read_target_update(ctx, other, g, [p, v, w], (true, wide, base_b)) else {
            break;
        };
        if u.1 <= t_c || u.1 - t_c > 18 {
            break;
        }
        upd2 = Some(u);
        break;
    }
    upd2.map(|u2| {
        let orig = entries.len();
        let mut ext = (u2.0 + 1).min(frames.len() - 1);
        while ext + 1 < frames.len() && ctx.timeline(ext) - u2.1 < 4 {
            ext += 1;
        }
        for g in (last + 1)..=ext {
            if let Some(o) = ctx.car_at(g, &same) {
                entries.push(mk_entry(ctx.control_change_tick(g), network_controls(o)));
            }
        }
        let (mut tail, tlen) = ([TickCtrl::ZERO; MAX_TAIL_TICKS], (u2.1 - t_c) as usize);
        for (k, slot) in tail[..tlen].iter_mut().enumerate() {
            let e = controls_at_entry(entries, own_e, shift, t_c + 1 + k as i64);
            *slot = TickCtrl::new(e.1, e.2, e.3, e.4);
        }
        entries.truncate(orig);
        (u2, TailTape(tail, tlen))
    })
}

fn collect_entries_and_edges(
    ctx: FitContext,
    index: usize,
    lf: usize,
    car: &NetworkCar,
    (t_a, t_c, wide, shift_hint): (i64, i64, bool, i64),
) -> (Vec<CtrlEntry>, usize, bool, bool, bool, bool) {
    let (same, frames, mut entries) = (same_car(car), ctx.frames, Vec::<CtrlEntry>::new());
    let mut first = index.saturating_sub(3);
    while first > 0 && t_a - ctx.timeline(first) < 12 {
        first -= 1;
    }
    let mut last = (lf + 1).min(frames.len() - 1);
    while last + 1 < frames.len() && ctx.timeline(last) - t_c < 4 {
        last += 1;
    }
    if wide {
        while first > 0 && ctx.control_change_tick(first) + SHIFTS.end() >= t_a {
            first -= 1;
        }
    }
    for g in first..=last {
        if ctx.in_play(g)
            && let Some(o) = frames[g].cars.iter().find(&same)
        {
            let e = mk_entry(ctx.control_change_tick(g), network_controls(o));
            let ne = |p: &CtrlEntry| {
                (p.1.to_bits(), p.2.to_bits(), p.3, p.4) != (e.1.to_bits(), e.2.to_bits(), e.3, e.4)
            };
            if entries.last().is_none_or(ne) {
                entries.push(e);
            }
        }
    }
    let changes = entries.windows(2).any(|w| {
        w[1].0 + SHIFTS.end() >= t_a
            && w[1].0 + SHIFTS.start() <= t_c
            && ((w[0].1 - w[1].1).abs() > 0.1
                || (w[0].2 - w[1].2).abs() > 0.1
                || (w[0].3, w[0].4) != (w[1].3, w[1].4))
    });
    let ((hb_lo, hb_hi), (bst_lo, bst_hi)) = (
        (t_a - shift_hint - 6, t_c - shift_hint + 6),
        (t_a - shift_hint - 10, t_c - shift_hint + 10),
    );
    let (mut ef, mut el) = (first, last);
    while ef > 0 && ctx.timeline(ef) > bst_lo.min(hb_lo) {
        ef -= 1;
    }
    while el + 1 < frames.len() && ctx.timeline(el) < bst_hi.max(hb_hi) {
        el += 1;
    }
    let (mut hb_on, mut bst_on, mut bst_off, mut ctr_chg, mut raw0) =
        (false, false, false, false, None::<u8>);
    if ctx.fit_on_next_update {
        for g in ef..=el {
            let Some(o) = ctx.car_at(g, &same) else {
                continue;
            };
            let (tg, c) = (ctx.timeline(g), network_controls(o));
            if tg >= hb_lo && tg <= hb_hi {
                hb_on |= c.handbrake;
            }
            if tg >= bst_lo && tg <= bst_hi {
                (bst_on, bst_off) = (bst_on | c.boost, bst_off | !c.boost);
                if let Some(r) = raw_u8(&o.inputs.boost_active_raw) {
                    if let Some(p) = raw0 {
                        ctr_chg |= p != r;
                    } else {
                        raw0 = Some(r);
                    }
                }
            }
        }
    }
    (
        entries,
        last,
        changes,
        hb_on,
        (bst_on && bst_off) || ctr_chg,
        ctr_chg,
    )
}

/// Fits a timing shift of observed control switches over a grounded interval.
pub(in crate::infer) fn fit_ground_timing(
    ctx: FitContext,
    q: &FitQuery,
    scratch: &mut Arena,
    ball_parked: &mut bool,
    car_shift: Option<i64>,
) -> Option<GroundSchedule> {
    let frames = ctx.frames;
    let _ticks = ctx.ticks?;
    if !ctx.in_play(q.index) || !q.state.is_on_ground() {
        return None;
    }
    let (same, a_ctrs) = (same_car(q.car), all_counters(q.car));
    if a_ctrs.iter().flatten().any(|c| c % 2 == 1) {
        return None;
    }
    let wide = car_shift.is_some_and(|s| s >= WIDE_MIN_SHIFT);
    let t_a = ctx.timeline(q.index) - q.ticks_before as i64;
    let (fu, tgt) = find_targets(ctx, &same, (q.index, t_a, a_ctrs, wide, q.state.boost))?;
    let (t_b, lf, t_c) = (fu.1, tgt.0, tgt.1);
    let (ticks_ab, ticks_ac) = (t_b - t_a, t_c - t_a);
    if ticks_ab < 1 || (ticks_ac <= ticks_ab && !ctx.fit_on_next_update) || ticks_ac > 24 {
        return None;
    }
    if ctx.fit_on_next_update
        && (tgt.2[1] - q.state.phys.vel).dot(q.state.phys.rot_mat.z_axis) > 150.0
    {
        let mut g = lf + 1;
        while g < frames.len() && ctx.timeline(g) <= t_c + 4 {
            if let Some(o) = frames[g].cars.iter().find(&same)
                && raw_u8(&o.inputs.jump_active_raw) != a_ctrs[0]
            {
                return None;
            }
            g += 1;
        }
    }
    let shift_hint = car_shift.unwrap_or(0);
    let (mut entries, last, changes, hb_on, bst_edge, bst_ctr_chg) =
        collect_entries_and_edges(ctx, q.index, lf, q.car, (t_a, t_c, wide, shift_hint));
    let can_hb = ctx.fit_on_next_update && hb_on;
    let can_bst = ctx.fit_on_next_update && q.state.boost > 0.5 && bst_edge;
    if !ctx.fit_on_next_update && !changes {
        return None;
    }

    let (own, pw, nt) = (
        network_controls(q.car),
        if tgt.6 { 1.0 / 3.0 } else { 0.0 },
        ticks_ac as usize,
    );
    let own_e = mk_entry(t_a, own);
    let max_h = nt + if can_hb || can_bst { 18 } else { 0 };
    let can_b =
        can_bst || can_hb || q.state.is_boosting || own.boost || entries.iter().any(|e| e.4);
    let cfg = *scratch.cars()[0].get_config();
    let (near, fe, mut bc) = prepare_fast_sim(
        scratch,
        ball_parked,
        q.state,
        q.ball,
        (max_h, can_b, false),
        cfg,
    );
    let fill = |shift: i64, rel: Option<(i64, i64)>, out: &mut [TickCtrl]| {
        for (k, slot) in out.iter_mut().enumerate() {
            let tau = t_a + 1 + k as i64;
            let e = controls_at_entry(&entries, own_e, shift, tau);
            let mut tc = TickCtrl::new(e.1, e.2, e.3, e.4);
            if rel.is_some_and(|(from, to)| tau >= from && tau < to) {
                tc.boost = false;
            }
            *slot = tc;
        }
    };
    let ball_opt = near.then_some(q.ball);
    let sb = SimBall::new(scratch, ball_parked, &mut bc);
    let mut sim = TimingSim {
        st: q.state,
        tick: q.now,
        ball: ball_opt,
        fe,
        tgt,
        pw,
        sb,
        la2: None,
        p: [FastPrefix::new(), FastPrefix::new()],
        e: FastPrefix::new(),
        ca: [TickCtrl::ZERO; MAX_TICKS],
        ck: [0; MAX_TICKS],
        ba: [TickCtrl::ZERO; MAX_TICKS],
        seen: SeenTapes::new(),
    };
    let pref = if changes {
        car_shift.unwrap_or(0)
    } else {
        shift_hint
    };
    let (shift, mut best_phys, rec_shift) = sim.search_shift(&fill, (nt, pref, tgt.5, changes))?;

    let mut tape_arr = [TickCtrl::ZERO; MAX_TICKS];
    fill(shift, None, &mut tape_arr[..nt]);
    let tape = &mut tape_arr[..nt];
    if !ctx.fit_on_next_update {
        sim.search_latch(&entries, &fill, tape, (shift, best_phys, t_a, t_c));
    }
    sim.la2 = (can_hb || can_bst)
        .then(|| {
            let a = (lf, last, t_c, wide, tgt.4.unwrap_or(q.state.boost), shift);
            build_lookahead_2(ctx, q.car, a_ctrs, a, &mut entries, own_e)
        })
        .flatten();

    let (mut hb_imp, mut hb_base, mut bst_imp, mut ctrl_imp) = (false, None, false, false);
    if can_hb {
        let par = (0.04, 0.04, 0.94, 0.08, 0.88);
        let (p1, b) = sim.refine_handbrake(tape, true, par, Some(SHIFT_EARLY_EXIT_COST));
        if let Some(p) = p1 {
            (best_phys, hb_imp) = (p, true);
        } else {
            hb_base = b;
        }
    }
    if can_bst {
        let noff = !controls_at_entry(&entries, own_e, shift, t_c + 1).4;
        if let Some(p) = sim.refine_boost(tape, hb_base, bst_ctr_chg, noff) {
            (best_phys, bst_imp) = (p, true);
        }
    }
    if ctx.fit_on_next_update {
        let gt = GroundTarget {
            pos: tgt.2[0],
            vel: tgt.2[1],
            ang_vel: tgt.2[2],
            rot: tgt.3,
            pos_weight: pw,
            known_tick: tgt.6,
        };
        let rgc = |s: &mut TimingSim<'_>, bp: f32, tp: &mut [TickCtrl]| {
            let b = (
                &mut *s.sb.scratch,
                &mut *s.sb.parked,
                Some(&mut *s.sb.cache),
            );
            refine_ground_controls_with_fast(b, (q.ball, near), (*s.st, s.tick, bp), &gt, tp, &s.fe)
        };
        ctrl_imp = rgc(&mut sim, best_phys, tape);
        if can_hb && ctrl_imp {
            let par = (0.05, 0.05, 0.92, 0.05, 0.92);
            if let (Some(p1), _) = sim.refine_handbrake(tape, false, par, None) {
                hb_imp = true;
                let _ = rgc(&mut sim, p1, tape);
            }
        }
    }
    if !changes && !hb_imp && !bst_imp && !ctrl_imp {
        return None;
    }
    let ab = ticks_ab as usize;
    let mut sched = Vec::with_capacity(ab);
    let push = |s: &mut Vec<_>, t, c: TickCtrl| {
        s.push((t, c.throttle, c.steer, c.handbrake, c.boost, None))
    };
    push(&mut sched, q.now, tape[0]);
    for (k, &c) in tape.iter().enumerate().take(ab).skip(1) {
        if c != tape[k - 1] {
            push(&mut sched, q.now + 1 + k as u64, c);
        }
    }
    Some(GroundSchedule {
        end_tick: q.now + ticks_ab as u64,
        entries: sched,
        shift: rec_shift,
        jump_only: false,
    })
}

#[cfg(test)]
mod tests {
    use glam::Mat3A;
    use rocketsim::consts::ball::REST_Z;
    use rocketsim::{ActivationState, GameMode, Team};

    use super::super::{prepare_ball_mode, test_mk_soccar, test_roll_arena};
    use super::*;
    use crate::fast_air::ball_can_touch_any_surface;
    use crate::fast_plane::select_plane_for_pos;
    use crate::fast_roll::{ExactBallCache, is_soccar_fast_arena, soccar_world_for};
    use crate::testkit::{assert_vec_bits, load_soccar_meshes};

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    fn c(t: f32, s: f32, h: bool, b: bool) -> TickCtrl {
        TickCtrl::new(t, s, h, b)
    }
    fn mkc(x: f32, z: f32, vx: f32, b: f32) -> CarState {
        blk! { let mut s = CarState::DEFAULT; (s.phys.pos, s.phys.rot_mat, s.phys.vel, s.boost) = (Vec3A::new(x, 0.0, z), Mat3A::IDENTITY, Vec3A::new(vx, 0.0, 0.0), b); s.set_contact_flags(true, [true; 4]); s }
    }
    fn mkb(y: f32, vy: f32, act: Option<(ActivationState, f32)>) -> BallState {
        blk! { let mut b = BallState::DEFAULT; (b.phys.pos, b.phys.vel) = (Vec3A::new(0.0, y, REST_Z), Vec3A::new(0.0, vy, 0.0)); if let Some((a, d)) = act { (b.activation_state, b.deactivation_time) = (a, d); } b }
    }
    fn chk_car(f: &CarState, b: &CarState, tag: &str) {
        blk! {
            let (fp, bp) = (&f.phys, &b.phys);
            macro_rules! v { ($($x:ident $(.$sub:ident)?, $l:literal);*) => { $(assert_vec_bits(fp.$x $(.$sub)?, bp.$x $(.$sub)?, &format!("{tag} {}", $l));)* }; }
            v! { pos, "pos"; vel, "vel"; ang_vel, "ang_vel"; rot_mat.x_axis, "rot.x"; rot_mat.y_axis, "rot.y"; rot_mat.z_axis, "rot.z" }
            assert_eq!((f.boost.to_bits(), f.is_on_ground(), f.handbrake_val.to_bits()), (b.boost.to_bits(), b.is_on_ground(), b.handbrake_val.to_bits()), "{tag} scalar");
        }
    }
    fn tc(s: i64, pts: &[(i64, f32)], def: f32) -> f32 {
        pts.iter().find(|&&(k, _)| k == s).map_or(def, |&(_, v)| v)
    }
    fn sw(p: i64, mut f: impl FnMut(i64) -> f32) -> (i64, f32, Option<i64>) {
        blk! {
            let st = run_sweep_shifts(p, |s| (f(s), shift_index(s)));
            let mut best = st.zidx.unwrap(); let zc = st.costs[best].1;
            for (i, &(_, c)) in st.costs[..st.n].iter().enumerate() { if c < st.costs[best].1 - 1e-6 { best = i; } }
            let (s, c) = st.costs[best]; (s, c, (c < zc - 1e-6).then_some(s))
        }
    }
    fn chk_sw(
        p: i64,
        ev: Option<&[i64]>,
        en: Option<usize>,
        exp: (i64, f32, Option<i64>),
        mut f: impl FnMut(i64) -> f32,
    ) {
        blk! {
            let mut v = Vec::new(); let (s, cost, r) = sw(p, |x| { v.push(x); f(x) }); let mut seen = [false; NUM_SHIFTS];
            for &x in &v { assert!(!seen[shift_index(x)], "dup {x}"); seen[shift_index(x)] = true; }
            if let Some(ev) = ev { assert_eq!(v, ev); } else if let Some(n) = en { assert_eq!(v.len(), n); } else { assert!(v.len() < 45); }
            assert_eq!((s, cost.to_bits(), r), (exp.0, exp.1.to_bits(), exp.2));
        }
    }
    fn rf(
        sc: &mut Arena,
        bp: &mut bool,
        s: CarState,
        b: BallState,
        nb: bool,
        t: &[TickCtrl],
    ) -> (Option<FastCar>, Option<FastCar>, bool, usize, bool) {
        blk! {
            let fe = FastEnv::new(sc, &s, crate::hitbox::Hitbox::Octane.config());
            let mut c = ExactBallCache::new(sc, &s, b, t.len(), nb, false, false);
            let mut sb = SimBall::new(sc, bp, &mut c);
            let end = roll_fast_ground_mode::<false>(fe.init.unwrap(), &fe, &mut sb, t, |_, _| {});
            (fe.init, end, c.is_populated(), c.exact_len(), c.is_invalid())
        }
    }

    #[test]
    fn quantized_tape_dedup_groups_sub_lsb_and_splits_boundaries_and_buttons() {
        blk! {
            let (p, q) = (pack_quantized_tape, quantized_tape_eq);
            let b = [c(0.5039, -0.5, false, true), c(-0.0, 1.0, true, false), c(-1.0, 0.0, false, false)];
            let s = [c(0.5045, -0.499, false, true), c(0.0, 1.2, true, false), c(-1.2, -0.0, false, false)];
            let (mut bk, mut sk, mut dk) = ([0u32; 3], [0u32; 3], [0u32; 3]);
            assert!(p(&b, &mut bk) == p(&s, &mut sk) && bk == sk && q(&b, &s));
            for d in [[c(0.512, -0.5, false, true), b[1], b[2]], [c(0.5039, -0.490, false, true), b[1], b[2]], [c(0.5039, -0.5, true, true), b[1], b[2]], [c(0.5039, -0.5, false, false), b[1], b[2]], [b[0], c(0.0, f32::NAN, true, false), b[2]]] {
                let _ = p(&d, &mut dk); assert!(bk != dk && !q(&b, &d));
            }
        }
    }

    #[test]
    fn shift_early_exit_checks_adjacent_and_zero_and_rejects_loose_or_nan_costs() {
        macro_rules! ee { ($($p:expr, $pts:expr, $vis:expr, $n:expr => $es:expr, $ec:expr, $er:expr;)*) => { $(chk_sw($p, $vis, $n, ($es, $ec, $er), |x| tc(x, $pts, 1.0));)* }; }
        ee! {
            5, &[(5, 0.03), (4, 0.008), (6, 0.02), (0, 0.5)], Some(&[5, 4, 6, 0]), None => 4, 0.008, Some(4);
            5, &[(5, 0.02), (0, 0.02), (4, 0.08), (6, 0.08)], Some(&[5, 4, 6, 0]), None => 0, 0.02, None;
            0, &[(0, 0.03), (-1, 0.08), (1, 0.005)], Some(&[0, -1, 1]), None => 1, 0.005, Some(1);
            40, &[(40, 0.02), (39, 0.01), (0, 0.5)], Some(&[40, 39, 0]), None => 39, 0.01, Some(39);
            0, &[(0, 0.12), (-1, 0.15), (1, 0.15), (4, SHIFT_EARLY_EXIT_COST)], None, Some(13) => 4, SHIFT_EARLY_EXIT_COST, Some(4);
            3, &[(2, f32::NAN), (3, f32::NAN), (4, f32::NAN), (0, 0.5), (-10, 0.05), (-11, 0.25), (-9, 0.25), (-12, 0.45), (-8, 0.45)], None, None => -10, 0.05, Some(-10);
        }
    }

    #[test]
    fn sweep_shifts_coarse_to_fine_local_boundary_and_far_spike() {
        macro_rules! ctf { ($($p:expr, $en:expr => $es:expr, $ec:expr, $er:expr, $f:expr;)*) => { $(chk_sw($p, None, Some($en), ($es, $ec, $er), $f);)* }; }
        ctf! {
            2, 13 => -3, 0.10, Some(-3), |s: i64| 0.10 + 0.05 * (s + 3).abs() as f32;
            0, 16 => 8, 0.09, Some(8), |s| tc(s, &[(5, 0.22), (6, 0.15), (7, 0.12), (8, 0.09), (9, 0.14)], 0.50);
            0, 13 => 4, 0.12, Some(4), |s| if (4..=12).contains(&s) { 0.12 } else { 0.50 };
            0, 39 => 31, 0.01, Some(31), |s| tc(s, &[(31, 0.01), (30, 0.20), (32, 0.20), (29, 0.45), (33, 0.45), (-15, 0.30), (-16, 0.55), (-14, 0.55)], 1.0);
        }
    }

    #[test]
    fn fast_car_rejects_the_void_arena() {
        blk! {
            let mut a = Arena::new(GameMode::TheVoid); a.add_car(Team::Blue, rocketsim::CarBodyConfig::OCTANE);
            let cfg = crate::fast_plane::FastPlaneConfig::for_config(rocketsim::CarBodyConfig::OCTANE);
            assert!(!is_soccar_fast_arena(&a) && soccar_world_for(&a).is_none() && FastCar::init(a.get_car_state(0), &cfg, false, None).is_none());
        }
    }

    #[test]
    fn fast_mesh_promotion_and_exact_ball_cache_match_bullet_bit_for_bit() {
        blk! {
            if !load_soccar_meshes() { return; }
            let (mut sc, mut ra, mut bp) = (test_mk_soccar(), test_mk_soccar(), false); assert!(is_soccar_fast_arena(&sc));
            let cc = |t: &[TickCtrl]| t.iter().map(|x| x.to_car_controls(false)).collect::<Vec<_>>();
            let ck = |f: Option<FastCar>, r: &mut Arena, s, t, l| { let exp = test_roll_arena(r, s, cc(t)); chk_car(f.unwrap().state(), &exp, l); exp };
            let mut pk_b = mkb(-4000.0, 0.0, None); pk_b.phys.pos.x = -3000.0; prepare_ball_mode(&mut sc, &mut bp, None); assert!(bp);
            let (pst, pt) = (mkc(3540.0, 20.0, 1150.0, 50.0), [c(1.0, 0.0, false, false); 14]);
            let (pi, pe, _, _, _) = rf(&mut sc, &mut bp, pst, pk_b, false, &pt);
            assert!(matches!(pi, Some(FastCar::Plane(_))) && matches!(pe, Some(FastCar::Mesh(_))) && bp);
            ra.set_ball_state(pk_b); ra.sleep_ball(); ck(pe, &mut ra, pst, &pt, "plane_to_mesh");
            seed_arena(&mut ra, None, mkc(3560.0, 17.01, 700.0, 60.0), 0);
            let rst = (0..120).find_map(|_| { step_arena::<false>(&mut ra, c(0.5, 0.0, false, false).to_car_controls(false)); let s = *ra.get_car_state(0); (select_plane_for_pos(s.phys.pos).is_none() && s.is_on_ground() && s.world_contact_normal().is_none() && s.phys.pos.z > 30.0).then_some(s) }).unwrap();
            let rt = [c(0.5, 0.2, false, false); 6];
            let (ri, re, _, _, _) = rf(&mut sc, &mut bp, rst, pk_b, false, &rt);
            assert!(matches!(ri, Some(FastCar::Mesh(_)))); ck(re, &mut ra, rst, &rt, "curved_ramp");
            let (gst, rb, gt) = (mkc(0.0, 17.01, 600.0, 40.0), mkb(260.0, 2500.0, None), [c(1.0, -0.2, false, false); 12]);
            assert!(ball_can_touch_any_surface(&gst, &rb, 12, false, false) && bp);
            let (_, ge, pop, elen, inv) = rf(&mut sc, &mut bp, gst, rb, true, &gt);
            assert!(!bp && pop && elen == 13 && !inv);
            ra.set_ball_state(rb); ra.refresh_car_contact_state(0); ra.clear_persistent_manifolds();
            let ref_g = ck(ge, &mut ra, gst, &gt, "rolling_ball"); sc.set_ball_state(rb);
            chk_car(&test_roll_arena(&mut sc, gst, cc(&gt)), &ref_g, "post_cache_bullet_restore");
            prepare_ball_mode(&mut sc, &mut bp, None); assert!(bp);
            let (wd, ac) = (ActivationState::WantsDeactivation, ActivationState::Active);
            let (_, e0, p0, _, i0) = rf(&mut sc, &mut bp, gst, mkb(260.0, 2500.0, Some((wd, 2.05))), true, &gt[..4]);
            assert!(e0.is_none() && i0 && !p0 && bp);
            let (_, em, _, em_l, _) = rf(&mut sc, &mut bp, gst, mkb(210.0, 15.0, Some((ac, 2.0))), true, &gt[..4]);
            assert!(em.is_none() && !bp && em_l <= 1);
        }
    }

    #[test]
    fn probe_screened_sweep_shifts_matches_exact_selection_and_limits_exact_evals() {
        blk! {
            let ec = |s: i64| match s { 0 => 0.40, 4 | 5 => 0.095, 6 => 0.088, _ => 0.50 + 0.02 * s.unsigned_abs() as f32 };
            let pc = |s: i64| match s { 4 | 5 => (0.085, 100usize), 6 => (0.091, 101usize), _ => (ec(s) + 0.004, shift_index(s)) };
            let mut ev = Vec::new();
            let scr = run_sweep_shifts(5, pc).finish_verified(true, &mut |s| { ev.push(s); ec(s) }).unwrap();
            let er = sw(5, ec);
            assert!((scr.0, scr.1.to_bits(), scr.2) == (er.0, er.1.to_bits(), er.2) && (scr.0, ev.len(), ev[0]) == (6, 3, 0) && ev.contains(&5) && ev.contains(&6));
            ev.clear();
            let p2 = |s| (tc(s, &[(2, 0.015), (0, 0.019)], 0.5), shift_index(s));
            let tied = run_sweep_shifts(2, p2).finish_verified(true, &mut |s| { ev.push(s); tc(s, &[(0, 0.020), (2, 0.020 - 5e-7)], 0.5) }).unwrap();
            assert!(ev == [0, 2] && (tied.0, tied.1.to_bits(), tied.2) == (0, 0.020f32.to_bits(), None));
        }
    }
}
