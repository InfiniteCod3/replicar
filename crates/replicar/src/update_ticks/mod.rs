//! Update-tick inference: the tick whose server state each body update shows.

mod ball;
mod chains;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::{Quat, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::CarBodyConfig;

use crate::decode::{CarLife, GameState, NetworkBody, NetworkFrame, NetworkReplay};
use crate::hitbox::Hitbox;
use ball::{BallHit, ball_hit_interval_ticks};
use chains::{
    ChainPacket, RawRun, Timeline, ballistic_apex_interval, chain_runs, implied_interval_ticks,
    keep_owned, owned_entries,
};

macro_rules! pstructs {
    ($($(#[$m:meta])* $s:ident { $($f:ident: $t:ty),+ $(,)? })+) => {
        $($(#[$m])* pub struct $s { $(pub $f: $t),+ })+
    };
}
macro_rules! tstructs {
    ($($(#[$m:meta])* $s:ident $(<$lt:lifetime>)? ($($t:ty),+));+ $(;)?) => {
        $($(#[$m])* struct $s $(<$lt>)? ($($t),+);)+
    };
}
macro_rules! mk {
    (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { Self { $($f: $v,)* $(..$r)? } };
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}
macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

pstructs!(
    #[derive(Debug, Clone, Default, PartialEq)]
    UpdateTicks {
        ball: Vec<Option<u32>>, cars: BTreeMap<(CarLife, FrameIndex), u32>,
        car_median: Vec<Option<u32>>, ball_car_offset: Option<f32>,
        bridged_hits: usize, lag_free: bool, car_runs: Vec<CarRun>,
        car_run_of: BTreeMap<(CarLife, FrameIndex), usize>,
        ball_runs: Vec<BallRun>, ball_run_of: Vec<Option<usize>>,
    }
    #[derive(Debug, Clone, PartialEq)]
    BallRun { entries: Vec<(FrameIndex, i64)>, lo: i64, hi: i64, start: i64 }
    #[derive(Debug, Clone, PartialEq)]
    CarRun { life: CarLife, entries: Vec<(FrameIndex, i64)>, lo: i64, hi: i64, start: i64 }
);

#[derive(Debug, Clone, Copy, Default)]
pub struct Withheld<'a>(pub Option<&'a [bool]>);

impl Withheld<'_> {
    pub(crate) fn contains(self, frame: usize) -> bool {
        self.0.and_then(|w| w.get(frame).copied()).unwrap_or(false)
    }
}

/// A unit quaternion from replay x, y, z, w, or `None` when non-finite or degenerate.
#[must_use]
pub fn quaternion(xyzw: [f32; 4]) -> Option<Quat> {
    let q = Quat::from_xyzw(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
    (q.is_finite() && q.length_squared() > 1e-8).then(|| q.normalize())
}

tblk! {
fn empty_ticks(n: usize, off: Option<f32>, hits: usize) -> UpdateTicks {
    mk!(UpdateTicks =>
        ball = vec![None; n]; ball_run_of = vec![None; n]; car_median = vec![None; n];
        ball_car_offset = off; bridged_hits = hits; ..UpdateTicks::default()
    )
}
fn finish_lag_free(net: &NetworkReplay, lags: Option<(&[u32], Withheld<'_>)>) -> UpdateTicks {
    let mut ticks = empty_ticks(net.frames.len(), None, 0);
    for fr in &net.frames {
        let f = fr.index;
        let lag = match lags {
            Some((_, wh)) if wh.contains(f.get()) => continue,
            Some((ls, _)) => ls[f.get()],
            None => 0,
        };
        if updated_at(fr.ball.as_ref(), f) { ticks.ball[f.get()] = Some(lag); }
        for c in &fr.cars {
            if updated_at(Some(&c.body), f) {
                ticks.car_median[f.get()] = Some(lag);
                ticks.cars.insert((c.life, f), lag);
            }
        }
    }
    ticks
}
}

/// Every update at its frame's own tick: for a replay recorded without network delay.
#[must_use]
pub fn lag_free(network: &NetworkReplay) -> UpdateTicks {
    finish_lag_free(network, None)
}

tblk! {
const CONSENSUS_MAX_LAG: usize = 3;
const CONSENSUS_STATES: usize = CONSENSUS_MAX_LAG + 1;
fn is_active(fr: &NetworkFrame) -> bool {
    fr.game_state.as_ref().is_some_and(|s| s.value == GameState::Active)
}
fn updated_at(body: Option<&NetworkBody>, frame: FrameIndex) -> bool {
    body.and_then(|b| b.position.as_ref()).is_some_and(|p| p.frame == frame)
}
fn apex_input_active(frames: &[NetworkFrame], life: CarLife, fa: usize, fb: usize) -> bool {
    let mut pb: Option<f32> = None;
    for (f, fr) in frames.iter().enumerate().take(fb + 1).skip(fa) {
        let Some(c) = fr.cars.iter().find(|c| c.life == life) else { continue };
        let i = &c.inputs;
        let odd = [&i.boost_active_raw, &i.jump_active_raw, &i.dodge_active_raw].into_iter()
            .any(|v| v.as_ref().is_some_and(|x| x.value % 2 == 1));
        if odd || i.double_jump_active_raw.as_ref()
            .is_some_and(|v| v.frame.get() == f && v.value % 2 == 1) { return true; }
        if let Some(b) = c.boost.as_ref().filter(|b| b.frame.get() == f) {
            if pb.is_some_and(|p| b.value + 0.1 < p) { return true; }
            pb = Some(b.value);
        }
    }
    false
}
fn near_half_tick(rt: f64) -> bool { rt.is_finite() && (rt.rem_euclid(1.0) - 0.5).abs() < 0.25 }
fn link_residual(pkts: &[ChainPacket], f1: usize, f2: usize, dp: i64, is_b: bool) -> Option<f32> {
    let get = |f| pkts.binary_search_by_key(&f, |p| p.frame).ok().map(|i| &pkts[i]);
    let (pa, pb) = (get(f1)?, get(f2)?);
    if let Some(err) = implied_interval_ticks(pa, pb).map(|imp| (imp - dp as f32).abs())
        .filter(|&e| e <= 0.25) { return Some(err); }
    (!is_b).then(|| ballistic_apex_interval(pa, pb)).flatten()
        .filter(|&(d, _)| d == dp).map(|(_, e)| e)
}
fn moving_bodies_across(a: &NetworkFrame, b: &NetworkFrame) -> usize {
    let mv = |ba: &NetworkBody, bb: &NetworkBody| {
        let va = ba.linear_velocity.as_ref().filter(|v| v.frame == a.index);
        let vb = bb.linear_velocity.as_ref().filter(|v| v.frame == b.index);
        va.zip(vb).is_some_and(|(x, y)| norm(x.value).max(norm(y.value)) > 150.0)
    };
    let ball = usize::from(a.ball.as_ref().zip(b.ball.as_ref()).is_some_and(|(x, y)| mv(x, y)));
    let cars = b.cars.iter().filter(|cb| {
        a.cars.iter().find(|c| c.life == cb.life).is_some_and(|ca| mv(&ca.body, &cb.body))
    }).count();
    ball + cars
}
}
tstructs! {
    #[derive(Clone, Copy)] Bucket(i64, u32, u32, f32, bool);
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)] DpCost(u64, u64, u64, u64, u64);
    BallIn<'a>(&'a [ChainPacket], &'a [RawRun], &'a [BallHit], &'a BTreeMap<(usize, usize), i64>);
    CarIn<'a>(
        &'a BTreeMap<CarLife, Vec<ChainPacket>>, &'a [(CarLife, RawRun)],
        &'a BTreeMap<(CarLife, usize, usize), i64>
    );
    #[derive(Clone, Copy)] Edge(i64, i64, Option<(i64, u64)>, bool, bool, u64, bool);
    #[derive(Debug, Clone, Copy)] CarSample(Vec3A, Vec3A, Quat, Vec3A);
}
tblk! {
#[derive(Clone, Copy)] struct LinkVotes { len: u8, overflow: u32, b: [Bucket; 4] }
impl Default for LinkVotes {
    fn default() -> Self {
        Self { len: 0, overflow: 0, b: [Bucket(0, 0, 0, f32::INFINITY, false); 4] }
    }
}
impl LinkVotes {
    fn record(&mut self, d: i64, err: f32, is_b: bool) {
        let (tight, bt, n) = (u32::from(err <= 0.15), is_b && err <= 0.05, usize::from(self.len));
        if let Some(x) = self.b[..n].iter_mut().find(|x| x.0 == d) {
            (x.1, x.2, x.3, x.4) = (x.1.saturating_add(1), x.2.saturating_add(tight),
                x.3.min(err), x.4 | bt);
        } else if n < self.b.len() {
            (self.b[n], self.len) = (Bucket(d, 1, tight, err, bt), self.len + 1);
        } else {
            self.overflow = self.overflow.saturating_add(1);
        }
    }
    fn resolve(&self, df: i64, sm: i64, rt1: f64, rt2: f64) -> Option<(i64, u64, bool)> {
        let s = &self.b[..usize::from(self.len)];
        let tot = s.iter().map(|x| x.1).fold(self.overflow, u32::saturating_add);
        let best = s.iter().max_by(|a, b| a.1.cmp(&b.1)
            .then_with(|| (a.0 == df).cmp(&(b.0 == df)))
            .then_with(|| b.3.total_cmp(&a.3)).then_with(|| b.0.cmp(&a.0)))?;
        let dis = tot.saturating_sub(best.1);
        if best.0 == df { return (best.1 >= dis).then_some((df, u64::from(best.1), false)); }
        let delta = (best.0 - df).abs();
        (best.0 >= 1 && delta <= 2).then_some(())?;
        let non_m = sm > 0 && df != sm;
        if best.1 >= 2 {
            let maj = if non_m { best.1 >= dis.saturating_mul(2) }
                else { best.1 > dis.saturating_mul(2) && best.3 <= 0.08 };
            return (maj && best.2 >= 2).then_some((best.0, u64::from(best.1), true));
        }
        let half = near_half_tick(rt1) || near_half_tick(rt2);
        (dis == 0 && non_m && best.0 == sm && delta == 1
            && ((best.3 <= 0.12 && half) || (best.4 && sm <= 5))).then_some((best.0, 1, true))
    }
}
impl DpCost {
    const ZERO: Self = Self(0, 0, 0, 0, 0);
    const INF: Self = Self(u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX);
}
fn dp_edge_cost(e: &Edge, prev: DpCost, pl: usize, cl: usize) -> DpCost {
    macro_rules! sa { ($x:expr, $v:expr) => { $x = $x.saturating_add($v) }; }
    let (Edge(df, mg, link, wh_e, goal_fr, mov, near_h), dl, mut c) =
        (*e, cl.abs_diff(pl) as u64, prev);
    if goal_fr { sa!(c.2, dl); } else {
        let ad = df + pl as i64 - cl as i64;
        if let Some((dp, w)) = link {
            let diff = (ad - dp).unsigned_abs();
            if diff > 0 {
                let ew = if dp == df { w.max(mov) } else { w };
                sa!(c.1, ew.saturating_mul(diff));
                if dp == df && df == mg && mov > 0 { sa!(c.0, ew.saturating_mul(diff)); }
                else if diff > 1 && mov > 0 { sa!(c.0, ew.saturating_mul(diff - 1)); }
            }
            if ad == 0 && df > 0 { sa!(c.0, w); }
        } else if wh_e { sa!(c.2, dl); } else if dl > 0 {
            let nmr = mg > 0 && df != mg && ad == mg && (df - mg).abs() == 1;
            if !(nmr && near_h) && mov > 0 {
                if nmr { sa!(c.1, 1); } else { sa!(c.0, dl.saturating_mul(mov)); }
            }
            if ad == 0 && df > 0 && mov > 0 { sa!(c.0, mov); }
            sa!(c.2, dl);
        }
    }
    sa!(c.3, u64::from(dl > 0)); sa!(c.4, cl as u64);
    c
}
fn fill_span_links(
    step: &mut [Option<(i64, u64)>], gap: &[i64], mon: &[i64], tl: &Timeline<'_>,
    sv: BTreeMap<(usize, usize), LinkVotes>, mg: i64,
) -> bool {
    let mut ord: Vec<_> = sv.into_iter().collect();
    ord.sort_by_key(|&((f1, f2), _)| (f2 - f1, f1, f2));
    let mut slip = false;
    for ((f1, f2), votes) in ord {
        if !(f1 + 1..=f2).all(|g| step[g].is_none()) { continue; }
        let (df, sm) = (mon[f2] - mon[f1], mg.saturating_mul((f2 - f1) as i64));
        let Some((dp, w, is_slip)) = votes.resolve(df, sm, tl.real_tick(f1), tl.real_tick(f2))
            else { continue };
        if !is_slip {
            if mg > 0 && (f1 + 1..=f2).all(|g| gap[g] == mg) {
                for g in f1 + 1..=f2 { step[g] = Some((gap[g], w)); }
            }
            continue;
        }
        if mg <= 0 { continue; }
        let mut bad = (f1 + 1..=f2).filter(|&g| gap[g] != mg);
        if let (Some(sg), None) = (bad.next(), bad.next()) && gap[sg] + (dp - df) >= 1 {
            for g in f1 + 1..=f2 {
                step[g] = Some((if g == sg { gap[g] + (dp - df) } else { gap[g] }, w));
            }
            slip = true;
        }
    }
    slip
}
fn lag_free_consensus(
    net: &NetworkReplay, tl: &Timeline<'_>, wh: Withheld<'_>, bi: BallIn<'_>, ci: CarIn<'_>,
) -> UpdateTicks {
    let (frs, n) = (&net.frames, net.frames.len());
    if n < 2 { return lag_free(net); }
    let (mut mon, mut gap) = (vec![0i64; n], vec![0i64; n]);
    let (mut max_lag, mut is_act) = (vec![0usize; n], vec![false; n]);
    is_act[0] = is_active(&frs[0]);
    let (mut gc, mut gt) = (BTreeMap::<i64, usize>::new(), 0usize);
    for f in 1..n {
        is_act[f] = is_active(&frs[f]);
        mon[f] = tl.tick(f).max(mon[f - 1]); gap[f] = mon[f] - mon[f - 1];
        max_lag[f] = gap[f].clamp(0, CONSENSUS_MAX_LAG as i64) as usize;
        if is_act[f - 1] && is_act[f] && !wh.contains(f - 1) && !wh.contains(f) && gap[f] > 0 {
            *gc.entry(gap[f]).or_default() += 1; gt += 1;
        }
    }
    let mg = gc.into_iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .filter(|&(_, c)| gt > 0 && c * 2 >= gt).map_or(0, |(g, _)| g);
    let hits: BTreeSet<(usize, usize)> = bi.2.iter().map(|h| (h.frame_a, h.frame_b)).collect();
    let (mut cv, mut sv) =
        (vec![LinkVotes::default(); n], BTreeMap::<(usize, usize), LinkVotes>::new());
    let mut rec =
        |r: &RawRun, pkts: &[ChainPacket], is_b: bool, skip: &dyn Fn(usize, usize) -> bool| {
        for p in r.entries.windows(2) {
            let ((f1, k1), (f2, k2)) = (p[0], p[1]);
            let dp = k2 - k1;
            if f2 <= f1 || f2 - f1 > 6 || dp < 1 || tl.tick(f1) < mon[f1]
                || tl.tick(f2) < mon[f2] || skip(f1, f2) { continue; }
            let Some(err) = (dp == mon[f2] - mon[f1]).then_some(0.0)
                .or_else(|| link_residual(pkts, f1, f2, dp, is_b)) else { continue };
            if f2 - f1 == 1 { cv[f2].record(dp, err, is_b); }
            else { sv.entry((f1, f2)).or_default().record(dp, err, is_b); }
        }
    };
    for r in bi.1 {
        rec(r, bi.0, true, &|a, b| hits.contains(&(a, b)) || bi.3.contains_key(&(a, b)));
    }
    for (l, r) in ci.1 {
        if let Some(p) = ci.0.get(l) { rec(r, p, false, &|a, b| ci.2.contains_key(&(*l, a, b))); }
    }
    let (mut step_link, mut has_slip): (Vec<Option<(i64, u64)>>, bool) = (vec![None; n], false);
    for f in 1..n {
        if let Some((d, w, sl)) = cv[f].resolve(gap[f], mg, tl.real_tick(f - 1), tl.real_tick(f)) {
            (step_link[f], has_slip) = (Some((d, w)), has_slip || sl);
        }
    }
    has_slip |= fill_span_links(&mut step_link, &gap, &mon, tl, sv, mg);
    if !has_slip { return lag_free(net); }
    let (mut pc, mut back) = ([DpCost::INF; CONSENSUS_STATES], vec![[0u8; CONSENSUS_STATES]; n]);
    pc[0] = DpCost::ZERO;
    let best_prev = |c: &[DpCost; CONSENSUS_STATES]| {
        (0..CONSENSUS_STATES).min_by_key(|&l| c[l]).unwrap_or(0)
    };
    for f in 1..n {
        let mut cc = [DpCost::INF; CONSENSUS_STATES];
        let goal_fr = !is_act[f] && is_act[f - 1]
            && frs[f].game_state.as_ref().is_some_and(|s| s.value == GameState::PostGoalScored);
        if !is_act[f] && !goal_fr {
            let bp = best_prev(&pc); (cc[0], back[f][0]) = (pc[bp], bp as u8);
        } else if (!is_act[f - 1] && is_act[f]) || (is_act[f] && gap[f] > 32) {
            let bp = best_prev(&pc);
            for cl in 0..=max_lag[f] {
                let mut c = pc[bp]; c.4 = c.4.saturating_add(cl as u64);
                (cc[cl], back[f][cl]) = (c, bp as u8);
            }
        } else {
            let wh_e = wh.contains(f) || wh.contains(f - 1);
            let mov = if wh_e { 0 } else { moving_bodies_across(&frs[f - 1], &frs[f]) as u64 };
            let near_h = step_link[f].is_none() && !wh_e
                && (near_half_tick(tl.real_tick(f - 1)) || near_half_tick(tl.real_tick(f)));
            let edge = Edge(gap[f], mg, step_link[f], wh_e, goal_fr, mov, near_h);
            for cl in 0..=max_lag[f] {
                let (mut best_c, mut best_p) = (DpCost::INF, 0usize);
                for pl in 0..=max_lag[f - 1] {
                    if pc[pl] != DpCost::INF {
                        let c = dp_edge_cost(&edge, pc[pl], pl, cl);
                        if c < best_c { (best_c, best_p) = (c, pl); }
                    }
                }
                (cc[cl], back[f][cl]) = (best_c, best_p as u8);
            }
        }
        pc = cc;
    }
    let mut lags = vec![0u32; n];
    let mut cur = (0..=max_lag[n - 1]).min_by_key(|&l| pc[l]).unwrap_or(0);
    for f in (0..n).rev() { (lags[f], cur) = (cur as u32, usize::from(back[f][cur])); }
    finish_lag_free(net, Some((&lags, wh)))
}
fn chain_packet(body: &NetworkBody, frame: FrameIndex) -> Option<ChainPacket> {
    let pos = body.position.as_ref().filter(|v| v.frame == frame)?;
    let vel = body.linear_velocity.as_ref().filter(|v| v.frame == frame)?;
    Some(ChainPacket { frame: frame.get(), pos: pos.value, vel: vel.value })
}
fn norm(v: [f32; 3]) -> f32 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() }
fn cosine(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (na, nb) = (norm(a), norm(b));
    if na > 1.0 && nb > 1.0 { (0..3).map(|i| a[i] * b[i]).sum::<f32>() / (na * nb) } else { 0.0 }
}
fn infer_impl(
    network: &NetworkReplay, loadout_hitboxes: bool, withheld: Withheld,
    bridges: &BTreeMap<(CarLife, usize, usize), i64>, ball_bridges: &BTreeMap<(usize, usize), i64>,
) -> UpdateTicks {
    let frs = &network.frames;
    let ok = |a: usize, b: usize| {
        b > a && (a..=b).all(|f| is_active(&frs[f]) && !withheld.contains(f))
    };
    let tl = Timeline::new(frs);
    let vel_ok = |a: &ChainPacket, b: &ChainPacket, dt: i64, mv: f32, mc: f32, dv: f32| {
        let (na, nb) = (norm(a.vel), norm(b.vel));
        ok(a.frame, b.frame) && tl.tick(b.frame) - tl.tick(a.frame) <= dt
            && na.min(nb) > mv && cosine(a.vel, b.vel) >= mc && (na - nb).abs() <= dv * na.max(nb)
    };
    let ball_pkts: Vec<ChainPacket> = frs.iter()
        .filter_map(|f| chain_packet(f.ball.as_ref()?, f.index)).collect();
    let mut ball_hits: Vec<BallHit> = Vec::new();
    let mut ball_runs = chain_runs(&tl, &ball_pkts, 1.0,
        |a, b| vel_ok(a, b, 12, 300.0, 0.97, 0.25),
        |a, b, d_lo, d_hi| {
            ok(a.frame, b.frame).then_some(())?;
            if let Some(&d) = ball_bridges.get(&(a.frame, b.frame))
                && d >= d_lo.max(1) && d <= d_hi { return Some(d); }
            (tl.tick(b.frame) - tl.tick(a.frame) <= 16).then_some(())?;
            let (d, ticks_after_a, ball_pos) = ball_hit_interval_ticks(a, b, d_lo, d_hi)?;
            ball_hits.push(mk!(BallHit => frame_a = a.frame; frame_b = b.frame;
                ticks_after_a = ticks_after_a; ball_pos = ball_pos));
            Some(d)
        });
    let (mut chains, mut dodging) = (BTreeMap::<CarLife, Vec<ChainPacket>>::new(),
        BTreeMap::<CarLife, Vec<usize>>::new());
    let (mut samples, mut hitboxes) = (BTreeMap::<(CarLife, usize), CarSample>::new(),
        BTreeMap::<CarLife, CarBodyConfig>::new());
    let flat = if loadout_hitboxes { crate::hitbox::flat_floor_poses(network, withheld) }
        else { HashMap::new() };
    for fr in frs {
        let f = fr.index;
        for c in &fr.cars {
            if c.inputs.dodge_active_raw.as_ref()
                .is_some_and(|d| d.frame == f && d.value % 2 == 1)
            {
                dodging.entry(c.life).or_default().push(f.get());
            }
            let Some(pkt) = chain_packet(&c.body, f) else { continue };
            hitboxes.entry(c.life).or_insert_with(|| if loadout_hitboxes {
                let tbl = c.body_product_id.as_ref().and_then(|b| Hitbox::of_body(b.value));
                let pose = c.player.as_ref().and_then(|pk| flat.get(pk).copied());
                Hitbox::resolve_with_pose(tbl, pose).unwrap_or_default().config()
            } else { Hitbox::default().config() });
            if let Some(rot) = c.body.rotation.as_ref().and_then(|r| quaternion(r.value)) {
                let ang = c.body.angular_velocity_raw.as_ref().map_or([0.0; 3], |v| v.value);
                samples.insert((c.life, f.get()),
                    CarSample(pkt.pos.into(), pkt.vel.into(), rot, Vec3A::from(ang) * 0.01));
            }
            chains.entry(c.life).or_default().push(pkt);
        }
    }
    let (mut car_runs, mut car_owned) = (Vec::<(CarLife, RawRun)>::new(), Vec::<Vec<bool>>::new());
    for (life, pkts) in &chains {
        let dodges = dodging.get(life).map_or(&[][..], Vec::as_slice);
        let runs = chain_runs(&tl, pkts, 0.75,
            |a, b| vel_ok(a, b, 32, 350.0, 0.95, 0.4)
                && !dodges.iter().any(|f| (a.frame..=b.frame).contains(f)),
            |a, b, d_lo, d_hi| {
                ok(a.frame, b.frame).then_some(())?;
                if let Some(&d) = bridges.get(&(*life, a.frame, b.frame)) { return Some(d); }
                (tl.tick(b.frame) - tl.tick(a.frame) <= 32).then_some(())?;
                let (d, _) = ballistic_apex_interval(a, b)?;
                ((d_lo.max(1)..=d_hi).contains(&d)
                    && !apex_input_active(frs, *life, a.frame, b.frame)).then_some(d)
            });
        car_owned.extend(owned_entries(&runs));
        car_runs.extend(runs.into_iter().map(|r| (*life, r)));
    }
    let (mut equal, mut total) = (0usize, 0usize);
    for r in ball_runs.iter().chain(car_runs.iter().map(|(_, r)| r)) {
        for p in r.entries.windows(2) {
            (total, equal) = (total + 1,
                equal + usize::from(p[1].1 - p[0].1 == tl.tick(p[1].0) - tl.tick(p[0].0)));
        }
    }
    if total >= 200 && equal as f64 >= 0.9 * total as f64 {
        let mut ticks = if equal == total { lag_free(network) } else {
            lag_free_consensus(network, &tl, withheld,
                BallIn(&ball_pkts, &ball_runs, &ball_hits, ball_bridges),
                CarIn(&chains, &car_runs, bridges))
        };
        ticks.lag_free = true;
        return ticks;
    }
    let ball_owned = owned_entries(&ball_runs);
    let owned_car_runs: Vec<_> = car_runs.iter().zip(&car_owned)
        .map(|((l, r), o)| (*l, keep_owned(r, o))).collect();
    let offset = ball::estimate_ball_car_offset(
        &ball_hits, &ball_runs, &owned_car_runs, &samples, &hitboxes,
    );
    if let Some(off) = offset { ball::place_ball_runs(&mut ball_runs, &owned_car_runs, off); }
    let mut ticks = empty_ticks(frs.len(), offset, ball_hits.len());
    let map_e = |r: &RawRun| r.entries.iter().map(|&(f, k)| (FrameIndex(f as u32), k)).collect();
    fn push_own(r: &RawRun, own: &[bool], tl: &Timeline, mut cb: impl FnMut(usize, u32)) {
        for (&(f, k), &o) in r.entries.iter().zip(own) {
            if o { cb(f, (tl.tick(f) - (r.start + k)).max(0) as u32); }
        }
    }
    for (r, own) in ball_runs.iter().zip(&ball_owned) {
        let idx = ticks.ball_runs.len();
        push_own(r, own, &tl, |f, lag| (ticks.ball[f], ticks.ball_run_of[f]) = (Some(lag), Some(idx)));
        ticks.ball_runs.push(
            mk!(BallRun => entries = map_e(r); lo = r.lo; hi = r.hi; start = r.start),
        );
    }
    let mut per_f: Vec<Vec<u32>> = vec![Vec::new(); frs.len()];
    for ((life, r), own) in car_runs.iter().zip(&car_owned) {
        let idx = ticks.car_runs.len();
        push_own(r, own, &tl, |f, lag| {
            per_f[f].push(lag);
            let key = (*life, FrameIndex(f as u32));
            ticks.cars.insert(key, lag); ticks.car_run_of.insert(key, idx);
        });
        ticks.car_runs.push(
            mk!(CarRun => life = *life; entries = map_e(r); lo = r.lo; hi = r.hi; start = r.start),
        );
    }
    for (f, mut vals) in per_f.into_iter().enumerate() {
        if !vals.is_empty() {
            vals.sort_unstable();
            ticks.car_median[f] = Some(vals[vals.len() / 2]);
        }
    }
    ticks
}
}

/// Infer every update's tick from the chained motion of the ball and the cars.
#[must_use]
pub fn infer(network: &NetworkReplay, loadout_hitboxes: bool, withheld: Withheld) -> UpdateTicks {
    infer_bridged(network, loadout_hitboxes, withheld, &BTreeMap::new())
}

/// As `infer`, with car bridge intervals in ticks by `(car life, first frame, second frame)`.
#[must_use]
pub fn infer_bridged(
    network: &NetworkReplay,
    loadout_hitboxes: bool,
    withheld: Withheld,
    bridges: &BTreeMap<(CarLife, usize, usize), i64>,
) -> UpdateTicks {
    infer_with_bridges(
        network,
        loadout_hitboxes,
        withheld,
        bridges,
        &BTreeMap::new(),
    )
}

/// As `infer_bridged`, also accepting exact ball intervals from a ball-only RocketSim rollout.
#[must_use]
pub(crate) fn infer_with_bridges(
    network: &NetworkReplay,
    loadout_hitboxes: bool,
    withheld: Withheld,
    bridges: &BTreeMap<(CarLife, usize, usize), i64>,
    ball_bridges: &BTreeMap<(usize, usize), i64>,
) -> UpdateTicks {
    infer_impl(network, loadout_hitboxes, withheld, bridges, ball_bridges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ActorId, NetworkCar, NetworkInputs};
    use crate::testkit::{frame, moving_body, replay, sent};

    const TRUE_BEF: [i64; 16] = [2, 0, 3, 1, 3, 0, 2, 1, 3, 0, 1, 2, 3, 0, 2, 1];
    const VEL: [f32; 3] = [1200.0, 300.0, 0.0];

    tblk! {
        fn life(a: i32) -> CarLife { CarLife { actor: ActorId(a), created: FrameIndex(0) } }
        fn ftick(i: usize) -> f32 { 4.0 * i as f32 + 0.3 * (i % 3) as f32 }
        fn bfr(i: usize, t: f32, dt: f32, st: Option<f32>) -> NetworkFrame {
            let mut f = frame(i as u32, t / 120.0, dt / 120.0);
            f.ball = st.map(|s| {
                moving_body(i as u32, [VEL[0] * s / 120.0, VEL[1] * s / 120.0, 400.0], VEL)
            });
            f
        }
        fn ball_replay() -> NetworkReplay {
            replay((0..TRUE_BEF.len()).map(|i| {
                bfr(i, ftick(i), 4.0, Some(4.0 * i as f32 - TRUE_BEF[i] as f32))
            }).collect())
        }
        fn lcar(a: i32, i: usize, v: [f32; 3], st: f32) -> NetworkCar {
            mk!(NetworkCar => life = life(a); player = None; player_link_active = false;
                team = None; body_product_id = None;
                body = moving_body(i as u32, [v[0] * st / 120.0, v[1] * st / 120.0, 20.0], v);
                boost = None; boost_raw = None;
                inputs = NetworkInputs::default(); spawn_pose = None)
        }
        fn inf(net: &NetworkReplay, hb: bool) -> UpdateTicks { infer(net, hb, Withheld::default()) }
        fn clag(t: &UpdateTicks, a: i32, f: usize) -> Option<u32> {
            t.cars.get(&(life(a), FrameIndex(f as u32))).copied()
        }
        fn tldp(tl: &Timeline<'_>, a: Option<u32>, b: Option<u32>, f: usize) -> i64 {
            tl.tick(f) - i64::from(b.unwrap()) - (tl.tick(f - 1) - i64::from(a.unwrap()))
        }
        fn gap_net(n: usize, og: f32, ov: &[usize], ex: &[(usize, f32)], st: &[(usize, GameState)],
            out: Option<(usize, bool)>) -> (UpdateTicks, NetworkReplay)
        {
            let (mut gaps, mut states) = (vec![4.0f32; n], vec![GameState::Active; n]);
            (gaps[0], states[0]) = (0.0, GameState::Countdown);
            ov.iter().for_each(|&i| gaps[i] = og);
            ex.iter().for_each(|&(i, g)| gaps[i] = g);
            st.iter().for_each(|(i, s)| states[*i] = s.clone());
            let (v1, v2) = ([900.0f32, 200.0, 0.0], [-700.0f32, 500.0, 0.0]);
            let (mut rt, mut c1, mut prev, mut frs) = (0.0f32, 0i64, 0.0f32, Vec::with_capacity(n));
            for (i, (&g, gs)) in gaps.iter().zip(&states).enumerate() {
                if i > 0 { rt += g; }
                if out.map(|x| x.0) == Some(i) { c1 -= 1; }
                let hide = out.is_some_and(|(of, only)| only && (i == of || i + 1 == of));
                let mut fr = bfr(
                    i, rt, if i == 0 { 4.0 } else { rt - prev }, (!hide).then_some((4 * i) as f32),
                );
                fr.game_state = Some(sent(gs.clone(), i as u32));
                fr.cars.push(lcar(1, i, v1, (4 * i as i64 + c1) as f32));
                if !hide { fr.cars.push(lcar(2, i, v2, (4 * i) as f32)); }
                prev = rt; frs.push(fr);
            }
            let net = replay(frs); (inf(&net, false), net)
        }
        #[test] fn whole_tick_updates_get_their_exact_tick() {
            let t = inf(&ball_replay(), true);
            (0..TRUE_BEF.len()).for_each(|i| assert_eq!(t.ball[i].map(i64::from),
                Some(ftick(i).round() as i64 - (4 * i as i64 - TRUE_BEF[i]))));
        }
        #[test] fn fractional_ticks_are_rejected() {
            let mut net = ball_replay();
            for (i, f) in net.frames.iter_mut().enumerate() {
                f.ball.as_mut().unwrap().position.as_mut().unwrap().value[0] +=
                    0.5 * (i % 2) as f32 * VEL[0] / 120.0;
            }
            assert!(inf(&net, true).ball.iter().all(Option::is_none));
        }
        #[test] fn no_chain_bridges_a_withheld_frame() {
            let mut net = ball_replay(); net.frames[5].ball = net.frames[4].ball.clone();
            let wh: Vec<bool> = (0..TRUE_BEF.len()).map(|i| i == 5).collect();
            let t = infer(&net, true, Withheld(Some(&wh)));
            assert!(t.ball[5].is_none() && t.ball[4].is_some() && t.ball[6].is_some());
        }
        #[test] fn high_fps_updates_chain_across_multi_frame_gaps() {
            let frs = (0..40usize).map(|f| {
                bfr(f, f as f32, 1.0, (f % 4 == 0).then(|| (f - (f / 4) % 2) as f32))
            }).collect();
            let t = inf(&replay(frs), true);
            (0..40).step_by(4).for_each(|f| assert_eq!(t.ball[f], Some(((f / 4) % 2) as u32)));
        }
        #[test] fn early_arrival_jitter_does_not_shatter_chain() {
            let fts = [0.0f32, 4.0, 8.0, 12.0, 15.7, 19.8, 23.8, 27.8, 31.8, 35.8];
            let sts = [0i64, 3, 7, 10, 14, 15, 22, 26, 30, 34];
            let frs = fts.iter().zip(&sts).enumerate().map(|(i, (&ft, &st))| {
                bfr(i, ft, if i == 0 { 4.0 } else { ft - fts[i - 1] }, Some(st as f32))
            }).collect();
            let t = inf(&replay(frs), true); assert_eq!(t.ball_runs.len(), 1);
            fts.iter().zip(&sts).enumerate().for_each(|(i, (&ft, &st))|
                assert_eq!(t.ball[i], Some((ft.round() as i64 - st) as u32)));
        }
        #[test] fn run_bounds_exclude_high_violation_jitter_starts() {
            let t = inf(&ball_replay(), true);
            assert_eq!((t.ball_runs.len(), t.ball_runs[0].lo, t.ball_runs[0].hi),
                (1, t.ball_runs[0].start, t.ball_runs[0].start));
        }
        #[test] fn lag_free_consensus_fixes_half_tick_rounding_slips() {
            let n = 85usize;
            let (t, net) = gap_net(n, 3.0, &[10, 44], &[(13, 5.0), (40, 5.0)], &[], None);
            let tl = Timeline::new(&net.frames); assert!(t.lag_free);
            for f in 1..n {
                let lag = t.ball[f].unwrap();
                assert!(lag <= (tl.tick(f) - tl.tick(f - 1)).max(0) as u32
                    && t.car_median[f] == Some(lag)
                    && clag(&t, 1, f) == Some(lag) && clag(&t, 2, f) == Some(lag));
                if f >= 2 { assert_eq!(tldp(&tl, t.ball[f - 1], t.ball[f], f), 4); }
            }
            for out in [None, Some((30, false)), Some((30, true))] {
                let (ot, _) = gap_net(n, 4.0, &[], &[], &[], out);
                assert!(ot.lag_free && ot.ball.iter().flatten().all(|&l| l == 0)
                    && ot.cars.values().all(|&l| l == 0)
                    && (out.is_some() || ot.ball.iter().all(Option::is_some)));
            }
        }
        #[test] fn lag_free_consensus_resets_across_inactive_segments() {
            let (n, st) = (130usize, [(61, GameState::PostGoalScored),
                (62, GameState::ReplayPlayback), (63, GameState::Countdown)]);
            let (t, net) = gap_net(n, 3.0, &[12, 26, 40, 76, 92, 108], &[(55, 5.0)], &st, None);
            let tl = Timeline::new(&net.frames); assert!(t.lag_free);
            for f in 1..n {
                let lag = t.ball[f].unwrap();
                assert!(lag <= (tl.tick(f) - tl.tick(f - 1)).max(0) as u32
                    && lag <= CONSENSUS_MAX_LAG as u32);
            }
            (2..61usize).chain(65..n).for_each(|f| {
                assert_eq!(tldp(&tl, t.ball[f - 1], t.ball[f], f), 4);
            });
            assert_eq!([t.ball[60], t.ball[61], t.ball[62], t.ball[63], t.ball[64], t.ball[108]],
                [Some(1), Some(1), Some(0), Some(0), Some(3), Some(0)]);
        }
        #[test] fn ballistic_apex_chains_car_run_across_vertical_reversal() {
            const DT: f32 = 1.0 / 120.0;
            let tlags: [i64; 15] = [1, 2, 0, 3, 1, 2, 0, 1, 2, 0, 1, 2, 3, 1, 2];
            let (mut pb, mut vb) = (vec![[0.0f32, 0.0, 600.0]], vec![[0.0f32, 0.0, 150.0]]);
            for _ in 0..80 {
                let (pv, pp) = (*vb.last().unwrap(), *pb.last().unwrap());
                let nv = [pv[0], pv[1], pv[2] - 650.0 * DT]; vb.push(nv);
                pb.push([pp[0] + nv[0] * DT, pp[1] + nv[1] * DT, pp[2] + nv[2] * DT]);
            }
            let arc = |bf: Option<usize>, hf: Option<usize>| replay((0..tlags.len()).map(|i| {
                let st = (4 * (i as i64 + 1) - tlags[i]) as usize;
                let mut vel = vb[st];
                if hf == Some(i) { (vel[0], vel[2]) = (vel[0] + 120.0, vel[2] + 40.0); }
                let mut c = lcar(7, i, vel, st as f32);
                c.body = moving_body(i as u32, pb[st], vel);
                if bf == Some(i) { c.inputs.boost_active_raw = Some(sent(1, i as u32)); }
                let mut fr = bfr(i, 4.0 * (i as f32 + 1.0) + 0.3 * (i % 3) as f32, 4.0, None);
                fr.cars.push(c); fr
            }).collect());
            let (l, net) = (life(7), arc(None, None));
            let cv = |f: usize| net.frames[f].cars[0].body.linear_velocity.as_ref().unwrap().value;
            assert!(cv(0)[2] > 120.0 && cv(tlags.len() - 1)[2] < -150.0
                && (1..tlags.len()).any(|f| cosine(cv(f - 1), cv(f)) < 0.0));
            let (t, tl) = (inf(&net, false), Timeline::new(&net.frames));
            assert_eq!((t.car_runs.len(), t.car_runs[0].entries.len()), (1, tlags.len()));
            tlags.iter().enumerate().for_each(|(i, &bef)|
                assert_eq!(clag(&t, 7, i), Some((tl.tick(i) - (4 * i as i64 - bef)) as u32)));
            for net in [arc(Some(7), None), arc(None, Some(7))] {
                let t = inf(&net, false);
                assert!(t.car_runs.len() == 2 && !t.cars.contains_key(&(l, FrameIndex(7))));
            }
        }
        #[test] fn lag_free_consensus_never_dumps_lag_onto_moving_modal_frame() {
            let cases = [
                (gap_net(110, 3.0, &[12, 24, 36, 56, 72, 88], &[], &[], None), 110usize, 46usize,
                    400.0f32, true),
                (gap_net(90, 5.0, &[10, 20, 30], &[(50, 1.0)], &[], None), 90, 50, 500.0, false),
            ];
            for ((_, mut net), n, pf, dv, bounded) in cases {
                net.frames[pf].cars.iter_mut().filter_map(|c| c.body.linear_velocity.as_mut())
                    .for_each(|v| v.value[0] += dv);
                if let Some(v) = net.frames[pf].ball.as_mut()
                    .and_then(|b| b.linear_velocity.as_mut()) { v.value[1] -= dv; }
                let (t, tl) = (inf(&net, false), Timeline::new(&net.frames)); assert!(t.lag_free);
                for f in 2..n {
                    let (g, ad) = (tl.tick(f) - tl.tick(f - 1),
                        tldp(&tl, clag(&t, 1, f - 1), clag(&t, 1, f), f));
                    if bounded { assert!((3..=4).contains(&ad)); }
                    if g == 4 { assert_eq!(ad, 4); }
                }
            }
        }
    }
}
