//! Shared multi-car snapshot seeding, subset arenas, and `ArenaSnapshot` prefix rollout caches.

use std::{collections::HashMap, ops::Range};

use glam::Vec3A;
use replicar_format::{
    CarStatus, Team,
    record::{Car, Controls, Frame},
};
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState, CarControls, CarState,
    DemoMode, GameMode, Team as RsTeam,
};

use crate::fast_air::ball_can_touch_any_surface;
use crate::fast_roll::{first_tape_diff, make_no_pads_soccar_config};
use crate::hitbox::Hitbox;
use crate::restore;
use crate::traj_refine::{
    BALL_GUARD_DIST, MAX_PADS, PAD_SKIP_DIST_SQ, ball_untouched_ok, car_at, car_flags, flags,
    has_own_ball_contact, min_ball_dist, rot_error_rad, soccar_pad_positions,
};

#[inline]
pub(crate) fn copy_slice<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

#[inline]
fn ensure_snap_slot(snaps: &mut Vec<ArenaSnapshot>, idx: usize) -> &mut ArenaSnapshot {
    if idx >= snaps.len() {
        snaps.resize_with(idx + 1, ArenaSnapshot::new);
    }
    &mut snaps[idx]
}

fn seed_car(arena: &mut Arena, li: usize, st: CarState, ctrl: Option<CarControls>) {
    arena.reset_car_transient_contacts(li);
    arena.seed_car_state(li, st);
    if let Some(c) = ctrl {
        arena.set_car_controls(li, c);
    }
}

fn finish_seed(arena: &mut Arena, n: usize, use_pads: bool, n_pads: usize, cds: &[f32]) {
    (0..n).for_each(|li| arena.refresh_car_sticky_gate(li));
    if use_pads {
        (0..n_pads)
            .for_each(|i| arena.set_boost_pad_cooldown_fast(i, cds.get(i).copied().unwrap_or(0.0)));
    }
}

#[inline]
pub(crate) fn frame_ball(fr: &Frame) -> BallState {
    BallState {
        phys: restore::phys(&fr.state.ball.body),
        tick_count_since_kickoff: fr.state.ball.ticks_since_kickoff,
        ..BallState::default()
    }
}

/// Restores `car` and rebases `last_extra_hit_tick` from `src_tick` to `dst_tick`.
pub(crate) fn restore_car_rebased(c: &Car, src: u64, dst: u64) -> Option<(CarState, Option<u64>)> {
    let mut st = restore::car_state(c).ok()?;
    let orig = st.last_extra_hit_tick;
    st.last_extra_hit_tick = orig.and_then(|t| dst.checked_sub(src.checked_sub(t)?));
    Some((st, orig))
}

type BuiltArena = (Arena, Vec<usize>, [u8; 16]);

fn build_arena(m: GameMode, p: bool, hb: &[Hitbox], tm: &[Team], mk: Option<u16>) -> BuiltArena {
    let cfg = if m == GameMode::Soccar && !p {
        make_no_pads_soccar_config()
    } else {
        let mut c = ArenaConfig::new(m);
        (
            c.mem_weight_mode,
            c.mutators.demo_mode,
            c.mutators.boost_pads_enabled,
        ) = (ArenaMemWeightMode::Balanced, DemoMode::Disabled, p);
        c
    };
    let mut ar = Arena::new_with_config(cfg);
    for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
        ar.step_tick();
    }
    let (mut l2g, mut g2l) = (Vec::new(), [u8::MAX; 16]);
    for (pl, (&hb, &t)) in hb
        .iter()
        .zip(tm)
        .enumerate()
        .filter(|&(pl, _)| mk.is_none_or(|m| pl < 16 && (m & (1u16 << pl)) != 0))
    {
        if pl < 16 {
            g2l[pl] = l2g.len() as u8;
        }
        let team = [RsTeam::Blue, RsTeam::Orange][usize::from(matches!(t, Team::Orange))];
        ar.add_car(team, hb.config());
        l2g.push(pl);
    }
    (ar, l2g, g2l)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct OtherSample {
    pub(crate) player: usize,
    pub(crate) idx: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct SceneRollSpec<'a> {
    pub(crate) p: usize,
    pub(crate) steps: usize,
    pub(crate) save_snaps_len: usize,
    pub(crate) l0: usize,
    pub(crate) other_samples: &'a [OtherSample],
}

impl SceneRollSpec<'static> {
    pub(crate) const fn simple(p: usize, steps: usize, save_snaps_len: usize) -> Self {
        Self::spec(p, steps, save_snaps_len, 0, &[])
    }
}

impl<'a> SceneRollSpec<'a> {
    const fn spec(
        p: usize,
        steps: usize,
        save_snaps_len: usize,
        l0: usize,
        other_samples: &'a [OtherSample],
    ) -> Self {
        Self {
            p,
            steps,
            save_snaps_len,
            l0,
            other_samples,
        }
    }

    pub(crate) const fn with_samples(
        p: usize,
        steps: usize,
        l0: usize,
        other_samples: &'a [OtherSample],
    ) -> Self {
        Self::spec(p, steps, steps, l0, other_samples)
    }
}

#[derive(Clone, Default)]
pub(crate) struct SceneRollOut {
    pub(crate) cars: Vec<CarState>,
    pub(crate) ball: Vec<BallState>,
    pub(crate) other_end0: Vec<CarState>,
    pub(crate) other_states: Vec<CarState>,
}

impl SceneRollOut {
    fn prepare(&mut self, steps: usize, other_len: usize) {
        self.truncate(0, 0);
        self.other_end0.clear();
        self.other_states.resize(other_len, CarState::DEFAULT);
        self.cars.reserve(steps);
        self.ball.reserve(steps);
    }

    pub(crate) fn truncate(&mut self, steps: usize, keep_others: usize) {
        self.cars.truncate(steps);
        self.ball.truncate(steps);
        self.other_states.truncate(keep_others);
    }

    fn copy_prefix(&mut self, src: &Self, n: usize, cfg: &SceneRollSpec<'_>) -> usize {
        self.prepare(cfg.steps, cfg.other_samples.len());
        self.cars.extend_from_slice(&src.cars[..n]);
        self.ball.extend_from_slice(&src.ball[..n]);
        if cfg.l0 > 0 && n >= cfg.l0 {
            self.other_end0.extend_from_slice(&src.other_end0);
        }
        let ot = cfg
            .other_samples
            .partition_point(|o| o.idx < n)
            .min(src.other_states.len());
        self.other_states[..ot].copy_from_slice(&src.other_states[..ot]);
        ot
    }
}

#[derive(Default)]
pub(crate) struct SceneSnap {
    pub(crate) cars: Vec<(CarState, Option<u64>)>,
    pub(crate) sim_tick: u64,
    pub(crate) ball: BallState,
    pub(crate) pads: Vec<f32>,
    pub(crate) n_pads: usize,
    pub(crate) use_pads: bool,
    ball_parkable: bool,
    pub(crate) active_mask: u16,
    pub(crate) steps: usize,
    pub(crate) controls: Vec<CarControls>,
}

impl SceneSnap {
    pub(crate) fn is_active(&self, pl: usize) -> bool {
        pl < 16 && (self.active_mask & (1u16 << pl)) != 0
    }
}

/// Reusable per-tick `ArenaSnapshot` prefix cache (zero heap allocations after warmup).
#[derive(Default)]
pub(crate) struct ScenePrefixCache {
    pub(crate) snaps: Vec<ArenaSnapshot>,
    pub(crate) out: SceneRollOut,
    tape: Vec<Controls>,
    range: (usize, usize),
    meta: (u16, bool, bool, usize, usize, usize),
}

impl ScenePrefixCache {
    pub(crate) fn truncate(&mut self, steps: usize, keep_others: usize) {
        (self.meta.4, self.range.1) = (steps, self.range.1.min(steps.saturating_sub(self.range.0)));
        self.tape.truncate(steps);
        self.out.truncate(steps, keep_others);
    }
}

type ArenaPair = (
    [Option<(Arena, u64, bool)>; 2],
    Option<Vec<usize>>,
    [u8; 16],
);

struct ArenaPool {
    full: ArenaPair,
    subsets: HashMap<u16, ArenaPair>,
    hitboxes: Vec<Hitbox>,
    teams: Vec<Team>,
    players: usize,
}

impl ArenaPool {
    fn select(&mut self, active_mask: u16, use_pads: bool) -> SelectedArena<'_> {
        let n = self.players;
        let all = if n <= 16 {
            ((1u32 << n) - 1) as u16
        } else {
            u16::MAX
        };
        let is_sub = n <= 16 && active_mask != all && active_mask != 0;
        let pair = if is_sub {
            self.subsets
                .entry(active_mask)
                .or_insert_with(|| ([None, None], None, [u8::MAX; 16]))
        } else {
            &mut self.full
        };
        let slot = pair.0[usize::from(use_pads)].get_or_insert_with(|| {
            let mask = is_sub.then_some(active_mask);
            let (ar, l2g, g2l) = build_arena(
                GameMode::Soccar,
                use_pads,
                &self.hitboxes,
                &self.teams,
                mask,
            );
            if is_sub && pair.1.is_none() {
                (pair.1, pair.2) = (Some(l2g), g2l);
            }
            (ar, restore::EXTRA_HIT_WARMUP_TICKS, false)
        });
        SelectedArena {
            arena: &mut slot.0,
            tick: &mut slot.1,
            ball_parked: is_sub.then_some(&mut slot.2),
            l2g: pair.1.as_deref(),
            g2l: pair.2,
            players: n,
        }
    }
}

type L0Guard<'a> = &'a mut dyn FnMut(&[CarState], &BallState, &[CarState]) -> bool;

enum StepHook<'a> {
    None,
    Guard(L0Guard<'a>),
    Save(&'a mut Vec<ArenaSnapshot>, usize, usize),
}

struct SelectedArena<'a> {
    arena: &'a mut Arena,
    tick: &'a mut u64,
    ball_parked: Option<&'a mut bool>,
    l2g: Option<&'a [usize]>,
    g2l: [u8; 16],
    players: usize,
}

impl SelectedArena<'_> {
    #[inline]
    fn arena_idx(&self, pl: usize) -> Option<usize> {
        self.l2g.map_or(Some(pl), |_| {
            (self.g2l[pl] != u8::MAX).then(|| usize::from(self.g2l[pl]))
        })
    }

    #[inline]
    fn restore(&mut self, snap: &ArenaSnapshot, ball_parked: bool) {
        self.arena.restore_snapshot(snap);
        *self.tick = self.arena.tick_count();
        if let Some(bp) = self.ball_parked.as_deref_mut() {
            *bp = ball_parked;
        }
    }

    fn seed(&mut self, snap: &SceneSnap, p: usize, ov: Option<(CarState, Option<u64>)>) -> bool {
        *self.tick = self.arena.tick_count();
        if snap.use_pads {
            self.arena.reset_boost_pad_car_samples();
        }
        self.arena.clear_persistent_manifolds();
        let n = self.l2g.map_or(self.players, <[usize]>::len);
        if let Some(bp) = self.ball_parked.as_deref_mut()
            && snap.ball_parkable
        {
            if !std::mem::replace(bp, true) {
                let mut parked = BallState::default();
                parked.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
                self.arena.set_ball_state(parked);
                self.arena.sleep_ball();
            }
        } else {
            self.arena.set_ball_state(snap.ball);
            if let Some(bp) = self.ball_parked.as_deref_mut()
                && std::mem::replace(bp, false)
            {
                (0..n).for_each(|li| self.arena.refresh_car_contact_state(li));
            }
        }
        for li in 0..n {
            let pl = self.l2g.map_or(li, |l| l[li]);
            let (mut st, age) = ov.filter(|_| pl == p).unwrap_or(snap.cars[pl]);
            st.last_extra_hit_tick = age.and_then(|a| self.tick.checked_sub(a));
            seed_car(self.arena, li, st, None);
        }
        finish_seed(self.arena, n, snap.use_pads, snap.n_pads, &snap.pads);
        self.ball_parked.as_deref().copied().unwrap_or(false)
    }

    #[inline]
    fn read_rebased(&self, li: usize, dst_tick: u64, fallback: Option<u64>) -> CarState {
        let mut st = *self.arena.get_car_state(li);
        st.last_extra_hit_tick =
            restore::rebase_last_extra_hit(st.last_extra_hit_tick, *self.tick, dst_tick, fallback);
        st
    }

    fn read_player(&self, snap: &SceneSnap, pl: usize, dst: u64) -> Option<CarState> {
        Some(self.read_rebased(
            self.arena_idx(pl)?,
            dst,
            snap.cars[pl].0.last_extra_hit_tick,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_range<const PROBE: bool>(
        &mut self,
        s: &SceneSnap,
        c: &SceneRollSpec<'_>,
        (rng, mut ot): (Range<usize>, usize),
        ov: Option<u64>,
        tp: Option<&[Controls]>,
        o: &mut SceneRollOut,
        mut hook: StepHook<'_>,
    ) -> bool {
        let n = self.l2g.map_or(self.players, <[usize]>::len);
        let lp = self.arena_idx(c.p).expect("p");
        for step in rng {
            for li in 0..n {
                let pl = self.l2g.map_or(li, |l| l[li]);
                let ctrl = tp
                    .filter(|_| pl == c.p)
                    .map_or(s.controls[step * self.players + pl], |t| {
                        restore::controls(&t[step])
                    });
                self.arena.set_car_controls(li, ctrl);
            }
            if PROBE {
                self.arena.step_tick_probe();
            } else {
                self.arena.step_tick();
            }
            *self.tick += 1;
            let dst = s.sim_tick + step as u64 + 1;
            o.cars.push(self.read_rebased(lp, dst, ov));
            let bs = *self.arena.get_ball_state();
            o.ball.push(bs);
            if c.l0 > 0 && step + 1 == c.l0 {
                o.other_end0.extend(
                    (0..self.players).map(|pl| self.read_player(s, pl, dst).unwrap_or_default()),
                );
                if let StepHook::Guard(ref mut chk) = hook
                    && !chk(&o.cars, &bs, &o.other_end0)
                {
                    return false;
                }
            }
            while let Some(&os) = c.other_samples.get(ot).filter(|os| os.idx == step) {
                if let Some(st) = self.read_player(s, os.player, dst) {
                    o.other_states[ot] = st;
                }
                ot += 1;
            }
            if let StepHook::Save(ref mut snaps, st, end) = hook
                && step + 1 < end
            {
                self.arena
                    .save_snapshot(ensure_snap_slot(snaps, step + 1 - st));
            }
        }
        true
    }

    fn run_cache_save<const PROBE: bool>(
        &mut self,
        s: &SceneSnap,
        c: &SceneRollSpec<'_>,
        ec: &mut ScenePrefixCache,
        st: (usize, usize),
        sv: (usize, usize),
    ) {
        let (hit, hook) = (
            s.cars[c.p].0.last_extra_hit_tick,
            StepHook::Save(&mut ec.snaps, sv.0, sv.1),
        );
        self.step_range::<PROBE>(
            s,
            c,
            (st.0..c.steps, st.1),
            hit,
            Some(&ec.tape[..c.steps]),
            &mut ec.out,
            hook,
        );
    }
}

fn pad_hits(pos: Vec3A, prev: u64, avail: u64, pads: &[Vec3A]) -> u64 {
    let (mut hits, mut m) = (0u64, if pos.z > 440.0 { 0 } else { avail & !prev });
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        hits |= u64::from(pos.distance_squared(pads[i]) < PAD_SKIP_DIST_SQ) << i;
    }
    hits
}

fn active_cars_and_pads(sp: &[Frame], p: usize, pl: usize, av: u64, pp: &[Vec3A]) -> (u16, bool) {
    let pos_at = |fr: &Frame, q: usize| {
        fr.state
            .cars
            .get(q)?
            .as_ref()
            .map(|c| Vec3A::from(c.body.position))
    };
    if pl > 16 {
        let pad = av != 0
            && sp.iter().any(|fr| {
                (0..pl).any(|q| pos_at(fr, q).is_some_and(|x| pad_hits(x, 0, av, pp) != 0))
            });
        return (u16::MAX, pad);
    }
    let (mut nb, mut pds) = ([false; 16], [0u64; 16]);
    for fr in sp {
        let bp = Vec3A::from(fr.state.ball.body.position);
        fr.game
            .ball_contacts
            .iter()
            .filter_map(|b| b.player)
            .map(usize::from)
            .filter(|&q| q < pl)
            .for_each(|q| nb[q] = true);
        for q in 0..pl {
            if let Some(pos) = pos_at(fr, q) {
                nb[q] |= pos.distance_squared(bp) < 650.0 * 650.0;
                pds[q] |= pad_hits(pos, pds[q], av, pp);
            }
        }
    }
    let mut mask = 1u16 << p;
    loop {
        let prev = mask;
        let (ab, ap) = (0..pl)
            .filter(|&a| mask & (1 << a) != 0)
            .fold((false, 0u64), |(b, pd), a| (b | nb[a], pd | pds[a]));
        for q in 0..pl {
            if mask & (1 << q) != 0 {
                continue;
            }
            let near_c = sp.iter().any(|fr| {
                pos_at(fr, q).is_some_and(|po| {
                    (0..pl).any(|a| {
                        mask & (1 << a) != 0
                            && pos_at(fr, a)
                                .is_some_and(|pa| po.distance_squared(pa) < 550.0 * 550.0)
                    })
                })
            });
            if (ab && nb[q]) || (pds[q] & ap) != 0 || near_c {
                mask |= 1 << q;
            }
        }
        if mask == prev {
            break;
        }
    }
    (mask, (0..pl).any(|a| mask & (1 << a) != 0 && pds[a] != 0))
}

type FullSeed<'a> = (&'a mut Arena, &'a mut u64, &'a mut [Option<u64>]);

/// Reusable multi-car RocketSim arena pool with lazy active-car subsets and prefix snapshot caches.
pub(crate) struct SceneArena {
    pool: ArenaPool,
    pad_positions: &'static [Vec3A],
    pub(crate) n_pads: usize,
    pub(crate) players: usize,
    pub(crate) exact_cache: ScenePrefixCache,
    pub(crate) probe_cache: ScenePrefixCache,
    boundary_snap: ArenaSnapshot,
    scratch: (Vec<CarState>, Vec<CarControls>, Vec<Option<u64>>),
    tmp_snap: SceneSnap,
}

impl SceneArena {
    pub(crate) fn new(hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        Self::build(hitboxes, teams, GameMode::Soccar, true)
    }

    pub(crate) fn new_no_pads(hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        Self::build(hitboxes, teams, GameMode::Soccar, false)
    }

    #[cfg(test)]
    pub(crate) fn new_void_test(hitboxes: &[Hitbox], teams: &[Team], with_pads: bool) -> Self {
        Self::build(hitboxes, teams, GameMode::TheVoid, with_pads)
    }

    #[cfg(test)]
    pub(crate) fn full_nopads_mut(&mut self) -> &mut Arena {
        &mut self.pool.full.0[0].as_mut().expect("nopads").0
    }

    #[cfg(test)]
    pub(crate) fn restore_full_nopads_from_exact(&mut self, idx: usize) {
        let a = &mut self.pool.full.0[0].as_mut().expect("nopads").0;
        a.restore_snapshot(&self.exact_cache.snaps[idx]);
    }

    fn build(hb: &[Hitbox], tm: &[Team], mode: GameMode, with_pads: bool) -> Self {
        let (w, pl, sp) = (
            restore::EXTRA_HIT_WARMUP_TICKS,
            hb.len(),
            mode == GameMode::Soccar && with_pads,
        );
        let np = (build_arena(mode, false, hb, tm, None).0, w, false);
        let pd = with_pads.then(|| (build_arena(mode, true, hb, tm, None).0, w, false));
        let n_pads = pd
            .as_ref()
            .filter(|_| sp)
            .map_or(0, |(a, _, _)| a.num_boost_pads().min(MAX_PADS));
        Self {
            pool: ArenaPool {
                full: ([Some(np), pd], None, [0; 16]),
                subsets: HashMap::new(),
                hitboxes: hb.to_vec(),
                teams: tm.to_vec(),
                players: pl,
            },
            pad_positions: if sp { soccar_pad_positions() } else { &[] },
            n_pads,
            players: pl,
            exact_cache: ScenePrefixCache::default(),
            probe_cache: ScenePrefixCache::default(),
            boundary_snap: ArenaSnapshot::new(),
            tmp_snap: SceneSnap::default(),
            scratch: (
                Vec::with_capacity(pl),
                Vec::with_capacity(pl),
                Vec::with_capacity(pl),
            ),
        }
    }

    pub(crate) fn fill_snap_from_frame(
        &self,
        fr: &[Frame],
        from: usize,
        p: usize,
        steps: usize,
        park: bool,
        out: &mut SceneSnap,
    ) -> bool {
        let Some(fr0) = fr.get(from).filter(|_| from + steps < fr.len()) else {
            return false;
        };
        let (pl_cnt, max_dt) = (self.players, steps as f32 / 120.0 + 0.10);
        let avail_pads = (0..self.n_pads.min(64))
            .filter(|&i| fr0.state.pad_cooldowns.get(i).copied().unwrap_or(0.0) <= max_dt)
            .fold(0u64, |acc, i| acc | (1 << i));
        let (mask, use_pads) = active_cars_and_pads(
            &fr[from..=from + steps],
            p,
            pl_cnt,
            avail_pads,
            self.pad_positions,
        );
        let inactive = |pl: usize| pl_cnt <= 16 && (mask & (1u16 << pl)) == 0;
        out.cars.clear();
        for pl in 0..pl_cnt {
            let row = car_at(fr, from, pl);
            if inactive(pl) && row.is_some() {
                out.cars.push((CarState::DEFAULT, None));
            } else if let Some(Ok(st)) = row.map(restore::car_state) {
                let hit = st
                    .last_extra_hit_tick
                    .and_then(|t| fr0.sim_tick.checked_sub(t));
                out.cars.push((st, hit));
            } else {
                return false;
            }
        }
        let ball = frame_ball(fr0);
        let ball_parkable = park
            && min_ball_dist(fr, p, from, from + steps) >= BALL_GUARD_DIST
            && !has_own_ball_contact(fr, p, from, from + steps)
            && (0..pl_cnt).all(|pl| {
                inactive(pl)
                    || !ball_can_touch_any_surface(&out.cars[pl].0, &ball, steps, true, true)
            });
        out.pads.clear();
        if use_pads {
            let cds = &fr0.state.pad_cooldowns;
            out.pads
                .extend((0..self.n_pads).map(|i| cds.get(i).copied().unwrap_or(0.0)));
        }
        out.controls.clear();
        out.controls.reserve(steps * pl_cnt);
        for row in &fr[from..from + steps] {
            for pl in 0..pl_cnt {
                let c = row.state.cars.get(pl).and_then(Option::as_ref);
                out.controls.push(match (inactive(pl), c) {
                    (false, Some(car)) => restore::controls(&car.controls),
                    (true, Some(_)) => CarControls::default(),
                    (true, None) if park => CarControls::default(),
                    _ => return false,
                });
            }
        }
        out.sim_tick = fr0.sim_tick;
        (out.ball, out.n_pads, out.use_pads) = (ball, self.n_pads, use_pads);
        (out.ball_parkable, out.active_mask, out.steps) = (ball_parkable, mask, steps);
        true
    }

    pub(crate) fn seed_and_cache_exact(
        &mut self,
        snap: &SceneSnap,
        cfg: &SceneRollSpec<'_>,
        tp: &[Controls],
        out: &mut SceneRollOut,
    ) -> bool {
        let len = cfg.steps;
        if len == 0 || len > snap.steps || tp.len() < len {
            return false;
        }
        let save_end = cfg.save_snaps_len.clamp(1, len);
        let mut sel = self.pool.select(snap.active_mask, snap.use_pads);
        let bp = sel.seed(snap, cfg.p, None);
        let ec = &mut self.exact_cache;
        (ec.range, ec.meta) = (
            (0, save_end),
            (snap.active_mask, snap.use_pads, bp, cfg.l0, len, cfg.p),
        );
        copy_slice(&mut ec.tape, &tp[..len]);
        ec.out.prepare(len, cfg.other_samples.len());
        sel.arena.save_snapshot(ensure_snap_slot(&mut ec.snaps, 0));
        sel.run_cache_save::<false>(snap, cfg, ec, (0, 0), (0, save_end));
        out.clone_from(&ec.out);
        true
    }

    pub(crate) fn sync_exact_cache(
        &mut self,
        s: &SceneSnap,
        c: &SceneRollSpec<'_>,
        tp: &[Controls],
    ) {
        let (len, ec) = (c.steps, &mut self.exact_cache);
        if len == 0 || len > s.steps || tp.len() < len || ec.range.1 == 0 {
            return;
        }
        let (save_end, raw_diff) = (
            c.save_snaps_len.clamp(1, len),
            first_tape_diff(&ec.tape[..len], &tp[..len]),
        );
        if raw_diff == len && ec.range.1 >= save_end {
            return;
        }
        let resume = raw_diff.min(ec.range.1 - 1);
        ec.tape[raw_diff..len].copy_from_slice(&tp[raw_diff..len]);
        ec.out.truncate(resume, c.other_samples.len());
        if resume < c.l0 {
            ec.out.other_end0.clear();
        }
        let ot = c.other_samples.partition_point(|o| o.idx < resume);
        ec.out
            .other_states
            .resize(c.other_samples.len(), CarState::DEFAULT);
        let mut sel = self.pool.select(s.active_mask, s.use_pads);
        sel.restore(&ec.snaps[resume], ec.meta.2);
        sel.run_cache_save::<false>(s, c, ec, (resume, ot), (0, save_end));
        ec.range.1 = save_end;
    }

    pub(crate) fn build_probe_cache(
        &mut self,
        s: &SceneSnap,
        lo: usize,
        hi: usize,
        os: &[OtherSample],
    ) {
        let (ec, pc) = (&self.exact_cache, &mut self.probe_cache);
        let total = ec.meta.4;
        if total == 0 || ec.range.1 == 0 {
            pc.range.1 = 0;
            return;
        }
        let min_lo = lo.min(ec.range.1 - 1);
        let save_end = hi.clamp(min_lo + 1, total);
        let cfg = SceneRollSpec::spec(ec.meta.5, total, save_end, ec.meta.3, os);
        pc.range = (min_lo, save_end - min_lo);
        pc.meta = (s.active_mask, s.use_pads, ec.meta.2, cfg.l0, total, cfg.p);
        copy_slice(&mut pc.tape, &ec.tape[..total]);
        let ot = pc.out.copy_prefix(&ec.out, min_lo, &cfg);
        let mut sel = self.pool.select(s.active_mask, s.use_pads);
        sel.restore(&ec.snaps[min_lo], ec.meta.2);
        sel.arena.save_snapshot(ensure_snap_slot(&mut pc.snaps, 0));
        sel.run_cache_save::<true>(s, &cfg, pc, (min_lo, ot), (min_lo, save_end));
    }

    pub(crate) fn roll_cached_guarded<const PROBE: bool, F>(
        &mut self,
        snap: &SceneSnap,
        cfg: &SceneRollSpec<'_>,
        tape_p: &[Controls],
        out: &mut SceneRollOut,
        use_guard: bool,
        mut check_l0: F,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        let (len, cache) = (
            cfg.steps,
            if PROBE {
                &self.probe_cache
            } else {
                &self.exact_cache
            },
        );
        let ((start_step, valid_snaps), (mask, pads, parked, l0, c_steps, p)) =
            (cache.range, cache.meta);
        if len > snap.steps || len > c_steps || tape_p.len() < len {
            return false;
        }
        debug_assert_eq!(
            (mask, pads, l0, p),
            (snap.active_mask, snap.use_pads, cfg.l0, cfg.p)
        );
        if len == 0 {
            out.prepare(0, 0);
            return true;
        }
        let (early_stop, raw_diff) = (
            use_guard && cfg.l0 > 0 && cfg.l0 < len,
            first_tape_diff(&cache.tape[..len], &tape_p[..len]),
        );
        if raw_diff < len && (raw_diff < start_step || valid_snaps == 0) {
            return false;
        }
        let copy_n = if raw_diff == len {
            len
        } else {
            raw_diff.min(start_step + valid_snaps - 1)
        };
        let ot = out.copy_prefix(&cache.out, copy_n, cfg);
        if early_stop
            && copy_n >= cfg.l0
            && !check_l0(&out.cars[..cfg.l0], &out.ball[cfg.l0 - 1], &out.other_end0)
        {
            return false;
        }
        if raw_diff == len {
            return true;
        }
        let mut sel = self.pool.select(snap.active_mask, snap.use_pads);
        sel.restore(&cache.snaps[copy_n - start_step], parked);
        let hook = if early_stop {
            StepHook::Guard(&mut check_l0)
        } else {
            StepHook::None
        };
        let hit = snap.cars[cfg.p].0.last_extra_hit_tick;
        sel.step_range::<PROBE>(snap, cfg, (copy_n..len, ot), hit, Some(tape_p), out, hook)
    }

    pub(crate) fn roll_cached_mode<F>(
        &mut self,
        probe_guard: (bool, bool),
        snap: &SceneSnap,
        cfg: &SceneRollSpec<'_>,
        tape_p: &[Controls],
        out: &mut SceneRollOut,
        check_l0: F,
    ) -> bool
    where
        F: FnMut(&[CarState], &BallState, &[CarState]) -> bool,
    {
        if probe_guard.0 {
            self.roll_cached_guarded::<true, _>(snap, cfg, tape_p, out, probe_guard.1, check_l0)
        } else {
            self.roll_cached_guarded::<false, _>(snap, cfg, tape_p, out, probe_guard.1, check_l0)
        }
    }

    pub(crate) fn roll_snapshot_into(
        &mut self,
        snap: &SceneSnap,
        cfg: &SceneRollSpec<'_>,
        start_p: Option<(CarState, Option<u64>)>,
        tape_p: Option<&[Controls]>,
        out: &mut SceneRollOut,
    ) -> bool {
        if cfg.steps > snap.steps || tape_p.is_some_and(|t| t.len() < cfg.steps) {
            return false;
        }
        let hit = start_p.map_or(snap.cars[cfg.p].0.last_extra_hit_tick, |(c, _)| {
            c.last_extra_hit_tick
        });
        let mut sel = self.pool.select(snap.active_mask, snap.use_pads);
        sel.seed(snap, cfg.p, start_p);
        out.prepare(cfg.steps, cfg.other_samples.len());
        sel.step_range::<false>(
            snap,
            cfg,
            (0..cfg.steps, 0),
            hit,
            tape_p,
            out,
            StepHook::None,
        )
    }

    pub(crate) fn roll_into_from_frame(
        &mut self,
        frames: &[Frame],
        range: Range<usize>,
        p: usize,
        start_p: Option<&Car>,
        tape_p: Option<&[Controls]>,
        out: &mut SceneRollOut,
    ) -> bool {
        let (from, steps) = (range.start, range.len());
        let mut tmp = std::mem::take(&mut self.tmp_snap);
        let ok = self.fill_snap_from_frame(frames, from, p, steps, false, &mut tmp)
            && !tape_p.is_some_and(|t| t.len() < steps)
            && start_p
                .map_or(Ok(None), |c| restore::car_state(c).map(Some))
                .is_ok_and(|st| {
                    let tick = frames[from].sim_tick;
                    let ov =
                        st.map(|s| (s, s.last_extra_hit_tick.and_then(|t| tick.checked_sub(t))));
                    self.roll_snapshot_into(
                        &tmp,
                        &SceneRollSpec::simple(p, steps, 0),
                        ov,
                        tape_p,
                        out,
                    )
                });
        self.tmp_snap = tmp;
        ok
    }

    pub(crate) fn seed_full_from_frame(
        &mut self,
        fr: &Frame,
        hits: bool,
        ctls: bool,
    ) -> Option<FullSeed<'_>> {
        let (arena, tick, _) = self.pool.full.0[1].as_mut()?;
        *tick = arena.tick_count();
        let (cars, ctrls, hs) = &mut self.scratch;
        cars.clear();
        ctrls.clear();
        hs.clear();
        for pl in 0..self.players {
            let car_row = fr.state.cars.get(pl)?.as_ref()?;
            let (st, orig) = restore_car_rebased(car_row, fr.sim_tick, *tick)?;
            cars.push(st);
            if hits {
                hs.push(orig);
            }
            if ctls {
                ctrls.push(restore::controls(&car_row.controls));
            }
        }
        if self.n_pads > 0 {
            arena.reset_boost_pad_car_samples();
        }
        arena.clear_persistent_manifolds();
        for pl in 0..self.players {
            seed_car(arena, pl, cars[pl], ctls.then(|| ctrls[pl]));
        }
        arena.set_ball_state(frame_ball(fr));
        finish_seed(
            arena,
            self.players,
            self.n_pads > 0,
            self.n_pads,
            &fr.state.pad_cooldowns,
        );
        Some((arena, tick, hs))
    }

    /// Full-scene 1-tick post-boundary continuity check at `b -> b+1`.
    pub(crate) fn post_boundary_internals_ok(
        &mut self,
        fr: &[Frame],
        b: usize,
        p: usize,
        st: &CarState,
    ) -> bool {
        let (Some(fr_b), Some(nf)) = (fr.get(b), fr.get(b + 1)) else {
            return true;
        };
        let all_act = fr_b.state.car_status.len() == self.players
            && nf.state.car_status.len() == self.players
            && fr_b
                .state
                .car_status
                .iter()
                .chain(&nf.state.car_status)
                .all(|&s| s == CarStatus::Active);
        if nf.segment != fr_b.segment || nf.sim_tick != fr_b.sim_tick + 1 || !all_act {
            return true;
        }
        let (Some(car_next), Some(car_b)) = (car_at(fr, b + 1, p), car_at(fr, b, p)) else {
            return car_at(fr, b + 1, p).is_none();
        };
        if self.seed_full_from_frame(fr_b, false, true).is_none() {
            return false;
        }
        let (arena, tick, _) = self.pool.full.0[1].as_mut().expect("pads arena");
        let mut row_copy = *car_b;
        row_copy.internals = crate::convert::car(st).internals;
        let Some((ov_p, _)) = restore_car_rebased(&row_copy, fr_b.sim_tick, *tick) else {
            return false;
        };
        arena.save_snapshot(&mut self.boundary_snap);
        arena.step_tick();
        let (orig_p, orig_b) = (*arena.get_car_state(p), *arena.get_ball_state());
        arena.restore_snapshot(&self.boundary_snap);
        *tick = arena.tick_count();
        seed_car(arena, p, ov_p, Some(self.scratch.1[p]));
        arena.refresh_car_sticky_gate(p);
        arena.step_tick();
        *tick += 1;
        let (sp, sb) = (*arena.get_car_state(p), *arena.get_ball_state());
        let (dp, dv, dr) = (
            (sp.phys.pos - orig_p.phys.pos).length(),
            (sp.phys.vel - orig_p.phys.vel).length(),
            rot_error_rad(sp.phys.rot_mat, orig_p.phys.rot_mat),
        );
        flags(&sp) == car_flags(car_next)
            && [dp, dv, dr].iter().all(|v| v.is_finite())
            && dp <= 1e-4
            && dv <= 1e-3
            && dr <= 1e-4
            && ball_untouched_ok(&sb, &orig_b)
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use crate::testkit::{assert_ball_bits, assert_car_bits};

    pub(crate) fn test_car(p: [f32; 3], v: [f32; 3], yaw: f32, boost: f32, gnd: bool) -> CarState {
        let mut c = CarState::DEFAULT;
        (c.phys.pos, c.phys.vel, c.phys.rot_mat, c.boost) = (
            Vec3A::from(p),
            Vec3A::from(v),
            glam::Mat3A::from_rotation_z(yaw),
            boost,
        );
        c.set_contact_flags(gnd, [gnd; 4]);
        c
    }

    pub(crate) fn test_ball(p: [f32; 3], v: [f32; 3]) -> BallState {
        let mut b = BallState::default();
        (b.phys.pos, b.phys.vel) = (Vec3A::from(p), Vec3A::from(v));
        b
    }

    pub(crate) fn test_ctl(t: f32, s: f32, p: f32, y: f32, b: bool) -> Controls {
        let mut c = Controls::default();
        (c.throttle, c.steer, c.pitch, c.yaw, c.boost) = (t, s, p, y, b);
        c
    }

    pub(crate) fn test_snap(
        cars: &[(CarState, CarControls)],
        sim_tick: u64,
        ball: BallState,
        (n_pads, pad0): (usize, f32),
        active_mask: u16,
        steps: usize,
    ) -> SceneSnap {
        SceneSnap {
            cars: cars.iter().map(|&(c, _)| (c, None)).collect(),
            sim_tick,
            ball,
            n_pads,
            use_pads: n_pads > 0,
            active_mask,
            steps,
            pads: (0..n_pads)
                .map(|k| if k == 0 { pad0 } else { 0.0 })
                .collect(),
            controls: (0..steps)
                .flat_map(|_| cars.iter().map(|&(_, ctl)| ctl))
                .collect(),
            ..SceneSnap::default()
        }
    }

    pub(crate) fn assert_roll_bits(a: &SceneRollOut, b: &SceneRollOut, oi: &[usize], tag: &str) {
        assert_eq!((a.cars.len(), a.ball.len()), (b.cars.len(), b.ball.len()));
        a.cars
            .iter()
            .zip(&b.cars)
            .enumerate()
            .for_each(|(k, (ac, bc))| {
                assert_car_bits(ac, bc, &format!("{tag} p[{k}]"));
                assert_eq!(ac.last_extra_hit_tick, bc.last_extra_hit_tick);
            });
        a.ball
            .iter()
            .zip(&b.ball)
            .enumerate()
            .for_each(|(k, (ab, bb))| assert_ball_bits(ab, bb, &format!("{tag} b[{k}]")));
        for &o in oi {
            assert_car_bits(&a.other_end0[o], &b.other_end0[o], &format!("{tag} e[{o}]"));
        }
    }
}
