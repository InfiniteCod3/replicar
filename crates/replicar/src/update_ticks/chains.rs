//! Exact whole-tick chains of a body's updates.

use crate::decode::NetworkFrame;

macro_rules! istructs {
    ($($(#[$d:meta])* $s:ident $(<$lt:lifetime>)? { $($f:ident: $t:ty),+ $(,)? })+) => {
        $($(#[$d])* pub(super) struct $s $(<$lt>)? { $(pub(super) $f: $t),+ })+
    };
}
istructs! {
    ChainPacket { frame: usize, pos: [f32; 3], vel: [f32; 3] }
    #[derive(Debug, Clone)] RawRun { entries: Vec<(usize, i64)>, lo: i64, hi: i64, start: i64 }
}

pub(super) struct Timeline<'a> {
    frames: &'a [NetworkFrame],
    first_time: f64,
}

impl<'a> Timeline<'a> {
    pub(super) fn new(frames: &'a [NetworkFrame]) -> Self {
        Self {
            frames,
            first_time: f64::from(frames.first().map_or(0.0, |f| f.time)),
        }
    }
    pub(super) fn real_tick(&self, f: usize) -> f64 {
        (f64::from(self.frames[f].time) - self.first_time) * 120.0
    }
    pub(super) fn tick(&self, f: usize) -> i64 {
        self.real_tick(f).round() as i64
    }
    fn window(&self, f: usize) -> f64 {
        if f == 0 {
            f64::from(self.frames[0].delta * 120.0).max(1.0)
        } else {
            self.real_tick(f) - self.real_tick(f - 1)
        }
    }
    fn bounds(&self, f: usize, k: i64, jit: f64) -> (i64, i64) {
        let lo = if f == 0 {
            self.real_tick(0) - self.window(0)
        } else {
            self.real_tick(f - 1)
        } - jit;
        (
            lo.ceil() as i64 - k,
            (self.real_tick(f) + 0.5).floor() as i64 - k,
        )
    }
}

fn mean3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| 0.5 * (a[i] + b[i]))
}
fn sq3(v: [f32; 3]) -> f32 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

pub(super) fn implied_interval_ticks(a: &ChainPacket, b: &ChainPacket) -> Option<f32> {
    let (m, s2) = (mean3(a.vel, b.vel), sq3(mean3(a.vel, b.vel)));
    if s2 < 1.0 {
        return None;
    }
    let t = (0..3).map(|i| (b.pos[i] - a.pos[i]) * m[i]).sum::<f32>() / s2 * 120.0;
    t.is_finite().then_some(t)
}

fn in_free_air_car(p: [f32; 3]) -> bool {
    p[2] > 65.0
        && p[2] < 1960.0
        && p[0].abs() < 4000.0
        && p[1].abs() < 5020.0
        && p[0].abs() + p[1].abs() < 7950.0
}

pub(super) fn ballistic_apex_interval(a: &ChainPacket, b: &ChainPacket) -> Option<(i64, f32)> {
    const DT: f32 = 1.0 / 120.0;
    if !in_free_air_car(a.pos) || !in_free_air_car(b.pos) {
        return None;
    }
    let dg = (a.vel[2] - b.vel[2]) / (650.0 * DT);
    if !dg.is_finite() {
        return None;
    }
    let (snap, err) = (dg.round(), (dg - dg.round()).abs());
    if !(1.0..=24.0).contains(&snap) || err > 0.20 {
        return None;
    }
    let dvxy = (b.vel[0] - a.vel[0]).hypot(b.vel[1] - a.vel[1]);
    if !dvxy.is_finite() || dvxy > (2.0 + 0.8 * snap).min(20.0) {
        return None;
    }
    let (d, m) = (snap as i64, mean3(a.vel, b.vel));
    let ms2 = sq3(m);
    if d > 6 && (!ms2.is_finite() || ms2 < 180.0 * 180.0) {
        return None;
    }
    let dt_tot = snap * DT;
    let perr2: f32 = (0..3)
        .map(|i| {
            let diff = (b.pos[i] - a.pos[i]) - (m[i] * dt_tot + 0.5 * (b.vel[i] - a.vel[i]) * DT);
            diff * diff
        })
        .sum();
    (perr2.is_finite() && perr2 < 1.0).then_some((d, err))
}

pub(super) fn chain_runs(
    tl: &Timeline,
    packets: &[ChainPacket],
    jit: f64,
    valid: impl Fn(&ChainPacket, &ChainPacket) -> bool,
    mut fallback: impl FnMut(&ChainPacket, &ChainPacket, i64, i64) -> Option<i64>,
) -> Vec<RawRun> {
    let mut runs = Vec::new();
    let finish = |run: &[(usize, i64)], lo: i64, hi: i64, runs: &mut Vec<RawRun>| {
        if run.len() < 2 || lo > hi {
            return;
        }
        let sc: Vec<_> = (lo..=hi)
            .map(|s| {
                (
                    s,
                    run.iter()
                        .map(|&(f, k)| {
                            let lag = tl.real_tick(f) - (s + k) as f64;
                            (-lag).max(0.0) + (lag - tl.window(f)).max(0.0)
                        })
                        .sum::<f64>(),
                )
            })
            .collect();
        let best = sc.iter().map(|&(_, v)| v).fold(f64::INFINITY, f64::min);
        let tied: Vec<_> = sc
            .iter()
            .filter(|&&(_, v)| v <= best + 1e-9)
            .map(|&(s, _)| s)
            .collect();
        let lo = sc
            .iter()
            .find(|&&(_, v)| v <= best + 0.25)
            .map_or(tied[0], |&(s, _)| s);
        let hi = sc
            .iter()
            .rev()
            .find(|&&(_, v)| v <= best + 0.25)
            .map_or(*tied.last().unwrap(), |&(s, _)| s);
        runs.push(RawRun {
            entries: run.to_vec(),
            lo,
            hi,
            start: tied[tied.len() / 2],
        });
    };
    let (mut run, mut lo, mut hi): (Vec<(usize, i64)>, i64, i64) = (Vec::new(), i64::MIN, i64::MAX);
    for pair in packets.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let iv = valid(a, b)
            .then(|| {
                implied_interval_ticks(a, b)
                    .and_then(|x| ((x - x.round()).abs() <= 0.25).then_some(x.round() as i64))
            })
            .flatten()
            .or_else(|| {
                fallback(
                    a,
                    b,
                    tl.tick(b.frame.saturating_sub(1)) - tl.tick(a.frame),
                    tl.tick(b.frame) - tl.tick(a.frame.saturating_sub(1)),
                )
            });
        let Some(iv) = iv else {
            finish(&run, lo, hi, &mut runs);
            run.clear();
            (lo, hi) = (i64::MIN, i64::MAX);
            continue;
        };
        if run.is_empty() {
            (lo, hi) = tl.bounds(a.frame, 0, jit);
            run.push((a.frame, 0));
        }
        let kn = run.last().map_or(0, |e| e.1) + iv;
        let (l, h) = tl.bounds(b.frame, kn, jit);
        if lo.max(l) <= hi.min(h) {
            run.push((b.frame, kn));
            (lo, hi) = (lo.max(l), hi.min(h));
        } else {
            finish(&run, lo, hi, &mut runs);
            let ((la, ha), (lb, hb)) = (tl.bounds(a.frame, 0, jit), tl.bounds(b.frame, iv, jit));
            if la.max(lb) <= ha.min(hb) {
                run = vec![(a.frame, 0), (b.frame, iv)];
                (lo, hi) = (la.max(lb), ha.min(hb));
            } else {
                run.clear();
                (lo, hi) = (i64::MIN, i64::MAX);
            }
        }
    }
    finish(&run, lo, hi, &mut runs);
    runs
}

pub(super) fn owned_entries(runs: &[RawRun]) -> Vec<Vec<bool>> {
    let mut own: Vec<_> = runs.iter().map(|r| vec![true; r.entries.len()]).collect();
    for i in 1..runs.len() {
        if runs[i - 1]
            .entries
            .last()
            .zip(runs[i].entries.first())
            .is_some_and(|(l, f)| l.0 == f.0)
        {
            own[i][0] = false;
        }
    }
    own
}

pub(super) fn keep_owned(run: &RawRun, owned: &[bool]) -> RawRun {
    let (mut r, mut f) = (run.clone(), owned.iter());
    r.entries.retain(|_| f.next().copied().unwrap_or(true));
    r
}
