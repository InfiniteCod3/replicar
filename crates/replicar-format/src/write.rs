//! Writing a replicar file: the rows in play segments (or every frame with `all_frames`), the groups asked
//! for, the header in the key-value metadata; written under a temporary name and renamed when complete.

use std::collections::BTreeSet;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::Path;

use arrow_array::{RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field, SchemaRef};
use arrow_select::take::take;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

use crate::columns::*;
use crate::header::{HEADER_KEY, Header};
use crate::record::{BallContact, BoostPickup, Event, Frame, StatEvent};
use crate::resimulation::Resimulation;

macro_rules! push_cols {
    ($cols:expr, $rows:expr, $group:expr => $($spec:tt)*) => {{ push_cols!(@step $cols, $rows, $group; $($spec)*); }};
    (@step $c:expr, $r:expr, $g:expr;) => {};
    (@step $c:expr, $r:expr, $g:expr; bool_it($n:expr, $it:expr) $(, $($rest:tt)*)?) => {
        $c.bool($n, $g, $it); $(push_cols!(@step $c, $r, $g; $($rest)*);)?
    };
    (@step $c:expr, $r:expr, $g:expr; $k:ident($n:expr, |$x:pat_param| $e:expr) $(, $($rest:tt)*)?) => {
        $c.$k($n, $g, $r.iter().map(|$x| $e)); $(push_cols!(@step $c, $r, $g; $($rest)*);)?
    };
    (@step $c:expr, $r:expr, $g:expr; $k:ident($n:expr, $u:expr, |$x:pat_param| $e:expr) $(, $($rest:tt)*)?) => {
        $c.$k($n, $g, $u, $r.iter().map(|$x| $e)); $(push_cols!(@step $c, $r, $g; $($rest)*);)?
    };
}

macro_rules! named_enum {
    ($(#[$m:meta])* $vis:vis enum $t:ident { $($(#[$vm:meta])* $v:ident => $s:literal),* $(,)? } $($extra:tt)*) => {
        $(#[$m])* $vis enum $t { $($(#[$vm])* $v),* }
        impl $t {
            #[must_use] pub fn name(self) -> &'static str { match self { $(Self::$v => $s),* } }
            #[must_use] pub fn from_name(name: &str) -> Option<Self> { match name { $($s => Some(Self::$v),)* _ => None } }
            $($extra)*
        }
    };
}

named_enum! {
    /// A column group (docs/glossary.md, "Column group"); the frame columns are always written.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Group {
        State => "state", Game => "game", Updates => "updates", Future => "future",
        /// Opt-in: what the fitted inference chose, to resimulate without fitting.
        Resimulation => "resimulation",
        /// Opt-in: the replay's network feed as replicar decodes it.
        Network => "network",
        /// Opt-in: what the reconstruction measured about itself.
        Diagnostics => "diagnostics",
    }
    /// The groups written by default.
    pub const DEFAULT: [Self; 4] = [Self::State, Self::Game, Self::Updates, Self::Future];
    /// Every group.
    pub const ALL: [Self; 7] = [Self::State, Self::Game, Self::Updates, Self::Future, Self::Resimulation, Self::Network, Self::Diagnostics];
}

named_enum! {
    /// How the state's bodies are stored (docs/glossary.md, "Precision").
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum Precision {
        /// As RocketSim has them.
        #[default] Float32 => "float32",
        /// Integers of 0.01 UU, 0.01 UU/s, 1e-4 rad/s and 1/32767 per quaternion component; the scale is in each
        /// field's metadata (`scale`).
        Quantized => "quantized",
    }
}

/// The scales of the quantized precision: position (UU), velocity (UU/s), angular velocity (rad/s), rotation.
pub const QUANTA: [f64; 4] = [0.01, 0.01, 1e-4, 1.0 / 32767.0];

/// Which rows a file has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRate {
    /// A row per simulated tick in play whose sim tick is a multiple of the step (1: every tick).
    Ticks(u32),
    /// A row per replay frame.
    Frames,
}

/// What a file holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOptions {
    pub groups: BTreeSet<Group>,
    pub precision: Precision,
    pub rows: RowRate,
    /// Also the frames outside play segments, with a null `segment`.
    pub all_frames: bool,
    /// zstd level.
    pub compression_level: i32,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            groups: Group::DEFAULT.into_iter().collect(),
            precision: Precision::Float32,
            rows: RowRate::Ticks(1),
            all_frames: false,
            compression_level: 9,
        }
    }
}

/// The error of a write.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error("I/O: {0}")]
    Io(#[from] io::Error),
    #[error("Parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("header: {0}")]
    Header(#[from] serde_json::Error),
    #[error("the {0} group was asked for, but the conversion did not make it")]
    Missing(&'static str),
}

/// What a conversion has for a file: every frame's row, and the opt-in groups.
#[derive(Debug, Clone, Copy)]
pub struct Content<'a> {
    pub frames: &'a [Frame],
    pub resimulation: Option<&'a Resimulation>,
    /// The `network` and `diagnostics` columns, one row per frame of `frames` (built with `Columns`).
    pub network: Option<&'a RecordBatch>,
    pub diagnostics: Option<&'a RecordBatch>,
}

struct Carried<'a> {
    events: Vec<Vec<&'a Event>>,
    stat_events: Vec<Vec<&'a StatEvent>>,
    ball_contacts: Vec<Vec<&'a BallContact>>,
    boost_pickups: Vec<Vec<&'a BoostPickup>>,
    ball_updated: Vec<bool>,
    car_updated: Vec<Vec<Option<bool>>>,
}

impl<'a> Carried<'a> {
    fn new(fs: &'a [Frame], written: &[bool], n: usize) -> Self {
        let mut c = mk! { Self => events: vec![vec![]; n], stat_events: vec![vec![]; n], ball_contacts: vec![vec![]; n], boost_pickups: vec![vec![]; n], ball_updated: vec![false; n], car_updated: vec![vec![]; n] };
        if n == 0 {
            return c;
        }
        let (mut idx, mut k) = (vec![None; written.len()], 0);
        for (d, &w) in idx.iter_mut().zip(written) {
            if w {
                (*d, k) = (Some(k), k + 1);
            }
        }
        let mut next = vec![None; fs.len() + 1];
        for i in (0..fs.len()).rev() {
            next[i] = idx[i].map(|k| (k, i)).or(next[i + 1]);
        }
        let mut prev = None;
        for (i, f) in fs.iter().enumerate() {
            prev = idx[i].or(prev);
            let k = match (idx[i], f.segment.is_some(), next[i]) {
                (Some(k), _, _) => Some(k),
                (None, true, Some((k, j))) if fs[j].segment == f.segment => Some(k),
                (None, true, _) => prev,
                (None, false, _) => {
                    c.stat_events[prev.unwrap_or(0)].extend(&f.game.stat_events);
                    continue;
                }
            };
            let Some(k) = k else { continue };
            c.stat_events[k].extend(&f.game.stat_events);
            c.events[k].extend(&f.game.events);
            c.ball_contacts[k].extend(&f.game.ball_contacts);
            c.boost_pickups[k].extend(&f.game.boost_pickups);
            c.ball_updated[k] |= f.updates.ball_updated;
            let cars = &mut c.car_updated[k];
            if cars.len() < f.updates.car_updated.len() {
                cars.resize(f.updates.car_updated.len(), None);
            }
            for (d, v) in cars.iter_mut().zip(&f.updates.car_updated) {
                if let Some(v) = *v {
                    *d = Some(d.unwrap_or(false) || v);
                }
            }
        }
        c
    }
}

const ROW_GROUP_ROWS: usize = 1 << 14;
type Res<T = ()> = Result<T, WriteError>;
type W = ArrowWriter<File>;

fn new_w(p: &Path, s: SchemaRef, l: i32, m: Option<usize>) -> Res<W> {
    let z = ZstdLevel::try_new(l)?;
    let mut b = WriterProperties::builder().set_compression(Compression::ZSTD(z));
    if m.is_some() {
        b = b.set_max_row_group_row_count(m);
    }
    let mut encs = vec![];
    for f in s.fields() {
        leaf_encodings(vec![], f, &mut encs);
    }
    for (c, enc) in encs {
        b = b
            .set_column_dictionary_enabled(c.clone(), false)
            .set_column_encoding(c, enc);
    }
    Ok(ArrowWriter::try_new(File::create(p)?, s, Some(b.build()))?)
}

fn write_atomic(p: &Path, f: impl FnOnce(&Path) -> Res) -> Res {
    let mut n = p.file_name().unwrap_or_default().to_os_string();
    n.push(".partial");
    let tmp = p.with_file_name(n);
    let res = f(&tmp).and_then(|()| Ok(std::fs::rename(&tmp, p)?));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Writes `content` to `path` with `header` (its group list, precision and frame setting are taken from
/// `options`). The file appears only when complete.
pub fn write(
    path: &Path,
    header: &Header,
    content: &Content,
    options: &WriteOptions,
) -> Result<(), WriteError> {
    let fs = content.frames;
    let row_ok = |f: &Frame| match (options.rows, f.segment.is_some()) {
        (RowRate::Ticks(s), true) => f.sim_tick.is_multiple_of(u64::from(s.max(1))),
        (RowRate::Frames, true) => f.frame_row,
        (_, false) => f.frame_row && options.all_frames,
    };
    let written: Vec<bool> = fs.iter().map(row_ok).collect();
    let rows: Vec<&Frame> = fs
        .iter()
        .zip(&written)
        .filter_map(|(f, &w)| w.then_some(f))
        .collect();
    let carried = Carried::new(fs, &written, rows.len());
    let mut hdr = header.clone();
    hdr.groups = options.groups.iter().map(|g| g.name().to_owned()).collect();
    (hdr.all_frames, hdr.precision) = (options.all_frames, options.precision.name().to_owned());
    (hdr.rows, hdr.tick_step) = match options.rows {
        RowRate::Ticks(s) => ("ticks".to_owned(), s.max(1)),
        RowRate::Frames => ("frames".to_owned(), 1),
    };
    let (pl, pd, lvl) = (hdr.players.len(), hdr.pads.len(), options.compression_level);
    let mut wr: Option<W> = None;
    write_atomic(path, |tmp| {
        for start in (0..rows.len().max(1)).step_by(ROW_GROUP_ROWS) {
            let rg = start..(start + ROW_GROUP_ROWS).min(rows.len());
            let sub = &rows[rg.clone()];
            let mut cols = Columns::default();
            push_cols! { cols, sub, "frame" =>
                u32("frame", None, |r| Some(r.frame.0)), bool("frame_row", |r| Some(r.frame_row)), u32("segment", None, |r| r.segment),
                f32("replay_time", Some("s"), |r| Some(r.replay_time)), u32("replay_tick", Some("tick"), |r| Some(r.replay_tick)),
                u64("sim_tick", Some("tick"), |r| Some(r.sim_tick)),
            }
            for &g in &options.groups {
                match g {
                    Group::State => state_columns(&mut cols, sub, pl, pd, options.precision),
                    Group::Game => game_columns(&mut cols, sub, &carried, rg.clone()),
                    Group::Updates => update_columns(&mut cols, sub, &carried, rg.clone(), pl),
                    Group::Future => push_cols! { cols, sub, "future" =>
                        names("future_segment_end", |r| r.future.map(|f| f.segment_end.name())),
                        f32("future_seconds_until_segment_end", Some("s"), |r| r.future.map(|f| f.seconds_until_segment_end)),
                    },
                    Group::Network => tb(&mut cols, sub, content.network, "network")?,
                    Group::Diagnostics => tb(&mut cols, sub, content.diagnostics, "diagnostics")?,
                    Group::Resimulation => {
                        let res = content
                            .resimulation
                            .ok_or(WriteError::Missing("resimulation"))?;
                        let fns: Vec<u32> = sub.iter().map(|r| r.frame.0).collect();
                        let after = rg.start.checked_sub(1).map(|i| rows[i].frame.0);
                        let thru = (rg.end < rows.len()).then(|| fns.last().copied()).flatten();
                        crate::resimulation::columns(&mut cols, &fns, res, after, thru);
                    }
                }
            }
            let b = cols.finish()?;
            if wr.is_none() {
                wr = Some(new_w(tmp, b.schema(), lvl, Some(ROW_GROUP_ROWS))?);
            }
            let w = wr.as_mut().unwrap();
            w.write(&b)?;
            w.flush()?;
        }
        let mut w = wr.expect("one row group is always written");
        let kv = KeyValue::new(HEADER_KEY.to_owned(), serde_json::to_string(&hdr)?);
        w.append_key_value_metadata(kv);
        Ok(w.close().map(|_| ())?)
    })
}

fn tb(cols: &mut Columns, sub: &[&Frame], b: Option<&RecordBatch>, n: &'static str) -> Res {
    let b = b.ok_or(WriteError::Missing(n))?;
    let idx: UInt32Array = sub
        .iter()
        .map(|r| r.frame_row.then_some(r.frame.0))
        .collect();
    for a in b.columns() {
        cols.arrays.push(take(a, &idx, None)?);
    }
    cols.fields
        .extend(b.schema().fields().iter().map(|f| (**f).clone()));
    Ok(())
}

/// Writes a plain table (one row group, zstd, float columns byte-split) to `path`, with `metadata` as key-value
/// pairs; the file appears only when complete.
pub fn write_table(
    path: &Path,
    batch: &RecordBatch,
    metadata: &[(&str, String)],
) -> Result<(), WriteError> {
    write_atomic(path, |tmp| {
        let mut w = new_w(tmp, batch.schema(), 9, None)?;
        w.write(batch)?;
        for (k, v) in metadata {
            w.append_key_value_metadata(KeyValue::new((*k).to_owned(), v.clone()));
        }
        Ok(w.close().map(|_| ())?)
    })
}

fn leaf_encodings(mut p: Vec<String>, f: &Field, out: &mut Vec<(ColumnPath, Encoding)>) {
    use {DataType as D, Encoding as E};
    p.push(f.name().clone());
    let sc = f.metadata().contains_key("scale");
    let enc = match f.data_type() {
        D::List(it) => {
            p.push("list".to_owned());
            return leaf_encodings(p, it, out);
        }
        D::Struct(cs) => return cs.iter().for_each(|c| leaf_encodings(p.clone(), c, out)),
        D::Float32 => E::BYTE_STREAM_SPLIT,
        D::Int16 | D::Int32 if sc => E::DELTA_BINARY_PACKED,
        D::UInt32 | D::UInt64 | D::Int64 if p.len() > 1 => E::DELTA_BINARY_PACKED,
        _ => return,
    };
    out.push((ColumnPath::new(p), enc));
}

const STATE: &str = "state";
const XYZ: [&str; 3] = ["x", "y", "z"];
const XYZW: [&str; 4] = ["x", "y", "z", "w"];

fn body_columns(c: &mut Columns, r: &[&Frame], pfx: &str, prec: Precision, car: Option<usize>) {
    macro_rules! push { ($($k:expr, $q:literal, $ax:expr, $u:literal => $f:ident);* $(;)?) => { $(
        for (i, a) in $ax.iter().enumerate() {
            let n = format!("{pfx}_{}_{a}", $q);
            let vals = r.iter().map(|x| car.map_or_else(|| Some(x.state.ball.body), |p| at(&x.state.cars, p).map(|c| c.body)).map(|b| b.$f[i]));
            match prec {
                Precision::Float32 => c.f32(n, STATE, Some($u), vals),
                Precision::Quantized => c.quantized(n, STATE, Some($u), QUANTA[$k], $k == 3, vals),
            }
        }
    )* }; }
    push! {
        0, "position", XYZ, "UU" => position; 1, "velocity", XYZ, "UU/s" => velocity;
        2, "angular_velocity", XYZ, "rad/s" => angular_velocity; 3, "rotation", XYZW, "quaternion" => rotation;
    }
}

fn state_columns(cols: &mut Columns, rows: &[&Frame], pl: usize, pd: usize, prec: Precision) {
    body_columns(cols, rows, "ball", prec, None);
    push_cols! { cols, rows, STATE => u64("ball_ticks_since_kickoff", Some("tick"), |r| Some(r.state.ball.ticks_since_kickoff)) }
    macro_rules! push_ctrl {
        ($p:expr, $sub:expr, $f:ident => axes: [$($a:ident),*], btns: [$($b:ident),*]) => {{
            let get = |r: &Frame| at(&r.state.cars, $p).map(|c| c.$f);
            $(cols.f32(format!("car_{}_{}_{}", $p, $sub, stringify!($a)), STATE, None, rows.iter().map(|x| get(x).map(|v| v.$a)));)*
            $(cols.bool(format!("car_{}_{}_{}", $p, $sub, stringify!($b)), STATE, rows.iter().map(|x| get(x).map(|v| v.$b)));)*
        }};
    }
    macro_rules! int_cols {
        ($pfx:expr, $car:expr; $($b:ident),*; $($f:ident),*) => {{
            let int = |r: &Frame| $car(r).map(|c| c.internals);
            $(cols.bool(format!("{}_{}", $pfx, stringify!($b)), STATE, rows.iter().map(|r| int(r).map(|c| c.$b)));)*
            (0..4).for_each(|w| cols.bool(format!("{}_wheel_{w}_contact", $pfx), STATE, rows.iter().map(|r| int(r).map(|c| c.wheels_with_contact[w]))));
            $(cols.f32(format!("{}_{}", $pfx, stringify!($f)), STATE, None, rows.iter().map(|r| int(r).map(|c| c.$f)));)*
            cols.u32(format!("{}_jump_ticks", $pfx), STATE, Some("tick"), rows.iter().map(|r| int(r).map(|c| c.jump_ticks)));
            for (i, a) in XYZ.iter().enumerate() {
                cols.f32(format!("{}_flip_relative_torque_{a}", $pfx), STATE, None, rows.iter().map(|r| int(r).map(|c| c.flip_relative_torque[i])));
                cols.f32(format!("{}_world_contact_normal_{a}", $pfx), STATE, None, rows.iter().map(|r| int(r).and_then(|c| c.world_contact_normal.map(|n| n[i]))));
            }
            cols.u64(format!("{}_last_extra_hit_tick", $pfx), STATE, Some("tick"), rows.iter().map(|r| int(r).and_then(|c| c.last_extra_hit_tick)));
        }};
    }
    for p in 0..pl {
        let car = |r: &Frame| at(&r.state.cars, p);
        let pfx = format!("car_{p}");
        push_cols! { cols, rows, STATE =>
            names(format!("{pfx}_status"), |r| r.state.car_status.get(p).map(|s| s.name())),
            bool(format!("{pfx}_status_inferred"), |r| r.state.car_status_inferred.get(p).copied()),
        }
        body_columns(cols, rows, &pfx, prec, Some(p));
        push_cols! { cols, rows, STATE =>
            names(format!("{pfx}_air_controls_source"), |r| at(&r.state.air_controls_source, p).map(|s| s.name())),
            names(format!("{pfx}_ground_controls_source"), |r| at(&r.state.ground_controls_source, p).map(|s| s.name())),
            f32(format!("{pfx}_boost"), Some("0-100"), |r| car(r).map(|c| c.boost)),
        }
        push_ctrl!(p, "controls", controls => axes: [throttle, steer, pitch, yaw, roll], btns: [jump, boost, handbrake]);
        push_ctrl!(p, "previous_controls", previous_controls => axes: [throttle, steer, pitch, yaw, roll], btns: [jump, boost, handbrake]);
        int_cols!(&pfx, car;
            is_on_ground, has_jumped, has_double_jumped, has_flipped, is_flipping, is_jumping, is_boosting, is_supersonic, is_auto_flipping, is_demoed;
            flip_time, air_time, air_time_since_jump, time_since_boosted, boosting_time, supersonic_grace_timer, handbrake_value, auto_flip_timer, auto_flip_torque_scale, bump_cooldown_timer, demo_respawn_timer
        );
    }
    for pad in 0..pd {
        push_cols! { cols, rows, STATE => f32(format!("pad_{pad}_cooldown"), Some("s"), |r| r.state.pad_cooldowns.get(pad).copied()) }
    }
}

fn game_columns(cols: &mut Columns, rows: &[&Frame], carried: &Carried, range: Range<usize>) {
    push_cols! { cols, rows, "game" =>
        names("period", |r| Some(r.game.period.name())), names("clock_phase", |r| Some(r.game.clock_phase.name())),
        f32("seconds_remaining", Some("s"), |r| r.game.seconds_remaining), f32("overtime_seconds", Some("s"), |r| r.game.overtime_seconds),
        i32("blue_score", |r| r.game.scores[0]), i32("orange_score", |r| r.game.scores[1]),
    }
    macro_rules! record_col {
        ($slice:expr, $name:literal => $($builder:ident($col:literal, |$it:pat_param| $expr:expr)),* $(,)?) => {{
            let slice = &$slice[range.clone()];
            let items: Vec<_> = slice.iter().flatten().copied().collect();
            let lens: Vec<usize> = slice.iter().map(Vec::len).collect();
            cols.records($name, "game", &lens, vec![$($builder($col, items.iter().map(|$it| $expr).collect())),*]);
        }};
    }
    record_col! { carried.events, "events" =>
        child_str("kind", |e| Some(match e { Event::Goal { .. } => "goal", Event::Demolition { .. } => "demolition", Event::FlipReset { .. } => "flip_reset" })),
        child_u8("scoring_team", |e| match e { Event::Goal { scoring_team, .. } => Some(*scoring_team), _ => None }),
        child_u8("scorer", |e| match e { Event::Goal { scorer, .. } => *scorer, _ => None }),
        child_u8("assister", |e| match e { Event::Goal { assister, .. } => *assister, _ => None }),
        child_u8("attacker", |e| match e { Event::Demolition { attacker, .. } => *attacker, _ => None }),
        child_u8("victim", |e| match e { Event::Demolition { victim, .. } => *victim, _ => None }),
        child_bool("repeat", |e| match e { Event::Demolition { repeat, .. } => Some(*repeat), _ => None }),
        child_bool("goal_explosion", |e| match e { Event::Demolition { goal_explosion, .. } => Some(*goal_explosion), _ => None }),
        child_u8("player", |e| match e { Event::FlipReset { player } => *player, _ => None }),
    }
    record_col! { carried.stat_events, "stat_events" => child_u64("updated_frame", |e| Some(u64::from(e.updated_frame))), child_str("kind", |e| Some(e.kind.name())), child_u8("player", |e| Some(e.player)), child_i32("total", |e| Some(e.total)) }
    record_col! { carried.ball_contacts, "ball_contacts" => child_u64("replay_tick", |c| Some(c.replay_tick)), child_u64("from_tick", |c| Some(c.from_tick)), child_u64("to_tick", |c| Some(c.to_tick)), child_u8("player", |c| c.player), child_f32("gap", |c| c.gap), child_f32("velocity_residual", |c| Some(c.velocity_residual)) }
    record_col! { carried.boost_pickups, "boost_pickups" => child_u16("pad", |p| p.pad), child_bool("is_big", |p| p.is_big), child_u8("player", |p| p.player), child_bool("verified", |p| Some(p.verified)), child_u8("suggested_player", |p| p.suggested_player), child_u64("replay_tick", |p| Some(p.replay_tick)) }
}

fn update_columns(cols: &mut Columns, r: &[&Frame], cr: &Carried, rg: Range<usize>, pl: usize) {
    push_cols! { cols, r, "updates" =>
        bool_it("ball_updated", cr.ball_updated[rg.clone()].iter().map(|&u| Some(u))),
        u32("ball_update_tick", Some("tick"), |r| r.updates.ball_update_tick),
        u32("ball_ticks_since_update", Some("ticks"), |r| r.updates.ball_ticks_since_update),
        f32("ball_seconds_since_update", Some("s"), |r| r.updates.ball_seconds_since_update),
    }
    for p in 0..pl {
        push_cols! { cols, r, "updates" =>
            bool_it(format!("car_{p}_updated"), cr.car_updated[rg.clone()].iter().map(|u| at(u, p))),
            u32(format!("car_{p}_update_tick"), Some("tick"), |r| at(&r.updates.car_update_tick, p)),
            u32(format!("car_{p}_ticks_since_update"), Some("ticks"), |r| at(&r.updates.car_ticks_since_update, p)),
            f32(format!("car_{p}_seconds_since_update"), Some("s"), |r| at(&r.updates.car_seconds_since_update, p)),
            u8(format!("player_{p}_ping_raw"), None, |r| at(&r.updates.ping_raw, p)),
        }
    }
}

fn at<T: Copy>(values: &[Option<T>], p: usize) -> Option<T> {
    values.get(p).copied().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::*;
    use crate::{CarStatus, ClockPhase, FrameIndex, Period, SegmentEnd, StatKind};
    use arrow_array::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    macro_rules! chk { ($($l:expr => $r:expr);* $(;)?) => { $(assert_eq!($l, $r);)* }; }
    macro_rules! frs { ($($i:expr => $s:expr, $a:expr);* $(;)?) => { vec![$(fr($i, $s, $a)),*] }; }
    fn dn<T: 'static>(a: &dyn Array) -> &T {
        a.as_any().downcast_ref().unwrap()
    }
    fn col<'a, T: 'static>(b: &'a RecordBatch, n: &str) -> &'a T {
        dn(b.column_by_name(n).unwrap().as_ref())
    }

    fn header() -> Header {
        serde_json::from_str(r#"{"format_version":1,"replay_sha256":"00","replicar_version":"test","rocketsim_version":"test","groups":[],"precision":"float32","all_frames":false,"players":[{"index":0,"key":"a","name":null,"team":0,"body_product_id":null,"hitbox":"octane"}],"pads":[{"position":[0,0,0],"is_big":true}],"segments":[],"final_scores":[1,0],"configuration":null,"diagnostics":null}"#).unwrap()
    }

    fn fr(i: u32, seg: Option<u32>, absent: bool) -> Frame {
        let s = [CarStatus::Active, CarStatus::Absent][usize::from(absent)];
        let state = mk! { State => ball: Ball::default(), car_status: vec![s], car_status_inferred: vec![false], cars: vec![(!absent).then(Car::default)], air_controls_source: vec![None], ground_controls_source: vec![None], pad_cooldowns: vec![0.0] };
        let game = mk! { Game => period: Period::Regulation, clock_phase: ClockPhase::Running, seconds_remaining: Some(100.0), overtime_seconds: None, scores: [Some(0), None], events: (i == 2).then_some(mk! { Event::Goal => scoring_team: 0, scorer: Some(0), assister: None }).into_iter().collect(), stat_events: vec![], ball_contacts: vec![], boost_pickups: vec![] };
        mk! { Frame => frame: FrameIndex(i), frame_row: true, segment: seg, replay_time: i as f32 / 30.0, replay_tick: i * 4, sim_tick: u64::from(i) * 4, state, game, updates: Updates::default(), future: seg.map(|_| mk! { Future => segment_end: SegmentEnd::BlueGoal, seconds_until_segment_end: 0.0 }) }
    }

    fn run(t: &str, frames: &[Frame], cfg: fn(&mut WriteOptions)) -> (RecordBatch, Header) {
        let p = std::env::temp_dir().join(format!("rf-{t}-{}.parquet", std::process::id()));
        let mut o = WriteOptions::default();
        cfg(&mut o);
        let c = mk! { Content => frames, resimulation: None, network: None, diagnostics: None };
        write(&p, &header(), &c, &o).unwrap();
        assert!(!p.with_extension("parquet.partial").exists());
        let b = ParquetRecordBatchReaderBuilder::try_new(File::open(&p).unwrap()).unwrap();
        let kv = b.metadata().file_metadata().key_value_metadata().unwrap();
        let h = kv.iter().find(|k| k.key == HEADER_KEY).unwrap();
        let hdr = serde_json::from_str(h.value.as_deref().unwrap()).unwrap();
        let batch = b.build().unwrap().next().unwrap().unwrap();
        std::fs::remove_file(&p).unwrap();
        (batch, hdr)
    }

    #[test]
    fn a_file_holds_the_play_frames_the_groups_and_the_header() {
        let fs = frs! { 0 => None, true; 1 => Some(0), false; 2 => Some(0), false };
        let (b, h) = run("x", &fs, |_| {});
        let s = b.schema();
        chk! {
            b.num_rows() => 2; h.groups => ["state", "game", "updates", "future"]; h.final_scores => [Some(1), Some(0)];
            s.field_with_name("car_0_position_x").unwrap().metadata()["unit"] => "UU";
            b.column_by_name("orange_score").unwrap().null_count() => 2;
            s.field_with_name("pad_0_cooldown").is_ok() && s.field_with_name("events").is_ok() => true;
            s.field_with_name("future_segment_end").is_ok() => true;
        }
        let (b, h) = run("x2", &fs, |o| {
            (o.groups, o.all_frames) = ([Group::Game].into(), true)
        });
        let seg = b.column_by_name("segment").unwrap();
        chk! { b.num_rows() => 3; h.groups => ["game"]; b.column_by_name("car_0_position_x").is_none() => true; seg.is_null(0) && !seg.is_null(1) => true; }
    }

    #[test]
    fn tick_rows_follow_the_step_and_pass_on_what_they_leave_out() {
        let bt = |t| {
            let mut r = fr(2, Some(0), false);
            (r.frame_row, r.sim_tick, r.replay_tick) = (false, t, t as u32);
            r.game.events.clear();
            r
        };
        let mut fs = frs! { 1 => Some(0), false; 2 => Some(0), false };
        fs.splice(1..1, [5, 6, 7].map(bt));
        fs[1].game.boost_pickups.push(mk! { BoostPickup => pad: Some(0), is_big: Some(true), player: Some(0), verified: true, suggested_player: None, replay_tick: 5 });
        fs[2].updates.car_updated = vec![Some(true)];
        fs[3].updates.ball_updated = true;
        let lens = |b: &RecordBatch, n| {
            (0..b.num_rows())
                .map(|i| col::<ListArray>(b, n).value_length(i))
                .collect::<Vec<_>>()
        };
        let bools = |b: &RecordBatch, n| col::<BooleanArray>(b, n).iter().collect::<Vec<_>>();
        let ticks = |b: &RecordBatch| col::<UInt64Array>(b, "sim_tick").values().to_vec();

        let (b, w) = run("t1", &fs, |o| o.rows = RowRate::Ticks(2));
        chk! {
            w.rows => "ticks"; w.tick_step => 2; ticks(&b) => [4, 6, 8]; bools(&b, "frame_row") => [true, false, true].map(Some);
            lens(&b, "boost_pickups") => [0, 1, 0]; lens(&b, "events") => [0, 0, 1];
            bools(&b, "ball_updated") => [false, false, true].map(Some); bools(&b, "car_0_updated")[1] => Some(true);
        }
        let (b, w) = run("t2", &fs, |o| o.rows = RowRate::Frames);
        chk! { w.rows => "frames"; ticks(&b) => [4, 8]; lens(&b, "boost_pickups") => [0, 1]; bools(&b, "ball_updated") => [false, true].map(Some); bools(&b, "car_0_updated")[1] => Some(true); }
    }

    #[test]
    fn stat_events_of_left_out_frames_go_on_the_row_before() {
        let st = |f, kind| mk! { StatEvent => updated_frame: f, kind, player: 0, total: 1 };
        let mut f =
            frs! { 0 => None, true; 1 => Some(0), false; 2 => Some(0), false; 3 => None, false };
        f[0].game.stat_events.push(st(0, StatKind::Shot));
        f[2].game.stat_events.push(st(2, StatKind::Goal));
        f[3].game.stat_events.push(st(3, StatKind::Assist));
        let (b, _) = run("s", &f, |_| {});
        let l = col::<ListArray>(&b, "stat_events");
        let up = |r| {
            let lv = l.value(r);
            let s: &StructArray = dn(&lv);
            let u = s.column_by_name("updated_frame").unwrap();
            dn::<UInt64Array>(u.as_ref()).values().to_vec()
        };
        chk! { up(0) => [0]; up(1) => [2, 3]; }
    }

    #[test]
    fn quantized_bodies_are_integers_with_their_scale() {
        let mut row = fr(1, Some(0), false);
        row.state.ball.body.position = [1.234_56, -2.0, 92.75];
        row.state.ball.body.rotation = [0.0, 0.0, 0.707_106_77, 0.707_106_77];
        let (b, h) = run("q", &[row], |o| o.precision = Precision::Quantized);
        let s = b.schema();
        let f = s.field_with_name("ball_position_x").unwrap();
        let w = col::<Int16Array>(&b, "ball_rotation_w");
        chk! {
            h.precision => "quantized"; f.data_type() => &DataType::Int32; f.metadata()["scale"].parse::<f64>().unwrap() => 0.01;
            col::<Int32Array>(&b, "ball_position_x").value(0) => 123; w.data_type() => &DataType::Int16; w.value(0) => 23170;
            s.field_with_name("car_0_boost").unwrap().data_type() => &DataType::Float32;
        }
    }
}
