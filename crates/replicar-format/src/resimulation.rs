//! The `resimulation` group (docs/glossary.md, "Resimulation group"): what the fitted inference chose and
//! the update ticks, so that the replay can be simulated again without fitting.
//!
//! Its entries belong to replay frames, also frames the file has no row for (the simulation runs in frames
//! outside play segments too): each entry carries its frame and is stored in the row of the first written
//! frame at or after it, or in the last row. The entries are three lists of records per row.

use crate::columns::{
    Columns, child_arr, child_bool, child_f32, child_i64, child_u8, child_u32, child_u64,
    child_utf8, list_array, struct_array,
};
use crate::read::{ReadError, col};
use arrow_array::{
    Array, BooleanArray, Float32Array, Int64Array, ListArray, RecordBatch, StringArray,
    StructArray, UInt8Array, UInt32Array, UInt64Array,
};

pub_structs! {
    /// The update ticks of a frame: how many ticks before the frame the ball's update and the frame's median car
    /// update are.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct FrameTicks { frame: u32, ball: Option<u32>, car_median: Option<u32> }

    /// The update ticks of one car's update.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct CarTicks {
        frame: u32,
        /// The car life: actor id and creation frame.
        actor: i32, created: u32, ticks: u32,
    }

    /// One tick of a schedule: from `tick` on, these controls (`None`: unchanged).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct ScheduleEntry {
        tick: u64, throttle: Option<f32>, steer: Option<f32>, pitch: Option<f32>, yaw: Option<f32>,
        roll: Option<f32>, jump: Option<bool>, boost: Option<bool>, handbrake: Option<bool>,
    }

    /// A planned dodge.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Dodge {
        activation_frame: u32, start_offset: u64, duration: u64, pitch: f32, yaw: f32, cancel: f32,
        /// The first update after the activation and its ticks before its frame.
        first_update: Option<(u32, u64)>,
    }

    /// One answer of the inference: the question about a car life, how many times it was asked about that car
    /// life before, and the answer's values. Which fields a question uses is up to the converter.
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Choice {
        frame: u32, actor: i32, created: u32, question: String, ordinal: u32,
        /// The same answer to the next `repeat` askings too (a value kept for a car life, such as its control
        /// shift, is asked at every update).
        repeat: u32,
        values: [Option<f32>; 3], integer: Option<i64>, player: Option<u8>,
        end_tick: Option<u64>, entries: Vec<ScheduleEntry>, dodge: Option<Dodge>,
    }

    /// The whole group.
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Resimulation { ticks: Vec<FrameTicks>, car_ticks: Vec<CarTicks>, choices: Vec<Choice> }
}

const GROUP: &str = "resimulation";

fn prepare<T: Clone>(
    s: &[T],
    rows: &[u32],
    a: Option<u32>,
    z: Option<u32>,
    f: fn(&T) -> u32,
) -> (Vec<T>, Vec<usize>) {
    if rows.is_empty() {
        return (vec![], vec![]);
    }
    let ok = |x: &&T| a.is_none_or(|a| f(x) > a) && z.is_none_or(|z| f(x) <= z);
    let mut out: Vec<T> = s.iter().filter(ok).cloned().collect();
    out.sort_by_key(f);
    let mut lens = vec![0; rows.len()];
    for x in &out {
        lens[rows.partition_point(|&r| r < f(x)).min(rows.len() - 1)] += 1;
    }
    (out, lens)
}

macro_rules! map_cols {
    ($s:expr => $($b:ident($n:literal, |$it:pat_param| $e:expr)),* $(,)?) => {
        vec![$($b($n, $s.iter().map(|$it| $e).collect())),*]
    };
}

/// Writes the group's columns for the written rows' frames `rows` (ascending).
pub(crate) fn columns(
    c: &mut Columns,
    rows: &[u32],
    g: &Resimulation,
    a: Option<u32>,
    z: Option<u32>,
) {
    macro_rules! list_col {
        ($src:expr, $col:literal, $f:expr => $($spec:tt)*) => {{
            let (it, ln) = prepare($src, rows, a, z, $f);
            c.records($col, GROUP, &ln, map_cols! { it => $($spec)* });
        }};
    }
    list_col! { &g.ticks, "resim_update_ticks", |t| t.frame =>
        child_u32("frame", |&t| Some(t.frame)), child_u32("ball", |&t| t.ball), child_u32("car_median", |&t| t.car_median)
    }
    list_col! { &g.car_ticks, "resim_car_update_ticks", |t| t.frame =>
        child_u32("frame", |&t| Some(t.frame)), child_i64("actor", |&t| Some(i64::from(t.actor))), child_u32("created", |&t| Some(t.created)), child_u32("ticks", |&t| Some(t.ticks))
    }
    let (ch, ch_lens) = prepare(&g.choices, rows, a, z, |c| c.frame);
    let es: Vec<_> = ch.iter().flat_map(|c| &c.entries).collect();
    let e_lens: Vec<_> = ch.iter().map(|c| c.entries.len()).collect();
    let mut cols = map_cols! { ch =>
        child_u32("frame", |c| Some(c.frame)), child_i64("actor", |c| Some(i64::from(c.actor))), child_u32("created", |c| Some(c.created)),
        child_utf8("question", |c| Some(c.question.as_str())), child_u32("ordinal", |c| Some(c.ordinal)), child_u32("repeat", |c| Some(c.repeat)),
        child_f32("value_0", |c| c.values[0]), child_f32("value_1", |c| c.values[1]), child_f32("value_2", |c| c.values[2]),
        child_i64("integer", |c| c.integer), child_u8("player", |c| c.player), child_u64("end_tick", |c| c.end_tick),
    };
    let ec = map_cols! { es =>
        child_u64("tick", |e| Some(e.tick)), child_f32("throttle", |e| e.throttle), child_f32("steer", |e| e.steer),
        child_f32("pitch", |e| e.pitch), child_f32("yaw", |e| e.yaw), child_f32("roll", |e| e.roll),
        child_bool("jump", |e| e.jump), child_bool("boost", |e| e.boost), child_bool("handbrake", |e| e.handbrake),
    };
    let df = map_cols! { ch =>
        child_u32("activation_frame", |c| c.dodge.map(|d| d.activation_frame)), child_u64("start_offset", |c| c.dodge.map(|d| d.start_offset)), child_u64("duration", |c| c.dodge.map(|d| d.duration)),
        child_f32("pitch", |c| c.dodge.map(|d| d.pitch)), child_f32("yaw", |c| c.dodge.map(|d| d.yaw)), child_f32("cancel", |c| c.dodge.map(|d| d.cancel)),
        child_u32("first_update_frame", |c| c.dodge.and_then(|d| d.first_update).map(|f| f.0)), child_u64("first_update_ticks", |c| c.dodge.and_then(|d| d.first_update).map(|f| f.1)),
    };
    let mask = ch.iter().map(|c| c.dodge.is_some()).collect();
    cols.push(child_arr("entries", list_array(&e_lens, ec)));
    cols.push(child_arr("dodge", struct_array(df, Some(mask))));
    c.records("resim_choices", GROUP, &ch_lens, cols);
}

fn items(b: &RecordBatch, n: &str) -> Result<StructArray, ReadError> {
    let l = col::<ListArray>(b.column_by_name(n), n)?;
    let o = l.value_offsets();
    Ok(col::<StructArray>(Some(l.values()), n)?.slice(o[0] as usize, (o[l.len()] - o[0]) as usize))
}

macro_rules! fields {
    ($rec:expr => $($var:ident $(as $col:literal)? : $ty:ty),* $(,)?) => {
        $(let $var = col::<$ty>($rec.column_by_name(fields!(@n $var $(, $col)?)), fields!(@n $var $(, $col)?))?;)*
    };
    (@n $var:ident) => { stringify!($var) };
    (@n $var:ident, $col:literal) => { $col };
}

macro_rules! opt {
    ($a:expr, $i:expr) => {
        $a.is_valid($i).then(|| $a.value($i))
    };
}

/// The group from a file's columns `resim_update_ticks`, `resim_car_update_ticks` and `resim_choices`.
pub fn read(batch: &RecordBatch) -> Result<Resimulation, ReadError> {
    let tr = items(batch, "resim_update_ticks")?;
    fields! { tr => frame: UInt32Array, ball: UInt32Array, car_median: UInt32Array }
    let ticks = (0..tr.len()).map(|i| mk! { FrameTicks => frame: frame.value(i), ball: opt!(ball, i), car_median: opt!(car_median, i) }).collect();
    let cr = items(batch, "resim_car_update_ticks")?;
    fields! { cr => frame: UInt32Array, actor: Int64Array, created: UInt32Array, ticks_col as "ticks": UInt32Array }
    let car_ticks = (0..cr.len()).map(|i| mk! { CarTicks => frame: frame.value(i), actor: actor.value(i) as i32, created: created.value(i), ticks: ticks_col.value(i) }).collect();
    let choices = read_choices(&items(batch, "resim_choices")?)?;
    Ok(mk! { Resimulation => ticks, car_ticks, choices })
}

fn read_choices(r: &StructArray) -> Result<Vec<Choice>, ReadError> {
    fields! { r => frame: UInt32Array, actor: Int64Array, created: UInt32Array, question: StringArray, ordinal: UInt32Array, repeat: UInt32Array,
    value_0: Float32Array, value_1: Float32Array, value_2: Float32Array, integer: Int64Array, player: UInt8Array, end_tick: UInt64Array, entries: ListArray, dodge: StructArray }
    let er = col::<StructArray>(Some(entries.values()), "entries")?;
    fields! { er => tick: UInt64Array, throttle: Float32Array, steer: Float32Array, pitch: Float32Array, yaw: Float32Array, roll: Float32Array, jump: BooleanArray, boost: BooleanArray, handbrake: BooleanArray }
    fields! { dodge => activation_frame: UInt32Array, start_offset: UInt64Array, duration: UInt64Array, d_pitch as "pitch": Float32Array, d_yaw as "yaw": Float32Array, cancel: Float32Array, first_update_frame: UInt32Array, first_update_ticks: UInt64Array }
    let off = entries.value_offsets();
    macro_rules! entry { ($e:expr; $($f:ident),*) => { ScheduleEntry { tick: tick.value($e), $($f: opt!($f, $e),)* } }; }
    Ok((0..r.len()).map(|i| {
        let es = (off[i] as usize..off[i + 1] as usize).map(|e| entry!(e; throttle, steer, pitch, yaw, roll, jump, boost, handbrake)).collect();
        let dg = dodge.is_valid(i).then(|| mk! { Dodge => activation_frame: activation_frame.value(i), start_offset: start_offset.value(i), duration: duration.value(i), pitch: d_pitch.value(i), yaw: d_yaw.value(i), cancel: cancel.value(i), first_update: opt!(first_update_frame, i).map(|f| (f, first_update_ticks.value(i))) });
        mk! { Choice => frame: frame.value(i), actor: actor.value(i) as i32, created: created.value(i), question: question.value(i).to_owned(), ordinal: ordinal.value(i), repeat: repeat.value(i), values: [opt!(value_0, i), opt!(value_1, i), opt!(value_2, i)], integer: opt!(integer, i), player: opt!(player, i), end_tick: opt!(end_tick, i), entries: es, dodge: dg }
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_group_reads_back_with_entries_of_frames_without_rows() {
        let s = mk! { def ScheduleEntry => tick: 38, throttle: Some(1.0), steer: Some(-0.5), boost: Some(true), handbrake: Some(false) };
        let d = mk! { Dodge => activation_frame: 5, start_offset: 1, duration: 6, pitch: -1.0, yaw: 0.25, cancel: 0.5, first_update: None };
        let mut g = mk! { Resimulation =>
            ticks: vec![mk! { FrameTicks => frame: 1, ball: Some(2), car_median: None }, mk! { FrameTicks => frame: 9, ball: None, car_median: Some(3) }],
            car_ticks: vec![mk! { CarTicks => frame: 4, actor: -1, created: 2, ticks: 1 }],
            choices: vec![mk! { def Choice => frame: 5, actor: 7, created: 2, question: "ground_schedule".into(), ordinal: 3, integer: Some(-2), end_tick: Some(40), entries: vec![s], dodge: Some(d) }, mk! { def Choice => frame: 2, actor: 7, created: 2, question: "control_shift".into(), repeat: 12, integer: Some(1) }],
        };
        let mut cols = Columns::default();
        cols.u32("frame", "frame", None, [Some(3), Some(6)]);
        super::columns(&mut cols, &[3, 6], &g, None, None);
        let batch = cols.finish().unwrap();
        let l = col::<ListArray>(batch.column_by_name("resim_update_ticks"), "").unwrap();
        g.choices.sort_by_key(|c| c.frame);
        assert_eq!((l.value_length(0), l.value_length(1)), (1, 1));
        assert_eq!(read(&batch).unwrap(), g);
    }
}
