//! Reading the `state` group back into rows (`record::State`), for restoring RocketSim states from a file. A
//! quantized body is decoded with its field's scale.

use std::path::Path;

use arrow_array::types::UInt8Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float32Array, Int16Array, Int32Array,
    RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::DataType;

use crate::header::Header;
use crate::read::{ReadError, col, missing, read};
use crate::record::{Ball, Body, Car, CarInternals, Controls, State};
use crate::{AirControlSource, CarStatus, FrameIndex, GroundControlSource};

/// One row's state: the frame, the sim tick and the state.
#[derive(Debug, Clone, PartialEq)]
pub struct StateRow {
    pub frame: FrameIndex,
    pub sim_tick: u64,
    pub state: State,
}

pub(crate) type ColRes<T> = Result<Vec<Option<T>>, ReadError>;

fn get<'a, A: Array + 'static>(b: &'a RecordBatch, n: &str) -> Result<&'a A, ReadError> {
    col(b.column_by_name(n), n)
}

fn sc(it: impl Iterator<Item = Option<f64>>, k: f64) -> Vec<Option<f32>> {
    it.map(|v| v.map(|v| (v * k) as f32)).collect()
}

fn floats(b: &RecordBatch, n: &str) -> ColRes<f32> {
    let s = b.schema();
    let f = s.field_with_name(n).map_err(|_| missing(n))?;
    let k: Option<f64> = f.metadata().get("scale").and_then(|v| v.parse().ok());
    Ok(match (f.data_type(), k) {
        (DataType::Float32, _) => get::<Float32Array>(b, n)?.iter().collect(),
        (DataType::Int32, Some(k)) => {
            sc(get::<Int32Array>(b, n)?.iter().map(|v| v.map(f64::from)), k)
        }
        (DataType::Int16, Some(k)) => {
            sc(get::<Int16Array>(b, n)?.iter().map(|v| v.map(f64::from)), k)
        }
        _ => return Err(missing(n)),
    })
}

fn bools(b: &RecordBatch, n: &str) -> ColRes<bool> {
    Ok(get::<BooleanArray>(b, n)?.iter().collect())
}

macro_rules! cols {
    ($b:expr, $p:expr, $f:ident => [$($k:expr),* $(,)?]) => { [$($f($b, &format!("{}_{}", $p, $k))?),*] };
}

macro_rules! map_rows {
    ($n:expr, |$r:ident| $t:ident => $($k:ident : $v:expr),* $(,)?) => {
        (0..$n).map(|$r| Some($t { $($k: $v),* })).collect()
    };
}

fn bodies(b: &RecordBatch, p: &str) -> Result<Vec<Option<Body>>, ReadError> {
    let [px, py, pz, vx, vy, vz, wx, wy, wz, qx, qy, qz, qw] = cols!(b, p, floats => [
        "position_x", "position_y", "position_z", "velocity_x", "velocity_y", "velocity_z",
        "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
        "rotation_x", "rotation_y", "rotation_z", "rotation_w"
    ]);
    Ok(map_rows! { b.num_rows(), |r| Body =>
        position: [px[r]?, py[r]?, pz[r]?], velocity: [vx[r]?, vy[r]?, vz[r]?],
        angular_velocity: [wx[r]?, wy[r]?, wz[r]?], rotation: [qx[r]?, qy[r]?, qz[r]?, qw[r]?],
    })
}

fn controls(b: &RecordBatch, p: &str) -> Result<Vec<Option<Controls>>, ReadError> {
    let [th, st, pi, ya, ro] = cols!(b, p, floats => ["throttle", "steer", "pitch", "yaw", "roll"]);
    let [jp, bs, hb] = cols!(b, p, bools => ["jump", "boost", "handbrake"]);
    Ok(map_rows! { b.num_rows(), |r| Controls =>
        throttle: th[r]?, steer: st[r]?, pitch: pi[r]?, yaw: ya[r]?, roll: ro[r]?,
        jump: jp[r]?, boost: bs[r]?, handbrake: hb[r]?,
    })
}

fn cars(b: &RecordBatch, p: usize) -> Result<Vec<Option<Car>>, ReadError> {
    let pfx = format!("car_{p}");
    let name = |f: &str| format!("{pfx}_{f}");
    let body = bodies(b, &pfx)?;
    let boost = floats(b, &name("boost"))?;
    let c0 = controls(b, &name("controls"))?;
    let c1 = controls(b, &name("previous_controls"))?;
    let [w0, w1, w2, w3] = cols!(b, &pfx, bools => ["wheel_0_contact", "wheel_1_contact", "wheel_2_contact", "wheel_3_contact"]);
    let [tx, ty, tz, nx, ny, nz] = cols!(b, &pfx, floats => [
        "flip_relative_torque_x", "flip_relative_torque_y", "flip_relative_torque_z",
        "world_contact_normal_x", "world_contact_normal_y", "world_contact_normal_z"
    ]);
    let jt: &UInt32Array = get(b, &name("jump_ticks"))?;
    let lh: &UInt64Array = get(b, &name("last_extra_hit_tick"))?;
    macro_rules! read_internals {
        (bools: [$($k:ident),*], floats: [$($f:ident),*]) => {{
            $(let $k = bools(b, &name(stringify!($k)))?;)*
            $(let $f = floats(b, &name(stringify!($f)))?;)*
            map_rows!(b.num_rows(), |r| Car =>
                body: body[r]?, boost: boost[r]?, controls: c0[r]?, previous_controls: c1[r]?,
                internals: CarInternals {
                    $($k: $k[r]?,)* $($f: $f[r]?,)*
                    wheels_with_contact: [w0[r]?, w1[r]?, w2[r]?, w3[r]?],
                    flip_relative_torque: [tx[r]?, ty[r]?, tz[r]?],
                    jump_ticks: jt.is_valid(r).then(|| jt.value(r))?,
                    last_extra_hit_tick: lh.is_valid(r).then(|| lh.value(r)),
                    world_contact_normal: nx[r].zip(ny[r]).zip(nz[r]).map(|((x, y), z)| [x, y, z]),
                },
            )
        }};
    }
    Ok(read_internals! {
        bools: [is_on_ground, has_jumped, has_double_jumped, has_flipped, is_flipping, is_jumping, is_boosting, is_supersonic, is_auto_flipping, is_demoed],
        floats: [flip_time, air_time, air_time_since_jump, time_since_boosted, boosting_time, supersonic_grace_timer, handbrake_value, auto_flip_timer, auto_flip_torque_scale, bump_cooldown_timer, demo_respawn_timer]
    })
}

fn opt<T>(b: &RecordBatch, p: usize, k: &str, f: fn(&str) -> Option<T>) -> ColRes<T> {
    let c = b.column_by_name(&format!("car_{p}_{k}"));
    c.map_or_else(
        || Ok((0..b.num_rows()).map(|_| None).collect()),
        |a| dict_names(Some(a), f),
    )
}

/// Every row's state from a file with the `state` group.
pub fn read_states(path: &Path) -> Result<(Header, Vec<StateRow>), ReadError> {
    let (hdr, b) = read(path, None)?;
    let frame: &UInt32Array = get(&b, "frame")?;
    let sim_tick: &UInt64Array = get(&b, "sim_tick")?;
    let ball = bodies(&b, "ball")?;
    let since_ko: &UInt64Array = get(&b, "ball_ticks_since_kickoff")?;
    let mut out: Vec<_> = (0..b.num_rows())
        .map(|r| {
            let bl = mk! { Ball => body: ball[r].unwrap_or_default(), ticks_since_kickoff: since_ko.value(r) };
            mk! { StateRow => frame: FrameIndex(frame.value(r)), sim_tick: sim_tick.value(r), state: mk! { def State => ball: bl } }
        })
        .collect();
    for p in 0..hdr.players.len() {
        let cs = dict_names(
            b.column_by_name(&format!("car_{p}_status")),
            CarStatus::from_name,
        )?;
        let inf = bools(&b, &format!("car_{p}_status_inferred"))?;
        let car = cars(&b, p)?;
        let (af, gf) = (AirControlSource::from_name, GroundControlSource::from_name);
        let (air, gnd) = (
            opt(&b, p, "air_controls_source", af)?,
            opt(&b, p, "ground_controls_source", gf)?,
        );
        for (r, row) in out.iter_mut().enumerate() {
            let s = &mut row.state;
            s.car_status.push(cs[r].unwrap_or(CarStatus::Absent));
            s.car_status_inferred.push(inf[r].unwrap_or(false));
            s.cars.push(car[r]);
            s.air_controls_source.push(air[r]);
            s.ground_controls_source.push(gnd[r]);
        }
    }
    for k in 0..hdr.pads.len() {
        let col = floats(&b, &format!("pad_{k}_cooldown"))?;
        for (row, v) in out.iter_mut().zip(col) {
            row.state.pad_cooldowns.push(v.unwrap_or(0.0));
        }
    }
    if ball.iter().any(Option::is_none) {
        return Err(missing("ball"));
    }
    Ok((hdr, out))
}

fn dict_names<T>(a: Option<&ArrayRef>, parse: fn(&str) -> Option<T>) -> ColRes<T> {
    let m = || missing("car status");
    let d: &DictionaryArray<UInt8Type> = a.and_then(|c| c.as_any().downcast_ref()).ok_or_else(m)?;
    let v: &StringArray = d.values().as_any().downcast_ref().ok_or_else(m)?;
    Ok(d.keys()
        .iter()
        .map(|k| k.and_then(|k| parse(v.value(usize::from(k)))))
        .collect())
}
