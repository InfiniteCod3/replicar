//! The `diagnostics` group: prediction errors, RocketSim events, and simulated touches.

use glam::{Mat3A, Vec3A};
use replicar_format::{
    Columns, FrameIndex, RecordBatch, child_bool, child_f32, child_i32, child_str, child_u8,
    child_u16, child_u64,
};
use rocketsim::ArenaEvent;

use crate::annotate::SimulatedTouch;
use crate::decode::{NetworkBody, NetworkFrame, NetworkValue};
use crate::simulate::{Prediction, SimEvent};
use crate::update_ticks::quaternion;

const GROUP: &str = "diagnostics";

macro_rules! structs {
    ($($(#[$d:meta])+ struct $s:ident { $($f:ident: $t:ty),+ $(,)? })+) => {$(
        $(#[$d])+ pub(crate) struct $s { $(pub $f: $t),+ }
    )+};
}
structs! {
    /// The error of a prediction against the update that corrected it.
    #[derive(Debug, Clone, Copy)]
    struct PredictionError {
        car: Option<i32>, seconds_since_previous: f32, position_error: [f32; 3],
        velocity_error: Option<f32>, rotation_error_degrees: Option<f32>,
        angular_velocity_error: Option<f32>, hold_position_error: f32,
        linear_position_error: Option<f32>, hold_velocity_error: Option<f32>,
        hold_rotation_error_degrees: Option<f32>, hold_angular_velocity_error: Option<f32>,
        is_on_ground: Option<bool>,
    }
    /// One frame's diagnostics.
    #[derive(Debug, Clone, Default)]
    struct DiagnosticsRow {
        errors: Vec<PredictionError>, events: Vec<SimEvent>, touches: Vec<SimulatedTouch>,
    }
}

fn rot_err_deg(a: Mat3A, b: Mat3A) -> f32 {
    let tr = a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis) + a.z_axis.dot(b.z_axis);
    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees()
}

/// The error of `prediction` against `body` at `index`, with `previous` as baseline.
pub(crate) fn prediction_error(
    frames: &[NetworkFrame],
    index: usize,
    prediction: &Prediction,
    body: &NetworkBody,
    previous: Option<&NetworkBody>,
) -> Option<PredictionError> {
    let at = |f: FrameIndex| f.get() == index;
    let act = body.position.as_ref().filter(|v| at(v.frame))?;
    let ppos = previous?
        .position
        .as_ref()
        .filter(|p| p.frame.get() < index)?;
    let dt = frames[index].time - frames[ppos.frame.get()].time;
    if !dt.is_finite() || dt <= 0.0 || dt > 0.5 {
        return None;
    }
    let rec = |f: FrameIndex| {
        f.get() < index
            && matches!(frames[index].time - frames[f.get()].time, g if g.is_finite()
                && g > 0.0 && g <= 0.5)
    };
    let (pred, ap, pv) = (
        &prediction.phys,
        Vec3A::from(act.value),
        Vec3A::from(ppos.value),
    );
    let linear_position_error = previous
        .and_then(|b| b.linear_velocity.as_ref())
        .filter(|v| rec(v.frame))
        .map(|v| (pv + Vec3A::from(v.value) * dt - ap).length());
    let vpair = |get: fn(&NetworkBody) -> Option<&NetworkValue<[f32; 3]>>, sc: f32| {
        let now = Vec3A::from(get(body).filter(|v| at(v.frame))?.value) * sc;
        let bef = Vec3A::from(get(previous?).filter(|v| rec(v.frame))?.value) * sc;
        Some((now, bef))
    };
    let (vel, ang) = (
        vpair(|b| b.linear_velocity.as_ref(), 1.0),
        vpair(|b| b.angular_velocity_raw.as_ref(), 0.01),
    );
    let rot = body
        .rotation
        .as_ref()
        .filter(|v| at(v.frame))
        .zip(
            previous
                .and_then(|b| b.rotation.as_ref())
                .filter(|v| rec(v.frame)),
        )
        .and_then(|(n, b)| {
            Some((
                Mat3A::from_quat(quaternion(n.value)?),
                Mat3A::from_quat(quaternion(b.value)?),
            ))
        });
    Some(PredictionError {
        car: prediction.car.map(|c| c.0),
        seconds_since_previous: dt,
        position_error: (pred.pos - ap).to_array(),
        velocity_error: vel.map(|(n, _)| (pred.vel - n).length()),
        rotation_error_degrees: rot.map(|(n, _)| rot_err_deg(pred.rot_mat, n)),
        angular_velocity_error: ang.map(|(n, _)| (pred.ang_vel - n).length()),
        hold_position_error: (pv - ap).length(),
        linear_position_error,
        hold_velocity_error: vel.map(|(n, b)| (b - n).length()),
        hold_rotation_error_degrees: rot.map(|(n, b)| rot_err_deg(b, n)),
        hold_angular_velocity_error: ang.map(|(n, b)| (b - n).length()),
        is_on_ground: prediction.is_on_ground,
    })
}

/// The prediction errors of a frame's predictions.
pub(crate) fn frame_errors(
    frames: &[NetworkFrame],
    index: usize,
    predictions: &[Prediction],
) -> Vec<PredictionError> {
    let (fr, prev) = (&frames[index], index.checked_sub(1).map(|i| &frames[i]));
    predictions
        .iter()
        .filter_map(|p| {
            let (cur, pbody) = match p.car {
                None => (fr.ball.as_ref()?, prev.and_then(|x| x.ball.as_ref())),
                Some(a) => (
                    &fr.cars.iter().find(|c| c.life.actor == a)?.body,
                    prev.and_then(|x| x.cars.iter().find(|c| c.life.actor == a))
                        .map(|c| &c.body),
                ),
            };
            prediction_error(frames, index, p, cur, pbody)
        })
        .collect()
}

fn xyz(v: Vec3A) -> [Option<f32>; 3] {
    v.to_array().map(Some)
}

#[derive(Default)]
struct EvRow {
    kind: &'static str,
    p: Option<u8>,
    op: Option<u8>,
    pad: Option<u16>,
    demo: Option<bool>,
    pt: [Option<f32>; 3],
    norm: [Option<f32>; 3],
    ext: [Option<f32>; 3],
}

/// The group's columns, one row per frame.
pub(crate) fn diagnostics_columns(
    rows: &[DiagnosticsRow],
) -> Result<RecordBatch, replicar_format::WriteError> {
    let mut cols = Columns::default();
    let errs: Vec<&PredictionError> = rows.iter().flat_map(|r| &r.errors).collect();
    let err_lens: Vec<usize> = rows.iter().map(|r| r.errors.len()).collect();
    macro_rules! ef { ($($n:literal => $e:expr)*) => { vec![
        child_i32("car_actor", errs.iter().map(|e| e.car).collect()),
        $(child_f32($n, errs.iter().map($e).collect()),)*
        child_bool("is_on_ground", errs.iter().map(|e| e.is_on_ground).collect()),
    ] }; }
    cols.records(
        "prediction_errors",
        GROUP,
        &err_lens,
        ef! {
            "seconds_since_previous" => |e| Some(e.seconds_since_previous)
            "position_error_x" => |e| Some(e.position_error[0])
            "position_error_y" => |e| Some(e.position_error[1])
            "position_error_z" => |e| Some(e.position_error[2])
            "velocity_error" => |e| e.velocity_error
            "rotation_error_degrees" => |e| e.rotation_error_degrees
            "angular_velocity_error" => |e| e.angular_velocity_error
            "hold_position_error" => |e| Some(e.hold_position_error)
            "linear_position_error" => |e| e.linear_position_error
            "hold_velocity_error" => |e| e.hold_velocity_error
            "hold_rotation_error_degrees" => |e| e.hold_rotation_error_degrees
            "hold_angular_velocity_error" => |e| e.hold_angular_velocity_error
        },
    );

    let evs: Vec<&SimEvent> = rows.iter().flat_map(|r| &r.events).collect();
    let ev_lens: Vec<usize> = rows.iter().map(|r| r.events.len()).collect();
    let pl = |i: usize| u8::try_from(i).ok();
    macro_rules! ev {
        ($k:expr; $($f:ident: $v:expr),* $(,)?) => {
            EvRow { kind: $k, $($f: $v,)* ..EvRow::default() }
        };
    }
    let flds: Vec<EvRow> = evs.iter().map(|e| match &e.event {
        ArenaEvent::BallHitWorld(h) =>
            ev!("ball_hit_world"; pt: xyz(h.contact_point), norm: xyz(h.contact_normal)),
        ArenaEvent::CarHitBall(h) => ev!(
            "car_hit_ball"; p: pl(h.car_idx), pt: xyz(h.contact_point), ext: xyz(h.extra_hit_vel)
        ),
        ArenaEvent::CarHitCar(h) => ev!(
            "car_hit_car"; p: pl(h.bumper_car_idx), op: pl(h.victim_car_idx),
            demo: Some(h.is_demo), pt: xyz(h.contact_point)
        ),
        ArenaEvent::CarHitWorld(h) => ev!(
            "car_hit_world"; p: pl(h.car_idx), pt: xyz(h.contact_point), norm: xyz(h.contact_normal)
        ),
        ArenaEvent::CarPickupBoost(h) =>
            ev!("car_pickup_boost"; p: pl(h.car_idx), pad: u16::try_from(h.boost_pad_idx).ok()),
        ArenaEvent::CarLanded(h) => ev!("car_landed"; p: pl(h.car_idx)),
    }).collect();
    let mut ch = vec![
        child_u64("sim_tick", evs.iter().map(|e| Some(e.sim_tick)).collect()),
        child_str("kind", flds.iter().map(|f| Some(f.kind)).collect()),
        child_u8("player", flds.iter().map(|f| f.p).collect()),
        child_u8("other_player", flds.iter().map(|f| f.op).collect()),
        child_u16("pad", flds.iter().map(|f| f.pad).collect()),
        child_bool("is_demo", flds.iter().map(|f| f.demo).collect()),
    ];
    for (name, get) in [
        ("point", (|f: &EvRow| f.pt) as fn(&EvRow) -> _),
        ("normal", |f| f.norm),
        ("extra_velocity", |f| f.ext),
    ] {
        for (i, ax) in ["x", "y", "z"].iter().enumerate() {
            ch.push(child_f32(
                &format!("{name}_{ax}"),
                flds.iter().map(|f| get(f)[i]).collect(),
            ));
        }
    }
    cols.records("simulated_events", GROUP, &ev_lens, ch);

    let ts: Vec<&SimulatedTouch> = rows.iter().flat_map(|r| &r.touches).collect();
    let t_lens: Vec<usize> = rows.iter().map(|r| r.touches.len()).collect();
    let mut tch = vec![
        child_u8("player", ts.iter().map(|t| Some(t.player.0)).collect()),
        child_u64(
            "replay_tick",
            ts.iter().map(|t| Some(t.replay_tick)).collect(),
        ),
    ];
    for (i, ax) in ["x", "y", "z"].iter().enumerate() {
        tch.push(child_f32(
            &format!("point_{ax}"),
            ts.iter().map(|t| Some(t.contact_point[i])).collect(),
        ));
    }
    cols.records("simulated_touches", GROUP, &t_lens, tch);
    Ok(cols.finish()?)
}
