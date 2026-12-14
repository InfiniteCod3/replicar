//! The `network` group: every value replicar reads from the replay, per frame, in replay units.

use replicar_format::{Columns, RecordBatch, child_bool, child_i32, child_u8};

use crate::decode::{
    GameState, NetworkBody, NetworkCar, NetworkPlayer, NetworkReplay, NetworkValue,
};
use crate::simulate::SimPlayer;

const GROUP: &str = "network";
const XYZ: [&str; 3] = ["x", "y", "z"];
const XYZW: [&str; 4] = ["x", "y", "z", "w"];

trait NetCol: Copy {
    fn col(c: &mut Columns, name: String, vals: Vec<Option<Self>>);
}

macro_rules! impl_net {
    ($t:ty, $m:ident $(, $u:expr)?) => {
        impl NetCol for $t {
            fn col(c: &mut Columns, name: String, vals: Vec<Option<Self>>) {
                c.$m(name, GROUP, $($u,)? vals);
            }
        }
    };
}
impl_net!(f32, f32, None);
impl_net!(u8, u8, None);
impl_net!(u32, u32, None);
impl_net!(i32, i32);
impl_net!(bool, bool);

fn vec_col<const N: usize>(
    cols: &mut Columns,
    name: String,
    comps: [&str; N],
    vals: &[Option<&NetworkValue<[f32; N]>>],
) {
    for (i, k) in comps.iter().enumerate() {
        cols.f32(
            format!("{name}_{k}"),
            GROUP,
            None,
            vals.iter().map(|v| v.map(|v| v.value[i])),
        );
    }
    cols.u32(
        format!("{name}_frame"),
        GROUP,
        None,
        vals.iter().map(|v| v.map(|v| v.frame.0)),
    );
}

fn scalar<T: NetCol>(cols: &mut Columns, name: String, vals: &[Option<&NetworkValue<T>>]) {
    T::col(
        cols,
        name.clone(),
        vals.iter().map(|v| v.map(|v| v.value)).collect(),
    );
    cols.u32(
        format!("{name}_frame"),
        GROUP,
        None,
        vals.iter().map(|v| v.map(|v| v.frame.0)),
    );
}

macro_rules! field_vecs {
    ($cols:expr, $p:expr, $sl:expr, vec $comps:expr => $($n:expr => $g:expr)*) => {
        $(let vals: Vec<_> = $sl.iter().map(|x| x.and_then($g)).collect();
          vec_col($cols, format!("{}_{}", $p, $n), $comps, &vals);)*
    };
    ($cols:expr, $p:expr, $sl:expr, $($n:expr => $g:expr)*) => {
        $(let vals: Vec<_> = $sl.iter().map(|x| x.and_then($g)).collect();
          scalar($cols, format!("{}_{}", $p, $n), &vals);)*
    };
}

fn body_cols(cols: &mut Columns, name: &str, bodies: &[Option<&NetworkBody>]) {
    field_vecs!(cols, name, bodies, vec XYZ => "position" => |b| b.position.as_ref());
    field_vecs!(cols, name, bodies, vec XYZW => "rotation" => |b| b.rotation.as_ref());
    field_vecs!(
        cols, name, bodies, vec XYZ =>
        "velocity" => |b| b.linear_velocity.as_ref()
        "angular_velocity_raw" => |b| b.angular_velocity_raw.as_ref()
    );
    field_vecs!(cols, name, bodies, "sleeping" => |b| b.sleeping.as_ref());
}

fn car_cols(cols: &mut Columns, name: &str, cars: &[Option<&NetworkCar>]) {
    cols.i32(
        format!("{name}_actor"),
        GROUP,
        cars.iter().map(|c| c.map(|c| c.life.actor.0)),
    );
    cols.u32(
        format!("{name}_created"),
        GROUP,
        None,
        cars.iter().map(|c| c.map(|c| c.life.created.0)),
    );
    cols.bool(
        format!("{name}_player_link_active"),
        GROUP,
        cars.iter().map(|c| c.map(|c| c.player_link_active)),
    );
    let bodies: Vec<_> = cars.iter().map(|c| c.map(|c| &c.body)).collect();
    body_cols(cols, name, &bodies);
    field_vecs!(cols, name, cars,
        "boost" => |c| c.boost.as_ref() "throttle" => |c| c.inputs.throttle.as_ref()
        "steer" => |c| c.inputs.steer.as_ref() "boost_raw" => |c| c.boost_raw.as_ref()
        "boost_active_raw" => |c| c.inputs.boost_active_raw.as_ref()
        "jump_active_raw" => |c| c.inputs.jump_active_raw.as_ref()
        "double_jump_active_raw" => |c| c.inputs.double_jump_active_raw.as_ref()
        "dodge_active_raw" => |c| c.inputs.dodge_active_raw.as_ref()
        "flip_car_active_raw" => |c| c.inputs.flip_car_active_raw.as_ref()
        "handbrake" => |c| c.inputs.handbrake.as_ref()
    );
    field_vecs!(
        cols, name, cars, vec XYZ => "dodge_torque_raw" => |c| c.inputs.dodge_torque_raw.as_ref()
    );
    field_vecs!(cols, name, cars, "body_product_id" => |c| c.body_product_id.as_ref());
}

fn player_cols(cols: &mut Columns, name: &str, players: &[Option<&NetworkPlayer>]) {
    macro_rules! stat_cols {
        ($($f:ident)*) => {
            field_vecs!(cols, name, players, $(stringify!($f) => |p| p.stats.$f.as_ref())*);
        };
    }
    stat_cols!(match_score goals assists saves shots demolitions epic_saves clears centers
        aerial_hits first_touches crossbar_hits bicycle_hits juggle_hits flip_resets
        times_demolished);
    field_vecs!(cols, name, players, "ping_raw" => |p| p.ping_raw.as_ref());
}

/// The `network` columns, one row per frame of `network`, with `players` in simulation order.
pub(crate) fn network_columns(
    network: &NetworkReplay,
    players: &[SimPlayer],
) -> Result<RecordBatch, replicar_format::WriteError> {
    let (frs, mut cols) = (&network.frames, Columns::default());
    macro_rules! nf_sc {
        ($($n:expr => $g:expr),+ $(,)?) => {
            $(let v: Vec<_> = frs.iter().map($g).collect(); scalar(&mut cols, $n, &v);)+
        };
    }
    nf_sc!(
        "network_seconds_remaining".to_owned() =>
            |f: &crate::decode::NetworkFrame| f.seconds_remaining.as_ref(),
        "network_overtime".to_owned() => |f: &crate::decode::NetworkFrame| f.overtime.as_ref(),
    );
    for (t, nm) in ["blue", "orange"].iter().enumerate() {
        nf_sc!(
            format!("network_{nm}_score") =>
                |f: &crate::decode::NetworkFrame| f.team_scores[t].as_ref()
        );
    }
    cols.strings(
        "network_game_state",
        GROUP,
        frs.iter().map(|f| {
            f.game_state.as_ref().map(|s| match &s.value {
                GameState::Other(n) => n.clone(),
                st => format!("{st:?}"),
            })
        }),
    );
    cols.u32(
        "network_game_state_frame",
        GROUP,
        None,
        frs.iter().map(|f| f.game_state.as_ref().map(|v| v.frame.0)),
    );
    let balls: Vec<_> = frs.iter().map(|f| f.ball.as_ref()).collect();
    body_cols(&mut cols, "network_ball", &balls);
    for pl in players {
        let p = pl.index.0;
        let cars: Vec<_> = frs
            .iter()
            .map(|f| {
                f.current_cars()
                    .into_iter()
                    .find(|c| c.player.as_ref() == Some(&pl.key))
            })
            .collect();
        car_cols(&mut cols, &format!("network_car_{p}"), &cars);
        let actors: Vec<_> = frs
            .iter()
            .map(|f| f.players.iter().find(|q| q.key == pl.key))
            .collect();
        player_cols(&mut cols, &format!("network_player_{p}"), &actors);
    }
    let (recs, lens): (Vec<_>, Vec<usize>) = (
        frs.iter().flat_map(|f| &f.pad_records).collect(),
        frs.iter().map(|f| f.pad_records.len()).collect(),
    );
    macro_rules! kids {
        ($($f:ident $n:literal => $e:expr;)+) => {
            vec![$($f($n, recs.iter().map($e).collect())),+]
        };
    }
    cols.records(
        "network_pad_records",
        GROUP,
        &lens,
        kids!(
            child_i32 "pad" => |r| Some(r.pad.0);
            child_i32 "instigator_car" => |r| r.instigator_car.map(|c| c.0);
            child_u8 "picked_up_raw" => |r| Some(r.picked_up_raw);
            child_bool "repeat" => |r| Some(r.repeat);
        ),
    );
    Ok(cols.finish()?)
}
