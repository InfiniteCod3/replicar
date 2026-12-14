//! The `resimulation` group to and from what the simulator needs.

use std::collections::BTreeMap;

use replicar_format::resimulation::{
    CarTicks, Choice as Stored, Dodge, FrameTicks, Resimulation, ScheduleEntry,
};
use replicar_format::{AirControlSource, FrameIndex};

use crate::air::AirControls;
use crate::decode::{ActorId, CarLife};
use crate::infer::recorded::{Choice, Question, Recording};
use crate::infer::{AirSchedule, DodgePlan, GroundChoice, GroundSchedule};
use crate::update_ticks::UpdateTicks;
use crate::{Error, PlayerIndex};

macro_rules! mk {
    (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { Self { $($f: $v,)* $(..$r)? } };
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}
macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

macro_rules! q_map {
    ($($q:ident => $s:literal)*) => {
        fn q_name(q: Question) -> &'static str { match q { $(Question::$q => $s,)* } }
        fn q_of(s: &str) -> Option<Question> { match s { $($s => Some(Question::$q),)* _ => None } }
    };
}
q_map! {
    AirControls => "air_controls" FlipPitch => "flip_pitch" DodgeStart => "dodge_start"
    AirSchedule => "air_schedule" GroundSchedule => "ground_schedule"
    TicksOverride => "ticks_override" DodgeHandled => "dodge_handled"
    ControlShift => "control_shift"
}

/// The group of a run: its update ticks and its recording.
#[must_use]
pub fn to_group(ticks: Option<&UpdateTicks>, recording: &Recording) -> Resimulation {
    to_group_impl(ticks, recording)
}

/// The update ticks and recording of a group, for `frames` frames.
pub fn from_group(
    group: &Resimulation,
    frames: usize,
    with_ticks: bool,
) -> Result<(Option<UpdateTicks>, Recording), Error> {
    from_group_impl(group, frames, with_ticks)
}

tblk! {
fn dodge(p: &DodgePlan) -> Dodge {
    mk!(Dodge => activation_frame = p.activation_frame as u32; start_offset = p.start_offset;
        duration = p.duration; pitch = p.pitch; yaw = p.yaw; cancel = p.cancel;
        first_update = p.first_update.map(|(f, t)| (f as u32, t)))
}
fn plan(d: &Dodge) -> DodgePlan {
    mk!(DodgePlan => activation_frame = d.activation_frame as usize; start_offset = d.start_offset;
        duration = d.duration; pitch = d.pitch; yaw = d.yaw; cancel = d.cancel;
        first_update = d.first_update.map(|(f, t)| (f as usize, t)); hold_offset = None)
}
fn invalid(what: &str) -> Error {
    Error::Resimulation(format!("the resimulation group has an invalid {what}"))
}
fn need<T>(opt: Option<T>, what: &str) -> Result<T, Error> { opt.ok_or_else(|| invalid(what)) }
fn to_group_impl(ticks: Option<&UpdateTicks>, recording: &Recording) -> Resimulation {
    let mut group = Resimulation::default();
    if let Some(t) = ticks {
        group.ticks = t.ball.iter().zip(&t.car_median).enumerate()
            .filter(|(_, (b, m))| b.is_some() || m.is_some())
            .map(|(f, (&ball, &car_median))| mk!(
                FrameTicks => frame = f as u32; ball = ball; car_median = car_median
            )).collect();
        group.car_ticks = t.cars.iter().map(|(&(life, fr), &ticks)| mk!(
            CarTicks => frame = fr.0; actor = life.actor.0; created = life.created.0; ticks = ticks
        )).collect();
    }
    let mut prev: Option<(crate::infer::recorded::Key, &Choice)> = None;
    for (&key, (fr, ch)) in &recording.choices {
        if let Some(((life, q, ord), last)) = prev && let Some(st) = group.choices.last_mut()
            && (life, q) == (key.0, key.1) && key.2 == ord + 1 && last == ch
        {
            st.repeat += 1; prev = Some((key, ch)); continue;
        }
        prev = Some((key, ch));
        let (life, q, ordinal) = key;
        let mut st = mk!(Stored => frame = *fr; actor = life.actor.0; created = life.created.0;
            question = q_name(q).to_owned(); ordinal = ordinal; ..Stored::default());
        match ch {
            Choice::AirControls(c, src) => {
                st.values = [Some(c.pitch), Some(c.yaw), Some(c.roll)];
                st.integer = Some(i64::from(*src == AirControlSource::Lookahead));
            }
            Choice::FlipPitch(p) => st.values[0] = Some(*p),
            Choice::DodgeStart(p) =>
                (st.dodge, st.integer) = (Some(dodge(p)), p.hold_offset.map(|h| h as i64)),
            Choice::AirSchedule(sc, shift) => {
                (st.player, st.end_tick, st.integer) =
                    (Some(sc.player.0), Some(sc.end_tick), Some(i64::from(*shift)));
                st.entries = sc.entries.iter().map(|&(tick, c)| mk!(ScheduleEntry =>
                    tick = tick; pitch = Some(c.pitch); yaw = Some(c.yaw);
                    roll = Some(c.roll); ..ScheduleEntry::default()
                )).collect();
            }
            Choice::GroundSchedule(gc) => {
                (st.end_tick, st.integer, st.dodge) =
                    (Some(gc.schedule.end_tick), gc.schedule.shift, gc.dodge.as_ref().map(dodge));
                let full = !gc.schedule.jump_only;
                st.entries = gc.schedule.entries.iter()
                    .map(|&(tick, th, sr, hb, bst, jump)| mk!(
                        ScheduleEntry => tick = tick; throttle = full.then_some(th);
                        steer = full.then_some(sr); handbrake = full.then_some(hb);
                        boost = full.then_some(bst); jump = jump; ..ScheduleEntry::default()
                    )).collect();
            }
            Choice::TicksOverride(t) => st.integer = Some(*t as i64),
            Choice::DodgeHandled => {}
            Choice::ControlShift(s) => st.integer = Some(*s),
        }
        group.choices.push(st);
    }
    group
}
fn from_group_impl(
    group: &Resimulation, frames: usize, with_ticks: bool,
) -> Result<(Option<UpdateTicks>, Recording), Error> {
    let ticks = with_ticks.then(|| {
        let mut ticks = mk!(UpdateTicks =>
            ball = vec![None; frames]; car_median = vec![None; frames]; ..UpdateTicks::default()
        );
        for t in &group.ticks {
            if let Some(f) = ticks.ball.get_mut(t.frame as usize) {
                (*f, ticks.car_median[t.frame as usize]) = (t.ball, t.car_median);
            }
        }
        ticks.cars = group.car_ticks.iter().map(|t| (
            (mk!(CarLife => actor = ActorId(t.actor); created = FrameIndex(t.created)),
                FrameIndex(t.frame)),
            t.ticks,
        )).collect();
        ticks
    });
    let mut choices = BTreeMap::new();
    for s in &group.choices {
        let q = need(q_of(&s.question), "question")?;
        let life = mk!(CarLife => actor = ActorId(s.actor); created = FrameIndex(s.created));
        let val = |k: usize| need(s.values[k], "value");
        let int = || need(s.integer, "integer");
        let ch = match q {
            Question::AirControls => Choice::AirControls(
                mk!(AirControls => pitch = val(0)?; yaw = val(1)?; roll = val(2)?),
                if int()? == 1 { AirControlSource::Lookahead } else { AirControlSource::Persisted },
            ),
            Question::FlipPitch => Choice::FlipPitch(val(0)?),
            Question::DodgeStart => {
                let mut p = plan(need(s.dodge.as_ref(), "dodge")?);
                p.hold_offset = s.integer
                    .map(|h| u64::try_from(h).map_err(|_| invalid("hold offset"))).transpose()?;
                Choice::DodgeStart(p)
            }
            Question::AirSchedule => {
                let entries = s.entries.iter().map(|e| Ok((e.tick, mk!(AirControls =>
                    pitch = need(e.pitch, "pitch")?; yaw = need(e.yaw, "yaw")?;
                    roll = need(e.roll, "roll")?
                )))).collect::<Result<_, Error>>()?;
                let sc = mk!(AirSchedule => player = PlayerIndex(need(s.player, "player")?);
                    end_tick = need(s.end_tick, "end tick")?; entries = entries);
                Choice::AirSchedule(sc, i32::try_from(int()?).map_err(|_| invalid("shift"))?)
            }
            Question::GroundSchedule => {
                let jo = !s.entries.is_empty() && s.entries.iter().all(|e| {
                    e.jump.is_some() && e.throttle.is_none() && e.steer.is_none()
                        && e.handbrake.is_none() && e.boost.is_none()
                });
                let entries = s.entries.iter().map(|e| if jo {
                    Ok((e.tick, 0.0, 0.0, false, false, e.jump))
                } else {
                    Ok((e.tick, need(e.throttle, "throttle")?, need(e.steer, "steer")?,
                        need(e.handbrake, "handbrake")?, need(e.boost, "boost")?, e.jump))
                }).collect::<Result<_, Error>>()?;
                Choice::GroundSchedule(mk!(GroundChoice =>
                    schedule = mk!(GroundSchedule => end_tick = need(s.end_tick, "end tick")?;
                        entries = entries; shift = s.integer; jump_only = jo);
                    dodge = s.dodge.as_ref().map(plan)
                ))
            }
            Question::TicksOverride => Choice::TicksOverride(
                u64::try_from(int()?).map_err(|_| invalid("ticks"))?,
            ),
            Question::DodgeHandled => Choice::DodgeHandled,
            Question::ControlShift => Choice::ControlShift(int()?),
        };
        for ord in s.ordinal..=s.ordinal.saturating_add(s.repeat) {
            choices.insert((life, q, ord), (s.frame, ch.clone()));
        }
    }
    Ok((ticks, mk!(Recording => choices = choices; asked = BTreeMap::new())))
}
}

#[cfg(test)]
mod tests {
    use super::*;

    tblk! {
        #[test] fn dodge_start_hold_offset_roundtrips_through_resimulation_group() {
            let life = mk!(CarLife => actor = ActorId(7); created = FrameIndex(12));
            let wh = mk!(DodgePlan => activation_frame = 100; start_offset = 11; duration = 14;
                pitch = -0.75; yaw = 0.5; cancel = 0.25;
                first_update = Some((101, 2)); hold_offset = Some(6));
            let choices = BTreeMap::from([
                ((life, Question::DodgeStart, 0), (99, Choice::DodgeStart(wh))),
                ((life, Question::DodgeStart, 1),
                    (150, Choice::DodgeStart(mk!(DodgePlan => hold_offset = None; ..wh)))),
            ]);
            let g = to_group(None, &mk!(Recording => choices = choices; asked = BTreeMap::new()));
            let (_, r) = from_group(&g, 200, false).expect("valid group");
            assert_eq!(r.choices.len(), 2);
            assert!(matches!(&r.choices[&(life, Question::DodgeStart, 0)].1,
                Choice::DodgeStart(p) if p.hold_offset == Some(6)));
            assert!(matches!(&r.choices[&(life, Question::DodgeStart, 1)].1,
                Choice::DodgeStart(p) if p.hold_offset.is_none()));
        }
    }
}
