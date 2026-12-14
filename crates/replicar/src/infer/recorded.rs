//! Recording an inference's answers and replaying them without fitting (docs/v2-plan.md, §4.2).
//! Only non-empty answers (`Some` / `true`) are stored, keyed by `(car_life, question, ordinal)`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

use replicar_format::AirControlSource;
use rocketsim::CarControls;

use super::{
    AirSchedule, AirScheduleQuery, DodgePlan, FitQuery, GroundChoice, Inference, PressInFlight,
};
use crate::air::AirControls;
use crate::decode::{CarLife, NetworkCar};

/// The simulator's questions (the methods of `Inference`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Question {
    AirControls,
    FlipPitch,
    DodgeStart,
    AirSchedule,
    GroundSchedule,
    TicksOverride,
    DodgeHandled,
    ControlShift,
}

/// An answer that changes something.
#[derive(Debug, Clone, PartialEq)]
pub enum Choice {
    /// The controls and how they were found (`Lookahead` or `Persisted`).
    AirControls(AirControls, AirControlSource),
    FlipPitch(f32),
    DodgeStart(DodgePlan),
    /// The schedule and the flip-start shift it chose.
    AirSchedule(AirSchedule, i32),
    GroundSchedule(GroundChoice),
    TicksOverride(u64),
    DodgeHandled,
    ControlShift(i64),
}

/// Key of one answer: car life, question, and prior ask count for that car life.
pub type Key = (CarLife, Question, u32);

/// Recorded answers of a run, with the replay frame each was given in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recording {
    pub choices: BTreeMap<Key, (u32, Choice)>,
    /// How many questions were asked, by question.
    pub asked: BTreeMap<Question, usize>,
}

#[derive(Debug, Default)]
struct Counter(RefCell<HashMap<(CarLife, Question), u32>>);

impl Counter {
    fn next(&self, life: CarLife, q: Question) -> Key {
        let mut counts = self.0.borrow_mut();
        let c = counts.entry((life, q)).or_default();
        let key = (life, q, *c);
        *c += 1;
        key
    }
}

/// Answers with `inner` and records non-empty answers.
pub struct Recorder<'i> {
    inner: &'i mut dyn Inference,
    counter: Counter,
    frame: Cell<u32>,
    recording: RefCell<Recording>,
}

impl<'i> Recorder<'i> {
    pub fn new(inner: &'i mut dyn Inference) -> Self {
        Self {
            inner,
            counter: Counter::default(),
            frame: Cell::new(0),
            recording: RefCell::new(Recording::default()),
        }
    }

    #[must_use]
    pub fn into_recording(self) -> Recording {
        self.recording.into_inner()
    }

    fn save(&self, life: CarLife, q: Question, frame: Option<usize>, choice: Option<Choice>) {
        if let Some(f) = frame {
            self.frame.set(u32::try_from(f).unwrap_or(u32::MAX));
        }
        let key = self.counter.next(life, q);
        let mut rec = self.recording.borrow_mut();
        *rec.asked.entry(q).or_default() += 1;
        if let Some(c) = choice {
            rec.choices.insert(key, (self.frame.get(), c));
        }
    }

    fn rec<T>(
        &self,
        life: CarLife,
        f: Option<usize>,
        q: Question,
        ans: Option<T>,
        map: impl FnOnce(&T) -> Choice,
    ) -> Option<T> {
        let c = ans.as_ref().map(map);
        self.save(life, q, f, c);
        ans
    }
}

/// Answers from a recording.
pub struct RecordedInference<'r> {
    recording: &'r Recording,
    counter: Counter,
}

impl<'r> RecordedInference<'r> {
    #[must_use]
    pub fn new(recording: &'r Recording) -> Self {
        Self {
            recording,
            counter: Counter::default(),
        }
    }

    fn answer(&self, life: CarLife, q: Question) -> Option<&'r Choice> {
        self.recording
            .choices
            .get(&self.counter.next(life, q))
            .map(|(_, c)| c)
    }
}

macro_rules! infer_wrappers {
    ($($q:ident ($($mut_kw:tt)?) fn $m:ident ($($arg:ident : $ty:ty),*) -> $ret:ty { rec($life:expr, $fr:expr, $call:ident, $map:expr) | $pat:pat => $out:expr })*) => {
        impl Inference for Recorder<'_> {$(
            fn $m(&$($mut_kw)? self, $($arg: $ty),*) -> $ret {
                let ans = self.inner.$call($($arg),*);
                self.rec($life, $fr, Question::$q, ans, $map)
            }
        )*
            fn dodge_handled(&self, life: CarLife, i: usize) -> bool {
                let a = self.inner.dodge_handled(life, i);
                self.save(life, Question::DodgeHandled, Some(i), a.then_some(Choice::DodgeHandled));
                a
            }
        }
        impl Inference for RecordedInference<'_> {$(
            fn $m(&$($mut_kw)? self, $($arg: $ty),*) -> $ret {
                let ans = self.answer($life, Question::$q);
                let _ = ($($arg,)*);
                match ans { Some($pat) => Some($out), _ => None }
            }
        )*
            fn dodge_handled(&self, life: CarLife, _: usize) -> bool {
                matches!(self.answer(life, Question::DodgeHandled), Some(Choice::DodgeHandled))
            }
        }
    };
}

infer_wrappers! {
    AirControls(mut) fn air_controls(i: usize, c: &NetworkCar, ctl: &CarControls) -> Option<(AirControls, AirControlSource)> { rec(c.life, Some(i), air_controls, |&(a, s)| Choice::AirControls(a, s)) | Choice::AirControls(a, s) => (*a, *s) }
    FlipPitch(mut) fn flip_pitch(q: &FitQuery, air: bool, press: bool) -> Option<f32> { rec(q.car.life, Some(q.index), flip_pitch, |&p| Choice::FlipPitch(p)) | Choice::FlipPitch(p) => *p }
    DodgeStart(mut) fn dodge_start(q: &FitQuery) -> Option<DodgePlan> { rec(q.car.life, Some(q.index), dodge_start, |&p| Choice::DodgeStart(p)) | Choice::DodgeStart(p) => *p }
    AirSchedule(mut) fn air_schedule(q: &AirScheduleQuery, p: Option<PressInFlight>) -> Option<(AirSchedule, i32)> { rec(q.car.life, Some(q.index), air_schedule, |(s, sh)| Choice::AirSchedule(s.clone(), *sh)) | Choice::AirSchedule(s, sh) => (s.clone(), *sh) }
    GroundSchedule(mut) fn ground_schedule(q: &FitQuery, dp: bool) -> Option<GroundChoice> { rec(q.car.life, Some(q.index), ground_schedule, |g| Choice::GroundSchedule(g.clone())) | Choice::GroundSchedule(g) => g.clone() }
    TicksOverride() fn ticks_override(life: CarLife, i: usize) -> Option<u64> { rec(life, Some(i), ticks_override, |&t| Choice::TicksOverride(t)) | Choice::TicksOverride(t) => *t }
    ControlShift() fn control_shift(life: CarLife) -> Option<i64> { rec(life, None, control_shift, |&s| Choice::ControlShift(s)) | Choice::ControlShift(s) => *s }
}
