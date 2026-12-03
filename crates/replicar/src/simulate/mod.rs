//! Simulate: the match in RocketSim. Each update is applied at its update tick, RocketSim steps the ticks in
//! between, and the cars drive on the controls the network values and the counters say (docs/v2-plan.md,
//! section 4.2). The simulator contains no fitting.

mod air_boost;
mod car;
mod pads;
mod players;
mod reports;
mod updates;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use replicar_format::{AirControlSource, FrameIndex, GroundControlSource, PlayerIndex};
use rocketsim::{
    Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaState, CarControls, DemoMode, GameMode,
};

pub use players::SimPlayer;
pub(crate) use updates::{dodge_torque, network_controls};

use crate::decode::{ActorId, CarLife, GameState, NetworkCar, NetworkFrame, NetworkReplay};
use crate::infer::{AirSchedule, GroundSchedule, Inference};
use crate::update_ticks::UpdateTicks;
use crate::{Error, Meshes};
use air_boost::{AirBoostSchedule, AirThrottleSchedule};
use car::CarTrack;
use pads::Pads;
use players::Players;

/// Gaps between frames in play longer than this (10 s) are not simulated.
const MAX_GAP_TICKS: u64 = 1200;
/// A car whose fitted control shift (`Inference::control_shift`) is at least this many ticks in most of its life's
/// frames so far shows its controls ahead of their effect (a remote player whose inputs the server buffers): in
/// the air its boost, throttle and handbrake follow the shifted switches too.
pub(super) const LEAD_MIN_SHIFT: i64 = 6;

/// Offset within `[0, span]` at which a leading car's replicated boost drain snapshot from `frame_tick`
/// takes effect: `ReplicatedBoostAmount` lives on `CarComponent_Boost_TA` alongside `boost_active_raw`,
/// leading `RBState` by `shift`, and unlike discrete control edges (midpoint `- spacing / 2`) is an
/// instantaneous snapshot at `frame_tick - 2 + shift`.
fn boost_snapshot_offset(
    frame_tick: i64,
    shift: i64,
    interval_start: i64,
    span: u64,
) -> Option<u64> {
    if shift < LEAD_MIN_SHIFT {
        return None;
    }
    let offset = frame_tick - 2 + shift - interval_start;
    (offset <= span as i64).then_some(offset.max(0) as u64)
}

/// How long after the counter's press a leading car's double jump waits for an update to show it: its control
/// shift. The double-jump counter leads by about half as much as the jump counter (whose lead is the shift), so an
/// update usually shows the rise first and places the press (`plan_early_presses`); the wait is the latest it comes.
fn lead_double_jump_delay(shift: i64) -> u64 {
    shift.max(0) as u64
}

/// How the simulation runs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SimulationOptions {
    /// RocketSim's random seed.
    pub seed: u64,
    /// Give each player the hitbox of its car body, else Octane.
    pub loadout_hitboxes: bool,
    /// Let the simulated cars pick up boost pads. Off: the boost comes only from the replay, and the pads'
    /// cooldowns from its pad records.
    pub simulated_pad_pickups: bool,
    /// Let RocketSim demolish cars by its own rule. Off: the replay's demolitions are the only ones.
    pub simulated_demolitions: bool,
    /// Frames whose updates a masked evaluation hides; their demolitions and wreck holds are not applied.
    #[serde(skip)]
    pub withheld: Option<Vec<bool>>,
    /// Time an airborne car's boost switches by the velocity of its next update (`plan_air_boost`; offline: it
    /// reads the update the interval ends at).
    #[serde(default = "enabled")]
    pub air_boost_timing: bool,
}

fn enabled() -> bool {
    true
}

impl Default for SimulationOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            loadout_hitboxes: true,
            simulated_pad_pickups: false,
            simulated_demolitions: false,
            withheld: None,
            air_boost_timing: true,
        }
    }
}

/// Why a car is held demolished as a wreck.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldSource {
    /// A demolition report (a goal explosion, or a demolition of a car without an active player link).
    Observed,
    /// A sleeping update of a car whose player link is inactive.
    Inferred,
}

/// Where an applied update tick came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickSource {
    /// The body's own chain of updates.
    Chain,
    /// The median of the frame's chained cars.
    FrameMedian,
    /// Half the frame's window: the median of an unknown tick.
    Default,
    /// The dodge-start fit placed the first update after a dodge.
    DodgeFit,
}

/// The update tick an update was applied at: `ticks` before its frame's own tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedTick {
    /// `None` for the ball.
    pub car: Option<ActorId>,
    pub ticks: u64,
    pub source: TickSource,
}

/// One of RocketSim's events, with its sim tick.
#[derive(Debug, Clone, Copy)]
pub struct SimEvent {
    pub sim_tick: u64,
    pub event: ArenaEvent,
}

/// An input the inference chose for a car, on the replay timeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedInput {
    pub player: PlayerIndex,
    /// The replay tick the input takes effect.
    pub replay_tick: u64,
    pub kind: FittedKind,
}

/// What kind of input was chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FittedKind {
    /// Air controls solved tick by tick for `span_ticks` ticks.
    Air { span_ticks: u64 },
    /// A jump press.
    Jump,
    /// A dodge press with its direction and pitch cancel; `activation_frame` is the frame whose dodge counter
    /// turned odd.
    Dodge {
        pitch: f32,
        yaw: f32,
        cancel: f32,
        activation_frame: usize,
    },
}

/// A dodge to press: jump with the direction at `start_tick`, then the pitch cancel until `end_tick`; `base`
/// carries the air controls before the press (throttle, steer, boost and handbrake follow the car's switches).
#[derive(Debug, Clone, Copy)]
struct PendingDodge {
    player: PlayerIndex,
    /// The car life the dodge was planned for.
    life: CarLife,
    start_tick: u64,
    end_tick: u64,
    /// Optional sim tick through which a ground takeoff jump stays held before releasing for the press.
    hold_until: Option<u64>,
    pitch: f32,
    yaw: f32,
    cancel: f32,
    base: rocketsim::CarControls,
}

/// What an early press is: a jump from the ground, a double jump, or a dodge with its direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum EarlyKind {
    Jump,
    DoubleJump,
    Dodge { pitch: f32, yaw: f32 },
}

/// A press the frame's update already shows (its impulse is in the update), planned at the start of the
/// interval at a tick before that update, so that RocketSim applies it and the controls show it. `tick` is the
/// sim tick of the step the press is applied in; `update_tick` the sim tick the car's update lands at.
#[derive(Debug, Clone, Copy)]
pub(super) struct EarlyPress {
    pub(super) player: PlayerIndex,
    pub(super) life: CarLife,
    pub(super) kind: EarlyKind,
    tick: u64,
    update_tick: u64,
    /// RocketSim got the press (the car was in the state the press needs at its tick).
    pub(super) applied: bool,
}

/// A dodge the replay's counter shows while the simulated car is still on the ground (its takeoff not yet in the
/// updates, which can lag the counters by frames), a dodge or double jump pressed while a leading car's jump is
/// held for its release (`defer_held_press`), or a leading car's double jump its update does not show yet
/// (`lead_double_jump_delay`, from `from`): pressed at the first tick from `from` the car is airborne with the jump
/// released, unless the counter turns even or `until` passes first.
#[derive(Debug, Clone, Copy)]
pub(super) struct DeferredDodge {
    pub(super) player: PlayerIndex,
    pub(super) life: CarLife,
    pub(super) pitch: f32,
    pub(super) yaw: f32,
    /// Not pressed before this tick: nonzero only for a leading car's double jump (0: no wait).
    pub(super) from: u64,
    pub(super) until: u64,
}

/// A pickup the replay reports in a frame (new, with an instigator), as the simulation matched it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickupMatch {
    pub pad: ActorId,
    /// RocketSim's index of the pad, when the record could be matched to one.
    pub pad_index: Option<usize>,
    /// The player of the instigator car.
    pub player: Option<PlayerIndex>,
}

/// The simulated state of a body just before an update corrected it: what the simulation predicted.
#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    /// The car whose update it was; `None` for the ball.
    pub car: Option<ActorId>,
    pub phys: rocketsim::PhysState,
    /// Whether the simulated car was on the ground.
    pub is_on_ground: Option<bool>,
}

/// One stepped tick: the state at `sim_tick` (after the updates applied at it) with each car's `controls` set to the
/// controls the step after it applied, and what set them.
#[derive(Debug, Clone)]
pub struct TickRecord {
    pub sim_tick: u64,
    pub ball: rocketsim::BallState,
    /// Per player slot. A car held on its spawn pose is shown as not demolished.
    pub cars: Vec<rocketsim::CarState>,
    pub control_sources: Vec<ControlSources>,
}

/// The simulation at one replay frame.
#[derive(Debug, Clone)]
pub struct SimulatedFrame {
    pub index: FrameIndex,
    /// The replay tick (`replay_tick`), as an integer count.
    pub replay_tick: u64,
    /// The state at the frame time. A car held on its spawn pose is shown as not demolished.
    pub state: ArenaState,
    /// RocketSim's events of the interval that ends at this frame.
    pub events: Vec<SimEvent>,
    /// The ticks the frame's updates were applied at (simulated frames only).
    pub applied_ticks: Vec<AppliedTick>,
    /// Bodies (`None`: the ball) whose velocities a sleeping update zeroed.
    pub sleeping_velocity_zeroed: Vec<Option<ActorId>>,
    /// Cars found to be wrecks in this frame by inference.
    pub wrecks_inferred: Vec<ActorId>,
    /// Players held as wrecks in this frame, with the reason.
    pub wrecks_held: Vec<(PlayerIndex, HoldSource)>,
    /// Players whose car is shown on its spawn pose in this frame.
    pub spawning: Vec<PlayerIndex>,
    /// Every car actor of the frame with a player, and that player.
    pub car_players: Vec<(ActorId, PlayerIndex)>,
    /// The ball got an update in this frame.
    pub ball_updated: bool,
    /// Players whose current car got an update in this frame.
    pub updated_players: Vec<PlayerIndex>,
    /// Inputs the inference chose at this frame's updates.
    pub fitted: Vec<FittedInput>,
    /// The car life of each player's car in this frame (the frame's cars that resolved to a player, later
    /// ones winning), as the creation frame of the car actor.
    pub lives: Vec<(PlayerIndex, FrameIndex)>,
    /// The new pickups the replay reports in this frame.
    pub pickups: Vec<PickupMatch>,
    /// The simulated state of each body an update corrected in this frame, just before the correction (the
    /// ball once initialized; a car of a continuing life that is not demolished; simulated frames only).
    pub predictions: Vec<Prediction>,
    /// Per player slot: what set the controls the frame's state has.
    pub control_sources: Vec<ControlSources>,
    /// The ticks stepped in the frame's interval, in order. The first is the previous frame's own tick (the controls
    /// applied after a frame are known only once the next interval starts); this frame's own tick is the first of
    /// the next frame's. Empty when the frame was not simulated.
    pub ticks: Vec<TickRecord>,
}

/// What the simulation counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct SimDiagnostics {
    pub skipped_replay_ticks: u64,
    pub player_loadout_changes: usize,
    pub unlinked_car_frames: usize,
    pub default_hitbox_players: usize,
    pub active_car_demolition_corrections: usize,
    pub flip_resets_observed: usize,
    pub flip_resets_applied: usize,
    pub flip_resets_inferred: usize,
    pub kickoffs_from_release: usize,
    pub air_boost_switches: usize,
    pub air_throttle_switches: usize,
    pub jump_releases_timed: usize,
    pub air_presses_timed: usize,
    pub sleeping_car_updates: usize,
    pub cars_started_from_spawn_pose: usize,
    pub goal_explosion_demolitions: usize,
    pub wrecks_inferred: usize,
    pub wrecks_after_demolition: usize,
    pub wrecks_released: usize,
    pub sleeping_ball_updates: usize,
    pub shadowed_car_frames: usize,
    pub ball_tick_frames: usize,
    pub car_tick_frames: usize,
    pub dodge_activations: usize,
}

/// The players and what the simulation counted.
#[derive(Debug, Clone)]
pub struct Simulation {
    pub players: Vec<SimPlayer>,
    pub diagnostics: SimDiagnostics,
}

/// Holds per player.
#[derive(Default)]
struct Holds {
    /// Players whose car is held on its spawn pose, by the car life that holds it.
    spawning: BTreeMap<PlayerIndex, CarLife>,
    /// Players held as wrecks, by the car life the wreck belongs to.
    wrecks: BTreeMap<PlayerIndex, (CarLife, HoldSource)>,
    /// The replay tick until which an observed demolition keeps a player demolished.
    demolished_until: BTreeMap<PlayerIndex, u64>,
}

/// What a frame's car updates collect.
struct FrameContext {
    index: FrameIndex,
    replay_tick: u64,
    /// Ticks since the previous frame.
    gap: u64,
    simulated: bool,
    withheld: bool,
    in_play: bool,
    /// Players whose car was already updated in this frame.
    selected: BTreeSet<PlayerIndex>,
    sleeping_velocity_zeroed: Vec<Option<ActorId>>,
    wrecks_inferred: Vec<ActorId>,
    /// Inputs chosen at this frame's updates, with their sim tick.
    fitted: Vec<(PlayerIndex, u64, FittedKind)>,
    predictions: Vec<Prediction>,
}

/// What last set a car's controls: its pitch, yaw and roll, and its throttle, steer, handbrake and boost.
pub type ControlSources = (AirControlSource, GroundControlSource);

/// The control sources of player slot `slot`, growing the list as players appear.
fn sources(list: &mut Vec<ControlSources>, slot: usize) -> &mut ControlSources {
    if list.len() <= slot {
        list.resize(
            slot + 1,
            (AirControlSource::Unset, GroundControlSource::Network),
        );
    }
    &mut list[slot]
}

/// The car's jump counter was odd (a jump) or changed (a jump pressed and released between two frames) in one of
/// the last 10 frames up to `f`: a jump that may not have taken off yet. A counter re-sent with its even value (on
/// a curved wall, where the velocity has a share along the car's up axis) does not count, nor a jump after which
/// the double-jump or dodge counter changed while the simulated car was airborne since (`airborne`, the last frame
/// whose update found it so): that jump flew in the simulation, and the car has landed.
fn recent_jump(
    frames: &[NetworkFrame],
    f: usize,
    car: &NetworkCar,
    airborne: Option<usize>,
    max_ticks: f32,
) -> bool {
    let counters = |g: usize| {
        frames[g].cars.iter().find(|c| c.life == car.life).map(|c| {
            (
                c.inputs.jump_active_raw.as_ref().map(|v| v.value),
                c.inputs.double_jump_active_raw.as_ref().map(|v| v.value),
                c.inputs.dodge_active_raw.as_ref().map(|v| v.value),
            )
        })
    };
    let Some(now) = counters(f) else {
        return false;
    };
    let t_now = frames[f].time;
    let max_secs = max_ticks / 120.0;
    let mut g = f;
    while g >= 1 {
        if t_now - frames[g].time > max_secs && f - g > 10 {
            break;
        }
        if counters(g).is_some_and(|c| {
            // An absent counter is 0, as in the counter rule.
            let jump = c.0.unwrap_or(0);
            let changed = counters(g - 1).is_some_and(|before| before.0.unwrap_or(0) != jump);
            (jump % 2 == 1 || changed)
                && ((c.1, c.2) == (now.1, now.2) || airborne.is_none_or(|a| a < g))
        }) {
            return true;
        }
        g -= 1;
    }
    false
}

/// Whether `car`'s jump counter changes (or dodge counter rises) shortly after frame `f`, within
/// `max_ticks` ticks in active play: catches takeoffs whose body update arrives before `jump_active_raw`.
fn soon_jump(
    frames: &[NetworkFrame],
    withheld: Option<&[bool]>,
    f: usize,
    car: &NetworkCar,
    max_ticks: f32,
) -> bool {
    let base_jump = car.inputs.jump_active_raw.as_ref().map_or(0, |v| v.value);
    let base_dodge = car.inputs.dodge_active_raw.as_ref().map_or(0, |v| v.value);
    let t_now = frames[f].time;
    let max_secs = max_ticks / 120.0;
    for (g, frame) in frames.iter().enumerate().skip(f + 1) {
        if frame.time - t_now > max_secs {
            break;
        }
        if !frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == crate::decode::GameState::Active)
            || withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false))
        {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == car.life) else {
            break;
        };
        let jump = other.inputs.jump_active_raw.as_ref().map_or(0, |v| v.value);
        let dodge = other
            .inputs
            .dodge_active_raw
            .as_ref()
            .map_or(0, |v| v.value);
        if jump != base_jump || (dodge != base_dodge && dodge % 2 == 1) {
            return true;
        }
    }
    false
}

/// Whether `life` has another fresh velocity update within `max_ticks` ticks after `f`.
fn has_future_vel_update(
    frames: &[NetworkFrame],
    withheld: Option<&[bool]>,
    f: usize,
    life: CarLife,
    max_ticks: i64,
) -> bool {
    let t0 = f64::from(frames[f].time);
    for (g, frame) in frames.iter().enumerate().skip(f + 1) {
        if ((f64::from(frame.time) - t0) * 120.0).round() as i64 > max_ticks {
            break;
        }
        if !frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == crate::decode::GameState::Active)
            || withheld.is_some_and(|w| w.get(g).copied().unwrap_or(false))
        {
            break;
        }
        let Some(other) = frame.cars.iter().find(|c| c.life == life) else {
            break;
        };
        if other
            .body
            .linear_velocity
            .as_ref()
            .is_some_and(|v| v.frame.get() == g)
        {
            return true;
        }
    }
    false
}

/// A car's update at the end of a simulated interval, for `switch_by_simulation`.
struct UpdateTarget {
    /// Ticks from the interval's start to the update.
    update: u64,
    position: glam::Vec3A,
    velocity: glam::Vec3A,
    /// The car's network switches in the interval: (ticks after the start, the controls).
    switches: Vec<(u64, CarControls)>,
    /// The car shows its controls ahead of their effect (`leads`): in the air its switches set more, as in
    /// `advance_to`.
    leads: bool,
}

impl UpdateTarget {
    fn new(
        update: u64,
        position: glam::Vec3A,
        velocity: glam::Vec3A,
        car: &NetworkCar,
        switches: &[(u64, &NetworkCar)],
    ) -> Self {
        let switches = switches
            .iter()
            .filter(|(_, c)| c.life == car.life)
            .map(|&(at, c)| (at, updates::network_controls(c)))
            .collect();
        Self {
            update,
            position,
            velocity,
            switches,
            leads: false,
        }
    }
}

/// A shift-aligned replicated boost update for a leading car.
struct BoostUpdate {
    offset: u64,
    life: CarLife,
    frame: FrameIndex,
    amount: f32,
}

type IntervalPlan<'a> = (Vec<(u64, &'a NetworkCar)>, Vec<BoostUpdate>);
/// Unchained early kickoff velocity update `(frame, dt_from_f, window, speed)`.
type EarlyUnchained = (usize, i64, u64, f32);
/// Kickoff release estimate: `(release_ticks, per_car_speeds, per_car_early_unchained)`.
type KickoffRelease = (u64, Vec<Vec<f32>>, Vec<Vec<EarlyUnchained>>);

/// Finds the unique `before` in `0..=w` whose simulated kickoff speed at `release + dt - before` matches `speed`
/// within 10 UU/s and beats the runner-up by at least 5 UU/s.
fn best_kickoff_before(speeds: &[f32], release: u64, dt: i64, w: u64, speed: f32) -> Option<u32> {
    let mut best: Option<(u64, f32)> = None;
    let mut second = f32::INFINITY;
    for before in 0..=w {
        let since = release as i64 + dt - before as i64;
        if since < 1 || since as usize > speeds.len() {
            continue;
        }
        let err = (speeds[since as usize - 1] - speed).abs();
        match best {
            None => best = Some((before, err)),
            Some((_, best_err)) if err < best_err => {
                second = best_err;
                best = Some((before, err));
            }
            Some(_) if err < second => second = err,
            _ => {}
        }
    }
    let (best_before, best_err) = best?;
    (best_err <= 10.0 && (w == 0 || second >= best_err + 5.0)).then_some(best_before as u32)
}

/// The ticks of one frame's interval and the control switches and shifted boost updates due in it.
struct Interval<'a> {
    span: u64,
    remaining: u64,
    /// (ticks after the interval's start, the car whose network controls take effect), in time order.
    switches: Vec<(u64, &'a NetworkCar)>,
    next_switch: usize,
    /// Shift-aligned boost updates due in this interval, in time order.
    boost_updates: Vec<BoostUpdate>,
    next_boost: usize,
}

struct Simulator<'a, 'i> {
    network: &'a NetworkReplay,
    inference: &'i mut dyn Inference,
    ticks: Option<&'a UpdateTicks>,
    options: SimulationOptions,
    arena: Arena,
    players: Players,
    cars: HashMap<CarLife, CarTrack>,
    holds: Holds,
    /// The air schedules being flown.
    air_schedules: Vec<AirSchedule>,
    /// The ground schedules being driven, and the dodges to press.
    ground_schedules: Vec<(PlayerIndex, GroundSchedule)>,
    pending_dodges: Vec<PendingDodge>,
    /// The current interval's early presses (`EarlyPress`).
    pub(super) early_presses: Vec<EarlyPress>,
    /// The players whose flip reset was inferred since their last frame (`infer_flip_resets`).
    inferred_resets: BTreeSet<usize>,
    /// Slots whose car stood on the ball since its last frame: a flip reset RocketSim made (`note_ball_resets`).
    pub(super) ball_resets: BTreeSet<usize>,
    /// This frame is a kickoff released before the last countdown frame (`release_kickoff`): its car updates'
    /// bodies are not applied.
    pub(super) released_early: bool,
    /// Per-(car, frame) update tick overrides (`ticks_before`) for unchained kickoff updates: places early
    /// unchained moving updates at the exact tick after release matching their speed from rest.
    kickoff_car_ticks: HashMap<(CarLife, FrameIndex), u32>,
    /// The players pressing a double jump or a dodge in the coming step (`infer_flip_resets`).
    action_presses: BTreeSet<usize>,
    /// The current interval's boost switches in the air (`plan_air_boost`): sim tick, player slot, boost.
    air_boost: Vec<(u64, usize, bool)>,
    /// The current interval's throttle switches in the air (`plan_air_throttle`): sim tick, player slot, throttle.
    air_throttle: Vec<(u64, usize, f32)>,
    /// Span-based airborne boost and throttle schedules (`air_boost::plan_air_boost_and_throttle`).
    air_boost_schedules: Vec<AirBoostSchedule>,
    air_throttle_schedules: Vec<AirThrottleSchedule>,
    /// The current interval's jump releases (`plan_jump_release`): sim tick, player slot.
    jump_releases: Vec<(u64, usize)>,
    /// The held jumps of cars showing their controls ahead of their effect (`leads`), released at their tick:
    /// (tick, slot), across intervals.
    pub(super) lead_releases: Vec<(u64, usize)>,
    /// Dodges waiting for their car to leave the ground (`DeferredDodge`).
    pub(super) deferred_dodges: Vec<DeferredDodge>,
    /// The ticks stepped in the current frame's interval.
    stepped: Vec<TickRecord>,
    /// The interval's cars whose throttle and steer ramp across a change (by player slot), the replay tick of sim
    /// tick 0 (replay tick = sim tick + offset), and the frame.
    ramp_cars: Vec<(usize, &'a NetworkCar)>,
    /// Per car life: the frames whose control shift was at least `LEAD_MIN_SHIFT`, and all frames with a shift.
    lead_votes: HashMap<CarLife, (u32, u32)>,
    /// Per car life: latest `Inference::control_shift` cached in `frame()` (avoids extra inference queries).
    last_control_shift: HashMap<CarLife, i64>,
    ramp_offset: i64,
    ramp_frame: usize,
    /// Per player slot: what last set the car's pitch, yaw and roll, and its throttle, steer, handbrake and boost.
    control_sources: Vec<ControlSources>,
    pads: Pads,
    diagnostics: SimDiagnostics,
    first_time: f32,
    previous_tick: u64,
    previous_in_play: bool,
    ball_initialized: bool,
}

/// Simulates the replay, calling `on_frame` with every frame in order. `ticks` places each update at its
/// update tick; without it every update is applied at its frame's own tick. `inference` answers what the
/// replay does not say.
pub fn simulate(
    network: &NetworkReplay,
    ticks: Option<&UpdateTicks>,
    inference: &mut dyn Inference,
    _meshes: &Meshes,
    options: SimulationOptions,
    mut on_frame: impl FnMut(SimulatedFrame),
) -> Result<Simulation, Error> {
    if network.header.game_type != "TAGame.Replay_Soccar_TA" {
        return Err(Error::UnsupportedMode(network.header.game_type.clone()));
    }
    let mut config = ArenaConfig::new(GameMode::Soccar);
    config.mem_weight_mode = ArenaMemWeightMode::Balanced;
    config.rng_seed = Some(options.seed);
    if !options.simulated_demolitions {
        // The replay reports every demolition; RocketSim's own rule reproduced 83% of them and invented as many
        // (RESULTS.md, "Correction: RocketSim does report demolitions").
        config.mutators.demo_mode = DemoMode::Disabled;
    }
    let arena = Arena::new_with_config(config);
    let pads = Pads::new(&arena, &network.frames);
    let players = if options.loadout_hitboxes {
        Players::with_poses(crate::hitbox::flat_floor_poses(
            network,
            crate::update_ticks::Withheld(options.withheld.as_deref()),
        ))
    } else {
        Players::default()
    };
    let mut simulator = Simulator {
        network,
        inference,
        ticks,
        options,
        arena,
        players,
        cars: HashMap::new(),
        holds: Holds::default(),
        air_schedules: Vec::new(),
        ground_schedules: Vec::new(),
        pending_dodges: Vec::new(),
        early_presses: Vec::new(),
        inferred_resets: BTreeSet::new(),
        ball_resets: BTreeSet::new(),
        released_early: false,
        kickoff_car_ticks: HashMap::new(),
        action_presses: BTreeSet::new(),
        air_boost: Vec::new(),
        air_throttle: Vec::new(),
        air_boost_schedules: Vec::new(),
        air_throttle_schedules: Vec::new(),
        jump_releases: Vec::new(),
        lead_releases: Vec::new(),
        deferred_dodges: Vec::new(),
        stepped: Vec::new(),
        ramp_cars: Vec::new(),
        lead_votes: HashMap::new(),
        last_control_shift: HashMap::new(),
        ramp_offset: 0,
        ramp_frame: 0,
        control_sources: Vec::new(),
        pads,
        diagnostics: SimDiagnostics::default(),
        first_time: network.frames.first().map_or(0.0, |frame| frame.time),
        previous_tick: 0,
        previous_in_play: false,
        ball_initialized: false,
    };
    for frame in &network.frames {
        on_frame(simulator.frame(frame)?);
    }
    Ok(Simulation {
        players: simulator.players.players,
        diagnostics: simulator.diagnostics,
    })
}

impl<'a> Simulator<'a, '_> {
    fn frame(&mut self, frame: &'a NetworkFrame) -> Result<SimulatedFrame, Error> {
        let f = frame.index.get();
        if !frame.time.is_finite() || frame.time < self.first_time {
            return Err(Error::InvalidTime {
                frame: frame.index,
                time: frame.time,
            });
        }
        let replay_tick = (((f64::from(frame.time) - f64::from(self.first_time)) * 120.0).round()
            as u64)
            .max(self.previous_tick);
        let mut gap = replay_tick - self.previous_tick;
        let state = frame.game_state.as_ref().map(|s| &s.value);
        let active = state == Some(&GameState::Active);
        // The frame that reports a goal ends the play before it: the ball crossed the line in its interval, so the
        // interval is simulated like any other (it is the last of its play segment); play stops after it.
        let goal_frame =
            !active && self.previous_in_play && state == Some(&GameState::PostGoalScored);
        let in_play = active || goal_frame;
        // The first frame of play after the countdown: its interval runs from the cars' release.
        let kickoff = active
            && !self.previous_in_play
            && gap > 0
            && gap <= MAX_GAP_TICKS
            && f > 0
            && self.network.frames[f - 1]
                .game_state
                .as_ref()
                .is_some_and(|s| s.value == GameState::Countdown);
        let mut simulated = in_play && self.previous_in_play && gap > 0 && gap <= MAX_GAP_TICKS;
        self.previous_tick = replay_tick;
        self.previous_in_play = active;
        let current = frame.current_cars();
        self.diagnostics.shadowed_car_frames +=
            frame.cars.iter().filter(|car| car.player.is_some()).count() - current.len();
        let frame_cars: Vec<&NetworkCar> = current
            .into_iter()
            .chain(frame.cars.iter().filter(|car| car.player.is_none()))
            .collect();
        let withheld = self
            .options
            .withheld
            .as_ref()
            .is_some_and(|w| w.get(f).copied().unwrap_or(false));
        // A kickoff is simulated from the release: the cars at rest on their spawns with the inputs they hold, so
        // that the segment's first tick is the spawn and the action taken there (`release_kickoff`).
        let from_release = kickoff && !withheld;
        if from_release {
            let release = self.release_kickoff(&frame_cars, f, gap);
            self.diagnostics.skipped_replay_ticks += gap - release;
            self.diagnostics.kickoffs_from_release += 1;
            gap = release;
            simulated = true;
        }
        if !simulated {
            self.diagnostics.skipped_replay_ticks += gap;
        }
        if let (Some(ticks), true) = (self.ticks, simulated) {
            self.diagnostics.ball_tick_frames += usize::from(ticks.ball[f].is_some());
            self.diagnostics.car_tick_frames += usize::from(ticks.car_median[f].is_some());
        }
        let mut ctx = FrameContext {
            index: frame.index,
            replay_tick,
            gap,
            simulated,
            withheld,
            in_play,
            selected: BTreeSet::new(),
            sleeping_velocity_zeroed: Vec::new(),
            wrecks_inferred: Vec::new(),
            fitted: Vec::new(),
            predictions: Vec::new(),
        };
        let ball_ticks = self.ball_ticks(f, simulated, gap);
        let applied_ticks = self.applied_ticks(frame, &frame_cars, simulated, gap);
        let mut phases: Vec<u64> = std::iter::once(ball_ticks)
            .chain(
                frame_cars
                    .iter()
                    .map(|car| self.car_ticks(car, f, simulated, gap)),
            )
            .collect();
        phases.sort_unstable_by(|a, b| b.cmp(a));
        phases.dedup();
        let span = if simulated { gap } else { 0 };
        let (switches, boost_updates) = if from_release {
            // The inputs this frame reports are those held at the release.
            (frame_cars.iter().map(|&car| (0, car)).collect(), Vec::new())
        } else {
            self.switches(&frame_cars, f, replay_tick, span, gap, withheld)
        };
        let mut interval = Interval {
            span,
            remaining: span,
            switches,
            next_switch: 0,
            boost_updates,
            next_boost: 0,
        };
        for &car in &frame_cars {
            if let Some(shift) = self.inference.control_shift(car.life) {
                let votes = self.lead_votes.entry(car.life).or_default();
                votes.0 += u32::from(shift >= LEAD_MIN_SHIFT);
                votes.1 += 1;
                self.last_control_shift.insert(car.life, shift);
            } else {
                self.last_control_shift.remove(&car.life);
            }
        }
        self.ramp_cars.clear();
        if simulated && !withheld && !from_release && self.ticks.is_some() {
            self.ramp_frame = f;
            self.ramp_offset = replay_tick as i64 - (self.arena.tick_count() + span) as i64;
            for &car in &frame_cars {
                if let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor)
                    && created == car.life.created
                {
                    self.ramp_cars.push((player.get(), car));
                }
            }
        }
        self.early_presses.clear();
        self.air_boost.clear();
        self.air_throttle.clear();
        self.jump_releases.clear();
        if simulated && !withheld && self.ticks.is_some() {
            self.plan_early_presses(&frame_cars, f, span, gap, &interval.switches);
            self.plan_lead_releases(&frame_cars, f, gap);
            if self.options.air_boost_timing {
                self.plan_air_boost(&frame_cars, f, span, gap, &interval.switches);
                self.plan_air_throttle(&frame_cars, f, span, gap);
                self.plan_jump_release(&frame_cars, f, span, gap, &interval.switches);
            }
        }
        let mut events = Vec::new();
        if !self.options.simulated_pad_pickups {
            // Held on cooldown from the first tick: the arena carries the true cooldowns written back at the end
            // of the last frame, and the ticks before the last phase would let a car pick up a pad the replay
            // has not reported.
            Pads::hold(&mut self.arena);
        }
        for ticks_before in phases {
            let target = span - ticks_before.min(interval.remaining);
            self.advance_to(&mut interval, target, &mut events);
            if ball_ticks == ticks_before
                && let Some(body) = &frame.ball
            {
                self.update_ball(&mut ctx, body);
            }
            for car in frame_cars.iter().copied() {
                if self.car_ticks(car, f, simulated, gap) == ticks_before {
                    self.update_car(&mut ctx, car);
                }
            }
        }
        self.advance_to(&mut interval, span, &mut events);
        self.released_early = false;
        if !self.options.simulated_pad_pickups {
            self.pads.recharge(gap as f32 / 120.0);
        }
        if simulated && !withheld {
            self.apply_demolitions(frame, &frame_cars, replay_tick);
            self.apply_flip_resets(frame, &frame_cars);
        }
        self.pads
            .apply(&mut self.arena, frame, &self.network.frames, &self.players);
        if !self.options.simulated_pad_pickups {
            self.pads.write(&mut self.arena);
            // The pads are held on cooldown: a pickup the simulation still reports would count one twice.
            events.retain(|e| !matches!(e.event, ArenaEvent::CarPickupBoost(_)));
        }
        Ok(self.output(frame, ctx, replay_tick, events, applied_ticks))
    }

    /// Puts every car of a kickoff at rest on its spawn (the pose of its countdown updates, at RocketSim's rest
    /// height) with the inputs it holds at the release, those this first frame of play reports (the boost and jump
    /// counters only turn on at the release; a held jump is left to the presses), and returns the release's ticks
    /// before this frame: the one at which RocketSim, from rest with those inputs, best reproduces the speeds of
    /// the cars' first updates where the interval places them (all cars are released together); half the frame
    /// gap when no car moves. Within 1..=`gap`, after the last countdown frame.
    fn release_kickoff(&mut self, cars: &[&'a NetworkCar], f: usize, gap: u64) -> u64 {
        let mut released = Vec::new();
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            let slot = player.get();
            let mut state = *self.arena.get_car_state(slot);
            if created != car.life.created || state.is_demoed {
                continue;
            }
            state.phys.vel = glam::Vec3A::ZERO;
            state.phys.ang_vel = glam::Vec3A::ZERO;
            let rest = rocketsim::consts::car::spawn::REST_Z;
            if (state.phys.pos.z - rest).abs() < 5.0 {
                state.phys.pos.z = rest;
            }
            state.controls = updates::network_controls(car);
            state.controls.jump = false;
            self.arena.seed_car_state(slot, state);
            self.arena.refresh_car_contacts(slot);
            released.push((slot, car));
        }
        if std::env::var_os("REPLICAR_NO_EARLY_RELEASE").is_none()
            && let Some((release, speeds, early_unchained)) =
                self.release_by_first_updates(&released, f, gap)
        {
            if let Some(ticks) = self.ticks {
                // Place unchained early kickoff updates (`g > f`, below chain speed) at the exact tick
                // matching their speed from rest instead of `window / 2`.
                for (i, &(_, car)) in released.iter().enumerate() {
                    let car_speeds = &speeds[i];
                    for &(g, dt, w, speed) in &early_unchained[i] {
                        let at = FrameIndex(g as u32);
                        if ticks.cars.contains_key(&(car.life, at)) {
                            continue;
                        }
                        if let Some(best_before) =
                            best_kickoff_before(car_speeds, release, dt, w, speed)
                        {
                            self.kickoff_car_ticks.insert((car.life, at), best_before);
                        }
                    }
                }
            }
            if release <= gap {
                // Place any unchained moving update in frame `f` at the exact tick after release matching its
                // speed from rest, instead of blindly at `release / 2` (which teleports cars backwards).
                if let Some(ticks) = self.ticks {
                    let at = FrameIndex(f as u32);
                    for (i, &(_, car)) in released.iter().enumerate() {
                        if ticks.cars.contains_key(&(car.life, at)) {
                            continue;
                        }
                        let Some(velocity) =
                            car.body.linear_velocity.as_ref().filter(|v| v.frame == at)
                        else {
                            continue;
                        };
                        let speed = glam::Vec3A::from(velocity.value).length();
                        if speed < 5.0 {
                            continue;
                        }
                        let max_k = (release as usize).min(speeds[i].len());
                        if let Some((k_obs, err)) = (1..=max_k)
                            .map(|k| (k, (speeds[i][k - 1] - speed).abs()))
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            && err <= 20.0
                        {
                            self.kickoff_car_ticks
                                .insert((car.life, at), (release - k_obs as u64) as u32);
                        }
                    }
                }
                return release;
            }
            // Released before the last countdown frame (the game state reaches the replay after the cars move):
            // the cars start this interval as far into their run as the release lies before it.
            let mut ahead = self.arena.clone();
            for _ in 0..release - gap {
                ahead.step_tick();
            }
            for &(slot, _) in &released {
                let state = *ahead.get_car_state(slot);
                self.arena.edit_car_state(slot, |s| *s = state);
                self.arena.refresh_car_contacts(slot);
            }
            // This frame's car updates lie before the interval: the run from rest already holds them.
            self.released_early = true;
            return gap;
        }
        let mut probe = self.arena.clone();
        let mut speeds = vec![Vec::with_capacity(gap as usize); released.len()];
        for _ in 0..gap {
            probe.step_tick();
            for (i, &(slot, _)) in released.iter().enumerate() {
                speeds[i].push(probe.get_car_state(slot).phys.vel.length());
            }
        }
        let frame = FrameIndex(f as u32);
        let moving: Vec<(&NetworkCar, &Vec<f32>, f32)> = released
            .iter()
            .zip(&speeds)
            .filter_map(|(&(_, car), speeds)| {
                let velocity = car
                    .body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame)?;
                let speed = glam::Vec3A::from(velocity.value).length();
                (speed >= 5.0).then_some((car, speeds, speed))
            })
            .collect();
        if moving.is_empty() {
            return (gap / 2).clamp(1, gap);
        }
        // Each candidate release with the update ticks the interval would then use (a car without its own takes
        // half the interval), so that the chosen one reproduces the speeds where the updates land.
        (1..=gap)
            .min_by(|&a, &b| {
                let cost = |release: u64| -> f32 {
                    moving
                        .iter()
                        .map(|&(car, speeds, speed)| {
                            let since = release - self.car_ticks(car, f, true, release);
                            let simulated = if since == 0 {
                                0.0
                            } else {
                                speeds[since as usize - 1]
                            };
                            (simulated - speed).abs()
                        })
                        .sum()
                };
                cost(a).total_cmp(&cost(b))
            })
            .unwrap_or(1)
    }

    /// The kickoff release's ticks before frame `f` from each released car's early updates, preferring chained
    /// updates (`ticks.cars`) over unchained first updates whose `window / 2` fallback can drift by 1-3 ticks:
    /// the release at which RocketSim, from rest with the inputs held at the release and subsequent network
    /// control changes (steering drag, boost latch), best reproduces the speeds of those updates at their ticks.
    /// Up to `EARLY_RELEASE` ticks before the last countdown frame. `None` without update ticks, when no car
    /// moves, or when no release reproduces the speeds to about a tick of acceleration.
    fn release_by_first_updates(
        &self,
        released: &[(usize, &'a NetworkCar)],
        f: usize,
        gap: u64,
    ) -> Option<KickoffRelease> {
        const EARLY_RELEASE: u64 = 12;
        const LOOKAHEAD: usize = 8;
        const MAX_LOOKAHEAD_TICKS: i64 = 40;
        const TOLERANCE: f32 = 25.0;
        const CHAINED_MIN_SPEED: f32 = 150.0;
        const CHAINED_MAX_SPEED: f32 = 1100.0;
        let ticks = self.ticks?;
        let frames = &self.network.frames;
        let withheld = |g: usize| {
            self.options
                .withheld
                .as_ref()
                .is_some_and(|w| w.get(g).copied().unwrap_or(false))
        };
        let tick = |g: usize| {
            ((f64::from(frames[g].time) - f64::from(self.first_time)) * 120.0).round() as i64
        };
        let counters = |c: &NetworkCar| {
            [
                c.inputs.jump_active_raw.as_ref().map(|v| v.value),
                c.inputs.double_jump_active_raw.as_ref().map(|v| v.value),
                c.inputs.dodge_active_raw.as_ref().map(|v| v.value),
                c.inputs.flip_car_active_raw.as_ref().map(|v| v.value),
            ]
        };
        let ctl_differs = |a: CarControls, b: CarControls| {
            (a.throttle - b.throttle).abs() > 0.02
                || (a.steer - b.steer).abs() > 0.02
                || a.boost != b.boost
                || a.handbrake != b.handbrake
        };
        // Prefer chained updates (whose server tick is exact rather than `window / 2`) before any jump/dodge or
        // post-release boost/throttle start, simulating subsequent steer/boost-latch changes faithfully.
        let mut chained_straight: Vec<Option<(i64, f32)>> = vec![None; released.len()];
        let mut chained_any: Vec<Option<(i64, f32)>> = vec![None; released.len()];
        let mut fast_any: Vec<Option<(i64, f32)>> = vec![None; released.len()];
        let mut ctl_events: Vec<Vec<(i64, CarControls)>> = vec![Vec::new(); released.len()];
        let mut early_unchained: Vec<Vec<(usize, i64, u64, f32)>> =
            vec![Vec::new(); released.len()];
        for (i, &(_, car)) in released.iter().enumerate() {
            let mut base_ctl = updates::network_controls(car);
            base_ctl.jump = false;
            let mut prev_ctl = base_ctl;
            let base_cnt = counters(car);
            let shift = self.inference.control_shift(car.life).unwrap_or(0);
            let mut steered = base_ctl.steer.abs() > 0.35;
            let mut boost_changed = false;
            for g in (f + 1)..frames.len() {
                let dt = tick(g) - tick(f);
                if dt > MAX_LOOKAHEAD_TICKS
                    || withheld(g)
                    || frames[g]
                        .game_state
                        .as_ref()
                        .is_none_or(|s| s.value != GameState::Active)
                {
                    break;
                }
                let Some(other) = frames[g].cars.iter().find(|c| c.life == car.life) else {
                    break;
                };
                if counters(other) != base_cnt {
                    break;
                }
                let mut ctl = updates::network_controls(other);
                ctl.jump = false;
                // A boost or throttle turn-on after frame `f` has frame-width timing uncertainty (or may reflect
                // a 1-frame-late kickoff boost counter); boost-off while latched (`base_ctl.boost == true`) is
                // simulated cleanly by RocketSim's boost latch.
                if (!base_ctl.boost && ctl.boost)
                    || (base_ctl.throttle < 0.5 && ctl.throttle >= 0.5)
                {
                    break;
                }
                let window = tick(g) - tick(g - 1);
                if ctl_differs(ctl, prev_ctl) {
                    let dt_switch = (dt - 2 - window / 2 + shift).max(0);
                    if let Some(last) = ctl_events[i].last_mut()
                        && last.0 == dt_switch
                    {
                        last.1 = ctl;
                    } else if ctl_events[i].last().is_none_or(|last| dt_switch > last.0) {
                        ctl_events[i].push((dt_switch, ctl));
                    }
                    prev_ctl = ctl;
                }
                boost_changed |= ctl.boost != base_ctl.boost;
                let was_steered = steered;
                steered |= ctl.steer.abs() > 0.35;
                let at = FrameIndex(g as u32);
                let Some(velocity) = other
                    .body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == at)
                else {
                    continue;
                };
                let speed = glam::Vec3A::from(velocity.value).length();
                if speed > CHAINED_MAX_SPEED {
                    break;
                }
                let chained_before = ticks.cars.get(&(car.life, at)).copied();
                if chained_before.is_none() && speed >= 30.0 {
                    early_unchained[i].push((g, dt, window.max(0) as u64, speed));
                }
                if speed < CHAINED_MIN_SPEED {
                    continue;
                }
                let before = chained_before
                    .or(ticks.car_median[g])
                    .map_or(window / 2, i64::from)
                    .min(window.max(0));
                let entry = (dt - before, speed);
                if fast_any[i].is_none() {
                    fast_any[i] = Some(entry);
                }
                if chained_before.is_some() {
                    if chained_any[i].is_none() {
                        chained_any[i] = Some(entry);
                    }
                    if !was_steered && !boost_changed && chained_straight[i].is_none() {
                        chained_straight[i] = Some(entry);
                    }
                    break;
                }
            }
        }
        // Fallback: each car's first update from frame `from` on (original behavior).
        let firsts_from = |from: usize| -> Vec<Option<(i64, f32)>> {
            released
                .iter()
                .map(|&(_, car)| {
                    for g in from..(f + LOOKAHEAD).min(frames.len()) {
                        if withheld(g)
                            || frames[g]
                                .game_state
                                .as_ref()
                                .is_none_or(|s| s.value != GameState::Active)
                        {
                            return None;
                        }
                        let other = frames[g].cars.iter().find(|c| c.life == car.life)?;
                        let at = FrameIndex(g as u32);
                        let Some(velocity) = other
                            .body
                            .linear_velocity
                            .as_ref()
                            .filter(|v| v.frame == at)
                        else {
                            continue;
                        };
                        let window = if g == f {
                            gap as i64
                        } else {
                            tick(g) - tick(g - 1)
                        };
                        let before = ticks
                            .cars
                            .get(&(car.life, at))
                            .copied()
                            .or(ticks.car_median[g])
                            .map_or(window / 2, i64::from)
                            .min(window.max(0));
                        let speed = glam::Vec3A::from(velocity.value).length();
                        return (speed >= 5.0).then_some((tick(g) - tick(f) - before, speed));
                    }
                    None
                })
                .collect()
        };
        let fallback_next = firsts_from(f + 1);
        let fallback_here = if fallback_next.iter().flatten().count() == 0 {
            firsts_from(f)
        } else {
            Vec::new()
        };
        let candidates: [&[Option<(i64, f32)>]; 5] = [
            &chained_straight,
            &chained_any,
            &fast_any,
            &fallback_next,
            &fallback_here,
        ];
        if candidates.iter().all(|c| c.iter().flatten().count() == 0) {
            return None;
        }
        let max_target_dt = candidates
            .iter()
            .flat_map(|c| c.iter().flatten().map(|u| u.0))
            .chain(early_unchained.iter().flatten().map(|u| u.1))
            .max()
            .unwrap_or(0)
            .max(0) as u64;
        let max_release = gap + EARLY_RELEASE;
        let any_ctl_change = ctl_events.iter().any(|ev| !ev.is_empty());
        if !any_ctl_change {
            let horizon = (max_release + max_target_dt).min(240) as usize;
            let mut probe = self.arena.clone();
            let mut speeds = vec![Vec::with_capacity(horizon); released.len()];
            for _ in 0..horizon {
                probe.step_tick();
                for (i, &(slot, _)) in released.iter().enumerate() {
                    speeds[i].push(probe.get_car_state(slot).phys.vel.length());
                }
            }
            for targets in candidates {
                let used = targets.iter().flatten().count();
                if used == 0 {
                    continue;
                }
                let cost = |release: u64| -> f32 {
                    targets
                        .iter()
                        .zip(&speeds)
                        .filter_map(|(first, speeds)| {
                            let (after, speed) = (*first)?;
                            let since = release as i64 + after;
                            let simulated = if since <= 0 {
                                0.0
                            } else {
                                speeds[(since as usize - 1).min(speeds.len() - 1)]
                            };
                            Some((simulated - speed).abs())
                        })
                        .sum()
                };
                if let Some(release) =
                    (1..=max_release).min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                    && cost(release) / used as f32 <= TOLERANCE
                {
                    return Some((release, speeds, early_unchained));
                }
            }
            return None;
        }
        // Control-aware path: step a shared prefix for `release = 1..=max_release`, then fork to apply
        // `frames[g]` controls over `dt = 0..max_target_dt`.
        let after_steps = max_target_dt.min(MAX_LOOKAHEAD_TICKS as u64) as usize;
        let mut base_probe = self.arena.clone();
        let mut prefix_speeds = vec![Vec::with_capacity(max_release as usize); released.len()];
        let mut all_speeds: Vec<Vec<Vec<f32>>> = Vec::with_capacity(max_release as usize);
        for release in 1..=max_release {
            base_probe.step_tick();
            for (i, &(slot, _)) in released.iter().enumerate() {
                prefix_speeds[i].push(base_probe.get_car_state(slot).phys.vel.length());
            }
            let mut p_probe = base_probe.clone();
            let mut ev_idx = vec![0usize; released.len()];
            let mut r_speeds: Vec<Vec<f32>> = prefix_speeds
                .iter()
                .map(|p| {
                    let mut v = Vec::with_capacity(release as usize + after_steps);
                    v.extend_from_slice(p);
                    v
                })
                .collect();
            for dt in 0..after_steps {
                for (i, &(slot, _)) in released.iter().enumerate() {
                    while ev_idx[i] < ctl_events[i].len() && ctl_events[i][ev_idx[i]].0 <= dt as i64
                    {
                        p_probe.set_car_controls(slot, ctl_events[i][ev_idx[i]].1);
                        ev_idx[i] += 1;
                    }
                }
                p_probe.step_tick();
                for (i, &(slot, _)) in released.iter().enumerate() {
                    r_speeds[i].push(p_probe.get_car_state(slot).phys.vel.length());
                }
            }
            all_speeds.push(r_speeds);
        }
        for targets in candidates {
            let used = targets.iter().flatten().count();
            if used == 0 {
                continue;
            }
            let cost = |release: u64| -> f32 {
                let speeds = &all_speeds[release as usize - 1];
                targets
                    .iter()
                    .zip(speeds)
                    .filter_map(|(first, speeds)| {
                        let (after, speed) = (*first)?;
                        let since = release as i64 + after;
                        let simulated = if since <= 0 {
                            0.0
                        } else {
                            speeds[(since as usize - 1).min(speeds.len() - 1)]
                        };
                        Some((simulated - speed).abs())
                    })
                    .sum()
            };
            if let Some(release) = (1..=max_release).min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                && cost(release) / used as f32 <= TOLERANCE
            {
                let speeds = all_speeds.swap_remove(release as usize - 1);
                return Some((release, speeds, early_unchained));
            }
        }
        None
    }

    /// The ball's update ticks before its frame: its chain's, else half the window.
    fn ball_ticks(&self, f: usize, simulated: bool, gap: u64) -> u64 {
        match (self.ticks, simulated) {
            (Some(ticks), true) => ticks.ball[f].map_or(gap / 2, u64::from).min(gap),
            _ => 0,
        }
    }

    /// A car update's ticks before its frame: a fit's, else an unchained kickoff speed match, else its own chain's,
    /// else the frame's median car, else half the window.
    fn car_ticks(&self, car: &NetworkCar, f: usize, simulated: bool, gap: u64) -> u64 {
        match (self.ticks, simulated) {
            (Some(ticks), true) => self
                .inference
                .ticks_override(car.life, f)
                .or_else(|| {
                    self.kickoff_car_ticks
                        .get(&(car.life, FrameIndex(f as u32)))
                        .copied()
                        .or_else(|| ticks.cars.get(&(car.life, FrameIndex(f as u32))).copied())
                        .or(ticks.car_median[f])
                        .map(u64::from)
                })
                .unwrap_or(gap / 2)
                .min(gap),
            _ => 0,
        }
    }

    fn applied_ticks(
        &self,
        frame: &NetworkFrame,
        cars: &[&NetworkCar],
        simulated: bool,
        gap: u64,
    ) -> Vec<AppliedTick> {
        let (Some(ticks), true) = (self.ticks, simulated) else {
            return Vec::new();
        };
        let f = frame.index.get();
        let mut applied = Vec::new();
        if frame
            .ball
            .as_ref()
            .and_then(|b| b.position.as_ref())
            .is_some_and(|p| p.frame == frame.index)
        {
            applied.push(AppliedTick {
                car: None,
                ticks: self.ball_ticks(f, simulated, gap),
                source: if ticks.ball[f].is_some() {
                    TickSource::Chain
                } else {
                    TickSource::Default
                },
            });
        }
        for car in cars {
            if !car
                .body
                .position
                .as_ref()
                .is_some_and(|p| p.frame == frame.index)
            {
                continue;
            }
            let source = if self.inference.ticks_override(car.life, f).is_some() {
                TickSource::DodgeFit
            } else if ticks.cars.contains_key(&(car.life, frame.index)) {
                TickSource::Chain
            } else if ticks.car_median[f].is_some() {
                TickSource::FrameMedian
            } else {
                TickSource::Default
            };
            applied.push(AppliedTick {
                car: Some(car.life.actor),
                ticks: self.car_ticks(car, f, simulated, gap),
                source,
            });
        }
        applied
    }

    /// When each car's network controls take effect inside the interval: controls first seen at this frame
    /// act from `gap / 2 - 2` ticks in (a change takes about as long to be seen as a frame lasts). A car with a
    /// fitted control shift has the controls of the frames around this one, each moved by the shift from that
    /// rule: the latest in effect at the interval's start applies from its start, the later ones when due.
    fn switches(
        &self,
        cars: &[&'a NetworkCar],
        f: usize,
        replay_tick: u64,
        span: u64,
        gap: u64,
        withheld: bool,
    ) -> IntervalPlan<'a> {
        if self.ticks.is_none() || span == 0 || withheld {
            return (Vec::new(), Vec::new());
        }
        let frames = &self.network.frames;
        let first_time = f64::from(self.first_time);
        let tick_of = |x: usize| ((f64::from(frames[x].time) - first_time) * 120.0).round() as i64;
        let interval_start = replay_tick as i64 - gap as i64;
        let mut switches: Vec<(u64, &'a NetworkCar)> = Vec::new();
        let mut boost_updates: Vec<BoostUpdate> = Vec::new();
        for &car in cars {
            let Some(shift) = self.inference.control_shift(car.life) else {
                switches.push(((gap / 2).saturating_sub(2).min(span), car));
                continue;
            };
            let mut in_effect: Option<&'a NetworkCar> = None;
            let mut later: Vec<(u64, &'a NetworkCar)> = Vec::new();
            // Tick-based lookback/lookahead handles both 120fps replays and large shifts cleanly.
            let want_lo = interval_start - shift.max(0) - 16;
            let want_hi = interval_start + span as i64 - shift.min(0) + 16;
            let mut g_lo = f;
            while g_lo > 0 && tick_of(g_lo) > want_lo {
                g_lo -= 1;
            }
            let mut g_hi = f;
            while g_hi + 1 < frames.len() && tick_of(g_hi) < want_hi {
                g_hi += 1;
            }
            let last_bf = self.cars.get(&car.life).and_then(|t| t.last_boost_frame);
            for g in g_lo..=g_hi {
                if self
                    .options
                    .withheld
                    .as_ref()
                    .is_some_and(|w| w.get(g).copied().unwrap_or(false))
                {
                    continue;
                }
                let Some(other) = frames[g].cars.iter().find(|c| c.life == car.life) else {
                    continue;
                };
                let spacing = if g == 0 {
                    4
                } else {
                    tick_of(g) - tick_of(g - 1)
                };
                let switch = tick_of(g) - 2 - spacing / 2 + shift - interval_start;
                if switch < 0 {
                    in_effect = Some(other);
                } else if switch as u64 <= span {
                    later.push((switch as u64, other));
                }
                if let Some(offset) = boost_snapshot_offset(tick_of(g), shift, interval_start, span)
                    && let Some(b) = &other.boost
                    && b.frame.get() == g
                    && last_bf.is_none_or(|prev| b.frame > prev)
                {
                    boost_updates.push(BoostUpdate {
                        offset,
                        life: car.life,
                        frame: b.frame,
                        amount: b.value,
                    });
                }
            }
            if let Some(other) = in_effect {
                switches.push((0, other));
            }
            switches.extend(later);
        }
        switches.sort_by_key(|(switch, _)| *switch);
        boost_updates.sort_by_key(|u| (u.offset, u.frame));
        (switches, boost_updates)
    }

    /// Steps the arena to `target` ticks after the interval's start, applying the control switches and
    /// shift-aligned boost updates due.
    fn advance_to(&mut self, interval: &mut Interval<'a>, target: u64, events: &mut Vec<SimEvent>) {
        let target = target.min(interval.span);
        loop {
            let next_sw = interval
                .switches
                .get(interval.next_switch)
                .map(|&(t, _)| t)
                .filter(|&t| t <= target);
            let next_bu = interval
                .boost_updates
                .get(interval.next_boost)
                .map(|u| u.offset)
                .filter(|&t| t <= target);
            let Some(next_t) = (match (next_sw, next_bu) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }) else {
                break;
            };
            let elapsed = interval.span - interval.remaining;
            if next_t > elapsed {
                self.step(next_t - elapsed, events);
                interval.remaining -= next_t - elapsed;
            }
            while interval.next_boost < interval.boost_updates.len()
                && interval.boost_updates[interval.next_boost].offset <= next_t
            {
                let update = &interval.boost_updates[interval.next_boost];
                let (life, b_frame, b_val) = (update.life, update.frame, update.amount);
                interval.next_boost += 1;
                let Some(&(player, created)) = self.players.by_actor.get(&life.actor) else {
                    continue;
                };
                if created != life.created {
                    continue;
                }
                let track = self.cars.entry(life).or_default();
                if track.last_boost_frame.is_some_and(|prev| b_frame <= prev) {
                    continue;
                }
                track.last_boost_frame = Some(b_frame);
                let slot = player.get();
                if !self.arena.get_car_state(slot).is_demoed {
                    self.arena.set_car_boost(slot, b_val);
                }
            }
            while interval.next_switch < interval.switches.len()
                && interval.switches[interval.next_switch].0 <= next_t
            {
                let (_, car) = interval.switches[interval.next_switch];
                interval.next_switch += 1;
                let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                    continue;
                };
                if created != car.life.created {
                    continue;
                }
                let next = updates::network_controls(car);
                let mut controls = *self.arena.get_car_controls(player.get());
                // In the air only the steer switches: the air fits solve from the car's update with the other controls
                // as they were (switching boost and throttle there too made the held-out errors worse; RESULTS.md,
                // "Inputs between frames").
                if !self.arena.get_car_state(player.get()).is_on_ground() {
                    controls.steer = next.steer;
                    // RocketSim ramps handbrake_val in the air and carries it into the landing.
                    controls.handbrake = next.handbrake;
                    if self.leads(car.life) {
                        controls.throttle = next.throttle;
                        controls.boost = next.boost;
                        // Air controls from the steer (no solved ones): the shifted steer too.
                        if self
                            .control_sources
                            .get(player.get())
                            .is_some_and(|s| s.0 == AirControlSource::Steer)
                        {
                            if next.handbrake {
                                controls.roll = next.steer;
                            } else {
                                controls.yaw = next.steer;
                            }
                            if next.handbrake {
                                controls.yaw = 0.0;
                            } else {
                                controls.roll = 0.0;
                            }
                        }
                    }
                    self.arena.set_car_controls(player.get(), controls);
                    continue;
                }
                controls.throttle = next.throttle;
                controls.steer = next.steer;
                controls.handbrake = next.handbrake;
                controls.boost = next.boost;
                self.arena.set_car_controls(player.get(), controls);
                sources(&mut self.control_sources, player.get()).1 = GroundControlSource::Network;
            }
        }
        let elapsed = interval.span - interval.remaining;
        if target > elapsed {
            self.step(target - elapsed, events);
            interval.remaining -= target - elapsed;
        }
    }

    /// Steps `ticks` ticks, driving the air and ground schedules and pressing the pending dodges, then limits
    /// the reported velocities.
    fn step(&mut self, ticks: u64, events: &mut Vec<SimEvent>) {
        for _ in 0..ticks {
            let sim_tick = self.arena.tick_count() + 1;
            self.pending_dodges
                .retain(|dodge| dodge.end_tick >= sim_tick);
            self.ground_schedules
                .retain(|(_, schedule)| schedule.end_tick >= sim_tick);
            self.air_schedules
                .retain(|schedule| schedule.end_tick >= sim_tick);
            for schedule in &self.air_schedules {
                let Some(&(_, air)) = schedule.entries.iter().rev().find(|e| e.0 <= sim_tick)
                else {
                    continue;
                };
                let slot = schedule.player.get();
                let mut controls = *self.arena.get_car_controls(slot);
                // A jump press in the air is a double jump or a flip, whose kind RocketSim takes from the
                // same controls: the press keeps its own. A held jump is no press and flies the schedule.
                let state = self.arena.get_car_state(slot);
                if controls.jump && !state.prev_controls().jump && !state.is_on_ground() {
                    continue;
                }
                controls.pitch = air.pitch;
                controls.yaw = air.yaw;
                controls.roll = air.roll;
                self.arena.set_car_controls(slot, controls);
                sources(&mut self.control_sources, slot).0 = AirControlSource::Schedule;
            }
            self.drive_ramps(sim_tick);
            self.drive_ground_schedules(sim_tick);
            self.drive_air_boost_schedules(sim_tick);
            self.drive_air_throttle_schedules(sim_tick);
            self.switch_air_boost(sim_tick);
            self.switch_air_throttle(sim_tick);
            self.press_dodges(sim_tick);
            self.press_early(sim_tick);
            self.press_deferred(sim_tick);
            self.release_jumps(sim_tick);
            self.release_lead_jumps(sim_tick);
            self.release_before_presses(sim_tick);
            self.infer_flip_resets();
            self.record_tick();
            events.extend(
                self.arena
                    .step_tick()
                    .iter()
                    .copied()
                    .map(|event| SimEvent { sim_tick, event }),
            );
            self.note_ball_resets();
        }
        updates::limit_velocities(&mut self.arena, self.players.len());
    }

    /// Cars RocketSim has standing on the ball after this tick: three wheels on it, which resets the flip. The
    /// stand lasts a tick or two, between frames, so the frame's counter rule (`actions`) never saw the car on
    /// anything and set the jump flag again from counters older than the reset; the next dodge then needed an
    /// inferred reset at its press (a quarter of the flip resets used on GC 1v1 replays).
    fn note_ball_resets(&mut self) {
        /// The ball's centre from the car's (UU): its radius and the wheels' reach.
        const ON_BALL: f32 = 140.0;
        let ball = self.arena.get_ball_state().phys.pos;
        for slot in 0..self.players.len() {
            let state = self.arena.get_car_state(slot);
            if state.is_on_ground()
                && !state.is_demoed
                && (ball - state.phys.pos).length() < ON_BALL
            {
                self.ball_resets.insert(slot);
            }
        }
    }

    /// A fitted or deferred dodge is planned for the player.
    fn plans_dodge(&self, player: PlayerIndex) -> bool {
        self.pending_dodges.iter().any(|d| d.player == player)
            || self.deferred_dodges.iter().any(|d| d.player == player)
    }

    /// Releases the jump the tick before a planned dodge or double-jump press, so that the press is a press: a
    /// takeoff jump held to its update (`press_early`) could otherwise run into a fitted dodge's press tick.
    fn release_before_presses(&mut self, sim_tick: u64) {
        let next = sim_tick + 1;
        let slots = self
            .pending_dodges
            .iter()
            .filter(|d| d.start_tick == next)
            .map(|d| d.player.get())
            .chain(
                self.early_presses
                    .iter()
                    .filter(|p| p.tick == next && p.kind != EarlyKind::Jump)
                    .map(|p| p.player.get()),
            )
            .collect::<Vec<_>>();
        for slot in slots {
            let mut controls = *self.arena.get_car_controls(slot);
            if controls.jump {
                controls.jump = false;
                self.arena.set_car_controls(slot, controls);
            }
        }
    }

    /// A jump press RocketSim would refuse: an airborne car whose double jump and flip are used up or expired.
    /// Every press in the air comes from the replay's action counters (or a fit of them), so the car did double
    /// jump or dodge in the game, which it can only after a flip reset the simulation missed: its wheels touched
    /// the ball, but in the simulation fewer of them than the three RocketSim needs. The reset is applied before
    /// the press, as an observed one is, so that the press double jumps or flips (with its direction). Only the
    /// presses of a double jump or dodge count (`action_presses`): the game counts those on their own counters, and
    /// never after a flip reset on the jump counter, whose presses in the air are first jumps the simulation has
    /// not landed for yet.
    fn infer_flip_resets(&mut self) {
        for slot in std::mem::take(&mut self.action_presses) {
            let state = self.arena.get_car_state(slot);
            let pressed = state.controls.jump && !state.prev_controls().jump;
            if !pressed
                || state.is_on_ground()
                || state.is_demoed
                || state.is_auto_flipping
                || state.has_flip_or_jump()
            {
                continue;
            }
            self.arena.edit_car_state(slot, reports::reset_flip);
            self.diagnostics.flip_resets_inferred += 1;
            self.inferred_resets.insert(slot);
        }
    }

    /// An analog stick's throttle and steer at `sim_tick`: linear across each observed change that involves a value
    /// other than -1, 0 or 1 (over one frame gap centred on its switch tick), held elsewhere; a change between
    /// those values is a step. In the air only the steer ramps, as only it switches there. The replay sends one
    /// value per frame, so the ramp is a guess at the stick's path between two; against the true inputs of the
    /// RLBot and RocketSim recordings it halves the steer error of a stick player (RESULTS.md).
    fn drive_ramps(&mut self, sim_tick: u64) {
        if self.ramp_cars.is_empty() {
            return;
        }
        let t = sim_tick as i64 + self.ramp_offset;
        let frames = &self.network.frames;
        let first_time = f64::from(self.first_time);
        let tick_of = |x: usize| ((f64::from(frames[x].time) - first_time) * 120.0).round() as i64;
        for i in 0..self.ramp_cars.len() {
            let (slot, car) = self.ramp_cars[i];
            let airborne = !self.arena.get_car_state(slot).is_on_ground();
            let shift = self.inference.control_shift(car.life).unwrap_or(0);
            let f = self.ramp_frame;
            // (switch tick, half gap, throttle, steer) of this car life's frames around this shifted tick.
            let want_lo = t - shift - 16;
            let want_hi = t - shift + 16;
            let mut g_lo = f;
            while g_lo > 0 && tick_of(g_lo) > want_lo {
                g_lo -= 1;
            }
            let mut g_hi = f;
            while g_hi + 1 < frames.len() && tick_of(g_hi) < want_hi {
                g_hi += 1;
            }
            let mut points: Vec<(i64, i64, f32, f32)> = Vec::new();
            for g in g_lo..=g_hi {
                let Some(other) = frames[g].cars.iter().find(|c| c.life == car.life) else {
                    continue;
                };
                let spacing = if g == 0 {
                    4
                } else {
                    tick_of(g) - tick_of(g - 1)
                };
                let c = updates::network_controls(other);
                points.push((
                    tick_of(g) - 2 - spacing / 2 + shift,
                    (spacing / 2).max(1),
                    c.throttle,
                    c.steer,
                ));
            }
            let Some(k) = points.iter().rposition(|p| p.0 <= t) else {
                continue;
            };
            let ramp = |a: f32, b: f32, frac: f64| -> Option<f32> {
                let digital = |v: f32| v == -1.0 || v == 0.0 || v == 1.0;
                if a == b || (digital(a) && digital(b)) {
                    return None;
                }
                Some(a + (b - a) * frac.clamp(0.0, 1.0) as f32)
            };
            let mut value = (points[k].2, points[k].3);
            if let Some(next) = points.get(k + 1)
                && t >= next.0 - next.1
            {
                let frac = (t - (next.0 - next.1)) as f64 / (2 * next.1) as f64;
                value.0 = ramp(points[k].2, next.2, frac).unwrap_or(value.0);
                value.1 = ramp(points[k].3, next.3, frac).unwrap_or(value.1);
            } else if k >= 1 && t <= points[k].0 + points[k].1 {
                let (prev, here) = (points[k - 1], points[k]);
                let frac = 0.5 + (t - here.0) as f64 / (2 * here.1) as f64;
                value.0 = ramp(prev.2, here.2, frac).unwrap_or(value.0);
                value.1 = ramp(prev.3, here.3, frac).unwrap_or(value.1);
            }
            let mut controls = *self.arena.get_car_controls(slot);
            if !airborne {
                controls.throttle = value.0;
            }
            controls.steer = value.1;
            self.arena.set_car_controls(slot, controls);
        }
    }

    /// The presses this frame's updates already show: a jump, double-jump or dodge counter that turns odd in this
    /// frame while the car's update in it carries the impulse. Without a press here the update would set the car's
    /// flags and the controls would never show the press. A jump is placed by the time since it started (from the
    /// update's rise speed: the impulse of 291.7 UU/s, then 1,458.3 UU/s^2 of hold force against 650 of gravity); a
    /// double jump or dodge at the midpoint rule, before the update (a leading car's double jump that the update
    /// does not fit is deferred instead, `lead_double_jump_delay`, and pressed where a later update places it).
    /// Cars a fit already plans are left to it.
    fn plan_early_presses(
        &mut self,
        cars: &[&'a NetworkCar],
        f: usize,
        span: u64,
        gap: u64,
        switches: &[(u64, &'a NetworkCar)],
    ) {
        if f == 0 {
            return;
        }
        let start = self.arena.tick_count();
        let frames = &self.network.frames;
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            if created != car.life.created
                || self.ground_schedules.iter().any(|(p, s)| {
                    *p == player
                        && s.end_tick > start
                        && (s.jump_only || s.entries.iter().any(|e| e.5.is_some()))
                })
            {
                continue;
            }
            // A dodge fit plans the dodge only: the takeoff's jump below is still this pass's.
            let dodge_fitted = self.inference.dodge_handled(car.life, f);
            let dodge_planned = self.pending_dodges.iter().any(|d| d.player == player);
            let Some(previous) = frames[f - 1].cars.iter().find(|c| c.life == car.life) else {
                continue;
            };
            let frame = FrameIndex(f as u32);
            let rose = |now: &Option<crate::decode::NetworkValue<u8>>,
                        before: &Option<crate::decode::NetworkValue<u8>>| {
                now.as_ref()
                    .is_some_and(|v| v.frame == frame && v.value % 2 == 1)
                    && before.as_ref().is_none_or(|v| v.value % 2 == 0)
            };
            let rose_even =
                |now: &Option<crate::decode::NetworkValue<u8>>,
                 before: &Option<crate::decode::NetworkValue<u8>>| {
                    now.as_ref().is_some_and(|v| {
                        v.frame == frame
                            && v.value % 2 == 0
                            && before
                                .as_ref()
                                .is_some_and(|b| b.value != v.value && b.value % 2 == 0)
                    })
                };
            let Some(velocity) = car
                .body
                .linear_velocity
                .as_ref()
                .filter(|v| v.frame == frame)
            else {
                // Keep a waiting impulse deferral from firing blindly in an un-updated frame gap
                // while another body update still arrives before `until`.
                if let Some(d) = self
                    .deferred_dodges
                    .iter_mut()
                    .find(|d| d.life == car.life && d.from > 0)
                    && start + span < d.until
                    && has_future_vel_update(
                        frames,
                        self.options.withheld.as_deref(),
                        f,
                        car.life,
                        16,
                    )
                {
                    d.from = d.from.max(start + span + 1);
                }
                continue;
            };
            let update = span - self.car_ticks(car, f, true, gap).min(span);
            if update == 0 {
                // An update from before the interval that shows a deferred air press's impulse: it is behind.
                if let Some(i) = self
                    .deferred_dodges
                    .iter()
                    .position(|d| d.life == car.life && d.from > 0)
                {
                    let d = self.deferred_dodges[i];
                    let mut state = *self.arena.get_car_state(player.get());
                    let dv = glam::Vec3A::from(velocity.value) - state.phys.vel;
                    let is_double = d.pitch == 0.0 && d.yaw == 0.0;
                    let seen = if is_double {
                        dv.dot(state.phys.rot_mat.z_axis) > 200.0
                    } else {
                        dv.with_z(0.0).length() > 250.0
                    };
                    if seen {
                        self.deferred_dodges.remove(i);
                        let airborne_now = !state.is_on_ground()
                            || car
                                .body
                                .position
                                .as_ref()
                                .is_some_and(|p| p.frame == frame && p.value[2] > 50.0);
                        if airborne_now {
                            if is_double {
                                self.arena.edit_car_state(player.get(), |s| {
                                    s.has_jumped = true;
                                    s.is_jumping = false;
                                    s.has_double_jumped = true;
                                });
                            } else {
                                state.has_jumped = true;
                                state.is_jumping = false;
                                state.has_flipped = true;
                                state.is_flipping = true;
                                state.flip_rel_torque = glam::Vec3A::new(-d.yaw, -d.pitch, 0.0);
                                state.flip_time = 0.0;
                                // Newly started flip needs `seed_car_state` to set `flip_clock_started`.
                                self.arena.seed_car_state(player.get(), state);
                            }
                        }
                    }
                }
                continue;
            }
            let state = self.arena.get_car_state(player.get());
            let airborne = !state.is_on_ground() || state.phys.pos.z > 50.0;
            let mut rule = (gap / 2).saturating_sub(2).min(update - 1);
            // If jump is still held at the interval start, pressing on step 1 would be released first by
            // `press_early` and shifted to step 2; start `rule` at 1 when `update >= 2` so `release_before_presses`
            // releases cleanly on step 1 and presses on step 2.
            if rule == 0 && update >= 2 && state.prev_controls().jump {
                rule = 1;
            }
            // A leading car's double jump or dodge deferred from an earlier frame: pressed where this update
            // places it, or at the midpoint rule when the update shows the impulse but not where; else it waits
            // past this update.
            if airborne
                && let Some(i) = self
                    .deferred_dodges
                    .iter()
                    .position(|d| d.life == car.life && d.from > 0)
            {
                let d = self.deferred_dodges[i];
                let kind = if d.pitch == 0.0 && d.yaw == 0.0 {
                    EarlyKind::DoubleJump
                } else {
                    EarlyKind::Dodge {
                        pitch: d.pitch,
                        yaw: d.yaw,
                    }
                };
                let v_now = glam::Vec3A::from(velocity.value);
                let dv = v_now - state.phys.vel;
                let impulse_seen = match kind {
                    EarlyKind::DoubleJump => dv.dot(state.phys.rot_mat.z_axis) > 200.0,
                    EarlyKind::Dodge { .. } => dv.with_z(0.0).length() > 250.0,
                    EarlyKind::Jump => false,
                };
                let timed = self
                    .options
                    .air_boost_timing
                    .then(|| self.impulse_tick(car, f, kind, (update, rule), switches, false))
                    .flatten();
                let tick = timed.or(impulse_seen.then_some(rule));
                if let Some(tick) = tick {
                    self.deferred_dodges.remove(i);
                    if timed.is_some() {
                        self.diagnostics.air_presses_timed += 1;
                    }
                    self.early_presses.push(EarlyPress {
                        player,
                        life: car.life,
                        kind,
                        tick: start + tick + 1,
                        update_tick: start + update,
                        applied: false,
                    });
                    continue;
                }
                // If an airborne car with a waiting deferred dodge already exhibits RocketSim's
                // unmistakable flip Z-damping (`0.15s..0.65s` after flip start) while horizontal
                // velocity is flat, the real flip already occurred earlier (e.g. inside a 50-50):
                // drop the stale deferral instead of firing a phantom +500 UU/s flip late.
                let slot = player.get();
                let stale_zdamp = matches!(kind, EarlyKind::Dodge { .. })
                    && update >= 4
                    && !state.is_on_ground()
                    && !state.wheels_with_contact().iter().any(Option::is_some)
                    && dv.with_z(0.0).length() < 150.0
                    && !self.may_touch(slot, v_now, update)
                    && {
                        let c_now = *self.arena.get_car_controls(slot);
                        let boost_up = c_now.boost && state.phys.rot_mat.x_axis.z > 0.3;
                        let expected_vz = state.phys.vel.z - 650.0 * (update as f32 / 120.0);
                        let upward_zdamp = state.phys.vel.z > 80.0
                            && v_now.z < expected_vz - 45.0
                            && v_now.z > -30.0;
                        let downward_zdamp = !boost_up
                            && expected_vz < -35.0
                            && v_now.z > expected_vz + 25.0
                            && (-30.0..=5.0).contains(&v_now.z);
                        upward_zdamp || downward_zdamp
                    };
                if stale_zdamp {
                    self.deferred_dodges.remove(i);
                } else {
                    let dodge = &mut self.deferred_dodges[i];
                    dodge.from = dodge.from.max(start + span + 1);
                }
            }
            // A dodge or double jump the counters show, pressed before the update; when that does not apply (a
            // fit plans the dodge, or the simulated car is still on the ground), the frame may still show the
            // takeoff of the jump before it. Even-step dodge counter rises (`2 -> 4`, e.g. wavedashes that
            // start and land within one network frame gap) are caught ONLY when this update confirms the impulse
            // (never deferred to fire later in midair).
            let dodge_rose_odd = rose(
                &car.inputs.dodge_active_raw,
                &previous.inputs.dodge_active_raw,
            );
            let dodge_rose_even = !dodge_rose_odd
                && rose_even(
                    &car.inputs.dodge_active_raw,
                    &previous.inputs.dodge_active_raw,
                );
            let air_press = if dodge_rose_odd {
                updates::dodge_torque(frames, f, car).and_then(|[tx, ty, _]| {
                    let (pitch, yaw) = (-ty / 2.24, -tx / 2.60);
                    (!dodge_fitted
                        && !dodge_planned
                        && airborne
                        && (pitch * pitch + yaw * yaw).sqrt() > 0.01)
                        .then_some((EarlyKind::Dodge { pitch, yaw }, None))
                })
            } else if dodge_rose_even {
                updates::dodge_torque(frames, f, car).and_then(|[tx, ty, _]| {
                    let (pitch, yaw) = (-ty / 2.24, -tx / 2.60);
                    if dodge_fitted
                        || dodge_planned
                        || !airborne
                        || (pitch * pitch + yaw * yaw).sqrt() <= 0.01
                    {
                        return None;
                    }
                    let kind = EarlyKind::Dodge { pitch, yaw };
                    let timed = self
                        .options
                        .air_boost_timing
                        .then(|| self.impulse_tick(car, f, kind, (update, rule), switches, true))
                        .flatten();
                    let dv_xy = (glam::Vec3A::from(velocity.value) - state.phys.vel)
                        .with_z(0.0)
                        .length();
                    let k = timed.or((dv_xy > 250.0).then_some(rule))?;
                    Some((kind, Some((k, timed.is_some()))))
                })
            } else if rose(
                &car.inputs.double_jump_active_raw,
                &previous.inputs.double_jump_active_raw,
            ) {
                (!dodge_fitted && !dodge_planned && airborne)
                    .then_some((EarlyKind::DoubleJump, None))
            } else {
                None
            };
            let kind = if let Some((kind, even_timed)) = air_press {
                if let Some((k, was_timed)) = even_timed {
                    if was_timed {
                        self.diagnostics.air_presses_timed += 1;
                    }
                    (kind, k)
                } else {
                    let timed = self
                        .options
                        .air_boost_timing
                        .then(|| self.impulse_tick(car, f, kind, (update, rule), switches, false))
                        .flatten();
                    let v_now = glam::Vec3A::from(velocity.value);
                    let dv = v_now - state.phys.vel;
                    if timed.is_some() {
                        self.diagnostics.air_presses_timed += 1;
                    }
                    // Defer a counter-early double jump (any car) or a first-kickoff leading dodge (before
                    // `control_shift` warms up) when this update does not show the impulse yet and a close
                    // future update carries the unmistakable signature.
                    let car_shift = self.inference.control_shift(car.life);
                    let leads = self.leads(car.life);
                    if timed.is_none()
                        && let Some(dt) =
                            self.future_air_press_dt(car, f, kind, state, v_now, start)
                    {
                        let (pitch, yaw) = match kind {
                            EarlyKind::Dodge { pitch, yaw } => (pitch, yaw),
                            _ => (0.0, 0.0),
                        };
                        let from = start + update + dt;
                        self.deferred_dodges.push(DeferredDodge {
                            player,
                            life: car.life,
                            pitch,
                            yaw,
                            from,
                            until: from + 60,
                        });
                        continue;
                    }
                    let defer_lead = match kind {
                        EarlyKind::DoubleJump => timed.is_none(),
                        EarlyKind::Dodge { .. } => {
                            timed.is_none() && dv.with_z(0.0).length() <= 250.0
                        }
                        EarlyKind::Jump => false,
                    };
                    if defer_lead
                        && leads
                        && let Some(shift) = car_shift
                    {
                        let (pitch, yaw) = match kind {
                            EarlyKind::Dodge { pitch, yaw } => (pitch, yaw),
                            _ => (0.0, 0.0),
                        };
                        let from = start + rule + 1 + lead_double_jump_delay(shift);
                        self.deferred_dodges.push(DeferredDodge {
                            player,
                            life: car.life,
                            pitch,
                            yaw,
                            from,
                            until: from + 60,
                        });
                        continue;
                    }
                    (kind, timed.unwrap_or(rule))
                }
            } else {
                let Some(chosen_k) = self.plan_ground_jump(
                    player,
                    car,
                    previous,
                    f,
                    state,
                    velocity.value,
                    update,
                    start,
                    dodge_planned || dodge_fitted,
                    switches,
                ) else {
                    continue;
                };
                (EarlyKind::Jump, chosen_k)
            };
            self.early_presses.push(EarlyPress {
                player,
                life: car.life,
                kind: kind.0,
                tick: start + kind.1 + 1,
                update_tick: start + update,
                applied: false,
            });
        }
        self.plan_presses_ahead(cars, f, span, gap, switches);
    }

    /// Places a ground jump press inside the current interval before an update at `frame_idx`
    /// (`update` ticks into this interval) that already shows the upward takeoff impulse.
    #[allow(clippy::too_many_arguments)]
    fn plan_ground_jump(
        &self,
        player: PlayerIndex,
        car: &'a NetworkCar,
        previous: &'a NetworkCar,
        frame_idx: usize,
        state: &rocketsim::CarState,
        vel: [f32; 3],
        update: u64,
        start: u64,
        dodge_busy: bool,
        switches: &[(u64, &'a NetworkCar)],
    ) -> Option<u64> {
        let frames = &self.network.frames;
        let frame = FrameIndex(frame_idx as u32);
        let rose_jump = car
            .inputs
            .jump_active_raw
            .as_ref()
            .is_some_and(|v| v.frame == frame && v.value % 2 == 1)
            && previous
                .inputs
                .jump_active_raw
                .as_ref()
                .is_none_or(|v| v.value % 2 == 0)
            && !dodge_busy;
        let pos_fresh = car.body.position.as_ref().filter(|p| p.frame == frame);
        let is_recent = !rose_jump
            && state.is_on_ground()
            && !state.has_jumped
            && pos_fresh.is_some()
            && recent_jump(
                frames,
                frame_idx,
                car,
                self.cars.get(&car.life).and_then(|t| t.airborne_frame),
                if self.leads(car.life) { 80.0 } else { 40.0 },
            );
        let is_soon = !rose_jump
            && !is_recent
            && state.is_on_ground()
            && !state.has_jumped
            && pos_fresh.is_some()
            && soon_jump(
                frames,
                self.options.withheld.as_deref(),
                frame_idx,
                car,
                24.0,
            );
        if !(rose_jump || is_recent || is_soon) {
            return None;
        }
        // The rise along the car's up axis, so that a jump off a wall or the ceiling counts as one off
        // the floor does: the impulse (291.7 UU/s) and the hold force (1,458.3 UU/s^2) push along it,
        // gravity's share depends on the surface.
        let up = state.phys.rot_mat.z_axis;
        let v_now = glam::Vec3A::from(vel);
        let rise = v_now.dot(up);
        if !state.is_on_ground() || rise <= 150.0 {
            return None;
        }
        // Late-arriving counters (`soon_jump`) must prove the jump against both the end surface
        // normal and a no-press simulation so curved-wall normal acceleration never fires a
        // phantom jump.
        let needs_sim_proof = is_soon;
        if needs_sim_proof {
            let end_up = car
                .body
                .rotation
                .as_ref()
                .filter(|r| r.frame == frame)
                .and_then(|r| {
                    let [x, y, z, w] = r.value;
                    let q = glam::Quat::from_xyzw(x, y, z, w);
                    (q.is_finite() && q.length_squared() > 0.5)
                        .then(|| glam::Mat3A::from_quat(q.normalize()).z_axis)
                })?;
            if v_now.dot(end_up) <= 180.0 || (v_now - state.phys.vel).dot(end_up) <= 180.0 {
                return None;
            }
        }
        let accel = (1458.333 - 650.0 * up.z).max(100.0);
        let since = ((rise - 291.667) / accel * 120.0).round().clamp(1.0, 23.0) as u64;
        let default_k = update.saturating_sub(since);
        let slot = player.get();
        let mut chosen_k = default_k;
        let mut sim_proven = false;
        let jump_ground_schedule = self.ground_schedules.iter().any(|(p, s)| {
            *p == player
                && s.end_tick > start
                && (s.jump_only || s.entries.iter().any(|e| e.5.is_some()))
        });
        if update >= 2
            && !jump_ground_schedule
            && !self.pending_dodges.iter().any(|d| d.player == player)
            && !self.air_boost.iter().any(|b| b.1 == slot)
            && let Some(pos) = pos_fresh
        {
            let mut target =
                UpdateTarget::new(update, glam::Vec3A::from(pos.value), v_now, car, switches);
            target.leads = self.leads(car.life);
            let no_press = |c: &mut CarControls, _step: u64, _k: u64| c.jump = false;
            let (_, no_press_cost) = self.best_by_simulation(slot, &target, 0..1, 0, no_press);
            let jump_set = |c: &mut CarControls, step: u64, k: u64| c.jump = step > k;
            let (_, default_cost) = self.best_by_simulation(
                slot,
                &target,
                default_k..default_k + 1,
                default_k,
                jump_set,
            );
            let (sim_k, sim_cost) =
                self.best_by_simulation(slot, &target, 0..update, default_k, jump_set);
            if needs_sim_proof {
                if sim_cost.is_finite()
                    && sim_cost < no_press_cost * 0.45
                    && sim_cost < no_press_cost - 10.0
                    && sim_cost < 20.0
                {
                    chosen_k = sim_k;
                    sim_proven = true;
                }
            } else if sim_cost.is_finite()
                && sim_cost < default_cost - 1.0
                && sim_cost < no_press_cost - 5.0
            {
                chosen_k = sim_k;
            }
        }
        if needs_sim_proof && !sim_proven {
            return None;
        }
        Some(chosen_k)
    }

    /// A double jump the next frame's counters show while that frame's car update lies in this interval: the
    /// update is from before its own interval, so the press belongs here. Left to the next frame, the update set
    /// the car's flags at its interval's start and the controls never showed the press (half of the double jumps
    /// without a press on GC 1v1 replays). Timed as an update of this interval is (`impulse_tick`, else the
    /// midpoint rule).
    fn plan_presses_ahead(
        &mut self,
        cars: &[&'a NetworkCar],
        f: usize,
        span: u64,
        gap: u64,
        switches: &[(u64, &'a NetworkCar)],
    ) {
        let (Some(ticks), Some(next)) = (self.ticks, self.network.frames.get(f + 1)) else {
            return;
        };
        let next_tick =
            ((f64::from(next.time) - f64::from(self.first_time)) * 120.0).round() as u64;
        let Some(next_gap) = next_tick
            .checked_sub(self.previous_tick)
            .filter(|g| *g > 0 && *g <= MAX_GAP_TICKS)
        else {
            return;
        };
        let start = self.arena.tick_count();
        let frame = FrameIndex(f as u32 + 1);
        for car in next.current_cars() {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            let Some(now) = cars.iter().find(|c| c.life == car.life) else {
                continue;
            };
            let Some(velocity) = car
                .body
                .linear_velocity
                .as_ref()
                .filter(|v| v.frame == frame)
            else {
                continue;
            };
            if created != car.life.created
                || self.pending_dodges.iter().any(|d| d.player == player)
                || self.early_presses.iter().any(|p| p.life == car.life)
                || self.ground_schedules.iter().any(|(p, s)| {
                    *p == player
                        && s.end_tick > start
                        && (s.jump_only || s.entries.iter().any(|e| e.5.is_some()))
                })
            {
                continue;
            }
            // The update's ticks before its own frame, as inferred: at least the next gap puts it in this interval.
            let Some(before) = ticks
                .cars
                .get(&(car.life, frame))
                .copied()
                .or(ticks.car_median[f + 1])
                .map(u64::from)
                .and_then(|t| t.checked_sub(next_gap))
            else {
                continue;
            };
            let update = span.saturating_sub(before);
            let state = self.arena.get_car_state(player.get());
            if update == 0 {
                continue;
            }
            if state.is_on_ground()
                && !state.has_jumped
                && let Some(chosen_k) = self.plan_ground_jump(
                    player,
                    car,
                    now,
                    f + 1,
                    state,
                    velocity.value,
                    update,
                    start,
                    self.inference.dodge_handled(car.life, f + 1),
                    switches,
                )
            {
                self.early_presses.push(EarlyPress {
                    player,
                    life: car.life,
                    kind: EarlyKind::Jump,
                    tick: start + chosen_k + 1,
                    update_tick: start + update,
                    applied: false,
                });
                continue;
            }
            let airborne = !state.is_on_ground() || state.phys.pos.z > 50.0;
            if !airborne {
                continue;
            }
            let mut rule = (gap / 2).saturating_sub(2).min(update - 1);
            if rule == 0 && update >= 2 && state.prev_controls().jump {
                rule = 1;
            }
            let dv = glam::Vec3A::from(velocity.value) - state.phys.vel;
            // If a deferred dodge or double jump is already waiting and the next frame's update lies inside
            // this interval (`update == 0` in the next frame, which would otherwise drop it without pressing),
            // consume and place it here when the update shows the impulse.
            if let Some(i) = self
                .deferred_dodges
                .iter()
                .position(|d| d.life == car.life && d.from > 0)
            {
                let d = self.deferred_dodges[i];
                let kind = if d.pitch == 0.0 && d.yaw == 0.0 {
                    EarlyKind::DoubleJump
                } else {
                    EarlyKind::Dodge {
                        pitch: d.pitch,
                        yaw: d.yaw,
                    }
                };
                let impulse_seen = match kind {
                    EarlyKind::DoubleJump => dv.dot(state.phys.rot_mat.z_axis) > 200.0,
                    EarlyKind::Dodge { .. } => dv.with_z(0.0).length() > 250.0,
                    EarlyKind::Jump => false,
                };
                let timed = self
                    .options
                    .air_boost_timing
                    .then(|| self.impulse_tick(car, f + 1, kind, (update, rule), switches, false))
                    .flatten();
                if let Some(tick) = timed.or(impulse_seen.then_some(rule)) {
                    self.deferred_dodges.remove(i);
                    if timed.is_some() {
                        self.diagnostics.air_presses_timed += 1;
                    }
                    self.early_presses.push(EarlyPress {
                        player,
                        life: car.life,
                        kind,
                        tick: start + tick + 1,
                        update_tick: start + update,
                        applied: false,
                    });
                }
                continue;
            }
            if self.deferred_dodges.iter().any(|d| d.life == car.life) {
                continue;
            }
            let odd = |v: &Option<crate::decode::NetworkValue<u8>>| {
                v.as_ref()
                    .is_some_and(|v| v.frame == frame && v.value % 2 == 1)
            };
            let even = |v: &Option<crate::decode::NetworkValue<u8>>| {
                v.as_ref().is_none_or(|v| v.value % 2 == 0)
            };
            let even_step =
                |next_v: &Option<crate::decode::NetworkValue<u8>>,
                 prev_v: &Option<crate::decode::NetworkValue<u8>>| {
                    next_v.as_ref().is_some_and(|v| {
                        v.frame == frame
                            && v.value % 2 == 0
                            && prev_v
                                .as_ref()
                                .is_some_and(|b| b.value != v.value && b.value % 2 == 0)
                    })
                };
            let dodge_odd = odd(&car.inputs.dodge_active_raw) && even(&now.inputs.dodge_active_raw);
            let dodge_even =
                !dodge_odd && even_step(&car.inputs.dodge_active_raw, &now.inputs.dodge_active_raw);
            let even_timed = if dodge_even && !self.inference.dodge_handled(car.life, f + 1) {
                updates::dodge_torque(&self.network.frames, f + 1, car).and_then(|[tx, ty, _]| {
                    let (pitch, yaw) = (-ty / 2.24, -tx / 2.60);
                    if (pitch * pitch + yaw * yaw).sqrt() <= 0.01 {
                        return None;
                    }
                    let kind = EarlyKind::Dodge { pitch, yaw };
                    let timed = self
                        .options
                        .air_boost_timing
                        .then(|| {
                            self.impulse_tick(car, f + 1, kind, (update, rule), switches, true)
                        })
                        .flatten();
                    let k = timed.or((dv.with_z(0.0).length() > 250.0).then_some(rule))?;
                    Some((kind, k, timed.is_some()))
                })
            } else {
                None
            };
            let (kind, timed) = if let Some((kind, k, was_timed)) = even_timed {
                (kind, was_timed.then_some(k))
            } else if dodge_odd {
                if self.inference.dodge_handled(car.life, f + 1) {
                    continue;
                }
                let Some([tx, ty, _]) = updates::dodge_torque(&self.network.frames, f + 1, car)
                else {
                    continue;
                };
                let (pitch, yaw) = (-ty / 2.24, -tx / 2.60);
                if (pitch * pitch + yaw * yaw).sqrt() <= 0.01 {
                    continue;
                }
                let kind = EarlyKind::Dodge { pitch, yaw };
                let timed = self
                    .options
                    .air_boost_timing
                    .then(|| self.impulse_tick(car, f + 1, kind, (update, rule), switches, false))
                    .flatten();
                (kind, timed)
            } else if odd(&car.inputs.double_jump_active_raw)
                && even(&now.inputs.double_jump_active_raw)
                && !odd(&car.inputs.dodge_active_raw)
            {
                let kind = EarlyKind::DoubleJump;
                let timed = self
                    .options
                    .air_boost_timing
                    .then(|| self.impulse_tick(car, f + 1, kind, (update, rule), switches, false))
                    .flatten();
                (kind, timed)
            } else {
                continue;
            };
            if even_timed.is_none() {
                // Defer a counter-early double jump (any car) or a first-kickoff leading dodge (before
                // `control_shift` warms up) when the next frame's update does not show the impulse yet
                // and a close future update carries the unmistakable signature.
                let v_now = glam::Vec3A::from(velocity.value);
                let car_shift = self.inference.control_shift(car.life);
                let leads = self.leads(car.life);
                if timed.is_none()
                    && let Some(dt) =
                        self.future_air_press_dt(car, f + 1, kind, state, v_now, start)
                {
                    let (pitch, yaw) = match kind {
                        EarlyKind::Dodge { pitch, yaw } => (pitch, yaw),
                        _ => (0.0, 0.0),
                    };
                    let from = start + update + dt;
                    self.deferred_dodges.push(DeferredDodge {
                        player,
                        life: car.life,
                        pitch,
                        yaw,
                        from,
                        until: from + 60,
                    });
                    continue;
                }
                let defer_lead = match kind {
                    EarlyKind::Dodge { .. } => timed.is_none() && dv.with_z(0.0).length() <= 250.0,
                    EarlyKind::DoubleJump => {
                        timed.is_none() && dv.dot(state.phys.rot_mat.z_axis) <= 200.0
                    }
                    EarlyKind::Jump => false,
                };
                if defer_lead
                    && leads
                    && let Some(shift) = car_shift
                {
                    let (pitch, yaw) = match kind {
                        EarlyKind::Dodge { pitch, yaw } => (pitch, yaw),
                        _ => (0.0, 0.0),
                    };
                    let from = start + rule + 1 + lead_double_jump_delay(shift);
                    self.deferred_dodges.push(DeferredDodge {
                        player,
                        life: car.life,
                        pitch,
                        yaw,
                        from,
                        until: from + 60,
                    });
                    continue;
                }
                if matches!(kind, EarlyKind::Dodge { .. })
                    && timed.is_none()
                    && dv.with_z(0.0).length() <= 250.0
                    && !state.has_flip_or_jump()
                {
                    continue;
                }
            }
            if timed.is_some() {
                self.diagnostics.air_presses_timed += 1;
            }
            self.early_presses.push(EarlyPress {
                player,
                life: car.life,
                kind,
                tick: start + timed.unwrap_or(rule) + 1,
                update_tick: start + update,
                applied: false,
            });
        }
    }

    /// Ticks ahead to the future velocity update carrying a counter-early double jump (any car)
    /// or a first-kickoff leading dodge (before `control_shift` warms up), when the current update
    /// at `from_frame` does not yet show the impulse.
    fn future_air_press_dt(
        &self,
        car: &NetworkCar,
        from_frame: usize,
        kind: EarlyKind,
        state: &rocketsim::CarState,
        v_now: glam::Vec3A,
        start: u64,
    ) -> Option<u64> {
        let frame = FrameIndex(from_frame as u32);
        let dv = v_now - state.phys.vel;
        let w_now = car
            .body
            .angular_velocity_raw
            .as_ref()
            .filter(|w| w.frame == frame)
            .map_or(state.phys.ang_vel, |w| glam::Vec3A::from(w.value) * 0.01);
        let up_now = car
            .body
            .rotation
            .as_ref()
            .filter(|r| r.frame == frame)
            .and_then(|r| {
                let [x, y, z, w] = r.value;
                let q = glam::Quat::from_xyzw(x, y, z, w);
                (q.is_finite() && q.length_squared() > 0.5)
                    .then(|| glam::Mat3A::from_quat(q.normalize()).z_axis)
            })
            .unwrap_or(state.phys.rot_mat.z_axis);
        let car_shift = self.inference.control_shift(car.life);
        let leads = self.leads(car.life);
        let first_kickoff = start < 240 && car_shift.is_none();
        match kind {
            EarlyKind::DoubleJump if dv.dot(state.phys.rot_mat.z_axis) <= 100.0 => {
                let max_look = if leads || first_kickoff { 24 } else { 20 };
                car::next_vel_jump_ticks(
                    &self.network.frames,
                    self.options.withheld.as_deref(),
                    from_frame,
                    car.life,
                    v_now,
                    w_now,
                    up_now,
                    max_look,
                    |step_dv, _, pos_z, up| {
                        let dv_up = step_dv.dot(up);
                        dv_up > 200.0
                            && (step_dv - up * dv_up).length() < 150.0
                            && (pos_z > 30.0 || up.z < 0.7)
                    },
                )
                .map(|(dt, _)| dt)
            }
            EarlyKind::Dodge { .. } if first_kickoff && dv.with_z(0.0).length() <= 150.0 => {
                car::next_vel_jump_ticks(
                    &self.network.frames,
                    self.options.withheld.as_deref(),
                    from_frame,
                    car.life,
                    v_now,
                    w_now,
                    up_now,
                    32,
                    |step_dv, step_dw, _, _| step_dv.with_z(0.0).length() > 250.0 && step_dw > 2.0,
                )
                .map(|(dt, _)| dt)
            }
            _ => None,
        }
    }

    /// The step (from the interval's start) at which a double jump or dodge the frame's update shows was pressed,
    /// from where the update puts the car. Both are a velocity impulse `J` (291.7 UU/s along the car's up axis, or
    /// the dodge's along the ground plane) on top of forces that are steady over the interval (gravity, a boost that
    /// does not switch): with RocketSim's integration (velocity, then position), an impulse in step `k` of `n`
    /// leaves the position `dt * J * ((n - 1) / 2 - k)` past `dt * ((n - 1) * v0 + (n + 1) * v1) / 2`, the path of
    /// the velocities `v0` at the start and `v1` at the update, whatever the steady forces are. The dodge's impulse
    /// is the velocity change less gravity and boost. A car that can touch the ball or another car in the interval
    /// (`may_touch`), whose update holds the contact too, or near the speed limit (2,100 UU/s), is timed by
    /// simulation instead (`best_by_simulation`, with the interval's switches; not with another dodge planned for it),
    /// and the midpoint rule confirmed there is a timing too. Not for a car with a wheel on
    /// a surface (unless `allow_wheels_contact` for an even-step wavedash), still holding its jump (whose force
    /// ends in the interval), whose boost switches in it, or whose evidence does not fit one impulse.
    fn impulse_tick(
        &self,
        car: &NetworkCar,
        f: usize,
        kind: EarlyKind,
        (update, rule): (u64, u64),
        switches: &[(u64, &NetworkCar)],
        allow_wheels_contact: bool,
    ) -> Option<u64> {
        const BOOST: f32 = 2975.0 / 3.0;
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        const DOUBLE_JUMP: f32 = 875.0 / 3.0;
        let frame = FrameIndex(f as u32);
        let (player, _) = *self.players.by_actor.get(&car.life.actor)?;
        let slot = player.get();
        let state = *self.arena.get_car_state(slot);
        let controls = *self.arena.get_car_controls(slot);
        let fresh = |v: Option<&crate::decode::NetworkValue<[f32; 3]>>| {
            v.filter(|v| v.frame == frame)
                .map(|v| glam::Vec3A::from(v.value))
        };
        let p1 = fresh(car.body.position.as_ref())?;
        let v1 = fresh(car.body.linear_velocity.as_ref())?;
        let rotation = car.body.rotation.as_ref().filter(|v| v.frame == frame)?;
        let boost_switches = car
            .inputs
            .boost_active_raw
            .as_ref()
            .is_some_and(|v| v.frame == frame && (v.value % 2 == 1) != controls.boost);
        let wheels_contact = state.wheels_with_contact().iter().any(Option::is_some);
        if update < 2
            || state.is_on_ground()
            || (wheels_contact && !allow_wheels_contact)
            || state.is_demoed
            || boost_switches
        {
            return None;
        }
        // Near the speed limit RocketSim scales the velocity back to 2,300 UU/s, while holding jump its
        // push ends at the release before the press, and partial wheel contact on an even-step wavedash
        // adds suspension forces: simulate directly instead of the one-impulse formula.
        let near_limit = state.phys.vel.length() > 2100.0 || v1.length() > 2100.0;
        if state.is_jumping
            || near_limit
            || (wheels_contact && allow_wheels_contact)
            || self.may_touch(slot, v1, update)
        {
            // The update holds the contact too: the press by simulation, the jump released before it. A dodge
            // planned for the car would be missing from the simulation.
            // (A leading car's deferred double jump is this press, not another.)
            let other_dodge = self.pending_dodges.iter().any(|d| d.player == player)
                || self
                    .deferred_dodges
                    .iter()
                    .any(|d| d.player == player && !(d.life == car.life && d.from > 0));
            if other_dodge {
                return None;
            }
            let held_start = state.prev_controls().jump;
            let start_k = u64::from(held_start);
            if start_k >= update {
                return None;
            }
            let pressed = |c: &mut CarControls, step: u64, k: u64| {
                if state.is_jumping && step < k {
                    c.jump = true;
                } else {
                    c.jump = step == k + 1;
                }
                if c.jump && step == k + 1 {
                    let (pitch, yaw) = match kind {
                        EarlyKind::Dodge { pitch, yaw } => (pitch, yaw),
                        _ => (0.0, 0.0),
                    };
                    (c.pitch, c.yaw, c.roll) = (pitch, yaw, 0.0);
                }
            };
            // The rule confirmed is a timing too: `None` would read as an update that does not show it.
            // Compare against no-press so a leading car's pre-dodge update never falsely triggers a press.
            let mut target = UpdateTarget::new(update, p1, v1, car, switches);
            target.leads = self.leads(car.life);
            let no_press = |c: &mut CarControls, _step: u64, _k: u64| {
                c.jump = state.is_jumping && held_start;
            };
            let (_, no_press_cost) = self.best_by_simulation(slot, &target, 0..1, 0, no_press);
            let default_k = rule.max(start_k).min(update - 1);
            let (k, cost) =
                self.best_by_simulation(slot, &target, start_k..update, default_k, pressed);
            let accepted = if wheels_contact && allow_wheels_contact {
                cost < 25.0 && cost < no_press_cost * 0.5 && cost < no_press_cost - 5.0
            } else {
                cost < 10.0 && cost < no_press_cost - 2.0
            };
            return accepted.then_some(k);
        }
        let [x, y, z, w] = rotation.value;
        let end = glam::Mat3A::from_quat(glam::Quat::from_xyzw(x, y, z, w).normalize());
        let n = update as f32;
        let seconds = n / 120.0;
        let change = v1 - state.phys.vel;
        let impulse = match kind {
            EarlyKind::DoubleJump => {
                DOUBLE_JUMP * (state.phys.rot_mat.z_axis + end.z_axis).normalize_or_zero()
            }
            EarlyKind::Dodge { .. } => {
                let forward = (state.phys.rot_mat.x_axis + end.x_axis).normalize_or_zero();
                let throttle = if controls.boost {
                    BOOST + AIR_THROTTLE
                } else {
                    controls.throttle.clamp(-1.0, 1.0) * AIR_THROTTLE
                };
                let steady = glam::Vec3A::new(0.0, 0.0, -650.0) + throttle * forward;
                // The dodge impulse lies in the ground plane.
                (change - steady * seconds).with_z(0.0)
            }
            EarlyKind::Jump => return None,
        };
        // A dodge without a direction has no impulse.
        if impulse.length() < 250.0 {
            return None;
        }
        let offset =
            (p1 - state.phys.pos) * 120.0 - ((n - 1.0) * state.phys.vel + (n + 1.0) * v1) / 2.0;
        let steps = offset.dot(impulse) / impulse.length_squared();
        let k = (n - 1.0) / 2.0 - steps;
        // The part of the offset one impulse does not explain (UU/s, one tick of the impulse is |J|).
        let rest = (offset - steps * impulse).length();
        if !(-0.6..=n - 0.4).contains(&k) || rest > 0.5 * impulse.length() {
            return None;
        }
        Some((k.round().max(0.0) as u64).min(update - 1))
    }

    /// Whether the car shows its controls ahead of their effect: its control shift is at least `LEAD_MIN_SHIFT`
    /// now and was in most of its frames so far.
    fn leads(&self, life: CarLife) -> bool {
        // The votes first: most cars fail them, and each question is recorded for the resimulation.
        self.lead_votes
            .get(&life)
            .is_some_and(|&(lead, all)| 2 * lead > all)
            && self
                .inference
                .control_shift(life)
                .is_some_and(|s| s >= LEAD_MIN_SHIFT)
    }

    /// Whether the car in `slot` can touch the ball or another car in the next `ticks`: unless the distance at the
    /// start less how far each can move (its speed at the start, and the car's at the update `v1`, plus gravity on
    /// the ball and boost on another car) keeps them apart by their bounding spheres (the hitbox's half diagonal plus
    /// its offset, the ball's radius), a copy of the arena is stepped with the controls held, and the car may touch
    /// if on any tick its hitbox comes within 15 UU of the ball or its bounding sphere within 10 UU of another car's.
    fn may_touch(&self, slot: usize, v1: glam::Vec3A, ticks: u64) -> bool {
        const BALL_RADIUS: f32 = 91.25;
        const MARGIN: f32 = 10.0;
        let seconds = ticks as f32 / 120.0;
        let radius = |slot: usize| {
            let config = &self.arena.get_car_info(slot).config;
            config.hitbox_size().length() * 0.5 + config.hitbox_pos_offset().length()
        };
        let state = self.arena.get_car_state(slot);
        let reach = radius(slot) + state.phys.vel.length().max(v1.length()) * seconds + MARGIN;
        let others: Vec<usize> = (0..self.players.len())
            .filter(|&other| {
                let o = self.arena.get_car_state(other);
                other != slot
                    && !o.is_demoed
                    && (o.phys.pos - state.phys.pos).length()
                        < reach + radius(other) + (o.phys.vel.length() + 1100.0 * seconds) * seconds
            })
            .collect();
        let ball = self.arena.get_ball_state().phys;
        let ball_reach = BALL_RADIUS + (ball.vel.length() + 650.0 * seconds) * seconds;
        let near_ball = (state.phys.pos - ball.pos).length() < reach + ball_reach;
        if others.is_empty() && !near_ball {
            return false;
        }
        let config = self.arena.get_car_info(slot).config;
        let touches = |arena: &Arena| {
            let car = arena.get_car_state(slot).phys;
            let local = car.rot_mat.transpose() * (arena.get_ball_state().phys.pos - car.pos)
                - config.hitbox_pos_offset();
            let q = local.abs() - config.hitbox_size() * 0.5;
            let ball_gap =
                q.max(glam::Vec3A::ZERO).length() + q.max_element().min(0.0) - BALL_RADIUS;
            (near_ball && ball_gap < 15.0)
                || others.iter().any(|&other| {
                    (arena.get_car_state(other).phys.pos - car.pos).length()
                        < radius(slot) + radius(other) + MARGIN
                })
        };
        let mut copy = self.arena.clone();
        for _ in 0..ticks {
            if touches(&copy) {
                return true;
            }
            copy.step_tick();
        }
        touches(&copy)
    }

    /// When an airborne car's boost started or stopped in this interval. The network boost switches in the air only
    /// at the car's update; the update's velocity shows when it did: from the interval's start to the update, the
    /// forward velocity changes by the boost (991.7 UU/s^2, with the air throttle at 1, 66.7) on the boosting ticks
    /// and by the air throttle on the others, beside gravity. The forward direction is the mean of the car's at the
    /// start and at the update. A car that can touch the ball or another car in the interval (`may_touch`), whose
    /// update holds the contact too, or near the speed limit (2,200 UU/s), is timed by simulation instead
    /// (`switch_by_simulation`). Not for a car with a wheel on a surface or without boost.
    fn plan_air_boost(
        &mut self,
        cars: &[&'a NetworkCar],
        f: usize,
        span: u64,
        gap: u64,
        switches: &[(u64, &'a NetworkCar)],
    ) {
        const BOOST: f32 = 2975.0 / 3.0;
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        let start = self.arena.tick_count();
        let frame = FrameIndex(f as u32);
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            if created != car.life.created {
                continue;
            }
            if self.leads(car.life) {
                continue;
            }
            // A ground schedule or active span air-boost schedule already owns boost for this interval.
            if self
                .ground_schedules
                .iter()
                .any(|(p, s)| *p == player && s.end_tick > start && !s.jump_only)
                || self
                    .air_boost_schedules
                    .iter()
                    .any(|s| s.player == player && s.end_tick > start)
            {
                continue;
            }
            let slot = player.get();
            let state = *self.arena.get_car_state(slot);
            let controls = *self.arena.get_car_controls(slot);
            let Some(counter) = car
                .inputs
                .boost_active_raw
                .as_ref()
                .filter(|v| v.frame == frame)
            else {
                continue;
            };
            let boost = counter.value % 2 == 1;
            let (Some(velocity), Some(rotation)) = (
                car.body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame),
                car.body.rotation.as_ref().filter(|v| v.frame == frame),
            ) else {
                continue;
            };
            let v1 = glam::Vec3A::from(velocity.value);
            if boost == controls.boost
                || state.is_on_ground()
                || state.wheels_with_contact().iter().any(Option::is_some)
                || state.is_demoed
                || state.boost <= 1.0
            {
                continue;
            }
            let update = span - self.car_ticks(car, f, true, gap).min(span);
            if update < 2 {
                continue;
            }
            // Near the speed limit RocketSim scales the velocity back to 2,300 UU/s, and the boost shows only in
            // its direction: simulated too.
            let near_limit = state.phys.vel.length() > 2200.0 || v1.length() > 2200.0;
            if near_limit || self.may_touch(slot, v1, update) {
                // A press planned for the car would be missing from the simulation.
                if self.plans_dodge(player) || self.early_presses.iter().any(|p| p.player == player)
                {
                    continue;
                }
                let Some(position) = car.body.position.as_ref().filter(|p| p.frame == frame) else {
                    continue;
                };
                let position = glam::Vec3A::from(position.value);
                let target = UpdateTarget::new(update, position, v1, car, switches);
                let switched =
                    |c: &mut CarControls, step: u64, k: u64| c.boost = boost == (step > k);
                if let Some(k) =
                    self.switch_by_simulation(slot, &target, 0..update, update, switched)
                {
                    self.air_boost.push((start + k + 1, slot, boost));
                    self.diagnostics.air_boost_switches += 1;
                }
                continue;
            }
            let [x, y, z, w] = rotation.value;
            let end_forward =
                glam::Mat3A::from_quat(glam::Quat::from_xyzw(x, y, z, w).normalize()).x_axis;
            let forward = (state.phys.rot_mat.x_axis + end_forward).normalize_or_zero();
            let n = update as f32;
            let seconds = n / 120.0;
            let change = v1 - state.phys.vel - glam::Vec3A::new(0.0, 0.0, -650.0) * seconds;
            let throttle = controls.throttle.clamp(-1.0, 1.0);
            // Forward change (UU/s) = (k * (BOOST + AIR_THROTTLE) + (n - k) * throttle * AIR_THROTTLE) / 120.
            let per_tick = BOOST + AIR_THROTTLE - throttle * AIR_THROTTLE;
            let k = ((change.dot(forward) * 120.0 - n * throttle * AIR_THROTTLE) / per_tick)
                .round()
                .clamp(0.0, n) as u64;
            // Boost on for the last `k` ticks before the update, or off after the first `k` (at least RocketSim's
            // 0.1 s once begun, which it enforces itself).
            let switch = if boost { update - k } else { k };
            if switch >= update {
                continue;
            }
            self.air_boost.push((start + switch + 1, slot, boost));
            self.diagnostics.air_boost_switches += 1;
        }
    }

    /// When an airborne car's throttle changed in this interval. In the air the throttle switches only at the car's
    /// update; without boost the throttle pushes the car forward by 66.7 UU/s^2 times its value, so the forward
    /// velocity change to the update, beside gravity, shows how many ticks had the old value. Not for a car with a
    /// wheel on a surface or that can touch the ball or another car in the interval (`may_touch`: the throttle's
    /// force is too small to time beside a contact), near the speed limit, boosting or switching its boost, with a
    /// planned press, flipping, or for a change of less than 0.5.
    fn plan_air_throttle(&mut self, cars: &[&'a NetworkCar], f: usize, span: u64, gap: u64) {
        const AIR_THROTTLE: f32 = 200.0 / 3.0;
        let start = self.arena.tick_count();
        let frame = FrameIndex(f as u32);
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            if created != car.life.created {
                continue;
            }
            if self.leads(car.life) {
                continue;
            }
            // A ground schedule or active span air-throttle/boost schedule already owns throttle for this interval.
            if self
                .ground_schedules
                .iter()
                .any(|(p, s)| *p == player && s.end_tick > start && !s.jump_only)
                || self
                    .air_boost_schedules
                    .iter()
                    .any(|s| s.player == player && s.end_tick > start)
                || self
                    .air_throttle_schedules
                    .iter()
                    .any(|s| s.player == player && s.end_tick > start)
            {
                continue;
            }
            let slot = player.get();
            let state = *self.arena.get_car_state(slot);
            let controls = *self.arena.get_car_controls(slot);
            let (Some(velocity), Some(rotation)) = (
                car.body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame),
                car.body.rotation.as_ref().filter(|v| v.frame == frame),
            ) else {
                continue;
            };
            let next = updates::network_controls(car);
            let old = controls.throttle.clamp(-1.0, 1.0);
            let new = next.throttle.clamp(-1.0, 1.0);
            let v1 = glam::Vec3A::from(velocity.value);
            if (new - old).abs() < 0.5
                || next.boost
                || controls.boost
                || state.is_boosting
                || state.is_flipping
                || state.is_on_ground()
                || state.wheels_with_contact().iter().any(Option::is_some)
                || state.is_demoed
                || state.phys.vel.length() > 2200.0
                || v1.length() > 2200.0
                || self.early_presses.iter().any(|p| p.player == player)
                || self.air_boost.iter().any(|b| b.1 == slot)
            {
                continue;
            }
            let update = span - self.car_ticks(car, f, true, gap).min(span);
            if update < 2 || self.may_touch(slot, v1, update) {
                continue;
            }
            let [x, y, z, w] = rotation.value;
            let end_forward =
                glam::Mat3A::from_quat(glam::Quat::from_xyzw(x, y, z, w).normalize()).x_axis;
            let forward = (state.phys.rot_mat.x_axis + end_forward).normalize_or_zero();
            let n = update as f32;
            let change = v1 - state.phys.vel - glam::Vec3A::new(0.0, 0.0, -650.0) * n / 120.0;
            // Forward change (UU/s) = (k * old + (n - k) * new) * AIR_THROTTLE / 120.
            let k = ((change.dot(forward) * 120.0 / AIR_THROTTLE - n * new) / (old - new))
                .round()
                .clamp(0.0, n) as u64;
            if k >= update {
                continue;
            }
            self.air_throttle.push((start + k + 1, slot, next.throttle));
            self.diagnostics.air_throttle_switches += 1;
        }
    }

    /// When an airborne car's held jump was released in this interval. The jump counter turns even when the jump
    /// ends (released, or at RocketSim's 24-tick limit), and the release was applied at the car's update; the
    /// update's velocity shows how many of the interval's ticks the jump force (1,458.3 UU/s^2 along the car's up
    /// axis) still pushed: the velocity along that axis (the mean of the car's at the interval's start and at the
    /// update) changes by it beside gravity; boost and air throttle push along the forward axis, across it. A car
    /// with a wheel on a surface at the start (a jump a few ticks old, whose suspension still pushes) or that can
    /// touch the ball or another car in the interval (`may_touch`) is timed by simulation instead
    /// (`switch_by_simulation`). A release at the limit, or one the evidence puts at the update, is left as it
    /// was.
    fn plan_jump_release(
        &mut self,
        cars: &[&'a NetworkCar],
        f: usize,
        span: u64,
        gap: u64,
        switches: &[(u64, &'a NetworkCar)],
    ) {
        const HOLD: f32 = 4375.0 / 3.0;
        const MIN_TICKS: u32 = 3;
        const MAX_TICKS: u32 = 24;
        let start = self.arena.tick_count();
        let frame = FrameIndex(f as u32);
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            if created != car.life.created {
                continue;
            }
            let slot = player.get();
            let state = *self.arena.get_car_state(slot);
            let controls = *self.arena.get_car_controls(slot);
            if !controls.jump || !state.is_jumping || state.is_demoed {
                continue;
            }
            let leads = self.leads(car.life);
            let update = span - self.car_ticks(car, f, true, gap).min(span);
            let released = car.inputs.jump_active_raw.as_ref().is_some_and(|v| {
                v.value % 2 == 0
                    && (v.frame == frame
                        || (leads && frame.get().saturating_sub(v.frame.get()) <= 20)
                        || (!leads
                            && update >= 3
                            && frame.get().saturating_sub(v.frame.get()) <= 16))
            });
            let (Some(velocity), Some(rotation)) = (
                car.body
                    .linear_velocity
                    .as_ref()
                    .filter(|v| v.frame == frame),
                car.body.rotation.as_ref().filter(|v| v.frame == frame),
            ) else {
                continue;
            };
            if !released {
                continue;
            }
            // A ground schedule that sets the jump writes it on every tick: the release would be pressed again.
            if self.ground_schedules.iter().any(|(p, s)| {
                *p == player
                    && s.end_tick > start
                    && (s.jump_only || s.entries.iter().any(|e| e.5.is_some()))
            }) || self
                .pending_dodges
                .iter()
                .any(|d| d.player == player && d.hold_until.is_some_and(|h| h > start))
            {
                continue;
            }
            // Only skip jump-release timing when a dodge or double jump is actually planned in this interval
            // (a future deferred dodge must not keep jump held across earlier intervals).
            let press_in_interval = self
                .pending_dodges
                .iter()
                .any(|d| d.player == player && d.start_tick <= start + update)
                || self
                    .deferred_dodges
                    .iter()
                    .any(|d| d.player == player && d.from <= start + update)
                || self
                    .early_presses
                    .iter()
                    .any(|p| p.player == player && p.tick <= start + update);
            if leads && press_in_interval {
                continue;
            }
            // The ticks the jump can still push before RocketSim's limit, and the ones it must.
            let left = u64::from(MAX_TICKS.saturating_sub(state.jump_ticks));
            let least = u64::from(MIN_TICKS.saturating_sub(state.jump_ticks));
            if update < 1 || left == 0 {
                continue;
            }
            let v1 = glam::Vec3A::from(velocity.value);
            let on_surface =
                state.is_on_ground() || state.wheels_with_contact().iter().any(Option::is_some);
            if on_surface || self.may_touch(slot, v1, update) {
                // Any active jump-setting ground schedule was already skipped above; throttle/steer-only
                // ground schedules are replayed inside `best_by_simulation`. A press or boost switch
                // planned for the car would still be missing from the simulation.
                if press_in_interval || self.air_boost.iter().any(|b| b.1 == slot) {
                    continue;
                }
                let Some(position) = car.body.position.as_ref().filter(|p| p.frame == frame) else {
                    continue;
                };
                let position = glam::Vec3A::from(position.value);
                let mut target = UpdateTarget::new(update, position, v1, car, switches);
                target.leads = leads;
                let last = update.min(left);
                let held = |c: &mut CarControls, step: u64, k: u64| c.jump = step <= k;
                if let Some(k) = self.switch_by_simulation(slot, &target, least..last, update, held)
                {
                    self.jump_releases.push((start + k + 1, slot));
                    if leads {
                        self.lead_releases.retain(|&(_, s)| s != slot);
                    }
                    self.diagnostics.jump_releases_timed += 1;
                } else if leads {
                    // Simulation did not prefer an early release in this interval: keep `lead_releases` from
                    // cutting the hold short inside it.
                    self.lead_releases
                        .retain(|&(t, s)| s != slot || t > start + update);
                }
                continue;
            }
            let [x, y, z, w] = rotation.value;
            let end_up =
                glam::Mat3A::from_quat(glam::Quat::from_xyzw(x, y, z, w).normalize()).z_axis;
            let up = (state.phys.rot_mat.z_axis + end_up).normalize_or_zero();
            // The jump must push past this update: no release in the interval (`clamp` needs `least <= n`).
            if least >= update {
                if leads {
                    self.lead_releases
                        .retain(|&(t, s)| s != slot || t > start + update);
                }
                continue;
            }
            let n = update as f32;
            let change = (glam::Vec3A::from(velocity.value) - state.phys.vel).dot(up);
            // Along `up`: change (UU/s) = (k * HOLD - n * 650 * up.z) / 120.
            let k = ((change * 120.0 + n * 650.0 * up.z) / HOLD)
                .round()
                .clamp(least as f32, n) as u64;
            if k >= update || k >= left {
                if leads {
                    // The update velocity confirms the jump pushed through this interval.
                    self.lead_releases
                        .retain(|&(t, s)| s != slot || t > start + update);
                }
                continue;
            }
            self.jump_releases.push((start + k + 1, slot));
            if leads {
                self.lead_releases.retain(|&(_, s)| s != slot);
            }
            self.diagnostics.jump_releases_timed += 1;
        }
    }

    /// The step `k` of `candidates` (a control's change after step `k`, or a press on step `k + 1`) whose
    /// simulation to the car's update comes closest to it (position error plus 0.1 x velocity error), when it is
    /// closer than `default`'s and below 10. `set(controls, step, k)` sets the control on each step. Steps an arena
    /// copy, the car's controls held as at the start but for its network switches (in the air only the steer, as in
    /// `advance_to`) and its air schedule's pitch, yaw and roll; the other cars hold theirs.
    fn switch_by_simulation(
        &self,
        slot: usize,
        target: &UpdateTarget,
        candidates: std::ops::Range<u64>,
        default: u64,
        set: impl Fn(&mut CarControls, u64, u64),
    ) -> Option<u64> {
        let (k, cost) = self.best_by_simulation(slot, target, candidates, default, set);
        // A best change that still misses the update by 10 or more (an update that puts the car back at rest on
        // the ground, say) is no evidence of when it happened.
        (k != default && cost < 10.0).then_some(k)
    }

    /// The step of `candidates` or `default` whose simulation comes closest to the update, and its cost
    /// (`switch_by_simulation`); `default` unless another is strictly better.
    fn best_by_simulation(
        &self,
        slot: usize,
        target: &UpdateTarget,
        candidates: std::ops::Range<u64>,
        default: u64,
        set: impl Fn(&mut CarControls, u64, u64),
    ) -> (u64, f32) {
        let start = self.arena.tick_count();
        let update = target.update;
        // The last schedule wins, as in `step`.
        let schedule = self
            .air_schedules
            .iter()
            .rev()
            .find(|s| s.player.get() == slot && s.end_tick > start);
        let ground_schedule = self
            .ground_schedules
            .iter()
            .rev()
            .find(|(p, s)| p.get() == slot && s.end_tick > start && !s.jump_only);
        let cost = |k: u64| {
            let mut copy = self.arena.clone();
            for step in 1..=update {
                let mut controls = *copy.get_car_controls(slot);
                for &(_, next) in target.switches.iter().filter(|(at, _)| step == at + 1) {
                    controls.steer = next.steer;
                    controls.handbrake = next.handbrake;
                    if copy.get_car_state(slot).is_on_ground() {
                        controls.throttle = next.throttle;
                        controls.boost = next.boost;
                    } else if target.leads {
                        controls.throttle = next.throttle;
                        controls.boost = next.boost;
                        if self
                            .control_sources
                            .get(slot)
                            .is_some_and(|s| s.0 == AirControlSource::Steer)
                        {
                            (controls.yaw, controls.roll) = if next.handbrake {
                                (0.0, next.steer)
                            } else {
                                (next.steer, 0.0)
                            };
                        }
                    }
                }
                if let Some((_, gs)) = ground_schedule
                    && gs.end_tick >= start + step
                    && let Some(entry) = gs.entries.iter().rev().find(|e| e.0 <= start + step)
                {
                    controls.throttle = entry.1;
                    controls.steer = entry.2;
                    controls.handbrake = entry.3;
                    controls.boost = entry.4;
                }
                if let Some(schedule) = schedule
                    && schedule.end_tick >= start + step
                    && let Some(&(_, air)) =
                        schedule.entries.iter().rev().find(|e| e.0 <= start + step)
                {
                    controls.pitch = air.pitch;
                    controls.yaw = air.yaw;
                    controls.roll = air.roll;
                }
                set(&mut controls, step, k);
                copy.set_car_controls(slot, controls);
                copy.step_tick();
            }
            let phys = copy.get_car_state(slot).phys;
            (phys.pos - target.position).length() + 0.1 * (phys.vel - target.velocity).length()
        };
        let mut best = (default, cost(default));
        for k in candidates.filter(|&k| k != default) {
            let c = cost(k);
            if c < best.1 - 1e-4 {
                best = (k, c);
            }
        }
        best
    }

    /// When a car that shows its controls ahead of their effect (`leads`) releases a held jump: its control shift
    /// after the midpoint-rule switch of the frame whose jump counter turned even, held across the updates until
    /// then (`lead_releases`). RocketSim ends the jump's force at its 24-tick limit itself.
    fn plan_lead_releases(&mut self, cars: &[&'a NetworkCar], f: usize, gap: u64) {
        let start = self.arena.tick_count();
        let frame = FrameIndex(f as u32);
        for &car in cars {
            let Some(&(player, created)) = self.players.by_actor.get(&car.life.actor) else {
                continue;
            };
            if created != car.life.created || !self.leads(car.life) {
                continue;
            }
            let slot = player.get();
            let state = self.arena.get_car_state(slot);
            let released = car
                .inputs
                .jump_active_raw
                .as_ref()
                .is_some_and(|v| v.frame == frame && v.value % 2 == 0);
            if !released
                || !self.arena.get_car_controls(slot).jump
                || !state.is_jumping
                || state.is_demoed
            {
                continue;
            }
            let Some(shift) = self.inference.control_shift(car.life) else {
                continue;
            };
            let at = (gap / 2).saturating_sub(2) + shift as u64;
            self.lead_releases.retain(|&(_, s)| s != slot);
            self.lead_releases.push((start + at + 1, slot));
        }
    }

    /// Releases the held jumps of leading cars due at `sim_tick` (`lead_releases`).
    fn release_lead_jumps(&mut self, sim_tick: u64) {
        for i in 0..self.lead_releases.len() {
            let (tick, slot) = self.lead_releases[i];
            if sim_tick == tick {
                let mut controls = *self.arena.get_car_controls(slot);
                if controls.jump && self.arena.get_car_state(slot).prev_controls().jump {
                    controls.jump = false;
                    self.arena.set_car_controls(slot, controls);
                }
            }
        }
        self.lead_releases.retain(|&(tick, _)| tick > sim_tick);
    }

    /// Releases the jumps due at `sim_tick` (`plan_jump_release`), unless the jump was already released: a jump
    /// down now is then a new press (a dodge's).
    fn release_jumps(&mut self, sim_tick: u64) {
        for i in 0..self.jump_releases.len() {
            let (tick, slot) = self.jump_releases[i];
            if sim_tick == tick {
                let mut controls = *self.arena.get_car_controls(slot);
                if controls.jump && self.arena.get_car_state(slot).prev_controls().jump {
                    controls.jump = false;
                    self.arena.set_car_controls(slot, controls);
                }
            }
        }
    }

    /// Applies the throttle switches in the air due at `sim_tick` (`plan_air_throttle`).
    fn switch_air_throttle(&mut self, sim_tick: u64) {
        for i in 0..self.air_throttle.len() {
            let (tick, slot, throttle) = self.air_throttle[i];
            if tick == sim_tick && !self.arena.get_car_state(slot).is_on_ground() {
                let mut controls = *self.arena.get_car_controls(slot);
                controls.throttle = throttle;
                self.arena.set_car_controls(slot, controls);
            }
        }
    }

    /// Applies the boost switches in the air due at `sim_tick` (`plan_air_boost`).
    fn switch_air_boost(&mut self, sim_tick: u64) {
        for i in 0..self.air_boost.len() {
            let (tick, slot, boost) = self.air_boost[i];
            if tick == sim_tick && !self.arena.get_car_state(slot).is_on_ground() {
                let mut controls = *self.arena.get_car_controls(slot);
                controls.boost = boost;
                self.arena.set_car_controls(slot, controls);
            }
        }
    }

    /// Applies the early presses due at `sim_tick`: the press (released the tick before), and a jump held from
    /// its press to the update.
    fn press_early(&mut self, sim_tick: u64) {
        for i in 0..self.early_presses.len() {
            let press = self.early_presses[i];
            let slot = press.player.get();
            let state = *self.arena.get_car_state(slot);
            let mut controls = *self.arena.get_car_controls(slot);
            if sim_tick + 1 == press.tick {
                controls.jump = false;
                self.arena.set_car_controls(slot, controls);
            } else if sim_tick == press.tick {
                let ready = match press.kind {
                    EarlyKind::Jump => state.is_on_ground() && !state.has_jumped,
                    EarlyKind::DoubleJump => {
                        !state.is_on_ground() && !state.has_double_jumped && !state.has_flipped
                    }
                    EarlyKind::Dodge { .. } => !state.is_on_ground() && !state.has_flipped,
                };
                if ready && press.kind != EarlyKind::Jump && state.prev_controls().jump {
                    // The jump is still held: release now, press a tick later.
                    controls.jump = false;
                    self.arena.set_car_controls(slot, controls);
                    self.early_presses[i].tick += 1;
                    continue;
                }
                if !ready {
                    continue;
                }
                controls.jump = true;
                if let EarlyKind::Dodge { pitch, yaw } = press.kind {
                    controls.pitch = pitch;
                    controls.yaw = yaw;
                    // The dodge direction is (-pitch, yaw + roll): a roll left over would turn it.
                    controls.roll = 0.0;
                } else if press.kind == EarlyKind::DoubleJump {
                    // A jump press with no direction is RocketSim's double jump.
                    (controls.pitch, controls.yaw, controls.roll) = (0.0, 0.0, 0.0);
                }
                self.arena.set_car_controls(slot, controls);
                sources(&mut self.control_sources, slot).0 = AirControlSource::Press;
                self.early_presses[i].applied = true;
                if press.kind != EarlyKind::Jump {
                    self.action_presses.insert(slot);
                }
            } else if press.applied
                && press.kind == EarlyKind::Jump
                && sim_tick > press.tick
                && sim_tick <= press.update_tick
            {
                controls.jump = true;
                self.arena.set_car_controls(slot, controls);
            } else if press.applied && sim_tick == press.tick + 1 && press.kind != EarlyKind::Jump {
                controls.jump = false;
                self.arena.set_car_controls(slot, controls);
            }
        }
    }

    /// Presses the deferred dodges whose car is airborne and has not flipped (released the tick before when jump is
    /// still held); drops those past their time.
    fn press_deferred(&mut self, sim_tick: u64) {
        self.deferred_dodges.retain(|d| d.until >= sim_tick);
        let mut done = Vec::new();
        for (i, dodge) in self.deferred_dodges.iter().enumerate() {
            if sim_tick < dodge.from {
                continue;
            }
            let slot = dodge.player.get();
            let state = *self.arena.get_car_state(slot);
            if state.is_on_ground() || state.has_flipped || state.is_demoed {
                continue;
            }
            if dodge.pitch == 0.0 && dodge.yaw == 0.0 && state.has_double_jumped {
                // A double jump the simulation already has: pressing again would read as a missed flip reset.
                done.push(i);
                continue;
            }
            let mut controls = *self.arena.get_car_controls(slot);
            if state.prev_controls().jump {
                controls.jump = false;
                self.arena.set_car_controls(slot, controls);
                continue;
            }
            if !state.has_jumped {
                // Airborne without a jump the simulation saw (its update came after the counter): the jump happened.
                self.arena.edit_car_state(slot, |s| {
                    s.has_jumped = true;
                });
            }
            controls.jump = true;
            controls.pitch = dodge.pitch;
            controls.yaw = dodge.yaw;
            // The dodge direction is (-pitch, yaw + roll): a roll left over would turn it.
            controls.roll = 0.0;
            self.arena.set_car_controls(slot, controls);
            sources(&mut self.control_sources, slot).0 = AirControlSource::Press;
            self.action_presses.insert(slot);
            done.push(i);
        }
        for i in done.into_iter().rev() {
            self.deferred_dodges.remove(i);
        }
    }

    /// Records the current tick's state with the controls about to be applied.
    fn record_tick(&mut self) {
        let slots = self.players.len();
        let cars = (0..slots)
            .map(|slot| {
                let mut car = *self.arena.get_car_state(slot);
                car.controls = *self.arena.get_car_controls(slot);
                if u8::try_from(slot)
                    .is_ok_and(|p| self.holds.spawning.contains_key(&PlayerIndex(p)))
                {
                    car.is_demoed = false;
                    car.demo_respawn_timer = 0.0;
                }
                car
            })
            .collect();
        let control_sources = (0..slots)
            .map(|slot| *sources(&mut self.control_sources, slot))
            .collect();
        self.stepped.push(TickRecord {
            sim_tick: self.arena.tick_count(),
            ball: *self.arena.get_ball_state(),
            cars,
            control_sources,
        });
    }

    /// The ground schedules' controls at `sim_tick`; from its press tick a pending dodge drives the car.
    fn drive_ground_schedules(&mut self, sim_tick: u64) {
        for (player, schedule) in &self.ground_schedules {
            if self
                .pending_dodges
                .iter()
                .any(|dodge| dodge.player == *player && sim_tick >= dodge.start_tick)
            {
                continue;
            }
            let Some(entry) = schedule.entries.iter().rev().find(|e| e.0 <= sim_tick) else {
                continue;
            };
            let slot = player.get();
            let state = self.arena.get_car_state(slot);
            let mut controls = *self.arena.get_car_controls(slot);
            // Once airborne, a ground jump schedule may only continue an already-held jump, never start
            // a rising edge that RocketSim would interpret as a phantom double jump or flip.
            let safe_jump = |j: bool| {
                if j && !state.is_on_ground() && (!state.is_jumping || !state.prev_controls().jump)
                {
                    false
                } else {
                    j
                }
            };
            if schedule.jump_only {
                controls.jump = entry.5.map(safe_jump).unwrap_or(controls.jump);
                self.arena.set_car_controls(slot, controls);
                continue;
            }
            controls.throttle = entry.1;
            controls.steer = entry.2;
            controls.handbrake = entry.3;
            controls.boost = entry.4;
            if let Some(jump) = entry.5 {
                controls.jump = safe_jump(jump);
            }
            self.arena.set_car_controls(slot, controls);
            sources(&mut self.control_sources, slot).1 = GroundControlSource::Schedule;
        }
    }

    /// The pending dodges at `sim_tick`: jump released before the press (so the press is a new edge), jump with
    /// the direction on the press tick, then the pitch cancel. An air schedule solved around the dodge owns the
    /// controls except on the press tick.
    fn press_dodges(&mut self, sim_tick: u64) {
        let mut deferred = Vec::new();
        let mut pressed = Vec::new();
        // A press while the jump is still held (a takeoff jump held into the dodge's first tick) would not be a
        // press: release now and press a tick later.
        for dodge in &mut self.pending_dodges {
            if sim_tick == dodge.start_tick
                && self
                    .arena
                    .get_car_state(dodge.player.get())
                    .prev_controls()
                    .jump
                && !self.arena.get_car_state(dodge.player.get()).is_on_ground()
            {
                dodge.start_tick += 1;
                dodge.end_tick = dodge.end_tick.max(dodge.start_tick);
                let mut controls = *self.arena.get_car_controls(dodge.player.get());
                controls.jump = false;
                self.arena.set_car_controls(dodge.player.get(), controls);
            }
        }
        for dodge in &self.pending_dodges {
            let slot = dodge.player.get();
            if sim_tick == dodge.start_tick && self.arena.get_car_state(slot).is_on_ground() {
                // The car is not yet airborne (its takeoff can reach the updates after the counters): pressing now
                // would jump, not dodge. The dodge waits for the car to leave the ground.
                deferred.push(DeferredDodge {
                    player: dodge.player,
                    life: dodge.life,
                    pitch: dodge.pitch,
                    yaw: dodge.yaw,
                    from: 0,
                    until: sim_tick + 60,
                });
                continue;
            }
            let keep_hold = dodge.hold_until.is_some_and(|h| sim_tick <= h)
                && sim_tick + 1 < dodge.start_tick
                && {
                    let st = self.arena.get_car_state(slot);
                    st.is_jumping && st.jump_ticks < 24 && st.prev_controls().jump
                };
            if sim_tick != dodge.start_tick
                && self.air_schedules.iter().any(|s| s.player == dodge.player)
            {
                if sim_tick < dodge.start_tick {
                    let mut current = *self.arena.get_car_controls(slot);
                    current.jump = keep_hold;
                    self.arena.set_car_controls(slot, current);
                }
                continue;
            }
            // The air controls from the plan; throttle, steer, boost and handbrake as the car's switches have them
            // (a boost switch timed inside the plan).
            let current = *self.arena.get_car_controls(slot);
            let mut controls = CarControls {
                throttle: current.throttle,
                steer: current.steer,
                boost: current.boost,
                handbrake: current.handbrake,
                ..dodge.base
            };
            controls.jump = keep_hold;
            if sim_tick < dodge.start_tick {
                // A ground schedule of the same car sets the jump input itself.
                if !self
                    .ground_schedules
                    .iter()
                    .any(|(p, _)| *p == dodge.player)
                {
                    self.arena.set_car_controls(slot, controls);
                    *sources(&mut self.control_sources, slot) =
                        (AirControlSource::Dodge, GroundControlSource::Dodge);
                }
            } else if sim_tick == dodge.start_tick {
                if self.arena.get_car_state(slot).is_flipping {
                    continue;
                }
                controls.jump = true;
                controls.pitch = dodge.pitch;
                controls.yaw = dodge.yaw;
                // The dodge direction is (-pitch, yaw + roll): a roll left in `base` would turn it.
                controls.roll = 0.0;
                self.arena.set_car_controls(slot, controls);
                pressed.push(slot);
                *sources(&mut self.control_sources, slot) =
                    (AirControlSource::Dodge, GroundControlSource::Dodge);
            } else {
                let sign = self.arena.get_car_state(slot).flip_rel_torque.y.signum();
                controls.pitch = dodge.cancel * sign;
                self.arena.set_car_controls(slot, controls);
                *sources(&mut self.control_sources, slot) =
                    (AirControlSource::Dodge, GroundControlSource::Dodge);
            }
        }
        self.deferred_dodges.extend(deferred);
        self.action_presses.extend(pressed);
    }

    fn update_ball(&mut self, ctx: &mut FrameContext, body: &crate::decode::NetworkBody) {
        let mut ball = *self.arena.get_ball_state();
        if ctx.simulated && self.ball_initialized {
            ctx.predictions.push(Prediction {
                car: None,
                phys: ball.phys,
                is_on_ground: None,
            });
        }
        let mut applied =
            updates::apply_update(&mut ball.phys, body, ctx.index, !self.ball_initialized);
        if let Some(changed) = updates::zero_sleeping_velocity(&mut ball.phys, body, ctx.index) {
            applied |= changed;
            ctx.sleeping_velocity_zeroed.push(None);
            self.diagnostics.sleeping_ball_updates += 1;
        }
        if applied {
            self.arena.set_ball_state(ball);
        }
        self.ball_initialized = true;
    }

    fn output(
        &mut self,
        frame: &NetworkFrame,
        ctx: FrameContext,
        replay_tick: u64,
        events: Vec<SimEvent>,
        applied_ticks: Vec<AppliedTick>,
    ) -> SimulatedFrame {
        // Sim ticks to the replay timeline: the offset at the end of this frame.
        let offset = replay_tick as i64 - self.arena.tick_count() as i64;
        let fitted = ctx
            .fitted
            .iter()
            .map(|&(player, tick, kind)| FittedInput {
                player,
                replay_tick: (tick as i64 + offset).max(0) as u64,
                kind,
            })
            .collect();
        let mut state = self.arena.get_arena_state();
        // A car held out of collisions on its spawn pose is not demolished.
        for (info, car) in state.cars.iter_mut() {
            if u8::try_from(info.idx)
                .is_ok_and(|p| self.holds.spawning.contains_key(&PlayerIndex(p)))
            {
                car.is_demoed = false;
                car.demo_respawn_timer = 0.0;
            }
        }
        let lives = frame
            .current_cars()
            .into_iter()
            .chain(frame.cars.iter().filter(|car| car.player.is_none()))
            .filter_map(|car| match self.players.by_actor.get(&car.life.actor) {
                Some(&(player, created)) if created == car.life.created => Some((player, created)),
                _ => None,
            })
            .collect();
        let pickups = frame
            .pad_records
            .iter()
            .filter(|r| !r.repeat && r.picked_up_raw != 255)
            .filter_map(|r| {
                let instigator = r.instigator_car?;
                Some(PickupMatch {
                    pad: r.pad,
                    pad_index: self.pads.index_of(r.pad),
                    player: self
                        .players
                        .by_actor
                        .get(&instigator)
                        .map(|&(player, _)| player),
                })
            })
            .collect();
        let car_players = frame
            .cars
            .iter()
            .filter_map(|car| Some((car.life.actor, self.players.index_of(car.player.as_ref()?)?)))
            .collect();
        let mut updated_players: Vec<PlayerIndex> = frame
            .current_cars()
            .into_iter()
            .filter(|car| {
                car.body
                    .position
                    .as_ref()
                    .is_some_and(|p| p.frame == frame.index)
            })
            .filter_map(|car| self.players.index_of(car.player.as_ref()?))
            .collect();
        updated_players.sort_unstable();
        updated_players.dedup();
        SimulatedFrame {
            index: frame.index,
            replay_tick,
            state,
            events,
            applied_ticks,
            sleeping_velocity_zeroed: ctx.sleeping_velocity_zeroed,
            wrecks_inferred: ctx.wrecks_inferred,
            wrecks_held: self
                .holds
                .wrecks
                .iter()
                .map(|(&player, &(_, source))| (player, source))
                .collect(),
            spawning: self.holds.spawning.keys().copied().collect(),
            car_players,
            ball_updated: frame
                .ball
                .as_ref()
                .and_then(|b| b.position.as_ref())
                .is_some_and(|p| p.frame == frame.index),
            updated_players,
            fitted,
            lives,
            pickups,
            predictions: ctx.predictions,
            control_sources: self.control_sources.clone(),
            ticks: std::mem::take(&mut self.stepped),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LEAD_MIN_SHIFT, best_kickoff_before, boost_snapshot_offset};

    #[test]
    fn best_kickoff_before_matches_unique_tick_and_rejects_ambiguous() {
        // 20 UU/s per tick acceleration from rest.
        let speeds: Vec<f32> = (1..=20).map(|k| k as f32 * 20.0).collect();
        // release=5, dt=9, w=5 -> since = 14 - before in 9..=14 (speeds 180..=280).
        // Speed 261 matches since=13 (260, err=1) vs runner-up 240/280 (err=19) -> before=1.
        assert_eq!(best_kickoff_before(&speeds, 5, 9, 5, 261.0), Some(1));
        // Exactly midway between 240 and 260 -> ambiguous (best=10, second=10 < 15) -> None.
        assert_eq!(best_kickoff_before(&speeds, 5, 9, 5, 250.0), None);
        // Way outside tolerance -> None.
        assert_eq!(best_kickoff_before(&speeds, 5, 9, 5, 50.0), None);
        // Zero-width window still accepts a close match.
        assert_eq!(best_kickoff_before(&speeds, 5, 8, 0, 263.0), Some(0));
    }

    #[test]
    fn boost_snapshot_offset_gates_and_aligns_leading_cars() {
        // Non-leading cars stay unshifted.
        assert_eq!(boost_snapshot_offset(92, LEAD_MIN_SHIFT - 1, 100, 4), None);
        assert_eq!(boost_snapshot_offset(96, 0, 100, 4), None);
        // Leading car (shift = 8): frame at tick 96 lands at 96 - 2 + 8 = 102 -> offset 2 in [100, 104].
        assert_eq!(boost_snapshot_offset(96, 8, 100, 4), Some(2));
        // Overdue earlier frame clamps to interval start (offset 0).
        assert_eq!(boost_snapshot_offset(90, 8, 100, 4), Some(0));
        // Current or future frames (tick >= 104) are strictly beyond span when shift >= LEAD_MIN_SHIFT.
        assert_eq!(boost_snapshot_offset(104, LEAD_MIN_SHIFT, 100, 4), None);
        assert_eq!(boost_snapshot_offset(108, 8, 100, 4), None);
    }

    /// Live-arena in-place mutations (`set_car_boost` and `edit_car_state`) during ticks `1..35`
    /// after kickoff must preserve RocketSim 0.4.0's `flip_clock_started == false` AND flat-ground
    /// `jump_blocked`, whereas `seed_car_state` falsely locks pitch and prematurely unblocks jumps.
    #[test]
    fn in_place_edits_preserve_unstarted_flip_clock_and_jump_blocked() {
        use glam::{Mat3A, Vec3A};
        use rocketsim::{
            Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarControls,
            CarState, DemoMode, GameMode, Team,
        };

        // 1. Ticks 1..35 after kickoff: `set_car_boost` and `edit_car_state` keep `flip_clock_started == false`.
        let make_void = || {
            let mut cfg = ArenaConfig::new(GameMode::TheVoid);
            cfg.rng_seed = Some(0);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, crate::hitbox::Hitbox::Octane.config());
            let mut start = CarState::DEFAULT;
            start.set_contact_flags(false, [false; 4]);
            start.phys.pos = Vec3A::new(0.0, 0.0, 800.0);
            start.phys.vel = Vec3A::new(400.0, 0.0, 100.0);
            start.phys.rot_mat = Mat3A::IDENTITY;
            start.phys.ang_vel = Vec3A::ZERO;
            start.flip_time = 0.0;
            start.has_flipped = false;
            start.is_flipping = false;
            arena.seed_car_state(0, start);
            arena.refresh_car_sticky_gate(0);
            arena
        };

        let mut clean = make_void();
        let mut edited = make_void();
        let mut reseeded = make_void();

        let pitch_ctrl = CarControls {
            pitch: 1.0,
            ..CarControls::default()
        };
        for tick in 1..=35 {
            clean.set_car_controls(0, pitch_ctrl);
            clean.step_tick();
            edited.set_car_controls(0, pitch_ctrl);
            edited.step_tick();
            reseeded.set_car_controls(0, pitch_ctrl);
            reseeded.step_tick();

            if tick == 4 {
                edited.set_car_boost(0, 50.0);
                let mut s = *reseeded.get_car_state(0);
                s.boost = 50.0;
                reseeded.seed_car_state(0, s);
            }
            if tick == 8 {
                let s_ed = *edited.get_car_state(0);
                edited.edit_car_state(0, |s| {
                    s.phys.vel = s_ed.phys.vel;
                });
            }
        }
        // `edited` must match `clean` pitch angular velocity bit-for-bit (pitch stayed unlocked),
        // while `reseeded` falsely turned on `flip_clock_started` at tick 4 and locked pitch!
        assert_eq!(
            edited.get_car_state(0).phys.ang_vel.y.to_bits(),
            clean.get_car_state(0).phys.ang_vel.y.to_bits()
        );
        assert!(
            edited.get_car_state(0).phys.ang_vel.y.abs() > 1.0,
            "pitch must remain unlocked after in-place edits"
        );
        assert!(
            (reseeded.get_car_state(0).phys.ang_vel.y - clean.get_car_state(0).phys.ang_vel.y)
                .abs()
                > 1.0,
            "seed_car_state should have falsely locked pitch"
        );

        // 2. Flat-ground `jump_blocked`: `set_car_boost` / `edit_car_state` preserve `jump_blocked`
        // after `has_jumped` re-arms at `GROUND_REARM_TIME` (0.0499 s), whereas `seed_car_state` clears it.
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        if !meshes.join("soccar").is_dir() {
            eprintln!("skipping Soccar jump_blocked check: local meshes missing");
            return;
        }
        crate::Meshes::load(&meshes).expect("meshes");

        let make_soccar = || {
            let mut cfg = ArenaConfig::new(GameMode::Soccar);
            cfg.mem_weight_mode = ArenaMemWeightMode::Light;
            cfg.mutators.demo_mode = DemoMode::Disabled;
            cfg.mutators.boost_pads_enabled = false;
            cfg.custom_boost_pads = Some(vec![BoostPadConfig {
                pos: Vec3A::new(0.0, 0.0, -10_000.0),
                is_big: false,
            }]);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, crate::hitbox::Hitbox::Octane.config());
            let mut b = BallState::default();
            b.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(b);
            arena.sleep_ball();
            let mut st = CarState::DEFAULT;
            st.phys.pos = Vec3A::new(0.0, 0.0, 22.0);
            st.phys.vel = Vec3A::new(500.0, 0.0, -340.0);
            st.phys.rot_mat = Mat3A::IDENTITY;
            st.set_contact_flags(true, [true; 4]);
            arena.seed_car_state(0, st);
            arena.refresh_car_sticky_gate(0);
            arena
        };

        let mut g_edit = make_soccar();
        let mut g_seed = make_soccar();
        for tick in 0..=10 {
            let ctrl = CarControls {
                throttle: 1.0,
                jump: tick == 0 || tick == 10,
                ..CarControls::default()
            };
            if tick == 9 {
                // `has_jumped` has re-armed to `false`, while `jump_blocked` is still `true` (< 0.125 s).
                assert!(
                    !g_edit.get_car_state(0).has_jumped && g_edit.get_car_state(0).is_on_ground()
                );
                g_edit.set_car_boost(0, 77.0);
                let cur = *g_edit.get_car_state(0);
                g_edit.edit_car_state(0, |s| s.phys.pos = cur.phys.pos);
                let mut cur_s = *g_seed.get_car_state(0);
                cur_s.boost = 77.0;
                g_seed.seed_car_state(0, cur_s);
            }
            g_edit.set_car_controls(0, ctrl);
            g_edit.step_tick();
            g_seed.set_car_controls(0, ctrl);
            g_seed.step_tick();
        }
        assert!(
            !g_edit.get_car_state(0).is_jumping && !g_edit.get_car_state(0).has_jumped,
            "in-place boost/state edit must preserve flat-ground jump_blocked"
        );
        assert!(
            g_seed.get_car_state(0).is_jumping && g_seed.get_car_state(0).has_jumped,
            "seed_car_state prematurely cleared jump_blocked"
        );
    }
}
