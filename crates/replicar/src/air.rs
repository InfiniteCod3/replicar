//! Air controls: RocketSim's air torque model, its analytic inverse, the constant control over a span between
//! two updates, and the persistence of a past control (docs/glossary.md, "Air controls").

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::FrameIndex;

use crate::decode::{GameState, NetworkCar, NetworkFrame};
use crate::update_ticks::quaternion;

const PI: f32 = std::f32::consts::PI;
const TORQUE_APPLY_SCALE: f32 = 2.0 * PI / 65536.0 * 1000.0;
const TORQUE_PITCH: f32 = 130.0 * TORQUE_APPLY_SCALE;
const TORQUE_YAW: f32 = 95.0 * TORQUE_APPLY_SCALE;
const TORQUE_ROLL: f32 = 400.0 * TORQUE_APPLY_SCALE;
const DAMPING_PITCH: f32 = 30.0 * TORQUE_APPLY_SCALE;
const DAMPING_YAW: f32 = 20.0 * TORQUE_APPLY_SCALE;
const DAMPING_ROLL: f32 = 50.0 * TORQUE_APPLY_SCALE;
const MAX_ANGULAR_SPEED: f32 = 5.5;
/// Gauss-Newton refinements of the span solve (one refines the analytic start).
const SPAN_REFINEMENTS: usize = 1;

/// Pitch, yaw and roll in RocketSim's ranges.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AirControls {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

/// The constant controls that change `ang_vel_start` to `ang_vel_end` in `dt` seconds under RocketSim's air
/// torque and damping, solved analytically per axis.
#[must_use]
pub fn invert(rot_start: Mat3A, ang_vel_start: Vec3A, ang_vel_end: Vec3A, dt: f32) -> AirControls {
    if dt <= 0.0 || !dt.is_finite() {
        return AirControls::default();
    }
    let dir_pitch = -rot_start.y_axis;
    let dir_yaw = rot_start.z_axis;
    let dir_roll = -rot_start.x_axis;
    let torque = (ang_vel_end - ang_vel_start) / dt;
    let (tau_p, tau_y, tau_r) = (
        dir_pitch.dot(torque),
        dir_yaw.dot(torque),
        dir_roll.dot(torque),
    );
    let (omega_p, omega_y, omega_r) = (
        dir_pitch.dot(ang_vel_start),
        dir_yaw.dot(ang_vel_start),
        dir_roll.dot(ang_vel_start),
    );
    // Pitch and yaw: tau = u * T - omega * D * (1 - |u|).
    let damped = |tau: f32, omega: f32, torque: f32, damping: f32| {
        let rhs = tau + omega * damping;
        let denominator = torque + rhs.signum() * omega * damping;
        if denominator.abs() > 1e-4 {
            (rhs / denominator).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };
    AirControls {
        pitch: damped(tau_p, omega_p, TORQUE_PITCH, DAMPING_PITCH),
        yaw: damped(tau_y, omega_y, TORQUE_YAW, DAMPING_YAW),
        // Roll: tau = u * T - omega * D (RocketSim does not reduce the roll damping).
        roll: ((tau_r + omega_r * DAMPING_ROLL) / TORQUE_ROLL).clamp(-1.0, 1.0),
    }
}

/// RocketSim's free-flight rotation through consecutive segments of constant controls `(controls, ticks)`:
/// the final rotation and world angular velocity. Flips, contacts, boost and throttle are absent.
#[must_use]
pub fn fly(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
) -> (Mat3A, Vec3A) {
    fly_locked(rot_start, ang_vel_start, segments, 0)
}

/// The ticks, from a car state's own tick, for which RocketSim locks its pitch once the flip clock has
/// started: while `flip_time` is below 0.3 s, which it is for 0.3 s after a flip ends (it counts from there,
/// also on the ground). 0 for a car still flipping, which the air fits fly through RocketSim itself.
#[must_use]
pub fn pitch_lock_ticks(flip_time: f32) -> u32 {
    const PITCHLOCK_EXTRA_TIME: f32 = 0.3;
    ((PITCHLOCK_EXTRA_TIME - flip_time) * 120.0 - 1e-3)
        .ceil()
        .max(0.0) as u32
}

/// RocketSim 0.4.0 pitch-lock duration for a non-flipping car state: a zero `flip_time` with no prior flip
/// (`!is_flipping && !has_flipped`) does not start the flip clock, so pitch is unlocked (`0` ticks).
#[must_use]
pub(crate) fn state_pitch_lock_ticks(flip_time: f32, is_flipping: bool, has_flipped: bool) -> u32 {
    if flip_time > 0.0 || is_flipping || has_flipped {
        pitch_lock_ticks(flip_time)
    } else {
        0
    }
}

#[inline]
fn fly_step_tick(rot: &mut Mat3A, omega: &mut Vec3A, controls: AirControls, locked: &mut u32) {
    const TICK: f32 = 1.0 / 120.0;
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        *omega *= MAX_ANGULAR_SPEED / speed;
    }
    let mut controls = AirControls {
        pitch: controls.pitch.clamp(-1.0, 1.0),
        yaw: controls.yaw.clamp(-1.0, 1.0),
        roll: controls.roll.clamp(-1.0, 1.0),
    };
    let any = controls.pitch != 0.0 || controls.yaw != 0.0 || controls.roll != 0.0;
    if *locked > 0 {
        *locked -= 1;
        controls.pitch = 0.0;
    }
    let dir_pitch = -rot.y_axis;
    let dir_yaw = rot.z_axis;
    let dir_roll = -rot.x_axis;
    let torque = if any {
        dir_pitch * (controls.pitch * TORQUE_PITCH)
            + dir_yaw * (controls.yaw * TORQUE_YAW)
            + dir_roll * (controls.roll * TORQUE_ROLL)
    } else {
        Vec3A::ZERO
    };
    let damping = dir_pitch
        * (dir_pitch.dot(*omega) * DAMPING_PITCH * (1.0 - controls.pitch.abs()))
        + dir_yaw * (dir_yaw.dot(*omega) * DAMPING_YAW * (1.0 - controls.yaw.abs()))
        + dir_roll * (dir_roll.dot(*omega) * DAMPING_ROLL);
    *omega += (torque - damping) * TICK;
    let step = *omega * TICK;
    if step.length_squared() > 0.0 {
        *rot = Mat3A::from_quat(Quat::from_scaled_axis(step.into())) * *rot;
    }
}

/// `fly` with the pitch locked for the first `pitch_lock` ticks (`pitch_lock_ticks`): no pitch torque, and the
/// pitch damped in full whatever the pitch input, as RocketSim does then.
///
/// Matches RocketSim's `step_tick` order: `omega` is capped to `MAX_ANGULAR_SPEED` at the start of each tick,
/// torque and damping are added, and `rot` is integrated with the resulting (unclamped) `omega`; the returned
/// `omega` is capped to `MAX_ANGULAR_SPEED` (matching server updates).
#[must_use]
pub fn fly_locked(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    pitch_lock: u32,
) -> (Mat3A, Vec3A) {
    let (mut rot, mut omega) = (rot_start, ang_vel_start);
    let mut locked = pitch_lock;
    for &(controls, ticks) in segments {
        for _ in 0..ticks {
            fly_step_tick(&mut rot, &mut omega, controls, &mut locked);
        }
    }
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        omega *= MAX_ANGULAR_SPEED / speed;
    }
    (rot, omega)
}

/// Tick-start `(forward, up)` axes (`(rot.x_axis, rot.z_axis)`) along `fly_locked`, matching the directions
/// RocketSim applies boost, air throttle, and jump acceleration along on each tick.
#[must_use]
pub(crate) fn fly_locked_axes(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    pitch_lock: u32,
) -> Vec<(Vec3A, Vec3A)> {
    let total: usize = segments.iter().map(|&(_, n)| n as usize).sum();
    let mut axes = Vec::with_capacity(total);
    let (mut rot, mut omega) = (rot_start, ang_vel_start);
    let mut locked = pitch_lock;
    for &(controls, ticks) in segments {
        for _ in 0..ticks {
            axes.push((rot.x_axis, rot.z_axis));
            fly_step_tick(&mut rot, &mut omega, controls, &mut locked);
        }
    }
    axes
}

/// Flip state needed by `fly_flip_axes` to mirror RocketSim's airborne flip torque, pitch cancel, and
/// post-flip pitch lock without stepping an `Arena`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlipKinematics {
    pub is_flipping: bool,
    pub has_flipped: bool,
    pub flip_time: f32,
    pub flip_rel_torque: Vec3A,
}

/// Tick-start `(forward, up)` axes for an airborne flipping (or post-flip) car under RocketSim 0.4.0's flip
/// torque, one-sided pitch cancel, and air-control torque/damping.
#[must_use]
pub(crate) fn fly_flip_axes(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    segments: &[(AirControls, u32)],
    mut flip: FlipKinematics,
) -> Vec<(Vec3A, Vec3A)> {
    use rocketsim::consts::{TICK_TIME, car::flip as flip_consts};
    let total: usize = segments.iter().map(|&(_, n)| n as usize).sum();
    let mut axes = Vec::with_capacity(total);
    let (mut rot, mut omega) = (rot_start, ang_vel_start);
    let mut flip_clock_started = flip.flip_time > 0.0 || flip.is_flipping || flip.has_flipped;
    for &(controls, ticks) in segments {
        for _ in 0..ticks {
            axes.push((rot.x_axis, rot.z_axis));
            let speed = omega.length();
            if speed > MAX_ANGULAR_SPEED {
                omega *= MAX_ANGULAR_SPEED / speed;
            }
            let prev_is_flipping = flip.is_flipping;
            let prev_flip_time = flip.flip_time;
            if flip.is_flipping {
                flip_clock_started = true;
                let still = flip.has_flipped && flip.flip_time < flip_consts::TORQUE_TIME;
                flip.is_flipping = still;
                flip.flip_time = if still {
                    flip.flip_time + TICK_TIME
                } else {
                    TICK_TIME
                };
            } else {
                flip.flip_time += TICK_TIME;
            }
            let pitch = controls.pitch.clamp(-1.0, 1.0);
            let yaw = controls.yaw.clamp(-1.0, 1.0);
            let roll = controls.roll.clamp(-1.0, 1.0);
            let omega_start = omega;
            let (forward_dir, right_dir, up_dir) = (rot.x_axis, rot.y_axis, rot.z_axis);
            if flip.is_flipping && flip.flip_rel_torque != Vec3A::ZERO {
                let mut pitch_scale = 1.0;
                if flip.flip_rel_torque.y != 0.0
                    && pitch != 0.0
                    && flip.flip_rel_torque.y.signum() == pitch.signum()
                    && prev_flip_time >= flip_consts::PITCH_CANCEL_GATE_MIN_TIME
                {
                    pitch_scale = 1.0 - pitch.abs();
                }
                let tx = (flip.flip_rel_torque.x * flip_consts::TORQUE.x).round_ties_even();
                let ty = (flip.flip_rel_torque.y * flip_consts::TORQUE.y).round_ties_even()
                    * pitch_scale;
                omega += (right_dir * ty + forward_dir * tx) * TICK_TIME;
            }
            let any = pitch != 0.0 || yaw != 0.0 || roll != 0.0;
            let pitch_locked = prev_is_flipping
                || flip.is_flipping
                || ((flip.has_flipped || flip_clock_started)
                    && prev_flip_time < flip_consts::PITCHLOCK_EXTRA_TIME);
            let eff_pitch = if pitch_locked { 0.0 } else { pitch };
            let dir_pitch = -right_dir;
            let dir_yaw = up_dir;
            let dir_roll = -forward_dir;
            let torque = if any {
                dir_pitch * (eff_pitch * TORQUE_PITCH)
                    + dir_yaw * (yaw * TORQUE_YAW)
                    + dir_roll * (roll * TORQUE_ROLL)
            } else {
                Vec3A::ZERO
            };
            let damping = dir_pitch
                * (dir_pitch.dot(omega_start) * DAMPING_PITCH * (1.0 - eff_pitch.abs()))
                + dir_yaw * (dir_yaw.dot(omega_start) * DAMPING_YAW * (1.0 - yaw.abs()))
                + dir_roll * (dir_roll.dot(omega_start) * DAMPING_ROLL);
            omega += (torque - damping) * TICK_TIME;
            let step = omega * TICK_TIME;
            if step.length_squared() > 0.0 {
                rot = Mat3A::from_quat(Quat::from_scaled_axis(step.into())) * rot;
            }
        }
    }
    axes
}

/// Constant controls over `ticks` that carry `ang_vel_start` to `ang_vel_end`: the analytic inverse, refined
/// `iterations` times against the forward model.
#[must_use]
pub fn solve_span(
    rot_start: Mat3A,
    ang_vel_start: Vec3A,
    ang_vel_end: Vec3A,
    ticks: u32,
    iterations: usize,
) -> AirControls {
    let dt = ticks as f32 / 120.0;
    let mut target = ang_vel_end;
    let mut controls = invert(rot_start, ang_vel_start, target, dt);
    for _ in 0..iterations {
        let (_, reached) = fly(rot_start, ang_vel_start, &[(controls, ticks)]);
        target += ang_vel_end - reached;
        controls = invert(rot_start, ang_vel_start, target, dt);
    }
    controls
}

/// How much of a fitted air control persists, as the median later fitted control per unit of the earlier
/// one (aligned with its sign), measured on the 60 train replays (416,600 fitted spans). Indexed
/// `[axis][lag band][|u| bin]`: axes pitch, yaw, roll; lag bands 0.033-0.083 s (and shorter), 0.083-0.133 s
/// and 0.133-0.200 s between span midpoints; |u| bins [0.1, 0.3), [0.3, 0.5), [0.5, 0.7), [0.7, 0.9),
/// [0.9, 1]. Roll ratios near 1 for |u| >= 0.5 are fits at the 5.5 rad/s cap, where the fitted roll is the
/// one that balances RocketSim's roll damping and persists.
const PERSISTENCE: [[[f32; 5]; 3]; 3] = [
    [
        [0.210, 0.547, 0.758, 0.535, 0.464],
        [0.119, 0.234, 0.524, 0.397, 0.268],
        [0.014, 0.020, 0.130, 0.043, 0.019],
    ],
    [
        [0.407, 0.676, 0.627, 0.562, 0.508],
        [0.282, 0.412, 0.407, 0.438, 0.325],
        [0.121, 0.109, 0.092, 0.093, 0.051],
    ],
    [
        [0.087, 0.547, 1.031, 0.896, 0.705],
        [0.162, 0.425, 1.022, 0.892, 0.699],
        [0.125, 0.272, 1.004, 0.852, 0.642],
    ],
];

/// The median persistence of a control on `axis` (0 pitch, 1 yaw, 2 roll) of `magnitude`, `lag` seconds
/// after its span's midpoint. Below the calibrated magnitudes (fit noise) or beyond 0.2 s nothing persists.
#[must_use]
pub fn persistence(axis: usize, lag: f32, magnitude: f32) -> f32 {
    if !lag.is_finite() || !(0.0..0.2).contains(&lag) || !(0.1..=1.0 + 1e-3).contains(&magnitude) {
        return 0.0;
    }
    let band = if lag < 2.5 / 30.0 {
        0
    } else if lag < 4.0 / 30.0 {
        1
    } else {
        2
    };
    let bin = [0.3, 0.5, 0.7, 0.9]
        .iter()
        .position(|&edge| magnitude < edge)
        .unwrap_or(4);
    PERSISTENCE[axis][band][bin]
}

/// The constant control that carried a car from its second-latest to its latest update with an angular
/// velocity, both at or before frame `index`, and how long before the middle of the interval that starts at
/// `index` the middle of that span lies (seconds). Reads nothing after `index`'s own interval end time.
/// `None` when either update is below `min_z`, the span crosses a dodge or a frame out of play, or the car
/// changed in between.
#[must_use]
pub fn past_controls(
    frames: &[NetworkFrame],
    index: usize,
    car: &NetworkCar,
    min_z: f32,
) -> Option<(AirControls, f32)> {
    let ang1 = car.body.angular_velocity_raw.as_ref()?;
    let end = ang1.frame.get();
    if end == 0
        || end > index
        || !car
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.frame.get() == end && p.value[2] > min_z)
    {
        return None;
    }
    let end_frame = frames.get(end)?;
    frames.get(index)?;
    let same_car = |candidate: &&NetworkCar| {
        candidate.life == car.life
            && candidate.player == car.player
            && candidate.player_link_active == car.player_link_active
    };
    let before = frames.get(end - 1)?.cars.iter().find(same_car)?;
    let ang0 = before.body.angular_velocity_raw.as_ref()?;
    let rot0 = before.body.rotation.as_ref()?;
    let start = ang0.frame.get();
    if start >= end
        || rot0.frame != FrameIndex(start as u32)
        || !before
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.frame.get() == start && p.value[2] > min_z)
    {
        return None;
    }
    let dt = end_frame.time - frames.get(start)?.time;
    if dt.is_nan() || dt <= 0.0 {
        return None;
    }
    let mut prev_dodge: Option<u8> = None;
    for (offset, frame) in frames[start..=end].iter().enumerate() {
        let candidate = frame.cars.iter().find(same_car)?;
        let in_play = frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active);
        let dodge_raw = candidate.inputs.dodge_active_raw.as_ref();
        let dodged = offset > 0
            && dodge_raw.is_some_and(|d| {
                d.frame == frame.index && d.value % 2 == 1 && prev_dodge.is_none_or(|p| p % 2 == 0)
            });
        prev_dodge = dodge_raw.map(|d| d.value);
        if !in_play || dodged {
            return None;
        }
    }
    let q0 = quaternion(rot0.value)?;
    let solved = solve_span(
        Mat3A::from_quat(q0),
        Vec3A::from(ang0.value) * 0.01,
        Vec3A::from(ang1.value) * 0.01,
        (dt * 120.0).round().max(1.0) as u32,
        SPAN_REFINEMENTS,
    );
    let span_mid = 0.5 * (frames.get(start)?.time + end_frame.time);
    let interval_end = frames
        .get(index + 1)
        .map_or(frames.get(index)?.time, |frame| frame.time);
    let interval_mid = 0.5 * (frames.get(index)?.time + interval_end);
    Some((solved, interval_mid - span_mid))
}

/// The longest span, in frames, the lookahead bridges between two updates.
const LOOKAHEAD_MAX_FRAMES: usize = 10_000;

/// The constant control over the span between the car's latest update with an angular velocity (at or before
/// `index`) and its next one: offline, it uses an update after `index`. `None` when either update is below
/// `min_z`, the span crosses a dodge, a frame out of play or a withheld frame, or the car changed.
#[must_use]
pub fn lookahead_controls(
    frames: &[NetworkFrame],
    index: usize,
    car: &NetworkCar,
    min_z: f32,
    withheld: crate::update_ticks::Withheld,
) -> Option<AirControls> {
    let ang0 = car.body.angular_velocity_raw.as_ref()?;
    let rot0 = car.body.rotation.as_ref()?;
    let start = ang0.frame.get();
    if start > index
        || rot0.frame.get() != start
        || index - start >= LOOKAHEAD_MAX_FRAMES
        || !car
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.frame.get() == start && p.value[2] > min_z)
    {
        return None;
    }
    let same_car = |candidate: &&NetworkCar| {
        candidate.life == car.life
            && candidate.player == car.player
            && candidate.player_link_active == car.player_link_active
    };
    let in_play = |frame: &NetworkFrame| {
        frame
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active)
    };
    let dodged_at = |candidate: &NetworkCar, f: usize, prev_dodge: Option<u8>| {
        candidate.inputs.dodge_active_raw.as_ref().is_some_and(|d| {
            d.frame.get() == f && d.value % 2 == 1 && prev_dodge.is_none_or(|p| p % 2 == 0)
        })
    };
    let start_frame = frames.get(start)?;
    let start_car = start_frame.cars.iter().find(same_car)?;
    if !in_play(start_frame) {
        return None;
    }
    let mut prev_dodge = start_car.inputs.dodge_active_raw.as_ref().map(|d| d.value);
    for earlier in start + 1..=index {
        let candidate = frames.get(earlier)?.cars.iter().find(same_car)?;
        if dodged_at(candidate, earlier, prev_dodge) {
            return None;
        }
        prev_dodge = candidate.inputs.dodge_active_raw.as_ref().map(|d| d.value);
    }
    let last = (start + LOOKAHEAD_MAX_FRAMES).min(frames.len() - 1);
    let mut end = None;
    for f in index + 1..=last {
        let frame = &frames[f];
        if !in_play(frame) {
            return None;
        }
        let candidate = frame.cars.iter().find(same_car)?;
        if dodged_at(candidate, f, prev_dodge) {
            return None;
        }
        prev_dodge = candidate.inputs.dodge_active_raw.as_ref().map(|d| d.value);
        if candidate
            .body
            .angular_velocity_raw
            .as_ref()
            .is_some_and(|a| a.frame.get() == f)
        {
            end = Some((f, candidate));
            break;
        }
    }
    let (end_index, end_car) = end?;
    if (start + 1..end_index).any(|f| withheld.contains(f)) {
        return None;
    }
    let ang1 = end_car.body.angular_velocity_raw.as_ref()?;
    if !end_car
        .body
        .position
        .as_ref()
        .is_some_and(|p| p.frame.get() == end_index && p.value[2] > min_z)
    {
        return None;
    }
    let dt = frames[end_index].time - start_frame.time;
    if dt.is_nan() || dt <= 0.0 {
        return None;
    }
    let q0 = quaternion(rot0.value)?;
    Some(solve_span(
        Mat3A::from_quat(q0),
        Vec3A::from(ang0.value) * 0.01,
        Vec3A::from(ang1.value) * 0.01,
        (dt * 120.0).round().max(1.0) as u32,
        SPAN_REFINEMENTS,
    ))
}

/// A segment of constant air controls: the controls and their number of ticks.
pub type Segment = (AirControls, u32);

/// A forward model of free flight: the end rotation and angular velocity after consecutive segments.
pub type ForwardModel<'f> = dyn FnMut(&[Segment]) -> (Mat3A, Vec3A) + 'f;

/// The finite-difference Jacobian of the residuals at a point (with the residuals there): fills one column per parameter.
type Jacobian<'f> = dyn FnMut(&[f32], &[f32; 6], &mut [[f32; 6]]) + 'f;

/// The rotation vector (radians, world frame) that takes `from` to `to`.
#[must_use]
pub fn rotation_vector(from: Mat3A, to: Mat3A) -> Vec3A {
    let delta = Quat::from_mat3a(&(to * from.transpose())).normalize();
    let (axis, angle) = delta.to_axis_angle();
    let angle = if angle > PI { angle - 2.0 * PI } else { angle };
    Vec3A::from(axis) * angle
}

// Residual units: half a degree of rotation, 0.05 rad/s of angular velocity.
const ROT_SCALE: f32 = 0.5 * PI / 180.0;
const OMEGA_SCALE: f32 = 0.05;
// The weight of staying at the prior, per unit of control.
const PRIOR_WEIGHT: f32 = 0.05;
// The step of the finite differences.
const DIFFERENCE: f32 = 0.02;
// Maximum Levenberg-Marquardt iterations for quantized/stepped models.
const LM_MAX_ITERATIONS: usize = 16;

/// Levenberg-Marquardt tuning parameters.
#[derive(Clone, Copy)]
struct LmConfig {
    prior_weight: f32,
    init_lambda: f32,
    max_iterations: usize,
    active_set: bool,
}

/// Conservative LM config for quantized/stepped forward models (`solve_bvp_with`; `solve_bvp_stepped_bounded`
/// mirrors these constants in its inline segment-cached LM loop).
const STEPPED_LM_CONFIG: LmConfig = LmConfig {
    prior_weight: PRIOR_WEIGHT,
    init_lambda: 1.0,
    max_iterations: LM_MAX_ITERATIONS,
    active_set: false,
};

/// Smooth analytic free-flight LM config (`solve_bvp`): lower initial damping matches the rotation-mode
/// curvature of `fly_locked`, active-set clamping prevents bound-projected steps from corrupting coupled
/// segments, and a slightly stronger prior weight keeps underdetermined multi-segment controls smooth.
const FREE_LM_CONFIG: LmConfig = LmConfig {
    prior_weight: 0.10,
    init_lambda: 1e-2,
    max_iterations: 32,
    active_set: true,
};

/// A finite-difference step that stays inside `[lo, hi]` so control clamping never zeroes the derivative,
/// preferring `prefer_sign`'s half-space when interior (needed for one-sided flip cancel near 0).
fn fd_step(value: f32, diff: f32, prefer_sign: f32, lo: f32, hi: f32) -> f32 {
    if value + diff > hi {
        -diff
    } else if value - diff < lo {
        diff
    } else if prefer_sign < 0.0 {
        -diff
    } else {
        diff
    }
}

fn to_vec(c: &[AirControls]) -> Vec<f32> {
    c.iter().flat_map(|c| [c.pitch, c.yaw, c.roll]).collect()
}

fn from_vec(v: &[f32]) -> Vec<AirControls> {
    v.chunks(3)
        .map(|c| AirControls {
            pitch: c[0],
            yaw: c[1],
            roll: c[2],
        })
        .collect()
}

fn segments_of(u: &[f32], ticks: &[u32]) -> Vec<Segment> {
    from_vec(u).into_iter().zip(ticks.iter().copied()).collect()
}

/// The six end conditions' residuals, in their units.
fn residual_of(rot: Mat3A, omega: Vec3A, rot_end: Mat3A, omega_end: Vec3A) -> [f32; 6] {
    let dr = rotation_vector(rot, rot_end) / ROT_SCALE;
    let dw = (omega_end - omega) / OMEGA_SCALE;
    [dr.x, dr.y, dr.z, dw.x, dw.y, dw.z]
}

/// The boundary-value problem of free flight: per-segment air controls (segments of `ticks` ticks each) that
/// carry a car from its start rotation and angular velocity to its end ones, under the analytic air model
/// (`fly_locked`). Returns the controls and the remaining end error (radians of rotation, rad/s of angular velocity).
///
/// Faster segment-cached variant using `fly_locked` and `FREE_LM_CONFIG`: a control of segment j cannot change
/// the flight before segment j, so its finite difference flies from the state at segment j's start, kept from
/// the unperturbed flight. `fly_locked` is a pure function stepped segment by segment, so the finite-difference
/// residuals match full rollouts to the bit while using `FREE_LM_CONFIG`'s lower damping and active-set clamping.
#[must_use]
pub fn solve_bvp(
    rot_start: Mat3A,
    omega_start: Vec3A,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    pitch_lock: u32,
) -> (Vec<AirControls>, f32, f32) {
    let n_seg = ticks.len();
    let mut seg_buf: Vec<Segment> = Vec::with_capacity(n_seg);
    let fill_segs = |u: &[f32], buf: &mut Vec<Segment>| {
        buf.clear();
        for (i, &n) in ticks.iter().enumerate() {
            let k = i * 3;
            buf.push((
                AirControls {
                    pitch: u[k],
                    yaw: u[k + 1],
                    roll: u[k + 2],
                },
                n,
            ));
        }
    };
    let mut residual = |u: &[f32]| -> [f32; 6] {
        fill_segs(u, &mut seg_buf);
        let (rot, omega) = fly_locked(rot_start, omega_start, &seg_buf, pitch_lock);
        residual_of(rot, omega, rot_end, omega_end)
    };
    // The pitch lock left at the start of each segment.
    let locks: Vec<u32> = ticks
        .iter()
        .scan(0u32, |elapsed, &n| {
            let lock = pitch_lock.saturating_sub(*elapsed);
            *elapsed += n;
            Some(lock)
        })
        .collect();
    let u0 = to_vec(prior);
    let mut jac_segs: Vec<Segment> = Vec::with_capacity(n_seg);
    let mut starts: Vec<(Mat3A, Vec3A)> = Vec::with_capacity(n_seg);
    let mut jacobian = |u: &[f32], r: &[f32; 6], out: &mut [[f32; 6]]| {
        fill_segs(u, &mut jac_segs);
        starts.clear();
        let mut state = (rot_start, omega_start);
        for (segment, &lock) in jac_segs.iter().zip(&locks) {
            starts.push(state);
            state = fly_locked(state.0, state.1, std::slice::from_ref(segment), lock);
        }
        for (k, col) in out.iter_mut().enumerate() {
            let j = k / 3;
            let axis = k % 3;
            let step = fd_step(u[k], DIFFERENCE, u0[k], -1.0, 1.0);
            let orig = jac_segs[j].0;
            match axis {
                0 => jac_segs[j].0.pitch = u[k] + step,
                1 => jac_segs[j].0.yaw = u[k] + step,
                _ => jac_segs[j].0.roll = u[k] + step,
            }
            let (rot, omega) = fly_locked(starts[j].0, starts[j].1, &jac_segs[j..], locks[j]);
            jac_segs[j].0 = orig;
            let rp = residual_of(rot, omega, rot_end, omega_end);
            *col = std::array::from_fn(|i| (rp[i] - r[i]) / step);
        }
    };
    levenberg_marquardt(&mut residual, &mut jacobian, prior, None, FREE_LM_CONFIG)
}

/// `solve_bvp` with the forward model as a function of the segments (RocketSim itself for a flipping car): a
/// Levenberg-Marquardt fit of the six end conditions that stays as close as possible to `prior` (one control
/// per segment). Two or three segments pin the end state down; with more, the prior chooses among the
/// solutions.
pub fn solve_bvp_with(
    forward: &mut ForwardModel<'_>,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
) -> (Vec<AirControls>, f32, f32) {
    let forward = std::cell::RefCell::new(forward);
    let residual_at = |u: &[f32]| -> [f32; 6] {
        let (rot, omega) = (forward.borrow_mut())(&segments_of(u, ticks));
        residual_of(rot, omega, rot_end, omega_end)
    };
    let u0 = to_vec(prior);
    let mut residual = |u: &[f32]| residual_at(u);
    let mut up = vec![0.0f32; u0.len()];
    let mut jacobian = |u: &[f32], r: &[f32; 6], out: &mut [[f32; 6]]| {
        up.copy_from_slice(u);
        for (k, col) in out.iter_mut().enumerate() {
            let step = fd_step(u[k], DIFFERENCE, u0[k], -1.0, 1.0);
            let orig = up[k];
            up[k] = orig + step;
            let rp = residual_at(&up);
            up[k] = orig;
            *col = std::array::from_fn(|i| (rp[i] - r[i]) / step);
        }
    };
    levenberg_marquardt(&mut residual, &mut jacobian, prior, None, STEPPED_LM_CONFIG)
}

/// `solve_bvp_with` for a segment-stepped forward model with copyable state `S`: caches the state at each
/// segment's start so finite-difference columns for segment `j` only simulate `j..`. Optional per-parameter
/// `bounds` `(lo, hi)` (length `3 * prior.len()`) keep one-sided flip cancel inside its active half-space.
pub fn solve_bvp_stepped<S: Clone>(
    initial: S,
    step_segment: &mut dyn FnMut(&mut S, AirControls, u32) -> (Mat3A, Vec3A),
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    diff: f32,
) -> (Vec<AirControls>, f32, f32) {
    solve_bvp_stepped_bounded(
        initial,
        step_segment,
        rot_end,
        omega_end,
        ticks,
        prior,
        diff,
        None,
    )
}

/// Segment stepper for `solve_bvp_stepped_bounded`: advances `state` by `n` ticks under `controls`.
pub(crate) type SegmentStepper<'f, S> = dyn FnMut(&mut S, AirControls, u32) -> (Mat3A, Vec3A) + 'f;

/// `solve_bvp_stepped` with optional per-parameter `(lo, hi)` bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_bvp_stepped_bounded<S: Clone>(
    initial: S,
    step_segment: &mut SegmentStepper<'_, S>,
    rot_end: Mat3A,
    omega_end: Vec3A,
    ticks: &[u32],
    prior: &[AirControls],
    diff: f32,
    bounds: Option<&[(f32, f32)]>,
) -> (Vec<AirControls>, f32, f32) {
    let n_seg = ticks.len();
    let u0 = to_vec(prior);
    let dim = u0.len();
    let cost_of = |u: &[f32], r: &[f32; 6]| -> f32 {
        let prior_cost: f32 = u.iter().zip(&u0).map(|(a, b)| (a - b) * (a - b)).sum();
        r.iter().map(|x| x * x).sum::<f32>() + PRIOR_WEIGHT * PRIOR_WEIGHT * prior_cost
    };
    let mut cur_starts: Vec<S> = Vec::with_capacity(n_seg);
    let mut cand_starts: Vec<S> = Vec::with_capacity(n_seg);
    let eval_with_starts = |step_segment: &mut SegmentStepper<'_, S>,
                            u: &[f32],
                            starts_out: &mut Vec<S>|
     -> [f32; 6] {
        starts_out.clear();
        let mut state = initial.clone();
        let mut out = (Mat3A::IDENTITY, Vec3A::ZERO);
        for (i, &n) in ticks.iter().enumerate() {
            starts_out.push(state.clone());
            let k = i * 3;
            let controls = AirControls {
                pitch: u[k],
                yaw: u[k + 1],
                roll: u[k + 2],
            };
            out = step_segment(&mut state, controls, n);
        }
        residual_of(out.0, out.1, rot_end, omega_end)
    };

    let mut u = u0.clone();
    let mut lambda = 1.0f32;
    let mut r = eval_with_starts(step_segment, &u, &mut cur_starts);
    let mut current = cost_of(&u, &r);
    if !current.is_finite() {
        return (from_vec(&u0), f32::NAN, f32::NAN);
    }
    let w2 = PRIOR_WEIGHT * PRIOR_WEIGHT;
    let mut jac_valid = false;
    let mut jac = vec![[0.0f32; 6]; dim];
    let mut g = vec![0.0f32; dim];
    let clamped = vec![false; if dim > 6 { dim } else { 0 }];
    let mut candidate = vec![0.0f32; dim];
    for _ in 0..LM_MAX_ITERATIONS {
        if !jac_valid {
            for k in 0..dim {
                let j = k / 3;
                let (lo, hi) = bounds.map_or((-1.0, 1.0), |b| b[k]);
                let step = fd_step(u[k], diff, u0[k], lo, hi);
                let target = u[k] + step;
                let clamped = target.clamp(lo, hi);
                let actual = if clamped == target {
                    step
                } else {
                    clamped - u[k]
                };
                if actual.abs() < 1e-6 {
                    jac[k] = [0.0; 6];
                    continue;
                }
                let orig = u[k];
                u[k] = clamped;
                let mut st = cur_starts[j].clone();
                let mut out = (Mat3A::IDENTITY, Vec3A::ZERO);
                for (offset, &n) in ticks[j..].iter().enumerate() {
                    let s = j + offset;
                    let base = s * 3;
                    let controls = AirControls {
                        pitch: u[base],
                        yaw: u[base + 1],
                        roll: u[base + 2],
                    };
                    out = step_segment(&mut st, controls, n);
                }
                u[k] = orig;
                let rp = residual_of(out.0, out.1, rot_end, omega_end);
                jac[k] = std::array::from_fn(|i| (rp[i] - r[i]) / actual);
            }
            jac_valid = true;
        }
        for p in 0..dim {
            g[p] = -((0..6).map(|i| jac[p][i] * r[i]).sum::<f32>() + w2 * (u[p] - u0[p]));
        }
        if !solve_lm_step(&jac, &mut g, &clamped, w2 + lambda, &mut candidate) {
            break;
        }
        for k in 0..dim {
            let (lo, hi) = bounds.map_or((-1.0, 1.0), |b| b[k]);
            candidate[k] = (u[k] + candidate[k]).clamp(lo, hi);
        }
        let candidate_r = eval_with_starts(step_segment, &candidate, &mut cand_starts);
        let candidate_cost = cost_of(&candidate, &candidate_r);
        if candidate_cost.is_finite() && candidate_cost < current {
            let improvement = current - candidate_cost;
            std::mem::swap(&mut u, &mut candidate);
            std::mem::swap(&mut cur_starts, &mut cand_starts);
            r = candidate_r;
            jac_valid = false;
            current = candidate_cost;
            lambda = (lambda * 0.3).max(1e-4);
            if improvement < 1e-4 {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e4 {
                break;
            }
        }
    }
    let rot_error = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() * ROT_SCALE;
    let omega_error = (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt() * OMEGA_SCALE;
    (from_vec(&u), rot_error, omega_error)
}

/// The Levenberg-Marquardt fit of `solve_bvp_with`, given the residual and its finite-difference Jacobian
/// (one column of six per parameter).
fn levenberg_marquardt(
    residual: &mut dyn FnMut(&[f32]) -> [f32; 6],
    jacobian_at: &mut Jacobian<'_>,
    prior: &[AirControls],
    bounds: Option<&[(f32, f32)]>,
    cfg: LmConfig,
) -> (Vec<AirControls>, f32, f32) {
    let u0 = to_vec(prior);
    let dim = u0.len();
    let w2 = cfg.prior_weight * cfg.prior_weight;
    let cost_of = |u: &[f32], r: &[f32; 6]| -> f32 {
        let prior_cost: f32 = u.iter().zip(&u0).map(|(a, b)| (a - b) * (a - b)).sum();
        r.iter().map(|x| x * x).sum::<f32>() + w2 * prior_cost
    };
    let mut u = u0.clone();
    let mut lambda = cfg.init_lambda;
    let mut r = residual(&u);
    let mut current = cost_of(&u, &r);
    if !current.is_finite() {
        return (from_vec(&u0), f32::NAN, f32::NAN);
    }
    // The Jacobian is kept while steps are rejected: `u` does not change then, only `lambda`.
    let mut jac = vec![[0.0f32; 6]; dim];
    let mut jac_valid = false;
    let mut g = vec![0.0f32; dim];
    let mut clamped = vec![false; if cfg.active_set || dim > 6 { dim } else { 0 }];
    let mut candidate = vec![0.0f32; dim];
    for _ in 0..cfg.max_iterations {
        if !jac_valid {
            jacobian_at(&u, &r, &mut jac);
            jac_valid = true;
        }
        // (J^T J + w^2 I + lambda I) delta = -(J^T r + w^2 (u - u0)).
        for p in 0..dim {
            g[p] = -((0..6).map(|i| jac[p][i] * r[i]).sum::<f32>() + w2 * (u[p] - u0[p]));
        }
        if cfg.active_set {
            for p in 0..dim {
                let (lo, hi) = bounds.map_or((-1.0, 1.0), |b| b[p]);
                clamped[p] = (u[p] <= lo + 1e-6 && g[p] < 0.0) || (u[p] >= hi - 1e-6 && g[p] > 0.0);
            }
        }
        if !solve_lm_step(&jac, &mut g, &clamped, w2 + lambda, &mut candidate) {
            break;
        }
        for k in 0..dim {
            let (lo, hi) = bounds.map_or((-1.0, 1.0), |b| b[k]);
            candidate[k] = (u[k] + candidate[k]).clamp(lo, hi);
        }
        let candidate_r = residual(&candidate);
        let candidate_cost = cost_of(&candidate, &candidate_r);
        if candidate_cost.is_finite() && candidate_cost < current {
            let improvement = current - candidate_cost;
            std::mem::swap(&mut u, &mut candidate);
            r = candidate_r;
            jac_valid = false;
            current = candidate_cost;
            lambda = (lambda * 0.3).max(1e-4);
            if improvement < 1e-4 && (!cfg.active_set || lambda <= 1.0) {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e4 {
                break;
            }
        }
    }
    let rot_error = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() * ROT_SCALE;
    let omega_error = (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt() * OMEGA_SCALE;
    (from_vec(&u), rot_error, omega_error)
}

/// Solves the damped normal equations `(J_F^T J_F + alpha * I) out = g_F` with zero heap allocation,
/// using a stack 6x6 matrix for `dim <= 6` and the 6x6 `f64` Woodbury identity for `dim > 6`.
/// When `clamped` is non-empty, coordinates with `clamped[p] == true` are decoupled and set to `0.0`.
fn solve_lm_step(
    jac: &[[f32; 6]],
    g: &mut [f32],
    clamped: &[bool],
    alpha: f32,
    out: &mut [f32],
) -> bool {
    let dim = jac.len();
    debug_assert_eq!(g.len(), dim);
    debug_assert_eq!(out.len(), dim);
    if dim == 0 {
        return true;
    }
    if dim > 6 {
        return solve_woodbury_6(jac, g, clamped, alpha, out);
    }
    let mut a = [0.0f32; 36];
    for p in 0..dim {
        let row = p * dim;
        for q in 0..dim {
            a[row + q] = (0..6).map(|i| jac[p][i] * jac[q][i]).sum();
        }
        a[row + p] += alpha;
    }
    for (p, &is_clamped) in clamped.iter().enumerate() {
        if is_clamped {
            for q in 0..dim {
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;
            }
            a[p * dim + p] = 1.0;
            g[p] = 0.0;
        }
    }
    if !solve_linear_flat(&mut a[..dim * dim], g, dim) || !g.iter().all(|d| d.is_finite()) {
        return false;
    }
    out.copy_from_slice(g);
    true
}

/// Solves `(J_F^T J_F + alpha * I) out = g_F` via the 6x6 Woodbury identity accumulated and factored
/// in `f64`, zeroing columns and entries where `clamped[p]` is `true`.
fn solve_woodbury_6(
    jac: &[[f32; 6]],
    g: &[f32],
    clamped: &[bool],
    alpha: f32,
    out: &mut [f32],
) -> bool {
    let dim = jac.len();
    debug_assert_eq!(g.len(), dim);
    debug_assert_eq!(clamped.len(), dim);
    debug_assert_eq!(out.len(), dim);
    if !alpha.is_finite() || alpha <= 1e-12 {
        return false;
    }
    let alpha64 = f64::from(alpha);
    let mut m = [[0.0f64; 6]; 6];
    for r in 0..6 {
        m[r][r] = alpha64;
    }
    let mut rhs6 = [0.0f64; 6];
    for p in 0..dim {
        if clamped[p] {
            continue;
        }
        let jp = jac[p];
        let gp = f64::from(g[p]);
        for r in 0..6 {
            let jpr = f64::from(jp[r]);
            rhs6[r] += jpr * gp;
            for c in r..6 {
                m[r][c] += jpr * f64::from(jp[c]);
            }
        }
    }
    for r in 0..6 {
        for c in 0..r {
            m[r][c] = m[c][r];
        }
    }
    if !solve_linear_6_f64(&mut m, &mut rhs6) {
        return false;
    }
    let inv_alpha = 1.0 / alpha64;
    for p in 0..dim {
        if clamped[p] {
            out[p] = 0.0;
        } else {
            let jp = jac[p];
            let mut dot = 0.0f64;
            for r in 0..6 {
                dot += f64::from(jp[r]) * rhs6[r];
            }
            let val = ((f64::from(g[p]) - dot) * inv_alpha) as f32;
            if !val.is_finite() {
                return false;
            }
            out[p] = val;
        }
    }
    true
}

/// Solves a 6x6 linear system `m x = b` in place in `f64` by Gaussian elimination with partial pivoting.
fn solve_linear_6_f64(m: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> bool {
    for col in 0..6 {
        let mut pivot = col;
        let mut best = m[col][col].abs();
        for row in col + 1..6 {
            let v = m[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if !best.is_finite() || best < 1e-15 {
            return false;
        }
        if pivot != col {
            m.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = m[col][col];
        for row in col + 1..6 {
            let factor = m[row][col] / diag;
            m[row][col] = 0.0;
            for k in col + 1..6 {
                m[row][k] -= factor * m[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    for col in (0..6).rev() {
        let mut tail = 0.0f64;
        for k in col + 1..6 {
            tail += m[col][k] * b[k];
        }
        let val = (b[col] - tail) / m[col][col];
        if !val.is_finite() {
            return false;
        }
        b[col] = val;
    }
    true
}

/// Solves `m x = b` in place (flat row-major `dim x dim` matrix) by Gaussian elimination with partial pivoting;
/// returns `false` for a (near) singular matrix.
fn solve_linear_flat(m: &mut [f32], b: &mut [f32], dim: usize) -> bool {
    for col in 0..dim {
        let mut pivot = col;
        let mut best = m[col * dim + col].abs();
        for row in col + 1..dim {
            let v = m[row * dim + col].abs();
            if v.total_cmp(&best) != std::cmp::Ordering::Less {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-9 {
            return false;
        }
        if pivot != col {
            let r1 = col * dim;
            let r2 = pivot * dim;
            for k in col..dim {
                m.swap(r1 + k, r2 + k);
            }
            b.swap(col, pivot);
        }
        let diag = m[col * dim + col];
        let pivot_row = col * dim;
        for row in col + 1..dim {
            let r_off = row * dim;
            let factor = m[r_off + col] / diag;
            for k in col..dim {
                m[r_off + k] -= factor * m[pivot_row + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for col in (0..dim).rev() {
        let r_off = col * dim;
        let mut tail = 0.0f32;
        for k in col + 1..dim {
            tail += m[r_off + k] * b[k];
        }
        b[col] = (b[col] - tail) / m[r_off + col];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure inputs are recovered from the angular velocity they produce over one tick.
    #[test]
    fn the_inverse_recovers_pure_inputs() {
        let rot = Mat3A::IDENTITY;
        for controls in [
            AirControls {
                pitch: 0.7,
                yaw: 0.0,
                roll: 0.0,
            },
            AirControls {
                pitch: 0.0,
                yaw: -0.4,
                roll: 0.0,
            },
            AirControls {
                pitch: 0.0,
                yaw: 0.0,
                roll: 1.0,
            },
        ] {
            let (_, end) = fly(rot, Vec3A::ZERO, &[(controls, 1)]);
            let solved = invert(rot, Vec3A::ZERO, end, 1.0 / 120.0);
            assert!(
                (solved.pitch - controls.pitch).abs() < 1e-3,
                "{solved:?} {controls:?}"
            );
            assert!(
                (solved.yaw - controls.yaw).abs() < 1e-3,
                "{solved:?} {controls:?}"
            );
            assert!(
                (solved.roll - controls.roll).abs() < 1e-3,
                "{solved:?} {controls:?}"
            );
        }
    }

    /// Over a span the refinement closes most of what the analytic start misses.
    #[test]
    fn a_locked_pitch_has_no_effect_and_is_damped_in_full() {
        let rot = Mat3A::from_rotation_z(0.4) * Mat3A::from_rotation_x(0.3);
        let omega = Vec3A::new(0.5, -1.2, 0.8);
        let with = |pitch| AirControls {
            pitch,
            yaw: 0.4,
            roll: -0.6,
        };
        // Locked throughout: any pitch input flies as no pitch input.
        assert_eq!(
            fly_locked(rot, omega, &[(with(1.0), 12)], 12),
            fly(rot, omega, &[(with(0.0), 12)])
        );
        // Locked for the first 5 ticks of 12: as no pitch for 5, then the input.
        let (rot5, omega5) = fly(rot, omega, &[(with(0.0), 5)]);
        assert_eq!(
            fly_locked(rot, omega, &[(with(1.0), 12)], 5),
            fly(rot5, omega5, &[(with(1.0), 7)])
        );
        assert_eq!(pitch_lock_ticks(0.25), 6);
        assert_eq!(pitch_lock_ticks(0.3), 0);
        assert_eq!(pitch_lock_ticks(2.0), 0);
        assert_eq!(state_pitch_lock_ticks(0.0, false, false), 0);
        assert_eq!(state_pitch_lock_ticks(0.0, false, true), 36);
        assert_eq!(state_pitch_lock_ticks(0.25, false, false), 6);
        assert_eq!(state_pitch_lock_ticks(0.3, false, true), 0);
    }

    #[test]
    fn the_span_solve_reaches_the_end_angular_velocity() {
        let rot = Mat3A::from_quat(Quat::from_rotation_z(0.6));
        let start = Vec3A::new(0.5, -1.0, 2.0);
        let truth = AirControls {
            pitch: 0.5,
            yaw: -0.3,
            roll: 0.2,
        };
        let (_, end) = fly(rot, start, &[(truth, 8)]);
        let error = |iterations| {
            let solved = solve_span(rot, start, end, 8, iterations);
            (fly(rot, start, &[(solved, 8)]).1 - end).length()
        };
        assert!(error(1) < error(0));
        assert!(error(1) < 0.05);
    }

    #[test]
    fn persistence_needs_a_calibrated_magnitude_and_a_short_lag() {
        assert_eq!(persistence(0, 0.05, 0.05), 0.0);
        assert_eq!(persistence(0, 0.25, 0.5), 0.0);
        assert_eq!(persistence(0, 0.05, 0.6), 0.758);
        assert_eq!(persistence(2, 0.15, 0.95), 0.642);
    }

    #[test]
    fn fly_locked_integrates_unclamped_omega_within_a_tick_like_rocketsim() {
        let rot = Mat3A::IDENTITY;
        let omega = Vec3A::new(-MAX_ANGULAR_SPEED, 0.0, 0.0);
        let full_roll = AirControls {
            pitch: 0.0,
            yaw: 0.0,
            roll: 1.0,
        };
        let hold_roll = AirControls {
            pitch: 0.0,
            yaw: 0.0,
            roll: 0.7,
        };
        let (r_full, w_full) = fly(rot, omega, &[(full_roll, 10)]);
        let (r_hold, w_hold) = fly(rot, omega, &[(hold_roll, 10)]);
        // Both end at the 5.5 rad/s cap, but full roll rotates farther each tick before the next tick's clamp.
        assert!((w_full.length() - MAX_ANGULAR_SPEED).abs() < 1e-4);
        assert!((w_hold.length() - MAX_ANGULAR_SPEED).abs() < 1e-4);
        assert!(rotation_vector(r_hold, r_full).length().to_degrees() > 0.3);
    }

    #[test]
    fn solve_bvp_leaves_upper_boundary_with_inward_fd() {
        let rot = Mat3A::IDENTITY;
        let omega = Vec3A::ZERO;
        let truth = [
            AirControls {
                pitch: 0.4,
                yaw: -0.3,
                roll: 0.5,
            },
            AirControls {
                pitch: -0.2,
                yaw: 0.6,
                roll: -0.4,
            },
        ];
        let ticks = [4, 4];
        let (rot_end, omega_end) = fly(rot, omega, &[(truth[0], 4), (truth[1], 4)]);
        // Prior pinned at +1.0 on every axis: outward FD into clamping would have zero gradient.
        let prior = [AirControls {
            pitch: 1.0,
            yaw: 1.0,
            roll: 1.0,
        }; 2];
        let (_, rot_err, omega_err) = solve_bvp(rot, omega, rot_end, omega_end, &ticks, &prior, 0);
        assert!(
            rot_err.to_degrees() < 0.1,
            "rot_err={}",
            rot_err.to_degrees()
        );
        assert!(omega_err < 0.01, "omega_err={omega_err}");
    }

    #[test]
    fn solve_bvp_stepped_matches_solve_bvp_with() {
        let rot = Mat3A::from_rotation_z(0.5);
        let omega = Vec3A::new(1.0, -2.0, 0.5);
        let truth = [
            AirControls {
                pitch: 0.6,
                yaw: -0.2,
                roll: 0.8,
            },
            AirControls {
                pitch: -0.3,
                yaw: 0.5,
                roll: -0.6,
            },
        ];
        let ticks = [5, 5];
        let (rot_end, omega_end) = fly(rot, omega, &[(truth[0], 5), (truth[1], 5)]);
        let prior = [AirControls::default(); 2];
        let mut fwd = |segs: &[Segment]| fly(rot, omega, segs);
        let (s1, r1, w1) = solve_bvp_with(&mut fwd, rot_end, omega_end, &ticks, &prior);
        let mut step = |st: &mut (Mat3A, Vec3A), c: AirControls, n: u32| {
            *st = fly(st.0, st.1, &[(c, n)]);
            *st
        };
        let (s2, r2, w2) = solve_bvp_stepped(
            (rot, omega),
            &mut step,
            rot_end,
            omega_end,
            &ticks,
            &prior,
            DIFFERENCE,
        );
        assert_eq!(s1, s2);
        assert_eq!(r1, r2);
        assert_eq!(w1, w2);
    }

    #[test]
    fn fly_locked_axes_matches_tick_start_axes() {
        let rot = Mat3A::from_rotation_z(0.5);
        let omega = Vec3A::new(0.4, -1.2, 0.8);
        let segs = [
            (
                AirControls {
                    pitch: 0.5,
                    yaw: -0.2,
                    roll: 0.7,
                },
                3,
            ),
            (
                AirControls {
                    pitch: -0.3,
                    yaw: 0.4,
                    roll: -0.5,
                },
                4,
            ),
        ];
        let axes = fly_locked_axes(rot, omega, &segs, 2);
        assert_eq!(axes.len(), 7);
        assert_eq!(axes[0], (rot.x_axis, rot.z_axis));
        let (r3, _) = fly_locked(rot, omega, &segs[..1], 2);
        assert!((axes[3].0 - r3.x_axis).length() < 1e-6);
        assert!((axes[3].1 - r3.z_axis).length() < 1e-6);
    }

    #[test]
    fn solve_bvp_stepped_bounded_stays_in_active_half_space() {
        let rot = Mat3A::IDENTITY;
        let omega = Vec3A::ZERO;
        // One-sided pitch response (0 for pitch <= 0, active for pitch > 0), mimicking flip cancel.
        let mut step = |st: &mut (Mat3A, Vec3A), c: AirControls, n: u32| {
            let eff = AirControls {
                pitch: c.pitch.max(0.0),
                yaw: c.yaw,
                roll: c.roll,
            };
            *st = fly(st.0, st.1, &[(eff, n)]);
            *st
        };
        let truth = [
            AirControls {
                pitch: 0.15,
                yaw: 0.2,
                roll: -0.3,
            },
            AirControls {
                pitch: 0.75,
                yaw: -0.4,
                roll: 0.5,
            },
        ];
        let mut target = (rot, omega);
        step(&mut target, truth[0], 4);
        step(&mut target, truth[1], 4);
        let prior = [AirControls {
            pitch: 0.0,
            yaw: 0.0,
            roll: 0.0,
        }; 2];
        let bounds = [
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
        ];
        let (solved, rot_err, omega_err) = solve_bvp_stepped_bounded(
            (rot, omega),
            &mut step,
            target.0,
            target.1,
            &[4, 4],
            &prior,
            0.04,
            Some(&bounds),
        );
        assert!(solved.iter().all(|c| c.pitch >= 0.0));
        assert!(
            rot_err.to_degrees() < 0.2,
            "rot_err={}",
            rot_err.to_degrees()
        );
        assert!(omega_err < 0.02, "omega_err={omega_err}");
    }

    #[test]
    fn solve_woodbury_6_matches_dense_linear_solve() {
        let alpha = 1e-4f32;
        let rv: [f32; 6] = std::array::from_fn(|r| 0.05 * (1.3 * (r + 1) as f32).cos());
        for dim in [9usize, 18, 30] {
            for mixed_clamped in [false, true] {
                let clamped: Vec<bool> = (0..dim)
                    .map(|p| mixed_clamped && (p % 3 == 1 || p == dim - 1))
                    .collect();
                let jac: Vec<[f32; 6]> = (0..dim)
                    .map(|p| {
                        std::array::from_fn(|r| {
                            0.05 * (1.7 * (p + 1) as f32 + 0.9 * (r + 1) as f32).sin()
                                + 0.03 * (0.6 * (p * (r + 1)) as f32).cos()
                        })
                    })
                    .collect();
                let g: Vec<f32> = (0..dim)
                    .map(|p| {
                        let dot: f32 = (0..6).map(|r| jac[p][r] * rv[r]).sum();
                        let udiff = 0.3 * (2.1 * (p + 1) as f32).sin();
                        -(dot + alpha * udiff)
                    })
                    .collect();

                let mut dense_a = vec![0.0f32; dim * dim];
                let mut dense_b = g.clone();
                for p in 0..dim {
                    for q in 0..dim {
                        dense_a[p * dim + q] = (0..6).map(|r| jac[p][r] * jac[q][r]).sum();
                    }
                    dense_a[p * dim + p] += alpha;
                }
                for p in 0..dim {
                    if clamped[p] {
                        for q in 0..dim {
                            dense_a[p * dim + q] = 0.0;
                            dense_a[q * dim + p] = 0.0;
                        }
                        dense_a[p * dim + p] = 1.0;
                        dense_b[p] = 0.0;
                    }
                }
                assert!(solve_linear_flat(&mut dense_a, &mut dense_b, dim));

                let mut got = vec![f32::NAN; dim];
                assert!(solve_woodbury_6(&jac, &g, &clamped, alpha, &mut got));
                let mut max_err = 0.0f32;
                for p in 0..dim {
                    if clamped[p] {
                        assert_eq!(got[p], 0.0);
                    }
                    max_err = max_err.max((got[p] - dense_b[p]).abs());
                }
                assert!(
                    max_err < 1e-4,
                    "dim={dim} mixed_clamped={mixed_clamped} max_err={max_err}"
                );

                let mut jt_x = [0.0f64; 6];
                for p in 0..dim {
                    if !clamped[p] {
                        for r in 0..6 {
                            jt_x[r] += f64::from(jac[p][r]) * f64::from(got[p]);
                        }
                    }
                }
                for p in 0..dim {
                    if !clamped[p] {
                        let lhs = (0..6).map(|r| f64::from(jac[p][r]) * jt_x[r]).sum::<f64>()
                            + f64::from(alpha) * f64::from(got[p]);
                        let res = (lhs - f64::from(g[p])).abs();
                        assert!(
                            res < 1e-7,
                            "dim={dim} mixed_clamped={mixed_clamped} p={p} res={res}"
                        );
                    }
                }
            }
        }

        let jac = vec![[1.0f32; 6]; 9];
        let g = vec![0.5f32; 9];
        let all_clamped = vec![true; 9];
        let mut out = vec![1.0f32; 9];
        assert!(solve_woodbury_6(&jac, &g, &all_clamped, alpha, &mut out));
        assert_eq!(out, [0.0f32; 9]);
        for bad_alpha in [0.0, -1e-2, 1e-13, f32::NAN, f32::INFINITY] {
            assert!(!solve_woodbury_6(
                &jac,
                &g,
                &all_clamped,
                bad_alpha,
                &mut out
            ));
        }
    }
}
