//! Applying body updates to RocketSim states and reading network values/controls.

use std::ops::ControlFlow;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{Arena, CarControls, CarState, PhysState};

use crate::decode::{CarLife, GameState, NetworkBody, NetworkCar, NetworkFrame, NetworkValue};
use crate::update_ticks::UpdateTicks;

pub(super) fn fi(idx: usize) -> FrameIndex {
    FrameIndex(idx as u32)
}
pub(super) fn fresh<T>(v: &Option<NetworkValue<T>>, f: FrameIndex) -> Option<&T> {
    v.as_ref().filter(|x| x.frame == f).map(|x| &x.value)
}
pub(super) fn fvec(v: &Option<NetworkValue<[f32; 3]>>, f: FrameIndex) -> Option<Vec3A> {
    fresh(v, f).copied().map(Vec3A::from)
}
pub(super) fn raw_u8(v: &Option<NetworkValue<u8>>) -> Option<u8> {
    v.as_ref().map(|x| x.value)
}
pub(super) fn raw_v(v: &Option<NetworkValue<u8>>) -> u8 {
    raw_u8(v).unwrap_or(0)
}
pub(super) fn fodd(v: &Option<NetworkValue<u8>>, f: FrameIndex) -> bool {
    fresh(v, f).is_some_and(|&x| x % 2 == 1)
}
pub(super) fn feven(v: &Option<NetworkValue<u8>>, f: FrameIndex) -> bool {
    fresh(v, f).is_some_and(|&x| x % 2 == 0)
}
pub(super) fn rose(
    now: &Option<NetworkValue<u8>>,
    prev: &Option<NetworkValue<u8>>,
    f: FrameIndex,
) -> bool {
    fodd(now, f) && prev.as_ref().is_none_or(|v| v.value % 2 == 0)
}
pub(super) fn vquat(r: [f32; 4]) -> Option<Mat3A> {
    let q = Quat::from_xyzw(r[0], r[1], r[2], r[3]);
    (q.is_finite() && q.length_squared() > 0.5).then(|| Mat3A::from_quat(q.normalize()))
}
pub(super) fn rquat(r: [f32; 4]) -> Mat3A {
    Mat3A::from_quat(Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize())
}
pub(super) fn fup(b: &NetworkBody, f: FrameIndex, fb: Vec3A) -> Vec3A {
    fresh(&b.rotation, f)
        .copied()
        .and_then(vquat)
        .map_or(fb, |m| m.z_axis)
}
pub(super) fn air_fwd(st: &CarState, rot: [f32; 4]) -> Vec3A {
    (st.phys.rot_mat.x_axis + rquat(rot).x_axis).normalize_or_zero()
}
pub(super) fn jmp_ticks(rise: f32, up_z: f32) -> f32 {
    let acc = (1458.333 - 650.0 * up_z).max(100.0);
    ((rise - 291.667) / acc * 120.0).round().clamp(1.0, 23.0)
}
pub(super) fn active(f: &NetworkFrame) -> bool {
    f.game_state
        .as_ref()
        .is_some_and(|s| s.value == GameState::Active)
}
pub(super) fn held(wh: Option<&[bool]>, idx: usize) -> bool {
    wh.is_some_and(|w| w.get(idx).copied().unwrap_or(false))
}
pub(super) fn tick_from(time: f32, base: f64) -> i64 {
    ((f64::from(time) - base) * 120.0).round() as i64
}
pub(super) fn cif(frame: &NetworkFrame, life: CarLife) -> Option<&NetworkCar> {
    frame.cars.iter().find(|c| c.life == life)
}

pub(super) fn fut_car<T>(
    frames: &[NetworkFrame],
    wh: Option<&[bool]>,
    from: usize,
    life: CarLife,
    active_only: bool,
    mut f: impl FnMut(usize, &NetworkFrame, &NetworkCar) -> ControlFlow<Option<T>>,
) -> Option<T> {
    for (g, frame) in frames.iter().enumerate().skip(from + 1) {
        brk_if!((active_only && !active(frame)) || held(wh, g));
        let_or!(Some(car) = cif(frame, life) => break);
        if_let!(ControlFlow::Break(res) = f(g, frame, car) => return res);
    }
    None
}

pub(super) fn tb_raw(t: &UpdateTicks, life: CarLife, g: usize, w: i64) -> i64 {
    let raw = t.cars.get(&(life, fi(g))).copied().or(t.car_median[g]);
    raw.map_or(w / 2, i64::from).min(w.max(0))
}

pub(super) fn set_demo(st: &mut CarState, demoed: bool) {
    (st.is_demoed, st.demo_respawn_timer) = (demoed, if demoed { 3.0 } else { 0.0 });
}
pub(super) fn dodge_dir(t: [f32; 3]) -> Option<(f32, f32)> {
    let (p, y) = (-t[1] / 2.24, -t[0] / 2.60);
    ((p * p + y * y).sqrt() > 0.01).then_some((p, y))
}
pub(super) fn set_air_steer(c: &mut CarControls, hb: bool, s: f32) {
    (c.yaw, c.roll) = if hb { (0.0, s) } else { (s, 0.0) };
}
pub(super) fn wheels(st: &CarState) -> bool {
    st.wheels_with_contact().iter().any(Option::is_some)
}
pub(super) fn off_air(st: &CarState) -> bool {
    st.is_on_ground() || wheels(st) || st.is_demoed
}

pub(super) fn apply_update(st: &mut PhysState, b: &NetworkBody, f: FrameIndex, new: bool) -> bool {
    let mut applied = false;
    macro_rules! set_v3 {
        ($src:expr, $dst:expr, $s:expr) => {
            if_let!(Some(v) = &$src, new || v.frame == f => ($dst, applied) = (Vec3A::from(v.value) * $s, true));
        };
    }
    set_v3!(b.position, st.pos, 1.0);
    if_let!(Some(v) = &b.rotation, new || v.frame == f => if_let!(Some(m) = vquat(v.value) => (st.rot_mat, applied) = (m, true)));
    set_v3!(b.linear_velocity, st.vel, 1.0);
    set_v3!(b.angular_velocity_raw, st.ang_vel, 0.01);
    applied
}

/// Boxcars decodes integer hundredths with a division. A subsequent unit
/// conversion can put the result just below its original grid point. Start
/// inside the transmitted bin so RocketSim's truncation preserves it, then
/// use RocketSim's own signed tick-start offset. Leave off-grid components
/// supplied by callers of `convert_network` alone.
pub(super) fn packet_ball_velocity(vel: Vec3A) -> Vec3A {
    use rocketsim::consts::{ball::MAX_SPEED, quantize::VEL_SCALE};

    let hundredths = (vel * VEL_SCALE).round();
    let on_grid = (hundredths / VEL_SCALE).cmpeq(vel) & vel.abs().cmplt(Vec3A::splat(MAX_SPEED));
    let inside = vel + Vec3A::splat(0.5 / VEL_SCALE).copysign(vel);
    Vec3A::select(on_grid, rocketsim::fast_support::velocity_uu(inside), vel)
}

pub(super) fn zero_sleep(st: &mut PhysState, b: &NetworkBody, f: FrameIndex) -> Option<bool> {
    bail_if!(fresh(&b.sleeping, f) != Some(&true) => None);
    let mut changed = false;
    for (src, dst) in [
        (&b.linear_velocity, &mut st.vel),
        (&b.angular_velocity_raw, &mut st.ang_vel),
    ] {
        when!(fresh(src, f).is_none() => { changed |= *dst != Vec3A::ZERO; *dst = Vec3A::ZERO; });
    }
    Some(changed)
}

pub(crate) fn network_controls(car: &NetworkCar) -> CarControls {
    let i = &car.inputs;
    let odd = |v: &Option<NetworkValue<u8>>| v.as_ref().is_some_and(|x| x.value % 2 == 1);
    CarControls {
        throttle: i.throttle.as_ref().map_or(0.0, |v| v.value),
        steer: i.steer.as_ref().map_or(0.0, |v| v.value),
        handbrake: i.handbrake.as_ref().is_some_and(|v| v.value),
        boost: odd(&i.boost_active_raw),
        jump: odd(&i.jump_active_raw),
        ..CarControls::default()
    }
}

pub(super) fn jmp_unseen(car: &NetworkCar, frame: FrameIndex, st: &CarState) -> bool {
    let on_surf = st.is_on_ground()
        || car
            .body
            .position
            .as_ref()
            .is_some_and(|p| p.value[2] < 50.0);
    on_surf
        && !fvec(&car.body.linear_velocity, frame)
            .is_some_and(|v| v.dot(st.phys.rot_mat.z_axis) > 150.0)
}

pub(crate) fn dodge_torque(
    frames: &[NetworkFrame],
    g: usize,
    car: &NetworkCar,
) -> Option<[f32; 3]> {
    let act = raw_u8(&car.inputs.dodge_active_raw);
    for k in g..=(g + 6).min(frames.len().saturating_sub(1)) {
        let_or!(Some(other) = cif(&frames[k], car.life) => break);
        brk_if!(k > g && raw_u8(&other.inputs.dodge_active_raw) != act);
        if_let!(Some(t) = other.inputs.dodge_torque_raw.as_ref(), t.frame.get() >= g && t.value.iter().all(|v| v.is_finite()) => return Some(t.value));
    }
    let next_car = frames
        .get(g + 1)
        .and_then(|f| cif(f, car.life))
        .unwrap_or(car);
    let raw = next_car
        .inputs
        .dodge_torque_raw
        .as_ref()
        .or(car.inputs.dodge_torque_raw.as_ref());
    raw.map(|t| t.value)
        .filter(|v| v.iter().all(|x| x.is_finite()))
}

pub(super) fn limit_velocities(arena: &mut Arena, car_count: usize) {
    let cap = |v: Vec3A, m: f32| {
        let s = v.length();
        (s > m).then(|| v * (m / s))
    };
    let cap_pair = |p: &PhysState, mv: f32, mw: f32| {
        let (lin, ang) = (cap(p.vel, mv), cap(p.ang_vel, mw));
        (lin.is_some() || ang.is_some()).then(|| (lin.unwrap_or(p.vel), ang.unwrap_or(p.ang_vel)))
    };
    for i in 0..car_count {
        if_let!(Some((v, w)) = cap_pair(&arena.get_car_state(i).phys, 2300.0, 5.5) => arena.edit_car_state(i, |st| (st.phys.vel, st.phys.ang_vel) = (v, w)));
    }
    let mut ball = *arena.get_ball_state();
    if_let!(Some((v, w)) = cap_pair(&ball.phys, 6000.0, 6.0) => { (ball.phys.vel, ball.phys.ang_vel) = (v, w); arena.set_ball_state(ball); });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::sent;

    #[test]
    fn packet_ball_velocity_preserves_signed_hundredths_at_tick_start() {
        use rocketsim::consts::{BT_TO_UU, UU_TO_BT};
        use rocketsim::fast_support::velocity_uu;

        // The Bullet unit conversion and truncation used to drop a cent on
        // some components. Check both signs, including the top of the range.
        for raw in [1, 29, 57, 113, 51_202, 100_001, 123_456, 423_471, 599_999] {
            let v = raw as f32 / 100.0;
            let packet = Vec3A::new(v, -v, 0.0);
            let corrected = packet_ball_velocity(packet);
            let tick = velocity_uu(corrected * UU_TO_BT * BT_TO_UU);
            assert_eq!(
                (tick * 100.0).trunc(),
                Vec3A::new(raw as f32, -(raw as f32), 0.0)
            );
            assert_eq!(packet_ball_velocity(corrected), corrected);
        }
    }

    #[test]
    fn packet_ball_velocity_only_corrects_in_range_packet_components() {
        let vel = Vec3A::new(123.456, -6000.0, 42.0);
        let corrected = packet_ball_velocity(vel);
        assert_eq!(corrected.x, vel.x);
        assert_eq!(corrected.y, vel.y);
        assert_eq!(corrected.z, rocketsim::fast_support::velocity_uu(vel).z);
        assert_eq!(packet_ball_velocity(Vec3A::ZERO), Vec3A::ZERO);
    }

    #[test]
    fn only_values_of_this_frame_are_applied() {
        let body = NetworkBody {
            position: Some(sent([1.0, 2.0, 3.0], 7)),
            linear_velocity: Some(sent([10.0, 0.0, 0.0], 5)),
            ..NetworkBody::default()
        };
        let mut st = CarState::default().phys;
        st.vel = Vec3A::new(0.0, 99.0, 0.0);
        assert!(apply_update(&mut st, &body, fi(7), false));
        assert_eq!(
            (st.pos, st.vel),
            (Vec3A::new(1.0, 2.0, 3.0), Vec3A::new(0.0, 99.0, 0.0))
        );
        assert!(apply_update(&mut st, &body, fi(9), true));
        assert_eq!(st.vel, Vec3A::new(10.0, 0.0, 0.0));
    }

    #[test]
    fn a_sleeping_update_zeroes_the_omitted_velocities() {
        let body = NetworkBody {
            sleeping: Some(sent(true, 4)),
            linear_velocity: Some(sent([5.0, 0.0, 0.0], 4)),
            ..NetworkBody::default()
        };
        let mut st = CarState::default().phys;
        (st.vel, st.ang_vel) = (Vec3A::new(5.0, 0.0, 0.0), Vec3A::new(0.0, 1.0, 0.0));
        assert_eq!(zero_sleep(&mut st, &body, fi(4)), Some(true));
        assert_eq!(
            (st.vel, st.ang_vel),
            (Vec3A::new(5.0, 0.0, 0.0), Vec3A::ZERO)
        );
        assert_eq!(zero_sleep(&mut st, &body, fi(5)), None);
    }
}
