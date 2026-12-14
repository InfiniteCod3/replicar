use std::ops::{Deref, DerefMut};

use glam::{Mat3A, Vec3A};

use crate::{ActivationState, PhysState, consts};

/// Ball motion and activation state.
///
/// Dereferences to [`PhysState`] for direct access to position and velocity.
/// [`Self::DEFAULT`] places an active ball at rest at the arena center.
#[derive(Clone, Copy, Debug)]
pub struct BallState {
    /// Position, rotation, and velocity in Unreal units and radians.
    pub phys: PhysState,
    /// Ticks since kickoff.
    pub tick_count_since_kickoff: u64,
    /// Current activation state. The default is [`ActivationState::Active`].
    pub activation_state: ActivationState,
    /// Time below the sleeping speed thresholds, in seconds.
    pub deactivation_time: f32,
}

impl Default for BallState {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl BallState {
    pub const DEFAULT: Self = Self {
        phys: PhysState {
            pos: Vec3A::new(0.0, 0.0, consts::ball::REST_Z),
            rot_mat: Mat3A::IDENTITY,
            vel: Vec3A::ZERO,
            ang_vel: Vec3A::ZERO,
        },
        tick_count_since_kickoff: 0,
        activation_state: ActivationState::Active,
        deactivation_time: 0.0,
    };

    /// Activate the ball and clear its deactivation timer.
    pub const fn wake(&mut self) {
        self.activation_state = ActivationState::Active;
        self.deactivation_time = 0.0;
    }
}

impl Deref for BallState {
    type Target = PhysState;
    fn deref(&self) -> &Self::Target {
        &self.phys
    }
}

impl DerefMut for BallState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.phys
    }
}
