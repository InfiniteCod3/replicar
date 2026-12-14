use crate::{CarBodyConfig, Team};

/// The arena index, team, and body configuration of a car.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarInfo {
    /// Position in the arena roster. Indices can change after [`crate::Arena::remove_car`].
    pub idx: usize,
    /// Team that owns the car.
    pub team: Team,
    /// Physics configuration. Its optional preset is not a vehicle asset ID.
    pub config: CarBodyConfig,
}
