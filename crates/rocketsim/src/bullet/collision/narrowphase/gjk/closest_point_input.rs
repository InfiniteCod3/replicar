use glam::Affine3A;

pub struct ClosestPointInput<'a> {
    pub transform_a: &'a Affine3A,
    pub transform_b: &'a Affine3A,
    pub maximum_distance_squared: f32,
}
