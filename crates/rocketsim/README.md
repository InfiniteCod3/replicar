# rocketsim

Headless Rocket League physics simulation crate vendored and trimmed for `replicar`.

## Scope

- Simulates `GameMode::Soccar` (requires 16 `.cmf` meshes under `<dir>/soccar/` loaded once via `rocketsim::init(dir, silent)`) and `GameMode::TheVoid` (mesh-free).
- Steps `Arena` at 120 Hz in Unreal units (`+Z` up, 50 uu = 1 m) with `step_tick`, `step_tick_with_buffers` (`ArenaStepBuffers`), `step_tick_probe`, and `step_ball_only_fast`.
- Supports allocation-free state rewind via `ArenaSnapshot` (`save_snapshot` / `restore_snapshot`), `ArenaMemWeightMode` (`Light` / `Balanced` / `Heavy`), and internal `fast_support` helpers.

## License

Source is MIT-licensed; external `.cmf` collision meshes are not included in this crate.
