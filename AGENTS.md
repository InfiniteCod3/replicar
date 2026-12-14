# Agent guide

These instructions apply throughout this repository. The user wants a reliable converter from Rocket League replay frames to RocketSim states, with scoreboard, actions, events, and other useful replay information alongside the physics state.

## Architecture and checks

- `crates/` holds the Cargo workspace (`docs/v2-guide.md`, `docs/v2-file-format.md`, `docs/glossary.md`): `replicar-format` (rows, header, writer, reader), `replicar` (`decode/`, `update_ticks/`, `simulate/`, `infer/`, `annotate/`, `align.rs`, `convert.rs`, `restore.rs`), `replicar-cli` (`replicar`), and `replicar-python` + `python/v2` (Python).
- Check any behavioral or refactoring change by comparing against the baseline commit with deterministic SHA-256 checks (`crates/replicar/tests/determinism.rs`) and paired rollout/speed runs. A file is resimulated only on the platform that converted it (the header's `platform`).
- Keep `crates/rocketsim` exact on `Arena::step_tick()` (`version = "0.4.0"`). Do not alter public Parquet schemas, CLI flags, or `python/v2` reader behavior.
- Use pure LF line endings in Rust files, and run `cargo +stable fmt --all --check`, `cargo +stable clippy --workspace --all-targets --exclude replicar-python -- -D warnings`, and `cargo +stable test --workspace --all-targets --exclude replicar-python` before committing.
- Keep replay files, collision meshes, generated datasets, and reports under ignored local paths such as `target/`; never commit them.
