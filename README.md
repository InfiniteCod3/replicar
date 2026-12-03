# replicar

*Replica cars from Rocket League replays.* replicar reconstructs Rocket League replays as
[RocketSim](https://github.com/ZealanL/RocketSim) states: one row per 120 Hz simulation tick in play, with the ball and
every car's full physics state, the controls applied at that tick and what set them, boost and pads, the scoreboard,
events, the players' match statistics as they happen, ball contacts and boost pickups, and how each value is known.
It writes one ordinary Parquet file per replay; `--tick-step N` keeps every N-th tick and `--rows frames` one row
per replay frame.

This repository is a fork of [Rolv-Arild/replicar](https://github.com/Rolv-Arild/replicar) (branched from commit
`ba868c0`, v2.3.0 with `rocketsim 0.3.7` and `boxcars 0.13.1`). It keeps the Parquet format, CLI, Python reader, and
native module compatible with upstream; all code changes live under `crates/replicar/src/`. The focus of the fork is
multi-tick open-loop accuracy when rolling a converted replay forward in RocketSim using only its recorded controls.

## Differences from upstream replicar

Upstream replicar fits inputs primarily across single packet gaps, so residual velocity, heading, boost-latch,
handbrake, and contact-timing errors compound once a rollout runs past roughly 16 ticks without resets. This fork
changes four parts of the reconstruction pipeline:

- **Replay decoding, hitboxes, and update tick alignment (`decode`, `hitbox`, `update_ticks`, `bridge`, `align`)**:
  skips exact-duplicate cached state snapshots re-emitted on Unreal keyframes so stale body, boost, and input packets
  are not restamped; infers unmapped or contradicted car hitboxes from flat-floor suspension equilibrium; allows
  half-tick early-arrival jitter in update chains; bridges ball runs across bounces and gaps with ball-only RocketSim
  rollouts; aligns car and ball runs at observed contacts.
- **Physics parity, fast bit-exact steppers, and simulation fits (`air`, `fast_air`, `fast_plane`, `infer`, `simulate`,
  `resets`)**: matches RocketSim 0.4.0 tick angular-velocity clamping and flip torque in the air BVP solver; adds
  bit-exact pure-Rust steppers for free air (`FreeAirCar`) and single-plane ground driving (`FastPlaneCar`) with
  per-tick ball clearance, exact boost-pad trigger cylinder checks, and velocity-aware distant-ball parking; tracks
  persistent per-player control shifts for leading remote cars; fits continuous analog ground `(steer, throttle)`
  offsets; plans ground jumps ahead when the next frame's update falls inside the current interval; times airborne
  boost and throttle across full body-update spans; aligns kickoff release timing; backdates inferred flip resets to
  the contact that granted them.
- **Single-interval and contact post-refinement (`restore`, `refine`, `contact_refine`)**: runs after 120 Hz conversion
  to move car update ticks along shortest-path chains, slide discrete jump, dodge, boost, and handbrake edges, and fit
  continuous ground and air controls in single-car arenas (`refine`) and active-car `Balanced`-broadphase contact
  arenas (`contact_refine`). Restores arena state via `set_arena_state` so RocketSim refreshes sticky-wheel gates
  after body placement, and rebases `last_extra_hit_tick` back to `sim_tick` so scratch arena tick offsets never leak
  into contact tracking.
- **Multi-interval trajectory refinement (`traj_refine`, `scene_traj`)**: runs a forward receding-horizon pass over
  2-6 update windows (up to 60 ticks) for both isolated car runs and active-car scene neighborhoods. It leaves server
  truth ticks and server body/boost updates unchanged, skips dead-channel finite-difference probes, aborts failed
  first-interval rollouts early, relaxes ball spin vetoes on high-error touches, and truncates rollouts on
  ground-transition drift under single-interval Pareto guards.

### Open-loop rollout accuracy

Measured by starting RocketSim from converted 120 Hz rows every 40 ticks and stepping open-loop for 120 ticks with only
the recorded controls (no state resets), then comparing against actual server state packets.

#### Fork vs upstream (`ba868c0`)

Measured on 40 unseen mixed replays (20 1v1, 10 2v2, 10 SSL) with RocketSim 0.3.7 (`upstream` =
`Rolv-Arild/replicar@ba868c0`, `fork` = initial fork release `49fc3e0`):

| Metric (vs server packets) | Horizon (ticks) | Upstream p50 / p90 | This fork p50 / p90 |
| --- | --- | --- | --- |
| Car position (UU) | 16-30 | 1.07 / 15.6 | 0.07 / 1.52 |
| Car position (UU) | 31-60 | 5.08 / 34.0 | 0.25 / 5.54 |
| Car position (UU) | 61-120 | 18.6 / 104.4 | 1.28 / 18.6 |
| Car velocity (UU/s) | 16-30 | 9.31 / 80.6 | 0.83 / 10.1 |
| Car velocity (UU/s) | 31-60 | 22.1 / 147.5 | 1.52 / 22.1 |
| Car velocity (UU/s) | 61-120 | 52.3 / 294.3 | 4.28 / 52.3 |
| Car rotation (deg) | 16-30 | 0.59 / 6.04 | 0.05 / 0.70 |
| Car rotation (deg) | 31-60 | 1.65 / 11.1 | 0.12 / 1.80 |
| Car rotation (deg) | 61-120 | 3.60 / 22.1 | 0.32 / 4.66 |
| Car boost (0-100) | 16-30 / 31-60 / 61-120 p90 | 0.42 / 1.07 / 2.14 | 0.23 / 0.49 / 0.83 |
| Ball position, all (UU) | 16-30 / 31-60 / 61-120 p90 | 7.18 / 20.2 / 113.8 | 0.54 / 11.1 / 34.0 |
| Ball position, free flight (UU) | 16-30 / 31-60 / 61-120 p90 | 0.03 / 1.17 / 9.31 | 0.02 / 0.04 / 0.90 |

Discrete events reproduced by recorded controls alone on the same 40 unseen mixed replays:

| Event | Upstream | This fork |
| --- | --- | --- |
| `jump` | 97.8% | 99.95% |
| `double_jump` | 85.4% | 99.0% |
| `flip` | 98.6% | 99.9% |
| `flip_reset` | 89.2% | 97.8% |
| `takeoff` | 98.8% | 99.6% |
| `landing` | 98.8% | 99.8% |
| `flip_end` | 99.6% | 99.9% |

On a separate 40-replay 1v1 set, car position error follows the same curve: `0.07 / 1.52` UU at 16-30 ticks,
`0.25 / 5.54` UU at 31-60 ticks, and `1.39 / 17.0` UU at 61-120 ticks (versus `1.07 / 14.3`, `4.66 / 31.2`, and
`18.6 / 95.8` UU upstream).

#### Accuracy and speed improvements vs initial fork release (`49fc3e0`)

Measured on two disjoint unseen holdout sets against the initial fork solver (`6eaf94d`, bit-identical conversion to
`49fc3e0`) on Windows at `--jobs 8` with RocketSim 0.3.7:

- **70 unseen SSL replays** (35 1v1 and 35 2v2, 58,469 starts): conversion wall time drops from `391.09 s` to `297.99 s`
  (`1.31x` faster, `-23.8%`), and total per-replay CPU time drops from `2899.14 s` to `2185.18 s` (`-20.5%` on 1v1,
  `-26.8%` on 2v2). Aggregate `H_pos` drops `1.4%` (`0.9857` to `0.9715`) and `H_all` drops `2.6%` (`1.6195` to
  `1.5780`).
- **20 unseen non-SSL replays** (14,090 starts): conversion wall time drops from `91.98 s` to `68.75 s` (`1.34x` faster,
  `-25.3%`), and total per-replay CPU time drops from `483.72 s` to `347.42 s` (`-28.2%`). Aggregate `H_pos` drops `5.6%`
  (`0.5383` to `0.5081`) and `H_all` drops `3.8%` (`0.5675` to `0.5459`).

| Metric (vs server packets) | Horizon (ticks) | 70 SSL baseline | 70 SSL current | 20 non-SSL baseline | 20 non-SSL current |
| --- | --- | --- | --- | --- | --- |
| Car position p50 / p90 (UU) | 16-30 | 0.048 / 1.28 | 0.044 / 1.28 | 0.013 / 0.70 | 0.013 / 0.70 |
| Car position p50 / p90 (UU) | 31-60 | 0.191 / 4.66 | 0.191 / 4.66 | 0.081 / 3.92 | 0.074 / 3.60 |
| Car position p50 / p90 (UU) | 61-120 | 1.07 / 15.6 | 1.07 / 15.6 | 0.587 / 14.3 | 0.539 / 13.1 |
| Car rotation p90 (deg) | 31-60 / 61-120 | 1.52 / 3.92 | 1.39 / 3.60 | 1.07 / 2.78 | 1.07 / 2.55 |
| Car position on wall p50 / p90 (UU) | 31-60 | 0.494 / 7.83 | 0.416 / 7.18 | 0.175 / 6.59 | 0.147 / 6.59 |
| Ball position, all p90 (UU) | 16-30 / 31-60 / 61-120 | 0.35 / 11.1 / 34.0 | 0.27 / 8.54 / 34.0 | 0.59 / 12.1 / 24.1 | 0.35 / 10.1 / 22.1 |
| Ball position, free flight p90 (UU) | 31-60 / 61-120 | 0.040 / 2.55 | 0.034 / 0.068 | 1.28 / 10.1 | 0.044 / 8.54 |
| Ball position, touch p90 (UU) | 16-30 / 31-60 / 61-120 | 37.1 / 62.2 / 135.3 | 31.2 / 57.1 / 135.3 | 24.1 / 40.4 / 95.8 | 20.2 / 34.0 / 80.6 |

On the 70 unseen SSL replays, discrete event reproduction stays at `99.9%` for `jump`, `99.5%` for `double_jump`,
`99.9%` for `flip`, `97.4%` for `flip_reset` (vs `98.0%` baseline), `99.7%` for `takeoff`, `99.8%` for `landing`, and
`99.9%` for `flip_end`. On the 20 unseen non-SSL replays, `flip_reset` reproduction rises from `95.7%` to `97.9%`, while
all other events stay between `98.3%` and `100.0%`.

### Runtime and refinement toggles

Post-conversion refinement runs only for full 120 Hz output (`RowRate::Ticks(1)`). On Windows at `--jobs 8`, full
120 Hz conversion takes `297.99 s` for 70 SSL replays (about `4.3 s` wall time per replay, `1.31x` faster than the
initial fork release) and `68.75 s` for 20 non-SSL replays (about `3.4 s` per replay, `1.34x` faster than the initial
fork release). On the original 40-replay mixed set, the initial fork took `186 s` versus `36 s` for upstream without
refinement. On a single pinned P-core, a 1v1 plus 2v2 SSL pair drops from `45.75 s` to `37.90 s` (`1.21x` faster,
`-24.1%` on the 2v2 replay).

Environment variables let you trade accuracy for speed without rebuilding:

| Variable | Effect |
| --- | --- |
| `REPLICAR_NO_TRAJ_REFINE=1` | skip multi-interval trajectory refinement (`traj_refine` and `scene_traj`) |
| `REPLICAR_NO_SCENE_TRAJ=1` | keep single-car trajectory refinement, skip full-scene contact trajectory refinement |
| `REPLICAR_NO_CONTACT_REFINE=1` | skip single-interval full-scene contact refinement (`contact_refine`) |
| `REPLICAR_NO_REFINE=1` | disable all post-conversion refinement passes (`refine`, `contact_refine`, `traj_refine`) |
| `REPLICAR_REFINE_LOG=1` | print per-replay refinement summary counters to stderr |

## Quick start

Requirements: Rust 1.97 or newer on Linux, Windows or macOS (Linux and Windows are tested), and RocketSim's soccar
collision meshes (`collision_meshes/soccar/*.cmf`, which come from the game). Pass the folder with `--meshes DIR`,
set `REPLICAR_MESHES`, or run where `collision_meshes/` is.

```sh
cargo build --release -p replicar-cli

./target/release/replicar convert my_match.replay -o my_match.parquet
./target/release/replicar convert replays/ -o out/ --jobs 16      # a folder: one file per replay + out/index.parquet
./target/release/replicar inspect my_match.parquet               # --players: the players and their statistics as CSV
```

| Option | Effect |
| --- | --- |
| `--rows frames` | one row per replay frame (about 30 per second) instead of one per tick |
| `--tick-step N` | every N-th tick (`sim_tick` a multiple of N); 8 gives 15 rows per second |
| `--precision quantized` | integers for the bodies (0.01 UU, 0.01 UU/s, 1e-4 rad/s): about a quarter smaller |
| `--with resimulation,network,diagnostics` | the optional groups |
| `--groups game,updates,future,resimulation` | a file without states, from which `replicar resimulate` rebuilds them exactly |
| `--all-frames` | also the frames outside play (countdowns, goal pauses and replays) |

Files are about 8 MB per replay with tick rows, 3 MB with frame rows and 1.7 MB with `--tick-step 8` (see
[RESULTS.md](RESULTS.md) for upstream's baseline measurements).

## Reading the files

Any Parquet reader opens them (pyarrow, polars, DuckDB). The Python package adds NumPy arrays:

```sh
pip install ./python/v2          # pyarrow and NumPy only
```

```python
import replicar

f = replicar.read("my_match.parquet")
f.header["players"]              # index, name, team, hitbox, final statistics
a = f.arrays()
a["car_position"]                # (rows, players, 3) float32, NaN when unknown
a["car_controls_throttle"]       # (rows, players): the control applied at each tick
a["clock_phase"], a["future_segment_end"]
f.records("stat_events")         # one row per save, shot, goal, clear, ... with its frame
f.players_table(), f.long("car") # long tables for pandas and SQL
```

Converting from Python needs the native extra (`crates/replicar-python`, built with maturin): `replicar.convert`,
`replicar.convert_many`, `replicar.resimulate`. `replicar.rocketsim` puts a row into mtheall's RocketSim bindings
and `replicar.rlgym` makes it an RLGym `GameState`, to continue a match or start an environment from any tick.

## What a file contains

| Group | Default | Contents |
| --- | --- | --- |
| (always) | yes | `frame`, `frame_row`, `segment`, `replay_time`, `replay_tick`, `sim_tick` |
| `state` | yes | ball and car physics, controls and their sources, boost, RocketSim's car internals, pads, car status |
| `game` | yes | period, clock phase, fractional clock, scores, events (goals with scorer and assister), stat events, ball contacts, boost pickups |
| `updates` | yes | which bodies were updated, their update ticks, ticks and seconds since the last update, ping |
| `future` | yes | how the play segment ends and the time until then; future-derived, never a model input |
| `resimulation` | no | what the inference chose; with the replay, enough to rebuild `state` exactly |
| `network` | no | the replay's values as decoded, each with the frame of its last change |
| `diagnostics` | no | prediction errors before each correction, RocketSim's events, simulated touches |

Per-player columns carry the player index (`car_0_position_x`); the header (JSON in the Parquet metadata) lists the
players with their final statistics, the statistics the replay's build counts, the pad layout, the play segments, the
final score, the rows, the platform and the conversion's settings. Every column is in
[docs/v2-file-format.md](docs/v2-file-format.md); the words are defined in [docs/glossary.md](docs/glossary.md);
[docs/v2-guide.md](docs/v2-guide.md) explains how it works and how to use it from Python and Rust.

## Using it from Rust

```rust
let meshes = replicar::Meshes::load("collision_meshes")?;
let converter = replicar::Converter::new(&meshes, replicar::Config::default());
let conversion = converter.convert(&std::fs::read("my_match.replay")?)?;
conversion.write("my_match.parquet".as_ref(), &replicar_format::WriteOptions::default())?;
```

`Converter::with_rows` keeps fewer rows in memory for a frame or tick-step file; `Converter::convert_network_with`
hands every simulated frame (its RocketSim `ArenaState`) to a callback; `replicar::restore::arena_states` rebuilds
RocketSim states from a file; `Converter::resimulate` reproduces them exactly from the replay and the `resimulation`
group.

## Limits

- Air pitch, yaw and roll are not in the replay; they are fitted to reproduce the motion between packets (per
  tick where a schedule is solved, else per packet gap), not the player's stick. `car_<i>_air_controls_source`
  says which fit set them.
- The fits and post-conversion refinement passes use later packets: this is an offline reconstruction, not a causal
  predictor. Refinement adjusts controls and car update placement within legal frame windows to match recorded server
  packets.
- Only standard soccar is supported.
- Ground truth for timing, inputs and events comes from two LAN games recorded with RLBot; online replays with real
  latency are checked only indirectly.
- Some state is inferred and labelled (`car_status_inferred`): wrecks held out of play, spawn poses before a car's
  first packet.
- The states differ in the last bit between platforms (RocketSim uses the platform's maths library), so a file is
  resimulated only on the platform that converted it.

## Layout and development

| Path | What |
| --- | --- |
| `crates/replicar-format` | the file: rows, header, writer, reader (no parser, no simulator) |
| `crates/replicar` | the library: decode, update ticks, simulate, infer, refine, annotate, convert, restore |
| `crates/replicar-cli` | the `replicar` command |
| `crates/replicar-python`, `python/v2` | the Python package, its native extra and its RocketSim and RLGym bridges |
| `crates/replicar-eval` | the evaluator (`evaluate`, `error_budget`), parity with v1 (`parity`) and checks; not published |
| `src/`, `python/replicar.py` | version 1, kept as a reference |

```sh
cargo test --workspace --all-targets     # building the Python module's crate needs a Python 3.12+ (PYO3_PYTHON)
cd python/v2 && PYTHONPATH=src python -m pytest tests
```

CI (`.github/workflows/ci.yml`) runs the format check, clippy and v2's tests on Linux and Windows with the newest
compatible RocketSim and boxcars; the tests that need collision meshes or replays skip there, and version 1's unit
tests (which need the meshes) run locally only.

The evaluation tools refuse paths with a `test` component unless given `--final-assessment`.

- [RESULTS.md](RESULTS.md): upstream measurements, experiments, test-split assessments, and v2 checks.
- [docs/v2-plan.md](docs/v2-plan.md): the design of v2 and its stories. [PLAN.md](PLAN.md): upstream plan and work log.
- [TEST_PROTOCOL.md](TEST_PROTOCOL.md): the protocol of the test-split runs.
- [ROCKETSIM_NOTES.md](ROCKETSIM_NOTES.md): differences from the game found in RocketSim, for its developers.
- [AGENTS.md](AGENTS.md): guidance for contributors and coding agents. [data/README.md](data/README.md): the
  car-body to hitbox mapping.

The `replays/`, `collision_meshes/`, `external/` and `target/` folders are local and ignored by Git.

## Version 1

Version 1 (tag `v1-final`) is still in the repository as the package `replicar-v1`: `cargo run --release
--bin convert_replay -- my_match.replay my_match.parquet` writes its format ([docs/output-format.md](docs/output-format.md):
JSON Lines, or Parquet with seven record tables beside it), and `python/replicar.py` and
`python/replay_columnar.py` read it.

## License

MIT, see [LICENSE](LICENSE). Originally created by [Rolv-Arild/replicar](https://github.com/Rolv-Arild/replicar).
RocketSim and boxcars are MIT-licensed as well.
