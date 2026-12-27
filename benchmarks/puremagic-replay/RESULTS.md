# PureMagic replay results

The recorded replay contains 1890 simulations of the upstream PureMagic artifact. The simulations cover 35 circuits, three scheduling windows, six cultivation classes, and three random seeds.

The scheduling windows use omega values of 1, 2, and infinity. The paper comparison uses omega values of 1 and infinity. The replay includes omega 2 as an additional comparison.

## Replay validation

All 1890 simulations completed. Every replay satisfies the timing bounds in `semantics.md` for each evaluated code distance. The recomputed measurement depths match `trans_stats.csv` for all 105 circuit and scheduling-window pairs.

Let `L` denote the original schedule length in logical timesteps. Let `L'(d)` denote its replayed length at code distance `d`. The median ratios `L'(d)/L` are 1.18 for omega 1, 1.16 for omega 2, and 1.59 for infinite omega. The corresponding maximum ratios are 2.33, 2.67, and 2.83.

## Timing and exposure model

The replay applies RushHour's reaction-latency model to the PureMagic schedules. Each dependency leaving a T operation incurs a reaction lag of `10/d` logical timesteps. The replay also includes the final T operation's decode latency.

Each product starts at or after its original scheduled start. This rule preserves PureMagic's ordering and routing constraints. The replay preserves overlaps between operations that use separate patches.

The idle-exposure calculation charges data patches for each added timestep. Each consumed magic state also incurs one patch of exposure for its reaction lag. `semantics.md` defines these calculations and links them to the RushHour implementation.

## Result files

| File | Contents |
| --- | --- |
| `replay.csv` | Per-simulation timings, exposures, and validation margins. |
| `replay_med.csv` | Median results for each circuit, scheduling window, cultivation class, and code distance. |
| `trans_stats.csv` | Measurement depths and statistics for the transpiled circuits. |
| `make_csvs_replay.py` | Conversion from recorded replays to the experiment CSV format. |
| `reprice_exact.py` | Per-distance pricing of the recorded replay results. |

`README.md` gives the replay and conversion commands. The top-level figure generators use `benchmarks/data/puremagic.csv` for the paper comparison.
