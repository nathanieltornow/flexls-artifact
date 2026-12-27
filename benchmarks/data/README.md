# Benchmark data

One CSV per system, produced by the `make data-<system>` target of the same
name (see the top-level README, "Reproducing the data"). A system swept
under several configurations keeps every sweep in its file, tagged in a
trailing `arm` column; `plot_paper_pareto.rows(system, arm)` reads them.

| file | arms | produced by |
|---|---|---|
| `rushhour.csv` | `base`, `cxt`, `reconf2`, `static`, `no_teleport`, `no_lookahead` | `data-rushhour` |
| `invariants.csv` | — | `data-invariants` |
| `litinski.csv` | — | `data-litinski` |
| `lsqca.csv` | — | `data-lsqca` |
| `o3ls.csv` | — (three `alpha_e` runs pooled, untagged) | `data-o3ls` |
| `taco.csv` | — | `data-taco` (supply-aware pricing) |
| `taco_legacy.csv` | — | `data-taco` (published-table calibration; different columns) |
| `liblsqecc.csv` | — | `data-liblsqecc` |
| `dascot.csv` | `compact`, `sparse` | `data-dascot` |
| `puremagic.csv` | `w1`, `winf`, `w<omega>_c<cycles>` | `data-puremagic` |
| `rushhour_no_pbc.csv` | — | `data-no-pbc` |

`rushhour.csv` and `dascot.csv` share the `rushhour_sweep` / `eval_artifacts`
schema, so DASCOT overlays on RushHour's axes directly.

Sensitivity studies in `benchmarks/experiments/` keep their own outputs here:
`taco_fairness_summary.csv` and `taco_fairness_sensitivity.csv`
(`taco_fairness.py`) and `space_scaling.csv` (`space_scaling.py`).

`liblsqecc/compact_no_clogging_dt2/` holds the slicer's raw per-circuit
outputs behind that arm, kept for provenance.
