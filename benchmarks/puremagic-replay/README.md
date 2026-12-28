# PureMagic artifact replay

Produces the paper's PureMagic rows (`benchmarks/data/puremagic.csv`, one
arm per scheduling window and cultivation occupancy) from the released artifact
(github.com/BQSKit/PureMagic at commit a536c25, forked as
github.com/nathanieltornow/PureMagic-flexls), replayed under
RushHour's own reaction-exact critical-path semantics so both systems pay
reaction time by the same rule. `semantics.md` states the rule with
`src/ler.rs` line references; `RESULTS.md` records the replay's outcome
and sanity checks.

## Pipeline

1. `tar xf transpiled-programs.tar.zst` (here) — the artifact
   transpiler's outputs for all 35 circuits at omega in {1, 2, inf},
   the exact programs the paper's numbers replay.
2. `./fetch_puremagic.sh` (here) — downloads our fork of the artifact
   into `external/puremagic-artifact/` and builds it. The original repository
   specifies no license, so this package does not contain its code. The fork
   adds the changes in `puremagic.patch`, which print the schedule and the
   occupied tiles, and let `PM_FIXED_CULT` set a fixed cultivation time in
   place of a sampled one. They leave the scheduling rules unchanged.
3. `python drive_replay.py` — runs the artifact over the pricing grid
   (35 circuits x 3 omega x 6 cultivation classes x 3 seeds) and replays
   each schedule with the reaction lag on T-product edges; writes
   `replay.csv` (committed, so steps 1-3 are optional for reproduction
   from the committed intermediate).
4. `python make_csvs_replay.py` — per-distance medians
   (`replay_med.csv`) and the shipped-schema CSVs into
   `benchmarks/data/`.
5. `python reprice_exact.py` and `python omega_split_replay.py` —
   exact per-distance repricing and the per-omega splits quoted in the
   evaluation.

The published comparison uses the omega in {1, inf} arms; omega = 2 is
replayed for completeness. Runtime for step 3 is a few hours on a large
node (1890 artifact runs, one hour timeout each; see `RESULTS.md`).

## No-PBC arm

`replay_noabs.csv`, `replay_med_noabs.csv`, and `trans_stats_noabs.csv`
(same schemas as `replay.csv` / `replay_med.csv` / `trans_stats.csv`,
omega column = "na") hold the same grid run on identity-frame programs:
the Clifford+T circuits mapped one PPM item per gate with no Clifford
absorption (t/tdg -> Z\<T\>, cx -> Z.X\<CX\>, s/sdg -> Z\<S\>, h -> the
S,SX,S burst, x/z/reset dropped as Pauli-frame ops, terminal Z\<M\> per
qubit). This isolates PureMagic's scheduler from its PBC front-end;
`benchmarks/analysis/no_pbc_replay.py` prices these rows and produces
the evaluation's model-boundary numbers.
