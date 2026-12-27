# Build and test surface for the compiler, the vendored baselines, and the
# figure pipeline. `make all` prepares everything the benchmark drivers in
# benchmarks/run/ need; ARTIFACT.md maps paper claims to these targets.

FIG_DIR ?= figures
REFERENCE := benchmarks/reference

# Data regeneration: the benchmark manifest, where the per-system CSVs land,
# where per-arm sweep outputs are kept before they are combined, and the
# worker count for the Python drivers. benchmarks/suite/smoke.toml runs the
# whole path on one small circuit; pair it with a short TIMEOUT.
SUITE ?= benchmarks/suite/paper.toml
DATA_DIR ?= benchmarks/data
SWEEPS ?= benchmarks/sweeps
JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
# Per-circuit budget for the drivers that take one (a DASCOT trial past it
# fails; the liblsqecc slicer reports what it has). The paper's runs used one
# hour; a smoke run wants far less.
TIMEOUT ?= 3600
CXT_CIRCUITS := benchmarks/suite/circuits_cxt
BENCH := uv run --frozen --group bench python
EXAMPLE := cargo run --release --example
COMBINE := $(BENCH) -m benchmarks.run.combine_arms

.PHONY: all rust check test liblsqecc bench-env baselines test-baselines figures verify reference \
        revision verify-revision scaling \
        data data-invariants data-rushhour data-litinski data-lsqca data-o3ls data-taco \
        data-liblsqecc data-dascot data-puremagic data-no-pbc

all: rust baselines

# ---------------------------------------------------------------- compiler

rust:
	cargo build --release

check:
	cargo fmt --check
	cargo clippy --all-targets --all-features -- -D warnings
	cargo test --release

test:
	cargo test --release

# ---------------------------------------------------------------- baselines

# The pure-Python baselines (DASCOT, LSQCA, O3LS, PureMagic) are imported
# from external/ via sys.path by their drivers and take their runtime
# dependencies from the root `bench` group; liblsqecc is a C++ binary the
# driver expects at external/liblsqecc/build/lsqecc_slicer.
baselines: liblsqecc bench-env

LSQECC_SLICER := external/liblsqecc/build/lsqecc_slicer

# Built once; delete external/liblsqecc/build to configure again (a cached
# configure pins the toolchain it saw, so a changed shell needs a fresh one).
liblsqecc: $(LSQECC_SLICER)

$(LSQECC_SLICER):
	cmake -S external/liblsqecc -B external/liblsqecc/build \
	    -DCMAKE_BUILD_TYPE=Release
	cmake --build external/liblsqecc/build --target lsqecc_slicer \
	    -j $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)

bench-env:
	uv sync --frozen --group bench

# Each reimplemented baseline's own test suite, in its own project venv
# (uv resolves each external/<pkg> as a standalone project). DASCOT ships
# no tests; TopoLS is exercised through its driver.
test-baselines:
	cd external/lsqca && uv run --with pytest -m pytest tests
	cd external/o3ls && uv run --with pytest -m pytest tests
	cd external/puremagic && uv run --with pytest -m pytest tests

# ---------------------------------------------------------------- figures

# Regenerate every paper figure and .tex table from the committed CSVs in
# benchmarks/data/. Set FIG_DIR to write elsewhere (e.g. the paper repo).
figures: bench-env
	mkdir -p $(FIG_DIR)
	$(eval export RUSHHOUR_DATA := $(abspath $(DATA_DIR)))
	cd benchmarks/plot && FIG_DIR=$(abspath $(FIG_DIR)) \
	    uv run --frozen --group bench python plot_paper_pareto.py
	cd benchmarks/plot && FIG_DIR=$(abspath $(FIG_DIR)) \
	    uv run --frozen --group bench python plot_paper_eval.py
	FIG_DIR=$(abspath $(FIG_DIR)) \
	    uv run --frozen --group bench python benchmarks/plot/plot_intro.py
	FIG_DIR=$(abspath $(FIG_DIR)) \
	    uv run --frozen --group bench python benchmarks/plot/plot_family_regimes.py
	cd benchmarks/plot && FIG_DIR=$(abspath $(FIG_DIR)) \
	    uv run --frozen --group bench python emit_numbers.py

# ---------------------------------------------------------------- verification

# Prove the committed CSVs still reproduce the paper's numbers: regenerate
# every .tex output (the numbers macros and the tables) into a scratch
# directory and compare it byte for byte with benchmarks/reference/. Figures
# are not compared because each PDF embeds the commit that produced it.
# With PAPER_DIR set, the paper's checked-in numbers.tex is checked as well;
# with DATA_DIR set, the figures come from that directory instead.
verify: bench-env
	@scratch=$$(mktemp -d); trap 'rm -rf "$$scratch"' EXIT; \
	$(MAKE) --no-print-directory figures FIG_DIR=$$scratch >/dev/null; \
	fail=0; \
	for ref in $(REFERENCE)/*.tex; do \
	    name=$$(basename $$ref); \
	    if cmp -s $$ref $$scratch/$$name; then echo "  same: $$name"; \
	    else echo "  DRIFT: $$name"; fail=1; fi; \
	done; \
	[ $$fail -eq 0 ] || { echo "generated outputs differ from $(REFERENCE)/; run 'make reference' if the data changed on purpose"; exit 1; }; \
	if [ -n "$(PAPER_DIR)" ]; then \
	    cd benchmarks/plot && uv run --frozen --group bench python emit_numbers.py --check $(abspath $(PAPER_DIR)) | grep -E "macros,|numbers.tex:"; \
	fi

# Refresh benchmarks/reference/ after an intentional change to the data or
# the generators. Review the diff before committing it: every changed line
# is a number the paper prints.
reference: bench-env
	@scratch=$$(mktemp -d); trap 'rm -rf "$$scratch"' EXIT; \
	$(MAKE) --no-print-directory figures FIG_DIR=$$scratch >/dev/null; \
	cp $$scratch/*.tex $(REFERENCE)/ && git --no-pager diff --stat -- $(REFERENCE)

# ---------------------------------------------------------------- revision

# The experiments added in the paper's revision, priced from the supplied data:
# matched success probability, slower cultivation, speedup breakdown, hardware
# settings, coverage, frozen reconfiguration, and spare tiles. Each script
# prints its table, and OUT_DIR keeps one text file per script.
REVISION := benchmarks/revision
REVISION_SCRIPTS := budget_target slow_cult breakdown_all breakdown_by_budget \
                    best_feasible_all coverage frozen_corrected
OUT_DIR ?= reproduced/revision

revision: bench-env
	mkdir -p $(OUT_DIR)
	@set -e; out=$(abspath $(OUT_DIR)); cd benchmarks/plot; \
	run() { name=$$1; shift; echo "== $$name"; \
	    PYTHONPATH=.:../revision uv run --frozen --group bench python \
	        ../revision/$$name.py "$$@" > $$out/$$name.txt; cat $$out/$$name.txt; }; \
	for s in $(REVISION_SCRIPTS); do run $$s; done; \
	run corridor_ablation ../data/rushhour.csv ../revision/corridor_only.csv

# Compare those tables with the recorded output.
verify-revision: revision
	diff -r $(REVISION)/expected $(OUT_DIR) && echo "revision tables match"

# Compile the scaled Ising circuits, up to 1,000 qubits and 10^6 T gates, and
# write scaling.csv. Takes one to two hours, mostly for the two roomy
# 1,000-qubit runs. The recorded result is benchmarks/revision/scaling.csv.
SCALING_DIR ?= reproduced/scaling
scaling:
	cargo build --release --example compile
	bash $(REVISION)/run_scaling.sh $(SCALING_DIR)

# ---------------------------------------------------------------- data

# One target per system, each writing exactly one CSV into DATA_DIR (TACO
# writes two: its supply-aware pricing and the legacy reconstruction, which
# have different columns). Systems swept under several configurations run
# one sweep per arm under SWEEPS/<system>/ and combine them, tagging rows
# with the arm's name. Costs CPU-days on paper.toml; minutes on smoke.toml.
data: data-invariants data-rushhour data-litinski data-lsqca data-o3ls \
      data-taco data-liblsqecc data-dascot data-puremagic data-no-pbc

data-invariants:
	mkdir -p $(DATA_DIR)
	$(EXAMPLE) flasq_invariants -- $(SUITE) $(DATA_DIR)/invariants.csv

data-litinski:
	mkdir -p $(DATA_DIR)
	$(EXAMPLE) litinski_sweep -- $(SUITE) $(DATA_DIR)/litinski.csv

# The operating-point sweep, then the same sweep on the CX+T decompositions,
# at the two-round walking rate, and under one ablation switch each.
data-rushhour:
	mkdir -p $(DATA_DIR) $(SWEEPS)/rushhour
	$(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/base.csv
	CIRCUIT_ROOT=$(CXT_CIRCUITS) \
	    $(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/cxt.csv
	RUSHHOUR_RECONF_ROUNDS=2 \
	    $(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/reconf2.csv
	RUSHHOUR_STATIC=1 \
	    $(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/static.csv
	RUSHHOUR_NO_TELEPORT=1 \
	    $(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/no_teleport.csv
	RUSHHOUR_NO_LOOKAHEAD=1 \
	    $(EXAMPLE) rushhour_sweep -- $(SUITE) $(SWEEPS)/rushhour/no_lookahead.csv
	$(COMBINE) --out $(DATA_DIR)/rushhour.csv \
	    base=$(SWEEPS)/rushhour/base.csv cxt=$(SWEEPS)/rushhour/cxt.csv \
	    reconf2=$(SWEEPS)/rushhour/reconf2.csv static=$(SWEEPS)/rushhour/static.csv \
	    no_teleport=$(SWEEPS)/rushhour/no_teleport.csv \
	    no_lookahead=$(SWEEPS)/rushhour/no_lookahead.csv

data-lsqca: bench-env
	mkdir -p $(DATA_DIR)
	$(BENCH) -m benchmarks.run.run_lsqca --manifest $(SUITE) --out $(DATA_DIR)/lsqca.csv

# The board ladder at each of three edge-penalty weights, pooled: the
# pricing keeps each circuit's Pareto-best designs over the union.
data-o3ls: bench-env
	mkdir -p $(DATA_DIR) $(SWEEPS)/o3ls
	for alpha in 0.1 0.2 0.3; do \
	    $(BENCH) -m benchmarks.run.run_o3ls --suite $(SUITE) --alpha-e $$alpha \
	        --out $(SWEEPS)/o3ls/alpha_$$alpha.csv --jobs $(JOBS) || exit 1; \
	done
	{ head -n 1 $(SWEEPS)/o3ls/alpha_0.1.csv; \
	  tail -q -n +2 $(SWEEPS)/o3ls/alpha_0.1.csv $(SWEEPS)/o3ls/alpha_0.2.csv $(SWEEPS)/o3ls/alpha_0.3.csv; } \
	    > $(DATA_DIR)/o3ls.csv

data-taco: bench-env
	mkdir -p $(DATA_DIR)
	$(BENCH) -m benchmarks.run.run_taco --suite $(SUITE) \
	    --out $(DATA_DIR)/taco_legacy.csv --matched-out $(DATA_DIR)/taco.csv --jobs $(JOBS)

# The slicer's compact_no_clogging layout at a two-round distillation time;
# the driver names its CSV after that tag. (The compact layout with clogging
# gridlocks on every circuit of the suite and never prices better.)
data-liblsqecc: liblsqecc bench-env
	mkdir -p $(DATA_DIR) $(SWEEPS)/liblsqecc
	$(BENCH) -m benchmarks.run.run_liblsqecc --suite $(SUITE) \
	    --out $(SWEEPS)/liblsqecc --architecture compact_no_clogging --disttime 2 \
	    --timeout $(TIMEOUT) --jobs $(JOBS)
	cp $(SWEEPS)/liblsqecc/liblsqecc_compact_no_clogging_dt2.csv $(DATA_DIR)/liblsqecc.csv

# DASCOT routes the CX+T circuits, one trial (seed 0) per circuit and layout
# within the hour budget, into artifacts the scorer prices through the same
# pipeline as the RushHour sweep.
data-dascot: bench-env
	mkdir -p $(DATA_DIR) $(SWEEPS)/dascot
	cargo build --release --example eval_artifacts
	for pair in compact:compact_layout sparse:square_sparse_layout; do \
	    arm=$${pair%%:*}; layout=$${pair#*:}; \
	    CIRCUIT_ROOT=$(CXT_CIRCUITS) $(BENCH) -m benchmarks.run.run_dascot_artifacts \
	        $(SUITE) $(SWEEPS)/dascot/$$arm --architecture $$layout --seeds 1 \
	        --timeout $(TIMEOUT) --jobs $(JOBS) || exit 1; \
	    target/release/examples/eval_artifacts $(SUITE) $(SWEEPS)/dascot/$$arm.csv $(SWEEPS)/dascot/$$arm || exit 1; \
	done
	$(COMBINE) --out $(DATA_DIR)/dascot.csv \
	    compact=$(SWEEPS)/dascot/compact.csv sparse=$(SWEEPS)/dascot/sparse.csv

# PureMagic rows come from replaying the released artifact under the
# reaction-exact semantics (benchmarks/puremagic-replay/README.md). The
# committed replay.csv makes this a rebuild, independent of SUITE.
data-puremagic: bench-env
	mkdir -p $(DATA_DIR)
	cd benchmarks/puremagic-replay && $(BENCH) make_csvs_replay.py
	cp benchmarks/puremagic-replay/artifact_csvs/puremagic.csv $(DATA_DIR)/puremagic.csv

# The no-PBC arm prices the identity-frame replay against the shipped
# RushHour sweep; it is derived from committed data, independent of SUITE.
data-no-pbc: bench-env
	mkdir -p $(DATA_DIR)
	$(BENCH) benchmarks/analysis/no_pbc_replay.py --out $(abspath $(DATA_DIR))/rushhour_no_pbc.csv
