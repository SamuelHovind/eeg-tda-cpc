CONFIG ?= configs/default.yaml
JOBS   ?= 8
SUBSET ?= all

.PHONY: install test lint typecheck stages status \
        s0 s1 s2 s3 pilot s6 s7 s8 s9 discovery confirm interpret

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

typecheck:
	mypy src

stages:
	eegtda stages

status:
	eegtda decisions status --config $(CONFIG)

# --- Phase 0: audit + outcome-blind pilot (fixes the "decisions to lock") ---
s0:
	eegtda run 0 --config $(CONFIG)

# Stages 1-3 first on the pilot subset with proposals:  make s1 SUBSET=pilot ALLOW=--allow-proposed
s1:
	eegtda run 1 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS) $(ALLOW)
s2:
	eegtda run 2 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS) $(ALLOW)
s3:
	eegtda run 3 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS) $(ALLOW)

# Reliability (4), metric/projection check (5), pipeline validation (10): outcome-blind
pilot:
	eegtda run 4 --config $(CONFIG) --allow-proposed
	eegtda run 5 --config $(CONFIG) --allow-proposed
	eegtda run 10 --config $(CONFIG) --allow-proposed

# --- Phase 1: discovery (requires locked decisions) ---
s6:
	eegtda run 6 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS)
s7:
	eegtda run 7 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS)
s8:
	eegtda run 8 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS)
s9:
	eegtda run 9 --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS)
discovery:
	eegtda run 11 --config $(CONFIG)

# --- Phase 2: confirmation (one shot, guarded by results/stats/confirmation.lock) ---
confirm:
	eegtda confirm --config $(CONFIG)

# --- Phase 3: interpretation (exploratory) ---
interpret:
	eegtda run 12 --config $(CONFIG)
