# Reproduce every number in results/ from scratch (CPU only, ~2 h end to end).
PY ?= python3
BACKBONES ?= dinov2s_224 effb0_448 convnext_tiny_384 handcrafted

.PHONY: all data features select eval test app clean-results

all: data features select eval shortcut v2 eyepacs eval-v2 robustness

data:            ## download DDR, APTOS, IDRiD and preprocess to 448 px (~15 min, ~600 MB)
	$(PY) scripts/download_preprocess.py --out data/proc --workers 10

features:        ## frozen-backbone features for every image (~1.5 h on 2 CPU cores)
	for b in $(BACKBONES); do $(PY) scripts/extract_features.py --backbone $$b; done

select:          ## model selection + thresholds on DDR validation only, then freeze
	$(PY) scripts/select_and_freeze.py

eval:            ## score the frozen model once on DDR test, APTOS and IDRiD
	$(PY) scripts/evaluate.py

test:
	$(PY) -m pytest -q tests

app:
	$(PY) app.py

.PHONY: shortcut v2 eyepacs eval-v2 robustness
shortcut:        ## post-hoc: why DDR validation overstated DDR test
	$(PY) scripts/analyze_shortcut.py

v2:              ## train + freeze v2 exactly as PROTOCOL_V2.md says
	$(PY) scripts/train_v2.py

eyepacs:         ## draw the untouched EyePACS sample (3,000 patients, seed 0) and extract features
	$(PY) scripts/download_eyepacs.py
	$(PY) scripts/extract_features.py --backbone convnext_tiny_384 --dataset eyepacs

eval-v2:         ## score frozen v2 (and v1) on EyePACS; exploratory breakdown; summary chart
	$(PY) scripts/evaluate_v2.py
	$(PY) scripts/explore_v2.py
	$(PY) scripts/summary_figure.py

robustness:      ## exploratory test-retest check
	$(PY) scripts/robustness.py
