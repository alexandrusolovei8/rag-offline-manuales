# Atajos. Por defecto usan configs/base.yaml; sobrescribe con CONFIG=...
CONFIG ?= configs/base.yaml
PY ?= python

install:
	pip install -e ".[all]"

install-min:
	pip install -e ".[dev]"

ingest:
	$(PY) scripts/ingest.py --config $(CONFIG)

index:
	$(PY) scripts/build_index.py --config $(CONFIG)

ask:
	$(PY) scripts/ask.py --config $(CONFIG) "$(Q)"

eval:
	$(PY) scripts/evaluate.py --config $(CONFIG)

experiment:
	$(PY) scripts/run_experiment.py --config $(CONFIG) --grid $(GRID)

kv:
	$(PY) scripts/kv_cache_estimate.py --model llama-3.1-8b

demo:
	$(PY) scripts/demo.py

app:
	$(PY) scripts/app_gradio.py --config $(CONFIG)

test:
	$(PY) -m pytest -q

.PHONY: install install-min ingest index ask eval experiment kv demo app test
