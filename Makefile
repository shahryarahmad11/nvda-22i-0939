PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python)
DATA ?= $(or $(DATASET_PATH),data/nvda.csv)

.PHONY: test train train-reject data

test:
	$(PY) -m pytest -q

train:
	PYTHONPATH=src $(PY) -m nvda.train --data $(DATA)

train-reject:  ## demo: candidate fails the gate, incumbent keeps serving
	PYTHONPATH=src $(PY) -m nvda.train --data $(DATA) --trigger demo --force-reject
