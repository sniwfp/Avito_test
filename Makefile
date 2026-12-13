PYTHON := .venv/bin/python
export PYTHONPATH := src
export OMP_NUM_THREADS := 5
export OPENBLAS_NUM_THREADS := 1
export MPLCONFIGDIR := $(CURDIR)/artifacts/mpl
ifeq ($(shell uname -s),Darwin)
export DYLD_LIBRARY_PATH := $(CURDIR)/.venv/lib/python3.12/site-packages/sklearn/.dylibs
endif

.PHONY: all prepare test eda train validate select audit holdout refit predict check latent
all:
	$(MAKE) test prepare eda train validate select audit holdout refit predict check

test:
	$(PYTHON) -m pytest -q tests

prepare:
	$(PYTHON) -m avito_i2i.prepare
	$(PYTHON) -m avito_i2i.build 5 14 100
	$(PYTHON) -m avito_i2i.build 2 4 500

eda:
	$(PYTHON) -m avito_i2i.eda

train:
	$(PYTHON) -m avito_i2i.fit cat lgb yeti nn stable

validate:
	$(PYTHON) -m avito_i2i.experiment validate

select:
	$(PYTHON) -m avito_i2i.experiment select

audit:
	$(PYTHON) -m avito_i2i.leakage_audit

holdout:
	$(PYTHON) -m avito_i2i.build 1 1 500
	$(PYTHON) -m avito_i2i.experiment holdout

refit:
	$(PYTHON) -m avito_i2i.fit --final $$($(PYTHON) -c 'import json; print(*json.load(open("artifacts/selection.json"))["weights"])')

predict:
	$(PYTHON) -m avito_i2i.build 0 0 $$($(PYTHON) -c 'import json; print(json.load(open("artifacts/selection.json"))["k"])') --workers 3
	$(PYTHON) -m avito_i2i.infer

check:
	$(PYTHON) -m avito_i2i.check --data data/raw --small answer.csv --extra answer_extra.csv

latent:
	OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 $(PYTHON) -m avito_i2i.latent
