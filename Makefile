PYTHON ?= python3
CONFIG ?= configs/benchmark.yaml

.PHONY: install data features train eval export bench test lint clean

install:
	$(PYTHON) -m pip install -e '.[dev]'

data:
	$(PYTHON) -m cookstate.cli prepare --config $(CONFIG)

features:
	$(PYTHON) -m cookstate.cli features --config $(CONFIG)

train:
	$(PYTHON) -m cookstate.cli train --config $(CONFIG)

eval:
	$(PYTHON) -m cookstate.cli evaluate --config $(CONFIG)

export:
	$(PYTHON) -m cookstate.cli export --config $(CONFIG)

bench:
	$(PYTHON) -m cookstate.cli benchmark --config $(CONFIG)

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

clean:
	$(PYTHON) -m cookstate.cli clean-generated --config $(CONFIG)

