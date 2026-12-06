.PHONY: test lint typecheck run bench docker-build docker-run

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTHONPATH := src

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy --strict src

test: lint typecheck
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine bench --quick

docker-build:
	docker build -t bondengine .

docker-run: docker-build
	docker run --rm bondengine
