.PHONY: test lint typecheck run docker-build docker-test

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

docker-build:
	docker build -t bondengine .

docker-run: docker-build
	docker run --rm bondengine
