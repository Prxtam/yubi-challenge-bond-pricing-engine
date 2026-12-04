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
	@echo "End-to-end CLI demo will be wired in M6 (see docs/SPEC.md)."
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -c "import bondengine; print('Bond Pricing Engine', bondengine.__version__)"

docker-build:
	docker build -t bond-pricing-engine:latest .

docker-test: docker-build
	docker run --rm bond-pricing-engine:latest make test
