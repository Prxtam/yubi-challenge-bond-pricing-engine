"""Thin wrapper: PYTHONPATH=src python bench/bench.py [--quick] [--out FILE]."""

from bondengine.benchmark import main

if __name__ == "__main__":
    main()
