"""Package entrypoint: `python -m bondengine` runs the end-to-end demo."""

from __future__ import annotations

from bondengine.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
