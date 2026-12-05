# Bond Pricing Engine

Deterministic, high-precision fixed-income bond pricing and demand-elasticity library (`bondengine`), pairing an exact 50-digit `Decimal` reference engine with a vectorized `float64` NumPy fast engine.

## Quickstart

Primary run command (Docker, Linux environment):

```bash
docker build -t bondengine . && docker run --rm bondengine
```

Alternative local command (requires GNU `make` and Python 3.12):

```bash
make run
make test
```

On Windows PowerShell (local convenience wrapper):

```powershell
.\scripts\local.ps1 test
.\scripts\local.ps1 run
```
