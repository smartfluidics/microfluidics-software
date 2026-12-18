# mf_supervisor

Supervised microfluidics lab: DeviceOwner + closed-loop UV–Vis / SAXS.

Clean snapshot of `mf_supervised_lab` for GitHub (no scan/campaign data, no local COM configs).

## Quick start

```python
from supervised.owner import MFHeads
from pathlib import Path

heads = MFHeads(Path("sample_config.yml"))
await heads.connect_saved(Path("mf_heads.json"))  # create from mf_heads.example.json
mf_a, mf_b = heads["A"], heads["B"]
heads.open_status_window(force=True)
```

Notebooks: `closed_loop_run.ipynb`, `supervised_check.ipynb`.  
Hub: `START_HUB.bat` (same Owner — not in parallel with notebook on the same COM).

## Silver (Ag NP) — position + width

Target spectrum by **λ** and **FWHM** (`TargetSpec`, `mode="target"`):

- docs: [`docs/SILVER_UVVIS_TARGET.md`](docs/SILVER_UVVIS_TARGET.md)
- example: [`examples/silver/`](examples/silver/)

```bat
python examples\silver\ag_np_target_objective.py
```

Core code (unchanged from lab): `closed_loop/objective.py`, `closed_loop/spectrum.py`.

## Layout

| Path | Role |
|------|------|
| `device_supervisor/` | channel policy / facade |
| `supervised/` | DeviceOwner (`MFHeads`) |
| `closed_loop/` | Lab / Objective / Optimizer / campaign |
| `hub/` | status hub |
| `tests/`, `tests_supervisor/` | unit tests |
| `examples/silver/` | Ag NP λ + FWHM target pack |

## Local vs GitHub

Do **not** commit: `mf_heads.json`, `scans/`, `campaign_runs/`, `logs/`.  
Use `mf_heads.example.json` and empty `scans/.gitkeep`.
