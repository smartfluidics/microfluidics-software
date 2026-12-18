# microfluidics-software

SmartFluidics microfluidics closed-loop / supervisor software.

## Packages

| Folder | Description |
|--------|-------------|
| [`mf_supervisor/`](mf_supervisor/) | Supervised lab: DeviceOwner, closed-loop UV–Vis/SAXS, Ag NP TargetSpec (λ + FWHM) |
| [`mf_portable_supervisor/`](mf_portable_supervisor/) | Portable pack tooling (`portable/MF`, USB scripts). Runtime (~1.3 GB) is **not** in git — build with `make_portable.bat` |

## Quick start (lab)

```bat
cd mf_supervisor
pip install -r requirements.txt
# or conda: environment.yml
# open closed_loop_run.ipynb
```

## Portable

```bat
cd mf_portable_supervisor
make_portable.bat
portable\MF\START_MF.bat
```
