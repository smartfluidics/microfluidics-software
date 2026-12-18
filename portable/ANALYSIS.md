# Portable MF layout

## Local

```
Desktop\mf_portable_supervisor\
  portable\MF\
    runtime\          # gitignored (~1.3 GB), own Python
    project\          # synced from mf_supervised_lab
    START_MF.bat      # launch Jupyter
    START_SUPERVISOR.bat
```

## USB

```
E:\MF\MF\
  START_MF.bat
  project\closed_loop_run.ipynb
  runtime\
```

## Related repos on Desktop

| Folder | Role |
|--------|------|
| `mf_supervised_lab` | working lab (source of truth for sync) |
| `mf_supervisor` | clean GitHub snapshot of lab + silver TargetSpec |
| `mf_portable_supervisor` | portable pack + USB tooling (this repo) |
