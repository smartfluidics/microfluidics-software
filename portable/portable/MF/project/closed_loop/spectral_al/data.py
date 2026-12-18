# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from closed_loop.spectral_al.ocean_txt import parse_ocean_txt  # noqa: E402
from closed_loop.spectral_al.paste import PUMP_ORDER, parse_chemixtry_designs  # noqa: E402

from .config import SpectralALConfig


def free_norm(flows) -> np.ndarray:
    by = dict(zip(PUMP_ORDER, [float(x) for x in flows])) if not isinstance(flows, dict) else {
        p: float(flows.get(p, 0.0)) for p in PUMP_ORDER
    }
    names = ("Ag", "Cit", "PVP", "PEG", "KOH", "CTAB")
    v = np.array([by[k] for k in names], float)
    s = float(v.sum())
    return v / s if s > 0 else v


def median_on_grid(wl: np.ndarray, scans: np.ndarray, grid: np.ndarray) -> np.ndarray:
    med = np.median(scans, axis=0)
    ok = np.isfinite(wl) & np.isfinite(med)
    return np.interp(grid, wl[ok], med[ok], left=np.nan, right=np.nan)


def descriptors(wl: np.ndarray, y: np.ndarray, cfg: SpectralALConfig) -> dict[str, float]:
    y = np.asarray(y, float)
    m = (wl >= cfg.lspr_lo) & (wl <= cfg.lspr_hi) & np.isfinite(y)
    if not np.any(m):
        return {k: float("nan") for k in ("lambda_max", "A_max", "FWHM", "area", "tail", "shoulder")}
    yw = y[m]
    ww = wl[m]
    i = int(np.nanargmax(yw))
    amax = float(yw[i])
    lmax = float(ww[i])
    half = amax / 2.0
    # crude FWHM via crossings
    left = ww[: i + 1][::-1]
    yl = yw[: i + 1][::-1]
    right = ww[i:]
    yr = yw[i:]
    def _cross(xs, ys):
        for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
            if (ya - half) * (yb - half) <= 0 and abs(yb - ya) > 1e-12:
                t = (half - ya) / (yb - ya)
                return float(a + t * (b - a))
        return float(xs[-1])
    lo = _cross(left, yl)
    hi = _cross(right, yr)
    fwhm = max(0.0, hi - lo)
    def _trap(yy, xx):
        if hasattr(np, "trapezoid"):
            return float(np.trapezoid(yy, xx))
        # older numpy
        return float(np.sum((yy[1:] + yy[:-1]) * 0.5 * np.diff(xx)))

    area = float(_trap(np.clip(y[np.isfinite(y)], 0, None), wl[np.isfinite(y)]))
    mt = (wl >= cfg.tail_lo) & (wl <= cfg.tail_hi) & np.isfinite(y)
    tail = float(_trap(np.clip(y[mt], 0, None), wl[mt])) if np.any(mt) else float("nan")
    # shoulder proxy: secondary local max in LSPR window with height > 0.3*Amax and sep>15nm
    shoulder = 0.0
    for j in range(2, len(yw) - 2):
        if yw[j] > yw[j - 1] and yw[j] > yw[j + 1] and yw[j] > 0.3 * amax and abs(ww[j] - lmax) > 15:
            shoulder = 1.0
            break
    return {
        "lambda_max": lmax,
        "A_max": amax,
        "FWHM": fwhm,
        "area": area,
        "tail": tail,
        "shoulder": shoulder,
    }


def shape_norm(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float)
    a = np.nanmax(y)
    if not np.isfinite(a) or a <= 1e-12:
        return y.copy()
    return y / a


def _pick_chem_file(share: Path, name: str) -> Path | None:
    # Prefer 48-49C steady files; avoid C3_1..20 kinetics and FULL_BACKUP
    pats = [
        f"{name}_48-49*_Absorbance__*.txt",
        f"{name}_48-49*_Absorbance*.txt",
        f"{name}_Absorbance__*.txt",
    ]
    cands: list[Path] = []
    for pat in pats:
        cands.extend(share.glob(pat))
    # also Cyrillic С
    for pat in pats:
        cands.extend(share.glob(pat.replace(name[0], "С", 1) if name[:1] == "C" else pat))
    cands = [p for p in cands if "FULL_BACKUP" not in p.name and "_10ml" not in p.name]
    # drop C3_1..C3_20 kinetics if matching C3
    if name == "C3":
        cands = [p for p in cands if re.search(r"C3_48-49", p.name.replace("С", "C"))]
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.stat().st_mtime)[-1]


def _cache_path(cfg: SpectralALConfig) -> Path:
    return cfg.out_dir / "spectrum_cache.npz"


def _grid_key(grid: np.ndarray) -> tuple[float, float, int]:
    return (float(grid[0]), float(grid[-1]), int(len(grid)))


def _load_spectrum_cache(cfg: SpectralALConfig, grid: np.ndarray) -> dict:
    """
    Disk cache of median-on-grid spectra keyed by resolved path.
    Invalidates per file when mtime/size change, or wholesale if grid changes.
    Same Y as a fresh parse — only skips re-reading Ocean txt.
    """
    p = _cache_path(cfg)
    empty = {"entries": {}, "ref_wl": None, "hits": 0, "misses": 0}
    if not p.exists():
        return empty
    try:
        z = np.load(p, allow_pickle=True)
    except Exception:
        return empty
    gk = tuple(float(x) for x in z["grid_key"])
    if gk != _grid_key(grid):
        print(f"[spectrum_cache] grid changed {gk} -> {_grid_key(grid)}; ignoring old cache")
        return empty
    paths = list(z["paths"])
    mtimes = np.asarray(z["mtimes"], float)
    sizes = np.asarray(z["sizes"], np.int64)
    Y = np.asarray(z["Y"], float)
    entries = {}
    for i, path in enumerate(paths):
        entries[str(path)] = {
            "mtime": float(mtimes[i]),
            "size": int(sizes[i]),
            "y": Y[i].copy(),
        }
    ref_wl = np.asarray(z["ref_wl"], float) if "ref_wl" in z.files and z["ref_wl"].size else None
    return {"entries": entries, "ref_wl": ref_wl, "hits": 0, "misses": 0}


def _save_spectrum_cache(cfg: SpectralALConfig, grid: np.ndarray, cache: dict) -> None:
    entries: dict = cache["entries"]
    if not entries:
        return
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(entries.keys())
    mtimes = np.array([entries[p]["mtime"] for p in paths], float)
    sizes = np.array([entries[p]["size"] for p in paths], np.int64)
    Y = np.vstack([entries[p]["y"] for p in paths])
    ref = cache.get("ref_wl")
    payload = {
        "grid_key": np.array(_grid_key(grid), float),
        "paths": np.array(paths, dtype=object),
        "mtimes": mtimes,
        "sizes": sizes,
        "Y": Y,
    }
    if ref is not None and len(np.asarray(ref)):
        payload["ref_wl"] = np.asarray(ref, float)
    else:
        payload["ref_wl"] = np.array([], float)
    np.savez_compressed(_cache_path(cfg), **payload)


def _file_stamp(path: Path) -> tuple[float, int]:
    st = path.stat()
    return float(st.st_mtime), int(st.st_size)


def median_spectrum_cached(
    path: Path,
    grid: np.ndarray,
    cache: dict,
    *,
    ref_wl=None,
) -> np.ndarray:
    """Return median spectrum on grid; parse Ocean file only on cache miss."""
    path = Path(path)
    key = str(path.resolve())
    mtime, size = _file_stamp(path)
    hit = cache["entries"].get(key)
    if hit is not None and hit["mtime"] == mtime and hit["size"] == size and len(hit["y"]) == len(grid):
        cache["hits"] += 1
        return hit["y"].copy()

    cache["misses"] += 1
    try:
        wl, scans = parse_ocean_txt(path)
    except ValueError:
        if ref_wl is None and cache.get("ref_wl") is not None:
            ref_wl = cache["ref_wl"]
        if ref_wl is None:
            raise
        wl, scans = parse_ocean_txt(path, ref_wl=ref_wl)
    if cache.get("ref_wl") is None and wl is not None and len(wl):
        cache["ref_wl"] = np.asarray(wl, float).copy()
    y = median_on_grid(wl, scans, grid)
    cache["entries"][key] = {"mtime": mtime, "size": size, "y": y.copy()}
    return y


def build_dataset(cfg: SpectralALConfig | None = None) -> dict:
    cfg = cfg or SpectralALConfig()
    grid = np.arange(cfg.wl_min, cfg.wl_max + 1e-9, cfg.wl_step)
    cache = _load_spectrum_cache(cfg, grid)
    rows = []
    Y = []
    X = []
    ids = []
    sources = []
    kinds = []

    # --- IHS / DoE ---
    if Path(cfg.ihs_recipes_csv).is_file():
        recipes = pd.read_csv(cfg.ihs_recipes_csv).sort_values("batch_order").reset_index(drop=True)
        for _, r in recipes.iterrows():
            idx = int(r["batch_order"])
            paths = sorted(cfg.share_dir.glob(f"IHS_{idx}_Absorbance__*.txt"))
            if not paths:
                print(f"[skip] no spectrum for batch {idx} {r['id']}")
                continue
            path = paths[-1]
            y = median_spectrum_cached(path, grid, cache)
            flows = [float(r[p]) for p in PUMP_ORDER]
            x = free_norm(flows)
            ids.append(str(r["id"]))
            kinds.append(str(r["kind"]))
            sources.append(path.name)
            X.append(x)
            Y.append(y)
            rows.append(
                {
                    "id": str(r["id"]),
                    "kind": str(r["kind"]),
                    "source": "ihs",
                    "file": path.name,
                    **{f"x_{n}": x[i] for i, n in enumerate(cfg.free_names)},
                }
            )
    else:
        print(f"[warn] IHS recipes CSV missing: {cfg.ihs_recipes_csv} — skipping IHS/doe_sparse")

    # --- chemixtry (unique free-norm) ---
    if Path(cfg.chemixtry_path).is_file():
        chem = parse_chemixtry_designs(cfg.chemixtry_path)
        seen = set()
        for name, flows in sorted(chem.items()):
            fn = free_norm(flows)
            key = tuple(np.round(fn, 4))
            if key in seen:
                continue
            seen.add(key)
            path = _pick_chem_file(cfg.share_dir, name)
            if path is None:
                print(f"[skip] no spectrum for chem {name}")
                continue
            y = median_spectrum_cached(path, grid, cache)
            ids.append(name)
            kinds.append("chemixtry")
            sources.append(path.name)
            X.append(fn)
            Y.append(y)
            rows.append(
                {
                    "id": name,
                    "kind": "chemixtry",
                    "source": "chemixtry",
                    "file": path.name,
                    **{f"x_{n}": fn[i] for i, n in enumerate(cfg.free_names)},
                }
            )
    else:
        print(f"[warn] chemixtry missing: {cfg.chemixtry_path} — skipping chemixtry")

    # --- Bayes AL rounds (BayesN_Absorbance*.txt + recipe from al_rounds/round_NNN) ---
    # Some Ocean dumps omit wavelength header → borrow wl from any IHS file / cache.
    al_rounds = cfg.out_dir / "al_rounds"
    ref_wl = cache.get("ref_wl")
    if ref_wl is None:
        ihs_ref = sorted(cfg.share_dir.glob("IHS_*_Absorbance__*.txt"))
        if ihs_ref:
            # Prefer a cached IHS median path's native wl via one parse if needed
            try:
                ref_wl, _ = parse_ocean_txt(ihs_ref[-1])
                cache["ref_wl"] = np.asarray(ref_wl, float).copy()
            except Exception:
                ref_wl = None
    if al_rounds.is_dir():
        for path in sorted(cfg.share_dir.glob("Bayes*_Absorbance__*.txt")):
            # blank/raw companion files must not enter the AL train set
            if "background" in path.name.lower():
                continue
            m = re.search(r"Bayes(\d+)_Absorbance", path.name, re.I)
            if not m:
                continue
            bid = int(m.group(1))
            rid = f"Bayes{bid}"
            if rid in ids:
                continue
            # Prefer classic round_NNN; fallback aligned_pca/round_NNN (separate AL track).
            round_dirs = [
                al_rounds / f"round_{bid:03d}",
                al_rounds / "aligned_pca" / f"round_{bid:03d}",
            ]
            flows = None
            round_dir = round_dirs[0]
            for rd in round_dirs:
                jp = rd / "next_point.json"
                if jp.exists():
                    d = json.loads(jp.read_text(encoding="utf-8"))
                    flows = {p: float(d.get(f"flow_{p}", 0.0)) for p in PUMP_ORDER}
                    round_dir = rd
                    break
                tp = rd / "selected_velocities.txt"
                if tp.exists():
                    # selected_velocities = [TEOS, Ag, ASC, Cit, PVP, PEG, KOH, CTAB]
                    mm = re.search(r"\[([^\]]+)\]", tp.read_text(encoding="utf-8"))
                    if mm:
                        vals = [float(x.strip()) for x in mm.group(1).split(",")]
                        if len(vals) == len(PUMP_ORDER):
                            flows = dict(zip(PUMP_ORDER, vals))
                            round_dir = rd
                            break
            if flows is None:
                print(f"[skip] Bayes{bid}: spectrum ok but no recipe in {round_dirs[0]} (or aligned_pca)")
                continue
            try:
                y = median_spectrum_cached(path, grid, cache, ref_wl=ref_wl)
            except ValueError:
                print(f"[skip] Bayes{bid}: no wl header and no IHS ref")
                continue
            fn = free_norm(flows)
            ids.append(rid)
            kinds.append("bayes")
            sources.append(path.name)
            X.append(fn)
            Y.append(y)
            rows.append({
                "id": rid,
                "kind": "bayes",
                "source": "bayes",
                "file": path.name,
                **{f"x_{n}": fn[i] for i, n in enumerate(cfg.free_names)},
            })
            print(f"[bayes] added {rid} from {path.name}  Amax={float(np.nanmax(y)):.3f}")

    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    # drop all-nan spectra
    ok = np.isfinite(Y).any(axis=1)
    X, Y = X[ok], Y[ok]
    ids = [i for i, k in zip(ids, ok) if k]
    kinds = [i for i, k in zip(kinds, ok) if k]
    sources = [i for i, k in zip(sources, ok) if k]
    rows = [r for r, k in zip(rows, ok) if k]

    meta = pd.DataFrame(rows)
    desc = pd.DataFrame([descriptors(grid, y, cfg) for y in Y])
    desc.insert(0, "id", ids)
    Yn = np.vstack([shape_norm(y) for y in Y])

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.out_dir / "dataset.npz",
        X=X,
        Y=Y,
        Yn=Yn,
        wl=grid,
        free_names=np.array(cfg.free_names),
        ids=np.array(ids, dtype=object),
        kinds=np.array(kinds, dtype=object),
        sources=np.array(sources, dtype=object),
    )
    meta.to_csv(cfg.out_dir / "meta.csv", index=False)
    desc.to_csv(cfg.out_dir / "descriptors.csv", index=False)
    _save_spectrum_cache(cfg, grid, cache)
    print(
        f"dataset n={len(ids)}  X={X.shape}  Y={Y.shape}  -> {cfg.out_dir}  "
        f"[spectrum_cache hits={cache['hits']} misses={cache['misses']}]"
    )
    return {
        "X": X,
        "Y": Y,
        "Yn": Yn,
        "wl": grid,
        "ids": ids,
        "kinds": kinds,
        "sources": sources,
        "meta": meta,
        "desc": desc,
        "cfg": cfg,
    }


def load_dataset(cfg: SpectralALConfig | None = None, *, rebuild: bool = False) -> dict:
    cfg = cfg or SpectralALConfig()
    p = cfg.out_dir / "dataset.npz"
    if p.exists() and not rebuild:
        z = np.load(p, allow_pickle=True)
        wl = z["wl"]
        # rebuild if cached grid does not match configured working range
        if (
            len(wl)
            and abs(float(wl.min()) - cfg.wl_min) < 0.5
            and abs(float(wl.max()) - cfg.wl_max) < 0.5
        ):
            return {
                "X": z["X"],
                "Y": z["Y"],
                "Yn": z["Yn"],
                "wl": wl,
                "ids": list(z["ids"]),
                "kinds": list(z["kinds"]),
                "sources": list(z["sources"]),
                "meta": pd.read_csv(cfg.out_dir / "meta.csv"),
                "desc": pd.read_csv(cfg.out_dir / "descriptors.csv"),
                "cfg": cfg,
            }
        print(
            f"[rebuild] cached wl {float(wl.min()):.0f}-{float(wl.max()):.0f} "
            f"!= cfg {cfg.wl_min:.0f}-{cfg.wl_max:.0f}"
        )
    return build_dataset(cfg)
