# -*- coding: utf-8 -*-
"""
Hub = витрина над ТЕМ ЖЕ DeviceOwner.

Не второй connect и не второй мозг — только HTTP/SSE к уже существующему
владельцу, либо Owner, созданный при старте Hub.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from .snapshot import (
    head_snapshot,
    latest_tiff_in_dirs,
    saxs_frame_to_json,
    spectrum_to_json,
)


class Hub:
    def __init__(
        self,
        *,
        config: str | Path = "sample_config.yml",
        heads_json: str | Path = "mf_heads.json",
        with_ocean: bool = True,
        status_interval_s: float = 0.75,
        spectrum_interval_s: float = 2.0,
        saxs_interval_s: float = 1.5,
        host: str = "127.0.0.1",
        port: int = 8765,
        owner: Any | None = None,
    ):
        self.config = Path(config)
        self.heads_json = Path(heads_json)
        self.with_ocean = with_ocean
        self.status_interval_s = float(status_interval_s)
        self.spectrum_interval_s = float(spectrum_interval_s)
        self.saxs_interval_s = float(saxs_interval_s)
        self.host = host
        self.port = int(port)

        self.owner = owner  # DeviceOwner / MFHeads
        self.heads = owner
        self.mf_a = None
        self.mf_b = None
        self.ocean = None
        self.pilatus = None
        self.lab = None
        self._saxs_seen_key: str | None = None
        self._saxs_thumb_png: bytes | None = None
        self._saxs_thumb_mtime: float = 0.0

        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "ok": False,
            "ts": 0.0,
            "message": "starting",
            "heads": {},
            "spectrum": None,
            "saxs": None,
            "supervisor": {},
            "budget": {"tracking": False, "rows": []},
        }
        self._stop = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._http_thread: threading.Thread | None = None
        self._created_owner = False

    @property
    def public_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _publish(self, **kwargs) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["ts"] = time.time()

    async def start_devices(self, *, require_devices: bool = False, viewer: bool = False) -> None:
        from supervised.owner import DeviceOwner, get_active_owner

        root = Path(__file__).resolve().parents[1]
        cfg = self.config if self.config.is_file() else root / self.config
        hj = self.heads_json if self.heads_json.is_file() else root / self.heads_json

        connect_err: str | None = None
        if self.owner is None:
            existing = get_active_owner()
            if existing is not None and existing._owns_session:
                raise RuntimeError(
                    "Hub: DeviceOwner уже активен в этом процессе (notebook?). "
                    "Либо используй витрину без второго Hub.connect, "
                    "либо сначала disconnect_all()."
                )
            self.owner = DeviceOwner(str(cfg))
            self._created_owner = True
            if viewer:
                print("[hub] viewer mode: skip MF connect (SAXS folder + HTTP only)")
            else:
                try:
                    await self.owner.connect_saved(str(hj))
                except Exception as e:
                    connect_err = str(e)
                    print(f"[hub] MF connect failed — витрина всё равно поднимется: {e}")
                    if require_devices:
                        raise
        self.heads = self.owner
        self.mf_a = self.owner.get("A") if self.owner is not None else None
        self.mf_b = self.owner.get("B") if self.owner is not None else None

        if (
            not viewer
            and self.with_ocean
            and self.owner is not None
            and getattr(self.owner, "_ocean", None) is None
        ):
            try:
                from ocean import OceanSpectrometer

                self.ocean = OceanSpectrometer()
                self.owner.attach_ocean(self.ocean)
            except Exception as e:
                print(f"[hub] ocean skip: {e}")
                self.ocean = None
        else:
            self.ocean = getattr(self.owner, "_ocean", None) if self.owner else None

        try:
            sup = self.owner.supervisor_stats() if self.owner else {}
        except Exception:
            sup = {}
        msg = "connected"
        if viewer:
            msg = "viewer (no pumps)"
        elif connect_err:
            msg = "viewer: pumps offline"
        self._publish(
            ok=True,
            message=msg,
            heads={},
            supervisor=sup,
            connect_error=connect_err,
        )
        print(
            f"[hub] vitrine on DeviceOwner | A={getattr(self.mf_a, 'com', None)} "
            f"B={getattr(self.mf_b, 'com', None)} ocean={self.ocean is not None} "
            f"msg={msg}"
        )

    def attach_lab(self, lab: Any) -> None:
        self.lab = lab
        self._publish(budget=self._budget_snapshot())

    def _budget_snapshot(self) -> dict:
        lab = self.lab
        if lab is None and self.owner is not None:
            # camp may have stashed lab on status holder
            for obj in (self.owner, self.mf_a, self.mf_b):
                if obj is None:
                    continue
                holder = getattr(obj, "_status_window_holder", None)
                if isinstance(holder, dict) and holder.get("lab") is not None:
                    lab = holder["lab"]
                    self.lab = lab
                    break
        sb = getattr(lab, "syringe_budget", None) if lab is not None else None
        if sb is None:
            return {"tracking": False, "rows": []}
        try:
            return {"tracking": bool(sb.tracking), "rows": sb.hub_rows()}
        except Exception as e:
            return {"tracking": False, "rows": [], "error": str(e)}

    async def _poll_status(self) -> None:
        while not self._stop.is_set():
            heads_out = {}
            for role, mf in (("A", self.mf_a), ("B", self.mf_b)):
                if mf is None:
                    continue
                heads_out[role] = await head_snapshot(role, mf)
            # Late Ocean: also refresh pointer every status tick.
            self._sync_ocean_from_owner()
            sup = self.owner.supervisor_stats() if self.owner else {}
            self._sync_pilatus_from_owner()
            self._publish(
                ok=True,
                message="live",
                heads=heads_out,
                supervisor=sup,
                ocean=self.ocean is not None,
                pilatus=self.pilatus is not None,
                budget=self._budget_snapshot(),
            )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.status_interval_s)
            except asyncio.TimeoutError:
                pass

    def _discover_ocean(self) -> Any:
        owner = self.owner
        if owner is not None:
            o = getattr(owner, "_ocean", None)
            if o is not None:
                return o
        for mf in (self.mf_a, self.mf_b):
            if mf is None:
                continue
            for d in list(getattr(mf, "response_devices", None) or []):
                if d is not None and callable(getattr(d, "preview_spectrum", None)):
                    return d
        return None

    def _sync_ocean_from_owner(self) -> Any:
        """Ocean часто attach'ят ПОСЛЕ start_vitrine — подхватываем на лету."""
        if self.ocean is not None:
            return self.ocean
        ocean = self._discover_ocean()
        if ocean is not None:
            self.ocean = ocean
            self.with_ocean = True
            if self.owner is not None and getattr(self.owner, "_ocean", None) is None:
                try:
                    self.owner._ocean = ocean
                except Exception:
                    pass
            print("[hub] ocean attached to vitrine (late)")
        return self.ocean

    def set_ocean(self, ocean: Any) -> None:
        self.ocean = ocean
        self.with_ocean = ocean is not None
        if ocean is not None and self.owner is not None:
            try:
                self.owner._ocean = ocean
            except Exception:
                pass
        if ocean is not None:
            with self._lock:
                self._state.pop("spectrum_error", None)

    def _discover_pilatus(self) -> Any:
        owner = self.owner
        if owner is not None:
            p = getattr(owner, "_pilatus", None)
            if p is not None:
                return p
        for mf in (self.mf_a, self.mf_b):
            if mf is None:
                continue
            for d in list(getattr(mf, "response_devices", None) or []):
                if d is None:
                    continue
                if type(d).__name__ == "PilatusDetector" or getattr(d, "device_kind", None) == "pilatus":
                    return d
        return None

    def _sync_pilatus_from_owner(self) -> Any:
        if self.pilatus is not None:
            return self.pilatus
        det = self._discover_pilatus()
        if det is not None:
            self.pilatus = det
            if self.owner is not None and getattr(self.owner, "_pilatus", None) is None:
                try:
                    self.owner._pilatus = det
                except Exception:
                    pass
            print("[hub] pilatus attached to vitrine (late)")
        return self.pilatus

    def set_pilatus(self, detector: Any) -> None:
        self.pilatus = detector
        if detector is not None and self.owner is not None:
            try:
                self.owner._pilatus = detector
            except Exception:
                pass
        if detector is not None:
            with self._lock:
                self._state.pop("saxs_error", None)
            self._saxs_seen_key = None

    def _saxs_watch_dirs(self) -> list[str]:
        """Folders to scan for the newest TIFF (current shoot folder first)."""
        dirs: list[str] = []
        lab = self.lab
        if lab is None:
            self._budget_snapshot()
            lab = self.lab
        cfg = getattr(lab, "config", None) if lab is not None else None
        for key in ("saxs_dir", "scans_dir"):
            val = getattr(cfg, key, None) if cfg is not None else None
            if val:
                dirs.append(str(val))
        det = self._sync_pilatus_from_owner()
        if det is not None:
            dcfg = getattr(det, "_cfg", None) or {}
            for key in ("local_root", "archive_dir", "image_path"):
                val = dcfg.get(key)
                if not val:
                    continue
                p = Path(str(val))
                if key == "archive_dir" and not p.is_absolute():
                    p = Path(__file__).resolve().parents[1] / p
                dirs.append(str(p))
            for key in ("last_archive_path", "last_nfs_path", "last_path"):
                lp = getattr(det, key, None)
                if lp:
                    parent = str(Path(str(lp)).parent)
                    if parent and parent not in (".", ""):
                        dirs.append(parent)
        # Defaults: NFS window + local archive
        root = Path(__file__).resolve().parents[1]
        dirs.extend(
            [
                r"L:\\",
                str(root / "scans" / "saxs_archive"),
                str(root / "scans" / "saxs_prescribed"),
            ]
        )
        # de-dupe preserve order
        out: list[str] = []
        seen: set[str] = set()
        for d in dirs:
            k = d.rstrip("\\/") or d
            if k.lower() in seen:
                continue
            seen.add(k.lower())
            out.append(d)
        return out

    def _resolve_latest_saxs_path(self) -> tuple[str | None, str | None, str | None]:
        """Return (path, nfs_hint, status) for the newest frame to show."""
        det = self._sync_pilatus_from_owner()
        status = getattr(det, "last_status", None) if det is not None else None
        nfs = getattr(det, "last_nfs_path", None) if det is not None else None
        candidates: list[Path] = []
        from hub.snapshot import _is_sample_tiff

        if det is not None:
            for key in ("last_path", "last_archive_path", "last_nfs_path"):
                raw = getattr(det, key, None)
                if not raw:
                    continue
                p = Path(str(raw))
                if p.is_file() and _is_sample_tiff(p):
                    candidates.append(p)
        latest = latest_tiff_in_dirs(self._saxs_watch_dirs())
        if latest is not None:
            candidates.append(latest)
        if not candidates:
            return None, nfs, status
        best = max(candidates, key=lambda p: p.stat().st_mtime)
        return str(best), nfs, status or "folder"

    async def _poll_saxs(self) -> None:
        """Show newest TIFF from current SAXS folder (not only after acquire)."""
        while not self._stop.is_set():
            try:
                path, nfs, status = await asyncio.to_thread(self._resolve_latest_saxs_path)
                if path:
                    try:
                        mtime = Path(path).stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    key = f"{path}|{mtime:.3f}"
                    if key != self._saxs_seen_key:
                        frame = await asyncio.to_thread(
                            lambda p=path, n=nfs, s=status: saxs_frame_to_json(
                                p, nfs_path=n, status=s, include_b64=True
                            )
                        )
                        with self._lock:
                            if frame is not None:
                                png = frame.pop("_thumb_png", None)
                                if isinstance(png, (bytes, bytearray)):
                                    self._saxs_thumb_png = bytes(png)
                                    self._saxs_thumb_mtime = float(frame.get("mtime") or mtime)
                                self._state["saxs"] = frame
                                if frame.get("error"):
                                    self._state["saxs_error"] = str(frame["error"])
                                else:
                                    self._state.pop("saxs_error", None)
                                self._saxs_seen_key = key
                            self._state["ts"] = time.time()
                else:
                    with self._lock:
                        if self._state.get("saxs") is None:
                            self._state["saxs_error"] = (
                                "нет TIFF в текущей папке "
                                "(L:\\ / scans/saxs_archive / lab.saxs_dir)"
                            )
            except Exception as e:
                with self._lock:
                    self._state["saxs_error"] = str(e)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.saxs_interval_s)
            except asyncio.TimeoutError:
                pass

    def get_saxs_thumb_png(self) -> tuple[bytes | None, float]:
        with self._lock:
            return self._saxs_thumb_png, float(self._saxs_thumb_mtime or 0.0)

    async def _poll_spectrum(self) -> None:
        while not self._stop.is_set():
            ocean = self._sync_ocean_from_owner()
            if ocean is not None:
                try:
                    preview = await asyncio.to_thread(
                        lambda o=ocean: o.preview_spectrum(timeout_s=15.0)
                    )
                    if isinstance(preview, dict) and preview.get("error"):
                        with self._lock:
                            self._state["spectrum_error"] = str(preview["error"])
                    else:
                        spec = spectrum_to_json(preview)
                        if spec is not None:
                            with self._lock:
                                self._state["spectrum"] = spec
                                self._state.pop("spectrum_error", None)
                                self._state["ts"] = time.time()
                        elif preview is None:
                            with self._lock:
                                self._state["spectrum_error"] = (
                                    "preview skipped (busy/acquire)"
                                )
                except Exception as e:
                    with self._lock:
                        self._state["spectrum_error"] = str(e)
            else:
                with self._lock:
                    self._state["spectrum_error"] = (
                        "no Ocean on Owner — connect Ocean, then "
                        "heads.attach_ocean(ocean) or start_vitrine() again"
                    )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.spectrum_interval_s)
            except asyncio.TimeoutError:
                pass

    def attach_owner(self, owner: Any) -> None:
        """Привязать уже подключённый DeviceOwner — без второго connect."""
        self.owner = owner
        self.heads = owner
        self.mf_a = owner.get("A") if hasattr(owner, "get") else None
        self.mf_b = owner.get("B") if hasattr(owner, "get") else None
        self.ocean = getattr(owner, "_ocean", None)
        self.with_ocean = self.ocean is not None
        self.pilatus = getattr(owner, "_pilatus", None)
        self._created_owner = False
        self._publish(
            ok=True,
            message="live",
            heads={},
            supervisor=owner.supervisor_stats() if hasattr(owner, "supervisor_stats") else {},
            ocean=self.ocean is not None,
            pilatus=self.pilatus is not None,
        )

    def start_vitrine_background(self) -> None:
        """
        HTTP + poll-задачи на текущем asyncio loop (рядом с кампанией).
        Owner уже должен быть подключён (attach_owner / start_devices).
        """
        if self.owner is None:
            raise RuntimeError("Hub.start_vitrine_background: нет owner")
        if self._loop is not None and getattr(self, "_bg_tasks", None):
            print("[hub] vitrine already running")
            return
        self._stop = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        if self.mf_a is None and self.owner is not None:
            self.attach_owner(self.owner)
        self._start_http()
        self._bg_tasks = [
            self._loop.create_task(self._poll_status(), name="hub-status"),
            self._loop.create_task(self._poll_spectrum(), name="hub-spectrum"),
            self._loop.create_task(self._poll_saxs(), name="hub-saxs"),
        ]
        print(f"[hub] vitrine http://{self.host}:{self.port}/  (same Owner, no second connect)")

    async def run_forever(
        self,
        *,
        require_devices: bool = False,
        viewer: bool = False,
    ) -> None:
        self._loop = asyncio.get_running_loop()
        await self.start_devices(require_devices=require_devices, viewer=viewer)
        self._start_http()
        print(f"[hub] open http://{self.host}:{self.port}/")
        await asyncio.gather(
            self._poll_status(), self._poll_spectrum(), self._poll_saxs()
        )

    def _start_http(self) -> None:
        from .http_vitrine import serve_in_thread

        # idempotent-ish: if server already up, skip
        if getattr(self, "_http_thread", None) is not None and self._http_thread.is_alive():
            return
        self._http_thread = serve_in_thread(self, host=self.host, port=self.port)

    async def stop(self) -> None:
        self._stop.set()
        for t in list(getattr(self, "_bg_tasks", None) or []):
            t.cancel()
        self._bg_tasks = []
        srv = getattr(self, "_http_server", None)
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            self._http_server = None
        self._http_thread = None
        if self._created_owner and self.owner is not None:
            try:
                await self.owner.disconnect_all()
            except Exception as e:
                print(f"[hub] disconnect: {e}")
        self._publish(ok=False, message="stopped")
        self._loop = None

    def submit(self, coro):
        if self._loop is None:
            raise RuntimeError("hub loop not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def cmd_valves_close(self, role: str | None = None) -> dict:
        targets = []
        if role in (None, "", "all", "A") and self.mf_a:
            targets.append(("A", self.mf_a))
        if role in (None, "", "all", "B") and self.mf_b:
            targets.append(("B", self.mf_b))
        out = {}
        for name, mf in targets:
            await mf.valves_close()
            out[name] = "ok"
        return out

    def cmd_budget_set(self, budget_ml: dict | None) -> dict:
        """
        Set/replace syringe caps from Hub UI.
        Keys = port names; empty/None values clear that cap.
        """
        lab = self.lab
        if lab is None:
            # ensure lab discovery
            self._budget_snapshot()
            lab = self.lab
        if lab is None or getattr(lab, "syringe_budget", None) is None:
            raise RuntimeError(
                "нет lab.syringe_budget — сначала выполни ячейку Lab в notebook"
            )
        sb = lab.syringe_budget
        ports = getattr(getattr(lab, "config", None), "ports", None)
        sb.set_ports(ports, default_head=str(getattr(lab.config, "default_head", "A")))
        # Merge: keep unspecified keys; update provided.
        merged = dict(sb.budget_ml)
        for k, v in (budget_ml or {}).items():
            name = str(k)
            if v is None or v == "":
                merged.pop(name, None)
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv <= 0:
                merged.pop(name, None)
            else:
                merged[name] = fv
        sb.set_budget_ml(merged)
        # Mirror into CampaignConfig if a camp is live.
        camp = getattr(lab, "_active_campaign", None)
        if camp is not None and getattr(camp, "config", None) is not None:
            try:
                camp.config.syringe_budget_ml = dict(sb.budget_ml)
            except Exception:
                pass
        snap = self._budget_snapshot()
        self._publish(budget=snap)
        return snap
