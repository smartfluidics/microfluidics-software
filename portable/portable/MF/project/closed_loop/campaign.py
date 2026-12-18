# -*- coding: utf-8 -*-
"""Closed-loop orchestrator: Optimizer ↔ Lab ↔ Objective until stop."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .lab import LabExecutor, PointResult
from .objective import SpectrumObjective
from .optimizer import Optimizer


@dataclass
class CampaignConfig:
    campaign_dir: str = "campaign_runs"
    save_every_point: bool = True
    skip_failed_observe: bool = False  # if True, failed points are not passed to optimizer.observe
    log_print: bool = True
    # Legacy; kept for compatibility. Status stays open — Ocean USB runs in a
    # subprocess (ocean.usb_isolation) so pumps remain monitorable.
    close_status_while_running: bool = False
    # Max dispensed volume per port name (mL). Keys = LabConfig.ports names.
    # Empty → no stock stop. Example: {"Ag": 40, "ASC": 40, "H2O": 200}
    syringe_budget_ml: dict[str, float] = field(default_factory=dict)


@dataclass
class CampaignState:
    points: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    stop_status: dict[str, Any] = field(default_factory=dict)
    control: str = "idle"  # idle|running|paused|stopping|done|error


class ClosedLoopCampaign:
    """
    Background-friendly campaign loop.

        camp.start()                 # fire-and-forget (Jupyter cell frees)
        camp.pause() / camp.resume()
        camp.stop()
        camp.start(resume=True)      # continue from campaign_dir

    Or blocking: ``await camp.run()`` (tests / scripts).
    """

    def __init__(
        self,
        *,
        lab: LabExecutor,
        objective: SpectrumObjective,
        optimizer: Optimizer,
        config: CampaignConfig | None = None,
        on_point: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.lab = lab
        self.objective = objective
        self.optimizer = optimizer
        self.config = config or CampaignConfig()
        self.on_point = on_point
        self.state = CampaignState()
        Path(self.config.campaign_dir).mkdir(parents=True, exist_ok=True)

        self._task: asyncio.Task | None = None
        self._pause_evt = asyncio.Event()
        self._pause_evt.set()
        self._user_stop = False
        self._error: BaseException | None = None

    def _log(self, msg: str) -> None:
        if self.config.log_print:
            print(f"[Campaign] {msg}")
        log_path = Path(self.config.campaign_dir) / "campaign.log"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

    # ------------------------------------------------------------------
    # control API
    # ------------------------------------------------------------------

    def start(self, *, resume: bool = False) -> asyncio.Task:
        """Start campaign as a background task; returns immediately."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as e:
            raise RuntimeError(
                "camp.start() needs a running asyncio loop (Jupyter). "
                "Or use: await camp.run()"
            ) from e

        if self._task is not None and not self._task.done():
            self._log("already running — ignore start()")
            return self._task

        # Re-running B2 makes a NEW camp object; the OLD task can still own lab.
        other = getattr(self.lab, "_active_campaign", None)
        if other is not None and other is not self:
            ot = getattr(other, "_task", None)
            if ot is not None and not ot.done():
                raise RuntimeError(
                    "На этом lab уже крутится другой camp (часто: повторно "
                    "запустили B2, пока первый ещё бежал). "
                    "Сделай camp.stop() у того объекта или Kernel → Restart, "
                    "потом один camp.start()."
                )
            if getattr(self.lab, "_point_busy", False):
                raise RuntimeError(
                    "lab занят run_one — дождись конца точки или stop, "
                    "потом start."
                )

        if resume:
            self.load()

        # Fail fast before hardware: missing dark freezes Jupyter via input()
        self._preflight()

        self._user_stop = False
        self._error = None
        self._pause_evt.set()
        self.state.control = "running"
        self.state.finished_at = None
        self._status_reopen_after = False
        # Optional legacy close — default False so pumps stay visible in status.
        if (
            getattr(self.config, "close_status_while_running", False)
            and not getattr(self.lab, "dry_run", False)
        ):
            self._status_reopen_after = self._detach_status_window()
        self.lab._active_campaign = self
        self._apply_syringe_budget(reset_used=not resume)
        self._bind_status_lab()
        self._task = loop.create_task(self._run_loop(), name="ClosedLoopCampaign")
        self._log("started in background (pause/resume/stop available)")
        return self._task

    def _apply_syringe_budget(self, *, reset_used: bool = False) -> None:
        budget = getattr(self.config, "syringe_budget_ml", None) or {}
        sb = getattr(self.lab, "syringe_budget", None)
        if sb is None:
            return
        ports = getattr(getattr(self.lab, "config", None), "ports", None)
        sb.set_ports(ports, default_head=str(getattr(self.lab.config, "default_head", "A")))
        # Keep caps already set from Hub UI unless CampaignConfig provides non-empty.
        if budget:
            sb.set_budget_ml(budget)
        if reset_used and not self.state.points:
            sb.reset_used()
        sb.start_tracking()
        if sb.budget_ml:
            self._log(
                "syringe budget mL: "
                + ", ".join(f"{k}={float(v):g}" for k, v in sorted(sb.budget_ml.items()))
            )
        else:
            self._log("syringe budget: no caps (unlimited)")

    def _bind_status_lab(self) -> None:
        """So status window / Hub can show campaign mL totals."""
        lab = self.lab
        for obj in (getattr(lab, "heads", None), getattr(lab, "mf", None)):
            if obj is None:
                continue
            holder = getattr(obj, "_status_window_holder", None)
            if isinstance(holder, dict):
                holder["lab"] = lab
            hub = getattr(obj, "_vitrine_hub", None)
            if hub is not None and hasattr(hub, "attach_lab"):
                hub.attach_lab(lab)
    def _check_syringe_budget(self) -> bool:
        """Return True if stock exhausted → stop campaign."""
        sb = getattr(self.lab, "syringe_budget", None)
        if sb is None:
            return False
        hit = sb.exhausted()
        if not hit:
            return False
        reason = "syringe_budget:" + ",".join(hit)
        self._log(f"STOP — stock limit reached ({reason})")
        req = getattr(self.optimizer, "request_stop", None)
        if callable(req):
            req(reason)
        self._user_stop = True
        return True

    def _preflight(self) -> None:
        """Catch config mistakes that previously killed the kernel mid-run."""
        if getattr(self.lab, "dry_run", False):
            return
        mf = getattr(self.lab, "mf", None)
        if mf is None:
            raise RuntimeError("Lab.mf is None while dry_run=False")
        if not getattr(mf, "connected", False):
            link = getattr(mf, "_link", None)
            client = getattr(link, "modbus_client", None) if link is not None else None
            com = getattr(mf, "com", None)
            active = None
            if client is not None:
                ctx = getattr(client, "ctx", None)
                if ctx is not None and hasattr(ctx, "is_active"):
                    try:
                        active = bool(ctx.is_active())
                    except Exception as e:
                        active = f"<err {e}>"
            raise RuntimeError(
                "MF not connected — await mf.connect() first "
                f"(com={com!r}, client={'yes' if client else 'None'}, "
                f"ctx.is_active={active}). "
                "If you already connected: the Modbus link went inactive after "
                "the timeout — connect again on THIS object, then start:\n"
                "  await mf.connect()\n"
                "  print(mf.connected, mf.com)\n"
                "  camp.lab.mf = mf\n"
                "  camp.start(resume=True)"
            )
        devices = list(getattr(mf, "response_devices", None) or [])
        oceans = [d for d in devices if type(d).__name__ == "OceanSpectrometer"]
        pilatus = [
            d
            for d in devices
            if type(d).__name__ == "PilatusDetector"
            or str(getattr(d, "device_kind", "")).lower() == "pilatus"
        ]
        mode = "ocean"
        try:
            mode = self.lab._norm_measure_mode(
                getattr(self.lab.config, "measure_mode", None) or "ocean"
            )
        except Exception:
            mode = "ocean"

        if mode in ("ocean", "both"):
            if not oceans:
                print(
                    "[Campaign] WARNING: no OceanSpectrometer attached to mf — "
                    "uvvis/blank will not run. mf.attach(response_devices=[ocean])"
                )
                if mode == "ocean":
                    return
            for oc in oceans:
                if getattr(oc, "dark", None) is None:
                    raise RuntimeError(
                        "Ocean dark is None. In this kernel run Ocean dark first:\n"
                        "  await mf.signal_calibrate('dark')\n"
                        "Then re-run closed-loop cell / camp.start()."
                    )
        if mode in ("pilatus", "both"):
            if not pilatus:
                print(
                    "[Campaign] WARNING: no PilatusDetector attached — "
                    "saxs acquire will not run. heads.attach_pilatus(det)"
                )
                if mode == "pilatus":
                    return

        st = getattr(mf, "_status_window_thread", None)
        heads = getattr(self.lab, "heads", None)
        if heads is not None:
            st = getattr(heads, "_status_window_thread", None) or st
        if st is not None and st.is_alive() and oceans:
            iso = any(bool(getattr(oc, "usb_isolation", False)) for oc in oceans)
            self._log(
                "NOTE: status window open — OK; Ocean USB "
                + ("in subprocess (pumps stay visible)" if iso else "in-process (pause around USB)")
            )
        self._log(
            f"preflight OK | mode={mode} | ocean={len(oceans)} | "
            f"pilatus={len(pilatus)} | dark ready={bool(oceans)}"
        )

    def pause(self) -> None:
        """Pause between points; also pauses active MF schedule if any."""
        self._pause_evt.clear()
        self.state.control = "paused"
        self._log("pause requested (between points / current schedule)")
        self._ctrl_call("pause")

    def resume(self) -> None:
        """Unpause a live run. After error/done the background task is dead —
        resume alone cannot revive it; use ``camp.start(resume=True)`` once MF is connected.
        """
        self._pause_evt.set()
        self._log("resume")
        self._ctrl_call("resume")
        task_dead = self._task is None or self._task.done()
        if task_dead:
            self.state.control = "error" if self._error is not None else (
                "done" if self.state.finished_at else "idle"
            )
            self._log(
                "resume ignored: campaign task is not running "
                f"(control was dead/error). After mf.connect() run: "
                "camp.start(resume=True)"
            )
            return
        self.state.control = "running"

    def stop(self) -> None:
        """Stop after current point finishes fluidics interrupt via mf.stop."""
        self._user_stop = True
        self.state.control = "stopping"
        self._pause_evt.set()
        req = getattr(self.optimizer, "request_stop", None)
        if callable(req):
            req("user stop")
        self._log("stop requested")
        self._ctrl_call("stop")

    def status(self) -> dict[str, Any]:
        return {
            "control": self.state.control,
            "n_points": len(self.state.points),
            "task_done": None if self._task is None else self._task.done(),
            "paused": not self._pause_evt.is_set(),
            "user_stop": self._user_stop,
            "error": None if self._error is None else repr(self._error),
            "optimizer": self.optimizer.status(),
        }

    def _ctrl_target(self):
        """Prefer MFHeads (pause/stop both); else primary mf."""
        heads = getattr(self.lab, "heads", None)
        if heads is not None:
            return heads
        return getattr(self.lab, "mf", None)

    def _ctrl_call(self, name: str) -> None:
        target = self._ctrl_target()
        if target is None:
            return
        fn = getattr(target, name, None)
        if not callable(fn):
            # stop on heads is async — fire and forget via primary loop if needed
            if name == "stop":
                mf = getattr(self.lab, "mf", None)
                fn2 = getattr(mf, "stop", None) if mf is not None else None
                if callable(fn2):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(fn2())
                    except Exception as e:
                        self._log(f"mf.stop warning: {e}")
            return
        try:
            result = fn()
            if inspect.isawaitable(result):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(result)
                except RuntimeError:
                    pass
        except Exception as e:
            self._log(f"{type(target).__name__}.{name} warning: {e}")

    def _set_campaign_status_pause(self, paused: bool) -> None:
        target = self._ctrl_target()
        if target is None:
            return
        fn = getattr(target, "set_status_campaign_pause", None)
        if callable(fn):
            try:
                fn(paused)
            except Exception as e:
                self._log(f"status campaign_pause warning: {e}")
            return
        # fallback: ordinary pause on primary
        mf = getattr(self.lab, "mf", None)
        pause = getattr(mf, "pause_status_poll", None) if mf is not None else None
        if callable(pause):
            pause(bool(paused), hard=True)

    def _detach_status_window(self) -> bool:
        """Close status window thread-safely. Returns whether to reopen later."""
        target = self._ctrl_target()
        if target is None:
            target = getattr(self.lab, "mf", None)
        if target is None:
            return False
        open_fn = getattr(target, "status_window_open", None)
        was_open = bool(callable(open_fn) and open_fn())
        if not was_open:
            # also check primary mf
            mf = getattr(self.lab, "mf", None)
            open2 = getattr(mf, "status_window_open", None) if mf is not None else None
            was_open = bool(callable(open2) and open2())
            if was_open:
                target = mf
        if not was_open:
            return False
        self._log(
            "closing status window for campaign "
            "(Tk mainloop + Ocean USB = kernel death on this PC)"
        )
        close = getattr(target, "close_status_window", None)
        if callable(close):
            try:
                close(wait=3.0)
            except TypeError:
                close()
        time.sleep(0.35)
        return True

    def _reopen_status_window(self) -> None:
        target = self._ctrl_target()
        if target is None:
            target = getattr(self.lab, "mf", None)
        if target is None:
            return
        open_fn = getattr(target, "open_status_window", None)
        if not callable(open_fn):
            return
        try:
            open_fn(force=True)
            self._log("status window reopened after campaign")
        except Exception as e:
            self._log(f"status reopen warning: {e}")

    # ------------------------------------------------------------------
    # persistence / resume
    # ------------------------------------------------------------------

    def load(self, campaign_dir: str | Path | None = None) -> int:
        """Load points + optimizer state from disk; set Lab counter. Returns n points."""
        root = Path(campaign_dir or self.config.campaign_dir)
        state_path = root / "state.json"
        if not state_path.exists():
            self._log(f"load: no state.json in {root} — fresh start")
            return 0

        data = json.loads(state_path.read_text(encoding="utf-8"))
        self.state.points = list(data.get("points") or [])
        self.state.started_at = float(data.get("started_at") or time.time())
        self.state.finished_at = None
        self.state.stop_status = {}
        max_n = 0
        for p in self.state.points:
            try:
                max_n = max(max_n, int(p.get("n") or 0))
            except Exception:
                pass
        self.lab.reset_counter(max_n)

        opt_path = root / "optimizer_state.json"
        load_state = getattr(self.optimizer, "load_state", None)
        if callable(load_state) and opt_path.exists():
            load_state(opt_path)
        else:
            # rebuild optimizer history lightly from points if no opt state
            for rec in self.state.points:
                y = rec.get("y")
                failed = not bool(rec.get("valid", True))
                x = dict(rec.get("x") or {})
                if rec.get("phase"):
                    x["_phase"] = rec["phase"]
                try:
                    self.optimizer.observe(
                        x,
                        None if failed else y,
                        metrics=dict(rec.get("metrics") or {}),
                        meta={"n": rec.get("n"), "resumed": True},
                        failed=failed,
                    )
                except Exception as e:
                    self._log(f"load observe warning: {e}")

        sb_data = data.get("syringe_budget")
        sb = getattr(self.lab, "syringe_budget", None)
        if sb is not None and sb_data:
            sb.load_dict(sb_data)
            # Re-apply current config caps (may have changed in notebook).
            sb.set_budget_ml(getattr(self.config, "syringe_budget_ml", None) or {})
        elif sb is not None:
            # Rebuild usage from saved point schedules if present.
            sb.reset_used()
            sb.set_ports(
                getattr(self.lab.config, "ports", None),
                default_head=str(getattr(self.lab.config, "default_head", "A")),
            )
            sb.set_budget_ml(getattr(self.config, "syringe_budget_ml", None) or {})
            for rec in self.state.points:
                used = (rec.get("meta") or {}).get("volume_used_ml")
                # Prefer cumulative snapshot from last point if available.
                if used and rec is self.state.points[-1]:
                    sb.used_ul = {str(k): float(v) * 1000.0 for k, v in used.items()}

        self._log(f"loaded {len(self.state.points)} points from {root} (lab n={max_n})")
        return len(self.state.points)

    # ------------------------------------------------------------------
    # run
    # ------------------------------------------------------------------

    async def run(self, *, resume: bool = False) -> CampaignState:
        """Blocking run (await until stop)."""
        if resume:
            self.load()
        self._preflight()
        self._user_stop = False
        self._pause_evt.set()
        self._status_reopen_after = False
        if (
            getattr(self.config, "close_status_while_running", False)
            and not getattr(self.lab, "dry_run", False)
        ):
            self._status_reopen_after = self._detach_status_window()
        return await self._run_loop()

    async def _run_loop(self) -> CampaignState:
        if not self.state.points:
            self.state.started_at = time.time()
        root = Path(self.config.campaign_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.state.control = "running"
        self._log("start")
        self._log(f"results dir: {root.resolve()}")
        self._log("writes: points.csv, state.json, campaign.log, spectra in lab.scans_dir")
        # SpectrumObjective.maximize drives RecipeGen/target y.
        # Aligned-PCA tracks probe_unc with its own StopCriteria — do not clobber.
        try:
            if not hasattr(self.optimizer, "acq_mode"):
                self.optimizer.stop.maximize = bool(self.objective.config.maximize)
        except Exception:
            pass

        # Do NOT sticky-pause status for the whole campaign — user needs live pumps.
        # Ocean blank/acquire use USB subprocess (usb_isolation) instead.
        reopen_status = bool(getattr(self, "_status_reopen_after", False))
        self._apply_syringe_budget(reset_used=not bool(self.state.points))
        self._bind_status_lab()
        try:
            while not self.optimizer.should_stop() and not self._user_stop:
                # between-points pause
                if not self._pause_evt.is_set():
                    self.state.control = "paused"
                    self._log("paused — waiting for resume()")
                await self._pause_evt.wait()
                if self._user_stop or self.optimizer.should_stop():
                    break
                self.state.control = "running"

                # suggest is pure-numpy now (no scipy in Jupyter). Still offload
                # so status Modbus callbacks stay responsive.
                self._log("suggest…")
                try:
                    x = await asyncio.to_thread(self.optimizer.suggest)
                except Exception as e:
                    self._log(f"suggest FAILED: {e!r}")
                    raise
                self._log(
                    f"suggest ok { {k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()} }"
                )

                self._log(f"run_one n→{self.lab._n + 1} …")
                point: PointResult = await self.lab.run_one(x)
                self._log(f"run_one done n={point.n}")
                if self._user_stop:
                    self._log(f"stop during/after point {point.n}")
                    break

                ev_point = getattr(self.objective, "evaluate_point", None)
                if callable(ev_point):
                    feats = ev_point(point)
                else:
                    feats = self.objective.evaluate(point.sample_path)
                # handoff-style peak/alive processor (numpy-only; never crashes kernel)
                # Skip for TIFF/SAXS primary paths.
                try:
                    from .processor import process_spectrum

                    sp = str(point.sample_path or "")
                    if sp.lower().endswith((".tif", ".tiff", ".cbf", ".edf", ".img")):
                        raise RuntimeError("skip UV processor for SAXS image")
                    proc = process_spectrum(point.sample_path)
                    if isinstance(feats.metrics, dict):
                        feats.metrics.update(
                            {k: v for k, v in proc.items() if isinstance(v, (int, float, bool))}
                        )
                    self._log(
                        f"processor | alive={proc.get('proc_alive')} "
                        f"lmax={proc.get('proc_lmax')} amax={proc.get('proc_amax')}"
                    )
                except Exception as e:
                    self._log(f"processor warning: {e}")

                sched_path = root / "schedules" / f"exp_{point.n:03d}.csv"
                try:
                    sched_path.parent.mkdir(parents=True, exist_ok=True)
                    point.schedule.to_csv(sched_path, index=False)
                except Exception as e:
                    self._log(f"schedule save warning: {e}")
                    sched_path = None

                record = {
                    "n": point.n,
                    "x": point.x,
                    "sample_path": point.sample_path,
                    "background_path": point.background_path,
                    "schedule_path": str(sched_path) if sched_path is not None else "",
                    "tube_index": point.tube_index,
                    "phase": x.get("_phase"),
                    "y": feats.y,
                    "valid": feats.valid,
                    "gates_ok": getattr(feats, "gates_ok", True),
                    "reason": feats.reason,
                    "metrics": dict(feats.metrics),
                    "features": feats.as_dict(),
                    "meta": dict(getattr(point, "meta", None) or {}),
                }
                self.state.points.append(record)

                if feats.valid:
                    self.optimizer.observe(
                        point.x if point.x else dict(x),
                        feats.y,
                        metrics=feats.metrics,
                        meta={
                            "sample_path": point.sample_path,
                            "background_path": point.background_path,
                            "n": point.n,
                        },
                        failed=False,
                    )
                    self._log(
                        f"point {point.n} ok | y={feats.y:.6g} | metrics={feats.metrics} | "
                        f"file={point.sample_path}"
                    )
                else:
                    if not self.config.skip_failed_observe:
                        self.optimizer.observe(
                            point.x if point.x else dict(x),
                            None,
                            metrics=feats.metrics,
                            meta={"reason": feats.reason, "n": point.n},
                            failed=True,
                        )
                    self._log(
                        f"point {point.n} FAILED | {feats.reason} | file={point.sample_path}"
                    )
                    # Missing spectrum / parse errors: stop — do not burn next recipes.
                    reason_l = str(feats.reason or "").lower()
                    if (
                        "no such file" in reason_l
                        or "parse_error" in reason_l
                        or "sample file missing" in reason_l
                    ):
                        self._user_stop = True
                        self._log(
                            "STOP — measure/spectrum failed; "
                            "fix Ocean/Snap before camp.start(resume)"
                        )

                if self.on_point is not None:
                    self.on_point(record)

                # Stock budget (mL) after this point's schedule volumes.
                try:
                    block = getattr(self.lab.syringe_budget, "format_block", lambda: "")()
                    if block:
                        self._log("volumes\n" + block)
                except Exception:
                    pass
                if self._check_syringe_budget():
                    if self.config.save_every_point:
                        self.save()
                    break

                if self.config.save_every_point:
                    self.save()

            self.state.finished_at = time.time()
            self.state.stop_status = dict(self.optimizer.status())
            self.state.control = "done"
            self._log(f"stop | {self.state.stop_status}")
            self.save()
            return self.state
        except Exception as e:
            import traceback

            self._error = e
            self.state.control = "error"
            self._log(f"ERROR: {e!r}")
            # Full traceback to campaign.log — needed for RecursionError forensics
            try:
                self._log(traceback.format_exc())
            except Exception:
                pass
            self.save()
            raise
        finally:
            if reopen_status:
                try:
                    self._reopen_status_window()
                except Exception as e:
                    self._log(f"status reopen failed: {e}")
            self._status_reopen_after = False

    def _write_points_csv(self, root: Path) -> Path:
        """Flat table: one row per point — flows + y + metrics + file paths."""
        rows = []
        for rec in self.state.points:
            row: dict[str, Any] = {
                "n": rec.get("n"),
                "phase": rec.get("phase"),
                "y": rec.get("y"),
                "valid": rec.get("valid"),
                "gates_ok": rec.get("gates_ok"),
                "reason": rec.get("reason", ""),
                "sample_path": rec.get("sample_path"),
                "background_path": rec.get("background_path"),
                "schedule_path": rec.get("schedule_path"),
                "tube_index": rec.get("tube_index"),
            }
            for k, v in (rec.get("x") or {}).items():
                row[f"x_{k}"] = v
            for k, v in (rec.get("metrics") or {}).items():
                row[f"m_{k}"] = v
            rows.append(row)
        path = root / "points.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def save(self) -> Path:
        root = Path(self.config.campaign_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "state.json"
        # Hard guard: never overwrite a longer on-disk campaign with a shorter
        # in-memory one (classic Jupyter hazard: re-ran camp=... cell, then error save).
        n_mem = len(self.state.points)
        if path.exists():
            try:
                disk_n = len(json.loads(path.read_text(encoding="utf-8")).get("points") or [])
            except Exception:
                disk_n = 0
            if disk_n > 0 and n_mem < disk_n:
                self._log(
                    f"SAVE BLOCKED: memory has {n_mem} points but disk has {disk_n}. "
                    "Refusing to wipe. Fix: camp.load() or camp.start(resume=True) "
                    "on the live camp (same mf object you connected)."
                )
                return path
        payload = {
            "points": self.state.points,
            "started_at": self.state.started_at,
            "finished_at": self.state.finished_at,
            "control": self.state.control,
            "stop_status": self.state.stop_status or self.optimizer.status(),
            "objective": {
                "metrics": list(self.objective.config.metrics),
                "primary": self.objective.config.primary,
                "maximize": self.objective.config.maximize,
                "window_nm": self.objective.config.window_nm,
                "mode": getattr(self.objective.config, "mode", "maximize"),
            },
            "paths": {
                "campaign_dir": str(root.resolve()),
                "points_csv": str((root / "points.csv").resolve()),
                "state_json": str(path.resolve()),
                "log": str((root / "campaign.log").resolve()),
            },
            "syringe_budget": (
                self.lab.syringe_budget.as_dict()
                if getattr(self.lab, "syringe_budget", None) is not None
                else {}
            ),
            "syringe_budget_ml": dict(getattr(self.config, "syringe_budget_ml", None) or {}),
        }
        chem = getattr(self.optimizer, "chemistry", None)
        if chem is not None:
            payload["chemistry"] = chem.describe()
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        try:
            csv_path = self._write_points_csv(root)
            self._log(f"saved {csv_path.name} ({len(self.state.points)} rows)")
        except Exception as e:
            self._log(f"points.csv warning: {e}")
        try:
            save_state = getattr(self.optimizer, "save_state", None)
            if callable(save_state):
                save_state(root / "optimizer_state.json")
        except Exception as e:
            self._log(f"optimizer save_state warning: {e}")
        return path
