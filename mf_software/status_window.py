# -*- coding: utf-8 -*-
"""
Desktop status window for MF (tkinter).

    MF.open_status_window()
    MF.open_status_window(force=True)  # after reconnect / kernel restart
    MFHeads.open_status_window()       # ONE window, both heads A+B

Важно: опрос Modbus и кнопки НЕ блокируют Tk-поток (иначе UI/Jupyter «падают»).
Не открывай два Tk сразу (статус + Ocean tuner) — на этой Windows машине
это убивает Jupyter kernel.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any


def _orphan_tk_vars(*vars: Any) -> None:
    """
    Stop tk.Variable.__del__ from talking to Tcl after the root is gone.

    Otherwise Jupyter GC on another thread prints:
      RuntimeError: main thread is not in main loop
    (Exception ignored — noisy, not fatal). Call on the Tk thread around destroy.
    """
    for v in vars:
        if v is None:
            continue
        try:
            # pylint: disable=protected-access
            v._tk = None  # type: ignore[attr-defined]
        except Exception:
            pass


def _normalize_targets(mf=None, *, heads=None, mfs=None) -> list[tuple[str, Any]]:
    """→ [(label, mf), ...]"""
    if heads is not None:
        roles = list(getattr(heads, "roles", None) or [])
        if not roles and hasattr(heads, "_heads"):
            roles = list(heads._heads.keys())
        out = []
        for role in roles:
            out.append((str(role), heads[role]))
        if out:
            return out
    if mfs is not None:
        out = []
        for item in mfs:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                out.append((str(item[0]), item[1]))
            else:
                out.append((f"MF{len(out)}", item))
        if out:
            return out
    if mf is not None:
        return [("MF", mf)]
    raise TypeError("open_status_window needs mf=, heads=, or mfs=")


def open_status_window(
    mf=None,
    *,
    heads=None,
    mfs=None,
    interval: float = 0.5,
    title: str | None = None,
    force: bool = False,
    ocean=None,
    spectrum_interval: float = 2.0,
    lab=None,
):
    """
    Open a non-blocking status window in a background thread.
    Needs a running asyncio loop (Jupyter after await MF.connect()).

    Single head::
        mf.open_status_window(force=True)

    Both heads in ONE window::
        heads.open_status_window(force=True)

    Optional Ocean spectrum panel (Tk Canvas + **Snap spectrum** button;
    no matplotlib / no auto-USB loop — those killed the Jupyter kernel on
    this Windows PC)::
        heads.open_status_window(force=True, ocean=ocean, lab=lab)

    Pass ``lab=`` so Snap is blocked while ``run_one`` holds hardware
    (Snap vs measure USB race deleted Bayes234 sample file on 2026-11-30).
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as e:
        raise RuntimeError(
            "open_status_window() needs a running asyncio loop "
            "(Jupyter: run after await MF.connect(); or use asyncio.run)"
        ) from e

    targets = _normalize_targets(mf, heads=heads, mfs=mfs)
    primary = targets[0][1]
    multi = len(targets) > 1
    if title is None:
        if multi:
            labels = "+".join(lab for lab, _ in targets)
            title = f"MF status ({labels})"
        else:
            title = "MF status"

    # Owner holds thread/holder attrs; for multi — MFHeads, else the MF.
    owner = heads if heads is not None else primary

    for _lab, m in targets:
        bind = getattr(m, "bind_aio_loop", None)
        if callable(bind):
            bind(loop)
        else:
            m._aio_loop = loop

    prev = getattr(owner, "_status_window_thread", None)
    holder = getattr(owner, "_status_window_holder", None)

    # Spectrum panel is built only at window create. If caller passes ocean=
    # to an already-open pumps-only window, rebuild (same as force=True).
    if (
        not force
        and ocean is not None
        and prev is not None
        and prev.is_alive()
        and isinstance(holder, dict)
        and not holder.get("_spectrum_ui")
    ):
        print(
            "[STATUS] rebuild window to add Ocean spectrum panel "
            "(was opened without ocean=)"
        )
        force = True

    if prev is not None and prev.is_alive() and not force:
        if isinstance(holder, dict):
            holder["targets"] = targets
            holder["mf"] = primary
            holder["loop"] = loop
            if ocean is not None:
                holder["ocean"] = ocean
            if lab is not None:
                holder["lab"] = lab
            holder["spectrum_interval"] = float(spectrum_interval)
            print("[STATUS] window already open — retargeted")
        else:
            print("[STATUS] window already open")
        return prev

    if force and prev is not None and prev.is_alive() and isinstance(holder, dict):
        # Destroy MUST run on the Tk thread (root.after). Calling destroy from
        # Jupyter causes: RuntimeError: main thread is not in main loop.
        holder["stop"] = True
        holder["pause_poll"] = True
        holder["poll_gen"] = int(holder.get("poll_gen") or 0) + 1
        root_old = holder.get("root")
        close_old = holder.get("close")

        def _force_close():
            try:
                if callable(close_old):
                    close_old()
                    return
            except Exception:
                pass
            if root_old is not None:
                try:
                    root_old.destroy()
                except Exception:
                    pass
            _orphan_tk_vars(*(holder.get("_tk_vars") or ()))
            holder["_tk_vars"] = ()

        if root_old is not None:
            try:
                root_old.after(0, _force_close)
            except Exception:
                _force_close()
        else:
            _force_close()
        prev.join(timeout=3.5)
        if prev.is_alive():
            print("[STATUS] old window join timeout — continuing anyway")

    ready = threading.Event()
    error: list[BaseException] = []
    holder = {
        "mf": primary,
        "targets": targets,
        "loop": loop,
        "stop": False,
        "close": None,
        "busy": False,
        "busy_since": 0.0,
        "draining": False,  # cancelled poll still on asyncio loop — no new poll
        "fut": None,
        "pause_poll": False,
        "campaign_pause": False,  # sticky for whole ClosedLoopCampaign
        "kick": False,
        "poll_gen": 0,
        "root": None,
        "refresh": None,
        "ocean": ocean,
        "lab": lab,
        "spectrum_interval": float(spectrum_interval),
        "spectrum_busy": False,
        "_spectrum_ui": False,
    }
    # Share ONE holder so pause_status_poll on any head freezes this window.
    owner._status_window_holder = holder
    for _lab, m in targets:
        m._status_window_holder = holder

    def _active_loop():
        lp = holder.get("loop")
        if lp is not None and not lp.is_closed():
            return lp
        m = holder.get("mf")
        lp2 = getattr(m, "_aio_loop", None) if m is not None else None
        if lp2 is not None and not lp2.is_closed():
            return lp2
        return None

    def _clear_busy(*, cancel: bool = False):
        """
        Drop busy/fut tracking.

        cancel=True: bump poll_gen + cancel fut, but keep busy/draining until
        the Future finishes so a second Modbus poll cannot overlap on the COM.
        """
        fut = holder.get("fut")
        if cancel:
            holder["poll_gen"] = int(holder.get("poll_gen") or 0) + 1
            if fut is not None and not fut.done():
                try:
                    fut.cancel()
                except Exception:
                    pass
                holder["draining"] = True
                # Leave busy=True + fut set; refresh() waits until fut.done().
                return
            holder["fut"] = None
            holder["busy"] = False
            holder["busy_since"] = 0.0
            holder["draining"] = False
            return
        holder["fut"] = None
        holder["busy"] = False
        holder["busy_since"] = 0.0
        holder["draining"] = False

    def _submit(coro, on_done, *, timeout: float = 8.0):
        lp = _active_loop()
        root = holder.get("root")
        if lp is None or lp.is_closed():
            on_done(RuntimeError(
                "asyncio loop closed — await connect(); open_status_window(force=True)"
            ))
            return
        fut = asyncio.run_coroutine_threadsafe(coro, lp)
        holder["fut"] = fut

        def _watch():
            res: BaseException | object
            try:
                res = fut.result(timeout=timeout)
            except Exception as e:
                # Timeout in watcher only — cancel so Modbus I/O stops before
                # the next poll (otherwise fc=3 vs fc=1 on the same COM).
                if e.__class__.__name__ == "TimeoutError" or isinstance(
                    e, TimeoutError
                ):
                    try:
                        fut.cancel()
                    except Exception:
                        pass
                    holder["draining"] = True
                    try:
                        res = fut.result(timeout=2.0)
                    except Exception as e2:
                        res = e2
                else:
                    res = e
            if holder.get("fut") is fut:
                holder["fut"] = None
            if root is not None and not holder.get("stop"):
                try:
                    root.after(0, lambda r=res: on_done(r))
                    return
                except Exception:
                    pass
            on_done(res)

        threading.Thread(target=_watch, name="MFStatusWait", daemon=True).start()

    def _targets_now() -> list[tuple[str, Any]]:
        t = holder.get("targets")
        if isinstance(t, list) and t:
            return t
        m = holder.get("mf")
        return [("MF", m)] if m is not None else []

    def _poll_blocked() -> bool:
        return bool(holder.get("pause_poll") or holder.get("campaign_pause"))

    async def _status_all() -> str:
        parts: list[str] = []
        for lab, m in _targets_now():
            # Abort between heads if campaign/Ocean armed pause mid-flight.
            if _poll_blocked():
                raise asyncio.CancelledError()
            if m is None:
                parts.append(f"===== HEAD {lab} =====\n[STATUS] no MF object")
                continue
            com = getattr(m, "com", "?")
            try:
                if not getattr(m, "connected", False):
                    body = (
                        "[MF] not connected — await connect(), "
                        "then open_status_window(force=True)"
                    )
                else:
                    body = await m.status()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                body = f"ERROR: {e!r}"
            parts.append(f"===== HEAD {lab}  COM={com} =====\n{body}")
        return "\n\n".join(parts)

    async def _start_all():
        results = []
        for lab, m in _targets_now():
            if m is None:
                continue
            try:
                await m.Start()
                results.append(f"{lab}: OK")
            except Exception as e:
                results.append(f"{lab}: {e}")
        return "; ".join(results) if results else "no heads"

    async def _stop_all():
        results = []
        for lab, m in _targets_now():
            if m is None:
                continue
            try:
                await m.stop()
                results.append(f"{lab}: OK")
            except Exception as e:
                results.append(f"{lab}: {e}")
        return "; ".join(results) if results else "no heads"

    def ui_main():
        try:
            import tkinter as tk
            from tkinter import font as tkfont
        except Exception as e:
            error.append(e)
            ready.set()
            return

        try:
            root = tk.Tk()
            holder["root"] = root
            root.title(title)
            show_spec = holder.get("ocean") is not None
            root.geometry("1280x720" if show_spec else ("980x640" if multi else "900x500"))
            root.minsize(560, 320)

            mono = tkfont.Font(family="Consolas", size=11)
            top = tk.Frame(root)
            top.pack(fill="x", padx=8, pady=6)

            btn_pause = tk.Button(top, text="Pause", width=12, bg="#fff3cd")
            btn_resume = tk.Button(top, text="Resume", width=12, bg="#cfe2ff")
            btn_start = tk.Button(top, text="Start motors", width=14, bg="#d8f5d8")
            btn_stop = tk.Button(top, text="Stop system", width=14, bg="#f5d0d0")
            btn_blank = tk.Button(top, text="Blank", width=10, bg="#e7f1ff")
            btn_snap = tk.Button(top, text="Snap spectrum", width=14, bg="#e8f5e9")
            btn_pause.pack(side="left", padx=3)
            btn_resume.pack(side="left", padx=3)
            btn_start.pack(side="left", padx=3)
            btn_stop.pack(side="left", padx=3)
            if show_spec:
                btn_blank.pack(side="left", padx=3)
                btn_snap.pack(side="left", padx=3)

            status_var = tk.StringVar(value="starting…")
            tk.Label(top, textvariable=status_var, anchor="w").pack(side="left", padx=10)
            spec_var = tk.StringVar(
                value="spectrum: snap" if show_spec else "spectrum: off"
            )
            tk.Label(top, textvariable=spec_var, anchor="e", fg="#333").pack(
                side="right", padx=8
            )
            # Keep refs until on_close orphans them (avoids cross-thread __del__).
            holder["_tk_vars"] = (status_var, spec_var)

            hint = (
                "Pause/Resume = расписание.  Start motors = ON.  Bayes: camp.start().  "
                "Спектр: auto ~2 с (usb_isolation) или Snap.  "
                "Низ блока — CAMPAIGN mL (used/cap) если передан lab=.  "
                "Blank = light reference.  Перед tuner — закрой окно."
            )
            tk.Label(root, text=hint, anchor="w", fg="#555", wraplength=1200, justify="left").pack(
                fill="x", padx=10
            )

            paned = tk.PanedWindow(root, orient="horizontal", sashrelief="raised")
            paned.pack(fill="both", expand=True, padx=8, pady=(0, 8))

            body = tk.Frame(paned)
            paned.add(body, minsize=420)
            text = tk.Text(
                body,
                wrap="none",
                font=mono,
                bg="#1e1e1e",
                fg="#d4d4d4",
                insertbackground="#d4d4d4",
            )
            sy = tk.Scrollbar(body, orient="vertical", command=text.yview)
            sx = tk.Scrollbar(body, orient="horizontal", command=text.xview)
            text.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
            sy.pack(side="right", fill="y")
            sx.pack(side="bottom", fill="x")
            text.pack(side="left", fill="both", expand=True)

            # Pure Tk Canvas — NO matplotlib. FigureCanvasTkAgg + Jupyter on this
            # Windows PC native-kills the kernel (0xc06d007f).
            spec_canvas = None
            spec_label = None
            if show_spec:
                try:
                    import numpy as np  # noqa: F811 — used by _apply_spectrum

                    spec_frame = tk.Frame(paned)
                    paned.add(spec_frame, minsize=360)
                    spec_label = tk.Label(
                        spec_frame,
                        text="Ocean preview — press Snap spectrum",
                        anchor="w",
                        fg="#444",
                    )
                    spec_label.pack(fill="x", padx=4, pady=2)
                    spec_canvas = tk.Canvas(
                        spec_frame, background="#fafafa", highlightthickness=1,
                        highlightbackground="#ccc",
                    )
                    spec_canvas.pack(fill="both", expand=True, padx=4, pady=4)
                    holder["_spectrum_ui"] = True
                    holder["_spec_note"] = "waiting — Snap spectrum"
                except Exception as e:
                    show_spec = False
                    holder["_spectrum_ui"] = False
                    spec_var.set(f"spectrum: unavailable ({e})")

            def set_body(msg: str):
                lab_ref = holder.get("lab")
                block = ""
                sb = getattr(lab_ref, "syringe_budget", None) if lab_ref is not None else None
                if sb is not None:
                    try:
                        block = sb.format_block() or ""
                    except Exception:
                        block = ""
                body_txt = str(msg)
                if block:
                    body_txt = f"{body_txt}\n\n{block}"
                text.delete("1.0", "end")
                text.insert("1.0", body_txt)

            def on_pause():
                try:
                    for lab, m in _targets_now():
                        if m is not None:
                            m.pause()
                    status_var.set("Pause OK (all)")
                except Exception as e:
                    status_var.set(f"Pause ERR: {e!r}")

            def on_resume():
                try:
                    for lab, m in _targets_now():
                        if m is not None:
                            m.resume()
                    status_var.set("Resume OK (all)")
                except Exception as e:
                    status_var.set(f"Resume ERR: {e!r}")

            def _modbus_inflight() -> bool:
                fut = holder.get("fut")
                return bool(
                    holder.get("busy")
                    or holder.get("draining")
                    or (fut is not None and not fut.done())
                )

            def on_start():
                # Pause poll so Start does not queue behind A+B status reads.
                for _lab, m in _targets_now():
                    pause = getattr(m, "pause_status_poll", None) if m else None
                    if callable(pause):
                        pause(True, hard=True)
                        break
                status_var.set("Start motors…")

                def _done(res):
                    for _lab, m in _targets_now():
                        pause = getattr(m, "pause_status_poll", None) if m else None
                        if callable(pause):
                            pause(False)
                            break
                    if isinstance(res, Exception):
                        status_var.set(f"Start blocked: {res}")
                    else:
                        status_var.set(f"Start: {res}")

                _submit(_start_all(), _done, timeout=15.0)

            def on_stop():
                for _lab, m in _targets_now():
                    pause = getattr(m, "pause_status_poll", None) if m else None
                    if callable(pause):
                        pause(True, hard=True)
                        break
                status_var.set("Stop…")

                def _done(res):
                    for _lab, m in _targets_now():
                        pause = getattr(m, "pause_status_poll", None) if m else None
                        if callable(pause):
                            pause(False)
                            break
                    if isinstance(res, Exception):
                        status_var.set(f"Stop ERR: {res!r}")
                    else:
                        status_var.set(f"Stop: {res}")

                _submit(_stop_all(), _done, timeout=20.0)

            def on_blank():
                oc = holder.get("ocean")
                if oc is None:
                    status_var.set("Blank: no ocean= in status window")
                    return
                if bool(getattr(oc, "is_recording", False)) or holder.get(
                    "spectrum_busy"
                ):
                    status_var.set("Blank: busy (acquire/preview) — wait")
                    return
                if getattr(oc, "dark", None) is None:
                    status_var.set("Blank: сначала dark (ноутбук §6)")
                    return
                status_var.set("Blank… (light ON, solvent)")

                def _run_blank():
                    lock = getattr(oc, "_acquire_lock", None)
                    got = False
                    try:
                        if lock is not None:
                            got = bool(lock.acquire(blocking=True, timeout=30.0))
                            if not got:
                                raise TimeoutError("USB lock timeout")
                        bg = oc.calibrate_background(settle_sec=0.2)
                        mean = float(__import__("numpy").mean(bg))
                        msg = f"Blank OK mean={mean:.4g} n={len(bg)}"
                    except Exception as e:
                        msg = f"Blank ERR: {type(e).__name__}: {e}"
                    finally:
                        if got and lock is not None:
                            try:
                                lock.release()
                            except Exception:
                                pass
                    if not holder.get("stop"):
                        try:
                            root.after(0, lambda m=msg: status_var.set(m))
                        except Exception:
                            pass

                threading.Thread(
                    target=_run_blank, name="OceanBlank", daemon=True
                ).start()

            btn_pause.configure(command=on_pause)
            btn_resume.configure(command=on_resume)
            btn_start.configure(command=on_start)
            btn_stop.configure(command=on_stop)
            btn_blank.configure(command=on_blank)

            def refresh():
                if holder.get("stop"):
                    return
                delay = max(200, int(interval * 1000))
                # busy_limit must be >= poll_timeout so we never cancel+rearm
                # before the watcher timeout (that caused overlapping FC3/FC1).
                poll_timeout = max(3.0, float(interval) * 6) + (4.0 if multi else 0.0)
                busy_limit = poll_timeout + 1.0
                if _poll_blocked():
                    why = "campaign" if holder.get("campaign_pause") else "Ocean/schedule"
                    status_var.set(f"paused ({why})")
                    root.after(delay, refresh)
                    return

                fut_now = holder.get("fut")
                fut_alive = fut_now is not None and not fut_now.done()
                if holder.get("busy") or holder.get("draining") or fut_alive:
                    t0 = float(holder.get("busy_since") or 0.0)
                    timed_out = t0 <= 0.0 or (time.time() - t0) > busy_limit
                    if timed_out and fut_alive and not holder.get("draining"):
                        status_var.set("draining (cancel poll)…")
                        _clear_busy(cancel=True)
                        root.after(delay, refresh)
                        return
                    if fut_alive or holder.get("draining"):
                        # Still on asyncio loop — do NOT start a second poll.
                        if holder.get("draining"):
                            status_var.set("draining…")
                        root.after(delay, refresh)
                        return
                    # fut finished but flags stale
                    holder["busy"] = False
                    holder["draining"] = False
                    holder["busy_since"] = 0.0
                    holder["fut"] = None

                if not _targets_now():
                    set_body("[STATUS] no heads")
                    root.after(delay, refresh)
                    return

                if _poll_blocked():
                    why = "campaign" if holder.get("campaign_pause") else "Ocean/schedule"
                    status_var.set(f"paused ({why})")
                    root.after(delay, refresh)
                    return

                holder["busy"] = True
                holder["draining"] = False
                holder["busy_since"] = time.time()
                holder["kick"] = False
                my_gen = int(holder.get("poll_gen") or 0)
                if _poll_blocked():
                    _clear_busy(cancel=False)
                    why = "campaign" if holder.get("campaign_pause") else "Ocean/schedule"
                    status_var.set(f"paused ({why})")
                    root.after(delay, refresh)
                    return

                def _done(res):
                    # Always release busy/draining so soft→wait_idle→hard works.
                    holder["busy"] = False
                    holder["draining"] = False
                    holder["busy_since"] = 0.0
                    if holder.get("fut") is not None and holder["fut"].done():
                        holder["fut"] = None
                    if int(holder.get("poll_gen") or 0) != my_gen:
                        if not holder.get("stop"):
                            root.after(delay, refresh)
                        return
                    if holder.get("stop"):
                        return
                    if _poll_blocked():
                        why = "campaign" if holder.get("campaign_pause") else "Ocean/schedule"
                        status_var.set(f"paused ({why})")
                        root.after(delay, refresh)
                        return
                    if isinstance(res, Exception):
                        if isinstance(res, (asyncio.CancelledError, TimeoutError)):
                            status_var.set(f"retry {time.strftime('%H:%M:%S')}")
                        elif res.__class__.__name__ in ("CancelledError", "TimeoutError"):
                            status_var.set(f"retry {time.strftime('%H:%M:%S')}")
                        else:
                            set_body(
                                f"ERROR reading status: {res!r}\n"
                                f"time={time.strftime('%H:%M:%S')}\n"
                                "await connect(); open_status_window(force=True)"
                            )
                            status_var.set("read error")
                    else:
                        set_body(str(res))
                        status_var.set(f"ok {time.strftime('%H:%M:%S')}")
                    if not holder.get("stop"):
                        nxt = 50 if holder.get("kick") else delay
                        root.after(nxt, refresh)

                _submit(_status_all(), _done, timeout=poll_timeout)

            def _safe_spec_msg(msg: str) -> None:
                if holder.get("stop"):
                    return
                try:
                    spec_var.set(msg)
                except Exception:
                    pass

            def _tk_alive() -> bool:
                if holder.get("stop"):
                    return False
                try:
                    return bool(root.winfo_exists())
                except Exception:
                    return False

            def on_close():
                # May run on Tk thread (WM_DELETE) or via root.after from Jupyter.
                holder["stop"] = True
                holder["pause_poll"] = True
                try:
                    root.quit()
                except Exception:
                    pass
                try:
                    root.destroy()
                except Exception:
                    pass
                # After destroy: detach vars so GC on Jupyter thread is silent.
                _orphan_tk_vars(*(holder.get("_tk_vars") or ()))
                holder["_tk_vars"] = ()

            def _apply_spectrum(payload):
                if not _tk_alive() or spec_canvas is None:
                    return

                def _note(msg: str) -> None:
                    try:
                        if spec_label is not None:
                            spec_label.configure(text=msg)
                    except Exception:
                        pass

                if payload is None:
                    _safe_spec_msg("spectrum: skip (busy/acquire)")
                    _note("paused (acquire in progress)")
                    return
                if isinstance(payload, Exception):
                    msg = f"{payload!r}"[:80]
                    _safe_spec_msg(f"spectrum: err {msg}")
                    _note(f"error: {msg}")
                    return
                if isinstance(payload, dict) and payload.get("error"):
                    msg = str(payload.get("error"))[:90]
                    _safe_spec_msg(f"spectrum: err {msg}")
                    _note(f"error: {msg}")
                    return
                try:
                    wl_raw = payload.get("wavelengths")
                    y_raw = payload.get("y")
                    if wl_raw is None or y_raw is None:
                        _safe_spec_msg("spectrum: empty")
                        _note("empty frame")
                        return
                    # 0-d / scalar → reshape; avoids "too many indices … 0-dimensional"
                    wl = np.asarray(wl_raw, dtype=float).reshape(-1)
                    y = np.asarray(y_raw, dtype=float).reshape(-1)
                    kind = str(payload.get("kind") or "raw")
                    if wl.size == 0 or y.size == 0 or wl.size != y.size:
                        _safe_spec_msg("spectrum: empty")
                        _note("empty frame")
                        return
                    wl_lo = 200.0
                    mask = np.isfinite(wl) & np.isfinite(y) & (wl >= wl_lo)
                    if not np.any(mask):
                        _safe_spec_msg("spectrum: all-nan")
                        _note("all-NaN frame")
                        return
                    wl_p, y_p = wl[mask], y[mask]
                    spec_canvas.delete("all")
                    w = max(int(spec_canvas.winfo_width()), 100)
                    h = max(int(spec_canvas.winfo_height()), 100)
                    pad_l, pad_r, pad_t, pad_b = 52, 14, 22, 40
                    plot_w = max(w - pad_l - pad_r, 10)
                    plot_h = max(h - pad_t - pad_b, 10)
                    x0, x1 = float(np.min(wl_p)), float(np.max(wl_p))
                    if x1 <= x0:
                        x0, x1 = wl_lo, 850.0
                    y0, y1 = float(np.min(y_p)), float(np.max(y_p))
                    if not np.isfinite(y0) or not np.isfinite(y1) or y1 <= y0:
                        y0, y1 = 0.0, 1.0
                    pad = 0.05 * (y1 - y0) if y1 > y0 else 0.1
                    y0, y1 = y0 - pad, y1 + pad
                    n = len(wl_p)
                    xs = pad_l + (wl_p - x0) / (x1 - x0) * plot_w
                    ys = pad_t + (1.0 - (y_p - y0) / (y1 - y0)) * plot_h
                    # axes + ticks
                    spec_canvas.create_rectangle(
                        pad_l, pad_t, pad_l + plot_w, pad_t + plot_h,
                        outline="#bbb", width=1,
                    )
                    for xv in np.linspace(x0, x1, 6):
                        px = pad_l + (float(xv) - x0) / (x1 - x0) * plot_w
                        spec_canvas.create_line(
                            px, pad_t, px, pad_t + plot_h, fill="#eee"
                        )
                        spec_canvas.create_text(
                            px, pad_t + plot_h + 4, anchor="n", fill="#555",
                            text=f"{xv:.0f}", font=("Segoe UI", 8),
                        )
                    for yv in np.linspace(y0, y1, 5):
                        py = pad_t + (1.0 - (float(yv) - y0) / (y1 - y0)) * plot_h
                        spec_canvas.create_line(
                            pad_l, py, pad_l + plot_w, py, fill="#eee"
                        )
                        spec_canvas.create_text(
                            pad_l - 4, py, anchor="e", fill="#555",
                            text=f"{yv:.3g}", font=("Segoe UI", 8),
                        )
                    spec_canvas.create_text(
                        pad_l + plot_w / 2, h - 4, anchor="s", fill="#555",
                        text="λ, nm", font=("Segoe UI", 8),
                    )
                    ylab = "A" if "abs" in kind.lower() else "I"
                    try:
                        spec_canvas.create_text(
                            10, pad_t + plot_h / 2, anchor="center", fill="#555",
                            text=ylab, font=("Segoe UI", 9), angle=90,
                        )
                    except Exception:
                        spec_canvas.create_text(
                            10, pad_t + 8, anchor="nw", fill="#555",
                            text=ylab, font=("Segoe UI", 9),
                        )
                    pts = []
                    for x, yy in zip(xs, ys):
                        pts.extend((float(x), float(yy)))
                    if len(pts) >= 4:
                        spec_canvas.create_line(*pts, fill="#1565c0", width=1)
                    _note(
                        f"Ocean ({kind})  X={x0:.0f}–{x1:.0f} nm  "
                        f"Y={y0:.3g}–{y1:.3g}  n={n}"
                    )
                    _safe_spec_msg(
                        f"spectrum: {kind} {time.strftime('%H:%M:%S')} "
                        f"X={x0:.0f}-{x1:.0f}nm Y={y0:.3g}-{y1:.3g}"
                    )
                except Exception as e:
                    _safe_spec_msg(f"spectrum: draw err {e!r}"[:80])
                    _note(f"draw err: {e!r}"[:80])

            def on_snap():
                oc = holder.get("ocean")
                if oc is None:
                    status_var.set("Snap: no ocean=")
                    return
                if holder.get("spectrum_busy"):
                    status_var.set("Snap: busy — wait")
                    return
                # Block during Lab run_one / live campaign (USB race → missing sample txt).
                lab_ref = holder.get("lab")
                if lab_ref is not None and bool(getattr(lab_ref, "_point_busy", False)):
                    status_var.set("Snap: blocked (point running)")
                    return
                camp = getattr(lab_ref, "_active_campaign", None) if lab_ref else None
                task = getattr(camp, "_task", None) if camp is not None else None
                if task is not None and not task.done():
                    status_var.set("Snap: blocked (campaign running)")
                    return
                if bool(getattr(oc, "is_recording", False)):
                    status_var.set("Snap: busy (acquire) — wait")
                    return
                lock = getattr(oc, "_acquire_lock", None)
                if lock is not None and lock.locked():
                    status_var.set("Snap: USB lock busy — wait")
                    return
                # Pause Modbus poll so USB worker + status don't fight.
                for _lab, m in _targets_now():
                    pause = getattr(m, "pause_status_poll", None) if m else None
                    if callable(pause):
                        pause(True, hard=True)
                        break
                status_var.set("Snap spectrum…")
                _safe_spec_msg("spectrum: snapping…")

                def _run_snap():
                    holder["spectrum_busy"] = True
                    try:
                        preview = getattr(oc, "preview_spectrum", None)
                        result = preview() if callable(preview) else None
                    except Exception as e:
                        result = e
                    finally:
                        holder["spectrum_busy"] = False
                        for _lab, m in _targets_now():
                            pause = getattr(m, "pause_status_poll", None) if m else None
                            if callable(pause):
                                pause(False)
                                break
                    if _tk_alive():
                        try:
                            root.after(0, lambda r=result: _apply_spectrum(r))
                            root.after(
                                0,
                                lambda: status_var.set(
                                    f"Snap done {time.strftime('%H:%M:%S')}"
                                ),
                            )
                        except Exception:
                            pass

                threading.Thread(
                    target=_run_snap, name="OceanSnap", daemon=True
                ).start()

            if show_spec:
                btn_snap.configure(command=on_snap)

            def _auto_spectrum():
                """Preview every spectrum_interval via USB-isolation worker (same as Snap)."""
                if holder.get("stop") or not show_spec:
                    return
                delay_ms = max(500, int(float(holder.get("spectrum_interval") or 2.0) * 1000))
                if (
                    holder.get("spectrum_busy")
                    or _poll_blocked()
                    or holder.get("ocean") is None
                ):
                    if _tk_alive():
                        root.after(delay_ms, _auto_spectrum)
                    return
                oc = holder.get("ocean")
                if bool(getattr(oc, "is_recording", False)):
                    if _tk_alive():
                        root.after(delay_ms, _auto_spectrum)
                    return
                lab_ref = holder.get("lab")
                if lab_ref is not None and bool(getattr(lab_ref, "_point_busy", False)):
                    if _tk_alive():
                        root.after(delay_ms, _auto_spectrum)
                    return

                def _run():
                    holder["spectrum_busy"] = True
                    try:
                        preview = getattr(oc, "preview_spectrum", None)
                        result = preview() if callable(preview) else None
                    except Exception as e:
                        result = e
                    finally:
                        holder["spectrum_busy"] = False
                    if _tk_alive():
                        try:
                            root.after(0, lambda r=result: _apply_spectrum(r))
                        except Exception:
                            pass
                    if _tk_alive() and not holder.get("stop"):
                        try:
                            root.after(delay_ms, _auto_spectrum)
                        except Exception:
                            pass

                threading.Thread(
                    target=_run, name="OceanAutoPreview", daemon=True
                ).start()

            holder["close"] = on_close
            holder["refresh"] = refresh
            root.protocol("WM_DELETE_WINDOW", on_close)
            ready.set()
            root.after(150, refresh)
            if show_spec:
                root.after(
                    max(500, int(float(holder.get("spectrum_interval") or 2.0) * 1000)),
                    _auto_spectrum,
                )
            root.mainloop()
            holder["stop"] = True
            _orphan_tk_vars(*(holder.get("_tk_vars") or ()))
            holder["_tk_vars"] = ()
            holder["root"] = None
            holder["refresh"] = None
            holder["close"] = None
        except Exception as e:
            error.append(e)
            ready.set()

    th = threading.Thread(target=ui_main, name="MFStatusWindow", daemon=True)
    owner._status_window_thread = th
    for _lab, m in targets:
        m._status_window_thread = th
    th.start()
    if not ready.wait(timeout=8):
        raise RuntimeError("status window failed to start (timeout)")
    if error:
        raise RuntimeError(f"status window error: {error[0]!r}") from error[0]
    labs = "+".join(lab for lab, _ in targets)
    print(f"[STATUS] window opened ({title}) heads={labs}")
    return th
