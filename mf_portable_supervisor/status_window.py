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
):
    """
    Open a non-blocking status window in a background thread.
    Needs a running asyncio loop (Jupyter after await MF.connect()).

    Single head::
        mf.open_status_window(force=True)

    Both heads in ONE window::
        heads.open_status_window(force=True)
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

    if prev is not None and prev.is_alive() and not force:
        if isinstance(holder, dict):
            holder["targets"] = targets
            holder["mf"] = primary
            holder["loop"] = loop
            print("[STATUS] window already open — retargeted")
        else:
            print("[STATUS] window already open")
        return prev

    if force and prev is not None and prev.is_alive() and isinstance(holder, dict):
        holder["stop"] = True
        close = holder.get("close")
        if callable(close):
            try:
                close()
            except Exception:
                pass
        prev.join(timeout=2.0)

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
        "fut": None,
        "pause_poll": False,
        "campaign_pause": False,  # sticky for whole ClosedLoopCampaign
        "kick": False,
        "poll_gen": 0,
        "root": None,
        "refresh": None,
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
        fut = holder.get("fut")
        holder["fut"] = None
        holder["busy"] = False
        holder["busy_since"] = 0.0
        if cancel and fut is not None and not fut.done():
            try:
                fut.cancel()
            except Exception:
                pass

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
            try:
                res = fut.result(timeout=timeout)
            except Exception as e:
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
            root.geometry("980x640" if multi else "900x500")
            root.minsize(560, 320)

            mono = tkfont.Font(family="Consolas", size=11)
            top = tk.Frame(root)
            top.pack(fill="x", padx=8, pady=6)

            btn_pause = tk.Button(top, text="Pause", width=12, bg="#fff3cd")
            btn_resume = tk.Button(top, text="Resume", width=12, bg="#cfe2ff")
            btn_start = tk.Button(top, text="Start motors", width=14, bg="#d8f5d8")
            btn_stop = tk.Button(top, text="Stop system", width=14, bg="#f5d0d0")
            btn_pause.pack(side="left", padx=3)
            btn_resume.pack(side="left", padx=3)
            btn_start.pack(side="left", padx=3)
            btn_stop.pack(side="left", padx=3)

            status_var = tk.StringVar(value="starting…")
            tk.Label(top, textvariable=status_var, anchor="w").pack(side="left", padx=10)

            hint = (
                "Pause/Resume = расписание кампании/CSV на всех головах в окне.  "
                "Start motors = ON моторов на всех головах (не Bayes).  "
                "Bayes: camp.start().  "
                "Одно окно = A+B вместе.  "
                "ПЕРЕД ocean.open_integration_tuner() — закрой это окно.  "
                "Reconnect: heads.open_status_window(force=True)"
            )
            tk.Label(root, text=hint, anchor="w", fg="#555", wraplength=940, justify="left").pack(
                fill="x", padx=10
            )

            body = tk.Frame(root)
            body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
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

            def set_body(msg: str):
                text.delete("1.0", "end")
                text.insert("1.0", msg)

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

            def on_start():
                status_var.set("Start motors…")

                def _done(res):
                    if isinstance(res, Exception):
                        status_var.set(f"Start blocked: {res}")
                    else:
                        status_var.set(f"Start: {res}")

                _submit(_start_all(), _done, timeout=15.0)

            def on_stop():
                status_var.set("Stop…")

                def _done(res):
                    if isinstance(res, Exception):
                        status_var.set(f"Stop ERR: {res!r}")
                    else:
                        status_var.set(f"Stop: {res}")

                _submit(_stop_all(), _done, timeout=20.0)

            btn_pause.configure(command=on_pause)
            btn_resume.configure(command=on_resume)
            btn_start.configure(command=on_start)
            btn_stop.configure(command=on_stop)

            def refresh():
                if holder.get("stop"):
                    return
                delay = max(200, int(interval * 1000))
                busy_limit = max(3.0, float(interval) * 6) + 1.0 + (2.0 if multi else 0.0)
                if _poll_blocked():
                    why = "campaign" if holder.get("campaign_pause") else "Ocean/schedule"
                    status_var.set(f"paused ({why})")
                    root.after(delay, refresh)
                    return
                if holder.get("busy"):
                    t0 = float(holder.get("busy_since") or 0.0)
                    if t0 <= 0.0 or (time.time() - t0) > busy_limit:
                        _clear_busy(cancel=True)
                    else:
                        root.after(delay, refresh)
                        return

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
                    if int(holder.get("poll_gen") or 0) != my_gen:
                        if not holder.get("stop"):
                            root.after(delay, refresh)
                        return
                    holder["busy"] = False
                    holder["busy_since"] = 0.0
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

                poll_timeout = max(3.0, float(interval) * 6) + (4.0 if multi else 0.0)
                _submit(_status_all(), _done, timeout=poll_timeout)

            def on_close():
                holder["stop"] = True
                try:
                    root.destroy()
                except Exception:
                    pass

            holder["close"] = on_close
            holder["refresh"] = refresh
            root.protocol("WM_DELETE_WINDOW", on_close)
            ready.set()
            root.after(150, refresh)
            root.mainloop()
            holder["stop"] = True
            holder["refresh"] = None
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
