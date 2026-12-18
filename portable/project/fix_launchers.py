"""Rewrite pip Windows *.exe launchers to current sys.executable (USB-portable)."""
from __future__ import annotations

import pathlib
import re
import sys

# pip stores:  #!C:\full\path\python.exe\n
_SHEBANG = re.compile(rb"#![^\r\n]*?python\.exe", re.IGNORECASE)


def _patch_bytes(data: bytes, new_path: str) -> bytes | None:
    new_shebang = ("#!" + new_path).encode("utf-8")
    out = bytearray(data)
    changed = False
    for m in reversed(list(_SHEBANG.finditer(out))):
        old = m.group(0)
        if old == new_shebang:
            continue
        if len(new_shebang) <= len(old):
            # Keep record size: pad with spaces before the final path end.
            repl = new_shebang + (b" " * (len(old) - len(new_shebang)))
        else:
            # Cannot grow the embedded record safely.
            continue
        out[m.start() : m.end()] = repl
        changed = True
    return bytes(out) if changed else None


def main() -> int:
    py = pathlib.Path(sys.executable).resolve()
    scripts = py.parent / "Scripts"
    if not scripts.is_dir():
        print("fix_launchers: no Scripts dir")
        return 0
    new_path = str(py)
    fixed = 0
    skipped = 0
    for exe in sorted(scripts.glob("*.exe")):
        raw = exe.read_bytes()
        if not _SHEBANG.search(raw):
            continue
        patched = _patch_bytes(raw, new_path)
        if patched is None:
            skipped += 1
            continue
        exe.write_bytes(patched)
        fixed += 1
    print(f"fix_launchers: updated {fixed}, already-ok/skipped {skipped}")
    print(f"fix_launchers: target {new_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
