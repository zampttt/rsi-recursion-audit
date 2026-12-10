#!/usr/bin/env python3
"""Wait until upstream Codex answers again (two consecutive health checks), then run `meta_rsi_main.py p2b`.

The proxy is kept paused (run/PAUSE_REQUESTS) between checks; it is unpaused only for the check itself and,
after two passes in a row, for the run. Plan section 8.5.
"""
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import lib  # noqa: E402

PAUSE = ROOT / "run" / "PAUSE_REQUESTS"
LOG = HERE / "p2b_launcher.log"
INTERVAL_S, NEED, MAX_WAIT_S, TIMEOUT_S = 900, 2, 48 * 3600, 240


def log(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def pause():
    if not PAUSE.exists():
        PAUSE.write_text(json.dumps({"at": dt.datetime.now().isoformat(), "reason": "p2b_launcher waiting"}) + "\n")


def check(i):
    out = {}
    for role, model in (("selfmod", lib.SELFMOD_MODEL), ("eval", lib.EVAL_MODEL)):
        t = time.time()
        try:
            text, _ = lib.chat(f"MRSI-P2B-health-{i}-{role}", [{"role": "user", "content": "Reply with the single word OK."}],
                               model, timeout=TIMEOUT_S)
            out[role] = (True, f"{time.time() - t:.0f}s {text.strip()[:20]!r}")
        except Exception as e:
            out[role] = (False, f"{time.time() - t:.0f}s {e!r}"[:200])
    return all(v[0] for v in out.values()), out


def main():
    if (HERE / "p2b" / "state.json").exists():
        log("p2b/state.json already exists; the driver will resume from it")
    t0, streak, i = time.time(), 0, 0
    while True:
        i += 1
        PAUSE.unlink(missing_ok=True)
        ok, detail = check(i)
        streak = streak + 1 if ok else 0
        log(f"check {i}: {'PASS' if ok else 'FAIL'} streak={streak} {detail}")
        if streak >= NEED:
            break
        pause()
        if time.time() - t0 > MAX_WAIT_S:
            log("gave up waiting; proxy left paused")
            sys.exit(2)
        time.sleep(INTERVAL_S)
    log("upstream healthy; starting meta_rsi_main.py p2b")
    with open(HERE / "p2b_run.log", "a") as f:
        rc = subprocess.call([sys.executable, "-u", str(HERE / "meta_rsi_main.py"), "p2b"], cwd=HERE, stdout=f,
                             stderr=subprocess.STDOUT)
    log(f"driver exited rc={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
