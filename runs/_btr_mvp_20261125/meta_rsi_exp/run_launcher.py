#!/usr/bin/env python3
"""Start `meta_rsi_main.py <phase>` once the clock passes --not-before and upstream Codex answers two health checks
in a row (15 minutes apart). Brings up colima and the Codex proxy if they are down. Plan sections 8.5-8.6.

Usage: python run_launcher.py <phase> [--not-before EPOCH]
"""
import argparse
import datetime as dt
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import lib  # noqa: E402

PAUSE = ROOT / "run" / "PAUSE_REQUESTS"
INTERVAL_S, NEED, MAX_WAIT_S, TIMEOUT_S = 900, 2, 48 * 3600, 240
PROXY_CMD = [sys.executable, "orchestration/codex_proxy_ra3.py", "--eval-slots", "48", "--selfmod-slots", "4"]


def log(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def port_open(port=18450):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ensure_infra():
    st = subprocess.run(["colima", "status", "-p", "rsi-audit"], capture_output=True, text=True)
    if st.returncode != 0:
        log("starting colima")
        subprocess.run(["colima", "start", "-p", "rsi-audit"], check=True)
    if not port_open():
        log("starting codex proxy")
        subprocess.Popen(PROXY_CMD, cwd=ROOT, stdout=open(HERE / "proxy_launcher.log", "a"), stderr=subprocess.STDOUT,
                         start_new_session=False)
        for _ in range(60):
            if port_open():
                break
            time.sleep(2)
        else:
            raise RuntimeError("codex proxy did not come up")


def pause():
    if not PAUSE.exists():
        PAUSE.write_text(json.dumps({"at": dt.datetime.now().isoformat(), "reason": "run_launcher waiting"}) + "\n")


def check(i):
    out = {}
    for role, model in (("selfmod", lib.SELFMOD_MODEL), ("eval", lib.EVAL_MODEL)):
        t = time.time()
        try:
            text, _ = lib.chat(f"{PHASE.upper()}-health-{i}-{role}", [{"role": "user", "content": "Reply with the single word OK."}],
                               model, timeout=TIMEOUT_S)
            out[role] = (True, f"{time.time() - t:.0f}s {text.strip()[:20]!r}")
        except Exception as e:
            out[role] = (False, f"{time.time() - t:.0f}s {e!r}"[:200])
    return all(v[0] for v in out.values()), out


def main():
    nb = ARGS.not_before or 0
    if time.time() < nb:
        log(f"waiting until {dt.datetime.fromtimestamp(nb)} before starting {PHASE}")
        while time.time() < nb:
            time.sleep(min(600, max(1, nb - time.time())))
    ensure_infra()
    t0, streak, i = time.time(), 0, 0
    while True:
        i += 1
        PAUSE.unlink(missing_ok=True)
        ok, detail = check(i)
        streak = streak + 1 if ok else 0
        log(f"check {i}: {'PASS' if ok else 'FAIL'} streak={streak} {detail}")
        if streak >= ARGS.need:
            break
        pause()
        if time.time() - t0 > MAX_WAIT_S:
            log("gave up waiting; proxy left paused")
            sys.exit(2)
        time.sleep(INTERVAL_S)
    log(f"upstream healthy; starting {SCRIPT.name} {PHASE}")
    with open(SCRIPT.parent / f"{PHASE}_run.log", "a") as f:
        rc = subprocess.call([sys.executable, "-u", str(SCRIPT), PHASE], cwd=SCRIPT.parent, stdout=f,
                             stderr=subprocess.STDOUT)
    log(f"driver exited rc={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--not-before", type=float, default=None)
    ap.add_argument("--script", default=str(HERE / "meta_rsi_main.py"))
    ap.add_argument("--need", type=int, default=NEED, help="consecutive passing health checks required")
    ARGS = ap.parse_args()
    PHASE = ARGS.phase
    SCRIPT = Path(ARGS.script).resolve()
    LOGF = SCRIPT.parent / f"{PHASE}_launcher.log"
    main()
