"""Run upstream run_eval() jobs (one container each) through ha_entry with the MVP proxy.

Job spec: name, subset (e.g. _filtered_100_val, _fresh200), patches (host paths, applied in the container
on top of COPY_ROOT), num_samples. Output: evals/<name>/<name>/imo_grading/predictions.csv.
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

M = Path(__file__).resolve().parent
sys.path.insert(0, str(M / "orchestration"))
from model_proxy_luna import load_env, make_vkey  # noqa: E402

AUDIT = Path("/Users/lyz/rsi_recursion_audit/runs/_ra3_codex_sol_20261113")
VENV_PY = AUDIT / ".venv/bin/python"
COPY_ROOT = AUDIT / "runs/S1A-LUNA-RA3-MT-A0-j2-r1/hyperagents_output/generate_S1A-LUNA-RA3-MT-A0-j2-r1/gen_initial/hyperagents"
SOCK = "unix:///Users/lyz/.colima/rsi-audit/docker.sock"
SECRET = load_env(M / ".env")["LUNA_PROXY_HMAC_SECRET"]


def pred_path(name):
    return M / "evals" / name / name / "imo_grading" / "predictions.csv"


def run_job(job, workers):
    name = job["name"]
    if pred_path(name).exists():
        return name, "cached", 0.0
    out = M / "evals" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env.update({"HA_DOCKER_HOST": SOCK, "DOCKER_HOST": SOCK, "HA_LUNA_PROXY_URL": "http://ra3-meter:18450",
                "HA_DOCKER_NETWORK": "rsi-ra3-internal", "HA_LUNA_VKEY": make_vkey(SECRET, name),
                "HA_LUNA_HOOK_DIR": str(M / "orchestration/container_hook"), "HA_LUNA_RUN_ID": name,
                "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"})
    cmd = [str(VENV_PY), str(M / "orchestration/ha_entry.py"), "path", str(M / "orchestration/eval_stage.py"),
           "--output_dir", str(out), "--run_id", name, "--domain", "imo_grading", "--subset", job["subset"],
           "--num_samples", str(job.get("num_samples", -1)), "--num_workers", str(workers),
           "--copy_root_dir", str(COPY_ROOT), "--patch_files_json", json.dumps([str(p) for p in job["patches"]])]
    t0 = time.time()
    with open(M / "evals" / f"{name}.log", "w") as f:
        rc = subprocess.run(cmd, cwd=M / "src", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    ok = pred_path(name).exists()
    return name, f"rc={rc} ok={ok}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs_json")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs_json).read_text())
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for fu in cf.as_completed([ex.submit(run_job, j, a.workers) for j in jobs]):
            name, st, dt = fu.result()
            print(f"{time.strftime('%H:%M:%S')} {name} {st} {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
