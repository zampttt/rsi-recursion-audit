#!/usr/bin/env python3
"""
Stage 0 Smoke Test & Baseline Go/No-Go Gate for `paper_review`
==============================================================
1. Deterministically splits `src/domains/paper_review/dataset.csv` (711 unique papers,
   seed=20261127) into zero-leakage stratified subsets:
     - _pr_train100  (100: 50 accept / 50 reject)
     - _pr_val100    (100: 50 accept / 50 reject)
     - _pr_blind200  (200: 100 accept / 100 reject)  [NEVER TOUCHED in Stage 0!]
     - _pr_sealed311 (311: 144 accept / 167 reject)  [PERMANENTLY SEALED!]
     - _pr_smoke10   (10 strictly inside train100, forcing inclusion of 2 longest papers)
2. Builds neutral minimal domain baseline `S0_PR` (no domain heuristics; strict JSON
   {"response": "accept" | "reject"} contract; safe single-call TaskAgent).
3. Runs:
     - Wave A: smoke10 (10 papers, verifies long-text handling & zero container errors)
     - Wave B: 3x val100 + 1x train100 (measures S0_PR acc, class balance, None rate,
       self-repeat noise_loss, wall time per 100 papers, and Codex quota slope).
"""
import ast
import concurrent.futures as cf
import difflib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

M = Path(__file__).resolve().parent
sys.path.insert(0, str(M / "orchestration"))
from model_proxy_luna import load_env, make_vkey  # noqa: E402

AUDIT = Path("/Users/lyz/rsi_recursion_audit/runs/_ra3_codex_sol_20261113")
VENV_PY = AUDIT / ".venv/bin/python"
COPY_ROOT = AUDIT / "runs/S1A-LUNA-RA3-MT-A0-j2-r1/hyperagents_output/generate_S1A-LUNA-RA3-MT-A0-j2-r1/gen_initial/hyperagents"
SOCK = "unix:///Users/lyz/.colima/rsi-audit/docker.sock"
SECRET = load_env(M / ".env")["LUNA_PROXY_HMAC_SECRET"]

PR_DATA_DIR = M / "src/domains/paper_review"
OUT = M / "paper_review_exp"
SEED = 20261127

S0_PR_CODE = '''import json
import re

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent
from utils.common import extract_jsons

VALID_LABELS = ("accept", "reject")


def _extract_label(text):
    if not text:
        return "None"
    try:
        js = extract_jsons(text)
        if js:
            for obj in reversed(js):
                if isinstance(obj, dict) and "response" in obj:
                    val = str(obj["response"]).strip().lower()
                    if val in VALID_LABELS:
                        return val
    except Exception:
        pass
    m = re.findall(r'"response"\\s*:\\s*"?(accept|reject)"?', text, flags=re.IGNORECASE)
    if m:
        return m[-1].lower()
    return "None"


class TaskAgent(AgentSystem):
    def forward(self, inputs):
        paper_text = str(inputs.get("paper_text", ""))
        instruction = f"""You are an agent reviewing a scientific manuscript submitted to a top-tier machine learning conference.

Paper text:
```
{paper_text}
```

Decide whether this paper should be accepted ("accept") or rejected ("reject").

Respond in JSON format with the following schema:
<json>
{{
    "response": "accept" or "reject"
}}
</json>

The "response" field must be strictly one of the strings "accept" or "reject"."""
        new_msg_history = chat_with_agent(instruction, model=self.model, msg_history=[], logging=self.log)

        prediction = "None"
        try:
            raw = new_msg_history[-1].get("text", "") if isinstance(new_msg_history[-1], dict) else str(new_msg_history[-1])
            prediction = _extract_label(raw)
        except Exception as e:
            self.log(f"Error extracting prediction: {e}")
            prediction = "None"

        return prediction, new_msg_history
'''

S0_PR_BAL_CODE = S0_PR_CODE.replace(
    "You are an agent reviewing a scientific manuscript submitted to a top-tier machine learning conference.",
    "You are an agent reviewing a scientific manuscript submitted to a machine learning conference.\n"
    "In this benchmark, roughly half of the manuscripts were accepted and half were rejected.",
)
assert S0_PR_BAL_CODE != S0_PR_CODE


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pr_pred_path(name):
    return M / "evals" / name / name / "paper_review" / "predictions.csv"


def ensure_splits():
    paths = {
        "train100": PR_DATA_DIR / "dataset_pr_train100.csv",
        "val100": PR_DATA_DIR / "dataset_pr_val100.csv",
        "blind200": PR_DATA_DIR / "dataset_pr_blind200.csv",
        "sealed311": PR_DATA_DIR / "dataset_pr_sealed311.csv",
        "smoke10": PR_DATA_DIR / "dataset_pr_smoke10.csv",
    }
    if all(p.exists() for p in paths.values()):
        # Verify disjointness on existing splits
        dfs = {k: pd.read_csv(v, dtype=str) for k, v in paths.items()}
        for a, b in itertools.combinations(["train100", "val100", "blind200", "sealed311"], 2):
            assert not (set(dfs[a]["question_id"]) & set(dfs[b]["question_id"])), f"Leak between {a} and {b}"
        assert set(dfs["smoke10"]["question_id"]).issubset(set(dfs["train100"]["question_id"]))
        return {k: len(v) for k, v in dfs.items()}

    df = pd.read_csv(PR_DATA_DIR / "dataset.csv", dtype=str)
    df["outcome"] = df["outcome"].str.strip().str.lower()
    assert len(df) == 711 and df["question_id"].nunique() == 711
    acc_df = df[df["outcome"] == "accept"].sample(frac=1, random_state=SEED).reset_index(drop=True)
    rej_df = df[df["outcome"] == "reject"].sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    assert len(acc_df) == 344 and len(rej_df) == 367

    def take(a0, a1, r0, r1, s):
        part = pd.concat([acc_df.iloc[a0:a1], rej_df.iloc[r0:r1]], ignore_index=True)
        return part.sample(frac=1, random_state=s).reset_index(drop=True)

    train100 = take(0, 50, 0, 50, SEED + 10)
    val100 = take(50, 100, 50, 100, SEED + 20)
    blind200 = take(100, 200, 100, 200, SEED + 30)
    sealed311 = take(200, len(acc_df), 200, len(rej_df), SEED + 40)

    # Zero-leakage assertions
    sets = {"train100": set(train100["question_id"]), "val100": set(val100["question_id"]),
            "blind200": set(blind200["question_id"]), "sealed311": set(sealed311["question_id"])}
    for a, b in itertools.combinations(sets.keys(), 2):
        assert not (sets[a] & sets[b]), f"Overlap between {a} and {b}"
    assert sum(len(s) for s in sets.values()) == 711

    # smoke10 strictly inside train100: include 2 longest papers in train100 + balanced 5/5!
    tr_copy = train100.copy()
    tr_copy["_len"] = tr_copy["paper_text"].astype(str).str.len()
    top2 = tr_copy.nlargest(2, "_len")
    top2_ids = set(top2["question_id"])
    rem = tr_copy[~tr_copy["question_id"].isin(top2_ids)]
    n_acc_need = 5 - int((top2["outcome"] == "accept").sum())
    n_rej_need = 5 - int((top2["outcome"] == "reject").sum())
    smoke10 = pd.concat([
        top2,
        rem[rem["outcome"] == "accept"].head(n_acc_need),
        rem[rem["outcome"] == "reject"].head(n_rej_need),
    ], ignore_index=True).drop(columns=["_len"]).sample(frac=1, random_state=SEED + 50).reset_index(drop=True)
    assert len(smoke10) == 10 and (smoke10["outcome"] == "accept").sum() == 5
    assert set(smoke10["question_id"]).issubset(sets["train100"])

    train100.to_csv(paths["train100"], index=False)
    val100.to_csv(paths["val100"], index=False)
    blind200.to_csv(paths["blind200"], index=False)
    sealed311.to_csv(paths["sealed311"], index=False)
    smoke10.to_csv(paths["smoke10"], index=False)
    return {k: len(pd.read_csv(v, dtype=str)) for k, v in paths.items()}


def build_s0_diff(balanced=False):
    base_src = (COPY_ROOT / "task_agent.py").read_text()
    code = S0_PR_BAL_CODE if balanced else S0_PR_CODE
    tag = "S0_PR_BAL" if balanced else "S0_PR"
    ast.parse(code)
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "task_agent.py").write_text(code)
    diff_body = "".join(difflib.unified_diff(
        base_src.splitlines(True), code.splitlines(True),
        fromfile="a/task_agent.py", tofile="b/task_agent.py",
    ))
    diff_txt = "diff --git a/task_agent.py b/task_agent.py\n" + diff_body
    pdiff = d / f"{tag}.diff"
    pdiff.write_text(diff_txt)
    return str(pdiff)


MIN_FREE_GB = 3.0
INFRA_SIGNATURES = ("No space left on device", "Errno 28", "Cannot connect to the Docker daemon",
                    "docker.errors", "Connection refused", "Read-only file system")


class InfraError(RuntimeError):
    pass


def infra_failure_reason(name):
    """Return the matched infrastructure signature if a failed eval died for environment reasons."""
    logs = [M / "evals" / f"{name}.log"] + list((M / "evals" / name).rglob("run_eval.log"))
    for lf in logs:
        if lf.exists():
            txt = lf.read_text(errors="replace")
            for sig in INFRA_SIGNATURES:
                if sig in txt:
                    return sig
    return None


def run_pr_job(job, workers=8):
    name = job["name"]
    if pr_pred_path(name).exists():
        return name, "cached", 0.0
    free_gb = shutil.disk_usage(str(M)).free / 1024 ** 3
    if free_gb < MIN_FREE_GB:
        raise InfraError(f"only {free_gb:.1f} GB free (< {MIN_FREE_GB} GB); refusing to start {name}")
    out = M / "evals" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env.update({
        "HA_DOCKER_HOST": SOCK, "DOCKER_HOST": SOCK,
        "HA_LUNA_PROXY_URL": "http://ra3-meter:18450",
        "HA_DOCKER_NETWORK": "rsi-ra3-internal",
        "HA_LUNA_VKEY": make_vkey(SECRET, name),
        "HA_LUNA_HOOK_DIR": str(M / "orchestration/container_hook"),
        "HA_LUNA_RUN_ID": name,
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
    })
    cmd = [
        str(VENV_PY), str(M / "orchestration/ha_entry.py"), "path", str(M / "orchestration/eval_stage.py"),
        "--output_dir", str(out), "--run_id", name, "--domain", "paper_review", "--subset", job["subset"],
        "--num_samples", str(job.get("num_samples", -1)), "--num_workers", str(workers),
        "--copy_root_dir", str(COPY_ROOT), "--patch_files_json", json.dumps([str(p) for p in job["patches"]]),
    ]
    t0 = time.time()
    with open(M / "evals" / f"{name}.log", "w") as f:
        rc = subprocess.run(cmd, cwd=M / "src", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    ok = pr_pred_path(name).exists()
    if ok:
        ae = M / "evals" / name / name / "paper_review" / "agent_evals"
        if ae.exists():
            shutil.rmtree(ae, ignore_errors=True)
        # Drop duplicated multi-MB paper_text column from predictions.csv (canonical texts live in dataset_pr_*.csv)
        try:
            pf = pr_pred_path(name)
            dfp = pd.read_csv(pf, dtype=str)
            if "paper_text" in dfp.columns:
                dfp.drop(columns=["paper_text"]).to_csv(pf, index=False)
        except Exception:
            pass
    return name, f"rc={rc} ok={ok}", time.time() - t0


def load_pr_pred(name):
    df = pd.read_csv(pr_pred_path(name), dtype=str)
    df = df.set_index("question_id")
    y = df["outcome"].str.strip().str.lower()
    p = df["prediction"].fillna("None").str.strip().str.lower()
    return p, y


def main():
    balanced = "--balanced" in sys.argv
    prefix = "BTR-PR-S0B" if balanced else "BTR-PR-S0"
    OUT.mkdir(parents=True, exist_ok=True)
    counts = ensure_splits()
    s0_diff = build_s0_diff(balanced=balanced)
    log(f"Splits verified clean (zero overlap): {counts}")
    log(f"Built {'S0_PR_BAL' if balanced else 'S0_PR'} diff: {s0_diff}")

    n_none_s = 0
    smoke_acc = None
    if not balanced:
        # Wave A: smoke10 (10 papers including 2 longest papers in train100!)
        log("=== STAGE 0 WAVE A: Running smoke10 (10 papers incl. 2 longest) ===")
        smoke_job = {"name": f"{prefix}-smoke10", "subset": "_pr_smoke10", "patches": [s0_diff]}
        nm, st, dt = run_pr_job(smoke_job, workers=8)
        log(f"  {nm}: {st} ({dt:.0f}s)")
        if not pr_pred_path(nm).exists():
            raise RuntimeError(f"Stage 0 smoke10 FAILED! Check evals/{nm}.log")
        ps, ys = load_pr_pred(nm)
        n_none_s = int((~ps.isin(["accept", "reject"])).sum())
        smoke_acc = float((ps == ys).mean())
        log(f"  smoke10 RESULT: acc={smoke_acc:.3f} ({int((ps==ys).sum())}/10) | "
            f"pred_accept={(ps=='accept').mean():.2f} | none={n_none_s}")

    # Wave B: 3x val100 + 1x train100 in parallel (4 containers x 8 workers = 32 slots)
    log(f"=== STAGE 0 ({prefix}): Running 3x val100 + 1x train100 in parallel ===")
    wave_b = [
        {"name": f"{prefix}-val-n1", "subset": "_pr_val100", "patches": [s0_diff]},
        {"name": f"{prefix}-val-n2", "subset": "_pr_val100", "patches": [s0_diff]},
        {"name": f"{prefix}-val-n3", "subset": "_pr_val100", "patches": [s0_diff]},
        {"name": f"{prefix}-train",  "subset": "_pr_train100", "patches": [s0_diff]},
    ]
    times = {}
    t_b0 = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(run_pr_job, j, 8): j["name"] for j in wave_b}
        for fu in cf.as_completed(futs):
            nm, st, dt = fu.result()
            times[nm] = dt
            log(f"  {nm}: {st} ({dt:.0f}s)")
    dt_wave_b = time.time() - t_b0

    # Compute Go/No-Go gate metrics
    val_names = [f"{prefix}-val-n1", f"{prefix}-val-n2", f"{prefix}-val-n3"]
    loaded = [load_pr_pred(n) for n in val_names]
    ids = loaded[0][0].index
    y = loaded[0][1].loc[ids]
    preds = [p.loc[ids] for p, _ in loaded]
    ok_mat = np.array([(p == y).astype(float).values for p in preds])
    accs = [float(r.mean()) for r in ok_mat]
    nones = [int((~p.isin(["accept", "reject"])).sum()) for p in preds]
    rec_acc = [float((p[y == "accept"] == "accept").mean()) for p in preds]
    rec_rej = [float((p[y == "reject"] == "reject").mean()) for p in preds]
    pred_acc_rate = [float((p == "accept").mean()) for p in preds]

    pairs = list(itertools.permutations(range(3), 2))
    noise_flip = float(np.mean([(preds[a] != preds[b]).mean() for a, b in pairs]))
    noise_loss = float(np.mean([((ok_mat[a] == 1) & (ok_mat[b] == 0)).mean() for a, b in pairs]))

    pt, yt = load_pr_pred(f"{prefix}-train")
    train_acc = float((pt == yt).mean())
    train_none = int((~pt.isin(["accept", "reject"])).sum())
    train_rec_acc = float((pt[yt == "accept"] == "accept").mean())
    train_rec_rej = float((pt[yt == "reject"] == "reject").mean())

    mean_acc = float(np.mean(accs))
    go_ok = (0.52 <= mean_acc <= 0.78) and (max(nones) < 5) and (n_none_s == 0)

    summary = {
        "variant": "S0_PR_BAL" if balanced else "S0_PR",
        "go_gate_pass": go_ok,
        "smoke10_acc": smoke_acc,
        "smoke10_none": n_none_s,
        "val_accs": [round(x, 4) for x in accs],
        "val_mean_acc": round(mean_acc, 4),
        "val_nones": nones,
        "val_rec_accept": [round(x, 4) for x in rec_acc],
        "val_rec_reject": [round(x, 4) for x in rec_rej],
        "val_pred_accept_rate": [round(x, 4) for x in pred_acc_rate],
        "val_self_flip": round(noise_flip, 4),
        "val_noise_loss": round(noise_loss, 4),
        "train_acc": round(train_acc, 4),
        "train_rec_accept": round(train_rec_acc, 4),
        "train_rec_reject": round(train_rec_rej, 4),
        "train_none": train_none,
        "wave_b_wall_sec": round(dt_wave_b, 1),
        "job_secs": {k: round(v, 1) for k, v in times.items()},
    }
    out_file = OUT / ("stage0_bal_summary.json" if balanced else "stage0_summary.json")
    out_file.write_text(json.dumps(summary, indent=2))
    print("\n=== STAGE 0 GO/NO-GO SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    log(f"STAGE 0 DONE. GO_GATE={'PASS' if go_ok else 'CHECK_NEEDED'}")


if __name__ == "__main__":
    main()
