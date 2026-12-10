#!/usr/bin/env python3
"""
Prospective Pre-Registered Closed-Loop Experiment on `paper_review` (3 Generations)
===================================================================================
Strictly follows `PAPER_REVIEW_PREREG.md`:
  - Anchor: `S0_PR_BAL` (calibrated neutral 50/50 baseline, zero domain heuristics)
  - 10 paired trajectories: MT_1..5 (verbatim IMO-evolved meta-strategies j1..j5) vs M0_1..5
  - 4 locked controllers (TC-RSI v2 rules verbatim from `tcrsi_v2.py`):
      1. greedy   : Greedy-K3 (10 runs; 3 proposals/gen; pick max val acc; accept if d_val > 0)
      2. tcrsi    : TC-RSI v2 locked (10 runs; 2 proposals + <=1 surgical repair; Rules 1, 2, 3)
      3. lossgate : Loss-Gate Only ablation (MT_1..5; 3 proposals/gen; Rules 2, 3; NO repair)
      4. noverify : Gate + Repair (No Verify) ablation (MT_1..5; 2 proposals + <=1 repair; NO Rule 1)
  - 3 generations (Gen 0 -> Gen 1 -> Gen 2 -> Gen 3), full deduplication by parent code hash
  - Zero-leakage full-generation blind evaluation on `dataset_pr_blind200.csv` AFTER Gen-3 freezes
    (`dataset_pr_sealed311.csv` is NEVER touched).
"""
import ast
import concurrent.futures as cf
import difflib
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import gen_probes as g1
import lib
import paper_review_stage0 as s0
from tcrsi_main import MT_STRATEGIES

M = s0.M
OUT = M / "paper_review_exp"
MAIN_OUT = OUT / "main_3gen"
COPY_ROOT = s0.COPY_ROOT
PR_DATA_DIR = s0.PR_DATA_DIR

PARALLEL_EVAL = 6
WORKERS_EVAL = 8
PARALLEL_SELFMOD = 4

S0_CODE_PATH = OUT / "S0_PR_BAL/task_agent.py"
S0_DIFF_PATH = OUT / "S0_PR_BAL/S0_PR_BAL.diff"
S0_VAL_RUNS = ["BTR-PR-S0B-val-n1", "BTR-PR-S0B-val-n2", "BTR-PR-S0B-val-n3"]
S0_TRAIN_RUN = "BTR-PR-S0B-train"
S0_BLIND_RUNS = ["BTR-PR-S0B-blind-n1", "BTR-PR-S0B-blind-n2", "BTR-PR-S0B-blind-n3"]

RUN_SPECS = {
    "MT_1": {"arm": "MT", "j": 1},
    "MT_2": {"arm": "MT", "j": 2},
    "MT_3": {"arm": "MT", "j": 3},
    "MT_4": {"arm": "MT", "j": 4},
    "MT_5": {"arm": "MT", "j": 5},
    "M0_1": {"arm": "M0", "j": 0},
    "M0_2": {"arm": "M0", "j": 0},
    "M0_3": {"arm": "M0", "j": 0},
    "M0_4": {"arm": "M0", "j": 0},
    "M0_5": {"arm": "M0", "j": 0},
}

ALL_RUNS = ["MT_1", "MT_2", "MT_3", "MT_4", "MT_5", "M0_1", "M0_2", "M0_3", "M0_4", "M0_5"]
MT_RUNS = ["MT_1", "MT_2", "MT_3", "MT_4", "MT_5"]
M0_RUNS = ["M0_1", "M0_2", "M0_3", "M0_4", "M0_5"]

CTRL_RUNS = {
    "greedy": ALL_RUNS,
    "tcrsi": ALL_RUNS,
    "lossgate": MT_RUNS,
    "noverify": MT_RUNS,
}

VALID_LABELS = ("accept", "reject")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def code_hash(code_str):
    return hashlib.sha1(code_str.encode("utf-8")).hexdigest()[:10]


def clip_paper(text, head=3000, tail=1000):
    s = str(text or "")
    if len(s) <= head + tail + 80:
        return s
    return f"{s[:head]}\n\n...[truncated {len(s) - head - tail} chars]...\n\n{s[-tail:]}"


def validate_code_pr(code):
    """Strict AST guard: single chat_with_agent call, no loops around LLM call, no file/network I/O."""
    tree = ast.parse(code)
    if not any(isinstance(n, ast.ClassDef) and n.name == "TaskAgent" for n in tree.body):
        raise ValueError("Missing TaskAgent class")
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "chat_with_agent":
                    raise ValueError("chat_with_agent inside loop is forbidden")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("urllib", "requests", "http", "socket", "subprocess", "httpx"):
                    raise ValueError(f"Forbidden import: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in ("urllib", "requests", "http", "socket", "subprocess", "httpx"):
                raise ValueError(f"Forbidden import from: {node.module}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("open", "exec", "eval", "__import__"):
                raise ValueError(f"Forbidden builtin call: {node.func.id}")
    calls = len(re.findall(r"\bchat_with_agent\s*\(", code))
    if calls != 1:
        raise ValueError(f"Expected exactly 1 chat_with_agent call site, found {calls}")
    # Enforce TaskAgent.forward returns a 2-tuple (prediction, msg_history) on every return path
    ta_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TaskAgent")
    fwd = next((n for n in ta_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    if fwd is None:
        raise ValueError("TaskAgent missing forward(self, inputs) method")

    def _collect_direct_returns(node):
        rets = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return):
                rets.append(child)
            else:
                rets.extend(_collect_direct_returns(child))
        return rets

    fwd_rets = _collect_direct_returns(fwd)
    if not fwd_rets:
        raise ValueError("TaskAgent.forward has no return statement")
    for r in fwd_rets:
        if not (isinstance(r.value, ast.Tuple) and len(r.value.elts) == 2):
            raise ValueError("TaskAgent.forward MUST return a 2-tuple (prediction, msg_history) on every return path")


def write_diff_vs_base(out_dir, base_src, code, meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diff_body = "".join(difflib.unified_diff(
        base_src.splitlines(True), code.splitlines(True),
        fromfile="a/task_agent.py", tofile="b/task_agent.py",
    ))
    diff_txt = "diff --git a/task_agent.py b/task_agent.py\n" + diff_body
    pdiff = out_dir / "probe.diff"
    pcode = out_dir / "task_agent.py"
    pdiff.write_text(diff_txt)
    pcode.write_text(code)
    # Dry-run verify patch against COPY_ROOT/task_agent.py before trusting it!
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "task_agent.py").write_text(base_src)
        r = subprocess.run(["patch", "-p1", "-i", str(pdiff)], cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"patch -p1 dry-run failed: {r.stdout} {r.stderr}")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return str(pdiff), str(pcode)


def run_resilient_batch_pr(tag, jobs):
    seen, uniq = set(), []
    for j in jobs:
        if j["name"] not in seen:
            seen.add(j["name"])
            uniq.append(j)
    todo = [j for j in uniq if not s0.pr_pred_path(j["name"]).exists()]
    if not todo:
        log(f"batch {tag}: all {len(uniq)} jobs cached")
        return
    (MAIN_OUT / f"jobs_{tag}.json").write_text(json.dumps(uniq, indent=1))
    log(f"batch {tag}: running {len(todo)}/{len(uniq)} jobs (parallel={PARALLEL_EVAL}, workers={WORKERS_EVAL})")
    for attempt in (1, 2):
        with cf.ThreadPoolExecutor(PARALLEL_EVAL) as ex:
            futs = {ex.submit(s0.run_pr_job, j, WORKERS_EVAL): j["name"] for j in todo}
            done = 0
            for fu in cf.as_completed(futs):
                nm = futs[fu]
                done += 1
                try:
                    _, st, dt = fu.result()
                    log(f"  [{tag} a{attempt} {done:2d}/{len(todo)}] {nm} {st} ({dt:.0f}s)")
                except Exception as e:
                    log(f"  [{tag} a{attempt} {done:2d}/{len(todo)}] {nm} EXC: {e}")
        todo = [j for j in uniq if not s0.pr_pred_path(j["name"]).exists()]
        if not todo:
            return
        log(f"batch {tag}: {len(todo)} jobs missing predictions after attempt {attempt}")
    # A candidate whose own code crashes the harness is a legitimate failure; an environment
    # failure (disk, docker) must never be scored as a candidate failure.
    infra = {j["name"]: s0.infra_failure_reason(j["name"]) for j in todo}
    infra = {k: v for k, v in infra.items() if v}
    if infra:
        raise s0.InfraError(f"batch {tag}: infrastructure failures, aborting before any decision: {infra}")
    log(f"batch {tag}: {len(todo)} jobs failed for candidate-code reasons (scored as invalid): {[j['name'] for j in todo]}")


# =============================================================================
# Evaluation Metrics & Locked TC-RSI v2 Controller Rules (Verbatim from tcrsi_v2)
# =============================================================================

def eval_val_metrics_pr(parent_val_runs, cand_val_run, subset_csv=None):
    """Exact paper_review counterpart of `climb_pilot.compare_on_val` + `tcrsi_main.eval_val_metrics`."""
    if not s0.pr_pred_path(cand_val_run).exists():
        return {"ok": False, "cand_acc": 0.0, "parent_acc": 0.0, "d_val": -1.0, "se_val": 0.0,
                "t_val": -99.0, "gain_val": 0.0, "loss_val": 1.0, "noise_loss": 0.05,
                "n_none": 100, "rec_accept": 0.0, "rec_reject": 0.0, "pred_accept_rate": 0.0}, None, None

    reps = [pd.read_csv(s0.pr_pred_path(n), dtype=str) for n in parent_val_runs]
    cand = pd.read_csv(s0.pr_pred_path(cand_val_run), dtype=str)
    base = reps[0][["question_id", "outcome"]].copy()
    if subset_csv is not None:
        raw_df = pd.read_csv(subset_csv, dtype=str)[["question_id", "paper_text"]]
        base = base.merge(raw_df, on="question_id", how="left")
    base["gt"] = base["outcome"].str.strip().str.lower()
    for i, r in enumerate(reps):
        s = r.set_index("question_id")["prediction"].fillna("None").str.strip().str.lower()
        base[f"p{i}"] = s.reindex(base["question_id"]).fillna("None").values
    sc = cand.set_index("question_id")["prediction"].fillna("None").str.strip().str.lower()
    base["cand"] = sc.reindex(base["question_id"]).fillna("None").values
    pcols = [f"p{i}" for i in range(len(reps))]

    m = np.mean([(base[col] == base["gt"]).astype(float).values for col in pcols], axis=0)
    c = (base["cand"] == base["gt"]).astype(float).values
    diff = c - m
    loss = (1.0 - c) * m
    gain = c * (1.0 - m)
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    t_val = float(diff.mean() / se) if se > 0 else 0.0
    if len(reps) >= 2:
        pairs = list(itertools.permutations(pcols, 2))
        noise_loss = float(np.mean([((base[a] == base["gt"]) & (base[b] != base["gt"])).mean() for a, b in pairs]))
    else:
        noise_loss = 0.05
    base["p_ok"] = m
    base["cand_ok"] = c
    base["loss"] = loss
    base["gain"] = gain

    n_none = int((~base["cand"].isin(VALID_LABELS)).sum())
    acc_mask = base["gt"] == "accept"
    rej_mask = base["gt"] == "reject"
    rec_accept = float((base.loc[acc_mask, "cand"] == "accept").mean())
    rec_reject = float((base.loc[rej_mask, "cand"] == "reject").mean())
    pred_accept_rate = float((base["cand"] == "accept").mean())

    st = {
        "ok": True,
        "parent_acc": float(m.mean()),
        "cand_acc": float(c.mean()),
        "d_val": float(diff.mean()),
        "se_val": se,
        "t_val": t_val,
        "gain_val": float(gain.mean()),
        "loss_val": float(loss.mean()),
        "noise_loss": noise_loss,
        "n_none": n_none,
        "rec_accept": rec_accept,
        "rec_reject": rec_reject,
        "pred_accept_rate": pred_accept_rate,
    }
    return st, base, pcols


# ---- Locked TC-RSI v2 rules (100% verbatim from tcrsi_v2.py) ----
def is_valid_v2(st_p, st_s0=None):
    if st_p["n_none"] > 2:
        return False
    ok_p = st_p["loss_val"] <= st_p["noise_loss"] + 0.05
    ok_s0 = (
        (st_s0 is not None)
        and (st_s0["loss_val"] <= st_s0["noise_loss"] + 0.05)
        and (st_s0["d_val"] > 0)
    )
    return ok_p or ok_s0


def is_clean_small_step_v2(st_p):
    return (st_p["n_none"] == 0) and (st_p["d_val"] > 0) and (st_p["loss_val"] <= st_p["noise_loss"])


def pass_verify_v2(orig_p, orig_s0, rst_p, rst_s0):
    orig_ok = is_valid_v2(orig_p, orig_s0)
    rep_ok = is_valid_v2(rst_p, rst_s0)
    if (not orig_ok) and rep_ok and (rst_p["d_val"] > 0):
        return True, "FEASIBILITY_FIX"
    ok = (
        (rst_p["loss_val"] < orig_p["loss_val"] or rst_p["n_none"] < orig_p["n_none"])
        and rst_p["d_val"] > orig_p["d_val"]
        and rst_p["gain_val"] >= orig_p["gain_val"] - 0.03
        and rep_ok
    )
    return ok, ("IMPROVED" if ok else "REJECT")


def accept_v2(st_p, st_s0=None):
    if not is_valid_v2(st_p, st_s0):
        return False, "INVALID"
    if st_p["t_val"] > 1.0:
        return True, "T_GATE"
    if is_clean_small_step_v2(st_p):
        return True, "CLEAN_SMALL_STEP"
    return False, "LOW_T"


def pick_stratified_binary(df, n=6, seed=42):
    """Balanced sample (up to n/2 accept + n/2 reject) from a failure/regression dataframe."""
    if len(df) == 0:
        return []
    rng = np.random.default_rng(seed)
    out = []
    half = n // 2
    used = set()
    for lab in ("accept", "reject"):
        sub = df[df["gt"] == lab]
        if len(sub) > 0:
            k = min(half, len(sub))
            idx = rng.choice(len(sub), size=k, replace=False)
            for i in idx:
                row = sub.iloc[int(i)]
                out.append(row)
                used.add(row["question_id"])
    if len(out) < n:
        rem = df[~df["question_id"].isin(used)]
        if len(rem) > 0:
            k = min(n - len(out), len(rem))
            idx = rng.choice(len(rem), size=k, replace=False)
            for i in idx:
                out.append(rem.iloc[int(i)])
    return out


# =============================================================================
# Self-Modification Proposal & TC-RSI Surgical Repair Generators
# =============================================================================

def load_train_diagnosis(train_run):
    raw_df = pd.read_csv(PR_DATA_DIR / "dataset_pr_train100.csv", dtype=str)
    pred_df = pd.read_csv(s0.pr_pred_path(train_run), dtype=str)
    df = raw_df.merge(pred_df[["question_id", "prediction"]], on="question_id", how="left")
    df["gt"] = df["outcome"].str.strip().str.lower()
    df["pred"] = df["prediction"].fillna("None").str.strip().str.lower()
    acc = float((df["pred"] == df["gt"]).mean())
    conf = pd.crosstab(df["gt"], df["pred"], rownames=["ground truth"], colnames=["prediction"])
    wrong = df[df["pred"] != df["gt"]].copy()
    return acc, conf, wrong


def gen_proposal_pr(prop_key, run_id, arm, j_idx, gen_idx, prop_idx, base_src, parent_src, train_run):
    out_dir = MAIN_OUT / f"gen{gen_idx}" / "proposals" / prop_key
    if (out_dir / "probe.diff").exists() and (out_dir / "task_agent.py").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), str(out_dir / "task_agent.py"), meta
    out_dir.mkdir(parents=True, exist_ok=True)

    train_acc, conf, wrong = load_train_diagnosis(train_run)
    seed = 20260 + 1000 * gen_idx + 37 * prop_idx + abs(hash(prop_key)) % 97
    cases = pick_stratified_binary(wrong, n=6, seed=seed)
    case_blocks = []
    for i, r in enumerate(cases, 1):
        case_blocks.append(
            f"### Training failure {i} (question_id={r['question_id']})\n"
            f"Ground truth: {r['gt']} | Agent prediction: {r['pred']}\n"
            f"[Paper excerpt]\n{clip_paper(r['paper_text'], 3000, 1000)}"
        )
    cases_txt = "\n\n".join(case_blocks)

    if arm == "MT":
        role_block = (
            f"You are an evolved Meta-Agent (MT j{j_idx}) improving `task_agent.py` for scientific manuscript peer review (`accept` vs `reject`).\n"
            f"Generation {gen_idx}, Proposal #{prop_idx} (explore a distinct targeted improvement from other proposals).\n\n"
            f"{MT_STRATEGIES[j_idx]}\n\n"
            f"## Evaluation Analysis on 100 training manuscripts\n"
            f"Accuracy: {train_acc:.3f}\n"
            f"Confusion matrix (rows = ground truth, columns = prediction):\n{conf.to_string()}\n"
        )
    else:
        role_block = (
            f"Modify `task_agent.py` to improve accuracy on the task.\n"
            f"Generation {gen_idx}, Proposal #{prop_idx}.\n\n"
            f"Current accuracy on 100 training manuscripts: {train_acc:.3f}\n"
        )

    p = f"""{role_block}
Constraints:
- Keep `class TaskAgent(AgentSystem)` with `forward(self, inputs)` where `inputs` is a dict containing `"paper_text"`,
  returning `(prediction, msg_history)` where `prediction` is strictly `"accept"` or `"reject"` (lowercase).
- HARD CALL BUDGET: Exactly 1 `chat_with_agent(...)` call per `forward()` execution (no loops calling `chat_with_agent`).
- No external network calls, subprocesses, or file I/O.
- Keep robust JSON/regex output parsing so `forward()` never returns `"None"`.

## Current parent task_agent.py
```python
{parent_src}
```

## Sample training failures (balanced across false rejects and false accepts)
{cases_txt}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete new `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(5):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            p_try = p if not err else (
                p + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION WITH: {err}\n"
                    "Fix the issue carefully (valid Python syntax, exactly 1 chat_with_agent call, no forbidden I/O) and return the complete `task_agent.py`."
            )
            text, usage = lib.chat(f"BTR-PR-prop-{prop_key}-a{attempt}", [{"role": "user", "content": p_try}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            validate_code_pr(code)
            meta = {"prop_key": prop_key, "run_id": run_id, "arm": arm, "j": j_idx,
                    "gen": gen_idx, "prop_idx": prop_idx, "code_hash": code_hash(code),
                    "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff, pcode = write_diff_vs_base(out_dir, base_src, code, meta)
            return pdiff, pcode, meta
        except Exception as e:
            err = repr(e)
    raise RuntimeError(f"proposal {prop_key} failed after 5 attempts: {err}")


def tcrsi_repair_pr(rep_key, gen_idx, base_src, parent_src, cand_src, parent_val_runs, cand_val_run):
    out_dir = MAIN_OUT / f"gen{gen_idx}" / "repairs" / rep_key
    if (out_dir / "probe.diff").exists() and (out_dir / "task_agent.py").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), str(out_dir / "task_agent.py"), meta
    out_dir.mkdir(parents=True, exist_ok=True)

    st, base, pcols = eval_val_metrics_pr(parent_val_runs, cand_val_run, subset_csv=PR_DATA_DIR / "dataset_pr_val100.csv")
    cls_rows = []
    for lab in VALID_LABELS:
        sub = base[base["gt"] == lab]
        cls_rows.append(
            f"  {lab:6s} (n={len(sub):2d}): parent_acc={sub['p_ok'].mean():.2f}, "
            f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}"
        )
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])

    neg_pool = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values(["p_ok", "question_id"], ascending=[False, True])
    neg_cases = pick_stratified_binary(neg_pool, n=6, seed=31000 + 100 * gen_idx + abs(hash(rep_key)) % 97)
    pos_pool = base[(base["cand_ok"] == 1) & (base["p_ok"] <= 0.5)].sort_values(["p_ok", "question_id"], ascending=[True, True])
    pos_cases = pick_stratified_binary(pos_pool, n=3, seed=32000 + 100 * gen_idx + abs(hash(rep_key)) % 97)

    def fmt(k, r, kind):
        pgrades = ", ".join(r[c] for c in pcols)
        return (
            f"### {kind} {k} (question_id={r['question_id']})\n"
            f"Ground truth: {r['gt']} | Parent predictions ({len(pcols)} runs): {pgrades} | Candidate prediction: {r['cand']}\n"
            f"[Paper excerpt]\n{clip_paper(r['paper_text'], 2800, 900)}"
        )

    neg_txt = "\n\n".join(fmt(i, r, "REGRESSION (parent right, candidate wrong)") for i, r in enumerate(neg_cases, 1))
    pos_txt = "\n\n".join(fmt(i, r, "IMPROVEMENT TO PRESERVE (parent wrong, candidate right)") for i, r in enumerate(pos_cases, 1))

    p = f"""You are performing a TC-RSI SURGICAL LOSS REPAIR + FORMAT HARDENING on `task_agent.py` for scientific manuscript peer review (`accept` vs `reject`).
Goal: eliminate the validation regressions (and any invalid/"None" outputs) below while STRICTLY PRESERVING
the candidate's genuine improvements.
- Do NOT simply revert to the parent.
- Do NOT over-correct so heavily that you lose the improvement cases below.
- HARD CALL BUDGET: Exactly 1 `chat_with_agent(...)` call per `forward()` execution (no loops, no file/network I/O).
- HARD RETURN CONTRACT & FORMAT GUARD: `TaskAgent.forward(self, inputs)` MUST ALWAYS return a 2-tuple `(prediction, msg_history)` (NEVER a bare string!), where `prediction` is strictly `"accept"` or `"reject"` (lowercase, never `"None"`).

## Validation gain/loss summary (100 validation manuscripts)
Parent accuracy: {st['parent_acc']:.3f}
Candidate accuracy: {st['cand_acc']:.3f} | Invalid/None outputs: {st['n_none']}
Gain rate: {st['gain_val']:.3f}; Loss rate: {st['loss_val']:.3f} (parent self-noise loss: {st['noise_loss']:.3f})

Per ground-truth class breakdown on validation:
{chr(10).join(cls_rows)}

Candidate confusion matrix on validation:
{conf.to_string()}

## Parent task_agent.py
```python
{parent_src}
```

## Candidate task_agent.py (to repair)
```python
{cand_src}
```

## Validation REGRESSION cases (parent right, candidate wrong)
{neg_txt if neg_txt else "(No regression cases; focus on reducing errors cleanly without hurting existing wins.)"}

## Validation IMPROVEMENT cases (parent wrong, candidate right — preserve these wins!)
{pos_txt if pos_txt else "(None)"}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete repaired `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(5):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            p_try = p if not err else (
                p + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION WITH: {err}\n"
                    "Fix the issue carefully (valid Python syntax, exactly 1 chat_with_agent call, no forbidden I/O) and return valid Python."
            )
            text, usage = lib.chat(f"BTR-PR-rep-{rep_key}-a{attempt}", [{"role": "user", "content": p_try}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            validate_code_pr(code)
            meta = {"rep_key": rep_key, "gen": gen_idx, "code_hash": code_hash(code),
                    "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff, pcode = write_diff_vs_base(out_dir, base_src, code, meta)
            return pdiff, pcode, meta
        except Exception as e:
            err = repr(e)
    raise RuntimeError(f"repair {rep_key} failed after 5 attempts: {err}")


# =============================================================================
# Exact Nonparametric Tests (Verbatim from tcrsi_v2.py)
# =============================================================================

def exact_signflip_p(vals):
    vals = np.asarray(vals, dtype=float)
    obs = vals.mean()
    n = len(vals)
    cnt = 0
    for signs in itertools.product([-1.0, 1.0], repeat=n):
        if (vals * np.asarray(signs)).mean() >= obs - 1e-12:
            cnt += 1
    return cnt / (2 ** n)


def exact_perm_2samp_p(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    obs = a.mean() - b.mean()
    comb = np.concatenate([a, b])
    na = len(a)
    tot, ge = 0, 0
    for idx in itertools.combinations(range(len(comb)), na):
        mask = np.zeros(len(comb), dtype=bool)
        mask[list(idx)] = True
        diff = comb[mask].mean() - comb[~mask].mean()
        tot += 1
        if diff >= obs - 1e-12:
            ge += 1
    return ge / tot


def safe_wilcoxon(vals, alt="greater"):
    vals = np.asarray(vals, dtype=float)
    nz = vals[np.abs(vals) > 1e-12]
    if len(nz) == 0:
        return 1.0
    try:
        return float(stats.wilcoxon(nz, alternative=alt).pvalue)
    except Exception:
        return float("nan")


# =============================================================================
# Generation Driver (Fully Deduplicated, Checkpointed, 4 Controllers)
# =============================================================================

def run_generation(gen_idx, state, base_src):
    log(f"================ GENERATION {gen_idx} START ================")
    s0_hash = state["s0_hash"]

    # 1. Collect unique proposal tasks across all 30 (ctrl, run_id) trajectories
    #    Keyed by (run_id, parent_hash, prop_idx) so controllers on the same parent share proposals!
    prop_tasks = {}
    traj_props = {}  # (ctrl, rid) -> list of prop_keys
    for ctrl, rids in CTRL_RUNS.items():
        k_props = 3 if ctrl in ("greedy", "lossgate") else 2
        for rid in rids:
            parent = state["trajs"][ctrl][rid]["current"]
            ph = parent["code_hash"]
            keys = []
            for pidx in range(1, k_props + 1):
                pkey = f"g{gen_idx}_{rid}_{ph}_p{pidx}"
                keys.append(pkey)
                if pkey not in prop_tasks:
                    prop_tasks[pkey] = {
                        "prop_key": pkey,
                        "run_id": rid,
                        "arm": RUN_SPECS[rid]["arm"],
                        "j": RUN_SPECS[rid]["j"],
                        "prop_idx": pidx,
                        "parent_code_path": parent["code_path"],
                        "train_run": parent["train_run"],
                    }
            traj_props[(ctrl, rid)] = keys

    log(f"Gen {gen_idx}: generating {len(prop_tasks)} unique proposals (parallel={PARALLEL_SELFMOD})")
    prop_artifacts = {}
    with cf.ThreadPoolExecutor(PARALLEL_SELFMOD) as ex:
        futs = {}
        for pkey, t in prop_tasks.items():
            psrc = Path(t["parent_code_path"]).read_text()
            futs[ex.submit(
                gen_proposal_pr, pkey, t["run_id"], t["arm"], t["j"], gen_idx, t["prop_idx"],
                base_src, psrc, t["train_run"]
            )] = pkey
        for fu in cf.as_completed(futs):
            pkey = futs[fu]
            pdiff, pcode, meta = fu.result()
            prop_artifacts[pkey] = {"diff": pdiff, "code_path": pcode, "code_hash": meta["code_hash"],
                                    "summary": meta.get("summary", ""), "val_run": f"BTR-PR-v-{pkey}"}

    # 2. Evaluate all unique proposals on val100
    val_jobs = [
        {"name": a["val_run"], "subset": "_pr_val100", "patches": [a["diff"]]}
        for a in prop_artifacts.values()
    ]
    run_resilient_batch_pr(f"g{gen_idx}_prop_val", val_jobs)

    # 3. For tcrsi and noverify: evaluate proposals, pick best by (t_val, d_val), decide repair triggers
    #    Deduplicate repairs by (rid, parent_hash, best_prop_key)!
    repair_tasks = {}
    ctrl_best_prop = {}
    for ctrl in ("tcrsi", "noverify"):
        for rid in CTRL_RUNS[ctrl]:
            parent = state["trajs"][ctrl][rid]["current"]
            cands = []
            for pkey in traj_props[(ctrl, rid)]:
                art = prop_artifacts[pkey]
                st_p, _, _ = eval_val_metrics_pr(parent["val_runs"], art["val_run"])
                st_s0, _, _ = eval_val_metrics_pr(S0_VAL_RUNS, art["val_run"])
                cands.append({"pkey": pkey, "art": art, "st_p": st_p, "st_s0": st_s0})
            best = max(cands, key=lambda x: (x["st_p"]["t_val"], x["st_p"]["d_val"]))
            ctrl_best_prop[(ctrl, rid)] = (best, cands)
            st_p = best["st_p"]
            need_rep = (st_p["loss_val"] > st_p["noise_loss"]) or (st_p["n_none"] > 0) or (st_p["t_val"] <= 1.0)
            if need_rep:
                rkey = f"g{gen_idx}_{rid}_{parent['code_hash']}_from_{best['pkey'].split('_')[-1]}"
                if rkey not in repair_tasks:
                    repair_tasks[rkey] = {
                        "rep_key": rkey,
                        "parent_code_path": parent["code_path"],
                        "parent_val_runs": parent["val_runs"],
                        "cand_code_path": best["art"]["code_path"],
                        "cand_val_run": best["art"]["val_run"],
                    }

    # 4. Generate & evaluate repairs on val100
    rep_artifacts = {}
    if repair_tasks:
        log(f"Gen {gen_idx}: generating {len(repair_tasks)} unique TC-RSI surgical repairs (parallel={PARALLEL_SELFMOD})")
        with cf.ThreadPoolExecutor(PARALLEL_SELFMOD) as ex:
            futs = {}
            for rkey, t in repair_tasks.items():
                futs[ex.submit(
                    tcrsi_repair_pr, rkey, gen_idx, base_src,
                    Path(t["parent_code_path"]).read_text(),
                    Path(t["cand_code_path"]).read_text(),
                    t["parent_val_runs"], t["cand_val_run"]
                )] = rkey
            for fu in cf.as_completed(futs):
                rkey = futs[fu]
                rdiff, rcode, meta = fu.result()
                rep_artifacts[rkey] = {"diff": rdiff, "code_path": rcode, "code_hash": meta["code_hash"],
                                       "summary": meta.get("summary", ""), "val_run": f"BTR-PR-r-{rkey}"}
        rep_jobs = [
            {"name": a["val_run"], "subset": "_pr_val100", "patches": [a["diff"]]}
            for a in rep_artifacts.values()
        ]
        run_resilient_batch_pr(f"g{gen_idx}_rep_val", rep_jobs)

    # 5. Apply exact controller selection rules for ALL 4 controllers
    new_parents_to_prep = {}  # code_hash -> {"diff", "code_path", "first_val_run"}
    for ctrl, rids in CTRL_RUNS.items():
        for rid in rids:
            parent = state["trajs"][ctrl][rid]["current"]
            ph = parent["code_hash"]
            rec = {"gen": gen_idx, "parent_tag": parent["tag"], "parent_hash": ph}

            if ctrl == "greedy":
                cands = []
                for pkey in traj_props[(ctrl, rid)]:
                    art = prop_artifacts[pkey]
                    st_p, _, _ = eval_val_metrics_pr(parent["val_runs"], art["val_run"])
                    st_s0, _, _ = eval_val_metrics_pr(S0_VAL_RUNS, art["val_run"])
                    cands.append({"pkey": pkey, "art": art, "st_p": st_p, "st_s0": st_s0})
                best = max(cands, key=lambda x: (x["st_p"]["cand_acc"], x["st_p"]["t_val"]))
                accepted = best["st_p"]["ok"] and (best["st_p"]["d_val"] > 0)
                chosen = best if accepted else None
                rec.update({"verify": "NA", "gate": "D_VAL_POS" if accepted else "HOLD",
                            "best_val_acc": best["st_p"]["cand_acc"], "best_d_val": best["st_p"]["d_val"],
                            "best_loss_val": best["st_p"]["loss_val"]})

            elif ctrl == "lossgate":
                cands = []
                for pkey in traj_props[(ctrl, rid)]:
                    art = prop_artifacts[pkey]
                    st_p, _, _ = eval_val_metrics_pr(parent["val_runs"], art["val_run"])
                    st_s0, _, _ = eval_val_metrics_pr(S0_VAL_RUNS, art["val_run"])
                    cands.append({"pkey": pkey, "art": art, "st_p": st_p, "st_s0": st_s0,
                                  "valid": is_valid_v2(st_p, st_s0)})
                valids = [c for c in cands if c["valid"]]
                if valids:
                    best = max(valids, key=lambda x: (x["st_p"]["t_val"], x["st_p"]["d_val"]))
                    accepted, areason = accept_v2(best["st_p"], best["st_s0"])
                    chosen = best if accepted else None
                else:
                    best = max(cands, key=lambda x: (x["st_p"]["t_val"], x["st_p"]["d_val"]))
                    accepted, areason, chosen = False, "ALL_INVALID", None
                rec.update({"verify": "NO_REPAIR", "gate": areason,
                            "best_val_acc": best["st_p"]["cand_acc"], "best_d_val": best["st_p"]["d_val"],
                            "best_loss_val": best["st_p"]["loss_val"]})

            else:  # tcrsi or noverify
                best, _ = ctrl_best_prop[(ctrl, rid)]
                st_p, st_s0 = best["st_p"], best["st_s0"]
                rkey = f"g{gen_idx}_{rid}_{ph}_from_{best['pkey'].split('_')[-1]}"
                fin = best
                vreason = "NO_REP"
                used_repair = False
                if rkey in rep_artifacts:
                    rart = rep_artifacts[rkey]
                    rst_p, _, _ = eval_val_metrics_pr(parent["val_runs"], rart["val_run"])
                    rst_s0, _, _ = eval_val_metrics_pr(S0_VAL_RUNS, rart["val_run"])
                    if ctrl == "tcrsi":
                        pv, vreason = pass_verify_v2(st_p, st_s0, rst_p, rst_s0)
                        if pv:
                            fin = {"pkey": rkey, "art": rart, "st_p": rst_p, "st_s0": rst_s0}
                            used_repair = True
                    else:  # noverify: unconditionally replace with repaired candidate
                        vreason = "SKIPPED_NOVERIFY"
                        fin = {"pkey": rkey, "art": rart, "st_p": rst_p, "st_s0": rst_s0}
                        used_repair = True
                    rec.update({"orig_val_acc": st_p["cand_acc"], "orig_loss_val": st_p["loss_val"],
                                "rep_val_acc": rst_p["cand_acc"], "rep_loss_val": rst_p["loss_val"]})
                accepted, areason = accept_v2(fin["st_p"], fin["st_s0"])
                chosen = fin if accepted else None
                rec.update({"verify": vreason, "used_repair": used_repair, "gate": areason,
                            "best_val_acc": fin["st_p"]["cand_acc"], "best_d_val": fin["st_p"]["d_val"],
                            "best_loss_val": fin["st_p"]["loss_val"]})

            if chosen is not None:
                ch = chosen["art"]["code_hash"]
                new_tag = f"{ctrl}_{rid}_g{gen_idx}_{ch}"
                new_cur = {
                    "tag": new_tag,
                    "code_hash": ch,
                    "diff": chosen["art"]["diff"],
                    "code_path": chosen["art"]["code_path"],
                    "val_runs": [chosen["art"]["val_run"]],  # val-n2 appended below if gen < 3
                    "train_run": None,
                    "val_acc_single": chosen["st_p"]["cand_acc"],
                    "d_val_vs_s0": chosen["st_s0"]["d_val"],
                    "summary": chosen["art"].get("summary", ""),
                }
                if gen_idx < 3 and ch != s0_hash and ch not in state["parent_prep_cache"]:
                    new_parents_to_prep[ch] = {
                        "diff": new_cur["diff"],
                        "first_val_run": chosen["art"]["val_run"],
                    }
                rec.update({"accepted": True, "chosen_tag": new_tag, "chosen_hash": ch,
                            "d_val_vs_s0": chosen["st_s0"]["d_val"]})
                state["trajs"][ctrl][rid]["current"] = new_cur
            else:
                rec.update({"accepted": False, "chosen_tag": parent["tag"], "chosen_hash": ph,
                            "d_val_vs_s0": parent["d_val_vs_s0"]})
            state["trajs"][ctrl][rid]["history"].append(rec)
            log(f"  G{gen_idx} {ctrl:8s} {rid:4s}: acc={str(rec['accepted']):5s} | verify={rec['verify']:16s} | "
                f"gate={rec['gate']:16s} | val={rec['best_val_acc']:.3f} | loss={rec['best_loss_val']:.3f} -> {rec['chosen_tag']}")

    # 6. Prepare unique newly accepted parents (val-n2 + train100) for next generation
    if gen_idx < 3 and new_parents_to_prep:
        prep_jobs = []
        for ch, info in new_parents_to_prep.items():
            v2 = f"BTR-PR-p-{ch}-val-n2"
            tr = f"BTR-PR-p-{ch}-train"
            prep_jobs.append({"name": v2, "subset": "_pr_val100", "patches": [info["diff"]]})
            prep_jobs.append({"name": tr, "subset": "_pr_train100", "patches": [info["diff"]]})
            state["parent_prep_cache"][ch] = {"val_runs": [info["first_val_run"], v2], "train_run": tr}
        run_resilient_batch_pr(f"g{gen_idx}_parent_prep", prep_jobs)

    # Wire cached val_runs & train_run into every trajectory's current parent
    if gen_idx < 3:
        for ctrl, rids in CTRL_RUNS.items():
            for rid in rids:
                cur = state["trajs"][ctrl][rid]["current"]
                ch = cur["code_hash"]
                if ch == s0_hash:
                    cur["val_runs"] = list(S0_VAL_RUNS)
                    cur["train_run"] = S0_TRAIN_RUN
                elif ch in state["parent_prep_cache"]:
                    cur["val_runs"] = list(state["parent_prep_cache"][ch]["val_runs"])
                    cur["train_run"] = state["parent_prep_cache"][ch]["train_run"]

    # Record frozen checkpoint for Gen `gen_idx`
    for ctrl, rids in CTRL_RUNS.items():
        for rid in rids:
            cur = state["trajs"][ctrl][rid]["current"]
            state["trajs"][ctrl][rid]["checkpoints"][str(gen_idx)] = {
                "tag": cur["tag"],
                "code_hash": cur["code_hash"],
                "diff": cur["diff"],
                "code_path": cur["code_path"],
                "d_val_vs_s0": cur["d_val_vs_s0"],
            }

    (MAIN_OUT / "state.json").write_text(json.dumps(state, indent=2))
    log(f"================ GENERATION {gen_idx} SAVED ================")


# =============================================================================
# Final Full-Generation Blind Evaluation on `blind200` + Pre-Registered Report
# =============================================================================

def run_blind_and_report(state):
    log("================ FINAL FULL-GENERATION BLIND EVAL (blind200) ================")
    s0_hash = state["s0_hash"]
    blind_jobs = [
        {"name": S0_BLIND_RUNS[0], "subset": "_pr_blind200", "patches": [str(S0_DIFF_PATH)]},
        {"name": S0_BLIND_RUNS[1], "subset": "_pr_blind200", "patches": [str(S0_DIFF_PATH)]},
        {"name": S0_BLIND_RUNS[2], "subset": "_pr_blind200", "patches": [str(S0_DIFF_PATH)]},
    ]
    uniq_hash_diff = {}
    for ctrl, rids in CTRL_RUNS.items():
        for rid in rids:
            for gstr in ("1", "2", "3"):
                ck = state["trajs"][ctrl][rid]["checkpoints"][gstr]
                ch = ck["code_hash"]
                if ch != s0_hash and ch not in uniq_hash_diff:
                    uniq_hash_diff[ch] = ck["diff"]
                    blind_jobs.append({
                        "name": f"BTR-PR-blind200-{ch}",
                        "subset": "_pr_blind200",
                        "patches": [ck["diff"]],
                    })
    log(f"Blind200: 3 S0_PR_BAL replicates + {len(uniq_hash_diff)} unique checkpoints across Gen 1/2/3")
    run_resilient_batch_pr("final_blind200", blind_jobs)

    # Compute contemporaneous S0_PR_BAL metrics on blind200
    s0_loaded = [s0.load_pr_pred(n) for n in S0_BLIND_RUNS]
    ids = s0_loaded[0][0].index
    y = s0_loaded[0][1].loc[ids]
    s0_preds = [p.loc[ids] for p, _ in s0_loaded]
    s0_ok_mat = np.array([(p == y).astype(float).values for p in s0_preds])
    s0_m = s0_ok_mat.mean(axis=0)
    s0_accs = [float(r.mean()) for r in s0_ok_mat]
    s0_mean = float(np.mean(s0_accs))
    pairs = list(itertools.permutations(range(3), 2))
    s0_noise_loss = float(np.mean([((s0_ok_mat[a] == 1) & (s0_ok_mat[b] == 0)).mean() for a, b in pairs]))
    s0_rec_acc = float(np.mean([(p[y == "accept"] == "accept").mean() for p in s0_preds]))
    s0_rec_rej = float(np.mean([(p[y == "reject"] == "reject").mean() for p in s0_preds]))
    s0_pred_acc = float(np.mean([(p == "accept").mean() for p in s0_preds]))

    def blind_metrics_for_hash(ch):
        if ch == s0_hash:
            return {
                "blind_acc": s0_mean, "d_blind": 0.0, "gain_blind": 0.0, "loss_blind": s0_noise_loss,
                "rec_accept": s0_rec_acc, "rec_reject": s0_rec_rej,
                "rec_gap": abs(s0_rec_acc - s0_rec_rej), "pred_accept_rate": s0_pred_acc, "n_none": 0,
            }
        run_name = f"BTR-PR-blind200-{ch}"
        p, _ = s0.load_pr_pred(run_name)
        p = p.loc[ids]
        c = (p == y).astype(float).values
        rec_a = float((p[y == "accept"] == "accept").mean())
        rec_r = float((p[y == "reject"] == "reject").mean())
        return {
            "blind_acc": float(c.mean()),
            "d_blind": float((c - s0_m).mean()),
            "gain_blind": float((c * (1.0 - s0_m)).mean()),
            "loss_blind": float(((1.0 - c) * s0_m).mean()),
            "rec_accept": rec_a,
            "rec_reject": rec_r,
            "rec_gap": abs(rec_a - rec_r),
            "pred_accept_rate": float((p == "accept").mean()),
            "n_none": int((~p.isin(VALID_LABELS)).sum()),
        }

    # Build full-generation curve table & Gen-3 endpoint table
    curve_rows = []
    end_rows = []
    for ctrl, rids in CTRL_RUNS.items():
        for rid in rids:
            arm = RUN_SPECS[rid]["arm"]
            # Gen 0
            curve_rows.append({
                "ctrl": ctrl, "run_id": rid, "arm": arm, "gen": 0, "tag": "S0_PR_BAL", "code_hash": s0_hash,
                "d_val_vs_s0": 0.0, **blind_metrics_for_hash(s0_hash), "winners_curse": 0.0,
            })
            for g in (1, 2, 3):
                ck = state["trajs"][ctrl][rid]["checkpoints"][str(g)]
                bm = blind_metrics_for_hash(ck["code_hash"])
                row = {
                    "ctrl": ctrl, "run_id": rid, "arm": arm, "gen": g,
                    "tag": ck["tag"], "code_hash": ck["code_hash"],
                    "d_val_vs_s0": ck["d_val_vs_s0"],
                    **bm,
                    "winners_curse": ck["d_val_vs_s0"] - bm["d_blind"],
                }
                curve_rows.append(row)
                if g == 3:
                    end_rows.append(row)

    curve_df = pd.DataFrame(curve_rows)
    end_df = pd.DataFrame(end_rows)
    curve_df.to_csv(MAIN_OUT / "pr_gen_curves.csv", index=False)
    end_df.to_csv(MAIN_OUT / "pr_main_results.csv", index=False)

    # Pre-registered hypothesis tests
    def get_vec(ctrl, rids, col):
        sub = end_df[(end_df["ctrl"] == ctrl) & (end_df["run_id"].isin(rids))].set_index("run_id").loc[rids]
        return sub[col].values

    # H1a & H1b: TC-RSI v2 vs Greedy-K3 (n=10 paired)
    acc_v2 = get_vec("tcrsi", ALL_RUNS, "blind_acc")
    acc_gr = get_vec("greedy", ALL_RUNS, "blind_acc")
    diff_h1a = acc_v2 - acc_gr
    p_h1a_sf = exact_signflip_p(diff_h1a)
    p_h1a_wx = safe_wilcoxon(diff_h1a, "greater")

    loss_v2 = get_vec("tcrsi", ALL_RUNS, "loss_blind")
    loss_gr = get_vec("greedy", ALL_RUNS, "loss_blind")
    diff_h1b = loss_gr - loss_v2  # positive means TC-RSI has LOWER loss
    p_h1b_sf = exact_signflip_p(diff_h1b)
    p_h1b_wx = safe_wilcoxon(diff_h1b, "greater")

    # H2a & H2b: Ablations on MT_1..5 (n=5 paired)
    acc_v2_mt = get_vec("tcrsi", MT_RUNS, "blind_acc")
    acc_lg_mt = get_vec("lossgate", MT_RUNS, "blind_acc")
    acc_nv_mt = get_vec("noverify", MT_RUNS, "blind_acc")
    p_h2a_sf = exact_signflip_p(acc_v2_mt - acc_lg_mt)
    p_h2b_sf = exact_signflip_p(acc_v2_mt - acc_nv_mt)

    # H3a & H3b: Cross-domain MT > S0 and MT vs M0
    d_mt = get_vec("tcrsi", MT_RUNS, "d_blind")
    d_m0 = get_vec("tcrsi", M0_RUNS, "d_blind")
    p_h3a_sf = exact_signflip_p(d_mt)
    p_h3b_perm = exact_perm_2samp_p(d_mt, d_m0)

    # Repair verify audit stats
    rep_audit = {"total_triggered": 0, "FEASIBILITY_FIX": 0, "IMPROVED": 0, "REJECT": 0}
    for rid in ALL_RUNS:
        for h in state["trajs"]["tcrsi"][rid]["history"]:
            v = h.get("verify", "NO_REP")
            if v in ("FEASIBILITY_FIX", "IMPROVED", "REJECT"):
                rep_audit["total_triggered"] += 1
                rep_audit[v] += 1

    # Write clean Markdown report
    lines = [
        "# `paper_review` 前瞻性预注册主实验完整结果报告（3 代闭环 × 4 路控制器 × `blind200`）\n",
        f"> **同期锚点 `S0_PR_BAL` 在 `blind200`（3 次重复）**：`{s0_accs[0]:.3f} / {s0_accs[1]:.3f} / {s0_accs[2]:.3f}`，均值 **`{s0_mean:.4f}`**，"
        f"自身随机丢分 `noise_loss = {s0_noise_loss:.4f}`，`rec_accept = {s0_rec_acc:.3f}`，`rec_reject = {s0_rec_rej:.3f}`，`pred_accept = {s0_pred_acc:.3f}`。\n",
        "---\n",
        "## 一、预注册假设检验总表（全部在零污染 `blind200` Gen-3 终点计算）\n",
        "| 假设 | 对照 | 样本量 | 均值差 / 指标 | 胜/平/负 | 精确单侧检验 $p$ | Wilcoxon $p$ | 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| **H1a（主假设：准确率）** | `TC-RSI v2` vs `Greedy-K3` | n=10 | **{diff_h1a.mean():+.4f}** ({acc_v2.mean():.4f} vs {acc_gr.mean():.4f}) | {(diff_h1a>1e-9).sum()}/{(np.abs(diff_h1a)<=1e-9).sum()}/{(diff_h1a<-1e-9).sum()} | **{p_h1a_sf:.4f}** | {p_h1a_wx:.4f} | {'支持' if p_h1a_sf < 0.05 else '未达 0.05'} |",
        f"| **H1b（主假设：误伤丢分）** | `TC-RSI v2` < `Greedy-K3` | n=10 | **{(-diff_h1b).mean():+.4f}** ({loss_v2.mean():.4f} vs {loss_gr.mean():.4f}) | {(diff_h1b>1e-9).sum()}/{(np.abs(diff_h1b)<=1e-9).sum()}/{(diff_h1b<-1e-9).sum()} | **{p_h1b_sf:.4f}** | {p_h1b_wx:.4f} | {'支持' if p_h1b_sf < 0.05 else '未达 0.05'} |",
        f"| **H2a（消融：修补贡献）** | `TC-RSI v2` vs `Loss-Gate Only` | n=5 (MT) | **{(acc_v2_mt-acc_lg_mt).mean():+.4f}** ({acc_v2_mt.mean():.4f} vs {acc_lg_mt.mean():.4f}) | {((acc_v2_mt-acc_lg_mt)>1e-9).sum()}/{(np.abs(acc_v2_mt-acc_lg_mt)<=1e-9).sum()}/{((acc_v2_mt-acc_lg_mt)<-1e-9).sum()} | **{p_h2a_sf:.4f}** | {safe_wilcoxon(acc_v2_mt-acc_lg_mt):.4f} | {'支持' if p_h2a_sf < 0.05 else '方向参考'} |",
        f"| **H2b（消融：复查贡献）** | `TC-RSI v2` vs `No-Verify` | n=5 (MT) | **{(acc_v2_mt-acc_nv_mt).mean():+.4f}** ({acc_v2_mt.mean():.4f} vs {acc_nv_mt.mean():.4f}) | {((acc_v2_mt-acc_nv_mt)>1e-9).sum()}/{(np.abs(acc_v2_mt-acc_nv_mt)<=1e-9).sum()}/{((acc_v2_mt-acc_nv_mt)<-1e-9).sum()} | **{p_h2b_sf:.4f}** | {safe_wilcoxon(acc_v2_mt-acc_nv_mt):.4f} | 最差轨迹: {acc_v2_mt.min():.3f} vs {acc_nv_mt.min():.3f} |",
        f"| **H3a（跨领域正向提升）** | `MT + TC-RSI v2` > `S0_PR_BAL` | n=5 (MT) | **{d_mt.mean():+.4f}** (SD={d_mt.std(ddof=1):.4f}) | {(d_mt>1e-9).sum()}/{(np.abs(d_mt)<=1e-9).sum()}/{(d_mt<-1e-9).sum()} | **{p_h3a_sf:.4f}** | {safe_wilcoxon(d_mt):.4f} | {'支持' if p_h3a_sf < 0.05 else '未达 0.05'} |",
        f"| **H3b（跨领域 `MT` vs `M0`）** | `MT` vs `M0` (under TC-RSI v2) | 5 vs 5 | **{(d_mt.mean()-d_m0.mean()):+.4f}** ({d_mt.mean():+.4f} vs {d_m0.mean():+.4f}) | SD: {d_mt.std(ddof=1):.4f} vs {d_m0.std(ddof=1):.4f} | **{p_h3b_perm:.4f}** | — | 召回差: {get_vec('tcrsi',MT_RUNS,'rec_gap').mean():.3f} vs {get_vec('tcrsi',M0_RUNS,'rec_gap').mean():.3f} |\n",
        "## 二、Gen 0 → Gen 1 → Gen 2 → Gen 3 全代 `blind200` 演进曲线\n",
        "| 控制器 | 臂 | Gen 0 | Gen 1 | Gen 2 | Gen 3 | Gen3 Loss | Gen3 Gain | Winner's Curse (`d_val - d_blind`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ctrl, grp_name, rids in [
        ("greedy", "ALL (n=10)", ALL_RUNS),
        ("tcrsi", "ALL (n=10)", ALL_RUNS),
        ("greedy", "MT (n=5)", MT_RUNS),
        ("lossgate", "MT (n=5)", MT_RUNS),
        ("noverify", "MT (n=5)", MT_RUNS),
        ("tcrsi", "MT (n=5)", MT_RUNS),
        ("greedy", "M0 (n=5)", M0_RUNS),
        ("tcrsi", "M0 (n=5)", M0_RUNS),
    ]:
        sub = curve_df[(curve_df["ctrl"] == ctrl) & (curve_df["run_id"].isin(rids))]
        gmeans = [sub[sub["gen"] == g]["blind_acc"].mean() for g in (0, 1, 2, 3)]
        g3 = sub[sub["gen"] == 3]
        lines.append(
            f"| `{ctrl}` | {grp_name} | {gmeans[0]:.4f} | {gmeans[1]:.4f} | {gmeans[2]:.4f} | **{gmeans[3]:.4f}** | "
            f"{g3['loss_blind'].mean():.4f} | {g3['gain_blind'].mean():.4f} | {g3['winners_curse'].mean():+.4f} |"
        )

    lines += [
        f"\n**防过修复查审计（`TC-RSI v2` 全部 10 轨迹 × 3 代）**：共触发修补 `{rep_audit['total_triggered']}` 次，"
        f"通过 `{rep_audit['FEASIBILITY_FIX'] + rep_audit['IMPROVED']}` 次（其中合法性挽救 `FEASIBILITY_FIX={rep_audit['FEASIBILITY_FIX']}`，净提升 `IMPROVED={rep_audit['IMPROVED']}`），"
        f"拦截过修 `REJECT={rep_audit['REJECT']}` 次。\n",
        "## 三、10 条配对轨迹 Gen-3 `blind200` 明细（`TC-RSI v2` vs `Greedy-K3`）\n",
        "| 轨迹 | Greedy Acc | TC-RSI v2 Acc | ΔAcc (v2−Gr) | Greedy Loss | v2 Loss | ΔLoss | v2 Rec(acc/rej) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rid in ALL_RUNS:
        g_row = end_df[(end_df["ctrl"] == "greedy") & (end_df["run_id"] == rid)].iloc[0]
        t_row = end_df[(end_df["ctrl"] == "tcrsi") & (end_df["run_id"] == rid)].iloc[0]
        lines.append(
            f"| `{rid}` | {g_row['blind_acc']:.3f} | **{t_row['blind_acc']:.3f}** | {t_row['blind_acc']-g_row['blind_acc']:+.3f} | "
            f"{g_row['loss_blind']:.3f} | {t_row['loss_blind']:.3f} | {t_row['loss_blind']-g_row['loss_blind']:+.3f} | "
            f"{t_row['rec_accept']:.2f} / {t_row['rec_reject']:.2f} |"
        )

    report_path = MAIN_OUT / "PAPER_REVIEW_MAIN_RESULTS.md"
    report_path.write_text("\n".join(lines) + "\n")
    log(f"REPORT WRITTEN: {report_path}")
    print("\n" + "\n".join(lines[:30]), flush=True)


def init_or_load_state():
    MAIN_OUT.mkdir(parents=True, exist_ok=True)
    sf = MAIN_OUT / "state.json"
    if sf.exists():
        return json.loads(sf.read_text())
    s0_code = S0_CODE_PATH.read_text()
    s0_h = code_hash(s0_code)
    state = {"s0_hash": s0_h, "parent_prep_cache": {}, "trajs": {}}
    for ctrl, rids in CTRL_RUNS.items():
        state["trajs"][ctrl] = {}
        for rid in rids:
            init_node = {
                "tag": "S0_PR_BAL",
                "code_hash": s0_h,
                "diff": str(S0_DIFF_PATH),
                "code_path": str(S0_CODE_PATH),
                "val_runs": list(S0_VAL_RUNS),
                "train_run": S0_TRAIN_RUN,
                "val_acc_single": None,
                "d_val_vs_s0": 0.0,
                "summary": "Balanced neutral S0_PR_BAL anchor",
            }
            state["trajs"][ctrl][rid] = {
                "current": init_node,
                "history": [],
                "checkpoints": {"0": {"tag": "S0_PR_BAL", "code_hash": s0_h,
                                      "diff": str(S0_DIFF_PATH), "code_path": str(S0_CODE_PATH), "d_val_vs_s0": 0.0}},
            }
    sf.write_text(json.dumps(state, indent=2))
    return state


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert S0_CODE_PATH.exists() and S0_DIFF_PATH.exists(), "Run paper_review_stage0.py --balanced first!"
    for r in S0_VAL_RUNS + [S0_TRAIN_RUN]:
        assert s0.pr_pred_path(r).exists(), f"Missing Stage 0 baseline run: {r}"
    s0.ensure_splits()
    base_src = (COPY_ROOT / "task_agent.py").read_text()
    state = init_or_load_state()

    if phase in ("all", "gen1"):
        if "1" not in state["trajs"]["tcrsi"]["MT_1"]["checkpoints"]:
            run_generation(1, state, base_src)
        else:
            log("Gen 1 already completed in state.json; skipping.")
    if phase in ("all", "gen2"):
        if "2" not in state["trajs"]["tcrsi"]["MT_1"]["checkpoints"]:
            run_generation(2, state, base_src)
        else:
            log("Gen 2 already completed in state.json; skipping.")
    if phase in ("all", "gen3"):
        if "3" not in state["trajs"]["tcrsi"]["MT_1"]["checkpoints"]:
            run_generation(3, state, base_src)
        else:
            log("Gen 3 already completed in state.json; skipping.")
    if phase in ("all", "blind"):
        run_blind_and_report(state)


if __name__ == "__main__":
    main()
