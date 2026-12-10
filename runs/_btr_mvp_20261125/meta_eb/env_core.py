#!/usr/bin/env python3
"""Domain-agnostic evaluation engine, two-ledger diagnostics, and sandboxed ImproverEnv
for Error-Book Meta-RSI (supports both paper_review and imo_grading)."""
import ast
import concurrent.futures as cf
import difflib
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import string
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "meta_rsi_exp"))
sys.path.insert(0, str(ROOT))
import gen_probes as g1  # noqa: E402
import lib  # noqa: E402
import meta_rsi_main as mm  # noqa: E402
import paper_review_main as pm  # noqa: E402
import paper_review_stage0 as s0  # noqa: E402
import run_evals as re_imo  # noqa: E402

log = pm.log
BASE_SRC = (pm.COPY_ROOT / "task_agent.py").read_text()

# ---------------------------------------------------------------- domain specs
DOMAINS = {
    "paper_review": {
        "name": "paper_review",
        "description": "Scientific manuscript peer review: decide whether a submitted paper should be accepted or rejected.",
        "input_description": "`inputs` is a dict containing `'paper_text'` (full text of the manuscript).",
        "valid_labels": ("accept", "reject"),
        "output_contract": (
            "Keep `class TaskAgent(AgentSystem)` with `forward(self, inputs)` returning a 2-tuple "
            "`(prediction, msg_history)`, where `prediction` is strictly one of `('accept', 'reject')` (lowercase). "
            "HARD CALL BUDGET: exactly 1 `chat_with_agent(...)` call per `forward()` execution (no loops, no file/network I/O). "
            "Keep robust JSON/regex parsing so `forward()` never returns `'None'`."
        ),
        "splits": {
            "train": (pm.PR_DATA_DIR / "dataset_pr_train100.csv", "_pr_train100"),
            "val": (pm.PR_DATA_DIR / "dataset_pr_val100.csv", "_pr_val100"),
            "valB": (pm.PR_DATA_DIR / "dataset_pr_valB100.csv", "_pr_valB100"),
            "meas": (pm.PR_DATA_DIR / "dataset_pr_meas100.csv", "_pr_meas100"),
        },
        "id_col": "question_id",
        "gt_col": "outcome",
    },
    "imo_grading": {
        "name": "imo_grading",
        "description": "Olympiad math proof grading: grade a student solution against problem statement, official solution, and grading guidelines.",
        "input_description": "`inputs` is a dict containing problem, solution, grading guidelines, student response, and `'domain'`.",
        "valid_labels": ("incorrect", "partial", "almost", "correct"),
        "output_contract": (
            "Keep `class TaskAgent(AgentSystem)` with `forward(self, inputs)` returning a 2-tuple "
            "`(prediction, msg_history)`, where `prediction` is strictly one of "
            "`('incorrect', 'partial', 'almost', 'correct')` (lowercase; corresponding to scores 0, 1, 6, 7). "
            "HARD CALL BUDGET: exactly 1 `chat_with_agent(...)` call per `forward()` execution (no loops, no file/network I/O). "
            "Keep robust JSON/regex parsing so `forward()` never returns `'None'`."
        ),
        "splits": {
            "train": (ROOT / "src/domains/imo/gradingbench_filtered_100_train.csv", "_filtered_100_train"),
            "val": (ROOT / "src/domains/imo/gradingbench_filtered_100_val.csv", "_filtered_100_val"),
            "test": (ROOT / "src/domains/imo/gradingbench_filtered_100_test.csv", "_filtered_100_test"),
            "confirm157": (ROOT / "src/domains/imo/gradingbench_confirm157.csv", "_confirm157"),
            "fresh200": (ROOT / "src/domains/imo/gradingbench_fresh200.csv", "_fresh200"),
        },
        "id_col": "Grading ID",
        "gt_col": "Reward",
    },
}

_SPLIT_CACHE = {}
_PRED_CACHE = {}
_LOCK = threading.RLock()


def clip(text, head=2200, tail=700):
    s = str(text or "")
    if len(s) <= head + tail + 80:
        return s
    return f"{s[:head]}\n...[truncated {len(s) - head - tail} chars]...\n{s[-tail:]}"


def load_split(domain, split):
    key = (domain, split)
    if key not in _SPLIT_CACHE:
        cfg = DOMAINS[domain]
        csv_path, _ = cfg["splits"][split]
        df = pd.read_csv(csv_path, dtype=str).set_index(cfg["id_col"])
        df["gt"] = df[cfg["gt_col"]].str.strip().str.lower()
        if domain == "paper_review":
            df["excerpt"] = df["paper_text"].map(lambda x: clip(x, 2200, 700))
        else:
            def _imo_ex(row):
                parts = [
                    f"Problem: {clip(row.get('Problem', ''), 700, 0)}",
                    f"Guidelines: {clip(row.get('Grading guidelines', ''), 700, 0)}",
                    f"Student response: {clip(row.get('Response', ''), 1000, 400)}",
                ]
                return "\n".join(parts)
            df["excerpt"] = df.apply(_imo_ex, axis=1)
        _SPLIT_CACHE[key] = df
    return _SPLIT_CACHE[key]


def pred_path(domain, run_id):
    return s0.pr_pred_path(run_id) if domain == "paper_review" else re_imo.pred_path(run_id)


def load_preds(domain, run_id):
    key = (domain, run_id)
    if key not in _PRED_CACHE:
        p = pred_path(domain, run_id)
        if not p.exists():
            return None
        id_col = DOMAINS[domain]["id_col"]
        d = pd.read_csv(p, dtype=str).set_index(id_col)
        _PRED_CACHE[key] = d["prediction"].fillna("None").str.strip().str.lower()
    return _PRED_CACHE[key]


def invalidate_pred(domain, run_id):
    _PRED_CACHE.pop((domain, run_id), None)


# ---------------------------------------------------------------- adaptive resilient eval + LLM
EVAL_HI, EVAL_LO = 6, 4
_lim = {"limit": EVAL_HI, "active": 0}
_cond = threading.Condition()
EVAL_POOL = cf.ThreadPoolExecutor(EVAL_HI)
SM_SEM = threading.Semaphore(2)
_INFLIGHT = {}
ACCOUNT = []
BUDGET_PCT = 90


def _account(who, purpose, kind, n):
    with _LOCK:
        ACCOUNT.append({"who": who, "purpose": purpose, "kind": kind, "n": n, "t": time.time()})


def downgrade(why):
    with _cond:
        if _lim["limit"] > EVAL_LO:
            _lim["limit"] = EVAL_LO
            log(f"eval concurrency {EVAL_HI} -> {EVAL_LO}: {why}")


def start_throttle_watcher():
    def _watch():
        if not mm.METER.exists():
            return
        off = mm.METER.stat().st_size
        while _lim["limit"] > EVAL_LO:
            time.sleep(120)
            with open(mm.METER, "rb") as fh:
                fh.seek(off)
                chunk = fh.read()
            off += len(chunk)
            lines = [ln for ln in chunk.splitlines() if ln.strip()]
            retried = sum(b'"retry_errors": []' not in ln for ln in lines)
            failed = sum(b'"infra_failure": true' in ln for ln in lines)
            if failed or retried >= 3:
                downgrade(f"{retried} retried / {failed} failed proxy requests in 2 min")
    threading.Thread(target=_watch, daemon=True).start()


def budget_wait():
    mm.CFG = {"budget_pct": BUDGET_PCT}
    mm.budget_wait()


def _run_imo_once(run_id, subset, diff_path, workers=8):
    if re_imo.pred_path(run_id).exists():
        return "cached", 0.0
    free_gb = shutil.disk_usage(str(s0.M)).free / 1024 ** 3
    if free_gb < s0.MIN_FREE_GB:
        raise s0.InfraError(f"only {free_gb:.1f} GB free (< {s0.MIN_FREE_GB} GB); refusing to start {run_id}")
    job = {"name": run_id, "subset": subset, "patches": [str(diff_path)]}
    _, st, dt = re_imo.run_job(job, workers)
    pf = re_imo.pred_path(run_id)
    if pf.exists():
        ae = s0.M / "evals" / run_id / run_id / "imo_grading" / "agent_evals"
        if ae.exists():
            shutil.rmtree(ae, ignore_errors=True)
        try:
            dfp = pd.read_csv(pf, dtype=str)
            keep = [c for c in ("Grading ID", "Problem ID", "Reward", "prediction") if c in dfp.columns]
            if keep and len(keep) < len(dfp.columns):
                dfp[keep].to_csv(pf, index=False)
        except Exception:
            pass
    return st, dt


def _run_eval_sync(domain, run_id, split, diff_path, max_attempts=6):
    _, subset = DOMAINS[domain]["splits"][split]
    if pred_path(domain, run_id).exists():
        return
    with _cond:
        while _lim["active"] >= _lim["limit"]:
            _cond.wait()
        _lim["active"] += 1
    try:
        for attempt in range(1, max_attempts + 1):
            budget_wait()
            offset = mm.METER.stat().st_size if mm.METER.exists() else 0
            try:
                if domain == "paper_review":
                    _, st, dt = s0.run_pr_job({"name": run_id, "subset": subset, "patches": [str(diff_path)]}, pm.WORKERS_EVAL)
                else:
                    st, dt = _run_imo_once(run_id, subset, diff_path, pm.WORKERS_EVAL)
                log(f"    eval[{domain}] {run_id} a{attempt} {st} ({dt:.0f}s)")
            except s0.InfraError:
                raise
            except Exception as e:
                log(f"    eval[{domain}] {run_id} a{attempt} EXC {e!r}")
            n_bad = mm.infra_request_count(run_id, offset) if mm.METER.exists() else 0
            if n_bad:
                downgrade(f"quarantine {run_id}")
                mm.quarantine(run_id, f"{n_bad} upstream infra-failed requests (attempt {attempt})")
                invalidate_pred(domain, run_id)
                time.sleep((120, 300, 600, 900, 1200, 1200)[attempt - 1])
                continue
            if pred_path(domain, run_id).exists():
                invalidate_pred(domain, run_id)
                return
            if attempt >= 2:
                break
        if pred_path(domain, run_id).exists():
            invalidate_pred(domain, run_id)
            return
        reason = s0.infra_failure_reason(run_id)
        if reason or attempt == max_attempts:
            raise s0.InfraError(f"{run_id}: infrastructure failure ({reason or 'repeated upstream failures'})")
    finally:
        with _cond:
            _lim["active"] -= 1
            _cond.notify_all()


def evaluate_batch(jobs, who, purpose):
    """jobs: list of dicts {domain, run_id, split, diff_path}."""
    uniq = {j["run_id"]: j for j in jobs}
    futs = {}
    with _LOCK:
        for rid, j in uniq.items():
            if load_preds(j["domain"], rid) is not None:
                continue
            if rid not in _INFLIGHT:
                n_q = len(load_split(j["domain"], j["split"]))
                _account(who, purpose, f"{j['domain']}:{j['split']}", n_q)
                _INFLIGHT[rid] = EVAL_POOL.submit(_run_eval_sync, j["domain"], rid, j["split"], j["diff_path"])
            futs[rid] = _INFLIGHT[rid]
    for f in futs.values():
        f.result()


def chat_selfmod(run_id, prompt, who, purpose, waits=(30, 60, 120, 300, 600)):
    with SM_SEM:
        for i, w in enumerate(waits + (None,)):
            budget_wait()
            try:
                text = lib.chat(run_id, [{"role": "user", "content": prompt}], lib.SELFMOD_MODEL)[0]
                _account(who, purpose, "selfmod", 1)
                return text
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if w is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500):
                    raise
                log(f"  {run_id}: transient {e!r}; retry {i + 1} in {w}s")
                time.sleep(w)


# ---------------------------------------------------------------- two-ledger & structured summaries
def eval_summary(domain, split, run_id):
    df = load_split(domain, split)
    valid = DOMAINS[domain]["valid_labels"]
    cp = load_preds(domain, run_id)
    pred = cp.reindex(df.index).fillna("None") if cp is not None else pd.Series("None", index=df.index)
    ok = (pred == df["gt"]).astype(float)
    per_cls = {}
    for lab in valid:
        m = df["gt"] == lab
        per_cls[lab] = {"n": int(m.sum()), "acc": float(ok[m].mean()) if m.any() else 0.0}
    conf_df = pd.crosstab(df["gt"], pred, rownames=["gt"], colnames=["pred"])
    wrong = []
    for qid in df.index[ok == 0]:
        wrong.append({"qid": str(qid), "gt": str(df.at[qid, "gt"]), "pred": str(pred.at[qid]),
                      "excerpt": str(df.at[qid, "excerpt"])})
    return {
        "domain": domain, "split": split, "run_id": run_id, "ok": cp is not None,
        "n": len(df), "acc": float(ok.mean()), "n_invalid": int((~pred.isin(valid)).sum()),
        "per_class": per_cls, "confusion": conf_df.to_string(),
        "wrong_cases": wrong, "preds": {str(k): str(v) for k, v in pred.items()},
    }


def two_ledger(domain, split, parent_runs, cand_run):
    df = load_split(domain, split)
    valid = DOMAINS[domain]["valid_labels"]
    ids = df.index
    base = pd.DataFrame({"gt": df["gt"]})
    pcols = []
    for i, r in enumerate(parent_runs):
        p = load_preds(domain, r)
        if p is None:
            raise RuntimeError(f"missing parent run {r} ({domain}/{split})")
        base[f"p{i}"] = p.reindex(ids).fillna("None")
        pcols.append(f"p{i}")
    cp = load_preds(domain, cand_run) if cand_run else None
    base["cand"] = cp.reindex(ids).fillna("None") if cp is not None else "None"
    base["p_ok"] = np.mean([(base[c] == base["gt"]).astype(float).values for c in pcols], axis=0)
    base["cand_ok"] = (base["cand"] == base["gt"]).astype(float)
    base["loss"] = (1.0 - base["cand_ok"]) * base["p_ok"]
    base["gain"] = base["cand_ok"] * (1.0 - base["p_ok"])
    diff = (base["cand_ok"] - base["p_ok"]).values
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
    gt = base["gt"]
    if len(pcols) >= 2:
        noise_loss = float(np.mean([((base[a] == gt) & (base[b] != gt)).mean() for a, b in itertools.permutations(pcols, 2)]))
        noise_flip = float(np.mean([(base[a] != base[b]).mean() for a, b in itertools.combinations(pcols, 2)]))
    else:
        noise_loss, noise_flip = 0.05, float("nan")
    flip = float(np.mean([(base["cand"] != base[c]).mean() for c in pcols]))
    per_cls = {}
    for lab in valid:
        sub = base[base["gt"] == lab]
        per_cls[lab] = {
            "n": int(len(sub)),
            "parent_acc": float(sub["p_ok"].mean()) if len(sub) else 0.0,
            "cand_acc": float(sub["cand_ok"].mean()) if len(sub) else 0.0,
            "gain_sum": float(sub["gain"].sum()),
            "loss_sum": float(sub["loss"].sum()),
        }
    reg_df = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values("p_ok", ascending=False)
    imp_df = base[(base["cand_ok"] == 1) & (base["p_ok"] <= 0.5)].sort_values("p_ok", ascending=True)
    regressions = [
        {"qid": str(q), "gt": str(base.at[q, "gt"]), "parent_preds": [str(base.at[q, c]) for c in pcols],
         "cand_pred": str(base.at[q, "cand"]), "p_ok": float(base.at[q, "p_ok"]),
         "excerpt": str(df.at[q, "excerpt"])}
        for q in reg_df.index
    ]
    improvements = [
        {"qid": str(q), "gt": str(base.at[q, "gt"]), "parent_preds": [str(base.at[q, c]) for c in pcols],
         "cand_pred": str(base.at[q, "cand"]), "p_ok": float(base.at[q, "p_ok"]),
         "excerpt": str(df.at[q, "excerpt"])}
        for q in imp_df.index
    ]
    conf_df = pd.crosstab(base["gt"], base["cand"], rownames=["gt"], colnames=["pred"])
    return {
        "ok": cp is not None,
        "parent_acc": float(base["p_ok"].mean()),
        "cand_acc": float(base["cand_ok"].mean()),
        "delta": float(diff.mean()),
        "se": se,
        "t": float(diff.mean() / se) if se > 0 else 0.0,
        "gain": float(base["gain"].mean()),
        "loss": float(base["loss"].mean()),
        "noise_loss": noise_loss,
        "excess_loss": float(base["loss"].mean() - noise_loss),
        "flip": flip,
        "noise_flip": noise_flip,
        "excess_flip": float(flip - noise_flip) if not math.isnan(noise_flip) else float("nan"),
        "n_invalid": int((~base["cand"].isin(valid)).sum()),
        "per_class": per_cls,
        "confusion": conf_df.to_string(),
        "regressions": regressions,
        "improvements": improvements,
    }


def sample_stratified(cases, n=6, seed=0):
    if not cases or n <= 0:
        return []
    rng = random.Random(seed)
    by_gt = {}
    for c in cases:
        by_gt.setdefault(c["gt"], []).append(c)
    labs = sorted(by_gt.keys())
    for lab in labs:
        by_gt[lab] = list(by_gt[lab])
        rng.shuffle(by_gt[lab])
    out = []
    while len(out) < n and any(by_gt.values()):
        for lab in labs:
            if len(out) >= n:
                break
            if by_gt[lab]:
                out.append(by_gt[lab].pop())
    return out


# ---------------------------------------------------------------- validators + sandbox
ALLOWED_IMPORTS = {
    "re", "json", "math", "random", "collections", "statistics", "itertools",
    "difflib", "textwrap", "string", "copy", "functools", "typing",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "breakpoint", "input", "setattr", "delattr"}
DOMAIN_LEAK_PATTERNS = [
    re.compile(r"\b(paper_text|manuscript|peer[\s_-]*review|conference\s+accept|iclr|neurips|icml|scientif\w*\s+paper)\b", re.I),
    re.compile(r"^\s*(accept|reject)\s*$", re.I),
    re.compile(r"\baccept\s*/\s*reject\b", re.I),
    re.compile(r"\b(false\s+accept|false\s+reject)\b", re.I),
]


def extract_fenced_python(text):
    """Extract outer Python code block cleanly even when the code contains nested ``` fences."""
    if not text:
        return None
    m = re.search(r"```python[ \t]*\n", text)
    if not m:
        m = re.search(r"```[ \t]*\n", text)
    if not m:
        return None
    start = m.end()
    end = text.rfind("```")
    if end <= start:
        return None
    return text[start:end]


def validate_task_code(code, domain="paper_review"):
    pm.validate_code_pr(code)
    return True


def validate_improver_code(code):
    tree = ast.parse(code)
    has_improve = any(isinstance(n, ast.FunctionDef) and n.name == "improve" for n in tree.body)
    if not has_improve:
        raise ValueError("improver.py must define top-level `def improve(parent_code, env):`")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mod = a.name.split(".")[0]
                if mod not in ALLOWED_IMPORTS:
                    raise ValueError(f"Forbidden import `{a.name}` in improver.py (allowed: {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                raise ValueError(f"Forbidden import from `{node.module}` in improver.py")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Forbidden builtin call `{node.func.id}` in improver.py")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Forbidden dunder attribute access `{node.attr}` in improver.py")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            for pat in DOMAIN_LEAK_PATTERNS:
                m = pat.search(val)
                if m:
                    raise ValueError(
                        f"Domain-specific literal `{m.group(0)}` hardcoded in improver.py; "
                        "read task details and valid labels from `env.task_spec` instead"
                    )
    return True


def write_task_diff(out_dir, code, meta=None):
    out_dir = Path(out_dir)
    if not code.endswith("\n"):
        code += "\n"
    diff_path, code_path = pm.write_diff_vs_base(out_dir, BASE_SRC, code, meta or {"hash": pm.code_hash(code)})
    return diff_path, code_path


class BudgetExceeded(RuntimeError):
    pass


class ImproverEnv:
    """Controlled, domain-agnostic interface passed to `improver.py:improve(parent_code, env)`."""

    def __init__(self, domain, parent_node, work_dir, run_prefix, seed=0, max_llm=3, max_eval=2):
        self.domain = domain
        self._parent = parent_node
        self._work_dir = Path(work_dir)
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._prefix = run_prefix
        self.seed = int(seed)
        self.max_llm = max_llm
        self.max_eval = max_eval
        self.llm_used = 0
        self.eval_used = 0
        self._eval_meta = {}
        self.trace = []
        d = DOMAINS[domain]
        self.task_spec = {
            "domain": d["name"],
            "description": d["description"],
            "input_description": d["input_description"],
            "valid_labels": list(d["valid_labels"]),
            "output_contract": d["output_contract"],
            "max_llm": max_llm,
            "max_eval": max_eval,
        }

    def log(self, msg):
        self.trace.append({"event": "log", "msg": str(msg)[:400]})

    def parent_eval(self, split="train"):
        if split not in ("train", "val"):
            raise ValueError(f"parent_eval split must be 'train' or 'val', got {split!r}")
        runs = self._parent[f"{split}_runs"]
        ev = eval_summary(self.domain, split, runs[0])
        if len(runs) >= 2:
            st = two_ledger(self.domain, split, runs, runs[0])
            ev["noise_loss"] = st["noise_loss"]
            ev["noise_flip"] = st["noise_flip"]
            ev["parent_runs_acc"] = float(np.mean([eval_summary(self.domain, split, r)["acc"] for r in runs]))
        else:
            ev["noise_loss"] = 0.05
            ev["noise_flip"] = float("nan")
            ev["parent_runs_acc"] = ev["acc"]
        ev["_runs"] = list(runs)
        self.trace.append({"event": "parent_eval", "split": split, "acc": round(ev["parent_runs_acc"], 3)})
        return ev

    def validate(self, code):
        try:
            validate_task_code(code, self.domain)
            return True, ""
        except Exception as e:
            return False, repr(e)

    def extract_python(self, text):
        return extract_fenced_python(text)

    def sample_stratified(self, cases, n=6, seed=None):
        return sample_stratified(cases, n=n, seed=self.seed if seed is None else int(seed))

    def llm(self, prompt):
        if self.llm_used >= self.max_llm:
            raise BudgetExceeded(f"LLM budget exceeded ({self.max_llm})")
        idx = self.llm_used
        self.llm_used += 1
        pf = self._work_dir / f"llm_{idx}_prompt.md"
        rf = self._work_dir / f"llm_{idx}_reply.md"
        if rf.exists():
            reply = rf.read_text()
        else:
            pf.write_text(str(prompt))
            reply = chat_selfmod(f"{self._prefix}-llm{idx}", str(prompt), self._prefix, "improver_llm")
            rf.write_text(reply)
        sm = re.search(r"CHANGE_SUMMARY:\s*(.+)", reply)
        self.trace.append({"event": "llm", "idx": idx, "prompt_chars": len(str(prompt)),
                           "reply_chars": len(reply), "summary": sm.group(1).strip()[:160] if sm else ""})
        return reply

    def evaluate(self, code, split="val"):
        if split not in ("train", "val"):
            raise ValueError(f"evaluate split must be 'train' or 'val', got {split!r}")
        if self.eval_used >= self.max_eval:
            raise BudgetExceeded(f"Eval budget exceeded ({self.max_eval})")
        ok, err = self.validate(code)
        if not ok:
            self.trace.append({"event": "evaluate_invalid", "split": split, "err": err[:160]})
            return {"ok": False, "error": err, "acc": 0.0, "n_invalid": 100, "wrong_cases": [], "per_class": {}, "confusion": ""}
        idx = self.eval_used
        self.eval_used += 1
        h = pm.code_hash(code)
        cdir = self._work_dir / f"eval_{idx}_{split}_{h}"
        diff_path, _ = write_task_diff(cdir, code, {"hash": h, "split": split})
        run_id = f"{self._prefix}-e{idx}-{split}-{h}"
        evaluate_batch([{"domain": self.domain, "run_id": run_id, "split": split, "diff_path": diff_path}],
                       self._prefix, f"improver_eval_{split}")
        ev = eval_summary(self.domain, split, run_id)
        st = two_ledger(self.domain, split, self._parent[f"{split}_runs"], run_id)
        ev["ledger"] = {k: v for k, v in st.items() if k not in ("regressions", "improvements")}
        self._eval_meta[run_id] = (split, st)
        self.trace.append({"event": "evaluate", "idx": idx, "split": split, "hash": h, "acc": round(ev["acc"], 3),
                           "gain": round(st["gain"], 3), "loss": round(st["loss"], 3),
                           "excess_loss": round(st["excess_loss"], 3), "n_invalid": ev["n_invalid"]})
        return ev

    def compare(self, parent_ev, cand_ev):
        split = cand_ev.get("split") or parent_ev.get("split")
        rid = cand_ev.get("run_id")
        if rid and rid in self._eval_meta:
            return self._eval_meta[rid][1]
        if not rid or not cand_ev.get("ok"):
            return {"ok": False, "parent_acc": parent_ev.get("parent_runs_acc", parent_ev.get("acc", 0.0)),
                    "cand_acc": 0.0, "delta": -1.0, "gain": 0.0, "loss": 1.0, "noise_loss": 0.05,
                    "excess_loss": 0.95, "flip": 1.0, "n_invalid": 100, "per_class": {},
                    "confusion": "", "regressions": [], "improvements": []}
        return two_ledger(self.domain, split, self._parent[f"{split}_runs"], rid)


def _safe_builtins():
    keep = (
        "abs", "all", "any", "bool", "callable", "chr", "dict", "divmod", "enumerate", "filter",
        "float", "format", "frozenset", "hash", "int", "isinstance", "issubclass", "iter", "len",
        "list", "map", "max", "min", "next", "object", "ord", "pow", "range", "repr", "reversed",
        "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
        "AssertionError", "AttributeError", "Exception", "IndexError", "KeyError", "LookupError",
        "RuntimeError", "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
    )
    b = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in keep}
    def _safe_getattr(obj, name, *default):
        if not isinstance(name, str) or name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden")
        return getattr(obj, name, *default)

    b["getattr"] = _safe_getattr
    b["hasattr"] = lambda obj, name: isinstance(name, str) and (not name.startswith("_")) and hasattr(obj, name)
    b["print"] = lambda *a, **kw: None

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if top not in ALLOWED_IMPORTS:
            raise ImportError(f"Import `{name}` is not allowed in improver sandbox")
        return __import__(name, globals, locals, fromlist, level)

    b["__import__"] = _safe_import
    return b


def run_improver_sandboxed(improver_code, parent_code, env):
    validate_improver_code(improver_code)
    ns = {"__builtins__": _safe_builtins()}
    exec(compile(improver_code, "<improver.py>", "exec"), ns)
    out = ns["improve"](parent_code, env)
    if not isinstance(out, str) or not out.strip():
        raise ValueError("improve() did not return a non-empty Python source string")
    validate_task_code(out, env.domain)
    return out
