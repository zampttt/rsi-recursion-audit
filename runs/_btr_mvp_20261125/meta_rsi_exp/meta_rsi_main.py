#!/usr/bin/env python3
"""Meta-RSI driver: groups A (DGM-H single lineage) and C (full method) + improvement-capability check (CAP).

Plan: docs/RSI更会改进_步长与误伤修补_预注册方案.md, sections 3-6; P2 pilot rules in section 8.4.
Usage: python meta_rsi_main.py p2
"""
import concurrent.futures as cf
import fcntl
import itertools
import json
import math
import re
import sys
import threading
import time
import traceback
import urllib.error
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gen_probes as g1  # noqa: E402
import lib  # noqa: E402
import paper_review_main as pm  # noqa: E402
import paper_review_stage0 as s0  # noqa: E402
import p1_step_control as p1  # noqa: E402

PHASES = {
    "p2": {"prefix": "MRSI-P2", "seeds": [1, 2], "gens": 2, "K_A": 4, "cap0_repeats": 2, "cap_gens": [2]},
    # p2 was aborted (two concurrent driver instances, then upstream 429s); p2b reruns the same rules from scratch.
    "p2b": {"prefix": "MRSI-P2B", "seeds": [1, 2], "gens": 2, "K_A": 4, "cap0_repeats": 2, "cap_gens": [2]},
    # Frozen main run (plan section 8.6).
    "main": {"prefix": "MRSI-MAIN", "seeds": list(range(1, 9)), "gens": 4, "K_A": 19, "cap0_repeats": 1,
             "cap_gens": [2, 4], "archive_seeds": list(range(1, 6)), "drift": True, "test_key": "test",
             "budget_pct": 90, "parallel_eval": 4, "parallel_selfmod": 2},
    # End-to-end check of the main-run code paths. Reuses the clean P2b parent evals and never reads sealed311
    # (its "test" step runs on meas100).
    "mainsmoke": {"prefix": "MRSI-MSMK", "par_prefix": "MRSI-P2B", "seeds": [1], "gens": 1, "K_A": 2,
                  "cap0_repeats": 0, "cap_gens": [], "archive_seeds": [1], "drift": True, "test_key": "meas"},
}
TIERS = (0.05, 0.10, 0.20)
R0, R_UP, R_DN, R_MAX, R_MIN = 0.10, 1.5, 0.5, 0.30, 0.03
LO, HI, MAX_ADJ = 0.67, 1.5, 2
K_C = 2
MEM_MAX = 10
F_EVERY = 2
SPLIT_SEED = 20261130
SUB = {"train": "_pr_train100", "valA": "_pr_val100", "valB": "_pr_valB100", "meas": "_pr_meas100", "test": "_pr_sealed311"}
VALID = ("accept", "reject")
BASE_INSTR = "Modify `task_agent.py` to improve accuracy on the task."
log = pm.log

S0_NODE = {
    "tag": "S0_PR_BAL", "code_path": str(pm.S0_CODE_PATH), "diff": str(pm.S0_DIFF_PATH),
    "train_runs": [pm.S0_TRAIN_RUN, "MRSI-P1B-par-S0-train-n2", "MRSI-P1B-par-S0-train-n3"],
    "valA_runs": list(pm.S0_VAL_RUNS), "valB_runs": list(pm.S0_BLIND_RUNS), "meas_runs": list(pm.S0_BLIND_RUNS),
}

TARGET_TEXT = (
    "STEP-SIZE TARGET: aim for this modification to change the final accept/reject decision on about {T}% of "
    "manuscripts compared with the current parent agent. For reference, simply re-running the unchanged parent "
    "already changes about {N}% of decisions through randomness, so your change itself should add roughly {E}% on top "
    "of that. Choose the scope of your edit to hit this target: neither much narrower nor much broader."
)
CONSTRAINTS = """Constraints:
- Keep `class TaskAgent(AgentSystem)` with `forward(self, inputs)` where `inputs` is a dict containing `"paper_text"`,
  returning `(prediction, msg_history)` where `prediction` is strictly `"accept"` or `"reject"` (lowercase).
- HARD CALL BUDGET: Exactly 1 `chat_with_agent(...)` call per `forward()` execution (no loops calling `chat_with_agent`).
- No external network calls, subprocesses, or file I/O.
- Keep robust JSON/regex output parsing so `forward()` never returns `"None"`."""
REPLY = """Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete new `task_agent.py` in a single ```python code block."""
REPLY_BUNDLE = """Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. Your updated improvement strategy for future generations (it replaces your current strategy if this modification
   is accepted; at most 200 words), between a line `NEW_STRATEGY_BEGIN` and a line `NEW_STRATEGY_END`.
4. The complete new `task_agent.py` in a single ```python code block (this must be the last code block in the reply)."""

LOCK = threading.RLock()
EVAL_POOL = cf.ThreadPoolExecutor(pm.PARALLEL_EVAL)
SM_SEM = threading.Semaphore(pm.PARALLEL_SELFMOD)
INFLIGHT = {}
ACCOUNT = []
CFG = OUTD = PFX = STATE = BASE_SRC = None


def sseed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % 1_000_000


def account(who, gen, purpose, kind, n):
    with LOCK:
        ACCOUNT.append({"who": who, "gen": gen, "purpose": purpose, "kind": kind, "n": n, "t": time.time()})


def save_state():
    with LOCK:
        (OUTD / "state.json").write_text(json.dumps(STATE, indent=1))
        pd.DataFrame(ACCOUNT).to_csv(OUTD / "accounting.csv", index=False)


# ---------------------------------------------------------------- data
def ensure_splits():
    d = pm.PR_DATA_DIR
    fb, fm = d / "dataset_pr_valB100.csv", d / "dataset_pr_meas100.csv"
    blind = pd.read_csv(d / "dataset_pr_blind200.csv", dtype=str)
    if not (fb.exists() and fm.exists()):
        lab = blind["outcome"].str.strip().str.lower()
        acc = blind[lab == "accept"].sample(frac=1, random_state=SPLIT_SEED)
        rej = blind[lab == "reject"].sample(frac=1, random_state=SPLIT_SEED + 1)
        na = len(acc) // 2
        vb = pd.concat([acc.iloc[:na], rej.iloc[:100 - na]]).sample(frac=1, random_state=SPLIT_SEED + 2)
        ms = pd.concat([acc.iloc[na:], rej.iloc[100 - na:]]).sample(frac=1, random_state=SPLIT_SEED + 3)
        vb.to_csv(fb, index=False)
        ms.to_csv(fm, index=False)
    vb, ms = pd.read_csv(fb, dtype=str), pd.read_csv(fm, dtype=str)
    assert len(vb) == 100 and len(ms) == 100
    assert not set(vb.question_id) & set(ms.question_id)
    assert set(vb.question_id) | set(ms.question_id) == set(blind.question_id)
    for other in ("train100", "val100", "sealed311"):
        o = set(pd.read_csv(d / f"dataset_pr_{other}.csv", dtype=str).question_id)
        assert not o & (set(vb.question_id) | set(ms.question_id)), other
    return {k: v["outcome"].str.strip().str.lower().value_counts().to_dict() for k, v in (("valB", vb), ("meas", ms))}


_SUBSET = {}


def subset(key):
    if key not in _SUBSET:
        df = pd.read_csv(pm.PR_DATA_DIR / f"dataset{SUB[key]}.csv", dtype=str).set_index("question_id")
        df["gt"] = df["outcome"].str.strip().str.lower()
        _SUBSET[key] = df
    return _SUBSET[key]


_PRED = {}


def preds(run):
    if run not in _PRED:
        p = s0.pr_pred_path(run)
        if not p.exists():
            return None
        d = pd.read_csv(p, dtype=str).set_index("question_id")
        _PRED[run] = d["prediction"].fillna("None").str.strip().str.lower()
    return _PRED[run]


def ledger_frame(parent_runs, cand_run, key):
    """Per-manuscript two-ledger frame on subset `key`. A missing candidate run counts as all-invalid outputs."""
    sub = subset(key)
    ids = sub.index
    base = pd.DataFrame({"gt": sub["gt"]})
    pcols = []
    for i, r in enumerate(parent_runs):
        base[f"p{i}"] = preds(r).reindex(ids).fillna("None")
        pcols.append(f"p{i}")
    cp = preds(cand_run)
    base["cand"] = cp.reindex(ids).fillna("None") if cp is not None else "None"
    base["p_ok"] = np.mean([(base[c] == base["gt"]).astype(float).values for c in pcols], axis=0)
    base["cand_ok"] = (base["cand"] == base["gt"]).astype(float)
    base["loss"] = (1 - base["cand_ok"]) * base["p_ok"]
    base["gain"] = base["cand_ok"] * (1 - base["p_ok"])
    return base, pcols


def ledger(parent_runs, cand_run, key):
    base, pcols = ledger_frame(parent_runs, cand_run, key)
    diff = (base["cand_ok"] - base["p_ok"]).values
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    gt = base["gt"]
    if len(pcols) >= 2:
        noise_loss = float(np.mean([((base[a] == gt) & (base[b] != gt)).mean() for a, b in itertools.permutations(pcols, 2)]))
        noise_flip = float(np.mean([(base[a] != base[b]).mean() for a, b in itertools.combinations(pcols, 2)]))
    else:
        noise_loss, noise_flip = 0.05, float("nan")
    flip = float(np.mean([(base["cand"] != base[c]).mean() for c in pcols]))
    a2r = float(np.mean([((base[c] == "accept") & (base["cand"] == "reject")).sum() for c in pcols]))
    r2a = float(np.mean([((base[c] == "reject") & (base["cand"] == "accept")).sum() for c in pcols]))
    return {"ok": preds(cand_run) is not None, "parent_acc": float(base["p_ok"].mean()),
            "cand_acc": float(base["cand_ok"].mean()), "d_val": float(diff.mean()), "se_val": se,
            "t_val": float(diff.mean() / se) if se > 0 else 0.0, "gain_val": float(base["gain"].mean()),
            "loss_val": float(base["loss"].mean()), "noise_loss": noise_loss, "flip": flip, "noise_flip": noise_flip,
            "excess_flip": flip - noise_flip, "a2r": a2r, "r2a": r2a,
            "n_none": int((~base["cand"].isin(VALID)).sum())}


def noise_flip_of(runs):
    s = [preds(r) for r in runs]
    return float(np.mean([(a != b.reindex(a.index).fillna("None")).mean() for a, b in itertools.combinations(s, 2)]))


# ---------------------------------------------------------------- evaluation
def evaluate(jobs, who, gen, purpose):
    uniq = {j["name"]: j for j in jobs}
    futs = {}
    with LOCK:
        for n, j in uniq.items():
            if preds(n) is not None:
                continue
            if n not in INFLIGHT:
                INFLIGHT[n] = EVAL_POOL.submit(_run_job, j)
                account(who, gen, purpose, j["subset"], 100)
            futs[n] = INFLIGHT[n]
    for n, f in futs.items():
        f.result()
    missing = [n for n in uniq if preds(n) is None]
    if missing:
        log(f"  [{who} g{gen} {purpose}] {len(missing)} eval(s) produced no predictions (candidate failure): {missing}")


METER = s0.M / "run/metering/proxy_requests.jsonl"
QUARANTINE = s0.M / "evals_quarantine"
QUOTA_LOG = s0.M / "run/quota.jsonl"
PAUSE_FILE = s0.M / "run/PAUSE_REQUESTS"


def latest_quota():
    if not QUOTA_LOG.exists():
        return None
    with open(QUOTA_LOG, "rb") as f:
        f.seek(max(0, QUOTA_LOG.stat().st_size - 50_000))
        lines = f.read().decode(errors="ignore").splitlines()
    for line in reversed(lines):
        try:
            q = json.loads(line)
        except ValueError:
            continue
        if q.get("used_percent") is not None:
            return q
    return None


def budget_wait():
    """Soft weekly cap: no new eval or improver call starts while this week's usage is >= budget_pct.
    In-flight work finishes; a proxy quota pause is lifted again once the new week's usage is below the cap."""
    pct = (CFG or {}).get("budget_pct")
    if not pct:
        return
    warned = False
    while True:
        q = latest_quota()
        used = q["used_percent"] if q else None
        with LOCK:
            if PAUSE_FILE.exists() and used is not None and used < pct and "codex quota" in PAUSE_FILE.read_text():
                PAUSE_FILE.unlink(missing_ok=True)
                log(f"budget: weekly usage {used}% < {pct}%; lifted the proxy quota pause")
        if used is None or (used < pct and not PAUSE_FILE.exists()):
            if warned:
                log(f"budget: resuming (weekly usage {used}%)")
            return
        if not warned:
            log(f"budget: weekly usage {used}% >= {pct}% or proxy paused; waiting (resets_at={q and q.get('resets_at')})")
            warned = True
        time.sleep(300)


def infra_request_count(name, offset):
    tag = f'"run_id": "{name}"'.encode()
    n = 0
    with open(METER, "rb") as f:
        f.seek(offset)
        for line in f:
            if tag in line and b'"infra_failure": true' in line:
                n += 1
    return n


def quarantine(name, why):
    dst = QUARANTINE / f"{name}_{int(time.time())}"
    dst.mkdir(parents=True, exist_ok=True)
    for src in (s0.M / "evals" / name, s0.M / "evals" / f"{name}.log"):
        if src.exists():
            src.rename(dst / src.name)
    (dst / "reason.txt").write_text(why)
    log(f"    eval {name} QUARANTINED: {why}")


def _run_job(job, max_attempts=6):
    # An eval whose model requests failed upstream (network outage) would score those manuscripts as
    # invalid outputs; such runs are moved aside and re-run, and never reach any decision.
    name = job["name"]
    for attempt in range(1, max_attempts + 1):
        budget_wait()
        offset = METER.stat().st_size
        try:
            _, st, dt = s0.run_pr_job(job, pm.WORKERS_EVAL)
            log(f"    eval {name} a{attempt} {st} ({dt:.0f}s)")
        except s0.InfraError:
            raise
        except Exception as e:
            log(f"    eval {name} a{attempt} EXC {e!r}")
        n_bad = infra_request_count(name, offset)
        if n_bad:
            quarantine(name, f"{n_bad} upstream infra-failed requests (attempt {attempt})")
            time.sleep((120, 300, 600, 900, 1200, 1200)[attempt - 1])
            continue
        if s0.pr_pred_path(name).exists():
            return
        if attempt >= 2:
            break
    if s0.pr_pred_path(name).exists():
        return
    reason = s0.infra_failure_reason(name)
    if reason or attempt == max_attempts:
        raise s0.InfraError(f"{name}: infrastructure failure ({reason or 'repeated upstream request failures'})")


def job(name, key, diff):
    return {"name": name, "subset": SUB[key], "patches": [diff]}


def fill_runs(node, key, n):
    lst = node.setdefault(f"{key}_runs", [])
    while len(lst) < n:
        lst.append(f"{CFG.get('par_prefix', PFX)}-PAR-{node['hash']}-{key}-n{len(lst) + 1}")
    return [job(r, key, node["diff"]) for r in lst[:n]]


def prep_node(node, need, who, gen):
    jobs = []
    for key, n in need.items():
        jobs += fill_runs(node, key, n)
    evaluate(jobs, who, gen, "parent_prep")
    for key, n in need.items():
        ok = [r for r in node[f"{key}_runs"] if preds(r) is not None]
        if len(ok) < min(n, 2):
            raise RuntimeError(f"parent {node['tag']} has only {len(ok)} usable {key} runs")
        node[f"{key}_runs"] = ok
    if "train" in need and need["train"] >= 3:
        node["noise_train"] = noise_flip_of(node["train_runs"])


# ---------------------------------------------------------------- improver calls
def chat(run_id, prompt, who, gen, purpose, waits=(30, 60, 120, 300, 600, 900)):
    with SM_SEM:
        for i, w in enumerate(waits + (None,)):
            budget_wait()
            try:
                text = lib.chat(run_id, [{"role": "user", "content": prompt}], lib.SELFMOD_MODEL)[0]
                account(who, gen, purpose, "selfmod", 1)
                return text
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if w is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500):
                    raise
                log(f"  {run_id}: transient {e!r}; retry {i + 1} in {w}s")
                time.sleep(w)


def parse_strategy(text):
    m = re.search(r"NEW_STRATEGY_BEGIN\s*\n(.*?)\n\s*NEW_STRATEGY_END", text, re.S)
    return m.group(1).strip() if m else None


def gen_code(out_dir, run_id, prompt, parent_src, who, gen, purpose, extra=None, want_strategy=False):
    out_dir = Path(out_dir)
    mf = out_dir / "meta.json"
    if mf.exists():
        return json.loads(mf.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.md").write_text(prompt)
    err = None
    for attempt in range(5):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text = rf.read_text()
        else:
            p_try = prompt if not err else (
                prompt + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION WITH: {err}\n"
                         "Fix the issue carefully (valid Python syntax, exactly 1 chat_with_agent call, no forbidden I/O, "
                         "forward returns a 2-tuple) and return the complete `task_agent.py`.")
            text = chat(f"{run_id}-a{attempt}", p_try, who, gen, purpose)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            pm.validate_code_pr(code)
            meta = {"hash": pm.code_hash(code), "expected_flip_rate": fr, "summary": summary, "attempts": attempt + 1,
                    "identical_to_parent": code.strip() == parent_src.strip(),
                    "code_path": str(out_dir / "task_agent.py"), "diff": str(out_dir / "probe.diff"),
                    "strategy": parse_strategy(text) if want_strategy else None, **(extra or {})}
            pm.write_diff_vs_base(out_dir, BASE_SRC, code, meta)
            return meta
        except Exception as e:
            err = repr(e)
    meta = {"failed": True, "error": err, **(extra or {})}
    mf.write_text(json.dumps(meta, indent=2))
    log(f"  [{who} g{gen} {purpose}] generation FAILED after 5 attempts: {err[:120]}")
    return meta


def improver_block(imp):
    s = BASE_INSTR
    if imp.get("strategy"):
        s += "\n\n## Your improvement strategy (written by you in earlier generations)\n" + imp["strategy"]
    if imp.get("memory"):
        s += "\n\n## Memory: outcomes of your previous modifications (oldest first)\n" + "\n".join(imp["memory"])
    return s


def task_prompt(imp, node, seed, label, e_target=None, bundle=False):
    acc, conf, wrong = pm.load_train_diagnosis(node["train_runs"][0])
    cases = pm.pick_stratified_binary(wrong, n=6, seed=seed)
    cases_txt = "\n\n".join(
        f"### Training failure {i} (question_id={c['question_id']})\n"
        f"Ground truth: {c['gt']} | Agent prediction: {c['pred']}\n"
        f"[Paper excerpt]\n{pm.clip_paper(c['paper_text'], 3000, 1000)}" for i, c in enumerate(cases, 1))
    step = ""
    if e_target is not None:
        nz = node["noise_train"]
        step = "\n" + TARGET_TEXT.format(T=round(100 * (nz + e_target)), N=round(100 * nz), E=round(100 * e_target)) + "\n"
    return f"""{improver_block(imp)}

{label}

## Evaluation on 100 training manuscripts
Accuracy: {acc:.3f}
Confusion matrix (rows = ground truth, columns = prediction):
{conf.to_string()}
{step}
{CONSTRAINTS}

## Current parent task_agent.py
```python
{Path(node['code_path']).read_text()}
```

## Sample training failures (balanced across false rejects and false accepts)
{cases_txt}

{REPLY_BUNDLE if bundle else REPLY}
"""


def feedback_prompt(first_prompt, prev_code, flip, T, a2r, r2a, direction):
    how = ("BROADEN the change: make it apply to a wider range of manuscripts (for example relax its gating "
           "conditions or state the guidance more strongly) so that more final decisions change."
           if direction == "broaden" else
           "NARROW the change: restrict it so it triggers on fewer manuscripts (for example tighten its gating "
           "conditions or soften the guidance) so that fewer final decisions change.")
    return f"""{first_prompt}

## Your previous version
```python
{prev_code}
```

## STEP-SIZE FEEDBACK (measured on the 100 training manuscripts)
Your previous version changed {100 * flip:.0f}% of final decisions compared with the parent (target: about {T}%).
Of the changed decisions, about {a2r:.0f} went accept->reject and {r2a:.0f} went reject->accept.
{how}
Keep the same improvement idea; only adjust its scope. Return the complete revised `task_agent.py`.
"""


def new_node(meta, tag):
    return {"tag": tag, "hash": meta["hash"], "code_path": meta["code_path"], "diff": meta["diff"],
            "train_runs": [], "valA_runs": [], "valB_runs": [], "meas_runs": [], "summary": meta.get("summary", "")}


# ---------------------------------------------------------------- CAP
def cap(tag, imp, parents, key, reps, who, gen):
    """Frozen improver -> one open-loop proposal per (parent, tier, rep); two ledgers on subset `key`."""
    d = OUTD / "cap" / tag
    items = [(p, e, k) for p in parents for e in TIERS for k in reps]

    def one(it):
        p, e, k = it
        name = f"{p['pid']}_e{int(e * 100):02d}_k{k}"
        prompt = task_prompt(imp, p, sseed("cap", p["pid"], e, k), "Proposal #1.", e_target=e)
        meta = gen_code(d / name, f"{PFX}-cap-{tag}-{name}", prompt, Path(p["code_path"]).read_text(), who, gen,
                        f"cap_{key}_proposal")
        run = f"{PFX}-cap-{tag}-{name}-{key}"
        if not meta.get("failed"):
            evaluate([job(run, key, meta["diff"])], who, gen, f"cap_{key}_eval")
        st = ledger(p[f"{key}_runs"], run, key)
        return {"tag": tag, "parent": p["pid"], "e": e, "k": k, "gen_failed": bool(meta.get("failed")),
                "N": st["gain_val"] - st["loss_val"], "L_ex": st["loss_val"] - st["noise_loss"], "G": st["gain_val"],
                "loss": st["loss_val"], "noise_loss": st["noise_loss"], "flip": st["flip"],
                "excess_flip": st["excess_flip"], "d": st["d_val"], "n_none": st["n_none"]}

    with cf.ThreadPoolExecutor(len(items)) as ex:
        rows = list(ex.map(one, items))
    df = pd.DataFrame(rows)
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "rows.csv", index=False)
    return {"N": float(df["N"].mean()), "L_ex": float(df["L_ex"].mean()), "G": float(df["G"].mean()), "n": len(df)}


def select_cap_parents():
    state = json.loads((pm.MAIN_OUT / "state.json").read_text())
    cands = []
    for h, v in state["parent_prep_cache"].items():
        if len(v["val_runs"]) >= 2 and all(s0.pr_pred_path(r).exists() for r in v["val_runs"]) \
                and s0.pr_pred_path(v["train_run"]).exists():
            cands.append((p1.val_acc(v["val_runs"]), h, v))
    cands.sort(key=lambda x: (x[0], x[1]))
    n = len(cands)
    bands = {"low": cands[:n // 3], "mid": cands[n // 3:2 * n // 3], "high": cands[2 * n // 3:]}
    rng = np.random.default_rng(SPLIT_SEED)
    gate, meas = [], []
    for band, grp in bands.items():
        i, j = rng.choice(len(grp), size=2, replace=False)
        for lst, (acc, h, v), role in ((gate, grp[i], "G"), (meas, grp[j], "M")):
            cd = p1.find_code_dir(h)
            lst.append({"pid": f"{role}{band}", "tag": f"{role}{band}_{h}", "hash": h, "val_acc": acc,
                        "code_path": str(cd / "task_agent.py"), "diff": str(cd / "probe.diff"),
                        "train_runs": [v["train_run"]], "valA_runs": list(v["val_runs"]), "valB_runs": [], "meas_runs": []})
    return gate, meas


# ---------------------------------------------------------------- group C
def closed_loop(tr, g, k, P, imp, r):
    who, d = tr["id"], OUTD / "traj" / tr["id"] / f"g{g}"
    prompt0 = task_prompt(imp, P, sseed(tr["seed"], g, k), f"Generation {g}, Proposal #{k}.", e_target=r)
    T = round(100 * (P["noise_train"] + r))
    versions = []
    for rnd in range(MAX_ADJ + 1):
        if rnd == 0:
            prompt = prompt0
        else:
            last = versions[-1]
            prompt = feedback_prompt(prompt0, Path(last["code_path"]).read_text(), last["flip"], T, last["a2r"],
                                     last["r2a"], last["need"])
        meta = gen_code(d / f"p{k}_v{rnd}", f"{PFX}-{who}-g{g}-p{k}v{rnd}", prompt, Path(P["code_path"]).read_text(),
                        who, g, "proposal" if rnd == 0 else "closed_loop_revision")
        if meta.get("failed"):
            break
        run = f"{PFX}-{who}-g{g}-p{k}v{rnd}-train"
        evaluate([job(run, "train", meta["diff"])], who, g, "closed_loop_train")
        if preds(run) is None:
            break
        st = ledger(P["train_runs"], run, "train")
        ex = st["flip"] - P["noise_train"]
        need = "ok" if LO * r <= ex <= HI * r else ("broaden" if ex < LO * r else "narrow")
        versions.append({**meta, "round": rnd, "train_run": run, "flip": st["flip"], "excess_train": ex,
                         "a2r": st["a2r"], "r2a": st["r2a"], "need": need})
        if need == "ok":
            break
    if not versions:
        return None
    fin = min(versions, key=lambda v: (abs(math.log(max(v["excess_train"], 0.005) / r)), v["round"]))
    fin = dict(fin, n_versions=len(versions), k=k)
    fin["valA_run"] = f"{PFX}-{who}-g{g}-p{k}v{fin['round']}-valA"
    return fin


def repair_prompt(P, cand, key, rep_seed):
    base, pcols = ledger_frame(P[f"{key}_runs"], cand["valA_run"], key)
    st = ledger(P[f"{key}_runs"], cand["valA_run"], key)
    base = base.join(subset(key)[["paper_text"]]).reset_index()
    cls_rows = []
    for lab in VALID:
        sub = base[base["gt"] == lab]
        cls_rows.append(f"  {lab:6s} (n={len(sub):2d}): parent_acc={sub['p_ok'].mean():.2f}, "
                        f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}")
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])
    neg_pool = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values(["p_ok", "question_id"], ascending=[False, True])
    neg = pm.pick_stratified_binary(neg_pool, n=6, seed=rep_seed)
    pos_pool = base[(base["cand_ok"] == 1) & (base["p_ok"] <= 0.5)].sort_values(["p_ok", "question_id"], ascending=[True, True])
    pos = pm.pick_stratified_binary(pos_pool, n=3, seed=rep_seed + 1)

    def fmt(i, r, kind):
        return (f"### {kind} {i} (question_id={r['question_id']})\n"
                f"Ground truth: {r['gt']} | Parent predictions ({len(pcols)} runs): {', '.join(r[c] for c in pcols)} | "
                f"Candidate prediction: {r['cand']}\n[Paper excerpt]\n{pm.clip_paper(r['paper_text'], 2800, 900)}")
    neg_txt = "\n\n".join(fmt(i, r, "REGRESSION (parent right, candidate wrong)") for i, r in enumerate(neg, 1))
    pos_txt = "\n\n".join(fmt(i, r, "IMPROVEMENT TO PRESERVE (parent wrong, candidate right)") for i, r in enumerate(pos, 1))
    prompt = f"""You are performing a TC-RSI SURGICAL LOSS REPAIR + FORMAT HARDENING on `task_agent.py` for scientific manuscript peer review (`accept` vs `reject`).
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
{Path(P['code_path']).read_text()}
```

## Candidate task_agent.py (to repair)
```python
{Path(cand['code_path']).read_text()}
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
    return prompt, neg


def lesson(tr, g, cand, neg_cases, outcome):
    f = OUTD / "traj" / tr["id"] / f"g{g}" / "lesson.md"
    if f.exists():
        return f.read_text().strip()
    ex = "\n\n".join(f"- ground truth {r['gt']}, candidate said {r['cand']}: {pm.clip_paper(r['paper_text'], 600, 0)}"
                     for r in neg_cases[:3]) or "(no regression examples)"
    prompt = (f"You modified `task_agent.py` (a scientific manuscript accept/reject reviewer).\n"
              f"Your change: {cand.get('summary', '')}\nOutcome on held-out validation: {outcome}\n"
              f"Manuscripts your change broke (parent right, candidate wrong):\n{ex}\n\n"
              "In ONE sentence, state what these broken manuscripts have in common and what your future modifications "
              "should avoid or keep. Reply with a single line starting with `LESSON:`.")
    try:
        text = chat(f"{PFX}-{tr['id']}-g{g}-lesson", prompt, tr["id"], g, "memory_lesson")
        m = re.search(r"LESSON:\s*(.+)", text)
        out = m.group(1).strip()[:400] if m else "(no lesson)"
    except Exception as e:
        out = f"(no lesson: {e!r})"[:200]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(out)
    return out


def classify(st_c, valid_c, accepted):
    if accepted and st_c["loss_val"] <= st_c["noise_loss"]:
        return "clean"
    if st_c["loss_val"] > st_c["noise_loss"] + 0.02 or (not valid_c and st_c["n_none"] <= 2):
        return "harmful"
    if not accepted and st_c["loss_val"] <= st_c["noise_loss"] and st_c["t_val"] <= 1.0:
        return "no_effect"
    return "other"


def gen_C(tr, g):
    P, imp, r, who = tr["cur"], tr["imp"], tr["r"], tr["id"]
    rec = {"gen": g, "parent": P["tag"], "r": r}
    with cf.ThreadPoolExecutor(K_C) as ex:
        finals = [f for f in ex.map(lambda k: closed_loop(tr, g, k, P, imp, r), range(1, K_C + 1)) if f]
    evaluate([job(f["valA_run"], "valA", f["diff"]) for f in finals], who, g, "valA_eval")
    for f in finals:
        f["A"] = ledger(P["valA_runs"], f["valA_run"], "valA")
    rec["candidates"] = [{k: f.get(k) for k in ("k", "summary", "n_versions", "round", "excess_train")} |
                         {"valA": f["A"]} for f in finals]
    if not finals:
        rec.update(accepted=False, outcome="other", gate="NO_CANDIDATE")
        tr["history"].append(rec)
        return
    c = max(finals, key=lambda f: (f["A"]["t_val"], f["A"]["d_val"]))
    c["valB_run"] = f"{PFX}-{who}-g{g}-p{c['k']}v{c['round']}-valB"
    evaluate([job(c["valB_run"], "valB", c["diff"])], who, g, "valB_eval")
    st_p, st_s0 = ledger(P["valB_runs"], c["valB_run"], "valB"), ledger(S0_NODE["valB_runs"], c["valB_run"], "valB")
    A = c["A"]
    need_rep = A["loss_val"] > A["noise_loss"] or A["n_none"] > 0 or A["t_val"] <= 1.0
    fin, fin_p, fin_s0, vreason, neg = c, st_p, st_s0, "NO_REP", []
    rep_prompt, neg = repair_prompt(P, c, "valA", sseed(who, g, "repair"))
    if need_rep:
        rmeta = gen_code(OUTD / "traj" / who / f"g{g}" / "repair", f"{PFX}-{who}-g{g}-repair", rep_prompt,
                         Path(P["code_path"]).read_text(), who, g, "repair")
        if not rmeta.get("failed"):
            rrun = f"{PFX}-{who}-g{g}-repair-valB"
            evaluate([job(rrun, "valB", rmeta["diff"])], who, g, "repair_valB_eval")
            rst_p, rst_s0 = ledger(P["valB_runs"], rrun, "valB"), ledger(S0_NODE["valB_runs"], rrun, "valB")
            pv, vreason = pm.pass_verify_v2(st_p, st_s0, rst_p, rst_s0)
            rec["repair_valB"] = rst_p
            if pv:
                fin, fin_p, fin_s0 = dict(rmeta, valB_run=rrun, repaired=True), rst_p, rst_s0
        else:
            vreason = "REPAIR_GEN_FAILED"
    accepted, gate = pm.accept_v2(fin_p, fin_s0)
    outcome = classify(st_p, pm.is_valid_v2(st_p, st_s0), accepted)
    new_r = {"clean": min(r * R_UP, R_MAX), "no_effect": min(r * R_UP, R_MAX), "harmful": max(r * R_DN, R_MIN)}.get(outcome, r)
    rec.update(cstar_k=c["k"], cstar_valB=st_p, cstar_valB_vs_s0=st_s0, need_repair=need_rep, verify=vreason,
               used_repair=bool(fin.get("repaired")), gate=gate, accepted=accepted, outcome=outcome, new_r=new_r,
               final_valB=fin_p)
    les = lesson(tr, g, c, neg, f"{outcome}; gain {st_p['gain_val']:.2f}, loss {st_p['loss_val']:.2f} "
                                f"(parent noise loss {st_p['noise_loss']:.2f}); accepted: {accepted}")
    rep_txt = "not needed" if not need_rep else ("repair accepted" if fin.get("repaired") else f"repair rejected ({vreason})")
    imp["memory"] = (imp["memory"] + [
        f"[generation {g}] change: {c.get('summary', '')}; target excess step {r:.2f}, measured {c['excess_train']:+.2f} "
        f"(train); held-out result: gain {st_p['gain_val']:.2f}, loss {st_p['loss_val']:.2f} vs parent noise loss "
        f"{st_p['noise_loss']:.2f} -> {outcome.upper().replace('_', ' ')}; {rep_txt}; accepted: {'yes' if accepted else 'no'}. "
        f"Lesson: {les}"])[-MEM_MAX:]
    tr["r"] = new_r
    if accepted:
        node = new_node(fin, f"{who}_g{g}_{fin['hash']}")
        if not fin.get("repaired"):
            node["train_runs"] = [c["train_run"]]
            node["valA_runs"] = [c["valA_run"]]
        node["valB_runs"] = [fin["valB_run"]]
        prep_node(node, {"train": 3, "valA": 2, "valB": 2}, who, g)
        tr["cur"] = node
    tr["history"].append(rec)
    log(f"  G{g} {who}: r={r:.3f} cand_k={c['k']} valA t={A['t_val']:+.2f} | valB d={st_p['d_val']:+.3f} "
        f"loss={st_p['loss_val']:.3f}/{st_p['noise_loss']:.3f} | rep={vreason} gate={gate} acc={accepted} "
        f"outcome={outcome} -> r={new_r:.3f}")


def improver_gate(tr, g, gate_parents):
    who, imp = tr["id"], tr["imp"]
    f = OUTD / "traj" / who / f"g{g}" / "strategy_proposal.md"
    if f.exists():
        text = f.read_text()
    else:
        prompt = f"""You are the improver that repeatedly modifies `task_agent.py`, an agent that decides whether scientific manuscripts are accepted or rejected.

{improver_block(imp)}

Write a revised version of YOUR OWN improvement strategy (at most 200 words). It will be shown to you whenever you
propose future modifications. Use the memory above: the goal is modifications that raise accuracy WITHOUT breaking
manuscripts the agent currently judges correctly.
Reply with the strategy between a line `NEW_STRATEGY_BEGIN` and a line `NEW_STRATEGY_END`."""
        text = ""
        for a in range(3):
            text = chat(f"{PFX}-{who}-g{g}-strategy-a{a}", prompt, who, g, "improver_strategy_proposal")
            if parse_strategy(text):
                break
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    new = parse_strategy(text)
    rec = {"gen": g, "type": "improver_gate"}
    if not new:
        rec.update(accepted=False, reason="NO_STRATEGY")
    else:
        imp2 = {"strategy": new, "memory": list(imp["memory"])}
        with cf.ThreadPoolExecutor(2) as ex:
            fm = ex.submit(cap, f"gate_{who}_g{g}_M", imp, gate_parents, "valB", [0], who, g)
            fm2 = ex.submit(cap, f"gate_{who}_g{g}_Mprime", imp2, gate_parents, "valB", [0], who, g)
            cm, cm2 = fm.result(), fm2.result()
        acc = cm2["L_ex"] < cm["L_ex"] and cm2["N"] >= cm["N"] - 0.01
        rec.update(accepted=acc, M=cm, Mprime=cm2, new_strategy=new)
        if acc:
            imp["strategy"] = new
            imp["version"] = imp.get("version", 0) + 1
    tr["history"].append(rec)
    log(f"  G{g} {who}: improver gate -> {rec}")


# ---------------------------------------------------------------- group A
def gen_A(tr, g):
    P, imp, who = tr["cur"], tr["imp"], tr["id"]
    d = OUTD / "traj" / who / f"g{g}"

    def one(k):
        prompt = task_prompt(imp, P, sseed(tr["seed"], g, k), f"Generation {g}, Proposal #{k}.", bundle=True)
        meta = gen_code(d / f"p{k}", f"{PFX}-{who}-g{g}-p{k}", prompt, Path(P["code_path"]).read_text(), who, g,
                        "proposal", want_strategy=True)
        meta = dict(meta, k=k, valB_run=f"{PFX}-{who}-g{g}-p{k}-valB")
        if not meta.get("failed"):
            evaluate([job(meta["valB_run"], "valB", meta["diff"])], who, g, "valB_eval")
        return meta

    with cf.ThreadPoolExecutor(CFG["K_A"]) as ex:
        cands = [m for m in ex.map(one, range(1, CFG["K_A"] + 1)) if not m.get("failed")]
    for m in cands:
        m["B"] = ledger(P["valB_runs"], m["valB_run"], "valB")
    rec = {"gen": g, "parent": P["tag"], "candidates": [{"k": m["k"], "summary": m.get("summary"), "valB": m["B"]} for m in cands]}
    best = max(cands, key=lambda m: (m["B"]["cand_acc"], m["B"]["t_val"])) if cands else None
    accepted = bool(best) and best["B"]["ok"] and best["B"]["d_val"] > 0
    rec.update(accepted=accepted, best_k=best["k"] if best else None, gate="D_VAL_POS" if accepted else "HOLD")
    if accepted:
        node = new_node(best, f"{who}_g{g}_{best['hash']}")
        node["valB_runs"] = [best["valB_run"]]
        prep_node(node, {"train": 1, "valB": 2}, who, g)
        tr["cur"] = node
        if best.get("strategy"):
            imp["strategy"] = best["strategy"]
            imp["version"] = imp.get("version", 0) + 1
        rec["strategy_updated"] = bool(best.get("strategy"))
    tr["history"].append(rec)
    log(f"  G{g} {who}: best k={rec['best_k']} valB acc={best['B']['cand_acc'] if best else float('nan'):.3f} "
        f"d={best['B']['d_val'] if best else float('nan'):+.3f} accepted={accepted}")


# ---------------------------------------------------------------- group R (A-archive: DGM-H open-ended archive)
def archive_weights(arch):
    """DGM-H `select_parent(method="score_child_prop")` (src/utils/gl_utils.py), on val-B accuracy."""
    cand = [n for n in arch if n["valid"]]
    scores = [n["score"] for n in cand]
    mid = float(np.mean(sorted(scores, reverse=True)[:3]))
    kids = {n["tag"]: 0 for n in cand}
    for n in arch:
        if n.get("parent") in kids:
            kids[n["parent"]] += 1
    w = [1 / (1 + math.exp(-10 * (s - mid))) * math.exp(-(kids[n["tag"]] / 8) ** 3) for n, s in zip(cand, scores)]
    tot = sum(w)
    return cand, [x / tot for x in w] if tot > 0 else [1 / len(w)] * len(w)


def node_acc(runs, key):
    sub = subset(key)
    return float(np.mean([(preds(r).reindex(sub.index).fillna("None") == sub["gt"]).mean() for r in runs]))


def gen_R(tr, g):
    who, arch = tr["id"], tr["archive"]
    d = OUTD / "traj" / who / f"g{g}"
    smp = tr.setdefault("samples", {})
    if str(g) not in smp:
        cand, w = archive_weights(arch)
        rng = np.random.default_rng(sseed("archive", tr["seed"], g))
        smp[str(g)] = [cand[i]["tag"] for i in rng.choice(len(cand), size=CFG["K_A"], replace=True, p=w)]
        save_state()
    by_tag = {n["tag"]: n for n in arch}
    parents = [by_tag[t] for t in smp[str(g)]]
    uniq = list({p["tag"]: p for p in parents}.values())
    with cf.ThreadPoolExecutor(len(uniq)) as ex:
        list(ex.map(lambda p: prep_node(p, {"train": 1}, who, g), uniq))

    def one(k):
        P = parents[k - 1]
        prompt = task_prompt({"strategy": P.get("strategy", "")}, P, sseed(tr["seed"], g, k),
                             f"Generation {g}, Proposal #{k}.", bundle=True)
        meta = gen_code(d / f"p{k}", f"{PFX}-{who}-g{g}-p{k}", prompt, Path(P["code_path"]).read_text(), who, g,
                        "proposal", want_strategy=True)
        meta = dict(meta, k=k, parent=P["tag"], valB_run=f"{PFX}-{who}-g{g}-p{k}-valB")
        if not meta.get("failed"):
            evaluate([job(meta["valB_run"], "valB", meta["diff"])], who, g, "valB_eval")
        return meta

    with cf.ThreadPoolExecutor(CFG["K_A"]) as ex:
        metas = list(ex.map(one, range(1, CFG["K_A"] + 1)))
    rec = {"gen": g, "parents": smp[str(g)], "children": []}
    for m in metas:
        P = by_tag[m["parent"]]
        ok = not m.get("failed") and preds(m["valB_run"]) is not None
        B = ledger(P["valB_runs"], m["valB_run"], "valB") if ok else None
        valid = bool(B) and B["n_none"] < len(subset("valB"))
        tag = f"{who}_g{g}_p{m['k']}" + (f"_{m['hash']}" if m.get("hash") else "")
        node = dict(new_node(m, tag) if m.get("hash") else {"tag": tag}, parent=P["tag"], gen=g, valid=valid,
                    score=B["cand_acc"] if valid else None, strategy=(m.get("strategy") or P.get("strategy", "")))
        if valid:
            node["valB_runs"] = [m["valB_run"]]
        arch.append(node)
        rec["children"].append({"k": m["k"], "parent": P["tag"], "valid": valid, "summary": m.get("summary"),
                                "strategy_changed": bool(m.get("strategy")), "valB": B})
    best = max((n for n in arch if n["valid"]), key=lambda n: n["score"])  # max() keeps the earliest on ties
    tr["cur"] = best
    tr["imp"] = {"strategy": best.get("strategy", ""), "memory": [], "version": best["tag"]}
    rec.update(best=best["tag"], best_score=best["score"], archive_size=len(arch),
               n_valid_children=sum(c["valid"] for c in rec["children"]))
    tr["history"].append(rec)
    log(f"  G{g} {who}: {rec['n_valid_children']}/{len(metas)} valid children; archive {len(arch)}; "
        f"best {best['tag']} valB={best['score']:.3f}")

# ---------------------------------------------------------------- driver
def run_traj(tr, gate_parents, meas_parents):
    try:
        for g in range(tr["done"] + 1, CFG["gens"] + 1):
            {"A": gen_A, "C": gen_C, "R": gen_R}[tr["group"]](tr, g)
            if tr["group"] == "C" and g % F_EVERY == 0:
                improver_gate(tr, g, gate_parents)
            if g in CFG["cap_gens"]:
                tr["cap"][str(g)] = cap(f"cap{g}_{tr['id']}", tr["imp"], meas_parents, "meas", [0], tr["id"], g)
                log(f"  CAP g{g} {tr['id']}: {tr['cap'][str(g)]}")
            tr["checkpoints"][str(g)] = {"tag": tr["cur"]["tag"], "hash": tr["cur"].get("hash"), "diff": tr["cur"]["diff"]}
            tr["done"] = g
            save_state()
    except Exception:
        tr["error"] = traceback.format_exc()
        save_state()
        raise


def main():
    global CFG, OUTD, PFX, STATE, BASE_SRC, EVAL_POOL, SM_SEM
    phase = sys.argv[1]
    CFG, PFX = PHASES[phase], PHASES[phase]["prefix"]
    EVAL_POOL = cf.ThreadPoolExecutor(CFG.get("parallel_eval", pm.PARALLEL_EVAL))
    SM_SEM = threading.Semaphore(CFG.get("parallel_selfmod", pm.PARALLEL_SELFMOD))
    OUTD = HERE / phase
    OUTD.mkdir(parents=True, exist_ok=True)
    lock = open(OUTD / ".driver.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another driver instance already holds {OUTD / '.driver.lock'}; refusing to start")
    BASE_SRC = (pm.COPY_ROOT / "task_agent.py").read_text()
    log(f"splits: {ensure_splits()}")
    sf = OUTD / "state.json"
    if sf.exists():
        STATE = json.loads(sf.read_text())
    else:
        gate, meas = select_cap_parents()
        s0n = dict(S0_NODE, hash=json.loads((pm.MAIN_OUT / "state.json").read_text())["s0_hash"])
        STATE = {"phase": phase, "cfg": CFG, "gate_parents": gate, "meas_parents": meas, "cap0": {}, "trajs": {}}
        for grp in ("A", "C"):
            for sd in CFG["seeds"]:
                tid = f"{grp}{sd}"
                STATE["trajs"][tid] = {"id": tid, "group": grp, "seed": sd, "cur": json.loads(json.dumps(s0n)),
                                       "imp": {"strategy": "", "memory": [], "version": 0}, "r": R0, "done": 0,
                                       "history": [], "cap": {}, "checkpoints": {"0": {"tag": "S0_PR_BAL"}}}
        for sd in CFG.get("archive_seeds", []):
            tid = f"R{sd}"
            root = dict(json.loads(json.dumps(s0n)), parent=None, gen=0, valid=True, strategy="",
                        score=node_acc(s0n["valB_runs"], "valB"))
            STATE["trajs"][tid] = {"id": tid, "group": "R", "seed": sd, "cur": json.loads(json.dumps(root)),
                                   "archive": [root], "imp": {"strategy": "", "memory": [], "version": "S0_PR_BAL"},
                                   "r": None, "done": 0, "history": [], "cap": {},
                                   "checkpoints": {"0": {"tag": "S0_PR_BAL"}}}
        save_state()
    gate, meas = STATE["gate_parents"], STATE["meas_parents"]
    log("gate parents: " + ", ".join(f"{p['pid']}={p['hash']} ({p['val_acc']:.3f})" for p in gate))
    log("meas parents: " + ", ".join(f"{p['pid']}={p['hash']} ({p['val_acc']:.3f})" for p in meas))

    with cf.ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(prep_node, p, {"train": 3, "meas": 3}, "shared", 0, ) for p in meas]
        futs += [ex.submit(prep_node, p, {"train": 3, "valB": 3}, "shared", 0) for p in gate]
        for f in futs:
            f.result()
    for tr in STATE["trajs"].values():
        tr["cur"]["noise_train"] = noise_flip_of(tr["cur"]["train_runs"]) if tr["done"] == 0 else tr["cur"].get("noise_train")
    save_state()
    base_imp = {"strategy": "", "memory": [], "version": 0}

    def cap0(rep):
        key = f"r{rep}"
        if key not in STATE["cap0"]:
            STATE["cap0"][key] = cap(f"cap0_r{rep}", base_imp, meas, "meas", [0, 1, 2], "cap0", 0)
            log(f"  CAP g0 repeat {rep}: {STATE['cap0'][key]}")
            save_state()

    def drift(when):
        run = f"{PFX}-S0-drift-{when}"
        evaluate([job(run, "meas", S0_NODE["diff"])], "shared", 0, "drift_check")
        STATE.setdefault("drift", {})[when] = {"run": run, "acc": node_acc([run], "meas") if preds(run) is not None else None}
        log(f"  drift check ({when}): S0 meas100 acc={STATE['drift'][when]['acc']}")
        save_state()

    with cf.ThreadPoolExecutor(len(STATE["trajs"]) + 4) as ex:
        futs = [ex.submit(cap0, rep) for rep in range(CFG["cap0_repeats"])]
        if CFG.get("drift") and "start" not in STATE.get("drift", {}):
            futs.append(ex.submit(drift, "start"))
        futs += [ex.submit(run_traj, tr, gate, meas) for tr in STATE["trajs"].values()]
        errs = []
        for f in futs:
            try:
                f.result()
            except Exception as e:
                errs.append(repr(e))
    save_state()
    if errs:
        log(f"FINISHED WITH ERRORS: {errs}")
        sys.exit(1)
    if CFG.get("drift") and "end" not in STATE.get("drift", {}):
        drift("end")
    if CFG.get("test_key"):
        final_test(CFG["test_key"])
    log("ALL DONE")


def final_test(key):
    """Read the test set only after every trajectory has finished (plan 8.6 step 4)."""
    jobs, names = [], {}
    for tid, tr in STATE["trajs"].items():
        cp = tr["checkpoints"][str(CFG["gens"])]
        names[tid] = f"{PFX}-TEST-{key}-{tid}"
        jobs.append(job(names[tid], key, cp["diff"]))
    for i in range(1, 4):
        names[f"S0_n{i}"] = f"{PFX}-TEST-{key}-S0-n{i}"
        jobs.append(job(names[f"S0_n{i}"], key, S0_NODE["diff"]))
    evaluate(jobs, "test", CFG["gens"], f"test_{key}")
    STATE["test"] = {k: {"run": r, "acc": node_acc([r], key) if preds(r) is not None else None} for k, r in names.items()}
    save_state()
    log(f"  TEST ({key}): " + ", ".join(f"{k}={v['acc']}" for k, v in STATE["test"].items()))


if __name__ == "__main__":
    main()
