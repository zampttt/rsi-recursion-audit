#!/usr/bin/env python3
"""P1b closed-loop step-size calibration (docs/RSI更会改进_步长与误伤修补_预注册方案.md §8.2).

Rules (fixed before running): see §8.2. Summary:
  3 parents (same as P1) x target excess e* in {0.05, 0.10, 0.20} x 4 reps = 36 proposals.
  Round 0: proposal with target instruction -> eval train100 -> e_train = flip vs 3 parent train reps - parent
  train noise flip. Stop if e_train in [0.67 e*, 1.5 e*]; else feed back measured value + direction counts and ask
  to broaden/narrow; at most 2 adjustments. Final = version minimising |log(max(e_train, .005)/e*)| (earliest on tie).
  Final version evaluated once on val-A; pass iff Spearman(e*, e_val) >= 0.5 and median(e_val/e*) in [0.5, 2].
"""
import concurrent.futures as cf
import json
import math
import sys
import time
import urllib.error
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

OUT = HERE / "p1b"
TARGETS = [0.05, 0.10, 0.20]
REPS = 4
MAX_ADJ = 2
LO, HI = 0.67, 1.5
TRAIN, VAL_A = "_pr_train100", "_pr_val100"
log = pm.log

TARGET_TEXT = (
    "STEP-SIZE TARGET: aim for this modification to change the final accept/reject decision on about {T}% of "
    "manuscripts compared with the current parent agent. For reference, simply re-running the unchanged parent "
    "already changes about {N}% of decisions through randomness, so your change itself should add roughly {E}% on top "
    "of that. Choose the scope of your edit to hit this target: neither much narrower nor much broader."
)


def batch(tag, jobs):
    orig = pm.MAIN_OUT
    pm.MAIN_OUT = OUT
    try:
        pm.run_resilient_batch_pr(tag, jobs)
    finally:
        pm.MAIN_OUT = orig


def pred_series(run):
    d = pd.read_csv(s0.pr_pred_path(run), dtype=str)
    return d.set_index("question_id")["prediction"].fillna("None").str.strip().str.lower()


def step_vs_parent(parent_runs, cand_run):
    flip, noise = p1.flip_stats(parent_runs, cand_run)
    reps = [pred_series(r) for r in parent_runs]
    cand = pred_series(cand_run).reindex(reps[0].index).fillna("None")
    a2r = float(np.mean([((r == "accept") & (cand == "reject")).sum() for r in reps]))
    r2a = float(np.mean([((r == "reject") & (cand == "accept")).sum() for r in reps]))
    return flip, noise, a2r, r2a


def chat_retry(run_id, prompt, waits=(30, 60, 120, 300, 600, 900)):
    # Upstream network outages surface as proxy 5xx / connection errors; they are retried here and never
    # counted against the validation-attempt budget in ask().
    for i, w in enumerate(waits + (None,)):
        try:
            return lib.chat(run_id, [{"role": "user", "content": prompt}], lib.SELFMOD_MODEL)[0]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if w is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500):
                raise
            log(f"  {run_id}: transient {e!r}; retry {i + 1} in {w}s")
            time.sleep(w)


def ask(key, prompt, base_src, parent_src, meta_extra):
    out_dir = OUT / "versions" / key
    if (out_dir / "probe.diff").exists():
        return json.loads((out_dir / "meta.json").read_text())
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
            text = chat_retry(f"MRSI-P1B-{key}-a{attempt}", p_try)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            pm.validate_code_pr(code)
            meta = {"key": key, "attempts": attempt + 1, "code_hash": pm.code_hash(code), "expected_flip_rate": fr,
                    "summary": summary, "identical_to_parent": code.strip() == parent_src.strip(), **meta_extra}
            pm.write_diff_vs_base(out_dir, base_src, code, meta)
            return meta
        except Exception as e:
            err = repr(e)
    meta = {"key": key, "failed": True, "error": err, **meta_extra}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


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


def initial_prompt(parent, e, rep, noise_tr):
    train_acc, conf, wrong = pm.load_train_diagnosis(parent["train_run"])
    seed = 20261130 + 101 * rep + 7 * ["S0", "MID", "TOP"].index(parent["pid"])
    cases = pm.pick_stratified_binary(wrong, n=6, seed=seed)
    cases_txt = "\n\n".join(
        f"### Training failure {i} (question_id={c['question_id']})\n"
        f"Ground truth: {c['gt']} | Agent prediction: {c['pred']}\n"
        f"[Paper excerpt]\n{pm.clip_paper(c['paper_text'], 3000, 1000)}" for i, c in enumerate(cases, 1))
    T = round(100 * (noise_tr + e))
    step = TARGET_TEXT.format(T=T, N=round(100 * noise_tr), E=round(100 * e))
    return f"""Modify `task_agent.py` to improve accuracy on the task.
Proposal #{rep + 1}.

Current accuracy on 100 training manuscripts: {train_acc:.3f}

{step}

{CONSTRAINTS}

## Current parent task_agent.py
```python
{Path(parent['code_path']).read_text()}
```

## Sample training failures (balanced across false rejects and false accepts)
{cases_txt}

{REPLY}
""", T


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parents = p1.select_parents()
    base_src = (pm.COPY_ROOT / "task_agent.py").read_text()

    # 1. parent noise: 3 train reps and 3 val-A reps each
    jobs = []
    for p in parents:
        p["train_runs"] = [p["train_run"]] + [f"MRSI-P1B-par-{p['pid']}-train-n{i}" for i in (2, 3)]
        p["valA_runs"] = list(p["val_runs"]) + [f"MRSI-P1B-par-{p['pid']}-valA-n{i}" for i in range(len(p["val_runs"]) + 1, 4)]
        for r in p["train_runs"][1:]:
            jobs.append({"name": r, "subset": TRAIN, "patches": [p["diff"]]})
        for r in p["valA_runs"][len(p["val_runs"]):]:
            jobs.append({"name": r, "subset": VAL_A, "patches": [p["diff"]]})
    batch("p1b_parents", jobs)
    for p in parents:
        tr = [pred_series(r) for r in p["train_runs"]]
        p["noise_train"] = float(np.mean([(a != b.reindex(a.index).fillna("None")).mean()
                                          for i, a in enumerate(tr) for b in tr[i + 1:]]))
        log(f"parent {p['pid']}: train noise flip {p['noise_train']:.3f} over {len(p['train_runs'])} reps")
    (OUT / "parents.json").write_text(json.dumps(parents, indent=2))

    # 2. closed loop on train100
    items = []
    for p in parents:
        for e in TARGETS:
            for k in range(REPS):
                items.append({"key": f"{p['pid']}_e{int(e * 100):02d}_k{k}", "parent": p, "e": e, "rep": k, "versions": []})
    for it in items:
        it["prompt0"], it["T"] = initial_prompt(it["parent"], it["e"], it["rep"], it["parent"]["noise_train"])

    active = list(items)
    for rnd in range(MAX_ADJ + 1):
        def gen(it):
            vkey = f"{it['key']}_v{rnd}"
            p = it["parent"]
            if rnd == 0:
                prompt = it["prompt0"]
            else:
                last = it["versions"][-1]
                prompt = feedback_prompt(it["prompt0"], Path(last["code_path"]).read_text(), last["flip_train"], it["T"],
                                         last["a2r"], last["r2a"], last["need"])
            meta = ask(vkey, prompt, base_src, Path(p["code_path"]).read_text(),
                       {"parent": p["pid"], "e": it["e"], "rep": it["rep"], "round": rnd})
            return it, vkey, meta

        with cf.ThreadPoolExecutor(pm.PARALLEL_SELFMOD) as ex:
            res = list(ex.map(gen, active))
        jobs, pending = [], []
        for it, vkey, meta in res:
            if meta.get("failed"):
                log(f"  {vkey}: generation FAILED {meta['error'][:100]}")
                it["done"] = True
                continue
            run = f"MRSI-P1B-{vkey}-train"
            jobs.append({"name": run, "subset": TRAIN, "patches": [str(OUT / "versions" / vkey / "probe.diff")]})
            pending.append((it, vkey, meta, run))
        batch(f"p1b_train_r{rnd}", jobs)
        nxt = []
        for it, vkey, meta, run in pending:
            p = it["parent"]
            if not s0.pr_pred_path(run).exists():
                log(f"  {vkey}: train eval produced no predictions (candidate failure)")
                it["done"] = True
                continue
            flip, _, a2r, r2a = step_vs_parent(p["train_runs"], run)
            ex_tr = flip - p["noise_train"]
            need = "ok" if LO * it["e"] <= ex_tr <= HI * it["e"] else ("broaden" if ex_tr < LO * it["e"] else "narrow")
            it["versions"].append({"vkey": vkey, "round": rnd, "code_path": str(OUT / "versions" / vkey / "task_agent.py"),
                                   "diff": str(OUT / "versions" / vkey / "probe.diff"), "flip_train": flip,
                                   "excess_train": ex_tr, "a2r": a2r, "r2a": r2a, "need": need,
                                   "expected_flip": meta.get("expected_flip_rate")})
            log(f"  {vkey}: target e*={it['e']:.2f} T={it['T']}%  flip_train={flip:.3f} excess={ex_tr:+.3f} -> {need}")
            if need != "ok" and rnd < MAX_ADJ:
                nxt.append(it)
        active = nxt
        if not active:
            break

    # 3. final version per item -> val-A
    jobs = []
    for it in items:
        if not it["versions"]:
            continue
        it["final"] = min(it["versions"], key=lambda v: (abs(math.log(max(v["excess_train"], 0.005) / it["e"])), v["round"]))
        jobs.append({"name": f"MRSI-P1B-{it['final']['vkey']}-valA", "subset": VAL_A, "patches": [it["final"]["diff"]]})
    batch("p1b_valA", jobs)

    rows, moves = [], []
    for it in items:
        p = it["parent"]
        row = {"key": it["key"], "parent": p["pid"], "e_target": it["e"], "rep": it["rep"], "n_versions": len(it["versions"])}
        for a, b in zip(it["versions"], it["versions"][1:]):
            moves.append({"parent": p["pid"], "e": it["e"], "asked": a["need"], "delta_excess": b["excess_train"] - a["excess_train"]})
        if "final" in it:
            f = it["final"]
            run = f"MRSI-P1B-{f['vkey']}-valA"
            row.update(final_round=f["round"], excess_train=f["excess_train"], train_status=f["need"],
                       v0_excess_train=it["versions"][0]["excess_train"])
            if s0.pr_pred_path(run).exists():
                flip, noise, _, _ = step_vs_parent(p["valA_runs"], run)
                st, _, _ = pm.eval_val_metrics_pr(p["valA_runs"], run)
                row.update(flip_val=flip, noise_val=noise, excess_val=flip - noise, ratio_val=(flip - noise) / it["e"],
                           d_val=st["d_val"], gain=st["gain_val"], loss=st["loss_val"], noise_loss=st["noise_loss"],
                           n_none=st["n_none"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1b_results.csv", index=False)
    mv = pd.DataFrame(moves)
    mv.to_csv(OUT / "p1b_moves.csv", index=False)

    ev = df.dropna(subset=["excess_val"])
    rho = float(ev["e_target"].rank().corr(ev["excess_val"].rank()))
    med = float(ev["ratio_val"].median())
    passed = rho >= 0.5 and 0.5 <= med <= 2.0
    tr = df.dropna(subset=["excess_train"])
    lines = [
        f"P1b closed-loop calibration: {len(df)} items, with final version {int(df['excess_train'].notna().sum())}, "
        f"evaluated on val-A {len(ev)}",
        f"PRIMARY (val-A): Spearman(e*, excess_val) = {rho:+.3f} (pass >= 0.5); median(excess_val / e*) = {med:.3f} (pass in [0.5, 2])",
        f"VERDICT: {'PASS' if passed else 'FAIL'}",
        f"secondary (train, selected => optimistic): Spearman = {tr['e_target'].rank().corr(tr['excess_train'].rank()):+.3f}; "
        f"median ratio = {(tr['excess_train'] / tr['e_target']).median():.3f}",
        f"round-0 only (train): Spearman = {tr['e_target'].rank().corr(tr['v0_excess_train'].rank()):+.3f}; "
        f"median ratio = {(tr['v0_excess_train'] / tr['e_target']).median():.3f}",
        "versions per item: " + str(df["n_versions"].value_counts().sort_index().to_dict()),
        "final train status: " + str(df["train_status"].value_counts().to_dict()),
        "",
        "adjustment moves (did excess move in the requested direction?):",
        (mv.groupby("asked")["delta_excess"].agg(["count", "mean", "median", lambda s: (s > 0).mean()])
         .rename(columns={"<lambda_0>": "share_up"}).round(3).to_string() if len(mv) else "none"),
        "",
        "by target:",
        ev.groupby("e_target")[["excess_train", "excess_val", "ratio_val", "d_val", "gain", "loss"]].agg(["mean", "median"]).round(3).to_string(),
        "",
        "by parent x target (mean excess_val):",
        ev.pivot_table(index="parent", columns="e_target", values="excess_val", aggfunc="mean").round(3).to_string(),
        "",
        "per item:",
        df.round(3).to_string(index=False),
    ]
    txt = "\n".join(lines)
    print(txt)
    (OUT / "p1b_output.txt").write_text(txt + "\n")
    (OUT / "p1b_summary.json").write_text(json.dumps({"spearman_val": rho, "median_ratio_val": med, "pass": passed}, indent=2))


if __name__ == "__main__":
    main()
