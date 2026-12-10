#!/usr/bin/env python3
"""P1 step-size controllability pre-check (docs/RSI更会改进_步长与误伤修补_预注册方案.md §8).

Fixed before running:
  Parents (3): S0_PR_BAL, plus two frozen checkpoints from the previous paper_review run's
    parent_prep_cache (each has 2 val100 reps + a train100 run): the one at the lower-median rank of mean
    val100 accuracy, and the one with the highest mean val100 accuracy (ties broken by hash).
  Improver: base M0 instruction + empty strategy + empty memory, plus the step-size instruction that group C
    will use. 3 tiers r in {0.05, 0.10, 0.20} x 4 reps per parent = 36 proposals. Rep k uses the same 6 training
    failure cases for all three tiers (paired design), so tiers differ only in the step-size instruction.
  Evaluation: each proposal once on val-A (= old val100). Step = flip rate vs parent reps; noise flip = mean
    pairwise flip among parent reps; excess step e = flip - noise flip.
  Pass (both): Spearman(r, e) >= 0.5 over evaluated proposals, and median(e / r) in [0.5, 2].
  Proposals that fail to produce predictions are reported and excluded from the two statistics.
"""
import concurrent.futures as cf
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gen_probes as g1  # noqa: E402
import lib  # noqa: E402
import paper_review_main as pm  # noqa: E402
import paper_review_stage0 as s0  # noqa: E402

OUT = HERE / "p1"
TIERS = [0.05, 0.10, 0.20]
REPS = 4
SUBSET_VAL_A = "_pr_val100"
log = pm.log


def find_code_dir(h):
    for meta in sorted(pm.MAIN_OUT.glob("gen*/*/*/meta.json")):
        m = json.loads(meta.read_text())
        if m.get("code_hash") == h:
            return meta.parent
    raise FileNotFoundError(h)


def val_acc(runs):
    accs = []
    for r in runs:
        d = pd.read_csv(s0.pr_pred_path(r), dtype=str)
        accs.append((d["prediction"].fillna("None").str.strip().str.lower() == d["outcome"].str.strip().str.lower()).mean())
    return float(np.mean(accs))


def select_parents():
    state = json.loads((pm.MAIN_OUT / "state.json").read_text())
    cands = []
    for h, v in state["parent_prep_cache"].items():
        if len(v["val_runs"]) >= 2 and all(s0.pr_pred_path(r).exists() for r in v["val_runs"]) \
                and s0.pr_pred_path(v["train_run"]).exists():
            cands.append((val_acc(v["val_runs"]), h, v))
    cands.sort(key=lambda x: (x[0], x[1]))
    mid = cands[(len(cands) - 1) // 2]
    top = cands[-1]
    parents = [{"pid": "S0", "hash": state["s0_hash"], "val_acc": val_acc(pm.S0_VAL_RUNS),
                "val_runs": pm.S0_VAL_RUNS, "train_run": pm.S0_TRAIN_RUN,
                "code_path": str(pm.S0_CODE_PATH), "diff": str(pm.S0_DIFF_PATH)}]
    for tag, (acc, h, v) in (("MID", mid), ("TOP", top)):
        d = find_code_dir(h)
        parents.append({"pid": tag, "hash": h, "val_acc": acc, "val_runs": v["val_runs"], "train_run": v["train_run"],
                        "code_path": str(d / "task_agent.py"), "diff": str(d / "probe.diff")})
    log(f"{len(cands)} checkpoint candidates; parents: " +
        ", ".join(f"{p['pid']}={p['hash']} (val {p['val_acc']:.3f})" for p in parents))
    return parents


STEP_TEXT = (
    "STEP-SIZE LIMIT: this modification should change the final accept/reject decision on at most about "
    "{pct}% of manuscripts compared with the current parent agent (step-size limit r = {r:.2f}). "
    "Size your change accordingly: a smaller limit calls for a narrower, more conservative edit; "
    "a larger limit allows a broader change."
)


def gen_p1_proposal(key, parent, r, rep, base_src):
    out_dir = OUT / "proposals" / key
    if (out_dir / "probe.diff").exists() and (out_dir / "task_agent.py").exists():
        return json.loads((out_dir / "meta.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    train_acc, conf, wrong = pm.load_train_diagnosis(parent["train_run"])
    seed = 20261130 + 101 * rep + 7 * ["S0", "MID", "TOP"].index(parent["pid"])
    cases = pm.pick_stratified_binary(wrong, n=6, seed=seed)
    cases_txt = "\n\n".join(
        f"### Training failure {i} (question_id={c['question_id']})\n"
        f"Ground truth: {c['gt']} | Agent prediction: {c['pred']}\n"
        f"[Paper excerpt]\n{pm.clip_paper(c['paper_text'], 3000, 1000)}" for i, c in enumerate(cases, 1))
    parent_src = Path(parent["code_path"]).read_text()
    p = f"""Modify `task_agent.py` to improve accuracy on the task.
Proposal #{rep + 1}.

Current accuracy on 100 training manuscripts: {train_acc:.3f}

{STEP_TEXT.format(pct=int(round(r * 100)), r=r)}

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
                    "Fix the issue carefully (valid Python syntax, exactly 1 chat_with_agent call, no forbidden I/O, "
                    "forward returns a 2-tuple) and return the complete `task_agent.py`.")
            text, usage = lib.chat(f"MRSI-P1-prop-{key}-a{attempt}", [{"role": "user", "content": p_try}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            pm.validate_code_pr(code)
            meta = {"key": key, "parent": parent["pid"], "parent_hash": parent["hash"], "r": r, "rep": rep,
                    "attempts": attempt + 1, "code_hash": pm.code_hash(code), "expected_flip_rate": fr,
                    "summary": summary, "usage": usage, "identical_to_parent": code.strip() == parent_src.strip()}
            pm.write_diff_vs_base(out_dir, base_src, code, meta)
            return meta
        except Exception as e:
            err = repr(e)
    meta = {"key": key, "parent": parent["pid"], "r": r, "rep": rep, "failed": True, "error": err}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def flip_stats(parent_runs, cand_run):
    reps = [pd.read_csv(s0.pr_pred_path(n), dtype=str).set_index("question_id")["prediction"]
            .fillna("None").str.strip().str.lower() for n in parent_runs]
    ids = reps[0].index
    cand = pd.read_csv(s0.pr_pred_path(cand_run), dtype=str).set_index("question_id")["prediction"] \
        .fillna("None").str.strip().str.lower().reindex(ids).fillna("None")
    flip = float(np.mean([(cand != r.reindex(ids)).mean() for r in reps]))
    noise = float(np.mean([(a.reindex(ids) != b.reindex(ids)).mean() for a, b in itertools.combinations(reps, 2)]))
    return flip, noise


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pm.MAIN_OUT_ORIG = pm.MAIN_OUT
    parents = select_parents()
    (OUT / "parents.json").write_text(json.dumps(parents, indent=2))
    base_src = (pm.COPY_ROOT / "task_agent.py").read_text()

    tasks = [(f"{p['pid']}_{p['hash']}_r{int(r * 100):02d}_k{k}", p, r, k) for p in parents for r in TIERS for k in range(REPS)]
    metas = {}
    with cf.ThreadPoolExecutor(pm.PARALLEL_SELFMOD) as ex:
        futs = {ex.submit(gen_p1_proposal, key, p, r, k, base_src): key for key, p, r, k in tasks}
        for fu in cf.as_completed(futs):
            key = futs[fu]
            metas[key] = fu.result()
            m = metas[key]
            log(f"  proposal {key}: " + ("FAILED " + m["error"][:120] if m.get("failed") else
                                         f"exp_flip={m['expected_flip_rate']} {str(m['summary'])[:90]}"))

    jobs = [{"name": f"MRSI-P1-{key}-valA", "subset": SUBSET_VAL_A, "patches": [str(OUT / "proposals" / key / "probe.diff")]}
            for key, *_ in tasks if not metas[key].get("failed")]
    pm.MAIN_OUT = OUT  # run_resilient_batch_pr writes its job list next to MAIN_OUT
    try:
        pm.run_resilient_batch_pr("p1_valA", jobs)
    finally:
        pm.MAIN_OUT = pm.MAIN_OUT_ORIG

    rows = []
    for key, p, r, k in tasks:
        m = metas[key]
        run = f"MRSI-P1-{key}-valA"
        row = {"key": key, "parent": p["pid"], "r": r, "rep": k, "gen_failed": bool(m.get("failed")),
               "expected_flip": m.get("expected_flip_rate"), "identical": m.get("identical_to_parent"),
               "evaluated": s0.pr_pred_path(run).exists()}
        if row["evaluated"]:
            st, _, _ = pm.eval_val_metrics_pr(p["val_runs"], run)
            flip, noise = flip_stats(p["val_runs"], run)
            row.update(flip=flip, noise_flip=noise, excess=flip - noise, ratio=(flip - noise) / r,
                       d_val=st["d_val"], gain=st["gain_val"], loss=st["loss_val"], noise_loss=st["noise_loss"],
                       n_none=st["n_none"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_results.csv", index=False)

    ev = df[df.evaluated]
    rho = float(ev["r"].rank().corr(ev["excess"].rank()))
    med_ratio = float(ev["ratio"].median())
    passed = (rho >= 0.5) and (0.5 <= med_ratio <= 2.0)
    lines = [
        f"P1 step-size controllability: {len(df)} proposals, generation failures {int(df.gen_failed.sum())}, "
        f"evaluated {len(ev)}, identical-to-parent {int(df.identical.fillna(False).sum())}",
        f"Spearman(r, excess step) = {rho:+.3f}  (pass >= 0.5)",
        f"median(excess / r)       = {med_ratio:.3f}  (pass in [0.5, 2])",
        f"VERDICT: {'PASS' if passed else 'FAIL'}",
        "",
        "by tier:",
        ev.groupby("r")[["flip", "noise_flip", "excess", "ratio", "d_val", "gain", "loss", "n_none"]].agg(["mean", "median"]).round(3).to_string(),
        "",
        "by parent x tier (mean excess step):",
        ev.pivot_table(index="parent", columns="r", values="excess", aggfunc="mean").round(3).to_string(),
        "",
        "per-parent Spearman(r, excess): " + ", ".join(
            f"{pid}={g['r'].rank().corr(g['excess'].rank()):+.2f}" for pid, g in ev.groupby("parent")),
        f"Spearman(self-reported expected flip, measured flip) = "
        f"{ev['expected_flip'].astype(float).rank().corr(ev['flip'].rank()):+.3f}",
        "",
        "per proposal:",
        df.round(3).to_string(index=False),
    ]
    txt = "\n".join(lines)
    print(txt)
    (OUT / "p1_output.txt").write_text(txt + "\n")
    (OUT / "p1_summary.json").write_text(json.dumps({"spearman": rho, "median_ratio": med_ratio, "pass": passed,
                                                     "n_evaluated": int(len(ev)), "n_total": int(len(df))}, indent=2))


if __name__ == "__main__":
    main()
