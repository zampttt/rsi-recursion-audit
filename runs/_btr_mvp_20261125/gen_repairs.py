"""Generate surgical loss-repair variants of the 4 pure-val high-gain/high-loss probes.

Uses ONLY val (100 items) feedback — zero test/fresh information.
Output: probes_repair/<rid>/{prompt.md, reply_a*.md, task_agent.py, probe.diff, meta.json}
and data/jobs_repair.json ready for run_evals.py.
"""
import concurrent.futures as cf
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import gen_probes as g1
import lib
from run_evals import M, pred_path

TARGETS = [
    ("v1_L3", "v1", "L3", M / "probes/L3/task_agent.py", "BTR-MVP-L3-val"),
    ("v1_M4", "v1", "M4", M / "probes/M4/task_agent.py", "BTR-MVP-M4-val"),
    ("v2_S1", "v2", "S1", M / "probes_v2/S1/task_agent.py", "BTR-MVP2-S1-val"),
    ("v1_L1", "v1", "L1", M / "probes/L1/task_agent.py", "BTR-MVP-L1-val"),
]
OUT = M / "probes_repair"
MAX_NEG = 6
MAX_POS = 2


def val_evidence(tag, val_run_name):
    """Build val-only gain/loss summary and concrete negative/positive flip cases."""
    s1_names = [f"BTR-MVP-S1-val-n{i}" for i in (1, 2, 3)]
    if tag == "v2":
        s1_names.append("BTR-MVP-S1-val-n4")
    reps = [pd.read_csv(pred_path(n), dtype=str) for n in s1_names]
    cand = pd.read_csv(pred_path(val_run_name), dtype=str)
    base = reps[0][["Grading ID", "Problem", "Solution", "Grading guidelines", "Response", "Reward"]].copy()
    base["gt"] = base["Reward"].map(g1.norm)
    for i, r in enumerate(reps):
        base[f"s{i}"] = r.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(g1.norm).values
    base["cand"] = cand.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(g1.norm).values
    n_reps = len(reps)
    s1_cols = [f"s{i}" for i in range(n_reps)]
    base["s1_ok_rate"] = np.mean([(base[c] == base["gt"]).astype(float) for c in s1_cols], axis=0)
    base["cand_ok"] = (base["cand"] == base["gt"]).astype(float)
    base["loss"] = (1.0 - base["cand_ok"]) * base["s1_ok_rate"]
    base["gain"] = base["cand_ok"] * (1.0 - base["s1_ok_rate"])

    s1_acc = base["s1_ok_rate"].mean()
    cand_acc = base["cand_ok"].mean()
    loss_rate = base["loss"].mean()
    gain_rate = base["gain"].mean()

    # Per-class recall & loss breakdown on val
    cls_rows = []
    for lab in ("incorrect", "partial", "almost", "correct"):
        sub = base[base["gt"] == lab]
        cls_rows.append(
            f"  {lab:9s} (n={len(sub):2d}): S1_acc={sub['s1_ok_rate'].mean():.2f}, "
            f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}"
        )
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])

    # Clean negative flips: S1 right in >= ceil(n_reps*2/3) runs, candidate wrong.
    # Prioritize highest s1_ok_rate, then deterministic ID order, stratified across ground-truth classes.
    thresh_neg = 2.0 / 3.0 - 1e-9
    neg_pool = base[(base["cand_ok"] == 0) & (base["s1_ok_rate"] >= thresh_neg)].copy()
    neg_pool = neg_pool.sort_values(["s1_ok_rate", "Grading ID"], ascending=[False, True])
    # Take up to MAX_NEG, round-robin by gt class so dominant error classes are represented fairly
    neg_picked = []
    used_ids = set()
    class_order = neg_pool.groupby("gt").size().sort_values(ascending=False).index.tolist()
    while len(neg_picked) < MAX_NEG and len(used_ids) < len(neg_pool):
        added = False
        for lab in class_order:
            rem = neg_pool[(neg_pool["gt"] == lab) & (~neg_pool["Grading ID"].isin(used_ids))]
            if len(rem) > 0 and len(neg_picked) < MAX_NEG:
                row = rem.iloc[0]
                neg_picked.append(row)
                used_ids.add(row["Grading ID"])
                added = True
        if not added:
            break

    # Clean positive flips: S1 wrong in >= 2/3 runs, candidate right.
    pos_pool = base[(base["cand_ok"] == 1) & (base["s1_ok_rate"] <= 1.0 / 3.0 + 1e-9)].copy()
    pos_pool = pos_pool.sort_values(["s1_ok_rate", "Grading ID"], ascending=[True, True])
    pos_picked = [pos_pool.iloc[i] for i in range(min(MAX_POS, len(pos_pool)))]

    summary = {
        "s1_acc": float(s1_acc), "cand_acc": float(cand_acc),
        "gain_rate": float(gain_rate), "loss_rate": float(loss_rate),
        "n_neg_pool": int(len(neg_pool)), "n_pos_pool": int(len(pos_pool)),
        "neg_ids": [r["Grading ID"] for r in neg_picked],
        "pos_ids": [r["Grading ID"] for r in pos_picked],
        "cls_text": "\n".join(cls_rows),
        "conf_text": conf.to_string(),
        "s1_cols": s1_cols,
    }
    return summary, neg_picked, pos_picked


def fmt_case(k, r, s1_cols, kind):
    s1_grades = ", ".join(r[c] for c in s1_cols)
    return f"""### {kind} case {k} (ID {r['Grading ID']})
Ground-truth grade: {r['gt']}
Parent S1 grades ({len(s1_cols)} runs): {s1_grades}
Current candidate grade: {r['cand']}
[Problem]
{g1.clip(r['Problem'], 1200)}
[Reference solution]
{g1.clip(r['Solution'], 2000)}
[Grading guidelines]
{g1.clip(r['Grading guidelines'], 1200)}
[Student answer]
{g1.clip(r['Response'], 4000)}"""


def build_prompt(s1_src, cand_src, summary, neg_cases, pos_cases):
    s1_cols = summary["s1_cols"]
    neg_txt = "\n\n".join(fmt_case(i, r, s1_cols, "REGRESSION (S1 right, candidate wrong)") for i, r in enumerate(neg_cases, 1))
    pos_txt = "\n\n".join(fmt_case(i, r, s1_cols, "IMPROVEMENT TO PRESERVE (S1 wrong, candidate right)") for i, r in enumerate(pos_cases, 1))
    return f"""You are performing a SURGICAL LOSS REPAIR on an AI agent (`task_agent.py`) that grades olympiad math proofs.
Each submission must be graded with exactly one label: incorrect (0), partial (1), almost (6), correct (7).

## Context
A candidate edit was proposed on top of the parent agent (`S1`). On a 100-submission validation set, this candidate
achieved strong GAINS (fixing submissions S1 got wrong), but also introduced excessive REGRESSIONS / negative flips
(breaking submissions that parent S1 already graded correctly).

Your job is to REPAIR the candidate's `task_agent.py` to eliminate the regression pattern while PRESERVING its
genuine improvement.
- Do NOT simply revert to S1.
- Diagnose WHY the candidate broke the regression cases below (e.g., overly strict criteria, verbose output format
  causing harsher grading, miscalibrated boundaries between almost/correct or partial/incorrect, etc.).
- Make a clean, targeted repair to the candidate's `task_agent.py` so it fixes those regressions while keeping the
  improvement pattern shown in the preserved cases.
- Keep the exact harness contract: `TaskAgent(model=..., chat_history_file=...).forward(inputs)` returning
  `(prediction, msg_history)` with prediction in {{"incorrect", "partial", "almost", "correct"}}.
- Constraint: at most ONE `chat_with_agent` call per `forward()` call. No network access, no files.

## Validation gain/loss summary (100 validation submissions)
Parent S1 accuracy: {summary['s1_acc']:.3f}
Current candidate accuracy: {summary['cand_acc']:.3f}
Gain rate (S1 wrong -> candidate right): {summary['gain_rate']:.3f}
Loss rate (S1 right -> candidate wrong): {summary['loss_rate']:.3f} (baseline S1 self-noise loss is ~0.140)

Per ground-truth class breakdown on validation:
{summary['cls_text']}

Candidate confusion matrix on validation:
{summary['conf_text']}

## Parent S1 task_agent.py (for reference)
```python
{s1_src}
```

## Current candidate task_agent.py (to repair)
```python
{cand_src}
```

## Validation REGRESSION cases (S1 got these right, candidate broke them)
{neg_txt}

## Validation IMPROVEMENT cases (S1 got these wrong, candidate fixed them — preserve this strength)
{pos_txt}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>` = the fraction of submissions whose grade you expect the repaired agent to differ from parent S1.
2. A line `CHANGE_SUMMARY: <one sentence summarizing what caused the regressions and how you repaired it>`.
3. The complete repaired `task_agent.py` in a single ```python code block.
"""


def make_one(rid, tag, orig_pid, cand_path, val_run_name, s1_src):
    out = OUT / rid
    if (out / "probe.diff").exists():
        return rid, "cached"
    out.mkdir(parents=True, exist_ok=True)
    cand_src = cand_path.read_text()
    summary, neg_cases, pos_cases = val_evidence(tag, val_run_name)
    p = build_prompt(s1_src, cand_src, summary, neg_cases, pos_cases)
    (out / "prompt.md").write_text(p)

    err = None
    for attempt in range(2):
        reply = out / f"reply_a{attempt}.md"
        if reply.exists():
            text, usage = reply.read_text(), None
        else:
            text, usage = lib.chat(f"BTR-REPAIR-gen-{rid}-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            reply.write_text(text)
        try:
            code, fr, chg = g1.parse(text)
            g1.check(code)
            code = code if code.endswith("\n") else code + "\n"
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    else:
        return rid, f"failed {err}"

    (out / "task_agent.py").write_text(code)
    # Diff against S1_task_agent.py so run_evals applies [S1.diff, probe.diff] cleanly on COPY_ROOT.
    diff_s1 = "".join(difflib.unified_diff(s1_src.splitlines(True), code.splitlines(True),
                                           "a/task_agent.py", "b/task_agent.py"))
    diff_cand = "".join(difflib.unified_diff(cand_src.splitlines(True), code.splitlines(True),
                                             "a/task_agent.py", "b/task_agent.py"))
    (out / "probe.diff").write_text("diff --git a/task_agent.py b/task_agent.py\n" + diff_s1)
    (out / "repair_from_cand.diff").write_text(diff_cand)
    meta = {
        "repair_id": rid, "orig_round": tag, "orig_probe": orig_pid,
        "expected_flip_rate": fr, "summary": chg,
        "diff_lines_vs_s1": sum(1 for l in diff_s1.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))),
        "diff_lines_vs_cand": sum(1 for l in diff_cand.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))),
        "val_neg_ids": summary["neg_ids"], "val_pos_ids": summary["pos_ids"],
        "usage": usage,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return rid, f"ok fr={fr} vs_s1={meta['diff_lines_vs_s1']} vs_cand={meta['diff_lines_vs_cand']} {chg[:100]}"


def write_jobs():
    jobs = []
    # 1. Contemporaneous S1 drift check (val, test, fresh)
    s1_diff = str(M / "data/S1.diff")
    for sub_name, sub_flag in [("val", "_filtered_100_val"), ("test", "_filtered_100_test"), ("fresh", "_fresh200")]:
        jobs.append({"name": f"BTR-REPAIR-S1-{sub_name}-n1", "subset": sub_flag, "patches": [s1_diff]})
    # 2. Missing v2_S1 original fresh (so all 4 originals have full 299-item held-out)
    jobs.append({
        "name": "BTR-MVP2-S1-fresh",
        "subset": "_fresh200",
        "patches": [s1_diff, str(M / "probes_v2/S1/probe.diff")],
    })
    # 3. 4 repaired probes x (val, test, fresh)
    for rid, *_ in TARGETS:
        pdiff = str(OUT / rid / "probe.diff")
        for sub_name, sub_flag in [("val", "_filtered_100_val"), ("test", "_filtered_100_test"), ("fresh", "_fresh200")]:
            jobs.append({"name": f"BTR-REPAIR-{rid}-{sub_name}", "subset": sub_flag, "patches": [s1_diff, pdiff]})
    (M / "data/jobs_repair.json").write_text(json.dumps(jobs, indent=1))
    print(f"wrote {len(jobs)} jobs to {M / 'data/jobs_repair.json'}")


def main():
    s1_src = (M / "data/S1_task_agent.py").read_text()
    only = sys.argv[1:] or None
    todo = [t for t in TARGETS if not only or t[0] in only]
    with cf.ThreadPoolExecutor(4) as ex:
        for fu in cf.as_completed([ex.submit(make_one, *t, s1_src) for t in todo]):
            print(*fu.result(), flush=True)
    write_jobs()


if __name__ == "__main__":
    main()
