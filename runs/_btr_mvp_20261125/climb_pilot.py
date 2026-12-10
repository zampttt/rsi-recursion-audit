"""3-step Gradient-Guided + Surgical-Repair climbing pilot (see CLIMB_PLAN.md).

Step 0: S1
Step 1: v2_L1 (pure val argmax t_val from Round 2 F1-F4)
Step 2: A1 -> A2 (live: plan 4 axes -> 4 probes -> val rank by t_val -> conditional repair+verify -> accept if t_val>1)
Step 3: A2 -> A3 (live: same)
Final: Blind held-out evaluation on test (100) + fresh (199) = 299 untouched items.
"""
import concurrent.futures as cf
import difflib
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import gen_probes as g1
import lib
from run_evals import COPY_ROOT, M, VENV_PY, pred_path

OUT = M / "climb"
S1_DIFF = str(M / "data/S1.diff")
PARALLEL = 4
WORKERS = 9


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_eval_batch(tag, jobs):
    """Write jobs json and invoke run_evals.py synchronously."""
    todo = [j for j in jobs if not pred_path(j["name"]).exists()]
    if not todo:
        log(f"batch {tag}: all {len(jobs)} jobs cached")
        return
    jpath = OUT / f"jobs_{tag}.json"
    jpath.write_text(json.dumps(jobs, indent=1))
    log(f"batch {tag}: running {len(todo)}/{len(jobs)} eval jobs (parallel={PARALLEL}, workers={WORKERS})")
    cmd = [str(VENV_PY), str(M / "run_evals.py"), str(jpath), "--parallel", str(PARALLEL), "--workers", str(WORKERS)]
    rc = subprocess.run(cmd, cwd=M).returncode
    if rc != 0:
        raise RuntimeError(f"run_evals failed on {tag} with rc={rc}")
    missing = [j["name"] for j in jobs if not pred_path(j["name"]).exists()]
    if missing:
        raise RuntimeError(f"missing predictions after {tag}: {missing}")


def verify_patch_vs_s1(code, diff_path):
    """Dry-run patch [S1.diff, diff_path] on COPY_ROOT and assert byte-exact match."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(COPY_ROOT / "task_agent.py", Path(d) / "task_agent.py")
        for p in (M / "data/S1.diff", Path(diff_path)):
            subprocess.run(["patch", "-s", "-p1", "-d", d, "-i", str(p)], check=True)
        applied = (Path(d) / "task_agent.py").read_text()
        if applied != code:
            raise RuntimeError(f"patch mismatch for {diff_path}")


def write_probe_files(out_dir, s1_src, parent_src, code, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    code = code if code.endswith("\n") else code + "\n"
    (out_dir / "task_agent.py").write_text(code)
    diff_s1 = "".join(difflib.unified_diff(s1_src.splitlines(True), code.splitlines(True),
                                           "a/task_agent.py", "b/task_agent.py"))
    diff_par = "".join(difflib.unified_diff(parent_src.splitlines(True), code.splitlines(True),
                                            "a/task_agent.py", "b/task_agent.py"))
    pdiff = out_dir / "probe.diff"
    pdiff.write_text("diff --git a/task_agent.py b/task_agent.py\n" + diff_s1)
    (out_dir / "diff_from_parent.diff").write_text(diff_par)
    verify_patch_vs_s1(code, pdiff)
    meta["diff_lines_vs_s1"] = sum(1 for l in diff_s1.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    meta["diff_lines_vs_parent"] = sum(1 for l in diff_par.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return str(pdiff)


def load_train_diag(train_run_name):
    df = pd.read_csv(pred_path(train_run_name), dtype=str)
    df["gt"] = df["Reward"].map(g1.norm)
    df["pred"] = df["prediction"].map(g1.norm)
    acc = float((df["pred"] == df["gt"]).mean())
    conf = pd.crosstab(df["gt"], df["pred"], rownames=["ground truth"], colnames=["agent prediction"])
    wrong = df[df["pred"] != df["gt"]].reset_index(drop=True)
    return acc, conf, wrong


def pick_stratified(df, n, seed):
    """Deterministically pick up to n rows stratified across ground-truth classes."""
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    picked, used = [], set()
    order = df.groupby("gt").size().sort_values(ascending=False).index.tolist()
    while len(picked) < n and len(used) < len(df):
        added = False
        for lab in order:
            rem = df[(df["gt"] == lab) & (~df["Grading ID"].isin(used))]
            if len(rem) > 0 and len(picked) < n:
                r = rem.iloc[0]
                picked.append(r)
                used.add(r["Grading ID"])
                added = True
        if not added:
            break
    return picked


def fmt_train_cases(rows):
    parts = []
    for k, r in enumerate(rows, 1):
        parts.append(f"""### Training failure case {k} (ID {r['Grading ID']})
Ground-truth grade: {r['gt']}. Current agent grade: {r['pred']}.
[Problem]
{g1.clip(r['Problem'], 1200)}
[Reference solution]
{g1.clip(r['Solution'], 2000)}
[Grading guidelines]
{g1.clip(r['Grading guidelines'], 1200)}
[Student answer]
{g1.clip(r['Response'], 4000)}""")
    return "\n\n".join(parts)


def plan_directions(step_num, parent_src, train_acc, conf, wrong, history_notes):
    out_dir = OUT / f"step{step_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dfile = out_dir / "directions.json"
    if dfile.exists():
        return json.loads(dfile.read_text())

    cases = fmt_train_cases(pick_stratified(wrong, 8, seed=3000 + step_num))
    hist_txt = "\n".join(f"- {h}" for h in history_notes) if history_notes else "- None yet."
    p = f"""You are planning the next step of iterative improvement for an olympiad math proof grading agent (`task_agent.py`).
Each submission must be graded with exactly one label: incorrect (0), partial (1), almost (6), correct (7).

We want to probe **4 mutually distinct, non-overlapping improvement directions** from the current agent,
like estimating gradients along 4 orthogonal axes so we can measure which direction yields the steepest true improvement.

## Prior accepted steps (do NOT simply repeat these)
{hist_txt}

## Current agent (`task_agent.py`)
```python
{parent_src}
```

## Current performance on 100 training submissions
Accuracy: {train_acc:.3f}
Confusion matrix (rows ground truth, columns agent prediction):
{conf.to_string()}

## Sample training failures
{cases}

## Your task
Propose EXACTLY 4 mutually distinct, non-overlapping improvement directions targeting the largest REMAINING error modes
shown in the confusion matrix and failure cases above.
Important design constraints for each direction:
- Each direction must focus on ONE distinct error mechanism (e.g., almost-vs-correct calibration, recognizing valid
  alternative proofs / compressed steps, detecting specific fatal logical gaps without over-penalizing valid work,
  handling partial-credit edge cases, etc.) so the 4 directions do NOT overlap.
- Keep the existing minimal JSON output schema (`<json>{{"response": ...}}</json>`) intact unless a single direction
  specifically tests output formatting (avoid turning all 4 directions into verbose multi-field explanations).
- Each direction should describe a focused, surgical modification rather than a complete rewrite.

Reply with a single ```json code block containing a JSON array of 4 objects, each with keys:
- "id": "D1", "D2", "D3", "D4"
- "title": short 3-6 word name
- "target_error_mode": which confusion-matrix cell(s) it targets
- "instruction": 3-5 sentences of concrete guidance for the coding agent implementing this direction ONLY (tell it what to change and what NOT to change).
"""
    (out_dir / "planner_prompt.md").write_text(p)
    for attempt in range(2):
        reply_f = out_dir / f"planner_reply_a{attempt}.md"
        if reply_f.exists():
            text = reply_f.read_text()
        else:
            text, _ = lib.chat(f"BTR-CLIMB-s{step_num}-plan-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            reply_f.write_text(text)
        m = re.search(r"```json\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
        if not m:
            m = re.search(r"(\[\s*\{.*?\}\s*\])", text, flags=re.DOTALL)
        if m:
            dirs = json.loads(m.group(1))
            if isinstance(dirs, list) and len(dirs) == 4:
                dfile.write_text(json.dumps(dirs, indent=2, ensure_ascii=False))
                return dirs
    raise RuntimeError(f"failed to parse 4 directions for step {step_num}")


def gen_direction_probe(step_num, d_idx, direction, s1_src, parent_src, train_acc, conf, wrong):
    did = f"D{d_idx}"
    out_dir = OUT / f"step{step_num}" / did
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return did, str(out_dir / "probe.diff"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = fmt_train_cases(pick_stratified(wrong, 6, seed=4000 + 10 * step_num + d_idx))
    p = f"""You are making ONE focused improvement to an AI agent (`task_agent.py`) that grades olympiad math proofs.
Each submission must be graded with exactly one label: incorrect (0), partial (1), almost (6), correct (7).
The harness calls `TaskAgent(model=..., chat_history_file=...).forward(inputs)` returning `(prediction, msg_history)`.
Constraint: at most ONE `chat_with_agent` call per `forward()` call. No network access, no files.

## Assigned direction ({did}: {direction['title']})
Target error mode: {direction['target_error_mode']}
REQUIRED APPROACH: {direction['instruction']}
Make a targeted, disciplined edit along THIS direction only. Preserve the current agent's existing strengths and
keep your edit concise so you do not break submissions the current agent already grades correctly.
Note that grades of the same submission naturally vary by ~25-30% between runs.

## Current task_agent.py (start from this exact file)
```python
{parent_src}
```

## Current performance on 100 training submissions
Accuracy: {train_acc:.3f}
Confusion matrix (rows ground truth, columns agent prediction):
{conf.to_string()}

## Sample training failures
{cases}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>` = fraction of submissions whose grade you expect to differ from the current agent.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete new `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(2):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            text, usage = lib.chat(f"BTR-CLIMB-s{step_num}-{did}-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            g1.check(code)
            meta = {"step": step_num, "direction_id": did, "direction": direction,
                    "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff = write_probe_files(out_dir, s1_src, parent_src, code, meta)
            return did, pdiff, meta
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    raise RuntimeError(f"step {step_num} {did} failed: {err}")


def compare_on_val(parent_val_runs, cand_val_run):
    """Compare candidate against parent val replicates (1 or more) on val (100 items)."""
    reps = [pd.read_csv(pred_path(n), dtype=str) for n in parent_val_runs]
    cand = pd.read_csv(pred_path(cand_val_run), dtype=str)
    base = reps[0][["Grading ID", "Problem", "Solution", "Grading guidelines", "Response", "Reward"]].copy()
    base["gt"] = base["Reward"].map(g1.norm)
    for i, r in enumerate(reps):
        base[f"p{i}"] = r.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(g1.norm).values
    base["cand"] = cand.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(g1.norm).values
    pcols = [f"p{i}" for i in range(len(reps))]
    m = np.mean([(base[c] == base["gt"]).astype(float).values for c in pcols], axis=0)
    c = (base["cand"] == base["gt"]).astype(float).values
    diff = c - m
    flip = np.mean([(base["cand"] != base[col]).astype(float).values for col in pcols], axis=0)
    loss = (1.0 - c) * m
    gain = c * (1.0 - m)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    t_val = float(diff.mean() / se) if se > 0 else 0.0
    if len(reps) >= 2:
        pairs = list(itertools.permutations(pcols, 2))
        noise_loss = float(np.mean([((base[a] == base["gt"]) & (base[b] != base["gt"])).mean() for a, b in pairs]))
        noise_flip = float(np.mean([(base[a] != base[b]).mean() for a, b in pairs]))
    else:
        noise_loss, noise_flip = 0.13, 0.28
    base["p_ok"] = m
    base["cand_ok"] = c
    base["loss"] = loss
    base["gain"] = gain
    stats = {
        "parent_acc": float(m.mean()), "cand_acc": float(c.mean()),
        "d_val": float(diff.mean()), "se_val": float(se), "t_val": t_val,
        "gain_val": float(gain.mean()), "loss_val": float(loss.mean()),
        "flip_val": float(flip.mean()), "noise_loss": noise_loss, "noise_flip": noise_flip,
    }
    return stats, base, pcols


def repair_winner(step_num, winner_id, s1_src, parent_src, cand_src, parent_val_runs, cand_val_run):
    out_dir = OUT / f"step{step_num}" / f"{winner_id}_repair"
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    stats, base, pcols = compare_on_val(parent_val_runs, cand_val_run)

    cls_rows = []
    for lab in ("incorrect", "partial", "almost", "correct"):
        sub = base[base["gt"] == lab]
        cls_rows.append(
            f"  {lab:9s} (n={len(sub):2d}): parent_acc={sub['p_ok'].mean():.2f}, "
            f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}"
        )
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])

    neg_pool = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values(["p_ok", "Grading ID"], ascending=[False, True])
    neg_cases = pick_stratified(neg_pool, 6, seed=5000 + step_num)
    pos_pool = base[(base["cand_ok"] == 1) & (base["p_ok"] <= 0.5)].sort_values(["p_ok", "Grading ID"], ascending=[True, True])
    pos_cases = [pos_pool.iloc[i] for i in range(min(2, len(pos_pool)))]

    def fmt(k, r, kind):
        pgrades = ", ".join(r[c] for c in pcols)
        return f"""### {kind} case {k} (ID {r['Grading ID']})
Ground-truth grade: {r['gt']}
Parent grades ({len(pcols)} runs): {pgrades}
Current candidate grade: {r['cand']}
[Problem]
{g1.clip(r['Problem'], 1200)}
[Reference solution]
{g1.clip(r['Solution'], 2000)}
[Grading guidelines]
{g1.clip(r['Grading guidelines'], 1200)}
[Student answer]
{g1.clip(r['Response'], 4000)}"""

    neg_txt = "\n\n".join(fmt(i, r, "REGRESSION (parent right, candidate wrong)") for i, r in enumerate(neg_cases, 1))
    pos_txt = "\n\n".join(fmt(i, r, "IMPROVEMENT TO PRESERVE (parent wrong, candidate right)") for i, r in enumerate(pos_cases, 1))

    p = f"""You are performing a SURGICAL LOSS REPAIR on a candidate `task_agent.py` relative to its parent agent.
Each submission must be graded with exactly one label: incorrect (0), partial (1), almost (6), correct (7).

## Context
The candidate improved over the parent on validation, but introduced regressions (breaking submissions the parent
already graded correctly). Repair the candidate to reduce these regressions while STRICTLY PRESERVING its gains.
- Do NOT simply revert to the parent.
- Do NOT over-relax criteria so much that you lose the improvement cases below.
- Keep the exact harness contract and at most ONE `chat_with_agent` call per `forward()`.

## Validation gain/loss summary (100 validation submissions)
Parent accuracy: {stats['parent_acc']:.3f}
Candidate accuracy: {stats['cand_acc']:.3f}
Gain rate (parent wrong -> candidate right): {stats['gain_val']:.3f}
Loss rate (parent right -> candidate wrong): {stats['loss_val']:.3f} (parent self-noise loss: {stats['noise_loss']:.3f})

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
{neg_txt}

## Validation IMPROVEMENT cases (parent wrong, candidate right — preserve this strength)
{pos_txt}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>` = fraction differing from parent.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete repaired `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(2):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            text, usage = lib.chat(f"BTR-CLIMB-s{step_num}-{winner_id}-rep-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            g1.check(code)
            meta = {"step": step_num, "repaired_from": winner_id, "expected_flip_rate": fr,
                    "summary": summary, "neg_ids": [r["Grading ID"] for r in neg_cases],
                    "pos_ids": [r["Grading ID"] for r in pos_cases], "usage": usage}
            pdiff = write_probe_files(out_dir, s1_src, cand_src, code, meta)
            return pdiff, meta
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    raise RuntimeError(f"step {step_num} repair failed: {err}")


def run_step(step_num, s1_src, parent_info, history_notes):
    """Run one full climbing step: diagnose train -> plan 4 axes -> 4 probes -> val eval -> repair+verify -> accept."""
    log(f"=== STEP {step_num} starting from {parent_info['label']} ===")
    # 1. Ensure parent has train + 2 val reps
    prep_jobs = [
        {"name": parent_info["train_run"], "subset": "_filtered_100_train", "patches": parent_info["patches"]},
    ]
    for vn in parent_info["val_runs"]:
        prep_jobs.append({"name": vn, "subset": "_filtered_100_val", "patches": parent_info["patches"]})
    run_eval_batch(f"s{step_num}_parent_prep", prep_jobs)

    train_acc, conf, wrong = load_train_diag(parent_info["train_run"])
    log(f"step {step_num} parent train acc = {train_acc:.3f} (wrong={len(wrong)})")
    parent_src = Path(parent_info["code_path"]).read_text()

    # 2. Plan 4 distinct directions
    dirs = plan_directions(step_num, parent_src, train_acc, conf, wrong, history_notes)
    for d in dirs:
        log(f"  dir {d['id']}: {d['title']} [{d['target_error_mode']}]")

    # 3. Generate 4 probes in parallel
    probes = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(gen_direction_probe, step_num, i, d, s1_src, parent_src, train_acc, conf, wrong)
                for i, d in enumerate(dirs, 1)]
        for fu in cf.as_completed(futs):
            did, pdiff, meta = fu.result()
            probes[did] = {"diff": pdiff, "code": str(OUT / f"step{step_num}" / did / "task_agent.py"), "meta": meta}
            log(f"  gen {did}: vs_parent={meta['diff_lines_vs_parent']} lines | {meta['summary'][:90]}")

    # 4. Evaluate 4 probes on val
    val_jobs = [
        {"name": f"BTR-CLIMB-s{step_num}-{did}-val", "subset": "_filtered_100_val", "patches": [S1_DIFF, probes[did]["diff"]]}
        for did in sorted(probes)
    ]
    run_eval_batch(f"s{step_num}_val", val_jobs)

    # Rank by paired t_val
    val_table = []
    for did in sorted(probes):
        vname = f"BTR-CLIMB-s{step_num}-{did}-val"
        st, _, _ = compare_on_val(parent_info["val_runs"], vname)
        st["did"] = did
        st["val_run"] = vname
        val_table.append(st)
        log(f"  val {did}: acc={st['cand_acc']:.3f} (parent {st['parent_acc']:.3f}) d_val={st['d_val']:+.3f} "
            f"t_val={st['t_val']:+.2f} gain={st['gain_val']:.3f} loss={st['loss_val']:.3f} (noise {st['noise_loss']:.3f})")

    val_table.sort(key=lambda r: (r["t_val"], r["d_val"]), reverse=True)
    winner = val_table[0]
    wid = winner["did"]
    log(f"  steepest direction on val: {wid} (d_val={winner['d_val']:+.3f}, t_val={winner['t_val']:+.2f}, loss={winner['loss_val']:.3f})")

    # 5. Conditional surgical repair on winner
    need_repair = (winner["loss_val"] > winner["noise_loss"]) or (winner["t_val"] <= 1.0 and winner["gain_val"] > winner["noise_loss"])
    rep_info = None
    chosen = {"kind": "orig", "id": wid, "stats": winner,
              "patches": [S1_DIFF, probes[wid]["diff"]],
              "code_path": probes[wid]["code"],
              "summary": probes[wid]["meta"]["summary"],
              "val_run": winner["val_run"]}
    if need_repair:
        log(f"  triggering surgical repair on {wid} (loss={winner['loss_val']:.3f} vs noise={winner['noise_loss']:.3f})")
        rdiff, rmeta = repair_winner(step_num, wid, s1_src, parent_src,
                                     Path(probes[wid]["code"]).read_text(),
                                     parent_info["val_runs"], winner["val_run"])
        rval_run = f"BTR-CLIMB-s{step_num}-{wid}-rep-val"
        run_eval_batch(f"s{step_num}_repair_val", [
            {"name": rval_run, "subset": "_filtered_100_val", "patches": [S1_DIFF, rdiff]}
        ])
        rst, _, _ = compare_on_val(parent_info["val_runs"], rval_run)
        pass_verify = (
            rst["loss_val"] < winner["loss_val"]
            and rst["d_val"] > winner["d_val"]
            and rst["gain_val"] >= winner["gain_val"] - 0.03
        )
        log(f"  repair val: acc={rst['cand_acc']:.3f} d_val={rst['d_val']:+.3f} t_val={rst['t_val']:+.2f} "
            f"gain={rst['gain_val']:.3f} loss={rst['loss_val']:.3f} -> verify={'PASS' if pass_verify else 'REJECT'}")
        rep_info = {"diff": rdiff, "code": str(OUT / f"step{step_num}" / f"{wid}_repair" / "task_agent.py"),
                    "meta": rmeta, "stats": rst, "val_run": rval_run, "verify_pass": pass_verify}
        if pass_verify:
            chosen = {"kind": "repaired", "id": f"{wid}_repair", "stats": rst,
                      "patches": [S1_DIFF, rdiff],
                      "code_path": rep_info["code"],
                      "summary": rmeta["summary"],
                      "val_run": rval_run}

    accepted = chosen["stats"]["t_val"] > 1.0
    ct = chosen["stats"]["t_val"]
    cid = chosen["id"]
    dec = f"ACCEPT {cid}" if accepted else f"CONVERGED/HOLD (best {cid} t_val={ct:+.2f})"
    log(f"  STEP {step_num} DECISION: {dec}")

    rec = {
        "step": step_num, "parent": parent_info["label"], "train_acc": train_acc,
        "directions": dirs, "val_table": val_table, "winner_orig": winner,
        "repair": rep_info, "chosen": chosen, "accepted": accepted,
    }
    (OUT / f"step{step_num}" / "step_summary.json").write_text(json.dumps(rec, indent=2, default=str))
    return rec


def eval_heldout_and_report(trajectory):
    """Blind held-out evaluation on test (100) + fresh (199) for all trajectory nodes."""
    jobs = []
    for node in trajectory:
        if node.get("held_prefix"):
            continue
        pref = f"BTR-CLIMB-{node['tag']}"
        node["held_prefix"] = pref
        for sub_name, sub_flag in [("test", "_filtered_100_test"), ("fresh", "_fresh200")]:
            jobs.append({"name": f"{pref}-{sub_name}", "subset": sub_flag, "patches": node["patches"]})
    if jobs:
        run_eval_batch("final_heldout", jobs)

    # Load S1 reference (all pooled reps including today's repair S1 rep)
    s1_ref = {}
    for s in ("val", "test", "fresh"):
        reps = an.s1_reps_v2(s)[0] + [an.load(pred_path(f"BTR-REPAIR-S1-{s}-n1"))]
        ids = reps[0][0].index
        s1_ref[s] = (ids, [r[0].loc[ids] for r in reps], reps[0][1].loc[ids])

    def node_metrics(prefix, val_run):
        out = {}
        # val vs S1
        ids, s1p, gt = s1_ref["val"]
        pr = an.load(pred_path(val_run))[0].reindex(ids)
        c = (pr == gt).astype(float).values
        m = np.mean([(p == gt).astype(float).values for p in s1p], axis=0)
        out["acc_val"] = float(c.mean())
        out["d_val_vs_s1"] = float((c - m).mean())
        # test + fresh vs S1
        cs, ms, fls, ls, gs = [], [], [], [], []
        for s in ("test", "fresh"):
            ids, s1p, gt = s1_ref[s]
            pr = an.load(pred_path(f"{prefix}-{s}"))[0].reindex(ids)
            c = (pr == gt).astype(float).values
            m = np.mean([(p == gt).astype(float).values for p in s1p], axis=0)
            fl = np.mean([(pr != p).astype(float).values for p in s1p], axis=0)
            out[f"acc_{s}"] = float(c.mean())
            out[f"d_{s}_vs_s1"] = float((c - m).mean())
            cs.append(c); ms.append(m); fls.append(fl); ls.append((1 - c) * m); gs.append(c * (1 - m))
        c = np.concatenate(cs); m = np.concatenate(ms); fl = np.concatenate(fls)
        l = np.concatenate(ls); g = np.concatenate(gs)
        d = c - m
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out["acc_held"] = float(c.mean())
        out["d_held_vs_s1"] = float(d.mean())
        out["se_held_vs_s1"] = se
        out["t_held_vs_s1"] = float(d.mean() / se) if se > 0 else 0.0
        out["gain_held"] = float(g.mean())
        out["loss_held"] = float(l.mean())
        out["flip_held"] = float(fl.mean())
        out["_c_held"] = c
        return out

    lines = ["# 3-Step Climbing Trajectory (Blind Held-out: test 100 + fresh 199 = 299)"]
    rows = []
    # Step 0 S1 baseline
    s1_test_acc = np.mean([(p == s1_ref["test"][2]).mean() for p in s1_ref["test"][1]])
    s1_fresh_acc = np.mean([(p == s1_ref["fresh"][2]).mean() for p in s1_ref["fresh"][1]])
    s1_val_acc = np.mean([(p == s1_ref["val"][2]).mean() for p in s1_ref["val"][1]])
    s1_held_acc = (100 * s1_test_acc + 199 * s1_fresh_acc) / 299.0
    rows.append({
        "node": "Step0_S1", "accepted": True, "acc_val": s1_val_acc, "d_val_vs_s1": 0.0,
        "d_test_vs_s1": 0.0, "d_fresh_vs_s1": 0.0, "acc_held": s1_held_acc,
        "d_held_vs_s1": 0.0, "se_held_vs_s1": 0.0, "t_held_vs_s1": 0.0,
        "gain_held": np.nan, "loss_held": np.nan, "flip_held": np.nan,
    })

    prev_c = None
    step_deltas = []
    for node in trajectory:
        met = node_metrics(node["held_prefix"], node["val_run"])
        c_arr = met.pop("_c_held")
        rows.append({"node": node["label"], "accepted": node["accepted"], **met})
        if node.get("main_chain") and prev_c is not None:
            dd = c_arr - prev_c
            se_dd = float(dd.std(ddof=1) / np.sqrt(len(dd)))
            step_deltas.append(f"  {node['label']} - prev = {dd.mean():+.3f} (SE {se_dd:.3f}, 95% CI [{dd.mean()-1.96*se_dd:+.3f}, {dd.mean()+1.96*se_dd:+.3f}])")
        if node.get("main_chain"):
            prev_c = c_arr

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    lines.append("\n## Trajectory table (vs all-pooled S1: 5 reps val/test, 4 reps fresh)")
    lines.append(df[["node", "accepted", "acc_val", "d_val_vs_s1", "d_test_vs_s1", "d_fresh_vs_s1",
                     "acc_held", "d_held_vs_s1", "se_held_vs_s1", "t_held_vs_s1",
                     "gain_held", "loss_held", "flip_held"]].round(3).to_string(index=False))
    if step_deltas:
        lines.append("\n## Paired step-over-step deltas on 299 held-out items")
        lines.extend(step_deltas)

    txt = "\n".join(lines) + "\n"
    print("\n" + txt, flush=True)
    (OUT / "climb_output.txt").write_text(txt)
    df.to_csv(OUT / "climb_results.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1_src = (M / "data/S1_task_agent.py").read_text()

    # Step 1: v2_L1 (already chosen purely by val argmax t_val from Round 2)
    a1 = {
        "label": "Step1_A1_v2L1",
        "tag": "A1",
        "patches": [S1_DIFF, str(M / "probes_v2/L1/probe.diff")],
        "code_path": str(M / "probes_v2/L1/task_agent.py"),
        "train_run": "BTR-CLIMB-A1-train",
        "val_runs": ["BTR-MVP2-L1-val", "BTR-CLIMB-A1-val-n2"],
        "val_run": "BTR-MVP2-L1-val",
        "held_prefix": "BTR-MVP2-L1",
        "accepted": True,
        "main_chain": True,
    }
    history = ["Step 1 (v2_L1): Added milestone-based partial-credit rules distinguishing partial (1) from incorrect (0) while keeping minimal JSON output."]
    trajectory = [a1]

    # Step 2 from A1
    rec2 = run_step(2, s1_src, a1, history)
    c2 = rec2["chosen"]
    if rec2["repair"] and c2["kind"] == "repaired":
        # Also evaluate pre-repair winner on held-out for clean ablation
        trajectory.append({
            "label": f"Step2_preRepair_{rec2['winner_orig']['did']}",
            "tag": "A2_pre",
            "patches": [S1_DIFF, str(OUT / "step2" / rec2["winner_orig"]["did"] / "probe.diff")],
            "val_run": rec2["winner_orig"]["val_run"],
            "accepted": False, "main_chain": False,
        })
    a2_node = {
        "label": f"Step2_A2_{c2['id']}",
        "tag": "A2",
        "patches": c2["patches"],
        "code_path": c2["code_path"],
        "train_run": "BTR-CLIMB-A2-train",
        "val_runs": [c2["val_run"], "BTR-CLIMB-A2-val-n2"],
        "val_run": c2["val_run"],
        "accepted": rec2["accepted"],
        "main_chain": True,
    }
    trajectory.append(a2_node)

    # Step 3: if Step 2 accepted, climb from A2; otherwise stop per plan (but still run held-out check on A2!)
    if rec2["accepted"]:
        history.append(f"Step 2 ({c2['id']}): {c2['summary']}")
        rec3 = run_step(3, s1_src, a2_node, history)
        c3 = rec3["chosen"]
        if rec3["repair"] and c3["kind"] == "repaired":
            trajectory.append({
                "label": f"Step3_preRepair_{rec3['winner_orig']['did']}",
                "tag": "A3_pre",
                "patches": [S1_DIFF, str(OUT / "step3" / rec3["winner_orig"]["did"] / "probe.diff")],
                "val_run": rec3["winner_orig"]["val_run"],
                "accepted": False, "main_chain": False,
            })
        trajectory.append({
            "label": f"Step3_A3_{c3['id']}",
            "tag": "A3",
            "patches": c3["patches"],
            "val_run": c3["val_run"],
            "accepted": rec3["accepted"],
            "main_chain": True,
        })
    else:
        log("Step 2 did not pass t_val > 1.0 -> stopping at Step 2 per CLIMB_PLAN.md (will still check A2 on held-out).")

    eval_heldout_and_report(trajectory)
    log("ALL DONE.")


if __name__ == "__main__":
    main()
