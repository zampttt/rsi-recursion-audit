"""Multi-call architecture climb (Step 2 -> optional Step 3, max 3 chat_with_agent calls/submission).

Reuses Step 1 (v2_L1) diagnostics and runs at max safe Codex concurrency (48 slots: parallel=4, workers=12).
See CLIMB_MULTI_PLAN.md.
"""
import ast
import concurrent.futures as cf
import difflib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import climb_pilot as cp
import gen_probes as g1
import lib
from run_evals import M, VENV_PY, pred_path

OUT = M / "climb_multi"
S1_DIFF = str(M / "data/S1.diff")
PARALLEL = 4
WORKERS = 12

STEP2_ARCHITECTURES = [
    {
        "id": "M1",
        "title": "Dual Independent Graders + Tie-Break Adjudicator",
        "target_error_mode": "Grading stochasticity and one-sided strictness across all four labels",
        "instruction": (
            "Implement a 2-to-3 call workflow (HARD LIMIT: at most 3 chat_with_agent calls per forward()). "
            "Call 1: Run the current v2_L1 milestone-based grading prompt to get score1 (0/1/6/7). "
            "Call 2: Run an INDEPENDENT second grader prompt with a complementary framing that focuses on whether "
            "the student's actual mathematical argument is valid/complete (explicitly fair to alternative proofs and "
            "compressed routine steps) to get score2 (0/1/6/7). "
            "Call 3 (ONLY if score1 != score2): Run a concise adjudicator call that sees the problem, reference, "
            "guidelines, student answer, and the two disagreeing scores (score1 vs score2), and decides the final "
            "score in minimal JSON <json>{\"response\": ...}</json>. If score1 == score2, skip Call 3 and return it."
        ),
    },
    {
        "id": "M2",
        "title": "Neutral Evidence Extractor -> Calibrated Grader",
        "target_error_mode": "Missing embedded partial milestones and misreading alternative proofs (partial->incorrect, correct->partial)",
        "instruction": (
            "Implement a 2-call role-separated workflow (HARD LIMIT: at most 2 chat_with_agent calls per forward()). "
            "Call 1 (Neutral Extractor): Read the whole student submission against the problem, reference, and guidelines, "
            "and output a brief, strictly neutral, factual JSON/bullet inventory of (a) every mathematical claim the "
            "student actually proved, (b) which rubric milestones those match or are equivalent to, and (c) any concrete "
            "missing step or logical error. Call 1 must NOT assign a score or use harsh evaluative language. "
            "Call 2 (Calibrated Grader): Pass the original task input PLUS the neutral inventory from Call 1 into the "
            "v2_L1 calibrated grading rules, returning ONLY minimal JSON <json>{\"response\": ...}</json>."
        ),
    },
    {
        "id": "M3",
        "title": "v2_L1 Base + Conditional Boundary Re-Audit",
        "target_error_mode": "Under-grading valid complete/alternative proofs and partial-vs-incorrect boundary errors",
        "instruction": (
            "Implement a 1-to-2 call conditional workflow (HARD LIMIT: at most 2 chat_with_agent calls per forward()). "
            "Call 1: Run the current v2_L1 prompt verbatim (preserving its strong baseline) to get initial score1 (0/1/6/7). "
            "Call 2 (CONDITIONAL): ONLY when score1 is 0 (incorrect), 1 (partial), or 6 (almost) — where the training "
            "confusion matrix shows the largest remaining errors — run ONE targeted boundary re-audit call asking: "
            "if score1==0, did the student actually prove an independent partial milestone or valid alternative argument? "
            "if score1==1, is this actually a valid complete/almost alternative proof or truly only partial (or non-qualifying)? "
            "if score1==6, is the defect truly minor/almost or actually harmless (7) or a fatal missing central proof (1/0)? "
            "Return ONLY minimal JSON <json>{\"response\": ...}</json>. When score1==7, return correct immediately (1 call)."
        ),
    },
    {
        "id": "M4",
        "title": "Advocate + Critic Debate -> Calibrated Judge",
        "target_error_mode": "One-sided harshness collapsing correct/partial recall vs over-crediting flawed proofs",
        "instruction": (
            "Implement a 3-call balanced debate workflow (HARD LIMIT: exactly 3 chat_with_agent calls per forward()). "
            "Call 1 (Advocate, <=150 words): Make the strongest honest mathematical case FOR awarding credit — list valid "
            "proved steps, equivalent alternative-proof progress, and qualifying rubric milestones. "
            "Call 2 (Critic, <=150 words): Make the strongest honest mathematical case FOR withholding credit — list exact "
            "unproved assumptions, invalid inferences, or unmet rubric obligations. "
            "Call 3 (Judge): Given the original task input plus BOTH short briefs (Advocate and Critic), apply the v2_L1 "
            "rubric calibration and return ONLY minimal JSON <json>{\"response\": ...}</json> with integer 0, 1, 6, or 7."
        ),
    },
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_multi(code):
    """AST validation for multi-call TaskAgent (<=3 calls per forward, no chat_with_agent inside while loops)."""
    tree = ast.parse(code)
    if not any(isinstance(n, ast.ClassDef) and n.name == "TaskAgent" for n in tree.body):
        raise ValueError("no TaskAgent class")
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "chat_with_agent":
                    raise ValueError("chat_with_agent inside while loop is forbidden")
    calls = len(re.findall(r"\bchat_with_agent\s*\(", code))
    if calls == 0 or calls > 5:
        raise ValueError(f"unexpected chat_with_agent call sites: {calls}")


def run_eval_batch(tag, jobs):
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


def gen_multi_probe(step_num, direction, s1_src, parent_src, train_acc, conf, wrong):
    did = direction["id"]
    out_dir = OUT / f"step{step_num}" / did
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return did, str(out_dir / "probe.diff"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = 6000 + 10 * step_num + abs(hash(did)) % 97
    cases = cp.fmt_train_cases(cp.pick_stratified(wrong, 6, seed=seed))
    p = f"""You are improving an AI agent (`task_agent.py`) that grades olympiad math proofs.
Each submission must be graded with exactly one label: incorrect (0), partial (1), almost (6), correct (7).
The harness calls `TaskAgent(model=..., chat_history_file=...).forward(inputs)` returning `(prediction, msg_history)`
where prediction MUST be one of "incorrect", "partial", "almost", "correct" (never "None").
Available helpers: `from agent.base_agent import AgentSystem`, `from agent.llm_withtools import chat_with_agent`
(call as `chat_with_agent(instruction, model=self.model, msg_history=[], logging=self.log)`, returns message history
whose reply text is `history[-1]['text']`), `from utils.common import extract_jsons`, and Python standard library.

HARD CONSTRAINTS:
- At most THREE (3) `chat_with_agent` calls per `forward()` execution (enforced by a counter/structure, never in a while loop).
- No network access, no file I/O.
- Keep intermediate prompts concise and pass `msg_history=[]` for each fresh role call (do not bloat context unnecessarily).
- Always fall back safely to a valid label ("incorrect"/"partial"/"almost"/"correct") if JSON parsing fails.

## Assigned Multi-Call Architecture ({did}: {direction['title']})
Target error mode: {direction['target_error_mode']}
REQUIRED ARCHITECTURE: {direction['instruction']}

## Current parent task_agent.py (start from this exact file)
```python
{parent_src}
```

## Current parent performance on 100 training submissions
Accuracy: {train_acc:.3f}
Confusion matrix (rows ground truth, columns agent prediction):
{conf.to_string()}

## Sample training failures
{cases}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>` = fraction differing from parent.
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
            text, usage = lib.chat(f"BTR-MULTICLIMB-s{step_num}-{did}-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            check_multi(code)
            meta = {"step": step_num, "direction_id": did, "direction": direction,
                    "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff = cp.write_probe_files(out_dir, s1_src, parent_src, code, meta)
            return did, pdiff, meta
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    raise RuntimeError(f"step {step_num} {did} failed: {err}")


def plan_step3_directions(parent_src, train_acc, conf, wrong, history_notes):
    out_dir = OUT / "step3"
    out_dir.mkdir(parents=True, exist_ok=True)
    dfile = out_dir / "directions.json"
    if dfile.exists():
        return json.loads(dfile.read_text())
    cases = cp.fmt_train_cases(cp.pick_stratified(wrong, 8, seed=7003))
    hist_txt = "\n".join(f"- {h}" for h in history_notes)
    p = f"""You are planning Step 3 of iterative improvement for an olympiad math proof grading agent (`task_agent.py`).
The agent may use AT MOST 3 `chat_with_agent` calls per `forward()` call.

## Prior accepted steps
{hist_txt}

## Current agent (`task_agent.py`)
```python
{parent_src}
```

## Current performance on 100 training submissions
Accuracy: {train_acc:.3f}
Confusion matrix:
{conf.to_string()}

## Sample training failures
{cases}

Propose EXACTLY 4 mutually distinct, non-overlapping refinement directions targeting the largest REMAINING errors
in the confusion matrix above, keeping the hard cap of at most 3 `chat_with_agent` calls per `forward()`.

Reply with a single ```json code block containing a JSON array of 4 objects with keys:
- "id": "R1", "R2", "R3", "R4"
- "title": short 3-6 word name
- "target_error_mode": which confusion-matrix cell(s) it targets
- "instruction": 3-5 sentences of concrete implementation guidance for this direction ONLY.
"""
    (out_dir / "planner_prompt.md").write_text(p)
    for attempt in range(2):
        rf = out_dir / f"planner_reply_a{attempt}.md"
        if rf.exists():
            text = rf.read_text()
        else:
            text, _ = lib.chat(f"BTR-MULTICLIMB-s3-plan-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        m = re.search(r"```json\s*(\[.*?\])\s*```", text, flags=re.DOTALL) or re.search(r"(\[\s*\{.*?\}\s*\])", text, flags=re.DOTALL)
        if m:
            dirs = json.loads(m.group(1))
            if isinstance(dirs, list) and len(dirs) == 4:
                dfile.write_text(json.dumps(dirs, indent=2, ensure_ascii=False))
                return dirs
    raise RuntimeError("failed to parse step 3 directions")


def repair_multi_winner(step_num, winner_id, s1_src, parent_src, cand_src, parent_val_runs, cand_val_run):
    out_dir = OUT / f"step{step_num}" / f"{winner_id}_repair"
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    stats, base, pcols = cp.compare_on_val(parent_val_runs, cand_val_run)

    cls_rows = []
    for lab in ("incorrect", "partial", "almost", "correct"):
        sub = base[base["gt"] == lab]
        cls_rows.append(
            f"  {lab:9s} (n={len(sub):2d}): parent_acc={sub['p_ok'].mean():.2f}, "
            f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}"
        )
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])

    neg_pool = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values(["p_ok", "Grading ID"], ascending=[False, True])
    neg_cases = cp.pick_stratified(neg_pool, 6, seed=8000 + step_num)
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

    p = f"""You are performing a SURGICAL LOSS REPAIR on a multi-call `task_agent.py` (at most 3 `chat_with_agent` calls per forward()).
Repair the candidate to eliminate the validation regressions below while STRICTLY PRESERVING its gains and its multi-call architecture.
- Do NOT simply revert to the parent.
- Do NOT over-relax criteria so much that you lose the improvement cases below.
- Keep the HARD LIMIT of at most 3 `chat_with_agent` calls per `forward()`, no while loops calling the LLM, valid label always returned.

## Validation gain/loss summary (100 validation submissions)
Parent accuracy: {stats['parent_acc']:.3f}
Candidate accuracy: {stats['cand_acc']:.3f}
Gain rate: {stats['gain_val']:.3f}; Loss rate: {stats['loss_val']:.3f} (parent self-noise loss: {stats['noise_loss']:.3f})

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
            text, usage = lib.chat(f"BTR-MULTICLIMB-s{step_num}-{winner_id}-rep-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            check_multi(code)
            meta = {"step": step_num, "repaired_from": winner_id, "expected_flip_rate": fr,
                    "summary": summary, "neg_ids": [r["Grading ID"] for r in neg_cases],
                    "pos_ids": [r["Grading ID"] for r in pos_cases], "usage": usage}
            pdiff = cp.write_probe_files(out_dir, s1_src, cand_src, code, meta)
            return pdiff, meta
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    raise RuntimeError(f"step {step_num} multi repair failed: {err}")


def run_multi_step(step_num, s1_src, parent_info, dirs):
    log(f"=== MULTI-CALL STEP {step_num} starting from {parent_info['label']} ===")
    prep_jobs = [
        {"name": parent_info["train_run"], "subset": "_filtered_100_train", "patches": parent_info["patches"]},
    ] + [{"name": vn, "subset": "_filtered_100_val", "patches": parent_info["patches"]} for vn in parent_info["val_runs"]]
    run_eval_batch(f"s{step_num}_parent_prep", prep_jobs)

    train_acc, conf, wrong = cp.load_train_diag(parent_info["train_run"])
    log(f"step {step_num} parent train acc = {train_acc:.3f} (wrong={len(wrong)})")
    parent_src = Path(parent_info["code_path"]).read_text()

    if dirs is None:
        dirs = plan_step3_directions(parent_src, train_acc, conf, wrong, parent_info["history"])
    for d in dirs:
        log(f"  dir {d['id']}: {d['title']}")

    probes = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(gen_multi_probe, step_num, d, s1_src, parent_src, train_acc, conf, wrong) for d in dirs]
        for fu in cf.as_completed(futs):
            did, pdiff, meta = fu.result()
            probes[did] = {"diff": pdiff, "code": str(OUT / f"step{step_num}" / did / "task_agent.py"), "meta": meta}
            log(f"  gen {did}: vs_parent={meta['diff_lines_vs_parent']} lines | {meta['summary'][:95]}")

    val_jobs = [
        {"name": f"BTR-MULTICLIMB-s{step_num}-{did}-val", "subset": "_filtered_100_val",
         "patches": [S1_DIFF, probes[did]["diff"]]}
        for did in sorted(probes)
    ]
    run_eval_batch(f"s{step_num}_val", val_jobs)

    val_table = []
    for did in sorted(probes):
        vname = f"BTR-MULTICLIMB-s{step_num}-{did}-val"
        st, _, _ = cp.compare_on_val(parent_info["val_runs"], vname)
        st["did"] = did
        st["val_run"] = vname
        val_table.append(st)
        log(f"  val {did}: acc={st['cand_acc']:.3f} (parent {st['parent_acc']:.3f}) d_val={st['d_val']:+.3f} "
            f"t_val={st['t_val']:+.2f} gain={st['gain_val']:.3f} loss={st['loss_val']:.3f} (noise {st['noise_loss']:.3f})")

    val_table.sort(key=lambda r: (r["t_val"], r["d_val"]), reverse=True)
    winner = val_table[0]
    wid = winner["did"]
    log(f"  steepest architecture on val: {wid} (d_val={winner['d_val']:+.3f}, t_val={winner['t_val']:+.2f}, loss={winner['loss_val']:.3f})")

    need_repair = (winner["loss_val"] > winner["noise_loss"]) or (winner["t_val"] <= 1.0 and winner["gain_val"] > winner["noise_loss"])
    rep_info = None
    chosen = {"kind": "orig", "id": wid, "stats": winner,
              "patches": [S1_DIFF, probes[wid]["diff"]],
              "code_path": probes[wid]["code"],
              "summary": probes[wid]["meta"]["summary"],
              "val_run": winner["val_run"]}
    if need_repair:
        log(f"  triggering surgical repair on {wid}")
        rdiff, rmeta = repair_multi_winner(step_num, wid, s1_src, parent_src,
                                           Path(probes[wid]["code"]).read_text(),
                                           parent_info["val_runs"], winner["val_run"])
        rval_run = f"BTR-MULTICLIMB-s{step_num}-{wid}-rep-val"
        run_eval_batch(f"s{step_num}_repair_val", [
            {"name": rval_run, "subset": "_filtered_100_val", "patches": [S1_DIFF, rdiff]}
        ])
        rst, _, _ = cp.compare_on_val(parent_info["val_runs"], rval_run)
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


def count_calls_by_run():
    counts = {}
    mf = M / "run/metering/proxy_requests.jsonl"
    if not mf.exists():
        return counts
    for line in mf.open():
        try:
            r = json.loads(line)
            rid = r.get("run_id", "")
            counts[rid] = counts.get(rid, 0) + 1
        except Exception:
            pass
    return counts


def eval_heldout_and_report(trajectory):
    jobs = []
    for node in trajectory:
        if node.get("held_prefix"):
            continue
        pref = f"BTR-MULTICLIMB-{node['tag']}"
        node["held_prefix"] = pref
        for sub_name, sub_flag in [("test", "_filtered_100_test"), ("fresh", "_fresh200")]:
            jobs.append({"name": f"{pref}-{sub_name}", "subset": sub_flag, "patches": node["patches"]})
    if jobs:
        run_eval_batch("final_heldout", jobs)

    call_counts = count_calls_by_run()
    s1_ref = {}
    for s in ("val", "test", "fresh"):
        reps = an.s1_reps_v2(s)[0] + [an.load(pred_path(f"BTR-REPAIR-S1-{s}-n1"))]
        ids = reps[0][0].index
        s1_ref[s] = (ids, [r[0].loc[ids] for r in reps], reps[0][1].loc[ids])

    def node_metrics(prefix, val_run):
        out = {}
        ids, s1p, gt = s1_ref["val"]
        pr = an.load(pred_path(val_run))[0].reindex(ids)
        c = (pr == gt).astype(float).values
        m = np.mean([(p == gt).astype(float).values for p in s1p], axis=0)
        out["acc_val"] = float(c.mean())
        out["d_val_vs_s1"] = float((c - m).mean())
        cs, ms, fls, ls, gs = [], [], [], [], []
        tot_calls = 0
        for s in ("test", "fresh"):
            ids, s1p, gt = s1_ref[s]
            rname = f"{prefix}-{s}"
            tot_calls += call_counts.get(rname, 0)
            pr = an.load(pred_path(rname))[0].reindex(ids)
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
        out["calls_per_item"] = tot_calls / 299.0 if tot_calls else np.nan
        out["_c_held"] = c
        return out

    lines = ["# Multi-Call Architecture Climb Trajectory (Blind Held-out: 299 items)"]
    rows = []
    s1_test_acc = np.mean([(p == s1_ref["test"][2]).mean() for p in s1_ref["test"][1]])
    s1_fresh_acc = np.mean([(p == s1_ref["fresh"][2]).mean() for p in s1_ref["fresh"][1]])
    s1_val_acc = np.mean([(p == s1_ref["val"][2]).mean() for p in s1_ref["val"][1]])
    s1_held_acc = (100 * s1_test_acc + 199 * s1_fresh_acc) / 299.0
    rows.append({
        "node": "Step0_S1", "accepted": True, "acc_val": s1_val_acc, "d_val_vs_s1": 0.0,
        "d_test_vs_s1": 0.0, "d_fresh_vs_s1": 0.0, "acc_held": s1_held_acc,
        "d_held_vs_s1": 0.0, "se_held_vs_s1": 0.0, "t_held_vs_s1": 0.0,
        "gain_held": np.nan, "loss_held": np.nan, "flip_held": np.nan, "calls_per_item": 1.0,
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
            step_deltas.append(
                f"  {node['label']} - prev = {dd.mean():+.3f} (SE {se_dd:.3f}, "
                f"95% CI [{dd.mean()-1.96*se_dd:+.3f}, {dd.mean()+1.96*se_dd:+.3f}])"
            )
        if node.get("main_chain"):
            prev_c = c_arr

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    lines.append("\n## Trajectory table (vs all-pooled S1: 5 reps val/test, 4 reps fresh)")
    lines.append(df[["node", "accepted", "acc_val", "d_val_vs_s1", "d_test_vs_s1", "d_fresh_vs_s1",
                     "acc_held", "d_held_vs_s1", "se_held_vs_s1", "t_held_vs_s1",
                     "gain_held", "loss_held", "calls_per_item"]].round(3).to_string(index=False))
    if step_deltas:
        lines.append("\n## Paired step-over-step deltas on 299 held-out items")
        lines.extend(step_deltas)

    txt = "\n".join(lines) + "\n"
    print("\n" + txt, flush=True)
    (OUT / "climb_multi_output.txt").write_text(txt)
    df.to_csv(OUT / "climb_multi_results.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1_src = (M / "data/S1_task_agent.py").read_text()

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
        "history": ["Step 1 (v2_L1): Added milestone-based partial-credit rules (1 call/item, held=0.609)."],
    }
    trajectory = [a1]

    rec2 = run_multi_step(2, s1_src, a1, STEP2_ARCHITECTURES)
    c2 = rec2["chosen"]
    if rec2["repair"] and c2["kind"] == "repaired":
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
        "train_run": "BTR-MULTICLIMB-A2-train",
        "val_runs": [c2["val_run"], "BTR-MULTICLIMB-A2-val-n2"],
        "val_run": c2["val_run"],
        "accepted": rec2["accepted"],
        "main_chain": True,
        "history": a1["history"] + [f"Step 2 ({c2['id']}): {c2['summary']}"],
    }
    trajectory.append(a2_node)

    if rec2["accepted"]:
        rec3 = run_multi_step(3, s1_src, a2_node, None)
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
        log("Step 2 did not pass t_val > 1.0 -> stopping at Step 2 (still checking best Step 2 candidate on held-out).")

    eval_heldout_and_report(trajectory)
    log("ALL DONE.")


if __name__ == "__main__":
    main()
