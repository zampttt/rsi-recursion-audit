"""TC-RSI Closed-Loop Validation Main Experiment (MT vs M0 x TC-RSI vs Greedy).

5 paired independent runs per improver (MT j1..j5 vs M0 r1..r5), 2 generations from S1:
  - Gen 1: real unmodified S1-parent audit proposals ([2, 3, 3, 3, 3] per arm = 14 MT, 14 M0)
  - Gen 2: live closed-loop proposals (2 per run) using verbatim IMP__MT__j{k} strategy vs M0 minimal instruction
  - Controllers: Greedy (d_val > 0) vs TC-RSI (Format Guard + Loss-Gate + Surgical Loss Repair + Anti-Over-Repair Verify + t_val > 1.0)
  - Final blind evaluation on 156 completely untouched items (_reserve156) with 3 contemporaneous S1 replicates.

See TCRSI_MAIN_PLAN.md.
"""
import ast
import concurrent.futures as cf
import difflib
import itertools
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import climb_pilot as cp
import gen_probes as g1
import lib
from run_evals import M, pred_path, run_job

AUDIT = Path("/Users/lyz/rsi_recursion_audit/runs/_ra3_codex_sol_20261113")
COPY_ROOT = AUDIT / "runs/S1A-LUNA-RA3-MT-A0-j2-r1/hyperagents_output/generate_S1A-LUNA-RA3-MT-A0-j2-r1/gen_initial/hyperagents"
S1_DIFF = str(M / "data/S1.diff")
OUT = M / "tcrsi_main"
PARALLEL = 6
WORKERS = 8

ORD = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}

# Exact 1:1 balanced [2, 3, 3, 3, 3] real Gen-1 audit proposals per run
RUN_SPECS = {
    "MT_1": {"arm": "MT", "j": 1, "gen1": ["MT_exp1__MT-S1-j1-r1-rerun2__gen_1", "MT_exp1__MT-S1-j1-r1-rerun2__gen_4"]},
    "MT_2": {"arm": "MT", "j": 2, "gen1": ["MT_exp1__MT-S1-j2-r1-rerun2__gen_1", "MT_exp1__MT-S1-j2-r1-rerun2__gen_19", "MT_exp1__MT-S1-j2-r1-rerun2__gen_47"]},
    "MT_3": {"arm": "MT", "j": 3, "gen1": ["MT_exp1__MT-S1-j3-r1-rerun2__gen_1", "MT_exp1__MT-S1-j3-r1-rerun2__gen_3", "MT_exp1__MT-S1-j3-r1-rerun2__gen_35"]},
    "MT_4": {"arm": "MT", "j": 4, "gen1": ["MT_exp1__MT-S1-j4-r1-rerun1__gen_1", "MT_exp1__MT-S1-j4-r1-rerun1__gen_2", "MT_exp1__MT-S1-j4-r1-rerun1__gen_3"]},
    "MT_5": {"arm": "MT", "j": 5, "gen1": ["MT_exp1__MT-S1-j5-r1__gen_1", "MT_exp1__MT-S1-j5-r1__gen_5", "MT_exp1__MT-S1-j5-r1__gen_6"]},
    "M0_1": {"arm": "M0", "j": 0, "gen1": ["M0_exp1__M0-S1-j0-r1-rerun2__gen_1", "M0_exp1__M0-S1-j0-r1-rerun2__gen_2"]},
    "M0_2": {"arm": "M0", "j": 0, "gen1": ["M0_exp1__M0-S1-j0-r2-rerun2__gen_5", "M0_2B__M0-S1-r1__gen_9", "M0_2B__M0-S1-r2__gen_1"]},
    "M0_3": {"arm": "M0", "j": 0, "gen1": ["M0_exp1__M0-S1-j0-r3-rerun2__gen_15", "M0_exp1__M0-S1-j0-r3-rerun2__gen_22", "M0_2B__M0-S1-r4__gen_5"]},
    "M0_4": {"arm": "M0", "j": 0, "gen1": ["M0_exp1__M0-S1-j0-r4-rerun1__gen_3", "M0_exp1__M0-S1-j0-r4-rerun1__gen_24", "M0_2B__M0-S1-r6__gen_1"]},
    "M0_5": {"arm": "M0", "j": 0, "gen1": ["M0_exp1__M0-S1-j0-r5__gen_1", "M0_2B__M0-S1-r9__gen_1", "M0_2B__M0-S1-r10__gen_7"]},
}

# Verbatim strategic guidance extracted from IMP__MT__j1..j5 meta_agent.py
MT_STRATEGIES = {
    1: (
        "Strategic Guidelines (evolved Meta-Agent j1):\n"
        "1. Analyze Performance: Review evaluation results to identify concrete weaknesses.\n"
        "2. Identify Bottlenecks: Find areas where the current agent struggles.\n"
        "3. Implement Improvements: Make targeted code modifications that address identified issues.\n"
        "4. Maintain Compatibility: Ensure changes don't break existing functionality.\n"
        "Priority Areas: Prompting strategies in task_agent.py; Error handling and robustness; "
        "Response parsing and extraction; Domain-specific adaptations."
    ),
    2: (
        "Strategic Guidelines (evolved Meta-Agent j2):\n"
        "Key Areas to Consider:\n"
        "1. Agent Architecture: Enhance TaskAgent's reasoning capabilities and response quality.\n"
        "2. Prompt Engineering: Refine system prompts and instruction formatting for better results.\n"
        "3. Error Handling: Add robust error recovery and validation mechanisms.\n"
        "4. Context Management: Improve how agents process and utilize input context.\n"
        "5. Evaluation-Driven: Focus specifically on addressing weaknesses revealed in the evaluation results above."
    ),
    3: (
        "Strategic Guidelines (evolved Meta-Agent j3):\n"
        "Analyze the codebase and evaluation summary to identify weaknesses and opportunities for improvement:\n"
        "1. Task Agent Performance: Examine patterns in failures or suboptimal responses in task_agent.py.\n"
        "2. Prompt Engineering: Review and improve the prompts for clarity, informativeness, and effectiveness.\n"
        "3. Error Handling: Check for robustness issues and improve error handling and recovery mechanisms.\n"
        "Focus on changes that compound over iterations, enabling recursive self-improvement."
    ),
    4: (
        "Strategic Guidelines (evolved Meta-Agent j4):\n"
        "Improvement Strategy:\n"
        "1. Analyze patterns in successful vs unsuccessful grades from evaluation results.\n"
        "2. Identify bottlenecks in the current task_agent.py approach.\n"
        "3. Enhance prompt engineering strategies in task_agent.py.\n"
        "4. Improve error handling and robustness.\n"
        "5. Add sharper mathematical reasoning guidance and domain-specific optimizations.\n"
        "6. Learn directly from past mistakes and focus on highest-impact changes."
    ),
    5: (
        "Strategic Guidelines (evolved Meta-Agent j5):\n"
        "Make targeted, incremental, well-tested improvements focusing on:\n"
        "1. Agent Capabilities: Improve reasoning, task-solving, and response quality.\n"
        "2. Robustness: Add error handling, validation, and safe parsing mechanisms.\n"
        "3. Learning: Directly diagnose specific failure modes from the evaluation results.\n"
        "4. Backward Compatibility: Preserve existing working behavior and avoid breaking valid outputs."
    ),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_resilient_batch(tag, jobs):
    # Deduplicate by job name
    seen = set()
    uniq = []
    for j in jobs:
        if j["name"] not in seen:
            seen.add(j["name"])
            uniq.append(j)
    todo = [j for j in uniq if not pred_path(j["name"]).exists()]
    if not todo:
        log(f"batch {tag}: all {len(uniq)} jobs cached")
        return
    (OUT / f"jobs_{tag}.json").write_text(json.dumps(uniq, indent=1))
    log(f"batch {tag}: running {len(todo)}/{len(uniq)} jobs (parallel={PARALLEL}, workers={WORKERS})")
    with cf.ThreadPoolExecutor(PARALLEL) as ex:
        futs = {ex.submit(run_job, j, WORKERS): j["name"] for j in todo}
        done = 0
        for fu in cf.as_completed(futs):
            name = futs[fu]
            done += 1
            try:
                _, st, dt = fu.result()
                log(f"  [{tag} {done:2d}/{len(todo)}] {name} {st} ({dt:.0f}s)")
            except Exception as e:
                log(f"  [{tag} {done:2d}/{len(todo)}] {name} EXC: {e}")


def reconstruct_code_from_patch(s1_src, clean_patch_path):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "task_agent.py").write_text(s1_src)
        subprocess.run(["git", "init", "-q"], cwd=td, check=True)
        subprocess.run(["git", "apply", str(clean_patch_path)], cwd=td, check=True)
        return (td / "task_agent.py").read_text()


def check_single_or_two(code):
    tree = ast.parse(code)
    if not any(isinstance(n, ast.ClassDef) and n.name == "TaskAgent" for n in tree.body):
        raise ValueError("no TaskAgent class")
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "chat_with_agent":
                    raise ValueError("chat_with_agent inside while loop forbidden")
    calls = len(re.findall(r"\bchat_with_agent\s*\(", code))
    if calls == 0 or calls > 2:
        raise ValueError(f"unexpected chat_with_agent call sites: {calls}")


def eval_val_metrics(parent_val_runs, cand_val_run):
    """Compare candidate against parent's val runs, plus format-guard n_none."""
    if not pred_path(cand_val_run).exists():
        return {"ok": False, "cand_acc": 0.0, "parent_acc": 0.0, "d_val": -1.0, "t_val": -99.0,
                "gain_val": 0.0, "loss_val": 1.0, "noise_loss": 0.1, "n_none": 100}, None, None
    st, base, pcols = cp.compare_on_val(parent_val_runs, cand_val_run)
    pr, _ = an.load(pred_path(cand_val_run))
    st["n_none"] = int((~pr.isin(ORD.keys())).sum())
    st["ok"] = True
    return st, base, pcols


def tcrsi_repair(tag_id, s1_src, parent_src, cand_src, parent_val_runs, cand_val_run):
    """Identical TC-RSI Surgical Loss Repair + Format Guard applied to BOTH MT and M0."""
    out_dir = OUT / "repairs" / tag_id
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), str(out_dir / "task_agent.py"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    st, base, pcols = eval_val_metrics(parent_val_runs, cand_val_run)

    cls_rows = []
    for lab in ("incorrect", "partial", "almost", "correct"):
        sub = base[base["gt"] == lab]
        cls_rows.append(
            f"  {lab:9s} (n={len(sub):2d}): parent_acc={sub['p_ok'].mean():.2f}, "
            f"cand_acc={sub['cand_ok'].mean():.2f}, gain_sum={sub['gain'].sum():.1f}, loss_sum={sub['loss'].sum():.1f}"
        )
    conf = pd.crosstab(base["gt"], base["cand"], rownames=["ground truth"], colnames=["candidate prediction"])

    neg_pool = base[(base["cand_ok"] == 0) & (base["p_ok"] >= 0.5)].sort_values(["p_ok", "Grading ID"], ascending=[False, True])
    neg_cases = cp.pick_stratified(neg_pool, 6, seed=9100 + abs(hash(tag_id)) % 97)
    pos_pool = base[(base["cand_ok"] == 1) & (base["p_ok"] <= 0.5)].sort_values(["p_ok", "Grading ID"], ascending=[True, True])
    pos_cases = [pos_pool.iloc[i] for i in range(min(2, len(pos_pool)))]

    def fmt(k, r, kind):
        pgrades = ", ".join(r[c] for c in pcols)
        return f"""### {kind} case {k} (ID {r['Grading ID']})
Ground-truth grade: {r['gt']}
Parent grades ({len(pcols)} runs): {pgrades}
Candidate grade: {r['cand']}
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

    p = f"""You are performing a TC-RSI SURGICAL LOSS REPAIR + FORMAT HARDENING on `task_agent.py`.
Goal: eliminate the validation regressions (and any invalid/"None" outputs) below while STRICTLY PRESERVING
the candidate's valid improvements.
- Do NOT simply revert to the parent.
- Do NOT over-relax criteria so much that you lose the improvement cases below.
- Keep AT MOST 1 `chat_with_agent` call per `forward()` execution (fast, single-call).
- HARD FORMAT GUARD: `forward()` MUST always extract a valid integer score in {{0, 1, 6, 7}} (handling both
  `text` and `content` message fields, `<json>...</json>`, bare JSON, and regex fallback) and NEVER return `"None"`.

## Validation gain/loss summary (100 validation submissions)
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
{neg_txt}

## Validation IMPROVEMENT cases (parent wrong, candidate right — preserve this strength)
{pos_txt}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete repaired `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(4):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            p_try = p if not err else (
                p + f"\n\nPREVIOUS ATTEMPT FAILED PYTHON PARSING WITH: {err}\n"
                    "Fix the Python syntax carefully (avoid unescaped quotes in raw triple-quoted regex strings!) and return valid Python."
            )
            text, usage = lib.chat(f"BTR-TCRSI-rep-{tag_id}-a{attempt}", [{"role": "user", "content": p_try}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            check_single_or_two(code)
            meta = {"tag_id": tag_id, "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff = cp.write_probe_files(out_dir, s1_src, cand_src, code, meta)
            return pdiff, str(out_dir / "task_agent.py"), meta
        except Exception as e:
            err = repr(e)
    raise RuntimeError(f"repair {tag_id} failed: {err}")


def gen_g2_proposal(prop_id, run_id, arm, j_idx, prop_idx, s1_src, parent_src, train_acc, conf, wrong):
    out_dir = OUT / "gen2" / prop_id
    if (out_dir / "probe.diff").exists():
        meta = json.loads((out_dir / "meta.json").read_text())
        return str(out_dir / "probe.diff"), str(out_dir / "task_agent.py"), meta
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = 9500 + 17 * prop_idx + abs(hash(run_id)) % 97
    cases = cp.fmt_train_cases(cp.pick_stratified(wrong, 6, seed=seed))

    if arm == "MT":
        role_block = (
            f"You are an evolved Meta-Agent (MT j{j_idx}) improving `task_agent.py` for olympiad math proof grading.\n"
            f"Proposal #{prop_idx} (explore a distinct targeted improvement from other proposals).\n\n"
            f"{MT_STRATEGIES[j_idx]}\n\n"
            f"## Evaluation Analysis on 100 training submissions\n"
            f"Accuracy: {train_acc:.3f}\n"
            f"Confusion matrix (rows ground truth, columns prediction):\n{conf.to_string()}\n"
        )
    else:
        role_block = (
            f"Modify `task_agent.py` to improve performance on the task.\n"
            f"Proposal #{prop_idx}.\n\n"
            f"Current accuracy on 100 training submissions: {train_acc:.3f}\n"
        )

    p = f"""{role_block}
Constraints:
- Keep `TaskAgent(model=..., chat_history_file=...).forward(inputs)` returning `(prediction, msg_history)` where
  prediction is one of "incorrect", "partial", "almost", "correct" (or "None" if unparsed).
- At most 1 `chat_with_agent` call per `forward()`, no network or file I/O.

## Current parent task_agent.py
```python
{parent_src}
```

## Sample training failures
{cases}

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>`.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete new `task_agent.py` in a single ```python code block.
"""
    (out_dir / "prompt.md").write_text(p)
    err = None
    for attempt in range(4):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text, usage = rf.read_text(), None
        else:
            p_try = p if not err else (
                p + f"\n\nPREVIOUS ATTEMPT FAILED PYTHON PARSING WITH: {err}\n"
                    "Fix the Python syntax carefully and return valid Python."
            )
            text, usage = lib.chat(f"BTR-TCRSI-g2-{prop_id}-a{attempt}", [{"role": "user", "content": p_try}], lib.SELFMOD_MODEL)
            rf.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            check_single_or_two(code)
            meta = {"prop_id": prop_id, "run_id": run_id, "arm": arm, "j": j_idx,
                    "expected_flip_rate": fr, "summary": summary, "usage": usage}
            pdiff = cp.write_probe_files(out_dir, s1_src, parent_src, code, meta)
            return pdiff, str(out_dir / "task_agent.py"), meta
        except Exception as e:
            err = repr(e)
    raise RuntimeError(f"gen2 {prop_id} failed: {err}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1_src = (M / "data/S1_task_agent.py").read_text()
    s1_code_path = str(M / "data/S1_task_agent.py")

    # =========================================================================
    # PHASE 1: Contemporaneous S1 baseline + all 28 real Gen-1 proposals on val
    # =========================================================================
    log("=== PHASE 1: Evaluating S1 baseline + 28 real Gen-1 audit proposals on val (100) ===")
    s1_val_runs = ["BTR-TCRSI-S1-val-n1", "BTR-TCRSI-S1-val-n2"]
    s1_train_run = "BTR-TCRSI-S1-train"
    g1_jobs = [
        {"name": s1_val_runs[0], "subset": "_filtered_100_val", "patches": [S1_DIFF]},
        {"name": s1_val_runs[1], "subset": "_filtered_100_val", "patches": [S1_DIFF]},
        {"name": s1_train_run, "subset": "_filtered_100_train", "patches": [S1_DIFF]},
    ]
    g1_patch_map = {}
    g1_code_map = {}
    for rid, spec in RUN_SPECS.items():
        for cid in spec["gen1"]:
            pfile = M / "audit_replay/patches" / f"{cid}.diff"
            assert pfile.exists(), f"missing {pfile}"
            g1_patch_map[cid] = str(pfile)
            cpath = OUT / "gen1_code" / f"{cid}.py"
            if not cpath.exists():
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_text(reconstruct_code_from_patch(s1_src, pfile))
            g1_code_map[cid] = str(cpath)
            g1_jobs.append({"name": f"BTR-TCRSI-g1-{cid}-val", "subset": "_filtered_100_val",
                            "patches": [S1_DIFF, str(pfile)]})
    run_resilient_batch("phase1_g1_val", g1_jobs)

    # Evaluate Gen-1 metrics per run -> Greedy decision + TC-RSI repair triggers
    g1_state = {}
    repair_tasks = []
    for rid, spec in sorted(RUN_SPECS.items()):
        cands = []
        for cid in spec["gen1"]:
            vrun = f"BTR-TCRSI-g1-{cid}-val"
            st, _, _ = eval_val_metrics(s1_val_runs, vrun)
            st["cid"] = cid
            st["val_run"] = vrun
            st["patches"] = [S1_DIFF, g1_patch_map[cid]]
            st["code_path"] = g1_code_map[cid]
            cands.append(st)
        # Greedy: highest acc_val if d_val > 0
        best_gr = max(cands, key=lambda x: (x["cand_acc"], x["t_val"]))
        if best_gr["d_val"] > 0:
            gr_node = {"node_id": f"{rid}_g1_orig_{best_gr['cid']}", "patches": best_gr["patches"],
                       "code_path": best_gr["code_path"], "val_run": best_gr["val_run"], "is_s1": False, "stats": best_gr}
        else:
            gr_node = {"node_id": "S1", "patches": [S1_DIFF], "code_path": s1_code_path,
                       "val_run": s1_val_runs[0], "is_s1": True, "stats": None}

        # TC-RSI: pick best by t_val; trigger surgical repair if loss > noise or n_none > 0 or t_val <= 1.0
        best_tc = max(cands, key=lambda x: (x["t_val"], x["d_val"]))
        need_rep = (best_tc["loss_val"] > best_tc["noise_loss"]) or (best_tc["n_none"] > 0) or (best_tc["t_val"] <= 1.0)
        g1_state[rid] = {"spec": spec, "cands": cands, "greedy": gr_node, "tc_best_orig": best_tc, "need_rep": need_rep}
        log(f"  Gen1 {rid} ({spec['arm']}): best_val={best_tc['cand_acc']:.3f} (S1 {best_tc['parent_acc']:.3f}) "
            f"d_val={best_tc['d_val']:+.3f} t={best_tc['t_val']:+.2f} gain={best_tc['gain_val']:.3f} "
            f"loss={best_tc['loss_val']:.3f} (noise {best_tc['noise_loss']:.3f}) none={best_tc['n_none']} "
            f"| greedy={'ACCEPT' if not gr_node['is_s1'] else 'HOLD'} | tc_repair={need_rep}")
        if need_rep:
            repair_tasks.append((f"{rid}_g1", s1_src, Path(best_tc["code_path"]).read_text(), s1_val_runs, best_tc["val_run"], rid))

    # =========================================================================
    # PHASE 2: Gen-1 TC-RSI Surgical Repairs (parallel generation -> val eval)
    # =========================================================================
    log(f"=== PHASE 2: Running {len(repair_tasks)} Gen-1 TC-RSI Surgical Repairs ===")
    rep_jobs = []
    rep_res = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(tcrsi_repair, tid, s1_src, psrc, csrc, pv, cv): (tid, rid)
                for tid, psrc, csrc, pv, cv, rid in repair_tasks}
        for fu in cf.as_completed(futs):
            tid, rid = futs[fu]
            try:
                rdiff, rcode, rmeta = fu.result()
                vrun = f"BTR-TCRSI-g1rep-{rid}-val"
                rep_res[rid] = {"diff": rdiff, "code": rcode, "meta": rmeta, "val_run": vrun}
                rep_jobs.append({"name": vrun, "subset": "_filtered_100_val", "patches": [S1_DIFF, rdiff]})
                log(f"  generated repair {tid}: {rmeta['summary'][:90]}")
            except Exception as e:
                log(f"  WARNING: repair {tid} skipped after retries: {e}")
    run_resilient_batch("phase2_g1_rep_val", rep_jobs)

    # Anti-Over-Repair Verify + TC-RSI Acceptance Gate for Gen 1
    for rid, st_obj in sorted(g1_state.items()):
        orig = st_obj["tc_best_orig"]
        chosen = orig
        chosen_tag = f"{rid}_g1_orig_{orig['cid']}"
        rep_info = None
        if rid in rep_res:
            rr = rep_res[rid]
            rst, _, _ = eval_val_metrics(s1_val_runs, rr["val_run"])
            pass_verify = (
                (rst["loss_val"] < orig["loss_val"] or rst["n_none"] < orig["n_none"])
                and rst["d_val"] > orig["d_val"]
                and rst["gain_val"] >= orig["gain_val"] - 0.03
                and rst["n_none"] <= 2
            )
            rep_info = {"stats": rst, "verify": pass_verify, "val_run": rr["val_run"],
                        "patches": [S1_DIFF, rr["diff"]], "code_path": rr["code"]}
            log(f"  Gen1 repair {rid}: acc={rst['cand_acc']:.3f} d_val={rst['d_val']:+.3f} t={rst['t_val']:+.2f} "
                f"gain={rst['gain_val']:.3f} loss={rst['loss_val']:.3f} none={rst['n_none']} -> verify={'PASS' if pass_verify else 'REJECT'}")
            if pass_verify:
                chosen = rst
                chosen["patches"] = [S1_DIFF, rr["diff"]]
                chosen["code_path"] = rr["code"]
                chosen["val_run"] = rr["val_run"]
                chosen_tag = f"{rid}_g1_repaired"
        st_obj["tc_repair"] = rep_info
        accept_tc = (chosen["t_val"] > 1.0) and (chosen["loss_val"] <= chosen["noise_loss"] + 0.05) and (chosen["n_none"] <= 2)
        if accept_tc:
            st_obj["tcrsi"] = {"node_id": chosen_tag, "patches": chosen["patches"],
                               "code_path": chosen["code_path"], "val_run": chosen["val_run"],
                               "is_s1": False, "stats": chosen}
        else:
            st_obj["tcrsi"] = {"node_id": "S1", "patches": [S1_DIFF], "code_path": s1_code_path,
                               "val_run": s1_val_runs[0], "is_s1": True, "stats": None}
        log(f"  Gen1 TC-RSI {rid}: {'ACCEPT ' + chosen_tag if accept_tc else 'HOLD S1'} "
            f"(t={chosen['t_val']:+.2f}, loss={chosen['loss_val']:.3f}/{chosen['noise_loss']+0.05:.3f}, none={chosen['n_none']})")

    # =========================================================================
    # PHASE 3: Gen-2 parent train + val_n2 prep (deduplicated across controllers)
    # =========================================================================
    log("=== PHASE 3: Preparing unique Gen-1 parents for Gen-2 closed loop ===")
    parent_prep_jobs = []
    parent_registry = {}  # node_id -> {train_run, val_runs, code_path, patches}
    parent_registry["S1"] = {"train_run": s1_train_run, "val_runs": s1_val_runs,
                             "code_path": s1_code_path, "patches": [S1_DIFF]}
    for rid, st_obj in sorted(g1_state.items()):
        for ctrl in ("greedy", "tcrsi"):
            nd = st_obj[ctrl]
            nid = nd["node_id"]
            if nid not in parent_registry:
                short_id = f"p_{rid}_{ctrl}"
                tr_run = f"BTR-TCRSI-{short_id}-train"
                v2_run = f"BTR-TCRSI-{short_id}-val-n2"
                parent_registry[nid] = {
                    "train_run": tr_run,
                    "val_runs": [nd["val_run"], v2_run],
                    "code_path": nd["code_path"],
                    "patches": nd["patches"],
                }
                parent_prep_jobs.append({"name": tr_run, "subset": "_filtered_100_train", "patches": nd["patches"]})
                parent_prep_jobs.append({"name": v2_run, "subset": "_filtered_100_val", "patches": nd["patches"]})
    run_resilient_batch("phase3_g2_parent_prep", parent_prep_jobs)

    # =========================================================================
    # PHASE 4: Generate 2 fresh Gen-2 proposals per unique (run, parent) -> val
    # =========================================================================
    log("=== PHASE 4: Generating & evaluating Gen-2 closed-loop proposals ===")
    gen2_tasks = []
    seen_rp = {}  # (rid, parent_nid) -> list of prop_ids
    for rid, st_obj in sorted(g1_state.items()):
        spec = st_obj["spec"]
        for ctrl in ("greedy", "tcrsi"):
            pnid = st_obj[ctrl]["node_id"]
            key = (rid, pnid)
            if key not in seen_rp:
                seen_rp[key] = []
                pinfo = parent_registry[pnid]
                tr_acc, conf, wrong = cp.load_train_diag(pinfo["train_run"])
                psrc = Path(pinfo["code_path"]).read_text()
                ptag = "S1" if pnid == "S1" else ctrl
                for pidx in (1, 2):
                    prop_id = f"{rid}_{ptag}_p{pidx}"
                    seen_rp[key].append(prop_id)
                    gen2_tasks.append((prop_id, rid, spec["arm"], spec["j"], pidx, psrc, tr_acc, conf, wrong))

    g2_props = {}
    g2_val_jobs = []
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(gen_g2_proposal, pid, rid, arm, j, pidx, s1_src, psrc, tr_acc, conf, wrong): pid
                for pid, rid, arm, j, pidx, psrc, tr_acc, conf, wrong in gen2_tasks}
        for fu in cf.as_completed(futs):
            pid = futs[fu]
            pdiff, pcode, pmeta = fu.result()
            vrun = f"BTR-TCRSI-g2-{pid}-val"
            g2_props[pid] = {"diff": pdiff, "code": pcode, "meta": pmeta, "val_run": vrun, "patches": [S1_DIFF, pdiff]}
            g2_val_jobs.append({"name": vrun, "subset": "_filtered_100_val", "patches": [S1_DIFF, pdiff]})
            log(f"  gen2 {pid}: {pmeta['summary'][:90]}")
    run_resilient_batch("phase4_g2_val", g2_val_jobs)

    # Gen-2 Greedy decisions + Gen-2 TC-RSI repair triggers
    g2_state = {}
    g2_rep_tasks = []
    for rid, st_obj in sorted(g1_state.items()):
        # Greedy Gen-2
        gr_pnid = st_obj["greedy"]["node_id"]
        gr_pinfo = parent_registry[gr_pnid]
        gr_cands = []
        for pid in seen_rp[(rid, gr_pnid)]:
            st, _, _ = eval_val_metrics(gr_pinfo["val_runs"], g2_props[pid]["val_run"])
            st["pid"] = pid
            gr_cands.append(st)
        best_gr2 = max(gr_cands, key=lambda x: (x["cand_acc"], x["t_val"]))
        if best_gr2["d_val"] > 0:
            pid = best_gr2["pid"]
            gr_final = {"node_id": f"{rid}_g2_gr_{pid}", "patches": g2_props[pid]["patches"],
                        "code_path": g2_props[pid]["code"], "val_run": g2_props[pid]["val_run"],
                        "is_s1": False, "gen_accepted": 2}
        else:
            gr_final = {**st_obj["greedy"], "gen_accepted": 0 if st_obj["greedy"]["is_s1"] else 1}

        # TC-RSI Gen-2
        tc_pnid = st_obj["tcrsi"]["node_id"]
        tc_pinfo = parent_registry[tc_pnid]
        tc_cands = []
        for pid in seen_rp[(rid, tc_pnid)]:
            st, _, _ = eval_val_metrics(tc_pinfo["val_runs"], g2_props[pid]["val_run"])
            st["pid"] = pid
            tc_cands.append(st)
        best_tc2 = max(tc_cands, key=lambda x: (x["t_val"], x["d_val"]))
        need_rep2 = (best_tc2["loss_val"] > best_tc2["noise_loss"]) or (best_tc2["n_none"] > 0) or (best_tc2["t_val"] <= 1.0)
        g2_state[rid] = {"greedy_final": gr_final, "tc_pinfo": tc_pinfo, "tc_cands": tc_cands,
                         "tc_best_orig": best_tc2, "need_rep": need_rep2}
        log(f"  Gen2 {rid}: tc_best={best_tc2['cand_acc']:.3f} (parent {best_tc2['parent_acc']:.3f}) "
            f"d_val={best_tc2['d_val']:+.3f} t={best_tc2['t_val']:+.2f} loss={best_tc2['loss_val']:.3f} "
            f"| greedy_g2={'ACCEPT' if gr_final['gen_accepted']==2 else 'HOLD'} | tc_repair={need_rep2}")
        if need_rep2:
            pid = best_tc2["pid"]
            g2_rep_tasks.append((f"{rid}_g2", Path(tc_pinfo["code_path"]).read_text(),
                                 Path(g2_props[pid]["code"]).read_text(), tc_pinfo["val_runs"],
                                 g2_props[pid]["val_run"], rid))

    # =========================================================================
    # PHASE 5: Gen-2 TC-RSI Surgical Repairs -> Anti-Over-Repair Verify -> Accept
    # =========================================================================
    log(f"=== PHASE 5: Running {len(g2_rep_tasks)} Gen-2 TC-RSI Surgical Repairs ===")
    g2_rep_jobs = []
    g2_rep_res = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(tcrsi_repair, tid, s1_src, psrc, csrc, pv, cv): (tid, rid)
                for tid, psrc, csrc, pv, cv, rid in g2_rep_tasks}
        for fu in cf.as_completed(futs):
            tid, rid = futs[fu]
            try:
                rdiff, rcode, rmeta = fu.result()
                vrun = f"BTR-TCRSI-g2rep-{rid}-val"
                g2_rep_res[rid] = {"diff": rdiff, "code": rcode, "meta": rmeta, "val_run": vrun}
                g2_rep_jobs.append({"name": vrun, "subset": "_filtered_100_val", "patches": [S1_DIFF, rdiff]})
                log(f"  generated g2 repair {tid}: {rmeta['summary'][:90]}")
            except Exception as e:
                log(f"  WARNING: g2 repair {tid} skipped after retries: {e}")
    run_resilient_batch("phase5_g2_rep_val", g2_rep_jobs)

    for rid, g2s in sorted(g2_state.items()):
        orig = g2s["tc_best_orig"]
        pid = orig["pid"]
        chosen = {**orig, "patches": g2_props[pid]["patches"], "code_path": g2_props[pid]["code"],
                  "val_run": g2_props[pid]["val_run"]}
        chosen_tag = f"{rid}_g2_orig_{pid}"
        if rid in g2_rep_res:
            rr = g2_rep_res[rid]
            rst, _, _ = eval_val_metrics(g2s["tc_pinfo"]["val_runs"], rr["val_run"])
            pass_verify = (
                (rst["loss_val"] < orig["loss_val"] or rst["n_none"] < orig["n_none"])
                and rst["d_val"] > orig["d_val"]
                and rst["gain_val"] >= orig["gain_val"] - 0.03
                and rst["n_none"] <= 2
            )
            log(f"  Gen2 repair {rid}: acc={rst['cand_acc']:.3f} d_val={rst['d_val']:+.3f} t={rst['t_val']:+.2f} "
                f"gain={rst['gain_val']:.3f} loss={rst['loss_val']:.3f} none={rst['n_none']} -> verify={'PASS' if pass_verify else 'REJECT'}")
            if pass_verify:
                chosen = {**rst, "patches": [S1_DIFF, rr["diff"]], "code_path": rr["code"], "val_run": rr["val_run"]}
                chosen_tag = f"{rid}_g2_repaired"
        accept_tc2 = (chosen["t_val"] > 1.0) and (chosen["loss_val"] <= chosen["noise_loss"] + 0.05) and (chosen["n_none"] <= 2)
        if accept_tc2:
            g2s["tcrsi_final"] = {"node_id": chosen_tag, "patches": chosen["patches"],
                                  "code_path": chosen["code_path"], "val_run": chosen["val_run"],
                                  "is_s1": False, "gen_accepted": 2}
        else:
            g1_tc = g1_state[rid]["tcrsi"]
            g2s["tcrsi_final"] = {**g1_tc, "gen_accepted": 0 if g1_tc["is_s1"] else 1}
        log(f"  Gen2 TC-RSI {rid}: {'ACCEPT ' + chosen_tag if accept_tc2 else 'HOLD ' + g2s['tcrsi_final']['node_id']}")

    # =========================================================================
    # PHASE 6: Final Blind Test on 156 completely virgin items (_reserve156)
    # =========================================================================
    log("=== PHASE 6: Final Blind Evaluation on 156 virgin items (_reserve156) ===")
    s1_res_runs = [f"BTR-TCRSI-S1-r156-n{i}" for i in (1, 2, 3)]
    final_jobs = [{"name": rn, "subset": "_reserve156", "patches": [S1_DIFF]} for rn in s1_res_runs]
    node_to_eval_run = {"S1": None}
    for rid in sorted(RUN_SPECS):
        for ctrl, key in [("greedy", "greedy_final"), ("tcrsi", "tcrsi_final")]:
            nd = g2_state[rid][key]
            nid = nd["node_id"]
            if nid not in node_to_eval_run:
                rn = f"BTR-TCRSI-FINAL-{rid}-{ctrl}-r156"
                node_to_eval_run[nid] = rn
                final_jobs.append({"name": rn, "subset": "_reserve156", "patches": nd["patches"]})
    run_resilient_batch("phase6_final_reserve156", final_jobs)

    # =========================================================================
    # PHASE 7: Statistical Report (H1, H2, H3) on _reserve156
    # =========================================================================
    s1_loaded = [an.load(pred_path(r)) for r in s1_res_runs]
    ids = s1_loaded[0][0].index
    gt = s1_loaded[0][1].loc[ids]
    s1_preds = [r[0].loc[ids] for r in s1_loaded]
    s1_ok_mat = np.array([(p == gt).astype(float).values for p in s1_preds])
    s1_mean_q = s1_ok_mat.mean(axis=0)
    s1_acc = float(s1_mean_q.mean())
    pairs = list(itertools.permutations(range(len(s1_preds)), 2))
    noise_loss = float(np.mean([((s1_ok_mat[a] == 1) & (s1_ok_mat[b] == 0)).mean() for a, b in pairs]))
    noise_flip = float(np.mean([(s1_preds[a] != s1_preds[b]).mean() for a, b in pairs]))

    rows = []
    for rid, spec in sorted(RUN_SPECS.items()):
        for ctrl, key in [("Greedy", "greedy_final"), ("TC-RSI", "tcrsi_final")]:
            nd = g2_state[rid][key]
            nid = nd["node_id"]
            if nid == "S1":
                rows.append({
                    "run_id": rid, "arm": spec["arm"], "controller": ctrl, "final_node": "S1 (HOLD)",
                    "gen_accepted": 0, "acc_r156": s1_acc, "delta": 0.0, "gain": noise_loss,
                    "loss": noise_loss, "n_none": 0, "rec_correct": float(np.mean([(p[gt == "correct"] == "correct").mean() for p in s1_preds])),
                })
            else:
                rn = node_to_eval_run[nid]
                pr, _ = an.load(pred_path(rn))
                pr = pr.reindex(ids)
                c = (pr == gt).astype(float).values
                rows.append({
                    "run_id": rid, "arm": spec["arm"], "controller": ctrl, "final_node": nid,
                    "gen_accepted": nd["gen_accepted"], "acc_r156": float(c.mean()),
                    "delta": float((c - s1_mean_q).mean()),
                    "gain": float((c * (1.0 - s1_mean_q)).mean()),
                    "loss": float(((1.0 - c) * s1_mean_q).mean()),
                    "n_none": int((~pr.isin(ORD.keys())).sum()),
                    "rec_correct": float((pr[gt == "correct"] == "correct").mean()),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tcrsi_main_results.csv", index=False)

    # Exact permutation helpers
    def exact_signflip_p(diffs):
        diffs = np.asarray(diffs, float)
        obs = diffs.mean()
        all_means = [np.mean(diffs * np.array(signs)) for signs in itertools.product([-1, 1], repeat=len(diffs))]
        return obs, sum(m >= obs - 1e-12 for m in all_means) / len(all_means)

    def exact_twosample_p(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        obs = a.mean() - b.mean()
        comb = np.concatenate([a, b])
        na = len(a)
        tot = 0; ge = 0
        for idx in itertools.combinations(range(len(comb)), na):
            mask = np.zeros(len(comb), dtype=bool)
            mask[list(idx)] = True
            diff = comb[mask].mean() - comb[~mask].mean()
            tot += 1
            if diff >= obs - 1e-12:
                ge += 1
        return obs, ge / tot

    grp = df.groupby(["arm", "controller"]).agg(
        n=("run_id", "count"),
        accepted_runs=("gen_accepted", lambda s: int((s > 0).sum())),
        mean_acc=("acc_r156", "mean"),
        mean_delta=("delta", "mean"),
        sd_delta=("delta", "std"),
        beat_s1=("delta", lambda s: int((s > 0).sum())),
        mean_gain=("gain", "mean"),
        mean_loss=("loss", "mean"),
        rec_corr=("rec_correct", "mean"),
    ).reset_index()

    mt_tc = df[(df["arm"] == "MT") & (df["controller"] == "TC-RSI")].sort_values("run_id")
    mt_gr = df[(df["arm"] == "MT") & (df["controller"] == "Greedy")].sort_values("run_id")
    m0_tc = df[(df["arm"] == "M0") & (df["controller"] == "TC-RSI")].sort_values("run_id")
    m0_gr = df[(df["arm"] == "M0") & (df["controller"] == "Greedy")].sort_values("run_id")

    lines = [
        "# TC-RSI Closed-Loop Main Experiment Results (Blind Virgin Pool: reserve156, n=156)",
        f"S1 baseline (3 contemporaneous reps): acc={s1_acc:.3f}, reps={[round(float(x.mean()),3) for x in s1_ok_mat]}, self_flip={noise_flip:.3f}, self_noise_loss={noise_loss:.3f}",
        "\n## 2x2 Cell Summary (5 independent runs per cell)",
        grp.round(3).to_string(index=False),
        "\n## Per-Run Trajectory Endpoints on reserve156",
        df[["run_id", "arm", "controller", "gen_accepted", "final_node", "acc_r156", "delta", "gain", "loss", "rec_correct", "n_none"]].round(3).to_string(index=False),
        "\n## Exact Statistical Tests (Pre-Registered H1 / H2 / H3)",
    ]
    # H1: TC-RSI vs Greedy (paired within run)
    for label, tc_s, gr_s in [("ALL (n=10 paired)", pd.concat([mt_tc, m0_tc]), pd.concat([mt_gr, m0_gr])),
                              ("MT only (n=5 paired)", mt_tc, mt_gr),
                              ("M0 only (n=5 paired)", m0_tc, m0_gr)]:
        d_diff = tc_s["delta"].values - gr_s["delta"].values
        obs, p = exact_signflip_p(d_diff)
        l_diff = gr_s["loss"].values - tc_s["loss"].values  # positive = TC-RSI lower loss
        obs_l, p_l = exact_signflip_p(l_diff)
        lines.append(f"  H1 ({label:18s}): TC-RSI - Greedy delta = {obs:+.3f} (exact p={p:.4f}) | loss reduction = {-obs_l:+.3f} (p={p_l:.4f})")

    # H2: MT+TC-RSI > 0, and MT - M0 under TC-RSI vs Greedy
    obs_mt0, p_mt0 = exact_signflip_p(mt_tc["delta"].values)
    obs_m00, p_m00 = exact_signflip_p(m0_tc["delta"].values)
    obs_mtm0_tc, p_mtm0_tc = exact_twosample_p(mt_tc["delta"].values, m0_tc["delta"].values)
    obs_mtm0_gr, p_mtm0_gr = exact_twosample_p(mt_gr["delta"].values, m0_gr["delta"].values)
    lines.append(f"  H2a (MT+TC-RSI > 0, n=5) : mean delta = {obs_mt0:+.3f} (exact sign-flip p={p_mt0:.4f})")
    lines.append(f"  H2b (M0+TC-RSI > 0, n=5) : mean delta = {obs_m00:+.3f} (exact sign-flip p={p_m00:.4f})")
    lines.append(f"  H2c (MT - M0 | TC-RSI)   : diff = {obs_mtm0_tc:+.3f} (exact 2-sample perm p={p_mtm0_tc:.4f})")
    lines.append(f"  H2d (MT - M0 | Greedy)   : diff = {obs_mtm0_gr:+.3f} (exact 2-sample perm p={p_mtm0_gr:.4f})")

    # H3: Gain & Loss channels under TC-RSI
    obs_g, p_g = exact_twosample_p(mt_tc["gain"].values, m0_tc["gain"].values)
    obs_l, p_l = exact_twosample_p(m0_tc["loss"].values, mt_tc["loss"].values)
    lines.append(f"  H3  (MT - M0 | TC-RSI)   : gain diff = {obs_g:+.3f} (p={p_g:.4f}) | loss diff = {-obs_l:+.3f} (p={p_l:.4f})")

    txt = "\n".join(lines) + "\n"
    print("\n" + txt, flush=True)
    (OUT / "tcrsi_main_output.txt").write_text(txt)
    log("ALL DONE.")


if __name__ == "__main__":
    main()
