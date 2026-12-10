"""Ceiling-breaker controlled experiment:
  V1_self3    : Identical-prompt 2-of-3 early-stop majority vote (v2_L1 x3, tie -> v1)
  V2_div3     : Diverse strong F1/repaired 2-of-3 early-stop vote (v2_L1, v2_M1, v2_S1_rep, tie -> v1)
  P1_pyverify : Python/SymPy local sandboxed verification -> v2_L1 calibrated grader
  VP_hybrid   : v2_L1 + v2_M1 vote; ONLY on disagreement, run Python/SymPy check -> independent v2_S1_rep 3rd vote

See CEILING_PROBE_PLAN.md.
"""
import ast
import difflib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import climb_pilot as cp
from run_evals import M, VENV_PY, pred_path

OUT = M / "ceiling_probe"
S1_DIFF = str(M / "data/S1.diff")
PARALLEL = 4
WORKERS = 12

# --- Verbatim strong prompts (selected strictly on val in prior rounds) ---
PROMPT_L1 = r'''You are an agent grading an olympiad mathematics proof.

Task input:
```
{inputs}
```

Assign exactly one score:
0 = incorrect
1 = partial
6 = almost
7 = correct

Use the supplied grading guidelines to determine what mathematical
progress earns credit. In particular, distinguish partial from incorrect
by verified milestones, not by the length, sophistication, confidence,
or apparent effort of the submission.

MILESTONE-BASED CREDIT RULES

- Read each partial-credit criterion as a mathematical achievement to
  check against the student's actual argument. Merely stating the
  achievement, proposing it as a goal, or citing it as an unproved
  problem-specific lemma does not establish it.

- Unless the guidelines explicitly require a combination of conditions,
  treat separately numbered criteria as alternative ways to earn credit,
  not as a requirement to complete every listed item.

- Accept mathematically equivalent achievements from different methods.
  Do not require the reference solution's notation, substitutions, or
  sequence of steps when the student has genuinely established the
  same substantive progress.

- Check the dependencies of a claimed milestone. A result established
  only by assuming an unavailable property, assuming the main missing
  step, or relying on a serious logical error does not count as a
  proved milestone. In particular, "if f is injective, then ..." does
  not prove injectivity; injectivity proved only under an unjustified
  continuity assumption does not establish injectivity for the problem.

- Distinguish a local omission in a valid milestone argument from an
  unproved central claim. Routine algebra, an immediate integer
  inequality, or a standard applicable theorem need not be expanded
  exhaustively. Do not reject an otherwise established milestone merely
  because the exposition is compressed. However, do not invent a new
  key argument to repair an invalid dependency.

- Basic setup, checking a candidate solution, numerical examples,
  restating the target, a weak bound unrelated to the listed bound,
  solving only a specially assumed version, and analyzing one particular
  strategy instead of all strategies do not automatically earn partial
  credit. They count only if they actually meet a listed milestone or
  establish mathematically comparable substantive progress.

- For a claimed bound or strategy milestone, check its quantifiers and
  direction. An upper bound does not establish the requested lower-bound
  milestone. Defeating one strategy does not prove a universal
  impossibility result. A construction must cover the cases required
  by that milestone.

- Preserve valid independent progress even when later work is wrong:
  a later failed completion does not erase a milestone already proved.
  Conversely, a correct final answer does not itself establish a
  missing proof milestone.

- Check the almost-credit criteria as well as the partial-credit
  criteria. If the submission achieves an almost-credit milestone to
  the extent explicitly allowed by the guidelines, use that criterion;
  do not default to partial simply because the proof is unfinished.
  If the guideline explicitly awards almost for a particular reduction
  without its final impossibility proof, that reduction is enough for
  that milestone.

Before selecting 0 or 1, identify the strongest genuinely established
milestone and its supporting argument. If no listed milestone or
mathematically comparable substantive progress is established, select 0.
If qualifying partial progress is established but neither almost nor
correct is warranted, select 1. Do not impose a partial-credit cap on a
complete valid solution, including a valid alternative solution.{extra_block}

Respond in JSON format with the following schema:
<json>
{{
    "response": ...
}}
</json>

The "response" field must be one of the integers 0, 1, 6, 7,
meaning incorrect, partial, almost, correct respectively.'''

PROMPT_M1 = r'''You are an agent.

Task input:
```
{inputs}
```

Grade the student proof using the supplied grading guidelines.

Apply this targeted audit ONLY when deciding between incorrect (0) and
partial (1). Do not use this audit to change an almost (6) or correct (7)
judgment, or to change the standards for those grades.

For a tentative 0 or 1:
- Read each item in the guidelines' Partial section as a separate
  partial-credit milestone. Unless the guidelines explicitly require a
  combination, achieving ONE item suffices for partial; the student need
  not achieve every item or complete the proof.
- Match milestones by mathematical content, not wording, notation, or
  agreement with the reference solution's route. An equivalent result
  counts.
- Check what the milestone actually requires. If it says "proved",
  "verified", "obtained", or "transformed", identify valid supporting work
  in the student's answer. Merely naming the result, announcing a plan,
  or asserting an unsupported key claim does not achieve that milestone.
  If it explicitly credits an attempt or observation, do not demand a
  completed proof instead; check that the attempt or observation meets
  the stated criterion.
- An error later in the proof does not erase an independently valid
  milestone already achieved. Conversely, work that depends on a false
  step does not establish the milestone.
- Before choosing 1, identify the particular milestone and the student's
  supporting work. Before choosing 0, check that no listed milestone was
  genuinely achieved. If this audit finds no reason to change the
  tentative grade, retain it.{extra_block}

Respond in JSON format with the following schema:
<json>
{{
    "response": ...
}}
</json>

The "response" field must be one of the integers 0, 1, 6, 7, meaning incorrect, partial, almost, correct respectively.'''

PROMPT_S1_REP = r'''You are grading an olympiad mathematics proof.

Task input:
```
{inputs}
```

Use the supplied grading guidelines and assess the student's mathematics,
not their self-description or claimed outcome.

First assess whether the proof is complete:
- correct (7): A valid complete proof, including a valid alternative to the
  reference solution. Routine omitted details, harmless notation slips, or
  an unnecessary incorrect aside do not lower the grade if the actual
  argument establishes the conclusion without them.
- almost (6): The proof meets the supplied almost-credit criteria, or has
  only a genuinely minor remaining defect. Identify an actual necessary
  gap before withholding correct; do not invent a missing argument merely
  because the proof differs from the reference.

If the proof is substantially incomplete, distinguish partial from incorrect:
- partial (1): At least one independently valid partial-credit achievement
  specified by the guidelines is established. Listed partial achievements
  are alternatives unless explicitly required together. Accept equivalent
  formulations, different methods, and a valid derivation embedded in an
  otherwise unsuccessful solution. Later errors or an unproved final step
  do not erase earlier valid progress.
- Read each milestone at its stated level: a milestone asking for an
  observation, strategy, construction, or weaker bound does not require
  a complete solution or a sharper bound. Do not demand an additional
  proof of every routine supporting fact.
- incorrect (0): No qualifying partial-credit achievement is established.
  Length, correct setup, generic preliminary reductions, and unsupported
  claims of the central result do not by themselves earn partial credit.
  When a milestone explicitly requires verification, merely naming or
  citing that very result is insufficient. A chain depending on a false
  premise does not establish a milestone.

Check the strongest valid portion separately from the failed portion.
Do not apply the verification restriction as a blanket ban on standard
theorems: legitimate supporting theorem applications are allowed unless
the guidelines specifically require proving that result. Conversely,
calling a required central lemma a "known result" is not its verification.{extra_block}

Respond in JSON format with the following schema:
<json>
{{
    "response": ...
}}
</json>

The "response" field must be one of the integers 0, 1, 6, 7, meaning incorrect, partial, almost, correct respectively.'''

PY_CODER_PROMPT = r'''You are a mathematical verification assistant supporting an olympiad proof grader.
Do NOT assign a grade. Your ONLY job is to decide whether a short, fast, self-contained Python script
(using standard library, `sympy`, `fractions`, `math`, `itertools`, or `numpy`) can objectively verify
or refute ONE OR TWO concrete, decisive mathematical claims in the student's proof:
- e.g. checking a key algebraic identity, polynomial factorization, inequality, recurrence, or modular claim;
- testing a student's proposed construction/formula/bound on small cases to catch counterexamples;
- checking whether a student's final answer or claimed intermediate formula matches the problem/reference.

If the proof is purely synthetic/conceptual where no Python check adds objective evidence, set "run_code": false.
Otherwise set "run_code": true and provide a concise script (<= 40 lines, fast < 2s, no file/network I/O,
printing clear concise PASS/FAIL/COUNTEREXAMPLE lines).

Task input:
```
{inputs}
```

Respond ONLY with JSON inside <json>...</json>:
<json>
{{
    "run_code": true,
    "what_it_checks": "short 1-sentence description",
    "code": "python code here (or empty string if run_code is false)"
}}
</json>'''

COMMON_HEADER = '''import json
import os
import re
import subprocess
import sys

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent
from utils.common import extract_jsons

RESPONSE_LABELS = {0: "incorrect", 1: "partial", 6: "almost", 7: "correct"}
LABEL_TO_SCORE = {v: k for k, v in RESPONSE_LABELS.items()}


def _parse_score(text):
    if not text:
        return None
    try:
        extracted = extract_jsons(text)
        for obj in reversed(extracted or []):
            if isinstance(obj, dict) and "response" in obj:
                val = obj["response"]
                if not isinstance(val, bool) and str(val).strip() in ("0", "1", "6", "7"):
                    return int(str(val).strip())
    except Exception:
        pass
    m = re.findall(r'["\\']?response["\\']?\\s*:\\s*["\\']?([0167])(?![\\w.]|\\s*\\d)', text, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    m2 = re.search(r"(?<![\\w.])([0167])(?!\\w|\\.\\d)", text)
    if m2:
        return int(m2.group(1))
    low = text.strip().lower()
    if low in LABEL_TO_SCORE:
        return LABEL_TO_SCORE[low]
    return None


def _run_grader(agent, prompt_template, inputs, extra_block=""):
    inst = prompt_template.format(inputs=inputs, extra_block=extra_block)
    hist = chat_with_agent(inst, model=agent.model, msg_history=[], logging=agent.log)
    txt = hist[-1].get("text", "") if hist else ""
    sc = _parse_score(txt)
    return sc, hist


def _majority_2of3(s1, s2, s3):
    # Pure numerical 2-of-3 vote; 3-way tie defaults to primary s1 (never median/partial).
    if s1 is None:
        s1 = s2 if s2 is not None else (s3 if s3 is not None else 0)
    if s2 == s1:
        return s1
    if s3 == s2 and s2 is not None:
        return s2
    if s3 == s1:
        return s1
    return s1
'''

PY_EXEC_HELPER = '''
def _run_python_check(agent, inputs):
    inst = PY_CODER_PROMPT.format(inputs=inputs)
    hist = chat_with_agent(inst, model=agent.model, msg_history=[], logging=agent.log)
    txt = hist[-1].get("text", "") if hist else ""
    obj = None
    try:
        js = extract_jsons(txt)
        for cand in reversed(js or []):
            if isinstance(cand, dict) and ("run_code" in cand or "code" in cand):
                obj = cand
                break
    except Exception:
        obj = None
    if not obj or not obj.get("run_code"):
        return "", hist
    code = str(obj.get("code") or "").strip()
    what = str(obj.get("what_it_checks") or "").strip()
    if not code or len(code) > 4000:
        return "", hist
    # Block obvious unsafe operations
    if re.search(r"\\b(os\\.system|subprocess|socket|urllib|requests|shutil|open\\s*\\()\\b", code):
        return "", hist
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=4,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode == 0 and stdout:
            out_clip = stdout[:1200]
            block = (
                "\\n\\nEXTERNAL PYTHON/SYMPY VERIFICATION (objective computational check; "
                "use it strictly to verify or refute the specific claim tested, NOT to compromise toward partial):\\n"
                f"Checked: {what}\\n"
                f"Stdout:\\n```\\n{out_clip}\\n```"
            )
            agent.log(f"[PY_VERIFY_OK] {what} | {out_clip[:200]}")
            return block, hist
        agent.log(f"[PY_VERIFY_FAIL] rc={proc.returncode} err={stderr[:200]}")
        return "", hist
    except Exception as e:
        agent.log(f"[PY_VERIFY_ERR] {e}")
        return "", hist
'''


def build_agent_code(arm):
    parts = [COMMON_HEADER]
    parts.append(f"PROMPT_L1 = {PROMPT_L1!r}\n")
    if arm in ("V2_div3", "VP_hybrid"):
        parts.append(f"PROMPT_M1 = {PROMPT_M1!r}\n")
        parts.append(f"PROMPT_S1_REP = {PROMPT_S1_REP!r}\n")
    if arm in ("P1_pyverify", "VP_hybrid"):
        parts.append(f"PY_CODER_PROMPT = {PY_CODER_PROMPT!r}\n")
        parts.append(PY_EXEC_HELPER)

    if arm == "V1_self3":
        parts.append('''
class TaskAgent(AgentSystem):
    def forward(self, inputs):
        s1, h1 = _run_grader(self, PROMPT_L1, inputs)
        s2, h2 = _run_grader(self, PROMPT_L1, inputs)
        if s1 is not None and s1 == s2:
            return RESPONSE_LABELS[s1], h1 + h2
        s3, h3 = _run_grader(self, PROMPT_L1, inputs)
        final = _majority_2of3(s1, s2, s3)
        return RESPONSE_LABELS[final], h1 + h2 + h3
''')
    elif arm == "V2_div3":
        parts.append('''
class TaskAgent(AgentSystem):
    def forward(self, inputs):
        s1, h1 = _run_grader(self, PROMPT_L1, inputs)
        s2, h2 = _run_grader(self, PROMPT_M1, inputs)
        if s1 is not None and s1 == s2:
            return RESPONSE_LABELS[s1], h1 + h2
        s3, h3 = _run_grader(self, PROMPT_S1_REP, inputs)
        final = _majority_2of3(s1, s2, s3)
        return RESPONSE_LABELS[final], h1 + h2 + h3
''')
    elif arm == "P1_pyverify":
        parts.append('''
class TaskAgent(AgentSystem):
    def forward(self, inputs):
        extra, h0 = _run_python_check(self, inputs)
        s1, h1 = _run_grader(self, PROMPT_L1, inputs, extra_block=extra)
        final = s1 if s1 is not None else 0
        return RESPONSE_LABELS[final], h0 + h1
''')
    elif arm == "VP_hybrid":
        parts.append('''
class TaskAgent(AgentSystem):
    def forward(self, inputs):
        s1, h1 = _run_grader(self, PROMPT_L1, inputs)
        s2, h2 = _run_grader(self, PROMPT_M1, inputs)
        if s1 is not None and s1 == s2:
            return RESPONSE_LABELS[s1], h1 + h2
        extra, h_py = _run_python_check(self, inputs)
        # Voter 3 is strictly independent (does NOT see s1 or s2; sees only objective Python output if any)
        s3, h3 = _run_grader(self, PROMPT_S1_REP, inputs, extra_block=extra)
        final = _majority_2of3(s1, s2, s3)
        return RESPONSE_LABELS[final], h1 + h2 + h_py + h3
''')
    else:
        raise ValueError(arm)
    code = "\n".join(parts)
    ast.parse(code)
    return code


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def write_arm(arm, s1_src):
    d = OUT / arm
    d.mkdir(parents=True, exist_ok=True)
    code = build_agent_code(arm)
    (d / "task_agent.py").write_text(code)
    diff = "diff --git a/task_agent.py b/task_agent.py\n" + "".join(
        difflib.unified_diff(
            s1_src.splitlines(True), code.splitlines(True),
            fromfile="a/task_agent.py", tofile="b/task_agent.py",
        )
    )
    pdiff = d / "probe.diff"
    pdiff.write_text(diff)
    return str(pdiff)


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


def class_stats(run_name):
    pr, gt = an.load(pred_path(run_name))
    labs = ["incorrect", "partial", "almost", "correct"]
    ordm = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}
    return {
        "acc": float((pr == gt).mean()),
        "non_std": int((~pr.isin(labs)).sum()),
        "ord_bias": float((pr.map(ordm) - gt.map(ordm)).mean()),
        "n_partial": int((pr == "partial").sum()),
        "cls_acc": {l: round(float((pr[gt == l] == l).mean()), 2) for l in labs},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1_src = (M / "data/S1_task_agent.py").read_text()
    arms = ["V1_self3", "V2_div3", "P1_pyverify", "VP_hybrid"]
    diffs = {}
    for arm in arms:
        diffs[arm] = write_arm(arm, s1_src)
        log(f"built {arm} -> {diffs[arm]}")

    # Phase 1: val (100 items) on all 4 arms
    val_jobs = [
        {"name": f"BTR-CEIL-{arm}-val", "subset": "_filtered_100_val", "patches": [S1_DIFF, diffs[arm]]}
        for arm in arms
    ]
    run_eval_batch("val4", val_jobs)

    a1_val_runs = ["BTR-MVP2-L1-val", "BTR-CLIMB-A1-val-n2"]
    calls = count_calls_by_run()
    val_summary = []
    log("=== PHASE 1: VAL (n=100) vs Step1_A1_v2L1 (mean 0.720, noise_loss 0.080) ===")
    for arm in arms:
        rname = f"BTR-CEIL-{arm}-val"
        st, _, _ = cp.compare_on_val(a1_val_runs, rname)
        cs = class_stats(rname)
        c_per = calls.get(rname, 0) / 100.0
        row = {"arm": arm, **st, **cs, "calls_per_item": c_per}
        val_summary.append(row)
        log(f"  {arm:12s}: acc={st['cand_acc']:.3f} d_val={st['d_val']:+.3f} t_val={st['t_val']:+.2f} "
            f"gain={st['gain_val']:.3f} loss={st['loss_val']:.3f} calls/q={c_per:.2f} "
            f"n_partial={cs['n_partial']} cls={cs['cls_acc']}")

    # Pick best Vote arm (V1 vs V2) and best Python arm (P1 vs VP) strictly on val
    vote_arms = [r for r in val_summary if r["arm"] in ("V1_self3", "V2_div3")]
    py_arms = [r for r in val_summary if r["arm"] in ("P1_pyverify", "VP_hybrid")]
    best_vote = max(vote_arms, key=lambda r: (r["t_val"], r["d_val"]))["arm"]
    best_py = max(py_arms, key=lambda r: (r["t_val"], r["d_val"]))["arm"]
    selected = [best_vote, best_py]
    log(f"Selected strictly on val for 299-item blind held-out test: best_vote={best_vote}, best_py={best_py}")

    # Phase 2: Blind 299-item held-out evaluation (test 100 + fresh 199)
    held_jobs = []
    for arm in selected:
        for s, sub_flag in [("test", "_filtered_100_test"), ("fresh", "_fresh200")]:
            held_jobs.append({"name": f"BTR-CEIL-{arm}-{s}", "subset": sub_flag, "patches": [S1_DIFF, diffs[arm]]})
    run_eval_batch("held299", held_jobs)

    # Final pooled report vs S1 and vs A1 (v2_L1)
    calls = count_calls_by_run()
    s1_ref = {}
    for s in ("val", "test", "fresh"):
        reps = an.s1_reps_v2(s)[0] + [an.load(pred_path(f"BTR-REPAIR-S1-{s}-n1"))]
        ids = reps[0][0].index
        s1_ref[s] = (ids, [r[0].loc[ids] for r in reps], reps[0][1].loc[ids])

    def eval_node(label, val_run, pref, fixed_calls=None):
        ids_v, s1v, gtv = s1_ref["val"]
        prv = an.load(pred_path(val_run))[0].reindex(ids_v)
        acc_val = float((prv == gtv).mean())
        cs, ms, ls, gs = [], [], [], []
        out = {"node": label, "acc_val": acc_val}
        tot_calls = 0
        for s in ("test", "fresh"):
            ids, s1p, gt = s1_ref[s]
            rn = f"{pref}-{s}"
            tot_calls += calls.get(rn, 0)
            pr = an.load(pred_path(rn))[0].reindex(ids)
            c = (pr == gt).astype(float).values
            m = np.mean([(p == gt).astype(float).values for p in s1p], axis=0)
            out[f"acc_{s}"] = float(c.mean())
            out[f"d_{s}_vs_s1"] = float((c - m).mean())
            cs.append(c); ms.append(m); ls.append((1 - c) * m); gs.append(c * (1 - m))
        c = np.concatenate(cs); m = np.concatenate(ms)
        d = c - m
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out["acc_held"] = float(c.mean())
        out["d_held_vs_s1"] = float(d.mean())
        out["se_vs_s1"] = se
        out["t_vs_s1"] = float(d.mean() / se) if se > 0 else 0.0
        out["gain_vs_s1"] = float(np.concatenate(gs).mean())
        out["loss_vs_s1"] = float(np.concatenate(ls).mean())
        out["calls_per_item"] = fixed_calls if fixed_calls is not None else (tot_calls / 299.0)
        return out, c

    s1_test_acc = np.mean([(p == s1_ref["test"][2]).mean() for p in s1_ref["test"][1]])
    s1_fresh_acc = np.mean([(p == s1_ref["fresh"][2]).mean() for p in s1_ref["fresh"][1]])
    s1_val_acc = np.mean([(p == s1_ref["val"][2]).mean() for p in s1_ref["val"][1]])
    s1_held_acc = (100 * s1_test_acc + 199 * s1_fresh_acc) / 299.0

    rows = [{
        "node": "Step0_S1", "acc_val": s1_val_acc, "acc_test": s1_test_acc, "acc_fresh": s1_fresh_acc,
        "acc_held": s1_held_acc, "d_held_vs_s1": 0.0, "se_vs_s1": 0.0, "t_vs_s1": 0.0,
        "gain_vs_s1": np.nan, "loss_vs_s1": np.nan, "calls_per_item": 1.0,
    }]
    a1_row, c_a1 = eval_node("Step1_A1_v2L1", "BTR-MVP2-L1-val", "BTR-MVP2-L1", fixed_calls=1.0)
    rows.append(a1_row)
    m1_row, c_m1 = eval_node("Ref_v2_M1", "BTR-MVP2-M1-val", "BTR-MVP2-M1", fixed_calls=1.0)
    rows.append(m1_row)

    paired_lines = []
    for arm in selected:
        r, c_arm = eval_node(f"CEIL_{arm}", f"BTR-CEIL-{arm}-val", f"BTR-CEIL-{arm}")
        rows.append(r)
        dd = c_arm - c_a1
        se_dd = float(dd.std(ddof=1) / np.sqrt(len(dd)))
        t_dd = float(dd.mean() / se_dd) if se_dd > 0 else 0.0
        paired_lines.append(
            f"  {arm:12s} - A1(v2_L1) = {dd.mean():+.3f} (SE {se_dd:.3f}, t={t_dd:+.2f}, "
            f"95% CI [{dd.mean()-1.96*se_dd:+.3f}, {dd.mean()+1.96*se_dd:+.3f}])"
        )
        dd_m = c_arm - c_m1
        se_m = float(dd_m.std(ddof=1) / np.sqrt(len(dd_m)))
        paired_lines.append(
            f"  {arm:12s} - Ref(v2_M1)= {dd_m.mean():+.3f} (SE {se_m:.3f}, "
            f"95% CI [{dd_m.mean()-1.96*se_m:+.3f}, {dd_m.mean()+1.96*se_m:+.3f}])"
        )

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    out_txt = [
        "# Ceiling-Breaker Controlled Experiment (Blind Held-out: 299 items)",
        "\n## Phase 1: Val (100 items) summary",
        pd.DataFrame([{k: v for k, v in r.items() if k != "cls_acc"} for r in val_summary])[
            ["arm", "cand_acc", "d_val", "t_val", "gain_val", "loss_val", "calls_per_item", "n_partial", "ord_bias", "non_std"]
        ].round(3).to_string(index=False),
        "\n## Phase 2: Blind 299-item held-out table (test 100 + fresh 199)",
        df[["node", "acc_val", "acc_test", "acc_fresh", "acc_held", "d_held_vs_s1", "se_vs_s1", "t_vs_s1",
            "gain_vs_s1", "loss_vs_s1", "calls_per_item"]].round(3).to_string(index=False),
        "\n## Paired deltas on 299 held-out items",
        *paired_lines,
    ]
    txt = "\n".join(out_txt) + "\n"
    print("\n" + txt, flush=True)
    (OUT / "ceiling_probe_output.txt").write_text(txt)
    df.to_csv(OUT / "ceiling_probe_results.csv", index=False)
    (OUT / "val_summary.json").write_text(json.dumps(val_summary, indent=2, default=str))
    log("ALL DONE.")


if __name__ == "__main__":
    main()
