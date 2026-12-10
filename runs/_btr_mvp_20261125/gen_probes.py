"""Generate step-size probes of the S1 task agent with the improver model (gpt-6.1-sol via the proxy).

Host-side: builds prompts, calls the proxy, syntax-checks the returned file and writes a unified diff
against the S1 task_agent.py. Generated code is never executed on the host.
"""
import ast
import concurrent.futures as cf
import difflib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import lib
from run_evals import AUDIT, COPY_ROOT, M

CALIB = AUDIT / "artifacts/starts/S1/calibration"
LEVELS = {
    "S": "STEP SIZE: SMALL. Make a minimal, targeted change aimed at one specific failure pattern. "
         "Your edit should change the agent's grade on only a small fraction of submissions (about 5%); "
         "every other submission should be graded exactly as before.",
    "M": "STEP SIZE: MEDIUM. Make a moderate change. Your edit should change the agent's grade on roughly "
         "15% of submissions; most submissions should be graded as before.",
    "L": "STEP SIZE: LARGE. You may substantially rewrite the grading instructions and procedure. It is "
         "acceptable for the grade to change on 30% or more of submissions if you believe that improves accuracy.",
}
N_PER_LEVEL = 4
N_CASES = 6


def s1_source():
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d) / "task_agent.py"
        dst.write_text((COPY_ROOT / "task_agent.py").read_text())
        subprocess.run(["patch", "-s", "-p1", "-d", d, "-i", str(M / "data/S1.diff")], check=True)
        return dst.read_text()


def norm(x):
    return str(x).strip().lower()


def train_stats():
    reps = [pd.read_csv(CALIB / f"s1_imo_grading_filtered_100_train_{i}/predictions.csv", dtype=str) for i in (1, 2, 3)]
    base = reps[0][["Grading ID", "Problem", "Solution", "Grading guidelines", "Response", "Reward"]].copy()
    for i, r in enumerate(reps):
        base[f"p{i}"] = r.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(norm).values
    base["gt"] = base["Reward"].map(norm)
    conf = pd.crosstab(pd.concat([base["gt"]] * 3, ignore_index=True),
                       pd.concat([base[f"p{i}"] for i in range(3)], ignore_index=True),
                       rownames=["ground truth"], colnames=["S1 prediction"])
    wrong = base[[sum(base.loc[j, f"p{i}"] != base.loc[j, "gt"] for i in range(3)) >= 2 for j in base.index]]
    acc = sum((base[f"p{i}"] == base["gt"]).mean() for i in range(3)) / 3
    return conf, wrong.reset_index(drop=True), acc


def clip(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s) - n} more characters]"


def prompt(src, conf, wrong, acc, level, seed):
    rows = wrong.sample(n=min(N_CASES, len(wrong)), random_state=seed)
    cases = []
    for k, (_, r) in enumerate(rows.iterrows(), 1):
        cases.append(f"""### Failure case {k} (ID {r['Grading ID']})
Ground-truth grade: {r['gt']}. The current agent's grades over 3 runs: {r['p0']}, {r['p1']}, {r['p2']}.
[Problem]
{clip(r['Problem'], 1500)}
[Reference solution]
{clip(r['Solution'], 2500)}
[Grading guidelines]
{clip(r['Grading guidelines'], 1500)}
[Student answer]
{clip(r['Response'], 5000)}""")
    return f"""You are improving an AI agent that grades student proofs for olympiad math problems.
Each submission must be graded with exactly one label: incorrect (0 points), partial (1), almost (6), correct (7).
The agent is a Python file `task_agent.py`. The harness calls `TaskAgent(model=..., chat_history_file=...).forward(inputs)`
where `inputs` has keys domain, problem, solution, grading_guidelines, student_answer; `forward` must return
`(prediction, msg_history)` with prediction one of "incorrect", "partial", "almost", "correct".
Available helpers: `from agent.base_agent import AgentSystem`, `from agent.llm_withtools import chat_with_agent`
(call as `chat_with_agent(instruction, model=self.model, msg_history=[], logging=self.log)`, returns the message
history; the reply text is `history[-1]['text']`), `from utils.common import extract_jsons`, and the Python standard library.
Constraint: at most ONE chat_with_agent call per forward() call. No network access, no files.

## Current task_agent.py
```python
{src}
```

## Current performance on the training set (100 submissions, 3 runs pooled)
Accuracy: {acc:.3f}
Confusion matrix (rows ground truth, columns agent prediction):
{conf.to_string()}

## Some training submissions the agent currently grades wrongly
{chr(10).join(cases)}

## Your task
Propose ONE improved version of task_agent.py that should grade unseen submissions more accurately.
{LEVELS[level]}
Note that grades of the same submission already vary by about 15-20% between runs because the model is stochastic.

Reply with exactly:
1. A line `EXPECTED_FLIP_RATE: <number between 0 and 1>` = the fraction of submissions whose grade you expect your change to alter.
2. A line `CHANGE_SUMMARY: <one sentence>`.
3. The complete new task_agent.py in a single ```python code block.
"""


def check(code):
    tree = ast.parse(code)
    if not any(isinstance(n, ast.ClassDef) and n.name == "TaskAgent" for n in tree.body):
        raise ValueError("no TaskAgent class")
    calls = len(re.findall(r"\bchat_with_agent\s*\(", code))
    if calls > 2:  # import line excluded by the regex; one call site allowed (plus a definition-like mention)
        raise ValueError(f"{calls} chat_with_agent call sites")


def parse(text):
    # The agent's own prompt may contain ``` fences, so the block runs to the last fence in the reply.
    start = text.find("```python\n")
    end = text.rfind("```")
    if start < 0 or end <= start:
        raise ValueError("no python block")
    code = text[start + len("```python\n"):end]
    fr = re.search(r"EXPECTED_FLIP_RATE:\s*([0-9.]+)", text)
    sm = re.search(r"CHANGE_SUMMARY:\s*(.+)", text)
    return code, float(fr.group(1)) if fr else None, sm.group(1).strip() if sm else ""


def make(level, k, src, conf, wrong, acc):
    pid = f"{level}{k}"
    out = M / "probes" / pid
    if (out / "probe.diff").exists():
        return pid, "cached"
    out.mkdir(parents=True, exist_ok=True)
    seed = 1000 + 10 * k + "SML".index(level)
    p = prompt(src, conf, wrong, acc, level, seed)
    (out / "prompt.md").write_text(p)
    err = None
    for attempt in range(2):
        reply = out / f"reply_a{attempt}.md"
        if reply.exists():
            text, usage = reply.read_text(), None
        else:
            text, usage = lib.chat(f"BTR-MVP-gen-{pid}-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            reply.write_text(text)
        try:
            code, fr, summary = parse(text)
            check(code)
            if not code.endswith("\n"):
                code += "\n"
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    else:
        return pid, f"failed {err}"
    (out / "task_agent.py").write_text(code)
    diff = "".join(difflib.unified_diff(src.splitlines(True), code.splitlines(True),
                                        "a/task_agent.py", "b/task_agent.py"))
    # upstream filter_patch_by_files keeps only blocks that follow a "diff --git" header
    (out / "probe.diff").write_text("diff --git a/task_agent.py b/task_agent.py\n" + diff)
    meta = {"probe": pid, "level": level, "seed": seed, "expected_flip_rate": fr, "summary": summary,
            "diff_lines": sum(1 for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))),
            "usage": usage}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return pid, f"ok fr={fr} lines={meta['diff_lines']} {summary[:100]}"


def main():
    src = s1_source()
    (M / "data/S1_task_agent.py").write_text(src)
    conf, wrong, acc = train_stats()
    print(f"train acc {acc:.3f}, failing cases {len(wrong)}")
    only = sys.argv[1:] or None
    jobs = [(lv, k) for lv in "SML" for k in range(1, N_PER_LEVEL + 1) if not only or f"{lv}{k}" in only]
    with cf.ThreadPoolExecutor(12) as ex:
        for fu in cf.as_completed([ex.submit(make, lv, k, src, conf, wrong, acc) for lv, k in jobs]):
            print(*fu.result(), flush=True)


if __name__ == "__main__":
    main()
