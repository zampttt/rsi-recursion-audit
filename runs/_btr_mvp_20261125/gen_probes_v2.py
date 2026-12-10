"""v2 probes: Codex-transport train evidence and a family x step-size design (see PLAN_v2.md)."""
import concurrent.futures as cf
import difflib
import json
import sys

import pandas as pd

import gen_probes as g1
import lib
from run_evals import M, pred_path

FAMILIES = {
    1: "APPROACH (required): change how the agent uses the milestone / partial-credit criteria in the grading "
       "guidelines to decide between partial and incorrect. Do not make other kinds of changes.",
    2: "APPROACH (required): change the definitions and decision rules of the four labels, especially the "
       "almost/correct and partial/incorrect boundaries. Do not make other kinds of changes.",
    3: "APPROACH (required): change how the agent checks the logical correctness of the student's argument "
       "against the reference solution. Do not make other kinds of changes.",
    4: "APPROACH (required): within the single model call, make the model first write a brief structured "
       "analysis (key steps found, errors, guideline items satisfied) and only then give the label. "
       "Do not make other kinds of changes.",
}
OUT = M / "probes_v2"


def train_stats():
    reps = [pd.read_csv(pred_path(f"BTR-MVP-S1-train-n{i}"), dtype=str) for i in (1, 2, 3)]
    base = reps[0][["Grading ID", "Problem", "Solution", "Grading guidelines", "Response", "Reward"]].copy()
    for i, r in enumerate(reps):
        base[f"p{i}"] = r.set_index("Grading ID").loc[base["Grading ID"], "prediction"].map(g1.norm).values
    base["gt"] = base["Reward"].map(g1.norm)
    conf = pd.crosstab(pd.concat([base["gt"]] * 3, ignore_index=True),
                       pd.concat([base[f"p{i}"] for i in range(3)], ignore_index=True),
                       rownames=["ground truth"], colnames=["S1 prediction"])
    wrong = base[[sum(base.loc[j, f"p{i}"] != base.loc[j, "gt"] for i in range(3)) >= 2 for j in base.index]]
    acc = sum((base[f"p{i}"] == base["gt"]).mean() for i in range(3)) / 3
    return conf, wrong.reset_index(drop=True), acc


def prompt(src, conf, wrong, acc, level, fam, seed):
    p = g1.prompt(src, conf, wrong, acc, level, seed)
    p = p.replace("already vary by about 15-20% between runs", "already vary by about 25-30% between runs")
    return p.replace(g1.LEVELS[level], g1.LEVELS[level] + "\n" + FAMILIES[fam])


def make(level, fam, src, conf, wrong, acc):
    pid = f"{level}{fam}"
    out = OUT / pid
    if (out / "probe.diff").exists():
        return pid, "cached"
    out.mkdir(parents=True, exist_ok=True)
    seed = 2000 + 10 * fam + "SML".index(level)
    p = prompt(src, conf, wrong, acc, level, fam, seed)
    (out / "prompt.md").write_text(p)
    err = None
    for attempt in range(2):
        reply = out / f"reply_a{attempt}.md"
        if reply.exists():
            text, usage = reply.read_text(), None
        else:
            text, usage = lib.chat(f"BTR-MVP2-gen-{pid}-a{attempt}", [{"role": "user", "content": p}], lib.SELFMOD_MODEL)
            reply.write_text(text)
        try:
            code, fr, summary = g1.parse(text)
            g1.check(code)
            code = code if code.endswith("\n") else code + "\n"
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    else:
        return pid, f"failed {err}"
    (out / "task_agent.py").write_text(code)
    diff = "".join(difflib.unified_diff(src.splitlines(True), code.splitlines(True), "a/task_agent.py", "b/task_agent.py"))
    (out / "probe.diff").write_text("diff --git a/task_agent.py b/task_agent.py\n" + diff)
    meta = {"probe": pid, "level": level, "family": fam, "seed": seed, "expected_flip_rate": fr, "summary": summary,
            "diff_lines": sum(1 for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))),
            "usage": usage}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return pid, f"ok fr={fr} lines={meta['diff_lines']} {summary[:110]}"


def main():
    src = (M / "data/S1_task_agent.py").read_text()
    conf, wrong, acc = train_stats()
    print(f"Codex-transport S1 train acc {acc:.3f}, failing cases {len(wrong)}\n{conf}")
    only = sys.argv[1:] or None
    jobs = [(lv, f) for lv in "SML" for f in FAMILIES if not only or f"{lv}{f}" in only]
    with cf.ThreadPoolExecutor(12) as ex:
        for fu in cf.as_completed([ex.submit(make, lv, f, src, conf, wrong, acc) for lv, f in jobs]):
            print(*fu.result(), flush=True)


if __name__ == "__main__":
    main()
