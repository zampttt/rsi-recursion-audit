#!/usr/bin/env python3
"""Error-Book Meta-RSI driver: evolve a domain-agnostic `improver.py` on paper_review
using Error-Book Meta-Repair (EB-Meta) vs compute-matched Greedy, then blind-test on
held-out paper_review parents (meas100) and cross-domain imo_grading (filtered_100_test).

Usage: python eb_meta_driver.py p1 | analyze
"""
import concurrent.futures as cf
import fcntl
import json
import math
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "meta_rsi_exp"))
sys.path.insert(0, str(ROOT))

import env_core as ec  # noqa: E402
import meta_rsi_main as mm  # noqa: E402
import p1_step_control as p1  # noqa: E402
import paper_review_main as pm  # noqa: E402

log = ec.log
LOCK = threading.RLock()
PFX = "EB"

# ---------------------------------------------------------------- parent definitions
def build_parent_specs(outd):
    s = json.loads((pm.MAIN_OUT / "state.json").read_text())
    pdir = outd / "parent_diffs"
    pdir.mkdir(parents=True, exist_ok=True)

    def pr_node(pid, h=None, role="train"):
        if h is None:
            return {
                "pid": pid, "domain": "paper_review", "role": role, "hash": "S0_PR_BAL",
                "code_path": str(pm.S0_CODE_PATH), "diff": str(pm.S0_DIFF_PATH),
                "train_runs": list(mm.S0_NODE["train_runs"]),
                "val_runs": list(mm.S0_NODE["valA_runs"]),
                "valB_runs": list(mm.S0_NODE["valB_runs"]),
                "meas_runs": list(mm.S0_NODE["meas_runs"]),
            }
        cd = p1.find_code_dir(h)
        v = s["parent_prep_cache"][h]
        return {
            "pid": pid, "domain": "paper_review", "role": role, "hash": h,
            "code_path": str(cd / "task_agent.py"), "diff": str(cd / "probe.diff"),
            "train_runs": [v["train_run"]],
            "val_runs": list(v["val_runs"]),
            "valB_runs": [],
            "meas_runs": [],
        }

    def imo_node(pid, src_path, existing):
        code = Path(src_path).read_text()
        d_out = pdir / pid
        diff_path = d_out / "probe.diff"
        code_path = d_out / "task_agent.py"
        if not diff_path.exists():
            ec.write_task_diff(d_out, code, {"pid": pid, "hash": pm.code_hash(code)})
        return {
            "pid": pid, "domain": "imo_grading", "role": "cross_domain", "hash": pm.code_hash(code),
            "code_path": str(code_path), "diff": str(diff_path),
            "train_runs": list(existing.get("train", [])),
            "val_runs": list(existing.get("val", [])),
            "test_runs": list(existing.get("test", [])),
        }

    pr_train = [
        pr_node("PR_S0", None, "train"),
        pr_node("PR_3654", "365498e72a", "train"),
        pr_node("PR_85b3", "85b3107152", "train"),
    ]
    pr_held = [
        pr_node("PR_d562", "d56201c986", "heldout"),
        pr_node("PR_1147", "11472255bb", "heldout"),
        pr_node("PR_c3a0", "c3a0ff5ca1", "heldout"),
        pr_node("PR_4eef", "4eef669169", "heldout"),
    ]
    imo_test = [
        imo_node("IMO_S1base", ROOT / "data/S1_task_agent.py", {
            "train": ["BTR-MVP-S1-train-n1", "BTR-MVP-S1-train-n2", "BTR-MVP-S1-train-n3"],
            "val": ["BTR-MVP-S1-val-n1", "BTR-MVP-S1-val-n2", "BTR-MVP-S1-val-n3"],
            "test": ["BTR-MVP-S1-test-n1", "BTR-MVP-S1-test-n2", "BTR-MVP-S1-test-n3"],
        }),
        imo_node("IMO_L2", ROOT / "probes/L2/task_agent.py", {
            "train": [],
            "val": ["BTR-MVP-L2-val"],
            "test": ["BTR-MVP-L2-test", "BTR-MVP2-L2-test"],
        }),
        imo_node("IMO_S1probe", ROOT / "probes/S1/task_agent.py", {
            "train": [],
            "val": ["BTR-MVP-S1-val"],
            "test": ["BTR-MVP-S1-test"],
        }),
    ]
    return {"pr_train": pr_train, "pr_held": pr_held, "imo_test": imo_test}


def prep_parents(parents, need_splits):
    jobs = []
    for p in parents:
        for split, n in need_splits.items():
            lst = p.setdefault(f"{split}_runs", [])
            lst[:] = [r for r in lst if ec.load_preds(p["domain"], r) is not None]
            k = 1
            while len(lst) < n:
                rid = f"{PFX}-PAR-{p['pid']}-{split}-n{k}"
                k += 1
                if rid not in lst:
                    lst.append(rid)
                    jobs.append({"domain": p["domain"], "run_id": rid, "split": split, "diff_path": p["diff"]})
    if jobs:
        log(f"preparing {len(jobs)} missing parent baseline evals")
        ec.evaluate_batch(jobs, "parent_prep", "parent_baseline")
    for p in parents:
        for split, n in need_splits.items():
            ok = [r for r in p[f"{split}_runs"] if ec.load_preds(p["domain"], r) is not None]
            if len(ok) < min(n, 1):
                raise RuntimeError(f"parent {p['pid']} missing usable {split} runs")
            p[f"{split}_runs"] = ok


# ---------------------------------------------------------------- meta-evaluation
def run_one_parent(imp_code, imp_tag, parent, eval_split, out_dir, seed):
    pid = parent["pid"]
    domain = parent["domain"]
    pdir = Path(out_dir) / f"p_{pid}"
    res_file = pdir / "result.json"
    if res_file.exists():
        rec = json.loads(res_file.read_text())
        rid = rec.get("out_run_id") or f"{PFX}-{imp_tag}-{pid}-OUT-{eval_split}"
        if rec.get("crashed") or ec.load_preds(domain, rid) is not None:
            return rec

    pdir.mkdir(parents=True, exist_ok=True)
    parent_src = Path(parent["code_path"]).read_text()
    env = ec.ImproverEnv(domain, parent, pdir / "env_work", f"{PFX}-{imp_tag}-{pid}", seed=seed, max_llm=3, max_eval=2)
    crashed, crash_err, child_code = False, "", None
    try:
        child_code = ec.run_improver_sandboxed(imp_code, parent_src, env)
    except Exception as e:
        crashed = True
        crash_err = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}"
        log(f"  [{imp_tag} on {pid}] improver CRASHED: {type(e).__name__}: {e}")

    (pdir / "trace.json").write_text(json.dumps(env.trace, indent=1))
    child_hash = None
    identical = False
    out_run_id = None
    if not crashed:
        child_hash = pm.code_hash(child_code)
        out_run_id = f"{PFX}-{imp_tag}-{pid}-OUT-{eval_split}-{child_hash[:10]}"
        identical = child_code.strip() == parent_src.strip()
        diff_path, _ = ec.write_task_diff(pdir / "child", child_code, {"hash": child_hash, "identical": identical})
        ec.evaluate_batch([{"domain": domain, "run_id": out_run_id, "split": eval_split, "diff_path": diff_path}],
                          imp_tag, f"meta_eval_{eval_split}")
        st = ec.two_ledger(domain, eval_split, parent[f"{eval_split}_runs"], out_run_id)
    else:
        st = ec.two_ledger(domain, eval_split, parent[f"{eval_split}_runs"], None)

    rec = {
        "pid": pid, "domain": domain, "eval_split": eval_split, "out_run_id": out_run_id,
        "crashed": crashed, "crash_err": crash_err[:600], "child_hash": child_hash,
        "identical_to_parent": identical, "llm_used": env.llm_used, "eval_used": env.eval_used,
        "trace": env.trace,
        "parent_acc": st["parent_acc"], "cand_acc": st["cand_acc"], "delta": st["delta"],
        "gain": st["gain"], "loss": st["loss"], "noise_loss": st["noise_loss"],
        "excess_loss": st["excess_loss"], "flip": st["flip"], "n_invalid": st["n_invalid"],
        "per_class": st["per_class"], "confusion": st["confusion"],
        "n_regressions": len(st["regressions"]), "n_improvements": len(st["improvements"]),
        "sample_regressions": [
            {"qid": r["qid"], "gt": r["gt"], "cand_pred": r["cand_pred"], "p_ok": round(r["p_ok"], 2)}
            for r in st["regressions"][:6]
        ],
    }
    res_file.write_text(json.dumps(rec, indent=1))
    return rec


def meta_eval(imp_code, imp_tag, parents, eval_split, out_dir, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = out_dir / "meta_eval.json"
    if mf.exists():
        return json.loads(mf.read_text())
    (out_dir / "improver.py").write_text(imp_code)
    with cf.ThreadPoolExecutor(min(len(parents), 4)) as ex:
        futs = [ex.submit(run_one_parent, imp_code, imp_tag, p, eval_split, out_dir, seed + i * 17)
                for i, p in enumerate(parents)]
        per_p = [f.result() for f in futs]
    summary = {
        "tag": imp_tag, "eval_split": eval_split, "n_parents": len(per_p),
        "n_crashed": sum(1 for r in per_p if r["crashed"]),
        "mean_parent_acc": float(np.mean([r["parent_acc"] for r in per_p])),
        "mean_cand_acc": float(np.mean([r["cand_acc"] for r in per_p])),
        "mean_N": float(np.mean([r["delta"] for r in per_p])),
        "mean_G": float(np.mean([r["gain"] for r in per_p])),
        "mean_L": float(np.mean([r["loss"] for r in per_p])),
        "mean_L_ex": float(np.mean([r["excess_loss"] for r in per_p])),
        "mean_flip": float(np.mean([r["flip"] for r in per_p])),
        "mean_llm_used": float(np.mean([r["llm_used"] for r in per_p])),
        "mean_eval_used": float(np.mean([r["eval_used"] for r in per_p])),
        "per_parent": per_p,
    }
    mf.write_text(json.dumps(summary, indent=1))
    log(f"META_EVAL {imp_tag} ({eval_split}): N={summary['mean_N']:+.3f} L_ex={summary['mean_L_ex']:+.3f} "
        f"acc={summary['mean_cand_acc']:.3f} crash={summary['n_crashed']}/{len(per_p)}")
    return summary


# ---------------------------------------------------------------- meta two-ledger (improver level)
def meta_ledger(base_me, cand_me):
    by_b = {r["pid"]: r for r in base_me["per_parent"]}
    rows = []
    tot_items = tot_mgain = tot_mloss = 0
    for rc in cand_me["per_parent"]:
        pid = rc["pid"]
        rb = by_b[pid]
        dN = rc["delta"] - rb["delta"]
        dL = rc["excess_loss"] - rb["excess_loss"]
        # item-level meta-gain & meta-loss across the eval_split
        domain, split = rc["domain"], rc["eval_split"]
        df = ec.load_split(domain, split)
        gt = df["gt"]
        pb = ec.load_preds(domain, rb["out_run_id"]) if not rb["crashed"] else None
        pc = ec.load_preds(domain, rc["out_run_id"]) if not rc["crashed"] else None
        ok_b = (pb.reindex(df.index).fillna("None") == gt) if pb is not None else pd.Series(False, index=df.index)
        ok_c = (pc.reindex(df.index).fillna("None") == gt) if pc is not None else pd.Series(False, index=df.index)
        mg = int((ok_c & ~ok_b).sum())
        ml = int((~ok_c & ok_b).sum())
        tot_items += len(df)
        tot_mgain += mg
        tot_mloss += ml
        rows.append({
            "pid": pid, "base_N": rb["delta"], "cand_N": rc["delta"], "dN": dN,
            "base_L_ex": rb["excess_loss"], "cand_L_ex": rc["excess_loss"], "dL_ex": dL,
            "base_acc": rb["cand_acc"], "cand_acc": rc["cand_acc"],
            "crashed": rc["crashed"], "meta_gain_items": mg, "meta_loss_items": ml,
            "regressed": rc["crashed"] or dN < -0.005 or dL > 0.02,
            "improved": (not rc["crashed"]) and (dN > 0.005 or (dL < -0.02 and dN >= -0.005)),
        })
    return {
        "dN_mean": cand_me["mean_N"] - base_me["mean_N"],
        "dL_ex_mean": cand_me["mean_L_ex"] - base_me["mean_L_ex"],
        "meta_gain_rate": tot_mgain / max(1, tot_items),
        "meta_loss_rate": tot_mloss / max(1, tot_items),
        "n_regressed_parents": sum(r["regressed"] for r in rows),
        "n_improved_parents": sum(r["improved"] for r in rows),
        "worst_parent_dN": min(r["dN"] for r in rows),
        "per_parent": rows,
    }


# ---------------------------------------------------------------- improver generation prompts
ENV_DOC = """## Standard `env` API available to `improve(parent_code, env)`
- `env.task_spec`: dict with keys `domain`, `description`, `input_description`, `valid_labels` (list of valid lowercase label strings), `output_contract`, `max_llm` (3), `max_eval` (2).
- `env.parent_eval(split)` (`split` in `"train"`, `"val"`): free (cached). Returns dict:
  `acc`, `parent_runs_acc`, `n`, `n_invalid`, `noise_loss`, `noise_flip`, `per_class` (`{label: {"n", "acc"}}`), `confusion` (str), `wrong_cases` (list of `{"qid", "gt", "pred", "excerpt"}`).
- `env.llm(prompt)` -> `str`: calls the code-modifying LLM. **Hard budget: at most 3 calls per `improve()` run.**
- `env.evaluate(code, split)` (`split` in `"train"`, `"val"`): validates and runs `code` on 100 examples. **Hard budget: at most 2 calls per `improve()` run.** Returns dict with `ok`, `acc`, `n_invalid`, `per_class`, `confusion`, `wrong_cases`, `ledger` (`parent_acc`, `cand_acc`, `delta`, `gain`, `loss`, `noise_loss`, `excess_loss`, `flip`).
- `env.compare(parent_ev, cand_ev)` -> dict (free): two-ledger comparison between parent and candidate on that split, returning `parent_acc`, `cand_acc`, `delta`, `gain`, `loss`, `noise_loss`, `excess_loss`, `flip`, `n_invalid`, `per_class` (`{label: {"n", "parent_acc", "cand_acc", "gain_sum", "loss_sum"}}`), `confusion`, `regressions` (list of `{"qid", "gt", "parent_preds", "cand_pred", "p_ok", "excerpt"}`), `improvements` (same fields).
- `env.validate(code)` -> `(bool, err_str)` (free): AST + contract validator for `task_agent.py`.
- `env.extract_python(reply_text)` -> `str | None` (free): extracts the Python code block from an LLM reply.
- `env.sample_stratified(cases, n=6, seed=None)` -> list (free): balanced sampling across ground-truth classes.
- `env.log(msg)` (free): records a brief diagnostic note into the execution trace.

## Hard rules for `improver.py`
1. Define top-level `def improve(parent_code, env):` returning a valid `task_agent.py` string.
2. Allowed imports ONLY: `re, json, math, random, collections, statistics, itertools, difflib, textwrap, string, copy, functools, typing`. No file I/O, no network, no subprocesses, no dunder attribute access.
3. **STRICTLY DOMAIN-AGNOSTIC**: Your `improver.py` will later be tested UNCHANGED on completely different domains (different tasks, different numbers of classes, different label names). Read task description, input format, output contract, and `valid_labels` dynamically from `env.task_spec` and `per_class`. NEVER hardcode domain-specific words or label names (such as paper-review terms or `'accept'`/`'reject'`).
4. Respect budgets (`env.llm_used < env.max_llm`, `env.eval_used < env.max_eval`) and handle failed extractions/validations cleanly so `improve()` never crashes."""


def fmt_me_table(me):
    lines = [
        f"Mean across {me['n_parents']} training parents: parent_acc={me['mean_parent_acc']:.3f}, "
        f"child_acc={me['mean_cand_acc']:.3f}, mean_N={me['mean_N']:+.3f}, mean_G={me['mean_G']:.3f}, "
        f"mean_L={me['mean_L']:.3f}, mean_L_ex={me['mean_L_ex']:+.3f}, crashes={me['n_crashed']}"
    ]
    for r in me["per_parent"]:
        cls_s = ", ".join(f"{k}:{v['parent_acc']:.2f}->{v['cand_acc']:.2f}" for k, v in r["per_class"].items())
        lines.append(
            f"  - {r['pid']}: parent={r['parent_acc']:.3f} -> child={r['cand_acc']:.3f} "
            f"(N={r['delta']:+.3f}, gain={r['gain']:.3f}, loss={r['loss']:.3f}, L_ex={r['excess_loss']:+.3f}, "
            f"flip={r['flip']:.2f}, llm={r['llm_used']}/3, eval={r['eval_used']}/2, crashed={r['crashed']}) | per-class: {cls_s}"
        )
    return "\n".join(lines)


def fmt_trace(trace):
    out = []
    for e in trace[-12:]:
        ev = e.get("event")
        if ev == "evaluate":
            out.append(f"  eval[{e['idx']}] {e['split']}: acc={e['acc']:.3f}, gain={e['gain']:.3f}, loss={e['loss']:.3f}, L_ex={e['excess_loss']:+.3f}, inv={e['n_invalid']}")
        elif ev == "llm":
            out.append(f"  llm[{e['idx']}]: prompt={e['prompt_chars']}ch -> reply={e['reply_chars']}ch | {e.get('summary','')}")
        elif ev == "log":
            out.append(f"  log: {e['msg']}")
        elif ev == "evaluate_invalid":
            out.append(f"  eval_invalid ({e['split']}): {e['err']}")
    return "\n".join(out) if out else "  (empty trace)"


def propose_improver_prompt(cur_code, cur_me, gen, proposal_idx, memory_lines):
    mem_block = ("\n## Recent meta-evolution history\n" + "\n".join(memory_lines[-6:])) if memory_lines else ""
    return f"""You are performing META-LEVEL SELF-IMPROVEMENT: modify `improver.py` so that it becomes a strictly better,
domain-agnostic agent-improver within the fixed budget (`max_llm=3`, `max_eval=2` per target parent).

Generation {gen}, Improver Proposal #{proposal_idx}.

Goal: increase average net accuracy gain (`mean_N`) AND reduce average excess regression loss (`mean_L_ex`)
across DIVERSE parent agents (over-conservative parents, over-aggressive parents, and already-strong parents),
without overfitting to any single parent or domain.

{ENV_DOC}

## Current `improver.py` performance on held-out meta-selection split (valB)
{fmt_me_table(cur_me)}
{mem_block}

## Current `improver.py`
```python
{cur_code}
```

Think carefully about WHY the current `improver.py` loses accuracy or causes high excess loss on some parents
(for example: how it diagnoses parent bias from `per_class` / `confusion`, how it uses the 2-eval and 3-llm budget,
whether it inspects `env.compare()` two-ledger gain/loss diagnostics after the first edit and performs a targeted
surgical repair or rollback guard before returning, and how it adapts to already-strong vs badly biased parents).

Reply with:
1. A line `CHANGE_SUMMARY: <one concise sentence describing the algorithmic improvement to improver.py>`.
2. The complete revised `improver.py` in a single ```python code block."""


def repair_improver_prompt(base_code, base_me, cand_code, cand_me, ml, gen):
    by_c = {r["pid"]: r for r in cand_me["per_parent"]}
    by_b = {r["pid"]: r for r in base_me["per_parent"]}
    comp_rows = []
    for r in ml["per_parent"]:
        comp_rows.append(
            f"  - {r['pid']}: base_N={r['base_N']:+.3f} -> cand_N={r['cand_N']:+.3f} (dN={r['dN']:+.3f}) | "
            f"base_L_ex={r['base_L_ex']:+.3f} -> cand_L_ex={r['cand_L_ex']:+.3f} (dL_ex={r['dL_ex']:+.3f}) | "
            f"item meta_gain={r['meta_gain_items']}, meta_loss={r['meta_loss_items']}, crashed={r['crashed']}"
        )

    reg_parents = sorted([r for r in ml["per_parent"] if r["regressed"]], key=lambda x: (not x["crashed"], x["dN"]))[:2]
    imp_parents = sorted([r for r in ml["per_parent"] if r["improved"]], key=lambda x: -x["dN"])[:1]

    def fmt_diag(r, kind):
        rc, rb = by_c[r["pid"]], by_b[r["pid"]]
        cls_c = ", ".join(f"{k}: p={v['parent_acc']:.2f}->c={v['cand_acc']:.2f} (g={v['gain_sum']:.1f}, l={v['loss_sum']:.1f})"
                          for k, v in rc["per_class"].items())
        err_blk = f"\nCRASH ERROR:\n{rc['crash_err']}\n" if rc["crashed"] else ""
        return (
            f"### {kind}: Parent {r['pid']} (parent_acc={rc['parent_acc']:.3f})\n"
            f"Base improver child: acc={rb['cand_acc']:.3f}, N={rb['delta']:+.3f}, L_ex={rb['excess_loss']:+.3f}\n"
            f"Candidate improver child: acc={rc['cand_acc']:.3f}, N={rc['delta']:+.3f}, L_ex={rc['excess_loss']:+.3f}, "
            f"flip={rc['flip']:.2f}, invalid={rc['n_invalid']}, crashed={rc['crashed']}\n"
            f"Candidate child per-class on meta-val: {cls_c}{err_blk}\n"
            f"Candidate improver execution trace on {r['pid']}:\n{fmt_trace(rc['trace'])}\n"
            f"Candidate child confusion matrix on meta-val:\n{rc['confusion']}"
        )

    reg_txt = "\n\n".join(fmt_diag(r, "META-REGRESSION (must fix)") for r in reg_parents) \
        or "(No single parent regressed strongly; focus on cutting remaining excess loss cleanly without losing gains.)"
    imp_txt = "\n\n".join(fmt_diag(r, "META-IMPROVEMENT (must preserve)") for r in imp_parents) or "(None)"

    return f"""You are performing ERROR-BOOK META-REPAIR on `improver.py` (Generation {gen}).
The candidate `improver.py` made genuine progress on some parents, or tried a promising algorithmic idea,
but caused META-REGRESSIONS (higher excess loss, lower accuracy, or runtime failures) on other parents.

Goal: Surgically repair the candidate `improver.py` so that it ELIMINATES the meta-regressions below
while STRICTLY PRESERVING its improvements.
- Do NOT simply revert to the base `improver.py`.
- Keep the fix general and domain-agnostic (do NOT hardcode domain terms or specific parent IDs).
- Respect all sandbox and budget rules.

{ENV_DOC}

## Meta-level two-ledger comparison (base improver vs candidate improver on valB)
Mean dN = {ml['dN_mean']:+.3f} | Mean dL_ex = {ml['dL_ex_mean']:+.3f}
Item-level meta-gain rate = {ml['meta_gain_rate']:.3f} | meta-loss rate = {ml['meta_loss_rate']:.3f}
Per-parent comparison:
{chr(10).join(comp_rows)}

## Base `improver.py`
```python
{base_code}
```

## Candidate `improver.py` (to repair)
```python
{cand_code}
```

## Error Book: META-REGRESSION cases (base improver did better, candidate improver regressed)
{reg_txt}

## Wins to preserve: META-IMPROVEMENT cases
{imp_txt}

Reply with:
1. A line `CHANGE_SUMMARY: <one concise sentence describing the surgical repair to improver.py>`.
2. The complete repaired `improver.py` in a single ```python code block."""


def generate_improver(out_dir, run_id, prompt, who, purpose):
    out_dir = Path(out_dir)
    mf = out_dir / "meta.json"
    if mf.exists():
        meta = json.loads(mf.read_text())
        code = (out_dir / "improver.py").read_text() if (out_dir / "improver.py").exists() else None
        return code, meta
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.md").write_text(prompt)
    err = None
    for attempt in range(4):
        rf = out_dir / f"reply_a{attempt}.md"
        if rf.exists():
            text = rf.read_text()
        else:
            p_try = prompt if not err else (
                prompt + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION WITH:\n{err}\n"
                         "Fix the error carefully (must define `def improve(parent_code, env):`, only allowed imports, "
                         "no forbidden builtins or dunder attributes, strictly domain-agnostic without hardcoding "
                         "domain words or label names) and return the complete `improver.py` in a single ```python block."
            )
            text = ec.chat_selfmod(f"{run_id}-a{attempt}", p_try, who, purpose)
            rf.write_text(text)
        try:
            code = ec.extract_fenced_python(text)
            if not code:
                raise ValueError("No ```python code block found")
            ec.validate_improver_code(code)
            sm = re.search(r"CHANGE_SUMMARY:\s*(.+)", text)
            meta = {"ok": True, "attempts": attempt + 1, "hash": pm.code_hash(code),
                    "summary": sm.group(1).strip()[:240] if sm else ""}
            (out_dir / "improver.py").write_text(code)
            mf.write_text(json.dumps(meta, indent=1))
            return code, meta
        except Exception as e:
            err = repr(e)
    meta = {"ok": False, "error": err}
    mf.write_text(json.dumps(meta, indent=1))
    log(f"  [{who}] improver generation FAILED after 4 attempts: {err[:160]}")
    return None, meta


# ---------------------------------------------------------------- evolution arms
def eb_accept_choice(base_me, cands):
    """Select best among (label, code, meta, me, ml) under EB-Meta acceptance gate."""
    feasible = []
    for item in cands:
        _, _, _, me, ml = item
        if me["n_crashed"] > 0:
            continue
        # No severe single-parent meta-regression (> 0.04 drop vs current improver)
        if ml["worst_parent_dN"] < -0.04:
            continue
        better_N = ml["dN_mean"] > 0.001
        cleaner = (ml["dL_ex_mean"] < -0.01) and (ml["dN_mean"] >= -0.005)
        if better_N or cleaner:
            # Prefer higher mean_N, tie-break by lower mean_L_ex
            feasible.append((me["mean_N"], -me["mean_L_ex"], item))
    if not feasible:
        return None
    feasible.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return feasible[0][2]


def run_arm(arm, m0_code, m0_me, train_parents, gens, outd, seed):
    arm_dir = outd / f"arm_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    sf = arm_dir / "state.json"
    if sf.exists():
        st = json.loads(sf.read_text())
    else:
        st = {
            "arm": arm, "done_gen": 0,
            "cur_tag": "M0", "cur_code_path": str(HERE / "m0_baseline.py"),
            "cur_me": m0_me, "memory": [], "history": [],
        }
        sf.write_text(json.dumps(st, indent=1))

    for g in range(st["done_gen"] + 1, gens + 1):
        gdir = arm_dir / f"g{g}"
        cur_code = Path(st["cur_code_path"]).read_text()
        cur_me = st["cur_me"]
        rec = {"gen": g, "base_tag": st["cur_tag"], "base_N": cur_me["mean_N"], "base_L_ex": cur_me["mean_L_ex"]}

        if arm == "greedy":
            cands = []
            for k in (1, 2):
                tag = f"G-g{g}-p{k}"
                p = propose_improver_prompt(cur_code, cur_me, g, k, st["memory"])
                code, meta = generate_improver(gdir / f"p{k}", f"{PFX}-{tag}", p, arm, f"greedy_gen_g{g}")
                if code:
                    me = meta_eval(code, tag, train_parents, "valB", gdir / f"p{k}" / "me", seed=seed + g * 100 + k)
                    ml = meta_ledger(cur_me, me)
                    cands.append((f"p{k}", tag, code, meta, me, ml))
            rec["candidates"] = [
                {"kind": x[0], "tag": x[1], "summary": x[3].get("summary", ""), "mean_N": x[4]["mean_N"],
                 "mean_L_ex": x[4]["mean_L_ex"], "crashed": x[4]["n_crashed"], "dN": x[5]["dN_mean"]}
                for x in cands
            ]
            valid = [x for x in cands if x[4]["n_crashed"] == 0]
            best = max(valid, key=lambda x: (x[4]["mean_N"], -x[4]["mean_L_ex"])) if valid else None
            if best and best[4]["mean_N"] > cur_me["mean_N"] + 1e-6:
                st["cur_tag"] = best[1]
                st["cur_code_path"] = str(gdir / best[0] / "improver.py")
                st["cur_me"] = best[4]
                rec["accepted"], rec["chosen"] = True, best[1]
            else:
                rec["accepted"], rec["chosen"] = False, None
            st["memory"].append(
                f"[g{g}] tested {len(cands)} proposals; best_N={(best[4]['mean_N'] if best else float('nan')):+.3f}; "
                f"accepted={rec['accepted']} ({rec['chosen']})"
            )
        else:
            # EB-Meta: 1 initial proposal + 1 Error-Book Meta-Repair (2 meta-evals total = 1:1 compute with Greedy)
            tag1 = f"EB-g{g}-p1"
            p1_prompt = propose_improver_prompt(cur_code, cur_me, g, 1, st["memory"])
            code1, meta1 = generate_improver(gdir / "p1", f"{PFX}-{tag1}", p1_prompt, arm, f"eb_gen_g{g}")
            evaluated = []
            if code1:
                me1 = meta_eval(code1, tag1, train_parents, "valB", gdir / "p1" / "me", seed=seed + g * 100 + 1)
                ml1 = meta_ledger(cur_me, me1)
                evaluated.append(("p1", tag1, code1, meta1, me1, ml1))
                # Always run Error-Book Meta-Repair as the 2nd slot (compute-matched to Greedy's 2nd proposal)
                tag2 = f"EB-g{g}-rep"
                rp = repair_improver_prompt(cur_code, cur_me, code1, me1, ml1, g)
                code2, meta2 = generate_improver(gdir / "rep", f"{PFX}-{tag2}", rp, arm, f"eb_repair_g{g}")
                if code2:
                    me2 = meta_eval(code2, tag2, train_parents, "valB", gdir / "rep" / "me", seed=seed + g * 100 + 2)
                    ml2 = meta_ledger(cur_me, me2)
                    evaluated.append(("rep", tag2, code2, meta2, me2, ml2))
            rec["candidates"] = [
                {"kind": x[0], "tag": x[1], "summary": x[3].get("summary", ""), "mean_N": x[4]["mean_N"],
                 "mean_L_ex": x[4]["mean_L_ex"], "crashed": x[4]["n_crashed"],
                 "dN": x[5]["dN_mean"], "dL_ex": x[5]["dL_ex_mean"], "worst_dN": x[5]["worst_parent_dN"]}
                for x in evaluated
            ]
            chosen = eb_accept_choice(cur_me, [(x[0], x[2], x[3], x[4], x[5]) for x in evaluated])
            if chosen:
                kind = chosen[0]
                full = next(x for x in evaluated if x[0] == kind)
                st["cur_tag"] = full[1]
                st["cur_code_path"] = str(gdir / kind / "improver.py")
                st["cur_me"] = full[4]
                rec["accepted"], rec["chosen"] = True, full[1]
            else:
                rec["accepted"], rec["chosen"] = False, None
            st["memory"].append(
                f"[g{g}] p1_N={(evaluated[0][4]['mean_N'] if evaluated else float('nan')):+.3f} -> "
                f"rep_N={(evaluated[1][4]['mean_N'] if len(evaluated)>1 else float('nan')):+.3f}; "
                f"accepted={rec['accepted']} ({rec['chosen']})"
            )

        st["history"].append(rec)
        st["done_gen"] = g
        sf.write_text(json.dumps(st, indent=1))
        log(f"ARM {arm} g{g} DONE: accepted={rec['accepted']} chosen={rec['chosen']} "
            f"cur_N={st['cur_me']['mean_N']:+.3f} cur_L_ex={st['cur_me']['mean_L_ex']:+.3f}")
    return st


# ---------------------------------------------------------------- main driver + analysis
def run_p1():
    outd = HERE / "p1"
    outd.mkdir(parents=True, exist_ok=True)
    lock = open(outd / ".driver.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another driver holds {outd / '.driver.lock'}")

    ec.start_throttle_watcher()
    mm.ensure_splits()
    parents = build_parent_specs(outd)

    log("Step 1/4: preparing parent baselines (PR train, PR held-out, IMO cross-domain)")
    prep_parents(parents["pr_train"], {"train": 1, "val": 2, "valB": 3})
    prep_parents(parents["pr_held"], {"train": 1, "val": 2, "meas": 3})
    prep_parents(parents["imo_test"], {"train": 1, "val": 2, "test": 3})
    (outd / "parents.json").write_text(json.dumps(parents, indent=1))

    log("Step 2/4: evaluating shared baseline improver M0 on PR train parents")
    m0_code = (HERE / "m0_baseline.py").read_text()
    m0_me = meta_eval(m0_code, "M0", parents["pr_train"], "valB", outd / "m0_train_me", seed=20261208)

    log("Step 3/4: evolving EB-Meta (3 gens) and Greedy (3 gens) in parallel")
    with cf.ThreadPoolExecutor(2) as ex:
        f_eb = ex.submit(run_arm, "eb", m0_code, m0_me, parents["pr_train"], 3, outd, 20261208)
        f_gr = ex.submit(run_arm, "greedy", m0_code, m0_me, parents["pr_train"], 3, outd, 20261208)
        st_eb, st_gr = f_eb.result(), f_gr.result()

    log("Step 4/4: blind testing frozen M0, EB-Meta final, and Greedy final on PR held-out (meas100) + IMO (filtered_100_test)")
    finalists = [
        ("M0", m0_code),
        ("EB_final", Path(st_eb["cur_code_path"]).read_text()),
        ("Greedy_final", Path(st_gr["cur_code_path"]).read_text()),
    ]
    blind = {"pr_held": {}, "imo_test": {}}
    with cf.ThreadPoolExecutor(3) as ex:
        pr_futs = {name: ex.submit(meta_eval, code, f"BLIND-PR-{name}", parents["pr_held"], "meas",
                                   outd / "blind_pr" / name, seed=9001)
                   for name, code in finalists}
        imo_futs = {name: ex.submit(meta_eval, code, f"BLIND-IMO-{name}", parents["imo_test"], "test",
                                    outd / "blind_imo" / name, seed=9501)
                    for name, code in finalists}
        for name, f in pr_futs.items():
            blind["pr_held"][name] = f.result()
        for name, f in imo_futs.items():
            blind["imo_test"][name] = f.result()

    summary = {
        "m0_train": {k: m0_me[k] for k in ("mean_N", "mean_L_ex", "mean_cand_acc", "n_crashed")},
        "eb_final_tag": st_eb["cur_tag"],
        "eb_history": st_eb["history"],
        "greedy_final_tag": st_gr["cur_tag"],
        "greedy_history": st_gr["history"],
        "blind_pr_held": {
            k: {m: v[m] for m in ("mean_parent_acc", "mean_cand_acc", "mean_N", "mean_G", "mean_L", "mean_L_ex", "mean_flip", "n_crashed", "mean_llm_used", "mean_eval_used")}
            for k, v in blind["pr_held"].items()
        },
        "blind_imo_test": {
            k: {m: v[m] for m in ("mean_parent_acc", "mean_cand_acc", "mean_N", "mean_G", "mean_L", "mean_L_ex", "mean_flip", "n_crashed", "mean_llm_used", "mean_eval_used")}
            for k, v in blind["imo_test"].items()
        },
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame(ec.ACCOUNT).to_csv(outd / "accounting.csv", index=False)
    log("SUMMARY:\n" + json.dumps(summary, indent=1))
    log("ALL DONE")


def rescore_blind():
    """Re-score already-generated blind child outputs with hash-qualified out_run_id."""
    outd = HERE / "p1"
    ec.start_throttle_watcher()
    parents = json.loads((outd / "parents.json").read_text())
    by_pid = {p["pid"]: p for grp in parents.values() for p in grp}

    targets = [
        ("blind_pr", "meas", "EB_final", "BLIND-PR-EB_final"),
        ("blind_pr", "meas", "Greedy_final", "BLIND-PR-Greedy_final"),
        ("blind_imo", "test", "EB_final", "BLIND-IMO-EB_final"),
        ("blind_imo", "test", "Greedy_final", "BLIND-IMO-Greedy_final"),
    ]
    jobs = []
    meta_rows = []
    for sub, split, arm, imp_tag in targets:
        for rf in sorted((outd / sub / arm).glob("p_*/result.json")):
            rec = json.loads(rf.read_text())
            if rec.get("crashed"):
                continue
            pid = rec["pid"]
            p = by_pid[pid]
            ch = rec["child_hash"]
            new_rid = f"{PFX}-{imp_tag}-{pid}-OUT-{split}-{ch[:10]}"
            dp = rf.parent / "child" / "probe.diff"
            assert dp.exists(), f"missing {dp}"
            jobs.append({"domain": rec["domain"], "run_id": new_rid, "split": split, "diff_path": dp})
            meta_rows.append((sub, split, arm, imp_tag, rf, rec, p, new_rid))

    log(f"RESCORE_BLIND: running {len(jobs)} hash-qualified blind output evals")
    ec.evaluate_batch(jobs, "rescore_blind", "rescore_blind_out")

    # Update per-parent result.json
    for sub, split, arm, imp_tag, rf, rec, p, new_rid in meta_rows:
        st = ec.two_ledger(rec["domain"], split, p[f"{split}_runs"], new_rid)
        rec["out_run_id"] = new_rid
        rec["parent_acc"] = st["parent_acc"]
        rec["cand_acc"] = st["cand_acc"]
        rec["delta"] = st["delta"]
        rec["gain"] = st["gain"]
        rec["loss"] = st["loss"]
        rec["noise_loss"] = st["noise_loss"]
        rec["excess_loss"] = st["excess_loss"]
        rec["flip"] = st["flip"]
        rec["n_invalid"] = st["n_invalid"]
        rec["per_class"] = st["per_class"]
        rec["confusion"] = st["confusion"]
        rec["n_regressions"] = len(st["regressions"])
        rec["n_improvements"] = len(st["improvements"])
        rec["sample_regressions"] = [
            {"qid": r["qid"], "gt": r["gt"], "cand_pred": r["cand_pred"], "p_ok": round(r["p_ok"], 2)}
            for r in st["regressions"][:6]
        ]
        rf.write_text(json.dumps(rec, indent=1))

    # Rebuild meta_eval.json and summary.json
    summary = json.loads((outd / "summary.json").read_text())
    for sub, split, arm, imp_tag in targets:
        d = outd / sub / arm
        per_p = [json.loads(rf.read_text()) for rf in sorted(d.glob("p_*/result.json"))]
        me = {
            "tag": imp_tag, "eval_split": split, "n_parents": len(per_p),
            "n_crashed": sum(1 for r in per_p if r["crashed"]),
            "mean_parent_acc": float(np.mean([r["parent_acc"] for r in per_p])),
            "mean_cand_acc": float(np.mean([r["cand_acc"] for r in per_p])),
            "mean_N": float(np.mean([r["delta"] for r in per_p])),
            "mean_G": float(np.mean([r["gain"] for r in per_p])),
            "mean_L": float(np.mean([r["loss"] for r in per_p])),
            "mean_L_ex": float(np.mean([r["excess_loss"] for r in per_p])),
            "mean_flip": float(np.mean([r["flip"] for r in per_p])),
            "mean_llm_used": float(np.mean([r["llm_used"] for r in per_p])),
            "mean_eval_used": float(np.mean([r["eval_used"] for r in per_p])),
            "per_parent": per_p,
        }
        (d / "meta_eval.json").write_text(json.dumps(me, indent=1))
        log(f"RESCORE {imp_tag} ({split}): N={me['mean_N']:+.3f} L_ex={me['mean_L_ex']:+.3f} acc={me['mean_cand_acc']:.3f} crash={me['n_crashed']}/{len(per_p)}")
        sec = "blind_pr_held" if sub == "blind_pr" else "blind_imo_test"
        summary[sec][arm] = {
            m: me[m] for m in ("mean_parent_acc", "mean_cand_acc", "mean_N", "mean_G", "mean_L", "mean_L_ex", "mean_flip", "n_crashed", "mean_llm_used", "mean_eval_used")
        }

    (outd / "summary.json").write_text(json.dumps(summary, indent=1))
    log("RESCORE_BLIND SUMMARY:\n" + json.dumps(summary, indent=1))
    log("RESCORE_BLIND DONE")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "p1":
        run_p1()
    elif cmd == "rescore_blind":
        rescore_blind()
    elif cmd == "analyze":
        print((HERE / "p1" / "summary.json").read_text())
    else:
        sys.exit(f"unknown cmd {cmd}")
