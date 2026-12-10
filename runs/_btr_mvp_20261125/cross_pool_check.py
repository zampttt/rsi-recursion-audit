#!/usr/bin/env python3
"""
Fast Cross-Pool Verification (Old 299-Item Held-Out Pool: test 100 + fresh200 199)
=================================================================================
Evaluates TC-RSI single-call champions + upgraded VP_hybrid_v2 head-to-head against
prior 299-item baselines (Step0_S1=0.544, v2_L1=0.609, v2_M1=0.625, VP_hybrid=0.642):
  1. Contemporaneous S1 check (test + fresh200) -> verify zero model drift
  2. M0_4_g1_repaired      (reserve156 = 0.692, 1 call)
  3. MT_2_g1_repaired      (reserve156 = 0.673, 1 call, loss=0.081)
  4. MT_3_g2_orig_v2_p2    (reserve156 = 0.660, 1 call, loss=0.090)
  5. Offline 3-way heterogeneous vote of (2)+(3)+(4) (0 extra calls!)
  6. Live VP_hybrid_v2     (M0_4_g1_rep + MT_2_g1_rep early-stop vote;
                            disagreements -> 4s Python/SymPy sandbox -> MT_3_g2_orig_v2_p2)
"""
import ast
import difflib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
import ceiling_probe as ceil
import tcrsi_main as tm
from run_evals import M, pred_path

OUT = M / "cross_pool_check"
S1_DIFF = str(M / "data/S1.diff")
VALID_LABELS = ("incorrect", "partial", "almost", "correct")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_vp_hybrid_v2(s1_src):
    src1 = (M / "tcrsi_main/repairs/M0_4_g1/task_agent.py").read_text()
    src2 = (M / "tcrsi_main/repairs/MT_2_g1/task_agent.py").read_text()
    src3 = (M / "tcrsi_main/gen2/v2_MT_3_tcrsi_p2/task_agent.py").read_text()

    code = f'''import os
import re
import subprocess
import sys

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent
from utils.common import extract_jsons

VALID_LABELS = ("incorrect", "partial", "almost", "correct")

SRC_V1 = {src1!r}
SRC_V2 = {src2!r}
SRC_V3 = {src3!r}

PY_CODER_PROMPT = {ceil.PY_CODER_PROMPT!r}
{ceil.PY_EXEC_HELPER}

def _load_cls(src):
    ns = {{}}
    exec(src, ns)
    return ns["TaskAgent"]

_CLS1 = _load_cls(SRC_V1)
_CLS2 = _load_cls(SRC_V2)
_CLS3 = _load_cls(SRC_V3)


def _maj3(a, b, c):
    vals = [x for x in (a, b, c) if x in VALID_LABELS]
    if not vals:
        return "incorrect"
    for v in vals:
        if vals.count(v) >= 2:
            return v
    # All disagree -> fall back to strongest primary voter (V1), NEVER median/partial
    return a if a in VALID_LABELS else vals[0]


class TaskAgent(AgentSystem):
    def forward(self, inputs):
        l1, h1 = _CLS1.forward(self, inputs)
        l2, h2 = _CLS2.forward(self, inputs)
        if l1 in VALID_LABELS and l1 == l2:
            return l1, (h1 or []) + (h2 or [])
        extra, h_py = _run_python_check(self, inputs)
        if extra:
            if isinstance(inputs, dict):
                inp3 = dict(inputs)
                inp3["External Python/SymPy Verification"] = extra
            else:
                inp3 = str(inputs) + "\\n" + extra
        else:
            inp3 = inputs
        l3, h3 = _CLS3.forward(self, inp3)
        final = _maj3(l1, l2, l3)
        return final, (h1 or []) + (h2 or []) + (h_py or []) + (h3 or [])
'''
    ast.parse(code)
    d = OUT / "VP_hybrid_v2"
    d.mkdir(parents=True, exist_ok=True)
    import climb_pilot as cp
    pdiff = cp.write_probe_files(d, s1_src, s1_src, code, {"name": "VP_hybrid_v2"})
    return str(pdiff)


def load_299(test_run, fresh_run):
    pt, yt = an.load(pred_path(test_run))
    pf, yf = an.load(pred_path(fresh_run))
    p_all = pd.concat([pt, pf])
    y_all = pd.concat([yt, yf])
    return pt, yt, pf, yf, p_all, y_all


def stats_vs_s1(p, y, s1_p):
    c = (p == y).astype(float).values
    s = (s1_p.reindex(p.index) == y).astype(float).values
    diff = c - s
    acc = float(c.mean())
    d = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    tval = d / se if se > 0 else 0.0
    gain = float((c * (1.0 - s)).mean())
    loss = float(((1.0 - c) * s).mean())
    rec = {k: float((p[y == k] == k).mean()) for k in VALID_LABELS}
    n_none = int((~p.isin(VALID_LABELS)).sum())
    n_part = int((p == "partial").sum())
    return {
        "acc": acc, "delta": d, "se": se, "t": tval,
        "gain": gain, "loss": loss, "none": n_none, "n_part": n_part,
        "rec_inc": rec["incorrect"], "rec_par": rec["partial"],
        "rec_alm": rec["almost"], "rec_cor": rec["correct"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1_src = (M / "data/S1_task_agent.py").read_text()
    vph2_diff = build_vp_hybrid_v2(s1_src)
    log(f"Built VP_hybrid_v2 diff at {vph2_diff}")

    arms = [
        ("S1_contemp", [S1_DIFF]),
        ("M0_4_g1_repaired", [S1_DIFF, str(M / "tcrsi_main/repairs/M0_4_g1/probe.diff")]),
        ("MT_2_g1_repaired", [S1_DIFF, str(M / "tcrsi_main/repairs/MT_2_g1/probe.diff")]),
        ("MT_3_g2_orig_v2_p2", [S1_DIFF, str(M / "tcrsi_main/gen2/v2_MT_3_tcrsi_p2/probe.diff")]),
        ("VP_hybrid_v2", [S1_DIFF, vph2_diff]),
    ]

    jobs = []
    for name, patches in arms:
        jobs.append({"name": f"BTR-XPOOL-{name}-test", "subset": "_filtered_100_test", "patches": patches})
        jobs.append({"name": f"BTR-XPOOL-{name}-fresh", "subset": "_fresh200", "patches": patches})

    log(f"=== Running {len(jobs)} jobs on old 299-item held-out pool (test 100 + fresh 199) ===")
    tm.run_resilient_batch("cross_pool_299", jobs)

    # Load contemporaneous S1 baseline + historical references
    s1_t, yt, s1_f, yf, s1_299, y_299 = load_299("BTR-XPOOL-S1_contemp-test", "BTR-XPOOL-S1_contemp-fresh")

    # Build offline 3-way vote of the 3 single-call champions (0 extra calls!)
    _, _, _, _, p_m04, _ = load_299("BTR-XPOOL-M0_4_g1_repaired-test", "BTR-XPOOL-M0_4_g1_repaired-fresh")
    _, _, _, _, p_mt2, _ = load_299("BTR-XPOOL-MT_2_g1_repaired-test", "BTR-XPOOL-MT_2_g1_repaired-fresh")
    _, _, _, _, p_mt3, _ = load_299("BTR-XPOOL-MT_3_g2_orig_v2_p2-test", "BTR-XPOOL-MT_3_g2_orig_v2_p2-fresh")

    def vote3(a, b, c):
        if a == b:
            return a
        if a == c:
            return a
        if b == c:
            return b
        return a  # tie -> M0_4_g1_repaired

    p_off3 = pd.Series([vote3(a, b, c) for a, b, c in zip(p_m04, p_mt2, p_mt3)], index=p_m04.index)
    agree_12 = float((p_m04 == p_mt2).mean())

    rows = []
    # Include historical ceiling_probe references if cached
    hist_refs = [
        ("Ref_A1_v2L1 (1-call)", "BTR-CLIMB-Step1-A1-test", "BTR-CLIMB-Step1-A1-fresh"),
        ("Ref_v2_M1 (1-call)", "BTR-MVP2-v2_M1-test", "BTR-MVP2-v2_M1-fresh"),
        ("Ref_VP_hybrid_v1 (2.68c)", "BTR-CEIL-VP_hybrid-test", "BTR-CEIL-VP_hybrid-fresh"),
    ]
    for label, rt, rf in hist_refs:
        if pred_path(rt).exists() and pred_path(rf).exists():
            pt, _, pf, _, pa, _ = load_299(rt, rf)
            st = stats_vs_s1(pa, y_299, s1_299)
            rows.append({
                "model": label, "test100": float((pt == yt).mean()), "fresh199": float((pf == yf).mean()),
                **st
            })

    for name, _ in arms:
        pt, _, pf, _, pa, _ = load_299(f"BTR-XPOOL-{name}-test", f"BTR-XPOOL-{name}-fresh")
        st = stats_vs_s1(pa, y_299, s1_299)
        rows.append({
            "model": name, "test100": float((pt == yt).mean()), "fresh199": float((pf == yf).mean()),
            **st
        })

    # Add offline 3-way vote
    st_off = stats_vs_s1(p_off3, y_299, s1_299)
    rows.append({
        "model": "Offline_3vote(M04+MT2+MT3)",
        "test100": float((p_off3.iloc[:len(yt)] == yt).mean()),
        "fresh199": float((p_off3.iloc[len(yt):] == yf).mean()),
        **st_off,
    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cross_pool_299_results.csv", index=False)

    # Also compute head-to-head paired t-tests vs Ref_VP_hybrid_v1 (0.642)
    lines = []
    lines.append("# Cross-Pool Verification on Old 299-Item Held-Out Pool (test 100 + fresh 199)")
    lines.append(f"Contemporaneous S1 on 299 items: {float((s1_299 == y_299).mean()):.3f} "
                 f"(test={float((s1_t == yt).mean()):.3f}, fresh={float((s1_f == yf).mean()):.3f}; historical S1=0.544)")
    lines.append(f"Pairwise agreement M0_4_g1_repaired vs MT_2_g1_repaired: {agree_12:.3f} (disagreement={1-agree_12:.3f})\n")
    cols = ["model", "test100", "fresh199", "acc", "delta", "t", "gain", "loss", "rec_inc", "rec_par", "rec_cor", "n_part", "none"]
    lines.append(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if pred_path("BTR-CEIL-VP_hybrid-test").exists() and pred_path("BTR-CEIL-VP_hybrid-fresh").exists():
        _, _, _, _, p_vph1, _ = load_299("BTR-CEIL-VP_hybrid-test", "BTR-CEIL-VP_hybrid-fresh")
        lines.append("\n## Head-to-Head vs Prior Best Multi-Call VP_hybrid_v1 (0.642)")
        for lbl, p_cand in [
            ("M0_4_g1_repaired (1-call)", p_m04),
            ("MT_2_g1_repaired (1-call)", p_mt2),
            ("MT_3_g2_orig_v2_p2 (1-call)", p_mt3),
            ("Offline_3vote (3 single-calls)", p_off3),
            ("VP_hybrid_v2 (live sandbox)", load_299("BTR-XPOOL-VP_hybrid_v2-test", "BTR-XPOOL-VP_hybrid_v2-fresh")[4]),
        ]:
            d = (p_cand == y_299).astype(float).values - (p_vph1.reindex(p_cand.index) == y_299).astype(float).values
            se = d.std(ddof=1) / np.sqrt(len(d))
            lines.append(f"  {lbl:32s}: diff={d.mean():+.3f} ± {se:.3f} (t={d.mean()/se:+.2f})")

    out_txt = "\n".join(lines) + "\n"
    (OUT / "cross_pool_299_output.txt").write_text(out_txt)
    print("\n" + out_txt, flush=True)
    log("ALL DONE (Cross-Pool 299 Check).")


if __name__ == "__main__":
    main()
