#!/usr/bin/env python3
"""P2b pass/fail analysis against plan section 8.4 (criteria 1-3). Usage: python p2b_analyze.py [phase]"""
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PHASE = sys.argv[1] if len(sys.argv) > 1 else "p2b"
OUT = HERE / PHASE
LOGF = HERE / f"{PHASE}_run.log"
SD_GATE = 0.02


def crash_check():
    txt = LOGF.read_text()
    return {"all_done": "ALL DONE" in txt, "finished_with_errors": "FINISHED WITH ERRORS" in txt,
            "traceback": "Traceback" in txt, "quarantined_evals": txt.count("QUARANTINED"),
            "candidate_gen_failed": len(re.findall(r"generation FAILED", txt)),
            "candidate_no_predictions": len(re.findall(r"produced no predictions", txt))}


def cap_reliability():
    rows = pd.concat([pd.read_csv(p) for p in sorted((OUT / "cap").glob("cap0_r*/rows.csv"))])
    res = {"n_schemes": len(rows), "gen_failed": int(rows["gen_failed"].sum())}
    for m in ("N", "L_ex", "G"):
        cell = rows.groupby(["parent", "e"])[m].var(ddof=1)
        s2 = float(cell.mean())
        need = next(n for n in range(9, 10 ** 4, 9) if math.sqrt(2 * s2 / n) <= SD_GATE)
        res[m] = {"sigma2": s2, "sd_retest_9": math.sqrt(2 * s2 / 9), "min_schemes": need,
                  "rep_means": rows.groupby("tag")[m].mean().round(4).to_dict()}
    res["rep_N_diff"] = abs(float(rows[rows.tag == "cap0_r0"]["N"].mean() - rows[rows.tag == "cap0_r1"]["N"].mean()))
    return res


def calls():
    acc = pd.read_csv(OUT / "accounting.csv")
    ev = acc[acc.kind != "selfmod"]
    st = json.loads((OUT / "state.json").read_text())
    trajs = st["trajs"]
    out = {"by_group_purpose_per_gen": {}, "selfmod_calls": int(acc[acc.kind == "selfmod"].n.sum())}
    per_gen = {}
    for grp in ("A", "C"):
        ids = [t for t in trajs if trajs[t]["group"] == grp]
        sub = ev[ev.who.isin(ids)]
        tg = int(sub.groupby("who").gen.max().sum())
        out["by_group_purpose_per_gen"][grp] = (sub.groupby("purpose").n.sum() / tg).round(1).to_dict()
        task = sub[~sub.purpose.str.startswith("cap_meas")]
        per_gen[grp] = {"traj_gens": tg, "task_eval_calls_per_gen": float(task.n.sum() / tg),
                        "parent_prep_per_gen": float(sub[sub.purpose == "parent_prep"].n.sum() / tg)}
    out["per_gen"] = per_gen
    out["K_A"] = max(2, round((per_gen["C"]["task_eval_calls_per_gen"] - per_gen["A"]["parent_prep_per_gen"]) / 100))
    out["shared_setup_eval_calls"] = int(ev[ev.who.isin(["shared", "cap0"])].n.sum())
    out["total_eval_calls"] = int(ev.n.sum())
    return out


def traj_summary():
    st = json.loads((OUT / "state.json").read_text())
    return {tid: {"done": t["done"], "r": t["r"], "error": bool(t.get("error")), "cap": t.get("cap"),
                  "imp_version": t["imp"]["version"], "history": t["history"]} for tid, t in st["trajs"].items()}


if __name__ == "__main__":
    res = {"crash": crash_check(), "cap_reliability": cap_reliability(), "calls": calls(), "trajs": traj_summary()}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "trajs"}, indent=1, ensure_ascii=False, default=str))
