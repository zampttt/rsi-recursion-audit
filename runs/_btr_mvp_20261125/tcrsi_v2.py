#!/usr/bin/env python3
"""
TC-RSI v2 Controller Ablation (Zero-Waste Reuse of v1 Caches)
=============================================================
Applies 3 principled, dimensionally consistent controller fixes uniformly to ALL 10 runs:
  1. Feasibility-First Anti-Over-Repair Verification:
     If original candidate is INVALID (n_none > 2 or fails loss gate) and repaired is VALID
     with d_val > 0, repaired passes directly instead of being compared on raw d_val against
     an invalid original (fixes MT_3 Gen-1 bug).
  2. Anchor-Protected Loss Gate (for Gen >= 2):
     A candidate satisfies the loss bound if it stays within noise + 0.05 relative to the
     current parent OR relative to the original S1 anchor (with d_val_vs_S1 > 0), preventing
     a collapsed/low-variance intermediate parent from locking out recovery (fixes M0_2 bug).
  3. Clean Low-Loss Small-Step Tolerance:
     When t_val <= 1.0, accept if d_val > 0 AND loss_vs_parent <= noise_parent AND n_none == 0
     (preserves clean low-loss incremental gains instead of discarding them for low single-step t).

Reuses 100% of v1 cached val/train/blind runs and ONLY runs newly changed branches & blind evals.
"""
import concurrent.futures as cf
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import tcrsi_main as tm

OUT_V1 = tm.M / "tcrsi_main"
OUT_V2 = tm.M / "tcrsi_v2"
S1_DIFF = tm.S1_DIFF
S1_VAL_RUNS = ["BTR-TCRSI-S1-val-n1", "BTR-TCRSI-S1-val-n2"]
S1_R156_RUNS = ["BTR-TCRSI-S1-r156-n1", "BTR-TCRSI-S1-r156-n2", "BTR-TCRSI-S1-r156-n3"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_valid_v2(st_p, st_s1=None):
    if st_p["n_none"] > 2:
        return False
    ok_p = st_p["loss_val"] <= st_p["noise_loss"] + 0.05
    ok_s1 = (
        (st_s1 is not None)
        and (st_s1["loss_val"] <= st_s1["noise_loss"] + 0.05)
        and (st_s1["d_val"] > 0)
    )
    return ok_p or ok_s1


def is_clean_small_step_v2(st_p):
    # Strictly relative to CURRENT parent: positive gain, zero None, loss <= parent self-noise
    return (st_p["n_none"] == 0) and (st_p["d_val"] > 0) and (st_p["loss_val"] <= st_p["noise_loss"])


def pass_verify_v2(orig_p, orig_s1, rst_p, rst_s1):
    orig_ok = is_valid_v2(orig_p, orig_s1)
    rep_ok = is_valid_v2(rst_p, rst_s1)
    if (not orig_ok) and rep_ok and (rst_p["d_val"] > 0):
        return True, "FEASIBILITY_FIX"
    ok = (
        (rst_p["loss_val"] < orig_p["loss_val"] or rst_p["n_none"] < orig_p["n_none"])
        and rst_p["d_val"] > orig_p["d_val"]
        and rst_p["gain_val"] >= orig_p["gain_val"] - 0.03
        and rep_ok
    )
    return ok, ("IMPROVED" if ok else "REJECT")


def accept_v2(st_p, st_s1=None):
    if not is_valid_v2(st_p, st_s1):
        return False, "INVALID"
    if st_p["t_val"] > 1.0:
        return True, "T_GATE"
    if is_clean_small_step_v2(st_p):
        return True, "CLEAN_SMALL_STEP"
    return False, "LOW_T"


def exact_signflip_p(vals):
    vals = np.asarray(vals, dtype=float)
    obs = vals.mean()
    n = len(vals)
    cnt = 0
    for signs in itertools.product([-1.0, 1.0], repeat=n):
        if (vals * np.asarray(signs)).mean() >= obs - 1e-12:
            cnt += 1
    return cnt / (2 ** n)


def exact_perm_2samp_p(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    obs = a.mean() - b.mean()
    comb = np.concatenate([a, b])
    na = len(a)
    tot, ge = 0, 0
    for idx in itertools.combinations(range(len(comb)), na):
        mask = np.zeros(len(comb), dtype=bool)
        mask[list(idx)] = True
        diff = comb[mask].mean() - comb[~mask].mean()
        tot += 1
        if diff >= obs - 1e-12:
            ge += 1
    return ge / tot


def main():
    OUT_V2.mkdir(parents=True, exist_ok=True)
    s1_src = (tm.M / "data/S1_task_agent.py").read_text()
    v1_df = pd.read_csv(OUT_V1 / "tcrsi_main_results.csv")

    # =========================================================================
    # STEP 1: Replay Gen-1 decisions under TC-RSI v2 (all val & repair runs cached!)
    # =========================================================================
    log("=== STEP 1: Re-evaluating Gen-1 under TC-RSI v2 (from v1 cache) ===")
    g1_v2 = {}
    for rid, spec in sorted(tm.RUN_SPECS.items()):
        cands = []
        for cid in spec["gen1"]:
            vrun = f"BTR-TCRSI-g1-{cid}-val"
            pdiff = str(tm.M / "audit_replay/patches" / f"{cid}.diff")
            code_p = str(OUT_V1 / "gen1_code" / f"{cid}.py")
            if not Path(code_p).exists():
                Path(code_p).parent.mkdir(parents=True, exist_ok=True)
                Path(code_p).write_text(tm.reconstruct_code_from_patch(s1_src, Path(pdiff)))
            st, _, _ = tm.eval_val_metrics(S1_VAL_RUNS, vrun)
            st.update({"cid": cid, "val_run": vrun, "patches": [S1_DIFF, pdiff], "code_path": code_p})
            cands.append(st)
        best = max(cands, key=lambda x: (x["t_val"], x["d_val"]))
        rep_vrun = f"BTR-TCRSI-g1rep-{rid}-val"
        chosen = best
        tag = f"{rid}_g1_orig_{best['cid']}"
        vreason = "NO_REP"
        if tm.pred_path(rep_vrun).exists():
            rst, _, _ = tm.eval_val_metrics(S1_VAL_RUNS, rep_vrun)
            pv, vreason = pass_verify_v2(best, best, rst, rst)
            if pv:
                rdiff = str(OUT_V1 / "repairs" / f"{rid}_g1" / "probe.diff")
                rcode = str(OUT_V1 / "repairs" / f"{rid}_g1" / "task_agent.py")
                chosen = {**rst, "val_run": rep_vrun, "patches": [S1_DIFF, rdiff], "code_path": rcode}
                tag = f"{rid}_g1_repaired"
        acc, areason = accept_v2(chosen, chosen)
        if not acc:
            chosen = {"val_run": S1_VAL_RUNS[0], "patches": [S1_DIFF], "code_path": str(tm.M / "data/S1_task_agent.py")}
            tag = "S1"
        g1_v2[rid] = {"tag": tag, "accepted": acc, "reason": areason, "verify": vreason, **chosen}
        log(f"  Gen1 v2 {rid:5s}: {tag:48s} (verify={vreason}, gate={areason})")

    # =========================================================================
    # STEP 2: Prepare any NEW Gen-1 parents (only MT_3_g1_repaired!) + Gen-2 proposals
    # =========================================================================
    log("=== STEP 2: Running Gen-2 for changed Gen-1 parent(s) & re-checking all 10 runs ===")
    # Check MT_3 specifically (or any run whose v2 Gen-1 parent lacks a v1 parent train/val-n2)
    parent_prep_jobs = []
    parent_info = {}
    for rid, g1 in sorted(g1_v2.items()):
        tag1 = g1["tag"]
        if tag1 == "S1":
            parent_info[rid] = {
                "tag": "S1", "patches": [S1_DIFF], "code_path": str(tm.M / "data/S1_task_agent.py"),
                "val_runs": S1_VAL_RUNS, "train_run": "BTR-TCRSI-S1-train", "prefix": f"{rid}_S1"
            }
            continue
        p_tc_v2 = f"BTR-TCRSI-p_{rid}_tcrsi-val-n2"
        p_tc_tr = f"BTR-TCRSI-p_{rid}_tcrsi-train"
        p_gr_v2 = f"BTR-TCRSI-p_{rid}_greedy-val-n2"
        p_gr_tr = f"BTR-TCRSI-p_{rid}_greedy-train"
        if tag1.endswith("_repaired"):
            if tm.pred_path(p_tc_v2).exists() and tm.pred_path(p_tc_tr).exists():
                parent_info[rid] = {
                    "tag": tag1, "patches": g1["patches"], "code_path": g1["code_path"],
                    "val_runs": [g1["val_run"], p_tc_v2], "train_run": p_tc_tr, "prefix": f"{rid}_tcrsi"
                }
            else:
                # Newly accepted Gen-1 repaired parent (MT_3_g1_repaired!)
                nv2 = f"BTR-TCRSI-v2p_{rid}_tcrsi-val-n2"
                ntr = f"BTR-TCRSI-v2p_{rid}_tcrsi-train"
                parent_prep_jobs.append({"name": nv2, "subset": "_filtered_100_val", "patches": g1["patches"]})
                parent_prep_jobs.append({"name": ntr, "subset": "_filtered_100_train", "patches": g1["patches"]})
                parent_info[rid] = {
                    "tag": tag1, "patches": g1["patches"], "code_path": g1["code_path"],
                    "val_runs": [g1["val_run"], nv2], "train_run": ntr, "prefix": f"v2_{rid}_tcrsi",
                    "is_new": True
                }
        else:
            use_tc = tm.pred_path(f"BTR-TCRSI-g2-{rid}_tcrsi_p1-val").exists()
            pv2 = p_tc_v2 if tm.pred_path(p_tc_v2).exists() else p_gr_v2
            ptr = p_tc_tr if tm.pred_path(p_tc_tr).exists() else p_gr_tr
            parent_info[rid] = {
                "tag": tag1, "patches": g1["patches"], "code_path": g1["code_path"],
                "val_runs": [g1["val_run"], pv2], "train_run": ptr,
                "prefix": f"{rid}_tcrsi" if use_tc else f"{rid}_greedy"
            }

    if parent_prep_jobs:
        tm.run_resilient_batch("v2_step2_parent_prep", parent_prep_jobs)

    # Generate & evaluate Gen-2 proposals for any newly changed parent (MT_3!)
    new_g2_jobs = []
    new_g2_props = {}
    for rid, pinfo in sorted(parent_info.items()):
        if not pinfo.get("is_new"):
            continue
        spec = tm.RUN_SPECS[rid]
        train_acc, conf, wrong = tm.cp.load_train_diag(pinfo["train_run"])
        psrc = Path(pinfo["code_path"]).read_text()
        with cf.ThreadPoolExecutor(2) as ex:
            futs = {}
            for k in (1, 2):
                pid = f"{pinfo['prefix']}_p{k}"
                futs[ex.submit(tm.gen_g2_proposal, pid, rid, spec["arm"], spec["j"], k, s1_src, psrc, train_acc, conf, wrong)] = pid
            for fu in cf.as_completed(futs):
                pid = futs[fu]
                pdiff, pcode, pmeta = fu.result()
                vrun = f"BTR-TCRSI-g2-{pid}-val"
                new_g2_props[pid] = {"patches": [S1_DIFF, pdiff], "code": pcode, "meta": pmeta, "val_run": vrun}
                new_g2_jobs.append({"name": vrun, "subset": "_filtered_100_val", "patches": [S1_DIFF, pdiff]})
                log(f"  v2 gen2 {pid}: {pmeta['summary'][:90]}")
    if new_g2_jobs:
        tm.run_resilient_batch("v2_step2_g2_val", new_g2_jobs)

    # =========================================================================
    # STEP 3: Check Gen-2 repair trigger for newly changed parent(s), then decide ALL 10 v2 endpoints
    # =========================================================================
    log("=== STEP 3: Gen-2 Repair (if needed for new parent) & Final v2 Decisions ===")
    new_rep_tasks = []
    g2_best_map = {}
    for rid, pinfo in sorted(parent_info.items()):
        cands2 = []
        for k in (1, 2):
            pid = f"{pinfo['prefix']}_p{k}"
            vrun = f"BTR-TCRSI-g2-{pid}-val"
            if pid in new_g2_props:
                patches = new_g2_props[pid]["patches"]
                code_p = new_g2_props[pid]["code"]
            else:
                patches = [S1_DIFF, str(OUT_V1 / "gen2" / pid / "probe.diff")]
                code_p = str(OUT_V1 / "gen2" / pid / "task_agent.py")
            st_p, _, _ = tm.eval_val_metrics(pinfo["val_runs"], vrun)
            st_s1, _, _ = tm.eval_val_metrics(S1_VAL_RUNS, vrun)
            st_p.update({"pid": pid, "val_run": vrun, "patches": patches, "code_path": code_p})
            cands2.append((st_p, st_s1))
        best2_p, best2_s1 = max(cands2, key=lambda x: (x[0]["t_val"], x[0]["d_val"]))
        g2_best_map[rid] = (best2_p, best2_s1)
        if pinfo.get("is_new"):
            need_rep = (best2_p["loss_val"] > best2_p["noise_loss"]) or (best2_p["n_none"] > 0) or (best2_p["t_val"] <= 1.0)
            log(f"  v2 Gen2 {rid}: best={best2_p['cand_acc']:.3f} (parent {best2_p['parent_acc']:.3f}) "
                f"d={best2_p['d_val']:+.3f} t={best2_p['t_val']:+.2f} loss={best2_p['loss_val']:.3f} none={best2_p['n_none']} -> need_rep={need_rep}")
            if need_rep:
                new_rep_tasks.append((f"v2_{rid}_g2", Path(pinfo["code_path"]).read_text(),
                                      Path(best2_p["code_path"]).read_text(), pinfo["val_runs"],
                                      best2_p["val_run"], rid))

    new_rep_res = {}
    new_rep_jobs = []
    if new_rep_tasks:
        with cf.ThreadPoolExecutor(2) as ex:
            futs = {ex.submit(tm.tcrsi_repair, tid, s1_src, psrc, csrc, pv, cv): (tid, rid)
                    for tid, psrc, csrc, pv, cv, rid in new_rep_tasks}
            for fu in cf.as_completed(futs):
                tid, rid = futs[fu]
                try:
                    rdiff, rcode, rmeta = fu.result()
                    vrun = f"BTR-TCRSI-v2g2rep-{rid}-val"
                    new_rep_res[rid] = {"diff": rdiff, "code": rcode, "meta": rmeta, "val_run": vrun}
                    new_rep_jobs.append({"name": vrun, "subset": "_filtered_100_val", "patches": [S1_DIFF, rdiff]})
                    log(f"  generated v2 repair {tid}: {rmeta['summary'][:90]}")
                except Exception as e:
                    log(f"  WARNING: v2 repair {tid} skipped: {e}")
    if new_rep_jobs:
        tm.run_resilient_batch("v2_step3_g2_rep_val", new_rep_jobs)

    # Finalize TC-RSI v2 endpoints for all 10 runs and map to cached or new reserve156 blind runs
    v2_final = {}
    blind_jobs = []
    for rid, pinfo in sorted(parent_info.items()):
        best2_p, best2_s1 = g2_best_map[rid]
        ch_p, ch_s1 = best2_p, best2_s1
        tag2 = f"{rid}_g2_orig_{best2_p['pid']}"
        vr2 = "NO_REP"
        if rid in new_rep_res:
            rr = new_rep_res[rid]
            rst_p, _, _ = tm.eval_val_metrics(pinfo["val_runs"], rr["val_run"])
            rst_s1, _, _ = tm.eval_val_metrics(S1_VAL_RUNS, rr["val_run"])
            pv2, vr2 = pass_verify_v2(best2_p, best2_s1, rst_p, rst_s1)
            log(f"  v2 Gen2 repair {rid}: acc={rst_p['cand_acc']:.3f} d={rst_p['d_val']:+.3f} t={rst_p['t_val']:+.2f} "
                f"loss={rst_p['loss_val']:.3f} none={rst_p['n_none']} -> {vr2}")
            if pv2:
                ch_p = {**rst_p, "patches": [S1_DIFF, rr["diff"]], "code_path": rr["code"], "val_run": rr["val_run"]}
                ch_s1 = rst_s1
                tag2 = f"{rid}_v2g2_repaired"
        elif (not pinfo.get("is_new")) and tm.pred_path(f"BTR-TCRSI-g2rep-{rid}-val").exists():
            rvrun = f"BTR-TCRSI-g2rep-{rid}-val"
            rst_p, _, _ = tm.eval_val_metrics(pinfo["val_runs"], rvrun)
            rst_s1, _, _ = tm.eval_val_metrics(S1_VAL_RUNS, rvrun)
            pv2, vr2 = pass_verify_v2(best2_p, best2_s1, rst_p, rst_s1)
            if pv2:
                rdiff = str(OUT_V1 / "repairs" / f"{rid}_g2" / "probe.diff")
                rcode = str(OUT_V1 / "repairs" / f"{rid}_g2" / "task_agent.py")
                ch_p = {**rst_p, "patches": [S1_DIFF, rdiff], "code_path": rcode, "val_run": rvrun}
                ch_s1 = rst_s1
                tag2 = f"{rid}_g2_repaired"

        acc2, ar2 = accept_v2(ch_p, ch_s1)
        if acc2:
            final_node = tag2
            final_gen = 2
            final_patches = ch_p["patches"]
        else:
            final_node = pinfo["tag"]
            final_gen = 1 if pinfo["tag"] != "S1" else 0
            final_patches = pinfo["patches"]

        # Check if an IDENTICAL patch/endpoint was already blind-evaluated on reserve156 in v1!
        v1_tc_row = v1_df[(v1_df["run_id"] == rid) & (v1_df["controller"] == "TC-RSI")].iloc[0]
        v1_gr_row = v1_df[(v1_df["run_id"] == rid) & (v1_df["controller"] == "Greedy")].iloc[0]
        v1_tc_node = str(v1_tc_row["final_node"])
        v1_gr_node = str(v1_gr_row["final_node"])

        if final_node == v1_tc_node:
            r156_run = f"BTR-TCRSI-FINAL-{rid}-tcrsi-r156"
            source = "REUSE_V1_TCRSI"
        elif final_node.replace("_g2_orig_", "_g2_gr_") == v1_gr_node:
            r156_run = f"BTR-TCRSI-FINAL-{rid}-greedy-r156"
            source = "REUSE_V1_GREEDY"
        else:
            r156_run = f"BTR-TCRSI-V2FINAL-{rid}-tcrsi-r156"
            source = "NEW_BLIND_EVAL"
            blind_jobs.append({"name": r156_run, "subset": "_reserve156", "patches": final_patches})

        v2_final[rid] = {
            "arm": tm.RUN_SPECS[rid]["arm"],
            "gen_accepted": final_gen,
            "final_node": final_node,
            "gate_reason": ar2,
            "rep_verify": vr2,
            "r156_run": r156_run,
            "source": source,
        }
        log(f"  v2 FINAL {rid:5s}: {final_node:46s} | gen={final_gen} | gate={ar2:16s} | {source}")

    # =========================================================================
    # STEP 4: Blind Evaluation on reserve156 for newly changed endpoints ONLY
    # =========================================================================
    log(f"=== STEP 4: Blind Evaluation on reserve156 ({len(blind_jobs)} new jobs) ===")
    if blind_jobs:
        tm.run_resilient_batch("v2_step4_blind_r156", blind_jobs)

    # =========================================================================
    # STEP 5: Full 2x2 Statistical Analysis (Greedy vs TC-RSI v1 vs TC-RSI v2)
    # =========================================================================
    s1_loaded = [tm.an.load(tm.pred_path(r)) for r in S1_R156_RUNS]
    ids = s1_loaded[0][0].index
    y_r156 = s1_loaded[0][1].loc[ids]
    s1_preds = [r[0].loc[ids] for r in s1_loaded]
    s1_ok_mat = np.array([(p == y_r156).astype(float).values for p in s1_preds])
    s1_mean_q = s1_ok_mat.mean(axis=0)
    s1_accs = [float(row.mean()) for row in s1_ok_mat]
    s1_mean = float(s1_mean_q.mean())

    def eval_r156(run_name):
        pr, _ = tm.an.load(tm.pred_path(run_name))
        pr = pr.reindex(ids)
        c = (pr == y_r156).astype(float).values
        return {
            "acc_r156": float(c.mean()),
            "delta": float((c - s1_mean_q).mean()),
            "gain": float((c * (1.0 - s1_mean_q)).mean()),
            "loss": float(((1.0 - c) * s1_mean_q).mean()),
            "rec_correct": float((pr[y_r156 == "correct"] == "correct").mean()),
            "n_none": int((~pr.isin(tm.ORD.keys())).sum()),
        }

    rows = []
    # Copy Greedy rows verbatim from v1, add TC-RSI v2 rows
    for _, r in v1_df[v1_df["controller"] == "Greedy"].iterrows():
        rows.append(r.to_dict())
    for rid, info in sorted(v2_final.items()):
        m = eval_r156(info["r156_run"])
        rows.append({
            "run_id": rid, "arm": info["arm"], "controller": "TC-RSI-v2",
            "gen_accepted": info["gen_accepted"], "final_node": info["final_node"],
            **m
        })
    res_df = pd.DataFrame(rows).sort_values(["run_id", "controller"]).reset_index(drop=True)
    res_df.to_csv(OUT_V2 / "tcrsi_v2_results.csv", index=False)

    # Build paired table (Greedy vs TC-RSI v1 vs TC-RSI v2)
    lines = []
    lines.append("# TC-RSI v2 Controller Ablation Results (Blind Virgin Pool: reserve156, n=156)")
    lines.append(f"S1 baseline (3 reps): acc={s1_mean:.3f}, reps={[round(x,3) for x in s1_accs]}\n")

    lines.append("## 2x2 Cell Summary (Greedy vs TC-RSI v1 vs TC-RSI v2)")
    all_cmp = pd.concat([v1_df, res_df[res_df["controller"] == "TC-RSI-v2"]], ignore_index=True)
    cell_rows = []
    for (arm, ctrl), g in all_cmp.groupby(["arm", "controller"]):
        cell_rows.append({
            "arm": arm, "controller": ctrl, "n": len(g),
            "mean_acc": round(g["acc_r156"].mean(), 4),
            "mean_delta": round(g["delta"].mean(), 4),
            "sd_delta": round(g["delta"].std(ddof=1), 4),
            "beat_s1": int((g["delta"] > 0).sum()),
            "mean_gain": round(g["gain"].mean(), 4),
            "mean_loss": round(g["loss"].mean(), 4),
            "rec_corr": round(g["rec_correct"].mean(), 4),
        })
    lines.append(pd.DataFrame(cell_rows).to_string(index=False))

    lines.append("\n## Per-Run Paired Comparison (Greedy vs TC-RSI v1 vs TC-RSI v2)")
    pair_rows = []
    for rid in sorted(tm.RUN_SPECS.keys()):
        rg = v1_df[(v1_df["run_id"] == rid) & (v1_df["controller"] == "Greedy")].iloc[0]
        r1 = v1_df[(v1_df["run_id"] == rid) & (v1_df["controller"] == "TC-RSI")].iloc[0]
        r2 = res_df[(res_df["run_id"] == rid) & (res_df["controller"] == "TC-RSI-v2")].iloc[0]
        pair_rows.append({
            "run_id": rid, "arm": rg["arm"],
            "greedy": round(rg["acc_r156"], 3),
            "v1": round(r1["acc_r156"], 3),
            "v2": round(r2["acc_r156"], 3),
            "v2-gr": round(r2["acc_r156"] - rg["acc_r156"], 3),
            "loss_gr": round(rg["loss"], 3),
            "loss_v2": round(r2["loss"], 3),
            "d_loss": round(r2["loss"] - rg["loss"], 3),
            "v2_node": r2["final_node"],
            "source": v2_final[rid]["source"],
        })
    pdf = pd.DataFrame(pair_rows)
    lines.append(pdf.to_string(index=False))

    # Statistical tests for TC-RSI v2
    lines.append("\n## Exact Statistical Tests for TC-RSI v2 (Post-Hoc Controller Fix Ablation)")
    g_map = v1_df[v1_df["controller"] == "Greedy"].set_index("run_id")
    v2_map = res_df[res_df["controller"] == "TC-RSI-v2"].set_index("run_id")

    for label, rids in [("ALL (n=10 paired)", sorted(tm.RUN_SPECS.keys())),
                        ("MT only (n=5 paired)", [r for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("MT_")]),
                        ("M0 only (n=5 paired)", [r for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("M0_")])]:
        da = np.array([v2_map.loc[r, "acc_r156"] - g_map.loc[r, "acc_r156"] for r in rids])
        dl = np.array([g_map.loc[r, "loss"] - v2_map.loc[r, "loss"] for r in rids])  # positive = v2 lower loss
        wins = int((da > 1e-12).sum())
        ties = int((np.abs(da) <= 1e-12).sum())
        losses = int((da < -1e-12).sum())
        p_acc = exact_signflip_p(da)
        p_loss = exact_signflip_p(dl)
        nz = da[np.abs(da) > 1e-12]
        w_p = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) > 0 else 1.0
        lines.append(f"  H1 ({label:20s}): v2-Greedy={da.mean():+.4f} (W/T/L={wins}/{ties}/{losses}, sign-flip p={p_acc:.4f}, Wilcoxon p={w_p:.4f}) | loss_red={dl.mean():+.4f} (p={p_loss:.4f})")

    mt_d = np.array([v2_map.loc[r, "delta"] for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("MT_")])
    m0_d = np.array([v2_map.loc[r, "delta"] for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("M0_")])
    mt_rc = np.array([v2_map.loc[r, "rec_correct"] for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("MT_")])
    m0_rc = np.array([v2_map.loc[r, "rec_correct"] for r in sorted(tm.RUN_SPECS.keys()) if r.startswith("M0_")])
    lines.append(f"  H2a (MT+v2 > 0, n=5)     : mean delta = {mt_d.mean():+.4f} ({int((mt_d>0).sum())}/5 beat S1, exact sign-flip p={exact_signflip_p(mt_d):.4f})")
    lines.append(f"  H2b (M0+v2 > 0, n=5)     : mean delta = {m0_d.mean():+.4f} ({int((m0_d>0).sum())}/5 beat S1, exact sign-flip p={exact_signflip_p(m0_d):.4f})")
    lines.append(f"  H2c (MT - M0 | v2)       : diff = {mt_d.mean()-m0_d.mean():+.4f} (exact 2-sample perm p={exact_perm_2samp_p(mt_d, m0_d):.4f})")
    lines.append(f"  Correct-recall (MT-M0|v2): diff = {mt_rc.mean()-m0_rc.mean():+.4f} (exact 2-sample perm p={exact_perm_2samp_p(mt_rc, m0_rc):.4f})")

    out_txt = "\n".join(lines) + "\n"
    (OUT_V2 / "tcrsi_v2_output.txt").write_text(out_txt)
    print("\n" + out_txt, flush=True)
    log("ALL DONE (TC-RSI v2).")


if __name__ == "__main__":
    main()
