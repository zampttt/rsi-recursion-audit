"""Direction 2 Replay Physical Exam (P3):
Replay existing S1-parent task_agent.py children from _ra3_codex_sol_20261113 on 157 completely unseen
GradingBench items (_confirm157) with 3 contemporaneous S1 replicates.

See AUDIT_REPLAY_PLAN.md.
"""
import ast
import concurrent.futures as cf
import difflib
import itertools
import json
import random
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as an
from run_evals import M, VENV_PY, pred_path, run_job

AUDIT = Path("/Users/lyz/rsi_recursion_audit/runs/_ra3_codex_sol_20261113")
RUNS = AUDIT / "runs"
COPY_ROOT = AUDIT / "runs/S1A-LUNA-RA3-MT-A0-j2-r1/hyperagents_output/generate_S1A-LUNA-RA3-MT-A0-j2-r1/gen_initial/hyperagents"
S1_DIFF = str(M / "data/S1.diff")
OUT = M / "audit_replay"
PARALLEL = 6
WORKERS = 8

ORD = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_confirm157():
    imo_dir = M / "src/domains/imo"
    c157 = imo_dir / "gradingbench_confirm157.csv"
    r156 = imo_dir / "gradingbench_reserve156.csv"
    if c157.exists() and r156.exists():
        df = pd.read_csv(c157)
        log(f"confirm157 cached: {len(df)} items")
        return df
    filt = pd.read_csv(imo_dir / "gradingbench_filtered.csv")
    used = set()
    for fn in [
        "gradingbench_filtered_100_train.csv",
        "gradingbench_filtered_100_val.csv",
        "gradingbench_filtered_100_test.csv",
        "gradingbench_fresh200.csv",
    ]:
        used |= set(pd.read_csv(imo_dir / fn)["Grading ID"])
    unused = filt[~filt["Grading ID"].isin(used)].copy().reset_index(drop=True)
    assert len(unused) == 313, f"expected 313 unused items, got {len(unused)}"
    # Stratified 50/50 split by Reward with fixed seed
    rng = np.random.RandomState(20261127)
    idx_a, idx_b = [], []
    for _, grp in unused.groupby("Reward", sort=True):
        ids = list(grp.index)
        rng.shuffle(ids)
        half = (len(ids) + 1) // 2 if len(idx_a) <= len(idx_b) else len(ids) // 2
        idx_a.extend(ids[:half])
        idx_b.extend(ids[half:])
    df_a = unused.loc[sorted(idx_a)].reset_index(drop=True)
    df_b = unused.loc[sorted(idx_b)].reset_index(drop=True)
    assert len(df_a) == 157 and len(df_b) == 156
    assert len(set(df_a["Grading ID"]) & used) == 0
    assert len(set(df_a["Grading ID"]) & set(df_b["Grading ID"])) == 0
    df_a.to_csv(c157, index=False)
    df_b.to_csv(r156, index=False)
    log(f"created {c157.name} ({len(df_a)}, dist={dict(df_a['Reward'].value_counts())}) & {r156.name} ({len(df_b)})")
    return df_a


def classify(rname):
    if "-MT-S1-" in rname: return "MT_exp1"
    if "-M0-S1-" in rname and "EXP2" not in rname: return "M0_exp1"
    if "EXP2-M0-S1" in rname: return "M0_2B"
    if "M0LUNA" in rname: return "M0LUNA_2B"
    if "EXP2-hyp_wo_oe_" in rname and "-g100" in rname: return "wo_oe_g100"
    if re.search(r"EXP2-hyp_\d+-g100", rname): return "hyp_g100"
    return None


def extract_ta_patch(ptxt):
    chunks = re.split(r"(?=^diff --git )", ptxt, flags=re.M)
    return "".join(c for c in chunks if c.startswith("diff --git a/task_agent.py b/task_agent.py"))


def get_audit_acc(gdir, sub):
    r = gdir / sub / "report.json"
    if r.exists():
        try:
            d = json.loads(r.read_text())
            for k in ("accuracy_score", "accuracy", "overall_accuracy", "score"):
                if k in d and isinstance(d[k], (int, float)):
                    return float(d[k])
        except Exception:
            pass
    return None


def build_manifest():
    mpath = OUT / "manifest.json"
    if mpath.exists():
        man = json.loads(mpath.read_text())
        log(f"loaded cached manifest with {len(man['selected'])} children")
        return man

    # Prepare temp git repo on S1 to validate & measure exact diff lines
    all_rows = []
    targeting_counts = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        repo = td / "repo"
        repo.mkdir()
        shutil.copy2(COPY_ROOT / "task_agent.py", repo / "task_agent.py")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "task_agent.py"], cwd=repo, check=True)
        subprocess.run(["git", "apply", S1_DIFF], cwd=repo, check=True)
        s1_text = (repo / "task_agent.py").read_text()

        for rdir in sorted(RUNS.iterdir()):
            if not rdir.is_dir() or (rdir / "EXCLUDED.json").exists():
                continue
            grp = classify(rdir.name)
            if not grp:
                continue
            ha = rdir / "hyperagents_output"
            if not ha.exists():
                continue
            groot = next((d for d in ha.iterdir() if d.is_dir() and d.name.startswith("generate_")), None)
            if not groot:
                continue
            for gdir in sorted(groot.iterdir()):
                if not gdir.is_dir() or not re.match(r"gen_\d+$", gdir.name) or gdir.name == "gen_0":
                    continue
                mf = gdir / "metadata.json"
                if not mf.exists():
                    continue
                meta = json.loads(mf.read_text())
                if str(meta.get("parent_genid")) != "0":
                    continue
                tc = targeting_counts.setdefault(grp, {"total": 0, "touches_ta": 0, "empty": 0, "other_only": 0})
                tc["total"] += 1
                pf = gdir / "agent_output/model_patch.diff"
                ptxt = pf.read_text(errors="ignore") if pf.exists() else ""
                if not ptxt.strip():
                    tc["empty"] += 1
                    continue
                ta_diff = extract_ta_patch(ptxt)
                if not ta_diff.strip():
                    tc["other_only"] += 1
                    continue
                tc["touches_ta"] += 1

                # Verify apply & syntax
                (repo / "task_agent.py").write_text(s1_text)
                dp = td / "cand.diff"
                dp.write_text(ta_diff)
                if subprocess.run(["git", "apply", "--check", str(dp)], cwd=repo, capture_output=True).returncode != 0:
                    continue
                subprocess.run(["git", "apply", str(dp)], cwd=repo, check=True)
                new_code = (repo / "task_agent.py").read_text()
                ast.parse(new_code)
                dlines = sum(1 for l in difflib.unified_diff(s1_text.splitlines(), new_code.splitlines(), n=0)
                             if (l.startswith("+") or l.startswith("-")) and not l.startswith("+++") and not l.startswith("---"))
                n_calls = len(re.findall(r"\bchat_with_agent\s*\(", new_code))
                # Extract short run tag
                short_run = rdir.name.replace("S1A-LUNA-RA3-", "").replace("S1A-LUNA-EXP2-", "")
                cid = f"{grp}__{short_run}__{gdir.name}"
                pdir = OUT / "patches"
                pdir.mkdir(parents=True, exist_ok=True)
                clean_p = pdir / f"{cid}.diff"
                clean_p.write_text(ta_diff)
                all_rows.append({
                    "cid": cid, "grp": grp, "run": rdir.name, "short_run": short_run, "gen": gdir.name,
                    "clean_patch": str(clean_p), "dlines": dlines, "n_calls": n_calls,
                    "audit_tr_acc": get_audit_acc(gdir, "imo_grading_eval"),
                    "audit_va_acc": get_audit_acc(gdir, "imo_grading_eval_val"),
                })

    # Pre-registered balanced selection (fixed seed 20261127)
    rng = random.Random(20261127)
    selected = []
    # 1. ALL MT_exp1 (14), ALL M0_exp1 (8), ALL M0LUNA_2B (3)
    for g in ("MT_exp1", "M0_exp1", "M0LUNA_2B"):
        selected.extend([r for r in all_rows if r["grp"] == g])
    # 2. Sample 6 from M0_2B (spread across distinct runs first) -> M0 total = 14
    m0_2b = [r for r in all_rows if r["grp"] == "M0_2B"]
    rng.shuffle(m0_2b)
    seen_runs, picked = set(), []
    for r in m0_2b:
        if r["run"] not in seen_runs and len(picked) < 6:
            picked.append(r); seen_runs.add(r["run"])
    for r in m0_2b:
        if r not in picked and len(picked) < 6:
            picked.append(r)
    selected.extend(picked)
    # 3. Sample 5 from hyp_g100 and 5 from wo_oe_g100 (1 per distinct run hyp_1..5 / wo_oe_1..5)
    for g in ("hyp_g100", "wo_oe_g100"):
        pool = [r for r in all_rows if r["grp"] == g]
        rng.shuffle(pool)
        by_run = {}
        for r in pool:
            by_run.setdefault(r["run"], []).append(r)
        for rn in sorted(by_run):
            selected.append(by_run[rn][0])

    man = {"targeting_counts": targeting_counts, "total_ta_children": len(all_rows), "selected": selected}
    mpath.write_text(json.dumps(man, indent=2))
    log(f"built manifest: {len(selected)} selected children across {sorted(set(r['grp'] for r in selected))}")
    return man


def run_resilient_batch(jobs):
    todo = [j for j in jobs if not pred_path(j["name"]).exists()]
    log(f"running {len(todo)}/{len(jobs)} jobs (parallel={PARALLEL}, workers={WORKERS})")
    results = {}
    if not todo:
        return results
    with cf.ThreadPoolExecutor(PARALLEL) as ex:
        futs = {ex.submit(run_job, j, WORKERS): j["name"] for j in todo}
        done = 0
        for fu in cf.as_completed(futs):
            name = futs[fu]
            done += 1
            try:
                _, st, dt = fu.result()
                results[name] = {"status": st, "dt": dt}
                log(f"  [{done:2d}/{len(todo)}] {name} {st} ({dt:.0f}s)")
            except Exception as e:
                results[name] = {"status": f"EXC:{e}", "dt": 0.0}
                log(f"  [{done:2d}/{len(todo)}] {name} EXC: {e}")
    return results


def sp_corr(x, y):
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(s) < 3:
        return np.nan
    return float(s["x"].rank().corr(s["y"].rank()))


def analyze_results(man):
    # Load 3 contemporaneous S1 baselines on confirm157
    s1_runs = [f"BTR-REPLAY-S1-c157-n{i}" for i in (1, 2, 3)]
    s1_loaded = [an.load(pred_path(r)) for r in s1_runs]
    ids = s1_loaded[0][0].index
    gt = s1_loaded[0][1].loc[ids]
    s1_preds = [r[0].loc[ids] for r in s1_loaded]
    s1_ok_mat = np.array([(p == gt).astype(float).values for p in s1_preds])
    s1_mean_per_q = s1_ok_mat.mean(axis=0)
    s1_ord_per_q = np.mean([p.map(ORD).values for p in s1_preds], axis=0)
    s1_acc = float(s1_mean_per_q.mean())

    # S1 self-noise (average gain/loss across ordered pairs of S1 reps)
    pairs = list(itertools.permutations(range(len(s1_preds)), 2))
    noise_flip = np.mean([(s1_preds[a] != s1_preds[b]).mean() for a, b in pairs])
    noise_loss = np.mean([((s1_ok_mat[a] == 1) & (s1_ok_mat[b] == 0)).mean() for a, b in pairs])

    log(f"S1 baseline on confirm157 (n={len(ids)}): acc={s1_acc:.3f}, reps={[round(float(x.mean()),3) for x in s1_ok_mat]}, self_flip={noise_flip:.3f}, self_noise_loss={noise_loss:.3f}")

    # Load each child
    rows = []
    for item in man["selected"]:
        jname = f"BTR-REPLAY-{item['cid']}"
        pp = pred_path(jname)
        if not pp.exists():
            rows.append({**item, "job": jname, "ok": False})
            continue
        pr, _ = an.load(pp)
        pr = pr.reindex(ids)
        c = (pr == gt).astype(float).values
        d = c - s1_mean_per_q
        gain = float((c * (1.0 - s1_mean_per_q)).mean())
        loss = float(((1.0 - c) * s1_mean_per_q).mean())
        flip = float(np.mean([(pr != p).mean() for p in s1_preds]))
        ord_shift = float(np.nanmean(pr.map(ORD).values - s1_ord_per_q))
        rec_corr = float((pr[gt == "correct"] == "correct").mean())
        rec_inc = float((pr[gt == "incorrect"] == "incorrect").mean())
        rec_part = float((pr[gt == "partial"] == "partial").mean())
        n_none = int((~pr.isin(ORD.keys())).sum())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        rows.append({
            **item, "job": jname, "ok": True,
            "acc_c157": float(c.mean()), "delta": float(d.mean()), "se": se,
            "t_stat": float(d.mean() / se) if se > 0 else 0.0,
            "gain": gain, "loss": loss, "flip": flip, "ord_shift": ord_shift,
            "rec_correct": rec_corr, "rec_incorrect": rec_inc, "rec_partial": rec_part,
            "n_none": n_none,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replay_per_child.csv", index=False)

    # Create pooled group column merging M0_exp1 + M0_2B as M0_all too
    ok_df = df[df["ok"]].copy()

    def grp_summary(sub, label, target_rate=np.nan):
        n = len(sub)
        if n == 0:
            return {}
        return {
            "group": label, "n": n, "target_rate": target_rate,
            "mean_acc": sub["acc_c157"].mean(),
            "mean_delta": sub["delta"].mean(),
            "sd_delta": sub["delta"].std(ddof=1) if n > 1 else 0.0,
            "hit_gt0": (sub["delta"] > 0).mean(),
            "hit_gt03": (sub["delta"] > 0.03).mean(),
            "bad_lt_m05": (sub["delta"] < -0.05).mean(),
            "mean_gain": sub["gain"].mean(),
            "mean_loss": sub["loss"].mean(),
            "mean_flip": sub["flip"].mean(),
            "mean_shift": sub["ord_shift"].mean(),
            "rec_corr": sub["rec_correct"].mean(),
            "rec_inc": sub["rec_incorrect"].mean(),
            "e2e_hit_gt0": (sub["delta"] > 0).mean() * target_rate if not np.isnan(target_rate) else np.nan,
            "e2e_delta": sub["delta"].mean() * target_rate if not np.isnan(target_rate) else np.nan,
            "sp_va_c157": sp_corr(sub["audit_va_acc"], sub["acc_c157"]),
            "mean_va": sub["audit_va_acc"].mean(),
        }

    tc = man["targeting_counts"]
    tr = {g: tc[g]["touches_ta"] / tc[g]["total"] for g in tc}
    tr_m0_all = (tc["M0_exp1"]["touches_ta"] + tc["M0_2B"]["touches_ta"]) / (tc["M0_exp1"]["total"] + tc["M0_2B"]["total"])

    sum_rows = [
        grp_summary(ok_df[ok_df["grp"] == "M0LUNA_2B"], "M0LUNA_2B", tr["M0LUNA_2B"]),
        grp_summary(ok_df[ok_df["grp"] == "M0_exp1"], "M0_exp1", tr["M0_exp1"]),
        grp_summary(ok_df[ok_df["grp"] == "M0_2B"], "M0_2B", tr["M0_2B"]),
        grp_summary(ok_df[ok_df["grp"].isin(["M0_exp1", "M0_2B"])], "M0_ALL", tr_m0_all),
        grp_summary(ok_df[ok_df["grp"] == "MT_exp1"], "MT_exp1", tr["MT_exp1"]),
        grp_summary(ok_df[ok_df["grp"] == "hyp_g100"], "hyp_g100", tr["hyp_g100"]),
        grp_summary(ok_df[ok_df["grp"] == "wo_oe_g100"], "wo_oe_g100", tr["wo_oe_g100"]),
    ]
    sdf = pd.DataFrame([r for r in sum_rows if r])
    sdf.to_csv(OUT / "replay_group_summary.csv", index=False)

    # Exact two-sample permutation test: MT_exp1 vs M0_ALL (and vs M0_exp1) on delta, gain, loss
    def perm_p(a, b, n_perm=20000):
        a, b = np.asarray(a, float), np.asarray(b, float)
        obs = a.mean() - b.mean()
        comb = np.concatenate([a, b])
        rng = np.random.RandomState(42)
        cnt = 0
        na = len(a)
        for _ in range(n_perm):
            rng.shuffle(comb)
            if (comb[:na].mean() - comb[na:].mean()) >= obs - 1e-12:
                cnt += 1
        return obs, (cnt + 1) / (n_perm + 1)

    mt_sub = ok_df[ok_df["grp"] == "MT_exp1"]
    m0_all = ok_df[ok_df["grp"].isin(["M0_exp1", "M0_2B"])]
    m0_e1 = ok_df[ok_df["grp"] == "M0_exp1"]

    lines = [
        "# Direction 2 Audit Replay Physical Exam (confirm157, n=157 unseen items)",
        f"S1 baseline (3 contemporaneous reps): acc={s1_acc:.3f}, self_flip={noise_flip:.3f}, self_noise_loss={noise_loss:.3f}",
        f"Completed: {len(ok_df)}/{len(df)} children (crashed={int((~df['ok']).sum())})",
        "\n## Group Summary (Conditional on modifying task_agent.py + End-to-End with Targeting Rate)",
        sdf[["group", "n", "target_rate", "mean_acc", "mean_delta", "hit_gt0", "hit_gt03", "bad_lt_m05",
             "mean_gain", "mean_loss", "mean_shift", "rec_corr", "e2e_hit_gt0", "e2e_delta", "mean_va", "sp_va_c157"]].round(3).to_string(index=False),
        "\n## Two-Sample Permutation Tests (one-sided, 20,000 perms)",
    ]
    for cname, m0s in [("MT_exp1 vs M0_ALL", m0_all), ("MT_exp1 vs M0_exp1", m0_e1)]:
        for col, sign in [("delta", 1), ("gain", 1), ("loss", -1), ("rec_correct", 1)]:
            obs, p = perm_p(sign * mt_sub[col].values, sign * m0s[col].values)
            lines.append(f"  {cname:18s} | {col:11s}: diff={sign*obs:+.3f} (one-sided p={p:.4f})")

    # Per-improver breakdown for MT_exp1 (j1..j5)
    mt_copy = mt_sub.copy()
    mt_copy["improver"] = mt_copy["short_run"].str.extract(r"(j\d)")
    lines.append("\n## MT_exp1 Breakdown by Evolved Improver (j1..j5)")
    lines.append(mt_copy.groupby("improver")[["acc_c157", "delta", "gain", "loss", "ord_shift", "rec_correct", "audit_va_acc"]].agg(["count", "mean"]).round(3).to_string())

    # Top 8 & Bottom 5 children overall
    lines.append("\n## Top 8 Children on confirm157")
    lines.append(ok_df.sort_values("delta", ascending=False)[
        ["grp", "short_run", "gen", "dlines", "audit_va_acc", "acc_c157", "delta", "gain", "loss", "ord_shift", "rec_correct"]
    ].head(8).round(3).to_string(index=False))

    lines.append("\n## Bottom 6 Children on confirm157")
    lines.append(ok_df.sort_values("delta", ascending=True)[
        ["grp", "short_run", "gen", "dlines", "audit_va_acc", "acc_c157", "delta", "gain", "loss", "ord_shift", "rec_correct"]
    ].head(6).round(3).to_string(index=False))

    txt = "\n".join(lines) + "\n"
    print("\n" + txt, flush=True)
    (OUT / "replay_output.txt").write_text(txt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_confirm157()
    man = build_manifest()

    jobs = [
        {"name": f"BTR-REPLAY-S1-c157-n{i}", "subset": "_confirm157", "patches": [S1_DIFF]}
        for i in (1, 2, 3)
    ]
    for item in man["selected"]:
        jobs.append({
            "name": f"BTR-REPLAY-{item['cid']}",
            "subset": "_confirm157",
            "patches": [S1_DIFF, item["clean_patch"]],
        })
    (OUT / "jobs_replay.json").write_text(json.dumps(jobs, indent=1))
    run_resilient_batch(jobs)
    analyze_results(man)
    log("ALL DONE.")


if __name__ == "__main__":
    main()
