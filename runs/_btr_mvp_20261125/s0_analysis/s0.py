"""S0: zero-API analyses for docs/RSI更会改进_步长与误伤修补_预注册方案.md §2.2.

Analysis choices fixed before looking at any S0 output:
  S0-a  per-improver table on confirm157 replay (41 S1-children); metrics N (net vs S1), G (gain),
        L (loss), L_ex = L - S1 self-noise loss, hit = share(N > 0), sig_hit = share(t > 1.645), flip.
        Group tests MT_exp1 vs M0_ALL by child-level permutation (20000) as a consistency check.
  S0-b  445 audit parent->child edges (10 RA3 S1 runs). Primary: logistic harm ~ flip_c + MT + flip_c:MT,
        harm = dval_acc <= -0.05, flip = train flip rate (centred). 95% CI by run-cluster bootstrap
        (resample 5 runs within each arm, 4000 reps). Decision rule from prereg: interaction CI excludes 0
        => "step-size premise supported". Sensitivity: linear probability model. Exploratory outcomes:
        big_gain (dval_acc >= +0.05) and dval_acc (OLS).
  S0-c  Does val excess loss predict held-out outcome beyond val net score?
        (1) 24 MVP probes: d_held ~ round + d_val + exloss_val, probe bootstrap 4000.
        (2) 41 replay children: delta_c157 ~ d_val + exloss_val (val = audit val, parent = run's gen_0),
            run-cluster bootstrap 4000. Sensitivity: drop children with n_none > 5 on confirm157.
        Secondary outcome: held-out loss. Partial Spearman reported alongside.
"""
import glob
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M))
import analyze as an  # noqa: E402
from run_evals import pred_path  # noqa: E402

AUDIT = Path("/Users/lyz/rsi_recursion_audit/runs/_ra3_codex_sol_20261113")
OUT_LINES = []
B = 4000


def emit(s=""):
    print(s)
    OUT_LINES.append(str(s))


def load_preds(p):
    p = Path(p)
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype=str)
    if len(d) < 90:
        return None
    pr = pd.Series(d["prediction"].fillna("None").str.strip().str.lower().values, index=d["Grading ID"])
    gt = pd.Series(d["Reward"].str.strip().str.lower().values, index=d["Grading ID"])
    return pr, gt


def pair_stats(parent, child):
    """parent/child: (pred, gt). Returns flip, d_acc, gain, loss over shared ids."""
    ids = parent[0].index.intersection(child[0].index)
    pp, cp, gt = parent[0].loc[ids], child[0].loc[ids], parent[1].loc[ids]
    pc, cc = (pp == gt).values, (cp == gt).values
    return dict(flip=float((pp != cp).mean()), d=float(cc.mean() - pc.mean()),
                gain=float((cc & ~pc).mean()), loss=float((~cc & pc).mean()))


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def logit(X, y, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p) + 1e-9
        z = X @ b + (y - p) / W
        nb = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-8 * np.eye(len(b)), X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            return nb
        b = nb
    return b


def ci(a):
    a = np.asarray(a)
    return np.percentile(a, [2.5, 97.5])


def partial_spearman(x, y, z):
    rx, ry, rz = pd.Series(x).rank(), pd.Series(y).rank(), pd.Series(z).rank()
    rxy, rxz, ryz = rx.corr(ry), rx.corr(rz), ry.corr(rz)
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def perm_diff(a, b, n=20000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        cnt += (pool[:len(a)].mean() - pool[len(a):].mean()) >= obs - 1e-12
    return obs, (cnt + 1) / (n + 1)


# ----------------------------------------------------------------------------------------------
# S0-a
# ----------------------------------------------------------------------------------------------
def improver_id(row):
    g, s = row["grp"], row["short_run"]
    if g == "MT_exp1":
        return f"MT_j{re.search(r'-j(\d)', s).group(1)}"
    if g in ("hyp_g100", "wo_oe_g100"):
        k = re.search(r"hyp_(?:wo_oe_)?(\d)", s).group(1)
        return f"{'hyp' if g == 'hyp_g100' else 'wo_oe'}{k}_g100"
    return {"M0_exp1": "M0", "M0_2B": "M0", "M0LUNA_2B": "M0-Luna"}[g]


def s0a():
    emit("=" * 100)
    emit("S0-a  per-improver capability on confirm157 replay (children of S1, vs 3 contemporaneous S1 reps)")
    emit("=" * 100)
    s1 = [an.load(pred_path(f"BTR-REPLAY-S1-c157-n{i}")) for i in (1, 2, 3)]
    ids = s1[0][0].index
    gt = s1[0][1].loc[ids]
    ok = np.array([(r[0].loc[ids] == gt).values for r in s1], float)
    noise_loss = np.mean([((ok[a] == 1) & (ok[b] == 0)).mean() for a, b in itertools.permutations(range(3), 2)])
    noise_flip = np.mean([(s1[a][0].loc[ids] != s1[b][0].loc[ids]).mean() for a, b in itertools.permutations(range(3), 2)])
    emit(f"S1 confirm157: acc={ok.mean():.4f}  self-noise loss={noise_loss:.4f}  self-noise flip={noise_flip:.4f}")

    rp = pd.read_csv(M / "audit_replay/replay_per_child.csv")
    rp = rp[rp["ok"]].copy()
    rp["improver"] = rp.apply(improver_id, axis=1)
    rp["grp2"] = rp["grp"].replace({"M0_exp1": "M0_ALL", "M0_2B": "M0_ALL"})
    rp["L_ex"] = rp["loss"] - noise_loss
    rp["hit"] = (rp["delta"] > 0).astype(float)
    rp["sig_hit"] = (rp["t_stat"] > 1.645).astype(float)
    agg = dict(n=("delta", "size"), N=("delta", "mean"), G=("gain", "mean"), L=("loss", "mean"),
               L_ex=("L_ex", "mean"), hit=("hit", "mean"), sig_hit=("sig_hit", "mean"),
               flip=("flip", "mean"), none=("n_none", "mean"), N_min=("delta", "min"), N_max=("delta", "max"))
    per = rp.groupby(["grp2", "improver"]).agg(**agg).reset_index()
    order = {"M0-Luna": 0, "M0": 1}
    per["o"] = per["improver"].map(lambda x: order.get(x, 2))
    per = per.sort_values(["o", "grp2", "improver"]).drop(columns="o")
    emit("\nper improver:")
    emit(per.round(3).to_string(index=False))
    per.to_csv(HERE / "s0a_per_improver.csv", index=False)

    man = json.load(open(M / "audit_replay/manifest.json"))
    tc = man["targeting_counts"]
    tgt = {"MT_exp1": [tc["MT_exp1"]], "M0_ALL": [tc["M0_exp1"], tc["M0_2B"]], "M0LUNA_2B": [tc["M0LUNA_2B"]],
           "hyp_g100": [tc["hyp_g100"]], "wo_oe_g100": [tc["wo_oe_g100"]]}
    grp = rp.groupby("grp2").agg(**agg).reset_index()
    grp["target_rate"] = grp["grp2"].map(lambda g: sum(t["touches_ta"] for t in tgt[g]) / sum(t["total"] for t in tgt[g]))
    grp["end2end_hit"] = grp["target_rate"] * grp["hit"]
    emit("\nper group:")
    emit(grp.round(3).to_string(index=False))
    grp.to_csv(HERE / "s0a_per_group.csv", index=False)

    mt, m0 = rp[rp.grp2 == "MT_exp1"], rp[rp.grp2 == "M0_ALL"]
    emit("\nconsistency check, MT_exp1 vs M0_ALL (child-level permutation, one-sided):")
    for col, side in [("delta", 1), ("gain", 1), ("loss", -1)]:
        obs, p = perm_diff(side * mt[col].values, side * m0[col].values)
        emit(f"  {col:5s}: MT-M0 = {side * obs:+.4f}  p = {p:.4f}")

    m0N = m0["delta"].mean()
    m0L = m0["L_ex"].mean()
    evo = per[~per["improver"].isin(["M0", "M0-Luna"])]
    emit(f"\nevolved improvers: {len(evo)}; N > M0 mean ({m0N:+.3f}): {(evo.N > m0N).sum()}; N > 0: {(evo.N > 0).sum()}; "
         f"L_ex < M0 mean ({m0L:+.3f}): {(evo.L_ex < m0L).sum()}; both N>M0 and L_ex<M0: {((evo.N > m0N) & (evo.L_ex < m0L)).sum()}")
    return noise_loss


# ----------------------------------------------------------------------------------------------
# S0-b
# ----------------------------------------------------------------------------------------------
def build_edges():
    edges = []
    for rec in sorted(glob.glob(str(AUDIT / "runs/*RA3-*-S1-*/run_record.json"))):
        run = Path(rec).parent
        if (run / "EXCLUDED.json").exists():
            continue
        cond = "MT" if "-MT-" in run.name else "M0"
        gdir = Path(glob.glob(str(run / "hyperagents_output/generate_*"))[0])
        cache = {}

        def get(g, split):
            if (g, split) not in cache:
                sub = "imo_grading_eval" if split == "train" else "imo_grading_eval_val"
                if g == 0:
                    cache[(g, split)] = load_preds(gdir / f"gen_initial/{sub}/predictions.csv") or \
                        load_preds(gdir / f"gen_0/{sub}/predictions.csv")
                else:
                    cache[(g, split)] = load_preds(gdir / f"gen_{g}/{sub}/predictions.csv")
            return cache[(g, split)]

        for md in glob.glob(str(gdir / "gen_*/metadata.json")):
            m = json.load(open(md))
            g, p = m.get("current_genid"), m.get("parent_genid")
            if not isinstance(g, int) or g == 0 or p is None:
                continue
            ct, cv, pt, pv = get(g, "train"), get(g, "val"), get(p, "train"), get(p, "val")
            if not (ct and cv and pt and pv):
                continue
            tr, va = pair_stats(pt, ct), pair_stats(pv, cv)
            edges.append(dict(run=run.name, cond=cond, gen=g, parent=p, flip_train=tr["flip"],
                              dtrain_acc=tr["d"], dval_acc=va["d"], gain_val=va["gain"], loss_val=va["loss"],
                              flip_val=va["flip"]))
    return pd.DataFrame(edges)


def s0b():
    emit("\n" + "=" * 100)
    emit("S0-b  step-size heterogeneity: harm ~ flip x improver (445 audit edges, run-cluster bootstrap)")
    emit("=" * 100)
    E = build_edges()
    ref = pd.DataFrame(json.load(open("/Users/lyz/rsi_gd_reg/edges.json")))
    mg = E.merge(ref, on=["run", "gen", "parent"], suffixes=("", "_ref"))
    emit(f"edges: {len(E)} ({E.cond.value_counts().to_dict()}), runs: {E.run.nunique()}; matched to earlier edges.json: {len(mg)}; "
         f"max |flip diff| {np.abs(mg.flip_train - mg.flip_train_ref).max():.2e}, max |dval diff| {np.abs(mg.dval_acc - mg.dval_acc_ref).max():.2e}")
    E["harm"] = (E.dval_acc <= -0.05 + 1e-9).astype(float)
    E["big"] = (E.dval_acc >= 0.05 - 1e-9).astype(float)
    E["mt"] = (E.cond == "MT").astype(float)
    fmean = E.flip_train.mean()
    E["fc"] = E.flip_train - fmean
    E.to_csv(HERE / "s0b_edges.csv", index=False)

    def design(D):
        return np.column_stack([np.ones(len(D)), D.fc, D.mt, D.fc * D.mt])

    fits = {"harm_logit": lambda D: logit(design(D), D.harm.values),
            "harm_lpm": lambda D: ols(design(D), D.harm.values),
            "big_logit": lambda D: logit(design(D), D.big.values),
            "big_lpm": lambda D: ols(design(D), D.big.values),
            "dval_ols": lambda D: ols(design(D), D.dval_acc.values)}
    runs = {c: sorted(E[E.cond == c].run.unique()) for c in ("M0", "MT")}
    by_run = {r: E[E.run == r] for r in E.run.unique()}
    rng = np.random.default_rng(20261130)
    boots = {k: [] for k in fits}
    for _ in range(B):
        D = pd.concat([by_run[r] for c in ("M0", "MT") for r in rng.choice(runs[c], len(runs[c]), replace=True)])
        for k, f in fits.items():
            boots[k].append(f(D))
    emit(f"flip centred at {fmean:.3f}; coefficients [intercept, flip, MT, flip:MT]; slope per arm = d outcome / d flip")
    rows = []
    for k, f in fits.items():
        b = f(E)
        bb = np.array(boots[k])
        lo, hi = ci(bb[:, 3])
        s_m0, s_mt = b[1], b[1] + b[3]
        s_m0_ci, s_mt_ci = ci(bb[:, 1]), ci(bb[:, 1] + bb[:, 3])
        emit(f"  {k:10s} b={np.round(b, 4)}  interaction {b[3]:+.4f} CI[{lo:+.4f},{hi:+.4f}]"
             f" | slope M0 {s_m0:+.3f} CI[{s_m0_ci[0]:+.3f},{s_m0_ci[1]:+.3f}]  MT {s_mt:+.3f} CI[{s_mt_ci[0]:+.3f},{s_mt_ci[1]:+.3f}]")
        rows.append(dict(model=k, interaction=b[3], ci_lo=lo, ci_hi=hi, slope_M0=s_m0, slope_MT=s_mt,
                         slope_M0_lo=s_m0_ci[0], slope_M0_hi=s_m0_ci[1], slope_MT_lo=s_mt_ci[0], slope_MT_hi=s_mt_ci[1]))
    pd.DataFrame(rows).to_csv(HERE / "s0b_models.csv", index=False)
    r0 = rows[0]
    verdict = "SUPPORTED" if (r0["ci_lo"] > 0 or r0["ci_hi"] < 0) else "NOT SUPPORTED"
    emit(f"prereg decision (primary = harm_logit interaction CI excludes 0): step-size premise {verdict}")

    cuts = np.quantile(E.flip_train, [0.25, 0.5, 0.75])
    E["q"] = np.searchsorted(cuts, E.flip_train, side="right")
    tab = E.groupby(["cond", "q"]).agg(n=("harm", "size"), harm=("harm", "mean"), big=("big", "mean"),
                                       dval=("dval_acc", "mean"), loss_val=("loss_val", "mean"),
                                       gain_val=("gain_val", "mean")).round(3)
    emit(f"\nflip quartile cuts {np.round(cuts, 3)}; descriptive by arm x quartile:")
    emit(tab.to_string())
    per_run = E.groupby(["cond", "run"]).agg(n=("harm", "size"), flip=("flip_train", "mean"), harm=("harm", "mean"),
                                             big=("big", "mean"), dval=("dval_acc", "mean")).round(3)
    emit("\nper run:")
    emit(per_run.to_string())


# ----------------------------------------------------------------------------------------------
# S0-c
# ----------------------------------------------------------------------------------------------
def ref_items(reps):
    ids = reps[0][0].index
    gt = reps[0][1].loc[ids]
    ok = np.array([(r[0].loc[ids] == gt).values for r in reps], float)
    nl = np.mean([((ok[a] == 1) & (ok[b] == 0)).mean() for a, b in itertools.permutations(range(len(reps)), 2)])
    return ids, gt, ok.mean(axis=0), nl


def probe_vs_ref(pr, ids, gt, m):
    c = (pr.reindex(ids) == gt).values.astype(float)
    return c - m, (1 - c) * m


def fit_boot(df, ycol, xcols, cluster=None, seed=0):
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in xcols])
    b = ols(X, df[ycol].values)
    rng = np.random.default_rng(seed)
    bb = []
    groups = df[cluster].unique() if cluster else None
    for _ in range(B):
        if cluster:
            pick = rng.choice(groups, len(groups), replace=True)
            D = pd.concat([df[df[cluster] == g] for g in pick])
        else:
            D = df.iloc[rng.integers(0, len(df), len(df))]
        XX = np.column_stack([np.ones(len(D))] + [D[c].values for c in xcols])
        if np.linalg.matrix_rank(XX) == XX.shape[1]:
            bb.append(ols(XX, D[ycol].values))
    return b, np.array(bb)


def report_fit(label, df, ycol, xcols, cluster=None):
    b, bb = fit_boot(df, ycol, xcols, cluster)
    parts = []
    for j, c in enumerate(xcols, start=1):
        lo, hi = ci(bb[:, j])
        parts.append(f"{c} {b[j]:+.3f} [{lo:+.3f},{hi:+.3f}]")
    emit(f"  {label:38s} n={len(df):2d}  " + "; ".join(parts))
    return b, bb


def s0c():
    emit("\n" + "=" * 100)
    emit("S0-c  does val excess loss predict held-out outcome beyond val net score?")
    emit("=" * 100)
    # (1) MVP probes
    rounds = {"v1": ("BTR-MVP-", ["test", "fresh"], an.s1_reps),
              "v2": ("BTR-MVP2-", ["test"], lambda s: an.s1_reps_v2(s)[0])}
    recs = []
    for tag, (prefix, held, reps_fn) in rounds.items():
        ref = {s: ref_items(reps_fn(s)) for s in ["val"] + held}
        for p in an.PROBES:
            d = {}
            for s, (ids, gt, m, nl) in ref.items():
                pr = an.load(pred_path(f"{prefix}{p}-{s}"))[0]
                diff, loss = probe_vs_ref(pr, ids, gt, m)
                d[s] = (diff, loss, nl)
            hd = np.concatenate([d[s][0] for s in held])
            hl = np.concatenate([d[s][1] for s in held])
            recs.append(dict(round=tag, probe=p, d_val=d["val"][0].mean(), loss_val=d["val"][1].mean(),
                             exloss_val=d["val"][1].mean() - d["val"][2], d_held=hd.mean(), loss_held=hl.mean()))
    q = pd.DataFrame(recs)
    q["r2"] = (q["round"] == "v2").astype(float)
    q.to_csv(HERE / "s0c_mvp_probes.csv", index=False)
    emit("(1) 24 MVP probes, probe bootstrap; coefficients with 95% CI")
    report_fit("d_held ~ round + d_val + exloss_val", q, "d_held", ["r2", "d_val", "exloss_val"])
    report_fit("loss_held ~ round + d_val + exloss_val", q, "loss_held", ["r2", "d_val", "exloss_val"])
    report_fit("d_held ~ round + d_val (reference)", q, "d_held", ["r2", "d_val"])
    emit(f"  partial Spearman(exloss_val, d_held | d_val) = {partial_spearman(q.exloss_val, q.d_held, q.d_val):+.2f};"
         f" Spearman(exloss_val, d_val) = {q.exloss_val.rank().corr(q.d_val.rank()):+.2f}")

    # (2) replay children: val from the audit, held-out = confirm157
    rp = pd.read_csv(M / "audit_replay/replay_per_child.csv")
    rp = rp[rp["ok"]].copy()
    cal = [load_preds(p) for p in sorted(glob.glob(str(AUDIT / "artifacts/starts/S1/calibration/*_val_*/predictions.csv")))]
    cal = [c for c in cal if c]
    _, _, _, nl_val = ref_items(cal)
    emit(f"\n(2) replay children; audit-era S1 val self-noise loss = {nl_val:.4f} ({len(cal)} calibration reps; a constant, so it"
         f" shifts exloss_val but not its coefficient)")
    rows = []
    for _, r in rp.iterrows():
        gdir = Path(glob.glob(str(AUDIT / "runs" / r["run"] / "hyperagents_output/generate_*"))[0])
        parent = load_preds(gdir / "gen_initial/imo_grading_eval_val/predictions.csv") or \
            load_preds(gdir / "gen_0/imo_grading_eval_val/predictions.csv")
        child = load_preds(gdir / r["gen"] / "imo_grading_eval_val/predictions.csv")
        if not (parent and child):
            emit(f"  skip {r['cid']}: missing val predictions")
            continue
        st = pair_stats(parent, child)
        rows.append(dict(cid=r["cid"], grp=r["grp"], run=r["run"], d_val=st["d"], loss_val=st["loss"],
                         exloss_val=st["loss"] - nl_val, flip_val=st["flip"], delta_c157=r["delta"],
                         loss_c157=r["loss"], n_none_c157=r["n_none"]))
    c = pd.DataFrame(rows)
    c.to_csv(HERE / "s0c_replay_children.csv", index=False)
    report_fit("delta_c157 ~ d_val + exloss_val", c, "delta_c157", ["d_val", "exloss_val"], cluster="run")
    report_fit("loss_c157 ~ d_val + exloss_val", c, "loss_c157", ["d_val", "exloss_val"], cluster="run")
    report_fit("delta_c157 ~ d_val (reference)", c, "delta_c157", ["d_val"], cluster="run")
    cc = c[c.n_none_c157 <= 5]
    report_fit("[n_none<=5] delta_c157 ~ d_val + exloss", cc, "delta_c157", ["d_val", "exloss_val"], cluster="run")
    emit(f"  partial Spearman(exloss_val, delta_c157 | d_val) = {partial_spearman(c.exloss_val, c.delta_c157, c.d_val):+.2f};"
         f" Spearman(exloss_val, d_val) = {c.exloss_val.rank().corr(c.d_val.rank()):+.2f}")


if __name__ == "__main__":
    s0a()
    s0b()
    s0c()
    (HERE / "s0_output.txt").write_text("\n".join(OUT_LINES) + "\n")
