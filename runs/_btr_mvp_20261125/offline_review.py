"""Offline review of accept/reject rules on existing per-item predictions (see OFFLINE_PLAN.md)."""
import json

import numpy as np
import pandas as pd

import analyze as an
from run_evals import M, pred_path

ROUNDS = {"v1": {"prefix": "BTR-MVP-", "held": ["test", "fresh"], "reps": an.s1_reps},
          "v2": {"prefix": "BTR-MVP2-", "held": ["test"], "reps": lambda s: an.s1_reps_v2(s)[0]}}
TAUS = [round(0.05 + 0.025 * i, 3) for i in range(11)]
SCREEN_M = 25


def ref_stats(reps):
    ids = reps[0][0].index
    preds = [r[0].loc[ids] for r in reps]
    gt = reps[0][1].loc[ids]
    m = np.mean([(p == gt).astype(float).values for p in preds], axis=0)
    noise = np.mean([(a != b).mean() for i, a in enumerate(preds) for b in preds[i + 1:]])
    return ids, preds, gt, m, noise


def load_round(tag):
    cfg = ROUNDS[tag]
    ref = {s: ref_stats(cfg["reps"](s)) for s in ["val"] + cfg["held"]}
    probes = {}
    for p in an.PROBES:
        d = {}
        for s, (ids, preds, gt, m, noise) in ref.items():
            pr = an.load(pred_path(f"{cfg['prefix']}{p}-{s}"))[0].reindex(ids)
            c = (pr == gt).astype(float).values
            flip = np.mean([(pr != q).astype(float).values for q in preds], axis=0)
            d[s] = {"diff": c - m, "flip": flip, "noise": noise}
        hd = np.concatenate([d[s]["diff"] for s in cfg["held"]])
        hf = np.concatenate([d[s]["flip"] for s in cfg["held"]])
        probes[p] = {"val": d["val"], "d_held": hd.mean(), "se_held": hd.std(ddof=1) / np.sqrt(len(hd)),
                     "f_held": hf.mean(), "n_held": len(hd)}
    return probes


def decide(v, idx, rule, tau):
    """Return (accept, calls, labels) for one probe on val items idx (screen = first SCREEN_M of idx)."""
    diff, flip, noise = v["diff"][idx], v["flip"][idx], v["noise"]
    n = len(idx)
    if rule in ("R2", "R3"):
        scr = idx[:min(SCREEN_M, n)]
        if v["flip"][scr].mean() - noise > tau:
            return False, len(scr), 0
    dv = diff.mean()
    labels = int(round(flip.mean() * n))
    if rule in ("R0", "R3"):
        return dv > 0, n, labels
    if rule == "R1":
        se = diff.std(ddof=1) / np.sqrt(n)
        return dv / se > 1 if se > 0 else dv > 0, n, labels
    return dv > np.sqrt(flip.mean() / n), n, labels  # R2


def evaluate(probes, rule, tau, n, rng=None, reps=1):
    out = []
    for _ in range(reps):
        gain = harm = miss = calls = labels = acc = 0
        for p, d in probes.items():
            idx = np.arange(100) if rng is None else rng.permutation(100)[:n]
            a, c, l = decide(d["val"], idx, rule, tau)
            calls += c
            labels += l
            harmful = d["d_held"] < -2 * d["se_held"]
            good = d["d_held"] > 2 * d["se_held"]
            if a:
                acc += 1
                gain += d["d_held"]
                harm += harmful
            else:
                miss += good
        out.append((acc, gain, harm, miss, calls, labels))
    a = np.array(out, float)
    return dict(zip(["accepted", "net_gain", "harmful_acc", "good_rejected", "calls", "labels"], a.mean(axis=0)))


def best_tau(probes, rule):
    return max(TAUS, key=lambda t: (evaluate(probes, rule, t, 100)["net_gain"], t))


def main():
    R = {t: load_round(t) for t in ROUNDS}
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    for t, pr in R.items():
        emit(f"## {t} truth (held-out n={next(iter(pr.values()))['n_held']})")
        emit(" ".join(f"{p}:{d['d_held']:+.3f}{'H' if d['d_held'] < -2 * d['se_held'] else 'G' if d['d_held'] > 2 * d['se_held'] else ''}"
                      for p, d in pr.items()))
    tau_cv = {"v1": best_tau(R["v2"], "R2"), "v2": best_tau(R["v1"], "R2")}
    tau_cv3 = {"v1": best_tau(R["v2"], "R3"), "v2": best_tau(R["v1"], "R3")}
    emit(f"\ncross-calibrated tau (R2): {tau_cv}; (R3): {tau_cv3}")
    rows = []
    for n in (100, 50, 25):
        for t, pr in R.items():
            rng = np.random.default_rng(7)
            reps = 1 if n == 100 else 2000
            for rule, tau, lab in [("R0", None, "R0 naive"), ("R1", None, "R1 paired-t"),
                                   ("R2", tau_cv[t], "R2 BTR (cv tau)"), ("R2", 0.15, "R2 BTR (tau .15)"),
                                   ("R3", tau_cv3[t], "R3 gate+naive (cv tau)")]:
                if n == 100:
                    # screen subset still random: average over orderings of the 100 val items
                    res = evaluate(pr, rule, tau, 100, rng, 2000) if rule in ("R2", "R3") else evaluate(pr, rule, tau, 100)
                else:
                    res = evaluate(pr, rule, tau, n, rng, reps)
                rows.append({"n_val": n, "round": t, "rule": lab, **{k: round(v, 3) for k, v in res.items()}})
    df = pd.DataFrame(rows)
    tot = df.groupby(["n_val", "rule"], sort=False)[["accepted", "net_gain", "harmful_acc", "good_rejected", "calls", "labels"]].sum().round(2)
    emit("\n## per round\n" + df.to_string(index=False))
    emit("\n## both rounds summed (24 probes)\n" + tot.to_string())

    # Q2: does f_ex_val add information beyond d_val?
    recs = []
    for t, pr in R.items():
        for p, d in pr.items():
            v = d["val"]
            recs.append({"round": t, "probe": p, "d_val": v["diff"].mean(), "fex_val": v["flip"].mean() - v["noise"],
                         "f_val": v["flip"].mean(), "d_held": d["d_held"], "f_held": d["f_held"], "n_held": d["n_held"]})
    q = pd.DataFrame(recs)

    def fit(qq):
        X = np.column_stack([np.ones(len(qq)), (qq["round"] == "v2").astype(float), qq["d_val"], qq["fex_val"]])
        return np.linalg.lstsq(X, qq["d_held"].values, rcond=None)[0]

    b = fit(q)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(4000):
        s = q.iloc[rng.integers(0, len(q), len(q))]
        if s["round"].nunique() == 2:
            boots.append(fit(s))
    boots = np.array(boots)
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    emit(f"\n## Q2 d_held ~ round + d_val + fex_val (24 probes)\n"
         f"coef d_val = {b[2]:+.3f} [{ci[0, 2]:+.3f}, {ci[1, 2]:+.3f}]; coef fex_val = {b[3]:+.3f} [{ci[0, 3]:+.3f}, {ci[1, 3]:+.3f}]")
    rv = q["d_val"].rank()
    rf = q["fex_val"].rank()
    rh = q["d_held"].rank()
    r_fh, r_fv, r_vh = rf.corr(rh), rf.corr(rv), rv.corr(rh)
    partial = (r_fh - r_fv * r_vh) / np.sqrt((1 - r_fv ** 2) * (1 - r_vh ** 2))
    emit(f"Spearman d_val~d_held {r_vh:.2f}; fex_val~d_held {r_fh:.2f}; fex_val~d_val {r_fv:.2f}; partial(fex_val, d_held | d_val) = {partial:.2f}")

    # Q3: gap vs predicted SD
    q["gap"] = (q["d_val"] - q["d_held"]).abs()
    q["sd_pred"] = np.sqrt(q["f_val"] / 100 + q["f_held"] / q["n_held"])
    emit(f"\n## Q3 |d_val - d_held| vs sqrt(f_val/n + f_held/n_held)\nSpearman = {an.spearman(q['sd_pred'], q['gap']):.2f}; "
         f"median |gap|/sd_pred = {np.median(q['gap'] / q['sd_pred']):.2f}; share |gap| > 2 sd_pred = {(q['gap'] > 2 * q['sd_pred']).mean():.2f}")
    emit("\n## per-probe table\n" + q.round(3).to_string(index=False))
    q.to_csv(M / "offline_probes.csv", index=False)
    df.to_csv(M / "offline_rules.csv", index=False)
    (M / "offline_output.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
