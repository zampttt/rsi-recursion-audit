"""P0d: Offline simulation of asymmetric loss-gate rules vs R0/R1/R2 on the 24 existing probes (0 model calls).
Matches offline_review.py data loading, label accounting, and bootstrap conventions exactly.
"""
import itertools
import numpy as np
import pandas as pd

import analyze as an
import offline_review as orv
from run_evals import M, pred_path

ORD = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}
LOSS_TAUS = [round(0.00 + 0.02 * i, 3) for i in range(8)]  # 0.00 .. 0.14
SCREEN_M = orv.SCREEN_M


def ref_stats_ext(reps):
    ids, preds, gt, m, noise_flip = orv.ref_stats(reps)
    pairs = list(itertools.permutations(preds, 2))
    noise_loss = np.mean([((a == gt) & (b != gt)).mean() for a, b in pairs])
    s1_lvl = np.mean([p.map(ORD).values for p in preds], axis=0)
    return ids, preds, gt, m, noise_flip, noise_loss, s1_lvl


def load_round_ext(tag):
    cfg = orv.ROUNDS[tag]
    ref = {s: ref_stats_ext(cfg["reps"](s)) for s in ["val"] + cfg["held"]}
    probes = {}
    for p in an.PROBES:
        d = {}
        for s, (ids, preds, gt, m, noise_flip, noise_loss, s1_lvl) in ref.items():
            pr = an.load(pred_path(f"{cfg['prefix']}{p}-{s}"))[0].reindex(ids)
            c = (pr == gt).astype(float).values
            flip = np.mean([(pr != q).astype(float).values for q in preds], axis=0)
            loss = (1.0 - c) * m
            gain = c * (1.0 - m)
            shift = pr.map(ORD).values - s1_lvl
            d[s] = {"diff": c - m, "flip": flip, "loss": loss, "gain": gain, "shift": shift,
                    "noise": noise_flip, "noise_loss": noise_loss}
        hd = np.concatenate([d[s]["diff"] for s in cfg["held"]])
        hl = np.concatenate([d[s]["loss"] for s in cfg["held"]])
        hg = np.concatenate([d[s]["gain"] for s in cfg["held"]])
        probes[p] = {"val": d["val"], "d_held": hd.mean(), "se_held": hd.std(ddof=1) / np.sqrt(len(hd)),
                     "loss_held": hl.mean(), "gain_held": hg.mean(), "n_held": len(hd)}
    return probes


def decide_ext(v, idx, rule, tau):
    """Return (accept, calls, labels) for one probe on val items idx."""
    if rule in ("R0", "R1", "R2", "R3"):
        return orv.decide(v, idx, rule, tau)
    diff, flip, loss, shift = v["diff"][idx], v["flip"][idx], v["loss"][idx], v["shift"][idx]
    nl = v["noise_loss"]
    n = len(idx)
    m = min(SCREEN_M, n)
    scr = slice(0, m)

    if rule == "L3_shift_t":
        # Zero-label screen on strictness shift, then R1 paired-t
        if np.nanmean(shift[scr]) < -tau:
            return False, m, 0
        dv = diff.mean()
        se = diff.std(ddof=1) / np.sqrt(n)
        labels = int(round(flip.mean() * n))
        return (dv / se > 1 if se > 0 else dv > 0), n, labels

    # Two-stage loss gate: screen on first m items (needs labels only on flipped items in screen)
    loss_scr = loss[scr].mean()
    if loss_scr - nl > tau:
        return False, m, int(round(flip[scr].mean() * m))
    # Full val check
    dv = diff.mean()
    loss_full = loss.mean()
    labels = int(round(flip.mean() * n))
    if loss_full - nl > tau:
        return False, n, labels
    if rule == "L2_loss_naive":
        return dv > 0, n, labels
    if rule == "L1_loss_t":
        se = diff.std(ddof=1) / np.sqrt(n)
        return (dv / se > 1 if se > 0 else dv > 0), n, labels
    raise ValueError(rule)


def evaluate_ext(probes, rule, tau, n, rng=None, reps=1):
    out = []
    for _ in range(reps):
        gain = harm = miss = calls = labels = acc = 0
        for p, d in probes.items():
            idx = np.arange(100) if rng is None else rng.permutation(100)[:n]
            a, c, l = decide_ext(d["val"], idx, rule, tau)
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


def best_loss_tau(probes, rule):
    # Use deterministic average over 200 orderings on n=100 for screen stability
    rng = np.random.default_rng(13)
    return max(LOSS_TAUS, key=lambda t: (evaluate_ext(probes, rule, t, 100, rng, 200)["net_gain"], t))


def main():
    R = {t: load_round_ext(t) for t in orv.ROUNDS}
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    tau_r2 = {"v1": orv.best_tau(R["v2"], "R2"), "v2": orv.best_tau(R["v1"], "R2")}
    tau_l1 = {"v1": best_loss_tau(R["v2"], "L1_loss_t"), "v2": best_loss_tau(R["v1"], "L1_loss_t")}
    tau_l2 = {"v1": best_loss_tau(R["v2"], "L2_loss_naive"), "v2": best_loss_tau(R["v1"], "L2_loss_naive")}
    emit(f"cross-calibrated taus: R2={tau_r2}; L1(loss+t)={tau_l1}; L2(loss+naive)={tau_l2}")

    rows = []
    for n in (100, 50, 25):
        for t, pr in R.items():
            rng = np.random.default_rng(7)
            reps = 1 if n == 100 else 2000
            specs = [
                ("R0", None, "R0 naive"),
                ("R1", None, "R1 paired-t"),
                ("R2", tau_r2[t], "R2 BTR (cv tau)"),
                ("L1_loss_t", 0.05, "L1 loss+t (tau .05)"),
                ("L1_loss_t", tau_l1[t], "L1 loss+t (cv tau)"),
                ("L2_loss_naive", 0.05, "L2 loss+naive (tau .05)"),
                ("L2_loss_naive", tau_l2[t], "L2 loss+naive (cv tau)"),
                ("L3_shift_t", 0.25, "L3 shift(.25)+t [exp]"),
            ]
            for rule, tau, lab in specs:
                need_perm = rule not in ("R0", "R1") or n < 100
                res = evaluate_ext(pr, rule, tau, n, rng, 2000 if need_perm else 1)
                rows.append({"n_val": n, "round": t, "rule": lab, **{k: round(v, 3) for k, v in res.items()}})

    df = pd.DataFrame(rows)
    tot = df.groupby(["n_val", "rule"], sort=False)[
        ["accepted", "net_gain", "harmful_acc", "good_rejected", "calls", "labels"]
    ].sum().round(2)
    emit("\n## Both rounds summed (24 probes)\n" + tot.to_string())
    emit("\n## Per round (n_val=100)\n" + df[df["n_val"] == 100].to_string(index=False))

    # Incremental information test: does loss_ex_val predict d_held beyond d_val?
    # Equivalently, do gain_val and loss_val carry unequal weights for d_held?
    recs = []
    for t, pr in R.items():
        for p, d in pr.items():
            v = d["val"]
            recs.append({
                "round": t, "probe": p,
                "d_val": v["diff"].mean(),
                "gain_val": v["gain"].mean(),
                "loss_val": v["loss"].mean(),
                "gain_ex_val": v["gain"].mean() - v["noise_loss"],
                "loss_ex_val": v["loss"].mean() - v["noise_loss"],
                "shift_val": float(np.nanmean(v["shift"])),
                "d_held": d["d_held"], "se_held": d["se_held"],
                "gain_held": d["gain_held"], "loss_held": d["loss_held"],
            })
    q = pd.DataFrame(recs)

    def fit_d_loss(qq):
        X = np.column_stack([np.ones(len(qq)), (qq["round"] == "v2").astype(float), qq["d_val"], qq["loss_ex_val"]])
        return np.linalg.lstsq(X, qq["d_held"].values, rcond=None)[0]

    def fit_gl(qq):
        X = np.column_stack([np.ones(len(qq)), (qq["round"] == "v2").astype(float), qq["gain_val"], qq["loss_val"]])
        return np.linalg.lstsq(X, qq["d_held"].values, rcond=None)[0]

    b1 = fit_d_loss(q)
    b2 = fit_gl(q)
    rng = np.random.default_rng(0)
    boots1, boots2 = [], []
    for _ in range(4000):
        s = q.iloc[rng.integers(0, len(q), len(q))]
        if s["round"].nunique() == 2:
            boots1.append(fit_d_loss(s))
            boots2.append(fit_gl(s))
    ci1 = np.percentile(boots1, [2.5, 97.5], axis=0)
    ci2 = np.percentile(boots2, [2.5, 97.5], axis=0)

    emit("\n## Channel weights (24 probes, OLS + 4000 bootstrap 95% CI)")
    emit(f"d_held ~ round + d_val + loss_ex_val:")
    emit(f"  coef d_val       = {b1[2]:+.3f} [{ci1[0, 2]:+.3f}, {ci1[1, 2]:+.3f}]")
    emit(f"  coef loss_ex_val = {b1[3]:+.3f} [{ci1[0, 3]:+.3f}, {ci1[1, 3]:+.3f}]")
    emit(f"d_held ~ round + gain_val + loss_val:")
    emit(f"  coef gain_val    = {b2[2]:+.3f} [{ci2[0, 2]:+.3f}, {ci2[1, 2]:+.3f}]")
    emit(f"  coef loss_val    = {b2[3]:+.3f} [{ci2[0, 3]:+.3f}, {ci2[1, 3]:+.3f}]")

    rv, rl, rh = q["d_val"].rank(), q["loss_ex_val"].rank(), q["d_held"].rank()
    r_lh, r_lv, r_vh = rl.corr(rh), rl.corr(rv), rv.corr(rh)
    partial = (r_lh - r_lv * r_vh) / np.sqrt((1 - r_lv ** 2) * (1 - r_vh ** 2))
    emit(f"Spearman: d_val~d_held={r_vh:.2f}, loss_ex_val~d_held={r_lh:.2f}, partial(loss_ex_val, d_held | d_val)={partial:.2f}")

    # Pure-val routing to Surgical Repair: high gain_ex_val AND elevated loss_ex_val
    emit("\n## Pure-val repair candidates (gain_ex_val >= 0.04 and loss_ex_val >= 0.03)")
    cand = q[(q["gain_ex_val"] >= 0.04) & (q["loss_ex_val"] >= 0.03)].sort_values("gain_ex_val", ascending=False)
    emit(cand[["round", "probe", "d_val", "gain_ex_val", "loss_ex_val", "shift_val", "d_held", "gain_held", "loss_held"]].round(3).to_string(index=False))

    (M / "p0d_output.txt").write_text("\n".join(lines) + "\n")
    df.to_csv(M / "p0d_rules.csv", index=False)


if __name__ == "__main__":
    main()
