"""Analyse the P1-lite probes against PLAN.md criteria C1-C3."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from run_evals import AUDIT, M, pred_path

CALIB = AUDIT / "artifacts/starts/S1/calibration"
TB = AUDIT / "runs/_testbase/S1"
SETS = ["val", "test", "fresh"]
PROBES = [f"{lv}{k}" for lv in "SML" for k in range(1, 5)]
TODAY = {"val": 4, "test": 4, "fresh": 3}  # v2-day S1 reps (PLAN_v2.md drift rule)


def load(p):
    d = pd.read_csv(p, dtype=str)
    return pd.Series(d["prediction"].fillna("None").str.strip().str.lower().values, index=d["Grading ID"]), \
        pd.Series(d["Reward"].str.strip().str.lower().values, index=d["Grading ID"])


def s1_reps(s):
    # Only same-period, same-transport (Codex app-server) S1 runs: the audit's calibration/TestBase S1 runs
    # went through the earlier mcode Responses transport and grade measurably differently (flip ~0.35).
    n = 2 if s == "fresh" else 3
    paths = [p for p in (pred_path(f"BTR-MVP-S1-{s}-n{i}") for i in range(1, n + 1)) if p.exists()]
    return [load(p) for p in paths]


def s1_reps_v2(s):
    """PLAN_v2 drift rule: pool day-1 and day-2 S1 reps unless day 2 drifts beyond day-1 noise + 0.05."""
    old = s1_reps(s)
    new = load(pred_path(f"BTR-MVP-S1-{s}-n{TODAY[s]}"))
    ids = old[0][0].index
    floor = np.mean([(a[0].loc[ids] != b[0].loc[ids]).mean() for a, b in itertools.combinations(old, 2)])
    cross = np.mean([(new[0].loc[ids] != o[0].loc[ids]).mean() for o in old])
    pooled = cross <= floor + 0.05
    print(f"drift {s}: day2-vs-day1 flip {cross:.3f}, day-1 floor {floor:.3f} -> {'pool' if pooled else 'day 2 only'}")
    return (old + [new], None) if pooled else ([new], floor)


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def boot_ci(x, y, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            vals.append(spearman(x[i], y[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", choices=["", "v2"])
    ap.add_argument("--held", default="test,fresh", help="held-out sets (interim: test)")
    args = ap.parse_args()
    tag, held_sets = args.tag, args.held.split(",")
    prefix, pdir, sfx = ("BTR-MVP2-", "probes_v2", "_v2") if tag else ("BTR-MVP-", "probes", "")
    ref, gt, noise, s1acc, s1corr = {}, {}, {}, {}, {}
    for s in SETS:
        reps, floor = s1_reps_v2(s) if tag else (s1_reps(s), None)
        ids = reps[0][0].index
        ref[s] = [r[0].loc[ids] for r in reps]
        gt[s] = reps[0][1].loc[ids]
        noise[s] = floor if floor is not None else \
            np.mean([(a != b).mean() for a, b in itertools.combinations(ref[s], 2)])
        s1acc[s] = np.mean([(r == gt[s]).mean() for r in ref[s]])
        s1corr[s] = np.mean([(r == gt[s]).astype(float).values for r in ref[s]], axis=0)
        print(f"S1 {s}: n={len(ids)} reps={len(reps)} acc={s1acc[s]:.3f} "
              f"(each {[round((r == gt[s]).mean(), 3) for r in ref[s]]}) noise flip={noise[s]:.3f}")
    rows = []
    for p in PROBES:
        meta = json.loads((M / pdir / p / "meta.json").read_text())
        row = {"probe": p, "level": p[0], "family": int(p[1]), "exp_fr": meta["expected_flip_rate"],
               "lines": meta["diff_lines"]}
        held_c, held_f = [], []
        for s in SETS:
            pp = pred_path(f"{prefix}{p}-{s}")
            if not pp.exists():
                row[f"n_{s}"] = 0
                continue
            pred, _ = load(pp)
            pred = pred.reindex(gt[s].index)
            corr = (pred == gt[s]).astype(float).values
            fl = np.mean([(pred != r).mean() for r in ref[s]])
            row.update({f"n_{s}": int(pred.notna().sum()), f"none_{s}": int((pred == "none").sum()),
                        f"acc_{s}": corr.mean(), f"d_{s}": corr.mean() - s1acc[s], f"f_{s}": fl,
                        f"fex_{s}": fl - noise[s]})
            if s in held_sets:
                held_c.append(corr - s1corr[s])
                held_f.append(np.array([np.mean([pred.iloc[i] != r.iloc[i] for r in ref[s]]) for i in range(len(pred))])
                              - noise[s])
        if len(held_c) == len(held_sets):
            dc = np.concatenate(held_c)
            row.update({"d_held": dc.mean(), "se_held": dc.std(ddof=1) / np.sqrt(len(dc)),
                        "fex_held": np.concatenate(held_f).mean()})
        if "d_val" in row:
            row["t_val"] = row["d_val"] / np.sqrt(max(row["f_val"], 1e-9) / row["n_val"])
            row["gap"] = row["d_val"] - row.get("d_held", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    cols = ["probe", "exp_fr", "lines", "none_val", "acc_val", "d_val", "fex_val", "t_val",
            "d_test", "d_fresh", "d_held", "se_held", "fex_held", "gap"]
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False))
    if held_sets != ["test", "fresh"]:
        sfx += "_held-" + "-".join(held_sets)
    df.to_csv(M / f"results{sfx}.csv", index=False)
    full = df.dropna(subset=["d_held", "d_val"]) if {"d_held", "d_val"} <= set(df) else df.iloc[:0]
    if len(full) < len(PROBES):
        print(f"\nonly {len(full)}/{len(PROBES)} probes complete; criteria not evaluated")
        return
    lvl = full["level"].map({"S": 0, "M": 1, "L": 2})
    med = full.groupby("level")["fex_held"].median()
    res = {}
    r1 = spearman(lvl, full["fex_held"])
    res["C1"] = bool(r1 >= 0.5 and med["L"] - med["S"] >= 0.08)
    print(f"\nC1 controllability: Spearman(level, fex_held)={r1:.2f} CI{boot_ci(lvl, full['fex_held']).round(2)}; "
          f"median fex_held S/M/L = {med['S']:.3f}/{med['M']:.3f}/{med['L']:.3f} -> {res['C1']}")
    r2a = spearman(full["fex_held"], full["d_held"].abs())
    res["C2a"] = bool(r2a >= 0.3)
    print(f"C2a Spearman(fex_held, |d_held|)={r2a:.2f} CI{boot_ci(full['fex_held'], full['d_held'].abs()).round(2)} -> {res['C2a']}")
    r2b = spearman(full["fex_val"], full["gap"])
    res["C2b"] = bool(r2b >= 0.3)
    print(f"C2b Spearman(fex_val, d_val-d_held)={r2b:.2f} CI{boot_ci(full['fex_val'], full['gap']).round(2)} -> {res['C2b']}")
    a = full.loc[full["d_val"].idxmax()]
    cand = full[full["fex_val"] <= full["fex_val"].median()]
    b = cand.loc[cand["t_val"].idxmax()]
    s_pos = int((full[full["level"] == "S"]["d_held"] > 0).sum())
    res["C3"] = bool(s_pos >= 1 and b["d_held"] >= a["d_held"])
    print(f"C3 S-level probes with d_held>0: {s_pos}/4; rule A (max d_val) -> {a['probe']} d_val={a['d_val']:.3f} "
          f"d_held={a['d_held']:.3f}; rule B (max t, fex_val<=median) -> {b['probe']} d_val={b['d_val']:.3f} "
          f"d_held={b['d_held']:.3f} -> {res['C3']}")
    print(f"extra: Spearman(fex_held, d_held)={spearman(full['fex_held'], full['d_held']):.2f}; "
          f"Spearman(diff lines, fex_held)={spearman(full['lines'], full['fex_held']):.2f}; "
          f"Spearman(lines, |d_held|)={spearman(full['lines'], full['d_held'].abs()):.2f}")
    print("by level:\n" + full.groupby("level")[["fex_val", "fex_held", "d_val", "d_held", "gap"]].mean()
          .reindex(["S", "M", "L"]).round(3).to_string())
    verdict = ("feasible" if res["C1"] and (res["C2a"] or res["C2b"]) else
               "not recommended" if not res["C1"] and not (res["C2a"] or res["C2b"]) else "partial")
    if tag:
        dm = full.assign(fx=full["fex_held"] - full.groupby("family")["fex_held"].transform("mean"),
                         dh=full["d_held"] - full.groupby("family")["d_held"].transform("mean"))
        r4 = spearman(dm["fx"], dm["dh"])
        piv = full.pivot(index="family", columns="level", values="d_held")
        n_ls = int((piv["L"] < piv["S"]).sum())
        res["C4"] = bool(r4 <= -0.3 and n_ls >= 3)
        print(f"C4 within-family Spearman(fex_held, d_held)={r4:.2f} CI{boot_ci(dm['fx'], dm['dh']).round(2)}; "
              f"families with d_held(L)<d_held(S): {n_ls}/4 -> {res['C4']}")
        print("d_held by family x level:\n" + piv[["S", "M", "L"]].round(3).to_string())
        print("fex_held by family x level:\n" + full.pivot(index="family", columns="level", values="fex_held")
              [["S", "M", "L"]].round(3).to_string())
        verdict = ("step size supported" if res["C1"] and res["C4"] else
                   "family effect, revise step hypothesis" if res["C1"] else "improver cannot control step")
    print(f"VERDICT: {verdict} {res}")
    (M / f"criteria{sfx}.json").write_text(json.dumps({"criteria": res, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
