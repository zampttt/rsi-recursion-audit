"""Direction-family (F1-F4) and slope-metric validation on full Round 2 data (val=100, test=100, fresh=199, held=299)."""
import itertools
import numpy as np
import pandas as pd

import analyze as an
from run_evals import M, pred_path

FAM_NAMES = {
    "1": "F1 细则里程碑",
    "2": "F2 标签边界",
    "3": "F3 论证核查",
    "4": "F4 先分析后判分",
}


def ref_bundle(s):
    reps = an.s1_reps_v2(s)[0]
    ids = reps[0][0].index
    preds = [r[0].loc[ids] for r in reps]
    gt = reps[0][1].loc[ids]
    m = np.mean([(p == gt).astype(float).values for p in preds], axis=0)
    pairs = list(itertools.permutations(preds, 2))
    noise_flip = np.mean([(a != b).mean() for a, b in pairs])
    noise_loss = np.mean([((a == gt) & (b != gt)).mean() for a, b in pairs])
    return ids, preds, gt, m, noise_flip, noise_loss


def eval_probe(p, s, ref):
    ids, preds, gt, m, nf, nl = ref
    pr = an.load(pred_path(f"BTR-MVP2-{p}-{s}"))[0].reindex(ids)
    c = (pr == gt).astype(float).values
    diff = c - m
    flip = np.mean([(pr != q).astype(float).values for q in preds], axis=0)
    loss = (1.0 - c) * m
    gain = c * (1.0 - m)
    return {"diff": diff, "flip": flip, "loss": loss, "gain": gain, "nf": nf, "nl": nl}


def sp(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def main():
    refs = {s: ref_bundle(s) for s in ("val", "test", "fresh")}
    rows = []
    fam_item_diffs = {f: {s: [] for s in ("val", "test", "fresh", "held")} for f in FAM_NAMES}

    for p in an.PROBES:
        fam = p[1]
        ev = {s: eval_probe(p, s, refs[s]) for s in ("val", "test", "fresh")}
        held_diff = np.concatenate([ev["test"]["diff"], ev["fresh"]["diff"]])
        held_flip = np.concatenate([ev["test"]["flip"], ev["fresh"]["flip"]])
        held_loss = np.concatenate([ev["test"]["loss"], ev["fresh"]["loss"]])
        held_gain = np.concatenate([ev["test"]["gain"], ev["fresh"]["gain"]])
        held_nf = (100 * ev["test"]["nf"] + 199 * ev["fresh"]["nf"]) / 299.0

        fam_item_diffs[fam]["val"].append(ev["val"]["diff"])
        fam_item_diffs[fam]["test"].append(ev["test"]["diff"])
        fam_item_diffs[fam]["fresh"].append(ev["fresh"]["diff"])
        fam_item_diffs[fam]["held"].append(held_diff)

        dv = ev["val"]["diff"].mean()
        se_v = ev["val"]["diff"].std(ddof=1) / np.sqrt(100)
        fex_v = ev["val"]["flip"].mean() - ev["val"]["nf"]
        dh = held_diff.mean()
        se_h = held_diff.std(ddof=1) / np.sqrt(299)
        rows.append({
            "probe": p, "fam": fam, "level": p[0],
            "d_val": dv, "t_val": dv / se_v if se_v > 0 else 0.0,
            "fex_val": fex_v, "slope_naive": dv / max(fex_v, 0.02),
            "d_test": ev["test"]["diff"].mean(),
            "d_fresh": ev["fresh"]["diff"].mean(),
            "d_held": dh, "se_held": se_h, "t_held": dh / se_h if se_h > 0 else 0.0,
            "fex_held": held_flip.mean() - held_nf,
            "gain_held": held_gain.mean(), "loss_held": held_loss.mean(),
        })

    df = pd.DataFrame(rows)
    lines = ["# Round 2 Full Held-out (299) & Direction-Family Ranking"]
    pd.set_option("display.width", 260)
    lines.append("\n## Per-probe (val=100, test=100, fresh=199, held=299)")
    lines.append(df[["probe", "fam", "d_val", "t_val", "fex_val", "d_test", "d_fresh", "d_held", "se_held",
                     "gain_held", "loss_held", "fex_held"]].round(3).to_string(index=False))

    # Family summary with cluster-by-item SE over 299 shared held-out items
    frows = []
    for f, name in FAM_NAMES.items():
        sub = df[df["fam"] == f]
        h_arr = np.mean(fam_item_diffs[f]["held"], axis=0)
        fr_arr = np.mean(fam_item_diffs[f]["fresh"], axis=0)
        se_h = h_arr.std(ddof=1) / np.sqrt(len(h_arr))
        se_fr = fr_arr.std(ddof=1) / np.sqrt(len(fr_arr))
        frows.append({
            "fam": name,
            "d_val": sub["d_val"].mean(),
            "t_val_mean": sub["t_val"].mean(),
            "d_test": sub["d_test"].mean(),
            "d_fresh": fr_arr.mean(), "se_fresh": se_fr,
            "d_held_299": h_arr.mean(), "se_held_299": se_h,
            "gain_held": sub["gain_held"].mean(), "loss_held": sub["loss_held"].mean(),
            "fex_held": sub["fex_held"].mean(),
        })
    fdf = pd.DataFrame(frows)
    lines.append("\n## Direction-family averages (3 probes per direction)")
    lines.append(fdf.round(3).to_string(index=False))

    lines.append("\n## Direction ranking agreement (4 families)")
    lines.append(f"Spearman(d_val, d_test)     = {sp(fdf['d_val'], fdf['d_test']):.2f}")
    lines.append(f"Spearman(d_val, d_fresh)    = {sp(fdf['d_val'], fdf['d_fresh']):.2f}")
    lines.append(f"Spearman(d_val, d_held_299) = {sp(fdf['d_val'], fdf['d_held_299']):.2f}")
    lines.append(f"Spearman(d_test, d_fresh)   = {sp(fdf['d_test'], fdf['d_fresh']):.2f}")

    lines.append("\n## Probe-level ranking: which val score predicts held-out (n=12 probes)?")
    for col in ("d_val", "t_val", "slope_naive"):
        top = df.loc[df[col].idxmax()]
        lines.append(
            f"  {col:11s}: Spearman with d_held_299 = {sp(df[col], df['d_held']):+.2f} | "
            f"argmax picks {top['probe']} (d_val={top['d_val']:+.3f}, d_held_299={top['d_held']:+.3f})"
        )
    # Also compare picking top family by mean d_val
    top_fam = fdf.loc[fdf["d_val"].idxmax()]
    lines.append(f"  family_mean: argmax picks {top_fam['fam']} (d_val={top_fam['d_val']:+.3f}, d_held_299={top_fam['d_held_299']:+.3f} ± {top_fam['se_held_299']:.3f})")

    txt = "\n".join(lines) + "\n"
    print(txt)
    (M / "v2_directions_output.txt").write_text(txt)
    df.to_csv(M / "v2_directions_probes.csv", index=False)
    fdf.to_csv(M / "v2_directions_families.csv", index=False)


if __name__ == "__main__":
    main()
