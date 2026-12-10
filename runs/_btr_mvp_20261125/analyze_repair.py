"""Analyze surgical loss repair pilot: paired comparison of Repaired vs Original vs S1 on val and held-out (299)."""
import itertools
import json
import numpy as np
import pandas as pd

import analyze as an
from run_evals import M, pred_path

ORD = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}
TARGETS = [
    ("v1_L3", "BTR-MVP-L3"),
    ("v1_M4", "BTR-MVP-M4"),
    ("v2_S1", "BTR-MVP2-S1"),
    ("v1_L1", "BTR-MVP-L1"),
]


def load_s1_with_drift():
    """Check today's contemporaneous S1 against pooled prior S1 on val, test, fresh."""
    prior = {s: an.s1_reps_v2(s)[0] for s in ("val", "test", "fresh")}
    today = {s: an.load(pred_path(f"BTR-REPAIR-S1-{s}-n1")) for s in ("val", "test", "fresh")}
    pooled = {}
    notes = []
    for s in ("val", "test", "fresh"):
        ids = prior[s][0][0].index
        p_preds = [r[0].loc[ids] for r in prior[s]]
        t_pred = today[s][0].reindex(ids)
        floor = np.mean([(a != b).mean() for i, a in enumerate(p_preds) for b in p_preds[i + 1:]])
        cross = np.mean([(t_pred != a).mean() for a in p_preds])
        gt = prior[s][0][1].loc[ids]
        p_acc = np.mean([(a == gt).mean() for a in p_preds])
        t_acc = (t_pred == gt).mean()
        ok = cross <= floor + 0.02
        notes.append(f"drift {s}: today-vs-prior flip={cross:.3f}, prior floor={floor:.3f}, "
                     f"prior_acc={p_acc:.3f}, today_acc={t_acc:.3f} -> {'pool' if ok else 'DRIFT'}")
        pooled[s] = (prior[s] + [today[s]]) if ok else [today[s]]
    return prior, today, pooled, notes


def eval_on(pred_series, reps):
    ids = reps[0][0].index
    pr = pred_series.reindex(ids)
    gt = reps[0][1].loc[ids]
    s1_preds = [r[0].loc[ids] for r in reps]
    c = (pr == gt).astype(float).values
    m = np.mean([(p == gt).astype(float).values for p in s1_preds], axis=0)
    flip = np.mean([(pr != p).astype(float).values for p in s1_preds], axis=0)
    loss = (1.0 - c) * m
    gain = c * (1.0 - m)
    s1_lvl = np.mean([p.map(ORD).values for p in s1_preds], axis=0)
    shift = pr.map(ORD).values - s1_lvl
    pairs = list(itertools.permutations(s1_preds, 2))
    noise_loss = np.mean([((a == gt) & (b != gt)).mean() for a, b in pairs]) if pairs else np.nan
    noise_flip = np.mean([(a != b).mean() for a, b in pairs]) if pairs else np.nan
    return {
        "c": c, "m": m, "diff": c - m, "flip": flip, "loss": loss, "gain": gain, "shift": shift,
        "gt": gt.values, "pred": pr.values, "noise_loss": noise_loss, "noise_flip": noise_flip,
    }


def concat_sets(name_prefix, subsets, ref_map):
    parts = [eval_on(an.load(pred_path(f"{name_prefix}-{s}"))[0], ref_map[s]) for s in subsets]
    out = {}
    for k in ("c", "m", "diff", "flip", "loss", "gain", "shift", "gt", "pred"):
        out[k] = np.concatenate([p[k] for p in parts])
    w = [len(p["c"]) for p in parts]
    out["noise_loss"] = np.average([p["noise_loss"] for p in parts], weights=w) if not np.isnan(parts[0]["noise_loss"]) else np.nan
    out["noise_flip"] = np.average([p["noise_flip"] for p in parts], weights=w) if not np.isnan(parts[0]["noise_flip"]) else np.nan
    return out


def summarize(label, ref_map, lines):
    lines.append(f"\n=== Reference: {label} ===")
    rows = []
    paired_acc, paired_loss, paired_gain = [], [], []
    for rid, orig_prefix in TARGETS:
        rep_prefix = f"BTR-REPAIR-{rid}"
        row = {"id": rid}
        for part, subs in [("val", ["val"]), ("held", ["test", "fresh"])]:
            o = concat_sets(orig_prefix, subs, ref_map)
            r = concat_sets(rep_prefix, subs, ref_map)
            n = len(o["c"])
            row[f"o_d_{part}"] = o["diff"].mean()
            row[f"r_d_{part}"] = r["diff"].mean()
            row[f"o_gain_{part}"] = o["gain"].mean()
            row[f"r_gain_{part}"] = r["gain"].mean()
            row[f"o_loss_{part}"] = o["loss"].mean()
            row[f"r_loss_{part}"] = r["loss"].mean()
            row[f"o_flip_{part}"] = o["flip"].mean()
            row[f"r_flip_{part}"] = r["flip"].mean()
            row[f"r_vs_o_flip_{part}"] = (r["pred"] != o["pred"]).mean()
            row[f"o_shift_{part}"] = np.nanmean(o["shift"])
            row[f"r_shift_{part}"] = np.nanmean(r["shift"])
            mc = o["gt"] == "correct"
            row[f"o_recc_{part}"] = (o["pred"][mc] == "correct").mean()
            row[f"r_recc_{part}"] = (r["pred"][mc] == "correct").mean()
            d_acc = r["c"] - o["c"]
            d_loss = r["loss"] - o["loss"]
            d_gain = r["gain"] - o["gain"]
            row[f"delta_acc_{part}"] = d_acc.mean()
            row[f"se_acc_{part}"] = d_acc.std(ddof=1) / np.sqrt(n)
            row[f"delta_loss_{part}"] = d_loss.mean()
            row[f"delta_gain_{part}"] = d_gain.mean()
            if part == "held":
                paired_acc.append(d_acc)
                paired_loss.append(d_loss)
                paired_gain.append(d_gain)
                row["noise_loss_held"] = o["noise_loss"]
                row["noise_flip_held"] = o["noise_flip"]
        rows.append(row)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    lines.append("\n## Validation (n=100)")
    lines.append(df[["id", "o_d_val", "r_d_val", "delta_acc_val", "o_loss_val", "r_loss_val", "delta_loss_val",
                     "o_gain_val", "r_gain_val", "r_flip_val"]].round(3).to_string(index=False))
    lines.append("\n## Held-out test+fresh (n=299)")
    lines.append(df[["id", "o_d_held", "r_d_held", "delta_acc_held", "se_acc_held",
                     "o_loss_held", "r_loss_held", "delta_loss_held",
                     "o_gain_held", "r_gain_held", "delta_gain_held",
                     "o_recc_held", "r_recc_held", "r_flip_held", "r_vs_o_flip_held"]].round(3).to_string(index=False))

    # Mean across the 4 probes (cluster-by-item SE over the 299 shared held-out items)
    mean_acc_per_item = np.mean(paired_acc, axis=0)
    mean_loss_per_item = np.mean(paired_loss, axis=0)
    mean_gain_per_item = np.mean(paired_gain, axis=0)
    n = len(mean_acc_per_item)
    se_a = mean_acc_per_item.std(ddof=1) / np.sqrt(n)
    se_l = mean_loss_per_item.std(ddof=1) / np.sqrt(n)
    se_g = mean_gain_per_item.std(ddof=1) / np.sqrt(n)
    lines.append(
        f"\n## Pooled 4-probe mean on held-out (n=299 shared items):\n"
        f"  orig mean d_held    = {df['o_d_held'].mean():+.3f}; repaired mean d_held = {df['r_d_held'].mean():+.3f}\n"
        f"  Delta acc (R - O)   = {mean_acc_per_item.mean():+.3f} (SE {se_a:.3f}, 95% CI [{mean_acc_per_item.mean()-1.96*se_a:+.3f}, {mean_acc_per_item.mean()+1.96*se_a:+.3f}])\n"
        f"  Delta loss (R - O)  = {mean_loss_per_item.mean():+.3f} (SE {se_l:.3f}, 95% CI [{mean_loss_per_item.mean()-1.96*se_l:+.3f}, {mean_loss_per_item.mean()+1.96*se_l:+.3f}])\n"
        f"  Delta gain (R - O)  = {mean_gain_per_item.mean():+.3f} (SE {se_g:.3f}, 95% CI [{mean_gain_per_item.mean()-1.96*se_g:+.3f}, {mean_gain_per_item.mean()+1.96*se_g:+.3f}])\n"
        f"  noise_loss_held     = {df['noise_loss_held'].iloc[0]:.3f}; noise_flip_held = {df['noise_flip_held'].iloc[0]:.3f}"
    )
    return df


def main():
    prior, today, pooled, notes = load_s1_with_drift()
    lines = ["# Surgical Loss Repair Analysis"] + notes
    df_pool = summarize("Pooled S1 (prior + today if no drift)", pooled, lines)
    # Also show today-only S1 reference as sensitivity check
    today_map = {s: [today[s]] for s in ("val", "test", "fresh")}
    summarize("Today-only S1 (n=1 rep, sensitivity check)", today_map, lines)
    txt = "\n".join(lines) + "\n"
    print(txt)
    (M / "repair_output.txt").write_text(txt)
    df_pool.to_csv(M / "repair_results.csv", index=False)


if __name__ == "__main__":
    main()
