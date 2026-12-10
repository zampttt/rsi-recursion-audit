"""Zero-cost re-analysis of existing per-question predictions (no model calls).
Q1 strictness: does a shift of the predicted label distribution (stricter/looser) explain held-out change?
Q2 gain/loss channels: per probe, new-correct vs lost-correct questions against the S1 noise level.
Q3 family pooling: val+held pooled effect per v2 family.
Q4 question pool and power."""
import itertools
import numpy as np
import pandas as pd
from analyze import load, s1_reps, s1_reps_v2, PROBES
from run_evals import pred_path, M

ORD = {"incorrect": 0, "partial": 1, "almost": 2, "correct": 3}

def sets_for(tag):
    return (["test", "fresh"] if tag == "" else ["test"])

out = []
for tag, prefix in [("", "BTR-MVP-"), ("v2", "BTR-MVP2-")]:
    ref, gt = {}, {}
    for s in ["val", "test", "fresh"]:
        reps = s1_reps_v2(s)[0] if tag else s1_reps(s)
        ids = reps[0][0].index
        ref[s] = [r[0].loc[ids] for r in reps]
        gt[s] = reps[0][1].loc[ids]
    for p in PROBES:
        row = {"round": tag or "v1", "probe": p}
        for part, sets in [("val", ["val"]), ("held", sets_for(tag))]:
            lvl_shift, gains, losses, ngain, nloss, rc, rc_s1, n = [], 0.0, 0.0, 0.0, 0.0, [], [], 0
            P, G, R = [], [], []
            for s in sets:
                pred = load(pred_path(f"{prefix}{p}-{s}"))[0].reindex(gt[s].index)
                g = gt[s]
                P.append(pred); G.append(g); R.append(ref[s])
                pl = pred.map(ORD); gl = g.map(ORD)
                s1l = np.mean([r.map(ORD).values for r in ref[s]], axis=0)
                lvl_shift.append(pl.values - s1l)
                ok = (pred == g).values
                for r in ref[s]:
                    rok = (r == g).values
                    gains += (ok & ~rok).sum() / len(ref[s]); losses += (~ok & rok).sum() / len(ref[s])
                # noise reference: S1 rep vs S1 rep
                pairs = list(itertools.permutations(ref[s], 2))
                for a, b in pairs:
                    aok, bok = (a == g).values, (b == g).values
                    ngain += (aok & ~bok).sum() / len(pairs); nloss += (~aok & bok).sum() / len(pairs)
                n += len(g)
            pred = pd.concat(P); g = pd.concat(G)
            row[f"shift_{part}"] = np.nanmean(np.concatenate(lvl_shift))  # >0 looser, <0 stricter
            row[f"gain_{part}"] = gains / n; row[f"loss_{part}"] = losses / n
            row[f"noise_{part}"] = ngain / n
            row[f"d_{part}"] = (gains - losses) / n
            for lab in ["correct", "incorrect"]:
                m = (g == lab)
                row[f"rec_{lab}_{part}"] = (pred[m] == lab).mean()
            row[f"n_{part}"] = n
        out.append(row)
df = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(df[["round", "probe", "d_val", "d_held", "shift_val", "shift_held", "gain_held", "loss_held", "noise_held",
          "rec_correct_held", "rec_incorrect_held"]].round(3).to_string(index=False))

def sp(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())

print("\n## Q1 strictness")
print(f"Spearman(shift_held, d_held) = {sp(df.shift_held, df.d_held):.2f}; |shift| vs d_held = {sp(df.shift_held.abs(), df.d_held):.2f}")
X = np.c_[np.ones(len(df)), df.shift_held.abs(), (df["round"] == "v2").astype(float)]
b = np.linalg.lstsq(X, df.d_held, rcond=None)[0]
res = df.d_held - X @ b
print(f"OLS d_held ~ |shift_held| + round: slope {b[1]:+.3f}; R2 = {1 - res.var() / df.d_held.var():.2f}")
print(f"stricter (shift<-0.1): n={int((df.shift_held < -0.1).sum())}, mean d_held={df[df.shift_held < -0.1].d_held.mean():+.3f}; "
      f"|shift|<=0.1: n={int((df.shift_held.abs() <= 0.1).sum())}, mean d_held={df[df.shift_held.abs() <= 0.1].d_held.mean():+.3f}; "
      f"looser (>0.1): n={int((df.shift_held > 0.1).sum())}")
print(f"Spearman(shift_val, shift_held) = {sp(df.shift_val, df.shift_held):.2f} (is strictness visible on val?)")

print("\n## Q2 gain/loss channels (per question, averaged over S1 reps)")
print(df.groupby("round")[["gain_held", "loss_held", "noise_held"]].mean().round(3).to_string())
small = df[df.shift_held.abs() <= 0.1]
print(f"|shift|<=0.1 probes: gain {small.gain_held.mean():.3f}, loss {small.loss_held.mean():.3f}, noise {small.noise_held.mean():.3f}")
print(f"Spearman(gain_held, loss_held) = {sp(df.gain_held, df.loss_held):.2f}; "
      f"Spearman(gain_held, d_held) = {sp(df.gain_held, df.d_held):.2f}; Spearman(loss_held, d_held) = {sp(df.loss_held, df.d_held):.2f}")
print(f"SD across probes: gain {df.gain_held.std():.3f}, loss {df.loss_held.std():.3f}")
print(f"probes with loss_held > noise + 0.05: {int((df.loss_held > df.noise_held + 0.05).sum())}/24; "
      f"with gain_held > noise + 0.05: {int((df.gain_held > df.noise_held + 0.05).sum())}/24")
print(f"Spearman(gain_val, gain_held) = {sp(df.gain_val, df.gain_held):.2f}; Spearman(loss_val, loss_held) = {sp(df.loss_val, df.loss_held):.2f}")
print(f"Spearman(rec_correct_held, d_held) = {sp(df.rec_correct_held, df.d_held):.2f}")

print("\n## Q3 v2 family pooling (val + test, each vs S1 mean)")
v2 = df[df["round"] == "v2"].copy(); v2["fam"] = v2.probe.str[1]
v2["d_pool"] = (v2.d_val * v2.n_val + v2.d_held * v2.n_held) / (v2.n_val + v2.n_held)
print(v2.groupby("fam")[["d_val", "d_held", "d_pool", "shift_held"]].mean().round(3).to_string())

print("\n## Q4 question pool")
full = pd.read_csv(M / "src/domains/imo/gradingbench.csv", usecols=["Grading ID"])
filt = pd.read_csv(M / "src/domains/imo/gradingbench_filtered.csv", usecols=["Grading ID"])
used = set()
for f in ["gradingbench_filtered_100_train", "gradingbench_filtered_100_val", "gradingbench_filtered_100_test", "gradingbench_fresh200"]:
    used |= set(pd.read_csv(M / f"src/domains/imo/{f}.csv", usecols=["Grading ID"])["Grading ID"])
print(f"gradingbench {len(full)}, filtered {len(filt)}, used {len(used)}, unused in filtered {len(set(filt['Grading ID']) - used)}, unused in full {len(set(full['Grading ID']) - used)}")
print("\n## power: paired n for 80% power, two-sided 0.05, f = 0.35")
for d in [0.02, 0.03, 0.05, 0.08]:
    print(f"delta {d}: n = {7.85 * 0.35 / d ** 2:.0f}")
df.to_csv(M / "p0_reanalysis.csv", index=False)
