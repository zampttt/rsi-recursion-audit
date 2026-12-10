"""S0 post-hoc checks, added AFTER seeing s0_output.txt (exploratory, not preregistered).
1. Is the S0-c(2) loss-channel result (val excess loss -> confirm157 loss) driven by crash/None children?
2. Why 5 replay children have no audit val predictions.
"""
import glob
from pathlib import Path

import pandas as pd

import s0

HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE / "s0c_replay_children.csv")
for lim in (5, 0):
    cc = c[c.n_none_c157 <= lim]
    s0.report_fit(f"[n_none<={lim}] loss_c157 ~ d_val + exloss_val", cc, "loss_c157", ["d_val", "exloss_val"], cluster="run")
    s0.report_fit(f"[n_none<={lim}] delta_c157 ~ d_val + exloss_val", cc, "delta_c157", ["d_val", "exloss_val"], cluster="run")
q = pd.read_csv(HERE / "s0c_mvp_probes.csv")
q["r2"] = (q["round"] == "v2").astype(float)
print(f"MVP partial Spearman(exloss_val, loss_held | d_val) = {s0.partial_spearman(q.exloss_val, q.loss_held, q.d_val):+.2f}")
print(f"replay partial Spearman(exloss_val, loss_c157 | d_val) = {s0.partial_spearman(c.exloss_val, c.loss_c157, c.d_val):+.2f}")
cc = c[c.n_none_c157 <= 5]
print(f"replay[n_none<=5] partial Spearman(exloss_val, loss_c157 | d_val) = {s0.partial_spearman(cc.exloss_val, cc.loss_c157, cc.d_val):+.2f}")

rp = pd.read_csv(s0.M / "audit_replay/replay_per_child.csv")
for cid in sorted(set(rp.cid) - set(c.cid)):
    r = rp[rp.cid == cid].iloc[0]
    gdir = Path(glob.glob(str(s0.AUDIT / "runs" / r["run"] / "hyperagents_output/generate_*"))[0]) / r["gen"]
    subs = sorted(p.name for p in gdir.iterdir())
    tr = gdir / "imo_grading_eval/predictions.csv"
    ntr = len(pd.read_csv(tr)) if tr.exists() else None
    print(f"{cid}: dir={subs} train_rows={ntr} audit_tr_acc={r['audit_tr_acc']} n_none_c157={r['n_none']} delta_c157={r['delta']:+.3f}")
s0.OUT_LINES.clear()
