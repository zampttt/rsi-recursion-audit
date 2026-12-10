#!/usr/bin/env python3
"""Error-book repair confirmatory experiment (plan: docs/RSI错题本修补_确认实验方案.md).

Arms per candidate: O = original first-generation candidate, R = error-book repair (val-B regressions shown),
G = blank repair (identical prompt, examples withheld). O/R/G are evaluated once on meas100 (primary) and val100
(verification + secondary). Usage: python repair_confirm.py rc_smoke | rc_main | analyze
"""
import concurrent.futures as cf
import fcntl
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "meta_rsi_exp"))
sys.path.insert(0, str(ROOT))
import meta_rsi_main as mm  # noqa: E402
import paper_review_main as pm  # noqa: E402
import paper_review_stage0 as s0  # noqa: E402

SAMPLE_SEED = 20261208
N_MAIN, N_SMOKE = 40, 2
GAIN_EX_MIN, LOSS_EX_MIN = 0.04, 0.03
RUN_RE = re.compile(r"^MRSI-(MAIN|P2B|MSMK)-([AR]\d+)-g1-p(\d+)-valB$")
PHASE_DIR = {"MAIN": "main", "P2B": "p2b", "MSMK": "mainsmoke"}
PFX = "RC"
ARMS = ("O", "R", "G")
KEYS = ("meas", "valA")
NO_EX = "(Examples are not shown. Use the summary statistics above.)"
REG_HDR = "## Validation REGRESSION cases (parent right, candidate wrong)"
IMP_HDR = "## Validation IMPROVEMENT cases (parent wrong, candidate right — preserve these wins!)"
REPLY_HDR = "Reply with exactly:"
S0N = dict(mm.S0_NODE)
LOCK = threading.RLock()


def log(msg):
    pm.log(msg)


# ---------------------------------------------------------------- adaptive eval concurrency
EVAL_HI, EVAL_LO = 6, 4
_lim = {"limit": EVAL_HI, "active": 0}
_cond = threading.Condition()


def downgrade(why):
    with _cond:
        if _lim["limit"] > EVAL_LO:
            _lim["limit"] = EVAL_LO
            log(f"eval concurrency {EVAL_HI} -> {EVAL_LO}: {why}")


def limited_run_job(job, *a, **kw):
    with _cond:
        while _lim["active"] >= _lim["limit"]:
            _cond.wait()
        _lim["active"] += 1
    try:
        return _orig_run_job(job, *a, **kw)
    finally:
        with _cond:
            _lim["active"] -= 1
            _cond.notify_all()


def limited_quarantine(name, why):
    downgrade(f"quarantine {name}")
    return _orig_quarantine(name, why)


def watch_throttle():
    """Downgrade once upstream starts throttling (429 retries or infra failures in the proxy meter)."""
    off = mm.METER.stat().st_size
    while _lim["limit"] > EVAL_LO:
        time.sleep(120)
        with open(mm.METER, "rb") as fh:
            fh.seek(off)
            chunk = fh.read()
        off += len(chunk)
        lines = [ln for ln in chunk.splitlines() if ln.strip()]
        retried = sum(b'"retry_errors": []' not in ln for ln in lines)
        failed = sum(b'"infra_failure": true' in ln for ln in lines)
        if failed or retried >= 3:
            downgrade(f"{retried} retried / {failed} failed proxy requests in the last 2 minutes")


_orig_run_job, _orig_quarantine = mm._run_job, mm.quarantine
mm._run_job, mm.quarantine = limited_run_job, limited_quarantine


# ---------------------------------------------------------------- candidate pool + sampling
def build_pool():
    rows = []
    for d in sorted((s0.M / "evals").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or mm.preds(d.name) is None:
            continue
        ph, who, k = m.groups()
        cdir = mm.HERE / PHASE_DIR[ph] / "traj" / who / "g1" / f"p{k}"
        meta = json.loads((cdir / "meta.json").read_text())
        if meta.get("failed"):
            continue
        st = mm.ledger(S0N["valB_runs"], d.name, "valB")
        rows.append({"cid": f"{ph}-{who}-p{k}", "valB_run": d.name, "hash": meta["hash"],
                     "code_path": meta["code_path"], "diff": meta["diff"], "summary": meta.get("summary", ""),
                     "acc_valB": st["cand_acc"], "gain_ex": st["gain_val"] - st["noise_loss"],
                     "loss_ex": st["loss_val"] - st["noise_loss"], "n_none": st["n_none"]})
    df = pd.DataFrame(rows)
    df["eligible"] = (df.gain_ex >= GAIN_EX_MIN) & (df.loss_ex >= LOSS_EX_MIN) & (df.n_none == 0)
    df["dup"] = df.duplicated("hash", keep="first")
    return df


def selection():
    f = HERE / "selection.json"
    if f.exists():
        return json.loads(f.read_text())
    df = build_pool()
    df.to_csv(HERE / "pool.csv", index=False)
    el = df[df.eligible & ~df.dup].sort_values("cid").reset_index(drop=True)
    rng = np.random.default_rng(SAMPLE_SEED)
    order = rng.permutation(len(el))
    main = el.iloc[order[:N_MAIN]].to_dict("records")
    smoke = el.iloc[order[N_MAIN:N_MAIN + N_SMOKE]].to_dict("records")
    sel = {"seed": SAMPLE_SEED, "n_pool": len(df), "n_eligible": int(df.eligible.sum()),
           "n_eligible_unique": len(el), "main": main, "smoke": smoke}
    f.write_text(json.dumps(sel, indent=1))
    log(f"selection: pool {len(df)}, eligible {sel['n_eligible']}, unique {len(el)}; main {len(main)}, smoke {len(smoke)}")
    return sel


# ---------------------------------------------------------------- per candidate
def blank_prompt(prompt):
    i, j = prompt.index(REG_HDR), prompt.index(REPLY_HDR, prompt.index(IMP_HDR))
    return prompt[:i] + f"{REG_HDR}\n{NO_EX}\n\n{IMP_HDR}\n{NO_EX}\n\n" + prompt[j:]


def run_name(cid, arm, key):
    return f"{PFX}-{cid}-{arm}-{key}"


def do_candidate(c, outd):
    cid = c["cid"]
    d = outd / "cand" / cid
    cand = {"valA_run": c["valB_run"], "code_path": c["code_path"]}
    r_prompt, _ = mm.repair_prompt(S0N, cand, "valB", mm.sseed("rc", cid))
    g_prompt = blank_prompt(r_prompt)
    src = Path(c["code_path"]).read_text()
    arms = {"O": {"diff": c["diff"], "hash": c["hash"]}}
    for arm, prompt in (("R", r_prompt), ("G", g_prompt)):
        meta = mm.gen_code(d / arm, f"{PFX}-{cid}-{arm}", prompt, src, cid, 1, f"repair_{arm}")
        arms[arm] = meta
    jobs = [mm.job(run_name(cid, a, k), k, arms[a]["diff"]) for a in ARMS for k in KEYS if not arms[a].get("failed")]
    mm.evaluate(jobs, cid, 1, "rc_eval")
    rec = {"cid": cid, "gen_failed": {a: bool(arms[a].get("failed")) for a in ("R", "G")},
           "attempts": {a: arms[a].get("attempts") for a in ("R", "G")},
           "hash": {a: arms[a].get("hash") for a in ARMS},
           "identical_to_O": {a: bool(arms[a].get("identical_to_parent")) for a in ("R", "G")},
           "summary": {a: arms[a].get("summary") for a in ("R", "G")}}
    log(f"  {cid}: done (gen_failed={rec['gen_failed']})")
    return rec


def run(phase):
    sel = selection()
    cands = sel["smoke" if phase == "rc_smoke" else "main"]
    outd = HERE / phase
    outd.mkdir(parents=True, exist_ok=True)
    lock = open(outd / ".driver.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another driver holds {outd / '.driver.lock'}")
    mm.CFG = {"budget_pct": 90}
    mm.OUTD, mm.PFX = outd, PFX
    mm.BASE_SRC = (pm.COPY_ROOT / "task_agent.py").read_text()
    mm.EVAL_POOL = cf.ThreadPoolExecutor(EVAL_HI)
    mm.SM_SEM = threading.Semaphore(2)
    threading.Thread(target=watch_throttle, daemon=True).start()
    log(f"{phase}: {len(cands)} candidates; splits {mm.ensure_splits()}")
    recs, errs = [], []
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(do_candidate, c, outd): c["cid"] for c in cands}
        for f in cf.as_completed(futs):
            try:
                recs.append(f.result())
            except Exception:
                errs.append((futs[f], traceback.format_exc()))
                log(f"  {futs[f]} ERROR {errs[-1][1][-300:]}")
            with LOCK:
                (outd / "records.json").write_text(json.dumps(sorted(recs, key=lambda r: r["cid"]), indent=1))
                pd.DataFrame(mm.ACCOUNT).to_csv(outd / "accounting.csv", index=False)
    if errs:
        log(f"FINISHED WITH ERRORS: {[e[0] for e in errs]}")
        sys.exit(1)
    log("ALL DONE")


# ---------------------------------------------------------------- analysis
S0_RUNS = {"meas": mm.S0_NODE["meas_runs"], "valA": mm.S0_NODE["valA_runs"]}


def signflip_p(d, B=100_000, seed=SAMPLE_SEED):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    s = rng.choice((-1.0, 1.0), size=(B, len(d)))
    perm = (s * np.abs(d)).mean(axis=1)
    return float((1 + np.sum(perm >= d.mean() - 1e-12)) / (B + 1))


def boot_ci(d, B=10_000, seed=SAMPLE_SEED):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed + 1)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def summarize(d, name):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    try:
        w = float(wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        w = float("nan")
    return {"name": name, "n": len(d), "mean": float(d.mean()), "ci95": boot_ci(d), "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()), "losses": int((d < 0).sum()), "p_signflip": signflip_p(d), "p_wilcoxon": w}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run_max
    return adj


def analyze(phase="rc_main"):
    sel = selection()
    cands = sel["smoke" if phase == "rc_smoke" else "main"]
    outd = HERE / phase
    rows = []
    for c in cands:
        cid = c["cid"]
        r = {"cid": cid, "valB_gain_ex": c["gain_ex"], "valB_loss_ex": c["loss_ex"]}
        st = {}
        for a in ARMS:
            for k in KEYS:
                s = mm.ledger(S0_RUNS[k], run_name(cid, a, k), k)
                st[a, k] = s
                r.update({f"{a}_{k}_acc": s["cand_acc"], f"{a}_{k}_loss": s["loss_val"], f"{a}_{k}_gain": s["gain_val"],
                          f"{a}_{k}_flip": s["flip"], f"{a}_{k}_none": s["n_none"], f"{a}_{k}_ok": s["ok"]})
        pv, why = pm.pass_verify_v2(st["O", "valA"], st["O", "valA"], st["R", "valA"], st["R", "valA"])
        r.update(verify=why, verify_pass=pv)
        for k in KEYS:
            r[f"E_{k}_acc"] = r[f"R_{k}_acc"] if pv else r[f"O_{k}_acc"]
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("cid")
    df.to_csv(outd / "per_candidate.csv", index=False)
    res = {"n": len(df), "primary": {}, "secondary": {}, "valA_direction": {}}
    h = [summarize(df.R_meas_acc - df.O_meas_acc, "H1 acc(R)-acc(O) meas"),
         summarize(df.O_meas_loss - df.R_meas_loss, "H2 loss(O)-loss(R) meas"),
         summarize(df.R_meas_acc - df.G_meas_acc, "H3 acc(R)-acc(G) meas")]
    for x, p in zip(h, holm([x["p_signflip"] for x in h])):
        x["p_holm"] = p
        x["pass"] = p < 0.05
        res["primary"][x["name"][:2]] = x
    sec = res["secondary"]
    sec["E-O meas"] = summarize(df.E_meas_acc - df.O_meas_acc, "E-O meas")
    sec["G-O meas"] = summarize(df.G_meas_acc - df.O_meas_acc, "G-O meas")
    sec["G loss O-G meas"] = summarize(df.O_meas_loss - df.G_meas_loss, "loss(O)-loss(G) meas")
    vp = df[df.verify_pass]
    vf = df[~df.verify_pass]
    sec["verify"] = {"n_pass": len(vp), "n_reject": len(vf),
                     "R-O meas | pass": float((vp.R_meas_acc - vp.O_meas_acc).mean()) if len(vp) else None,
                     "R-O meas | reject": float((vf.R_meas_acc - vf.O_meas_acc).mean()) if len(vf) else None,
                     "reasons": df.verify.value_counts().to_dict()}
    sec["gain_retention R/O meas"] = float(df.R_meas_gain.sum() / df.O_meas_gain.sum())
    sec["gain_retention G/O meas"] = float(df.G_meas_gain.sum() / df.O_meas_gain.sum())
    sec["flip vs S0 meas"] = {a: float(df[f"{a}_meas_flip"].mean()) for a in ARMS}
    med = df.valB_loss_ex.median()
    hi, lo = df[df.valB_loss_ex > med], df[df.valB_loss_ex <= med]
    sec["R-O by valB loss_ex"] = {"median": float(med), "high_n": len(hi), "high": float((hi.R_meas_acc - hi.O_meas_acc).mean()),
                                  "low_n": len(lo), "low": float((lo.R_meas_acc - lo.O_meas_acc).mean())}
    sec["mean acc meas"] = {a: float(df[f"{a}_meas_acc"].mean()) for a in ARMS + ("E",)}
    sec["mean loss meas"] = {a: float(df[f"{a}_meas_loss"].mean()) for a in ARMS}
    sec["mean gain meas"] = {a: float(df[f"{a}_meas_gain"].mean()) for a in ARMS}
    sec["invalid outputs meas (total)"] = {a: int(df[f"{a}_meas_none"].sum()) for a in ARMS}
    sec["S0 meas acc"] = mm.node_acc(S0_RUNS["meas"], "meas")
    va = res["valA_direction"]
    va["H1"] = summarize(df.R_valA_acc - df.O_valA_acc, "acc(R)-acc(O) val100")
    va["H2"] = summarize(df.O_valA_loss - df.R_valA_loss, "loss(O)-loss(R) val100")
    va["H3"] = summarize(df.R_valA_acc - df.G_valA_acc, "acc(R)-acc(G) val100")
    va["mean acc val100"] = {a: float(df[f"{a}_valA_acc"].mean()) for a in ARMS}
    (outd / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ph = sys.argv[1]
    if ph == "analyze":
        analyze(sys.argv[2] if len(sys.argv) > 2 else "rc_main")
    elif ph == "select":
        print(json.dumps({k: v for k, v in selection().items() if k not in ("main", "smoke")}))
    else:
        run(ph)
