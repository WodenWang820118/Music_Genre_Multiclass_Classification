"""Round 5 diagnostics, post-hoc robustness checks F1-F4 (docs/preregistration_round5_diag.md, amendment 2; added
after the independent review). Descriptive only; A1-A5 in outputs/round5_diag_results.json are not rewritten.

Readouts (all scored on held-out rows of a target-internal CV; reference = all train OOF rows):
  R0, R1, R2, R2raw  as round5_diag.py
  R1T   T * (R0's logits) + intercept shift, T > 0 and the shift fitted on the fold's target training rows
  R0s   readout fitted on 360 train rows (default_rng(1000 + 5 * repeat + fold)), + the target intercept shift
Settings:
  S0  A1's setting (guard: reproduces the recorded per-repeat correct counts); F3 = R2 - R1T, F4 = R2 - R0s
  F1  whole groups held out, groups = A3's audio clusters merged over lyric near-duplicates (Jaccard >= 0.5)
  F2  valid/test z from repeat 0's 5 fold models only (the same number of models as the train OOF average)
"holds" = the row-bootstrap CI, widened by 1.28 around the point estimate, has a lower end > 0.

CPU only. Run from the repo root:
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5_diag_followup.py selftest
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5_diag_followup.py run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold

import round5_diag as D  # imports round5, which hides CUDA before torch is imported

R, T, E = D.R, D.T, D.E
log, require, to_json, table, sha256 = D.log, D.require, D.to_json, D.table, D.sha256

SCRIPT = Path(__file__).resolve()
OUT = D.OUT
RESULTS, SUMMARY, LOGFILE = (OUT / "round5_diag_followup.json", OUT / "round5_diag_followup_summary.md",
                             OUT / "round5_diag_followup_log.txt")
DIAG_RESULTS = OUT / "round5_diag_results.json"
READOUTS = ("R0", "R1", "R1T", "R0s", "R2", "R2raw")
MEMBER_FILES = ["text_lr", "xgb_audio", "mlp_r3_qemb", "xgb_stack_r3_qemb", "tabm", "tabpfn", "r4_moe"]
JACCARD, CI_WIDEN, SMALL_N, SMALL_SEED = 0.5, 1.28, 360, 1000
PAIRS = {"delta_map_R2_minus_R1": ("R2", "R1"), "R2_minus_R1T": ("R2", "R1T"), "R2_minus_R0s": ("R2", "R0s"),
         "delta_prior_R1_minus_R0": ("R1", "R0"), "R1T_minus_R1": ("R1T", "R1"), "R0s_minus_R0": ("R0s", "R0")}
SPLITS = D.SPLITS
T0 = time.time()


# ============================================================================= statistics
def temp_fit(logits: np.ndarray, y: np.ndarray, n_cls: int) -> tuple[float, np.ndarray]:
    """T > 0 and an intercept shift b minimising the mean NLL of softmax(T * logits + b) (unpenalised, L-BFGS from
    T = 1, b = 0; T = exp(theta))."""
    y = np.asarray(y, int)
    require(np.array_equal(np.unique(y), np.arange(n_cls)), "temperature fit: a class is missing from the rows")
    onehot, rows = np.eye(n_cls)[y], np.arange(len(y))

    def nll(v):
        t = np.exp(v[0])
        z = t * logits + v[1:]
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        g = np.exp(z - lse[:, None]) - onehot
        return float(-(z[rows, y] - lse).mean()), np.r_[t * (g * logits).sum(1).mean(), g.mean(0)]

    res = minimize(nll, np.zeros(n_cls + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-10, "ftol": 1e-15})
    grad = float(np.abs(nll(res.x)[1]).max())
    require(grad < 1e-5, f"temperature fit did not converge (max |gradient| {grad:.3g})")
    return float(np.exp(res.x[0])), res.x[1:]


def small_rows(y_ref: np.ndarray, n_cls: int, seed: int) -> tuple[np.ndarray, int]:
    """SMALL_N train rows without replacement; if a genre is missing, add 100 to the seed and redraw."""
    redraws = 0
    while True:
        sub = np.random.default_rng(seed + 100 * redraws).choice(len(y_ref), SMALL_N, replace=False)
        if len(np.unique(y_ref[sub])) == n_cls:
            return sub, redraws
        redraws += 1


def cv_predictions(L_ref, y_ref, L_tgt, y_tgt, n_cls: int, reps) -> tuple[dict, dict]:
    n = len(y_tgt)
    m0 = D.fit_readout(L_ref, y_ref, n_cls)
    lg0, pred0 = m0.decision_function(L_tgt), m0.predict_proba(L_tgt).argmax(1)
    pred = {k: np.full((len(reps), n), -1) for k in READOUTS}
    temps, redraws = [], 0
    for r, folds in enumerate(reps):
        for f, (tr, te) in enumerate(folds):
            pred["R0"][r, te] = pred0[te]
            pred["R1"][r, te] = (lg0[te] + D.intercept_fit(lg0[tr], y_tgt[tr], n_cls)).argmax(1)
            t, b = temp_fit(lg0[tr], y_tgt[tr], n_cls)
            temps.append(t)
            pred["R1T"][r, te] = (t * lg0[te] + b).argmax(1)
            sub, rd = small_rows(y_ref, n_cls, SMALL_SEED + 5 * r + f)
            redraws += rd
            lgs = D.fit_readout(L_ref[sub], y_ref[sub], n_cls).decision_function(L_tgt)
            pred["R0s"][r, te] = (lgs[te] + D.intercept_fit(lgs[tr], y_tgt[tr], n_cls)).argmax(1)
            m2 = D.fit_readout(L_tgt[tr], y_tgt[tr], n_cls)
            lg2 = m2.decision_function(L_tgt)
            pred["R2raw"][r, te] = m2.predict_proba(L_tgt[te]).argmax(1)
            pred["R2"][r, te] = (lg2[te] + D.intercept_fit(lg2[tr], y_tgt[tr], n_cls)).argmax(1)
    for k in READOUTS:
        require((pred[k] >= 0).all(), f"{k}: a target row got no held-out prediction in some repeat")
    return pred, {"temperature_mean": float(np.mean(temps)), "temperature_min": float(np.min(temps)),
                  "temperature_max": float(np.max(temps)), "small_readout_redraws": int(redraws)}


def widened(d: dict) -> list[float]:
    return [d["diff"] - CI_WIDEN * (d["diff"] - d["ci95"][0]), d["diff"] + CI_WIDEN * (d["ci95"][1] - d["diff"])]


def summarise(pred: dict, y: np.ndarray, n_boot: int = D.N_BOOT) -> dict:
    y = np.asarray(y, int)
    ok = {k: p == y[None, :] for k, p in pred.items()}
    score = {k: v.mean(0) for k, v in ok.items()}
    idx = D.boot_idx(len(y), n_boot)
    out = {"n": int(len(y)), "accuracy": {k: float(v.mean()) for k, v in score.items()},
           "per_repeat_correct": {k: [int(c) for c in v.sum(1)] for k, v in ok.items()}}
    for name, (a, b) in PAIRS.items():
        d = score[a] - score[b]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        row = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}
        row["ci95_widened"] = widened(row)
        row["holds"] = bool(row["ci95_widened"][0] > 0)
        out[name] = row
    return out


def jaccard_pairs(tags: list[str]) -> np.ndarray:
    """(i, j) with i < j whose tag sets (train.split_tags) have Jaccard >= JACCARD; songs without tags pair with none."""
    sets = [set(T.split_tags(s)) for s in tags]
    vocab = {w: i for i, w in enumerate(sorted(set().union(*sets)))}
    M = np.zeros((len(sets), len(vocab)), np.float32)
    for i, s in enumerate(sets):
        M[i, [vocab[w] for w in s]] = 1
    inter = M @ M.T
    size = M.sum(1)
    union = size[:, None] + size[None, :] - inter
    jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    i, j = np.nonzero(np.triu(jac >= JACCARD, 1))
    return np.column_stack([i, j])


def merge_groups(groups: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Union of the audio clusters connected by a lyric near-duplicate pair (union-find on cluster ids)."""
    parent = {int(g): int(g) for g in np.unique(groups)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in pairs:
        a, b = find(int(groups[i])), find(int(groups[j]))
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.array([find(int(g)) for g in groups])


def merged_splits(X: np.ndarray, tags: list[str], y: np.ndarray, n_cls: int):
    """F1 folds: A3's audio clusters merged over lyric near-duplicates, then StratifiedGroupKFold per repeat."""
    pairs = jaccard_pairs(tags)
    reps, info = [], []
    for r, g in enumerate(D.group_ids(X)):
        m = merge_groups(g, pairs)
        require(all(m[i] == m[j] for i, j in pairs), "a lyric near-duplicate pair is split between groups")
        sizes = np.bincount(np.unique(m, return_inverse=True)[1])
        info.append({"repeat": r, "n_groups": int(len(sizes)), "largest_group": int(sizes.max())})
        if len(sizes) < D.GROUP_SPLITS:
            return None, f"repeat {r}: only {len(sizes)} groups after merging", info, pairs
        folds = list(StratifiedGroupKFold(n_splits=D.GROUP_SPLITS, shuffle=True, random_state=r)
                     .split(np.zeros(len(y)), y, m))
        held = np.sort(np.concatenate([te for _, te in folds]))
        require(np.array_equal(held, np.arange(len(y))), "merged folds do not hold out every row once")
        for tr, te in folds:
            require(len(np.intersect1d(m[tr], m[te])) == 0, "a merged group is split between training and held-out")
            if len(np.unique(y[tr])) < n_cls:
                return None, f"repeat {r}: a training fold lacks a genre", info, pairs
        info[-1]["heldout_fold_sizes"] = [int(len(te)) for _, te in folds]
        reps.append(folds)
    return reps, None, info, pairs


# ============================================================================= run (real data)
def stage_run() -> None:
    for p in (RESULTS, SUMMARY):
        if p.exists():
            raise SystemExit(f"{p.name} exists: not overwriting")
    log.open(LOGFILE)
    try:
        ident = {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT), "prereg": R.rel(D.PREREG),
                 "prereg_sha256": sha256(D.PREREG), "round5_diag_sha256": sha256(D.SCRIPT)}
        log(f"=== round 5 diagnostics follow-up (post hoc, amendment 2), started {R.now()}; {ident}")
        rec = json.loads(DIAG_RESULTS.read_text(encoding="utf-8"))
        src = R.RealSource()
        with R.label_firewall((R.LABEL_FILE["test"],)):
            b = src.b_inputs()
        R.check_b(b)
        classes, n_cls = b["classes"], len(b["classes"])
        y = {"train": np.asarray(b["y_train"], int), "valid": np.asarray(b["y_valid"], int)}
        L = {"train": T.stack_features(b["oof"]), "valid": T.stack_features(b["valid"]),
             "test": T.stack_features(b["test"])}
        # per-repeat member files (names and order checked against the 5-repeat averages of b_inputs)
        per = {m: [dict(np.load(R.CACHE / f"train_{m}_r{r}.npz")) for r in range(E.N_REPEATS)] for m in MEMBER_FILES}
        for k, key in (("oof", "oof"), ("valid", "valid"), ("test", "test")):
            for i, m in enumerate(MEMBER_FILES):
                require(np.array_equal(np.mean([per[m][r][key] for r in range(E.N_REPEATS)], 0), b[k][i]),
                        f"{m}: the cache files do not average to b_inputs' {k} probabilities")
        L_r0 = {s: T.stack_features([per[m][0][s] for m in MEMBER_FILES]) for s in SPLITS}
        z = np.load(R.AE_INPUTS, allow_pickle=False)
        X, tags = {}, {}
        for s in SPLITS:
            require(np.array_equal(z[f"trackID_{s}"], b[f"trackID_{s}"]), f"{s}: npz rows differ from b_inputs")
            X[s] = z[f"X_{s}"]
            df = pd.read_csv(T.DATA / f"{s}_features.csv", usecols=["trackID", "tags"])  # features only
            require(np.array_equal(df["trackID"].to_numpy(), b[f"trackID_{s}"]), f"{s}: features rows misaligned")
            tags[s] = df["tags"].fillna("").tolist()
        log("reading test labels")
        y["test"], _ = src.test_labels(classes, b["trackID_test"])

        res = {}
        for s in SPLITS:
            t0 = time.time()
            pred, extra = cv_predictions(L["train"], y["train"], L[s], y[s], n_cls, R.valid_cv_splits(y[s]))
            s0 = {**summarise(pred, y[s]), **extra}
            guard = all(s0["per_repeat_correct"][k] == rec["A1"][s]["per_repeat_correct"][k]
                        for k in ("R0", "R1", "R2", "R2raw"))
            require(guard, f"{s}: A1's recorded per-repeat correct counts are not reproduced")
            log(f"  {s} S0 (A1 setting, guard ok): acc " + ", ".join(f"{k} {v:.4f}" for k, v in s0["accuracy"].items())
                + f"; R2-R1T {fmt(s0['R2_minus_R1T'])}; R2-R0s {fmt(s0['R2_minus_R0s'])}; T mean "
                  f"{extra['temperature_mean']:.3f} ({time.time() - t0:.0f}s)")
            t0 = time.time()
            reps, why, info, pairs = merged_splits(X[s], tags[s], y[s], n_cls)
            f1 = {"computable": reps is not None, "reason": why, "groups": info, "n_lyric_pairs": int(len(pairs)),
                  "rows_in_a_lyric_pair": int(len(np.unique(pairs))) if len(pairs) else 0}
            if reps is not None:
                p1, e1 = cv_predictions(L["train"], y["train"], L[s], y[s], n_cls, reps)
                f1 |= {**summarise(p1, y[s]), **e1}
                log(f"  {s} F1 (lyric pairs {len(pairs)}, rows {f1['rows_in_a_lyric_pair']}, groups "
                    f"{[g['n_groups'] for g in info]}): acc R1 {f1['accuracy']['R1']:.4f}, R2 "
                    f"{f1['accuracy']['R2']:.4f}; Dmap {fmt(f1['delta_map_R2_minus_R1'])} ({time.time() - t0:.0f}s)")
            else:
                log(f"  {s} F1: not computable ({why})")
            t0 = time.time()
            p2, e2 = cv_predictions(L["train"], y["train"], L_r0[s], y[s], n_cls, R.valid_cv_splits(y[s]))
            f2 = {**summarise(p2, y[s]), **e2}
            log(f"  {s} F2 (z from repeat 0's 5 fold models): acc R0 {f2['accuracy']['R0']:.4f}, R1 "
                f"{f2['accuracy']['R1']:.4f}, R2 {f2['accuracy']['R2']:.4f}; Dmap {fmt(f2['delta_map_R2_minus_R1'])} "
                f"({time.time() - t0:.0f}s)")
            holds = {"F1": bool(f1.get("delta_map_R2_minus_R1", {}).get("holds", False)),
                     "F2": f2["delta_map_R2_minus_R1"]["holds"], "F3": s0["R2_minus_R1T"]["holds"],
                     "F4": s0["R2_minus_R0s"]["holds"]}
            res[s] = {"S0": s0, "F1": f1, "F2": f2, "holds": holds, "all_hold": all(holds.values())}
            log(f"  {s}: holds {holds}")
        out = {"round": "5-diag-followup", "post_hoc": True, **ident, "finished": R.now(),
               "config": {"jaccard": JACCARD, "ci_widening": CI_WIDEN, "small_n": SMALL_N,
                          "small_seed": f"{SMALL_SEED} + 5 * repeat + fold (+100 per redraw)",
                          "bootstrap": f"{D.N_BOOT} row resamples, default_rng({D.SEED})"},
               "results": res, "seconds": round(time.time() - T0, 1)}
        js, md = to_json(out), render(out) + "\n"
        R.write_new(RESULTS, js)
        R.write_new(SUMMARY, md)
        log(f"saved {RESULTS} and {SUMMARY}")
    finally:
        log.close()


def fmt(d: dict) -> str:
    return (f"{d['diff']:+.4f} [{d['ci95_widened'][0]:+.4f}, {d['ci95_widened'][1]:+.4f}]"
            f"{'' if d['holds'] else ' (does not hold)'}")


def render(out: dict) -> str:
    L = ["# Round 5 diagnostics: post-hoc robustness checks F1–F4", "",
         f"Added after the independent review (`{out['prereg']}`, amendment 2); descriptive, **not part of the "
         f"original registration**. Script `{out['script']}`. Finished {out['finished']}.", "",
         "R1T = T × (train readout's logits) + intercept shift; R0s = train readout fitted on 360 train rows + "
         "intercept shift; other readouts as in the diagnostics. CIs are row-bootstrap CIs widened by 1.28; a "
         "difference holds if its widened lower end is above 0.", ""]
    rows = []
    for s, r in out["results"].items():
        s0, f1, f2 = r["S0"], r["F1"], r["F2"]
        rows += [[s, "F1 near-duplicate groups held out: R2 − R1",
                  fmt(f1["delta_map_R2_minus_R1"]) if f1["computable"] else f"not computable: {f1['reason']}"],
                 [s, "F2 same number of models: R2 − R1", fmt(f2["delta_map_R2_minus_R1"])],
                 [s, "F3 temperature + prior: R2 − R1T", fmt(s0["R2_minus_R1T"])],
                 [s, "F4 360-row train readout: R2 − R0s", fmt(s0["R2_minus_R0s"])]]
    L += table(["target", "check", "difference [widened 95% CI]"], rows)
    acc = []
    for s, r in out["results"].items():
        for name, d in (("A1 setting", r["S0"]), ("F1", r["F1"]), ("F2", r["F2"])):
            if "accuracy" in d:
                acc.append([s, name, *[f"{d['accuracy'][k]:.4f}" for k in READOUTS]])
    L += table(["target", "setting", *READOUTS], acc)
    for s, r in out["results"].items():
        f1 = r["F1"]
        L += [f"{s}: {f1['rows_in_a_lyric_pair']} rows in {f1['n_lyric_pairs']} lyric near-duplicate pairs; groups per "
              f"repeat after merging {[g['n_groups'] for g in f1['groups']]}, largest "
              f"{[g['largest_group'] for g in f1['groups']]}; fitted temperature mean "
              f"{r['S0']['temperature_mean']:.3f}; all four checks hold: {'yes' if r['all_hold'] else 'no'}.", ""]
    return "\n".join(L)


# ============================================================================= selftest (synthetic)
def stage_selftest() -> None:
    rng = np.random.default_rng(7)
    K = 8
    lg = rng.normal(size=(800, K))
    b_true = np.r_[0.5, -0.5, 0.3, 0, 0, 0.4, -0.6, -0.1]
    yy = np.array([rng.choice(K, p=p) for p in R.softmax(2.5 * lg + b_true)])
    t, b = temp_fit(lg, yy, K)
    assert 2.0 < t < 3.1 and np.corrcoef(b, b_true)[0, 1] > 0.8, (t, b)
    assert abs(b.sum()) < 1e-4
    tags = ["a, b, c", "a, b, c, d", "x, y", "", "x, y", "q", ""]
    pairs = jaccard_pairs(tags)
    assert {tuple(p) for p in pairs.tolist()} == {(0, 1), (2, 4)}, pairs
    g = merge_groups(np.array([0, 1, 2, 3, 4, 5, 5]), pairs)
    assert g[0] == g[1] and g[2] == g[4] and g[3] != g[5] and g[5] == g[6] and len(np.unique(g)) == 4, g
    assert widened({"diff": 0.1, "ci95": [0.05, 0.2]}) == [0.1 - 1.28 * 0.05, 0.1 + 1.28 * 0.1]
    y_ref = rng.choice(K, 2400, p=R.SYN_PRIOR)
    L_ref = T.stack_features(D.syn_probs(rng, y_ref, np.zeros(2400, bool), True))
    y_t = rng.permutation(np.arange(450) % K)
    L_t = T.stack_features(D.syn_probs(rng, y_t, (y_t < 4) & (rng.random(450) < 0.7), True))
    reps = R.valid_cv_splits(y_t)
    pred, extra = cv_predictions(L_ref, y_ref, L_t, y_t, K, reps)
    old = D.cv_predictions(L_ref, y_ref, L_t, y_t, K, reps)
    assert all(np.array_equal(pred[k], old[k]) for k in D.READOUTS), "shared readouts differ from round5_diag"
    s = summarise(pred, y_t, n_boot=300)
    assert s["delta_map_R2_minus_R1"]["holds"] and s["R2_minus_R0s"]["holds"], s
    Xs = rng.normal(size=(450, 6))
    # a large vocabulary keeps chance near-duplicates rare (with 40 words they merged every cluster into one group)
    tg = [", ".join(f"w{j}" for j in rng.choice(4000, 6, replace=False)) for _ in range(450)]
    tg[1] = tg[0]
    mreps, why, info, pr = merged_splits(Xs, tg, y_t, K)
    assert mreps is not None and len(mreps) == D.GROUP_REPEATS and [0, 1] in pr.tolist(), (why, info)
    md = render({"prereg": "p", "script": "s", "finished": "f", "results": {"valid": {
        "S0": {**s, **extra}, "F1": {"computable": False, "reason": "x", "groups": info, "n_lyric_pairs": 1,
                                    "rows_in_a_lyric_pair": 2}, "F2": {**s, **extra}, "all_hold": False}}})
    assert "not computable" in md and "F4" in md
    print("selftest OK", extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("selftest", "run"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"selftest": stage_selftest, "run": stage_run}[args.command]()


if __name__ == "__main__":
    main()
