"""Pre-registered error analysis (docs/preregistration_analysis.md): explanation only, no model is trained,
changed or selected. C4 = C3 + M5 (round-4 selection), C3 = S* + qemb.

Subcommands
  selftest   synthetic checks with known answers for the statistics (permutation test, bootstrap, risk-coverage,
             AURC, prior reweighting, logistic regression, quintiles, confusion pairs, domain classifier) and a
             dry run of every analysis on synthetic data. Reads no project data, writes no file.
  reproduce  rebuilds C4's and C3's train-only held-out probabilities (valid, test) from the existing caches with
             explore4 `final`'s code path (Context.heldout = explore.fit_stack; nothing is trained, a missing cache
             stops the run) and C4's train OOF probabilities; checks the recorded round-4 numbers exactly and only
             then saves outputs/analysis_inputs.npz (never overwritten). Reads valid/test labels only to confirm
             the already-recorded accuracies.
  run        A1-A5 once -> outputs/analysis_errors.json, outputs/analysis_errors_log.txt,
             outputs/analysis_errors_summary.md. Refuses if the results or its "started" marker exist; the marker
             is written (exclusively) before any valid/test label is read.

CPU only (CUDA is hidden before torch is imported). Run from the repo root:
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python analysis_errors.py selftest
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python analysis_errors.py reproduce
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python analysis_errors.py run
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # must happen before torch is imported (train/explore import it)

import argparse
import dataclasses
import hashlib
import itertools
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

import explore as E
import train as T

OUT, CACHE = E.OUT, E.CACHE
PREREG = T.ROOT / "docs" / "preregistration_analysis.md"
INPUTS = OUT / "analysis_inputs.npz"
RESULTS = OUT / "analysis_errors.json"
LOG_PATH = OUT / "analysis_errors_log.txt"
SUMMARY = OUT / "analysis_errors_summary.md"
STARTED = OUT / "analysis_errors.started"
ROUND4_RESULTS = OUT / "explore4_results_Sstar+qemb.json"
ROUND4_GPU = OUT / "explore4_gpu_results_Sstar+qemb.json"
V1_PRED = OUT / "test_predictions_train.csv"

CONTROL_GROUPS = "qemb"         # C3 = S* + qemb (round-3 selection)
C4_NAME = "M5"                  # round-4 selection: C4 = C3 + M5 (MoE-MLP as 7th base model)
SPLITS = ("valid", "test")
SEED = 0                        # np.random.default_rng(0) for every permutation / bootstrap
N_PERM = 10_000
N_BOOT = 10_000
DOMAIN_FOLDS, DOMAIN_TREES, XGB_THREADS = 5, 300, 8
COVERAGES = tuple(range(10, 101, 10))  # percent
N_QUINTILES = 5
TOP_PAIRS = 5
REFERENCE_TOP_PCT = 20          # "test 最像 train 的 20%"
ALPHA = 0.05
LOGIT_MAX_ITER = 10_000
JAZZ = "jazz and blues"
T_SCALE_NOTE = ("t(x) means/quartiles are comparable only within a split: valid and test t(x) come from different "
                "domain classifiers (amendment 2, item 2)")
H1_WORDING = {2: ("準確率隨與 train 的相似度上升", "accuracy rises with similarity to train"),
              1: ("部分支持", "partial support"),
              0: ("錯誤無法由相似度解釋", "the errors cannot be explained by similarity")}

T0 = time.time()
_LOG: dict = {"file": None, "buffer": []}


def log(msg: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(line, flush=True)
    if _LOG["file"] is not None:
        _LOG["file"].write(line + "\n")
        _LOG["file"].flush()
    else:
        _LOG["buffer"].append(line)


def open_log_file(path: Path) -> None:
    """Exclusive create; lines logged before (label-free checks) are written first."""
    _LOG["file"] = open(path, "x", encoding="utf-8")
    for line in _LOG["buffer"]:
        _LOG["file"].write(line + "\n")
    _LOG["file"].flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=jsonable, allow_nan=False)


def require(cond, msg: str) -> None:
    """Guard that is never stripped by `python -O` (amendment 2: explicit raises, no assert)."""
    if not cond:
        raise RuntimeError(f"guard failed: {msg}")


# ============================================================================= statistics (all covered by selftest)
def fast_spearman_parts(t: np.ndarray, correct: np.ndarray):
    """Centred average ranks; rho = rt @ rc / denom equals scipy's Spearman (Pearson of average ranks)."""
    rt, rc = rankdata(t), rankdata(correct)
    rt, rc = rt - rt.mean(), rc - rc.mean()
    denom = float(np.sqrt((rt @ rt) * (rc @ rc)))
    if denom == 0:
        raise ValueError("Spearman undefined: constant t(x) or constant correctness")
    return rt, rc, denom


def spearman_perm_test(t, correct, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """H1 (one-sided): rho(t, correct) > 0. Null: the correctness vector permuted n_perm times with
    default_rng(seed); p = (1 + #{rho_perm >= rho_obs}) / (1 + n_perm)."""
    t, c = np.asarray(t, float), np.asarray(correct, float)
    rho = float(spearmanr(t, c).statistic)
    rt, rc, denom = fast_spearman_parts(t, c)
    require(abs(float(rt @ rc) / denom - rho) < 1e-12, "fast Spearman differs from scipy")
    rng = np.random.default_rng(seed)
    null = np.array([rt @ rng.permutation(rc) for _ in range(n_perm)]) / denom
    n_ge = int((null >= rho - 1e-12).sum())  # tolerance: equal statistics (binary ties) count as >=
    return {"n": int(len(t)), "rho": rho, "n_perm": n_perm, "seed": seed, "n_null_ge_observed": n_ge,
            "p_one_sided": (n_ge + 1) / (n_perm + 1), "null_mean": float(null.mean()), "null_sd": float(null.std())}


def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """The same draws as explore.ci95: default_rng(seed).integers(0, n, (n_boot, n))."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def boot_ci_mean(x, n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """Percentile bootstrap 95% CI of a mean (explore.ci95 without its 4-dp rounding)."""
    x = np.asarray(x, float)
    b = x[boot_indices(len(x), n_boot, seed)].mean(1)
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def rank_groups(score, k: int) -> np.ndarray:
    """k equal-size groups by ascending score (sizes differ by at most 1; ties keep row order).
    Group 0 holds the lowest scores."""
    score = np.asarray(score, float)
    order = np.argsort(score, kind="stable")
    g = np.empty(len(score), int)
    g[order] = (np.arange(len(score)) * k) // len(score)
    return g


def n_kept(pct: int, n: int) -> int:
    return -(-pct * n // 100)  # ceil(pct% of n) in integer arithmetic


def risk_coverage(score, correct, coverages=COVERAGES) -> dict:
    """Keep the highest-scoring songs first (ties keep row order). risk(k) = error rate of the k kept songs.
    AURC = mean of risk(k) over k = 1..n (the full empirical curve)."""
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    order = np.argsort(-score, kind="stable")
    risk = np.cumsum(1 - correct[order]) / np.arange(1, len(correct) + 1)
    pts = []
    for pct in coverages:
        k = n_kept(pct, len(correct))
        pts.append({"coverage_pct": pct, "n_kept": int(k), "risk": float(risk[k - 1]),
                    "accuracy": float(1 - risk[k - 1])})
    return {"points": pts, "aurc": float(risk.mean())}


def oracle_aurc(correct) -> float:
    """AURC of the ideal ordering (every correct song before every error)."""
    return risk_coverage(np.asarray(correct, float), correct, coverages=(100,))["aurc"]


def logit_fit(Z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """Unpenalised logistic regression (statsmodels is not installed: sklearn with penalty=None, which
    sklearn 1.9 flags as deprecated in favour of the identical C=np.inf). Returns (intercept, coefs...)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m = LogisticRegression(penalty=None, tol=1e-8, max_iter=LOGIT_MAX_ITER).fit(Z, y)
    return np.r_[m.intercept_, m.coef_[0]], int(np.max(m.n_iter_))


def newton_logit(Z: np.ndarray, y: np.ndarray, iters: int = 100) -> np.ndarray:
    """Independent IRLS maximum likelihood (selftest reference only)."""
    X = np.c_[np.ones(len(Z)), Z]
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-13:
            break
    return b


def zscore(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu, sd = float(x.mean()), float(x.std())
    return (x - mu) / sd, mu, sd


def pct_rank(x) -> np.ndarray:
    """Percentile rank within the split: average ranks (ties) / n, in (0, 1]."""
    x = np.asarray(x, float)
    return rankdata(x) / len(x)


LOGIT_MODELS = {"primary_rank": ("z(rank t) + z(rank c)", pct_rank),      # amendment 2, item 1
                "secondary_linear": ("z(t) + z(c)", lambda x: np.asarray(x, float))}


def logistic_with_ci(t, conf, correct, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """correct ~ z(f(t)) + z(f(c)) for f = percentile rank (primary, amendment 2) and f = identity (secondary,
    the original model). Covariates are transformed and standardised once on the split; both models are refitted
    on the same bootstrap rows (default_rng(seed) row draws)."""
    y = np.asarray(correct, int)
    idx_all = boot_indices(len(y), n_boot, seed)
    out = {}
    for key, (formula, f) in LOGIT_MODELS.items():
        zt, mt, st = zscore(f(t))
        zc, mc, sc = zscore(f(conf))
        Z = np.c_[zt, zc]
        est, n_iter = logit_fit(Z, y)
        B, its = np.empty((n_boot, 3)), np.empty(n_boot, int)
        for b, idx in enumerate(idx_all):
            if y[idx].min() == y[idx].max():
                raise RuntimeError("bootstrap resample with a single outcome class")
            B[b], its[b] = logit_fit(Z[idx], y[idx])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        n_cap = int((its >= LOGIT_MAX_ITER).sum())
        terms = ("intercept", "z_t", "z_c")
        out[key] = {"formula": f"correct ~ {formula}",
                    "terms": {k: {"coef": float(est[i]), "ci95": [float(lo[i]), float(hi[i])]}
                              for i, k in enumerate(terms)},
                    "n": int(len(y)), "n_boot": n_boot, "seed": seed,
                    "lbfgs_iter_point_fit": n_iter, "lbfgs_iter_max_bootstrap": int(its.max()),
                    "lbfgs_max_iter": LOGIT_MAX_ITER, "point_fit_hit_iter_cap": bool(n_iter >= LOGIT_MAX_ITER),
                    "bootstrap_fits_hit_iter_cap": n_cap,
                    "standardisation_of_transformed": {"t_mean": mt, "t_sd": st, "c_mean": mc, "c_sd": sc}}
    out["fitter"] = f"sklearn LogisticRegression(penalty=None, tol=1e-8, max_iter={LOGIT_MAX_ITER})"
    out["same_bootstrap_rows_for_both_models"] = True
    out["any_fit_hit_iter_cap"] = any(out[k]["point_fit_hit_iter_cap"] or out[k]["bootstrap_fits_hit_iter_cap"] > 0
                                      for k in LOGIT_MODELS)
    return out


def recalls(y, pred, n_cls: int) -> np.ndarray:
    return precision_recall_fscore_support(y, pred, labels=np.arange(n_cls), zero_division=0)[1]


def prior_reweight(y_ref, pred_ref, y_tgt, pred_tgt, n_cls: int) -> dict:
    """A3: reference (train OOF) per-class recall weighted by the target split's class proportions.
    actual - ref_acc = (expected - ref_acc) [class prior] + (actual - expected) [beyond the prior]."""
    rec = recalls(y_ref, pred_ref, n_cls)
    prior = np.bincount(y_tgt, minlength=n_cls) / len(y_tgt)
    expected = float(prior @ rec)
    actual = float(np.mean(np.asarray(pred_tgt) == np.asarray(y_tgt)))
    ref_acc = float(np.mean(np.asarray(pred_ref) == np.asarray(y_ref)))
    return {"reference_accuracy": ref_acc, "reference_balanced_accuracy": float(rec.mean()),
            "target_prior": prior.tolist(), "reference_recall": rec.tolist(),
            "expected_accuracy_at_target_prior": expected, "actual_accuracy": actual,
            "prior_part": expected - ref_acc, "beyond_prior_part": actual - expected,
            "total_gap": actual - ref_acc}


def per_class_table(y, pred, classes: list[str]) -> dict:
    n_cls = len(classes)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=np.arange(n_cls), zero_division=0)
    cm = confusion_matrix(y, pred, labels=np.arange(n_cls))
    rows = cm.sum(1, keepdims=True)
    rn = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    return {"n": int(len(y)), "accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                              "support": int(s[i])} for i, c in enumerate(classes)},
            "confusion": {"labels": classes, "rows": "true", "columns": "predicted", "counts": cm.tolist(),
                          "row_normalised": rn.tolist()}}


def top_pairs(cm: np.ndarray, classes: list[str], k: int = TOP_PAIRS) -> list[dict]:
    """The k largest off-diagonal cells (ordered pairs true -> predicted); ties by (true, predicted) index."""
    cm = np.asarray(cm)
    cells = sorted(((int(cm[i, j]), i, j) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0),
                   key=lambda x: (-x[0], x[1], x[2]))
    return [{"rank": n + 1, "true": classes[i], "predicted": classes[j], "count": c,
             "share_of_true_class": float(c / cm[i].sum())} for n, (c, i, j) in enumerate(cells[:k])]


def typicality(X_train: np.ndarray, X_tgt: np.ndarray, n_folds: int = DOMAIN_FOLDS, trees: int = DOMAIN_TREES,
               threads: int = XGB_THREADS, seed: int = SEED) -> dict:
    """A2 domain classifier train (0) vs target (1) on the 151 audio+meta quantile columns, cross-fitted with
    StratifiedKFold(n_folds, shuffle=True, random_state=seed) stratified by domain. XGBoost: train.XGB_PARAMS,
    n_estimators=trees, device="cpu", n_jobs=threads, random_state=seed, no early stopping, no sample weights.
    t(x) = 1 - P(target | x) for each row, from the fold model that did not see the row."""
    X = np.vstack([X_train, X_tgt]).astype(np.float32)
    d = np.r_[np.zeros(len(X_train), int), np.ones(len(X_tgt), int)]
    p = np.full(len(X), np.nan)
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, d):
        clf = xgb.XGBClassifier(**T.XGB_PARAMS, n_estimators=trees, tree_method="hist", device="cpu",
                                n_jobs=threads, random_state=seed)
        clf.fit(X[tr], d[tr], verbose=False)
        p[te] = clf.predict_proba(X[te])[:, 1]
    require(np.isfinite(p).all(), "a row got no cross-fitted domain probability")
    n_tr = len(X_train)
    return {"t_target": 1 - p[n_tr:], "t_train": 1 - p[:n_tr], "domain_auc": float(roc_auc_score(d, p)),
            "objective": clf.get_params()["objective"]}


def quantiles(x) -> dict:
    x = np.asarray(x, float)
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return {"mean": float(x.mean()), "min": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "max": float(q[4])}


def h1_verdict(p_valid: float, p_test: float) -> dict:
    n_sig = int(p_valid < ALPHA) + int(p_test < ALPHA)
    zh, en = H1_WORDING[n_sig]
    return {"alpha": ALPHA, "valid_p_below_alpha": bool(p_valid < ALPHA), "test_p_below_alpha": bool(p_test < ALPHA),
            "n_splits_significant": n_sig, "wording_zh": zh, "wording_en": en}


# ============================================================================= analyses A1-A5
def analyses(inp: dict, y: dict, v1_test: np.ndarray, typ: dict, n_perm: int = N_PERM,
             n_boot: int = N_BOOT) -> dict:
    """inp: arrays of analysis_inputs.npz; y: integer labels for train/valid/test; v1_test: v1's integer test
    predictions; typ: typicality() per held-out split."""
    classes = [str(c) for c in inp["classes"]]
    n_cls = len(classes)
    prob = {"valid": inp["p_c4_valid"], "test": inp["p_c4_test"], "train_oof": inp["p_c4_oof_train"]}
    yy = {"valid": y["valid"], "test": y["test"], "train_oof": y["train"]}
    pred = {k: p.argmax(1) for k, p in prob.items()}
    ok = {k: (pred[k] == yy[k]).astype(int) for k in pred}
    conf = {k: prob[k].max(1) for k in SPLITS}

    log("A1 per-class tables and confusion")
    tabs = {k: per_class_table(yy[k], pred[k], classes) for k in pred}
    a1 = {"C4": tabs,
          "top_confusion_pairs": {k: top_pairs(np.array(tabs[k]["confusion"]["counts"]), classes) for k in pred},
          "comparison_recall": {
              "v1_test": dict(zip(classes, recalls(y["test"], v1_test, n_cls).tolist())),
              "C3_valid": dict(zip(classes, recalls(y["valid"], inp["p_c3_valid"].argmax(1), n_cls).tolist())),
              "C3_test": dict(zip(classes, recalls(y["test"], inp["p_c3_test"].argmax(1), n_cls).tolist()))},
          "comparison_accuracy": {"v1_test": float(np.mean(v1_test == y["test"])),
                                  "C3_valid": float(np.mean(inp["p_c3_valid"].argmax(1) == y["valid"])),
                                  "C3_test": float(np.mean(inp["p_c3_test"].argmax(1) == y["test"]))}}

    a2: dict = {}
    for s in SPLITS:
        t = typ[s]["t_target"]
        log(f"A2 {s}: H1 permutation test ({n_perm}), quintiles, risk-coverage, logistic bootstrap ({n_boot})")
        h1 = spearman_perm_test(t, ok[s], n_perm)
        g = rank_groups(t, N_QUINTILES)
        quint = []
        for q in range(N_QUINTILES):
            m = g == q
            quint.append({"quintile": q + 1, "n": int(m.sum()), "t_min": float(t[m].min()), "t_max": float(t[m].max()),
                          "accuracy": float(ok[s][m].mean()), "ci95": boot_ci_mean(ok[s][m], n_boot)})
        a2[s] = {"domain_auc_train_vs_split": typ[s]["domain_auc"], "t_summary": quantiles(t),
                 "t_train_rows_summary": quantiles(typ[s]["t_train"]), "H1": h1,
                 "quintiles": quint,
                 "risk_coverage": {"by_t": risk_coverage(t, ok[s]), "by_confidence": risk_coverage(conf[s], ok[s]),
                                   "oracle_aurc": oracle_aurc(ok[s]), "overall_risk": float(1 - ok[s].mean())},
                 "logistic": logistic_with_ci(t, conf[s], ok[s], n_boot)}
        log(f"  {s}: rho={h1['rho']:.4f}  one-sided p={h1['p_one_sided']:.4f}")
        lg = a2[s]["logistic"]
        caps = {k: (lg[k]["point_fit_hit_iter_cap"], lg[k]["bootstrap_fits_hit_iter_cap"]) for k in LOGIT_MODELS}
        log(f"  {s}: lbfgs iteration cap {LOGIT_MAX_ITER} hit (point fit, bootstrap fits): {caps}"
            f"{'  WARNING' if lg['any_fit_hit_iter_cap'] else ''}")
    verdict = h1_verdict(a2["valid"]["H1"]["p_one_sided"], a2["test"]["H1"]["p_one_sided"])
    log(f"  H1 wording rule -> {verdict['wording_zh']} ({verdict['wording_en']})")
    t_test = typ["test"]["t_target"]
    k_top = n_kept(REFERENCE_TOP_PCT, len(t_test))
    top = np.argsort(-t_test, kind="stable")[:k_top]
    a2["H1_verdict"] = verdict
    a2["reference"] = {"C4_train_oof_accuracy": float(ok["train_oof"].mean()), "train_n": int(len(ok["train_oof"])),
                       "test_most_train_like_pct": REFERENCE_TOP_PCT, "test_most_train_like_n": int(k_top),
                       "test_most_train_like_accuracy": float(ok["test"][top].mean()),
                       "test_accuracy": float(ok["test"].mean())}

    log("A3 prior reweighting")
    a3 = {s: prior_reweight(y["train"], pred["train_oof"], yy[s], pred[s], n_cls) for s in SPLITS}
    for s in SPLITS:
        a3[s]["target_prior"] = dict(zip(classes, a3[s]["target_prior"]))
        a3[s]["reference_recall"] = dict(zip(classes, a3[s]["reference_recall"]))

    log("A4 class x typicality (test)")
    half = rank_groups(t_test, 2)
    a4_cls = {}
    for i, c in enumerate(classes):
        m = yy["test"] == i
        lo, hi = m & (half == 0), m & (half == 1)
        a4_cls[c] = {"n": int(m.sum()), **{f"t_{k}": v for k, v in quantiles(t_test[m]).items()},
                     "n_lower_half": int(lo.sum()), "n_upper_half": int(hi.sum()),
                     "recall_lower_half": float(ok["test"][lo].mean()) if lo.any() else None,
                     "recall_upper_half": float(ok["test"][hi].mean()) if hi.any() else None,
                     "recall_all": float(ok["test"][m].mean()) if m.any() else None}
    a4 = {"halves": "rank-based on all test songs: lower = the ceil(n/2) lowest t(x) (rank_groups(t, 2)), "
                    "upper = the rest; 214 / 214 for n = 428",
          "note": T_SCALE_NOTE,
          "lower_half": {"n": int((half == 0).sum()), "t_max": float(t_test[half == 0].max()),
                         "accuracy": float(ok["test"][half == 0].mean())},
          "upper_half": {"n": int((half == 1).sum()), "t_min": float(t_test[half == 1].min()),
                         "accuracy": float(ok["test"][half == 1].mean())},
          "per_class": a4_cls}

    log("A5 jazz and blues")
    j = classes.index(JAZZ)

    def misclassified(split):
        m = yy[split] == j
        cnt = np.bincount(pred[split][m], minlength=n_cls)
        return {classes[c]: {"count": int(cnt[c]), "share_of_true_jazz": float(cnt[c] / m.sum())}
                for c in range(n_cls) if c != j}
    r_oof = float(recalls(yy["train_oof"], pred["train_oof"], n_cls)[j])
    r_test = float(recalls(yy["test"], pred["test"], n_cls)[j])
    n_j, n_t = int((yy["test"] == j).sum()), int(len(yy["test"]))
    gain = (r_oof - r_test) * n_j / n_t
    a5 = {"class": JAZZ, "train_oof_n": int((yy["train_oof"] == j).sum()), "train_oof_recall": r_oof,
          "test_n": n_j, "test_recall": r_test, "test_misclassified_as": misclassified("test"),
          "train_oof_misclassified_as": misclassified("train_oof"),
          "test_accuracy": float(ok["test"].mean()),
          "upper_bound_gain_if_test_recall_reached_train_oof": gain,
          "upper_bound_test_accuracy": float(ok["test"].mean() + gain),
          "gain_formula": "(train_oof_recall - test_recall) * n_jazz_test / n_test; assumes no other song changes"}

    per_song = {s: {"trackID": np.asarray(inp[f"trackID_{s}"]).tolist(), "t": typ[s]["t_target"].tolist(),
                    "c4_confidence": conf[s].tolist(), "c4_correct": ok[s].tolist()} for s in SPLITS}
    for s in SPLITS:
        require(len(per_song[s]["trackID"]) == len(per_song[s]["t"]), f"{s}: trackIDs and per-song rows differ")
    a2["lbfgs_any_fit_hit_iter_cap"] = any(a2[s]["logistic"]["any_fit_hit_iter_cap"] for s in SPLITS)
    a2["t_scale_note"] = T_SCALE_NOTE
    return {"A1": a1, "A2": a2, "A3": a3, "A4": a4, "A5": a5, "per_song": per_song}


# ============================================================================= markdown summary (tables only)
def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def render_summary(res: dict) -> str:
    a1, a2, a3, a4, a5 = (res[k] for k in ("A1", "A2", "A3", "A4", "A5"))
    classes = list(a1["C4"]["test"]["per_class"])
    short = {c: c.split()[0] for c in classes}
    L = ["# Error analysis: tables", "",
         f"Pre-registration: `docs/preregistration_analysis.md`. Model: C4 = C3 + M5 (train-only fit). "
         f"Inputs: `outputs/analysis_inputs.npz` (sha256 `{res['inputs']['npz_sha256'][:16]}…`). "
         f"Generated {res['finished']}. Full numbers: `outputs/analysis_errors.json`.", ""]

    L += ["## A2 H1 (primary): Spearman ρ between t(x) and C4 correctness, one-sided permutation test", ""]
    rows = [[s, a2[s]["H1"]["n"], f4(a2[s]["H1"]["rho"]), f"{a2[s]['H1']['p_one_sided']:.4f}",
             a2[s]["H1"]["n_perm"], "yes" if a2[s]["H1"]["p_one_sided"] < ALPHA else "no"] for s in SPLITS]
    L += table(["split", "n", "ρ", "p (one-sided)", "permutations", f"p < {ALPHA}"], rows)
    v = a2["H1_verdict"]
    L += [f"Pre-registered wording rule: **{v['wording_zh']}** ({v['wording_en']}).", ""]

    L += ["## A2 domain classifier (train vs split, cross-fitted)", ""]
    L += table(["split", "AUC", "t mean", "t q25", "t median", "t q75"],
               [[s, f4(a2[s]["domain_auc_train_vs_split"]), *[f4(a2[s]["t_summary"][k])
                                                              for k in ("mean", "q25", "median", "q75")]]
                for s in SPLITS])
    L += [f"Note: {T_SCALE_NOTE}.", ""]

    L += ["## A2 accuracy by t(x) quintile (Q1 = least like train, Q5 = most like train)", ""]
    rows = [[s, f"Q{q['quintile']}", q["n"], f"{q['t_min']:.4f}–{q['t_max']:.4f}", f4(q["accuracy"]),
             f"[{q['ci95'][0]:.4f}, {q['ci95'][1]:.4f}]"] for s in SPLITS for q in a2[s]["quintiles"]]
    L += table(["split", "quintile", "n", "t range", "accuracy", "bootstrap 95% CI"], rows)

    L += ["## A2 risk–coverage (risk = error rate of the kept songs; highest score kept first)", ""]
    rows = []
    for s in SPLITS:
        rc = a2[s]["risk_coverage"]
        for key, name in (("by_t", "t(x)"), ("by_confidence", "confidence c(x)")):
            rows.append([s, name, *[f4(p["risk"]) for p in rc[key]["points"]], f4(rc[key]["aurc"])])
        rows.append([s, "oracle", *["" for _ in COVERAGES], f4(rc["oracle_aurc"])])
    L += table(["split", "ordering", *[f"{c}%" for c in COVERAGES], "AURC"], rows)

    L += ["## A2 logistic regression (bootstrap 95% CI; same bootstrap rows for both models)", "",
          "Primary (amendment 2): correct ~ z(rank t) + z(rank c). Secondary (original): correct ~ z(t) + z(c).", ""]
    rows = []
    for s in SPLITS:
        lg = a2[s]["logistic"]
        for term in ("intercept", "z_t", "z_c"):
            rows.append([s, term, *[f"{f4(lg[k]['terms'][term]['coef'])} [{lg[k]['terms'][term]['ci95'][0]:.4f}, "
                                    f"{lg[k]['terms'][term]['ci95'][1]:.4f}]" for k in LOGIT_MODELS]])
    L += table(["split", "term", "primary: rank covariates, coef [95% CI]",
                "secondary: linear covariates, coef [95% CI]"], rows)
    L += [f"lbfgs iteration cap ({LOGIT_MAX_ITER}) hit by any fit: "
          f"{'yes' if a2['lbfgs_any_fit_hit_iter_cap'] else 'no'}.", ""]

    ref = a2["reference"]
    L += ["## A2 reference", ""]
    L += table(["quantity", "n", "accuracy"],
               [["C4 train OOF accuracy (not balanced)", ref["train_n"], f4(ref["C4_train_oof_accuracy"])],
                [f"test, {ref['test_most_train_like_pct']}% most like train by t(x)", ref["test_most_train_like_n"],
                 f4(ref["test_most_train_like_accuracy"])],
                ["test, all", a1["C4"]["test"]["n"], f4(ref["test_accuracy"])]])

    L += ["## A1 per-class recall", ""]
    cmp = a1["comparison_recall"]
    rows = [[c, *[f4(a1["C4"][k]["per_class"][c]["recall"]) for k in ("train_oof", "valid", "test")],
             f4(cmp["v1_test"][c]), f4(cmp["C3_valid"][c]), f4(cmp["C3_test"][c])] for c in classes]
    rows.append(["**accuracy**", *[f4(a1["C4"][k]["accuracy"]) for k in ("train_oof", "valid", "test")],
                 *[f4(a1["comparison_accuracy"][k]) for k in ("v1_test", "C3_valid", "C3_test")]])
    L += table(["class", "C4 train OOF", "C4 valid", "C4 test", "v1 test", "C3 valid", "C3 test"], rows)

    L += ["## A1 C4 per-class precision / F1 / support", ""]
    rows = [[c, *[f"{f4(a1['C4'][k]['per_class'][c]['precision'])} / {f4(a1['C4'][k]['per_class'][c]['f1'])} / "
                  f"{a1['C4'][k]['per_class'][c]['support']}" for k in ("train_oof", "valid", "test")]]
            for c in classes]
    rows.append(["**macro F1**", *[f4(a1["C4"][k]["macro_f1"]) for k in ("train_oof", "valid", "test")]])
    L += table(["class", "train OOF P / F1 / n", "valid P / F1 / n", "test P / F1 / n"], rows)

    L += ["## A1 top-5 confusion pairs (true → predicted)", ""]
    rows = [[k, p["rank"], p["true"], p["predicted"], p["count"], f4(p["share_of_true_class"])]
            for k in ("train_oof", "valid", "test") for p in a1["top_confusion_pairs"][k]]
    L += table(["split", "rank", "true", "predicted", "count", "share of true class"], rows)

    for k in SPLITS:
        cm = a1["C4"][k]["confusion"]["counts"]
        L += [f"## A1 C4 confusion matrix, {k} (rows true, columns predicted; counts)", ""]
        L += table(["true \\ pred", *[short[c] for c in classes]], [[short[c], *cm[i]] for i, c in enumerate(classes)])

    L += ["## A3 class-prior reweighting of C4 train OOF recall", ""]
    rows = [[s, f4(a3[s]["reference_accuracy"]), f4(a3[s]["expected_accuracy_at_target_prior"]),
             f4(a3[s]["actual_accuracy"]), f4(a3[s]["prior_part"]), f4(a3[s]["beyond_prior_part"])] for s in SPLITS]
    L += table(["split", "train OOF accuracy", "expected at split's class prior", "actual", "prior part",
                "beyond-prior part"], rows)

    L += ["## A4 test: t(x) by true class, and recall in the lower / upper half of t(x)", ""]
    rows = [[c, d["n"], f4(d["t_mean"]), f4(d["t_q25"]), f4(d["t_median"]), f4(d["t_q75"]), d["n_lower_half"],
             d["n_upper_half"], f4(d["recall_lower_half"]), f4(d["recall_upper_half"])]
            for c, d in a4["per_class"].items()]
    rows.append(["**all**", a4["lower_half"]["n"] + a4["upper_half"]["n"], "", "", "", "", a4["lower_half"]["n"],
                 a4["upper_half"]["n"], f4(a4["lower_half"]["accuracy"]), f4(a4["upper_half"]["accuracy"])])
    L += table(["class", "n", "t mean", "t q25", "t median", "t q75", "n lower", "n upper", "recall lower",
                "recall upper"], rows)

    L += ["## A5 jazz and blues", ""]
    L += table(["quantity", "value"],
               [["train OOF n / recall", f"{a5['train_oof_n']} / {f4(a5['train_oof_recall'])}"],
                ["test n / recall", f"{a5['test_n']} / {f4(a5['test_recall'])}"],
                ["test accuracy", f4(a5["test_accuracy"])],
                ["upper-bound test accuracy gain (recall at train OOF level)",
                 f4(a5["upper_bound_gain_if_test_recall_reached_train_oof"])],
                ["upper-bound test accuracy", f4(a5["upper_bound_test_accuracy"])]])
    rows = [[c, a5["test_misclassified_as"][c]["count"], f4(a5["test_misclassified_as"][c]["share_of_true_jazz"]),
             a5["train_oof_misclassified_as"][c]["count"],
             f4(a5["train_oof_misclassified_as"][c]["share_of_true_jazz"])] for c in a5["test_misclassified_as"]]
    L += table(["true jazz predicted as", "test count", "test share", "train OOF count", "train OOF share"], rows)
    return "\n".join(L)


# ============================================================================= reproduce
def offline_nltk() -> None:
    """explore.prepare calls nltk.download('stopwords'); the corpus is already cached, so the call is replaced by a
    no-op (no network, nothing rewritten). The stop-word lists only feed stats_* features, which neither C3's nor
    C4's held-out path uses (no stacker gating)."""
    import nltk
    if not (CACHE / "nltk_data" / "corpora" / "stopwords").is_dir():
        raise SystemExit("cached NLTK stop-words missing; refusing to download them here")
    nltk.download = lambda *a, **k: True


def source_caches(E4, groups) -> list[Path]:
    files = E4.control_files(groups) + [CACHE / f"train_r4_moe_r{r}.npz" for r in range(E.N_REPEATS)]
    return files + [CACHE / "emb_train.npz", CACHE / "r3_qemb.npz"]


def other_inputs() -> list[Path]:
    return [T.DATA / f"{s}_{kind}.csv" for s in ("train", "valid", "test") for kind in ("features", "labels")] + \
           [V1_PRED, ROUND4_RESULTS, ROUND4_GPU]


def stage_reproduce() -> None:
    if INPUTS.exists():
        raise SystemExit(f"{INPUTS.name} exists: refusing to overwrite it")
    import explore4 as E4
    require(T.DEVICE == "cpu" and E.DEV == "cpu", "CUDA must be hidden")
    groups = E4.parse_groups(CONTROL_GROUPS)
    log(f"reproduce on {T.DEVICE}: C3 = {E4.control_label(groups)}, C4 = C3 + {C4_NAME}")
    caches, others = source_caches(E4, groups), other_inputs()
    missing = [p.name for p in caches + others if not p.exists()]
    if missing:
        raise SystemExit(f"missing input(s), refusing to train or rebuild them: {missing}")
    gpu = json.loads(ROUND4_GPU.read_text(encoding="utf-8"))
    rec = json.loads(ROUND4_RESULTS.read_text(encoding="utf-8"))
    cfg_rec = json.loads(json.dumps(dataclasses.asdict(E4.cfg_of(C4_NAME))))  # tuples -> lists, as in the JSON
    require(gpu["final_selection"] == C4_NAME and gpu["control_groups"] == list(groups) and gpu["final_cfg"] == cfg_rec,
            "round-4 gpu results do not describe C4 = C3 + M5")
    require(rec["summary"]["selected"] == C4_NAME and rec["summary"]["control"] == E4.control_label(groups),
            "round-4 final results do not describe C4 = C3 + M5")
    rel = lambda pth: pth.relative_to(T.ROOT).as_posix()
    sha_before = {rel(pth): sha256(pth) for pth in caches + others}
    log(f"  {len(caches)} source caches + {len(others)} other inputs present and hashed")

    offline_nltk()
    splits = {k: T.load_split(k) for k in ("train", *SPLITS)}  # as explore4 final (held-out labels: checks only)
    for k in SPLITS:
        require(np.array_equal(splits[k]["trackID"].to_numpy(), E4.load_unlabelled(k)["trackID"].to_numpy()),
                f"{k}: label-merged rows are not in features-file order")
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}
    feats = E4.build_feats(splits["train"], {k: splits[k] for k in SPLITS}, "train", groups)
    ctx = E4.Context("train", feats, y["train"], SPLITS, groups, True)  # cache-only: a miss raises, never trains

    log("held-out probabilities (explore4 final: Context.heldout)")
    p = {"C": ctx.heldout(E4.Cfg(), name="C")}
    ref = E.fit_stack(ctx.run, ctx.variant, E4.EXTRA)
    fit_stack_diff = max(float(np.abs(p["C"][k] - ref[k]).max()) for k in ref)
    p[C4_NAME] = ctx.heldout(E4.cfg_of(C4_NAME), name=C4_NAME)
    failures = [] if fit_stack_diff < 1e-9 else [f"C3 held-out differs from explore.fit_stack by {fit_stack_diff}"]

    checks: dict = {"C3_heldout_vs_fit_stack_max_abs_diff": fit_stack_diff, "held_out": {}}
    for name, pp in p.items():
        got = {"valid_acc": round(accuracy_score(y["valid"], pp["valid"].argmax(1)), 4),
               "test_acc": round(accuracy_score(y["test"], pp["test"].argmax(1)), 4),
               "test_macro_f1": round(f1_score(y["test"], pp["test"].argmax(1), average="macro"), 4)}
        want = {k: rec["held_out"][name][k] for k in got}
        checks["held_out"][name] = {"reproduced": got, "recorded": want, "match": got == want}
        log(f"  {name:<3s} reproduced {got}  recorded {want}  match={got == want}")
        if got != want:
            failures.append(f"{name} held-out {got} != recorded {want}")

    ok4, ok3 = p[C4_NAME]["test"].argmax(1) == y["test"], p["C"]["test"].argmax(1) == y["test"]
    v1 = pd.read_csv(V1_PRED)
    require(np.array_equal(v1["trackID"].to_numpy(), splits["test"]["trackID"].to_numpy()), "v1 predictions misaligned")
    ok_v1 = (v1["genre"] == v1["predicted"]).to_numpy()
    got = {"test_ci95": E.ci95(ok4), "mcnemar_vs_v1": E4.mcnemar(ok_v1, ok4), "mcnemar_vs_C3": E4.mcnemar(ok3, ok4)}
    want = {k: rec["summary"][k] for k in got}
    checks["per_song_summary"] = {"reproduced": got, "recorded": want, "match": got == want}
    log(f"  per-song summary (CI, McNemar vs v1 / C3) match={got == want}: {got}")
    if got != want:
        failures.append(f"per-song summary {got} != recorded {want}")

    log("train OOF probabilities (per repeat: the selection-time nested stacker CV; then averaged over repeats)")
    oof, checks["repeated_cv"] = {}, {}
    for name, cfg in (("C", E4.Cfg()), (C4_NAME, E4.cfg_of(C4_NAME))):
        outs = [ctx.score(cfg, r, name=name) for r in range(E.N_REPEATS)]
        s = [float(o[0]) for o in outs]
        diff = float(np.abs(np.subtract(s, gpu["repeated_cv"][name])).max())
        checks["repeated_cv"][name] = {"reproduced": s, "recorded": gpu["repeated_cv"][name], "max_abs_diff": diff}
        log(f"  {name:<3s} per-repeat balanced acc max |diff| vs recorded = {diff:.3g}")
        if diff > 1e-12:
            failures.append(f"{name} repeated-CV scores differ from the gpu stage by {diff}")
        oof[name] = np.mean([o[1] for o in outs], 0)

    sha_after = {rel(pth): sha256(pth) for pth in caches + others}
    if sha_after != sha_before:
        failures.append("an input file changed during the run")
    if failures:
        raise SystemExit("reproduction FAILED, nothing saved:\n  " + "\n  ".join(failures))

    am = lambda k: np.ascontiguousarray(feats[k]["num"][:, :E.N_AUDIO_META], np.float32)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "script_sha256": sha256(Path(__file__)),
            "prereg_sha256": sha256(PREREG), "device": T.DEVICE, "control": E4.control_label(groups),
            "C4": f"C3 + {C4_NAME}", "components_C3": ctx.model_names(),
            "components_C4": ctx.model_names() + [f"r4_moe (train_r4_moe_r*)"],
            "code_path": "explore4.Context.heldout (= explore.fit_stack for C3, asserted) on cache-only runners; "
                         "train OOF = explore4.Context.score per repeat (StratifiedKFold(5, shuffle, 100+r) "
                         "stacker CV on that repeat's base OOF), averaged over the 5 repeats",
            "features": f"X_* = feats[split]['num'][:, :{E.N_AUDIO_META}] (quantile transform fitted on train)",
            "source_caches_sha256": {rel(pth): sha_before[rel(pth)] for pth in caches},
            "other_inputs_sha256": {rel(pth): sha_before[rel(pth)] for pth in others},
            "checks": checks}
    arrays = {f"trackID_{k}": splits[k]["trackID"].to_numpy(np.int64) for k in ("train", *SPLITS)}
    arrays |= {f"X_{k}": am("pool" if k == "train" else k) for k in ("train", *SPLITS)}
    arrays |= {"classes": np.array([str(c) for c in le.classes_]), "y_train": y["train"].astype(np.int64),
               "p_c4_valid": p[C4_NAME]["valid"], "p_c4_test": p[C4_NAME]["test"],
               "p_c3_valid": p["C"]["valid"], "p_c3_test": p["C"]["test"],
               "p_c4_oof_train": oof[C4_NAME], "meta_json": np.array(json.dumps(meta, default=jsonable))}
    with open(INPUTS, "xb") as f:
        np.savez(f, **arrays)
    log(f"saved {INPUTS} (sha256 {sha256(INPUTS)})")
    log("reproduction OK")


# ============================================================================= run
def load_inputs() -> tuple[dict, dict]:
    z = np.load(INPUTS, allow_pickle=False)
    inp = {k: z[k] for k in z.files if k != "meta_json"}
    return inp, json.loads(str(z["meta_json"]))


def stage_run() -> None:
    for pth in (RESULTS, STARTED, LOG_PATH, SUMMARY):
        if pth.exists():
            raise SystemExit(f"{pth.name} exists: the analysis runs once (pre-registered); not overwriting")
    if not INPUTS.exists():
        raise SystemExit(f"{INPUTS.name} missing: run `reproduce` first")
    require(T.DEVICE == "cpu", "CUDA must be hidden")
    inp, meta = load_inputs()
    npz_sha, script_sha = sha256(INPUTS), sha256(Path(__file__))
    log(f"error analysis (pre-registered) on {T.DEVICE}; inputs {INPUTS.name} sha256 {npz_sha}; "
        f"script sha256 {script_sha}")
    hashed = {**meta["source_caches_sha256"], **meta["other_inputs_sha256"]}  # repo-relative paths
    changed = [n for n, h in hashed.items() if sha256(T.ROOT / n) != h]
    if changed:
        raise SystemExit(f"inputs changed since `reproduce`: {changed}")
    prereg_now = sha256(PREREG)
    if prereg_now != meta["prereg_sha256"]:
        log(f"  NOTE: pre-registration sha256 differs from the one at reproduce time ({meta['prereg_sha256']})")

    log("A2 typicality t(x): domain classifiers (features only, no labels)")
    typ = {}
    for s in SPLITS:
        typ[s] = typicality(inp["X_train"], inp[f"X_{s}"])
        log(f"  train vs {s}: cross-fitted AUC {typ[s]['domain_auc']:.4f}")

    started = {"started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "inputs_sha256": npz_sha,
               "prereg": str(PREREG.relative_to(T.ROOT)), "prereg_sha256": prereg_now,
               "script": Path(__file__).name, "script_sha256": script_sha}
    with open(STARTED, "x", encoding="utf-8") as f:  # before any valid/test label is read
        f.write(to_json(started))
    open_log_file(LOG_PATH)
    log(f"started marker written: {STARTED.name} {started}")
    try:
        after_marker(inp, meta, typ, started)
    except BaseException:
        log("FAILED after the started marker; traceback:\n" + traceback.format_exc())
        raise


def after_marker(inp: dict, meta: dict, typ: dict, started: dict) -> None:
    """Everything that reads valid/test labels; stage_run logs any failure's traceback and re-raises."""
    log("reading valid/test labels")
    splits = {k: T.load_split(k) for k in ("train", *SPLITS)}
    for k in ("train", *SPLITS):
        require(np.array_equal(splits[k]["trackID"].to_numpy(), inp[f"trackID_{k}"]), f"{k}: rows misaligned")
    le = LabelEncoder().fit(splits["train"]["genre"])
    require([str(c) for c in le.classes_] == [str(c) for c in inp["classes"]], "class order differs from the inputs")
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}
    require(np.array_equal(y["train"], inp["y_train"]), "train labels differ from the inputs")
    rec = meta["checks"]["held_out"]
    for name, key in (("M5", "c4"), ("C", "c3")):
        got = {f"{s}_acc": round(accuracy_score(y[s], inp[f"p_{key}_{s}"].argmax(1)), 4) for s in SPLITS}
        want = {k: rec[name]["recorded"][k] for k in got}
        require(got == want, f"{name}: {got} != recorded {want}")
    log("  recorded C4 / C3 accuracies reproduced from the inputs")
    v1 = pd.read_csv(V1_PRED)
    require(np.array_equal(v1["trackID"].to_numpy(), inp["trackID_test"]), "v1 predictions misaligned")
    v1_test = le.transform(v1["predicted"])
    require(np.array_equal(le.transform(v1["genre"]), y["test"]), "v1 file's true labels differ from the test labels")

    res = analyses(inp, y, v1_test, typ)
    res = {"analysis": "pre-registered error analysis (explanation only, no selection)",
           "preregistration": started["prereg"], "prereg_sha256": started["prereg_sha256"],
           "script_sha256": started["script_sha256"], "started": started["started"],
           "started_marker": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S %z"),
           "inputs": {"npz": INPUTS.name, "npz_sha256": started["inputs_sha256"], "reproduce_checks": meta["checks"],
                      "source_caches_sha256": meta["source_caches_sha256"]},
           "config": {"typicality": {"features": meta["features"], "xgb": {**T.XGB_PARAMS, "n_estimators": DOMAIN_TREES,
                                                                         "tree_method": "hist", "device": "cpu",
                                                                         "n_jobs": XGB_THREADS, "random_state": SEED,
                                                                         "early_stopping": None,
                                                                         "objective": typ["test"]["objective"]},
                                     "cross_fitting": f"StratifiedKFold({DOMAIN_FOLDS}, shuffle=True, random_state={SEED}) "
                                                      "stratified by domain", "t": "1 - P(target | x)"},
                      "n_perm": N_PERM, "n_boot": N_BOOT, "rng": f"np.random.default_rng({SEED}) per test / CI",
                      "coverages_pct": list(COVERAGES), "confidence": "max posterior probability of C4",
                      "logistic": {k: v[0] for k, v in LOGIT_MODELS.items()}, "t_scale_note": T_SCALE_NOTE,
                      "train_oof": meta["code_path"]},
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "pandas": pd.__version__},
           "seconds": round(time.time() - T0, 1), **res}
    js, md = build_outputs(res)  # both complete in memory before either file is created
    for pth in (RESULTS, SUMMARY):
        require(not pth.exists(), f"{pth.name} appeared during the run")
    with open(RESULTS, "x", encoding="utf-8") as f:
        f.write(js)
    log(f"saved {RESULTS}")
    with open(SUMMARY, "x", encoding="utf-8") as f:
        f.write(md)
    log(f"saved {SUMMARY}")


def build_outputs(res: dict) -> tuple[str, str]:
    """The results JSON (strict: no NaN) and the markdown summary, as strings."""
    return to_json(res), render_summary(res) + "\n"


# ============================================================================= selftest
def synthetic_inputs(rng, n_cls=8, sizes=(1200, 150, 140), d=E.N_AUDIO_META):
    """Synthetic data shaped like the real inputs; held-out splits are shifted in a few feature columns and
    harder (noisier probabilities) for the shifted songs."""
    prior_tr = np.r_[0.21, 0.13, 0.17, 0.04, 0.1, 0.12, 0.1, 0.13]
    inp, y = {"classes": np.array([f"class{i}" for i in range(n_cls - 1)] + [JAZZ])}, {}
    for k, n in zip(("train", "valid", "test"), sizes):
        yk = rng.choice(n_cls, n, p=prior_tr if k == "train" else np.full(n_cls, 1 / n_cls))
        shifted = np.zeros(n, bool) if k == "train" else rng.random(n) < 0.5
        X = rng.normal(size=(n, d)).astype(np.float32)
        X[shifted, :5] += 1.5
        noise = np.where(shifted, 2.5, 1.0)[:, None]
        logits = 2.0 * np.eye(n_cls)[yk] + noise * rng.normal(size=(n, n_cls))
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y[k], inp[f"X_{k}"], inp[f"trackID_{k}"] = yk, X, rng.permutation(10 * n)[:n]
        if k == "train":
            inp["p_c4_oof_train"], inp["y_train"] = p, yk
        else:
            inp[f"p_c4_{k}"] = p
            inp[f"p_c3_{k}"] = np.roll(p, 1, axis=0) * 0.5 + p * 0.5
    v1 = np.where(rng.random(sizes[2]) < 0.5, y["test"], rng.integers(0, n_cls, sizes[2]))
    return inp, y, v1


def stage_selftest() -> None:
    if not __debug__:
        raise SystemExit("selftest relies on assert statements: do not run it with python -O")
    rng = np.random.default_rng(123)
    res: dict = {}
    log("selftest: permutation test")
    # 1a exact enumeration on n=6 (720 permutations) vs the Monte-Carlo p
    t6, c6 = np.arange(6.0), np.array([0, 0, 1, 0, 1, 1])
    rt, rc, den = fast_spearman_parts(t6, c6)
    rho6 = float(rt @ rc / den)
    exact = np.mean([rt @ rc[list(pm)] / den >= rho6 - 1e-12 for pm in itertools.permutations(range(6))])
    mc = spearman_perm_test(t6, c6)
    assert abs(mc["rho"] - rho6) < 1e-12 and abs(mc["p_one_sided"] - exact) < 0.02, (mc, exact)
    res["perm_exact_vs_mc"] = (float(exact), mc["p_one_sided"])
    # 1b perfect association -> no permutation reaches it -> p = 1/(N+1); 1c reversed -> p = 1
    t100 = np.arange(100.0)
    perfect = spearman_perm_test(t100, (t100 >= 50).astype(int))
    assert perfect["p_one_sided"] == 1 / (N_PERM + 1), perfect
    assert spearman_perm_test(t100, (t100 < 50).astype(int))["p_one_sided"] == 1.0
    # 1d agrees with scipy on random data with ties; 1e calibration under the null
    tt = rng.integers(0, 20, 300).astype(float)
    cc = rng.integers(0, 2, 300)
    assert abs(spearman_perm_test(tt, cc, n_perm=10)["rho"] - spearmanr(tt, cc).statistic) < 1e-12
    pv = np.array([spearman_perm_test(rng.normal(size=100), rng.integers(0, 2, 100), n_perm=999, seed=i)["p_one_sided"]
                   for i in range(200)])
    rate = float((pv < 0.05).mean())
    assert 0.01 <= rate <= 0.11, rate
    # 1f power: correctness that truly increases with t
    tp = rng.normal(size=400)
    cp = (rng.random(400) < 1 / (1 + np.exp(-1.0 * tp))).astype(int)
    power_p = spearman_perm_test(tp, cp)["p_one_sided"]
    assert power_p < 0.001, power_p
    res["perm_null_rejection_rate_at_0.05"], res["perm_power_p"] = rate, power_p

    log("selftest: bootstrap")
    x01 = rng.integers(0, 2, 333)
    assert [round(v, 4) for v in boot_ci_mean(x01)] == E.ci95(x01.astype(bool)), "differs from explore.ci95"
    assert np.allclose(boot_ci_mean(np.full(50, 0.7)), 0.7, rtol=0, atol=1e-12)
    cover = np.mean([(lambda ci: ci[0] <= 0.6 <= ci[1])(boot_ci_mean(rng.random(400) < 0.6, n_boot=2000, seed=i))
                     for i in range(200)])
    assert 0.88 <= cover <= 0.99, cover
    res["bootstrap_coverage_nominal_0.95"] = float(cover)

    log("selftest: quintiles, risk-coverage, AURC")
    g = rank_groups(rng.normal(size=428), 5)
    sizes = np.bincount(g)
    assert sizes.max() - sizes.min() <= 1 and sizes.sum() == 428
    gs = rank_groups(np.array([3.0, 1.0, 2.0, 5.0, 4.0]), 5)
    assert gs.tolist() == [2, 0, 1, 4, 3]
    assert rank_groups(np.zeros(4), 2).tolist() == [0, 0, 1, 1]  # ties keep row order
    rc5 = risk_coverage(np.array([5, 4, 3, 2, 1.0]), np.array([1, 1, 0, 1, 0]), coverages=(10, 20, 40, 60, 80, 100))
    assert [p["n_kept"] for p in rc5["points"]] == [1, 1, 2, 3, 4, 5]
    assert np.allclose([p["risk"] for p in rc5["points"]], [0, 0, 0, 1 / 3, 1 / 4, 2 / 5])
    assert abs(rc5["aurc"] - (0 + 0 + 1 / 3 + 1 / 4 + 2 / 5) / 5) < 1e-12
    assert abs(oracle_aurc(np.array([1, 1, 0, 1, 0])) - (0 + 0 + 0 + 1 / 4 + 2 / 5) / 5) < 1e-12
    assert n_kept(10, 450) == 45 and n_kept(10, 428) == 43 and n_kept(20, 428) == 86 and n_kept(100, 428) == 428
    ok_r = rng.random(300) < 0.55
    shuf = np.mean([risk_coverage(rng.random(300), ok_r)["aurc"] for _ in range(400)])
    assert abs(shuf - (1 - ok_r.mean())) < 0.01, (shuf, 1 - ok_r.mean())  # random ordering ~ overall risk
    assert abs(risk_coverage(ok_r.astype(float), ok_r)["aurc"] - oracle_aurc(ok_r)) < 1e-12
    res["aurc_hand_example"] = rc5["aurc"]

    log("selftest: logistic regression")
    n = 20000
    Zs = rng.normal(size=(n, 2))
    beta = np.array([-0.3, 0.8, -0.5])
    ys = (rng.random(n) < 1 / (1 + np.exp(-(beta[0] + Zs @ beta[1:])))).astype(int)
    est, _ = logit_fit(Zs, ys)
    ref_newton = newton_logit(Zs, ys)
    m_inf = LogisticRegression(C=np.inf, tol=1e-8, max_iter=10_000).fit(Zs, ys)
    assert np.abs(est - ref_newton).max() < 1e-4, (est, ref_newton)
    assert np.abs(est - np.r_[m_inf.intercept_, m_inf.coef_[0]]).max() < 1e-6
    assert np.abs(est - beta).max() < 0.06, est
    lc = logistic_with_ci(rng.normal(size=400), rng.random(400), (rng.random(400) < 0.55).astype(int), n_boot=300)
    assert all(v["ci95"][0] <= v["coef"] <= v["ci95"][1] for k in LOGIT_MODELS for v in lc[k]["terms"].values())
    assert not lc["any_fit_hit_iter_cap"] and lc["same_bootstrap_rows_for_both_models"]
    assert np.allclose(pct_rank([3.0, 1.0, 2.0, 2.0]), [1.0, 0.25, 0.625, 0.625])  # average ranks / n
    # covariates that already are percentile ranks: both models coincide, CIs included (same bootstrap rows)
    u_t, u_c = pct_rank(rng.normal(size=300)), pct_rank(rng.normal(size=300))
    lu = logistic_with_ci(u_t, u_c, (rng.random(300) < 0.5 + 0.3 * (u_t - 0.5)).astype(int), n_boot=200)
    for term in ("intercept", "z_t", "z_c"):
        a, b = lu["primary_rank"]["terms"][term], lu["secondary_linear"]["terms"][term]
        assert abs(a["coef"] - b["coef"]) < 1e-9 and np.allclose(a["ci95"], b["ci95"], atol=1e-9), (term, a, b)
    # a skewed, monotone-transformed t: the rank model is invariant, the linear one is not
    t_sk = rng.normal(size=500)
    y_sk = (rng.random(500) < 1 / (1 + np.exp(-t_sk))).astype(int)
    c_sk = rng.random(500)
    l1, l2 = logistic_with_ci(t_sk, c_sk, y_sk, n_boot=50), logistic_with_ci(1 - np.exp(-np.exp(t_sk)), c_sk, y_sk, n_boot=50)
    assert abs(l1["primary_rank"]["terms"]["z_t"]["coef"] - l2["primary_rank"]["terms"]["z_t"]["coef"]) < 1e-9
    assert abs(l1["secondary_linear"]["terms"]["z_t"]["coef"] - l2["secondary_linear"]["terms"]["z_t"]["coef"]) > 1e-3
    global LOGIT_MAX_ITER
    saved_cap = LOGIT_MAX_ITER
    try:  # the cap flag must fire when lbfgs stops at max_iter
        LOGIT_MAX_ITER = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            capped = logistic_with_ci(t_sk, c_sk, y_sk, n_boot=5)
    finally:
        LOGIT_MAX_ITER = saved_cap
    assert capped["any_fit_hit_iter_cap"] and capped["primary_rank"]["bootstrap_fits_hit_iter_cap"] == 5
    try:
        require(False, "selftest")
        raise AssertionError("require did not raise")
    except RuntimeError:
        pass
    res["logit_estimate_vs_truth"] = (est.round(3).tolist(), beta.tolist())

    log("selftest: prior reweighting and confusion pairs")
    pr = prior_reweight(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 0]), np.array([0, 1, 1, 1]),
                        np.array([0, 0, 1, 0]), 2)
    assert np.allclose(pr["reference_recall"], [1.0, 0.5]) and np.allclose(pr["target_prior"], [0.25, 0.75])
    assert abs(pr["expected_accuracy_at_target_prior"] - 0.625) < 1e-12 and abs(pr["reference_accuracy"] - 0.75) < 1e-12
    assert abs(pr["actual_accuracy"] - 0.5) < 1e-12 and abs(pr["prior_part"] + 0.125) < 1e-12
    assert abs(pr["beyond_prior_part"] + 0.125) < 1e-12 and abs(pr["prior_part"] + pr["beyond_prior_part"] - pr["total_gap"]) < 1e-12
    acc_by_class = np.array([0.9, 0.6, 0.3])  # same class-conditional accuracy in both domains, different priors
    sim = lambda yv: np.where(rng.random(len(yv)) < acc_by_class[yv], yv, (yv + 1) % 3)
    y_a, y_b = rng.choice(3, 200_000, p=[0.6, 0.3, 0.1]), rng.choice(3, 200_000, p=[0.1, 0.3, 0.6])
    prs = prior_reweight(y_a, sim(y_a), y_b, sim(y_b), 3)
    assert abs(prs["beyond_prior_part"]) < 0.005 and abs(prs["expected_accuracy_at_target_prior"] - 0.45) < 0.005, prs
    res["prior_shift_only_beyond_prior_part"] = prs["beyond_prior_part"]
    cm = np.array([[5, 3, 1], [0, 4, 3], [2, 3, 6]])
    tp_ = top_pairs(cm, ["a", "b", "c"], 3)
    assert [(p["true"], p["predicted"], p["count"]) for p in tp_] == [("a", "b", 3), ("b", "c", 3), ("c", "b", 3)]
    assert abs(tp_[0]["share_of_true_class"] - 3 / 9) < 1e-12
    pc = per_class_table(np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 0]), ["a", "b", "c"])
    assert pc["per_class"]["b"]["precision"] == 2 / 3 and pc["per_class"]["c"]["recall"] == 0.0
    assert pc["confusion"]["row_normalised"][0] == [0.5, 0.5, 0.0]
    assert h1_verdict(0.01, 0.2)["wording_zh"] == "部分支持" and h1_verdict(0.2, 0.3)["n_splits_significant"] == 0
    assert h1_verdict(0.049, 0.001)["wording_zh"] == H1_WORDING[2][0] and h1_verdict(0.05, 0.05)["n_splits_significant"] == 0

    log("selftest: domain classifier (synthetic shift / no shift)")
    Xa = rng.normal(size=(1500, 12)).astype(np.float32)
    Xb = rng.normal(size=(300, 12)).astype(np.float32)
    sh = np.arange(300) < 150
    Xb[sh, :3] += 1.5
    ty = typicality(Xa, Xb)
    assert ty["t_target"][sh].mean() < ty["t_target"][~sh].mean() and ty["domain_auc"] > 0.6, ty["domain_auc"]
    ty0 = typicality(Xa, rng.normal(size=(300, 12)).astype(np.float32))
    assert 0.4 < ty0["domain_auc"] < 0.6, ty0["domain_auc"]
    assert ty["objective"] == "binary:logistic"
    res["domain_auc_shift_vs_none"] = (ty["domain_auc"], ty0["domain_auc"])

    log("selftest: dry run of A1-A5 + JSON + summary on synthetic data (reduced permutations / bootstrap)")
    inp, ys_, v1 = synthetic_inputs(rng)
    typ = {s: typicality(inp["X_train"], inp[f"X_{s}"]) for s in SPLITS}
    out = analyses(inp, ys_, v1, typ, n_perm=500, n_boot=200)
    out = {"inputs": {"npz_sha256": "0" * 64}, "finished": "selftest", **out}
    js, md = build_outputs(out)
    back = json.loads(js)
    assert "A5 jazz" in md and back["A2"]["H1_verdict"]["wording_zh"] in [w[0] for w in H1_WORDING.values()]
    assert "primary: rank covariates" in md and "lbfgs iteration cap" in md and back["A2"]["t_scale_note"]
    assert back["per_song"]["test"]["trackID"] == inp["trackID_test"].tolist()
    assert set(back["A2"]["test"]["logistic"]) >= set(LOGIT_MODELS) and back["A2"]["lbfgs_any_fit_hit_iter_cap"] is False
    # the synthetic held-out songs that are shifted are harder, so H1 should be detected there
    assert out["A2"]["test"]["H1"]["rho"] > 0 and out["A2"]["valid"]["H1"]["rho"] > 0, out["A2"]["test"]["H1"]
    res["dry_run_H1"] = {s: (round(out["A2"][s]["H1"]["rho"], 3), out["A2"][s]["H1"]["p_one_sided"]) for s in SPLITS}

    log("selftest: timing at the real sizes (synthetic data) for the runtime estimate of `run`")
    t = {}
    Xr = rng.normal(size=(7678 + 450, E.N_AUDIO_META)).astype(np.float32)
    dr = np.r_[np.zeros(7678, int), np.ones(450, int)]
    t0 = time.time()
    tr = next(StratifiedKFold(5, shuffle=True, random_state=0).split(Xr, dr))[0]
    xgb.XGBClassifier(**T.XGB_PARAMS, n_estimators=DOMAIN_TREES, tree_method="hist", device="cpu",
                      n_jobs=XGB_THREADS, random_state=0).fit(Xr[tr], dr[tr])
    t["domain (10 fits)"] = 10 * (time.time() - t0)
    t0 = time.time()
    spearman_perm_test(rng.normal(size=450), rng.integers(0, 2, 450))
    t["permutation tests (2)"] = 2 * (time.time() - t0)
    t0 = time.time()
    logistic_with_ci(rng.normal(size=450), rng.random(450), (rng.random(450) < 0.6).astype(int), n_boot=300)
    t["logistic bootstrap (2 splits x 2 models x 10,000)"] = 2 * (time.time() - t0) * N_BOOT / 300
    t0 = time.time()
    for _ in range(12):
        boot_ci_mean(rng.random(90) < 0.5)
    t["quintile CIs (10)"] = (time.time() - t0) * 10 / 12
    res["estimated_run_seconds"] = {k: round(v, 1) for k, v in t.items()}
    res["estimated_run_total_min"] = round((sum(t.values()) + 30) / 60, 1)  # + ~30 s loading / hashing / labels
    log(f"selftest OK: {json.dumps(res, default=jsonable, ensure_ascii=False)}")


def main():
    ap = argparse.ArgumentParser(description="Pre-registered error analysis (docs/preregistration_analysis.md)")
    ap.add_argument("command", choices=("selftest", "reproduce", "run"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the H1 wording is Chinese; redirected logs stay UTF-8
    {"selftest": stage_selftest, "reproduce": stage_reproduce, "run": stage_run}[args.command]()


if __name__ == "__main__":
    main()
