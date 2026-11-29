"""Transductive track: methods, stage-0/1 drivers, final report and self-test (docs/preregistration_transductive.md §5).

Stage 0 (GPU) trains the track's OWN clean base models for T0's components (§5.13 item 1): early stopping uses an
inner split of each fold's training rows, never the fold's held-out rows. It writes
  tloco_<model>_r0_folds.npz   LOCO OOF (folds identical to explore3's LOCO)
  tr0_<model>_r0_folds.npz     repeat-0 OOF + per-fold valid/test (+ T4-matched) predictions, with trackIDs
  outputs/tloco_reference.json T0's pooled LOCO balanced accuracy on those files (+ sha256 of every file)
Level-2 models (xgb_stack_*, tabpfn) get per-fold text_oof for target rows (§5.13 item 2).
T0 = S* + round-3 groups (§5.16): T0 = S* + qemb, i.e. text_lr, xgb_audio, mlp_r3_qemb (num + qemb_std + text),
xgb_stack_r3_qemb (raw + qemb_raw + text_oof), tabm, tabpfn. The groups default to outputs/explore3_results.json
summary.selected; `--t0-groups` with no value gives S*. qemb = the cached round-3 Qwen3 embeddings (r3_qemb.npz, read
only) through explore3's PCA-64 / StandardScaler fitted on train only; llm / km / em are not supported here.

Stage 1 (CPU) refits only the stacker on the stage-0 predictions:
  T0    S*-style LR stacker (class_weight="balanced")                                   baseline
  T1    BCTS calibration on nested source OOF + EM prior correction                    Saerens 2002, Alexandari 2020
  T2s   stacker trained with domain-classifier importance weights in z-space          Bickel 2009, Ionides 2008
  T3s   stacker trained with k-means cluster-ratio importance weights in z-space      Cortes 2008
  T1+W  T1 on top of the best single weighting method W
Selection metric: target accuracy (LOCO with its natural class mix; valid); balanced accuracy is secondary.
Matched structure: source z = repeat-0 OOF (one model per row); target row i = repeat-0 fold model (i mod 5).
T4 is report-only (exploratory), computed once in `final`.

Stage 2 (GPU) runs only the stage-2 methods stage 1 flagged; only T5 is implemented (T2 / T3 were not flagged):
  T5    self-training (§5.7): CBST pseudo-labels (top 20% per predicted class of T0's target predictions, 1 round,
        weight 1); the 6 base models retrain per fold on training rows + pseudo-labelled target rows with stage 0's
        recipe (pseudo rows never in an early-stopping set); T0's stacker. LOCO + valid only, writing
        t5loco_* / t5r0_* fold files and outputs/transductive_stage2.json. Readings of §5.7: §5.17.
  The test split is not touched in stage 2: if `final` selects T5 it pseudo-labels test and retrains (t5te_*).

Run (Git Bash, from the repo root):
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py selftest --scratch DIR   # synthetic only
  uv run --group explore python transductive.py stage0           # GPU, after finalisation (T0 from explore3_results)
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py stage1   # same T0 default as stage0
  uv run --group explore python transductive.py stage2           # GPU; T0 = stage 1's; --resume after a crash
  uv run --group explore python transductive.py final            # once; GPU only if T5 is selected
stage0/1/2/final refuse to run while the pre-registration's status line is still a draft, and refuse to overwrite.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest, ks_2samp, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (GroupKFold, RepeatedStratifiedKFold, ShuffleSplit, StratifiedKFold,
                                     StratifiedShuffleSplit, cross_val_predict)
from sklearn.preprocessing import LabelEncoder, QuantileTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
PREREG = ROOT / "docs" / "preregistration_transductive.md"
CACHE = ROOT / "outputs" / "cache" / "explore"
S_STAR = ("text_lr", "xgb_audio", "mlp_F0", "xgb_stack_F0", "tabm", "tabpfn")  # explore.Runner.components order
ROUND3_RESULTS = ROOT / "outputs" / "explore3_results.json"  # summary.selected = the registered T0 (§5.16)
SUPPORTED_GROUPS = ("qemb",)                  # round-3 groups stage 0 can add to S* (llm / km / em are not built)
QEMB_PCA = 64                                 # = explore3.add_round3_features
TAG_LOCO, TAG_R0 = "tloco", "tr0"
MATCHED_REPEAT = 0
R0_EVALS = ("valid", "test", "valid_t4", "test_t4")

# ---- pre-registered hyper-parameters (§5, §5.12, §5.13), fixed before any result, including the self-test ----
STACK_C, STACK_MAX_ITER = 0.05, 5000          # = S* stacker
PROB_FLOOR = 1e-6                             # = train.stack_features
CAL_FOLDS, CAL_SEED = 5, 100                  # nested source OOF for BCTS (= stack_cv_score, r=0)
EM_TOL, EM_MAX_ITER = 1e-8, 10_000
DOMAIN_C, DOMAIN_FOLDS, DOMAIN_SEED = 1.0, 5, 0
CLUSTER_K, CLUSTER_ALPHA = 10, 1.0
LOCO_K, LOCO_FOLDS = 10, 5                    # = round 3 LOCO definition
INNER_TEST_SIZE, INNER_SEED = 0.15, 0         # stage-0 inner early-stopping split
T4_MAX_QUANTILES = 1000                       # = train.build_features; capped at n on the target
T5_PORTION, T5_PSEUDO_WEIGHT = 0.2, 1.0
T5_MIN_PRECISION = 0.80                       # stage-2 screening condition for T5
WEIGHTING = ("T2s", "T3s", "T2", "T3")
STAGE2_ANALOGUE = {"T2": "T2s", "T3": "T3s"}  # a stage-2 method must also beat its stage-1 version
EXPLORATORY = ("T4",)                         # report-only, never selected or combined
STAGE2_IMPLEMENTED = ("T5",)                  # T2 / T3 (not flagged by stage 1) have no stage-2 code
T5_TAGS = {"loco": "t5loco", "valid": "t5r0", "test": "t5te"}  # T5 fold files: <tag>_<model>_r0_folds.npz


# ============================================================================= shared pieces
FIT_LOG = {"lr_fits": 0, "lr_not_converged": 0,           # stacker / BCTS-side LRs (explicit, because importing
           "text_lr_fits": 0, "text_lr_not_converged": 0}  # explore silences all warnings); text_lr base model
XGB_ES_LOG: list[int] = []  # best_iteration of every inner-early-stopped XGB fit (stage-2 convergence record)


def _fit_lr(model: LogisticRegression, X, y, key: str = "lr", **kw) -> LogisticRegression:
    model.fit(X, y, **kw)
    FIT_LOG[f"{key}_fits"] += 1
    if (np.atleast_1d(model.n_iter_) >= model.max_iter).any():
        FIT_LOG[f"{key}_not_converged"] += 1
    return model


def close(a, b, tol: float) -> bool:
    """NaN-safe |a - b| <= tol."""
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, text: str) -> None:
    """Exclusive create: never silently overwrite a result file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def stack_features(probs: list[np.ndarray]) -> np.ndarray:
    """Same as train.stack_features (copied so the self-test core does not import torch)."""
    return np.hstack([np.log(np.clip(p, PROB_FLOOR, 1)) for p in probs])


def balanced_acc(y, p) -> float:
    """Same as train.balanced_acc: classes absent from y do not count."""
    return float(accuracy_score(y, p.argmax(1), sample_weight=compute_sample_weight("balanced", y)))


def acc(y, p) -> float:
    return float(accuracy_score(y, p.argmax(1)))


def stacker_weights(y: np.ndarray, w: np.ndarray, n_cls: int) -> np.ndarray:
    """Importance weight x class re-balancing on the weighted distribution, scaled to sum n.

    With w == 1 this is exactly sklearn's class_weight="balanced" (n / (K * n_k)), so C keeps its meaning.
    The re-balancing is kept on purpose (§5.13 item 4): W corrects p(x) at fixed class balance, T1 corrects priors."""
    w = np.asarray(w, dtype=float)
    per_class = np.bincount(y, weights=w, minlength=n_cls)
    if (per_class <= 0).any():
        raise ValueError("every class needs positive total weight in the source")
    s = w * (w.sum() / (n_cls * per_class))[y]
    return s * (len(y) / s.sum())


def fit_stacker(Z, y, n_cls, w=None) -> LogisticRegression:
    if w is None:  # T0, bit-for-bit the S* stacker
        return _fit_lr(LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced"), Z, y)
    return _fit_lr(LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER), Z, y,
                   sample_weight=stacker_weights(y, w, n_cls))


def stacker_proba(model: LogisticRegression, Z, n_cls) -> np.ndarray:
    if list(model.classes_) != list(range(n_cls)):
        raise ValueError(f"source lacks classes: {model.classes_}")
    return model.predict_proba(Z)


def stacker_oof(Z, y, n_cls, w=None) -> np.ndarray:
    """Nested source OOF of the (optionally weighted) stacker: the BCTS calibration data."""
    oof = np.zeros((len(y), n_cls))
    for tr, va in StratifiedKFold(CAL_FOLDS, shuffle=True, random_state=CAL_SEED).split(Z, y):
        model = fit_stacker(Z[tr], y[tr], n_cls, None if w is None else w[tr])
        oof[va] = stacker_proba(model, Z[va], n_cls)
    return oof


def pooled_t0(Z, y, folds, n_cls) -> float:
    """T0's pooled LOCO balanced accuracy (= explore3.loco_score's stacker on these OOFs)."""
    P = np.zeros((len(y), n_cls))
    for tr, te in folds:
        P[te] = stacker_proba(fit_stacker(Z[tr], y[tr], n_cls), Z[te], n_cls)
    return balanced_acc(y, P)


# ============================================================================= folds and the per-fold prediction format
def repeat0_folds(y) -> list:
    """= explore.repeat_folds(y)[0] (RepeatedStratifiedKFold(5, 5, random_state=42), first repeat)."""
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(np.zeros(len(y)), y))[:5]


def loco_folds(cid: np.ndarray) -> list:
    return list(GroupKFold(LOCO_FOLDS).split(np.zeros(len(cid)), groups=cid))


def fold_ids(folds, n: int) -> np.ndarray:
    fid = np.full(n, -1)
    for f, (_, va) in enumerate(folds):
        fid[va] = f
    return fid


def folds_from_ids(fid: np.ndarray) -> list:
    return [(np.flatnonzero(fid != f), np.flatnonzero(fid == f)) for f in range(int(fid.max()) + 1)]


def _n_rows(e) -> int:
    return e["num"].shape[0] if isinstance(e, dict) else len(e)


def run_cv_keep_folds(fit_fn, X, y, evals: dict, folds: list, n_cls: int | None = None, fold_inputs=None):
    """CV loop whose fit_fn contract is train.run_cv's: fit_fn(X, y, tr, va, evals) -> (p_va, {split: p}).

    Unlike run_cv it returns (oof, ev_mean, ev_folds {split: (n_folds, n, K)}, train_fold_id); ev_mean is accumulated
    exactly as run_cv does, so it is bit-identical to run_cv's output. fold_inputs {split: {key: (n_folds, n, d)}}
    replaces an eval split's feature per fold (fold f sees slice f): used for level-2 text_oof (§5.13 item 2)."""
    n_cls = n_cls or int(y.max()) + 1
    oof, fid = np.zeros((len(y), n_cls)), np.full(len(y), -1)
    ev_mean = {k: np.zeros((_n_rows(e), n_cls)) for k, e in evals.items()}
    ev_folds = {k: np.zeros((len(folds), _n_rows(e), n_cls)) for k, e in evals.items()}
    for f, (tr, va) in enumerate(folds):
        ev_f = evals if not fold_inputs else {
            k: {**e, **{key: a[f] for key, a in fold_inputs.get(k, {}).items()}} for k, e in evals.items()}
        p_va, p_ev = fit_fn(X, y, tr, va, ev_f)
        oof[va], fid[va] = p_va, f
        for k in ev_mean:
            ev_folds[k][f] = p_ev[k]
            ev_mean[k] += p_ev[k] / len(folds)
    return oof, ev_mean, ev_folds, fid


def fold_file(cache: Path, tag: str, name: str, r: int) -> Path:
    """<tag>_<model>_r<r>_folds.npz next to the usual caches."""
    return cache / f"{tag}_{name}_r{r}_folds.npz"


def save_fold_predictions(target, oof, fold_id, ev_folds: dict, t4_folds: dict | None = None,
                          track_ids: dict | None = None, extra_arrays: dict | None = None) -> None:
    """Keys: oof (n_train, K); train_fold_id (n_train,); <split>_folds (n_folds, n_split, K);
    optional <split>_t4_folds (same fold models on T4-matched target features); optional <split>_trackID;
    optional provenance arrays (stage 2: the T5 pseudo-labels). A path target is created exclusively (never overwritten)."""
    n_folds = int(fold_id.max()) + 1
    if fold_id.min() < 0 or oof.shape[0] != len(fold_id):
        raise ValueError("every train row needs exactly one held-out fold")
    arrays = {"oof": oof, "train_fold_id": fold_id}
    for suffix, d in (("_folds", ev_folds), ("_t4_folds", t4_folds or {})):
        for split, a in d.items():
            if a.ndim != 3 or a.shape[0] != n_folds or a.shape[2] != oof.shape[1]:
                raise ValueError(f"{split}{suffix} must be (n_folds={n_folds}, n_{split}, K={oof.shape[1]})")
            arrays[f"{split}{suffix}"] = a
    for split, ids in (track_ids or {}).items():
        arrays[f"{split}_trackID"] = np.asarray(ids).astype(str)
    for name, a in (extra_arrays or {}).items():
        if name in arrays or name.endswith(("_folds", "_trackID")):
            raise ValueError(f"provenance array name {name!r} collides with the fold-prediction keys")
        arrays[name] = np.asarray(a)
    if isinstance(target, (str, Path)):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as fh:  # FileExistsError instead of a silent overwrite
            np.savez(fh, **arrays)
    else:
        np.savez(target, **arrays)


def load_fold_predictions(source, keys: tuple[str, ...]) -> dict:
    if isinstance(source, Path) and not source.exists():
        raise SystemExit(f"missing {source.name}: written by `transductive.py stage0` (GPU, §5.13); "
                         "stage 1 / final never train base models")
    with np.load(source, allow_pickle=False) as z:
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise SystemExit(f"{getattr(source, 'name', 'fold file')} lacks {missing}")
        return {k: z[k] for k in keys}


def matched_target(split_folds: np.ndarray) -> np.ndarray:
    """Target row i takes the prediction of fold model (i mod n_folds): one model per row, like the source OOF."""
    n_folds, n = split_folds.shape[:2]
    return split_folds[np.arange(n) % n_folds, np.arange(n)]


# ============================================================================= T1: BCTS + EM
def fit_bcts(logp: np.ndarray, y: np.ndarray, w=None) -> tuple[float, np.ndarray, dict]:
    """Bias-corrected temperature scaling: q = softmax(logp / T + b), b_0 = 0, minimising (weighted) NLL."""
    n, k = logp.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype=float) / np.mean(w)
    onehot = np.eye(k)[y]

    def nll(params):
        a = logp * np.exp(-params[0]) + np.r_[0.0, params[1:]]
        lse = logsumexp(a, axis=1)
        r = w[:, None] * (np.exp(a - lse[:, None]) - onehot) / n  # d NLL / d a
        grad_t = -np.sum(r * logp) * np.exp(-params[0])
        return np.sum(w * (lse - a[np.arange(n), y])) / n, np.r_[grad_t, r.sum(0)[1:]]

    res = minimize(nll, np.zeros(k), jac=True, method="L-BFGS-B",
                   options={"maxiter": 10_000, "gtol": 1e-10, "ftol": 1e-14})
    info = {"bcts_success": bool(res.success), "bcts_grad_max": float(np.abs(res.jac).max()), "bcts_nit": int(res.nit)}
    return float(np.exp(res.x[0])), np.r_[0.0, res.x[1:]], info


def bcts_apply(logp, temperature, b) -> np.ndarray:
    return softmax(logp / temperature + b, axis=1)


def em_prior(q: np.ndarray, pi_s: np.ndarray, tol=EM_TOL, max_iter=EM_MAX_ITER):
    """Saerens et al. (2002) EM: re-estimate the target prior from calibrated posteriors q (made under pi_s)."""
    ratio = q / pi_s
    pi = pi_s.copy()
    for it in range(1, max_iter + 1):
        post = ratio * pi
        post /= post.sum(1, keepdims=True)
        new = post.mean(0)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    post = ratio * pi
    return pi, post / post.sum(1, keepdims=True), it


def t1_adapt(p_src_oof, y_src, p_tgt, w_src=None) -> tuple[np.ndarray, dict]:
    """BCTS fitted on nested source OOF, pi_s = mean calibrated source probability (Alexandari Lemma A), then EM."""
    lo_s, lo_t = np.log(np.clip(p_src_oof, 1e-12, 1)), np.log(np.clip(p_tgt, 1e-12, 1))
    temperature, b, info = fit_bcts(lo_s, y_src, w_src)
    pi_s = np.average(bcts_apply(lo_s, temperature, b), axis=0, weights=w_src)
    pi_t, post, it = em_prior(bcts_apply(lo_t, temperature, b), pi_s)
    return post, {"temperature": temperature, "pi_source": pi_s.tolist(), "pi_target": pi_t.tolist(), "em_iter": it,
                  "em_converged": it < EM_MAX_ITER, **info}


# ============================================================================= T2s / T3s: importance weights
def finalize_weights(log_w: np.ndarray) -> tuple[np.ndarray, dict]:
    """Self-normalise to mean 1, truncate at sqrt(n) * mean (Ionides 2008), renormalise to mean 1."""
    log_w = np.asarray(log_w, dtype=float)
    w = np.exp(log_w - logsumexp(log_w) + np.log(len(log_w)))  # mean 1, computed in log space (no overflow)
    cap = np.sqrt(len(w))
    truncated = float((w > cap).mean())
    w = np.minimum(w, cap)
    w /= w.mean()
    return w, {"ess": float(w.sum() ** 2 / (w ** 2).sum()), "max_weight": float(w.max()), "truncated_frac": truncated}


def domain_weights(Zs, Zt) -> tuple[np.ndarray, dict]:
    """T2s: cross-fitted LR source-vs-target classifier on standardised z; w = P(t|z) / P(s|z)."""
    Z = StandardScaler().fit_transform(np.vstack([Zs, Zt]))
    d = np.r_[np.zeros(len(Zs), int), np.ones(len(Zt), int)]
    logit = np.zeros(len(d))
    for tr, va in StratifiedKFold(DOMAIN_FOLDS, shuffle=True, random_state=DOMAIN_SEED).split(Z, d):
        logit[va] = _fit_lr(LogisticRegression(C=DOMAIN_C, max_iter=5000), Z[tr], d[tr]).decision_function(Z[va])
    w, diag = finalize_weights(logit[:len(Zs)])
    diag["domain_auc"] = float(roc_auc_score(d, logit))
    return w, diag


def cluster_weights(Zs, Zt) -> tuple[np.ndarray, dict]:
    """T3s: k-means on standardised source+target z; w = Laplace-smoothed target/source share of the cluster."""
    Z = StandardScaler().fit_transform(np.vstack([Zs, Zt]))
    lab = KMeans(CLUSTER_K, n_init=10, random_state=0).fit_predict(Z)
    ns = np.bincount(lab[:len(Zs)], minlength=CLUSTER_K)
    nt = np.bincount(lab[len(Zs):], minlength=CLUSTER_K)
    a = CLUSTER_ALPHA
    ratio = ((nt + a) / (len(Zt) + CLUSTER_K * a)) / ((ns + a) / (len(Zs) + CLUSTER_K * a))
    w, diag = finalize_weights(np.log(ratio[lab[:len(Zs)]]))
    diag["target_per_cluster"] = nt.tolist()
    return w, diag


# ============================================================================= one (source, target) pair
def adapt(Zs, ys, Zt, n_cls) -> tuple[dict, dict, dict]:
    """Every single stage-1 method for one target. Target labels are never an input."""
    preds, diag = {}, {}
    preds["T0"] = stacker_proba(fit_stacker(Zs, ys, n_cls), Zt, n_cls)
    preds["T1"], diag["T1"] = t1_adapt(stacker_oof(Zs, ys, n_cls), ys, preds["T0"])
    weights = {"T2s": domain_weights(Zs, Zt), "T3s": cluster_weights(Zs, Zt)}
    for name, (w, d) in weights.items():
        preds[name] = stacker_proba(fit_stacker(Zs, ys, n_cls, w), Zt, n_cls)
        diag[name] = d
    return preds, diag, {k: v[0] for k, v in weights.items()}


def adapt_combo(Zs, ys, p_weighted_tgt, n_cls, w) -> tuple[np.ndarray, dict]:
    """T1 + W: BCTS on the weighted stacker's nested OOF (importance-weighted NLL), then EM."""
    return t1_adapt(stacker_oof(Zs, ys, n_cls, w), ys, p_weighted_tgt, w)


# ============================================================================= T4 / T5 helpers
def t4_quantile_match(X_src: np.ndarray, X_tgt: np.ndarray) -> np.ndarray:
    """Per-column marginal matching x' = F_s^-1(F_t(x)); F_t is fitted on the target split only."""
    qs = QuantileTransformer(n_quantiles=min(T4_MAX_QUANTILES, len(X_src)), output_distribution="uniform",
                             random_state=0).fit(X_src)
    qt = QuantileTransformer(n_quantiles=min(T4_MAX_QUANTILES, len(X_tgt)), output_distribution="uniform",
                             random_state=0).fit(X_tgt)
    return qs.inverse_transform(qt.transform(X_tgt))


def add_t4_feats(feats: dict, splits: dict, num_cols: list[str], n_audio: int) -> None:
    """feats['<split>_t4']: copies of valid/test whose first n_audio num/raw columns are T4-matched to train.
    Only the held-out splits that were loaded are done (stage 2 loads train + valid only)."""
    src = splits["train"][num_cols].to_numpy(np.float64)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0).fit(src)  # = build_features
    for h in (h for h in ("valid", "test") if h in splits):
        xm = t4_quantile_match(src, splits[h][num_cols].to_numpy(np.float64))
        d = dict(feats[h])
        d["num"], d["raw"] = d["num"].copy(), d["raw"].copy()
        d["num"][:, :n_audio], d["raw"][:, :n_audio] = qt.transform(xm), xm
        feats[f"{h}_t4"] = d


def t5_select(proba: np.ndarray, portion: float = T5_PORTION) -> tuple[np.ndarray, np.ndarray]:
    """CBST-style selection: the ceil(portion * n_k) most confident rows within each predicted class k."""
    pred, conf = proba.argmax(1), proba.max(1)
    chosen = []
    for k in np.unique(pred):
        rows = np.flatnonzero(pred == k)
        chosen.append(rows[np.argsort(-conf[rows], kind="stable")[:int(np.ceil(portion * len(rows)))]])
    idx = np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)
    return idx, pred[idx]


# ============================================================================= T0 = S* + round-3 groups (§5.16)
def variant_name(groups) -> str:
    """= explore3.vname (copied so stage 1 / final need no torch): () -> 'F0', ('qemb',) -> 'r3_qemb'."""
    return "F0" if not groups else "r3_" + "+".join(groups)


def t0_components(groups) -> tuple[str, ...]:
    """T0's base models in explore.Runner.components order; only mlp / xgb_stack take the round-3 groups."""
    v = variant_name(groups)
    return ("text_lr", "xgb_audio", f"mlp_{v}", f"xgb_stack_{v}", "tabm", "tabpfn")


def is_level2(component: str) -> bool:
    """Consumes text_lr's predictions as the text_oof feature."""
    return component == "tabpfn" or component.startswith("xgb_stack_")


def check_groups(groups) -> tuple[str, ...]:
    groups = tuple(groups)
    bad = [g for g in groups if g not in SUPPORTED_GROUPS]
    if bad or len(set(groups)) != len(groups):
        raise SystemExit(f"T0 groups {list(groups)}: stage 0 supports S* plus {list(SUPPORTED_GROUPS)} only, each once "
                         "(llm / km / em would need their round-3 features, which this script does not build)")
    return groups


def parse_selection(selected: str) -> tuple[str, ...]:
    """explore3_results.json summary.selected ('S*' or 'S*+g1+...') -> round-3 groups."""
    parts = str(selected).split("+")
    if parts[0] != "S*" or not all(parts[1:]):
        raise SystemExit(f"unexpected round-3 selection {selected!r}")
    return tuple(parts[1:])


def registered_t0_groups(path: Path = ROUND3_RESULTS) -> tuple[str, ...]:
    if not path.exists():
        raise SystemExit(f"missing {path.name} (round 3's result); pass --t0-groups explicitly")
    return parse_selection(json.loads(path.read_text(encoding="utf-8"))["summary"]["selected"])


def group_cache_files(cache: Path, groups) -> list[Path]:
    """Per-song round-3 arrays, built on the GPU by explore3.song_features; stage 0 only reads them."""
    return [cache / f"r3_{g}.npz" for g in groups]


def read_group_caches(cache: Path, groups, n_rows: dict[str, int]) -> dict[str, dict[str, np.ndarray]]:
    """{group: {'pool', <loaded held-out splits>}} from r3_<group>.npz (keys train/valid/test, rows in load_split
    order); n_rows names the loaded splits ('train' first)."""
    song = {}
    for g, p in zip(groups, group_cache_files(cache, groups)):
        if not p.exists():
            raise SystemExit(f"missing {p.name}: built on the GPU by explore3.py (round 3); stage 0 only reads it")
        with np.load(p, allow_pickle=False) as z:
            missing = [k for k in n_rows if k not in z.files]
            if missing:
                raise SystemExit(f"{p.name} lacks {missing}")
            arrs = {k: z[k] for k in n_rows}
        for k, a in arrs.items():
            if a.ndim != 2 or a.shape[0] != n_rows[k] or not np.isfinite(a).all():
                raise SystemExit(f"{p.name}[{k}] has shape {a.shape}; expected {n_rows[k]} finite rows")
        song[g] = {("pool" if k == "train" else k): a for k, a in arrs.items()}
    return song


def add_qemb_features(feats: dict, qemb: dict[str, np.ndarray]) -> None:
    """The qemb lines of explore3.add_round3_features, verbatim: PCA-64 and StandardScaler fitted on 'pool' only.
    explore3's function itself is not called because it also builds llm / km / em, which T0 does not use."""
    pca = PCA(QEMB_PCA, random_state=0).fit(qemb["pool"])
    q_sc = StandardScaler().fit(pca.transform(qemb["pool"]))
    for k in qemb:
        q = pca.transform(qemb[k]).astype(np.float32)
        feats[k]["qemb_raw"], feats[k]["qemb_std"] = q, q_sc.transform(q).astype(np.float32)


GROUP_FEATURES = {"qemb": add_qemb_features}


def add_t0_features(feats: dict, splits: dict, groups, cache: Path, num_cols: list[str], n_audio: int) -> dict:
    """T0's round-3 groups, then the T4-matched copies. T4 changes only the leading n_audio audio+meta columns, so
    valid_t4 / test_t4 carry the same (text-derived) qemb features as valid / test (§5.6)."""
    song = read_group_caches(cache, groups, {k: len(v) for k, v in splits.items()})
    for g in groups:
        GROUP_FEATURES[g](feats, song[g])
    add_t4_feats(feats, splits, num_cols, n_audio)
    return feats


def xgb_stack_keys(groups) -> tuple[str, ...]:
    """= explore3.Runner3.xgb_stack's inputs (= explore.xgb_keys(()) for S*)."""
    return ("raw", *[f"{g}_raw" for g in groups], "text_oof")


def mlp_input(d: dict, groups) -> np.ndarray:
    """Dense MLP input exactly as the main track built it: explore.mlp_dense (F0) for S*, explore3.mlp_dense3
    (num + <group>_std + text) with round-3 groups."""
    import explore as E
    if not groups:
        return E.mlp_dense(d, E.VARIANTS["F0"])
    import explore3 as X3
    return X3.mlp_dense3(d, tuple(groups))


# ============================================================================= stage-0 fit wrappers (inner early stopping)
def has_rows(extra) -> bool:
    return extra is not None and len(extra) > 0


def inner_split(y, tr, extra=None) -> tuple[np.ndarray, np.ndarray]:
    """85/15 split of a fold's TRAINING rows for early stopping; stratified unless a present class has < 2 rows.

    extra (stage 2, T5): pseudo-labelled rows. They are not split: they are appended to the training side only, so
    they are never in an early-stopping set, and the split of the true-labelled rows `tr` is exactly stage 0's."""
    counts = np.bincount(y[tr])
    splitter = StratifiedShuffleSplit if counts[counts > 0].min() >= 2 else ShuffleSplit
    a, b = next(splitter(1, test_size=INNER_TEST_SIZE, random_state=INNER_SEED).split(np.zeros(len(tr)), y[tr]))
    return (np.r_[tr[a], extra] if has_rows(extra) else tr[a]), tr[b]


def make_fit_xgb_inner(keys: tuple[str, ...], seed: int = 0):
    """train.make_fit_xgb, but early-stopped on the inner split, then refit on all fold training rows.
    T5's pseudo-labelled rows (extra) are in both the early-stopping model's training rows and the refit."""
    import train as T
    import xgboost as xgb

    def matrix(d):
        return np.hstack([d[k] for k in keys])

    def fit(X, y, tr, va, evals, extra=None):
        Xm = matrix(X)
        itr, iva = inner_split(y, tr, extra)
        common = dict(objective="multi:softprob", tree_method="hist", device=T.DEVICE, eval_metric="mlogloss",
                      random_state=seed, **T.XGB_PARAMS)
        es = xgb.XGBClassifier(n_estimators=4000, early_stopping_rounds=150, **common)
        es.fit(Xm[itr], y[itr], sample_weight=compute_sample_weight("balanced", y[itr]),
               eval_set=[(Xm[iva], y[iva])], sample_weight_eval_set=[compute_sample_weight("balanced", y[iva])],
               verbose=False)
        XGB_ES_LOG.append(int(es.best_iteration))
        full = np.r_[tr, extra] if has_rows(extra) else tr
        clf = xgb.XGBClassifier(n_estimators=int(es.best_iteration) + 1, **common)
        clf.fit(Xm[full], y[full], sample_weight=compute_sample_weight("balanced", y[full]), verbose=False)
        return clf.predict_proba(Xm[va]), {k: clf.predict_proba(matrix(e)) for k, e in evals.items()}

    return fit


def make_fit_mlp_inner(G: dict, n_seeds: int | None = None):
    """explore.make_fit_mlp, but train.train_mlp trains on the inner 85% and keeps the inner-15% best checkpoint."""
    import explore as E
    import torch
    import train as T
    n_seeds = n_seeds or E.MLP_SEEDS
    dev = G["pool"].device

    def fit(X, y, tr, va, evals, extra=None):
        n_cls = int(y.max()) + 1
        itr, iva = inner_split(y, tr, extra)
        yg = torch.tensor(y, dtype=torch.long, device=dev)
        t_tr, t_iva, t_va = (torch.tensor(a, device=dev) for a in (itr, iva, va))
        p_va = np.zeros((len(va), n_cls))
        p_ev = {k: np.zeros((G[k].shape[0], n_cls)) for k in evals}
        for s in range(n_seeds):
            m = T.train_mlp(G["pool"][t_tr], yg[t_tr], G["pool"][t_iva], yg[t_iva], n_cls, seed=1000 * s + int(va[0]))
            with torch.no_grad():
                p_va += torch.softmax(m(G["pool"][t_va]), 1).cpu().numpy() / n_seeds
                for k in evals:
                    p_ev[k] += torch.softmax(m(G[k]), 1).cpu().numpy() / n_seeds
        return p_va, p_ev

    return fit


def make_fit_tabm_inner(feats_by_key: dict, n_audio: int):
    """explore.make_fit_tabm, but explore.train_tabm trains/early-stops on the inner split of the fold's rows."""
    import explore as E
    import torch
    dev = E.DEV
    tens = {k: (torch.tensor(np.hstack([d["num"][:, :n_audio], d["svd"]]), dtype=torch.float32, device=dev),
                torch.tensor(d["cat"], dtype=torch.long, device=dev)) for k, d in feats_by_key.items()}
    n_cat = next(iter(feats_by_key.values()))["cat"].shape[1]
    cards = [int(max(d["cat"][:, j].max() for d in feats_by_key.values())) + 1 for j in range(n_cat)]

    def fit(X, y, tr, va, evals, extra=None):
        n_cls = int(y.max()) + 1
        itr, iva = inner_split(y, tr, extra)
        xn, xc = tens["pool"]
        yg = torch.tensor(y, dtype=torch.long, device=dev)
        m = E.train_tabm(xn, xc, yg, torch.tensor(itr, device=dev), torch.tensor(iva, device=dev), cards, n_cls,
                         seed=int(va[0]))
        return E.tabm_proba(m, xn[va], xc[va]).cpu().numpy(), {k: E.tabm_proba(m, *tens[k]).cpu().numpy() for k in evals}

    return fit


def fit_text_lr_logged(X, y, tr, va, evals):
    """= train.fit_text_lr (same estimator, C, max_iter, class weights), with its convergence counted in
    FIT_LOG['text_lr_*']. Identity with train.fit_text_lr is checked: in the self-test (stage 0's text_lr = the
    main-track run_cv cache) and on the project by stage 2's zero-pseudo check (= stage 0's files)."""
    import train as T
    C = inspect.signature(T.fit_text_lr).parameters["C"].default
    clf = _fit_lr(LogisticRegression(C=C, max_iter=5000, class_weight="balanced"), X["text"][tr], y[tr], key="text_lr")
    return clf.predict_proba(X["text"][va]), {k: clf.predict_proba(e["text"]) for k, e in evals.items()}


def with_pseudo_rows(fit: Callable) -> Callable:
    """text_lr / TabPFN have no early stopping: T5's pseudo-labelled rows (extra) are ordinary training rows."""
    def wrapped(X, y, tr, va, evals, extra=None):
        return fit(X, y, np.r_[tr, extra] if has_rows(extra) else tr, va, evals)
    return wrapped


def make_builders(feats: dict, eval_keys: tuple[str, ...], groups, n_audio: int, mlp_seeds: int | None = None,
                  tabpfn: Callable | None = None) -> dict[str, Callable]:
    """Factories for t0_components(groups), shared by the project and the self-test. text_lr (= train.fit_text_lr,
    convergence logged) and TabPFN have no early stopping; TabM and TabPFN do not take the round-3 groups (as in
    round 3). Every fit accepts fit(X, y, tr, va, evals, extra=None); extra = T5's pseudo-labelled rows (stage 2)."""
    import explore as E
    import torch
    keys, v = ("pool", *eval_keys), variant_name(groups)
    return {"text_lr": lambda: with_pseudo_rows(fit_text_lr_logged),
            "xgb_audio": lambda: make_fit_xgb_inner(("raw",)),
            f"mlp_{v}": lambda: make_fit_mlp_inner({k: torch.tensor(mlp_input(feats[k], groups), device=E.DEV)
                                                    for k in keys}, mlp_seeds),
            f"xgb_stack_{v}": lambda: make_fit_xgb_inner(xgb_stack_keys(groups)),
            "tabm": lambda: make_fit_tabm_inner({k: feats[k] for k in keys}, n_audio),
            "tabpfn": lambda: with_pseudo_rows(tabpfn or E.fit_tabpfn)}


def project_builders(feats: dict, eval_keys: tuple[str, ...], groups) -> dict[str, Callable]:
    import explore as E
    return make_builders(feats, eval_keys, groups, E.N_AUDIO_META)


def _free_gpu() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================= selection logic (§5.8, §5.12)
def loco_mean(r: dict) -> float:
    return float(np.mean(r["loco"]))


def beats_loco(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.mean() > b.mean() and int((a > b).sum()) >= 4)


def passes(res: dict, m: str) -> bool:
    """'loco' / 'valid' hold the selection metric: target accuracy (§5.12 item 1)."""
    return beats_loco(res[m]["loco"], res["T0"]["loco"]) and res[m]["valid"] >= res["T0"]["valid"]


def best_weighting(res: dict, passed: dict) -> tuple[str | None, bool]:
    """W for T1+W: the passing weighting method with the highest LOCO mean (else the highest, record only)."""
    pool = [m for m in WEIGHTING if m in res and passed.get(m)]
    eligible = bool(pool)
    pool = pool or [m for m in WEIGHTING if m in res]
    return (max(pool, key=lambda m: loco_mean(res[m])) if pool else None), eligible


def select_final(res: dict) -> tuple[str, dict]:
    passed = {}
    for m in res:
        if m == "T0" or m.startswith("T1+") or m in EXPLORATORY:
            continue
        ok = passes(res, m)
        if m in STAGE2_ANALOGUE and STAGE2_ANALOGUE[m] in res:
            ok = ok and beats_loco(res[m]["loco"], res[STAGE2_ANALOGUE[m]]["loco"])
        passed[m] = ok
    w, eligible = best_weighting(res, passed)
    combo = f"T1+{w}"
    if w is not None and combo in res:  # an older T1+W with a since-replaced W is ignored
        better = max(("T1", w), key=lambda m: loco_mean(res[m]))
        passed[combo] = bool(eligible and passed.get("T1") and passes(res, combo)
                             and beats_loco(res[combo]["loco"], res[better]["loco"]))
    winners = [m for m, ok in passed.items() if ok]
    chosen = max(winners, key=lambda m: (loco_mean(res[m]), -res[m]["stage"])) if winners else "T0"
    return chosen, passed


def stage2_conditions(res: dict, t5_precision: float) -> dict:
    """Which stage-2 GPU methods run. T4 is not a candidate (exploratory, computed in `final`)."""
    t0 = loco_mean(res["T0"])
    return {"T2": loco_mean(res["T2s"]) > t0, "T3": loco_mean(res["T3s"]) > t0,
            "T5": bool(t5_precision >= T5_MIN_PRECISION)}


# ============================================================================= stage-1 evaluation (pure)
def evaluate_stage1(Z_loco, y, folds, Z_train, y_train, Z_valid, y_valid, n_cls, log=print) -> dict:
    """LOCO folds + valid as targets. Labels of a target are used only to score it (and for diagnostics).

    Both targets have matched structure: source and target rows are one-model-per-row predictions."""
    FIT_LOG.update(dict.fromkeys(FIT_LOG, 0))
    targets = [(f"loco{f}", Z_loco[tr], y[tr], Z_loco[te], y[te]) for f, (tr, te) in enumerate(folds)]
    targets.append(("valid", Z_train, y_train, Z_valid, y_valid))
    preds, diags, weights = {}, {}, {}
    for name, Zs, ys, Zt, _ in targets:
        preds[name], diags[name], weights[name] = adapt(Zs, ys, Zt, n_cls)
        log(f"  {name}: n_target={len(Zt)}  domain AUC={diags[name]['T2s']['domain_auc']:.3f}  "
            f"ESS T2s={diags[name]['T2s']['ess']:.0f} T3s={diags[name]['T3s']['ess']:.0f}")

    def summarise(m):
        loco_t = targets[:-1]
        pooled = np.zeros((len(y), n_cls))
        for (n, *_), (_, te) in zip(loco_t, folds):
            pooled[te] = preds[n][m]
        return {"stage": 1,
                "loco": [acc(yt, preds[n][m]) for n, _, _, _, yt in loco_t],               # selection metric
                "valid": acc(y_valid, preds["valid"][m]),                                  # selection metric
                "loco_bal": [balanced_acc(yt, preds[n][m]) for n, _, _, _, yt in loco_t],  # secondary
                "valid_bal": balanced_acc(y_valid, preds["valid"][m]),
                "loco_pooled_acc": acc(y, pooled), "loco_pooled_bal": balanced_acc(y, pooled)}

    res = {m: summarise(m) for m in ("T0", "T1", "T2s", "T3s")}
    _, passed = select_final(res)
    w_name, eligible = best_weighting(res, passed)
    combo = f"T1+{w_name}"
    for name, Zs, ys, Zt, _ in targets:
        preds[name][combo], diags[name][combo] = adapt_combo(Zs, ys, preds[name][w_name], n_cls, weights[name][w_name])
    res[combo] = summarise(combo)

    # diagnostics only (never used for selection): T1 prior error, T5 pseudo-label precision under LOCO
    prior_err, hit, sel = [], 0, 0
    for n, _, _, _, yt in targets[:-1]:
        true_pi = np.bincount(yt, minlength=n_cls) / len(yt)
        prior_err.append(float(np.abs(np.array(diags[n]["T1"]["pi_target"]) - true_pi).sum()))
        idx, lab = t5_select(preds[n]["T0"])
        hit, sel = hit + int((lab == yt[idx]).sum()), sel + len(idx)
    t5_precision = hit / sel if sel else 0.0
    t1_diags = [diags[n][m] for n in diags for m in ("T1", combo)]
    convergence = {**FIT_LOG, "bcts_all_success": all(d["bcts_success"] for d in t1_diags),
                   "bcts_max_grad": max(d["bcts_grad_max"] for d in t1_diags),
                   "em_all_converged": all(d["em_converged"] for d in t1_diags)}
    chosen, passed = select_final(res)
    return {"results": res, "passed": passed, "selected": chosen, "combo": combo, "combo_eligible": eligible,
            "stage2_run": stage2_conditions(res, t5_precision), "t5_loco_precision": t5_precision,
            "t1_loco_prior_l1_error": prior_err, "convergence": convergence, "diagnostics": diags, "_preds": preds}


# ============================================================================= environment and project I/O
@dataclass
class Env:
    """Where everything lives. project_env() is the real one; the self-test builds one under a scratch directory."""
    cache: Path
    out: Path
    data: Path
    load_split: Callable[[str], pd.DataFrame]
    build_feats: Callable[[dict, tuple], dict] | None = None      # stage 0: (splits, groups) -> feature dicts
    loco_cid: Callable[[dict], np.ndarray] | None = None          # stage 0: LOCO cluster ids of train
    builders: Callable[[dict, tuple, tuple], dict] | None = None  # stage 0: (feats, eval keys, groups) -> factories
    guard: bool = True                                            # False only inside the self-test
    prereg: Path = PREREG                                         # the document whose status line the guard reads
    load_features: Callable[[str], pd.DataFrame] | None = None    # final + T5: a split's features WITHOUT its labels

    def __getattr__(self, name):
        files = {"reference": "tloco_reference.json", "stage0_out": "transductive_stage0.json",
                 "stage1_out": "transductive_stage1.json", "stage2_out": "transductive_stage2.json",
                 "final_out": "transductive_final.json", "started": "transductive_final.started"}
        if name in files:
            return self.out / files[name]
        raise AttributeError(name)


def project_env() -> Env:
    def load_split(name):
        import train as T
        return T.load_split(name)

    def build_feats(splits, groups):  # = explore3.main's feats (qemb only; no llm / km / em) + T4 copies
        import explore as E  # every transform is fitted on train only, so leaving out a held-out split changes nothing
        import train as T
        feats = E.prepare(splits["train"], {k: v for k, v in splits.items() if k != "train"}, "train")
        return add_t0_features(feats, splits, groups, CACHE, T.AUDIO + T.NUM_META, E.N_AUDIO_META)

    def loco_cid(feats):  # = explore3.main / explore4 LOCO gate
        import explore as E
        return KMeans(LOCO_K, n_init=10, random_state=0).fit_predict(feats["pool"]["num"][:, :E.N_AUDIO_META])

    def load_features(name):  # = train.load_split without reading <name>_labels.csv (same rows, same order)
        df = pd.read_csv(ROOT / "data" / f"{name}_features.csv")
        df["tags"], df["title"] = df["tags"].fillna(""), df["title"].fillna("")
        return df

    return Env(CACHE, ROOT / "outputs", ROOT / "data", load_split, build_feats, loco_cid, project_builders,
               load_features=load_features)


def is_finalised(doc: Path) -> bool:
    """The first line starting with the status marker must start with the finalised marker."""
    status = next((ln for ln in doc.read_text(encoding="utf-8").splitlines() if ln.startswith("狀態：")), "")
    return status.startswith("狀態：**定稿**")


def require_finalised(env: Env) -> None:
    if not env.guard:
        return
    if not is_finalised(env.prereg):
        raise SystemExit(f"{env.prereg.name} is not finalised (its status line must start with the finalised "
                         "marker, see section 5.10); no transductive experiment may run before finalisation")


def check_reference(ref: dict, components) -> float:
    """Schema of outputs/tloco_reference.json: {"components", "loco_pooled_bal_acc", "sha256", "source"}
    (+ "t0_groups", "feature_inputs_sha256": provenance only)."""
    if list(ref.get("components", [])) != list(components):
        raise SystemExit(f"tloco_reference.json is for components {ref.get('components')}, not {list(components)}")
    value = ref.get("loco_pooled_bal_acc")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        raise SystemExit("tloco_reference.json needs a finite numeric 'loco_pooled_bal_acc'")
    return float(value)


def read_reference(path: Path, components) -> float:
    if not path.exists():
        raise SystemExit(f"missing {path.name}: written by `transductive.py stage0` (GPU) together with the clean "
                         "LOCO base OOFs (tloco_*); the main-track loco_* caches are not used by this track")
    return check_reference(json.loads(path.read_text(encoding="utf-8")), components)


def _labels(env: Env, splits: tuple[str, ...]):
    dfs = {k: env.load_split(k) for k in splits}
    le = LabelEncoder().fit(dfs["train"]["genre"])
    return le, {k: le.transform(v["genre"]) for k, v in dfs.items()}, \
        {k: v["trackID"].astype(str).to_numpy() for k, v in dfs.items()}


def data_files(env: Env, splits) -> list[Path]:
    return [p for k in splits for p in (env.data / f"{k}_features.csv", env.data / f"{k}_labels.csv") if p.exists()]


def load_project(env: Env, components, held: tuple[str, ...], with_loco: bool, with_t4: bool = False) -> dict:
    """Stage-0 outputs in matched structure, checked against the splits' trackIDs and the expected folds."""
    le, y, ids = _labels(env, ("train", *held))
    keys = ("oof", "train_fold_id", "train_trackID", *[f"{h}_folds" for h in held], *[f"{h}_trackID" for h in held],
            *([f"{h}_t4_folds" for h in held] if with_t4 else []))
    expected = fold_ids(repeat0_folds(y["train"]), len(y["train"]))
    inputs, r0 = [], []
    for c in components:
        p = fold_file(env.cache, TAG_R0, c, MATCHED_REPEAT)
        d = load_fold_predictions(p, keys)
        if any(not np.array_equal(d[f"{k}_trackID"], ids[k]) for k in ("train", *held)):
            raise SystemExit(f"{p.name}: trackIDs do not match the loaded splits")
        if not np.array_equal(d["train_fold_id"], expected):
            raise SystemExit(f"{p.name}: folds differ from the main track's repeat-{MATCHED_REPEAT} folds")
        inputs.append(p)
        r0.append(d)
    out = {"n_cls": len(le.classes_), "y": y, "ids": ids, "Z_train": stack_features([d["oof"] for d in r0]),
           "Z": {h: stack_features([matched_target(d[f"{h}_folds"]) for d in r0]) for h in held}}
    if with_t4:
        out["Z_t4"] = {h: stack_features([matched_target(d[f"{h}_t4_folds"]) for d in r0]) for h in held}
    if with_loco:
        lo = []
        for c in components:
            p = fold_file(env.cache, TAG_LOCO, c, 0)
            d = load_fold_predictions(p, ("oof", "train_fold_id", "train_trackID"))
            if not np.array_equal(d["train_trackID"], ids["train"]):
                raise SystemExit(f"{p.name}: trackIDs do not match train")
            inputs.append(p)
            lo.append(d)
        if any(not np.array_equal(d["train_fold_id"], lo[0]["train_fold_id"]) for d in lo):
            raise SystemExit("tloco files disagree on the LOCO folds")
        out["folds"] = folds_from_ids(lo[0]["train_fold_id"])
        out["Z_loco"] = stack_features([d["oof"] for d in lo])
    out["inputs"] = inputs + data_files(env, ("train", *held))
    return out


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ============================================================================= stage 0 (GPU)
def cmd_stage0(env: Env, groups, resume: bool = False, log=print) -> None:
    """groups: T0's round-3 groups on top of S* (() = S*, ('qemb',) = the registered T0, §5.16)."""
    require_finalised(env)
    groups = check_groups(groups)
    components = t0_components(groups)
    if "text_lr" not in components or any(components.index(c) < components.index("text_lr")
                                          for c in components if is_level2(c)):
        raise SystemExit("text_lr must be a component and come before the level-2 models")
    for p in (env.reference, env.stage0_out):
        if p.exists():
            raise SystemExit(f"{p.name} exists: stage 0 already completed (refusing to overwrite)")
    splits = {k: env.load_split(k) for k in ("train", "valid", "test")}
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = le.transform(splits["train"]["genre"])
    n_cls = len(le.classes_)
    ids = {k: v["trackID"].astype(str).to_numpy() for k, v in splits.items()}
    feats = env.build_feats(splits, groups)
    feature_hashes = {str(p): sha256(p) for p in group_cache_files(env.cache, groups)}
    folds = {TAG_R0: repeat0_folds(y), TAG_LOCO: loco_folds(env.loco_cid(feats))}
    evs = {TAG_R0: R0_EVALS, TAG_LOCO: ()}
    paths = {(t, c): fold_file(env.cache, t, c, MATCHED_REPEAT) for t in folds for c in components}
    existing = [p.name for p in paths.values() if p.exists()]
    if existing and not resume:
        raise SystemExit(f"refusing to overwrite {existing}; pass --resume to reuse them")
    main_r0 = env.cache / f"train_text_lr_r{MATCHED_REPEAT}.npz"
    if not main_r0.exists():
        raise SystemExit(f"missing {main_r0.name}: needed for the text_lr reproduction check (§5.13 item 3)")
    report = {"t0_groups": list(groups), "components": list(components), "feature_inputs_sha256": feature_hashes,
              "checks": {}, "info_max_abs_diff_vs_main_r0": {}}
    log(f"stage 0: T0 = S*{''.join('+' + g for g in groups)} -> {list(components)}")
    oofs_loco = []
    for tag in (TAG_R0, TAG_LOCO):
        X, evals = dict(feats["pool"]), {k: feats[k] for k in evs[tag]}
        made, text = env.builders(feats, evs[tag], groups), None
        for c in components:
            path, t0 = paths[(tag, c)], time.time()
            if path.exists():  # --resume: reuse a finished component, after checking it belongs to this run
                keys = ("oof", "train_fold_id", "train_trackID", *[f"{k}_folds" for k in ("valid", "test") if tag == TAG_R0],
                        *[f"{k}_t4_folds" for k in ("valid", "test") if tag == TAG_R0])
                d = load_fold_predictions(path, keys)
                if not (np.array_equal(d["train_trackID"], ids["train"])
                        and np.array_equal(d["train_fold_id"], fold_ids(folds[tag], len(y)))):
                    raise SystemExit(f"{path.name} does not belong to this run")
                oof = d["oof"]
                ev_folds = {k: d[f"{k}_folds"] for k in ("valid", "test") if tag == TAG_R0}
                ev_folds.update({f"{k}_t4": d[f"{k}_t4_folds"] for k in ("valid", "test") if tag == TAG_R0})
                log(f"  {tag} {c}: reused {path.name}")
            else:
                fold_inputs = None
                if is_level2(c):  # level-2 inputs: text_lr OOF for train rows, fold-f text_lr prediction for targets
                    X["text_oof"] = text["oof"].astype(np.float32)
                    fold_inputs = {k: {"text_oof": text["ev_folds"][k].astype(np.float32)} for k in evs[tag]}
                oof, _, ev_folds, fid = run_cv_keep_folds(made[c](), X, y, evals, folds[tag], n_cls, fold_inputs)
            if tag == TAG_R0 and c == "text_lr":  # same folds, no early stopping -> must equal the main track exactly
                with np.load(main_r0, allow_pickle=False) as z:
                    same = bool(np.array_equal(oof, z["oof"]))
                report["checks"]["text_lr_r0_oof_equals_main_track"] = same
                if not same:
                    raise SystemExit("text_lr repeat-0 OOF differs from the main-track cache: stop")
            if not path.exists():
                save_fold_predictions(path, oof, fold_ids(folds[tag], len(y)),
                                      {k: ev_folds[k] for k in ("valid", "test") if k in ev_folds},
                                      {k: ev_folds[f"{k}_t4"] for k in ("valid", "test") if f"{k}_t4" in ev_folds},
                                      {"train": ids["train"], **({k: ids[k] for k in ("valid", "test")} if tag == TAG_R0 else {})})
                log(f"  {tag} {c}: {time.time() - t0:.0f}s -> {path.name}")
            if c == "text_lr":
                text = {"oof": oof, "ev_folds": ev_folds}
            if tag == TAG_R0 and c != "text_lr":  # differs by design (inner early stopping); info only
                other = env.cache / f"train_{c}_r{MATCHED_REPEAT}.npz"
                if other.exists():
                    with np.load(other, allow_pickle=False) as z:
                        report["info_max_abs_diff_vs_main_r0"][c] = {
                            "oof": float(np.abs(oof - z["oof"]).max()),
                            "valid_mean": float(np.abs(ev_folds["valid"].mean(0) - z["valid"]).max())}
                else:
                    report["info_max_abs_diff_vs_main_r0"][c] = "main-track cache missing"
            if tag == TAG_LOCO:
                oofs_loco.append(oof)
            _free_gpu()
    ref = pooled_t0(stack_features(oofs_loco), y, folds[TAG_LOCO], n_cls)
    hashes = {str(p): sha256(p) for p in paths.values()}
    write_new(env.reference, json.dumps({"components": list(components), "loco_pooled_bal_acc": ref,
                                         "sha256": hashes, "source": "transductive.py stage0",
                                         "t0_groups": list(groups), "feature_inputs_sha256": feature_hashes}, indent=2))
    report["t0_loco_pooled_bal_acc"] = ref
    write_new(env.stage0_out, json.dumps(report, indent=2))
    log(f"stage 0 done: T0 pooled LOCO bal-acc {ref:.6f}")


# ============================================================================= stage 1 (CPU) and final
def cmd_stage1(env: Env, groups, log=print) -> None:
    require_finalised(env)
    if env.stage1_out.exists():
        raise SystemExit(f"{env.stage1_out.name} exists (refusing to overwrite)")
    comps = t0_components(check_groups(groups))
    ref = read_reference(env.reference, comps)  # fail fast, before loading anything else
    d = load_project(env, comps, ("valid",), with_loco=True)
    n_cls, y, y_va = d["n_cls"], d["y"]["train"], d["y"]["valid"]
    loco_t0 = pooled_t0(d["Z_loco"], y, d["folds"], n_cls)  # check before any candidate
    log(f"check: T0 pooled LOCO bal-acc {loco_t0:.10f} (reference {ref:.10f})")
    if not close(loco_t0, ref, 1e-9):
        raise SystemExit("T0 LOCO does not reproduce outputs/tloco_reference.json: stop")
    out = evaluate_stage1(d["Z_loco"], y, d["folds"], d["Z_train"], y, d["Z"]["valid"], y_va, n_cls, log=log)
    inputs = d["inputs"] + [env.reference]
    out.update({"t0_groups": list(groups), "components": list(comps),
                "checks": {"t0_loco_pooled_bal_acc": loco_t0, "reference": ref},
                "sha256": {str(p): sha256(p) for p in inputs}})
    for m, r in out["results"].items():
        log(f"  {m:<8s} LOCO acc {np.round(r['loco'], 4).tolist()} mean={loco_mean(r):.4f}  valid acc={r['valid']:.4f}"
            f"  (bal: LOCO {np.mean(r['loco_bal']):.4f}, valid {r['valid_bal']:.4f})  passes={out['passed'].get(m, '-')}")
    log(f"selected: {out['selected']}; stage-2 runs: {out['stage2_run']}; convergence: {out['convergence']}")
    write_new(env.stage1_out, json.dumps(to_json(out), indent=2))


# ============================================================================= stage 2 (GPU): T5 self-training (§5.7, §5.17)
@dataclass
class PseudoPlan:
    """T5's pseudo-labels for one target, made from T0's probabilities on that target only (§5.7)."""
    rows: np.ndarray    # selected rows, as positions within the target
    labels: np.ndarray  # their pseudo-labels (= T0's predicted class)
    fill: np.ndarray    # T0's predicted class for EVERY target row: replaces the hidden labels before a fit sees y


def t5_plan(p_t0: np.ndarray) -> PseudoPlan:
    """CBST: the top 20% (ceil) by max posterior within each predicted class; one round; weight 1 (§5.7)."""
    idx, lab = t5_select(p_t0)
    return PseudoPlan(idx, lab, p_t0.argmax(1))


def t5_loco_plans(Z_loco, y, folds, n_cls) -> list[PseudoPlan]:
    """Fold f: T0 (the stacker fitted on the other groups' z and labels) predicts held-out group f; reads y[tr] only."""
    return [t5_plan(stacker_proba(fit_stacker(Z_loco[tr], y[tr], n_cls), Z_loco[te], n_cls)) for tr, te in folds]


def t5_target_plan(Z_train, y_train, Z_target, n_cls) -> tuple[PseudoPlan, np.ndarray]:
    """valid / test (matched structure): T0 = the stacker on the repeat-0 OOF, applied to the matched target z."""
    p = stacker_proba(fit_stacker(Z_train, y_train, n_cls), Z_target, n_cls)
    return t5_plan(p), p


def plan_summary(plan: PseudoPlan, n_cls: int, truth=None) -> dict:
    """Counts; with truth (the target's labels, scoring only) also the pseudo-label precision."""
    out = {"n_target": len(plan.fill), "n_pseudo": len(plan.rows),
           "per_class": np.bincount(plan.labels, minlength=n_cls).tolist()}
    if truth is not None:
        out["precision"] = float((plan.labels == truth[plan.rows]).mean()) if len(plan.rows) else None
    return out


def stack_rows(a, b):
    return sp.vstack([a, b], format="csr", dtype=a.dtype) if sp.issparse(a) else np.concatenate([a, b])


def augment_pool(pool: dict, target: dict) -> dict:
    """Train rows 0..n-1 followed by every target row (rows n..): the row space T5's held-out fits index into."""
    return {k: stack_rows(v, target[k]) for k, v in pool.items() if k in target}


CODE_FILES = ("transductive.py", "train.py", "explore.py", "explore3.py")  # the code behind every T5 fold file


def code_sha256() -> dict[str, str]:
    script_dir = Path(__file__).resolve().parent
    return {name: sha256(script_dir / name) for name in CODE_FILES}


def code_array(code: dict[str, str] | None = None) -> np.ndarray:
    """code_sha256() as a string array, stored in each T5 fold file ('code_sha256')."""
    return np.array([f"{k}={v}" for k, v in sorted((code or code_sha256()).items())])


def t5_reuse(path: Path, split: str | None, fid, ids: dict, prov: dict, resume: bool, save: bool) -> dict | None:
    """--resume: a finished T5 component file, after checking it was written by the same code (prov['code_sha256'])
    and belongs to this run (trackIDs, folds, pseudo-labels)."""
    if not save or not path.exists():
        return None
    if not resume:
        raise SystemExit(f"refusing to overwrite {path.name}; pass --resume to reuse it")
    keys = ("oof", "train_fold_id", "train_trackID", *prov, *((f"{split}_folds", f"{split}_trackID") if split else ()))
    d = load_fold_predictions(path, keys)
    if not np.array_equal(d["code_sha256"], prov["code_sha256"]):
        raise SystemExit(f"{path.name} was written by different code ({', '.join(CODE_FILES)} changed): not reusing it")
    ok = (np.array_equal(d["train_fold_id"], fid) and np.array_equal(d["train_trackID"], ids["train"])
          and all(np.array_equal(d[k], v) for k, v in prov.items())
          and (split is None or np.array_equal(d[f"{split}_trackID"], ids[split])))
    if not ok:
        raise SystemExit(f"{path.name} does not belong to this run")
    return d


def run_t5_loco(env: Env, feats, groups, comps, y, folds, plans, text_oof, ids, n_cls, resume=False, save=True,
                only=None, log=print) -> tuple[dict, dict]:
    """T5 under LOCO. Fold f's base models retrain on fold f's training rows plus the pseudo-labelled rows of held-out
    group f, with stage 0's recipe, and predict group f. The group's labels are overwritten with T0's predicted classes
    before any fit sees y, so they are used only for scoring. Level-2 inputs keep stage 0's LOCO text_lr OOF (§5.17)."""
    fid = fold_ids(folds, len(y))
    pseudo = {"pseudo_rows": np.concatenate([te[p.rows] for (_, te), p in zip(folds, plans)]),
              "pseudo_labels": np.concatenate([p.labels for p in plans]),
              "pseudo_fold": np.concatenate([np.full(len(p.rows), f) for f, p in enumerate(plans)]),
              "code_sha256": code_array()}
    X = {**feats["pool"], "text_oof": text_oof.astype(np.float32)}  # = stage 0's LOCO X
    made, preds, info = env.builders(feats, (), groups), {}, {}
    for c in comps:
        path = fold_file(env.cache, T5_TAGS["loco"], c, MATCHED_REPEAT)
        old = t5_reuse(path, None, fid, ids, pseudo, resume, save)
        if old is not None:
            preds[c], info[c] = old["oof"], {"reused": True}
            log(f"  t5 loco {c}: reused {path.name}")
            continue
        t0, fit = time.time(), made[c]()
        XGB_ES_LOG.clear()
        oof = np.zeros((len(y), n_cls))
        for f in (range(len(folds)) if only is None else only):
            tr, te = folds[f]
            y_fit = y.copy()
            y_fit[te] = plans[f].fill  # the held-out group's labels never reach the fit
            oof[te], _ = fit(X, y_fit, tr, te, {}, extra=te[plans[f].rows])
        del fit
        _free_gpu()
        if save:
            save_fold_predictions(path, oof, fid, {}, track_ids={"train": ids["train"]}, extra_arrays=pseudo)
        preds[c] = oof
        info[c] = {"reused": False, "seconds": round(time.time() - t0, 1), "xgb_best_iterations": list(XGB_ES_LOG)}
        log(f"  t5 loco {c}: {info[c]['seconds']:.0f}s" + (f" -> {path.name}" if save else ""))
    return preds, info


def run_t5_heldout(env: Env, feats, groups, comps, split, y, folds, plan, text_oof, text_folds, ids, n_cls,
                   resume=False, save=True, only=None, log=print) -> tuple[dict, dict]:
    """T5 on a held-out split (valid in stage 2, test in final) in matched structure. Each repeat-0 fold model retrains
    on its training rows plus the pseudo-labelled target rows (appended as rows n..) and predicts the whole target;
    target row i is later read from fold model (i mod 5). Level-2 inputs: stage 0's text_lr OOF for train rows and
    fold f's stage-0 text_lr prediction for target rows, both as training and as prediction rows (§5.17).
    The target's labels are not an input: y_aug carries T0's predicted classes for the target rows."""
    n = len(y)
    aug = {"pool": augment_pool(feats["pool"], feats[split]), split: feats[split]}
    y_aug, extra, fid = np.r_[y, plan.fill], n + plan.rows, fold_ids(folds, n)
    pseudo = {"pseudo_rows": plan.rows, "pseudo_labels": plan.labels, "code_sha256": code_array()}
    made, preds, info = env.builders(aug, (split,), groups), {}, {}
    for c in comps:
        path = fold_file(env.cache, T5_TAGS[split], c, MATCHED_REPEAT)
        old = t5_reuse(path, split, fid, ids, pseudo, resume, save)
        if old is not None:
            preds[c], info[c] = (old["oof"], old[f"{split}_folds"]), {"reused": True}
            log(f"  t5 {split} {c}: reused {path.name}")
            continue
        t0, fit = time.time(), made[c]()
        XGB_ES_LOG.clear()
        oof, ev = np.zeros((n, n_cls)), np.zeros((len(folds), len(plan.fill), n_cls))
        for f in (range(len(folds)) if only is None else only):
            tr, va = folds[f]
            t_f = text_folds[f].astype(np.float32)
            X = {**aug["pool"], "text_oof": np.r_[text_oof.astype(np.float32), t_f]}
            p_va, p_ev = fit(X, y_aug, tr, va, {split: {**feats[split], "text_oof": t_f}}, extra=extra)
            oof[va], ev[f] = p_va, p_ev[split]
        del fit
        _free_gpu()
        if save:
            save_fold_predictions(path, oof, fid, {split: ev}, track_ids={"train": ids["train"], split: ids[split]},
                                  extra_arrays=pseudo)
        preds[c] = (oof, ev)
        info[c] = {"reused": False, "seconds": round(time.time() - t0, 1), "xgb_best_iterations": list(XGB_ES_LOG)}
        log(f"  t5 {split} {c}: {info[c]['seconds']:.0f}s" + (f" -> {path.name}" if save else ""))
    return preds, info


def t5_predict(env: Env, d: dict, feats, groups, comps, targets=("loco", "valid"), only=None, resume=False,
               save=True, log=print) -> dict:
    """Stage 2's retraining from load_project's d: stage-0 z, train labels, folds. d['y']['valid'] is never read."""
    n_cls, y, out = d["n_cls"], d["y"]["train"], {"plans": {}, "preds": {}, "info": {}}
    if "loco" in targets:
        plans = t5_loco_plans(d["Z_loco"], y, d["folds"], n_cls)
        text = load_fold_predictions(fold_file(env.cache, TAG_LOCO, "text_lr", MATCHED_REPEAT), ("oof",))
        out["plans"]["loco"] = plans
        out["preds"]["loco"], out["info"]["loco"] = run_t5_loco(
            env, feats, groups, comps, y, d["folds"], plans, text["oof"], d["ids"], n_cls, resume, save, only, log)
    if "valid" in targets:
        plan, _ = t5_target_plan(d["Z_train"], y, d["Z"]["valid"], n_cls)
        text = load_fold_predictions(fold_file(env.cache, TAG_R0, "text_lr", MATCHED_REPEAT), ("oof", "valid_folds"))
        out["plans"]["valid"] = plan
        out["preds"]["valid"], out["info"]["valid"] = run_t5_heldout(
            env, feats, groups, comps, "valid", y, repeat0_folds(y), plan, text["oof"], text["valid_folds"], d["ids"],
            n_cls, resume, save, only, log)
    return out


def score_summary(y, folds, loco_p: list, y_valid, p_valid, stage: int) -> dict:
    """The keys of a stage-1 result (evaluate_stage1.summarise) from per-fold LOCO and valid probabilities."""
    pooled = np.zeros((len(y), loco_p[0].shape[1]))
    for (_, te), p in zip(folds, loco_p):
        pooled[te] = p
    return {"stage": stage,
            "loco": [acc(y[te], p) for (_, te), p in zip(folds, loco_p)],
            "valid": acc(y_valid, p_valid),
            "loco_bal": [balanced_acc(y[te], p) for (_, te), p in zip(folds, loco_p)],
            "valid_bal": balanced_acc(y_valid, p_valid),
            "loco_pooled_acc": acc(y, pooled), "loco_pooled_bal": balanced_acc(y, pooled)}


def result_mismatch(a: dict, b: dict, tol: float = 1e-12) -> list[str]:
    bad = [] if a["stage"] == b["stage"] else ["stage"]
    for k in ("loco", "valid", "loco_bal", "valid_bal", "loco_pooled_acc", "loco_pooled_bal"):
        x, z = np.atleast_1d(np.asarray(a[k], float)), np.atleast_1d(np.asarray(b[k], float))
        if x.shape != z.shape or not all(close(u, v, tol) for u, v in zip(x, z)):
            bad.append(k)
    return bad


def t5_evaluate(d: dict, loco_preds: dict | None, valid_preds: dict | None, comps) -> dict:
    """T0 and (when predictions are given) T5 on LOCO and valid. T5 = T0's stacker (same source z, labels and class
    weights; pseudo-labelled rows never enter it, §5.7 'stacker 照 T0') applied to the retrained base models' target
    predictions. The target labels are used here only to score."""
    n_cls, y, folds, y_va = d["n_cls"], d["y"]["train"], d["folds"], d["y"]["valid"]
    loco = {"T0": [], "T5": []}
    for tr, te in folds:
        stk = fit_stacker(d["Z_loco"][tr], y[tr], n_cls)
        loco["T0"].append(stacker_proba(stk, d["Z_loco"][te], n_cls))
        if loco_preds is not None:
            loco["T5"].append(stacker_proba(stk, stack_features([loco_preds[c][te] for c in comps]), n_cls))
    stk = fit_stacker(d["Z_train"], y, n_cls)
    valid = {"T0": stacker_proba(stk, d["Z"]["valid"], n_cls)}
    if valid_preds is not None:
        valid["T5"] = stacker_proba(stk, stack_features([matched_target(valid_preds[c][1]) for c in comps]), n_cls)
    return {m: score_summary(y, folds, loco[m], y_va, valid[m], 1 if m == "T0" else 2) for m in valid}


def t5_results_from_files(env: Env, d: dict, comps) -> dict:
    """T5's stage-2 result recomputed from the saved t5loco_ / t5r0_ fold files (final re-checks stage 2 with it)."""
    lo = {c: load_fold_predictions(fold_file(env.cache, T5_TAGS["loco"], c, MATCHED_REPEAT), ("oof",))["oof"]
          for c in comps}
    va = {c: (None, load_fold_predictions(fold_file(env.cache, T5_TAGS["valid"], c, MATCHED_REPEAT),
                                          ("valid_folds",))["valid_folds"]) for c in comps}
    return t5_evaluate(d, lo, va, comps)["T5"]


def zero_pseudo_strict(comps) -> tuple[str, ...]:
    """Components whose fold-0 zero-pseudo rerun must equal stage 0 bit for bit: text_lr (CPU LR) and the XGB models
    (single-node hist classification is deterministic, GPU included, in XGBoost > 1.1: pre-rounded histogram sums)."""
    return tuple(c for c in comps if c == "text_lr" or c == "xgb_audio" or c.startswith("xgb_stack_"))


def t5_zero_pseudo_check(env: Env, d: dict, feats, groups, comps) -> dict:
    """Fold 0 through the T5 code path with NO pseudo-labelled rows must reproduce stage 0's recipe.
    LOCO fold 0: every model except TabPFN; repeat-0 fold 0 (valid structure): text_lr, xgb_audio, xgb_stack.
    zero_pseudo_strict(comps) must be identical (else stop); MLP / TabM are recorded only (torch GPU kernels need not be
    bit-exact). TabPFN is skipped: no early stopping, and the most expensive model."""
    n_cls, y, quiet = d["n_cls"], d["y"]["train"], (lambda *_: None)
    empty = lambda m: PseudoPlan(np.array([], int), np.array([], int), np.zeros(m, int))
    strict = zero_pseudo_strict(comps)
    names = [c for c in comps if c != "tabpfn"]
    lo_text = load_fold_predictions(fold_file(env.cache, TAG_LOCO, "text_lr", MATCHED_REPEAT), ("oof",))["oof"]
    lo, _ = run_t5_loco(env, feats, groups, names, y, d["folds"], [empty(len(te)) for _, te in d["folds"]], lo_text,
                        d["ids"], n_cls, save=False, only=[0], log=quiet)
    te0 = d["folds"][0][1]
    diffs, same = {}, {}
    for c in names:
        ref = load_fold_predictions(fold_file(env.cache, TAG_LOCO, c, MATCHED_REPEAT), ("oof",))["oof"][te0]
        diffs[f"loco_{c}"] = float(np.abs(lo[c][te0] - ref).max())
        same[f"loco_{c}"] = bool(np.array_equal(lo[c][te0], ref))
    text = load_fold_predictions(fold_file(env.cache, TAG_R0, "text_lr", MATCHED_REPEAT), ("oof", "valid_folds"))
    r0, _ = run_t5_heldout(env, feats, groups, strict, "valid", y, repeat0_folds(y), empty(len(d["Z"]["valid"])),
                           text["oof"], text["valid_folds"], d["ids"], n_cls, save=False, only=[0], log=quiet)
    va0 = repeat0_folds(y)[0][1]
    for c in strict:
        ref = load_fold_predictions(fold_file(env.cache, TAG_R0, c, MATCHED_REPEAT), ("oof", "valid_folds"))
        diffs[f"r0_{c}"] = float(max(np.abs(r0[c][0][va0] - ref["oof"][va0]).max(),
                                     np.abs(r0[c][1][0] - ref["valid_folds"][0]).max()))
        same[f"r0_{c}"] = bool(np.array_equal(r0[c][0][va0], ref["oof"][va0])
                               and np.array_equal(r0[c][1][0], ref["valid_folds"][0]))
    bad = [k for k, ok in same.items() if not ok and k.split("_", 1)[1] in strict]
    if bad:
        raise SystemExit(f"the T5 code path without pseudo-labels differs from stage 0 for {bad} (max |dp| "
                         f"{ {k: diffs[k] for k in bad} }): stop")
    return {"identical_required": sorted(k for k in same if k.split("_", 1)[1] in strict), "max_abs_diff_fold0": diffs}


def feature_inputs_changed(env: Env) -> list[str]:
    """The round-3 caches stage 0 read (r3_qemb.npz) must be unchanged before T5 rebuilds the features."""
    s0 = json.loads(env.stage0_out.read_text(encoding="utf-8"))
    return [p for p, h in s0["feature_inputs_sha256"].items() if not Path(p).exists() or sha256(Path(p)) != h]


def cmd_stage2(env: Env, resume: bool = False, log=print) -> None:
    """GPU. T5 (§5.7) under LOCO and on valid (proxy target), selection rule §5.8 / §5.12; never loads the test split.
    Runs only what stage 1 flagged (§5.8 item 7)."""
    require_finalised(env)
    for p in (env.stage2_out, env.started, env.final_out):
        if p.exists():
            raise SystemExit(f"{p.name} exists: stage 2 runs once, before final (refusing to overwrite)")
    if not env.stage1_out.exists():
        raise SystemExit("run stage1 first")
    s1_bytes = env.stage1_out.read_bytes()
    s1 = json.loads(s1_bytes.decode("utf-8"))
    flags = dict(s1["stage2_run"])
    if not flags.get("T5"):
        raise SystemExit(f"T5's stage-2 flag is False in {env.stage1_out.name} ({flags}); section 5.8 item 7 runs a "
                         "stage-2 method only when stage 1 flags it")
    other = [m for m, ok in flags.items() if ok and m not in STAGE2_IMPLEMENTED]
    if other:
        raise SystemExit(f"stage 1 also flags {other}; stage2 does not implement them (it writes every flagged method "
                         "once, in one file), so they must be implemented first")
    changed = [p for p, h in s1["sha256"].items() if not Path(p).exists() or sha256(Path(p)) != h]
    if changed:
        raise SystemExit(f"stage-1 inputs changed since stage 1: {changed}")
    groups = check_groups(s1["t0_groups"])
    comps = t0_components(groups)
    if list(comps) != list(s1["components"]):
        raise SystemExit(f"stage 1's components {s1['components']} do not match its T0 groups {list(groups)}")
    if feature_inputs_changed(env):
        raise SystemExit(f"feature caches changed since stage 0: {feature_inputs_changed(env)}")
    outputs = {(t, c): fold_file(env.cache, T5_TAGS[t], c, MATCHED_REPEAT) for t in ("loco", "valid") for c in comps}
    existing = [p.name for p in outputs.values() if p.exists()]
    if existing and not resume:
        raise SystemExit(f"refusing to overwrite {existing}; pass --resume to reuse them")
    t_start = time.time()
    ref = read_reference(env.reference, comps)
    d = load_project(env, comps, ("valid",), with_loco=True)
    n_cls, y = d["n_cls"], d["y"]["train"]
    # ---- reproduction checks, all before any retraining
    loco_t0 = pooled_t0(d["Z_loco"], y, d["folds"], n_cls)
    log(f"stage 2 (T5): T0 = {list(comps)}; check: T0 pooled LOCO bal-acc {loco_t0:.10f} (reference {ref:.10f})")
    if not close(loco_t0, ref, 1e-9):
        raise SystemExit("T0 LOCO does not reproduce outputs/tloco_reference.json: stop")
    bad = result_mismatch(t5_evaluate(d, None, None, comps)["T0"], s1["results"]["T0"])
    if bad:
        raise SystemExit(f"T0 recomputed here differs from stage 1 in {bad}: stop")
    plans = t5_loco_plans(d["Z_loco"], y, d["folds"], n_cls)
    hit = sum(int((p.labels == y[te][p.rows]).sum()) for p, (_, te) in zip(plans, d["folds"]))  # scoring only
    precision = hit / max(sum(len(p.rows) for p in plans), 1)
    if not (close(precision, s1["t5_loco_precision"], 1e-12) and (precision >= T5_MIN_PRECISION) == bool(flags["T5"])):
        raise SystemExit(f"T5 LOCO pseudo-label precision {precision} does not reproduce stage 1's "
                         f"{s1['t5_loco_precision']} or its flag: stop")
    splits = {k: env.load_split(k) for k in ("train", "valid")}  # the test split is not loaded in stage 2
    feats = env.build_feats(splits, groups)
    del splits
    if not np.array_equal(fold_ids(loco_folds(env.loco_cid(feats)), len(y)), fold_ids(d["folds"], len(y))):
        raise SystemExit("LOCO folds recomputed from the stage-2 features differ from stage 0's: stop")
    zero = t5_zero_pseudo_check(env, d, feats, groups, comps)
    log(f"check: T5 code path with no pseudo-labels reproduces stage 0 on fold 0: {zero}")
    # ---- T5
    FIT_LOG.update(lr_fits=0, lr_not_converged=0, text_lr_fits=0, text_lr_not_converged=0)
    pred = t5_predict(env, d, feats, groups, comps, resume=resume, log=log)
    res = t5_evaluate(d, pred["preds"]["loco"], pred["preds"]["valid"], comps)
    if result_mismatch(res["T0"], s1["results"]["T0"]):
        raise SystemExit("T0 changed during stage 2: stop")
    merged = {**s1["results"], "T5": res["T5"]}
    chosen, passed = select_final(merged)
    t5, t0 = res["T5"], res["T0"]
    acceptance = {"loco_mean_T5": loco_mean(t5), "loco_mean_T0": loco_mean(t0),
                  "folds_strictly_better": int((np.array(t5["loco"]) > np.array(t0["loco"])).sum()),
                  "valid_T5": t5["valid"], "valid_T0": t0["valid"],
                  "beats_T0_on_loco": beats_loco(t5["loco"], t0["loco"]), "valid_not_below_T0": t5["valid"] >= t0["valid"],
                  "passes": passes(merged, "T5")}
    folds = d["folds"]
    pseudo = {"loco": [{"fold": f, **plan_summary(p, n_cls, y[te])} for f, (p, (_, te)) in enumerate(zip(plans, folds))],
              "loco_pooled_precision": precision,
              "valid": plan_summary(pred["plans"]["valid"], n_cls, d["y"]["valid"])}  # labels: scoring only
    its = [i for t in pred["info"].values() for v in t.values() for i in v.get("xgb_best_iterations", [])]
    inputs = d["inputs"] + [env.reference, env.stage0_out, *group_cache_files(env.cache, groups)]
    report = {"methods_run": ["T5"], "stage2_run_flags": flags, "t0_groups": list(groups), "components": list(comps),
              "results": {"T5": t5}, "acceptance_T5_vs_T0": acceptance,
              "passed_after_stage2": passed, "selected_after_stage2_provisional": chosen,
              "pseudo_labels": pseudo,
              "settings": {"portion": T5_PORTION, "rounds": 1, "pseudo_weight": T5_PSEUDO_WEIGHT,
                           "stacker": "T0's (pseudo-labelled rows never enter it)", "structure":
                           "LOCO: fold f retrains on its training rows + pseudo-labelled group f; valid: repeat-0 fold "
                           "models retrain on their training rows + pseudo-labelled valid rows, row i <- fold i mod 5"},
              "checks": {"t0_loco_pooled_bal_acc": loco_t0, "reference": ref, "t0_reproduces_stage1": True,
                         "t5_loco_precision_reproduces_stage1": True, "loco_folds_reproduced": True,
                         "zero_pseudo_fold0": zero},
              "convergence": {**FIT_LOG, "xgb_es_fits": len(its), "xgb_max_best_iteration": max(its, default=None),
                              "xgb_hit_4000_cap": any(i + 1 >= 4000 for i in its)},
              "runtime_s": {"per_component": pred["info"], "total": round(time.time() - t_start, 1)},
              "device": sys.modules["train"].DEVICE if "train" in sys.modules else "unknown",
              "code_sha256": code_sha256(),
              "stage1_sha256": hashlib.sha256(s1_bytes).hexdigest(),
              "sha256": {str(p): sha256(p) for p in inputs},
              "outputs_sha256": {str(p): sha256(p) for p in outputs.values()}}
    log(f"  T0  LOCO acc {np.round(t0['loco'], 4).tolist()} mean={loco_mean(t0):.4f}  valid acc={t0['valid']:.4f}")
    log(f"  T5  LOCO acc {np.round(t5['loco'], 4).tolist()} mean={loco_mean(t5):.4f}  valid acc={t5['valid']:.4f}  "
        f"(bal: LOCO {np.mean(t5['loco_bal']):.4f}, valid {t5['valid_bal']:.4f})  passes={acceptance['passes']}")
    log(f"provisional selection after stage 2: {chosen} (final recomputes it); runtime {report['runtime_s']['total']:.0f}s")
    write_new(env.stage2_out, json.dumps(to_json(report), indent=2))


def ci95(correct: np.ndarray) -> list[float]:  # = explore.ci95
    rng = np.random.default_rng(0)
    b = correct[rng.integers(0, len(correct), (10000, len(correct)))].mean(1)
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def score_block(y, preds: dict, ref: str = "T0") -> dict:
    correct_ref = preds[ref].argmax(1) == y
    report = {}
    for m, p in preds.items():
        correct = p.argmax(1) == y
        b, c = int((correct_ref & ~correct).sum()), int((~correct_ref & correct).sum())
        report[m] = {"acc": round(float(correct.mean()), 4), "bal_acc": round(balanced_acc(y, p), 4),
                     "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro")), 4), "ci95": ci95(correct),
                     "mcnemar_vs_T0": {"T0_only": b, "method_only": c,
                                       "p_value": round(binomtest(min(b, c), b + c, 0.5).pvalue, 4) if b + c else 1.0}}
    return report


def stage2_check(env: Env, s2: dict) -> None:
    """Before final's marker (no labels read): the stage-2 output was made from this stage-1 output, and none of its
    inputs or T5 fold files changed since."""
    if s2.get("stage1_sha256") != sha256(env.stage1_out):
        raise SystemExit(f"{env.stage2_out.name} was made from a different {env.stage1_out.name}")
    files = {**s2.get("sha256", {}), **s2.get("outputs_sha256", {})}
    changed = [p for p, h in files.items() if not Path(p).exists() or sha256(Path(p)) != h]
    if not files or changed:
        raise SystemExit(f"stage-2 inputs/outputs changed since stage 2 (or none recorded): {changed}")


def final_plan(env: Env) -> dict:
    """Everything final decides before its marker, reading no labels: integrity checks, the stage-1 + stage-2 results
    and the selection (§5.8 item 6)."""
    require_finalised(env)
    if env.final_out.exists() or env.started.exists():
        raise SystemExit("the final report runs only once (marker or report exists)")
    if not env.stage1_out.exists():
        raise SystemExit("run stage1 first")
    s1 = json.loads(env.stage1_out.read_text(encoding="utf-8"))
    changed = [p for p, h in s1["sha256"].items() if not Path(p).exists() or sha256(Path(p)) != h]
    if changed:
        raise SystemExit(f"stage-1 inputs changed since stage 1: {changed}")
    res, s2 = dict(s1["results"]), None
    flagged = [m for m, ok in s1.get("stage2_run", {}).items() if ok]
    if env.stage2_out.exists():
        s2 = json.loads(env.stage2_out.read_text(encoding="utf-8"))
        overlap = sorted(set(s2["results"]) & set(res))
        if overlap:
            raise SystemExit(f"stage-2 results reuse stage-1 names {overlap}: refusing to merge")
        stage2_check(env, s2)
        res.update(s2["results"])
    elif flagged:
        raise SystemExit(f"stage 2 is required (stage 1 flags {flagged}) but {env.stage2_out.name} is missing: "
                         "run stage2 first")
    chosen, passed = select_final(res)
    if res.get(chosen, {}).get("stage") == 2 and chosen not in STAGE2_IMPLEMENTED:
        raise SystemExit(f"selected {chosen} is a stage-2 method without test code")
    return {"s1": s1, "s2": s2, "res": res, "chosen": chosen, "passed": passed}


T5_SMOKE_ROWS, T5_SMOKE_VA = 1024, 64  # size of final's pre-marker smoke fit (a code-path check, not a result)


def t5_test_smoke(env: Env, comps, groups) -> dict:
    """final, T5 selected, BEFORE the marker: every model of the T5 test path is fitted once on a small subset of
    fold 0 (T5_SMOKE_ROWS training rows) with DUMMY labels (row index mod K) and dummy pseudo-labels (text_lr's
    stage-0 test predictions), and predicts the test features. No labels file is read and nothing is written, so a
    crash here (GPU, TabPFN weights, shapes, features) leaves final re-runnable."""
    quiet = lambda *_: None
    train_x, test_x = env.load_features("train"), env.load_features("test")
    keys = ("oof", "train_fold_id", "train_trackID", "test_folds", "test_trackID")
    text = load_fold_predictions(fold_file(env.cache, TAG_R0, "text_lr", MATCHED_REPEAT), keys)
    ids = {"train": train_x["trackID"].astype(str).to_numpy(), "test": test_x["trackID"].astype(str).to_numpy()}
    if not (np.array_equal(ids["train"], text["train_trackID"]) and np.array_equal(ids["test"], text["test_trackID"])):
        raise SystemExit("smoke: trackIDs of the feature files do not match stage 0's")
    n_cls = text["oof"].shape[1]
    y_dummy = np.arange(len(train_x)) % n_cls  # not labels: only exercises the code path
    tr, va = folds_from_ids(text["train_fold_id"])[0]
    small = [(np.sort(np.random.default_rng(0).choice(tr, min(T5_SMOKE_ROWS, len(tr)), replace=False)),
              va[:T5_SMOKE_VA])]
    plan = t5_plan(matched_target(text["test_folds"]))
    t0 = time.time()
    feats = env.build_feats({"train": train_x, "test": test_x}, groups)
    preds, _ = run_t5_heldout(env, feats, groups, comps, "test", y_dummy, small, plan, text["oof"], text["test_folds"],
                              ids, n_cls, save=False, only=[0], log=quiet)
    bad = [c for c in comps if not (np.isfinite(preds[c][1][0]).all() and np.allclose(preds[c][1][0].sum(1), 1, atol=1e-4))]
    if bad:
        raise SystemExit(f"smoke: {bad} returned invalid test probabilities")
    _free_gpu()
    return {"components": list(comps), "train_rows": len(small[0][0]), "dummy_pseudo_rows": len(plan.rows),
            "seconds": round(time.time() - t0, 1)}


def t5_test_predictions(env: Env, comps, groups, log=print) -> dict:
    """final, T5 selected (§5.7, §5.17): pseudo-label test from T0's matched-structure test predictions, retrain the
    6 base models on every repeat-0 fold (training rows + pseudo-labelled test rows) and stack with T0's stacker.
    Reads the train labels and the test FEATURES only; the test labels are loaded afterwards, for scoring."""
    train, test_x = env.load_split("train"), env.load_features("test")
    le = LabelEncoder().fit(train["genre"])
    y, n_cls = le.transform(train["genre"]), len(le.classes_)
    ids = {"train": train["trackID"].astype(str).to_numpy(), "test": test_x["trackID"].astype(str).to_numpy()}
    folds = repeat0_folds(y)
    r0 = []
    for c in comps:
        p = fold_file(env.cache, TAG_R0, c, MATCHED_REPEAT)
        dd = load_fold_predictions(p, ("oof", "train_fold_id", "train_trackID", "test_folds", "test_trackID"))
        if not (np.array_equal(dd["train_trackID"], ids["train"]) and np.array_equal(dd["test_trackID"], ids["test"])
                and np.array_equal(dd["train_fold_id"], fold_ids(folds, len(y)))):
            raise SystemExit(f"{p.name}: trackIDs or folds do not match the loaded splits")
        r0.append(dd)
    Z_train = stack_features([dd["oof"] for dd in r0])
    plan, p_t0 = t5_target_plan(Z_train, y, stack_features([matched_target(dd["test_folds"]) for dd in r0]), n_cls)
    feats = env.build_feats({"train": train, "test": test_x}, groups)
    text = r0[list(comps).index("text_lr")]
    t_start = time.time()
    preds, info = run_t5_heldout(env, feats, groups, comps, "test", y, folds, plan, text["oof"], text["test_folds"],
                                 ids, n_cls, log=log)
    p_t5 = stacker_proba(fit_stacker(Z_train, y, n_cls),
                         stack_features([matched_target(preds[c][1]) for c in comps]), n_cls)
    files = [fold_file(env.cache, T5_TAGS["test"], c, MATCHED_REPEAT) for c in comps]
    return {"p_t0": p_t0, "p": p_t5, "plan": plan, "info": info, "seconds": round(time.time() - t_start, 1),
            "outputs_sha256": {str(p): sha256(p) for p in files}}


def cmd_final(env: Env, log=print) -> None:
    plan = final_plan(env)
    s1, s2, chosen, passed = plan["s1"], plan["s2"], plan["chosen"], plan["passed"]
    comps, groups = tuple(s1["components"]), tuple(s1.get("t0_groups", ()))
    smoke = None
    if chosen == "T5":  # pre-checks for the T5 test path, still before the marker and without any label
        t5_files = [fold_file(env.cache, T5_TAGS["test"], c, MATCHED_REPEAT) for c in comps]
        if any(p.exists() for p in t5_files):
            raise SystemExit("t5te_* files exist: they can only come from an earlier final attempt")
        if None in (env.build_feats, env.builders, env.load_features):
            raise SystemExit("T5 is selected: final needs the feature builder and the fit factories (GPU)")
        if feature_inputs_changed(env):
            raise SystemExit(f"feature caches changed since stage 0: {feature_inputs_changed(env)}")
        smoke = t5_test_smoke(env, comps, groups)
        log(f"T5 test path smoke (before the marker, dummy labels): {smoke}")
    write_new(env.started, json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "selected": chosen}))
    # valid first: T0 must reproduce stage 1's valid accuracy (and T5 stage 2's results) before any test label is read
    dv = load_project(env, comps, ("valid",), with_loco=s2 is not None)
    t0v = acc(dv["y"]["valid"], stacker_proba(fit_stacker(dv["Z_train"], dv["y"]["train"], dv["n_cls"]),
                                              dv["Z"]["valid"], dv["n_cls"]))
    if not close(t0v, s1["results"]["T0"]["valid"], 1e-12):
        raise SystemExit(f"T0 valid acc {t0v} != stage 1's {s1['results']['T0']['valid']}: stop")
    recheck = None
    if s2 is not None:
        bad = result_mismatch(t5_results_from_files(env, dv, comps), s2["results"]["T5"])
        if bad:
            raise SystemExit(f"T5 recomputed from the t5 fold files differs from {env.stage2_out.name} in {bad}: stop")
        recheck = "T5 LOCO and valid results recomputed from the t5loco_/t5r0_ files: identical"
    t5 = t5_test_predictions(env, comps, groups, log) if chosen == "T5" else None
    d = load_project(env, comps, ("valid", "test"), with_loco=False, with_t4=True)  # the test labels are read here
    y_tr, n_cls = d["y"]["train"], d["n_cls"]
    preds, _, weights = adapt(d["Z_train"], y_tr, d["Z"]["test"], n_cls)
    w_name = s1["combo"].split("+", 1)[1]
    preds[s1["combo"]], _ = adapt_combo(d["Z_train"], y_tr, preds[w_name], n_cls, weights[w_name])
    t5_report = None
    if t5 is not None:
        if not np.array_equal(t5["p_t0"], preds["T0"]):
            raise SystemExit("T0's test predictions used for the pseudo-labels differ from T0's scored ones: stop")
        preds["T5"] = t5["p"]
        t5_report = {"pseudo_labels": plan_summary(t5["plan"], n_cls, d["y"]["test"]),  # precision: diagnostic
                     "runtime_s": t5["seconds"], "per_component": t5["info"], "outputs_sha256": t5["outputs_sha256"],
                     "pre_marker_smoke": smoke, "code_sha256": code_sha256()}
    test = score_block(d["y"]["test"], preds)
    for m in test:
        test[m]["selected"] = m == chosen
        log(f"  {m:<8s} test acc {test[m]['acc']:.4f}{'   <- selected' if m == chosen else ''}")
    t0 = fit_stacker(d["Z_train"], y_tr, n_cls)  # T4, report-only: T0's stacker on T4-matched target predictions
    exploratory = {}
    for h in ("valid", "test"):
        p = {"T0": stacker_proba(t0, d["Z"][h], n_cls), "T4": stacker_proba(t0, d["Z_t4"][h], n_cls)}
        exploratory[h] = score_block(d["y"][h], p)
        log(f"  T4 (exploratory) {h} acc {exploratory[h]['T4']['acc']:.4f} vs T0 {exploratory[h]['T0']['acc']:.4f}")
    write_new(env.final_out, json.dumps(to_json({
        "selected": chosen, "passed": passed, "components": list(comps),
        "structure": "repeat 0, one fold model per target row (section 5.12 item 3); the main-track S* figure is separate",
        "stage2_merged": sorted(s2["results"]) if s2 else [], "stage2_results_recheck": recheck,
        "test": test, "t5_test": t5_report, "exploratory_T4_not_selectable": exploratory,
        "sha256_test_inputs": {str(p): sha256(p) for p in data_files(env, ("test",))}}), indent=2))


# ============================================================================= synthetic self-test
class Checks:
    def __init__(self):
        self.failed: list[str] = []

    def __call__(self, name: str, ok, detail: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            self.failed.append(name)


def raises(fn, exc=SystemExit, text: str = "") -> bool:
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def nll(y, p) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def draw_by_class(rng, y_pool, idx_pool, pi, n) -> np.ndarray:
    """Pure label shift: draw n rows from idx_pool with class proportions pi (p(x|y) untouched)."""
    counts = np.round(np.asarray(pi) * n).astype(int)
    return np.concatenate([rng.choice(idx_pool[y_pool[idx_pool] == k], c, replace=False) for k, c in enumerate(counts)])


def selftest_em(chk: Checks) -> None:
    print("A. EM recovers a known target prior (exact Gaussian posteriors)")
    rng = np.random.default_rng(0)
    k, d = 4, 5
    mu = rng.normal(0, 1.2, (k, d))
    pi_s, pi_t = np.array([.55, .25, .15, .05]), np.array([.10, .20, .30, .40])
    yt = rng.choice(k, 5000, p=pi_t)
    Xt = mu[yt] + rng.normal(size=(len(yt), d))
    post = softmax(-0.5 * ((Xt[:, None, :] - mu[None]) ** 2).sum(2) + np.log(pi_s), axis=1)
    pi_hat, _, it = em_prior(post, pi_s)
    err = np.abs(pi_hat - pi_t).sum()
    chk("EM prior, oracle posteriors", err < 0.05, f"L1 error {err:.4f} (tol 0.05), {it} iterations, "
        f"pi_hat={np.round(pi_hat, 3).tolist()}")


def selftest_label_shift(chk: Checks) -> None:
    print("B. Label shift: class-balanced model + BCTS + EM vs no correction")
    from sklearn.datasets import make_classification
    rng = np.random.default_rng(1)
    X, y = make_classification(n_samples=40000, n_features=20, n_informative=8, n_redundant=4, n_classes=4,
                               n_clusters_per_class=2, class_sep=1.0, flip_y=0.0, random_state=0)
    half = rng.permutation(len(y))
    pi_s, pi_t = np.array([.55, .25, .15, .05]), np.array([.10, .20, .30, .40])
    s_idx = draw_by_class(rng, y, half[:20000], pi_s, 8000)
    t_idx = draw_by_class(rng, y, half[20000:], pi_t, 2000)
    Xs, ys, Xt, yt = X[s_idx], y[s_idx], X[t_idx], y[t_idx]
    p_t0 = stacker_proba(fit_stacker(Xs, ys, 4), Xt, 4)
    p_t1, info = t1_adapt(stacker_oof(Xs, ys, 4), ys, p_t0)
    emp = np.bincount(ys, minlength=4) / len(ys)
    err_t1 = np.abs(np.array(info["pi_target"]) - pi_t).sum()
    chk("pi_s = mean calibrated OOF prob = empirical prior", np.abs(np.array(info["pi_source"]) - emp).max() < 1e-4,
        f"max diff {np.abs(np.array(info['pi_source']) - emp).max():.2e}, T={info['temperature']:.3f}")
    chk("BCTS converged (first-order residual recorded)", info["bcts_success"] and info["bcts_grad_max"] < 1e-6,
        f"success={info['bcts_success']}, max |grad| {info['bcts_grad_max']:.1e}, {info['bcts_nit']} iterations")
    chk("BCTS+EM target prior", err_t1 < 0.10, f"L1 error {err_t1:.4f} (tol 0.10), "
        f"pi_hat={np.round(info['pi_target'], 3).tolist()}")
    a0, a1 = acc(yt, p_t0), acc(yt, p_t1)
    n0, n1 = nll(yt, p_t0), nll(yt, p_t1)
    chk("BCTS+EM beats no correction (accuracy, the selection metric)", a1 > a0, f"{a0:.4f} -> {a1:.4f}")
    chk("BCTS+EM beats no correction (NLL)", n1 < n0, f"{n0:.4f} -> {n1:.4f}")
    print(f"      info: balanced accuracy {balanced_acc(yt, p_t0):.4f} -> {balanced_acc(yt, p_t1):.4f} "
          "(theory: label-shift correction is not expected to raise balanced accuracy)")
    pi_u, _, _ = em_prior(p_t0, np.full(4, .25))
    pi_e, _, _ = em_prior(p_t0, emp)
    eu, ee = np.abs(pi_u - pi_t).sum(), np.abs(pi_e - pi_t).sum()
    chk("raw balanced outputs: uniform pi_s beats empirical pi_s", eu < ee,
        f"L1 error uniform {eu:.4f} vs empirical {ee:.4f} (empirical double-counts the prior)")


def true_log_ratio_blobs(X, centres, w_s, w_t) -> np.ndarray:
    sq = -0.5 * ((X[:, None, :] - centres[None]) ** 2).sum(2)
    return logsumexp(sq + np.log(w_t), axis=1) - logsumexp(sq + np.log(w_s), axis=1)


def selftest_weights(chk: Checks) -> None:
    print("C. Importance weights vs the true density ratio (n_s=7000, n_t=450, as in the project)")
    rng = np.random.default_rng(2)
    d, ns, nt = 8, 7000, 450
    delta = np.r_[0.6, -0.4, 0.3, np.zeros(d - 3)]
    Xs, Xt = rng.normal(size=(ns, d)), rng.normal(size=(nt, d)) + delta
    true = Xs @ delta - delta @ delta / 2
    w2, d2 = domain_weights(Xs, Xt)
    w3, _ = cluster_weights(Xs, Xt)
    r2, r3 = spearmanr(w2, true)[0], spearmanr(w3, true)[0]
    chk("T2s, Gaussian mean shift (log-linear ratio)", r2 >= 0.8,
        f"Spearman {r2:.3f} (tol 0.8); domain AUC {d2['domain_auc']:.3f}, ESS {d2['ess']:.0f}, "
        f"truncated {d2['truncated_frac']:.3%}")
    print(f"      info: T3s on the same data Spearman {r3:.3f}")
    centres = rng.normal(0, 4, (10, d))
    w_s, w_t = np.full(10, .1), rng.dirichlet(np.ones(10))
    bs, bt = rng.choice(10, ns, p=w_s), rng.choice(10, nt, p=w_t)
    Xs, Xt = centres[bs] + rng.normal(size=(ns, d)), centres[bt] + rng.normal(size=(nt, d))
    true = true_log_ratio_blobs(Xs, centres, w_s, w_t)
    w3, d3 = cluster_weights(Xs, Xt)
    w2, _ = domain_weights(Xs, Xt)
    r3, r2 = spearmanr(w3, true)[0], spearmanr(w2, true)[0]
    chk("T3s, mixture-weight shift (cluster-constant ratio)", r3 >= 0.8,
        f"Spearman {r3:.3f} (tol 0.8); ESS {d3['ess']:.0f}, target per cluster {d3['target_per_cluster']}")
    print(f"      info: T2s on the same data Spearman {r2:.3f}")
    chk("weights have mean 1 and respect the sqrt(n) cap", abs(w2.mean() - 1) < 1e-12 and abs(w3.mean() - 1) < 1e-12
        and d3["max_weight"] <= np.sqrt(ns) * 1.01, f"max T3s weight {d3['max_weight']:.2f}, cap {np.sqrt(ns):.1f}")


def selftest_weighted_stacker(chk: Checks) -> None:
    print("D. Weighted stacker")
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=6000, n_features=16, n_informative=8, n_classes=5, n_clusters_per_class=1,
                               weights=[.4, .25, .15, .12, .08], random_state=3)
    ref = LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced").fit(X, y).predict_proba(X)
    one = stacker_proba(fit_stacker(X, y, 5, np.ones(len(y))), X, 5)
    chk("w == 1 reproduces class_weight='balanced'", np.abs(one - ref).max() < 1e-6, f"max |dp| {np.abs(one - ref).max():.2e}")
    cvp = cross_val_predict(LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced"), X, y,
                            cv=StratifiedKFold(CAL_FOLDS, shuffle=True, random_state=CAL_SEED), method="predict_proba")
    chk("nested OOF = stack_cv_score's cross_val_predict (r=0)", np.abs(stacker_oof(X, y, 5) - cvp).max() < 1e-12,
        f"max |dp| {np.abs(stacker_oof(X, y, 5) - cvp).max():.2e}")
    rng = np.random.default_rng(4)
    w = np.exp(rng.normal(0, 1, len(y)))
    p = stacker_proba(fit_stacker(X, y, 5, w), X, 5)
    s = stacker_weights(y, w, 5)
    tot = np.bincount(y, weights=s)
    chk("non-uniform weights: valid probabilities, classes re-balanced, sum n", np.allclose(p.sum(1), 1)
        and np.isfinite(p).all() and np.allclose(tot, tot.mean()) and abs(s.sum() - len(y)) < 1e-6,
        f"weighted class totals {np.round(tot, 1).tolist()}")
    Xs = rng.normal(size=(7000, 6))
    Xt = rng.normal(size=(450, 6)) + np.r_[1.0, 0.5, 0, 0, 0, 0]
    label = lambda Z: (np.sin(2 * Z[:, 0]) + Z[:, 1] ** 2 - 1 > 0).astype(int) + (Z[:, 2] > 0.5)
    ys, yt = label(Xs), label(Xt)
    w2, _ = domain_weights(Xs, Xt)
    p0, p2 = stacker_proba(fit_stacker(Xs, ys, 3), Xt, 3), stacker_proba(fit_stacker(Xs, ys, 3, w2), Xt, 3)
    print(f"      info: misspecified covariate shift, target acc T0 {acc(yt, p0):.4f} vs T2s {acc(yt, p2):.4f} "
          f"(bal {balanced_acc(yt, p0):.4f} vs {balanced_acc(yt, p2):.4f})")


def synthetic_project(seed: int = 5):
    """In-memory stand-in: 3 base models, LOCO OOF, repeat-0 per-fold main-track run, shifted 'valid'."""
    from sklearn.datasets import make_classification
    from sklearn.naive_bayes import GaussianNB
    rng = np.random.default_rng(seed)
    X, y = make_classification(n_samples=6000, n_features=12, n_informative=6, n_redundant=2, n_classes=4,
                               n_clusters_per_class=2, weights=[.4, .3, .2, .1], class_sep=1.2, random_state=seed)
    in_valid = rng.random(len(y)) < 1 / (1 + np.exp(-(X[:, 0] - 2.0)))
    Xtr, ytr, Xva, yva = X[~in_valid], y[~in_valid], X[in_valid], y[in_valid]
    bases = [lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), lambda: GaussianNB(),
             lambda: LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")]
    cols = [slice(None), slice(None), slice(0, 6)]

    def make_fit(make, c):
        def fit(Xp, yp, tr, va, evals):
            m = make().fit(Xp[tr][:, c], yp[tr])
            return m.predict_proba(Xp[va][:, c]), {k: m.predict_proba(e[:, c]) for k, e in evals.items()}
        return fit

    cid = KMeans(LOCO_K, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(Xtr))
    folds = loco_folds(cid)
    main_folds = repeat0_folds(ytr)
    loco_oof, files = [], []
    for make, c in zip(bases, cols):
        loco_oof.append(run_cv_keep_folds(make_fit(make, c), Xtr, ytr, {}, folds, 4)[0])
        oof, ev_mean, ev_folds, fid = run_cv_keep_folds(make_fit(make, c), Xtr, ytr, {"valid": Xva}, main_folds, 4)
        buf = io.BytesIO()
        save_fold_predictions(buf, oof, fid, ev_folds)
        buf.seek(0)
        files.append((load_fold_predictions(buf, ("oof", "train_fold_id", "valid_folds")), ev_mean, ev_folds))
    return dict(Z_loco=stack_features(loco_oof), y=ytr, folds=folds, cid=cid,
                Z_train=stack_features([f[0]["oof"] for f in files]),
                Z_valid=stack_features([matched_target(f[0]["valid_folds"]) for f in files]),
                y_valid=yva, files=files, main_folds=main_folds)


def selftest_fold_format(chk: Checks, s: dict) -> None:
    print("E. Per-fold prediction format, matched structure, inner split")
    loaded, ev_mean, ev_folds = s["files"][0]
    acc_ref = np.zeros_like(ev_mean["valid"])
    for f in range(len(s["main_folds"])):
        acc_ref += ev_folds["valid"][f] / len(s["main_folds"])
    chk("mean of per-fold predictions = train.run_cv accumulation (bit-identical)",
        np.array_equal(ev_mean["valid"], acc_ref), "run_cv_keep_folds keeps run_cv's averaged output unchanged")
    fid = loaded["train_fold_id"]
    chk("save/load round trip and fold ids", np.array_equal(loaded["valid_folds"], ev_folds["valid"])
        and all(np.array_equal(np.flatnonzero(fid == f), np.sort(va)) for f, (_, va) in enumerate(s["main_folds"])),
        f"shape {loaded['valid_folds'].shape}")
    m = matched_target(loaded["valid_folds"])
    i = np.arange(len(m))
    chk("target row i takes fold model (i mod 5)", np.array_equal(m, loaded["valid_folds"][i % 5, i]),
        f"{len(m)} valid rows, folds used {np.bincount(i % 5).tolist()}")
    chk("format rejects wrong shapes", raises(lambda: save_fold_predictions(
        io.BytesIO(), loaded["oof"], fid, {"valid": loaded["valid_folds"][:, :, :2]}), ValueError), "K mismatch")
    y = s["y"]
    tr = s["main_folds"][0][0]
    itr, iva = inner_split(y, tr)
    strat = np.abs(np.bincount(y[iva], minlength=4) / len(iva) - np.bincount(y[tr], minlength=4) / len(tr)).max()
    y1 = y.copy()
    y1[tr[0]] = 4  # a class with a single training row -> non-stratified fallback
    j_tr, j_va = inner_split(y1, tr)
    chk("inner early-stopping split: 85/15 of the fold's training rows only, stratified, fallback",
        set(itr) | set(iva) == set(tr) and not set(itr) & set(iva) and abs(len(iva) / len(tr) - 0.15) < 0.01
        and strat < 0.01 and set(j_tr) | set(j_va) == set(tr), f"{len(itr)}/{len(iva)} rows, max class-share gap {strat:.4f}")


def selftest_driver(chk: Checks, s: dict) -> None:
    print("F. Stage-1 evaluation on the in-memory stand-in")
    quiet = lambda *_: None
    out = evaluate_stage1(s["Z_loco"], s["y"], s["folds"], s["Z_train"], s["y"], s["Z_valid"], s["y_valid"], 4, log=quiet)
    ref = cross_val_predict(LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced"),
                            s["Z_loco"], s["y"], groups=s["cid"], cv=GroupKFold(LOCO_FOLDS), method="predict_proba")
    pooled = np.zeros_like(ref)
    for f, (_, te) in enumerate(s["folds"]):
        pooled[te] = out["_preds"][f"loco{f}"]["T0"]
    r = out["results"]
    chk("T0 reproduces explore3.loco_score's stacker", np.abs(pooled - ref).max() < 1e-12
        and close(r["T0"]["loco_pooled_bal"], balanced_acc(s["y"], ref), 1e-12)
        and close(pooled_t0(s["Z_loco"], s["y"], s["folds"], 4), balanced_acc(s["y"], ref), 1e-12),
        f"max |dp| {np.abs(pooled - ref).max():.2e}; pooled bal-acc {r['T0']['loco_pooled_bal']:.4f}")
    metric_ok = all(np.allclose(r[m]["loco"], [acc(s["y"][te], out["_preds"][f"loco{f}"][m])
                                               for f, (_, te) in enumerate(s["folds"])])
                    and r[m]["valid"] == acc(s["y_valid"], out["_preds"]["valid"][m]) for m in r)
    chk("selection metric is target accuracy; balanced accuracy kept as secondary", metric_ok
        and all(len(v["loco_bal"]) == LOCO_FOLDS and "valid_bal" in v for v in r.values()), "loco/valid = accuracy")
    cv = out["convergence"]
    chk("convergence recorded explicitly", cv["lr_fits"] > 0 and cv["lr_not_converged"] == 0 and cv["bcts_all_success"]
        and cv["em_all_converged"], f"{cv}")
    y2 = s["y"].copy()
    te0 = s["folds"][0][1]
    y2[te0] = np.random.default_rng(9).permutation(y2[te0])
    out2 = evaluate_stage1(s["Z_loco"], y2, s["folds"], s["Z_train"], s["y"], s["Z_valid"], s["y_valid"], 4, log=quiet)
    same = all(np.array_equal(out["_preds"]["loco0"][m], out2["_preds"]["loco0"][m]) for m in ("T0", "T1", "T2s", "T3s"))
    chk("nested by group: shuffling a fold's held-out labels leaves its predictions unchanged", same,
        "T0/T1/T2s/T3s identical on loco0")
    json.dumps(to_json(out))
    ok = set(r) == {"T0", "T1", "T2s", "T3s", out["combo"]} and "T4" not in out["stage2_run"]
    chk("results complete, JSON-serialisable, T4 not a stage-2 candidate", ok,
        f"methods {sorted(r)}; selected {out['selected']}; stage-2 runs {out['stage2_run']}")
    t0 = {"stage": 1, "loco": [.5] * 5, "valid": .6}
    fake = {"T0": t0, "T1": {"stage": 1, "loco": [.51, .51, .51, .51, .49], "valid": .6},
            "T2s": {"stage": 1, "loco": [.52, .52, .52, .40, .52], "valid": .61},
            "T3s": {"stage": 1, "loco": [.53] * 5, "valid": .59},
            "T2": {"stage": 2, "loco": [.53, .53, .53, .53, .49], "valid": .6},
            "T4": {"stage": 2, "loco": [.9] * 5, "valid": .9}}
    chosen, passed = select_final(fake)
    chk("selection rule on hand-made scores (T4 ignored)", chosen == "T2" and passed == {"T1": True, "T2s": False,
        "T3s": False, "T2": True}, f"chosen {chosen}, passed {passed}")
    fake["T1+T2"] = {"stage": 2, "loco": [.54] * 5, "valid": .6}
    chosen, passed = select_final(fake)
    chk("combination T1+W chosen only when it beats both parts", chosen == "T1+T2" and passed["T1+T2"], f"chosen {chosen}")
    comps = list(S_STAR)
    ok = close(check_reference({"components": comps, "loco_pooled_bal_acc": 0.5}, comps), 0.5, 0) and all(
        raises(lambda b=b: check_reference(b, comps)) for b in (
            {"components": comps[:-1], "loco_pooled_bal_acc": 0.5}, {"components": comps},
            {"components": comps, "loco_pooled_bal_acc": "0.5"}, {"components": comps, "loco_pooled_bal_acc": float("nan")}))
    chk("reference checks are NaN-safe and validate the schema", ok and not close(float("nan"), 0.5, 1.0),
        "wrong components / missing / non-numeric / NaN all stop")


# ---------------------------------------------------------------------------- end-to-end on synthetic files
GENRES = ("folk", "jazz", "metal", "pop")
N_SYN = 10  # synthetic "audio+meta" columns


def synthetic_splits(seed: int = 7) -> dict[str, pd.DataFrame]:
    from sklearn.datasets import make_classification
    rng = np.random.default_rng(seed)
    X, y = make_classification(n_samples=1500, n_features=N_SYN, n_informative=6, n_redundant=2, n_classes=4,
                               n_clusters_per_class=2, weights=[.4, .3, .2, .1], class_sep=1.3, random_state=seed)
    noisy = np.where(rng.random(len(y)) < 0.5, rng.integers(0, 4, len(y)), y)  # half the rows: words of a random class
    words = [" ".join([f"w{c}_{j}" for j in rng.integers(0, 8, 2)] + [f"n{j}" for j in rng.integers(0, 30, 8)])
             for c in noisy]
    df = pd.DataFrame(X, columns=[f"f{j}" for j in range(N_SYN)])
    df.insert(0, "trackID", rng.permutation(len(y)) + 100000)
    df["tags"], df["genre"] = words, np.array(GENRES)[y]
    held = rng.random(len(y)) < 0.3 / (1 + np.exp(-(X[:, 0] - 0.5)))  # covariate-shifted held-out rows
    hidx = np.flatnonzero(held)
    return {"train": df[~held].reset_index(drop=True), "valid": df.iloc[hidx[::2]].reset_index(drop=True),
            "test": df.iloc[hidx[1::2]].reset_index(drop=True)}


def synthetic_qemb(splits: dict, seed: int = 11, d: int = 48) -> dict[str, np.ndarray]:
    """Stand-in for r3_qemb.npz (keys train/valid/test): two L2-normalised halves ('tags', 'title') of d dims each;
    the tags half is weakly class-dependent (half the rows point at a random class), the title half is noise."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(len(GENRES), d))
    out = {}
    for k, df in splits.items():
        cls = pd.Categorical(df["genre"], categories=list(GENRES)).codes
        cls = np.where(rng.random(len(cls)) < 0.5, rng.integers(0, len(GENRES), len(cls)), cls)
        halves = [centres[cls] * 0.6 + rng.normal(size=(len(cls), d)), rng.normal(size=(len(cls), d))]
        out[k] = np.hstack([h / np.linalg.norm(h, axis=1, keepdims=True) for h in halves]).astype(np.float32)
    return out


def synthetic_features(splits: dict, groups=(), cache: Path | None = None) -> dict:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    cols = [f"f{j}" for j in range(N_SYN)]
    tr = splits["train"]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0).fit(
        tr[cols].to_numpy(np.float64))
    vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True).fit(tr["tags"])
    svd = TruncatedSVD(8, random_state=0).fit(vec.transform(tr["tags"]))
    sc = StandardScaler().fit(svd.transform(vec.transform(tr["tags"])))

    def transform(df):
        text = vec.transform(df["tags"]).astype(np.float32).tocsr()
        return {"num": qt.transform(df[cols].to_numpy(np.float64)).astype(np.float32),
                "raw": df[cols].to_numpy(np.float32), "text": text,
                "svd": sc.transform(svd.transform(text)).astype(np.float32),
                "cat": (df["trackID"].to_numpy() % 3)[:, None].astype(int)}

    feats = {"pool": transform(tr), **{k: transform(v) for k, v in splits.items() if k != "train"}}
    return add_t0_features(feats, splits, groups, cache, cols, N_SYN)  # same code path as the project


def fit_level2_standin(X, y, tr, va, evals):
    """CPU stand-in for TabPFN (same inputs: raw + text_oof); TabPFN itself needs its weights and a GPU."""
    M = lambda d: np.hstack([d["raw"], d["text_oof"]])
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(M(X)[tr], y[tr])
    return clf.predict_proba(M(X)[va]), {k: clf.predict_proba(M(e)) for k, e in evals.items()}


def synthetic_env(root: Path) -> Env:
    """Synthetic CSVs + a synthetic r3_qemb.npz; features and fit factories go through the project's own code
    (add_t0_features, make_builders); only MLP seeds (1) and TabPFN (a CPU stand-in) differ."""
    data, cache, out = root / "data", root / "cache", root / "outputs"
    for p in (data, cache, out):
        p.mkdir(parents=True)
    splits = synthetic_splits()
    for k, df in splits.items():
        df.drop(columns="genre").to_csv(data / f"{k}_features.csv", index=False)
        df[["trackID", "genre"]].to_csv(data / f"{k}_labels.csv", index=False)
    np.savez(cache / "r3_qemb.npz", **synthetic_qemb(splits))

    def load_split(name):  # mirrors train.load_split
        x, yl = pd.read_csv(data / f"{name}_features.csv"), pd.read_csv(data / f"{name}_labels.csv")
        df = x.merge(yl, on="trackID", how="inner", validate="one_to_one")
        df["tags"] = df["tags"].fillna("")
        return df

    def load_features(name):  # mirrors project_env's: the features file only
        x = pd.read_csv(data / f"{name}_features.csv")
        x["tags"] = x["tags"].fillna("")
        return x

    build_feats = lambda splits_, groups: synthetic_features(splits_, groups, cache)
    builders = lambda feats, eval_keys, groups: make_builders(feats, eval_keys, groups, N_SYN, mlp_seeds=1,
                                                              tabpfn=fit_level2_standin)
    loco_cid = lambda feats: KMeans(LOCO_K, n_init=10, random_state=0).fit_predict(feats["pool"]["num"][:, :N_SYN])
    return Env(cache, out, data, load_split, build_feats, loco_cid, builders, guard=False, load_features=load_features)


class _RunnerProbe:
    """Just enough of explore.Runner for Runner(3).mlp / .xgb_stack to hand back their name and inputs."""

    def __init__(self, feats):
        self.feats, self.evals = feats, {k: feats[k] for k in ("valid", "test")}

    def _set_text_oof(self, r):
        pass

    def _lazy(self, key, build):
        return build

    def _cv(self, name, fit, r):
        return name, fit


def selftest_round3_inputs(chk: Checks, root: Path) -> None:
    print("G0. T0 = S* + qemb: names, round-3 inputs and qemb features against explore / explore3 (synthetic)")
    import explore as E
    import explore3 as X3
    import train as T
    q3 = ("qemb",)
    want = ("text_lr", "xgb_audio", "mlp_r3_qemb", "xgb_stack_r3_qemb", "tabm", "tabpfn")
    sel = root / "explore3_results.json"
    sel.write_text(json.dumps({"summary": {"selected": "S*+qemb"}}), encoding="utf-8")
    ok = (all(variant_name(g) == X3.vname(g) for g in ((), q3)) and t0_components(()) == S_STAR
          and t0_components(q3) == want and parse_selection("S*") == () and registered_t0_groups(sel) == q3
          and [is_level2(c) for c in want] == [False, False, False, True, False, True]
          and all(raises(lambda s=s: parse_selection(s)) for s in ("C3", "S*+", "qemb"))
          and all(raises(lambda g=g: check_groups(g), text="supports") for g in (("km",), ("llm",), ("em",), q3 * 2)))
    chk("T0 component names, registered-selection parsing, unsupported groups rejected", ok,
        f"S*+qemb -> {list(t0_components(q3))}")
    if ROUND3_RESULTS.exists():
        print(f"      info: {ROUND3_RESULTS.name} summary.selected -> T0 groups {list(registered_t0_groups())}")
    splits = synthetic_splits()
    cache = root / "g0_cache"
    cache.mkdir()
    song = synthetic_qemb(splits)
    np.savez(cache / "r3_qemb.npz", **song)
    feats = synthetic_features(splits, q3, cache)
    ref = {k: dict(feats[k]) for k in ("pool", "valid", "test")}  # explore3's own function, km / em stubbed out
    stub = lambda Xpool, Xs, method, k=32: ({kk: np.zeros((len(v), 1), np.float32) for kk, v in Xs.items()}, 0.0)
    saved = X3.cluster_distances
    X3.cluster_distances = stub
    try:
        X3.add_round3_features(ref, {"llm": {k: np.zeros((len(ref[k]["raw"]), 8), np.float32) for k in ref},
                                     "qemb": {"pool": song["train"], "valid": song["valid"], "test": song["test"]}})
    finally:
        X3.cluster_distances = saved
    same = all(np.array_equal(feats[k][f], ref[k][f]) and feats[k][f].dtype == ref[k][f].dtype
               for k in ref for f in ("qemb_raw", "qemb_std"))
    t4_same = all(feats[f"{h}_t4"][f] is feats[h][f] for h in ("valid", "test") for f in ("qemb_raw", "qemb_std"))
    chk("qemb features = explore3.add_round3_features (PCA-64 + scaler on pool only); T4 copies keep them", same
        and t4_same and feats["pool"]["qemb_std"].shape[1] == QEMB_PCA, f"qemb_raw {feats['valid']['qemb_raw'].shape}")
    chk("read_group_caches rejects a missing cache or misaligned rows", raises(
        lambda: read_group_caches(root, q3, {"train": 1, "valid": 1, "test": 1}), text="missing") and raises(
        lambda: read_group_caches(cache, q3, {"train": 5, "valid": 5, "test": 5}), text="expected"), "")
    saved = E.make_fit_mlp, T.make_fit_xgb
    E.make_fit_mlp, T.make_fit_xgb = (lambda G, *a, **kw: G), (lambda keys, *a, **kw: tuple(keys))
    try:
        probes = {(): [X3.Runner3.mlp(_RunnerProbe(feats), (), 0), X3.Runner3.xgb_stack(_RunnerProbe(feats), (), 0),
                       E.Runner.mlp(_RunnerProbe(feats), "F0", 0), E.Runner.xgb_stack(_RunnerProbe(feats), "F0", 0)],
                  q3: [X3.Runner3.mlp(_RunnerProbe(feats), q3, 0), X3.Runner3.xgb_stack(_RunnerProbe(feats), q3, 0)]}
        detail, ok = [], True
        for g, found in probes.items():
            comps = t0_components(g)
            for (m_name, build), (x_name, keys) in zip(found[::2], found[1::2]):
                G = build()
                ok &= m_name == comps[2] and x_name == comps[3] and keys == xgb_stack_keys(g)
                ok &= all(np.array_equal(G[k].cpu().numpy(), mlp_input(feats[k], g)) for k in ("pool", "valid", "test"))
            detail.append(f"{comps[2]}: {mlp_input(feats['pool'], g).shape[1]} cols, {comps[3]}: {list(xgb_stack_keys(g))}")
    finally:
        E.make_fit_mlp, T.make_fit_xgb = saved
    chk("mlp / xgb_stack names and inputs = explore3.Runner3 (and explore.Runner for S*)", ok, "; ".join(detail))


class EarlyStoppingSpy:
    """Self-test only. While active, every early-stopping set used by the stage-0 wrappers is compared with the T5
    pseudo-labelled rows of that fit (the `extra` of the inner split that precedes it). Rows are identified by index
    (inner split, TabM) or by a feature value unique to the row (XGB matrix column 0 = raw[:, 0]; MLP input column
    q_col = qemb_std[:, 0]), over the stage-2 row space train rows 0..n-1 + valid rows n.."""

    def __init__(self, raw0: np.ndarray, q0: np.ndarray, q_col: int):
        self.raw0, self.q0, self.q_col = raw0, q0, q_col
        self.extra = np.array([], int)
        self.n = {"inner": 0, "xgb_es": 0, "xgb_refit": 0, "mlp": 0, "tabm": 0}
        self.violations: list[str] = []

    def _flag(self, what: str, bad: bool) -> None:
        if bad:
            self.violations.append(what)

    def __enter__(self):
        import explore as E
        import train as T
        import xgboost as xgb
        g, spy = globals(), self
        self.saved = (g["inner_split"], xgb.XGBClassifier.__dict__["fit"], T.train_mlp, E.train_tabm)
        real_inner, real_xgb, real_mlp, real_tabm = self.saved

        def inner(y, tr, extra=None):
            itr, iva = real_inner(y, tr, extra)
            spy.extra = np.asarray([] if extra is None else extra, dtype=int)
            if len(spy.extra):
                spy.n["inner"] += 1
                spy._flag("inner", bool(np.isin(iva, spy.extra).any() or not np.isin(spy.extra, itr).all()
                                        or not np.isin(iva, tr).all()))
            return itr, iva

        def xgb_fit(model, X, y, **kw):
            e = spy.raw0[spy.extra]
            if len(e):
                es = kw.get("eval_set")
                spy.n["xgb_es" if es else "xgb_refit"] += 1
                spy._flag("xgb", bool(not np.isin(e, X[:, 0]).all() or (es and np.isin(es[0][0][:, 0], e).any())))
                tot = np.bincount(y, weights=kw["sample_weight"])  # class-balanced over train U pseudo (section 5.7)
                spy._flag("xgb_weights", not np.allclose(tot[tot > 0], tot[tot > 0].mean()))
            return real_xgb(model, X, y, **kw)

        def mlp(Xtr, ytr, Xva, yva, *a, **kw):
            e = spy.q0[spy.extra]
            if len(e):
                spy.n["mlp"] += 1
                spy._flag("mlp", bool(np.isin(Xva[:, spy.q_col].cpu().numpy(), e).any()
                                      or not np.isin(e, Xtr[:, spy.q_col].cpu().numpy()).all()))
            return real_mlp(Xtr, ytr, Xva, yva, *a, **kw)

        def tabm(xn, xc, y, tr, va, *a, **kw):
            if len(spy.extra):
                spy.n["tabm"] += 1
                spy._flag("tabm", bool(np.isin(va.cpu().numpy(), spy.extra).any()
                                       or not np.isin(spy.extra, tr.cpu().numpy()).all()))
            return real_tabm(xn, xc, y, tr, va, *a, **kw)

        g["inner_split"], T.train_mlp, E.train_tabm = inner, mlp, tabm
        xgb.XGBClassifier.fit = xgb_fit
        return self

    def __exit__(self, *exc):
        import explore as E
        import train as T
        import xgboost as xgb
        globals()["inner_split"], fit, T.train_mlp, E.train_tabm = self.saved
        xgb.XGBClassifier.fit = fit
        return False


def same_features(a: dict, b: dict) -> bool:
    def eq(u, v):
        if sp.issparse(u) or sp.issparse(v):
            return sp.issparse(u) and sp.issparse(v) and u.shape == v.shape and u.dtype == v.dtype and (u != v).nnz == 0
        return u.dtype == v.dtype and np.array_equal(u, v)
    return set(a) == set(b) and all(eq(a[k], b[k]) for k in a)


def no_error(fn) -> tuple[bool, object]:
    try:
        return True, fn()
    except Exception as e:  # a code path that reads the poisoned labels fails here instead of crashing the self-test
        return False, e


def selftest_stage2(chk: Checks, env: Env, groups) -> None:
    print("S2. stage2 (T5 self-training) on the stage-1 synthetic files (CPU; real wrappers; spies on every "
          "early-stopping set)")
    quiet = lambda *_: None
    comps = t0_components(groups)
    s1_bytes = env.stage1_out.read_bytes()
    s1 = json.loads(s1_bytes.decode("utf-8"))
    print(f"      info: synthetic stage 1: T5 LOCO pseudo-label precision {s1['t5_loco_precision']:.4f}, "
          f"flags {s1['stage2_run']}")
    outputs = [fold_file(env.cache, T5_TAGS[t], c, 0) for t in ("loco", "valid") for c in comps]
    nothing = lambda: not env.stage2_out.exists() and not any(p.exists() for p in outputs)

    def with_flags(flags: dict, text: str) -> bool:  # a temporarily edited stage-1 file; the original is restored
        env.stage1_out.write_text(json.dumps({**s1, "stage2_run": flags}), encoding="utf-8")
        try:
            return raises(lambda: cmd_stage2(env, log=quiet), text=text) and nothing()
        finally:
            env.stage1_out.write_bytes(s1_bytes)

    chk("stage2 refuses when T5's flag is False, or when a flagged method has no stage-2 code", with_flags(
        {"T2": False, "T3": False, "T5": False}, "flag is False") and with_flags(
        {"T2": True, "T3": False, "T5": True}, "does not implement") and env.stage1_out.read_bytes() == s1_bytes,
        "nothing written")
    if not s1["stage2_run"]["T5"]:
        chk("synthetic stage 1 flags T5 (needed for the stage-2 end-to-end test)", False, f"{s1['stage2_run']}")
        return
    # stage 2 builds its features from train + valid only; they must equal stage 0's (train + valid + test)
    splits = {k: env.load_split(k) for k in ("train", "valid", "test")}
    full = synthetic_features(splits, groups, env.cache)
    feats = env.build_feats({k: splits[k] for k in ("train", "valid")}, groups)
    chk("features built without the test split equal stage 0's", set(feats) == {"pool", "valid", "valid_t4"}
        and all(same_features(full[k], feats[k]) for k in ("pool", "valid", "valid_t4")), f"keys {sorted(feats)}")
    raw0 = np.r_[feats["pool"]["raw"][:, 0], feats["valid"]["raw"][:, 0]]
    q0 = np.r_[feats["pool"]["qemb_std"][:, 0], feats["valid"]["qemb_std"][:, 0]]
    lines, t0 = [], time.time()
    with EarlyStoppingSpy(raw0, q0, feats["pool"]["num"].shape[1]) as spy:
        cmd_stage2(env, log=lines.append)
    s2 = json.loads(env.stage2_out.read_text(encoding="utf-8"))
    want = {"inner": 40, "xgb_es": 20, "xgb_refit": 20, "mlp": 10, "tabm": 10}  # 4 early-stopped models x 10 folds
    chk("stage2: pseudo-labelled rows are never in an early-stopping set and always on the training side; XGB "
        "weights class-balanced over train U pseudo",
        not spy.violations and spy.n == want and len(np.unique(raw0)) == len(raw0) == len(np.unique(q0)),
        f"{time.time() - t0:.0f}s; fits with pseudo rows {spy.n}; violations {spy.violations}")
    d = load_project(env, comps, ("valid",), with_loco=True)
    n_cls, y, folds = d["n_cls"], d["y"]["train"], d["folds"]
    plans = t5_loco_plans(d["Z_loco"], y, folds, n_cls)
    plan_v, _ = t5_target_plan(d["Z_train"], y, d["Z"]["valid"], n_cls)
    keys_l, keys_v = ("oof", "pseudo_rows", "pseudo_labels", "pseudo_fold"), ("oof", "valid_folds", "pseudo_rows",
                                                                              "pseudo_labels")
    fl = {c: load_fold_predictions(fold_file(env.cache, T5_TAGS["loco"], c, 0), keys_l) for c in comps}
    fv = {c: load_fold_predictions(fold_file(env.cache, T5_TAGS["valid"], c, 0), keys_v) for c in comps}
    rows_l = np.concatenate([te[p.rows] for (_, te), p in zip(folds, plans)])

    def cbst(plan):  # ceil(20%) of each predicted class, labelled with that class (ranking itself: section H)
        return all(int((plan.labels == k).sum()) == int(np.ceil(T5_PORTION * (plan.fill == k).sum()))
                   for k in range(n_cls)) and np.array_equal(plan.labels, plan.fill[plan.rows])

    files_ok = all(np.array_equal(fl[c]["pseudo_rows"], rows_l) and np.array_equal(
        fl[c]["pseudo_labels"], np.concatenate([p.labels for p in plans])) and np.array_equal(
        fv[c]["pseudo_rows"], plan_v.rows) and np.array_equal(fv[c]["pseudo_labels"], plan_v.labels) for c in comps)
    pl = s2["pseudo_labels"]
    chk("stage2: 12 T5 fold files; pseudo-labels = CBST top 20% per predicted class of T0's target predictions",
        files_ok and all(cbst(p) for p in plans + [plan_v]) and all(p.exists() for p in outputs)
        and [x["n_pseudo"] for x in pl["loco"]] == [len(p.rows) for p in plans]
        and pl["valid"]["n_pseudo"] == len(plan_v.rows),
        f"pseudo rows per LOCO fold {[x['n_pseudo'] for x in pl['loco']]} of {[x['n_target'] for x in pl['loco']]}, "
        f"valid {pl['valid']['n_pseudo']}/{pl['valid']['n_target']}; precision LOCO {pl['loco_pooled_precision']:.3f}, "
        f"valid {pl['valid']['precision']:.3f}")
    ck = s2["checks"]
    zero = ck["zero_pseudo_fold0"]["max_abs_diff_fold0"]
    strict = [f"{t}_{c}" for t in ("loco", "r0") for c in zero_pseudo_strict(comps)]
    chk("stage2: T0 = stage 1 exactly, LOCO precision = stage 1's, and T5's code path without pseudo-labels "
        "reproduces stage 0 on fold 0 (identity required: text_lr, xgb_audio, xgb_stack, LOCO and repeat 0; "
        "MLP / TabM LOCO recorded)", ck["t0_reproduces_stage1"] and close(pl["loco_pooled_precision"],
        s1["t5_loco_precision"], 1e-12) and sorted(ck["zero_pseudo_fold0"]["identical_required"]) == sorted(strict)
        and max(zero.values()) < 1e-5 and len(zero) == 8, f"max |dp| {zero}")
    # a strict component that differs from stage 0 must stop stage 2 (simulated: stage 0's xgb_audio LOCO file perturbed)
    lo_xgb = fold_file(env.cache, TAG_LOCO, "xgb_audio", 0)
    orig = lo_xgb.read_bytes()
    z0 = load_fold_predictions(lo_xgb, ("oof", "train_fold_id", "train_trackID"))
    lo_xgb.unlink()
    save_fold_predictions(lo_xgb, z0["oof"] + 1e-9, z0["train_fold_id"], {}, track_ids={"train": z0["train_trackID"]})
    d_chk = load_project(env, comps, ("valid",), with_loco=True)
    stops = raises(lambda: t5_zero_pseudo_check(env, d_chk, feats, groups, comps), text="loco_xgb_audio")
    lo_xgb.unlink()
    lo_xgb.write_bytes(orig)
    chk("stage2 stops when a strict zero-pseudo component differs from stage 0 (even by 1e-9)", stops
        and lo_xgb.read_bytes() == orig, "")
    r5, r0 = s2["results"]["T5"], s1["results"]["T0"]
    merged = {**s1["results"], **s2["results"]}
    by_hand = bool(np.mean(r5["loco"]) > np.mean(r0["loco"]) and sum(a > b for a, b in zip(r5["loco"], r0["loco"])) >= 4
                   and r5["valid"] >= r0["valid"])
    chk("stage2: acceptance rule of section 5.8 (LOCO mean higher, >= 4/5 folds strictly higher, valid not lower) applied",
        s2["acceptance_T5_vs_T0"]["passes"] == s2["passed_after_stage2"]["T5"] == by_hand == passes(merged, "T5")
        and r5["stage"] == 2 and list(r5) == list(r0) and s2["selected_after_stage2_provisional"] == select_final(merged)[0],
        f"T5 LOCO acc {np.round(r5['loco'], 3).tolist()} vs T0 {np.round(r0['loco'], 3).tolist()}; valid {r5['valid']:.4f} "
        f"vs {r0['valid']:.4f}; passes {by_hand}")
    same = not result_mismatch(t5_results_from_files(env, d, comps), r5)
    differs = any(not np.allclose(fl[c]["oof"], load_fold_predictions(fold_file(env.cache, TAG_LOCO, c, 0), ("oof",))
                                  ["oof"]) for c in comps)
    chk("stage2: results recomputed from the T5 fold files; the pseudo-labelled rows change the base models",
        same and differs, f"convergence {s2['convergence']}; runtime {s2['runtime_s']['total']:.0f}s")
    # target labels: shuffle LOCO fold 0's held-out labels / set valid's to -1, retrain fold 0 -> identical predictions
    te0, va0 = folds[0][1], repeat0_folds(y)[0][1]
    y_sh = y.copy()
    y_sh[te0] = np.random.default_rng(3).permutation(y[te0])
    d_loco = {**d, "y": {**d["y"], "train": y_sh}}
    d_val = {**d, "y": {**d["y"], "valid": np.full_like(d["y"]["valid"], -1)}}
    ok1, p1 = no_error(lambda: t5_predict(env, d_loco, feats, groups, comps, ("loco",), only=[0], save=False, log=quiet))
    ok2, p2 = no_error(lambda: t5_predict(env, d_val, feats, groups, comps, ("valid",), only=[0], save=False, log=quiet))
    dl = max(np.abs(p1["preds"]["loco"][c][te0] - fl[c]["oof"][te0]).max() for c in comps) if ok1 else np.inf
    dv = max(max(np.abs(p2["preds"]["valid"][c][1][0] - fv[c]["valid_folds"][0]).max(),
                 np.abs(p2["preds"]["valid"][c][0][va0] - fv[c]["oof"][va0]).max()) for c in comps) if ok2 else np.inf
    chk("stage2: target labels are used only for scoring (LOCO fold 0 with its held-out labels shuffled; valid with "
        "every label set to -1; all 6 models retrained on fold 0)", dl < 1e-6 and dv < 1e-6,
        f"max |dp| LOCO {dl:.1e}, valid {dv:.1e}")
    text = load_fold_predictions(fold_file(env.cache, TAG_LOCO, "text_lr", 0), ("oof",))["oof"]
    reused, info = run_t5_loco(env, feats, groups, comps, y, folds, plans, text, d["ids"], n_cls, resume=True, log=quiet)
    tampered = [PseudoPlan(plans[0].rows[1:], plans[0].labels[1:], plans[0].fill)] + plans[1:]
    g, real_code = globals(), globals()["code_array"]
    g["code_array"] = lambda code=None: np.array([f"transductive.py={'0' * 64}"])  # as if the code had changed
    try:
        other_code = raises(lambda: run_t5_loco(env, feats, groups, comps, y, folds, plans, text, d["ids"], n_cls,
                                                resume=True, log=quiet), text="different code")
    finally:
        g["code_array"] = real_code
    saved_code = load_fold_predictions(fold_file(env.cache, T5_TAGS["valid"], comps[0], 0), ("code_sha256",))
    chk("stage2 --resume reuses only files of this run and code (code sha256 stored in every T5 file and the report); "
        "no overwrite; stage 2 runs once",
        all(info[c]["reused"] and np.array_equal(reused[c], fl[c]["oof"]) for c in comps) and other_code
        and np.array_equal(saved_code["code_sha256"], code_array()) and s2["code_sha256"] == code_sha256()
        and raises(lambda: run_t5_loco(env, feats, groups, comps, y, folds, tampered, text, d["ids"], n_cls,
                                       resume=True, log=quiet), text="does not belong")
        and raises(lambda: run_t5_loco(env, feats, groups, comps, y, folds, plans, text, d["ids"], n_cls, log=quiet),
                   text="refusing to overwrite")
        and raises(lambda: cmd_stage2(env, resume=True, log=quiet), text="runs once"), "")


def selftest_final_with_stage2(chk: Checks, env: Env, groups) -> None:
    print("S2'. final consumes the stage-2 output (checks before the marker; T5 test path with selection forced)")
    quiet = lambda *_: None
    comps = t0_components(groups)
    s1 = json.loads(env.stage1_out.read_text(encoding="utf-8"))
    s2_bytes = env.stage2_out.read_bytes()
    s2 = json.loads(s2_bytes.decode("utf-8"))
    fp = final_plan(env)
    merged = {**s1["results"], **s2["results"]}
    chk("final merges stage 2's T5 with stage 1 and selects by section 5.8 before its marker", set(fp["res"]) == set(merged)
        and (fp["chosen"], fp["passed"]) == select_final(merged) and "T5" in fp["passed"] and not env.started.exists(),
        f"natural selection {fp['chosen']}; T5 passes {fp['passed']['T5']}")
    env.stage2_out.unlink()
    missing = raises(lambda: cmd_final(env, log=quiet), text="stage 2 is required")
    write_new(env.stage2_out, json.dumps({"results": {"T1": s1["results"]["T1"]}}))
    overlap = raises(lambda: cmd_final(env, log=quiet), text="refusing to merge")
    env.stage2_out.unlink()
    env.stage2_out.write_bytes(s2_bytes)
    t5file = fold_file(env.cache, T5_TAGS["valid"], "tabm", 0)
    orig = t5file.read_bytes()
    t5file.write_bytes(orig + b" ")
    tampered = raises(lambda: cmd_final(env, log=quiet), text="stage-2 inputs/outputs changed")
    t5file.write_bytes(orig)
    original = env.reference.read_bytes()
    env.reference.write_bytes(original + b" ")
    changed = raises(lambda: cmd_final(env, log=quiet), text="changed")
    env.reference.write_bytes(original)
    chk("final refuses (before its marker): stage 2 required but missing; overlapping names; changed T5 files; "
        "changed stage-1 inputs", missing and overlap and tampered and changed and not env.started.exists(), "")
    # T5 test path: selection forced to T5 (selection itself is tested on hand-made scores in F); spy on label reads
    t5te = [fold_file(env.cache, T5_TAGS["test"], c, 0) for c in comps]
    calls, real_load, g = [], env.load_split, globals()
    real_select = g["select_final"]

    def spy_load(name):
        calls.append((name, env.started.exists(), all(p.exists() for p in t5te)))
        return real_load(name)

    def crash(*_a, **_kw):
        raise RuntimeError("simulated GPU failure")

    env.load_split = spy_load
    g["select_final"] = lambda res: ("T5", real_select(res)[1])
    real_builders, t0 = env.builders, time.time()
    try:
        env.builders = lambda *a: {c: (lambda: crash) for c in comps}  # every T5 fit crashes
        smoke_stops = raises(lambda: cmd_final(env, log=quiet), RuntimeError, "simulated")
        env.builders = real_builders
        chk("final, T5 selected: a crash in the label-free pre-marker smoke leaves no marker (final stays runnable)",
            smoke_stops and not env.started.exists() and not env.final_out.exists() and not any(p.exists() for p in t5te)
            and not calls, f"label reads before/at the crash: {calls}")
        cmd_final(env, log=quiet)
    finally:
        g["select_final"], env.load_split, env.builders = real_select, real_load, real_builders
    fin = json.loads(env.final_out.read_text(encoding="utf-8"))
    dt = load_project(env, comps, ("test",), with_loco=False)
    plan_t, p_t0 = t5_target_plan(dt["Z_train"], dt["y"]["train"], dt["Z"]["test"], dt["n_cls"])
    saved = load_fold_predictions(t5te[0], ("pseudo_rows", "pseudo_labels"))
    order = bool(calls) and all(after for _, after, _ in calls) and all(done for n, _, done in calls if n == "test") \
        and any(n == "test" for n, _, _ in calls)
    chk("final, T5 selected: test pseudo-labelled from T0's test predictions and retrained before any test label "
        "is read (all label reads after the marker); T5 scored with McNemar vs T0",
        fin["selected"] == "T5" and fin["test"]["T5"]["selected"] and "mcnemar_vs_T0" in fin["test"]["T5"]
        and all(p.exists() for p in t5te) and np.array_equal(saved["pseudo_rows"], plan_t.rows)
        and np.array_equal(saved["pseudo_labels"], plan_t.labels) and order
        and fin["t5_test"]["pseudo_labels"]["n_pseudo"] == len(plan_t.rows) and fin["stage2_merged"] == ["T5"]
        and fin["stage2_results_recheck"] is not None and fin["t5_test"]["pre_marker_smoke"]["train_rows"] > 0
        and fin["t5_test"]["code_sha256"] == code_sha256(),
        f"{time.time() - t0:.0f}s; test acc T0 {fin['test']['T0']['acc']}, T5 {fin['test']['T5']['acc']}; "
        f"pseudo {fin['t5_test']['pseudo_labels']}; label reads {[(n, a, b) for n, a, b in calls]}")
    chk("final writes test report + exploratory T4 on valid and test", set(fin["exploratory_T4_not_selectable"]) ==
        {"valid", "test"} and fin["test"]["T0"]["acc"] > 0 and env.started.exists() and fin["components"] == list(comps),
        f"test acc T0 {fin['test']['T0']['acc']}, T4 {fin['exploratory_T4_not_selectable']['test']['T4']['acc']}")
    chk("final runs only once", raises(lambda: cmd_final(env, log=quiet), text="only once"), "")


def selftest_end_to_end(chk: Checks, scratch: Path) -> None:
    root = Path(tempfile.mkdtemp(prefix="transductive_e2e_", dir=scratch))
    (root / "g0").mkdir()
    selftest_round3_inputs(chk, root / "g0")
    print("G. stage0 -> stage1 -> final for T0 = S* + qemb on synthetic files "
          "(CPU; real XGB/MLP/TabM wrappers; guard off only here)")
    import explore as E
    import torch
    import train as T
    q3 = ("qemb",)
    comps = t0_components(q3)
    env = synthetic_env(root / "qemb")
    quiet = lambda *_: None
    splits = {k: env.load_split(k) for k in ("train", "valid", "test")}
    y = LabelEncoder().fit(splits["train"]["genre"]).transform(splits["train"]["genre"])
    feats = synthetic_features(splits, q3, env.cache)
    evals = {k: feats[k] for k in ("valid", "test")}
    oof, ev = T.run_cv("text_lr_main_r0", T.fit_text_lr, feats["pool"], y, evals, repeat0_folds(y))  # the main track
    np.savez(env.cache / "train_text_lr_r0.npz", oof=oof, **ev)
    t0 = time.time()
    cmd_stage0(env, q3, log=quiet)
    s0 = json.loads(env.stage0_out.read_text(encoding="utf-8"))
    ref = json.loads(env.reference.read_text(encoding="utf-8"))
    n_files = sum(fold_file(env.cache, t, c, 0).exists() for t in (TAG_LOCO, TAG_R0) for c in comps)
    chk("stage0 (S*+qemb) writes 12 fold files + reference for T0's 6 components; text_lr equals the main track "
        "exactly; r3_qemb.npz hashed", n_files == 12 and ref["components"] == list(comps) and ref["t0_groups"] == ["qemb"]
        and list(s0["feature_inputs_sha256"]) == [str(env.cache / "r3_qemb.npz")]
        and s0["checks"]["text_lr_r0_oof_equals_main_track"],
        f"{time.time() - t0:.0f}s; T0 pooled LOCO bal-acc {s0['t0_loco_pooled_bal_acc']:.4f}; "
        f"info vs main r0: {s0['info_max_abs_diff_vs_main_r0']}")
    # level-2 target rows must see the fold-f text_lr prediction, not the 5-fold average (§5.13 item 2)
    keys = ("oof", "train_fold_id", "valid_folds")
    text, pfn, xs, mq = (load_fold_predictions(fold_file(env.cache, TAG_R0, c, 0), keys)
                         for c in ("text_lr", "tabpfn", comps[3], comps[2]))
    tr0, va0 = repeat0_folds(y)[0]
    X = {**feats["pool"], "text_oof": text["oof"].astype(np.float32)}
    mk = lambda t: {"valid": {**feats["valid"], "text_oof": t.astype(np.float32)}}
    _, per_fold = fit_level2_standin(X, y, tr0, va0, mk(text["valid_folds"][0]))
    _, smoothed = fit_level2_standin(X, y, tr0, va0, mk(text["valid_folds"].mean(0)))
    chk("level-2 targets get per-fold text_oof", np.array_equal(pfn["valid_folds"][0], per_fold["valid"])
        and not np.allclose(pfn["valid_folds"][0], smoothed["valid"]), "fold-0 tabpfn stand-in reproduced exactly")
    _, xq = make_fit_xgb_inner(xgb_stack_keys(q3))(X, y, tr0, va0, mk(text["valid_folds"][0]))
    _, x_star = make_fit_xgb_inner(xgb_stack_keys(()))(X, y, tr0, va0, mk(text["valid_folds"][0]))
    G = {k: torch.tensor(mlp_input(feats[k], q3), device=E.DEV) for k in ("pool", "valid")}
    _, mp = make_fit_mlp_inner(G, n_seeds=1)(X, y, tr0, va0, {"valid": feats["valid"]})
    dx, dm = np.abs(xs["valid_folds"][0] - xq["valid"]).max(), np.abs(mq["valid_folds"][0] - mp["valid"]).max()
    d_star = np.abs(xs["valid_folds"][0] - x_star["valid"]).max()
    chk("fold-0 xgb_stack_r3_qemb (raw + qemb_raw + per-fold text_oof) and mlp_r3_qemb (num + qemb_std + text) "
        "reproduced", dx < 1e-6 and dm < 1e-5 and d_star > 1e-3,
        f"max |dp| xgb {dx:.1e}, mlp {dm:.1e}; xgb on S*'s inputs differs by {d_star:.3f}")
    chk("stage0 refuses to run twice", raises(lambda: cmd_stage0(env, q3, log=quiet), text="already completed"),
        "reference exists")
    chk("save_fold_predictions never overwrites", raises(lambda: save_fold_predictions(
        fold_file(env.cache, TAG_R0, "text_lr", 0), text["oof"], text["train_fold_id"], {}), FileExistsError), "")
    cmd_stage1(env, q3, log=quiet)
    s1 = json.loads(env.stage1_out.read_text(encoding="utf-8"))
    chk("stage1 runs on load_project, reproduces T0 LOCO, stores input hashes", close(
        s1["checks"]["t0_loco_pooled_bal_acc"], s1["checks"]["reference"], 1e-9) and len(s1["sha256"]) == 12 + 4 + 1
        and s1["components"] == list(comps),
        f"selected {s1['selected']}; {len(s1['sha256'])} hashed inputs; convergence {s1['convergence']}")
    chk("stage1 refuses to overwrite", raises(lambda: cmd_stage1(env, q3, log=quiet), text="refusing"), "")
    selftest_stage2(chk, env, q3)
    if env.stage2_out.exists():
        selftest_final_with_stage2(chk, env, q3)
    env.guard = True  # against synthetic copies of the status line, so the check does not depend on the real document
    draft, finalised = root / "prereg_draft.md", root / "prereg_finalised.md"
    draft.write_text("# t\n\n狀態：**草稿**，2026-11-26 17:00 (+08:00) 起草。第 3 輪結束、確定基準模型後定稿；"
                     "定稿前不得執行任何轉導實驗。\n", encoding="utf-8")
    finalised.write_text("# t\n\n狀態：**定稿**，synthetic\n", encoding="utf-8")
    env.prereg = draft
    blocked = all(raises(f, text="not finalised") for f in (
        lambda: cmd_stage0(env, q3), lambda: cmd_stage1(env, q3), lambda: cmd_stage2(env), lambda: cmd_final(env)))
    env.prereg = finalised
    chk("with the guard on, a draft status line blocks every stage; a finalised one passes the guard", blocked
        and is_finalised(finalised) and not is_finalised(draft) and not raises(lambda: require_finalised(env)), "")
    print(f"      info: the real {PREREG.name} status line is finalised: {is_finalised(PREREG)}")

    print("G'. S* path: stage0 --resume reusing the 8 group-independent files, then stage1")
    env2 = synthetic_env(root / "sstar")
    shared = [fold_file(env.cache, t, c, 0) for t in (TAG_LOCO, TAG_R0) for c in ("text_lr", "xgb_audio", "tabm", "tabpfn")]
    for p in shared + [env.cache / "train_text_lr_r0.npz"]:
        shutil.copyfile(p, env2.cache / p.name)
    lines, t0 = [], time.time()
    cmd_stage0(env2, (), resume=True, log=lines.append)
    s02 = json.loads(env2.stage0_out.read_text(encoding="utf-8"))
    ref2 = json.loads(env2.reference.read_text(encoding="utf-8"))
    n2 = sum(fold_file(env2.cache, t, c, 0).exists() for t in (TAG_LOCO, TAG_R0) for c in S_STAR)
    reused = sum("reused" in ln for ln in lines)
    chk("S* path: stage0 --resume reuses 8 files, trains mlp_F0 / xgb_stack_F0, writes the S* reference",
        reused == 8 and n2 == 12 and ref2["components"] == list(S_STAR) and ref2["t0_groups"] == []
        and s02["feature_inputs_sha256"] == {} and s02["checks"]["text_lr_r0_oof_equals_main_track"],
        f"{time.time() - t0:.0f}s; T0 pooled LOCO bal-acc {s02['t0_loco_pooled_bal_acc']:.4f}")
    chk("stage1 refuses a T0 other than stage 0's", raises(lambda: cmd_stage1(env2, q3, log=quiet),
        text="is for components") and not env2.stage1_out.exists(), "S*+qemb against the S* reference")
    cmd_stage1(env2, (), log=quiet)
    s12 = json.loads(env2.stage1_out.read_text(encoding="utf-8"))
    chk("S* path: stage1 runs and reproduces its T0 LOCO", close(s12["checks"]["t0_loco_pooled_bal_acc"],
        s12["checks"]["reference"], 1e-9) and s12["components"] == list(S_STAR), f"selected {s12['selected']}")
    print(f"      synthetic files under {root}")


def selftest_t4_t5(chk: Checks) -> None:
    print("H. T4 / T5 helpers")
    rng = np.random.default_rng(6)
    Xs = rng.normal(size=(7678, 3))
    Xt = np.exp(0.5 * rng.normal(size=(428, 3)) + 1)
    Xm = t4_quantile_match(Xs, Xt)
    ks = max(ks_2samp(Xm[:, j], Xs[:, j]).statistic for j in range(3))
    rho = min(spearmanr(Xm[:, j], Xt[:, j])[0] for j in range(3))
    chk("T4 matches marginals and keeps ranks", ks < 0.02 and rho > 0.999999, f"max KS {ks:.4f}, min Spearman {rho:.6f}")
    p = rng.dirichlet(np.ones(4) * 0.7, 1000)
    idx, lab = t5_select(p)
    pred = p.argmax(1)
    ok = all(int((lab == k).sum()) == int(np.ceil(T5_PORTION * (pred == k).sum())) for k in range(4))
    ok &= all(p[idx[lab == k]].max(1).min() >= np.delete(p.max(1), idx)[np.delete(pred, idx) == k].max(initial=0)
              for k in range(4))
    chk("T5 takes the top 20% per predicted class", ok, f"{len(idx)} of {len(p)} selected")
    # (T5's class-balanced weights over train U pseudo are checked on the actual XGB fits in S2's spy)


def cmd_selftest(args) -> None:
    chk = Checks()
    selftest_em(chk)
    selftest_label_shift(chk)
    selftest_weights(chk)
    selftest_weighted_stacker(chk)
    s = synthetic_project()
    selftest_fold_format(chk, s)
    selftest_driver(chk, s)
    if args.scratch:
        Path(args.scratch).mkdir(parents=True, exist_ok=True)
        selftest_end_to_end(chk, Path(args.scratch))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            selftest_end_to_end(chk, Path(tmp))
    selftest_t4_t5(chk)
    print(f"selftest: {len(chk.failed)} failed; " + ("all checks passed" if not chk.failed else ", ".join(chk.failed)))
    sys.exit(1 if chk.failed else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("selftest", help="synthetic data only")
    st.add_argument("--scratch", help="directory for the synthetic end-to-end files (default: a temporary directory)")
    s0 = sub.add_parser("stage0", help="GPU: clean base models for T0 (after finalisation)")
    s0.add_argument("--resume", action="store_true", help="reuse finished component files of an interrupted run")
    s1 = sub.add_parser("stage1", help="CPU: LOCO + valid evaluation (after finalisation)")
    for p in (s0, s1):
        p.add_argument("--t0-groups", nargs="*", default=None, metavar="GROUP",
                       help=f"round-3 groups of T0 on top of S* (supported: {list(SUPPORTED_GROUPS)}); default: "
                            "outputs/explore3_results.json summary.selected (= S*+qemb); the flag alone = S*")
    s2 = sub.add_parser("stage2", help="GPU: T5 self-training under LOCO and on valid (only if stage 1 flags it)")
    s2.add_argument("--resume", action="store_true", help="reuse finished T5 component files of an interrupted run")
    sub.add_parser("final", help="one-shot test report (+ T4 exploratory on valid and test; T5 retrains if selected)")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
        return
    if args.cmd == "stage2":
        cmd_stage2(project_env(), args.resume)
        return
    if args.cmd in ("stage0", "stage1"):
        groups = resolve_t0_groups(args.t0_groups)
        if args.cmd == "stage0":
            cmd_stage0(project_env(), groups, args.resume)
        else:
            cmd_stage1(project_env(), groups)
    else:
        cmd_final(project_env())


def resolve_t0_groups(cli_groups) -> tuple[str, ...]:
    """The registered T0 (explore3_results.json) unless --t0-groups is given; a deviation is announced loudly."""
    if cli_groups is None:
        groups = check_groups(registered_t0_groups())
        print(f"T0 groups {list(groups)} from {ROUND3_RESULTS.name} summary.selected")
        return groups
    groups = check_groups(cli_groups)
    registered = registered_t0_groups() if ROUND3_RESULTS.exists() else None
    if groups != registered:
        print(f"WARNING: --t0-groups {list(groups)} differs from the registered T0 {registered} (§5.16)")
    return groups


if __name__ == "__main__":
    main()
