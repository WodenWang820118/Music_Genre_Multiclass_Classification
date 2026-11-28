"""Round 5, following docs/preregistration_round5.md literally: stacker-level domain calibration with the valid
labels (B, the round's only selection) and shift diagnostics (A, descriptive only, never used for selection).

B  C4 = S*+qemb + M5 (round-4 selection). Its 6 + 1 base models stay trained on train only: cache-only, assembled
   exactly as explore4 `final` / analysis_errors `reproduce` (explore4.Context.members; train OOF averaged over the 5
   repeats, valid/test probabilities averaged over all 25 fold models, as explore.fit_stack). Stacker = C4's LR
   (C=0.05, class_weight="balanced", max_iter=5000) on train.stack_features of the 7 base models, fitted on the train
   OOF rows (sample weight 1) plus valid rows (sample weight w), w in {0 (= C4's stacker, control), 1, 4, 21,
   inf (valid rows only)}. Selection: RepeatedStratifiedKFold(5 splits, 5 repeats, random_state=7) inside valid;
   each fold fits on train OOF + the fold's valid training rows and predicts the fold's held-out valid rows; one pooled
   accuracy per repeat. Pass = mean higher than w=0 AND higher in >= 4/5 repeats; best mean wins, ties -> smaller w;
   no pass -> keep C4. Final (once): train OOF + all valid rows with the chosen w -> test.
A  A1 conditional-shift test: cross-fitted XGBoost domain classifier on x (151 audio+meta columns), x + onehot(y) and
      (amendment 2, placebo) x + onehot(y_perm), y permuted within each domain; target rows weighted by
      p_reference(y) / p_target(y) (one weight vector for all three versions); train-valid, train-test, valid-test.
      Primary: AUC(x + y) - AUC(x + y_perm); secondary: AUC(x + y) - AUC(x); row-bootstrap 95% CIs on the same
      resampled rows (models not refitted, so model-refit variance is not in the CIs).
   A2 confound check of "the more train-like, the more errors": d(x) = entropy of the genres of the 25 nearest train
      songs; correct ~ z(rank t) + z(rank c) + z(rank d) on valid and test (t, c from outputs/analysis_errors.json);
      reference on train OOF: correct ~ z(rank d).

Subcommands (enforced order selftest -> dryrun -> cv -> final -> diag)
  selftest  synthetic statistics / unit checks + runtime estimate. Reads no project data; writes only its pass record
            <records>/round5_selftest.json (default outputs/).
  dryrun    complete synthetic end-to-end run of cv -> final -> diag: the same stage functions with the data / label
            loader (RealSource) replaced by SyntheticSource, incl. every guard, the started markers, the failure
            path (traceback in the log), JSON / summary assembly and file writing, into a fresh directory under
            --scratch. Requires the selftest record; writes <records>/round5_dryrun.json.
  cv        B selection. Reads train + valid labels only (test labels are firewalled). Writes
            outputs/round5_selection.json; refuses to overwrite it.
  final     B on test, once. Requires the selection file (same script / pre-registration sha256, same input hashes)
            and re-derives the selection from its per-repeat correct counts (amendment 2). Label-free work first (incl.
            the w=0 test-probability check), then the exclusive marker outputs/round5_final.started, then the test
            labels; results and summary are complete in memory before either file is created; a failure after the
            marker writes its traceback to the log, and a failed write dumps the in-memory texts to *.failed.json /
            *.failed.md.
  diag      A1, A2, after final. Exclusive marker outputs/round5_diag.started before the valid/test labels and the
            per-song C4 correctness (outputs/analysis_errors.json) are read; adds "A" to outputs/round5_results.json
            and re-renders outputs/round5_summary.md (B section unchanged).
  Amendment 3: A moved to round5_diag.py (docs/preregistration_round5_diag.md) because the placebo design of A1 fails
  under the null on synthetic data. `diag` refuses to run on real data; its code stays for `dryrun` only.
  final / diag refuse to start while a stale round5_*.tmp file exists.
  cv / final / diag refuse to run unless outputs/round5_selftest.json and outputs/round5_dryrun.json record "ok" for the
  current script and pre-registration sha256. All stages append to outputs/round5_log.txt.

CPU only (CUDA hidden before torch is imported; XGBoost device="cpu", n_jobs=8). Run from the repo root:
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5.py selftest
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5.py dryrun
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5.py cv
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5.py final
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5.py diag
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # must happen before torch is imported (train/explore/explore4 import it)

import argparse
import contextlib
import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import analysis_errors as AE
import explore as E
import explore4 as E4
import train as T

ROOT, OUT, CACHE = T.ROOT, E.OUT, E.CACHE
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / "docs" / "preregistration_round5.md"
ROUND4_RESULTS, ROUND4_GPU = AE.ROUND4_RESULTS, AE.ROUND4_GPU
AE_INPUTS, AE_RESULTS = AE.INPUTS, AE.RESULTS
CONTROL_GROUPS, C4_NAME = AE.CONTROL_GROUPS, AE.C4_NAME   # "qemb", "M5": C4 = S*+qemb + M5
SPEC_C4 = {"valid_acc": 0.6533, "test_acc": 0.5514}       # quoted in the pre-registration
SPLITS = ("valid", "test")

W_KEYS = ("0", "1", "4", "21", "inf")   # candidate valid weights, ascending (the tie rule relies on this order)
STACK_C, STACK_MAX_ITER = 0.05, 5000
CV_SPLITS, CV_REPEATS, CV_SEED = 5, 5, 7
MIN_REPEATS_HIGHER = 4
DESCRIBE_W_IF_NONE = "21"               # secondary description when no candidate passes
N_BOOT, SEED = 10_000, 0
DOMAIN_FOLDS, DOMAIN_TREES, XGB_THREADS = 5, 300, 8
PAIRS = (("train", "valid"), ("train", "test"), ("valid", "test"))  # (reference, target)
KNN_K = 25
BOOT_CHUNK = 250                        # rows of default_rng(SEED).integers drawn per call (same stream as one call)
PROB_TOL = 1e-12                        # w=0 vs C4's recorded held-out probabilities
REPL_TOL = 1e-9                         # analysis_errors' logistic point fits recomputed from its per-song values
LABEL_FILE = {s: f"{s}_labels.csv" for s in ("train", "valid", "test")}
RECORD_FILE = {"selftest": "round5_selftest.json", "dryrun": "round5_dryrun.json"}
DISCLOSURE = ("round 5 trains the stacker on the valid labels; from here on valid is not a clean held-out set for any "
              "method (to be added to the disclosure list in docs/report.md).")
DECISION = {True: ("採用 w = {w}", "adopt w = {w}"), False: ("維持 C4", "keep C4")}
A1_WORDING = {True: ("加入真標籤後 domain 更可區分，存在超出純類別先驗偏移的偏移（與 P(y|x) 不同一致）",
                     "with the true label the domains are more separable: there is a shift beyond a pure class-prior "
                     "shift (consistent with P(y|x) differing)"),
              False: ("無法支持（不代表不存在；此檢定保守、檢定力低）",
                      "not supported (does not mean absent; the test is conservative and has low power)")}
A1_NEGATIVE = ("CI 為負，不做解讀", "negative CI: not interpreted")
A1_CI_NOTE = ("CIs reflect row resampling only (the cross-fitted models are not refitted), so model-refit variance is "
              "not included")
A2_WORDING = {True: ("反向關係無法由 train 的局部難度解釋",
                     "the inverse relation cannot be explained by local difficulty in train"),
              False: ("反向關係可能來自落在曲風重疊的密集區域",
                      "the inverse relation may come from dense regions where genres overlap")}
RULE = ("a candidate passes if its mean pooled valid-CV accuracy over the 5 repeats is higher than w=0's AND it is "
        "higher in at least 4 of the 5 repeats; among passing candidates the highest mean is selected (ties -> the "
        "smaller w); none passes -> keep C4. Compared as integer counts of correct songs: every repeat scores each "
        "valid row exactly once, so mean accuracy = total correct / (5 * n_valid).")

sha256, to_json, require, table = AE.sha256, AE.to_json, AE.require, AE.table
T0 = time.time()


# ============================================================================= plumbing
class Log:
    """stdout + (when open) a log file in append mode, so cv, final and diag share outputs/round5_log.txt."""

    def __init__(self):
        self.f = None

    def open(self, path: Path) -> None:
        self.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:6.1f} min] {msg}"
        print(line, flush=True)
        if self.f is not None:
            self.f.write(line + "\n")
            self.f.flush()


log = Log()


class Paths:
    def __init__(self, out: Path):
        self.out = out
        self.selection = out / "round5_selection.json"
        self.results = out / "round5_results.json"
        self.summary = out / "round5_summary.md"
        self.log = out / "round5_log.txt"
        self.final_started = out / "round5_final.started"
        self.diag_started = out / "round5_diag.started"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def identity() -> dict:
    return {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT), "prereg": rel(PREREG),
            "prereg_sha256": sha256(PREREG)}


def versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "pandas": pd.__version__}


def write_new(path: Path, text: str) -> None:
    """Exclusive create: never overwrites."""
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def replace_file(path: Path, text: str) -> None:
    """Write a sibling temp file (exclusive) and atomically replace `path` with it."""
    tmp = path.with_name(path.name + ".tmp")
    write_new(tmp, text)
    os.replace(tmp, path)


def refuse_stale_tmp(paths: Paths) -> None:
    """Amendment 2: checked before every marker; a leftover temp file means an earlier write was interrupted."""
    stale = sorted(p.name for p in paths.out.glob("round5_*.tmp"))
    if stale:
        raise SystemExit(f"stale temp file(s) {stale} in {paths.out}: an earlier write was interrupted; inspect them "
                         "before running again")


def failed_path(path: Path) -> Path:
    """round5_results.json -> round5_results.failed.json (a timestamped name if that exists: never overwrites)."""
    p = path.with_name(f"{path.stem}.failed{path.suffix}")
    return p if not p.exists() else path.with_name(f"{path.stem}.failed.{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")


def write_protected(items: list[tuple[Path, str]], writer) -> None:
    """Amendment 2: after a marker, run `writer` (creates / replaces the files of `items`); if it fails, dump every
    in-memory text of `items` to its *.failed.* path (exclusive create), log where, and re-raise."""
    try:
        writer()
    except BaseException:
        dumped = []
        for path, text in items:
            fp = failed_path(path)
            with open(fp, "x", encoding="utf-8") as f:  # not write_new: the dump must not share the failing call
                f.write(text)
            dumped.append(fp.name)
        log(f"writing the outputs failed; the in-memory texts were dumped to {dumped}")
        raise


@contextlib.contextmanager
def label_firewall(blocked: tuple[str, ...]):
    """Every label file goes through pandas.read_csv (train.load_split); while active, reading a blocked file raises."""
    real = pd.read_csv

    def guarded(path, *a, **k):
        if isinstance(path, (str, os.PathLike)) and Path(path).name in blocked:
            raise RuntimeError(f"label firewall: {Path(path).name} must not be read in this phase")
        return real(path, *a, **k)

    pd.read_csv = guarded
    try:
        yield
    finally:
        pd.read_csv = real


def record_problems(rec: dict, ident: dict) -> list[str]:
    problems = [] if rec.get("status") == "ok" else [f"status is {rec.get('status')!r}, not 'ok'"]
    for k in ("script_sha256", "prereg_sha256"):
        if rec.get(k) != ident[k]:
            problems.append(f"{k} differs (record {rec.get(k)}, now {ident[k]})")
    return problems


def check_record(records: Path, name: str, ident: dict) -> None:
    path = records / RECORD_FILE[name]
    if not path.exists():
        raise SystemExit(f"{path} missing: run `round5.py {name}` first "
                         "(enforced order: selftest -> dryrun -> cv -> final -> diag)")
    problems = record_problems(json.loads(path.read_text(encoding="utf-8")), ident)
    if problems:
        raise SystemExit(f"{path.name} does not cover this script / pre-registration; rerun `{name}`: {problems}")


def write_record(records: Path, name: str, payload: dict) -> Path:
    records.mkdir(parents=True, exist_ok=True)
    path = records / RECORD_FILE[name]
    replace_file(path, to_json(payload))
    return path


def arrays_sha256(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ============================================================================= B: statistics
def stacker() -> LogisticRegression:
    """C4's stacker (explore.fit_stack / explore4.stacker): same class, same arguments."""
    return LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced")


def w_value(key: str) -> float:
    return math.inf if key == "inf" else float(int(key))


def fit_stacker(L_tr, y_tr, L_va, y_va, key: str, n_cls: int) -> tuple[LogisticRegression, int]:
    """Training rows = train OOF (sample weight 1) + the given valid rows (sample weight w).
    w=0: the valid rows carry no weight, so the stacker is C4's train-only stacker; it is fitted exactly as C4's
         (valid rows left out, no sample_weight), which keeps it bit-identical to the recorded C4.
    w=inf: valid rows only (unit weights).
    sklearn 1.9 computes class_weight="balanced" from the sample-weighted class counts."""
    if key == "0":
        X, y, sw = L_tr, y_tr, None
    elif key == "inf":
        X, y, sw = L_va, y_va, None
    else:
        X, y = np.vstack([L_tr, L_va]), np.r_[y_tr, y_va]
        sw = np.r_[np.ones(len(y_tr)), np.full(len(y_va), w_value(key))]
    require(np.array_equal(np.unique(y), np.arange(n_cls)), f"w={key}: a class is missing from the stacker rows")
    m = stacker().fit(X, y, sample_weight=sw)
    return m, int(np.max(m.n_iter_))


def valid_cv_splits(y_va: np.ndarray) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    s = list(RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=CV_SEED)
             .split(np.zeros(len(y_va)), y_va))
    reps = [s[r * CV_SPLITS:(r + 1) * CV_SPLITS] for r in range(CV_REPEATS)]
    for folds in reps:
        held = np.sort(np.concatenate([te for _, te in folds]))
        require(np.array_equal(held, np.arange(len(y_va))), "a repeat does not hold out every valid row once")
    return reps


def valid_internal_cv(L_tr, y_tr, L_va, y_va, n_cls: int, keys=W_KEYS) -> dict:
    """Per candidate: (repeats x n_valid) held-out predictions, correct counts per repeat, stacker n_iter."""
    reps = valid_cv_splits(y_va)
    m0, it0 = fit_stacker(L_tr, y_tr, L_va[:0], y_va[:0], "0", n_cls)  # fold-independent (valid weight 0)
    pred0 = m0.predict_proba(L_va).argmax(1)
    out = {}
    for key in keys:
        t0 = time.time()
        pred = np.full((CV_REPEATS, len(y_va)), -1)
        iters = []
        for r, folds in enumerate(reps):
            for tr, te in folds:
                if key == "0":
                    pred[r, te] = pred0[te]
                else:
                    m, it = fit_stacker(L_tr, y_tr, L_va[tr], y_va[tr], key, n_cls)
                    pred[r, te] = m.predict_proba(L_va[te]).argmax(1)
                    iters.append(it)
        require((pred >= 0).all(), f"w={key}: a valid row got no held-out prediction")
        correct = (pred == y_va[None, :]).sum(1)
        out[key] = {"pred": pred, "correct": [int(c) for c in correct], "n_iter": iters or [it0]}
        log(f"  w={key:>3s}: correct per repeat {out[key]['correct']} / {len(y_va)}  "
            f"mean acc {correct.mean() / len(y_va):.4f}  stacker n_iter max {max(out[key]['n_iter'])}"
            f"{'  WARNING: max_iter reached' if max(out[key]['n_iter']) >= STACK_MAX_ITER else ''}"
            f"  ({time.time() - t0:.0f}s)")
    return out


def select_w(correct: dict, n_valid: int) -> dict:
    """The pre-registered rule on integer correct counts (see RULE)."""
    base = np.asarray(correct["0"], int)
    cand, passed = {}, []
    for key in W_KEYS:
        c = np.asarray(correct[key], int)
        row = {"w": key, "per_repeat_correct": c.tolist(), "per_repeat_accuracy": (c / n_valid).tolist(),
               "total_correct": int(c.sum()), "mean_accuracy": float(c.sum() / (len(c) * n_valid))}
        if key != "0":
            mean_hi, n_hi = bool(c.sum() > base.sum()), int((c > base).sum())
            row |= {"mean_higher_than_w0": mean_hi, "n_repeats_higher_than_w0": n_hi,
                    "passes": bool(mean_hi and n_hi >= MIN_REPEATS_HIGHER)}
            if row["passes"]:
                passed.append(key)
        cand[key] = row
    selected = None
    for key in passed:  # ascending w: a strict ">" keeps the smaller w on a tie
        if selected is None or cand[key]["total_correct"] > cand[selected]["total_correct"]:
            selected = key
    zh, en = DECISION[selected is not None]
    return {"candidates": cand, "passed": passed, "selected": selected,
            "decision_zh": zh.format(w=selected), "decision_en": en.format(w=selected)}


def recall_description(y, cv: dict, classes: list[str], designated: str, why: str) -> dict:
    """Per-class recall on the valid-internal CV: mean over the 5 repeats (= pooled, every repeat scores every row)."""
    n_cls = len(classes)
    rec = {k: np.mean([AE.recalls(y, p, n_cls) for p in cv[k]["pred"]], 0) for k in W_KEYS}
    return {"designated_w": designated, "why": why,
            "support": dict(zip(classes, np.bincount(y, minlength=n_cls).tolist())),
            "recall_w0": dict(zip(classes, rec["0"].tolist())),
            "recall_designated": dict(zip(classes, rec[designated].tolist())),
            "change_vs_w0": dict(zip(classes, (rec[designated] - rec["0"]).tolist())),
            "recall_all_w": {k: dict(zip(classes, v.tolist())) for k, v in rec.items()}}


def c4_prob_check(p, ref, split: str) -> dict:
    """Label-free: w=0 must reproduce C4's recorded held-out probabilities (<= PROB_TOL, identical argmax)."""
    diff = float(np.abs(p - ref).max())
    same = bool(np.array_equal(p.argmax(1), ref.argmax(1)))
    ok = diff <= PROB_TOL and same
    res = {"split": split, "max_abs_diff_vs_recorded_probabilities": diff, "tolerance": PROB_TOL,
           "argmax_identical": same, "match": ok}
    log(f"  C4 probability check ({split}, no labels): max |p - recorded| = {diff:.3g}, argmax identical {same} "
        f"-> match={ok}")
    if not ok:
        raise RuntimeError(f"w=0 does not reproduce C4's probabilities on {split}: {res}")
    return res


def c4_metric_check(p, y, recorded: dict, split: str) -> dict:
    """With labels: w=0 must reproduce C4's recorded metrics exactly (accuracy; on test also macro-F1 and the CI)."""
    got = {"accuracy": round(float(accuracy_score(y, p.argmax(1))), 4),
           "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro")), 4),
           "ci95": E.ci95(p.argmax(1) == y)}
    compared = {k: {"reproduced": got[k], "recorded": v, "match": got[k] == v} for k, v in recorded.items()}
    ok = all(c["match"] for c in compared.values())
    log(f"  C4 metric check ({split}): { {k: (c['reproduced'], c['recorded']) for k, c in compared.items()} } "
        f"-> match={ok}")
    if not ok:
        raise RuntimeError(f"w=0 does not reproduce C4's metrics on {split}: {compared}")
    return {"split": split, "metrics": compared, "match": ok}


def test_metrics(y, p) -> dict:
    pred = p.argmax(1)
    return {"n": int(len(y)), "test_acc": round(float(accuracy_score(y, pred)), 4),
            "test_acc_unrounded": float(accuracy_score(y, pred)),
            "test_macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "test_ci95": E.ci95(pred == y)}


def check_b(b: dict) -> None:
    n_cls, n_m = len(b["classes"]), len(b["oof"])
    require(n_m == len(b["valid"]) == len(b["test"]) == len(b["model_names"]), "base-model lists differ in length")
    for k, n in (("oof", len(b["y_train"])), ("valid", len(b["y_valid"])), ("test", len(b["trackID_test"]))):
        for p in b[k]:
            require(p.shape == (n, n_cls) and np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5),
                    f"{k}: base-model probabilities malformed")
    require(b["ref"]["p_valid"].shape == (len(b["y_valid"]), n_cls), "reference valid probabilities malformed")
    require(b["ref"]["p_test"].shape == (len(b["trackID_test"]), n_cls), "reference test probabilities malformed")
    for k in ("y_train", "y_valid"):
        require(np.isin(b[k], np.arange(n_cls)).all(), f"{k}: labels out of range")


# ============================================================================= A1: conditional-shift test
def prior_equalisation_weights(y_ref, y_tgt, n_cls: int):
    """Reference rows weight 1; target rows p_ref(y) / p_tgt(y): the target's weighted class proportions become the
    reference's (and its total weight stays n_target)."""
    p_ref = np.bincount(y_ref, minlength=n_cls) / len(y_ref)
    p_tgt = np.bincount(y_tgt, minlength=n_cls) / len(y_tgt)
    require((p_ref > 0).all() and (p_tgt > 0).all(), "every class must occur in both domains")
    w = np.r_[np.ones(len(y_ref)), (p_ref / p_tgt)[y_tgt]]
    w_tgt = w[len(y_ref):]
    got = np.bincount(y_tgt, weights=w_tgt, minlength=n_cls) / w_tgt.sum()
    require(np.abs(got - p_ref).max() < 1e-12, "prior equalisation failed")
    return w, p_ref, p_tgt


def domain_probs(X, d, w, folds, trees=DOMAIN_TREES, threads=XGB_THREADS, seed=SEED):
    """Cross-fitted P(target | x): as analysis_errors.typicality (train.XGB_PARAMS, n_estimators=trees, CPU,
    n_jobs=threads, random_state=seed, no early stopping), plus the prior-equalisation sample weights."""
    p = np.full(len(d), np.nan)
    clf = None
    for tr, te in folds:
        clf = xgb.XGBClassifier(**T.XGB_PARAMS, n_estimators=trees, tree_method="hist", device="cpu",
                                n_jobs=threads, random_state=seed)
        clf.fit(X[tr], d[tr], sample_weight=w[tr], verbose=False)
        p[te] = clf.predict_proba(X[te])[:, 1]
    require(np.isfinite(p).all(), "a row got no cross-fitted domain probability")
    return p, clf.get_params()["objective"]


class WeightedAUC:
    """Weighted ROC AUC for fixed scores, P(s+ > s-) + P(s+ = s-) / 2 under row weights (= sklearn's trapezoidal
    roc_auc_score with sample_weight). Scores are sorted once, so each bootstrap resample costs O(n)."""

    def __init__(self, score, d):
        score = np.asarray(score, float)
        self.order = np.argsort(score, kind="stable")
        s = score[self.order]
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
        self.pos = np.asarray(d)[self.order] == 1

    def __call__(self, w) -> float:
        ws = np.asarray(w, float)[self.order]
        wp = np.add.reduceat(np.where(self.pos, ws, 0.0), self.starts)
        wn = np.add.reduceat(np.where(self.pos, 0.0, ws), self.starts)
        tp, tn = float(wp.sum()), float(wn.sum())
        if not (tp > 0 and tn > 0):
            raise RuntimeError("weighted AUC undefined: a domain has zero weight in this resample")
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (tp * tn))


def boot_rows(n: int, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = BOOT_CHUNK):
    """default_rng(seed).integers(0, n, (n_boot, n)) drawn `chunk` rows at a time (selftest: identical draws)."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        yield rng.integers(0, n, (b, n))
        done += b


def a1_verdict(ci) -> dict:
    """Amendment 2 rule on the PRIMARY difference AUC(x + y) - AUC(x + y_perm)."""
    sup = bool(ci[0] > 0)  # the CI excludes 0 and is positive <=> its lower end is > 0
    neg = bool(ci[1] < 0)  # a negative CI is not interpreted
    zh, en = A1_WORDING[sup]
    return {"supports_shift_beyond_prior": sup, "ci_negative_not_interpreted": neg,
            "wording_zh": zh + (f"；{A1_NEGATIVE[0]}" if neg else ""),
            "wording_en": en + (f"; {A1_NEGATIVE[1]}" if neg else "")}


def permute_within_domain(y_ref, y_tgt, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Placebo labels: one default_rng(seed) per pair, the reference rows' labels permuted first, then the target's."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.asarray(y_ref, int)), rng.permutation(np.asarray(y_tgt, int))


def conditional_shift(X_ref, y_ref, X_tgt, y_tgt, n_cls: int, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    X = np.vstack([X_ref, X_tgt]).astype(np.float32)
    n_ref = len(X_ref)
    d = np.r_[np.zeros(n_ref, int), np.ones(len(X_tgt), int)]
    y = np.r_[y_ref, y_tgt].astype(int)
    yp_ref, yp_tgt = permute_within_domain(y_ref, y_tgt, seed)
    y_perm = np.r_[yp_ref, yp_tgt]
    w, p_ref, p_tgt = prior_equalisation_weights(y_ref, y_tgt, n_cls)  # one weight vector for all three versions
    folds = list(StratifiedKFold(DOMAIN_FOLDS, shuffle=True, random_state=SEED).split(X, d))  # same folds for all
    onehot = np.eye(n_cls, dtype=np.float32)
    versions_ = {"x": X, "x_y": np.hstack([X, onehot[y]]), "x_yperm": np.hstack([X, onehot[y_perm]])}
    probs, objective = {}, None
    for k, Xk in versions_.items():
        probs[k], objective = domain_probs(Xk, d, w, folds)
    auc = {k: float(roc_auc_score(d, p, sample_weight=w)) for k, p in probs.items()}
    fast = {k: WeightedAUC(p, d) for k, p in probs.items()}
    require(all(abs(fast[k](w) - auc[k]) < 1e-10 for k in auc), "fast weighted AUC differs from sklearn")
    boot, i = {k: np.empty(n_boot) for k in auc}, 0
    for idx in boot_rows(len(d), n_boot, seed):
        for row in idx:
            ww = w * np.bincount(row, minlength=len(d))  # a resample = the rows' multiplicities as extra weights
            for k in auc:
                boot[k][i] = fast[k](ww)
            i += 1
    require(i == n_boot, "bootstrap count")
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    prim, sec = boot["x_y"] - boot["x_yperm"], boot["x_y"] - boot["x"]
    ci_prim, ci_sec = pct(prim), pct(sec)
    w_tgt = w[n_ref:]
    perm_prior = np.bincount(yp_tgt, weights=w_tgt, minlength=n_cls) / w_tgt.sum()
    return {"n_reference": int(n_ref), "n_target": int(len(y_tgt)),
            "p_reference": p_ref.tolist(), "p_target": p_tgt.tolist(),
            "target_weight_range": [float(w_tgt.min()), float(w_tgt.max())],
            "auc_x": auc["x"], "auc_x_plus_onehot_y": auc["x_y"], "auc_x_plus_onehot_y_perm": auc["x_yperm"],
            "primary_difference": auc["x_y"] - auc["x_yperm"], "primary_difference_ci95": ci_prim,
            "primary_bootstrap_mean": float(prim.mean()),
            "secondary_difference": auc["x_y"] - auc["x"], "secondary_difference_ci95": ci_sec,
            "secondary_ci_excludes_0_positive": bool(ci_sec[0] > 0),
            "auc_x_ci95": pct(boot["x"]), "auc_x_plus_onehot_y_ci95": pct(boot["x_y"]),
            "auc_x_plus_onehot_y_perm_ci95": pct(boot["x_yperm"]),
            "y_perm": f"y permuted within each domain, default_rng({seed}) (reference rows first, then target); the "
                      "same weight vector as the other versions",
            "y_perm_weighted_target_prior_max_abs_diff_vs_reference": float(np.abs(perm_prior - p_ref).max()),
            "ci_note": A1_CI_NOTE, "n_boot": n_boot, "seed": seed, "xgb_objective": objective,
            **a1_verdict(ci_prim)}


# ============================================================================= A2: local-difficulty confound check
def knn_label_entropy(X_ref, y_ref, n_cls: int, X_query=None, k: int = KNN_K) -> np.ndarray:
    """Entropy (nats) of the genre distribution of the k nearest reference songs (Euclidean, brute force).
    X_query=None: the reference songs themselves, leave-one-out (sklearn's kneighbors() drops each row's own index)."""
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean").fit(X_ref)
    idx = nn.kneighbors(X_query, return_distance=False)
    lab = np.asarray(y_ref)[idx]
    counts = np.zeros((len(lab), n_cls))
    np.add.at(counts, (np.arange(len(lab))[:, None], lab), 1)
    p = counts / k
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(1)


def logistic_rank(cov: dict, correct, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """correct ~ z(rank cov_1) + ... : unpenalised logistic regression (analysis_errors.logit_fit) on percentile ranks
    standardised once on the split (analysis_errors.pct_rank / zscore); bootstrap rows = analysis_errors.boot_indices
    (default_rng(seed)); n_boot=0 -> point estimate only."""
    y = np.asarray(correct, int)
    require(y.min() != y.max(), "single outcome class")
    cols, std = [], {}
    for k, v in cov.items():
        z, mu, sd = AE.zscore(AE.pct_rank(v))
        require(sd > 0, f"z(rank {k}) undefined: constant covariate")
        cols.append(z)
        std[k] = {"rank_mean": mu, "rank_sd": sd}
    Z = np.column_stack(cols)
    est, n_iter = AE.logit_fit(Z, y)
    names = ["intercept", *[f"z_rank_{k}" for k in cov]]
    out = {"formula": "correct ~ " + " + ".join(f"z(rank {k})" for k in cov), "n": int(len(y)), "n_boot": n_boot,
           "seed": seed, "lbfgs_iter_point_fit": n_iter, "point_fit_hit_iter_cap": bool(n_iter >= AE.LOGIT_MAX_ITER),
           "standardisation_of_ranks": std}
    if n_boot:
        B, its = np.empty((n_boot, len(names))), np.empty(n_boot, int)
        for b, idx in enumerate(AE.boot_indices(len(y), n_boot, seed)):
            if y[idx].min() == y[idx].max():
                raise RuntimeError("bootstrap resample with a single outcome class")
            B[b], its[b] = AE.logit_fit(Z[idx], y[idx])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        out["terms"] = {t: {"coef": float(est[i]), "ci95": [float(lo[i]), float(hi[i])]} for i, t in enumerate(names)}
        out["lbfgs_iter_max_bootstrap"] = int(its.max())
        out["bootstrap_fits_hit_iter_cap"] = int((its >= AE.LOGIT_MAX_ITER).sum())
    else:
        out["terms"] = {t: {"coef": float(est[i])} for i, t in enumerate(names)}
    return out


def a2_verdict(term: dict) -> dict:
    neg = bool(term["coef"] < 0 and term["ci95"][1] < 0)  # negative and the CI excludes 0
    zh, en = A2_WORDING[neg]
    return {"t_negative_and_ci_excludes_0": neg, "wording_zh": zh, "wording_en": en}


def replicate_analysis_errors(a: dict) -> dict:
    """analysis_errors' primary model correct ~ z(rank t) + z(rank c), recomputed (point fit) from its per-song values,
    must equal its recorded coefficients: confirms the per-song values were read and aligned correctly."""
    out = {}
    for s in SPLITS:
        got = logistic_rank({"t": a["t"][s], "c": a["c"][s]}, a["correct"][s], n_boot=0)["terms"]
        want = a["recorded_logit"][s]
        diff = max(abs(got["intercept"]["coef"] - want["intercept"]["coef"]),
                   abs(got["z_rank_t"]["coef"] - want["z_t"]["coef"]), abs(got["z_rank_c"]["coef"] - want["z_c"]["coef"]))
        out[s] = {"recomputed": {k: v["coef"] for k, v in got.items()},
                  "recorded": {k: v["coef"] for k, v in want.items()}, "max_abs_diff": diff, "tolerance": REPL_TOL}
        log(f"  analysis_errors logistic replication ({s}): max |diff| = {diff:.3g}")
        require(diff < REPL_TOL, f"{s}: analysis_errors' logistic not reproduced from its per-song values ({diff})")
    return out


# ============================================================================= data sources
class RealSource:
    """Project data. Every label file is read through train.load_split (pandas.read_csv, firewalled by the stages)."""
    name = "real"

    def b_inputs(self) -> dict:
        """C4's base-model probabilities (cache only), train + valid labels and C4's recorded held-out numbers.
        Never opens the test labels."""
        AE.offline_nltk()
        groups = E4.parse_groups(CONTROL_GROUPS)
        caches = AE.source_caches(E4, groups)
        others = [T.DATA / f for f in ("train_features.csv", "train_labels.csv", "valid_features.csv",
                                       "valid_labels.csv", "test_features.csv")] + [AE_INPUTS, ROUND4_RESULTS,
                                                                                    ROUND4_GPU]
        missing = [p.name for p in caches + others if not p.exists()]
        if missing:
            raise SystemExit(f"missing input(s), refusing to train or rebuild them: {missing}")
        sha_before = {rel(p): sha256(p) for p in caches + others}
        rec = json.loads(ROUND4_RESULTS.read_text(encoding="utf-8"))
        gpu = json.loads(ROUND4_GPU.read_text(encoding="utf-8"))
        require(rec["summary"]["selected"] == C4_NAME and rec["summary"]["control"] == E4.control_label(groups)
                and gpu["final_selection"] == C4_NAME and gpu["control_groups"] == list(groups),
                "round-4 results do not describe C4 = S*+qemb + M5")
        m5 = rec["held_out"][C4_NAME]
        require(m5["valid_acc"] == SPEC_C4["valid_acc"] and m5["test_acc"] == SPEC_C4["test_acc"],
                f"recorded C4 {m5} differs from the pre-registration's {SPEC_C4}")
        z = np.load(AE_INPUTS, allow_pickle=False)
        train, valid = T.load_split("train"), T.load_split("valid")
        test_x = E4.load_unlabelled("test")
        require(np.array_equal(valid["trackID"].to_numpy(), E4.load_unlabelled("valid")["trackID"].to_numpy()),
                "valid: label-merged rows are not in features-file order")
        le = LabelEncoder().fit(train["genre"])
        classes = [str(c) for c in le.classes_]
        require(classes == [str(c) for c in z["classes"]], "class order differs from analysis_inputs.npz")
        y_train, y_valid = le.transform(train["genre"]), le.transform(valid["genre"])
        require(np.array_equal(y_train, z["y_train"]), "train labels differ from analysis_inputs.npz")
        for s, df in (("train", train), ("valid", valid), ("test", test_x)):
            require(np.array_equal(df["trackID"].to_numpy(), z[f"trackID_{s}"]), f"{s}: rows differ from the npz")
        feats = E4.build_feats(train, {"valid": valid, "test": test_x}, "train", groups)
        ctx = E4.Context("train", feats, y_train, SPLITS, groups, True)  # cache-only: a miss raises, never trains
        cfg = E4.cfg_of(C4_NAME)
        comps = [ctx.members(cfg, r) for r in range(E.N_REPEATS)]       # = explore4.Context.heldout's inputs
        n_m = len(comps[0])
        oof = [np.mean([c[i][0] for c in comps], 0) for i in range(n_m)]
        ev = {k: [np.mean([c[i][1][k] for c in comps], 0) for i in range(n_m)] for k in SPLITS}
        sha_after = {rel(p): sha256(p) for p in caches + others}
        require(sha_after == sha_before, "an input file changed while it was being read")
        return {"source": self.name, "classes": classes, "y_train": y_train, "y_valid": y_valid,
                "trackID_valid": valid["trackID"].to_numpy(), "trackID_test": test_x["trackID"].to_numpy(),
                "model_names": ctx.model_names() + ["r4_moe (train_r4_moe_r*)"],
                "oof": oof, "valid": ev["valid"], "test": ev["test"],
                "ref": {"p_valid": z["p_c4_valid"], "p_test": z["p_c4_test"],
                        "source": f"{rel(AE_INPUTS)} (p_c4_valid, p_c4_test; analysis_errors `reproduce`)"},
                "recorded": {"source": rel(ROUND4_RESULTS), "valid": {"accuracy": m5["valid_acc"]},
                             "test": {"accuracy": m5["test_acc"], "macro_f1": m5["test_macro_f1"],
                                      "ci95": rec["summary"]["test_ci95"]},
                             "train_valid_refit": rec["summary"].get("train_valid_refit")},
                "inputs_sha256": sha_before}

    def test_labels(self, classes: list[str], trackID_test: np.ndarray) -> tuple[np.ndarray, dict]:
        test = T.load_split("test")
        require(np.array_equal(test["trackID"].to_numpy(), trackID_test), "test: rows misaligned")
        require(set(test["genre"]) <= set(classes), "test: unknown genre")
        idx = {c: i for i, c in enumerate(classes)}
        return test["genre"].map(idx).to_numpy(int), {rel(T.DATA / LABEL_FILE["test"]): sha256(T.DATA / LABEL_FILE["test"])}

    def c4_refit_per_song(self) -> dict:
        """The pre-registration asks for McNemar vs the C4 train+valid refit only if its per-song predictions exist."""
        rec = json.loads(ROUND4_RESULTS.read_text(encoding="utf-8"))
        refit = rec["summary"].get("train_valid_refit") or {}
        per_song_keys = sorted(set(refit) - {"test_acc", "test_macro_f1", "test_ci95"})
        files = sorted(p.name for p in OUT.glob("test_predictions*.csv"))
        if per_song_keys:
            raise SystemExit(f"unexpected per-song refit fields {per_song_keys}: the McNemar vs the refit is not "
                             "implemented; review before running final")
        return {"available": False, "recorded_aggregate": refit, "test_prediction_files_in_outputs": files,
                "note": (f"{rel(ROUND4_RESULTS)} stores only aggregate refit numbers and explore4 `final` writes no "
                         "per-song predictions; the test_predictions*.csv files in outputs/ are v1 (train.py) and the "
                         "round-2 train+valid refit (explore.py), not C4. McNemar is reported vs C4 train-only only.")}

    def a_inputs(self) -> dict:
        """Before diag's marker: features, train labels, C4's probabilities and train OOF (analysis_inputs.npz) and
        the hashes. outputs/analysis_errors.json (per-song C4 correctness, derived from held-out labels) is only
        hashed here, not parsed (amendment 2)."""
        missing = [p.name for p in (AE_INPUTS, AE_RESULTS) if not p.exists()]
        if missing:
            raise SystemExit(f"missing input(s): {missing}")
        sha = {rel(p): sha256(p) for p in (AE_INPUTS, AE_RESULTS)}
        z = np.load(AE_INPUTS, allow_pickle=False)
        return {"source": self.name, "classes": [str(c) for c in z["classes"]],
                "X": {s: z[f"X_{s}"] for s in ("train", *SPLITS)}, "y_train": z["y_train"],
                "trackID": {s: z[f"trackID_{s}"] for s in SPLITS},
                "p_c4": {s: z[f"p_c4_{s}"] for s in SPLITS}, "p_c4_oof_train": z["p_c4_oof_train"],
                "inputs_sha256": sha}

    def per_song(self, a: dict) -> dict:
        """After diag's marker: t, c, C4 correctness and the recorded logistic terms of outputs/analysis_errors.json."""
        raw = AE_RESULTS.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == a["inputs_sha256"][rel(AE_RESULTS)],
                "analysis_errors.json changed since it was hashed")
        ae = json.loads(raw.decode("utf-8"))
        require(ae["inputs"]["npz_sha256"] == a["inputs_sha256"][rel(AE_INPUTS)],
                "analysis_errors.json was made from another npz")
        ps = ae["per_song"]
        for s in SPLITS:
            require(np.array_equal(np.asarray(ps[s]["trackID"], np.int64), a["trackID"][s]),
                    f"{s}: analysis_errors per-song rows differ from the npz")
        return {"t": {s: np.asarray(ps[s]["t"], float) for s in SPLITS},
                "c": {s: np.asarray(ps[s]["c4_confidence"], float) for s in SPLITS},
                "correct": {s: np.asarray(ps[s]["c4_correct"], int) for s in SPLITS},
                "recorded_logit": {s: ae["A2"][s]["logistic"]["primary_rank"]["terms"] for s in SPLITS},
                "features": ae["config"]["typicality"]["features"]}

    def heldout_labels(self, classes: list[str], trackID: dict) -> tuple[dict, dict]:
        idx = {c: i for i, c in enumerate(classes)}
        y, sha = {}, {}
        for s in SPLITS:
            df = T.load_split(s)
            require(np.array_equal(df["trackID"].to_numpy(), trackID[s]), f"{s}: rows misaligned")
            require(set(df["genre"]) <= set(classes), f"{s}: unknown genre")
            y[s] = df["genre"].map(idx).to_numpy(int)
            sha[rel(T.DATA / LABEL_FILE[s])] = sha256(T.DATA / LABEL_FILE[s])
        return y, sha


SYN_PRIOR = np.r_[0.21, 0.13, 0.17, 0.04, 0.1, 0.12, 0.1, 0.13]
SYN_PERM = np.r_[1, 2, 3, 0, 4, 5, 6, 7]  # in the "shift" scenario, base models 0-3 mistake class k for SYN_PERM[k]


class SyntheticSource:
    """Stands in for RealSource in `dryrun` (same return structures, synthetic numbers; label loading replaced).
    scenario "shift": in valid AND test, base models 0-3 confuse classes 0-3 (a label-conditional shift a
                      valid-trained stacker can learn) -> some w > 0 is expected to pass.
    scenario "clean": every base model is near-perfect and unshifted -> w=0 is 100% on valid, so no candidate can be
                      strictly higher in >= 4 repeats -> keep C4.
    fail_on="test_labels" raises inside test_labels() (failure path after final's marker)."""

    def __init__(self, scenario: str, paths: Paths, seed: int = 0, sizes=(2400, 450, 428), fail_on: str | None = None):
        require(scenario in ("shift", "clean"), f"unknown scenario {scenario}")
        self.name = f"synthetic:{scenario}:seed{seed}"
        self.paths, self.fail_on, self.events = paths, fail_on, []
        rng = np.random.default_rng(seed)
        K, M, D = 8, 7, E.N_AUDIO_META
        n = dict(zip(("train", "valid", "test"), sizes))
        self.classes = [f"synthetic-genre-{i}" for i in range(K)]
        y = {"train": rng.choice(K, n["train"], p=SYN_PRIOR),
             "valid": rng.permutation(np.arange(n["valid"]) % K), "test": rng.permutation(np.arange(n["test"]) % K)}
        self.y = y
        clean = scenario == "clean"

        def base_probs(split):
            yk = y[split]
            hit = (split != "train") & (not clean) & (yk < 4) & (rng.random(len(yk)) < 0.7)
            out = []
            for m in range(M):
                if clean:
                    s, sd, tgt = 9.0, 0.5, yk
                else:
                    s, sd = (2.0, 1.2) if m < 4 else (1.6, 1.2)
                    tgt = np.where(hit, SYN_PERM[yk], yk) if m < 4 else yk
                out.append(softmax(s * np.eye(K)[tgt] + sd * rng.normal(size=(len(yk), K))))
            return out

        self.probs = {k: base_probs(k) for k in ("train", "valid", "test")}
        # reference = an independent copy of explore.fit_stack's stacker line (not this script's fit_stacker)
        ref = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced").fit(
            T.stack_features(self.probs["train"]), y["train"])
        self.ref_p = {k: ref.predict_proba(T.stack_features(self.probs[k])) for k in SPLITS}
        self.trackID = {k: rng.permutation(100_000)[:n[k]].astype(np.int64) for k in ("train", "valid", "test")}

        centers = 0.35 * rng.normal(size=(K, D))

        def feats(split):
            yk = y[split]
            X = centers[yk] + rng.normal(size=(len(yk), D))
            if split != "train":
                X[:, :5] += 0.6                                   # covariate shift
                if not clean:
                    X[yk == 3] += centers[0] - centers[3]         # conditional shift: class 3 looks like class 0
            return X.astype(np.float32)

        self.X = {k: feats(k) for k in ("train", "valid", "test")}
        self.p_c4 = {k: softmax(1.3 * np.eye(K)[y[k]] + rng.normal(size=(n[k], K))) for k in ("train", *SPLITS)}
        self.t = {s: 1 / (1 + np.exp(self.X[s][:, :5].sum(1) / 3 + 0.3 * rng.normal(size=n[s]))) for s in SPLITS}
        self.conf = {s: self.p_c4[s].max(1) for s in SPLITS}
        self.correct = {s: (self.p_c4[s].argmax(1) == y[s]).astype(int) for s in SPLITS}
        # "recorded" analysis_errors coefficients come from analysis_errors' own function (an independent code path)
        self.recorded_logit = {s: AE.logistic_with_ci(self.t[s], self.conf[s], self.correct[s], n_boot=2)
                               ["primary_rank"]["terms"] for s in SPLITS}
        self.sha = {f"synthetic/{scenario}/seed{seed}": arrays_sha256(
            *[p for k in ("train", "valid", "test") for p in self.probs[k]], y["train"], y["valid"])}

    def b_inputs(self) -> dict:
        self.events.append(("b_inputs", None))
        refm = lambda k: {"accuracy": round(float(accuracy_score(self.y[k], self.ref_p[k].argmax(1))), 4)}
        rt = self.ref_p["test"].argmax(1)
        return {"source": self.name, "classes": list(self.classes), "y_train": self.y["train"].copy(),
                "y_valid": self.y["valid"].copy(), "trackID_valid": self.trackID["valid"].copy(),
                "trackID_test": self.trackID["test"].copy(), "model_names": [f"synthetic_model_{m}" for m in range(7)],
                "oof": [p.copy() for p in self.probs["train"]], "valid": [p.copy() for p in self.probs["valid"]],
                "test": [p.copy() for p in self.probs["test"]],
                "ref": {"p_valid": self.ref_p["valid"].copy(), "p_test": self.ref_p["test"].copy(),
                        "source": "synthetic reference (independent copy of explore.fit_stack's stacker)"},
                "recorded": {"source": "synthetic", "valid": refm("valid"),
                             "test": {**refm("test"),
                                      "macro_f1": round(float(f1_score(self.y["test"], rt, average="macro")), 4),
                                      "ci95": E.ci95(rt == self.y["test"])},
                             "train_valid_refit": {"test_acc": None, "note": "synthetic"}},
                "inputs_sha256": dict(self.sha)}

    def test_labels(self, classes, trackID_test):
        self.events.append(("test_labels", self.paths.final_started.exists()))
        if self.fail_on == "test_labels":
            raise RuntimeError("injected failure (dryrun: failure path after the started marker)")
        require(np.array_equal(trackID_test, self.trackID["test"]) and classes == self.classes, "synthetic test rows")
        return self.y["test"].copy(), {"synthetic/test_labels": arrays_sha256(self.y["test"])}

    def c4_refit_per_song(self) -> dict:
        return {"available": False, "recorded_aggregate": None, "test_prediction_files_in_outputs": [],
                "note": "synthetic source: no refit predictions"}

    def a_inputs(self) -> dict:
        self.events.append(("a_inputs", None))
        return {"source": self.name, "classes": list(self.classes),
                "X": {k: self.X[k].copy() for k in ("train", *SPLITS)}, "y_train": self.y["train"].copy(),
                "trackID": {s: self.trackID[s].copy() for s in SPLITS},
                "p_c4": {s: self.p_c4[s].copy() for s in SPLITS}, "p_c4_oof_train": self.p_c4["train"].copy(),
                "inputs_sha256": dict(self.sha)}

    def per_song(self, a: dict) -> dict:
        self.events.append(("per_song", self.paths.diag_started.exists()))
        return {"t": {s: self.t[s].copy() for s in SPLITS}, "c": {s: self.conf[s].copy() for s in SPLITS},
                "correct": {s: self.correct[s].copy() for s in SPLITS}, "recorded_logit": self.recorded_logit,
                "features": f"synthetic X ({E.N_AUDIO_META} columns)"}

    def heldout_labels(self, classes, trackID):
        self.events.append(("heldout_labels", self.paths.diag_started.exists()))
        require(all(np.array_equal(trackID[s], self.trackID[s]) for s in SPLITS), "synthetic held-out rows")
        return {s: self.y[s].copy() for s in SPLITS}, {"synthetic/heldout_labels": arrays_sha256(*[self.y[s] for s in SPLITS])}


# ============================================================================= config record
def config() -> dict:
    return {
        "C4": "S*+qemb + M5 (explore4.Context.members(cfg_of('M5')) on cache-only runners, as explore4 `final` and "
              "analysis_errors `reproduce`)",
        "base_models": "train only; train OOF averaged over the 5 repeats, valid/test averaged over all 25 fold models "
                       "(explore.fit_stack)",
        "stacker": f"LogisticRegression(C={STACK_C}, class_weight='balanced', max_iter={STACK_MAX_ITER}) on "
                   "train.stack_features (log of clipped base-model probabilities)",
        "class_weight_with_sample_weight": f"sklearn {sklearn.__version__}: 'balanced' uses the sample-weighted class "
                                           "counts (compute_class_weight(sample_weight=...))",
        "w_grid": list(W_KEYS),
        "w0": "valid rows carry weight 0 -> C4's train-only stacker, fitted exactly as C4's (valid rows left out, no "
              "sample_weight), once; every valid-CV fold uses it",
        "w_inf": "valid rows only (unit weights)",
        "w_finite": "train OOF rows weight 1, valid rows weight w (sample_weight)",
        "valid_cv": f"RepeatedStratifiedKFold(n_splits={CV_SPLITS}, n_repeats={CV_REPEATS}, random_state={CV_SEED}) "
                    "on the valid rows, stratified by genre; pooled accuracy per repeat",
        "rule": RULE, "describe_if_none_passes": DESCRIBE_W_IF_NONE,
        "test_ci": "explore.ci95 (default_rng(0), 10,000 row resamples, percentile)",
        "mcnemar": "explore4.mcnemar (exact binomial on the discordant songs)",
        "A1": {"features": f"{E.N_AUDIO_META} audio+meta columns (quantile-normal, transform fitted on train)",
               "versions": "x, x + onehot(y), x + onehot(y_perm) (placebo, amendment 2: y permuted within each "
                           f"domain, default_rng({SEED}), reference rows first)",
               "primary": "AUC(x + y) - AUC(x + y_perm)", "secondary": "AUC(x + y) - AUC(x)",
               "weights": "reference rows 1, target rows p_reference(y) / p_target(y) with the true y; the same "
                          "weight vector for all three versions; used for training and AUC",
               "pairs (reference, target)": [list(p) for p in PAIRS],
               "xgb": {**T.XGB_PARAMS, "n_estimators": DOMAIN_TREES, "tree_method": "hist", "device": "cpu",
                       "n_jobs": XGB_THREADS, "random_state": SEED, "early_stopping": None},
               "cross_fitting": f"StratifiedKFold({DOMAIN_FOLDS}, shuffle=True, random_state={SEED}) by domain, the "
                                "same folds for both versions",
               "bootstrap": f"{N_BOOT} row resamples of the pair, default_rng({SEED}).integers(0, n, (n_boot, n)) "
                            f"(drawn {BOOT_CHUNK} rows at a time), the same resampled rows for every version, models "
                            "not refitted, weighted AUCs recomputed",
               "ci_note": A1_CI_NOTE,
               "rule": "primary CI excludes 0 and is positive -> shift beyond a pure class-prior shift (consistent "
                       "with P(y|x) differing); else not supported (not evidence of absence; conservative, low "
                       "power); a negative CI is not interpreted"},
        "A2": {"d": f"entropy (nats) of the genres of the k={KNN_K} nearest train songs, Euclidean on the "
                    f"{E.N_AUDIO_META} quantile-normal audio+meta columns, brute force; train rows leave-one-out",
               "model": "correct ~ z(rank t) + z(rank c) + z(rank d), unpenalised logistic regression "
                        "(analysis_errors.logit_fit), ranks = analysis_errors.pct_rank within the split",
               "bootstrap": f"{N_BOOT} row resamples, analysis_errors.boot_indices (default_rng({SEED}))",
               "t_c_correct": "outputs/analysis_errors.json per_song (not recomputed), read after diag's marker",
               "reference": "train OOF (C4 nested-CV OOF of analysis_inputs.npz): correct ~ z(rank d), point estimate",
               "rule": "t coefficient negative and CI excludes 0 -> not explained by local difficulty; else -> may "
                       "come from dense genre-overlap regions"}}


# ============================================================================= stage: cv
def stage_cv(src, paths: Paths) -> dict:
    if paths.selection.exists():
        raise SystemExit(f"{paths.selection.name} exists: the selection runs once (pre-registered); not overwriting")
    paths.out.mkdir(parents=True, exist_ok=True)
    refuse_stale_tmp(paths)
    log.open(paths.log)
    try:
        return _cv(src, paths)
    finally:
        log.close()


def _cv(src, paths: Paths) -> dict:
    ident = identity()
    log(f"=== round 5 cv (B selection) on {src.name}, started {now()}; script sha256 {ident['script_sha256']}; "
        f"pre-registration sha256 {ident['prereg_sha256']}")
    require(T.DEVICE == "cpu", "CUDA must be hidden")
    with label_firewall((LABEL_FILE["test"],)):
        b = src.b_inputs()
    check_b(b)
    classes, n_cls = b["classes"], len(b["classes"])
    y_tr, y_va = b["y_train"], b["y_valid"]
    L_tr, L_va = T.stack_features(b["oof"]), T.stack_features(b["valid"])
    log(f"  inputs: {len(b['oof'])} base models, train OOF {L_tr.shape}, valid {L_va.shape}")

    m0, it0 = fit_stacker(L_tr, y_tr, L_va[:0], y_va[:0], "0", n_cls)
    p0 = m0.predict_proba(L_va)
    c4_valid = {"probabilities": c4_prob_check(p0, b["ref"]["p_valid"], "valid"),
                "metrics": c4_metric_check(p0, y_va, b["recorded"]["valid"], "valid")}

    tr0, _ = valid_cv_splits(y_va)[0][0]  # diagnostic: w=0 is the zero-weight limit of the weighted fit
    mz = stacker().fit(np.vstack([L_tr, L_va[tr0]]), np.r_[y_tr, y_va[tr0]],
                       sample_weight=np.r_[np.ones(len(y_tr)), np.zeros(len(tr0))])
    pz = mz.predict_proba(L_va)
    zero_w = {"fold": "repeat 1, fold 1", "max_abs_diff_probabilities": float(np.abs(pz - p0).max()),
              "argmax_identical": bool(np.array_equal(pz.argmax(1), p0.argmax(1))),
              "n_iter": int(np.max(mz.n_iter_)),
              "note": "diagnostic only: the fold's valid rows included with sample weight 0 vs the train-only fit"}
    log(f"  zero-weight diagnostic: {zero_w}")

    log("valid-internal CV")
    cv = valid_internal_cv(L_tr, y_tr, L_va, y_va, n_cls)
    sel = select_w({k: v["correct"] for k, v in cv.items()}, len(y_va))
    log(f"  passed {sel['passed']}; selected {sel['selected']} -> {sel['decision_zh']} ({sel['decision_en']})")
    designated = sel["selected"] or DESCRIBE_W_IF_NONE
    why = "selected" if sel["selected"] else f"no candidate passed: w = {DESCRIBE_W_IF_NONE} (pre-registered)"
    desc = recall_description(y_va, cv, classes, designated, why)
    log(f"  per-class recall change, w={designated} vs w=0: "
        + ", ".join(f"{c}: {v:+.3f}" for c, v in desc["change_vs_w0"].items()))
    reps = valid_cv_splits(y_va)
    out = {"round": 5, "stage": "cv", "source": src.name, **ident, "created": now(),
           "inputs_sha256": b["inputs_sha256"], "reference_probabilities": b["ref"]["source"],
           "recorded_source": b["recorded"]["source"], "classes": classes, "base_models": b["model_names"],
           "n_train": int(len(y_tr)), "n_valid": int(len(y_va)),
           "valid_cv_heldout_sizes": [[int(len(te)) for _, te in folds] for folds in reps],
           "c4_check_valid": c4_valid, "zero_weight_diagnostic": zero_w, "rule": RULE, **sel,
           "secondary_per_class_recall": desc,
           "stacker_n_iter": {k: v["n_iter"] for k, v in cv.items()},
           "stacker_hit_max_iter": any(max(v["n_iter"]) >= STACK_MAX_ITER for v in cv.values()),
           "config": config(), "versions": versions(), "seconds": round(time.time() - T0, 1)}
    js = to_json(out)
    require(not paths.selection.exists(), f"{paths.selection.name} appeared during the run")
    write_new(paths.selection, js)
    log(f"saved {paths.selection} (sha256 {sha256(paths.selection)})")
    return out


# ============================================================================= stage: final
def stage_final(src, paths: Paths) -> dict:
    for p in (paths.results, paths.final_started, paths.summary):
        if p.exists():
            raise SystemExit(f"{p.name} exists: the test evaluation runs once (pre-registered); not overwriting")
    if not paths.selection.exists():
        raise SystemExit(f"{paths.selection.name} missing: run `cv` first")
    refuse_stale_tmp(paths)
    log.open(paths.log)
    try:
        return _final(src, paths)
    finally:
        log.close()


def rederive_selection(sel: dict) -> dict:
    """Amendment 2: re-apply the pre-registered rule to the per-repeat correct counts stored in the selection file;
    the result must equal the recorded choice (and every derived field)."""
    again = json.loads(to_json(select_w({k: sel["candidates"][k]["per_repeat_correct"] for k in W_KEYS},
                                        sel["n_valid"])))
    recorded = {k: sel[k] for k in again}
    same = again == recorded
    log(f"  selection re-derived from the stored per-repeat counts: passed {again['passed']}, selected "
        f"{again['selected']} -> identical to the record: {same}")
    require(same, f"re-derived selection {again['passed']} / {again['selected']} differs from the recorded "
                  f"{sel['passed']} / {sel['selected']}")
    return {"match": True, "passed": again["passed"], "selected": again["selected"]}


def design_note(n_train: int, n_valid: int, chosen) -> dict:
    """Amendment 2, item 6: the weight balance in final differs slightly from the CV's; the repeats are correlated."""
    cv_rows = round(n_valid * (CV_SPLITS - 1) / CV_SPLITS)
    out = {"n_train": n_train, "n_valid": n_valid, "valid_training_rows_per_cv_fold": cv_rows,
           "w21_valid_total_weight_cv": 21 * cv_rows, "w21_valid_total_weight_final": 21 * n_valid,
           "text_zh": (f"final 中 w = 21 時 valid 的總權重（{21 * n_valid}）大於 train（{n_train}），與 CV 中（valid 訓練部分 "
                       f"{cv_rows} 列 × 21 ≈ {21 * cv_rows}）約略相等的設計略有不同；{CV_REPEATS} 個 repeat 重切同一組 "
                       f"{n_valid} 列，彼此相關，證據力有限。"),
           "text_en": (f"in final, w = 21 gives the valid rows a total weight of {21 * n_valid}, more than train's "
                       f"{n_train}, while in the CV ({cv_rows} valid training rows x 21 = {21 * cv_rows}) the two were "
                       f"about equal; the {CV_REPEATS} repeats re-split the same {n_valid} rows, so they are correlated "
                       "and the evidence is limited.")}
    if chosen is not None:
        if chosen == "inf":
            out["selected_weights"] = "w = inf: valid rows only in both the CV folds and final"
        else:
            wv = int(chosen)
            out["selected_weights"] = (f"w = {chosen}: valid total weight {wv * cv_rows} in a CV fold vs {wv * n_valid} "
                                       f"in final (train {n_train})")
    return out


def _final(src, paths: Paths) -> dict:
    ident = identity()
    log(f"=== round 5 final (B on test, once) on {src.name}, started {now()}; script sha256 "
        f"{ident['script_sha256']}; pre-registration sha256 {ident['prereg_sha256']}")
    require(T.DEVICE == "cpu", "CUDA must be hidden")
    sel_sha = sha256(paths.selection)
    sel = json.loads(paths.selection.read_text(encoding="utf-8"))
    require(sel.get("stage") == "cv" and sel.get("round") == 5, "not a round-5 selection file")
    require(sel["script_sha256"] == ident["script_sha256"] and sel["prereg_sha256"] == ident["prereg_sha256"],
            "the selection was made by another script or pre-registration version")
    require(sel["source"] == src.name, f"the selection was made on {sel['source']}, not {src.name}")
    chosen = sel["selected"]
    require(chosen is None or chosen in W_KEYS[1:], f"invalid selection {chosen!r}")
    log(f"  selection {paths.selection.name} (sha256 {sel_sha}): selected {chosen} -> {sel['decision_en']}")
    rederived = rederive_selection(sel)

    with label_firewall((LABEL_FILE["test"],)):
        b = src.b_inputs()
    check_b(b)
    require(b["inputs_sha256"] == sel["inputs_sha256"], "inputs changed since `cv`")
    classes, n_cls = b["classes"], len(b["classes"])
    y_tr, y_va = b["y_train"], b["y_valid"]
    L_tr, L_va, L_te = (T.stack_features(b[k]) for k in ("oof", "valid", "test"))
    m0, it0 = fit_stacker(L_tr, y_tr, L_va[:0], y_va[:0], "0", n_cls)
    p0_valid = m0.predict_proba(L_va)
    c4_valid = {"probabilities": c4_prob_check(p0_valid, b["ref"]["p_valid"], "valid"),
                "metrics": c4_metric_check(p0_valid, y_va, b["recorded"]["valid"], "valid")}
    p_test, n_iter = {"0": m0.predict_proba(L_te)}, {"0": it0}
    c4_test_prob = c4_prob_check(p_test["0"], b["ref"]["p_test"], "test")  # amendment 2: no labels, before the marker
    if chosen is not None:
        mw, n_iter[chosen] = fit_stacker(L_tr, y_tr, L_va, y_va, chosen, n_cls)  # train OOF + ALL valid rows
        p_test[chosen] = mw.predict_proba(L_te)
        log(f"  final stacker w={chosen}: train OOF + all {len(y_va)} valid rows, n_iter {n_iter[chosen]}")
    refit = src.c4_refit_per_song()
    notes = design_note(int(len(y_tr)), int(len(y_va)), chosen)

    refuse_stale_tmp(paths)
    started = {"started": now(), "stage": "final", "source": src.name, **ident, "selection_sha256": sel_sha,
               "selected": chosen, "selection_rederived_match": rederived["match"],
               "c4_test_probabilities_match": c4_test_prob["match"], "inputs_sha256": b["inputs_sha256"]}
    write_new(paths.final_started, to_json(started))  # exclusive, before any test label is read
    log(f"started marker written: {paths.final_started.name}")
    try:
        return _final_after_marker(src, paths, sel, b, p_test, n_iter, refit, started,
                                   {"valid": c4_valid, "test_probabilities": c4_test_prob}, rederived, notes)
    except BaseException:
        log("FAILED after the started marker; traceback:\n" + traceback.format_exc())
        raise


def _final_after_marker(src, paths, sel, b, p_test, n_iter, refit, started, c4_pre, rederived, notes) -> dict:
    log("reading test labels")
    y_te, te_sha = src.test_labels(b["classes"], b["trackID_test"])
    chosen = sel["selected"]
    c4_test = {"probabilities": c4_pre["test_probabilities"],
               "metrics": c4_metric_check(p_test["0"], y_te, b["recorded"]["test"], "test")}
    rows = {"0": {"model": "w = 0 (C4, train-only stacker)", **test_metrics(y_te, p_test["0"])}}
    mcn = None
    if chosen is not None:
        rows[chosen] = {"model": f"w = {chosen} (train OOF + all valid rows)", **test_metrics(y_te, p_test[chosen])}
        mcn = E4.mcnemar(p_test["0"].argmax(1) == y_te, p_test[chosen].argmax(1) == y_te)
    for k, r in rows.items():
        log(f"  test {r['model']}: acc {r['test_acc']:.4f}  macro-F1 {r['test_macro_f1']:.4f}  CI95 {r['test_ci95']}")
    if mcn is not None:
        log(f"  McNemar vs C4 train-only (ref = C4): {mcn}")
    log(f"  McNemar vs C4 train+valid refit: not available ({refit['note']})")
    B = {"selection": {k: v for k, v in sel.items() if k not in ("config", "versions", "seconds")},
         "selection_file_sha256": started["selection_sha256"], "selection_rederived": rederived,
         "c4_reproduction": {"valid": c4_pre["valid"], "test": c4_test},
         "selected": chosen, "decision_zh": sel["decision_zh"], "decision_en": sel["decision_en"],
         "test": rows,
         "mcnemar_vs_C4_train_only": mcn if mcn is not None else
         {"note": "no candidate passed: only w = 0 (= C4) is reported"},
         "mcnemar_vs_C4_train_valid_refit": refit, "design_notes": notes,
         "final_stacker_n_iter": n_iter, "final_stacker_hit_max_iter": any(v >= STACK_MAX_ITER for v in n_iter.values()),
         "per_song_test": {"trackID": b["trackID_test"], "classes": b["classes"],
                           **{f"pred_w{k}": p.argmax(1) for k, p in p_test.items()}}}
    res = {"round": 5, "stage": "final", "source": src.name,
           "preregistration": started["prereg"], "prereg_sha256": started["prereg_sha256"],
           "script": started["script"], "script_sha256": started["script_sha256"],
           "started_marker": started, "finished": now(), "disclosure": DISCLOSURE,
           "inputs_sha256": b["inputs_sha256"], "test_labels_sha256": te_sha,
           "config": config(), "versions": versions(), "B": B,
           "A_status": "pending: moved to round5_diag.py (amendment 3)", "seconds_final": round(time.time() - T0, 1)}
    js, md = to_json(res), render_summary(res) + "\n"  # both complete in memory before either file is created

    def writer():
        for p in (paths.results, paths.summary):
            require(not p.exists(), f"{p.name} appeared during the run")
        write_new(paths.results, js)
        log(f"saved {paths.results}")
        write_new(paths.summary, md)
        log(f"saved {paths.summary}")

    write_protected([(paths.results, js), (paths.summary, md)], writer)
    return res


# ============================================================================= stage: diag
def stage_diag(src, paths: Paths) -> dict:
    if not paths.results.exists():
        raise SystemExit(f"{paths.results.name} missing: run `final` first (A comes after B's test evaluation)")
    if paths.diag_started.exists():
        raise SystemExit(f"{paths.diag_started.name} exists: diag runs once; not overwriting")
    refuse_stale_tmp(paths)
    log.open(paths.log)
    try:
        return _diag(src, paths)
    finally:
        log.close()


def _diag(src, paths: Paths) -> dict:
    ident = identity()
    log(f"=== round 5 diag (A1, A2; descriptive) on {src.name}, started {now()}; script sha256 "
        f"{ident['script_sha256']}; pre-registration sha256 {ident['prereg_sha256']}")
    require(T.DEVICE == "cpu", "CUDA must be hidden")
    raw = paths.results.read_bytes()
    res = json.loads(raw.decode("utf-8"))
    require(res.get("round") == 5 and res.get("stage") == "final" and "B" in res, "not round 5's final results")
    require("A" not in res, "the results already contain A")
    require(res["source"] == src.name, f"the results were made on {res['source']}, not {src.name}")
    if res["script_sha256"] != ident["script_sha256"]:
        log(f"  NOTE: final ran with script sha256 {res['script_sha256']}; diag runs with {ident['script_sha256']}")
    with label_firewall((LABEL_FILE["valid"], LABEL_FILE["test"])):
        a = src.a_inputs()
    n_cls = len(a["classes"])
    log("A2 local difficulty d(x) (features and train labels only)")
    X, y_tr = a["X"], np.asarray(a["y_train"], int)
    dx = {s: knn_label_entropy(X["train"], y_tr, n_cls, X[s]) for s in SPLITS}
    dx["train_loo"] = knn_label_entropy(X["train"], y_tr, n_cls)
    refuse_stale_tmp(paths)
    started = {"started": now(), "stage": "diag", "source": src.name, **ident,
               "results_sha256_before": hashlib.sha256(raw).hexdigest(), "inputs_sha256": a["inputs_sha256"]}
    write_new(paths.diag_started, to_json(started))  # exclusive, before held-out labels / per-song correctness
    log(f"started marker written: {paths.diag_started.name}")
    try:
        return _diag_after_marker(src, paths, raw, res, a, dx, started)
    except BaseException:
        log("FAILED after the started marker; traceback:\n" + traceback.format_exc())
        raise


def _diag_after_marker(src, paths, raw, res, a, dx, started) -> dict:
    classes, n_cls = a["classes"], len(a["classes"])
    log("reading the per-song t, c and C4 correctness (outputs/analysis_errors.json)")
    ps = src.per_song(a)
    repl = replicate_analysis_errors(ps)
    log("reading valid/test labels")
    y_held, lab_sha = src.heldout_labels(classes, a["trackID"])
    y = {"train": np.asarray(a["y_train"], int), **y_held}
    for s in SPLITS:
        require(np.array_equal(ps["correct"][s], (a["p_c4"][s].argmax(1) == y[s]).astype(int)),
                f"{s}: per-song C4 correctness differs from the npz probabilities and the labels")
        require(np.allclose(ps["c"][s], a["p_c4"][s].max(1), rtol=0, atol=1e-12), f"{s}: per-song confidence differs")
    log("  per-song correctness / confidence consistent with the npz and the labels")

    log(f"A1 conditional-shift test with placebo ({N_BOOT} bootstrap resamples per pair; {A1_CI_NOTE})")
    a1 = {}
    for ref_s, tgt_s in PAIRS:
        t0 = time.time()
        r = conditional_shift(a["X"][ref_s], y[ref_s], a["X"][tgt_s], y[tgt_s], n_cls)
        a1[f"{ref_s}_vs_{tgt_s}"] = {"reference": ref_s, "target": tgt_s, **r}
        cp, cs = r["primary_difference_ci95"], r["secondary_difference_ci95"]
        log(f"  {ref_s} vs {tgt_s}: weighted AUC x {r['auc_x']:.4f}, x+y {r['auc_x_plus_onehot_y']:.4f}, "
            f"x+y_perm {r['auc_x_plus_onehot_y_perm']:.4f}; primary {r['primary_difference']:+.4f} "
            f"[{cp[0]:+.4f}, {cp[1]:+.4f}], secondary {r['secondary_difference']:+.4f} [{cs[0]:+.4f}, {cs[1]:+.4f}] "
            f"-> {r['wording_zh']} ({time.time() - t0:.0f}s)")

    log(f"A2 confound check ({N_BOOT} bootstrap resamples per split)")
    a2 = {}
    for s in SPLITS:
        t0 = time.time()
        lg = logistic_rank({"t": ps["t"][s], "c": ps["c"][s], "d": dx[s]}, ps["correct"][s])
        a2[s] = {"d_summary": AE.quantiles(dx[s]), "logistic": lg, **a2_verdict(lg["terms"]["z_rank_t"]),
                 "spearman_t_d": float(spearmanr(ps["t"][s], dx[s]).statistic),
                 "spearman_c_d": float(spearmanr(ps["c"][s], dx[s]).statistic)}
        tt = lg["terms"]["z_rank_t"]
        log(f"  {s}: z(rank t) {tt['coef']:+.4f} CI95 [{tt['ci95'][0]:+.4f}, {tt['ci95'][1]:+.4f}]; "
            f"z(rank d) {lg['terms']['z_rank_d']['coef']:+.4f} -> {a2[s]['wording_zh']} ({time.time() - t0:.0f}s)")
    ok_tr = (np.asarray(a["p_c4_oof_train"]).argmax(1) == y["train"]).astype(int)
    a2["reference_train_oof"] = {"d_summary": AE.quantiles(dx["train_loo"]),
                                 "C4_train_oof_accuracy": float(ok_tr.mean()),
                                 "logistic": logistic_rank({"d": dx["train_loo"]}, ok_tr, n_boot=0)}
    log(f"  reference train OOF: z(rank d) {a2['reference_train_oof']['logistic']['terms']['z_rank_d']['coef']:+.4f}")
    a2["analysis_errors_replication"] = repl
    a2["features"] = ps["features"]
    a2["any_fit_hit_iter_cap"] = any(a2[s]["logistic"]["point_fit_hit_iter_cap"]
                                     or a2[s]["logistic"]["bootstrap_fits_hit_iter_cap"] > 0 for s in SPLITS)

    merged = {k: v for k, v in res.items() if k != "A_status"}
    merged["A"] = {"A1": a1, "A1_ci_note": A1_CI_NOTE, "A2": a2}
    merged["diag"] = {"started_marker": started, "finished": now(), "inputs_sha256": a["inputs_sha256"],
                      "heldout_labels_sha256": lab_sha, "seconds_diag": round(time.time() - T0, 1)}
    js, md = to_json(merged), render_summary(merged) + "\n"  # complete in memory before any file changes

    def writer():
        require(paths.results.read_bytes() == raw, f"{paths.results.name} changed during diag")
        replace_file(paths.results, js)
        log(f"updated {paths.results} (B section unchanged, A added)")
        replace_file(paths.summary, md)
        log(f"updated {paths.summary}")
        require(json.loads(paths.results.read_text(encoding="utf-8"))["B"] == res["B"], "B section changed")

    write_protected([(paths.results, js), (paths.summary, md)], writer)
    return merged


# ============================================================================= summary (tables only)
def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def ci_s(ci) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def render_summary(res: dict) -> str:
    B = res["B"]
    sel = B["selection"]
    L = ["# Round 5: stacker-level domain calibration (B) and shift diagnostics (A)", "",
         f"Pre-registration `{res['preregistration']}` (sha256 `{res['prereg_sha256'][:16]}…`); script "
         f"`{res['script']}` (sha256 `{res['script_sha256'][:16]}…`); data: {res['source']}. "
         f"Final finished {res['finished']}. Full numbers: `outputs/round5_results.json`.", "",
         f"Disclosure: {res['disclosure']}", ""]

    L += ["## B: C4 reproduction with w = 0 (train-only stacker)", ""]
    rows = []
    for s, c in B["c4_reproduction"].items():
        pr, m = c["probabilities"], c["metrics"]["metrics"]
        rows.append([s, f"{pr['max_abs_diff_vs_recorded_probabilities']:.2e}", "yes" if pr["argmax_identical"] else "no",
                     "; ".join(f"{k} {v['reproduced']} (recorded {v['recorded']})" for k, v in m.items()),
                     "yes" if pr["match"] and c["metrics"]["match"] else "no"])
    L += table(["split", "max abs diff vs recorded probabilities (checked before any label of the split)",
                "argmax identical", "metrics", "match"], rows)

    L += [f"## B: selection by valid-internal CV (RepeatedStratifiedKFold({CV_SPLITS}, {CV_REPEATS}, "
          f"random_state={CV_SEED}) on the {sel['n_valid']} valid rows; pooled accuracy per repeat)", ""]
    rows = []
    for k in W_KEYS:
        c = sel["candidates"][k]
        rows.append([f"w = {k}", *[f4(v) for v in c["per_repeat_accuracy"]], f4(c["mean_accuracy"]),
                     "—" if k == "0" else f"{c['n_repeats_higher_than_w0']}/{CV_REPEATS}",
                     "control" if k == "0" else ("yes" if c["passes"] else "no")])
    L += table(["candidate", *[f"r{r + 1}" for r in range(CV_REPEATS)], "mean", "repeats > w=0", "passes"], rows)
    L += [f"Rule: {sel['rule']}", "", f"Decision: **{B['decision_zh']}** ({B['decision_en']}); re-derived in `final` "
          f"from the stored per-repeat counts: {'identical' if B['selection_rederived']['match'] else 'DIFFERENT'}.",
          "", f"Design note: {B['design_notes']['text_zh']} ({B['design_notes']['text_en']})"
          + (f" {B['design_notes']['selected_weights']}." if "selected_weights" in B["design_notes"] else ""), ""]
    zw = sel["zero_weight_diagnostic"]
    L += [f"Diagnostic: valid rows with weight 0 vs the train-only fit ({zw['fold']}): max |Δp| = "
          f"{zw['max_abs_diff_probabilities']:.2e}, argmax identical: {'yes' if zw['argmax_identical'] else 'no'}. "
          f"Stacker hit max_iter in the CV: {'yes' if sel['stacker_hit_max_iter'] else 'no'}.", ""]

    d = sel["secondary_per_class_recall"]
    L += [f"## B: per-class recall on the valid-internal CV, w = {d['designated_w']} vs w = 0 ({d['why']}; mean of the "
          f"{CV_REPEATS} repeats)", ""]
    L += table(["class", "n", "w = 0", f"w = {d['designated_w']}", "change"],
               [[c, d["support"][c], f4(d["recall_w0"][c]), f4(d["recall_designated"][c]),
                 f"{d['change_vs_w0'][c]:+.4f}"] for c in d["support"]])

    L += ["## B: test (scored once)", ""]
    L += table(["model", "n", "test accuracy", "macro-F1", "bootstrap 95% CI"],
               [[r["model"], r["n"], f4(r["test_acc"]), f4(r["test_macro_f1"]), ci_s(r["test_ci95"])]
                for r in B["test"].values()])
    mc = B["mcnemar_vs_C4_train_only"]
    if "p_value" in mc:
        L += [f"McNemar vs C4 train-only: C4-only correct {mc['ref_only_correct']}, w = {B['selected']}-only correct "
              f"{mc['new_only_correct']}, exact p = {mc['p_value']:.4f}.", ""]
    else:
        L += [f"McNemar vs C4 train-only: {mc['note']}.", ""]
    rf = B["mcnemar_vs_C4_train_valid_refit"]
    L += [f"McNemar vs C4 train+valid refit: not available. {rf['note']}", ""]

    if "A" not in res:
        L += ["## A: pending (amendment 3: moved to `round5_diag.py`, `docs/preregistration_round5_diag.md`)", ""]
        return "\n".join(L)
    a1, a2 = res["A"]["A1"], res["A"]["A2"]
    sci = lambda ci: f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
    L += ["## A1 conditional-shift test: does the true label help to tell the domains apart? (with placebo)", "",
          "Cross-fitted XGBoost domain classifier on x, x + onehot(y) and x + onehot(y_perm) (y permuted within each "
          "domain); target rows weighted by p_reference(y) / p_target(y) (one weight vector) for training and AUC. "
          "Primary: AUC(x + y) − AUC(x + y_perm); secondary: AUC(x + y) − AUC(x); row-bootstrap 95% CIs on the same "
          f"resampled rows. Note: {res['A']['A1_ci_note']}.", ""]
    L += table(["reference → target", "n ref", "n target", "AUC x", "AUC x + y", "AUC x + y_perm",
                "primary diff [95% CI]", "secondary diff [95% CI]", "interpretation (primary)"],
               [[f"{r['reference']} → {r['target']}", r["n_reference"], r["n_target"], f4(r["auc_x"]),
                 f4(r["auc_x_plus_onehot_y"]), f4(r["auc_x_plus_onehot_y_perm"]),
                 f"{r['primary_difference']:+.4f} {sci(r['primary_difference_ci95'])}",
                 f"{r['secondary_difference']:+.4f} {sci(r['secondary_difference_ci95'])}", r["wording_zh"]]
                for r in a1.values()])
    L += ["Residual class-prior imbalance of y_perm under the weights (max |weighted target prior − reference "
          "prior|): " + ", ".join(f"{r['reference']} → {r['target']} {r['y_perm_weighted_target_prior_max_abs_diff_vs_reference']:.4f}"
                                 for r in a1.values()) + ".", ""]

    L += ["## A2 confound check: correct ~ z(rank t) + z(rank c) + z(rank d) (bootstrap 95% CI)", "",
          f"d(x) = entropy of the genres of the {KNN_K} nearest train songs; t, c, correct from "
          "`outputs/analysis_errors.json` (read after diag's marker).", ""]
    rows = []
    for s in SPLITS:
        for term, v in a2[s]["logistic"]["terms"].items():
            rows.append([s, term, f4(v["coef"]), ci_s(v["ci95"])])
    L += table(["split", "term", "coef", "95% CI"], rows)
    L += table(["split", "t coefficient negative with CI excluding 0", "interpretation", "Spearman(t, d)",
                "Spearman(c, d)"],
               [[s, "yes" if a2[s]["t_negative_and_ci_excludes_0"] else "no", a2[s]["wording_zh"],
                 f"{a2[s]['spearman_t_d']:+.4f}", f"{a2[s]['spearman_c_d']:+.4f}"] for s in SPLITS])
    ref = a2["reference_train_oof"]
    L += table(["d(x) summary", "mean", "q25", "median", "q75"],
               [[k, *[f4(v["d_summary"][q]) for q in ("mean", "q25", "median", "q75")]]
                for k, v in (("valid", a2["valid"]), ("test", a2["test"]), ("train (leave-one-out)", ref))])
    L += [f"Reference, train OOF (n = {ref['logistic']['n']}, C4 OOF accuracy {f4(ref['C4_train_oof_accuracy'])}): "
          f"correct ~ z(rank d): coef {f4(ref['logistic']['terms']['z_rank_d']['coef'])} (point estimate).", ""]
    rp = a2["analysis_errors_replication"]
    L += [f"Check: analysis_errors' correct ~ z(rank t) + z(rank c) recomputed from its per-song values, max |diff| "
          f"valid {rp['valid']['max_abs_diff']:.1e}, test {rp['test']['max_abs_diff']:.1e}. "
          f"lbfgs iteration cap hit: {'yes' if a2['any_fit_hit_iter_cap'] else 'no'}.", ""]
    return "\n".join(L)


# ============================================================================= selftest
def check(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"selftest failed: {msg}")


def expect_raise(fn, exc=(RuntimeError, SystemExit), msg: str = "") -> None:
    try:
        fn()
    except exc:
        return
    raise RuntimeError(f"selftest failed: expected {exc} ({msg})")


def synthetic_stack(rng, n_tr=1500, n_va=300, K=8, M=7, shift=True):
    y_tr = rng.choice(K, n_tr, p=SYN_PRIOR)
    y_va = rng.permutation(np.arange(n_va) % K)

    def probs(yk, sh):
        hit = sh & (yk < 4) & (rng.random(len(yk)) < 0.7)
        return [softmax((2.0 if m < 4 else 1.6) * np.eye(K)[np.where(hit, SYN_PERM[yk], yk) if m < 4 else yk]
                        + 1.2 * rng.normal(size=(len(yk), K))) for m in range(M)]
    return T.stack_features(probs(y_tr, False)), y_tr, T.stack_features(probs(y_va, shift)), y_va


def stage_selftest(records: Path) -> dict:
    ident = identity()
    rng = np.random.default_rng(123)
    res: dict = {}
    log(f"selftest (synthetic, reads no project data); script sha256 {ident['script_sha256']}")
    check(T.DEVICE == "cpu" and E.DEV == "cpu", "CUDA must be hidden")

    log("selftest: guards, firewall, records")
    expect_raise(lambda: require(False, "x"), RuntimeError, "require")
    with label_firewall(("test_labels.csv",)):
        expect_raise(lambda: pd.read_csv(Path("no-such-dir") / "test_labels.csv"), RuntimeError, "firewall")
        expect_raise(lambda: pd.read_csv(Path("no-such-dir") / "valid_labels.csv"), FileNotFoundError, "not blocked")
    check(pd.read_csv.__name__ == "read_csv", "firewall not removed")
    good = {"status": "ok", "script_sha256": ident["script_sha256"], "prereg_sha256": ident["prereg_sha256"]}
    check(record_problems(good, ident) == [], "record ok")
    check(len(record_problems({**good, "script_sha256": "0" * 64}, ident)) == 1, "record sha")
    check(len(record_problems({**good, "status": "failed"}, ident)) == 1, "record status")
    check(stacker().get_params() == E4.stacker().get_params(), "stacker differs from C4's (explore4.stacker)")

    log("selftest: stacker fits for every w")
    L_tr, y_tr, L_va, y_va = synthetic_stack(rng)
    K = 8
    m0, _ = fit_stacker(L_tr, y_tr, L_va[:0], y_va[:0], "0", K)
    plain = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced").fit(L_tr, y_tr)
    check(np.array_equal(m0.predict_proba(L_va), plain.predict_proba(L_va)), "w=0 is not bit-identical to C4's fit")
    mi, _ = fit_stacker(L_tr, y_tr, L_va, y_va, "inf", K)
    check(np.array_equal(mi.predict_proba(L_va), stacker().fit(L_va, y_va).predict_proba(L_va)), "w=inf")
    m4, _ = fit_stacker(L_tr, y_tr, L_va, y_va, "4", K)
    man = stacker().fit(np.vstack([L_tr, L_va]), np.r_[y_tr, y_va], sample_weight=np.r_[np.ones(len(y_tr)),
                                                                                          np.full(len(y_va), 4.0)])
    check(np.array_equal(m4.predict_proba(L_va), man.predict_proba(L_va)), "w=4 row assembly")
    expect_raise(lambda: fit_stacker(L_tr, y_tr, L_va[y_va != 2], y_va[y_va != 2], "inf", K), RuntimeError,
                 "missing class")
    # sklearn semantics of the objective the stacker minimises (sample weights x balanced class weights + L2), solved
    # to high precision with a second-order solver (lbfgs stops at ~1e-5 here, which would blur the comparison):
    # integer weight == duplicated rows, weight 0 == rows left out; negative control: w=4 != w=1
    tight = lambda: LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", solver="newton-cholesky",
                                       tol=1e-12)
    sw_of = lambda w: np.r_[np.ones(len(y_tr)), np.full(len(y_va), w)]
    X_tv, y_tv = np.vstack([L_tr, L_va]), np.r_[y_tr, y_va]
    pw = tight().fit(X_tv, y_tv, sample_weight=sw_of(4.0)).predict_proba(L_va)
    pdup = tight().fit(np.vstack([L_tr, *[L_va] * 4]), np.r_[y_tr, *[y_va] * 4]).predict_proba(L_va)
    p0w = tight().fit(X_tv, y_tv, sample_weight=sw_of(0.0)).predict_proba(L_va)
    p0p = tight().fit(L_tr, y_tr).predict_proba(L_va)
    p1w = tight().fit(X_tv, y_tv, sample_weight=sw_of(1.0)).predict_proba(L_va)
    res["weight4_vs_duplicated_max_abs_diff"] = float(np.abs(pw - pdup).max())
    res["weight0_vs_left_out_max_abs_diff"] = float(np.abs(p0w - p0p).max())
    res["negative_control_w4_vs_w1_max_abs_diff"] = float(np.abs(pw - p1w).max())
    check(res["weight4_vs_duplicated_max_abs_diff"] < 1e-8, f"weights != duplication: {res}")
    check(res["weight0_vs_left_out_max_abs_diff"] < 1e-8, f"zero weights != left out: {res}")
    check(res["negative_control_w4_vs_w1_max_abs_diff"] > 1e-3, f"negative control: {res}")
    w_sw = sw_of(4.0)
    cw = compute_class_weight("balanced", classes=np.arange(K), y=y_tv, sample_weight=w_sw)
    cw_dup = compute_class_weight("balanced", classes=np.arange(K), y=np.r_[y_tr, *[y_va] * 4])
    check(np.allclose(cw, cw_dup, rtol=1e-13, atol=0), "balanced class weights ignore the sample weights")

    log("selftest: valid-internal CV and the selection rule")
    reps = valid_cv_splits(y_va)
    check(len(reps) == CV_REPEATS and all(len(f) == CV_SPLITS for f in reps), "fold structure")
    for folds in reps:
        for tr, te in folds:
            check(len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(y_va), "fold partition")
            cnt = np.bincount(y_va[te], minlength=K)
            check(cnt.max() - cnt.min() <= 1, "folds not stratified")
    check(np.array_equal(reps[0][0][1], valid_cv_splits(y_va)[0][0][1]), "folds not deterministic")
    cv = valid_internal_cv(L_tr, y_tr, L_va, y_va, K, keys=("0", "21", "inf"))
    acc0 = int((m0.predict_proba(L_va).argmax(1) == y_va).sum())
    check(cv["0"]["correct"] == [acc0] * CV_REPEATS, "w=0 per-repeat accuracy must equal the train-only accuracy")
    check(cv["21"]["pred"].shape == (CV_REPEATS, len(y_va)), "prediction matrix")
    res["synthetic_shift_cv_correct"] = {k: v["correct"] for k, v in cv.items()}
    check(sum(cv["inf"]["correct"]) > sum(cv["0"]["correct"]), "a learnable shift should favour valid-trained stackers")
    base = [300] * 5
    s = select_w({"0": base, "1": [301, 301, 301, 301, 299], "4": [310, 290, 310, 290, 310],
                  "21": [301, 301, 301, 301, 299], "inf": [299] * 5}, 450)
    check(s["passed"] == ["1", "21"] and s["selected"] == "1", f"tie -> smaller w: {s['passed']}, {s['selected']}")
    check(s["candidates"]["4"]["mean_higher_than_w0"] and not s["candidates"]["4"]["passes"], "needs >= 4 repeats")
    s = select_w({"0": base, "1": [301] * 5, "4": [300] * 5, "21": [301, 301, 301, 301, 300], "inf": [305] * 5}, 450)
    check(s["passed"] == ["1", "21", "inf"] and s["selected"] == "inf", "best mean wins")
    check(not s["candidates"]["4"]["passes"], "equal is not higher")
    s = select_w({"0": base, "1": [300, 300, 300, 300, 330], "4": [299] * 5, "21": base, "inf": [290] * 5}, 450)
    check(s["passed"] == [] and s["selected"] is None and s["decision_zh"] == "維持 C4", "nothing passes")
    s = select_w({"0": base, "1": [301, 301, 301, 301, 296], "4": base, "21": base, "inf": base}, 450)
    check(not s["candidates"]["1"]["passes"], "4/5 higher but mean not higher must fail")
    d = recall_description(y_va, cv | {"1": cv["0"], "4": cv["0"]}, [f"g{i}" for i in range(K)], "21", "test")
    check(abs(sum(d["recall_w0"][c] * d["support"][c] for c in d["support"]) - acc0) < 1e-9, "recall vs accuracy")
    ref_ = {"accuracy": round(acc0 / len(y_va), 4)}
    p_ok = m0.predict_proba(L_va)
    check(c4_prob_check(p_ok, p_ok.copy(), "selftest")["match"], "c4_prob_check positive case")
    check(c4_metric_check(p_ok, y_va, ref_, "selftest")["match"], "c4_metric_check positive case")
    expect_raise(lambda: c4_prob_check(p_ok, p_ok + 1e-9, "selftest"), RuntimeError, "c4_prob_check tolerance")
    p_flip = p_ok.copy()
    p_flip[0] = p_flip[0][::-1]
    expect_raise(lambda: c4_prob_check(p_flip, p_ok, "selftest"), RuntimeError, "c4_prob_check argmax")
    expect_raise(lambda: c4_metric_check(p_ok, y_va, {"accuracy": 0.1234}, "selftest"), RuntimeError, "metric check")
    # amendment 2: final re-derives the selection from the stored per-repeat counts
    corr = {"0": [300] * 5, "1": [301] * 5, "4": [302, 302, 302, 302, 290], "21": [299] * 5, "inf": [303] * 5}
    rec_sel = json.loads(to_json({"n_valid": 450, **select_w(corr, 450)}))
    check(rederive_selection(rec_sel) == {"match": True, "passed": ["1", "inf"], "selected": "inf"}, "rederive")
    expect_raise(lambda: rederive_selection({**rec_sel, "selected": "1"}), RuntimeError, "rederive: tampered choice")
    tampered = json.loads(json.dumps(rec_sel))
    tampered["candidates"]["inf"]["per_repeat_correct"] = [299] * 5
    expect_raise(lambda: rederive_selection(tampered), RuntimeError, "rederive: tampered counts")
    dn = design_note(7678, 450, "21")
    check(dn["w21_valid_total_weight_final"] == 9450 and dn["w21_valid_total_weight_cv"] == 7560
          and dn["valid_training_rows_per_cv_fold"] == 360 and "9450" in dn["text_zh"], f"design note {dn}")
    check(failed_path(Path("x") / "round5_results.json").name == "round5_results.failed.json"
          and failed_path(Path("x") / "round5_summary.md").name == "round5_summary.failed.md", "failed paths")
    a, b_ = rng.random(200) < 0.6, rng.random(200) < 0.6
    mn = E4.mcnemar(a, b_)
    check(mn["ref_only_correct"] == int((a & ~b_).sum()) and mn["new_only_correct"] == int((~a & b_).sum()), "mcnemar")

    log("selftest: weighted AUC, prior equalisation, bootstrap draws")
    for n in (50, 877):
        sc = np.round(rng.random(n), 2)  # ties
        dd = (rng.random(n) < 0.3).astype(int)
        ww = rng.random(n) * 3
        f = WeightedAUC(sc, dd)
        check(abs(f(ww) - roc_auc_score(dd, sc, sample_weight=ww)) < 1e-12, "weighted AUC vs sklearn")
        m = np.bincount(rng.integers(0, n, n), minlength=n)
        check(abs(f(ww * m) - roc_auc_score(dd, sc, sample_weight=ww * m)) < 1e-12, "AUC with multiplicities")
        check(abs(f(np.ones(n)) - roc_auc_score(dd, sc)) < 1e-12, "unweighted AUC")
    yr, yt = rng.choice(K, 900, p=SYN_PRIOR), rng.choice(K, 300)
    w, pr, pt = prior_equalisation_weights(yr, yt, K)
    check(abs(w[900:].sum() - 300) < 1e-9 and (w[:900] == 1).all(), "weights total")
    expect_raise(lambda: prior_equalisation_weights(yr, yt[yt != 1], K), RuntimeError, "absent class")
    for n in (878, 8106, 8128):
        nb = 2 * BOOT_CHUNK + 7
        one = np.random.default_rng(SEED).integers(0, n, (nb, n))
        check(np.array_equal(np.vstack(list(boot_rows(n, nb, SEED))), one), f"chunked draws differ (n={n})")
    v_pos, v_zero, v_mid, v_neg = (a1_verdict(c) for c in ([0.01, 0.2], [0.0, 0.2], [-0.01, 0.2], [-0.2, -0.01]))
    check(v_pos["supports_shift_beyond_prior"] and not v_zero["supports_shift_beyond_prior"]
          and not v_mid["supports_shift_beyond_prior"] and not v_neg["supports_shift_beyond_prior"], "A1 rule")
    check(v_pos["wording_zh"] == A1_WORDING[True][0] and v_mid["wording_zh"] == A1_WORDING[False][0], "A1 wording")
    check(v_neg["ci_negative_not_interpreted"] and A1_NEGATIVE[0] in v_neg["wording_zh"]
          and not v_mid["ci_negative_not_interpreted"], "A1 negative CI")
    ya_, yb_ = rng.choice(K, 300), rng.choice(K, 120)
    pa, pb = permute_within_domain(ya_, yb_)
    pa2, pb2 = permute_within_domain(ya_, yb_)
    check(np.array_equal(np.sort(pa), np.sort(ya_)) and np.array_equal(np.sort(pb), np.sort(yb_)), "within-domain")
    check(np.array_equal(pa, pa2) and np.array_equal(pb, pb2) and not np.array_equal(pa, ya_), "permutation seed")
    g = np.random.default_rng(SEED)
    check(np.array_equal(pa, g.permutation(ya_)) and np.array_equal(pb, g.permutation(yb_)), "default_rng(0) order")

    log("selftest: domain classifier with placebo (prior shift only, conditional shift, null characterisation)")
    Kd, dd_ = 4, 10
    cen = 1.5 * rng.normal(size=(Kd, dd_))
    ya, yb = rng.choice(Kd, 1500, p=[0.55, 0.25, 0.15, 0.05]), rng.choice(Kd, 500)
    Xa, Xb = cen[ya] + rng.normal(size=(1500, dd_)), cen[yb] + rng.normal(size=(500, dd_))
    unweighted = typ_auc = AE.typicality(Xa, Xb)["domain_auc"]
    prior_only = conditional_shift(Xa, ya, Xb, yb, Kd, n_boot=2000)
    check(abs(prior_only["auc_x"] - 0.5) < 0.06 and abs(prior_only["auc_x_plus_onehot_y"] - 0.5) < 0.06,
          f"prior shift should vanish under the weights: {prior_only['auc_x']}, {prior_only['auc_x_plus_onehot_y']}")
    check(not prior_only["supports_shift_beyond_prior"], f"prior-only shift flagged: {prior_only}")
    check(not prior_only["secondary_ci_excludes_0_positive"], "prior-only shift flagged by the secondary comparison")
    ka, kb = rng.choice(Kd, 1500), rng.choice(Kd, 500)  # balanced latent classes, same P(x) in both domains
    swap = np.r_[1, 0, 2, 3]
    cond = conditional_shift(cen[ka] + rng.normal(size=(1500, dd_)), ka, cen[kb] + rng.normal(size=(500, dd_)),
                             swap[kb], Kd, n_boot=2000)
    check(abs(cond["auc_x"] - 0.5) < 0.06 and cond["auc_x_plus_onehot_y"] > 0.6, f"conditional shift: {cond['auc_x']}")
    check(abs(cond["auc_x_plus_onehot_y_perm"] - 0.5) < 0.06, f"placebo under balanced priors: {cond}")
    check(cond["supports_shift_beyond_prior"] and cond["wording_zh"] == A1_WORDING[True][0], "conditional shift missed")
    check(abs(cond["primary_difference"] - (cond["auc_x_plus_onehot_y"] - cond["auc_x_plus_onehot_y_perm"])) < 1e-15
          and cond["primary_difference_ci95"][0] <= cond["primary_bootstrap_mean"] <= cond["primary_difference_ci95"][1],
          "primary difference bookkeeping")
    check(prior_only["xgb_objective"] == "binary:logistic", "objective")
    check(unweighted > prior_only["auc_x"], "weights should remove the prior part of the separability")
    # Null characterisation (no conditional shift; amendment 2 expects the primary CI to usually contain 0). Recorded,
    # not asserted: the literal design need not have this property (see the warning).
    null = {}
    for design in ("equal_priors_covariate_shift", "prior_shift_only"):
        rows = []
        for s_ in range(5):
            g = np.random.default_rng(1000 + s_)
            cn = 1.5 * g.normal(size=(Kd, dd_))
            pa_ = [0.25] * 4 if design.startswith("equal") else [0.55, 0.25, 0.15, 0.05]
            y1, y2 = g.choice(Kd, 1500, p=pa_), g.choice(Kd, 500)
            X1, X2 = cn[y1] + g.normal(size=(1500, dd_)), cn[y2] + g.normal(size=(500, dd_))
            if design.startswith("equal"):
                X2[:, :3] += 0.7
            r_ = conditional_shift(X1, y1, X2, y2, Kd, n_boot=2000)
            rows.append({"primary": r_["primary_difference"], "primary_ci95": r_["primary_difference_ci95"],
                         "secondary": r_["secondary_difference"], "secondary_ci95": r_["secondary_difference_ci95"],
                         "y_perm_prior_gap": r_["y_perm_weighted_target_prior_max_abs_diff_vs_reference"]})
        null[design] = {"runs": rows,
                        "primary_ci_contains_0": sum(r["primary_ci95"][0] <= 0 <= r["primary_ci95"][1] for r in rows),
                        "primary_ci_positive": sum(r["primary_ci95"][0] > 0 for r in rows),
                        "secondary_ci_contains_0": sum(r["secondary_ci95"][0] <= 0 <= r["secondary_ci95"][1]
                                                       for r in rows), "n_runs": len(rows)}
    holds = all(v["primary_ci_contains_0"] >= 3 for v in null.values())
    res["A1_null_characterisation"] = {"expectation": "primary CI usually contains 0 without conditional shift",
                                       "holds": holds, **null}
    if not holds:
        warn = ("A1 placebo (amendment 2, literal): without a conditional shift the primary CI contains 0 in "
                + ", ".join(f"{k} {v['primary_ci_contains_0']}/{v['n_runs']} (positive {v['primary_ci_positive']})"
                            for k, v in null.items())
                + "; y_perm keeps its domain's class proportions under the true-y weights, and random one-hot "
                  "columns are noise while true y is redundant with x")
        res.setdefault("warnings", []).append(warn)
        log(f"  WARNING: {warn}")
    res["A1_synthetic"] = {"unweighted_typicality_auc_prior_shift": typ_auc,
                           "prior_only": {k: prior_only[k] for k in ("auc_x", "auc_x_plus_onehot_y",
                                                                     "auc_x_plus_onehot_y_perm",
                                                                     "primary_difference_ci95",
                                                                     "secondary_difference_ci95")},
                           "conditional": {k: cond[k] for k in ("auc_x", "auc_x_plus_onehot_y",
                                                                "auc_x_plus_onehot_y_perm", "primary_difference_ci95",
                                                                "secondary_difference_ci95")}}

    log("selftest: kNN label entropy")
    D = 6
    A_ = np.zeros((30, D))
    A_[:, 0] = np.arange(30) * 0.01
    B_ = np.zeros((25, D))
    B_[:, 0] = 100 + np.arange(25) * 0.01
    Xr = np.vstack([A_, B_])
    yr_ = np.r_[np.zeros(30, int), np.repeat(np.arange(5), 5)]
    q = np.zeros((2, D))
    q[1, 0] = 100.12
    h = knn_label_entropy(Xr, yr_, 8, q)
    check(abs(h[0]) < 1e-12 and abs(h[1] - np.log(5)) < 1e-12, f"entropy hand example {h}")
    yr2 = yr_.copy()
    yr2[0] = 7  # its own label must not count in its leave-one-out neighbourhood
    h_loo = knn_label_entropy(Xr, yr2, 8)
    h_in = knn_label_entropy(Xr, yr2, 8, Xr)
    check(abs(h_loo[0]) < 1e-12 and h_in[0] > 0.1, f"leave-one-out {h_loo[0]}, {h_in[0]}")
    check(abs(h_loo[29]) < 1e-12 and h_loo[5] > 0.1, f"row 29's 25 neighbours exclude row 0, row 5's include it: {h_loo}")

    log("selftest: logistic regression with three rank covariates")
    n = 20000
    u = {k: rng.normal(size=n) for k in ("t", "c", "d")}
    Z = np.column_stack([AE.zscore(AE.pct_rank(u[k]))[0] for k in u])
    beta = np.r_[0.4, -0.5, 0.8, 0.3]
    yy = (rng.random(n) < 1 / (1 + np.exp(-(beta[0] + Z @ beta[1:])))).astype(int)
    est = logistic_rank(u, yy, n_boot=0)["terms"]
    got = np.r_[[est[k]["coef"] for k in ("intercept", "z_rank_t", "z_rank_c", "z_rank_d")]]
    check(np.abs(got - beta).max() < 0.06, f"logistic estimate {got} vs {beta}")
    check(np.abs(got - AE.newton_logit(Z, yy)).max() < 1e-4, "logistic vs IRLS")
    t4, c4, ok4 = rng.normal(size=450), rng.random(450), (rng.random(450) < 0.6).astype(int)
    lb = logistic_rank({"t": t4, "c": c4, "d": rng.random(450)}, ok4, n_boot=300)
    check(all(v["ci95"][0] <= v["coef"] <= v["ci95"][1] for v in lb["terms"].values()), "CI contains the estimate")
    ae2 = AE.logistic_with_ci(t4, c4, ok4, n_boot=2)["primary_rank"]["terms"]
    mine = logistic_rank({"t": t4, "c": c4}, ok4, n_boot=0)["terms"]
    check(max(abs(mine["intercept"]["coef"] - ae2["intercept"]["coef"]), abs(mine["z_rank_t"]["coef"] - ae2["z_t"]["coef"]),
              abs(mine["z_rank_c"]["coef"] - ae2["z_c"]["coef"])) < REPL_TOL, "two-covariate model != analysis_errors'")
    lbi = AE.boot_indices(450, 300, SEED)
    check(np.array_equal(lbi[0], np.random.default_rng(SEED).integers(0, 450, (300, 450))[0]), "boot rows")
    check(a2_verdict({"coef": -0.3, "ci95": [-0.5, -0.1]})["t_negative_and_ci_excludes_0"], "A2 rule 1")
    check(not a2_verdict({"coef": -0.3, "ci95": [-0.5, 0.1]})["t_negative_and_ci_excludes_0"], "A2 rule 2")
    check(not a2_verdict({"coef": 0.3, "ci95": [0.1, 0.5]})["t_negative_and_ci_excludes_0"], "A2 rule 3")
    check(a2_verdict({"coef": 0.3, "ci95": [0.1, 0.5]})["wording_zh"] == A2_WORDING[False][0], "A2 wording")
    res["logit_estimate_vs_truth"] = (got.round(3).tolist(), beta.tolist())

    log("selftest: timing at the real sizes (synthetic data) for the runtime estimates")
    tm = {}
    Lr_tr, yr_tr, Lr_va, yr_va = synthetic_stack(rng, n_tr=7678, n_va=450)
    t0 = time.time()
    mm, it = fit_stacker(Lr_tr, yr_tr, Lr_va[:360], yr_va[:360], "21", K)
    tm["stacker_fit_8038_rows_s_per_iter"] = (time.time() - t0) / max(it, 1)
    t0 = time.time()
    _, it_s = fit_stacker(Lr_tr, yr_tr, Lr_va[:360], yr_va[:360], "inf", K)
    tm["stacker_fit_360_rows_s"] = time.time() - t0
    Xr_ = rng.normal(size=(8128, E.N_AUDIO_META + 8)).astype(np.float32)
    dr = np.r_[np.zeros(7678, int), np.ones(450, int)]
    tr = next(StratifiedKFold(5, shuffle=True, random_state=0).split(Xr_, dr))[0]
    t0 = time.time()
    xgb.XGBClassifier(**T.XGB_PARAMS, n_estimators=DOMAIN_TREES, tree_method="hist", device="cpu",
                      n_jobs=XGB_THREADS, random_state=0).fit(Xr_[tr], dr[tr], sample_weight=np.ones(len(tr)))
    tm["xgb_domain_fit_s"] = time.time() - t0
    sc = rng.random(8128)
    fa, fb = WeightedAUC(sc, dr), WeightedAUC(rng.random(8128), dr)
    t0 = time.time()
    for idx in boot_rows(8128, 200, 1, chunk=100):
        for row in idx:
            ww = np.bincount(row, minlength=8128).astype(float)
            fa(ww), fb(ww)
    tm["auc_bootstrap_s_per_resample"] = (time.time() - t0) / 200
    t0 = time.time()
    knn_label_entropy(rng.normal(size=(7678, E.N_AUDIO_META)), rng.integers(0, 8, 7678), 8)
    tm["knn_train_loo_s"] = time.time() - t0
    t0 = time.time()
    logistic_rank({"t": rng.random(450), "c": rng.random(450), "d": rng.random(450)},
                  (rng.random(450) < 0.6).astype(int), n_boot=300)
    tm["logistic3_bootstrap_s_per_fit"] = (time.time() - t0) / 300
    iters_c4 = 737  # largest recorded n_iter of C4's stacker (explore4 final: 569 train, 737 train+valid)
    load = 120.0    # not measurable without project data: feature build + cache reads, ~1-3 min
    est = {"cv": load + 3 * 25 * iters_c4 * tm["stacker_fit_8038_rows_s_per_iter"] + 25 * tm["stacker_fit_360_rows_s"],
           "final": load + 2 * iters_c4 * tm["stacker_fit_8038_rows_s_per_iter"] + 5,
           "diag": 15 + 3 * 3 * 5 * tm["xgb_domain_fit_s"] + 1.5 * 3 * N_BOOT * tm["auc_bootstrap_s_per_resample"]
                   + 3 * tm["knn_train_loo_s"] + 2 * N_BOOT * tm["logistic3_bootstrap_s_per_fit"]}
    res["timings_s"] = {k: round(v, 4) for k, v in tm.items()}
    res["estimated_minutes"] = {k: round(v / 60, 1) for k, v in est.items()}
    res["estimate_assumptions"] = (f"stacker n_iter {iters_c4} (C4's largest), ~{load / 60:.0f} min data loading for "
                                   "cv/final (not measured: selftest reads no project data)")
    log(f"  timings {res['timings_s']}")
    log(f"  estimated runtime (min): {res['estimated_minutes']} ({res['estimate_assumptions']})")
    path = write_record(records, "selftest", {"status": "ok", **ident, "finished": now(), "results": res,
                                              "versions": versions()})
    log(f"selftest OK -> {path}")
    return res


# ============================================================================= dryrun
def expect_exit(fn, what: str) -> str:
    try:
        fn()
    except SystemExit as e:
        return str(e)
    raise RuntimeError(f"dryrun failed: {what} did not refuse")


def dry_scenario(root: Path, scenario: str, expect_selected: bool, snapshot_before_diag: Path | None = None) -> dict:
    paths = Paths(root / scenario)
    paths.out.mkdir(parents=True)
    src = SyntheticSource(scenario, paths)
    refusals = {"final_before_cv": expect_exit(lambda: stage_final(src, paths), "final before cv"),
                "diag_before_final": expect_exit(lambda: stage_diag(src, paths), "diag before final")}
    sel = stage_cv(src, paths)
    refusals["cv_twice"] = expect_exit(lambda: stage_cv(src, paths), "cv twice")
    check((sel["selected"] is not None) == expect_selected,
          f"{scenario}: the scenario should {'' if expect_selected else 'not '}pass (passed {sel['passed']})")
    refusals["diag_before_final_with_selection"] = expect_exit(lambda: stage_diag(src, paths), "diag before final")
    fin = stage_final(src, paths)
    refusals["final_twice"] = expect_exit(lambda: stage_final(src, paths), "final twice")
    md_final = paths.summary.read_text(encoding="utf-8")
    check("## A: pending" in md_final, "final's summary should mark A as pending")
    if snapshot_before_diag is not None:
        shutil.copytree(paths.out, snapshot_before_diag)  # state after final, for the diag failure tests
    out = stage_diag(src, paths)
    refusals["diag_twice"] = expect_exit(lambda: stage_diag(src, paths), "diag twice")

    back = json.loads(paths.results.read_text(encoding="utf-8"))
    md = paths.summary.read_text(encoding="utf-8")
    lg = paths.log.read_text(encoding="utf-8")
    started = json.loads(paths.final_started.read_text(encoding="utf-8"))
    dstarted = json.loads(paths.diag_started.read_text(encoding="utf-8"))
    ident = identity()
    check(back["B"] == json.loads(to_json(fin["B"])), "B section changed by diag")
    check(set(back["A"]["A1"]) == {f"{a}_vs_{b}" for a, b in PAIRS}, "A1 pairs")
    for r in back["A"]["A1"].values():
        check(any(r["wording_zh"].startswith(w) for w in (A1_WORDING[True][0], A1_WORDING[False][0]))
              and abs(r["primary_difference"] - (r["auc_x_plus_onehot_y"] - r["auc_x_plus_onehot_y_perm"])) < 1e-12
              and r["ci_note"] == A1_CI_NOTE, f"A1 placebo bookkeeping {r}")
    check(set(back["A"]["A2"]) >= {"valid", "test", "reference_train_oof", "analysis_errors_replication"}, "A2 parts")
    check("A_status" not in back and "diag" in back, "diag bookkeeping")
    check(started["script_sha256"] == dstarted["script_sha256"] == back["script_sha256"] == ident["script_sha256"],
          "sha256 in markers / results")
    check(started["prereg_sha256"] == back["prereg_sha256"] == ident["prereg_sha256"], "pre-registration sha256")
    check(started["selection_rederived_match"] and started["c4_test_probabilities_match"]
          and back["B"]["selection_rederived"]["selected"] == sel["selected"], "amendment-2 checks before the marker")
    check(back["B"]["design_notes"]["valid_training_rows_per_cv_fold"] == 360, "design note")
    for h in ("## B: C4 reproduction", "## B: selection", "## B: per-class recall", "## B: test", "## A1", "## A2",
              "Design note:", "x + y_perm", "model-refit variance"):
        check(h in md, f"summary lacks {h}")
    check("started marker written: round5_final.started" in lg and "started marker written: round5_diag.started" in lg,
          "markers not logged")
    check(lg.index("C4 probability check (test, no labels)") < lg.index("started marker written: round5_final.started"),
          "the w=0 test-probability check must precede final's marker")
    ev = src.events
    check([e for e in ev if e[0] == "test_labels"] == [("test_labels", True)], f"test labels read before marker: {ev}")
    check([e for e in ev if e[0] == "heldout_labels"] == [("heldout_labels", True)], f"held-out labels: {ev}")
    check([e for e in ev if e[0] == "per_song"] == [("per_song", True)], f"per-song correctness before marker: {ev}")
    tests = back["B"]["test"]
    if expect_selected:
        check(set(tests) == {"0", sel["selected"]} and "p_value" in back["B"]["mcnemar_vs_C4_train_only"], "test rows")
    else:
        check(set(tests) == {"0"} and "note" in back["B"]["mcnemar_vs_C4_train_only"], "only w=0 when none passes")
    check(not list(paths.out.glob("round5_*.tmp")) and not list(paths.out.glob("*.failed*")), "leftover files")
    a1 = {k: {"auc_x / x+y / x+y_perm": [round(v[c], 3) for c in ("auc_x", "auc_x_plus_onehot_y",
                                                                  "auc_x_plus_onehot_y_perm")],
              "primary_ci95": [round(c, 4) for c in v["primary_difference_ci95"]],
              "primary_ci_contains_0": v["primary_difference_ci95"][0] <= 0 <= v["primary_difference_ci95"][1],
              "verdict": v["wording_en"]} for k, v in back["A"]["A1"].items()}
    a2 = {s: (round(back["A"]["A2"][s]["logistic"]["terms"]["z_rank_t"]["coef"], 3),
              back["A"]["A2"][s]["t_negative_and_ci_excludes_0"]) for s in SPLITS}
    return {"dir": str(paths.out), "passed": sel["passed"], "selected": sel["selected"],
            "cv_mean_accuracy": {k: round(v["mean_accuracy"], 4) for k, v in sel["candidates"].items()},
            "test": {k: v["test_acc"] for k, v in tests.items()}, "mcnemar": back["B"]["mcnemar_vs_C4_train_only"],
            "A1": a1, "A2_t": a2, "refusals": refusals,
            "files": sorted(p.name for p in paths.out.iterdir())}


def dry_failure(root: Path, clean_dir: Path) -> dict:
    """A failure after final's marker must log its traceback, leave no results and block a rerun."""
    paths = Paths(root / "fail_after_marker")
    paths.out.mkdir(parents=True)
    shutil.copyfile(clean_dir / "round5_selection.json", paths.selection)  # same synthetic inputs as "clean"
    src = SyntheticSource("clean", paths, fail_on="test_labels")
    try:
        stage_final(src, paths)
        raise RuntimeError("dryrun failed: the injected failure did not propagate")
    except RuntimeError as e:
        check("injected failure" in str(e), f"unexpected error {e}")
    lg = paths.log.read_text(encoding="utf-8")
    check("FAILED after the started marker; traceback:" in lg and "Traceback" in lg and "injected failure" in lg,
          "traceback not in the log")
    check(paths.final_started.exists() and not paths.results.exists() and not paths.summary.exists(),
          "failure left results behind or no marker")
    msg = expect_exit(lambda: stage_final(src, paths), "final after a failed attempt")
    return {"dir": str(paths.out), "traceback_logged": True, "rerun_refused": msg,
            "files": sorted(p.name for p in paths.out.iterdir())}


@contextlib.contextmanager
def failing_write(predicate):
    """Dryrun only: make write_new (used by write_new / replace_file) raise for the paths `predicate` selects."""
    global write_new
    real = write_new

    def patched(path, text):
        if predicate(Path(path)):
            raise OSError(f"injected write failure: {Path(path).name}")
        return real(path, text)

    write_new = patched
    try:
        yield
    finally:
        write_new = real


def dry_write_failures(root: Path, clean_dir: Path, snapshot: Path) -> dict:
    """Amendment 2: a failed write after a marker dumps the in-memory texts to *.failed.* and re-raises; a stale
    .tmp file blocks final and diag before their markers."""
    out = {}
    # final: the results file is written, the summary write fails -> both texts dumped
    paths = Paths(root / "final_write_fail")
    paths.out.mkdir(parents=True)
    shutil.copyfile(clean_dir / "round5_selection.json", paths.selection)
    src = SyntheticSource("clean", paths)
    with failing_write(lambda p: p.name == paths.summary.name):
        try:
            stage_final(src, paths)
            raise RuntimeError("dryrun failed: the injected write failure did not propagate")
        except OSError as e:
            check("injected write failure" in str(e), f"unexpected error {e}")
    fj, fm = paths.out / "round5_results.failed.json", paths.out / "round5_summary.failed.md"  # first-dump names
    check(fj.exists() and fm.exists() and json.loads(fj.read_text(encoding="utf-8"))["stage"] == "final"
          and "## B: test" in fm.read_text(encoding="utf-8"), "final: in-memory outputs not dumped")
    check(fj.read_text(encoding="utf-8") == paths.results.read_text(encoding="utf-8"), "dump differs from the text")
    lg = paths.log.read_text(encoding="utf-8")
    check("writing the outputs failed" in lg and "FAILED after the started marker" in lg, "final write failure not logged")
    out["final_write_fail"] = {"dir": str(paths.out), "files": sorted(p.name for p in paths.out.iterdir()),
                               "rerun_refused": expect_exit(lambda: stage_final(src, paths), "final rerun")}
    # diag: the results file is replaced, the summary replacement fails -> both texts dumped
    paths = Paths(root / "diag_write_fail")
    shutil.copytree(snapshot, paths.out)
    src = SyntheticSource("clean", paths)
    with failing_write(lambda p: p.name == paths.summary.name + ".tmp"):
        try:
            stage_diag(src, paths)
            raise RuntimeError("dryrun failed: the injected write failure did not propagate")
        except OSError as e:
            check("injected write failure" in str(e), f"unexpected error {e}")
    fj, fm = paths.out / "round5_results.failed.json", paths.out / "round5_summary.failed.md"  # first-dump names
    check(fj.exists() and fm.exists() and "A" in json.loads(fj.read_text(encoding="utf-8"))
          and "## A1" in fm.read_text(encoding="utf-8"), "diag: in-memory outputs not dumped")
    check("writing the outputs failed" in paths.log.read_text(encoding="utf-8"), "diag write failure not logged")
    check(not list(paths.out.glob("round5_*.tmp")), "diag left a temp file")
    out["diag_write_fail"] = {"dir": str(paths.out), "files": sorted(p.name for p in paths.out.iterdir()),
                              "rerun_refused": expect_exit(lambda: stage_diag(src, paths), "diag rerun")}
    # stale temp files block both stages before their markers
    for stage, name in (("final", "round5_results.json.tmp"), ("diag", "round5_summary.md.tmp")):
        paths = Paths(root / f"{stage}_stale_tmp")
        if stage == "final":
            paths.out.mkdir(parents=True)
            shutil.copyfile(clean_dir / "round5_selection.json", paths.selection)
        else:
            shutil.copytree(snapshot, paths.out)
        (paths.out / name).write_text("stale", encoding="utf-8")
        src = SyntheticSource("clean", paths)
        msg = expect_exit(lambda: (stage_final if stage == "final" else stage_diag)(src, paths), f"{stage} stale tmp")
        marker = paths.final_started if stage == "final" else paths.diag_started
        check("stale temp file" in msg and not marker.exists(), f"{stage}: stale tmp not refused before the marker")
        out[f"{stage}_stale_tmp"] = msg
    return out


def stage_dryrun(records: Path, scratch: Path | None) -> dict:
    ident = identity()
    check_record(records, "selftest", ident)
    parent = Path(tempfile.mkdtemp(prefix="round5_dryrun_")) if scratch is None else scratch
    parent.mkdir(parents=True, exist_ok=True)
    root = parent / f"dryrun_{time.strftime('%Y%m%d_%H%M%S')}"
    root.mkdir()  # fresh: never reuses or overwrites an earlier dry run
    log(f"dryrun (synthetic end-to-end cv -> final -> diag) into {root}")
    out = {"shift": dry_scenario(root, "shift", expect_selected=True)}
    log(f"dryrun shift: {out['shift']}")
    snapshot = root / "clean_after_final_snapshot"
    out["clean"] = dry_scenario(root, "clean", expect_selected=False, snapshot_before_diag=snapshot)
    log(f"dryrun clean: {out['clean']}")
    out["fail_after_marker"] = dry_failure(root, root / "clean")
    log(f"dryrun failure path: {out['fail_after_marker']}")
    out["write_failures_and_stale_tmp"] = dry_write_failures(root, root / "clean", snapshot)
    log(f"dryrun write failures / stale tmp: {out['write_failures_and_stale_tmp']}")
    path = write_record(records, "dryrun", {"status": "ok", **ident, "finished": now(), "root": str(root),
                                            "results": out, "versions": versions()})
    log(f"dryrun OK -> {path}")
    return out


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description="Round 5 (docs/preregistration_round5.md)")
    ap.add_argument("command", choices=("selftest", "dryrun", "cv", "final", "diag"))
    ap.add_argument("--records", type=Path, default=None,
                    help="selftest/dryrun: directory of the pass records (default outputs/); cv/final/diag always "
                         "read them from outputs/")
    ap.add_argument("--scratch", type=Path, default=None,
                    help="dryrun: parent directory of the fresh synthetic run directory (default: a new temp dir)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "selftest":
        stage_selftest(args.records or OUT)
    elif args.command == "dryrun":
        stage_dryrun(args.records or OUT, args.scratch)
    else:
        if args.records is not None or args.scratch is not None:
            raise SystemExit("cv / final / diag take no --records / --scratch (real data, outputs/ only)")
        if args.command == "diag":
            raise SystemExit("amendment 3: A is not run from round5.py on real data (the A1 placebo design fails under "
                             "the null on synthetic data); use round5_diag.py (docs/preregistration_round5_diag.md)")
        ident = identity()
        for name in ("selftest", "dryrun"):
            check_record(OUT, name, ident)
        {"cv": stage_cv, "final": stage_final, "diag": stage_diag}[args.command](RealSource(), Paths(OUT))


if __name__ == "__main__":
    main()
