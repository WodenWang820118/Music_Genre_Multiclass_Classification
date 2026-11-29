"""Round 5 diagnostics (A), following docs/preregistration_round5_diag.md literally. Descriptive only: no model is
selected and no prediction of this script is a reported score.

Representation z = train.stack_features of C4's 6 + 1 train-only base models (the same cache assembly as round 5's B,
round5.RealSource.b_inputs). Readout = C4's stacker. Three readouts are scored on held-out rows of a target-internal CV:
  R0     reference readout (fitted once on the reference rows)
  R1     R0's logits + an intercept shift fitted on the fold's target training rows (class prior only)
  R2     readout fitted on the fold's target training rows only, then the same intercept shift
  R2raw  R2 without the intercept shift (target = valid: round 5 B's w = inf)
Per-row score = share of the 5 repeats in which the row is predicted correctly; accuracy = mean of the row scores.
Dmap = acc(R2) - acc(R1) (primary), Dprior = acc(R1) - acc(R0); row-bootstrap 95% CIs of the row-score differences.
"flagged" = the CI of Dmap has a lower end > 0.

A1  target = valid, target = test, reference = all train OOF rows; 20 placebo targets drawn from train (negative control)
A2  targets = 450 rows of each audio k-means cluster of train, reference = train rows outside the cluster
A3  A1 with whole audio clusters of the target held out (StratifiedGroupKFold)
A4  readout fitted on all valid rows -> test, on all test rows -> valid
A5  round 5's original A2 (local-difficulty confound check), run with round5.py's functions

Subcommands
  validate  synthetic only: unit checks, the false-positive gate (N1, N2, N3 <= 5/100 flagged) and the power gate
            (P1 >= 80/100), each on the easy and the hard synthetic setting (amendment 1: all 8 must pass), then the
            whole pipeline end to end on round5.SyntheticSource (incl. JSON / summary assembly and file writing) into
            a fresh scratch directory. Writes outputs/round5_diag_validate.json.
  run       real data, once. Requires the validate record for the current round5_diag.py, round5.py and
            pre-registration, and round 5's selection / results files. Exclusive marker
            outputs/round5_diag_run.started before the test labels and per-song correctness are read.

CPU only (round5 hides CUDA at import). Run from the repo root:
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5_diag.py validate
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B round5_diag.py run
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import round5 as R  # hides CUDA before torch is imported

AE, E, E4, T = R.AE, R.E, R.E4, R.T
log, require, to_json, table, sha256 = R.log, R.require, R.to_json, R.table, R.sha256

SCRIPT = Path(__file__).resolve()
PREREG = R.ROOT / "docs" / "preregistration_round5_diag.md"
OUT = R.OUT
SPLITS = R.SPLITS
READOUTS = ("R0", "R1", "R2", "R2raw")
N_BOOT, SEED = 10_000, 0
N_PLACEBO, N_TARGET, MIN_CLASS = 20, 450, 10
PLACEBO_UNRELIABLE = 3                      # >= 3 of 20 placebo targets flagged -> A1 draws no conclusion
TRAIN_K, CLUSTER_SEED_BASE = 10, 100        # A2
GROUP_K, GROUP_REPEATS, GROUP_SPLITS = 25, 5, 5  # A3
VAL_REPS, VAL_BOOT, VAL_REF, VAL_TGT, VAL_POOL = 100, 2000, 2400, 450, 6000
VAL_MAX_FALSE, VAL_MIN_POWER = 5, 80
NULLS, POWER = ("N1", "N2", "N3"), "P1"
INTERCEPT_GTOL = 1e-6
WORDING = {
    "unreliable": ("placebo 被標示的個數達到門檻，本檢定在真實資料上不可靠；只報告數字、不下結論",
                   "too many placebo targets are flagged: the test is unreliable on the real data; numbers only"),
    True: ("目標的最佳 readout 與 train 的不同，而且不能由類別先驗解釋（只代表在表示 z 上 P(y|z) 不同；"
           "無法區分標籤條件偏移與「共變量偏移＋z 遺失資訊」）",
           "the target's best readout differs from train's beyond the class prior (P(y|z) differs on the "
           "representation z; a label-conditional shift and a covariate shift with a lossy z are not told apart)"),
    False: ("無法支持（不代表不存在）", "not supported (does not mean absent)")}
A3_WORDING = {True: ("目標自己的對應可推廣到同一 split 內未見過的聲音群",
                     "the target's own mapping generalises to unseen audio clusters of the same split"),
              False: ("R2 的優勢可能依賴 split 內的鄰近歌曲",
                      "R2's advantage may depend on neighbouring songs inside the split")}
DISCLOSURE = ("the round-5 diagnostics fit diagnostic readouts on the test labels (A1 target = test, A4); they are not "
              "model scores and are not carried forward (to be added to the disclosure list in docs/report.md).")
T0 = time.time()


class DPaths:
    def __init__(self, out: Path):
        self.out = out
        self.results = out / "round5_diag_results.json"
        self.summary = out / "round5_diag_summary.md"
        self.log = out / "round5_diag_log.txt"
        self.started = out / "round5_diag_run.started"


VALIDATE_RECORD = "round5_diag_validate.json"


def identity() -> dict:
    return {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT), "prereg": R.rel(PREREG),
            "prereg_sha256": sha256(PREREG), "round5_script_sha256": sha256(R.SCRIPT)}


def check(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"validate failed: {msg}")


# ============================================================================= statistics
def intercept_fit(logits: np.ndarray, y: np.ndarray, n_cls: int) -> np.ndarray:
    """Intercept shift b minimising the mean negative log-likelihood of softmax(logits + b) on the given rows
    (unpenalised, L-BFGS from 0). The gradient sums to 0 over the classes, so b stays in the sum-zero subspace."""
    y = np.asarray(y, int)
    require(np.array_equal(np.unique(y), np.arange(n_cls)), "intercept fit: a class is missing from the rows")
    onehot = np.eye(n_cls)[y]
    rows = np.arange(len(y))

    def nll(b):
        z = logits + b
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return float(-(z[rows, y] - lse).mean()), (np.exp(z - lse[:, None]) - onehot).mean(0)

    res = minimize(nll, np.zeros(n_cls), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "gtol": 1e-10, "ftol": 1e-15})
    grad = float(np.abs(nll(res.x)[1]).max())
    require(grad < INTERCEPT_GTOL, f"intercept fit did not converge (max |gradient| {grad:.3g})")
    return res.x


def fit_readout(L: np.ndarray, y: np.ndarray, n_cls: int) -> LogisticRegression:
    """C4's stacker, fitted exactly as round 5 B's w = inf / w = 0 (no sample weights)."""
    require(np.array_equal(np.unique(y), np.arange(n_cls)), "readout: a class is missing from the rows")
    m = R.stacker().fit(L, y)
    require(np.array_equal(m.classes_, np.arange(n_cls)), "readout: class order")
    return m


def cv_predictions(L_ref, y_ref, L_tgt, y_tgt, n_cls: int, reps) -> dict:
    """Held-out predictions (repeats x n_target) of the four readouts; every repeat scores every target row once."""
    n = len(y_tgt)
    m0 = fit_readout(L_ref, y_ref, n_cls)
    lg0, pred0 = m0.decision_function(L_tgt), m0.predict_proba(L_tgt).argmax(1)
    pred = {k: np.full((len(reps), n), -1) for k in READOUTS}
    for r, folds in enumerate(reps):
        for tr, te in folds:
            pred["R0"][r, te] = pred0[te]
            pred["R1"][r, te] = (lg0[te] + intercept_fit(lg0[tr], y_tgt[tr], n_cls)).argmax(1)
            m2 = fit_readout(L_tgt[tr], y_tgt[tr], n_cls)
            lg2 = m2.decision_function(L_tgt)
            pred["R2raw"][r, te] = m2.predict_proba(L_tgt[te]).argmax(1)
            pred["R2"][r, te] = (lg2[te] + intercept_fit(lg2[tr], y_tgt[tr], n_cls)).argmax(1)
    for k in READOUTS:
        require((pred[k] >= 0).all(), f"{k}: a target row got no held-out prediction in some repeat")
    return pred


_BOOT: dict = {}


def boot_idx(n: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    key = (n, n_boot, seed)
    if key not in _BOOT:
        _BOOT.clear()  # one matrix at a time (10,000 x 450 int64 = 36 MB)
        _BOOT[key] = AE.boot_indices(n, n_boot, seed)
    return _BOOT[key]


def summarise(pred: dict, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    y = np.asarray(y, int)
    ok = {k: p == y[None, :] for k, p in pred.items()}
    score = {k: v.mean(0) for k, v in ok.items()}  # per row: share of the repeats predicted correctly
    idx = boot_idx(len(y), n_boot, seed)

    def diff(a: str, b: str) -> dict:
        d = score[a] - score[b]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}

    out = {"n": int(len(y)), "n_repeats": int(len(next(iter(pred.values())))),
           "accuracy": {k: float(v.mean()) for k, v in score.items()},
           "per_repeat_correct": {k: [int(c) for c in v.sum(1)] for k, v in ok.items()},
           "delta_prior_R1_minus_R0": diff("R1", "R0"), "delta_map_R2_minus_R1": diff("R2", "R1"),
           "delta_raw_R2raw_minus_R0": diff("R2raw", "R0"), "n_boot": n_boot, "seed": seed}
    out["flagged"] = bool(out["delta_map_R2_minus_R1"]["ci95"][0] > 0)
    return out


def decompose(L_ref, y_ref, L_tgt, y_tgt, n_cls: int, reps=None, n_boot: int = N_BOOT) -> dict:
    reps = R.valid_cv_splits(np.asarray(y_tgt)) if reps is None else reps
    return summarise(cv_predictions(L_ref, y_ref, L_tgt, y_tgt, n_cls, reps), y_tgt, n_boot)


def draw_target(pool_idx: np.ndarray, y: np.ndarray, n_cls: int, seed: int, n_target: int = N_TARGET) -> dict:
    """n_target rows of pool_idx without replacement (default_rng(seed)); skipped (no redraw) if the pool is too
    small or a genre has fewer than MIN_CLASS rows among the drawn rows."""
    if len(pool_idx) < n_target:
        return {"idx": None, "skipped": f"only {len(pool_idx)} rows (< {n_target})"}
    idx = np.random.default_rng(seed).choice(pool_idx, n_target, replace=False)
    counts = np.bincount(y[idx], minlength=n_cls)
    if counts.min() < MIN_CLASS:
        return {"idx": None, "skipped": f"a genre has {int(counts.min())} rows (< {MIN_CLASS}) among the drawn rows",
                "class_counts": counts.tolist()}
    return {"idx": idx, "skipped": None, "class_counts": counts.tolist()}


def subset_case(L, y, n_cls: int, target_idx: np.ndarray, excluded: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """Target = the given train rows; reference = every train row outside `excluded` (which contains the target)."""
    ref = np.setdiff1d(np.arange(len(y)), excluded)
    require(len(np.intersect1d(ref, target_idx)) == 0, "the target overlaps the reference")
    return {"n_reference": int(len(ref)), **decompose(L[ref], y[ref], L[target_idx], y[target_idx], n_cls,
                                                      n_boot=n_boot)}


def group_ids(X: np.ndarray, k: int = GROUP_K, repeats: int = GROUP_REPEATS) -> list[np.ndarray]:
    """A3 groups: features only (no labels)."""
    return [KMeans(k, n_init=10, random_state=r).fit_predict(X) for r in range(repeats)]


def grouped_splits(groups: list[np.ndarray], y: np.ndarray, n_cls: int):
    """One StratifiedGroupKFold per repeat; returns (reps, None) or (None, reason) if a training fold lacks a genre."""
    reps = []
    for r, g in enumerate(groups):
        folds = list(StratifiedGroupKFold(n_splits=GROUP_SPLITS, shuffle=True, random_state=r)
                     .split(np.zeros(len(y)), y, g))
        held = np.sort(np.concatenate([te for _, te in folds]))
        require(np.array_equal(held, np.arange(len(y))), "grouped folds do not hold out every row once")
        for tr, te in folds:
            require(len(np.intersect1d(g[tr], g[te])) == 0, "a cluster is split between training and held-out rows")
            if len(np.unique(y[tr])) < n_cls:
                return None, f"repeat {r}: a training fold lacks a genre"
        reps.append(folds)
    return reps, None


def a1_verdict(flagged: bool, placebo_flagged: int) -> dict:
    if placebo_flagged >= PLACEBO_UNRELIABLE:
        zh, en = WORDING["unreliable"]
        return {"conclusion": "unreliable", "wording_zh": zh, "wording_en": en}
    zh, en = WORDING[bool(flagged)]
    return {"conclusion": "differs_beyond_prior" if flagged else "not_supported", "wording_zh": zh, "wording_en": en}


def transfer(m: LogisticRegression, L_eval, y_eval, ref_ok: np.ndarray) -> dict:
    pred = m.predict_proba(L_eval).argmax(1)
    ok = pred == y_eval
    return {"n": int(len(y_eval)), "accuracy": float(ok.mean()), "ci95": E.ci95(ok),
            "mcnemar_vs_R0": E4.mcnemar(ref_ok, ok), "pred": pred}


# ============================================================================= pipeline (real data and dry run)
def pipeline(src, dp: DPaths, sel_path: Path, res_path: Path, n_placebo: int = N_PLACEBO, n_boot: int = N_BOOT) -> dict:
    for p in (dp.results, dp.summary, dp.started):
        if p.exists():
            raise SystemExit(f"{p.name} exists: the diagnostics run once; not overwriting")
    for p in (sel_path, res_path):
        if not p.exists():
            raise SystemExit(f"{p} missing: round 5's cv / final come first")
    stale = sorted(p.name for p in dp.out.glob("round5_diag_*.tmp"))
    if stale:
        raise SystemExit(f"stale temp file(s) {stale} in {dp.out}")
    dp.out.mkdir(parents=True, exist_ok=True)
    log.open(dp.log)
    try:
        return _pipeline(src, dp, sel_path, res_path, n_placebo, n_boot)
    finally:
        log.close()


def _pipeline(src, dp, sel_path, res_path, n_placebo, n_boot) -> dict:
    ident = identity()
    log(f"=== round 5 diagnostics on {src.name}, started {R.now()}; script sha256 {ident['script_sha256']}; "
        f"pre-registration sha256 {ident['prereg_sha256']}; round5.py sha256 {ident['round5_script_sha256']}")
    require(T.DEVICE == "cpu", "CUDA must be hidden")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    res_b = json.loads(res_path.read_text(encoding="utf-8"))
    require(sel.get("stage") == "cv" and res_b.get("stage") == "final" and res_b["source"] == src.name
            and sel["source"] == src.name, "round 5's selection / results files do not belong to this source")
    b_inputs_sha = {"selection": sha256(sel_path), "results": sha256(res_path)}

    with R.label_firewall((R.LABEL_FILE["test"],)):
        b = src.b_inputs()
    R.check_b(b)
    with R.label_firewall((R.LABEL_FILE["valid"], R.LABEL_FILE["test"])):
        a = src.a_inputs()
    classes, n_cls = b["classes"], len(b["classes"])
    require(a["classes"] == classes, "class order differs between the B and A inputs")
    require(np.array_equal(a["y_train"], b["y_train"]), "train labels differ between the B and A inputs")
    require(np.array_equal(a["trackID"]["valid"], b["trackID_valid"])
            and np.array_equal(a["trackID"]["test"], b["trackID_test"]), "valid/test rows differ between the inputs")
    require(len(a["X"]["train"]) == len(b["y_train"]), "train rows differ between the inputs")
    y_tr = np.asarray(b["y_train"], int)
    L = {"train": T.stack_features(b["oof"]), "valid": T.stack_features(b["valid"]),
         "test": T.stack_features(b["test"])}
    log(f"  inputs: {len(b['oof'])} base models; z train {L['train'].shape}, valid {L['valid'].shape}, "
        f"test {L['test'].shape}")

    m0 = fit_readout(L["train"], y_tr, n_cls)
    p0 = {s: m0.predict_proba(L[s]) for s in SPLITS}
    c4_check = {s: R.c4_prob_check(p0[s], b["ref"][f"p_{s}"], s) for s in SPLITS}  # no labels needed

    log("label-free preparation: local difficulty d(x), audio clusters")
    X = a["X"]
    dx = {s: R.knn_label_entropy(X["train"], y_tr, n_cls, X[s]) for s in SPLITS}
    dx["train_loo"] = R.knn_label_entropy(X["train"], y_tr, n_cls)
    train_cid = KMeans(TRAIN_K, n_init=10, random_state=0).fit_predict(X["train"])
    groups = {s: group_ids(X[s]) for s in SPLITS}

    started = {"started": R.now(), "stage": "round5_diag run", "source": src.name, **ident,
               "round5_files_sha256": b_inputs_sha, "inputs_sha256": {**b["inputs_sha256"], **a["inputs_sha256"]},
               "c4_probabilities_match": {s: c4_check[s]["match"] for s in SPLITS}}
    R.write_new(dp.started, to_json(started))  # exclusive, before the test labels / per-song correctness
    log(f"started marker written: {dp.started.name}")
    try:
        return _after_marker(src, dp, sel, res_b, b, a, L, p0, c4_check, dx, train_cid, groups, started, n_placebo,
                             n_boot)
    except BaseException:
        log("FAILED after the started marker; traceback:\n" + traceback.format_exc())
        raise


def _after_marker(src, dp, sel, res_b, b, a, L, p0, c4_check, dx, train_cid, groups, started, n_placebo, n_boot):
    classes, n_cls = b["classes"], len(b["classes"])
    log("reading valid/test labels")
    y_held, lab_sha = src.heldout_labels(classes, a["trackID"])
    require(np.array_equal(y_held["valid"], b["y_valid"]), "valid labels differ between the two loaders")
    y = {"train": np.asarray(b["y_train"], int), "valid": np.asarray(y_held["valid"], int),
         "test": np.asarray(y_held["test"], int)}
    r0_ok = {s: p0[s].argmax(1) == y[s] for s in SPLITS}

    # ---- A1: readout decomposition, targets valid and test
    log(f"A1 readout decomposition ({n_boot} bootstrap resamples)")
    a1 = {}
    for s in SPLITS:
        t0 = time.time()
        a1[s] = {"reference": "all train OOF rows", **decompose(L["train"], y["train"], L[s], y[s], n_cls,
                                                                n_boot=n_boot)}
        d = a1[s]
        log(f"  target {s}: acc R0 {d['accuracy']['R0']:.4f}, R1 {d['accuracy']['R1']:.4f}, R2 "
            f"{d['accuracy']['R2']:.4f}, R2raw {d['accuracy']['R2raw']:.4f}; Dprior "
            f"{d['delta_prior_R1_minus_R0']['diff']:+.4f} {ci_pm(d['delta_prior_R1_minus_R0']['ci95'])}; Dmap "
            f"{d['delta_map_R2_minus_R1']['diff']:+.4f} {ci_pm(d['delta_map_R2_minus_R1']['ci95'])}; flagged "
            f"{d['flagged']} ({time.time() - t0:.0f}s)")
    guards = {
        "R0_valid_per_repeat_correct_equals_round5_w0":
            a1["valid"]["per_repeat_correct"]["R0"] == sel["candidates"]["0"]["per_repeat_correct"],
        "R2raw_valid_per_repeat_correct_equals_round5_winf":
            a1["valid"]["per_repeat_correct"]["R2raw"] == sel["candidates"]["inf"]["per_repeat_correct"],
        "R0_test_accuracy_equals_round5_w0":
            abs(float(r0_ok["test"].mean()) - res_b["B"]["test"]["0"]["test_acc_unrounded"]) < 1e-12}
    log(f"  guards vs round 5 B: {guards}")
    require(all(guards.values()), f"A1 does not reproduce round 5 B: {guards}")

    log(f"A1 placebo targets ({n_placebo} draws of {N_TARGET} train rows; reference = the other train rows)")
    placebo = []
    for s_ in range(n_placebo):
        t0 = time.time()
        tgt = draw_target(np.arange(len(y["train"])), y["train"], n_cls, s_)
        row = {"seed": s_, "skipped": tgt["skipped"], "class_counts": tgt.get("class_counts")}
        if tgt["idx"] is not None:
            row |= subset_case(L["train"], y["train"], n_cls, tgt["idx"], tgt["idx"], n_boot)
            log(f"  placebo {s_}: Dprior {row['delta_prior_R1_minus_R0']['diff']:+.4f}, Dmap "
                f"{row['delta_map_R2_minus_R1']['diff']:+.4f} {ci_pm(row['delta_map_R2_minus_R1']['ci95'])}, flagged "
                f"{row['flagged']} ({time.time() - t0:.0f}s)")
        else:
            log(f"  placebo {s_}: skipped ({tgt['skipped']})")
        placebo.append(row)
    done = [p for p in placebo if p["skipped"] is None]
    n_flag = sum(p["flagged"] for p in done)
    dm = np.array([p["delta_map_R2_minus_R1"]["diff"] for p in done])
    placebo_sum = {"n_drawn": n_placebo, "n_computed": len(done), "n_flagged": int(n_flag),
                   "unreliable_threshold": PLACEBO_UNRELIABLE, "unreliable": bool(n_flag >= PLACEBO_UNRELIABLE),
                   "delta_map": ({"mean": float(dm.mean()), "min": float(dm.min()), "max": float(dm.max())}
                                 if len(dm) else None),
                   "delta_prior_mean": (float(np.mean([p["delta_prior_R1_minus_R0"]["diff"] for p in done]))
                                        if done else None)}
    log(f"  placebo: flagged {n_flag}/{len(done)}; Dmap {placebo_sum['delta_map']}")
    for s in SPLITS:
        a1[s] |= a1_verdict(a1[s]["flagged"], n_flag)
        log(f"  A1 {s}: {a1[s]['wording_zh']}")

    # ---- A2: covariate-defined subpopulations of train
    log(f"A2 audio clusters of train (KMeans({TRAIN_K}); reference = train rows outside the cluster)")
    a2_rows = []
    for c in range(TRAIN_K):
        t0 = time.time()
        members = np.flatnonzero(train_cid == c)
        tgt = draw_target(members, y["train"], n_cls, CLUSTER_SEED_BASE + c)
        row = {"cluster": c, "cluster_size": int(len(members)), "skipped": tgt["skipped"],
               "class_counts": tgt.get("class_counts")}
        if tgt["idx"] is not None:
            row |= subset_case(L["train"], y["train"], n_cls, tgt["idx"], members, n_boot)
            log(f"  cluster {c} (n {len(members)}): acc R0 {row['accuracy']['R0']:.4f}; Dprior "
                f"{row['delta_prior_R1_minus_R0']['diff']:+.4f}, Dmap {row['delta_map_R2_minus_R1']['diff']:+.4f} "
                f"{ci_pm(row['delta_map_R2_minus_R1']['ci95'])}, flagged {row['flagged']} ({time.time() - t0:.0f}s)")
        else:
            log(f"  cluster {c} (n {len(members)}): skipped ({tgt['skipped']})")
        a2_rows.append(row)
    a2_done = [r for r in a2_rows if r["skipped"] is None]
    a2_max = max((r["delta_map_R2_minus_R1"]["diff"] for r in a2_done), default=None)
    a2 = {"clusters": a2_rows, "n_computed": len(a2_done), "n_flagged": int(sum(r["flagged"] for r in a2_done)),
          "max_delta_map": a2_max,
          "target_delta_map_larger_than_every_cluster":
              {s: (None if a2_max is None else bool(a1[s]["delta_map_R2_minus_R1"]["diff"] > a2_max))
               for s in SPLITS},
          "limitation": "the base models saw songs of the same cluster in training, so this simulates a shift at the "
                        "readout level only: milder than a genuinely new domain"}

    # ---- A3: whole audio clusters of the target held out
    log(f"A3 grouped CV inside the target (KMeans({GROUP_K}) audio clusters held out whole, {GROUP_REPEATS} repeats)")
    a3 = {}
    for s in SPLITS:
        t0 = time.time()
        reps, why = grouped_splits(groups[s], y[s], n_cls)
        if reps is None:
            a3[s] = {"computable": False, "reason": why}
            log(f"  {s}: not computable ({why})")
            continue
        d = decompose(L["train"], y["train"], L[s], y[s], n_cls, reps=reps, n_boot=n_boot)
        zh, en = A3_WORDING[d["flagged"]]
        a3[s] = {"computable": True, **d, "wording_zh": zh, "wording_en": en,
                 "heldout_fold_sizes": [[int(len(te)) for _, te in folds] for folds in reps]}
        log(f"  {s}: acc R0 {d['accuracy']['R0']:.4f}, R1 {d['accuracy']['R1']:.4f}, R2 {d['accuracy']['R2']:.4f}; "
            f"Dmap {d['delta_map_R2_minus_R1']['diff']:+.4f} {ci_pm(d['delta_map_R2_minus_R1']['ci95'])} -> {zh} "
            f"({time.time() - t0:.0f}s)")
    a3["limitation"] = "the data has no artist column: audio clusters are only a proxy for neighbour dependence"

    # ---- A4: transfer between the splits
    log("A4 transfer between the splits")
    m_valid = fit_readout(L["valid"], y["valid"], n_cls)
    m_test = fit_readout(L["test"], y["test"], n_cls)
    v2t = transfer(m_valid, L["test"], y["test"], r0_ok["test"])
    t2v = transfer(m_test, L["valid"], y["valid"], r0_ok["valid"])
    ref_pred = res_b["B"]["per_song_test"].get("pred_winf")
    if ref_pred is None:
        a4_guard = {"checked": False, "note": "round 5 did not select w = inf: no stored predictions to compare"}
    else:
        a4_guard = {"checked": True, "valid_to_test_identical_to_round5_pred_winf":
                    bool(np.array_equal(v2t["pred"], np.asarray(ref_pred, int)))}
        require(a4_guard["valid_to_test_identical_to_round5_pred_winf"],
                "the valid-fitted readout does not reproduce round 5's w = inf test predictions")
    oof_ok = np.asarray(a["p_c4_oof_train"]).argmax(1) == y["train"]
    a4 = {"guard": a4_guard,
          "valid_to_test": {k: v for k, v in v2t.items() if k != "pred"},
          "test_to_valid": {k: v for k, v in t2v.items() if k != "pred"},
          "matrix": {"train": {"train": float(oof_ok.mean()), "valid": float(r0_ok["valid"].mean()),
                               "test": float(r0_ok["test"].mean())},
                     "valid": {"train": None, "valid": a1["valid"]["accuracy"]["R2raw"], "test": v2t["accuracy"]},
                     "test": {"train": None, "valid": t2v["accuracy"], "test": a1["test"]["accuracy"]["R2raw"]}},
          "matrix_note": "rows = fitted on, columns = evaluated on; train -> train is C4's nested-CV OOF accuracy, "
                         "valid -> valid and test -> test are the target-internal CV of R2raw (A1); the other cells "
                         "are single fits scored on the whole evaluation split"}
    log(f"  valid -> test {v2t['accuracy']:.4f} {v2t['ci95']}, McNemar vs R0 {v2t['mcnemar_vs_R0']}; "
        f"test -> valid {t2v['accuracy']:.4f} {t2v['ci95']}, McNemar vs R0 {t2v['mcnemar_vs_R0']}; guard {a4_guard}")

    # ---- A5: local-difficulty confound check (round 5's original A2, round5.py's functions)
    log("A5 confound check: reading the per-song t, c and C4 correctness (outputs/analysis_errors.json)")
    ps = src.per_song(a)
    repl = R.replicate_analysis_errors(ps)
    for s in SPLITS:
        require(np.array_equal(ps["correct"][s], (a["p_c4"][s].argmax(1) == y[s]).astype(int)),
                f"{s}: per-song C4 correctness differs from the npz probabilities and the labels")
        require(np.allclose(ps["c"][s], a["p_c4"][s].max(1), rtol=0, atol=1e-12), f"{s}: per-song confidence differs")
    a5 = {}
    for s in SPLITS:
        t0 = time.time()
        lg = R.logistic_rank({"t": ps["t"][s], "c": ps["c"][s], "d": dx[s]}, ps["correct"][s], n_boot=n_boot)
        a5[s] = {"d_summary": AE.quantiles(dx[s]), "logistic": lg, **R.a2_verdict(lg["terms"]["z_rank_t"]),
                 "spearman_t_d": float(spearmanr(ps["t"][s], dx[s]).statistic),
                 "spearman_c_d": float(spearmanr(ps["c"][s], dx[s]).statistic)}
        tt = lg["terms"]["z_rank_t"]
        log(f"  {s}: z(rank t) {tt['coef']:+.4f} CI95 [{tt['ci95'][0]:+.4f}, {tt['ci95'][1]:+.4f}]; z(rank d) "
            f"{lg['terms']['z_rank_d']['coef']:+.4f} -> {a5[s]['wording_zh']} ({time.time() - t0:.0f}s)")
    a5["reference_train_oof"] = {"d_summary": AE.quantiles(dx["train_loo"]),
                                 "C4_train_oof_accuracy": float(oof_ok.mean()),
                                 "logistic": R.logistic_rank({"d": dx["train_loo"]}, oof_ok.astype(int), n_boot=0)}
    a5["analysis_errors_replication"] = repl
    a5["any_fit_hit_iter_cap"] = any(a5[s]["logistic"]["point_fit_hit_iter_cap"]
                                     or a5[s]["logistic"]["bootstrap_fits_hit_iter_cap"] > 0 for s in SPLITS)

    res = {"round": "5-diag", "source": src.name, "preregistration": started["prereg"],
           "prereg_sha256": started["prereg_sha256"], "script": started["script"],
           "script_sha256": started["script_sha256"], "round5_script_sha256": started["round5_script_sha256"],
           "started_marker": started, "finished": R.now(), "disclosure": DISCLOSURE,
           "heldout_labels_sha256": lab_sha, "classes": classes,
           "config": {"readout": "LogisticRegression(C=0.05, class_weight='balanced', max_iter=5000) on "
                                 "train.stack_features of C4's train-only base models",
                      "target_cv": f"RepeatedStratifiedKFold({R.CV_SPLITS}, {R.CV_REPEATS}, "
                                   f"random_state={R.CV_SEED}) by genre",
                      "bootstrap": f"{n_boot} row resamples (default_rng({SEED})) of the per-row score differences; "
                                   "models not refitted",
                      "flag": "CI of Dmap = acc(R2) - acc(R1) has a lower end > 0",
                      "n_placebo": n_placebo, "n_target": N_TARGET, "min_class_rows": MIN_CLASS,
                      "train_clusters": f"KMeans({TRAIN_K}, n_init=10, random_state=0) on X_train (151 columns)",
                      "grouped_cv": f"KMeans({GROUP_K}, n_init=10, random_state=r) on the split's own X, "
                                    f"StratifiedGroupKFold({GROUP_SPLITS}, shuffle=True, random_state=r), "
                                    f"r = 0..{GROUP_REPEATS - 1}"},
           "c4_reproduction": c4_check, "guards_vs_round5_B": guards,
           "A1": {**{s: a1[s] for s in SPLITS}, "placebo": placebo_sum, "placebo_targets": placebo},
           "A2": a2, "A3": a3, "A4": a4, "A5": a5, "versions": R.versions(),
           "seconds": round(time.time() - T0, 1)}
    js, md = to_json(res), render_summary(res) + "\n"  # both complete in memory before either file is created

    def writer():
        for p in (dp.results, dp.summary):
            require(not p.exists(), f"{p.name} appeared during the run")
        R.write_new(dp.results, js)
        log(f"saved {dp.results}")
        R.write_new(dp.summary, md)
        log(f"saved {dp.summary}")

    R.write_protected([(dp.results, js), (dp.summary, md)], writer)
    return res


# ============================================================================= summary (tables only)
def ci_pm(ci) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def dci(d: dict) -> str:
    return f"{d['diff']:+.4f} {ci_pm(d['ci95'])}"


def render_summary(res: dict) -> str:
    a1, a2, a3, a4, a5 = (res[k] for k in ("A1", "A2", "A3", "A4", "A5"))
    out = ["# Round 5 diagnostics (A): why the valid-fitted readout does not transfer", "",
           f"Pre-registration `{res['preregistration']}` (sha256 `{res['prereg_sha256'][:16]}…`); script "
           f"`{res['script']}` (sha256 `{res['script_sha256'][:16]}…`); data: {res['source']}. Finished "
           f"{res['finished']}. Full numbers: `outputs/round5_diag_results.json`.", "",
           f"Disclosure: {res['disclosure']}", "",
           "Readouts scored on held-out rows of a target-internal CV: R0 = reference readout; R1 = R0 + intercept "
           "shift fitted on the target training rows (class prior only); R2 = readout fitted on the target training "
           "rows + the same intercept shift; R2raw = R2 without the shift. Δprior = acc(R1) − acc(R0); Δmap = "
           "acc(R2) − acc(R1); row-bootstrap 95% CIs (models not refitted). Flagged = the CI of Δmap is above 0.", ""]

    out += ["## A1 readout decomposition (reference = all train OOF rows)", ""]
    out += table(["target", "n", "acc R0", "acc R1", "acc R2", "acc R2raw", "Δprior [95% CI]", "Δmap [95% CI]",
                  "flagged", "conclusion"],
                 [[s, a1[s]["n"], f4(a1[s]["accuracy"]["R0"]), f4(a1[s]["accuracy"]["R1"]),
                   f4(a1[s]["accuracy"]["R2"]), f4(a1[s]["accuracy"]["R2raw"]),
                   dci(a1[s]["delta_prior_R1_minus_R0"]), dci(a1[s]["delta_map_R2_minus_R1"]),
                   "yes" if a1[s]["flagged"] else "no", a1[s]["wording_zh"]] for s in SPLITS])
    pl = a1["placebo"]
    dmp = pl["delta_map"]
    out += [f"Placebo targets ({N_TARGET} random train rows each, reference = the other train rows): "
            f"{pl['n_computed']} of {pl['n_drawn']} computed, **{pl['n_flagged']} flagged** (unreliable from "
            f"{pl['unreliable_threshold']}); Δmap mean {f4(dmp['mean']) if dmp else 'n/a'}, range "
            f"[{f4(dmp['min']) if dmp else 'n/a'}, {f4(dmp['max']) if dmp else 'n/a'}]; Δprior mean "
            f"{f4(pl['delta_prior_mean'])}.", "",
            "Guards vs round 5 B: " + "; ".join(f"{k}: {'yes' if v else 'NO'}"
                                                for k, v in res["guards_vs_round5_B"].items()) + ".", ""]

    out += ["## A2 audio clusters of train as targets (reference = train rows outside the cluster)", ""]
    rows = []
    for r in a2["clusters"]:
        if r["skipped"] is None:
            rows.append([r["cluster"], r["cluster_size"], f4(r["accuracy"]["R0"]), f4(r["accuracy"]["R1"]),
                         f4(r["accuracy"]["R2"]), dci(r["delta_prior_R1_minus_R0"]),
                         dci(r["delta_map_R2_minus_R1"]), "yes" if r["flagged"] else "no"])
        else:
            rows.append([r["cluster"], r["cluster_size"], "—", "—", "—", "—", "—", f"skipped: {r['skipped']}"])
    out += table(["cluster", "size", "acc R0", "acc R1", "acc R2", "Δprior [95% CI]", "Δmap [95% CI]", "flagged"],
                 rows)
    larger = a2["target_delta_map_larger_than_every_cluster"]
    out += [f"Computed {a2['n_computed']} of {TRAIN_K} clusters, {a2['n_flagged']} flagged; largest Δmap "
            f"{f4(a2['max_delta_map'])}. Δmap of the real targets larger than every cluster's: "
            + ", ".join(f"{s} {'n/a' if larger[s] is None else ('yes' if larger[s] else 'no')}" for s in SPLITS)
            + f". Limitation: {a2['limitation']}.", ""]

    out += ["## A3 target-internal CV with whole audio clusters held out", ""]
    rows = []
    for s in SPLITS:
        d = a3[s]
        if d["computable"]:
            rows.append([s, f4(d["accuracy"]["R0"]), f4(d["accuracy"]["R1"]), f4(d["accuracy"]["R2"]),
                         dci(d["delta_map_R2_minus_R1"]), "yes" if d["flagged"] else "no", d["wording_zh"]])
        else:
            rows.append([s, "—", "—", "—", "—", "—", f"not computable: {d['reason']}"])
    out += table(["target", "acc R0", "acc R1", "acc R2", "Δmap [95% CI]", "flagged", "interpretation"], rows)
    out += [f"Limitation: {a3['limitation']}.", ""]

    out += ["## A4 transfer between the splits (rows = fitted on, columns = evaluated on; accuracy)", ""]
    mx = a4["matrix"]
    out += table(["fitted on", "train", "valid", "test"],
                 [[k, f4(mx[k]["train"]), f4(mx[k]["valid"]), f4(mx[k]["test"])] for k in ("train", "valid", "test")])
    out += [f"Note: {a4['matrix_note']}.", ""]
    for name, key in (("valid → test", "valid_to_test"), ("test → valid", "test_to_valid")):
        d = a4[key]
        mc = d["mcnemar_vs_R0"]
        out += [f"{name}: accuracy {f4(d['accuracy'])}, 95% CI [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]; McNemar vs "
                f"R0 (C4): C4-only correct {mc['ref_only_correct']}, readout-only correct {mc['new_only_correct']}, "
                f"exact p = {mc['p_value']:.4f}."]
    out += ["", f"Guard: {a4['guard']}.", ""]

    out += ["## A5 confound check: correct ~ z(rank t) + z(rank c) + z(rank d) (bootstrap 95% CI)", ""]
    rows = []
    for s in SPLITS:
        for term, v in a5[s]["logistic"]["terms"].items():
            rows.append([s, term, f4(v["coef"]), f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"])
    out += table(["split", "term", "coef", "95% CI"], rows)
    out += table(["split", "t coefficient negative with CI excluding 0", "interpretation", "Spearman(t, d)",
                  "Spearman(c, d)"],
                 [[s, "yes" if a5[s]["t_negative_and_ci_excludes_0"] else "no", a5[s]["wording_zh"],
                   f"{a5[s]['spearman_t_d']:+.4f}", f"{a5[s]['spearman_c_d']:+.4f}"] for s in SPLITS])
    ref = a5["reference_train_oof"]
    rp = a5["analysis_errors_replication"]
    out += [f"Reference, train OOF (n = {ref['logistic']['n']}, C4 OOF accuracy {f4(ref['C4_train_oof_accuracy'])}): "
            f"correct ~ z(rank d): coef {f4(ref['logistic']['terms']['z_rank_d']['coef'])} (point estimate). "
            f"analysis_errors' logistic recomputed from its per-song values: max |diff| valid "
            f"{rp['valid']['max_abs_diff']:.1e}, test {rp['test']['max_abs_diff']:.1e}. lbfgs iteration cap hit: "
            f"{'yes' if a5['any_fit_hit_iter_cap'] else 'no'}.", ""]
    return "\n".join(out)


# ============================================================================= validate (synthetic only)
def syn_probs(rng, y: np.ndarray, hit: np.ndarray, hard: bool = False, K: int = 8, M: int = 7) -> list[np.ndarray]:
    """Synthetic base-model outputs. easy (as registered; round5.synthetic_stack): softmax(s * onehot(y) + 1.2 *
    noise), s = 2.0 / 1.6. hard (amendment 1): softmax(s * onehot(y) + 1.2 * noise shared by the 7 models + 0.6 *
    individual noise), s = 2.4 / 2.0, which puts the reference readout near 0.70 accuracy."""
    s_hi, s_lo, indiv = (2.4, 2.0, 0.6) if hard else (2.0, 1.6, 1.2)
    common = 1.2 * rng.normal(size=(len(y), K)) if hard else 0.0
    return [R.softmax((s_hi if m < 4 else s_lo) * np.eye(K)[np.where(hit, R.SYN_PERM[y], y) if m < 4 else y]
                      + common + indiv * rng.normal(size=(len(y), K))) for m in range(M)]


def syn_case(rng, scenario: str, hard: bool = False, K: int = 8):
    """Reference and target rows of one synthetic replicate; redraws the target until every class has >= MIN_CLASS."""
    y_ref = rng.choice(K, VAL_REF, p=R.SYN_PRIOR)
    L_ref = T.stack_features(syn_probs(rng, y_ref, np.zeros(VAL_REF, bool), hard))
    redraws = 0
    while True:
        if scenario == "N1":    # same distribution
            y_t = rng.choice(K, VAL_TGT, p=R.SYN_PRIOR)
            L_t = T.stack_features(syn_probs(rng, y_t, np.zeros(VAL_TGT, bool), hard))
        elif scenario == "N2":  # class-prior shift only
            y_t = rng.permutation(np.arange(VAL_TGT) % K)
            L_t = T.stack_features(syn_probs(rng, y_t, np.zeros(VAL_TGT, bool), hard))
        elif scenario == "N3":  # selection on z only: harder songs are more likely to be drawn
            y_p = rng.choice(K, VAL_POOL, p=R.SYN_PRIOR)
            probs = syn_probs(rng, y_p, np.zeros(VAL_POOL, bool), hard)
            mean_p = np.mean(probs, 0)
            u = -(mean_p * np.log(np.clip(mean_p, 1e-12, 1))).sum(1) / np.log(K)
            w = np.exp(2 * u)
            pick = rng.choice(VAL_POOL, VAL_TGT, replace=False, p=w / w.sum())
            y_t, L_t = y_p[pick], T.stack_features([p[pick] for p in probs])
        elif scenario == "P1":  # mapping shift: models 0-3 mistake classes 0-3 with probability 0.7
            y_t = rng.permutation(np.arange(VAL_TGT) % K)
            L_t = T.stack_features(syn_probs(rng, y_t, (y_t < 4) & (rng.random(VAL_TGT) < 0.7), hard))
        else:
            raise ValueError(scenario)
        if np.bincount(y_t, minlength=K).min() >= MIN_CLASS:
            return L_ref, y_ref, L_t, y_t, redraws
        redraws += 1


def gate(scenario: str, hard: bool, base_seed: int) -> dict:
    t0 = time.time()
    flags, dmap, dprior, acc0, redraws = [], [], [], [], 0
    for i in range(VAL_REPS):
        rng = np.random.default_rng(base_seed + i)
        L_ref, y_ref, L_t, y_t, rd = syn_case(rng, scenario, hard)
        d = decompose(L_ref, y_ref, L_t, y_t, 8, n_boot=VAL_BOOT)
        flags.append(d["flagged"])
        dmap.append(d["delta_map_R2_minus_R1"]["diff"])
        dprior.append(d["delta_prior_R1_minus_R0"]["diff"])
        acc0.append(d["accuracy"]["R0"])
        redraws += rd
    n_flag = int(sum(flags))
    ok = n_flag <= VAL_MAX_FALSE if scenario in NULLS else n_flag >= VAL_MIN_POWER
    out = {"scenario": scenario, "setting": "hard" if hard else "easy", "replicates": VAL_REPS, "n_flagged": n_flag,
           "requirement": f"<= {VAL_MAX_FALSE}" if scenario in NULLS else f">= {VAL_MIN_POWER}", "passes": bool(ok),
           "accuracy_R0_mean": float(np.mean(acc0)),
           "delta_map_mean": float(np.mean(dmap)), "delta_map_min": float(np.min(dmap)),
           "delta_map_max": float(np.max(dmap)), "delta_prior_mean": float(np.mean(dprior)),
           "target_redraws": int(redraws), "base_seed": base_seed, "seconds": round(time.time() - t0, 1)}
    log(f"  gate {scenario} ({out['setting']}, acc R0 {out['accuracy_R0_mean']:.3f}): flagged {n_flag}/{VAL_REPS} "
        f"(required {out['requirement']}) -> "
        f"{'pass' if ok else 'FAIL'}; Dmap mean {out['delta_map_mean']:+.4f} [{out['delta_map_min']:+.4f}, "
        f"{out['delta_map_max']:+.4f}], Dprior mean {out['delta_prior_mean']:+.4f} ({out['seconds']:.0f}s)")
    return out


def unit_checks() -> dict:
    rng = np.random.default_rng(321)
    K = 8
    res = {}
    log("validate: intercept fit")
    lg = rng.normal(size=(600, K))
    b_true = np.r_[1.0, -0.5, 0.3, 0, 0, 0.8, -1.2, 0.6]
    y = np.array([rng.choice(K, p=p) for p in R.softmax(lg + b_true)])
    b = intercept_fit(lg, y, K)
    check(abs(b.sum()) < 1e-6, f"intercept shift should stay sum-zero: {b.sum()}")
    # the optimum by another route: predicted class shares equal the observed ones (the score equations)
    p_hat = R.softmax(lg + b).mean(0)
    check(np.abs(p_hat - np.bincount(y, minlength=K) / len(y)).max() < 1e-5, "intercept fit: score equations")
    check(np.corrcoef(b, b_true - b_true.mean())[0, 1] > 0.9, f"intercept fit far from the truth: {b}")
    try:
        intercept_fit(lg, np.where(y == 3, 2, y), K)
        raise RuntimeError("validate failed: a missing class must be refused")
    except RuntimeError as e:
        check("class is missing" in str(e), f"unexpected error {e}")
    # a pure prior shift is undone by the intercept shift alone
    y_ref = rng.choice(K, 3000, p=R.SYN_PRIOR)
    L_ref = T.stack_features(syn_probs(rng, y_ref, np.zeros(3000, bool)))
    y_t = rng.permutation(np.arange(480) % K)
    L_t = T.stack_features(syn_probs(rng, y_t, np.zeros(480, bool)))
    log("validate: readouts, row scores, bootstrap")
    reps = R.valid_cv_splits(y_t)
    pred = cv_predictions(L_ref, y_ref, L_t, y_t, K, reps)
    m0 = R.stacker().fit(L_ref, y_ref)
    check(all(np.array_equal(pred["R0"][r], m0.predict(L_t)) for r in range(len(reps))), "R0 is fold-independent")
    winf = R.valid_internal_cv(L_ref, y_ref, L_t, y_t, K, keys=("0", "inf"))
    s = summarise(pred, y_t, n_boot=500)
    check(s["per_repeat_correct"]["R2raw"] == winf["inf"]["correct"], "R2raw differs from round 5's w = inf")
    check(s["per_repeat_correct"]["R0"] == winf["0"]["correct"], "R0 differs from round 5's w = 0")
    check(abs(s["accuracy"]["R2"] - (pred["R2"] == y_t[None]).mean()) < 1e-12, "accuracy = mean of the row scores")
    d = (pred["R2"] == y_t[None]).mean(0) - (pred["R1"] == y_t[None]).mean(0)
    idx = np.random.default_rng(SEED).integers(0, len(y_t), (500, len(y_t)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    check(np.allclose(s["delta_map_R2_minus_R1"]["ci95"], [lo, hi]), "bootstrap CI of the row-score differences")
    check(s["flagged"] == (lo > 0), "flag rule")
    res["prior_shift_example"] = {k: s[k] for k in ("accuracy", "delta_prior_R1_minus_R0", "delta_map_R2_minus_R1")}

    log("validate: targets, clusters, grouped folds, verdicts")
    yy = np.r_[np.repeat(np.arange(K), 100), np.zeros(300, int)]
    t1 = draw_target(np.arange(800), yy, K, 5)
    check(t1["skipped"] is None and len(np.unique(t1["idx"])) == N_TARGET and t1["idx"].max() < 800, "draw_target")
    check(np.array_equal(t1["idx"], np.random.default_rng(5).choice(np.arange(800), N_TARGET, replace=False)),
          "draw_target seed")
    check("only 300 rows" in draw_target(np.arange(300), yy, K, 0)["skipped"], "small pool must be skipped")
    check("a genre has 0 rows" in draw_target(np.flatnonzero(yy < 6), yy, K, 0)["skipped"],
          "a target without every genre must be skipped")
    sub = subset_case(L_ref, y_ref, K, np.arange(450), np.arange(900), n_boot=200)
    check(sub["n_reference"] == 2100, "the reference must exclude the whole cluster")
    try:
        subset_case(L_ref, y_ref, K, np.arange(450), np.arange(100), n_boot=200)
        raise RuntimeError("validate failed: a target overlapping the reference must be refused")
    except RuntimeError as e:
        check("overlaps" in str(e), f"unexpected error {e}")
    Xg = rng.normal(size=(480, 6))
    g = group_ids(Xg, k=12, repeats=2)
    check(len(g) == 2 and len(np.unique(g[0])) == 12 and not np.array_equal(g[0], g[1]), "group ids")
    reps_g, why = grouped_splits(g, y_t, K)
    check(reps_g is not None and why is None and len(reps_g) == 2 and len(reps_g[0]) == GROUP_SPLITS, "grouped folds")
    dg = decompose(L_ref, y_ref, L_t, y_t, K, reps=reps_g, n_boot=200)
    check(dg["n_repeats"] == 2 and set(dg["accuracy"]) == set(READOUTS), "grouped decomposition")
    lone = [np.where(y_t == 0, 0, 1 + np.arange(len(y_t)) % 9)]  # genre 0 is exactly one of the 10 groups
    check(grouped_splits(lone, y_t, K)[0] is None, "a training fold without a genre must be reported")
    check(a1_verdict(True, 0)["conclusion"] == "differs_beyond_prior"
          and a1_verdict(False, 2)["conclusion"] == "not_supported"
          and a1_verdict(True, 3)["conclusion"] == "unreliable", "A1 verdict")
    mm = R.stacker().fit(L_ref, y_ref)
    tr_ = transfer(mm, L_t, y_t, mm.predict(L_t) == y_t)
    check(tr_["mcnemar_vs_R0"]["ref_only_correct"] == 0 and tr_["mcnemar_vs_R0"]["new_only_correct"] == 0
          and abs(tr_["accuracy"] - s["accuracy"]["R0"]) < 1e-12, "transfer of the reference readout to itself")
    return res


def dry_run(scratch: Path | None) -> dict:
    """The whole real-data pipeline on round5.SyntheticSource, incl. round 5's own cv / final for the guard files."""
    parent = Path(tempfile.mkdtemp(prefix="round5_diag_dry_")) if scratch is None else scratch
    parent.mkdir(parents=True, exist_ok=True)
    root = parent / f"diag_dry_{time.strftime('%Y%m%d_%H%M%S')}"
    root.mkdir()
    log(f"validate: end-to-end dry run into {root}")
    p5 = R.Paths(root)
    src = R.SyntheticSource("shift", p5, sizes=(2400, 450, 428))
    sel = R.stage_cv(src, p5)
    check(sel["selected"] == "inf", f"the synthetic shift scenario should select w = inf (got {sel['selected']})")
    R.stage_final(src, p5)
    dp = DPaths(root)
    res = pipeline(src, dp, p5.selection, p5.results, n_placebo=3, n_boot=400)
    back = json.loads(dp.results.read_text(encoding="utf-8"))
    md = dp.summary.read_text(encoding="utf-8")
    lg = dp.log.read_text(encoding="utf-8")
    check(back["A1"]["valid"]["flagged"] and back["A1"]["test"]["flagged"],
          "the synthetic mapping shift should be flagged for both targets")
    check(back["A1"]["placebo"]["n_computed"] == 3 and all(back["guards_vs_round5_B"].values()), "placebo / guards")
    check(back["A4"]["guard"]["checked"] and back["A4"]["guard"]["valid_to_test_identical_to_round5_pred_winf"],
          "A4 guard")
    check(len(back["A2"]["clusters"]) == TRAIN_K and all(k in back["A3"] for k in SPLITS), "A2 / A3 present")
    check(set(back["A5"]) >= {"valid", "test", "reference_train_oof", "analysis_errors_replication"}, "A5 parts")
    for h in ("## A1", "## A2", "## A3", "## A4", "## A5", "Placebo targets", "Guards vs round 5 B"):
        check(h in md, f"summary lacks {h}")
    check(lg.index("started marker written") < lg.index("reading valid/test labels"), "labels read before the marker")
    ev = [e for e in src.events if e[0] in ("heldout_labels", "per_song")]
    check(len(ev) == 2, f"held-out labels / per-song correctness read {len(ev)} times: {ev}")
    try:
        pipeline(src, dp, p5.selection, p5.results, n_placebo=3, n_boot=400)
        raise RuntimeError("validate failed: a second run must be refused")
    except SystemExit:
        pass
    check(not list(root.glob("*.tmp")) and not list(root.glob("*.failed*")), "leftover files")
    return {"dir": str(root), "files": sorted(p.name for p in root.iterdir()),
            "A1": {s: {"accuracy": res["A1"][s]["accuracy"], "delta_map": res["A1"][s]["delta_map_R2_minus_R1"],
                       "flagged": res["A1"][s]["flagged"]} for s in SPLITS},
            "placebo": res["A1"]["placebo"],
            "A2_skipped": [r["skipped"] for r in res["A2"]["clusters"]],
            "A3": {s: res["A3"][s].get("computable") for s in SPLITS},
            "A4_matrix": res["A4"]["matrix"]}


def stage_validate(records: Path, scratch: Path | None) -> dict:
    ident = identity()
    log(f"validate (synthetic, reads no project data); script sha256 {ident['script_sha256']}; pre-registration "
        f"sha256 {ident['prereg_sha256']}")
    check(T.DEVICE == "cpu" and E.DEV == "cpu", "CUDA must be hidden")
    res = {"unit": unit_checks()}
    log(f"validate: gates ({VAL_REPS} replicates per scenario, {VAL_BOOT} bootstrap resamples)")
    res["gates"] = {f"{sc}_{'hard' if hard else 'easy'}": gate(sc, hard, 10_000 * (i + 1) + 100_000 * hard)
                    for hard in (False, True) for i, sc in enumerate((*NULLS, POWER))}
    res["gates_pass"] = all(g["passes"] for g in res["gates"].values())
    if res["gates_pass"]:
        res["dry_run"] = dry_run(scratch)
    status = "ok" if res["gates_pass"] else "failed"
    records.mkdir(parents=True, exist_ok=True)
    path = records / VALIDATE_RECORD
    R.replace_file(path, to_json({"status": status, **ident, "finished": R.now(), "results": res,
                                  "versions": R.versions()}))
    log(f"validate {status.upper()} -> {path}")
    if not res["gates_pass"]:
        raise SystemExit("validate: a gate failed; the diagnostics must not run on real data (redesign by amendment)")
    return res


def check_validate_record(ident: dict) -> None:
    path = OUT / VALIDATE_RECORD
    if not path.exists():
        raise SystemExit(f"{path} missing: run `round5_diag.py validate` first")
    rec = json.loads(path.read_text(encoding="utf-8"))
    problems = [] if rec.get("status") == "ok" else [f"status is {rec.get('status')!r}"]
    problems += [f"{k} differs" for k in ("script_sha256", "prereg_sha256", "round5_script_sha256")
                 if rec.get(k) != ident[k]]
    if problems:
        raise SystemExit(f"{path.name} does not cover the current files; rerun `validate`: {problems}")


def main():
    ap = argparse.ArgumentParser(description="Round 5 diagnostics (docs/preregistration_round5_diag.md)")
    ap.add_argument("command", choices=("validate", "run"))
    ap.add_argument("--records", type=Path, default=None, help="validate: directory of the record (default outputs/)")
    ap.add_argument("--scratch", type=Path, default=None, help="validate: parent of the fresh dry-run directory")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "validate":
        stage_validate(args.records or OUT, args.scratch)
    else:
        if args.records is not None or args.scratch is not None:
            raise SystemExit("run takes no --records / --scratch (real data, outputs/ only)")
        check_validate_record(identity())
        p5 = R.Paths(OUT)
        pipeline(R.RealSource(), DPaths(OUT), p5.selection, p5.results)


if __name__ == "__main__":
    main()
