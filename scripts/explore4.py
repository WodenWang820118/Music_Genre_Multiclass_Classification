"""Round 4 (cluster experts / mixture of experts), following docs/preregistration_round4.md to the letter
(including amendments 1 and 2).

Candidates, each compared with the control C3 (round-3 selection; S* until round 3 is decided):
  M1-k1  xgb_stack re-trained by the local-expert code with k=1 on CPU (control for M1, never selected)
  M2-k1  C3 + xgb_local_k1 (control for M2, never selected; amendment 1)
  M1     xgb_stack replaced by xgb_local_k3: one XGBoost per k-means routing cluster (hard routing)
  M2     xgb_local_k3 added as a 7th base model
  M3     cluster-gated stacker      [L, L x onehot(cluster)]
  M4     feature-weighted stacking  [L, L x z], z = standardised lyrics statistics
  M5     dense mixture-of-experts MLP added as a 7th base model (GPU stage)
Every local expert (k=1 included) early-stops on an inner split of its own training rows, then is refitted on
all of them with the best number of rounds; the scored OOF rows never steer training (amendment 2).

Subcommands (result files carry the control label, e.g. explore4_cpu_results_Sstar.json)
  cpu    guard -> sanity -> M1-k1, M2-k1, M1, M2, M3, M4 -> selection (CPU part) -> D1-D4
         -> outputs/explore4_cpu_results_<control>.json. Reads no valid/test labels and never trains a network.
  gpu    M5 -> selection over M1-M5 -> C3 under LOCO (always; outputs/loco_reference.json) -> LOCO gate
         -> outputs/explore4_gpu_results_<control>.json
  final  held-out report, once -> outputs/explore4_results_<control>.json (a "started" marker blocks reruns)
  smoke  guard + sanity + one-fold timing of the local experts + synthetic expert and M5 checks;
         computes no candidate score
  ablate_m5k1  amendment 4 (post hoc, attribution only): M5 vs the same code with K=1 expert (a plain
         MLP(d_in, 256, 128) as 7th model) -> outputs/explore4_ablation_m5k1_<control>.json; never selectable,
         no held-out, changes no existing cache, selection or `final`

Device: `cpu` and `smoke` set CUDA_VISIBLE_DEVICES=-1 before torch is imported, so train.DEVICE is "cpu" and
nothing can reach a GPU that another job is using (stage_cpu asserts it). XGBoost also gets device="cpu"
explicitly, and the control's base models are read from cache only (a miss raises instead of training an
MLP/TabM/TabPFN on CPU). Exception (amendment 1): when C3 contains km/em, whose round-3 features were computed on
CUDA, `cpu` leaves CUDA visible and refuses to run without it, so those features are rebuilt on round 3's device
(checked against round 3's k-means losses); XGBoost stays on CPU.

Run (from the repo root):
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python explore4.py cpu > outputs/explore4_log.txt
  uv run --group explore python explore4.py gpu
  uv run --group explore python explore4.py final
  add --control-groups km (comma list, round-3 names) when round 3 selected S* + G; only that rerun counts.
"""
from __future__ import annotations

import argparse
import os

CPU_COMMANDS = ("cpu", "smoke")
# Round-3 features whose values depend on the device they are built on: explore3.cluster_distances fits e-means
# (faiss) and computes centroid distances (torch.cdist) on train.DEVICE. llm/qemb come from cache instead.
DEVICE_DEPENDENT_GROUPS = ("km", "em")


def device_dependent(groups) -> list[str]:
    """groups: a tuple or the raw --control-groups string."""
    given = [g.strip() for g in groups.split(",")] if isinstance(groups, str) else list(groups)
    return [g for g in DEVICE_DEPENDENT_GROUPS if g in given]


def cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Round 4: cluster experts / mixture of experts")
    ap.add_argument("command", choices=("cpu", "gpu", "final", "smoke", "ablate_m5k1"))
    ap.add_argument("--control-groups", default="",
                    help="round-3 feature groups of C3, comma-separated (llm,qemb,km,em); empty = S*")
    ap.add_argument("--force", action="store_true",
                    help="final: run again although its started marker or results file exists (logged)")
    return ap


if __name__ == "__main__":
    _pre = cli().parse_known_args()[0]
    # cpu keeps CUDA visible only to rebuild device-dependent round-3 features (amendment 1); smoke never needs it
    if _pre.command == "smoke" or (_pre.command == "cpu" and not device_dependent(_pre.control_groups)):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # must happen before torch is imported

# the remaining imports deliberately follow the device decision above
import contextlib
import functools
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, normalized_mutual_info_score
from sklearn.model_selection import (GroupKFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit,
                                     cross_val_predict)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import explore as E
import explore3 as E3
import train as T

OUT, CACHE = E.OUT, E.CACHE
EXTRA = E3.EXTRA                         # S* = base four + TabM + TabPFN
SSTAR_KNOWN = (0.7235, 0.7214, 0.7324, 0.7221, 0.7249)  # S* per repeat in the round-2/3 logs (4 dp)
K_ROUTE = 3                              # pre-registered routing k
MIN_ROWS = 200                           # smaller clusters are served by the fold's global model
INNER_TEST = 0.15                        # amendment 2: inner early-stopping split of each expert's rows
XGB_THREADS = 8                          # amendment 2 (CPU shared with other sessions)
STACK_C, STACK_MAX_ITER = 0.05, 5000
LOCO_K = 10
MOE_EXPERTS, MOE_H1, MOE_H2 = 4, 256, 128  # train.MLP is (512, 256); experts are half as wide
GATINGS = ("cluster", "fw")              # M3, M4 stacker blocks, in this column order
XGB_STACK_AT = 3                         # position of xgb_stack in Runner.components()
LOCO_REFERENCE = OUT / "loco_reference.json"  # read by transductive.py
_BaseMLP = T.MLP                         # captured before moe_in_train_mlp() swaps the name
STACK_LOG: list = []                     # n_iter of every stacker fit, written to the results JSON
log = E.log


# ----------------------------------------------------------------------------- configurations
@dataclass(frozen=True)
class Cfg:
    base: str = "control"         # control | replace_k1 | replace_k3 | add_k1 | add_k3
    moe: bool = False             # add the MoE-MLP (M5) as an extra base model
    gating: tuple[str, ...] = ()  # stacker blocks: "cluster" (M3), "fw" (M4)


BASE_K = {"replace_k1": 1, "replace_k3": K_ROUTE, "add_k1": 1, "add_k3": K_ROUTE}
CANDIDATES = {"C": Cfg(), "M1-k1": Cfg("replace_k1"), "M2-k1": Cfg("add_k1"),  # the two -k1 are controls only
              "M1": Cfg("replace_k3"), "M2": Cfg("add_k3"),
              "M3": Cfg(gating=("cluster",)), "M4": Cfg(gating=("fw",)), "M5": Cfg(moe=True)}
CPU_SET, ALL_SET = ("M1", "M2", "M3", "M4"), ("M1", "M2", "M3", "M4", "M5")


def combine(names) -> Cfg:
    """Union of base changes and stacker blocks (pre-registered combination rule)."""
    bases = {CANDIDATES[n].base for n in names} - {"control"}
    assert len(bases) <= 1, f"M1 and M2 are mutually exclusive: {names}"
    return Cfg(base=next(iter(bases), "control"), moe=any(CANDIDATES[n].moe for n in names),
               gating=tuple(g for g in GATINGS if any(g in CANDIDATES[n].gating for n in names)))


def cfg_of(name: str) -> Cfg:
    return CANDIDATES[name] if name in CANDIDATES else combine(name.split("+"))


def parse_groups(s: str) -> tuple[str, ...]:
    given = [g.strip() for g in s.split(",") if g.strip()]
    bad = [g for g in given if g not in E3.GROUPS]
    if bad:
        raise SystemExit(f"unknown round-3 groups {bad}; choose from {E3.GROUPS}")
    return tuple(g for g in E3.GROUPS if g in given)  # round 3 names combos in GROUPS order


def control_label(groups) -> str:
    return "S*" if not groups else "S*+" + "+".join(groups)


def result_path(kind: str, groups):
    """A provisional S* result is never overwritten by the C3 rerun (amendment 2)."""
    return OUT / f"explore4_{kind}_{control_label(groups).replace('S*', 'Sstar')}.json"


def to_jsonable(o):
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def dump(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=to_jsonable), encoding="utf-8")
    log(f"saved {path}")


# ----------------------------------------------------------------------------- data + guard
def load_unlabelled(name: str) -> pd.DataFrame:
    """A held-out split's features without opening its labels file. Same rows and order as train.load_split,
    whose one-to-one inner merge keeps the order of the features file (final asserts this)."""
    df = pd.read_csv(T.DATA / f"{name}_features.csv")
    df["tags"] = df["tags"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def control_files(groups, tag: str = "train") -> list:
    v = E3.vname(tuple(groups))  # "F0" for S*
    models = ("text_lr", "xgb_audio", f"mlp_{v}", f"xgb_stack_{v}", *EXTRA)
    return [CACHE / f"{tag}_{m}_r{r}.npz" for m in models for r in range(E.N_REPEATS)]


def guard(groups) -> dict:
    """Every cached input must exist before any work: on CPU a cache miss would silently train for hours."""
    need = control_files(()) + (control_files(groups) if groups else []) + [CACHE / "emb_train.npz"]
    need += [CACHE / f"r3_{g}.npz" for g in ("llm", "qemb") if g in groups]
    if device_dependent(groups):  # rebuilt k-means losses are checked against round 3's record
        need.append(OUT / "explore3_results.json")
    need = list(dict.fromkeys(need))
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"guard: {len(missing)} input file(s) missing, refusing to train them here: {missing}")
    log(f"guard OK: {len(control_files(groups))} {control_label(groups)} caches + {len(need) - len(control_files(groups))}"
        f" other inputs present")
    return {"control_files": len(control_files(groups)), "files_checked": len(need)}


def cache_only(cls):
    """Runner whose base models can only be read from cache (S*/C3 are never retrained in round 4)."""
    class CacheOnly(cls):
        def _cv(self, name, fit, r):
            path = CACHE / f"{self.tag}_{name}_r{r}.npz"
            if not path.exists():
                raise RuntimeError(f"{path.name} missing: round 4 only reads cached control models")
            return super()._cv(name, fit, r)
    CacheOnly.__name__ = f"CacheOnly{cls.__name__}"
    return CacheOnly


def r3_song(name: str) -> dict:
    def missing():
        raise RuntimeError(f"r3_{name}.npz missing: run explore3.py first (it needs the GPU)")
    return E3.npz_cache(name, missing)


def check_feature_device(groups) -> None:
    """Amendment 1: device-dependent round-3 features are rebuilt on round 3's device (CUDA) or not at all."""
    dep = device_dependent(groups)
    if dep and E.DEV != "cuda":
        raise SystemExit(f"C3 contains {dep}, which round 3 built on CUDA; a CPU rebuild may differ (amendment 1). "
                         "Rerun this subcommand when the GPU is available, without CUDA_VISIBLE_DEVICES=-1 "
                         "(features are rebuilt on CUDA, XGBoost still runs with device='cpu').")


def add_round3_subset(feats: dict, song: dict, groups) -> dict:
    """explore3.add_round3_features restricted to the groups C3 uses (same transforms, fitted on 'pool' only),
    so an unused e-means is never rebuilt. Returns the pool k-means losses of km/em."""
    keys, losses = list(feats), {}
    if "llm" in groups:
        sc = StandardScaler().fit(song["llm"]["pool"])
        for k in keys:
            feats[k]["llm_raw"], feats[k]["llm_std"] = song["llm"][k], sc.transform(song["llm"][k]).astype(np.float32)
    if "qemb" in groups:
        pca = PCA(64, random_state=0).fit(song["qemb"]["pool"])
        q_sc = StandardScaler().fit(pca.transform(song["qemb"]["pool"]))
        for k in keys:
            q = pca.transform(song["qemb"][k]).astype(np.float32)
            feats[k]["qemb_raw"], feats[k]["qemb_std"] = q, q_sc.transform(q).astype(np.float32)
    audio = {k: feats[k]["num"][:, :E.N_AUDIO_META] for k in keys}
    for g in ("km", "em"):
        if g in groups:
            d, losses[g] = E3.cluster_distances(audio["pool"], audio, g)
            sc = StandardScaler().fit(d["pool"])
            for k in keys:
                feats[k][f"{g}_raw"], feats[k][f"{g}_std"] = d[k], sc.transform(d[k]).astype(np.float32)
    return losses


def check_kmeans_loss(losses: dict, tag: str) -> None:
    """Amendment 2: the rebuilt km/em features must match round 3's (pool k-means loss, relative 1e-4)."""
    if not losses:
        return
    if tag != "train":
        log(f"  {tag} pool: round 3 recorded no k-means loss for it; not compared ({losses})")
        return
    ref = json.loads((OUT / "explore3_results.json").read_text(encoding="utf-8"))["diagnostics"]["kmeans_loss(km, em)"]
    for g, v in losses.items():
        rel = abs(v - float(ref[g])) / abs(float(ref[g]))
        log(f"  k-means loss {g}: rebuilt {v:.6f}, round 3 {float(ref[g]):.6f} (relative diff {rel:.2e})")
        if rel > 1e-4:
            raise SystemExit(f"rebuilt {g} features differ from round 3 (relative k-means loss diff {rel:.2e})")


def build_feats(pool: pd.DataFrame, held: dict, tag: str, groups) -> dict:
    check_feature_device(groups)
    feats = E.prepare(pool, held, tag)
    if groups:  # C3 = S* + G: the experts see the same input as C3's xgb_stack
        song = {}
        for g in ("llm", "qemb"):
            if g in groups:
                a = r3_song(g)
                pool_rows = a["train"] if tag == "train" else np.vstack([a["train"], a["valid"]])  # tv: as round 3
                song[g] = {"pool": pool_rows, **{k: a[k] for k in held}}
        losses = add_round3_subset(feats, song, groups)
        log(f"  round-3 features {list(groups)} built on {E.DEV} (fit on the pool only)")
        check_kmeans_loss(losses, tag)
    return feats


# ----------------------------------------------------------------------------- local experts (M1, M2)
class Expert:
    """One XGBoost fitted on a subset of rows; always returns 8 columns."""

    def __init__(self, clf, classes: np.ndarray, n_cls: int):
        self.clf, self.classes, self.n_cls = clf, classes, n_cls

    def predict(self, A: np.ndarray) -> np.ndarray:
        if len(A) == 0:
            return np.zeros((0, self.n_cls))
        p = self.clf.predict_proba(A)
        if len(self.classes) == self.n_cls:
            return p
        out = np.zeros((len(A), self.n_cls))  # pre-registered: absent class -> 0, floor 1e-6, renormalise
        out[:, self.classes] = p
        out = np.maximum(out, 1e-6)
        return out / out.sum(1, keepdims=True)


def xgb_model(**kw) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="multi:softprob", tree_method="hist", device="cpu", n_jobs=XGB_THREADS,
                             eval_metric="mlogloss", random_state=0, **T.XGB_PARAMS, **kw)


def inner_split(y_rows: np.ndarray):
    """Amendment 2: stratified 85/15 split of the expert's own training rows (plain shuffle if a class has <2)."""
    stratified = np.unique(y_rows, return_counts=True)[1].min() >= 2
    split = (StratifiedShuffleSplit if stratified else ShuffleSplit)(1, test_size=INNER_TEST, random_state=0)
    i_tr, i_va = next(split.split(np.zeros(len(y_rows)), y_rows))
    return i_tr, i_va, "stratified" if stratified else "shuffle"


def fit_expert(Xm: np.ndarray, y: np.ndarray, rows: np.ndarray, n_cls: int):
    """Early stopping on an inner split of `rows`, then a refit on all `rows` with best_iteration+1 rounds.
    Returns (Expert or None if it cannot be fitted, fit info)."""
    i_tr, i_va, kind = inner_split(y[rows])
    es_tr, es_va = rows[i_tr], rows[i_va]
    es_classes = np.unique(y[es_tr])
    es_va = es_va[np.isin(y[es_va], es_classes)]  # only classes present in the training rows
    info = {"inner_split": kind, "inner_tr": int(len(es_tr)), "inner_va": int(len(es_va))}
    if len(es_classes) < 2 or len(es_va) == 0:
        return None, {**info, "unusable": "fewer than 2 classes or no inner validation rows"}
    remap = lambda cls, v: np.searchsorted(cls, v)  # XGBoost needs labels 0..m-1
    y_es, y_ev = remap(es_classes, y[es_tr]), remap(es_classes, y[es_va])
    es = xgb_model(n_estimators=4000, early_stopping_rounds=150)
    es.fit(Xm[es_tr], y_es, sample_weight=compute_sample_weight("balanced", y_es),
           eval_set=[(Xm[es_va], y_ev)], sample_weight_eval_set=[compute_sample_weight("balanced", y_ev)],
           verbose=False)
    best = int(es.best_iteration) + 1
    classes = np.unique(y[rows])
    y_all = remap(classes, y[rows])
    clf = xgb_model(n_estimators=best)  # refit on every training row of the expert, no early stopping
    clf.fit(Xm[rows], y_all, sample_weight=compute_sample_weight("balanced", y_all), verbose=False)
    return Expert(clf, classes, n_cls), {**info, "best_rounds": best,
                                         "es_trained_rounds": int(es.get_booster().num_boosted_rounds())}


def make_fit_local(keys: tuple[str, ...], k: int, fit_log: list | None = None, label: str = ""):
    """fit(X, y, tr, va, evals) for train.run_cv: routing k-means on the fold's training rows only,
    one expert per cluster, the fold's global (k=1) model for clusters it cannot serve. The fold's va rows
    are only predicted (they are the scored OOF rows)."""
    matrix = lambda d: np.hstack([d[c] for c in keys])
    route = lambda d: d["num"][:, :E.N_AUDIO_META]

    def fit(X, y, tr, va, evals):
        t0 = time.time()
        n_cls = int(y.max()) + 1
        Xm, Em = matrix(X), {e: matrix(d) for e, d in evals.items()}
        if k == 1:  # M1-k1 / M2-k1: the same code without clustering
            c_tr, c_va = np.zeros(len(tr), int), np.zeros(len(va), int)
            c_ev = {e: np.zeros(len(m), int) for e, m in Em.items()}
        else:
            km = KMeans(k, n_init=10, random_state=0).fit(route(X)[tr])
            c_tr, c_va = km.predict(route(X)[tr]), km.predict(route(X)[va])
            c_ev = {e: km.predict(route(d)) for e, d in evals.items()}
        glob: dict = {}

        def global_model():
            if "m" not in glob:
                glob["m"], glob["info"] = fit_expert(Xm, y, tr, n_cls)
            return glob["m"], glob["info"]

        p_va = np.zeros((len(va), n_cls))
        p_ev = {e: np.zeros((len(m), n_cls)) for e, m in Em.items()}
        rec = []
        for c in range(k):
            tr_c, va_c = tr[c_tr == c], va[c_va == c]
            m, finfo = fit_expert(Xm, y, tr_c, n_cls) if len(tr_c) >= MIN_ROWS else (None, {"unusable": "< min rows"})
            served = "expert" if m is not None else "global"
            if m is None:
                m, ginfo = global_model()
                finfo = {"own": finfo, "global": ginfo}
            assert m is not None, "the fold's global model could not be fitted"
            p_va[c_va == c] = m.predict(Xm[va_c])
            for e in Em:
                p_ev[e][c_ev[e] == c] = m.predict(Em[e][c_ev[e] == c])
            rec.append({"n_tr": int(len(tr_c)), "n_va": int(len(va_c)),
                        "n_eval": {e: int((c_ev[e] == c).sum()) for e in Em},
                        "missing_classes": sorted(int(v) for v in set(range(n_cls)) - set(np.unique(y[tr_c]).tolist())),
                        "served_by": served, "fit": finfo})
        info = {"label": label, "first_va_row": int(va[0]), "k": k, "seconds": round(time.time() - t0, 1),
                "clusters": rec}
        if fit_log is not None:
            fit_log.append(info)
        rounds = [c["fit"]["best_rounds"] if c["served_by"] == "expert" else c["fit"]["global"]["best_rounds"]
                  for c in rec]
        log(f"    {label} fold@{int(va[0])}: n_tr={[c['n_tr'] for c in rec]} served={[c['served_by'] for c in rec]}"
            f" best rounds={rounds} ({info['seconds']:.0f}s)")
        return p_va, p_ev

    return fit


def expert_selftest() -> dict:
    """Synthetic checks (no project data) of the class remap, missing-class expansion, 1e-6 floor, the inner
    split choice, the unusable case and the small-cluster fallback."""
    rng = np.random.default_rng(0)
    n_cls = 8
    # 1) class 6 absent, class 2 a singleton (forces the plain shuffle split)
    y = np.r_[np.repeat([0, 1, 3, 4, 5, 7], 60), [2]]
    X = rng.normal(size=(len(y), 6)) + 0.8 * y[:, None]
    m, info = fit_expert(X, y, np.arange(len(y)), n_cls)
    assert m is not None and info["inner_split"] == "shuffle", info
    assert m.classes.tolist() == [0, 1, 2, 3, 4, 5, 7] and m.clf.n_classes_ == 7
    raw, p = m.clf.predict_proba(X[:60]), m.predict(X[:60])
    expected = np.full((60, n_cls), 1e-6)
    expected[:, m.classes] = np.maximum(raw, 1e-6)
    expected /= expected.sum(1, keepdims=True)
    assert p.shape == (60, n_cls) and np.allclose(p.sum(1), 1) and np.allclose(p, expected, rtol=0, atol=1e-15)
    assert (p[:, 6] < 2e-6).all() and (p >= 9.9e-7).all(), "absent class not floored at 1e-6"
    assert (p.argmax(1) == m.classes[raw.argmax(1)]).all(), "remapped columns are misplaced"
    # 2) every class present (stratified split): probabilities pass through unchanged
    y2 = np.repeat(np.arange(n_cls), 40)
    X2 = rng.normal(size=(len(y2), 6)) + 0.8 * y2[:, None]
    m2, info2 = fit_expert(X2, y2, np.arange(len(y2)), n_cls)
    assert info2["inner_split"] == "stratified" and np.array_equal(m2.predict(X2[:20]), m2.clf.predict_proba(X2[:20]))
    # 3) a single class cannot be fitted
    assert fit_expert(X2, np.zeros(len(y2), int), np.arange(len(y2)), n_cls)[0] is None
    # 4) k=3 routing with two clusters below MIN_ROWS -> served by the fold's global model
    sizes, d = (420, 150, 110), E.N_AUDIO_META
    num = np.vstack([rng.normal(10 * i, 1, (s, d)) for i, s in enumerate(sizes)]).astype(np.float32)
    y4 = rng.integers(0, n_cls, len(num))
    Xd = {"num": num, "a": rng.normal(size=(len(num), 4)) + 0.5 * y4[:, None]}
    va = np.arange(0, len(num), 5)
    tr = np.setdiff1d(np.arange(len(num)), va)
    fl: list = []
    p_va, _ = make_fit_local(("a",), 3, fl, label="selftest k=3")(Xd, y4, tr, va, {})
    served = {c["n_tr"]: c["served_by"] for c in fl[0]["clusters"]}
    assert all((s == "global") == (n < MIN_ROWS) for n, s in served.items()), served
    assert np.allclose(p_va.sum(1), 1)
    res = {"missing_class_floor": True, "remap": True, "split_kinds": [info["inner_split"], info2["inner_split"]],
           "fallback_served": served}
    log(f"  expert self-test OK: {res}")
    return res


# ----------------------------------------------------------------------------- M5: dense MoE-MLP
class MoEMLP(nn.Module):
    """Jordan & Jacobs-style dense mixture: p(y|x) = sum_k g_k(x) p_k(y|x), with a linear softmax gate on the
    numeric features and K half-width train.MLP experts on the full mlp_F0 input. forward() returns
    log p(y|x); softmax/log_softmax of it give p(y|x) again, so train.train_mlp's cross-entropy (with its
    label smoothing) is the mixture's negative log-likelihood."""

    def __init__(self, d_in: int, n_cls: int, d_gate: int, n_experts: int = MOE_EXPERTS,
                 h1: int = MOE_H1, h2: int = MOE_H2):
        super().__init__()
        self.d_gate = d_gate
        self.gate = nn.Linear(d_gate, n_experts)
        self.experts = nn.ModuleList(_BaseMLP(d_in, n_cls, h1=h1, h2=h2) for _ in range(n_experts))

    def forward(self, x):
        log_g = torch.log_softmax(self.gate(x[:, :self.d_gate]), 1)                       # (B, K)
        log_p = torch.stack([torch.log_softmax(e(x), 1) for e in self.experts], 1)        # (B, K, C)
        return torch.logsumexp(log_g.unsqueeze(2) + log_p, 1)                             # (B, C)


@contextlib.contextmanager
def moe_in_train_mlp(d_gate: int, n_experts: int = MOE_EXPERTS):
    """train.train_mlp builds `MLP(d_in, n_cls)`; swapping that name for the call keeps its loss, optimiser,
    LR schedule, early stopping and class weights identical to mlp_F0 (pre-registered) without copying them."""
    saved = T.MLP
    T.MLP = functools.partial(MoEMLP, d_gate=d_gate, n_experts=n_experts)
    try:
        yield
    finally:
        T.MLP = saved


def make_fit_moe(G: dict, d_gate: int, n_experts: int = MOE_EXPERTS):
    """n_experts=1 is the amendment-4 ablation M5-K1; everything else (input, seeds, training) is M5's."""
    assert G["pool"].shape[1] > d_gate
    base = E.make_fit_mlp(G)  # 3 seeds per fold, same seeds and averaging as mlp_F0

    def fit(*a):
        with moe_in_train_mlp(d_gate, n_experts):
            return base(*a)
    return fit


def moe_selftest(d_gate: int = 171) -> dict:
    """Synthetic forward/backward and a 3-epoch train_mlp run through the swap (no project data)."""
    dev = T.DEVICE
    torch.manual_seed(0)
    n, d_in, n_cls = 32, d_gate + 129, 8
    x = torch.randn(n, d_in, device=dev)
    y = torch.arange(n, device=dev) % n_cls
    m = MoEMLP(d_in, n_cls, d_gate).to(dev)
    out = m(x)
    assert out.shape == (n, n_cls)
    assert torch.allclose(torch.logsumexp(out, 1), torch.zeros(n, device=dev), atol=1e-5), "not normalised"
    m.eval()
    with torch.no_grad():
        g = torch.softmax(m.gate(x[:, :d_gate]), 1)
        mix = (g.unsqueeze(2) * torch.stack([torch.softmax(e(x), 1) for e in m.experts], 1)).sum(1)
        assert torch.allclose(torch.softmax(m(x), 1), mix, atol=1e-5), "forward is not the gate-weighted mixture"
    m.train()
    nn.CrossEntropyLoss(label_smoothing=0.05)(m(x), y).backward()
    grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    assert grads_ok and float(m.gate.weight.grad.abs().sum()) > 0, "gate receives no gradient"
    with moe_in_train_mlp(d_gate):
        trained = T.train_mlp(x[:24], y[:24], x[24:], y[24:], n_cls, seed=0, max_epochs=3)
    assert isinstance(trained, MoEMLP) and T.MLP is _BaseMLP
    n_par = lambda mod: sum(p.numel() for p in mod.parameters())
    res = {"device": dev, "output_shape": list(out.shape), "grads_finite": grads_ok,
           "params_moe": n_par(m), "params_train_MLP_same_input": n_par(_BaseMLP(d_in, n_cls)),
           "train_mlp_swap_ok": True}
    log(f"  M5 self-test OK: {res}")
    return res


def moe_k1_selftest(d_gate: int = 171) -> dict:
    """Amendment 4: with K=1 the gate is identically 1, so M5's module is a plain MLP(d_in, 256, 128) (synthetic)."""
    dev = T.DEVICE
    torch.manual_seed(0)
    n, d_in, n_cls = 32, d_gate + 129, 8
    x = torch.randn(n, d_in, device=dev)
    y = torch.arange(n, device=dev) % n_cls
    m = MoEMLP(d_in, n_cls, d_gate, n_experts=1).to(dev)
    plain = _BaseMLP(d_in, n_cls, h1=MOE_H1, h2=MOE_H2).to(dev)
    plain.load_state_dict(m.experts[0].state_dict())
    m.eval()
    plain.eval()
    with torch.no_grad():
        g = torch.softmax(m.gate(x[:, :d_gate]), 1)
        assert g.shape == (n, 1) and torch.equal(g, torch.ones_like(g)), "K=1 gate weights are not exactly 1"
        assert torch.allclose(m(x), torch.log_softmax(plain(x), 1), atol=1e-6), "K=1 output differs from a plain MLP"
    m.train()
    plain.train()
    torch.manual_seed(1)
    loss_m = nn.CrossEntropyLoss(label_smoothing=0.05)(m(x), y)
    torch.manual_seed(1)  # same dropout masks for both
    loss_p = nn.CrossEntropyLoss(label_smoothing=0.05)(plain(x), y)
    assert torch.allclose(loss_m, loss_p, atol=1e-6), f"K=1 loss {loss_m.item()} != plain MLP loss {loss_p.item()}"
    loss_m.backward()
    loss_p.backward()
    gate_grad = float(m.gate.weight.grad.abs().max())
    assert gate_grad == 0.0, "the K=1 gate should receive no gradient"
    same_grads = all(torch.allclose(a.grad, b.grad, atol=1e-6)
                     for a, b in zip(m.experts[0].parameters(), plain.parameters()))
    assert same_grads, "K=1 expert gradients differ from the plain MLP's"
    with moe_in_train_mlp(d_gate, n_experts=1):
        trained = T.train_mlp(x[:24], y[:24], x[24:], y[24:], n_cls, seed=0, max_epochs=3)
    assert isinstance(trained, MoEMLP) and len(trained.experts) == 1 and T.MLP is _BaseMLP
    res = {"device": dev, "gate_weights_exactly_1": True, "output_equals_plain_mlp": True,
           "loss_and_grads_equal_plain_mlp": same_grads, "gate_grad_max": gate_grad,
           "params_expert": sum(p.numel() for p in m.experts[0].parameters())}
    log(f"  M5-K1 self-test OK: {res}")
    return res


# ----------------------------------------------------------------------------- stacker (control + M3/M4)
def outer(V: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Row-wise products; block j (48 columns) is L * V[:, j]."""
    return np.einsum("nj,ni->nji", V, L).reshape(len(L), -1)


class Gate:
    """Stacker gating fitted on the stacker's training rows only (pre-registered)."""

    def __init__(self, gating: tuple[str, ...], R: np.ndarray, Z: np.ndarray):
        self.km = KMeans(K_ROUTE, n_init=10, random_state=0).fit(R) if "cluster" in gating else None
        self.sc = StandardScaler().fit(Z) if "fw" in gating else None

    def design(self, L: np.ndarray, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        parts = [L]
        if self.km is not None:
            parts.append(outer(np.eye(K_ROUTE)[self.km.predict(R)], L))
        if self.sc is not None:
            parts.append(outer(self.sc.transform(Z), L))
        return np.hstack(parts)


def stacker() -> LogisticRegression:
    return LogisticRegression(C=STACK_C, max_iter=STACK_MAX_ITER, class_weight="balanced")


def note_iters(label: str, iters: list[int]) -> None:
    STACK_LOG.append({"label": label, "n_iter": iters})
    warn = "  WARNING: max_iter reached (not converged)" if max(iters) >= STACK_MAX_ITER else ""
    log(f"    stacker {label}: n_iter {iters}{warn}")


def stack_cv(oofs, y, R, Z, gating, splits, keep_coef=False, label=""):
    """Nested CV of the LR stacker; with gating=() this is explore.stack_cv_score step for step."""
    L = T.stack_features(oofs)
    P = np.zeros((len(y), int(y.max()) + 1))
    coefs, iters = [], []
    for tr, te in splits:
        gate = Gate(gating, R[tr], Z[tr])
        lr = stacker().fit(gate.design(L[tr], R[tr], Z[tr]), y[tr])
        iters.append(int(np.max(lr.n_iter_)))
        P[np.ix_(te, lr.classes_)] = lr.predict_proba(gate.design(L[te], R[te], Z[te]))
        if keep_coef:
            sizes = np.bincount(gate.km.predict(R[tr]), minlength=K_ROUTE) if gate.km is not None else None
            coefs.append({"coef": lr.coef_.copy(), "n_L": L.shape[1], "train_cluster_sizes": sizes})
    note_iters(label, iters)
    return T.balanced_acc(y, P), P, coefs


# ----------------------------------------------------------------------------- one training pool
class Context:
    """Control base models (cache) + round-4 base models on one pool and one set of folds."""

    def __init__(self, tag, feats, y, eval_keys, groups, cache_only_control, folds=None, stack_groups=None):
        cls = E3.Runner3 if groups else E.Runner  # same cache names and fits as explore3.loco_score for S*
        self.run = (cache_only(cls) if cache_only_control else cls)(tag, feats, y, eval_keys)
        if folds is not None:
            self.run.folds = folds
        self.tag, self.groups, self.y = tag, tuple(groups), y
        self.variant = self.groups if self.groups else "F0"
        self.n_rep = len(self.run.folds)
        self.R = np.ascontiguousarray(feats["pool"]["num"][:, :E.N_AUDIO_META])
        self.Z = feats["pool"]["stats_raw"]
        self.stack_groups = stack_groups          # LOCO: stacker CV by GroupKFold on these cluster ids
        self.keys = ("raw", *[f"{g}_raw" for g in self.groups], "text_oof")  # = the control's xgb_stack input
        self.prefix = f"{E3.vname(self.groups)}_" if self.groups else ""
        self.fit_info: dict = {}  # cache name -> per-fold fit records (fresh, or the sidecar on a cache hit)

    def model_names(self) -> list[str]:
        v = E3.vname(self.groups)
        return ["text_lr", "xgb_audio", f"mlp_{v}", f"xgb_stack_{v}", *EXTRA]

    def control(self, r):
        return self.run.components(self.variant, EXTRA, r)

    def local_name(self, k, r) -> str:
        return f"{self.tag}_r4_{self.prefix}xgb_localES_k{k}_r{r}"  # "ES": amendment-2 design only

    def local(self, k, r):
        name = self.local_name(k, r)
        side = CACHE / f"{name}.fitinfo.json"

        def compute():
            info: list = []
            self.run._set_text_oof(r)  # same text_lr OOF the control's xgb_stack saw in this repeat
            fit = make_fit_local(self.keys, k, info, label=f"{self.tag} k={k} r{r}")
            out = T.run_cv(f"localES_k{k}_r{r}", fit, self.run.X, self.y, self.run.evals, self.run.folds[r])
            side.write_text(json.dumps(info, indent=1, default=to_jsonable), encoding="utf-8")  # before the .npz
            return out

        out = E.cached(name, compute)
        if name not in self.fit_info:
            if not side.exists():
                raise RuntimeError(f"{side.name} missing next to {name}.npz: cache of unknown provenance")
            self.fit_info[name] = json.loads(side.read_text(encoding="utf-8"))
        return out

    def moe(self, r, n_experts: int = MOE_EXPERTS):
        """M5 (K=4, the registered cache name) or the amendment-4 ablation M5-K1 (own cache name)."""
        stem = "moe" if n_experts == MOE_EXPERTS else f"moeK{n_experts}"
        name = f"{self.tag}_r4_{stem}_r{r}"
        if not (CACHE / f"{name}.npz").exists() and E.DEV != "cuda":
            raise RuntimeError(f"{name} would train an MLP on CPU (hours); run it in the gpu stage")

        def compute():
            d_gate = self.run.X["num"].shape[1]
            build = lambda: make_fit_moe({k: torch.tensor(E.mlp_dense(self.run.feats[k], ()), device=E.DEV)
                                          for k in ("pool", *self.run.evals)}, d_gate, n_experts)
            return T.run_cv(f"{stem}_r{r}", self.run._lazy(("moe", n_experts), build), self.run.X, self.y,
                            self.run.evals, self.run.folds[r])
        return E.cached(name, compute)

    def members(self, cfg: Cfg, r):
        comps = list(self.control(r))
        if cfg.base in ("replace_k1", "replace_k3"):
            comps[XGB_STACK_AT] = self.local(BASE_K[cfg.base], r)
        elif cfg.base in ("add_k1", "add_k3"):
            comps.append(self.local(BASE_K[cfg.base], r))
        if cfg.moe:
            comps.append(self.moe(r))
        return comps

    def splits(self, r):
        z = np.zeros(len(self.y))
        if self.stack_groups is not None:
            return GroupKFold(5).split(z, self.y, self.stack_groups)
        return StratifiedKFold(5, shuffle=True, random_state=100 + r).split(z, self.y)

    def score(self, cfg: Cfg, r, keep_coef=False, name=None):
        return stack_cv([c[0] for c in self.members(cfg, r)], self.y, self.R, self.Z, cfg.gating, self.splits(r),
                        keep_coef, label=f"{self.tag} {name or cfg} r{r}")

    def reference(self, r) -> float:
        """The earlier rounds' own stacker score of the control (explore / explore3 / transductive T0 code)."""
        oofs = [c[0] for c in self.control(r)]
        if self.stack_groups is None:
            return E.stack_cv_score(oofs, self.y, r)
        p = cross_val_predict(stacker(), T.stack_features(oofs), self.y, groups=self.stack_groups,
                              cv=GroupKFold(5), method="predict_proba")
        return T.balanced_acc(self.y, p)

    def heldout(self, cfg: Cfg, name=None) -> dict:
        """As explore.fit_stack: stacker (and its gating, fitted on every pool row) on repeat-averaged OOF,
        applied to held-out probabilities averaged over all fold models."""
        comps = [self.members(cfg, r) for r in range(self.n_rep)]
        n_m = len(comps[0])
        oof = [np.mean([c[i][0] for c in comps], 0) for i in range(n_m)]
        ev = {k: [np.mean([c[i][1][k] for c in comps], 0) for i in range(n_m)] for k in self.run.evals}
        gate = Gate(cfg.gating, self.R, self.Z)
        stk = stacker().fit(gate.design(T.stack_features(oof), self.R, self.Z), self.y)
        note_iters(f"{self.tag} held-out {name or cfg}", [int(np.max(stk.n_iter_))])
        return {k: stk.predict_proba(gate.design(T.stack_features(v), self.run.evals[k]["num"][:, :E.N_AUDIO_META],
                                                 self.run.evals[k]["stats_raw"])) for k, v in ev.items()}


def train_context(groups, cache_only_control=True):
    """Train pool with labels; valid/test as features only (their labels are never loaded here)."""
    train = T.load_split("train")
    le = LabelEncoder().fit(train["genre"])
    y = le.transform(train["genre"])
    feats = build_feats(train, {k: load_unlabelled(k) for k in ("valid", "test")}, "train", groups)
    ctx = Context("train", feats, y, ("valid", "test"), groups, cache_only_control)
    sstar = ctx if not groups else Context("train", feats, y, ("valid", "test"), (), cache_only_control)
    return feats, ctx, sstar, le.classes_


# ----------------------------------------------------------------------------- sanity + selection
def sanity(ctx: Context, sstar: Context):
    """Own stacker loop without gating must reproduce explore.stack_cv_score (|diff| < 1e-9) and the known
    S* scores; otherwise abort before any candidate is scored."""
    own, ref, P = [], [], []
    for r in range(E.N_REPEATS):
        s, p, _ = ctx.score(Cfg(), r, name="C")
        own.append(s)
        P.append(p)
        ref.append(ctx.reference(r))
    diff = np.abs(np.subtract(own, ref))
    s_own = own if sstar is ctx else [sstar.score(Cfg(), r, name="S*")[0] for r in range(E.N_REPEATS)]
    known = np.abs(np.subtract(s_own, SSTAR_KNOWN))
    res = {"control_own_loop": own, "control_explore_stack_cv_score": ref, "max_abs_diff": float(diff.max()),
           "sstar_own_loop": s_own, "sstar_known": list(SSTAR_KNOWN), "sstar_max_abs_diff_vs_known": float(known.max())}
    log(f"sanity: own loop  {np.round(own, 6).tolist()}")
    log(f"        explore   {np.round(ref, 6).tolist()}  max |diff| = {diff.max():.3g}")
    log(f"        S* vs known {list(SSTAR_KNOWN)}: max |diff| = {known.max():.3g}")
    if diff.max() >= 1e-9:
        raise SystemExit("sanity FAILED: own stacker loop does not reproduce explore.stack_cv_score")
    if known.max() > 5e-5:  # the known values are rounded to 4 dp
        raise SystemExit("sanity FAILED: S* scores differ from the known round-2/3 values")
    log("sanity OK")
    return res, P


def select(scores: dict, names) -> dict:
    """Step 1 of the pre-registered rule, and the compatible combination to test in step 2 (if any)."""
    mean = lambda n: float(np.mean(scores[n]))
    passes = {}
    for n in names:
        ok = E.beats(scores[n], scores["C"])
        if n in ("M1", "M2"):  # must also beat the same code with k=1 (M2: amendment 1)
            ok = ok and E.beats(scores[n], scores[f"{n}-k1"])
        passes[n] = bool(ok)
    passing = [n for n in names if passes[n]]
    out = {"passes": passes, "passing": passing, "best_single": None, "combo": None, "selected": "C"}
    if passing:
        out["best_single"] = out["selected"] = max(passing, key=mean)
        combo = list(passing)
        if "M1" in combo and "M2" in combo:  # replace vs add: only the higher mean enters the combination
            combo.remove(min(("M1", "M2"), key=mean))
        out["combo"] = combo if len(combo) >= 2 else None
    return out


def resolve_combo(ctx: Context, scores: dict, P: dict, sel: dict) -> dict:
    if sel["combo"]:
        name = "+".join(sel["combo"])
        if name not in scores:
            out = [ctx.score(cfg_of(name), r, name=name) for r in range(E.N_REPEATS)]
            scores[name], P[name] = [o[0] for o in out], [o[1] for o in out]
        sel["combo_name"] = name
        sel["combo_beats_best_single"] = bool(E.beats(scores[name], scores[sel["best_single"]]))
        log(f"  combination {name}: {np.round(scores[name], 4).tolist()} mean={np.mean(scores[name]):.4f}"
            f" vs best single {sel['best_single']}: beats={sel['combo_beats_best_single']}")
        if sel["combo_beats_best_single"]:
            sel["selected"] = name
    return sel


def score_candidates(ctx: Context, names, scores: dict, P: dict) -> list:
    coefs = []
    for name in names:
        log(f"{name}: {asdict(CANDIDATES[name])}")
        out = [ctx.score(CANDIDATES[name], r, keep_coef=name == "M3", name=name) for r in range(E.N_REPEATS)]
        scores[name], P[name] = [o[0] for o in out], [o[1] for o in out]
        if name == "M3":
            coefs = [c for o in out for c in o[2]]
        log(f"  {name}: {np.round(scores[name], 4).tolist()} mean={np.mean(scores[name]):.4f}")
    return coefs


# ----------------------------------------------------------------------------- diagnostics (not used to select)
def describe_route(ctx: Context) -> np.ndarray:
    return KMeans(K_ROUTE, n_init=10, random_state=0).fit_predict(ctx.R)  # whole train, for description only


def bal_in(y, p, mask) -> float:
    return float(T.balanced_acc(y[mask], p[mask]))


def diag_d1(ctx: Context, route: np.ndarray) -> dict:
    names, y = ctx.model_names(), ctx.y
    oofs = [[c[0] for c in ctx.control(r)] for r in range(E.N_REPEATS)]
    spanish = ctx.Z[:, 2] > ctx.Z[:, 1]  # text_stats columns: log1p(n words), English ratio, Spanish ratio
    groups = {f"cluster{c}": route == c for c in range(K_ROUTE)} | {"lang_spanish": spanish, "lang_other": ~spanish}
    out = {}
    for g, mask in groups.items():
        acc = {m: float(np.mean([bal_in(y, oofs[r][i], mask) for r in range(E.N_REPEATS)])) for i, m in enumerate(names)}
        out[g] = {"n": int(mask.sum()), "oof_bal_acc": acc, "ranking": sorted(acc, key=acc.get, reverse=True)}
    rank = lambda keys: len({tuple(out[k]["ranking"]) for k in keys}) == 1
    out["rankings_identical"] = {"clusters": rank([f"cluster{c}" for c in range(K_ROUTE)]),
                                 "language": rank(["lang_spanish", "lang_other"]), "all_groups": rank(list(groups))}
    return out


def diag_d2(ctx: Context, route: np.ndarray, P: dict) -> dict:
    return {name: {f"cluster{c}": float(np.mean([bal_in(ctx.y, p, route == c) for p in ps])) for c in range(K_ROUTE)}
            for name, ps in P.items()}


def diag_d3(ctx: Context, route: np.ndarray, classes: np.ndarray) -> dict:
    y, jazz = ctx.y, int(np.flatnonzero(np.char.find(classes.astype(str), "jazz") >= 0)[0])
    counts = pd.crosstab(route, classes[y])
    per_fold = []
    for r in range(E.N_REPEATS):  # the routing actually used by the experts (same KMeans call, same rows)
        for tr, _ in ctx.run.folds[r]:
            c = KMeans(K_ROUTE, n_init=10, random_state=0).fit(ctx.R[tr]).predict(ctx.R[tr])
            per_fold.append({"sizes": np.bincount(c, minlength=K_ROUTE).tolist(),
                             "jazz": [int(((c == k) & (y[tr] == jazz)).sum()) for k in range(K_ROUTE)]})
    sizes = np.array([f["sizes"] for f in per_fold])
    return {"whole_train": {"sizes": np.bincount(route, minlength=K_ROUTE).tolist(),
                            "class_counts": {f"cluster{c}": counts.loc[c].astype(int).to_dict() for c in counts.index},
                            "nmi_route_vs_genre": float(normalized_mutual_info_score(y, route))},
            "base_folds": {"min_cluster_train_rows": int(sizes.min()),
                           "clusters_below_min_rows": int((sizes < MIN_ROWS).sum()),
                           "min_jazz_in_a_cluster": int(min(min(f["jazz"]) for f in per_fold)),
                           "folds": per_fold}}


def diag_d4(coefs: list) -> dict:
    """Norm of each cluster's deviation block relative to the shared block of the M3 stacker."""
    fits, ratios = [], []
    for c in coefs:
        W, n = c["coef"], c["n_L"]
        shared = np.linalg.norm(W[:, :n])
        rr = [float(np.linalg.norm(W[:, n * (1 + j):n * (2 + j)]) / shared) for j in range(K_ROUTE)]
        ratios += rr
        fits.append({"deviation_over_shared": rr, "train_cluster_sizes": c["train_cluster_sizes"]})
    return {"mean_ratio": float(np.mean(ratios)), "max_ratio": float(np.max(ratios)), "fits": fits} if coefs else {}


# ----------------------------------------------------------------------------- stages
def stage_cpu(groups) -> None:
    log(f"round 4, cpu stage on {E.DEV}; control = {control_label(groups)} (provisional unless round 3 agrees)")
    check_feature_device(groups)
    if device_dependent(groups):
        log(f"  amendment 1: round-3 features {device_dependent(groups)} rebuilt on {E.DEV}; XGBoost on cpu")
    else:
        assert E.DEV == "cpu", f"cpu stage must run with CUDA hidden, got {E.DEV}"
    g = guard(groups)
    feats, ctx, sstar, classes = train_context(groups)
    san, P_c = sanity(ctx, sstar)
    scores, P = {"C": san["control_own_loop"]}, {"C": P_c}
    coefs = score_candidates(ctx, ("M1-k1", "M2-k1", "M1", "M2", "M3", "M4"), scores, P)
    log("selection (CPU part)")
    sel = resolve_combo(ctx, scores, P, select(scores, CPU_SET))
    log(f"  passes {sel['passes']} -> provisional selection: {sel['selected']}")
    log("diagnostics D1-D4 (not used for selection)")
    route = describe_route(ctx)
    diag = {"D1": diag_d1(ctx, route), "D2": diag_d2(ctx, route, P), "D3": diag_d3(ctx, route, classes),
            "D4": diag_d4(coefs)}
    log(f"  D1 rankings identical: {diag['D1']['rankings_identical']}; D3 NMI {diag['D3']['whole_train']['nmi_route_vs_genre']:.3f};"
        f" D4 mean deviation/shared {diag['D4'].get('mean_ratio')}")
    dump(result_path("cpu_results", groups), {
        "round": 4, "stage": "cpu", "device": E.DEV, "control": control_label(groups), "control_groups": list(groups),
        "guard": g, "sanity": san, "round3_features_device": E.DEV if groups else None,
        "round3_device_dependent_groups": device_dependent(groups),
        "config": {"route_features": f"num[:, :{E.N_AUDIO_META}]", "k": K_ROUTE, "min_rows": MIN_ROWS,
                   "xgb": {**T.XGB_PARAMS, "device": "cpu", "n_jobs": XGB_THREADS},
                   "expert_early_stopping": f"inner StratifiedShuffleSplit(1, test_size={INNER_TEST}, random_state=0) "
                                            "of the expert's training rows (ShuffleSplit if a class has <2 rows); "
                                            "refit on all of them with best_iteration+1 rounds",
                   "stacker_C": STACK_C, "candidates": {n: asdict(c) for n, c in CANDIDATES.items()}},
        "repeated_cv": scores, "means": {n: float(np.mean(s)) for n, s in scores.items()},
        "selection_cpu": sel, "diagnostics": diag, "local_expert_fits": ctx.fit_info, "stacker_n_iter": STACK_LOG,
        "seconds": dict(T.TIMINGS)})


def write_loco_reference(components: list[str], value: float) -> dict:
    """outputs/loco_reference.json in the schema transductive.py checks (components, loco_pooled_bal_acc, source)."""
    ref = {"components": list(components), "loco_pooled_bal_acc": float(value), "source": "explore4.py gpu"}
    if LOCO_REFERENCE.exists():
        old = json.loads(LOCO_REFERENCE.read_text(encoding="utf-8"))
        if old.get("components") == ref["components"]:
            if abs(float(old["loco_pooled_bal_acc"]) - ref["loco_pooled_bal_acc"]) > 1e-12:
                raise SystemExit(f"{LOCO_REFERENCE.name} holds {old['loco_pooled_bal_acc']} for these components, "
                                 f"recomputed {value}: the shared LOCO caches changed")
        else:
            log(f"  replacing {LOCO_REFERENCE.name} (was for components {old.get('components')})")
    dump(LOCO_REFERENCE, ref)
    return ref


def stage_gpu(groups) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("gpu stage needs CUDA: M5 trains networks (hours on CPU)")
    cpu = json.loads(result_path("cpu_results", groups).read_text(encoding="utf-8"))
    if cpu["control_groups"] != list(groups):
        raise SystemExit(f"cpu results were computed for control {cpu['control']}, not {control_label(groups)}")
    log(f"round 4, gpu stage; control = {control_label(groups)}")
    guard(groups)
    feats, ctx, _, classes = train_context(groups)
    moe_selftest()  # after the features: it reseeds torch's global RNG
    scores = {k: v for k, v in cpu["repeated_cv"].items()}
    P: dict = {}
    own = [ctx.score(Cfg(), r, name="C")[0] for r in range(E.N_REPEATS)]
    assert np.allclose(own, scores["C"], rtol=0, atol=1e-12), "control score differs from the cpu stage"
    score_candidates(ctx, ("M5",), scores, P)
    sel = resolve_combo(ctx, scores, P, select(scores, ALL_SET))
    log(f"  passes {sel['passes']} -> selection before the LOCO gate: {sel['selected']}")
    route = describe_route(ctx)
    d2_m5 = diag_d2(ctx, route, P)
    final = sel["selected"]
    log("C3 under leave-cluster-out (always: shared loco_* caches and outputs/loco_reference.json)")
    ctx.run.free_gpu()
    cid = KMeans(LOCO_K, n_init=10, random_state=0).fit_predict(ctx.R)  # as explore3.loco_score / transductive.py
    folds = [list(GroupKFold(5).split(np.zeros(len(ctx.y)), ctx.y, cid))]
    lctx = Context("loco", feats, ctx.y, ("valid", "test"), groups, False, folds=folds, stack_groups=cid)
    loco_c = lctx.reference(0)  # = explore3.loco_score = transductive.py T0
    own0 = lctx.score(Cfg(), 0, name="C")[0]
    assert abs(own0 - loco_c) < 1e-9, f"LOCO stacker loop {own0} != round-3 LOCO stacker {loco_c}"
    loco_ref = write_loco_reference(ctx.model_names(), loco_c)
    loco = {"C": loco_c}
    if final != "C":
        log(f"leave-cluster-out gate for {final}")
        loco[final] = lctx.score(cfg_of(final), 0, name=final)[0]
        log(f"  LOCO balanced acc: {loco}")
        if loco[final] < loco["C"]:
            log("  candidate is worse under leave-cluster-out -> keep C3")
            final = "C"
    lctx.run.free_gpu()
    log(f"-> round-4 selection: {final}")
    dump(result_path("gpu_results", groups), {
        "round": 4, "stage": "gpu", "control": control_label(groups), "control_groups": list(groups),
        "repeated_cv": scores, "means": {n: float(np.mean(s)) for n, s in scores.items()}, "selection": sel,
        "loco": loco, "loco_reference": loco_ref, "final_selection": final, "final_cfg": asdict(cfg_of(final)),
        "D2_M5": d2_m5, "local_expert_fits": {**ctx.fit_info, **lctx.fit_info}, "stacker_n_iter": STACK_LOG,
        "moe_selftest": True, "seconds": dict(T.TIMINGS)})


VERDICT_M5K1 = {True: ("MoE 結構有貢獻", "the MoE structure contributes"),
                False: ("增益主要來自多一個 MLP 成員，而非 MoE 閘控",
                        "the gain comes mainly from one more MLP member, not from the MoE gating")}


def stage_ablate_m5k1(groups) -> None:
    """Amendment 4 (post hoc, attribution only): M5 vs the same code with K=1 expert, by the selection rule.
    Never selectable, no held-out; the round-4 selection and `final` are unaffected."""
    out_path = result_path("ablation_m5k1", groups)
    if out_path.exists():
        raise SystemExit(f"{out_path.name} exists: the ablation is reported once (not overwritten)")
    if not torch.cuda.is_available():
        raise SystemExit("ablate_m5k1 needs CUDA: M5-K1 trains networks (hours on CPU)")
    gpu = json.loads(result_path("gpu_results", groups).read_text(encoding="utf-8"))
    if gpu["control_groups"] != list(groups):
        raise SystemExit(f"gpu results are for control {gpu['control']}, not {control_label(groups)}")
    missing = [f"train_r4_moe_r{r}.npz" for r in range(E.N_REPEATS) if not (CACHE / f"train_r4_moe_r{r}.npz").exists()]
    if missing:
        raise SystemExit(f"M5 caches missing {missing}: the ablation compares against the registered M5 run")
    log(f"round 4, amendment-4 ablation M5 vs M5-K1; control = {control_label(groups)}; "
        f"round-4 selection stays {gpu['final_selection']}")
    guard(groups)
    feats, ctx, _, _ = train_context(groups)
    moe_k1_selftest(feats["pool"]["num"].shape[1])  # after the features: it reseeds torch's global RNG
    scores = {"M5": [ctx.score(CANDIDATES["M5"], r, name="M5")[0] for r in range(E.N_REPEATS)]}
    assert np.allclose(scores["M5"], gpu["repeated_cv"]["M5"], rtol=0, atol=1e-12), "M5 differs from the gpu stage"
    scores["M5-K1"] = []
    for r in range(E.N_REPEATS):  # = M5's members with the K=1 module in place of the K=4 one
        members = [c[0] for c in ctx.control(r)] + [ctx.moe(r, n_experts=1)[0]]
        scores["M5-K1"].append(stack_cv(members, ctx.y, ctx.R, ctx.Z, (), ctx.splits(r), label=f"train M5-K1 r{r}")[0])
    ctx.run.free_gpu()
    wins = bool(E.beats(scores["M5"], scores["M5-K1"]))
    zh, en = VERDICT_M5K1[wins]
    for n, s in scores.items():
        log(f"  {n}: {np.round(s, 4).tolist()} mean={np.mean(s):.4f}")
    log(f"  M5 beats M5-K1 (mean higher and >=4/5 repeats): {wins} -> {en}")
    dump(out_path, {"round": 4, "stage": "ablate_m5k1", "amendment": 4, "control": control_label(groups),
                    "control_groups": list(groups), "repeated_cv": scores,
                    "means": {n: float(np.mean(s)) for n, s in scores.items()},
                    "repeats_M5_higher": int((np.array(scores["M5"]) > np.array(scores["M5-K1"])).sum()),
                    "m5_beats_m5k1": wins, "verdict_zh": zh, "verdict_en": en,
                    "round4_selection_unchanged": gpu["final_selection"],
                    "note": "post-hoc attribution only; M5-K1 is never selectable and gets no held-out evaluation",
                    "stacker_n_iter": STACK_LOG, "seconds": dict(T.TIMINGS)})


def mcnemar(ref_ok: np.ndarray, new_ok: np.ndarray) -> dict:
    n01, n10 = int((ref_ok & ~new_ok).sum()), int((~ref_ok & new_ok).sum())
    return {"ref_only_correct": n01, "new_only_correct": n10,
            "p_value": round(float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue), 4) if n01 + n10 else 1.0}


def stage_final(groups, force: bool) -> None:
    results, started = result_path("results", groups), result_path("final_started", groups)
    for path, what in ((results, "results"), (started, "started marker")):
        if path.exists() and not force:
            raise SystemExit(f"{path.name} ({what}) exists: the held-out report runs once (--force overrides, logged)")
    r3_path = OUT / "explore3_results.json"
    if not r3_path.exists():
        raise SystemExit("round 3's held-out report (outputs/explore3_results.json) must come first")
    r3_sel = json.loads(r3_path.read_text(encoding="utf-8"))["summary"]["selected"]
    if r3_sel != control_label(groups):
        raise SystemExit(f"round 3 selected {r3_sel}; rerun cpu/gpu with the matching --control-groups")
    gpu = json.loads(result_path("gpu_results", groups).read_text(encoding="utf-8"))
    if gpu["control_groups"] != list(groups):
        raise SystemExit(f"gpu results are for control {gpu['control']}, not {control_label(groups)}")
    sel = gpu["final_selection"]
    if force:
        log("  --force: running final again although a marker or results file may exist")
    dump(started, {"started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "selected": sel,
                   "control": control_label(groups), "forced": force})  # before any held-out label is read
    log(f"round 4 final report (once): selected {sel}, control {control_label(groups)}")
    splits = {k: T.load_split(k) for k in ("train", "valid", "test")}  # held-out labels: this stage only
    for k in ("valid", "test"):  # cached held-out probabilities were made from the features files' row order
        assert np.array_equal(splits[k]["trackID"].to_numpy(), load_unlabelled(k)["trackID"].to_numpy()), \
            f"{k}: label-merged rows are not in features-file order"
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}
    feats = build_feats(splits["train"], {"valid": splits["valid"], "test": splits["test"]}, "train", groups)
    ctx = Context("train", feats, y["train"], ("valid", "test"), groups, False)
    p = {"C": ctx.heldout(Cfg(), name="C")}
    ref = E.fit_stack(ctx.run, ctx.variant, EXTRA)
    assert all(np.abs(p["C"][k] - ref[k]).max() < 1e-9 for k in ref), "held-out stacker differs from explore.fit_stack"
    if sel != "C":
        p[sel] = ctx.heldout(cfg_of(sel), name=sel)
    res = {}
    for name, pp in p.items():
        res[name] = {"valid_acc": round(accuracy_score(y["valid"], pp["valid"].argmax(1)), 4),
                     "test_acc": round(accuracy_score(y["test"], pp["test"].argmax(1)), 4),
                     "test_macro_f1": round(f1_score(y["test"], pp["test"].argmax(1), average="macro"), 4),
                     "selected": name == sel}
        log(f"  {name:<12s} valid {res[name]['valid_acc']:.4f}  test {res[name]['test_acc']:.4f}"
            f"{'   <- selected' if name == sel else ''}")
    ok = p[sel]["test"].argmax(1) == y["test"]
    v1 = pd.read_csv(OUT / "test_predictions_train.csv")
    assert (v1["trackID"].to_numpy() == splits["test"]["trackID"].to_numpy()).all(), "v1 predictions misaligned"
    ok_v1 = (v1["genre"] == v1["predicted"]).to_numpy()
    summary = {"selected": sel, "control": control_label(groups), "test_ci95": E.ci95(ok),
               "mcnemar_vs_v1": mcnemar(ok_v1, ok), "mcnemar_vs_C3": mcnemar(p["C"]["test"].argmax(1) == y["test"], ok)}
    log(f"  {summary}")
    if sel != "C":  # pre-registered: refit on train+valid only when round 4 changes the model
        log("train+valid refit of the selected model -> test")
        ctx.run.free_gpu()
        pool = pd.concat([splits["train"], splits["valid"]], ignore_index=True)  # same order as rounds 2-3
        feats_tv = build_feats(pool, {"test": splits["test"]}, "tv", groups)
        ctx_tv = Context("tv", feats_tv, le.transform(pool["genre"]), ("test",), groups, False)
        pt = ctx_tv.heldout(cfg_of(sel), name=sel)["test"]
        summary["train_valid_refit"] = {"test_acc": round(accuracy_score(y["test"], pt.argmax(1)), 4),
                                        "test_macro_f1": round(f1_score(y["test"], pt.argmax(1), average="macro"), 4),
                                        "test_ci95": E.ci95(pt.argmax(1) == y["test"])}
        log(f"  {summary['train_valid_refit']}")
    dump(results, {"round": 4, "stage": "final", "forced": force, "held_out": res, "summary": summary,
                   "stacker_n_iter": STACK_LOG, "seconds": dict(T.TIMINGS)})


def stage_smoke(groups) -> None:
    """Guard, sanity, one-fold timing of the experts (no score of any candidate), synthetic checks."""
    assert E.DEV == "cpu", f"smoke must run with CUDA hidden, got {E.DEV}"
    t = {}
    guard(groups)
    t0 = time.time()
    feats, ctx, sstar, _ = train_context(groups)
    t["prepare"] = time.time() - t0
    t0 = time.time()
    sanity(ctx, sstar)
    t["sanity"] = time.time() - t0
    expert_selftest()
    ctx.run._set_text_oof(0)
    tr, va = ctx.run.folds[0][0]
    for k in (1, K_ROUTE):
        info: list = []
        t0 = time.time()
        make_fit_local(ctx.keys, k, info, label=f"smoke k={k} r0")(ctx.run.X, ctx.y, tr, va, ctx.run.evals)
        t[f"local_k{k}_fold"] = time.time() - t0
        log(f"  smoke k={k}: {time.time() - t0:.1f}s; per cluster (train rows, OOF rows, eval rows, served, fit):")
        for c in info[0]["clusters"]:
            log(f"      {c['n_tr']:5d} {c['n_va']:5d} {c['n_eval']} {c['served_by']:<6s} {c['fit']}"
                f" missing={c['missing_classes']}")
    L = T.stack_features([c[0] for c in ctx.control(0)])
    s_tr, s_te = next(ctx.splits(0))
    for gating in ((), ("cluster",), ("fw",), GATINGS):  # fit time only; nothing is scored
        t0 = time.time()
        gate = Gate(gating, ctx.R[s_tr], ctx.Z[s_tr])
        lr = stacker().fit(gate.design(L[s_tr], ctx.R[s_tr], ctx.Z[s_tr]), ctx.y[s_tr])
        lr.predict_proba(gate.design(L[s_te], ctx.R[s_te], ctx.Z[s_te]))
        t[f"stack_fold_{'+'.join(gating) or 'plain'}"] = time.time() - t0
        note_iters(f"smoke fold {'+'.join(gating) or 'plain'} (fit only)", [int(np.max(lr.n_iter_))])
    t0 = time.time()
    KMeans(K_ROUTE, n_init=10, random_state=0).fit(ctx.R[tr])
    t["kmeans_fold"] = time.time() - t0
    moe_selftest(feats["pool"]["num"].shape[1])
    moe_k1_selftest(feats["pool"]["num"].shape[1])
    n = E.N_REPEATS * E.N_FOLDS
    est = {"prepare+guard": t["prepare"], "sanity": t["sanity"],
           "k=1 experts (M1-k1, M2-k1)": n * t["local_k1_fold"], "k=3 experts (M1, M2)": n * t[f"local_k{K_ROUTE}_fold"],
           "stackers M1-k1, M2-k1, M1, M2": 4 * n * t["stack_fold_plain"], "stacker M3": n * t["stack_fold_cluster"],
           "stacker M4": n * t["stack_fold_fw"], "worst-case combination": n * t["stack_fold_cluster+fw"],
           "D1-D3 (k-means per fold + whole train)": (n + 1) * t["kmeans_fold"]}
    log("smoke timings (s): " + ", ".join(f"{k}={v:.2f}" for k, v in t.items()))
    log("estimated full cpu stage (min): " + ", ".join(f"{k}={v / 60:.1f}" for k, v in est.items())
        + f"  -> total ~{sum(est.values()) / 60:.0f} min")


def main():
    args = cli().parse_args()
    groups = parse_groups(args.control_groups)
    E.CACHE.mkdir(parents=True, exist_ok=True)
    {"cpu": lambda: stage_cpu(groups), "gpu": lambda: stage_gpu(groups),
     "final": lambda: stage_final(groups, args.force), "smoke": lambda: stage_smoke(groups),
     "ablate_m5k1": lambda: stage_ablate_m5k1(groups)}[args.command]()


if __name__ == "__main__":
    main()
