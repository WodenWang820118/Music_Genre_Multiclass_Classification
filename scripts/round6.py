"""Round 6 feature-group ablation, following docs/preregistration_round6.md.

Proxy stack S (explore variant F0): text_lr, xgb_audio, mlp, xgb_stack, then an LR
stacker (C=0.05). Thirteen configs, trained on the train pool only. Held-out features
are transformed without labels; valid labels are read only by `valid`, test labels
only by `final`.

  python round6.py selftest
  python round6.py train
  python round6.py valid
  python round6.py final
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import xgboost as xgb
from scipy.stats import binomtest, rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

import explore as E
import train as T

ROOT = T.ROOT
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / "docs" / "preregistration_round6.md"
NUM_COLS = list(T.AUDIO) + list(T.NUM_META)  # 151, the corr95 / raw order
CAT_COLS = list(T.CAT_META)
MEMBERS = ("text_lr", "xgb_audio", "mlp", "xgb_stack")
# Prereg 5.1.2 / 5.1.3. The 1e-12 on the gain is binary-float slack so a true 0.003 is not rejected.
TOL_TEXT_OOF, TOL_MEMBER_BAL, TOL_STACK = 1e-6, 0.01, 0.005
GAIN_MIN = 0.003
S_FILES = {
    "text_lr": "train_text_lr_r{r}.npz",
    "xgb_audio": "train_xgb_audio_r{r}.npz",
    "mlp": "train_mlp_F0_r{r}.npz",
    "xgb_stack": "train_xgb_stack_F0_r{r}.npz",
}
T0 = time.time()
_LOG = None
LABEL_CALLS: list[str] = []
# "disk" reads the round-2 S caches. selftest sets "mirror_full" (no real S cache exists there).
S_SOURCE = "disk"
N_REPEATS = E.N_REPEATS
# Production calls T.make_fit_xgb (n_estimators=4000). selftest replaces this with a small copy.
XGB_FACTORY = T.make_fit_xgb


def _block(offset: int, length: int) -> list[str]:
    # Four repeats of a 31-wide block starting at vect_25. Names are structural labels only.
    return [f"vect_{base + i}" for base in (25, 56, 87, 118) for i in range(offset, offset + length)]


# Prereg section 2. Lists, in column order, not label-informed.
GROUPS: dict[str, list[str]] = {
    "a_tmean": [f"vect_{i}" for i in range(1, 13)],
    "a_tvar": [f"vect_{i}" for i in range(13, 25)],
    "a_spec": _block(0, 4),
    "a_mfcc": _block(4, 13),
    "a_chroma": _block(17, 12),
    "a_csum": _block(29, 2),
    "m_num": ["loudness", "tempo", "duration"],
    "m_cat": ["key", "mode", "time_signature"],
    "t_tags": ["tags"],
    "t_title": ["title"],
}
GROUP_ORDER = list(GROUPS)
NUMERIC_GROUPS = GROUP_ORDER[:8]  # six audio groups + m_num + m_cat
CONFIGS = ["full", *[f"drop_{g}" for g in GROUP_ORDER], "corr95", "tags_mindf10"]
CANDIDATES = CONFIGS[1:]


def _assert_partition() -> None:
    audio = ["a_tmean", "a_tvar", "a_spec", "a_mfcc", "a_chroma", "a_csum"]
    got = [c for g in audio for c in GROUPS[g]]
    if len(got) != len(set(got)) or set(got) != {f"vect_{i}" for i in range(1, 149)}:
        raise AssertionError("a_* groups do not partition vect_1..vect_148")
    if [len(GROUPS[g]) for g in audio] != [12, 12, 16, 52, 48, 8]:
        raise AssertionError("a_* group widths")
    if len(NUM_COLS) != 151 or len(CONFIGS) != 13 or len(CANDIDATES) != 12:
        raise AssertionError("numeric columns or CONFIGS")
    if CONFIGS[0] != "full" or CONFIGS[-2:] != ["corr95", "tags_mindf10"]:
        raise AssertionError("CONFIGS order")
    if CONFIGS[1:-2] != [f"drop_{g}" for g in GROUP_ORDER]:
        raise AssertionError("drop configs")


_assert_partition()


# ----------------------------------------------------------------------------- plumbing
class Paths:
    """Mutable locations. selftest points all three at a temp directory."""

    def __init__(self, data: Path, out: Path, cache: Path):
        self.data = Path(data)
        self.out = Path(out)
        self.cache = Path(cache)


PATHS = Paths(T.DATA, ROOT / "outputs", ROOT / "outputs" / "cache" / "explore")


def log(msg: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


@contextlib.contextmanager
def logging_to(path: Path):
    global _LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a", encoding="utf-8", newline="\n")
    _LOG = handle
    try:
        yield
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        raise
    finally:
        handle.close()
        _LOG = None


@contextlib.contextmanager
def block_label_files(names: tuple[str, ...]):
    """pd.read_csv is the only label entry point. A blocked file name raises."""
    real = pd.read_csv
    banned = set(names)

    def guarded(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path).name in banned:
            raise RuntimeError(f"label firewall: refusing to read {Path(path).name}")
        return real(path, *args, **kwargs)

    pd.read_csv = guarded
    try:
        yield
    finally:
        pd.read_csv = real


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def identity() -> dict:
    return {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT),
            "prereg": "docs/preregistration_round6.md", "prereg_sha256": sha256(PREREG)}


def col_key(name: str):
    if str(name).startswith("vect_"):
        return (0, int(str(name).split("_")[1]))
    return (1, str(name))


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, set):
        return [sanitize(v) for v in sorted(obj, key=col_key)]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return sanitize(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def to_json(obj) -> str:
    return json.dumps(sanitize(obj), indent=2, ensure_ascii=False, allow_nan=False)


def replace_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def dump_failed_result(result) -> Path:
    path = PATHS.out / "round6_results.failed.json"
    replace_file(path, to_json(result))
    return path


def on_cuda() -> bool:
    return T.DEVICE == "cuda"


def free_gpu() -> None:
    if on_cuda():
        torch.cuda.empty_cache()


def table(header: list[str], rows: list[list]) -> list[str]:
    body = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        body.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return body


def r4(x) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.4f}"


# ----------------------------------------------------------------------------- specs
def full_spec() -> dict:
    return {"drop_num": set(), "drop_cat": False, "use_tags": True, "use_title": True, "tags_min_df": 2}


def _as_spec(spec: dict) -> dict:
    return {"drop_num": set(spec["drop_num"]), "drop_cat": bool(spec["drop_cat"]),
            "use_tags": bool(spec["use_tags"]), "use_title": bool(spec["use_title"]),
            "tags_min_df": int(spec["tags_min_df"])}


def spec_to_json(spec: dict) -> dict:
    s = _as_spec(spec)
    return {"drop_num": sorted(s["drop_num"], key=col_key), "drop_cat": s["drop_cat"],
            "use_tags": s["use_tags"], "use_title": s["use_title"], "tags_min_df": s["tags_min_df"]}


def spec_for(name: str, corr_dropped: list[str] | None = None) -> dict:
    """One config, or a union named union_<sorted parts joined by +>."""
    if name == "full":
        return full_spec()
    if name == "tags_mindf10":
        spec = full_spec()
        spec["tags_min_df"] = 10
        return spec
    if name == "corr95":
        if corr_dropped is None:
            raise RuntimeError("corr95 needs the train-pool dropped-column list")
        spec = full_spec()
        spec["drop_num"] = set(corr_dropped)
        return spec
    if name.startswith("drop_"):
        group = name[len("drop_"):]
        if group not in GROUPS:
            raise KeyError(name)
        spec = full_spec()
        if group == "m_cat":
            spec["drop_cat"] = True  # one-hot and the three raw columns, together
        elif group == "t_tags":
            spec["use_tags"] = False
        elif group == "t_title":
            spec["use_title"] = False
        else:
            spec["drop_num"] = set(GROUPS[group])
        return spec
    if name.startswith("union_"):
        parts = name[len("union_"):].split("+")
        return merge_specs([spec_for(part, corr_dropped) for part in parts])
    raise KeyError(name)


class InfeasibleUnion(RuntimeError):
    """A union that leaves no text block (prereg amendment 1: fall back to the best single configuration)."""


def merge_specs(specs: list[dict]) -> dict:
    """Union of drops. tags_min_df is the max. A text channel is kept only if every spec keeps it."""
    out = full_spec()
    out["drop_num"] = set().union(*(set(s["drop_num"]) for s in specs))
    out["drop_cat"] = any(bool(s["drop_cat"]) for s in specs)
    out["use_tags"] = all(bool(s["use_tags"]) for s in specs)
    out["use_title"] = all(bool(s["use_title"]) for s in specs)
    out["tags_min_df"] = max(int(s["tags_min_df"]) for s in specs)
    if not out["use_tags"] and not out["use_title"]:
        raise InfeasibleUnion("union drops both tags and title; at least one text block must remain")
    return out


def union_name(names: list[str]) -> str:
    return "union_" + "+".join(sorted(names))


def fingerprint(member: str, spec: dict) -> str:
    """10 hex chars of sha1. Members with the same inputs share a cache file across configs.

    text_lr depends only on which text channels exist and tags min_df.
    xgb_audio depends only on the kept numeric columns and whether categoricals are dropped.
    mlp and xgb_stack consume the whole spec (xgb_stack's text_oof comes from this spec's text_lr).
    """
    spec = _as_spec(spec)
    if member == "text_lr":
        payload = [spec["use_tags"], spec["use_title"], spec["tags_min_df"]]
    elif member == "xgb_audio":
        kept = sorted(c for c in NUM_COLS if c not in spec["drop_num"])
        payload = [kept, spec["drop_cat"]]
    elif member in ("mlp", "xgb_stack"):
        payload = {"drop_cat": spec["drop_cat"], "drop_num": sorted(spec["drop_num"]),
                   "tags_min_df": spec["tags_min_df"], "use_tags": spec["use_tags"],
                   "use_title": spec["use_title"]}
    else:
        raise ValueError(member)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:10]


def cache_name(tag: str, member: str, fp: str, r: int) -> str:
    # tag "" -> r6_<member>_<fp>_r<r>; tag "loco" -> r6loco_<member>_<fp>_r<r>
    return f"r6{tag}_{member}_{fp}_r{r}"


# ----------------------------------------------------------------------------- features
def fit_tags_vectorizer(tags: pd.Series, min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(tokenizer=T.split_tags, token_pattern=None, lowercase=False,
                           min_df=min_df, sublinear_tf=True).fit(tags)


def fit_title_vectorizer(titles: pd.Series) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                           max_features=8000, sublinear_tf=True).fit(titles.str.lower())


def build_features(pool_df: pd.DataFrame, held_dfs: dict[str, pd.DataFrame], spec: dict) -> dict:
    """Fit every transform on `pool_df` only. Full spec matches T.build_features on num, raw and text.

    n_quantiles=1000 is clipped (with a warning) when the pool has fewer than 1000 rows.
    """
    spec = _as_spec(spec)
    if not spec["use_tags"] and not spec["use_title"]:
        raise RuntimeError("at least one of tags and title must be kept")
    num_cols = [c for c in NUM_COLS if c not in spec["drop_num"]]
    if not num_cols and spec["drop_cat"]:
        raise RuntimeError("spec removes every numeric and categorical column")
    qt = None
    if num_cols:
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
        qt.fit(pool_df[num_cols].to_numpy(np.float64))
    ohe = None
    if not spec["drop_cat"]:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pool_df[CAT_COLS].astype(str))
    tags_vec = fit_tags_vectorizer(pool_df["tags"], spec["tags_min_df"]) if spec["use_tags"] else None
    title_vec = fit_title_vectorizer(pool_df["title"]) if spec["use_title"] else None

    def transform(df: pd.DataFrame) -> dict:
        pieces = []
        if qt is not None:
            pieces.append(qt.transform(df[num_cols].to_numpy(np.float64)))
        if ohe is not None:
            pieces.append(ohe.transform(df[CAT_COLS].astype(str)))
        num = np.hstack(pieces).astype(np.float32)
        raw_cols = list(num_cols) + ([] if spec["drop_cat"] else list(CAT_COLS))
        raw = df[raw_cols].to_numpy(np.float32)
        blocks = []
        tags = title = None
        if tags_vec is not None:
            tags = tags_vec.transform(df["tags"]).astype(np.float32)
            blocks.append(tags)
        if title_vec is not None:
            title = title_vec.transform(df["title"].str.lower()).astype(np.float32)
            blocks.append(title)
        # One block must not go through hstack: some scipy versions drop dimensions or the format.
        text = blocks[0].tocsr() if len(blocks) == 1 else sp.hstack(blocks, format="csr")
        if text.shape[1] == 0:
            raise RuntimeError("text block has no columns")
        out = {"num": num, "raw": raw, "text": text}
        if tags is not None:
            out["tags"] = tags
        if title is not None:
            out["title"] = title
        return out

    feats = {"pool": transform(pool_df)}
    feats.update({k: transform(v) for k, v in held_dfs.items()})
    log(f"features num={feats['pool']['num'].shape[1]} raw={feats['pool']['raw'].shape[1]} "
        f"text={feats['pool']['text'].shape[1]}")
    return feats


def corr95_drop(pool_df: pd.DataFrame) -> list[str]:
    """Greedy |Spearman rho| > 0.95 on the train pool, in NUM_COLS order. No labels.

    Rank each column, then Pearson via np.corrcoef. A non-finite rho is not a correlation.
    """
    ranked = rankdata(pool_df[NUM_COLS].to_numpy(np.float64), axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(ranked, rowvar=False)
    kept: list[int] = []
    dropped: list[str] = []
    for j, name in enumerate(NUM_COLS):
        if kept:
            rel = np.abs(rho[j, kept])
            rel = rel[np.isfinite(rel)]
            if rel.size and float(rel.max()) > 0.95:
                dropped.append(name)
                continue
        kept.append(j)
    return dropped


def load_features(name: str) -> pd.DataFrame:
    """Feature file only. tags/title filled like T.load_split. No labels."""
    df = pd.read_csv(PATHS.data / f"{name}_features.csv", encoding="utf-8")
    df["tags"] = df["tags"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def load_train() -> pd.DataFrame:
    features = load_features("train")
    labels = pd.read_csv(PATHS.data / "train_labels.csv", encoding="utf-8")
    df = features.merge(labels, on="trackID", how="inner", validate="one_to_one")
    if len(df) != len(features) or len(df) != len(labels):
        raise RuntimeError("train: features/labels do not align")
    df["tags"] = df["tags"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def load_labels(name: str, le: LabelEncoder) -> np.ndarray:
    """Called only by valid (name 'valid') and final ('valid' and 'test')."""
    LABEL_CALLS.append(str(name))
    features = pd.read_csv(PATHS.data / f"{name}_features.csv", usecols=["trackID"], encoding="utf-8")
    labels = pd.read_csv(PATHS.data / f"{name}_labels.csv", encoding="utf-8")
    df = features.merge(labels, on="trackID", how="inner", validate="one_to_one")
    if len(df) != len(features) or len(df) != len(labels):
        raise RuntimeError(f"{name}: features/labels do not align")
    return le.transform(df["genre"])


def load_bundle() -> dict:
    train_df = load_train()
    held = {k: load_features(k) for k in ("valid", "test")}
    le = LabelEncoder().fit(train_df["genre"])
    y = le.transform(train_df["genre"])
    return {"train_df": train_df, "held": held, "le": le, "y": y, "folds": repeat_folds(y),
            "classes": le.classes_.tolist()}


# ----------------------------------------------------------------------------- cache and members
def cache_path(name: str) -> Path:
    return PATHS.cache / f"{name}.npz"


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_writing.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, path)


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as handle:
        oof = np.array(handle["oof"])
        ev = {k: np.array(handle[k]) for k in handle.files if k != "oof"}
    return oof, ev


def cached(name: str, fn):
    """Same payload as E.cached: npz with 'oof' plus one key per eval split. Handles are closed."""
    path = cache_path(name)
    if path.exists():
        log(f"  cache {name}")
        return load_npz(path)
    oof, ev = fn()
    save_npz(path, oof=oof, **ev)
    return oof, ev


def load_heldout(name: str) -> dict[str, np.ndarray]:
    path = cache_path(f"r6_heldout_{name}")
    if not path.exists():
        raise RuntimeError(f"missing held-out probabilities: {path.name}")
    with np.load(path, allow_pickle=False) as handle:
        return {k: np.array(handle[k]) for k in ("valid", "test")}


def save_heldout(name: str, probs: dict[str, np.ndarray]) -> None:
    save_npz(cache_path(f"r6_heldout_{name}"), **probs)


def repeat_folds(y: np.ndarray):
    """Same construction as E.repeat_folds, reading this module's N_REPEATS (selftest shrinks it)."""
    rskf = RepeatedStratifiedKFold(n_splits=E.N_FOLDS, n_repeats=N_REPEATS, random_state=42)
    splits = list(rskf.split(np.zeros(len(y)), y))
    return [splits[r * E.N_FOLDS:(r + 1) * E.N_FOLDS] for r in range(N_REPEATS)]


def _cv_cached(name: str, label: str, fit, X, y, evals, fold):
    return cached(name, lambda: T.run_cv(label, fit, X, y, evals, fold))


def _mlp_fit(feats: dict, eval_keys: tuple[str, ...]):
    """One dense block: num hstacked with the text matrix. Caller frees it before the next config."""
    block = {}
    for key in ("pool", *eval_keys):
        frame = feats[key]
        block[key] = torch.tensor(np.hstack([frame["num"], frame["text"].toarray()]).astype(np.float32),
                                  device=E.DEV)
    return E.make_fit_mlp(block, n_seeds=E.MLP_SEEDS), block


def train_members(spec: dict, feats: dict, y: np.ndarray, folds, tag: str,
                  n_repeats: int | None = None) -> dict:
    n_repeats = N_REPEATS if n_repeats is None else n_repeats
    if len(folds) < n_repeats:
        raise RuntimeError(f"need {n_repeats} repeats, got {len(folds)}")
    X = feats["pool"]
    eval_keys = tuple(k for k in ("valid", "test") if k in feats)
    evals = {k: feats[k] for k in eval_keys}
    fit_audio = XGB_FACTORY(("raw",))
    fit_stack = XGB_FACTORY(("raw", "text_oof"))
    fps = {m: fingerprint(m, spec) for m in MEMBERS}
    mlp_needed = any(not cache_path(cache_name(tag, "mlp", fps["mlp"], r)).exists() for r in range(n_repeats))
    mlp_fit = mlp_block = None
    out = {m: [] for m in MEMBERS}
    try:
        if mlp_needed:
            mlp_fit, mlp_block = _mlp_fit(feats, eval_keys)
        for r in range(n_repeats):
            fold = folds[r]
            out["text_lr"].append(_cv_cached(
                cache_name(tag, "text_lr", fps["text_lr"], r), f"text_lr_r{r}", T.fit_text_lr, X, y, evals, fold))
            out["xgb_audio"].append(_cv_cached(
                cache_name(tag, "xgb_audio", fps["xgb_audio"], r), f"xgb_audio_r{r}", fit_audio, X, y, evals, fold))
            if mlp_fit is None and not cache_path(cache_name(tag, "mlp", fps["mlp"], r)).exists():
                mlp_fit, mlp_block = _mlp_fit(feats, eval_keys)
            out["mlp"].append(_cv_cached(
                cache_name(tag, "mlp", fps["mlp"], r), f"mlp_r{r}", mlp_fit, X, y, evals, fold))
            # text_oof is this config's text_lr on the same repeat (E.Runner._set_text_oof).
            oof_text, ev_text = out["text_lr"][r]
            X["text_oof"] = oof_text.astype(np.float32)
            for key in eval_keys:
                evals[key]["text_oof"] = ev_text[key].astype(np.float32)
            out["xgb_stack"].append(_cv_cached(
                cache_name(tag, "xgb_stack", fps["xgb_stack"], r), f"xgb_stack_r{r}", fit_stack, X, y, evals, fold))
        return out
    finally:
        del mlp_fit, mlp_block
        free_gpu()


def fit_heldout(members: dict, y: np.ndarray) -> dict[str, np.ndarray]:
    """E.fit_stack: LR on repeat-averaged OOF; held-out = that stacker on repeat-averaged member probs."""
    n = len(members["text_lr"])
    keys = list(members["text_lr"][0][1].keys())
    oof = [np.mean([members[m][r][0] for r in range(n)], axis=0) for m in MEMBERS]
    ev = {k: [np.mean([members[m][r][1][k] for r in range(n)], axis=0) for m in MEMBERS] for k in keys}
    stacker = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced")
    stacker.fit(T.stack_features(oof), y)
    return {k: stacker.predict_proba(T.stack_features(cols)) for k, cols in ev.items()}


def member_bal_acc(members: dict, y: np.ndarray) -> dict[str, list[float]]:
    n = len(members["text_lr"])
    return {m: [float(T.balanced_acc(y, members[m][r][0])) for r in range(n)] for m in MEMBERS}


def stack_scores(members: dict, y: np.ndarray) -> list[float]:
    n = len(members["text_lr"])
    return [float(E.stack_cv_score([members[m][r][0] for m in MEMBERS], y, r)) for r in range(n)]


def train_one(name: str, spec: dict, bundle: dict, tag: str = "", n_repeats: int | None = None) -> tuple[dict, dict]:
    log(f"config {name}" + (f" [{tag}]" if tag else ""))
    feats = build_features(bundle["train_df"], bundle["held"], spec)
    members = train_members(spec, feats, bundle["y"], bundle["folds"], tag, n_repeats)
    del feats
    scores = stack_scores(members, bundle["y"])
    record = {"spec": spec_to_json(spec), "stack_scores": scores, "stack_mean": float(np.mean(scores)),
              "member_oof_bal_acc": member_bal_acc(members, bundle["y"]),
              "heldout": f"r6_heldout_{name}.npz"}
    if tag == "":
        save_heldout(name, fit_heldout(members, bundle["y"]))
    return record, members


def log_scores(name: str, scores: list[float], full_scores: list[float] | None) -> None:
    show = " ".join(f"{s:.4f}" for s in scores)
    if full_scores is None:
        log(f"{name} stack {show} mean={float(np.mean(scores)):.4f}")
        return
    row = score_row(scores, full_scores)
    log(f"{name} stack {show} mean={row['mean']:.4f} delta={row['delta']:+.4f} wins {row['n_higher']}/{row['n']}")


# ----------------------------------------------------------------------------- rules
def score_row(cand, full) -> dict:
    """Strict pass = higher mean AND every repeat higher (5/5 at the default) AND mean gain >= 0.003.

    rule_4of5 is the earlier rounds' rule (E.beats): higher mean and at least 4 repeats higher. Reported only.
    """
    a = np.asarray(cand, dtype=np.float64)
    b = np.asarray(full, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise RuntimeError("score length mismatch")
    gain = float(a.mean() - b.mean())
    n_higher = int((a > b).sum())
    strict = bool(float(a.mean()) > float(b.mean()) and n_higher == len(a) and gain >= GAIN_MIN - 1e-12)
    four = bool(float(a.mean()) > float(b.mean()) and n_higher >= 4)
    return {"mean": float(a.mean()), "delta": gain, "n_higher": n_higher, "n": int(len(a)),
            "strict_pass": strict, "rule_4of5": four, "scores": [float(x) for x in a]}


def annotate(record: dict, full_scores: list[float]) -> dict:
    row = score_row(record["stack_scores"], full_scores)
    record = dict(record)
    record["delta_mean"] = row["delta"]
    record["wins"] = row["n_higher"]
    record["strict_pass"] = row["strict_pass"]
    record["rule_4of5"] = row["rule_4of5"]
    return record


def select_main(scores: dict[str, list[float]], union_scores_fn) -> dict:
    """Train-only main track. union_scores_fn(passing_names) -> stack scores; called only when two or more pass."""
    full = scores["full"]
    rows = {name: score_row(scores[name], full) for name in CANDIDATES}
    passing = [name for name in CANDIDATES if rows[name]["strict_pass"]]
    four = [name for name in CANDIDATES if rows[name]["rule_4of5"]]
    out = {"rows": rows, "passing": passing, "rule_4of5": four, "union": None}
    if len(passing) == 0:
        out["selected"] = "full"
        out["reason"] = "no configuration passed"
        return out
    if len(passing) == 1:
        out["selected"] = passing[0]
        out["reason"] = "single pass"
        return out
    uname = union_name(passing)
    best = max(passing, key=lambda name: (rows[name]["mean"], -CANDIDATES.index(name)))
    try:
        uscores = [float(x) for x in union_scores_fn(list(passing))]
    except InfeasibleUnion as exc:
        out["union"] = {"name": uname, "infeasible": str(exc), "best_single": best, "adopted": False}
        out["selected"] = best
        out["reason"] = "best single; union infeasible"
        return out
    urow = score_row(uscores, full)
    adopt = bool(urow["strict_pass"] and urow["mean"] >= rows[best]["mean"] - 1e-15)
    out["union"] = {"name": uname, "scores": uscores, "row": urow, "best_single": best, "adopted": adopt}
    out["selected"] = uname if adopt else best
    out["reason"] = "union adopted" if adopt else "best single; union not adopted"
    return out


def select_v(stats: dict[str, dict], union_acc_fn) -> dict:
    """V = {delta valid > 0 and exact McNemar p < 0.05}. union_acc_fn is called only for two or more."""
    passing = [name for name in CANDIDATES if stats[name]["delta"] > 0 and stats[name]["p"] < 0.05]
    out = {"passing": passing, "union": None}
    if len(passing) == 0:
        out["selected"] = "full"
        out["reason"] = "no detectable harmful configuration on valid"
        return out
    if len(passing) == 1:
        out["selected"] = passing[0]
        out["reason"] = "single"
        return out
    uname = union_name(passing)
    best = max(passing, key=lambda name: (stats[name]["acc"], -CANDIDATES.index(name)))
    try:
        uacc = float(union_acc_fn(list(passing)))
    except InfeasibleUnion as exc:
        out["union"] = {"name": uname, "infeasible": str(exc), "best_single": best, "adopted": False}
        out["selected"] = best
        out["reason"] = "best single; union infeasible"
        return out
    adopt = bool(uacc >= stats[best]["acc"])
    out["union"] = {"name": uname, "acc": uacc, "best_single": best, "adopted": adopt}
    out["selected"] = uname if adopt else best
    out["reason"] = "union" if adopt else "best single; union not adopted"
    return out


def mcnemar(y, pred_ref, pred_new) -> dict:
    """Exact McNemar. b = ref only correct, c = new only correct. p = 1 when there is no discordant pair."""
    ref_ok = np.asarray(pred_ref) == np.asarray(y)
    new_ok = np.asarray(pred_new) == np.asarray(y)
    b = int((ref_ok & ~new_ok).sum())
    c = int((~ref_ok & new_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"full_only_correct": b, "candidate_only_correct": c, "p": p}


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, monotone, clipped at 1. Order of the input is preserved."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        raw = min(1.0, (m - rank) * float(p_values[index]))
        running = min(1.0, max(running, raw))
        adjusted[index] = running
    return adjusted


def classify_d(delta_valid: float, delta_test: float, p_valid: float, p_test: float, p_holm: float) -> str:
    # Confirmed is checked first: it is the subset of "a sign" that also clears the Holm gate.
    if delta_valid > 0 and delta_test > 0 and p_holm < 0.05:
        return "確認有害"
    if delta_valid > 0 and delta_test > 0 and (p_valid < 0.05 or p_test < 0.05):
        return "有跡象"
    return "沒有證據"


def argmax_agreement(a, b) -> float:
    return float((np.asarray(a).argmax(1) == np.asarray(b).argmax(1)).mean())


def guard_report(full_members: dict, cached_members: dict, y: np.ndarray) -> dict:
    """Prereg 5.1.2. Raises on failure. Agreement is recorded and is not a gate (it needs no labels)."""
    n = len(full_members["text_lr"])
    if any(len(cached_members[m]) != n for m in MEMBERS):
        raise RuntimeError("guard failed: cached S repeat count does not match full")
    problems = []
    text_diff = []
    for r in range(n):
        a = np.asarray(full_members["text_lr"][r][0])
        b = np.asarray(cached_members["text_lr"][r][0])
        if a.shape != b.shape:
            problems.append(f"text_lr r{r} shape {a.shape} vs {b.shape}")
            text_diff.append(None)
            continue
        diff = float(np.max(np.abs(a - b)))
        text_diff.append(diff)
        if diff > TOL_TEXT_OOF:
            problems.append(f"text_lr r{r} OOF max abs {diff:.3e} > {TOL_TEXT_OOF}")
    bal_full = member_bal_acc(full_members, y)
    bal_cached = member_bal_acc(cached_members, y)
    bal_diff = {}
    for member in ("xgb_audio", "mlp", "xgb_stack"):
        bal_diff[member] = [abs(bal_full[member][r] - bal_cached[member][r]) for r in range(n)]
        for r, diff in enumerate(bal_diff[member]):
            if diff > TOL_MEMBER_BAL:
                problems.append(f"{member} r{r} bal-acc |diff| {diff:.4f} > {TOL_MEMBER_BAL}")
    stack_full = stack_scores(full_members, y)
    stack_cached = stack_scores(cached_members, y)
    stack_diff = [abs(stack_full[r] - stack_cached[r]) for r in range(n)]
    for r, diff in enumerate(stack_diff):
        if diff > TOL_STACK:
            problems.append(f"stack r{r} |diff| {diff:.4f} > {TOL_STACK}")
    held_full = fit_heldout(full_members, y)
    held_cached = fit_heldout(cached_members, y)
    agreement = {}
    for key in ("valid", "test"):
        if key not in held_full or key not in held_cached:
            problems.append(f"missing held-out split {key}")
            continue
        agreement[key] = argmax_agreement(held_full[key], held_cached[key])
    report = {"passed": not problems, "tolerances": {"text_lr_oof": TOL_TEXT_OOF, "member_bal_acc": TOL_MEMBER_BAL,
                                                      "stack": TOL_STACK},
              "text_lr_oof_max_abs": text_diff, "bal_acc_full": bal_full, "bal_acc_cached": bal_cached,
              "bal_acc_abs_diff": bal_diff, "stack_full": stack_full, "stack_cached": stack_cached,
              "stack_abs_diff": stack_diff, "agreement": agreement, "problems": problems}
    if problems:
        raise RuntimeError("guard failed: " + "; ".join(problems))
    return report


def load_cached_s(spec: dict, n_repeats: int) -> dict:
    if S_SOURCE == "mirror_full":
        # selftest has no round-2 cache. Compare full against a reload of the file it just wrote.
        out = {}
        for member in MEMBERS:
            fp = fingerprint(member, spec)
            out[member] = []
            for r in range(n_repeats):
                path = cache_path(cache_name("", member, fp, r))
                if not path.exists():
                    raise RuntimeError(f"guard failed: mirror target missing {path.name}")
                out[member].append(load_npz(path))
        return out
    if S_SOURCE != "disk":
        raise RuntimeError(f"unknown S_SOURCE {S_SOURCE}")
    out = {m: [] for m in MEMBERS}
    missing = []
    for r in range(n_repeats):
        for member, pattern in S_FILES.items():
            path = PATHS.cache / pattern.format(r=r)
            if not path.exists():
                missing.append(path.name)
            else:
                out[member].append(load_npz(path))
    if missing:
        raise RuntimeError("guard failed: cached S files missing: " + ", ".join(missing))
    return out


# ----------------------------------------------------------------------------- adversarial, single-group, LOCO
def adversarial_auc(A, B, model) -> float:
    """Copied from ablation.adversarial_auc. 5-fold AUC of a classifier telling A from B."""
    X = sp.vstack([A, B]).tocsr() if sp.issparse(A) else np.vstack([A, B])
    z = np.r_[np.zeros(A.shape[0]), np.ones(B.shape[0])]
    p = cross_val_predict(model, X, z, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(z, p))


def adv_tree():
    # ablation.section_shift's tree. device follows T.DEVICE; nothing here is hard-coded to cuda.
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.5, device=T.DEVICE, tree_method="hist")


def adv_lin():
    return LogisticRegression(C=1.0, max_iter=3000)


def adversarial_table(train_df: pd.DataFrame, held: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
    """Per-group AUC of train vs valid and train vs test. Numeric groups: XGBoost on raw columns. Text: LR."""
    tags_vec = fit_tags_vectorizer(train_df["tags"], 2)
    title_vec = fit_title_vectorizer(train_df["title"])
    text = {
        "t_tags": {"train": tags_vec.transform(train_df["tags"]).astype(np.float32),
                   **{k: tags_vec.transform(df["tags"]).astype(np.float32) for k, df in held.items()}},
        "t_title": {"train": title_vec.transform(train_df["title"].str.lower()).astype(np.float32),
                    **{k: title_vec.transform(df["title"].str.lower()).astype(np.float32) for k, df in held.items()}},
    }
    out = {target: {} for target in ("valid", "test")}
    for group in GROUP_ORDER:
        for target in ("valid", "test"):
            if group in text:
                score = adversarial_auc(text[group]["train"], text[group][target], adv_lin())
            else:
                cols = GROUPS[group]
                score = adversarial_auc(train_df[cols].to_numpy(np.float32), held[target][cols].to_numpy(np.float32),
                                        adv_tree())
            out[target][group] = float(score)
            log(f"adversarial {group} train-vs-{target} AUC={score:.3f}")
    return out


def tadv_pick(aucs: dict[str, float]) -> str:
    # First maximum wins, which is GROUP_ORDER on a tie.
    group = max(GROUP_ORDER, key=lambda name: aucs[name])
    return f"drop_{group}"


def _rows_feature(df: pd.DataFrame, cols: list[str]) -> dict:
    raw = df[cols].to_numpy(np.float32)
    # run_cv sizes every eval split from e["num"].shape[0]; the tree fit reads "raw" only.
    return {"raw": raw, "num": np.zeros((len(df), 1), np.float32)}


def _text_feature(df: pd.DataFrame, matrix) -> dict:
    return {"text": matrix.tocsr(), "num": np.zeros((matrix.shape[0], 1), np.float32)}


def train_single_groups(bundle: dict) -> dict[str, float]:
    """Repeat 0 only. Eight numeric/categorical XGBoosts and two text LRs. Cache r6_single_<group>_r0."""
    y = bundle["y"]
    fold = bundle["folds"][0]
    held = bundle["held"]
    scores = {}
    tags_vec = fit_tags_vectorizer(bundle["train_df"]["tags"], 2)
    title_vec = fit_title_vectorizer(bundle["train_df"]["title"])
    for group in NUMERIC_GROUPS:
        cols = GROUPS[group]
        frames = {"pool": _rows_feature(bundle["train_df"], cols)}
        frames.update({k: _rows_feature(df, cols) for k, df in held.items()})
        evals = {k: frames[k] for k in ("valid", "test")}
        fit = XGB_FACTORY(("raw",))
        oof, _ev = cached(f"r6_single_{group}_r0",
                          lambda fit=fit, frames=frames, evals=evals, group=group: T.run_cv(
                              f"single_{group}", fit, frames["pool"], y, evals, fold))
        scores[group] = float(T.balanced_acc(y, oof))
        log(f"single {group} OOF bal-acc={scores[group]:.4f}")
    text_fits = {
        "t_tags": (tags_vec, lambda df, vec=tags_vec: vec.transform(df["tags"]).astype(np.float32)),
        "t_title": (title_vec, lambda df, vec=title_vec: vec.transform(df["title"].str.lower()).astype(np.float32)),
    }
    for group, (_vec, transform) in text_fits.items():
        frames = {"pool": _text_feature(bundle["train_df"], transform(bundle["train_df"]))}
        frames.update({k: _text_feature(df, transform(df)) for k, df in held.items()})
        evals = {k: frames[k] for k in ("valid", "test")}
        oof, _ev = cached(f"r6_single_{group}_r0",
                          lambda frames=frames, evals=evals, group=group: T.run_cv(
                              f"single_{group}", T.fit_text_lr, frames["pool"], y, evals, fold))
        scores[group] = float(T.balanced_acc(y, oof))
        log(f"single {group} OOF bal-acc={scores[group]:.4f}")
    return scores


def loco_score(spec: dict, feats: dict, y: np.ndarray, cluster_ids: np.ndarray) -> float:
    """explore3.loco_score: GroupKFold(5) for the base models and for the stacker. Early stopping uses the held-out clusters."""
    folds = [list(GroupKFold(5).split(np.zeros(len(y)), y, cluster_ids))]
    members = train_members(spec, feats, y, folds, tag="loco", n_repeats=1)
    try:
        oofs = [members[m][0][0] for m in MEMBERS]
        pred = cross_val_predict(LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"),
                                 T.stack_features(oofs), y, groups=cluster_ids, cv=GroupKFold(5),
                                 method="predict_proba")
        return float(T.balanced_acc(y, pred))
    finally:
        del members
        free_gpu()


def run_loco(spec_name: str, spec: dict, full_feats: dict, y: np.ndarray, bundle: dict) -> dict:
    width = full_feats["pool"]["num"].shape[1]
    if width < E.N_AUDIO_META:
        raise RuntimeError(f"full num width {width} is below the audio+meta block {E.N_AUDIO_META}")
    cluster_ids = KMeans(10, n_init=10, random_state=0).fit_predict(full_feats["pool"]["num"][:, :E.N_AUDIO_META])
    if len(np.unique(cluster_ids)) < 5:
        raise RuntimeError("LOCO needs at least 5 clusters")
    full_score = loco_score(full_spec(), full_feats, y, cluster_ids)
    sel_feats = build_features(bundle["train_df"], bundle["held"], spec)
    sel_score = loco_score(spec, sel_feats, y, cluster_ids)
    del sel_feats
    log(f"LOCO full={full_score:.4f} {spec_name}={sel_score:.4f}")
    return {"ran": True, "candidate_name": spec_name, "full": full_score, "candidate": sel_score,
            "rejected": bool(sel_score < full_score)}


# ----------------------------------------------------------------------------- stages
def _enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def run_train() -> dict:
    _enable_tf32()
    started = now()
    log(f"train on {T.DEVICE}; N_REPEATS={N_REPEATS}; MLP_SEEDS={E.MLP_SEEDS}; factory={XGB_FACTORY.__name__}")
    bundle = load_bundle()
    corr_dropped = corr95_drop(bundle["train_df"])
    log(f"corr95 drops {len(corr_dropped)} columns")
    specs = {name: spec_for(name, corr_dropped) for name in CONFIGS}
    records = {}
    pub, members = train_one("full", specs["full"], bundle)
    records["full"] = pub
    log_scores("full", pub["stack_scores"], None)
    log("guard: full against cached S")
    cached_s = load_cached_s(specs["full"], N_REPEATS)
    try:
        aa = guard_report(members, cached_s, bundle["y"])
    finally:
        del members, cached_s
    log("guard passed; text_lr max abs "
        + " ".join("none" if d is None else f"{d:.2e}" for d in aa["text_lr_oof_max_abs"])
        + f"; agreement valid {aa['agreement'].get('valid', float('nan')):.4f} "
        + f"test {aa['agreement'].get('test', float('nan')):.4f}")
    for name in CANDIDATES:
        pub, members = train_one(name, specs[name], bundle)
        del members
        records[name] = annotate(pub, records["full"]["stack_scores"])
        log_scores(name, records[name]["stack_scores"], records["full"]["stack_scores"])

    def union_fn(names: list[str]) -> list[float]:
        uname = union_name(names)
        spec = merge_specs([specs[n] for n in names])
        upub, umembers = train_one(uname, spec, bundle)
        del umembers
        records[uname] = annotate(upub, records["full"]["stack_scores"])
        log_scores(uname, records[uname]["stack_scores"], records["full"]["stack_scores"])
        return records[uname]["stack_scores"]

    decision = select_main({n: records[n]["stack_scores"] for n in CONFIGS}, union_fn)
    selected = decision["selected"]
    loco = {"ran": False}
    if selected != "full":
        log(f"LOCO gate for {selected}")
        full_feats = build_features(bundle["train_df"], bundle["held"], specs["full"])
        loco = run_loco(selected, spec_for(selected, corr_dropped), full_feats, bundle["y"], bundle)
        del full_feats
        if loco["rejected"]:
            log(f"LOCO rejects {selected}; main track stays full")
            decision["reason"] = f"rejected by LOCO ({decision['reason']})"
            selected = "full"
        else:
            log(f"LOCO keeps {selected}")
    decision["selected_before_loco"] = decision["selected"]
    decision["selected"] = selected
    decision["loco"] = loco
    log(f"main track = {selected} ({decision['reason']})")
    log("adversarial AUC by group")
    aucs = adversarial_table(bundle["train_df"], bundle["held"])
    tadv = {target: tadv_pick(aucs[target]) for target in ("valid", "test")}
    log(f"T-adv valid={tadv['valid']} test={tadv['test']}")
    log("single-group models, repeat 0")
    single = train_single_groups(bundle)
    union_names = [n for n in records if n.startswith("union_")]
    finished = now()
    return {"stage": "train", "started": started, "finished": finished, **identity(),
            "device": T.DEVICE, "n_repeats": N_REPEATS, "mlp_seeds": E.MLP_SEEDS,
            "xgb_factory": XGB_FACTORY.__name__, "labels_loaded": [],
            "classes": bundle["classes"], "corr95_dropped": corr_dropped,
            "configs": records, "union_names": union_names, "guard": aa, "aa": aa,
            "selection_main": decision, "adversarial_auc": aucs, "tadv": tadv,
            "single_group_oof": single}


def stage_train() -> None:
    PATHS.out.mkdir(parents=True, exist_ok=True)
    PATHS.cache.mkdir(parents=True, exist_ok=True)
    with logging_to(PATHS.out / "round6_log.txt"):
        with block_label_files(("valid_labels.csv", "test_labels.csv")):
            report = run_train()
        replace_file(PATHS.out / "round6_train.json", to_json(report))
        log(f"wrote round6_train.json; main track = {report['selection_main']['selected']}")


def _acc(y, probs) -> float:
    return float(accuracy_score(y, np.asarray(probs).argmax(1)))


def run_valid(train_report: dict) -> dict:
    _enable_tf32()  # a V union trains here; same numeric mode as the train stage
    started_at = now()
    bundle = load_bundle()
    corr_dropped = list(train_report["corr95_dropped"])
    heldout = {name: load_heldout(name) for name in CONFIGS}
    marker = {"started": started_at, **identity(), "train_sha256": sha256(PATHS.out / "round6_train.json")}
    write_new(PATHS.out / "round6_valid.started", to_json(marker))
    log("valid marker written")
    y_valid = load_labels("valid", bundle["le"])
    log("valid labels loaded")
    partial = {"stage": "valid", "started_marker": marker}
    try:
        return _valid_body(partial, train_report, bundle, corr_dropped, heldout, marker, started_at, y_valid)
    except BaseException:
        try:
            replace_file(PATHS.out / "round6_valid.failed.json", to_json(partial))
            log("dumped partial valid result to round6_valid.failed.json")
        except Exception:
            log("could not dump round6_valid.failed.json\n" + traceback.format_exc())
        raise


def _valid_body(partial: dict, train_report: dict, bundle: dict, corr_dropped: list, heldout: dict,
                marker: dict, started_at: str, y_valid: np.ndarray) -> dict:
    full_acc = _acc(y_valid, heldout["full"]["valid"])
    stats = {}
    candidates = {}
    partial.update({"full_valid_acc": full_acc, "candidates": candidates})
    for name in CANDIDATES:
        acc = _acc(y_valid, heldout[name]["valid"])
        cmp_ = mcnemar(y_valid, heldout["full"]["valid"].argmax(1), heldout[name]["valid"].argmax(1))
        stats[name] = {"acc": acc, "delta": acc - full_acc, "p": cmp_["p"]}
        candidates[name] = {"valid_acc": acc, "delta": acc - full_acc, **cmp_}
        log(f"valid {name} acc={acc:.4f} delta={acc - full_acc:+.4f} p={cmp_['p']:.4f}")
    unions = {}

    def union_acc_fn(names: list[str]) -> float:
        uname = union_name(names)
        spec = merge_specs([spec_for(n, corr_dropped) for n in names])
        pub, members = train_one(uname, spec, bundle)
        del members
        probs = load_heldout(uname)
        acc = _acc(y_valid, probs["valid"])
        full_scores = train_report["configs"]["full"]["stack_scores"]
        unions[uname] = annotate({**pub, "valid_acc": acc}, full_scores)
        log_scores(uname, pub["stack_scores"], train_report["configs"]["full"]["stack_scores"])
        log(f"valid {uname} acc={acc:.4f}")
        return acc

    decision = select_v(stats, union_acc_fn)
    for name in CANDIDATES:
        candidates[name]["passes_v"] = name in decision["passing"]
    log(f"V = {decision['selected']} ({decision['reason']})")
    return {"stage": "valid", "started": started_at, "finished": now(), **identity(),
            "started_marker": marker, "labels_loaded": ["valid"], "full_valid_acc": full_acc,
            "candidates": candidates, "selection_v": decision, "unions": unions,
            "union_names": list(unions)}


def stage_valid() -> None:
    train_path = PATHS.out / "round6_train.json"
    if not train_path.exists():
        raise RuntimeError("round6_train.json is missing; run train first")
    marker = PATHS.out / "round6_valid.started"
    if marker.exists():
        raise RuntimeError("round6_valid.started exists; valid stage already started")
    train_report = json.loads(train_path.read_text(encoding="utf-8"))
    with logging_to(PATHS.out / "round6_log.txt"):
        with block_label_files(("test_labels.csv",)):
            report = run_valid(train_report)
        replace_file(PATHS.out / "round6_valid.json", to_json(report))
        log(f"wrote round6_valid.json; V = {report['selection_v']['selected']}")


def _config_names(train_report: dict, valid_report: dict) -> list[str]:
    names = list(CONFIGS)
    for source in (train_report, valid_report):
        for name in source.get("union_names", []):
            if name not in names:
                names.append(name)
    return names


def _train_record(name: str, train_report: dict, valid_report: dict) -> dict | None:
    if name in train_report["configs"]:
        return train_report["configs"][name]
    return valid_report.get("unions", {}).get(name)


def held_block(y_valid, y_test, probs, full_probs) -> dict:
    pred_va = probs["valid"].argmax(1)
    pred_te = probs["test"].argmax(1)
    full_va = full_probs["valid"].argmax(1)
    full_te = full_probs["test"].argmax(1)
    acc_va = float(accuracy_score(y_valid, pred_va))
    acc_te = float(accuracy_score(y_test, pred_te))
    full_va_acc = float(accuracy_score(y_valid, full_va))
    full_te_acc = float(accuracy_score(y_test, full_te))
    return {"valid_acc": acc_va, "test_acc": acc_te,
            "test_macro_f1": float(f1_score(y_test, pred_te, average="macro")),
            "test_ci95": E.ci95(pred_te == y_test),
            "delta_valid": acc_va - full_va_acc, "delta_test": acc_te - full_te_acc,
            "mcnemar_valid": mcnemar(y_valid, full_va, pred_va),
            "mcnemar_test": mcnemar(y_test, full_te, pred_te)}


def spearman_pair(xs, ys) -> dict:
    rho, p = spearmanr(xs, ys)
    rho, p = float(rho), float(p)
    return {"rho": None if not math.isfinite(rho) else rho, "p": None if not math.isfinite(p) else p, "n": len(xs)}


def preload_final(train_report: dict, valid_report: dict) -> dict:
    """Everything the final stage needs that is not a held-out label. Runs before the one-shot marker."""
    names = _config_names(train_report, valid_report)
    return {"le": LabelEncoder().fit(load_train()["genre"]), "names": names,
            "probs": {name: load_heldout(name) for name in names},
            "single_ev": {group: load_npz(cache_path(f"r6_single_{group}_r0"))[1]
                          for group in train_report["single_group_oof"]}}


def assemble_final(base: dict, train_report: dict, valid_report: dict, pre: dict,
                   y_valid: np.ndarray, y_test: np.ndarray) -> dict:
    """Pure: builds the result dict from labels and preloaded probabilities. No file access."""
    result = dict(base)
    names = pre["names"]
    probs = pre["probs"]
    blocks = {name: held_block(y_valid, y_test, probs[name], probs["full"]) for name in names}
    test_p = [blocks[name]["mcnemar_test"]["p"] for name in CANDIDATES]
    holm_p = holm(test_p)
    holm_map = {name: holm_p[i] for i, name in enumerate(CANDIDATES)}
    diagnostic = {}
    for name in CANDIDATES:
        block = blocks[name]
        diagnostic[name] = classify_d(block["delta_valid"], block["delta_test"], block["mcnemar_valid"]["p"],
                                      block["mcnemar_test"]["p"], holm_map[name])
    main_name = train_report["selection_main"]["selected"]
    v_name = valid_report["selection_v"]["selected"]
    main = {"selected": main_name, "loco": train_report["selection_main"].get("loco", {"ran": False})}
    if main_name == "full":
        main["report"] = "full only"
        main["full"] = {"valid_acc": blocks["full"]["valid_acc"], "test_acc": blocks["full"]["test_acc"],
                        "test_macro_f1": blocks["full"]["test_macro_f1"], "test_ci95": blocks["full"]["test_ci95"]}
    else:
        main["report"] = "selected versus full"
        main["comparison"] = {"valid_acc": blocks[main_name]["valid_acc"], "test_acc": blocks[main_name]["test_acc"],
                              "delta_valid": blocks[main_name]["delta_valid"], "delta_test": blocks[main_name]["delta_test"],
                              "mcnemar_valid": blocks[main_name]["mcnemar_valid"],
                              "mcnemar_test": blocks[main_name]["mcnemar_test"],
                              "test_macro_f1": blocks[main_name]["test_macro_f1"],
                              "test_ci95": blocks[main_name]["test_ci95"]}
    route_v = {"selected": v_name, "reason": valid_report["selection_v"]["reason"]}
    if v_name != "full":
        route_v["test_comparison"] = {"test_acc": blocks[v_name]["test_acc"],
                                      "delta_test": blocks[v_name]["delta_test"],
                                      "mcnemar_test": blocks[v_name]["mcnemar_test"]}
    tadv_out = {}
    spearman = {}
    for target, acc_key, delta_key in (("valid", "valid_acc", "delta_valid"), ("test", "test_acc", "delta_test")):
        pick = train_report["tadv"][target]
        tadv_out[target] = {"picked": pick, "full_acc": blocks["full"][acc_key], "picked_acc": blocks[pick][acc_key],
                            "delta": blocks[pick][delta_key],
                            "mcnemar": blocks[pick]["mcnemar_valid" if target == "valid" else "mcnemar_test"]}
        aucs = [train_report["adversarial_auc"][target][g] for g in GROUP_ORDER]
        deltas = [blocks[f"drop_{g}"][delta_key] for g in GROUP_ORDER]
        spearman[target] = spearman_pair(aucs, deltas)
    oracle_name = max(CANDIDATES, key=lambda name: blocks[name]["test_acc"])
    oracle = {"name": oracle_name, "test_acc": blocks[oracle_name]["test_acc"],
              "delta_test": blocks[oracle_name]["delta_test"],
              "note": "post-hoc pick among 12 candidates; not a model score"}
    single = {}
    for group, oof in train_report["single_group_oof"].items():
        ev = pre["single_ev"][group]
        single[group] = {"oof_bal_acc": float(oof), "valid_acc": _acc(y_valid, ev["valid"]),
                         "test_acc": _acc(y_test, ev["test"])}
    train_rows = {}
    for name in names:
        rec = _train_record(name, train_report, valid_report)
        if rec is None:
            continue
        train_rows[name] = {"stack_scores": rec["stack_scores"], "stack_mean": rec["stack_mean"],
                            "delta_mean": rec.get("delta_mean", 0.0 if name == "full" else None),
                            "wins": rec.get("wins"), "strict_pass": rec.get("strict_pass"),
                            "rule_4of5": rec.get("rule_4of5")}
    result.update({"labels_loaded": ["valid", "test"], "finished": now(), "configs": names, "train_cv": train_rows,
                   "heldout": blocks, "holm_test": holm_map, "diagnostic_d": diagnostic, "main": main, "v": route_v,
                   "tadv": tadv_out, "spearman_h3": spearman, "oracle": oracle, "single_group": single,
                   "aa": train_report["aa"], "selection_main": train_report["selection_main"],
                   "selection_v": valid_report["selection_v"], "adversarial_auc": train_report["adversarial_auc"]})
    return result


def dry_run_final(base: dict, train_report: dict, valid_report: dict, pre: dict) -> None:
    """Assemble and render with random labels, so a bookkeeping bug cannot burn the one-shot run. Writes nothing."""
    rng = np.random.default_rng(0)
    k = len(pre["le"].classes_)
    fake_valid = rng.integers(0, k, pre["probs"]["full"]["valid"].shape[0])
    fake_test = rng.integers(0, k, pre["probs"]["full"]["test"].shape[0])
    fake = assemble_final(base, train_report, valid_report, pre, fake_valid, fake_test)
    to_json(fake)
    summary_md(fake)


def stage_final() -> None:
    train_path = PATHS.out / "round6_train.json"
    valid_path = PATHS.out / "round6_valid.json"
    if not train_path.exists():
        raise RuntimeError("round6_train.json is missing; run train first")
    if not valid_path.exists():
        raise RuntimeError("round6_valid.json is missing; run valid first")
    marker_path = PATHS.out / "round6_final.started"
    if marker_path.exists():
        raise RuntimeError("round6_final.started exists; final stage already started")
    train_report = json.loads(train_path.read_text(encoding="utf-8"))
    valid_report = json.loads(valid_path.read_text(encoding="utf-8"))
    with logging_to(PATHS.out / "round6_log.txt"):
        started = {"started": now(), **identity(), "train_sha256": sha256(train_path), "valid_sha256": sha256(valid_path)}
        base = {"stage": "final", "started_marker": started, **identity()}
        with block_label_files(("valid_labels.csv", "test_labels.csv")):
            pre = preload_final(train_report, valid_report)
            dry_run_final(base, train_report, valid_report, pre)
        log("final preload and label-free dry run passed")
        write_new(marker_path, to_json(started))
        log("final marker written")
        box = {"result": dict(base)}
        try:
            y_valid = load_labels("valid", pre["le"])
            y_test = load_labels("test", pre["le"])
            log("test labels loaded")
            result = assemble_final(base, train_report, valid_report, pre, y_valid, y_test)
            box["result"] = result
            text = to_json(result)
            md = summary_md(result)
            replace_file(PATHS.out / "round6_results.json", text)
            replace_file(PATHS.out / "round6_summary.md", md)
            log("wrote round6_results.json and round6_summary.md")
        except BaseException:
            try:
                dump_failed_result(box["result"])
                log("dumped in-memory result to round6_results.failed.json")
            except Exception:
                log("could not dump round6_results.failed.json\n" + traceback.format_exc())
            raise


# ----------------------------------------------------------------------------- summary
def _fmt_scores(scores) -> str:
    if not scores:
        return ""
    return " ".join(f"{float(s):.4f}" for s in scores)


def summary_md(res: dict) -> str:
    lines = ["# 第 6 輪特徵群消融", "",
             f"主路線（訓練集規則，LOCO 之後）：`{res['main']['selected']}`。",
             f"路線 V（valid 標籤用於選擇，其 valid 分數不是留出成績）：`{res['v']['selected']}`。",
             "路線 V、T-adv 與診斷 D 不改變最終模型。", "",
             f"程式 `{res.get('script')}` sha256 `{res.get('script_sha256')}`；"
             f"登記 `{res.get('prereg')}` sha256 `{res.get('prereg_sha256')}`。", ""]
    aa = res.get("aa") or {}
    if aa:
        lines += ["## 守門（A/A）", "",
                  "full 與此輪快取的 S 比較。text_lr 比對 OOF 機率；xgb_audio、mlp、xgb_stack 比對 OOF balanced accuracy；"
                  "stack 比對每個 repeat 的巢狀 CV 分數。argmax 一致率不使用標籤。", ""]
        lines.append(f"- text_lr OOF 最大絕對差：{aa.get('text_lr_oof_max_abs')}")
        lines.append(f"- 成員 balanced accuracy 絕對差：{aa.get('bal_acc_abs_diff')}")
        lines.append(f"- stack 分數絕對差：{aa.get('stack_abs_diff')}")
        agree = aa.get("agreement") or {}
        lines.append(f"- held-out argmax 一致率：valid {r4(agree.get('valid'))}，test {r4(agree.get('test'))}")
        lines.append("")
    lines += ["## 訓練集交叉驗證", "",
              "分數是 stack 的巢狀 CV balanced accuracy。Δ 是相對 full 的平均差。勝場是高於 full 的 repeat 數。",
              "通過主路線須平均較高、每一個 repeat 都較高、且平均增益 ≥ 0.003。4/5 規則只並列、不採用。", ""]
    rows = []
    for name, row in res["train_cv"].items():
        delta = "0.0000" if name == "full" else r4(row.get("delta_mean"))
        wins = "" if row.get("wins") is None else f"{row['wins']}/{len(row['stack_scores'])}"
        flag = lambda v: "" if v is None else ("是" if v else "否")
        rows.append([f"`{name}`", _fmt_scores(row["stack_scores"]), r4(row["stack_mean"]), delta, wins,
                     flag(row.get("strict_pass")), flag(row.get("rule_4of5"))])
    lines += table(["配置", "各 repeat", "平均", "Δ 相對 full", "勝場", "通過主路線規則", "通過 4/5 規則（只並列）"], rows)
    lines.append("")
    loco = res["main"].get("loco") or {}
    if loco.get("ran"):
        kept = "否決，主路線回到 full" if loco.get("rejected") else "保留"
        lines.append(f"LOCO：full {r4(loco.get('full'))}，`{loco.get('candidate_name')}` {r4(loco.get('candidate'))}（{kept}）。")
    else:
        lines.append("LOCO：沒有配置被選中，未執行。")
    lines.append("")
    if res["main"]["selected"] == "full":
        full = res["main"].get("full") or res["heldout"]["full"]
        lines.append(f"主路線維持全部特徵。full 的 valid 準確率 {r4(full['valid_acc'])}，test 準確率 {r4(full['test_acc'])}。")
    else:
        cmp_ = res["main"]["comparison"]
        lines.append(f"主路線 `{res['main']['selected']}` 對 full：valid {r4(cmp_['valid_acc'])}（Δ {r4(cmp_['delta_valid'])}，"
                     f"p {r4(cmp_['mcnemar_valid']['p'])}），test {r4(cmp_['test_acc'])}（Δ {r4(cmp_['delta_test'])}，"
                     f"p {r4(cmp_['mcnemar_test']['p'])}）。")
    lines += ["", "## 留出集", ""]
    rows = []
    for name in res["configs"]:
        block = res["heldout"][name]
        holm_cell = r4(res["holm_test"][name]) if name in res["holm_test"] else ""
        rows.append([f"`{name}`", r4(block["valid_acc"]), r4(block["test_acc"]), r4(block["test_macro_f1"]),
                     str(block["test_ci95"]), r4(block["delta_valid"]), r4(block["delta_test"]),
                     r4(block["mcnemar_test"]["p"]), holm_cell])
    lines += table(["配置", "valid 準確率", "test 準確率", "test macro-F1", "test 95% CI", "Δvalid", "Δtest",
                    "test McNemar p", "Holm p"], rows)
    lines.append("")
    if res["v"]["selected"] == "full":
        lines.append("路線 V = full：valid 上沒有可偵測的有害配置。")
    else:
        cmp_ = res["v"]["test_comparison"]
        lines.append(f"路線 V `{res['v']['selected']}` 對 full 的 test：準確率 {r4(cmp_['test_acc'])}，"
                     f"Δ {r4(cmp_['delta_test'])}，McNemar p {r4(cmp_['mcnemar_test']['p'])}。")
    oracle = res["oracle"]
    lines.append(f"oracle（事後從 12 個候選挑 test 最高者，不可當成模型成績）：`{oracle['name']}`，"
                 f"test {r4(oracle['test_acc'])}，相對 full {r4(oracle['delta_test'])}。"
                 "12 個純雜訊差值的最大值期望約 +2 到 +2.5 個百分點；低於這個幅度沒有意義。")
    lines += ["", "## 診斷 D", "",
              "確認有害 = Δvalid > 0 且 Δtest > 0 且 test 的 Holm p < 0.05。"
              "有跡象 = 兩個 Δ 都為正，且 valid 或 test 至少一個未校正 p < 0.05。其餘 = 沒有證據。"
              "診斷不做選擇。", ""]
    rows = []
    for name in CANDIDATES:
        block = res["heldout"][name]
        rows.append([f"`{name}`", res["diagnostic_d"][name], r4(block["delta_valid"]), r4(block["delta_test"]),
                     r4(block["mcnemar_valid"]["p"]), r4(block["mcnemar_test"]["p"]), r4(res["holm_test"][name])])
    lines += table(["配置", "診斷", "Δvalid", "Δtest", "valid p", "test p", "Holm p"], rows)
    lines += ["", "## T-adv", "",
              "每個 target 在讀標籤之前選定 adversarial AUC 最高的群，對應已訓練的 drop 配置。"
              "Spearman 是 10 個群的 AUC 與「移除後 target 準確率差」的相關，只做描述。", ""]
    rows = []
    for target in ("valid", "test"):
        for group in GROUP_ORDER:
            rows.append([target, f"`{group}`", r4(res["adversarial_auc"][target][group]),
                         r4(res["heldout"][f"drop_{group}"]["delta_valid" if target == "valid" else "delta_test"])])
    lines += table(["目標", "群", "adversarial AUC", "移除後 Δ準確率"], rows)
    lines.append("")
    for target in ("valid", "test"):
        item = res["tadv"][target]
        rho = res["spearman_h3"][target]
        lines.append(f"- {target}：選 `{item['picked']}`，準確率 {r4(item['picked_acc'])}，full {r4(item['full_acc'])}，"
                     f"Δ {r4(item['delta'])}，McNemar p {r4(item['mcnemar']['p'])}。"
                     f"Spearman ρ {r4(rho['rho'])}（p {r4(rho['p'])}，n={rho['n']}）。")
    lines += ["", "## 單群模型", "",
              "只用該群、只用 repeat 0。OOF 是 balanced accuracy；valid / test 是準確率。描述哪一群在訓練集有資訊。", ""]
    rows = []
    for group in GROUP_ORDER:
        item = res["single_group"][group]
        rows.append([f"`{group}`", r4(item["oof_bal_acc"]), r4(item["valid_acc"]), r4(item["test_acc"])])
    lines += table(["群", "OOF balanced accuracy", "valid 準確率", "test 準確率"], rows)
    lines.append("")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- selftest
def check(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"selftest failed: {msg}")


def expect_raise(fn, text: str) -> None:
    try:
        fn()
    except Exception as exc:
        if text not in str(exc):
            raise RuntimeError(f"selftest failed: {exc!r} does not contain {text!r}") from exc
        return
    raise RuntimeError(f"selftest failed: expected an error containing {text!r}")


def make_fit_xgb_small(keys, params=None, seed=0):
    """selftest stand-in for T.make_fit_xgb. Same objective, weights and device; far fewer trees.

    A GroupKFold split on the tiny synthetic pool can omit a class. One extra row per missing class,
    with negligible weight, keeps predict_proba at n_classes wide. The production factory is untouched,
    and this branch does not run when the training fold already contains every class.
    """
    params = {**T.XGB_PARAMS, **(params or {})}

    def matrix(d):
        return np.hstack([d[k] for k in keys])

    def fit(X, y, tr, va, evals):
        xm = matrix(X)
        ytr = np.asarray(y[tr])
        xtr = xm[tr]
        wtr = compute_sample_weight("balanced", ytr)
        n_cls = int(np.max(y)) + 1
        missing = [c for c in range(n_cls) if c not in set(np.unique(ytr).tolist())]
        if missing:
            xtr = np.vstack([xtr, np.repeat(xtr[:1], len(missing), axis=0)])
            ytr = np.concatenate([ytr, np.asarray(missing, dtype=ytr.dtype)])
            wtr = np.concatenate([wtr, np.full(len(missing), 1e-6)])
        clf = xgb.XGBClassifier(objective="multi:softprob", n_estimators=25, tree_method="hist",
                                device=T.DEVICE, early_stopping_rounds=5, eval_metric="mlogloss",
                                n_jobs=1, random_state=seed, **params)
        clf.fit(xtr, ytr, sample_weight=wtr, eval_set=[(xm[va], y[va])],
                sample_weight_eval_set=[compute_sample_weight("balanced", y[va])], verbose=False)
        return clf.predict_proba(xm[va]), {k: clf.predict_proba(matrix(e)) for k, e in evals.items()}

    return fit


def train_mlp_short(*args, **kwargs):
    """selftest wrapper: same optimiser and early stopping, two epochs. Calls the original, not T.train_mlp."""
    kwargs["max_epochs"] = 2
    kwargs["patience"] = 1
    return _ORIG_TRAIN_MLP(*args, **kwargs)


def _safe_class_weight(class_weight, *, classes, y):
    """selftest only. A leave-cluster-out fold can omit a class; give it one stand-in row so the weight is finite.

    When every class is already present this is exactly T's original function.
    """
    y_arr = np.asarray(y)
    class_arr = np.asarray(classes)
    missing = [c for c in class_arr.tolist() if c not in set(y_arr.tolist())]
    if missing:
        y_arr = np.concatenate([y_arr, np.asarray(missing, dtype=y_arr.dtype)])
    return _ORIG_CLASS_WEIGHT(class_weight, classes=class_arr, y=y_arr)


_ORIG_TRAIN_MLP = T.train_mlp
_ORIG_CLASS_WEIGHT = T.compute_class_weight


def _fake_probs(rng, n, k, y_idx=None):
    logits = rng.normal(size=(n, k))
    if y_idx is not None:
        logits[np.arange(n), y_idx] += 1.5
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _fake_members():
    rng = np.random.default_rng(1)
    k, n = 8, 80
    y = np.tile(np.arange(k), n // k)
    members = {}
    for _i, member in enumerate(MEMBERS):
        members[member] = [(_fake_probs(rng, n, k, y),
                            {"valid": _fake_probs(rng, 24, k), "test": _fake_probs(rng, 24, k)})]
    return y, members


def _clone_members(members):
    return {m: [(o.copy(), {k: v.copy() for k, v in ev.items()}) for o, ev in runs] for m, runs in members.items()}


def _write_synthetic(data_dir: Path) -> None:
    rng = np.random.default_rng(0)
    classes = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel")
    columns = (["trackID", "title", "tags", "loudness", "tempo", "time_signature", "key", "mode", "duration"]
               + [f"vect_{i}" for i in range(1, 149)])

    def one_split(n: int, id0: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        y = np.repeat(np.arange(8), n // 8)
        y = y[rng.permutation(n)]
        rows = []
        for i, genre_i in enumerate(y):
            genre_i = int(genre_i)
            rec = {"trackID": id0 + i,
                   "title": f"{'live' if i % 2 == 0 else 'studio'} genre{genre_i} song",
                   "tags": ", ".join(["the", "song", "music", "love", "night", "heart", "time", "dream",
                                      f"genre{genre_i}", f"rare{id0 + i}"]),
                   "loudness": float(genre_i) + float(rng.normal(0, 0.1)),
                   "tempo": 80.0 + float(rng.normal(0, 5)) + genre_i,
                   "time_signature": int(3 + (genre_i % 3)),
                   "key": int(genre_i % 12),
                   "mode": int(genre_i % 2),
                   "duration": 200.0 + float(rng.normal(0, 5))}
            for j in range(1, 149):
                rec[f"vect_{j}"] = float(rng.normal())
            rec["vect_1"] = float(genre_i) * 3 + float(rng.normal(0, 0.05))
            rec["vect_29"] = float(genre_i) * 2 + float(rng.normal(0, 0.05))
            rec["vect_148"] = rec["vect_147"]  # exact duplicate: corr95 must drop the later column
            rows.append(rec)
        frame = pd.DataFrame(rows)[columns]
        labels = pd.DataFrame({"trackID": frame["trackID"], "genre": [classes[int(g)] for g in y]})
        return frame, labels

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, n, id0 in (("train", 400, 1), ("valid", 80, 10001), ("test", 80, 20001)):
        features, labels = one_split(n, id0)
        features.to_csv(data_dir / f"{name}_features.csv", index=False, encoding="utf-8")
        labels.to_csv(data_dir / f"{name}_labels.csv", index=False, encoding="utf-8")


def _selftest_rules() -> None:
    _assert_partition()
    got_holm = holm([0.01, 0.04, 0.03, 0.20])
    # 4*0.01, then max with 3*0.03, then max with 2*0.04, then 1*0.20, mapped back to input order.
    for got, exp in zip(got_holm, (0.04, 0.09, 0.09, 0.20)):
        check(abs(got - exp) < 1e-12, f"holm hand example {got_holm}")
    check(all(abs(a - 1.0) < 1e-12 for a in holm([0.4, 0.4, 0.4])), "holm clips at 1")
    check(holm([]) == [], "holm empty")
    y = np.zeros(11, dtype=int)
    pred_full = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1])
    pred_new = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    got = mcnemar(y, pred_full, pred_new)
    check(got["full_only_correct"] == 1 and got["candidate_only_correct"] == 8, "mcnemar counts")
    check(abs(got["p"] - 20 / 512) < 1e-12, f"mcnemar p {got['p']}")
    both = mcnemar(y, pred_full, pred_full)
    check(both["full_only_correct"] == 0 and both["candidate_only_correct"] == 0 and both["p"] == 1.0, "mcnemar empty")
    check(classify_d(0.01, 0.01, 0.01, 0.01, 0.04) == "確認有害", "D confirmed")
    check(classify_d(0.01, 0.01, 0.04, 0.20, 0.20) == "有跡象", "D hint from valid")
    check(classify_d(0.01, 0.01, 0.20, 0.04, 0.10) == "有跡象", "D hint from test")
    check(classify_d(0.01, -0.01, 0.01, 0.01, 0.01) == "沒有證據", "D opposite sign")
    check(classify_d(0.01, 0.01, 0.20, 0.20, 0.20) == "沒有證據", "D not significant")
    base = [0.50, 0.50, 0.50, 0.50, 0.50]
    no_gain = [0.502, 0.502, 0.502, 0.502, 0.502]
    four = [0.51, 0.51, 0.51, 0.51, 0.49]
    one = [0.51, 0.51, 0.51, 0.51, 0.51]
    two_a = [0.52, 0.52, 0.52, 0.52, 0.52]
    two_b = [0.505, 0.505, 0.505, 0.505, 0.505]
    check(not score_row(no_gain, base)["strict_pass"] and score_row(no_gain, base)["rule_4of5"], "gain below 0.003")
    check(not score_row(four, base)["strict_pass"] and score_row(four, base)["rule_4of5"], "4/5 is not a pass")
    check(score_row(one, base)["strict_pass"], "5/5 with gain passes")
    check(score_row(list(np.asarray(base) + 0.003), base)["strict_pass"], "gain of exactly 0.003 passes")

    def boom(_names):
        raise RuntimeError("union should not be trained")

    scores = {n: list(base) for n in CONFIGS}
    scores["drop_a_tmean"] = no_gain
    none = select_main(scores, boom)
    check(none["selected"] == "full" and none["passing"] == [] and "drop_a_tmean" in none["rule_4of5"],
          "no strict pass; 4/5 still reported")
    scores["drop_a_chroma"] = one
    one_dec = select_main(scores, boom)
    check(one_dec["selected"] == "drop_a_chroma" and one_dec["union"] is None, "one pass")
    scores["drop_a_mfcc"] = two_a
    scores["drop_a_chroma"] = two_b
    calls = []

    def union_good(names):
        calls.append(list(names))
        return [0.53, 0.53, 0.53, 0.53, 0.53]

    adopted = select_main(scores, union_good)
    check(adopted["selected"] == union_name(["drop_a_mfcc", "drop_a_chroma"]) and adopted["union"]["adopted"],
          "two pass adopts union")
    # Passing names follow CANDIDATES, where drop_a_mfcc precedes drop_a_chroma.
    check(calls and calls[0] == ["drop_a_mfcc", "drop_a_chroma"], "union callback sees passing names")

    def union_weak(_names):
        return [0.49, 0.49, 0.49, 0.49, 0.49]

    rejected = select_main(scores, union_weak)
    check(rejected["selected"] == "drop_a_mfcc" and not rejected["union"]["adopted"], "union fails; best single")

    def union_mid(_names):
        return [0.51, 0.51, 0.51, 0.51, 0.51]

    mid = select_main(scores, union_mid)
    check(mid["selected"] == "drop_a_mfcc" and mid["union"]["row"]["strict_pass"] and not mid["union"]["adopted"],
          "union below the best single")
    v_stats = {n: {"acc": 0.50, "delta": 0.0, "p": 0.5} for n in CANDIDATES}
    v_none = select_v(v_stats, boom)
    check(v_none["selected"] == "full", "V empty")
    v_stats["drop_t_title"] = {"acc": 0.55, "delta": 0.05, "p": 0.04}
    v_one = select_v(v_stats, boom)
    check(v_one["selected"] == "drop_t_title", "V single")
    v_stats["drop_t_title"] = {"acc": 0.55, "delta": 0.05, "p": 0.05}
    check(select_v(v_stats, boom)["selected"] == "full", "V p = 0.05 does not pass")
    v_stats["drop_t_title"] = {"acc": 0.55, "delta": 0.0, "p": 0.01}
    check(select_v(v_stats, boom)["selected"] == "full", "V delta = 0 does not pass")
    v_stats["drop_t_title"] = {"acc": 0.55, "delta": 0.05, "p": 0.04}
    v_stats["corr95"] = {"acc": 0.60, "delta": 0.10, "p": 0.01}
    check(select_v(v_stats, lambda _n: 0.70)["selected"].startswith("union_"), "V adopts the union")
    check(select_v(v_stats, lambda _n: 0.58)["selected"] == "corr95", "V keeps the best single")
    check(select_v(v_stats, lambda _n: 0.60)["selected"].startswith("union_"), "V union ties the best single")
    merged = merge_specs([spec_for("drop_a_tmean"), spec_for("tags_mindf10"), spec_for("drop_t_title")])
    check(merged["tags_min_df"] == 10 and not merged["use_title"] and merged["use_tags"] and "vect_1" in merged["drop_num"],
          "merge specs")
    check(union_name(["tags_mindf10", "drop_a_tmean"]) == "union_drop_a_tmean+tags_mindf10", "union name")
    check(spec_for("union_drop_a_tmean+tags_mindf10")["tags_min_df"] == 10, "union spec_for")
    cat = spec_for("drop_m_cat")
    check(cat["drop_cat"] and not cat["drop_num"], "drop m_cat")
    check(spec_for("drop_m_num")["drop_num"] == {"loudness", "tempo", "duration"}, "drop m_num")
    check(not spec_for("drop_t_tags")["use_tags"] and spec_for("drop_t_tags")["use_title"], "drop tags")
    full, chroma, title = full_spec(), spec_for("drop_a_chroma"), spec_for("drop_t_title")
    check(fingerprint("text_lr", chroma) == fingerprint("text_lr", full), "shared text_lr fingerprint")
    check(fingerprint("xgb_audio", title) == fingerprint("xgb_audio", full), "shared xgb_audio fingerprint")
    check(fingerprint("text_lr", title) != fingerprint("text_lr", full), "title drop changes text_lr")
    check(fingerprint("xgb_audio", chroma) != fingerprint("xgb_audio", full), "chroma drop changes xgb_audio")
    check(fingerprint("mlp", full) == fingerprint("xgb_stack", full), "mlp and xgb_stack hash the whole spec")
    check(len(fingerprint("mlp", full)) == 10 and fingerprint("text_lr", spec_for("tags_mindf10")) != fingerprint("text_lr", full),
          "fingerprint width and min_df")
    y_g, members = _fake_members()
    report = guard_report(members, _clone_members(members), y_g)
    check(report["passed"] and report["agreement"]["valid"] == 1.0 and report["agreement"]["test"] == 1.0, "guard equal")
    bad = _clone_members(members)
    bad["text_lr"][0][0][0, 0] += 1e-3
    expect_raise(lambda: guard_report(members, bad, y_g), "text_lr")
    bad = _clone_members(members)
    bad["xgb_audio"][0][0][:] = 0
    bad["xgb_audio"][0][0][:, 0] = 1
    expect_raise(lambda: guard_report(members, bad, y_g), "xgb_audio")


def _selftest_features() -> None:
    bundle = load_bundle()
    ours = build_features(bundle["train_df"], bundle["held"], full_spec())
    theirs = T.build_features(bundle["train_df"], bundle["held"])
    for split in ("pool", "valid", "test"):
        for key in ("num", "raw"):
            a, b = ours[split][key], theirs[split][key]
            check(a.shape == b.shape and np.array_equal(a, b), f"full {split} {key} differs from T.build_features")
        a = ours[split]["text"].toarray()
        b = theirs[split]["text"].toarray()
        check(a.shape == b.shape and np.array_equal(a, b), f"full {split} text differs from T.build_features")
    dropped = corr95_drop(bundle["train_df"])
    check("vect_148" in dropped, f"planted duplicate was not dropped: {dropped[:8]}")
    chroma = build_features(bundle["train_df"], bundle["held"], spec_for("drop_a_chroma"))
    check(chroma["pool"]["num"].shape[1] == ours["pool"]["num"].shape[1] - 48, "drop chroma num width")
    check(chroma["pool"]["raw"].shape[1] == ours["pool"]["raw"].shape[1] - 48, "drop chroma raw width")
    check(np.array_equal(chroma["pool"]["text"].toarray(), ours["pool"]["text"].toarray()), "drop chroma keeps text")
    title = build_features(bundle["train_df"], bundle["held"], spec_for("drop_t_title"))
    check(np.array_equal(title["pool"]["num"], ours["pool"]["num"]), "drop title keeps num")
    check(np.array_equal(title["pool"]["raw"], ours["pool"]["raw"]), "drop title keeps raw")
    check(title["pool"]["text"].shape[1] == ours["pool"]["tags"].shape[1], "drop title text is the tags block")
    check(np.array_equal(title["pool"]["text"].toarray(), ours["pool"]["tags"].toarray()), "drop title text values")
    tags = build_features(bundle["train_df"], bundle["held"], spec_for("drop_t_tags"))
    check(tags["pool"]["text"].shape[1] == ours["pool"]["title"].shape[1], "drop tags text is the title block")
    cat = build_features(bundle["train_df"], bundle["held"], spec_for("drop_m_cat"))
    check(cat["pool"]["raw"].shape[1] == ours["pool"]["raw"].shape[1] - 3, "drop m_cat raw width")
    check(cat["pool"]["num"].shape[1] < ours["pool"]["num"].shape[1], "drop m_cat removes the one-hot")
    mind = build_features(bundle["train_df"], bundle["held"], spec_for("tags_mindf10"))
    check(mind["pool"]["tags"].shape[1] <= ours["pool"]["tags"].shape[1], "min_df=10 does not grow the vocab")
    check(np.array_equal(mind["pool"]["num"], ours["pool"]["num"]), "min_df keeps num")
    corr = build_features(bundle["train_df"], bundle["held"], spec_for("corr95", dropped))
    check(corr["pool"]["raw"].shape[1] == ours["pool"]["raw"].shape[1] - len(dropped), "corr95 raw width")
    num_only = build_features(bundle["train_df"], bundle["held"], spec_for("drop_m_num"))
    check(num_only["pool"]["raw"].shape[1] == ours["pool"]["raw"].shape[1] - 3, "drop m_num raw width")


def _selftest_protected() -> None:
    def bad(box):
        box["result"]["answer"] = 1
        raise RuntimeError("boom-unit")

    box = {"result": {"stage": "final"}}
    try:
        bad(box)
        raise RuntimeError("selftest failed: protected path did not raise")
    except RuntimeError as exc:
        check("boom-unit" in str(exc), "protected re-raises")
        path = dump_failed_result(box["result"])
        check(json.loads(path.read_text(encoding="utf-8"))["answer"] == 1, "failed json contents")


def stage_selftest() -> None:
    global N_REPEATS, XGB_FACTORY, S_SOURCE
    log("selftest (synthetic; no project cache and no project outputs)")
    _selftest_rules()
    tmp = Path(tempfile.mkdtemp(prefix="round6_selftest_"))
    PATHS.data = tmp / "data"
    PATHS.out = tmp / "out"
    PATHS.cache = tmp / "cache"
    real_out = (ROOT / "outputs").resolve()
    real_cache = (ROOT / "outputs" / "cache" / "explore").resolve()
    check(PATHS.out.resolve() != real_out, "selftest must not use the real output directory")
    check(PATHS.cache.resolve() != real_cache, "selftest must not use the real cache")
    _write_synthetic(PATHS.data)
    _selftest_features()
    _selftest_protected()
    N_REPEATS = 1
    E.N_REPEATS = 1
    E.MLP_SEEDS = 1
    XGB_FACTORY = make_fit_xgb_small
    S_SOURCE = "mirror_full"
    T.train_mlp = train_mlp_short
    T.compute_class_weight = _safe_class_weight
    LABEL_CALLS.clear()
    stage_train()
    check(LABEL_CALLS == [], f"train called load_labels: {LABEL_CALLS}")
    full_fp_text = fingerprint("text_lr", full_spec())
    chroma_fp_text = fingerprint("text_lr", spec_for("drop_a_chroma"))
    check(cache_path(cache_name("", "text_lr", full_fp_text, 0)) == cache_path(cache_name("", "text_lr", chroma_fp_text, 0)),
          "text_lr cache path")
    check(cache_path(cache_name("", "text_lr", full_fp_text, 0)).exists(), "text_lr cache exists")
    full_fp_xgb = fingerprint("xgb_audio", full_spec())
    check(full_fp_xgb == fingerprint("xgb_audio", spec_for("drop_t_title")), "xgb_audio fp")
    check(cache_path(cache_name("", "xgb_audio", full_fp_xgb, 0)).exists(), "xgb_audio cache exists")
    train_report = json.loads((PATHS.out / "round6_train.json").read_text(encoding="utf-8"))
    check(train_report["guard"]["passed"] is True, "e2e guard")
    check(train_report["labels_loaded"] == [], "train json labels")
    check(set(train_report["adversarial_auc"]["valid"]) == set(GROUP_ORDER), "adv groups valid")
    check(set(train_report["adversarial_auc"]["test"]) == set(GROUP_ORDER), "adv groups test")
    check(train_report["tadv"]["valid"].startswith("drop_") and train_report["tadv"]["test"].startswith("drop_"), "tadv")
    check(len(train_report["single_group_oof"]) == 10, "single-group count")
    check("vect_148" in train_report["corr95_dropped"], "corr95 recorded")
    calls_after_train = list(LABEL_CALLS)
    stage_valid()
    check(LABEL_CALLS == calls_after_train + ["valid"], f"valid label calls {LABEL_CALLS}")
    valid_report = json.loads((PATHS.out / "round6_valid.json").read_text(encoding="utf-8"))
    check(set(valid_report["candidates"]) == set(CANDIDATES), "12 candidates")
    stage_final()
    check("test" in LABEL_CALLS and LABEL_CALLS[-2:] == ["valid", "test"], f"final label calls {LABEL_CALLS}")
    results = json.loads((PATHS.out / "round6_results.json").read_text(encoding="utf-8"))
    summary = (PATHS.out / "round6_summary.md").read_text(encoding="utf-8")
    check(len(results["holm_test"]) == 12, "holm over 12")
    check(set(results["diagnostic_d"].values()) <= {"確認有害", "有跡象", "沒有證據"}, "D labels")
    for phrase in ("訓練集交叉驗證", "留出集", "診斷 D", "T-adv", "單群模型"):
        check(phrase in summary, f"summary missing {phrase}")
    log_text = (PATHS.out / "round6_log.txt").read_text(encoding="utf-8")
    check(log_text.index("valid marker written") < log_text.index("valid labels loaded"), "valid marker before labels")
    check(log_text.index("final marker written") < log_text.index("test labels loaded"), "final marker before test labels")
    alt_train = json.loads(json.dumps(train_report))
    alt_valid = json.loads(json.dumps(valid_report))
    alt_train["selection_main"]["selected"] = "drop_a_chroma"
    alt_train["selection_main"]["loco"] = {"ran": True, "candidate_name": "drop_a_chroma", "full": 0.6,
                                           "candidate": 0.61, "rejected": False}
    alt_valid["selection_v"]["selected"] = "drop_t_title"
    alt_valid["selection_v"]["reason"] = "single"
    with block_label_files(("valid_labels.csv", "test_labels.csv")):
        pre = preload_final(alt_train, alt_valid)
        dry_run_final({"stage": "final", **identity()}, alt_train, alt_valid, pre)
    rng = np.random.default_rng(1)
    alt = assemble_final({"stage": "final", **identity()}, alt_train, alt_valid, pre,
                         rng.integers(0, 8, pre["probs"]["full"]["valid"].shape[0]),
                         rng.integers(0, 8, pre["probs"]["full"]["test"].shape[0]))
    alt_md = summary_md(alt)
    check("主路線 `drop_a_chroma` 對 full" in alt_md and "路線 V `drop_t_title`" in alt_md, "alt summary branches")
    check("sha256" in alt_md and "通過 4/5 規則" in alt_md, "summary sha and rule columns")
    json.loads(to_json(alt))
    check(log_text.index("final preload and label-free dry run passed") < log_text.index("final marker written"),
          "dry run before the final marker")
    try:
        merge_specs([spec_for("drop_t_tags"), spec_for("drop_t_title")])
        raise RuntimeError("selftest failed: infeasible union did not raise")
    except InfeasibleUnion:
        pass
    sc = {name: [0.50] * 5 for name in CONFIGS}
    sc["drop_t_tags"] = [0.52] * 5
    sc["drop_t_title"] = [0.51] * 5

    def _union_scores(names):
        merge_specs([spec_for(part) for part in names])
        return [0.9] * 5

    picked = select_main(sc, _union_scores)
    check(picked["selected"] == "drop_t_tags" and picked["union"]["adopted"] is False
          and "infeasible" in picked["union"], "main: infeasible union falls back to best single")
    st = {name: {"acc": 0.5, "delta": 0.0, "p": 1.0} for name in CANDIDATES}
    st["drop_t_tags"] = {"acc": 0.60, "delta": 0.10, "p": 0.001}
    st["drop_t_title"] = {"acc": 0.62, "delta": 0.12, "p": 0.001}

    def _union_acc(names):
        merge_specs([spec_for(part) for part in names])
        return 0.99

    picked_v = select_v(st, _union_acc)
    check(picked_v["selected"] == "drop_t_title" and "infeasible" in picked_v["union"],
          "V: infeasible union falls back to best single")
    calls = list(LABEL_CALLS)
    expect_raise(stage_valid, "started")
    expect_raise(stage_final, "started")
    check(LABEL_CALLS == calls, "refused reruns must not load labels")
    print("SELFTEST OK", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Round 6 feature-group ablation (docs/preregistration_round6.md)")
    parser.add_argument("command", choices=("selftest", "train", "valid", "final"))
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    {"selftest": stage_selftest, "train": stage_train, "valid": stage_valid, "final": stage_final}[args.command]()


if __name__ == "__main__":
    main()
