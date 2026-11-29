"""Pre-registered C5 title ablation: selftest | check | cv | final | refit.

Selection uses train CV and an audio LOCO gate only. Held-out labels are
opened only after an exclusive marker and a complete label-free dry run.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

import explore as E
import explore3 as E3
import explore4 as E4
import train as T
import tune
from round6 import (block_label_files, mcnemar, r4, replace_file, sanitize,
                    sha256, table, to_json, write_new)

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / "docs" / "preregistration_round6b.md"
PREFIX = {"N1": "nt", "N2": "na"}
WRITE_PREFIXES = ("nt_", "na_", "ntloco_", "naloco_", "nttv_", "natv_")
NAMES = ("text_lr", "xgb_audio", "mlp_r3_qemb", "xgb_stack_r3_qemb", "tabm", "tabpfn", "moe")
REPEATS, C = 5, 0.01
# Full precision reference from tune_selection.json, never the rounded 0.6334.
LOCO_C5 = 0.6333574757090836
T0 = time.time()
_LOG = None


@dataclass
class Paths:
    out: Path = ROOT / "outputs"
    cache: Path = ROOT / "outputs" / "cache" / "explore"


PATHS = Paths()


def output(name: str) -> Path:
    return PATHS.out / f"round6b_{name}"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def identity() -> dict:
    return {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT),
            "prereg": "docs/preregistration_round6b.md", "prereg_sha256": sha256(PREREG)}


def require(ok, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def log(message: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f} min] {message}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


@contextlib.contextmanager
def logging_to():
    global _LOG
    PATHS.out.mkdir(parents=True, exist_ok=True)
    with output("log.txt").open("a", encoding="utf-8", newline="\n") as handle:
        _LOG = handle
        try:
            yield
        except BaseException:
            log("FAILED\n" + traceback.format_exc())
            raise
        finally:
            _LOG = None


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path: Path) -> dict:
    require(path.is_file(), f"required read-only cache missing: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_member(name: str):
    z = read_npz(PATHS.cache / f"{name}.npz")
    return z.pop("oof"), z


@contextlib.contextmanager
def cache_policy(training: bool):
    """Guard every inherited model cache call; old names can never be written.

    Feature caches are read with closed handles. NLTK's existing corpus is used
    directly, because explore.stopword_lists otherwise invokes a downloader.
    """
    def cached(name, compute):
        path = PATHS.cache / f"{name}.npz"
        if path.exists():
            return load_member(name)
        require(training and name.startswith(WRITE_PREFIXES),
                f"cache miss forbidden here (no training/old cache writes): {name}")
        # Assert before compute, and use exclusive creation after compute too.
        require(path.parent.resolve() == PATHS.cache.resolve(), "cache path escaped its directory")
        assert name.startswith(WRITE_PREFIXES) and not path.exists()
        oof, ev = compute()
        PATHS.cache.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first: an interrupted write must not leave a truncated file that a
        # later run would take for a cache hit.
        tmp = path.with_name(f"{path.stem}_writing.npz")
        with tmp.open("wb") as handle:
            np.savez(handle, oof=oof, **ev)
        require(not path.exists(), f"cache file appeared during training: {path.name}")
        os.replace(tmp, path)
        return oof, ev

    def embeddings(pool, dfs, tag):
        require(tag in ("train", "tv"), "feature caches require original pool tag")
        return read_npz(PATHS.cache / f"emb_{tag}.npz")

    def song(name):
        return read_npz(PATHS.cache / f"r3_{name}.npz")

    def stopwords():
        import nltk
        from nltk.corpus import stopwords as corpus
        directory = str(PATHS.cache / "nltk_data")
        old = list(nltk.data.path)
        try:
            nltk.data.path.insert(0, directory)
            return set(corpus.words("english")), set(corpus.words("spanish"))
        finally:
            nltk.data.path[:] = old

    bindings = [(E, "cached", cached), (E, "embeddings", embeddings),
                (E4, "r3_song", song), (E, "stopword_lists", stopwords)]
    saved = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, replacement in bindings:
            setattr(module, name, replacement)
        yield
    finally:
        for module, name, original in saved:
            setattr(module, name, original)


def strip_title(feats: dict, variant: str, qemb_song=None) -> dict:
    """Replace text/SVD in place; optionally replace Qwen with tags-half PCA.

    An injected song mapping may already have a 'pool', for synthetic tests.
    Otherwise presence of valid as an evaluation split identifies train; tv has
    only test, and its pool is train followed by valid, exactly as build_feats.
    """
    require(variant in PREFIX, f"unknown variant {variant}")
    for d in feats.values():
        d["text"] = d["tags"].tocsr()
    svd = TruncatedSVD(64, random_state=0).fit(feats["pool"]["text"])
    svd_sc = StandardScaler().fit(svd.transform(feats["pool"]["text"]))
    for d in feats.values():
        d["svd"] = svd_sc.transform(svd.transform(d["text"])).astype(np.float32)
    if variant == "N2":
        a = E4.r3_song("qemb") if qemb_song is None else qemb_song
        for x in a.values():
            require(x.ndim == 2 and x.shape[1] == 2048, "Qwen cache must have 2048 columns")
        pool = a.get("pool")
        if pool is None:
            pool = a["train"] if "valid" in feats else np.vstack([a["train"], a["valid"]])
        song = {"pool": pool[:, :1024], **{k: a[k][:, :1024] for k in feats if k != "pool"}}
        require(len(pool) == len(feats["pool"]["num"]), "Qwen pool rows misaligned")
        # add_round3_subset implements the exact float32 conversion/scaler order.
        E4.add_round3_subset(feats, {"qemb": song}, ("qemb",))
    return feats


def variant_feats(feats: dict, variant: str) -> dict:
    # Runners mutate each split with text_oof. Isolate the dictionaries, while
    # keeping immutable input arrays shared rather than duplicating dense data.
    return strip_title({k: {n: x for n, x in d.items() if n != "text_oof"}
                        for k, d in feats.items()}, variant)


def assert_features(base: dict, candidate: dict, variant: str) -> None:
    for k, d in candidate.items():
        b = base[k]
        require(d["text"].shape == b["tags"].shape and (d["text"] != b["tags"]).nnz == 0,
                f"{variant}/{k}: text must equal tags TF-IDF")
        for key in b:
            if key in ("text", "svd", "text_oof", "qemb_raw", "qemb_std"):
                continue
            same = ((d[key] != b[key]).nnz == 0 if sp.issparse(b[key])
                    else np.array_equal(d[key], b[key]))
            require(same, f"{variant}/{k}: unexpectedly changed {key}")
        require(d["svd"].shape == (len(d["num"]), 64), "SVD width must be 64")
        for key in ("qemb_raw", "qemb_std"):
            require(d[key].shape == (len(d["num"]), 64), "Qwen PCA width must be 64")
            equal = np.array_equal(d[key], b[key])
            require(equal if variant == "N1" else not equal, f"{variant}/{k}: wrong Qwen transform")


def settings() -> dict:
    sel = read_json(PATHS.out / "tune_selection.json")
    f = sel["final"]
    require(f["C"] == C and not f["is_c4"], "expected C5 with C=0.01")
    require({m: s["tid"] for m, s in f["swaps"].items()} ==
            {"xgb_audio": "t12", "tabm": "t03", "moe": "t09"}, "unexpected C5 swaps")
    require(abs(sel["loco"]["tuned"] - LOCO_C5) <= 1e-9, "unexpected C5 LOCO reference")
    return sel


def c5_members(ctx, swaps: dict):
    base = tune.c4_members(ctx)
    out = []
    for r, mem in enumerate(base):
        replacements = {m: tune.tuned_cv(ctx, m, s["hp"], s["tid"], r)
                        for m, s in swaps.items()}
        # Keep tuple results for held-out reporting, and use tune.swapped for
        # the registered C5 OOF construction and order check.
        expected = tune.swapped(mem, {m: v[0] for m, v in replacements.items()})
        for m, v in replacements.items():
            mem[tune.POS[m]] = v
        require(all(np.array_equal(v[0], o) for v, o in zip(mem, expected)), "C5 member order differs")
        out.append(mem)
    return out


def c5_guards():
    sel = settings()
    # cache_policy(False) is nested even in cv: no original model may train.
    with cache_policy(False):
        feats, ctx, classes = tune.train_ctx()
        require(ctx.n_rep == REPEATS, "C5 must have five repeats")
        mem = c5_members(ctx, sel["final"]["swaps"])
        scores = [tune.stack_score([v[0] for v in m], ctx.y, r, C) for r, m in enumerate(mem)]
        require(np.allclose(scores, sel["final"]["train_cv_scores"], rtol=0, atol=1e-9),
                "C5 train CV no longer reproduces its selection")
        cid = KMeans(E4.LOCO_K, n_init=10, random_state=0).fit_predict(ctx.R)
        folds = [list(GroupKFold(5).split(np.zeros(len(ctx.y)), ctx.y, cid))]
        lc = E4.Context("loco", feats, ctx.y, ("valid", "test"), ("qemb",), True,
                        folds=folds, stack_groups=cid)
        lm = c5_members(lc, sel["final"]["swaps"])[0]
        loco = tune.loco_score([v[0] for v in lm], ctx.y, cid, C)
        require(abs(loco - sel["loco"]["tuned"]) <= 1e-9, "C5 LOCO no longer reproduces its selection")
    log(f"C5 guards PASS: CV {scores}; LOCO {loco:.12f}")
    return sel, feats, ctx, classes, mem, scores, cid, folds


def new_context(variant, feats, y, base="train", folds=None, cid=None):
    tag = PREFIX[variant] + {"train": "", "loco": "loco", "tv": "tv"}[base]
    require(tag + "_" in WRITE_PREFIXES, "context would write a pre-existing round's tag")
    return E4.Context(tag, feats, y, ("test",) if base == "tv" else ("valid", "test"),
                      ("qemb",), False, folds=folds, stack_groups=cid)


def train_members(ctx, swaps, base="train", shared=None, common_only=False):
    """All Runner fits, release, all TabM fits, all MoE fits, release.

    shared supplies N1 results for N2's four identical-input members. N2 still
    computes its own text_lr through xgb_stack's _set_text_oof side effect.
    common_only builds just N1's shared members when only N2 needs fitting.
    """
    require(ctx.tag + "_" in WRITE_PREFIXES, "training requires a new tag")
    tune._G.clear()
    torch.cuda.empty_cache()
    result = [[None] * 7 for _ in range(ctx.n_rep)]
    if shared is not None:
        # N2's xgb_stack reads its text_oof through Runner._set_text_oof -> run.text_lr. Bind that to N1's
        # result so N2 uses the very same text_lr (prereg section 3) and writes no text_lr cache of its own.
        ctx.run.text_lr = lambda r: shared[r][0]
    try:
        # Fail before any training if the mandatory unchanged audio cache lacks a repeat.
        for r, mem in enumerate(result):
            mem[1] = load_member(f"{base}_hp_xgb_audio_{swaps['xgb_audio']['tid']}_r{r}")
        for r, mem in enumerate(result):
            mem[0] = ctx.run.text_lr(r) if shared is None else shared[r][0]
            if not common_only:
                mem[2] = ctx.run.mlp(("qemb",), r)
                mem[3] = ctx.run.xgb_stack(("qemb",), r)
            mem[5] = ctx.run.tabpfn(r) if shared is None else shared[r][5]
        ctx.run.free_gpu()
        for member, pos in (("tabm", 4), ("moe", 6)):
            s = swaps[member]
            for r, mem in enumerate(result):
                mem[pos] = (tune.tuned_cv(ctx, member, s["hp"], s["tid"], r)
                            if shared is None else shared[r][pos])
        return result
    finally:
        ctx.run.free_gpu()
        tune._G.clear()
        torch.cuda.empty_cache()


def score_row(scores, c5_scores):
    a, b = np.asarray(scores, float), np.asarray(c5_scores, float)
    require(a.shape == b.shape == (REPEATS,) and np.isfinite(a).all() and np.isfinite(b).all(),
            "selection requires five finite scores per model")
    higher = int((a > b).sum())
    return {"scores": a.tolist(), "mean": float(a.mean()), "delta": float(a.mean() - b.mean()),
            "repeats_higher": higher, "passes": bool(a.mean() > b.mean() and higher >= 4)}


def decide(c5_scores, scores_by_variant, loco_fn) -> dict:
    """Pure selection; the callback is evaluated only along the LOCO gate path."""
    rows = {v: score_row(scores_by_variant[v], c5_scores) for v in PREFIX}
    passing = [v for v in PREFIX if rows[v]["passes"]]
    passing.sort(key=lambda v: -rows[v]["mean"])  # stable: exact ties prefer N1
    loco = {}
    for v in passing:
        value = float(loco_fn(v))
        require(np.isfinite(value), "LOCO callback returned a nonfinite score")
        loco[v] = value
        if value >= LOCO_C5:
            return {"selected": v, "adopted": True, "reason": "通過 train CV 與 LOCO 關卡",
                    "cv": rows, "loco": loco}
    return {"selected": "C5", "adopted": False,
            "reason": "沒有候選通過 train CV" if not passing else "通過 CV 的候選均未通過 LOCO",
            "cv": rows, "loco": loco}


def single_scores(members, y):
    return {name: [float(T.balanced_acc(y, m[i][0])) for m in members]
            for i, name in enumerate(NAMES)}


def stage_check():
    with block_label_files(("valid_labels.csv", "test_labels.csv")), cache_policy(False):
        _, feats, _, _, _, _, _, _ = c5_guards()
        for v in PREFIX:
            assert_features(feats, variant_feats(feats, v), v)
        log("CHECK PASS: C5 train CV/LOCO and N1/N2 feature guards; no held-out labels")


def stage_cv():
    require(torch.cuda.is_available() and E.DEV == "cuda", "cv requires CUDA; CPU training is forbidden")
    require(not output("final.started").exists() and not output("results.json").exists(),
            "cv cannot change selection after final has started")
    started = now()
    with block_label_files(("valid_labels.csv", "test_labels.csv")), cache_policy(True):
        sel, feats, c5, _, baseline, scores5, cid, folds = c5_guards()
        variants, contexts, members, scores = {}, {}, {}, {"C5": scores5}
        for v in PREFIX:
            variants[v] = variant_feats(feats, v)
            assert_features(feats, variants[v], v)
            ctx = contexts[v] = new_context(v, variants[v], c5.y)
            require(np.array_equal(ctx.R, c5.R), "audio routing changed after stripping title")
            members[v] = train_members(ctx, sel["final"]["swaps"], shared=members.get("N1"))
            scores[v] = [tune.stack_score([a[0] for a in m], c5.y, r, C)
                         for r, m in enumerate(members[v])]
            row = score_row(scores[v], scores5)
            log(f"{v}: repeats {scores[v]}; mean {row['mean']:.9f}; delta {row['delta']:+.9f}; "
                f"higher {row['repeats_higher']}/5; pass {row['passes']}")
        loco_members = {}

        def loco_fn(v):
            # N2's LOCO path needs N1's shared members even when N1 was not
            # selected; this does not evaluate N1's LOCO stack score/gate.
            def get_members(w, common_only=False):
                if w not in loco_members or (not common_only and loco_members[w][0][2] is None):
                    shared = get_members("N1", common_only=True) if w == "N2" else None
                    ctx = new_context(w, variants[w], c5.y, "loco", folds, cid)
                    require(np.array_equal(ctx.R, c5.R), "LOCO audio routing changed")
                    loco_members[w] = train_members(ctx, sel["final"]["swaps"], "loco", shared,
                                                    common_only=common_only)
                return loco_members[w]
            value = tune.loco_score([a[0] for a in get_members(v)[0]], c5.y, cid, C)
            log(f"{v} LOCO {value:.12f}; C5 {LOCO_C5:.12f}")
            return value

        dec = decide(scores5, scores, loco_fn)
        member_table = {"C5": single_scores(baseline, c5.y),
                        **{v: single_scores(m, c5.y) for v, m in members.items()}}
        for model, singles in member_table.items():
            for name, values in singles.items():
                log(f"{model} single OOF {name}: {values}")
        result = {"stage": "cv", **identity(), "started": started, "finished": now(),
                  "C": C, "swaps": sel["final"]["swaps"], "scores": scores,
                  "member_oof": member_table, "loco": {"C5": LOCO_C5, **dec["loco"]},
                  "decision": dec, "tune_selection_sha256": sha256(PATHS.out / "tune_selection.json")}
        replace_file(output("selection.json"), to_json(result))
        log(f"selection: {dec['selected']}; {dec['reason']}")


def cached_variant_members(v, base="train"):
    """Read every member directly: final can never reach a fit function."""
    suffix = {"train": "", "tv": "tv", "loco": "loco"}[base]
    tag, shared = PREFIX[v] + suffix, PREFIX["N1"] + suffix
    repeats = 1 if base == "loco" else REPEATS
    out = []
    for r in range(repeats):
        own = lambda stem: load_member(f"{tag}_{stem}_r{r}")
        same = lambda stem: load_member(f"{shared}_{stem}_r{r}")
        text = same("text_lr")
        out.append([text, load_member(f"{base}_hp_xgb_audio_t12_r{r}"),
                    own("mlp_r3_qemb"), own("xgb_stack_r3_qemb"),
                    same("hp_tabm_t03"), same("tabpfn"), same("hp_moe_t09")])
    return out


def stack_probs(members, y, eval_keys):
    oof = [np.mean([m[i][0] for m in members], axis=0) for i in range(7)]
    stacker = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(T.stack_features(oof), y)
    return {k: stacker.predict_proba(T.stack_features(
        [np.mean([m[i][1][k] for m in members], axis=0) for i in range(7)])) for k in eval_keys}


def metrics(probs, labels):
    pred = probs.argmax(1)
    return {"acc": round(float(accuracy_score(labels, pred)), 4),
            "macro_f1": round(float(f1_score(labels, pred, average="macro")), 4),
            "ci95": E.ci95(pred == labels)}


def assemble(selection, probs, labels, recorded, head) -> dict:
    """Pure held-out assembly. Selection is copied, never changed by labels."""
    res = {**head, "stage": "final", "selection": copy.deepcopy(selection),
           "decision": copy.deepcopy(selection["decision"]), "held_out": {},
           "note": "valid 自第 5 輪起不是乾淨的留出集；本輪選擇僅依 train CV 與 LOCO。"}
    h = res["held_out"]
    for v in ("C5", "N1", "N2"):
        vm, tm = metrics(probs[v]["valid"], labels["valid"]), metrics(probs[v]["test"], labels["test"])
        h[v] = {"valid_acc": vm["acc"], "test_acc": tm["acc"], "test_macro_f1": tm["macro_f1"],
                "test_ci95": tm["ci95"], "valid_ci95": vm["ci95"]}
        if v != "C5":
            h[v]["mcnemar_vs_C5"] = {k: mcnemar(labels[k], probs["C5"][k].argmax(1), probs[v][k].argmax(1))
                                       for k in ("valid", "test")}
    res["c5_recorded"] = recorded
    res["c5_matches_record"] = {k: h["C5"][f"{k}_acc"] == round(float(recorded[f"{k}_acc"]), 4)
                                for k in ("valid", "test")}
    res["c5_matches_preregistered_4dp"] = {"valid": h["C5"]["valid_acc"] == 0.6711,
                                            "test": h["C5"]["test_acc"] == 0.5421}
    res["per_song"] = {v: {k: p.argmax(1) for k, p in pp.items()} for v, pp in probs.items()}
    return res


def render_summary(res) -> str:
    sel = res["selection"]
    dec = res["decision"]
    lines = ["# 第 6 輪 b：移除 C5 的歌名特徵", "",
             f"預註冊 sha256：`{res['prereg_sha256']}`；程式 sha256：`{res['script_sha256']}`。", "",
             "## 訓練集交叉驗證", ""]
    rows = []
    for v in ("C5", "N1", "N2"):
        row = score_row(sel["scores"][v], sel["scores"]["C5"])
        rows.append([v, *map(r4, row["scores"]), r4(row["mean"]), r4(row["delta"]),
                     f"{row['repeats_higher']}/5" if v != "C5" else "—",
                     ("通過" if row["passes"] else "未通過") if v != "C5" else "基準"])
    lines += table(["模型", "r1", "r2", "r3", "r4", "r5", "平均", "相對 C5", "較高 repeats", "CV 規則"], rows)
    lines += ["", "## 各成員單模型 OOF balanced accuracy", ""]
    lines += table(["模型", "成員", "r1", "r2", "r3", "r4", "r5", "平均"],
                   [[v, m, *map(r4, s), r4(np.mean(s))]
                    for v, mm in sel["member_oof"].items() for m, s in mm.items()])
    lines += ["", "## LOCO 與決策", ""]
    lines += table(["模型", "LOCO", "關卡"],
                   [[v, r4(sel["loco"].get(v)), "基準" if v == "C5" else
                     ("未評分" if v not in sel["loco"] else
                      "通過" if sel["loco"][v] >= sel["loco"]["C5"] else "未通過")]
                    for v in ("C5", "N1", "N2")])
    lines += ["", f"最終選擇：`{dec['selected']}`；{dec['reason']}。" +
              ("主路線更新為 C6。" if dec["adopted"] else "主路線維持 C5。"), "",
              "## 留出集（只評分一次）", "", res["note"], ""]
    lines += table(["模型", "valid accuracy", "test accuracy", "test macro-F1", "test CI95"],
                   [[v, r4(h["valid_acc"]), r4(h["test_acc"]), r4(h["test_macro_f1"]),
                     f"[{r4(h['test_ci95'][0])}, {r4(h['test_ci95'][1])}]"]
                    for v, h in res["held_out"].items()])
    lines += ["", "Exact McNemar：參考模型為 C5；所有登記候選均報告。", ""]
    lines += table(["候選", "資料集", "僅 C5 正確", "僅候選正確", "exact p"],
                   [[v, k, m["full_only_correct"], m["candidate_only_correct"], r4(m["p"])]
                    for v in PREFIX for k, m in res["held_out"][v]["mcnemar_vs_C5"].items()])
    lines += ["", f"C5 準確率是否重現既有紀錄（四位小數）：{res['c5_matches_record']}。", ""]
    return "\n".join(lines)


def refuse_existing(*names):
    for name in names:
        require(not output(name).exists(), f"{output(name).name} exists; this stage runs once")


def checked_selection():
    sel = read_json(output("selection.json"))
    ident = identity()
    for key in ("prereg_sha256", "script_sha256"):
        require(sel[key] == ident[key], f"selection {key} differs; rerun cv before final")
    require(sel["tune_selection_sha256"] == sha256(PATHS.out / "tune_selection.json"), "C5 selection changed")
    require(sel["C"] == C and sel["swaps"] == settings()["final"]["swaps"], "C5 settings changed")
    return sel


def fake_labels(probs, seed=42):
    rng = np.random.default_rng(seed)
    return {k: rng.integers(0, a.shape[1], len(a)) for k, a in probs.items()}


def stage_final():
    refuse_existing("final.started", "results.json", "summary.md")
    with block_label_files(("valid_labels.csv", "test_labels.csv")), cache_policy(False):
        sel = checked_selection()
        _, ctx, classes = tune.train_ctx()
        probs = {"C5": tune.heldout_probs(ctx, sel["swaps"], C)}
        # Before the marker: the cached fits must be the ones the selection was made on.
        again = {"C5": [tune.stack_score([a[0] for a in m], ctx.y, r, C)
                        for r, m in enumerate(c5_members(ctx, sel["swaps"]))]}
        for v in PREFIX:
            members = cached_variant_members(v)
            again[v] = [tune.stack_score([a[0] for a in m], ctx.y, r, C) for r, m in enumerate(members)]
            probs[v] = stack_probs(members, ctx.y, ("valid", "test"))
        for v, scores in again.items():
            require(np.allclose(scores, sel["scores"][v], rtol=0, atol=1e-9),
                    f"{v}: train CV scores of the selection are not reproduced from the cache")
        tune_held = read_json(PATHS.out / "tune_results.json")["held_out"]
        require(np.array_equal(probs["C5"]["test"].argmax(1), np.asarray(tune_held["per_song_test"]["pred_C5"])),
                "C5's recorded per-song test predictions are not reproduced")
        log("final: selection scores and C5's recorded test predictions reproduced from the cache")
        recorded = tune_held["C5"]
        head = {**identity(), "selection_sha256": sha256(output("selection.json"))}
        dry = assemble(sel, probs, fake_labels(probs["C5"]), recorded, head)
        json.loads(to_json(dry))
        render_summary(dry)
        log("final preload and label-free assembly/JSON/markdown dry run PASS")
    marker = {**head, "started": now()}
    write_new(output("final.started"), to_json(marker))
    res = {**head, "started_marker": marker, "selection": sel, "probs": probs}
    try:
        log("final marker written; loading held-out labels")
        labels = tune.load_heldout_labels(classes)
        # Preserve loaded labels/probabilities if assembly itself fails.
        res["labels"] = labels
        res = assemble(sel, probs, labels, recorded, {**head, "started_marker": marker, "finished": now()})
        js, md = to_json(res), render_summary(res)
        write_new(output("results.json"), js)
        write_new(output("summary.md"), md)
        log(f"final saved; C5 record equality: {res['c5_matches_record']}")
    except BaseException:
        res["failure"] = traceback.format_exc()
        replace_file(output("results.failed.json"), to_json(res))
        raise


def refit_report(pt, y_test, recorded, head):
    row = metrics(pt, y_test)
    return {**head, "stage": "refit",
            "train_valid_refit": {"test_acc": row["acc"], "test_macro_f1": row["macro_f1"],
                                  "test_ci95": row["ci95"]}, "c5_refit_recorded": recorded}


def stage_refit():
    res = read_json(output("results.json"))
    dec = res["decision"]
    if not dec["adopted"]:
        log("No variant adopted; C5 remains final. Nothing to refit.")
        return
    require(torch.cuda.is_available() and E.DEV == "cuda", "refit requires CUDA")
    refuse_existing("refit.started", "refit.json")
    v = dec["selected"]
    require(v in PREFIX, "adopted variant must be N1 or N2")
    sel = checked_selection()
    require(sel["decision"] == dec and res["selection_sha256"] == sha256(output("selection.json")),
            "final decision differs from selection")
    with block_label_files(("test_labels.csv",)), cache_policy(True):
        train, valid = T.load_split("train"), T.load_split("valid")
        test_x = E4.load_unlabelled("test")
        le = LabelEncoder().fit(train["genre"])
        pool = pd.concat([train, valid], ignore_index=True)
        y = le.transform(pool["genre"])
        feats = E4.build_feats(pool, {"test": test_x}, "tv", ("qemb",))
        n1 = new_context("N1", variant_feats(feats, "N1"), y, "tv")
        # N2 shares N1's identical members on the tv pool as well.
        shared = train_members(n1, sel["swaps"], "tv", common_only=v == "N2")
        if v == "N2":
            ctx = new_context(v, variant_feats(feats, v), y, "tv")
            members = train_members(ctx, sel["swaps"], "tv", shared)
        else:
            members = shared
        pt = stack_probs(members, y, ("test",))["test"]
        recorded = read_json(PATHS.out / "tune_refit.json")["train_valid_refit"]
        head = {**identity(), "selected": v, "C": C, "swaps": sel["swaps"],
                "results_sha256": sha256(output("results.json"))}
        json.loads(to_json(refit_report(pt, fake_labels({"test": pt})["test"], recorded, head)))
        log("refit preload and fake-label report dry run PASS")
    marker = {**head, "started": now()}
    write_new(output("refit.started"), to_json(marker))
    partial = {**head, "started_marker": marker, "test_probs": pt}
    try:
        test = T.load_split("test")
        require(np.array_equal(test["trackID"].to_numpy(), test_x["trackID"].to_numpy()),
                "test label-merged rows misaligned")
        partial = refit_report(pt, le.transform(test["genre"]), recorded,
                               {**head, "started_marker": marker, "finished": now()})
        write_new(output("refit.json"), to_json(partial))
        log(f"refit saved: {partial['train_valid_refit']}; C5 {recorded}")
    except BaseException:
        partial["failure"] = traceback.format_exc()
        replace_file(output("refit.failed.json"), to_json(partial))
        raise


def stage_selftest():
    """CPU-only synthetic tests; no real cache, labels, or project output."""
    rng = np.random.default_rng(6)
    feats, song = {}, {}
    for k, n in (("pool", 80), ("valid", 12), ("test", 16)):
        tags = sp.csr_matrix(rng.random((n, 70)).astype(np.float32))
        feats[k] = {"tags": tags, "text": sp.hstack([tags, sp.csr_matrix(rng.random((n, 10)))]).tocsr(),
                    "svd": np.full((n, 64), 999, np.float32), "num": rng.random((n, 3)),
                    "raw": rng.random((n, 4)), "qemb_raw": rng.random((n, 64)),
                    "qemb_std": rng.random((n, 64))}
        song[k] = rng.random((n, 2048)).astype(np.float32)
    for v in PREFIX:
        f = copy.deepcopy(feats)
        strip_title(f, v, song)
        assert_features(feats, f, v)
        require(not np.array_equal(f["pool"]["svd"], feats["pool"]["svd"]), "SVD was not refitted")
        if v == "N2":
            altered = {k: a.copy() for k, a in song.items()}
            for a in altered.values():
                a[:, 1024:] += 100
            other = strip_title(copy.deepcopy(feats), v, altered)
            require(all(np.array_equal(f[k]["qemb_raw"], other[k]["qemb_raw"]) for k in f),
                    "N2 still uses the title half")
    # Also exercise the real train/tv pool-row selection branches.
    train_song = {"train": song["pool"], "valid": song["valid"], "test": song["test"]}
    strip_title(copy.deepcopy(feats), "N2", train_song)
    tv = {"pool": {k: (sp.vstack([feats["pool"][k], feats["valid"][k]]).tocsr()
                        if sp.issparse(feats["pool"][k]) else
                        np.vstack([feats["pool"][k], feats["valid"][k]])) for k in feats["pool"]},
          "test": copy.deepcopy(feats["test"])}
    strip_title(tv, "N2", train_song)
    require(tv["pool"]["qemb_raw"].shape == (92, 64), "tv Qwen row selection")

    base = [0.5] * 5
    low, good, best = [0.49] * 5, [0.51] * 5, [0.52] * 5
    cases = [(low, low, {}, "C5", []), (good, low, {"N1": 0.7}, "N1", ["N1"]),
             (good, best, {"N2": 0.7}, "N2", ["N2"]),
             (good, good, {"N1": LOCO_C5}, "N1", ["N1"]),
             (good, best, {"N2": 0.6, "N1": 0.7}, "N1", ["N2", "N1"]),
             (good, best, {"N2": 0.6, "N1": 0.6}, "C5", ["N2", "N1"]),
             (good, low, {"N1": 0.6}, "C5", ["N1"]),
             ([0.51, 0.51, 0.51, 0.51, 0.49], low, {"N1": 0.7}, "N1", ["N1"]),
             ([0.6, 0.6, 0.6, 0.49, 0.49], low, {}, "C5", [])]
    for s1, s2, values, expected, expected_calls in cases:
        calls = []

        def callback(v):
            calls.append(v)
            return values[v]

        d = decide(base, {"N1": s1, "N2": s2}, callback)
        require(d["selected"] == expected and calls == expected_calls, f"decision/callback test: {d}, {calls}")

    old = PATHS.out
    # Keep synthetic files inside this worktree, and clean only this context's directory.
    with tempfile.TemporaryDirectory(prefix=".round6b-selftest-", dir=ROOT) as tmp:
        PATHS.out = Path(tmp)
        try:
            probs = {v: {k: rng.dirichlet(np.ones(3), size=n) for k, n in (("valid", 12), ("test", 16))}
                     for v in ("C5", "N1", "N2")}
            labels = fake_labels(probs["C5"])
            head = {"script_sha256": "synthetic", "prereg_sha256": "synthetic"}
            for adopted in (True, False):
                d = decide(base, {"N1": good if adopted else low, "N2": low}, lambda v: 0.7)
                sel = {"scores": {"C5": base, "N1": good if adopted else low, "N2": low},
                       "member_oof": {v: {m: base for m in NAMES} for v in probs},
                       "loco": {"C5": LOCO_C5, **d["loco"]}, "decision": d}
                res = assemble(sel, probs, labels, {"valid_acc": 0.6711, "test_acc": 0.5421}, head)
                require(res["decision"] == d, "held-out assembly changed selection")
                js, md = to_json(res), render_summary(res)
                require("McNemar" in md and ("更新為 C6" in md) == adopted, "summary decision branch")
                write_new(output(f"fake-{adopted}.json"), js)
                write_new(output(f"fake-{adopted}.md"), md)
                back = read_json(output(f"fake-{adopted}.json"))
                require(back["per_song"]["C5"]["test"] == probs["C5"]["test"].argmax(1).tolist(), "JSON round trip")
                replace_file(output("fake-selection.json"), to_json(sanitize(sel)))
            write_new(output("fake.started"), "{}")
            try:
                write_new(output("fake.started"), "{}")
            except FileExistsError:
                pass
            else:
                raise RuntimeError("exclusive marker allowed a second write")
            refit = refit_report(probs["N1"]["test"], labels["test"], {"test_acc": 0.5631}, head)
            write_new(output("fake-refit.json"), to_json(refit))
            back = read_json(output("fake-refit.json"))
            require(back["train_valid_refit"]["test_acc"] == metrics(probs["N1"]["test"], labels["test"])["acc"]
                    and back["c5_refit_recorded"]["test_acc"] == 0.5631, "refit report round trip")
        finally:
            PATHS.out = old
    print("SELFTEST OK", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selftest", "check", "cv", "final", "refit"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "selftest":
        stage_selftest()
        return
    with logging_to():
        log(f"=== {args.command}, {now()}; {identity()}")
        {"check": stage_check, "cv": stage_cv, "final": stage_final, "refit": stage_refit}[args.command]()


if __name__ == "__main__":
    main()
