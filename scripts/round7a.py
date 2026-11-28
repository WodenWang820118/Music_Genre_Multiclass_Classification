"""Round 7A: CPU-only reconstruction of preregistered cached ensembles.

Only the LR meta-model is fitted; no member is trained. Bootstrap intervals
use unrounded statistics for decisions. A zero CI endpoint includes zero.
The directional verdict refers to C6's primary CI, as does confirmation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
MEMBERS = ("text_lr", "xgb_audio", "mlp", "xgb_stack", "tabm", "tabpfn", "moe")
SPLITS = ("valid", "test")
NUMERIC = [f"vect_{i}" for i in range(1, 149)] + ["loudness", "tempo", "duration"]
STEMS = {
    "C6": {
        "R": ("nt_text_lr", "train_hp_xgb_audio_t12", "nt_mlp_r3_qemb", "nt_xgb_stack_r3_qemb", "nt_hp_tabm_t03", "nt_tabpfn", "nt_hp_moe_t09"),
        "G": ("ntloco_text_lr", "loco_hp_xgb_audio_t12", "ntloco_mlp_r3_qemb", "ntloco_xgb_stack_r3_qemb", "ntloco_hp_tabm_t03", "ntloco_tabpfn", "ntloco_hp_moe_t09"),
    },
    "C5": {
        "R": ("train_text_lr", "train_hp_xgb_audio_t12", "train_mlp_r3_qemb", "train_xgb_stack_r3_qemb", "train_hp_tabm_t03", "train_tabpfn", "train_hp_moe_t09"),
        "G": ("loco_text_lr", "loco_hp_xgb_audio_t12", "loco_mlp_r3_qemb", "loco_xgb_stack_r3_qemb", "loco_hp_tabm_t03", "loco_tabpfn", "loco_hp_moe_t09"),
    },
}


@dataclass
class Paths:
    data: Path = ROOT / "data"
    cache: Path = ROOT / "outputs/cache/explore"
    out: Path = ROOT / "outputs"
    prereg: Path = ROOT / "docs/preregistration_round7.md"
    script: Path = Path(__file__).resolve()
    valid_n: int = 450
    test_n: int = 428


PATHS = Paths()


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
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


def mcnemar(y, pred_ref, pred_new) -> dict:
    ref_ok = np.asarray(pred_ref) == np.asarray(y)
    new_ok = np.asarray(pred_new) == np.asarray(y)
    b = int((ref_ok & ~new_ok).sum())
    c = int((~ref_ok & new_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"full_only_correct": b, "candidate_only_correct": c, "p": p}


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, set):
        return [sanitize(v) for v in sorted(obj, key=str)]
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


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def replace_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(header: list[str], rows: list[list]) -> list[str]:
    body = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        body.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return body


def r4(x) -> str:
    return "n/a" if x is None else f"{float(x):.4f}"


def stack_features(probs):
    return np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in probs])


def ci95(correct):
    rng = np.random.default_rng(0)
    correct = np.asarray(correct)
    b = correct[rng.integers(0, len(correct), (10000, len(correct)))].mean(1)
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def paired_delta(correct_a, correct_b):
    a, b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    require(a.ndim == 1 and a.shape == b.shape and a.size > 0, "paired vectors must align")
    return float((b - a).mean())


def _interval(mean, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(mean), "low": float(lo), "high": float(hi)}


def cluster_bootstrap(values_by_split, clusters_by_split, n_boot=10000, seed=0):
    """Stratified cluster percentile bootstrap, using bounded vectorized batches.

    `mean` is the observed song-weighted mean, not the bootstrap mean.
    Per-split draws are also combined to form the stratified pooled draws.
    """
    require(n_boot > 0, "n_boot must be positive")
    require(bool(values_by_split) and set(values_by_split) == set(clusters_by_split), "split keys differ")
    rng = np.random.default_rng(seed)
    total_sums = np.zeros(n_boot)
    total_sizes = np.zeros(n_boot)
    result, observed_sum, observed_n = {}, 0.0, 0
    for split, values in values_by_split.items():
        values = np.asarray(values, dtype=float)
        clusters = np.asarray(clusters_by_split[split])
        require(values.ndim == 1 and values.size > 0 and values.shape == clusters.shape, "bootstrap arrays must align")
        require(np.isfinite(values).all(), "bootstrap values must be finite")
        _, inverse = np.unique(clusters, return_inverse=True)
        sums = np.bincount(inverse, weights=values)
        sizes = np.bincount(inverse)
        drawn_sums, drawn_sizes = np.empty(n_boot), np.empty(n_boot)
        for start in range(0, n_boot, 256):
            stop = min(start + 256, n_boot)
            indices = rng.integers(0, len(sizes), (stop - start, len(sizes)))
            drawn_sums[start:stop] = sums[indices].sum(axis=1)
            drawn_sizes[start:stop] = sizes[indices].sum(axis=1)
        result[split] = _interval(values.mean(), drawn_sums / drawn_sizes)
        total_sums += drawn_sums
        total_sizes += drawn_sizes
        observed_sum += values.sum()
        observed_n += len(values)
    result["pooled"] = _interval(observed_sum / observed_n, total_sums / total_sizes)
    return result


def song_bootstrap(values_by_split, n_boot=10000, seed=0):
    return cluster_bootstrap(values_by_split, {k: np.arange(len(v)) for k, v in values_by_split.items()}, n_boot, seed)


def verdict(c6_delta, c5_delta, c6_low, c6_high):
    contains_zero = c6_low <= 0 <= c6_high
    if c6_delta > 0 and c6_low > 0:
        return "成立"
    if c6_delta > 0 and c5_delta > 0 and contains_zero:
        return "方向一致"
    return "不成立"


def assemble(probs, member_probs, coefs, labels, clusters, head):
    """All numerical decisions are pure and independent of filesystem state."""
    result = {**head, "metrics": {}, "comparisons": {}, "guards": {}, "coefficients": {}, "single_members": {}}
    correct, predicted = {}, {}
    pooled_y = np.concatenate([labels[s] for s in SPLITS])
    for base in STEMS:
        result["metrics"][base], correct[base], predicted[base] = {}, {}, {}
        for model in ("R1", "G", "R5"):
            predicted[base][model] = {s: probs[base][model][s].argmax(1) for s in SPLITS}
            correct[base][model] = {s: (predicted[base][model][s] == labels[s]).astype(float) for s in SPLITS}
            c = correct[base][model]
            result["metrics"][base][model] = {
                "valid_acc": float(c["valid"].mean()), "test_acc": float(c["test"].mean()),
                "pooled_acc": float(np.concatenate(list(c.values())).mean()),
                "test_macro_f1": float(f1_score(labels["test"], predicted[base][model]["test"], average="macro", zero_division=0)),
            }
        expected = (0.6933, 0.5421) if base == "C6" else (0.6711, 0.5421)
        result["guards"][base] = {s: round(result["metrics"][base]["R5"][s + "_acc"], 4) == exp for s, exp in zip(SPLITS, expected)}
        result["comparisons"][base] = {}
        for ref in ("R1", "R5"):
            differences = {s: correct[base]["G"][s] - correct[base][ref][s] for s in SPLITS}
            cb = cluster_bootstrap(differences, clusters)
            sb = song_bootstrap(differences)
            tests = {s: mcnemar(labels[s], predicted[base][ref][s], predicted[base]["G"][s]) for s in SPLITS}
            tests["pooled"] = mcnemar(pooled_y, np.concatenate([predicted[base][ref][s] for s in SPLITS]), np.concatenate([predicted[base]["G"][s] for s in SPLITS]))
            result["comparisons"][base]["G_vs_" + ref] = {
                "delta": {s: cb[s]["mean"] for s in (*SPLITS, "pooled")},
                "mcnemar": tests, "cluster_bootstrap": cb, "song_bootstrap": sb,
            }
        result["coefficients"][base], result["single_members"][base] = {}, {}
        for model in ("R1", "G"):
            coef = np.asarray(coefs[base][model])
            require(coef.shape == (8, 56), "stacker coefficients must be 8 x 56")
            result["coefficients"][base][model] = {m: float(np.abs(coef[:, 8*i:8*i+8]).mean()) for i, m in enumerate(MEMBERS)}
            result["single_members"][base][model] = {}
            for i, member in enumerate(MEMBERS):
                c = {s: (member_probs[base][model][s][i].argmax(1) == labels[s]).astype(float) for s in SPLITS}
                result["single_members"][base][model][member] = {s: float(c[s].mean()) for s in SPLITS}
                result["single_members"][base][model][member]["pooled"] = float(np.concatenate(list(c.values())).mean())
    primary = {b: result["comparisons"][b]["G_vs_R1"]["cluster_bootstrap"]["pooled"] for b in STEMS}
    result["verdict"] = verdict(primary["C6"]["mean"], primary["C5"]["mean"], primary["C6"]["low"], primary["C6"]["high"])
    cb = cluster_bootstrap(correct["C6"]["R5"], clusters)
    sb = song_bootstrap(correct["C6"]["R5"])
    result["design_effect"] = {}
    for s in (*SPLITS, "pooled"):
        width = sb[s]["high"] - sb[s]["low"]
        result["design_effect"][s] = {"cluster": cb[s], "song": sb[s], "width_ratio": (cb[s]["high"] - cb[s]["low"]) / width if width else None}
    result["n"] = {s: len(labels[s]) for s in SPLITS}
    result["cluster_counts"] = {s: len(np.unique(clusters[s])) for s in SPLITS}
    return result


def _ci(interval):
    return f"[{r4(interval['low'])}, {r4(interval['high'])}]"


def render_summary(result):
    lines = ["# 第 7A 輪：分組折集成", "", f"H7a 判定：**{result['verdict']}**。", "",
             "主要比較為 G − R1；R5 僅供參考。CI 為 split 內分層重抽的百分位 95% 區間，10000 次、seed 0。",
             "McNemar 以歌曲為單位，忽略群內相依，可能偏樂觀。方向一致採 C6 主要 CI；端點 0 算含 0。",
             "本輪不改變最終模型。成立或方向一致時，依預註冊進入另行登記的 7C。", "",
             f"樣本數：valid {result['n']['valid']}、test {result['n']['test']}；擬歌手群數：{result['cluster_counts']}。", "",
             "## 集成分數", ""]
    lines += table(["Base", "模型", "valid acc", "test acc", "合併 acc", "test macro-F1"],
                   [[b, m] + [r4(v[k]) for k in ("valid_acc", "test_acc", "pooled_acc", "test_macro_f1")] for b, models in result["metrics"].items() for m, v in models.items()])
    lines += ["", "## 配對比較", ""]
    rows = []
    for b, comparisons in result["comparisons"].items():
        for comparison, v in comparisons.items():
            for s in (*SPLITS, "pooled"):
                mc = v["mcnemar"][s]
                rows.append([b, comparison, s, r4(v["delta"][s]), _ci(v["cluster_bootstrap"][s]), _ci(v["song_bootstrap"][s]), mc["full_only_correct"], mc["candidate_only_correct"], f"{mc['p']:.6g}"])
    lines += table(["Base", "比較", "split", "Δ", "群集 CI", "逐首 CI", "僅隨機折正確", "僅 G 正確", "exact p"], rows)
    lines += ["", "## R5 守門（不符僅標示）", ""]
    lines += table(["Base", "valid 相符", "test 相符"], [[b, v["valid"], v["test"]] for b, v in result["guards"].items()])
    lines += ["", "期望值：C6 0.6933／0.5421；C5 0.6711／0.5421（四位小數）。", "", "## 成員係數（8×8 區塊平均絕對值）", ""]
    lines += table(["Base", "成員", "R1", "G", "G−R1"], [[b, m, r4(v["R1"][m]), r4(v["G"][m]), r4(v["G"][m]-v["R1"][m])] for b, v in result["coefficients"].items() for m in MEMBERS])
    lines += ["", "## 單成員準確率", ""]
    lines += table(["Base", "折設計", "成員", "valid", "test", "合併"], [[b, model, m] + [r4(v[s]) for s in (*SPLITS, "pooled")] for b, models in result["single_members"].items() for model, members in models.items() for m, v in members.items()])
    lines += ["", "## C6 R5 設計效應（CI 寬度比）", ""]
    lines += table(["split", "群集 CI", "逐首 CI", "寬度比"], [[s, _ci(v["cluster"]), _ci(v["song"]), r4(v["width_ratio"])] for s, v in result["design_effect"].items()])
    lines += ["", "逐首 CI 寬度為 0 時，寬度比記為 n/a。判定使用未四捨五入的數值。", "", "## 可追溯性", "",
              f"- 預註冊 sha256：`{result['prereg_sha256']}`", f"- 程式 sha256：`{result['script_sha256']}`", ""]
    return "\n".join(lines)


def load_labels(split, classes=None):
    features = pd.read_csv(PATHS.data / f"{split}_features.csv", usecols=["trackID"])
    labels = pd.read_csv(PATHS.data / f"{split}_labels.csv", usecols=["trackID", "genre"])
    merged = features.merge(labels, on="trackID", how="left", sort=False, validate="one_to_one")
    require(len(merged) == len(features) == len(labels) and merged["genre"].notna().all(), f"{split}: labels do not align")
    require(np.array_equal(merged["trackID"], features["trackID"]), f"{split}: row order changed")
    if classes is None:
        classes = sorted(merged["genre"].unique().tolist())
    require(len(classes) == 8 and set(merged["genre"]) <= set(classes), f"{split}: unknown or missing classes")
    return merged["genre"].map({c: i for i, c in enumerate(classes)}).to_numpy(int), classes


def preload():
    y, classes = load_labels("train")
    features = {s: pd.read_csv(PATHS.data / f"{s}_features.csv", usecols=["trackID"] + NUMERIC) for s in ("train", *SPLITS)}
    sizes = {"oof": len(y), "valid": PATHS.valid_n, "test": PATHS.test_n}
    for s, frame in features.items():
        require(frame["trackID"].is_unique, f"{s}: duplicate trackID")
        require(np.isfinite(frame[NUMERIC].to_numpy(float)).all(), f"{s}: nonfinite features")
        require(len(frame) == (len(y) if s == "train" else sizes[s]), f"{s}: wrong size")
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
    qt.fit(features["train"][NUMERIC].to_numpy(np.float64))
    clusters = {s: KMeans(n_clusters=round(len(features[s])/6), n_init=10, random_state=0).fit_predict(qt.transform(features[s][NUMERIC].to_numpy(np.float64))) for s in SPLITS}
    probs, member_probs, coefs = {}, {}, {}
    for base in STEMS:
        probs[base], member_probs[base], coefs[base] = {}, {}, {}
        random_repeats = None
        for model in ("R1", "G", "R5"):
            if model != "R5":
                design = "G" if model == "G" else "R"
                repeats = []
                for r in range(1 if design == "G" else 5):
                    members = []
                    for stem in STEMS[base][design]:
                        path = PATHS.cache / f"{stem}_r{r}.npz"
                        with np.load(path, allow_pickle=False) as z:
                            require(set(sizes) <= set(z.files), f"{path.name}: missing arrays")
                            arrays = {s: z[s].copy() for s in sizes}
                        for s, a in arrays.items():
                            require(a.shape == (sizes[s], 8) and np.isfinite(a).all(), f"{path.name}: invalid {s}")
                        members.append(arrays)
                    repeats.append(members)
                if model == "R1":
                    random_repeats = repeats
                selected = repeats[:1]
            else:
                selected = random_repeats
            averaged = {s: [np.mean([rep[i][s] for rep in selected], axis=0) for i in range(7)] for s in sizes}
            stk = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit(stack_features(averaged["oof"]), y)
            require(np.array_equal(stk.classes_, np.arange(8)), "stacker class order")
            probs[base][model] = {s: stk.predict_proba(stack_features(averaged[s])) for s in SPLITS}
            coefs[base][model] = stk.coef_.copy()
            if model in ("R1", "G"):
                member_probs[base][model] = {s: averaged[s] for s in SPLITS}
    return probs, member_probs, coefs, clusters, classes


def run():
    marker = PATHS.out / "round7a.started"
    targets = [marker, PATHS.out / "round7a_results.json", PATHS.out / "round7a_summary.md"]
    require(not any(p.exists() for p in targets), "round7a already started or results exist; refusing rerun")
    started = time.monotonic()

    def log(message):
        line = f"[{(time.monotonic()-started)/60:6.1f} min] {message}"
        print(line, flush=True)
        PATHS.out.mkdir(parents=True, exist_ok=True)
        with open(PATHS.out / "round7a_log.txt", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    head = {"stage": "round7a", "prereg_sha256": sha256(PATHS.prereg), "script_sha256": sha256(PATHS.script)}
    log("loading caches and label-free clusters")
    with block_label_files(("valid_labels.csv", "test_labels.csv")):
        probs, members, coefs, clusters, classes = preload()
        rng = np.random.default_rng(0)
        fake = {s: rng.integers(0, 8, len(clusters[s])) for s in SPLITS}
        dry = assemble(probs, members, coefs, fake, clusters, head)
        to_json(dry)
        render_summary(dry)
        log("label-free dry run passed")
        write_new(marker, to_json(head) + "\n")
    result = dict(head)
    try:
        log("marker written; loading held-out labels")
        labels = {s: load_labels(s, classes)[0] for s in SPLITS}
        result["labels_loaded"] = list(SPLITS)
        # Update the same object so even a serialization/write failure is dumped.
        result.update(assemble(probs, members, coefs, labels, clusters, head))
        text, summary = to_json(result), render_summary(result)
        write_new(PATHS.out / "round7a_results.json", text + "\n")
        write_new(PATHS.out / "round7a_summary.md", summary)
        log("complete")
        return result
    except BaseException as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            replace_file(PATHS.out / "round7a_results.failed.json", to_json(result) + "\n")
        except BaseException as dump_error:
            print(f"failed-result dump failed: {dump_error}", file=sys.stderr, flush=True)
        raise


def selftest():
    global PATHS
    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def refuses(fn, fragment):
        try:
            fn()
        except (ValueError, RuntimeError) as exc:
            check(fragment in str(exc), str(exc))
        else:
            raise AssertionError("expected refusal: " + fragment)

    check(paired_delta([1, 0, 0, 1], [1, 1, 1, 0]) == 0.25, "paired delta")
    const = cluster_bootstrap({"valid": np.ones(5)}, {"valid": [0, 0, 1, 1, 1]})
    check(const["pooled"] == {"mean": 1.0, "low": 1.0, "high": 1.0}, "constant cluster CI")
    two = cluster_bootstrap({"valid": [0, 0, 1]}, {"valid": [0, 0, 1]})["pooled"]
    check(two["mean"] == 1/3 and two["low"] == 0 and two["high"] == 1, "two unequal clusters")
    mc = mcnemar(np.zeros(9), [0]+[1]*8, [1]+[0]*8)
    check(mc["full_only_correct"] == 1 and mc["candidate_only_correct"] == 8 and abs(mc["p"]-20/512) < 1e-12, "McNemar")
    check(mcnemar([0], [0], [0])["p"] == 1, "McNemar no discordance")
    check(verdict(.01, -.01, .001, .02) == "成立", "confirmed")
    check(verdict(.01, .01, 0, .02) == "方向一致", "directional boundary")
    check(verdict(.01, 0, -.01, .02) == "不成立", "not supported")
    check(verdict(0, .01, -.01, .01) == "不成立", "zero delta")
    original = PATHS
    # Explicit dir keeps all generated files and cleanup within this worktree.
    with tempfile.TemporaryDirectory(prefix="round7a_selftest_", dir=ROOT) as temporary:
        tmp = Path(temporary)
        PATHS = Paths(data=tmp/"data", cache=tmp/"cache", out=tmp/"outputs", valid_n=60, test_n=60)
        try:
            PATHS.data.mkdir()
            PATHS.cache.mkdir()
            rng = np.random.default_rng(7)
            ys = {}
            for split, n, offset in (("train", 300, 0), ("valid", 60, 1000), ("test", 60, 2000)):
                y = np.arange(n) % 8
                rng.shuffle(y)
                ys[split] = y
                frame = pd.DataFrame(rng.normal(size=(n, 151)), columns=NUMERIC)
                frame.insert(0, "trackID", np.arange(n)+offset)
                frame.to_csv(PATHS.data/f"{split}_features.csv", index=False)
                labels = pd.DataFrame({"trackID": frame["trackID"], "genre": [f"genre{i}" for i in y]})
                labels.iloc[::-1].to_csv(PATHS.data/f"{split}_labels.csv", index=False)
            for base in STEMS:
                for design, stems in STEMS[base].items():
                    for r in range(5 if design == "R" else 1):
                        for i, stem in enumerate(stems):
                            path = PATHS.cache/f"{stem}_r{r}.npz"
                            if path.exists():
                                continue
                            arrays = {}
                            for s, y in ys.items():
                                a = rng.uniform(.01, 1, (len(y), 8))
                                a[np.arange(len(y)), y] += .2 + .1*i
                                arrays["oof" if s == "train" else s] = a/a.sum(1, keepdims=True)
                            np.savez(path, **arrays)
            before = {p.name: sha256(p) for p in PATHS.cache.iterdir()}
            with block_label_files(("valid_labels.csv", "test_labels.csv")):
                refuses(lambda: pd.read_csv(PATHS.data/"valid_labels.csv"), "firewall")
            result = run()
            check(set(result["metrics"]) == {"C6", "C5"}, "end-to-end bases")
            check(result["n"] == {"valid": 60, "test": 60}, "synthetic sizes")
            check(np.array_equal(load_labels("test", [f"genre{i}" for i in range(8)])[0], ys["test"]), "features order")
            check(json.loads((PATHS.out/"round7a_results.json").read_text(encoding="utf-8"))["verdict"] == result["verdict"], "JSON output")
            summary = (PATHS.out/"round7a_summary.md").read_text(encoding="utf-8")
            check("sha256" in summary and "設計效應" in summary, "summary output")
            refuses(run, "refusing rerun")
            check(before == {p.name: sha256(p) for p in PATHS.cache.iterdir()}, "cache must remain unchanged")
            for name in ("round7a_results.json", "round7a_summary.md"):
                alternate = tmp/name
                alternate.mkdir()
                (alternate/name).write_text("occupied", encoding="utf-8")
                PATHS.out = alternate
                refuses(run, "refusing rerun")
        finally:
            PATHS = original
    print("SELFTEST OK", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selftest", "run"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"selftest": selftest, "run": run}[args.command]()


if __name__ == "__main__":
    main()
