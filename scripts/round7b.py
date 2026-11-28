"""Round 7B: train-selected, target-only label propagation (CPU only).

No member models are trained and no cache files are written. Selection may be
repeated until final starts; held-out labels are read only after the marker.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, pairwise_distances
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

import round7a as R7

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SCRIPT = Path(__file__).resolve()
EXPECTED_LOCO = 0.6557300775375621
DEFAULT = "audio_k10_c1.0_a0.8"
GRID = tuple(
    {"name": f"{space}_k{k}_c{c:.1f}_a{alpha}",
     "space": space, "k": k, "c": c, "alpha": alpha}
    for space in ("audio", "lyrics", "both")
    for k in (5, 10) for c in (0.5, 1.0) for alpha in (0.5, 0.8, 0.95)
)


def identity():
    return {"prereg_sha256": R7.sha256(R7.PATHS.prereg),
            "script_sha256": R7.sha256(SCRIPT),
            "timestamp": datetime.now(timezone.utc).isoformat()}


def split_tags(text):
    return [tag for tag in text.split(", ") if tag]


def features(splits):
    """Fit both spaces on train only, preserving features-file row order."""
    frames = {s: pd.read_csv(R7.PATHS.data / f"{s}_features.csv",
                             usecols=["trackID", "tags"] + R7.NUMERIC)
              for s in ("train", *splits)}
    for s, frame in frames.items():
        R7.require(frame.trackID.is_unique, f"{s}: duplicate trackID")
        R7.require(np.isfinite(frame[R7.NUMERIC].to_numpy(float)).all(),
                   f"{s}: nonfinite features")
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
    qt.fit(frames["train"][R7.NUMERIC].to_numpy(np.float64))
    vec = TfidfVectorizer(tokenizer=split_tags, token_pattern=None, lowercase=False,
                          min_df=2, sublinear_tf=True)
    vec.fit(frames["train"].tags.fillna(""))
    return {s: {"audio": qt.transform(f[R7.NUMERIC].to_numpy(np.float64)),
                "lyrics": vec.transform(f.tags.fillna(""))} for s, f in frames.items()}


def distances(spaces):
    return {"audio": pairwise_distances(spaces["audio"], metric="euclidean"),
            "lyrics": np.clip(1 - (spaces["lyrics"] @ spaces["lyrics"].T).toarray(), 0, 1)}


def train_scales(spaces):
    # Retain only one full train distance matrix at a time.
    out = {}
    for space in ("audio", "lyrics"):
        x = spaces[space]
        d = (pairwise_distances(x, metric="euclidean") if space == "audio"
             else np.clip(1 - (x @ x.T).toarray(), 0, 1))
        R7.require(len(d) >= 2, "d0 requires at least two train songs")
        np.fill_diagonal(d, np.inf)
        out[space] = float(np.median(d.min(axis=1)))
        del d
    return out


def affinity(D_list, k, c):
    """Symmetric kNN affinity; zero bandwidth uses its limiting kernel."""
    R7.require(len(D_list) in (1, 2) and k > 0 and c > 0, "invalid graph parameters")
    n = len(D_list[0][0])
    W = np.zeros((n, n), dtype=np.float64)
    for distance, d0 in D_list:
        d = np.asarray(distance, dtype=np.float64)
        R7.require(d.shape == (n, n) and np.isfinite(d).all() and (d >= 0).all(),
                   "invalid distance matrix")
        R7.require(np.isfinite(d0) and d0 >= 0, "invalid train distance scale")
        ranked = d.copy()
        np.fill_diagonal(ranked, np.inf)
        # Stable sorting fixes distance ties by target row order.
        neighbours = np.argsort(ranked, axis=1, kind="stable")[:, :min(k, max(0, n-1))]
        rows = np.arange(n)[:, None]
        near = d[rows, neighbours]
        sigma = c * d0
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-np.square(near / sigma)) if sigma > 0 else (near == 0).astype(float)
        one = np.zeros_like(W)
        one[rows, neighbours] = weights
        W += np.maximum(one, one.T) / len(D_list)
    return W


def propagate(P, D_list, k, c, alpha):
    P = np.asarray(P, dtype=np.float64)
    R7.require(P.ndim == 2 and np.isfinite(P).all() and 0 <= alpha < 1,
               "invalid probabilities or alpha")
    W = affinity(D_list, k, c)
    R7.require(W.shape == (len(P), len(P)), "graph/probability size mismatch")
    degree = W.sum(axis=1)
    inv = np.zeros_like(degree)
    np.divide(1, np.sqrt(degree), out=inv, where=degree > 0)
    S = W * inv[:, None] * inv[None, :]
    return (1-alpha) * np.linalg.solve(np.eye(len(P)) - alpha*S, P)


def smooth(P, matrices, d0, config):
    spaces = ("audio", "lyrics") if config["space"] == "both" else (config["space"],)
    return propagate(P, [(matrices[s], d0[s]) for s in spaces],
                     config["k"], config["c"], config["alpha"])


def balanced(y, pred):
    return float(accuracy_score(y, pred, sample_weight=compute_sample_weight("balanced", y)))


def nested(audio, y):
    cid = KMeans(10, n_init=10, random_state=0).fit_predict(audio.astype(np.float32))
    oofs = []
    R7.require(len(R7.STEMS["C6"]["G"]) == len(R7.MEMBERS), "member count")
    for stem in R7.STEMS["C6"]["G"]:
        with np.load(R7.PATHS.cache / f"{stem}_r0.npz", allow_pickle=False) as cache:
            p = cache["oof"].copy()
        R7.require(p.shape == (len(y), 8) and np.isfinite(p).all(), f"{stem}: invalid OOF")
        oofs.append(p)
    X = R7.stack_features(oofs)
    P = cross_val_predict(LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"),
                          X, y, groups=cid, cv=GroupKFold(5), method="predict_proba")
    folds = [test for _, test in GroupKFold(5).split(np.zeros(len(y)), y, cid)]
    return P, folds


def choose(rows):
    R7.require(bool(rows), "empty selection grid")
    best = max(rows, key=lambda row: row["gain"])
    adopted = best["gain"] >= 0.005 and best["folds_higher"] >= 4
    return {"best": best["name"], "adopted": bool(adopted),
            "selected": best["name"] if adopted else None,
            "reason": "採用" if adopted else "train 模擬下沒有通過的設定"}


def simulation_table(selection):
    return R7.table(["設定", "balanced accuracy 增益", "較高折數"],
                    [[r["name"], R7.r4(r["gain"]), f"{r['folds_higher']}/5"]
                     for r in selection["rows"]])


def log(text):
    print(text, flush=True)
    R7.PATHS.out.mkdir(parents=True, exist_ok=True)
    with open(R7.PATHS.out / "round7b_log.txt", "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def select():
    with R7.block_label_files(("valid_labels.csv", "test_labels.csv")):
        R7.require(not (R7.PATHS.out / "round7b.started").exists(), "final already started")
        y, classes = R7.load_labels("train")
        spaces = features(())["train"]
        R7.require(len(spaces["audio"]) == len(y), "train size mismatch")
        d0 = train_scales(spaces)
        P, folds = nested(spaces["audio"], y)
        baseline_pred = P.argmax(1)
        score = balanced(y, baseline_pred)
        R7.require(abs(score - EXPECTED_LOCO) <= 1e-9,
                   f"LOCO guard: {score} != {EXPECTED_LOCO}")
        base_folds = [float(accuracy_score(y[idx], baseline_pred[idx])) for idx in folds]
        fold_distances = [distances({s: x[idx] for s, x in spaces.items()}) for idx in folds]
        rows = []
        for config in GRID:
            pred = np.empty_like(y)
            for idx, matrices in zip(folds, fold_distances):
                pred[idx] = smooth(P[idx], matrices, d0, config).argmax(1)
            fold_acc = [float(accuracy_score(y[idx], pred[idx])) for idx in folds]
            value = balanced(y, pred)
            rows.append({**config, "balanced_accuracy": value, "gain": value-score,
                         "fold_accuracies": fold_acc,
                         "folds_higher": sum(a > b for a, b in zip(fold_acc, base_folds))})
        result = {"stage": "round7b_select", **identity(), "d0": d0, "classes": classes,
                  "n_train": len(y), "fold_sizes": [len(idx) for idx in folds],
                  "baseline": {"balanced_accuracy": score, "fold_accuracies": base_folds},
                  "rows": rows, "decision": choose(rows)}
        R7.require(not (R7.PATHS.out / "round7b.started").exists(), "final already started")
        R7.replace_file(R7.PATHS.out / "round7b_selection.json", R7.to_json(result) + "\n")
        log("\n".join(simulation_table(result)) + "\n" + result["decision"]["reason"])
        return result


def verdict(pooled, valid, test, low, high):
    if pooled > 0 and low > 0:
        return "成立"
    if valid > 0 and test > 0 and low <= 0 <= high:
        return "方向一致"
    return "不成立"


def assemble(probs, labels, clusters, head):
    result = {**head, "metrics": {}, "comparisons": {}}
    preds = {name: {s: p[s].argmax(1) for s in R7.SPLITS} for name, p in probs.items()}
    correct = {name: {s: (p[s] == labels[s]).astype(float) for s in R7.SPLITS}
               for name, p in preds.items()}
    for name, c in correct.items():
        result["metrics"][name] = {
            **{s + "_acc": float(c[s].mean()) for s in R7.SPLITS},
            "pooled_acc": float(np.concatenate([c[s] for s in R7.SPLITS]).mean()),
            "test_macro_f1": float(f1_score(labels["test"], preds[name]["test"],
                                            average="macro", zero_division=0))}
        if name == "C6":
            continue
        diff = {s: c[s] - correct["C6"][s] for s in R7.SPLITS}
        cb = R7.cluster_bootstrap(diff, clusters)
        tests = {s: R7.mcnemar(labels[s], preds["C6"][s], preds[name][s]) for s in R7.SPLITS}
        tests["pooled"] = R7.mcnemar(np.concatenate([labels[s] for s in R7.SPLITS]),
                                     np.concatenate([preds["C6"][s] for s in R7.SPLITS]),
                                     np.concatenate([preds[name][s] for s in R7.SPLITS]))
        changes = {}
        for s in R7.SPLITS:
            changed = preds[name][s] != preds["C6"][s]
            old, new = correct["C6"][s].astype(bool), c[s].astype(bool)
            changes[s] = {"changed": int(changed.sum()),
                          "wrong_to_right": int((changed & ~old & new).sum()),
                          "right_to_wrong": int((changed & old & ~new).sum()),
                          "wrong_to_wrong": int((changed & ~old & ~new).sum())}
        result["comparisons"][name] = {
            "delta": {s: cb[s]["mean"] for s in (*R7.SPLITS, "pooled")},
            "cluster_bootstrap": cb, "song_bootstrap": R7.song_bootstrap(diff),
            "mcnemar": tests, "changes": changes}
    result["guards"] = {s: round(result["metrics"]["C6"][s+"_acc"], 4) == expected
                        for s, expected in zip(R7.SPLITS, (0.6933, 0.5421))}
    primary = head["selection"]["decision"]["selected"] or DEFAULT
    comparison = result["comparisons"][primary]
    d, ci = comparison["delta"], comparison["cluster_bootstrap"]["pooled"]
    result.update(primary=primary, exploratory=not head["selection"]["decision"]["adopted"],
                  verdict=verdict(d["pooled"], d["valid"], d["test"], ci["low"], ci["high"]),
                  n={s: len(labels[s]) for s in R7.SPLITS},
                  cluster_counts={s: len(np.unique(clusters[s])) for s in R7.SPLITS})
    return result


def render_summary(result):
    selection = result["selection"]
    lines = ["# 第 7B 輪：目標集合上的集體推論", "",
             f"判定：**{result['verdict']}**；設定 `{result['primary']}`；探索性：{result['exploratory']}。",
             "轉導路線使用目標特徵，不以 held-out 標籤選擇，不改變主路線 C6。", "",
             "## Train 分組折模擬", "",
             f"未平滑 balanced accuracy：{R7.r4(selection['baseline']['balanced_accuracy'])}。",
             f"選擇：{selection['decision']['reason']}；最佳設定 `{selection['decision']['best']}`。", ""]
    lines += simulation_table(selection)
    lines += ["", "## Held-out（各計分一次）", ""]
    lines += R7.table(["模型", "角色", "valid acc", "test acc", "合併 acc", "test macro-F1"],
                     [[name, "、".join(result["roles"].get(name, ["基準"]))] +
                      [R7.r4(m[k]) for k in ("valid_acc", "test_acc", "pooled_acc", "test_macro_f1")]
                      for name, m in result["metrics"].items()])
    lines += ["", "群集與逐首 bootstrap：split 內分層、10000 次、seed 0；端點 0 算含 0。",
              "McNemar 忽略歌曲的群內相依，可能偏樂觀。判定使用未四捨五入數值。", ""]
    rows, changed = [], []
    for name, comparison in result["comparisons"].items():
        for s in (*R7.SPLITS, "pooled"):
            cb, sb = (comparison[k][s] for k in ("cluster_bootstrap", "song_bootstrap"))
            mc = comparison["mcnemar"][s]
            rows.append([name, s, R7.r4(comparison["delta"][s]),
                         f"[{R7.r4(cb['low'])}, {R7.r4(cb['high'])}]",
                         f"[{R7.r4(sb['low'])}, {R7.r4(sb['high'])}]", f"{mc['p']:.6g}"])
        for s, counts in comparison["changes"].items():
            changed.append([name, s] + [counts[k] for k in
                           ("changed", "wrong_to_right", "right_to_wrong", "wrong_to_wrong")])
    lines += R7.table(["設定 − C6", "split", "Δ", "群集 95% CI", "逐首 95% CI", "exact McNemar p"], rows)
    lines += ["", "## 預測改變", ""]
    lines += R7.table(["設定", "split", "改變數", "錯→對", "對→錯", "錯→錯"], changed)
    lines += ["", f"C6 守門（四位小數；不符不中止）：{result['guards']}；期望 valid 0.6933、test 0.5421。",
              f"樣本數：{result['n']}；擬歌手群數：{result['cluster_counts']}。", "",
              "## 可追溯性", "", f"預註冊 sha256：`{result['prereg_sha256']}`",
              f"程式 sha256：`{result['script_sha256']}`",
              f"選擇檔 sha256：`{result['selection_sha256']}`", ""]
    return "\n".join(lines)


def heldout_base(audio):
    """C6/R5 subset of R7.preload, without requiring unrelated C5 caches."""
    y, classes = R7.load_labels("train")
    sizes = {"oof": len(y), "valid": R7.PATHS.valid_n, "test": R7.PATHS.test_n}
    members = {s: [] for s in sizes}
    for stem in R7.STEMS["C6"]["R"]:
        repeats = {s: [] for s in sizes}
        for r in range(5):
            with np.load(R7.PATHS.cache / f"{stem}_r{r}.npz", allow_pickle=False) as z:
                for s, n in sizes.items():
                    a = z[s].copy()
                    R7.require(a.shape == (n, 8) and np.isfinite(a).all(), f"{stem}: invalid {s}")
                    repeats[s].append(a)
        for s in sizes:
            members[s].append(np.mean(repeats[s], axis=0))
    stk = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit(
        R7.stack_features(members["oof"]), y)
    R7.require(np.array_equal(stk.classes_, np.arange(8)), "stacker class order")
    clusters, probs = {}, {}
    for s in R7.SPLITS:
        R7.require(len(audio[s]["audio"]) == sizes[s], f"{s}: wrong size")
        clusters[s] = KMeans(n_clusters=round(sizes[s]/6), n_init=10, random_state=0).fit_predict(audio[s]["audio"])
        probs[s] = stk.predict_proba(R7.stack_features(members[s]))
    return probs, clusters, classes


def final():
    out = R7.PATHS.out
    marker = out / "round7b.started"
    R7.require(not any((out/name).exists() for name in
                       ("round7b.started", "round7b_results.json", "round7b_summary.md")),
               "round7b already started or results exist; refusing rerun")
    selection_path = out / "round7b_selection.json"
    R7.require(selection_path.is_file(), "selection file missing")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    head = {"stage": "round7b_final", **identity(), "selection": selection,
            "selection_sha256": R7.sha256(selection_path)}
    for key in ("prereg_sha256", "script_sha256"):
        R7.require(selection[key] == head[key], f"selection {key} differs")
    R7.require(selection["decision"] == choose(selection["rows"]), "selection decision inconsistent")
    with R7.block_label_files(("valid_labels.csv", "test_labels.csv")):
        spaces = features(R7.SPLITS)
        base, clusters, classes = heldout_base(spaces)
        R7.require(classes == selection["classes"], "selection class order differs")
        configs = {c["name"]: c for c in GRID}
        names = [DEFAULT]
        selected = selection["decision"]["selected"]
        if selected and selected != DEFAULT:
            names.append(selected)
        head["roles"] = {name: (["事前預設（探索用）"] if name == DEFAULT else []) +
                         (["選中"] if name == selected else []) for name in names}
        probs = {"C6": base, **{name: {} for name in names}}
        for s in R7.SPLITS:
            matrices = distances(spaces[s])
            for name in names:
                probs[name][s] = smooth(base[s], matrices, selection["d0"], configs[name])
        rng = np.random.default_rng(0)
        fake = {s: rng.integers(0, 8, len(base[s])) for s in R7.SPLITS}
        dry = assemble(probs, fake, clusters, head)
        R7.to_json(dry)
        render_summary(dry)
        R7.write_new(marker, R7.to_json(head) + "\n")
    result = dict(head)
    try:
        labels = {s: R7.load_labels(s, classes)[0] for s in R7.SPLITS}
        result["labels_loaded"] = list(R7.SPLITS)
        result.update(assemble(probs, labels, clusters, head))
        text, summary = R7.to_json(result), render_summary(result)
        R7.write_new(out / "round7b_results.json", text + "\n")
        R7.write_new(out / "round7b_summary.md", summary)
        log(f"完成：{result['verdict']}；探索性：{result['exploratory']}")
        return result
    except BaseException as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            R7.replace_file(out / "round7b_results.failed.json", R7.to_json(result) + "\n")
        except BaseException as dump_error:
            print(f"failed-result dump failed: {dump_error}", file=sys.stderr, flush=True)
        raise


def selftest():
    global EXPECTED_LOCO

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

    P = np.array([[.51, .49], [.01, .99]])
    D = np.zeros((2, 2))
    check(np.array_equal(propagate(P, [(D, 1)], 5, 1, 1e-10).argmax(1), P.argmax(1)), "small alpha")
    check(np.all(propagate(P, [(D, 1)], 10, 1, .95).argmax(1) == 1), "identical songs")
    far = np.full((3, 3), 1e100)
    np.fill_diagonal(far, 0)
    isolated = np.array([[.8, .2], [.3, .7], [.6, .4]])
    F = propagate(isolated, [(far, 1)], 5, 1, .8)
    check(np.isfinite(F).all() and np.allclose(F, .2*isolated), "zero degree and isolated nodes")
    check(np.array_equal(F.argmax(1), isolated.argmax(1)), "isolated argmax")
    graph = affinity([(np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0]]), 1)], 1, 1)
    check(np.array_equal(graph, graph.T) and np.all(np.diag(graph) == 0), "symmetric W")
    names = [c["name"] for c in GRID]
    expected = [f"{s}_k{k}_c{c:.1f}_a{a}" for s in ("audio", "lyrics", "both")
                for k in (5, 10) for c in (.5, 1.) for a in (.5, .8, .95)]
    check(len(set(names)) == 36 and names == expected and DEFAULT in names, "registered grid")
    row = {"name": "first", "gain": .005, "folds_higher": 4}
    check(choose([row])["adopted"], "adopt threshold")
    check(not choose([{**row, "gain": .0049}])["adopted"], "small gain")
    check(not choose([{**row, "folds_higher": 3}])["adopted"], "few higher folds")
    check(choose([row, {**row, "name": "second"}])["best"] == "first", "tie order")
    check(verdict(.01, -.01, .03, .001, .02) == "成立", "confirmed")
    check(verdict(.01, .01, .01, 0, .02) == "方向一致", "directional")
    check(verdict(.01, 0, .02, -.01, .03) == "不成立", "unsupported")
    original, guard = R7.PATHS, EXPECTED_LOCO
    original_loader = R7.load_labels
    with tempfile.TemporaryDirectory(prefix="round7b_selftest_", dir=ROOT) as temporary:
        tmp = Path(temporary)
        R7.PATHS = R7.Paths(data=tmp/"data", cache=tmp/"cache", out=tmp/"outputs",
                            prereg=original.prereg, valid_n=24, test_n=24)
        try:
            R7.PATHS.data.mkdir()
            R7.PATHS.cache.mkdir()
            rng = np.random.default_rng(7)
            ys = {}
            centers = rng.normal(size=(8, len(R7.NUMERIC)))
            for s, n, offset in (("train", 160, 0), ("valid", 24, 1000), ("test", 24, 2000)):
                y = (np.arange(n)//2) % 8
                ys[s] = y
                values = centers[y] + rng.normal(scale=.15, size=(n, len(R7.NUMERIC)))
                frame = pd.DataFrame(values, columns=R7.NUMERIC)
                frame.insert(0, "tags", [f"common, genre{i}" for i in y])
                frame.insert(0, "trackID", np.arange(n)+offset)
                frame.to_csv(R7.PATHS.data / f"{s}_features.csv", index=False)
                pd.DataFrame({"trackID": frame.trackID, "genre": [f"genre{i}" for i in y]}).iloc[::-1].to_csv(
                    R7.PATHS.data / f"{s}_labels.csv", index=False)
            for design, stems in R7.STEMS["C6"].items():
                for r in range(5 if design == "R" else 1):
                    for stem in stems:
                        arrays = {}
                        for s, y in ys.items():
                            a = rng.uniform(.02, 1, (len(y), 8))
                            a[np.arange(len(y)), y] += 1
                            arrays["oof" if s == "train" else s] = a/a.sum(1, keepdims=True)
                        np.savez(R7.PATHS.cache / f"{stem}_r{r}.npz", **arrays)
            before = {p.name: R7.sha256(p) for p in R7.PATHS.cache.iterdir()}
            spaces = features(())["train"]
            y, _ = R7.load_labels("train")
            P, _ = nested(spaces["audio"], y)
            EXPECTED_LOCO = balanced(y, P.argmax(1))
            firewall_seen = []

            def checked_loader(split, classes=None):
                if split == "train":
                    refuses(lambda: pd.read_csv(R7.PATHS.data / "valid_labels.csv"), "firewall")
                    firewall_seen.append(True)
                return original_loader(split, classes)

            R7.load_labels = checked_loader
            selection = select()
            check(bool(firewall_seen), "firewall active inside select")
            R7.load_labels = original_loader
            check(len(selection["rows"]) == 36, "end-to-end grid")
            result = final()
            check((R7.PATHS.out / "round7b.started").is_file(), "marker")
            check(result["n"] == {"valid": 24, "test": 24}, "held-out sizes")
            saved = json.loads((R7.PATHS.out / "round7b_results.json").read_text(encoding="utf-8"))
            check(saved["verdict"] == result["verdict"], "JSON output")
            check("sha256" in (R7.PATHS.out / "round7b_summary.md").read_text(encoding="utf-8"), "summary")
            refuses(final, "refusing rerun")
            refuses(select, "already started")
            check(before == {p.name: R7.sha256(p) for p in R7.PATHS.cache.iterdir()}, "cache unchanged")
        finally:
            R7.PATHS, EXPECTED_LOCO, R7.load_labels = original, guard, original_loader
    print("SELFTEST OK", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selftest", "select", "final"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"selftest": selftest, "select": select, "final": final}[args.command]()


if __name__ == "__main__":
    main()
