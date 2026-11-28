"""Round 7B-2: CPU-only, train-only sparse target simulation.

Run with ``selftest`` or ``run``. No member models or real caches are written.
Song controls use the fixed threshold m, rather than group overshoot sizes.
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
from sklearn.neighbors import NearestNeighbors

import round7a as R7
import round7b as B7

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SCRIPT = Path(__file__).resolve()
N_TARGETS = 40
SCHEMES = ("group", "song")


def sample_group(groups, m, rng):
    """Return sorted local positions, stopping at the first sufficient prefix."""
    groups = np.asarray(groups)
    R7.require(groups.ndim == 1 and 0 < m <= len(groups), "invalid group sample size")
    labels = np.unique(groups)
    chosen, size = [], 0
    for label in labels[rng.permutation(len(labels))]:
        members = np.flatnonzero(groups == label)
        chosen.append(members)
        size += len(members)
        if size >= m:
            break
    return np.sort(np.concatenate(chosen))


def sample_song(n, m, rng):
    R7.require(0 < m <= n, "invalid song sample size")
    return np.sort(rng.choice(n, size=m, replace=False))


def outside_distances(audio, idx):
    """Fit exactly once per fold; excluded fold songs never act as outside NN."""
    mask = np.ones(len(audio), dtype=bool)
    mask[idx] = False
    R7.require(mask.any(), "fold has no outside songs")
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(audio[mask])
    return nn.kneighbors(audio[idx], return_distance=True)[0][:, 0]


def fidelity(audio_distances, outside):
    d = np.asarray(audio_distances, dtype=float).copy()
    outside = np.asarray(outside, dtype=float)
    R7.require(d.shape == (len(outside), len(outside)) and len(outside) > 0,
               "fidelity arrays must align")
    R7.require(np.isfinite(d).all() and np.isfinite(outside).all(),
               "nonfinite fidelity distances")
    np.fill_diagonal(d, np.inf)
    return float(np.mean(d.min(axis=1) < outside))


def judge(fold_means_group, fold_means_song):
    group, song = np.asarray(fold_means_group, float), np.asarray(fold_means_song, float)
    R7.require(group.shape == song.shape == (5,) and
               np.isfinite(group).all() and np.isfinite(song).all(),
               "judge requires five finite means per scheme")
    h1 = bool(np.count_nonzero(group > 0) >= 4 and group.mean() >= .005)
    h2 = bool(np.count_nonzero(group - song > 0) >= 4)
    text = ("成立：平滑在成群的稀疏目標集合上有效（train 支持）" if h1 and h2 else
            "不成立：held-out 的增益沒有得到 train 的支持" if not h1 else
            "部分成立：有增益，但與整群抽樣無關")
    return {"H7b-1": h1, "H7b-2": h2, "overall": text,
            "group_positive_folds": int(np.count_nonzero(group > 0)),
            "group_minus_song_positive_folds": int(np.count_nonzero(group - song > 0)),
            "group_mean_delta": float(group.mean()),
            "group_minus_song_fold_means": (group - song).tolist()}


def log(message):
    print(message, flush=True)
    R7.PATHS.out.mkdir(parents=True, exist_ok=True)
    with open(R7.PATHS.out / "round7b2_log.txt", "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def render_summary(result):
    decision = result["decision"]
    lines = ["# 第 7B-2 輪：稀疏目標集合的 train 模擬", "",
             f"**{decision['overall']}**", "",
             f"H7b-1：{'成立' if decision['H7b-1'] else '不成立'}；"
             f"H7b-2：{'成立' if decision['H7b-2'] else '不成立'}。",
             "只用 train 標籤；不再對 held-out 計分，不改變主路線 C6。",
             "整群增益須至少四折為正且五折平均 ≥ 0.005；整群減逐首的增益須至少四折為正。",
             "以下 Δ 均為準確率差（平滑 − 未平滑）；先平均各折內目標，再等權平均五折。",
             "逐首目標固定為 round(0.25 × 折大小)，整群目標允許最後一群造成超額。",
             "忠實度只用音訊空間；最近鄰距離相等時不計為目標集合內。", "",
             f"未平滑 LOCO balanced accuracy：{R7.r4(result['baseline']['balanced_accuracy'])}。",
             "真實資料忠實度參考：valid 39.6%／test 45.6%（既有記錄，本輪未重新讀取）。", "",
             f"## 事前預設值 `{B7.DEFAULT}`", ""]
    rows = []
    for f in range(5):
        row = [f + 1]
        for scheme in SCHEMES:
            s = result["schemes"][scheme]
            meta = s["folds"][f]
            row += [R7.r4(meta["mean_target_size"]), R7.r4(meta["mean_fidelity"]),
                    R7.r4(s["configs"][B7.DEFAULT]["fold_means"][f])]
        rows.append(row)
    row = ["五折平均"]
    for scheme in SCHEMES:
        s = result["schemes"][scheme]
        row += [R7.r4(s["mean_target_size"]), R7.r4(s["mean_fidelity"]),
                R7.r4(s["configs"][B7.DEFAULT]["mean_delta"])]
    rows.append(row)
    lines += R7.table(["折", "整群大小", "整群忠實度", "整群 Δ", "逐首大小", "逐首忠實度", "逐首 Δ"], rows)
    for scheme, title in (("group", "整群"), ("song", "逐首")):
        lines += ["", f"## {title}抽樣：全部 36 組設定（描述用）", ""]
        lines += R7.table(["設定", "五折平均 Δ", "正增益折數"],
                          [[c["name"], R7.r4(result["schemes"][scheme]["configs"][c["name"]]["mean_delta"]),
                            f"{result['schemes'][scheme]['configs'][c['name']]['positive_folds']}/5"]
                           for c in B7.GRID])
    lines += ["", "## 可追溯性", "", f"時間（UTC）：{result['timestamp']}",
              f"預註冊 sha256：`{result['prereg_sha256']}`",
              f"程式 sha256：`{result['script_sha256']}`", ""]
    return "\n".join(lines)


def run():
    # All loading, computation, rendering, and output remain inside the firewall.
    with R7.block_label_files(("valid_labels.csv", "test_labels.csv")):
        R7.require(isinstance(N_TARGETS, int) and N_TARGETS > 0, "invalid N_TARGETS")
        log("round7b2: loading train features and nested LOCO probabilities")
        y, classes = R7.load_labels("train")
        spaces = B7.features(())["train"]
        R7.require(len(spaces["audio"]) == len(y), "train size mismatch")
        d0 = B7.train_scales(spaces)
        P, folds = B7.nested(spaces["audio"], y)
        score = B7.balanced(y, P.argmax(1))
        R7.require(abs(score - B7.EXPECTED_LOCO) <= 1e-9,
                   f"LOCO guard: {score} != {B7.EXPECTED_LOCO}")
        R7.require(len(folds) == 5 and
                   np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y))),
                   "folds must partition train into five folds")
        result = {"stage": "round7b2", "timestamp": datetime.now(timezone.utc).isoformat(),
                  "prereg_sha256": R7.sha256(R7.PATHS.prereg), "script_sha256": R7.sha256(SCRIPT),
                  "classes": classes, "n_train": len(y), "d0": d0, "seed": 0,
                  "n_targets_per_scheme_per_fold": N_TARGETS, "default": B7.DEFAULT,
                  "grid": list(B7.GRID), "fold_sizes": [len(idx) for idx in folds],
                  "group_counts": [], "requested_group_counts": [],
                  "fidelity_reference": {"valid": .396, "test": .456},
                  "baseline": {"balanced_accuracy": score, "expected_loco": B7.EXPECTED_LOCO,
                               "fold_accuracies": [float(np.mean(P[idx].argmax(1) == y[idx])) for idx in folds]},
                  "schemes": {s: {"folds": [], "configs": {}} for s in SCHEMES}}
        rng = np.random.default_rng(0)
        for f, idx in enumerate(folds):
            n = len(idx)
            k, m = round(n / 6), round(.25 * n)
            R7.require(k > 0 and m > 0, "fold too small for registered sampling")
            groups = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(spaces["audio"][idx])
            result["requested_group_counts"].append(k)
            result["group_counts"].append(len(np.unique(groups)))
            outside = outside_distances(spaces["audio"], idx)
            log(f"round7b2: fold {f+1}/5, n={n}, groups={len(np.unique(groups))}, m={m}")
            for scheme in SCHEMES:
                targets, deltas = [], {c["name"]: [] for c in B7.GRID}
                for target_number in range(N_TARGETS):
                    t = (sample_group(groups, m, rng) if scheme == "group" else sample_song(n, m, rng))
                    rows = idx[t]
                    matrices = B7.distances({s: spaces[s][rows] for s in ("audio", "lyrics")})
                    baseline = float(np.mean(P[rows].argmax(1) == y[rows]))
                    for config in B7.GRID:
                        smoothed = B7.smooth(P[rows], matrices, d0, config)
                        deltas[config["name"]].append(float(np.mean(smoothed.argmax(1) == y[rows])) - baseline)
                    targets.append({"target": target_number + 1, "positions": t.tolist(),
                                    "size": len(t), "fidelity": fidelity(matrices["audio"], outside[t]),
                                    "baseline_accuracy": baseline, "default_delta": deltas[B7.DEFAULT][-1]})
                s = result["schemes"][scheme]
                s["folds"].append({"fold": f + 1, "threshold": m, "targets": targets,
                                   "mean_target_size": float(np.mean([t["size"] for t in targets])),
                                   "mean_fidelity": float(np.mean([t["fidelity"] for t in targets]))})
                for config in B7.GRID:
                    name = config["name"]
                    s["configs"].setdefault(name, {"fold_means": []})["fold_means"].append(float(np.mean(deltas[name])))
            log(f"round7b2: fold {f+1}/5 complete ({N_TARGETS} group + {N_TARGETS} song targets)")
        for s in result["schemes"].values():
            for values in s["configs"].values():
                means = np.asarray(values["fold_means"])
                values.update(mean_delta=float(means.mean()), positive_folds=int(np.count_nonzero(means > 0)))
            for key in ("mean_target_size", "mean_fidelity"):
                s[key] = float(np.mean([fold[key] for fold in s["folds"]]))
            s["default_target_deltas"] = [[t["default_delta"] for t in fold["targets"]] for fold in s["folds"]]
        result["decision"] = judge(*(result["schemes"][s]["configs"][B7.DEFAULT]["fold_means"] for s in SCHEMES))
        text, summary = R7.to_json(result), render_summary(result)
        R7.replace_file(R7.PATHS.out / "round7b2_results.json", text + "\n")
        R7.replace_file(R7.PATHS.out / "round7b2_summary.md", summary)
        log("round7b2: " + result["decision"]["overall"])
        return result


def selftest():
    global N_TARGETS

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    groups = np.repeat([0, 1, 2, 3], [2, 4, 3, 5])
    rng = np.random.default_rng(0)
    repeat = np.random.default_rng(0)
    for _ in range(20):
        t = sample_group(groups, 6, rng)
        check(np.array_equal(t, sample_group(groups, 6, repeat)), "group determinism")
        check(len(t) >= 6 and np.all(np.diff(t) > 0), "group size and order")
        for label in np.unique(groups):
            members = np.flatnonzero(groups == label)
            check(np.isin(members, t).all() or not np.isin(members, t).any(), "whole groups")
    order_rng = np.random.default_rng(3)
    order = order_rng.permutation(4)
    sizes = np.array([np.sum(groups == label) for label in order])
    stop = int(np.searchsorted(np.cumsum(sizes), 6))
    t = sample_group(groups, 6, np.random.default_rng(3))
    check(np.array_equal(t, np.flatnonzero(np.isin(groups, order[:stop+1]))) and
          sizes[:stop].sum() < 6 <= sizes[:stop+1].sum(), "first sufficient group prefix")
    t = sample_song(30, 8, np.random.default_rng(0))
    check(len(t) == len(np.unique(t)) == 8 and np.all(np.diff(t) > 0), "song sampler")
    check(np.array_equal(t, sample_song(30, 8, np.random.default_rng(0))), "song determinism")
    check(judge([.01]*5, [0]*5)["overall"].startswith("成立："), "both hypotheses")
    check(judge([0]*5, [-.01]*5)["overall"].startswith("不成立："), "failed H1")
    check(judge([.01]*5, [.02]*5)["overall"].startswith("部分成立："), "failed H2")
    check(judge([.005]*4 + [.005], [0]*5)["H7b-1"], "inclusive mean threshold")
    check(not judge([.01]*3 + [0]*2, [0]*5)["H7b-1"], "strict positive folds")
    check(not judge([.01]*5, [.01]*5)["H7b-2"], "strict between-scheme difference")
    for points, expected in (([0, .01, 10, 10.01], 1.), ([100.01, 200.01, 300.01, 400.01], 0.)):
        audio = np.array(points + [100, 200, 300, 400], float)[:, None]
        idx = np.arange(4)
        d = np.abs(audio[idx] - audio[idx].T)
        check(fidelity(d, outside_distances(audio, idx)) == expected, "hand-built fidelity")
    check(fidelity(np.array([[0., 1.], [1., 0.]]), np.ones(2)) == 0., "fidelity ties")

    original, guard, count, loader = R7.PATHS, B7.EXPECTED_LOCO, N_TARGETS, R7.load_labels
    with tempfile.TemporaryDirectory(prefix="round7b2_selftest_", dir=ROOT) as temporary:
        tmp = Path(temporary)
        R7.PATHS = R7.Paths(data=tmp/"data", cache=tmp/"cache", out=tmp/"outputs", prereg=original.prereg)
        try:
            N_TARGETS = 1
            R7.PATHS.data.mkdir()
            R7.PATHS.cache.mkdir()
            rng = np.random.default_rng(7)
            y = (np.arange(160)//2) % 8
            centers = rng.normal(size=(8, len(R7.NUMERIC)))
            frame = pd.DataFrame(centers[y] + rng.normal(scale=.15, size=(len(y), len(R7.NUMERIC))), columns=R7.NUMERIC)
            frame.insert(0, "tags", [f"common, genre{i}" for i in y])
            frame.insert(0, "trackID", np.arange(len(y)))
            frame.to_csv(R7.PATHS.data / "train_features.csv", index=False)
            pd.DataFrame({"trackID": frame.trackID, "genre": [f"genre{i}" for i in y]}).iloc[::-1].to_csv(
                R7.PATHS.data / "train_labels.csv", index=False)
            for stem in R7.STEMS["C6"]["G"]:
                a = rng.uniform(.02, 1, (len(y), 8))
                a[np.arange(len(y)), y] += 1
                np.savez(R7.PATHS.cache / f"{stem}_r0.npz", oof=a/a.sum(1, keepdims=True))
            before = {p.name: R7.sha256(p) for p in R7.PATHS.cache.iterdir()}
            spaces = B7.features(())["train"]
            P, _ = B7.nested(spaces["audio"], y)
            B7.EXPECTED_LOCO = B7.balanced(y, P.argmax(1))
            firewall_seen = []

            def checked_loader(split, classes=None):
                check(split == "train", "only train labels")
                for name in ("valid_labels.csv", "test_labels.csv"):
                    try:
                        pd.read_csv(R7.PATHS.data / name)
                    except RuntimeError as exc:
                        check("firewall" in str(exc), "firewall error")
                        firewall_seen.append(name)
                    else:
                        raise AssertionError("firewall inactive")
                return loader(split, classes)

            R7.load_labels = checked_loader
            result = run()
            check(len(firewall_seen) == 2, "run firewall")
            for scheme in SCHEMES:
                s = result["schemes"][scheme]
                check(len(s["configs"]) == 36 and len(s["folds"]) == 5, "end-to-end grid")
                check(all(len(v) == N_TARGETS for v in s["default_target_deltas"]), "per-target deltas")
                for values in s["configs"].values():
                    check(np.isclose(values["mean_delta"], np.mean(values["fold_means"])), "fold aggregation")
            saved = json.loads((R7.PATHS.out / "round7b2_results.json").read_text(encoding="utf-8"))
            check(saved["decision"] == result["decision"], "JSON output")
            summary = (R7.PATHS.out / "round7b2_summary.md").read_text(encoding="utf-8")
            check(all(s in summary for s in ("39.6%", "45.6%", "sha256", "五折平均")), "summary output")
            R7.replace_file(R7.PATHS.out / "round7b2_results.json", "stale\n")
            rerun = run()
            check(rerun["schemes"] == result["schemes"] and rerun["decision"] == result["decision"], "deterministic rerun")
            check(json.loads((R7.PATHS.out / "round7b2_results.json").read_text(encoding="utf-8"))["stage"] == "round7b2", "rerun replaces output")
            check(before == {p.name: R7.sha256(p) for p in R7.PATHS.cache.iterdir()}, "cache unchanged")
        finally:
            R7.PATHS, B7.EXPECTED_LOCO, N_TARGETS, R7.load_labels = original, guard, count, loader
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
