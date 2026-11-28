"""Round 7C-S: train-only fine-group proxy stacks and audio propagation.

Usage: python round7c.py {selftest|run}. Selftest uses only in-memory data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GroupKFold, cross_val_predict

import round6 as R6
import explore as E
import train as T
import round7b as B7
import round7b2 as B2

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / "docs" / "preregistration_round7.md"
CONFIGS = ("full", "drop_t_title")
SCHEMES = ("group", "song")
# Recorded in docs/preregistration_round7.md, revision 3 (7C-S).
# Original experiment: round6.py; no held-out labels are reopened here.
REFERENCES = {
    "full": {"random_cv": .7180, "loco": .6255, "pooled_heldout": .609},
    "drop_t_title": {"random_cv": .7290, "loco": .6380, "pooled_heldout": .618},
}
FIDELITY_REFERENCE = {"valid": .396, "test": .456}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def p1_verdict(g):
    require(np.isfinite(g) and 0 <= g <= 1, "invalid P1 score")
    return "強支持" if g <= .664 else "部分支持" if g <= .700 else "不支持"


def guard_cache_name(name):
    require(isinstance(name, str) and name.startswith("r6fg_") and
            Path(name).name == name and "/" not in name and "\\" not in name,
            "cache name must start with r6fg_ and contain no path")
    return name


def cache_names(spec):
    return [guard_cache_name(R6.cache_name("fg", m, R6.fingerprint(m, spec), 0))
            for m in R6.MEMBERS]


def purity(y, cid):
    """Song-weighted majority share, excluding singleton groups from purity."""
    y, cid = np.asarray(y), np.asarray(cid)
    require(y.ndim == cid.ndim == 1 and len(y) == len(cid) > 0, "purity alignment")
    sizes, majorities = [], []
    for group in np.unique(cid):
        labels = y[cid == group]
        sizes.append(len(labels))
        majorities.append(int(np.unique(labels, return_counts=True)[1].max()))
    sizes, majorities = np.asarray(sizes), np.asarray(majorities)
    eligible = sizes >= 2
    n = int(eligible.sum())
    return {"n_groups": len(sizes), "n_groups_at_least_two": n,
            "n_songs_at_least_two": int(sizes[eligible].sum()),
            "weighted_majority_share": (float(majorities[eligible].sum() / sizes[eligible].sum()) if n else None),
            "pure_group_fraction": (float(np.mean(majorities[eligible] == sizes[eligible])) if n else None),
            "size_distribution": {"min": int(sizes.min()), "median": float(np.median(sizes)),
                                  "max": int(sizes.max())},
            "eligible_size_distribution": ({"min": int(sizes[eligible].min()),
                                           "median": float(np.median(sizes[eligible])),
                                           "max": int(sizes[eligible].max())} if n else None)}


def simulate(P, y, audio, cid, folds, d0, n_targets, rng):
    """Pure in-memory simulation; folds contain global held-out row positions.

    Random draws are ordered by fold, then scheme (group before song), then
    target. Outside neighbours exclude the entire held-out fold.
    """
    P, y, audio, cid = map(np.asarray, (P, y, audio, cid))
    n = len(y)
    require(P.ndim == 2 and P.shape[0] == n and audio.ndim == 2 and
            len(audio) == len(cid) == n, "simulation alignment")
    require(np.isfinite(P).all() and np.isfinite(audio).all(), "nonfinite simulation input")
    require(isinstance(n_targets, int) and n_targets > 0, "invalid target count")
    folds = [np.asarray(idx, dtype=int) for idx in folds]
    require(len(folds) == 5 and np.array_equal(np.sort(np.concatenate(folds)), np.arange(n)),
            "five test folds must partition train")
    for idx in folds:
        require(not np.isin(cid[idx], cid[np.setdiff1d(np.arange(n), idx)]).any(),
                "fine group crosses folds")
    grid = [c for c in B7.GRID if c["space"] == "audio"]
    require(len(grid) == 12 and B7.DEFAULT in [c["name"] for c in grid], "audio grid")
    schemes = {s: {"folds": [], "configs": {c["name"]: {"fold_means": []} for c in grid}}
               for s in SCHEMES}
    for f, idx in enumerate(folds):
        groups, m = cid[idx], round(.25 * len(idx))
        require(m > 0, "fold too small")
        outside = B2.outside_distances(audio, idx)
        for scheme in SCHEMES:
            targets, deltas = [], {c["name"]: [] for c in grid}
            for target_number in range(n_targets):
                t = (B2.sample_group(groups, m, rng) if scheme == "group" else
                     B2.sample_song(len(idx), m, rng))
                rows = idx[t]
                D = pairwise_distances(audio[rows], metric="euclidean")
                baseline = float(np.mean(P[rows].argmax(1) == y[rows]))
                target_deltas = {}
                for config in grid:
                    smoothed = B7.smooth(P[rows], {"audio": D}, d0, config)
                    delta = float(np.mean(smoothed.argmax(1) == y[rows])) - baseline
                    deltas[config["name"]].append(delta)
                    target_deltas[config["name"]] = delta
                targets.append({"target": target_number + 1, "positions": t.tolist(),
                                "size": len(t), "baseline_accuracy": baseline,
                                "fidelity": B2.fidelity(D, outside[t]), "deltas": target_deltas})
            s = schemes[scheme]
            s["folds"].append({"fold": f + 1, "threshold": m, "targets": targets,
                               "mean_target_size": float(np.mean([t["size"] for t in targets])),
                               "mean_fidelity": float(np.mean([t["fidelity"] for t in targets]))})
            for name, values in deltas.items():
                s["configs"][name]["fold_means"].append(float(np.mean(values)))
    for s in schemes.values():
        for values in s["configs"].values():
            means = np.asarray(values["fold_means"])
            values.update(mean_delta=float(means.mean()), positive_folds=int(np.sum(means > 0)))
        for key in ("mean_target_size", "mean_fidelity"):
            s[key] = float(np.mean([fold[key] for fold in s["folds"]]))
    return {"schemes": schemes, "grid": grid, "default": B7.DEFAULT,
            "n_targets_per_scheme_per_fold": n_targets,
            "decision": B2.judge(*(schemes[s]["configs"][B7.DEFAULT]["fold_means"] for s in SCHEMES))}


def render_summary(result):
    lines = ["# 第 7C-S 輪：細群分組折與代理模型 S", "",
             f"P1：**{result['p1_verdict']}**（full 細群 CV：{R6.r4(result['scores']['full']['grouped_cv'])}）。",
             "全程只用 train 標籤；既有 held-out 數值僅為記錄參考。", "",
             "train 使用 balanced accuracy，合併 held-out 使用 accuracy，P1 門檻只作粗略判讀。",
             "成員使用留出折做 early stopping，巢狀 stacker 沿用相同的細群分組折。", ""]
    lines += R6.table(["配置", "隨機 CV", "細群 CV", "LOCO", "合併 held-out"],
                      [[name, R6.r4(REFERENCES[name]['random_cv']), R6.r4(result['scores'][name]['grouped_cv']),
                        R6.r4(REFERENCES[name]['loco']), R6.r4(REFERENCES[name]['pooled_heldout'])] for name in CONFIGS])
    lines += ["", f"drop_t_title − full：{R6.r4(result['drop_t_title_minus_full'])}。", "", "## 成員 OOF", ""]
    lines += R6.table(["成員", "full balanced accuracy", "drop_t_title balanced accuracy"],
                      [[m] + [R6.r4(result['scores'][c]['members'][m]) for c in CONFIGS] for m in R6.MEMBERS])
    p = result['purity']
    lines += ["", "## 細群標籤純度", "",
              f"總群數 {p['n_groups']}；至少兩首的群 {p['n_groups_at_least_two']}，共 {p['n_songs_at_least_two']} 首。",
              f"上述群的歌曲加權多數類別比例：{R6.r4(p['weighted_majority_share'])}；純群比例：{R6.r4(p['pure_group_fraction'])}。",
              f"全部群大小 min／median／max：{p['size_distribution']}。",
              f"至少兩首的群大小 min／median／max：{p['eligible_size_distribution']}。", "",
              "## 事前預設值平滑模擬", "",
              "先平均每折內目標，再等權平均五折；Δ 為 accuracy 差（平滑 − 未平滑）。",
              "逐首固定 round(0.25 × 折大小)，整群允許最後一群造成超額。忠實度距離相等時不算集合內。",
              "真實資料忠實度參考：valid 39.6%／test 45.6%（既有記錄）。", ""]
    sim = result['simulation']
    rows = []
    for f in range(5):
        row = [f+1]
        for scheme in SCHEMES:
            s = sim['schemes'][scheme]
            row += [R6.r4(s['folds'][f]['mean_target_size']), R6.r4(s['folds'][f]['mean_fidelity']),
                    R6.r4(s['configs'][B7.DEFAULT]['fold_means'][f])]
        rows.append(row)
    row = ['五折平均']
    for scheme in SCHEMES:
        s = sim['schemes'][scheme]
        row += [R6.r4(s['mean_target_size']), R6.r4(s['mean_fidelity']), R6.r4(s['configs'][B7.DEFAULT]['mean_delta'])]
    rows.append(row)
    lines += R6.table(['折', '整群大小', '整群忠實度', '整群 Δ', '逐首大小', '逐首忠實度', '逐首 Δ'], rows)
    lines += ['', '## 音訊 12 組設定（描述用）', '']
    lines += R6.table(['設定', '整群平均 Δ', '整群正增益折數', '逐首平均 Δ', '逐首正增益折數'],
                      [[c['name']] + [value for scheme in SCHEMES for value in
                        (R6.r4(sim['schemes'][scheme]['configs'][c['name']]['mean_delta']),
                         str(sim['schemes'][scheme]['configs'][c['name']]['positive_folds']) + '/5')]
                       for c in sim['grid']])
    decision = sim['decision']
    lines += ['', f"H7b-1'：{'成立' if decision['H7b-1'] else '不成立'}；"
              f"H7b-2'：{'成立' if decision['H7b-2'] else '不成立'}。", decision['overall'],
              '整群至少四折增益為正且平均 ≥ 0.005；整群大於逐首至少四折。',
              '若忠實度與真實參考仍相差甚遠，結論只能是「沒有得到 train 的支持」；預註冊未訂距離門檻，故不另加數值判定。',
              '', f"群數：{result['cluster_count']}；折大小：{result['fold_sizes']}；d0：{result['d0']}。",
              f"時間（UTC）：{result['timestamp']}", f"預註冊 sha256：`{result['prereg_sha256']}`",
              f"程式 sha256：`{result['script_sha256']}`", '']
    return '\n'.join(lines)


def run():
    with R6.block_label_files(("valid_labels.csv", "test_labels.csv")):
        with R6.logging_to(ROOT / 'outputs' / 'round7c_log.txt'):
            R6.log('round7c: 載入 train 與無標籤 held-out 特徵')
            bundle = R6.load_bundle()
            y = bundle['y']
            specs = {c: R6.spec_for(c) for c in CONFIGS}
            names = {c: cache_names(specs[c]) for c in CONFIGS}
            # Check all eight config/member requirements before any training.
            missing = [name for values in names.values() for name in values if not R6.cache_path(name).is_file()]
            require(T.DEVICE == 'cuda' or not missing,
                    'round7c requires CUDA unless all eight member cache requirements exist; missing: ' + ', '.join(missing))
            for path in (R6.PATHS.cache, R6.PATHS.out):
                require(Path(path).resolve().is_relative_to(ROOT), 'writes must stay inside this worktree')
            full_feats = R6.build_features(bundle['train_df'], bundle['held'], specs['full'])
            require(full_feats['pool']['num'].shape[1] >= E.N_AUDIO_META, 'missing audio/meta columns')
            k = round(len(y) / 6)
            cid = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(full_feats['pool']['num'][:, :E.N_AUDIO_META])
            folds = [list(GroupKFold(5).split(np.zeros(len(y)), y, cid))]
            scores, full_P = {}, None
            for name in CONFIGS:
                R6.log(f'round7c: 訓練／讀取 {name} 的 fg 成員')
                feats = (full_feats if name == 'full' else
                         R6.build_features(bundle['train_df'], bundle['held'], specs[name]))
                cache_names(specs[name])
                try:
                    members = R6.train_members(specs[name], feats, y, folds, tag='fg', n_repeats=1)
                    oofs = [members[m][0][0] for m in R6.MEMBERS]
                    P = cross_val_predict(LogisticRegression(C=.05, max_iter=5000, class_weight='balanced'),
                                          T.stack_features(oofs), y, groups=cid, cv=GroupKFold(5), method='predict_proba')
                    scores[name] = {'grouped_cv': float(T.balanced_acc(y, P)),
                                    'members': {m: float(T.balanced_acc(y, members[m][0][0])) for m in R6.MEMBERS}}
                    if name == 'full':
                        full_P = P
                    R6.log(f"{name}: balanced accuracy={scores[name]['grouped_cv']:.6f}")
                    del members, oofs
                finally:
                    R6.free_gpu()
            spaces = B7.features(())['train']
            ids = pd.read_csv(B7.R7.PATHS.data / 'train_features.csv', usecols=['trackID'])['trackID'].to_numpy()
            require(len(spaces['audio']) == len(y) and np.array_equal(ids, bundle['train_df']['trackID'].to_numpy()),
                    'B7 audio rows/trackID order differ from bundle train')
            d0 = B7.train_scales(spaces)
            test_folds = [test for _, test in GroupKFold(5).split(np.zeros(len(y)), y, cid)]
            R6.log('round7c: 開始五折音訊平滑模擬')
            simulation = simulate(full_P, y, spaces['audio'], cid, test_folds, d0, B2.N_TARGETS, np.random.default_rng(0))
            for f in range(5):
                R6.log(f"模擬折 {f+1}: " + ', '.join(
                    f"{s} fidelity={simulation['schemes'][s]['folds'][f]['mean_fidelity']:.4f}" for s in SCHEMES))
            result = {'stage': 'round7c', 'timestamp': datetime.now(timezone.utc).isoformat(),
                      'prereg_sha256': R6.sha256(PREREG), 'script_sha256': R6.sha256(SCRIPT),
                      'classes': bundle['classes'], 'n_train': len(y), 'seed': 0,
                      'requested_cluster_count': k, 'cluster_count': len(np.unique(cid)),
                      'fold_sizes': [len(idx) for idx in test_folds], 'd0': d0,
                      'cache_names': names, 'references': REFERENCES, 'fidelity_reference': FIDELITY_REFERENCE,
                      'scores': scores, 'p1_verdict': p1_verdict(scores['full']['grouped_cv']),
                      'drop_t_title_minus_full': scores['drop_t_title']['grouped_cv'] - scores['full']['grouped_cv'],
                      'purity': purity(y, cid), 'simulation': simulation}
            R6.replace_file(ROOT / 'outputs' / 'round7c_results.json', R6.to_json(result) + '\n')
            R6.replace_file(ROOT / 'outputs' / 'round7c_summary.md', render_summary(result))
            R6.log('round7c 完成：P1 ' + result['p1_verdict'] + '；' + simulation['decision']['overall'])
            return result


def selftest():
    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    for g, expected in ((0., '強支持'), (.664, '強支持'), (np.nextafter(.664, 1), '部分支持'),
                        (.700, '部分支持'), (np.nextafter(.700, 1), '不支持'), (1., '不支持')):
        check(p1_verdict(g) == expected, 'P1 boundary')
    p = purity([0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 1, 2])
    check(p['n_groups'] == 3 and p['n_groups_at_least_two'] == 2 and
          p['weighted_majority_share'] == .8 and p['pure_group_fraction'] == .5 and
          p['size_distribution'] == {'min': 1, 'median': 2., 'max': 3}, 'hand-built purity')
    check(purity([0], [0])['weighted_majority_share'] is None, 'singleton purity')
    guard_cache_name('r6fg_text_lr_example_r0')
    try:
        guard_cache_name('r6loco_text_lr_example_r0')
    except ValueError:
        pass
    else:
        raise AssertionError('cache guard accepted wrong tag')
    rng = np.random.default_rng(17)
    cid = np.repeat(np.arange(50), 6)
    y = np.arange(300) % 3
    audio = rng.normal(size=(300, 5))
    P = rng.uniform(.01, 1, (300, 3))
    P /= P.sum(axis=1, keepdims=True)
    folds = [idx for _, idx in GroupKFold(5).split(np.zeros(300), y, cid)]
    sim = simulate(P, y, audio, cid, folds, {'audio': 1.}, 2, np.random.default_rng(0))
    for scheme in SCHEMES:
        s = sim['schemes'][scheme]
        check(len(s['folds']) == 5 and len(s['configs']) == 12, 'simulation shape')
        for f, fold in enumerate(s['folds']):
            targets = fold['targets']
            check(len(targets) == 2, 'target count')
            for t in targets:
                rows = folds[f][t['positions']]
                check(np.isclose(t['baseline_accuracy'], np.mean(P[rows].argmax(1) == y[rows])), 'baseline')
                check(0 <= t['fidelity'] <= 1 and (t['size'] == 15 if scheme == 'song' else t['size'] >= 15), 'target metadata')
            for c in sim['grid']:
                check(np.isclose(s['configs'][c['name']]['fold_means'][f],
                                 np.mean([t['deltas'][c['name']] for t in targets])), 'fold mean')
        for values in s['configs'].values():
            check(np.isclose(values['mean_delta'], np.mean(values['fold_means'])) and
                  values['positive_folds'] == sum(v > 0 for v in values['fold_means']), 'overall aggregation')
        for key, target_key in (('mean_target_size', 'size'), ('mean_fidelity', 'fidelity')):
            check(np.isclose(s[key], np.mean([np.mean([t[target_key] for t in f['targets']]) for f in s['folds']])), 'metadata aggregation')
    check(sim['decision'] == B2.judge(*(sim['schemes'][s]['configs'][B7.DEFAULT]['fold_means'] for s in SCHEMES)), 'decision')
    print('SELFTEST OK', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('selftest', 'run'))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    {'selftest': selftest, 'run': run}[args.command]()


if __name__ == '__main__':
    main()
