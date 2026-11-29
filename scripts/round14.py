"""Round 14: train-only artist learning curves (CPU).

python scripts/round14.py {selftest,final}
Authoritative specification: docs/preregistration_round14.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import curve_fit
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

import round11 as R11
from round13 import restricted_train_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PREREG = ROOT / 'docs/preregistration_round14.md'
VECT = [f'vect_{i}' for i in range(1, 149)]
FRACTIONS = (0.125, 0.25, 0.5, 0.75, 1.0)
ARTIST_CONFIGS = tuple(f'A{f}' for f in FRACTIONS)
CONFIGS = ARTIST_CONFIGS + ('S50',)
METRICS = ('song_acc', 'song_bacc', 'merged_acc', 'mean_train_artists', 'mean_train_songs')
RESULT_FILES = ('round14_results.json', 'round14_summary.md', 'round14_log.txt')


def artist_subsamples(y, groups, rng):
    """Return nested positional indices, sharing one permutation per genre.

    Genres and artist IDs are sorted before drawing; selected rows retain the
    input order. In particular A1.0 is exactly the complete input sequence.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    assert y.ndim == groups.ndim == 1 and len(y) == len(groups) and len(y)
    for artist in np.unique(groups):
        assert len(np.unique(y[groups == artist])) == 1, 'artist has multiple genres'
    selected = {name: [] for name in ARTIST_CONFIGS}
    for genre in np.unique(y):
        artists = np.unique(groups[y == genre])
        rng.shuffle(artists)
        for f, name in zip(FRACTIONS, ARTIST_CONFIGS):
            selected[name].extend(artists[:max(1, int(np.ceil(f * len(artists))))])
    return {name: (np.arange(len(y)) if name == 'A1.0' else
                   np.flatnonzero(np.isin(groups, artists)))
            for name, artists in selected.items()}


def song_subsample(groups, rng):
    """Keep ceil(n/2) songs per artist using one fold RNG, in input row order."""
    groups = np.asarray(groups)
    assert groups.ndim == 1 and len(groups)
    keep = np.zeros(len(groups), dtype=bool)
    for artist in np.unique(groups):
        rows = np.flatnonzero(groups == artist)
        rng.shuffle(rows)
        keep[rows[:max(1, int(np.ceil(0.5 * len(rows))))]] = True
    return np.flatnonzero(keep)


def interpret_d(deltas):
    values = np.asarray(deltas, dtype=float)
    assert values.shape == (5,) and np.isfinite(values).all()
    mean = float(np.mean(values))
    if mean >= 0.02 and np.count_nonzero(values > 0) >= 4:
        return '仍受歌手數限制'
    if mean < 0.01:
        return '已趨平'
    return '部分趨平'


def interpret_e(deltas):
    values = np.asarray(deltas, dtype=float)
    assert values.shape == (5,) and np.isfinite(values).all()
    mean = float(np.mean(values))
    if mean >= 0.01 and np.count_nonzero(values > 0) >= 4:
        return '同樣的歌數，多一些歌手比較有用'
    if mean <= -0.01 and np.count_nonzero(values < 0) >= 4:
        return '同樣的歌數，每位歌手多一些歌比較有用'
    return '差不多'


def cv_repeat(df, repeat, configs, log):
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    song = {name: np.full(len(df), -1) for name in configs}
    merged = {name: np.full(len(df), -1) for name in configs}
    sizes = {name: [] for name in configs}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    for fold, (itr, ite) in enumerate(cv.split(df, y, groups)):
        assert not set(groups[itr]) & set(groups[ite]), 'group leaked across folds'
        subsets = artist_subsamples(y[itr], groups[itr],
                                    np.random.default_rng(1000 + 10 * repeat + fold))
        if 'S50' in configs:
            subsets['S50'] = song_subsample(groups[itr],
                                           np.random.default_rng(2000 + 10 * repeat + fold))
        heldout = df.iloc[ite]
        for name in configs:
            rows = itr[subsets[name]]
            assert np.array_equal(np.unique(y[rows]), classes), 'subsample missing a class'
            sub = df.iloc[rows]
            btr, bte = R11.song_blocks(sub, heldout, VECT)
            # fit_predict reuses R11.song_matrix internally, including W4 weights.
            s, m, _ = R11.fit_predict('W', 4.0, btr, bte, y[rows],
                                     groups[rows], groups[ite], classes)
            song[name][ite], merged[name][ite] = s, m
            counts = {'repeat': repeat, 'fold': fold,
                      'train_artists': int(len(np.unique(groups[rows]))),
                      'train_songs': int(len(rows))}
            sizes[name].append(counts)
            log(f'{name} repeat={repeat} fold={fold} '
                f'artists={counts["train_artists"]} songs={counts["train_songs"]} done')
    result = {}
    for name in configs:
        assert (song[name] >= 0).all() and (merged[name] >= 0).all()
        result[name] = {
            'repeat': repeat,
            'song_acc': float(accuracy_score(y, classes[song[name]])),
            'song_bacc': float(balanced_accuracy_score(y, classes[song[name]])),
            'merged_acc': float(accuracy_score(y, classes[merged[name]])),
            'mean_train_artists': float(np.mean([s['train_artists'] for s in sizes[name]])),
            'mean_train_songs': float(np.mean([s['train_songs'] for s in sizes[name]])),
            'fold_sizes': sizes[name],
        }
    return result


def power_law(n, a, b, c):
    return a - b * np.asarray(n, dtype=float) ** (-c)


def fit_curve(summary):
    n = [summary[name]['mean_train_artists']['mean'] for name in ARTIST_CONFIGS]
    acc = [summary[name]['song_acc']['mean'] for name in ARTIST_CONFIGS]
    try:
        params, _ = curve_fit(power_law, n, acc, p0=(0.8, 1.0, 0.5),
                              bounds=([0, 0, 0.01], [1, np.inf, 3]), maxfev=50000)
        predictions = power_law([486, 972], *params)
        if not (np.isfinite(params).all() and np.isfinite(predictions).all()):
            raise ValueError('non-finite power-law fit')
        return {'a': float(params[0]), 'b': float(params[1]), 'c': float(params[2]),
                'predictions': {'486': float(predictions[0]), '972': float(predictions[1])},
                'n': n, 'song_acc': acc}
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}', 'n': n, 'song_acc': acc}


def render_summary(result):
    lines = ['# 第 14 輪（診斷）：以歌手數量為軸的學習曲線', '',
             '只用 train、CPU；W4，5×5 StratifiedGroupKFold，repeat seed 0–4。',
             '登記：`docs/preregistration_round14.md`。A1.0／W4 守門：5 個 repeat 通過。', '',
             '| 配置 | 逐首 acc（主要） | 逐首 balanced acc | 合併 acc | 平均訓練歌手數 | 平均訓練歌數 |',
             '|---|---|---|---|---|---|']
    for name in CONFIGS:
        metrics = result['summary'][name]
        cells = [f"{metrics[m]['mean']:.4f} [{metrics[m]['min']:.4f}, {metrics[m]['max']:.4f}]"
                 for m in METRICS[:3]]
        cells += [f"{metrics[m]['mean']:.2f}" for m in METRICS[3:]]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines += ['', '準確率為 5 個 repeat 的平均 [最小, 最大]；訓練數量為 25 折平均。',
              'A 為依曲風分層、巢狀的整位歌手抽樣；S50 保留全部歌手、每位 ceil(一半) 首歌。',
              'S50 與 A0.5 的歌數接近但不完全相同，實際數量如上。', '',
              '| repeat | D：A1.0 − A0.5 逐首 acc | E：S50 − A0.5 逐首 acc |',
              '|---|---|---|']
    for r in range(5):
        lines.append(f"| {r} | {result['D'][r] * 100:+.2f} pt | {result['E'][r] * 100:+.2f} pt |")
    for key in ('D', 'E'):
        values = np.asarray(result[key])
        lines += ['', f"**{key} 判讀（登記 §6）**：{result['interpretations'][key]}；"
                  f"平均 {np.mean(values) * 100:+.2f} pt、"
                  f"{np.count_nonzero(values > 0)}/5 為正、{np.count_nonzero(values < 0)}/5 為負。"]
    fit = result['power_law']
    if 'error' in fit:
        lines += ['', f"冪次曲線擬合失敗：{fit['error']}"]
    else:
        lines += ['', f"冪次曲線 acc(n) = a − b·n^(−c)：a={fit['a']:.6f}、"
                  f"b={fit['b']:.6f}、c={fit['c']:.6f}；"
                  f"n=486：{fit['predictions']['486']:.4f}；n=972：{fit['predictions']['972']:.4f}。"]
    lines += ['此擬合及外推只供描述參考，不作模型選擇或成績。', '']
    for key in ('prereg_sha256', 'script_sha256', 'round9_groups_sha256', 'sklearn_version', 'timestamp'):
        lines.append(f'{key}：`{result[key]}`  ')
    return '\n'.join(lines) + '\n'


def final():
    if any((OUT / name).exists() for name in RESULT_FILES):
        raise SystemExit('round14 results exist; refusing overwrite')
    started, logs = time.monotonic(), []

    def log(message):
        line = f'[{time.monotonic() - started:8.1f}s] {message}'
        logs.append(line)
        print(line, flush=True)

    identity = {'prereg_sha256': R11.sha256(PREREG),
                'script_sha256': R11.sha256(Path(__file__)),
                'round9_groups_sha256': R11.sha256(OUT / 'round9_groups.csv'),
                'sklearn_version': sklearn.__version__,
                'timestamp': datetime.now(timezone.utc).isoformat()}
    reference = json.loads((OUT / 'round12_gate.json').read_text(encoding='utf-8'))
    if reference.get('passed') is not True:
        raise SystemExit('round12 gate not passed')
    if reference.get('round9_groups_sha256') != identity['round9_groups_sha256']:
        raise SystemExit('round12 gate groups hash mismatch')
    ref_rows = reference['per_repeat']['W4']
    if len(ref_rows) != 5 or [row['repeat'] for row in ref_rows] != list(range(5)):
        raise SystemExit('invalid round12 W4 repeats')
    with restricted_train_features():
        df = R11.load()
    baseline = [cv_repeat(df, r, ('A1.0',), log)['A1.0'] for r in range(5)]
    for actual, expected in zip(baseline, ref_rows):
        for metric in ('song_acc', 'merged_acc'):
            if not (np.isfinite(expected[metric]) and np.isfinite(actual[metric]) and
                    abs(actual[metric] - expected[metric]) < 1e-12):
                raise SystemExit(f"W4 gate failed: repeat {actual['repeat']} {metric}: "
                                 f"{actual[metric]} vs {expected[metric]}; nothing written")
    log('W4 gate passed for all five repeats')
    per_repeat = {name: [] for name in CONFIGS}
    per_repeat['A1.0'] = baseline
    remaining = tuple(name for name in CONFIGS if name != 'A1.0')
    for r in range(5):
        rows = cv_repeat(df, r, remaining, log)
        for name in remaining:
            per_repeat[name].append(rows[name])
    summary = {name: {m: {'mean': float(np.mean([row[m] for row in rows])),
                          'min': float(min(row[m] for row in rows)),
                          'max': float(max(row[m] for row in rows))} for m in METRICS}
               for name, rows in per_repeat.items()}
    d = [baseline[r]['song_acc'] - per_repeat['A0.5'][r]['song_acc'] for r in range(5)]
    e = [per_repeat['S50'][r]['song_acc'] - per_repeat['A0.5'][r]['song_acc'] for r in range(5)]
    result = {**identity, 'stage': 'round14_final', 'gate_passed': True,
              'per_repeat': per_repeat, 'summary': summary, 'D': d, 'E': e,
              'interpretations': {'D': interpret_d(d), 'E': interpret_e(e)},
              'power_law': fit_curve(summary), 'seconds': time.monotonic() - started}
    encode = lambda obj: json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    log(encode(identity))
    log(encode(result))
    contents = (encode(result) + '\n', render_summary(result), '\n'.join(logs) + '\n')
    # Reserve all destinations exclusively before writing any content, as in R13.
    handles = []
    try:
        for name in RESULT_FILES:
            handles.append((OUT / name).open('x', encoding='utf-8'))
        for handle, content in zip(handles, contents):
            handle.write(content)
    finally:
        for handle in handles:
            handle.close()
    print(contents[1], flush=True)


def selftest():
    """Synthetic arrays only; no data or output files are read or written."""
    groups, y = [], []
    for genre, count in (('b', 9), ('a', 3), ('c', 1)):
        for artist in range(count):
            n = artist % 5 + 1
            groups.extend([f'{genre}{artist}'] * n)
            y.extend([genre] * n)
    groups, y = np.asarray(groups), np.asarray(y)
    # Interleave the synthetic input to test original-order retention.
    order = np.random.default_rng(7).permutation(len(y))
    groups, y = groups[order], y[order]
    subsets = artist_subsamples(y, groups, np.random.default_rng(1000))
    again = artist_subsamples(y, groups, np.random.default_rng(1000))
    reversed_rows = artist_subsamples(y[::-1], groups[::-1], np.random.default_rng(1000))
    previous = set()
    for f, name in zip(FRACTIONS, ARTIST_CONFIGS):
        rows = subsets[name]
        np.testing.assert_array_equal(rows, again[name])
        assert np.all(np.diff(rows) > 0)
        chosen = set(groups[rows])
        assert previous <= chosen
        assert chosen == set(groups[::-1][reversed_rows[name]])
        previous = chosen
        for genre in np.unique(y):
            total = len(np.unique(groups[y == genre]))
            assert len(np.unique(groups[rows][y[rows] == genre])) == max(1, int(np.ceil(f * total)))
    np.testing.assert_array_equal(subsets['A1.0'], np.arange(len(y)))
    np.testing.assert_array_equal(y[subsets['A1.0']], y)
    np.testing.assert_array_equal(groups[subsets['A1.0']], groups)
    rows = song_subsample(groups, np.random.default_rng(2000))
    np.testing.assert_array_equal(rows, song_subsample(groups, np.random.default_rng(2000)))
    assert np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(np.unique(groups[rows]), np.unique(groups))
    for artist in np.unique(groups):
        assert np.count_nonzero(groups[rows] == artist) == int(np.ceil(np.count_nonzero(groups == artist) / 2))
    assert interpret_d([.02] * 5) == '仍受歌手數限制'
    assert interpret_d([np.nextafter(.02, 0)] * 5) == '部分趨平'
    assert interpret_d([.025] * 4 + [0.]) == '仍受歌手數限制'
    assert interpret_d([.05] * 3 + [0., 0.]) == '部分趨平'
    assert interpret_d([.01] * 5) == '部分趨平'
    assert interpret_d([np.nextafter(.01, 0)] * 5) == '已趨平'
    assert interpret_d([0.] * 5) == '已趨平'
    for sign, expected in ((1, '同樣的歌數，多一些歌手比較有用'),
                           (-1, '同樣的歌數，每位歌手多一些歌比較有用')):
        assert interpret_e([sign * .01] * 5) == expected
        assert interpret_e([sign * .0125] * 4 + [0.]) == expected
        assert interpret_e([sign * .03] * 3 + [0., 0.]) == '差不多'
        assert interpret_e([sign * np.nextafter(.01, 0)] * 5) == '差不多'
    assert interpret_e([0.] * 5) == '差不多'
    print('selftest ok', flush=True)


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    args = parser.parse_args(argv)
    {'selftest': selftest, 'final': final}[args.stage]()


if __name__ == '__main__':
    main()
