"""CPU-only artist-information diagnostic; held-out labels are scored once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

import round7a as R7
import round7b as B7

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
PREREG = ROOT / 'docs/preregistration_round9.md'
ALL_SPLITS = ('train', *R7.SPLITS)
LEVELS = ('L0', 'L0.5', 'L1', 'L2', 'L2b')


def inside(path):
    path = Path(path).resolve()
    R7.require(path.is_relative_to(ROOT), 'path must stay inside this worktree')
    return path


def identity():
    return {'prereg_sha256': R7.sha256(PREREG),
            'script_sha256': R7.sha256(Path(__file__)),
            'matcher_sha256': R7.sha256(Path(__file__).resolve().parent/'round9_match.py'),
            'timestamp': datetime.now(timezone.utc).isoformat()}


def read_groups(data=None, out=None):
    data = inside(R7.PATHS.data if data is None else data)
    out = inside(R7.PATHS.out if out is None else out)
    path = inside(out/'round9_groups.csv')
    meta = json.loads(inside(out/'round9_match.json').read_text(encoding='utf-8'))
    R7.require(meta['groups_sha256'] == R7.sha256(path), 'groups sha256 mismatch')
    frame = pd.read_csv(path, dtype={'split': str, 'trackID': str}, keep_default_na=False)
    R7.require(list(frame.columns) == ['split', 'trackID', 'group', 'matched'], 'invalid groups columns')
    R7.require(set(frame.split) == set(ALL_SPLITS), 'invalid split names')
    for col in ('group', 'matched'):
        a = pd.to_numeric(frame[col], errors='coerce').to_numpy(float)
        R7.require(np.isfinite(a).all() and (a == np.floor(a)).all(), 'invalid group/matched values')
        frame[col] = a.astype(np.int64)
    R7.require((frame.group >= 0).all() and frame.matched.isin([0, 1]).all(), 'invalid groups domain')
    result, expected_splits = {}, []
    for s in ALL_SPLITS:
        ids = pd.read_csv(inside(data/f'{s}_features.csv'), usecols=['trackID'],
                          dtype={'trackID': str}, keep_default_na=False).trackID
        rows = frame[frame.split == s]
        R7.require(len(ids) > 0 and ids.is_unique and ids.ne('').all(), 'invalid feature trackIDs')
        R7.require(rows.trackID.tolist() == ids.tolist(), f'{s}: trackID order mismatch')
        result[s] = (rows.group.to_numpy(), rows.matched.to_numpy(bool))
        expected_splits.extend([s]*len(ids))
    R7.require(frame.split.tolist() == expected_splits, 'split row order mismatch')
    unmatched = frame.loc[frame.matched == 0, 'group']
    R7.require(unmatched.is_unique and not set(unmatched) & set(frame.loc[frame.matched == 1, 'group']),
               'unmatched songs must have unique, exclusive groups')
    return result


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def compute_facts(groups):
    result = {'splits': {}, 'overlap': {}}
    artists = {s: set(g[m].tolist()) for s, (g, m) in groups.items()}
    for s, (g, m) in groups.items():
        _, sizes = np.unique(g[m], return_counts=True)
        result['splits'][s] = {'songs': len(g), 'matched_songs': int(m.sum()),
            'match_rate': fraction(m.sum(), len(g)), 'artists': len(sizes),
            'songs_per_artist': {'min': int(sizes.min()) if len(sizes) else None,
                'median': float(np.median(sizes)) if len(sizes) else None,
                'mean': float(sizes.mean()) if len(sizes) else None,
                'max': int(sizes.max()) if len(sizes) else None,
                'share_songs_ge2': fraction(sizes[sizes >= 2].sum(), len(g)),
                'share_songs_ge5': fraction(sizes[sizes >= 5].sum(), len(g)),
                'share_matched_songs_ge2': fraction(sizes[sizes >= 2].sum(), m.sum()),
                'share_matched_songs_ge5': fraction(sizes[sizes >= 5].sum(), m.sum())}}
    for target, reference in (('valid', 'train'), ('test', 'train'),
                              ('valid', 'test'), ('test', 'valid')):
        g, m = groups[target]
        common = artists[target] & artists[reference]
        n = int((m & np.isin(g, list(common))).sum())
        result['overlap'][f'{target}_in_{reference}'] = {
            'songs': n, 'song_share': fraction(n, len(g)),
            'matched_song_share': fraction(n, m.sum()), 'artists': len(common),
            'artist_share': fraction(len(common), len(artists[target]))}
    return result


def facts_table(facts):
    rows = []
    for s in ALL_SPLITS:
        f = facts['splits'][s]
        d = f['songs_per_artist']
        seen = facts['overlap'].get(f'{s}_in_train', {})
        rows.append([s, f['songs'], R7.r4(f['match_rate']), f['artists'],
                     '/'.join(R7.r4(d[k]) for k in ('min', 'median', 'mean', 'max')),
                     R7.r4(d['share_songs_ge2']), R7.r4(d['share_songs_ge5']),
                     R7.r4(seen.get('song_share'))])
    return R7.table(['split', '歌曲數', '比對率', '歌手數', '每歌手首數 min/median/mean/max',
                     '≥2 首占全部歌曲', '≥5 首占全部歌曲', 'train 已見歌曲占比'], rows)


def facts():
    with R7.block_label_files(('train_labels.csv', 'valid_labels.csv', 'test_labels.csv')):
        groups = read_groups()
        result = {**identity(), **compute_facts(groups),
                  'groups_sha256': R7.sha256(inside(R7.PATHS.out/'round9_groups.csv'))}
        R7.replace_file(inside(R7.PATHS.out/'round9_facts.json'), R7.to_json(result)+'\n')
    print('\n'.join(facts_table(result)), flush=True)
    print(R7.to_json(result['overlap']), flush=True)
    return result


def pool(probabilities, groups):
    p = np.asarray(probabilities, dtype=float)
    g = np.asarray(groups)
    R7.require(p.ndim == 2 and len(p) == len(g) and np.isfinite(p).all()
               and (p >= 0).all() and np.allclose(p.sum(1), 1), 'invalid probabilities')
    pred = p.argmax(1)
    for artist in np.unique(g):
        mask = g == artist
        if mask.sum() > 1:
            pred[mask] = np.log(np.clip(p[mask], 1e-9, 1)).mean(0).argmax()
    return pred


def train_table(groups, labels):
    g, matched = groups
    y = np.asarray(labels)
    R7.require(y.shape == g.shape and np.issubdtype(y.dtype, np.integer)
               and (y >= 0).all(), 'invalid train labels')
    lookup, pure, eligible = {}, 0, 0
    for artist in np.unique(g[matched]):
        values = y[(g == artist) & matched]
        lookup[int(artist)] = int(np.bincount(values).argmax())
        if len(values) >= 2:
            eligible += 1
            pure += int(len(np.unique(values)) == 1)
    return lookup, {'multi_song_artists': eligible, 'pure_fraction': fraction(pure, eligible)}


def lookup_prediction(groups, lookup, fallback):
    g, matched = groups
    pred = np.asarray(fallback).copy()
    seen = matched & np.isin(g, list(lookup))
    for i in np.flatnonzero(seen):
        pred[i] = lookup[int(g[i])]
    return pred, seen


def bootstrap(values, clusters, n_boot):
    """Reuse R7 for each split; pooled draws keep cross-split artists together."""
    cb = R7.cluster_bootstrap(values, clusters, n_boot=n_boot)
    sb = R7.song_bootstrap(values, n_boot=n_boot)
    # The song bootstrap keeps R7's split-stratified pooled interval. For the cluster bootstrap an artist
    # present in both splits must be drawn as one cluster, so the strata are: artists only in valid, only
    # in test, and in both.
    flat = np.concatenate([values[s] for s in R7.SPLITS])
    codes = np.concatenate([clusters[s] for s in R7.SPLITS])
    in_valid, in_test = set(np.unique(clusters['valid']).tolist()), set(np.unique(clusters['test']).tolist())
    both = np.isin(codes, sorted(in_valid & in_test))
    origin = np.concatenate([np.full(len(clusters[s]), s) for s in R7.SPLITS])
    strata = np.where(both, 'both', origin)
    cb['pooled'] = R7.cluster_bootstrap({k: flat[strata == k] for k in np.unique(strata)},
                                        {k: codes[strata == k] for k in np.unique(strata)},
                                        n_boot=n_boot)['pooled']
    return cb, sb


def assemble(predictions, labels, groups, seen, lookup, head, n_boot=10000):
    """Pure scoring: no loading, mutation of inputs, training, or filesystem I/O."""
    scopes = (*R7.SPLITS, 'pooled')
    ys = {s: np.asarray(labels[s]) for s in R7.SPLITS}
    clusters = {s: groups[s][0] for s in R7.SPLITS}
    for s in R7.SPLITS:
        R7.require(ys[s].shape == clusters[s].shape and len(ys[s]) > 0, 'labels/groups mismatch')
        R7.require(np.asarray(seen[s]).shape == ys[s].shape, 'seen mask mismatch')
    ys['pooled'] = np.concatenate([ys[s] for s in R7.SPLITS])
    masks = {s: np.asarray(seen[s], dtype=bool) for s in R7.SPLITS}
    masks['pooled'] = np.concatenate([masks[s] for s in R7.SPLITS])
    preds, correct = {}, {}
    result = {**head, 'metrics': {}, 'comparisons': {}, 'diagnostics': {}, 'guards': {},
              'n': {s: len(ys[s]) for s in scopes},
              'bootstrap': {'draws': n_boot, 'seed': 0, 'pooled': 'cluster: strata valid-only / test-only / both, shared artists drawn together; song: stratified by split'}}
    for level in LEVELS:
        preds[level] = {s: np.asarray(predictions[level][s]) for s in R7.SPLITS}
        for s in R7.SPLITS:
            R7.require(preds[level][s].shape == ys[s].shape, 'prediction shape mismatch')
        preds[level]['pooled'] = np.concatenate([preds[level][s] for s in R7.SPLITS])
        correct[level] = {s: (preds[level][s] == ys[s]).astype(float) for s in scopes}
        result['metrics'][level] = {}
        for s in scopes:
            c, mask = correct[level][s], masks[s]
            result['metrics'][level][s] = {'accuracy': float(c.mean()), 'n': len(c),
                'seen': {'n': int(mask.sum()), 'accuracy': float(c[mask].mean()) if mask.any() else None},
                'unseen': {'n': int((~mask).sum()), 'accuracy': float(c[~mask].mean()) if (~mask).any() else None}}
        if level == 'L0':
            continue
        diff = {s: correct[level][s] - correct['L0'][s] for s in R7.SPLITS}
        cb, sb = bootstrap(diff, clusters, n_boot)
        result['comparisons'][level] = {'delta': {s: cb[s]['mean'] for s in scopes},
            'cluster_bootstrap': cb, 'song_bootstrap': sb,
            'mcnemar': {s: R7.mcnemar(ys[s], preds['L0'][s], preds[level][s]) for s in scopes}}
    cb, sb = bootstrap({s: correct['L0'][s] for s in R7.SPLITS}, clusters, n_boot)
    result['c6_ci'] = {}
    for s in scopes:
        width = sb[s]['high'] - sb[s]['low']
        result['c6_ci'][s] = {'cluster': cb[s], 'song': sb[s],
            'width_ratio': (cb[s]['high'] - cb[s]['low']) / width if width else None}
    for level, expected in (('L0', (.6933, .5421)), ('L0.5', (.7067, .5748))):
        result['guards'][level] = {s: round(result['metrics'][level][s]['accuracy'], 4) == value
                                    for s, value in zip(R7.SPLITS, expected)}
    agreement_n, agreement_correct = 0, 0
    for s in R7.SPLITS:
        g, matched = groups[s]
        eligible = [a for a in np.unique(g[matched]) if ((g == a) & matched).sum() >= 2]
        pure = sum(len(np.unique(ys[s][(g == a) & matched])) == 1 for a in eligible)
        mask = masks[s]
        agree = sum(int(ys[s][i] == lookup[int(g[i])]) for i in np.flatnonzero(mask))
        agreement_n += int(mask.sum())
        agreement_correct += agree
        old, new = correct['L0'][s].astype(bool), correct['L1'][s].astype(bool)
        changed = preds['L0'][s] != preds['L1'][s]
        result['diagnostics'][s] = {'multi_song_matched_artists': len(eligible),
            'pure_artist_fraction': fraction(pure, len(eligible)),
            'seen_label_agreement': {'n': int(mask.sum()), 'agree': agree, 'fraction': fraction(agree, mask.sum())},
            'L1_changes': {'changed': int(changed.sum()),
                'wrong_to_right': int((changed & ~old & new).sum()),
                'right_to_wrong': int((changed & old & ~new).sum()),
                'wrong_to_wrong': int((changed & ~old & ~new).sum())}}
    g_all = np.concatenate([groups[s][0] for s in R7.SPLITS])
    m_all = np.concatenate([groups[s][1] for s in R7.SPLITS])
    eligible = [a for a in np.unique(g_all[m_all]) if ((g_all == a) & m_all).sum() >= 2]
    pure = sum(len(np.unique(ys['pooled'][(g_all == a) & m_all])) == 1 for a in eligible)
    result['diagnostics']['pooled'] = {'multi_song_matched_artists': len(eligible),
        'pure_artist_fraction': fraction(pure, len(eligible)),
        'seen_label_agreement': {'n': agreement_n,
        'agree': agreement_correct, 'fraction': fraction(agreement_correct, agreement_n)}}
    return result


def ci(interval):
    return f"[{R7.r4(interval['low'])}, {R7.r4(interval['high'])}]"


def render_summary(result):
    lines = ['# 第 9 輪：外部歌手資訊（包含 valid／test）', '',
        '**本輪連 valid／test 都使用外部歌手身分，改變了題目；數字不能與主路線或舊的 52% 直接比較。**', '',
        'C6 為主路線最終模型。本輪不使用 GPU，不訓練神經或 boosted 模型；R7.preload 會以快取重建 CPU 線性集成。', '',
        '## 不用標籤的事實', '']
    lines += facts_table(result['facts'])
    lines += ['', '歌曲占比的分母為該 split 全部歌曲；歌手占比的分母為成功匹配的歌手。無樣本記為 n/a。', '']
    lines += R7.table(['重疊方向', '歌曲數', '歌曲占比', '匹配歌曲占比', '歌手數', '匹配歌手占比'],
        [[key, row['songs'], R7.r4(row['song_share']), R7.r4(row['matched_song_share']),
          row['artists'], R7.r4(row['artist_share'])] for key, row in result['facts']['overlap'].items()])
    lines += ['', '## 分層準確率', '',
        'L0：C6；L0.5：7B 事前預設平滑；L1：split 內同歌手對數機率平均；L2：train 多數曲風查表，回退 L1；L2b：次要分析，回退 L0。', '']
    lines += R7.table(['層級', 'valid', 'test', '合併', 'valid 已見 / 未見', 'test 已見 / 未見', '合併 已見 / 未見'],
        [[level] + [R7.r4(m[s]['accuracy']) for s in (*R7.SPLITS, 'pooled')] +
         [f"{R7.r4(m[s]['seen']['accuracy'])} / {R7.r4(m[s]['unseen']['accuracy'])}"
          for s in (*R7.SPLITS, 'pooled')] for level, m in result['metrics'].items()])
    lines += ['', '子集樣本數（所有層級相同）：', '']
    lines += R7.table(['split', '全部', '已見', '未見'],
        [[s, m['n'], m['seen']['n'], m['unseen']['n']] for s, m in result['metrics']['L0'].items()])
    lines += ['', '## 相對 L0 的增益', '',
        'Bootstrap 10000 次、seed 0、百分位 95% CI；各 split 分開計算，合併以共用歌手群號整群重抽，保留跨 split 相依。未匹配歌曲各自一群。McNemar 是逐首的 exact 檢定，未校正群內相依。', '']
    lines += R7.table(['層級 − L0', 'split', 'Δ', '歌手群集 CI', '逐首 CI', 'McNemar p'],
        [[level, s, R7.r4(c['delta'][s]), ci(c['cluster_bootstrap'][s]),
          ci(c['song_bootstrap'][s]), f"{c['mcnemar'][s]['p']:.6g}"]
         for level, c in result['comparisons'].items() for s in (*R7.SPLITS, 'pooled')])
    lines += ['', '## 診斷', '', f"Train 多首歌手純度：{result['train_purity']}。", '']
    lines += R7.table(['split', '≥2 首匹配歌手', '純歌手比例', '已見歌曲數', '標籤與 train 一致比例'],
        [[s, d.get('multi_song_matched_artists'), R7.r4(d.get('pure_artist_fraction')),
          d['seen_label_agreement']['n'], R7.r4(d['seen_label_agreement']['fraction'])]
         for s, d in result['diagnostics'].items()])
    lines += ['', 'L1 相對 L0 的預測改變：', '']
    lines += R7.table(['split', '改變數', '錯→對', '對→錯', '錯→錯'],
        [[s] + [result['diagnostics'][s]['L1_changes'][k] for k in
            ('changed', 'wrong_to_right', 'right_to_wrong', 'wrong_to_wrong')] for s in R7.SPLITS])
    lines += ['', '## C6 信賴區間比較', '']
    lines += R7.table(['split', '歌手群集 CI', '逐首 CI', '寬度比（群集／逐首）'],
        [[s, ci(d['cluster']), ci(d['song']), R7.r4(d['width_ratio'])] for s, d in result['c6_ci'].items()])
    lines += ['', '## 守門（僅記錄，不中止）', '', str(result['guards']), '',
              '四位小數期望：L0 valid 0.6933／test 0.5421；L0.5 valid 0.7067／test 0.5748。', '',
              '## 可追溯性', '']
    for key in ('prereg_sha256', 'script_sha256', 'matcher_sha256', 'facts_sha256'):
        lines.append(f"{key}：`{result[key]}`  ")
    return '\n'.join(lines) + '\n'


def final():
    out = inside(R7.PATHS.out)
    R7.require(not any(inside(out/name).exists() for name in
        ('round9.started', 'round9_results.json', 'round9_summary.md')), 'round9 already started; refusing rerun')
    facts_path = inside(out/'round9_facts.json')
    R7.require(facts_path.is_file(), 'facts file missing')
    with R7.block_label_files(('valid_labels.csv', 'test_labels.csv')):
        probs, _, _, _, classes = R7.preload()
        P = probs['C6']['R5']
        groups = read_groups()
        y_train, train_classes = R7.load_labels('train')
        R7.require(list(train_classes) == list(classes), 'train class order mismatch')
        lookup, purity = train_table(groups['train'], y_train)
        saved_facts = json.loads(facts_path.read_text(encoding='utf-8'))
        computed = compute_facts(groups)
        for key in computed:
            R7.require(saved_facts[key] == computed[key], 'facts do not match current groups')
        R7.require(saved_facts['groups_sha256'] == R7.sha256(inside(out/'round9_groups.csv')), 'stale facts groups hash')
        head = {**identity(), 'stage': 'round9_final', 'facts': saved_facts,
                'facts_sha256': R7.sha256(facts_path), 'train_purity': purity,
                'classes': classes, 'groups_sha256': saved_facts['groups_sha256']}
        selection_path = inside(out/'round7b_selection.json')
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        head['selection_sha256'] = R7.sha256(selection_path)
        config = next(c for c in B7.GRID if c['name'] == B7.DEFAULT)
        head['smoothing'] = {'config': config, 'd0': selection['d0']}
        spaces = B7.features(R7.SPLITS)
        predictions = {level: {} for level in LEVELS}
        seen = {}
        for s in R7.SPLITS:
            R7.require(P[s].shape == (len(groups[s][0]), 8), 'C6 probability shape mismatch')
            predictions['L0'][s] = P[s].argmax(1)
            predictions['L0.5'][s] = B7.smooth(P[s], B7.distances(spaces[s]), selection['d0'], config).argmax(1)
            predictions['L1'][s] = pool(P[s], groups[s][0])
            predictions['L2'][s], seen[s] = lookup_prediction(groups[s], lookup, predictions['L1'][s])
            predictions['L2b'][s], _ = lookup_prediction(groups[s], lookup, predictions['L0'][s])
        rng = np.random.default_rng(0)
        fake = {s: rng.integers(0, 8, len(P[s])) for s in R7.SPLITS}
        dry = assemble(predictions, fake, groups, seen, lookup, head)
        R7.to_json(dry)
        render_summary(dry)
        R7.write_new(inside(out/'round9.started'), R7.to_json(head)+'\n')
    result = dict(head)
    try:
        labels = {}
        result['labels_loaded'] = []
        for s in R7.SPLITS:
            labels[s] = R7.load_labels(s, classes)[0]
            result['labels_loaded'].append(s)
        result.update(assemble(predictions, labels, groups, seen, lookup, head))
        text, summary = R7.to_json(result), render_summary(result)
        R7.write_new(inside(out/'round9_results.json'), text+'\n')
        R7.write_new(inside(out/'round9_summary.md'), summary)
        R7.replace_file(inside(out/'round9_log.txt'), R7.to_json({**identity(),
            'facts_sha256': head['facts_sha256'], 'status': 'complete', 'guards': result['guards']})+'\n')
        print(summary, flush=True)
        return result
    except BaseException as exc:
        result['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        try:
            R7.replace_file(inside(out/'round9_results.failed.json'), R7.to_json(result)+'\n')
        except BaseException as dump_error:
            print(f'failed-result dump failed: {dump_error}', file=sys.stderr, flush=True)
        raise


def selftest():
    p = np.array([[.51, .49], [.01, .99], [.8, .2]])
    assert pool(p, np.array([0, 0, 1])).tolist() == [1, 1, 0]
    g = (np.array([0, 2, 3]), np.array([True, True, False]))
    assert lookup_prediction(g, {0: 1}, np.array([0, 0, 1]))[0].tolist() == [1, 0, 1]
    assert lookup_prediction(g, {0: 1}, np.array([0, 1, 0]))[0].tolist() == [1, 1, 0]
    groups = {'train': (np.array([0, 0, 1, 4]), np.array([1, 1, 1, 0], bool)),
              'valid': (np.array([0, 2, 2, 5]), np.array([1, 1, 1, 0], bool)),
              'test': (np.array([0, 2, 3, 6]), np.array([1, 1, 1, 0], bool))}
    f = compute_facts(groups)
    assert f['overlap']['valid_in_train']['song_share'] == .25
    assert f['overlap']['valid_in_train']['artist_share'] == .5
    assert f['overlap']['valid_in_test']['song_share'] == .75
    assert f['overlap']['test_in_valid']['song_share'] == .5
    lookup, purity = train_table(groups['train'], np.array([1, 0, 1, 0]))
    assert lookup[0] == 0 and purity['pure_fraction'] == 0
    rng = np.random.default_rng(7)
    predictions = {level: {} for level in LEVELS}
    labels, seen = {}, {}
    for s in R7.SPLITS:
        probabilities = rng.uniform(.1, 1, (4, 8))
        probabilities /= probabilities.sum(1, keepdims=True)
        labels[s] = rng.integers(0, 8, 4)
        predictions['L0'][s] = probabilities.argmax(1)
        predictions['L0.5'][s] = predictions['L0'][s].copy()
        predictions['L1'][s] = pool(probabilities, groups[s][0])
        predictions['L2'][s], seen[s] = lookup_prediction(groups[s], lookup, predictions['L1'][s])
        predictions['L2b'][s], _ = lookup_prediction(groups[s], lookup, predictions['L0'][s])
    head = {'facts': f, 'train_purity': purity,
            **{k: 'synthetic' for k in ('prereg_sha256', 'script_sha256', 'matcher_sha256', 'facts_sha256')}}
    result = assemble(predictions, labels, groups, seen, lookup, head, n_boot=100)
    saved = json.loads(R7.to_json(result))
    assert saved['n']['pooled'] == 8
    assert saved['comparisons']['L0.5']['delta']['pooled'] == 0
    assert '改變了題目' in render_summary(saved)
    with tempfile.TemporaryDirectory(prefix='round9_selftest_', dir=ROOT) as temporary:
        base = Path(temporary)
        data, out = base/'data', base/'outputs'
        data.mkdir()
        out.mkdir()
        records = []
        for s in ALL_SPLITS:
            ids = [s+str(i) for i in range(4)]
            pd.DataFrame({'trackID': ids}).to_csv(data/f'{s}_features.csv', index=False)
            records.extend((s, t, int(a), int(m)) for t, a, m in zip(ids, *groups[s]))
        frame = pd.DataFrame(records, columns=['split', 'trackID', 'group', 'matched'])
        path = out/'round9_groups.csv'
        frame.to_csv(path, index=False)
        meta_path = out/'round9_match.json'
        meta_path.write_text(R7.to_json({'groups_sha256': R7.sha256(path)}), encoding='utf-8')
        loaded = read_groups(data, out)
        assert np.array_equal(loaded['valid'][0], groups['valid'][0])
        frame.iloc[[1, 0, *range(2, len(frame))]].to_csv(path, index=False)
        meta_path.write_text(R7.to_json({'groups_sha256': R7.sha256(path)}), encoding='utf-8')
        try:
            read_groups(data, out)
        except ValueError as exc:
            assert 'order mismatch' in str(exc)
        else:
            raise AssertionError('shuffled groups accepted')
    print('SELFTEST OK', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('selftest', 'facts', 'final'))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    {'selftest': selftest, 'facts': facts, 'final': final}[args.command]()


if __name__ == '__main__':
    main()
