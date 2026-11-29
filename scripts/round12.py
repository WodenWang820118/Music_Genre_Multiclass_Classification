"""Round 12: preregistered CPU W4 versus C6; run without -I.

python scripts/round12.py {selftest,gate,final}
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import round7a as R7
import round9 as R9
import round11 as R11

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PREREG = ROOT / 'docs/preregistration_round12.md'
VECT = [f'vect_{i}' for i in range(1, 149)]
FEATURES = ['trackID', 'tags'] + VECT
SPLITS = R7.SPLITS
SCOPES = (*SPLITS, 'pooled')
MODELS = ('W4-L1', 'C6-L1', 'W4-L0', 'C6-L0')


def identity():
    return {'prereg_sha256': R7.sha256(PREREG),
            'script_sha256': R7.sha256(Path(__file__)),
            'round9_groups_sha256': R7.sha256(OUT / 'round9_groups.csv'),
            'sklearn_version': sklearn.__version__,
            'timestamp': datetime.now(timezone.utc).isoformat()}


@contextmanager
def restricted_train_features():
    """Keep R11.load's joins, but never load excluded feature columns."""
    original = pd.read_csv

    def read(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == 'train_features.csv':
            kwargs['usecols'] = FEATURES
        return original(path, *args, **kwargs)

    pd.read_csv = read
    try:
        yield
    finally:
        pd.read_csv = original


def cv_repeat(df, cfg, C, repeat):
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    song, merged = np.full(len(df), -1), np.full(len(df), -1)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    for itr, ite in cv.split(df, y, groups):
        R7.require(not set(groups[itr]) & set(groups[ite]), 'group leaked across folds')
        btr, bte = R11.song_blocks(df.iloc[itr], df.iloc[ite], VECT)
        s, m, _ = R11.fit_predict(cfg, C, btr, bte, y[itr], groups[itr], groups[ite], classes)
        song[ite], merged[ite] = s, m
    R7.require((song >= 0).all() and (merged >= 0).all(), 'incomplete CV predictions')
    return {'repeat': repeat,
            'song_acc': float(accuracy_score(y, classes[song])),
            'song_bacc': float(balanced_accuracy_score(y, classes[song])),
            'merged_acc': float(accuracy_score(y, classes[merged])),
            'merged_bacc': float(balanced_accuracy_score(y, classes[merged]))}


def gate():
    with R7.block_label_files(('valid_labels.csv', 'test_labels.csv')):
        with restricted_train_features():
            df = R11.load()
        baseline = cv_repeat(df, 'B', 1.0, 0)
        reference = json.loads((OUT / 'round10_results.json').read_text(encoding='utf-8'))['per_repeat']['B'][0]
        for metric in R11.METRICS:
            R7.require(np.isfinite(baseline[metric]) and
                       abs(baseline[metric] - reference[metric]) < 1e-12,
                       f'pipeline gate failed: {metric}: {baseline[metric]} vs {reference[metric]}')
        rows = [cv_repeat(df, 'W', 4.0, r) for r in range(5)]
        summary = {m: {'mean': float(np.mean([r[m] for r in rows])),
                       'min': float(min(r[m] for r in rows)),
                       'max': float(max(r[m] for r in rows))}
                   for m in ('song_acc', 'merged_acc')}
        result = {**identity(), 'stage': 'round12_gate', 'passed': True,
                  'pipeline': baseline, 'reference': {m: reference[m] for m in R11.METRICS},
                  'per_repeat': {'W4': rows}, 'summary': {'W4': summary}}
        # Replaceable: `final` refuses a gate file whose script or prereg hash is stale.
        R7.replace_file(OUT / 'round12_gate.json', R7.to_json(result) + '\n')
    print(R7.to_json(result), flush=True)
    return result


def verdict(low, high):
    if low > 0:
        return 'CPU 模型顯著較好'
    if high < 0 and low > -0.05:
        return 'C6 較好，但差距小於 5 pt'
    if high < 0:
        return 'C6 顯著較好'
    if low > -0.05:
        return 'CPU 模型不劣於 C6（邊界 5 pt）'
    return '無法判定'


def c6_guard(metrics):
    return {level: {s: round(metrics['C6-' + level][s]['accuracy'], 4) == expected
                    for s, expected in zip(SPLITS, values)}
            for level, values in (('L0', (.6933, .5421)), ('L1', (.8933, .6869)))}


def assemble(predictions, labels, groups, seen, head, n_boot=10000):
    """Pure scoring; shared artist IDs are retained across valid and test."""
    ys = {s: np.asarray(labels[s]) for s in SPLITS}
    clusters = {s: np.asarray(groups[s][0]) for s in SPLITS}
    masks = {s: np.asarray(seen[s], dtype=bool) for s in SPLITS}
    for s in SPLITS:
        R7.require(ys[s].ndim == 1 and len(ys[s]) > 0 and
                   ys[s].shape == clusters[s].shape == masks[s].shape, 'labels/groups/seen mismatch')
    ys['pooled'] = np.concatenate([ys[s] for s in SPLITS])
    masks['pooled'] = np.concatenate([masks[s] for s in SPLITS])
    result = {**head, 'metrics': {}, 'comparisons': {},
              'n': {s: len(ys[s]) for s in SCOPES},
              'bootstrap': {'draws': n_boot, 'seed': 0,
                            'pooled': 'shared artists drawn together; valid-only/test-only/both strata'}}
    preds, correct = {}, {}
    for model in MODELS:
        preds[model] = {s: np.asarray(predictions[model][s]) for s in SPLITS}
        for s in SPLITS:
            R7.require(preds[model][s].shape == ys[s].shape, 'prediction shape mismatch')
        preds[model]['pooled'] = np.concatenate([preds[model][s] for s in SPLITS])
        correct[model] = {s: (preds[model][s] == ys[s]).astype(float) for s in SCOPES}
        result['metrics'][model] = {}
        for s in SCOPES:
            c, mask = correct[model][s], masks[s]
            row = {'accuracy': float(c.mean()),
                   'macro_f1': float(f1_score(ys[s], preds[model][s], average='macro', zero_division=0))}
            if s == 'pooled':
                for name, sel in (('seen', mask), ('unseen', ~mask)):
                    row[name] = {'n': int(sel.sum()),
                                 'accuracy': float(c[sel].mean()) if sel.any() else None}
            result['metrics'][model][s] = row
    for level in ('L1', 'L0'):
        candidate, reference = 'W4-' + level, 'C6-' + level
        diff = {s: correct[candidate][s] - correct[reference][s] for s in SPLITS}
        cb, sb = R9.bootstrap(diff, clusters, n_boot=n_boot)
        result['comparisons'][level] = {
            'delta': {s: cb[s]['mean'] for s in SCOPES},
            'cluster_bootstrap': cb, 'song_bootstrap': sb,
            'mcnemar': {s: R7.mcnemar(ys[s], preds[reference][s], preds[candidate][s]) for s in SCOPES}}
    result['guards'] = c6_guard(result['metrics'])
    result['guard_failed'] = not all(v for row in result['guards'].values() for v in row.values())
    ci = result['comparisons']['L1']['cluster_bootstrap']['pooled']
    result['verdict'] = None if result['guard_failed'] else verdict(ci['low'], ci['high'])
    return result


def render_summary(result):
    lines = ['# 第 12 輪：CPU 線性模型與 C6（同歌手合併）', '',
             'W4：不含歌名，audio + lyrics，C = 4，按 train 歌手歌數倒數加權。',
             'L1 為 split 內同歌手對數機率平均；L0 僅供描述。使用外部歌手資訊，改變了題目。',
             '主路線最終模型仍為 C6，本輪不改變模型選擇。', '',
             f"**判定（登記 §6）**：{result['verdict'] if result['verdict'] is not None else '守門失敗，不下判定'}。", '',
             '## 準確率與 macro-F1', '']
    lines += R7.table(['配置', 'split', '歌曲數', 'acc', 'macro-F1'],
                     [[model, s, result['n'][s], R7.r4(row['accuracy']), R7.r4(row['macro_f1'])]
                      for model, metrics in result['metrics'].items() for s, row in metrics.items()])
    lines += ['', '## 合併樣本的已見／未見歌手', '']
    lines += R7.table(['配置', '已見首數', '已見 acc', '未見首數', '未見 acc'],
                     [[model, m['pooled']['seen']['n'], R7.r4(m['pooled']['seen']['accuracy']),
                       m['pooled']['unseen']['n'], R7.r4(m['pooled']['unseen']['accuracy'])]
                      for model, m in result['metrics'].items()])
    lines += ['', '## W4 − C6 配對差', '',
              f"Bootstrap {result['bootstrap']['draws']} 次、seed 0、百分位 95% CI；跨 split 同歌手一起抽。",
              '唯一判定為 L1 合併樣本的歌手群集 CI，使用未四捨五入數值，實務邊界為 5 pt。',
              '逐首 CI 與 McNemar 忽略群內相依，僅供描述；McNemar 以 C6 為參照。', '']
    lines += R7.table(['層級', 'split', 'Δ', '歌手群集 CI', '逐首 CI', '僅 C6 正確', '僅 W4 正確', 'McNemar p'],
                     [[level, s, R7.r4(c['delta'][s]), R9.ci(c['cluster_bootstrap'][s]),
                       R9.ci(c['song_bootstrap'][s]), c['mcnemar'][s]['full_only_correct'],
                       c['mcnemar'][s]['candidate_only_correct'], f"{c['mcnemar'][s]['p']:.6g}"]
                      for level, c in result['comparisons'].items() for s in SCOPES])
    lines += ['', '## C6 守門', '',
              '四位小數期望：L0 valid 0.6933／test 0.5421；L1 valid 0.8933／test 0.6869。', '']
    lines += R7.table(['層級', 'valid 相符', 'test 相符'],
                     [[level, row['valid'], row['test']] for level, row in result['guards'].items()])
    if 'gate' in result:
        lines += ['', '## Train 守門與描述', '', 'B repeat 0 管線守門：通過。', '']
        lines += R7.table(['配置', 'repeat', '逐首 acc', '合併 acc'],
                         [['W4', r['repeat'], R7.r4(r['song_acc']), R7.r4(r['merged_acc'])]
                          for r in result['gate']['per_repeat']['W4']])
        lines += ['', '平均 [最小, 最大]：', '']
        lines += R7.table(['指標', '平均', '最小', '最大'],
                         [[m] + [R7.r4(v[k]) for k in ('mean', 'min', 'max')]
                          for m, v in result['gate']['summary']['W4'].items()])
        lines += ['', 'B repeat 0：', '']
        lines += R7.table(['指標', '本輪', '第 10 輪'],
                         [[m, R7.r4(result['gate']['pipeline'][m]), R7.r4(result['gate']['reference'][m])]
                          for m in R11.METRICS])
    lines += ['', '## 可追溯性', '']
    for key in ('prereg_sha256', 'script_sha256', 'round9_groups_sha256', 'sklearn_version', 'timestamp'):
        lines.append(f"{key}：`{result[key]}`  ")
    return '\n'.join(lines) + '\n'


def final():
    R7.require(not any((OUT / name).exists() for name in
                       ('round12.started', 'round12_results.json', 'round12_summary.md',
                        'round12_log.txt', 'round12_results.failed.json')),
               'round12 already started or results exist; refusing rerun')
    head = {**identity(), 'stage': 'round12_final'}
    saved = json.loads((OUT / 'round12_gate.json').read_text(encoding='utf-8'))
    R7.require(saved.get('passed') is True, 'gate not passed')
    for key in ('prereg_sha256', 'script_sha256', 'round9_groups_sha256'):
        R7.require(saved.get(key) == head[key], f'stale gate: {key}')
    head['gate'] = saved
    with R7.block_label_files(('valid_labels.csv', 'test_labels.csv')):
        probs, _, _, _, classes = R7.preload()
        groups = R9.read_groups()
        y_train, train_classes = R7.load_labels('train')
        R7.require(list(train_classes) == list(classes), 'train class order mismatch')
        frames = {s: pd.read_csv(ROOT / 'data' / f'{s}_features.csv', usecols=FEATURES,
                                 dtype={'trackID': str}) for s in ('train', *SPLITS)}
        group_rows = pd.read_csv(OUT / 'round9_groups.csv', usecols=['split', 'trackID'],
                                 dtype=str, keep_default_na=False)
        for s, frame in frames.items():
            R7.require(frame.trackID.is_unique and frame.trackID.notna().all(), 'invalid trackIDs')
            R7.require(frame.trackID.tolist() == group_rows.loc[group_rows.split == s, 'trackID'].tolist(),
                       f'{s}: features/groups trackID order mismatch')
            R7.require(len(frame) == len(groups[s][0]), f'{s}: groups length mismatch')
            R7.require(np.isfinite(frame[VECT].to_numpy(float)).all(), f'{s}: nonfinite audio')
            frame['tags'] = frame.tags.fillna('')
        # Transform both held-out splits together; all fitted state uses train only.
        held = pd.concat([frames[s] for s in SPLITS], ignore_index=True)
        btr, bte = R11.song_blocks(frames['train'], held, VECT)
        codes, _ = pd.factorize(groups['train'][0])
        weights = 1.0 / np.bincount(codes)[codes]
        clf = LogisticRegression(C=4, max_iter=5000)
        clf.fit(R11.song_matrix(btr), np.asarray(classes)[y_train],
                sample_weight=weights * len(weights) / weights.sum())
        R7.require(list(clf.classes_) == list(classes), 'W4 genre class order mismatch')
        w4 = clf.predict_proba(R11.song_matrix(bte))
        lookup, _ = R9.train_table(groups['train'], y_train)
        predictions, seen = {m: {} for m in MODELS}, {}
        start = 0
        for s in SPLITS:
            stop = start + len(frames[s])
            for model, p in (('W4', w4[start:stop]), ('C6', probs['C6']['R5'][s])):
                R7.require(p.shape == (len(frames[s]), len(classes)), f'{model}/{s}: probability shape')
                predictions[model + '-L0'][s] = p.argmax(1)
                predictions[model + '-L1'][s] = R9.pool(p, groups[s][0])
            _, seen[s] = R9.lookup_prediction(groups[s], lookup, predictions['W4-L1'][s])
            start = stop
        rng = np.random.default_rng(0)
        fake = {s: rng.integers(0, len(classes), len(frames[s])) for s in SPLITS}
        dry = assemble(predictions, fake, groups, seen, head)
        R7.to_json(dry)
        render_summary(dry)
        R7.write_new(OUT / 'round12.started', R7.to_json(head) + '\n')
    result = dict(head)
    try:
        labels = {}
        result['labels_loaded'] = []
        for s in SPLITS:
            labels[s] = R7.load_labels(s, classes)[0]
            result['labels_loaded'].append(s)
        result.update(assemble(predictions, labels, groups, seen, head))
        text, summary = R7.to_json(result), render_summary(result)
        R7.write_new(OUT / 'round12_results.json', text + '\n')
        R7.write_new(OUT / 'round12_summary.md', summary)
        R7.write_new(OUT / 'round12_log.txt', R7.to_json({**head, 'status': 'complete',
                     'guard_failed': result['guard_failed'], 'verdict': result['verdict']}) + '\n')
        print(summary, flush=True)
        return result
    except BaseException as exc:
        result['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        try:
            R7.replace_file(OUT / 'round12_results.failed.json', R7.to_json(result) + '\n')
        except BaseException as dump_error:
            print(f'failed-result dump failed: {dump_error}', file=sys.stderr, flush=True)
        raise


def selftest():
    # Entirely in memory: no identities, hashes, data, caches, or output files.
    cases = [(.001, .02, 'CPU 模型顯著較好'),
             (-.049, -.001, 'C6 較好，但差距小於 5 pt'),
             (-.06, -.001, 'C6 顯著較好'),
             (-.049, .01, 'CPU 模型不劣於 C6（邊界 5 pt）'),
             (-.06, .01, '無法判定'),
             (0, .02, 'CPU 模型不劣於 C6（邊界 5 pt）'),
             (-.049, 0, 'CPU 模型不劣於 C6（邊界 5 pt）'),
             (-.05, 0, '無法判定'), (-.05, -.001, 'C6 顯著較好'),
             (0, 0, 'CPU 模型不劣於 C6（邊界 5 pt）')]
    for low, high, expected in cases:
        R7.require(verdict(low, high) == expected, 'verdict boundary test')
    metrics = {'C6-L0': {'valid': {'accuracy': .6933}, 'test': {'accuracy': .5421}},
               'C6-L1': {'valid': {'accuracy': .8933}, 'test': {'accuracy': .6869}}}
    R7.require(all(v for row in c6_guard(metrics).values() for v in row.values()), 'C6 guard pass')
    for model in metrics:
        for s in SPLITS:
            old = metrics[model][s]['accuracy']
            metrics[model][s]['accuracy'] = old + .00004
            R7.require(c6_guard(metrics)[model[3:]][s], 'C6 guard rounding')
            metrics[model][s]['accuracy'] = old + .0001
            R7.require(not c6_guard(metrics)[model[3:]][s], 'C6 guard failure')
            metrics[model][s]['accuracy'] = old
    p = np.array([[.51, .49], [.01, .99], [.8, .2]])
    groups = {s: (np.array([7, 7, 8 if s == 'valid' else 9]),
                  np.ones(3, dtype=bool)) for s in SPLITS}
    predictions = {m: {} for m in MODELS}
    labels = {s: np.array([1, 1, 0]) for s in SPLITS}
    seen = {s: np.array([True, True, False]) for s in SPLITS}
    for s in SPLITS:
        for model in ('W4', 'C6'):
            predictions[model + '-L0'][s] = p.argmax(1)
            predictions[model + '-L1'][s] = R9.pool(p, groups[s][0])
        R7.require(predictions['W4-L1'][s].tolist() == [1, 1, 0], 'pooling test')
    head = {k: 'synthetic' for k in ('prereg_sha256', 'script_sha256',
                                    'round9_groups_sha256', 'sklearn_version', 'timestamp')}
    result = assemble(predictions, labels, groups, seen, head, n_boot=100)
    R7.require(result['n']['pooled'] == 6 and result['guard_failed'] and
               result['verdict'] is None, 'assemble guard suppression')
    for level in ('L1', 'L0'):
        c = result['comparisons'][level]
        R7.require(c['cluster_bootstrap']['pooled'] == {'mean': 0.0, 'low': 0.0, 'high': 0.0}
                   and c['mcnemar']['pooled']['p'] == 1, 'paired identical predictions')
    R7.require(result['metrics']['W4-L1']['pooled']['accuracy'] == 1 and
               result['metrics']['W4-L1']['pooled']['seen']['n'] == 4, 'assemble scores')
    saved = json.loads(R7.to_json(result))
    R7.require('sha256' in render_summary(saved), 'summary rendering')
    # A nonzero difference belongs exclusively to the shared artist. Each
    # bootstrap stratum has one artist, so retaining cross-split IDs makes
    # the pooled interval degenerate at 4/6 rather than resampling songs.
    for s in SPLITS:
        predictions['C6-L1'][s] = np.array([0, 0, 0])
    changed = assemble(predictions, labels, groups, seen, head, n_boot=100)
    ci = changed['comparisons']['L1']['cluster_bootstrap']['pooled']
    R7.require(all(abs(ci[k] - 2 / 3) < 1e-12 for k in ('mean', 'low', 'high')),
               'shared-artist pooled bootstrap')
    mc = changed['comparisons']['L1']['mcnemar']['pooled']
    R7.require(mc['full_only_correct'] == 0 and mc['candidate_only_correct'] == 4,
               'McNemar reference direction')
    print('selftest ok', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'gate', 'final'))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    {'selftest': selftest, 'gate': gate, 'final': final}[args.stage]()


if __name__ == '__main__':
    main()
