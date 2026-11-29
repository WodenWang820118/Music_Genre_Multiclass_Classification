"""Round 13: train-only, artist-routed logistic MoE screening (CPU).

python scripts/round13.py {selftest,final}
The authoritative specification is docs/preregistration_round13.md.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
import sklearn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedGroupKFold

import round11 as R11

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PREREG = ROOT / 'docs/preregistration_round13.md'
VECT = [f'vect_{i}' for i in range(1, 149)]
FEATURES = ['trackID', 'tags'] + VECT
METRICS = ('merged_acc', 'merged_bacc', 'song_acc')
RESULT_FILES = ('round13_results.json', 'round13_summary.md', 'round13_log.txt')


@contextmanager
def restricted_train_features():
    """Reuse R11.load's joins while allowing only the registered CSVs/columns."""
    original = pd.read_csv
    allowed = {ROOT / 'data/train_features.csv', ROOT / 'data/train_labels.csv',
               OUT / 'round9_groups.csv'}

    def read(path, *args, **kwargs):
        if not isinstance(path, (str, Path)) or Path(path).resolve() not in allowed:
            raise ValueError(f'unregistered CSV read: {path}')
        if Path(path).name == 'train_features.csv':
            kwargs['usecols'] = FEATURES
        elif Path(path).name == 'round9_groups.csv':
            kwargs['usecols'] = ['split', 'trackID', 'group']
        return original(path, *args, **kwargs)

    pd.read_csv = read
    try:
        yield
    finally:
        pd.read_csv = original


def group_sum(values, codes, n_groups):
    result = np.zeros((n_groups,) + values.shape[1:], dtype=float)
    np.add.at(result, codes, values)
    return result


def e_step(log_gate, true_logp, codes):
    """Unweighted song evidence, shared latent expert for each artist."""
    joint = log_gate + group_sum(true_logp, codes, len(log_gate))
    return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))


def collapse_responsibilities(r):
    """Reset to W4, rather than retaining fractional survivor weights."""
    collapsed = r.shape[1] > 1 and bool(np.any(r.sum(axis=0) < 1))
    return (np.ones((len(r), 1)) if collapsed else r), collapsed


def gate_logp(gate, X, K):
    if K == 1:
        return np.zeros((X.shape[0], 1))
    assert np.array_equal(np.sort(gate.classes_), np.arange(K)), 'gate class mismatch'
    result = np.empty((X.shape[0], K))
    result[:, np.asarray(gate.classes_, dtype=int)] = gate.predict_log_proba(X)
    return result


def merged_scores(logp, log_gate, codes):
    """logp axes: song, expert, genre; return artist-by-genre scores."""
    evidence = group_sum(logp, codes, len(log_gate))
    return logsumexp(log_gate[:, :, None] + evidence, axis=1)


def fit_moe(btr, ytr, gtr, K, seed):
    """K = 2: ten fresh M-steps and nine E-steps. K = 1 (from the start or after a
    collapse): one more M-step, since further ones would refit the same model."""
    assert K in (1, 2)
    ytr = np.asarray(ytr)
    classes, yi = np.unique(ytr, return_inverse=True)
    X = R11.song_matrix(btr)
    Xa, codes, artists = R11.aggregate(btr, gtr)
    artist_y = []
    for a in range(len(artists)):
        labels = np.unique(ytr[codes == a])
        assert len(labels) == 1, 'training group with more than one genre'
        artist_y.append(labels[0])
    w = 1.0 / np.bincount(codes)[codes]
    w = w * len(w) / w.sum()  # identical operation order to W4
    if K == 2:
        audio = Xa[:, :2 * btr['audio'].shape[1]].toarray()
        initial = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(audio)
        r = np.eye(2)[initial]
    else:
        r = np.ones((len(artists), 1))
    collapsed, collapse_after = False, None
    likelihoods = []
    for step in range(10):
        K = r.shape[1]
        experts = []
        for k in range(K):
            expert = LogisticRegression(C=4, max_iter=5000)
            expert.fit(X, ytr, sample_weight=w * r[codes, k])
            assert np.array_equal(expert.classes_, classes), 'expert class order mismatch'
            experts.append(expert)
        gate = None
        if K > 1:
            # Artist-major duplication: (a0,k0), (a0,k1), (a1,k0), ...
            gate = LogisticRegression(C=1, max_iter=5000)
            gate.fit(Xa[np.repeat(np.arange(len(artists)), K)],
                     np.tile(np.arange(K), len(artists)), sample_weight=r.ravel())
        lg = gate_logp(gate, Xa, K)
        true_logp = np.column_stack([
            expert.predict_log_proba(X)[np.arange(len(ytr)), yi] for expert in experts])
        # Weighted training diagnostic: log sum_k g_ak *
        # product_i p_k(y_i|x_i)**w_i, summed over artists (no penalty).
        # This diagnostic does not change the UNWEIGHTED E-step above.
        weighted = group_sum(w[:, None] * true_logp, codes, len(artists))
        likelihoods.append(float(logsumexp(lg + weighted, axis=1).sum()))
        if K == 1:
            # r is fixed at one, so every remaining M-step would refit the identical,
            # deterministic W4 model (agy review: 250 redundant fits in the gate).
            break
        if step < 9:
            r, dropped = collapse_responsibilities(e_step(lg, true_logp, codes))
            if dropped:
                collapsed, collapse_after = True, step + 1
    assignments = r.argmax(axis=1)
    diagnostics = {
        'artists_per_expert': np.bincount(assignments, minlength=r.shape[1]).tolist(),
        'mean_max_responsibility': float(r.max(axis=1).mean()),
        'nmi': float(normalized_mutual_info_score(artist_y, assignments)),
        'collapsed': collapsed, 'collapse_after_m_step': collapse_after,
        'effective_K': len(experts), 'm_steps_run': len(likelihoods),
        'weighted_training_log_likelihood': likelihoods,
    }
    return {'experts': experts, 'gate': gate, 'classes': classes,
            'diagnostics': diagnostics}


def predict_moe(model, blocks, groups):
    """Return song and merged class indices for either K, without refitting."""
    X = R11.song_matrix(blocks)
    logps = []
    for expert in model['experts']:
        assert np.array_equal(expert.classes_, model['classes']), 'expert class order mismatch'
        logps.append(expert.predict_log_proba(X))
    if len(logps) == 1:
        return logps[0].argmax(1), R11.merged_pred(logps[0], groups)
    logp = np.stack(logps, axis=1)
    Xa, codes, _ = R11.aggregate(blocks, groups)
    lg = gate_logp(model['gate'], Xa, len(logps))
    merged = merged_scores(logp, lg, codes).argmax(axis=1)[codes]
    # Unique groups make each song an artist: its audio std is zero and its
    # lyrics are L2-normalised by exactly the same aggregate implementation.
    Xone, one_codes, _ = R11.aggregate(blocks, np.arange(X.shape[0]))
    lone = gate_logp(model['gate'], Xone, len(logps))[one_codes]
    song = logsumexp(lone[:, :, None] + logp, axis=1).argmax(axis=1)
    return song, merged


def cv_repeat(df, K, repeat, log):
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    song, merged = np.full(len(df), -1), np.full(len(df), -1)
    diagnostics = []
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    for fold, (itr, ite) in enumerate(cv.split(df, y, groups)):
        assert not set(groups[itr]) & set(groups[ite]), 'group leaked across folds'
        btr, bte = R11.song_blocks(df.iloc[itr], df.iloc[ite], VECT)
        model = fit_moe(btr, y[itr], groups[itr], K, repeat)
        assert np.array_equal(model['classes'], classes), 'fold class order mismatch'
        song[ite], merged[ite] = predict_moe(model, bte, groups[ite])
        if K == 2:
            diagnostics.append({'repeat': repeat, 'fold': fold, **model['diagnostics']})
        log(f'K={K} repeat={repeat} fold={fold} done')
    assert (song >= 0).all() and (merged >= 0).all(), 'incomplete predictions'
    return {'repeat': repeat, 'song_acc': float(accuracy_score(y, classes[song])),
            'merged_acc': float(accuracy_score(y, classes[merged])),
            'merged_bacc': float(balanced_accuracy_score(y, classes[merged]))}, diagnostics


def verdict(deltas):
    assert len(deltas) == 5 and np.isfinite(deltas).all()
    mean, positive = float(np.mean(deltas)), int(np.count_nonzero(np.asarray(deltas) > 0))
    return {'mean_delta_merged_acc': mean, 'repeats_positive': positive,
            'pass': bool(mean >= 0.03 and positive >= 4)}


def render_summary(result):
    lines = ['# 第 13 輪（篩選）：路由綁在歌手上的 logistic 專家混合', '',
             '只用 train、CPU；5×5 StratifiedGroupKFold，repeat seed 0–4。',
             '登記：`docs/preregistration_round13.md`。W4 守門：5 個 repeat 通過。', '',
             '| 配置 | 逐首 acc | 合併 acc | 合併 bacc |', '|---|---|---|---|']
    for name, metrics in result['summary'].items():
        cells = [f"{metrics[m]['mean']:.4f} [{metrics[m]['min']:.4f}, {metrics[m]['max']:.4f}]"
                 for m in ('song_acc', 'merged_acc', 'merged_bacc')]
        lines.append(f"| {name} | " + ' | '.join(cells) + ' |')
    lines += ['', '平均 [最小, 最大]，5 個 repeat；逐首指標僅供描述。', '',
              '| repeat | MoE2 − W4 合併 acc | 合併 bacc | 逐首 acc |', '|---|---|---|---|']
    for r in range(5):
        cells = [f"{result['deltas_vs_W4'][m][r] * 100:+.2f} pt" for m in METRICS]
        lines.append(f"| {r} | " + ' | '.join(cells) + ' |')
    lines += ['', '| repeat | 折 | 各專家歌手數 | 平均最大責任 | NMI | 崩塌 |',
              '|---|---|---|---|---|---|']
    for d in result['diagnostics']:
        lines.append(f"| {d['repeat']} | {d['fold']} | {d['artists_per_expert']} | "
                     f"{d['mean_max_responsibility']:.4f} | {d['nmi']:.4f} | "
                     f"{'是' if d['collapsed'] else '否'} |")
    v = result['verdict']
    lines += ['', f"崩塌折數：{result['collapsed_folds']}/25。每次 M 步的加權訓練對數概似見 JSON 與 log。",
              '加權概似：每位歌手的 logsumexp(log 閘控 + Σ歌曲 wᵢ log pₖ(yᵢ|xᵢ)) 加總；不含正則化。',
              'E 步仍使用未加權歌曲證據；概似只記錄，不要求單調。', '',
              f"**判定（登記 §6）**：{'通過' if v['pass'] else '不通過'}；"
              f"合併 acc 平均差 {v['mean_delta_merged_acc'] * 100:+.2f} pt、"
              f"{v['repeats_positive']}/5 為正（門檻 ≥ +3.0 pt 且 ≥ 4/5）。",
              '通過後另寫登記；不通過則停止 MoE 加歌手分組方向，不進入 GPU 階段。', '']
    for key in ('prereg_sha256', 'script_sha256', 'round9_groups_sha256', 'sklearn_version', 'timestamp'):
        lines.append(f"{key}：`{result[key]}`  ")
    return '\n'.join(lines) + '\n'


def final():
    if any((OUT / name).exists() for name in RESULT_FILES):
        raise SystemExit('round13 results exist; refusing overwrite')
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
    baseline = [cv_repeat(df, 1, r, log)[0] for r in range(5)]
    for actual, expected in zip(baseline, ref_rows):
        for metric in ('song_acc', 'merged_acc'):
            if not (np.isfinite(expected[metric]) and np.isfinite(actual[metric]) and
                    abs(actual[metric] - expected[metric]) < 1e-12):
                raise SystemExit(f"W4 gate failed: repeat {actual['repeat']} {metric}: "
                                 f"{actual[metric]} vs {expected[metric]}; nothing written")
    log('W4 gate passed for all five repeats')
    rows, diagnostics = [], []
    for r in range(5):  # serial by design; seed and results never depend on scheduling
        row, diag = cv_repeat(df, 2, r, log)
        rows.append(row)
        diagnostics.extend(diag)
    per_repeat = {'W4': baseline, 'MoE2': rows}
    summary = {name: {m: {'mean': float(np.mean([row[m] for row in rr])),
                          'min': float(min(row[m] for row in rr)),
                          'max': float(max(row[m] for row in rr))} for m in METRICS}
               for name, rr in per_repeat.items()}
    deltas = {m: [rows[r][m] - baseline[r][m] for r in range(5)] for m in METRICS}
    result = {**identity, 'stage': 'round13_final', 'gate_passed': True,
              'per_repeat': per_repeat, 'summary': summary, 'deltas_vs_W4': deltas,
              'verdict': verdict(deltas['merged_acc']), 'diagnostics': diagnostics,
              'collapsed_folds': sum(d['collapsed'] for d in diagnostics),
              'weighted_likelihood_definition': 'sum_a logsumexp_k(log g_ak + sum_i_in_a w_i log p_k(y_i|x_i)); no penalty',
              'seconds': time.monotonic() - started}
    encode = lambda obj: json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    log(encode(identity))
    for d in diagnostics:
        log(encode(d))
    log(encode(result['verdict']))
    contents = (encode(result) + '\n', render_summary(result), '\n'.join(logs) + '\n')
    # Reserve every destination exclusively before writing any content. No existing
    # destination can be truncated, even if another invocation races this one.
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
    """Synthetic arrays and fitted synthetic blocks only; no filesystem reads."""
    codes = np.array([0, 0, 1])
    lg = np.log(np.array([[.6, .4], [.2, .8]]))
    true = np.log(np.array([[.8, .3], [.5, .2], [.1, .9]]))
    r = e_step(lg, true, codes)
    expected = np.array([[.24, .024], [.02, .72]])
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(r, expected, atol=1e-14)
    np.testing.assert_allclose(r.sum(axis=1), 1)
    hard_gate = np.array([[0., -np.inf], [-np.inf, 0.]])
    np.testing.assert_array_equal(e_step(hard_gate, true, codes), np.eye(2))
    # Hand products: genre 0=.6*.8*.5+.4*.3*.2=.264;
    # genre 1=.6*.2*.5+.4*.7*.8=.284, so both songs get genre 1.
    lp = np.log(np.array([[[.8, .2], [.3, .7]], [[.5, .5], [.2, .8]]]))
    scores = merged_scores(lp, lg[:1], np.array([0, 0]))
    np.testing.assert_allclose(np.exp(scores), [[.264, .284]], atol=1e-14)
    np.testing.assert_array_equal(scores.argmax(axis=1), [1])

    class FixedExpert:
        classes_ = np.array(['a', 'b'])

        def __init__(self, logp):
            self.logp = logp

        def predict_log_proba(self, X):
            assert X.shape[0] == len(self.logp)
            return self.logp

    class FixedGate:
        # Deliberately reversed to test explicit expert-index mapping.
        classes_ = np.array([1, 0])

        def predict_log_proba(self, X):
            return np.tile(np.log([.4, .6]), (X.shape[0], 1))

    tiny = {'audio': np.array([[0.], [1.]]), 'lyrics': csr_matrix(np.ones((2, 1)))}
    fake = {'experts': [FixedExpert(lp[:, k]) for k in range(2)],
            'gate': FixedGate(), 'classes': np.array(['a', 'b'])}
    ts, tm = predict_moe(fake, tiny, np.array([7, 7]))
    np.testing.assert_array_equal(tm, [1, 1])
    # One-song mixtures: [.60,.40] and [.38,.62].
    np.testing.assert_array_equal(ts, [0, 1])
    nearzero = np.tile([1. - 1e-15, 1e-15], (6, 1))
    reset, dropped = collapse_responsibilities(nearzero)
    assert dropped and reset.shape == (6, 1) and np.all(reset == 1)
    boundary = np.ones((2, 2)) / 2
    assert not collapse_responsibilities(boundary)[1]  # exactly one is retained
    audio = np.array([[-2.], [-1.8], [-1.], [-.8], [1.], [1.2], [2.], [2.2]])
    groups = np.repeat(np.arange(4), 2)
    y = np.repeat(['a', 'a', 'b', 'b'], 2)
    blocks = {'audio': audio, 'lyrics': csr_matrix(np.ones((8, 1)))}
    assert R11.split_tags(' one, two, ') == ['one', 'two']
    model = fit_moe(blocks, y, groups, 1, 0)
    song, merged = predict_moe(model, blocks, groups)
    lp1 = model['experts'][0].predict_log_proba(R11.song_matrix(blocks))
    np.testing.assert_array_equal(merged, R11.merged_pred(lp1, groups))
    np.testing.assert_array_equal(song, lp1.argmax(axis=1))
    ws, wm, _ = R11.fit_predict('W', 4, blocks, blocks, y, groups, groups, np.unique(y))
    np.testing.assert_array_equal(song, ws)
    np.testing.assert_array_equal(merged, wm)
    # Force the E-step to exercise the actual fit-loop collapse transition.
    from unittest.mock import patch
    with patch(__name__ + '.e_step', return_value=np.tile([1. - 1e-15, 1e-15], (4, 1))):
        collapsed = fit_moe(blocks, y, groups, 2, 0)
    assert collapsed['gate'] is None and len(collapsed['experts']) == 1
    assert collapsed['diagnostics']['collapsed']
    assert collapsed['diagnostics']['collapse_after_m_step'] == 1
    # M-step 1 with K = 2, collapse in E-step 1, M-step 2 with K = 1, then stop.
    assert len(collapsed['diagnostics']['weighted_training_log_likelihood']) == 2
    cs, cm = predict_moe(collapsed, blocks, groups)
    np.testing.assert_array_equal(cs, ws)
    np.testing.assert_array_equal(cm, wm)
    np.testing.assert_allclose(collapsed['experts'][0].coef_, model['experts'][0].coef_, rtol=0, atol=0)
    assert verdict([.03] * 5)['pass']
    assert not verdict([np.nextafter(.03, 0)] * 5)['pass']
    assert verdict([.05, .05, .05, .05, 0.])['pass']
    assert not verdict([.1, .1, .1, 0., 0.])['pass']
    assert verdict([.04, .04, .04, .04, -.01])['pass']
    assert not verdict([0.] * 5)['pass']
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
