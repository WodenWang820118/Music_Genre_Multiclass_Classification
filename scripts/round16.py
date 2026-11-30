"""Round 16: evaluate an audio variability-ratio block on train (CPU)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

import round11 as R11
from round13 import restricted_train_features
from round15 import BASELINE, METRICS, OUT, REPEATS, ROOT, VECT, paired_accuracy_ci

PREREG = ROOT / 'docs/preregistration_round16.md'
RESULT = OUT / 'round16_results.json'
REFERENCE = OUT / 'round15_results.json'
CANDIDATE = 'W4_audio_variability'
RATIO_COLUMNS = [f'vect_{i}' for i in range(56, 118)]
N_RATIOS = len(RATIO_COLUMNS) // 2


def smoothing(values):
    pairs = np.vstack(np.split(values, 2, axis=1))
    epsilon = np.ones(N_RATIOS)
    for i, column in enumerate(pairs.T):
        positive = column[column > 0]
        if positive.size:
            epsilon[i] = 0.01 * np.median(positive)
    return epsilon


def log_variability(values, epsilon):
    numerator, denominator = np.split(values, 2, axis=1)
    return np.log(numerator + epsilon) - np.log(denominator + epsilon)


def ratio_blocks(train, heldout):
    epsilon = smoothing(train)
    train_log = log_variability(train, epsilon)
    scaler = RobustScaler().fit(train_log)
    scale = np.sqrt(N_RATIOS)
    return tuple(np.clip(scaler.transform(values), -5, 5) / scale
                 for values in (train_log, log_variability(heldout, epsilon)))


def cv_repeat(df, inputs, y, groups, classes, repeat):
    names = (BASELINE, CANDIDATE)
    predictions = {name: np.full(len(df), -1) for name in names}
    merged = {name: np.full(len(df), -1) for name in names}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    for train, heldout in cv.split(df, y, groups):
        if np.intersect1d(groups[train], groups[heldout]).size:
            raise ValueError('artist groups overlap')
        if (predictions[BASELINE][heldout] >= 0).any():
            raise ValueError('song appears in multiple held-out folds')
        tr, te = R11.song_blocks(df.iloc[train], df.iloc[heldout], VECT)
        extra_tr, extra_te = ratio_blocks(inputs[train], inputs[heldout])
        candidate_tr = {**tr, 'audio': np.column_stack((tr['audio'], extra_tr))}
        candidate_te = {**te, 'audio': np.column_stack((te['audio'], extra_te))}
        for name, train_blocks, heldout_blocks in (
            (BASELINE, tr, te), (CANDIDATE, candidate_tr, candidate_te)
        ):
            song, pooled, _ = R11.fit_predict('W', 4.0, train_blocks, heldout_blocks,
                                             y[train], groups[train], groups[heldout], classes)
            predictions[name][heldout], merged[name][heldout] = song, pooled

    rows = {}
    for name, indices in predictions.items():
        if (indices < 0).any() or (merged[name] < 0).any():
            raise ValueError('held-out predictions are incomplete')
        song = classes[indices]
        rows[name] = {
            'repeat': repeat,
            'song_acc': float(accuracy_score(y, song)),
            'song_bacc': float(balanced_accuracy_score(y, song)),
            'song_macro_f1': float(f1_score(y, song, average='macro')),
            'merged_acc': float(accuracy_score(y, classes[merged[name]])),
            'recall': dict(zip(classes, recall_score(y, song, labels=classes, average=None).tolist())),
        }
    correct_base = classes[predictions[BASELINE]] == y
    correct_candidate = classes[predictions[CANDIDATE]] == y
    return rows, correct_candidate.astype(float) - correct_base


def final():
    if RESULT.exists():
        raise SystemExit('round16 results exist')
    started = time.monotonic()
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    shared = ('data/train_features.csv', 'data/train_labels.csv', 'outputs/round9_groups.csv',
              'scripts/round11.py', 'scripts/round13.py', 'scripts/round15.py')
    sources = (*shared, REFERENCE.relative_to(ROOT).as_posix(), PREREG.relative_to(ROOT).as_posix(),
               Path(__file__).relative_to(ROOT).as_posix())
    hashes = {name: R11.sha256(ROOT / name) for name in sources}
    if reference['w4_gate_passed'] is not True or any(
        hashes[name] != reference['sha256'][name] for name in shared
    ):
        raise SystemExit('round15 reference or shared sources do not match')

    with restricted_train_features():
        df = R11.load()
    inputs = df[RATIO_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(inputs).all() or (inputs < 0).any():
        raise SystemExit('variability source values must be finite and nonnegative')
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    rows = {BASELINE: [], CANDIDATE: []}
    deltas = []
    for repeat in REPEATS:
        scores, delta = cv_repeat(df, inputs, y, groups, classes, repeat)
        expected = reference['per_repeat'][BASELINE][repeat]
        if expected['repeat'] != repeat:
            raise SystemExit('W4 reference repeat order is invalid')
        for metric in METRICS:
            if not abs(scores[BASELINE][metric] - expected[metric]) < 1e-12:
                raise SystemExit(f'W4 reference mismatch in repeat {repeat} for {metric}')
        for name, row in scores.items():
            rows[name].append(row)
        deltas.append(delta)
        print(f'Repeat {repeat} completed and W4 gate passed', flush=True)

    summary = {}
    for name, repeats in rows.items():
        summary[name] = {metric: float(np.mean([row[metric] for row in repeats]))
                         for metric in METRICS}
        summary[name]['recall'] = {label: float(np.mean([row['recall'][label] for row in repeats]))
                                   for label in classes}
    by_repeat = [b['song_acc'] - a['song_acc'] for a, b in zip(rows[BASELINE], rows[CANDIDATE])]
    song_delta = summary[CANDIDATE]['song_acc'] - summary[BASELINE]['song_acc']
    bacc_delta = summary[CANDIDATE]['song_bacc'] - summary[BASELINE]['song_bacc']
    positive = sum(delta > 0 for delta in by_repeat)
    if any(R11.sha256(ROOT / name) != digest for name, digest in hashes.items()):
        raise SystemExit('a source changed during the experiment')
    result = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'songs': len(y),
        'groups': len(np.unique(groups)),
        'sha256': hashes,
        'ratio_count': N_RATIOS,
        'w4_gate_passed': True,
        'per_repeat': rows,
        'summary': summary,
        'song_acc_delta': song_delta,
        'song_acc_delta_by_repeat': by_repeat,
        'song_acc_delta_artist_ci95': paired_accuracy_ci(deltas, groups),
        'positive_repeats': positive,
        'song_bacc_delta': bacc_delta,
        'passed': song_delta >= 0.01 and positive >= 4 and bacc_delta >= -0.005,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as output:
        output.write(encoded)
    print(f'Accuracy delta {song_delta:+.2%}; positive repeats {positive}/5; '
          f'balanced accuracy delta {bacc_delta:+.2%}; passed={result["passed"]}', flush=True)


def selftest():
    x = np.arange(1.0, N_RATIOS + 1)
    train = np.array([np.r_[x, x], np.r_[2 * x, x], np.r_[x, 2 * x]])
    train[:, [0, N_RATIOS]] = 0
    heldout = np.array([np.r_[x, np.zeros_like(x)], np.r_[np.zeros_like(x), x]])
    epsilon = smoothing(train)
    assert epsilon[0] == 1 and np.allclose(epsilon[1:], x[1:] * 0.01)
    raw = log_variability(train, epsilon)
    np.testing.assert_allclose(raw[0], 0)
    np.testing.assert_allclose(raw[1, 1:], np.log(2.01 / 1.01))
    np.testing.assert_allclose(raw[2, 1:], -np.log(2.01 / 1.01))
    scaled_train, scaled_heldout = ratio_blocks(train, heldout)
    changed_train, changed_heldout = ratio_blocks(train, heldout[:1] * 100)
    np.testing.assert_array_equal(scaled_train, changed_train)
    np.testing.assert_allclose(scaled_heldout[0, 0], np.log(2) / np.sqrt(N_RATIOS))
    np.testing.assert_allclose(scaled_heldout[1, 0], -scaled_heldout[0, 0])
    assert np.isfinite(scaled_heldout).all() and np.isfinite(changed_heldout).all()
    assert np.max(np.abs(scaled_heldout)) <= 5 / np.sqrt(N_RATIOS)
    print('Round 16 selftest passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
