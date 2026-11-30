"""Round 17: compare W4 with and without three numerical metadata fields."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

import round11 as R11
from round13 import restricted_train_features
from round15 import BASELINE, METRICS, OUT, REPEATS, ROOT, VECT, paired_accuracy_ci

PREREG = ROOT / 'docs/preregistration_round17.md'
RESULT = OUT / 'round17_results.json'
REFERENCE = OUT / 'round16_results.json'
TRAIN_FEATURES = ROOT / 'data/train_features.csv'
CANDIDATE = 'W4_numeric_metadata'
METADATA = ['tempo', 'loudness', 'duration']


def clean_metadata(values):
    valid = np.isfinite(values)
    valid[:, [0, 2]] &= values[:, [0, 2]] > 0
    return np.where(valid, values, np.nan)


def metadata_blocks(train, heldout):
    if np.isnan(train).all(axis=0).any():
        raise ValueError('metadata column has no usable value in the training fold')
    medians = np.nanmedian(train, axis=0)
    train = np.where(np.isnan(train), medians, train)
    heldout = np.where(np.isnan(heldout), medians, heldout)
    scaler = RobustScaler().fit(train)
    return tuple(np.clip(scaler.transform(values), -5, 5) / np.sqrt(len(METADATA))
                 for values in (train, heldout))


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
        meta_tr, meta_te = metadata_blocks(inputs[train], inputs[heldout])
        augmented_tr = {**tr, 'audio': np.column_stack((tr['audio'], meta_tr))}
        augmented_te = {**te, 'audio': np.column_stack((te['audio'], meta_te))}
        for name, train_blocks, heldout_blocks in (
            (BASELINE, tr, te), (CANDIDATE, augmented_tr, augmented_te)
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
        raise SystemExit('round17 results exist')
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
        raise SystemExit('round16 reference or shared sources do not match')

    with restricted_train_features():
        df = R11.load()
    meta = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *METADATA]).set_index('trackID')
    if not meta.index.is_unique:
        raise SystemExit('metadata contains duplicate track IDs')
    inputs = clean_metadata(meta.loc[df.trackID, METADATA].to_numpy(dtype=float))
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
        'metadata_fields': METADATA,
        'missing_metadata_rows_by_field': dict(zip(METADATA, np.isnan(inputs).sum(axis=0).tolist())),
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
    print(f'Accuracy delta {song_delta:+.2%}, positive repeats {positive}/5, '
          f'balanced accuracy delta {bacc_delta:+.2%}, passed={result["passed"]}', flush=True)


def selftest():
    train = clean_metadata(np.array([[100, -10, 200], [120, 0, 240], [0, np.inf, -1]]))
    heldout = clean_metadata(np.array([[100, np.nan, 1e9], [-1, 0, 0]]))
    np.testing.assert_array_equal(np.isnan(train), [[False]*3, [False]*3, [True]*3])
    assert train[1, 1] == 0
    scaled_train, scaled_heldout = metadata_blocks(train, heldout)
    np.testing.assert_allclose(scaled_train[2], 0)
    np.testing.assert_allclose(scaled_heldout, np.array([[-1, 0, 5], [0, 1, 0]]) / np.sqrt(3))
    changed_train, _ = metadata_blocks(train, heldout[:1] * 100)
    np.testing.assert_array_equal(scaled_train, changed_train)
    try:
        metadata_blocks(np.column_stack((train[:, :2], [np.nan] * len(train))), heldout)
    except ValueError as error:
        assert 'no usable value' in str(error)
    else:
        raise AssertionError('a wholly missing training column was accepted')
    print('Round 17 selftest passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
