"""Measure the remaining metadata increments once duration is included."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

import round11 as R11
from round13 import restricted_train_features
from round15 import OUT, REPEATS, ROOT, VECT
from round17 import METADATA, TRAIN_FEATURES, clean_metadata, metadata_blocks
from round18_prepare import EXPECTED_GENRES, file_sha256
from round20 import augment, name
import round22 as transfer


PLAN = ROOT / 'docs/round23_duration_plan.md'
RESULT = OUT / 'round23_duration_results.json'
HISTORY = OUT / 'round20_results.json'
COLUMNS = ((2,), (0, 2), (1, 2), (0, 1, 2))
CLASSES = sorted(EXPECTED_GENRES)
MARGINS = np.array([.0025, .005])
SCORES = ('song_acc', 'song_bacc')


def reproduce_train(historical):
    with restricted_train_features():
        train = R11.load()
    meta = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *METADATA]).set_index('trackID')
    if not meta.index.is_unique:
        raise ValueError('repeated track ID in training metadata')
    inputs = clean_metadata(meta.loc[train.trackID, METADATA].to_numpy(dtype=float))
    y, groups = train.genre.to_numpy(), train.group.to_numpy()
    if len(y) != historical['songs'] or len(np.unique(groups)) != historical['artist_groups'] or set(y) != EXPECTED_GENRES:
        raise ValueError('training cohort differs from the Round 20 cohort')
    classes = np.asarray(CLASSES)
    all_correct = []
    for repeat in REPEATS:
        predictions = np.full((len(y), len(COLUMNS)), -1, dtype=np.int64)
        pooled = np.full_like(predictions, -1)
        split = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
        for tr, te in split.split(train, y, groups):
            if np.intersect1d(groups[tr], groups[te]).size or (predictions[te] >= 0).any():
                raise ValueError('artist or song shared across the training folds')
            train_blocks, heldout_blocks = R11.song_blocks(train.iloc[tr], train.iloc[te], VECT)
            meta_tr, meta_te = metadata_blocks(inputs[tr], inputs[te])
            for idx, cols in enumerate(COLUMNS):
                song, merged, _ = R11.fit_predict('W', 4.0, augment(train_blocks, meta_tr, cols),
                                                  augment(heldout_blocks, meta_te, cols),
                                                  y[tr], groups[tr], groups[te], classes)
                predictions[te, idx], pooled[te, idx] = song, merged
        if (predictions < 0).any() or (pooled < 0).any():
            raise ValueError('incomplete training fold predictions')
        for idx, cols in enumerate(COLUMNS):
            pred = classes[predictions[:, idx]]
            actual = [accuracy_score(y, pred), balanced_accuracy_score(y, pred),
                      f1_score(y, pred, average='macro'), accuracy_score(y, classes[pooled[:, idx]])]
            actual.extend(recall_score(y, pred, labels=classes, average=None))
            expected = historical['per_repeat'][name(cols)][repeat]
            reference = [expected[m] for m in (*SCORES, 'song_macro_f1', 'merged_acc')]
            reference.extend(expected['recall'][c] for c in classes)
            if expected['repeat'] != repeat or not np.allclose(actual, reference, rtol=0, atol=1e-12):
                raise ValueError(f'Round 20 replay mismatch for {name(cols)}, repeat {repeat}')
        all_correct.append(classes[predictions] == y[:, None])
        print(f'Train replay {repeat + 1}/5 matches all four Round 20 configurations.', flush=True)
    return y, groups, np.mean(all_correct, axis=0)


def read_transfer(previous):
    manifest = previous['holdout']
    files = {transfer.MANIFEST: previous['manifest_sha256'],
             transfer.FEATURES: manifest['features_sha256'],
             transfer.LABELS: manifest['labels_sha256'],
             transfer.PREDICTIONS: previous['predictions_sha256']}
    if any(file_sha256(path) != expected for path, expected in files.items()):
        raise ValueError('Round 22 frozen data differ from their hashes')
    marker = json.loads(transfer.MARKER.read_text(encoding='utf-8'))
    if marker['predictions_sha256'] != previous['predictions_sha256']:
        raise ValueError('the Round 22 prediction hash differs from its scoring marker')
    labels = pd.read_csv(transfer.LABELS)
    features = pd.read_csv(transfer.FEATURES, usecols=['trackID', 'group'])
    predictions = pd.read_csv(transfer.PREDICTIONS)
    if (len(features) != manifest['songs'] or features.group.nunique() != manifest['artists']
            or not features.trackID.is_unique or not features.trackID.equals(labels.trackID)
            or not features.trackID.equals(predictions.trackID) or set(labels.genre) != EXPECTED_GENRES):
        raise ValueError('Round 22 frozen identities or coverage do not match')
    y, groups = labels.genre.to_numpy(), features.group.to_numpy()
    names = [name(cols) for cols in COLUMNS]
    for key in names:
        pred = predictions[key]
        for metric, actual in zip(SCORES, (accuracy_score(y, pred), balanced_accuracy_score(y, pred))):
            if not np.isclose(actual, previous['summary'][key][metric], rtol=0, atol=1e-12):
                raise ValueError(f'Round 22 score mismatch: {key}, {metric}')
    return y, groups, (predictions[names].to_numpy() == y[:, None]).astype(float)


def paired(y, groups, correct):
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n, k = len(np.unique(artist)), len(CLASSES)
    population = np.zeros((n, k), dtype=np.int64)
    np.add.at(population, (artist, genre), 1)
    differences = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n, k, len(COLUMNS) - 1))
    np.add.at(grouped, (artist, genre), differences)
    point = np.stack((differences.mean(axis=0),
                      (grouped.sum(axis=0) / population.sum(axis=0)[:, None]).mean(axis=0)), axis=-1)
    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(100):
        draws = rng.integers(n, size=(256, n))
        weights = np.bincount((draws + n * np.arange(len(draws))[:, None]).ravel(),
                              minlength=len(draws) * n).reshape(len(draws), n)
        by_class = weights @ population
        valid = (by_class > 0).all(axis=1)
        by_class = by_class[valid]
        gains = (weights[valid] @ grouped.reshape(n, -1)).reshape(-1, k, len(COLUMNS) - 1)
        samples.append(np.stack((gains.sum(axis=1) / by_class.sum(axis=1)[:, None],
                                 (gains / by_class[:, :, None]).mean(axis=1)), axis=-1))
        kept += len(by_class)
        if kept >= 10000:
            break
    if kept < 10000:
        raise ValueError('not enough artist bootstrap replicates with eight classes')
    tail = .05 / 12
    lower, upper = np.quantile(np.concatenate(samples)[:10000], [tail, 1 - tail], axis=0)
    comparisons = {}
    for idx, cols in enumerate(COLUMNS[1:]):
        lo, hi = lower[idx], upper[idx]
        if (lo[0] > MARGINS[0] and lo[1] > -MARGINS[1]) or (lo[1] > MARGINS[1] and lo[0] > -MARGINS[0]):
            status = 'supports_addition'
        elif (hi < MARGINS).all():
            status = 'below_practical_gain'
        else:
            status = 'inconclusive'
        comparisons[name(cols)] = {'decision': status,
                                   **{score: {'delta': float(p), 'ci': [float(a), float(b)]}
                                      for score, p, a, b in zip(SCORES, point[idx], lo, hi)}}
    return {'songs': len(y), 'artists': n, 'comparisons': comparisons}


def main():
    if RESULT.exists():
        raise SystemExit('Round 23 already has results')
    previous = json.loads(transfer.RESULT.read_text(encoding='utf-8'))
    historical = json.loads(HISTORY.read_text(encoding='utf-8'))
    hashes = {**previous['holdout']['sources_sha256'], **historical['sha256']}
    for path in (HISTORY, transfer.RESULT, transfer.MARKER, PLAN, Path(__file__)):
        hashes[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    transfer.verify_sources(hashes)
    transferred = paired(*read_transfer(previous))
    print('Verified the frozen Round 22 predictions and calculated paired increments.', flush=True)
    training = paired(*reproduce_train(historical))
    transfer.verify_sources(hashes)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'baseline': name(COLUMNS[0]),
              'comparisons_family_coverage': .95, 'interval_coverage': 1 - .05 / 6,
              'practical_gains': dict(zip(SCORES, MARGINS.tolist())), 'source_sha256': hashes,
              'train_grouped_cv_replay': training, 'round22_transfer_reanalysis': transferred}
    with RESULT.open('x', encoding='utf-8') as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Round 23 paired analysis complete.', flush=True)


if __name__ == '__main__':
    main()
