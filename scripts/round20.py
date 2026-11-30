"""Evaluate all eight W4 metadata combinations on the original training folds."""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

import round11 as R11
from round13 import restricted_train_features
from round15 import BASELINE, METRICS, OUT, REPEATS, ROOT, VECT, paired_accuracy_ci
from round17 import CANDIDATE, METADATA, TRAIN_FEATURES, clean_metadata, metadata_blocks


PREREG = ROOT / 'docs/preregistration_round20.md'
RESULT = OUT / 'round20_results.json'
REFERENCE = OUT / 'round17_results.json'
SUBSETS = [cols for size in range(4) for cols in combinations(range(3), size)]
EMPTY, FULL = SUBSETS[0], SUBSETS[-1]


def name(cols):
    return '+'.join(METADATA[i] for i in cols) or BASELINE


def augment(block, scaled, columns):
    return {**block, 'audio': np.column_stack((block['audio'], scaled[:, columns]))}


def cross_validate(df, inputs, y, groups, classes, repeat, reference):
    predictions = {cols: np.full(len(y), -1) for cols in SUBSETS}
    merged = {cols: np.full(len(y), -1) for cols in SUBSETS}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    for train, heldout in cv.split(df, y, groups):
        if np.intersect1d(groups[train], groups[heldout]).size:
            raise ValueError('artist groups overlap')
        if (predictions[EMPTY][heldout] >= 0).any():
            raise ValueError('held-out song appears in multiple folds')
        tr, te = R11.song_blocks(df.iloc[train], df.iloc[heldout], VECT)
        meta_tr, meta_te = metadata_blocks(inputs[train], inputs[heldout])
        for cols in SUBSETS:
            tr_blocks, te_blocks = (augment(tr, meta_tr, cols), augment(te, meta_te, cols)) if cols else (tr, te)
            song, pooled, _ = R11.fit_predict('W', 4.0, tr_blocks, te_blocks,
                                             y[train], groups[train], groups[heldout], classes)
            predictions[cols][heldout], merged[cols][heldout] = song, pooled
    scores, correct = {}, {}
    for cols in SUBSETS:
        if (predictions[cols] < 0).any() or (merged[cols] < 0).any():
            raise ValueError('held-out predictions are incomplete')
        song = classes[predictions[cols]]
        scores[cols] = {
            'repeat': repeat,
            'song_acc': float(accuracy_score(y, song)),
            'song_bacc': float(balanced_accuracy_score(y, song)),
            'song_macro_f1': float(f1_score(y, song, average='macro')),
            'merged_acc': float(accuracy_score(y, classes[merged[cols]])),
            'recall': dict(zip(classes, recall_score(y, song, labels=classes, average=None).tolist())),
        }
        correct[cols] = (song == y).astype(float)
    for cols, historical_name in ((EMPTY, BASELINE), (FULL, CANDIDATE)):
        expected = reference['per_repeat'][historical_name][repeat]
        if expected['repeat'] != repeat or any(
            abs(scores[cols][metric] - expected[metric]) >= 1e-12 for metric in METRICS
        ):
            raise ValueError(f'{historical_name} differs from Round 17 in repeat {repeat}')
    return scores, correct


def factorial_effect(columns, accuracies):
    backgrounds = [cols for cols in SUBSETS if not set(cols) & set(columns)]
    signed_terms = [(part, (-1) ** (len(columns) - size)) for size in range(len(columns) + 1)
                    for part in combinations(columns, size)]
    return float(np.mean([sum(sign * accuracies[tuple(sorted(background + part))]
                              for part, sign in signed_terms) for background in backgrounds]))


def summarize(rows, correct, groups, classes):
    summary = {}
    for cols in SUBSETS:
        summary[cols] = {key: float(np.mean([row[key] for row in rows[cols]])) for key in METRICS}
        summary[cols]['recall'] = {label: float(np.mean([row['recall'][label] for row in rows[cols]]))
                                   for label in classes}
    for cols in SUBSETS:
        for comparator, key in ((EMPTY, 'vs_w4'), (FULL, 'vs_all_three')):
            deltas = correct[cols] - correct[comparator]
            repeat_deltas = deltas.mean(axis=1)
            summary[cols][key] = {
                'song_acc_delta': float(repeat_deltas.mean()),
                'song_acc_delta_by_repeat': repeat_deltas.tolist(),
                'song_acc_delta_artist_ci95': paired_accuracy_ci(deltas, groups),
                'positive_repeats': int((repeat_deltas > 0).sum()),
                'song_bacc_delta': summary[cols]['song_bacc'] - summary[comparator]['song_bacc'],
            }
    minimum_gain = .75 * summary[FULL]['vs_w4']['song_acc_delta']
    eligible = []
    for cols in SUBSETS[1:-1]:
        w4, full = summary[cols]['vs_w4'], summary[cols]['vs_all_three']
        gates = {
            'retains_three_quarters': w4['song_acc_delta'] >= minimum_gain,
            'within_quarter_point': full['song_acc_delta'] >= -.0025,
            'ci_lower_above_negative_half_point': full['song_acc_delta_artist_ci95'][0] > -.005,
            'at_least_four_positive_repeats': w4['positive_repeats'] >= 4,
            'balanced_accuracy_within_half_point': full['song_bacc_delta'] >= -.005,
        }
        summary[cols]['simplification_gates'] = gates
        if all(gates.values()):
            eligible.append(cols)
    selected = min(eligible, default=FULL, key=lambda cols: (
        len(cols), -summary[cols]['song_acc'], -summary[cols]['song_bacc'], cols))
    return summary, selected


def run():
    if RESULT.exists():
        raise SystemExit('Round 20 already has results')
    started = time.monotonic()
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    previous = reference['sha256']
    shared = ['data/train_features.csv', 'data/train_labels.csv', 'outputs/round9_groups.csv',
              'scripts/round11.py', 'scripts/round13.py', 'scripts/round15.py', 'scripts/round17.py']
    paths = (*shared, *(path.relative_to(ROOT).as_posix()
                        for path in (PREREG, Path(__file__), REFERENCE)))
    hashes = {path: R11.sha256(ROOT / path) for path in paths}
    if not reference['passed'] or any(hashes[path] != previous[path] for path in shared):
        raise ValueError('Round 17 training sources or decision differ')

    with restricted_train_features():
        df = R11.load()
    meta = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *METADATA]).set_index('trackID')
    if not meta.index.is_unique:
        raise ValueError('duplicate track ID in metadata')
    inputs = clean_metadata(meta.loc[df.trackID, METADATA].to_numpy(dtype=float))
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    rows, correctness = ({cols: [] for cols in SUBSETS} for _ in range(2))
    for repeat in REPEATS:
        scores, correct = cross_validate(df, inputs, y, groups, classes, repeat, reference)
        for cols in SUBSETS:
            rows[cols].append(scores[cols])
            correctness[cols].append(correct[cols])
        print(f'Repeat {repeat + 1}/5 complete. Both historical endpoints reproduced.', flush=True)
    summary, selected = summarize(rows, {cols: np.asarray(x) for cols, x in correctness.items()}, groups, classes)
    accuracies = {cols: stats['song_acc'] for cols, stats in summary.items()}
    if any(R11.sha256(ROOT / path) != digest for path, digest in hashes.items()):
        raise ValueError('a source changed during the experiment')
    result = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started, 'sklearn_version': sklearn.__version__,
        'songs': len(y), 'artist_groups': int(np.unique(groups).size),
        'metadata_columns': METADATA, 'historical_endpoints_reproduced': True, 'sha256': hashes,
        'per_repeat': {name(cols): scores for cols, scores in rows.items()},
        'summary': {name(cols): scores for cols, scores in summary.items()},
        'factorial_song_accuracy_effects': {name(cols): factorial_effect(cols, accuracies) for cols in SUBSETS[1:]},
        'selected': name(selected), 'simplified': selected != FULL,
    }
    with RESULT.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Selected {result["selected"]}, simplified={result["simplified"]}', flush=True)


if __name__ == '__main__':
    run()
