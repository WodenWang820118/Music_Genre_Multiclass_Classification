"""Score the fixed Round 17 comparison once on the frozen Round 18 holdout."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

import round11 as R11
from round13 import restricted_train_features
from round15 import BASELINE, OUT, ROOT, VECT, paired_accuracy_ci
from round17 import CANDIDATE, METADATA, TRAIN_FEATURES, clean_metadata, metadata_blocks
from round18_prepare import COVERAGE, FEATURES, LABELS, MANIFEST, PREREG, SOURCE, file_sha256

RESULT = OUT / 'round18_results.json'
MARKER = SOURCE / 'round18_score.started'
REFERENCE = OUT / 'round17_results.json'


def score():
    if RESULT.exists() or MARKER.exists():
        raise SystemExit('Round 18 was already scored or began opening the holdout labels')
    if not MANIFEST.exists():
        if COVERAGE.exists():
            raise SystemExit('Round 18 coverage failed. See outputs/round18_coverage.json.')
        raise SystemExit('Build and freeze the round18 holdout before scoring')
    start = time.monotonic()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if (manifest['audited_overlap_count'] != 0
            or file_sha256(FEATURES) != manifest['features_sha256']
            or file_sha256(PREREG) != manifest['sources_sha256'][PREREG.relative_to(ROOT).as_posix()]):
        raise SystemExit('the holdout or registration differs from the frozen overlap audit')
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    shared = ['data/train_features.csv', 'data/train_labels.csv', 'outputs/round9_groups.csv',
              'scripts/round11.py', 'scripts/round13.py', 'scripts/round15.py', 'scripts/round17.py']
    hashes = {path: file_sha256(ROOT / path) for path in shared}
    if reference['passed'] is not True or any(hashes[path] != reference['sha256'][path] for path in shared):
        raise SystemExit('Round 17 shared sources or pre-registered decision differ')

    with restricted_train_features():
        train = R11.load()
    train_meta = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *METADATA]).set_index('trackID')
    holdout = pd.read_csv(FEATURES, usecols=['trackID', 'group', 'tags', *VECT, *METADATA],
                          keep_default_na=False)
    if (not train_meta.index.is_unique or not holdout.trackID.is_unique
            or len(holdout) != manifest['songs'] or holdout.group.nunique() != manifest['artists']):
        raise SystemExit('invalid training or holdout identity counts')
    ytr, gtr, gte = train.genre.to_numpy(), train.group.to_numpy(), holdout.group.to_numpy()
    classes = np.unique(ytr)
    btr, bte = R11.song_blocks(train, holdout, VECT)
    meta_tr, meta_te = metadata_blocks(
        clean_metadata(train_meta.loc[train.trackID, METADATA].to_numpy(dtype=float)),
        clean_metadata(holdout[METADATA].to_numpy(dtype=float)),
    )
    augmented_tr = {**btr, 'audio': np.column_stack((btr['audio'], meta_tr))}
    augmented_te = {**bte, 'audio': np.column_stack((bte['audio'], meta_te))}
    predicted = {}
    for name, tr, te in ((BASELINE, btr, bte), (CANDIDATE, augmented_tr, augmented_te)):
        indices, _, _ = R11.fit_predict('W', 4.0, tr, te, ytr, gtr, gte, classes)
        predicted[name] = classes[indices]

    with MARKER.open('x', encoding='utf-8') as marker:
        marker.write(datetime.now(timezone.utc).isoformat() + '\n')
    if file_sha256(LABELS) != manifest['labels_sha256']:
        raise SystemExit('holdout labels differ from the frozen manifest')
    labels = pd.read_csv(LABELS, usecols=['trackID', 'genre'])
    if (not labels.trackID.equals(holdout.trackID)
            or not np.array_equal(np.unique(labels.genre.to_numpy()), classes)):
        raise SystemExit('holdout labels do not align with the feature rows or classes')
    y = labels.genre.to_numpy()
    summary = {}
    for name, pred in predicted.items():
        summary[name] = {
            'song_acc': float(accuracy_score(y, pred)),
            'song_bacc': float(balanced_accuracy_score(y, pred)),
            'song_macro_f1': float(f1_score(y, pred, average='macro')),
            'recall': dict(zip(classes, recall_score(y, pred, labels=classes, average=None).tolist())),
        }
    per_song = (predicted[CANDIDATE] == y).astype(float) - (predicted[BASELINE] == y)
    ci = paired_accuracy_ci([per_song], gte)
    accuracy_delta = summary[CANDIDATE]['song_acc'] - summary[BASELINE]['song_acc']
    bacc_delta = summary[CANDIDATE]['song_bacc'] - summary[BASELINE]['song_bacc']
    result = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - start,
        'sklearn_version': sklearn.__version__,
        'holdout': manifest,
        'summary': summary,
        'song_acc_delta': accuracy_delta,
        'song_acc_delta_artist_ci95': ci,
        'song_bacc_delta': bacc_delta,
        'confirmed': accuracy_delta >= .01 and ci[0] > 0 and bacc_delta >= -.005,
        'scoring_sources_sha256': {**hashes, Path(__file__).relative_to(ROOT).as_posix(): file_sha256(Path(__file__)),
                                   REFERENCE.relative_to(ROOT).as_posix(): file_sha256(REFERENCE),
                                   MANIFEST.relative_to(ROOT).as_posix(): file_sha256(MANIFEST)},
    }
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with RESULT.open('x', encoding='utf-8') as output:
        output.write(encoded)
    print(encoded, flush=True)


if __name__ == '__main__':
    score()
