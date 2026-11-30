"""Compare fixed audio-only models on the disjoint MSD cohort."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.preprocessing import RobustScaler

from round15 import OUT, ROOT, VECT, paired_accuracy_ci
from round17 import clean_metadata, metadata_blocks
from round18_prepare import (
    DUPLICATES, EXPECTED_GENRES, METADATA, SOURCE, TONE_COLUMNS, file_sha256,
    group_duplicates, identity_keys, local_identities, official_genres, original_songs, read_marsyas,
)
from round18_recording_coverage import RECORDING_KEYS


AUDIT = OUT / 'round18_recording_coverage.json'
RESULT = OUT / 'round19_results.json'
MANIFEST = SOURCE / 'round19_manifest.json'
FEATURES = SOURCE / 'round19_features.csv'
LABELS = SOURCE / 'round19_labels.csv'
PREDICTIONS = SOURCE / 'round19_predictions.csv'
MARKER = SOURCE / 'round19_score.started'
PREREG = ROOT / 'docs/preregistration_round19.md'
MODELS = ('audio', 'audio_plus_metadata')
TRAIN_FEATURES = ROOT / 'data/train_features.csv'
TRAIN_LABELS = ROOT / 'data/train_labels.csv'
TRAIN_GROUPS = OUT / 'round9_groups.csv'


def save_json(path, data):
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(data, indent=2, allow_nan=False) + '\n')


def freeze():
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    prior = json.loads((OUT / 'round17_results.json').read_text(encoding='utf-8'))['sha256']
    shared = [TRAIN_FEATURES, TRAIN_LABELS, TRAIN_GROUPS, ROOT / 'scripts/round15.py',
              ROOT / 'scripts/round17.py']
    sources = dict(audit['sources_sha256'])
    sources.update({path.relative_to(ROOT).as_posix(): prior[path.relative_to(ROOT).as_posix()]
                    for path in shared})
    if any(file_sha256(ROOT / name) != expected for name, expected in sources.items()):
        raise ValueError('inputs differ from the earlier audits or training run')
    for path in (AUDIT, PREREG, Path(__file__), OUT / 'round17_results.json',
                 ROOT / 'scripts/round18_recording_coverage.py'):
        sources[path.relative_to(ROOT).as_posix()] = file_sha256(path)

    rows = {row['track_id']: row for row in official_genres() if row['genre'] in EXPECTED_GENRES}
    old_titles, old_signatures = original_songs()
    catalog, possible = local_identities(set(rows), old_titles)
    audio = read_marsyas(set(rows) | set().union(*possible.values()))
    duplicates = group_duplicates(DUPLICATES)
    old_tracks = {track for track, (_, sig) in audio.items() if track in catalog and sig in old_signatures}
    if {audio[track][1] for track in old_tracks} != set(old_signatures):
        raise ValueError('could not reconstruct every original fingerprint')
    excluded = set().union(*(identity_keys(track, catalog[track], duplicates, audio[track][1])
                             for track in old_tracks))
    excluded.update(('fingerprint', sig) for sig in old_signatures)
    seen, retained_keys, group_codes = set(), set(), {}
    songs, artists = Counter(), defaultdict(set)
    data, labels = [], []
    for track in sorted(rows.keys() & catalog.keys() & audio.keys()):
        identity = catalog[track]
        values, signature = audio[track]
        keys = identity_keys(track, identity, duplicates, signature)
        recording = {pair for pair in keys if pair[0] in RECORDING_KEYS}
        numbers = [float(rows[track][column]) for column in (*TONE_COLUMNS, *METADATA)]
        if (not identity[1] or not identity[3] or keys & excluded or recording & seen
                or not all(math.isfinite(value) for value in numbers)):
            continue
        seen.update(recording)
        retained_keys.update(keys)
        artist = ('mbid', identity[2]) if identity[2] else ('artist', identity[1])
        group = group_codes.setdefault(artist, len(group_codes))
        genre = rows[track]['genre']
        songs[genre] += 1
        artists[genre].add(group)
        labels.append((len(data), genre))
        data.append((len(data), group, *numbers[:24], *values, *numbers[24:]))
    if retained_keys & excluded or len(data) != 29133:
        raise ValueError('holdout size or recording exclusion differs from the audit')
    artist_counts = {genre: len(artists[genre]) for genre in sorted(EXPECTED_GENRES)}
    for genre, expected in audit['genres'].items():
        if (songs[genre] != expected['audio_metadata_tracks_after_recording_dedup']
                or artist_counts[genre] != expected['audio_metadata_artist_groups_after_recording_dedup']):
            raise ValueError(f'holdout coverage differs from the audit for {genre}')
    for path, header, records in ((FEATURES, ('trackID', 'group', *VECT, *METADATA), data),
                                  (LABELS, ('trackID', 'genre'), labels)):
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(records)
    save_json(MANIFEST, {'sources_sha256': sources, 'features_sha256': file_sha256(FEATURES),
                        'labels_sha256': file_sha256(LABELS), 'songs_per_genre': dict(songs),
                        'artists_per_genre': artist_counts, 'songs': len(data), 'artists': len(group_codes),
                        'audited_overlap_count': 0})
    print(f'Frozen {len(data)} external songs in {len(group_codes)} artist groups.', flush=True)


def predict(holdout):
    train = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *VECT, *METADATA])
    labels = pd.read_csv(TRAIN_LABELS, usecols=['trackID', 'genre'])
    groups = pd.read_csv(TRAIN_GROUPS, usecols=['trackID', 'group', 'split'])
    train = (train.merge(labels, on='trackID', validate='1:1')
             .merge(groups.loc[groups.split == 'train', ['trackID', 'group']], on='trackID', validate='1:1'))
    if len(train) != 7678 or train[['genre', 'group']].isna().any().any() or set(train.genre) != EXPECTED_GENRES:
        raise ValueError('invalid train coverage')
    scaler = RobustScaler().fit(train[VECT])
    audio_tr, audio_te = (np.clip(scaler.transform(frame[VECT]), -5, 5) / np.sqrt(len(VECT))
                          for frame in (train, holdout))
    meta_tr, meta_te = metadata_blocks(*(clean_metadata(frame[METADATA].to_numpy(dtype=float))
                                        for frame in (train, holdout)))
    codes, _ = pd.factorize(train.group)
    weights = 1.0 / np.bincount(codes)[codes]
    weights *= len(weights) / weights.sum()
    predictions = pd.DataFrame({'trackID': holdout.trackID})
    for name, tr, te in ((MODELS[0], audio_tr, audio_te),
                         (MODELS[1], np.column_stack((audio_tr, meta_tr)),
                          np.column_stack((audio_te, meta_te)))):
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = LogisticRegression(C=4, max_iter=5000).fit(tr, train.genre, sample_weight=weights)
        predictions[name] = model.predict(te)
    return predictions


def run():
    if MARKER.exists() or RESULT.exists():
        raise SystemExit('Round 19 scoring has already started')
    if not MANIFEST.exists():
        freeze()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if (manifest['audited_overlap_count'] or file_sha256(FEATURES) != manifest['features_sha256']
            or any(file_sha256(ROOT / name) != expected
                   for name, expected in manifest['sources_sha256'].items())):
        raise ValueError('frozen inputs differ from their manifest')
    holdout = pd.read_csv(FEATURES)
    if (len(holdout) != manifest['songs'] or not holdout.trackID.is_unique
            or holdout.group.nunique() != manifest['artists']):
        raise ValueError('holdout identity counts differ from the manifest')
    predictions = predict(holdout)
    predictions.to_csv(PREDICTIONS, index=False, lineterminator='\n')
    prediction_sha = file_sha256(PREDICTIONS)
    save_json(MARKER, {'started_utc': datetime.now(timezone.utc).isoformat(), 'predictions_sha256': prediction_sha})
    if file_sha256(LABELS) != manifest['labels_sha256']:
        raise ValueError('frozen labels differ from their manifest')
    labels = pd.read_csv(LABELS)
    if not labels.trackID.equals(predictions.trackID) or set(labels.genre) != EXPECTED_GENRES:
        raise ValueError('holdout labels do not align with predictions and classes')
    y, group = labels.genre.to_numpy(), holdout.group.to_numpy()
    classes = sorted(EXPECTED_GENRES)
    outcomes, summary = {}, {}
    for name in MODELS:
        pred = predictions[name].to_numpy()
        outcomes[name] = (pred == y).astype(float)
        summary[name] = {'song_acc': float(accuracy_score(y, pred)),
                         'song_bacc': float(balanced_accuracy_score(y, pred)),
                         'song_macro_f1': float(f1_score(y, pred, average='macro')),
                         'artist_equal_song_acc': float(pd.Series(outcomes[name]).groupby(group).mean().mean()),
                         'recall': dict(zip(classes, recall_score(y, pred, labels=classes, average=None).tolist()))}
    base, candidate = MODELS
    delta = outcomes[candidate] - outcomes[base]
    accuracy_gain = float(delta.mean())
    ci = paired_accuracy_ci([delta], group)
    balanced_gain = summary[candidate]['song_bacc'] - summary[base]['song_bacc']
    gates = {'accuracy_gain_at_least_one_point': accuracy_gain >= .01, 'ci_lower_positive': ci[0] > 0,
             'balanced_accuracy_drop_at_most_half_point': balanced_gain >= -.005}
    save_json(RESULT, {'scored_utc': datetime.now(timezone.utc).isoformat(), 'sklearn_version': sklearn.__version__,
                      'holdout': manifest, 'manifest_sha256': file_sha256(MANIFEST),
                      'predictions_sha256': prediction_sha, 'summary': summary,
                      'song_acc_delta': accuracy_gain, 'song_acc_delta_artist_ci95': ci,
                      'song_bacc_delta': balanced_gain, 'gates': gates, 'passed': all(gates.values())})
    print(json.dumps({'summary': summary, 'accuracy_gain': accuracy_gain, 'ci': ci, 'gates': gates}), flush=True)


if __name__ == '__main__':
    run()
