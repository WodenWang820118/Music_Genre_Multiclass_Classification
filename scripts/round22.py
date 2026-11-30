"""Freeze and score the eight W4 variants on the Tagtraum transfer cohort."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

import round11 as R11
from round13 import restricted_train_features
from round15 import OUT, ROOT, VECT
from round17 import METADATA, TRAIN_FEATURES, clean_metadata, metadata_blocks
from round18_prepare import EXPECTED_GENRES, SOURCE, file_sha256
from round20 import EMPTY, FULL, SUBSETS, augment, factorial_effect, name
from round21_coverage import RESULT as AUDIT, audit


PREREG = ROOT / 'docs/preregistration_round22.md'
RESULT = OUT / 'round22_results.json'
REFERENCE = OUT / 'round20_results.json'
ARCHIVE = SOURCE / 'lmd_matched_h5.tar.gz'
CANDIDATES = SOURCE / 'round22_candidates.json'
FEATURES = SOURCE / 'round22_features.csv'
LABELS = SOURCE / 'round22_labels.csv'
MANIFEST = SOURCE / 'round22_manifest.json'
PREDICTIONS = SOURCE / 'round22_predictions.csv'
MARKER = SOURCE / 'round22_score.started'
TWO = (0, 2)


def json_text(data):
    return json.dumps(data, indent=2, allow_nan=False) + '\n'


def save(path, data):
    with path.open('x', encoding='utf-8') as output:
        output.write(json_text(data))


def verify_sources(hashes):
    if any(file_sha256(ROOT / path) != expected for path, expected in hashes.items()):
        raise ValueError('a source differs from its recorded SHA-256')


def freeze_candidates():
    if CANDIDATES.exists() or holdout_started():
        raise SystemExit('Round 22 already has frozen candidates')
    audited = json.loads(AUDIT.read_text(encoding='utf-8'))
    rebuilt, candidates, controls = audit()
    for key in audited.keys() - {'sources_sha256'}:
        if audited[key] != rebuilt[key]:
            raise ValueError(f'candidate selection differs from the coverage audit: {key}')
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    sources = {**rebuilt['sources_sha256'], **reference['sha256']}
    for path in (PREREG, REFERENCE, Path(__file__)):
        sources[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    verify_sources(sources)
    AUDIT.write_text(json_text(rebuilt), encoding='utf-8', newline='\n')
    sources[AUDIT.relative_to(ROOT).as_posix()] = file_sha256(AUDIT)
    save(CANDIDATES, {'sources_sha256': sources, 'rows': candidates, 'controls': controls})
    print(f'Frozen {len(candidates)} candidate recordings and {len(controls)} numerical controls.', flush=True)


def holdout_started():
    return MANIFEST.exists() or MARKER.exists() or RESULT.exists()


def hdf5_features():
    # h5py is only needed by the archive-reading stage.
    sys.path.insert(0, str(SOURCE / 'deps'))
    import h5py

    panel = json.loads(CANDIDATES.read_text(encoding='utf-8'))
    verify_sources(panel['sources_sha256'])
    wanted = {row[0] for row in panel['rows']} | panel['controls'].keys()
    selected, invalid, encountered = {}, set(), set()
    start_hash = file_sha256(ARCHIVE)
    with gzip.open(ARCHIVE, 'rb') as unpacked, tarfile.open(fileobj=unpacked, mode='r|') as archive:
        for entry in archive:
            track = Path(entry.name).stem
            if not entry.isfile() or track not in wanted:
                continue
            if track in encountered:
                raise ValueError('repeated HDF5 track in the source')
            encountered.add(track)
            with archive.extractfile(entry) as contents, h5py.File(io.BytesIO(contents.read()), 'r') as song:
                scalar = song['analysis/songs'][0]
                if scalar['track_id'].decode('ascii') != track:
                    raise ValueError('HDF5 track ID differs from its entry name')
                timbre = song['analysis/segments_timbre'][:]
                if timbre.ndim != 2 or timbre.shape[1] != 12 or not len(timbre):
                    invalid.add(track)
                    continue
                values = np.concatenate((timbre.mean(axis=0), timbre.var(axis=0),
                                         [scalar[field] for field in METADATA]))
                if not np.isfinite(values).all() or values[-1] <= 0:
                    invalid.add(track)
                    continue
                selected[track] = values.tolist()
        while unpacked.read(1024 * 1024):
            pass
    controls = panel['controls']
    checked = len(controls.keys() & selected.keys())
    if checked != len(controls) or not all(np.allclose(selected[track], expected, rtol=2e-5, atol=2e-5)
                                           for track, expected in controls.items()):
        raise ValueError(f'original audio reconstruction failed in the {checked} available controls')
    if file_sha256(ARCHIVE) != start_hash:
        raise ValueError('HDF5 archive changed during extraction')
    return panel, selected, invalid, start_hash


def freeze_holdout():
    if holdout_started():
        raise SystemExit('Round 22 already has a frozen holdout or has started scoring')
    panel, hdf5, invalid, archive_hash = hdf5_features()
    rows, labels = [], []
    songs, keys, artists, missing, invalid_counts = Counter(), {}, defaultdict(set), Counter(), Counter()
    source_labels = Counter()
    for track, artist, genre, tags, marsyas, source_label in panel['rows']:
        if track not in hdf5:
            (invalid_counts if track in invalid else missing)[genre] += 1
            continue
        group = keys.setdefault(tuple(artist), len(keys))
        numeric = hdf5[track]
        labels.append((len(rows), genre))
        rows.append((len(rows), group, tags, *numeric[:24], *marsyas, *numeric[24:]))
        songs[genre] += 1
        artists[genre].add(group)
        source_labels[source_label] += 1
    if set(songs) != EXPECTED_GENRES:
        raise ValueError(f'holdout does not cover all eight genres: {dict(songs)}')
    for path, header, records in ((FEATURES, ('trackID', 'group', 'tags', *VECT, *METADATA), rows),
                                  (LABELS, ('trackID', 'genre'), labels)):
        with path.open('w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(records)
    save(MANIFEST, {'sources_sha256': panel['sources_sha256'], 'features_sha256': file_sha256(FEATURES),
                    'labels_sha256': file_sha256(LABELS), 'candidates_sha256': file_sha256(CANDIDATES),
                    'lakh_hdf5_archive_sha256': archive_hash, 'original_hdf5_numeric_controls': len(panel['controls']),
                    'songs': len(rows), 'artists': len(keys), 'songs_per_genre': dict(songs),
                    'artists_per_genre': {g: len(ids) for g, ids in artists.items()},
                    'missing_hdf5_per_genre': dict(missing), 'invalid_hdf5_per_genre': dict(invalid_counts),
                    'tagtraum_labels': dict(source_labels)})
    print(f'Frozen {len(rows)} tracks from {len(keys)} artist groups.', flush=True)


def predict(holdout):
    with restricted_train_features():
        train = R11.load()
    if len(train) != 7678 or train.group.nunique() != 492 or set(train.genre) != EXPECTED_GENRES:
        raise ValueError('training cohort does not match the registration')
    metadata = pd.read_csv(TRAIN_FEATURES, usecols=['trackID', *METADATA]).set_index('trackID')
    y, gtr, gte = train.genre.to_numpy(), train.group.to_numpy(), holdout.group.to_numpy()
    classes = np.unique(y)
    tr, te = R11.song_blocks(train, holdout, VECT)
    meta_tr, meta_te = metadata_blocks(
        clean_metadata(metadata.loc[train.trackID, METADATA].to_numpy(dtype=float)),
        clean_metadata(holdout[METADATA].to_numpy(dtype=float)),
    )
    predictions = pd.DataFrame({'trackID': holdout.trackID})
    for cols in SUBSETS:
        tr_blocks, te_blocks = (augment(tr, meta_tr, cols), augment(te, meta_te, cols)) if cols else (tr, te)
        song, _, _ = R11.fit_predict('W', 4.0, tr_blocks, te_blocks, y, gtr, gte, classes)
        predictions[name(cols)] = classes[song]
    return predictions


def intervals(correct, genres, groups):
    """Joint song and per-class accuracy draws, resampling whole artists."""
    _, group = np.unique(groups, return_inverse=True)
    _, genre = np.unique(genres, return_inverse=True)
    n_groups, n_classes = len(set(group)), len(EXPECTED_GENRES)
    population = np.zeros((n_groups, n_classes), dtype=np.int64)
    np.add.at(population, (group, genre), 1)
    successes = np.zeros((n_groups, len(SUBSETS), n_classes), dtype=np.int64)
    for idx, cols in enumerate(SUBSETS):
        np.add.at(successes[:, idx, :], (group, genre), correct[cols])
    success_matrix = successes.reshape(n_groups, -1)
    all_draws = []
    rng = np.random.default_rng(15)
    kept = 0
    for _ in range(100):
        draws = rng.integers(n_groups, size=(256, n_groups))
        row_ids = np.arange(len(draws))[:, None] * n_groups
        weights = np.bincount((draws + row_ids).ravel(),
                              minlength=len(draws) * n_groups).reshape(len(draws), n_groups)
        denom = weights @ population
        valid = (denom > 0).all(axis=1)
        denom = denom[valid]
        numer = (weights[valid] @ success_matrix).reshape(-1, len(SUBSETS), n_classes)
        all_draws.append(np.stack((numer.sum(axis=2) / denom.sum(axis=1)[:, None],
                                   (numer / denom[:, None, :]).mean(axis=2)), axis=-1))
        kept += len(denom)
        if kept >= 10_000:
            return np.concatenate(all_draws, axis=0)[:10_000]
    raise ValueError('insufficient bootstrap draws containing all eight classes')


def compare(y, groups, predictions):
    summary, correct = {}, {}
    classes = sorted(EXPECTED_GENRES)
    for cols in SUBSETS:
        pred = predictions[name(cols)]
        correct[cols] = (pred == y).astype(np.int64).to_numpy()
        summary[name(cols)] = {'song_acc': float(accuracy_score(y, pred)),
                               'song_bacc': float(balanced_accuracy_score(y, pred)),
                               'song_macro_f1': float(f1_score(y, pred, average='macro')),
                               'recall': dict(zip(classes, recall_score(y, pred, labels=classes, average=None).tolist()))}
    draws = intervals(correct, y, groups)
    fields = ('song_acc', 'song_bacc')
    for idx, cols in enumerate(SUBSETS):
        stats = summary[name(cols)]
        ci = np.quantile(draws[:, idx] - draws[:, 0], [.025, .975], axis=0).T
        stats['vs_w4'] = {key: {'delta': stats[key] - summary[name(EMPTY)][key], 'ci95': limits.tolist()}
                          for key, limits in zip(fields, ci)}
    ci = np.quantile(draws[:, -1] - draws[:, SUBSETS.index(TWO)], [.0125, .9875], axis=0).T
    main = {key: {'delta': summary[name(FULL)][key] - summary[name(TWO)][key], 'ci97_5': limits.tolist()}
            for key, limits in zip(fields, ci)}
    (acc_lo, acc_hi), (bacc_lo, bacc_hi) = ci
    if (acc_lo > .0025 and bacc_lo > -.005) or (bacc_lo > .005 and acc_lo > -.0025):
        decision = 'keep_loudness'
    elif acc_hi < .0025 and bacc_hi < .005:
        decision = 'prefer_two'
    else:
        decision = 'inconclusive'
    return summary, main, decision


def score():
    if MARKER.exists() or RESULT.exists():
        raise SystemExit('Round 22 already began scoring')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    verify_sources(manifest['sources_sha256'])
    if file_sha256(FEATURES) != manifest['features_sha256']:
        raise ValueError('holdout features differ from the manifest')
    holdout = pd.read_csv(FEATURES, keep_default_na=False)
    if (len(holdout) != manifest['songs'] or not holdout.trackID.is_unique
            or holdout.group.nunique() != manifest['artists']):
        raise ValueError('invalid holdout identity')
    predictions = predict(holdout)
    predictions.to_csv(PREDICTIONS, index=False, lineterminator='\n')
    prediction_sha = file_sha256(PREDICTIONS)
    save(MARKER, {'started_utc': datetime.now(timezone.utc).isoformat(), 'predictions_sha256': prediction_sha})
    if file_sha256(LABELS) != manifest['labels_sha256']:
        raise ValueError('holdout labels differ from the manifest')
    labels = pd.read_csv(LABELS)
    if not labels.trackID.equals(predictions.trackID) or labels.genre.value_counts().to_dict() != manifest['songs_per_genre']:
        raise ValueError('frozen labels do not match the cohort')
    summary, main, decision = compare(labels.genre, holdout.group.to_numpy(), predictions)
    accuracies = {cols: summary[name(cols)]['song_acc'] for cols in SUBSETS}
    save(RESULT, {'scored_utc': datetime.now(timezone.utc).isoformat(), 'sklearn_version': sklearn.__version__,
                  'holdout': manifest, 'manifest_sha256': file_sha256(MANIFEST),
                  'predictions_sha256': prediction_sha, 'summary': summary,
                  'factorial_song_accuracy_effects': {name(cols): factorial_effect(cols, accuracies)
                                                      for cols in SUBSETS[1:]},
                  'loudness_conditional': main, 'decision': decision})
    print(json_text({'decision': decision, 'loudness_conditional': main}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('candidates', 'freeze', 'score'))
    {'candidates': freeze_candidates, 'freeze': freeze_holdout, 'score': score}[parser.parse_args().stage]()
