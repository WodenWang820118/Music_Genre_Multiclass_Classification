"""Round 15: compare song-level and artist-level lyrics IDF on train (CPU)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

import round11 as R11
from round13 import restricted_train_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PREREG = ROOT / 'docs/preregistration_round15.md'
RESULT = OUT / 'round15_results.json'
VECT = [f'vect_{i}' for i in range(1, 149)]
REPEATS = range(5)
BASELINE = 'W4'
CANDIDATE = 'W4_artist_idf'
METRICS = ('song_acc', 'song_bacc', 'song_macro_f1', 'merged_acc')


def artist_idf_ratio(lyrics, groups):
    """Recover the song IDF from training presence and rescale to artist IDF."""
    _, codes = np.unique(groups, return_inverse=True)
    n_artists = int(codes.max()) + 1
    membership = csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                            shape=(n_artists, len(codes)))
    song_df = lyrics.getnnz(axis=0)
    artist_df = (membership @ lyrics).getnnz(axis=0)
    song_idf = np.log((1 + len(codes)) / (1 + song_df)) + 1
    artist_idf = np.log((1 + n_artists) / (1 + artist_df)) + 1
    return artist_idf / song_idf


def with_artist_idf(block, ratio):
    # The second row normalization cancels the original song-level L2 normalization.
    lyrics = normalize(block['lyrics'].multiply(ratio).tocsr(), copy=False)
    return {**block, 'lyrics': lyrics}


def cv_repeat(df, y, groups, classes, repeat):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    predictions = {name: np.full(len(df), -1) for name in (BASELINE, CANDIDATE)}
    merged = {name: np.full(len(df), -1) for name in predictions}
    for train, heldout in splitter.split(df, y, groups):
        if np.intersect1d(groups[train], groups[heldout]).size:
            raise ValueError('artist groups overlap between train and held-out')
        if (predictions[BASELINE][heldout] >= 0).any():
            raise ValueError('song appears in multiple held-out folds')
        tr, te = R11.song_blocks(df.iloc[train], df.iloc[heldout], VECT)
        ratio = artist_idf_ratio(tr['lyrics'], groups[train])
        pairs = ((BASELINE, tr, te),
                 (CANDIDATE, with_artist_idf(tr, ratio), with_artist_idf(te, ratio)))
        for name, train_blocks, heldout_blocks in pairs:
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
    delta = ((classes[predictions[CANDIDATE]] == y).astype(float)
             - (classes[predictions[BASELINE]] == y))
    return rows, delta


def paired_accuracy_ci(deltas, groups):
    _, codes = np.unique(groups, return_inverse=True)
    sizes = np.bincount(codes)
    gains = np.bincount(codes, weights=np.mean(deltas, axis=0))
    draws = np.random.default_rng(15).integers(len(sizes), size=(10_000, len(sizes)))
    estimates = gains[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def final():
    if RESULT.exists():
        raise SystemExit('round15 results exist')
    started = time.monotonic()
    gate_path = OUT / 'round12_gate.json'
    curve_path = OUT / 'round14_results.json'
    groups_path = OUT / 'round9_groups.csv'
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    curve = json.loads(curve_path.read_text(encoding='utf-8'))
    group_bytes = groups_path.read_bytes()
    group_hash = hashlib.sha256(group_bytes).hexdigest()
    crlf = group_bytes.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    group_hash_crlf = hashlib.sha256(crlf).hexdigest()
    if (gate['passed'] is not True or curve['gate_passed'] is not True
            or gate['round9_groups_sha256'] != curve['round9_groups_sha256']
            or gate['round9_groups_sha256'] not in (group_hash, group_hash_crlf)):
        raise SystemExit('W4 references failed their provenance checks')
    with restricted_train_features():
        df = R11.load()
    y, groups = df.genre.to_numpy(), df.group.to_numpy()
    classes = np.unique(y)
    rows = {BASELINE: [], CANDIDATE: []}
    deltas = []
    for repeat in REPEATS:
        scores, delta = cv_repeat(df, y, groups, classes, repeat)
        baseline = scores[BASELINE]
        r12, r14 = gate['per_repeat'][BASELINE][repeat], curve['per_repeat']['A1.0'][repeat]
        if r12['repeat'] != repeat or r14['repeat'] != repeat:
            raise SystemExit('W4 reference repeat order is invalid')
        for metric, ref in (('song_acc', r12), ('merged_acc', r12), ('song_bacc', r14)):
            if not abs(baseline[metric] - ref[metric]) < 1e-12:
                raise SystemExit(f'W4 reference mismatch in repeat {repeat} for {metric}: '
                                 f'{baseline[metric]:.12f} vs {ref[metric]:.12f}')
        for name, row in scores.items():
            rows[name].append(row)
        deltas.append(delta)
        print(f'Repeat {repeat} completed and W4 gate passed', flush=True)

    summary = {}
    for name, repeats in rows.items():
        summary[name] = {metric: float(np.mean([row[metric] for row in repeats])) for metric in METRICS}
        summary[name]['recall'] = {label: float(np.mean([row['recall'][label] for row in repeats]))
                                   for label in classes}
    delta_by_repeat = [b['song_acc'] - a['song_acc'] for a, b in zip(rows[BASELINE], rows[CANDIDATE])]
    mean_delta = summary[CANDIDATE]['song_acc'] - summary[BASELINE]['song_acc']
    bacc_delta = summary[CANDIDATE]['song_bacc'] - summary[BASELINE]['song_bacc']
    positive_repeats = sum(delta > 0 for delta in delta_by_repeat)
    inputs = (PREREG, Path(__file__), Path(R11.__file__), ROOT / 'scripts/round13.py',
              gate_path, curve_path, groups_path, ROOT / 'data/train_features.csv',
              ROOT / 'data/train_labels.csv')
    result = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'songs': len(y),
        'groups': len(np.unique(groups)),
        'sha256': {path.relative_to(ROOT).as_posix(): R11.sha256(path) for path in inputs},
        'round9_groups_crlf_sha256': group_hash_crlf,
        'w4_gate_passed': True,
        'per_repeat': rows,
        'summary': summary,
        'song_acc_delta': mean_delta,
        'song_acc_delta_by_repeat': delta_by_repeat,
        'song_acc_delta_artist_ci95': paired_accuracy_ci(deltas, groups),
        'positive_repeats': positive_repeats,
        'song_bacc_delta': bacc_delta,
        'passed': mean_delta >= 0.01 and positive_repeats >= 4 and bacc_delta >= -0.005,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as output:
        output.write(encoded)
    print(f'Accuracy delta {mean_delta:+.2%}; positive repeats {positive_repeats}/5; '
          f'balanced accuracy delta {bacc_delta:+.2%}; passed={result["passed"]}', flush=True)


def selftest():
    tags = ['common, solo', 'solo', 'common, other', 'other', '']
    groups = np.array([1, 1, 2, 3, 4])
    vec = TfidfVectorizer(tokenizer=R11.split_tags, token_pattern=None, lowercase=False,
                          min_df=2, sublinear_tf=True).fit(tags)
    train = vec.transform(tags)
    heldout = vec.transform(['common, solo, unseen', 'unseen', ''])
    ratio = artist_idf_ratio(train, groups)
    expected_idf = np.log(5 / np.array([3, 3, 2])) + 1
    np.testing.assert_allclose(ratio * vec.idf_, expected_idf)
    wanted = normalize(np.array([[expected_idf[0], 0, expected_idf[2]], [0, 0, 0], [0, 0, 0]]))
    np.testing.assert_allclose(with_artist_idf({'lyrics': heldout}, ratio)['lyrics'].toarray(), wanted)
    identity = artist_idf_ratio(train, np.arange(len(tags)))
    np.testing.assert_allclose(identity, 1)
    np.testing.assert_allclose(with_artist_idf({'lyrics': train}, identity)['lyrics'].toarray(),
                               train.toarray())
    assert paired_accuracy_ci([np.ones(len(tags))], groups) == [1.0, 1.0]
    print('Round 15 selftest passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
