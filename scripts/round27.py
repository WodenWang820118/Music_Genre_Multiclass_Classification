"""Round 27: external unseen-artist transfer validation on frozen Round 22 (full) and Round 19 (audio-only) cohorts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

import round11 as R11
from round15 import OUT, ROOT, VECT
from round18_prepare import EXPECTED_GENRES, file_sha256
import round24 as R24
import round25 as R25
import round26 as R26

PREREG = ROOT / 'docs/preregistration_round27.md'
RESULT = OUT / 'round27_results.json'
EXT_DIR = OUT / 'cache/external/round17_validation'
R22_RESULTS = OUT / 'round22_results.json'
R19_RESULTS = OUT / 'round19_results.json'

R22_FEATS = EXT_DIR / 'round22_features.csv'
R22_LABELS = EXT_DIR / 'round22_labels.csv'
R22_MANIFEST = EXT_DIR / 'round22_manifest.json'
R19_FEATS = EXT_DIR / 'round19_features.csv'
R19_LABELS = EXT_DIR / 'round19_labels.csv'
R19_MANIFEST = EXT_DIR / 'round19_manifest.json'

FULL_CONFIGS = (
    ('baseline', 'baseline', False, False),
    ('repr_bundle', 'yeo_johnson', True, False),
    ('repr_plus_genre_bal', 'yeo_johnson', True, True),
)
AUDIO_CONFIGS = (
    ('audio_baseline', 'baseline', False),
    ('audio_yeo_johnson', 'yeo_johnson', False),
    ('audio_yj_genre_bal', 'yeo_johnson', True),
)


def load_train_only() -> pd.DataFrame:
    groups = pd.read_csv(R24.GROUPS_PATH)
    groups = groups.loc[groups['split'] == 'train', ['trackID', 'group']]
    usecols = ['trackID', 'tags', 'duration', *VECT]
    feats = pd.read_csv(ROOT / 'data/train_features.csv', usecols=usecols)
    labels = pd.read_csv(ROOT / 'data/train_labels.csv')
    df = (feats.merge(labels, on='trackID', how='inner', validate='1:1')
               .merge(groups, on='trackID', how='inner', validate='1:1'))
    df['tags'] = df['tags'].fillna('')
    return df


def eval_predictions(y_true: np.ndarray, pred_idx: np.ndarray) -> dict:
    pred_labels = R24.CLASSES[pred_idx]
    return {
        'song_bacc': float(balanced_accuracy_score(y_true, pred_labels)),
        'song_acc': float(accuracy_score(y_true, pred_labels)),
        'song_macro_f1': float(f1_score(y_true, pred_labels, average='macro')),
        'recall': dict(zip(
            R24.CLASSES.tolist(),
            recall_score(y_true, pred_labels, labels=R24.CLASSES, average=None).tolist(),
        )),
    }


def paired_external_bootstrap(
    y: np.ndarray, groups: np.ndarray, base_correct: np.ndarray, cand_correct: dict[str, np.ndarray]
) -> dict:
    names = list(cand_correct.keys())
    n_cands = len(names)
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)

    population = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(population, (artist, genre), 1)
    diffs = np.column_stack([cand_correct[n] - base_correct for n in names])
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), diffs)

    bacc_point = (grouped.sum(axis=0) / population.sum(axis=0)[:, None]).mean(axis=0)
    acc_point = diffs.mean(axis=0)

    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(200):
        draws = rng.integers(n_artists, size=(256, n_artists))
        weights = np.bincount(
            (draws + n_artists * np.arange(len(draws))[:, None]).ravel(),
            minlength=len(draws) * n_artists,
        ).reshape(len(draws), n_artists)
        by_class = weights @ population
        valid = (by_class > 0).all(axis=1)
        by_class = by_class[valid]
        gains = (weights[valid] @ grouped.reshape(n_artists, -1)).reshape(-1, n_classes, n_cands)
        bacc_draws = (gains / by_class[:, :, None]).mean(axis=1)
        acc_draws = gains.sum(axis=1) / by_class.sum(axis=1)[:, None]
        samples.append(np.stack((bacc_draws, acc_draws), axis=-1))
        kept += len(by_class)
        if kept >= 10000:
            break
    if kept < 10000:
        raise ValueError('not enough valid 8-class bootstrap replicates')
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail_bonf = 0.05 / (2 * n_cands * 2)  # family of n_cands * 2 metrics
    qbonf = np.quantile(boot, [tail_bonf, 1.0 - tail_bonf], axis=0)

    out = {}
    for idx, name in enumerate(names):
        bacc_lo_bonf = float(qbonf[0, idx, 0])
        bacc_d = float(bacc_point[idx])
        acc_d = float(acc_point[idx])
        if bacc_d > 0 and bacc_lo_bonf > 0 and acc_d >= -0.005:
            status = 'supports_transfer'
        elif float(qbonf[1, idx, 0]) <= 0:
            status = 'worse_than_baseline'
        else:
            status = 'inconclusive'
        out[name] = {
            'status': status,
            'song_bacc': {
                'delta': bacc_d,
                'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                'ci_bonf': [bacc_lo_bonf, float(qbonf[1, idx, 0])],
            },
            'song_acc': {
                'delta': acc_d,
                'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])],
            },
        }
    return out


def run_full_modality(tr_df: pd.DataFrame, te_df: pd.DataFrame, y_te: np.ndarray, g_te: np.ndarray):
    y_tr = tr_df['genre'].to_numpy()
    g_tr = tr_df['group'].to_numpy()
    x_tr = tr_df[VECT].to_numpy(dtype=float)
    x_te = te_df[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(tr_df['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(te_df['duration'].to_numpy(dtype=float))

    lyr_song_tr, lyr_song_te = R25.lyrics_blocks(tr_df['tags'], te_df['tags'])
    lyr_art_tr, lyr_art_te = R26.apply_artist_idf(lyr_song_tr, lyr_song_te, g_tr)
    num_base_tr, num_base_te = R25.transform_continuous('baseline', x_tr, x_te, d_tr, d_te)
    num_yj_tr, num_yj_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)

    num_map = {'baseline': (num_base_tr, num_base_te), 'yeo_johnson': (num_yj_tr, num_yj_te)}
    lyr_map = {False: (lyr_song_tr, lyr_song_te), True: (lyr_art_tr, lyr_art_te)}

    scores = {}
    correct = {}
    for name, num_mode, use_idf, genre_bal in FULL_CONFIGS:
        n_tr, n_te = num_map[num_mode]
        l_tr, l_te = lyr_map[use_idf]
        pred_idx, _ = R24.fit_predict_weighted(
            {'lyrics': l_tr, 'audio': n_tr}, {'lyrics': l_te, 'audio': n_te},
            y_tr, g_tr, g_te, R24.CLASSES, alpha=1.0, genre_balanced=genre_bal,
        )
        scores[name] = eval_predictions(y_te, pred_idx)
        correct[name] = (R24.CLASSES[pred_idx] == y_te).astype(float)

    comparisons = paired_external_bootstrap(
        y_te, g_te, correct['baseline'],
        {k: correct[k] for k in ('repr_bundle', 'repr_plus_genre_bal')},
    )
    return scores, comparisons, correct


def run_audio_only(tr_df: pd.DataFrame, te_df: pd.DataFrame, y_te: np.ndarray, g_te: np.ndarray):
    y_tr = tr_df['genre'].to_numpy()
    g_tr = tr_df['group'].to_numpy()
    x_tr = tr_df[VECT].to_numpy(dtype=float)
    x_te = te_df[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(tr_df['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(te_df['duration'].to_numpy(dtype=float))

    num_base_tr, num_base_te = R25.transform_continuous('baseline', x_tr, x_te, d_tr, d_te)
    num_yj_tr, num_yj_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)
    num_map = {'baseline': (num_base_tr, num_base_te), 'yeo_johnson': (num_yj_tr, num_yj_te)}

    scores = {}
    correct = {}
    for name, num_mode, genre_bal in AUDIO_CONFIGS:
        n_tr, n_te = num_map[num_mode]
        clf = LogisticRegression(C=4.0, max_iter=5000)
        w = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=genre_bal)
        clf.fit(csr_matrix(n_tr), y_tr, sample_weight=w)
        if list(clf.classes_) != list(R24.CLASSES):
            raise ValueError('audio classifier classes mismatch')
        pred_idx = clf.predict_log_proba(csr_matrix(n_te)).argmax(1)
        scores[name] = eval_predictions(y_te, pred_idx)
        correct[name] = (R24.CLASSES[pred_idx] == y_te).astype(float)

    comparisons = paired_external_bootstrap(
        y_te, g_te, correct['audio_baseline'],
        {k: correct[k] for k in ('audio_yeo_johnson', 'audio_yj_genre_bal')},
    )
    return scores, comparisons, correct


def selftest():
    rng = np.random.default_rng(7)
    y = np.repeat(R24.CLASSES, 10)
    g = np.repeat(np.arange(40), 2)
    base = (rng.random(len(y)) > 0.5).astype(float)
    better = np.clip(base + (rng.random(len(y)) > 0.6).astype(float), 0.0, 1.0)
    res = paired_external_bootstrap(y, g, base, {'cand': better})
    assert res['cand']['song_bacc']['delta'] > 0
    assert res['cand']['song_bacc']['ci_bonf'][0] <= res['cand']['song_bacc']['ci95'][0]
    assert res['cand']['song_bacc']['ci_bonf'][1] >= res['cand']['song_bacc']['ci95'][1]
    print('Round 27 selftest passed', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 27 already has results')
    started = time.monotonic()

    r22_hist = json.loads(R22_RESULTS.read_text(encoding='utf-8'))
    r19_hist = json.loads(R19_RESULTS.read_text(encoding='utf-8'))

    # Verify frozen external artifacts match recorded SHA-256
    ext_checks = {
        R22_FEATS: r22_hist['holdout']['features_sha256'],
        R22_LABELS: r22_hist['holdout']['labels_sha256'],
        R22_MANIFEST: r22_hist['manifest_sha256'],
        R19_FEATS: r19_hist['holdout']['features_sha256'],
        R19_LABELS: r19_hist['holdout']['labels_sha256'],
    }
    for path, expected_sha in ext_checks.items():
        if file_sha256(path) != expected_sha:
            raise ValueError(f'frozen external file hash mismatch: {path}')

    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv',
        'outputs/round19_results.json', 'outputs/round22_results.json',
        'outputs/round26_results.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round26.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}
    hashes['external_frozen_sha256'] = {p.name: file_sha256(p) for p in ext_checks}

    train_492 = load_train_only()
    pooled_543 = R24.load_pooled()

    # Load frozen Round 22 Tagtraum full-modality cohort
    r22_f = pd.read_csv(R22_FEATS)
    r22_l = pd.read_csv(R22_LABELS)
    if not r22_f['trackID'].equals(r22_l['trackID']) or len(r22_f) != 2296 or r22_f['group'].nunique() != 1201:
        raise ValueError('Round 22 cohort identity check failed')
    r22_f['tags'] = r22_f['tags'].fillna('')
    y22 = r22_l['genre'].to_numpy()
    g22 = r22_f['group'].to_numpy()

    # Cohort A1: fitted on original train (492 groups) + exact gate against Round 22 duration
    a1_scores, a1_comp, a1_corr = run_full_modality(train_492, r22_f, y22, g22)
    exp22 = r22_hist['summary']['duration']
    for m in ('song_acc', 'song_bacc', 'song_macro_f1'):
        if abs(a1_scores['baseline'][m] - exp22[m]) >= 1e-12:
            raise ValueError(f'Round 22 duration gate mismatch on {m}: {a1_scores["baseline"][m]} vs {exp22[m]}')
    for c in R24.CLASSES:
        if abs(a1_scores['baseline']['recall'][c] - exp22['recall'][c]) >= 1e-12:
            raise ValueError(f'Round 22 duration gate mismatch on recall[{c}]')
    print(f'Round 22 gate passed (duration: bacc={a1_scores["baseline"]["song_bacc"]:.2%}, acc={a1_scores["baseline"]["song_acc"]:.2%})', flush=True)

    # Cohort A2: fitted on pooled 543 groups
    a2_scores, a2_comp, a2_corr = run_full_modality(pooled_543, r22_f, y22, g22)
    a_end_to_end = paired_external_bootstrap(
        y22, g22, a1_corr['baseline'],
        {
            'pooled543_baseline': a2_corr['baseline'],
            'pooled543_repr_bundle': a2_corr['repr_bundle'],
            'pooled543_repr_plus_genre_bal': a2_corr['repr_plus_genre_bal'],
        },
    )
    print(f'Cohort A (Tagtraum 2,296) done: '
          f'A1 repr_bal bacc={a1_scores["repr_plus_genre_bal"]["song_bacc"]:.2%} acc={a1_scores["repr_plus_genre_bal"]["song_acc"]:.2%}; '
          f'A2 repr_bal bacc={a2_scores["repr_plus_genre_bal"]["song_bacc"]:.2%} acc={a2_scores["repr_plus_genre_bal"]["song_acc"]:.2%}',
          flush=True)

    # Load frozen Round 19 MSD original-label audio-only cohort
    r19_f = pd.read_csv(R19_FEATS)
    r19_l = pd.read_csv(R19_LABELS)
    if not r19_f['trackID'].equals(r19_l['trackID']) or len(r19_f) != 29133 or r19_f['group'].nunique() != 978:
        raise ValueError('Round 19 cohort identity check failed')
    y19 = r19_l['genre'].to_numpy()
    g19 = r19_f['group'].to_numpy()

    b1_scores, b1_comp, b1_corr = run_audio_only(train_492, r19_f, y19, g19)
    b2_scores, b2_comp, b2_corr = run_audio_only(pooled_543, r19_f, y19, g19)
    b_end_to_end = paired_external_bootstrap(
        y19, g19, b1_corr['audio_baseline'],
        {
            'pooled543_audio_baseline': b2_corr['audio_baseline'],
            'pooled543_audio_yeo_johnson': b2_corr['audio_yeo_johnson'],
            'pooled543_audio_yj_genre_bal': b2_corr['audio_yj_genre_bal'],
        },
    )
    print(f'Cohort B (MSD audio 29,133) done: '
          f'B1 base bacc={b1_scores["audio_baseline"]["song_bacc"]:.2%} -> yj_bal bacc={b1_scores["audio_yj_genre_bal"]["song_bacc"]:.2%}; '
          f'B2 yj_bal bacc={b2_scores["audio_yj_genre_bal"]["song_bacc"]:.2%}',
          flush=True)

    # Re-verify source hashes
    for p in source_paths:
        if file_sha256(ROOT / p) != hashes[p]:
            raise ValueError(f'source changed during run: {p}')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'round22_duration_gate_passed': True,
        'sha256': hashes,
        'cohort_a_tagtraum_full': {
            'songs': int(len(y22)),
            'artists': int(r22_f['group'].nunique()),
            'fit_train_492': {'scores': a1_scores, 'vs_baseline': a1_comp},
            'fit_pooled_543': {'scores': a2_scores, 'vs_baseline': a2_comp},
            'pooled_543_vs_train_492_baseline': a_end_to_end,
        },
        'cohort_b_msd_audio_only': {
            'songs': int(len(y19)),
            'artists': int(r19_f['group'].nunique()),
            'fit_train_492': {'scores': b1_scores, 'vs_baseline': b1_comp},
            'fit_pooled_543': {'scores': b2_scores, 'vs_baseline': b2_comp},
            'pooled_543_vs_train_492_baseline': b_end_to_end,
        },
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Round 27 complete in {result["seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
