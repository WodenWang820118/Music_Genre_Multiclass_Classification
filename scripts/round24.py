"""Round 24: pooled 543-group artist-stratified CV and pre-training distribution weighting on W4 + duration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round17 import METADATA, clean_metadata, metadata_blocks
from round18_prepare import EXPECTED_GENRES, file_sha256

PREREG = ROOT / 'docs/preregistration_round24.md'
RESULT = OUT / 'round24_results.json'
HISTORY = OUT / 'round20_results.json'
GROUPS_PATH = OUT / 'round9_groups.csv'
CLASSES = np.asarray(sorted(EXPECTED_GENRES))

CONFIGS = (
    ('baseline', 1.0, False),
    ('sublinear_a05', 0.5, False),
    ('genre_balanced_a1', 1.0, True),
    ('genre_balanced_a05', 0.5, True),
)
CONFIG_NAMES = tuple(name for name, _, _ in CONFIGS)
METRICS = (
    'song_bacc',
    'song_acc',
    'song_macro_f1',
    'merged_acc',
    'merged_bacc',
    'artist_weighted_song_acc',
)


def clean_duration(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr) & (arr > 0)
    return np.where(valid, arr, np.nan)


def duration_blocks(train: np.ndarray, heldout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = train.reshape(-1, 1)
    te = heldout.reshape(-1, 1)
    if np.isnan(tr).all():
        raise ValueError('duration column has no usable value in the training fold')
    med = float(np.nanmedian(tr))
    tr = np.where(np.isnan(tr), med, tr)
    te = np.where(np.isnan(te), med, te)
    scaler = RobustScaler().fit(tr)
    scale = 1.0 / np.sqrt(len(METADATA))
    return (
        np.clip(scaler.transform(tr), -5, 5) * scale,
        np.clip(scaler.transform(te), -5, 5) * scale,
    )


def compute_sample_weights(
    y: np.ndarray, groups: np.ndarray, alpha: float, genre_balanced: bool
) -> np.ndarray:
    if len(y) == 0 or len(y) != len(groups):
        raise ValueError('empty or mismatched labels and groups')
    g_codes, _ = pd.factorize(groups)
    g_counts = np.bincount(g_codes).astype(float)
    u = g_counts[g_codes] ** (-alpha)
    if genre_balanced:
        c_codes, _ = pd.factorize(y)
        c_sums = np.bincount(c_codes, weights=u)
        if (c_sums <= 0).any():
            raise ValueError('zero class weight sum')
        u = u / c_sums[c_codes]
    return u * (len(u) / u.sum())


def artist_stratified_splits(
    y: np.ndarray, groups: np.ndarray, repeat: int, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    df_g = pd.DataFrame({'group': groups, 'genre': y})
    per_group = df_g.groupby('group')['genre'].nunique()
    if (per_group > 1).any():
        raise ValueError('artist group spans multiple genres')
    uniq_groups = np.sort(df_g['group'].unique())
    group_genre = df_g.drop_duplicates('group').set_index('group').loc[uniq_groups, 'genre'].to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
    folds = []
    for tr_g_idx, te_g_idx in skf.split(uniq_groups, group_genre):
        te_set = set(uniq_groups[te_g_idx].tolist())
        is_te = np.isin(groups, list(te_set))
        tr_idx = np.flatnonzero(~is_te)
        te_idx = np.flatnonzero(is_te)
        folds.append((tr_idx, te_idx))
    return folds


def fit_predict_weighted(
    tr_blocks: dict,
    te_blocks: dict,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    g_te: np.ndarray,
    classes: np.ndarray,
    alpha: float,
    genre_balanced: bool,
) -> tuple[np.ndarray, np.ndarray]:
    clf = LogisticRegression(C=4.0, max_iter=5000)
    w = compute_sample_weights(y_tr, g_tr, alpha=alpha, genre_balanced=genre_balanced)
    clf.fit(R11.song_matrix(tr_blocks), y_tr, sample_weight=w)
    if list(clf.classes_) != list(classes):
        raise ValueError('classifier classes mismatch')
    logp = clf.predict_log_proba(R11.song_matrix(te_blocks))
    return logp.argmax(1), R11.merged_pred(logp, g_te)


def artist_equal_song_accuracy(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    correct = (y_true == y_pred).astype(float)
    g_codes, _ = pd.factorize(groups)
    g_counts = np.bincount(g_codes).astype(float)
    g_hits = np.bincount(g_codes, weights=correct)
    return float(np.mean(g_hits / g_counts))


def load_pooled() -> pd.DataFrame:
    groups = pd.read_csv(GROUPS_PATH)
    parts = []
    usecols = ['trackID', 'tags', 'duration', *VECT]
    for split in ('train', 'valid', 'test'):
        feats = pd.read_csv(ROOT / f'data/{split}_features.csv', usecols=usecols)
        labels = pd.read_csv(ROOT / f'data/{split}_labels.csv')
        merged = feats.merge(labels, on='trackID', how='inner', validate='1:1')
        merged['split'] = split
        parts.append(merged)
    df = pd.concat(parts, ignore_index=True)
    df = df.merge(groups[['split', 'trackID', 'group', 'matched']],
                  on=['split', 'trackID'], how='inner', validate='1:1')
    if len(df) != 8556 or not df['trackID'].is_unique or df['group'].nunique() != 543:
        raise ValueError('pooled dataset dimensions differ from expected 8556 songs / 543 groups')
    if df['genre'].isna().any() or df['group'].isna().any():
        raise ValueError('missing genre or group in pooled dataset')
    if (df.groupby('group')['genre'].nunique() > 1).any():
        raise ValueError('multi-genre artist group found')
    if set(df['genre']) != EXPECTED_GENRES:
        raise ValueError('pooled genres differ from expected eight genres')
    if (~np.isfinite(df[VECT].to_numpy(dtype=float))).any():
        raise ValueError('non-finite audio vector values')
    df['tags'] = df['tags'].fillna('')
    return df


def verify_historical_gate(historical: dict) -> dict:
    """Reproduce Round 20 W4 + duration repeat 0 on original train within 1e-12."""
    groups = pd.read_csv(GROUPS_PATH)
    groups = groups.loc[groups['split'] == 'train', ['trackID', 'group']]
    usecols = ['trackID', 'tags', *METADATA, *VECT]
    feats = pd.read_csv(ROOT / 'data/train_features.csv', usecols=usecols)
    labels = pd.read_csv(ROOT / 'data/train_labels.csv')
    df = (feats.merge(labels, on='trackID', how='inner', validate='1:1')
               .merge(groups, on='trackID', how='inner', validate='1:1'))
    df['tags'] = df['tags'].fillna('')
    y = df['genre'].to_numpy()
    g = df['group'].to_numpy()
    dur = clean_duration(df['duration'].to_numpy(dtype=float))
    preds = np.full(len(df), -1, dtype=np.int64)
    pooled = np.full(len(df), -1, dtype=np.int64)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for tr, te in cv.split(df, y, g):
        if np.intersect1d(g[tr], g[te]).size or (preds[te] >= 0).any():
            raise ValueError('gate fold overlap')
        tr_b, te_b = R11.song_blocks(df.iloc[tr], df.iloc[te], VECT)
        d_tr, d_te = duration_blocks(dur[tr], dur[te])
        tr_aug = {**tr_b, 'audio': np.column_stack((tr_b['audio'], d_tr))}
        te_aug = {**te_b, 'audio': np.column_stack((te_b['audio'], d_te))}
        preds[te], pooled[te] = fit_predict_weighted(
            tr_aug, te_aug, y[tr], g[tr], g[te], CLASSES, alpha=1.0, genre_balanced=False
        )
    pred_labels = CLASSES[preds]
    actual = {
        'song_acc': float(accuracy_score(y, pred_labels)),
        'song_bacc': float(balanced_accuracy_score(y, pred_labels)),
        'song_macro_f1': float(f1_score(y, pred_labels, average='macro')),
        'merged_acc': float(accuracy_score(y, CLASSES[pooled])),
        'recall': dict(zip(CLASSES.tolist(), recall_score(y, pred_labels, labels=CLASSES, average=None).tolist())),
    }
    expected = historical['per_repeat']['duration'][0]
    if expected['repeat'] != 0:
        raise ValueError('unexpected repeat index in Round 20 reference')
    for m in ('song_acc', 'song_bacc', 'song_macro_f1', 'merged_acc'):
        if abs(actual[m] - expected[m]) >= 1e-12:
            raise ValueError(f'historical gate mismatch on {m}: {actual[m]} vs {expected[m]}')
    for c in CLASSES:
        if abs(actual['recall'][c] - expected['recall'][c]) >= 1e-12:
            raise ValueError(f'historical gate mismatch on recall[{c}]')
    return actual


def paired_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    """Paired artist-clustered bootstrap for song_bacc and song_acc vs baseline (col 0)."""
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(CLASSES)
    n_cands = correct.shape[1] - 1

    population = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(population, (artist, genre), 1)
    differences = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), differences)

    # Point estimates: [cand, (song_bacc, song_acc)]
    bacc_point = (grouped.sum(axis=0) / population.sum(axis=0)[:, None]).mean(axis=0)
    acc_point = differences.mean(axis=0)

    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(100):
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
    boot = np.concatenate(samples)[:10000]  # shape (10000, n_cands, 2)
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail_bonf = 0.05 / (2 * n_cands * 2)  # 0.05 / 12 for 6 two-sided intervals
    qbonf = np.quantile(boot, [tail_bonf, 1.0 - tail_bonf], axis=0)

    out = {}
    for idx, name in enumerate(CONFIG_NAMES[1:]):
        out[name] = {
            'song_bacc': {
                'delta': float(bacc_point[idx]),
                'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                'ci_bonf': [float(qbonf[0, idx, 0]), float(qbonf[1, idx, 0])],
            },
            'song_acc': {
                'delta': float(acc_point[idx]),
                'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])],
            },
        }
    return out


def selftest():
    # 1. Weight normalization, artist balance, genre balance, sublinear ratio
    y = np.array(['A', 'A', 'A', 'A', 'A', 'B', 'B'])
    g = np.array([1, 1, 1, 1, 2, 3, 4])  # genre A: g1(4), g2(1); genre B: g3(1), g4(1)

    w_base = compute_sample_weights(y, g, alpha=1.0, genre_balanced=False)
    np.testing.assert_allclose(w_base.sum(), len(y))
    np.testing.assert_allclose(w_base[g == 1].sum(), w_base[g == 2].sum())
    np.testing.assert_allclose(w_base[g == 2].sum(), w_base[g == 3].sum())

    w_sub = compute_sample_weights(y, g, alpha=0.5, genre_balanced=False)
    np.testing.assert_allclose(w_sub.sum(), len(y))
    # g1 has 4 songs -> per-song weight ratio g2/g1 = sqrt(4) = 2; artist total ratio g1/g2 = 2
    np.testing.assert_allclose(w_sub[g == 2][0] / w_sub[g == 1][0], 2.0)
    np.testing.assert_allclose(w_sub[g == 1].sum() / w_sub[g == 2].sum(), 2.0)

    w_gb1 = compute_sample_weights(y, g, alpha=1.0, genre_balanced=True)
    np.testing.assert_allclose(w_gb1.sum(), len(y))
    np.testing.assert_allclose(w_gb1[y == 'A'].sum(), w_gb1[y == 'B'].sum())
    np.testing.assert_allclose(w_gb1[g == 1].sum(), w_gb1[g == 2].sum())

    # Asymmetric artist counts per genre: A has 3 artists, B has 1 artist
    y2 = np.array(['A', 'A', 'A', 'A', 'A', 'B', 'B'])
    g2 = np.array([1, 1, 1, 2, 3, 4, 4])
    w_gb1_asym = compute_sample_weights(y2, g2, alpha=1.0, genre_balanced=True)
    np.testing.assert_allclose(w_gb1_asym.sum(), len(y2))
    np.testing.assert_allclose(w_gb1_asym[y2 == 'A'].sum(), w_gb1_asym[y2 == 'B'].sum())
    w_gb05_asym = compute_sample_weights(y2, g2, alpha=0.5, genre_balanced=True)
    np.testing.assert_allclose(w_gb05_asym.sum(), len(y2))
    np.testing.assert_allclose(w_gb05_asym[y2 == 'A'].sum(), w_gb05_asym[y2 == 'B'].sum())

    # 2. Duration scaling isolation & equivalence to Round 17 column 2
    raw_tr = np.array([[100.0, -5.0, 180.0], [120.0, -6.0, 240.0], [90.0, -8.0, -1.0], [110.0, -4.0, 300.0]])
    raw_te = np.array([[105.0, -7.0, 10000.0], [130.0, -3.0, np.nan]])
    m_tr, m_te = metadata_blocks(clean_metadata(raw_tr), clean_metadata(raw_te))
    d_tr, d_te = duration_blocks(clean_duration(raw_tr[:, 2]), clean_duration(raw_te[:, 2]))
    np.testing.assert_allclose(d_tr[:, 0], m_tr[:, 2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(d_te[:, 0], m_te[:, 2], rtol=0, atol=1e-15)
    d_tr_iso, _ = duration_blocks(clean_duration(raw_tr[:, 2]), clean_duration(np.array([1e9, 1e9])))
    np.testing.assert_array_equal(d_tr, d_tr_iso)

    # 3. Artist-stratified split: zero overlap, all genres covered in every fold
    rng = np.random.default_rng(0)
    synth_g, synth_y = [], []
    gid = 0
    for c in CLASSES:
        for _ in range(10):
            cnt = int(rng.integers(1, 8))
            synth_g.extend([gid] * cnt)
            synth_y.extend([c] * cnt)
            gid += 1
    synth_g = np.asarray(synth_g)
    synth_y = np.asarray(synth_y)
    folds = artist_stratified_splits(synth_y, synth_g, repeat=0, n_splits=5)
    seen = np.zeros(len(synth_y), dtype=int)
    for tr_i, te_i in folds:
        assert np.intersect1d(synth_g[tr_i], synth_g[te_i]).size == 0
        assert set(synth_y[te_i]) == set(CLASSES)
        seen[te_i] += 1
    assert (seen == 1).all()

    print('Round 24 selftest passed', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 24 already has results')
    started = time.monotonic()

    historical = json.loads(HISTORY.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round20_results.json',
        'scripts/round11.py', 'scripts/round15.py', 'scripts/round17.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}
    for shared in ('data/train_features.csv', 'data/train_labels.csv',
                   'outputs/round9_groups.csv', 'scripts/round11.py',
                   'scripts/round15.py', 'scripts/round17.py'):
        if hashes[shared] != historical['sha256'][shared]:
            raise ValueError(f'shared source hash differs from Round 20: {shared}')

    gate_scores = verify_historical_gate(historical)
    print(f'Historical gate passed: Round 20 duration repeat 0 reproduced '
          f'(song_acc={gate_scores["song_acc"]:.4%}, song_bacc={gate_scores["song_bacc"]:.4%})', flush=True)

    df = load_pooled()
    y = df['genre'].to_numpy()
    groups = df['group'].to_numpy()
    dur = clean_duration(df['duration'].to_numpy(dtype=float))
    missing_dur = int(np.isnan(dur).sum())

    per_repeat = {name: [] for name in CONFIG_NAMES}
    all_correct = []
    fold_min_artists = []

    for repeat in REPEATS:
        folds = artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(df), len(CONFIGS)), -1, dtype=np.int64)
        pooled = np.full((len(df), len(CONFIGS)), -1, dtype=np.int64)
        min_g_per_genre = 10**9

        for tr, te in folds:
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap across folds')
            te_sub = df.iloc[te]
            cg = te_sub.groupby('genre')['group'].nunique()
            if len(cg) != len(CLASSES):
                raise ValueError('held-out fold missing a genre')
            min_g_per_genre = min(min_g_per_genre, int(cg.min()))

            tr_b, te_b = R11.song_blocks(df.iloc[tr], df.iloc[te], VECT)
            d_tr, d_te = duration_blocks(dur[tr], dur[te])
            tr_aug = {**tr_b, 'audio': np.column_stack((tr_b['audio'], d_tr))}
            te_aug = {**te_b, 'audio': np.column_stack((te_b['audio'], d_te))}

            for idx, (cfg_name, alpha, genre_bal) in enumerate(CONFIGS):
                preds[te, idx], pooled[te, idx] = fit_predict_weighted(
                    tr_aug, te_aug, y[tr], groups[tr], groups[te], CLASSES,
                    alpha=alpha, genre_balanced=genre_bal,
                )

        if (preds < 0).any() or (pooled < 0).any():
            raise ValueError('incomplete predictions in repeat')
        fold_min_artists.append(min_g_per_genre)

        for idx, cfg_name in enumerate(CONFIG_NAMES):
            pred_labels = CLASSES[preds[:, idx]]
            merged_labels = CLASSES[pooled[:, idx]]
            per_repeat[cfg_name].append({
                'repeat': repeat,
                'song_bacc': float(balanced_accuracy_score(y, pred_labels)),
                'song_acc': float(accuracy_score(y, pred_labels)),
                'song_macro_f1': float(f1_score(y, pred_labels, average='macro')),
                'merged_acc': float(accuracy_score(y, merged_labels)),
                'merged_bacc': float(balanced_accuracy_score(y, merged_labels)),
                'artist_weighted_song_acc': artist_equal_song_accuracy(y, pred_labels, groups),
                'recall': dict(zip(CLASSES.tolist(), recall_score(y, pred_labels, labels=CLASSES, average=None).tolist())),
            })
        all_correct.append((CLASSES[preds] == y[:, None]).astype(float))
        row_str = ', '.join(
            f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}'
            for n in CONFIG_NAMES
        )
        print(f'Repeat {repeat + 1}/5 (min held-out artists/genre={min_g_per_genre}): {row_str}', flush=True)

    mean_correct = np.mean(all_correct, axis=0)
    comparisons = paired_bootstrap(y, groups, mean_correct)

    summary = {}
    for cfg_name in CONFIG_NAMES:
        rows = per_repeat[cfg_name]
        summary[cfg_name] = {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
        summary[cfg_name]['recall'] = {
            c: float(np.mean([r['recall'][c] for r in rows])) for c in CLASSES
        }

    base_bacc = [r['song_bacc'] for r in per_repeat['baseline']]
    base_acc = [r['song_acc'] for r in per_repeat['baseline']]
    decisions = {}
    passing = []
    for cfg_name in CONFIG_NAMES[1:]:
        bacc_by_rep = [r['song_bacc'] - b for r, b in zip(per_repeat[cfg_name], base_bacc)]
        acc_by_rep = [r['song_acc'] - b for r, b in zip(per_repeat[cfg_name], base_acc)]
        bacc_delta = float(np.mean(bacc_by_rep))
        acc_delta = float(np.mean(acc_by_rep))
        pos_bacc = int(sum(d > 0 for d in bacc_by_rep))
        ci_bacc_bonf_lo = comparisons[cfg_name]['song_bacc']['ci_bonf'][0]
        gates = {
            'bacc_gain_ge_1pt': bacc_delta >= 0.01,
            'bacc_positive_repeats_ge_4': pos_bacc >= 4,
            'bacc_bonf_ci_lower_gt_0': ci_bacc_bonf_lo > 0.0,
            'song_acc_drop_le_1pt': acc_delta >= -0.01,
        }
        passed = all(gates.values())
        decisions[cfg_name] = {
            'song_bacc_delta': bacc_delta,
            'song_bacc_delta_by_repeat': bacc_by_rep,
            'song_bacc_positive_repeats': pos_bacc,
            'song_acc_delta': acc_delta,
            'song_acc_delta_by_repeat': acc_by_rep,
            'paired_bootstrap': comparisons[cfg_name],
            'gates': gates,
            'passed': passed,
        }
        if passed:
            passing.append(cfg_name)

    if passing:
        best_bacc = max(summary[c]['song_bacc'] for c in passing)
        tied = [c for c in passing if best_bacc - summary[c]['song_bacc'] < 0.0005]
        selected = max(tied, key=lambda c: (summary[c]['song_acc'], summary[c]['song_bacc']))
    else:
        selected = 'baseline'

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during the experiment')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'cohort': {
            'songs': int(len(df)),
            'artist_groups': int(df['group'].nunique()),
            'unmatched_singleton_groups': int((df['matched'] == 0).sum()),
            'missing_duration_rows': missing_dur,
            'min_heldout_artists_per_genre_by_repeat': fold_min_artists,
            'songs_per_genre': {c: int((y == c).sum()) for c in CLASSES},
            'artists_per_genre': {c: int(df.loc[df['genre'] == c, 'group'].nunique()) for c in CLASSES},
        },
        'historical_gate_passed': True,
        'historical_gate_repeat0': gate_scores,
        'family_coverage': 0.95,
        'bonferroni_interval_coverage': 1.0 - 0.05 / 6.0,
        'sha256': hashes,
        'per_repeat': per_repeat,
        'summary': summary,
        'comparisons_vs_baseline': decisions,
        'passing_candidates': passing,
        'selected': selected,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Done in {result["seconds"]:.1f}s. Selected: {selected}. Passing: {passing}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
