"""Round 25: pre-training continuous feature distribution transforms on pooled 543-group W4 + duration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, RobustScaler, normalize

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round17 import METADATA
from round18_prepare import file_sha256
import round24 as R24

PREREG = ROOT / 'docs/preregistration_round25.md'
RESULT = OUT / 'round25_results.json'
HISTORY = OUT / 'round24_results.json'

TRANSFORMS = (
    'baseline',
    'yeo_johnson',
    'quantile_normal',
    'quantile_normal_l2',
)
AUDIO_SCALE = 1.0 / np.sqrt(len(VECT))
DUR_SCALE = 1.0 / np.sqrt(len(METADATA))


def impute_duration(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr2 = tr.reshape(-1, 1)
    te2 = te.reshape(-1, 1)
    if np.isnan(tr2).all():
        raise ValueError('duration column has no usable value in the training fold')
    med = float(np.nanmedian(tr2))
    return np.where(np.isnan(tr2), med, tr2), np.where(np.isnan(te2), med, te2)


def transform_continuous(
    mode: str, x_tr: np.ndarray, x_te: np.ndarray, d_tr: np.ndarray, d_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    d_tr_imp, d_te_imp = impute_duration(d_tr, d_te)
    if mode == 'baseline':
        sc_a = RobustScaler().fit(x_tr)
        sc_d = RobustScaler().fit(d_tr_imp)
        a_tr = np.clip(sc_a.transform(x_tr), -5.0, 5.0) * AUDIO_SCALE
        a_te = np.clip(sc_a.transform(x_te), -5.0, 5.0) * AUDIO_SCALE
        du_tr = np.clip(sc_d.transform(d_tr_imp), -5.0, 5.0) * DUR_SCALE
        du_te = np.clip(sc_d.transform(d_te_imp), -5.0, 5.0) * DUR_SCALE
    elif mode == 'yeo_johnson':
        pt_a = PowerTransformer(method='yeo-johnson', standardize=True).fit(x_tr)
        pt_d = PowerTransformer(method='yeo-johnson', standardize=True).fit(d_tr_imp)
        a_tr = np.clip(pt_a.transform(x_tr), -5.0, 5.0) * AUDIO_SCALE
        a_te = np.clip(pt_a.transform(x_te), -5.0, 5.0) * AUDIO_SCALE
        du_tr = np.clip(pt_d.transform(d_tr_imp), -5.0, 5.0) * DUR_SCALE
        du_te = np.clip(pt_d.transform(d_te_imp), -5.0, 5.0) * DUR_SCALE
    elif mode in ('quantile_normal', 'quantile_normal_l2'):
        n_q = min(1000, len(x_tr))
        qt_a = QuantileTransformer(
            n_quantiles=n_q, output_distribution='normal', subsample=100000, random_state=0
        ).fit(x_tr)
        qt_d = QuantileTransformer(
            n_quantiles=n_q, output_distribution='normal', subsample=100000, random_state=0
        ).fit(d_tr_imp)
        a_tr = np.clip(qt_a.transform(x_tr), -5.0, 5.0)
        a_te = np.clip(qt_a.transform(x_te), -5.0, 5.0)
        if mode == 'quantile_normal_l2':
            a_tr = normalize(a_tr, norm='l2', axis=1)
            a_te = normalize(a_te, norm='l2', axis=1)
        else:
            a_tr = a_tr * AUDIO_SCALE
            a_te = a_te * AUDIO_SCALE
        du_tr = np.clip(qt_d.transform(d_tr_imp), -5.0, 5.0) * DUR_SCALE
        du_te = np.clip(qt_d.transform(d_te_imp), -5.0, 5.0) * DUR_SCALE
    else:
        raise ValueError(f'unknown transform mode: {mode}')

    tr_out = np.column_stack((a_tr, du_tr))
    te_out = np.column_stack((a_te, du_te))
    if not (np.isfinite(tr_out).all() and np.isfinite(te_out).all()):
        raise ValueError(f'non-finite values produced by {mode}')
    return tr_out, te_out


def lyrics_blocks(tr_tags, te_tags):
    lyr = TfidfVectorizer(
        tokenizer=R11.split_tags, token_pattern=None, lowercase=False, min_df=2, sublinear_tf=True
    )
    return lyr.fit_transform(tr_tags), lyr.transform(te_tags)


def paired_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    """Paired artist-clustered bootstrap for song_bacc and song_acc vs baseline (col 0)."""
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)
    n_cands = correct.shape[1] - 1

    population = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(population, (artist, genre), 1)
    differences = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), differences)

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
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail_bonf = 0.05 / (2 * n_cands * 2)
    qbonf = np.quantile(boot, [tail_bonf, 1.0 - tail_bonf], axis=0)

    out = {}
    for idx, name in enumerate(TRANSFORMS[1:]):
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
    rng = np.random.default_rng(42)
    # Heavily skewed non-negative + signed columns + extreme held-out outliers
    x_tr = np.column_stack((
        rng.normal(0, 10, size=(200, 4)),
        np.exp(rng.normal(0, 2.0, size=(200, 4))),
    ))
    x_te = np.column_stack((
        rng.normal(0, 10, size=(30, 4)),
        np.exp(rng.normal(0, 2.5, size=(30, 4))),
    ))
    x_te[0] = 1e6
    x_te[1] = -1e6
    d_tr = R24.clean_duration(np.concatenate(([np.nan, -5.0], np.exp(rng.normal(5.4, 0.5, size=198)))))
    d_te = R24.clean_duration(np.concatenate(([np.nan, 1e6, 1.0], np.exp(rng.normal(5.4, 0.5, size=27)))))

    for mode in TRANSFORMS:
        tr1, te1 = transform_continuous(mode, x_tr, x_te, d_tr, d_te)
        tr2, _ = transform_continuous(mode, x_tr, x_te * 100.0 + 999.0, d_tr, d_te * 100.0)
        np.testing.assert_array_equal(tr1, tr2)
        assert np.isfinite(tr1).all() and np.isfinite(te1).all()
        assert tr1.shape == (200, 9) and te1.shape == (30, 9)
        if mode == 'quantile_normal_l2':
            norms_tr = np.linalg.norm(tr1[:, :-1], axis=1)
            norms_te = np.linalg.norm(te1[:, :-1], axis=1)
            np.testing.assert_allclose(norms_tr[norms_tr > 0], 1.0, atol=1e-12)
            np.testing.assert_allclose(norms_te[norms_te > 0], 1.0, atol=1e-12)
    print('Round 25 selftest passed', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 25 already has results')
    started = time.monotonic()

    historical = json.loads(HISTORY.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round24_results.json',
        'scripts/round11.py', 'scripts/round15.py', 'scripts/round17.py',
        'scripts/round24.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}
    for shared in ('data/train_features.csv', 'data/train_labels.csv',
                   'data/valid_features.csv', 'data/valid_labels.csv',
                   'data/test_features.csv', 'data/test_labels.csv',
                   'outputs/round9_groups.csv', 'scripts/round24.py'):
        if hashes[shared] != historical['sha256'][shared]:
            raise ValueError(f'shared source hash differs from Round 24: {shared}')

    df = R24.load_pooled()
    y = df['genre'].to_numpy()
    groups = df['group'].to_numpy()
    x_audio = df[VECT].to_numpy(dtype=float)
    dur = R24.clean_duration(df['duration'].to_numpy(dtype=float))

    per_repeat = {name: [] for name in TRANSFORMS}
    all_correct = []

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(df), len(TRANSFORMS)), -1, dtype=np.int64)
        pooled = np.full((len(df), len(TRANSFORMS)), -1, dtype=np.int64)

        for tr, te in folds:
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap across folds')
            lyr_tr, lyr_te = lyrics_blocks(df['tags'].iloc[tr], df['tags'].iloc[te])
            for idx, mode in enumerate(TRANSFORMS):
                num_tr, num_te = transform_continuous(
                    mode, x_audio[tr], x_audio[te], dur[tr], dur[te]
                )
                tr_blocks = {'lyrics': lyr_tr, 'audio': num_tr}
                te_blocks = {'lyrics': lyr_te, 'audio': num_te}
                preds[te, idx], pooled[te, idx] = R24.fit_predict_weighted(
                    tr_blocks, te_blocks, y[tr], groups[tr], groups[te], R24.CLASSES,
                    alpha=1.0, genre_balanced=False,
                )

        if (preds < 0).any() or (pooled < 0).any():
            raise ValueError('incomplete predictions in repeat')

        for idx, mode in enumerate(TRANSFORMS):
            pred_labels = R24.CLASSES[preds[:, idx]]
            merged_labels = R24.CLASSES[pooled[:, idx]]
            per_repeat[mode].append({
                'repeat': repeat,
                'song_bacc': float(balanced_accuracy_score(y, pred_labels)),
                'song_acc': float(accuracy_score(y, pred_labels)),
                'song_macro_f1': float(f1_score(y, pred_labels, average='macro')),
                'merged_acc': float(accuracy_score(y, merged_labels)),
                'merged_bacc': float(balanced_accuracy_score(y, merged_labels)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y, pred_labels, groups),
                'recall': dict(zip(
                    R24.CLASSES.tolist(),
                    recall_score(y, pred_labels, labels=R24.CLASSES, average=None).tolist(),
                )),
            })

        # Historical gate against Round 24 baseline for every repeat
        exp = historical['per_repeat']['baseline'][repeat]
        act = per_repeat['baseline'][-1]
        for m in R24.METRICS:
            if abs(act[m] - exp[m]) >= 1e-12:
                raise ValueError(f'Round 24 baseline gate mismatch on repeat {repeat} {m}: {act[m]} vs {exp[m]}')
        for c in R24.CLASSES:
            if abs(act['recall'][c] - exp['recall'][c]) >= 1e-12:
                raise ValueError(f'Round 24 baseline gate mismatch on repeat {repeat} recall[{c}]')

        all_correct.append((R24.CLASSES[preds] == y[:, None]).astype(float))
        row_str = ', '.join(
            f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}'
            for n in TRANSFORMS
        )
        print(f'Repeat {repeat + 1}/5 (R24 gate OK): {row_str}', flush=True)

    mean_correct = np.mean(all_correct, axis=0)
    comparisons = paired_bootstrap(y, groups, mean_correct)

    summary = {}
    for mode in TRANSFORMS:
        rows = per_repeat[mode]
        summary[mode] = {m: float(np.mean([r[m] for r in rows])) for m in R24.METRICS}
        summary[mode]['recall'] = {
            c: float(np.mean([r['recall'][c] for r in rows])) for c in R24.CLASSES
        }

    base_bacc = [r['song_bacc'] for r in per_repeat['baseline']]
    base_acc = [r['song_acc'] for r in per_repeat['baseline']]
    decisions = {}
    passing = []
    for mode in TRANSFORMS[1:]:
        bacc_by_rep = [r['song_bacc'] - b for r, b in zip(per_repeat[mode], base_bacc)]
        acc_by_rep = [r['song_acc'] - b for r, b in zip(per_repeat[mode], base_acc)]
        bacc_delta = float(np.mean(bacc_by_rep))
        acc_delta = float(np.mean(acc_by_rep))
        pos_bacc = int(sum(d > 0 for d in bacc_by_rep))
        ci_bacc_bonf_lo = comparisons[mode]['song_bacc']['ci_bonf'][0]
        gates = {
            'bacc_gain_ge_1pt': bacc_delta >= 0.01,
            'bacc_positive_repeats_ge_4': pos_bacc >= 4,
            'bacc_bonf_ci_lower_gt_0': ci_bacc_bonf_lo > 0.0,
            'song_acc_drop_le_0_5pt': acc_delta >= -0.005,
        }
        passed = all(gates.values())
        decisions[mode] = {
            'song_bacc_delta': bacc_delta,
            'song_bacc_delta_by_repeat': bacc_by_rep,
            'song_bacc_positive_repeats': pos_bacc,
            'song_acc_delta': acc_delta,
            'song_acc_delta_by_repeat': acc_by_rep,
            'paired_bootstrap': comparisons[mode],
            'gates': gates,
            'passed': passed,
        }
        if passed:
            passing.append(mode)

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
        'cohort': historical['cohort'],
        'round24_baseline_gate_passed': True,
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
