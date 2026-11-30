"""Round 26: additive bundle verification (artist IDF + Yeo-Johnson + genre-balanced weighting) on 543-group split."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.preprocessing import normalize

from round15 import OUT, REPEATS, ROOT, VECT, artist_idf_ratio
from round18_prepare import file_sha256
import round24 as R24
import round25 as R25

PREREG = ROOT / 'docs/preregistration_round26.md'
RESULT = OUT / 'round26_results.json'
HIST_R24 = OUT / 'round24_results.json'
HIST_R25 = OUT / 'round25_results.json'

# (name, num_mode, use_artist_idf, genre_balanced)
CONFIGS = (
    ('baseline', 'baseline', False, False),
    ('artist_idf', 'baseline', True, False),
    ('repr_bundle', 'yeo_johnson', True, False),
    ('repr_plus_genre_bal', 'yeo_johnson', True, True),
)
CONFIG_NAMES = tuple(c[0] for c in CONFIGS)


def apply_artist_idf(tr_lyr, te_lyr, tr_groups):
    ratio = artist_idf_ratio(tr_lyr, tr_groups)
    tr_out = normalize(tr_lyr.multiply(ratio).tocsr(), copy=False)
    te_out = normalize(te_lyr.multiply(ratio).tocsr(), copy=False)
    return tr_out, te_out


def paired_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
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
    tr_tags = [
        'love, heart, rock',
        'love, heart, guitar',
        'love, soul, night',
        'metal, dark, fire',
        'metal, dark, scream',
        'jazz, blue, night',
    ]
    te_tags = ['love, dark, night', 'rock, fire', '']
    tr_g = np.array([1, 1, 2, 3, 3, 4])
    tr_lyr, te_lyr = R25.lyrics_blocks(tr_tags, te_tags)
    tr_a, te_a = apply_artist_idf(tr_lyr, te_lyr, tr_g)

    # Check no held-out leakage into training artist IDF
    tr_lyr2, te_lyr2 = R25.lyrics_blocks(tr_tags, ['love, love, love', '', 'dark'])
    tr_a2, _ = apply_artist_idf(tr_lyr2, te_lyr2, tr_g)
    np.testing.assert_allclose(tr_a.toarray(), tr_a2.toarray(), atol=1e-15)

    # Check row L2 norms == 1 for non-empty rows
    tr_norms = np.sqrt(np.asarray(tr_a.multiply(tr_a).sum(axis=1)).ravel())
    te_norms = np.sqrt(np.asarray(te_a.multiply(te_a).sum(axis=1)).ravel())
    np.testing.assert_allclose(tr_norms[tr_norms > 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(te_norms[te_norms > 0], 1.0, atol=1e-12)
    assert te_norms[2] == 0.0

    # Check genre-balanced + artist-equal weights
    y_s = np.array(['A', 'A', 'A', 'B', 'B', 'C'])
    w = R24.compute_sample_weights(y_s, tr_g, alpha=1.0, genre_balanced=True)
    np.testing.assert_allclose(w.sum(), len(y_s))
    np.testing.assert_allclose(w[y_s == 'A'].sum(), w[y_s == 'B'].sum())
    np.testing.assert_allclose(w[y_s == 'B'].sum(), w[y_s == 'C'].sum())
    np.testing.assert_allclose(w[tr_g == 1].sum(), w[tr_g == 2].sum())
    print('Round 26 selftest passed', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 26 already has results')
    started = time.monotonic()

    hist24 = json.loads(HIST_R24.read_text(encoding='utf-8'))
    hist25 = json.loads(HIST_R25.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv',
        'outputs/round24_results.json', 'outputs/round25_results.json',
        'scripts/round11.py', 'scripts/round15.py', 'scripts/round17.py',
        'scripts/round24.py', 'scripts/round25.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}
    for shared in ('data/train_features.csv', 'data/train_labels.csv',
                   'data/valid_features.csv', 'data/valid_labels.csv',
                   'data/test_features.csv', 'data/test_labels.csv',
                   'outputs/round9_groups.csv', 'scripts/round24.py',
                   'scripts/round25.py'):
        if hashes[shared] != hist25['sha256'][shared]:
            raise ValueError(f'shared source hash differs from Round 25: {shared}')

    df = R24.load_pooled()
    y = df['genre'].to_numpy()
    groups = df['group'].to_numpy()
    x_audio = df[VECT].to_numpy(dtype=float)
    dur = R24.clean_duration(df['duration'].to_numpy(dtype=float))

    per_repeat = {name: [] for name in CONFIG_NAMES}
    all_correct = []

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(df), len(CONFIGS)), -1, dtype=np.int64)
        pooled = np.full((len(df), len(CONFIGS)), -1, dtype=np.int64)

        for tr, te in folds:
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap across folds')

            lyr_song_tr, lyr_song_te = R25.lyrics_blocks(df['tags'].iloc[tr], df['tags'].iloc[te])
            lyr_art_tr, lyr_art_te = apply_artist_idf(lyr_song_tr, lyr_song_te, groups[tr])
            num_base_tr, num_base_te = R25.transform_continuous(
                'baseline', x_audio[tr], x_audio[te], dur[tr], dur[te]
            )
            num_yj_tr, num_yj_te = R25.transform_continuous(
                'yeo_johnson', x_audio[tr], x_audio[te], dur[tr], dur[te]
            )
            num_map = {
                'baseline': (num_base_tr, num_base_te),
                'yeo_johnson': (num_yj_tr, num_yj_te),
            }
            lyr_map = {
                False: (lyr_song_tr, lyr_song_te),
                True: (lyr_art_tr, lyr_art_te),
            }

            for idx, (cfg_name, num_mode, use_art_idf, genre_bal) in enumerate(CONFIGS):
                n_tr, n_te = num_map[num_mode]
                l_tr, l_te = lyr_map[use_art_idf]
                tr_blocks = {'lyrics': l_tr, 'audio': n_tr}
                te_blocks = {'lyrics': l_te, 'audio': n_te}
                preds[te, idx], pooled[te, idx] = R24.fit_predict_weighted(
                    tr_blocks, te_blocks, y[tr], groups[tr], groups[te], R24.CLASSES,
                    alpha=1.0, genre_balanced=genre_bal,
                )

        if (preds < 0).any() or (pooled < 0).any():
            raise ValueError('incomplete predictions in repeat')

        for idx, cfg_name in enumerate(CONFIG_NAMES):
            pred_labels = R24.CLASSES[preds[:, idx]]
            merged_labels = R24.CLASSES[pooled[:, idx]]
            per_repeat[cfg_name].append({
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

        exp = hist24['per_repeat']['baseline'][repeat]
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
            for n in CONFIG_NAMES
        )
        print(f'Repeat {repeat + 1}/5 (R24 gate OK): {row_str}', flush=True)

    mean_correct = np.mean(all_correct, axis=0)
    comparisons = paired_bootstrap(y, groups, mean_correct)

    summary = {}
    for cfg_name in CONFIG_NAMES:
        rows = per_repeat[cfg_name]
        summary[cfg_name] = {m: float(np.mean([r[m] for r in rows])) for m in R24.METRICS}
        summary[cfg_name]['recall'] = {
            c: float(np.mean([r['recall'][c] for r in rows])) for c in R24.CLASSES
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
            'song_acc_drop_le_0_5pt': acc_delta >= -0.005,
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

    # Descriptive additivity decomposition using R24 genre_balanced_a1 and R25 yeo_johnson on identical folds
    d_idf_bacc = decisions['artist_idf']['song_bacc_delta']
    d_idf_acc = decisions['artist_idf']['song_acc_delta']
    d_yj_bacc = hist25['comparisons_vs_baseline']['yeo_johnson']['song_bacc_delta']
    d_yj_acc = hist25['comparisons_vs_baseline']['yeo_johnson']['song_acc_delta']
    d_gb_bacc = hist24['comparisons_vs_baseline']['genre_balanced_a1']['song_bacc_delta']
    d_gb_acc = hist24['comparisons_vs_baseline']['genre_balanced_a1']['song_acc_delta']
    additivity = {
        'components_individual_deltas': {
            'artist_idf_r26': {'song_bacc': d_idf_bacc, 'song_acc': d_idf_acc},
            'yeo_johnson_r25': {'song_bacc': d_yj_bacc, 'song_acc': d_yj_acc},
            'genre_balanced_a1_r24': {'song_bacc': d_gb_bacc, 'song_acc': d_gb_acc},
        },
        'repr_bundle': {
            'observed_song_bacc_delta': decisions['repr_bundle']['song_bacc_delta'],
            'additive_sum_song_bacc_delta': d_idf_bacc + d_yj_bacc,
            'interaction_song_bacc': decisions['repr_bundle']['song_bacc_delta'] - (d_idf_bacc + d_yj_bacc),
            'observed_song_acc_delta': decisions['repr_bundle']['song_acc_delta'],
            'additive_sum_song_acc_delta': d_idf_acc + d_yj_acc,
            'interaction_song_acc': decisions['repr_bundle']['song_acc_delta'] - (d_idf_acc + d_yj_acc),
        },
        'repr_plus_genre_bal': {
            'observed_song_bacc_delta': decisions['repr_plus_genre_bal']['song_bacc_delta'],
            'additive_sum_song_bacc_delta': d_idf_bacc + d_yj_bacc + d_gb_bacc,
            'interaction_song_bacc': decisions['repr_plus_genre_bal']['song_bacc_delta'] - (d_idf_bacc + d_yj_bacc + d_gb_bacc),
            'observed_song_acc_delta': decisions['repr_plus_genre_bal']['song_acc_delta'],
            'additive_sum_song_acc_delta': d_idf_acc + d_yj_acc + d_gb_acc,
            'interaction_song_acc': decisions['repr_plus_genre_bal']['song_acc_delta'] - (d_idf_acc + d_yj_acc + d_gb_acc),
        },
    }

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during the experiment')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'cohort': hist24['cohort'],
        'round24_baseline_gate_passed': True,
        'family_coverage': 0.95,
        'bonferroni_interval_coverage': 1.0 - 0.05 / 6.0,
        'sha256': hashes,
        'per_repeat': per_repeat,
        'summary': summary,
        'comparisons_vs_baseline': decisions,
        'additivity_analysis': additivity,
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
