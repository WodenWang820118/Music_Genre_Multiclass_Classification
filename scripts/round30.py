"""Round 30: train+valid-only (522 groups, zero test) 5x5 CV and original test (428 songs / 30 artists) paired check vs C6."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import EXPECTED_GENRES, file_sha256
import round24 as R24
import round25 as R25
import round26 as R26
import round29 as R29

PREREG = ROOT / 'docs/preregistration_round30.md'
RESULT = OUT / 'round30_results.json'
R6B_RESULTS = OUT / 'round6b_results.json'
R6B_REFIT = OUT / 'round6b_refit.json'

CV_MODELS = ('w4_duration', 'linear_bal_c1', 'xgb_genre_bal', 'blend_lin_xgb_bal')


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = pd.read_csv(R24.GROUPS_PATH)
    usecols = ['trackID', 'tags', 'duration', *VECT]
    out = {}
    for split in ('train', 'valid', 'test'):
        feats = pd.read_csv(ROOT / f'data/{split}_features.csv', usecols=usecols)
        labels = pd.read_csv(ROOT / f'data/{split}_labels.csv')
        g_sub = groups.loc[groups['split'] == split, ['trackID', 'group', 'matched']]
        df = (feats.merge(labels, on='trackID', how='inner', validate='1:1')
                   .merge(g_sub, on='trackID', how='inner', validate='1:1'))
        df['tags'] = df['tags'].fillna('')
        df['split'] = split
        out[split] = df
    return out['train'], out['valid'], out['test']


def paired_artist_bootstrap_single(y: np.ndarray, groups: np.ndarray, a_corr: np.ndarray, b_corr: np.ndarray) -> dict:
    """Paired artist-clustered bootstrap of (b_corr - a_corr) for song_acc and song_bacc."""
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)

    pop = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(pop, (artist, genre), 1)
    diff = b_corr - a_corr
    grp_diff = np.zeros((n_artists, n_classes), dtype=float)
    np.add.at(grp_diff, (artist, genre), diff)

    acc_pt = float(diff.mean())
    bacc_pt = float((grp_diff.sum(axis=0) / pop.sum(axis=0)).mean())

    rng = np.random.default_rng(15)
    acc_samples, bacc_samples = [], []
    for _ in range(400):
        draws = rng.integers(n_artists, size=(512, n_artists))
        w = np.bincount(
            (draws + n_artists * np.arange(len(draws))[:, None]).ravel(),
            minlength=len(draws) * n_artists,
        ).reshape(len(draws), n_artists)
        by_c = w @ pop
        gains_c = w @ grp_diff
        acc_samples.append(gains_c.sum(axis=1) / by_c.sum(axis=1))
        valid = (by_c > 0).all(axis=1)
        if valid.any():
            bacc_samples.append((gains_c[valid] / by_c[valid]).mean(axis=1))
        if sum(len(s) for s in acc_samples) >= 10000 and sum(len(s) for s in bacc_samples) >= 10000:
            break
    acc_boot = np.concatenate(acc_samples)[:10000]
    bacc_boot = np.concatenate(bacc_samples)[:10000] if bacc_samples else np.array([bacc_pt])

    # Song-level exact McNemar (optimistic, for historical reference)
    n_only_b = int(((b_corr == 1) & (a_corr == 0)).sum())
    n_only_a = int(((b_corr == 0) & (a_corr == 1)).sum())
    mcnemar_p = float(binomtest(n_only_b, n_only_b + n_only_a, 0.5).pvalue) if (n_only_a + n_only_b) > 0 else 1.0

    return {
        'song_acc': {
            'delta': acc_pt,
            'artist_ci95': [float(v) for v in np.quantile(acc_boot, [0.025, 0.975])],
            'significant_artist_ci95': bool(np.quantile(acc_boot, 0.025) > 0),
        },
        'song_bacc': {
            'delta': bacc_pt,
            'artist_ci95': [float(v) for v in np.quantile(bacc_boot, [0.025, 0.975])],
            'significant_artist_ci95': bool(np.quantile(bacc_boot, 0.025) > 0),
            'valid_8class_replicates': int(len(bacc_boot)),
        },
        'mcnemar_song_level_optimistic': {
            'only_new_correct': n_only_b,
            'only_ref_correct': n_only_a,
            'exact_p': mcnemar_p,
        },
    }


def paired_cv_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)
    n_cands = correct.shape[1] - 1

    pop = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(pop, (artist, genre), 1)
    diffs = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), diffs)

    bacc_pt = (grouped.sum(axis=0) / pop.sum(axis=0)[:, None]).mean(axis=0)
    acc_pt = diffs.mean(axis=0)

    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(100):
        draws = rng.integers(n_artists, size=(256, n_artists))
        w = np.bincount(
            (draws + n_artists * np.arange(len(draws))[:, None]).ravel(),
            minlength=len(draws) * n_artists,
        ).reshape(len(draws), n_artists)
        by_c = w @ pop
        valid = (by_c > 0).all(axis=1)
        by_c = by_c[valid]
        gains = (w[valid] @ grouped.reshape(n_artists, -1)).reshape(-1, n_classes, n_cands)
        samples.append(np.stack(((gains / by_c[:, :, None]).mean(axis=1),
                                 gains.sum(axis=1) / by_c.sum(axis=1)[:, None]), axis=-1))
        kept += len(by_c)
        if kept >= 10000:
            break
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail = 0.05 / (2 * n_cands * 2)
    qbonf = np.quantile(boot, [tail, 1.0 - tail], axis=0)
    out = {}
    for idx, name in enumerate(CV_MODELS[1:]):
        out[name] = {
            'song_bacc': {'delta': float(bacc_pt[idx]),
                          'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                          'ci_bonf': [float(qbonf[0, idx, 0]), float(qbonf[1, idx, 0])]},
            'song_acc': {'delta': float(acc_pt[idx]),
                         'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                         'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])]},
        }
    return out


def run_train_valid_cv(tv_df: pd.DataFrame) -> dict:
    y = tv_df['genre'].to_numpy()
    groups = tv_df['group'].to_numpy()
    x_audio = tv_df[VECT].to_numpy(dtype=float)
    dur = R24.clean_duration(tv_df['duration'].to_numpy(dtype=float))

    per_repeat = {name: [] for name in CV_MODELS}
    all_correct = []
    min_g = []

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(tv_df), len(CV_MODELS)), -1, dtype=np.int64)
        pooled = np.full((len(tv_df), len(CV_MODELS)), -1, dtype=np.int64)
        min_fold_g = 10**9

        for fold_idx, (tr, te) in enumerate(folds):
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap in train+valid CV')
            min_fold_g = min(min_fold_g, int(tv_df.iloc[te].groupby('genre')['group'].nunique().min()))
            seed = repeat * 10 + fold_idx

            lyr_s_tr, lyr_s_te = R25.lyrics_blocks(tv_df['tags'].iloc[tr], tv_df['tags'].iloc[te])
            lyr_a_tr, lyr_a_te = R26.apply_artist_idf(lyr_s_tr, lyr_s_te, groups[tr])
            num_b_tr, num_b_te = R25.transform_continuous('baseline', x_audio[tr], x_audio[te], dur[tr], dur[te])
            num_y_tr, num_y_te = R25.transform_continuous('yeo_johnson', x_audio[tr], x_audio[te], dur[tr], dur[te])

            lp_w4 = R29.fit_predict_linear_logp(
                {'lyrics': lyr_s_tr, 'audio': num_b_tr}, {'lyrics': lyr_s_te, 'audio': num_b_te},
                y[tr], groups[tr], C=4.0, genre_balanced=False,
            )
            lp_c4_bal = R29.fit_predict_linear_logp(
                {'lyrics': lyr_a_tr, 'audio': num_y_tr}, {'lyrics': lyr_a_te, 'audio': num_y_te},
                y[tr], groups[tr], C=4.0, genre_balanced=True,
            )
            lp_c1_bal = R29.fit_predict_linear_logp(
                {'lyrics': lyr_a_tr, 'audio': num_y_tr}, {'lyrics': lyr_a_te, 'audio': num_y_te},
                y[tr], groups[tr], C=1.0, genre_balanced=True,
            )
            lp_xgb_bal = R29.fit_predict_xgb_logp(
                num_y_tr, num_y_te, lyr_a_tr, lyr_a_te, y[tr], groups[tr], seed=seed, genre_balanced=True,
            )
            lp_blend = 0.5 * (lp_c4_bal + lp_xgb_bal)

            for idx, lp in enumerate((lp_w4, lp_c1_bal, lp_xgb_bal, lp_blend)):
                preds[te, idx] = lp.argmax(1)
                pooled[te, idx] = R11.merged_pred(lp, groups[te])

        min_g.append(min_fold_g)
        for idx, name in enumerate(CV_MODELS):
            pl = R24.CLASSES[preds[:, idx]]
            ml = R24.CLASSES[pooled[:, idx]]
            per_repeat[name].append({
                'repeat': repeat,
                'song_bacc': float(balanced_accuracy_score(y, pl)),
                'song_acc': float(accuracy_score(y, pl)),
                'song_macro_f1': float(f1_score(y, pl, average='macro')),
                'merged_acc': float(accuracy_score(y, ml)),
                'merged_bacc': float(balanced_accuracy_score(y, ml)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y, pl, groups),
            })
        all_correct.append((R24.CLASSES[preds] == y[:, None]).astype(float))
        print(f'Train+Valid CV repeat {repeat + 1}/5 (min artists/genre={min_fold_g}): ' +
              ', '.join(f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}' for n in CV_MODELS),
              flush=True)

    summary = {
        name: {m: float(np.mean([r[m] for r in per_repeat[name]])) for m in R24.METRICS}
        for name in CV_MODELS
    }
    comp = paired_cv_bootstrap(y, groups, np.mean(all_correct, axis=0))
    return {
        'songs': int(len(tv_df)),
        'artist_groups': int(tv_df['group'].nunique()),
        'min_heldout_artists_per_genre_by_repeat': min_g,
        'per_repeat': per_repeat,
        'summary': summary,
        'vs_w4_duration': comp,
    }


def evaluate_on_original_test(fit_df: pd.DataFrame, te_df: pd.DataFrame, c6_correct: np.ndarray, seen_mask: np.ndarray) -> dict:
    y_tr, g_tr = fit_df['genre'].to_numpy(), fit_df['group'].to_numpy()
    y_te, g_te = te_df['genre'].to_numpy(), te_df['group'].to_numpy()
    x_tr = fit_df[VECT].to_numpy(dtype=float)
    x_te = te_df[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(fit_df['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(te_df['duration'].to_numpy(dtype=float))

    lyr_s_tr, lyr_s_te = R25.lyrics_blocks(fit_df['tags'], te_df['tags'])
    lyr_a_tr, lyr_a_te = R26.apply_artist_idf(lyr_s_tr, lyr_s_te, g_tr)
    num_b_tr, num_b_te = R25.transform_continuous('baseline', x_tr, x_te, d_tr, d_te)
    num_y_tr, num_y_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)

    lp_w4 = R29.fit_predict_linear_logp({'lyrics': lyr_s_tr, 'audio': num_b_tr}, {'lyrics': lyr_s_te, 'audio': num_b_te}, y_tr, g_tr, C=4.0, genre_balanced=False)
    lp_repr = R29.fit_predict_linear_logp({'lyrics': lyr_a_tr, 'audio': num_y_tr}, {'lyrics': lyr_a_te, 'audio': num_y_te}, y_tr, g_tr, C=4.0, genre_balanced=False)
    lp_c4_bal = R29.fit_predict_linear_logp({'lyrics': lyr_a_tr, 'audio': num_y_tr}, {'lyrics': lyr_a_te, 'audio': num_y_te}, y_tr, g_tr, C=4.0, genre_balanced=True)
    lp_c1_bal = R29.fit_predict_linear_logp({'lyrics': lyr_a_tr, 'audio': num_y_tr}, {'lyrics': lyr_a_te, 'audio': num_y_te}, y_tr, g_tr, C=1.0, genre_balanced=True)
    lp_xgb_bal = R29.fit_predict_xgb_logp(num_y_tr, num_y_te, lyr_a_tr, lyr_a_te, y_tr, g_tr, seed=0, genre_balanced=True)
    lp_blend_c4 = 0.5 * (lp_c4_bal + lp_xgb_bal)
    lp_blend_c1 = 0.5 * (lp_c1_bal + lp_xgb_bal)

    models = {
        'w4_duration': lp_w4,
        'repr_bundle': lp_repr,
        'linear_bal_c4': lp_c4_bal,
        'linear_bal_c1': lp_c1_bal,
        'xgb_genre_bal': lp_xgb_bal,
        'blend_lin_xgb_bal': lp_blend_c4,
        'blend_c1_xgb_bal': lp_blend_c1,
    }
    w4_corr = (R24.CLASSES[lp_w4.argmax(1)] == y_te).astype(float)
    out = {}
    for name, lp in models.items():
        pred = R24.CLASSES[lp.argmax(1)]
        merged = R24.CLASSES[R11.merged_pred(lp, g_te)]
        corr = (pred == y_te).astype(float)
        out[name] = {
            'song_acc': float(accuracy_score(y_te, pred)),
            'song_bacc': float(balanced_accuracy_score(y_te, pred)),
            'song_macro_f1': float(f1_score(y_te, pred, average='macro')),
            'merged_acc': float(accuracy_score(y_te, merged)),
            'merged_bacc': float(balanced_accuracy_score(y_te, merged)),
            'seen_artists_song_acc': float(accuracy_score(y_te[seen_mask], pred[seen_mask])),
            'unseen_artists_song_acc': float(accuracy_score(y_te[~seen_mask], pred[~seen_mask])),
            'recall': dict(zip(R24.CLASSES.tolist(), recall_score(y_te, pred, labels=R24.CLASSES, average=None).tolist())),
            'vs_c6_train_only': paired_artist_bootstrap_single(y_te, g_te, c6_correct, corr),
            'vs_w4_duration': paired_artist_bootstrap_single(y_te, g_te, w4_corr, corr),
        }
    return out


def selftest():
    rng = np.random.default_rng(0)
    y = np.repeat(R24.CLASSES, 4)
    g = np.repeat(np.arange(16), 2)
    a = (rng.random(len(y)) > 0.5).astype(float)
    b = np.clip(a + (rng.random(len(y)) > 0.7).astype(float), 0.0, 1.0)
    res = paired_artist_bootstrap_single(y, g, a, b)
    assert res['song_acc']['delta'] >= 0
    assert res['mcnemar_song_level_optimistic']['only_ref_correct'] == 0
    print('Round 30 selftest passed', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 30 already has results')
    started = time.monotonic()

    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv',
        'outputs/round6b_results.json', 'outputs/round6b_refit.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round26.py', 'scripts/round29.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}

    train_df, valid_df, test_df = load_splits()
    tv_df = pd.concat([train_df, valid_df], ignore_index=True)

    # Gate: verify C6 per-song test predictions match recorded 0.5421 (232/428)
    r6 = json.loads(R6B_RESULTS.read_text(encoding='utf-8'))
    r6_refit = json.loads(R6B_REFIT.read_text(encoding='utf-8'))
    c6_pred = R24.CLASSES[np.asarray(r6['per_song']['N1']['test'], dtype=np.int64)]
    y_te = test_df['genre'].to_numpy()
    c6_acc = float(accuracy_score(y_te, c6_pred))
    if abs(c6_acc - 232 / 428) >= 1e-12:
        raise ValueError(f'C6 test gate mismatch: {c6_acc}')
    c6_corr = (c6_pred == y_te).astype(float)
    print(f'C6 gate passed: test_acc={c6_acc:.4%} (232/428), train+valid refit recorded={r6_refit["train_valid_refit"]["test_acc"]:.4%}', flush=True)

    # Part A: strictly train+valid 522-group 5x5 CV (zero test rows)
    cv_tv = run_train_valid_cv(tv_df)

    # Part B: original test (428 songs / 30 artists) fitted strictly on train or train+valid
    seen_in_train = test_df['group'].isin(set(train_df['group'])).to_numpy()
    seen_in_tv = test_df['group'].isin(set(tv_df['group'])).to_numpy()
    test_fit_train = evaluate_on_original_test(train_df, test_df, c6_corr, seen_in_train)
    test_fit_tv = evaluate_on_original_test(tv_df, test_df, c6_corr, seen_in_tv)

    for label, res in (('train_only(492)', test_fit_train), ('train+valid(522)', test_fit_tv)):
        b = res['blend_lin_xgb_bal']
        ci = b['vs_c6_train_only']['song_acc']['artist_ci95']
        p_mc = b['vs_c6_train_only']['mcnemar_song_level_optimistic']['exact_p']
        print(f'Test [{label}] blend_lin_xgb_bal: acc={b["song_acc"]:.2%} bacc={b["song_bacc"]:.2%} '
              f'(vs C6 54.21%: {b["vs_c6_train_only"]["song_acc"]["delta"]:+.2%}, artist CI [{ci[0]:+.2%}, {ci[1]:+.2%}], McNemar p={p_mc:.4f})',
              flush=True)

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during Round 30')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'xgboost_version': xgb.__version__,
        'c6_recorded': {
            'train_only_test_acc': c6_acc,
            'train_only_test_bacc': float(balanced_accuracy_score(y_te, c6_pred)),
            'train_only_test_macro_f1': float(f1_score(y_te, c6_pred, average='macro')),
            'train_valid_refit_test_acc': float(r6_refit['train_valid_refit']['test_acc']),
        },
        'sha256': hashes,
        'part_a_train_valid_522_cv': cv_tv,
        'part_b_original_test_fit_train_492': test_fit_train,
        'part_b_original_test_fit_train_valid_522': test_fit_tv,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Round 30 complete in {result["seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
