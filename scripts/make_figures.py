"""Generate summary figures for the Music Genre Multiclass Classification study (Rounds 1-33)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'figure.dpi': 150,
})

SHORT_GENRE = {
    'classic pop and rock': 'Classic\nPop/Rock',
    'dance and electronica': 'Dance/\nElec.',
    'folk': 'Folk',
    'jazz and blues': 'Jazz/\nBlues',
    'metal': 'Metal',
    'pop': 'Pop',
    'punk': 'Punk',
    'soul and reggae': 'Soul/\nReggae',
}


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def fig1_split_diagnosis():
    g = pd.read_csv(OUT / 'round9_groups.csv')
    parts = []
    for s in ('train', 'valid', 'test'):
        lbl = pd.read_csv(ROOT / f'data/{s}_labels.csv')
        lbl['split'] = s
        parts.append(lbl)
    df = pd.concat(parts, ignore_index=True).merge(g, on=['split', 'trackID'], how='inner')
    genres = sorted(df['genre'].unique())
    tr_groups = set(df.loc[df['split'] == 'train', 'group'])

    x = np.arange(len(genres))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Left: unseen vs overlapping artists in original valid & test
    w = 0.36
    v_unseen, v_ov, t_unseen, t_ov = [], [], [], []
    for gen in genres:
        vs = df[(df['split'] == 'valid') & (df['genre'] == gen)]
        ts = df[(df['split'] == 'test') & (df['genre'] == gen)]
        v_unseen.append(vs[~vs['group'].isin(tr_groups)]['group'].nunique())
        v_ov.append(vs[vs['group'].isin(tr_groups)]['group'].nunique())
        t_unseen.append(ts[~ts['group'].isin(tr_groups)]['group'].nunique())
        t_ov.append(ts[ts['group'].isin(tr_groups)]['group'].nunique())

    ax = axes[0]
    ax.bar(x - w / 2, v_unseen, w, label='Valid: Unseen artists', color='#2b6cb0')
    ax.bar(x - w / 2, v_ov, w, bottom=v_unseen, label='Valid: Seen in train', color='#90cdf4', hatch='//')
    ax.bar(x + w / 2, t_unseen, w, label='Test: Unseen artists', color='#c53030')
    ax.bar(x + w / 2, t_ov, w, bottom=t_unseen, label='Test: Seen in train', color='#feb2b2', hatch='//')
    ax.set_title('Original Valid/Test Split: Artist Counts & Train Leakage', fontweight='bold')
    ax.set_ylabel('Unique artist groups')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_GENRE[c] for c in genres], fontsize=8.5)
    ax.legend(fontsize=8, frameon=True)
    ax.annotate('Test folk:\n1 artist (100% seen)', xy=(2 + w / 2, 1.15), xytext=(2.15, 7.0),
                arrowprops=dict(arrowstyle='->', color='#c53030'), fontsize=8, color='#c53030')
    ax.annotate('Valid soul:\n0 unseen', xy=(7 - w / 2, 2.1), xytext=(5.4, 6.2),
                arrowprops=dict(arrowstyle='->', color='#2b6cb0'), fontsize=8, color='#2b6cb0')

    # Right: Clean artist-stratified 5-fold CV (train+valid 522 groups & pooled 543 groups)
    ax = axes[1]
    tr_cnt = [df[(df['split'] == 'train') & (df['genre'] == gen)]['group'].nunique() for gen in genres]
    tv_cnt = [df[(df['split'].isin(['train', 'valid'])) & (df['genre'] == gen)]['group'].nunique() for gen in genres]
    pool_cnt = [df[df['genre'] == gen]['group'].nunique() for gen in genres]
    add_v = [v - t for v, t in zip(tv_cnt, tr_cnt)]
    add_t = [p - v for p, v in zip(pool_cnt, tv_cnt)]
    ax.bar(x, tr_cnt, 0.55, label='Original train (492 groups)', color='#4a5568')
    ax.bar(x, add_v, 0.55, bottom=tr_cnt, label='+ valid (zero-test 522 groups, R30–33)', color='#3182ce')
    ax.bar(x, add_t, 0.55, bottom=tv_cnt, label='+ test (pooled 543 groups, R24–29)', color='#38a169')
    for i, p in enumerate(pool_cnt):
        ax.text(i, p + 2.5, f'{tv_cnt[i]}/{p}\n(≥{tv_cnt[i] // 5}/fold)', ha='center', va='bottom', fontsize=7.2)
    ax.set_title('Clean Artist-Stratified 5-Fold CV (Zero-Test 522 / Pooled 543)', fontweight='bold')
    ax.set_ylabel('Unique artist groups')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_GENRE[c] for c in genres], fontsize=8.5)
    ax.set_ylim(0, 158)
    ax.legend(fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG / 'fig1_split_diagnosis.png', bbox_inches='tight')
    plt.close(fig)


def fig2_unseen_artist_progression():
    r15 = load_json('round15_results.json')
    r20 = load_json('round20_results.json')
    r24 = load_json('round24_results.json')
    r26 = load_json('round26_results.json')
    r29 = load_json('round29_results.json')
    r31 = load_json('round31_results.json')
    r32 = load_json('round32_results.json')
    r33 = load_json('round33_results.json')

    p31 = r31['part_a_train_valid_522_cv_pure']['summary']
    p32 = r32['part_a_train_valid_522_cv_pure_gpu']['summary']
    p33 = r33['part_a_train_valid_522_cv_r33']['summary']

    stages = [
        ('R15\nW4\n(492)', r15['summary']['W4']['song_bacc'], r15['summary']['W4']['song_acc'], r15['summary']['W4']['song_macro_f1']),
        ('R20\nW4+dur\n(492)', r20['summary']['duration']['song_bacc'], r20['summary']['duration']['song_acc'], r20['summary']['duration']['song_macro_f1']),
        ('R24\nW4+dur\n(543)', r24['summary']['baseline']['song_bacc'], r24['summary']['baseline']['song_acc'], r24['summary']['baseline']['song_macro_f1']),
        ('R26\nrepr+bal\n(543)', r26['summary']['repr_plus_genre_bal']['song_bacc'], r26['summary']['repr_plus_genre_bal']['song_acc'], r26['summary']['repr_plus_genre_bal']['song_macro_f1']),
        ('R29\nLR+XGB\n(543)', r29['summary']['blend_lin_xgb_bal']['song_bacc'], r29['summary']['blend_lin_xgb_bal']['song_acc'], r29['summary']['blend_lin_xgb_bal']['song_macro_f1']),
        ('R31\npure_base\n(522)', p31['pure_lr_base']['song_bacc'], p31['pure_lr_base']['song_acc'], p31['pure_lr_base']['song_macro_f1']),
        ('R31\npure_CPU\n(522)', p31['pure_blend_bal']['song_bacc'], p31['pure_blend_bal']['song_acc'], p31['pure_blend_bal']['song_macro_f1']),
        ('R32\nall4_GPU\n(522)', p32['blend_all4_gpu']['song_bacc'], p32['blend_all4_gpu']['song_acc'], p32['blend_all4_gpu']['song_macro_f1']),
        ('R33\n3-fam e4\n(522)', p33['blend_lr_xgb_tabpfn_e4']['song_bacc'], p33['blend_lr_xgb_tabpfn_e4']['song_acc'], p33['blend_lr_xgb_tabpfn_e4']['song_macro_f1']),
        ('R33\nall4 e4\n(522)', p33['blend_all4_gpu_e4']['song_bacc'], p33['blend_all4_gpu_e4']['song_acc'], p33['blend_all4_gpu_e4']['song_macro_f1']),
    ]

    xs = np.arange(len(stages))
    bacc = [s[1] * 100 for s in stages]
    acc = [s[2] * 100 for s in stages]
    f1 = [s[3] * 100 for s in stages]

    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.plot(xs, acc, marker='o', linewidth=2.2, label='Song Accuracy (%)', color='#2b6cb0')
    ax.plot(xs, f1, marker='s', linewidth=2.0, linestyle='--', label='Song Macro-F1 (%)', color='#2f855a')
    ax.plot(xs, bacc, marker='D', linewidth=2.4, label='Song Balanced Accuracy (%) [Primary]', color='#c53030')

    ax.axvline(1.5, color='#718096', linestyle=':', linewidth=1.3)
    ax.text(1.6, 48.6, '543-group pooled\n(with artist weights)', fontsize=8.0, color='#4a5568')
    ax.axvline(4.5, color='#2b6cb0', linestyle=':', linewidth=1.4)
    ax.text(4.6, 48.6, 'Zero-test 522-group CV\n(100% pure original columns →)', fontsize=8.0, color='#2b6cb0', fontweight='bold')

    for i in (0, 2, 4, 5, 6, 7, 8):
        dy_a = 8 if i != 8 else 8
        dy_b = -14 if i not in (5, 8) else (-14 if i == 5 else -15)
        ax.annotate(f'{acc[i]:.2f}%', (xs[i], acc[i]), xytext=(0, dy_a), textcoords='offset points',
                    ha='center', fontsize=7.8, color='#2b6cb0', fontweight='bold')
        ax.annotate(f'{bacc[i]:.2f}%', (xs[i], bacc[i]), xytext=(0, dy_b), textcoords='offset points',
                    ha='center', fontsize=7.8, color='#c53030', fontweight='bold')

    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.3)
    ax.set_ylabel('5×5 Artist-Disjoint CV Score (%)')
    ax.set_ylim(47.8, 63.0)
    ax.set_title('Unseen-Artist Progression Across Rounds 15–33 (W4 → 100% Pure GPU Ensembles)', fontweight='bold')
    ax.legend(loc='upper left', frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / 'fig2_unseen_artist_progression.png', bbox_inches='tight')
    plt.close(fig)


def fig3_paired_ci_summary():
    r24 = load_json('round24_results.json')
    r25 = load_json('round25_results.json')
    r26 = load_json('round26_results.json')
    r29 = load_json('round29_results.json')
    r31 = load_json('round31_results.json')
    r32 = load_json('round32_results.json')
    r33 = load_json('round33_results.json')

    entries = [
        ('R24: genre_bal α=1\n(vs W4+dur, 543)', r24['comparisons_vs_baseline']['genre_balanced_a1']['paired_bootstrap'], False),
        ('R25: yeo_johnson\n(vs W4+dur, 543)', r25['comparisons_vs_baseline']['yeo_johnson']['paired_bootstrap'], False),
        ('R26: repr+genre_bal\n(vs W4+dur, 543) [PASS]', r26['comparisons_vs_baseline']['repr_plus_genre_bal']['paired_bootstrap'], True),
        ('R29: linear_bal_tuned\n(vs R26 bal, 543) [PASS]', r29['comparisons_vs_baseline_r26_bal']['linear_bal_tuned']['paired_bootstrap'], True),
        ('R29: blend_lin_xgb_bal\n(vs R26 bal, 543) [PASS]', r29['comparisons_vs_baseline_r26_bal']['blend_lin_xgb_bal']['paired_bootstrap'], True),
        ('R31: pure_blend_bal\n(vs pure_base, 522) [PASS]', r31['part_a_train_valid_522_cv_pure']['vs_pure_lr_base']['pure_blend_bal'], True),
        ('R32: pure_tabpfn_bal\n(vs R31 pure, 522)', r32['part_a_train_valid_522_cv_pure_gpu']['vs_pure_blend_bal']['pure_tabpfn_bal'], False),
        ('R32: blend_lr_xgb_pfn\n(vs R31 pure, 522) [PASS]', r32['part_a_train_valid_522_cv_pure_gpu']['vs_pure_blend_bal']['blend_lr_xgb_tabpfn'], True),
        ('R32: blend_all4_gpu\n(vs R31 pure, 522) [PASS]', r32['part_a_train_valid_522_cv_pure_gpu']['vs_pure_blend_bal']['blend_all4_gpu'], True),
        ('R33: temp_simplex\n(vs R32 all4, 522)', r33['part_a_train_valid_522_cv_r33']['vs_blend_all4_gpu']['blend_all4_temp_simplex'], False),
        ('R33: 3-family e4\n(vs R32 all4, 522)', r33['part_a_train_valid_522_cv_r33']['vs_blend_all4_gpu']['blend_lr_xgb_tabpfn_e4'], False),
        ('R33: blend_all4_e4\n(vs R32 all4, 522)', r33['part_a_train_valid_522_cv_r33']['vs_blend_all4_gpu']['blend_all4_gpu_e4'], False),
    ]

    ys = np.arange(len(entries))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.8), sharey=True)

    for ax, metric, title in zip(
        axes, ('song_bacc', 'song_acc'),
        ('Paired Δ Balanced Accuracy (pp, Thick=95% CI, Thin=Bonf.)', 'Paired Δ Song Accuracy (pp, Thick=95% CI, Thin=Bonf.)')
    ):
        ax.axvline(0.0, color='#2d3748', linewidth=1.1, linestyle='--')
        for y, (label, pb, passed) in zip(ys, entries):
            d = pb[metric]['delta'] * 100
            lo95, hi95 = [v * 100 for v in pb[metric]['ci95']]
            lob, hib = [v * 100 for v in pb[metric]['ci_bonf']]
            col = '#2f855a' if passed else ('#c53030' if d < -0.5 else '#3182ce')
            ax.plot([lob, hib], [y, y], color=col, linewidth=1.6, alpha=0.55)
            ax.plot([lo95, hi95], [y, y], color=col, linewidth=3.4, alpha=0.9)
            ax.scatter([d], [y], color=col, s=44, zorder=4)
            ax.text(hib + 0.16, y, f'{d:+.2f}', va='center', fontsize=8, color=col, fontweight='bold' if passed else 'normal')
        ax.set_title(title, fontweight='bold', fontsize=9.8)
        ax.set_xlabel('Percentage points (pp)')

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([e[0] for e in entries], fontsize=8.3)
    axes[0].set_xlim(-3.0, 7.3)
    axes[1].set_xlim(-5.2, 5.2)
    fig.suptitle('Rounds 24–33 Paired Artist-Clustered Bootstrap Effects (Green = Pre-Registered Gate Passed)',
                 fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(FIG / 'fig3_round24_29_deltas_ci.png', bbox_inches='tight')
    plt.close(fig)


def fig4_genre_recall_and_external():
    r22 = load_json('round22_results.json')
    r24 = load_json('round24_results.json')
    r27 = load_json('round27_results.json')
    r31 = load_json('round31_results.json')
    r32 = load_json('round32_results.json')
    r33 = load_json('round33_results.json')

    p33 = r33['part_a_train_valid_522_cv_r33']
    genres = sorted(r24['summary']['baseline']['recall'].keys())
    x = np.arange(len(genres))
    w = 0.21

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))

    # Left: Per-genre unseen-artist recall progression through Round 33
    ax = axes[0]
    b0 = [r24['summary']['baseline']['recall'][c] * 100 for c in genres]
    b1 = [p33['r31_pure_blend_bal_recall'][c] * 100 for c in genres]
    b2 = [p33['summary']['blend_all4_gpu']['recall'][c] * 100 for c in genres]
    b3 = [p33['summary']['blend_lr_xgb_tabpfn_e4']['recall'][c] * 100 for c in genres]
    ax.bar(x - 1.5 * w, b0, w, label='R24 W4+dur (543, bacc 52.17%)', color='#a0aec0')
    ax.bar(x - 0.5 * w, b1, w, label='R31 pure_blend CPU (522, 56.05%)', color='#3182ce')
    ax.bar(x + 0.5 * w, b2, w, label='R32 blend_all4_gpu (522, 57.02%)', color='#2f855a')
    ax.bar(x + 1.5 * w, b3, w, label='R33 3-family e4 (522, 57.32%)', color='#d69e2e')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_GENRE[c] for c in genres], fontsize=8.3)
    ax.set_ylabel('Unseen-Artist Recall (%)')
    ax.set_ylim(0, 98)
    ax.set_title('Per-Genre Unseen-Artist Recall Progression (R24 → R33)', fontweight='bold')
    ax.legend(fontsize=7.7, frameon=True, loc='upper right')

    # Right: External Tagtraum 2,296 songs / 1,201 unseen artists (fitted on pure/orig train)
    ax = axes[1]
    e31 = r31['part_c_external_tagtraum_pure']['scores']
    e32 = r32['part_c_external_tagtraum_pure_gpu']['scores']
    e33 = r33['part_c_external_tagtraum_r33']['scores']
    ext_models = [
        ('R22\nW4', r22['summary']['W4']['song_acc'], r22['summary']['W4']['song_bacc'], r22['summary']['W4']['song_macro_f1']),
        ('R27\nrepr', r27['cohort_a_tagtraum_full']['fit_train_492']['scores']['repr_bundle']['song_acc'],
         r27['cohort_a_tagtraum_full']['fit_train_492']['scores']['repr_bundle']['song_bacc'],
         r27['cohort_a_tagtraum_full']['fit_train_492']['scores']['repr_bundle']['song_macro_f1']),
        ('R31\npure_base', e31['pure_lr_base']['song_acc'], e31['pure_lr_base']['song_bacc'], e31['pure_lr_base']['song_macro_f1']),
        ('R31\npure_CPU', e31['pure_blend_bal']['song_acc'], e31['pure_blend_bal']['song_bacc'], e31['pure_blend_bal']['song_macro_f1']),
        ('R32\nall4_GPU', e32['blend_all4_gpu']['song_acc'], e32['blend_all4_gpu']['song_bacc'], e32['blend_all4_gpu']['song_macro_f1']),
        ('R33\n3-fam e4', e33['blend_lr_xgb_tabpfn_e4']['song_acc'], e33['blend_lr_xgb_tabpfn_e4']['song_bacc'], e33['blend_lr_xgb_tabpfn_e4']['song_macro_f1']),
        ('R33\nall4 e4', e33['blend_all4_gpu_e4']['song_acc'], e33['blend_all4_gpu_e4']['song_bacc'], e33['blend_all4_gpu_e4']['song_macro_f1']),
    ]
    xe = np.arange(len(ext_models))
    we = 0.25
    ax.bar(xe - we, [e[1] * 100 for e in ext_models], we, label='Song Accuracy (%)', color='#2b6cb0')
    ax.bar(xe, [e[2] * 100 for e in ext_models], we, label='Balanced Accuracy (%)', color='#c53030')
    ax.bar(xe + we, [e[3] * 100 for e in ext_models], we, label='Macro-F1 (%)', color='#2f855a')
    for i, e in enumerate(ext_models):
        ax.text(i - we, e[1] * 100 + 0.5, f'{e[1]*100:.1f}', ha='center', va='bottom', fontsize=6.8, color='#2b6cb0')
        ax.text(i, e[2] * 100 + 0.5, f'{e[2]*100:.1f}', ha='center', va='bottom', fontsize=6.8, color='#c53030')
    ax.set_xticks(xe)
    ax.set_xticklabels([e[0] for e in ext_models], fontsize=8.0)
    ax.set_ylabel('Score (%)')
    ax.set_ylim(20, 56)
    ax.set_title('External Transfer: Tagtraum CD2C (2,296 Songs, 1,201 Unseen Artists)', fontweight='bold')
    ax.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG / 'fig4_per_genre_recall_and_external.png', bbox_inches='tight')
    plt.close(fig)


def main():
    fig1_split_diagnosis()
    fig2_unseen_artist_progression()
    fig3_paired_ci_summary()
    fig4_genre_recall_and_external()
    print('Generated 4 figures in', FIG)


if __name__ == '__main__':
    main()
