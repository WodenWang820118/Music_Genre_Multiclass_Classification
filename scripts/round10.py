"""Round 10 (screen): do artist-name features help on unseen artists?

Pre-registration: docs/preregistration_round10.md. Train only, CPU only.
Reads data/train_features.csv, data/train_labels.csv, the train rows of
outputs/round9_groups.csv, and the trackID / artist_name columns of an
artist-name file given on the command line. Never opens valid/test files.

    python -I scripts/round10.py smoke --artists PATH
    python -I scripts/round10.py final --artists PATH
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
PREREG = ROOT / 'docs/preregistration_round10.md'
OUT = ROOT / 'outputs'

CONFIGS = {  # name -> {block: weight}
    'B': {'audio': 1.0, 'lyrics': 1.0},
    'BA': {'audio': 1.0, 'lyrics': 1.0, 'artist': 1.0},
    'A': {'artist': 1.0},
    'BA_half': {'audio': 1.0, 'lyrics': 1.0, 'artist': 0.5},
    'BA_2': {'audio': 1.0, 'lyrics': 1.0, 'artist': 2.0},
}
PASS_DELTA = 0.03  # merged accuracy, BA - B, mean over repeats
PASS_REPEATS = 4   # of 5 repeats with BA - B > 0


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(artists_path: Path) -> pd.DataFrame:
    feats = pd.read_csv(ROOT / 'data/train_features.csv')
    labels = pd.read_csv(ROOT / 'data/train_labels.csv')
    groups = pd.read_csv(ROOT / 'outputs/round9_groups.csv')
    groups = groups.loc[groups.split == 'train', ['trackID', 'group']]
    names = pd.read_csv(artists_path, usecols=['trackID', 'artist_name'])
    names = names[names.trackID.isin(feats.trackID)]
    df = (feats.merge(labels, on='trackID', how='left', validate='1:1')
               .merge(groups, on='trackID', how='left', validate='1:1')
               .merge(names, on='trackID', how='left', validate='1:1'))
    for col in ['genre', 'group', 'artist_name']:
        if df[col].isna().any():
            raise SystemExit(f'{df[col].isna().sum()} train songs have no {col}')
    df['tags'] = df['tags'].fillna('')
    return df


def split_tags(s: str) -> list[str]:
    return [w.strip() for w in s.split(',') if w.strip()]


def fold_blocks(tr: pd.DataFrame, te: pd.DataFrame, vect_cols: list[str]) -> tuple[dict, dict]:
    """Fit every block on the training part of the fold only."""
    btr, bte = {}, {}
    lyr = TfidfVectorizer(tokenizer=split_tags, token_pattern=None, lowercase=False, min_df=2, sublinear_tf=True)
    btr['lyrics'] = lyr.fit_transform(tr.tags)
    bte['lyrics'] = lyr.transform(te.tags)
    sc = RobustScaler().fit(tr[vect_cols])
    scale = 1 / np.sqrt(len(vect_cols))
    btr['audio'] = csr_matrix(np.clip(sc.transform(tr[vect_cols]), -5, 5) * scale)
    bte['audio'] = csr_matrix(np.clip(sc.transform(te[vect_cols]), -5, 5) * scale)
    aw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    ac = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), lowercase=True, min_df=2, sublinear_tf=True)
    btr['artist'] = hstack([aw.fit_transform(tr.artist_name), ac.fit_transform(tr.artist_name)]).tocsr()
    bte['artist'] = hstack([aw.transform(te.artist_name), ac.transform(te.artist_name)]).tocsr()
    return btr, bte


def stack(blocks: dict, weights: dict):
    return hstack([blocks[b] * w for b, w in weights.items()]).tocsr()


def merged_pred(logp: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean log-probability over each group, every song gets the group's class."""
    g = pd.DataFrame(logp)
    g['group'] = groups
    return g.groupby('group').transform('mean').values.argmax(1)


def run(df: pd.DataFrame, y: np.ndarray, repeats: list[int], n_splits: int, log) -> dict:
    vect_cols = [c for c in df.columns if c.startswith('vect_')]
    classes = np.unique(y)
    groups = df.group.values
    res = {c: [] for c in CONFIGS}
    for r in repeats:
        oof = {c: np.zeros((len(df), len(classes))) for c in CONFIGS}
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for k, (itr, ite) in enumerate(cv.split(df, y, groups)):
            assert not set(groups[itr]) & set(groups[ite]), 'group leaked across folds'
            btr, bte = fold_blocks(df.iloc[itr], df.iloc[ite], vect_cols)
            for c, w in CONFIGS.items():
                clf = LogisticRegression(C=1.0, max_iter=5000)
                clf.fit(stack(btr, w), y[itr])
                assert list(clf.classes_) == list(classes)
                oof[c][ite] = clf.predict_log_proba(stack(bte, w))
            log(f'repeat {r} fold {k} done')
        for c in CONFIGS:
            song = classes[oof[c].argmax(1)]
            merged = classes[merged_pred(oof[c], groups)]
            res[c].append({'repeat': r,
                           'song_acc': accuracy_score(y, song),
                           'song_bacc': balanced_accuracy_score(y, song),
                           'merged_acc': accuracy_score(y, merged),
                           'merged_bacc': balanced_accuracy_score(y, merged)})
    return res


def summarise(res: dict) -> dict:
    summ = {}
    for c, rows in res.items():
        summ[c] = {m: {'mean': float(np.mean([r[m] for r in rows])),
                       'min': float(np.min([r[m] for r in rows])),
                       'max': float(np.max([r[m] for r in rows]))}
                   for m in ['song_acc', 'song_bacc', 'merged_acc', 'merged_bacc']}
    deltas = {}
    for c in ['BA', 'A', 'BA_half', 'BA_2']:
        deltas[c] = {m: [res[c][i][m] - res['B'][i][m] for i in range(len(res['B']))]
                     for m in ['song_acc', 'song_bacc', 'merged_acc', 'merged_bacc']}
    d = deltas['BA']['merged_acc']
    verdict = {'mean_delta_merged_acc': float(np.mean(d)),
               'repeats_positive': int(sum(x > 0 for x in d)),
               'pass': bool(np.mean(d) >= PASS_DELTA and sum(x > 0 for x in d) >= PASS_REPEATS)}
    return {'summary': summ, 'deltas_vs_B': deltas, 'verdict': verdict}


def write_summary(out: dict, path: Path) -> None:
    s, d, v = out['summary'], out['deltas_vs_B'], out['verdict']
    lines = ['# 第 10 輪（篩選）：歌手名字的字詞特徵，歌手分組 CV（只用 train）', '',
             '代理模型 L（logistic regression，CPU），5×5 StratifiedGroupKFold，分組為第 9 輪的 train 群號。'
             '不讀 valid／test。登記：`docs/preregistration_round10.md`。', '',
             '| 配置 | 逐首 acc | 逐首 bacc | 合併 acc | 合併 bacc |', '|---|---|---|---|---|']
    for c in CONFIGS:
        lines.append(f'| {c} | ' + ' | '.join(
            f"{s[c][m]['mean']:.4f} [{s[c][m]['min']:.4f}, {s[c][m]['max']:.4f}]"
            for m in ['song_acc', 'song_bacc', 'merged_acc', 'merged_bacc']) + ' |')
    lines += ['', '平均 [最小, 最大]，5 個 repeat。', '',
              '| 相對 B | 逐首 acc | 合併 acc | 合併 bacc | 合併 acc > 0 的 repeat |', '|---|---|---|---|---|']
    for c, dd in d.items():
        lines.append(f"| {c} − B | {np.mean(dd['song_acc'])*100:+.2f} pt | {np.mean(dd['merged_acc'])*100:+.2f} pt | "
                     f"{np.mean(dd['merged_bacc'])*100:+.2f} pt | {sum(x > 0 for x in dd['merged_acc'])}/5 |")
    lines += ['', f"**判定（登記 §5）**：合併 acc 的 BA − B 平均 {v['mean_delta_merged_acc']*100:+.2f} pt，"
              f"{v['repeats_positive']}/5 個 repeat 為正 → **{'通過' if v['pass'] else '不通過'}**"
              f"（門檻 ≥ +{PASS_DELTA*100:.1f} pt 且 ≥ {PASS_REPEATS}/5）。", '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['smoke', 'final'])
    ap.add_argument('--artists', required=True, type=Path)
    args = ap.parse_args()
    df = load(args.artists)
    y = df.genre.values
    t0 = time.time()
    log_lines = []

    def log(msg):
        line = f'[{time.time() - t0:7.1f}s] {msg}'
        print(line, flush=True)
        log_lines.append(line)

    meta = {'stage': args.stage, 'started_utc': datetime.now(timezone.utc).isoformat(),
            'prereg_sha256': sha256(PREREG), 'script_sha256': sha256(Path(__file__)),
            'n_songs': int(len(df)), 'n_groups': int(df.group.nunique()),
            'python': sys.version.split()[0]}
    log(json.dumps(meta, ensure_ascii=False))

    if args.stage == 'smoke':
        rng = np.random.default_rng(12345)
        res = run(df, rng.permutation(y), repeats=[0], n_splits=2, log=log)
        for c, rows in res.items():
            print(c, {k: round(v, 4) for k, v in rows[0].items()})
        print('smoke ok (shuffled labels, no files written)')
        return

    res = run(df, y, repeats=[0, 1, 2, 3, 4], n_splits=5, log=log)
    out = {'meta': meta, 'per_repeat': res, **summarise(res),
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.time() - t0}
    (OUT / 'round10_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    write_summary(out, OUT / 'round10_summary.md')
    (OUT / 'round10_log.txt').write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    print((OUT / 'round10_summary.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
