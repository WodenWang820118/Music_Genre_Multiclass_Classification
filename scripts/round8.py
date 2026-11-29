"""Round 8: preregistered train-only artist-group CV and smoothing diagnostic.

Usage: python round8.py {selftest|run}. The selftest trains nothing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

import round6 as R6
import train as T
import round7b as B7
import round7b2 as B2
import round7c as C7

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / 'docs' / 'preregistration_round8.md'
SCHEMES = ('group', 'song')
# Fine-group values: outputs/round7c_results.json. LOCO and pooled held-out:
# outputs/round6_results.json. Random CV is read from outputs/round6_train.json.
REFERENCES = {
    'full': {'fine_group_cv': .6928, 'loco': .6255, 'pooled_heldout': .609},
    'drop_t_title': {'fine_group_cv': .7015, 'loco': .6380, 'pooled_heldout': .618},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def guard_cache_name(name):
    """C7's guard pattern, using the reserved artist-group cache tag."""
    require(isinstance(name, str) and name.startswith('r6ag_') and
            Path(name).name == name and '/' not in name and '\\' not in name,
            'cache name must start with r6ag_ and contain no path')
    return name


TAG = None  # set in run(): 'ag_' + first 8 hex of the groups file's sha256


def cache_tag(groups_sha256):
    """Fold-specific tag: members trained on one grouping can never be reused for another."""
    require(isinstance(groups_sha256, str) and len(groups_sha256) == 64, 'invalid groups sha256')
    return 'ag_' + groups_sha256[:8]


def cache_names(spec, tag=None):
    tag = TAG if tag is None else tag
    require(isinstance(tag, str) and tag.startswith('ag_'), 'cache tag not set')
    return [guard_cache_name(R6.cache_name(tag, member, R6.fingerprint(member, spec), 0))
            for member in R6.MEMBERS]


def check_order(actual, expected):
    require(np.array_equal(np.asarray(actual), np.asarray(expected)),
            'trackID order differs from bundle train')


def p2_flag(random_delta, grouped_delta):
    require(np.isfinite(random_delta) and np.isfinite(grouped_delta), 'nonfinite P8-2 delta')
    if random_delta < 0 and grouped_delta >= .005:
        return '由負轉正'
    if random_delta > 0 and grouped_delta > 0:
        return '仍為正'
    return ''


def read_groups(train_df, match_report):
    require(match_report.get('groups_sha256') == R6.sha256(ROOT/'outputs'/'round8_train_groups.csv'),
            'round8_train_groups.csv is not the file the match report describes')
    frame = pd.read_csv(ROOT/'outputs'/'round8_train_groups.csv')
    require(list(frame.columns) == ['trackID', 'group', 'matched'], 'invalid groups columns')
    check_order(frame.trackID.to_numpy(), train_df.trackID.to_numpy())
    require(frame.trackID.is_unique and frame.trackID.notna().all(), 'invalid trackID')
    require(frame.matched.isin([0, 1]).all(), 'matched must be 0/1')
    values = frame['group'].to_numpy(dtype=float)
    require(np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all(),
            'group codes must be nonnegative integers')
    gid = values.astype(np.int64)
    require(np.array_equal(np.unique(gid), np.arange(len(np.unique(gid)))), 'nonconsecutive group codes')
    sizes = frame.groupby('group').size()
    require((sizes.loc[frame.loc[frame.matched == 0, 'group']] == 1).all(),
            'unmatched songs must be singleton groups')
    matched_codes = frame.loc[frame.matched == 1, 'group'].unique()
    require(np.array_equal(matched_codes, np.arange(len(matched_codes))),
            'artist codes must follow first appearance before unmatched codes')
    require(match_report['counts']['train_songs'] == len(frame) and
            match_report['number_of_artists'] == len(matched_codes), 'match report counts disagree')
    counts = match_report['counts']
    n_matched = int(frame.matched.sum())
    require(counts['matched_exact'] + counts['matched_normalised'] == n_matched and
            counts['ambiguous'] + counts['not_found'] == len(frame) - n_matched and
            np.isclose(match_report['match_rate'], n_matched / len(frame)), 'match report rate disagrees')
    return gid


def render_summary(result):
    m = result['match']
    lines = ['# 第 8 輪：外部資訊診斷（歌手分組）', '',
        '外部資訊只用於 train 分組與模擬抽樣，不作模型輸入；未讀取任何 held-out 標籤，未重新計分。主路線 C6 模型與成績不變。',
        '成員仍會產生無標籤 valid／test 機率快取；7B 的 held-out 增益仍為探索性結果。', '',
        '## 比對摘要', '',
        f"比對率：{m['match_rate']:.2%}；歌手數：{m['number_of_artists']}；計數：{m['counts']}。",
        f"每位匹配歌手歌曲分布：{m['songs_per_artist']}。",
        f"至少兩首歌的匹配歌手純度：{m['purity']}。",
        f"比對率 ≥ 80%：{m['thresholds']['match_rate_ge_080']}；純歌手比例 ≥ 98%：{m['thresholds']['pure_artist_fraction_ge_098']}。"]
    if not m['thresholds']['match_rate_ge_080']:
        lines += ['**受限：比對率低於 80%，後續結果不可當成完整的歌手層級結論。**']
    if not m['thresholds']['pure_artist_fraction_ge_098']:
        lines += ['**純度警示：純歌手比例未達 98% 或無可評估的多歌曲歌手；可能有比對錯誤。**']
    lines += ['', '## P8-1', '',
        f"full 歌手分組 CV：{R6.r4(result['scores']['full']['grouped_cv'])}；判讀：**{result['p1_verdict']}**。",
        'g ≤ 0.664 強支持；0.664 < g ≤ 0.700 部分支持；g > 0.700 不支持。',
        'train CV 為 balanced accuracy，合併 held-out 為 accuracy；門檻只作粗略判讀。',
        '成員以留出折 early stopping；巢狀 stacker 使用同一組歌手分組折。', '']
    lines += R6.table(['配置', '隨機 CV', '歌手分組 CV', '細群 CV', 'LOCO', '合併 held-out'],
        [[name, R6.r4(result['random_cv'][name]), R6.r4(result['scores'][name]['grouped_cv']),
          R6.r4(REFERENCES[name]['fine_group_cv']), R6.r4(REFERENCES[name]['loco']),
          R6.r4(REFERENCES[name]['pooled_heldout'])] for name in REFERENCES])
    lines += ['', '## P8-2：13 配置（描述用）', '',
        '只有一組折、沒有 repeat；小於 0.5 pt 的差視為雜訊。「由負轉正」僅列為有害特徵候選，需另行登記才能進一步檢驗；本輪不選模型。', '']
    lines += R6.table(['配置', '隨機 CV', '歌手分組 CV', '隨機 Δ full', '歌手分組 Δ full', '旗標'],
        [[name, R6.r4(result['random_cv'][name]), R6.r4(result['scores'][name]['grouped_cv']),
          R6.r4(result['deltas'][name]['random']), R6.r4(result['deltas'][name]['grouped']),
          result['deltas'][name]['flag']] for name in R6.CONFIGS])
    lines += ['', '## 成員 OOF balanced accuracy', '']
    lines += R6.table(['成員', 'full', 'drop_t_title'],
        [[member] + [R6.r4(result['scores'][name]['members'][member])
                     for name in ('full', 'drop_t_title')] for member in R6.MEMBERS])
    p = result['purity']
    lines += ['', '## 群純度與大小', '',
        f"群數：{p['n_groups']}；至少兩首的群：{p['n_groups_at_least_two']}；其中歌曲數：{p['n_songs_at_least_two']}。",
        f"純群比例：{R6.r4(p['pure_group_fraction'])}；歌曲加權多數比例：{R6.r4(p['weighted_majority_share'])}。",
        f"所有匿名群大小分布（含未匹配單曲）：{result['group_size_distribution']}。", '',
        '## 事前預設值平滑模擬', '',
        f"預設值：`{B7.DEFAULT}`；每折每種抽樣 {B2.N_TARGETS} 個集合，seed=0。",
        '先平均每折目標，再等權平均五折；Δ 為 accuracy 差（平滑 − 未平滑）。',
        '逐首固定 round(0.25 × 折大小)，整位歌手允許最後一群超額；未匹配歌曲為單曲群。距離相等不算集合內。',
        '真實資料忠實度參考：valid 39.6%／test 45.6%（既有記錄）。', '']
    sim = result['simulation']
    rows = []
    for f in range(5):
        row = [f + 1]
        for scheme in SCHEMES:
            s = sim['schemes'][scheme]
            row += [R6.r4(s['folds'][f]['mean_target_size']), R6.r4(s['folds'][f]['mean_fidelity']),
                    R6.r4(s['configs'][B7.DEFAULT]['fold_means'][f])]
        rows.append(row)
    row = ['五折平均']
    for scheme in SCHEMES:
        s = sim['schemes'][scheme]
        row += [R6.r4(s['mean_target_size']), R6.r4(s['mean_fidelity']), R6.r4(s['configs'][B7.DEFAULT]['mean_delta'])]
    rows.append(row)
    lines += R6.table(['折', '整群大小', '整群忠實度', '整群 Δ', '逐首大小', '逐首忠實度', '逐首 Δ'], rows)
    lines += ['', '## 音訊 12 組設定（描述用）', '']
    lines += R6.table(['設定', '整群平均 Δ', '整群正增益折數', '逐首平均 Δ', '逐首正增益折數'],
        [[c['name']] + [value for scheme in SCHEMES for value in
          (R6.r4(sim['schemes'][scheme]['configs'][c['name']]['mean_delta']),
           str(sim['schemes'][scheme]['configs'][c['name']]['positive_folds']) + '/5')]
         for c in sim['grid']])
    d = sim['decision']
    lines += ['', f"H8-b：{d['overall']}",
        f"整群至少四折為正且平均 ≥ 0.005：{d['H7b-1']}；整群大於逐首至少四折：{d['H7b-2']}。",
        '若忠實度與真實參考相差甚遠，結論只能是「沒有得到 train 的支持」；預註冊未訂距離門檻，不另加數值判定。', '',
        f"折大小：{result['fold_sizes']}；d0：{result['d0']}。",
        f"時間（UTC）：{result['timestamp']}", f"預註冊 sha256：`{result['prereg_sha256']}`",
        f"round8.py sha256：`{result['script_sha256']}`",
        f"round8_match.py sha256：`{result['match_script_sha256']}`", '']
    return '\n'.join(lines)


def run():
    with R6.block_label_files(('valid_labels.csv', 'test_labels.csv')):
        for path in (R6.PATHS.cache, R6.PATHS.out, ROOT/'outputs'):
            require(Path(path).resolve().is_relative_to(ROOT), 'writes must stay inside this worktree')
        for filename in ('round8_log.txt', 'round8_results.json', 'round8_summary.md',
                         'round8_results.json.tmp', 'round8_summary.md.tmp'):
            require((ROOT/'outputs'/filename).resolve().is_relative_to(ROOT),
                    'output file must stay inside this worktree')
        with R6.logging_to(ROOT/'outputs'/'round8_log.txt'):
            R6.log('round8: 外部資訊只用於 train 分組；主路線模型不變')
            bundle = R6.load_bundle()
            y = bundle['y']
            match_path = ROOT/'outputs'/'round8_match.json'
            require(match_path.is_file(), 'round8_match.json is required; run the standalone matcher first')
            m = json.loads(match_path.read_text(encoding='utf-8'))
            require(m['prereg_sha256'] == R6.sha256(PREREG) and
                    m['script_sha256'] == R6.sha256(SCRIPT.parent/'round8_match.py'), 'stale match provenance')
            gid = read_groups(bundle['train_df'], m)
            global TAG
            TAG = cache_tag(m['groups_sha256'])
            R6.log(f'round8: cache tag r6{TAG}_*')
            require(len(np.unique(gid)) >= 5, 'GroupKFold requires at least five groups')
            rate_ok = m['match_rate'] >= .80
            pure = m['purity']['pure_artist_fraction']
            require(m['thresholds'] == {'match_rate_ge_080': rate_ok,
                    'pure_artist_fraction_ge_098': pure is not None and pure >= .98}, 'inconsistent match thresholds')
            if not rate_ok:
                R6.log('受限：比對率低於 80%，仍繼續診斷')
            if not m['thresholds']['pure_artist_fraction_ge_098']:
                R6.log('純度警示：未達 98% 或無法評估')
            # All thirteen random-CV references must exist before any training.
            previous = json.loads((ROOT/'outputs'/'round6_train.json').read_text(encoding='utf-8'))
            random_cv = {name: float(previous['configs'][name]['stack_mean']) for name in R6.CONFIGS}
            require(all(np.isfinite(v) and 0 <= v <= 1 for v in random_cv.values()), 'invalid random CV reference')
            corr_dropped = R6.corr95_drop(bundle['train_df'])
            specs = {name: R6.spec_for(name, corr_dropped) for name in R6.CONFIGS}
            names = {name: cache_names(specs[name]) for name in R6.CONFIGS}
            for values in names.values():
                for name in values:
                    path = R6.cache_path(name)
                    for target in (path, path.with_name(path.stem + '_writing.npz')):
                        require(target.resolve().is_relative_to(ROOT), 'cache file must stay inside this worktree')
            missing = sorted({n for values in names.values() for n in values if not R6.cache_path(n).is_file()})
            require(T.DEVICE == 'cuda' or not missing,
                    'round8 requires CUDA unless all ag member caches exist; missing: ' + ', '.join(missing))
            folds = [list(GroupKFold(5).split(np.zeros(len(y)), y, gid))]
            scores, full_P = {}, None
            for name in R6.CONFIGS:
                R6.log(f'round8: 訓練／讀取 {name} 的 ag 成員')
                try:
                    feats = R6.build_features(bundle['train_df'], bundle['held'], specs[name])
                    cache_names(specs[name])
                    members = R6.train_members(specs[name], feats, y, folds, tag=TAG, n_repeats=1)
                    oofs = [members[member][0][0] for member in R6.MEMBERS]
                    P = cross_val_predict(LogisticRegression(C=.05, max_iter=5000, class_weight='balanced'),
                        T.stack_features(oofs), y, groups=gid, cv=GroupKFold(5), method='predict_proba')
                    score = float(T.balanced_acc(y, P))
                    scores[name] = {'grouped_cv': score,
                        'members': {member: float(T.balanced_acc(y, members[member][0][0])) for member in R6.MEMBERS}}
                    if name == 'full':
                        full_P = P
                    R6.log(f"{name}: balanced accuracy={score:.6f}; Δ full={score - scores['full']['grouped_cv']:+.6f}")
                    del members, oofs, feats
                finally:
                    R6.free_gpu()
            spaces = B7.features(())['train']
            ids = pd.read_csv(B7.R7.PATHS.data/'train_features.csv', usecols=['trackID']).trackID.to_numpy()
            check_order(ids, bundle['train_df'].trackID.to_numpy())
            require(len(spaces['audio']) == len(y), 'B7 audio rows differ from bundle train')
            d0 = B7.train_scales(spaces)
            test_folds = [test for _, test in GroupKFold(5).split(np.zeros(len(y)), y, gid)]
            R6.log('round8: 開始五折歌手抽樣平滑模擬')
            simulation = C7.simulate(full_P, y, spaces['audio'], gid, test_folds, d0,
                                     B2.N_TARGETS, np.random.default_rng(0))
            deltas = {}
            for name in R6.CONFIGS:
                rd = random_cv[name] - random_cv['full']
                gd = scores[name]['grouped_cv'] - scores['full']['grouped_cv']
                deltas[name] = {'random': rd, 'grouped': gd, 'flag': p2_flag(rd, gd)}
            sizes = np.unique(gid, return_counts=True)[1]
            result = {'stage': 'round8', 'timestamp': datetime.now(timezone.utc).isoformat(),
                'external_information_train_grouping_only': True, 'heldout_labels_read': False,
                'main_track_unchanged': True, 'prereg_sha256': R6.sha256(PREREG),
                'script_sha256': R6.sha256(SCRIPT), 'match_script_sha256': R6.sha256(SCRIPT.parent/'round8_match.py'),
                'match': m, 'limited': not rate_ok, 'classes': bundle['classes'], 'n_train': len(y), 'seed': 0,
                'fold_sizes': [len(idx) for idx in test_folds], 'd0': d0, 'cache_names': names,
                'corr95_dropped': corr_dropped, 'references': REFERENCES, 'random_cv': random_cv,
                'fidelity_reference': C7.FIDELITY_REFERENCE, 'scores': scores, 'deltas': deltas,
                'p1_verdict': C7.p1_verdict(scores['full']['grouped_cv']), 'purity': C7.purity(y, gid),
                'group_size_distribution': {'min': int(sizes.min()), 'median': float(np.median(sizes)),
                    'mean': float(sizes.mean()), 'max': int(sizes.max())}, 'simulation': simulation}
            R6.replace_file(ROOT/'outputs'/'round8_results.json', R6.to_json(result) + '\n')
            R6.replace_file(ROOT/'outputs'/'round8_summary.md', render_summary(result))
            R6.log('round8 完成：P8-1 ' + result['p1_verdict'] + '；H8-b ' + simulation['decision']['overall'])
            return result


def selftest():
    for rd, gd, expected in ((-.01, .005, '由負轉正'), (-.01, .00499, ''),
            (.01, .001, '仍為正'), (0., .01, ''), (.01, 0., ''), (-.01, -.01, '')):
        assert p2_flag(rd, gd) == expected, 'P8-2 boundary'
    guard_cache_name('r6ag_text_lr_example_r0')
    for bad in ('r6fg_text_lr_example_r0', '../r6ag_bad', 'r6ag_a/b', 'r6ag_a\\b'):
        try:
            guard_cache_name(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('cache guard accepted invalid name')
    for name in R6.CONFIGS:
        assert all(n.startswith('r6ag_0123abcd_') for n in cache_names(R6.spec_for(name, []), cache_tag('0123abcd' + '0' * 56)))
    check_order([1, 2, 3], [1, 2, 3])
    # The check used immediately after reading a groups CSV rejects shuffled rows.
    shuffled = pd.DataFrame({'trackID': [2, 1, 3], 'group': [0, 1, 2], 'matched': [1, 1, 0]})
    try:
        check_order(shuffled.trackID.to_numpy(), np.array([1, 2, 3]))
    except ValueError:
        pass
    else:
        raise AssertionError('shuffled groups accepted')
    print('SELFTEST OK', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('selftest', 'run'))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    {'selftest': selftest, 'run': run}[args.command]()


if __name__ == '__main__':
    main()
