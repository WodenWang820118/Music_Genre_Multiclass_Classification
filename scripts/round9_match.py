"""Label-free, isolated metadata matcher for round 9 (stdlib and pandas only)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
SPLITS = ('train', 'valid', 'test')
PREREG = ROOT / 'docs/preregistration_round9.md'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inside(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), 'path must stay inside this worktree')
    return path


def read_allowed(path, data=None):
    data = inside(ROOT / 'data' if data is None else data)
    path = Path(path).resolve()
    allowed = {data / f'{s}_features.csv' for s in SPLITS}
    require(path in allowed, 'feature-only allow-list refused file')
    frame = pd.read_csv(path, usecols=['trackID', 'title', 'duration'],
                        encoding='utf-8', dtype={'trackID': str, 'title': str},
                        keep_default_na=False)
    frame['duration'] = pd.to_numeric(frame.duration, errors='coerce').astype(float)
    require(len(frame) > 0 and frame.trackID.ne('').all() and frame.trackID.is_unique,
            'trackIDs must be nonempty and unique within split')
    return frame


def schema_and_rows(db):
    db = Path(db).resolve()
    require(db.name == 'track_metadata.db', 'only track_metadata.db is permitted')
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
        objects = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name").fetchall()
        schema = {}
        for (name,) in objects:
            quoted = '"' + name.replace('"', '""') + '"'
            schema[name] = [r[1] for r in conn.execute('PRAGMA table_info(' + quoted + ')')]
        for name, columns in schema.items():
            require(not any(word in item.casefold() for item in [name, *columns]
                            for word in ('genre', 'tag', 'term')),
                    'forbidden genre/tag/term table, view or column')
        require('songs' in schema and {'title', 'duration', 'artist_id'} <= set(schema['songs']),
                'metadata requires songs(title, duration, artist_id)')
        rows = conn.execute('SELECT title, duration, artist_id FROM songs').fetchall()
    return schema, rows


def normalise(title):
    return ' '.join(title.casefold().split())


def match(frames, rows):
    exact, normal = defaultdict(list), defaultdict(list)
    for title, duration, artist in rows:
        if not isinstance(title, str):
            continue
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration):
            exact[title.strip()].append((duration, artist))
            normal[normalise(title)].append((duration, artist))
    artists, passes = {}, {}
    for s in SPLITS:
        artists[s], passes[s] = [], []
        for title, duration in frames[s][['title', 'duration']].itertuples(index=False, name=None):
            require(isinstance(title, str) and math.isfinite(duration), 'invalid title/duration')
            candidates = [a for d, a in exact.get(title.strip(), ()) if abs(d-duration) < .01]
            kind = 'exact'
            if not candidates:
                candidates = [a for d, a in normal.get(normalise(title), ()) if abs(d-duration) < .01]
                kind = 'normalised'
            unique = set(candidates)
            found = len(unique) == 1 and next(iter(unique)) not in (None, '')
            artists[s].append(next(iter(unique)) if found else None)
            passes[s].append(kind if found else ('ambiguous' if len(unique) > 1 else 'not_found'))
    codes = {}
    for a in artists['train']:
        if a is not None and a not in codes:
            codes[a] = len(codes)
    next_code, records = len(codes), []
    for s in SPLITS:
        for track, a in zip(frames[s].trackID, artists[s]):
            if a is None:
                group, next_code = next_code, next_code + 1
            else:
                if a not in codes:
                    codes[a], next_code = next_code, next_code + 1
                group = codes[a]
            records.append((s, track, group, int(a is not None)))
    return pd.DataFrame(records, columns=['split', 'trackID', 'group', 'matched']), passes


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_round8(groups, path):
    if path.exists():
        old = pd.read_csv(path, dtype={'trackID': str}, keep_default_na=False)
        columns = ['trackID', 'group', 'matched']
        require(set(columns) <= set(old.columns), 'invalid round-8 columns')
        train = groups.loc[groups.split == 'train', columns].reset_index(drop=True)
        require(old[columns].reset_index(drop=True).equals(train), 'round-8 train consistency check failed')


def execute(db, data, out):
    data, out = inside(data), inside(out)
    schema, rows = schema_and_rows(db)
    frames = {s: read_allowed(data / f'{s}_features.csv', data) for s in SPLITS}
    groups, passes = match(frames, rows)
    check_round8(groups, out / 'round8_train_groups.csv')
    counts = {}
    for s in SPLITS:
        p = passes[s]
        counts[s] = {'songs': len(p), 'matched_exact': p.count('exact'),
                     'matched_normalised': p.count('normalised'),
                     'ambiguous': p.count('ambiguous'), 'not_found': p.count('not_found'),
                     'match_rate': sum(k in ('exact', 'normalised') for k in p) / len(p)}
    out.mkdir(parents=True, exist_ok=True)
    groups_path = inside(out / 'round9_groups.csv')
    groups.to_csv(groups_path, index=False)
    result = {'schema': schema, 'counts': counts, 'groups_sha256': sha256(groups_path),
              'prereg_sha256': sha256(PREREG), 'script_sha256': sha256(__file__),
              'timestamp': datetime.now(timezone.utc).isoformat()}
    inside(out / 'round9_match.json').write_text(json.dumps(result, ensure_ascii=False,
        indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for s, c in counts.items():
        print(f"{s}: matched {c['matched_exact'] + c['matched_normalised']}/{c['songs']} ({c['match_rate']:.1%})", flush=True)
    return groups, result


def refuses(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('expected refusal')


def selftest():
    with tempfile.TemporaryDirectory(prefix='round9_match_selftest_', dir=ROOT) as temporary:
        base = Path(temporary)
        data, out = base / 'data', base / 'outputs'
        data.mkdir()
        db = base / 'track_metadata.db'
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('CREATE TABLE songs(title TEXT, duration REAL, artist_id TEXT)')
            conn.executemany('INSERT INTO songs VALUES (?, ?, ?)',
                [(' Exact ', 10., 'a'), ('normal   title', 20., 'b'),
                 ('amb', 30., 'a'), ('amb', 30., 'b'), ('miss', 40., 'c'), ('only valid', 70., 'v')])
        for s, titles, durations in [('train', ['Exact', ' NORMAL title ', 'amb', 'miss'], [10., 20., 30., 41.]),
                                     ('valid', ['none', 'only valid'], [1., 70.]),
                                     ('test', ['Exact', 'only valid'], [10., 70.])]:
            pd.DataFrame({'trackID': [s+str(i) for i in range(len(titles))],
                          'title': titles, 'duration': durations}).to_csv(data/f'{s}_features.csv', index=False)
        frame, result = execute(db, data, out)
        # train: artists a, b -> 0, 1; its two unmatched songs -> 2, 3 (round 8's numbering);
        # valid: unmatched -> 4, new artist v -> 5; test: artist a -> 0, artist v -> 5
        assert frame.group.tolist() == [0, 1, 2, 3, 4, 5, 0, 5]
        assert frame.matched.tolist() == [1, 1, 0, 0, 0, 1, 1, 1]
        assert result['counts']['train']['ambiguous'] == 1
        assert result['counts']['train']['not_found'] == 1
        assert result['counts']['train']['matched_normalised'] == 1
        assert list(pd.read_csv(out/'round9_groups.csv').columns) == ['split', 'trackID', 'group', 'matched']
        refuses(lambda: read_allowed(data/'train_labels.csv', data))
        old = frame.loc[frame.split == 'train', ['trackID', 'group', 'matched']].copy()
        old.to_csv(out/'round8_train_groups.csv', index=False)
        execute(db, data, out)
        old.loc[0, 'group'] = 99
        old.to_csv(out/'round8_train_groups.csv', index=False)
        refuses(lambda: execute(db, data, out))
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('ALTER TABLE songs ADD COLUMN artist_terms TEXT')
        refuses(lambda: schema_and_rows(db))
    print('SELFTEST OK', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--out', type=Path, default=ROOT/'outputs')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
    else:
        if args.db is None:
            parser.error('--db is required unless --selftest is given')
        execute(args.db, args.data, args.out)


if __name__ == '__main__':
    main()
