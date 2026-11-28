"""Label-free metadata matching for the preregistered train-only diagnostic.

Run with python -I round8_match.py --db ... or --selftest. No local imports.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
PREREG = ROOT / 'docs' / 'preregistration_round8.md'
DATA = ROOT / 'data'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inside(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), 'path must stay inside this worktree')
    return path


def read_allowed(path):
    """The only CSV input entry point; resolve symlinks before checking."""
    path = Path(path).resolve()
    allowed = {DATA / 'train_features.csv': ['trackID', 'title', 'duration'],
               DATA / 'train_labels.csv': ['trackID', 'genre']}
    require(path in allowed, 'train-only allow-list refused file')
    # Preserve literal song titles such as "NA" and empty titles as strings.
    # Titles stay literal strings ("NA", ""); every other column is parsed normally.
    frame = pd.read_csv(path, usecols=allowed[path], encoding='utf-8', dtype={'title': str, 'genre': str},
                        keep_default_na=False, na_values={'trackID': [''], 'duration': ['']})
    if 'duration' in frame:
        frame['duration'] = pd.to_numeric(frame['duration'], errors='coerce').astype(float)
    return frame


def schema_and_rows(db):
    db = Path(db).resolve()  # resolve first: a link named track_metadata.db must not pass the check
    require(db.name == 'track_metadata.db', 'only track_metadata.db is permitted')
    # closing(): sqlite3's own context manager commits but leaves the file handle open (Windows locks it).
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name").fetchall()
        schema = {}
        for (name,) in tables:
            quoted = '"' + name.replace('"', '""') + '"'
            schema[name] = [r[1] for r in conn.execute('PRAGMA table_info(' + quoted + ')')]
        # Inspect the complete schema before reading any song values.
        for name, columns in schema.items():
            require(not any(word in item.casefold() for item in [name, *columns]
                            for word in ('genre', 'tag', 'term')),
                    'forbidden genre/tag/term table or column in metadata schema')
        require('songs' in schema and {'title', 'duration', 'artist_id'} <= set(schema['songs']),
                'metadata requires songs(title, duration, artist_id)')
        rows = conn.execute('SELECT title, duration, artist_id FROM songs').fetchall()
    return schema, rows


def normalise(title):
    return ' '.join(title.casefold().split())


def match(train, rows):
    exact, normal = defaultdict(list), defaultdict(list)
    for title, duration, artist in rows:
        if not isinstance(title, str):
            continue
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(duration):
            continue
        entry = (duration, artist)
        exact[title.strip()].append(entry)
        normal[normalise(title)].append(entry)
    artists, passes = [], []
    for title, duration in train[['title', 'duration']].itertuples(index=False, name=None):
        require(isinstance(title, str) and isinstance(duration, float) and math.isfinite(duration),
                'invalid train title/duration')
        candidates = [a for d, a in exact.get(title.strip(), ()) if abs(d - duration) < .01]
        kind = 'exact'
        if not candidates:
            candidates = [a for d, a in normal.get(normalise(title), ()) if abs(d - duration) < .01]
            kind = 'normalised'
        unique = set(candidates)
        if len(unique) == 1 and next(iter(unique)) not in (None, ''):
            artists.append(next(iter(unique)))
            passes.append(kind)
        else:
            artists.append(None)
            passes.append('ambiguous' if len(unique) > 1 else 'not_found')
    codes = {}
    for artist in artists:
        if artist is not None and artist not in codes:
            codes[artist] = len(codes)
    next_code = len(codes)
    groups = []
    for artist in artists:
        if artist is None:
            groups.append(next_code)
            next_code += 1
        else:
            groups.append(codes[artist])
    frame = pd.DataFrame({'trackID': train.trackID, 'group': groups,
                          'matched': [int(a is not None) for a in artists]})
    return frame, passes


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute(db, data, out):
    global DATA
    DATA = inside(data)
    out = inside(out)
    schema, rows = schema_and_rows(db)
    train = read_allowed(DATA / 'train_features.csv')
    require(len(train) > 0 and train.trackID.notna().all() and train.trackID.is_unique,
            'train trackIDs must be nonempty and unique')
    groups, passes = match(train, rows)
    labels = read_allowed(DATA / 'train_labels.csv')
    merged = groups.merge(labels, on='trackID', how='left', validate='one_to_one', indicator=True)
    require(len(labels) == len(train) and (merged['_merge'] == 'both').all()
            and merged.genre.notna().all() and merged.genre.ne('').all(),
            'train labels do not align one_to_one')
    matched = merged[merged.matched == 1]
    sizes = matched.groupby('group').size()
    eligible = sizes[sizes >= 2].index
    counts = matched[matched.group.isin(eligible)].groupby(['group', 'genre']).size()
    majorities = counts.groupby(level=0).max()
    pure = float((majorities == sizes.loc[eligible]).mean()) if len(eligible) else None
    weighted = float(majorities.sum() / sizes.loc[eligible].sum()) if len(eligible) else None
    rate = float(len(matched) / len(train))
    result = {'schema': schema, 'counts': {'train_songs': len(train),
              'matched_exact': passes.count('exact'), 'matched_normalised': passes.count('normalised'),
              'ambiguous': passes.count('ambiguous'), 'not_found': passes.count('not_found')},
              'match_rate': rate, 'number_of_artists': len(sizes),
              'songs_per_artist': {'min': int(sizes.min()) if len(sizes) else None,
                  'median': float(sizes.median()) if len(sizes) else None,
                  'mean': float(sizes.mean()) if len(sizes) else None,
                  'max': int(sizes.max()) if len(sizes) else None,
                  'share_matched_songs_from_artists_ge5': float(sizes[sizes >= 5].sum() / len(matched)) if len(matched) else None},
              'purity': {'n_artists_at_least_two': len(eligible),
                         'pure_artist_fraction': pure, 'weighted_majority_share': weighted},
              'thresholds': {'match_rate_ge_080': rate >= .80,
                             'pure_artist_fraction_ge_098': pure is not None and pure >= .98},
              'prereg_sha256': sha256(PREREG), 'script_sha256': sha256(__file__),
              'timestamp': datetime.now(timezone.utc).isoformat()}
    out.mkdir(parents=True, exist_ok=True)
    # Only anonymous codes leave memory; no metadata identifiers are serialized.
    groups.to_csv(inside(out / 'round8_train_groups.csv'), index=False)
    result['groups_sha256'] = sha256(out / 'round8_train_groups.csv')
    inside(out / 'round8_match.json').write_text(json.dumps(result, ensure_ascii=False,
        indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"Matched {len(matched)}/{len(train)} ({rate:.1%}); artists={len(sizes)}; purity={pure}", flush=True)
    return groups, result


def selftest():
    global DATA
    original = DATA
    try:
        with tempfile.TemporaryDirectory(prefix='round8_match_selftest_', dir=ROOT) as tmp:
            base = Path(tmp)
            data = base / 'data'
            data.mkdir()
            db = base / 'track_metadata.db'
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute('CREATE TABLE songs(title TEXT, duration REAL, artist_id TEXT)')
                conn.executemany('INSERT INTO songs VALUES (?, ?, ?)',
                    [(' Exact ', 10., 'a'), ('normal   title', 20., 'b'),
                     ('amb', 30., 'a'), ('amb', 30., 'b'), ('miss', 40., 'c'), ('Again', 50., 'a')])
            pd.DataFrame({'trackID': range(6), 'title': ['Exact', ' NORMAL title ', 'amb', 'miss', 'Again', 'none'],
                          'duration': [10., 20., 30., 41., 50., 60.]}).to_csv(data/'train_features.csv', index=False)
            pd.DataFrame({'trackID': range(6), 'genre': ['x', 'y', 'x', 'x', 'x', 'x']}).to_csv(data/'train_labels.csv', index=False)
            frame, result = execute(db, data, base/'out')
            assert frame.group.tolist() == [0, 1, 2, 3, 0, 4]
            assert frame.matched.tolist() == [1, 1, 0, 0, 1, 0]
            assert result['counts'] == {'train_songs': 6, 'matched_exact': 2,
                'matched_normalised': 1, 'ambiguous': 1, 'not_found': 2}
            assert list(pd.read_csv(base/'out'/'round8_train_groups.csv').columns) == ['trackID', 'group', 'matched']
            try:
                read_allowed(data/'valid_features.csv')
            except ValueError:
                pass
            else:
                raise AssertionError('allow-list failed')
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute('ALTER TABLE songs ADD COLUMN artist_terms TEXT')
            try:
                schema_and_rows(db)
            except ValueError as exc:
                assert 'forbidden' in str(exc)
            else:
                raise AssertionError('forbidden schema accepted')
    finally:
        DATA = original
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
