"""Build the artist- and recording-disjoint Round 18 holdout from MSD sources."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import csv
from decimal import Decimal
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata
import zipfile

import numpy as np
import pandas as pd

from round11 import sha256, split_tags
from round15 import OUT, ROOT, VECT
from round17 import METADATA

SOURCE = OUT / 'cache/external/round17_validation'
DATABASE = OUT / 'cache/external/msd_track_metadata/track_metadata.db'
PREREG = ROOT / 'docs/preregistration_round18.md'
GENRE_ARCHIVE = SOURCE / 'msd_genre_dataset.zip'
MARSYAS = SOURCE / 'msd-marsyas-timbral-v1.0.arff.gz'
DUPLICATES = SOURCE / 'msd_duplicates.txt'
LYRICS = [SOURCE / f'mxm_dataset_{split}.txt.zip' for split in ('train', 'test')]
FEATURES = SOURCE / 'round18_features.csv'
LABELS = SOURCE / 'round18_labels.csv'
MANIFEST = SOURCE / 'round18_manifest.json'
COVERAGE = OUT / 'round18_coverage.json'
EXPECTED_GENRES = {
    'classic pop and rock', 'dance and electronica', 'folk', 'jazz and blues',
    'metal', 'pop', 'punk', 'soul and reggae',
}
TRACK_PATTERN = re.compile(r'TR[A-Z0-9]{16}')
TONE_COLUMNS = [f'{stat}_timbre{i}' for stat in ('avg', 'var') for i in range(1, 13)]


def normal(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text or '').casefold()))


def fingerprint(values):
    return hashlib.sha256(','.join(format(float(v), '.7g') for v in values).encode('ascii')).digest()


def file_sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def group_duplicates(path):
    groups = defaultdict(set)
    group = 0
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('%'):
            group += 1
        elif group and not line.startswith('#'):
            for track in TRACK_PATTERN.findall(line):
                groups[track].add(group)
    if not groups:
        raise ValueError('MSD duplicate list has no track records')
    return groups


def official_genres():
    with zipfile.ZipFile(GENRE_ARCHIVE) as archive, archive.open('msd_genre_dataset.txt') as data:
        lines = (line.decode('utf-8', errors='replace').strip() for line in data)
        header = next(line[1:].split(',') for line in lines if line.startswith('%genre,'))
        for number, line in enumerate(lines, 1):
            if not line or line.startswith(('#', '%')):
                continue
            fields = line.split(',')
            if len(fields) != len(header):
                raise ValueError(f'invalid width in official genre row {number}')
            yield dict(zip(header, fields))


def original_songs():
    old_titles = defaultdict(list)
    old_fingerprints = defaultdict(list)
    for split in ('train', 'valid', 'test'):
        columns = ['title', 'tags', *METADATA, *VECT]
        old_path = ROOT / f'data/{split}_features.csv'
        frame = pd.read_csv(old_path, usecols=columns, keep_default_na=False)
        for row in frame[columns].itertuples(index=False, name=None):
            title, tags, tempo, loudness, duration, *audio = row
            signature = fingerprint(audio[24:])
            old_titles[normal(title)].append((float(duration), signature))
            if split == 'train':
                old_fingerprints[signature].append(
                    (np.array(audio[:24] + [tempo, loudness, duration], dtype=float), set(split_tags(tags)))
                )
            else:
                old_fingerprints.setdefault(signature, [])
    return old_titles, old_fingerprints


def local_identities(wanted, old_titles):
    catalog, possible = {}, defaultdict(set)
    numeric_key = normal('1.01E+15')
    with closing(sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        query = 'SELECT track_id,title,duration,song_id,artist_id,artist_mbid,artist_name,shs_work FROM songs'
        for track, title, duration, *identity in db.execute(query):
            key = normal(title)
            matches = []
            if duration is not None and math.isfinite(duration):
                matches.extend(sig for d, sig in old_titles.get(key, ()) if abs(duration - d) <= 2)
                # Restore the one numeric title that was stored in scientific notation.
                if (numeric_key in old_titles and re.fullmatch(r'\d{16}', title or '')
                        and format(Decimal(title), '.2E') == '1.01E+15'):
                    matches.extend(sig for d, sig in old_titles[numeric_key] if abs(duration - d) < .01)
            for signature in matches:
                possible[signature].add(track)
            if track in wanted or matches:
                catalog[track] = tuple(identity)
    return catalog, possible


def read_marsyas(wanted):
    features = {}
    with gzip.open(MARSYAS, 'rb') as source:
        for line in source:
            if line.strip().lower() == b'@data':
                break
        else:
            raise ValueError('Marsyas file has no data marker')
        for raw in source:
            fields, separator, track = raw.rstrip().rpartition(b',')
            if not separator:
                continue
            track = track.strip(b' "\x27').decode('ascii')
            if track in wanted:
                values = np.fromstring(fields.decode('ascii'), sep=',')
                if len(values) != 124 or not np.isfinite(values).all():
                    raise ValueError('invalid Marsyas feature row in the selected source')
                if track in features:
                    raise ValueError('duplicate Marsyas track ID in the selected source')
                features[track] = (values, fingerprint(values))
    return features


def load_lyrics(wanted):
    words, tags = None, {}
    for path in LYRICS:
        with zipfile.ZipFile(path) as archive, archive.open(path.name.removesuffix('.zip')) as data:
            for raw in data:
                if raw.startswith(b'%'):
                    vocabulary = raw[1:].rstrip(b'\r\n').decode('utf-8').split(',')
                    if words is not None and words != vocabulary:
                        raise ValueError('musiXmatch vocabularies differ across archives')
                    words = vocabulary
                elif raw and not raw.startswith(b'#'):
                    track, _, counts = raw.partition(b',')
                    track = track.decode('ascii')
                    if track not in wanted:
                        continue
                    if not words or track in tags:
                        raise ValueError('musiXmatch has missing vocabulary or repeated track')
                    active = sorted({int(pair.split(b':', 1)[0]) - 1
                                     for pair in counts.strip().split(b',')[1:] if pair})
                    if not all(0 <= i < len(words) for i in active):
                        raise ValueError('musiXmatch word index out of range')
                    tags[track] = ', '.join(words[i] for i in active)
    return tags


def identity_keys(track, identity, groups, signature):
    song, artist, mbid, name, work = identity
    keys = {('track', track), ('artist', artist), ('artist_name', normal(name)),
            ('song', song), ('mbid', mbid), ('work', work), ('fingerprint', signature)}
    keys.update(('duplicate', g) for g in groups.get(track, ()))
    return {(kind, value) for kind, value in keys if value not in ('', None, -1, 0)}


def prepare():
    if any(path.exists() for path in (FEATURES, LABELS, MANIFEST, COVERAGE)):
        raise SystemExit('Round 18 holdout artifacts already exist')
    genres = {}
    for row in official_genres():
        if row['genre'] in EXPECTED_GENRES:
            track = row['track_id']
            if track in genres or not TRACK_PATTERN.fullmatch(track):
                raise ValueError('genre archive has an invalid or repeated track ID')
            genres[track] = row
    numbers = {track: np.array([row[name] for name in (*TONE_COLUMNS, *METADATA)], dtype=float)
               for track, row in genres.items()}
    wanted = set(genres)
    old_titles, old_fingerprints = original_songs()
    catalog, possible = local_identities(wanted, old_titles)
    marsyas = read_marsyas(wanted | set().union(*possible.values()))
    print(f'Loaded {len(marsyas)} relevant Marsyas feature rows', flush=True)
    data_tags = load_lyrics(wanted & marsyas.keys())
    print(f'Loaded {len(data_tags)} lyrics records overlapping the audio source', flush=True)
    duplicates = group_duplicates(DUPLICATES)
    by_signature = set(track for track, (_, sig) in marsyas.items()
                       if sig in old_fingerprints and track in catalog)
    matched_signatures = {marsyas[track][1] for track in by_signature}
    unresolved = old_fingerprints.keys() - matched_signatures
    if any(not possible[sig] for sig in unresolved):
        raise ValueError('an existing song has neither a numerical nor a title-duration match')
    old_tracks = by_signature | set().union(*(possible[sig] for sig in unresolved))
    exclude = set().union(*(identity_keys(
        track, catalog[track], duplicates, marsyas[track][1] if track in marsyas else None
    ) for track in old_tracks))
    exclude.update(('fingerprint', sig) for sig in old_fingerprints)
    validated, same_numeric, same_tags = 0, 0, 0
    tag_similarity = []
    for track in sorted(by_signature & data_tags.keys() & genres.keys()):
        examples = old_fingerprints[marsyas[track][1]]
        matching = [tags for numeric, tags in examples
                    if np.allclose(numeric, numbers[track], rtol=2e-5, atol=2e-5)]
        if examples:
            validated += 1
            same_numeric += bool(matching)
        if matching:
            words = set(split_tags(data_tags[track]))
            same_tags += any(tags == words for tags in matching)
            tag_similarity.append(max(len(tags & words) / len(tags | words) if tags or words else 1.0
                                      for tags in matching))
    print('Known train crosswalk', validated, same_numeric, same_tags, flush=True)
    if not (validated and same_numeric and same_tags):
        raise ValueError('could not verify reconstructed inputs on existing training songs')

    recording_kinds = {'track', 'song', 'work', 'fingerprint', 'duplicate'}
    audio_covered = wanted & catalog.keys() & marsyas.keys()
    covered = audio_covered & data_tags.keys()
    retained, overlap_excluded, within_duplicate = [], 0, 0
    seen, retained_keys, artist_codes = set(), set(), {}
    counts = {genre: 0 for genre in sorted(EXPECTED_GENRES)}
    artists_by_genre = defaultdict(set)
    audio_only_nonoverlap = Counter()
    for track in sorted(audio_covered):
        genre = genres[track]['genre']
        identity = catalog[track]
        values, sig = marsyas[track]
        if not identity[1] or not identity[3] or not np.isfinite(numbers[track]).all():
            continue
        keys = identity_keys(track, identity, duplicates, sig)
        if keys & exclude:
            overlap_excluded += track in data_tags
            continue
        audio_only_nonoverlap[genre] += 1
        if track not in data_tags:
            continue
        recording = {pair for pair in keys if pair[0] in recording_kinds}
        if recording & seen:
            within_duplicate += 1
            continue
        seen.update(recording)
        retained_keys.update(keys)
        artist = ('mbid', identity[2]) if identity[2] else ('artist', identity[1])
        group = artist_codes.setdefault(artist, len(artist_codes))
        counts[genre] += 1
        artists_by_genre[genre].add(group)
        tone, meta = numbers[track][:24], numbers[track][24:]
        retained.append((group, data_tags[track], genre, [*tone, *values, *meta]))
    if retained_keys & exclude:
        raise ValueError('the independent cohort overlaps an existing split')
    sources = [PREREG, Path(__file__), GENRE_ARCHIVE, MARSYAS, DUPLICATES, DATABASE, *LYRICS,
               *(ROOT / f'data/{split}_features.csv' for split in ('train', 'valid', 'test'))]
    before = Counter(genres[track]['genre'] for track in covered)
    result = {
        'sources_sha256': {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in sources},
        'source_eight_genre_songs': len(genres),
        'fully_covered_before_exclusions': len(covered),
        'known_train_crosswalk': {
            'n': validated, 'numeric_match': same_numeric, 'tags_match': same_tags,
            'tags_mean_jaccard': float(np.mean(tag_similarity)),
        },
        'cross_boundary_excluded': overlap_excluded,
        'existing_catalog_track_candidates': len(old_tracks),
        'old_signatures_matched_directly': len(matched_signatures),
        'old_signatures_with_catalog_fallback': len(unresolved),
        'audited_overlap_count': len(retained_keys & exclude),
        'within_cohort_duplicate_excluded': within_duplicate,
        'songs': len(retained),
        'artists': len(artist_codes),
        'songs_per_genre': counts,
        'artists_per_genre': {genre: len(artists_by_genre[genre]) for genre in counts},
        'complete_before_exclusion_per_genre': {genre: before[genre] for genre in counts},
        'audio_metadata_nonoverlap_per_genre_before_requiring_lyrics_or_within_cohort_dedup': {
            genre: audio_only_nonoverlap[genre] for genre in counts
        },
        'coverage_passed': all(counts.values()),
    }
    if not result['coverage_passed']:
        with COVERAGE.open('x', encoding='utf-8') as f:
            f.write(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: v for k, v in result.items() if 'sha256' not in k}, indent=2), flush=True)
        raise SystemExit('Round 18 stopped at coverage: the cohort does not cover all eight genres')
    with FEATURES.open('x', encoding='utf-8', newline='') as fx, LABELS.open(
        'x', encoding='utf-8', newline=''
    ) as fy:
        features, labels = csv.writer(fx, lineterminator='\n'), csv.writer(fy, lineterminator='\n')
        features.writerow(('trackID', 'group', 'tags', *VECT, *METADATA))
        labels.writerow(('trackID', 'genre'))
        for row, (group, tags, genre, values) in enumerate(retained):
            features.writerow((row, group, tags, *values))
            labels.writerow((row, genre))
    result.update(features_sha256=sha256(FEATURES), labels_sha256=sha256(LABELS))
    with MANIFEST.open('x', encoding='utf-8') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if 'sha256' not in k}, indent=2), flush=True)


if __name__ == '__main__':
    prepare()
