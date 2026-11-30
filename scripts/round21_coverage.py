"""Audit new-cohort coverage from the original labels and public alternatives."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import zipfile

from round18_prepare import (
    DATABASE, DUPLICATES, EXPECTED_GENRES, METADATA, ROOT, SOURCE, TONE_COLUMNS,
    TRACK_PATTERN, file_sha256, group_duplicates, identity_keys, load_lyrics,
    local_identities, official_genres, original_songs, read_marsyas,
)
from round18_recording_coverage import RECORDING_KEYS
from round19 import MANIFEST as AUDIO_MANIFEST


RESULT = ROOT / 'outputs/round21_coverage.json'
ARTIST_TERMS = SOURCE / 'artist_term.db'
TAGTRAUM = SOURCE / 'msd_tagtraum_cd2c.cls.zip'
LAKH = SOURCE / 'lakh_match_scores.json'
AUTHOR_SCRIPT = SOURCE / 'msd_create_genre_dataset.py.txt'
REGISTRATION = ROOT / 'docs/preregistration_round21.md'
# Loose lexical correspondence for measuring candidate coverage and label drift.
CD2C_MAP = {'Rock': 'classic pop and rock', 'Electronic': 'dance and electronica',
            'Folk': 'folk', 'Jazz': 'jazz and blues', 'Blues': 'jazz and blues',
            'Metal': 'metal', 'Pop': 'pop', 'Punk': 'punk',
            'RnB': 'soul and reggae', 'Reggae': 'soul and reggae'}


def tagtraum_rows():
    with zipfile.ZipFile(TAGTRAUM) as archive, archive.open('msd_tagtraum_cd2c.cls') as contents:
        for raw in contents:
            line = raw.decode('utf-8').strip()
            if not line.startswith('TR'):
                continue
            track, label = line.split('\t')
            if not TRACK_PATTERN.fullmatch(track):
                raise ValueError('invalid Tagtraum track ID')
            yield track, label


def reproduce_author_labels():
    """Replay the publisher's safe-artist rule against the full MSD catalog."""
    with closing(sqlite3.connect(ARTIST_TERMS.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT mbtag,COUNT(artist_id) FROM artist_mbtag GROUP BY mbtag').fetchall()
        top50 = {tag for tag, _ in sorted(rows, key=lambda row: row[1], reverse=True)[:50]}
        if not EXPECTED_GENRES <= top50:
            raise ValueError('expected genres missing in the author tag snapshot')
        by_artist = defaultdict(set)
        for artist, tag in db.execute('SELECT artist_id,mbtag FROM artist_mbtag'):
            if tag in top50:
                by_artist[artist].add(tag)
    safe = {artist: next(iter(tags)) for artist, tags in by_artist.items()
            if len(tags) == 1 and tags <= EXPECTED_GENRES}
    with closing(sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        return {track: safe[artist] for track, artist in db.execute('SELECT track_id,artist_id FROM songs')
                if artist in safe}


def artist_key(identity):
    return ('mbid', identity[2]) if identity[2] else ('artist', identity[1])


def counts(tracks, classes, catalog):
    songs = Counter()
    artists = defaultdict(set)
    for track in tracks:
        genre = classes[track]
        songs[genre] += 1
        artists[genre].add(artist_key(catalog[track]))
    return {genre: {'songs': songs[genre], 'artists': len(artists[genre])} for genre in sorted(EXPECTED_GENRES)}


def audit():
    prior = json.loads(AUDIO_MANIFEST.read_text(encoding='utf-8'))
    for path, digest in prior['sources_sha256'].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError(f'Round 19 source changed: {path}')
    raw = {row['track_id']: row for row in official_genres() if row['genre'] in EXPECTED_GENRES}
    official = {track: row['genre'] for track, row in raw.items()}
    regenerated = reproduce_author_labels()
    omitted = {track: label for track, label in regenerated.items() if track not in official}
    changed = sum(label != regenerated.get(track) for track, label in official.items())
    print(f'Author rule replayed. {len(omitted)} tracks beyond archive, {changed} archive rows differ.', flush=True)
    alternative_labels = dict(tagtraum_rows())
    mapped = {track: CD2C_MAP[label] for track, label in alternative_labels.items() if label in CD2C_MAP}
    lakh = set(json.loads(LAKH.read_text(encoding='utf-8')))
    if not all(TRACK_PATTERN.fullmatch(track) for track in lakh):
        raise ValueError('invalid track keys in Lakh metadata index')
    potential = mapped.keys() | omitted.keys()
    lyrics = load_lyrics(potential)
    original_scope = set(raw)
    old_titles, old_fingerprints = original_songs()
    wanted = original_scope | lyrics.keys()
    catalog, fallback = local_identities(wanted, old_titles)
    reference_scope = original_scope | set().union(*fallback.values())
    audio = read_marsyas(wanted | reference_scope)
    duplicates = group_duplicates(DUPLICATES)

    def keys(track):
        return identity_keys(track, catalog[track], duplicates, audio[track][1])

    old_tracks = {track for track in reference_scope & audio.keys() & catalog.keys()
                  if audio[track][1] in old_fingerprints}
    if {audio[track][1] for track in old_tracks} != set(old_fingerprints):
        raise ValueError('old split recording fingerprints could not be reconstructed')
    excluded = set().union(*(keys(track) for track in old_tracks))
    excluded.update(('fingerprint', sig) for sig in old_fingerprints)
    round19, round19_keys, recordings = [], set(), set()
    for track in sorted(original_scope & audio.keys() & catalog.keys()):
        identity = catalog[track]
        track_keys = keys(track)
        recording = {pair for pair in track_keys if pair[0] in RECORDING_KEYS}
        if (not identity[1] or not identity[3] or track_keys & excluded or recording & recordings
                or not all(math.isfinite(float(raw[track][name])) for name in (*TONE_COLUMNS, *METADATA))):
            continue
        round19.append(track)
        round19_keys.update(track_keys)
        recordings.update(recording)
    round19_counts = counts(round19, official, catalog)
    if (len(round19) != prior['songs'] or len({artist_key(catalog[t]) for t in round19}) != prior['artists']
            or any(row['songs'] != prior['songs_per_genre'][g] or row['artists'] != prior['artists_per_genre'][g]
                   for g, row in round19_counts.items())):
        raise ValueError('Round 19 cohort replay did not match the manifest')
    excluded.update(round19_keys)
    # Further aliases found among the expanded search still belong to earlier splits.
    for track in audio.keys() & catalog.keys():
        if audio[track][1] in old_fingerprints:
            excluded.update(keys(track))

    def new_recordings(tracks):
        unique, seen = [], set()
        for track in sorted(tracks & audio.keys() & lyrics.keys() & catalog.keys()):
            track_keys = keys(track)
            identity = catalog[track]
            recording = {pair for pair in track_keys if pair[0] in RECORDING_KEYS}
            if not identity[1] or not identity[3] or track_keys & excluded or recording & seen:
                continue
            seen.update(recording)
            unique.append(track)
        return unique

    original_candidates = new_recordings(omitted.keys())
    alternate_pool = new_recordings(mapped.keys())
    alternate_candidates = new_recordings(mapped.keys() & lakh)
    agreement = defaultdict(Counter)
    for track in official.keys() & alternative_labels.keys():
        agreement[official[track]][alternative_labels[track]] += 1
    prior_hashes = {path.relative_to(ROOT).as_posix(): file_sha256(path)
                    for path in (Path(__file__), AUDIO_MANIFEST, ARTIST_TERMS, TAGTRAUM,
                                 LAKH, AUTHOR_SCRIPT, REGISTRATION)}
    result = {
        'sources_sha256': {**prior['sources_sha256'], **prior_hashes},
        'original_tagged_tracks_reproduced': len(regenerated),
        'original_published_tracks': len(official),
        'original_published_label_disagreements': changed,
        'tagged_tracks_missing_from_original_archive': len(omitted),
        'original_rule_candidates_with_original_lyrics_and_marsyas': counts(original_candidates, omitted, catalog),
        'round19_exclusion_reproduced_songs': len(round19),
        'round19_exclusion_reproduced_artists': prior['artists'],
        'tagtraum_track_count': len(alternative_labels),
        'lakh_index_unique_tracks': len(lakh),
        'alternate_label_mapping_for_audit': CD2C_MAP,
        'tagtraum_labels_on_original_archive': {g: dict(agreement[g]) for g in sorted(EXPECTED_GENRES)},
        'alternate_candidates_with_original_lyrics_and_marsyas_before_hdf5': counts(
            alternate_pool, mapped, catalog),
        'alternate_candidates_with_original_lyrics_marsyas_and_listed_hdf5': counts(
            alternate_candidates, mapped, catalog),
        'alternate_hdf5_feature_rows_verified': False,
        'used_for_model_scoring': False,
    }
    candidates = [(track, artist_key(catalog[track]), mapped[track], lyrics[track], audio[track][0].tolist(),
                   alternative_labels[track]) for track in alternate_candidates]
    controls = {track: [float(raw[track][name]) for name in (*TONE_COLUMNS, *METADATA)]
                for genre in sorted(EXPECTED_GENRES)
                for track in sorted(t for t in official.keys() & lakh if official[t] == genre)[:5]}
    return result, candidates, controls


if __name__ == '__main__':
    result = json.dumps(audit()[0], indent=2, sort_keys=True, allow_nan=False) + '\n'
    with RESULT.open('x', encoding='utf-8') as output:
        output.write(result)
    print(result, flush=True)
