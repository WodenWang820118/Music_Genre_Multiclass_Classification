"""Audit whether recording aliases recover the original Round 18 lyric input."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import tarfile
import zipfile

from round18_prepare import (
    COVERAGE, DATABASE, DUPLICATES, EXPECTED_GENRES, LYRICS, METADATA, ROOT, SOURCE, TONE_COLUMNS,
    file_sha256, group_duplicates, identity_keys, local_identities, normal,
    official_genres, original_songs, read_marsyas,
)


RECORDING_KEYS = {'track', 'song', 'work', 'fingerprint', 'duplicate'}


def lyric_rows():
    for path in LYRICS:
        with zipfile.ZipFile(path) as archive, archive.open(path.name.removesuffix('.zip')) as contents:
            for line in contents:
                if line.startswith(b'TR'):
                    track, mxm_id, counts = line.rstrip().split(b',', 2)
                    indices = frozenset(int(pair.split(b':')[0]) for pair in counts.split(b',') if pair)
                    if indices:
                        yield track.decode('ascii'), mxm_id.decode('ascii'), indices


def metadata_for(tracks):
    with closing(sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        query = 'SELECT track_id,song_id,artist_id,artist_name,title,duration,track_7digitalid FROM songs'
        return {track: (song, artist, normal(name), normal(title), duration, vendor)
                for track, song, artist, name, title, duration, vendor in db.execute(query)
                if track in tracks}


def local_keys(track, metadata, duplicate_groups):
    song, artist, name, title, duration, vendor = metadata
    if song:
        yield 'echo_nest_song', song
    if vendor and vendor > 0:
        yield '7digital_track', vendor
    for group in duplicate_groups.get(track, ()):
        yield 'msd_duplicate_group', group
    if title and name and duration is not None and math.isfinite(duration):
        yield 'artist_title_duration_diagnostic', (name, title)


def partner_ids(path, song_ids):
    ids = {}
    matched_rows = 0
    with tarfile.open(path, 'r|bz2') as archive:
        for entry in archive:
            song_id = Path(entry.name).stem
            if not entry.isfile() or song_id not in song_ids:
                continue
            with archive.extractfile(entry) as row:
                profiles = json.load(row).get('response', {}).get('songs', [])
            if len(profiles) != 1:
                continue
            matched_rows += 1
            profile = profiles[0]
            possible = {item.get('foreign_id', '').removeprefix('musixmatch-WW:song:')
                        for item in profile.get('foreign_ids', ())
                        if item.get('catalog') == 'musixmatch-WW'}
            ids[song_id] = (profile.get('artist_id'), normal(profile.get('title')),
                            {item for item in possible if item.isdecimal()})
    return ids, matched_rows


def pair_words(target, kind, donors, metadata, lyrics):
    _, artist, name, title, duration, _ = metadata[target]
    accepted = set()
    for donor in donors:
        if (donor == target and kind != 'musixmatch_partner_id') or donor not in metadata:
            continue
        _, other_artist, other_name, other_title, other_duration, _ = metadata[donor]
        if not ((artist and artist == other_artist) or (name and name == other_name)):
            continue
        if kind == 'musixmatch_partner_id' and title != other_title:
            continue
        if kind == 'artist_title_duration_diagnostic':
            if other_duration is None or not math.isfinite(other_duration) or abs(other_duration - duration) > 2:
                continue
        accepted.add(lyrics[donor][1])
    return accepted


def audit(external_mapping):
    registered = json.loads(COVERAGE.read_text(encoding='utf-8'))
    hashes = registered['sources_sha256']
    if any(file_sha256(ROOT / filename) != expected for filename, expected in hashes.items()):
        raise ValueError('recording audit sources differ from the original coverage audit')

    rows = {row['track_id']: row for row in official_genres() if row['genre'] in EXPECTED_GENRES}
    wanted = set(rows)
    old_titles, old_fingerprints = original_songs()
    catalog, fallback = local_identities(wanted, old_titles)
    audio = read_marsyas(wanted | set().union(*fallback.values()))
    duplicate_groups = group_duplicates(DUPLICATES)
    old_tracks = {track for track, (_, signature) in audio.items()
                  if track in catalog and signature in old_fingerprints}
    if {audio[track][1] for track in old_tracks} != set(old_fingerprints):
        raise ValueError('could not reproduce the original recording exclusions')
    del old_titles, fallback
    old_keys = set().union(*(identity_keys(track, catalog[track], duplicate_groups, audio[track][1])
                             for track in old_tracks))
    old_keys.update(('fingerprint', signature) for signature in old_fingerprints)

    lyrics = {track: (mxm_id, indices) for track, mxm_id, indices in lyric_rows()}
    nonoverlap = {}
    aliases = set()
    reference = set()
    for track in sorted(wanted & catalog.keys() & audio.keys()):
        identity = catalog[track]
        _, signature = audio[track]
        keys = identity_keys(track, identity, duplicate_groups, signature)
        if track in old_tracks:
            if track in lyrics and old_fingerprints[signature]:
                reference.add(track)
            continue
        if (identity[1] and identity[3] and not keys & old_keys
                and all(math.isfinite(float(rows[track][key])) for key in (*TONE_COLUMNS, *METADATA))):
            nonoverlap[track] = {pair for pair in keys if pair[0] in RECORDING_KEYS}
            if track not in lyrics:
                aliases.add(track)

    seen = set()
    initial = Counter()
    for track, keys in nonoverlap.items():
        if track in lyrics and not keys & seen:
            initial[rows[track]['genre']] += 1
            seen.update(keys)
    if dict(initial) != {genre: n for genre, n in registered['songs_per_genre'].items() if n}:
        raise ValueError('direct lyric coverage differs from the original audit')
    by_genre = Counter(rows[track]['genre'] for track in nonoverlap)
    if dict(by_genre) != registered['audio_metadata_nonoverlap_per_genre_before_requiring_lyrics_or_within_cohort_dedup']:
        raise ValueError('audio coverage differs from the original audit')
    audio_counts = Counter()
    audio_artists = defaultdict(set)
    audio_recordings = set()
    for track, keys in nonoverlap.items():
        if keys & audio_recordings:
            continue
        audio_recordings.update(keys)
        genre = rows[track]['genre']
        audio_counts[genre] += 1
        audio_artists[genre].add(catalog[track][2] or catalog[track][1])

    metadata = metadata_for(set(lyrics) | aliases)
    by_key = defaultdict(set)
    by_partner_id = defaultdict(set)
    for track in lyrics.keys() & metadata.keys():
        for key in local_keys(track, metadata[track], duplicate_groups):
            by_key[key].add(track)
        by_partner_id[lyrics[track][0]].add(track)
    print(f'Original {sum(initial.values())} tracks. Auditing aliases for {len(aliases)}.', flush=True)

    profiles, profiles_matched = {}, 0
    if external_mapping:
        song_ids = {metadata[track][0] for track in (aliases | reference) & metadata.keys()}
        profiles, profiles_matched = partner_ids(external_mapping, song_ids)

    metrics = defaultdict(lambda: {'tracks': 0, 'identical_word_sets': 0, 'similarity_sum': 0.0})
    rejected = Counter()
    added = Counter()
    rough = Counter()
    evidence = defaultdict(Counter)
    new_artists = defaultdict(set)
    for track in sorted((reference | aliases) & metadata.keys()):
        candidates = {}
        for kind, key in local_keys(track, metadata[track], duplicate_groups):
            words = pair_words(track, kind, by_key[kind, key], metadata, lyrics)
            candidates.setdefault(kind, set()).update(words)
        song, artist, _, title, _, _ = metadata[track]
        external_artist, external_title, ids = profiles.get(song, (None, None, ()))
        if artist == external_artist and title == external_title and ids:
            partner_method = 'musixmatch_partner_id'
            donors = set().union(*(by_partner_id[partner] for partner in ids))
            candidates[partner_method] = pair_words(track, partner_method, donors, metadata, lyrics)
        diagnostic = 'artist_title_duration_diagnostic'
        if track in reference:
            reference_words = lyrics[track][1]
            for method, words in candidates.items():
                if len(words) == 1:
                    predicted = next(iter(words))
                    record = metrics[method]
                    record['tracks'] += 1
                    record['identical_word_sets'] += predicted == reference_words
                    record['similarity_sum'] += len(predicted & reference_words) / len(predicted | reference_words)
            continue
        genre = rows[track]['genre']
        if len(candidates.get(diagnostic, ())) == 1:
            rough[genre] += 1
        methods = {method: words for method, words in candidates.items() if method != diagnostic and words}
        sets = set().union(*methods.values())
        if len(sets) > 1:
            rejected[genre] += 1
        elif len(sets) == 1 and not nonoverlap[track] & seen:
            seen.update(nonoverlap[track])
            added[genre] += 1
            new_artists[genre].add(catalog[track][2] or catalog[track][1])
            for method in methods:
                evidence[genre][method] += 1

    for record in metrics.values():
        record['mean_jaccard'] = record.pop('similarity_sum') / record['tracks']
    result = {
        'original_coverage_sha256': file_sha256(COVERAGE),
        'audit_script_sha256': file_sha256(Path(__file__)),
        'external_mapping_sha256': file_sha256(external_mapping) if external_mapping else None,
        'external_song_profiles_matched': profiles_matched,
        'external_song_profiles_with_musixmatch_ids': sum(bool(ids) for _, _, ids in profiles.values()),
        'sources_sha256': hashes,
        'lyric_tracks_total': len(lyrics),
        'without_direct_lyrics': len(aliases),
        'known_reference_tracks': len(reference),
        'known_reference_method': ('Compare to direct archived word sets. Partner identity can use the '
                                   'same archive row on the reference tracks. Local aliases exclude it.'),
        'known_reference_audit': dict(metrics),
        'genres': {
            genre: {
                'with_direct_lyrics': initial[genre],
                'audio_metadata_tracks_after_recording_dedup': audio_counts[genre],
                'audio_metadata_artist_groups_after_recording_dedup': len(audio_artists[genre]),
                'additional_after_recording_dedup': added[genre],
                'artist_groups_among_additional': len(new_artists[genre]),
                'eligible_aliases_by_method': dict(sorted(evidence[genre].items())),
                'conflicting_aliases': rejected[genre],
                'title_artist_duration_diagnostic_before_dedup': rough[genre],
            }
            for genre in sorted(EXPECTED_GENRES)
        },
        'coverage_passed': all(initial[genre] + added[genre] for genre in EXPECTED_GENRES),
        'used_for_scoring': False,
    }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rosetta', type=Path, help='AcousticBrainz Echo Nest archive')
    cli.add_argument('--output', type=Path, default=SOURCE / 'recording_alias_audit.json')
    options = cli.parse_args()
    if options.output.exists():
        raise SystemExit('Choose a new output path for the recording audit')
    result = json.dumps(audit(options.rosetta), indent=2, sort_keys=True, allow_nan=False)
    with options.output.open('x', encoding='utf-8', newline='\n') as output:
        output.write(result + '\n')


if __name__ == '__main__':
    main()
