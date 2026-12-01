"""Build the M1 development and acceptance sets (originals only) and seal the acceptance list.

Inputs are the verified pool in manifest.json and the pre-download SPAQ selection. HDR+ backlight and
sunset candidates come from a manual review of the 153 originals against the definitions below,
recorded here before sampling. No processed output exists for any of these photos.

Usage: python -I build_m1_sets.py <data_dir> <out_dir>
"""
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

SEED = 20261130
DEFINITIONS = {
    'sunset': 'Sun near the horizon, or a warm sunset/sunrise sky (or alpenglow) is the main light.',
    'backlight_hdr': 'Sun, bright sky or window in or just outside the frame with a clearly darker subject or '
                     'foreground, or a high-contrast scene with a large bright sky and dark foreground; not sunset.',
    'excluded': 'Night scenes and everything else are not sampled from HDR+ (SPAQ covers night).',
}
# Manual review of HDR+ originals: burst-id prefix -> scene group. Scene groups merge shots of the
# same place taken by different phones or minutes apart, so at most one per group is used.
BACKLIGHT_HDR = {
    '0047_20160609_110125': 'zurich_0609', '0127_20161018_111029': 'church_interior',
    '0155_20160923_180141': 'cathedral_0923', '0218_20141102_112123': 'church_interior',
    '0382_20150924_093447': 'church_interior', '0919_20150906_192348': 'canyon_0906',
    '0919_20150910_144305': 'stanford_quad', '33TJ_20150612_193954': 'istanbul_0612',
    '33TJ_20150612_205903': 'istanbul_0612', '33TJ_20150613_161602': 'istanbul_0613',
    '33TJ_20150626_104554': 'nyc_0626', '33TJ_20150626_164139': 'nyc_0626',
    '33TJ_20150723_184246': 'sf_street_0723', '4742_20150918_130425': 'mountain_trip_0918',
    '4742_20150919_084910': 'mountain_trip_0918', '4KK2_20150910_145708': 'stanford_quad',
    '5066_20151225_152852': 'coast_1225', '5066_20151225_161522': 'coast_1225',
    '5066_20160413_170521': 'sea_cave_0413', '5066_20160413_171343': 'sea_cave_0413',
    '5066_20160722_183026': 'ridge_0722', '5a9e_20150328_171926': 'coast_0328',
    '5a9e_20150328_173812': 'coast_0328', '5a9e_20150403_093136': 'kettle_window_0403',
    '6FHF_20150303_115050': 'stanford_statues', '6FHF_20150307_154113': 'garden_sun_0307',
    '6G7M_20150325_113420': 'window_portrait_0325', '6G7M_20150404_121844': 'napa_0404',
    '6G7M_20150404_130348': 'napa_0404', '6G7M_20150404_132319': 'napa_0404',
    'J6ZC_20150408_180542': 'stanford_quad', 'JN34_20150328_181324': 'wave_0328',
    'c1b1_20150226_144326': 'terminal_0226', 'c1b1_20150408_154240': 'stanford_statues',
    'c483_20150901_105412': 'lake_glare_0901',
}
SUNSET = {
    '0043_20160825_193900': 'dead_trees_0825', '0127_20161107_171749': 'building_1107',
    '0543_20150918_185854': 'mountain_trip_0918', '0543_20150918_191324': 'mountain_trip_0918',
    '0543_20150918_192012': 'mountain_trip_0918', '33TJ_20150612_201525': 'istanbul_0612',
    '33TJ_20150625_053111': 'nyc_dawn_0625', '33TJ_20150810_194922': 'lake_0810',
    '33TJ_20150817_213745': 'palms_0817', '33TJ_20150822_185205': 'palms_0822',
    '4742_20150918_185419': 'mountain_trip_0918', '4742_20150918_185622': 'mountain_trip_0918',
    '4742_20150918_190040': 'mountain_trip_0918', '4742_20150918_190218': 'mountain_trip_0918',
    '47L8_20150630_200940': 'lake_rays_0630', '5a9e_20141010_180937': 'desert_dusk_1010',
    '6G7M_20150410_063210': 'sunrise_garden', '6G7M_20150417_063859': 'sunrise_garden',
    'c1b1_20150109_171200': 'sky_0109',
}
QUOTA_HDR = {'sunset': 5, 'backlight_hdr': 10}
# Objective SPAQ replacement after viewing originals: 02560 (indoor) shows the same mural as 07128 (night).
SPAQ_REPLACEMENTS = {'02560.jpg': ('07287.jpg', 'same mural scene as night pick 07128.jpg; first indoor spare used')}
SPLIT = {'night': 5, 'human': 5, 'indoor': 5, 'landscape_city': 5, 'still_plant': 3, 'backlight_hdr': 5, 'sunset': 2}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    data_dir, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    manifest = json.loads((out_dir / 'manifest.json').read_text())
    hdr = {item['burst']: item for item in manifest['hdrplus']['items']}
    spaq = {item['name']: item for item in manifest['spaq']['items']}

    def resolve(key):
        matches = [b for b in hdr if b.startswith(key)]
        if len(matches) != 1:
            raise ValueError(f'{key}: {len(matches)} matches')
        return matches[0]

    rng = random.Random(SEED)
    used_groups, picks = set(), []
    for bucket, table in (('sunset', SUNSET), ('backlight_hdr', BACKLIGHT_HDR)):
        keys = sorted(table)
        rng.shuffle(keys)
        used_prefixes, chosen = set(), []
        for key in keys:
            prefix, group = key.split('_')[0], table[key]
            if prefix in used_prefixes or group in used_groups:
                continue
            used_prefixes.add(prefix)
            used_groups.add(group)
            chosen.append(key)
            if len(chosen) == QUOTA_HDR[bucket]:
                break
        if len(chosen) != QUOTA_HDR[bucket]:
            raise ValueError(f'not enough {bucket} candidates')
        for key in chosen:
            item = hdr[resolve(key)]
            picks.append({'file': item['file'], 'bucket': bucket, 'source': 'hdrplus', 'scene_group': table[key],
                          'sha256': item['sha256'], 'width': item['width'], 'height': item['height']})

    for item in manifest['spaq']['items']:
        if item['role'] != 'primary':
            continue
        name, note = item['name'], None
        if name in SPAQ_REPLACEMENTS:
            name, note = SPAQ_REPLACEMENTS[name]
            if spaq[name]['bucket'] != item['bucket'] or spaq[name]['role'] != 'spare':
                raise ValueError('replacement must be a spare from the same bucket')
        chosen = spaq[name]
        picks.append({'file': chosen['file'], 'bucket': chosen['bucket'], 'source': 'spaq', 'sha256': chosen['sha256'],
                      'width': chosen['width'], 'height': chosen['height'], 'mos': chosen['scores']['MOS'],
                      **({'replaces': item['name'], 'reason': note} if note else {})})
    if len(picks) != 60 or len({p['file'] for p in picks}) != 60:
        raise ValueError('expected 60 distinct photos')

    dev, acceptance = [], []
    for bucket, dev_count in SPLIT.items():
        group = sorted((p for p in picks if p['bucket'] == bucket), key=lambda p: p['file'])
        rng.shuffle(group)
        dev += group[:dev_count]
        acceptance += group[dev_count:]
    if len(dev) != 30 or len(acceptance) != 30:
        raise ValueError('expected a 30/30 split')

    for split, items in (('dev', dev), ('acceptance', acceptance)):
        folder = data_dir / 'sets' / split
        folder.mkdir(parents=True, exist_ok=False)
        for p in items:
            source = data_dir / p['file']
            link = folder / f"{p['bucket']}__{p['source']}_{Path(p['file']).name}"
            os.link(source, link)
            if sha(link) != p['sha256']:
                raise ValueError(f'{link}: hash mismatch')
            p['set_file'] = str(link.relative_to(data_dir))
    canonical = json.dumps(sorted((p['file'], p['sha256']) for p in acceptance), separators=(',', ':'))
    record = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
        'definitions': DEFINITIONS, 'hdr_review': {'backlight_hdr': BACKLIGHT_HDR, 'sunset': SUNSET,
                                                   'reviewed_originals': len(hdr)},
        'rules': {'hdr_sampling': 'seeded shuffle; at most one photo per phone prefix within a bucket and one per scene group overall',
                  'split': 'seeded shuffle within each bucket; counts per bucket go to dev, the rest to acceptance',
                  'dev_counts': SPLIT},
        'spaq_replacements': {k: {'replacement': v[0], 'reason': v[1]} for k, v in SPAQ_REPLACEMENTS.items()},
        'dev': dev, 'acceptance': acceptance,
        'acceptance_list_sha256': hashlib.sha256(canonical.encode()).hexdigest(),
        'acceptance_sealed': 'Do not render or view processed outputs of acceptance photos before the M2 comparison is frozen.',
    }
    (out_dir / 'm1_sets.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    for split, items in (('dev', dev), ('acceptance', acceptance)):
        counts = {}
        for p in items:
            counts[p['bucket']] = counts.get(p['bucket'], 0) + 1
        print(split, len(items), counts)
    print('HDR+ picks:', sorted((p['bucket'], Path(p['file']).stem) for p in picks if p['source'] == 'hdrplus'))
    print('acceptance list sha256', record['acceptance_list_sha256'])


if __name__ == '__main__':
    main()
