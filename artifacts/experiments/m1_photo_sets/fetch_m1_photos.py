"""Fetch the M1 photo pool (originals only, no processing).

1. Select 60 SPAQ originals from the annotations alone (45 primary + 15 spare), with a fixed seed,
   and save the selection before any image is downloaded.
2. Range-read only those files from the split-zip mirror, inflate, and verify CRC32 and size.
3. Download every HDR+ 20171106_subset final.jpg (153) and verify size and MD5.
4. Write manifest.json with sources, terms, positions, hashes, dimensions and near-duplicate flags.

Usage: python -I fetch_m1_photos.py <data_dir> <out_dir>
<data_dir> must contain spaq_annotations/annotations.zip; spaq/ and hdrplus/ are created fresh.
"""
import base64
import concurrent.futures as cf
import hashlib
import io
import json
import random
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

SPAQ_BASE = 'https://huggingface.co/datasets/AaronCIH/IQA_dataset/resolve/main/SPAQ/'
PARTS = ['SPAQ.z01', 'SPAQ.z02', 'SPAQ.z03', 'SPAQ.z04', 'SPAQ.z05', 'SPAQ.z06', 'SPAQ.zip']
PART_SIZE = 5_368_709_120
CD_OFFSET, CD_SIZE = 2_626_822_760, 1_148_581
HDR_LIST = 'https://storage.googleapis.com/storage/v1/b/hdrplusdata/o'
HDR_PREFIX = '20171106_subset/results_20171023/'
HDR_OBJECT = 'https://storage.googleapis.com/hdrplusdata/'
SEED = 20261130
QUOTA = {'night': 10, 'human': 10, 'indoor': 10, 'landscape_city': 10, 'still_plant': 5}
SPARES = 3
MIN_SHARPNESS = 30.0
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
UA = 'shotsense-m1-fetch/1.0'


def get(url, start=None, end=None, attempts=4):
    headers = {'User-Agent': UA}
    if start is not None:
        headers['Range'] = f'bytes={start}-{end}'
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as response:
                data = response.read()
                if start is not None and (response.status != 206 or len(data) != end - start + 1):
                    raise IOError(f'unexpected range response {response.status}, {len(data)} bytes')
                return data
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2 * (attempt + 1))


def xlsx_table(xlsx_bytes):
    book = zipfile.ZipFile(io.BytesIO(xlsx_bytes))
    shared = [''.join(t.text or '' for t in si.iter('{%s}t' % NS['m']))
              for si in ET.fromstring(book.read('xl/sharedStrings.xml')).findall('m:si', NS)]
    rows = []
    for row in ET.fromstring(book.read('xl/worksheets/sheet1.xml')).find('m:sheetData', NS).findall('m:row', NS):
        cells = {}
        for cell in row.findall('m:c', NS):
            value = cell.find('m:v', NS)
            text = value.text if value is not None else ''
            cells[re.match(r'[A-Z]+', cell.get('r')).group(0)] = shared[int(text)] if cell.get('t') == 's' else text
        rows.append(cells)
    header = {col: name for col, name in rows[0].items() if name and col != 'A'}
    return {r['A']: {name: r.get(col, '') for col, name in header.items()} for r in rows[1:] if r.get('A')}


def central_directory():
    cd = get(SPAQ_BASE + PARTS[-1], CD_OFFSET, CD_OFFSET + CD_SIZE - 1)
    entries, pos = {}, 0
    while pos < len(cd):
        (sig, _, _, _, method, _, _, crc, csize, usize, nlen, xlen, clen,
         disk, _, _, offset) = struct.unpack('<4s6H3L5H2L', cd[pos:pos + 46])
        if sig != b'PK\x01\x02':
            raise ValueError('central directory parse error')
        name = cd[pos + 46:pos + 46 + nlen].decode('utf-8')
        extra, x = cd[pos + 46 + nlen:pos + 46 + nlen + xlen], 0
        while x + 4 <= len(extra):
            hid, hlen = struct.unpack('<2H', extra[x:x + 4])
            if hid == 1:
                data, d = extra[x + 4:x + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack('<Q', data[d:d + 8])[0]; d += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack('<Q', data[d:d + 8])[0]; d += 8
                if offset == 0xFFFFFFFF:
                    offset = struct.unpack('<Q', data[d:d + 8])[0]; d += 8
                if disk == 0xFFFF:
                    disk = struct.unpack('<L', data[d:d + 4])[0]
            x += 4 + hlen
        if not name.endswith('/'):
            entries[name.rsplit('/', 1)[-1]] = dict(member=name, method=method, crc32=crc, csize=csize,
                                                    usize=usize, part=disk, offset=offset)
        pos += 46 + nlen + xlen + clen
    return entries


def bucket(labels):
    v = {k: float(x or 0) for k, x in labels.items()}
    if v.get('Others', 0) > 0:
        return None
    if v.get('Night scene', 0) > 0:
        return 'night'
    if v.get('Human', 0) > 0:
        return 'human'
    if v.get('Indoor scene', 0) > 0:
        return 'indoor'
    if v.get('Landscape', 0) > 0 or v.get('Cityscape', 0) > 0:
        return 'landscape_city'
    if v.get('Still-life', 0) > 0 or v.get('Plant', 0) > 0:
        return 'still_plant'
    return None


def near_boundary(entry):
    # shortcut: skips files whose header or data may straddle two parts (6 of 11,125).
    return entry['part'] < len(PARTS) - 1 and entry['offset'] + 30 + 1024 + entry['csize'] > PART_SIZE


def fetch_spaq(name, entry, dest):
    part, offset = entry['part'], entry['offset']
    head = get(SPAQ_BASE + PARTS[part], offset, offset + 29)
    sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack('<4s5H3L2H', head)
    if sig != b'PK\x03\x04' or method != 8:
        raise ValueError(f'{name}: unexpected local header')
    start = offset + 30 + nlen + xlen
    data = get(SPAQ_BASE + PARTS[part], start, start + entry['csize'] - 1)
    raw = zlib.decompress(data, -15)
    if len(raw) != entry['usize'] or zlib.crc32(raw) & 0xFFFFFFFF != entry['crc32']:
        raise ValueError(f'{name}: CRC32 or size mismatch')
    (dest / name).write_bytes(raw)
    return name


def list_hdr():
    items, token = [], None
    while True:
        query = {'prefix': HDR_PREFIX, 'fields': 'items(name,size,md5Hash),nextPageToken', 'maxResults': '1000'}
        if token:
            query['pageToken'] = token
        page = json.loads(get(HDR_LIST + '?' + urllib.parse.urlencode(query)))
        items += [i for i in page.get('items', []) if i['name'].endswith('/final.jpg')]
        token = page.get('nextPageToken')
        if not token:
            return items


def fetch_hdr(obj, dest):
    burst = obj['name'].split('/')[-2]
    data = get(HDR_OBJECT + urllib.parse.quote(obj['name']))
    if len(data) != int(obj['size']) or base64.b64encode(hashlib.md5(data).digest()).decode() != obj['md5Hash']:
        raise ValueError(f'{burst}: size or MD5 mismatch')
    (dest / f'{burst}.jpg').write_bytes(data)
    return burst


def describe(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height, fmt = image.width, image.height, image.format
        small = list(image.convert('L').resize((9, 8)).getdata())
    bits = ''.join('1' if small[r * 9 + c] > small[r * 9 + c + 1] else '0' for r in range(8) for c in range(8))
    return {'width': width, 'height': height, 'format': fmt,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size,
            'dhash': f'{int(bits, 2):016x}'}


def main():
    data_dir, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    started = time.time()
    annotations = data_dir / 'spaq_annotations/annotations.zip'
    outer = zipfile.ZipFile(annotations)
    labels = xlsx_table(outer.read('Annotations/Scene category labels.xlsx'))
    scores = xlsx_table(outer.read('Annotations/MOS and Image attribute scores.xlsx'))
    exif = xlsx_table(outer.read('Annotations/EXIF_tags.xlsx'))
    entries = central_directory()
    if len(entries) != 11125:
        raise ValueError('unexpected SPAQ entry count')

    candidates = {b: [] for b in QUOTA}
    for name in sorted(labels):
        group = bucket(labels[name])
        if group is None or float(scores[name]['Sharpness']) < MIN_SHARPNESS:
            continue
        if name in entries and not near_boundary(entries[name]):
            candidates[group].append(name)
    rng = random.Random(SEED)
    selection = []
    for group, count in QUOTA.items():
        for i, name in enumerate(rng.sample(candidates[group], count + SPARES)):
            selection.append({'name': name, 'bucket': group, 'role': 'primary' if i < count else 'spare',
                              'labels': {k: float(v or 0) for k, v in labels[name].items() if float(v or 0) > 0},
                              'scores': {k: float(v) for k, v in scores[name].items()},
                              'exif': exif.get(name, {})})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'spaq_selection.json').write_text(json.dumps(
        {'seed': SEED, 'quota': QUOTA, 'spares_per_bucket': SPARES, 'min_sharpness': MIN_SHARPNESS,
         'candidates_per_bucket': {b: len(v) for b, v in candidates.items()}, 'selection': selection},
        ensure_ascii=False, indent=2) + '\n')

    spaq_dir, hdr_dir = data_dir / 'spaq', data_dir / 'hdrplus'
    spaq_dir.mkdir(exist_ok=False)
    hdr_dir.mkdir(exist_ok=False)
    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda item: fetch_spaq(item['name'], entries[item['name']], spaq_dir), selection))
    hdr_objects = list_hdr()
    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda obj: fetch_hdr(obj, hdr_dir), hdr_objects))

    for item in selection:
        item.update(source=dict(entries[item['name']]), file=f'spaq/{item["name"]}', **describe(spaq_dir / item['name']))
    hdr_items = []
    for obj in sorted(hdr_objects, key=lambda o: o['name']):
        burst = obj['name'].split('/')[-2]
        hdr_items.append(dict(burst=burst, object=obj['name'], md5_base64=obj['md5Hash'], file=f'hdrplus/{burst}.jpg',
                              **describe(hdr_dir / f'{burst}.jpg')))
    pairs = []
    pool_items = [(i['file'], i['dhash']) for i in selection] + [(i['file'], i['dhash']) for i in hdr_items]
    for a in range(len(pool_items)):
        for b in range(a + 1, len(pool_items)):
            distance = bin(int(pool_items[a][1], 16) ^ int(pool_items[b][1], 16)).count('1')
            if distance <= 6:
                pairs.append({'a': pool_items[a][0], 'b': pool_items[b][0], 'dhash_distance': distance})
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'M1 blind-preference photo pool; camera/phone originals only, no processing applied.',
        'data_dir': str(data_dir),
        'spaq': {'mirror': SPAQ_BASE, 'official': 'https://github.com/h4nwei/spaq',
                 'terms': 'Authors permit use for educational and research purposes only, without fee; not as the basis of a commercial product.',
                 'annotations_sha256': hashlib.sha256(annotations.read_bytes()).hexdigest(),
                 'central_directory': {'part': PARTS[-1], 'offset': CD_OFFSET, 'size': CD_SIZE},
                 'verification': 'raw deflate inflated per file; CRC32 and size match the archive directory',
                 'items': selection},
        'hdrplus': {'source': HDR_OBJECT + HDR_PREFIX, 'official': 'https://hdrplusdata.org/dataset.html',
                    'license': 'CC BY-SA 4.0', 'verification': 'size and MD5 match bucket metadata',
                    'items': hdr_items},
        'near_duplicate_pairs_dhash_le_6': pairs,
        'seconds': round(time.time() - started, 1),
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    counts = {}
    for item in selection:
        counts.setdefault(item['bucket'], {}).setdefault(item['role'], 0)
        counts[item['bucket']][item['role']] += 1
    print('SPAQ selected', len(selection), counts, 'MB', round(sum(i['bytes'] for i in selection) / 1e6, 1))
    print('HDR+ downloaded', len(hdr_items), 'MB', round(sum(i['bytes'] for i in hdr_items) / 1e6, 1))
    print('near-duplicate pairs', len(pairs), '| seconds', manifest['seconds'])


if __name__ == '__main__':
    main()
