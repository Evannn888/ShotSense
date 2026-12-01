"""Build a blind A/B rating bundle from paired version images.

Usage: python -I build_rating_bundle.py <pairs.json> <out_dir> [--seed N] [--long-edge PX]

pairs.json (relative image paths resolve against its folder):
{
  "name": "m1-trial",                  # part of the bundle id
  "title": "试评：5 张开发照片",         # shown on the page; must not name the versions
  "baseline": "A", "candidate": "B",
  "versions": {"A": "原图", "B": "现有默认"},   # written to the key only
  "items": [{"source": "...", "label": "...", "A": "x/a.png", "B": "x/b.png"}]
}

The bundle folder gets the page, spec.js and identically encoded previews named only by side.
The answer key (which version sits on which side) is written beside it as <out_dir>.key.json,
so nothing the page loads can reveal version names.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PAGE_FILES = ('index.html', 'rating.js', 'rating.css')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def balanced_sides(count, rng):
    """Which version goes on the left: as close to half A and half B as possible, in random order."""
    sides = ['A'] * ((count + 1) // 2) + ['B'] * (count // 2)
    rng.shuffle(sides)
    return sides


def previews(path_a, path_b, long_edge):
    with Image.open(path_a) as a, Image.open(path_b) as b:
        a = ImageOps.exif_transpose(a).convert('RGB')
        b = ImageOps.exif_transpose(b).convert('RGB')
    if a.size != b.size:
        raise ValueError(f'{path_a} and {path_b} differ in size')
    scale = min(1.0, long_edge / max(a.size))
    size = (max(1, round(a.width * scale)), max(1, round(a.height * scale)))
    if size != a.size:
        a = a.resize(size, Image.Resampling.LANCZOS)
        b = b.resize(size, Image.Resampling.LANCZOS)
    return {'A': a, 'B': b}


def build(pairs_path, out_dir, seed, long_edge):
    pairs_path = Path(pairs_path).resolve()
    pairs = json.loads(pairs_path.read_text(encoding='utf-8'))
    out_dir = Path(out_dir).resolve()
    key_path = out_dir.with_name(out_dir.name + '.key.json')
    if out_dir.exists() or key_path.exists():
        raise FileExistsError(f'{out_dir} or its key already exists; never overwrite a rating bundle')
    if {pairs['baseline'], pairs['candidate']} != {'A', 'B'}:
        raise ValueError('baseline and candidate must be A and B')
    items = list(pairs['items'])
    if not items:
        raise ValueError('no items')

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else (pairs_path.parent / path).resolve()

    rng = random.Random(seed)
    rng.shuffle(items)
    sides = balanced_sides(len(items), rng)
    (out_dir / 'images').mkdir(parents=True)
    spec_items, key_items = [], []
    for number, (item, left_version) in enumerate(zip(items, sides), 1):
        images = previews(resolve(item['A']), resolve(item['B']), long_edge)
        right_version = 'B' if left_version == 'A' else 'A'
        files = {}
        for side, version in (('left', left_version), ('right', right_version)):
            files[side] = f'images/{number:02d}-{side}.jpg'
            images[version].save(out_dir / files[side], quality=95, subsampling=0, optimize=True)
        item_id = f'item-{number:02d}'
        spec_items.append({'id': item_id, 'left': files['left'], 'right': files['right']})
        key_items.append({
            'item_id': item_id, 'source': item.get('source'), 'label': item.get('label'),
            'left_version': left_version, 'right_version': right_version, 'preview_files': files,
            'preview_sha256': {side: sha(out_dir / name) for side, name in files.items()},
            'preview_size': list(images['A'].size),
            'version_files': {v: str(resolve(item[v])) for v in ('A', 'B')},
            'version_sha256': {v: sha(resolve(item[v])) for v in ('A', 'B')},
        })
    spec_sha = hashlib.sha256(json.dumps(spec_items, sort_keys=True).encode()).hexdigest()
    bundle_id = f"{pairs['name']}-{spec_sha[:8]}"
    spec = {'bundle_id': bundle_id, 'spec_sha256': spec_sha, 'title': pairs.get('title', '盲测评分'), 'items': spec_items}
    (out_dir / 'spec.js').write_text('window.RATING_SPEC = ' + json.dumps(spec, ensure_ascii=False, indent=2) + ';\n',
                                     encoding='utf-8')
    for name in PAGE_FILES:
        shutil.copyfile(HERE / name, out_dir / name)
    key = {
        'bundle_id': bundle_id, 'spec_sha256': spec_sha, 'seed': seed, 'long_edge': long_edge,
        'versions': pairs['versions'], 'baseline': pairs['baseline'], 'candidate': pairs['candidate'],
        'encoding': 'Both sides resized identically with Lanczos and saved as JPEG quality 95, 4:4:4.',
        'page_sha256': {name: sha(out_dir / name) for name in PAGE_FILES},
        'pairs_file': str(pairs_path), 'items': key_items,
    }
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return bundle_id, key_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--seed', type=int, default=20261130)
    parser.add_argument('--long-edge', type=int, default=2048)
    args = parser.parse_args()
    bundle_id, key_path = build(args.pairs, args.out_dir, args.seed, args.long_edge)
    print('bundle', bundle_id)
    print('open', (args.out_dir / 'index.html').resolve())
    print('answer key (do not open before rating)', key_path)


if __name__ == '__main__':
    main()
