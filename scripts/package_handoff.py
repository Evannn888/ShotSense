"""Snapshot the actual working tree and local assets; stdlib, no Git writes."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'venv', '.venv', '__pycache__', '.pytest_cache', '.agents', '.codex',
        '.aws', 'handoff_packages', 'research_dependencies', 'portable-deps'}
ASSETS = ('data/external_models/image_adaptive_3dlut',
          'data/external_models/deep_white_balance',
          'data/user_photo_diagnostics/quality-stage-v2',
          'data/user_photo_diagnostics/practical-stage-v1',
          'data/external/fivek_current_effect_v1/input_jpeg')
SCENE = 'data/user_photo_diagnostics/scene-analysis-research-v1/'
SCENE_FILES = (SCENE+'mobileclip2_s0_image_fp32.onnx', SCENE+'text_embeddings.npy')
PERSONAL = ('ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg',
            'martin-bennie-MhYU5K4A93I-unsplash.jpg',
            'nir-himi-1P1yaGS_Gek-unsplash.jpg', 'images (2).jpeg', '1.webp')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def excluded(relative):
    return (any(p in SKIP for p in relative.parts)
            or relative.name in ('.DS_Store', 'secrets.toml', 'index.lock')
            or relative.name.startswith('.env')
            or relative.suffix in ('.pem', '.key', '.pyc')
            or relative.parts[:2] == ('.git', 'hooks'))


def selected(root, profile):
    for folder, dirs, files in os.walk(root, followlinks=False):
        parent = Path(folder).relative_to(root)
        dirs[:] = sorted(d for d in dirs if not excluded(parent/d)
                         and (profile == 'research' or parent != Path('.') or d != 'data'))
        for name in dirs[:]:
            if (root/parent/name).is_symlink():
                yield root/parent/name,parent/name
                dirs.remove(name)
        for name in sorted(files):
            path = parent/name
            if not excluded(path):
                yield root/path, path
    if profile == 'portable':
        for directory in ASSETS:
            for path in sorted((root/directory).rglob('*')):
                if path.is_file() and not excluded(path.relative_to(root)):
                    yield path, path.relative_to(root)
        for name in SCENE_FILES:
            path = root/name
            if not path.is_file():
                raise FileNotFoundError('Required runtime asset: '+name)
            yield path, Path(name)


def build(root, output, profile):
    # ponytail: a complete file snapshot preserves uncommitted/untracked work;
    # Git history alone does not contain this project's current state.
    output = Path(output).resolve()
    if not (output.name.endswith('.tar.gz') or output.name.endswith('.tar')):
        raise ValueError('Output must end in .tar or .tar.gz')
    compressed=output.name.endswith('.tar.gz')
    if output.exists():
        raise FileExistsError('Refusing to overwrite '+str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = list(selected(root, profile))
    for name in PERSONAL:
        source = Path.home()/'Downloads'/name
        if source.is_file():
            paths.append((source, Path('data/user_photo_diagnostics/handoff-sources')/name))
    paths = sorted({str(rel): source for source,rel in paths}.items())
    git = subprocess.run(['git','status','--porcelain=v1','--untracked-files=all'],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    head = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True).stdout.strip()
    manifest = {'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
                'profile':profile,'archive_format':'tar.gz' if compressed else 'tar',
                'source_platform':platform.platform(),
                'source_python':sys.version,'git_head':head,'git_status':git,
                'contains_uncommitted_work':True,'files':{},
                'excluded':'virtualenvs, machine agents, secrets, caches, Git hooks; portable additionally excludes bulk data and Mac engine',
                'ubuntu_runtime_validated':False}
    temporary = output.with_suffix(output.suffix+'.partial')
    if temporary.exists():
        raise FileExistsError('Previous partial archive: '+str(temporary))
    with tarfile.open(temporary, 'w:gz' if compressed else 'w', **({'compresslevel':3} if compressed else {})) as archive:
        for index,(rel, source) in enumerate(paths):
            if source.resolve() in (output, temporary):
                continue
            before = source.stat()
            if source.is_symlink():
                record = {'symlink':os.readlink(source)}
            else:
                record = {'bytes':before.st_size,'sha256':sha(source)}
            archive.add(source,arcname='ShotSense/'+rel,recursive=False)
            after = source.stat()
            if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
                raise RuntimeError('Source changed while packaging: '+rel)
            manifest['files'][rel] = record
            if (index+1)%1000==0:
                print(json.dumps({'archived_files':index+1,'total_files':len(paths),
                                  'archive_bytes':temporary.stat().st_size}),flush=True)
        blob = (json.dumps(manifest,indent=2,ensure_ascii=False)+'\n').encode()
        entry = tarfile.TarInfo('ShotSense/.handoff/manifest.json');entry.size=len(blob)
        archive.addfile(entry,io.BytesIO(blob))
    temporary.rename(output)
    checksum = sha(output)
    output.with_name(output.name+'.sha256').write_text(checksum+'  '+output.name+'\n')
    output.with_name(output.name+'.manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'archive':str(output),'bytes':output.stat().st_size,
                      'files':len(manifest['files']),'sha256':checksum},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('portable','research'),default='portable')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(ROOT,args.output,args.profile)
