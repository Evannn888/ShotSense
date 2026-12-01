import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from scripts import package_handoff as pack
from scripts.check_handoff import verify_manifest


@pytest.mark.parametrize('filename',['snapshot.tar.gz','snapshot.tar'])
def test_snapshot_preserves_uncommitted_files_excludes_machine_state_and_detects_damage(tmp_path, monkeypatch, filename):
    root=tmp_path/'source';root.mkdir()
    for name,content in {'src/new_untracked.py':'# latest work', '.git/HEAD':'ref: refs/heads/main',
                         '.env':'secret', '.streamlit/secrets.toml':'secret',
                         'venv/bin/python':'mac binary', '.git/hooks/pre-commit':'hook',
                         'data/raw/private.dng':'bulk', 'HANDOFF.zh-CN.md':'notes',
                         **{p:'asset' for p in pack.SCENE_FILES}}.items():
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
    monkeypatch.setattr(pack,'PERSONAL',())
    run=pack.subprocess.run
    monkeypatch.setattr(pack.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='snapshot') if a[0][0]=='git' else run(*a,**k))
    archive=tmp_path/filename;pack.build(root,archive,'portable')
    extracted=tmp_path/'extracted';extracted.mkdir()
    with tarfile.open(archive) as tar:
        names=tar.getnames()
        assert 'ShotSense/src/new_untracked.py' in names and 'ShotSense/.git/HEAD' in names
        assert all('/.env' not in n and '/venv/' not in n and '/hooks/' not in n and 'secrets.toml' not in n and '/data/raw/' not in n for n in names)
        tar.extractall(extracted)
    project=extracted/'ShotSense';manifest=project/'.handoff/manifest.json'
    verify_manifest(project,manifest)
    assert pack.sha(archive)==archive.with_name(archive.name+'.sha256').read_text().split()[0]
    (project/'src/new_untracked.py').write_text('corrupt')
    with pytest.raises(ValueError,match='Snapshot mismatch'):
        verify_manifest(project,manifest)
    with pytest.raises(FileExistsError):pack.build(root,archive,'portable')
    research={str(p) for _,p in pack.selected(root,'research')}
    assert 'data/raw/private.dng' in research and '.env' not in research
