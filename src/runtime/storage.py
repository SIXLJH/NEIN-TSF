"""Paths, metadata and source hashes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT=Path(__file__).resolve().parents[2]


def absolute_path(value):
    anchored=Path(os.path.abspath(os.path.expanduser(os.fspath(value))))
    return Path(os.path.abspath(os.fspath(anchored.resolve())))


def within(path,parent):
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x',encoding='utf-8',newline='\n') as f:
            f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
        os.replace(str(tmp),str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def code_digest():
    paths = [ROOT / 'run.py', ROOT / 'requirements.txt', *(ROOT / 'src').rglob('*.py')]
    paths += [p for p in (ROOT / 'scripts').rglob('*') if p.suffix in ('.json', '.sh', '.bat')]
    return json_digest({p.relative_to(ROOT).as_posix():
        hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sorted(paths)})


def protect_output(path):
    path=absolute_path(path)
    if path==ROOT or path==Path(path.anchor) or any(within(path,ROOT/n) for n in ('src','scripts','tests','dataset')):
        raise ValueError('Output must not be a source/data/project/drive-root directory.')
    return path
