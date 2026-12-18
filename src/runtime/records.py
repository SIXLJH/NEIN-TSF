"""Append-only experiment records."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import time
import uuid

FIELDS=('run_id','completed_utc','dataset','protocol','bridge','bridge_variant','seq_len','pred_len','seed',
    'device_request','actual_device','torch_version','cuda_build','gpu_name',
    'bridge_patch_len','bridge_dim','bridge_sampled','bridge_heads','bridge_ia','bridge_ca','bridge_stable',
    'bridge_attn_dropout','bridge_axial_dropout','bridge_stable_qk_detach','bridge_global_context',
    'base_val_mse','base_val_mae','val_mse','val_mae','test_mse','test_mae','base_test_mse','base_test_mae',
    'best_forward_val_mse','selected_family','evidence_best_epoch','successful_stage_wall_seconds',
    'data_sha256','code_sha256','config_sha256','all_parameters_json')


@contextmanager
def file_lock(path,timeout=0.0):
    """Acquire a file lock."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b')
    locked=False
    try:
        if os.name=='nt':
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b'\0');handle.flush()
        else:
            import fcntl
        start=time.monotonic()
        while True:
            try:
                handle.seek(0)
                if os.name=='nt':
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                locked=True;break
            except OSError as exc:
                if time.monotonic()-start>=timeout:
                    raise RuntimeError('Another process holds '+str(path)+'. Nothing overwritten.') from exc
                time.sleep(0.05)
        yield
    finally:
        if locked:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def _text(row,header=False):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=FIELDS,delimiter='\t',lineterminator='\n')
    if header:
        w.writeheader()
    w.writerow(row)
    return stream.getvalue()


def make_row(root_manifest,job_name,base,final,completed_utc,seconds):
    cfg=root_manifest['effective_config'];b=cfg['bridge'];on=b['enabled']
    metrics=dict(base_val_mse=base['validation_mse'],base_val_mae=base['validation_mae'],
        val_mse=final['validation_mse'],val_mae=final['validation_mae'],
        test_mse=final['test_mse'],test_mae=final['test_mae'],
        base_test_mse=final['base_test_mse'],base_test_mae=final['base_test_mae'],
        best_forward_val_mse=final['best_forward_validation_mse'])
    if final.get('selection_uses_test') is not False or final.get('test_evaluated_only_after_selection_was_saved') is not True:
        raise RuntimeError('Final summary does not establish validation-only selection before testing.')
    for name,value in metrics.items():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('Invalid/missing result metric '+name+'; no row appended.')
    row=dict(run_id=root_manifest['run_id']+'/'+job_name,completed_utc=completed_utc,
        dataset=cfg['dataset']['name'],protocol=cfg['protocol_version'],bridge_variant=b.get('variant','') if on else '',
        bridge='on' if on else 'off',seq_len=cfg['dataset']['seq_len'],pred_len=final['pred_len'],seed=final['seed'],
        selected_family=final['selected_family'],evidence_best_epoch=final['best_epoch_by_forward_validation'],
        successful_stage_wall_seconds=seconds,data_sha256=root_manifest['data_sha256'],
        code_sha256=root_manifest['code_sha256'],config_sha256=root_manifest['config_sha256'],**metrics)
    row['device_request']=root_manifest['device_request']
    for key in ('actual_device','torch_version','cuda_build','gpu_name'):
        row[key]=final['runtime'][key]
    mapping=dict(bridge_patch_len='patch_len',bridge_dim='hidden_dim',bridge_sampled='output_patches',
        bridge_heads='heads',bridge_ia='ia_layers',bridge_ca='ca_layers',bridge_stable='period_window',
        bridge_attn_dropout='attn_dropout',bridge_axial_dropout='dropout',
        bridge_stable_qk_detach='stable_qk_detach',bridge_global_context='global_context_sampling')
    for key,option in mapping.items():
        row[key]=b.get(option,'') if on else ''
    row['all_parameters_json']=json.dumps(dict(config=cfg,horizon=final['pred_len'],seed=final['seed'],
        device_request=root_manifest['device_request']),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return row


def append_once(path,row):
    path=Path(path)
    if set(row)!=set(FIELDS):
        raise ValueError('Result record schema mismatch.')
    wanted={k:str(v) for k,v in row.items()}
    path.parent.mkdir(parents=True,exist_ok=True)
    with file_lock(path.with_name(path.name+'.lock'),timeout=10):
        nonempty=path.exists() and path.stat().st_size>0
        if nonempty:
            with path.open('rb') as f:
                f.seek(-1,os.SEEK_END)
                if f.read(1)!=b'\n':
                    raise RuntimeError('TXT ends in an incomplete row; it is preserved. Export to a new --summary-file.')
            with path.open('r',encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f,delimiter='\t')
                if reader.fieldnames!=list(FIELDS):
                    raise RuntimeError('TXT has another schema. Choose a new --summary-file; existing file is preserved.')
                for old in reader:
                    if None in old or any(v is None for v in old.values()):
                        raise RuntimeError('TXT contains an incomplete row; it is preserved. Export to a new --summary-file.')
                    if old['run_id']==row['run_id']:
                        if old!=wanted:
                            raise RuntimeError('Same run_id has conflicting parameters/results; no duplicate appended.')
                        return False
        with path.open('a',encoding='utf-8',newline='') as f:
            f.write(_text(row,header=not nonempty));f.flush();os.fsync(f.fileno())
    return True


def write_run_txt(path,row):
    path=Path(path)
    text=_text(row,header=True)
    if path.exists():
        if path.read_text(encoding='utf-8')!=text:
            raise RuntimeError('Per-run result.txt was modified; it is preserved: '+str(path))
        return
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x',encoding='utf-8',newline='') as f:
            f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(str(tmp),str(path))
    finally:
        if tmp.exists():
            tmp.unlink()
