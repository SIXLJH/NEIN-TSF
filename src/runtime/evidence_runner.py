"""Run stages and record results."""
from __future__ import annotations

from datetime import datetime,timezone
import time
import uuid
import shutil
from pathlib import Path
from types import SimpleNamespace

from ..layers.bridge_config import normalize_bridge
from ..data.protocol import window_counts
from .process import installed_versions, module_command, run_stage
from .storage import absolute_path, code_digest, digest_file, json_digest, read_json, write_json
from .records import append_once, file_lock, make_row, write_run_txt


def job_name(manifest,horizon,seed):
    return f'h{horizon}_seed{seed}'


def disk_check(cfg,info,horizons,root):
    if cfg['evidence']['numeric_policy']=='legacy_fp16_strict':
        return
    peak=0
    for h in horizons:
        counts=window_counts(cfg['dataset']['split'],info['rows'],cfg['dataset']['seq_len'],h)
        channels=cfg['dataset']['channel_count']
        size=channels*sum(n*((45 if split=='train' else 44)*h+8) for split,n in counts.items())
        size+=channels*(counts['validation']+counts['test'])*h*8
        peak=max(peak,size)
    existing=root.parent
    while not existing.exists():
        existing=existing.parent
    free=shutil.disk_usage(existing).free
    required=int(peak*1.1)+2*2**30
    print(f'[DISK PREFLIGHT] peak cache/work estimate={peak/2**30:.1f} GiB; required with margin={required/2**30:.1f} GiB; free={free/2**30:.1f} GiB.',flush=True)
    if free<required:
        raise RuntimeError('Insufficient disk space for disk-backed evidence. Choose an output-dir on a larger disk; no training started.')


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_manifest(root,manifest):
    if manifest.get('schema')!='nein_tsf_unified_run_v1':
        raise RuntimeError('This is not a unified-version run directory.')
    path=root/'effective_config.json'
    if digest_file(path)!=manifest['config_file_sha256']:
        raise RuntimeError('Saved effective_config.json changed.')
    cfg=read_json(path)
    if cfg!=manifest['effective_config'] or json_digest(cfg)!=manifest['config_sha256']:
        raise RuntimeError('Manifest parameter snapshot differs from the actual saved configuration.')


def commands(cfg_path,data,horizon,seed,device,job,evidence_name='02_evidence'):
    cfg_path=absolute_path(cfg_path);data=absolute_path(data);job=absolute_path(job)
    common=['--config',str(cfg_path),'--data-file',str(data),'--pred-len',str(horizon),'--seed',str(seed),'--device',device]
    base=module_command('src.training.base',*common,'--output-dir',job/'01_base')
    evidence=module_command('src.training.evidence',*common,'--output-dir',job/evidence_name)
    return base,evidence


def verify_done(path,manifest,horizon,seed):
    done=read_json(path)
    expected=dict(config_sha256=manifest['config_sha256'],code_sha256=manifest['code_sha256'],
                  data_sha256=manifest['data_sha256'],horizon=horizon,seed=seed)
    if any(done.get(k)!=v for k,v in expected.items()):
        raise RuntimeError('Completed-stage identity differs: '+str(path))
    if not done.get('files'):
        raise RuntimeError('Missing completed-stage hashes: '+str(path))
    for name,sha in done['files'].items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise RuntimeError('Unsafe stage file path.')
        artifact=path.parent/rel
        if not artifact.is_file() or digest_file(artifact)!=sha:
            raise RuntimeError('Completed artifact is missing/changed: '+str(artifact))
    return done


def finish_stage(done_path,manifest,horizon,seed,files,seconds):
    hashes={str(p.relative_to(done_path.parent).as_posix()):digest_file(p) for p in files}
    done=dict(config_sha256=manifest['config_sha256'],code_sha256=manifest['code_sha256'],
        data_sha256=manifest['data_sha256'],horizon=horizon,seed=seed,files=hashes,
        wall_seconds=seconds,completed_utc=now())
    write_json(done_path,done)
    return done


def validate_summaries(manifest,horizon,seed,base,final):
    wanted=normalize_bridge(manifest['effective_config'].get('bridge'),manifest['effective_config']['dataset']['seq_len'])
    for value in (base,final):
        if (value.get('dataset')!=manifest['effective_config']['dataset']['name'] or value.get('pred_len')!=horizon or value.get('seed')!=seed
                or value.get('data_sha256')!=manifest['data_sha256']):
            raise RuntimeError('Stage summary/data/job identity mismatch.')
        actual=normalize_bridge(value.get('architecture_extension'),manifest['effective_config']['dataset']['seq_len'])
        if actual!=wanted:
            raise RuntimeError('Summary Bridge settings differ from the effective parameters.')


def publish_job(root,manifest,horizon,seed,summary_file):
    name=job_name(manifest,horizon,seed);job=root/name
    d1=verify_done(job/'01_base_done.json',manifest,horizon,seed)
    d2=verify_done(job/'02_evidence_done.json',manifest,horizon,seed)
    base=read_json(job/'01_base/results/base_summary.json')
    evidence_name=manifest['jobs'][name].get('evidence_directory','02_evidence')
    final=read_json(job/evidence_name/'results/final_summary.json')
    validate_summaries(manifest,horizon,seed,base,final)
    row=make_row(manifest,name,base,final,d2['completed_utc'],d1['wall_seconds']+d2['wall_seconds'])
    write_json(job/'result_row.json',row)
    write_run_txt(job/'result.txt',row)
    added=append_once(summary_file,row)
    print(('[TXT APPENDED] ' if added else '[TXT ALREADY RECORDED] ')+str(summary_file),flush=True)
    return row


def log_path(job,stage):
    path=job/(stage+'.log')
    return path if not path.exists() else job/(stage+'_'+uuid.uuid4().hex[:6]+'.log')


def execute_job(root,manifest,horizon,seed,args):
    name=job_name(manifest,horizon,seed);job=root/name
    job.mkdir(exist_ok=True)
    state=manifest['jobs'].setdefault(name,dict(status='pending',evidence_directory='02_evidence'))
    cfg_path=root/'effective_config.json'
    done1=job/'01_base_done.json';done2=job/'02_evidence_done.json'
    if done1.is_file():
        verify_done(done1,manifest,horizon,seed)
        print('[REUSE VERIFIED STAGE 1]',job/'01_base',flush=True)
    else:
        if (job/'01_base').exists() and any((job/'01_base').iterdir()):
            raise RuntimeError('Stage 1 is incomplete. Choose a new output directory.')
        state.update(status='running',current_stage='01_base');write_json(root/'run_manifest.json',manifest)
        command=commands(cfg_path,manifest['data_file'],horizon,seed,args.device,job)[0]
        state['base_command']=command;write_json(root/'run_manifest.json',manifest)
        start=time.perf_counter();run_stage('01_base',command,log_path(job,'01_base'))
        files=[job/'01_base/checkpoints/base_validation_selected.pt',job/'01_base/results/base_summary.json']
        files.extend([job/'01_base/checkpoints/pretraining_from_random_init.pt',
                          job/'01_base/results/base_validation_history.csv'])
        finish_stage(done1,manifest,horizon,seed,files,time.perf_counter()-start)
    if done2.is_file():
        verify_done(done2,manifest,horizon,seed)
        print('[REUSE VERIFIED STAGE 2]',job,flush=True)
    else:
        evidence_name=state['evidence_directory']
        if (job/evidence_name).exists() and any((job/evidence_name).iterdir()):
            old=evidence_name
            evidence_name='02_evidence_retry_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
            state.setdefault('preserved_incomplete_attempts',[]).append(old)
            state['evidence_directory']=evidence_name
        state.update(status='running',current_stage='02_evidence')
        command=commands(cfg_path,manifest['data_file'],horizon,seed,args.device,job,evidence_name)[1]
        state['evidence_command']=command;write_json(root/'run_manifest.json',manifest)
        start=time.perf_counter();run_stage('02_evidence',command,log_path(job,evidence_name))
        out=job/evidence_name
        finish_stage(done2,manifest,horizon,seed,[out/'checkpoints/final_validation_selected_model.pt',
            out/'checkpoints/evidence_head_validation_selected.pt',out/'results/final_summary.json',
            out/'results/selection_before_test.json',out/'results/evidence_validation_history.csv',
            out/'results/data_manifest.json'],time.perf_counter()-start)
    row=publish_job(root,manifest,horizon,seed,absolute_path(args.summary_file))
    state.update(status='completed',result_row=str((job/'result_row.json').relative_to(root)))
    state.pop('current_stage',None);write_json(root/'run_manifest.json',manifest)
    return row


def run(spec,root):
    from ..data.windows import load_series
    cfg=spec['training']
    horizons=spec['horizons']
    args=SimpleNamespace(device=spec['device'],seeds=spec['seeds'],summary_file=root/'stage_results.txt')
    data=Path(spec['data_file'])
    info=load_series(data,cfg['dataset'],max(horizons))[-1]
    if info['data_sha256']!=spec['data_sha256']:
        raise RuntimeError('CSV bytes changed during preparation.')
    disk_check(cfg,info,horizons,root)
    core_sha=code_digest()
    root.mkdir(parents=True,exist_ok=True)
    with file_lock(root/'.run.lock',timeout=0):
        if (root/'run_manifest.json').exists():
            manifest=read_json(root/'run_manifest.json')
            verify_manifest(root,manifest)
            checks=dict(code_sha256=core_sha,config_sha256=json_digest(cfg),data_sha256=info['data_sha256'],
                        horizons=horizons,seeds=args.seeds,device_request=args.device)
            if any(manifest.get(k)!=v for k,v in checks.items()):
                raise RuntimeError('Resume parameters/code/data differ from the saved run. Use a new run for changed parameters.')
            if digest_file(root/'effective_config.json')!=manifest['config_file_sha256']:
                raise RuntimeError('Saved effective_config.json changed.')
            manifest['data_file']=str(data)
            if 'error' in manifest:
                manifest.setdefault('error_history',[]).append(dict(error=manifest.pop('error'),recorded_utc=now()))
        else:
            write_json(root/'effective_config.json',cfg)
            manifest=dict(schema='nein_tsf_unified_run_v1',run_id=uuid.uuid4().hex,effective_config=cfg,
                config_sha256=json_digest(cfg),config_file_sha256=digest_file(root/'effective_config.json'),
                code_sha256=core_sha,data_file=str(data),data_sha256=info['data_sha256'],horizons=horizons,
                seeds=args.seeds,device_request=args.device,
                from_random_initialization=True,external_pretrained_checkpoint_used=False,
                selection_uses_test=False,dependencies=installed_versions(),started_utc=now(),jobs={})
        manifest['status']='running';write_json(root/'run_manifest.json',manifest)
        try:
            for h in horizons:
                for seed in args.seeds:
                    execute_job(root,manifest,h,seed,args)
            manifest['status']='completed'
        except BaseException as exc:
            manifest.update(status='failed',error=repr(exc))
            for state in manifest['jobs'].values():
                if state.get('status')=='running':
                    state.update(status='failed',error=repr(exc))
            raise
        finally:
            manifest['updated_utc']=now();write_json(root/'run_manifest.json',manifest)
    return manifest
