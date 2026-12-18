"""Synthetic tensor update and strict reconstruction checks."""
from __future__ import annotations

from pathlib import Path
import tempfile

def check(cfg,device_request,seed,horizon):
    import torch
    from ..model import NEINTSF
    from .randomness import choose_device, set_seed
    from .pipeline_utils import BASE_ARTIFACT_TYPE,load_generated_base_model
    set_seed(seed)
    device=torch.device(choose_device(device_request))
    channels=cfg['dataset']['channel_count']
    model=NEINTSF(channels,cfg['dataset']['seq_len'],cfg['model']['hid_dim'],horizon,
                  cfg['model']['use_revin'],bridge_config=cfg['bridge']).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    x=torch.randn(2,channels,cfg['dataset']['seq_len'],device=device)
    target=torch.randn(2,channels*horizon,device=device)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    prediction,_=model(x);loss=(prediction-target).square().mean()
    if prediction.shape!=target.shape or not bool(torch.isfinite(loss)):
        raise RuntimeError('Invalid synthetic prediction/loss.')
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise RuntimeError('Nonfinite synthetic gradient.')
    optimizer.step()
    if cfg['bridge']['enabled'] and torch.equal(before['bridge.readout.weight'],model.state_dict()['bridge.readout.weight']):
        raise RuntimeError('Bridge readout did not update.')
    model.eval()
    with torch.no_grad():
        expected=model(x)[0]
    with tempfile.TemporaryDirectory(prefix='nein_unified_check_') as d:
        path=Path(d)/'base.pt'
        torch.save(dict(method='NEIN-TSF',artifact_type=BASE_ARTIFACT_TYPE,
            from_random_initialization=True,selection_uses_test=False,data_sha256='SYNTHETIC_CONTRACT_ONLY',
            pred_len=horizon,seed=seed,dataset=cfg['dataset']['name'],model_config=model.model_config(),
            architecture_extension=model.architecture_extension(),model_state_dict=model.state_dict()),path)
        restored,_=load_generated_base_model(path,device,data_sha256='SYNTHETIC_CONTRACT_ONLY',
            pred_len=horizon,seed=seed,expected_config=cfg)
        with torch.no_grad():
            actual=restored(x)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        if any(p.requires_grad for p in restored.parameters()):
            raise RuntimeError('Evidence-stage restored backbone was not fully frozen.')
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    print('[REAL CHECK PASS] unified Bridge='+str(cfg['bridge']['enabled'])+' forward/backward/Adam/strict reload on '+str(device))
    print('One-step peak allocated GiB:',torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None)
    print('Synthetic check only; no training accuracy, full-pipeline VRAM or efficiency result; no weights retained.')
