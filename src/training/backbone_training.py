"""NEIN-TSF backbone training."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..model import NEINTSF
from ..layers.bridge_config import normalize_bridge
from .randomness import set_seed
from ..runtime.storage import write_json
from .pipeline_utils import BASE_ARTIFACT_TYPE
from ..data.batches import LabeledDataset


def device_for(request):
    device = torch.device(request)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Use cuda:0 or cpu.')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available; use the existing CV2 environment.')
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        device = torch.device('cuda', torch.cuda.current_device())
        gpu = torch.cuda.get_device_name(device)
    else:
        gpu = None
    print(f'[DEVICE] {device} {gpu or ""} | PyTorch={torch.__version__}')
    return device


def model_options(cfg, horizon):
    ds = cfg['dataset']
    options = dict(num_channels=ds['channel_count'], seq_len=ds['seq_len'],
                   hid_dim=cfg['model']['hid_dim'], pred_horizon=horizon, use_revin=cfg['model']['use_revin'])
    bridge = normalize_bridge(cfg.get('bridge'), ds['seq_len'])
    if bridge is not None:
        options['bridge_config'] = bridge
    return options


def new_model(cfg, horizon, seed, device):
    set_seed(seed)
    return NEINTSF(**model_options(cfg, horizon)).to(device)


@torch.no_grad()
def evaluate(model, histories, labels, device, horizon, batch_size):
    """Measure all windows and report four chronological and four lead-time bins."""
    model.eval()
    n = len(histories)
    if n < 4 or len(labels) != n or horizon < 4:
        raise ValueError('Invalid evaluation split.')
    time_bounds = np.linspace(0, n, 5, dtype=np.int64)
    lead_bounds = np.linspace(0, horizon, 5, dtype=np.int64)
    sq = ab = 0.0
    size = 0
    time_sums, lead_sums = np.zeros(4), np.zeros(4)
    time_sizes, lead_sizes = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    for begin in range(0, n, batch_size):
        end = min(begin + batch_size, n)
        x = torch.from_numpy(histories[begin:end]).to(device)
        prediction = model(x)[0].cpu().numpy().reshape(end - begin, -1, horizon)
        target = labels[begin:end].reshape(prediction.shape)
        difference = prediction.astype(np.float64) - target
        if not np.isfinite(difference).all():
            raise FloatingPointError(f'Nonfinite forecast/target at positions {begin}:{end}; no rows dropped.')
        squared = np.square(difference)
        sq += squared.sum()
        ab += np.abs(difference).sum()
        size += squared.size
        for i in range(4):
            lo, hi = max(begin, time_bounds[i]), min(end, time_bounds[i + 1])
            if hi > lo:
                chunk = squared[lo - begin:hi - begin]
                time_sums[i] += chunk.sum()
                time_sizes[i] += chunk.size
            chunk = squared[:, :, lead_bounds[i]:lead_bounds[i + 1]]
            lead_sums[i] += chunk.sum()
            lead_sizes[i] += chunk.size
    return dict(mse=float(sq / size), mae=float(ab / size), n_windows=n,
                chronological_quarter_mse=(time_sums / time_sizes).tolist(),
                forecast_horizon_quarter_mse=(lead_sums / lead_sizes).tolist())


def loss_for(prediction, target, kind, horizon, weight):
    diff = prediction - target
    mse = diff.square().mean()
    if kind == 'mse':
        return mse
    h = torch.arange(1, horizon + 1, device=diff.device, dtype=torch.float64)
    w = (1.0 + math.pi / 4 - torch.atan(h)).to(diff.dtype)
    return mse + weight * (diff.reshape(diff.shape[0], -1, horizon).abs() * w).mean()


def clean_update(model, optimizer, xb, yb, horizon, opt, auxiliary_loss=None):
    optimizer.zero_grad(set_to_none=True)
    objective = loss_for(model(xb)[0], yb, opt['loss'], horizon, opt['horizon_weight'])
    objective.backward()
    total = objective.detach()
    if auxiliary_loss is not None:
        extra = auxiliary_loss(model, xb, yb)
        extra.backward()
        total = total + extra.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), opt['clip_norm'], error_if_nonfinite=True)
    optimizer.step()
    return total


def fit_clean(model, train_pair, validation_pair, device, horizon, seed, opt, out, on_epoch,
              *, auxiliary_loss=None):
    """Plain clean forecasting, keeping epoch 0 as a valid checkpoint candidate."""
    set_seed(seed)
    model.requires_grad_(True)
    val = lambda: evaluate(model, *validation_pair, device, horizon, opt['eval_batch'])
    metrics = val()
    initial = metrics
    best_epoch, stale = 0, 0
    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [dict(epoch=0, selected=True, validation=initial, lr=opt['lr'])]
    print(f'[INITIAL] VAL MSE={initial["mse"]:.9f} MAE={initial["mae"]:.9f}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt['lr'], weight_decay=opt['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=1,
                                                         min_lr=opt['lr'] * .05)
    loader = DataLoader(LabeledDataset(*train_pair), batch_size=opt['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0,
                        pin_memory=device.type == 'cuda')
    for epoch in range(1, opt['epochs'] + 1):
        started = time.perf_counter()
        model.train()
        running_loss = torch.zeros((), device=device)
        total = 0
        used_lr = optimizer.param_groups[0]['lr']
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            objective = clean_update(model, optimizer, xb, yb, horizon, opt, auxiliary_loss)
            running_loss += objective * len(xb)
            total += len(xb)
        objective_mean = float(running_loss / total)
        if not math.isfinite(objective_mean):
            raise FloatingPointError(f'Nonfinite clean training loss at epoch {epoch}.')
        score = val()
        sched.step(score['mse'])
        improved = score['mse'] < metrics['mse']
        if improved:
            best_epoch, stale, metrics = epoch, 0, score
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        row = dict(epoch=epoch, training_loss=objective_mean, lr=used_lr, selected=improved,
                   validation=score, seconds=time.perf_counter() - started)
        history.append(row)
        write_json(out / 'clean_validation_history.json', history)
        on_epoch(row)
        print(f'[CLEAN {epoch:02d}/{opt["epochs"]}] loss={objective_mean:.9f} '
              f'VAL={score["mse"]:.9f}/{score["mae"]:.9f} best={best_epoch} lr={used_lr:g}')
        if stale >= opt['patience']:
            break
    model.load_state_dict(best, strict=True)
    return metrics, best_epoch, initial, len(history) - 1


def save_base(path, model, cfg, horizon, seed, sha, recipe, metrics, epoch, initial_sha):
    payload = dict(method='NEIN-TSF', artifact_type=BASE_ARTIFACT_TYPE, protocol_version=cfg['protocol_version'],
                   from_random_initialization=True, experiment_trained_from_fresh_random_weights=(recipe == 'clean_only'),
                   external_pretrained_checkpoint_used=False, selection_uses_test=False,
                   dataset=cfg['dataset']['name'], data_sha256=sha, pred_len=horizon, seed=seed,
                   base_recipe=recipe, source_initialization_sha256=initial_sha, selected_epoch_one_based=epoch,
                   best_epoch_by_validation=epoch - 1, best_val_mse=metrics['mse'], best_val_mae=metrics['mae'],
                   model_config=model.model_config(), architecture_extension=model.architecture_extension(),
                   model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
    tmp = path.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def smoke(model, train, device, horizon):
    model.requires_grad_(True).train()
    xb = torch.from_numpy(train[0][:1]).to(device)
    yb = torch.from_numpy(train[1][:1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    value = loss_for(model(xb)[0], yb, 'mse', horizon, 0.)
    if not torch.isfinite(value):
        raise FloatingPointError('Nonfinite diagnostic loss.')
    opt.zero_grad(set_to_none=True)
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    print('[CHECK OK] Strict architecture load and real one-step train pass. No files or test labels used.')
