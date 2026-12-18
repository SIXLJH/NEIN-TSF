"""Float64 metric/calibration reductions without whole-window RAM copies."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def blocks(base,correction,target):
    if base.shape!=correction.shape or base.shape!=target.shape or base.ndim!=3:
        raise ValueError('Expected three arrays sharing shape [N,C,H].')
    batch=max(1,min(32,1024*1024//int(np.prod(base.shape[1:]))))
    for start in range(0,len(base),batch):
        end=min(start+batch,len(base))
        values=tuple(np.asarray(a[start:end],dtype=np.float64) for a in (base,correction,target))
        if not all(np.isfinite(a).all() for a in values):
            raise FloatingPointError('Nonfinite predictions/targets: no windows dropped.')
        yield values


def coefficients(base,correction,target,low,high):
    num=np.zeros(base.shape[-1],dtype=np.float64);den=num.copy()
    for b,c,t in blocks(base,correction,target):
        num+=np.sum(c*(t-b),axis=(0,1),dtype=np.float64)
        den+=np.sum(c*c,axis=(0,1),dtype=np.float64)
    scalar=0.0 if den.sum()<=1e-18 else float(np.clip(num.sum()/den.sum(),low,high))
    horizon=np.divide(num,den,out=np.ones_like(num),where=den>1e-18)
    return scalar,np.clip(horizon,low,high)


def metrics(base,correction,target,alpha):
    alpha=np.asarray(alpha,dtype=np.float64)
    if alpha.ndim>1 or (alpha.ndim==1 and len(alpha)!=base.shape[-1]):
        raise ValueError('Wrong horizon coefficient shape.')
    se=ae=0.0;count=0
    for b,c,t in blocks(base,correction,target):
        difference=b+c*alpha-t
        se+=float(np.sum(difference*difference,dtype=np.float64))
        ae+=float(np.sum(np.abs(difference),dtype=np.float64));count+=difference.size
    if not count:
        raise ValueError('No evaluation windows.')
    if not np.isfinite([se,ae]).all():
        raise FloatingPointError('Nonfinite metric reduction.')
    return se/count,ae/count


def collect(head,cache,device,batch_size):
    import torch
    base=cache['base'];target=cache['target']
    path=Path(base.filename).parent/'correction_work.npy'
    mode='r+' if path.exists() else 'w+'
    correction=np.lib.format.open_memmap(path,mode=mode,dtype=np.float64,shape=base.shape)
    if correction.shape!=base.shape or correction.dtype!=np.float64:
        raise ValueError('Correction workspace shape/dtype changed.')
    head.to(device).eval()
    with torch.no_grad():
        for start in range(0,len(base),int(batch_size)):
            end=min(start+int(batch_size),len(base))
            args=[torch.as_tensor(cache[k][start:end],dtype=torch.float32,device=device)
                  for k in ('features','scale','support')]
            value=head(*args).cpu().numpy()
            if not np.isfinite(value).all():
                raise FloatingPointError('Nonfinite SPE correction; stopped without filling/dropping.')
            correction[start:end]=value
    correction.flush()
    return base,correction,target


def close_memmaps(*values):
    seen=set()
    def close(value):
        if isinstance(value,dict):
            for v in value.values():close(v)
        elif isinstance(value,(list,tuple)):
            for v in value:close(v)
        elif isinstance(value,np.memmap) and id(value._mmap) not in seen:
            seen.add(id(value._mmap));value._mmap.close()
    for value in values:close(value)
