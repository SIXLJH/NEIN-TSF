"""Light bridge settings."""
from __future__ import annotations

import copy
import math
from pathlib import Path

from ..runtime.storage import digest_file

INTEGER_KEYS=('patch_len','hidden_dim','output_patches','period_window','heads','ia_layers','ca_layers')
FLOAT_KEYS=('attn_dropout','dropout')
BOOL_KEYS=('stable_qk_detach','global_context_sampling')
OPTION_KEYS=('enabled','variant','interaction_mode','seq_len',*INTEGER_KEYS,*FLOAT_KEYS,*BOOL_KEYS)


def normalize_bridge(value,seq_len):
    if not value:
        return None
    value=copy.deepcopy(value)
    if 'options' in value:
        value=dict(value['options'],enabled=bool(value.get('enabled',True)))
    if value.get('enabled',True) is False:
        return None
    unknown=set(value)-set(OPTION_KEYS)
    if unknown:
        raise ValueError('Unknown Bridge keys: '+str(sorted(unknown)))
    value['enabled']=True
    value.setdefault('variant','ett_extended')
    value.setdefault('interaction_mode','bridge_hybrid')
    value.setdefault('seq_len',int(seq_len))
    value.setdefault('dropout',0.0)
    value.setdefault('stable_qk_detach',False)
    value.setdefault('global_context_sampling',False)
    if value['variant'] not in ('ett_extended','ecl_legacy') or value['interaction_mode']!='bridge_hybrid':
        raise ValueError('Unsupported Bridge kernel/interaction mode.')
    legacy = value['variant']=='ecl_legacy'
    if legacy:
        ignored = ('heads','ia_layers','ca_layers','attn_dropout')
        if any(value.get(k) is not None for k in ignored):
            raise ValueError('Legacy Bridge has one axial exchange and no heads/IA/CA/attention-dropout controls; use none.')
        for key in ignored:
            value.pop(key,None)
    integer_keys = INTEGER_KEYS[:4] if legacy else INTEGER_KEYS
    for key in integer_keys:
        raw=value.get(key)
        if isinstance(raw,bool) or not isinstance(raw,int):
            raise ValueError('Missing/integer Bridge option '+key+'; see scripts/presets.json.')
    if value['seq_len']!=int(seq_len):
        raise ValueError('Bridge/backbone sequence length mismatch.')
    for key in integer_keys:
        if key == 'ca_layers':
            continue
        if value[key]<1:
            raise ValueError('Bridge '+key+' must be >=1.')
    if not legacy and value['ca_layers']<0:
        raise ValueError('Bridge ca_layers must be >=0.')
    if not legacy and int(seq_len)%value['patch_len']:
        raise ValueError('Bridge seq_len must be divisible by patch_len; no silent padding.')
    if not legacy and value['hidden_dim']%value['heads']:
        raise ValueError('Bridge hidden_dim must be divisible by heads.')
    if value['output_patches']>math.ceil(int(seq_len)/value['patch_len']):
        raise ValueError('Bridge output_patches exceeds the number of input patches.')
    if legacy and (value['patch_len']<2 or value['hidden_dim']<4):
        raise ValueError('Legacy Bridge needs patch_len>=2 and hidden_dim>=4.')
    for key in (('dropout',) if legacy else FLOAT_KEYS):
        raw=value.get(key)
        if not isinstance(raw,(int,float)) or not math.isfinite(raw) or not 0<=raw<1:
            raise ValueError('Bridge '+key+' must be finite in [0,1).')
        value[key]=float(raw)
    for key in BOOL_KEYS:
        if not isinstance(value[key],bool):
            raise ValueError('Bridge '+key+' must be a boolean.')
    return value


def architecture_extension(bridge):
    if not bridge:
        return None
    options={k:v for k,v in bridge.items() if k!='enabled'}
    return dict(name='nein_bridge_hybrid_v1',enabled=True,options=options,
        vendor_sha256=digest_file(Path(__file__).with_name('bridge.py')))
