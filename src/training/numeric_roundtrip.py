"""FP16 round-trip with FP32 overflow fallback."""
import numpy as np

POLICY = 'legacy_fp16_finite_roundtrip_fp32_overflow_v1'


def safe_roundtrip(value):
    value=np.asarray(value,dtype=np.float32)
    if not np.isfinite(value).all():
        raise FloatingPointError('Nonfinite FP32 evidence: stopped, not repaired.')
    with np.errstate(over='ignore',invalid='raise'):
        quantized=value.astype(np.float16).astype(np.float32)
    bad=~np.isfinite(quantized)
    count=int(bad.sum())
    if count:
        quantized[bad]=value[bad]
    return quantized,count
