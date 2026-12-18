from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class LabeledDataset(Dataset):
    """Forecast samples with x shaped [N, C, L] and flattened targets."""

    def __init__(self, x: Any, y: Any) -> None:
        self.lazy = bool(getattr(x, 'is_lazy_window', False))
        if self.lazy != bool(getattr(y, 'is_lazy_window', False)):
            raise ValueError('Both histories and targets must use the same window representation.')
        self.x = x if self.lazy else self._to_float_tensor(x)
        self.y = y if self.lazy else self._to_float_tensor(y)

        if self.x.shape[0] != self.y.shape[0]:
            raise ValueError(
                f"x and y must contain the same number of samples, got "
                f"{self.x.shape[0]} and {self.y.shape[0]}."
            )

    @staticmethod
    def _to_float_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if isinstance(value, np.ndarray):
            return torch.from_numpy(np.asarray(value, dtype=np.float32)).contiguous()
        return torch.as_tensor(value, dtype=torch.float32).contiguous()

    def transform(self, x: Any) -> torch.Tensor:
        return self._to_float_tensor(x)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.lazy:
            return self._to_float_tensor(self.x[idx]), self._to_float_tensor(self.y[idx])
        return self.x[idx], self.y[idx]
