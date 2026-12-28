from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from lightning.pytorch.callbacks import Callback

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer


class AttentionPenaltyMonitor(Callback):
    """Schedule of the weight of AMICI's attention entropy penalty.

    The weight is 0 before ``epoch_start``, goes from ``start_val`` to ``end_val`` until
    ``epoch_end`` and stays at ``end_val`` afterwards.

    Parameters
    ----------
    epoch_start
        First epoch with a penalty.
    epoch_end
        Epoch from which the weight is constant.
    start_val
        Weight at ``epoch_start``.
    end_val
        Weight from ``epoch_end`` on.
    flavor
        Interpolate on a ``"log"`` or a ``"linear"`` scale.

    Examples
    --------
    >>> model.train(callbacks=[AttentionPenaltyMonitor(epoch_start=10, epoch_end=30)])
    """

    def __init__(
        self,
        epoch_start: int = 10,
        epoch_end: int = 30,
        start_val: float = 1e-4,
        end_val: float = 1e-3,
        flavor: Literal["log", "linear"] = "log",
    ):
        super().__init__()
        if flavor not in ("log", "linear"):
            raise ValueError(f"`flavor` must be 'log' or 'linear', got {flavor!r}.")
        if flavor == "log" and min(start_val, end_val) <= 0:
            raise ValueError("`start_val` and `end_val` must be positive with `flavor='log'`.")
        self.epoch_start = epoch_start
        self.epoch_end = epoch_end
        self.start_val = start_val
        self.end_val = end_val
        self.flavor = flavor

    def get_coef(self, epoch: int) -> float:
        """Return the weight of the penalty at an epoch."""
        if epoch < self.epoch_start:
            return 0.0
        if epoch >= self.epoch_end:
            return self.end_val
        n_epochs = self.epoch_end - self.epoch_start
        step = epoch - self.epoch_start
        if self.flavor == "linear":
            return self.start_val + (self.end_val - self.start_val) * step / n_epochs
        # The last epoch of the log schedule already reaches `end_val`, as in the original code.
        fraction = step / max(n_epochs - 1, 1)
        return self.start_val * (self.end_val / self.start_val) ** fraction

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Set the weight for the epoch."""
        pl_module.module.attention_penalty_coef = self.get_coef(pl_module.current_epoch)
