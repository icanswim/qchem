"""Minimal qchem Trainer extending cosmosis.learning.Trainer for PyG & VGAE models."""

import logging

import torch
from torch.utils.data import DataLoader

from cosmosis.learning import Trainer
from qchem.model import EncoderLoss

logger = logging.getLogger(__name__)


class QTrainer(Trainer):
    """Trainer with support for PyG Batch objects and EncoderLoss (VGAE / ARVGA)."""

    def _batch_size(self, batch, target: torch.Tensor | None) -> int:
        if hasattr(batch, "num_graphs"):
            return int(batch.num_graphs)
        if target is not None and target.ndim > 0:
            return int(target.size(0))
        return 1

    def run_epoch(self, loader: DataLoader, train: bool = False) -> tuple[float, float | None]:
        """Run one pass over `loader`, handling both standard losses and EncoderLoss."""
        if self.criterion is None:
            raise RuntimeError("QTrainer.criterion must be set to run training or evaluation.")
        if train and self.optimizer is None:
            raise RuntimeError("QTrainer.optimizer must be set for training.")

        is_encoder_loss = isinstance(self.criterion, EncoderLoss)
        self.model.train(train)
        total_loss = 0.0
        total_samples = 0
        all_preds: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []

        with torch.set_grad_enabled(train):
            for batch in loader:
                batch = self._move_to_device(batch)
                y_pred = self.model(batch)

                if is_encoder_loss:
                    loss, y_pred, y = self.criterion(*y_pred, batch, train=train)
                else:
                    y = self._extract_target(batch)
                    loss = self.criterion(y_pred, y)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()

                bs = self._batch_size(batch, y)
                total_loss += loss.item() * bs
                total_samples += bs
                if self.metric_fn is not None:
                    all_preds.append(y_pred.detach().cpu())
                    all_targets.append(y.detach().cpu())

        if total_samples == 0:
            logger.warning("Empty dataloader encountered; returning NaN loss.")
            return float("nan"), None

        avg_loss = total_loss / total_samples
        score = (
            self.metric_fn(torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0))
            if self.metric_fn is not None
            else None
        )
        return avg_loss, score