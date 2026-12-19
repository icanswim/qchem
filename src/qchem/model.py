"""Minimal PyTorch Geometric models and VGAE losses built on cosmosis.model."""

from functools import lru_cache
import inspect
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import NNConv, conv, models as pygmodels, norm, pool
from torch_geometric.utils import batched_negative_sampling

from cosmosis.model import CModel, FFNet, ff_unit

MAX_LOGSTD = 10.0
EPS = 1e-7


@lru_cache(maxsize=64)
def _forward_params(cls: type[nn.Module]) -> frozenset[str]:
    """Cache forward() parameter names per layer class to avoid per-step inspection."""
    return frozenset(inspect.signature(cls.forward).parameters)


def gonv_unit(
    in_channels: int,
    out_channels: int,
    convolution: str = "SAGEConv",
    normal: str | None = "LayerNorm",
    conv_act: str | None = "ReLU",
    dropout: float | None = 0.1,
    layer_param: dict[str, Any] | None = None,
    norm_param: dict[str, Any] | None = None,
) -> nn.Sequential:
    """Graph convolution block: Conv -> optional Norm -> optional Activation -> optional Dropout."""
    conv_cls = NetConv if convolution == "NetConv" else getattr(conv, convolution)
    layers: list[nn.Module] = [conv_cls(in_channels, out_channels, **(layer_param or {}))]
    if normal is not None:
        layers.append(getattr(norm, normal)(out_channels, **(norm_param or {})))
    if conv_act is not None:
        layers.append(getattr(nn, conv_act)())
    if dropout is not None:
        layers.append(nn.Dropout(p=dropout))
    return nn.Sequential(*layers)


class NetConv(nn.Module):
    """NNConv wrapper with an internal edge-feature network."""

    def __init__(self, in_channels: int, out_channels: int, edge_features: int = 0, aggr: str = "mean"):
        super().__init__()
        edge_net = ff_unit(edge_features, in_channels * out_channels)
        self.conv = NNConv(in_channels, out_channels, edge_net, aggr=aggr)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        return self.conv(x, edge_index, edge_attr)


class GModel(CModel):
    """Base graph neural network built on cosmosis.model.CModel."""

    def __init__(
        self,
        edge_attr: Sequence[str] = (),
        pooling: str | None = None,
        activation: str | None = None,
        ffn_param: dict[str, Any] | None = None,
        data_keys: Sequence[str] = ("x",),
        **base_kwargs: Any,
    ):
        super().__init__(data_keys=data_keys, **base_kwargs)
        self.edge_attr = tuple(edge_attr)
        self.pooling = getattr(pool, pooling) if pooling else None
        self.activation = getattr(nn, activation)() if activation else None
        self.ffnet = FFNet(**ffn_param) if ffn_param else None

    @staticmethod
    def _get(data: Any, key: str, default: Any = None) -> Any:
        return data.get(key, default) if isinstance(data, dict) else getattr(data, key, default)

    @staticmethod
    def _call_layer(
        layer: nn.Module,
        x: torch.Tensor,
        edge_index: torch.Tensor | None,
        edge_attr: torch.Tensor | None,
        batch: torch.Tensor | None,
    ) -> torch.Tensor:
        params = _forward_params(type(layer))
        if "batch" in params:
            return layer(x, batch=batch)
        if "edge_index" in params and "edge_attr" in params:
            return layer(x, edge_index=edge_index, edge_attr=edge_attr)
        if "edge_index" in params:
            return layer(x, edge_index=edge_index)
        return layer(x)

    def _prepare_inputs(
        self,
        data: Any,
        edge_index: torch.Tensor | None,
        edge_attr: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if torch.is_tensor(data):
            return data, edge_index, edge_attr, None

        skip = {"edge_index", "batch"}
        if self.target_key is not None:
            skip.add(self.target_key)

        x_parts: list[torch.Tensor] = []
        edge_parts: list[torch.Tensor] = []

        if self.embeddings:
            for key, emb in self.embed_features(data).items():
                (edge_parts if key in self.edge_attr else x_parts).append(emb)
                skip.add(key)

        for key in self.edge_attr:
            if key not in skip:
                val = self._get(data, key)
                if val is not None:
                    edge_parts.append(val)
                skip.add(key)

        if edge_parts:
            edge_attr = torch.cat(edge_parts, dim=-1)

        if isinstance(data, dict):
            edge_index = data.get("edge_index", edge_index)
            x_parts.extend(v for k, v in data.items() if k not in skip)
        elif self.data_keys and all(hasattr(data, k) for k in self.data_keys):
            edge_index = getattr(data, "edge_index", edge_index)
            x_parts.extend(getattr(data, k) for k in self.data_keys if k not in skip)
        else:
            return data, edge_index, edge_attr, None

        x = x_parts[0] if len(x_parts) == 1 else torch.cat(x_parts, dim=-1)
        batch = self._get(data, "batch")
        return x, edge_index, edge_attr, batch

    def forward(
        self,
        data: Any,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x, edge_index, edge_attr, data_batch = self._prepare_inputs(data, edge_index, edge_attr)
        batch = batch if batch is not None else data_batch

        for block in self.layers:
            sublayers = block if isinstance(block, nn.Sequential) else (block,)
            for layer in sublayers:
                x = self._call_layer(layer, x, edge_index, edge_attr, batch)

        if self.pooling is not None:
            x = self.pooling(x, batch=batch)
        if self.activation is not None:
            x = self.activation(x)
        if self.ffnet is not None:
            x = self.ffnet(x)
        return x


class GraphNet(GModel):
    """Multi-layer PyG convolutional network."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden: int = 0,
        depth: int = 2,
        dropout: float | None = 0.2,
        pooling: str | None = "global_mean_pool",
        activation: str | None = "ReLU",
        normal: str | None = "LayerNorm",
        convolution: str = "SAGEConv",
        conv_act: str | None = "ReLU",
        layer_param: dict[str, Any] | None = None,
        norm_param: dict[str, Any] | None = None,
        **base_kwargs: Any,
    ):
        super().__init__(pooling=pooling, activation=activation, **base_kwargs)
        dims = [in_channels] + [hidden] * max(0, depth - 1) + [out_channels]
        for i in range(depth):
            is_last = i == depth - 1
            self.layers.append(
                gonv_unit(
                    dims[i],
                    dims[i + 1],
                    convolution=convolution,
                    conv_act=None if is_last else conv_act,
                    dropout=None if is_last else dropout,
                    normal=None if is_last else normal,
                    layer_param=layer_param,
                    norm_param=norm_param,
                )
            )


class GraphNetVariationalEncoder(nn.Module):
    """Variational Graph Auto-Encoder (Kipf & Welling, 2016)."""

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        convolution: str = "GCNConv",
        **kwargs: Any,
    ):
        super().__init__()
        shared = dict(
            depth=1,
            pooling=None,
            activation=None,
            convolution=convolution,
            dropout=None,
            normal=None,
            **kwargs,
        )
        self.conv1 = GraphNet(in_channels=in_channels, out_channels=hidden, conv_act="ReLU", **shared)
        self.conv_mu = GraphNet(in_channels=hidden, out_channels=out_channels, conv_act=None, **shared)
        self.conv_logstd = GraphNet(in_channels=hidden, out_channels=out_channels, conv_act=None, **shared)

    def forward(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.conv1(data)
        mu = self.conv_mu(h, edge_index=data.edge_index, batch=data.batch)
        logstd = self.conv_logstd(h, edge_index=data.edge_index, batch=data.batch).clamp(max=MAX_LOGSTD)
        z = mu + torch.randn_like(logstd) * torch.exp(logstd) if self.training else mu
        return z, mu, logstd


class EncoderLoss(nn.Module):
    """Criterion for (Adversarial) Variational Graph Auto-Encoders."""

    def __init__(
        self,
        decoder: nn.Module | None = None,
        adversarial: bool = False,
        disc_param: dict[str, Any] | None = None,
        disc_lr: float = 1e-2,
        disc_steps: int = 5,
    ):
        super().__init__()
        self.decoder = decoder if decoder is not None else pygmodels.InnerProductDecoder()
        self.adversarial = adversarial
        self.disc_steps = disc_steps
        if self.adversarial:
            if not disc_param:
                raise ValueError("disc_param must be provided when adversarial=True.")
            self.discriminator = FFNet(**disc_param)
            self.disc_optimizer = Adam(self.discriminator.parameters(), lr=disc_lr)

    def reg_loss(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.discriminator(z)
        return F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))

    def discriminator_loss(self, z: torch.Tensor) -> torch.Tensor:
        real_logits = self.discriminator(torch.randn_like(z))
        fake_logits = self.discriminator(z.detach())
        return (
            F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
        )

    def recon_loss(self, z: torch.Tensor, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_edge_index = data.edge_index
        neg_edge_index = batched_negative_sampling(
            pos_edge_index, data.batch, method="dense", force_undirected=True
        )
        pos_pred = self.decoder(z, pos_edge_index, sigmoid=True).clamp(EPS, 1.0 - EPS)
        neg_pred = self.decoder(z, neg_edge_index, sigmoid=True).clamp(EPS, 1.0 - EPS)

        loss = -torch.log(pos_pred).mean() - torch.log(1.0 - neg_pred).mean()
        y_pred = torch.cat([pos_pred, neg_pred], dim=0)
        y = torch.cat([z.new_ones(pos_pred.size(0)), z.new_zeros(neg_pred.size(0))], dim=0)
        return loss, y_pred, y

    @staticmethod
    def kl_loss(mu: torch.Tensor, logstd: torch.Tensor) -> torch.Tensor:
        logstd = logstd.clamp(max=MAX_LOGSTD)
        return -0.5 * torch.mean(torch.sum(1 + 2 * logstd - mu.pow(2) - logstd.exp().pow(2), dim=1))

    def forward(
        self,
        z: torch.Tensor,
        mu: torch.Tensor,
        logstd: torch.Tensor,
        data: Any,
        train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon, y_pred, y = self.recon_loss(z, data)
        loss = recon + self.kl_loss(mu, logstd)

        if self.adversarial:
            if train:
                for _ in range(self.disc_steps):
                    self.disc_optimizer.zero_grad(set_to_none=True)
                    self.discriminator_loss(z).backward()
                    self.disc_optimizer.step()
            loss = loss + self.reg_loss(z)

        return loss, y_pred, y


class PygModel(nn.Module):
    """Thin wrapper around torch_geometric.nn.models."""

    def __init__(
        self,
        model_name: str,
        pyg_param: dict[str, Any],
        pooling: str | None = None,
        ffn_param: dict[str, Any] | None = None,
        softmax: bool = False,
    ):
        super().__init__()
        self.model = getattr(pygmodels, model_name)(**pyg_param)
        self.pooling = getattr(pool, pooling) if pooling else None
        self.ffnet = FFNet(**ffn_param) if ffn_param else None
        self.softmax = softmax

    def forward(self, data: Any) -> torch.Tensor:
        x = self.model(data.x, data.edge_index)
        if self.pooling is not None:
            x = self.pooling(x, data.batch)
        if self.ffnet is not None:
            x = self.ffnet(x)
        if self.softmax:
            x = F.log_softmax(x, dim=-1)
        return x