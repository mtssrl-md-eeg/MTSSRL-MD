# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
import math
from typing import Tuple


class FourierEmb(nn.Module):
    """
    Fourier positional embedding.
    Unlike trad. embedding this is not using exponential periods
    for cosines and sinuses, but typical `2 pi k` which can represent
    any function over [0, 1]. As this function would be necessarily periodic,
    we take a bit of margin and do over [-0.2, 1.2].

    From https://github.com/facebookresearch/brainmagick/
    """
    def __init__(self, dimension: int = 256, margin: float = 0.2):
        super().__init__()
        self.n_freqs = (dimension // 2)**0.5
        assert int(self.n_freqs ** 2 * 2) == dimension
        self.dimension = dimension
        self.margin = margin

    def forward(self, positions):
        *O, D = positions.shape
        assert D == 2
        *O, D = positions.shape
        freqs_y = torch.arange(self.n_freqs).to(positions)
        freqs_x = freqs_y[:, None]
        width = 1 + 2 * self.margin
        positions = positions + self.margin
        p_x = 2 * math.pi * freqs_x / width
        p_y = 2 * math.pi * freqs_y / width
        positions = positions[..., None, None, :]
        loc = (positions[..., 0] * p_x + positions[..., 1] * p_y).view(*O, -1)
        emb = torch.cat([
            torch.cos(loc),
            torch.sin(loc),
        ], dim=-1)
        return emb

def masked_softmax(scores: torch.Tensor,
                    mask: torch.Tensor,
                    dim: int = -1,
                    eps: float = 1e-30) -> torch.Tensor:
    """Softmax that ignores positions where mask==0."""
    scores = scores.masked_fill(~mask, float('-inf'))
    out = torch.softmax(scores, dim=dim)
    out = out * mask  # 保證 dummy 權重為 0
    norm = out.sum(dim=dim, keepdim=True).clamp_min(eps)
    return out / norm


class ChannelMerger(nn.Module):
    """
    Channel merger with **explicit mask** to skip dummy channels.
    From https://github.com/facebookresearch/brainmagick/
    """
    def __init__(self,
                 chout: int,
                 pos_dim: int = 128,
                 dropout: float = 0.2,
                 usage_penalty: float = 0.,
                 n_subjects: int = 200,
                 per_subject: bool = False):
        super().__init__()
        assert pos_dim % 4 == 0
        self.INVALID = -0.99
        self.per_subject = per_subject
        if per_subject:
            self.heads = nn.Parameter(torch.randn(n_subjects, chout, pos_dim))
        else:
            self.heads = nn.Parameter(torch.randn(chout, pos_dim))
        self.heads.data /= pos_dim ** 0.5
        self.dropout = dropout
        self.embedding = FourierEmb(pos_dim)
        self.usage_penalty = usage_penalty
        self._penalty = torch.tensor(0.)

    # ----------------- Helper -----------------
    @staticmethod
    def _make_mask(positions: torch.Tensor, invalid_token: float) -> torch.Tensor:
        """Return (B,C) bool mask where True=valid channel."""
        return ~((positions == invalid_token).all(dim=-1))

    # --------------- Public API ---------------
    @property
    def training_penalty(self):
        return self._penalty.to(self.heads.device)

    def forward(self,
                batch: torch.Tensor,    # (B,C,T)
                positions: torch.Tensor # (B,C,2)
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T = batch.shape
        device  = batch.device

        # --------- build mask ---------
        mask_valid = self._make_mask(positions, self.INVALID)  # (B,C) bool

        # Optional Channel Dropout on mask   (keep logic identical to old code)
        if self.training and self.dropout:
            center = torch.rand(2, device=device)
            banned  = (positions - center).norm(dim=-1) <= self.dropout
            mask_valid = mask_valid & (~banned)
            # 保障至少留一條有效
            for b in range(B):
                if not mask_valid[b].any():
                    mask_valid[b, torch.randint(0, C, (1,))] = True

        # --------- positional embedding ---------
        emb = self.embedding(positions)                  # (B,C,pos_dim)

        if self.per_subject:
            _, cout, pdim = self.heads.shape
            subject_idx = positions[:, 0, -1].long()
            heads = self.heads[subject_idx]             # (B,cout,pdim)
        else:
            heads = self.heads[None].expand(B, -1, -1)  # (B,cout,pdim)

        # --------- scores & masked softmax ---------
        scores = torch.einsum("bcd,bod->boc", emb, heads)   # (B,O,C)
        # create broadcast mask (B,1,C)
        mask_boc = mask_valid[:, None, :]
        weights = masked_softmax(scores, mask_boc, dim=2)    # (B,O,C)

        # --------- weighted sum ---------
        batch = batch.masked_fill(~mask_valid[:, :, None], 0.)  # zero dummy
        out   = torch.einsum("bct,boc->bot", batch, weights)   # (B,O,T)

        # --------- usage penalty ---------
        if self.training and self.usage_penalty > 0:
            usage = weights.mean(dim=(0,1)).sum()
            self._penalty = self.usage_penalty * usage

        return out, weights, scores

    # ---------------- utility ----------------
    def get_output_positions(self, input_positions: torch.Tensor, weights: torch.Tensor):
        B, O, C = weights.shape
        input_positions = input_positions.permute(0,2,1)   # (B,2,C)
        out_pos = torch.einsum('boc,bpc->bop', weights, input_positions)
        return out_pos.mean(dim=0)


class ChannelDropout(nn.Module):
    def __init__(self, dropout: float = 0.1, rescale: bool = True):
        """ ChannelDropout is designed to randomly drop channels from the input data, which can be a form of regularization to prevent overfitting.
        Args:
            dropout: dropout radius in normalized [0, 1] coordinates.
            rescale: at valid, rescale all channels.
               (it adjusts the remaining channels to compensate for the dropped ones, by calculating the probability of each channel being kept and scaling the channels according)
        """
        super().__init__()
        self.dropout = dropout
        self.rescale = rescale
        # self.position_getter = PositionGetter()
        self.min_channels_kept = 1

    def forward(self, batch, positions):
        if not self.dropout:
            return batch

        B, C, T = batch.shape

        if self.training:
            center_to_ban = torch.rand(2, device=batch.device)
            # Step (1) Debug input
            if torch.isnan(batch).any() or torch.isinf(batch).any():
                print("[ChannelDropout] input `batch` has NaN/Inf, shape=", batch.shape)

            kept = (positions - center_to_ban).norm(dim=-1) > self.dropout
            for b in range(B):
                if kept[b].sum() < self.min_channels_kept:
                    kept[b, torch.randperm(C, device=device)[:self.min_channels_kept]] = True
            # Debug
            num_kept = kept.sum().item()
            if num_kept == 0:
                print("[ChannelDropout] WARNING: all channels banned => batch => 0 => downstream might get -inf in Merger.")

            batch = batch * kept.float()[:, :, None]
            if self.rescale:
                proba_kept = torch.zeros(B, C, device=batch.device)
                n_tests = 100
                for _ in range(n_tests):
                    center_to_ban = torch.rand(2, device=batch.device)
                    kept = (positions - center_to_ban).norm(dim=-1) > self.dropout
                    proba_kept += kept.float() / n_tests
                # Debug
                zero_mask = (proba_kept < 1e-12)  # extremely small => div 0
                if zero_mask.any():
                    print("[ChannelDropout] WARNING: `proba_kept` ~ 0 for some channel => dividing => inf => NaN.")
                    print("   => Possibly the dropout radius is too large or B*C is small.")
                batch = batch / (1e-8 + proba_kept[:, :, None])

        return batch


