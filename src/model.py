"""Multi-task MLP for EOS inversion.

Input:  (rho, e, z1) in normalised form.
Output: regression head  -- (P, T, beta) normalised to [0, 1];
        classification  -- 3 logits for the domains L (0), V (1), 2p (2).

Hidden layers use ELU; the regression output uses sigmoid, so the network output
is directly compatible with the min-max normalisation used in ``dataset.py``.
Softmax is applied to the classification logits in the loss (cross-entropy) or
at inference (``predict_proba``).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class MultiTaskMLP(nn.Module):
    """Fully connected multi-task network with a shared trunk."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: Sequence[int] = (64, 128, 128, 64),
        n_params: int = 3,
        n_classes: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for width in hidden_dims:
            layers.append(nn.Linear(last, width))
            layers.append(nn.ELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            last = int(width)
        self.trunk = nn.Sequential(*layers)

        self.regression_head = nn.Linear(last, n_params)
        self.classification_head = nn.Linear(last, n_classes)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # Start the domain classifier close to uniform rather than overconfident.
        nn.init.zeros_(self.classification_head.weight)
        nn.init.zeros_(self.classification_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (normalised parameters, domain logits)."""
        features = self.trunk(x)
        params = torch.sigmoid(self.regression_head(features))
        logits = self.classification_head(features)
        return params, logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Domain probabilities after softmax."""
        _, logits = self(x)
        return torch.softmax(logits, dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(
    input_dim: int = 3,
    hidden_dims: Sequence[int] = (64, 128, 128, 64),
    n_params: int = 3,
    n_classes: int = 3,
    dropout: float = 0.0,
) -> MultiTaskMLP:
    return MultiTaskMLP(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        n_params=n_params,
        n_classes=n_classes,
        dropout=dropout,
    )
