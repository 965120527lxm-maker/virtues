from __future__ import annotations

import math

import torch
from torch import Tensor


def build_gene_prior_embeddings(num_genes: int, model_dim: int) -> Tensor:
    """Initial learnable prior for the gene/channel vocabulary."""
    return torch.randn(num_genes, model_dim) / math.sqrt(model_dim)
