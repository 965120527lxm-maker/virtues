from dataclasses import dataclass
from typing import Any
import torch
from torch import Tensor
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

@dataclass
class Transcripts:
    xy_um:Tensor # [N,2]  
    gene_indices: Tensor # [N]
    qv: Tensor  # [N]
    is_gene: Tensor # bool, [N]

@dataclass
class XeniumTileMetadata:
    tissue_id: str
    tile_id: str
    row: int
    col: int
    xenium_origin_px: tuple[float, float]
    origin_um: tuple[float, float]
    output_mpp_um: float
    xenium_mpp_um: float

@dataclass
class XeniumTile:    
    # imgs
    he_rgb:Tensor # [3, H, W] 
    dapi: Tensor  # [1, H, W]
    
    # transcripts, the img of rna will be generated later.
    transcripts: Transcripts
    
    # position
    metadata: XeniumTileMetadata
    
    # protein 
    protein_marker_ids: tuple[str, ...]
    protein_marker_indices: Tensor
    protein: Tensor | None =None # [P, H, W]
    
    # cell, nucleaus, which may be used in the downstream tasks.
    cell_instance_mask:Tensor | None = None
    nucleus_mask:Tensor | None =None

import json

class XeniumDataset(Dataset):
    def __init__(self, raw_root,gene_vocab, prot_emb_indices):
        self.raw_root=Path(raw_root)
        self.gene_vocab=dict(gene_vocab)
        self.prot_emb_indices=dict(prot_emb_indices)
        
        
    def __len__(self)->int:
        return len(self.tiles)
    
    def __getitem__(self, index) -> XeniumTile:
        if index<0:
            index+=self.__len__
        return XeniumTile()