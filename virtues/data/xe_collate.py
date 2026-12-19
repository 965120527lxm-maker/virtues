from typing import Any

import torch
from torch import Tensor

from virtues.data.xe_types import XeniumTile

def xenium_collate(samples:list[XeniumTile])