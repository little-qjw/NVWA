from contextlib import contextmanager
from typing import *
import math
import torch
from ..utils.elastic_utils import ElasticModuleMixin


class DenseTransformerElasticMixin(ElasticModuleMixin):
    """
    Mixin for training dense transformer models with elastic memory management.
    Uses gradient checkpointing to reduce memory usage.
    """
    def _get_input_size(self, x: torch.Tensor, *args, **kwargs):
        """
        Get the size of the input data.
        For dense tensors, we use the number of spatial positions.
        """
        # x shape: [batch, channels, resolution, resolution, resolution]
        # Return the number of spatial positions
        return x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4]
    
    @contextmanager
    def with_mem_ratio(self, mem_ratio=1.0):
        """
        Context manager for training with a reduced memory ratio compared to the full memory usage.
        
        Uses gradient checkpointing on transformer blocks to reduce memory usage.
        The lower the mem_ratio, the more blocks use checkpointing.
        
        Args:
            mem_ratio: Target memory ratio (0.0 to 1.0). 1.0 means no checkpointing.
        
        Returns:
            float: The exact memory ratio used during the forward pass.
        """
        if mem_ratio == 1.0:
            yield 1.0
            return
        
        num_blocks = len(self.blocks)
        # Calculate how many blocks should use checkpointing
        # More checkpointing = lower memory usage
        num_checkpoint_blocks = min(math.ceil((1 - mem_ratio) * num_blocks) + 1, num_blocks)
        exact_mem_ratio = 1 - (num_checkpoint_blocks - 1) / num_blocks
        
        # Store original use_checkpoint values
        original_use_checkpoint = []
        for i in range(num_blocks):
            original_use_checkpoint.append(self.blocks[i].use_checkpoint)
            # Enable checkpointing for the first num_checkpoint_blocks blocks
            self.blocks[i].use_checkpoint = i < num_checkpoint_blocks
        
        yield exact_mem_ratio
        
        # Restore original use_checkpoint values
        for i in range(num_blocks):
            self.blocks[i].use_checkpoint = original_use_checkpoint[i]
