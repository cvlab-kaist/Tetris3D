"""Inference construction for denoisers immediately restored with strict=True."""

import torch


class CheckpointInit(torch.overrides.TorchFunctionMode):
    """Avoid randomizing weight matrices which the checkpoint will overwrite.

    Keep regular CPU tensors so initialization checks, contract buffers, load
    hooks, and mixed precision conversion all execute in the original order.
    This mode is thread-local and must end before loading any checkpoint.
    """

    _random = (torch.nn.init.kaiming_uniform_, torch.nn.init.normal_, torch.Tensor.uniform_)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self._random:
            tensor = args[0] if args else kwargs.get("tensor")
            if isinstance(tensor, torch.nn.Parameter) and tensor.ndim == 2:
                return torch.nn.init.zeros_(tensor)
        return func(*args, **kwargs)
