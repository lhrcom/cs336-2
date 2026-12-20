from typing import Type, Any
import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ZeRO_1(Optimizer):

    def __init__(
        self,
        params,
        optimizer_cls: Type[Optimizer],
        **kwargs: Any,
    ):

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = kwargs

        # Each entry is (parameter, owner_rank)
        self.param_owners = []

        # Local parameter groups for the underlying optimizer
        self.local_param_groups = []

        self.optimizer = None

        # The superclass constructor calls self.add_param_group()
        super().__init__(params, defaults=kwargs)

        # Initialize the underlying optimizer after all groups
        # have been processed by add_param_group().
        if self.local_param_groups:
            self.optimizer = optimizer_cls(
                self.local_param_groups,
                **kwargs,
            )

    def add_param_group(self, param_group: dict[str, Any]):

        # Make a copy so we can safely manipulate the group
        group = dict(param_group)
        params = list(group["params"])
        group["params"] = params

        # Keep all model parameters in the wrapper's param_groups.
        # This also ensures that ranks with zero local parameters
        # can still initialize the superclass optimizer.
        super().add_param_group(group)

        # Assign parameters to ranks using round-robin
        local_params = []

        for i, param in enumerate(params):
            owner = i % self.world_size

            self.param_owners.append((param, owner))

            if owner == self.rank:
                local_params.append(param)

        # No local parameters in this group on this rank
        if not local_params:
            return

        # Preserve the group's hyperparameters
        local_group = dict(self.param_groups[-1])
        local_group["params"] = local_params

        # During initialization, collect groups for later construction
        if self.optimizer is None:
            self.local_param_groups.append(local_group)

        # During training, dynamically add the group
        else:
            self.optimizer.add_param_group(local_group)

    def step(self, closure=None, **kwargs):

        loss = None

        # Update only locally owned parameters
        if self.optimizer is not None:
            loss = self.optimizer.step(
                closure=closure,
                **kwargs,
            )

        # Synchronize updated parameters across all ranks
        for param, owner in self.param_owners:
            dist.broadcast(param.data, src=owner)

        return loss
