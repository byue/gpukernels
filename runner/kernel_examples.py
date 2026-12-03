from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KernelExample:
    name: str
    make_inputs: Callable[[torch.Tensor], tuple[torch.Tensor, ...]]
    reference: Callable[..., torch.Tensor]
    flops_per_element: int
    comparisons_per_element: int = 0


# Both backends use these inputs and references.
EXAMPLES = {
    "vector_add": KernelExample(
        name="vector add",
        make_inputs=lambda indices: (indices, 3 * indices - 7),
        reference=torch.add,
        flops_per_element=1,
    ),
    "relu": KernelExample(
        name="ReLU",
        make_inputs=lambda indices: (indices - indices.numel() // 2,),
        reference=torch.relu,
        flops_per_element=0,
        comparisons_per_element=1,
    ),
}
