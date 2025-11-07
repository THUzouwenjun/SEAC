from dataclasses import dataclass, field
from typing import Callable, Dict, Union

import ray


@dataclass
class Spec:
    evaluator_name: str
    entry_point: Callable

    # Environment arguments
    kwargs: dict = field(default_factory=dict)

registry: Dict[str, Spec] = {}


def register(
    evaluator_name: str, entry_point: Union[Callable, str], **kwargs,
):
    global registry

    new_spec = Spec(evaluator_name=evaluator_name, entry_point=entry_point, kwargs=kwargs)

    # if new_spec.evaluator_name in registry:
    #     print(f"Overriding evaluator {new_spec.evaluator_name} already in registry.")
    registry[new_spec.evaluator_name] = new_spec


# regist evaluator
from gops.trainer.evaluator import Evaluator
register(evaluator_name="evaluator", entry_point=Evaluator)


def create_evaluator(evaluator_name: str, **kwargs) -> object:
    spec_ = registry.get(evaluator_name)

    if spec_ is None:
        raise KeyError(f"No registered evaluator with id: {evaluator_name}")

    _kwargs = spec_.kwargs.copy()
    _kwargs.update(kwargs)

    if callable(spec_.entry_point):
        evaluator_creator = spec_.entry_point
    else:
        raise RuntimeError(f"{spec_.evaluator_name} registered but entry_point is not specified")

    if kwargs["use_gpu"]:
        evaluator = ray.remote(num_cpus=2, num_gpus=0.5)(evaluator_creator).remote(**kwargs)
    else:
        evaluator = ray.remote(num_cpus=2)(evaluator_creator).remote(**kwargs)

    return evaluator
