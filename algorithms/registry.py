"""Algorithm registry. Register new policies without changing the training/evaluation runners."""
from __future__ import annotations
from typing import Callable

_ALGORITHMS: dict[str, Callable] = {}


def register_algorithm(name: str, factory: Callable) -> None:
    if name in _ALGORITHMS:
        raise ValueError(f"Already registered algorithm {name!r}")
    _ALGORITHMS[name] = factory


def new_controller(spaces, algorithm_config):
    name = algorithm_config.get("name", "dqn", "a2c", "random")
    if name not in _ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name!r}. Available: {list(_ALGORITHMS)}")
    return _ALGORITHMS[name](spaces, algorithm_config)


def initialize_defaults():
    from .dqn_controller import DQNController
    from .random_policy import RandomController
    from .a2c_controller import A2CController
    if "dqn" not in _ALGORITHMS:
        register_algorithm("dqn", DQNController)
    if "a2c" not in _ALGORITHMS:
        register_algorithm("a2c", A2CController)
    if "random" not in _ALGORITHMS:
        register_algorithm("random", RandomController)


initialize_defaults()
