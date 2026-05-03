from dataclasses import dataclass
from typing import Any, Literal

import optuna


@dataclass
class ParamSpec:
    """
    Declarative parameter specification for search space.

    Attributes:
        param_type: Type of parameter ("float", "int", "categorical", "bool")
        low: Lower bound for float/int parameters
        high: Upper bound for float/int parameters
        log: Whether to use log-scale sampling for float/int
        step: Step size for int parameters
        choices: List of choices for categorical parameters
    """

    param_type: Literal["float", "int", "categorical", "bool"]
    low: float | int | None = None
    high: float | int | None = None
    log: bool = False
    step: float | int | None = None
    choices: list[Any] | None = None

    def suggest(self, trial: optuna.Trial, name: str) -> Any:
        """Generate suggestion using appropriate trial method."""
        if self.param_type == "float":
            if self.low is None or self.high is None:
                raise ValueError(f"float parameter '{name}' requires low and high bounds")
            return trial.suggest_float(name, self.low, self.high, log=self.log)
        elif self.param_type == "int":
            if self.low is None or self.high is None:
                raise ValueError(f"int parameter '{name}' requires low and high bounds")
            if self.step is None:
                return trial.suggest_int(name, int(self.low), int(self.high))
            return trial.suggest_int(name, int(self.low), int(self.high), step=self.step)
        elif self.param_type == "categorical":
            if self.choices is None:
                raise ValueError(f"categorical parameter '{name}' requires choices")
            return trial.suggest_categorical(name, self.choices)
        elif self.param_type == "bool":
            return trial.suggest_categorical(name, [True, False])
        else:
            raise ValueError(f"Unknown param_type: {self.param_type}")
