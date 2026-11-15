"""Saved fitted state supplies constructor parameters added after it was saved.

spforge's rule is that a new constructor option defaults to today's behaviour,
so a state saved before the option existed holds the configuration its
default describes. ``RestoresInitParameters`` supplies every spforge
constructor parameter missing from a loaded state with the value ``__init__``
itself stores for its default: it constructs the class from the state's
configuration (what the state lacks at its default) and copies the missing
values from it, so a normalised default (``None`` stored as ``{}``) loads
exactly as a fresh fit holds it. No option needs a hand-written
``__setstate__`` line; ``tests/test_saved_state_compatibility.py`` checks it on
every release.

Only parameters ``__init__`` stores under their own name are supplied;
renamed or derived fields and refusals of obsolete state stay in the class's
own ``__setstate__``, which runs first and ends with ``super().__setstate__``.

A subclass defined outside spforge is supplied the parameters of its nearest
concrete spforge class, built from that class's configuration; its own
parameters are its owner's to restore.
"""

from __future__ import annotations

import inspect
from typing import Any

_STORED_PARAMETERS: dict[type, frozenset[str]] = {}


def _init_parameters(cls: type) -> dict[str, inspect.Parameter]:
    """Every named ``__init__`` parameter across the class hierarchy, leaf first."""
    parameters: dict[str, inspect.Parameter] = {}
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None or klass is object:
            continue
        for name, parameter in inspect.signature(init).parameters.items():
            if name == "self" or parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
                inspect.Parameter.POSITIONAL_ONLY,
            ):
                continue
            parameters.setdefault(name, parameter)
    return parameters


def init_parameters_of_constructor(cls: type) -> dict[str, inspect.Parameter]:
    """The parameters ``cls(...)`` accepts by keyword (through ``**kwargs`` to its bases)."""
    signature = inspect.signature(cls.__init__)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return _init_parameters(cls)
    return {
        name: parameter
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _spforge_constructor(cls: type) -> type | None:
    """The nearest concrete spforge class whose constructor configures ``cls``."""
    for klass in cls.__mro__:
        if klass.__module__.startswith("spforge.") and not inspect.isabstract(klass):
            return klass
    return None


def _is_default(value: Any, default: Any) -> bool:
    if value is default:
        return True
    try:
        return bool(type(value) is type(default) and value == default)
    except Exception:
        return False


def construct_at_defaults(cls: type, state: dict[str, Any]):
    """``cls`` configured as the state is, every parameter the state lacks at its default."""
    kwargs = {}
    for name, parameter in init_parameters_of_constructor(cls).items():
        if name not in state:
            if parameter.default is inspect.Parameter.empty:
                raise RuntimeError(
                    f"{cls.__name__}: obsolete saved state; cannot supply constructor parameters "
                    f"on load without its required {name!r}; rebuild"
                )
            continue
        if not _is_default(state[name], parameter.default):
            kwargs[name] = state[name]
    try:
        return cls(**kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"{cls.__name__}: obsolete saved state; its configuration no longer constructs "
            f"({type(exc).__name__}: {exc}); rebuild"
        ) from exc


def with_init_parameters(cls: type, state: dict[str, Any]) -> dict[str, Any]:
    """``state`` plus every spforge constructor parameter it lacks, as ``__init__`` stores it."""
    owner = _spforge_constructor(cls)
    if owner is None:
        return state
    parameters = init_parameters_of_constructor(owner)
    missing = [name for name in parameters if name not in state]
    stored = _STORED_PARAMETERS.get(owner)
    if stored is not None:
        missing = [name for name in missing if name in stored]
    if not missing:
        return state
    fresh = construct_at_defaults(owner, state)
    stored = _STORED_PARAMETERS.setdefault(
        owner, frozenset(n for n in parameters if n in vars(fresh))
    )
    supplied = {name: vars(fresh)[name] for name in missing if name in stored}
    return {**state, **supplied} if supplied else state


class RestoresInitParameters:
    """Loading supplies constructor parameters the saved state predates (module docstring)."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = with_init_parameters(type(self), state)
        parent = getattr(super(), "__setstate__", None)
        if parent is None:
            self.__dict__.update(state)
        else:
            parent(state)
