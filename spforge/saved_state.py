"""Saved fitted state supplies constructor parameters added after it was saved.

spforge's rule is that a new constructor option defaults to today's behaviour,
so a state saved before the option existed holds the configuration its
default describes. ``RestoresInitParameters`` supplies every constructor
parameter missing from a loaded state with its signature default, for each
parameter the spforge ``__init__`` stores under its own name
(``self.<name> = ...``). Nothing is constructed on load. No option needs a
hand-written ``__setstate__`` line; ``tests/test_saved_state_compatibility.py``
checks on every release that each option loads to the value a fresh fit holds
(an ``__init__`` that stores a default in another form, ``None`` as ``{}``,
fails it until the class declares that form in ``_saved_state_defaults``:
``FromDefault(fn)``, the form ``fn`` gives the signature default, as
``__init__`` normalises it, or ``Derived(fn)``, computed from the loaded state).

A class's own ``__setstate__`` keeps what is not a constructor default
(fitted or derived attributes, renamed fields, refusals of obsolete state),
runs first and ends with ``super().__setstate__``. A subclass defined outside
spforge is supplied the parameters of its nearest concrete spforge class; its
own parameters are its owner's to restore.
"""

from __future__ import annotations

import copy
import inspect
import re
import textwrap
from typing import Any

_SUPPLIED: dict[type, dict[str, Any]] = {}


class FromDefault:
    """A ``_saved_state_defaults`` entry: ``fn(signature default)``, as ``__init__`` stores it."""

    def __init__(self, fn):
        self.fn = fn


class Derived:
    """A ``_saved_state_defaults`` entry computed from the loaded state (``fn(state)``)."""

    def __init__(self, fn):
        self.fn = fn


def _declared_defaults(cls: type) -> dict[str, Any]:
    """``_saved_state_defaults`` across the hierarchy, the most derived class winning."""
    declared: dict[str, Any] = {}
    for klass in reversed(cls.__mro__):
        declared.update(klass.__dict__.get("_saved_state_defaults", {}))
    return declared


_ASSIGNED = re.compile(r"\bself\.([A-Za-z_]\w*)\s*(?::[^=\n]*)?=(?!=)")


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


def _assigned_in_init(cls: type) -> set[str]:
    """Attribute names the spforge ``__init__``s of ``cls`` assign on ``self``."""
    names: set[str] = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None or not klass.__module__.startswith("spforge."):
            continue
        names.update(_ASSIGNED.findall(textwrap.dedent(inspect.getsource(init))))
    return names


def supplied_defaults(cls: type) -> dict[str, Any]:
    """The constructor defaults a loaded ``cls`` state is supplied with, by parameter name."""
    if cls not in _SUPPLIED:
        owner = _spforge_constructor(cls)
        if owner is None:
            _SUPPLIED[cls] = {}
        else:
            assigned = _assigned_in_init(owner)
            declared = _declared_defaults(cls)
            _SUPPLIED[cls] = {
                name: (
                    declared[name].fn(parameter.default)
                    if isinstance(declared.get(name), FromDefault)
                    else declared.get(name, parameter.default)
                )
                for name, parameter in init_parameters_of_constructor(owner).items()
                if name in declared
                or (
                    name in assigned
                    and parameter.default is not inspect.Parameter.empty
                    # A property stores the value under another name: its setter restores it.
                    and not isinstance(inspect.getattr_static(owner, name, None), property)
                )
            }
    return _SUPPLIED[cls]


def with_init_parameters(cls: type, state: dict[str, Any]) -> dict[str, Any]:
    """``state`` plus every spforge constructor default it lacks."""
    missing = {
        name: default.fn(state) if isinstance(default, Derived) else copy.deepcopy(default)
        for name, default in supplied_defaults(cls).items()
        if name not in state
    }
    return {**state, **missing} if missing else state


class RestoresInitParameters:
    """Loading supplies constructor parameters the saved state predates (module docstring)."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = with_init_parameters(type(self), state)
        parent = getattr(super(), "__setstate__", None)
        if parent is None:
            self.__dict__.update(state)
        else:
            parent(state)
