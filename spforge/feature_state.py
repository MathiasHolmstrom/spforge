"""Shared composition contract for persisted feature-state containers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class FeatureState(ABC):
    @property
    @abstractmethod
    def feature_children(self) -> tuple[FeatureState, ...]:
        pass
