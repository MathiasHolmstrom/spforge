"""Shared composition contract for persisted feature-state containers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from spforge.saved_state import RestoresInitParameters


class FeatureState(RestoresInitParameters, ABC):
    @property
    @abstractmethod
    def feature_children(self) -> tuple[FeatureState, ...]:
        pass
