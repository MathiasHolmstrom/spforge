"""Feature steps that compose separately fitted, separately admitted owners.

A composition step owns no learned state of its own. Its public historical
fit orchestrates the public fits of its declared children on the frames they
actually consume (which may have a different grain than the step's input) and
maps their outputs back onto the step's rows. Each stateful child is observed
and admitted by the shared publication lifecycle on its own fit; the step only
fixes how the children are composed. Its future transform applies the same
composition to future rows through the children's public future transforms.

Like a feature pipeline, a composition step therefore declares
``requires_fit = False`` together with its complete ``feature_children``; an
empty child set is not a composition and is rejected by the fitted-state graph.
"""

from __future__ import annotations

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_state import FeatureState


class FeatureCompositionStep(FeatureGenerator):
    """Base for composition owners; subclasses declare their fitted children."""

    def __init__(self, features_out: list[str], *, history_date_column: str) -> None:
        super().__init__(features_out=list(features_out), history_date_column=history_date_column)

    @property
    def requires_fit(self) -> bool:
        # Composition, not learned state: every state-owning child carries its
        # own receipt and admission proof.
        return False

    @property
    def fit_extends_retained_history(self) -> bool:
        # Each historical fit recomposes complete child state.
        return False

    @property
    def feature_children(self) -> tuple[FeatureState, ...]:
        raise NotImplementedError


__all__ = ["FeatureCompositionStep"]
