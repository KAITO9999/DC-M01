from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

from src.foundations.runtime.feature_freeze import FeatureFreezeController


@contextmanager
def training_enabled_for_test(root=None):
    """Bypass only the training gates inside a unit test; production policy is untouched."""
    original = FeatureFreezeController.require_enabled

    def require_enabled_for_test(controller, feature):
        if feature in {"model.student_training", "model.weight_mutation", "model.student_promotion"}:
            return None
        return original(controller, feature)

    with patch.object(FeatureFreezeController, "require_enabled", require_enabled_for_test):
        yield
