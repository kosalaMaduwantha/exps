"""Deprecation behavior of the temporary legacy import shims (plan §10/§12)."""

import importlib
import unittest
import warnings


class LegacyShimTests(unittest.TestCase):
    """Old import paths still work and warn; the active stack stays silent."""

    def _import_with_warnings(self, module: str):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            imported = importlib.import_module(module)
        deprecations = [
            warning
            for warning in caught
            if issubclass(warning.category, DeprecationWarning)
        ]
        return imported, deprecations

    def test_historical_paths_warn_and_reexport(self) -> None:
        from model_lib.legacy.forecasting.predictor import predict_model as real

        # A fresh interpreter would warn on first import; force re-execution
        # semantics by clearing the loaded shim packages first.
        import sys

        for name in (
            "model_lib.model_training",
            "model_lib.cross_validation",
            "model_lib.evaluation",
            "model_lib.forecasting",
            "model_lib.recipes",
        ):
            sys.modules.pop(name, None)
        for name in ("model_lib.model_training", "model_lib.forecasting"):
            imported, deprecations = self._import_with_warnings(name)
            self.assertTrue(
                any("deprecated" in str(item.message) for item in deprecations),
                f"{name} must warn",
            )
            self.assertTrue(imported is not None)
        from model_lib.forecasting.predictor import predict_model as shimmed

        # The shim resolves to the moved implementation, not a copy.
        self.assertIs(shimmed, real)

    def test_historical_submodule_aliases_resolve(self) -> None:
        from model_lib.legacy.model_training.trainer import fit_model as real

        import model_lib.model_training.trainer as shim_module

        self.assertIs(shim_module.fit_model, real)

    def test_active_stack_imports_without_deprecation(self) -> None:
        imported, deprecations = self._import_with_warnings("model_lib.models")
        self.assertTrue(imported is not None)
        self.assertEqual(deprecations, [])


if __name__ == "__main__":
    unittest.main()
