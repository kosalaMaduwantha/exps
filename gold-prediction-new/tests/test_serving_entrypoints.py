"""Stack selection and startup behavior."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from gold_contracts.serving_stack import selected_stack


class ServingEntrypointTests(unittest.TestCase):
    def test_selection_and_invalid_values(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(selected_stack(), "v2")
        for value in ("v2", "legacy"):
            with patch.dict(os.environ, {"GOLD_SERVING_STACK": value}):
                self.assertEqual(selected_stack(), value)
        with patch.dict(os.environ, {"GOLD_SERVING_STACK": "typo"}):
            with self.assertRaisesRegex(ValueError, "GOLD_SERVING_STACK"):
                selected_stack()

    def test_api_entrypoint_exposes_selected_application(self):
        for stack in ("legacy", "v2"):
            env = dict(os.environ, GOLD_SERVING_STACK=stack)
            code = (
                "import sys; from fastapi.testclient import TestClient; "
                "from gold_api.main import app; "
                "r=TestClient(app).get('/health'); "
                "assert r.status_code == 200; "
                f"assert r.json()['schema_version'] == {1 if stack == 'legacy' else 2}; "
                f"assert 'gold_api.app_{'latest' if stack == 'legacy' else 'legacy'}' not in sys.modules"
            )
            subprocess.run([sys.executable, "-c", code], env=env, check=True)

    def test_clients_reject_wrong_stack_and_offline(self):
        import httpx
        from gold_dashboard.api_client import ApiClient, ApiError
        from gold_dashboard.api_client_v2 import V2ApiClient, ApiError as V2ApiError

        for client_class, error, payload in (
            (ApiClient, ApiError, {"schema_version": 2, "status": "ok", "message": "ok", "stack": "v2"}),
            (V2ApiClient, V2ApiError, {"schema_version": 1, "status": "ok", "message": "ok"}),
        ):
            with client_class("http://test", transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))) as client:
                with self.assertRaises(error):
                    client.health()
            def offline(req):
                raise httpx.ConnectError("offline")
            with client_class("http://test", transport=httpx.MockTransport(offline)) as client:
                with self.assertRaisesRegex(error, "Cannot reach"):
                    client.health()

    def test_dashboard_selects_only_requested_module(self):
        import gold_dashboard.app as entry
        for stack in ("legacy", "v2"):
            module = "gold_dashboard.legacy_dashboard" if stack == "legacy" else "gold_dashboard.frozen_dashboard"
            with patch.dict(os.environ, {"GOLD_SERVING_STACK": stack}), patch(module + ".main") as run:
                entry.main()
                run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
