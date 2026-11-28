"""AppTest checks for the v2 dashboard view against a fixture v2 transport."""

import json
import unittest
from datetime import date, datetime

from gold_contracts.v2 import (
    FrozenProvenance,
    FrozenModelList,
    FrozenModelMetadata,
    Health,
    LeadForecastResponse,
    LeadPoint,
    LeadSnapshotList,
    LeadSnapshot,
    History,
    HistoryRow,
)

FAKE_METADATA = {
    "model_id": "fake",
    "version": "v1",
    "recipe": "fake_recipe",
    "selected_candidate": "rates_dollar",
    "feature_columns": ["a", "b"],
    "seeds": [7],
    "training_cutoff": "2020-02-01",
    "frozen_at": "2026-01-01T00:00:00Z",
    "schema_digest": "schema",
    "data_digest": "d",
    "data_updated_since_freeze": True,
}

POINT = {
    "target_date": "2020-02-03",
    "lead": 1,
    "prediction": 101.0,
    "checkpoint": True,
}


def handler(request: "object") -> "object":  # noqa: ANN001 - httpx handler signature
    """Serve canned v2 responses for the dashboard transport."""
    import httpx

    path = request.url.path
    if path == "/health":
        content = Health(status="ok", message="ok").model_dump_json()
    elif path == "/models":
        content = FrozenModelList(
            items=[FrozenModelMetadata(**FAKE_METADATA)]
        ).model_dump_json()
    elif path == "/models/fake/snapshots":
        provenance = FrozenProvenance(
            model_id="fake",
            version="v1",
            recipe="fake_recipe",
            selected_candidate="rates_dollar",
            schema_digest="schema",
            data_digest="d",
            training_cutoff=date(2020, 2, 1),
            frozen_at=datetime(2026, 1, 1),
            assumptions="test fixture",
            created_at=datetime(2026, 1, 1),
        )
        content = LeadSnapshotList(
            items=[
                LeadSnapshotSummary_fixture(provenance),
            ]
        ).model_dump_json()
    elif path == "/models/fake/snapshots/snap-1":
        provenance = FrozenProvenance(
            model_id="fake", version="v1", recipe="fake_recipe",
            selected_candidate="rates_dollar", schema_digest="schema", data_digest="d",
            training_cutoff=date(2020, 2, 1), frozen_at=datetime(2026, 1, 1),
            assumptions="test fixture", created_at=datetime(2026, 1, 1),
        )
        content = LeadSnapshot(
            snapshot_id="snap-1", provenance=provenance, origin_date=date(2020, 1, 31),
            origin_price=100, points=[LeadPoint(**POINT)],
        ).model_dump_json()
    elif path == "/history":
        content = History(items=[HistoryRow(
            date=date(2020, 1, 31), price=100, observed=True
        )]).model_dump_json()
    elif path == "/models/fake/forecast" and request.method == "POST":
        content = LeadForecastResponse(
            model_id="fake",
            version="v1",
            origin_date=date(2020, 1, 31),
            origin_price=100.0,
            training_cutoff=date(2020, 2, 1),
            frozen_at=datetime(2026, 1, 1),
            data_updated_since_freeze=True,
            points=[LeadPoint(**POINT)],
        ).model_dump_json()
    else:
        return httpx.Response(404, json={"code": "not_found", "message": "absent"})
    return httpx.Response(200, json=json.loads(content))


def LeadSnapshotSummary_fixture(provenance: FrozenProvenance):  # noqa: N802
    """Local fixture builder kept beside the transport handler."""
    from gold_contracts.v2 import LeadSnapshotSummary

    return LeadSnapshotSummary(
        snapshot_id="snap-1",
        provenance=provenance,
        origin_date=date(2020, 1, 31),
        leads=[1],
    )


class DashboardV2TransportTests(unittest.TestCase):
    """The v2 client parses fixture responses exactly as the routes serve them."""

    def test_client_roundtrip_against_fixture_transport(self) -> None:
        import httpx

        from gold_dashboard.api_client_v2 import V2ApiClient

        transport = httpx.MockTransport(handler)
        with V2ApiClient("http://test", transport=transport) as client:
            self.assertEqual(client.health().stack, "v2")
            catalog = client.models()
            self.assertEqual(catalog.items[0].model_id, "fake")
            from gold_contracts.v2 import LeadForecastRequest

            result = client.forecast("fake", LeadForecastRequest())
            self.assertEqual(len(result.points), 1)
            self.assertTrue(result.points[0].checkpoint)

    def test_history_client_and_chart_gaps(self) -> None:
        import httpx
        from gold_contracts.v2 import History, HistoryRow
        from gold_dashboard.api_client_v2 import V2ApiClient
        from gold_dashboard.charts_v2 import lead_path_chart

        history = History(items=[
            HistoryRow(date=date(2020, 1, 30), price=99, observed=True),
            HistoryRow(date=date(2020, 1, 31), price=None, observed=False),
        ])
        def history_handler(request):
            self.assertEqual(request.url.params["start_date"], "2020-01-30")
            self.assertEqual(request.url.params["end_date"], "2020-01-31")
            return httpx.Response(200, json=history.model_dump(mode="json"))
        with V2ApiClient("http://test", transport=httpx.MockTransport(history_handler)) as client:
            actual = client.history(date(2020, 1, 30), date(2020, 1, 31))
        response = LeadForecastResponse(
            model_id="fake", version="v1", origin_date=date(2020, 1, 31),
            origin_price=100, training_cutoff=date(2020, 2, 1),
            frozen_at=datetime(2026, 1, 1), data_updated_since_freeze=False,
            points=[LeadPoint(**POINT)],
        )
        fig = lead_path_chart(response, actual.items)
        self.assertEqual(list(fig.data[0].y), [99, None])
        self.assertFalse(fig.data[0].connectgaps)

    def test_dashboard_forecast_tabs_and_tables(self) -> None:
        import httpx
        import streamlit as st
        from pathlib import Path
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        from gold_dashboard.api_client_v2 import V2ApiClient

        def client(base_url, **kwargs):
            return V2ApiClient(base_url, transport=httpx.MockTransport(handler))
        st.cache_data.clear()
        with patch.dict("os.environ", {"GOLD_SERVING_STACK": "v2"}), patch(
            "gold_dashboard.frozen_dashboard.V2ApiClient", side_effect=client
        ):
            app = AppTest.from_file(str(
                Path(__file__).resolve().parents[1] / "gold_dashboard/app.py"
            )).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 1)
            self.assertEqual(len(app.get("plotly_chart")), 1)
            self.assertTrue(any("PAN ASIA BANK" in item.value for item in app.markdown))
            next(button for button in app.button if button.label == "Run inference").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 2)
            self.assertEqual(len(app.get("plotly_chart")), 2)
        st.cache_data.clear()

    def test_snapshot_errors_are_not_shown_as_empty(self) -> None:
        import httpx
        import streamlit as st
        from pathlib import Path
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        from gold_dashboard.api_client_v2 import V2ApiClient

        def failing_handler(request):
            if request.url.path == "/models/fake/snapshots":
                return httpx.Response(503, json={
                    "schema_version": 2, "code": "unavailable", "message": "Snapshot store unavailable."
                })
            return handler(request)
        def client(base_url, **kwargs):
            return V2ApiClient(base_url, transport=httpx.MockTransport(failing_handler))
        st.cache_data.clear()
        with patch.dict("os.environ", {"GOLD_SERVING_STACK": "v2"}), patch(
            "gold_dashboard.frozen_dashboard.V2ApiClient", side_effect=client
        ):
            app = AppTest.from_file(str(
                Path(__file__).resolve().parents[1] / "gold_dashboard/app.py"
            )).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertTrue(any("Snapshot store unavailable" in item.value for item in app.error))
            self.assertFalse(any("No published snapshots" in item.value for item in app.info))
        st.cache_data.clear()

    def test_chart_builders_return_figures(self) -> None:
        import plotly.graph_objects as go

        from gold_dashboard.charts_v2 import lead_path_chart

        response = LeadForecastResponse(
            model_id="fake",
            version="v1",
            origin_date=date(2020, 1, 31),
            origin_price=100.0,
            training_cutoff=date(2020, 2, 1),
            frozen_at=datetime(2026, 1, 1),
            data_updated_since_freeze=False,
            points=[LeadPoint(**POINT)],
        )
        figure = lead_path_chart(response)
        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(len(figure.data), 3)  # observed history + path + checkpoints
        self.assertIn("%{x|%Y-%m-%d}", figure.data[1].hovertemplate)
        self.assertEqual(list(figure.data[2].text), ["101.00"])


if __name__ == "__main__":
    unittest.main()
