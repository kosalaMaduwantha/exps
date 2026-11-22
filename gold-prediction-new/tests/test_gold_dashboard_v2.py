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
        self.assertEqual(len(figure.data), 2)  # path line + checkpoint markers


if __name__ == "__main__":
    unittest.main()
