import importlib
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _load() -> Any:
    for module_name in ("hc_serving.main", "hc_serving.app", "hc_serving.api"):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        app = getattr(module, "app", None)
        if app is not None:
            return app, module

    raise ImportError("Could not locate FastAPI `app` in hc_serving")


class _StubAdapter:
    version = "v4"
    threshold = 0.5
    models: list[Any] = []

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        probs = self.predict_proba_batch(rows)

        return [
            {
                "probability": float(p),
                "decision": int(p >= self.threshold),
                "threshold": self.threshold,
            }
            for p in probs
        ]

    def predict_proba_batch(self, rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(
            [0.30690532282745175 if i == 0 else 0.75 for i, _ in enumerate(rows)],
            dtype=np.float64,
        )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    app, module = _load()
    stub = _StubAdapter()

    if hasattr(app.state, "adapter"):
        monkeypatch.setattr(app.state, "adapter", stub)
    if hasattr(module, "adapter"):
        monkeypatch.setattr(module, "adapter", stub)

    app.dependency_overrides.clear()
    with TestClient(app) as testclient:
        if hasattr(app.state, "adapter"):
            monkeypatch.setattr(app.state, "adapter", stub)
        yield testclient
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_contract_and_batch_order(client: TestClient) -> None:
    payload = {
        "records": [
            {"inst_tx_cnt": 3},
            {"nst_tx_cnt": 5},
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert data["model_version"] == "v4"
    assert data["threshold"] == pytest.approx(0.5)
    assert len(data["probabilities"]) == 2
    assert len(data["decisions"]) == 2
    assert data["probabilities"][0] == pytest.approx(0.30690532282745175)
    assert set(data["decisions"]).issubset({0, 1})


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"records": []},
        {"records": "not-a-list"},
        {"records": ["not-an-object"]},
    ],
)
def test_predict_validation_errors(client: TestClient, bad_payload: dict[str, Any]) -> None:
    response = client.post("/predict", json=bad_payload)
    assert response.status_code in (400, 422)
