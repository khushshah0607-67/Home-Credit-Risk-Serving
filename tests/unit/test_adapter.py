import copy
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from hc_serving.adapter import HomeCreditEnsembleAdapter

BUNDLE_DIR = Path("artifacts/hc_risk")
SKIP_IF_NO_BUNDLE = pytest.mark.skipif(
    not BUNDLE_DIR.exists(),
    reason="artifacts/hc_risk not present in this environment",
)


@pytest.fixture
def adapter() -> HomeCreditEnsembleAdapter:
    if not BUNDLE_DIR.exists():
        pytest.skip("artifacts/hc_risk not present in this environment")

    return HomeCreditEnsembleAdapter(BUNDLE_DIR)


@SKIP_IF_NO_BUNDLE
def test_multifold_averaging_and_batch_order_invariance(
    adapter: HomeCreditEnsembleAdapter,
) -> None:
    rows = [
        {"inst_tx_cnt": 3},
        {"nst_tx_cnt": 5},
        {"inst_tx_cnt": 1},
    ]

    batch_probs = adapter.predict_proba_batch(rows)
    solo_probs = np.asarray([adapter.predict_proba_batch([r])[0] for r in rows])

    assert batch_probs.shape == (len(rows),)
    assert np.allclose(batch_probs, solo_probs, atol=1e-12)
    assert len(adapter.folds) >= 2


@SKIP_IF_NO_BUNDLE
def test_threshold_boundary_and_missing_summary_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle_copy = tmp_path / "bundle_no_summary"
    bundle_copy.mkdir()

    manifest_txt = (BUNDLE_DIR / "export_manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_txt)

    for fold in manifest.get("folds", []):
        booster_path = (BUNDLE_DIR / fold["booster_file"]).resolve()
        fold["booster_file"] = str(booster_path)

    (bundle_copy / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    adapter = HomeCreditEnsembleAdapter(bundle_copy)
    assert adapter.threshold == 0.5

    monkeypatch.setattr(adapter, "predict_proba_batch", lambda rows: np.asarray([0.499999, 0.5, 0.9], dtype=np.float64))

    preds = adapter.predict_batch([{"inst_tx_cnt": 1}, {"inst_tx_cnt": 2}, {"inst_tx_cnt": 3}])
    assert [p["decision"] for p in preds] == [0, 1, 1]
    assert all(p["threshold"] == 0.5 for p in preds)


def test_missing_manifest_and_missing_booster_fail_fast(tmp_path: Path) -> None:
    empty_dir = tmp_path / "no_manifest"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        HomeCreditEnsembleAdapter(empty_dir)

    broken_bundle = tmp_path / "broken_bundle"
    broken_bundle.mkdir()
    manifest = {
        "version": "v4",
        "folds": [
            {
                "fold": 0,
                "booster_file": "does_not_exist.txt",
                "feature_names_in": ["nst_tx_cnt"],
            }
        ],
    }
    (broken_bundle / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(lgb.basic.LightGBMError):
        HomeCreditEnsembleAdapter(broken_bundle)


@SKIP_IF_NO_BUNDLE
def test_caller_inputs_not_mutated_and_models_property_order(adapter: HomeCreditEnsembleAdapter) -> None:
    original_rows = [{"inst_tx_cnt": 3}]
    snapshot = copy.deepcopy(original_rows)

    _ = adapter.predict_batch(original_rows)

    assert original_rows == snapshot
    assert len(adapter.models) == len(adapter.folds)
    assert all(isinstance(m, lgb.Booster) for m in adapter.models)
    for model, fold in zip(adapter.models, adapter.folds, strict=True):
        assert model is fold["booster"]
