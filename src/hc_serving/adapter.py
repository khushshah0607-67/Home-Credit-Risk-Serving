import json
from pathlib import Path
from typing import Any

import joblib  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pandas as pd


class HomeCreditEnsembleAdapter:
    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        summary_path = self.bundle_dir / "summary.json"

        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary.json at {summary_path}")

        self.summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
        self.version: str = str(self.summary.get("model_version", "hc_risk_lgbm_v4"))
        self.threshold: float = float(self.summary["best_cost_threshold"])

        fold_dir = self.bundle_dir / "fold_models"
        fold_paths = sorted(fold_dir.glob("fold_*.joblib"))
        if len(fold_paths) != 5:
            raise FileNotFoundError(f"Expected 5 fold models in {fold_dir}, found {len(fold_paths)}")
        self.models: list[Any] = [joblib.load(p) for p in fold_paths]  # pyright: ignore[reportUnknownMemberType]
        self.required_columns: list[str] = self._resolve_required_cols()


    def _resolve_required_cols(self) -> list[str]:
        summary_cols = [str(c) for c in self.summary.get("selected_cols", [])]
        prep = getattr(self.models[0], "named_steps", {}).get("prep")
        prep_cols = [str(c) for c in getattr(prep, "feature_names_in_", [])]

        base_cols = prep_cols if prep_cols else summary_cols
        if not base_cols:
            raise ValueError("Unable to determine required input columns from bundle.")
        
        return base_cols


    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        if "nst_tx_count" in self.required_columns and "nst_tx_cnt" not in out.columns:
            if "inst_tx_cnt" in out.columns:
                out["nst_tx_cnt"] = out["inst_tx_cnt"]

        missing = [c for c in self.required_columns if c not in out.columns]

        if missing:
            raise ValueError(f"Missing required features: {missing[:10]}")

        return out[self.required_columns]


    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        aligned = self._align_features(df)
        fold_preds = np.column_stack([m.predict_proba(aligned)[:, 1] for m in self.models])
        return fold_preds.mean(axis=1)


    def predict_batch(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            raise ValueError("Input batch must contain at least one record.")

        df = pd.DataFrame(records)
        probs = self.predict_proba(df)
        decisions = (probs>=self.threshold).astype(int)

        return {
            "model_version": self.version,
            "threshold": self.threshold,
            "probs": [round(float(p), 6) for p in probs],
            "decisions": [int(d) for d in decisions]
        }