from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import lightgbm as lgb
import numpy as np
import pandas as pd


class _FoldEntry(TypedDict):
    fold: int
    booster: lgb.Booster
    feature_names_in: list[str] | None
    feature_names_out: list[str] | None
    ohe_infrequent_categories: list[list[Any] | None] | None
    preprocessor: dict[str, Any] | None


class HomeCreditEnsembleAdapter:
    def __init__(self, bundle_dir: str | Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        manifest_path = self.bundle_dir / "export_manifest.json"
        raw_manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest: dict[str, Any] = raw_manifest if isinstance(raw_manifest, dict) else {}

        summary_path = self.bundle_dir / "summary.json"
        if summary_path.exists():
            raw_summary: Any = json.loads(summary_path.read_text(encoding="utf-8"))
            self.summary: dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else {}
        else:
            self.summary = {}

        self.threshold: float = float(self.summary.get("best_cost_threshold", 0.5))

        raw_version: Any = self.summary.get("version") or self.manifest.get("version") or "v4"
        self.version: str = str(raw_version)

        raw_folds: Any = self.manifest.get("folds", [])
        fold_entries: list[dict[str, Any]] = raw_folds if isinstance(raw_folds, list) else []

        self.folds: list[_FoldEntry] = []
        for entry in fold_entries:
            booster_rel = str(entry["booster_file"])
            booster_path = self.bundle_dir / booster_rel
            booster = lgb.Booster(model_file=str(booster_path))

            raw_feats: Any = entry.get("feature_names_in")
            feature_names = [str(col) for col in raw_feats] if isinstance(raw_feats, list) else None

            raw_feats_out: Any = entry.get("feature_names_out")
            feature_names_out = [str(col) for col in raw_feats_out] if isinstance(raw_feats_out, list) else None

            raw_infreq: Any = entry.get("ohe_infrequent_categories_")
            ohe_infrequent_categories: list[list[Any] | None] | None = None
            if isinstance(raw_infreq, list):
                ohe_infrequent_categories = [list(item) if isinstance(item, list) else None for item in raw_infreq]

            raw_prep: Any = entry.get("preprocessor")
            preprocessor = raw_prep if isinstance(raw_prep, dict) else None

            self.folds.append(
                {
                    "fold": int(entry["fold"]),
                    "booster": booster,
                    "feature_names_in": feature_names,
                    "feature_names_out": feature_names_out,
                    "ohe_infrequent_categories": ohe_infrequent_categories,
                    "preprocessor": preprocessor,
                }
            )

    @property
    def models(self) -> list[lgb.Booster]:
        return [entry["booster"] for entry in self.folds]

    @staticmethod
    def _apply_aliases_and_features(df: pd.DataFrame, feature_names: list[str] | None) -> pd.DataFrame:
        out = df.copy()
        # Version 4 backward-compatibility alias (handles mixed/ragged batches too)
        if "inst_tx_cnt" in out.columns:
            if "nst_tx_cnt" in out.columns:
                out["nst_tx_cnt"] = out["nst_tx_cnt"].combine_first(out["inst_tx_cnt"])
            else:
                out["nst_tx_cnt"] = out["inst_tx_cnt"]
        if feature_names:
            out = out.reindex(columns=feature_names)
        return out

    @staticmethod
    def _collect_produced_feature_names(df: pd.DataFrame, prep: dict[str, Any]) -> tuple[list[str], list[str]]:
        produced: list[str] = []
        cat_cols: list[str] = []
        raw_transformers: Any = prep.get("transformers", [])
        transformers: list[dict[str, Any]] = raw_transformers if isinstance(raw_transformers, list) else []

        for tr in transformers:
            tr_name = str(tr.get("name", ""))
            raw_cols: Any = tr.get("columns", [])
            cols = [str(c) for c in raw_cols] if isinstance(raw_cols, (list, tuple)) else [str(raw_cols)]

            if tr_name == "cat":
                cat_cols = cols
                raw_sub_spec: Any = tr.get("spec")
                sub_spec = raw_sub_spec if isinstance(raw_sub_spec, dict) else None
                steps = sub_spec.get("steps", []) if sub_spec else []
                ohe_spec: dict[str, Any] = {}
                for step in steps:
                    if isinstance(step, dict) and step.get("name") == "ohe":
                        step_spec = step.get("spec")
                        if isinstance(step_spec, dict):
                            ohe_spec = step_spec
                        break
                raw_cats = ohe_spec.get("categories_", [])
                cats_list = raw_cats if isinstance(raw_cats, list) else []
                for col_name, cats in zip(cols, cats_list, strict=False):
                    cat_vals = cats if isinstance(cats, list) else []
                    for cat_val in cat_vals:
                        produced.append(f"cat__{col_name}_{cat_val}")
            else:
                prefix = tr_name or "num"
                for col_name in cols:
                    produced.append(f"{prefix}__{col_name}")

        # Keep length consistent with df if needed
        _ = len(df)
        return produced, cat_cols

    @staticmethod
    def _align_transformed_matrix(
        matrix: np.ndarray,
        produced_names: list[str],
        target_names: list[str] | None,
        *,
        raw_df: pd.DataFrame,
        cat_cols: list[str],
        infrequent_categories: list[list[Any] | None] | None,
    ) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if not target_names:
            return arr

        col_to_idx = {name: i for i, name in enumerate(produced_names)}
        aligned = np.zeros((arr.shape[0], len(target_names)), dtype=np.float64)

        for j, target in enumerate(target_names):
            idx = col_to_idx.get(target)
            if idx is not None and idx < arr.shape[1]:
                aligned[:, j] = arr[:, idx]

        # Map infrequent raw category values into *_infrequent_sklearn buckets.
        if infrequent_categories and cat_cols:
            target_to_idx = {name: j for j, name in enumerate(target_names)}
            for col_i, col_name in enumerate(cat_cols):
                if col_i >= len(infrequent_categories):
                    continue
                infreq_vals = infrequent_categories[col_i]
                if not infreq_vals or col_name not in raw_df.columns:
                    continue
                bucket_name = f"cat__{col_name}_infrequent_sklearn"
                bucket_j = target_to_idx.get(bucket_name)
                if bucket_j is None:
                    continue
                col_vals = raw_df[col_name].to_numpy(dtype=object)
                infreq_set = set(infreq_vals)
                mask = np.array([v in infreq_set for v in col_vals], dtype=bool)
                if np.any(mask):
                    aligned[mask, bucket_j] = 1.0

        return aligned

    def _transform_for_fold(self, df: pd.DataFrame, fold_entry: _FoldEntry) -> Any:
        prep = fold_entry["preprocessor"]
        feats = fold_entry["feature_names_in"] or list(fold_entry["booster"].feature_name())
        aligned = self._apply_aliases_and_features(df, feats)
        if prep is None:
            return aligned

        matrix = self._apply_spec(aligned, prep)
        target_names = fold_entry["feature_names_out"]
        if target_names:
            produced_names, cat_cols = self._collect_produced_feature_names(aligned, prep)
            matrix = self._align_transformed_matrix(
                matrix,
                produced_names,
                target_names,
                raw_df=aligned,
                cat_cols=cat_cols,
                infrequent_categories=fold_entry["ohe_infrequent_categories"],
            )
        return matrix

    def _apply_spec(self, data: Any, spec: dict[str, Any]) -> Any:
        kind = spec.get("type")

        if kind == "ColumnTransformer":
            parts: list[np.ndarray] = []
            df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
            raw_transformers: Any = spec.get("transformers", [])
            transformers: list[dict[str, Any]] = raw_transformers if isinstance(raw_transformers, list) else []

            for tr in transformers:
                raw_cols: Any = tr["columns"]
                if isinstance(raw_cols, (list, tuple)):
                    col_list = [str(c) for c in raw_cols]
                    sub = df[col_list]
                else:
                    sub = df[[str(raw_cols)]]

                raw_sub_spec: Any = tr.get("spec")
                sub_spec = raw_sub_spec if isinstance(raw_sub_spec, dict) else None

                raw_arr: Any = sub.to_numpy(dtype=object) if sub_spec is None else self._apply_spec(sub, sub_spec)
                arr = np.asarray(raw_arr)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                parts.append(arr)

            return np.hstack(parts) if parts else np.empty((len(df), 0))

        if kind == "Pipeline":
            cur: Any = data
            raw_steps: Any = spec.get("steps", [])
            steps: list[dict[str, Any]] = raw_steps if isinstance(raw_steps, list) else []
            for step in steps:
                raw_step_spec: Any = step.get("spec")
                if isinstance(raw_step_spec, dict):
                    cur = self._apply_spec(cur, raw_step_spec)
            return cur

        if kind == "SimpleImputer":
            raw_stats: Any = spec.get("statistics_")
            if isinstance(data, pd.DataFrame):
                arr = data.to_numpy(dtype=object).copy()
            else:
                arr = np.asarray(data, dtype=object).copy()

            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)

            if raw_stats is not None:
                stats_list = list(raw_stats)
                is_numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in stats_list)
                if is_numeric:
                    num_arr = np.asarray(arr, dtype=np.float64)
                    stats_arr = np.asarray(stats_list, dtype=np.float64)
                    mask = np.asarray(pd.isna(num_arr), dtype=bool) | np.isinf(num_arr)
                    for j in range(num_arr.shape[1]):
                        row_mask = mask[:, j]
                        if np.any(row_mask):
                            num_arr[row_mask, j] = stats_arr[j]
                    return num_arr

                # Categorical / string imputer (e.g. most_frequent)
                mask = np.asarray(pd.isna(arr), dtype=bool)
                for j in range(arr.shape[1]):
                    row_mask = mask[:, j]
                    if np.any(row_mask):
                        arr[row_mask, j] = stats_list[j]
            return arr

        if kind == "StandardScaler":
            arr = np.asarray(data, dtype=float).copy()
            if bool(spec.get("with_mean", True)) and spec.get("mean_") is not None:
                arr = arr - np.asarray(spec["mean_"], dtype=float)
            if bool(spec.get("with_std", True)) and spec.get("scale_") is not None:
                scale = np.asarray(spec["scale_"], dtype=float)
                scale = np.where(scale == 0, 1.0, scale)
                arr = arr / scale
            return arr

        if kind == "OneHotEncoder":
            arr = data.to_numpy() if isinstance(data, pd.DataFrame) else np.asarray(data)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            raw_cats: Any = spec.get("categories_", [])
            cats_list: list[Any] = raw_cats if isinstance(raw_cats, list) else []
            encoded_cols: list[np.ndarray] = []
            for j, cats in enumerate(cats_list):
                col_vals = arr[:, j]
                cat_arr = np.asarray(cats)
                oh = (col_vals[:, None] == cat_arr[None, :]).astype(float)
                encoded_cols.append(oh)
            return np.hstack(encoded_cols) if encoded_cols else np.empty((len(arr), 0))

        raise ValueError(f"Unsupported preprocessor spec: {kind}")

    def predict_proba_batch(self, rows: list[dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(rows)
        fold_probs: list[np.ndarray] = []
        for entry in self.folds:
            features = self._transform_for_fold(df, entry)
            raw_preds: Any = entry["booster"].predict(features)
            preds = np.asarray(raw_preds, dtype=np.float64)
            fold_probs.append(preds)
        stacked = np.vstack(fold_probs)
        return np.asarray(np.mean(stacked, axis=0), dtype=np.float64)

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
