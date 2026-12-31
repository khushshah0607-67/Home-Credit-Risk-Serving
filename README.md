# Home Credit Risk — ML Training & Model Serving

### End-to-End Machine Learning · LightGBM Ensemble · Optuna · SHAP · FastAPI · Docker

An end-to-end machine learning project covering model development, experimentation, explainability, artifact engineering, and production-oriented inference for credit default risk prediction.

The project combines a tuned five-fold LightGBM ensemble with a portable model-serving architecture designed to preserve training-time preprocessing behavior across inference environments.

**From model experimentation to reliable inference: building both the predictive model and the engineering system around it.**

---

## Project Overview

Credit risk prediction is a binary classification problem where the objective is to estimate the probability of a customer defaulting on a loan.

This project approaches the problem through two connected engineering components:

| Component | Focus |
|---|---|
| **`hc_risk`** | Model development, experimentation, validation, optimization, and explainability |
| **`hc_serving`** | Model artifact export, preprocessing reconstruction, ensemble inference, and API deployment |

The training workflow evaluates candidate tabular models and preprocessing strategies, tunes LightGBM using Optuna, and validates the selected model using stratified five-fold cross-validation.

The final model consists of five fold-specific LightGBM boosters. These are exported as native model files and consumed by a separate FastAPI serving application.

### Key Highlights

- Compared multiple tabular model families and feature/preprocessing configurations.
- Used stratified five-fold cross-validation for model evaluation and ensemble construction.
- Applied Optuna-based hyperparameter optimization to LightGBM.
- Evaluated probability calibration and selected a cost-aware classification threshold.
- Used SHAP for global feature attribution and individual prediction analysis.
- Built a five-fold ensemble with averaged probability predictions.
- Designed a manifest-driven preprocessing reconstruction system.
- Preserved the expected 240-feature inference representation.
- Addressed training-to-serving inconsistencies involving rare categories, missing values, and feature aliases.
- Exported native LightGBM boosters instead of relying on serialized end-to-end scikit-learn pipelines.
- Developed a typed FastAPI inference service with automated tests and Docker support.

---

# 1. Machine Learning Development — `hc_risk`

## 1.1 Problem Framing & Validation Strategy

The task is framed as binary credit-risk classification.

The model estimates a probability of default for each input record. A decision threshold subsequently converts that probability into a binary prediction.

- **Prediction target:** Probability of credit default.
- **Task:** Binary classification.
- **Modeling approach:** Gradient-boosted decision trees.
- **Validation:** Stratified five-fold cross-validation.
- **Final architecture:** Five-fold LightGBM ensemble.

### Cross-Validation Strategy

A `StratifiedKFold` strategy with five folds was used to preserve the target class distribution across validation splits.

Each fold trains an independent LightGBM model, allowing evaluation across multiple data partitions rather than relying on a single train-validation split.

The fold predictions also form the basis of the final ensemble and the saved out-of-fold probability reference.

This provides a more systematic evaluation process and supports downstream probability analysis and decision-threshold selection.

## 1.2 Model Comparison & Experimentation

Before selecting the final model, multiple tabular model families and feature/preprocessing configurations were compared under the same five-fold cross-validation framework.

The experimentation process considered both predictive behavior and practical engineering constraints.

### Evaluation Dimensions

- Classification discrimination and predictive performance.
- Cost-sensitive decision performance.
- Effects of alternative feature and preprocessing configurations.
- Training time and computational efficiency.
- Checkpoint and training-resumption reliability.
- Inference efficiency and deployment suitability.

### Model Selection

The tuned five-fold LightGBM ensemble was selected for the V4 serving bundle based on its cross-validation and cost-performance balance, alongside its suitability for native artifact export.

The decision considered more than predictive performance alone: the model also needed to fit a reproducible and maintainable inference architecture.

## 1.3 Feature Engineering & Preprocessing

A consistent feature representation is essential for both model quality and reliable inference.

The preprocessing workflow accounts for heterogeneous tabular inputs, missing values, categorical variables, and the feature-space changes introduced by encoding.

### Input Normalization

Feature names are standardized around the training-time input schema.

Legacy and alternate feature names are handled through deterministic alias normalization. For example:

`inst_tx_cnt` → `nst_tx_cnt`

This prevents equivalent information from being lost when different records use different feature aliases.

### Missing-Value Handling

Preprocessing includes explicit handling for:

- Missing numeric and categorical values.
- `NaN` and infinite numerical values.
- Missing values encountered during most-frequent categorical imputation.
- Zero-variance features and zero-scale numerical transformations.

These safeguards help maintain a valid numerical representation throughout preprocessing and inference.

### Categorical Encoding & Rare-Category Handling

One-hot encoding is used to represent categorical features, with infrequent-category grouping following `min_frequency=100` semantics.

Rare-category metadata is retained so that inference can reproduce the expected encoded representation.

The exported preprocessing contract preserves:

- Input feature names.
- Output feature names.
- Encoding and imputation specifications.
- Infrequent-category metadata through `ohe_infrequent_categories_`.

### Feature-Space Alignment

The serving pipeline reconstructs the expected transformed feature layout and aligns it to exactly 240 features.

This is particularly important because rare-category grouping and encoding behavior can otherwise result in differences between generated and expected feature columns.

The final ordering follows the exported `feature_names_out` contract.

## 1.4 Hyperparameter Optimization with Optuna

Optuna was used to refine LightGBM hyperparameters and improve the balance between cross-validation generalization and cost-sensitive performance.

The tuning workflow forms part of the model-selection process rather than treating the initial model configuration as the final solution.

The selected configuration was used to build the five-fold model ensemble exported in V4.

## 1.5 Probability Evaluation & Decision Thresholding

Credit-risk probabilities and binary decisions serve different purposes.

The model produces a probability estimate, while a separate threshold determines the final classification.

The project evaluates probability calibration and uses a cost-aware threshold-selection strategy rather than assuming that 0.5 is always the optimal decision boundary.

The selected threshold is stored as `best_cost_threshold` in the exported model metadata.

A fallback threshold of `0.5` is used by the serving layer when a configured threshold is unavailable.

This keeps probability estimation separate from the business-oriented decision rule.

## 1.6 SHAP Explainability

Model interpretability is incorporated into the offline evaluation workflow using tree-based SHAP analysis.

The objective is to understand which features influence model predictions and to inspect whether the learned behavior is consistent with the intended credit-risk problem.

### Explainability Analysis

- **Global feature attribution:** Identifying influential features across model predictions.
- **Local feature attribution:** Examining feature contributions for individual predictions.
- **Non-linear behavior:** Inspecting how feature values influence model output.
- **Prediction auditing:** Investigating high-risk and low-risk predictions.
- **Feature sanity checks:** Using attribution patterns to review feature engineering and unexpected model behavior.

SHAP analysis is kept outside the real-time prediction endpoint.

This separates interpretability and offline auditing from the latency-sensitive inference path while retaining explainability as part of model evaluation.

---

# 2. Model Architecture & Ensemble Strategy

The selected model uses five independent LightGBM boosters trained through the five-fold validation workflow.

Instead of deploying a single fold model, the serving layer evaluates all five boosters and averages their probability predictions.

For an input record \(x\), the ensemble prediction is:

$$
P(y=1\mid x)=\frac{1}{5}\sum_{i=1}^{5}P_i(y=1\mid x)
$$

The averaged probability is subsequently compared with the configured decision threshold:

$$
\hat{y} = \mathbb{1}\left(P(y=1\mid x)\geq t\right)
$$

Where:
- \(\hat{y}\) is the predicted binary class.
- \(P(y=1\mid x)\) is the ensemble-predicted default probability.
- \(t\) is the configured decision threshold.
- \(\mathbb{1}(\cdot)\) returns 1 when the condition is true and 0 otherwise.

This separates the model's probability output from the final binary classification decision.

---

# 3. Model Export & Artifact Engineering

A major engineering objective was to establish a clean boundary between model training and model serving.

Rather than serializing the complete preprocessing and model pipeline using pickle or joblib, the project exports native LightGBM boosters alongside explicit preprocessing metadata.

This reduces dependence on serialized scikit-learn internals and makes the serving contract more transparent.

### V4 Artifact Bundle

| Artifact | Responsibility |
|---|---|
| `fold_models/*.txt` | Five native LightGBM booster models |
| `export_manifest.json` | Fold paths, input/output feature names, preprocessing rules, and rare-category metadata |
| `summary.json` | Model version and selected decision threshold |
| `oof_probs_tuned_lgbm.npy` | Reference out-of-fold probabilities for offline validation |

### Why Native Model Export?

The earlier serialized-pipeline approach encountered compatibility issues across scikit-learn versions.

The training and serving environments used different versions, resulting in problems with serialized estimator internals.

The V4 approach separates:

- Model parameters from preprocessing definitions.
- Training-time preprocessing specifications from serving implementation.
- Model export from API deployment.

The serving adapter reconstructs the required preprocessing behavior using the exported manifest and loads the LightGBM boosters directly.

---

# 4. ML Engineering — `hc_serving`

## 4.1 Serving Architecture

The inference service is built using FastAPI and a dedicated `HomeCreditEnsembleAdapter`.

The adapter owns model loading, preprocessing reconstruction, feature alignment, and ensemble prediction.

The API layer handles request validation, application lifecycle, routing, and response serialization.

### Architecture

```mermaid
flowchart TD
    A[Training & Experimentation] --> B[Five-Fold LightGBM Ensemble]
    B --> C[Model Export Pipeline]

    C --> D[Native Booster Files]
    C --> E[Preprocessing Manifest]
    C --> F[Model Metadata]

    D --> G[HomeCreditEnsembleAdapter]
    E --> G
    F --> G

    H[Client Request] --> I[FastAPI]
    I --> J[Pydantic Validation]
    J --> G

    G --> K[Input Normalization]
    K --> L[Preprocessing Reconstruction]
    L --> M[240-Feature Alignment]
    M --> N[Five-Fold Inference]
    N --> O[Probability Averaging]
    O --> P[Threshold-Based Decision]
    P --> Q[Prediction Response]
```

## 4.2 Training-to-Serving Preprocessing Parity

One of the most important challenges was ensuring that the serving implementation reproduced the feature transformations expected by the trained models.

### Rare-Category Alignment

Rare-category grouping caused a mismatch between 249 generated/expanded columns and the expected 240-feature model representation.

The serving adapter uses the exported infrequent-category metadata and output feature names to reconstruct the required representation.

### Mixed Feature Aliases

A heterogeneous batch could contain records using different aliases for the same underlying feature.

Naive column-presence checks could result in missing information and inconsistent scores.

The adapter uses vectorized `combine_first` operations to normalize aliases before transformation.

### Numerical Stability

The inference pipeline explicitly handles missing values, infinite values, imputation edge cases, and zero-scale transformations.

### Efficient DataFrame Construction

Repeated column assignment previously introduced DataFrame fragmentation warnings.

The serving implementation uses consolidated feature alignment and single-pass frame construction to avoid unnecessary fragmentation.

## 4.3 Inference Adapter

`HomeCreditEnsembleAdapter` encapsulates the complete ML inference workflow independently of the API schemas.

Its responsibilities include:

- Loading the exported manifest and model metadata.
- Loading five native LightGBM boosters.
- Reconstructing preprocessing behavior.
- Normalizing incoming feature aliases.
- Aligning transformed data to the expected feature schema.
- Handling numerical preprocessing edge cases.
- Generating fold-level probability predictions.
- Averaging ensemble probabilities.
- Applying the configured classification threshold.

The adapter also preserves caller-provided input data rather than mutating the original records or DataFrames.

## 4.4 FastAPI Application

The FastAPI application initializes the inference adapter through its lifespan mechanism.

The loaded adapter is stored in application state and reused for prediction requests.

This avoids rebuilding the model and preprocessing components for every incoming request.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model and service readiness |
| `POST` | `/predict` | Batch credit-risk inference |

### Health Response

```json
{
  "status": "ok",
  "model_version": "v4",
  "n_folds": 5
}
```

### Prediction Request

```json
{
  "records": [
    { "inst_tx_cnt": 3 },
    { "nst_tx_cnt": 5 },
    { "inst_tx_cnt": 1 }
  ]
}
```

### Prediction Response

```json
{
  "model_version": "v4",
  "threshold": 0.5,
  "probabilities": [
    0.30690532282745175,
    0.3055846769285562,
    0.39773062211220306
  ],
  "decisions": [0, 0, 0]
}
```

*These examples illustrate the API contract; the abbreviated records are not a complete production feature payload.*

### API Design Considerations

- Typed request and response schemas using Pydantic v2.
- Batch-oriented prediction.
- Explicit model version and threshold in responses.
- HTTP 422 validation for malformed or empty requests.
- Model initialization during application lifespan.
- Interactive OpenAPI documentation.

---

# 5. Testing & Reliability

Testing covers both the model-serving adapter and the HTTP interface.

### Unit Testing

The inference adapter is tested for:

- Correct five-fold probability averaging.
- Batch-versus-individual prediction invariance for mixed feature aliases.
- Default threshold fallback behavior.
- Fail-fast behavior when model artifacts are missing.
- Preservation of caller-provided input data.

### Integration Testing

The FastAPI application is tested for:

- Health endpoint readiness.
- Prediction request and response contracts.
- Prediction ordering.
- Invalid request handling.
- HTTP 422 validation behavior.
- Isolated API behavior using a stub adapter.

### Static Analysis & Code Quality

| Tool | Purpose |
|---|---|
| pytest | Automated testing |
| HTTPX | API integration testing |
| Ruff | Formatting and linting |
| mypy | Static type checking |
| uv | Dependency and environment management |

The project uses a locked dependency specification through `uv.lock` to support reproducible environments.

---

# 6. Containerization & Deployment Architecture

The inference application is containerized using Docker and Docker Compose.

The runtime environment includes:

- Python 3.13 slim base image.
- LightGBM runtime dependency (`libgomp1`).
- Non-root application user.
- Unbuffered application logging.
- Disabled Python bytecode generation.
- Container health checks.

The model artifact bundle is maintained separately from source control and supplied through the configured `MODEL_BUNDLE_DIR`.

This keeps model artifacts independent of the application source and allows the serving application to load a specified model bundle at runtime.

---

# 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.13 |
| Machine Learning | LightGBM |
| Hyperparameter Optimization | Optuna |
| Model Explainability | SHAP |
| Validation & Evaluation | StratifiedKFold, scikit-learn |
| Data Processing | NumPy, pandas |
| Model Serving | FastAPI, Uvicorn |
| Data Validation | Pydantic v2 |
| Configuration | pydantic-settings |
| Artifact Management | Native LightGBM, JSON |
| Testing | pytest, HTTPX |
| Static Analysis | Ruff, mypy |
| Dependency Management | uv |
| Containerization | Docker, Docker Compose |

---

# 8. Repository Structure

```text
Home-Credit-Risk-Serving/
│
├── artifacts/
│   └── hc_risk/                  # Local V4 model bundle
│       ├── export_manifest.json
│       ├── summary.json
│       ├── oof_probs_tuned_lgbm.npy
│       └── fold_models/
│
├── src/
│   └── hc_serving/
│       ├── __init__.py
│       ├── adapter.py            # Inference and preprocessing adapter
│       ├── app.py                # FastAPI application
│       └── schemas.py            # Request/response contracts
│
├── tests/
│   ├── unit/
│   │   └── test_adapter.py
│   └── integration/
│       └── test_api.py
│
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

---

# 9. Related Engineering Work

**[ML-Systems-Starter](https://github.com/khushshah0607-67/ML-Systems-Starter)**

A supporting repository focused on reusable machine learning systems patterns and artifact conventions.

---

## Author

**Khush Shah**

[GitHub](https://github.com/khushshah0607-67) · [LinkedIn](https://www.linkedin.com/in/khush-shah-ks0607/)

