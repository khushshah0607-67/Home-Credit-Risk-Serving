# Home Credit Risk Serving

### Portable ML Inference · Five-Fold LightGBM Ensemble · FastAPI · Docker

A containerized machine learning inference service built to serve a five-fold LightGBM credit-risk ensemble through a portable, typed, and reproducible API.

**The engineering focus:** turning a trained ML model into a reliable serving system—with explicit preprocessing reconstruction, deterministic feature alignment, native model artifacts, and a clean separation between inference logic and HTTP infrastructure.

---

## Overview

`home-credit-serving` is the model-serving layer for `hc_risk`, a five-fold LightGBM ensemble developed for the Home Credit Default Risk problem.

The service loads native LightGBM boosters, reconstructs the training-time preprocessing pipeline from a declarative JSON manifest, aligns incoming data to the expected feature space, and returns averaged default probabilities with threshold-based decisions.

Rather than depending on serialized end-to-end scikit-learn pipelines, the serving system separates model weights from preprocessing specifications. This makes inference less dependent on training-environment internals and gives the serving layer explicit control over feature transformation.

### Key Engineering Highlights

- **Portable model serialization:** Native LightGBM `.txt` boosters instead of pickled end-to-end ML pipelines.
- **Manifest-driven preprocessing:** Reconstructs preprocessing behavior from exported JSON metadata.
- **Deterministic feature alignment:** Maintains the expected 240-feature inference representation, including rare-category buckets.
- **Five-fold ensemble inference:** Loads and evaluates five boosters, then averages their predicted probabilities.
- **Batch consistency:** Handles heterogeneous feature aliases without introducing batch-dependent scoring behavior.
- **Typed inference API:** FastAPI endpoints with Pydantic request and response contracts.
- **Containerized execution:** Docker-based serving with a non-root runtime and health checks.
- **Automated verification:** Unit and integration tests covering ensemble behavior, preprocessing edge cases, and API contracts.

---

## System Architecture

The serving architecture separates HTTP handling, request validation, preprocessing, model execution, and artifact management.

```mermaid
flowchart TD
    A[Client] --> B[FastAPI Application]
    B --> C[Pydantic Request Validation]
    C --> D[HomeCreditEnsembleAdapter]

    E[Versioned Model Bundle] --> F[JSON Manifest]
    E --> G[Five Native LightGBM Boosters]
    E --> H[Model Metadata]

    F --> D
    G --> D
    H --> D

    D --> I[Input Normalization]
    I --> J[Feature Alignment]
    J --> K[Five-Fold Inference]
    K --> L[Mean Probability]
    L --> M[Threshold-Based Decision]
    M --> N[Typed Prediction Response]
```

### Inference Lifecycle

1. **Initialization:** The FastAPI lifespan loads the model bundle and initializes the `HomeCreditEnsembleAdapter`.
2. **Validation:** Incoming records are validated against the Pydantic request schema.
3. **Input normalization:** Feature aliases are coalesced and input data is prepared for transformation.
4. **Preprocessing:** Manifest-defined imputation, scaling, encoding, and rare-category rules are reconstructed.
5. **Feature alignment:** The transformed representation is aligned to the expected 240-feature layout.
6. **Ensemble inference:** Each of the five native LightGBM boosters produces probability predictions.
7. **Aggregation:** Predictions are averaged across folds and compared against the configured decision threshold.
8. **Response:** The service returns model metadata, probabilities, and binary decisions.

---

## Engineering Decisions & Challenges

The central challenge was not simply exposing a trained model through an endpoint. It was preserving inference behavior across environments while handling the inconsistencies that can emerge between training data preparation and real serving inputs.

### 1. Replacing Fragile Pipeline Serialization

**Problem**

The original serving approach relied on serialized scikit-learn pipelines. Version differences between training and serving environments introduced compatibility problems, including failures caused by changes in internal estimator representations.

**Solution**

The V4 artifact format separates model weights from preprocessing metadata:

- Five native LightGBM booster files (`.txt`).
- `export_manifest.json` containing feature definitions and preprocessing specifications.
- `summary.json` containing model version and decision-threshold metadata.

The serving adapter reconstructs the required preprocessing behavior without unpickling the complete training pipeline.

**Engineering impact:** A more portable inference boundary with explicit, inspectable preprocessing rules.

### 2. Deterministic Feature-Space Reconstruction

**Problem**

One-hot encoding with rare-category grouping can change the effective transformed feature space. In this workflow, mismatches between 249 generated columns and the expected 240 model features created an inference alignment problem.

**Solution**

The exported manifest preserves the required input/output feature names and rare-category metadata, including `ohe_infrequent_categories_`.

The adapter applies the exported rules and aligns the transformed data to the expected 240-feature representation, including the appropriate `*_infrequent_sklearn` buckets.

**Engineering impact:** The serving representation follows the exported model contract instead of relying on assumptions about encoder behavior at runtime.

### 3. Batch-Invariant Feature Alias Handling

**Problem**

The input data contained legacy aliases such as `inst_tx_cnt` and `nst_tx_cnt`.

A naive column-presence check could fail when records containing different aliases appeared in the same batch, leaving missing values and potentially changing prediction behavior.

**Solution**

The adapter uses vectorized `combine_first` logic to coalesce `inst_tx_cnt` into `nst_tx_cnt` before transformation.

This ensures that equivalent records retain consistent feature information whether processed individually or together.

**Engineering impact:** Improved batch consistency and protection against silent signal loss during preprocessing.

### 4. Defensive Numerical Preprocessing

The adapter explicitly handles several edge cases that can destabilize inference:

- `NaN` and infinite values.
- Missing values encountered during most-frequent imputation.
- Zero-variance scaling behavior.
- DataFrame fragmentation caused by repeated column assignment.

Feature preparation uses consolidated alignment operations rather than repeated assignments, reducing unnecessary DataFrame fragmentation.

**Engineering impact:** More predictable preprocessing behavior across heterogeneous inference inputs.

### 5. Separation of Inference and API Responsibilities

`HomeCreditEnsembleAdapter` is independent of FastAPI request and response schemas.

This separation keeps model loading, preprocessing, feature alignment, and ensemble scoring isolated from HTTP transport concerns.

The FastAPI application handles lifecycle management, request validation, routing, and response serialization, while the adapter owns the ML inference workflow.

**Engineering impact:** A modular serving architecture that can be tested independently of the API layer.

---

## Model Artifact Architecture

The serving system uses a structured V4 model bundle.

| Artifact | Responsibility |
|---|---|
| `export_manifest.json` | Fold paths, input/output feature names, preprocessing rules, and rare-category metadata |
| `summary.json` | Model version and optimized decision threshold |
| `fold_models/*.txt` | Five native LightGBM booster models |
| `oof_probs_tuned_lgbm.npy` | Reference out-of-fold probabilities for offline sanity checks |

The manifest and summary form the contract between model export and the serving adapter.

This design keeps model parameters separate from preprocessing metadata and avoids coupling inference to a serialized scikit-learn pipeline.

---

## API Interface

The service exposes a lightweight HTTP interface for model inference and readiness checks.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service and model readiness |
| `POST` | `/predict` | Batch credit-risk probability inference |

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

*The request and response illustrate the API structure; the example records are not a complete production feature payload.*

### API Design

- Pydantic v2 request and response models.
- Batch-oriented prediction interface.
- Explicit model version and threshold in prediction responses.
- Input validation with HTTP 422 responses for invalid requests.
- Model initialization through FastAPI lifespan management.
- Interactive OpenAPI documentation through `/docs`.

---

## Testing & Quality Assurance

Testing focuses on the behavior of the inference adapter and the API boundary.

### Unit Tests — Inference Adapter

- Five-fold probability averaging.
- Batch-versus-individual prediction invariance for mixed feature aliases.
- Default threshold behavior when threshold metadata is absent.
- Fail-fast behavior for missing model artifacts.
- Preservation of caller-provided input data.

### Integration Tests — FastAPI

- Health endpoint readiness.
- Prediction request and response contracts.
- Prediction ordering.
- Invalid request handling and HTTP 422 validation responses.
- Isolated adapter testing using a stub implementation.

### Code Quality

The project uses:

- **Ruff** for formatting and linting.
- **mypy** for static type checking.
- **pytest** for automated tests.
- **HTTPX** for API-level testing.

Dependency versions are maintained through `pyproject.toml` and `uv.lock` for reproducible environments.

---

## Containerization

The service is packaged using Docker and Docker Compose.

The container environment is designed around the requirements of native LightGBM inference:

- Python 3.13 slim base image.
- `libgomp1` runtime dependency for LightGBM.
- Non-root application user.
- Unbuffered application logs.
- Disabled bytecode generation.
- Container health check on the serving API.

Model artifacts are maintained separately from source control and supplied through the configured model bundle directory.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.13 |
| API | FastAPI, Uvicorn |
| ML Inference | LightGBM |
| Data Processing | NumPy, pandas |
| Validation & Configuration | Pydantic v2, pydantic-settings |
| Model Artifacts | Native LightGBM, JSON |
| Testing | pytest, HTTPX |
| Code Quality | Ruff, mypy |
| Packaging | uv |
| Deployment | Docker, Docker Compose |

---

## Project Structure

```text
Home-Credit-Risk-Serving/
│
├── artifacts/
│   └── hc_risk/                 # Local V4 model bundle
│       ├── export_manifest.json
│       ├── summary.json
│       ├── oof_probs_tuned_lgbm.npy
│       └── fold_models/
│
├── src/
│   └── hc_serving/
│       ├── __init__.py
│       ├── adapter.py           # Model loading and inference pipeline
│       ├── app.py               # FastAPI application and lifecycle
│       └── schemas.py           # Typed API contracts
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

## Related Work

**[ML-Systems-Starter](https://github.com/khushshah0607-67/ML-Systems-Starter)**

A supporting repository for reusable ML systems patterns and artifact conventions.

---

## Author

**Khush Shah**

[GitHub](https://github.com/khushshah0607-67) · [LinkedIn](https://www.linkedin.com/in/khush-shah-ks0607/)

