# Bank Marketing ML Project — Implementation Plan

## Goal

Build a reproducible machine-learning project that predicts whether a customer
subscribes to a term deposit (`y`) from information available **before** a
marketing call. The project should train and evaluate a model, expose
predictions through an API and a small UI, and be testable and deployable.

## Current starting point

- The project folders and file names are in place, but the source/configuration
  files are empty placeholders. `requirements.txt` currently has a basic
  scientific Python stack.
- `data/raw/bank.csv` is a copy of the supplied `cust.csv`; the original file
  remains unchanged.
- The CSV has 41,188 rows and 21 columns. The target counts are 36,548 `no` and
  4,640 `yes` (about 11.3% positive).
- There are no blank cells in the file, but some categorical fields contain
  the literal value `unknown` (notably `default`, `education`, `job`, `housing`,
  `loan`, and `marital`). Decide how to handle these explicitly; do not
  silently treat them as empty rows.
- The tagged `mlproject-main-readable.md` is a **student-performance** project,
  not this bank-marketing project. It may offer generic structural ideas, but
  do not copy its dataset assumptions, model artifacts, or target logic.

## Recommended implementation order

### 1. Confirm the prediction contract

Before writing model code, record the exact use case in `README.md`:

- Target: `y`, with `yes` as the positive class and `no` as the negative class.
- Prediction timing: before the call, using only information known at that
  point.
- Exclude `duration` from model features. Call duration is only known after the
  call and would leak future information into a before-call prediction.
- Define how the UI/API will represent unknown categorical values and what
  probability threshold means “likely to subscribe.”

**Done when:** these decisions are written down and all code will use the same
target/features contract.

### 2. Set up a clean Python environment and project dependencies

From `D:\titanic\bank_marketing_ml_project`, create and activate a virtual
environment. Update `requirements.txt` with the packages actually used:
data/model packages, `pytest`, and—when implementing those components—FastAPI,
Uvicorn, Streamlit, and any configuration helper used by the app. Avoid adding
packages that the project does not use.

**Done when:** dependencies install in the project environment and imports do
not rely on the unrelated `ml` directory or another project’s environment.

### 3. Implement configuration and data validation

Fill `src/config.py` and `src/data_loader.py` first:

- Resolve project paths relative to the source file, not the current terminal
  directory.
- Read the semicolon-separated CSV (`sep=";"`) from `data/raw/bank.csv`.
- Validate the expected columns, target values, and non-empty dataset.
- Map the target to a consistent binary representation only where needed.
- Treat the literal `unknown` values deliberately and retain useful rows.
- Raise a clear project-level error for missing files, malformed CSV, or invalid
  schema.

Add focused tests under `tests/` for the CSV delimiter, expected schema,
invalid target values, and missing-file behavior.

**Done when:** loading the supplied dataset succeeds and invalid inputs fail
with useful errors.

### 4. Perform exploratory data analysis

Use `notebooks/` for one focused EDA notebook. Check target imbalance,
categorical levels and unknowns, numeric distributions, duplicate rows, and
the meaning of sentinel values such as `pdays=999`. Record findings that affect
preprocessing or evaluation. Keep final training logic in `src/`, not only in
the notebook.

**Done when:** the notebook can run from a clean environment and its
conclusions are reflected in the model pipeline.

### 5. Build preprocessing as part of the model pipeline

Implement `src/preprocessing.py` using scikit-learn transformers:

- Define numeric and categorical feature lists centrally.
- Exclude `y` and `duration` from all input features.
- Impute/encode features inside a `Pipeline` / `ColumnTransformer`, so
  preprocessing is fitted only on training data.
- Use an encoder that can handle categories first seen during prediction.
- Keep `unknown` distinct or map it according to the documented decision.
- Scale numeric features for models that need scaling; do not scale blindly for
  tree-based models.

Test that training and prediction use the same transformation and that an
unseen category does not crash inference.

**Done when:** one fitted pipeline accepts raw feature rows and produces model
inputs without data leakage.

### 6. Establish a baseline and compare models

Implement `src/models.py` and `src/train.py` with at least:

1. A Logistic Regression baseline.
2. One tree-based model as a comparison.

Use a stratified train/test split and a fixed random seed. Compare candidates
using cross-validation on the training partition. Since only about 11.3% of
rows are positive, do not choose a model by accuracy alone; report precision,
recall, F1, confusion matrix, and a probability-ranking metric such as average
precision. Keep the final test partition untouched until model/threshold
selection is complete.

**Done when:** training is reproducible and prints or saves metrics for both
classes and the positive class.

### 7. Select an operating threshold and save the trained pipeline

Choose the probability threshold using validation data or cross-validation—not
the final test set. Explain the precision/recall trade-off for the intended
business use. Then evaluate once on the held-out test set.

Save the complete preprocessing-plus-model pipeline (not just the estimator)
under `artifacts/`, along with a small metrics/metadata file containing the
feature list, threshold, model version, and evaluation date. Ensure
`src/api/app.py` can load the same artifact used by training.

**Done when:** a fresh process can load the saved artifact and make the same
kind of prediction as the training pipeline.

### 8. Add automated tests before building the user-facing layers

Create tests for:

- Data loading and schema/target validation.
- Preprocessing fit/transform and unseen categories.
- Training output and artifact creation using a small test fixture.
- API request validation and prediction response shape.

Use a small synthetic fixture in tests rather than retraining on all 41,188
rows for every test run.

**Done when:** `pytest -q` passes from the project root and tests do not depend
on a previously generated model artifact.

### 9. Implement the prediction API

Build `src/api/app.py` with a typed request model containing only the approved
pre-call feature fields—never `y` or `duration`. Load the trained pipeline
once, validate requests, and return a clear class prediction and probability.
Add a health endpoint and explicit errors for a missing/incompatible artifact.
Keep the chosen threshold and feature contract consistent with training.

**Done when:** the API starts locally and a valid request returns the expected
response; invalid/missing fields return a clear client error.

### 10. Implement the Streamlit interface

Build `streamlit_app.py` with one input control per API feature. Show the
prediction and probability, describe the threshold, and handle API
unavailability with a visible message. Prefer calling the API rather than
maintaining a separate copy of the model logic in the UI.

**Done when:** a user can submit a valid customer profile and see the API
result.

### 11. Package and deploy only after local tests pass

Add the `Dockerfile`, `docker-compose.yml`, and `deployment/nginx.conf` last.
Make the container install the declared dependencies, copy the required source
and model artifact, and expose only the intended service ports. If Compose
starts multiple API instances, verify that Nginx routes requests to them.
Keep secrets out of the image and put only safe example settings in
`.env.example`.

**Done when:** a clean Docker build starts successfully and a prediction can
be made through the configured entry point.

### 12. Document and automate the final workflow

Finish `README.md` with environment setup, data location/schema, training,
tests, API/UI launch commands, and Docker instructions. Add `.gitignore` rules
for virtual environments, caches, logs, local secrets, and generated artifacts
as appropriate. Add `.github/workflows/ci.yml` to install dependencies, run
tests, and compile/check the Python source on pushes and pull requests.

**Done when:** someone can clone the project, follow the README, train and
test it, and understand which generated files are intentionally not committed.

## First practical milestone

Start with Steps 1–3 only: document the target and feature contract, set up the
environment, and make the data loader plus its tests work. Do not start API or
Docker work until this milestone passes.

## Final acceptance checklist

- `duration` and `y` never enter the model feature matrix.
- The raw CSV remains unchanged and is loaded with the correct delimiter.
- Preprocessing is fitted only on training data and is saved with the model.
- Evaluation accounts for class imbalance and uses an untouched test set.
- Tests pass from a clean project environment.
- API and UI use the same feature contract, artifact, and decision threshold.
- README setup instructions work on Windows from the project root.
