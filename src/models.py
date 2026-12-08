from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

OPTIONAL_MODEL_ERRORS: dict[str, str] = {}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Any
    parameters: dict[str, list[Any]]
    optional_module: str | None = None


def build_model_specs(random_state: int = 42) -> list[ModelSpec]:
    OPTIONAL_MODEL_ERRORS.clear()
    specs = [
        ModelSpec(
            "Logistic Regression",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state),
            {"model__C": [0.1, 1.0]},
        ),
        ModelSpec(
            "Decision Tree",
            DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
            {"model__max_depth": [8, None]},
        ),
        ModelSpec(
            "Random Forest",
            RandomForestClassifier(
                class_weight="balanced_subsample",
                n_estimators=100,
                n_jobs=1,
                random_state=random_state,
            ),
            {"model__max_features": ["sqrt", 0.7]},
        ),
        ModelSpec(
            "K-Nearest Neighbors",
            KNeighborsClassifier(n_jobs=1),
            {"model__n_neighbors": [5, 11]},
        ),
        ModelSpec(
            "Support Vector Machine",
            LinearSVC(class_weight="balanced", random_state=random_state),
            {"model__C": [0.1, 1.0]},
        ),
        ModelSpec(
            "Naive Bayes",
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-8]},
        ),
        ModelSpec(
            "Gradient Boosting",
            GradientBoostingClassifier(n_estimators=100, random_state=random_state),
            {"model__learning_rate": [0.05, 0.1]},
        ),
        ModelSpec(
            "AdaBoost",
            AdaBoostClassifier(n_estimators=100, random_state=random_state),
            {"model__learning_rate": [0.5, 1.0]},
        ),
    ]

    optional_specs = (
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
        ("catboost", "CatBoost"),
    )
    for module_name, display_name in optional_specs:
        if find_spec(module_name) is None:
            OPTIONAL_MODEL_ERRORS[module_name] = "Package is not installed."
            continue
        try:
            if module_name == "xgboost":
                from xgboost import XGBClassifier

                estimator = XGBClassifier(
                    eval_metric="logloss",
                    n_estimators=100,
                    n_jobs=1,
                    random_state=random_state,
                    tree_method="hist",
                )
                parameters = {"model__max_depth": [3, 5]}
            elif module_name == "lightgbm":
                from lightgbm import LGBMClassifier

                estimator = LGBMClassifier(
                    class_weight="balanced",
                    n_estimators=100,
                    n_jobs=1,
                    random_state=random_state,
                    verbosity=-1,
                )
                parameters = {"model__num_leaves": [15, 31]}
            else:
                from catboost import CatBoostClassifier

                estimator = CatBoostClassifier(
                    auto_class_weights="Balanced",
                    allow_writing_files=False,
                    iterations=100,
                    random_seed=random_state,
                    thread_count=1,
                    verbose=False,
                )
                parameters = {"model__depth": [4, 6]}
        except (ImportError, OSError) as exc:
            OPTIONAL_MODEL_ERRORS[module_name] = (
                f"Installed package could not be imported: {type(exc).__name__}: {exc}"
            )
            continue

        specs.append(
            ModelSpec(
                display_name,
                estimator,
                parameters,
                optional_module=module_name,
            )
        )

    return specs