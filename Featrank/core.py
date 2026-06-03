"""
featrank.core
─────────────
Training + importance extraction logic, fully framework-agnostic.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder


# types 

TaskType = Literal["clf", "reg"]


@dataclass
class FeatureResult:
    name: str
    mdi_score: float
    perm_score: float
    perm_std: float
    null_pct: float = 0.0
    rank: int = 0


@dataclass
class RankResult:
    target: str
    task: TaskType
    cv_score: float
    cv_metric: str
    n_samples: int
    n_features: int
    features: list[FeatureResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


#  auto-detect task 

def detect_task(series: pd.Series) -> TaskType:
    """Heuristic: ≤10 unique values or object/bool dtype → classifier."""
    if series.dtype == object or series.dtype == bool:
        return "clf"
    if series.nunique() <= 10:
        return "clf"
    return "reg"


#  data loading + cleaning 

def load_and_prepare(
    csv_path: str,
    target: str,
    drop_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load CSV, drop unused columns, encode categoricals. Returns (X, y, warn_msgs)."""
    warn_msgs: list[str] = []

    df = pd.read_csv(csv_path)

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available: {list(df.columns)}")

    if drop_cols:
        missing_drops = [c for c in drop_cols if c not in df.columns]
        if missing_drops:
            warn_msgs.append(f"Columns to drop not found (skipped): {missing_drops}")
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    y_raw = df[target].copy()
    X = df.drop(columns=[target])

    # track null percentages before imputation
    null_pcts: dict[str, float] = {}
    for col in X.columns:
        pct = X[col].isna().mean() * 100
        if pct > 0:
            null_pcts[col] = pct
            warn_msgs.append(f"'{col}': {pct:.1f}% missing — imputed")

    # encode object/category columns
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # impute numerics with median
    X = X.fillna(X.median(numeric_only=True))

    # encode target if clf
    if y_raw.dtype == object or y_raw.dtype.name == "category":
        y = pd.Series(LabelEncoder().fit_transform(y_raw.astype(str)), name=target)
    else:
        y = y_raw.fillna(y_raw.median())

    # attach null pct metadata
    X.attrs["null_pcts"] = null_pcts

    return X, y, warn_msgs


#  training + importance 

def train_and_rank(
    X: pd.DataFrame,
    y: pd.Series,
    task: TaskType,
    n_estimators: int = 200,
    cv_folds: int = 5,
    perm_repeats: int = 10,
    random_state: int = 42,
) -> tuple[float, str, list[FeatureResult]]:
    """Train forest, compute MDI + permutation importance. Returns (cv_score, metric, results)."""
    null_pcts: dict[str, float] = X.attrs.get("null_pcts", {})

    if task == "clf":
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        metric = "accuracy"
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        metric = "r2"

    # cross-validated score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring=metric)
    cv_score = float(cv_scores.mean())

    # fit on full data for importance
    model.fit(X, y)

    # MDI importances (normalised)
    mdi = model.feature_importances_

    # permutation importances
    perm_result = permutation_importance(
        model, X, y,
        n_repeats=perm_repeats,
        random_state=random_state,
        n_jobs=-1,
        scoring=metric,
    )
    perm_means = perm_result.importances_mean
    perm_stds = perm_result.importances_std

    results: list[FeatureResult] = []
    for i, col in enumerate(X.columns):
        results.append(
            FeatureResult(
                name=col,
                mdi_score=float(mdi[i]),
                perm_score=float(perm_means[i]),
                perm_std=float(perm_stds[i]),
                null_pct=null_pcts.get(col, 0.0),
            )
        )

    # rank by MDI descending
    results.sort(key=lambda r: r.mdi_score, reverse=True)
    for rank, r in enumerate(results, start=1):
        r.rank = rank

    return cv_score, metric, results


#  public entry point 

def run_rank(
    csv_path: str,
    target: str,
    task: TaskType | None = None,
    drop_cols: list[str] | None = None,
    top_n: int | None = None,
    n_estimators: int = 200,
    cv_folds: int = 5,
    perm_repeats: int = 10,
    random_state: int = 42,
) -> RankResult:
    X, y, warn_msgs = load_and_prepare(csv_path, target, drop_cols)

    resolved_task: TaskType = task or detect_task(y)

    cv_score, cv_metric, features = train_and_rank(
        X, y,
        task=resolved_task,
        n_estimators=n_estimators,
        cv_folds=cv_folds,
        perm_repeats=perm_repeats,
        random_state=random_state,
    )

    if top_n:
        features = features[:top_n]

    return RankResult(
        target=target,
        task=resolved_task,
        cv_score=cv_score,
        cv_metric=cv_metric,
        n_samples=len(X),
        n_features=len(X.columns),
        features=features,
        warnings=warn_msgs,
    )
