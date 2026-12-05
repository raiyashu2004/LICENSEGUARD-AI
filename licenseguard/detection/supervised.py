"""L5: supervised model trained on analyst dispositions (phase 2).

Activated once enough alerts have been reviewed. Labels: ``confirmed`` = 1,
``benign_explained`` / ``false_positive`` = 0. A LightGBM classifier is trained on the
account features plus the L1-L4 component scores and calibrated so that its output
reads as a probability. Predictions for labelled accounts come from cross-validation,
so a reviewed account's own label is not simply echoed back.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.build import MODEL_FEATURES

COMPONENT_COLS = ["s_rule_hard", "s_rule_soft", "s_graph", "s_ml", "s_baseline", "benign_context"]


@dataclass
class SupervisedResult:
    proba: pd.Series
    n_labels: int
    n_positive: int
    shap_top: dict[str, list[dict]]
    feature_importance: dict[str, float]


def labels_from_dispositions(dispositions: pd.DataFrame) -> pd.Series:
    if dispositions is None or dispositions.empty:
        return pd.Series(dtype=float)
    d = dispositions.sort_values("created_at").groupby("account_id").tail(1)
    return d.set_index("account_id")["label"].map(
        {"confirmed": 1.0, "benign_explained": 0.0, "false_positive": 0.0}).dropna()


def train_supervised(df: pd.DataFrame, labels: pd.Series, min_labels: int, seed: int = 3) -> SupervisedResult | None:
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cols = MODEL_FEATURES + COMPONENT_COLS
    labelled = df[df["account_id"].isin(labels.index)]
    if len(labelled) < min_labels:
        return None
    y = labels.loc[labelled["account_id"]].to_numpy().astype(int)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos < 5 or neg < 5:
        return None
    X_l = labelled[cols].astype(float).to_numpy()
    X_all = df[cols].astype(float).to_numpy()
    base = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                              subsample=0.9, colsample_bytree=0.9, random_state=seed, verbose=-1)
    method = "isotonic" if min(pos, neg) >= 15 else "sigmoid"
    folds = min(3, pos, neg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CalibratedClassifierCV(base, method=method, cv=folds)
        model.fit(X_l, y)
        proba = model.predict_proba(X_all)[:, 1]
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        oof = cross_val_predict(CalibratedClassifierCV(base, method=method, cv=folds), X_l, y, cv=cv,
                                method="predict_proba")[:, 1]
    proba = pd.Series(proba, index=df.index)
    proba.loc[labelled.index] = oof

    shap_top: dict[str, list[dict]] = {}
    importance: dict[str, float] = {}
    try:
        import shap
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = base.fit(X_l, y)
            importance = {c: float(v) for c, v in zip(cols, full.feature_importances_)}
            vals = shap.TreeExplainer(full).shap_values(X_all)
            vals = vals[1] if isinstance(vals, list) else vals
        top_idx = np.argsort(-proba.to_numpy())[:120]
        for i in top_idx:
            order = np.argsort(-vals[i])[:5]
            shap_top[df.iloc[i]["account_id"]] = [
                {"feature": cols[j], "shap": round(float(vals[i][j]), 4), "value": float(X_all[i][j])}
                for j in order if vals[i][j] > 0]
    except Exception as exc:
        warnings.warn(f"SHAP for supervised model skipped: {exc}")
    return SupervisedResult(proba=proba, n_labels=len(y), n_positive=pos, shap_top=shap_top,
                            feature_importance=importance)
