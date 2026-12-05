"""L3: unsupervised multivariate anomaly detection.

Ensemble of Isolation Forest (PyOD), HBOS (PyOD), ECOD (PyOD) and a small
autoencoder (scikit-learn MLP trained to reconstruct its input). Scores are turned
into percentiles; the ensemble is the mean of the two highest detector percentiles,
which damps noise from any single model. SHAP values for the Isolation Forest are
computed for explanations.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..features.build import MODEL_FEATURES

ML_TOP_SHARE = 0.08   # only the most anomalous ~8% get a non-zero ML score


@dataclass
class UnsupervisedResult:
    score: pd.Series                     # shaped score in [0, 1]
    detector_pct: pd.DataFrame           # percentile per detector
    shap_top: dict[str, list[dict]]      # top contributing features per account
    iforest: IForest
    scaler: StandardScaler


def _matrix(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(df[MODEL_FEATURES].astype(float).clip(lower=0).to_numpy())


def _autoencoder_scores(X: np.ndarray, seed: int) -> np.ndarray:
    ae = MLPRegressor(hidden_layer_sizes=(16, 4, 16), activation="tanh", max_iter=600, random_state=seed,
                      alpha=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ae.fit(X, X)
    return ((ae.predict(X) - X) ** 2).mean(axis=1)


def run_unsupervised(df: pd.DataFrame, seed: int = 7, explain_top: int = 80) -> UnsupervisedResult:
    scaler = StandardScaler()
    X = scaler.fit_transform(_matrix(df))
    iforest = IForest(n_estimators=300, contamination=0.08, random_state=seed)
    iforest.fit(X)
    raw = {
        "iforest": iforest.decision_scores_,
        "hbos": HBOS(n_bins=12).fit(X).decision_scores_,
        "ecod": ECOD().fit(X).decision_scores_,
        "autoencoder": _autoencoder_scores(X, seed),
    }
    pct = pd.DataFrame({k: pd.Series(v).rank(pct=True).to_numpy() for k, v in raw.items()}, index=df.index)
    top2 = np.sort(pct.to_numpy(), axis=1)[:, -2:].mean(axis=1)
    shaped = np.clip((top2 - (1 - ML_TOP_SHARE)) / ML_TOP_SHARE, 0, 1)
    score = pd.Series(shaped, index=df.index)

    shap_top: dict[str, list[dict]] = {}
    try:
        import shap
        idx = np.argsort(-top2)[:explain_top]
        explainer = shap.TreeExplainer(iforest.detector_)
        values = explainer.shap_values(X[idx])
        for row_i, vals in zip(idx, values):
            # IsolationForest: lower path length = more anomalous, so negative SHAP pushes towards anomaly
            order = np.argsort(vals)[:5]
            shap_top[df.iloc[row_i]["account_id"]] = [
                {"feature": MODEL_FEATURES[j], "shap": round(float(-vals[j]), 4),
                 "value": float(df.iloc[row_i][MODEL_FEATURES[j]])}
                for j in order if vals[j] < 0]
    except Exception as exc:  # SHAP is an explanation aid; detection must not depend on it
        warnings.warn(f"SHAP explanation skipped: {exc}")
    return UnsupervisedResult(score=score, detector_pct=pct, shap_top=shap_top, iforest=iforest, scaler=scaler)
