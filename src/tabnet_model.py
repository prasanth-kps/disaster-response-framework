"""
TabNet regression model for resource allocation optimisation.

Integrates with CNN-extracted features to predict priority scores and
resource demand. TabNet's attention mechanism ensures the most influential
features (disaster severity, proximity, demand) receive the highest weight,
directly implementing the prioritisation logic described in the paper.

Author: Penchala Siva Prasanth Kasa
"""

from __future__ import annotations

import numpy as np
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from pytorch_tabnet.tab_model import TabNetRegressor as _TabNetRegressor
    TABNET_AVAILABLE = True
except ImportError:
    TABNET_AVAILABLE = False
    warnings.warn(
        "pytorch-tabnet not found. Falling back to GradientBoostingRegressor. "
        "Install with: pip install pytorch-tabnet",
        RuntimeWarning,
    )

if not TABNET_AVAILABLE:
    from sklearn.ensemble import GradientBoostingRegressor


def build_tabnet(
    input_dim: int,
    n_d: int = 16,
    n_a: int = 16,
    n_steps: int = 5,
    gamma: float = 1.5,
    momentum: float = 0.02,
    mask_type: str = 'entmax',
    device_name: str = 'auto',
) -> '_TabNetRegressor | GradientBoostingRegressor':
    """
    Construct a TabNet regressor.  Falls back to GBR if pytorch-tabnet is absent.
    """
    if TABNET_AVAILABLE:
        return _TabNetRegressor(
            n_d=n_d,
            n_a=n_a,
            n_steps=n_steps,
            gamma=gamma,
            momentum=momentum,
            mask_type=mask_type,
            device_name=device_name,
            verbose=0,
        )
    return GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42)


def train_tabnet(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    max_epochs: int = 100,
    patience:   int = 15,
    batch_size: int = 256,
):
    """
    Fit the model on (X_train, y_train) with early stopping against the validation set.
    Returns the fitted model.
    """
    if TABNET_AVAILABLE:
        model.fit(
            X_train, y_train.reshape(-1, 1),
            eval_set=[(X_val, y_val.reshape(-1, 1))],
            eval_name=['val'],
            eval_metric=['mae'],
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=min(128, batch_size),
        )
    else:
        model.fit(X_train, y_train)
    return model


def predict_tabnet(model, X: np.ndarray) -> np.ndarray:
    """Return flat predictions array."""
    if TABNET_AVAILABLE:
        return model.predict(X).flatten()
    return model.predict(X)


def evaluate_tabnet(
    model,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
) -> dict:
    """Compute MAE, RMSE, and mean absolute percentage error."""
    preds = predict_tabnet(model, X_test)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
    # MAPE guard against division by zero
    mask  = y_test != 0
    mape  = float(np.mean(np.abs((y_test[mask] - preds[mask]) / y_test[mask])) * 100)
    return {
        'mae':         round(mae,  4),
        'rmse':        round(rmse, 4),
        'mape':        round(mape, 2),
        'predictions': preds,
        'actuals':     y_test,
    }


def get_feature_importance(model, feature_names: list[str]) -> dict:
    """
    Return a dict mapping feature name → importance score.
    For TabNet this is the mean attention weight across all steps and samples;
    for the GBR fallback it is the sklearn feature importance.
    """
    if TABNET_AVAILABLE:
        importances = model.feature_importances_
    else:
        importances = model.feature_importances_

    return dict(zip(feature_names, importances.tolist()))


def compute_resource_demand(
    priority_scores: np.ndarray,
    request_types:   np.ndarray,
    affected:        np.ndarray,
) -> dict:
    """
    Map TabNet priority-score predictions to resource demand estimates.
    Implements the demand-prediction module (Section 3.3, Eq. 12).
    """
    resource_map = {
        'medical':        'Medical Kits',
        'rescue':         'Rescue Personnel',
        'food':           'Food Packets',
        'water':          'Water Supply',
        'shelter':        'Shelter Materials',
        'infrastructure': 'Emergency Vehicles',
    }

    demand: dict[str, float] = {v: 0.0 for v in resource_map.values()}

    for score, req_type, n_aff in zip(priority_scores, request_types, affected):
        resource = resource_map.get(str(req_type).lower(), 'Emergency Vehicles')
        multiplier = 1 + score / 10.0
        demand[resource] += n_aff * multiplier

    return {k: int(round(v)) for k, v in demand.items()}
