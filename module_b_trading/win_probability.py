"""
Win probability model: logistic regression for P(hit | margin, features).
The core idea is to estimate the probability of winning a
Request for Quote (RFQ) as a function of the quoted spread and observable
trade / client / market features:

    P(hit) = sigmoid(X @ beta)

The model is trained on historical (synthetic) RFQ data using a **temporal**
train/test split to avoid look-ahead bias -- the first 70% of observations
(sorted by timestamp) form the training set and the last 30% form the test
set.

Features
--------
- spread_bps        : our bid/ask margin (the control variable)
- log_notional      : log of deal size in currency units
- tenor             : swap maturity in years
- client_segment_*  : one-hot encoded client segment dummies
- hour_of_day       : hour the RFQ arrived (trading session proxy)
- curve_slope       : 10Y - 2Y zero rate (market regime proxy)

Evaluation metrics reported after training:
- AUC (area under ROC)
- Accuracy
- Brier score (calibration quality)
- Decile calibration table (predicted vs. actual hit rates)
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Path setup for cross-module imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module_a_curves.curve_bootstrapper import DiscountCurve

logger = logging.getLogger(__name__)

# Numerical features that require standardisation
_NUMERICAL_FEATURES: List[str] = [
    "spread_bps",
    "log_notional",
    "tenor",
    "hour_of_day",
    "curve_slope",
]


class WinProbabilityModel:
    """Logistic regression model for P(hit | margin, features).

    This is the core prediction engine consumed by :class:`QuoteOptimizer`.
    It wraps a scikit-learn ``LogisticRegression`` together with a
    ``StandardScaler`` and the feature-engineering logic needed to
    transform raw RFQ DataFrames into model-ready matrices.

    Attributes
    ----------
    model : LogisticRegression or None
        The fitted classifier (``None`` before :meth:`train` is called).
    scaler : StandardScaler or None
        The fitted scaler (``None`` before :meth:`train` is called).
    feature_columns : list of str or None
        Ordered column names of the design matrix produced by
        :meth:`prepare_features`.

    Examples
    --------
    >>> wpm = WinProbabilityModel()
    >>> metrics = wpm.train(rfqs)
    >>> print(f"Test AUC: {metrics['test_auc']:.3f}")
    >>> probs = wpm.predict_hit_probability(new_features, spread_bps=2.5)
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        """Initialise the model with no fitted state."""
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_columns: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def prepare_features(self, rfqs: pd.DataFrame) -> pd.DataFrame:
        """Extract and engineer features from raw RFQ data.

        The input DataFrame is expected to contain at a minimum the
        following columns (as produced by :class:`RFQGenerator`):

        - ``spread_bps`` or ``quoted_spread``
        - ``notional`` or ``size``
        - ``tenor`` or ``instrument``
        - ``client_segment``
        - ``timestamp``
        - ``curve_slope`` (optional -- set to 0 if missing)

        Parameters
        ----------
        rfqs : pd.DataFrame
            Raw RFQ DataFrame, one row per quote.

        Returns
        -------
        pd.DataFrame
            Feature matrix ready for model consumption.  Columns include
            the numerical features listed in ``_NUMERICAL_FEATURES`` plus
            one-hot encoded client segment dummies.
        """
        features = pd.DataFrame(index=rfqs.index)

        # --- spread (basis points) ------------------------------------
        if "spread_bps" in rfqs.columns:
            features["spread_bps"] = rfqs["spread_bps"].astype(float)
        elif "quoted_spread" in rfqs.columns:
            features["spread_bps"] = rfqs["quoted_spread"].astype(float)
        else:
            raise KeyError(
                "RFQ DataFrame must contain 'spread_bps' or 'quoted_spread'"
            )

        # --- log notional ---------------------------------------------
        if "notional" in rfqs.columns:
            features["log_notional"] = np.log(
                rfqs["notional"].astype(float).clip(lower=1.0)
            )
        elif "size" in rfqs.columns:
            features["log_notional"] = np.log(
                rfqs["size"].astype(float).clip(lower=1.0)
            )
        else:
            raise KeyError(
                "RFQ DataFrame must contain 'notional' or 'size'"
            )

        # --- tenor ----------------------------------------------------
        if "tenor" in rfqs.columns:
            features["tenor"] = rfqs["tenor"].astype(float)
        elif "instrument" in rfqs.columns:
            # instrument may be an integer tenor (e.g. 5 for 5Y swap)
            features["tenor"] = pd.to_numeric(
                rfqs["instrument"], errors="coerce"
            ).fillna(5.0)
        else:
            features["tenor"] = 5.0
            logger.warning(
                "No 'tenor' or 'instrument' column found; defaulting to 5Y"
            )

        # --- hour of day ----------------------------------------------
        if "timestamp" in rfqs.columns:
            ts = pd.to_datetime(rfqs["timestamp"])
            features["hour_of_day"] = ts.dt.hour + ts.dt.minute / 60.0
        elif "hour_of_day" in rfqs.columns:
            features["hour_of_day"] = rfqs["hour_of_day"].astype(float)
        else:
            features["hour_of_day"] = 12.0
            logger.warning(
                "No 'timestamp' or 'hour_of_day' column; defaulting to noon"
            )

        # --- curve slope (10Y - 2Y) -----------------------------------
        if "curve_slope" in rfqs.columns:
            features["curve_slope"] = rfqs["curve_slope"].astype(float)
        else:
            features["curve_slope"] = 0.0

        # --- client segment one-hot -----------------------------------
        if "client_segment" in rfqs.columns:
            dummies = pd.get_dummies(
                rfqs["client_segment"], prefix="seg", dtype=float
            )
            features = pd.concat([features, dummies], axis=1)
        else:
            logger.warning(
                "No 'client_segment' column; skipping one-hot encoding"
            )

        # Fill any remaining NaNs with 0
        features = features.fillna(0.0)

        return features

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, rfqs: pd.DataFrame) -> Dict[str, float]:
        """Train the logistic regression model on historical RFQ data.

        Training uses a **temporal** (chronological) split: the first 70%
        of rows (sorted by ``timestamp``) form the training set and the
        remaining 30% form the test set.  This avoids look-ahead bias
        that a random split would introduce.

        The scaler is fit on the training features **only**; the test set
        is scaled with the training-set statistics.

        Parameters
        ----------
        rfqs : pd.DataFrame
            Historical RFQ data.  Must contain a ``was_hit`` column
            (boolean / 0-1 target) and all columns expected by
            :meth:`prepare_features`.

        Returns
        -------
        dict
            Evaluation metrics with keys:
            ``train_auc``, ``test_auc``, ``accuracy``, ``brier_score``.

        Raises
        ------
        KeyError
            If the ``was_hit`` target column is missing.
        ValueError
            If fewer than 10 RFQs are provided.
        """
        if "was_hit" not in rfqs.columns:
            raise KeyError("RFQ DataFrame must contain a 'was_hit' column")
        if len(rfqs) < 10:
            raise ValueError(
                f"Need at least 10 RFQs to train; got {len(rfqs)}"
            )

        # 1. Sort by timestamp for temporal split -----------------------
        if "timestamp" in rfqs.columns:
            rfqs_sorted = rfqs.sort_values("timestamp").reset_index(drop=True)
        else:
            rfqs_sorted = rfqs.reset_index(drop=True)
            logger.warning(
                "No 'timestamp' column; using row order for temporal split"
            )

        split_idx = int(len(rfqs_sorted) * 0.70)
        train_df = rfqs_sorted.iloc[:split_idx].copy()
        test_df = rfqs_sorted.iloc[split_idx:].copy()

        logger.info(
            "Temporal split: %d train / %d test (%.0f%% / %.0f%%)",
            len(train_df),
            len(test_df),
            100 * len(train_df) / len(rfqs_sorted),
            100 * len(test_df) / len(rfqs_sorted),
        )

        # 2. Prepare features -------------------------------------------
        X_train = self.prepare_features(train_df)
        X_test = self.prepare_features(test_df)

        y_train = train_df["was_hit"].astype(int).values
        y_test = test_df["was_hit"].astype(int).values

        # Align columns (test may lack some dummy categories)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

        # 3. Scale numerical features (fit on train only) ---------------
        self.feature_columns = list(X_train.columns)
        self.scaler = StandardScaler()

        num_cols = [c for c in _NUMERICAL_FEATURES if c in X_train.columns]
        self.scaler.fit(X_train[num_cols])

        X_train_scaled = X_train.copy()
        X_train_scaled[num_cols] = self.scaler.transform(X_train[num_cols])

        X_test_scaled = X_test.copy()
        X_test_scaled[num_cols] = self.scaler.transform(X_test[num_cols])

        # 4. Fit logistic regression ------------------------------------
        self.model = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=42,
        )
        self.model.fit(X_train_scaled.values, y_train)

        # 5. Evaluate on both sets --------------------------------------
        train_proba = self.model.predict_proba(X_train_scaled.values)[:, 1]
        test_proba = self.model.predict_proba(X_test_scaled.values)[:, 1]
        test_pred = self.model.predict(X_test_scaled.values)

        metrics: Dict[str, float] = {
            "train_auc": float(roc_auc_score(y_train, train_proba)),
            "test_auc": float(roc_auc_score(y_test, test_proba)),
            "accuracy": float(accuracy_score(y_test, test_pred)),
            "brier_score": float(brier_score_loss(y_test, test_proba)),
        }

        logger.info(
            "Training complete | train_auc=%.4f | test_auc=%.4f | "
            "accuracy=%.4f | brier=%.4f",
            metrics["train_auc"],
            metrics["test_auc"],
            metrics["accuracy"],
            metrics["brier_score"],
        )

        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_hit_probability(
        self,
        features: pd.DataFrame,
        spread_bps: float,
    ) -> np.ndarray:
        """Predict P(hit) for one or more RFQs at a given spread.

        The ``spread_bps`` column in the provided feature matrix is
        **replaced** with the supplied value so that the optimizer can
        evaluate the hit curve across many candidate spreads.

        Parameters
        ----------
        features : pd.DataFrame
            Feature matrix as returned by :meth:`prepare_features`.
            May contain one or more rows.
        spread_bps : float
            The bid/ask margin (in basis points) to evaluate.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_rows,)`` with P(hit) in [0, 1].

        Raises
        ------
        RuntimeError
            If the model has not been trained.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError(
                "Model has not been trained. Call train() first."
            )

        # Work on a copy to avoid mutating the caller's data
        X = features.reindex(columns=self.feature_columns, fill_value=0.0).copy()
        X["spread_bps"] = spread_bps

        # Scale numerical features using training-set statistics
        num_cols = [c for c in _NUMERICAL_FEATURES if c in X.columns]
        X[num_cols] = self.scaler.transform(X[num_cols])

        return self.model.predict_proba(X.values)[:, 1]

    def hit_probability_curve(
        self,
        features: pd.Series,
        spread_range: np.ndarray,
    ) -> np.ndarray:
        """Compute P(hit) as a function of spread for a single RFQ.

        This is the "win curve" used for visualisation and by the quote
        optimizer to perform the grid search over candidate spreads.

        Parameters
        ----------
        features : pd.Series
            A single row of features (e.g. ``feature_df.iloc[0]``).
        spread_range : np.ndarray
            Array of spread values (in bps) at which to evaluate P(hit).

        Returns
        -------
        np.ndarray
            Array of P(hit) values, same length as ``spread_range``.

        Raises
        ------
        RuntimeError
            If the model has not been trained.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError(
                "Model has not been trained. Call train() first."
            )

        # Broadcast the single row into a DataFrame with one row per spread
        single_df = pd.DataFrame(
            [features.values] * len(spread_range),
            columns=features.index,
        )
        single_df = single_df.reindex(
            columns=self.feature_columns, fill_value=0.0
        )

        # Overwrite spread_bps column with the evaluation range
        single_df["spread_bps"] = spread_range

        # Scale numerical features
        num_cols = [c for c in _NUMERICAL_FEATURES if c in single_df.columns]
        single_df[num_cols] = self.scaler.transform(single_df[num_cols])

        return self.model.predict_proba(single_df.values)[:, 1]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        rfqs: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Evaluate the fitted model and return diagnostic metrics.

        If *rfqs* is provided the model is scored on that dataset;
        otherwise it is scored on internal training data (which requires
        the caller to have stored the data externally -- typically you
        pass the full dataset or a held-out test set).

        Parameters
        ----------
        rfqs : pd.DataFrame, optional
            RFQ data with ``was_hit`` target.  If ``None``, the method
            returns cached training metrics (if available) or raises.

        Returns
        -------
        dict
            Keys:
            - ``auc`` : float -- area under the ROC curve.
            - ``accuracy`` : float -- classification accuracy at p=0.5.
            - ``brier_score`` : float -- mean squared error of predicted
              probabilities vs. actual outcomes.
            - ``calibration`` : list of dict -- per-decile calibration
              table with ``bin``, ``predicted_mean``, ``actual_mean``,
              ``count`` entries.

        Raises
        ------
        RuntimeError
            If the model has not been trained.
        ValueError
            If *rfqs* is provided but lacks a ``was_hit`` column.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError(
                "Model has not been trained. Call train() first."
            )

        if rfqs is None:
            raise ValueError(
                "An RFQ DataFrame with 'was_hit' must be provided "
                "for evaluation."
            )

        if "was_hit" not in rfqs.columns:
            raise ValueError(
                "Evaluation DataFrame must contain a 'was_hit' column"
            )

        X = self.prepare_features(rfqs)
        X = X.reindex(columns=self.feature_columns, fill_value=0.0)

        num_cols = [c for c in _NUMERICAL_FEATURES if c in X.columns]
        X[num_cols] = self.scaler.transform(X[num_cols])

        y_true = rfqs["was_hit"].astype(int).values
        y_proba = self.model.predict_proba(X.values)[:, 1]
        y_pred = self.model.predict(X.values)

        # --- Decile calibration table ---------------------------------
        calibration: List[Dict] = []
        try:
            bin_edges = np.linspace(0.0, 1.0, 11)
            bin_indices = np.digitize(y_proba, bin_edges) - 1
            bin_indices = np.clip(bin_indices, 0, 9)

            for b in range(10):
                mask = bin_indices == b
                count = int(mask.sum())
                if count > 0:
                    calibration.append({
                        "bin": f"{bin_edges[b]:.1f}-{bin_edges[b+1]:.1f}",
                        "predicted_mean": float(y_proba[mask].mean()),
                        "actual_mean": float(y_true[mask].mean()),
                        "count": count,
                    })
                else:
                    calibration.append({
                        "bin": f"{bin_edges[b]:.1f}-{bin_edges[b+1]:.1f}",
                        "predicted_mean": float("nan"),
                        "actual_mean": float("nan"),
                        "count": 0,
                    })
        except Exception as exc:
            logger.warning("Calibration table computation failed: %s", exc)
            calibration = []

        result = {
            "auc": float(roc_auc_score(y_true, y_proba)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "brier_score": float(brier_score_loss(y_true, y_proba)),
            "calibration": calibration,
        }

        logger.info(
            "Evaluation | AUC=%.4f | accuracy=%.4f | brier=%.4f | "
            "calibration_bins=%d",
            result["auc"],
            result["accuracy"],
            result["brier_score"],
            len(calibration),
        )

        return result

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "trained" if self.model is not None else "untrained"
        n_features = (
            len(self.feature_columns) if self.feature_columns else 0
        )
        return (
            f"WinProbabilityModel(status={status}, "
            f"n_features={n_features})"
        )
