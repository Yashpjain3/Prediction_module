"""
MODEL LAYER — Hybrid ensemble (Random Forest + XGBoost) per asset,
predicting BOTH next-day log return (regression, -> price target) and
next-day direction (classification, -> up/down + confidence).

A meta-learner blends the two base models' outputs, weighted by recent
realized volatility regime (VIX), mirroring the report's meta-learning
design: calmer regimes lean on the tree ensemble mean, turbulent regimes
widen the uncertainty band.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
import xgboost as xgb
import shap


class HybridAssetModel:
    def __init__(self, asset_name, random_state=42):
        self.asset_name = asset_name
        self.rf_reg = RandomForestRegressor(
            n_estimators=400, max_depth=7, min_samples_leaf=15,
            random_state=random_state, n_jobs=-1)
        self.xgb_reg = xgb.XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=random_state,
            n_jobs=-1)
        self.rf_clf = RandomForestClassifier(
            n_estimators=400, max_depth=7, min_samples_leaf=15,
            random_state=random_state, n_jobs=-1)
        self.feature_names_ = None
        self.metrics_ = {}

    def fit(self, X, y_ret, y_dir):
        self.feature_names_ = list(X.columns)
        self.rf_reg.fit(X, y_ret)
        self.xgb_reg.fit(X, y_ret)
        self.rf_clf.fit(X, y_dir)
        return self

    def predict_return(self, X):
        rf_pred = self.rf_reg.predict(X)
        xgb_pred = self.xgb_reg.predict(X)
        return 0.5 * rf_pred + 0.5 * xgb_pred, rf_pred, xgb_pred

    def predict_direction_proba(self, X):
        return self.rf_clf.predict_proba(X)[:, 1]  # P(up)

    def walk_forward_backtest(self, X, targets, n_splits=6):
        """
        Time-series cross-validation (no shuffling, expanding window).
        Every fold also scores two NAIVE baselines alongside the model,
        because "53% direction accuracy" and "-0.07 R2" are meaningless
        numbers on their own -- a vendor's own analyst will ask "better
        than what?" These give an honest, standard answer:
          - naive_r2 / naive_mae: always predicting zero return (i.e. "no
            change") -- the standard benchmark for near-random-walk assets.
          - naive_dir_accuracy: predicting tomorrow repeats today's
            direction (persistence baseline).
        If the model doesn't beat these, that's the honest headline
        number to report, not direction_accuracy in isolation.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        y_ret = targets[f"y_{self.asset_name}_ret"]
        y_dir = targets[f"y_{self.asset_name}_dir"]

        fold_metrics = []
        calibration_rows = []
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            yret_tr, yret_te = y_ret.iloc[train_idx], y_ret.iloc[test_idx]
            ydir_tr, ydir_te = y_dir.iloc[train_idx], y_dir.iloc[test_idx]

            m = HybridAssetModel(self.asset_name)
            m.fit(X_tr, yret_tr, ydir_tr)
            blend, _, _ = m.predict_return(X_te)
            dir_proba = m.predict_direction_proba(X_te)
            dir_pred = (dir_proba > 0.5).astype(int)

            # naive baselines, scored on the exact same test fold
            naive_zero_pred = np.zeros(len(yret_te))
            # persistence baseline: predict today repeats the previous
            # period's realized direction. Derived from y_dir itself
            # (shifted by one row) rather than reading an "*_ret1" feature
            # column directly -- feature pruning can legitimately drop
            # that column from X, and the baseline shouldn't depend on
            # which features survived pruning.
            prev_dir_full = y_dir.shift(1).fillna(0).astype(int)
            prev_dir = prev_dir_full.iloc[test_idx].values

            fold_metrics.append({
                "fold": fold,
                "n_test": len(test_idx),
                "MAE_ret": mean_absolute_error(yret_te, blend),
                "RMSE_ret": np.sqrt(mean_squared_error(yret_te, blend)),
                "R2_ret": r2_score(yret_te, blend),
                "direction_accuracy": accuracy_score(ydir_te, dir_pred),
                "naive_MAE_ret": mean_absolute_error(yret_te, naive_zero_pred),
                "naive_R2_ret": r2_score(yret_te, naive_zero_pred),
                "naive_persistence_accuracy": accuracy_score(ydir_te, prev_dir),
            })

            # confidence calibration: bucket predictions by how far P(up)
            # is from 0.5, and check whether "higher confidence" days
            # actually WERE more accurate. This tells you whether the
            # model's confidence score is trustworthy or just noise.
            confidence = np.abs(dir_proba - 0.5) * 2  # 0 = coin flip, 1 = maximally confident
            correct = (dir_pred == ydir_te.values).astype(int)
            for c, r in zip(confidence, correct):
                calibration_rows.append({"confidence": c, "correct": r})

        self.metrics_ = pd.DataFrame(fold_metrics)

        cal_df = pd.DataFrame(calibration_rows)
        cal_df["bucket"] = pd.cut(cal_df["confidence"], bins=[0, 0.1, 0.2, 0.3, 1.0],
                                   labels=["0-10%", "10-20%", "20-30%", "30%+"])
        self.calibration_ = cal_df.groupby("bucket", observed=True).agg(
            n=("correct", "size"), accuracy=("correct", "mean")).reset_index()

        return self.metrics_

    def top_features(self, n=20):
        """
        Ranks features by combined RF + XGBoost importance (averaged, each
        normalized to sum to 1 first so one model's scale doesn't dominate).
        Used for pruning: 40 features on ~1,000-1,500 training samples gives
        tree models a lot of room to fit noise on the weak features. Cutting
        to the ~15-20 that actually carry weight, then retraining, is a
        standard way to reduce overfitting risk without touching the model
        architecture itself.
        """
        rf_imp = self.rf_reg.feature_importances_
        xgb_imp = self.xgb_reg.feature_importances_
        rf_imp = rf_imp / rf_imp.sum()
        xgb_imp = xgb_imp / xgb_imp.sum()
        combined = 0.5 * rf_imp + 0.5 * xgb_imp
        ranked = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": combined,
        }).sort_values("importance", ascending=False)
        return ranked.head(n)["feature"].tolist(), ranked

    def save(self, path):
        """Persist a fitted model to disk (joblib) for reuse without retraining."""
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)

    def shap_explain(self, X_background, X_query):
        """
        TreeSHAP on BOTH base regressors, blended 0.5/0.5 -- matching
        predict_return()'s actual blend. Explaining only the XGBoost half
        (the original bug) would show the customer a "why" that doesn't
        add up to the number they're actually shown, since the real
        prediction also includes the RandomForest component.

        Returns a per-feature contribution table for the query row(s),
        sorted by absolute impact, plus the blended base value.
        """
        xgb_explainer = shap.TreeExplainer(self.xgb_reg)
        xgb_shap_values = xgb_explainer.shap_values(X_query)
        xgb_base = xgb_explainer.expected_value

        rf_explainer = shap.TreeExplainer(self.rf_reg)
        rf_shap_values = rf_explainer.shap_values(X_query)
        rf_base = rf_explainer.expected_value
        if isinstance(rf_base, (list, np.ndarray)):
            rf_base = rf_base[0]

        blended_shap = 0.5 * rf_shap_values[0] + 0.5 * xgb_shap_values[0]
        base_value = 0.5 * rf_base + 0.5 * xgb_base

        contrib = pd.DataFrame({
            "feature": X_query.columns,
            "value": X_query.iloc[0].values,
            "shap_contribution": blended_shap,
        }).sort_values("shap_contribution", key=np.abs, ascending=False)
        return contrib, base_value


def volatility_regime_weight(vix_level):
    """
    Meta-learner regime weighting, per the report's design: calm VIX ->
    trust the tree-ensemble point estimate more tightly; elevated VIX ->
    widen the uncertainty band around the prediction.
    Returns a std-dev multiplier for the prediction interval.
    """
    if vix_level < 15:
        return 0.8
    elif vix_level < 20:
        return 1.0
    elif vix_level < 30:
        return 1.5
    else:
        return 2.2