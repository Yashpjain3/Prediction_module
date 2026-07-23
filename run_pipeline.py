"""
MAIN PIPELINE — run end to end:
  1. Load history (10y live data by default)
  2. Build feature matrix
  3. Train hybrid RF+XGBoost ensemble per asset, walk-forward backtest
     WITH naive-baseline comparison + confidence calibration
  4. Compare 1-day / 3-day / 5-day forward-return horizons honestly
  5. Prune to top features by importance, retrain final models
  6. Persist trained models to disk
  7. SHAP explainability on today's live feature row
  8. Export a structured JSON report + a premium standalone HTML dashboard
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dotenv import load_dotenv
load_dotenv()  # reads key=value pairs from a .env file in the working directory

from data_layer import load_history_live
from features import build_feature_matrix, build_live_features
from model import HybridAssetModel, volatility_regime_weight
from dashboard import build_dashboard_html

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

OUTPUT_DIR = os.environ.get("PIPELINE_OUTPUT_DIR", os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 78)
print("GOLD & SILVER PREDICTION PIPELINE")
print("=" * 78)

# ---------------------------------------------------------------
# 1. DATA
# ---------------------------------------------------------------
FRED_API_KEY = os.environ.get("FRED_API_KEY")
if not FRED_API_KEY:
    raise RuntimeError(
        "FRED_API_KEY not found. Create a .env file in this folder containing:\n"
        "    FRED_API_KEY=your_key_here\n"
        "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
    )

# 10 years instead of 6: tree ensembles with ~40 candidate features want
# more training rows to avoid fitting noise on the weaker features.
print("\n[1/8] Loading LIVE market history (yfinance + FRED + FinBERT)...")
raw = load_history_live(fred_api_key=FRED_API_KEY, n_years=10)
print(f"      {len(raw):,} trading days | {raw.index[0].date()} -> {raw.index[-1].date()}")
print(f"        gold={raw['gold'].iloc[-1]:.2f}  silver={raw['silver'].iloc[-1]:.2f}  "
      f"dxy={raw['dxy'].iloc[-1]:.2f}  dgs10={raw['dgs10'].iloc[-1]:.2f}  "
      f"vix={raw['vix'].iloc[-1]:.2f}  usdinr={raw['usdinr'].iloc[-1]:.2f}")

today_date = raw.index[-1]
current_vix = raw["vix"].iloc[-1]

# ---------------------------------------------------------------
# 2. FEATURES (primary horizon = 1 day)
# ---------------------------------------------------------------
print("\n[2/8] Engineering feature matrix...")
X, targets = build_feature_matrix(raw, horizon=1)
print(f"      {X.shape[0]:,} samples x {X.shape[1]} features")

# ---------------------------------------------------------------
# 3. MULTI-HORIZON COMPARISON — honest check of whether next-day is
#    actually the best horizon to sell, before committing to it.
# ---------------------------------------------------------------
print("\n[3/8] Comparing 1-day / 3-day / 5-day forward-return horizons...")
horizon_comparison = {"gold": [], "silver": []}
for horizon in [1, 3, 5]:
    Xh, targetsh = build_feature_matrix(raw, horizon=horizon)
    for asset in ["gold", "silver"]:
        m = HybridAssetModel(asset)
        bt = m.walk_forward_backtest(Xh, targetsh, n_splits=5)
        horizon_comparison[asset].append({
            "horizon_days": horizon,
            "direction_accuracy": float(bt["direction_accuracy"].mean()),
            "naive_persistence_accuracy": float(bt["naive_persistence_accuracy"].mean()),
            "r2": float(bt["R2_ret"].mean()),
            "naive_r2": float(bt["naive_R2_ret"].mean()),
        })
    print(f"      horizon={horizon}d done")

# ---------------------------------------------------------------
# 4. TRAIN + WALK-FORWARD BACKTEST (primary horizon, full feature set)
# ---------------------------------------------------------------
results = {}
for asset in ["gold", "silver"]:
    print(f"\n[4/8] Training + backtesting {asset.upper()} model (full feature set)...")
    model = HybridAssetModel(asset)
    bt = model.walk_forward_backtest(X, targets, n_splits=6)
    print(bt.round(4).to_string(index=False))
    print(f"      --> model direction accuracy: {bt['direction_accuracy'].mean():.1%}  "
          f"vs naive persistence: {bt['naive_persistence_accuracy'].mean():.1%}")
    print(f"      --> model R2: {bt['R2_ret'].mean():.4f}  vs naive (zero-return) R2: {bt['naive_R2_ret'].mean():.4f}")

    # fit on all data to get feature importances for pruning
    model.fit(X, targets[f"y_{asset}_ret"], targets[f"y_{asset}_dir"])
    results[asset] = {"model": model, "backtest": bt, "calibration": model.calibration_}

# ---------------------------------------------------------------
# 5. FEATURE PRUNING — cut 40 features down to the ~18 that actually
#    carry weight, then retrain + re-backtest on the pruned set.
# ---------------------------------------------------------------
print("\n[5/8] Pruning to top features by importance and retraining...")
pruned_results = {}
for asset in ["gold", "silver"]:
    top_feats, ranked = results[asset]["model"].top_features(n=18)
    X_pruned = X[top_feats]
    m_pruned = HybridAssetModel(asset)
    bt_pruned = m_pruned.walk_forward_backtest(X_pruned, targets, n_splits=6)
    m_pruned.fit(X_pruned, targets[f"y_{asset}_ret"], targets[f"y_{asset}_dir"])
    pruned_results[asset] = {
        "model": m_pruned, "backtest": bt_pruned, "features": top_feats,
        "importance_table": ranked, "calibration": m_pruned.calibration_,
    }
    print(f"      {asset.upper()}: pruned {X.shape[1]} -> {len(top_feats)} features | "
          f"direction accuracy {bt_pruned['direction_accuracy'].mean():.1%} "
          f"(full-feature was {results[asset]['backtest']['direction_accuracy'].mean():.1%})")

# Use whichever of (full-feature, pruned) has the better mean direction
# accuracy as the model actually used for today's live prediction --
# an honest, backtest-driven choice rather than always defaulting to
# the more complex full-feature model.
final_models = {}
for asset in ["gold", "silver"]:
    full_acc = results[asset]["backtest"]["direction_accuracy"].mean()
    pruned_acc = pruned_results[asset]["backtest"]["direction_accuracy"].mean()
    if pruned_acc >= full_acc:
        final_models[asset] = {
            "model": pruned_results[asset]["model"],
            "features": pruned_results[asset]["features"],
            "backtest": pruned_results[asset]["backtest"],
            "calibration": pruned_results[asset]["calibration"],
            "variant": "pruned",
        }
    else:
        final_models[asset] = {
            "model": results[asset]["model"],
            "features": list(X.columns),
            "backtest": results[asset]["backtest"],
            "calibration": results[asset]["calibration"],
            "variant": "full",
        }
    print(f"      {asset.upper()}: using '{final_models[asset]['variant']}' feature set for live prediction")

# ---------------------------------------------------------------
# 6. MODEL PERSISTENCE
# ---------------------------------------------------------------
print("\n[6/8] Saving trained models to disk...")
for asset in ["gold", "silver"]:
    path = os.path.join(MODEL_DIR, f"{asset}_model.joblib")
    final_models[asset]["model"].save(path)
    print(f"      saved {path}")

# ---------------------------------------------------------------
# 7. BUILD TODAY'S LIVE FEATURE ROW FROM REAL DATA
# ---------------------------------------------------------------
print(f"\n[7/8] Building live feature row from today's REAL data ({today_date.date()})...")
X_live_all = build_live_features(raw)
assert X_live_all.index[-1] == today_date, (
    f"Live row misalignment: expected {today_date}, got {X_live_all.index[-1]}")
X_today_full = X_live_all.iloc[[-1]][X.columns]

# ---------------------------------------------------------------
# 8. PREDICT TOMORROW + SHAP + REPORT EXPORT
# ---------------------------------------------------------------
print("\n[8/8] Generating tomorrow's prediction + SHAP explanation + dashboard...")

report_lines = []
report_lines.append(f"PREDICTION FOR: next trading day after {today_date.date()}\n")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

asset_reports = {}

for i, asset in enumerate(["gold", "silver"]):
    model = final_models[asset]["model"]
    feat_cols = final_models[asset]["features"]
    X_today = X_today_full[feat_cols]
    current_price = raw[asset].iloc[-1]

    ret_pred, rf_pred, xgb_pred = model.predict_return(X_today)
    dir_proba = model.predict_direction_proba(X_today)[0]
    vol_mult = volatility_regime_weight(current_vix)

    hist_vol = X[f"{asset}_vol10"].iloc[-250:].mean()
    band = hist_vol * vol_mult

    pred_price = current_price * np.exp(ret_pred[0])
    price_low = current_price * np.exp(ret_pred[0] - 1.28 * band)
    price_high = current_price * np.exp(ret_pred[0] + 1.28 * band)

    direction = "UP" if dir_proba > 0.5 else "DOWN"
    confidence = max(dir_proba, 1 - dir_proba)

    contrib, base_value = model.shap_explain(X[feat_cols].iloc[-500:], X_today)

    bt = final_models[asset]["backtest"]
    beats_naive_dir = bool(bt["direction_accuracy"].mean() > bt["naive_persistence_accuracy"].mean())
    beats_naive_r2 = bool(bt["R2_ret"].mean() > bt["naive_R2_ret"].mean())

    report_lines.append(f"\n{'='*60}\n{asset.upper()} — current: ${current_price:,.2f}")
    report_lines.append(f"  Predicted next-day price : ${pred_price:,.2f}  "
                         f"({(pred_price/current_price - 1)*100:+.2f}%)")
    report_lines.append(f"  ~80% prediction range     : ${price_low:,.2f} - ${price_high:,.2f}")
    report_lines.append(f"  Direction call            : {direction}  (confidence {confidence:.1%})")
    report_lines.append(f"  Beats naive baseline?     : direction={beats_naive_dir}  R2={beats_naive_r2}")

    ax = axes[i]
    top = contrib.head(10).iloc[::-1]
    colors = ["#4C8C6B" if v >= 0 else "#B65C4A" for v in top["shap_contribution"]]
    ax.barh(top["feature"], top["shap_contribution"], color=colors)
    ax.set_title(f"{asset.capitalize()} — SHAP drivers of tomorrow's predicted return")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (log-return space)")

    asset_reports[asset] = {
        "current_price": float(current_price),
        "predicted_price": float(pred_price),
        "price_low": float(price_low),
        "price_high": float(price_high),
        "predicted_change_pct": float((pred_price / current_price - 1) * 100),
        "direction": direction,
        "confidence": float(confidence),
        "rf_component": float(current_price * np.exp(rf_pred[0])),
        "xgb_component": float(current_price * np.exp(xgb_pred[0])),
        "vol_regime_multiplier": float(vol_mult),
        "vol_regime_label": "calm" if vol_mult < 1 else "normal" if vol_mult == 1 else "elevated",
        "shap_base_value": float(base_value),
        "shap_contributions": [
            {"feature": r["feature"], "value": float(r["value"]), "shap": float(r["shap_contribution"])}
            for _, r in contrib.head(8).iterrows()
        ],
        "feature_set_used": final_models[asset]["variant"],
        "n_features_used": len(feat_cols),
        "backtest": {
            "mean_direction_accuracy": float(bt["direction_accuracy"].mean()),
            "mean_naive_persistence_accuracy": float(bt["naive_persistence_accuracy"].mean()),
            "mean_r2": float(bt["R2_ret"].mean()),
            "mean_naive_r2": float(bt["naive_R2_ret"].mean()),
            "mean_rmse": float(bt["RMSE_ret"].mean()),
            "beats_naive_direction": beats_naive_dir,
            "beats_naive_r2": beats_naive_r2,
        },
        "calibration": final_models[asset]["calibration"].to_dict(orient="records"),
        "horizon_comparison": horizon_comparison[asset],
    }

plt.tight_layout()
shap_png_path = os.path.join(OUTPUT_DIR, "shap_explanation.png")
plt.savefig(shap_png_path, dpi=140)
print(f"      Saved SHAP chart -> {shap_png_path}")

full_report = "\n".join(report_lines)
print("\n" + full_report)

with open(os.path.join(OUTPUT_DIR, "prediction_report.txt"), "w") as f:
    f.write(full_report)

# ---------------------------------------------------------------
# STRUCTURED JSON REPORT (source of truth for the HTML dashboard)
# ---------------------------------------------------------------
report_json = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "as_of_date": str(today_date.date()),
    "prediction_for": "next trading day",
    "market_context": {
        "vix": float(current_vix),
        "vix_regime": "calm" if current_vix < 15 else "normal" if current_vix < 20 else "elevated" if current_vix < 30 else "high",
        "dxy": float(raw["dxy"].iloc[-1]),
        "dgs10": float(raw["dgs10"].iloc[-1]),
        "usdinr": float(raw["usdinr"].iloc[-1]),
        "news_sentiment": float(raw["news_sentiment"].iloc[-1]),
        "geopolitical_risk": float(raw["geopolitical_risk"].iloc[-1]),
    },
    "assets": asset_reports,
    "training_window": {
        "start": str(raw.index[0].date()),
        "end": str(raw.index[-1].date()),
        "n_trading_days": int(len(raw)),
        "n_features_available": int(X.shape[1]),
    },
}

json_path = os.path.join(OUTPUT_DIR, "prediction_report.json")
with open(json_path, "w") as f:
    json.dump(report_json, f, indent=2)
print(f"      Saved structured report -> {json_path}")

# ---------------------------------------------------------------
# HTML DASHBOARD
# ---------------------------------------------------------------
dashboard_html = build_dashboard_html(report_json)
dashboard_path = os.path.join(OUTPUT_DIR, "dashboard.html")
with open(dashboard_path, "w", encoding="utf-8") as f:
    f.write(dashboard_html)
print(f"      Saved dashboard -> {dashboard_path}")

# Open it automatically in the default browser, so there's no manual
# folder-navigation step every time the pipeline finishes.
import webbrowser
webbrowser.open("file://" + os.path.abspath(dashboard_path))
print(f"      Opened dashboard in default browser.")

print("\nDone.")