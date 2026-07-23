"""
DASHBOARD — renders the pipeline's structured JSON report into a premium,
self-contained HTML file. Server-side rendered (Python builds the final
markup directly, values baked in) rather than client-side JS + fetch, so
the file works offline and reliably when double-clicked from a folder --
no local web server, no CORS issues with file:// URLs.
"""

GOLD = "#C9A227"
GOLD_LIGHT = "#E8C766"
OXBLOOD = "#7A2E2E"
BG = "#0E0E10"
SURFACE = "#17161A"
SURFACE_2 = "#1E1D22"
TEXT = "#F2EFE9"
TEXT_MUTED = "#9A9690"
UP = "#4C8C6B"
DOWN = "#B65C4A"
BORDER = "#2A282E"


def _fmt_pct(x, signed=True):
    sign = "+" if (signed and x >= 0) else ""
    return f"{sign}{x:.2f}%"


def _asset_card(asset_name, a):
    direction = a["direction"]
    dir_color = UP if direction == "UP" else DOWN
    dir_arrow = "&#9650;" if direction == "UP" else "&#9660;"

    price_range = a["price_high"] - a["price_low"]
    current_pos = (a["current_price"] - a["price_low"]) / price_range if price_range else 0.5
    pred_pos = (a["predicted_price"] - a["price_low"]) / price_range if price_range else 0.5
    current_pos = min(max(current_pos, 0.02), 0.98) * 100
    pred_pos = min(max(pred_pos, 0.02), 0.98) * 100

    beats_dir = a["backtest"]["beats_naive_direction"]
    beats_r2 = a["backtest"]["beats_naive_r2"]
    edge_badge = (
        f'<span class="edge-badge edge-yes">Beats baseline</span>'
        if (beats_dir and beats_r2) else
        f'<span class="edge-badge edge-no">No edge vs. baseline</span>'
    )

    shap_rows = ""
    max_abs = max([abs(s["shap"]) for s in a["shap_contributions"]] + [1e-9])
    for s in a["shap_contributions"]:
        # Each bar only has HALF the track to grow into (left of center for
        # negative, right of center for positive) -- scaling to 0-100% of
        # the full track width (the original bug) let the biggest bars
        # overflow straight through the track's edge and under the label
        # text next to them. Scaling to 0-50% keeps every bar inside its
        # own half.
        pct = abs(s["shap"]) / max_abs * 50
        color = UP if s["shap"] >= 0 else DOWN
        side = "right" if s["shap"] >= 0 else "left"
        sign = "+" if s["shap"] >= 0 else "\u2212"
        shap_rows += f"""
        <div class="shap-row">
          <div class="shap-label">{s['feature']}</div>
          <div class="shap-track">
            <div class="shap-bar shap-{side}" style="width:{pct:.1f}%; background:{color};"></div>
          </div>
          <div class="shap-value" style="color:{color};">{sign}{abs(s['shap']):.5f}</div>
        </div>"""

    return f"""
    <div class="asset-card">
      <div class="asset-head">
        <div class="asset-name">{asset_name}</div>
        <div class="asset-current">${a['current_price']:,.2f}<span class="unit">/oz</span></div>
      </div>

      <div class="pred-row">
        <div class="pred-block">
          <div class="pred-label">Predicted next session</div>
          <div class="pred-price">${a['predicted_price']:,.2f}</div>
          <div class="pred-change" style="color:{dir_color};">{dir_arrow} {_fmt_pct(a['predicted_change_pct'])}</div>
        </div>
        <div class="pred-block confidence-block">
          <div class="pred-label">Confidence</div>
          <div class="confidence-value">{a['confidence']*100:.0f}%</div>
          <div class="vol-tag">{a['vol_regime_label']} vol \u00b7 {a['vol_regime_multiplier']}x band</div>
        </div>
      </div>

      <div class="gauge-wrap">
        <div class="gauge-label-row">
          <span>${a['price_low']:,.0f}</span>
          <span class="gauge-title">Expected range (\u224880%)</span>
          <span>${a['price_high']:,.0f}</span>
        </div>
        <div class="gauge">
          <div class="gauge-fill"></div>
          <div class="gauge-marker gauge-current" style="left:{current_pos:.1f}%;" title="Current price"></div>
          <div class="gauge-marker gauge-predicted" style="left:{pred_pos:.1f}%; background:{dir_color};" title="Predicted price"></div>
        </div>
        <div class="gauge-legend">
          <span><i class="dot dot-current"></i>Current</span>
          <span><i class="dot" style="background:{dir_color};"></i>Predicted</span>
        </div>
      </div>

      <div class="section-divider"></div>

      <div class="section-title-row">
        <span class="eyebrow">Why the model thinks this</span>
        <span class="feat-tag">{a['n_features_used']} of {a.get('n_features_available', a['n_features_used'])} features \u00b7 {a['feature_set_used']}</span>
      </div>
      <div class="shap-panel">
        {shap_rows}
      </div>

      <div class="section-divider"></div>

      <div class="section-title-row">
        <span class="eyebrow">Honesty check \u2014 model vs. doing nothing</span>
        {edge_badge}
      </div>
      <div class="honesty-grid">
        <div class="honesty-metric">
          <div class="honesty-label">Direction accuracy</div>
          <div class="honesty-bars">
            <div class="honesty-bar-row">
              <span class="honesty-bar-label">Model</span>
              <div class="honesty-bar-track"><div class="honesty-bar-fill" style="width:{a['backtest']['mean_direction_accuracy']*100:.1f}%; background:{GOLD};"></div></div>
              <span class="honesty-bar-num">{a['backtest']['mean_direction_accuracy']*100:.1f}%</span>
            </div>
            <div class="honesty-bar-row">
              <span class="honesty-bar-label">Naive</span>
              <div class="honesty-bar-track"><div class="honesty-bar-fill" style="width:{a['backtest']['mean_naive_persistence_accuracy']*100:.1f}%; background:{TEXT_MUTED};"></div></div>
              <span class="honesty-bar-num">{a['backtest']['mean_naive_persistence_accuracy']*100:.1f}%</span>
            </div>
          </div>
        </div>
        <div class="honesty-metric">
          <div class="honesty-label">R\u00b2 (return fit)</div>
          <div class="r2-values">
            <div><span class="r2-num" style="color:{GOLD};">{a['backtest']['mean_r2']:.4f}</span><span class="r2-tag">model</span></div>
            <div><span class="r2-num" style="color:{TEXT_MUTED};">{a['backtest']['mean_naive_r2']:.4f}</span><span class="r2-tag">naive (zero-return)</span></div>
          </div>
        </div>
      </div>
    </div>"""


def _horizon_table(asset_name, rows):
    trs = ""
    for r in rows:
        edge = r["direction_accuracy"] > r["naive_persistence_accuracy"]
        edge_mark = f'<span style="color:{UP};">&#10003;</span>' if edge else f'<span style="color:{DOWN};">&#10007;</span>'
        trs += f"""
        <tr>
          <td>{r['horizon_days']}-day</td>
          <td class="mono">{r['direction_accuracy']*100:.1f}%</td>
          <td class="mono">{r['naive_persistence_accuracy']*100:.1f}%</td>
          <td class="mono">{r['r2']:.4f}</td>
          <td>{edge_mark}</td>
        </tr>"""
    return f"""
    <div class="horizon-table-wrap">
      <div class="horizon-title">{asset_name}</div>
      <table class="horizon-table">
        <thead><tr><th>Horizon</th><th>Model acc.</th><th>Naive acc.</th><th>Model R\u00b2</th><th>Beats naive</th></tr></thead>
        <tbody>{trs}</tbody>
      </table>
    </div>"""


def _context_chip(label, value, sub=None):
    sub_html = f'<div class="chip-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="chip">
      <div class="chip-label">{label}</div>
      <div class="chip-value">{value}</div>
      {sub_html}
    </div>"""


def build_dashboard_html(report: dict) -> str:
    gold = report["assets"]["gold"]
    silver = report["assets"]["silver"]
    ctx = report["market_context"]
    tw = report["training_window"]

    sentiment_label = "Bearish" if ctx["news_sentiment"] < -0.15 else "Bullish" if ctx["news_sentiment"] > 0.15 else "Neutral"
    geo_label = "Elevated" if ctx["geopolitical_risk"] > 0.5 else "Moderate" if ctx["geopolitical_risk"] > 0.25 else "Low"

    context_chips = "".join([
        _context_chip("VIX", f"{ctx['vix']:.1f}", ctx["vix_regime"].capitalize()),
        _context_chip("DXY", f"{ctx['dxy']:.2f}"),
        _context_chip("10Y Yield", f"{ctx['dgs10']:.2f}%"),
        _context_chip("USD/INR", f"{ctx['usdinr']:.2f}"),
        _context_chip("News Sentiment", f"{ctx['news_sentiment']:+.2f}", sentiment_label),
        _context_chip("Geopolitical Risk", f"{ctx['geopolitical_risk']:.2f}", geo_label),
    ])

    horizon_tables = _horizon_table("Gold", gold["horizon_comparison"]) + _horizon_table("Silver", silver["horizon_comparison"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rayraru Bullion Intelligence \u2014 {report['as_of_date']}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --gold: {GOLD}; --gold-light: {GOLD_LIGHT}; --oxblood: {OXBLOOD};
    --bg: {BG}; --surface: {SURFACE}; --surface-2: {SURFACE_2};
    --text: {TEXT}; --text-muted: {TEXT_MUTED}; --up: {UP}; --down: {DOWN}; --border: {BORDER};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: 'Inter', sans-serif; -webkit-font-smoothing: antialiased;
    padding: 48px 32px 80px;
  }}
  .wrap {{ max-width: 1160px; margin: 0 auto; }}

  header {{ display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 40px; border-bottom: 1px solid var(--border); padding-bottom: 24px; }}
  .brand {{ font-family: 'Fraunces', serif; font-size: 30px; font-weight: 500; letter-spacing: 0.01em; }}
  .brand .divider {{ color: var(--gold); margin: 0 10px; }}
  .brand-sub {{ font-family: 'Inter', sans-serif; font-size: 13px; color: var(--text-muted); margin-top: 6px; letter-spacing: 0.04em; text-transform: uppercase; }}
  .as-of {{ text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: var(--text-muted); }}
  .live-badge {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(76,140,107,0.12); color: var(--up); border: 1px solid rgba(76,140,107,0.35); padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 8px; }}
  .live-dot {{ width: 6px; height: 6px; border-radius: 50%; background: var(--up); }}

  .context-strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 1px; background: var(--border); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-bottom: 40px; }}
  .chip {{ background: var(--surface); padding: 16px 18px; }}
  .chip-label {{ font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }}
  .chip-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 18px; font-weight: 500; }}
  .chip-sub {{ font-size: 11px; color: var(--text-muted); margin-top: 3px; }}

  .cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 40px; }}
  .asset-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 28px; }}
  .asset-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 22px; }}
  .asset-name {{ font-family: 'Fraunces', serif; font-size: 24px; font-weight: 500; }}
  .asset-current {{ font-family: 'IBM Plex Mono', monospace; font-size: 22px; color: var(--gold-light); }}
  .asset-current .unit {{ font-size: 12px; color: var(--text-muted); margin-left: 4px; }}

  .pred-row {{ display: flex; justify-content: space-between; margin-bottom: 24px; }}
  .pred-label {{ font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }}
  .pred-price {{ font-family: 'IBM Plex Mono', monospace; font-size: 30px; font-weight: 500; }}
  .pred-change {{ font-family: 'IBM Plex Mono', monospace; font-size: 14px; margin-top: 4px; }}
  .confidence-block {{ text-align: right; }}
  .confidence-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 30px; font-weight: 500; }}
  .vol-tag {{ font-size: 11px; color: var(--text-muted); margin-top: 4px; text-transform: capitalize; }}

  .gauge-wrap {{ margin-bottom: 8px; }}
  .gauge-label-row {{ display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: var(--text-muted); margin-bottom: 8px; }}
  .gauge-title {{ font-family: 'Inter', sans-serif; font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; }}
  .gauge {{ position: relative; height: 8px; border-radius: 4px; background: linear-gradient(90deg, rgba(122,46,46,0.35), rgba(201,162,39,0.35), rgba(76,140,107,0.35)); margin-bottom: 10px; }}
  .gauge-marker {{ position: absolute; top: -4px; width: 3px; height: 16px; border-radius: 2px; background: var(--text); transform: translateX(-50%); box-shadow: 0 0 0 3px var(--surface); }}
  .gauge-current {{ background: var(--text-muted); }}
  .gauge-legend {{ display: flex; gap: 18px; font-size: 11px; color: var(--text-muted); }}
  .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 5px; background: var(--text-muted); }}
  .dot-current {{ background: var(--text-muted); }}

  .section-divider {{ height: 1px; background: var(--border); margin: 22px 0; }}
  .section-title-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }}
  .eyebrow {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); }}
  .feat-tag {{ font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: var(--text-muted); }}

  .edge-badge {{ font-size: 11px; padding: 3px 10px; border-radius: 20px; font-weight: 600; letter-spacing: 0.03em; }}
  .edge-yes {{ background: rgba(76,140,107,0.14); color: var(--up); border: 1px solid rgba(76,140,107,0.35); }}
  .edge-no {{ background: rgba(182,92,74,0.14); color: var(--down); border: 1px solid rgba(182,92,74,0.35); }}

  .shap-panel {{ display: flex; flex-direction: column; gap: 7px; }}
  .shap-row {{ display: grid; grid-template-columns: 130px 1fr 70px; align-items: center; gap: 10px; }}
  .shap-label {{ font-size: 11px; color: var(--text-muted); font-family: 'IBM Plex Mono', monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }}
  .shap-track {{ height: 6px; background: var(--surface-2); border-radius: 3px; position: relative; overflow: hidden; min-width: 0; }}
  .shap-bar {{ position: absolute; top: 0; height: 6px; border-radius: 3px; max-width: 50%; }}
  .shap-right {{ left: 50%; }}
  .shap-left {{ right: 50%; }}
  .shap-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; text-align: right; white-space: nowrap; }}

  .honesty-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .honesty-label {{ font-size: 11px; color: var(--text-muted); margin-bottom: 10px; }}
  .honesty-bar-row {{ display: grid; grid-template-columns: 42px 1fr 44px; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .honesty-bar-label {{ font-size: 10px; color: var(--text-muted); }}
  .honesty-bar-track {{ height: 7px; background: var(--surface-2); border-radius: 4px; }}
  .honesty-bar-fill {{ height: 7px; border-radius: 4px; }}
  .honesty-bar-num {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; text-align: right; }}
  .r2-values {{ display: flex; flex-direction: column; gap: 6px; }}
  .r2-num {{ font-family: 'IBM Plex Mono', monospace; font-size: 16px; margin-right: 8px; }}
  .r2-tag {{ font-size: 11px; color: var(--text-muted); }}

  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 28px; margin-bottom: 24px; }}
  .panel-title {{ font-family: 'Fraunces', serif; font-size: 18px; margin-bottom: 4px; }}
  .panel-sub {{ font-size: 12px; color: var(--text-muted); margin-bottom: 20px; }}

  .horizon-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  .horizon-title {{ font-size: 13px; color: var(--gold-light); margin-bottom: 10px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .horizon-table {{ width: 100%; border-collapse: collapse; }}
  .horizon-table th {{ text-align: left; font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); padding: 8px 6px; border-bottom: 1px solid var(--border); }}
  .horizon-table td {{ padding: 9px 6px; border-bottom: 1px solid var(--border); font-size: 13px; }}
  .horizon-table .mono {{ font-family: 'IBM Plex Mono', monospace; }}

  footer {{ margin-top: 20px; padding-top: 24px; border-top: 1px solid var(--border); font-size: 12px; color: var(--text-muted); line-height: 1.7; }}
  footer b {{ color: var(--text); }}

  @media (max-width: 860px) {{
    .cards, .horizon-grid {{ grid-template-columns: 1fr; }}
    .context-strip {{ grid-template-columns: repeat(2, 1fr); }}
  }}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <div>
      <div class="brand">RAYRARU<span class="divider">\u00b7</span>Bullion Intelligence</div>
      <div class="brand-sub">Explainable daily gold &amp; silver market briefing</div>
    </div>
    <div class="as-of">
      <div class="live-badge"><span class="live-dot"></span>Live data</div>
      <div>As of {report['as_of_date']}</div>
      <div>{tw['n_trading_days']:,} trading days \u00b7 {tw['start']} \u2192 {tw['end']}</div>
    </div>
  </header>

  <div class="context-strip">
    {context_chips}
  </div>

  <div class="cards">
    {_asset_card("Gold", gold)}
    {_asset_card("Silver", silver)}
  </div>

  <div class="panel">
    <div class="panel-title">Horizon comparison</div>
    <div class="panel-sub">Is next-day actually the best-supported horizon? Checked honestly against 3-day and 5-day forward returns on the same real data.</div>
    <div class="horizon-grid">
      {horizon_tables}
    </div>
  </div>

  <footer>
    <b>What this is:</b> a decision-support and explainability tool for MCX/bullion vendors \u2014 SHAP-driven "why is the market moving," a probabilistic price range, and a volatility regime read. It is <b>not</b> a guaranteed price prediction.<br>
    <b>Honesty check:</b> the "beats baseline" badge on each asset compares the model's walk-forward backtest accuracy and R\u00b2 against two naive baselines (predicting no change, and predicting today repeats yesterday's direction). Next-day direction in gold/silver is close to a random walk; treat any single day's directional call accordingly, and weight the range/regime/driver information more heavily than the up/down call.<br>
    Generated {report['generated_at_utc']}
  </footer>

</div>
</body>
</html>"""