import io
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor

from openai_insights import explain_forecast_results, get_openai_api_key, llm_routing_label

def inject_theme():
    css_path = Path(__file__).resolve().parent / "styles.css"
    try:
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except OSError:
        return


def init_wizard_state():
    defaults = {
        "wizard_step": 1,
        "upload_bytes": None,
        "upload_name": "",
        "forecast_cfg": None,
        "y_series": None,
        "target_variable": None,
        "forecast_done": False,
        "forecast_results": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_nav():
    step = st.session_state.wizard_step
    can_cfg = bool(st.session_state.upload_bytes)
    can_out = bool(st.session_state.forecast_cfg) and st.session_state.y_series is not None
    fr = st.session_state.forecast_results
    can_ai = (
        bool(st.session_state.forecast_done)
        and fr is not None
        and len(fr.get("metrics_rows") or []) > 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        t = "primary" if step == 1 else "secondary"
        if st.button("Upload", type=t, disabled=(step == 1), key="nav_upload"):
            st.session_state.wizard_step = 1
            st.rerun()
    with c2:
        t = "primary" if step == 2 else "secondary"
        if st.button(
            "Configure",
            type=t,
            disabled=(not can_cfg) or (step == 2),
            key="nav_cfg",
        ):
            st.session_state.wizard_step = 2
            st.rerun()
    with c3:
        t = "primary" if step == 3 else "secondary"
        if st.button(
            "Outputs",
            type=t,
            disabled=(not can_out) or (step == 3),
            key="nav_out",
        ):
            st.session_state.wizard_step = 3
            st.rerun()
    with c4:
        t = "primary" if step == 4 else "secondary"
        if st.button(
            "AI insight",
            type=t,
            disabled=(not can_ai) or (step == 4),
            key="nav_ai",
        ):
            st.session_state.wizard_step = 4
            st.rerun()
    with c5:
        t = "primary" if step == 5 else "secondary"
        if st.button("About", type=t, disabled=(step == 5), key="nav_about"):
            st.session_state.wizard_step = 5
            st.rerun()


def manual_train_test_split(y, train_size):
    split_point = int(len(y) * train_size)
    return y[:split_point], y[split_point:]


MISSING_VALUE_OPTIONS = [
    "Drop rows with missing target",
    "Forward fill",
    "Backward fill",
    "Linear interpolate",
]


def apply_missing_handling(y: pd.Series, method: str) -> pd.Series:
    y = y.copy()
    if method == "Drop rows with missing target":
        return y.dropna()
    if method == "Forward fill":
        return y.ffill()
    if method == "Backward fill":
        return y.bfill()
    if method == "Linear interpolate":
        return y.interpolate(method="linear")
    return y


def filter_date_range(df: pd.DataFrame, mode: str, last_n: int) -> pd.DataFrame:
    if mode != "Last N periods":
        return df
    n = max(1, min(int(last_n), len(df)))
    return df.tail(n)


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(np.square(err))))
    mae = float(np.mean(np.abs(err)))
    denom = y_true.replace(0.0, np.nan).abs()
    mape = float((np.abs(err) / denom).mean() * 100.0)
    return {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape}


def build_lag_roll_features(series: pd.Series, max_lag: int, roll_win: int):
    """Supervised frame: lags y_{t-1}..y_{t-k} and rolling mean of y_{t-1},...,y_{t-roll_win}."""
    d = pd.DataFrame(index=series.index)
    d["y"] = series.astype(float)
    for lag in range(1, max_lag + 1):
        d[f"lag_{lag}"] = d["y"].shift(lag)
    d["roll_mean"] = d["y"].shift(1).rolling(roll_win, min_periods=roll_win).mean()
    d = d.dropna()
    y_out = d["y"]
    X_out = d.drop(columns=["y"])
    return X_out, y_out


def run_arima_forecast(y_train, y_test, fh, order):
    """ARIMA (statsmodels): fit on train; test forecast; refit on train+test for future fh steps."""
    y_tr = y_train.astype(float)
    res = ARIMA(y_tr, order=order).fit()
    pred_test = res.forecast(steps=len(y_test))
    y_pred = pd.Series(np.asarray(pred_test).ravel(), index=y_test.index, name=y_train.name)

    y_all = pd.concat([y_train, y_test]).astype(float)
    res_full = ARIMA(y_all, order=order).fit()
    future_idx = pd.period_range(
        start=y_test.index[-1] + 1,
        periods=fh,
        freq=y_train.index.freq,
    )
    pred_future = res_full.forecast(steps=fh)
    y_forecast = pd.Series(np.asarray(pred_future).ravel(), index=future_idx, name=y_train.name)
    return y_pred, y_forecast


def rf_forecast_future(model, y_full_values, max_lag, roll_win, fh, freq, start_period):
    """Recursive multi-step forecast using the same lag + rolling-mean definition as training."""
    hist = [float(x) for x in y_full_values]
    preds = []
    for _ in range(fh):
        lags = [hist[-j] for j in range(1, max_lag + 1)]
        if len(hist) >= roll_win:
            rm = float(np.mean(hist[-roll_win:]))
        else:
            rm = float(np.mean(hist))
        X_row = np.array(lags + [rm], dtype=float).reshape(1, -1)
        y_hat = float(model.predict(X_row)[0])
        preds.append(y_hat)
        hist.append(y_hat)
    future_idx = pd.period_range(start=start_period, periods=fh, freq=freq)
    return pd.Series(preds, index=future_idx, name="forecast")


def run_rf_forecast(y_train, y_test, fh, max_lag, roll_win, n_estimators, random_state=42):
    """Random Forest with hand-built lags and rolling mean; recursive forecast beyond the sample."""
    y_full = pd.concat([y_train, y_test])
    X, y_vec = build_lag_roll_features(y_full, max_lag, roll_win)
    X_train = X.loc[X.index.isin(y_train.index)]
    y_tr = y_vec.loc[X_train.index]
    X_test = X.loc[X.index.isin(y_test.index)]
    if len(X_train) < 5 or len(X_test) == 0:
        raise ValueError(
            "Not enough rows for Random Forest after building lags/rolling features. "
            "Try more data, a smaller max lag / rolling window, or a larger training fraction."
        )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_tr)
    y_pred = pd.Series(model.predict(X_test), index=X_test.index, name=y_train.name)

    start_future = y_test.index[-1] + 1
    y_forecast = rf_forecast_future(
        model,
        y_full.values,
        max_lag,
        roll_win,
        fh,
        y_train.index.freq,
        start_future,
    )
    return y_pred, y_forecast


def plot_time_series(y_train, y_test, y_pred, y_forecast, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("#ffffff")
    ax.plot(
        y_train.index.to_timestamp(),
        y_train.values,
        label="Train",
        color="#4f46e5",
        linewidth=2,
    )
    ax.plot(
        y_test.index.to_timestamp(),
        y_test.values,
        label="Test",
        color="#64748b",
        linewidth=2,
    )
    ax.plot(
        y_pred.index.to_timestamp(),
        y_pred.values,
        label="Test predictions",
        color="#f59e0b",
        linewidth=2,
    )
    ax.plot(
        y_forecast.index.to_timestamp(),
        y_forecast.values,
        label="Future forecast",
        color="#0891b2",
        linewidth=2,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.set_title(title, color="#0f172a", fontsize=13, fontweight="600")
    ax.set_xlabel("Date", color="#475569")
    ax.set_ylabel("Value", color="#475569")
    ax.grid(True, alpha=0.25, color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
    plt.tight_layout()
    return fig


def read_uploaded_df():
    if not st.session_state.upload_bytes:
        return None
    return pd.read_csv(io.BytesIO(st.session_state.upload_bytes))


def build_processed_series(df, date_col, freq, range_mode, last_n, target_variable, missing_method):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col)
    df = df.sort_index(ascending=True)
    df.index = df.index.to_period(freq)
    df = df.loc[df.index.notnull()]
    df = df[~df.index.duplicated(keep="last")]
    df = filter_date_range(df, range_mode, last_n)
    y = apply_missing_handling(df[target_variable], missing_method)
    return df, y


def run_forecast_pipeline():
    """Uses st.session_state.forecast_cfg and y_series."""
    st.session_state.pop("ai_explanation", None)
    st.session_state.pop("ai_explanation_error", None)
    cfg = st.session_state.forecast_cfg
    y = st.session_state.y_series
    target_variable = st.session_state.target_variable
    train_size = cfg["train_size"]
    fh = cfg["fh"]
    use_arima = cfg["use_arima"]
    use_rf = cfg["use_rf"]
    arima_order = cfg["arima_order"]
    rf_max_lag = cfg["rf_max_lag"]
    rf_roll = cfg["rf_roll"]
    rf_trees = cfg["rf_trees"]

    y_train, y_test = manual_train_test_split(y, train_size)
    if len(y_test) < 1:
        raise ValueError("Holdout test set is empty. Lower the training fraction.")

    metrics_rows = []
    results = {"y_train": y_train, "y_test": y_test, "arima": None, "rf": None}

    if use_arima:
        y_pred_a, y_fc_a = run_arima_forecast(y_train, y_test, fh, arima_order)
        y_true_a = y_test.loc[y_pred_a.index]
        metrics_rows.append(
            {"Model": f"ARIMA {arima_order}", **compute_metrics(y_true_a, y_pred_a)}
        )
        results["arima"] = (y_pred_a, y_fc_a)

    if use_rf:
        y_pred_r, y_fc_r = run_rf_forecast(
            y_train,
            y_test,
            fh,
            int(rf_max_lag),
            int(rf_roll),
            int(rf_trees),
        )
        y_true_r = y_test.loc[y_pred_r.index]
        metrics_rows.append(
            {
                "Model": "Random Forest (lags + rolling mean)",
                **compute_metrics(y_true_r, y_pred_r),
            }
        )
        results["rf"] = (y_pred_r, y_fc_r)

    st.session_state.forecast_results = {
        "metrics_rows": metrics_rows,
        "results": results,
        "target_variable": target_variable,
        "fh": fh,
    }
    st.session_state.forecast_done = True


def main():
    st.set_page_config(page_title="Forecasting App", layout="wide", initial_sidebar_state="collapsed")
    inject_theme()
    init_wizard_state()

    st.markdown(
        '<p class="app-title"><strong>Time series forecasting</strong></p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="app-sub">Use the buttons below: Configure and Outputs unlock as you go; '
        "AI insight unlocks after a successful forecast.</p>",
        unsafe_allow_html=True,
    )

    step = st.session_state.wizard_step
    render_nav()

    # --- Step 1: Upload ---
    if step == 1:
        st.subheader("Upload a CSV")
        st.caption("Use a file with a date/time column and at least one numeric column.")
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key="wiz_upload")
        if uploaded_file is not None:
            try:
                raw = uploaded_file.getvalue()
                df_try = pd.read_csv(io.BytesIO(raw))
                st.session_state.upload_bytes = raw
                st.session_state.upload_name = uploaded_file.name
                st.success(f"Loaded **{uploaded_file.name}** — {len(df_try)} rows × {len(df_try.columns)} columns.")
                st.dataframe(df_try.head(8), use_container_width=True)
                can_continue = len(df_try) > 0 and len(df_try.columns) > 0
            except Exception as e:
                st.error(f"Could not read this file: {e}")
                can_continue = False
        elif st.session_state.upload_bytes:
            try:
                df_try = pd.read_csv(io.BytesIO(st.session_state.upload_bytes))
                name = st.session_state.upload_name or "uploaded.csv"
                st.info(f"Using **{name}** (re-upload to replace). {len(df_try)} rows × {len(df_try.columns)} columns.")
                st.dataframe(df_try.head(8), use_container_width=True)
                can_continue = len(df_try) > 0 and len(df_try.columns) > 0
            except Exception:
                st.session_state.upload_bytes = None
                st.session_state.upload_name = ""
                can_continue = False
                st.info("Choose a `.csv` file to continue.")
        else:
            can_continue = False
            st.info("Choose a `.csv` file to continue.")

        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("Continue → Configure", type="primary", disabled=not can_continue):
                st.session_state.wizard_step = 2
                st.session_state.forecast_cfg = None
                st.session_state.y_series = None
                st.session_state.target_variable = None
                st.session_state.forecast_done = False
                st.session_state.forecast_results = None
                st.rerun()

    # --- Step 2: Configure (data + models + split + horizon) ---
    elif step == 2:
        if not st.session_state.upload_bytes:
            st.warning("Upload a CSV first (step 1).")
            st.session_state.wizard_step = 1
            st.rerun()
            return

        df = read_uploaded_df()
        st.subheader("Configure data and models")
        st.caption("Set parsing, target, missing values, models, train/test split, and forecast horizon.")

        date_col = st.selectbox("Date/time column", list(df.columns), key="cfg_date")
        freq_options = ["D", "W", "M", "Q", "Y"]
        freq = st.selectbox("Data frequency", freq_options, key="cfg_freq")

        range_mode = st.radio(
            "Date range",
            ["All periods", "Last N periods"],
            horizontal=True,
            key="cfg_range",
        )
        last_n = 120
        if range_mode == "Last N periods":
            last_n = st.number_input(
                "N (periods)",
                min_value=1,
                value=120,
                key="cfg_lastn",
            )

        err_msg = None
        df_p = None
        y = None
        numeric_columns = []
        try:
            df_work = df.copy()
            df_work[date_col] = pd.to_datetime(df_work[date_col], errors="coerce")
            df_work = df_work.dropna(subset=[date_col])
            df_work = df_work.set_index(date_col)
            df_work = df_work.sort_index(ascending=True)
            df_work.index = df_work.index.to_period(freq)
            df_work = df_work.loc[df_work.index.notnull()]
            df_work = df_work[~df_work.index.duplicated(keep="last")]
            if range_mode == "Last N periods":
                last_n_eff = min(int(last_n), len(df_work)) if len(df_work) else 1
                df_work = df_work.tail(max(1, last_n_eff))
            df_p = df_work
            numeric_columns = df_p.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_columns:
                err_msg = "No numeric columns found after parsing."
            else:
                target_variable = st.selectbox("Target variable (numeric)", numeric_columns, key="cfg_target")
                missing_method = st.selectbox(
                    "Missing values in target",
                    MISSING_VALUE_OPTIONS,
                    key="cfg_miss",
                )
                y = apply_missing_handling(df_p[target_variable], missing_method)
        except Exception as e:
            err_msg = str(e)

        if err_msg:
            st.error(err_msg)
        elif df_p is not None and y is not None:
            st.caption(f"**{len(df_p)}** rows in window · **{len(y)}** points in target series after missing-value handling.")
            st.subheader("Preview")
            st.dataframe(df_p.head(), use_container_width=True)

            fig, ax = plt.subplots(figsize=(10, 3.5))
            ax.set_facecolor("#fafafa")
            ax.plot(y.index.to_timestamp(), y.values, color="#4f46e5", linewidth=2)
            ttl = st.session_state.get("cfg_target") or (str(y.name) if y.name else "Target")
            ax.set_title(f"{ttl} — preview", color="#0f172a", fontsize=11)
            ax.grid(True, alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig)

        st.divider()
        st.subheader("Models & evaluation settings")
        use_arima = st.checkbox("ARIMA (statsmodels)", value=True, key="cfg_arima")
        use_rf = st.checkbox("Random Forest (sklearn)", value=True, key="cfg_rf")
        train_size = st.slider("Training fraction (%)", 50, 95, 80, key="cfg_train") / 100

        arima_order = (1, 1, 1)
        if use_arima:
            st.caption("ARIMA order (p, d, q)")
            p = st.number_input("p", min_value=0, value=1, key="ar_p")
            d = st.number_input("d", min_value=0, value=1, key="ar_d")
            q = st.number_input("q", min_value=0, value=1, key="ar_q")
            arima_order = (int(p), int(d), int(q))

        rf_max_lag, rf_roll, rf_trees = 3, 3, 200
        if use_rf:
            st.caption("ML features: lags + rolling mean")
            rf_max_lag = st.number_input("Number of lags", min_value=1, value=3, key="rf_lag")
            rf_roll = st.number_input("Rolling window (periods)", min_value=2, value=3, key="rf_roll")
            rf_trees = st.number_input("Trees (n_estimators)", min_value=10, value=200, key="rf_n")

        horizon_mode = st.radio(
            "Forecast horizon",
            ["12 / 24 / 36 steps", "Custom"],
            horizontal=True,
            key="cfg_horizon_mode",
        )
        if horizon_mode == "12 / 24 / 36 steps":
            fh = st.selectbox("Steps ahead", [12, 24, 36], key="cfg_fh_pick")
        else:
            fh = st.number_input("Periods ahead", min_value=1, value=10, key="cfg_fh_custom")

        cfg_ok = (
            err_msg is None
            and y is not None
            and len(y) >= 3
            and (use_arima or use_rf)
        )
        if not cfg_ok and err_msg is None and y is not None and len(y) < 3:
            st.warning("Need at least **3** periods in the target series. Adjust filters or missing-value handling.")
        if not use_arima and not use_rf:
            st.warning("Select **at least one** model.")

        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("← Back"):
                st.session_state.wizard_step = 1
                st.rerun()
        with c2:
            if st.button("Continue → Outputs", type="primary", disabled=not cfg_ok):
                tgt = st.session_state.get("cfg_target")
                if tgt is None and numeric_columns:
                    tgt = numeric_columns[0]
                _, y_final = build_processed_series(
                    df,
                    date_col,
                    freq,
                    range_mode,
                    last_n,
                    tgt,
                    st.session_state.get("cfg_miss", MISSING_VALUE_OPTIONS[0]),
                )
                st.session_state.target_variable = tgt
                st.session_state.y_series = y_final
                st.session_state.forecast_cfg = {
                    "train_size": train_size,
                    "fh": int(fh),
                    "use_arima": use_arima,
                    "use_rf": use_rf,
                    "arima_order": arima_order,
                    "rf_max_lag": int(rf_max_lag),
                    "rf_roll": int(rf_roll),
                    "rf_trees": int(rf_trees),
                }
                st.session_state.forecast_done = False
                st.session_state.forecast_results = None
                st.session_state.wizard_step = 3
                st.rerun()

    # --- Step 3: Outputs ---
    elif step == 3:
        if st.session_state.y_series is None or st.session_state.forecast_cfg is None:
            st.warning("Finish configuration first (step 2).")
            st.session_state.wizard_step = 2
            st.rerun()
            return

        st.subheader("Outputs")
        st.caption("Run the forecast, then review plots and test-set metrics.")

        if st.button("Run forecast", type="primary", key="btn_run_fc"):
            try:
                run_forecast_pipeline()
            except Exception as e:
                st.error(f"Forecast failed: {e}")

        if st.session_state.forecast_results:
            fr = st.session_state.forecast_results
            metrics_rows = fr["metrics_rows"]
            res = fr["results"]
            tgt = fr["target_variable"]
            y_tr = res["y_train"]
            y_te = res["y_test"]

            if res["arima"] is not None:
                y_pred_a, y_fc_a = res["arima"]
                st.markdown("**ARIMA**")
                fig = plot_time_series(
                    y_tr,
                    y_te,
                    y_pred_a,
                    y_fc_a,
                    f"ARIMA — {tgt}",
                )
                st.pyplot(fig)

            if res["rf"] is not None:
                y_pred_r, y_fc_r = res["rf"]
                st.markdown("**Random Forest**")
                fig = plot_time_series(
                    y_tr,
                    y_te,
                    y_pred_r,
                    y_fc_r,
                    f"Random Forest — {tgt}",
                )
                st.pyplot(fig)

            if metrics_rows:
                st.subheader("Model performance (test set)")
                metrics_df = pd.DataFrame(metrics_rows).set_index("Model")
                st.dataframe(
                    metrics_df.style.format(
                        {"RMSE": "{:.4f}", "MAE": "{:.4f}", "MAPE (%)": "{:.2f}"}
                    ),
                    use_container_width=True,
                )

        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("← Back", key="out_back"):
                st.session_state.wizard_step = 2
                st.rerun()
        with c2:
            next_disabled = not st.session_state.forecast_done
            if st.button(
                "Continue → AI insight",
                type="primary",
                disabled=next_disabled,
                help="Run a successful forecast first.",
                key="out_next",
            ):
                st.session_state.wizard_step = 4
                st.rerun()
        if next_disabled:
            st.caption("Tip: run a forecast first, then open **AI insight** for the LLM summary.")

    # --- Step 4: AI insight ---
    elif step == 4:
        if not (
            st.session_state.forecast_done
            and st.session_state.forecast_results
            and len(st.session_state.forecast_results.get("metrics_rows") or []) > 0
        ):
            st.warning("Run a forecast on **Outputs** first (with at least one model).")
            st.session_state.wizard_step = 3
            st.rerun()
            return

        st.subheader("AI insight")

        fr = st.session_state.forecast_results
        metrics_rows = fr["metrics_rows"]
        tgt = fr["target_variable"]
        metrics_df = pd.DataFrame(metrics_rows).set_index("Model")
        st.subheader("Metrics (reference)")
        st.dataframe(
            metrics_df.style.format({"RMSE": "{:.4f}", "MAE": "{:.4f}", "MAPE (%)": "{:.2f}"}),
            use_container_width=True,
        )

        api_key = get_openai_api_key()
        if not api_key:
            st.info(
                "Add an API key: **OpenAI** (`sk-…`) or **Groq** (`gsk-…`) via env "
                "**OPENAI_API_KEY** / **GROQ_API_KEY**, **`.streamlit/secrets.toml`**, or "
                "**`openai_config.py`**."
            )
        else:
            st.caption(f"**Routing:** {llm_routing_label(api_key)}")
            if st.button("Generate explanation", key="btn_ai_explain"):
                try:
                    with st.spinner("Calling API…"):
                        explanation = explain_forecast_results(
                            metrics_rows=metrics_rows,
                            target_variable=str(tgt),
                            forecast_horizon_steps=int(fr.get("fh", 0)),
                        )
                    st.session_state.ai_explanation = explanation
                    st.session_state.pop("ai_explanation_error", None)
                except Exception as e:
                    st.session_state.ai_explanation_error = str(e)
                    st.session_state.pop("ai_explanation", None)
            err = st.session_state.get("ai_explanation_error")
            if err:
                st.error(err)
            expl = st.session_state.get("ai_explanation")
            if expl:
                st.markdown(expl)

        c1, c2, c3 = st.columns([1, 1, 4])
        with c1:
            if st.button("← Outputs", key="ai_back"):
                st.session_state.wizard_step = 3
                st.rerun()
        with c2:
            if st.button("Continue → About", type="primary", key="ai_next"):
                st.session_state.wizard_step = 5
                st.rerun()

    # --- Step 5: About ---
    elif step == 5:
        st.subheader("About this app")
        st.markdown(
            """
**Dataset**  
You upload a CSV and choose the **date/time** column and **numeric target**. Dates are parsed, sorted, and you can use only the **last N** rows.

**Models**  
- **ARIMA** (statsmodels) — classic econometric model.  
- **Random Forest** (scikit-learn) — uses **lag** and **rolling mean** features (hand-built, not auto-tuned).

**Train / test**  
A simple **holdout**: the first part of the series is **train**, the rest is **test**.

**Metrics & plots**  
- Plots show **train**, **test**, **test predictions**, and **future forecast**.  
- **RMSE** / **MAE**: lower is better. **MAPE** is average percent error (zeros in actuals are skipped).

---
"""
        )
        if st.button("← AI insight"):
            st.session_state.wizard_step = 4
            st.rerun()
        if st.button("Start over", type="primary"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            init_wizard_state()
            st.rerun()


if __name__ == "__main__":
    main()
