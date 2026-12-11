import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


SERVICE_LEVEL_Z = {
    "90% (Básico)": 1.28,
    "95% (Estándar Retail)": 1.65,
    "98% (Alta Disponibilidad)": 2.05,
    "99% (Productos Críticos)": 2.33,
}


def compute_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom)


def _build_features(df_series: pd.DataFrame) -> pd.DataFrame:
    df = df_series.sort_values("fecha_semana").copy()
    df["fecha_dt"] = pd.to_datetime(df["fecha_semana"])
    df["mes"] = df["fecha_dt"].dt.month
    df["semana_anio"] = df["fecha_dt"].dt.isocalendar().week.astype(int)
    df["tendencia_idx"] = np.arange(len(df))

    # Codificación cíclica de estacionalidad
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12.0)
    df["sem_sin"] = np.sin(2 * np.pi * df["semana_anio"] / 52.0)
    df["sem_cos"] = np.cos(2 * np.pi * df["semana_anio"] / 52.0)

    # Banderas comerciales Perú
    df["es_navidad"] = df["mes"].isin([11, 12]).astype(int)
    df["es_fiestas_patrias"] = (df["mes"] == 7).astype(int)

    # Rezagos y estadísticas móviles
    df["lag_1"] = df["unidades_vendidas"].shift(1)
    df["lag_2"] = df["unidades_vendidas"].shift(2)
    df["lag_4"] = df["unidades_vendidas"].shift(4)
    df["lag_52"] = df["unidades_vendidas"].shift(52).fillna(df["unidades_vendidas"].shift(4))
    df["rolling_mean_4"] = df["unidades_vendidas"].shift(1).rolling(4, min_periods=1).mean()
    df["rolling_std_4"] = df["unidades_vendidas"].shift(1).rolling(4, min_periods=1).std().fillna(0.0)

    return df


FEATURE_COLS = [
    "tendencia_idx", "mes", "semana_anio",
    "mes_sin", "mes_cos", "sem_sin", "sem_cos",
    "es_navidad", "es_fiestas_patrias", "en_promocion",
    "lag_1", "lag_2", "lag_4", "lag_52",
    "rolling_mean_4", "rolling_std_4",
]


def _get_regressor():
    if HAS_LGBM:
        return LGBMRegressor(
            n_estimators=140,
            learning_rate=0.06,
            max_depth=4,
            num_leaves=15,
            min_child_samples=5,
            random_state=42,
            verbose=-1,
        ), "LightGBM Regressor"
    return GradientBoostingRegressor(
        n_estimators=140,
        learning_rate=0.06,
        max_depth=3,
        random_state=42,
    ), "Gradient Boosting Regressor"


def run_demand_forecast_and_inventory(
    df_all: pd.DataFrame,
    tienda_id: str,
    sku: str,
    horizon_weeks: int = 12,
    service_level_label: str = "95% (Estándar Retail)",
    promo_future_weeks: list[int] | None = None,
) -> dict:
    promo_future_weeks = promo_future_weeks or []
    sub = df_all[(df_all["tienda_id"] == tienda_id) & (df_all["sku"] == sku)].copy()
    sub = sub.sort_values("fecha_semana").reset_index(drop=True)

    meta = sub.iloc[-1].to_dict()
    df_feat = _build_features(sub)
    df_trainable = df_feat.dropna(subset=["lag_4"]).reset_index(drop=True)

    # 1. Backtesting en las últimas 12 semanas para medir precisión real
    val_size = 12
    train_bt = df_trainable.iloc[:-val_size]
    val_bt = df_trainable.iloc[-val_size:]

    model_bt, model_name = _get_regressor()
    model_bt.fit(train_bt[FEATURE_COLS], train_bt["unidades_vendidas"])
    preds_bt = np.maximum(1.0, model_bt.predict(val_bt[FEATURE_COLS]))

    # Baseline: promedio móvil de últimas 4 semanas antes del corte
    baseline_pred = np.full(val_size, train_bt["unidades_vendidas"].tail(4).mean())

    wmape_model = compute_wmape(val_bt["unidades_vendidas"].values, preds_bt)
    wmape_base = compute_wmape(val_bt["unidades_vendidas"].values, baseline_pred)
    mae_model = float(np.mean(np.abs(val_bt["unidades_vendidas"].values - preds_bt)))
    residual_std = float(np.std(val_bt["unidades_vendidas"].values - preds_bt))

    # 2. Reentrenamiento con el 100% de la historia y pronóstico recursivo a 12 semanas
    model_full, _ = _get_regressor()
    model_full.fit(df_trainable[FEATURE_COLS], df_trainable["unidades_vendidas"])

    history = sub[["fecha_semana", "unidades_vendidas", "en_promocion"]].copy()
    history["unidades_vendidas"] = history["unidades_vendidas"].astype(float)
    last_date = pd.to_datetime(history["fecha_semana"].iloc[-1])
    future_rows = []

    for step in range(1, horizon_weeks + 1):
        next_date = last_date + pd.Timedelta(weeks=step)
        is_promo = 1 if step in promo_future_weeks else 0
        temp_row = pd.DataFrame([{
            "fecha_semana": next_date.strftime("%Y-%m-%d"),
            "unidades_vendidas": np.nan,
            "en_promocion": is_promo,
        }])
        combined = pd.concat([history, temp_row], ignore_index=True)
        feat_combined = _build_features(combined)
        x_next = feat_combined.iloc[[-1]][FEATURE_COLS]
        pred_unid = float(np.maximum(5.0, model_full.predict(x_next)[0]))

        temp_row["unidades_vendidas"] = pred_unid
        history = pd.concat([history, temp_row], ignore_index=True)

        z_95 = 1.96
        margin = z_95 * max(residual_std, pred_unid * 0.08) * np.sqrt(1 + 0.05 * step)

        future_rows.append({
            "semana_horizonte": f"Sem +{step}",
            "fecha_semana": next_date.strftime("%Y-%m-%d"),
            "en_promocion": is_promo,
            "pronostico_unid": round(pred_unid, 1),
            "limite_inferior_unid": round(max(1.0, pred_unid - margin), 1),
            "limite_superior_unid": round(pred_unid + margin, 1),
            "ingreso_proyectado_pen": round(pred_unid * meta["precio_unitario_pen"], 2),
        })

    df_forecast = pd.DataFrame(future_rows)

    # 3. Cálculo de Política Óptima de Inventario (Safety Stock & ROP)
    z_service = SERVICE_LEVEL_Z.get(service_level_label, 1.65)
    lead_time = int(meta["lead_time_semanas"])
    demanda_sem_proj = float(df_forecast["pronostico_unid"].mean())
    sigma_demanda = max(residual_std, float(sub["unidades_vendidas"].tail(12).std()))

    safety_stock_unid = int(np.ceil(z_service * sigma_demanda * np.sqrt(lead_time)))
    rop_unid = int(np.ceil(demanda_sem_proj * lead_time + safety_stock_unid))

    # Comparación financiera vs método estático tradicional (cobertura fija de 3.5 semanas)
    stock_tradicional_unid = int(np.ceil(sub["unidades_vendidas"].tail(8).mean() * 3.5))
    stock_optimo_objetivo = int(np.ceil(demanda_sem_proj * 2.0 + safety_stock_unid))
    diferencia_unid = max(0, stock_tradicional_unid - stock_optimo_objetivo)
    capital_liberado_pen = round(diferencia_unid * meta["costo_unitario_pen"], 2)

    # Valor de ventas protegidas contra quiebres
    margen_unit = meta["precio_unitario_pen"] - meta["costo_unitario_pen"]
    ventas_protegidas_pen = round(safety_stock_unid * 0.35 * margen_unit * 4, 2)

    backtest_df = val_bt[["fecha_semana", "unidades_vendidas"]].copy()
    backtest_df["prediccion_ml"] = np.round(preds_bt, 1)
    backtest_df["baseline_estatico"] = np.round(baseline_pred, 1)

    return {
        "model_name": model_name,
        "meta": meta,
        "metrics": {
            "wmape_model": round(wmape_model, 2),
            "wmape_baseline": round(wmape_base, 2),
            "mejora_wmape_pts": round(wmape_base - wmape_model, 2),
            "mae_unid": round(mae_model, 1),
        },
        "inventory": {
            "lead_time_semanas": lead_time,
            "demanda_semanal_proj": round(demanda_sem_proj, 1),
            "safety_stock_unid": safety_stock_unid,
            "rop_unid": rop_unid,
            "capital_liberado_pen": capital_liberado_pen,
            "margen_protegido_mensual_pen": ventas_protegidas_pen,
        },
        "history": sub,
        "backtest": backtest_df,
        "forecast": df_forecast,
    }


if __name__ == "__main__":
    df = pd.read_csv("data/ventas_retail_peru.csv")
    res = run_demand_forecast_and_inventory(df, tienda_id="T01", sku="SKU-101")
    print(f"Modelo utilizado: {res['model_name']}")
    print("Métricas Backtesting (12 semanas):", res["metrics"])
    print("Parámetros de Inventario Óptimo:", res["inventory"])
    print("\nPronóstico próximas 4 semanas:")
    print(res["forecast"].head(4).to_string(index=False))