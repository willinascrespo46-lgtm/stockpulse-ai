import os
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from importlib.machinery import SourceFileLoader

gen_mod = SourceFileLoader("gen_mod", os.path.join("src", "01_generate_retail_data.py")).load_module()
eng_mod = SourceFileLoader("eng_mod", os.path.join("src", "02_forecasting_engine.py")).load_module()


st.set_page_config(
    page_title="StockPulse AI | Demand Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide",
)


@st.cache_data
def load_or_create_data() -> pd.DataFrame:
    csv_path = os.path.join("data", "ventas_retail_peru.csv")
    if not os.path.exists(csv_path):
        return gen_mod.generate_retail_dataset(csv_path)
    return pd.read_csv(csv_path)


df_all = load_or_create_data()

# --- SIDEBAR: CONTROLES DE PLANIFICACIÓN ---
st.sidebar.title("📦 StockPulse AI")
st.sidebar.caption("Planificación de Demanda & Inventarios — Retail Perú")

tiendas_map = (
    df_all[["tienda_id", "tienda"]]
    .drop_duplicates()
    .set_index("tienda_id")["tienda"]
    .to_dict()
)
tienda_sel = st.sidebar.selectbox(
    "1. Selecciona Tienda / Sede",
    options=list(tiendas_map.keys()),
    format_func=lambda x: f"{x} — {tiendas_map[x]}",
)

skus_df = df_all[["sku", "producto", "categoria"]].drop_duplicates()
skus_map = {
    row["sku"]: f"{row['sku']} | {row['producto']} ({row['categoria']})"
    for _, row in skus_df.iterrows()
}
sku_sel = st.sidebar.selectbox(
    "2. Selecciona Producto (SKU)",
    options=list(skus_map.keys()),
    format_func=lambda x: skus_map[x],
)

horizon_weeks = st.sidebar.slider("3. Horizonte de Pronóstico (semanas)", 4, 16, 12)
service_level = st.sidebar.selectbox(
    "4. Nivel de Servicio Objetivo",
    options=list(eng_mod.SERVICE_LEVEL_Z.keys()),
    index=1,
)

promo_weeks = st.sidebar.multiselect(
    "5. Simular Promociones Futuras (What-If)",
    options=list(range(1, horizon_weeks + 1)),
    format_func=lambda w: f"Semana +{w}",
    help="Selecciona en qué semanas futuras activarás descuentos comerciales (+24% impacto esperado).",
)

# Ejecutar motor predictivo
result = eng_mod.run_demand_forecast_and_inventory(
    df_all=df_all,
    tienda_id=tienda_sel,
    sku=sku_sel,
    horizon_weeks=horizon_weeks,
    service_level_label=service_level,
    promo_future_weeks=promo_weeks,
)

meta = result["meta"]
metrics = result["metrics"]
inv = result["inventory"]
hist_df = result["history"]
bt_df = result["backtest"]
fc_df = result["forecast"]

# --- ENCABEZADO PRINCIPAL ---
st.title("📦 StockPulse AI — Forecasting de Demanda & Optimización de Inventarios")
st.markdown(
    f"**Sede:** {meta['tienda']} (`{meta['region']}`) &nbsp;|&nbsp; "
    f"**Producto:** {meta['producto']} (`{meta['sku']}`) &nbsp;|&nbsp; "
    f"**Precio:** S/ {meta['precio_unitario_pen']:.2f} &nbsp;|&nbsp; "
    f"**Lead Time Proveedor:** {inv['lead_time_semanas']} sem."
)

# --- FILA DE KPIS EJECUTIVOS ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Error WMAPE (Modelo)",
    f"{metrics['wmape_model']:.2f}%",
    delta=f"-{metrics['mejora_wmape_pts']:.2f} pts vs Baseline",
    delta_color="normal",
)
c2.metric(
    "Demanda Semanal Proy.",
    f"{inv['demanda_semanal_proj']:,.0f} unid",
    delta=f"MAE: ±{metrics['mae_unid']:.1f} unid",
    delta_color="off",
)
c3.metric(
    "Stock de Seguridad",
    f"{inv['safety_stock_unid']:,} unid",
    delta=service_level.split(" ")[0],
    delta_color="off",
)
c4.metric(
    "Punto de Reorden (ROP)",
    f"{inv['rop_unid']:,} unid",
    delta=f"Cubre {inv['lead_time_semanas']} sem + buffer",
    delta_color="off",
)
c5.metric(
    "Capital Liberado Est.",
    f"S/ {inv['capital_liberado_pen']:,.2f}",
    delta=f"+S/ {inv['margen_protegido_mensual_pen']:,.0f} margen protegido",
)

st.divider()

# --- PESTAÑAS ANALÍTICAS ---
tab1, tab2, tab3 = st.tabs([
    "📈 Pronóstico de Demanda (What-If)",
    "🎯 Validación Backtesting (12 Semanas)",
    "📋 Plan de Compras & Exportación",
])

with tab1:
    hist_recent = hist_df.tail(36)
    fig = go.Figure()

    # Serie histórica reciente
    fig.add_trace(go.Scatter(
        x=hist_recent["fecha_semana"],
        y=hist_recent["unidades_vendidas"],
        mode="lines+markers",
        name="Ventas Históricas Reales",
        line=dict(color="#1f77b4", width=2.5),
        marker=dict(size=5),
    ))

    # Banda de confianza superior e inferior
    fig.add_trace(go.Scatter(
        x=pd.concat([fc_df["fecha_semana"], fc_df["fecha_semana"][::-1]]),
        y=pd.concat([fc_df["limite_superior_unid"], fc_df["limite_inferior_unid"][::-1]]),
        fill="toself",
        fillcolor="rgba(255, 127, 14, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="Intervalo Confianza 95%",
    ))

    # Línea de pronóstico
    fig.add_trace(go.Scatter(
        x=fc_df["fecha_semana"],
        y=fc_df["pronostico_unid"],
        mode="lines+markers",
        name=f"Pronóstico ({result['model_name']})",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
        marker=dict(size=7),
    ))

    # Destacar semanas con promoción simulada
    promo_pts = fc_df[fc_df["en_promocion"] == 1]
    if not promo_pts.empty:
        fig.add_trace(go.Scatter(
            x=promo_pts["fecha_semana"],
            y=promo_pts["pronostico_unid"],
            mode="markers",
            name="Semana con Promoción Simulada",
            marker=dict(color="#d62728", size=12, symbol="star"),
        ))

    # Línea horizontal de Punto de Reorden (ROP)
    fig.add_hline(
        y=inv["rop_unid"],
        line_dash="dot",
        line_color="#2ca02c",
        annotation_text=f"Punto de Reorden (ROP): {inv['rop_unid']} unid",
        annotation_position="top left",
    )

    fig.update_layout(
        title=f"Proyección Semanal de Unidades — {meta['producto']} ({meta['tienda']})",
        xaxis_title="Fecha Semana",
        yaxis_title="Unidades",
        hovermode="x unified",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"**Recomendación Operativa:** Emitir orden de compra automática cada vez que el inventario disponible "
        f"caiga por debajo de **{inv['rop_unid']:,} unidades** (ROP). Este umbral cubre la demanda esperada durante "
        f"el tiempo de entrega ({inv['lead_time_semanas']} semana/s) más un colchón de seguridad de **{inv['safety_stock_unid']:,} unidades** "
        f"para garantizar un nivel de servicio del **{service_level.split(' ')[0]}**."
    )

with tab2:
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(
        x=bt_df["fecha_semana"],
        y=bt_df["unidades_vendidas"],
        mode="lines+markers",
        name="Demanda Real (Test)",
        line=dict(color="#1f77b4", width=3),
    ))
    fig_bt.add_trace(go.Scatter(
        x=bt_df["fecha_semana"],
        y=bt_df["prediccion_ml"],
        mode="lines+markers",
        name=f"Predicción ML (WMAPE: {metrics['wmape_model']:.2f}%)",
        line=dict(color="#2ca02c", width=2.5, dash="dash"),
    ))
    fig_bt.add_trace(go.Scatter(
        x=bt_df["fecha_semana"],
        y=bt_df["baseline_estatico"],
        mode="lines",
        name=f"Baseline Promedio Móvil (WMAPE: {metrics['wmape_baseline']:.2f}%)",
        line=dict(color="#7f7f7f", width=2, dash="dot"),
    ))
    fig_bt.update_layout(
        title="Auditoría Backtesting: Últimas 12 Semanas Históricas",
        xaxis_title="Semana Evaluada",
        yaxis_title="Unidades Vendidas",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_bt, use_container_width=True)
    st.dataframe(bt_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Detalle Semanal Proyectado y Presupuesto de Reposición")
    display_df = fc_df.copy()
    display_df["en_promocion"] = display_df["en_promocion"].map({1: "Sí (Promo)", 0: "No"})
    display_df.columns = [
        "Horizonte",
        "Fecha Semana",
        "Campaña Promo",
        "Pronóstico (Unid)",
        "Límite Inf. 95%",
        "Límite Sup. 95%",
        "Ingreso Proy. (S/)",
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar Plan de Demanda (CSV)",
        data=csv_bytes,
        file_name=f"plan_demanda_{tienda_sel}_{sku_sel}.csv",
        mime="text/csv",
    )