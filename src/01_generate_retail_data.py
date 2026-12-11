import os
import numpy as np
import pandas as pd


def generate_retail_dataset(output_path: str = "data/ventas_retail_peru.csv", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tiendas = [
        {"tienda_id": "T01", "tienda": "Lima - MegaPlaza Norte", "region": "Lima", "factor_tienda": 1.35},
        {"tienda_id": "T02", "tienda": "Lima - Miraflores Prime", "region": "Lima", "factor_tienda": 1.20},
        {"tienda_id": "T03", "tienda": "Arequipa - Cayma", "region": "Sur", "factor_tienda": 0.95},
        {"tienda_id": "T04", "tienda": "Trujillo - Mall Plaza", "region": "Norte", "factor_tienda": 0.90},
        {"tienda_id": "T05", "tienda": "Cusco - Real Plaza", "region": "Sur", "factor_tienda": 0.80},
    ]

    productos = [
        {"sku": "SKU-101", "producto": "Aceite Vegetal Premium 1L", "categoria": "Abarrotes", "demanda_base": 420, "precio_pen": 11.50, "costo_pen": 8.40, "lead_time_sem": 1},
        {"tienda_id": None, "sku": "SKU-102", "producto": "Arroz Extra Costeño 5kg", "categoria": "Abarrotes", "demanda_base": 360, "precio_pen": 22.90, "costo_pen": 17.20, "lead_time_sem": 1},
        {"sku": "SKU-103", "producto": "Leche Evaporada Pack x6", "categoria": "Lácteos", "demanda_base": 510, "precio_pen": 24.50, "costo_pen": 18.90, "lead_time_sem": 1},
        {"sku": "SKU-104", "producto": "Detergente Industrial 4kg", "categoria": "Limpieza", "demanda_base": 190, "precio_pen": 34.00, "costo_pen": 24.50, "lead_time_sem": 2},
        {"sku": "SKU-105", "producto": "Café Tostado Molido 250g", "categoria": "Desayunos", "demanda_base": 145, "precio_pen": 18.90, "costo_pen": 12.60, "lead_time_sem": 2},
        {"sku": "SKU-106", "producto": "Panetón Tradicional Caja 900g", "categoria": "Estacional", "demanda_base": 65, "precio_pen": 26.90, "costo_pen": 18.50, "lead_time_sem": 2},
        {"sku": "SKU-107", "producto": "Bebida Isotónica Pack x6", "categoria": "Bebidas", "demanda_base": 280, "precio_pen": 16.50, "costo_pen": 11.20, "lead_time_sem": 1},
        {"sku": "SKU-108", "producto": "Conserva Filete Atún 170g", "categoria": "Conservas", "demanda_base": 310, "precio_pen": 6.80, "costo_pen": 4.70, "lead_time_sem": 1},
    ]

    # 104 semanas (2 años cerrados hasta diciembre 2026)
    fechas = pd.date_range(end="2026-12-06", periods=104, freq="W-SUN")
    records = []

    for tienda in tiendas:
        for prod in productos:
            for idx, fecha in enumerate(fechas):
                mes = fecha.month
                semana_anio = int(fecha.isocalendar().week)

                # Tendencia de crecimiento orgánico anual (~6%)
                tendencia = 1.0 + 0.06 * (idx / 104.0)

                # Estacionalidad comercial Perú
                estacionalidad = 1.0
                if prod["sku"] == "SKU-106":  # Panetón: pico fuerte en noviembre y diciembre
                    if mes == 12:
                        estacionalidad = 5.8
                    elif mes == 11:
                        estacionalidad = 2.9
                    elif mes == 7:
                        estacionalidad = 1.6
                    else:
                        estacionalidad = 0.25
                elif prod["sku"] == "SKU-107":  # Bebidas: verano (ene-mar)
                    estacionalidad = 1.35 if mes in (1, 2, 3) else (0.85 if mes in (6, 7, 8) else 1.0)
                else:
                    if mes == 12:
                        estacionalidad = 1.28  # Campaña navideña
                    elif mes == 7:
                        estacionalidad = 1.20  # Fiestas Patrias / Gratificaciones
                    elif mes == 3:
                        estacionalidad = 1.10  # Campaña escolar

                # Promociones aleatorias (~15% de las semanas)
                en_promocion = int(rng.random() < 0.15)
                efecto_promo = 1.24 if en_promocion else 1.0

                demanda_esperada = (
                    prod["demanda_base"]
                    * tienda["factor_tienda"]
                    * tendencia
                    * estacionalidad
                    * efecto_promo
                )

                ruido = rng.normal(0, demanda_esperada * 0.08)
                unidades_vendidas = max(5, int(round(demanda_esperada + ruido)))

                # Simular stock inicial y quiebres ocasionales (~6% de semanas)
                quiebre_stock = int(rng.random() < 0.06)
                if quiebre_stock:
                    demanda_real = unidades_vendidas
                    unidades_vendidas = int(round(demanda_real * rng.uniform(0.65, 0.85)))
                    venta_perdida_unid = demanda_real - unidades_vendidas
                else:
                    venta_perdida_unid = 0

                ingresos_pen = round(unidades_vendidas * prod["precio_pen"], 2)
                costo_total_pen = round(unidades_vendidas * prod["costo_pen"], 2)

                records.append({
                    "fecha_semana": fecha.strftime("%Y-%m-%d"),
                    "anio": fecha.year,
                    "mes": mes,
                    "semana_anio": semana_anio,
                    "tienda_id": tienda["tienda_id"],
                    "tienda": tienda["tienda"],
                    "region": tienda["region"],
                    "sku": prod["sku"],
                    "producto": prod["producto"],
                    "categoria": prod["categoria"],
                    "precio_unitario_pen": prod["precio_pen"],
                    "costo_unitario_pen": prod["costo_pen"],
                    "lead_time_semanas": prod["lead_time_sem"],
                    "en_promocion": en_promocion,
                    "unidades_vendidas": unidades_vendidas,
                    "venta_perdida_unid": venta_perdida_unid,
                    "ingresos_pen": ingresos_pen,
                    "margen_bruto_pen": round(ingresos_pen - costo_total_pen, 2),
                })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    df_ventas = generate_retail_dataset()
    print(f"Dataset generado exitosamente: {len(df_ventas):,} registros")
    print(f"Rango temporal: {df_ventas['fecha_semana'].min()} -> {df_ventas['fecha_semana'].max()}")
    print(f"Ingresos totales simulados: S/ {df_ventas['ingresos_pen'].sum():,.2f}")
    print("\nMuestra de ventas (Panetón en diciembre vs mes regular):")
    muestra = df_ventas[(df_ventas["tienda_id"] == "T01") & (df_ventas["sku"] == "SKU-106")].tail(6)
    print(muestra[["fecha_semana", "unidades_vendidas", "en_promocion", "ingresos_pen"]].to_string(index=False))