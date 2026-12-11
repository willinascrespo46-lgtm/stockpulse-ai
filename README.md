# StockPulse AI — Demand Forecasting & Inventory Optimization

Sistema analítico de **Series de Tiempo y Optimización de Inventarios** diseñado para el sector retail peruano. Pronostica la demanda semanal por sede y SKU, evalúa escenarios promocionales (*What-If*) y calcula políticas óptimas de reposición (**Stock de Seguridad** y **Punto de Reorden**) cuantificando el impacto financiero en soles (PEN).

## Stack Técnico
* **Lenguajes y Datos:** Python, Pandas, NumPy
* **Machine Learning:** LightGBM, Scikit-Learn (Gradient Boosting, Series de Tiempo, Backtesting WMAPE/MAE)
* **Visualización y Despliegue:** Plotly, Streamlit

## Ejecución Local
```bash
pip install -r requirements.txt
python src/01_generate_retail_data.py
python -m streamlit run app.py