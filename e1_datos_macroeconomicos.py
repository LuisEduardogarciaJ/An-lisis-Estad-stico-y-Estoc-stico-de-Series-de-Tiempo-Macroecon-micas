"""
=============================================================================
01_datos_macroeconomicos.py
Simulador de Series de Tiempo Macroeconómicas
=============================================================================
CONTEXTO LABORAL: Analista de riesgo o econometría en banco/fintech/INEGI.
Tarea típica: "Necesito datos del PIB, inflación y tipo de cambio de los
últimos 10 años para ajustar el modelo de proyección trimestral."

Este script genera series sintéticas con propiedades estadísticas REALES:
  - Tendencia estocástica (random walk con drift)
  - Estacionalidad multiplicativa
  - Heterocedasticidad (varianza cambiante en el tiempo → GARCH)
  - Autocorrelación AR/MA
  - Shocks exógenos (crisis, COVID, etc.)

Todo queda en SQLite + CSV para los scripts posteriores.
=============================================================================
"""

import sqlite3, os, json
import numpy as np
import pandas as pd
from datetime import datetime, date
from dateutil.relativedelta import relativedelta

np.random.seed(2024)

# ── Parámetros de series ──────────────────────────────────────────────────────
N_MESES   = 120   # 10 años de datos mensuales (2015-01 a 2024-12)
START     = date(2015, 1, 1)

def generar_fechas(n: int, freq: str = "M") -> list:
    """Genera n fechas desde START con frecuencia mensual."""
    fechas = []
    d = START
    for _ in range(n):
        fechas.append(d.strftime("%Y-%m-%d"))
        if freq == "M":
            d = d + relativedelta(months=1)
        elif freq == "Q":
            d = d + relativedelta(months=3)
    return fechas


# ────────────────────────────────────────────────────────────────────────────
# 1. PIB TRIMESTRAL  (proceso ARIMA(1,1,1) + tendencia)
#    ΔY_t = μ + φ·ΔY_{t-1} + ε_t + θ·ε_{t-1}
# ────────────────────────────────────────────────────────────────────────────
def generar_pib(n_trim: int = 40) -> pd.DataFrame:
    """
    ARIMA(1,1,1): el PIB real mexicano crece ~2% anual con recesiones
    COVID simuladas en 2020 (shocks negativos grandes).
    """
    phi   =  0.35   # AR(1)
    theta = -0.20   # MA(1)
    drift =  0.005  # ~2% anual

    y  = np.zeros(n_trim)
    e  = np.random.normal(0, 0.008, n_trim)   # ε_t
    dy = np.zeros(n_trim)

    # Crisis COVID 2020: trimestres 20-21 (2020 Q1-Q2)
    shocks = np.zeros(n_trim)
    shocks[20] = -0.18   # -18% en Q2 2020
    shocks[21] =  0.10   # rebote Q3 2020

    dy[0] = drift + e[0]
    for t in range(1, n_trim):
        dy[t] = drift + phi*dy[t-1] + e[t] + theta*e[t-1] + shocks[t]

    y[0] = 25_000.0   # MXN miles de millones, base
    for t in range(1, n_trim):
        y[t] = y[t-1] * (1 + dy[t])

    fechas_q = []
    d = date(2015, 1, 1)
    for _ in range(n_trim):
        fechas_q.append(d.strftime("%Y-%m-%d"))
        d = d + relativedelta(months=3)

    return pd.DataFrame({
        "fecha":     fechas_q,
        "pib":       np.round(y, 2),
        "var_pib":   np.round(dy * 100, 4),    # variación % trimestral
        "shock":     shocks,
    })


# ────────────────────────────────────────────────────────────────────────────
# 2. INFLACIÓN MENSUAL  (proceso AR(2) + estacionalidad)
#    π_t = μ + φ₁·π_{t-1} + φ₂·π_{t-2} + s_t + ε_t
# ────────────────────────────────────────────────────────────────────────────
def generar_inflacion(n: int = N_MESES) -> pd.DataFrame:
    """
    Proceso AR(2) estacionario con patrón estacional anual (Navidad/verano).
    Inflación promedio ~4% anual (0.33% mensual).
    """
    phi1 =  0.65
    phi2 = -0.15
    mu   =  0.0033   # media mensual
    sigma = 0.0015

    # Estacionalidad mensual (efectos de fin de año y verano)
    S = np.array([0.001, -0.001, 0.000, 0.000, 0.001, 0.000,
                  0.001,  0.001, 0.001, 0.001, 0.002, 0.003])

    pi = np.zeros(n)
    e  = np.random.normal(0, sigma, n)

    pi[0] = mu + e[0]
    pi[1] = mu + phi1*pi[0] + e[1]

    for t in range(2, n):
        mes_idx = (t) % 12
        pi[t] = mu + phi1*pi[t-1] + phi2*pi[t-2] + S[mes_idx] + e[t]

    # Nivel de precios acumulado (índice base 100)
    nivel = 100.0 * np.cumprod(1 + pi)

    # Inflación anual (rolling 12 meses)
    inf_anual = np.full(n, np.nan)
    for t in range(12, n):
        inf_anual[t] = (nivel[t] / nivel[t-12] - 1) * 100

    return pd.DataFrame({
        "fecha":        generar_fechas(n),
        "inf_mensual":  np.round(pi * 100, 4),
        "nivel_precios":np.round(nivel, 4),
        "inf_anual":    np.round(inf_anual, 4),
    })


# ────────────────────────────────────────────────────────────────────────────
# 3. TIPO DE CAMBIO MXN/USD  (GBM + GARCH(1,1) de varianza)
#    S_t = S_{t-1}·exp(μ + σ_t·Z_t)
#    σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
# ────────────────────────────────────────────────────────────────────────────
def generar_tipo_cambio(n: int = N_MESES) -> pd.DataFrame:
    """
    GBM con varianza GARCH(1,1) — el TC real tiene clusters de volatilidad.
    Parámetros calibrados para MXN/USD ≈ 17–22.
    """
    mu   =  0.0003   # drift mensual (depreciación leve)
    omega = 1.5e-5
    alpha = 0.12     # ε² (efecto ARCH)
    beta  = 0.82     # σ² rezagada (efecto GARCH)

    S0    = 17.50    # tipo de cambio inicial
    sigma2 = np.zeros(n)
    ret    = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)   # varianza incondicional

    Z = np.random.standard_normal(n)

    # Shocks: elecciones 2018, COVID 2020, elecciones 2024
    shock_vol = {14: 4.0, 20: 6.0, 21: 3.5, 108: 2.5}

    for t in range(1, n):
        sv     = shock_vol.get(t, 1.0)
        eps_prev = ret[t-1]
        sigma2[t] = omega + alpha*eps_prev**2 + beta*sigma2[t-1]
        ret[t]    = mu + np.sqrt(sigma2[t]) * Z[t] * sv

    S = S0 * np.exp(np.cumsum(ret))

    return pd.DataFrame({
        "fecha":    generar_fechas(n),
        "tc_mxn":   np.round(S, 4),
        "ret_log":  np.round(ret, 6),
        "vol_garch":np.round(np.sqrt(sigma2) * 100, 4),   # % mensual
    })


# ────────────────────────────────────────────────────────────────────────────
# 4. TASA DE INTERÉS (proceso mean-reverting Ornstein-Uhlenbeck)
#    dr_t = κ(θ - r_t)dt + σ·dW_t   (modelo de Vasicek)
# ────────────────────────────────────────────────────────────────────────────
def generar_tasa_interes(n: int = N_MESES) -> pd.DataFrame:
    """
    Tasa de fondeo Banxico modelada con Vasicek:
    dr_t = κ(θ - r_t)Δt + σ√Δt·Z_t
    κ = velocidad de reversión, θ = nivel de largo plazo
    """
    kappa = 0.15     # velocidad de reversión a la media
    theta = 0.065    # nivel de largo plazo (~6.5%)
    sigma = 0.008    # volatilidad
    r0    = 0.045    # tasa inicial 2015: 4.5%
    dt    = 1/12     # mensual

    r  = np.zeros(n)
    r[0] = r0
    Z  = np.random.standard_normal(n)

    # Ciclo de alza 2021-2023 (simulado con shock al nivel largo plazo)
    theta_t = np.full(n, theta)
    for t in range(72, 96):
        theta_t[t] = 0.115   # Banxico subió a ~11.25%
    for t in range(96, n):
        theta_t[t] = 0.100   # bajando

    for t in range(1, n):
        r[t] = r[t-1] + kappa*(theta_t[t] - r[t-1])*dt + sigma*np.sqrt(dt)*Z[t]
        r[t] = max(r[t], 0.001)

    # Spread (diferencial con tasa libre de riesgo EE.UU. ~Fed Funds)
    fed_base  = np.linspace(0.0025, 0.055, n) + np.random.normal(0, 0.003, n)
    spread    = r - fed_base

    return pd.DataFrame({
        "fecha":    generar_fechas(n),
        "tasa_mex": np.round(r * 100, 4),
        "tasa_fed": np.round(fed_base * 100, 4),
        "spread":   np.round(spread * 100, 4),
    })


# ────────────────────────────────────────────────────────────────────────────
# 5. VENTAS MINORISTAS (AR(1) + estacionalidad + tendencia lineal)
#    Útil para modelos de regresión y ARIMA con componentes exógenas
# ────────────────────────────────────────────────────────────────────────────
def generar_ventas(n: int = N_MESES) -> pd.DataFrame:
    """
    Serie de ventas con:
    - Tendencia lineal +0.2% mensual
    - Estacionalidad fuerte en diciembre y julio
    - Proceso AR(1) en el residual
    """
    tendencia = np.linspace(100.0, 124.0, n)
    S         = np.array([0.95,0.97,1.02,1.01,1.00,1.01,
                           1.04,0.99,1.00,1.00,1.01,1.20]) - 1
    estac     = np.array([S[t % 12] for t in range(n)])

    phi   = 0.45
    sigma = 0.025
    ruido = np.zeros(n)
    e     = np.random.normal(0, sigma, n)
    ruido[0] = e[0]
    for t in range(1, n):
        ruido[t] = phi*ruido[t-1] + e[t]

    ventas = tendencia * (1 + estac) * (1 + ruido)

    # COVID: caída brutal Mar-Jun 2020
    for i, t in enumerate(range(63, 67)):
        ventas[t] *= (0.55 + 0.12*i)

    return pd.DataFrame({
        "fecha":    generar_fechas(n),
        "ventas":   np.round(ventas, 2),
        "tendencia":np.round(tendencia, 2),
        "idx_estac":np.round(1 + estac, 4),
    })


# ── GUARDAR TODO ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("../data", exist_ok=True)
    os.makedirs("../output", exist_ok=True)

    print("=" * 62)
    print("  GENERADOR DE SERIES ESTOCÁSTICAS MACROECONÓMICAS")
    print("=" * 62)

    print("\n[1/6] PIB trimestral      (ARIMA(1,1,1) + shocks exógenos)...")
    df_pib  = generar_pib(40)

    print("[2/6] Inflación mensual   (AR(2) + estacionalidad)...")
    df_inf  = generar_inflacion()

    print("[3/6] Tipo de cambio      (GBM + GARCH(1,1))...")
    df_tc   = generar_tipo_cambio()

    print("[4/6] Tasa de interés     (Vasicek mean-reverting)...")
    df_tasa = generar_tasa_interes()

    print("[5/6] Ventas minoristas   (AR(1) + tendencia + estacionalidad)...")
    df_ven  = generar_ventas()

    print("[6/6] Guardando en SQLite + CSV...")

    # SQLite
    DB = "../data/series_estocasticas.db"
    conn = sqlite3.connect(DB)
    df_pib.to_sql ("pib_trimestral",   conn, if_exists="replace", index=False)
    df_inf.to_sql ("inflacion",        conn, if_exists="replace", index=False)
    df_tc.to_sql  ("tipo_cambio",      conn, if_exists="replace", index=False)
    df_tasa.to_sql("tasa_interes",     conn, if_exists="replace", index=False)
    df_ven.to_sql ("ventas",           conn, if_exists="replace", index=False)

    # Merge mensual (para regresión multivariada)
    df_mens = df_inf.merge(df_tc,   on="fecha", suffixes=("","_tc"))
    df_mens = df_mens.merge(df_tasa, on="fecha", suffixes=("","_t"))
    df_mens = df_mens.merge(df_ven,  on="fecha", suffixes=("","_v"))
    df_mens.to_sql("datos_mensuales", conn, if_exists="replace", index=False)
    conn.close()

    # CSVs para R
    df_pib.to_csv ("../data/pib.csv",           index=False)
    df_inf.to_csv ("../data/inflacion.csv",      index=False)
    df_tc.to_csv  ("../data/tipo_cambio.csv",    index=False)
    df_tasa.to_csv("../data/tasa_interes.csv",   index=False)
    df_ven.to_csv ("../data/ventas.csv",         index=False)
    df_mens.to_csv("../data/datos_mensuales.csv",index=False)

    # Metadata JSON (para R y Excel)
    meta = {
        "generado":   datetime.now().isoformat(),
        "periodo":    "2015-01 a 2024-12",
        "frecuencia": "mensual (excepto PIB: trimestral)",
        "series": {
            "pib":         {"modelo":"ARIMA(1,1,1)", "n":40, "unidad":"MXN miles de millones"},
            "inflacion":   {"modelo":"AR(2)+estacionalidad", "n":N_MESES, "unidad":"% mensual"},
            "tipo_cambio": {"modelo":"GBM+GARCH(1,1)", "n":N_MESES, "unidad":"MXN/USD"},
            "tasa":        {"modelo":"Vasicek", "n":N_MESES, "unidad":"% anual"},
            "ventas":      {"modelo":"AR(1)+tendencia+estac", "n":N_MESES, "unidad":"índice base 100"},
        }
    }
    with open("../data/metadata.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n{'─'*62}")
    print(f"  ✅ 5 series generadas")
    print(f"  DB:  ../data/series_estocasticas.db")
    print(f"  CSV: ../data/*.csv  (para R)")
    print(f"\n  PROPIEDADES ESTADÍSTICAS EMBEBIDAS:")
    print(f"  PIB:         ARIMA(1,1,1), φ=0.35, θ=-0.20")
    print(f"  Inflación:   AR(2), φ₁=0.65, φ₂=-0.15, + estacionalidad")
    print(f"  Tipo cambio: GARCH(1,1), α=0.12, β=0.82")
    print(f"  Tasa interés:Vasicek, κ=0.15, θ=6.5%")
    print(f"  Ventas:      AR(1), φ=0.45, + tendencia + estacionalidad")
    print(f"{'─'*62}\n")

    return df_inf, df_tc, df_tasa, df_ven, df_pib


if __name__ == "__main__":
    from dateutil.relativedelta import relativedelta
    main()
