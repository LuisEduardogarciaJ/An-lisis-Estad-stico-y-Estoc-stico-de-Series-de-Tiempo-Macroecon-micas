# 📊 Análisis Estadístico y Estocástico de Series Macroeconómicas

**Proyecto de portafolio · Matemática Algorítmica · IPN ESFM**

> *"Proyecto que replicamos lo que hace un analista cuantitativo o econometrista
> en su primera semana de trabajo: modelar series de tiempo, estimar parámetros
> y generar reportes automáticos."*

---

## 🎯 ¿Qué demuestra este proyecto?

| Materia | Técnica implementada | Dónde |
|---|---|---|
| **Procesos Estocásticos** | GBM, Ornstein-Uhlenbeck (Vasicek), Random Walk | `01_datos.py` |
| **Series de Tiempo** | ARIMA(p,d,q), ACF, PACF, Yule-Walker | `02_analisis.py` |
| **Econometría** | MCO, tests t/F/DW/White/JB, regresión múltiple | `02_analisis.py`, Excel |
| **Volatilidad** | GARCH(1,1) QMLE, Expected Shortfall | `02_analisis.py` |
| **Estadística No Param.** | Bootstrap, IC percentil | `02_analisis.py` |
| **Álgebra Lineal** | β̂ = (XᵀX)⁻¹Xᵀy, descomposición espectral | `02_analisis.py` |
| **Optimización** | MV por L-BFGS-B, CSS para ARIMA | `02_analisis.py` |
| **R** | auto.arima, rugarch, vars, cointegración Johansen | `R/analisis.R` |
| **Excel** | Fórmulas dinámicas, 6 hojas, gráficas integradas | `.xlsx` |

---

## 📁 Estructura del Proyecto

```
estoc/
├── src/
│   ├── 01_datos_macroeconomicos.py     ← Generador de series (GBM, AR, Vasicek)
│   ├── 02_analisis_estadistico.py      ← Motor estadístico completo (todo desde cero)
│   ├── 03_excel_modelo_estadistico.py  ← Generador del libro Excel
│   └── 04_pipeline_completo.py         ← Automatización del pipeline
├── R/
│   └── analisis_series_tiempo.R        ← Análisis en R (auto.arima, GARCH, VAR)
├── data/
│   ├── series_estocasticas.db          ← SQLite con 5 series
│   ├── inflacion.csv                   ← Para R
│   ├── tipo_cambio.csv                 ← Para R
│   ├── tasa_interes.csv                ← Para R
│   ├── ventas.csv                      ← Para R
│   └── pib.csv                         ← Para R
└── output/
    ├── Modelo_Econometrico_Series_Tiempo.xlsx  ← Libro Excel completo
    ├── dashboard_estadistico.png               ← Dashboard 12 paneles
    ├── resultados_estadisticos.json            ← Todos los resultados
    └── R_*.png                                 ← Gráficas de R (si se ejecuta R)
```

---

## 🔬 Modelos Implementados desde Cero

### 1. Series Generadas

| Serie | Proceso Estocástico | Parámetros |
|---|---|---|
| **PIB trimestral** | ARIMA(1,1,1) + shocks exógenos (COVID) | φ=0.35, θ=−0.20 |
| **Inflación mensual** | AR(2) + estacionalidad aditiva | φ₁=0.65, φ₂=−0.15 |
| **Tipo de cambio** | GBM + GARCH(1,1) | α=0.12, β=0.82 |
| **Tasa de interés** | Vasicek (Ornstein-Uhlenbeck) | κ=0.15, θ=6.5%, σ=0.8% |
| **Ventas minoristas** | AR(1) + tendencia + estacionalidad | φ=0.45 |

### 2. Test ADF (Dickey-Fuller Aumentado)
- **H₀**: la serie tiene raíz unitaria
- **Regresión**: ΔY_t = α + βt + γY_{t-1} + Σφᵢ·ΔY_{t-i} + ε_t
- **Selección de rezagos** por criterio AIC
- **Valores críticos** de MacKinnon (1994)

### 3. ARIMA(p,d,q)
- ACF y PACF implementados via **Yule-Walker**
- Selección de orden comparando AIC/BIC para 5 configuraciones
- Estimación por **Conditional Sum of Squares (CSS)**
- Pronóstico con **expansión MA(∞)** para varianza del error
- Intervalos de confianza al 95%: `ŷ ± 1.96·σ_h`

### 4. GARCH(1,1)
- **σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}**
- Estimación **QMLE** (Quasi-Máxima Verosimilitud)
- Verificación de estacionariedad: α + β < 1
- Pronóstico de volatilidad: σ²_{t+h|t} = σ∞² + (α+β)^h·(σ²_t − σ∞²)

### 5. Regresión MCO con tests completos
- **β̂ = (XᵀX)⁻¹Xᵀy** (implementación desde cero con `numpy.linalg`)
- **Tests**: t individual, F global, Durbin-Watson, White, Jarque-Bera
- **IC para coeficientes**: β̂ᵢ ± t_{α/2}·se(β̂ᵢ)

### 6. Descomposición STL
- **Y_t = T_t + S_t + R_t** (aditiva)
- Tendencia por media móvil centrada 2×m
- Factores estacionales por promedio de desviaciones

### 7. Bootstrap
- Remuestreo con reemplazo (B = 2,000 iteraciones)
- IC percentil al 95% para la media de cada serie

---

## 🚀 Cómo ejecutar

```bash
# 1. Instalar dependencias Python
pip install numpy pandas scipy matplotlib openpyxl python-dateutil

# 2. Correr el pipeline completo (datos + análisis + Excel)
cd src/
python3 04_pipeline_completo.py

# 3. Si tienes R instalado:
cd R/
Rscript analisis_series_tiempo.R

# O ejecutar paso a paso:
python3 01_datos_macroeconomicos.py
python3 02_analisis_estadistico.py
python3 03_excel_modelo_estadistico.py
```

---

## 📈 Resultados Obtenidos

```
ADF Tests:
  Inflación mensual:    τ = -7.385  → Estacionaria ✅
  Tipo cambio MXN/USD:  τ = -2.438  → Raíz unitaria (necesita diferenciación)
  Ret. log tipo cambio: τ = -12.296 → Estacionaria ✅

ARIMA — Selección por AIC:
  ARIMA(2,0,0): AIC=-75.6  ← mejor
  ARIMA(2,0,1): AIC=-73.8
  φ₁=0.5059, φ₂=-0.2137

GARCH(1,1) — Tipo de Cambio:
  ω = 3.23e-05  α = 0.3650  β = 0.5618
  α+β = 0.9268  (estacionaridad débil ✅)
  Volatilidad incondicional = 2.102%/mes

Regresión MCO — Inflación:
  R² = 0.274   Adjusted R² = 0.255
  F = 14.47  p(F) = 4.66e-08
  inf_lag1: β=0.474 *** (p<0.001)
  Durbin-Watson = 1.70  → sin autocorrelación severa
  White test: Homocedastica ✅
  Jarque-Bera: Normal ✅
```

---

## 📋 Hoja Excel — Contenido

| Hoja | Contenido | Fórmulas |
|---|---|---|
| **DATOS** | 120 meses × 13 variables + PIB trimestral | — |
| **ESTADISTICAS** | Media, mediana, std, sesgo, curtosis, correlaciones | 80+ fórmulas dinámicas |
| **ARIMA** | Comparación de modelos, parámetros, pronóstico | 20 fórmulas |
| **GARCH** | Vol. condicional histórica + pronóstico | 36 fórmulas |
| **REGRESION** | Coeficientes, IC, tests | 8 fórmulas de IC |
| **PRONOSTICOS** | Consolidado 12 meses con IC y clasificación | 20 fórmulas |

---

## 🛠️ Stack Tecnológico

- **Python 3.12** — numpy, scipy, pandas, matplotlib, openpyxl
- **R** — forecast, tseries, rugarch, vars, urca
- **SQLite** — base de datos de series históricas
- **Excel** — reporte con fórmulas dinámicas y gráficas

---

*Pon aquí tu nombre, LinkedIn, GitHub y correo.*
