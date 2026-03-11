# =============================================================================
# analisis_series_tiempo.R
# Análisis Completo de Series de Tiempo — R
# =============================================================================
# CÓMO EJECUTAR (con R instalado):
#   Rscript analisis_series_tiempo.R
#   O desde RStudio: source("analisis_series_tiempo.R")
#
# PAQUETES NECESARIOS (instalar una vez):
#   install.packages(c("forecast","tseries","ggplot2","readr","dplyr",
#                      "gridExtra","lmtest","rugarch","vars","urca"))
#
# ROL LABORAL: Este es el script que usarías en un banco o fintech para
# el análisis oficial de series temporales — R es el estándar en la industria
# para econometría de series de tiempo.
# =============================================================================

# ── Cargar librerías ──────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(forecast)    # auto.arima, Arima, ets
  library(tseries)     # adf.test, kpss.test, jarque.bera.test
  library(ggplot2)     # visualizaciones
  library(readr)       # read_csv
  library(dplyr)       # manipulación de datos
  library(gridExtra)   # combinar gráficas
  library(lmtest)      # bgtest (Breusch-Godfrey), bptest (Breusch-Pagan)
  library(rugarch)     # modelos GARCH profesionales
  library(vars)        # VAR (Vector Autoregression)
  library(urca)        # Johansen cointegration test
})

cat("=============================================================\n")
cat("  ANÁLISIS ECONOMÉTRICO DE SERIES DE TIEMPO — R\n")
cat("  Matemática Algorítmica · IPN ESFM\n")
cat("=============================================================\n\n")

# ── Cargar datos ──────────────────────────────────────────────────────────────
DATA_DIR <- "../data/"

inf  <- read_csv(paste0(DATA_DIR, "inflacion.csv"),    show_col_types = FALSE)
tc   <- read_csv(paste0(DATA_DIR, "tipo_cambio.csv"),  show_col_types = FALSE)
tasa <- read_csv(paste0(DATA_DIR, "tasa_interes.csv"), show_col_types = FALSE)
ven  <- read_csv(paste0(DATA_DIR, "ventas.csv"),       show_col_types = FALSE)
pib  <- read_csv(paste0(DATA_DIR, "pib.csv"),          show_col_types = FALSE)

# Convertir a series de tiempo
ts_inf  <- ts(inf$inf_mensual,  start = c(2015, 1), frequency = 12)
ts_tc   <- ts(tc$tc_mxn,        start = c(2015, 1), frequency = 12)
ts_ven  <- ts(ven$ventas,       start = c(2015, 1), frequency = 12)
ts_tasa <- ts(tasa$tasa_mex,    start = c(2015, 1), frequency = 12)
ts_pib  <- ts(pib$pib,          start = c(2015, 1), frequency = 4)

cat("[1/7] Tests de Raíz Unitaria\n")
cat("─────────────────────────────────────────────────────────────\n")

# ADF test para cada serie
for (nombre in c("Inflación", "Tipo Cambio", "Tasa", "Ventas")) {
  serie <- switch(nombre,
    "Inflación"   = ts_inf,
    "Tipo Cambio" = ts_tc,
    "Tasa"        = ts_tasa,
    "Ventas"      = ts_ven
  )
  result <- adf.test(serie)
  kpss_r <- kpss.test(serie)
  cat(sprintf("  %-15s  ADF: tau=%.3f p=%.4f | KPSS: stat=%.3f p=%.4f\n",
              nombre,
              result$statistic, result$p.value,
              kpss_r$statistic, kpss_r$p.value))
}

# ── ARIMA ─────────────────────────────────────────────────────────────────────
cat("\n[2/7] Selección Automática ARIMA (auto.arima)\n")
cat("─────────────────────────────────────────────────────────────\n")

# auto.arima usa AIC/BIC para seleccionar p, d, q automáticamente
modelo_inf  <- auto.arima(ts_inf,  ic = "aic", stepwise = FALSE,
                           approximation = FALSE, trace = FALSE)
modelo_ven  <- auto.arima(ts_ven,  ic = "aic", stepwise = FALSE,
                           approximation = FALSE, trace = FALSE)
modelo_tc   <- auto.arima(diff(log(ts_tc)), ic = "aic", trace = FALSE)

cat(sprintf("  Inflación → %s   AIC=%.1f\n",
            paste0("ARIMA(", paste(arimaorder(modelo_inf), collapse=","), ")"),
            modelo_inf$aic))
cat(sprintf("  Ventas    → %s   AIC=%.1f\n",
            paste0("ARIMA(", paste(arimaorder(modelo_ven), collapse=","), ")"),
            modelo_ven$aic))
cat(sprintf("  ΔlogTC    → %s   AIC=%.1f\n",
            paste0("ARIMA(", paste(arimaorder(modelo_tc), collapse=","), ")"),
            modelo_tc$aic))

# Pronósticos
fcast_inf <- forecast(modelo_inf, h = 12, level = c(80, 95))
fcast_ven <- forecast(modelo_ven, h = 12, level = c(80, 95))

cat("\n  Pronóstico inflación (próximos 6 meses):\n")
cat(sprintf("  %s\n",
    paste(round(fcast_inf$mean[1:6], 4), collapse = "  ")))

# ── Diagnósticos de residuales ─────────────────────────────────────────────
cat("\n[3/7] Diagnósticos de Residuales ARIMA\n")
cat("─────────────────────────────────────────────────────────────\n")

# Ljung-Box: H0 = sin autocorrelación en residuales
lb_inf <- Box.test(residuals(modelo_inf), lag = 12, type = "Ljung-Box")
lb_ven <- Box.test(residuals(modelo_ven), lag = 12, type = "Ljung-Box")
jb_inf <- jarque.bera.test(residuals(modelo_inf))
jb_ven <- jarque.bera.test(residuals(modelo_ven))

cat(sprintf("  Inflación  Ljung-Box(12): p=%.4f  JB: p=%.4f\n",
            lb_inf$p.value, jb_inf$p.value))
cat(sprintf("  Ventas     Ljung-Box(12): p=%.4f  JB: p=%.4f\n",
            lb_ven$p.value, jb_ven$p.value))

# ── GARCH ─────────────────────────────────────────────────────────────────────
cat("\n[4/7] Modelo GARCH(1,1) — Tipo de Cambio (rugarch)\n")
cat("─────────────────────────────────────────────────────────────\n")

ret_tc <- diff(log(tc$tc_mxn))
spec_garch <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model     = list(armaOrder = c(1, 0), include.mean = TRUE),
  distribution.model = "norm"
)
fit_garch <- ugarchfit(spec = spec_garch, data = ret_tc, solver = "hybrid")

coefs <- coef(fit_garch)
cat(sprintf("  mu=%.6f  ar1=%.4f  omega=%.2e  alpha=%.4f  beta=%.4f\n",
            coefs["mu"], coefs["ar1"], coefs["omega"],
            coefs["alpha1"], coefs["beta1"]))
cat(sprintf("  alpha+beta = %.4f  (persistencia de volatilidad)\n",
            coefs["alpha1"] + coefs["beta1"]))
cat(sprintf("  AIC=%.3f  BIC=%.3f\n",
            infocriteria(fit_garch)["Akaike",],
            infocriteria(fit_garch)["Bayes",]))

# Pronóstico de volatilidad
vol_forecast <- ugarchforecast(fit_garch, n.ahead = 12)
cat("\n  Volatilidad pronosticada (próximos 6 meses):\n")
cat(sprintf("  %s\n",
    paste(round(sigma(vol_forecast)[1:6]*100, 3), collapse = "  ")))

# ── REGRESIÓN LINEAL ──────────────────────────────────────────────────────────
cat("\n[5/7] Regresión Lineal Múltiple con Tests Econométricos\n")
cat("─────────────────────────────────────────────────────────────\n")

df_reg <- data.frame(
  inf     = inf$inf_mensual[-1],
  inf_lag = inf$inf_mensual[-nrow(inf)],
  tc_ret  = c(NA, diff(log(tc$tc_mxn)))[-1],
  tasa    = tasa$tasa_mex[-1]
)

modelo_ols <- lm(inf ~ inf_lag + tc_ret + tasa, data = df_reg)
cat(capture.output(summary(modelo_ols))[1:20], sep = "\n")

# Tests econométricos
bg   <- bgtest(modelo_ols, order = 4)    # Breusch-Godfrey autocorrelación
bp   <- bptest(modelo_ols)               # Breusch-Pagan heterocedasticidad

cat(sprintf("\n  Breusch-Godfrey (autocorr): stat=%.4f  p=%.4f\n",
            bg$statistic, bg$p.value))
cat(sprintf("  Breusch-Pagan  (heteroc.):  stat=%.4f  p=%.4f\n",
            bp$statistic, bp$p.value))

# ── VAR (Vector Autoregression) ────────────────────────────────────────────
cat("\n[6/7] Modelo VAR — Inflación + Tasa de Interés\n")
cat("─────────────────────────────────────────────────────────────\n")

df_var <- data.frame(
  inf  = diff(inf$inf_mensual),
  tasa = diff(tasa$tasa_mex)
)

# Selección de orden por AIC
var_sel <- VARselect(df_var, lag.max = 8, type = "const")
p_opt   <- var_sel$selection["AIC(n)"]
cat(sprintf("  Orden óptimo por AIC: VAR(%d)\n", p_opt))

modelo_var <- VAR(df_var, p = p_opt, type = "const")
cat(sprintf("  AIC del modelo: %.4f\n", AIC(modelo_var)))

# Causalidad de Granger: ¿la tasa causa (en el sentido de Granger) la inflación?
granger_res <- causality(modelo_var, cause = "tasa")
cat(sprintf("  Causalidad Granger (tasa → inf): p=%.4f\n",
            granger_res$Granger$p.value))

# Impulso-respuesta
irf_res <- irf(modelo_var, impulse = "tasa", response = "inf",
               n.ahead = 12, boot = TRUE, runs = 200)
cat(sprintf("  IRF máx. impacto en t=1: %.6f\n",
            max(abs(irf_res$irf$tasa))))

# ── COINTEGRACIÓN DE JOHANSEN ─────────────────────────────────────────────
cat("\n[7/7] Test de Cointegración de Johansen (Tasa MX vs Fed)\n")
cat("─────────────────────────────────────────────────────────────\n")

df_coint <- data.frame(
  tasa_mex = tasa$tasa_mex,
  tasa_fed = tasa$tasa_fed
)

joh_test <- ca.jo(df_coint, type = "trace", ecdet = "const", K = 2)
summary_joh <- summary(joh_test)
cat("  Estadísticos traza:\n")
print(summary_joh@teststat)
cat("  Valores críticos (5%):\n")
print(summary_joh@cval[,2])

if (summary_joh@teststat[2] > summary_joh@cval[2, 2]) {
  cat("  → Series COINTEGRADAS (r ≥ 1) al 5%\n")
} else {
  cat("  → No se rechaza r = 0 al 5%\n")
}

# ── GUARDAR RESULTADOS ────────────────────────────────────────────────────────
cat("\n=============================================================\n")
cat("  GUARDANDO RESULTADOS\n")
cat("=============================================================\n")

# Pronósticos a CSV
df_fcast <- data.frame(
  horizonte = 1:12,
  inf_pron  = as.numeric(fcast_inf$mean),
  inf_lo95  = as.numeric(fcast_inf$lower[,"95%"]),
  inf_hi95  = as.numeric(fcast_inf$upper[,"95%"]),
  ven_pron  = as.numeric(fcast_ven$mean),
  ven_lo95  = as.numeric(fcast_ven$lower[,"95%"]),
  ven_hi95  = as.numeric(fcast_ven$upper[,"95%"])
)
write.csv(df_fcast, "../output/pronosticos_R.csv", row.names = FALSE)
cat("  → ../output/pronosticos_R.csv\n")

# Coeficientes del VAR
write.csv(coef(modelo_var)$inf,  "../output/var_coefs_inf.csv")
write.csv(coef(modelo_var)$tasa, "../output/var_coefs_tasa.csv")

# Gráficas
png("../output/R_diagnosticos_arima.png", width=1400, height=800, res=120)
par(mfrow = c(2, 3), bg = "#0d1a2e", col.main = "#00d4ff",
    col.lab = "#c8d8ea", col.axis = "#4a6a8a", fg = "#1a3050")
plot(modelo_inf)
dev.off()

png("../output/R_pronostico_ventas.png", width=1200, height=500, res=120)
par(bg = "#0d1a2e", col.main = "#00d4ff", col.lab = "#c8d8ea",
    col.axis = "#4a6a8a", fg = "#1a3050")
plot(fcast_ven, main = "Pronóstico ARIMA — Ventas Minoristas",
     col = "#00d4ff", fcol = "#ffc53d", shadecols = c("#ffc53d33","#ffc53d55"))
dev.off()

png("../output/R_irf_var.png", width=1000, height=500, res=120)
par(bg = "#0d1a2e", col.main = "#00d4ff", col.lab = "#c8d8ea",
    col.axis = "#4a6a8a", fg = "#1a3050")
plot(irf_res, main = "Función Impulso-Respuesta: Tasa → Inflación")
dev.off()

cat("  → ../output/R_*.png (gráficas diagnóstico)\n")
cat("\n  ✅ Análisis en R completado\n")
cat("=============================================================\n")
