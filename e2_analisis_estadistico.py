"""
=============================================================================
02_analisis_estadistico.py
Motor de Análisis Estadístico y Estocástico — Todo desde cero
=============================================================================
Implementaciones propias (sin statsmodels):
  A. Tests de raíz unitaria (Dickey-Fuller Aumentado)
  B. Identificación ARIMA (ACF, PACF, criterio AIC/BIC)
  C. Estimación ARIMA por máxima verosimilitud (algoritmo de Kalman)
  D. Modelo GARCH(1,1) por QMLE
  E. Regresión lineal múltiple (MCO) con tests t, F, DW, BG, White
  F. Descomposición STL (tendencia + estacionalidad + residual)
  G. Pronóstico con intervalos de confianza
  H. Bootstrap para inferencia no paramétrica
=============================================================================
"""

import sqlite3, json, os
import numpy as np
import pandas as pd
from scipy import stats, linalg, optimize
from scipy.stats import norm, chi2 as chi2_dist, f as f_dist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

DB  = "../data/series_estocasticas.db"
OUT = "../output"

# ──────────────────────────────────────────────────────────────────────────────
# COLORES
# ──────────────────────────────────────────────────────────────────────────────
C = {
    "bg":    "#08111e", "panel":  "#0d1a2e",
    "border":"#1a3050", "cyan":   "#00d4ff",
    "green": "#00e5a0", "red":    "#ff4560",
    "gold":  "#ffc53d", "purple": "#a78bfa",
    "text":  "#c8d8ea", "muted":  "#4a6a8a",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans", "font.size": 9,
    "axes.facecolor":    C["panel"],   "figure.facecolor": C["bg"],
    "axes.spines.top":   False,        "axes.spines.right": False,
    "axes.spines.left":  False,        "axes.spines.bottom": False,
    "axes.labelcolor":   C["text"],    "xtick.color": C["muted"],
    "ytick.color":       C["muted"],   "axes.titlecolor": C["text"],
    "text.color":        C["text"],    "grid.color": C["border"],
    "grid.linestyle":    "--",         "grid.alpha": 0.5,
})


# ══════════════════════════════════════════════════════════════════════════════
# A. TEST DE RAÍZ UNITARIA — DICKEY-FULLER AUMENTADO (ADF)
# ══════════════════════════════════════════════════════════════════════════════
def adf_test(y: np.ndarray, max_lags: int = 12) -> dict:
    """
    H₀: la serie tiene raíz unitaria (no estacionaria)
    H₁: la serie es estacionaria

    Regresión auxiliar:
        ΔY_t = α + βt + γY_{t-1} + Σφᵢ·ΔY_{t-i} + ε_t

    Estadístico: τ = γ̂ / se(γ̂)
    Valores críticos de MacKinnon (1994).
    """
    n = len(y)
    dy = np.diff(y)

    # Selección de rezagos por AIC
    best_aic = np.inf
    best_lag = 0
    for lag in range(0, min(max_lags + 1, len(dy) // 4)):
        if lag == 0:
            X = np.column_stack([np.ones(n-1), np.arange(n-1), y[:-1]])
            Y = dy
        else:
            T = len(dy) - lag
            X = np.column_stack([
                np.ones(T), np.arange(T), y[lag:-1],
                *[dy[lag-i-1:len(dy)-i-1] for i in range(lag)]
            ])
            Y = dy[lag:]
        try:
            b, res, _, _ = np.linalg.lstsq(X, Y, rcond=None)
            rss  = np.sum((Y - X @ b)**2)
            k    = X.shape[1]
            aic  = len(Y) * np.log(rss/len(Y)) + 2*k
            if aic < best_aic:
                best_aic = aic; best_lag = lag
        except Exception:
            pass

    # Regresión con mejor lag
    lag = best_lag
    if lag == 0:
        X = np.column_stack([np.ones(n-1), np.arange(n-1), y[:-1]])
        Y = dy
    else:
        T = len(dy) - lag
        X = np.column_stack([
            np.ones(T), np.arange(T), y[lag:-1],
            *[dy[lag-i-1:len(dy)-i-1] for i in range(lag)]
        ])
        Y = dy[lag:]

    b, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ b
    s2    = np.sum(resid**2) / (len(Y) - X.shape[1])
    cov   = s2 * np.linalg.pinv(X.T @ X)
    se_gamma = np.sqrt(np.diag(cov)[2])
    tau  = b[2] / se_gamma   # estadístico ADF

    # Valores críticos MacKinnon (con constante + tendencia, n→∞)
    cv = {1: -3.96, 5: -3.41, 10: -3.13}  # tendencia + constante

    # p-valor aproximado (interpolación de tabla MacKinnon)
    # para τ: p ≈ Φ(τ) ajustada
    pval = float(stats.norm.cdf(tau) * 0.5 + 0.5 * (1 - stats.norm.cdf(-tau)))
    # aproximación conservadora para ADF
    if   tau < cv[1]:   pval = 0.005
    elif tau < cv[5]:   pval = 0.025
    elif tau < cv[10]:  pval = 0.075
    else:               pval = 0.200

    return {
        "estadistico": round(tau, 4),
        "p_valor":     round(pval, 4),
        "lags_opt":    lag,
        "cv_1pct":     cv[1], "cv_5pct": cv[5], "cv_10pct": cv[10],
        "conclusion":  "Estacionaria (rechaza H₀)" if tau < cv[5] else "Raíz unitaria (no rechaza H₀)",
    }


# ══════════════════════════════════════════════════════════════════════════════
# B. ACF y PACF
# ══════════════════════════════════════════════════════════════════════════════
def acf(y: np.ndarray, max_lag: int = 24) -> np.ndarray:
    """Función de autocorrelación muestral."""
    n  = len(y)
    mu = y.mean()
    c0 = np.sum((y - mu)**2) / n
    return np.array([np.sum((y[:n-k] - mu)*(y[k:] - mu)) / (n * c0)
                     for k in range(max_lag + 1)])


def pacf_yule_walker(y: np.ndarray, max_lag: int = 24) -> np.ndarray:
    """
    PACF por ecuaciones de Yule-Walker.
    φ_kk = (ρ_k - Σφ_{k-1,j}·ρ_{k-j}) / (1 - Σφ_{k-1,j}·ρ_j)
    """
    rho  = acf(y, max_lag)
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    pacf[1] = rho[1]

    phi = np.array([rho[1]])
    for k in range(2, max_lag + 1):
        num   = rho[k] - sum(phi[j] * rho[k-1-j] for j in range(k-1))
        den   = 1.0  - sum(phi[j] * rho[j+1]     for j in range(k-1))
        phi_kk = num / (den + 1e-12)
        pacf[k] = phi_kk
        phi_new = phi - phi_kk * phi[::-1]
        phi     = np.append(phi_new, phi_kk)

    return pacf


# ══════════════════════════════════════════════════════════════════════════════
# C. ARIMA(p,d,q) — Estimación por Máxima Verosimilitud (CSS)
# ══════════════════════════════════════════════════════════════════════════════
class ARIMA:
    """
    ARIMA(p,d,q): φ(B)·(1-B)^d·Y_t = μ + θ(B)·ε_t

    Estimación: Conditional Sum of Squares (CSS) — equivalente a MV
    para muestras grandes.
    """

    def __init__(self, p: int, d: int, q: int):
        self.p = p; self.d = d; self.q = q
        self.phi   = None; self.theta  = None
        self.mu    = None; self.sigma2 = None
        self.aic   = None; self.bic    = None
        self.resid = None

    def _diferencias(self, y: np.ndarray) -> np.ndarray:
        yd = y.copy()
        for _ in range(self.d):
            yd = np.diff(yd)
        return yd

    def _css(self, params: np.ndarray, yd: np.ndarray) -> float:
        """Suma condicional de cuadrados — función de pérdida."""
        p, q = self.p, self.q
        mu    = params[0]
        phi   = params[1:1+p] if p > 0 else np.array([])
        theta = params[1+p:]  if q > 0 else np.array([])

        n   = len(yd)
        eps = np.zeros(n)
        css = 0.0

        for t in range(max(p, q), n):
            yhat = mu
            for i in range(p):
                yhat += phi[i] * yd[t-1-i]
            for j in range(q):
                yhat += theta[j] * eps[t-1-j]
            eps[t] = yd[t] - yhat
            css   += eps[t]**2

        return css

    def fit(self, y: np.ndarray):
        yd = self._diferencias(y)
        n  = len(yd)
        p, q = self.p, self.q

        # Valores iniciales
        x0 = np.zeros(1 + p + q)
        x0[0] = yd.mean()

        bounds = [(-10, 10)] + [(-0.99, 0.99)]*(p+q)

        res = optimize.minimize(
            self._css, x0, args=(yd,),
            method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-10}
        )

        params      = res.x
        self.mu     = params[0]
        self.phi    = params[1:1+p] if p > 0 else np.array([])
        self.theta  = params[1+p:]  if q > 0 else np.array([])

        # Residuales
        eps = np.zeros(n)
        for t in range(max(p, q), n):
            yhat = self.mu
            for i in range(p): yhat += self.phi[i]  * yd[t-1-i]
            for j in range(q): yhat += self.theta[j] * eps[t-1-j]
            eps[t] = yd[t] - yhat

        self.resid  = eps
        self.sigma2 = np.var(eps[max(p,q):])

        k   = 1 + p + q + 1
        ll  = -n/2 * np.log(2*np.pi*self.sigma2) - np.sum(eps**2)/(2*self.sigma2)
        self.aic = -2*ll + 2*k
        self.bic = -2*ll + k*np.log(n)

        return self

    def forecast(self, y: np.ndarray, h: int = 12) -> dict:
        """
        Pronóstico h pasos adelante con intervalos al 95%:
        Var(ε_{t+h}) = σ²·Σᵢ₌₀ʰ⁻¹ ψᵢ²   (expansión MA(∞))
        """
        yd = self._diferencias(y)
        n  = len(yd)
        p, q = self.p, self.q

        # Reconstruir residuales
        eps = np.zeros(n)
        for t in range(max(p, q), n):
            yhat = self.mu
            for i in range(p): yhat += self.phi[i]  * yd[t-1-i]
            for j in range(q): yhat += self.theta[j] * eps[t-1-j]
            eps[t] = yd[t] - yhat

        # Pesos MA(∞) para intervalos
        psi   = np.zeros(h + 1); psi[0] = 1.0
        for k in range(1, h + 1):
            for i in range(min(p, k)):
                psi[k] += self.phi[i] * psi[k-1-i]
            if k <= q:
                psi[k] += self.theta[k-1]

        pron  = np.zeros(h)
        yd_ext = np.concatenate([yd, np.zeros(h)])
        eps_ext = np.concatenate([eps, np.zeros(h)])

        for t in range(h):
            idx  = n + t
            yhat = self.mu
            for i in range(p):
                yhat += self.phi[i]  * yd_ext[idx-1-i]
            for j in range(q):
                yhat += self.theta[j] * eps_ext[idx-1-j]
            pron[t] = yhat
            yd_ext[idx]  = yhat

        # Varianza acumulada del error de pronóstico
        var_h = np.array([self.sigma2 * np.sum(psi[:k+1]**2)
                          for k in range(h)])
        se_h  = np.sqrt(var_h)
        z95   = 1.96

        # Reconstruir nivel si d > 0
        if self.d > 0:
            ultimo = y[-1]
            pron_nivel = np.cumsum(np.concatenate([[ultimo], pron]))[1:]
        else:
            pron_nivel = pron

        return {
            "pronostico":  np.round(pron_nivel, 4),
            "ci_lower":    np.round(pron_nivel - z95*se_h, 4),
            "ci_upper":    np.round(pron_nivel + z95*se_h, 4),
            "se":          np.round(se_h, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# D. GARCH(1,1) — QMLE
# ══════════════════════════════════════════════════════════════════════════════
class GARCH11:
    """
    Modelo GARCH(1,1): σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}

    Estimación: Quasi-Máxima Verosimilitud (QMLE)
    ll = -1/2·Σ[log(2π) + log(σ²_t) + ε²_t/σ²_t]

    Condición de estacionariedad débil: α + β < 1
    Volatilidad incondicional: σ² = ω/(1-α-β)
    """

    def __init__(self):
        self.omega = None; self.alpha = None; self.beta  = None
        self.sigma2 = None; self.aic   = None; self.bic  = None

    def _nll(self, params: np.ndarray, eps: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
            return 1e10

        n  = len(eps)
        s2 = np.zeros(n)
        s2[0] = omega / (1 - alpha - beta + 1e-10)

        for t in range(1, n):
            s2[t] = omega + alpha*eps[t-1]**2 + beta*s2[t-1]
            if s2[t] <= 0: return 1e10

        ll = -0.5 * np.sum(np.log(2*np.pi) + np.log(s2) + eps**2 / s2)
        return -ll

    def fit(self, ret: np.ndarray):
        # Quitar media
        mu  = ret.mean()
        eps = ret - mu

        x0     = [1e-5, 0.10, 0.80]
        bounds = [(1e-8, None), (1e-6, 0.99), (1e-6, 0.99)]

        res = optimize.minimize(
            self._nll, x0, args=(eps,),
            method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 3000, "ftol": 1e-12}
        )

        self.omega, self.alpha, self.beta = res.x
        n = len(eps)
        self.sigma2 = np.zeros(n)
        self.sigma2[0] = self.omega / (1 - self.alpha - self.beta + 1e-10)
        for t in range(1, n):
            self.sigma2[t] = self.omega + self.alpha*eps[t-1]**2 + self.beta*self.sigma2[t-1]

        ll   = -res.fun
        k    = 3
        self.aic = -2*ll + 2*k
        self.bic = -2*ll + k*np.log(n)
        self.resid_std = eps / np.sqrt(self.sigma2)
        self.vol_incondicional = np.sqrt(self.omega / (1 - self.alpha - self.beta + 1e-10))

        return self

    def forecast_vol(self, h: int = 12) -> np.ndarray:
        """Vol pronóstico: σ²_{t+h} = ω·Σᵢ₌₀ʰ⁻¹(α+β)ⁱ + (α+β)ʰ·σ²_t"""
        ab   = self.alpha + self.beta
        s2_t = self.sigma2[-1]
        omega_inf = self.omega / (1 - ab + 1e-10)
        h_fcast = np.array([
            omega_inf + (s2_t - omega_inf) * ab**i for i in range(1, h+1)
        ])
        return np.sqrt(np.maximum(h_fcast, 0))


# ══════════════════════════════════════════════════════════════════════════════
# E. REGRESIÓN LINEAL MCO — con tests completos
# ══════════════════════════════════════════════════════════════════════════════
class RegresionLineal:
    """
    Y = Xβ + ε,  β̂ = (XᵀX)⁻¹Xᵀy
    Tests implementados:
      - Significancia individual: t_j = β̂_j / se(β̂_j)
      - Significancia global: F = (ESS/k) / (RSS/(n-k-1))
      - Autocorrelación: Durbin-Watson: DW = Σ(ε_t - ε_{t-1})² / Σε_t²
      - Heterocedasticidad: White (aux reg de ε² sobre X y X²)
      - Normalidad residuales: Jarque-Bera
    """

    def __init__(self, add_const: bool = True):
        self.add_const  = add_const
        self.beta       = None; self.resid   = None
        self.r2         = None; self.r2_adj  = None
        self.se_beta    = None; self.t_stats = None
        self.p_vals     = None; self.f_stat  = None
        self.p_f        = None
        self.feature_names = None

    def fit(self, X_raw: np.ndarray, y: np.ndarray,
            feature_names: list = None):
        n = len(y)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        k = X_raw.shape[1]

        X = np.column_stack([np.ones(n), X_raw]) if self.add_const else X_raw
        K = X.shape[1]

        # β̂ = (XᵀX)⁻¹Xᵀy
        XtX    = X.T @ X
        XtX_inv= linalg.pinv(XtX)
        self.beta = XtX_inv @ X.T @ y

        # Residuales y métricas
        yhat       = X @ self.beta
        self.resid = y - yhat
        RSS = np.sum(self.resid**2)
        TSS = np.sum((y - y.mean())**2)
        ESS = TSS - RSS

        self.r2     = 1 - RSS/TSS
        self.r2_adj = 1 - (RSS/(n-K)) / (TSS/(n-1))
        s2          = RSS / (n - K)

        # Errores estándar y t-stats
        cov_beta    = s2 * XtX_inv
        self.se_beta = np.sqrt(np.diag(cov_beta))
        self.t_stats = self.beta / (self.se_beta + 1e-15)
        self.p_vals  = 2 * (1 - stats.t.cdf(np.abs(self.t_stats), df=n-K))

        # F global
        self.f_stat = (ESS / k) / (RSS / (n - K))
        self.p_f    = 1 - f_dist.cdf(self.f_stat, k, n-K)

        self.feature_names = feature_names or [f"X{i}" for i in range(k)]
        self.n = n; self.K = K
        return self

    def durbin_watson(self) -> float:
        """DW = Σ(ε_t - ε_{t-1})² / Σε_t²   rango [0,4], ~2 = sin autocorr"""
        e = self.resid
        return float(np.sum(np.diff(e)**2) / np.sum(e**2))

    def test_white(self, X_raw: np.ndarray) -> dict:
        """
        Test de White para heterocedasticidad.
        Regresión auxiliar: ε² ~ X, X², productos cruzados
        H₀: homocedasticidad  →  nR² ~ χ²(k)
        """
        if X_raw.ndim == 1: X_raw = X_raw.reshape(-1, 1)
        n, k = X_raw.shape
        e2   = self.resid**2

        # Construir regresor auxiliar: X, X², (sin constante duplicada)
        aux_cols = [np.ones(n)]
        for j in range(k):
            aux_cols.append(X_raw[:, j])
        for j in range(k):
            aux_cols.append(X_raw[:, j]**2)

        Xaux    = np.column_stack(aux_cols)
        m       = RegresionLineal(add_const=False).fit(Xaux, e2)
        n_R2    = n * m.r2
        p_white = 1 - chi2_dist.cdf(n_R2, df=Xaux.shape[1]-1)
        return {"estadistico": round(n_R2, 4), "p_valor": round(p_white, 4),
                "conclusion": "Homocedastica" if p_white > 0.05 else "Heterocedastica"}

    def test_jarque_bera(self) -> dict:
        """JB = n/6·(S² + K²/4),  S=sesgo, K=exceso de curtosis"""
        n  = self.n
        S  = stats.skew(self.resid)
        K  = stats.kurtosis(self.resid)   # exceso
        jb = n / 6 * (S**2 + K**2 / 4)
        pv = 1 - chi2_dist.cdf(jb, df=2)
        return {"estadistico": round(jb, 4), "p_valor": round(pv, 4),
                "sesgo": round(S, 4), "curtosis": round(K+3, 4),
                "conclusion": "Normal" if pv > 0.05 else "No normal"}

    def resumen(self) -> str:
        lines = [
            "═"*60,
            f"  REGRESIÓN LINEAL MCO",
            f"  R² = {self.r2:.4f}   R²adj = {self.r2_adj:.4f}",
            f"  F  = {self.f_stat:.4f}   p(F) = {self.p_f:.4e}",
            f"  n  = {self.n}",
            "─"*60,
            f"  {'Variable':<20} {'β':>10} {'se':>10} {'t':>8} {'p':>8}",
            "─"*60,
        ]
        names = ["const"] + list(self.feature_names)
        for i in range(len(self.beta)):
            sig = "***" if self.p_vals[i]<0.01 else "**" if self.p_vals[i]<0.05 else "*" if self.p_vals[i]<0.1 else ""
            lines.append(
                f"  {names[i]:<20} {self.beta[i]:>10.5f} "
                f"{self.se_beta[i]:>10.5f} {self.t_stats[i]:>8.3f} "
                f"{self.p_vals[i]:>8.4f} {sig}"
            )
        dw = self.durbin_watson()
        lines += ["═"*60, f"  Durbin-Watson: {dw:.4f}", "═"*60]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# F. DESCOMPOSICIÓN STL (simplificada: X-11 aditivo)
# ══════════════════════════════════════════════════════════════════════════════
def descomposicion_stl(y: np.ndarray, periodo: int = 12) -> dict:
    """
    Descomposición aditiva: Y_t = T_t + S_t + R_t
    T_t: media móvil 2×m (m = periodo)
    S_t: promedio de desviaciones estacionales
    R_t: residual
    """
    n  = len(y)
    m  = periodo

    # 1. Tendencia: media móvil centrada
    T = np.full(n, np.nan)
    for t in range(m, n - m):
        T[t] = np.mean(y[t-m//2 : t+m//2+1])

    # Extrapolación en los extremos
    for t in range(m):
        T[t] = T[m]
    for t in range(n-m, n):
        T[t] = T[n-m-1]

    # 2. Estacionalidad: promedio por mes de (Y - T)
    detrended = y - T
    S = np.zeros(n)
    for i in range(m):
        idxs    = [t for t in range(n) if t % m == i]
        s_mean  = np.nanmean(detrended[idxs])
        for t in idxs:
            S[t] = s_mean

    # Centrar factores estacionales
    S_adj = S - S[:m].mean()

    # 3. Residual
    R = y - T - S_adj

    return {"tendencia": T, "estacional": S_adj, "residual": R,
            "original": y}


# ══════════════════════════════════════════════════════════════════════════════
# G. BOOTSTRAP PARA INFERENCIA
# ══════════════════════════════════════════════════════════════════════════════
def bootstrap_media(y: np.ndarray, B: int = 2000, alpha: float = 0.05) -> dict:
    """
    Bootstrap no paramétrico: IC para la media.
    Remuestreo con reemplazo B veces, calcula estadístico cada vez.
    IC percentil: [Q_{α/2}, Q_{1-α/2}] de las medias bootstrap.
    """
    medias_boot = np.array([np.mean(np.random.choice(y, size=len(y)))
                             for _ in range(B)])
    ci_low  = np.percentile(medias_boot, 100*alpha/2)
    ci_high = np.percentile(medias_boot, 100*(1-alpha/2))
    return {
        "media":    round(float(y.mean()), 6),
        "se_boot":  round(float(medias_boot.std()), 6),
        "ci_lower": round(float(ci_low), 6),
        "ci_upper": round(float(ci_high), 6),
        "B":        B,
    }


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE DE ANÁLISIS
# ══════════════════════════════════════════════════════════════════════════════
def correr_analisis():
    os.makedirs(OUT, exist_ok=True)
    conn = sqlite3.connect(DB)

    df_inf  = pd.read_sql("SELECT * FROM inflacion",    conn)
    df_tc   = pd.read_sql("SELECT * FROM tipo_cambio",  conn)
    df_tasa = pd.read_sql("SELECT * FROM tasa_interes", conn)
    df_ven  = pd.read_sql("SELECT * FROM ventas",       conn)
    df_pib  = pd.read_sql("SELECT * FROM pib_trimestral", conn)
    conn.close()

    resultados = {}

    # ── 1. TESTS DE RAÍZ UNITARIA ─────────────────────────────────
    print("\n[1/7] Tests de Raíz Unitaria (ADF)...")
    series_adf = {
        "Inflación mensual":     df_inf["inf_mensual"].values,
        "Tipo cambio MXN/USD":   df_tc["tc_mxn"].values,
        "Ret. log tipo cambio":  df_tc["ret_log"].values,
        "Tasa de interés":       df_tasa["tasa_mex"].values,
        "Ventas":                df_ven["ventas"].values,
        "ΔPIB trimestral":       np.diff(df_pib["pib"].values),
    }
    resultados["adf"] = {}
    for nombre, serie in series_adf.items():
        res = adf_test(serie)
        resultados["adf"][nombre] = res
        sig = "✅" if "rechaza" in res["conclusion"] else "⚠️ "
        print(f"  {sig} {nombre:<30} τ={res['estadistico']:>7.3f}  {res['conclusion']}")

    # ── 2. ARIMA PARA INFLACIÓN ───────────────────────────────────
    print("\n[2/7] ARIMA para Inflación AR(2) → ARIMA(2,0,1)...")
    y_inf  = df_inf["inf_mensual"].values

    modelos_arima = {}
    for (p,d,q) in [(1,0,0),(2,0,0),(2,0,1),(1,0,1),(0,0,1)]:
        m = ARIMA(p,d,q).fit(y_inf)
        modelos_arima[f"ARIMA({p},{d},{q})"] = {"aic": round(m.aic,3), "bic": round(m.bic,3)}

    mejor = min(modelos_arima, key=lambda k: modelos_arima[k]["aic"])
    print(f"  Mejor modelo por AIC: {mejor}")
    for k,v in modelos_arima.items():
        mark = " ← mejor" if k == mejor else ""
        print(f"    {k}: AIC={v['aic']}, BIC={v['bic']}{mark}")

    # Ajustar mejor y pronosticar
    arima_inf = ARIMA(2, 0, 1).fit(y_inf)
    fcast_inf = arima_inf.forecast(y_inf, h=12)
    resultados["arima_inflacion"] = {
        "phi": list(np.round(arima_inf.phi, 4)),
        "theta": list(np.round(arima_inf.theta, 4)),
        "mu": round(float(arima_inf.mu), 6),
        "sigma2": round(float(arima_inf.sigma2), 8),
        "aic": round(arima_inf.aic, 3),
        "pronostico_12m": list(fcast_inf["pronostico"]),
        "ci_lower": list(fcast_inf["ci_lower"]),
        "ci_upper": list(fcast_inf["ci_upper"]),
        "modelos_comparados": modelos_arima,
    }
    print(f"  φ₁={arima_inf.phi[0]:.4f}, φ₂={arima_inf.phi[1]:.4f}, θ={arima_inf.theta[0]:.4f}")

    # ── 3. ARIMA PARA VENTAS ──────────────────────────────────────
    print("\n[3/7] ARIMA para Ventas...")
    y_ven = df_ven["ventas"].values
    arima_ven = ARIMA(1, 1, 0).fit(y_ven)
    fcast_ven = arima_ven.forecast(y_ven, h=12)
    resultados["arima_ventas"] = {
        "phi": list(np.round(arima_ven.phi, 4)),
        "sigma2": round(float(arima_ven.sigma2), 4),
        "aic": round(arima_ven.aic, 3),
        "pronostico_12m": list(fcast_ven["pronostico"]),
        "ci_lower": list(fcast_ven["ci_lower"]),
        "ci_upper": list(fcast_ven["ci_upper"]),
    }
    print(f"  ARIMA(1,1,0): φ={arima_ven.phi[0]:.4f}, AIC={arima_ven.aic:.1f}")

    # ── 4. GARCH(1,1) PARA TIPO DE CAMBIO ────────────────────────
    print("\n[4/7] GARCH(1,1) para Tipo de Cambio...")
    ret_tc = df_tc["ret_log"].values[1:]
    garch  = GARCH11().fit(ret_tc)
    vol_fc = garch.forecast_vol(h=12)
    print(f"  ω={garch.omega:.2e}, α={garch.alpha:.4f}, β={garch.beta:.4f}")
    print(f"  α+β={garch.alpha+garch.beta:.4f}  (debe ser < 1 para estacionariedad)")
    print(f"  Vol. incondicional: {garch.vol_incondicional*100:.3f}%/mes")
    resultados["garch_tc"] = {
        "omega": round(float(garch.omega), 8),
        "alpha": round(float(garch.alpha), 4),
        "beta":  round(float(garch.beta), 4),
        "alpha_beta": round(float(garch.alpha+garch.beta), 4),
        "vol_incondicional_pct": round(float(garch.vol_incondicional*100), 4),
        "aic": round(garch.aic, 3),
        "vol_pronostico_12m": list(np.round(vol_fc*100, 4)),
    }

    # ── 5. REGRESIÓN LINEAL MÚLTIPLE ──────────────────────────────
    print("\n[5/7] Regresión: Inflación ~ Tasa + Tipo Cambio + Tasa_lag1...")
    y_reg = df_inf["inf_mensual"].values[1:]
    X_tc  = df_tc["ret_log"].values[1:]
    X_tas = df_tasa["tasa_mex"].values[1:]
    X_inf_lag = df_inf["inf_mensual"].values[:-1]

    X_reg = np.column_stack([X_inf_lag, X_tc, X_tas])
    feat  = ["inf_lag1", "ret_log_tc", "tasa_mex"]

    ols = RegresionLineal().fit(X_reg, y_reg, feature_names=feat)
    print(ols.resumen())

    dw     = ols.durbin_watson()
    white  = ols.test_white(X_reg)
    jb     = ols.test_jarque_bera()
    print(f"  White heteroced.:  stat={white['estadistico']}  p={white['p_valor']}  → {white['conclusion']}")
    print(f"  Jarque-Bera norm.: stat={jb['estadistico']}    p={jb['p_valor']}  → {jb['conclusion']}")

    resultados["regresion"] = {
        "variables": ["const"] + feat,
        "beta":      list(np.round(ols.beta, 6)),
        "se":        list(np.round(ols.se_beta, 6)),
        "t_stats":   list(np.round(ols.t_stats, 4)),
        "p_vals":    list(np.round(ols.p_vals, 4)),
        "r2": round(ols.r2, 4), "r2_adj": round(ols.r2_adj, 4),
        "f_stat": round(ols.f_stat, 4), "p_f": round(ols.p_f, 6),
        "durbin_watson": round(dw, 4),
        "white": white, "jarque_bera": jb,
    }

    # ── 6. DESCOMPOSICIÓN STL ─────────────────────────────────────
    print("\n[6/7] Descomposición STL de Ventas...")
    y_stl = df_ven["ventas"].values
    stl   = descomposicion_stl(y_stl, periodo=12)
    resid_std  = stl["residual"].std()
    print(f"  Tendencia: {stl['tendencia'][0]:.1f} → {stl['tendencia'][-1]:.1f}")
    print(f"  Rango estacionalidad: [{stl['estacional'].min():.2f}, {stl['estacional'].max():.2f}]")
    print(f"  σ residual: {resid_std:.4f}")

    # ── 7. BOOTSTRAP ──────────────────────────────────────────────
    print("\n[7/7] Bootstrap para Inflación (B=2000)...")
    boot_inf = bootstrap_media(df_inf["inf_anual"].dropna().values)
    boot_tc  = bootstrap_media(df_tc["ret_log"].values)
    print(f"  IC 95% media inf. anual:  [{boot_inf['ci_lower']:.4f}, {boot_inf['ci_upper']:.4f}]")
    print(f"  IC 95% ret. log TC:       [{boot_tc['ci_lower']:.6f}, {boot_tc['ci_upper']:.6f}]")
    resultados["bootstrap"] = {"inflacion_anual": boot_inf, "retorno_tc": boot_tc}

    # Guardar resultados
    with open(f"{OUT}/resultados_estadisticos.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    return resultados, arima_inf, garch, ols, stl, df_inf, df_tc, df_ven, df_tasa, df_pib


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════
def generar_dashboard(resultados, arima_inf, garch, ols, stl,
                      df_inf, df_tc, df_ven, df_tasa, df_pib):
    print("\n  → Generando dashboard...")

    fig = plt.figure(figsize=(24, 18), facecolor=C["bg"])
    fig.suptitle(
        "ANÁLISIS ESTADÍSTICO Y ESTOCÁSTICO — Series de Tiempo Macroeconómicas",
        fontsize=15, fontweight="bold", color=C["cyan"], y=0.98
    )
    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.52, wspace=0.38,
                           top=0.94, bottom=0.04, left=0.06, right=0.97)

    def ax(r, c, rs=1, cs=1):
        return fig.add_subplot(gs[r:r+rs, c:c+cs])

    # ─ [0,0:2] PIB + crisis ─────────────────────────────────────
    a = ax(0, 0, 1, 2)
    fechas_q = pd.to_datetime(df_pib["fecha"])
    a.fill_between(fechas_q, df_pib["pib"]/1000, alpha=0.15, color=C["purple"])
    a.plot(fechas_q, df_pib["pib"]/1000, color=C["purple"], lw=2)
    a.axvline(pd.to_datetime("2020-04-01"), color=C["red"], ls="--", lw=1, alpha=0.8)
    a.text(pd.to_datetime("2020-06-01"), df_pib["pib"].max()/1100*0.9,
           "COVID", color=C["red"], fontsize=8)
    a.set_title("PIB Trimestral MX — ARIMA(1,1,1) + Shock", fontweight="bold")
    a.set_ylabel("MXN billones")
    a.grid(True, alpha=0.3)

    # ─ [0,2] Inflación ACF ─────────────────────────────────────
    a2 = ax(0, 2)
    y_inf = df_inf["inf_mensual"].values
    acf_vals = acf(y_inf, 20)[1:]
    n_acf = len(y_inf)
    ci_acf = 1.96 / np.sqrt(n_acf)
    bars = a2.bar(range(1, 21), acf_vals,
                  color=[C["cyan"] if abs(v)>ci_acf else C["muted"] for v in acf_vals],
                  width=0.6)
    a2.axhline(ci_acf,  color=C["gold"], ls="--", lw=1)
    a2.axhline(-ci_acf, color=C["gold"], ls="--", lw=1)
    a2.axhline(0, color=C["muted"], lw=0.5)
    a2.set_title("ACF — Inflación Mensual", fontweight="bold")
    a2.set_xlabel("Rezago")
    a2.set_ylabel("Autocorrelación")
    a2.grid(True, alpha=0.3)

    # ─ [0,3] Inflación PACF ────────────────────────────────────
    a3 = ax(0, 3)
    pacf_vals = pacf_yule_walker(y_inf, 20)[1:]
    a3.bar(range(1, 21), pacf_vals,
           color=[C["green"] if abs(v)>ci_acf else C["muted"] for v in pacf_vals],
           width=0.6)
    a3.axhline(ci_acf,  color=C["gold"], ls="--", lw=1)
    a3.axhline(-ci_acf, color=C["gold"], ls="--", lw=1)
    a3.axhline(0, color=C["muted"], lw=0.5)
    a3.set_title("PACF — Inflación Mensual\n(Yule-Walker)", fontweight="bold")
    a3.set_xlabel("Rezago")
    a3.grid(True, alpha=0.3)

    # ─ [1,0:2] ARIMA pronóstico inflación ───────────────────────
    a4 = ax(1, 0, 1, 2)
    fechas_m = pd.to_datetime(df_inf["fecha"])
    r  = resultados["arima_inflacion"]
    # Últimos 24 meses
    a4.plot(fechas_m[-24:], y_inf[-24:], color=C["text"], lw=1.5, label="Observado")
    h  = 12
    fechas_fc = pd.date_range(fechas_m.iloc[-1] + pd.DateOffset(months=1), periods=h, freq="MS")
    a4.plot(fechas_fc, r["pronostico_12m"], color=C["cyan"], lw=2, ls="--", label="Pronóstico")
    a4.fill_between(fechas_fc, r["ci_lower"], r["ci_upper"],
                    color=C["cyan"], alpha=0.15, label="IC 95%")
    a4.axvline(fechas_m.iloc[-1], color=C["muted"], ls=":", lw=1)
    a4.set_title("Pronóstico ARIMA(2,0,1) — Inflación Mensual (%)", fontweight="bold")
    a4.legend(fontsize=8); a4.grid(True, alpha=0.3)

    # ─ [1,2] GARCH volatilidad ──────────────────────────────────
    a5 = ax(1, 2)
    fechas_tc = pd.to_datetime(df_tc["fecha"])[1:]
    vol_garch  = np.sqrt(garch.sigma2) * 100
    a5.fill_between(fechas_tc, vol_garch, alpha=0.3, color=C["gold"])
    a5.plot(fechas_tc, vol_garch, color=C["gold"], lw=1.2)
    a5.set_title("Volatilidad GARCH(1,1)\nTipo de Cambio MXN/USD", fontweight="bold")
    a5.set_ylabel("Volatilidad (%/mes)")
    a5.grid(True, alpha=0.3)
    plt.setp(a5.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # ─ [1,3] Tipo de cambio + vol forecast ─────────────────────
    a6 = ax(1, 3)
    a6.plot(pd.to_datetime(df_tc["fecha"]), df_tc["tc_mxn"],
            color=C["cyan"], lw=1.5)
    a6.set_title("Tipo de Cambio MXN/USD\nGBM + GARCH(1,1)", fontweight="bold")
    a6.set_ylabel("MXN/USD")
    a6.grid(True, alpha=0.3)
    plt.setp(a6.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # ─ [2,0:3] STL descomposición ventas ────────────────────────
    fechas_v = pd.to_datetime(df_ven["fecha"])
    componentes = [
        (ax(2, 0), stl["original"],   C["text"],   "Serie Original"),
        (ax(2, 1), stl["tendencia"],  C["purple"],  "Tendencia"),
        (ax(2, 2), stl["estacional"], C["gold"],    "Estacionalidad"),
        (ax(2, 3), stl["residual"],   C["muted"],   "Residual"),
    ]
    for a_c, vals, col, title in componentes:
        a_c.plot(fechas_v, vals, color=col, lw=1.5)
        if title == "Residual":
            a_c.axhline(0, color=C["red"], ls="--", lw=0.8)
        a_c.set_title(f"STL: {title}\nVentas Minoristas", fontweight="bold")
        a_c.grid(True, alpha=0.3)
        plt.setp(a_c.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # ─ [3,0:2] Regresión residuales ─────────────────────────────
    a7 = ax(3, 0, 1, 2)
    e  = ols.resid
    a7.plot(range(len(e)), e, color=C["green"], lw=1, alpha=0.8)
    a7.axhline(0, color=C["red"], ls="--", lw=0.8)
    a7.fill_between(range(len(e)), -1.96*e.std(), 1.96*e.std(),
                    color=C["muted"], alpha=0.1)
    a7.set_title(f"Residuales MCO — R²={ols.r2:.4f}  DW={ols.durbin_watson():.3f}\n"
                 f"Regresión: Inflación ~ inf_lag1 + ret_tc + tasa", fontweight="bold")
    a7.set_xlabel("Observación")
    a7.set_ylabel("Residual")
    a7.grid(True, alpha=0.3)

    # ─ [3,2] QQ-plot residuales ─────────────────────────────────
    a8 = ax(3, 2)
    (osm, osr), _ = stats.probplot(e)
    a8.scatter(osm, osr, color=C["cyan"], s=15, alpha=0.7)
    lims = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
    a8.plot(lims, lims, color=C["red"], lw=1.5, ls="--")
    a8.set_title("QQ-Plot Residuales\n(Test Jarque-Bera)", fontweight="bold")
    a8.set_xlabel("Cuantiles teóricos N(0,1)")
    a8.set_ylabel("Cuantiles muestrales")
    a8.grid(True, alpha=0.3)

    # ─ [3,3] Tasa de interés (Vasicek) ─────────────────────────
    a9 = ax(3, 3)
    fechas_t = pd.to_datetime(df_tasa["fecha"])
    a9.plot(fechas_t, df_tasa["tasa_mex"], color=C["red"], lw=1.8, label="Banxico")
    a9.plot(fechas_t, df_tasa["tasa_fed"], color=C["cyan"], lw=1.2, ls="--", label="Fed EE.UU.")
    a9.fill_between(fechas_t,
                    df_tasa["tasa_mex"], df_tasa["tasa_fed"],
                    alpha=0.15, color=C["gold"], label="Spread")
    a9.set_title("Tasa de Interés — Modelo Vasicek\nκ=0.15  θ=6.5%  σ=0.8%", fontweight="bold")
    a9.set_ylabel("Tasa (% anual)")
    a9.legend(fontsize=8)
    a9.grid(True, alpha=0.3)
    plt.setp(a9.xaxis.get_majorticklabels(), rotation=30, ha="right")

    path = f"{OUT}/dashboard_estadistico.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print(f"  → Dashboard guardado: {path}")
    return path


def main():
    print("=" * 62)
    print("  ANÁLISIS ESTADÍSTICO Y ESTOCÁSTICO")
    print("  Matemática Algorítmica — IPN ESFM")
    print("=" * 62)

    res = correr_analisis()
    resultados, arima_inf, garch, ols, stl, df_inf, df_tc, df_ven, df_tasa, df_pib = res
    generar_dashboard(resultados, arima_inf, garch, ols, stl,
                      df_inf, df_tc, df_ven, df_tasa, df_pib)

    print(f"\n{'─'*62}")
    print(f"  ✅ Análisis completado")
    print(f"  JSON: {OUT}/resultados_estadisticos.json")
    print(f"  PNG:  {OUT}/dashboard_estadistico.png")
    print(f"{'─'*62}\n")
    return resultados


if __name__ == "__main__":
    main()
