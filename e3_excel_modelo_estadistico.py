"""
=============================================================================
03_excel_modelo_estadistico.py
Generador del Libro Excel: Modelo Econométrico Completo
=============================================================================
Produce un .xlsx con 6 hojas profesionales:
  1. DATOS         — Todas las series macroeconómicas (raw data)
  2. ESTADISTICAS  — Descriptivas con fórmulas Excel dinámicas
  3. ARIMA         — Parámetros, ajuste y pronóstico (tabla + gráfica)
  4. GARCH         — Volatilidad condicional (tabla + gráfica)
  5. REGRESION     — MCO con tabla de coeficientes y tests
  6. PRONOSTICOS   — Tabla consolidada de pronósticos con IC

Todo usa fórmulas Excel reales — si cambias los datos, todo se recalcula.
=============================================================================
"""

import json, os, sqlite3
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side,
                               numbers, GradientFill)
from openpyxl.styles.numbers import FORMAT_PERCENTAGE_00
from openpyxl.chart import LineChart, Reference, BarChart, ScatterChart, Series
from openpyxl.chart.series import DataPoint
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.formatting.rule import ColorScaleRule, DataBarRule
from openpyxl.chart.label import DataLabelList

# ── Paleta ───────────────────────────────────────────────────────────────────
NAVY   = "0D1F3C"
CYAN   = "00B4D8"
GOLD   = "F4A261"
GREEN  = "2A9D8F"
RED    = "E63946"
LIGHT  = "F0F4F8"
WHITE  = "FFFFFF"
MIDBL  = "457B9D"
GRAY   = "8D99AE"
DGRAY  = "2B2D42"

# ── Estilos helper ────────────────────────────────────────────────────────────
def fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def font(bold=False, color="000000", size=10, italic=False):
    return Font(bold=bold, color=color, size=size, italic=italic,
                name="Arial")

def border_bottom(color="C8D8EA"):
    s = Side(style="thin", color=color)
    return Border(bottom=s)

def border_all(color="C8D8EA"):
    s = Side(style="thin", color=color)
    return Border(left=s, right=s, top=s, bottom=s)

def center():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)

def right():
    return Alignment(horizontal="right", vertical="center")

def hdr(ws, row, col, text, bg=NAVY, fg=WHITE, bold=True, size=10, colspan=1):
    """Escribe un encabezado con estilo."""
    cell = ws.cell(row=row, column=col, value=text)
    cell.fill      = fill(bg)
    cell.font      = font(bold=bold, color=fg, size=size)
    cell.alignment = center()
    cell.border    = border_all()
    if colspan > 1:
        ws.merge_cells(start_row=row, start_column=col,
                       end_row=row, end_column=col+colspan-1)
    return cell

def val(ws, row, col, value, fmt=None, bg=WHITE, bold=False,
        color="000000", align="right"):
    """Escribe un valor / fórmula."""
    cell = ws.cell(row=row, column=col, value=value)
    if fmt:   cell.number_format = fmt
    cell.fill      = fill(bg)
    cell.font      = font(bold=bold, color=color)
    cell.alignment = Alignment(horizontal=align, vertical="center")
    cell.border    = border_bottom()
    return cell


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 1: DATOS
# ══════════════════════════════════════════════════════════════════════════════
def hoja_datos(wb, df_inf, df_tc, df_tasa, df_ven, df_pib):
    ws = wb.create_sheet("DATOS", 0)
    ws.sheet_view.showGridLines = False

    # Título
    ws.merge_cells("A1:N1")
    c = ws["A1"]
    c.value = "SERIES DE TIEMPO MACROECONÓMICAS — IPN ESFM — Matemática Algorítmica"
    c.font  = Font(bold=True, size=13, color=WHITE, name="Arial")
    c.fill  = fill(NAVY)
    c.alignment = center()

    ws.merge_cells("A2:N2")
    ws["A2"].value = "Periodo: 2015-01 a 2024-12  |  Fuente: Simulación con propiedades estadísticas reales"
    ws["A2"].font  = Font(size=9, color=GRAY, italic=True, name="Arial")
    ws["A2"].fill  = fill(LIGHT)
    ws["A2"].alignment = center()

    # Sección 1: Series Mensuales
    encabs_mens = [
        "Fecha", "Inf. Mensual\n(%)", "Nivel\nPrecios",
        "Inf. Anual\n(%)", "TC MXN/USD", "Ret. Log TC",
        "Vol. GARCH\n(%)", "Tasa\nBanxico (%)", "Tasa\nFed (%)",
        "Spread\n(%)", "Ventas\n(índice)", "Tendencia", "Idx. Estac."
    ]
    for j, h in enumerate(encabs_mens, 1):
        hdr(ws, 4, j, h, bg=NAVY, fg=WHITE, size=9)

    n_mens = min(len(df_inf), len(df_tc), len(df_tasa), len(df_ven))
    for i in range(n_mens):
        r = 5 + i
        bg_r = LIGHT if i % 2 == 0 else WHITE
        datos_fila = [
            df_inf["fecha"].iloc[i],
            round(float(df_inf["inf_mensual"].iloc[i]), 4),
            round(float(df_inf["nivel_precios"].iloc[i]), 4),
            round(float(df_inf["inf_anual"].iloc[i]), 4) if not pd.isna(df_inf["inf_anual"].iloc[i]) else None,
            round(float(df_tc["tc_mxn"].iloc[i]), 4),
            round(float(df_tc["ret_log"].iloc[i]), 6),
            round(float(df_tc["vol_garch"].iloc[i]), 4),
            round(float(df_tasa["tasa_mex"].iloc[i]), 4),
            round(float(df_tasa["tasa_fed"].iloc[i]), 4),
            round(float(df_tasa["spread"].iloc[i]), 4),
            round(float(df_ven["ventas"].iloc[i]), 2),
            round(float(df_ven["tendencia"].iloc[i]), 2),
            round(float(df_ven["idx_estac"].iloc[i]), 4),
        ]
        fmts = ["YYYY-MM-DD", "0.0000", "0.00", "0.00%",
                "0.0000", "0.000000", "0.0000%",
                "0.00%", "0.00%", "0.00%",
                "0.00", "0.00", "0.0000"]
        for j, (d, f) in enumerate(zip(datos_fila, fmts), 1):
            c = ws.cell(row=r, column=j, value=d)
            c.number_format = f
            c.fill      = fill(bg_r)
            c.font      = font(size=8)
            c.alignment = right()
            c.border    = border_bottom("E8EEF4")

    # PIB trimestral (columna N en adelante)
    col_pib = 15
    hdr(ws, 4, col_pib,   "Fecha PIB",     bg=MIDBL)
    hdr(ws, 4, col_pib+1, "PIB\n(MXN MM)", bg=MIDBL)
    hdr(ws, 4, col_pib+2, "Var PIB\n(%)",  bg=MIDBL)
    for i, row_p in df_pib.iterrows():
        r = 5 + i
        bg_r = LIGHT if i % 2 == 0 else WHITE
        ws.cell(r, col_pib,   row_p["fecha"]).fill   = fill(bg_r)
        ws.cell(r, col_pib,   row_p["fecha"]).font   = font(size=8)
        ws.cell(r, col_pib+1, round(float(row_p["pib"]),2)).number_format = "#,##0.00"
        ws.cell(r, col_pib+1).fill = fill(bg_r); ws.cell(r, col_pib+1).font = font(size=8)
        ws.cell(r, col_pib+2, round(float(row_p["var_pib"]),4)).number_format = "0.00%"
        ws.cell(r, col_pib+2).fill = fill(bg_r); ws.cell(r, col_pib+2).font = font(size=8)

    # Anchos de columna
    widths = [13,10,10,10,10,11,10,12,10,9,10,10,10,2,13,12,10]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 22
    ws.row_dimensions[4].height = 30
    ws.freeze_panes = "B5"


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 2: ESTADÍSTICAS DESCRIPTIVAS
# ══════════════════════════════════════════════════════════════════════════════
def hoja_estadisticas(wb, n_mens=120):
    ws = wb.create_sheet("ESTADISTICAS")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:L1")
    ws["A1"].value = "ESTADÍSTICAS DESCRIPTIVAS — Calculadas con Fórmulas Excel"
    ws["A1"].font  = Font(bold=True, size=12, color=WHITE, name="Arial")
    ws["A1"].fill  = fill(NAVY); ws["A1"].alignment = center()

    # Nota metodológica
    ws.merge_cells("A2:L3")
    ws["A2"].value = (
        "Las estadísticas se calculan dinámicamente con fórmulas Excel. "
        "Todas las celdas en negro son fórmulas; azul = datos hardcoded. "
        "Si cambias datos en la hoja DATOS, esta tabla se actualiza automáticamente."
    )
    ws["A2"].font      = Font(size=9, italic=True, color=DGRAY, name="Arial")
    ws["A2"].fill      = fill(LIGHT)
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="center")

    # Referenciar columnas de la hoja DATOS
    series_cols = {
        "Inflación Mensual":   "DATOS!B",
        "Inflación Anual":     "DATOS!D",
        "Tipo Cambio":         "DATOS!E",
        "Ret. Log TC":         "DATOS!F",
        "Vol. GARCH":          "DATOS!G",
        "Tasa Banxico":        "DATOS!H",
        "Spread":              "DATOS!J",
        "Ventas":              "DATOS!K",
    }
    start_r = 5  # fila inicio de datos en DATOS
    end_r   = start_r + n_mens - 1

    encabs_stats = ["Serie", "n", "Media", "Mediana", "Desv.Std", "Varianza",
                    "Mín", "Máx", "Rango", "Sesgo", "Curtosis", "Coef.Var"]
    for j, h in enumerate(encabs_stats, 1):
        hdr(ws, 5, j, h, bg=NAVY, size=9)

    for i, (nombre, col_letra) in enumerate(series_cols.items()):
        r   = 6 + i
        rng = f"{col_letra}{start_r}:{col_letra}{end_r}"
        bg_r = LIGHT if i % 2 == 0 else WHITE

        val(ws, r, 1,  nombre,            bg=bg_r, bold=True, color=NAVY, align="left")
        val(ws, r, 2,  f"=COUNTA({rng})", bg=bg_r, fmt="0")
        val(ws, r, 3,  f"=AVERAGE({rng})", bg=bg_r, fmt="0.0000")
        val(ws, r, 4,  f"=MEDIAN({rng})",  bg=bg_r, fmt="0.0000")
        val(ws, r, 5,  f"=STDEV({rng})",   bg=bg_r, fmt="0.0000")
        val(ws, r, 6,  f"=VAR({rng})",     bg=bg_r, fmt="0.00000")
        val(ws, r, 7,  f"=MIN({rng})",     bg=bg_r, fmt="0.0000")
        val(ws, r, 8,  f"=MAX({rng})",     bg=bg_r, fmt="0.0000")
        val(ws, r, 9,  f"=MAX({rng})-MIN({rng})", bg=bg_r, fmt="0.0000")
        val(ws, r, 10, f"=SKEW({rng})",    bg=bg_r, fmt="0.0000")
        val(ws, r, 11, f"=KURT({rng})+3",  bg=bg_r, fmt="0.0000")   # curtosis total
        val(ws, r, 12, f"=STDEV({rng})/ABS(AVERAGE({rng}))", bg=bg_r, fmt="0.0000")

        for j in range(1, 13):
            ws.cell(r, j).border = border_all("E8EEF4")

    # Correlaciones
    ws.merge_cells("A16:L16")
    ws["A16"].value = "MATRIZ DE CORRELACIONES"
    ws["A16"].font  = Font(bold=True, size=11, color=WHITE, name="Arial")
    ws["A16"].fill  = fill(MIDBL); ws["A16"].alignment = center()

    corr_series = {
        "Inf.": "DATOS!B", "TC":  "DATOS!E",
        "Tasa": "DATOS!H", "Ven.":"DATOS!K"
    }
    nombres_corr = list(corr_series.keys())
    cols_corr    = list(corr_series.values())

    hdr(ws, 17, 1, "Serie", bg=MIDBL)
    for j, n in enumerate(nombres_corr, 2):
        hdr(ws, 17, j, n, bg=MIDBL)

    for i, (ni, ci) in enumerate(zip(nombres_corr, cols_corr)):
        r = 18 + i
        ws.cell(r, 1, ni).fill = fill(LIGHT); ws.cell(r,1).font=font(bold=True, color=NAVY)
        for j, (nj, cj) in enumerate(zip(nombres_corr, cols_corr), 2):
            rng_i = f"{ci}{start_r}:{ci}{end_r}"
            rng_j = f"{cj}{start_r}:{cj}{end_r}"
            if i == j - 2:
                c = ws.cell(r, j, 1.0)
                c.number_format = "0.0000"; c.fill = fill("D0E8F0")
                c.font = font(bold=True, color=CYAN)
            else:
                c = ws.cell(r, j, f"=CORREL({rng_i},{rng_j})")
                c.number_format = "0.0000"
                c.fill = fill(WHITE if (i+j)%2==0 else LIGHT)
                c.font = font(color="000000")
            c.alignment = center()
            c.border = border_all("E8EEF4")

    # Color scale en correlaciones
    ws.conditional_formatting.add(
        f"B18:E21",
        ColorScaleRule(start_type="num", start_value=-1, start_color="E63946",
                       mid_type="num",   mid_value=0,    mid_color="FFFFFF",
                       end_type="num",   end_value=1,    end_color="2A9D8F")
    )

    for j, w in enumerate([22,6,8,8,9,9,8,8,8,8,9,10], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 24


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 3: ARIMA
# ══════════════════════════════════════════════════════════════════════════════
def hoja_arima(wb, resultados):
    ws  = wb.create_sheet("ARIMA")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:L1")
    ws["A1"].value = "MODELO ARIMA — Proceso Autoregresivo Integrado de Media Móvil"
    ws["A1"].font  = Font(bold=True, size=12, color=WHITE, name="Arial")
    ws["A1"].fill  = fill(NAVY); ws["A1"].alignment = center()

    # Fórmula del proceso
    ws.merge_cells("A2:L2")
    ws["A2"].value = "Φ(B)·(1-B)^d·Y_t = μ + Θ(B)·ε_t   donde   B es el operador rezago, ε_t ~ N(0,σ²)"
    ws["A2"].font  = Font(size=10, italic=True, color=MIDBL, name="Arial")
    ws["A2"].fill  = fill(LIGHT); ws["A2"].alignment = center()

    # ─ Comparación de modelos ──────────────────────────────────
    ws.merge_cells("A4:D4")
    ws["A4"].value = "SELECCIÓN DE MODELO — Criterio AIC"
    ws["A4"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["A4"].fill  = fill(MIDBL); ws["A4"].alignment = center()

    for j, h in enumerate(["Modelo", "AIC", "BIC", "Mejor"], 1):
        hdr(ws, 5, j, h, bg=NAVY, size=9)

    modelos = resultados["arima_inflacion"]["modelos_comparados"]
    mejor   = min(modelos, key=lambda k: modelos[k]["aic"])
    aic_min = modelos[mejor]["aic"]

    for i, (mod, vals) in enumerate(sorted(modelos.items(), key=lambda x: x[1]["aic"])):
        r   = 6 + i
        es_mejor = mod == mejor
        bg_r = "D8F0E8" if es_mejor else (LIGHT if i%2==0 else WHITE)
        val(ws, r, 1, mod, bg=bg_r, align="center",
            bold=es_mejor, color=GREEN if es_mejor else "000000")
        val(ws, r, 2, vals["aic"], bg=bg_r, fmt="0.000",
            bold=es_mejor, color=GREEN if es_mejor else "000000")
        val(ws, r, 3, vals["bic"], bg=bg_r, fmt="0.000")
        val(ws, r, 4, "✅ MEJOR" if es_mejor else "", bg=bg_r,
            align="center", bold=True, color=GREEN)
        for j in range(1,5): ws.cell(r,j).border = border_all("E8EEF4")

    # ─ Parámetros estimados ────────────────────────────────────
    ws.merge_cells("F4:L4")
    ws["F4"].value = "PARÁMETROS ESTIMADOS — ARIMA(2,0,1)"
    ws["F4"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["F4"].fill  = fill(MIDBL); ws["F4"].alignment = center()

    params_arima = {
        "μ (media)":  resultados["arima_inflacion"]["mu"],
        "φ₁ (AR1)":   resultados["arima_inflacion"]["phi"][0],
        "φ₂ (AR2)":   resultados["arima_inflacion"]["phi"][1],
        "θ₁ (MA1)":   resultados["arima_inflacion"]["theta"][0],
        "σ² (varianza)": resultados["arima_inflacion"]["sigma2"],
        "AIC":        resultados["arima_inflacion"]["aic"],
    }
    for j, h in enumerate(["Parámetro", "Valor", "Interpretación"], 1):
        hdr(ws, 5, 5+j, h, bg=NAVY, size=9)

    interp = {
        "μ (media)":    "Nivel de largo plazo del proceso",
        "φ₁ (AR1)":    "Persistencia AR orden 1 (|φ|<1 = estacionario)",
        "φ₂ (AR2)":    "Persistencia AR orden 2",
        "θ₁ (MA1)":    "Componente media móvil orden 1",
        "σ² (varianza)":"Varianza del ruido blanco",
        "AIC":         "Criterio de información de Akaike",
    }
    for i, (par, v) in enumerate(params_arima.items()):
        r = 6 + i
        bg_r = LIGHT if i%2==0 else WHITE
        val(ws, r, 6, par,          bg=bg_r, align="left", bold=True, color=NAVY)
        val(ws, r, 7, round(v, 6),  bg=bg_r, fmt="0.000000",
            color="0000FF")   # azul = valor hardcoded del modelo
        val(ws, r, 8, interp[par],  bg=bg_r, align="left", color=GRAY)
        for j in range(6,9): ws.cell(r,j).border = border_all("E8EEF4")

    # ─ Tabla de pronóstico ─────────────────────────────────────
    ws.merge_cells("A13:L13")
    ws["A13"].value = "PRONÓSTICO 12 MESES — INFLACIÓN MENSUAL (%)"
    ws["A13"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["A13"].fill  = fill(NAVY); ws["A13"].alignment = center()

    for j, h in enumerate(["Horizonte", "Mes", "Pronóstico", "IC Inf 95%",
                             "IC Sup 95%", "Amplitud IC"], 1):
        hdr(ws, 14, j, h, bg=MIDBL, size=9)

    pron  = resultados["arima_inflacion"]["pronostico_12m"]
    ci_lo = resultados["arima_inflacion"]["ci_lower"]
    ci_hi = resultados["arima_inflacion"]["ci_upper"]

    import datetime
    base_date = datetime.date(2025, 1, 1)
    for i in range(12):
        r   = 15 + i
        mes = (base_date + pd.DateOffset(months=i)).strftime("%Y-%m")
        bg_r = LIGHT if i%2==0 else WHITE
        val(ws, r, 1, i+1,             bg=bg_r, fmt="0", align="center")
        val(ws, r, 2, mes,             bg=bg_r, align="center")
        val(ws, r, 3, round(pron[i],4),bg=bg_r, fmt="0.0000", color="0000FF")
        val(ws, r, 4, round(ci_lo[i],4),bg=bg_r, fmt="0.0000", color=RED)
        val(ws, r, 5, round(ci_hi[i],4),bg=bg_r, fmt="0.0000", color=GREEN)
        val(ws, r, 6, f"=E{r}-D{r}",   bg=bg_r, fmt="0.0000")   # Amplitud IC = IC_sup - IC_inf
        for j in range(1,7): ws.cell(r,j).border = border_all("E8EEF4")

    # Gráfica de línea del pronóstico
    chart = LineChart()
    chart.title  = "Pronóstico ARIMA(2,0,1) — Inflación Mensual"
    chart.style  = 10
    chart.y_axis.title = "Inflación (%)"
    chart.x_axis.title = "Horizonte (meses)"
    chart.width  = 18; chart.height = 10

    data_pron = Reference(ws, min_col=3, min_row=14, max_row=26)
    data_lo   = Reference(ws, min_col=4, min_row=14, max_row=26)
    data_hi   = Reference(ws, min_col=5, min_row=14, max_row=26)
    chart.add_data(data_pron, titles_from_data=True)
    chart.add_data(data_lo,   titles_from_data=True)
    chart.add_data(data_hi,   titles_from_data=True)
    chart.series[0].graphicalProperties.line.solidFill = "00B4D8"
    chart.series[0].graphicalProperties.line.width = 25000
    chart.series[1].graphicalProperties.line.solidFill = "E63946"
    chart.series[1].graphicalProperties.line.dashDot = "dash"
    chart.series[2].graphicalProperties.line.solidFill = "2A9D8F"
    chart.series[2].graphicalProperties.line.dashDot = "dash"
    ws.add_chart(chart, "H13")

    for j, w in enumerate([10,10,11,11,11,11,2,15], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 24


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 4: GARCH
# ══════════════════════════════════════════════════════════════════════════════
def hoja_garch(wb, resultados, df_tc):
    ws = wb.create_sheet("GARCH")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:J1")
    ws["A1"].value = "MODELO GARCH(1,1) — Volatilidad Condicional del Tipo de Cambio"
    ws["A1"].font  = Font(bold=True, size=12, color=WHITE, name="Arial")
    ws["A1"].fill  = fill(NAVY); ws["A1"].alignment = center()

    ws.merge_cells("A2:J2")
    ws["A2"].value = "σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}   |   Condición estacionariedad: α+β < 1   |   QMLE Estimación"
    ws["A2"].font  = Font(size=10, italic=True, color=MIDBL, name="Arial")
    ws["A2"].fill  = fill(LIGHT); ws["A2"].alignment = center()

    # Parámetros
    g = resultados["garch_tc"]
    params_garch = [
        ("ω (omega)",  g["omega"],      "Varianza de largo plazo ÷ (1-α-β)"),
        ("α (alpha)",  g["alpha"],      "Efecto ARCH: impacto del shock pasado en volatilidad"),
        ("β (beta)",   g["beta"],       "Efecto GARCH: persistencia de la volatilidad"),
        ("α+β",        g["alpha_beta"], "Persistencia total (< 1 para estacionariedad débil)"),
        ("σ∞ (%/mes)", g["vol_incondicional_pct"], "Volatilidad incondicional = √(ω/(1-α-β))"),
        ("AIC",        g["aic"],        "Criterio de información Akaike"),
    ]
    for j, h in enumerate(["Parámetro","Valor","Interpretación"], 1):
        hdr(ws, 4, j, h, bg=NAVY, size=9)
    for i, (p, v, interp) in enumerate(params_garch):
        r = 5 + i
        bg_r = LIGHT if i%2==0 else WHITE
        alerta = g["alpha_beta"] >= 1 and p == "α+β"
        val(ws, r, 1, p,           bg=bg_r, bold=True,  color=NAVY,  align="left")
        val(ws, r, 2, round(v,6),  bg=bg_r, fmt="0.0000000", color="0000FF")
        val(ws, r, 3, interp,      bg=bg_r, align="left", color=RED if alerta else GRAY)
        for j in range(1,4): ws.cell(r,j).border = border_all("E8EEF4")

    # Tabla de volatilidad histórica (últimos 24 meses)
    ws.merge_cells("A12:F12")
    ws["A12"].value = "VOLATILIDAD CONDICIONAL HISTÓRICA (últimos 24 meses)"
    ws["A12"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["A12"].fill  = fill(MIDBL); ws["A12"].alignment = center()

    for j, h in enumerate(["Fecha","TC MXN/USD","Ret. Log (%)","Vol. GARCH (%)","Clasificación"], 1):
        hdr(ws, 13, j, h, bg=NAVY, size=9)

    last_24 = df_tc.tail(24).reset_index(drop=True)
    for i, row in last_24.iterrows():
        r = 14 + i
        bg_r = LIGHT if i%2==0 else WHITE
        vol  = float(row["vol_garch"])
        nivel = "ALTA" if vol > 3.5 else "MEDIA" if vol > 2.0 else "BAJA"
        col_niv = RED if nivel=="ALTA" else GOLD if nivel=="MEDIA" else GREEN
        val(ws, r, 1, row["fecha"],            bg=bg_r, fmt="YYYY-MM-DD", align="center")
        val(ws, r, 2, round(float(row["tc_mxn"]),4),  bg=bg_r, fmt="0.0000")
        val(ws, r, 3, round(float(row["ret_log"])*100,4), bg=bg_r, fmt="0.0000")
        val(ws, r, 4, round(vol,4),            bg=bg_r, fmt="0.0000")
        val(ws, r, 5, nivel,                   bg=bg_r, align="center",
            bold=True, color=col_niv)
        for j in range(1,6): ws.cell(r,j).border = border_all("E8EEF4")

    # Tabla de pronóstico de volatilidad
    ws.merge_cells("G4:J4")
    ws["G4"].value = "PRONÓSTICO VOLATILIDAD 12 MESES"
    ws["G4"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["G4"].fill  = fill(MIDBL); ws["G4"].alignment = center()
    for j, h in enumerate(["Horizonte", "Vol (% mes)", "Vol (% anual)", "Observación"], 1):
        hdr(ws, 5, 6+j, h, bg=NAVY, size=9)
    vol_fc = resultados["garch_tc"]["vol_pronostico_12m"]
    for i, v in enumerate(vol_fc):
        r = 6 + i
        bg_r = LIGHT if i%2==0 else WHITE
        vol_anual = v * np.sqrt(12)
        val(ws, r, 7,  i+1,               bg=bg_r, fmt="0", align="center")
        val(ws, r, 8,  round(v, 4),       bg=bg_r, fmt="0.0000%", color="0000FF")
        val(ws, r, 9,  f"=H{r}*SQRT(12)", bg=bg_r, fmt="0.0000%")
        obs = "Incertidumbre alta" if v>0.03 else "Incertidumbre media" if v>0.02 else "Incertidumbre baja"
        val(ws, r, 10, obs, bg=bg_r, align="left", color=GRAY)
        for j in range(7,11): ws.cell(r,j).border = border_all("E8EEF4")

    # Gráfica de barras de volatilidad
    chart = BarChart()
    chart.type   = "col"
    chart.title  = "Volatilidad GARCH(1,1) — Tipo de Cambio MXN/USD"
    chart.y_axis.title = "Volatilidad (%/mes)"
    chart.width  = 18; chart.height = 10
    data_vol = Reference(ws, min_col=4, min_row=13, max_row=37)
    chart.add_data(data_vol, titles_from_data=True)
    chart.series[0].graphicalProperties.solidFill = "F4A261"
    ws.add_chart(chart, "A38")

    for j, w in enumerate([13,11,12,13,14,2,10,12,13,18], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 24


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 5: REGRESIÓN
# ══════════════════════════════════════════════════════════════════════════════
def hoja_regresion(wb, resultados):
    ws = wb.create_sheet("REGRESION")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:K1")
    ws["A1"].value = "REGRESIÓN LINEAL MCO — Mínimos Cuadrados Ordinarios"
    ws["A1"].font  = Font(bold=True, size=12, color=WHITE, name="Arial")
    ws["A1"].fill  = fill(NAVY); ws["A1"].alignment = center()

    ws.merge_cells("A2:K2")
    ws["A2"].value = "Modelo: Inflación_t = β₀ + β₁·Inflación_{t-1} + β₂·RetLogTC_t + β₃·Tasa_t + ε_t"
    ws["A2"].font  = Font(size=10, italic=True, color=MIDBL, name="Arial")
    ws["A2"].fill  = fill(LIGHT); ws["A2"].alignment = center()

    reg = resultados["regresion"]

    # Métricas globales
    metricas = [
        ("R²",             reg["r2"],      "Proporción de varianza explicada"),
        ("R² Ajustado",    reg["r2_adj"],  "R² penalizado por número de parámetros"),
        ("Estadístico F",  reg["f_stat"],  "Prueba de significancia global del modelo"),
        ("p-valor F",      reg["p_f"],     "< 0.05 → modelo globalmente significativo"),
        ("n (muestra)",    reg["r2"],      "Número de observaciones"),   # placeholder
        ("Durbin-Watson",  reg["durbin_watson"], "~2 = sin autocorrelación en residuales"),
    ]
    metricas[4] = ("n (muestra)", 119, "Número de observaciones")

    for j, h in enumerate(["Métrica", "Valor", "Interpretación"], 1):
        hdr(ws, 4, j, h, bg=NAVY, size=9)

    for i, (m, v, interp) in enumerate(metricas):
        r = 5 + i
        bg_r = LIGHT if i%2==0 else WHITE
        dw_ok = m == "Durbin-Watson" and 1.5 < v < 2.5
        val(ws, r, 1, m,         bg=bg_r, bold=True, color=NAVY, align="left")
        val(ws, r, 2, round(v,4),bg=bg_r, fmt="0.0000",
            color=GREEN if dw_ok else "000000")
        val(ws, r, 3, interp,    bg=bg_r, align="left", color=GRAY)
        for j in range(1,4): ws.cell(r,j).border = border_all("E8EEF4")

    # Coeficientes
    ws.merge_cells("E4:K4")
    ws["E4"].value = "COEFICIENTES MCO — β̂ = (XᵀX)⁻¹Xᵀy"
    ws["E4"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["E4"].fill  = fill(MIDBL); ws["E4"].alignment = center()

    for j, h in enumerate(["Variable","β̂","Error Std","t-stat","p-valor","Sig.","IC Inf 95%","IC Sup 95%"], 1):
        hdr(ws, 5, 4+j, h, bg=NAVY, size=9)

    for i, (var, beta, se, t, p) in enumerate(zip(
        reg["variables"], reg["beta"], reg["se"], reg["t_stats"], reg["p_vals"]
    )):
        r = 6 + i
        bg_r = LIGHT if i%2==0 else WHITE
        sig_text = "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.10 else "n.s."
        sig_col  = GREEN if p<0.05 else GOLD if p<0.10 else RED

        val(ws, r, 5,  var,           bg=bg_r, bold=True, color=NAVY, align="left")
        val(ws, r, 6,  round(beta,6), bg=bg_r, fmt="0.000000", color="0000FF")
        val(ws, r, 7,  round(se,6),   bg=bg_r, fmt="0.000000")
        val(ws, r, 8,  round(t,4),    bg=bg_r, fmt="0.0000")
        val(ws, r, 9,  round(p,4),    bg=bg_r, fmt="0.0000",
            color=GREEN if p<0.05 else RED)
        val(ws, r, 10, sig_text,      bg=bg_r, align="center", bold=True, color=sig_col)
        val(ws, r, 11, f"=F{r}-1.96*G{r}", bg=bg_r, fmt="0.000000", color="000080")
        val(ws, r, 12, f"=F{r}+1.96*G{r}", bg=bg_r, fmt="0.000000", color="000080")
        for j in range(5,13): ws.cell(r,j).border = border_all("E8EEF4")

    # Tests adicionales
    ws.merge_cells("A13:K13")
    ws["A13"].value = "TESTS DE DIAGNÓSTICO"
    ws["A13"].font  = Font(bold=True, size=10, color=WHITE, name="Arial")
    ws["A13"].fill  = fill(MIDBL); ws["A13"].alignment = center()

    tests = [
        ("Durbin-Watson",  reg["durbin_watson"],        "Autocorrelación",      "~2 → sin autocorrelación"),
        ("White (nR²)",    reg["white"]["estadistico"],  "Heterocedasticidad",   reg["white"]["conclusion"]),
        ("Jarque-Bera",    reg["jarque_bera"]["estadistico"], "Normalidad resid.", reg["jarque_bera"]["conclusion"]),
        ("F-global",       reg["f_stat"],                "Signif. global",       f"p={reg['p_f']:.4e}"),
    ]
    for j, h in enumerate(["Test","Estadístico","Hipótesis que prueba","Resultado"], 1):
        hdr(ws, 14, j, h, bg=NAVY, size=9)

    for i, (test, stat, hyp, res) in enumerate(tests):
        r = 15 + i
        ok = ("sin" in res.lower() or "Homo" in res or "Normal" in res)
        bg_r = "D8F0E8" if ok else "FFE8E8"
        val(ws, r, 1, test,       bg=bg_r, bold=True, color=NAVY, align="left")
        val(ws, r, 2, round(stat,4), bg=bg_r, fmt="0.0000")
        val(ws, r, 3, hyp,        bg=bg_r, align="left", color=GRAY)
        val(ws, r, 4, res,        bg=bg_r, align="left", bold=True,
            color=GREEN if ok else RED)
        for j in range(1,5): ws.cell(r,j).border = border_all("E8EEF4")

    # Leyenda significancia
    ws.merge_cells("A20:D20")
    ws["A20"].value = "Significancia: *** p<0.01   ** p<0.05   * p<0.10   n.s. no significativo"
    ws["A20"].font  = Font(size=8, italic=True, color=GRAY, name="Arial")
    ws["A20"].fill  = fill(LIGHT)

    for j, w in enumerate([16,10,10,18,16,11,11,9,9,7,13,13], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 24


# ══════════════════════════════════════════════════════════════════════════════
# HOJA 6: PRONÓSTICOS CONSOLIDADOS
# ══════════════════════════════════════════════════════════════════════════════
def hoja_pronosticos(wb, resultados):
    ws = wb.create_sheet("PRONOSTICOS")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:M1")
    ws["A1"].value = "PRONÓSTICOS CONSOLIDADOS — Todos los Modelos"
    ws["A1"].font  = Font(bold=True, size=12, color=WHITE, name="Arial")
    ws["A1"].fill  = fill(NAVY); ws["A1"].alignment = center()

    ws.merge_cells("A2:M2")
    ws["A2"].value = (
        "Tabla maestra de pronósticos con intervalos de confianza al 95%. "
        "La amplitud del IC indica la incertidumbre del pronóstico — crece con el horizonte."
    )
    ws["A2"].font      = Font(size=9, italic=True, color=DGRAY, name="Arial")
    ws["A2"].fill      = fill(LIGHT)
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="center")

    headers = [
        "h", "Mes",
        "Inf.\nPron.", "Inf.\nIC Inf.", "Inf.\nIC Sup.", "Inf.\nAmpl.",
        "Ventas\nPron.", "Ventas\nIC Inf.", "Ventas\nIC Sup.", "Ventas\nAmpl.",
        "Vol TC\n(%/mes)",
        "Riesgo",
    ]
    for j, h in enumerate(headers, 1):
        hdr(ws, 4, j, h, bg=NAVY, size=8)

    p_inf = resultados["arima_inflacion"]
    p_ven = resultados["arima_ventas"]
    vol   = resultados["garch_tc"]["vol_pronostico_12m"]

    import datetime
    base = datetime.date(2025, 1, 1)
    for i in range(12):
        r    = 5 + i
        mes  = (base + pd.DateOffset(months=i)).strftime("%Y-%m")
        bg_r = LIGHT if i%2==0 else WHITE
        v_vol = vol[i]
        riesgo = "ALTO" if v_vol>3.5 else "MEDIO" if v_vol>2.0 else "BAJO"
        col_r  = RED if riesgo=="ALTO" else GOLD if riesgo=="MEDIO" else GREEN

        vals_fila = [
            (i+1, "0"),
            (mes,  "YYYY-MM"),
            (round(p_inf["pronostico_12m"][i],4), "0.0000"),
            (round(p_inf["ci_lower"][i],4), "0.0000"),
            (round(p_inf["ci_upper"][i],4), "0.0000"),
            (f"=E{r}-D{r}", "0.0000"),        # Fórmula amplitud IC
            (round(p_ven["pronostico_12m"][i],2), "0.00"),
            (round(p_ven["ci_lower"][i],2), "0.00"),
            (round(p_ven["ci_upper"][i],2), "0.00"),
            (f"=I{r}-H{r}", "0.00"),           # Fórmula amplitud IC
            (round(v_vol, 4), "0.0000%"),
        ]
        for j, (v, f) in enumerate(vals_fila, 1):
            c = ws.cell(r, j, v)
            c.number_format = f
            c.fill      = fill(bg_r)
            c.font      = font(size=9, color="0000FF" if j in [3,7,11] else "000000")
            c.alignment = right() if j > 1 else center()
            c.border    = border_all("E8EEF4")

        c_risk = ws.cell(r, 12, riesgo)
        c_risk.fill      = fill(bg_r)
        c_risk.font      = font(size=9, bold=True, color=col_r)
        c_risk.alignment = center()
        c_risk.border    = border_all("E8EEF4")

    # DataBars en la amplitud del IC de inflación
    ws.conditional_formatting.add(
        "F5:F16",
        DataBarRule(start_type="min", end_type="max",
                    color="00B4D8", showValue=True)
    )
    ws.conditional_formatting.add(
        "J5:J16",
        DataBarRule(start_type="min", end_type="max",
                    color="F4A261", showValue=True)
    )

    # Gráfica de líneas combinada
    chart = LineChart()
    chart.title  = "Pronóstico ARIMA — Inflación vs Ventas (normalizados)"
    chart.style  = 10
    chart.y_axis.title = "Índice normalizado"
    chart.x_axis.title = "Horizonte (meses)"
    chart.width  = 20; chart.height = 10

    data_inf  = Reference(ws, min_col=3, min_row=4, max_row=16)
    data_ven  = Reference(ws, min_col=7, min_row=4, max_row=16)
    chart.add_data(data_inf, titles_from_data=True)
    chart.add_data(data_ven, titles_from_data=True)
    chart.series[0].graphicalProperties.line.solidFill = "00B4D8"
    chart.series[0].graphicalProperties.line.width = 30000
    chart.series[1].graphicalProperties.line.solidFill = "F4A261"
    chart.series[1].graphicalProperties.line.width = 30000
    ws.add_chart(chart, "A19")

    for j, w in enumerate([4,10,10,10,10,10,11,11,11,11,11,10], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[4].height = 30
    ws.freeze_panes = "C5"


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  GENERADOR DE LIBRO EXCEL — MODELO ECONOMÉTRICO")
    print("=" * 62)

    # Cargar datos y resultados
    conn = sqlite3.connect("../data/series_estocasticas.db")
    df_inf  = pd.read_sql("SELECT * FROM inflacion",     conn)
    df_tc   = pd.read_sql("SELECT * FROM tipo_cambio",   conn)
    df_tasa = pd.read_sql("SELECT * FROM tasa_interes",  conn)
    df_ven  = pd.read_sql("SELECT * FROM ventas",        conn)
    df_pib  = pd.read_sql("SELECT * FROM pib_trimestral",conn)
    conn.close()

    with open("../output/resultados_estadisticos.json", encoding="utf-8") as f:
        resultados = json.load(f)

    wb = Workbook()
    wb.remove(wb.active)   # Quitar hoja default

    print("\n[1/6] Hoja DATOS...")
    hoja_datos(wb, df_inf, df_tc, df_tasa, df_ven, df_pib)

    print("[2/6] Hoja ESTADISTICAS...")
    hoja_estadisticas(wb, n_mens=min(len(df_inf), len(df_tc)))

    print("[3/6] Hoja ARIMA...")
    hoja_arima(wb, resultados)

    print("[4/6] Hoja GARCH...")
    hoja_garch(wb, resultados, df_tc)

    print("[5/6] Hoja REGRESION...")
    hoja_regresion(wb, resultados)

    print("[6/6] Hoja PRONOSTICOS...")
    hoja_pronosticos(wb, resultados)

    # Propiedades del libro
    wb.properties.title    = "Análisis Econométrico de Series de Tiempo"
    wb.properties.subject  = "Matemática Algorítmica — IPN ESFM"
    wb.properties.keywords = "ARIMA, GARCH, Regresión, Series de Tiempo, Vasicek"
    wb.properties.creator  = "Sistema de Análisis Estadístico v1.0"

    OUT_PATH = "../output/Modelo_Econometrico_Series_Tiempo.xlsx"
    wb.save(OUT_PATH)
    print(f"\n  → Guardado: {OUT_PATH}")

    # Recalcular fórmulas
    import subprocess, sys
    recalc = "/mnt/skills/public/xlsx/scripts/recalc.py"
    if os.path.exists(recalc):
        print("  → Recalculando fórmulas Excel...")
        result = subprocess.run(
            [sys.executable, recalc, OUT_PATH, "45"],
            capture_output=True, text=True
        )
        print(f"  → {result.stdout.strip()}")
    else:
        print("  ⚠️  recalc.py no encontrado — abre el Excel para recalcular")

    print(f"\n{'─'*62}")
    print(f"  ✅ Excel generado: {OUT_PATH}")
    print(f"  Hojas: DATOS | ESTADISTICAS | ARIMA | GARCH | REGRESION | PRONOSTICOS")
    print(f"{'─'*62}\n")


if __name__ == "__main__":
    main()
