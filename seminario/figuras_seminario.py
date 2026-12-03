"""Gráficos do seminário, lidos das tabelas que o notebook mineracao_bets.ipynb grava em outputs/tabelas.

Uso (na raiz do repositório):  python seminario/figuras_seminario.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TABELAS = RAIZ / "outputs" / "tabelas"
SAIDA = Path(__file__).resolve().parent / "figuras"
SAIDA.mkdir(exist_ok=True)

PAPEL, TINTA, SUAVE, LINHA = "#F5F3EE", "#14202E", "#4A5666", "#D8D3C8"
AZUL, LARANJA, AZUL_CLARO = "#2A78D6", "#EB6834", "#9CC2EE"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 17, "text.color": TINTA, "axes.labelcolor": TINTA,
    "xtick.color": SUAVE, "ytick.color": TINTA, "axes.edgecolor": LINHA,
    "figure.facecolor": PAPEL, "axes.facecolor": PAPEL, "savefig.facecolor": PAPEL,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": LINHA, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def br(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "\u2212")


def salvar(fig, nome):
    fig.savefig(SAIDA / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. Margem média por operador, na janela em que todos coexistem (mesma regra do notebook)
operadores = pd.read_csv(TABELAS / "margem_por_operador.csv")
inicio = operadores.groupby("operador")["ano_temporada"].min().max()
fim = operadores.groupby("operador")["ano_temporada"].max().min()
janela = operadores[operadores["ano_temporada"].between(inicio, fim)]
media = janela.groupby("operador")["margem_media_pct"].mean().round(2).sort_values()
assert (media.idxmin(), media.min()) == ("Pinnacle", 2.41) and (media.idxmax(), media.max()) == ("Interwetten", 6.51)
media = media.drop("Média de mercado")
fig, ax = plt.subplots(figsize=(8, 5.4))
cores = [LARANJA if nome == "Bet365" else AZUL for nome in media.index]
ax.barh(media.index, media.values, color=cores, height=0.62)
for i, valor in enumerate(media.values):
    ax.text(valor + 0.1, i, br(valor, 2) + "%", va="center", fontsize=17, color=TINTA)
ax.set_xlim(0, media.max() * 1.22)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlabel(f"Margem média por partida ({inicio}/{str(inicio + 1)[-2:]} a {fim}/{str(fim + 1)[-2:]})")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
salvar(fig, "margem_operadores")

# 2. Margem da Bet365 por divisão: 1ª x 2ª em cada país
divisoes = pd.read_csv(TABELAS / "margem_por_divisao.csv")
paises = divisoes.pivot(index="pais", columns="divisao", values="margem_media_pct")
paises = paises.sort_values("1ª divisão")
fig, ax = plt.subplots(figsize=(8, 5.4))
y = np.arange(len(paises))
ax.hlines(y, paises["1ª divisão"], paises["2ª divisão"], color=LINHA, lw=5, zorder=1)
ax.scatter(paises["1ª divisão"], y, s=220, color=AZUL, zorder=3, label="1ª divisão")
ax.scatter(paises["2ª divisão"], y, s=220, color=LARANJA, marker="s", zorder=3, label="2ª divisão")
for i, (a, b) in enumerate(zip(paises["1ª divisão"], paises["2ª divisão"])):
    ax.text(b + 0.12, i, f"+{br(b - a, 2)} p.p.", va="center", fontsize=16, color=SUAVE)
ax.set_yticks(y, paises.index)
ax.set_xlim(4.4, 8.9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlabel("Margem média da Bet365 (2005/06 a 2024/25)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False, fontsize=16)
salvar(fig, "margem_divisoes")

# 3. Retorno médio por real apostado, por faixa de cotação
retorno = pd.read_csv(TABELAS / "retorno_por_faixa_cotacao.csv")
fig, ax = plt.subplots(figsize=(11, 5.6))
x = np.arange(len(retorno))
valores = 100 * retorno["retorno_medio"]
erro = [100 * (retorno["retorno_medio"] - retorno["ic95_inferior"]),
        100 * (retorno["ic95_superior"] - retorno["retorno_medio"])]
ax.bar(x, valores, color=LARANJA, width=0.62, zorder=2)
ax.errorbar(x, valores, yerr=erro, fmt="none", ecolor=TINTA, elinewidth=1.6, capsize=7, zorder=3)
for i, (valor, inferior) in enumerate(zip(valores, 100 * retorno["ic95_inferior"])):
    ax.text(i, inferior - 0.9, br(valor) + "%", ha="center", va="top", fontsize=18, fontweight="bold", color=TINTA)
ax.axhline(0, color=TINTA, lw=1.2)
ax.set_xticks(x, retorno["faixa_cotacao"])
ax.set_xlabel("Faixa de cotação (Bet365)")
ax.set_ylabel("Retorno médio por real apostado")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: br(v, 0) + "%"))
ax.set_ylim(-37, 2)
ax.grid(axis="x", visible=False)
salvar(fig, "retorno_faixas")

# 4. Acurácia no teste: modelos x mercado
metricas = pd.read_csv(TABELAS / "metricas.csv")
nomes = {"Sempre mandante": "Sempre o mandante", "Mercado (favorito Bet365)": "Mercado (favorito Bet365)"}
linhas = metricas[metricas["modelo"].isin(["Sempre mandante", "Mercado (favorito Bet365)"])
                  | metricas["variante"].isin(["A", "B"])].copy()
linhas["rotulo"] = [nomes.get(m, f"{m} ({v})") for m, v in zip(linhas["modelo"], linhas["variante"])]
linhas = linhas.sort_values("acuracia")
fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(linhas))
mercado = linhas.loc[linhas["modelo"] == "Mercado (favorito Bet365)", "acuracia"].iloc[0]
ax.axvline(100 * mercado, color=LARANJA, lw=1.6, ls=(0, (5, 4)), zorder=1)
for i, (_, r) in enumerate(linhas.iterrows()):
    if r["modelo"] == "Mercado (favorito Bet365)":
        cor, marca, borda = LARANJA, "D", LARANJA
    elif r["variante"] == "A":
        cor, marca, borda = AZUL, "o", AZUL
    elif r["variante"] == "B":
        cor, marca, borda = PAPEL, "o", AZUL
    else:
        cor, marca, borda = SUAVE, "s", SUAVE
    ax.hlines(i, 40, 100 * r["acuracia"], color=LINHA, lw=2, zorder=1)
    ax.scatter(100 * r["acuracia"], i, s=240, color=cor, edgecolors=borda, linewidths=2.5, marker=marca, zorder=3)
    ax.text(55.0, i, br(100 * r["acuracia"]) + "%", va="center", fontsize=17,
            fontweight="bold" if marca == "D" else "normal", color=LARANJA if marca == "D" else TINTA)
ax.set_yticks(y, linhas["rotulo"])
ax.set_xlim(40, 57.2)
ax.set_xticks(range(40, 56, 2))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlabel("Acurácia no teste (5.300 partidas, 2022/23 a 2024/25)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
salvar(fig, "acuracia_modelos")

# 5. Diferença modelo - mercado, com intervalo de confiança de 95% (bootstrap pareado)
comp = pd.read_csv(TABELAS / "comparacao_com_mercado.csv")
comp["rotulo"] = comp["modelo"] + " (" + comp["variante"] + ")"
comp = comp.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.axvspan(0, 1.2, color="#E6F0FB", zorder=0)
ax.axvline(0, color=TINTA, lw=1.4, zorder=1)
for i, r in comp.iterrows():
    cor = AZUL if r["variante"] == "A" else "#1D5FB0"
    ax.hlines(i, r["ic95_inferior_pp"], r["ic95_superior_pp"], color=cor, lw=4, zorder=2)
    ax.scatter(r["diferenca_pp"], i, s=200, color=cor if r["variante"] == "A" else PAPEL,
               edgecolors=cor, linewidths=2.5, zorder=3)
ax.set_yticks(range(len(comp)), comp["rotulo"])
ax.set_xlim(-3, 1.2)
ax.text(0.6, len(comp) - 0.45, "modelo\nmelhor", ha="center", va="top", fontsize=15, color="#1D5FB0")
ax.text(-1.5, len(comp) - 0.45, "mercado melhor", ha="center", va="top", fontsize=15, color=SUAVE)
ax.set_ylim(-0.6, len(comp) - 0.2)
ax.set_xticks([-3, -2, -1, 0, 1])
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: br(v, 0) + " p.p."))
ax.set_xlabel("Diferença de acurácia em relação ao mercado (IC de 95%)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
salvar(fig, "diferenca_mercado")

print("Figuras salvas em", SAIDA)
