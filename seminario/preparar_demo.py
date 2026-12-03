"""Prepara a base da demonstração ao vivo (seminario/dados_demo.parquet).

Repete, com as mesmas funções de src/utils.py, os passos do notebook
mineracao_bets.ipynb que vão da coleta até a matriz de atributos sem vazamento
(seções 2 a 5), e grava o resultado num arquivo só. Assim a demonstração roda
em segundos e sem internet. Confere no fim que o funil bate com o do notebook.

Uso (na raiz do repositório):  python seminario/preparar_demo.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import utils  # noqa: E402

SAIDA = Path(__file__).resolve().parent / "dados_demo.parquet"

# Coleta (usa o cache de data/raw quando existe) e leitura das ligas principais
utils.baixar_temporadas(utils.LIGAS_PRINCIPAIS + utils.LIGAS_SEGUNDAS, utils.TEMPORADAS_TODAS)
base, _ = utils.carregar_base_bruta(utils.LIGAS_PRINCIPAIS, utils.TEMPORADAS_TODAS)
base, relatorio_datas = utils.preparar_datas(base)
assert relatorio_datas["datas_nao_convertidas"] == 0

# Padronização dos nomes das equipes (mesma regra do notebook: só colisões)
diagnostico = utils.diagnosticar_equipes(base, limiar=0.80)
base = utils.aplicar_mapeamento_equipes(base, utils.mapeamento_por_colisao(diagnostico, base))

# Filtros: resultado válido e cotação completa da Bet365 na amostra
COLUNAS_B365 = utils.colunas_operador(base, utils.OPERADORES["Bet365"])
aquecimento = base[(base["ano_temporada"] < 2005) & base["FTR"].isin(["H", "D", "A"])].copy()
amostra = base[(base["ano_temporada"] >= 2005) & base["FTR"].isin(["H", "D", "A"])].copy()
amostra = amostra[utils.probabilidades_normalizadas(amostra, COLUNAS_B365).notna().all(axis=1).to_numpy()]

# Mercado: cotações, probabilidades normalizadas, margem e favorito
_, margem = utils.implicitas_e_margem(amostra, COLUNAS_B365)
probabilidades = utils.probabilidades_normalizadas(amostra, COLUNAS_B365)
mercado = amostra[["partida_id"]].copy().reset_index(drop=True)
mercado[["prob_H", "prob_D", "prob_A"]] = probabilidades.to_numpy()
mercado["margem"] = margem.to_numpy()
mercado[["cot_H", "cot_D", "cot_A"]] = amostra[COLUNAS_B365].to_numpy()
mercado["favorito"] = np.array(utils.CLASSES)[mercado[["prob_H", "prob_D", "prob_A"]].to_numpy().argmax(axis=1)]

# Atributos históricos sem vazamento: médias móveis com shift(1) e Elo pré-jogo
historico = pd.concat([aquecimento, amostra], ignore_index=True)
historico = historico.sort_values(["data", "horario", "Div", "HomeTeam"], kind="mergesort").reset_index(drop=True)
longo = utils.medias_moveis(utils.formato_longo(historico))
elo = utils.calcular_elo(historico, k=20.0, vantagem_mando=60.0, elo_inicial=1500.0, fator_regressao=1 / 3)
atributos = utils.montar_matriz_atributos(historico, longo, elo)
COLUNAS_ATRIBUTOS = utils.colunas_de_atributos(atributos)
assert not [c for c in COLUNAS_ATRIBUTOS
            if any(c == p or c.startswith(p + "_") for p in utils.COLUNAS_PROIBIDAS)]

# Junta tudo e aplica os mesmos filtros da modelagem
dados = atributos.merge(historico[["partida_id", "FTR", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]],
                        on="partida_id", how="left")
dados = dados.merge(mercado, on="partida_id", how="left")
dados = dados[dados["ano_temporada"].between(2005, 2024)]
dados = dados[dados[["prob_H", "prob_D", "prob_A"]].notna().all(axis=1)]
dados = dados[(dados["jogos_anteriores_mandante"] >= 5) & (dados["jogos_anteriores_visitante"] >= 5)]
dados = dados.sort_values(["data", "partida_id"], kind="mergesort").reset_index(drop=True)

# Confere com o funil gravado pelo notebook principal
funil = pd.read_csv(RAIZ / "outputs" / "tabelas" / "funil_filtros.csv").set_index("etapa")["n"]
assert len(dados) == funil["ambos os times com >= 5 jogos anteriores"], len(dados)

colunas = (["partida_id", "data", "Div", "ano_temporada", "HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG",
            "cot_H", "cot_D", "cot_A", "prob_H", "prob_D", "prob_A", "margem", "favorito"]
           + COLUNAS_ATRIBUTOS)
dados[colunas].to_parquet(SAIDA, index=False, compression="zstd")
print(f"{len(dados):,} partidas e {len(COLUNAS_ATRIBUTOS)} atributos gravados em {SAIDA}".replace(",", "."))
print(f"Tamanho: {SAIDA.stat().st_size / 1e6:.1f} MB")
