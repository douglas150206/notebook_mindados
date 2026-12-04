"""Gera a apresentação do seminário (PowerPoint, abre no Google Apresentações).

Todos os números vêm das tabelas que o notebook mineracao_bets.ipynb grava em
outputs/tabelas, e todos os gráficos são as figuras que o próprio notebook gera em
outputs/figuras/apresentacao_*.png (uma em cada seção: 4.1, 4.2, 4.5, 7.2 e 7.4).
Assim, cada gráfico dos slides é exatamente o gráfico que aparece no notebook.

Uso (na raiz do repositório, depois de executar o notebook):
    python seminario/gerar_pptx.py
"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
TABELAS = RAIZ / "outputs" / "tabelas"
FIGURAS = RAIZ / "outputs" / "figuras"            # figuras geradas pelo notebook
SAIDA = Path(__file__).resolve().parent / "Seminario_Eficiencia_Cotacoes.pptx"

# Paleta e tipografia
TINTA, PAPEL, CARTAO, LINHA = "#14202E", "#F5F3EE", "#FCFBF8", "#D8D3C8"
SUAVE, SUAVE_ESCURO = "#4A5666", "#C3CDD8"
AZUL, AZUL_TEXTO, AZUL_CLARO, AZUL_FUNDO = "#2A78D6", "#1D5FB0", "#6FA8EC", "#E6F0FB"
LARANJA, LARANJA_TEXTO, LARANJA_CLARO, LARANJA_FUNDO = "#EB6834", "#B5481A", "#F3946B", "#FBE9E0"
CARTAO_ESCURO, BORDA_ESCURA = "#1D2B3C", "#2E3E52"
TITULO, TEXTO, MONO = "Space Grotesk", "Inter", "JetBrains Mono"

# A tela é desenhada em px de um quadro de 1920 x 1080 (margens de 128 px)
EMU_POR_PX = 6350


def px(valor):
    return Emu(int(round(valor * EMU_POR_PX)))


def rgb(hexa):
    return RGBColor.from_string(hexa.lstrip("#"))


def br(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "−")


def milhar(n):
    return f"{int(n):,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Números (todos lidos das tabelas do notebook)
# ---------------------------------------------------------------------------
funil = pd.read_csv(TABELAS / "funil_filtros.csv").set_index("etapa")["n"]
N_TOTAL = funil["matriz de atributos completa"]
N_AMOSTRA = funil["temporadas 2005/06 a 2024/25"]
N_MODELAGEM = funil["ambos os times com >= 5 jogos anteriores"]

metricas = pd.read_csv(TABELAS / "metricas.csv")
N_TESTE = int(metricas["n_teste"].iloc[0])
N_TREINO = N_MODELAGEM - N_TESTE
acc = {(m, v): a for m, v, a in zip(metricas["modelo"], metricas["variante"], metricas["acuracia"])}
ACC_MERCADO = acc[("Mercado (favorito Bet365)", "—")]
ACC_MANDANTE = acc[("Sempre mandante", "—")]
modelos_a = metricas[metricas["variante"] == "A"].set_index("modelo")["acuracia"]
MELHOR_A, ACC_MELHOR_A = modelos_a.idxmax(), modelos_a.max()

operadores = pd.read_csv(TABELAS / "margem_por_operador.csv")
inicio = operadores.groupby("operador")["ano_temporada"].min().max()
fim = operadores.groupby("operador")["ano_temporada"].max().min()
janela = operadores[operadores["ano_temporada"].between(inicio, fim)]
margem_op = janela.groupby("operador")["margem_media_pct"].mean().round(2)
OP_MIN, MARGEM_MIN = margem_op.idxmin(), margem_op.min()
OP_MAX, MARGEM_MAX = margem_op.idxmax(), margem_op.max()
JANELA = f"{inicio}/{str(inicio + 1)[-2:]} a {fim}/{str(fim + 1)[-2:]}"
bet365 = operadores[operadores["operador"] == "Bet365"].set_index("temporada")["margem_media_pct"]
B365_INICIO, B365_FIM = bet365.iloc[0], bet365.iloc[-1]

divisoes = pd.read_csv(TABELAS / "margem_por_divisao.csv")
paises = divisoes.pivot(index="pais", columns="divisao", values="margem_media_pct")
dif_div = paises["2ª divisão"] - paises["1ª divisão"]
PAISES_2A_MAIOR, DIF_DIV_MEDIA = int((dif_div > 0).sum()), dif_div.mean()

retorno = pd.read_csv(TABELAS / "retorno_por_faixa_cotacao.csv").set_index("faixa_cotacao")
RET_FAVORITO, RET_AZARAO = 100 * retorno["retorno_medio"].iloc[0], 100 * retorno["retorno_medio"].iloc[-1]
FAIXA_FAVORITO, FAIXA_AZARAO = retorno.index[0], retorno.index[-1]
SEMPRE_NEGATIVO = bool((retorno["ic95_superior"] < 0).all())

calib = pd.read_csv(TABELAS / "calibracao.csv").set_index("faixa")
C_PREV, C_OBS = 100 * calib.loc["0% a 10%", "prob_media_prevista"], 100 * calib.loc["0% a 10%", "frequencia_observada"]
C_PREV_FAV, C_OBS_FAV = 100 * calib.loc["80% a 90%", "prob_media_prevista"], 100 * calib.loc["80% a 90%", "frequencia_observada"]

comp = pd.read_csv(TABELAS / "comparacao_com_mercado.csv")
N_SUPERA = int(comp["supera_mercado"].sum())
A_TODOS_ABAIXO = bool((comp.loc[comp["variante"] == "A", "ic95_superior_pp"] < 0).all())
B_CRUZA_ZERO = bool(((comp.loc[comp["variante"] == "B", "ic95_inferior_pp"] < 0)
                     & (comp.loc[comp["variante"] == "B", "ic95_superior_pp"] > 0)).sum())
DIST_MELHOR_A = -comp.loc[comp["variante"] == "A", "diferenca_pp"].max()
MELHOR_B = comp.loc[comp["variante"] == "B"].sort_values("diferenca_pp").iloc[-1]

consist = pd.read_csv(TABELAS / "consistencia_temporada_liga.csv")
recortes = consist.groupby(["variante", "modelo"])["modelo_melhor_acuracia"].agg(["sum", "count"])
N_RECORTES = int(recortes["count"].iloc[0])
MAX_RECORTES_A = int(recortes.loc["A", "sum"].max())

importancia = pd.read_csv(TABELAS / "importancia_floresta.csv")
TOP_ATRIBUTO = importancia.iloc[0]["atributo"]

vazamento = pd.read_csv(TABELAS / "verificacao_vazamento.csv")
VAZ_AMOSTRAS, VAZ_CONFEREM = int(vazamento["amostras"].sum()), int(vazamento["conferem"].sum())

validacao = pd.read_csv(TABELAS / "validacao_hiperparametros.csv")
TEMPORADAS_VALIDACAO = [c.replace("log_loss_", "") for c in validacao.columns if c.startswith("log_loss_2")]

# Partida usada na demonstração ao vivo (seminario/demo_ao_vivo.ipynb)
demo = pd.read_parquet(Path(__file__).resolve().parent / "dados_demo.parquet")
DEMO = demo[(demo["HomeTeam"] == "Real Madrid") & (demo["AwayTeam"] == "Barcelona")
            & (demo["data"] == "2024-10-26")].iloc[0]
DEMO_PLACAR = f"{DEMO['HomeTeam']} {int(DEMO['FTHG'])} x {int(DEMO['FTAG'])} {DEMO['AwayTeam']}"

DEMO_COT = [float(DEMO[c]) for c in ("cot_H", "cot_D", "cot_A")]
DEMO_SOMA = sum(1 / c for c in DEMO_COT)

# Números de apoio usados nos textos e no roteiro
linha_mercado = metricas[metricas["modelo"] == "Mercado (favorito Bet365)"].iloc[0]
LL_MERCADO, RPS_MERCADO = linha_mercado["log_loss"], linha_mercado["rps"]
LL_MELHOR_A = metricas[(metricas["variante"] == "A") & (metricas["modelo"] == MELHOR_A)]["log_loss"].iloc[0]
modelos_ab = metricas[metricas["variante"].isin(["A", "B"])]
MERCADO_MELHOR_PROB = bool((modelos_ab["log_loss"] > LL_MERCADO).all() and (modelos_ab["rps"] > RPS_MERCADO).all())
ACC_MELHOR_B = modelos_ab[modelos_ab["variante"] == "B"]["acuracia"].max()
EMPATES_TESTE = 100 * linha_mercado["suporte_D"] / N_TESTE
EMPATES_FAVORITO = linha_mercado["empates_previstos_pct"]          # já em %
JOGOS_ATRAS = round((ACC_MERCADO - ACC_MELHOR_A) * N_TESTE)
N_APOSTAS = int(retorno["n_apostas"].sum())
IC_AZARAO = (100 * retorno["ic95_inferior"].iloc[-1], 100 * retorno["ic95_superior"].iloc[-1])
RAZAO_MARGEM = MARGEM_MAX / MARGEM_MIN
MARGEM_BET365 = margem_op["Bet365"]
B_IC_MAX = comp.loc[comp["variante"] == "B", "ic95_superior_pp"].max()
P_MELHOR_A = comp.loc[(comp["variante"] == "A") & (comp["modelo"] == MELHOR_A), "mcnemar_p"].iloc[0]
P_B_MIN = comp.loc[comp["variante"] == "B", "mcnemar_p"].min()
FAIXAS_SUPERESTIMADAS = int((calib["ic95_superior"] < calib["prob_media_prevista"])
                            [calib["prob_media_prevista"] < 0.30].sum())
N_REAMOSTRAS = 2000   # parâmetro do bootstrap pareado no notebook (seção 7.4)

assert TOP_ATRIBUTO == "dif_elo" and N_SUPERA == 0 and A_TODOS_ABAIXO and SEMPRE_NEGATIVO
assert MERCADO_MELHOR_PROB and B_CRUZA_ZERO and P_B_MIN > 0.05 and FAIXAS_SUPERESTIMADAS == 3

# Exemplo didático de cotação (valores ilustrativos, não são de uma partida real)
EXEMPLO = [("Vitória do mandante", 1.80), ("Empate", 3.60), ("Vitória do visitante", 4.50)]
IMPLICITAS = [1 / c for _, c in EXEMPLO]
SOMA = sum(IMPLICITAS)
MARGEM_EXEMPLO = 100 * (SOMA - 1)

# ---------------------------------------------------------------------------
# Ferramentas de desenho
# ---------------------------------------------------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = px(1920), px(1080)
VAZIO = prs.slide_layouts[6]


def novo_slide(fundo=PAPEL):
    slide = prs.slides.add_slide(VAZIO)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(fundo)
    return slide


def texto(slide, x, y, w, h, paragrafos, tam=30, fonte=TEXTO, cor=TINTA, negrito=False,
          alinhar=PP_ALIGN.LEFT, ancora=MSO_ANCHOR.TOP, entrelinha=1.25, espaco=0):
    """paragrafos: texto, ou lista de parágrafos; cada parágrafo é texto ou lista de trechos
    (texto, {"negrito": bool, "cor": hex, "fonte": nome, "tam": px})."""
    caixa = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    quadro = caixa.text_frame
    quadro.word_wrap = True
    quadro.auto_size = MSO_AUTO_SIZE.NONE
    quadro.margin_left = quadro.margin_right = quadro.margin_top = quadro.margin_bottom = 0
    quadro.vertical_anchor = ancora
    if isinstance(paragrafos, str):
        paragrafos = [paragrafos]
    for i, paragrafo in enumerate(paragrafos):
        p = quadro.paragraphs[0] if i == 0 else quadro.add_paragraph()
        p.alignment = alinhar
        p.line_spacing = entrelinha
        if i:
            p.space_before = Pt(espaco / 2)
        trechos = [paragrafo] if isinstance(paragrafo, str) else paragrafo
        for trecho in trechos:
            conteudo, estilo = (trecho, {}) if isinstance(trecho, str) else trecho
            run = p.add_run()
            run.text = conteudo
            run.font.size = Pt(estilo.get("tam", tam) / 2)
            run.font.name = estilo.get("fonte", fonte)
            run.font.bold = estilo.get("negrito", negrito)
            run.font.color.rgb = rgb(estilo.get("cor", cor))
    return caixa


def sem_estilo_do_tema(objeto):
    """Remove o estilo herdado do tema (sombra e contorno padrão); cor e linha são definidas à mão."""
    estilo = objeto._element.find(qn("p:style"))
    if estilo is not None:
        objeto._element.remove(estilo)


def forma(slide, x, y, w, h, preenchimento=None, borda=None, raio=0, tipo=None, espessura=2):
    tipo = tipo or (MSO_SHAPE.ROUNDED_RECTANGLE if raio else MSO_SHAPE.RECTANGLE)
    s = slide.shapes.add_shape(tipo, px(x), px(y), px(w), px(h))
    sem_estilo_do_tema(s)
    if raio and tipo == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(0.5, raio / min(w, h))
    if preenchimento:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(preenchimento)
    else:
        s.fill.background()
    if borda:
        s.line.color.rgb = rgb(borda)
        s.line.width = Pt(espessura / 2)
    else:
        s.line.fill.background()
    return s


def linha(slide, x1, y1, x2, y2, cor=LINHA, espessura=2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    sem_estilo_do_tema(c)
    c.line.color.rgb = rgb(cor)
    c.line.width = Pt(espessura / 2)
    return c


def imagem(slide, nome, x, y, w=None, h=None):
    caminho = FIGURAS / f"{nome}.png"
    largura, altura = Image.open(caminho).size
    if w and not h:
        h = w * altura / largura
    elif h and not w:
        w = h * largura / altura
    slide.shapes.add_picture(str(caminho), px(x), px(y), px(w), px(h))
    return w, h


def cabecalho(slide, sobre, titulo, escuro=False):
    texto(slide, 128, 112, 1664, 36, sobre, tam=24, negrito=True, cor=AZUL_CLARO if escuro else AZUL_TEXTO)
    texto(slide, 128, 152, 1664, 90, titulo, tam=64, fonte=TITULO, negrito=True, cor=PAPEL if escuro else TINTA,
          entrelinha=1.05)


def rodape(slide, escuro=False):
    numero = len(prs.slides)                # o slide recém-criado é o último
    cor = SUAVE_ESCURO if escuro else SUAVE
    texto(slide, 128, 982, 1200, 34, "Eficiência das cotações · Mineração de Dados", tam=24, cor=cor)
    texto(slide, 1592, 982, 200, 34, str(numero), tam=24, cor=cor, alinhar=PP_ALIGN.RIGHT)


def cartao(slide, x, y, w, h, escuro=False, destaque=None):
    if destaque:
        return forma(slide, x, y, w, h, destaque[0], destaque[1], raio=20)
    if escuro:
        return forma(slide, x, y, w, h, CARTAO_ESCURO, BORDA_ESCURA, raio=20)
    return forma(slide, x, y, w, h, CARTAO, LINHA, raio=20)


def notas(slide, conteudo):
    slide.notes_slide.notes_text_frame.text = conteudo


def roteiro(fala, perguntas=None, transicao=None):
    """Notas do apresentador: fala, respostas para dúvidas prováveis e transição."""
    partes = ["FALA: " + fala]
    if perguntas:
        partes.append("SE PERGUNTAREM:\n" + "\n".join(f"- {p}" for p in perguntas))
    if transicao:
        partes.append("TRANSIÇÃO: " + transicao)
    return "\n\n".join(partes)


B_TODOS_CRUZAM = bool(((comp.loc[comp["variante"] == "B", "ic95_inferior_pp"] < 0)
                       & (comp.loc[comp["variante"] == "B", "ic95_superior_pp"] > 0)).all())
assert B_TODOS_CRUZAM

# ---------------------------------------------------------------------------
# 1. Capa
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
texto(s, 128, 236, 1100, 36, "Mineração de Dados · ADS · IFSP Câmpus Jacareí", tam=24, negrito=True, cor=AZUL_CLARO)
texto(s, 128, 284, 1100, 330, "Dá para vencer as casas de apostas com mineração de dados?", tam=88, fonte=TITULO,
      negrito=True, cor=PAPEL, entrelinha=1.02)
texto(s, 128, 640, 1060, 170,
      f"Analisamos {milhar(N_AMOSTRA)} partidas das cinco maiores ligas da Europa, de 2005/06 a 2024/25, para "
      "testar se as cotações são justas e se um modelo consegue prever melhor do que elas.", tam=30, cor=SUAVE_ESCURO)
texto(s, 128, 930, 1300, 36, "[Nomes do grupo] · [Professor(a)] · [data]", tam=24, cor=SUAVE_ESCURO)
# Decoração: três botões de aposta com as cotações do exemplo do slide 3
for i, ((rotulo, cot), sigla) in enumerate(zip(EXEMPLO, ["1", "X", "2"])):
    y = 292 + i * 132
    forma(s, 1340, y, 452, 108, CARTAO_ESCURO, BORDA_ESCURA, raio=20)
    forma(s, 1364, y + 26, 56, 56, AZUL_TEXTO, raio=28, tipo=MSO_SHAPE.OVAL)
    texto(s, 1364, y + 26, 56, 56, sigla, tam=30, fonte=MONO, negrito=True, cor=PAPEL, alinhar=PP_ALIGN.CENTER,
          ancora=MSO_ANCHOR.MIDDLE)
    texto(s, 1444, y + 34, 200, 40, rotulo.replace("Vitória do ", ""), tam=30, cor=SUAVE_ESCURO)
    texto(s, 1620, y + 26, 148, 56, br(cot, 2), tam=40, fonte=MONO, negrito=True, cor=PAPEL, alinhar=PP_ALIGN.RIGHT,
          ancora=MSO_ANCHOR.MIDDLE)
linha(s, 1340, 700, 1792, 700, BORDA_ESCURA, 2)
texto(s, 1340, 716, 452, 40, f"soma das chances: {br(100 * SOMA)}%", tam=24, fonte=MONO, cor=LARANJA_CLARO,
      alinhar=PP_ALIGN.RIGHT)
notas(s, roteiro(
    "Apresentador 1, cerca de 30 segundos. Boa noite, pessoal. Eu sou [nome] e, junto com [nomes], vamos apresentar "
    "o nosso trabalho de Mineração de Dados. Vocês já viram propaganda de bet em todo lugar: na camisa do time, no "
    "intervalo do jogo, no celular. A pergunta que a gente fez foi simples: com dados e um modelo de mineração de "
    "dados, dá para prever os jogos melhor do que a própria casa de apostas? Para responder, analisamos "
    f"{milhar(N_AMOSTRA)} partidas das cinco maiores ligas da Europa, ao longo de 20 temporadas. Esses botões à "
    f"direita são uma cotação de exemplo. Daqui a pouco vocês vão entender por que as chances somam "
    f"{br(100 * SOMA)}% e não 100%.",
    ["O que quer dizer 'eficiência' das cotações? Se as cotações já levam em conta toda a informação disponível, "
     "ninguém consegue, de forma consistente, prever melhor do que elas usando essa mesma informação. É isso que "
     "o trabalho testa."],
    "Para organizar a investigação, quebramos essa pergunta grande em três menores."))

# ---------------------------------------------------------------------------
# 2. As três perguntas
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "O que investigamos", "Três perguntas sobre as cotações")
perguntas = [
    ("01", "A margem da casa muda?", "Comparamos quanto cada casa cobra e se a 2ª divisão é mais cara que a 1ª."),
    ("02", "As zebras pagam menos?", "Verificamos se a casa exagera a chance das zebras: o viés favorito-azarão."),
    ("03", "Um modelo prevê melhor que a casa?", "Árvore de decisão, regressão logística e floresta aleatória "
                                                 "contra as cotações."),
]
for i, (num, perg, detalhe) in enumerate(perguntas):
    x = 128 + i * 565
    cartao(s, x, 300, 533, 400)
    texto(s, x + 40, 340, 453, 36, num, tam=24, fonte=MONO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 388, 453, 150, perg, tam=40, fonte=TITULO, negrito=True, entrelinha=1.1)
    texto(s, x + 40, 548, 453, 130, detalhe, tam=30, cor=SUAVE)
texto(s, 128, 760, 1664, 130,
      [[("Regra do projeto: ", {"negrito": True, "cor": TINTA}),
        "nenhum número foi digitado à mão. Tudo sai da execução do código, inclusive o que não se confirmou."]],
      tam=30, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 1, cerca de 1 minuto. A primeira pergunta é sobre a margem. Toda casa de apostas embute uma taxa "
    "na cotação, e a gente quis saber se essa taxa muda de uma casa para outra e entre a primeira e a segunda "
    "divisão. A segunda é sobre as zebras. Existe um fenômeno conhecido chamado viés favorito-azarão: a casa daria às "
    "zebras mais chance do que elas realmente têm e, por isso, pagaria menos do que deveria por elas. A terceira é a "
    "que mais tem a ver com a disciplina: treinamos três modelos de classificação que vimos em aula e colocamos eles "
    "para competir com as cotações. E tem uma regra que seguimos do começo ao fim: nenhum número desta apresentação "
    "foi digitado à mão. Tudo sai da execução do código, e se alguma hipótese não se confirmasse, a gente mostraria "
    "do mesmo jeito.",
    ["O que é o 'mercado'? São as cotações da Bet365. Quando comparamos acertos, o mercado é a estratégia de "
     "apostar sempre no favorito dela."],
    "Antes de responder, precisamos entender o que uma cotação está dizendo."))

# ---------------------------------------------------------------------------
# 3. Como funciona uma cotação
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Entendimento do negócio", "Toda cotação esconde uma chance e uma margem")
colunas = [("Resultado", 370), ("Cotação", 180), ("Chance da casa", 280), ("Chance justa", 230)]
x0, y0, altura = 128, 300, 92
forma(s, x0, y0, sum(w for _, w in colunas), altura, AZUL_FUNDO)
x = x0
for nome, w in colunas:
    texto(s, x + 24, y0, w - 48, altura, nome, tam=24, negrito=True, cor=AZUL_TEXTO, ancora=MSO_ANCHOR.MIDDLE,
          alinhar=PP_ALIGN.LEFT if nome == "Resultado" else PP_ALIGN.RIGHT)
    x += w
linhas_tabela = [(r, br(c, 2), br(100 / c) + "%", br(100 / c / SOMA) + "%") for r, c in EXEMPLO]
linhas_tabela.append(("Soma", "", br(100 * SOMA) + "%", "100,0%"))
for i, valores in enumerate(linhas_tabela):
    y = y0 + altura * (i + 1)
    soma = valores[0] == "Soma"
    linha(s, x0, y, x0 + 1060, y, TINTA if soma else LINHA, 2)
    x = x0
    for (nome, w), valor in zip(colunas, valores):
        destaque_soma = soma and nome == "Chance da casa"
        texto(s, x + 24, y, w - 48, altura, valor, tam=30, fonte=TEXTO if nome == "Resultado" else MONO,
              negrito=soma, cor=LARANJA_TEXTO if destaque_soma else TINTA, ancora=MSO_ANCHOR.MIDDLE,
              alinhar=PP_ALIGN.LEFT if nome == "Resultado" else PP_ALIGN.RIGHT)
        x += w
cartao(s, 1252, 300, 540, 460, destaque=(LARANJA_FUNDO, LARANJA_CLARO))
texto(s, 1292, 340, 460, 36, "MARGEM DA CASA", tam=24, fonte=MONO, negrito=True, cor=LARANJA_TEXTO)
texto(s, 1292, 388, 460, 120, br(MARGEM_EXEMPLO) + "%", tam=112, fonte=TITULO, negrito=True, cor=LARANJA_TEXTO)
texto(s, 1292, 556, 460, 190, f"As chances somam {br(100 * SOMA)}%, mas o certo seria 100%. Esse excesso é o lucro "
      "da casa.", tam=30, cor=TINTA)
texto(s, 128, 800, 1664, 110,
      [f"Chance da casa = 1 ÷ cotação. Chance justa = chance da casa ÷ {br(100 * SOMA)}%.",
       "Exemplo com cotações inventadas. No projeto, a mesma conta foi feita para cada partida e cada casa."],
      tam=24, cor=SUAVE, espaco=6)
rodape(s)
notas(s, roteiro(
    f"Apresentador 1, cerca de 1 minuto. Uma cotação de {br(EXEMPLO[0][1], 2)} quer dizer: se eu apostar 1 real e "
    f"acertar, recebo {br(EXEMPLO[0][1], 2)} de volta. Se a gente inverter a conta, 1 dividido por "
    f"{br(EXEMPLO[0][1], 2)}, dá {br(100 / EXEMPLO[0][1])}%: é a chance que a casa está dando para a vitória do "
    "mandante. Fazendo isso para os três resultados e somando, deveria dar 100%, porque um dos três vai acontecer. "
    f"Só que dá {br(100 * SOMA)}%. Esses {br(MARGEM_EXEMPLO)} pontos a mais são a margem, também chamada de "
    "overround: é o lucro garantido da casa, porque ela paga um pouco menos do que o justo em todos os resultados. "
    "Para tirar a margem e chegar na chance justa, basta dividir cada chance pela soma; aí sim fecha 100%. Essas "
    "cotações são inventadas, só para explicar. No projeto, fizemos exatamente essa conta para cada partida e para "
    "cada casa de apostas.",
    ["Por que dividir pela soma? Porque assim a margem é retirada na mesma proporção de todos os resultados, e as "
     "chances voltam a somar 100%. É o método mais comum, e foi o que usamos."],
    "Para fazer essa conta em milhares de jogos, a gente precisava de dados e de um método."))

# ---------------------------------------------------------------------------
# 4. Dados e CRISP-DM
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Entendimento e preparação dos dados", f"{milhar(N_AMOSTRA)} partidas, 20 temporadas, 5 ligas")
fases = ["Negócio", "Dados", "Preparação", "Modelagem", "Avaliação", "Implantação"]
for i, fase in enumerate(fases):
    x = 128 + i * 274
    seta = forma(s, x, 296, 290, 84, AZUL_TEXTO if i < 5 else SUAVE, tipo=MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON)
    texto(s, x + (52 if i else 28), 296, 210, 84, fase, tam=24, negrito=True, cor=PAPEL, alinhar=PP_ALIGN.CENTER,
          ancora=MSO_ANCHOR.MIDDLE)
texto(s, 128, 392, 1664, 70, "Seguimos o CRISP-DM, um roteiro de seis etapas muito usado em mineração de dados. "
      "A implantação foi o resumo enviado à JECET 2026.", tam=24, cor=SUAVE)
fatos = [
    ("Football-Data.co.uk", "Site gratuito: um arquivo por temporada com placar, estatísticas e cotações de várias casas"),
    ("5 grandes ligas", "Inglaterra, Espanha, Itália, Alemanha e França. As 2ª divisões só entram na análise da margem"),
    ("Bet365", "A única casa com cotações em todas as temporadas. É o nosso “mercado”"),
]
for i, (titulo, detalhe) in enumerate(fatos):
    x = 128 + i * 565
    cartao(s, x, 470, 533, 300)
    texto(s, x + 40, 506, 453, 60, titulo, tam=40, fonte=TITULO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 572, 453, 180, detalhe, tam=30, cor=SUAVE)
texto(s, 128, 800, 1664, 120,
      [[("Do dado bruto ao modelo: ", {"negrito": True, "cor": TINTA}),
        f"{milhar(N_TOTAL)} partidas válidas (2000/01 a 2024/25) → {milhar(N_AMOSTRA)} analisadas (2005/06 a "
        f"2024/25) → {milhar(N_MODELAGEM)} nos modelos (times com pelo menos 5 jogos anteriores). As 5 primeiras "
        "temporadas só servem para montar o histórico."]], tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 2, cerca de 1 minuto (se a demonstração ao vivo atrasar, encurte este slide). Para organizar o "
    "trabalho, usamos o CRISP-DM, que é um roteiro padrão de projetos de mineração de dados: entender o negócio, "
    "entender os dados, preparar, modelar, avaliar e implantar. No nosso caso, a implantação foi o resumo que "
    "mandamos para a JECET. Os dados vêm do Football-Data.co.uk, um site que publica, para cada temporada, o placar, "
    "as estatísticas e as cotações de várias casas. Pegamos as cinco maiores ligas da Europa e, depois da limpeza, "
    f"ficaram {milhar(N_AMOSTRA)} partidas entre 2005/06 e 2024/25. Os jogos de 2000 a 2005 não entram na análise: "
    "servem só de aquecimento, para que os times já tenham histórico quando a análise começa. A casa de referência é "
    "a Bet365, porque é a única com cotação em todo o período.",
    [f"Por que {milhar(N_MODELAGEM)} nos modelos, e não {milhar(N_AMOSTRA)}? Tiramos os jogos em que algum time "
     "tinha menos de 5 partidas anteriores na base: sem histórico, não há média para calcular.",
     "O que foi a limpeza? Datas em dois formatos diferentes, nomes de times padronizados e remoção de jogos sem "
     "resultado ou sem cotação da Bet365."],
    "Com os dados prontos, vamos à primeira pergunta: a margem muda?"))

# ---------------------------------------------------------------------------
# 5. Pergunta 1: margem
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 1 · resposta: sim", "A margem muda entre casas e divisões")
imagem(s, "apresentacao_margem_operadores", 128, 290, w=800)
imagem(s, "apresentacao_margem_divisoes", 992, 290, w=800)
texto(s, 128, 830, 800, 120,
      [[(f"A {OP_MIN} cobra {br(MARGEM_MIN, 2)}%; a {OP_MAX}, {br(MARGEM_MAX, 2)}%: {br(RAZAO_MARGEM)} vezes "
         "mais. ", {"negrito": True, "cor": TINTA}),
        f"Média de {JANELA}, quando todas as casas aparecem."]], tam=24, cor=SUAVE)
texto(s, 992, 830, 800, 120,
      [[(f"Na Bet365, a 2ª divisão é mais cara nos {PAISES_2A_MAIOR} países: ", {"negrito": True, "cor": TINTA}),
        f"{br(DIF_DIV_MEDIA, 2)} ponto percentual (p.p.) a mais, em média."]], tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 2, cerca de 1 minuto. No gráfico da esquerda, cada barra é a margem média de uma casa. Comparamos "
    f"só o período em que todas aparecem nos dados, de {JANELA}, para a comparação ser justa. A diferença é grande: "
    f"a {OP_MIN} cobra {br(MARGEM_MIN, 2)}% e a {OP_MAX}, {br(MARGEM_MAX, 2)}%, quase três vezes mais. Em laranja "
    f"está a Bet365, a casa que usamos como referência no resto do trabalho; ela fica no meio, com "
    f"{br(MARGEM_BET365, 2)}%. No gráfico da direita, cada linha é um país: a bolinha azul é a 1ª divisão e o "
    f"quadrado laranja é a 2ª. Nos {PAISES_2A_MAIOR} países o quadrado fica à direita, ou seja, a 2ª divisão é mais "
    f"cara: em média, {br(DIF_DIV_MEDIA, 2)} ponto percentual a mais. Um detalhe que aparece no gráfico de linhas da "
    "seção 4.1 do notebook: a margem "
    f"da Bet365 caiu bastante com o tempo, de {br(B365_INICIO)}% em 2005/06 para {br(B365_FIM)}% em 2024/25. Então a "
    "resposta da primeira pergunta é sim: a margem muda, e de forma consistente.",
    ["O que é ponto percentual? É a diferença direta entre duas porcentagens: de 6% para 7% é 1 ponto percentual.",
     "O que quer dizer 'consistente'? Os critérios foram definidos antes de olhar os resultados: diferença de pelo "
     "menos 0,5 ponto entre a casa mais barata e a mais cara, e a 2ª divisão mais cara em pelo menos 4 dos 5 "
     "países. Os dois foram atendidos.",
     "Por que a 2ª divisão é mais cara? Os dados mostram que é, mas o trabalho não testou o motivo. Uma hipótese é "
     "que ligas menores movimentam menos dinheiro e têm menos informação disponível, e a casa se protege cobrando "
     "mais.",
     "De onde vêm estes gráficos? Do notebook: o da esquerda é gerado na seção 4.1 e o da direita na seção 4.2, "
     "a partir das mesmas tabelas que aparecem lá."],
    "A margem existe em todo lugar. Mas será que ela pesa igual sobre todos os resultados?"))

# ---------------------------------------------------------------------------
# 6. Pergunta 2: viés favorito-azarão
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 2 · resposta: sim", "Quanto maior a cotação, mais se perde")
imagem(s, "apresentacao_retorno_faixas", 128, 296, w=1100)
fatos = [
    (br(RET_FAVORITO) + "%", f"em média, por real apostado nos favoritos (cotação {FAIXA_FAVORITO})", AZUL_TEXTO),
    (br(RET_AZARAO) + "%", f"em média, por real apostado nas zebras (cotação {FAIXA_AZARAO})", LARANJA_TEXTO),
    (f"{br(C_PREV)}% → {br(C_OBS)}%", f"a casa dava {br(C_PREV)}% de chance às maiores zebras; elas aconteceram "
                                      f"só {br(C_OBS)}% das vezes", TINTA),
]
for i, (numero, legenda, cor) in enumerate(fatos):
    y = 310 + i * 196
    texto(s, 1292, y, 500, 76, numero, tam=64, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1292, y + 84, 500, 100, legenda, tam=24, cor=SUAVE)
texto(s, 128, 881, 1100, 80, "Cada barra: quanto se ganha ou perde, em média, apostando R$ 1 em todos os resultados "
      "daquela faixa. O traço preto é a margem de erro (intervalo de confiança de 95%).", tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 2, cerca de 1 minuto e 15 segundos. Aqui fizemos uma simulação simples: apostamos 1 real em todos "
    f"os resultados possíveis de todas as partidas, o que dá {milhar(N_APOSTAS)} apostas, e separamos por faixa de "
    "cotação. Cada barra mostra o retorno médio. Primeiro: todas as barras estão abaixo de zero, o que já era "
    "esperado, porque a margem garante o lucro da casa. Mas o ponto principal é outro: a perda aumenta à medida que "
    f"a cotação sobe. Nos favoritos, com cotação {FAIXA_FAVORITO}, a perda média é de {br(-RET_FAVORITO)}%. Nas "
    f"zebras, com cotação {FAIXA_AZARAO}, chega a {br(-RET_AZARAO)}%. O traço preto em cada barra é o intervalo de "
    "confiança de 95%, que funciona como uma margem de erro: mostra entre quais valores o resultado verdadeiro "
    "provavelmente está. Nas zebras ele é bem comprido, porque há menos apostas nessa faixa, mas mesmo assim fica "
    f"inteiro abaixo de zero. Os números à direita mostram a causa: quando a casa dava {br(C_PREV)}% de chance a um "
    f"resultado, ele aconteceu só {br(C_OBS)}% das vezes. Ou seja, a casa exagera a chance das zebras e, por isso, "
    "paga menos por elas. Isso é o viés favorito-azarão, e a resposta da segunda pergunta também é sim.",
    [f"E os favoritos? Acontece o contrário: resultados com 80% a 90% de chance (média de {br(C_PREV_FAV)}%) "
     f"aconteceram {br(C_OBS_FAV)}% das vezes.",
     f"Isso foi testado estatisticamente? Sim. Nas {FAIXAS_SUPERESTIMADAS} faixas com menos de 30% de chance, a "
     "frequência real ficou abaixo da prevista mesmo considerando a margem de erro. Uma regressão logística "
     "confirmou o mesmo padrão.",
     f"Por que a margem de erro das zebras vai de {br(IC_AZARAO[0])}% a {br(IC_AZARAO[1])}%? Porque há poucas "
     "apostas com cotação acima de 10 e os prêmios são altos, então o resultado varia muito. Mesmo assim, o "
     "intervalo inteiro é negativo.",
     "De onde vem este gráfico? Da seção 4.5 do notebook, que o gera a partir da tabela de retorno por faixa de "
     "cotação."],
    "Até aqui olhamos só as cotações. Agora vem a parte de mineração de dados: será que um modelo faz melhor?"))

# ---------------------------------------------------------------------------
# 7. Preparação: atributos sem vazamento
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Preparação dos dados", "Só entra o que se sabia antes do apito")
for i in range(5):
    x = 128 + i * 150
    forma(s, x, 300, 126, 100, AZUL_FUNDO, AZUL, raio=16)
    texto(s, x, 300, 126, 100, ["jogo", f"−{5 - i}"], tam=24, fonte=MONO, negrito=True, cor=AZUL_TEXTO,
          alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE, entrelinha=1.0)
seta = forma(s, 884, 322, 120, 56, LINHA, tipo=MSO_SHAPE.RIGHT_ARROW)
forma(s, 1036, 284, 420, 132, LARANJA_FUNDO, LARANJA, raio=20, espessura=4)
texto(s, 1036, 284, 420, 132, "Partida a prever", tam=40, fonte=TITULO, negrito=True, cor=LARANJA_TEXTO,
      alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE)
texto(s, 128, 416, 726, 60, "usa a média destes jogos (5 ou 10)", tam=24, cor=AZUL_TEXTO, alinhar=PP_ALIGN.CENTER)
texto(s, 1036, 428, 756, 60, "nunca usa gols, chutes ou cartões deste jogo", tam=24, cor=LARANJA_TEXTO)
atributos = [
    ("Médias dos últimos jogos", "Gols, chutes, escanteios e pontos nos últimos 5 e 10 jogos. A média para no jogo "
                                 "anterior: o jogo do dia nunca entra na conta."),
    ("Elo: a força do time", "Uma nota que sobe quando o time vence e cai quando perde, atualizada jogo a jogo, "
                             "como no ranking do xadrez."),
    ("Forma e diferenças", "Como o time joga em casa e fora, se subiu de divisão e a diferença entre os dois times."),
    ("Conferido no código", f"Testes automáticos barram dados do próprio jogo, e {VAZ_CONFEREM} de {VAZ_AMOSTRAS} "
                            "médias refeitas à mão bateram."),
]
for i, (titulo, detalhe) in enumerate(atributos):
    x, y = 128 + (i % 2) * 848, 520 + (i // 2) * 200
    cartao(s, x, y, 816, 176)
    texto(s, x + 36, y + 24, 744, 50, titulo, tam=40, fonte=TITULO, negrito=True)
    texto(s, x + 36, y + 80, 744, 90, detalhe, tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 3, cerca de 1 minuto. Esse é o cuidado mais importante da preparação: evitar o vazamento de "
    "dados. Vazamento é quando o modelo, no treino, tem acesso a uma informação que não existiria na hora da "
    "previsão. É como fazer a prova já sabendo o gabarito: a nota fica ótima, mas não vale nada. No futebol, seria "
    "usar os gols ou os chutes do próprio jogo para prever o resultado dele. Por isso o modelo só recebe o que se "
    "sabia antes do apito. Calculamos a média dos últimos 5 e 10 jogos de cada time. No código, antes de tirar a "
    "média, deslocamos os dados uma posição, o comando shift(1), para que a média de hoje enxergue só até o jogo "
    "anterior. Também usamos o Elo, uma nota de força que sobe quando o time ganha e cai quando perde, como no "
    "xadrez. E não confiamos só na teoria: colocamos testes automáticos no código, que interrompem a execução se "
    f"aparecer alguma coluna do próprio jogo, e refizemos {VAZ_AMOSTRAS} médias à mão. As {VAZ_CONFEREM} bateram.",
    ["Como o Elo funciona? Cada time começa com 1.500 pontos. A cada jogo, quem ganha tira pontos de quem perde, "
     "e uma vitória sobre um time forte vale mais. Usamos K = 20, que controla quanto a nota muda por jogo, 60 "
     "pontos de vantagem para quem joga em casa, e, a cada nova temporada, a nota volta um terço do caminho em "
     "direção à média, porque os elencos mudam.",
     "O que é um teste automático (assert)? Uma linha de código que confere uma condição e interrompe tudo se ela "
     "falhar."],
    "Com esses atributos prontos, partimos para os modelos."))

# ---------------------------------------------------------------------------
# 8. Modelagem
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Modelagem", "Treino no passado, teste no futuro")
largura_total = 1664
treino_w = largura_total * 17 / 20
forma(s, 128, 296, treino_w - 8, 104, AZUL_TEXTO, raio=16)
forma(s, 128 + treino_w, 296, largura_total - treino_w, 104, LARANJA, raio=16)
texto(s, 160, 296, treino_w - 60, 104,
      [[("Treino ", {"negrito": True}), f"· 2005/06 a 2021/22 · {milhar(N_TREINO)} partidas"]],
      tam=30, cor=PAPEL, ancora=MSO_ANCHOR.MIDDLE)
texto(s, 128 + treino_w, 296, largura_total - treino_w, 104, [[("Teste", {"negrito": True})], f"{milhar(N_TESTE)}"],
      tam=24, cor=TINTA, alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE, entrelinha=1.0)
texto(s, 128, 412, 1664, 70, "A divisão segue o calendário: o modelo aprende com o passado e é avaliado em temporadas "
      "que nunca viu (2022/23 a 2024/25). O teste só é usado uma vez, no final.", tam=24, cor=SUAVE)
blocos = [
    ("3 modelos", "Árvore de decisão, regressão logística e floresta aleatória. A configuração de cada um foi "
                  f"escolhida testando em {', '.join(TEMPORADAS_VALIDACAO[:-1])} e {TEMPORADAS_VALIDACAO[-1]}, "
                  "ainda dentro do treino."),
    ("Variante A", "Só o histórico dos times: médias, Elo e forma. É ela que responde à pergunta do trabalho."),
    ("Variante B", "Histórico + as chances da Bet365. Mostra se o modelo acrescenta algo ao que a casa já sabe."),
]
for i, (titulo, detalhe) in enumerate(blocos):
    x = 128 + i * 565
    cartao(s, x, 490, 533, 340)
    texto(s, x + 40, 526, 453, 56, titulo, tam=40, fonte=TITULO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 594, 453, 220, detalhe, tam=24, cor=SUAVE, entrelinha=1.3)
texto(s, 128, 850, 1664, 90,
      [[("Adversário: ", {"negrito": True, "cor": TINTA}),
        "o “mercado”, ou seja, apostar sempre no favorito da Bet365. Medimos o % de acertos (acurácia) e a "
        "qualidade das probabilidades (log loss e RPS: quanto menor, melhor)."]],
      tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 3, cerca de 1 minuto. Aqui tem uma decisão importante: como separar treino e teste. Em muitos "
    "exercícios a gente sorteia os dados, mas aqui isso seria trapaça, porque o modelo aprenderia com jogos do "
    "futuro para prever jogos do passado. Então separamos pelo calendário: o modelo aprende com 17 temporadas, "
    f"{milhar(N_TREINO)} partidas, e é avaliado nas três últimas, {milhar(N_TESTE)} partidas que ele nunca viu. "
    "Usamos três modelos que vimos na disciplina: árvore de decisão, regressão logística e floresta aleatória. Para "
    "escolher a configuração de cada um, como a profundidade da árvore, testamos em temporadas de dentro do treino; "
    "o teste só foi aberto uma vez, no final. Fizemos duas versões: a A só conhece o histórico dos times; a B recebe "
    "também as chances da Bet365, para ver se o modelo consegue melhorar o que a casa já sabe. Para avaliar, além "
    "do percentual de acertos, usamos duas métricas de probabilidade. O log loss pune quem dá muita certeza e erra: "
    "dizer 90% de chance para algo que não acontece custa caro. O RPS considera a ordem dos resultados: prever "
    "vitória do mandante e dar empate é um erro menor do que prever mandante e dar visitante. Nas duas, quanto "
    "menor, melhor.",
    [f"Como a configuração foi escolhida? Para cada temporada de validação ({', '.join(TEMPORADAS_VALIDACAO)}), "
     "o modelo treina com as temporadas anteriores e é testado nela. Ficou a configuração com o menor log loss "
     "médio.",
     "Por que três modelos? São modelos clássicos de classificação, de complexidade crescente: a árvore gera "
     "regras simples, a regressão logística estima probabilidades e a floresta combina centenas de árvores."],
    "Agora vamos mostrar isso funcionando de verdade."))

# ---------------------------------------------------------------------------
# Demonstração ao vivo
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
cabecalho(s, "Demonstração", "Ao vivo: o modelo funcionando", escuro=True)
passos = [
    ("Uma partida real", f"{DEMO_PLACAR}: cotação, chance e margem"),
    ("Antes do apito", "O Elo e as médias dos últimos 5 jogos de cada time"),
    ("Treino em segundos", "Os 3 modelos aprendem só com 2005/06 a 2021/22"),
    ("Quem acerta mais", f"Modelos contra o mercado nas {milhar(N_TESTE)} partidas do teste"),
]
for i, (titulo, detalhe) in enumerate(passos):
    y = 300 + i * 150
    forma(s, 128, y + 12, 64, 64, AZUL_TEXTO, raio=32, tipo=MSO_SHAPE.OVAL)
    texto(s, 128, y + 12, 64, 64, str(i + 1), tam=30, fonte=TITULO, negrito=True, cor=PAPEL,
          alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE)
    texto(s, 224, y, 900, 50, titulo, tam=40, fonte=TITULO, negrito=True, cor=PAPEL)
    texto(s, 224, y + 58, 980, 80, detalhe, tam=30, cor=SUAVE_ESCURO)
cartao(s, 1252, 300, 540, 560, escuro=True)
texto(s, 1292, 340, 460, 36, "PLANO B", tam=24, fonte=MONO, negrito=True, cor=LARANJA_CLARO)
texto(s, 1292, 388, 460, 200, "Se algo falhar, o notebook já está salvo com todas as saídas: é só rolar a tela.",
      tam=30, cor=PAPEL)
texto(s, 1292, 620, 460, 220, [[("demo_ao_vivo.ipynb", {"fonte": MONO})], [("dados_demo.parquet", {"fonte": MONO})],
      "Roda sem internet, em menos de 1 minuto."], tam=24, cor=SUAVE_ESCURO, espaco=8)
rodape(s, escuro=True)
notas(s, roteiro(
    "Apresentador 3, cerca de 1 minuto e 30 segundos. ANTES DA AULA: abrir demo_ao_vivo.ipynb no Jupyter ou no "
    "Colab, com dados_demo.parquet na mesma pasta, rodar Executar tudo uma vez e deixar a aba aberta com o zoom "
    "aumentado (Ctrl +). AO VIVO, uma célula por vez, com Shift + Enter. "
    f"Célula 1: {DEMO_PLACAR}, em outubro de 2024. As cotações eram {br(DEMO_COT[0], 2)}, {br(DEMO_COT[1], 2)} e "
    f"{br(DEMO_COT[2], 2)}; as chances somam {br(100 * DEMO_SOMA)}%, ou seja, margem de {br(100 * (DEMO_SOMA - 1))}%, "
    f"e o favorito era o Real Madrid, com {br(100 * DEMO['prob_H'])}% de chance justa. "
    f"Célula 2: o que se sabia antes do jogo. Elo de {br(DEMO['elo_mandante'])} do Real contra "
    f"{br(DEMO['elo_visitante'])} do Barcelona: times muito parecidos. "
    "Célula 3: treinamos os três modelos só com o passado, em poucos segundos. "
    "Célula 4: a previsão de cada modelo ao lado da do mercado. Mostrem no gráfico quem deu mais chance para o que "
    "realmente aconteceu, a vitória do Barcelona. Mas um jogo só não prova nada, e é por isso que a última célula "
    f"olha as {milhar(N_TESTE)} partidas do teste. "
    "Célula 5: quem acerta mais. O mercado continua na frente, com os mesmos números do próximo slide. "
    "Se algo der errado, não tente consertar ao vivo: as saídas já estão salvas no notebook, é só rolar a tela.",
    ["Por que a demonstração é tão rápida, se o notebook completo leva minutos? Porque a coleta e a preparação dos "
     "dados já foram feitas e salvas no arquivo dados_demo.parquet; ao vivo só treinamos e avaliamos os modelos."],
    "Esse último resultado é exatamente o que vamos analisar agora."))

# ---------------------------------------------------------------------------
# 9. Pergunta 3: acurácia
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 3 · resposta: não", "Nenhum modelo acertou mais que o mercado")
imagem(s, "apresentacao_acuracia_modelos", 128, 290, w=1100)
fatos = [
    (br(100 * ACC_MERCADO) + "%", "de acertos do mercado (apostar sempre no favorito da Bet365)", LARANJA_TEXTO),
    (br(100 * ACC_MELHOR_A) + "%", f"do melhor modelo só com histórico ({MELHOR_A.lower()}, variante A)", AZUL_TEXTO),
    (br(100 * ACC_MANDANTE) + "%", "apostando sempre no time da casa", SUAVE),
]
for i, (numero, legenda, cor) in enumerate(fatos):
    y = 310 + i * 196
    texto(s, 1292, y, 500, 76, numero, tam=64, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1292, y + 84, 500, 100, legenda, tam=24, cor=SUAVE)
texto(s, 128, 860, 1100, 80, "Círculo cheio: variante A (só histórico). Círculo vazio: variante B (histórico + chances "
      f"da Bet365). Teste: {milhar(N_TESTE)} partidas, de 2022/23 a 2024/25.", tam=24, cor=SUAVE)
rodape(s)
notas(s, roteiro(
    "Apresentador 4, cerca de 1 minuto. Este gráfico resume a disputa. Cada ponto é o percentual de acertos nas "
    f"{milhar(N_TESTE)} partidas do teste, e a linha tracejada laranja é o mercado, com {br(100 * ACC_MERCADO)}%. "
    "Reparem que nenhum ponto passa dessa linha. O melhor modelo que usa só o histórico dos times, a "
    f"{MELHOR_A.lower()}, acertou {br(100 * ACC_MELHOR_A)}%. Para ter uma referência por baixo, apostar sempre no "
    f"mandante acerta {br(100 * ACC_MANDANTE)}%. Então os modelos aprenderam bastante: ficaram "
    f"{br(100 * (ACC_MELHOR_A - ACC_MANDANTE))} pontos acima do chute mais simples. Mas ainda ficaram atrás da casa. "
    f"Até a variante B, que recebe as próprias chances da Bet365, chegou a {br(100 * ACC_MELHOR_B)}%, sem passar o "
    "mercado. E não é só no percentual de acertos: no log loss e no RPS, que medem a qualidade das probabilidades, "
    f"o mercado também foi melhor que todos os modelos. Por exemplo, o log loss foi de {br(LL_MERCADO, 3)} para o "
    f"mercado e de {br(LL_MELHOR_A, 3)} para a {MELHOR_A.lower()}; lembrando que, nessa métrica, menor é melhor.",
    [f"Por que a acurácia fica perto de 50%? São três resultados possíveis, e o empate é difícil de prever. No "
     f"teste, {br(EMPATES_TESTE)}% dos jogos terminaram empatados, mas o empate quase nunca é o resultado mais "
     f"provável: o mercado apontou o empate como favorito em só {br(EMPATES_FAVORITO, 2)}% das partidas. Quem "
     "escolhe sempre o favorito praticamente desiste de acertar os empates.",
     "Qual atributo mais pesou? A diferença de Elo entre os dois times, medida pela importância por permutação "
     "na floresta aleatória: embaralhamos um atributo por vez e vemos quanto a acurácia cai.",
     "De onde vem este gráfico? Da seção 7.2 do notebook, que o gera a partir da tabela de métricas do teste."],
    "Mas uma diferença de menos de um ponto pode ser só sorte. Então fomos testar."))

# ---------------------------------------------------------------------------
# 10. Pergunta 3: teste estatístico
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 3 · a diferença é real?", "O mercado vence a variante A e empata com a B")
imagem(s, "apresentacao_diferenca_mercado", 128, 296, w=1060)
fatos = [
    (f"{N_SUPERA} de {len(comp)}", "modelos superaram o mercado com significância estatística (diferença maior "
                                   "do que o acaso explicaria)", AZUL_TEXTO),
    ("Variante A", "perde nos três modelos: a margem de erro inteira fica do lado do mercado", TINTA),
    ("Variante B", "empate estatístico: a margem de erro inclui o zero, então não há vencedor", TINTA),
]
for (titulo, legenda, cor), y in zip(fatos, [300, 511, 655]):
    texto(s, 1252, y, 540, 76, titulo, tam=64 if y == 300 else 40, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1252, y + (84 if y == 300 else 56), 540, 100, legenda, tam=24, cor=SUAVE)
texto(s, 128, 830, 1664, 130,
      [[("Como testamos: ", {"negrito": True, "cor": TINTA}),
        f"nas mesmas {milhar(N_TESTE)} partidas, o bootstrap sorteia os jogos {milhar(N_REAMOSTRAS)} vezes para "
        "medir a margem de erro, e o teste de McNemar compara os jogos em que só o modelo acertou com os jogos em "
        "que só o mercado acertou."],
       f"Por temporada e liga ({N_RECORTES} recortes), o melhor modelo da variante A só supera o mercado em "
       f"{MAX_RECORTES_A}."],
      tam=24, cor=SUAVE, espaco=6)
rodape(s)
notas(s, roteiro(
    "Apresentador 4, cerca de 1 minuto e 15 segundos. No slide anterior o mercado ganhou por pouco, e a pergunta "
    "natural é: será que não foi sorte? Usamos duas ferramentas. A primeira é o bootstrap: pegamos as mesmas "
    f"{milhar(N_TESTE)} partidas do teste e sorteamos novas amostras delas, {milhar(N_REAMOSTRAS)} vezes, "
    "recalculando a cada vez a diferença entre modelo e mercado. Isso dá a margem de erro da diferença, que é a "
    "barra horizontal do gráfico. A segunda é o teste de McNemar, que olha só para os jogos em que os dois "
    "discordam: de um lado, os jogos em que só o modelo acertou; do outro, os jogos em que só o mercado acertou. "
    "Se esses dois números forem muito diferentes, a diferença não é acaso. Como ler o gráfico: cada linha é um "
    "modelo, o ponto é a diferença de acertos em relação ao mercado e a linha vertical preta é o zero, o empate. Na "
    "variante A, as três barras ficam inteiras à esquerda do zero: o mercado é melhor, e não é sorte. Na variante "
    f"B, as barras passam um pouco do zero, até {br(B_IC_MAX, 2)} ponto: é um empate estatístico. Resultado: nenhum "
    f"dos {len(comp)} modelos superou o mercado. Para dizer que um modelo supera, exigimos as duas coisas ao mesmo "
    "tempo: a margem de erro toda acima de zero e o teste de McNemar significativo. E, olhando temporada por "
    f"temporada e liga por liga, são {N_RECORTES} recortes, o melhor modelo da variante A só ganha do mercado em "
    f"{MAX_RECORTES_A}.",
    ["O que é significância estatística, ou p-valor? É a chance de ver uma diferença desse tamanho só por acaso, "
     "se os dois fossem igualmente bons. Abaixo de 5%, consideramos que não é acaso. Para a "
     f"{MELHOR_A.lower()} da variante A, o p-valor foi {br(P_MELHOR_A, 3)}; na variante B, todos ficaram acima de 5%.",
     "Por que usar dois testes? O bootstrap mostra o tamanho da diferença e a incerteza dela; o McNemar confirma se "
     "os erros dos dois são diferentes. Usar os dois juntos deixa o critério mais exigente.",
     "De onde vem este gráfico? Da seção 7.4 do notebook, que o gera a partir da tabela do bootstrap pareado e "
     "do teste de McNemar."],
    "Com isso, temos as três respostas."))

# ---------------------------------------------------------------------------
# 11. Conclusões
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Conclusões", "As três respostas")
respostas = [
    ("A margem muda?", "Sim", AZUL_TEXTO,
     f"De {br(MARGEM_MIN, 2)}% a {br(MARGEM_MAX, 2)}% entre as casas, e mais alta na 2ª divisão nos "
     f"{PAISES_2A_MAIOR} países"),
    ("As zebras pagam menos?", "Sim", AZUL_TEXTO,
     f"A perda média vai de {br(-RET_FAVORITO)}% nos favoritos a {br(-RET_AZARAO)}% nas zebras (cotação "
     f"{FAIXA_AZARAO})"),
    ("Um modelo supera a casa?", "Não", LARANJA_TEXTO,
     f"O melhor só com histórico ficou {br(DIST_MELHOR_A, 2)} p.p. atrás, e nenhum superou o mercado com "
     "significância"),
]
for i, (pergunta, veredito, cor, detalhe) in enumerate(respostas):
    y = 296 + i * 150
    linha(s, 128, y, 1792, y, LINHA, 2)
    texto(s, 128, y + 20, 520, 110, pergunta, tam=40, fonte=TITULO, negrito=True, ancora=MSO_ANCHOR.MIDDLE)
    forma(s, 676, y + 43, 124, 64, cor, raio=32)
    texto(s, 676, y + 43, 124, 64, veredito, tam=30, negrito=True, cor=PAPEL, alinhar=PP_ALIGN.CENTER,
          ancora=MSO_ANCHOR.MIDDLE)
    texto(s, 840, y + 20, 952, 110, detalhe, tam=30, cor=SUAVE, ancora=MSO_ANCHOR.MIDDLE)
linha(s, 128, 746, 1792, 746, LINHA, 2)
texto(s, 128, 778, 1664, 150,
      [[("Limitações: ", {"negrito": True, "cor": TINTA}),
        "só 5 ligas e uma casa de apostas nos modelos; eles conhecem apenas o desempenho passado, sem escalação, "
        "lesões ou notícias."],
       [("Recado final: ", {"negrito": True, "cor": LARANJA_TEXTO}),
        "em todas as faixas de cotação, quem aposta perde dinheiro, em média."]],
      tam=24, cor=SUAVE, espaco=12)
rodape(s)
notas(s, roteiro(
    "Apresentador 4, cerca de 1 minuto. Voltando às três perguntas do começo. Primeira: a margem muda? Sim. Ela vai "
    f"de {br(MARGEM_MIN, 2)}% a {br(MARGEM_MAX, 2)}% entre as casas e é mais alta na segunda divisão em todos os "
    "países. Segunda: as zebras pagam menos do que deveriam? Sim. A perda média sobe de "
    f"{br(-RET_FAVORITO)}% nos favoritos para {br(-RET_AZARAO)}% nas zebras, porque a casa exagera a chance delas. "
    "Terceira: um modelo de mineração de dados supera a casa? Não. O melhor modelo com o histórico dos times ficou "
    f"{br(DIST_MELHOR_A, 2)} ponto percentual atrás, o que dá cerca de {JOGOS_ATRAS} acertos a menos em "
    f"{milhar(N_TESTE)} jogos, e nenhum modelo superou o mercado com significância estatística. Na prática, isso "
    "sugere que as cotações já levam em conta o que o histórico dos times mostra. Nosso trabalho tem limitações: "
    "usamos 5 ligas e uma casa nos modelos, e os modelos só conhecem o desempenho passado; não sabem de escalação, "
    "lesão ou notícia, informações que a casa provavelmente usa, embora isso não tenha sido testado aqui. E fica o "
    "recado: em todas as faixas de cotação, quem aposta perde dinheiro, em média. Obrigado.",
    ["Então o mercado é 'eficiente'? Para a informação que testamos, o histórico de desempenho, os resultados são "
     "compatíveis com isso: nenhum modelo extraiu dela algo que as cotações já não tivessem. O trabalho não testa "
     "outros tipos de informação."],
    "Obrigado! Estamos abertos a perguntas."))

# ---------------------------------------------------------------------------
# 12. Perguntas
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
texto(s, 128, 330, 1664, 36, "Obrigado pela atenção", tam=24, negrito=True, cor=AZUL_CLARO)
texto(s, 128, 376, 1664, 140, "Perguntas?", tam=112, fonte=TITULO, negrito=True, cor=PAPEL)
texto(s, 128, 540, 1300, 50, "Notebook, tabelas e gráficos: [link do repositório ou do Colab]", tam=30, cor=SUAVE_ESCURO)
texto(s, 128, 900, 1664, 80, "Dados: Football-Data.co.uk · Ferramentas: Python, pandas, scikit-learn e statsmodels · "
      "Método: CRISP-DM", tam=24, cor=SUAVE_ESCURO)
notas(s, roteiro(
    "Todos, no tempo que sobrar. Quem souber a resposta responde; se ninguém souber, vale dizer que não foi "
    "testado no trabalho.",
    ["Dá para ganhar dinheiro apostando com isso? Não com o que testamos: o retorno médio é negativo em todas as "
     "faixas de cotação, e nenhum modelo superou o mercado.",
     "Por que a divisão foi pelo calendário, e não sorteada? Porque na vida real só se conhece o passado. Sortear "
     "colocaria jogos futuros no treino, e a avaliação sairia otimista.",
     "O que é vazamento de dados? Usar no treino uma informação que não existiria na hora da previsão, como os gols "
     "do próprio jogo. Evitamos isso calculando as médias só com jogos anteriores e conferimos com testes "
     "automáticos.",
     f"Por que a acurácia fica perto de 50%? São três resultados possíveis, e {br(EMPATES_TESTE)}% dos jogos do "
     "teste terminaram empatados, um resultado que quase nunca é o favorito.",
     "O que são log loss e RPS? Métricas que avaliam as probabilidades, e não só o acerto. O log loss pune quem dá "
     "muita certeza e erra; o RPS considera a ordem mandante, empate e visitante. Nas duas, menor é melhor, e o "
     "mercado venceu todos os modelos.",
     "Por que a variante B não ganhou, se ela recebe as cotações? Porque o histórico acrescentou pouco ao que as "
     f"cotações já sabiam. A melhor delas, a {MELHOR_B['modelo'].lower()}, ficou {br(-MELHOR_B['diferenca_pp'], 2)} "
     "ponto atrás: empate estatístico.",
     "Qual atributo mais pesou? A diferença de Elo entre os dois times.",
     "Por que a Bet365? É a única casa com cotações em todas as temporadas analisadas.",
     "Vale para o Brasileirão? O trabalho não testou: os dados são das cinco grandes ligas europeias."]))


prs.save(SAIDA)
print("Apresentação salva em", SAIDA)
