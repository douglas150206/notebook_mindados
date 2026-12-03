"""Gera a apresentação do seminário (PowerPoint, abre no Google Apresentações).

Todos os números vêm das tabelas que o notebook mineracao_bets.ipynb grava em
outputs/tabelas, e os gráficos de seminario/figuras (python seminario/figuras_seminario.py).

Uso (na raiz do repositório):
    python seminario/figuras_seminario.py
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
FIGURAS = Path(__file__).resolve().parent / "figuras"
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

assert TOP_ATRIBUTO == "dif_elo" and N_SUPERA == 0 and A_TODOS_ABAIXO and SEMPRE_NEGATIVO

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


# ---------------------------------------------------------------------------
# 1. Capa
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
texto(s, 128, 236, 1100, 36, "Mineração de Dados · ADS · IFSP Câmpus Jacareí", tam=24, negrito=True, cor=AZUL_CLARO)
texto(s, 128, 284, 1100, 330, "Dá para vencer as casas de apostas com mineração de dados?", tam=88, fonte=TITULO,
      negrito=True, cor=PAPEL, entrelinha=1.02)
texto(s, 128, 640, 1060, 120,
      f"Eficiência das cotações de apostas esportivas: {milhar(N_AMOSTRA)} partidas das cinco grandes "
      f"ligas da Europa, de 2005/06 a 2024/25", tam=30, cor=SUAVE_ESCURO)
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
notas(s, "Apresentador 1 (cerca de 30 segundos). Boa noite. O nosso trabalho pergunta se dá para vencer as casas de "
         "apostas usando mineração de dados. Usamos "
         f"{milhar(N_AMOSTRA)} partidas das cinco grandes ligas europeias, de 2005/06 a 2024/25, e seguimos o "
         "CRISP-DM do começo ao fim. Esse trabalho também gerou o resumo que submetemos à JECET 2026. Os botões à "
         "direita são uma cotação de exemplo, que vamos explicar já já.")

# ---------------------------------------------------------------------------
# 2. As três perguntas
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "O que investigamos", "Três perguntas sobre as cotações")
perguntas = [
    ("01", "A margem da casa muda?", "Entre operadores e entre a 1ª e a 2ª divisão de cada país"),
    ("02", "Os azarões são superestimados?", "O chamado viés favorito-azarão: pagar menos do que deveria nas zebras"),
    ("03", "Um modelo bate o mercado?", "Árvore de decisão, regressão logística e floresta aleatória contra as cotações"),
]
for i, (num, perg, detalhe) in enumerate(perguntas):
    x = 128 + i * 565
    cartao(s, x, 300, 533, 400)
    texto(s, x + 40, 340, 453, 36, num, tam=24, fonte=MONO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 388, 453, 150, perg, tam=40, fonte=TITULO, negrito=True, entrelinha=1.1)
    texto(s, x + 40, 548, 453, 130, detalhe, tam=30, cor=SUAVE)
texto(s, 128, 760, 1664, 130,
      [[("Regra do projeto: ", {"negrito": True, "cor": TINTA}),
        "nenhum número é digitado à mão. Tudo sai da execução do notebook, e afirmação que não se confirma "
        "é relatada como tal, nunca contornada."]], tam=30, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 1 (cerca de 1 minuto). O trabalho responde três perguntas. Primeira: a margem que a casa "
         "embute nas cotações muda de um operador para outro e entre divisões? Segunda: as zebras, os resultados "
         "pouco prováveis, são superestimadas, ou seja, pagam menos do que deveriam? Isso tem nome na literatura: "
         "viés favorito-azarão. Terceira, a mais ligada à disciplina: um modelo de mineração de dados treinado só "
         "com o histórico dos times consegue prever melhor que o mercado? E uma regra que seguimos o tempo todo: "
         "nenhum número foi digitado à mão, tudo sai do notebook, e se algo não se confirmasse, nós diríamos.")

# ---------------------------------------------------------------------------
# 3. Como funciona uma cotação
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Entendimento do negócio", "Cotação é probabilidade com margem embutida")
colunas = [("Resultado", 400), ("Cotação", 200), ("1 ÷ cotação", 230), ("Chance justa", 230)]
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
        destaque_soma = soma and nome == "1 ÷ cotação"
        texto(s, x + 24, y, w - 48, altura, valor, tam=30, fonte=TEXTO if nome == "Resultado" else MONO,
              negrito=soma, cor=LARANJA_TEXTO if destaque_soma else TINTA, ancora=MSO_ANCHOR.MIDDLE,
              alinhar=PP_ALIGN.LEFT if nome == "Resultado" else PP_ALIGN.RIGHT)
        x += w
cartao(s, 1252, 300, 540, 460, destaque=(LARANJA_FUNDO, LARANJA_CLARO))
texto(s, 1292, 340, 460, 36, "MARGEM DA CASA", tam=24, fonte=MONO, negrito=True, cor=LARANJA_TEXTO)
texto(s, 1292, 388, 460, 120, br(MARGEM_EXEMPLO) + "%", tam=112, fonte=TITULO, negrito=True, cor=LARANJA_TEXTO)
texto(s, 1292, 556, 460, 190, "As chances somam mais de 100%. O excesso é o lucro da casa, que paga "
      "menos que o justo em todos os resultados.", tam=30, cor=TINTA)
texto(s, 128, 800, 1664, 90, "Exemplo ilustrativo. No projeto, o mesmo cálculo é feito para cada partida e cada "
      "operador: probabilidade implícita, margem e probabilidade normalizada.", tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 1 (cerca de 1 minuto). Para entender o trabalho é preciso entender a cotação. Uma cotação de "
         f"{br(EXEMPLO[0][1], 2)} quer dizer que, se você apostar 1 real e acertar, recebe {br(EXEMPLO[0][1], 2)}. "
         f"Um dividido pela cotação dá a chance que a casa atribui: {br(100 / EXEMPLO[0][1])}%. Fazendo isso para os "
         f"três resultados, a soma dá {br(100 * SOMA)}%, e não 100%. Esses {br(MARGEM_EXEMPLO)} pontos a mais são a "
         "margem, o overround: é o lucro da casa, porque ela paga menos do que o justo em todos os resultados. "
         "Dividindo cada chance pela soma, chegamos à probabilidade justa, a última coluna. No projeto fizemos esse "
         "cálculo para cada partida e cada operador. Passo para o colega falar dos dados.")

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
texto(s, 128, 392, 1664, 36, "As seis fases do CRISP-DM organizam o notebook; a implantação foi o resumo para a JECET 2026.",
      tam=24, cor=SUAVE)
fatos = [
    ("Football-Data.co.uk", "Um CSV por temporada e divisão, com resultado, estatísticas do jogo e cotações de vários operadores"),
    ("5 ligas principais", "Inglaterra, Espanha, Itália, Alemanha e França. As 2ª divisões entram só na análise da margem"),
    ("Bet365", "O único operador com cotação em todo o período: é o mercado contra o qual os modelos competem"),
]
for i, (titulo, detalhe) in enumerate(fatos):
    x = 128 + i * 565
    cartao(s, x, 470, 533, 300)
    texto(s, x + 40, 506, 453, 60, titulo, tam=40, fonte=TITULO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 572, 453, 180, detalhe, tam=30, cor=SUAVE)
texto(s, 128, 800, 1664, 120,
      [[("Funil de limpeza: ", {"negrito": True, "cor": TINTA}),
        f"{milhar(N_TOTAL)} partidas baixadas (2000/01 a 2024/25) → {milhar(N_AMOSTRA)} na amostra (2005/06 a "
        f"2024/25) → {milhar(N_MODELAGEM)} na modelagem (os dois times com pelo menos 5 jogos anteriores). "
        "As 5 primeiras temporadas servem só de aquecimento para o histórico."]], tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 2 (cerca de 1 minuto). Organizamos tudo pelo CRISP-DM: entendimento do negócio, que é o que "
         "acabamos de ver, entendimento e preparação dos dados, modelagem, avaliação e implantação, que no nosso caso "
         "foi o resumo para a JECET. Os dados vêm do Football-Data.co.uk, que publica um arquivo por temporada com "
         "resultados, estatísticas e as cotações de vários operadores. Usamos as cinco grandes ligas, de 2005/06 a "
         f"2024/25: {milhar(N_AMOSTRA)} partidas. As temporadas de 2000 a 2005 entram só como aquecimento, para "
         "calcular o histórico dos times. O operador principal é a Bet365, o único com cotação no período inteiro.")

# ---------------------------------------------------------------------------
# 5. Pergunta 1: margem
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 1 · confirmada", "A margem muda entre casas e divisões")
imagem(s, "margem_operadores", 128, 290, w=800)
imagem(s, "margem_divisoes", 992, 290, w=800)
texto(s, 128, 830, 800, 120,
      [[(f"{OP_MIN} cobra {br(MARGEM_MIN, 2)}%; {OP_MAX}, {br(MARGEM_MAX, 2)}%. ", {"negrito": True, "cor": TINTA}),
        f"Média por temporada, de {JANELA}, quando todos coexistem."]], tam=24, cor=SUAVE)
texto(s, 992, 830, 800, 120,
      [[(f"A 2ª divisão é mais cara em {PAISES_2A_MAIOR} de 5 países, ", {"negrito": True, "cor": TINTA}),
        f"{br(DIF_DIV_MEDIA, 2)} ponto a mais em média: menos dinheiro apostado, mais incerteza."]], tam=24, cor=SUAVE)
rodape(s)
notas(s, f"Apresentador 2 (cerca de 1 minuto). Primeira pergunta: confirmada. À esquerda, a margem média de cada "
         f"operador no período em que todos existem, {JANELA}. A {OP_MIN} cobra {br(MARGEM_MIN, 2)}% e a {OP_MAX} "
         f"{br(MARGEM_MAX, 2)}%: quase três vezes mais. A Bet365, em laranja, que é o mercado que usamos, fica no "
         f"meio. Ela também ficou mais barata com o tempo: de {br(B365_INICIO)}% em 2005/06 para {br(B365_FIM)}% em "
         f"2024/25. À direita, a mesma Bet365 por divisão: em {PAISES_2A_MAIOR} dos 5 países a segunda divisão tem "
         f"margem maior, {br(DIF_DIV_MEDIA, 2)} ponto a mais em média. Uma explicação é que há menos dinheiro e menos "
         "informação nessas ligas, então a casa se protege cobrando mais.")

# ---------------------------------------------------------------------------
# 6. Pergunta 2: viés favorito-azarão
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 2 · confirmada", "Quanto maior a cotação, mais se perde")
imagem(s, "retorno_faixas", 128, 296, w=1100)
fatos = [
    (br(RET_FAVORITO) + "%", f"por real apostado nos favoritos (cotação {FAIXA_FAVORITO})", AZUL_TEXTO),
    (br(RET_AZARAO) + "%", f"por real apostado nas zebras (cotação {FAIXA_AZARAO})", LARANJA_TEXTO),
    (f"{br(C_PREV)}% → {br(C_OBS)}%", "chance prevista das maiores zebras contra o que de fato aconteceu", TINTA),
]
for i, (numero, legenda, cor) in enumerate(fatos):
    y = 310 + i * 196
    texto(s, 1292, y, 500, 76, numero, tam=64, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1292, y + 84, 500, 100, legenda, tam=24, cor=SUAVE)
texto(s, 128, 870, 1100, 70, "Barras: retorno médio de apostar 1 real em cada resultado; traço: intervalo de confiança de 95%.",
      tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 2 (cerca de 1 minuto). Segunda pergunta: também confirmada. Simulamos apostar 1 real em cada "
         "resultado e medimos o retorno médio por faixa de cotação. Todas as faixas dão prejuízo, mas o prejuízo "
         f"cresce com a cotação: {br(RET_FAVORITO)}% nos favoritos e {br(RET_AZARAO)}% nas zebras com cotação acima "
         "de 10. Ou seja, a casa paga menos do que deveria justamente nas zebras. A calibração confirma: os "
         f"resultados que a casa dava como {br(C_PREV)}% de chance aconteceram só {br(C_OBS)}% das vezes, enquanto os "
         f"grandes favoritos, de {br(C_PREV_FAV)}%, aconteceram {br(C_OBS_FAV)}%. Esse é o viés favorito-azarão. Passo "
         "para o colega mostrar como montamos os modelos.")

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
    ("Médias móveis", "Gols, finalizações, escanteios e pontos dos últimos 5 e 10 jogos, com shift(1) antes do rolling"),
    ("Elo pré-jogo", "Força de cada time atualizada jogo a jogo, por liga (K = 20, vantagem de mando de 60)"),
    ("Forma e diferenças", "Desempenho em casa e fora, time promovido e diferença mandante − visitante"),
    ("Conferido por assert", f"Colunas proibidas fora e {VAZ_CONFEREM} de {VAZ_AMOSTRAS} médias recalculadas à mão conferem"),
]
for i, (titulo, detalhe) in enumerate(atributos):
    x, y = 128 + (i % 2) * 848, 520 + (i // 2) * 200
    cartao(s, x, y, 816, 176)
    texto(s, x + 36, y + 24, 744, 50, titulo, tam=40, fonte=TITULO, negrito=True)
    texto(s, x + 36, y + 80, 744, 90, detalhe, tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 3 (cerca de 1 minuto). O cuidado mais importante da preparação é o vazamento de dados. Para "
         "prever uma partida, o modelo só pode usar o que se sabia antes do apito. Se ele visse os gols ou os chutes "
         "do próprio jogo, acertaria quase tudo e o resultado seria falso. Então criamos médias móveis dos últimos 5 "
         "e 10 jogos, com o shift antes do rolling para não incluir o jogo atual; um rating Elo, que mede a força "
         "do time e é atualizado a cada partida; a forma em casa e fora; e a diferença entre mandante e visitante. "
         f"Isso foi conferido no próprio código: um assert garante que nenhuma coluna proibida entrou e outro "
         f"recalcula à mão {VAZ_AMOSTRAS} médias, e as {VAZ_CONFEREM} bateram.")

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
texto(s, 128, 412, 1664, 40, "Divisão temporal, sem embaralhar: o modelo nunca vê o futuro. O teste (2022/23 a 2024/25) "
      "é usado uma única vez, no fim.", tam=24, cor=SUAVE)
blocos = [
    ("3 modelos", "Árvore de decisão, regressão logística e floresta aleatória. Hiperparâmetros escolhidos com "
                  f"validação nas temporadas {', '.join(TEMPORADAS_VALIDACAO[:-1])} e {TEMPORADAS_VALIDACAO[-1]}, "
                  "dentro do treino."),
    ("Variante A", "Só o histórico dos times: médias móveis, Elo e forma. É a que responde à pergunta do trabalho."),
    ("Variante B", "Histórico mais as probabilidades da Bet365, para ver se o modelo acrescenta algo ao que o mercado já sabe."),
]
for i, (titulo, detalhe) in enumerate(blocos):
    x = 128 + i * 565
    cartao(s, x, 490, 533, 340)
    texto(s, x + 40, 526, 453, 56, titulo, tam=40, fonte=TITULO, negrito=True, cor=AZUL_TEXTO)
    texto(s, x + 40, 594, 453, 220, detalhe, tam=24, cor=SUAVE, entrelinha=1.3)
texto(s, 128, 860, 1664, 60,
      [[("Adversário: ", {"negrito": True, "cor": TINTA}),
        "o mercado, ou seja, apostar sempre no favorito da Bet365. Métricas: acurácia, log loss e RPS."]],
      tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 3 (cerca de 1 minuto). Na modelagem, a divisão foi temporal: treinamos com 2005/06 a 2021/22, "
         f"{milhar(N_TREINO)} partidas, e testamos nas três temporadas seguintes, {milhar(N_TESTE)} partidas. Não "
         "embaralhamos, porque na vida real só se conhece o passado. Testamos três modelos: árvore de decisão, "
         "regressão logística e floresta aleatória, com os hiperparâmetros escolhidos por validação em temporadas "
         "de dentro do treino; o teste só foi usado no final. E fizemos duas variantes: a A usa só o histórico dos "
         "times, e a B junta o histórico com as probabilidades da própria Bet365. O adversário é o mercado: apostar "
         "sempre no favorito da casa.")

# ---------------------------------------------------------------------------
# Demonstração ao vivo
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
cabecalho(s, "Demonstração", "Ao vivo: o modelo funcionando", escuro=True)
passos = [
    ("Uma partida real", f"{DEMO_PLACAR}: cotação, probabilidade e margem"),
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
notas(s, "Apresentador 3 (cerca de 1 minuto e 30 segundos). Agora vamos mostrar o modelo funcionando. "
         "ANTES DA AULA: abrir demo_ao_vivo.ipynb no Jupyter ou no Colab, com dados_demo.parquet na mesma pasta, "
         "rodar Executar tudo uma vez e deixar a aba aberta com o zoom aumentado (Ctrl +). "
         "AO VIVO, uma célula por vez com Shift + Enter: "
         f"(1) {DEMO_PLACAR}, em outubro de 2024: mostrar as cotações, a soma acima de 100% e a margem, e que o "
         "favorito do mercado era o Real Madrid. "
         "(2) O que o modelo sabia antes do jogo: o Elo e as médias dos últimos 5 jogos dos dois times. "
         "(3) Treinar os três modelos, só com o passado: leva poucos segundos. "
         "(4) A previsão de cada modelo para essa partida, ao lado da do mercado: mostrar no gráfico quem deu mais "
         "chance para o que realmente aconteceu. Um jogo só não prova nada, por isso a última célula olha todas as "
         f"{milhar(N_TESTE)} partidas do teste. "
         "(5) Quem acerta mais: o mercado continua na frente, os mesmos números que vamos mostrar no próximo slide. "
         "Se algo der errado, não tente consertar ao vivo: o notebook já está salvo com as saídas, é só rolar. "
         "Para caber nos 10 minutos, encurte as falas dos slides 4 e 11.")

# ---------------------------------------------------------------------------
# 9. Pergunta 3: acurácia
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 3 · avaliação", "Nenhum modelo acertou mais que o mercado")
imagem(s, "acuracia_modelos", 128, 290, w=1100)
fatos = [
    (br(100 * ACC_MERCADO) + "%", "o mercado: apostar sempre no favorito da Bet365", LARANJA_TEXTO),
    (br(100 * ACC_MELHOR_A) + "%", f"o melhor modelo só com histórico ({MELHOR_A.lower()}, variante A)", AZUL_TEXTO),
    (br(100 * ACC_MANDANTE) + "%", "chutar sempre a vitória do mandante", SUAVE),
]
for i, (numero, legenda, cor) in enumerate(fatos):
    y = 310 + i * 196
    texto(s, 1292, y, 500, 76, numero, tam=64, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1292, y + 84, 500, 100, legenda, tam=24, cor=SUAVE)
texto(s, 128, 870, 1100, 70, "Círculo cheio: variante A (só histórico). Círculo vazio: variante B (histórico + cotações).",
      tam=24, cor=SUAVE)
rodape(s)
notas(s, f"Apresentador 4 (cerca de 1 minuto). Como vimos na demonstração: no teste, o mercado acertou "
         f"{br(100 * ACC_MERCADO)}% dos resultados. O melhor modelo só com o histórico dos times, a "
         f"{MELHOR_A.lower()}, acertou {br(100 * ACC_MELHOR_A)}%. Para comparar, chutar sempre o mandante dá "
         f"{br(100 * ACC_MANDANTE)}%, então os modelos aprenderam bastante, mas ainda ficaram atrás do mercado. Mesmo "
         "a variante B, que recebe as próprias cotações, não passou do mercado. Isso mostra que a cotação já carrega "
         "o que o histórico sabe, e mais: escalação, lesões, notícias. O atributo mais importante para a floresta "
         "foi a diferença de Elo entre os times.")

# ---------------------------------------------------------------------------
# 10. Pergunta 3: teste estatístico
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Pergunta 3 · teste estatístico", "A diferença é real e favorece o mercado")
imagem(s, "diferenca_mercado", 128, 296, w=1060)
fatos = [
    (f"{N_SUPERA} de {len(comp)}", "modelos superam o mercado com significância (bootstrap pareado e McNemar)", AZUL_TEXTO),
    ("Variante A", "todos piores: o intervalo de confiança inteiro fica abaixo de zero", TINTA),
    ("Variante B", "empata, no máximo: o intervalo cruza o zero, mas não passa para o lado do modelo", TINTA),
]
for i, (titulo, legenda, cor) in enumerate(fatos):
    y = 310 + i * 196
    texto(s, 1252, y, 540, 76, titulo, tam=64 if i == 0 else 40, fonte=TITULO, negrito=True, cor=cor)
    texto(s, 1252, y + (84 if i == 0 else 60), 540, 110, legenda, tam=24, cor=SUAVE)
texto(s, 128, 840, 1664, 90,
      [[("Consistência: ", {"negrito": True, "cor": TINTA}),
        f"em {N_RECORTES} recortes de temporada × liga, o melhor modelo da variante A supera o mercado em no máximo "
        f"{MAX_RECORTES_A}."]], tam=24, cor=SUAVE)
rodape(s)
notas(s, "Apresentador 4 (cerca de 1 minuto). Diferenças pequenas podem ser sorte, então testamos. Comparamos modelo "
         "e mercado nas mesmas partidas, com bootstrap pareado e teste de McNemar. Cada linha é um modelo: o ponto "
         "é a diferença de acurácia e a barra é o intervalo de confiança de 95%. Na variante A todas as barras ficam "
         "inteiras à esquerda do zero: o mercado é melhor, e não é sorte. Na variante B as barras cruzam o zero: "
         f"empate, no máximo. Nenhum dos {len(comp)} modelos superou o mercado. E olhando temporada por temporada e "
         f"liga por liga, {N_RECORTES} recortes, o melhor modelo da variante A ganha do mercado em no máximo "
         f"{MAX_RECORTES_A}.")

# ---------------------------------------------------------------------------
# 11. Conclusões
# ---------------------------------------------------------------------------
s = novo_slide()
cabecalho(s, "Conclusões", "As três respostas")
respostas = [
    ("A margem varia?", "Sim", AZUL_TEXTO,
     f"De {br(MARGEM_MIN, 2)}% a {br(MARGEM_MAX, 2)}% entre casas, e maior na 2ª divisão em {PAISES_2A_MAIOR} de 5 países"),
    ("Zebras superestimadas?", "Sim", AZUL_TEXTO,
     f"O retorno vai de {br(RET_FAVORITO)}% nos favoritos a {br(RET_AZARAO)}% nas cotações acima de 10"),
    ("Modelo bate o mercado?", "Não", LARANJA_TEXTO,
     f"O melhor só com histórico fica {br(DIST_MELHOR_A, 2)} ponto atrás, e nenhum supera com significância"),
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
        "só 5 ligas e um operador na modelagem; atributos só de desempenho, sem escalação nem lesões, que o mercado "
        "já incorpora. "],
       [("Recado final: ", {"negrito": True, "cor": LARANJA_TEXTO}),
        "o retorno esperado de apostar é negativo em todas as faixas de cotação."]],
      tam=24, cor=SUAVE, espaco=12)
rodape(s)
notas(s, "Apresentador 4 (cerca de 1 minuto). Resumindo as três respostas. A margem varia: sim, entre casas e entre "
         "divisões. As zebras são superestimadas: sim, quanto maior a cotação, maior a perda. E o modelo bate o "
         f"mercado: não. O melhor modelo só com histórico ficou {br(DIST_MELHOR_A, 2)} ponto atrás, perto, mas sem "
         "superar, e nenhum modelo superou com significância. As limitações: usamos 5 ligas e um operador, e só "
         "atributos de desempenho; o mercado sabe de escalação, lesões e notícias, que não estão nos nossos dados. "
         "E fica o recado: em todas as faixas de cotação, o retorno esperado de apostar é negativo. Obrigado.")

# ---------------------------------------------------------------------------
# 12. Perguntas
# ---------------------------------------------------------------------------
s = novo_slide(TINTA)
texto(s, 128, 330, 1664, 36, "Obrigado pela atenção", tam=24, negrito=True, cor=AZUL_CLARO)
texto(s, 128, 376, 1664, 140, "Perguntas?", tam=112, fonte=TITULO, negrito=True, cor=PAPEL)
texto(s, 128, 540, 1300, 50, "Notebook, tabelas e gráficos: [link do repositório ou do Colab]", tam=30, cor=SUAVE_ESCURO)
texto(s, 128, 900, 1664, 80, "Dados: Football-Data.co.uk · Ferramentas: Python, pandas, scikit-learn e statsmodels · "
      "Método: CRISP-DM", tam=24, cor=SUAVE_ESCURO)
notas(s, "Todos (tempo restante). Respostas preparadas para as perguntas mais prováveis.\n"
         "1) Então não dá para ganhar dinheiro apostando? Não com o que testamos: o retorno médio é negativo em todas "
         "as faixas de cotação, e nenhum modelo bateu o mercado.\n"
         "2) Por que a divisão foi por tempo e não aleatória? Porque na prática só se conhece o passado. Embaralhar "
         "colocaria jogos futuros no treino e a avaliação sairia otimista.\n"
         "3) O que é vazamento de dados? Usar no treino uma informação que não existiria no momento da previsão, como "
         "os gols do próprio jogo. Evitamos com o shift antes das médias móveis e conferimos com assert.\n"
         "4) Por que a acurácia fica em torno de 50%? São três resultados possíveis e o futebol tem muito acaso; o "
         "empate quase nunca é o favorito, então quase ninguém acerta empates.\n"
         "5) O que é log loss? Uma métrica que avalia a probabilidade dada ao resultado certo, não só o acerto; nela o "
         "mercado também ganhou.\n"
         f"6) Por que a variante B não ganhou, se ela recebe as cotações? Porque o histórico acrescenta pouco ao que "
         f"as cotações já sabem; a melhor ficou {br(-MELHOR_B['diferenca_pp'], 2)} ponto atrás, empate estatístico.\n"
         "7) Qual atributo mais pesou? A diferença de Elo entre os times.")

prs.save(SAIDA)
print("Apresentação salva em", SAIDA)
