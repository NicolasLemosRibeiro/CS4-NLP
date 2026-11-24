"""Geração controlada, classificação e relatório rastreável."""

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DADOS = ROOT / "dados"
SNAPSHOT = datetime.fromisoformat("2026-11-24T09:45:00-03:00")
FIM_RELATORIO = datetime.fromisoformat("2026-11-25T00:00:00-03:00")
SEVERIDADES = {"leve": "leve", "moderado": "moderado", "critico": "crítico"}
ACOES = {
    "termico": "verificar as condições de refrigeração",
    "mecanico": "inspecionar o conjunto mecânico",
    "eletrico": "verificar as condições elétricas",
    "preventivo": "confirmar a janela de inspeção no plano de manutenção",
}
TEMPLATES = {
    "leve": "Alerta leve no motor {ativo}. {medicao} Recomenda-se acompanhar as leituras e {acao}.",
    "moderado": "Alerta moderado no motor {ativo}. {medicao} Encaminhe o alerta à manutenção para {acao}.",
    "critico": "Alerta crítico no motor {ativo}. {medicao} Acione imediatamente a manutenção para {acao} e siga o procedimento interno de segurança.",
}
ROTULOS = [
    "manutenção corretiva", "manutenção preventiva", "anomalia elétrica",
    "anomalia mecânica", "operação normal",
]


def ler_csv(nome):
    with (DADOS / nome).open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def ler_json(nome):
    return json.loads((DADOS / nome).read_text(encoding="utf-8"))


def numero(valor):
    return format(valor.normalize(), "f").replace(".", ",")


def unidade_delta(unidade):
    return "p.p." if unidade == "%" else unidade


def duracao(inicio, fim):
    total = int((fim - inicio).total_seconds() // 60)
    horas, minutos = divmod(total, 60)
    partes = []
    if horas:
        partes.append(f"{horas} h")
    if minutos or not horas:
        partes.append(f"{minutos} min")
    return " e ".join(partes)


@dataclass(frozen=True)
class Alerta:
    id: str
    ativo: str
    sensor: str
    medida: str
    unidade: str
    baseline: Decimal
    valor: Decimal
    inicio: datetime
    fim: datetime
    severidade: str
    tipo: str
    referencia: str

    @property
    def delta(self):
        return self.valor - self.baseline

    @property
    def fonte(self):
        return f"[{self.id}/{self.sensor}]"

    @property
    def acao(self):
        return ACOES[self.tipo]

    def __post_init__(self):
        if self.inicio.utcoffset() is None or self.fim.utcoffset() is None:
            raise ValueError(f"{self.id}: o timestamp exige fuso horário")
        if self.inicio > self.fim or not (self.valor.is_finite() and self.baseline.is_finite()):
            raise ValueError(f"{self.id}: intervalo ou leitura inválida")
        if self.severidade not in TEMPLATES or self.tipo not in ACOES:
            raise ValueError(f"{self.id}: severidade ou tipo desconhecido")


def carregar_alertas():
    alertas = []
    for linha in ler_csv("alertas_teste.csv"):
        for chave in ("baseline", "valor"):
            linha[chave] = Decimal(linha[chave])
        for chave in ("inicio", "fim"):
            linha[chave] = datetime.fromisoformat(linha[chave])
        alertas.append(Alerta(**linha))
    if len({a.id for a in alertas}) != len(alertas):
        raise ValueError("Há IDs de leituras duplicados")
    return alertas


def resumir(alerta):
    delta = alerta.delta
    magnitude = f"{numero(abs(delta))} {unidade_delta(alerta.unidade)}"
    if delta:
        direcao = "acima" if delta > 0 else "abaixo"
        desvio = f"{magnitude} {direcao} da referência"
    else:
        desvio = "no valor de referência"
    medicao = (
        f"A leitura de {alerta.medida} no sensor {alerta.sensor} ficou {desvio} "
        f"por {duracao(alerta.inicio, alerta.fim)}. "
        f"Registro em {alerta.fim:%d/%m/%Y às %H:%M} (UTC{alerta.fim:%z})."
    )
    return TEMPLATES[alerta.severidade].format(
        ativo=alerta.ativo, medicao=medicao, acao=alerta.acao
    ) + f" {alerta.fonte}"


def particionar_eventos():
    eventos = ler_csv("eventos.csv")
    treino = [e for e in eventos if e["particao"] == "treino"]
    teste = [e for e in eventos if e["particao"] == "teste"]
    if {e["texto"] for e in treino} & {e["texto"] for e in teste}:
        raise ValueError("Textos duplicados entre treino e teste")
    return treino, teste


def avaliar_previsoes(teste, previsoes):
    verdade = [e["rotulo"] for e in teste]
    metricas = classification_report(verdade, previsoes, labels=ROTULOS, output_dict=True, zero_division=0)
    matriz = confusion_matrix(verdade, previsoes, labels=ROTULOS).tolist()
    erros = [{"id": e["id"], "esperado": e["rotulo"], "previsto": p}
             for e, p in zip(teste, previsoes) if p != e["rotulo"]]
    return metricas, matriz, erros


def classificar_eventos():
    treino, teste = particionar_eventos()
    recursos = FeatureUnion([
        ("palavras", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode")),
    ])
    modelo = make_pipeline(recursos, LogisticRegression(C=5, max_iter=500, random_state=42))
    modelo.fit([e["texto"] for e in treino], [e["rotulo"] for e in treino])
    previsoes = modelo.predict([e["texto"] for e in teste]).tolist()
    return modelo, *avaliar_previsoes(teste, previsoes)


def agrupar_medicoes(alertas):
    grupos = defaultdict(list)
    for alerta in sorted(alertas, key=lambda a: (a.fim, a.id)):
        chave = alerta.ativo, alerta.sensor, alerta.medida, alerta.unidade
        grupos[chave].append(alerta)
    return grupos


def estado_operacional(ativo, alertas, instante=SNAPSHOT, ativos=None):
    ativos = ler_json("ativos.json") if ativos is None else ativos
    dados = ativos[ativo]
    janela = instante - timedelta(hours=24)
    recentes = [a for a in alertas if a.ativo == ativo and janela <= a.fim <= instante]
    ultimos = [eventos[-1] for eventos in agrupar_medicoes(recentes).values()]
    return {
        **dados, "ativo": ativo, "instante": instante.isoformat(),
        "tipos": sorted({a.tipo for a in ultimos}),
        "alertas": [resumir(a) for a in ultimos],
        "fontes": [a.fonte for a in ultimos],
    }


def relatorio(alertas, inicio, fim):
    if inicio >= fim:
        raise ValueError("O relatório exige uma janela positiva")
    janela = [a for a in alertas if inicio <= a.fim < fim]
    linhas = [f"Relatório operacional de {inicio:%d/%m/%Y} até {fim:%d/%m/%Y %H:%M} (fim exclusivo)."]
    if not janela:
        return "\n".join(linhas + ["Sem alertas registrados nesta janela [consulta ao log de alertas]."])
    linhas.append(f"Foram emitidos {len(janela)} alertas " + " ".join(a.fonte for a in janela) + ".")
    for chave, nome in SEVERIDADES.items():
        grupo = [a for a in janela if a.severidade == chave]
        if grupo:
            contagem = "1 registro" if len(grupo) == 1 else f"{len(grupo)} registros"
            linhas.append(f"O nível {nome} teve {contagem} " + " ".join(a.fonte for a in grupo) + ".")
    medicoes = agrupar_medicoes(janela)
    risco = [grupo[-1] for grupo in medicoes.values() if grupo[-1].severidade in {"moderado", "critico"}]
    if risco:
        linhas.append("Equipamentos em risco pela última leitura de cada sensor na janela.")
    for a in sorted(risco, key=lambda item: (item.severidade != "critico", item.ativo, item.sensor)):
        linhas.append(f"{a.ativo} apresentou nível {SEVERIDADES[a.severidade]} em {a.medida} {a.fonte}. "
                      f"Encaminhar à manutenção para {a.acao} {a.fonte}.")
    if not risco:
        linhas.append("As leituras mais recentes na janela indicam nível leve "
                      + " ".join(grupo[-1].fonte for grupo in medicoes.values()) + ".")
    for grupo in medicoes.values():
        if len(grupo) < 2:
            continue
        anterior, atual = grupo[-2:]
        diferenca = atual.valor - anterior.valor
        descricao = "ficou estável" if not diferenca else (
            f"{'subiu' if diferenca > 0 else 'caiu'} {numero(abs(diferenca))} {unidade_delta(atual.unidade)}"
        )
        linhas.append(f"No {atual.ativo}, {atual.medida} {descricao} entre "
                      f"{anterior.fim:%d/%m às %H:%M} e {atual.fim:%d/%m às %H:%M} "
                      f"{anterior.fonte} {atual.fonte}.")
    return "\n".join(linhas)


def tokens(texto):
    return re.findall(r"\w+", re.sub(r"\[[^\]]+\]", "", texto.lower()), flags=re.UNICODE)


def f1_sobreposicao(comuns, total_a, total_b):
    return 2 * comuns / (total_a + total_b) if total_a + total_b else 0.0


def rouge(previsao, referencia):
    a, b = tokens(previsao), tokens(referencia)
    metricas = {}
    for n in (1, 2):
        grams_a = Counter(zip(*(a[i:] for i in range(n))))
        grams_b = Counter(zip(*(b[i:] for i in range(n))))
        iguais = sum((grams_a & grams_b).values())
        metricas[f"ROUGE-{n}"] = f1_sobreposicao(iguais, grams_a.total(), grams_b.total())
    anterior = [0] * (len(b) + 1)
    for palavra in a:
        atual = [0]
        for i, candidata in enumerate(b, 1):
            atual.append(anterior[i - 1] + 1 if palavra == candidata else max(anterior[i], atual[-1]))
        anterior = atual
    metricas["ROUGE-L"] = f1_sobreposicao(anterior[-1], len(a), len(b))
    return metricas


def relatorios_demonstracao(alertas):
    return {nome: relatorio(alertas, FIM_RELATORIO - timedelta(days=dias), FIM_RELATORIO)
            for nome, dias in (("diario", 1), ("semanal", 7))}
