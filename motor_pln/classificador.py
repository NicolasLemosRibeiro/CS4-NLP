"""Ajuste supervisionado de um encoder pré-treinado para classificar eventos."""

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .operacional import ROTULOS, avaliar_previsoes, particionar_eventos
from .rag import EMBEDDING, EMBEDDING_REV, dispositivo


class ClassificadorE5(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = dispositivo()
        self.tokenizador = AutoTokenizer.from_pretrained(EMBEDDING, revision=EMBEDDING_REV)
        self.encoder = AutoModel.from_pretrained(EMBEDDING, revision=EMBEDDING_REV).to(self.device)
        self.encoder.requires_grad_(False)
        self.encoder.encoder.layer[-1].requires_grad_(True)
        self.cabeca = torch.nn.Linear(self.encoder.config.hidden_size, len(ROTULOS)).to(self.device)

    @property
    def ultima_camada(self):
        return self.encoder.encoder.layer[-1]

    def forward(self, textos):
        entrada = self.tokenizador([f"query: {texto}" for texto in textos], padding=True, truncation=True,
                                    max_length=128, return_tensors="pt").to(self.device)
        estados = self.encoder(**entrada).last_hidden_state
        mascara = entrada.attention_mask.unsqueeze(-1)
        vetor = (estados * mascara).sum(dim=1) / mascara.sum(dim=1)
        return self.cabeca(F.normalize(vetor, dim=1))

    @torch.inference_mode()
    def predict(self, textos):
        self.eval()
        textos = list(textos)
        saida = []
        for i in range(0, len(textos), 16):
            ids = self(textos[i:i + 16]).argmax(dim=1).tolist()
            saida.extend(ROTULOS[j] for j in ids)
        return saida


def ajustar_classificador():
    treino, teste = particionar_eventos()
    torch.manual_seed(42)
    modelo = ClassificadorE5()
    otimizador = torch.optim.AdamW([
        {"params": modelo.ultima_camada.parameters(), "lr": 3e-5},
        {"params": modelo.cabeca.parameters(), "lr": 4e-3},
    ])
    historico = []
    for _ in range(8):
        # Mantém dropout desativado e ajusta apenas o bloco final e a cabeça.
        modelo.eval()
        ordem = torch.randperm(len(treino)).tolist()
        soma = 0.0
        for i in range(0, len(treino), 8):
            lote = [treino[j] for j in ordem[i:i + 8]]
            alvo = torch.tensor([ROTULOS.index(e["rotulo"]) for e in lote], device=modelo.device)
            otimizador.zero_grad()
            perda = F.cross_entropy(modelo([e["texto"] for e in lote]), alvo)
            perda.backward()
            otimizador.step()
            soma += perda.item() * len(lote)
        historico.append(soma / len(treino))
    previsoes = modelo.predict(e["texto"] for e in teste)
    metricas, matriz, erros = avaliar_previsoes(teste, previsoes)
    return modelo, {"metricas": metricas, "matriz_confusao": matriz, "erros": erros, "perda_treino": historico}
