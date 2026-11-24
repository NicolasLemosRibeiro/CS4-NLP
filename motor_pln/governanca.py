"""Autorização e trilha de auditoria do assistente."""

import hashlib
import hmac
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4


@dataclass(frozen=True)
class Identidade:
    """Emitida no servidor após validação de identidade, ou por uma simulação local."""

    emissor: str
    sujeito: str
    perfil: str


@dataclass(frozen=True)
class Permissoes:
    ativos: frozenset[str]
    documentos: frozenset[str]
    telemetria: bool
    historico: bool
    decidir: bool


class AcessoNegado(PermissionError):
    """A operação está fora das permissões do perfil."""


class PoliticaAcesso:
    def __init__(self, dados):
        self.versao = dados["versao"]
        self.perfis = {
            perfil: Permissoes(
                frozenset(regra["ativos"]), frozenset(regra["documentos"]),
                regra["telemetria"] is True, regra["historico"] is True, regra["decidir"] is True,
            )
            for perfil, regra in dados["perfis"].items()
        }

    def autorizar(self, identidade, ativo):
        permissoes = self.perfis.get(identidade.perfil)
        if permissoes is None or ativo not in permissoes.ativos:
            raise AcessoNegado("Ativo indisponível para este perfil.")
        return permissoes


def utc():
    return datetime.now(timezone.utc).isoformat()


class AuditoriaAssistente:
    """Referência SQLite de uso no protótipo, com decisões vinculadas ao trace."""

    def __init__(self, caminho, chave):
        if len(chave) < 32:
            raise ValueError("A chave de pseudonimização precisa ter pelo menos 32 bytes.")
        self._chave = chave
        self._trava = Lock()
        self._db = sqlite3.connect(caminho, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS respostas (
                trace_id TEXT PRIMARY KEY,
                sujeito TEXT NOT NULL,
                perfil TEXT NOT NULL,
                ativo TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                tipo TEXT NOT NULL,
                detalhes TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decisoes (
                trace_id TEXT PRIMARY KEY REFERENCES respostas(trace_id),
                decisao TEXT NOT NULL CHECK (decisao IN ('aceitou', 'rejeitou', 'escalou')),
                timestamp TEXT NOT NULL
            );
        """)

    def _pseudonimo(self, *campos):
        entrada = json.dumps(campos, ensure_ascii=False).encode("utf-8")
        return hmac.new(self._chave, entrada, hashlib.sha256).hexdigest()

    def registrar_resposta(self, identidade, ativo, tipo, **detalhes):
        trace_id = str(uuid4())
        with self._trava, self._db:
            self._db.execute(
                "INSERT INTO respostas VALUES (?, ?, ?, ?, ?, ?, ?)",
                (trace_id, self._pseudonimo("sujeito", identidade.emissor, identidade.sujeito),
                 self._pseudonimo("perfil", identidade.perfil), ativo, utc(), tipo,
                 json.dumps(detalhes, ensure_ascii=False)),
            )
        return trace_id

    def registrar_decisao(self, identidade, ativo, trace_id, decisao):
        if decisao not in {"aceitou", "rejeitou", "escalou"}:
            raise ValueError("A decisão deve ser aceitou, rejeitou ou escalou.")
        sujeito = self._pseudonimo("sujeito", identidade.emissor, identidade.sujeito)
        perfil = self._pseudonimo("perfil", identidade.perfil)
        with self._trava, self._db:
            resposta = self._db.execute(
                """SELECT tipo FROM respostas WHERE trace_id = ?
                   AND sujeito = ? AND perfil = ? AND ativo = ?""",
                (trace_id, sujeito, perfil, ativo),
            ).fetchone()
            if resposta is None or resposta[0] not in {"recomendacao_preliminar", "revisao_humana"}:
                raise AcessoNegado("Trace indisponível para decisão.")
            if resposta[0] == "revisao_humana" and decisao != "escalou":
                raise ValueError("Uma solicitação de revisão só pode ser escalada.")
            self._db.execute(
                "INSERT INTO decisoes VALUES (?, ?, ?) ON CONFLICT(trace_id) DO NOTHING",
                (trace_id, decisao, utc()),
            )
            gravada = self._db.execute("SELECT decisao FROM decisoes WHERE trace_id = ?", (trace_id,)).fetchone()
            if gravada[0] != decisao:
                raise ValueError("Este trace já tem uma decisão final.")

    def evidencia(self, trace_id):
        """Leitura interna de evidência. A interface do operador não expõe esta operação."""
        with self._trava:
            linha = self._db.execute(
                """SELECT r.timestamp, r.ativo, r.sujeito, r.perfil, r.tipo, r.detalhes, d.decisao, d.timestamp
                   FROM respostas r LEFT JOIN decisoes d ON d.trace_id = r.trace_id WHERE r.trace_id = ?""",
                (trace_id,),
            ).fetchone()
        if linha is None:
            raise KeyError(trace_id)
        instante, ativo, sujeito, perfil, tipo, detalhes, decisao, data_decisao = linha
        return {"trace_id": trace_id, "timestamp_utc": instante, "ativo": ativo,
                "usuario_pseudonimizado": sujeito, "perfil_pseudonimizado": perfil, "tipo": tipo,
                **json.loads(detalhes), "decisao_final_operador": decisao, "timestamp_decisao_utc": data_decisao}

    def close(self):
        with self._trava:
            self._db.close()
