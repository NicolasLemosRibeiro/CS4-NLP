import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from motor_pln.governanca import AcessoNegado, AuditoriaAssistente, Identidade, PoliticaAcesso
from motor_pln.operacional import ler_json
from motor_pln.rag import Assistente, IndiceVetorial, Recuperado, carregar_chunks


class GovernancaTest(unittest.TestCase):
    def setUp(self):
        self.politica = PoliticaAcesso(ler_json("acesso_demo.json"))
        self.auditoria = AuditoriaAssistente(":memory:", bytes(range(32)))
        self.addCleanup(self.auditoria.close)
        self.indice = Mock(versao_base="teste-base")
        self.seletor = Mock(return_value={"A": 0.97, "X": 0.03})
        trecho = next(c for c in carregar_chunks() if c.id == "abb-calor-tensao-1")
        self.indice.buscar.return_value = [Recuperado(trecho, 0.92, 0.4, 0.992)]

    def sessao(self, perfil="operador_demo", sujeito="teste-sub", ativo="MT-042", **opcoes):
        return Assistente(self.indice, self.seletor, ativo, identidade=Identidade("teste", sujeito, perfil),
                         politica=self.politica, auditoria=self.auditoria, **opcoes)

    def test_ativo_recusado_antes_de_carregar_telemetria(self):
        leitor = Mock(side_effect=AssertionError("leitura de telemetria indevida"))
        with self.assertRaises(AcessoNegado):
            self.sessao("consulta_documental_demo", ativo="MT-017", alerta_provider=leitor)
        leitor.assert_not_called()
        self.indice.buscar.assert_not_called()

    def test_perfil_documental_nao_recebe_telemetria_ou_memoria(self):
        leitor = Mock(side_effect=AssertionError("leitura de telemetria indevida"))
        chat = self.sessao("consulta_documental_demo", alerta_provider=leitor)
        resposta = chat.perguntar("O motor aquece. O que pode causar desequilíbrio de tensão?")
        self.assertEqual("consulta_documental", resposta.tipo)
        self.assertEqual("", resposta.telemetria)
        contexto = self.seletor.call_args.args[1]
        self.assertEqual([], contexto["alertas"])
        self.assertEqual([], contexto["tipos"])
        self.assertFalse(chat.historico)
        self.assertNotIn("[S-", resposta.formatar())
        self.assertEqual([], self.auditoria.evidencia(resposta.trace_id)["fontes_operacionais"])
        self.assertEqual(chat.permissoes.documentos, self.indice.buscar.call_args.kwargs["documentos_autorizados"])

    def test_indice_aplica_acl_antes_de_classificar_passagens(self):
        original = next(c for c in carregar_chunks() if c.id == "abb-calor-tensao-1")
        negado = replace(original, id="teste-em-revisao", versao_documento="rev-confidencial")
        encoder = Mock()
        encoder.encode.side_effect = lambda entrada, **kw: (
            np.ones(8) if isinstance(entrada, str) else np.ones((len(entrada), 8))
        )
        with patch("motor_pln.rag.carregar_encoder", return_value=encoder):
            indice = IndiceVetorial([original, negado])
        estado = {"fabricante": original.fabricante, "familia": original.familia, "tipos": []}
        saida = indice.buscar("Por que a tensão está desequilibrada?", estado,
                             documentos_autorizados={original.chave_documento})
        self.assertEqual([original.id], [p.chunk.id for p in saida])
        self.assertEqual([], indice.buscar("motor", estado, documentos_autorizados=set()))

    def test_recomendacao_cita_evidencias_e_pseudonimiza_identidade(self):
        chat = self.sessao(sujeito="operador-exemplo-id", versao_modelo_ml="detector-teste@1")
        resposta = chat.perguntar("Desequilíbrio de tensão e temperatura elevada no motor?")
        registro = self.auditoria.evidencia(resposta.trace_id)
        self.assertEqual("recomendacao_preliminar", resposta.tipo)
        self.assertIn("[S-007/UT-042]", resposta.formatar())
        self.assertIn("§10", resposta.formatar())
        self.assertEqual(["[S-007/UT-042]", "[S-004/TT-042]"], registro["fontes_motivadoras"])
        self.assertEqual("detector-teste@1", registro["versao_modelo_ml"])
        self.assertEqual("H-2022-06", registro["documentos_recuperados"][0]["versao_documento"])
        self.assertNotIn("operador-exemplo-id", json.dumps(registro))
        self.assertNotIn("operador_demo", json.dumps(registro))

    def test_decisao_vinculada_a_identidade_e_idempotente(self):
        chat = self.sessao()
        resposta = chat.perguntar("Motor aquece com desequilíbrio de tensão nos terminais.")
        for acesso in (self.sessao(sujeito="outra-pessoa"), self.sessao("consulta_documental_demo")):
            with self.assertRaises(AcessoNegado):
                acesso.decidir(resposta.trace_id, "aceitou")
        chat.decidir(resposta.trace_id, "aceitou")
        primeiro = self.auditoria.evidencia(resposta.trace_id)
        chat.decidir(resposta.trace_id, "aceitou")
        self.assertEqual(primeiro, self.auditoria.evidencia(resposta.trace_id))
        with self.assertRaises(ValueError):
            chat.decidir(resposta.trace_id, "rejeitou")

    def test_sem_fonte_encaminha_para_revisao_sem_registrar_pergunta(self):
        self.indice.buscar.return_value = []
        chat = self.sessao()
        resposta = chat.perguntar("Motor com temperatura diferente, evento abcde-que-nao-deve-aparecer?")
        self.assertIn("revisão humana", resposta.formatar())
        self.assertNotIn("abcde-que-nao-deve-aparecer", json.dumps(self.auditoria.evidencia(resposta.trace_id)))
        self.seletor.assert_not_called()
        with self.assertRaises(ValueError):
            chat.decidir(resposta.trace_id, "aceitou")
        chat.decidir(resposta.trace_id, "escalou")
        self.assertEqual("escalou", self.auditoria.evidencia(resposta.trace_id)["decisao_final_operador"])

    def test_revogacao_na_sessao_derruba_contexto_e_memoria(self):
        chat = self.sessao()
        chat.perguntar("Motor aquece com desequilíbrio de tensão.")
        self.assertTrue(chat.historico)
        self.politica.perfis["operador_demo"] = self.politica.perfis["consulta_documental_demo"]
        resposta = chat.perguntar("Motor aquece com desequilíbrio de tensão.")
        self.assertEqual("", resposta.telemetria)
        self.assertFalse(chat.historico)
        self.assertEqual("", chat.ultima_consulta)
