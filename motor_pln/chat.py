"""Assistente interativo no terminal. Execute como python -m motor_pln.chat MT-042."""

import argparse
import os
import secrets

from .governanca import AcessoNegado, AuditoriaAssistente
from .operacional import ROOT, ler_json
from .rag import IndiceVetorial, SeletorQwen, criar_chat_demo


def main():
    ativos = ler_json("ativos.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ativo", choices=sorted(ativos))
    parser.add_argument("--perfil", choices=sorted(ler_json("acesso_demo.json")["perfis"]), default="operador_demo")
    args = parser.parse_args()
    pasta = ROOT / "tmp"
    pasta.mkdir(exist_ok=True)
    segredo = os.environ.get("MOTOR_PLN_AUDIT_KEY")
    auditoria = AuditoriaAssistente(pasta / "auditoria.sqlite3",
                                   segredo.encode("utf-8") if segredo else secrets.token_bytes(32))
    try:
        chat = criar_chat_demo(IndiceVetorial(), SeletorQwen(), args.ativo, perfil=args.perfil, auditoria=auditoria)
        conversar(chat)
    except AcessoNegado as erro:
        parser.exit(2, f"{erro}\n")
    finally:
        auditoria.close()


def conversar(chat):
    print(f"Motor {chat.ativo} • Perfil de demonstração {chat.identidade.perfil}")
    print("Digite uma pergunta, 'decisao TRACE_ID aceitou|rejeitou|escalou' ou 'sair'.")
    while True:
        try:
            pergunta = input("\nOperador › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pergunta.lower() == "sair":
            break
        if pergunta.startswith("decisao "):
            try:
                _, trace_id, decisao = pergunta.split()
                chat.decidir(trace_id, decisao)
                print("Decisão registrada.")
            except (ValueError, AcessoNegado) as erro:
                print(f"Decisão recusada. {erro}")
            continue
        print(chat.perguntar(pergunta).formatar())


if __name__ == "__main__":
    main()
