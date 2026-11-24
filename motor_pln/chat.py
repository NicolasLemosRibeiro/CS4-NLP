"""Assistente interativo no terminal. Execute como python -m motor_pln.chat MT-042."""

import argparse

from .operacional import ler_json
from .rag import Assistente, IndiceVetorial, SeletorQwen


def main():
    ativos = ler_json("ativos.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ativo", choices=sorted(ativos))
    args = parser.parse_args()
    chat = Assistente(IndiceVetorial(), SeletorQwen(), args.ativo)
    print(f"Motor {args.ativo} • {chat.estado['estado']} • Telemetria simulada")
    print("Digite uma pergunta ou 'sair'.")
    while True:
        try:
            pergunta = input("\nOperador › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pergunta.lower() == "sair":
            break
        print(chat.perguntar(pergunta).formatar())


if __name__ == "__main__":
    main()
