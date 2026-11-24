# FIAP × Forzy · PLN para motores elétricos

Sprints 3 e 4 do Challenge. O protótipo usa dados simulados de quatro motores de baixa tensão e passagens derivadas dos manuais oficiais da ABB e da WEG.

## Entregáveis

| Item | Arquivo |
| --- | --- |
| Sprint 3 · Alertas, classificação e relatórios | [Notebook executado](sprint3_pln_alertas.ipynb) |
| Sprint 4 · RAG, assistente e avaliação | [Notebook executado](sprint4_pln_rag.ipynb) |
| Alertas e referências para ROUGE | [Alertas](dados/alertas_teste.csv) · [Referências dos relatórios](dados/referencias_relatorios.json) |
| Eventos rotulados | [Treino e teste](dados/eventos.csv) |
| 20 perguntas de troubleshooting | [Perguntas, respostas de referência e IDs de passagens relevantes](dados/perguntas_troubleshooting.json) |
| Resultados | [Sprint 3](resultados/sprint3.json) · [Sprint 4](resultados/sprint4.json) · [Relatório diário](resultados/relatorio_diario.txt) · [Relatório semanal](resultados/relatorio_semanal.txt) |
| Documento final | [Relatório unificado em PDF](output/pdf/relatorio_final_fiap_forzy.pdf) |
| Governança da Sprint 4 | [Anexo técnico de integração e operação](docs/governanca-assistente.md) · [Amostra de auditoria por Trace ID](resultados/auditoria_demo.json) |
| Demonstração | [Vídeo em MP4](output/video/demonstracao_fiap_forzy.mp4) · [Transcrição dos três cenários](resultados/demonstracao.json) |

## Executar no Colab

1. Neste repositório privado, baixe um ZIP pelo menu **Code → Download ZIP**.
2. No Colab, abra **File → Upload notebook** e envie o arquivo `.ipynb` da sprint.
3. Execute as células em ordem. Quando a primeira célula solicitar, envie o ZIP do repositório. Ela localizará o código e instalará as dependências.
4. Na primeira execução, aguarde o download dos pesos do Hugging Face. A Sprint 3 usa cerca de 1,1 GB e a Sprint 4, cerca de 2,1 GB no total. Os notebooks rodam em CPU e usam CUDA quando disponível.

## Executar localmente

Use Python 3.10 ou superior e rode os comandos na raiz do projeto.

```bash
python -m pip install -r requirements.txt
python -m motor_pln.avaliacao todos
python -m motor_pln.chat MT-042
python -m unittest discover -s tests -v
```

Execute `python -m motor_pln.avaliacao 3` ou `python -m motor_pln.avaliacao 4` para avaliar uma sprint por vez. O teste da Sprint 4 salva o índice de embeddings e os metadados em `tmp/indice`. Para voltar a um ativo com memória limpa, inicie outra sessão de chat.

### Verificar permissões e auditoria

Execute `python -m motor_pln.chat MT-042 --perfil consulta_documental_demo` para ver a mesma consulta com acesso apenas ao manual. O perfil `operador_demo` pode consultar a telemetria simulada e vincular uma decisão ao Trace ID com `decisao TRACE_ID aceitou`, `rejeitou` ou `escalou` como último argumento. A gravação local fica em `tmp/auditoria.sqlite3`. Os perfis oficiais, o provedor de identidade e a fila de ocorrências entram na integração com a plataforma do grupo. [Governança do assistente](docs/governanca-assistente.md)

## Resultados da execução

- **Sprint 3** · F1 macro de 0,960 com o E5 ajustado e 0,882 com TF-IDF e regressão logística sobre os mesmos 25 eventos simulados. ROUGE-L médio de 0,476 sobre 11 resumos. O diário e o semanal preservam referências no formato `[id_da_leitura/sensor]`.
- **Sprint 4** · Recall@3 de 1,000, precision@3 de 0,333 e context precision@3 de 0,975 no gabarito de 20 perguntas. A passagem escolhida foi relevante em 18/20 respostas. A fidelidade extrativa foi 1,000, pois cada texto emitido corresponde ao trecho citado.
- **Limite observado** · O diagnóstico com geração livre propôs um torque sem sustentação nas passagens recuperadas. O assistente usa seleção restrita à evidência e devolve baixa confiança quando falta a especificação. O resultado de relevância é exploratório, pois o peso da seleção foi ajustado após observar esta base. [Testes de limites](resultados/limites.json)

## Fontes

- Manual de motores de baixa tensão da ABB, 3GZF500730-85 rev. H, seções 7 e 10. [Manual oficial ABB](https://library.e.abb.com/public/86dc32be9e2e4f99a8afd1a97dec5bc4/3GZF500730-85%20RevH_EN%2006-2022_lowres.pdf)
- Manual geral de motores elétricos WEG 50033244, seções 5 e 8. [Manual oficial WEG](https://static.weg.net/medias/downloadcenter/h0c/hfd/WEG-WMO-iom-installation-operation-and-maintenance-manual-of-electric-motors-50033244-manual-pt-en-es-web.pdf)
- Embeddings multilingual-e5-base e Qwen2.5-0.5B-Instruct com revisões fixas no código. [E5](https://huggingface.co/intfloat/multilingual-e5-base) · [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
