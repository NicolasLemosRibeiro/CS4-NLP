# Governança do assistente Forzy

Este anexo técnico da Sprint 4 reúne controles do protótipo de PLN e o desenho de integração com a plataforma Forzy. Os controles executados usam os quatro motores simulados do projeto. As metas operacionais e o fluxo de promoção são propostas para o piloto.

## 1. Autorização e Segurança by Design

A sessão autoriza o ativo no back-end antes de carregar telemetria. O índice só ranqueia documentos cujos IDs e revisões o perfil pode consultar. A política é reavaliada a cada turno e decisão. Se o escopo muda, o assistente limpa o contexto e a memória antes da próxima consulta. A memória de até três turnos pertence à sessão do ativo. A base de dados atual cobre os manuais e alertas simulados.

| Perfil de demonstração | Ativos | Documentos e versões | Telemetria e estado | Memória de conversa | Decisão |
| --- | --- | --- | --- | --- | --- |
| `operador_demo` | MT-042, MT-017, MT-063 e MT-028 | Manual compatível com o fabricante e a família do motor, dentro da lista de versões autorizadas | Últimos alertas disponíveis por sensor na janela do protótipo | Até três turnos da sessão | Registra aceite, rejeição ou escalamento |
| `consulta_documental_demo` | MT-042 | ABB 3GZF500730-85 rev. H de 06/2022 | Apenas cadastro mínimo do motor | Desabilitada | Indisponível |

Use a política aprovada do painel como fonte única quando integrar os perfis oficiais. A consulta de histórico de ocorrências precisa da mesma autorização por ativo e período, aplicada antes da leitura no banco. O protótipo atual não carrega ordens de serviço ou ocorrências do RPA. [Política de demonstração](../dados/acesso_demo.json)

Na plataforma, o back-end deve formar a identidade a partir da sessão autenticada pelo provedor corporativo. Para OIDC, validar emissor, audiência, assinatura, expiração e demais claims aplicáveis ao fluxo. Se a Forzy usar SAML, a federação pode traduzir a sessão corporativa para a mesma identidade interna. O cliente não envia o perfil usado para autorizar a ferramenta. O identificador do usuário e o nome do perfil são pseudonimizados com HMAC-SHA-256. Tokens, senhas, perguntas livres e prompts ficam fora da trilha. A chave de auditoria e as credenciais do provedor devem ser injetadas a partir de um Vault ou de variáveis protegidas. [Especificação OIDC, §3.1.3.7](https://openid.net/specs/openid-connect-core-1_0-18.html#IDTokenValidation)

O terminal usa SQLite em `tmp/auditoria.sqlite3`. Se `MOTOR_PLN_AUDIT_KEY` estiver ausente, a demonstração cria uma chave efêmera. O arquivo conserva a trilha, e as decisões de traces anteriores exigem a mesma chave para comprovar o vínculo com a identidade. Para a plataforma, use segredo estável de no mínimo 32 bytes, conta de gravação restrita, retenção aprovada e acesso de leitura separado. Os eventos do protótipo são acrescentados via aplicação. A proteção contra alterações diretas no arquivo pertence à infraestrutura.

## 2. Dicionário de rastreabilidade

| Campo | Origem e regra |
| --- | --- |
| `trace_id`, `timestamp_utc`, `ativo` | UUID gerado no back-end, horário de gravação em UTC e ativo autorizado da sessão |
| `usuario_pseudonimizado`, `perfil_pseudonimizado` | HMAC do emissor e sujeito, e HMAC do perfil autorizado, com domínios distintos |
| `documentos_recuperados[]` | ID e revisão do documento, ID do trecho, seção e página, na ordem da recuperação autorizada |
| `trecho_citado`, `confianca`, `tipo`, `motivo` | Trecho selecionado, faixa documental e resultado do turno, incluindo consulta, recomendação preliminar ou revisão humana |
| `modelo_llm`, `modelo_embeddings`, `versao_assistente` | Modelo e revisão fixados na execução e versão da regra do assistente |
| `versao_base_conhecimento`, `versao_politica` | SHA-256 dos trechos e metadados indexados e versão da política que autorizou a operação |
| `fontes_operacionais`, `fontes_motivadoras` | Referências de leituras autorizadas disponíveis no turno e subconjunto usado como evidência da recomendação |
| `origem_alertas`, `versao_modelo_ml` | Origem e versão recebidas do detector. Na demonstração, os alertas vêm do CSV simulado e a versão de ML é nula |
| `decisao_final_operador`, `timestamp_decisao_utc` | Evento separado vinculado ao trace. Aceite, rejeição e escalamento exigem permissão e vínculo com a identidade. Até o registro, o valor permanece nulo |

Uma recomendação preliminar exige, no mesmo turno, documento e seção citados e a referência `[id_da_leitura/sensor]` de evidência autorizada. Por exemplo, a recomendação elétrica para MT-042 cita a tabela 10.1 do manual ABB e as leituras S-007/UT-042 e S-004/TT-042. Uma explicação geral do manual aparece como consulta documental. Quando faltam fonte ou especificação, o assistente sinaliza revisão humana e exibe o Trace ID. O terminal permite registrar a decisão de escalar. O envio da ocorrência à fila da Forzy é uma integração de plataforma. [Amostra de auditoria](../resultados/auditoria_demo.json)

Ao integrar o RPA, registre a chave da ocorrência, o trace de origem quando houver, o principal de serviço, o horário, a ação executada e o resultado. Use uma chave de idempotência por evento e mantenha a decisão humana em evento próprio. Permissões de automação devem cobrir apenas os tipos de ocorrência aprovados. O aceite da orientação no assistente não dispara alteração de limiar, intervenção no ativo ou escrita no controlador.

## 3. Pipeline governado proposto

| Camada | Dados Forzy | Evidência e controle |
| --- | --- | --- |
| Bronze | Telemetria bruta com valor, TAG e timestamps de medição e recebimento, fotos da placa e versões recebidas dos manuais | Preservar o valor original e atribuir ID de ingestão para reprocessamento |
| Silver | Unidades convertidas, cadastro ativo–sensor validado, fase operacional, regras de negócio e seções técnicas com revisão | Validar integridade, unidade, sequência temporal, duplicidade, consistência do sensor e revisão do documento |
| Gold | KPIs do painel, alertas e narrativas, trechos em índice vetorial e trilha publicada para a plataforma | Publicar versões vinculadas a fontes Bronze/Silver e ao contrato aprovado. Aplicar a autorização do painel também ao RAG |

O primeiro Quality Gate de conteúdo fica na promoção Bronze → Silver. Retenha o bruto e coloque leituras inválidas em quarentena antes que alimentem KPIs ou o contexto conversacional. Em operação, uma sequência de zeros no sensor de temperatura do enrolamento precisa ser comparada ao estado de carga, à faixa física aprovada e aos sinais vizinhos. Um zero isolado, sem contexto, não define defeito. [Arquitetura Medallion](https://docs.databricks.com/aws/en/lakehouse/medallion)

| Gate de promoção | Evidência de aceite prevista |
| --- | --- |
| MAT | A equipe executa cenários elétrico, mecânico e preventivo. Verifica autorização, citação, revisão humana e trilha de decisão. Aprova a versão somente quando os casos obrigatórios passam |
| Regressão contra Golden Dataset | Rodar o gabarito de 20 perguntas, o conjunto de alertas existente e os testes de autorização. Usar a linha de base do protótipo de 20/20 em Recall@3 e 18/20 em relevância até a validação de um segundo conjunto independente. Bloquear qualquer regressão de acesso |
| Linter semântico | Verificar IDs únicos de trecho, revisão declarada, seção e página, compatibilidade TAG–unidade e a ligação de evidências dos alertas. Na recomendação, validar a presença de fonte técnica e operacional |
| Varredura de segredos | Examinar o diff, os notebooks com saídas, o repositório e o artefato de release. Bloquear presença de credenciais e remover dumps reais dos artefatos de teste |
| Canary | Publicar o pacote candidato para um grupo piloto inicialmente em leitura. Comparar recusas, latência, qualidade das fontes e cobertura de auditoria com a versão anterior. Parar a expansão se houver acesso indevido ou falha de rastreabilidade |

A unidade de implantação inclui o código, a política, a versão do índice, os modelos e os metadados de origem. Um rollback repõe o pacote anterior compatível de forma atômica e conserva os traces já registrados. Se a política anterior for mais permissiva, mantenha a política vigente no retorno ou suspenda o assistente até validar a combinação. O cabeçalho do painel deve mostrar a versão ativa e o link para o changelog. Em mudança MAJOR, exibir banner com impacto, data e caminho de migração para os perfis afetados.

## 4. Operação contínua proposta

Metas iniciais para um piloto com cadência de telemetria de um minuto em regime monitorado. O painel mede cada indicador em janela móvel de 28 dias e separa paradas programadas declaradas de falhas de coleta. A Forzy valida a cadência, os limites e a tolerância operacional antes de adotá-los.

| SLO | Meta inicial | SLI e justificativa |
| --- | --- | --- |
| Freshness | 99% dos minutos monitorados com última leitura válida no painel até 2 min atrás | Minutos em que o sensor mostra uma leitura válida recente divididos pelos minutos previstos. Dois minutos acomodam aquisição e ingestão de um ciclo adicional |
| Completude | 99% das amostras válidas esperadas | Amostras válidas e deduplicadas ÷ amostras esperadas em regime monitorado. Quarentena e perdas de coleta consomem orçamento |
| Precisão dos alertas | 98% dos alertas revisados classificados como procedentes pela manutenção | Verdadeiros positivos ÷ alertas revisados. Publicar também a taxa de revisão e o volume pendente para dar contexto ao indicador |
| Disponibilidade | 99,5% das consultas elegíveis bem-sucedidas por serviço | Respostas válidas ÷ requisições sintéticas autenticadas ao painel e ao RAG, medidos separadamente. Recusa correta por falta de evidência é resposta válida do RAG |

O orçamento tolerável é `1 − SLO` por indicador. Consumir 25% do orçamento em 24 h abre triagem técnica. Esgotar qualquer orçamento em 28 dias congela funcionalidades e libera correções de confiabilidade e segurança. A Engenharia mede a recuperação e o Quality Engineer confirma a regressão. O Data Product Owner comunica à Forzy impacto, evidência, contenção e previsão de nova atualização. O squad retoma mudanças quando a causa estiver contida e a janela móvel voltar à meta. [Política de Error Budget do Google SRE](https://sre.google/workbook/error-budget-policy/)

| Dimensão do painel | Indicadores e recortes previstos |
| --- | --- |
| Uso | Sessões, consultas por classe de ativo, proporção de recomendações aceitas, rejeitadas e escaladas e tempo até decisão |
| Performance | Latência p50/p95 de busca e geração, tempo de ingestão ao painel e disponibilidade por serviço |
| Integridade | Freshness por TAG, amostras em quarentena, proporção de fontes válidas, taxa de cobertura da auditoria e versões do detector e índice |
| Segurança | Recusas de acesso, decisões recusadas por vínculo de identidade, trilhas com dados fora do esquema e falhas de gravação do log |

### 4.1. Postmortem simulado de telemetria

**Impacto simulado.** Das 08h às 10h, o TT-042 enviou 120 zeros consecutivos com o MT-042 em operação. As leituras ficaram em quarentena. O painel perdeu freshness por aproximadamente 118 minutos após a tolerância de 2 min. Em uma janela com 40.320 minutos previstos para essa TAG, o caso consumiria cerca de 29% do orçamento de freshness de 403,2 minutos.

**Linha do tempo simulada.** Às 08h, o coletor passou a produzir zeros e o sensor elétrico continuou atualizando. Às 08h02, a última temperatura válida ficou fora da meta. Às 08h05, a operação marcou a TAG como indisponível e o assistente deixou de usar esse sinal como evidência. Às 10h, a coleta retornou. A equipe conferiu novas amostras e preservou os valores brutos para investigação.

**Hipótese de causa e ações.** No cenário, o adaptador converte falhas de leitura em zero e o contrato permite o mesmo valor para dado medido e ausência de sinal. Corrigir o contrato do adaptador para devolver estado explícito, testar a janela com o motor ligado e registrar o tempo até detecção e até recuperação. Incluir a perda de temperatura sem perda de outros sinais no Golden Dataset de alertas e exigir validação da quarentena antes da próxima promoção.

## 5. Squad DevData e rotina de manutenção

| Papel | Escopo | Fora de escopo |
| --- | --- | --- |
| Data Product Owner | Prioriza requisitos, pactua SLOs e comunica releases e incidentes à Forzy | Aprovar sozinho intervenções físicas |
| Data Engineer | Opera ingestão, quarentena, publicação versionada e rollback | Definir sozinho limites de operação do equipamento |
| Data Analyst/Scientist | Mantém definições de métricas, referências de avaliação e análise de erros | Liberar acesso a dados ou tomar a decisão do operador |
| Quality Engineer | Mantém cenários de aceite e regressão, registra evidências e bloqueia promoção quando um gate falha | Alterar a linha de base de avaliação sem revisão |
| DevData Coach | Mantém a prática de revisão em pares, acompanha o fluxo e facilita exercícios de recuperação | Substituir responsáveis técnicos pelo ativo e pela segurança |

O README e este anexo colocam os comandos, dados de exemplo, critérios de aceitação e rollback ao alcance de uma segunda pessoa. Cada mudança passa por revisão em pares e pode ser exercitada em um Colab ou ambiente local descartável antes da promoção. Essas rotinas sustentam a redução de dependência individual e a experimentação isolada. A distribuição nominal do squad depende da composição informada pelo grupo. [Manifesto DataOps, princípios 7 e 12](https://dataopsmanifesto.org/en/)

## 6. Reproduzir a evidência

```bash
python -m unittest discover -s tests -v
python -m motor_pln.avaliacao 4
python -m motor_pln.chat MT-042 --perfil consulta_documental_demo
python -m motor_pln.chat MT-042 --perfil operador_demo
```

O [notebook da Sprint 4](../sprint4_pln_rag.ipynb) demonstra a mesma pergunta para os dois perfis, a recusa de outro ativo e a trilha de aceite e escalamento. Essas saídas podem ser exibidas na defesa como evidência funcional. O vídeo de PLN mostra os três casos de troubleshooting em 3min09s. A defesa de governança tem formato e duração próprios, de 5 a 10 minutos.
