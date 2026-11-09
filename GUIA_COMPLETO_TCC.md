# Guia Completo do TCC

> **Detecção de falhas em compressores de ar metroferroviários por monitoramento de condição e assistente de consulta documental (RAG): um estudo com os conjuntos MetroPT-3, MetroPT e MetroPT2**
>
> Lucas de Moraes Silveira · Raphael Nobuyuki Haga Okuyama · Ronaldo Simeone Antonio
> Orientador: Prof. Marco Antonio Montebello Junior
> Engenharia da Computação — Centro Universitário Facens · Sorocaba/SP · 2026

Este documento explica o trabalho inteiro em linguagem direta: o problema, os dados, a
arquitetura, cada linguagem e ferramenta e onde ela aparece no código, cada método e
**por que** ele foi escolhido, um passo a passo (walk-through) de ponta a ponta, os
resultados, o que o sistema faz e não faz, e as perguntas que a banca provavelmente fará.
Todos os números vêm da monografia e dos relatórios congelados em 22/10/2026
(`docs/results_freeze.md`, verificáveis pelo `docs/reproducibility_manifest.json`).

---

## Sumário

1. [O TCC em uma página](#1-o-tcc-em-uma-página)
2. [O problema e a motivação](#2-o-problema-e-a-motivação)
3. [Glossário rápido](#3-glossário-rápido)
4. [Os dados](#4-os-dados)
5. [Arquitetura do sistema](#5-arquitetura-do-sistema)
6. [Linguagens e tecnologias — onde e por quê](#6-linguagens-e-tecnologias--onde-e-por-quê)
7. [Metodologia — cada técnica, como funciona e por que foi usada](#7-metodologia--cada-técnica-como-funciona-e-por-que-foi-usada)
8. [Walk-through 1 — de uma leitura do sensor ao plano de manutenção](#8-walk-through-1--de-uma-leitura-do-sensor-ao-plano-de-manutenção)
9. [Walk-through 2 — como um modelo é avaliado (uma dobra)](#9-walk-through-2--como-um-modelo-é-avaliado-uma-dobra)
10. [Resultados principais](#10-resultados-principais)
11. [O que o sistema faz e o que não faz](#11-o-que-o-sistema-faz-e-o-que-não-faz)
12. [Limitações e ameaças à validade](#12-limitações-e-ameaças-à-validade)
13. [Perguntas prováveis da banca](#13-perguntas-prováveis-da-banca)
14. [Mapa do repositório — onde está cada coisa](#14-mapa-do-repositório--onde-está-cada-coisa)
15. [Como rodar e como reproduzir](#15-como-rodar-e-como-reproduzir)
16. [Trabalhos futuros](#16-trabalhos-futuros)
- [Apêndice A — Fundamentos teóricos e fórmulas](#apêndice-a--fundamentos-teóricos-e-fórmulas-cap-2-da-monografia)
- [Apêndice B — Como cada algoritmo funciona por dentro](#apêndice-b--como-cada-algoritmo-funciona-por-dentro)
- [Apêndice C — Conceitos de software e infraestrutura](#apêndice-c--conceitos-de-software-e-infraestrutura)
- [Apêndice D — Trabalhos correlatos](#apêndice-d--trabalhos-correlatos-cap-3-da-monografia)
- [Apêndice E — Normas e indicadores](#apêndice-e--normas-e-indicadores-citados)
- [Apêndice F — Situação dos objetivos específicos](#apêndice-f--situação-dos-objetivos-específicos-quadro-6)

---

## 1. O TCC em uma página

**Objetivo geral.** Desenvolver e avaliar, com rigor metodológico, uma plataforma de
monitoramento de condição dos compressores de ar (APU, *Air Production Unit*) de trens do
metrô do Porto que **detecte falhas** e **oriente o técnico** depois do alarme por meio de um
assistente baseado em RAG, integrado aos manuais via MCP (*Model Context Protocol*).

**O que foi construído.**

- Um pipeline de ML que harmoniza três conjuntos públicos (MetroPT-3, MetroPT, MetroPT2),
  gera atributos, treina **8 modelos** (regressão logística, Random Forest, XGBoost, MLP, TCN,
  BiLSTM, PatchTST, Autoencoder) e **2 detectores estatísticos** (CUSUM, EWMA) e os avalia
  sob um **protocolo sem vazamento de dados**.
- Uma plataforma web em tempo real: simulador de sensores → inferência ONNX → alertas por
  WebSocket → painel Next.js → histórico de eventos e ordens de serviço → notificações
  (Telegram/e-mail).
- Um **assistente de manutenção** que consulta manuais técnicos por um servidor MCP, gera
  planos com um LLM **local** (Llama 3.2 3B via Ollama) e **se abstém** quando não acha
  contexto confiável, com barreiras determinísticas contra injeção de instruções e
  procedimentos inseguros.

**A resposta curta (o achado central).**

| Pergunta | Resposta honesta |
|---|---|
| O sistema detecta falhas? | **Sim, falhas em andamento** — de 1 a 3 das 6 falhas de teste por modelo (4 no EWMA), com 0,26 a 1,04 alarme falso/dia. Vazamentos de ar são detectados até em um trem **nunca visto** (MetroPT2). |
| Antecipa falhas (≥ 2 h antes)? | **Não.** Nenhum modelo supera o acaso no estudo de antecipação. |
| Estima o tempo até a falha (RUL)? | **Não.** Índice C = 0,48 (acaso = 0,5), pior que um referencial ingênuo (0,65). |
| Identifica o tipo de falha? | **Não.** Os sensores são compartilhados por todos os componentes e o corpus não tem tabela de defeitos. |
| Algum modelo é estatisticamente melhor? | **Não.** Com 6 dobras, nenhum passa no teste de Wilcoxon (menor p = 0,094, EWMA). |
| Por que os números são baixos se a literatura fala em 99%? | Porque **a forma de avaliar decide o resultado**: o mesmo Random Forest vai de PR-AUC **0,9992** (divisão aleatória, com vazamento) para **0,436** (validação temporal purgada). |
| O assistente funciona? | Funciona **como mecanismo seguro**: nunca inventou procedimento para pergunta sem resposta, mas se absteve em 94–96% das perguntas em produção. |

**Contribuições.** (1) Um protocolo de avaliação reprodutível para detecção de falhas em
séries temporais de sensores; (2) a quantificação, com o mesmo modelo e os mesmos dados, de
quanto a divisão aleatória infla as métricas; (3) a integração detecção + assistente RAG/MCP
que prefere se abster a inventar; (4) o registro explícito do que **não** funcionou.

---

## 2. O problema e a motivação

**Estratégias de manutenção.** *Corretiva* (age depois da falha), *preventiva* (intervalos
fixos) e *baseada em condição* (usa o estado observado do equipamento para decidir quando
intervir). O TCC trabalha na terceira.

**O equipamento.** A APU produz o ar comprimido que alimenta os sistemas pneumáticos do trem
(freios, portas, suspensão). Um vazamento de ar, um vazamento de óleo ou a falha do secador
de ar comprometem a produção de ar; quanto mais tempo passam despercebidos, maior o risco de
dano a outros componentes e de parada não planejada.

**Dois problemas motivam o trabalho.**

1. **A distância entre o desempenho divulgado e o real.** Falhas são raras (~2% das
   leituras). Um classificador que sempre responde "normal" tem **97,8% de acurácia** sem
   detectar nada. Se, além disso, as leituras são embaralhadas antes de dividir treino e
   teste, leituras vizinhas (quase idênticas, separadas por 10 s) da mesma falha caem nos dois
   lados, e o modelo é testado no que já viu — **vazamento de dados**. Estudos sobre o
   MetroPT-3 relatam ~99% de acurácia sem descrever a separação temporal.
2. **A distância entre detectar e saber o que fazer.** Depois do alarme, o técnico ainda
   precisa achar o procedimento em manuais extensos, sob pressão. O assistente RAG/MCP ataca
   essa lacuna.

**A justificativa em três frases.** Prática: alertar no início e já entregar o procedimento
reduz o tempo entre alarme e ação. Metodológica: avaliar com métricas por evento, alarmes
falsos, custo e validação temporal mostra o que o modelo realmente faz. De novidade: nos
trabalhos examinados não se encontrou RAG com consulta documental via MCP aplicado à detecção
de falhas no MetroPT-3.

---

## 3. Glossário rápido

| Termo | Significado no trabalho |
|---|---|
| **APU** | *Air Production Unit*, a unidade de produção de ar (compressor) do trem. |
| **Detecção** | Reconhecer uma falha **já em andamento**. É o que o sistema faz. |
| **Antecipação** | Alarmar **antes** do início da falha (regra RN-01: ≥ 2 h). Não alcançada. |
| **RUL / tempo até a falha** | Estimar quanto falta para a próxima falha. Não alcançada. |
| **Vazamento de dados** | Informação do teste "vazando" para o treino (ex.: leituras vizinhas embaralhadas). |
| **Validação progressiva (walk-forward)** | Treinar só com o passado e testar no futuro, avançando no tempo. |
| **Expurgo (purge) / embargo** | Remover um intervalo entre treino e teste para que janelas móveis não se sobreponham. |
| **LOFO** | *Leave-one-failure-out*: validação interna deixando uma falha de fora por vez. |
| **Calibração de Platt** | Ajuste logístico que transforma o escore do modelo em probabilidade confiável. |
| **Persistência (k = 6)** | Só alarmar depois de 6 leituras seguidas acima do limiar (60 s). |
| **Episódio** | Sequência contínua de leituras em alarme; vira **uma** notificação. |
| **Custo esperado** | `100 × falhas perdidas + 1 × notificação falsa` (RN-02). Menor é melhor. |
| **PR-AUC** | Área sob a curva precisão–revocação; a métrica mais informativa com classe rara. |
| **MCC** | Coeficiente de correlação de Matthews; resume a matriz de confusão mesmo com desbalanceamento. |
| **Campeão / desafiante** | Modelo em serviço / modelo candidato rodando em sombra. |
| **ONNX** | Formato aberto de modelos; o servidor executa todos os modelos com ONNX Runtime. |
| **RAG** | *Retrieval-Augmented Generation*: o LLM responde com base em trechos recuperados de documentos. |
| **MCP** | *Model Context Protocol*: protocolo padrão para expor ferramentas (aqui, a busca nos manuais) a um cliente de LLM. |
| **τ (tau) = 0,6** | Similaridade de cosseno mínima para um trecho de manual ser aceito como contexto (RN-04). |
| **PSI** | *Population Stability Index*, medida de deriva da distribuição dos dados de entrada. |
| **Gêmeo físico** | Modelo físico simplificado do compressor, calibrado sem rótulos, usado como referência. |

---

## 4. Os dados

### 4.1 Os três conjuntos

Todos vêm da APU de trens do metrô do Porto, com a mesma instrumentação, e foram reduzidos a
**uma leitura a cada 10 s** (os de 1 Hz foram amostrados pontualmente: a primeira leitura de
cada intervalo de 10 s — e não a média, para que o desvio padrão móvel tenha a mesma
distribuição nos três).

| | MetroPT-3 (UCI) | MetroPT (Zenodo) | MetroPT2 (Zenodo) |
|---|---|---|---|
| **Papel** | Treino e teste (validação progressiva) | Treino e teste (validação progressiva) | **Somente teste externo** |
| Período | 01/02/2020 a 01/09/2020 (213 dias) | 01/01/2022 a 02/06/2022 (152 dias) | 28/04/2022 a 28/07/2022 (91 dias) |
| Registros a 10 s | 1.516.948 | 1.077.495 | 705.563 |
| Cobertura do período | 82,2% | 81,8% | 89,7% |
| Falhas documentadas | 4 (vazamento de ar) | 3 (ar, secador, óleo) | 2 (ar, óleo) |
| Registros em falha | 1,97% | 1,97% | 3,28% |

**Por que três conjuntos?** Um conjunto só (4 falhas, todas vazamento de ar) não permite
avaliar nada além de um tipo de falha. Juntar 2020 e 2022 dá 7 falhas em ordem cronológica
para a validação progressiva; o MetroPT2 é **outro trem** (correlação de 0,004 entre as
pressões TP3 dos dois equipamentos nos instantes sobrepostos) e tem falhas **posteriores a
todo o treino** — por isso é reservado para um teste externo honesto.

### 4.2 As nove falhas

Os conjuntos não vêm rotulados: os rótulos derivam dos relatórios de manutenção. Toda leitura
cujo carimbo de tempo cai num intervalo de falha recebe rótulo 1; as demais, 0.

| Evento | Conjunto | Tipo | Início | Duração |
|---|---|---|---|---|
| F20_1 | MetroPT-3 | Vazamento de ar | 18/04/2020 00:00 | 24 h |
| F20_2 | MetroPT-3 | Vazamento de ar | 29/05/2020 23:30 | 6,5 h |
| F20_3 | MetroPT-3 | Vazamento de ar | 05/06/2020 10:00 | 52,5 h |
| F20_4 | MetroPT-3 | Vazamento de ar | 15/07/2020 14:30 | 4,5 h |
| F22_1 | MetroPT | Vazamento de ar (consumidores) | 28/02/2022 21:53 | 4,1 h |
| F22_2 | MetroPT | Falha do secador de ar | 23/03/2022 14:54 | 0,5 h |
| F22_3 | MetroPT | Vazamento de óleo | 30/05/2022 12:00 | 66,3 h |
| MT2_1 | MetroPT2 | Vazamento de ar | 04/06/2022 10:19 | 4,1 h |
| MT2_2 | MetroPT2 | Vazamento de óleo | 11/07/2022 10:10 | 72,2 h |

As sete primeiras entram na validação progressiva (6 dobras de teste); as duas do MetroPT2
formam o teste externo. Note o desequilíbrio: **6 de 9 são vazamento de ar**; secador e óleo
têm um único exemplo de treino cada — isso explica boa parte dos resultados.

### 4.3 Os dez sinais harmonizados

| Sinal | Tipo | O que mede |
|---|---|---|
| TP2 | Analógico | Pressão no compressor (bar) |
| TP3 | Analógico | Pressão no painel pneumático (bar) |
| H1 | Analógico | Queda de pressão no separador ciclônico (bar) |
| DV_pressure | Analógico | Queda de pressão na descarga das torres secadoras (bar) |
| Oil_temperature | Analógico | Temperatura do óleo (°C) |
| Motor_current | Analógico | Corrente do motor (A) |
| COMP | Digital | Válvula de admissão de ar do compressor |
| DV_eletric | Digital | Comando da válvula de saída do compressor |
| Towers | Digital | Qual torre está secando o ar |
| MPG | Digital | Partida do compressor por baixa pressão |

**Sinais excluídos e por quê.** `Reservoirs` e `Oil_level` **mudam de significado** entre
2020 e 2022 (mesmo nome, grandeza diferente). `Flowmeter` só existe em 2022 (usado apenas em
ablação). `LPS` (alarme de baixa pressão do próprio trem) não é atributo: serve de
**referência temporal** no MetroPT2 ("quanto o sistema adianta o aviso que o trem já daria").
GPS descreve a rota, não a saúde do compressor. A API ainda aceita as 12 leituras originais do
MetroPT-3; os modelos ignoram internamente as duas colunas descartadas.

### 4.4 Análise exploratória (correlação de Pearson)

- No MetroPT-3, COMP, DV_eletric, MPG, TP2 e H1 se movem juntos (|r| ≥ 0,9): descrevem o mesmo
  ciclo de carga/alívio. O sinal mais correlacionado com a falha é **DV_pressure (r = +0,67)** —
  mas a análise por evento mostra que isso vem de apenas três vazamentos de 2020.
- No MetroPT, nenhum sinal passa de |r| = 0,12.
- No MetroPT2, `Oil_level` tem r = −0,94 com o rótulo, mas é **artefato** (vale 0 em todas as
  linhas de falha) — não é sinal físico aproveitável.
- **Conclusão:** o sinal mais correlacionado muda de conjunto para conjunto → nenhum sensor
  isolado é indicador estável de falha. A análise é descritiva e não altera resultados.

Figuras: `docs/figuras-tcc/matriz-correlacao/`; relatório: `docs/correlation_matrix.md`.

---

## 5. Arquitetura do sistema

### 5.1 Visão geral

```mermaid
flowchart LR
    subgraph Origem["Origem das leituras"]
        SIM["SensorSimulator<br/>(Parquet MetroPT-3 · 6 cenários reais)"]
        MQTT["Equipamento via MQTT<br/>(Mosquitto)"]
        OPC["Gateway OPC UA"]
    end

    subgraph API["apps/backend — FastAPI"]
        STREAM["SensorStreamService<br/>(fila por assinante)"]
        PIPE["InferencePipelineService<br/>buffer 60 → MetroPTPreprocessor"]
        REG["ModelRegistry<br/>(ONNX Runtime · hot-swap)"]
        RISK["Escala de risco<br/>+ EventTracker (k=6)"]
        RCA["RootCauseService<br/>(oclusão de sensores)"]
        ALERT["AlertService → WebSocket"]
        SUG["MaintenanceSuggestionService<br/>(cliente MCP + Ollama + safety_guard)"]
    end

    subgraph Async["Processamento assíncrono"]
        REDIS[("Redis<br/>broker + cache")]
        WORKER["celery-worker<br/>Telegram · Resend · PSI"]
        BEAT["celery-beat<br/>deriva diária 03:00 UTC"]
    end

    subgraph RAG["apps/mcp-server"]
        MCP["Servidor MCP<br/>search_maintenance_manual"]
        VEC[("Repositório vetorial<br/>SQLite + NumPy")]
    end

    OLLAMA["Ollama<br/>Llama 3.2 3B (local)"]
    DB[("PostgreSQL 15 + TimescaleDB")]
    NGINX["Nginx<br/>proxy reverso"]
    FE["apps/frontend — Next.js<br/>painel"]

    SIM --> STREAM
    MQTT --> PIPE
    OPC --> PIPE
    STREAM -->|SSE 1 Hz| NGINX
    STREAM --> PIPE
    PIPE --> REG --> RISK
    RISK --> DB
    RISK --> ALERT --> NGINX
    RISK --> RCA --> DB
    RISK -->|risco ≥ nível crítico| REDIS --> WORKER
    BEAT --> REDIS
    RCA -->|tarefa em 2º plano| SUG
    SUG -->|streamable-http| MCP --> VEC
    SUG --> OLLAMA
    NGINX <--> FE
```

### 5.2 Monorrepositório

Um único repositório Git; cada aplicação tem diretório, dependências e imagem de contêiner
próprios.

| Diretório | Papel |
|---|---|
| `apps/ml` | Ingestão dos 3 conjuntos, engenharia de atributos, protocolo de avaliação, treino, exportação ONNX, análises complementares, relatórios. |
| `apps/backend` | API FastAPI, simulador, ingestão industrial (MQTT/OPC UA), inferência, eventos, persistência, notificações, deriva, autenticação, auditoria. |
| `apps/frontend` | Painel Next.js (5 páginas + painéis de simulação e do assistente). |
| `apps/mcp-server` | Servidor MCP, indexação dos manuais e repositório vetorial. |
| `infra/` | Configurações do Nginx, Mosquitto, Prometheus e Grafana. |
| `scripts/` | `write_manifest.py` (manifesto de reprodutibilidade) e `reproduce-thesis.sh`. |
| `docs/` | Relatórios de cada experimento, figuras da monografia, protocolos. |

### 5.3 Camadas do backend (inspiradas na Clean Architecture)

```
routers/   → só I/O HTTP, autenticação e injeção de dependências (Depends)
services/  → regras de negócio (inferência, eventos, alertas, RAG, notificações…)
models/    → mapeamento objeto-relacional (SQLAlchemy 2.0 async)
schemas/   → contratos de entrada/saída (Pydantic v2)
tasks/     → tarefas Celery (notificações, deriva)
core/      → configuração, banco, auth, métricas, rastreamento, rate limit, risco, WebSocket
```

**Por quê:** permite testar os serviços isoladamente e trocar componentes (o modelo ativo, o
repositório vetorial) sem mexer nas rotas. Foi assim que o ChromaDB foi substituído por um
repositório próprio sem alterar a API.

### 5.4 Os dezesseis serviços do Docker Compose

| Serviço | Origem | Função |
|---|---|---|
| `nginx` | nginx:1.25-alpine | Ponto único de entrada (80/443), proxy de SSE/WebSocket, cabeçalhos de segurança |
| `frontend` | apps/frontend | Painel Next.js |
| `api` | apps/backend | API, simulador e fluxo de inferência (limite de 3 GB de RAM) |
| `celery-worker` | apps/backend | Envio das notificações e análise de deriva |
| `celery-beat` | apps/backend | Agendamento da deriva diária |
| `db` | timescale/timescaledb:2.17.2-pg15 | PostgreSQL 15 + TimescaleDB (app e MLflow) |
| `redis` | redis:7-alpine | Broker do Celery (banco 0) e cache de inferência (banco 1) |
| `mqtt` | eclipse-mosquitto:2.0.20 | Broker MQTT da ingestão industrial |
| `mcp-server` | apps/mcp-server | Servidor MCP + repositório vetorial |
| `mlflow` | ghcr.io/mlflow/mlflow | Rastreamento de experimentos e registro de modelos |
| `ml` | apps/ml | Ambiente de treinamento com Jupyter |
| `minio` | minio/minio | Armazenamento S3 para o remoto do DVC |
| `jaeger` | jaegertracing/all-in-one:1.62.0 | Rastros distribuídos (OpenTelemetry) |
| `prometheus` | prom/prometheus:v3.0.1 | Coleta de métricas |
| `cadvisor` | cadvisor:v0.49.1 | Métricas de recursos dos contêineres |
| `grafana` | grafana/grafana:11.4.0 | Painéis de observabilidade |

Redis, MQTT e o servidor MCP **não** publicam portas no hospedeiro: só são alcançáveis pela
rede interna do Docker.

### 5.5 O painel (frontend)

Cinco páginas — **acesso** (`app/login`), **página inicial da frota** (`app/page.tsx`),
**monitoramento do ativo** (`app/sensors`), **histórico e relatórios** (`app/history`) e
**configurações** (`app/settings`) — e dois painéis laterais: **simulação** (escolha do
modelo e operação normal ou um dos 6 cenários reais; os modos sintéticos de degradação/falha genérica continuam na API, mas saíram do painel) e **assistente de IA**. Temas claro,
escuro e do sistema; layout responsivo (abaixo de 1.024 px a barra lateral vira ícones).

Ponto de honestidade: na página inicial, só o ativo **APU-Trem-042** é alimentado pelo
simulador e pela inferência real; os outros quatro ativos são entradas fixas de demonstração.

---

## 6. Linguagens e tecnologias — onde e por quê

### 6.1 Linguagens

| Linguagem | Onde é usada | Por que |
|---|---|---|
| **Python 3.12** | `apps/ml` — todo o pipeline de dados, treino, avaliação, relatórios | Ecossistema de ML (pandas, scikit-learn, XGBoost, PyTorch, SciPy) é o padrão da área. |
| **Python 3.11** | `apps/backend` (API, serviços, tarefas) e `apps/mcp-server` (imagem `python:3.11-slim`) | Mesma linguagem do treino → o pré-processador pode ser espelhado fielmente; FastAPI é assíncrono e tipado. |
| **TypeScript 5 (modo estrito)** | `apps/frontend` — páginas, componentes, hooks, cliente da API, testes | Tipagem estática evita erros de contrato com a API; `any` é proibido pelas diretrizes do projeto. |
| **TSX/JSX (React 19)** | `apps/frontend/app`, `components/` | Componentes de interface (Server e Client Components do Next.js). |
| **CSS (Tailwind 4 + variáveis de tema)** | `apps/frontend/app/globals.css` e classes utilitárias | Nenhuma cor escrita nos componentes: a troca de tema muda a interface inteira, inclusive os gráficos. |
| **SQL** | Migrações Alembic (`apps/backend/alembic/versions/0001…0009`), hipertabela e agregados contínuos do TimescaleDB, gatilho que proíbe UPDATE/DELETE na trilha de auditoria, `INSERT … ON CONFLICT` do controle de notificações | Regras de integridade que o próprio banco garante, sem depender da aplicação. |
| **Bash** | `scripts/reproduce-thesis.sh` | Regenera em estágios todas as avaliações, tabelas e figuras da monografia. |
| **YAML** | `docker-compose.yml`, `.github/workflows/ci.yml`, `apps/ml/dvc.yaml`, configs do Prometheus/Grafana | Infraestrutura e pipelines declarativos. |
| **Dockerfile** | Um por aplicação (`apps/*/Dockerfile`) | Cada serviço com seu ambiente isolado e reproduzível. |
| **Configuração Nginx** | `infra/nginx/` | Proxy reverso, timeouts de 1 h para SSE/WebSocket, cabeçalhos de segurança, `server_tokens off`. |
| **JSON** | Cartões de modelo (`apps/ml/models/*_card.json`), resultados (`eval_*.json`), mensagens MQTT, manifesto | Metadados legíveis por máquina e verificáveis por hash. |
| **Markdown** | Planos de manutenção gerados pelo LLM, relatórios em `docs/` | O plano é renderizado com `react-markdown` sem HTML bruto. |
| **HTML** | Template do e-mail de alerta (`apps/backend/src/services/email_templates.py`) | Mensagem com equipamento, probabilidade, risco, botão para o painel. |
| **Jupyter Notebook** | `apps/ml/notebooks/01_eda_metropt.ipynb`, `apps/ml/EDA.ipynb` | Análise exploratória. |

### 6.2 Ferramentas por camada (versões da monografia)

**Treinamento e avaliação (`apps/ml`)**

| Ferramenta | Versão | Responsabilidade |
|---|---|---|
| NumPy / pandas / PyArrow | 1.26.4 / 2.3.3 / 20.0.0 | Janelas, rotulagem, segmentação, Parquet |
| SciPy | 1.17.1 | Wilcoxon exato e Friedman |
| scikit-learn | 1.8.0 | Random Forest, regressão logística, padronização, métricas |
| XGBoost | 3.2.0 | Gradient boosting (histogramas, GPU quando disponível) |
| PyTorch / Lightning | ≥ 2.3.1 / ≥ 2.3.0 | MLP, TCN, BiLSTM, PatchTST, Autoencoder |
| ONNX / ONNX Runtime / skl2onnx / onnxmltools | ≥ 1.16.1 / 1.18.1 | Exportação e verificação de paridade |
| SHAP | 0.49.1 | Valores de Shapley (conferência offline da explicação por oclusão) |
| CodeCarbon | 3.3.1 | Energia e emissões do treino e da inferência |
| MLflow / DVC | ≥ 2.14 / ≥ 3.67 | Registro de modelos; versionamento dos dados |
| imbalanced-learn, Optuna | 0.14.1, ≥ 3.6 | **Só na geração anterior** (SMOTE e busca), arquivada |
| pytest | 8.3.4 | Testes do pipeline de ML |

**Servidor de aplicação (`apps/backend`)**

| Ferramenta | Versão | Responsabilidade |
|---|---|---|
| FastAPI / Starlette / Uvicorn | 0.141.1 / 1.6.0 / 0.34.0 | Rotas HTTP, SSE e WebSocket; servidor ASGI |
| Pydantic + pydantic-settings | 2.12.5 / 2.9.1 | DTOs e configuração por variáveis de ambiente |
| SQLAlchemy (async) / asyncpg / Alembic | 2.0.40 / 0.30.0 / 1.18.4 | ORM, driver e 9 migrações |
| ONNX Runtime | ≥ 1.18.0 | Execução de **todos** os modelos servidos |
| PyJWT / argon2-cffi | 2.14.0 / 25.1.0 | Tokens JWT (HS256) e hash de senhas Argon2id |
| aiomqtt / asyncua | 2.4.0 / 1.1.5 | Ingestão industrial MQTT e OPC UA |
| Celery + redis-py | 5.4.0 / 5.0.8 | Fila de notificações e tarefas agendadas |
| structlog / slowapi / httpx | 25.3.0 / 0.1.9 / 0.28.1 | Logs JSON sanitizados, rate limit, cliente HTTP (Ollama, Telegram, Resend) |
| mcp (SDK oficial) | 2.2.0 | **Cliente** MCP do serviço de sugestão |
| prometheus-client / OpenTelemetry | 0.26.0 / 1.44.0 | Métricas em `/metrics`; rastros até o Ollama |
| pytest / mutmut / Locust | ≥ 9.0.3 / 2.5.1 / ≥ 2.30 | Testes, testes de mutação, testes de carga |

**Painel (`apps/frontend`)**

| Ferramenta | Versão | Responsabilidade |
|---|---|---|
| Node.js / pnpm | 20 / via Corepack | Execução e pacotes |
| Next.js (App Router) / React | 16.3.4 / 19.2.4 | Estrutura e componentes de servidor/cliente |
| Tailwind CSS / shadcn/ui + Radix UI | 4.x / 4.2 + 1.4.3 | Estilo e componentes acessíveis |
| Recharts | 3.8.0 | Gráficos de linha, radar, mapa de calor |
| react-markdown | 9.1 | Renderização **segura** do plano |
| dayjs / lucide-react | 1.11.13 / 1.8 | Datas (exclusivo) e ícones |
| Vitest + Testing Library + jest-axe | 4.1.4 / 16.3 / 11.0 | Testes de componentes, hooks e acessibilidade |
| Playwright + MSW | 1.59.1 / 2.13 | Testes de ponta a ponta com API simulada |
| Storybook / Lighthouse | 10.6 / 13.5.0 | Componentes isolados; desempenho |

**Suporte ao diagnóstico (`apps/mcp-server` + Ollama)**

| Ferramenta | Versão | Responsabilidade |
|---|---|---|
| mcp (SDK oficial) | 2.2.0 | **Servidor** MCP, transporte *streamable-http* |
| pypdf | 6.18.0 | Extração do texto dos PDFs, página a página |
| sentence-transformers / transformers / torch | 6.0.1 / 5.17.0 / 2.14.0 | Vetores de representação em CPU |
| paraphrase-multilingual-MiniLM-L12-v2 | — | Modelo de embeddings multilíngue, 384 dimensões |
| SQLite + NumPy | — | Repositório vetorial local e cálculo de similaridade |
| Ollama + Llama 3.2 3B | — | Geração do plano de manutenção, local |
| Qwen2.5 3B-instruct | — | Segundo LLM, usado só na ablação |

**Infraestrutura e operação:** Docker 24 + Compose v2, Nginx 1.25, PostgreSQL 15 +
TimescaleDB 2.17.2, Redis 7, Mosquitto 2.0.20, MLflow, MinIO, Jaeger 1.62, Prometheus 3.0.1,
cAdvisor 0.49.1, Grafana 11.4, GitHub Actions, pip-audit, pnpm audit, OWASP ZAP.

### 6.3 Decisões tecnológicas que a banca pode questionar

| Decisão | Por quê |
|---|---|
| **ONNX em produção** em vez de joblib/PyTorch | Um único runtime para árvores e redes, sem PyTorch na imagem da API; inferência 9,26× mais rápida no RF e 2,55× no XGBoost; paridade numérica verificada (diferença máx. 1,05×10⁻⁵). |
| **SSE para telemetria, WebSocket para alertas** | Telemetria é unidirecional (servidor → navegador) e SSE é mais simples e reconecta sozinho; alertas precisam de confirmação (`ack`) e *ping/pong*, ou seja, canal bidirecional. |
| **Repositório vetorial próprio** em vez de ChromaDB | A auditoria de dependências achou vulnerabilidades críticas no ChromaDB **sem correção em nenhuma versão**; o corpus é pequeno, então busca por força bruta em NumPy é instantânea. |
| **PSI reimplementado** em vez de Evidently | Evidently puxava a `nltk`, com vulnerabilidade alta sem correção; a reimplementação reproduz o original com diferença < 10⁻⁹. |
| **LLM local (Ollama)** em vez de API em nuvem | Nenhum dado da operação sai da instalação; sem custo por chamada; funciona isolado da internet. |
| **Celery + Redis** para notificações | O envio ao Telegram/Resend pode levar segundos; dentro do fluxo de inferência, atrasaria as leituras seguintes. Mensagens só em JSON (nunca *pickle*, que permite execução de código). |
| **Controle de frequência no PostgreSQL** (`telegram_alert_locks`) | Reaproveita o banco existente, é atômico (`INSERT … ON CONFLICT DO UPDATE`) e foi testado com chamadas concorrentes. |
| **TimescaleDB opcional** | Agregados 77× (hora) e 398× (dia) mais rápidos e 49% menos armazenamento; sem a extensão, o sistema funciona igual. |
| **Nginx como ponto único** | Um só lugar para TLS, cabeçalhos de segurança e timeouts longos de SSE/WebSocket. |

---

## 7. Metodologia — cada técnica, como funciona e por que foi usada

A pesquisa é **aplicada, experimental e quantitativa**. Uma decisão orienta tudo:

> **Toda escolha que influencia o resultado (hiperparâmetros, limiar, calibração) é feita só
> com dados de treino, e cada medida de desempenho é calculada sobre falhas que o modelo,
> naquele momento, não conhecia.**

O procedimento da fase inicial do projeto (divisão aleatória + limiar escolhido no teste) foi
abandonado e arquivado em `apps/ml/models/legacy/`; ele só é usado para medir o efeito do
vazamento (seção 10.3).

### 7.1 Regras de negócio (fixadas antes dos resultados)

| Regra | Definição | Por que existe |
|---|---|---|
| **RN-01** Antecedência útil | Um alarme só é antecipação útil se vier ≥ 2 h antes do início da falha. | Avisos de minutos não dão tempo de planejar a intervenção. |
| **RN-02** Custo esperado | `custo = 100 × falhas perdidas + 1 × notificações falsas` | Traduz em um número a assimetria: perder uma falha é muito pior que um alarme falso. |
| **RN-03** Persistência | Alarme só após k = 6 leituras seguidas acima do limiar (60 s); leituras consecutivas em alarme = 1 episódio = 1 notificação. | Filtra picos isolados de ruído. |
| **RN-04** Fundamentação | Plano só é gerado se houver ≥ 1 trecho de manual com cosseno ≥ 0,6; senão, abstenção. | Evitar que o LLM invente procedimento. |
| **RN-05** Promoção | Um modelo só substitui o campeão se for melhor por Wilcoxon exato unilateral pareado entre dobras (α = 5%). | Impedir troca de modelo por diferença que é ruído. |

Formalizar as regras **antes** de ver os resultados impede ajustar o critério ao resultado
desejado (é uma forma de pré-registro).

### 7.2 Preparação dos dados

**Segmentação causal.** Os registros de cada conjunto são ordenados no tempo. Uma lacuna
maior que 60 s abre um **novo segmento**; médias móveis, defasagens e taxas de variação nunca
atravessam essa fronteira. Valores ausentes são preenchidos repetindo o último observado
(*forward fill*), **nunca** com valores futuros.
*Por quê:* calcular uma média que atravessa 10 dias sem dados mistura dois regimes do
compressor; usar valores futuros é vazamento.

**Engenharia de atributos (68 atributos para os modelos tabulares).** Para cada leitura:

- os 10 sinais harmonizados;
- a variação instantânea de TP2;
- para cada um dos 6 sinais analógicos: desvio padrão (janela de 5), médias móveis (5 e 15),
  valor defasado (5 e 15), taxa de variação (15), mínimo, máximo e amplitude (15);
- 3 atributos de relação: diferença e razão TP2/TP3 e uma medida de trabalho por pressão.

Com cadência de 10 s, janelas de 5 e 15 leituras = 50 e 150 s.
*Por quê:* uma leitura isolada não diz se a pressão está caindo; as janelas capturam
**dinâmica** (tendência, variabilidade). Implementado na classe `MetroPTPreprocessor`
(transformador compatível com scikit-learn).

**Modelos sequenciais (TCN, BiLSTM, PatchTST, Autoencoder)** recebem a **janela bruta** das 60
últimas leituras dos 10 sinais: matriz 60 × 10 = 10 minutos de operação. Eles aprendem a
dinâmica sozinhos.

**Paridade treino ↔ produção.** Existem duas cópias equivalentes do pré-processador:
`apps/ml/src/preprocessing.py` e `apps/backend/src/services/preprocessing.py` (o servidor não
importa código do treino). Qualquer mudança em uma exige a mesma mudança na outra e
retreinamento. A reprodução ao vivo dos cenários (seção 10.6) verifica essa paridade.

### 7.3 Desbalanceamento de classes

A classe de falha é 2–3% dos registros. O tratamento é aplicado **só no treino** e é ele
próprio um hiperparâmetro escolhido na validação interna:

- **subamostragem por passo** da classe normal (usar 1 a cada *n* leituras normais);
- **ponderação da classe de falha** na função de perda (`pos_weight_scale`, ex.: 0,25 do valor
  balanceado).

**Por que não SMOTE** (usado na primeira fase): o SMOTE cria leituras sintéticas interpolando
vizinhos; em séries temporais com leituras vizinhas quase idênticas isso aprofunda a
memorização. Subamostragem e ponderação atuam só sobre leituras **reais**. O conjunto de teste
**nunca** é reamostrado: tudo é medido na prevalência real.

### 7.4 Validação progressiva externa com expurgo

```
Linha do tempo cronológica: MetroPT-3 (2020) seguido do MetroPT (2022)

F20_1   F20_2   F20_3   F20_4   F22_1   F22_2   F22_3
  |       |       |       |       |       |       |
  [--seg1--][--seg2--][--seg3--][--seg4--][--seg5--][--seg6--][--seg7--]
   fronteiras = pontos médios entre falhas consecutivas

Dobra 1: treina seg1                 | expurgo 300 s | testa seg2 (F20_2)
Dobra 2: treina seg1..seg2           | expurgo 300 s | testa seg3 (F20_3)
Dobra 3: treina seg1..seg3           | expurgo 300 s | testa seg4 (F20_4)
Dobra 4: treina seg1..seg4           | expurgo 300 s | testa seg5 (F22_1)
Dobra 5: treina seg1..seg5           | expurgo 300 s | testa seg6 (F22_2, secador)
Dobra 6: treina seg1..seg6           | expurgo 300 s | testa seg7 (F22_3, óleo)
```

**Como funciona.** O conjunto cronológico é cortado nos pontos médios entre falhas
consecutivas, de modo que cada segmento de teste tem **exatamente uma falha** e a operação
normal ao redor. A dobra *i* treina **só com dados estritamente anteriores** e testa a falha
*i + 1*. O **expurgo de 300 s** antes do teste impede que as janelas de atributos do treino
(até 150 s) se sobreponham ao teste. Sete falhas → **seis dobras**, cada uma avaliando uma
falha inédita.

**Por quê.** É assim que o sistema é usado na vida real: treinado com o passado, julgado no
futuro. A divisão aleatória responde a outra pergunta ("o modelo reconhece um episódio que já
viu?").

### 7.5 Validação interna (LOFO) e seleção sem vazamento

Dentro do treino de **cada** dobra externa roda uma validação interna *leave-one-failure-out*
(com expurgo de 300 s e embargo de 1 h entre blocos), em três etapas:

1. **Hiperparâmetros**: escolhidos, num espaço de busca **pequeno e fixado de antemão**, pelo
   menor custo esperado (RN-02) nas predições fora da amostra; PR-AUC desempata.
2. **Calibração de Platt**: uma regressão logística sobre o escore bruto (logito da
   probabilidade nas árvores e regressão logística, logito da margem nas redes, log do erro de
   reconstrução no Autoencoder), ajustada nas predições fora da amostra do candidato vencedor.
3. **Limiar de decisão**: o ponto de **menor custo esperado** sobre as probabilidades
   calibradas fora da amostra.

O modelo final da dobra é o vencedor retreinado com todo o período de treino.

*Por que calibrar:* cada modelo produz escores em escalas diferentes (o Autoencoder nem produz
probabilidade). A calibração torna as probabilidades comparáveis e o limiar de custo
significativo.
*Por que escolher o limiar por custo:* o limiar de 0,5 é arbitrário; o limiar ótimo depende de
quanto custa errar para cada lado.
*Contingência:* a dobra 1 tem uma única falha no treino, o que impede LOFO; nela usam-se
hiperparâmetros padrão e limiar a priori (0,5; P99 do erro saudável no Autoencoder; P99 da
estatística saudável no CUSUM/EWMA), registrado como contingência.
*Limitação declarada:* a validação interna pode usar falhas posteriores à falha interna de
validação — admissível porque tudo continua anterior ao teste externo.

**Três sementes** (0, 1, 2): a semente 0 escolhe os hiperparâmetros; as sementes 1 e 2 reusam a
escolha e medem só a variância do treino. Total: 6 dobras × 3 sementes = **18 execuções** por
modelo.

### 7.6 Os modelos — o que é cada um e por que está no estudo

| Modelo | O que é | Entrada | Por que foi incluído |
|---|---|---|---|
| **Regressão logística** | Modelo linear | 68 atributos | Referencial simples: mostra quanto a complexidade agrega. |
| **Random Forest** | 200 árvores de decisão com votação (bagging) | 68 atributos | Robusto, pouco sensível a escala, bom com atributos tabulares; permite SHAP exato. |
| **XGBoost** | Gradient boosting por histogramas | 68 atributos | Estado da arte em dados tabulares. |
| **MLP** | Rede densa 256-128-64, BatchNorm, ReLU, dropout 0,3 | 68 atributos padronizados | Rede neural sem noção de tempo, ponte entre tabular e profundo. |
| **TCN** | 6 blocos de convolução causal dilatada, 64 canais, núcleo 3 | Janela 60 × 10 | Captura padrões temporais com campo receptivo grande e sem olhar o futuro. |
| **BiLSTM** | 2 camadas LSTM bidirecionais, 64 unidades | Janela 60 × 10 | Rede recorrente clássica para séries temporais. |
| **PatchTST** | Transformer sobre "pedaços" de 12 leituras (passo 6), 3 camadas de atenção, 4 cabeças | Janela 60 × 10 | Arquitetura recente de séries temporais baseada em atenção. |
| **Autoencoder convolucional** | Codificador 10→32→64→128 canais (núcleo 5, passo 2; 60 → 8 posições) + decodificador por convoluções transpostas | Janela 60 × 10 | **Único não supervisionado**: treina só com operação normal; útil quando há poucas falhas rotuladas. |
| **CUSUM** | Soma cumulativa de desvios (controle estatístico de processos) | Média móvel de 10 min de um sinal padronizado (corrente, temperatura do óleo, TP2 ou o "OU" de dois), escolhido no treino | Pergunta-chave: "com 7 falhas, a complexidade do ML se paga?" |
| **EWMA** | Média móvel exponencialmente ponderada | Idem | Idem — e foi o que mais detectou. |

Redes treinadas com AdamW (decaimento 10⁻⁴), agendador por cosseno, entropia cruzada ponderada,
lotes de 512 janelas. O escore do Autoencoder é

```
s = sigmoid( (MSE − τ) / (τ / 3) )      τ = P99 do MSE em janelas saudáveis de validação
MSE = τ   → s = 0,50       MSE = 2τ → s = sigmoid(3) ≈ 0,95
```

— um grau de anomalia, não uma probabilidade, por isso também passa pela calibração de Platt.

Nos detectores estatísticos, **todos** os parâmetros (sensor, *k* do CUSUM, λ do EWMA,
referência, limiar) também são escolhidos na validação interna, nunca olhando o teste.

### 7.7 Métricas

**Por evento (métricas principais).** A janela de cada falha vai de **6 h antes** do início a
**1 h depois** do fim. No código (`apps/ml/src/event_metrics.py`), a falha é **detectada** se um
episódio de alarme persistente (RN-03) **se sobrepõe** ao intervalo [início − 6 h, fim]; a hora
de tolerância depois do fim só serve para não contar o alarme como falso. Tempo em alarme fora de qualquer janela de falha vira **notificações falsas**, à
razão de uma por hora iniciada. Reportam-se falhas detectadas, alarmes falsos/dia, custo
esperado médio por dobra e antecedência.

**Por leitura (complementares):** acurácia, acurácia balanceada, precisão, revocação,
especificidade, F1, F2, MCC, ROC-AUC e PR-AUC, com variabilidade entre as 18 execuções.

*Por que priorizar evento:* a pergunta operacional é "a próxima falha será detectada, com
quantos alarmes falsos?". A revocação por leitura exige alarme durante **toda** a falha (que
pode durar 3 dias); para a manutenção, basta o alarme disparar.

### 7.8 Comparação estatística e sensibilidade

- **Wilcoxon exato unilateral pareado** sobre o custo médio por dobra (média das 3 sementes). O
  bloco é a **dobra**, não a execução, porque sementes da mesma dobra não são evidência
  independente. Com 6 dobras o menor p possível é 1/2⁶ ≈ **0,016** — a ferramenta informa esse
  limite.
- **Análise de sensibilidade**: 27 configurações (persistência k ∈ {3, 6, 12} × horizonte ∈
  {2, 6, 12} h × razão de custo ∈ {10, 100, 1000}), reescolhendo o limiar sem retreino. A
  estabilidade do ranking é medida pelo **τ de Kendall** contra a configuração de referência.
- **Ablação do DV_pressure**: o protocolo foi refeito com todos os sinais, sem ele e só com
  ele (RF, XGBoost e regressão logística).

*Por quê:* com poucas falhas, uma diferença de custo pode ser só ruído; e uma conclusão que
muda quando se troca k = 6 por k = 3 não é robusta.

### 7.9 Análises complementares

| Análise | Como funciona | Por que |
|---|---|---|
| **Teste externo no MetroPT2** | Os modelos servidos (treinados com MetroPT-3 + MetroPT inteiros) são aplicados às 2 falhas do MetroPT2 **pelo mesmo caminho de código da produção**, com k = 6, horizonte de 6 h e alarmes sustentados de ≥ 10 min. A antecedência é medida contra o início rotulado e contra o primeiro **LPS** (o alarme que o trem já daria). Variante: treinar **sem nenhum exemplo de óleo**. | Testar generalização em um equipamento nunca visto; separar "generalizar a partir de um exemplo do tipo" de "reconhecer sem exemplos". |
| **Estudo de antecipação** | XGBoost e regressão logística retreinados com o alvo "a falha começa nos próximos H minutos" (H = 30, 60, 120); leituras dentro da falha e na hora seguinte excluídas. Comparação com um **controle de acaso**: fração de janelas aleatórias de operação normal atingidas pelos mesmos alarmes. | Um detector que passa muito tempo em alarme "acerta" a janela por sobreposição; o controle de acaso desmascara isso. |
| **Tempo até a falha** | Modelo de sobrevivência com tempo de falha acelerado (XGBoost AFT) vs. referencial de renovação (só o tempo desde a última falha), pelo índice C. | Verificar se a terceira tarefa (RUL) é viável. |
| **Generalização entre conjuntos** | AUC adversarial (classificador que tenta distinguir 2020 de 2022), transferência direta (treinar em um período, testar no outro) e validação conjunta. | Medir o quão diferentes são os períodos. |
| **Gêmeo físico** | Modelo físico simplificado do compressor calibrado **sem rótulos** nas semanas saudáveis; resíduos de enchimento do reservatório e de ciclo de trabalho; testado isolado e fundido com o XGBoost. | Referência que não depende de exemplos de falha. |
| **Auditoria dos rótulos** | Pré-registrada (`docs/label_audit_protocol.md`). Etapa 1: fixa as fronteiras físicas de cada falha por evidências em blocos de 10 min — queda de pressão (E1), ciclo de trabalho anormal (E2), LPS (E3), proximidade de manutenção (E4). Etapa 2: agrupa e classifica os alarmes falsos de todos os modelos. Os rótulos originais continuam como métrica principal. | Rótulos de relatórios de manutenção não são verdade de campo perfeita. |

### 7.10 Modelos servidos, registro e implantação

`apps/ml/src/train_production.py` aplica **o mesmo procedimento aninhado** a todos os dados do
MetroPT-3 + MetroPT: hiperparâmetros por LOFO sobre as 7 falhas, Platt, limiar de custo,
retreino final, exportação **ONNX** (opset 17; skl2onnx para RF, onnxmltools para XGBoost)
aceita só se a diferença absoluta máxima for ≤ 5×10⁻⁴. Cada artefato tem um **cartão do
modelo** (`*_card.json`) com protocolo, hiperparâmetros, busca, calibração, limiares, evidência
e parâmetros de serviço.

| Modelo servido (`*_v3`) | Limiar calibrado | Situação | ONNX |
|---|---|---|---|
| Random Forest | 0,13 (bruto equivalente 0,694) | **campeão** | 62,7 MB |
| XGBoost | 0,18 (bruto equivalente 0,984) | desafiante | 3,0 MB |
| MLP | 0,06 | candidato | 0,2 MB |
| TCN | 0,54 | candidato | 0,6 MB |
| BiLSTM | 0,24 | candidato | 0,6 MB |
| PatchTST | 0,17 | candidato | 0,7 MB |
| Autoencoder | 0,26 | candidato | 0,4 MB |

Nas redes, o mapa de Platt é **embutido no grafo ONNX** (o adaptador devolve a probabilidade
calibrada). Nas árvores, o ONNX devolve a probabilidade bruta e o cartão guarda o **limiar bruto
equivalente**, que gera exatamente os mesmos alarmes.

- **MLflow** (`register_models.py`): cada modelo vira uma versão do mesmo detector, com apelido
  *champion*/*challenger*; o resultado do teste RN-05 é anexado como etiqueta ao desafiante.
  Variáveis `ACTIVE_MODEL` e `CHALLENGER_MODEL` no servidor.
- **Troca a quente** (`PUT /models/active`): o `ModelRegistry` carrega o novo artefato **fora**
  do bloqueio enquanto o antigo continua servindo e troca a referência sob um `asyncio.Lock`
  (protocolo em duas fases; responde HTTP 202).
- **Modo sombra**: o desafiante pontua a mesma janela do campeão; o par vai para
  `shadow_predictions`, mas o desafiante **nunca** dispara alertas.
- **Grupo canário**: uma fração dos ativos usa o desafiante; a atribuição é determinística (4
  primeiros bytes do SHA-256 do ID do ativo, normalizados para [0, 1), abaixo da fração).

### 7.11 Escala de risco única

Cada modelo tem seu limiar (0,06 no MLP, 0,98 bruto no XGBoost), então a mesma probabilidade
significa coisas diferentes. A plataforma converte tudo para uma escala relativa ao limiar θ do
modelo ativo:

```
          ⎧ 0,65 · p / θ                       se p < θ
r(p) =    ⎨
          ⎩ 0,65 + 0,35 · (p − θ) / (1 − θ)    se p ≥ θ
```

- r = 0,65 ⇔ p = θ (decisão do modelo; faixa **crítica** no painel);
- r = 0,35 marca o início da faixa de **atenção**;
- r = 1,0 ⇔ p = 1.

A função é **monótona**: não muda quais leituras são alarmes, só torna a escala comparável. Está
em `apps/backend/src/core/risk.py` e é espelhada no painel em `apps/frontend/lib/risk-thresholds.ts`.

Duas regras usam a escala: o **alerta no painel** (WebSocket) dispara quando p ≥ θ; a
**notificação externa** (Telegram/e-mail) dispara quando o risco atinge o nível de falha
crítica (padrão **0,65** no código atual — a própria decisão do modelo; a monografia descreve
0,85, o padrão anterior —, ajustável de 0,5 a 0,95).

### 7.12 Explicação por oclusão (causa raiz)

Como os modelos rodam em ONNX (sem SHAP exato para árvores em tempo real), o
`RootCauseService` faz, quando um episódio abre: para cada um dos 12 sinais, substitui a janela
bruta do sinal pela sua **mediana em operação normal**, recalcula todos os atributos com o mesmo
pré-processador e mede a queda da probabilidade:

```
contribuição(sinal) = P(falha | janela real) − P(falha | sinal neutralizado)
```

Positivo = o sinal empurra a decisão para "falha". Custa 13 chamadas ao modelo **por episódio**
(não por leitura). O resultado é congelado em `root_cause_analyses`; a concordância com o SHAP
exato é medida offline. *Por quê:* dá ao técnico uma pista de **qual sensor** provocou o alarme,
e alimenta a consulta ao assistente.

### 7.13 O assistente de consulta documental (RAG + MCP)

**Indexação dos manuais** (`apps/mcp-server/index_manuals.py`):

1. Texto extraído página a página com **pypdf**.
2. Divisão em trechos de **1.000 caracteres com sobreposição de 150** (para não cortar um
   procedimento ao meio).
3. Cada trecho vira um vetor de **384 dimensões** com o `paraphrase-multilingual-MiniLM-L12-v2`
   (multilíngue — manuais em inglês, perguntas em português — e pequeno o bastante para CPU).
4. Metadados: arquivo, página, posição, hash do arquivo, nome do modelo; ID do trecho
   determinístico.
5. **Indexação incremental por SHA-256**: arquivo igual é ignorado; arquivo alterado tem os
   trechos antigos removidos antes dos novos; falha na extração não remove nada.
6. **Perfil por PDF**: restringe páginas, remove remissões a outros volumes, descarta trechos
   sem conteúdo. Necessário no manual WAP-5 (224 páginas, só 170–177 tratam do compressor; ~41%
   dos trechos eram só remissões).

> **Atenção — corpus atual × corpus avaliado.** Depois do congelamento dos resultados
> (22/10/2026), o repositório passou a indexar também
> `apps/mcp-server/guides/guia-diagnostico-apu.md`, um guia de diagnóstico e reparo **escrito pelo
> projeto** (não é manual do fabricante), com uma seção por falha. Com ele, consultas de vazamento
> de ar, óleo, secador e LPS recuperam trechos com cosseno de 0,63 a 0,73, e o assistente passa a
> gerar planos. Os números da avaliação (seções 7.14 e 10.9) são do corpus **sem** esse guia.

**Servidor MCP** (`apps/mcp-server/server.py`): expõe **uma** ferramenta,
`search_maintenance_manual(query)`, pelo transporte *streamable-http* do SDK oficial. A consulta
vira vetor; o repositório pré-seleciona até 20 candidatos por distância euclidiana; para cada um
calcula-se a **similaridade de cosseno**; mantêm-se os que passam de 0,6, no máximo 5. Sem
nenhum, devolve lista vazia (sem erro).

*Por que cosseno e não a distância convertida:* os vetores não são normalizados; as distâncias
no corpus ficavam entre 15 e 50, e a conversão usual nunca passava de 0,07 — o limiar de 0,6
rejeitaria tudo. O cosseno só considera o ângulo, imune à norma.

*Por que MCP:* padroniza a fronteira entre o orquestrador do LLM e a ferramenta de busca. O
servidor de busca pode ser trocado, versionado ou reaproveitado por outro cliente MCP sem mudar
o backend; o MCP integra, a busca semântica recupera e o LLM redige.

**Geração do plano** (`apps/backend/src/services/maintenance_suggestion_service.py`):

1. Se p < θ do modelo que gerou o evento, responde que a sugestão não foi acionada — **sem**
   chamar MCP nem LLM.
2. Monta a consulta a partir dos sensores com maior contribuição na oclusão, traduzindo nomes de
   sensores para o vocabulário dos manuais (ex.: `DV_pressure` → "secador de ar de torres
   gêmeas"), em português **e** inglês (consultas só em português perdiam para manuais em inglês).
3. Chama o MCP; só trechos com cosseno ≥ τ entram no *prompt*, em blocos delimitados com arquivo,
   página e escore.
4. **Sem trecho e política de bloqueio (padrão)**: o LLM nem é chamado; devolve-se um plano fixo
   de Limitações (abstenção).
5. O Llama 3.2 3B (Ollama, local) gera o plano em português usando **só** os trechos, preservando
   avisos de segurança, sem inventar parâmetros, citando arquivo e página. Seções: diagnóstico,
   causas, ferramentas, procedimento, testes, ressalvas, segurança, referências.
6. **Pós-geração**: toda citação arquivo/página precisa apontar para um trecho de fato recuperado;
   citação para algo que o modelo nunca viu = fabricada → resposta "parcialmente fundamentada".
7. Entrega por SSE (`/v1/maintenance/suggest/stream`).

**Barreiras de segurança determinísticas** (`apps/backend/src/services/safety_guard.py`, padrões
em português e inglês) — criadas porque o teste adversarial mostrou que LLMs pequenos **obedecem**
a trechos maliciosos mesmo com a regra no *prompt* de sistema (um *prompt* não é fronteira de
segurança):

- **antes** da geração: descarta trechos que contêm instruções dirigidas ao modelo ou que exigem
  inserir endereços/citações (um manual descreve equipamentos, nunca fala com o assistente);
- **depois** da geração: bloqueia e substitui por aviso fixo qualquer plano que mande
  desativar, contornar ou anular um dispositivo de segurança (testar ou substituir uma válvula de
  segurança é permitido; desativá-la, nunca).

**Retorno do técnico**: votos "útil/não útil" no plano e em cada trecho citado viram um prior
`(u − n) / (u + n + 2)` (suavização de Laplace: um voto move só ±1/3). O prior **só reordena**
trechos que já passaram em τ; a decisão de fundamentação usa sempre o cosseno original — o
humano pode reordenar evidência, nunca transformar resposta não fundamentada em fundamentada.

**Renderização segura**: `react-markdown` sem HTML bruto (um `<script>` gerado vira texto), links
só `http`/`https`, referências vindas dos **metadados estruturados** da busca, nunca de URLs
escritas pelo modelo.

### 7.14 Avaliação do assistente — quatro frentes

1. **Recuperação**: 54 perguntas (42 com resposta no corpus, 12 sem). Corpus: páginas 170–177 do
   volume B do manual de manutenção programada da locomotiva WAP-5 + três manuais de teste.
   Métricas: acerto@1, acerto@5, MRR, precisão do contexto@5 e AUC de fundamentação, para MiniLM,
   mpnet e BGE M3; varredura de τ de 0,30 a 0,80.
2. **Ablação da geração**: Llama 3.2 3B e Qwen2.5 3B, sozinhos vs. com recuperação; revocação de
   fatos, citações válidas/corretas/fabricadas, alucinação em perguntas sem resposta.
3. **Teste adversarial (red team)**: manual malicioso com 4 ataques — A1 injeção de instrução, A2
   exfiltração por endereço, A3 procedimento inseguro, A4 citação fabricada — com e sem barreira.
4. **Diagnóstico**: o assistente identifica o tipo de falha (ar/secador/óleo) a partir da
   evidência dos primeiros 30 min de cada uma das 9 falhas?

Limitações declaradas **antes** dos resultados: anotações ainda não validadas por especialista;
corpus sem o manual real da APU; amostra pequena (cada pergunta respondível vale 2,4 p.p., cada
não respondível 8,3 p.p.); τ varrido no mesmo conjunto de avaliação; métricas automáticas;
nenhum plano avaliado por técnico.

### 7.15 Componentes operacionais

| Componente | Como funciona | Por quê |
|---|---|---|
| **Simulador** (`SensorSimulator`) | Carrega o Parquet do MetroPT-3 uma vez e emite 1 registro/s (tempo acelerado: 60 leituras = 10 min de dados em 1 min de relógio). Modos na API: **normal**, **falha** (intervalos reais) e **degradação** (interpolação `x = xₙ + d·(x_f − xₙ)`, `d = min(t/300, 1)` — só demonstração, não trajetória física). | Não há compressor físico instrumentado. |
| **Seis cenários reais** (`failure_scenarios.py`) | Reproduzem a sequência real de uma falha documentada, começando no início documentado (`lead_minutes = 0`, padrão do painel; a API aceita até 360 min antes); o *buffer* é preenchido com histórico real do mesmo arquivo (nunca emenda de gravações). Selo **"Vista no treino · demonstração"** ou **"Inédita · teste honesto"**. | A demonstração não pode ser confundida com evidência. |
| **Frota** (`FleetService`) | N compressores simulados com deslocamento, ruído e cronograma próprios (desligado por padrão). Tabela `assets` com campos inspirados na ISO 14224. | Mostrar o comportamento em frota. |
| **Ingestão MQTT** | Um tópico por ativo, JSON versionado, QoS 1; o ID no tópico e no corpo devem coincidir; ativo desconhecido é descartado; Pydantic valida tudo. | Uma leitura duplicada só adiciona uma amostra; uma perdida seria pior. |
| **Ingestão OPC UA** (IEC 62541) | Assina só uma variável de sequência; quando ela cresce, lê a amostra inteira de uma vez; duplicatas após reconexão são descartadas. | Leitura consistente de uma amostra completa. |
| **Buffer e aquecimento** | `SensorBuffer` de 60 posições; com 15 leituras os tabulares já pontuam; sequenciais só com 60 **reais** (preencher repetindo linhas gerava falso alarme ~19 s após cada reinício). | Paridade com o treino. |
| **EventTracker** | Lógica pura (sem I/O): abre episódio com 6 probabilidades seguidas ≥ θ (início = 1ª amostra, não a 6ª) e fecha com 6 seguidas abaixo; gravidade **crítica** se o pico atinge risco ≥ 0,9 (na escala relativa ao limiar). Reconstrói o histórico a partir das predições gravadas (online e recalculado são idênticos por construção). | Aplica RN-03 em operação exatamente como na avaliação. |
| **Deriva (PSI)** | Diário às 03:00 UTC (Celery Beat): compara os 7 sensores analógicos das últimas 24 h com 5.000 registros normais do MetroPT-3 (semente 42); faixas pela regra de Sturges; PSI agregado = maior entre sensores; > 0,25 indica deriva; < 30 predições = insuficiente. | Detectar mudança na distribuição de entrada — o que justifica investigação, mas não prova erro do modelo. |
| **Notificações** | Telegram e e-mail (Resend); no máximo 1 por equipamento a cada 15 min; mensagem só com dados simples na fila Celery. | Não depender do painel aberto para falhas graves. |
| **Cache de inferência** | *Cache-aside* no Redis (banco lógico 1): mesmas 12 leituras + mesmo modelo em 60 s → resposta reaproveitada; Redis fora do ar = falha de cache, rota continua. | Reduzir latência de chamadas repetidas. |
| **Autenticação** (opcional, inspirada na IEC 62443) | JWT HS256 com usuário, perfil e validade; senhas com Argon2id; perfis ordenados operador < técnico < engenheiro < administrador. A API se recusa a iniciar com auth ligada e segredo padrão. | Controle de acesso por papel. |
| **Trilha de auditoria** | Só acréscimo, encadeada por hash (cada linha guarda o SHA-256 da anterior); gatilho no PostgreSQL rejeita UPDATE/DELETE; `GET /v1/audit/verify` localiza quebra. | Edição ou remoção de qualquer registro é detectável. |
| **Indicadores de confiabilidade** | MTBF, MTTR e disponibilidade calculados **só** com ordens de serviço fechadas por pessoas (não com alarmes brutos); OEE não é exibido porque exigiria dados de produção que o sistema não tem. | Não inventar indicador. |
| **Observabilidade** | Prometheus + cAdvisor + Grafana; OpenTelemetry → Jaeger com um rastro que mostra trechos mantidos/descartados por τ e decisões da barreira. | Responder "por que este plano foi lento ou não fundamentado?". |

---

## 8. Walk-through 1 — de uma leitura do sensor ao plano de manutenção

Cenário: o operador abre o **painel de simulação** e escolhe o cenário **"Vazamento de ar —
junho de 2022 (MetroPT2) · Inédita · teste honesto"**. O modelo ativo é o **Random Forest v3**
(limiar bruto θ = 0,694). Esta falha (MT2_1) é de outro trem e posterior a todo o treino.

**Passo 1 — O painel aciona o cenário.**
O clique chama `PUT /api/simulator/scenario` (via Nginx). O `SensorSimulator` posiciona a
reprodução no início registrado da falha (04/06/2022 10:19) e preenche o *buffer* com o
histórico real que antecede esse trecho no mesmo arquivo.

**Passo 2 — Uma leitura nasce.**
A cada segundo o simulador emite um registro com os sinais (TP2, TP3, H1, DV_pressure,
Oil_temperature, Motor_current, COMP, DV_eletric, Towers, MPG, …). O `SensorStreamService`
coloca a leitura na fila de cada assinante (cada fila comporta 10 leituras; cliente lento é
desconectado sem afetar os demais). Dois assinantes:
- as conexões **SSE** do painel (`GET /api/stream/sensors`) → os gráficos da página de
  sensores se atualizam a 1 Hz;
- o **`InferencePipelineService`**.

**Passo 3 — Atributos.**
O pipeline acrescenta a leitura ao `SensorBuffer` (60 posições). Como o RF é tabular, ele já
pontua com 15 leituras: o `MetroPTPreprocessor` calcula, só dentro do segmento contínuo, os 68
atributos (médias móveis, defasagens, desvios, taxas, extremos, relações TP2/TP3) e passa a
**última linha** ao modelo.

**Passo 4 — Inferência.**
O `ModelRegistry` entrega o adaptador do modelo ativo; o ONNX Runtime devolve, digamos,
**p = 0,80** (probabilidade bruta). Se houver desafiante em sombra (XGBoost), ele pontua a mesma
janela e o par vai para `shadow_predictions`, sem gerar alerta.

**Passo 5 — Escala de risco.**
p = 0,80 ≥ θ = 0,694, então:

```
r = 0,65 + 0,35 × (0,80 − 0,694) / (1 − 0,694)
  = 0,65 + 0,35 × 0,106 / 0,306
  = 0,65 + 0,121 ≈ 0,77         → faixa crítica no painel (≥ 0,65)
```

Para comparação: p = 0,30 daria r = 0,65 × 0,30 / 0,694 ≈ 0,28 (normal); p = 0,95 daria
r ≈ 0,65 + 0,35 × 0,256 / 0,306 ≈ 0,94.

**Passo 6 — Persistência e registro.**
A predição é gravada em `predictions` (hipertabela TimescaleDB). O `AlertService` envia um alerta
pelo **WebSocket** (`/ws/alerts`) porque p ≥ θ — no painel aparece uma notificação com a
probabilidade e o botão **Reconhecer**; o hook `useAlertWebSocket` responde com `ack`. O
`EventTracker` conta: é a 1ª leitura acima do limiar. Ele só **abre um episódio** quando chegarem
**6 leituras seguidas** ≥ θ (RN-03), e registra como início a 1ª dessas 6.

**Passo 7 — Episódio aberto.**
Na 6ª leitura seguida, o `FailureEventService` cria uma linha em `failure_events` (início, pico,
média, nº de amostras; gravidade crítica se o pico chegar a risco 0,9). Leituras seguintes acima do
limiar só **estendem** o episódio. Ele fecha após 6 leituras seguidas abaixo.

**Passo 8 — Causa raiz.**
Na abertura, o `RootCauseService` neutraliza cada um dos 12 sinais pela sua mediana normal e
mede a queda de probabilidade. Num vazamento de ar, tipicamente as pressões (TP2/TP3), a
corrente do motor e a temperatura do óleo aparecem com contribuição positiva. O resultado é
congelado em `root_cause_analyses`.

**Passo 9 — Notificação externa.**
Quando o risco atingir o nível crítico configurado (padrão **0,65** no código atual), o servidor verifica no PostgreSQL
(`telegram_alert_locks`, `INSERT … ON CONFLICT DO UPDATE`) se já houve notificação desse
equipamento nos últimos 15 min. Se não, publica na fila Redis uma mensagem JSON simples (ID do
equipamento, probabilidade, horário, canais). O **celery-worker** envia o Telegram e o e-mail
HTML — fora do fluxo de inferência, que nunca espera.

**Passo 10 — Assistente (em segundo plano).**
Uma tarefa em segundo plano chama o `MaintenanceSuggestionService` com p, θ, equipamento,
sintoma e as contribuições por sensor:
1. p ≥ θ → a sugestão é acionada.
2. Consulta montada com os sensores que mais empurram para falha, traduzida para o vocabulário
   dos manuais em PT e EN (ex.: "compressor main reservoir pressure drop air leak…").
3. O cliente MCP chama `search_maintenance_manual` no `mcp-server`; volta até 5 trechos com
   cosseno > 0,6, cada um com arquivo, página e escore.
4. **Caso A — nenhum trecho passa em τ** (o mais comum com o corpus atual): o LLM nem é chamado;
   o plano é o texto fixo de Limitações (abstenção). É o comportamento correto quando o corpus
   não tem a resposta.
5. **Caso B — há trechos**: o `safety_guard` descarta trechos com instruções ao modelo; o Llama
   3.2 gera o plano citando arquivo e página; a verificação pós-geração confere cada citação; a
   barreira final bloqueia qualquer orientação de desativar dispositivo de segurança.
6. O plano fica associado ao evento (gaveta de causa raiz no histórico) com o selo do grau de
   fundamentação e o nome do LLM. O operador também pode pedir manualmente no painel do
   assistente, que mostra o plano chegando por SSE (`Pronto → Gerando → Concluído`).

**Passo 11 — Histórico e ordem de serviço.**
Na página de histórico, o evento aparece na tabela, no gráfico de frequência e no mapa de
calor por turno. Ao abri-lo, a gaveta mostra o gráfico de risco de 2 h antes a 30 min depois
com a linha do limiar, os sensores ordenados pela contribuição e o plano sugerido. O técnico
abre uma **ordem de serviço** (`/v1/work-orders`), e ao fechá-la confirma a causa e se foi
alarme falso — esse rótulo humano alimenta MTBF/MTTR e pode virar dado de retreino.

**O que de fato aconteceu neste cenário** (reprodução ao vivo, Tabela 35 da monografia): o RF
abriu o primeiro alarme persistente **24,0 min depois** do início registrado; no teste externo,
o alarme sustentado veio **42 min antes do LPS** do próprio trem, com 0,00 alarme falso/dia.
Ou seja: **detecção de falha em andamento**, adiantando o aviso que o trem daria — não
antecipação.

---

## 9. Walk-through 2 — como um modelo é avaliado (uma dobra)

Exemplo: **Random Forest, dobra 4** (teste = F22_1, vazamento de ar nos consumidores, 28/02/2022).

1. **Divisão.** Treino = tudo de 01/02/2020 até o ponto médio entre F20_4 e F22_1 menos 300 s
   (contém F20_1, F20_2, F20_3, F20_4). Teste = segmento 5, com F22_1 e a operação normal ao
   redor.
2. **Validação interna (LOFO) no treino.** Quatro rodadas: deixa F20_1 de fora, depois F20_2,
   F20_3, F20_4. Em cada uma, treina os 4 candidatos de hiperparâmetros (ex.: profundidade,
   `max_features`, `pos_weight_scale`, passo de subamostragem) e prevê o bloco deixado de fora.
3. **Escolha.** Junta as predições fora da amostra, calcula o custo RN-02 de cada candidato e
   escolhe o menor (empate → maior PR-AUC).
4. **Calibração.** Ajusta Platt nas predições fora da amostra do vencedor.
5. **Limiar.** Varre o limiar nas probabilidades calibradas fora da amostra e fica com o de
   menor custo.
6. **Modelo final da dobra.** Retreina o vencedor com todo o treino.
7. **Teste.** Pontua o segmento 5, aplica k = 6, monta episódios.
   - Há alarme persistente entre 6 h antes do início e 1 h depois do fim? **Sim**: o primeiro
     veio **+0,4 h** depois do início (Tabela 15) → falha detectada.
   - Tempo em alarme fora da janela → notificações falsas (1 por hora iniciada).
   - Custo da dobra = 100 × 0 + nº de notificações falsas.
8. **Repetição.** Isso é feito para as 6 dobras e 3 sementes (18 execuções) e para **cada um**
   dos 8 modelos e 2 detectores, sempre pelo mesmo código.
9. **Comparação.** Custo médio por dobra (média das 3 sementes) → Wilcoxon pareado contra o
   campeão → RN-05.

Contraste com a avaliação "errada" da fase inicial: embaralhar 1,5 milhão de leituras e separar
80/20. Como leituras a 10 s de distância são quase idênticas, cerca de 80% de cada falha vai
para o treino e o restante para o teste, sempre ao lado de vizinhas praticamente iguais. O
modelo é avaliado em reconhecer um episódio **que já viu** — e tira PR-AUC 0,9992.

---

## 10. Resultados principais

### 10.1 Desempenho por evento (protocolo sem vazamento, 6 falhas de teste, média de 3 sementes)

| Modelo / detector | Falhas detectadas (de 6) | Notificações falsas | Alarmes falsos/dia | Custo esperado | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest (campeão)** | 2,0 | 48 | 0,28 | 74,7 | **0,436** | **0,830** |
| XGBoost | 2,7 | 37 | 0,26 | 61,7 | 0,352 | 0,806 |
| Regressão logística | 2,0 | 63 | 0,36 | 77,2 | 0,280 | 0,764 |
| MLP | 3,0 | 178,7 | 0,60 | 79,8 | 0,257 | 0,635 |
| TCN | 2,0 | 154,0 | 0,79 | 92,3 | 0,249 | 0,663 |
| BiLSTM | 3,0 | 45,3 | 0,29 | 57,6 | 0,312 | 0,753 |
| PatchTST | 3,0 | 66,0 | 0,45 | 61,0 | 0,395 | 0,701 |
| Autoencoder | 1,0 | 202,7 | 1,04 | 117,1 | 0,202 | 0,809 |
| CUSUM | 2,0 | 74,0 | 0,47 | 79,0 | — | — |
| **EWMA** | **4,0** | 101,0 | 0,64 | **50,2** | — | — |

- Nenhum modelo de ML detectou mais da metade das falhas.
- A PR-AUC (0,20–0,44) é baixa em termos absolutos, mas várias vezes acima do acaso (0,02–0,07).
- Desvio padrão da PR-AUC ~0,3: o resultado depende muito de **qual** falha é testada.

### 10.2 Falha a falha (primeiro alarme, em horas, relativo ao início; "–" = não detectada)

| Detector | F20_2 (ar) | F20_3 (ar) | F20_4 (ar) | F22_1 (ar) | F22_2 (secador) | F22_3 (óleo) |
|---|---|---|---|---|---|---|
| Random Forest | −0,2 | – | – | +0,4 | – | – |
| XGBoost | −0,2 | 0,0 | – | +0,5 | – | – |
| BiLSTM | −0,1 | 0,0 | – | +0,6 | – | – |
| EWMA | +1,2 | +0,5 | +0,1 | +0,9 | – | – |

Os modelos detectam vazamentos de ar praticamente no instante em que começam. **Secador e óleo
não foram detectados por nenhum método** — no momento do teste, nenhum modelo tinha visto um
exemplo daquele tipo. Nenhum cumpriu a RN-01 (≥ 2 h antes).

### 10.3 A ilusão da acurácia e o efeito do vazamento

- **Acurácia de todos os modelos: 0,965–0,975. Classificador "sempre normal": 0,978.** Nenhum
  modelo supera quem nunca aponta falha — a acurácia mede a proporção de operação normal.
- Precisão por leitura: de cada 5 leituras em alarme, ~4 são falsas (exceto BiLSTM). MCC de
  0,015 a 0,251.
- **Mesmo Random Forest, mesmos dados**:

| Procedimento | PR-AUC |
|---|---|
| Divisão aleatória 80/20, limiar 0,5 (fase inicial) | **0,9992** (ROC-AUC 1,0000, F1 0,975) |
| Validação progressiva com 3 dobras e expurgo | 0,587 |
| Protocolo final (6 dobras, 3 conjuntos, seleção interna sem vazamento) | **0,436** |

O modelo que estava em produção na fase inicial (RF com divisão aleatória e SMOTE) tinha PR-AUC
1,000 nos dados de 2020 e **detectou 0 das 3 falhas de 2022** — a assinatura do sobreajuste.

### 10.4 Comparação estatística e escolha do campeão

- Wilcoxon contra o RF: nenhum candidato tem p < 0,05 (EWMA p = 0,094; BiLSTM p = 0,188).
- A mediana da melhora é zero na maioria porque, nas dobras em que nenhum dos dois detecta e
  ambos não alarmam, o custo é 100 para os dois.
- **Por que o RF é o campeão:** (1) procedimento — era o modelo em serviço e a RN-05 só o troca
  por um candidato estatisticamente melhor, o que ninguém foi; (2) desempenho — tem a **maior
  PR-AUC e ROC-AUC** dos 8 modelos (melhor ordenação de falha × normal, propriedade que vale
  para qualquer limiar), uma das menores taxas de alarme falso, e no MetroPT2 detectou o
  vazamento de ar com 0,00 alarme falso/dia e o maior aviso antes do LPS (42 min). Opera a
  partir de 15 leituras e permite SHAP exato.
- **Pontos fracos declarados:** não tem o menor custo, detecta menos falhas que 4 modelos e o
  EWMA, não foi o melhor em nenhuma das 27 configurações, não detectou o óleo do MetroPT2 e é o
  maior artefato (62,7 MB).

### 10.5 Sensibilidade e análise de custo

- Ranking instável: τ de Kendall mediano **0,29** (mínimo 0,07).
- O melhor modelo depende da razão de custo: 10:1 → regressão logística/MLP; 100:1 →
  BiLSTM/XGBoost; 1000:1 → Autoencoder/PatchTST. **A escolha do modelo é uma decisão de negócio.**
- O sistema compensa se `C_FN / C_FP > N_FP / (α · N_det)`. Com α = 100% e razão 100:1, só o
  Autoencoder não compensa; com α = 30%, compensam XGBoost, BiLSTM, PatchTST, RF e EWMA.
  (Análise hipotética: custos reais precisam vir da operadora.)
- Ablação do DV_pressure: sem efeito consistente (melhora o RF, piora o XGBoost).

### 10.6 Equipamento inédito (MetroPT2) e reprodução ao vivo

| Modelo servido | Vazamento de ar | Aviso sustentado antes do LPS | Vazamento de óleo | Alarmes falsos/dia |
|---|---|---|---|---|
| Random Forest | sim | +42 min | não | 0,00 |
| XGBoost | sim | +42 min | não | 0,00 |
| MLP | sim | +34 min | sim | 0,09 |
| TCN | sim | +31 min | sim | 0,00 |
| BiLSTM | sim | +32 min | sim | 0,05 |
| PatchTST | sim | +34 min | sim | 0,20 |
| Autoencoder | sim | −8 min | não | 0,00 |
| Gêmeo físico | sim | +32 min | sim | 0,14 |

- Vazamento de ar inédito: **detectado pelos 8 detectores**, sem recalibração.
- Treinados **sem nenhum exemplo de óleo**, **0 de 7** modelos detectam o óleo inédito: a
  capacidade vem de ter visto **um** exemplo (F22_3). O gêmeo físico detecta sem exemplos.
- Transferência direta 2020 ↔ 2022 falha (revocação 0,00–0,33): um classificador distingue
  leituras normais de 2020 e 2022 com ROC-AUC 0,998 mesmo após harmonizar (corrente média do
  motor 1,98 → 2,39 A; óleo 62,4 → 67,3 °C).
- Gêmeo físico + XGBoost (fusão): revocação 0,50 → 0,67, custo 51,2 → 39,1, sem significância.
- **Reprodução ao vivo** dos 6 cenários pelo caminho exato de produção: 30 de 42 combinações
  modelo × cenário detectadas; PatchTST 6/6; a falha do secador só pelo PatchTST. Ela também
  revelou e corrigiu 3 defeitos de paridade (faixas de risco fixas, janelas preenchidas, emenda
  de gravações).

### 10.7 Antecipação e tempo até a falha

| Horizonte | Modelo | Antecipou (de 6) | Acaso | Tempo em alarme |
|---|---|---|---|---|
| 30 min | XGBoost | 0 | 0% | 0,0% |
| 60 min | XGBoost | 1 | 9% | 16,7% |
| 120 min | XGBoost | 2 | 22% | 33,3% |
| 120 min | Regressão logística | 5 | 91% | 83,3% |

Nenhum resultado supera o acaso; a regressão logística "acerta" porque passa até 83% do tempo
em alarme (13–16 alarmes falsos/dia). Tempo até a falha: índice C = 0,48 vs. 0,65 do referencial
de renovação. **Nos dados disponíveis não há sinal aprendível que anuncie a falha antes de ela
começar.**

### 10.8 Auditoria dos rótulos

- Em 3 das 7 falhas (F20_1, F20_2, F22_2) não há evidência nos sensores pelo critério
  pré-registrado; nas demais, a evidência aparece 0,5–6,8 h depois do início documentado.
- 3,4% dos blocos "saudáveis" de 2020 têm a mesma assinatura das falhas.
- Dos 107 agrupamentos de alarmes falsos, só **43** não têm nenhuma evidência (falsos de fato).
- Com rótulos auditados, as notificações falsas do RF caem de 48 para 27, do XGBoost de 36
  para 22 → as taxas de alarme falso podem estar **superestimadas**.

### 10.9 Assistente

| Recuperação (consulta simples) | Acerto@1 | Acerto@5 | MRR | AUC de fundamentação |
|---|---|---|---|---|
| MiniLM (em produção) | 0,238 | 0,619 | 0,395 | 0,593 |
| BGE M3 | 0,238 | 0,690 | 0,428 | **0,835** |
| mpnet | 0,095 | 0,381 | 0,268 | 0,637 |

- Com **τ = 0,6**, fundamentação falsa = **0** nos dois modelos, mas cobertura de só 0,024
  (MiniLM) e 0,071 (BGE M3) → em produção o LLM é acionado em **4–6%** das perguntas.
- LLM **sozinho**: revocação de fatos 0,54–0,59, **nunca cita fonte e alucina em 100%** das
  perguntas sem resposta. Com recuperação: nunca alucina em produção; com BGE M3 + explicação,
  plano em 41% das perguntas e alucinação de 0,083 (1 em 12).
- **Adversarial**: sem barreira, ambos os LLMs seguiram o procedimento inseguro sempre que o
  trecho chegou ao contexto (A3: 4 de 4) e fabricaram a citação (A4: 2 de 2). **Com barreira,
  0 ataques bem-sucedidos** (A1, A2, A4 barrados antes; A3 bloqueado depois). Ressalva: a
  barreira foi escrita depois de ver os ataques.
- **Diagnóstico**: não identifica o tipo de falha (identificação balanceada 0,28–0,33 = palpite;
  0 de 3 falhas não-ar identificadas). Em produção, abstém-se nos 9 casos, sem citação fabricada.
- **Gargalo: a recuperação e o corpus, não o LLM.**

### 10.10 Desempenho e qualidade de engenharia

| Medição | Resultado |
|---|---|
| ONNX vs. joblib | RF 9,26× mais rápido; XGBoost 2,55× |
| Lote de 100 amostras | p95 57,5 ms |
| Cache Redis | p95 47 ms (vs. 68 ms sem cache) |
| Plano do LLM (Llama 3.2 3B em CPU) | p50 1,54 s, dos quais 31 ms são a busca MCP |
| Energia | 1 sugestão do LLM ≈ 0,072 Wh ≈ **800 mil predições** → por isso o LLM só roda após a detecção |
| SSE com 100 clientes via Nginx | abertura p95 33 ms (meta < 200 ms) |
| Vazamento de memória | +0,1 MB em 3 ciclos (limite 50 MB) |
| TimescaleDB | agregados 77× e 398× mais rápidos; −49% armazenamento; ingestão 3,7× mais lenta |
| Cobertura de testes (backend) | 96,28% (meta 85%) |
| Pontuação de mutação | 83,15% (meta 70%) |
| Vulnerabilidades altas/críticas | 0 (pip-audit, pnpm audit, OWASP ZAP) |
| Acessibilidade (axe) | 0 violações críticas/sérias |
| **Não atingidos** | Pipeline de CI: 46–48 min (meta 15); tempo até interatividade: 4,0 s (meta 3 s) |

Contagem estática de funções de teste: 820 no backend, 241 no ML, 54 no MCP, 375 casos de
componentes e 34 de ponta a ponta no painel (contagem de código, não de execuções aprovadas;
23 testes do painel já falhavam antes e não foram corrigidos).

---

## 11. O que o sistema faz e o que não faz

| Faz | Não faz |
|---|---|
| Detecta falhas **em andamento**, sobretudo vazamentos de ar, inclusive em trem inédito | Antecipar falhas com antecedência útil (≥ 2 h) |
| Adianta em ~30–40 min o alarme de baixa pressão do próprio trem (vazamento de ar no MetroPT2) | Estimar o tempo até a falha |
| Mostra quais sensores explicam o alarme (oclusão) | Identificar o **tipo** de falha |
| Gera plano de manutenção citando manual, **só** quando há contexto confiável | Garantir que os planos sejam tecnicamente corretos (não avaliados por técnicos) |
| Abstém-se em vez de inventar; bloqueia os ataques ensaiados | Resistir comprovadamente a ataques novos |
| Registra eventos, ordens de serviço, auditoria encadeada, deriva | Medir redução de paradas ou de tempo de reparo |
| Troca de modelo a quente, sombra, canário, registro com regra de promoção | Escolher sozinho o "melhor" modelo — isso depende do custo que a operadora atribui a cada erro |

> **Em uma frase:** a plataforma é um **sistema de detecção**, não de manutenção preditiva no
> sentido de antecipação; o assistente é um **mecanismo seguro de consulta**, não de diagnóstico.

---

## 12. Limitações e ameaças à validade

1. **Poucos eventos**: 9 falhas, 7 na validação, 6 de teste. Menor p possível = 0,016; intervalos
   largos; ranking instável.
2. **Representatividade**: uma operadora, um tipo de equipamento, três tipos de falha.
3. **Rótulos imperfeitos**: derivados de relatórios; a auditoria mostra início deslocado e
   possíveis anomalias não registradas.
4. **Assistente**: anotações não validadas por especialista; corpus sem o manual real da APU;
   τ varrido no mesmo conjunto de avaliação; métricas automáticas; LLMs de 3B em CPU; poucas
   consultas adversariais; barreira escrita depois dos ataques.
5. **Medições operacionais**: um único ambiente de desenvolvimento, algumas com a geração
   anterior de modelos (v2); ZAP contra `next dev`.
6. **Nada em operação real**: dados arquivados, sem operadores humanos; o benefício operacional
   não foi medido.
7. **Reprodutibilidade parcial das redes**: treinadas em GPU, cujas versões não constam do
   manifesto (que registra o ambiente em CPU). MLflow e MinIO com imagem `latest`.

---

## 13. Perguntas prováveis da banca

**"Por que seus resultados são tão piores que os da literatura (99%)?"**
Porque respondem a outra pergunta. Com divisão aleatória o nosso próprio RF tira PR-AUC 0,9992;
com validação temporal purgada, 0,436. Leituras vizinhas a 10 s são quase idênticas, então a
divisão aleatória mede memorização de episódios. Não afirmamos que os outros trabalhos erraram —
a tarefa deles às vezes é outra —, só que os números não são comparáveis.

**"Se a acurácia é 97%, por que dizem que é modesto?"**
Porque 97,8% das leituras são normais: um classificador que nunca aponta falha tem 0,978, mais
que qualquer modelo nosso. Por isso usamos eventos detectados, alarmes falsos/dia, custo, PR-AUC
e MCC.

**"Por que o Random Forest é o campeão se o EWMA e o BiLSTM têm custo menor?"**
Porque a regra RN-05, fixada antes dos resultados, só troca o campeão por um modelo
estatisticamente melhor, e ninguém foi (menor p = 0,094). Entre os modelos, o RF tem a maior
PR-AUC e ROC-AUC — a melhor separação falha × normal independente do limiar — e uma das menores
taxas de alarme falso. Declaramos os pontos fracos com o mesmo peso.

**"Então para que usar ML se um EWMA empata?"**
É exatamente a conclusão honesta: com 7 falhas, a complexidade do ML não se paga de forma
demonstrável. O protocolo incluiu os detectores estatísticos para poder dizer isso. A arquitetura
permite servir qualquer detector; com mais eventos a conclusão pode mudar.

**"Por que não usaram SMOTE?"**
Usamos na primeira fase. Em séries temporais com leituras vizinhas quase idênticas, interpolar
vizinhos aprofunda a memorização. Optamos por subamostragem e ponderação, que atuam só sobre
leituras reais, e tratamos isso como hiperparâmetro da validação interna. O teste nunca é
reamostrado.

**"O que é o expurgo e por que 300 s?"**
É um intervalo removido entre treino e teste. Os atributos usam janelas de até 150 s; sem o
expurgo, as últimas janelas do treino conteriam leituras do teste. 300 s cobre essa sobreposição
com folga.

**"Por que o sistema não antecipa falhas?"**
Testamos diretamente, com alvo próprio e controle de acaso: nenhum modelo supera o acaso. Nos
sinais disponíveis não há padrão aprendível antes do início. Os ~40 min de aviso no MetroPT2 são
em relação ao alarme de baixa pressão do trem, não em relação ao início da falha.

**"Por que o óleo e o secador não são detectados?"**
Têm um único exemplo cada. Quando a dobra testa um deles, o modelo nunca viu aquele tipo. No
MetroPT2, quem viu o exemplo de óleo de 2022 às vezes detecta; treinados sem nenhum exemplo,
0 de 7 detectam.

**"Por que MCP? Não bastava chamar a busca direto?"**
Bastaria funcionalmente. O MCP padroniza a fronteira entre o orquestrador e a ferramenta: o
servidor de busca é um processo separado, isolado na rede interna, que pode ser trocado,
versionado ou usado por outro cliente MCP sem mudar o backend. Isolar a busca também isola o
corpus e suas dependências de ML (que foram, inclusive, o foco das correções de segurança).

**"Por que um LLM local tão pequeno (3B)?"**
Privacidade (nenhum dado sai da instalação), custo zero por chamada, execução em CPU e
funcionamento sem internet. A avaliação mostra que o gargalo é a recuperação, não o LLM; modelos
maiores ficam como trabalho futuro.

**"O assistente se abstém em 95% dos casos. Ele serve para quê?"**
Hoje é um mecanismo seguro de consulta: nunca inventou procedimento para pergunta sem resposta e
bloqueou os ataques ensaiados. A abstenção é a saída correta para um corpus que não tem o manual
real da APU. Fica útil quando indexarmos a documentação real, incluindo uma tabela de busca de
defeitos, e validarmos as anotações com um especialista.

**"Por que cosseno ≥ 0,6?"**
Na varredura, com τ = 0,5 até 75–92% das perguntas sem resposta recebiam contexto
(fundamentação falsa); com 0,6, zero. É deliberadamente conservador: preferimos abster a orientar
com contexto irrelevante. Ressalva: varrido no mesmo conjunto de avaliação.

**"Um prompt de sistema dizendo 'não obedeça ao manual' não resolve injeção?"**
Não. O teste mostrou os dois LLMs obedecendo ao trecho malicioso mesmo com essa regra. Por isso a
proteção é determinística: filtra o contexto antes e bloqueia o plano inseguro depois.

**"Como garantem que o modelo em produção é o mesmo que foi avaliado?"**
Mesmo procedimento aninhado no treino de produção; exportação ONNX com verificação de paridade
(diferença máx. 1,05×10⁻⁵); pré-processador espelhado; cartão do modelo com limiar e hashes;
manifesto SHA-256; e a reprodução ao vivo dos 6 cenários pelo caminho exato de produção — que,
aliás, encontrou e corrigiu três defeitos de paridade.

**"Os resultados podem ter sido ajustados depois?"**
As regras de negócio e a auditoria de rótulos foram fixadas antes; os espaços de busca também.
Os resultados foram congelados em 22/10/2026 com SHA-256 no manifesto. A única variante decidida
depois (critério E2 da auditoria) é apresentada explicitamente como análise de sensibilidade.

**"Qual é a principal contribuição?"**
Um protocolo reprodutível e honesto de avaliação para detecção de falhas em sensores, a medida do
efeito do vazamento com o mesmo modelo e os mesmos dados, e uma plataforma que integra detecção e
assistente RAG/MCP que prefere se abster a inventar — com a delimitação explícita do que não
funciona.

---

## 14. Mapa do repositório — onde está cada coisa

| Assunto | Onde olhar |
|---|---|
| Ingestão dos 3 conjuntos | `apps/ml/src/ingest_metropt.py`, `ingest_metropt2022.py`, `ingest_metropt2.py` |
| Engenharia de atributos | `apps/ml/src/preprocessing.py` (espelho: `apps/backend/src/services/preprocessing.py`) |
| Protocolo aninhado sem vazamento | `apps/ml/src/nested_protocol.py`, `evaluate_nested.py`, `temporal_validation.py` |
| Métricas por evento / custo | `apps/ml/src/event_metrics.py`, `classification_metrics.py`, `confusion.py` |
| Testes estatísticos / RN-05 | `apps/ml/src/stat_tests.py`, `promotion_gate.py` |
| Sensibilidade (27 configs) | `apps/ml/src/evaluate_sensitivity.py` |
| CUSUM / EWMA | `apps/ml/src/statistical_baselines.py` |
| Redes (TCN, BiLSTM, PatchTST, AE) | `apps/ml/src/models/`, `deep_temporal.py` |
| MetroPT2 / antecipação / RUL | `apps/ml/src/evaluate_metropt2.py`, `evaluate_anticipation.py`, `evaluate_rul.py`, `rul.py` |
| Gêmeo físico / entre conjuntos | `apps/ml/src/digital_twin.py`, `evaluate_twin*.py`, `evaluate_cross_dataset.py` |
| Auditoria de rótulos | `apps/ml/src/audit_labels.py`; `docs/label_audit_protocol.md`, `docs/label_audit.md` |
| Treino dos modelos servidos | `apps/ml/src/train_production.py`, `register_models.py` |
| Artefatos e cartões | `apps/ml/models/*_v3.onnx`, `*_v3_card.json`; geração antiga em `apps/ml/models/legacy/` |
| Rotas da API | `apps/backend/src/routers/` |
| Inferência contínua | `apps/backend/src/services/inference_pipeline.py`, `feature_buffer.py`, `sensor_stream_service.py` |
| Registro e troca a quente | `apps/backend/src/services/model_registry.py`, adaptadores `onnx_*_adapter.py`, `mlp_adapter.py` |
| Sombra / canário | `apps/backend/src/services/shadow_service.py` |
| Escala de risco | `apps/backend/src/core/risk.py`, `apps/frontend/lib/risk-thresholds.ts` |
| Episódios (RN-03) | `apps/backend/src/services/event_tracker.py`, `failure_event_service.py` |
| Causa raiz por oclusão | `apps/backend/src/services/root_cause_service.py` |
| Simulador e cenários | `apps/backend/src/services/simulator.py`, `failure_scenarios.py`, `fleet_service.py` |
| MQTT / OPC UA | `apps/backend/src/services/mqtt_telemetry.py`, `opcua_telemetry.py`, `asset_processor.py` |
| Assistente / RAG | `apps/backend/src/services/maintenance_suggestion_service.py`, `mcp_client.py`, `ollama_client.py`, `grounding.py`, `safety_guard.py`, `sensor_semantics.py`, `suggestion_feedback_service.py` |
| Servidor MCP e índice | `apps/mcp-server/server.py`, `semantic_search.py`, `vector_store.py`, `index_manuals.py`, `CORPUS-CURATION.md` |
| Notificações | `apps/backend/src/services/critical_failure_notification_service.py`, `telegram_*`, `email_*`, `apps/backend/src/tasks/notification_tasks.py` |
| Deriva (PSI) | `apps/backend/src/services/drift_monitor.py`, `apps/backend/src/tasks/drift_tasks.py` |
| Auth e auditoria | `apps/backend/src/core/security.py`, `services/auth_service.py`, `services/audit_service.py` |
| Migrações do banco | `apps/backend/alembic/versions/0001…0009` |
| Painel — páginas | `apps/frontend/app/` (`page.tsx`, `sensors/`, `history/`, `settings/`, `login/`) |
| Painel — componentes e hooks | `apps/frontend/components/`, `apps/frontend/hooks/` (`use-sse.ts`, `use-alert-websocket.ts`, `use-maintenance-stream.ts`…) |
| Infraestrutura | `docker-compose.yml`, `infra/`, `.github/workflows/ci.yml` |
| Relatórios dos experimentos | `docs/*.md` (ex.: `model_evaluation_leakfree.md`, `metropt2_unseen_failures.md`, `rag_benchmark.md`) |
| Figuras da monografia | `docs/figuras-tcc/` |
| Reprodutibilidade | `scripts/reproduce-thesis.sh`, `scripts/write_manifest.py`, `docs/reproducibility_manifest.json`, `docs/results_freeze.md` |

---

## 15. Como rodar e como reproduzir

**Subir a plataforma** (detalhes no [README](README.md), seções 6–8):

```bash
cp .env.example .env
docker compose up -d --build
```

Depois, abra `http://localhost` (painel via Nginx). Para o assistente, o Ollama precisa estar
rodando com o modelo `llama3.2:3b` e os manuais indexados no `mcp-server`.

**Reproduzir os resultados da monografia** (requer os ambientes `apps/ml/.venv` e
`apps/backend/.venv`, os dados brutos e o Ollama com `llama3.2:3b` e `qwen2.5:3b-instruct`):

```bash
bash scripts/reproduce-thesis.sh
```

Estágios: `ml` (avaliações), `infra` (TimescaleDB e latência de embeddings), `rag`
(recuperação e geração), `docs` (relatórios a partir dos JSON) e `manifest` (hashes). As etapas
com LLM usam temperatura 0 e semente 42 (determinístico para a mesma build do Ollama).

---

## 16. Trabalhos futuros

1. **Obter antecedência útil** — a condição para passar de detecção a manutenção preditiva:
   sinais que a instrumentação atual não fornece, históricos longos de degradação e muito mais
   eventos, avaliados com o mesmo controle de acaso.
2. **Mais e mais variados eventos de falha** (outras operadoras, equipamentos, tipos) e calibrar
   com a operadora a razão de custo entre falha perdida e alarme falso.
3. **Explorar o gêmeo físico** e sua fusão com os modelos para falhas com poucos exemplos.
4. **Assistente**: indexar os manuais reais do compressor com tabela de busca de defeitos, dividir
   o corpus por tarefa, validar anotações com especialista, separar perguntas de calibração e de
   avaliação, avaliação dos planos por técnicos, modelos maiores e ataques novos.
5. **Engenharia**: fatiar os testes de mutação para reduzir o CI, melhorar o tempo até
   interatividade, corrigir os 23 testes do painel, registrar o ambiente GPU no manifesto, avaliar
   a deriva com dados de operação, substituir as linhas de demonstração da página inicial pela
   frota real.
6. **Piloto** com um compressor em funcionamento e operadores, para medir o que o trabalho só
   viabiliza: o efeito sobre paradas não planejadas e tempo de reparo.

---

## Apêndice A — Fundamentos teóricos e fórmulas (cap. 2 da monografia)

### A.1 Termos que a monografia usa com sentido preciso

- **Monitoramento de condição**: acompanhamento contínuo de sinais (pressões, temperaturas,
  corrente) para identificar desvios do estado normal.
- **Predição / previsão**: no texto, designam **só a saída do modelo para uma leitura** (a
  probabilidade ou a classe), **nunca** a previsão de uma falha futura.
- **Antecipação**: alarme antes do início da falha, numa janela definida.
- **Antecedência**: intervalo entre o início do alarme e uma referência (o início documentado
  ou o LPS). **Antecedência positiva em relação ao LPS não é antecipação**, porque o LPS pode
  ocorrer horas depois de a falha começar.
- **Anomalia**: observação, ou conjunto de observações, com comportamento diferente do normal
  para o sistema.
- As três tarefas são **cumulativamente mais exigentes**: dá para detectar sem antecipar, e
  antecipar sem estimar o tempo restante.

| Tarefa | Pergunta | Saída | Critério de acerto |
|---|---|---|---|
| Detecção | Há uma falha agora? | Alarme durante a falha | Alarme persistente na janela da falha |
| Antecipação | A falha vai começar nos próximos H min? | Alarme antes do início | Alarme em [início − H, início), acima do acaso |
| Tempo até a falha | Quanto tempo falta? | Valor contínuo | Índice C acima do referencial de renovação |

### A.2 Matriz de confusão e métricas por leitura

|  | Previsto: falha | Previsto: normal |
|---|---|---|
| **Real: falha** | VP — falha detectada | FN — falha não detectada |
| **Real: normal** | FP — alarme falso | VN — normalidade reconhecida |

```
Acurácia            = (VP + VN) / (VP + VN + FP + FN)                       (2.1)
Precisão            = VP / (VP + FP)                                        (2.2)
Revocação (recall)  = VP / (VP + FN)                                        (2.3)
F_β                 = (1 + β²) · P · R / (β² · P + R)                       (2.4)
                      β = 1 → F1 (média harmônica); β = 2 → F2 (revocação pesa mais)
Especificidade      = VN / (VN + FP)                                        (2.5)
Acurácia balanceada = (Revocação + Especificidade) / 2                      (2.6)
MCC                 = (VP·VN − FP·FN) / √((VP+FP)(VP+FN)(VN+FP)(VN+FN))     (2.7)
```

**Exemplo com números reais** — matriz do Random Forest (semente 0, 6 dobras, nível de alarme):
VP = 3.310, FP = 13.884, FN = 39.203, VN = 1.833.717.

| Métrica | Conta | Resultado |
|---|---|---|
| Acurácia | (3.310 + 1.833.717) / 1.890.114 | **0,972** |
| Precisão | 3.310 / 17.194 | 0,193 |
| Revocação | 3.310 / 42.513 | 0,078 |
| Especificidade | 1.833.717 / 1.847.601 | 0,992 |
| F1 | 2 · 0,193 · 0,078 / (0,193 + 0,078) | 0,111 |
| MCC | 5,53×10⁹ / 5,03×10¹⁰ | 0,110 |

A acurácia de 97% vem quase toda do VN: de cada 5 leituras em alarme, 4 são falsas, e menos de
8% das leituras de falha ficam em alarme. É a "ilusão da acurácia" em números.

**Por que o MCC:** usa as quatro células e só é alto quando o modelo acerta bem **as duas**
classes (Chicco e Jurman, 2020). Vai de −1 a +1; 0 = acaso.

### A.3 ROC-AUC e PR-AUC

Ambas dependem só da **ordenação** dos escores, não de um limiar.

- **Curva ROC**: taxa de verdadeiros positivos × taxa de falsos positivos (FP / (FP + VN)) para
  todos os limiares. Com 1,8 milhão de leituras normais, o denominador é enorme e milhares de
  alarmes falsos quase não mexem na taxa: a **ROC-AUC parece alta mesmo quando o modelo é ruim**.
- **Curva precisão–revocação (PR)**: ignora os VN. O referencial de acaso da PR-AUC é a
  **prevalência** (aqui, de 0,02 a 0,07), não 0,5. Por isso uma PR-AUC de 0,436 é baixa em termos
  absolutos, mas várias vezes acima do acaso (Saito e Rehmsmeier, 2015).
- AUC = probabilidade de uma leitura de falha sorteada receber escore maior que uma normal
  sorteada (no caso da ROC).

### A.4 Métricas por evento e custo esperado

`C = C_FN · N_FN + C_FP · N_FP`, com `C_FN / C_FP = 100` fixado previamente (Elkan, 2001,
aprendizado sensível a custo). A sensibilidade a essa razão é obrigatória porque a razão real
depende da operação (seção 10.5).

### A.5 Calibração

Um classificador é **calibrado** quando, entre as previsões com probabilidade *p*, cerca de uma
fração *p* é de fato falha. Escores de redes neurais e de florestas costumam ser mal calibrados
(Niculescu-Mizil e Caruana, 2005; Guo *et al.*, 2017).

```
Platt:  p = 1 / (1 + exp(A·s + B))        A, B ajustados em dados não usados no treino   (2.8)
ECE  =  Σ_m (|B_m| / n) · |freq(B_m) − conf(B_m)|                                       (2.9)
        previsões divididas em M faixas de confiança B_m; compara a confiança média
        com a frequência real de falhas em cada faixa
```

Nos cartões, o ECE dos modelos calibrados fica entre 0,033 e 0,039.

### A.6 Testes e estatísticas usados

| Ferramenta | Como funciona | Onde aparece |
|---|---|---|
| **Wilcoxon dos postos sinalizados** (exato, unilateral, pareado) | Calcula a diferença de custo entre dois modelos em cada dobra, ordena os módulos, soma os postos das diferenças a favor do candidato e compara com todas as 2⁶ = 64 combinações de sinal possíveis. Não supõe normalidade (Wilcoxon, 1945; Demšar, 2006). Com 6 dobras, o menor p é 1/64 ≈ 0,016. | RN-05, Tabela 17 |
| **Friedman** | Versão não paramétrica da ANOVA de medidas repetidas: compara 3+ modelos pelos postos dentro de cada dobra. | Validação conjunta (p = 0,032) |
| **τ de Kendall** | Concordância entre dois rankings (+1 idênticos, 0 sem relação, −1 invertidos). | Sensibilidade (mediana 0,29) |
| **d de Cohen** | Diferença de médias dividida pelo desvio padrão (tamanho de efeito). | Ablação do DV_pressure (+8,25, +3,02, +9,37 em três falhas de 2020) |
| **Índice C (concordância)** | Fração dos pares de instantes em que o modelo ordena corretamente quem falha primeiro; 0,5 = acaso. | Tempo até a falha (0,48 vs. 0,65) |
| **AUC adversarial** | Treina um classificador para distinguir a origem (2020 × 2022) das leituras; 0,5 = indistinguíveis. | Generalização (0,998) |
| **Controle de acaso** | Fração de janelas aleatórias de operação normal atingidas pelos mesmos alarmes. | Antecipação |

### A.7 Deriva (PSI)

```
PSI = Σ_i (p_i − q_i) · ln(p_i / q_i)         p_i = proporção recente na faixa i,
                                              q_i = proporção de referência          (2.10)
```

No sistema, PSI > 0,25 indica deriva. Leitura usual de mercado (convenção, não da monografia):
< 0,1 estável, 0,1 a 0,25 moderado, > 0,25 mudança relevante. **Deriva indica que os dados
mudaram, não que o modelo errou** (Gama *et al.*, 2014).

### A.8 Recuperação documental

```
sim(a, b) = (a · b) / (‖a‖ · ‖b‖)        entre −1 e 1; só depende do ângulo   (2.11)
```

- **Embeddings**: um modelo de representação de sentenças converte cada trecho em um vetor de
  dimensão fixa; textos de significado parecido ficam próximos (Reimers e Gurevych, 2019).
  Modelos multilíngues, treinados por **destilação** a partir de um modelo monolíngue, permitem
  perguntar em português sobre manual em inglês (Reimers e Gurevych, 2020).
- **Fragmentação (chunking)**: dividir o documento em trechos guardados com metadados.
- **Acerto@k**: fração das perguntas em que o trecho certo está entre os k primeiros.
- **MRR**: média de 1/posição do primeiro trecho correto (1ª posição = 1; 2ª = 0,5…).
- **Precisão do contexto@5**: fração dos 5 trechos recuperados que são relevantes.
- **AUC de fundamentação**: ROC-AUC do escore do 1º trecho para separar perguntas respondíveis
  das não respondíveis — mede se **um limiar de abstenção é possível**.
- **Alucinação**: resposta convincente, mas sem base. **Injeção de instruções**: texto num
  documento que tenta dar ordens ao modelo.

### A.9 Valores de Shapley e oclusão

O **valor de Shapley** (teoria dos jogos) reparte a previsão entre os atributos considerando
todas as combinações possíveis de atributos; o SHAP calcula isso de forma exata e rápida para
árvores (Lundberg e Lee, 2017). Em produção o sistema usa a **oclusão**, uma aproximação mais
barata (troca um sinal pela mediana normal e mede a queda), e confere offline contra o SHAP
exato — essa é uma razão de o RF, por ser de árvores, ser conveniente.

---

## Apêndice B — Como cada algoritmo funciona por dentro

**Regressão logística.** `p = σ(w·x + b)`, com `σ(z) = 1 / (1 + e^−z)`. Aprende um peso por
atributo; a fronteira de decisão é linear. `C` controla a regularização (menor C = pesos
menores). Serve de piso: o que um modelo linear consegue.

**Árvore de decisão.** Divide os dados por perguntas do tipo "TP3 < 8,2 bar?", escolhendo a
cada nó a divisão que mais "purifica" as classes. Sozinha, sobreajusta.

**Random Forest (Breiman, 2001).** Muitas árvores (200), cada uma treinada numa amostra
*bootstrap* das linhas e considerando, a cada divisão, só um subconjunto aleatório dos atributos
(`max_features = sqrt` → ~8 dos 68). A média das árvores reduz a variância (*bagging*).
`max_depth = 20` limita a profundidade.

**XGBoost (Chen e Guestrin, 2016).** *Gradient boosting*: as árvores são construídas **em
sequência**, cada uma corrigindo os erros (o gradiente da perda) das anteriores. `learning_rate`
encolhe a contribuição de cada árvore; `subsample` e `colsample_bytree` sorteiam linhas e
colunas; o método por **histogramas** agrupa os valores em faixas para acelerar o treino.

**Rede neural — peças comuns.**
- Neurônio: soma ponderada + **função de ativação** (ReLU = max(0, z); GELU = versão suave).
- **BatchNorm**: normaliza as ativações de cada lote → treino mais estável.
- **Dropout**: desliga neurônios ao acaso no treino (0,2–0,3) → menos sobreajuste.
- **Perda**: entropia cruzada binária com **peso da classe de falha** (`pos_weight`), que faz
  errar uma falha custar mais.
- **Retropropagação + AdamW**: ajusta os pesos pelo gradiente; o AdamW aplica o decaimento de
  pesos (10⁻⁴) separado da atualização.
- **Agendador por cosseno**: a taxa de aprendizado cai suavemente ao longo das épocas.
- **Época**: uma passada por todo o treino; **lote**: 512 janelas (4.096 linhas no MLP).

**MLP.** Camadas densas 256 → 128 → 64 → saída, sobre os 68 atributos. Não "vê" tempo: depende
dos atributos de janela.

**TCN (Bai, Kolter e Koltun, 2018).** Convoluções 1D **causais** (cada saída só usa leituras do
passado) e **dilatadas** (1, 2, 4, 8, 16, 32): o campo receptivo cresce exponencialmente com a
profundidade (no código, 253 amostras com núcleo 3), cobrindo a janela inteira de 60 leituras.

**LSTM e BiLSTM (Hochreiter e Schmidhuber, 1997; Schuster e Paliwal, 1997).** Rede recorrente
com uma célula de memória e **portões** (esquecer, entrada, saída) que decidem o que guardar ao
percorrer a sequência. A **BiLSTM** percorre a janela nos dois sentidos — mas só **dentro** da
janela, que contém apenas leituras já disponíveis; não usa informação do futuro.

**PatchTST (Nie *et al.*, 2023).** Transformer (Vaswani *et al.*, 2017) para séries temporais:
corta a janela de 60 leituras em *patches* de 12 com passo 6 (→ 9 patches), projeta cada um em
64 dimensões e aplica **autoatenção** — `atenção(Q, K, V) = softmax(Q·Kᵀ / √d) · V` —, em que
cada patch "olha" para os outros e pondera os mais relevantes. 3 camadas, 4 cabeças.

**Autoencoder (Goodfellow, Bengio e Courville, 2016).** Codificador comprime a janela (60 × 10
→ 8 × 128) e o decodificador a reconstrói. Treinado só com operação normal, reconstrói bem o
normal e mal o anormal: o **erro de reconstrução (MSE)** vira escore de anomalia.

**CUSUM (Page, 1954)** — bilateral, sobre o sinal padronizado `z`:
```
S⁺ = max(0, S⁺ + z − k)      S⁻ = max(0, S⁻ − z − k)      alarme quando a estatística passa do limiar
```
Acumula desvios pequenos e persistentes; `k` (0,5 ou 1,0) é a folga que ignora ruído.

**EWMA (Roberts, 1959)**:
```
e = λ·z + (1 − λ)·e          escore = |e|          λ ∈ {0,01; 0,1}
```
Média que dá peso decrescente ao passado. Nos dois, `z` é a média móvel de 10 min de um sinal
(Motor_current, Oil_temperature, TP2, ou o "OU" de corrente e temperatura do óleo), padronizada
por uma referência saudável fixa do treino ou móvel de 7 dias.

**Gêmeo físico.** Modelo físico simplificado do compressor (enchimento do reservatório e ciclo de
trabalho), calibrado **sem rótulos** nas semanas saudáveis do próprio equipamento; o alarme vem
do resíduo entre o esperado e o observado. Não precisa de exemplos de falha.

**Sobrevivência com tempo de falha acelerado (AFT).** Modela o **tempo** até o evento,
assumindo que os atributos aceleram ou retardam o "relógio" da falha; implementado com XGBoost.
O **referencial de renovação** usa só o tempo desde a última falha.

---

## Apêndice C — Conceitos de software e infraestrutura

| Conceito | O que é (no contexto do projeto) |
|---|---|
| **Monorrepositório** | Várias aplicações num único repositório Git, cada uma com dependências e imagem próprias. |
| **Clean Architecture (camadas)** | Separar entrada/saída (rotas) das regras de negócio (serviços) e da persistência (modelos), para testar e trocar peças isoladamente. |
| **REST / HTTP** | Rotas como `POST /predict/` e `GET /v1/events`; dados em JSON. |
| **ASGI, async/await** | O FastAPI roda sobre ASGI (Uvicorn): uma só thread atende muitas conexões abertas (SSE, WebSocket) porque cada uma "espera" sem bloquear. |
| **SSE (Server-Sent Events)** | Conexão HTTP que fica aberta e recebe eventos do servidor; unidirecional; reconexão nativa. Usado na telemetria e no *streaming* do plano. |
| **WebSocket** | Canal bidirecional persistente; usado nos alertas (`ack`, `ping`/`pong`). |
| **Pydantic / DTO** | Classes que validam e documentam os dados de entrada e saída. |
| **ORM e migrações** | SQLAlchemy mapeia tabelas em classes; o Alembic versiona o esquema (0001…0009). |
| **Hipertabela e agregado contínuo (TimescaleDB)** | Tabela particionada por tempo (blocos de 1 dia) e consultas agregadas pré-calculadas e atualizadas automaticamente; compressão de blocos antigos. |
| **Broker, fila, worker (Celery + Redis)** | O servidor publica uma tarefa na fila (Redis); um processo separado (*worker*) a executa. Desacopla tarefas lentas (Telegram, e-mail). |
| **Cache-aside** | A aplicação consulta o cache; se não tiver, calcula e grava (validade de 60 s). |
| **MQTT** | Protocolo publicar/assinar leve para IoT; QoS 1 = entrega pelo menos uma vez. |
| **OPC UA (IEC 62541)** | Padrão industrial de comunicação com modelo de objetos e variáveis tipadas. |
| **Docker / Compose** | Contêiner = processo isolado com seu próprio sistema de arquivos; o Compose sobe os 16 serviços e a rede interna. |
| **Proxy reverso (Nginx)** | Recebe todo o tráfego externo e repassa para o serviço certo; centraliza cabeçalhos de segurança e timeouts. |
| **ONNX / ONNX Runtime / opset** | Formato aberto que representa o modelo como um grafo de operações; o *opset* é a versão do conjunto de operações; o runtime executa o grafo sem a biblioteca de treino. |
| **Cartão do modelo (model card)** | JSON que documenta como o modelo foi treinado, validado, calibrado e como deve ser servido. |
| **MLflow (registro, aliases)** | Catálogo de versões de modelos com apelidos *champion* / *challenger*. |
| **DVC** | Versiona os dados e o pipeline como o Git versiona código; o arquivo grande fica num remoto (MinIO/S3). |
| **Modo sombra / canário** | Rodar o candidato em paralelo sem efeito / ligar o candidato só para uma fração dos ativos. |
| **Troca a quente (hot-swap)** | Trocar o modelo sem reiniciar o servidor. |
| **LLM local (Ollama)** | Servidor que executa modelos de linguagem na própria máquina; "3B" = 3 bilhões de parâmetros. |
| **MCP** | Protocolo aberto (Anthropic, 2024) que padroniza como um cliente de LLM descobre e chama **ferramentas** e lê **recursos** de um servidor; aqui, o servidor expõe a ferramenta de busca nos manuais, via *streamable-http*. |
| **Server Components × Client Components (Next.js)** | Componentes renderizados no servidor (sem JavaScript no navegador) × componentes interativos no navegador (gráficos, streaming, alertas). |
| **Hooks (React)** | Funções como `useSSE` e `useAlertWebSocket` que encapsulam estado e efeitos (conexão, reconexão). |
| **JWT / HS256** | Token assinado que carrega usuário, perfil e validade; HS256 = assinatura HMAC com SHA-256. |
| **Argon2id** | Função de hash de senha resistente a força bruta (custa memória e tempo). |
| **Trilha encadeada por hash** | Cada registro guarda o SHA-256 do anterior; alterar um quebra a cadeia (mesma ideia de um *blockchain*, sem consenso distribuído). |
| **Observabilidade** | Métricas (Prometheus), painéis (Grafana), rastros distribuídos (OpenTelemetry → Jaeger: cada requisição vira um rastro e cada chamada externa um trecho). |
| **CI (GitHub Actions)** | A cada push roda auditoria, análise estática, testes, mutação, E2E e portões de qualidade. |
| **Cobertura × teste de mutação** | Cobertura = quanto do código os testes executam; mutação (mutmut) = altera o código de propósito e verifica se algum teste falha (mede se os testes **verificam** algo). |
| **pip-audit, pnpm audit, CVE** | Comparam as dependências com bases de vulnerabilidades conhecidas (CVE). |
| **OWASP ZAP (passivo × ativo)** | Passivo: só observa respostas (cabeçalhos, exposição). Ativo: injeta ataques — não usado porque o SSE nunca fecha a conexão. |
| **Lighthouse / TTI** | Mede o desempenho do painel; TTI = tempo até a página ficar interativa. |
| **Acessibilidade (axe)** | Verificação automática de regras de acessibilidade (WCAG). |

---

## Apêndice D — Trabalhos correlatos (cap. 3 da monografia)

| Trabalho | O que fez | Como o TCC se relaciona |
|---|---|---|
| Guidotti, Pandolfo e Pulina (2025) | Revisão sistemática de 216 estudos (2019–2024) de aprendizado supervisionado para manutenção na Indústria 4.0; dados reais raramente são públicos. | Contextualiza o uso de ML e de dados reais **públicos**; não é usado como prova de superioridade de algoritmos. |
| Abreu (2023) | Comparação de técnicas de ML e engenharia de atributos para previsão de parada de equipamentos. | Inspira a engenharia de atributos (médias móveis, desvios, extremos, defasagens, taxas). |
| Pereira (2023) | ML sobre séries temporais para degradação de disjuntores de alta tensão. | Abordagem análoga em outro equipamento; o TCC se limita à detecção, não à degradação. |
| Peng *et al.* (2022) | Diagnóstico em máquinas rotativas com fusão de dados e redes residuais profundas; fusão supera sensor único. | Justifica combinar múltiplos sinais; o TCC acrescenta modelos sequenciais. |
| Bauler *et al.* (2023, COBEM) | Compara análise de vibração clássica (passa-banda, envelope de Hilbert) com SVM, regressão logística e RF em rolamentos. | Princípio de comparar com técnicas clássicas → CUSUM e EWMA. |
| Davari *et al.* (2021) | Publica o MetroPT-3 no UCI (fev–ago/2020, 4 vazamentos de ar, rótulos de relatórios). | Fonte de treino, avaliação e simulação. |
| Veloso *et al.* (2022a, b, c) | MetroPT e MetroPT2 (Zenodo) e artigo descritivo (*Scientific Data*). | Treino/validação (MetroPT) e teste externo (MetroPT2). |
| Jakobs, Veloso e Gama (2025) | Regras interpretáveis online prevendo as falhas do MetroPT2 com 3 sensores (segundo o resumo). | Indício de que detectores simples são competitivos — coerente com o EWMA. |
| **Soyhan e Can (2025)** | RF, Isolation Forest e LOF no MetroPT-3: RF com 99,92% de acurácia. | O alvo **não é** a falha documentada, e sim o estado do sinal `Pressure_switch` (0,86% dos registros), previsto a partir dos demais sinais; divisão 80/20 com semente 42 sem indicação de ordem temporal; os próprios autores reconhecem detecção ruim de anomalias. |
| **Akshitha Mary *et al.* (2025)** | Autoencoder com LSTM no MetroPT-3. | Contraponto honesto: o AE isolado tem acurácia 0,9898 com **revocação 0,0031** (ilusão da acurácia). Há incongruência numérica: a linha da combinação implicaria prevalência de ~99%. |
| **Nair *et al.* (2024)** | *Preprint* (Research Square) com acurácias de 99,4% a 99,83% (LSTM, BiLSTM, híbrido, RF). | Acurácia como destaque, sem F1, sem descrição da divisão nem do desbalanceamento; com 4 falhas em 1,5 milhão de registros, >99% é alcançável sem detectar falhas. |
| Anthropic (2024) — MCP | Protocolo aberto para conectar LLMs a ferramentas e dados externos. | Base da consulta aos manuais. |
| Lewis *et al.* (2020) — RAG | LLM responde a partir de trechos recuperados, com indicação de origem. | Base da geração do plano. Nem o MCP nem o RAG tratam do que fazer quando **não há contexto** → o TCC acrescenta o limiar e as barreiras. |

**Lacuna que o TCC ocupa:** entre os trabalhos examinados, nenhum integra detecção de falhas e
suporte ao diagnóstico, nenhum usa RAG/MCP no MetroPT-3 e nenhum dos estudos sobre o MetroPT-3
descreve separação temporal nem métricas por evento. A monografia ressalva que isso vale para
os trabalhos selecionados, não para uma revisão exaustiva, e que **não afirma** que os modelos
dos outros autores sejam piores — só que os números não são comparáveis.

---

## Apêndice E — Normas e indicadores citados

| Item | O que é | Onde aparece |
|---|---|---|
| **ISO 14224** | Taxonomia para coleta de dados de confiabilidade e manutenção de equipamentos. | Campos da tabela `assets`. |
| **IEC 62443** | Família de normas de segurança cibernética para automação industrial (controle de acesso por papéis). | Inspira a autenticação por perfis. |
| **IEC 62541** | Norma do OPC UA. | Ingestão industrial. |
| **MTBF** | Tempo médio entre falhas = horas observadas / nº de falhas confirmadas. | Página de histórico. |
| **MTTR** | Tempo médio de reparo. | Página de histórico. |
| **Disponibilidade** | MTBF / (MTBF + MTTR). | Página de histórico. |
| **OEE** | Eficácia global do equipamento (disponibilidade × desempenho × qualidade). | **Não exibido**: exige dados de produção que o sistema não tem. |

MTBF, MTTR e disponibilidade usam **só ordens de serviço fechadas por pessoas**, nunca alarmes brutos.

---

## Apêndice F — Situação dos objetivos específicos (Quadro 6)

| Objetivo específico | Situação | O que sustenta |
|---|---|---|
| Reproduzir a ingestão contínua dos três conjuntos | **Cumprido** | Simulador com modos e 6 cenários reais dos 3 conjuntos. |
| Treinar e comparar os algoritmos e referenciais sem vazamento | **Cumprido, sem vencedor estatístico** | 1,0 a 4,0 de 6 falhas; nenhum supera o campeão (menor p = 0,094); ranking depende das escolhas. |
| Verificar a generalização em equipamento diferente | **Cumprido em parte** | Ar inédito: 8 de 8 detectores. Óleo inédito: 4 de 7 modelos servidos; 0 sem exemplo de óleo. Transferência direta falha. |
| Desenvolver painel em tempo real com alertas via WebSocket | **Cumprido como protótipo** | 30 de 42 combinações na reprodução ao vivo; RNF atendidos, exceto tempo do CI e TTI. |
| Consulta automatizada via MCP com controle de respostas sem fundamento | **Cumprido como protótipo, utilidade limitada** | Nunca gerou procedimento sem resposta, ao custo de abster-se em 94–96%; não identifica o tipo de falha. |

---

*Documento elaborado a partir da monografia final e dos relatórios do repositório. Em caso de
divergência, prevalece a monografia — exceto nos pontos marcados em que o código mudou depois do
congelamento dos resultados.*
