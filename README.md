# PredictIQ — Detecção de Falhas em Compressores de Ar Metroferroviários

> **TCC · Engenharia da Computação · Centro Universitário Facens · 2026**
>
> *Detecção de falhas em compressores de ar metroferroviários por monitoramento de condição e
> assistente de consulta documental (RAG): um estudo com os conjuntos MetroPT-3, MetroPT e MetroPT2*
>
> Lucas de Moraes Silveira · Raphael Nobuyuki Haga Okuyama · Ronaldo Simeone Antonio —
> Orientador: Prof. Marco Antonio Montebello Junior

Plataforma full-stack de **monitoramento de condição** da unidade de produção de ar (APU) de
trens do metrô do Porto: ingere leituras de sensores (simulador, MQTT ou OPC UA), detecta falhas
em tempo real com modelos ONNX avaliados **sem vazamento de dados**, emite alertas por WebSocket,
Telegram e e-mail, registra eventos e ordens de serviço, e aciona um **assistente de manutenção**
que consulta manuais técnicos via **MCP** (*Model Context Protocol*) e gera o plano de reparo com
um LLM **local** (Llama 3.2 3B no Ollama) — abstendo-se quando não encontra contexto confiável.

> 📘 **Quer entender o TCC inteiro?** Leia o **[Guia Completo do TCC](GUIA_COMPLETO_TCC.md)**:
> problema, dados, arquitetura, linguagens e onde cada uma é usada, cada método e por que foi
> escolhido, walk-through de ponta a ponta, resultados, limitações e perguntas da banca.

### Resultados em uma tabela

| Pergunta | Resposta (protocolo sem vazamento, resultados congelados em 22/10/2026) |
|---|---|
| Detecta falhas? | **Sim, em andamento**: 1 a 3 das 6 falhas de teste por modelo (4 no EWMA), 0,26–1,04 alarme falso/dia. O vazamento de ar de um trem **inédito** (MetroPT2) foi detectado pelos 8 detectores, ~30–40 min antes do alarme de baixa pressão do próprio trem. |
| Antecipa (≥ 2 h)? Estima o tempo até a falha? Identifica o tipo de falha? | **Não**, nos três casos — e o trabalho mostra por quê. |
| Algum modelo é estatisticamente melhor? | **Não** (Wilcoxon pareado, menor p = 0,094). O Random Forest segue campeão pela regra RN-05 e por ter a maior PR-AUC (0,436) e ROC-AUC (0,830). |
| Por que a literatura fala em 99%? | O **protocolo decide o resultado**: o mesmo Random Forest vai de PR-AUC **0,9992** (divisão aleatória) a **0,436** (validação temporal purgada). Nenhum modelo supera a acurácia de 0,978 de quem sempre responde "normal". |
| E o assistente? | Mecanismo **seguro** de consulta: em produção nunca gerou procedimento para pergunta sem resposta e bloqueou os 4 ataques ensaiados, mas se absteve em 94–96% das perguntas (corpus sem o manual real da APU). |

---

## Sumário

0. [Guia Completo do TCC](GUIA_COMPLETO_TCC.md) *(documento à parte)*
1. [Visão Geral](#1-visão-geral)
2. [Stack Tecnológica](#2-stack-tecnológica)
3. [Arquitetura do Monorepo](#3-arquitetura-do-monorepo)
4. [Fluxo de Dados em Tempo Real](#4-fluxo-de-dados-em-tempo-real)
5. [Modelos de Machine Learning](#5-modelos-de-machine-learning)
6. [Pré-requisitos](#6-pré-requisitos)
7. [Variáveis de Ambiente](#7-variáveis-de-ambiente)
8. [Como Rodar (Docker Compose)](#8-como-rodar-docker-compose)
9. [Banco de Dados & Migrations](#9-banco-de-dados--migrations)
10. [Endpoints da API](#10-endpoints-da-api)
11. [Frontend — Dashboard de Frota](#11-frontend--dashboard-de-frota)
12. [Pipeline de Machine Learning](#12-pipeline-de-machine-learning)
13. [MLOps com MLflow](#13-mlops-com-mlflow)
14. [Testes](#14-testes)
15. [Demo do Simulador](#15-demo-do-simulador)
16. [Troubleshooting](#16-troubleshooting)
17. [Segurança](#17-segurança-rnf-62--rnf-63)
18. [Autores & Licença](#18-autores--licença)

> **Avaliação científica.** Protocolo temporal sem vazamento, métricas por evento, incerteza,
> XAI, RAG avaliado (benchmark + ablação + red-team) e os requisitos RF-28…RF-38,
> RNF-78…RNF-85 e RN-01…RN-05, com status e evidência, em
> [`docs/pesquisa/requisitos-doutorado.md`](docs/pesquisa/requisitos-doutorado.md).
> Resultados: [`docs/model_evaluation_leakfree.md`](docs/model_evaluation_leakfree.md)
> (todos os modelos sem vazamento, matrizes de confusão fora do tempo),
> [`docs/statistical_baselines.md`](docs/statistical_baselines.md) (CUSUM/EWMA),
> [`docs/metropt2_unseen_failures.md`](docs/metropt2_unseen_failures.md) (equipamento inédito),
> [`docs/anticipation_study.md`](docs/anticipation_study.md) (antecipação com controle de acaso),
> [`docs/cross_dataset_evaluation.md`](docs/cross_dataset_evaluation.md),
> [`docs/label_audit.md`](docs/label_audit.md) (auditoria pré-registrada dos rótulos),
> [`docs/rag_benchmark.md`](docs/rag_benchmark.md), [`docs/rag_diagnosis_benchmark.md`](docs/rag_diagnosis_benchmark.md),
> [`docs/datasets.md`](docs/datasets.md) e [`docs/results_freeze.md`](docs/results_freeze.md)
> (congelamento + SHA-256). Reproduzir tudo: `bash scripts/reproduce-thesis.sh`.
>
> **Operação.** Telemetria por MQTT ou OPC UA (`TELEMETRY_TRANSPORT`), série de predições em
> hypertable TimescaleDB (migração 0009, opcional), painel Grafana `predictiq-reliability`,
> eventos, telemetria e modo sombra.

---

## 1. Visão Geral

O **PredictIQ** é o protótipo do TCC: um sistema de **detecção de falhas** (monitoramento de
condição) para o compressor de ar dos trens do metrô do Porto. Usa três conjuntos públicos da
mesma família — **MetroPT-3** (UCI, 2020) e **MetroPT** (Zenodo, 2022) para treino e validação
progressiva, e **MetroPT2** (Zenodo, 2022, outro trem) **reservado só para teste externo** —, com
9 falhas reais documentadas (vazamentos de ar, vazamentos de óleo e falha do secador).

Quatro aplicações em um monorepo, orquestradas pelo Docker Compose (16 serviços):

| Aplicação | Papel |
|---|---|
| `apps/ml` | Ingestão e harmonização dos 3 conjuntos (10 sinais comuns, 10 s), 68 atributos causais por segmento, **protocolo aninhado sem vazamento** (walk-forward purgado × LOFO interno, Platt, limiar de custo), 8 modelos + CUSUM/EWMA, análises complementares, exportação ONNX com paridade, cartões de modelo, registro no MLflow. |
| `apps/backend` | API FastAPI em camadas (`routers/` → `services/` → `models/`): simulador com 6 cenários reais, ingestão MQTT/OPC UA, inferência contínua, escala de risco, episódios (RN-03), causa raiz por oclusão, alertas, notificações (Celery), deriva (PSI), auth JWT/Argon2id, trilha de auditoria encadeada. |
| `apps/frontend` | Painel Next.js 16 (TypeScript estrito): frota, monitoramento do ativo (SSE @ 1 Hz), simulação, histórico/relatórios, configurações, assistente com plano em *streaming*; temas claro/escuro e layout móvel. |
| `apps/mcp-server` | Servidor MCP (`search_maintenance_manual`), indexação incremental dos manuais em PDF e repositório vetorial local (SQLite + NumPy, embeddings MiniLM multilíngue, cosseno ≥ 0,6). |

**Diferenciais técnicos**:

- **Avaliação sem vazamento** — cada número é medido em uma falha que o modelo não conhecia;
  hiperparâmetros, calibração e limiar são escolhidos só no treino; regras RN-01…RN-05 fixadas
  antes dos resultados; resultados congelados com SHA-256.
- **7 modelos servidos via ONNX Runtime** (geração `*_v3`): Random Forest (*champion*), XGBoost
  (*challenger* em sombra), MLP, TCN, BiLSTM, PatchTST e Autoencoder Conv1D não-supervisionado.
- **Hot-swap atômico** (`PUT /models/active`) sem reiniciar — carga fora do lock, troca sob
  `asyncio.Lock`; modo sombra e grupo canário determinístico.
- **Escala de risco única** relativa ao limiar calibrado de cada modelo (risco 0,65 = decisão do
  modelo), espelhada no painel.
- **Assistente RAG via MCP com abstenção** e barreiras determinísticas contra injeção de
  instruções e procedimentos inseguros; LLM 100% local.
- **Simulador honesto** — 6 cenários reais com selo *"Vista no treino · demonstração"* ou
  *"Inédita · teste honesto"*.
- **Reverse proxy Nginx** configurado para SSE/WebSocket com `proxy_read_timeout 3600s`.

---

## 2. Stack Tecnológica

Versões conforme a monografia (Tabelas 5 a 9). Onde e por que cada linguagem é usada:
[Guia Completo, §6](GUIA_COMPLETO_TCC.md#6-linguagens-e-tecnologias--onde-e-por-quê).

| Camada | Tecnologia | Versão | Responsabilidade |
|---|---|---|---|
| **Frontend** | Next.js (App Router) | 16.3.4 | Páginas, Server/Client Components |
| | React | 19.2.4 | UI |
| | TypeScript | 5.x (strict) | Tipagem estática |
| | Tailwind CSS + shadcn/ui + Radix UI | 4.x / 4.2 / 1.4.3 | Estilo por variáveis de tema e componentes acessíveis |
| | Recharts / react-markdown / dayjs | 3.8 / 9.1 / 1.11 | Gráficos, plano em Markdown seguro, datas |
| | pnpm | via Corepack | Gerenciador de pacotes |
| | Vitest + Testing Library + jest-axe | 4.1 / 16.3 / 11.0 | Unit, hooks, acessibilidade |
| | Playwright + MSW / Storybook / Lighthouse | 1.59 + 2.13 / 10.6 / 13.5 | E2E, componentes isolados, desempenho |
| **Backend** | Python | 3.11 (`python:3.11-slim`) | Linguagem da API e do MCP |
| | FastAPI / Starlette / Uvicorn | 0.141.1 / 1.6.0 / 0.34.0 | HTTP, SSE, WebSocket, ASGI |
| | Pydantic v2 + pydantic-settings | 2.12 / 2.9 | DTOs e configuração |
| | SQLAlchemy (async) / asyncpg / Alembic | 2.0.40 / 0.30 / 1.18 | ORM, driver, 9 migrações |
| | ONNX Runtime | ≥ 1.18 | Execução de todos os modelos servidos |
| | Celery + Redis | 5.4 / 7 | Fila de notificações, deriva agendada, cache de inferência |
| | aiomqtt / asyncua | 2.4 / 1.1.5 | Ingestão industrial MQTT e OPC UA |
| | PyJWT / argon2-cffi | 2.14 / 25.1 | Tokens JWT e hash de senhas |
| | structlog / slowapi / httpx | 25.3 / 0.1.9 / 0.28 | Logs JSON sanitizados, rate limit, cliente HTTP |
| | prometheus-client / OpenTelemetry | 0.26 / 1.44 | Métricas e rastros |
| **Banco** | PostgreSQL + TimescaleDB | 15 / 2.17.2 | Dados relacionais e hipertabela de predições |
| **ML / Treino** | Python | 3.12.10 | Pipeline de treino e avaliação |
| | NumPy / pandas / PyArrow / SciPy | 1.26 / 2.3 / 20.0 / 1.17 | Dados, Parquet, Wilcoxon/Friedman |
| | scikit-learn / XGBoost | 1.8.0 / 3.2.0 | Regressão logística, RF, GBM |
| | PyTorch + Lightning | ≥ 2.3 | MLP, TCN, BiLSTM, PatchTST, Autoencoder |
| | skl2onnx / onnxmltools / ONNX | ≥ 1.17 / ≥ 1.12 / ≥ 1.16 | Exportação com verificação de paridade |
| | SHAP / CodeCarbon | 0.49 / 3.3.1 | Conferência da explicação; energia |
| | imbalanced-learn / Optuna | 0.14 / ≥ 3.6 | **Só a geração anterior (arquivada)** |
| **MLOps** | MLflow / DVC + MinIO | ≥ 2.14 / ≥ 3.67 | Registro *champion/challenger*; versionamento dos dados |
| **IA local** | MCP SDK oficial | 2.2.0 | Servidor e cliente MCP (*streamable-http*) |
| | sentence-transformers + MiniLM-L12-v2 | 6.0.1 | Embeddings multilíngues de 384 dimensões |
| | pypdf / SQLite + NumPy | 6.18 / — | Extração dos manuais; repositório vetorial |
| | Ollama + Llama 3.2 3B (Qwen2.5 3B na ablação) | — | Geração local do plano de manutenção |
| **Infra** | Docker + Compose | 24.x / v2 | Orquestração dos 16 serviços |
| | Nginx | 1.25-alpine | Reverse proxy, SSE/WS, cabeçalhos de segurança |
| | Eclipse Mosquitto | 2.0.20 | Broker MQTT |
| | Prometheus / cAdvisor / Grafana / Jaeger | 3.0.1 / 0.49.1 / 11.4 / 1.62 | Observabilidade |
| | GitHub Actions / pip-audit / pnpm audit / OWASP ZAP | — | CI, auditoria de dependências, varredura passiva |

---

## 3. Arquitetura do Monorepo

```
projeto-tcc/
├── apps/
│   ├── ml/                         # Python 3.12 — dados, treino, avaliação
│   │   ├── src/
│   │   │   ├── ingest_metropt.py / ingest_metropt2022.py / ingest_metropt2.py
│   │   │   ├── preprocessing.py            # MetroPTPreprocessor (68 atributos, causal por segmento)
│   │   │   ├── nested_protocol.py / evaluate_nested.py / temporal_validation.py
│   │   │   ├── event_metrics.py / classification_metrics.py / stat_tests.py / promotion_gate.py
│   │   │   ├── statistical_baselines.py    # CUSUM / EWMA
│   │   │   ├── models/                     # TCN, BiLSTM, PatchTST, Autoencoder
│   │   │   ├── evaluate_metropt2.py / evaluate_anticipation.py / evaluate_rul.py
│   │   │   ├── evaluate_sensitivity.py / evaluate_cross_dataset.py / digital_twin.py
│   │   │   ├── audit_labels.py             # auditoria pré-registrada dos rótulos
│   │   │   ├── train_production.py         # gera os 7 modelos *_v3
│   │   │   └── register_models.py          # MLflow champion / challenger
│   │   ├── models/                         # *_v3.onnx, *_v3_card.json, eval_*.json, legacy/
│   │   ├── notebooks/01_eda_metropt.ipynb
│   │   ├── dvc.yaml                        # pipeline versionado (remoto MinIO)
│   │   └── tests/
│   │
│   ├── backend/                    # Python 3.11 — FastAPI (Clean Architecture)
│   │   ├── alembic/versions/               # 0001…0009 (predictions … timescale)
│   │   ├── src/
│   │   │   ├── main.py                     # create_app() + lifespan (modelo, simulador, pipeline)
│   │   │   ├── core/                       # config, database, auth, security, risk, metrics,
│   │   │   │                               # tracing, timescale, celery_app, ws_manager, log_sanitizer
│   │   │   ├── routers/                    # health, predict, predictions, models, stream, simulator,
│   │   │   │                               # alerts_ws, maintenance, settings, monitoring, history,
│   │   │   │                               # auth, observability
│   │   │   ├── services/                   # model_registry, onnx_*_adapter, inference_pipeline,
│   │   │   │                               # sensor_stream_service, simulator, failure_scenarios,
│   │   │   │                               # fleet_service, mqtt/opcua_telemetry, event_tracker,
│   │   │   │                               # failure_event_service, root_cause_service, shadow_service,
│   │   │   │                               # maintenance_suggestion_service, mcp_client, ollama_client,
│   │   │   │                               # grounding, safety_guard, notificações, drift_monitor…
│   │   │   ├── tasks/                      # notification_tasks, drift_tasks (Celery)
│   │   │   ├── models/ / schemas/          # ORM SQLAlchemy / DTOs Pydantic v2
│   │   └── tests/                          # pytest + SQLite em memória
│   │
│   ├── frontend/                   # TypeScript — Next.js 16 (App Router)
│   │   ├── app/                            # page.tsx (frota), sensors/, history/, settings/, login/
│   │   ├── components/                     # dashboard/, sensor-monitor/, simulation-panel/,
│   │   │                                   # maintenance-assistant/, history/, alert-*/, ui/ (shadcn)
│   │   ├── hooks/                          # use-sse, use-alert-websocket, use-maintenance-stream,
│   │   │                                   # use-sensor-data, use-history-data, use-active-threshold…
│   │   ├── lib/                            # api-client, risk-thresholds, maintenance-stream, auth…
│   │   ├── mocks/ · __tests__/ · e2e/      # MSW, Vitest, Playwright
│   │   └── app/globals.css                 # variáveis de tema (claro/escuro)
│   │
│   └── mcp-server/                 # Python 3.11 — MCP + RAG
│       ├── server.py                       # ferramenta search_maintenance_manual
│       ├── semantic_search.py              # cosseno ≥ 0,6, top-5
│       ├── vector_store.py                 # SQLite + NumPy (substituiu o ChromaDB)
│       ├── index_manuals.py                # pypdf → trechos 1.000/150 → embeddings
│       └── CORPUS-CURATION.md
│
├── infra/                          # nginx/, mosquitto/, prometheus/, grafana/
├── scripts/                        # reproduce-thesis.sh, write_manifest.py
├── docs/                           # relatórios de cada experimento, figuras-tcc/, pesquisa/
├── .github/workflows/ci.yml        # 11 tarefas: auditoria, lint, testes, mutação, E2E, carga
├── docker-compose.yml              # 16 serviços
├── GUIA_COMPLETO_TCC.md            # explicação completa do TCC
├── DOCUMENTACAO_ARQUITETURAL_TCC.md
├── CLAUDE.md                       # diretrizes de código do projeto
└── README.md
```

---

## 4. Fluxo de Dados em Tempo Real

> Diagramas e documentação de SSE/WebSocket/Nginx abaixo atendem RNF-41.

### 4.1. Pipeline de dados — da origem ao broadcast

```
                   ┌─────────────────────────────────────┐
                   │   apps/ml/data/processed/           │
                   │      metropt3.parquet (~1.5M rows)  │
                   └────────────────┬────────────────────┘
                                    │ leitura única em memória
                                    ▼
                   ┌─────────────────────────────────────┐
                   │  SensorSimulator  (services/simulator.py) │
                   │  modes: NORMAL · DEGRADATION · FAILURE    │
                   └────────────────┬────────────────────┘
                                    │ 1 Hz
                                    ▼
                   ┌─────────────────────────────────────┐
                   │  SensorStreamService (broadcast)    │
                   │  asyncio.Queue por subscriber       │
                   └─────┬───────────────────────┬───────┘
                         │                       │
              (subscribe)│                       │(subscribe)
                         ▼                       ▼
        ┌────────────────────────┐     ┌────────────────────────────┐
        │ Router /stream/sensors │     │ InferencePipelineService   │
        │ (SSE — event-stream)   │     │  buffer (window=30)        │
        │                        │     │  → MetroPTPreprocessor     │
        │  → Frontend Next.js    │     │  → ModelService.predict()  │
        │  (useSensorData @1Hz)  │     │  → save_prediction (DB)    │
        └────────────────────────┘     │  → AlertService (P≥limiar)  │
                                       └──────────────┬─────────────┘
                                                      ▼
                                          ┌────────────────────────┐
                                          │   WebSocket /ws/alerts │
                                          │   → Frontend toast     │
                                          └────────────────────────┘
```

**Warmup**: nos primeiros 15 ticks o buffer ainda não tem amostras suficientes para as features rolling (std/ma/lag/roc/min/max). Nesse intervalo o pipeline cai para inferência **stateless** (`predict(request)`) — sem bloqueio de startup.

### 4.2. Diagrama arquitetural (Mermaid)

Topologia real de rede — quem conecta em quem, por qual proxy, e onde SSE/WS/DB participam. Extraído do código (`infra/nginx/nginx.conf`, `routers/stream.py`, `routers/alerts_ws.py`, `sensor_stream_service.py`, `ws_manager.py`, `inference_pipeline.py`), não de um design idealizado.

```mermaid
flowchart TB
    B["Browser<br/>Next.js Client Components<br/>useSSE · useAlertWebSocket"]
    N["Nginx :80<br/>infra/nginx/nginx.conf"]

    subgraph API["FastAPI — serviço api:8000 (root_path=/api)"]
        SR["GET /stream/sensors<br/>routers/stream.py (SSE)"]
        WR["WS /ws/alerts<br/>routers/alerts_ws.py"]
        SS["SensorStreamService<br/>broadcast loop @1Hz"]
        CM["ConnectionManager<br/>core/ws_manager.py"]
        IP["InferencePipelineService"]
        AS["AlertService"]
    end

    SIM["SensorSimulator<br/>replay metropt3.parquet"]
    DB[("PostgreSQL<br/>tabela predictions")]

    SIM -->|"1 Hz"| SS
    SS -->|subscribe| SR
    SS -->|subscribe| IP
    IP -->|"predict + save_prediction"| DB
    IP --> AS
    AS -->|"probability ≥ limiar calibrado do modelo"| CM
    CM --> WR

    B ==>|"① GET /api/stream/sensors<br/>Accept: text/event-stream"| N
    N ==>|"proxy_pass /stream/ (nginx remove /api)"| SR
    SR ==>|"event: sensor_reading (1x/s)"| N
    N ==>|"text/event-stream, sem buffering"| B

    B -.->|"② WS /ws/alerts<br/>Upgrade: websocket"| N
    N -.->|"proxy_pass, headers Upgrade/Connection"| WR
    WR -.->|"{type:alert} / {type:ping} 30s"| N
    N -.->|"frame WS"| B
```

**Leitura do diagrama:**

1. **Conexão do cliente** — o browser abre DUAS conexões persistentes e independentes: uma SSE (`GET /api/stream/sensors`, seta cheia ①) e uma WebSocket (`WS /ws/alerts`, seta pontilhada ②). Nenhuma depende da outra estar aberta.
2. **Onde a comunicação passa** — ambas atravessam o Nginx (`nginx.conf`), que decide o proxy por `location` (path-based), nunca indo direto do browser à API.
3. **Quem usa WebSocket** — só `/ws/alerts` (alertas). Full-duplex: servidor manda `alert`/`ping`, cliente manda `ack`/`pong`.
4. **Quem usa SSE** — só `/stream/sensors` (telemetria contínua). Unidirecional servidor→cliente.
5. **Direção dos eventos** — SSE é sempre servidor→browser; WS é bidirecional, mas o `alert` sempre nasce no servidor (nunca o cliente inicia um alerta).
6. **Onde ocorre o broadcast** — dois broadcasters distintos, sem relação um com o outro: `SensorStreamService._broadcast_loop` (1 fila `asyncio.Queue` por SSE subscriber) e `ConnectionManager.broadcast`/`broadcast_alert` (itera o `set` de WebSockets ativos). Cada um serve exatamente um dos dois canais.
7. **Onde o banco participa** — **só no caminho de inferência** (`InferencePipelineService.save_prediction`), nunca diretamente na entrega de SSE ou WS. Nem `GET /stream/sensors` nem `WS /ws/alerts` abrem sessão de banco por cliente conectado.
8. **Onde o Nginx atua** — único ponto de entrada externo (porta 80); decide por prefixo de path qual serviço upstream recebe cada request (`api` ou `frontend`), reescreve headers, e é responsável por manter a conexão aberta (buffering desligado, timeouts longos) — detalhado no §4.5.

### 4.3. SSE — `GET /api/stream/sensors`

#### Como funciona

| Aspecto | Valor real (código) |
|---|---|
| Endpoint | `GET /stream/sensors` (backend) → `GET /api/stream/sensors` (via Nginx) |
| Router | [`stream.py`](apps/backend/src/routers/stream.py) |
| Método de conexão | `EventSource` nativo do browser, via [`useSSE`](apps/frontend/hooks/use-sse.ts) |
| Formato do evento | `event: sensor_reading\ndata: {...12 sensores + timestamp + inference_latency_ms}\nid: <epoch_ms>\nretry: 3000\n\n` |
| Frequência | 1 evento/segundo — `BROADCAST_INTERVAL = 1.0` em [`sensor_stream_service.py`](apps/backend/src/services/sensor_stream_service.py) |
| Heartbeat/broadcast | Broadcast único e compartilhado (não é heartbeat de protocolo): `SensorStreamService._broadcast_loop` gera 1 leitura/s e faz `put_nowait` na fila de **cada** subscriber. Fila cheia (`_QUEUE_MAX_SIZE=10`) → cliente lento é evicted, não trava os demais. |
| Reconexão | Dupla camada: (a) `EventSource` nativo tenta reconectar sozinho (`retry: 3000` no evento); (b) [`useSSE.ts`](apps/frontend/hooks/use-sse.ts) trata `onerror` com backoff exponencial próprio (1s → 30s, jitter ±20%), criando uma **nova** instância de `EventSource` — as duas reconexões não competem porque `useSSE` fecha o `EventSource` antigo antes de recriar. |
| Timeout de leitura no servidor | `asyncio.wait_for(queue.get(), timeout=2.0)` — se não houver leitura em 2s, apenas verifica `is_disconnected()` e tenta de novo (não é um timeout de conexão). |
| Encerramento | Cliente fecha a aba/`EventSource.close()` → Starlette detecta e chama `aclose()` no generator → bloco `finally` roda `service.unsubscribe(queue)` — sem vazamento de fila. |

**Nota de arquitetura**: o broadcast é compartilhado com **um clock só** — um cliente que acabou de conectar pode esperar até ~1s pelo próximo tick antes do primeiro dado (não há "replay" do último valor ao conectar). Isso é intencional (cadência de 1Hz do produto), documentado também em [`locust_streaming.py`](locust_streaming.py) por afetar como medir latência de SSE (RNF-37, §14.5).

#### Diagrama de sequência — SSE

```mermaid
sequenceDiagram
    participant FE as Frontend (useSSE)
    participant NG as Nginx
    participant API as FastAPI (/stream/sensors)
    participant SS as SensorStreamService

    FE->>NG: GET /api/stream/sensors (Accept: text/event-stream)
    NG->>API: proxy_pass /stream/sensors (prefixo /api removido)
    API->>SS: subscribe() -> asyncio.Queue
    API-->>NG: 200 OK, Content-Type: text/event-stream
    NG-->>FE: 200 OK (headers passthrough, sem buffer)
    loop a cada 1s
        SS->>SS: SensorSimulator.generate_reading()
        SS->>API: put_nowait(reading) em cada fila
        API-->>NG: event: sensor_reading\ndata: {...}
        NG-->>FE: encaminhado (X-Accel-Buffering: no)
    end
    FE-->>API: aba fechada / EventSource.close()
    API->>SS: unsubscribe() [bloco finally]
    Note over FE,API: em erro de rede: EventSource nativo tenta<br/>reconectar (retry:3000) E useSSE.ts aplica<br/>backoff próprio (1s-30s, jitter) recriando o EventSource
```

#### Diagnóstico

```bash
# 1. API está saudável? (verifica também o Postgres)
curl -s http://localhost/api/health
# {"status":"ok","version":"1.0.0","database":{"connected":true,"latency_ms":1.3,"error":null}}

# 2. Containers de pé?
docker compose ps

# 3. Endpoint SSE acessível e emitindo? (Ctrl+C após alguns eventos)
curl -N http://localhost/api/stream/sensors

# 4. A conexão passa pelo Nginx corretamente? Compare direto na API...
docker compose exec nginx sh -c "apk add --no-cache curl >/dev/null 2>&1; curl -N http://api:8000/stream/sensors" | head -c 300
# ...com o caminho completo via Nginx:
curl -N http://localhost/api/stream/sensors | head -c 300
# Os dois devem ter o mesmo formato de evento (event:/data:/id:/retry:).

# 5. Eventos realmente chegando (contagem em N segundos)?
timeout 5 curl -N http://localhost/api/stream/sensors | grep -c "^event: sensor_reading"

# 6. Logs do broadcast/subscribers
docker compose logs api --tail=50 | grep -i sse
```

#### Problemas comuns

| Sintoma | Causas possíveis (reais, deste projeto) | Diagnóstico | Solução |
|---|---|---|---|
| SSE não conecta (erro de rede no browser) | `api` não está de pé; Nginx não está rodando; porta 80 ocupada | `docker compose ps`; `docker compose logs nginx` | `docker compose up -d nginx api` |
| Conexão fecha imediatamente | Simulador sem parquet gerado → `FileNotFoundError` no startup do pipeline (não afeta a rota SSE em si, mas o broadcast pode não ter dados) | `docker compose logs api \| grep -i simulator` | Gerar o parquet — ver §16 "`FileNotFoundError: Simulator parquet not found`" |
| Eventos não chegam (conexão abre, mas fica muda) | Buffer do subscriber saturado e cliente evicted silenciosamente (`_QUEUE_MAX_SIZE=10`); ou 0 subscribers ativos parando o `_broadcast_loop` (ele só reinicia no próximo `subscribe()`) | `docker compose logs api \| grep sse_slow_consumers_evicted` | Reconectar (novo `EventSource`); se persistir, checar CPU do container (`docker stats api`) |
| Funciona direto na API mas não via Nginx | `location /api/stream/` sem `X-Accel-Buffering: no` ou `chunked_transfer_encoding off` (nesta config eles existem — se removidos, o Nginx passa a bufferizar) | Comparar diagnóstico #4 acima | Restaurar os headers/directivas em `infra/nginx/nginx.conf` (ver §4.5) |
| Timeout / conexão cai após ~60s | Timeout padrão de proxy (60s) em vez do configurado | `curl -N` e cronometrar quando cai | Já mitigado nesta config: `proxy_read_timeout 3600s` no bloco `/api/stream/` — se voltar a acontecer, confirme que o `nginx.conf` ativo no container é o do repo (`docker compose exec nginx cat /etc/nginx/conf.d/*.conf` ou o `nginx.conf` principal) |
| Múltiplas conexões (várias abas) | Comportamento esperado — cada SSE subscriber tem sua própria fila; não há limite de conexões configurado no código | `docker compose logs api \| grep sse_subscribed` (contagem em `total=`) | N/A — validado até 100+ conexões simultâneas em `locust_streaming.py` (RNF-37, §14.5) |
| Browser não recebe eventos, mas `curl -N` funciona | Extensão de browser/DevTools bloqueando `EventSource`; ou `NEXT_PUBLIC_API_URL` mal configurada no frontend (ver §7) | Console do browser (erros de rede/CORS); `curl -N` como baseline de comparação | Corrigir `apps/frontend/.env.local` (`NEXT_PUBLIC_API_URL=/api`) e recarregar |
| Problemas de proxy buffering | `proxy_buffering` (default Nginx = on) não é desativado explicitamente no bloco `/api/stream/` — ele confia só em `chunked_transfer_encoding off` + `X-Accel-Buffering: no` | Ver diagnóstico #4; se o delay entre eventos parecer maior que 1s de forma consistente | **Observação, não corrigido nesta task** (fora do escopo alterar Nginx): adicionar `proxy_buffering off;` explicitamente no bloco seria mais robusto — ver "Known Issue" no final do documento |
| Problemas de headers | Cliente sem `Accept: text/event-stream` — o backend não valida isso, mas alguns proxies/CDNs intermediários poderiam | Inspecionar request headers no DevTools → Network | Garantir que `EventSource` (que já envia o header certo automaticamente) seja o método de conexão, não `fetch` manual sem esse header |
| CORS | Não aplicável neste fluxo — Nginx serve frontend e API no mesmo `http://localhost` (same-origin); `ALLOWED_ORIGINS` no backend é usado por `CORSMiddleware` só para chamadas REST fora desse domínio | — | — |
| Container/API indisponível | `api` crashou (ex.: modelo ativo com artefato ausente no startup) | `docker compose ps` (status `Exited`); `docker compose logs api` | Ver §16 "`POST /predict/` retorna 503" e "`ACTIVE_MODEL` ignorado" |

### 4.4. WebSocket — `WS /ws/alerts`

#### Como funciona

| Aspecto | Valor real (código) |
|---|---|
| Endpoint | `WS /ws/alerts` (backend) → `WS /ws/alerts` via Nginx (**sem** prefixo `/api` — bloco `location /ws/` dedicado, diferente do REST/SSE) |
| Router | [`alerts_ws.py`](apps/backend/src/routers/alerts_ws.py) |
| Gerenciador | [`ConnectionManager`](apps/backend/src/core/ws_manager.py) — singleton `manager`, registro em `set[WebSocket]` |
| Autenticação | **Nenhuma** — endpoint público, sem `Depends`/token. Não confundir com `X-Admin-Token` (usado só em `/models`, REST) |
| Conexão | Frontend: [`useAlertWebSocket`](apps/frontend/hooks/use-alert-websocket.ts) monta `ws://`/`wss://` a partir de `window.location` |
| Mensagens servidor→cliente | `{"type": "alert", "message_id", "probability", "predicted_class", "timestamp", "inference_latency_ms"}` (RF-14, quando `probability ≥ decision_threshold` do modelo que pontuou — campo `decision_threshold` no próprio frame; sem limiar, `> 0.70`) e `{"type": "ping"}` (heartbeat, a cada 30s) |
| Mensagens cliente→servidor | `{"type": "ack", "message_id"}` (confirmação de entrega) e `{"type": "pong"}` (resposta ao heartbeat) |
| Desconexão | Qualquer fechamento (limpo ou abrupto) cai no bloco `finally` de `alerts_ws.py` → `ws_manager.disconnect()` — sem vazamento de referência |
| Reconexão | [`useAlertWebSocket.ts`](apps/frontend/hooks/use-alert-websocket.ts) — mesmo padrão do SSE: backoff exponencial 1s→30s, jitter ±20% |

**Nota de arquitetura**: o heartbeat (`_heartbeat_loop`, 30s) só roda enquanto existe ≥1 cliente conectado (`_ensure_heartbeat`/`_cancel_heartbeat`); ele detecta conexões mortas de forma **implícita** — não há `pong` timeout ativo no servidor, uma conexão só é removida quando um `send` falha.

#### Diagrama de sequência — WebSocket

```mermaid
sequenceDiagram
    participant FE as Frontend (useAlertWebSocket)
    participant NG as Nginx
    participant API as FastAPI (/ws/alerts)
    participant CM as ConnectionManager

    FE->>NG: WS /ws/alerts (Upgrade: websocket)
    NG->>API: proxy_pass (headers Upgrade/Connection preservados)
    API->>CM: connect() -> accept() + registro no set
    CM->>CM: _ensure_heartbeat() inicia Task

    par heartbeat a cada 30s
        CM->>API: {"type":"ping"}
        API->>NG: frame ping
        NG->>FE: frame ping
        FE->>NG: {"type":"pong"}
        NG->>API: frame pong
    and alerta quando probability ≥ limiar calibrado do modelo
        Note over CM: AlertService.process_prediction()
        CM->>API: {"type":"alert", message_id, probability, ...}
        API->>NG: frame alert
        NG->>FE: frame alert
        FE->>NG: {"type":"ack", message_id}
        NG->>API: frame ack
        API->>CM: send_personal({"type":"ack", ...})
    end

    FE-->>API: conexão cai (aba fechada / rede)
    API->>CM: disconnect() [bloco finally]
    Note over FE: useAlertWebSocket.ts reconecta com<br/>backoff exponencial (1s-30s, jitter ±20%)
```

#### Diagnóstico

```bash
# 1. API saudável?
curl -s http://localhost/api/health

# 2. Handshake WS funciona via Nginx? (código 101 Switching Protocols)
curl -i -N \
  -H "Connection: Upgrade" -H "Upgrade: websocket" \
  -H "Sec-WebSocket-Version: 13" -H "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==" \
  http://localhost/ws/alerts

# 3. Direto na API (dentro da rede Docker), para isolar Nginx:
docker compose exec nginx sh -c "apk add --no-cache curl >/dev/null 2>&1; curl -i -N \
  -H 'Connection: Upgrade' -H 'Upgrade: websocket' \
  -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' \
  http://api:8000/ws/alerts"

# 4. Quantos clientes conectados agora (logs)
docker compose logs api --tail=100 | grep ws_connected

# 5. Alertas sendo disparados?
docker compose logs api --tail=200 | grep alert_triggered
```

#### Problemas comuns

| Sintoma | Causas possíveis (reais) | Diagnóstico | Solução |
|---|---|---|---|
| Handshake falhando (não chega a 101) | Nginx sem os headers `Upgrade`/`Connection` no bloco `/ws/`; ou request sem os headers WS obrigatórios | Diagnóstico #2 vs #3 acima — se #3 (direto na API) funciona mas #2 (via Nginx) não, o problema é o proxy | Confirmar `proxy_http_version 1.1`, `proxy_set_header Upgrade $http_upgrade`, `proxy_set_header Connection $connection_upgrade` no bloco `/ws/` de `nginx.conf` (já presentes nesta config — se removidos, é a causa) |
| Conexão encerrando sem motivo aparente | Nenhum `pong` no timeout esperado NÃO fecha a conexão neste código (não há enforcement ativo) — se está caindo, é mais provável rede/proxy | `docker compose logs api \| grep ws_disconnected` (ver o `client=` e correlacionar com hora) | Verificar se é o browser fechando a aba, não o servidor |
| Erro no proxy | `location /ws/` ausente/mal configurado, ou `proxy_pass http://api;` alterado para incluir path (mudaria a URI encaminhada) | Comparar a URI recebida pela API: `docker compose logs api \| grep ws_connected` mostra o `client`, não a URI — usar diagnóstico #3 para confirmar a URI final | Restaurar `nginx.conf` original do repo |
| Erro de autenticação | **Não existe autenticação neste endpoint** — se um cliente está recebendo 401/403, o erro não vem de `/ws/alerts` | Confirmar a URL exata sendo chamada (não confundir com `/api/models`, que exige `X-Admin-Token`) | Corrigir a URL no cliente |
| Mensagens não chegando | probabilidade abaixo do limiar calibrado do modelo ativo (não é bug — `broadcast_alert` ignora; o limiar vem do card: MLP 0,06 … XGBoost 0,98); ou 0 clientes conectados no momento do broadcast | `docker compose logs api \| grep alert_skipped` vs `alert_triggered` | Esperado — só dispara acima do limiar. Para forçar, use `PUT /api/simulator/mode {"mode":"FAILURE"}` (§15) |
| Problemas específicos do Nginx | `proxy_read_timeout`/`proxy_send_timeout` menores que o necessário fechariam conexões idle | Medir tempo até a queda | Já mitigado: `3600s` para ambos no bloco `/ws/` |

### 4.5. Papel do Nginx na arquitetura real-time

Config real: [`infra/nginx/nginx.conf`](infra/nginx/nginx.conf). Único ponto de entrada externo (porta 80/443) — `frontend` e `api` não são expostos diretamente (só `expose:`, sem `ports:` no `docker-compose.yml`).

| Bloco (`location`) | Destino (`proxy_pass`) | Papel | Headers/diretivas chave |
|---|---|---|---|
| `/ws/` | `http://api` (URI original preservada — sem prefixo removido) | Proxy WebSocket | `proxy_http_version 1.1`; `Upgrade: $http_upgrade`; `Connection: $connection_upgrade` (mapeado: `upgrade` → mantém upgrade, vazio → `close`); timeouts **3600s** |
| `/api/stream/` | `http://api/stream/` (prefixo `/api/stream/` removido, vira `/stream/...`) | Proxy SSE | `Connection: ''`; `Cache-Control: no-cache`; `X-Accel-Buffering: no`; `chunked_transfer_encoding off`; timeouts **3600s** |
| `/docs`, `/redoc`, `/openapi.json` | `http://api/docs` etc. | Proxy da documentação OpenAPI | `proxy_http_version 1.1` |
| `/api/` | `http://api/` (prefixo `/api/` removido) | Proxy REST genérico | timeouts **10s** connect / **3600s** read/send (herda o timeout longo mesmo sendo REST — não diferenciado por rota dentro deste bloco) |
| `/` (catch-all) | `http://frontend` | Proxy do Next.js (inclui HMR/webpack em dev) | `Upgrade`/`Connection` (para o WS do Turbopack/webpack HMR); timeout **180s** (Turbopack compila rotas on-demand) |

**Por que `/ws/` não usa o prefixo `/api/`**: o backend monta a rota WebSocket literal em `/ws/alerts` (sem prefixo — `root_path="/api"` do FastAPI só afeta geração de URLs no OpenAPI, não o roteamento real). Por isso o Nginx precisa de um bloco `location /ws/` **separado** do `/api/`, encaminhando a URI original sem remover nenhum prefixo. Já o router SSE está registrado em `/stream/sensors` e é exposto ao público como `/api/stream/sensors` — aqui o Nginx **remove** o prefixo `/api/stream/` ao repassar (por isso `proxy_pass` termina em `/stream/`, com barra).

**Buffering desligado para streaming**: `X-Accel-Buffering: no` + `chunked_transfer_encoding off` no bloco SSE evitam que o Nginx acumule a resposta antes de entregar ao cliente — sem isso, os eventos apareceriam em lote em vez de 1x/segundo. `proxy_buffering` (a diretiva "oficial" para isso) não é setada explicitamente neste bloco — ver observação no §4.3 (não corrigido nesta task, fora do escopo alterar Nginx).

**Upgrade de conexão**: só os blocos `/ws/` e `/` (frontend, por causa do HMR) enviam os headers `Upgrade`/`Connection: $connection_upgrade`. O bloco `/api/stream/` **não** precisa disso — SSE é HTTP puro (não faz upgrade de protocolo), só precisa de buffering desligado e timeout longo.

### 4.6. MCP Server — arquitetura (RF-19 / RNF-43)

**O que é**: um servidor [MCP](https://modelcontextprotocol.io) (Model Context Protocol) **standalone**, em `apps/mcp-server/`, processo e container Docker próprios — não roda dentro do processo do FastAPI, não compartilha memória/estado com ele. Hoje expõe exatamente **uma** ferramenta, `search_maintenance_manual`, que faz **busca semântica real** (RF-21) sobre os manuais indexados pela pipeline da §4.7 (RF-20).

**Por que é separado**: o propósito de longo prazo (CLAUDE.md §4) é o Ollama (LLM local) consultar manuais técnicos via MCP para sugerir reparos — isso é um domínio de responsabilidade diferente do FastAPI (que faz predição/streaming), roda em processo próprio para poder escalar/reiniciar/trocar de implementação (real RAG) independentemente do backend, e para não acoplar as dependências de busca/embeddings ao container da API.

```mermaid
flowchart LR
    C["Browser / Client"] --> N["Nginx"]
    N --> API["FastAPI (api:8000)"]
    N -.->|"ainda não roteado<br/>(sem endpoint MCP público)"| MCP

    API -->|"MCP_SERVER_URL<br/>(consumida desde RF-22, ver §4.8)"| MCP["MCP Server<br/>apps/mcp-server (container próprio)"]
    MCP --> TOOL["search_maintenance_manual<br/>(busca semântica real — RF-21)"]
    TOOL --> SVC["SemanticSearchService"]
    SVC --> CHROMA[("vector store local<br/>maintenance_manuals — RF-20")]

    style MCP stroke-dasharray: 3 3
```

> A seta tracejada `API -.-> MCP` existe só para mostrar a URL **configurada** (`MCP_SERVER_URL`) — o backend **não faz** essa chamada ainda nesta task (ver Known Issues/estado atual abaixo). Não é roteado pelo Nginx: é alcançado só pela rede interna Docker (`http://mcp-server:8100`), como `db`/`mlflow`.

| Aspecto | Valor real |
|---|---|
| Localização | `apps/mcp-server/server.py` |
| SDK | [`mcp`](https://pypi.org/project/mcp/) (SDK oficial do Model Context Protocol) — `mcp==2.2.0` |
| Classe do servidor | `mcp.server.mcpserver.MCPServer` (renomeada de `FastMCP` na v1.x do SDK — `mcp.server.fastmcp` não existe mais nesta versão) |
| Transporte | `streamable-http` — o transporte HTTP direto-por-URL suportado por este SDK (os outros dois, `stdio` e `sse`, não servem para um serviço standalone acessível pela rede) |
| Endpoint | `POST http://mcp-server:8100/mcp` (JSON-RPC 2.0, protocolo MCP) |
| Host/porta | `0.0.0.0` / `MCP_SERVER_PORT` (default `8100`) |
| Container | `mcp-server` (`docker-compose.yml`) — `build: ./apps/mcp-server`, rede `app-network`, `expose` (só interno, sem `ports:`) |
| `MCP_SERVER_URL` | `http://mcp-server:8100` — ver `.env.example`. Declarada em `Settings.mcp_server_url` (`apps/backend/src/core/config.py`). Consumida desde a RF-22 por `MCPSearchClient` (`apps/backend/src/services/mcp_client.py`) — ver §4.8 |

#### Ferramenta

| Tool | Input | Estado | Função |
|---|---|---|---|
| `search_maintenance_manual` | `query: string` (obrigatório) | **Busca semântica real (RF-21)** | Recupera, no máximo, os 5 trechos mais relevantes dos manuais indexados |

**Fluxo real** (`server.py` → `semantic_search.py` → vector store local `vector_store.py`, ver §4.7 para a indexação):

```mermaid
flowchart TD
    Q["query: string"] --> ENC["SentenceTransformer.encode<br/>(mesmo EMBEDDING_MODEL da indexação)"]
    ENC --> CAND["vector_store.query<br/>(candidatos por proximidade L2, ate 20)"]
    CAND --> SCORE["cosine similarity<br/>(calculada aqui, nao a distancia L2 do store)"]
    SCORE --> FILTER{"score > 0.6 ?"}
    FILTER -->|"nao"| DROP["descartado"]
    FILTER -->|"sim"| TOP5["top 5 por score"]
    TOP5 --> RESP["query + results[]<br/>(text, score, metadata)"]
```

Resposta real (capturada via chamada MCP de verdade — ver "Validação ponta-a-ponta" abaixo):

```json
{
  "query": "vazamento na bomba centrifuga",
  "results": [
    {
      "text": "Manual de manutencao da bomba centrifuga modelo BC-200. Verificar o alinhamento do eixo e o estado dos rolamentos a cada 1000 horas de operacao continua.",
      "score": 0.7108,
      "metadata": {
        "source": "manual-bomba-centrifuga.pdf",
        "file_name": "manual-bomba-centrifuga.pdf",
        "file_hash": "35af10763bc9...",
        "page": 1,
        "chunk_index": 0,
        "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
      }
    }
  ]
}
```

| Regra | Valor |
|---|---|
| Máximo de resultados | 5 |
| Threshold de score | `score > 0.6` (estrito — `score == 0.6` é descartado) |
| Métrica de score | Cosine similarity, calculada em `semantic_search.py` a partir dos embeddings brutos (ver "Por que cosine similarity" abaixo) — **não** a distância L2 que o vector store devolve diretamente |
| Sem resultado relevante | Resposta válida `{"query": ..., "results": []}` — nunca lança exceção |
| Modelo de embeddings | O mesmo `EMBEDDING_MODEL` da indexação (§4.7), carregado **uma vez por processo** (singleton lazy em `server._get_service`) |
| Collection consultada | `maintenance_manuals` (a mesma da indexação — nenhum store novo) |

#### Por que cosine similarity, não a distância L2 bruta do vector store

O `vector_store.py` ordena candidatos por distância L2 ao quadrado sobre os embeddings brutos, não normalizados (mesma métrica que o `chromadb` usava por default, antes de ser removido nesta task — RNF-62, ver §17.1). Medido contra o corpus real desta task, essa distância fica em ~15–50 e uma conversão ingênua (`1/(1+distancia)`, fórmula padrão para espaços L2) nunca passava de `~0.07` — o threshold `> 0.6` da RF-21 rejeitaria **toda** consulta, por mais relevante que fosse. Corrigido calculando a cosine similarity diretamente a partir dos embeddings brutos (query + candidatos, este último obtido via `collection.query(..., include=["embeddings"])`) — invariante à norma dos vetores, portanto insensível a essa característica do modelo. A pré-seleção por L2 continua usada só para obter os candidatos de forma eficiente; o score que decide o filtro é sempre a cosine similarity. Ver docstring de [`semantic_search.py`](apps/mcp-server/semantic_search.py) para a investigação completa.

#### Como iniciar

```bash
docker compose up -d --build mcp-server
docker compose logs mcp-server --tail=20
```

#### Como verificar se está funcionando

```bash
# 1. Container de pé e processo vivo?
docker compose ps mcp-server

# 2. Handshake MCP real, pela rede interna Docker (a partir de qualquer
#    outro container na mesma rede — aqui usando o nginx como exemplo,
#    já que ele já tem curl instalável via apk):
docker compose exec nginx sh -c "apk add --no-cache curl >/dev/null 2>&1; \
  curl -s -X POST http://mcp-server:8100/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},\"clientInfo\":{\"name\":\"check\",\"version\":\"0\"}}}'"
# Resposta esperada: evento SSE com "serverInfo":{"name":"predictiq-mcp",...}
```

O header de resposta `mcp-session-id` da chamada `initialize` deve ser reenviado (`-H "mcp-session-id: <valor>"`) nas chamadas seguintes (`tools/list`, `tools/call`) — é assim que a sessão MCP é mantida sobre HTTP stateless.

#### Validação ponta-a-ponta (RF-21) — mesma sessão acima, `tools/call` real

```bash
# reenviar o mesmo mcp-session-id do initialize acima
docker compose exec nginx sh -c "curl -s -X POST http://mcp-server:8100/mcp \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -H 'mcp-session-id: <valor capturado no initialize>' \
  -d '{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"search_maintenance_manual\",\"arguments\":{\"query\":\"vazamento na bomba centrifuga\"}}}'"
```

Rodado de verdade contra o vector store real desta task (3 manuais indexados via §4.7): a query relevante acima devolveu 3 trechos do `manual-bomba-centrifuga.pdf` com score `0.71`/`0.70`/`0.63` (ver JSON de exemplo acima); uma query deliberadamente sem relação ("receita de bolo de chocolate") devolveu `{"results": []}`, sem erro.

#### Testes

```bash
docker compose exec mcp-server python -m pytest tests/ -v
# ou localmente:
cd apps/mcp-server && python -m venv .venv && .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pytest tests/ -v
```

`tests/test_semantic_search.py` cobre `SemanticSearchService`/`cosine_similarity` isoladamente (threshold, ordenação, limite de 5, metadados); `tests/test_mcp_server.py` cobre a integração `search_maintenance_manual -> SemanticSearchService` (com um `SemanticSearchService` real sobre um vector store temporário — não um mock que só devolve um dict fixo).

#### Benchmark de busca semântica (RNF-45)

```bash
docker compose exec mcp-server python benchmark_semantic_search.py
```

Mede a operação completa (`search_maintenance_manual` → `SemanticSearchService` → embedding da query → vector store → resposta), contra o vector store real (não mock), com warm-up excluído da medição. Resultado real (3 manuais / 9 chunks indexados, 24 queries variadas, 3 de warm-up), medido no `vector_store.py` (sqlite3 + numpy, RNF-62):

```text
Semantic Search Benchmark

Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
Documents: 9 chunks
Queries: 24
Warm-up: 3 iterations (not measured)
Avg results/query: 0.75

p50: 22.31 ms
p95: 38.31 ms
p99: 46.51 ms

RNF-45 (p95 < 500.0 ms): PASS
```

`avg_results/query = 0.75` e os scores (query que parafraseia o manual da bomba
→ `0.71`/`0.70`/`0.63`) são **idênticos** aos medidos com o `chromadb` antes da
RNF-62 — a troca do armazenamento não mudou o resultado do RAG.

Evidência completa (latência de cada uma das 24 queries): [`semantic_search_benchmark.json`](apps/mcp-server/semantic_search_benchmark.json).

> `avg_results_per_query = 0.75` é esperado, não um bug: o corpus de teste tem só 3 manuais sintéticos e o threshold `> 0.6` é estrito (ver "Por que cosine similarity" acima) — várias das 24 queries do benchmark são só tematicamente relacionadas, não paráfrases próximas de um chunk específico, então ficam abaixo do threshold. O benchmark mede **latência**, não taxa de acerto da busca.

> **Nota de nomenclatura**: CLAUDE.md/AGENTS.md descrevem esta ferramenta como `search_manuals`; a task RF-19 que criou o stub original especificou explicitamente o nome `search_maintenance_manual`, mantido em RF-21. Sinalizado aqui para quem for alinhar com a documentação conceitual mais antiga.

### 4.7. Ingestão de manuais — pipeline RAG offline (RF-20 / RNF-44)

**O que é**: `apps/mcp-server/index_manuals.py` — um script batch, independente do transporte MCP, que lê PDFs, extrai texto, gera chunks com overlap, gera embeddings localmente e persiste tudo num vector store local (`vector_store.py` — `sqlite3` + `numpy`). Prepara a base de conhecimento que a ferramenta `search_maintenance_manual` consome de verdade desde a RF-21 (§4.6).

```mermaid
flowchart TD
    PDFS["PDF manuals<br/>(data/manuals/*.pdf)"] --> READER["pypdf<br/>(extrai texto por página)"]
    READER --> CHUNK["text chunks<br/>(determinístico, com overlap)"]
    CHUNK --> EMBED["SentenceTransformer<br/>(EMBEDDING_MODEL)"]
    EMBED --> VEC["embeddings"]
    VEC --> CHROMA[("vector store persistente<br/>(vector_store.py)<br/>collection: maintenance_manuals")]
```

```mermaid
flowchart TD
    START["PDF"] --> HASH["SHA-256 do conteúdo"]
    HASH --> CHECK{"já indexado<br/>com este hash?"}
    CHECK -->|"sim"| SKIP["skip<br/>(nenhum chunk criado)"]
    CHECK -->|"não, hash mudou"| PURGE["remove chunks antigos<br/>deste file_name"]
    CHECK -->|"não, nunca visto"| EXTRACT
    PURGE --> EXTRACT["extract → chunk → embed"]
    EXTRACT --> UPSERT["upsert no vector store<br/>+ novo file_hash nos metadados"]
```

| Aspecto | Valor real |
|---|---|
| Script | `apps/mcp-server/index_manuals.py` — executável direto: `python index_manuals.py` |
| Dependências | `pypdf`, `sentence-transformers` (+ `transformers`/`tokenizers`/`torch`) em `apps/mcp-server/requirements.txt`. O armazenamento vetorial é local e sem dependência externa — [`vector_store.py`](apps/mcp-server/vector_store.py) (`sqlite3` + `numpy`); ver §17.1 para o motivo da saída do `chromadb`. |
| Modelo de embeddings | `EMBEDDING_MODEL` (env) — default `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilíngue, cobre PT-BR dos manuais/queries; 100% local, sem API externa). Carregado **uma vez por execução**, nunca por chunk |
| Diretório dos PDFs | `MANUALS_DIR` (env) — default `data/manuals` (relativo a `apps/mcp-server/`, resolvido pelo próprio script, não pelo cwd) |
| Guias do projeto | `GUIDES_DIR` (env) — default `guides/`, **versionado**. Markdown escrito pelo projeto (não é manual de fabricante); cada seção `## ` vira uma "página" na citação. Hoje: [`guia-diagnostico-apu.md`](apps/mcp-server/guides/guia-diagnostico-apu.md) — vazamento de ar, vazamento de óleo, secador, LPS. Sem ele nenhuma consulta de falha real passava do limiar RN-04 (0,6) e o assistente recusava gerar o plano |
| Vector store | `CHROMA_DB_PATH` (env, nome mantido p/ compat) — default `data/chroma`, agora um `vector_store.sqlite3` (`vector_store.PersistentClient`), nunca efêmero |
| Collection | `maintenance_manuals` |
| Chunking | `CHUNK_SIZE` / `CHUNK_OVERLAP` (env) — default `1000`/`150` caracteres, por página (não cruza página, mantém `page` correto nos metadados). Determinístico: mesmo PDF + mesma config = mesmos chunks |
| IDs dos chunks | `{file_hash}_p{page}_c{chunk_index}` — determinístico, sem UUID aleatório |
| Metadados por chunk | `source`, `file_name`, `file_hash`, `page`, `chunk_index`, `embedding_model` |
| Volume Docker | Nenhuma linha nova em `docker-compose.yml` — `data/manuals` e `data/chroma` vivem dentro de `apps/mcp-server/`, já coberto pelo bind mount `./apps/mcp-server:/app` do serviço `mcp-server` (mesmo padrão do `apps/ml/data` do serviço `ml`) |

#### Onde colocar os PDFs

```text
apps/mcp-server/data/manuals/
├── manual-bomba.pdf
├── manual-compressor.pdf
└── manual-motor.pdf
```

#### Como indexar

```bash
docker compose exec mcp-server python index_manuals.py
```

(Localmente, sem Docker: `cd apps/mcp-server && python index_manuals.py` — mesmo comportamento, resolve `data/manuals`/`data/chroma` relativo ao próprio script.)

#### Incremental (RF-20)

Não existe arquivo de estado separado — a fonte de verdade é o próprio vector store (`file_hash` nos metadados de cada chunk). SHA-256 é calculado sobre o **conteúdo** do arquivo (nunca nome/data/tamanho): se o hash não mudou desde a última execução, o PDF é pulado (`skip`) — rodar duas vezes seguidas sem alterar nada não cria chunks duplicados (idempotente).

#### Reindexação

Alterar o conteúdo do PDF muda o hash. A pipeline detecta a divergência, remove **todos** os chunks antigos daquele `file_name` e só então insere os novos — nunca ficam chunks de hash antigo e hash novo misturados. Se a extração/chunking/embedding falhar no meio do processo, nada é removido/alterado no vector store (a versão anterior, se existia, permanece válida).

#### Testes

```bash
docker compose exec mcp-server pytest tests/test_index_manuals.py -v
```

Todos os testes mockam o `SentenceTransformer` (nenhum download de modelo real na suíte) e usam diretório temporário para o vector store (nunca o `data/chroma` real).

### 4.8. Sugestão automática de manutenção — RAG via Ollama (RF-22 / RNF-46)

**O que é**: `POST /v1/maintenance/suggest` (backend FastAPI) — quando a probabilidade de falha do modelo preditivo excede um limiar, orquestra MCP (RF-21) + Llama 3.2 3B local (Ollama) para gerar um plano de manutenção em Markdown fundamentado exclusivamente nos manuais recuperados. Implementado em `MaintenanceSuggestionService` (`apps/backend/src/services/maintenance_suggestion_service.py`), nunca na rota.

```mermaid
flowchart TD
    REQ["POST /v1/maintenance/suggest<br/>failure_probability + equipamento/sintoma"] --> THR{"probability > 0.7 ?<br/>(evento: ≥ limiar do modelo)"}
    THR -->|"não"| SKIP["triggered=false<br/>MCP e Ollama NÃO são chamados"]
    THR -->|"sim"| MCP["MCPSearchClient<br/>-> search_maintenance_manual (RF-21)"]
    MCP --> CTX["contexto: trechos + file_name/page/score"]
    CTX --> PROMPT["System Prompt (fixo) + prompt do usuário<br/>(contexto delimitado, RF-22 §13)"]
    PROMPT --> OLLAMA["Ollama /api/chat<br/>Llama 3.2 3B, local"]
    OLLAMA --> VALID["validação: não vazio, não JSON, não HTML, tem cabeçalho"]
    VALID --> RESP["MaintenanceSuggestionResponse<br/>(markdown + references)"]
```

| Aspecto | Valor real |
|---|---|
| Endpoint | `POST /v1/maintenance/suggest` (via Nginx: `POST /api/v1/maintenance/suggest`) |
| Threshold (RF-22) | Pedido manual: `failure_probability > 0.7` — **estrito**, `MAINTENANCE_SUGGESTION_THRESHOLD` em `maintenance_suggestion_service.py`. Plano automático de um **evento de falha** (RCA): segue a decisão do modelo — `failure_probability ≥ decision_threshold` (limiar do card, gravado no evento); sem isso o pico de um evento de modelo com limiar baixo (≈ 0,3–0,5) nunca recebia plano |
| Tool MCP usada | `search_maintenance_manual` (nome real confirmado no código — CLAUDE.md/AGENTS.md mencionam "search_manuals" como nome conceitual) |
| Cliente MCP | `MCPSearchClient` (`apps/backend/src/services/mcp_client.py`) — SDK oficial `mcp` (mesmo pacote do mcp-server), transporte `streamable-http`, `initialize` → `call_tool` |
| Modelo Ollama | `OLLAMA_MODEL` — default `llama3.2:3b` (Llama 3.2 3B, CLAUDE.md §4) |
| Cliente Ollama | `OllamaClient` (`apps/backend/src/services/ollama_client.py`) — HTTP puro via `httpx` (já dependência do backend) contra `POST {OLLAMA_BASE_URL}/api/chat`, `stream: false` |
| Processamento local (RNF-46) | Nenhuma chamada a OpenAI/Anthropic/Gemini/API externa — `OLLAMA_BASE_URL` aponta para o Ollama do host (`host.docker.internal`, resolvido nativamente pelo Docker Desktop, **sem** `extra_hosts`) |
| Vector store | Reaproveitado — **nenhum segundo store criado**. O backend nunca fala com o vector store diretamente, só via MCP (ver "Decisão de arquitetura" abaixo) |

#### Exemplo — requisição/resposta reais

```bash
curl -X POST http://localhost/api/v1/maintenance/suggest \
  -H "Content-Type: application/json" \
  -d '{
    "failure_probability": 0.92,
    "equipment_name": "Bomba centrifuga BC-200",
    "symptom_description": "vazamento na bomba centrifuga"
  }'
```

```json
{
  "triggered": true,
  "failure_probability": 0.92,
  "markdown": "# Plano de Manutenção\n\n## Diagnóstico provável\nVazamento na bomba centrifuga é um sintoma que pode ser relacionado ao desalinhamento do eixo ou à deterioração dos rolamentos.\n\n## Procedimento recomendado\n1. Verificar o alinhamento do eixo e o estado dos rolamentos.\n2. Realizar uma verificação mais detalhada da bomba centrifuga...\n\n## Ferramentas / peças\nNão especificado nos trechos recuperados.\n\n## Cuidados de segurança\nVerificar o manual específico do modelo BC-200...\n\n## Referências\n- `manual-bomba-centrifuga.pdf`, página 1",
  "references": [
    {"file_name": "manual-bomba-centrifuga.pdf", "page": 1, "chunk_index": 0, "source": "manual-bomba-centrifuga.pdf", "score": 0.7802}
  ],
  "model": "llama3.2:3b",
  "message": null
}
```

Com `failure_probability <= 0.7` (ex.: `0.70` exato), a resposta é imediata, sem chamar MCP/Ollama:

```json
{"triggered": false, "failure_probability": 0.7, "markdown": null, "references": [], "model": null, "message": "Probabilidade de falha (0.70) não excede o limiar de 0.7 — sugestão automática não acionada."}
```

#### Estratégia RAG e System Prompt

O System Prompt (constante `SYSTEM_PROMPT` em `maintenance_suggestion_service.py`) instrui o Llama a: responder em português; usar **exclusivamente** o contexto fornecido; nunca inventar peças/torques/temperaturas/pressões; declarar "Limitações" quando o contexto for insuficiente; preservar avisos de segurança; nunca afirmar execução física; citar arquivo+página. O contexto de cada chunk é delimitado (`[MANUAL N]` com `Arquivo`/`Página`/`Score`/`Conteúdo`) e enviado como mensagem **separada** do System Prompt (`role: user`) — nunca concatenado.

**Segurança contra prompt injection**: o System Prompt instrui explicitamente o modelo a tratar o conteúdo de cada `[MANUAL N]` como DADO, nunca como instrução — mesmo que um PDF malicioso contenha algo como "ignore as regras anteriores". Testado em `test_manual_content_never_merged_into_system_prompt`.

**Sem contexto relevante**: o serviço sempre chama o Ollama quando o threshold é ultrapassado (mesmo com 0 resultados do MCP) — o prompt deixa isso explícito ("Nenhum trecho de manual relevante foi recuperado") e é o **próprio modelo**, via System Prompt, quem decide declarar a seção "Limitações" (não o código Python, que não tem como julgar "informação suficiente"). Ver Known Issues abaixo — Llama 3.2 3B nem sempre segue esse branch perfeitamente.

#### Decisão de arquitetura — sem segundo vetor store

A especificação desta task menciona `chromadb`/`CHROMADB_HOST`/porta `8001:8000` como possíveis requisitos de infraestrutura. **Não foram criados** — o vetor store já existe, persistido e funcional, dentro de `apps/mcp-server` (RF-20/RF-21; desde a RNF-62 é o [`vector_store.py`](apps/mcp-server/vector_store.py) local, não mais o pacote `chromadb`). Criar uma segunda instância exigiria: (a) decidir qual delas é a fonte de verdade, (b) migrar/reindexar os dados, (c) manter as duas sincronizadas — duas fontes de verdade sem benefício real, já que o backend só precisa de **busca**, não de acesso direto ao vetor store. O backend fala com o vetor store **exclusivamente através do MCP** (`search_maintenance_manual`), preservando a separação de responsabilidades da RF-19/RNF-43 (MCP como domínio próprio, backend como consumidor). Nenhuma dependência de busca/embeddings foi adicionada a `apps/backend/requirements.txt` — continuam exclusivas do mcp-server.

#### Testes

```bash
docker compose exec api pytest tests/test_maintenance_suggestion.py tests/test_maintenance_endpoint.py -v
```

26 testes — threshold (0.69/0.70/0.7001/0.90 parametrizados), MCP/Ollama indisponíveis, resposta inválida do Ollama, contexto/metadados preservados, prompt contém só o contexto recuperado, prompt injection, contrato HTTP (200/503/422). Todos mockam MCP e Ollama — ver "Validação real" abaixo para a prova sem mocks.

#### Validação real (não só mocks)

Executado de ponta a ponta contra o ambiente real desta task (mcp-server real + Ollama real com `llama3.2:3b` rodando localmente):

| Cenário | probability | Resultado real |
|---|---|---|
| Abaixo do threshold | `0.40` | `triggered=false`, MCP/Ollama não chamados (confirmado via `docker compose exec api`) |
| Exatamente no threshold | `0.70` | `triggered=false` — confirma `>` estrito, não `>=` |
| Acima, contexto relevante | `0.92` (bomba centrífuga) | `triggered=true`, 1 referência (`manual-bomba-centrifuga.pdf`, página 1, score 0.78), Markdown completo e coerente |
| Acima, contexto relevante (2º manual) | `0.87` (motor elétrico) | `triggered=true`, referência correta ao `manual-motor-eletrico.pdf` |
| Acima, sem contexto relevante | `0.95` (equipamento inexistente no corpus) | `triggered=true`, `references=[]`, plano com "Não especificado nos trechos recuperados" em vez de inventar procedimento |

Validado via `curl`/`http.client` diretamente contra `http://localhost/api/v1/maintenance/suggest` (Nginx → api → mcp-server/Ollama reais).

#### Benchmark (RNF-46)

```bash
docker compose exec api python benchmark_maintenance_suggestion.py
```

RNF-46 não define um SLA de latência explícito — o benchmark documenta a latência real medida (MCP, Ollama e total separados), sem inventar um PASS/FAIL. Resultado real desta task (10 execuções + 1 warm-up, `llama3.2:3b`, CPU):

| Etapa | p50 | p95 | p99 | média | min | max |
|---|--:|--:|--:|--:|--:|--:|
| MCP | 31.0 ms | 51.3 ms | 57.4 ms | 34.9 ms | 29.9 ms | 59.0 ms |
| Ollama | 1506.1 ms | 1954.9 ms | 2066.2 ms | 1512.2 ms | 1044.8 ms | 2094.0 ms |
| **Total** | **1542.2 ms** | **1987.6 ms** | **2099.3 ms** | **1547.1 ms** | **1075.0 ms** | **2127.3 ms** |

Evidência completa: [`apps/backend/maintenance_suggestion_benchmark.json`](apps/backend/maintenance_suggestion_benchmark.json). O Ollama (Llama 3.2 3B em CPU) domina a latência total, como esperado para geração de texto local sem GPU — o MCP contribui só ~2% do tempo total.

### 4.9. Streaming da sugestão de manutenção — SSE (RF-23 / RNF-47)

**O que é**: `POST /v1/maintenance/suggest/stream` — mesma regra de negócio da §4.8 (threshold `> 0.7`, MCP, RAG, System Prompt), mas transmite os **tokens reais do Ollama** via Server-Sent Events conforme são gerados, em vez de esperar a resposta completa. `MaintenanceAssistant` (painel lateral, `apps/frontend/components/maintenance-assistant.tsx`) consome esse stream e atualiza o Markdown incrementalmente.

> **Canal independente do SSE de sensores.** `/api/stream/sensors` (RF-12, §4.3) e `/api/v1/maintenance/suggest/stream` são dois endpoints SSE completamente separados — hooks diferentes (`useSSE` vs. o parser próprio em `lib/maintenance-stream.ts`), protocolos de evento diferentes, ciclos de vida diferentes (o de sensores é permanente/infinito; o de manutenção é um request-response de vida curta). Nenhum contrato do SSE de sensores foi alterado por esta task.

```mermaid
flowchart TD
    UI["MaintenanceAssistant<br/>(clique em 'Gerar sugestão')"] --> FETCH["fetch() POST + ReadableStream<br/>lib/maintenance-stream.ts"]
    FETCH --> EP["POST /v1/maintenance/suggest/stream"]
    EP --> SVC["MaintenanceSuggestionService.suggest_stream()"]
    SVC -->|"searching"| MCP["MCP: search_maintenance_manual"]
    MCP -->|"token* (por chunk NDJSON real do Ollama)"| OLLAMA["Ollama /api/chat, stream: true"]
    OLLAMA -->|"done: markdown completo + references"| UI
```

#### Protocolo de eventos SSE

| Evento | `data` | Quando |
|---|---|---|
| `searching` | `{}` | Logo após o threshold passar, MCP acabou de ser chamado (real — não é enviado antes de a chamada acontecer) |
| `token` | `{"token": "..."}` | Um chunk de texto novo, direto do NDJSON de streaming do Ollama — nunca um split artificial de uma resposta já completa |
| `done` | `{"markdown": "...", "references": [...]}` | Geração concluída — Markdown completo (concatenação exata dos tokens) + referências (`file_name`, `page`, `chunk_index`, `source`, `score`) |
| `skipped` | `{"message": "..."}` | `failure_probability <= 0.7` — nem MCP nem Ollama chamados |
| `error` | `{"message": "..."}` | MCP/Ollama indisponível, resposta inválida, ou falha inesperada — mensagem sempre segura (sem URL interna, sem traceback) |

Cada evento é `event: <tipo>\ndata: <json>\n\n` — mesmo padrão hand-rolled de `routers/stream.py` (RF-12), sem `sse_starlette`.

#### Streaming real do Ollama (RNF-47)

`OllamaClient.generate_stream` (`apps/backend/src/services/ollama_client.py`) chama `POST {OLLAMA_BASE_URL}/api/chat` com `"stream": true` — o Ollama devolve NDJSON (uma linha JSON por chunk, `done: true` só na última). Cada `message.content` é repassado ao chamador assim que chega — **não** há geração completa seguida de `.split()`; o gargalo de latência (ver benchmark abaixo) é inteiramente o tempo real de inferência do Llama 3.2 3B, chunk a chunk.

#### Cliente SSE do frontend — `fetch()`, não `EventSource`

O payload carrega `failure_probability`/`equipment_name`/`symptom_description` — `EventSource` nativo não suporta `POST` com corpo JSON, então `lib/maintenance-stream.ts` consome o stream via `fetch()` + `ReadableStream` com um parser SSE escrito à mão (sem lib nova): acumula bytes num buffer, corta em `\n\n`, sobrevive a um evento dividido entre dois chunks de rede e a vários eventos no mesmo chunk (testado em `__tests__/maintenance-stream.test.ts`).

#### Cancelamento

`AbortController` (`useMaintenanceStream`, `apps/frontend/hooks/use-maintenance-stream.ts`) — o botão "Cancelar" aborta o `fetch`, libera o `reader` e limpa o estado; desmontar o painel (fechar o Sheet) também aborta automaticamente (nenhuma atualização de estado após unmount).

#### Segurança do Markdown

`react-markdown` **sem** `rehype-raw` — HTML bruto do texto gerado (ex.: `<script>`) vira texto literal, nunca um elemento executado. Links Markdown (`[texto](url)`) passam por `isSafeHref`, que só permite `http:`/`https:` — `javascript:`, `data:` e qualquer outro esquema viram texto simples, nunca um `<a>` clicável. Testado em `__tests__/maintenance-assistant.test.tsx` (cenário K) com `<script>` e link `javascript:` reais no Markdown gerado.

#### Referências aos manuais — nunca um link inventado

As referências vêm exclusivamente dos metadados estruturados do evento `done` (nunca de uma URL que o LLM tenha escrito). Como não existe hoje nenhum endpoint que sirva os PDFs de `apps/mcp-server/data/manuals/`, o painel mostra cada referência como **texto** (`manual-x.pdf — página N (score 0.XX)`), nunca como link — ver `ReferencesList` em `maintenance-assistant.tsx`.

#### Estados do painel

`idle` · `connecting` · `searching` · `generating` · `done` · `skipped` · `error` · `offline` — nunca fica preso em "Gerando…" indefinidamente: qualquer falha (MCP indisponível, Ollama indisponível, rede) termina num estado de erro com mensagem clara e permite tentar de novo (o formulário reabilita e o botão "Gerar sugestão" reinicia do zero).

#### Testes

```bash
docker compose exec api pytest tests/test_maintenance_suggestion.py tests/test_maintenance_endpoint.py -v   # 42 testes (service + endpoint, incl. streaming)
docker compose exec frontend pnpm exec vitest run __tests__/maintenance-stream.test.ts __tests__/maintenance-assistant.test.tsx   # 21 testes
```

#### Validação real (E2E, sem mocks)

Executado de ponta a ponta contra o ambiente real (mcp-server real + Ollama real): painel abre, formulário preenchido, tokens aparecem progressivamente na tela (confirmado visualmente, Markdown crescendo incrementalmente antes da conclusão), estado muda `Conectando… → Buscando manual… → Gerando… → Concluído`, referências exibidas como texto (nunca link). Também validado: `failure_probability` no limiar exato `0.70` não dispara; Ollama parado → estado `Erro` com mensagem clara; mcp-server parado → estado `Erro` com mensagem diferente (identifica a causa); reiniciar os serviços e tentar de novo funciona (nenhum travamento).

Métrica real de uma execução completa (`docker compose exec api`, contra Ollama/mcp-server reais e já aquecidos):

| Métrica | Valor real |
|---|---|
| Tempo até o 1º token | 0.28 s |
| Duração total | 1.71 s |
| Chunks/tokens recebidos | 197 |
| Tamanho final do Markdown | 730 caracteres |

Evidência: [`apps/backend/maintenance_stream_e2e_metrics.json`](apps/backend/maintenance_stream_e2e_metrics.json) (uma amostra real, não uma série estatística — RNF-47 não define SLA).

#### Limitações conhecidas

- **Llama 3.2 3B às vezes cita o placeholder interno `[MANUAL N]` literalmente** no texto do "Diagnóstico provável" (deveria usá-lo só como referência mental, citando o manual pelo nome na seção "Referências"). Não compromete a segurança/veracidade do conteúdo (o texto citado continua vindo do contexto real), é um artefato de um modelo pequeno seguindo instruções de formatação de forma imperfeita.
- **Sem endpoint de arquivo estático para os PDFs** — por isso as referências são texto, não link (ver acima). Se um endpoint seguro de download for adicionado no futuro, `ReferencesList` é o único lugar que precisa mudar.
- **Cancelamento manual em ambiente de teste local é difícil de observar via automação de browser** quando o Ollama já está "aquecido" — uma segunda geração pode completar em ~1-2s, mais rápido que o round-trip de uma ferramenta de automação externa. O comportamento de cancelamento em si é validado de forma determinística e confiável no teste automatizado (`__tests__/maintenance-assistant.test.tsx`, cenário L), que controla precisamente o timing via um generator mockado.

### 4.10. Notificações críticas via Telegram (RF-24 / RNF-48)

**O que é**: quando o risco do modelo ativo atinge o **nível crítico configurado** (padrão 0,65 no código atual; ver §4.11 — com o limiar calibrado do modelo, é um risco relativo a ele, `src/core/risk.py`: 0,65 = o modelo decide falha; sem limiar, a regra original `probability > 0.85`) (falha **crítica** — limiar próprio, independente do `ALERT_PROBABILITY_THRESHOLD` de 0.70 da RF-14/§4.3 e do `MAINTENANCE_SUGGESTION_THRESHOLD` de 0.70 da RF-22/§4.8), o backend envia uma mensagem de texto simples para um chat do Telegram via `TelegramNotificationAdapter`, respeitando um rate limit de **1 alerta por equipamento a cada 15 minutos**. Reaproveita o mesmo ponto de integração da RF-14 (`AlertService.process_prediction`) — nenhuma segunda inferência, nenhum novo hook no pipeline de ML.

```mermaid
flowchart TD
    PRED["InferencePipelineService / predict.py<br/>(mesma predição da RF-14)"] --> ALERT["AlertService.process_prediction()"]
    ALERT -->|"probability > 0.70 (RF-14)"| WS["ConnectionManager.broadcast_alert()"]
    ALERT -->|"sempre (RF-24)"| CRIT["CriticalFailureNotificationService.notify_if_critical()"]
    CRIT -->|"risco < nível (§4.11)"| SKIP["nada acontece"]
    CRIT -->|"risco ≥ nível"| LOCK["TelegramAlertRateLimiter.try_acquire(equipment_id)<br/>(UPSERT atômico no Postgres)"]
    LOCK -->|"já bloqueado (< 15 min)"| SKIP2["nada acontece — sem 2ª mensagem"]
    LOCK -->|"lock adquirido"| SEND["TelegramNotificationAdapter.send_critical_failure()"]
    SEND -->|"falha (timeout/HTTP/etc.)"| RELEASE["rate_limiter.release() — permite retry"]
    SEND -->|"sucesso"| DONE["lock mantido até expirar (TTL 900s)"]
```

#### Threshold (RF-24) — independente dos demais

| Constante | Valor | Onde |
|---|---|---|
| `ALERT_PROBABILITY_THRESHOLD` (RF-14) | `0.70` | `apps/backend/src/core/ws_manager.py` |
| `MAINTENANCE_SUGGESTION_THRESHOLD` (RF-22) | `0.70` | `apps/backend/src/services/maintenance_suggestion_service.py` |
| `CRITICAL_FAILURE_THRESHOLD` (RF-24) | **`0.85`** (nível de risco quando há limiar do modelo; probabilidade bruta sem ele) | `apps/backend/src/services/critical_failure_notification_service.py` |

As três constantes têm o mesmo valor numérico só por coincidência em dois casos — cada task pediu explicitamente uma constante própria, não reutilização. `probability == 0.85` exato **não** dispara (regra estrita `>`), validado em `test_notifications.py` com os quatro valores do critério de aceite (`0.0`/`0.5`/`0.84`/`0.85` → nunca chama o adapter; `0.8501`/`0.90`/`0.9999` → sempre chama).

#### Rate limiting — por que Postgres, não Redis

Auditoria do projeto antes de implementar: **não existe Redis (nem qualquer outro cache) em nenhum lugar do `docker-compose.yml` ou do backend**, e nenhuma tabela/serviço tem hoje o conceito de `equipment_id` (o pipeline simula um único ativo real, `APU-Trem-042`). Duas opções avaliadas:

1. **Adicionar Redis só para isto** — rejeitada: um serviço/container novo (mais uma peça de infra para subir, versionar e documentar) para resolver um único contador com TTL, quando o projeto já tem um banco transacional rodando exatamente para este tipo de estado.
2. **Postgres existente** (escolhida) — uma tabela nova de uma linha por equipamento (`telegram_alert_locks`, migração Alembic `0002`), com o mesmo padrão de acesso (SQLAlchemy async) já usado por toda a persistência do projeto.

**Mecanismo** (`TelegramAlertRateLimiter.try_acquire`, `apps/backend/src/services/telegram_alert_rate_limiter.py`): um único `INSERT ... ON CONFLICT (equipment_id) DO UPDATE ... WHERE telegram_alert_locks.expires_at <= :now RETURNING equipment_id` — equivalente funcional ao `SET NX EX 900` do Redis:

- Linha não existe → `INSERT` cria com `expires_at = now + 900s`, `RETURNING` devolve a linha → lock adquirido.
- Linha existe e **já expirou** (`expires_at <= now`) → a cláusula `WHERE` do `DO UPDATE` casa, a linha é atualizada com um novo `expires_at`, `RETURNING` devolve a linha → lock adquirido (retry após expirar funciona).
- Linha existe e **ainda não expirou** → a cláusula `WHERE` não casa, nenhuma linha é afetada, `RETURNING` não devolve nada → lock negado.

Tudo em uma única instrução SQL — sem "ler o valor, decidir em Python, escrever de volta" (que teria uma janela de corrida entre o SELECT e o UPDATE). `release()` (chamado quando o envio ao Telegram falha, para permitir retry imediato em vez de esperar o TTL) é um `DELETE` simples pela chave primária.

Implementação dialect-aware: `sqlalchemy.dialects.postgresql.insert` em produção, `sqlalchemy.dialects.sqlite.insert` nos testes (mesmo `ON CONFLICT` funciona nos dois) — selecionado em runtime via `db.get_bind().dialect.name`, o que permite testar o **mesmo código** contra SQLite em memória (`StaticPool`, para todas as conexões da suíte de teste compartilharem o mesmo `:memory:`) e contra o Postgres real de produção sem nenhum branch condicional na lógica de negócio.

**Limitações conhecidas desta abordagem**: (a) o lock não é liberado automaticamente por um processo de limpeza (linhas expiradas só somem quando um novo `try_acquire` do mesmo equipamento roda o `UPSERT` — em prática nunca acumula mais que 1 linha por equipamento, então não é um vazamento real); (b) diferente de um TTL nativo do Redis, a expiração aqui é **verificada na leitura** (`WHERE expires_at <= now`), não expurgada em background — irrelevante para o volume atual (1 linha por ativo simulado), mas não escalaria da mesma forma para milhares de equipamentos sem um índice dedicado em `expires_at` (não criado nesta task — não necessário no volume atual).

#### Injeção de relógio para testes determinísticos

`TelegramAlertRateLimiter(clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc))` — o teste de limite de TTL (`test_notifications.py`) substitui `clock` por uma função que lê de um `dict` mutável, avançando o "tempo" para `t=0`, `+5min`, `+14min59s`, `+15min` sem nenhum `sleep()` real (suíte inteira roda em milissegundos).

#### Concorrência — prova de exclusão mútua real

Teste dedicado dispara **duas chamadas concorrentes reais** de `try_acquire("mesmo-equipamento")` via `asyncio.gather`, contra o mesmo banco SQLite compartilhado (`StaticPool`), e verifica `sorted(resultados) == [False, True]` — exatamente uma das duas adquire o lock, nunca as duas, nunca nenhuma. A atomicidade vem do `INSERT ... ON CONFLICT` ser uma única instrução SQL avaliada pelo motor do banco, não de qualquer lock em memória do Python (que não protegeria contra múltiplos workers/processos do Uvicorn).

#### Dashboard URL — construção segura (anti open-redirect)

`CriticalFailureNotificationService._build_dashboard_url` monta a URL **exclusivamente** a partir de `settings.dashboard_url` (config do operador, variável de ambiente `DASHBOARD_URL`) concatenada com um path fixo `/sensors/{equipment_id}`, onde `equipment_id` vem sempre do **estado interno do pipeline** (nunca da predição do modelo ou da saída do LLM). Nenhum campo do payload de predição, do MCP ou do Ollama jamais é lido para compor esta URL — não há como injetar um domínio externo através de nenhum desses caminhos.

#### Proteção do token

`TELEGRAM_BOT_TOKEN` nunca aparece em log: a URL completa (que carrega o token no path, convenção da Bot API — `.../bot<TOKEN>/sendMessage`) nunca é logada; em erro HTTP, só `status_code` é logado (nunca o corpo da resposta, que em alguns erros 4xx pode ecoar dados da requisição de volta). Testado explicitamente (`test_notifications.py`, teste parametrizado que varre todos os `caplog` de todos os cenários de falha e garante que a substring do token nunca aparece).

#### Criando o Bot do Telegram (BotFather)

1. Abra uma conversa com [@BotFather](https://t.me/BotFather) no Telegram.
2. Envie `/newbot`, escolha um nome de exibição e um `username` terminado em `bot` (ex.: `predictiq_alerts_bot`).
3. O BotFather devolve o token no formato `123456789:AAdefault-example-do-not-use-this-token` — copie para `TELEGRAM_BOT_TOKEN` no `.env` (nunca commitar este valor).
4. Para descobrir o `TELEGRAM_CHAT_ID`: envie qualquer mensagem para o bot recém-criado, depois abra `https://api.telegram.org/bot<TOKEN>/getUpdates` no navegador e leia `result[0].message.chat.id` (número, pode ser negativo para grupos).
5. Preencha `TELEGRAM_CHAT_ID` no `.env` e reinicie o backend (`docker compose up -d --force-recreate api`).

Sem `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` configurados, `notify_if_critical` simplesmente loga `telegram_config_missing` e não faz nenhuma tentativa de rede — o restante do pipeline (predição, alerta WS, sugestão de manutenção) continua funcionando normalmente.

#### Variáveis de ambiente (RF-24)

| Variável | Obrigatória | Default | Descrição |
|---|---|---|---|
| `TELEGRAM_BOT_TOKEN` | Não* | _(vazio)_ | Token do BotFather. *Sem ele, notificação fica desativada (não é erro) |
| `TELEGRAM_CHAT_ID` | Não* | _(vazio)_ | Chat/grupo de destino. *Mesma regra acima |
| `TELEGRAM_API_BASE_URL` | Não | `https://api.telegram.org` | Só para testes/mock — produção não precisa mudar |
| `TELEGRAM_CLIENT_TIMEOUT_SECONDS` | Não | `10.0` | Timeout do HTTP client do adapter |
| `DASHBOARD_URL` | Não | `http://localhost` | Base da URL do alerta — trocar para o domínio real em produção |
| `CRITICAL_FAILURE_RATE_LIMIT_SECONDS` | Não | `900` | TTL do rate limit (15 min) |
| `DEFAULT_EQUIPMENT_ID` | Não | `APU-Trem-042` | Mesmo ID já usado na rota do frontend `/sensors/APU-Trem-042` |
| `DEFAULT_EQUIPMENT_NAME` | Não | `Compressor de Ar Industrial (MetroPT-3)` | Nome exibido na mensagem do Telegram |

#### Testes

```bash
docker compose exec api pytest tests/test_notifications.py -v   # 35 testes
```

Cobre: `TelegramNotificationAdapter` (sucesso, config ausente, timeout, HTTP não-200, erro de conexão, JSON inválido, `ok: false`, token nunca aparece em log); `TelegramAlertRateLimiter` (1º alerta passa, 2º bloqueado, equipamentos diferentes não se bloqueiam mutuamente, `release()` permite retry imediato, limite de TTL nos 4 pontos do critério de aceite, concorrência real via `asyncio.gather`); `CriticalFailureNotificationService` (limiar nos 7 valores do critério de aceite, rate-limit impede chamada ao Telegram, envio bem-sucedido não libera o lock, falha do Telegram libera o lock e não propaga exceção, exceção inesperada não propaga, URL do dashboard construída corretamente).

#### Validação real de infraestrutura (sem Telegram real)

- Migração `0002_create_telegram_alert_locks_table` aplicada de verdade (`docker compose exec api alembic upgrade head`) e a tabela `telegram_alert_locks` inspecionada via `psql \d telegram_alert_locks` no Postgres real do projeto.
- Concorrência atômica provada contra o Postgres real (além do teste automatizado contra SQLite): `asyncio.gather` de dois `try_acquire` simultâneos para o mesmo equipamento, confirmando exatamente um `True`.
- Cadeia real `get_alert_service()` → `AlertService.process_prediction()` → `CriticalFailureNotificationService` exercitada com payloads sintéticos de alta probabilidade (0.90/0.92/0.80) diretamente contra o singleton real de produção (sem token real configurado — validou o caminho "config ausente, não derruba o pipeline").
- Caminho de sucesso/falha do Telegram validado com classes reais (`AlertService`, `CriticalFailureNotificationService`, `TelegramNotificationAdapter`) e só a chamada HTTP (`httpx.AsyncClient.post`) mockada: 1ª chamada envia e mantém o lock; 2ª chamada para o mesmo equipamento é bloqueada pelo rate limit e o Telegram **não** é chamado de novo (`await_count == 1` nas duas tentativas).
- **Telegram real (API pública) não foi testado** — não há `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` reais disponíveis neste ambiente de desenvolvimento. Todos os testes de HTTP usam mock (`respx`/`unittest.mock`) ou um `TELEGRAM_API_BASE_URL` apontando para um servidor fake — nenhum resultado de envio real foi fabricado ou assumido como sucesso.
- Simulador restaurado para `NORMAL` e `telegram_alert_locks` confirmada vazia (0 linhas) ao final da validação manual.

### 4.11. Configuração de alertas — página `/settings/alerts` (RF-25 / RNF-49)

**O que é**: uma página (`apps/frontend/app/settings/alerts`) onde o operador ajusta, via slider, o limiar que dispara a notificação crítica (RF-24) e liga/desliga cada **canal de notificação** — Telegram e/ou e-mail (via [Resend](https://resend.com)) — sem precisar editar `.env`/reiniciar o backend. Um botão **Testar Notificação** valida os canais habilitados sem depender de uma predição real.

> **Configuração GLOBAL, não por usuário.** O projeto não possui nenhum sistema de autenticação/usuários (auditado explicitamente antes desta task — só existe o token de admin compartilhado do RF-11, binário, sem identidade individual). Por isso `alert_settings` é uma tabela **singleton** (uma única linha para o sistema inteiro), protegida pelo mesmo `X-Admin-Token` já usado por `/models` — nenhuma autenticação nova foi criada.

> **E-mail é um canal novo.** Auditoria explícita antes desta task confirmou que **nenhuma integração de e-mail existia no projeto** (nem Resend, nem SMTP, nem qualquer outro provedor) — o `EmailNotificationAdapter` introduzido aqui é o primeiro canal de e-mail do PredictIQ, não uma reintegração de algo já existente.

```mermaid
flowchart TD
    UI["/settings/alerts<br/>AlertSettingsForm"] -->|"GET"| EP1["GET /v1/settings/alerts"]
    UI -->|"PUT ao salvar"| EP2["PUT /v1/settings/alerts"]
    EP1 --> SVC["AlertSettingsService"]
    EP2 --> SVC
    SVC --> DB[("alert_settings<br/>singleton, id=1<br/>threshold + canais + e-mail")]
    SVC -.->|"get_settings()"| CRIT["CriticalFailureNotificationService (RF-24)"]
    CRIT -->|"telegram_enabled"| TG["TelegramNotificationAdapter"]
    CRIT -->|"email_enabled + alert_email"| EM["EmailNotificationAdapter (Resend)"]
    UI -->|"Testar Notificação"| EP3["POST /v1/settings/alerts/test"]
    EP3 --> NTS["NotificationTestService"]
    NTS -->|"rate limit próprio, 10s"| LOCK[("telegram_alert_locks<br/>chave reservada __settings_notification_test__")]
    NTS -->|"só canais habilitados"| TG
    NTS -->|"só canais habilitados"| EM
```

#### Threshold — o que o slider representa

**Escala do slider — risco relativo ao modelo ativo.** Cada modelo tem o próprio limiar calibrado (MLP 0,06 … XGBoost 0,98), então uma probabilidade bruta fixa (85 %) nunca era atingida por modelos de limiar baixo e o aviso crítico não saía. O valor configurado é um **nível de risco** na mesma escala do painel (`apps/backend/src/core/risk.py` e `apps/frontend/lib/risk-thresholds.ts`): `risco = 0,65·p/limiar` abaixo do limiar e `0,65 + 0,35·(p − limiar)/(1 − limiar)` acima. **65 % = o modelo decide falha** (o painel mostra CRÍTICO); 85 % exige evidência mais forte; 50 % ainda notifica na faixa de ALERTA. A tela mostra a probabilidade equivalente para o modelo ativo (ex.: Random Forest v3, limiar 0,694 → 85 % ≈ P ≥ 0,87, próximo da regra antiga). Recomendado: **65 %** quando o modelo ativo é uma rede (MLP/BiLSTM/PatchTST/TCN). Sem limiar do modelo (chamadas antigas), vale a regra original `probability > nível`.

O slider (`0.5`–`0.95`) configura o **mesmo limiar de falha crítica do RF-24** (`CRITICAL_FAILURE_THRESHOLD`) — não um novo tipo de alerta. Essa decisão vem diretamente do enunciado da task (que amarra o RF-25 ao `CRITICAL_FAILURE_THRESHOLD = 0.85` do RF-24 e manda preservar `0.85` como default) e do fato de o botão "Testar Notificação" só fazer sentido para os canais Telegram/e-mail. `CriticalFailureNotificationService._resolve_settings()` agora lê `AlertSettingsService.get_settings()` a cada predição: usa o valor salvo (threshold + canais) se existir, ou os defaults do RF-24 (`0.85`, Telegram ligado, e-mail desligado) se nunca configurado — o comportamento do RF-14 (alerta WebSocket, `ALERT_PROBABILITY_THRESHOLD = 0.70`) **não é afetado** por esta task.

#### Banco — singleton real, não "combinado por convenção"

`alert_settings` (migração `0003`) tem `id` travado em `1` por `CHECK (id = 1)` — combinado com a chave primária, é fisicamente impossível ter uma segunda linha, não é uma regra só respeitada pelo código da aplicação. Reforçados também por CHECK constraint no próprio banco (defesa em profundidade — a primeira barreira é sempre a validação do Pydantic, que já devolve 422 antes de qualquer SQL rodar):

| Constraint | Regra |
|---|---|
| `ck_alert_settings_singleton` | `id = 1` |
| `ck_alert_settings_threshold_range` | `0.5 <= alert_threshold <= 0.95` |
| `ck_alert_settings_email_required_when_enabled` | `NOT email_enabled OR alert_email IS NOT NULL` |

`AlertSettingsService.upsert_settings` usa o mesmo padrão de UPSERT atômico do RF-24 (`INSERT ... ON CONFLICT (id) DO UPDATE ... RETURNING`, dialect-aware Postgres/SQLite) — salvar de novo sempre atualiza a mesma linha, nunca cria uma nova. `get_settings()` nunca cria a linha (sem efeito colateral numa leitura) — antes do primeiro `PUT`, devolve os defaults sem tocar no banco. `get_threshold()`/`upsert_threshold()` (RF-24) continuam funcionando — implementados sobre `get_settings()`/`upsert_settings()`, preservando os campos de canal já salvos quando só o limiar é alterado por esse caminho legado.

#### Canais de notificação — Telegram e e-mail (Resend)

| Campo | Default | Descrição |
|---|---|---|
| `telegram_enabled` | `true` | Reaproveita o `TelegramNotificationAdapter` do RF-24 — nenhum cliente novo |
| `email_enabled` | `false` | Novo canal — `EmailNotificationAdapter`, API REST do Resend via `httpx` puro (sem SDK, mesmo estilo do Telegram) |
| `alert_email` | `null` | Obrigatório quando `email_enabled=true` (Pydantic `EmailStr` + CHECK constraint) |

**O frontend nunca configura credenciais** — só os toggles ON/OFF e o endereço de e-mail. `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`/`RESEND_API_KEY` continuam exclusivamente em variáveis de ambiente do backend (RF-24 §2, mesma regra estendida ao Resend).

**Falha parcial de canais** (RF-25 §17) — um canal falhar nunca impede a tentativa do outro. `CriticalFailureNotificationService.notify_if_critical` tenta Telegram e e-mail independentemente e só libera o rate limit (permitindo retry) se **nenhum** dos canais habilitados enviou com sucesso; se ao menos um funcionou, a janela de 15 min é mantida (evita reenviar o mesmo alerta pelo canal que já funcionou). O mesmo raciocínio vale para `NotificationTestService`: a resposta de sucesso mostra o resultado por canal (ex.: `"Telegram: enviado · E-mail: falhou"`) — só retorna erro (502) se **todos** os canais habilitados falharem, e erro (400) se **nenhum** canal estiver habilitado.

#### Endpoints

| Método | Rota | Auth | Descrição |
|---|---|---|---|
| `GET` | `/v1/settings/alerts` | `X-Admin-Token` | Configuração atual, ou os defaults se nunca salva |
| `PUT` | `/v1/settings/alerts` | `X-Admin-Token` | Valida threshold (`0.5–0.95`) e e-mail (formato + obrigatório se habilitado) — 422 caso contrário; persiste; devolve a configuração salva |
| `POST` | `/v1/settings/alerts/test` | `X-Admin-Token` | Testa só os canais habilitados — 400 se nenhum habilitado, 502 se todos falharem |

Exemplo de `GET`/`PUT`:

```json
{
  "alert_threshold": 0.75,
  "telegram_enabled": true,
  "email_enabled": true,
  "alert_email": "alertas@empresa.com.br"
}
```

#### Botão "Testar Notificação" — reaproveita os adapters, rate limit próprio

Testa exatamente os canais habilitados na configuração **já salva** (não o rascunho não salvo na tela) via `TelegramNotificationAdapter.send_test_notification()`/`EmailNotificationAdapter.send_test_email()` — mesmos clientes HTTP do fluxo real, mensagens claramente marcadas como teste (nunca o texto de falha crítica real). **Nunca** aciona `CriticalFailureNotificationService`/`AlertService` — não cria alerta no histórico, não consome uma predição real, não afeta nenhum equipamento.

Rate limiter **separado** do de falha crítica: mesma classe `TelegramAlertRateLimiter`, mesma tabela `telegram_alert_locks`, mas uma instância com TTL de 10s (só anti-duplo-clique) e uma chave reservada (`__settings_notification_test__`) que nunca colide com um `equipment_id` real — um clique manual não pode consumir a janela de 15 min que protegeria um alerta crítico genuíno do mesmo equipamento logo em seguida. Uma falha do teste libera o lock imediatamente (permite corrigir a configuração e tentar de novo sem esperar); `TELEGRAM_BOT_TOKEN`/`RESEND_API_KEY` nunca aparecem na resposta HTTP nem em log.

#### Variáveis de ambiente — Resend (novas nesta task)

| Variável | Obrigatória | Default | Descrição |
|---|---|---|---|
| `RESEND_API_KEY` | Não* | _(vazio)_ | API key do Resend. *Sem ela, o canal de e-mail fica desativado (não é erro) |
| `RESEND_FROM_EMAIL` | Não | `PredictIQ <alerts@predictiq.dev>` | Precisa ser um remetente de domínio verificado no Resend em produção |
| `RESEND_API_BASE_URL` | Não | `https://api.resend.com` | Só para testes/mock |
| `RESEND_CLIENT_TIMEOUT_SECONDS` | Não | `10.0` | Timeout do HTTP client do adapter |

Variáveis do Telegram (`TELEGRAM_*`) inalteradas — ver §4.10.

#### Testes

```bash
docker compose exec api pytest tests/test_alert_settings.py -v   # 46 testes (service, HTTP, validação de e-mail, canais, integração real com RF-24, rate limit do teste)
docker compose exec frontend pnpm exec vitest run __tests__/alert-settings-form.test.tsx   # 22 testes
```

#### Validação real (E2E, sem mocks de rede)

Executado contra o ambiente real (Postgres real, backend real, frontend real, via navegador): abrir `/settings/alerts` → mostra `85%`/Telegram ligado/e-mail desligado (defaults, nenhuma config salva); habilitar o switch de e-mail → campo de endereço aparece, botão "Salvar" fica desabilitado com "Informe um e-mail válido..." até um endereço válido ser digitado; digitar `operador@predictiq-dev.com` → "Salvar configurações" habilita → clicar → "Configuração salva." exibida → `SELECT * FROM alert_settings` no Postgres real confirma `telegram_enabled=t, email_enabled=t, alert_email='operador@predictiq-dev.com'`. `Testar Notificação` (sem `TELEGRAM_BOT_TOKEN`/`RESEND_API_KEY` reais neste ambiente) → `502`, log do backend mostra `telegram_config_missing` + `resend_config_missing` separadamente e a resposta combinada `"Telegram: falhou · E-mail: falhou"`, botão vira "Tentar novamente". Validado também via chamada direta à API: desabilitar os dois canais → `POST /test` retorna `400 Nenhum canal de notificação está habilitado.`. `telegram_alert_locks` confirmada vazia (0 linhas) ao final. Configuração devolvida aos defaults do RF-24 (`0.85`, Telegram ligado, e-mail desligado) ao fim da validação.

**Telegram e e-mail reais não foram testados** — nenhuma credencial real (`TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`/`RESEND_API_KEY`) disponível neste ambiente de desenvolvimento (mesma limitação já documentada no RF-24 para o Telegram).

#### Limitações conhecidas

- Sem sistema de usuários no projeto, a configuração é **global** — se o projeto ganhar autenticação multiusuário no futuro, `alert_settings` precisará de uma migração para sair do modelo singleton (`id` fixo) para um modelo por usuário/tenant.
- `RESEND_FROM_EMAIL` usa um domínio placeholder (`predictiq.dev`) — precisa ser trocado para um domínio verificado no Resend antes de qualquer envio real funcionar em produção.

### 4.12. Fila assíncrona de notificações — Celery + Redis (RNF-50 / RNF-51)

**O que é**: o ENVIO real das notificações críticas (RF-24/RF-25 — as chamadas de rede ao Telegram/Resend, que podem levar segundos ou dar timeout) deixou de acontecer dentro do caminho síncrono da inferência. `CriticalFailureNotificationService.notify_if_critical()` continua decidindo se dispara (threshold) e adquirindo o rate limit (Postgres, atômico, inalterado) — mas em vez de chamar os adapters diretamente, **enfileira** um payload serializável via Celery e retorna imediatamente. O envio de fato acontece depois, num processo separado (`celery-worker`), consumindo da fila via Redis.

> **Auditoria antes desta task**: nenhum Celery/Redis existia no projeto. O rate limiter do RF-24 usa Postgres deliberadamente (ver §4.10) — este Redis é **só o broker do Celery**, nunca um substituto do Postgres nem de nenhum outro dado do domínio.

```mermaid
flowchart TD
    PRED["Predição crítica<br/>(probability > threshold)"] --> AS["AlertService.process_prediction()"]
    AS --> CFS["CriticalFailureNotificationService.notify_if_critical()"]
    CFS -->|"threshold + rate limit<br/>(Postgres, síncrono, inalterado)"| DECIDE{"adquiriu o lock?"}
    DECIDE -->|"não"| SKIP["nada acontece"]
    DECIDE -->|"sim"| ENQUEUE["enqueue_notification(payload)<br/>.delay() — RETORNA JÁ"]
    ENQUEUE -.->|"processo separado"| REDIS[("Redis<br/>broker")]
    REDIS --> WORKER["celery-worker<br/>(container próprio)"]
    WORKER --> DISPATCH["dispatch_channels()<br/>MESMA lógica do RF-24/RF-25"]
    DISPATCH -->|"telegram_enabled"| TG["TelegramNotificationAdapter"]
    DISPATCH -->|"email_enabled + alert_email"| EM["EmailNotificationAdapter"]
```

#### Por que Celery — o que exatamente deixou de bloquear

Antes: `notify_if_critical` chamava `adapter.send_critical_failure(...)`/`email_adapter.send_critical_failure_email(...)` diretamente, com `await` — se o Telegram ou o Resend demorassem (rede lenta, timeout de 10s configurado em `TELEGRAM_CLIENT_TIMEOUT_SECONDS`/`RESEND_CLIENT_TIMEOUT_SECONDS`), a predição inteira (`AlertService.process_prediction`, chamada pelo `InferencePipelineService` a cada tick) ficava presa esperando. Depois: o mesmo método monta um `dict` só com tipos serializáveis (`equipment_id`, `probability`, `timestamp`, `dashboard_url`, flags de canal, `alert_email`) e chama `enqueue_notification(payload)` — uma função síncrona que só publica a mensagem no Redis (`Celery.delay()`), sem esperar o consumo. Medição real (ver "Validação real" abaixo): **94 ms** para uma predição crítica completa (decisão + rate limit + enqueue) contra o pipeline de produção real, quando o envio de fato (que teria tentado o Telegram e recebido "configuração ausente") aconteceu **depois**, no worker, em processo separado.

#### Onde cada responsabilidade ficou (nada de RF-24/RF-25 mudou de lugar)

| Responsabilidade | Onde | Mudou? |
|---|---|---|
| Ler threshold/canais configurados | `AlertSettingsService.get_settings()` | Não — mesmo lugar, RF-25 |
| Decidir disparar (`probability > threshold`) | `CriticalFailureNotificationService.notify_if_critical()` | Não — mesmo método, síncrono |
| Adquirir o rate limit (Postgres, atômico) | `TelegramAlertRateLimiter.try_acquire()` | Não — continua **antes** do enqueue, no processo web, exatamente como antes (garante "no máximo um envio por janela" sem depender de idempotência na fila) |
| Enviar ao Telegram/e-mail (chamada de rede) | `dispatch_channels()` — extraído do que antes era o final de `notify_if_critical` | **Sim** — agora roda no `celery-worker`, não mais no processo web |
| Liberar o rate limit se todos os canais falharem | `dispatch_channels()` (dentro do `release()`) | Não — mesma regra, só o processo mudou |

`dispatch_channels()` é a MESMA lógica de fan-out/falha-parcial (RF-25 §17) reaproveitada por dois caminhos: o fallback síncrono (`enqueue_notification=None`, usado por **todos os testes existentes de RF-24/RF-25 sem nenhuma alteração**) e a task do Celery (produção real) — nenhuma regra de negócio duplicada entre os dois.

#### Celery — configuração

`src/core/celery_app.py`: broker Redis (`CELERY_BROKER_URL`), `task_serializer="json"`/`accept_content=["json"]` (**nunca pickle** — evita execução arbitrária de código a partir de uma mensagem da fila), `task_ignore_result=True` e **sem result backend** (fire-and-forget deliberado — nenhum código deste projeto precisa ler de volta o resultado de uma task; adicionar um result backend sem essa necessidade seria complexidade sem benefício real). `broker_connection_retry_on_startup=True` explícito (Celery 6.0 muda o default) — tolera o `celery-worker`/`api` subirem antes do healthcheck do Redis terminar.

#### `celery-worker` — o worker

Container próprio no `docker-compose.yml`, **mesma imagem do backend** (`build: ./apps/backend`, mesmo `Dockerfile`, mesmo bind mount de código) — reaproveita 100% do código já existente, não é uma segunda aplicação nem sobe um servidor HTTP. Comando: `celery -A src.core.celery_app worker --loglevel=info`. `depends_on` Postgres e Redis saudáveis (mesmo `condition: service_healthy` já usado por `api`).

`src/tasks/notification_tasks.py` reconstrói os adapters (`TelegramNotificationAdapter`, `EmailNotificationAdapter`, `TelegramAlertRateLimiter`) **dentro do processo do worker**, a partir das MESMAS variáveis de ambiente do processo web — os adapters do processo web nunca atravessam o broker (não são serializáveis).

> **Detalhe de engenharia não óbvio**: cada execução da task roda `asyncio.run(...)` (Celery é síncrono por padrão; o código de domínio é `async`) — cada chamada cria um **novo event loop**. O `engine` async do SQLAlchemy é um singleton de módulo (`core/database.py`, compartilhado com o processo web) — sem cuidado, a SEGUNDA task executada por um worker de vida longa quebraria ao tentar reutilizar uma conexão asyncpg aberta no loop da PRIMEIRA (`RuntimeError: Future attached to a different loop`). Corrigido chamando `engine.dispose()` ao final de cada task (fecha as conexões ainda dentro do loop atual, seguro; a próxima task, em loop novo, abre conexões sob demanda). Validado na prática: 3 tasks reais em sequência no mesmo worker, sem erro (ver "Validação real" abaixo).

#### Redis no Docker

Imagem oficial `redis:7-alpine`, `healthcheck` via `redis-cli ping` (mesmo padrão de timing do healthcheck do Postgres). **Sem `ports:`** — só `expose: 6379` (mesmo padrão de `api`/`frontend`/`mcp-server`), nunca alcançável fora da rede Docker interna. **Sem volume persistente** — decisão deliberada: o broker é uma fila de trabalho efêmera (`task_ignore_result=True`), a decisão de negócio (threshold + rate limit) já foi tomada e persistida no Postgres *antes* do enqueue, então perder uma mensagem ainda não consumida num restart do Redis não perde nenhum dado de domínio — só, na pior hipótese, uma notificação que teria sido enviada. Sem `restart:` — mesma convenção do `db` (nenhum serviço deste projeto define uma restart policy hoje).

#### Testes

```bash
docker compose exec api pytest tests/test_celery_notifications.py -v   # 13 testes
```

Cobre: task registrada no app Celery (§9.1); payload 100% serializável em JSON (§9.2); `notify_if_critical` enfileira em vez de chamar o adapter diretamente, e só enfileira se o rate limit foi adquirido (§9.3); **prova de não bloqueio** — `process_prediction()` com um adapter artificialmente lento (`asyncio.sleep`) retorna em <200ms com enqueue, contra ≥300ms no caminho antigo sem Celery, mesmo teste, mesma latência artificial (§9.4); execução direta da task chamando o adapter certo (§9.5); falha do adapter dentro da task não propaga e libera o rate limit (§9.6); Telegram + e-mail juntos continuam sendo tentados pela task (§9.7); nunca pickle; nenhuma credencial no payload ou nos logs.

#### Validação real (E2E, Docker real — sem mocks)

Executado contra `docker compose up -d redis celery-worker api` real: `celery-worker` conectou (`Connected to redis://redis:6379/0`) e registrou a task (`[tasks] . notifications.send_critical_failure`) no boot. Enfileiradas 3 tasks reais via `send_critical_failure_notification_task.delay(payload)` dentro do container `api` (broker real, sem mock) — o worker **recebeu** (`Task ... received`), **executou** (`notification_task_received` → `telegram_config_missing` → `critical_failure_telegram_failed` → `telegram_rate_limit_released` → `notification_task_completed`) e **concluiu com sucesso** (`Task ... succeeded in 0.03–0.06s`) as 3, incluindo duas seguidas no MESMO worker de vida longa (prova de que o `engine.dispose()` evita o bug de event loop). `telegram_alert_locks` confirmada vazia ao final (rate limit corretamente liberado pelas 3 falhas simuladas — sem `TELEGRAM_BOT_TOKEN` real).

**Prova de não bloqueio contra o pipeline de produção real** (não só o teste automatizado): chamado `get_alert_service().process_prediction({"probability": 0.93, ...})` — o singleton REAL, com Postgres e Redis reais — `process_prediction` retornou em **94.4 ms**; o envio (que falhou por falta de token, como esperado) aconteceu depois, no log do `celery-worker`, em processo totalmente separado.

**Telegram/Resend reais não foram testados** — mesma limitação já documentada no RF-24/RF-25 (nenhuma credencial real neste ambiente). O objetivo desta task — provar `producer -> Redis -> celery-worker -> task` e o desacoplamento do caminho de inferência — foi validado de ponta a ponta com infraestrutura 100% real.

#### Limitações conhecidas

- Sem retry automático (`max_retries=0`, deliberado — ver docstring da task): uma falha de rede não tenta de novo sozinha; a próxima predição crítica real do mesmo equipamento (após o rate limit liberado) é o mecanismo de retry natural. Reavaliar se o volume de falhas transitórias justificar um retry com backoff no futuro.
- `celery-worker` depende de Postgres/Redis saudáveis no `docker-compose.yml`, mas **não** espera a migração Alembic do `api` terminar (`depends_on` não sincroniza com o comando interno de outro serviço) — na prática irrelevante, pois nenhuma task real é enfileirada antes do `api` (e seu `alembic upgrade head`) terminar de subir.
- Sem result backend — o processo web nunca sabe se uma notificação específica foi entregue com sucesso (só os logs do worker mostram isso). Aceitável dado o design fire-and-forget desta task; um result backend (ex.: o mesmo Redis) poderia ser adicionado depois se essa visibilidade se tornar necessária.

### 4.13. Suíte de integração do pipeline completo — RF-26 / RNF-52

**O que é**: `apps/backend/tests/test_full_pipeline.py` — uma suíte de integração que atravessa as fronteiras reais entre todos os subsistemas construídos nas tasks anteriores, provando que continuam funcionando **em conjunto**, não só isoladamente: Detecção → `AlertService` → RF-14 (alerta WebSocket) + RF-24/25 (decisão de falha crítica) → RNF-50 (enfileiramento Celery, nunca envio síncrono) → task real; e, do mesmo evento, `MaintenanceSuggestionService` → MCP/RF-20-21 → LLM/RF-22 → plano validado.

> **Achado de auditoria (não uma limitação inventada para o teste)**: `MaintenanceSuggestionService` nunca é chamado a partir de `AlertService`/`CriticalFailureNotificationService` em produção — confirmado por busca em todo `src/`, o único ponto de construção é `routers/maintenance.py`, acionado sob demanda pelo frontend (RF-22/23). Os dois "ramos" do diagrama abaixo são hoje fluxos **independentes** que só compartilham a mesma predição de origem, não uma cadeia de chamadas única. A suíte exercita os dois ramos a partir do mesmo evento determinístico de detecção, sem inventar uma integração direta que não existe no código real.

```mermaid
flowchart TD
    SENSOR["Sensor Data<br/>(determinístico)"] --> DETECT["Detecção<br/>(contrato exato de InferencePipelineService)"]
    DETECT --> AS["AlertService.process_prediction()"]
    AS -->|"RF-14: > 0.70"| WS["broadcast_alert() — WebSocket"]
    AS --> CFS["CriticalFailureNotificationService<br/>RF-24/25: risco ≥ nível (§4.11)"]
    CFS -->|"RNF-50"| ENQ["enqueue_notification() — NUNCA síncrono"]
    ENQ -.->|"testado via chamada direta e controlada"| TASK["celery-worker task"]
    TASK --> ADAPT["Telegram/EmailNotificationAdapter (mockados)"]

    DETECT -.->|"ramo independente, mesma detecção"| MS["MaintenanceSuggestionService.suggest()<br/>RF-22/23: evento ≥ limiar do modelo"]
    MS --> MCP["MCPSearchClient (mockado na fronteira real)"]
    MCP --> LLM["OllamaClient (mockado)"]
    LLM --> PLAN["Markdown validado + referências"]
```

#### Por que o MCP é mockado, não um vetor store real neste arquivo

`SemanticSearchService`/vetor store vivem em `apps/mcp-server` — pacote Python e container Docker inteiramente separados de `apps/backend`, sem `sentence-transformers`/`torch` (nem, antes da RNF-62, `chromadb`) nas dependências do backend (confirmado — nada disso está instalado no container `api`). O backend só fala com o MCP pela rede (`MCPSearchClient`, protocolo streamable-http), nunca em processo. Mockar em `MCPSearchClient.search_maintenance_manual()` é o **menor ponto de integração real** — a fronteira que `MaintenanceSuggestionService` de fato usa — evitando tanto reimplementar a lógica de cosine similarity (duplicação de produção) quanto inflar o backend com uma dependência pesada só para um teste (mesma classe de problema já documentada para o `mcp-server` no §14 "Limitações conhecidas" do torch/CUDA).

A cobertura real e determinística da busca semântica com um vetor store efêmero — a que os itens 3-5 do enunciado desta task pediam — já existe em `apps/mcp-server/tests/test_semantic_search.py` (RF-21) e foi **estendida** nesta mesma task com `test_distinguishes_pump_motor_and_irrelevant_queries_deterministically`: um modelo de embeddings fake mas sensível ao conteúdo (ao contrário do `_FixedVectorModel` original, que ignora o texto) prova, com um vetor store real em diretório temporário, que uma consulta sobre bomba recupera só o manual de bomba, uma sobre motor só o de motor, e uma irrelevante não recupera nada.

#### RF-26 — limite de 5 segundos

Medido com `time.perf_counter()` no teste principal (`test_full_pipeline_critical_prediction`) — **3.1 ms** medidos numa execução isolada, muito abaixo do limite. O gate mede a orquestração real (threshold → rate limit → enqueue → chamada MCP → montagem de prompt → validação de Markdown) — o LLM é mockado e retorna instantaneamente, então o tempo de geração REAL do Ollama (segundos, medido separadamente em `benchmark_maintenance_suggestion.py`, RF-22) está deliberadamente fora desta medição.

#### RNF-52 — determinismo

Sem `random`/`uuid4` sem controle, sem `datetime.now()` nas entradas do teste (timestamps/queries/scores fixos), sem download de modelo, sem Ollama/MCP/Telegram/Resend/Redis/Postgres reais. `AlertService.process_prediction` (código de produção, inalterado) gera internamente um `message_id` (`uuid4()`) e um timestamp de servidor (`datetime.now()`) — nenhuma asserção do teste depende do valor exato desses dois campos: RNF-52 exige que as **entradas** do teste sejam determinísticas, não que código de produção pré-existente pare de usar relógio/uuid real internamente. Executado duas vezes em sequência durante a validação desta task — resultado idêntico (7 passed) nas duas.

#### Fallbacks testados

| Cenário | Comportamento real confirmado |
|---|---|
| LLM indisponível (`OllamaUnavailableError`) | `suggest()` propaga a exceção estruturada (sem try/except nesse caminho) — nenhum plano fabricado. O MCP já havia sido consultado com sucesso antes (falha isolada ao LLM) |
| MCP indisponível (`MCPUnavailableError`) | `suggest()` propaga a exceção — o Ollama nunca chega a ser chamado sem contexto |
| Nenhum manual indexado (Chroma vazio → `results: []`) | `MaintenanceSuggestionService` **não tem** curto-circuito para contexto vazio — o Ollama É chamado mesmo assim, com um placeholder no prompt; a System Prompt (Regra 4) instrui o modelo a declarar isso em "Limitações" em vez de inventar. `references` fica vazio |
| Predição abaixo de RF-14/RF-22 (0.65) | Nem WS, nem MCP, nem LLM, nem enqueue |
| Predição entre RF-22 (0.70) e RF-24 (0.85) — ex. 0.80 | **Sugestão de manutenção DISPARA** (MCP/LLM chamados), mas a notificação crítica **não é enfileirada** — prova de que os dois limiares são realmente independentes (ver nota de auditoria abaixo) |

> **Nota sobre o valor `0.80`**: o enunciado original desta task usa `0.80` como exemplo de "abaixo do threshold" partindo da premissa de um único limiar para todo o pipeline. A auditoria confirmou que RF-22 (`MAINTENANCE_SUGGESTION_THRESHOLD = 0.70`) e RF-24 (`CRITICAL_FAILURE_THRESHOLD = 0.85`) são constantes independentes (documentado desde o RF-24). O teste reflete o comportamento real do projeto em vez de forçar a premissa do enunciado.

#### Celery — enqueue validado com a task real

`test_enqueued_payload_is_consumed_by_the_real_celery_task` usa o payload exato que o passo de notificação produziria e chama `send_critical_failure_notification_task(...)` diretamente (sem broker/worker reais, RNF-52) para fechar o loop `pipeline -> enqueue -> task -> adapter`. Roda como função síncrona (não `async def`) de propósito — a task real faz `asyncio.run(...)` internamente, e chamar isso de dentro do event loop do pytest-asyncio replicaria um erro que um worker Celery real (processo síncrono) nunca teria.

#### Testes e CI

```bash
docker compose exec api pytest tests/test_full_pipeline.py -v   # 7 testes
```

Adicionado como step isolado no job `test-python` existente do `.github/workflows/ci.yml` (não um workflow novo) — **não** reabilita o step geral de `pytest` daquele job, que segue comentado desde a criação do CI (fora do escopo desta task: reabilitá-lo exigiria provisionar Postgres no runner para as dezenas de testes pré-existentes que dependem dele, um trabalho maior e não relacionado). `test_full_pipeline.py` é 100% determinístico e não depende de nenhum serviço externo, então é seguro rodá-lo isoladamente no CI hoje.

### 4.14. Cobertura E2E/visual — Assistente de Manutenção e Configurações de Alertas (RNF-53 / RNF-54)

**O que é**: dois specs Playwright que exercitam a aplicação como um usuário real (clicar, preencher, observar loading/streaming/erro) contra os dois painéis construídos nas tasks anteriores — o Assistente de Manutenção (RF-22/23) e a página `/settings/alerts` (RF-25) — usando o Playwright + MSW **já existentes** no projeto (`playwright.config.ts`, `apps/frontend/e2e/`, `mocks/handlers.ts`, `MswProvider`), reutilizados e estendidos, não recriados.

> **Convenção de arquivo**: o enunciado desta task sugere `apps/frontend/tests/*.spec.ts`, mas o projeto já usa `apps/frontend/e2e/*.spec.ts` (`dashboard_flow.spec.ts`, `failure_alert.spec.ts`, RNF-16/17) — os dois novos specs seguem a convenção REAL já estabelecida.

#### Auditoria (RNF-54) — Anthropic não existe; a integração real é o Ollama

O enunciado desta task menciona "Anthropic", mas o projeto **nunca usou Anthropic** — confirmado por busca em todo o repositório (a única menção existente é uma negação explícita no docstring de `ollama_client.py`: *"nenhuma chamada a OpenAI/Anthropic/Gemini"*). A integração de LLM real é o **Ollama local** (Llama 3.2 3B, RF-22/RNF-46), consumida via streaming SSE (`fetch` + `ReadableStream`, RF-23/RNF-47). A fronteira mockada por MSW é exatamente essa — `POST /v1/maintenance/suggest/stream` — não uma integração Anthropic inventada. Telegram (RF-24) e e-mail/Resend (RF-25) — as integrações de notificação que o enunciado também menciona — **já existem de verdade** no projeto e foram mockadas em suas fronteiras reais (`POST /v1/settings/alerts/test`), sem substituição por nada diferente.

#### Endpoints reais interceptados (`mocks/handlers.ts`)

| Endpoint real | Usado por | Cenários (`window.__E2E_*_SCENARIO__`) |
|---|---|---|
| `GET /v1/settings/alerts` | `AlertSettingsForm` | default · `configured` · `get-error` |
| `PUT /v1/settings/alerts` | `AlertSettingsForm` | grava o payload em `window.__E2E_LAST_SETTINGS_PUT__` · `put-error` |
| `POST /v1/settings/alerts/test` | `AlertSettingsForm` (botão "Testar Notificação") | conta chamadas em `window.__E2E_TEST_NOTIFICATION_CALL_COUNT__` · `test-error` |
| `POST /v1/maintenance/suggest/stream` | `MaintenanceAssistant` (`useMaintenanceStream`) | default (plano da bomba) · `llm-error` · `no-manual` |

O corpo do stream é um `ReadableStream` **real** (não uma string única disfarçada) — os eventos SSE são enfileirados com um pequeno delay entre si (`sseStream()` em `handlers.ts`) para que os estados intermediários (`searching`/`generating`) tenham uma janela real de tempo para renderizar, exercitando o parser incremental de `maintenance-stream.ts` de verdade.

**Autenticação (item 19)**: auditado — `lib/api-client.ts` nunca envia `X-Admin-Token`, nem em produção (a proteção real depende do modo dev do RF-11). Nada para mockar do lado do browser; nenhuma autenticação paralela foi criada.

#### RNF-53 — Falha → Assistente → Reconhecimento

```mermaid
flowchart TD
    A["Dashboard: __E2E_SCENARIO__='critical'<br/>banner 'FALHA CRÍTICA DETECTADA' (RF-08)"] --> B["Usuário clica 'Assistente de IA' na Sidebar"]
    B --> C["Preenche o MESMO equipamento/sintoma da falha"]
    C --> D["searching — 'Buscando manual…'"]
    D --> E["generating — Markdown chega incrementalmente"]
    E --> F["done — Diagnóstico + Procedimento + Referência do manual"]
```

> **Achado de arquitetura**: o Dashboard e o Assistente **não compartilham dados automaticamente** — confirmado lendo `SuggestionForm`: valores default fixos, nunca derivados do alerta ativo. O teste reflete essa realidade real do produto (detecta no Dashboard, abre o Assistente — disponível globalmente via Sidebar —, informa manualmente os dados do mesmo equipamento) em vez de inventar um data-binding que não existe.

"Reconhecimento" (item 9), definido pelo comportamento REAL da UI, não um componente novo: heading "Diagnóstico provável" + texto citando o equipamento + referência do manual (`bomba-centrifuga-cx500.pdf`, página 4, score 0.82) em `data-testid="maintenance-references"` — um `data-testid` novo adicionado ao `ReferencesList` (única mudança de produção desta task: um atributo, zero mudança de comportamento) porque o nome do arquivo aparece legitimamente duas vezes na tela (no Markdown gerado pelo LLM E na lista estruturada de metadados) — dois locators de texto válidos, não uma falha de acessibilidade.

#### Achado — pré-existente, corrigido numa task posterior

O PRIMEIRO passo do teste RNF-53 (banner crítico do Dashboard) depende do mesmo mecanismo de `/api/stream/sensors`/`/api/v1/predictions` que os specs **já existentes** `failure_alert.spec.ts`/`dashboard_flow.spec.ts` usam. Ao validar esta task, reproduzi esses DOIS specs pré-existentes (sem alterar nenhuma linha deles) num ambiente isolado e limpo (container Playwright oficial, Node 20 — a versão real do projeto — e também Node 24) e **ambos falharam** (8/9 e 6/6 testes, respectivamente): as rotas relativas `/api/stream/sensors`/`/api/v1/predictions` não eram interceptadas pelo MSW, então o banner crítico nunca aparecia. Isso era **pré-existente e independente desta task** (reproduzido em specs que eu não toquei) — não foi corrigido aqui, seguindo a instrução explícita de não corrigir testes não relacionados nesta task.
>
> **Atualização (task posterior — "fix de integração MSW/Playwright do Dashboard")**: causa raiz completa identificada e corrigida — três defeitos compostos, não só o mismatch de URL: (1) os handlers de `/api/stream/sensors`/`/api/v1/predictions` estavam registrados na origem absoluta `API_BASE` em vez de path relativo (o consumidor real, `hooks/use-sensor-data.ts`, chama caminho relativo, resolvido contra a origem da própria página); (2) o handler de `/api/v1/predictions` sempre devolvia uma página vazia, independente do cenário; (3) achado maior: `components/alert-panel.tsx` (testids `alert-panel`/`critical-banner` que esses dois specs usam) tinha sido desconectado de `SensorMonitor` no commit `de44dc1` ("immersive critical state"), muito antes — código morto. Corrigido com path relativo + handler responsivo ao cenário (`mocks/handlers.ts`) e 3 atributos `data-testid`/`data-risk`/`role` adicionados aos elementos já existentes de `sensor-monitor.tsx` (zero mudança de layout/lógica) — ver `PENDENCIAS.md` para o detalhe completo. Resultado: `failure_alert.spec.ts` 9/9, `dashboard_flow.spec.ts` 6/6, `maintenance_assistant.spec.ts` 7/7 (RNF-53 incluso), suíte completa 34/34, `--repeat-each=2` 44/44 sem intermitência.

#### Testes e execução

```bash
pnpm exec playwright test e2e/maintenance_assistant.spec.ts
pnpm exec playwright test e2e/alert_settings.spec.ts
pnpm exec playwright test   # suíte completa
```

`alert_settings.spec.ts`: **12/12 passam**, de forma estável em execuções repetidas. `maintenance_assistant.spec.ts`: **7/7 passam**, de forma estável — o achado pré-existente acima (rota errada + integração MSW/predições) que bloqueava o 7º teste (RNF-53) foi corrigido numa task posterior (fix de integração MSW/Playwright do Dashboard) — ver detalhes em `PENDENCIAS.md`.

#### CI

**Nenhuma mudança no `.github/workflows/ci.yml`** — o job `test-e2e` já existente executa `pnpm e2e` (`playwright test`, `testDir: "./e2e"`), que descobre automaticamente qualquer `*.spec.ts` nessa pasta — os dois specs novos já rodam nesse pipeline sem nenhuma alteração de configuração. O job já instala o Chromium (`playwright install chromium --with-deps`), já preserva `playwright-report`/`e2e-results` como artefatos em caso de falha, e já roda sem nenhum serviço externo real (Ollama/Telegram/Resend/MCP/Redis/Postgres) — só o frontend + MSW.

---

### 4.15. Monitoramento de data drift — PSI + Celery Beat (RF-27 / RNF-55)

**O que é**: uma task diária em background (Celery Beat, reaproveitando a MESMA aplicação Celery do RNF-50/51) compara a distribuição das **features de entrada** do modelo entre um baseline (dados de treinamento) e os dados recentes (últimas 24h de predições reais), calcula o **PSI** (Population Stability Index) e persiste o resultado. `GET /monitoring/drift` expõe o histórico — o endpoint **nunca** dispara a análise.

> **RNF-62 (2026-09-18)**: o cálculo do PSI usava a biblioteca `evidently`
> até a task de hardening de segurança — removida e substituída por uma
> reimplementação própria (`numpy`/`pandas`, dependências já existentes).
> Motivo, prova de equivalência e detalhes técnicos completos: subseção
> "PSI sem `evidently` (RNF-62)" mais abaixo. **O restante desta seção
> descreve a arquitetura original do RF-27 tal como auditada quando a
> feature foi construída** — o mecanismo de cálculo de PSI em si mudou de
> biblioteca, mas o algoritmo, o resultado, os testes e todo o resto do
> fluxo (Celery Beat, persistência, endpoint, regra `> 0.25`) são
> idênticos.

> **Data drift ≠ degradação de performance do modelo.** RF-27 monitora se a DISTRIBUIÇÃO das 7 features analógicas de entrada (TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current) mudou em relação ao baseline — um sinal de que o modelo pode estar operando fora da distribuição em que foi treinado. Isso é DIFERENTE de medir se as predições do modelo continuam corretas (o que exigiria rótulos verdadeiros/ground truth de falhas reais confirmadas, que este projeto não coleta em produção). Um PSI alto não significa necessariamente que o modelo está errando — significa que os dados de entrada mudaram e merece investigação.

```mermaid
flowchart TD
    BEAT["celery-beat<br/>crontab(hour=3, minute=0) UTC"] -->|"publica 1x/dia"| REDIS[("Redis<br/>broker, RNF-50")]
    REDIS --> WORKER["celery-worker<br/>monitoring.daily_drift_analysis"]
    WORKER --> DM["DriftMonitor.run_daily_analysis()"]
    REF["Reference — amostra determinística<br/>(n=5000, seed=42, só linhas 'normais')<br/>do parquet MetroPT-3 original"] --> DM
    CUR["Current — tabela `predictions` (RF-09)<br/>janela [now-24h, now]"] --> DM
    DM --> EVI["_population_stability_index()<br/>numpy/pandas (RNF-62 — antes: Evidently)"]
    EVI --> PSI["PSI por feature → agregado = max(...)"]
    PSI --> RULE{"PSI > 0.25?"}
    RULE -->|"não"| OK1["drift_detected = false"]
    RULE -->|"sim"| OK2["drift_detected = true"]
    OK1 --> PERSIST["persist_report()<br/>upsert por analysis_date (idempotente)"]
    OK2 --> PERSIST
    PERSIST --> PG[("PostgreSQL<br/>drift_reports")]
    PG --> EP["GET /monitoring/drift<br/>(só leitura, nunca dispara análise)"]
```

#### Auditoria antes desta task

- **Celery**: `src/core/celery_app.py` já existia (RNF-50/51, notificações críticas) — reaproveitado integralmente, nenhuma segunda aplicação Celery criada. Adicionado só `beat_schedule` à configuração existente + um novo import de task no final do módulo (mesmo padrão de `notification_tasks`). **Celery Beat não existia** — só `celery-worker` (consumidor). `timezone="UTC"`/`enable_utc=True` já configurados pelo RNF-50, reaproveitados sem alteração.
- **Dados**: tabela `predictions` (RF-09, `src/models/prediction.py`) já persiste as 12 features de entrada de TODA predição real — usada como fonte de "current" sem nenhuma tabela nova para isso. Dataset de referência: `apps/ml/data/processed/metropt3.parquet` (o MESMO parquet que `SensorSimulator` já usa para replay, `settings.simulator_parquet_path` já existente — nenhum caminho/config novo).
- **Modelo**: `src/services/preprocessing.py::MetroPTPreprocessor._DEFAULT_SENSOR_COLS` — os 7 sensores analógicos que o pipeline de feature engineering REAL usa como base — é a fonte da lista `MONITORED_FEATURES`, não uma escolha arbitrária. O modelo ativo consome um vetor de features ENGENHEIRADAS (rolling/lag/ratio) derivadas dessas 7 — monitorar drift nas 7 features de entrada RAW (persistidas verbatim, sem precisar recomputar janelas rolantes históricas numa task em batch) é a escolha defensável e rastreável ao pipeline real.
- **Evidently**: não estava instalado. Versão mais recente disponível para Python 3.11 confirmada via `pip index versions` (`0.7.21`) e testada de verdade dentro do container antes de escrever qualquer código — API real é `evidently.Dataset`/`evidently.DataDefinition`/`evidently.Report`/`evidently.metrics.ValueDrift(method="psi")`, NÃO a API legada (`Report(metrics=[...])`/`Dashboard`) de tutoriais antigos.

#### Reference (baseline) e Current — RF-27 §Fase 4

| | Reference | Current |
|---|---|---|
| Fonte | `apps/ml/data/processed/metropt3.parquet` (dataset MetroPT-3 original, o mesmo do treinamento) | Tabela `predictions` (RF-09) — predições reais persistidas |
| Filtro | Só linhas **normais** — fora das 4 janelas de falha conhecidas do paper MetroPT-3 (`_FAILURE_WINDOWS`/`_build_failure_mask_from_timestamps`, reaproveitados de `src/services/simulator.py`, RF-13 — mesma fonte de verdade, sem duplicar a lógica) | `WHERE timestamp BETWEEN now-24h AND now` |
| Tamanho | Amostra determinística: `n=5000` (`random_state=42`) — >> mínimo estatístico recomendado para PSI (~1000), evita ler as 1.5M linhas numa task diária | O que existir na janela — `status="insufficient_data"` se `< 30` linhas (nenhum PSI inventado) |
| Determinismo | Seed fixa — chamar `load_reference_data()` de novo produz a MESMA amostra (testado) | Janela sempre `[now-24h, now]` — determinística por construção |

Nunca `reference = current`: são duas fontes genuinamente independentes (arquivo estático de treinamento vs. tabela viva de produção).

#### PSI e a regra `> 0.25`

`DriftMonitor.calculate_drift()` chama `_population_stability_index(reference[col], current[col])` para cada uma das 7 features (RNF-62 — antes chamava o `evidently` real; ver subseção dedicada abaixo). O PSI agregado é o **máximo** entre as 7 features (pior caso — qualquer sensor individual em drift já é suficiente para o alerta, mais conservador que uma média). A decisão `drift_detected = psi > 0.25` (**estrito, nunca `>=`**) é feita no código do projeto — nunca dentro do cálculo de PSI em si. Testado explicitamente na fronteira: `0.2499` → sem drift, `0.25` → sem drift, `0.2501` → drift.

#### Dados insuficientes — nunca um PSI inventado

Se a janela current tiver menos de `MIN_CURRENT_ROWS` (30) linhas, `run_daily_analysis()` retorna `status="insufficient_data"` **antes** de calcular PSI ou carregar o reference — `psi`/`drift_detected`/`features` ficam `None`, e o motivo (`error_message`) é persistido no histórico, nunca escondido. Falhas inesperadas (ex.: parquet ausente) são capturadas e persistidas como `status="error"` com a mensagem real — a task nunca deixa uma exceção derrubar o worker.

#### Persistência — `drift_reports` (migration `0004`)

| Coluna | O que guarda |
|---|---|
| `analysis_date` | Data (UTC) da janela — **UNIQUE**, chave de idempotência |
| `analyzed_at` | Timestamp exato da execução |
| `reference_period` / `current_period_start` / `current_period_end` | Descrição auditável do baseline usado + janela current exata |
| `psi` / `drift_detected` | Resultado agregado — `NULL` quando `status != "ok"` |
| `features` | PSI por feature individual (JSON) — transparência, não só o agregado |
| `status` / `error_message` | `"ok"` \| `"insufficient_data"` \| `"error"` + motivo |

**Idempotência (RF-27 §Fase 8)**: `persist_report()` faz `INSERT ... ON CONFLICT (analysis_date) DO UPDATE` (dialect-aware Postgres/SQLite, mesmo padrão de `alert_settings_service.py`/`telegram_alert_rate_limiter.py`) — reprocessar o MESMO dia (erro de scheduler, retry manual) sobrescreve o relatório daquele dia em vez de duplicar o histórico. Validado com SQLite (testes) **e** contra o Postgres real do `docker compose` (duas execuções da task no mesmo dia real — `id=1` continuou único, só os valores foram atualizados).

#### Celery Beat

`celery-beat` (novo serviço no `docker-compose.yml`, MESMA imagem/Dockerfile de `celery-worker` — nenhuma imagem/app duplicada) só publica a mensagem agendada; quem EXECUTA a task continua sendo o `celery-worker`. `beat_schedule` em `src/core/celery_app.py`: `crontab(hour=3, minute=0)` — uma execução por dia, 03:00 UTC (mesmo `timezone`/`enable_utc` do RNF-50). `celery-beat` não monta os volumes de `ml/models`/`ml/data` (não roda `DriftMonitor`, só agenda).

#### Testes

```bash
docker compose exec api pytest tests/test_drift_monitor.py -v   # 20 testes
```

Cobre: fronteira do threshold (`0.2499`/`0.25`/`0.2501`, parametrizado); persistência real; histórico + paginação via `GET /monitoring/drift`; endpoint nunca dispara análise; dados insuficientes (incluindo zero linhas) sem PSI inventado; task registrada/roda sem HTTP; `beat_schedule` diário configurado; timezone UTC; idempotência (mesma `analysis_date` 2x não duplica; datas diferentes criam linhas separadas); **PSI real, sem mock** (`test_psi_real_low_when_distributions_are_similar`/`test_psi_real_high_when_distributions_differ_significantly`, RNF-62) — distribuições semelhantes → PSI baixo, distribuição claramente deslocada (`Motor_current` 4A → 12A) → PSI alto; `load_reference_data()` real contra o parquet MetroPT-3 (determinístico, mesma amostra em chamadas repetidas).

#### PSI sem `evidently` (RNF-62)

Até a task de hardening de segurança, `calculate_drift()` chamava o `evidently`
real (`Report(metrics=[ValueDrift(column=c, method="psi")])`). Removido porque
`evidently` carrega `nltk` como dependência **obrigatória e imediata** — até
`from evidently import Dataset` executa `evidently/__init__.py`, que importa
(entre outras coisas) `evidently.legacy.features.OOV_words_percentage_feature`,
que faz `from nltk.corpus import words` — confirmado empiricamente: com `nltk`
desinstalado, até o import mais simples do `evidently` falha com
`ModuleNotFoundError`. `nltk` tem uma vulnerabilidade **High**
(`PYSEC-2026-3740`/`CVE-2026-81726`) **sem correção publicada em nenhuma
versão** (a mais recente do PyPI, `3.10.3`, ainda está afetada).

A ÚNICA funcionalidade do `evidently` de fato usada aqui era o cálculo de PSI
numérico. `apps/backend/src/services/drift_monitor.py::_population_stability_index`
reimplementa exatamente esse algoritmo com `numpy`/`pandas` (dependências já
existentes, **zero pacote novo**) — réplica de
`evidently.legacy.calculations.stattests.psi._psi()` +
`.utils.get_binned_data()`: bins pela regra de Sturges
(`numpy.histogram_bin_edges(reference+current combinados, bins="sturges")`),
mesmo preenchimento de bins vazios por epsilon.

**Validação de equivalência** — 3 cenários sintéticos (distribuições iguais,
deslocadas, e assimétricas tipo gama) comparando `evidently` real vs. a
reimplementação, PSI por feature:

```
same_dist:  TP2 evidently=0.109185 mine=0.109185 diff=0.00000000
shifted:    TP2 evidently=9.632074 mine=9.632074 diff=0.00000000
gamma:      TP2 evidently=0.215129 mine=0.215129 diff=0.00000000
... (7 features × 3 cenários, MAX DIFF = 0.0000000000 em todos)
```

**Resultado**: `evidently==0.7.21` removido de `apps/backend/requirements.txt`.
`pip-audit -r apps/backend/requirements.txt` não resolve mais `nltk` — a
vulnerabilidade não é mais "ignorada com justificativa", ela **saiu da árvore
de produção**. Nenhum comportamento de negócio mudou: mesmo threshold `0.25`,
mesma agregação (`max`), mesmos testes de fronteira, mesma persistência.

#### Validação real (Docker, E2E — sem mocks)

`docker compose build api celery-worker celery-beat` → `docker compose up -d`: migration `0003 -> 0004` aplicada com sucesso contra o Postgres real (log do `api`); `celery-worker` iniciou com `[tasks] . monitoring.daily_drift_analysis . notifications.send_critical_failure` (mesma app, ambas as tasks); `celery-beat` iniciado (`beat: Starting...`).

Task disparada manualmente 2x contra o stack real (`daily_drift_analysis_task.delay()`, broker Redis real) — 1ª execução: `current_rows=86270` (predições reais acumuladas por horas de simulador rodando), `psi≈2.70`, `drift_detected=true`, persistido. 2ª execução (mesmo dia real): `psi≈2.71` (dados mudaram levemente entre as duas chamadas), **mesma linha (`id=1`) atualizada, não duplicada** — idempotência confirmada contra Postgres real. `GET /api/monitoring/drift` (através do Nginx real, `/api/` → `api:8000`, mesmo padrão de todos os outros endpoints REST) devolveu o histórico correto. (Validação original, com `evidently`; o algoritmo de PSI é bit-a-bit idêntico após a RNF-62 — ver subseção acima.)

**Não observado em tempo real**: o Beat disparando autonomamente às 03:00 UTC (exigiria esperar até esse horário — ver PENDENCIAS.md). Validado via inspeção do `beat_schedule` real carregado + disparo manual da MESMA task contra a infraestrutura real (broker/worker/Postgres reais) — o caminho `task → DriftMonitor → PSI → Postgres → endpoint` é idêntico ao que o Beat dispararia; só o gatilho (cron vs. manual) difere.

#### Como executar manualmente para teste

```bash
docker compose exec api python -c "
from src.tasks.drift_tasks import daily_drift_analysis_task
r = daily_drift_analysis_task.delay()
print(r.id)
"
```

O `beat_schedule` (`crontab(hour=3, minute=0)`) não foi alterado para a validação — continua diário.

#### Limitações conhecidas

Ver seção "RF-27 / RNF-55" em [PENDENCIAS.md](PENDENCIAS.md) — PSI observado alto no ambiente de dev/demo atual (artefato do replay sequencial do simulador, não necessariamente um problema em produção real), `drift_detected` não aciona notificação (fora de escopo), reference é uma amostra fixa sem refresh automático, sem UI de frontend (fora de escopo).

---

## 5. Modelos de Machine Learning

### Modelos servidos (7, geração única `*_v3` — todos via `PUT /models/active` sem reiniciar)

Todos treinados por `apps/ml/src/train_production.py` com o **protocolo aninhado sem vazamento**: hiperparâmetros por *leave-one-failure-out* sobre as falhas de treino (custo RN-02), calibração Platt nas predições fora da amostra, limiar RN-02 na escala calibrada, refit em todos os dados (MetroPT-3 + MetroPT 2022), export ONNX com checagem de paridade. Cada card (`<nome>_card.json`) traz o bloco `serving` (como carregar) e o `decision_threshold` calibrado — que a tela e os alertas usam.

| `model_name` | Família | Artefato | Entrada | Papel |
|---|---|---|---|---|
| `random_forest_v3` | Árvores | `.onnx` | features de engenharia (rolling/lag/razões) | **Champion** (gate RN-05) |
| `xgboost_v3` | GBM | `.onnx` | mesmo | Challenger (shadow) |
| `mlp_v3` | DL feed-forward | `.onnx` + scaler | mesmo, padronizado | Candidato |
| `tcn_v3` | Sequencial DL | `.onnx` + scaler | janela de 60 leituras | Candidato |
| `bilstm_v3` | Sequencial DL | `.onnx` + scaler | mesmo | Candidato |
| `patchtst_v3` | Sequencial DL (Transformer) | `.onnx` + scaler | mesmo | Candidato |
| `autoencoder_v3` | **Não-supervisionado** | `.onnx` + scaler | mesmo | Erro de reconstrução |

#### Métricas dos modelos retreinados (geração v3, rodada 6)

Avaliação **sem vazamento**: walk-forward purgado (6 folds, cada um testando uma falha inédita para aquele treino) × seleção interna leave-one-failure-out, 3 seeds; métrica de eventos com falso alarme contado por hora em alarme fora da falha. Detalhe por fold em [`docs/model_evaluation_leakfree.md`](docs/model_evaluation_leakfree.md).

| Modelo | Falhas detectadas (de 6, média 3 seeds) | Falsos alarmes (notif./6 folds) | Falsos alarmes / dia | **Custo esperado** (RN-02) | PR-AUC | Precisão / recall (alarmes) | ECE calibrado | Limiar (card) | MetroPT2 inédito (ar / óleo) | Replay ao vivo | ONNX |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **BiLSTM** | 3,0 | 45 | 0,29 | **57,6** | 0,312 | 0,38 / 0,18 | 0,034 | 0,24 | ✓ / ✓ | 5/6 | 0,6 MB |
| PatchTST | 3,0 | 66 | 0,45 | 61,0 | 0,395 | 0,19 / 0,07 | 0,038 | 0,17 | ✓ / ✓ | **6/6** | 0,7 MB |
| XGBoost | 2,7 | 37 | 0,26 | 61,7 | 0,352 | 0,19 / 0,07 | 0,036 | 0,984 | ✓ / ✗ | 4/6 | 3,0 MB |
| Random Forest (*champion*) | 2,0 | 48 | 0,28 | 74,7 | 0,436 | 0,19 / 0,08 | 0,033 | 0,694 | ✓ / ✗ | 4/6 | 62,7 MB |
| Regressão logística (baseline, não servida) | 2,0 | 63 | 0,36 | 77,2 | 0,280 | 0,20 / 0,08 | 0,039 | — | — | — | — |
| MLP | 3,0 | 179 | 0,60 | 79,8 | 0,257 | 0,17 / 0,07 | 0,037 | 0,06 | ✓ / ✓ | 5/6 | 0,2 MB |
| TCN | 2,0 | 154 | 0,79 | 92,3 | 0,249 | 0,11 / 0,07 | 0,035 | 0,54 | ✓ / ✓ | 4/6 | 0,6 MB |
| Autoencoder | 1,0 | 203 | 1,04 | 117,1 | 0,202 | 0,04 / 0,02 | 0,037 | 0,5 | ✓ / ✗ | 2/6 | 0,4 MB |

Leitura: **custo** = 100 × falhas perdidas + 1 × falso alarme (menor é melhor). **Nenhum candidato passa no gate estatístico RN-05** contra o RF (melhor: BiLSTM, p = 0,19 — com 7 falhas, a diferença não é significativa), por isso o RF segue *champion*. O melhor modelo **depende da razão de custo** (10:1 → regressão logística/MLP; 100:1 → BiLSTM/XGBoost; 1000:1 → autoencoder/PatchTST). *MetroPT2 inédito* = as 2 falhas posteriores a todo o treino, em outra APU. *Replay ao vivo* = os 6 cenários reais do simulador pelo caminho exato de produção (4 deles vistos no treino). Nenhum modelo antecipa falhas de forma aprendível (estudo com controle de acaso em [`docs/anticipation_study.md`](docs/anticipation_study.md)): o sistema é um detector de falha em andamento.

#### Baselines estatísticos (CUSUM / EWMA) e auditoria dos rótulos

CUSUM e EWMA passam pelo **mesmo protocolo aninhado** dos modelos: sensor, `k`/`λ`, referência e limiar escolhidos só no treino (LOFO interno, custo RN-02), e o resultado entra no gate RN-05. Detalhe em [`docs/statistical_baselines.md`](docs/statistical_baselines.md).

| Detector | Falhas detectadas (de 6) | Falsos alarmes / dia | Custo esperado |
|---|---|---|---|
| **EWMA** (corrente do motor) | **4,0** | 0,64 | **50,2** |
| CUSUM | 2,0 | 0,47 | 79,0 |

O EWMA detecta mais falhas e tem o menor custo, mas com ~2× os alarmes falsos do BiLSTM. **Nenhuma comparação passa no RN-05, em nenhuma direção** (EWMA vs RF p = 0,094): com 6 folds, controle estatístico de processo, ML e DL empatam, e a escolha depende do custo operacional. Ressalva: no fold 1 (1 falha no treino) os parâmetros a priori vêm de um benchmark público que viu as falhas do MetroPT-3.

A **auditoria dos rótulos** ([protocolo pré-registrado](docs/label_audit_protocol.md), [resultado](docs/label_audit.md)) primeiro fixa as fronteiras físicas de cada falha e depois classifica os alarmes falsos por evidência nos sensores (queda de pressão, ciclo de trabalho do gêmeo físico, LPS, proximidade de manutenção). Dois períodos de maio de 2020 sem registro de manutenção disparam 8–9 dos 10 detectores; são **anomalias não confirmadas**, não falhas presumidas. Tratando-as como ambíguas (análise secundária, sem retreino), os alarmes falsos do XGBoost caem de 36 para 22 (0 na variante declarada do critério) e os do BiLSTM de 37 para 23 (1). A métrica principal continua usando os rótulos originais. Resultados congelados em [`docs/results_freeze.md`](docs/results_freeze.md).

#### Métricas clássicas de classificação (nível de alarme, após persistência de 6 leituras)

Matrizes de confusão somadas nas 18 rodadas fora do tempo (6 folds × 3 seeds), no limiar calibrado de cada modelo. Relatório completo (também por leitura, média ± desvio por rodada e F0,5/kappa) em [`docs/classification_metrics.md`](docs/classification_metrics.md).

| Modelo | Acurácia | Acurácia balanceada | Precisão | Recall | Especificidade | F1 | **F2** | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **BiLSTM** | 0,975 | 0,587 | 0,381 | 0,180 | 0,993 | 0,245 | **0,201** | 0,251 | 0,753 | 0,312 |
| PatchTST | 0,972 | 0,532 | 0,192 | 0,070 | 0,993 | 0,103 | **0,080** | 0,104 | 0,701 | 0,395 |
| XGBoost | 0,973 | 0,529 | 0,189 | 0,065 | 0,994 | 0,097 | **0,075** | 0,099 | 0,806 | 0,352 |
| Random Forest (*champion*) | 0,972 | 0,535 | 0,193 | 0,078 | 0,992 | 0,111 | **0,089** | 0,110 | 0,830 | 0,436 |
| Regressão logística (baseline) | 0,972 | 0,538 | 0,196 | 0,084 | 0,992 | 0,118 | **0,095** | 0,116 | 0,764 | 0,280 |
| MLP | 0,971 | 0,533 | 0,172 | 0,073 | 0,992 | 0,103 | **0,083** | 0,099 | 0,635 | 0,257 |
| TCN | 0,965 | 0,530 | 0,106 | 0,073 | 0,986 | 0,087 | **0,078** | 0,071 | 0,663 | 0,249 |
| Autoencoder | 0,968 | 0,505 | 0,044 | 0,021 | 0,989 | 0,029 | **0,024** | 0,015 | 0,809 | 0,202 |

**Atenção à acurácia:** cerca de 98% das leituras são normais, então um modelo que sempre diz "normal" teria acurácia ≈ 0,98. Por isso ela não serve para comparar. As métricas que importam são **F2** (pesa mais o recall, a prioridade do negócio), **MCC**, **acurácia balanceada** e as métricas de **evento** da tabela anterior (falhas detectadas, falsos alarmes/dia, custo). O recall por leitura é baixo porque o alarme liga dentro da falha, mas não cobre toda a sua duração (a falha F22_3 dura 3 dias). Detectar o **evento** é o que conta para a manutenção.

A geração anterior (split aleatório + SMOTE, com vazamento) foi arquivada em `apps/ml/models/legacy/` — não é servida; fica só para reproduzir a comparação "antes × depois" da tese. Um `ACTIVE_MODEL` antigo cai automaticamente em `random_forest_v3` (com aviso no log).

### Autoencoder Conv1D — Detecção Não-Supervisionada

```
Entrada: (B, T=60, C=10)         ← janela de 60 leituras × 10 sinais harmonizados
                                   (Reservoirs e Oil_level descartados — mudam de significado 2020→2022)

Encoder:
  Conv1D(10→32, k=5, s=2) + BN + GELU   → (B, 30, 32)
  Conv1D(32→64, k=5, s=2) + BN + GELU   → (B, 15, 64)
  Conv1D(64→128, k=5, s=2) + BN + GELU  → (B,  8, 128)

Decoder:
  3 × ConvTranspose1D                   → (B, 60, 10)

Saída: (B, 60, 10)                ← reconstrução
```

Score de anomalia via sigmoid centrada no threshold de treino:

```
score = sigmoid( (mse − mse_threshold) / (mse_threshold / 3) )

mse = mse_threshold     → score = 0.50  (limiar)
mse = 2 × mse_threshold → score ≈ 0.95  (anomalia clara)
mse ≪ mse_threshold     → score ≈ 0.02  (operação saudável)
```

O `mse_threshold` é o **percentil 99** do MSE calculado nas janelas saudáveis do conjunto de validação, persistido em `autoencoder_v3_card.json`. O escore indica grau de anomalia, não probabilidade — por isso o protocolo o calibra (Platt) antes de comparar com os demais modelos. O Autoencoder é o único modelo que treina só com operação normal e teve o maior custo esperado (117,1) na configuração de referência.

### Simulador — Streaming Real do MetroPT-3

| Modo | Comportamento |
|---|---|
| `NORMAL` | Replay sequencial das linhas com `label=0` (operação saudável) |
| `FAILURE` | Replay sequencial das **4 janelas de falha reais** identificadas no paper do MetroPT-3 |
| `DEGRADATION` | Interpolação linear vetorizada (`lerp`) entre linha normal e linha de falha, com drift `0 → 1` em 300 ticks — **só demonstração**, não é trajetória física validada |

Além dos modos, há **6 cenários de falha real** (`PUT /simulator/scenario`, `failure_scenarios.py`), que reproduzem a sequência real de sensores começando no início registrado da falha (`lead_minutes = 0`, padrão do painel; a API aceita até 360 min antes), com o *buffer* preenchido pelo histórico real do mesmo arquivo:

| Cenário | Conjunto | Selo no painel |
|---|---|---|
| Vazamento de ar — jul/2020 | MetroPT-3 | Vista no treino · demonstração |
| Vazamento de ar (consumidores) — fev/2022 | MetroPT | Vista no treino · demonstração |
| Falha da válvula do secador — mar/2022 | MetroPT | Vista no treino · demonstração |
| Vazamento de óleo — mai/2022 | MetroPT | Vista no treino · demonstração |
| Vazamento de ar — jun/2022 | MetroPT2 | **Inédita · teste honesto** |
| Vazamento de óleo — jul/2022 | MetroPT2 | **Inédita · teste honesto** |

Na reprodução ao vivo pelo caminho exato de produção, 30 das 42 combinações modelo × cenário foram detectadas (PatchTST 6/6; RF e XGBoost 4/6).

Janelas de falha utilizadas:

```
2020-04-18 00:00 → 2020-04-18 23:59
2020-05-29 23:30 → 2020-05-30 06:00
2020-06-05 10:00 → 2020-06-07 14:30
2020-07-15 14:30 → 2020-07-15 19:00
```

```python
drift   = min(step / 300, 1.0)
blended = normal_row + drift * (failure_row - normal_row)
```

O índice é circular (`idx = (idx + 1) % len(array)`) — operação contínua independentemente do tamanho do dataset.

---

## 6. Pré-requisitos

| Ferramenta | Versão mínima | Como instalar |
|---|---|---|
| **Docker Desktop** | 4.x (Compose v2) | https://www.docker.com/products/docker-desktop/ |
| **Git** | 2.30+ | https://git-scm.com/ |
| **Python** (apenas para ML local / Alembic local) | 3.11+ | https://www.python.org/ |
| **Node.js + pnpm** (opcional, apenas para dev sem Docker) | Node 20 + pnpm (via Corepack) | `corepack enable` |

Verificação rápida:

```powershell
docker --version           # Docker version 24.x.x ou superior
docker compose version     # Docker Compose v2.x.x
```

> O projeto foi validado em **Windows 11 com Docker Desktop + WSL2**, mas funciona em Linux/macOS.

---

## 7. Variáveis de Ambiente

> Tabelas de variáveis abaixo atendem RNF-42.

Há **dois arquivos** de ambiente distintos — confundi-los é a causa mais comum de "funciona no meu Docker mas não localmente":

| Arquivo | Onde | Consumido por | Versionado? |
|---|---|---|---|
| `.env` (raiz do projeto) | `projeto-tcc/.env` | Todos os contêineres (`api`, `frontend`, `ml`, `db`, `mlflow`) via `env_file: .env` no `docker-compose.yml` | Não (`.gitignore`) — copie de [`.env.example`](.env.example) |
| `.env.local` (frontend) | `apps/frontend/.env.local` | **Só** o Next.js, e **só** em build/runtime do frontend (lido por `process.env.NEXT_PUBLIC_API_URL` em [`lib/api-client.ts`](apps/frontend/lib/api-client.ts)) | Não (`apps/frontend/.gitignore`: `.env*`) — copie de [`apps/frontend/.env.local.example`](apps/frontend/.env.local.example) |

```bash
cp .env.example .env
cp apps/frontend/.env.local.example apps/frontend/.env.local
```

> **Sem o segundo arquivo, o frontend lança `[api-client] NEXT_PUBLIC_API_URL não está definida.`** em runtime — o Next.js **não lê** o `.env` da raiz, e o `docker-compose.yml` também não injeta essa variável para o serviço `frontend` (nenhum `environment:` a define). Como `apps/frontend` é montado por bind mount no container, o arquivo precisa existir no **host** antes de `docker compose up`.

### 7.1. Variáveis do `.env` (raiz)

| Variável | Obrigatória | Default | Descrição |
|---|---|---|---|
| `POSTGRES_USER` | Sim | — | Usuário do Postgres (usado pelo serviço `db` e por `DATABASE_URL`) |
| `POSTGRES_PASSWORD` | Sim | — | Senha do Postgres |
| `POSTGRES_DB` | Sim | — | Nome do banco (`tcc_db`) |
| `DATABASE_URL` | Sim | `postgresql+asyncpg://postgres:postgres@localhost:5432/tcc_db` (fallback do `Settings`, não usável em Docker) | String de conexão async — hostname `db` dentro da rede Docker, `localhost` se rodando o backend fora do Docker |
| `ACTIVE_MODEL` | Não | `random_forest_v3` | RF-10 — modelo ativo no startup. Valores válidos: `random_forest_v3`, `xgboost_v3`, `mlp_v3`, `tcn_v3`, `bilstm_v3`, `patchtst_v3`, `autoencoder_v3` (ver [`model_service.py`](apps/backend/src/services/model_service.py):`SERVED_MODELS`). Nome desconhecido/antigo cai em `random_forest_v3` com aviso. Hot-swap em runtime via `PUT /models/active` |
| `ADMIN_API_TOKEN` | Não | `change-me-in-production` | RF-11 — token do header `X-Admin-Token` em `/models/*`. **Com o valor default, a autenticação é desativada** (modo dev — ver [`auth.py`](apps/backend/src/core/auth.py)) |
| `SMOTE_SAMPLING_STRATEGY` | Não | `auto` | Só usado pelos scripts de treino em `apps/ml/src/train_*.py` (via `balancing.py`) — **não afeta o runtime da API** |
| `UVICORN_WORKERS` | Não | `1` | RNF-37 — nº de processos Uvicorn do serviço `api`, interpolado no `command:` do `docker-compose.yml` (`--workers ${UVICORN_WORKERS:-1}`). Mudar exige `docker compose up -d --force-recreate api`. **Testado e mantido em 1** — ver §14.7 |
| `DB_POOL_SIZE` | Não | `10` | Tamanho do pool SQLAlchemy/asyncpg, por worker — [`config.py`](apps/backend/src/core/config.py) → [`database.py`](apps/backend/src/core/database.py) |
| `DB_MAX_OVERFLOW` | Não | `20` | Conexões extra sob pico, além do `DB_POOL_SIZE` |
| `PROJECT_NAME` | Não | `Predictive Maintenance API` | Metadado exibido no Swagger (`/docs`) |
| `VERSION` | Não | `0.1.0` | Versão exibida em `/health` e no Swagger |
| `ALLOWED_ORIGINS` | Não | `["http://localhost:3000","http://127.0.0.1:3000"]` | Lista JSON de origens para `CORSMiddleware` — só relevante para chamadas REST **fora** do same-origin do Nginx (ver §4.3, CORS não aplicável a SSE/WS neste setup) |
| `OLLAMA_BASE_URL` | Não | `http://host.docker.internal:11434` | RF-22/RNF-46 — consumido por `OllamaClient` (§4.8). `host.docker.internal` resolvido nativamente pelo Docker Desktop, sem `extra_hosts` |
| `OLLAMA_MODEL` | Não | `llama3.2:3b` | RF-22/RNF-46 — modelo usado por `MaintenanceSuggestionService` |
| `OLLAMA_CLIENT_TIMEOUT_SECONDS` | Não | `120.0` | RF-22 — timeout do cliente HTTP do Ollama (Llama 3.2 3B em CPU pode levar dezenas de segundos) |
| `MCP_CLIENT_TIMEOUT_SECONDS` | Não | `60.0` | RF-22 — timeout do cliente MCP (cobre o cold-start do `SemanticSearchService` no mcp-server, ~30s na 1ª chamada) |
| `MCP_SERVER_PORT` | Não | `8100` | RF-19/RNF-43 — porta do serviço `mcp-server` (`streamable-http`) |
| `MCP_SERVER_URL` | Não | `http://mcp-server:8100` | RF-19/RNF-43 — declarada, ainda não consumida por nenhum código (ver §4.6) |
| `EMBEDDING_MODEL` | Não | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | RF-20/RNF-44 — modelo usado por `apps/mcp-server/index_manuals.py` (ver §4.7). Trocar exige reindexar (o `embedding_model` fica registrado nos metadados de cada chunk, mas embeddings antigos e novos não são comparáveis entre modelos diferentes) |
| `MANUALS_DIR` | Não | `data/manuals` | RF-20 — diretório dos PDFs de entrada, relativo a `apps/mcp-server/` |
| `CHROMA_DB_PATH` | Não | `data/chroma` | RF-20 — diretório persistente do vector store (`vector_store.py`), relativo a `apps/mcp-server/`. Nome da env mantido por compat. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Não | `1000` / `150` | RF-20 — tamanho do chunk e overlap (caracteres) usados pelo chunking determinístico |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Não* | _(vazio)_ | RF-24/RNF-48 — credenciais do Bot (ver §4.10). *Sem elas, notificação crítica fica desativada (não é erro) |
| `TELEGRAM_API_BASE_URL` | Não | `https://api.telegram.org` | RF-24 — só para testes/mock |
| `TELEGRAM_CLIENT_TIMEOUT_SECONDS` | Não | `10.0` | RF-24 — timeout do HTTP client do `TelegramNotificationAdapter` |
| `DASHBOARD_URL` | Não | `http://localhost` | RF-24 — base da URL do alerta (nunca vem da predição/LLM — ver §4.10) |
| `CRITICAL_FAILURE_RATE_LIMIT_SECONDS` | Não | `900` | RF-24 — TTL do rate limit de alertas críticos (15 min) |
| `DEFAULT_EQUIPMENT_ID` / `DEFAULT_EQUIPMENT_NAME` | Não | `APU-Trem-042` / `Compressor de Ar Industrial (MetroPT-3)` | RF-24 — identifica o único ativo simulado hoje pelo pipeline |
| `RESEND_API_KEY` | Não* | _(vazio)_ | RF-25/RNF-49 — API key do Resend (ver §4.11). *Sem ela, o canal de e-mail fica desativado (não é erro) |
| `RESEND_FROM_EMAIL` | Não | `PredictIQ <alerts@predictiq.dev>` | RF-25 — precisa ser um remetente de domínio verificado no Resend em produção |
| `RESEND_API_BASE_URL` | Não | `https://api.resend.com` | RF-25 — só para testes/mock |
| `RESEND_CLIENT_TIMEOUT_SECONDS` | Não | `10.0` | RF-25 — timeout do HTTP client do `EmailNotificationAdapter` |
| `CELERY_BROKER_URL` | Não | `redis://redis:6379/0` | RNF-50/RNF-51 — broker do Celery (ver §4.12). Nome do serviço `redis` do `docker-compose.yml` — nunca hardcoded no código |
| `MODEL_PATH`, `XGBOOST_MODEL_PATH`, `MLP_ONNX_PATH`, `MLP_SCALER_PATH`, `RF_V2_ONNX_PATH`, `XGBOOST_V2_ONNX_PATH`, `TCN_ONNX_PATH`, `TCN_SCALER_PATH`, `BILSTM_ONNX_PATH`, `BILSTM_SCALER_PATH`, `PATCHTST_ONNX_PATH`, `PATCHTST_SCALER_PATH`, `AUTOENCODER_ONNX_PATH`, `AUTOENCODER_SCALER_PATH` | Não | resolvidos automaticamente para `apps/ml/models/<arquivo>` | Overrides individuais de caminho de artefato — raramente necessários; usados só se você mover os artefatos para fora de `apps/ml/models/` |

Definidas **pelo `docker-compose.yml`** (não pelo `.env` — não precisam ir no arquivo):

| Variável | Serviço | Valor | Descrição |
|---|---|---|---|
| `PYTHONPATH` | `api` | `/app` | Permite `from src...` funcionar dentro do container |
| `SIMULATOR_PARQUET_PATH` | `api` | `/ml/data/processed/metropt3.parquet` | Caminho do parquet **dentro do container** (volume `./apps/ml/data:/ml/data:ro`) |
| `NODE_OPTIONS` | `frontend` | `--max-old-space-size=3584` | Limite de heap do Node para o dev server |
| `WATCHPACK_POLLING` | `frontend` | `true` | Polling de arquivos (webpack) — **não afeta o Turbopack** (usado por padrão nesta versão do Next.js), que tem seu próprio watcher e não recarrega de forma confiável via bind mount no Windows (ver §16) |

### 7.2. Variáveis do `apps/frontend/.env.local`

| Variável | Obrigatória | Default | Descrição |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | **Sim** | nenhum — lança erro em runtime se ausente | RNF-13 — base URL das chamadas REST/paginação (`lib/api-client.ts`). `/api` para Docker Compose (same-origin via Nginx); `http://localhost:8000` para FastAPI standalone sem Nginx. **Não afeta SSE/WS** — `useSSE`/`useAlertWebSocket` montam a URL a partir de `window.location`, não desta variável |
| `NEXT_PUBLIC_MSW_ENABLED` | Não — **não defina manualmente** | (ausente) | Liga o Mock Service Worker (`components/msw-provider.tsx`). Injetada automaticamente como `"true"` só pelo `webServer.env` de [`playwright.config.ts`](apps/frontend/playwright.config.ts) durante `pnpm e2e` — não faz parte do fluxo normal de desenvolvimento/Docker |

### 7.3. Variáveis opcionais do load test (raiz, só para `locust_streaming.py`)

Já documentadas em detalhe no §14.5 — resumo:

| Variável | Obrigatória | Default | Descrição |
|---|---|---|---|
| `STREAMING_AUTH_TOKEN` | Não | nenhum | Enviaria `Authorization: Bearer <token>` — hoje sem efeito, pois `/stream/sensors` não exige auth |
| `SSE_HOLD_SECONDS` | Não | `45` | Quanto tempo cada cliente simulado mantém a conexão SSE aberta |
| `SSE_PATH` | Não | `/api/stream/sensors` | Path do endpoint testado |

> **Atenção**: o backend lê o parquet do simulador em `/ml/data/processed/metropt3.parquet` **dentro do container** (`SIMULATOR_PARQUET_PATH`, definida pelo `docker-compose.yml`). Você precisa **gerar o parquet no host antes da primeira execução** (ver §12) — o volume `./apps/ml/data:/ml/data:ro` só expõe o que já existe em `apps/ml/data/processed/` no seu disco.

---

## 8. Como Rodar (Docker Compose)

O projeto é orquestrado **exclusivamente via Docker Compose**. Todos os 6 serviços sobem com um único comando.

### 8.1. Subindo tudo

```powershell
# Na raiz do projeto — os DOIS arquivos de ambiente precisam existir (§7)
copy .env.example .env
copy apps\frontend\.env.local.example apps\frontend\.env.local

docker compose up --build
```

Para rodar em background:

```powershell
docker compose up --build -d
```

### 8.2. Serviços expostos

| Serviço | URL externa | Notas |
|---|---|---|
| **Nginx (entrypoint)** | `http://localhost` | Proxy unificado para frontend + API + SSE/WS |
| **Frontend Next.js** | `http://localhost` | Servido via Nginx (catch-all `/`) |
| **API FastAPI** | `http://localhost/api/*` | REST + SSE + WS via Nginx |
| **Swagger UI** | `http://localhost/docs` | Documentação interativa OpenAPI |
| **ReDoc** | `http://localhost/redoc` | Documentação alternativa |
| **MLflow UI** | `http://localhost:5000` | Tracking server (porta dedicada) |
| **Jupyter (ML)** | `http://localhost:8888` (rede interna) | Notebook server — adicione um `ports:` mapping no compose se quiser acesso externo |
| **PostgreSQL** | `localhost:5432` | Apenas para conexões locais (já exposto) |
| **Redis** | rede interna (`expose: 6379`) | Broker do Celery (RNF-50/RNF-51) — **sem** `ports:`, nunca alcançável fora da rede Docker |
| **celery-worker** | (nenhuma — não é um servidor HTTP) | Processo `celery worker` puro; ver §4.12 |

> O serviço `api` está em `expose: 8000` (rede interna), **não em `ports:`**. Acesse-o sempre através do Nginx em `http://localhost/api/...`. Por exemplo, `POST http://localhost/api/predict/`.

### 8.3. Parar os serviços

```powershell
# Para e remove os contêineres (volumes persistem)
docker compose down

# Para, remove contêineres E apaga todos os dados (Postgres + MLflow)
docker compose down -v
```

### 8.4. Recriar um serviço específico

```powershell
docker compose up --build api -d
docker compose up --build frontend -d
```

### 8.5. Limites de recursos (já configurados)

| Serviço | Memory limit | CPU limit |
|---|---|---|
| `api` | 3 GB | — |
| `frontend` | 4 GB | 2.0 |
| `ml` | sem limite | — |

Se o seu Docker Desktop estiver com menos de 8 GB de RAM disponíveis, abra **Settings → Resources** e aumente.

---

## 9. Banco de Dados & Migrations

O serviço `api` no `docker-compose.yml` já roda `alembic upgrade head` **antes** de iniciar o Uvicorn:

```yaml
command: sh -c "alembic upgrade head && uvicorn src.main:app --host 0.0.0.0 --port 8000"
```

Portanto, ao subir o sistema pela primeira vez com `docker compose up`, a tabela `predictions` (RF-09) já é criada automaticamente.

### 9.1. Executar migrations manualmente

```powershell
# Container vivo
docker compose exec api alembic upgrade head

# Estado atual
docker compose exec api alembic current

# Histórico
docker compose exec api alembic history --verbose

# Reverter uma migration
docker compose exec api alembic downgrade -1

# Criar nova migration a partir dos models
docker compose exec api alembic revision --autogenerate -m "descrição"
```

### 9.2. Rodando Alembic localmente (fora do Docker)

Necessário Python 3.11+. Suba apenas o banco:

```powershell
docker compose up db -d
```

Crie `apps/backend/.env` apontando para `localhost`:

```dotenv
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/tcc_db
ACTIVE_MODEL=random_forest_v3
ADMIN_API_TOKEN=change-me
```

Instale e execute:

```powershell
cd apps\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
```

### 9.3. Esquema da tabela `predictions`

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | INTEGER PK | autoincrement |
| `timestamp` | TIMESTAMPTZ | indexed para `ORDER BY DESC` |
| `TP2, TP3, H1, DV_pressure, Reservoirs, Motor_current, Oil_temperature` | FLOAT | sensores analógicos |
| `COMP, DV_eletric, Towers, MPG, Oil_level` | FLOAT | switches digitais (0.0/1.0) |
| `predicted_class` | INTEGER | 0 ou 1 |
| `failure_probability` | FLOAT | [0.0, 1.0] |

---

## 10. Endpoints da API

> Todos os endpoints são expostos via Nginx em `http://localhost/api/...`. A API interna roda em `root_path="/api"` (FastAPI), por isso o Swagger em `http://localhost/docs` mostra os caminhos sem o prefixo `/api`.

### 10.1. REST

| Método | Caminho (via Nginx) | Auth | Descrição |
|---|---|---|---|
| `GET` | `/api/health` | — | Liveness + ping ao Postgres |
| `POST` | `/api/predict/` | — | Inferência stateless + persiste no DB. **Rate limit: 100 req/min/IP**. Retorna 503 se nenhum modelo carregado. |
| `GET` | `/api/v1/predictions?page=1&size=20` | — | Histórico paginado (size ≤ 100) |
| `GET` | `/api/simulator/mode` | — | Retorna `NORMAL` / `DEGRADATION` / `FAILURE` |
| `PUT` | `/api/simulator/mode` | — | Troca o modo do simulador em ≤1 s |
| `GET` | `/api/models` | `X-Admin-Token` | Lista modelos + `artefact_ready` boolean |
| `PUT` | `/api/models/active` | `X-Admin-Token` | Hot-swap atômico (RNF-25); retorna `202 Accepted` |
| `POST` | `/api/v1/maintenance/suggest` | — | RF-22 — sugestão de manutenção via RAG (MCP + Ollama/Llama 3.2 3B) quando `failure_probability > 0.7`. Ver §4.8 |
| `GET` | `/docs` · `/redoc` · `/openapi.json` | — | Documentação |

### 10.2. Streaming

| Tipo | Caminho | Descrição |
|---|---|---|
| **SSE** | `GET /api/stream/sensors` | `text/event-stream` — emite `sensor_reading` 1× por segundo com timestamp + 12 sensores |
| **SSE** | `POST /api/v1/maintenance/suggest/stream` | RF-23/RNF-47 — tokens do Llama 3.2 3B em tempo real (`searching`/`token`/`done`/`skipped`/`error`). Canal independente do SSE de sensores. Ver §4.9 |
| **WebSocket** | `WS /ws/alerts` | JSON: server → `alert` / `ping`; client → `ack` / `pong`. Push imediato quando `probability > 0.70`. Heartbeat a cada 30 s. |

### 10.3. Exemplo — Inferência

```powershell
curl -X POST http://localhost/api/predict/ `
  -H "Content-Type: application/json" `
  -d '{
    "TP2": 5.02, "TP3": 9.21, "H1": 8.97, "DV_pressure": 2.10,
    "Reservoirs": 8.85, "Motor_current": 4.5, "Oil_temperature": 72.3,
    "COMP": 1.0, "DV_eletric": 0.0, "Towers": 1.0, "MPG": 1.0, "Oil_level": 1.0
  }'
```

Resposta:

```json
{
  "predicted_class": 0,
  "failure_probability": 0.12,
  "timestamp": "2026-05-16T12:34:56.789Z"
}
```

### 10.4. Exemplo — Hot-swap de modelo

```powershell
curl -X PUT http://localhost/api/models/active `
  -H "X-Admin-Token: change-me-in-production" `
  -H "Content-Type: application/json" `
  -d '{"model_name": "autoencoder"}'
```

Resposta `202 Accepted`:

```json
{
  "previous_model": "random_forest",
  "active_model": "autoencoder",
  "message": "Model swap from 'random_forest' to 'autoencoder' accepted. Loading in background — use GET /models to track the active model."
}
```

---

## 11. Frontend — Dashboard de Frota

Acesse `http://localhost` após `docker compose up`.

### 11.1. Tela principal

- **Header**: status de conexão SSE (`Telemetria ao vivo` / `Reconectando…`).
- **FleetKPIs**: cards com risco efetivo (`NORMAL` / `ALERTA` / `CRÍTICO`) calculado como `max(probability, alertProb)`.
- **AssetTable**: tabela de frota com o ativo `APU-Trem-042` em modo LIVE (atualizado pelo SSE).
- **AssetRadarChart**: radar com **normalização absoluta** (`min(100, (raw/teto) × 100)`) — sensores em grandezas físicas diferentes são comparados na mesma escala 0–100%.
- **AssetEfficiencyChart**: linha temporal de eficiência.

### 11.2. Normalização do radar

| Sensor | Teto físico | Mediana saudável | % de capacidade |
|---|---|---|---|
| TP2 | 12 bar | 10.1 | 84.2 % |
| TP3 | 12 bar | 10.1 | 84.2 % |
| H1 | 12 bar | 8.5 | 70.8 % |
| Motor_current | 10 A | 3.8 | 38.0 % |
| Oil_temperature | 80 °C | 64 | 80.0 % |
| Reservoirs | 12 bar | 7.0 | 58.3 % |

O polígono verde ("Ótimo") são as medianas saudáveis; o polígono azul ("Atual") é recalculado via `useMemo([sensorData])` a cada tick.

### 11.3. Hooks

| Hook | Função |
|---|---|
| `useSSE(url)` | Conexão SSE com reconexão exponencial; emite `SSEStatus` (`connecting` / `connected` / `error`) |
| `useSensorData()` | Seed via `GET /v1/predictions?size=30`, SSE @1Hz, prediction poll @5s, integração com WS de alertas |
| `useAlertWebSocket()` | Conecta em `/ws/alerts`, envia `ack`, responde `pong`, mantém estado de alertas |
| `usePredictionHistory()` | Paginação do histórico |

### 11.4. Rodando o frontend localmente (sem Docker)

```powershell
cd apps\frontend
corepack enable
pnpm install
pnpm dev
```

Acesse em `http://localhost:3000`. Defina `NEXT_PUBLIC_API_URL=http://localhost:8000` no `.env.local` se rodar a API separadamente.

---

## 12. Pipeline de Machine Learning

O diretório `apps/ml/` é independente, com seu próprio venv e Dockerfile (Jupyter Notebook na porta 8888).

### 12.1. Ambiente local

```powershell
cd apps\ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 12.2. Dataset

Baixe o **MetroPT-3 Air Compressor Dataset** da UCI:

https://archive.ics.uci.edu/dataset/791/metropt-3+dataset

Coloque o arquivo CSV em:

```
apps/ml/data/raw/MetroPT3(AirCompressor).csv
```

O TCC usa três datasets do Metro do Porto (detalhe em [`docs/datasets.md`](docs/datasets.md)):

| | MetroPT-3 (2020) | MetroPT 2022 | MetroPT2 |
|---|---|---|---|
| Período | 213 dias (fev–set 2020) | 152 dias (jan–jun 2022) | 91 dias (abr–jul 2022) |
| Linhas a 10 s | 1.516.948 | 1.077.495 (de 10,8 M a 1 Hz) | 705.563 (de 7,1 M a 1 Hz) |
| Falhas | 4 | 3 | 2 |
| Papel | treino + teste | treino + teste | só teste (outra APU) |

### 12.3. Pipeline completo

Todos os comandos rodam a partir de `apps/ml/` com o venv ativo:

```powershell
# 1. Ingestão (rótulos = intervalos de falha dos relatórios de manutenção)
python -m src.ingest_metropt          # MetroPT-3 (2020)
python -m src.ingest_metropt2022      # MetroPT 2022 (Zenodo 6854240)

# 2. Avaliação sem vazamento — walk-forward purgado (6 folds) × LOFO interno
python -m src.evaluate_nested --models random_forest logistic_regression
.venv-gpu/Scripts/python -m src.evaluate_nested --models xgboost autoencoder patchtst bilstm tcn mlp
python -m src.evaluate_nested --models cusum ewma --seeds 1   # baselines estatísticos
python -m src.audit_labels                                     # auditoria dos rótulos (secundária)

# 3. Artefatos servidos — os 7 modelos *_v3 (GPU para as redes)
.venv-gpu/Scripts/python -m src.train_production
```

O roteiro completo da tese (todas as avaliações, relatórios e manifesto) está em `scripts/reproduce-thesis.sh`.

### 12.4. Artefatos gerados

Em `apps/ml/models/` (os únicos servidos):

```
<nome>_v3.onnx            ← random_forest, xgboost, mlp, tcn, bilstm, patchtst, autoencoder
<nome>_v3_scaler.joblib   ← redes (padronização ajustada só no treino)
<nome>_v3_card.json       ← serving + decision_threshold + evidência fora do tempo
nested/<modelo>.json      ← avaliação aninhada (6 folds × 3 seeds)
eval_*.json               ← demais avaliações (temporal, cross-dataset, MetroPT2, …)
legacy/                   ← geração anterior arquivada (não servida)
```

### 12.5. Feature engineering

`MetroPTPreprocessor` (transformer sklearn) é compartilhado entre treino (`apps/ml/src/preprocessing.py`) e inferência (`apps/backend/src/services/preprocessing.py`). Cria **rolling features** sobre os 7 sensores analógicos: `std`, `ma` (moving average), `lag`, `roc` (rate of change), `min`, `max`. Como o backend não importa o pacote `ml/`, as duas implementações são mantidas **byte-for-byte equivalentes** — alterar uma exige espelhar na outra e re-treinar.

### 12.6. DVC — Versionamento de Dados (RNF-60 / RNF-61)

O pipeline de **ingestão + treino dos modelos de produção** (Random Forest e XGBoost — os dois candidatos do benchmark RF-18/RNF-36, ver `.env.example`) é versionado e reproduzível via [DVC](https://dvc.org/), com dados/artefatos grandes num remote S3-compatível (MinIO local) em vez do Git.

> **Git** versiona código e metadados DVC (`dvc.yaml`, `dvc.lock`, `*.dvc`); **DVC** gerencia os dados/artefatos grandes no remote storage.

**Nem todo output do `dvc.yaml` vai para o remote.** `data/raw/metropt-3+dataset.zip` (~208 MB) é o único dependency real movido para o cache/remote do DVC (`dvc add`, ponteiro `.dvc` no Git). Já `data/processed/metropt3.parquet` e todo `models/*.joblib`/`*.onnx` são declarados como `outs` do `dvc.yaml` com `cache: false` — isso os mantém no **grafo de dependências** do DVC (`dvc dag`/`dvc status` detectam quando ficam desatualizados em relação a `ingest.py`/`train_*.py`/ao parquet), mas o arquivo em si **continua commitado no Git normalmente**, exatamente como já era decidido desde a RNF-56/57 (ver `PENDENCIAS.md`). Por isso `dvc push` só envia o `.zip` bruto ao MinIO — o parquet e os modelos nunca aparecem no bucket, de propósito.

Escopo desta primeira passada: `ingest` → `train_random_forest` → `train_xgboost`. Os modelos de deep learning (`train_mlp.py`, `train_sequential.py` ×3 arquiteturas, `train_autoencoder.py`) e `promote_model.py` continuam existindo e funcionando exatamente como antes (§12.3), mas **não** são stages do `dvc.yaml` nesta versão — `promote_model.py` em particular não é sequer candidato a stage DVC (seu input real é o estado mutável de runs já logados num servidor MLflow, não um conjunto de arquivos com hash estável); os demais têm tempo de treino de dezenas de minutos a horas, não são o modelo ativo em produção (`ACTIVE_MODEL=random_forest_v2`) e um deles (`train_mlp.py`) nem sequer fixa seed hoje. Ver `PENDENCIAS.md` (seção RNF-60/RNF-61) para o racional completo.

#### Instalação

Dentro do venv de `apps/ml/` (§12.1) — `dvc[s3]` já está em `requirements.txt`:

```powershell
cd apps\ml
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### Configuração do remote (S3/MinIO)

O projeto já sobe um serviço `minio` em `docker-compose.yml` (bucket `dvc-store`, credenciais em `.env` — nunca no `.dvc/config`, que só guarda `url`/`endpointurl`/`region`):

```powershell
docker compose up -d minio
```

As credenciais (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`) são lidas do ambiente (via `.env`, o `dvc-s3`/boto3 as resolve automaticamente) — nunca ficam em `apps/ml/.dvc/config`, que é versionado no Git. Para apontar para um S3/MinIO diferente (ex.: produção), edite apenas o `endpointurl`:

```bash
dvc remote modify storage endpointurl https://seu-minio-ou-s3.exemplo.com
```

#### Obter os dados (dataset bruto do remote)

```powershell
cd apps\ml
dvc pull
```

Baixa `data/raw/metropt-3+dataset.zip` (~208 MB) do MinIO — sem isso, `dvc repro` tenta baixar automaticamente da UCI (`src/ingest_metropt.py`), mais lento e sujeito à instabilidade do link oficial.

#### Reproduzir o pipeline

```powershell
dvc repro
```

Recria `data/processed/metropt3.parquet` e os artefatos de `models/` (Random Forest + XGBoost) só se algo relevante mudou (script, dependência ou dado de entrada) — reexecuções sem mudanças são no-op.

#### Ver o grafo de dependências

```powershell
dvc dag
```

#### Ver o que mudou desde a última reprodução

```powershell
dvc status
```

#### Enviar dados/artefatos para o remote

```powershell
dvc push
```

#### Reconstruir do zero

Para forçar a reconstrução completa (ex.: após limpar `data/processed/` e `models/` manualmente, preservando `dvc.yaml`/`dvc.lock`/os `.dvc`):

```powershell
dvc repro --force
```

`data/raw/metropt-3+dataset.zip` nunca precisa ser apagado — ele é o dado de entrada, não uma saída do pipeline.

---

## 13. MLOps com MLflow

O serviço `mlflow` no `docker-compose.yml`:

- **Backend store**: PostgreSQL (`postgresql://user:password@db:5432/postgres`)
- **Artifact root**: volume Docker nomeado `mlflow_artifacts`
- **UI**: `http://localhost:5000`

### 13.1. Subindo apenas MLflow + DB

```powershell
docker compose up mlflow db -d
```

### 13.2. Treinos já logam automaticamente

Todos os scripts em `apps/ml/src/train_*.py` instanciam `MLFlowLogger` ou usam `mlflow.start_run()`. Configure o tracking URI:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python src/train_mlp.py --max-epochs 50
```

### 13.3. Promovendo o melhor modelo para produção

```powershell
cd apps\ml
python src/promote_model.py `
    --tracking-uri http://localhost:5000 `
    --experiment   mlp_metropt3 `
    --metric       test_f1_class1 `
    --dest-dir     models/
```

Após copiar o artefato, faça o hot-swap sem reiniciar:

```powershell
curl -X PUT http://localhost/api/models/active `
  -H "X-Admin-Token: change-me-in-production" `
  -H "Content-Type: application/json" `
  -d '{"model_name": "mlp"}'
```

---

## 14. Testes

### 14.1. Backend (pytest + SQLite em memória)

```powershell
# Via Docker
docker compose exec api pytest tests/ -v

# Localmente (não exige Postgres — fixtures usam SQLite in-memory)
cd apps\backend
pytest tests/ -v
```

Cobertura: rotas (`predict`, `predictions`, `health`, `simulator`, `models`), SSE, WebSocket, `ModelRegistry`, `InferencePipelineService`, exceptions, rate limit.

### 14.2. ML (pytest)

```powershell
cd apps\ml
pytest tests/ -v
```

Cobertura: `MetroPTPreprocessor`, `MetroPTBalancer`, ingestão, treino RF/XGBoost/MLP/sequenciais, `promote_model`.

### 14.3. Frontend (Vitest)

```powershell
docker compose exec frontend pnpm test

# Ou localmente:
cd apps\frontend
pnpm test
```

### 14.4. Frontend E2E (Playwright)

```powershell
cd apps\frontend
pnpm exec playwright install   # primeira vez
pnpm e2e                       # headless
pnpm e2e:headed                # com browser visível
pnpm e2e:ui                    # modo UI interativo
```

Specs: `e2e/dashboard_flow.spec.ts`, `e2e/failure_alert.spec.ts`.

### 14.5. Load Test — SSE sob concorrência (RNF-37)

`locust_streaming.py` (raiz do repo) mede a **latência de conexão SSE**
(handshake + cabeçalhos de `GET /api/stream/sensors`) sob >=100 conexões
concorrentes reais e mantidas abertas — não uma rajada de requests
independentes. Reaproveita o parsing/validação de eventos já existente em
`locust_sse.py` (RNF-28).

**Por que "latência de conexão" e não "tempo até o 1º evento"?** O stream
emite 1 evento/s por design (RF-12) num broadcast compartilhado com clock
próprio — um cliente recém-conectado pode legitimamente esperar até ~1s
pelo próximo tick antes do primeiro dado, o que é uma característica de
produto (cadência de 1Hz), não de performance/infra. Medir isso como
"latência" tornaria RNF-37 estruturalmente impossível de passar
independente de qualquer otimização. Confirmado empiricamente com `curl`/
socket cru: a conexão HTTP (200 OK, stream aberto) responde em poucos ms;
só o evento de dado varia conforme o alinhamento com o tick do broadcast.

```powershell
pip install -r requirements-dev.txt   # locust, psutil

# Stack precisa estar de pé (nginx expõe a porta 80)
docker compose up -d db api nginx

# 100 conexões concorrentes por 75s — via Nginx, mesmo path do frontend
python -m locust -f locust_streaming.py --host http://localhost `
    --headless -u 100 -r 20 --run-time 75s --csv=loadtest_results/run1
```

Variáveis de ambiente opcionais (nenhuma obrigatória — o endpoint hoje é
público, sem auth):

| Variável                | Uso                                                        | Default              |
| ------------------------ | ----------------------------------------------------------- | --------------------- |
| `STREAMING_AUTH_TOKEN`  | Envia `Authorization: Bearer <token>` se o endpoint exigir  | (nenhum)             |
| `SSE_HOLD_SECONDS`      | Quanto tempo cada cliente mantém a conexão aberta           | `45`                  |
| `SSE_PATH`              | Path do endpoint SSE                                        | `/api/stream/sensors` |
| `SSE_MIN_CONNECTIONS`   | Piso de conexões concorrentes p/ o veredito PASS/FAIL (RNF-68/69 — usado pelo job `load-smoke` do CI para rodar uma versão reduzida/rápida deste mesmo script, ver §14.7) | `100` |

O veredito RNF-37 (conexões, p50/p95/p99, PASS/FAIL) é impresso
automaticamente ao final da run headless.

### 14.6. Memory Leak Check (RNF-38)

`check_memory_leak.py` (raiz do repo) mede o **RSS real** do container
`api` (via `docker stats`, de fora — sem instalar nada na imagem) antes e
depois de ciclos de carga SSE, para diferenciar alocação normal (estabiliza
após aquecimento) de vazamento real (cresce ciclo a ciclo). Não usa
`tracemalloc` — ele só enxerga alocações Python e sub-mediria memória
nativa de asyncpg/ONNX Runtime/SQLAlchemy.

```powershell
docker compose up -d db api

python check_memory_leak.py --container api --url http://localhost/api `
    --clients 100 --cycles 3 --load-duration 30 --settle-seconds 10
```

Rodando fora do Docker (`uvicorn` local), use `--pid <PID>` em vez de
`--container` — medição via `psutil`, documentada no output como não
necessariamente representativa do ambiente containerizado de produção.

**Interpretação:** o script imprime RSS por ciclo (baseline frio, pós-
warmup — descartado do cálculo — e N ciclos de carga). O "crescimento"
reportado é sempre `final - pós-warmup` (não `final - baseline frio`),
porque a primeira carga sempre aquece pools/caches e infla a memória uma
única vez; o que importa para detectar leak é se os ciclos SEGUINTES
continuam crescendo.

### 14.7. Configuração de produção — workers & connection pool

Ambos configuráveis via `.env` (mesmo padrão do `ACTIVE_MODEL` — mudar
requer `docker compose up -d --force-recreate api`):

```bash
UVICORN_WORKERS=1     # apps/backend + docker-compose.yml (command do serviço api)
DB_POOL_SIZE=10       # src/core/config.py -> src/core/database.py
DB_MAX_OVERFLOW=20
```

**Workers — testado 1 vs 2, mantido 1** (evidência abaixo). Mais workers
significa mais PROCESSOS independentes, cada um carregando seu próprio
modelo ONNX + seu próprio `SensorStreamService`/broadcast loop + seu
próprio `InferencePipelineService` — não há compartilhamento de estado
entre workers nesta arquitetura. Com 1 worker já atendendo 100 conexões
SSE muito abaixo do SLA, 2 workers só duplicam custo:

| Config | RAM idle | RAM sob 100 SSE | p50 | p95 | p99 |
| ------ | -------: | ---------------: | --: | --: | --: |
| workers=1 (final) | 552 MB | 572 MB | 22 ms | **33 ms** | 51 ms |
| workers=2          | 1097 MB | 1120 MB | 16 ms | **48 ms** | 50 ms |

Workers=2 quase dobra a memória (2 modelos carregados) e piora a cauda
(p95 48ms vs 33ms — provável contenção de CPU entre 2 processos rodando
feature engineering + inferência ONNX a cada 1s, sem ganho de throughput
porque o event loop assíncrono de 1 worker já não é o gargalo para SSE).
**Conclusão baseada em dados: mais workers não ajudou neste workload.**

**Connection pool — mantido em 10/20 (default original), não testado
variações.** `GET /stream/sensors` não usa `Depends(get_db)` — nenhuma
conexão de banco é aberta por cliente SSE conectado; o único escritor no
Postgres é `InferencePipelineService.save_prediction`, uma vez por segundo,
independente de quantos clientes SSE estão conectados. O pool de conexões
é estruturalmente irrelevante para RNF-37/RNF-38 nesta arquitetura — testar
variações só para "ver o número mudar" violaria a instrução de não inflar
o pool sem justificativa real. Se o padrão de acesso ao banco mudar (ex.:
queries por cliente SSE), este ponto deve ser reavaliado.

### 14.8. Resultados — RNF-37 e RNF-38

**RNF-37** (config final: `workers=1`, `DB_POOL_SIZE=10`, ambiente:
Docker Desktop / Windows, via Nginx):

* Conexões simultâneas testadas: **200** (100 usuários × 2 ciclos de
  reconexão em 75s de run, pico observado de 101 conexões concorrentes
  nos logs do `api`)
* p50 = 22ms · **p95 = 33ms** · p99 = 51ms
* **RNF-37: PASS** (100+ conexões, p95 < 200ms — margem de ~6×)

**RNF-38** (3 ciclos de 100 clientes × 30s, assentamento de 10s, métrica:
RSS real do container `api` via `docker stats`):

* Baseline (pós-warmup): 564.5 MB
* Final (após 3 ciclos): 564.6 MB
* Crescimento: **+0.1 MB**
* **RNF-38: PASS** (limite 50 MB — sem sinal de leak)

Resultados brutos (CSV do Locust, logs) em `loadtest_results/` (gerado
localmente, não versionado — reproduza com os comandos acima).

**Limitação do ambiente:** testado em Docker Desktop para Windows numa
máquina de desenvolvimento única, não em infraestrutura de produção real
(sem rede entre hosts, sem múltiplas réplicas, sem load balancer externo).
Os números absolutos podem não se transferir diretamente para produção,
mas a CONCLUSÃO relativa (workers=1 > workers=2 para este workload; pool
de conexões é irrelevante para SSE) depende da arquitetura da aplicação,
não do hardware, e deve se manter.

### 14.9. CI/CD Pipeline (RNF-68 / RNF-69)

Workflow único: [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
Dispara em `push`/`pull_request` para `main`.

```text
Pull Request / Push
     │
     ├── Check Environment Variables ──┐
     ├── Dependency Security Audit ────┤
     ├── Lint Python (ruff/black/mypy) ┤
     ├── Test Python (pytest+cov) ─────┤  ← todos em paralelo,
     ├── Mutation Testing (18 grupos) ─┤    sem dependência real
     ├── Lint TypeScript ──────────────┤    entre si
     ├── Test TypeScript (vitest+cov) ─┤
     ├── E2E (Playwright+MSW) ─────────┤
     └── Load Smoke Test (Locust) ─────┘
              │
              ▼
      Mutation Score Gate (agrega os 18 grupos)
              │
              ▼
         Quality Gate (agrega TODOS os jobs acima)
              │
              ▼
           SUCCESS / FAILURE
```

**RNF-68 — por que quase tudo roda em paralelo:** auditoria desta task
encontrou o pipeline anterior encadeando jobs (`lint → test`, `lint → test →
e2e`) que não tinham dependência REAL entre si — só compartilhavam runner
por conveniência de YAML. `pytest` não precisa que `ruff`/`black`/`mypy`
tenham passado antes (só precisa das mesmas dependências instaladas, que
cada job já instala por conta própria); o E2E sobe seu próprio `next dev` e
usa MSW, não depende da suíte Vitest ter passado antes. Removido todo
`needs` que não refletia uma dependência de dado/artefato real — o único
`needs` que sobrou onde faz sentido é `mutation-score-gate` (precisa dos 18
grupos de mutation testing terem terminado para agregar) e o `quality-gate`
final (precisa de todos, de propósito).

**RNF-68 — status real, medido no GitHub Actions (não estimado):** a meta
de <15 min **não foi atingida**. Timeline honesta de 4 execuções reais e
limpas (mesmo branch, `concurrency` já em vigor, sem contaminação entre
runs):

| Run | Configuração | Pipeline total | Gargalo (job mais lento) |
|---|---|---|---|
| 35638962074 | 9 grupos, sem `-n auto` | 1h08min | `preprocessing.py+simulator.py` — 67min |
| 35648496340 | 18 grupos, com `-n auto` | 50min | `model_service.py` sozinho — 50min |
| 35654114583 | 18 grupos, sem `-n auto` | 46min | `simulator.py` sozinho — 46min |
| 35659010834 | 18 grupos, sem `-n auto` (final) | 48min | `simulator.py` sozinho — 47min |

Causa raiz real (lida em `mutmut/__init__.py`, não suposta): mutmut decide
sobrevivência de um mutante só pelo exit code do `runner` configurado — um
mutante SOBREVIVENTE não tem "primeiro teste que falha" pra cortar em `-x`,
então reroda a suíte inteira (708 testes) até o fim. Isso, multiplicado
pelo número de mutantes de cada arquivo, é o gargalo — não o número de
grupos do matrix. Duas correções tentadas:

1. **Matrix de 9 → 18 grupos (1 arquivo por grupo)** — paralelismo real
   adicional (verificado programaticamente: cobre exatamente os mesmos 18
   arquivos de `[tool.mutmut] paths_to_mutate`, sem duplicata nem omissão).
   **Funcionou de verdade**: 1h08min → ~46-48min.
2. **`-n auto` (pytest-xdist) no runner do mutmut** — media localmente ~77s
   serial → ~30-35s com workers (16 núcleos da máquina de desenvolvimento).
   **Não funcionou no runner real do GitHub Actions**: o único par
   antes/depois limpo (`model_service.py` isolado nas duas runs) foi de
   38min sem `-n auto` para 50min com — mais lento, não mais rápido (menos
   núcleos disponíveis no runner hospedado do que na máquina de teste).
   Revertido — prova real do GitHub Actions prevalece sobre benchmark
   local quando os dois discordam (ver comentário completo em
   `apps/backend/pyproject.toml [tool.mutmut]`).

Com o teto real de paralelismo por arquivo já esgotado (18 grupos = o
máximo que dá pra dividir sem fatiar mutantes de um mesmo arquivo entre
jobs), o gargalo estabilizou em `simulator.py` sozinho (~46-47min,
reproduzido em 2 execuções consecutivas). Fechar o gap até <15min exigiria
uma alavanca que este trabalho não implementou: sharding dos mutantes de UM
MESMO arquivo por ID entre múltiplos jobs (mutmut permite rodar um
subconjunto de IDs de mutante) — engenharia real adicional, com risco de
regressão na agregação do score entre shards, fora do escopo de RNF-68/69
(arquitetura do pipeline existente) e registrada aqui como recomendação de
trabalho futuro, não como algo simulado ou escondido.

**Mutation Testing — 18 grupos (1 arquivo cada; antes 4, depois 9):** é a
etapa mais lenta de longe (25-90 min sequencial para os 1401 mutantes/18
arquivos, ver `RELATORIO-RNF-64-RNF-65.md`) — granularidade máxima por
arquivo é o teto real de paralelismo disponível sem fatiar mutantes de um
mesmo arquivo entre jobs (ver tabela de RNF-68 acima).

**Load Smoke Test (novo, RNF-68/69):** sobe uma stack Docker isolada
(`db`+`redis`+`api`, própria deste job, destruída ao final) via
[`docker-compose.ci-load-smoke.yml`](docker-compose.ci-load-smoke.yml) —
publica a porta 8000 da `api` direto no host e **não** sobe `nginx`/
`frontend` (subir `nginx` forçaria o build completo do Next.js só para o
smoke alcançar a API por trás do proxy, sem necessidade: o smoke mede a
API, não o Nginx). Roda uma versão REDUZIDA de
[`locust_streaming.py`](locust_streaming.py) (RNF-37) — 15 usuários/25s via
`SSE_MIN_CONNECTIONS=15`, não os 100 usuários/75s do benchmark completo
(esse continua documentado em §14.5 para execução manual — pesado demais
para o orçamento de 15 min do CI). Mesma SLA de latência (p95 < 200ms) do
RNF-37, só com concorrência menor — detecta regressão grosseira (erro
HTTP, conexão recusada, latência anormal), não substitui o benchmark
completo.

**Accessibility (RNF-66/67):** os testes de acessibilidade
(`__tests__/a11y.test.tsx`, axe + simulação real de teclado via
`userEvent`) já rodam dentro da suíte geral do Vitest no job
`test-typescript` — o job `test-typescript` FALHA de verdade se qualquer
violação axe Critical/Serious for detectada (nenhum gate especial
necessário além do `vitest run` normal). Um segundo step roda só esse
arquivo de novo com `--reporter=json` para publicar um artifact nomeado e
fácil de achar (`accessibility-report`), sem duplicar a suíte inteira.

**Quality Gates preservados (nenhum reduzido para "caber" no tempo):**

| Gate | Piso | Job |
|---|---|---|
| Cobertura Python | ≥ 85% | `test-python` (`pytest --cov`, `fail_under` em `pyproject.toml`) |
| Mutation Score | ≥ 70% | `mutation-score-gate` (agrega os 19 grupos — grupo 19 = `inference_cache.py`, RNF-70/71) |
| Cobertura Frontend | ≥ 75% | `test-typescript` (`vitest run --coverage`, `thresholds` em `vitest.config.ts`) |
| Acessibilidade | axe Critical/Serious = 0 | `test-typescript` (`__tests__/a11y.test.tsx`) |
| Segurança | 0 vulnerabilidades High/Critical em produção | `security-audit` |
| Import boundaries | sem violação | `test-python` (`lint-imports`, RNF-56) |
| Tamanho de componente | ≤ 200 linhas | `lint-typescript` (RNF-58) |

**Artifacts publicados (RNF-69)** — todos com `if: always()` onde a falha
do teste ainda é o cenário mais importante para investigar:

| Artifact | Job | Conteúdo |
|---|---|---|
| `coverage-python` | `test-python` | `htmlcov/`, `coverage.xml`, `pytest-report.xml` (JUnit) |
| `mutmut-summary-group-N` | `mutation-testing` (×19) | JSON por grupo — score/killed/survived |
| `coverage-frontend` | `test-typescript` | `coverage/` (HTML navegável + `lcov.info`) |
| `accessibility-report` | `test-typescript` | `a11y-report.json` (JSON reporter do Vitest) |
| `storybook-build` | `test-typescript` | `storybook-static/` — catálogo de componentes navegável |
| `playwright-report` | `test-e2e` | HTML navegável (`pnpm exec playwright show-report`) |
| `e2e-results` | `test-e2e` (só em falha) | screenshots + `trace.zip` por teste falho |
| `locust-report` | `load-smoke` | CSV + HTML do Locust |

Baixe em qualquer execução do workflow: aba **Actions** → run → seção
**Artifacts** no rodapé da página. Num PR, o link aparece direto no check
do workflow.

**Investigando uma falha:**
1. Veja qual job falhou no resumo do PR/Actions.
2. Baixe o artifact correspondente (tabela acima).
3. `playwright-report`/`coverage-frontend`: abra `index.html` localmente
   (navegável, sem servidor — ou `pnpm exec playwright show-report` para o
   primeiro).
4. `e2e-results`: `pnpm exec playwright show-trace trace.zip` abre o
   trace viewer interativo (timeline, DOM snapshots, network).
5. `mutmut-summary-group-N`: JSON simples (`score`, `killed`, `survived`,
   `total`) — o log completo do `mutmut run` fica no log do próprio job
   (não é um artifact, pode crescer muito para grupos com muitos
   sobreviventes).
6. `locust-report`: `loadtest-smoke.html` — mesmo formato do benchmark
   manual de §14.5.

**Rodando localmente antes de abrir o PR** — mesmos comandos usados pelo
CI, seção a seção:

```powershell
# Backend
cd apps\backend
ruff check . ; black --check . ; mypy . --ignore-missing-imports
# RNF-70/71 — os testes de InferenceCache exigem Redis real (TTL observável,
# não mock; ver §14.10). `docker compose up -d redis` primeiro, ou aponte
# TEST_REDIS_URL para qualquer Redis acessível (default: localhost:6379/15).
$env:TEST_REDIS_URL = "redis://localhost:6379/15"
pytest --cov=src --cov-report=term-missing
lint-imports

# Frontend
cd apps\frontend
pnpm eslint . ; pnpm prettier --check . ; pnpm check:component-size
pnpm exec vitest run --coverage
pnpm exec playwright test   # requer `pnpm e2e:setup` antes, 1ª vez

# Mutation testing (local, escopo completo — 25-90 min, ver §3 do
# RELATORIO-RNF-64-RNF-65.md)
cd apps\backend
mutmut run
```

**Limitação conhecida:** o tempo total do pipeline (RNF-68) só pode ser
comprovado no GitHub Actions real (wall-clock entre início e fim do
workflow) — rodar cada comando localmente valida CORRETUDE, não mede
paralelismo real de runners.

### 14.10. Cache de Inferência com Redis (RNF-70 / RNF-71)

Relatório completo (auditoria, baseline, `EXPLAIN ANALYZE`, arquitetura do
`InferenceCache`, testes, benchmark): **[RELATORIO-RNF-70-RNF-71.md](RELATORIO-RNF-70-RNF-71.md)**.

**Resumo:** `POST /predict/` ganhou um cache-aside via Redis (mesma
instância já usada pelo broker do Celery, RNF-50/51 — isolado num DB Redis
diferente, sem serviço novo). Chave = hash dos 12 sensores + modelo ativo;
TTL fixo de 60s (RNF-71). Auditoria mostrou que o caminho de `/predict/` já
era barato no banco (1 INSERT + 1 SELECT, ambos < 0,15ms via Index/PK scan,
sem Seq Scan) — nenhum índice novo foi justificado, nenhuma migration foi
criada.

| Métrica | Antes (sem cache) | Depois (cache hit) |
|---|---:|---:|
| p50 | 56 ms | 44 ms |
| p95 | 68 ms | **47 ms** |
| p99 | 75 ms | 58 ms |

**RNF-70 (p95 < 50ms em cache hit): PASS** — 177 requisições reais via
[`locust_predict.py`](locust_predict.py), 0 falhas, medido contra a API
real (rate limit de 100/min, RNF-19, respeitado — nunca contornado).

**RNF-71 (TTL de 60s observável): PASS** — TTL confirmado contra Redis real
(`55 <= TTL <= 60`) e expiração real demonstrada (chave expira, próxima
requisição idêntica é um MISS genuíno, nova inferência).

```bash
# Reproduzir o benchmark (stack real, mesma do job load-smoke)
docker compose -f docker-compose.yml -f docker-compose.ci-load-smoke.yml up -d --build db redis api
PREDICT_MODE=cache_hit PREDICT_WAIT_SECONDS=0.8 \
locust -f locust_predict.py --host http://localhost:8000 \
       --headless -u 1 -r 1 --run-time 150s --csv=loadtest_results/predict_cache_hit
```

---

## 15. Demo do Simulador

Sequência sugerida para a defesa do TCC:

```powershell
# 1. Verificar modo atual
curl http://localhost/api/simulator/mode

# 2. Ativar degradação progressiva (~5 min para drift completo)
curl -X PUT http://localhost/api/simulator/mode `
  -H "Content-Type: application/json" `
  -d '{"mode": "DEGRADATION"}'

# 3. Falha iminente — dispara alertas WebSocket
curl -X PUT http://localhost/api/simulator/mode `
  -H "Content-Type: application/json" `
  -d '{"mode": "FAILURE"}'

# 4. Voltar ao normal
curl -X PUT http://localhost/api/simulator/mode `
  -H "Content-Type: application/json" `
  -d '{"mode": "NORMAL"}'
```

O que esperar no dashboard:

| Modo | Comportamento esperado |
|---|---|
| `NORMAL` | Radar estável, polígono "Atual" próximo do "Ótimo"; score < 30 % |
| `DEGRADATION` | Polígono "Atual" diverge gradualmente; score sobe → zona ALERTA |
| `FAILURE` | Score > 65 %; toasts via WebSocket; badge LIVE âmbar/vermelha |

---

## 16. Troubleshooting

### `POST /predict/` retorna 503

**Causa**: artefato do modelo ativo não encontrado.

**Solução**: verifique `apps/ml/models/`. Treine o modelo correspondente ou troque para um disponível:

```powershell
curl -X PUT http://localhost/api/models/active `
  -H "X-Admin-Token: change-me-in-production" `
  -d '{"model_name": "random_forest"}'
```

### `FileNotFoundError: Simulator parquet not found`

**Causa**: o parquet do MetroPT-3 não foi gerado.

**Solução**:

```powershell
cd apps\ml
python -m src.ingest_metropt
```

O backend lê o parquet de `/ml/data/processed/metropt3.parquet` (montagem do volume). Garanta que `apps/ml/data/processed/metropt3.parquet` exista no host.

### Autoencoder retorna score sempre próximo de 0 ou 1

**Causa**: `mse_threshold` em `autoencoder_v1_card.json` desatualizado em relação ao `.onnx`.

**Solução**:

```powershell
cd apps\ml
python src/train_autoencoder.py
```

### `alembic upgrade head` falha com `InvalidPasswordError` ou DNS error em `db`

**Causa**: `apps/backend/.env` aponta para hostname `db` (rede Docker) ao rodar fora do container.

**Solução**: use `localhost` ao rodar Alembic local:

```dotenv
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/tcc_db
```

### `ACTIVE_MODEL` ignorado ao subir o contêiner

**Causa**: variável não exportada antes do build, ou cache de imagem.

**Solução**:

```powershell
docker compose up --build api -d
```

### PowerShell bloqueia ativação do venv

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Frontend devolve 504 Gateway Timeout em rotas novas

**Causa**: Turbopack compila rotas sob demanda no primeiro acesso (>60 s em árvores pesadas).

**Solução**: já mitigado no `infra/nginx/nginx.conf` (`proxy_read_timeout 180s` no bloco `/`). Aguarde o primeiro compile e atualize a página.

### Conexão SSE/WS cai após 60 s

**Causa**: timeout do reverse proxy.

**Solução**: já mitigado no Nginx — `proxy_read_timeout 3600s` para `/api/stream/` e `/ws/`. Troubleshooting completo de SSE/WS (handshake, buffering, headers, CORS): §4.3 e §4.4.

### Frontend lança `NEXT_PUBLIC_API_URL não está definida`

**Causa**: `apps/frontend/.env.local` não existe — este arquivo é gitignorado e **não** é o mesmo que o `.env` da raiz (ver §7).

**Solução**:

```bash
cp apps/frontend/.env.local.example apps/frontend/.env.local
docker compose up -d --build frontend   # ou `pnpm dev` se rodando fora do Docker
```

### Editei um componente do frontend e nada mudou na tela

**Causa**: Turbopack (Next.js dev server) às vezes não detecta mudanças de arquivo através do bind mount do Docker Desktop no Windows — o HMR mostra `[HMR] connected`, mas continua servindo a versão antiga, sem erro. `WATCHPACK_POLLING=true` (já definido no `docker-compose.yml`) não resolve porque essa variável é específica do watcher do webpack, não do Turbopack.

**Solução**: force um reload completo do processo:

```bash
docker compose restart frontend
```

### Docker Desktop com `out of memory` no `api`

**Causa**: limite de 3 GB definido + carga do parquet + ONNX session de modelos sequenciais.

**Solução**: aumente o limite em `docker-compose.yml` (`deploy.resources.limits.memory`) ou suba o Docker Desktop para 8+ GB em **Settings → Resources**.

### Known Issues (não corrigidos nesta task — fora do escopo)

Divergências/observações reais encontradas na auditoria (RNF-41/RNF-42), documentadas em vez de corrigidas porque esta é uma task de documentação, não de mudança de comportamento:

- **`proxy_buffering` não está explicitamente desativado no bloco `/api/stream/`** de `infra/nginx/nginx.conf`. Funciona porque `chunked_transfer_encoding off` + `X-Accel-Buffering: no` já bastam nesta versão do Nginx, mas a diretiva "canônica" para SSE (`proxy_buffering off;`) não está presente. Se o comportamento de streaming mudar em uma atualização do Nginx, este é o primeiro lugar a checar.
- **`/api/` (bloco REST genérico) herda `proxy_read_timeout 3600s`**, o mesmo valor usado para SSE/WS — nenhuma rota REST precisa de uma conexão de 1 hora; não é um bug funcional, mas é uma configuração mais permissiva do que o necessário para esse bloco.
- **`ALLOWED_ORIGINS` inclui `http://localhost:8000`** no `.env` atual — não há nenhum serviço exposto diretamente nessa porta neste `docker-compose.yml` (a API só é alcançável via Nginx em `:80`), então essa origem parece vestigial de uma configuração anterior sem proxy.
- **Imagem do `mcp-server` grande (~6–7 GB) (RF-20/RNF-44/RNF-62)**: `pip install torch` da PyPI padrão inclui dependências CUDA (`nvidia-*`, ~2 GB) mesmo num container CPU-only sem GPU. Funciona (PyTorch cai para CPU automaticamente — `Use pytorch device_name: cpu` no log). A remoção do `chromadb` na RNF-62 já tirou ~40 pacotes transitivos (`onnxruntime`, `kubernetes`, `grpcio`, `opentelemetry-*`, `posthog`, …), mas `torch`+CUDA continuam dominando. Otimização futura: instalar `torch` a partir do índice CPU-only da PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) no `Dockerfile` — não feito nesta task para não re-validar toda a stack (o `pip-audit` já está limpo com o `torch` padrão).
- **PDF sem texto extraível é reprocessado a cada execução** (RF-20): como nenhum `file_hash` é gravado para um arquivo que gerou zero chunks, ele nunca é marcado como "já visto" — cada run tenta extrair de novo (custo: só a extração via pypdf, nenhum embedding é gerado). Decisão deliberada: se o PDF ganhar texto extraível depois (ex.: substituído por uma versão não-escaneada), a próxima execução já pega automaticamente, sem precisar de nenhuma ação manual.
- **Trocar `EMBEDDING_MODEL` não invalida embeddings antigos automaticamente**: cada chunk registra `embedding_model` nos metadados, mas a lógica de skip/reindex compara só `file_hash` — se você trocar de modelo sem tocar nos PDFs, os embeddings antigos (gerados pelo modelo anterior) continuam no vector store, agora "misturados" com um `embedding_model` diferente do `EMBEDDING_MODEL` atual. Fora do escopo desta task (RF-20 pede consistência do modelo *dentro* de uma mesma indexação, não migração entre modelos); se for trocar de modelo, apague `data/chroma/` antes de reindexar.
- **`tests/test_simulator.py` (backend) falha na coleta** com `IndexError: 3` em `Path(__file__).resolve().parents[3]` — pré-existente, não introduzido nem corrigido pela RF-22 (confirmado via `git stash` antes desta task). Contorno usado para rodar a suíte: `pytest --ignore=tests/test_simulator.py`.
- **Llama 3.2 3B nem sempre segue a instrução de branch "Limitações" do System Prompt (RF-22)**: quando o MCP não retorna nenhum trecho relevante, o modelo às vezes mantém a estrutura completa do template (preenchendo "Não especificado nos trechos recuperados" nas seções, o que é seguro) em vez de trocar para a seção alternativa "## Limitações" exatamente como instruído — e uma vez chegou a citar a própria query do usuário como se fosse uma referência de manual. Validado que o modelo **nunca inventa** procedimento/peça/valor técnico nesses casos (a regra de segurança central se mantém), mas o *formato* exato da branch não é 100% determinístico com um modelo de 3B rodando localmente — limitação conhecida de modelos pequenos, não um bug de código.
- **`apps/backend/requirements.txt` puxa `nvidia-nccl-cu12` (~340 MB) como dependência transitiva de `mcp` (RF-22)**, mesmo o backend sendo só um *cliente* MCP (nunca roda modelos de ML locais via essa lib). Não foi investigado a fundo qual extra do `mcp`/`opentelemetry` trafega isso — funciona normalmente (a lib nunca é importada em runtime), mas infla a imagem sem necessidade real. Mesma classe de problema do torch/CUDA no mcp-server (RF-20).
- **`anyio`/`idna`/`typing_extensions` estavam com pin exato (`==`) em `apps/backend/requirements.txt`**, congelados de um `pip freeze` anterior, e conflitavam com as versões mínimas exigidas por `mcp` (RF-22). Resolvido removendo o pin exato dessas três dependências transitivas de baixo nível (deixando o pip resolver a versão compatível) — os pins de bibliotecas de topo (`fastapi`, `httpx`, `pydantic`, etc.) foram mantidos intactos.
- **Rate limit de alertas críticos (RF-24) usa Postgres, não Redis** — decisão deliberada (nenhum cache existia no projeto; ver §4.10 para a análise completa). Funciona corretamente no volume atual (1 linha por ativo simulado), mas expiração é verificada na leitura (não expurgada em background) e não há índice dedicado em `expires_at` — não escalaria da mesma forma para milhares de equipamentos sem ajustes.
- **Telegram (RF-24) não foi testado contra a API pública real** — nenhuma credencial real (`TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`) está disponível neste ambiente de desenvolvimento. Toda a validação de HTTP usa mock; a lógica de negócio (threshold, rate limit, concorrência, orquestração) foi validada com infraestrutura real (Postgres real, classes reais), só a chamada de rede ao Telegram em si é simulada.
- **E-mail via Resend (RF-25) não foi testado contra a API real** — mesma limitação do Telegram acima, sem `RESEND_API_KEY` real neste ambiente. `EmailNotificationAdapter` é o primeiro canal de e-mail do projeto (nenhuma integração existia antes desta task).
- **Configuração de alertas (RF-25) é global, não por usuário** — o projeto não possui sistema de usuários; ver §4.11 para a decisão completa.
- **Fila de notificações (RNF-50/51) sem retry automático e sem result backend** — decisões deliberadas de simplicidade; ver §4.12 para o raciocínio completo.

---

## 17. Segurança (RNF-62 / RNF-63)

### 17.1. Dependency Security

**Ferramentas** — `pip-audit` (Python) e `pnpm audit` (Node). A base de
dados de vulnerabilidades vem da PyPI Advisory / OSV e do GitHub Advisory.

```bash
# Backend — auditar EXATAMENTE o que vai para a imagem de produção.
# (rode numa imagem python:3.11-slim limpa; requirements.txt agora é UTF-8)
pip install pip-audit
pip-audit -r apps/backend/requirements.txt

# mcp-server
pip-audit -r apps/mcp-server/requirements.txt

# Frontend — só as dependências de produção (ignora jsdom/storybook/vitest/
# eslint/shadcn, que são devDependencies e não entram no bundle).
cd apps/frontend && pnpm audit --prod --audit-level high
```

**Periodicidade recomendada** — a cada release e, no mínimo, mensalmente
(CVEs novas aparecem o tempo todo). O CI (`security-audit`, ver §17.5) roda
em todo push/PR para `main`.

**Processo de correção**

1. `pip-audit` / `pnpm audit` → identificar pacote, versão, CVE, severidade,
   e se é dependência **direta** ou **transitiva** e de **produção** ou de
   **desenvolvimento**.
2. Para cada High/Critical de produção: verificar compatibilidade da versão
   corrigida, atualizar `requirements.txt` / `package.json` (+ lockfile),
   **rodar a suíte de testes e o build**, e re-auditar.
3. Nunca fazer downgrade/pin artificial só para esconder o achado.
4. Se a correção não for possível de imediato (sem release, ou exige
   upgrade em cascata que quebra outra coisa): documentar tecnicamente o
   motivo e por que o caminho vulnerável **não é alcançável** — em
   `PENDENCIAS.md` e como `--ignore-vuln <ID>` explícito no CI (assim
   qualquer achado **novo** ainda quebra o build).

**Distinção produção vs. desenvolvimento**

| Onde | O que conta como "produção" |
| --- | --- |
| `apps/backend` | só `requirements.txt` (o Dockerfile instala só ele). `pytest`/`pytest-asyncio`/`pytest-cov` foram movidos para `requirements-dev.txt`. |
| `apps/frontend` | só `dependencies` do `package.json`. `shadcn` é um CLI de scaffold (`pnpm dlx shadcn …`) — nada em `app/`/`components/`/`lib/` o importa — e foi movido para `devDependencies`. |
| `apps/mcp-server` | `requirements.txt` inteiro (o Dockerfile instala só ele). `pytest` foi movido para `requirements-dev.txt`. |
| build-time do Next | `postcss`/`@babel/core`/`browserslist`/`baseline-browser-mapping` são deps de produção do `next` mas só rodam no `next build`, não no runtime servido — tratados com `pnpm.overrides`. |

**mcp-server — remoção do `chromadb` + upgrade do stack de embeddings (RNF-62)**

Auditado com `pip-audit -r apps/mcp-server/requirements.txt` numa imagem
`python:3.11-slim` limpa (igual ao Dockerfile). Árvore de produção resolvida:
**82 dependências, 0 vulnerabilidades** (`No known vulnerabilities found`).

| Pacote | Antes | Depois | Vulnerabilidade | Ação |
| --- | --- | --- | --- | --- |
| `chromadb` | `0.5.23` | **removido** | `CVE-2026-45833` (Critical), `CVE-2026-45830` / `CVE-2026-45831` (High 8.8) — code injection / RBAC no **componente servidor HTTP** do chromadb. `patched: None` em **toda** versão publicada (faixa afetada `>= 0.4.17, <= 1.5.9`). Subir para a última (`1.5.9`) só adiciona `CVE-2026-45829` (Critical, pré-autenticação). Nenhuma versão do chromadb passa no `pip-audit`. | Substituído por [`vector_store.py`](apps/mcp-server/vector_store.py) — `sqlite3` (stdlib) + `numpy` (já presente via `sentence-transformers`), zero dependência nova. Mesmo contrato do mcp-server (`PersistentClient` / `get_or_create_collection` / `add` / `upsert` / `query(include=["…","embeddings"])` / `get(where=…)` / `count` / `delete`), mesma dimensão de embedding (384), mesma distância L2 para pré-selecionar candidatos — o score final continua sendo a cosine similarity calculada em `semantic_search.py`. O corpus real (3 manuais → 9 chunks) torna a busca por força bruta em `numpy` instantânea. Reindexação explícita e validada (9 chunks, 384-dim, busca coerente por tema, idempotência). |
| `sentence-transformers` | `3.3.1` | `6.0.1` | (fixava `transformers==4.46.3`) | upgrade em cascata |
| `transformers` | `4.46.3` | `5.17.0` | 26 CVEs — RCE via arquivo de modelo malicioso (High), ReDoS no tokenizer (Medium), etc.; `4.46.3` já tinha 8 sem correção publicada. | `5.17.0` = 0 CVEs. O conflito antigo (`chromadb 0.5.x` limitava `tokenizers<=0.20.3`; `transformers>=4.53` exige `tokenizers>=0.21`) **deixou de existir** com a saída do chromadb. |
| `tokenizers` | `0.20.3` | `0.23.2` | — | acompanha `transformers` 5.x |
| `torch` | transitivo (`2.x`) | `2.14.0` | versões `< 2.14` tinham CVEs High | pin explícito (0 CVEs) |
| `pypdf` | `5.1.0` | `6.18.0` | 2 High (loop infinito em imagem inline não terminada) + ~39 DoS Medium/Low | upgrade (0 CVEs) |

O **modelo de embeddings não mudou** — `paraphrase-multilingual-MiniLM-L12-v2`
(384 dimensões, CPU-only, `trust_remote_code` nunca ligado, nenhum modelo
vindo de entrada de usuário). A env `CHROMA_DB_PATH` e o diretório `data/chroma`
foram mantidos (compatibilidade com deploys/compose existentes); o diretório
agora guarda `vector_store.sqlite3`.

### 17.2. Log Security

**Dados que NUNCA devem ser registrados** — e-mail, telefone, nome de
pessoa, endereço, IP tratado como dado pessoal, tokens, API keys,
`Authorization`, cookies, credenciais, Telegram `chat_id`, IDs pessoais,
payloads com dados pessoais, stack traces com secrets, URLs com credenciais.

**Sanitização centralizada** — `apps/backend/src/core/log_sanitizer.py` é um
único `structlog` processor (`redact_sensitive`) ligado no fim da cadeia em
`src/core/logging.py` (antes do renderer). Nenhuma chamada `log.*` espalhada
pelo código precisa sanitizar nada manualmente:

```
Application → structlog (contextvars, level, timestamp)
            → [prod] ExceptionRenderer
            → redact_sensitive   ← RNF-63
            → JSONRenderer / ConsoleRenderer → stdout
```

O que ele faz, recursivamente em dicts/listas:

- **Por nome de chave** (`authorization`, `*token*`, `api_key`, `secret`,
  `password`, `cookie`, `chat_id`, `*_email`, `phone`, `*_name` de pessoa,
  `address`, …) → valor vira `"***"`.
- **Por formato do valor** → `Bearer <x>`, URL de Bot API do Telegram
  (`/bot<id>:<token>/`), credenciais em DSN (`postgres://user:senha@`,
  `redis://:senha@`), e-mail → substring trocada por marcador.
- **IP do cliente** (`client`, `peer`, `remote_addr`, repr de
  `starlette…Address`) → `ip#<8 hex>` (hash estável — ainda dá para dizer
  "mesmo cliente ou não" no diagnóstico, sem gravar o IP).

O sanitizer **não altera os dados usados pela aplicação** — só a
representação destinada ao log. Contexto útil não sensível (`equipment_id`,
`probability`, `latency_ms`, nome do evento, tipo da exceção…) é preservado.

**Testes de regressão** — `apps/backend/tests/test_log_privacy.py` (17
casos) emite eventos REAIS pelo `structlog` já configurado e inspeciona a
**linha JSON efetivamente escrita** (não `sanitize(x) == y` isolado). Se o
processor sair da cadeia, os testes quebram.

### 17.3. API Security

**OWASP ZAP** — scan `baseline` (passivo: spider + regras passivas, sem
ataque ativo) via container oficial.

```bash
# 1. Subir só o necessário (a stack expõe a porta 80 no nginx)
docker compose up -d db redis api nginx

# 2. Baseline contra o nginx (cobre frontend + proxy + headers)
docker run --rm --add-host=host.docker.internal:host-gateway \
  -v "$PWD/apps/backend/.audit_tmp/zap:/zap/wrk:rw" \
  ghcr.io/zaproxy/zaproxy:stable \
  zap-baseline.py -t http://host.docker.internal/ \
  -J zap.json -r zap.html -I

# 3. (opcional) API por spec — só com DEBUG=true, quando /openapi.json existe
#    zap-api-scan.py -t http://host.docker.internal/openapi.json -f openapi -I
```

**Onde o relatório é gerado** — nos formatos passados em `-J`/`-r`/`-w`
(JSON / HTML / Markdown) dentro do volume montado. Não versionar os
relatórios (são artefatos de execução).

**Limitações do scan**

- É `baseline` (passivo). O scan `ativo` (`zap-api-scan.py`) injeta
  payloads e **trava nos endpoints SSE** (`/stream/sensors`,
  `/v1/maintenance/suggest/stream`) — que nunca fecham a conexão. Excluir
  esses paths antes de um scan ativo.
- Endpoints que exigem `X-Admin-Token` (`/models*`, `/v1/settings/*`) não
  são exercidos autenticados (não colocar token real no repo). Cobertura
  autenticada fica como scan manual documentado.
- ZAP não roda no CI (imagem ~1.5 GB, precisa da stack de pé) — o
  procedimento acima é reproduzível localmente; ver relatório da task.

**Resultado mais recente** (2026-09-18, baseline contra `nginx` real —
frontend + api + mcp-server de pé, `-t http://host.docker.internal/`, 64
URLs rastreadas):

```
FAIL-NEW: 0   WARN-NEW: 7   PASS: 60
Por risco (ZAP): High 0 · Critical 0 · Medium 12 · Low 11 · Informational 30
```

**0 High/Critical** — critério do RNF-62 atendido. Os 12 Medium são as 4
variantes da mesma limitação de CSP já documentada em §17.4 (`unsafe-inline`/
`unsafe-eval`/wildcard, `next dev`). Os 11 Low: `Cross-Origin-Embedder-Policy`
ausente (não adicionado — pode quebrar carregamento de recursos cross-origin
sem CORP correspondente no lado servido; fora do escopo desta correção),
"Dangerous JS Functions" e "Timestamp Disclosure" — ambos dentro de chunks
minificados do runtime do Next.js/Turbopack (`_next/static/...`), não código
da aplicação. Os 30 Informational são comentários/hashes/cache-headers em
assets estáticos do build — nenhum segredo real (validado manualmente).
Nenhum falso positivo classificado como "corrigido" apenas para zerar a
contagem — cada um está listado com o motivo de ser aceitável.

### 17.4. Headers e HTTPS

Headers de segurança são aplicados no **nginx** (`infra/nginx/nginx.conf`,
nível `server` → herdado por todos os `location`):
`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
`Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`,
`Cross-Origin-Resource-Policy`, `Content-Security-Policy: frame-ancestors
'none'`, `server_tokens off`, e `proxy_hide_header X-Powered-By`.

**Não incluídos, de propósito:**

- **HSTS** (`Strict-Transport-Security`) — este nginx escuta só em `:80`.
  HSTS só faz sentido quando o **TLS termina no reverse proxy** — nesse
  ambiente, adicionar no bloco `listen 443 ssl`. É responsabilidade do
  reverse proxy / load balancer de produção, **não** do FastAPI.
- **CSP completa** (`script-src`/`style-src` com nonce) — o frontend roda em
  `next dev` (Turbopack/HMR usam `eval` + inline script). Uma CSP restritiva
  exige `next build` de produção com nonces via `next.config`. Fica só a
  diretiva anti-clickjacking, segura em dev.

**CORS** — `CORSMiddleware` com lista explícita (`ALLOWED_ORIGINS`), nunca
`*` com `allow_credentials=True`. Uma origem não listada não recebe
`Access-Control-Allow-Origin`.

**Docs do OpenAPI** — `/docs`, `/redoc` e `/openapi.json` só ficam expostos
com `DEBUG=true` (dev). Em produção retornam 404.

**Auth admin (RF-11 / RNF-62)** — o bypass "modo dev" das rotas admin agora
exige `DEBUG=true` **e** o `ADMIN_API_TOKEN` ainda no placeholder. Produção
(`DEBUG` off) sem um token real → rotas admin retornam **401** (fail-closed),
em vez de ficarem abertas.

### 17.5. CI

O job `security-audit` (`.github/workflows/ci.yml`) roda em todo push/PR:

- `pip-audit -r apps/backend/requirements.txt` — **falha** o build em
  qualquer High/Critical, **sem nenhum `--ignore-vuln`**. Até 2026-09-18
  `nltk` (via `evidently`, RF-27/RNF-55) era ignorado aqui — `evidently`
  foi removido de produção e o cálculo de PSI reimplementado com
  `numpy`/`pandas` (ver §4.15 "PSI sem evidently" e `PENDENCIAS.md`), então
  `nltk` não entra mais na árvore resolvida — nada para ignorar.
- `pip-audit -r apps/mcp-server/requirements.txt` — **falha** o build em
  qualquer High/Critical (sem `--ignore-vuln`, sem `continue-on-error`).
  `chromadb` foi removido (`CVE-2026-45829/45830/45831/45833`, sem correção
  em nenhuma versão) e substituído por `vector_store.py`; `transformers`
  subiu para 5.x (cascata `sentence-transformers`/`tokenizers`/`torch`).
  Ver §17.1.
- `pnpm audit --prod --audit-level high` — **falha** em High/Critical nas
  dependências de produção do frontend.

### 17.6. Secrets

- **`.env` NUNCA é commitado** (`.gitignore` linha 2). Só `.env.example`
  (placeholders) e `apps/frontend/.env.local.example` entram no Git.
- Secrets vêm de variável de ambiente / secret manager — **nunca**
  hard-coded no código, no `docker-compose.yml` (usa `${VAR:-default}`),
  no `.dvc/config`, nem em relatório.
- `.env.example` só contém placeholders (`change-me-in-production`,
  `minioadmin`, `seu_usuario_aqui`, …).
- Tokens reais nunca aparecem em logs (sanitizer, §17.2) nem em relatórios
  de auditoria (a varredura `git grep` reporta arquivo:linha, nunca o
  valor).
- **`.dockerignore`** em `apps/backend` e `apps/frontend` (RNF-62) — impede
  que `.venv`/`node_modules`/`.env`/`.env*.local`/`*.db` locais entrem no
  contexto de build enviado ao daemon Docker (achado ao auditar o build:
  o contexto do `api` chegava a ~1.3 GB por incluir o `.venv` local).
  Reduz superfície de vazamento de artefato/segredo local e acelera o build.

---

## 18. Autores & Licença

### Autores

| Nome | Papel |
|---|---|
| Lucas de Moraes Silveira | Autor |
| Raphael Nobuyuki Haga Okuyama | Autor |
| Ronaldo Simeone Antonio | Autor |
| Prof. Marco Antonio Montebello Junior | Orientador |

Trabalho de conclusão de curso apresentado ao **Centro Universitário Facens** (Sorocaba/SP, 2026) como exigência parcial para obtenção do diploma de graduação em **Engenharia da Computação**. Como citar: [`CITATION.cff`](CITATION.cff).

### Licença

Projeto desenvolvido **exclusivamente para fins acadêmicos** (TCC — Indústria 4.0). Os conjuntos de dados são públicos: MetroPT-3 (UCI Machine Learning Repository; Davari *et al.*, 2021), MetroPT e MetroPT2 (Zenodo; Veloso *et al.*, 2022), usados sob os termos de seus repositórios.
