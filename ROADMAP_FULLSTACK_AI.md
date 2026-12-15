# 🗺️ Lộ trình Chuẩn hóa: Mobile Dev (+ NestJS / Spring Boot) → Fullstack AI & MLOps Engineer

> **Mục tiêu:** Chuyển dịch từ nền tảng **Mobile + Backend (NestJS / Spring Boot)** sang **Fullstack AI & MLOps Engineer** trong **90 ngày** (2–3h/ngày), kết hợp giữa **Classical MLOps** (từ project `90DaysOfMLOps`) và **Modern LLMOps / AI Agent Architecture**.

---

## 1. Phân tích Lợi thế & Khoảng trống Kỹ năng (Skill Mapping)

Bạn **không bắt đầu từ con số 0**. Kinh nghiệm Mobile + NestJS + Spring Boot giúp bạn đi nhanh hơn rất nhiều ở tầng ứng dụng và hạ tầng:

| Nền tảng hiện có | Ánh xạ sang Fullstack AI & MLOps | Khoảng trống cần bổ sung |
| :--- | :--- | :--- |
| **Mobile Dev** | Xây dựng Client UI/UX, xử lý **SSE / WebSocket Streaming**, quản lý state hội thoại offline/online. | Web Frontend cơ bản (**Next.js / React**) để demo Fullstack AI nhanh. |
| **NestJS (TypeScript)** | Tư duy DI, Guards, Interceptors → áp dụng thẳng vào **Agent Orchestrator**, **Input/Output Guardrails**, **MCP Servers** (TypeScript SDK) và **AI Gateway**. | Tư duy xử lý **Non-deterministic** (Retry, Schema Validation, Token Budgeter). |
| **Spring Boot (Java/Kotlin)** | Tư duy Microservices, **Message Queue (Redis/Kafka)**, **OpenTelemetry**, Docker → áp dụng vào **Async Ingestion Worker** & **Enterprise MLOps**. | Hệ sinh thái **Python ML** (`pandas`, `scikit-learn`, `FastAPI`, `PyTorch`). |
| **Chưa có (Core mới)** | — | **MLOps Lifecycle** (`MLflow`, `DVC`, `Airflow`, `EvidentlyAI`), **RAG** (`pgvector`, Hybrid Search), **Fine-tuning (`LoRA`)** & **Inference (`vLLM`)**. |

---

## 2. Kiến trúc Hệ thống Mục tiêu (Polyglot Fullstack AI + MLOps)

Thay vì viết mọi thứ bằng Python, kiến trúc thực tế trong doanh nghiệp tận dụng đúng thế mạnh từng ngôn ngữ:

```mermaid
flowchart TB
    subgraph Client["📱 1. CLIENT (Mobile / Web)"]
        App["Mobile App / Next.js\n(SSE Stream + Markdown Renderer)"]
    end

    subgraph CoreBE["🚀 2. CORE BACKEND & AGENT (NestJS / Spring Boot)"]
        GW["API Gateway & Auth\n(JWT, Rate Limit, SSE)"]
        Agent["Agent Orchestrator\n(ReAct Loop, Guardrails, MCP Client)"]
        Queue["Redis / Kafka\n(Async File Jobs, Semantic Cache)"]
        GW --> Agent
        GW --> Queue
    end

    subgraph Data["💾 3. DATA & KNOWLEDGE"]
        PG[("PostgreSQL + pgvector\n(Chats, Users, Embeddings)")]
        S3[("S3 / MinIO\n(PDFs, Model Artifacts)")]
    end

    subgraph PythonML["🐍 4. PYTHON ML & INFERENCE SERVICES"]
        FastAPI["FastAPI ML Service\n(sklearn / Classical ML - Day 1)"]
        Ingest["Ingestion Worker\n(OCR, Chunking, Embedding)"]
        vLLM["vLLM / LiteLLM Proxy\n(LLM Serving & Routing)"]
    end

    subgraph MLOps["⚙️ 5. OFFLINE MLOps & LLMOps PIPELINE"]
        Airflow["Airflow (Auto Retrain)"]
        DVC["DVC + MLflow\n(Data & Model Registry)"]
        LoRA["Fine-tuning (LoRA)\n& Eval Gate (Langfuse/Ragas)"]
        Obs["Monitoring\n(EvidentlyAI + Grafana)"]
    end

    App <==>|"HTTPS / SSE"| GW
    Agent <--> PG
    Agent <==>|"Unified LLM API"| vLLM
    Agent -->|"Predict API"| FastAPI
    Queue --> Ingest
    Ingest --> S3
    Ingest --> PG

    Airflow --> DVC --> FastAPI
    Agent -.->|"Traces"| Obs
    Obs -.->|"Golden Set"| LoRA
    LoRA ==>|"Deploy Weights"| vLLM

    classDef cNode fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef bNode fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef dNode fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef pNode fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b
    classDef mNode fill:#fce7f3,stroke:#db2777,color:#831843

    class App cNode
    class GW,Agent,Queue bNode
    class PG,S3 dNode
    class FastAPI,Ingest,vLLM pNode
    class Airflow,DVC,LoRA,Obs mNode
```

---

## 3. Lộ trình Chuẩn hóa 90 Ngày (Tích hợp `90DaysOfMLOps` + AI System)

### 🟢 PHASE 1: ML Foundations, Python Tooling & Microservice Serving (Ngày 1–30)
*Mục tiêu: Làm chủ quy trình tạo ra một model ML chuẩn chỉnh và expose nó thành microservice cho NestJS/Spring Boot gọi.*

* **Tuần 1 (Ngày 1–7) — ML Pipeline Chuẩn (Hoàn thiện `Day1`):**
  * Đọc hiểu kỹ `src/data_prep.py`, `src/train.py`, `src/evaluate.py` trong `Day1/`.
  * Làm bài tập Ngày 2: Thêm feature mới (`RoomsPerPerson = AveRooms / AveOccup`), hiểu nguyên tắc chống **Data Leakage** (chỉ `fit` scaler trên `train`).
  * Refactor code theo OOP (`DataPipeline`, `Trainer`).
* **Tuần 2 (Ngày 8–14) — Experiment Tracking (`MLflow`):**
  * Log params, metrics, artifacts (`best_model.pkl`, `scaler.pkl`) vào MLflow.
  * Sử dụng MLflow Model Registry (`Staging` → `Production`) và Hyperparameter Tuning (`GridSearchCV`).
* **Tuần 3 (Ngày 15–21) — Testing & Code Quality:**
  * Viết unit test bằng `pytest` (`tests/test_pipeline.py`) đạt >80% coverage.
  * Chuẩn hóa format với `ruff`, `black`, `pre-commit` hooks.
* **Tuần 4 (Ngày 22–30) — Serving (`FastAPI`) & Kết nối Backend:**
  * Nắm vững `src/serve.py` (Pydantic validation, `/health`, `/predict`).
  * **Nâng cấp cho Dev NestJS/Spring Boot:** Viết một service NestJS (hoặc Spring Boot `RestClient`/`WebClient`) gọi sang `FastAPI /predict` và trả kết quả về cho Mobile App/Swagger.
  * 🎯 **Checkpoint 1:** Pipeline End-to-End + FastAPI + NestJS/Spring Boot integration chạy ổn định.

---

### 🟡 PHASE 2: MLOps Core, Containerization & Automation (Ngày 31–60)
*Mục tiêu: Tự động hóa toàn bộ vòng đời dữ liệu, huấn luyện và triển khai bằng Docker, CI/CD, DVC và Airflow.*

* **Tuần 5 (Ngày 31–37) — Docker & Polyglot Stack:**
  * Viết `Dockerfile` tối ưu (multi-stage build) cho cả `FastAPI ML Service` và `NestJS/Spring Boot Backend`.
  * Dùng `docker-compose.yml` dựng full stack local: **Backend + FastAPI ML + MLflow + PostgreSQL (pgvector) + Redis**.
* **Tuần 6 (Ngày 38–44) — CI/CD với GitHub Actions:**
  * Pipeline tự động khi Push/PR: `ruff lint` → `pytest` → `Evaluation Gate` (chặn merge nếu model mới tệ hơn baseline) → `Build & Push Docker Image`.
* **Tuần 7 (Ngày 45–51) — Data Versioning (`DVC`) & Feature Store (`Feast`):**
  * Dùng **DVC** quản lý phiên bản dataset (như Git cho dữ liệu lớn, lưu file thực trên S3/MinIO).
  * Học khái niệm **Feature Store (Feast)** để đảm bảo feature lúc train (offline) và lúc predict (online) đồng nhất 100%.
* **Tuần 8 (Ngày 52–60) — Pipeline Orchestration (`Apache Airflow`):**
  * Viết DAG tự động hàng ngày/tuần: `Check New Data` → `Preprocess` → `Train & MLflow` → `Evaluate Gate` → `Notify / Trigger Reload`.
  * 🎯 **Checkpoint 2:** Hệ thống ML tự động retrain theo lịch bằng Airflow, dữ liệu có version qua DVC.

---

### 🔴 PHASE 3: Fullstack AI (LLM/Agent), Fine-tuning & Production (Ngày 61–90)
*Mục tiêu: Áp dụng toàn bộ kiến thức về 5 lớp Wrapper Model, Agent ReAct, RAG, Fine-tuning và Monitoring lên Cloud.*

* **Tuần 9 (Ngày 61–67) — Backend AI Wrapper & Hybrid RAG (NestJS / Spring Boot):**
  * Xây dựng **L5 + L3 + L2**:
    * Endpoint **SSE Streaming** đẩy từng token về Mobile/Web UI.
    * Tích hợp **LiteLLM Proxy** (Model Gateway) làm cổng gọi thống nhất cho Gemini/OpenAI/Local LLM, cấu hình TPM Rate Limit & Fallback.
    * Xây **Ingestion Worker** (dùng Redis Queue) đọc PDF → Chunking → Embedding → Lưu `pgvector`, truy vấn kết hợp Vector + Keyword (BM25).
* **Tuần 10 (Ngày 68–74) — Agent Runtime, Guardrails & MCP Tools:**
  * Xây dựng **L4 (Agent Loop)**: Cài đặt vòng lặp `while (tool_calls)` theo mô hình ReAct.
  * Tích hợp **MCP (Model Context Protocol)** để Agent gọi tools chuẩn hóa (Web Search, Query DB, Docker Code Sandbox).
  * Thêm **Input/Output Guardrails** (chặn Prompt Injection, mask PII, ép Structured JSON Output).
* **Tuần 11 (Ngày 75–81) — LLMOps: Evals, Fine-tuning (`LoRA`) & `vLLM`:**
  * Gắn **Langfuse** (Observability) để trace từng bước của Agent, đo token cost và latency.
  * Xây bộ **Golden Dataset** + **LLM-as-a-Judge** (hoặc `ragas`) để chấm điểm tự động.
  * Thực hành **Offline Fine-tuning (`LoRA / QLoRA`)** trên Google Colab/GPU thuê (ví dụ fine-tune Qwen/Llama 8B cho bài toán format JSON/SQL chuẩn), rồi serve qua **`vLLM`** với endpoint chuẩn OpenAI.
* **Tuần 12 (Ngày 82–90) — Cloud Deploy, Monitoring & Capstone:**
  * Deploy toàn bộ hệ thống lên Cloud (AWS EC2/ECS hoặc GCP Cloud Run + Nginx HTTPS).
  * Gắn **EvidentlyAI** phát hiện Data Drift / Model Degradation và cảnh báo qua **Grafana + Slack/Telegram**.
  * 🎯 **Final Capstone:** Hoàn thiện sản phẩm Fullstack AI (Mobile/Web Client + NestJS/Spring Boot Orchestrator + Python ML/vLLM + MLOps Pipeline), viết README chuẩn tiếng Anh và push lên GitHub.

---

## 4. Chọn Stack Backend AI cho Phase 3 (NestJS vs Spring Boot)

| Tiêu chí | Phương án A: NestJS (TypeScript) | Phương án B: Spring Boot (Java/Kotlin) |
| :--- | :--- | :--- |
| **Thư viện AI/Agent** | **Vercel AI SDK**, **LangGraph.js**, **MCP TypeScript SDK** (cộng đồng cực lớn, cập nhật nhanh nhất). | **Spring AI** (hỗ trợ ChatClient, RAG, Tool Calling, VectorStore `pgvector` chuẩn Enterprise). |
| **Streaming SSE** | `Sse` decorator (`@Sse('chat')`) + RxJS `Observable`. | `Flux<ServerSentEvent<String>>` (WebFlux) hoặc `SseEmitter`. |
| **Phù hợp nhất khi** | Bạn muốn làm sản phẩm AI/Agent nhanh, tích hợp nhiều MCP tools & Next.js. | Bạn nhắm tới doanh nghiệp lớn (Enterprise/Banking) dùng hệ sinh thái JVM & Kafka. |

---

## 5. Danh mục 4 Project Portfolio Chuẩn hóa

| # | Tên Project | Giai đoạn | Tech Stack cốt lõi | Điểm nhấn cho Nhà tuyển dụng |
| :--- | :--- | :--- | :--- | :--- |
| **01** | **House Price ML Microservice** | Phase 1 | Python, sklearn, MLflow, FastAPI, NestJS/Spring Boot | Biết bọc model ML thành REST API có Pydantic validation & gọi từ Backend chính. |
| **02** | **Churn Prediction + Auto Retrain** | Phase 2 | Docker Compose, GitHub Actions, DVC, Airflow | Làm chủ CI/CD cho ML, quản lý version dữ liệu và tự động hóa retrain. |
| **03** | **Fullstack AI Assistant (ChatGPT Mini)** | Phase 3 | Mobile/Next.js, NestJS (hoặc Spring AI), SSE, pgvector, MCP, LiteLLM | Làm chủ 5 lớp Wrap Model: Streaming, Hybrid RAG, ReAct Agent Loop & Sandbox. |
| **04** | **Self-Hosted Fine-tuned LLM & Monitor** | Phase 3 | LoRA/QLoRA, vLLM, Langfuse, EvidentlyAI, Grafana | Biết tối ưu chi phí bằng Fine-tuning model nhỏ, tự host GPU và giám sát Drift. |

---

## 6. Tài liệu & Công cụ Học tập Chuẩn

* **Nền tảng MLOps:** [Made With ML](https://madewithml.com) · [MLflow Docs](https://mlflow.org/docs/latest/index.html) · [DVC Docs](https://dvc.org/doc)
* **Backend AI (theo stack của bạn):**
  * TypeScript/NestJS: [Vercel AI SDK](https://sdk.vercel.ai/docs) · [LangGraph.js](https://langchain-ai.github.io/langgraphjs/) · [MCP TypeScript SDK](https://modelcontextprotocol.io)
  * Java/Kotlin: [Spring AI Docs](https://docs.spring.io/spring-ai/reference/)
* **LLMOps, Serving & Evals:** [vLLM Docs](https://docs.vllm.ai) · [LiteLLM](https://docs.litellm.ai) · [Langfuse](https://langfuse.com/docs) · [Ragas](https://docs.ragas.io)

---

## ✅ Checklist Bắt đầu Ngay Hôm nay (Từ `Day1` hiện tại)

1. [ ] Hoàn thành bài tập Ngày 2 trong [`Day1/README.md`](./Day1/README.md) (thêm feature `RoomsPerPerson` và so sánh RMSE trên `mlflow ui`).
2. [ ] Tạo một thư mục `gateway-be/` (dùng **NestJS** hoặc **Spring Boot**) gọi thử sang `http://localhost:8000/predict` của `Day1/src/serve.py` để làm quen mô hình **Polyglot Microservices**.
3. [ ] Đọc kỹ lại phần **Sổ tay học tập** trong `Day1/README.md` và duy trì thói quen **commit + cập nhật Learning Notes mỗi ngày**.
