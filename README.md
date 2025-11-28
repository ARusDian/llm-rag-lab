# **RAG Lab — Local Retrieval-Augmented Generation System**

**RAG Lab** is a fully local, enterprise-ready Retrieval-Augmented Generation platform designed to give organizations a secure, private, and high-accuracy knowledge assistant.
The system integrates **document ingestion**, **vector indexing**, **hybrid retrieval**, and **LLM reasoning** into one cohesive and reliable solution that runs entirely on-premise.

---

## 📌 Overview

RAG Lab enables teams to:

* Upload and manage internal documents securely
* Build a high-quality vector search index
* Perform hybrid retrieval (FAISS + BM25)
* Apply reranking for improved precision
* Ask grounded questions with verifiable, contextual answers
* Monitor performance, latency, and system health
* Use LLMs locally via **Ollama** with GPU or CPU execution

The platform is suitable for internal knowledge bases, enterprise search applications, compliance tools, and technical documentation assistants.

---

## 🖥 User Interface (Screenshots)

* ![Chat UI](docs/images/chat-ui.png)
* ![Document Upload](docs/images/ingest-ui.png)
* ![Inspector](docs/images/inspect.png)
* ![Performance Dashboard](docs/images/performance.png)
* ![health Dashboard](docs/images/health.png)
* ![Explorer](docs/images/explorer.png)
* ![Model Playground](docs/images/model-playground.png)

---

## 🔍 Core Features

### **Hybrid Retrieval Engine**

* Dense vector search using FAISS
* Keyword-based BM25 search
* Weighted fusion of dense + sparse retrieval
* Diversification using MMR
* Optional Cross-Encoder reranking (improved ranking quality)

### **Document Pipeline**

* Supports PDF, DOCX, TXT, Markdown, and images (OCR)
* Multiple chunking strategies:

  * Semantic / academic
  * Character-based
  * Code-aware
  * Table-aware
* Deduplication and metadata tracking
* GPU-accelerated embedding supported

### **Local LLM Integration**

* Runs fully offline using **Ollama**
* Configurable model, temperature, and token limits
* Streaming response support
* Model playground for raw prompts

### **Operational Panels**

* Retrieval inspector
* Chunk/index explorer
* System health dashboard
* Performance analytics (retrieval & LLM latency)
* Structured event logging (JSONL)

---

## ⚙ Installation (Local)

### Install Python dependencies

```bash
pip install -r requirements.txt
```

### Start Ollama

```bash
ollama serve
```

### Run the application

```bash
streamlit run src/app/app.py
```

---

## 🐳 Deployment with Docker

RAG Lab includes a multi-stage Dockerfile for clean and consistent deployment.

### Build (CPU)

```bash
docker build -t rag-lab .
```

### Build (GPU-enabled)

```bash
docker build \
  --build-arg REQUIREMENTS_FILE=requirements-gpu.txt \
  -t rag-lab-gpu .
```

---

## ▶ Run with Docker Compose

Standard deployment:

```
docker compose up -d
```

Enable GPU acceleration:

```
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

This allows Ollama and embedding models to utilize NVIDIA GPUs when available.

---

## 🔧 Environment Variables

Configure the system using `.env`:

| Variable          | Description               |
| ----------------- | ------------------------- |
| `OLLAMA_BASE_URL` | Ollama endpoint           |
| `OLLAMA_MODEL`    | Default LLM               |
| `DATA_DIR`        | Source document directory |
| `STORE_DIR`       | Vector index directory    |
| `LOG_DIR`         | Logs directory            |
| `TOP_K`           | Retrieval depth           |
| `USE_RERANKER`    | Enable semantic reranking |
| `USE_MMR`         | Enable diversification    |
| `EMBED_DEVICE`    | `cpu`, `cuda`, or `auto`  |

---

## 🏢 Use Cases

RAG Lab is designed for organizations that require:

* Secure internal knowledge retrieval
* Policy, compliance, and legal document search
* Engineering/documentation assistants
* Customer support knowledge backend
* Research and report summarization tools
* Fully offline, private LLM systems

---

## 🧩 Extensibility

RAG Lab is built with modular components:

* Add new chunkers
* Add custom reranking models
* Integrate alternative vector stores
* Extend document loaders
* Expand Streamlit UI tabs
* Connect with internal APIs or company knowledge systems
