# 🚀 Ask MLOps - RAG System with Local LLM

Sistema de perguntas e respostas (Q&A) usando RAG (Retrieval-Augmented Generation) para consultar documentação de ferramentas MLOps. **100% gratuito com LLM local!**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-orange)](https://ollama.com/)
[![Cost](https://img.shields.io/badge/cost-$0%20FREE-brightgreen)]()
[![Status](https://img.shields.io/badge/status-functional-success)]()

## 🎯 Objetivo

Criar um sistema inteligente que permite fazer perguntas sobre MLOps tools e receber respostas em **linguagem natural** com fontes.

**História do Projeto:**
> "While preparing for an MLOps role, I wanted to deeply understand MLOps tools. Instead of just reading documentation passively, I built a RAG system to help me learn faster. Now I can ask 'how do I detect data drift in Evidently?' and get instant, natural language answers with sources. This project taught me BOTH RAG implementation AND the MLOps ecosystem - all for $0."

## ✨ Features

- 🆓 **100% Free** - HuggingFace embeddings + Ollama LLM (no API costs)
- 🤖 **Natural Language** - LLM generates human-like answers
- 🔍 **Semantic Search** - Vector similarity with 384-dim embeddings
- 📚 **Source Attribution** - Every answer cites source documents
- 💻 **CLI Interface** - Interactive and single-query modes
- 🏗️ **Production-Ready** - Organized code, persistence, error handling

## 📚 Knowledge Base

Base de conhecimento construída a partir de:

### 🔧 ML Platforms
- **MLflow**: Experiment tracking, model registry, CLI

### 📊 Monitoring Tools
- **Evidently AI**: Data drift detection, model quality, data quality

### 🤖 LLM Tools
- **LangChain**: Introduction, RAG tutorial, Agents, Chat models

### 📖 MLOps Concepts
- **CI/CD for Machine Learning**: Testing, deployment strategies
- **Data Drift Detection**: Types of drift, detection methods, mitigation
- **Model Monitoring**: 4 layers, key metrics, tools
- **RAG Architecture**: Indexing, retrieval, generation phases
- **Kubernetes Basics**: Pods, deployments, services, Kubeflow
- **LLM Observability**: Performance, cost, quality metrics

## 📊 Statistics

- **Total Documents**: 15 files
- **Total Chunks**: 241 chunks
- **Embedding Model**: all-MiniLM-L6-v2 (384 dims)
- **LLM Model**: Llama 3.2 3B (local)
- **Vector Store Size**: ~5MB
- **Total Cost**: $0.00 (100% FREE!)

## 🏗️ Architecture
```
User Question
    ↓
[Embeddings] → 384-dim vector (HuggingFace)
    ↓
[Vector Search] → Top-3 relevant chunks (ChromaDB)
    ↓
[LLM Generation] → Natural language answer (Ollama)
    ↓
Response + Sources
```

## 🏗️ Project Structure
```
ask-mlops/
├── ask_mlops.py              # CLI interface ⭐
├── test_rag.py               # Quick testing script
├── data/
│   ├── knowledge_base/       # Source documents (15 files)
│   └── chroma_db/           # Vector store (241 embeddings)
├── src/
│   ├── document_loader.py   # Load documents
│   ├── text_splitter.py     # Chunk documents
│   ├── embeddings.py        # FREE HuggingFace embeddings
│   ├── vector_store.py      # ChromaDB management
│   ├── llm_service.py       # Ollama LLM integration ✨
│   └── rag_pipeline.py      # Complete RAG system ✨
├── scripts/
│   └── build_knowledge_base.py  # Web scraping
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- Ubuntu 24.04 (or similar Linux/macOS)
- ~4GB RAM (for LLM)
- ~4GB disk space (models + vector store)

### Installation
```bash
# 1. Clone repository
git clone <repo-url>
cd ask-mlops

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install Ollama (LLM)
curl -fsSL https://ollama.com/install.sh | sh

# 5. Download LLM model (~2GB, takes 5-10 min)
ollama pull llama3.2:3b

# 6. Build knowledge base (if needed)
python3 scripts/build_knowledge_base.py

# 7. Create vector store (first time only - takes ~2 min)
python3 src/vector_store.py
```

### Usage

#### Single Question Mode (Recommended)
```bash
python3 ask_mlops.py "What is data drift?"
```

**Example output:**
```
🤖 ANSWER (LLM):
Data drift occurs when the statistical properties of input 
features change over time, causing model performance degradation.

There are three main types:
- Feature Drift: Distribution of features changes
- Concept Drift: Relationship between features and target changes
- Label Drift: Target variable distribution changes

You can detect it using Kolmogorov-Smirnov tests, PSI, or 
Chi-Square tests.

📚 SOURCES:
1. concepts/data_drift_detection.txt
   Relevance Score: 0.9253
```

#### Interactive Mode
```bash
python3 ask_mlops.py
```

Then ask questions:
```
❓ Your question: What is data drift?
❓ Your question: How do I monitor models in production?
❓ Your question: Explain RAG architecture
❓ Your question: quit
```

#### Quick Test (2 predefined questions)
```bash
python3 src/rag_pipeline.py
```

## 💡 Example Queries
```bash
# MLOps Concepts
python3 ask_mlops.py "What is data drift and how do I detect it?"
python3 ask_mlops.py "How do I monitor models in production?"
python3 ask_mlops.py "Explain CI/CD for machine learning"

# Tools
python3 ask_mlops.py "How do I use MLflow for experiment tracking?"
python3 ask_mlops.py "What is Evidently AI used for?"
python3 ask_mlops.py "How does LangChain implement RAG?"

# Architecture
python3 ask_mlops.py "What is RAG architecture?"
python3 ask_mlops.py "Explain Kubernetes basics for ML"
python3 ask_mlops.py "What metrics should I track for LLMs?"
```

## 📋 Roadmap

- [x] **Etapa 1**: Knowledge Base ✅
  - [x] Web scraping de documentação
  - [x] Criação de documentos conceituais
  - [x] 15 documentos, 272KB

- [x] **Etapa 2**: RAG Pipeline ✅
  - [x] Document chunking (241 chunks)
  - [x] FREE embeddings (HuggingFace)
  - [x] Vector database (ChromaDB)
  - [x] Retrieval system

- [x] **Etapa 3**: LLM Integration ✅
  - [x] Ollama local LLM
  - [x] Natural language generation
  - [x] Context-aware responses
  - [x] CLI interface

- [ ] **Etapa 4**: API Service
  - [ ] FastAPI endpoints
  - [ ] Docker containerization
  - [ ] API documentation
  - [ ] Health checks

- [ ] **Etapa 5**: Monitoring & Observability
  - [ ] Prometheus metrics
  - [ ] Response quality tracking
  - [ ] Grafana dashboards

- [ ] **Etapa 6**: CI/CD & Testing
  - [ ] Unit tests
  - [ ] Integration tests
  - [ ] GitHub Actions pipeline

## 🛠️ Tech Stack

### Current (Etapa 1-3) ✅
- **Python 3.12**
- **LangChain** - RAG framework
- **Sentence Transformers** - FREE embeddings (all-MiniLM-L6-v2)
- **ChromaDB** - Vector database
- **Ollama** - Local LLM (Llama 3.2 3B)
- **BeautifulSoup4** - Web scraping

### Future (Etapa 4+)
- **FastAPI** - API framework
- **Prometheus + Grafana** - Monitoring
- **Docker** - Containerization
- **GitHub Actions** - CI/CD

## 🎓 Learning Goals

Este projeto demonstra:

1. **RAG Implementation**: Complete retrieval-augmented generation pipeline
2. **Vector Search**: Semantic similarity with embeddings
3. **LLM Integration**: Local LLM deployment and prompt engineering
4. **MLOps Knowledge**: Deep understanding of MLOps tools and concepts
5. **Production Mindset**: Organized code, persistence, error handling
6. **Cost Optimization**: $0 solution using free tools

## 📝 Development Log

### 2025-01-27: Etapa 1-3 Complete ✅

**Etapa 1 - Knowledge Base:**
- Created project structure
- Built web scraping pipeline
- Successfully scraped 9 documentation pages
- Created 6 MLOps concept documents
- Total: 15 documents, 272KB

**Etapa 2 - RAG Pipeline:**
- Implemented document loader and text splitter
- Created 241 chunks from documents
- Integrated FREE HuggingFace embeddings (all-MiniLM-L6-v2)
- Built ChromaDB vector store
- Implemented retrieval-based Q&A system
- Created CLI interface (interactive + single query)

**Etapa 3 - LLM Integration:**
- Installed Ollama (local LLM runtime)
- Downloaded Llama 3.2 3B model (~2GB)
- Built LLM service with prompt engineering
- Integrated LLM into RAG pipeline
- Natural language answer generation
- Context-aware responses with source attribution
- Total cost: Still $0.00!

**What worked well:**
- Ollama: Excellent quality, completely free
- Llama 3.2 3B: Fast inference (~5-10s), good quality
- RAG prompt engineering: Consistent, accurate answers
- Cost: $0 for everything (embeddings + LLM + vector DB)

**Performance:**
- Embeddings: ~10-20ms per query
- Vector search: ~50-100ms
- LLM generation: ~5-10s (local, no network)
- Total latency: ~5-15s (acceptable for demo)

## 🤝 Contributing

This is a personal learning project for interview preparation.

## 📄 License

Educational use only. Documentation sources are property of their respective owners.

## 🙏 Acknowledgments

Documentation sources:
- [MLflow](https://mlflow.org/)
- [Evidently AI](https://evidentlyai.com/)
- [LangChain](https://python.langchain.com/)

Models used:
- **all-MiniLM-L6-v2** (sentence-transformers) - Embeddings
- **Llama 3.2 3B** (Meta via Ollama) - Text generation

Technologies:
- [HuggingFace](https://huggingface.co/) - Model hosting
- [Ollama](https://ollama.com/) - Local LLM runtime
- [ChromaDB](https://www.trychroma.com/) - Vector database

---

**Version**: 3.0.0 - Etapa 3 Complete  
**Date**: January 29, 2026  
**Author**: Marcelo  
**Status**: ✅ Functional RAG System with LLM

**Try it:**
```bash
python3 ask_mlops.py "What is data drift?"
```
