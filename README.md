# 🚀 Ask MLOps - RAG System for MLOps Documentation

Sistema de perguntas e respostas (Q&A) usando RAG (Retrieval-Augmented Generation) para consultar documentação de ferramentas MLOps.

![Status](https://img.shields.io/badge/status-functional-success)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Cost](https://img.shields.io/badge/cost-$0%20FREE-brightgreen)

## 🎯 Objetivo

Criar um sistema inteligente que permite fazer perguntas sobre MLOps tools e receber respostas contextualizadas com fontes.

**História do Projeto:**
> "While preparing for an MLOps role, I wanted to deeply understand MLOps tools. Instead of just reading documentation passively, I built a RAG system to help me learn faster. Now I can ask 'how do I detect data drift in Evidently?' and get instant answers with sources. This project taught me BOTH RAG implementation AND the MLOps ecosystem."

## ✨ Features

- 🆓 **100% Free** - Uses HuggingFace embeddings (no API costs)
- �� **Semantic Search** - Vector similarity search with 384-dimensional embeddings
- 📚 **Source Attribution** - Every answer includes source documents
- 💻 **CLI Interface** - Interactive and single-query modes
- 🏗️ **Production-Ready** - Organized codebase, vector store persistence

## 📚 Knowledge Base

Base de conhecimento construída a partir de:

### 🔧 ML Platforms
- **MLflow**: Experiment tracking, model registry, CLI
- **Kubeflow**: ML on Kubernetes (planned)
- **BentoML**: Model serving (planned)

### 📊 Monitoring Tools
- **Evidently AI**: Data drift detection, model quality, data quality
- **Prometheus**: Metrics collection (planned)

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
- **Embedding Dimension**: 384 (all-MiniLM-L6-v2)
- **Vector Store Size**: ~5MB
- **Total Cost**: $0.00 (FREE!)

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
│   └── rag_pipeline.py      # RAG Q&A system
├── scripts/
│   └── build_knowledge_base.py  # Web scraping
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- Ubuntu 24.04 (or similar Linux/macOS)
- ~2GB disk space (for models and vector store)

### Installation
```bash
# 1. Clone repository
git clone <repo-url>
cd ask-mlops

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Build knowledge base (if needed)
python3 scripts/build_knowledge_base.py

# 5. Create vector store (first time only - takes ~2 min)
python3 src/vector_store.py
```

### Usage

#### Interactive Mode (Recommended)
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

#### Single Question Mode
```bash
python3 ask_mlops.py "What is data drift?"
```

#### Quick Test (6 predefined questions)
```bash
python3 test_rag.py
```

## 💡 Example Queries
```bash
# MLOps Concepts
"What is data drift and how do I detect it?"
"How do I monitor models in production?"
"Explain CI/CD for machine learning"

# Tools
"How do I use MLflow for experiment tracking?"
"What is Evidently AI used for?"
"How does LangChain implement RAG?"

# Architecture
"What is RAG architecture?"
"Explain Kubernetes basics for ML"
"What metrics should I track for LLMs?"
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
  - [x] CLI interface

- [ ] **Etapa 3**: LLM Integration
  - [ ] Ollama local LLM
  - [ ] Natural language generation
  - [ ] Prompt engineering

- [ ] **Etapa 4**: API Service
  - [ ] FastAPI endpoints
  - [ ] Docker containerization
  - [ ] API documentation

- [ ] **Etapa 5**: Monitoring & Observability
  - [ ] Prometheus metrics
  - [ ] Data drift detection
  - [ ] Grafana dashboards

- [ ] **Etapa 6**: CI/CD & Testing
  - [ ] Unit tests
  - [ ] Integration tests
  - [ ] GitHub Actions pipeline

## 🛠️ Tech Stack

### Current (Etapa 1-2)
- **Python 3.12**
- **LangChain** - RAG framework
- **Sentence Transformers** - FREE embeddings
- **ChromaDB** - Vector database
- **BeautifulSoup4** - Web scraping

### Future (Etapa 3+)
- **Ollama** - Local LLM
- **FastAPI** - API framework
- **Prometheus + Grafana** - Monitoring
- **Docker** - Containerization
- **GitHub Actions** - CI/CD

## 🎓 Learning Goals

Este projeto demonstra:

1. **RAG Implementation**: Complete retrieval-augmented generation pipeline
2. **Vector Search**: Semantic similarity with embeddings
3. **MLOps Knowledge**: Deep understanding of MLOps tools and concepts
4. **Production Mindset**: Organized code, persistence, error handling
5. **Cost Optimization**: $0 solution using free tools

## 📝 Development Log

### 2025-01-27: Etapa 1 + 2 Complete ✅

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
- Total cost: $0.00 (completely free!)

**What worked well:**
- HuggingFace embeddings: Excellent quality, zero cost
- ChromaDB: Fast, reliable, good persistence
- Retrieval accuracy: Top-3 results highly relevant
- Document coverage: 15 docs sufficient for MVP

**Lessons learned:**
- Free embeddings are production-viable for many use cases
- 241 chunks provide good granularity for retrieval
- Retrieval-based RAG already provides value without LLM
- Vector store persistence enables instant subsequent loads

## 🤝 Contributing

This is a personal learning project for interview preparation.

## 📄 License

Educational use only. Documentation sources are property of their respective owners.

## 🙏 Acknowledgments

Documentation sources:
- [MLflow](https://mlflow.org/)
- [Evidently AI](https://evidentlyai.com/)
- [LangChain](https://python.langchain.com/)
- [HuggingFace](https://huggingface.co/)

Models used:
- **all-MiniLM-L6-v2** (sentence-transformers)

---

**Version**: 2.0.0 - Etapa 2 Complete  
**Date**: January 27, 2026  
**Author**: Marcelo  
**Status**: ✅ Functional RAG System

**Try it:**
```bash
python3 ask_mlops.py "What is data drift?"
```
