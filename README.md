# 🚀 Ask MLOps - RAG System for MLOps Documentation

Sistema de perguntas e respostas (Q&A) usando RAG (Retrieval-Augmented Generation) para consultar documentação de ferramentas MLOps.

## 🎯 Objetivo

Criar um sistema inteligente que permite fazer perguntas sobre MLOps tools e receber respostas contextualizadas com sources.

## 📚 Knowledge Base

Base de conhecimento construída a partir de documentação oficial de:

### ML Platforms
- **MLflow**: Experiment tracking, model registry, deployment
- **Kubeflow**: ML on Kubernetes
- **BentoML**: Model serving

### Monitoring Tools
- **Evidently AI**: Data drift detection, model quality monitoring
- **Prometheus**: Metrics collection
- **Grafana**: Dashboards

### LLM Tools
- **LangChain**: LLM orchestration, chains, agents
- **LlamaIndex**: RAG framework

### MLOps Concepts
- CI/CD for Machine Learning
- Data Drift Detection
- Model Monitoring
- RAG Architecture
- Kubernetes Basics
- LLM Observability

## 🏗️ Estrutura do Projeto
```
ask-galaxies/
├── data/
│   └── knowledge_base/     # Documentação scraped + concepts
├── scripts/
│   └── build_knowledge_base.py  # Script de scraping
├── src/                    # Código do RAG (em construção)
├── tests/                  # Testes (em construção)
├── requirements.txt        # Dependências Python
└── README.md
```

## 🚀 Setup

### 1. Criar ambiente virtual
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Build knowledge base
```bash
python3 scripts/build_knowledge_base.py
```

## 📊 Status do Projeto

- [x] **Etapa 1**: Knowledge Base ✅
- [ ] **Etapa 2**: RAG Pipeline (indexing, retrieval, generation)
- [ ] **Etapa 3**: FastAPI endpoint
- [ ] **Etapa 4**: Monitoring + Drift Detection
- [ ] **Etapa 5**: CI/CD Pipeline
- [ ] **Etapa 6**: Docker + Prometheus + Grafana

## 🎓 Learning Goals

Este projeto foi criado para:
1. Aprender MLOps tools na prática
2. Implementar RAG architecture
3. Praticar monitoring e observability
4. Demonstrar end-to-end ML ownership

## 📝 Notas

- Documentação scraped respeitando robots.txt
- Uso educacional e de pesquisa
- Sources sempre citadas nos documentos

---

**Versão:** 1.0.0 - Etapa 1 Complete  
**Data:** Janeiro 2026