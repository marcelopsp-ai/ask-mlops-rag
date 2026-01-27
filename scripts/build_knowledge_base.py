#!/usr/bin/env python3
"""
MLOps Knowledge Base Builder
Scrapes documentation from major MLOps tools
"""

import os
import time
import requests
from bs4 import BeautifulSoup
from pathlib import Path


class MLOpsKnowledgeBaseBuilder:
    """Automated documentation scraper for MLOps tools"""
    
    def __init__(self, output_dir="data/knowledge_base"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure session
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Educational Research Bot)'
        })
    
    def scrape_page(self, url, output_path):
        """Scrape a single documentation page"""
        try:
            print(f"  📄 Scraping: {url}")
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for tag in soup(['nav', 'header', 'footer', 'script', 
                           'style', 'aside', 'form']):
                tag.decompose()
            
            # Try to find main content container
            main_content = (
                soup.find('main') or 
                soup.find('article') or 
                soup.find('div', class_='content') or
                soup.find('div', class_='document') or
                soup.find('div', {'role': 'main'}) or
                soup.body
            )
            
            if main_content:
                # Extract text
                text = main_content.get_text(separator='\n', strip=True)
                
                # Clean up: remove excessive newlines
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                text = '\n'.join(lines)
                
                # Only save if we got substantial content
                if len(text) > 500:  # At least 500 characters
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(f"Source: {url}\n\n")
                        f.write(text)
                    
                    print(f"  ✅ Saved: {output_path.name} ({len(text)} chars)")
                    return True
                else:
                    print(f"  ⚠️  Skipped: Content too short ({len(text)} chars)")
                    return False
            else:
                print(f"  ❌ Failed: Could not find main content")
                return False
                
        except requests.exceptions.Timeout:
            print(f"  ❌ Timeout: {url}")
            return False
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return False
    
    def scrape_mlflow(self):
        """Scrape MLflow documentation"""
        print("\n📦 MLFLOW DOCUMENTATION")
        print("=" * 50)
        
        base_url = "https://mlflow.org/docs/latest"
        pages = {
            "tracking": f"{base_url}/tracking.html",
            "models": f"{base_url}/models.html",
            "model_registry": f"{base_url}/model-registry.html",
            "projects": f"{base_url}/projects.html",
            "cli": f"{base_url}/cli.html",
        }
        
        mlflow_dir = self.output_dir / "ml_platforms" / "mlflow"
        success_count = 0
        
        for name, url in pages.items():
            output = mlflow_dir / f"{name}.txt"
            if self.scrape_page(url, output):
                success_count += 1
            time.sleep(2)  # Be polite to servers
        
        print(f"\n✅ MLflow: {success_count}/{len(pages)} pages scraped")
        return success_count
    
    def scrape_evidently(self):
        """Scrape Evidently AI documentation"""
        print("\n📊 EVIDENTLY AI DOCUMENTATION")
        print("=" * 50)
        
        pages = {
            "quickstart": "https://docs.evidentlyai.com/get-started/quickstart",
            "data_drift": "https://docs.evidentlyai.com/user-guide/tests-and-reports/data-drift",
            "model_quality": "https://docs.evidentlyai.com/user-guide/tests-and-reports/model-quality",
            "data_quality": "https://docs.evidentlyai.com/user-guide/tests-and-reports/data-quality",
        }
        
        evidently_dir = self.output_dir / "monitoring" / "evidently"
        success_count = 0
        
        for name, url in pages.items():
            output = evidently_dir / f"{name}.txt"
            if self.scrape_page(url, output):
                success_count += 1
            time.sleep(2)
        
        print(f"\n✅ Evidently: {success_count}/{len(pages)} pages scraped")
        return success_count
    
    def scrape_langchain(self):
        """Scrape LangChain documentation"""
        print("\n🔗 LANGCHAIN DOCUMENTATION")
        print("=" * 50)
        
        base_url = "https://python.langchain.com/docs"
        pages = {
            "introduction": f"{base_url}/introduction",
            "rag_tutorial": f"{base_url}/tutorials/rag",
            "agents": f"{base_url}/tutorials/agents",
            "chat_models": f"{base_url}/tutorials/chatmodel",
        }
        
        langchain_dir = self.output_dir / "llm_tools" / "langchain"
        success_count = 0
        
        for name, url in pages.items():
            output = langchain_dir / f"{name}.txt"
            if self.scrape_page(url, output):
                success_count += 1
            time.sleep(2)
        
        print(f"\n✅ LangChain: {success_count}/{len(pages)} pages scraped")
        return success_count
    
    def create_concept_docs(self):
        """Create manual concept documentation"""
        print("\n📝 CREATING CONCEPT DOCUMENTS")
        print("=" * 50)
        
        concepts_dir = self.output_dir / "concepts"
        concepts_dir.mkdir(parents=True, exist_ok=True)
        
        concepts = {
            "ci_cd_for_ml.txt": """# CI/CD for Machine Learning

Source: Compiled from multiple sources

## Overview
CI/CD (Continuous Integration/Continuous Deployment) for ML differs from traditional software CI/CD.

### Key Differences
1. **Data Testing**: Must validate data quality, schema, and distributions
2. **Model Testing**: Validate model performance, not just code
3. **Deployment Strategies**: Gradual rollouts (canary, blue-green)
4. **Monitoring**: Track both system metrics AND model metrics

## Continuous Integration for ML
- Unit tests for data processing
- Integration tests for pipelines
- Model performance tests
- Data validation tests

## Continuous Deployment for ML
- Automated model packaging
- Version control for models AND data
- Gradual rollout strategies
- Rollback mechanisms

## Best Practices
1. Separate training and serving
2. Automate retraining triggers
3. Monitor for data drift
4. Implement feature stores
5. Track all artifacts

## Common Tools
- GitHub Actions / GitLab CI
- Jenkins
- CircleCI
- Cloud-specific: AWS CodePipeline, GCP Cloud Build, Azure DevOps
""",
            
            "data_drift_detection.txt": """# Data Drift Detection

Source: Compiled from multiple sources

## What is Data Drift?
Data drift occurs when statistical properties of input features change over time.

## Types of Drift

### Feature Drift (Covariate Shift)
- Distribution of input features changes
- P(X) changes, P(Y|X) stays constant
- Example: Customer demographics shift

### Concept Drift
- Relationship between features and target changes
- P(Y|X) changes
- Example: Buying patterns change

### Label Drift
- Distribution of target variable changes
- P(Y) changes
- Example: Fraud patterns evolve

## Detection Methods

### Statistical Tests
- **Kolmogorov-Smirnov Test**: Compare distributions
- **Population Stability Index (PSI)**: Measure shift
- **Chi-Square Test**: For categorical features
- **Jensen-Shannon Distance**: Distribution similarity

### Example Implementation
```python
from scipy.stats import ks_2samp

def detect_drift(baseline, current, threshold=0.05):
    statistic, p_value = ks_2samp(baseline, current)
    return p_value < threshold
```

## Mitigation Strategies
1. Regular retraining
2. Online learning
3. Ensemble models
4. Robust feature engineering
5. Monitoring and alerting
""",
            
            "model_monitoring.txt": """# Model Monitoring in Production

Source: Compiled from multiple sources

## Four Layers of Monitoring

### 1. Infrastructure Layer
- CPU/GPU utilization
- Memory usage
- Disk I/O
- Network latency

### 2. Model Performance Layer
- Prediction latency
- Throughput (requests/second)
- Error rates
- Timeout rates

### 3. Data Quality Layer
- Missing values
- Out-of-range values
- Schema violations
- Feature drift

### 4. Business Metrics Layer
- Model accuracy (when labels available)
- Business KPIs
- User feedback
- A/B test results

## Key Metrics

### Performance
- p50, p95, p99 latency
- Request rate
- Error rate
- Success rate

### Model Quality
- Accuracy/Precision/Recall
- Prediction distribution
- Confidence scores
- Feature importance drift

### Cost
- API costs
- Compute costs
- Storage costs

## Tools
- Prometheus + Grafana
- ELK Stack
- Datadog
- New Relic
- Cloud monitoring services
""",
            
            "rag_architecture.txt": """# RAG (Retrieval-Augmented Generation)

Source: Compiled from multiple sources

## What is RAG?
RAG enhances LLM responses by retrieving relevant context from external knowledge bases.

## Three-Phase Architecture

### 1. Indexing Phase
Documents → Chunking → Embedding → Vector Database

**Chunking Strategies:**
- Fixed-size chunks (512 tokens)
- Sentence-based splitting
- Semantic chunking
- Overlapping chunks

**Embedding Models:**
- OpenAI embeddings
- HuggingFace sentence-transformers
- Custom fine-tuned embeddings

### 2. Retrieval Phase
Query → Embedding → Similarity Search → Top-K Documents

**Methods:**
- Semantic search (cosine similarity)
- Hybrid search (semantic + keyword)
- Reranking

### 3. Generation Phase
Query + Retrieved Context → LLM → Response

**Prompt Template:**
```
Context: {retrieved_documents}
Question: {user_question}

Answer based only on provided context.
```

## Vector Databases
- Pinecone (managed)
- Weaviate (open source)
- ChromaDB (lightweight)
- FAISS (Facebook AI)
- Milvus (scalable)

## Production Considerations
1. Latency: Retrieval adds overhead
2. Relevance: Top-K might miss answer
3. Cost: Embedding + LLM calls
4. Updates: Refresh vector DB
5. Monitoring: Track retrieval quality
""",
            
            "kubernetes_basics.txt": """# Kubernetes for ML Workloads

Source: Compiled from multiple sources

## Core Concepts

### Pods
- Smallest deployable unit
- Can contain one or more containers
- Share network and storage

### Deployments
- Declarative updates for Pods
- Rollout and rollback capabilities
- Scaling (manual or auto)

### Services
- Expose Pods to network
- Load balancing
- Service discovery

### ConfigMaps & Secrets
- ConfigMaps: Non-sensitive configuration
- Secrets: Sensitive data (passwords, API keys)

## Kubeflow for ML
- Pipeline orchestration
- Notebook servers
- Model training at scale
- Model serving with KFServing

## When to Use Kubernetes
✅ Multi-model serving
✅ Distributed training
✅ Complex ML pipelines
✅ Need for autoscaling
❌ Simple single-model API
""",
            
            "llm_observability.txt": """# LLM Observability

Source: Compiled from multiple sources

## What to Monitor in LLMs

### Performance Metrics
- Latency (time to first token, total time)
- Throughput (requests/second)
- Token usage (input + output)

### Cost Metrics
- $ per request
- $ per 1K tokens
- Daily/monthly spend

### Quality Metrics
- Response length
- Confidence scores
- User feedback
- Hallucination detection

## Prompt Tracking
- Debug issues
- Optimize for cost/quality
- A/B test variations
- Audit for safety

## Tools

### LangSmith (LangChain)
- Trace every LLM call
- View prompts and responses
- Latency breakdown
- Cost tracking

### Weights & Biases
- Experiment tracking
- Prompt versioning
- Performance dashboards

### Arize AI
- LLM monitoring
- Drift detection
- Embedding visualization

## Production Checklist
□ Log all prompts and responses
□ Track token usage
□ Monitor latency (p50, p95, p99)
□ Set cost alerts
□ Implement caching
□ Track user feedback
□ Version control prompts
""",
        }
        
        for filename, content in concepts.items():
            filepath = concepts_dir / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content.strip())
            print(f"  ✅ Created: {filename}")
        
        print(f"\n✅ Concepts: {len(concepts)} documents created")
        return len(concepts)
    
    def run_all(self):
        """Run all scrapers and create all documents"""
        print("\n" + "=" * 60)
        print("🚀 BUILDING MLOPS KNOWLEDGE BASE")
        print("=" * 60)
        
        total_scraped = 0
        total_created = 0
        
        # Scrape documentation
        total_scraped += self.scrape_mlflow()
        total_scraped += self.scrape_evidently()
        total_scraped += self.scrape_langchain()
        
        # Create concept docs
        total_created = self.create_concept_docs()
        
        # Summary
        print("\n" + "=" * 60)
        print("✅ KNOWLEDGE BASE BUILD COMPLETE!")
        print("=" * 60)
        print(f"📊 Scraped: {total_scraped} documentation pages")
        print(f"📝 Created: {total_created} concept documents")
        print(f"📚 Total: {total_scraped + total_created} documents")
        print(f"📁 Location: {self.output_dir}")
        print("=" * 60)
        
        # Count actual files created
        total_files = sum(1 for _ in self.output_dir.rglob('*.txt'))
        print(f"\n🎉 Successfully created {total_files} knowledge base files!")
        
        return total_files


if __name__ == "__main__":
    builder = MLOpsKnowledgeBaseBuilder()
    builder.run_all()