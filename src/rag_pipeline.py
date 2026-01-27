"""
RAG Pipeline - Retrieval-Augmented Q&A System
Retrieval-based version (no LLM needed for demo)
"""

from typing import List, Dict
from pathlib import Path
from src.vector_store import VectorStoreManager
from langchain.docstore.document import Document


class AskMLOps:
    """
    RAG system for MLOps documentation Q&A
    Uses retrieval to find relevant context and return sources
    """
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        top_k: int = 3
    ):
        """
        Initialize RAG pipeline
        
        Args:
            persist_directory: Vector store location
            top_k: Number of documents to retrieve
        """
        print("🚀 Initializing Ask MLOps RAG System...")
        
        self.top_k = top_k
        
        # Load vector store
        self.vs_manager = VectorStoreManager(persist_directory=persist_directory)
        
        if not self.vs_manager.vectorstore_exists():
            raise FileNotFoundError(
                f"Vector store not found at {persist_directory}. "
                "Run 'python3 src/vector_store.py' first to create it."
            )
        
        self.vs_manager.load_vectorstore()
        
        print("✅ RAG System ready!")
        print(f"📊 Using top-{top_k} retrieval")
        print()
    
    def ask(
        self,
        question: str,
        verbose: bool = True
    ) -> Dict:
        """
        Ask a question and get answer with sources
        
        Args:
            question: User question
            verbose: Print detailed info
            
        Returns:
            Dict with answer, sources, and metadata
        """
        if verbose:
            print(f"❓ Question: {question}")
            print()
        
        # Retrieve relevant documents
        results = self.vs_manager.similarity_search_with_score(
            question,
            k=self.top_k
        )
        
        # Process results
        sources = []
        contexts = []
        
        for i, (doc, score) in enumerate(results, 1):
            source_info = {
                "rank": i,
                "score": score,
                "source": doc.metadata.get("source", "unknown"),
                "category": doc.metadata.get("category", "unknown"),
                "content": doc.page_content,
                "preview": doc.page_content[:200] + "..."
            }
            sources.append(source_info)
            contexts.append(doc.page_content)
        
        # Create comprehensive answer from retrieved context
        answer = self._create_answer(question, contexts, sources)
        
        response = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "context": "\n\n---\n\n".join(contexts)
        }
        
        if verbose:
            self._print_response(response)
        
        return response
    
    def _create_answer(
        self,
        question: str,
        contexts: List[str],
        sources: List[Dict]
    ) -> str:
        """
        Create answer from retrieved contexts
        
        For now: returns a formatted version of top contexts
        TODO: Add LLM generation for natural language answers
        """
        # Extract key information from contexts
        answer_parts = []
        
        answer_parts.append(
            f"Based on the MLOps documentation, here's what I found:\n"
        )
        
        for i, (context, source) in enumerate(zip(contexts, sources), 1):
            # Get first meaningful paragraph
            paragraphs = [p.strip() for p in context.split('\n\n') if p.strip()]
            first_para = paragraphs[0] if paragraphs else context[:300]
            
            answer_parts.append(f"{i}. From {source['source']}:")
            answer_parts.append(f"   {first_para[:400]}...\n")
        
        return "\n".join(answer_parts)
    
    def _print_response(self, response: Dict):
        """Pretty print the response"""
        
        print("💡 ANSWER:")
        print("=" * 60)
        print(response["answer"])
        print()
        
        print("�� SOURCES:")
        print("=" * 60)
        for source in response["sources"]:
            print(f"{source['rank']}. {source['source']}")
            print(f"   Category: {source['category']}")
            print(f"   Relevance Score: {source['score']:.4f}")
            print(f"   Preview: {source['preview']}")
            print()
    
    def interactive_mode(self):
        """
        Interactive Q&A mode
        """
        print("="*60)
        print("🤖 ASK MLOPS - Interactive Mode")
        print("="*60)
        print("Ask questions about MLOps tools and concepts!")
        print("Type 'quit' or 'exit' to stop.")
        print("="*60)
        print()
        
        while True:
            try:
                question = input("❓ Your question: ").strip()
                
                if not question:
                    continue
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                print()
                self.ask(question, verbose=True)
                print("="*60)
                print()
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                print()


if __name__ == "__main__":
    # Example usage
    from src.document_loader import KnowledgeBaseLoader
    from src.text_splitter import MLOpsTextSplitter
    
    rag = AskMLOps()
    
    # Test questions
    test_questions = [
        "What is data drift?",
        "How do I monitor models in production?",
        "What is RAG architecture?",
        "Explain CI/CD for machine learning"
    ]
    
    print("🧪 TESTING WITH EXAMPLE QUESTIONS")
    print("="*60)
    print()
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}/{len(test_questions)}")
        print(f"{'='*60}\n")
        
        rag.ask(question, verbose=True)
        
        if i < len(test_questions):
            input("\nPress Enter to continue...")
    
    print("\n" + "="*60)
    print("🎉 All tests complete!")
    print("="*60)
    print("\nTo use interactive mode, run:")
    print("  python3 ask_mlops.py")
