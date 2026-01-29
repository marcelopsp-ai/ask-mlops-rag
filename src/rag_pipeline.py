"""
RAG Pipeline - Retrieval-Augmented Q&A System
NOW WITH LLM GENERATION! 🤖
"""

from typing import List, Dict, Optional
from pathlib import Path
from langchain.docstore.document import Document

# Import from src when used as module
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vector_store import VectorStoreManager
from src.llm_service import LLMService


class AskMLOps:
    """RAG system for MLOps documentation Q&A"""
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        top_k: int = 3,
        use_llm: bool = True,
        llm_model: str = "llama3.2:3b"
    ):
        print("🚀 Initializing Ask MLOps RAG System...")
        
        self.top_k = top_k
        self.use_llm = use_llm
        
        # Load vector store
        self.vs_manager = VectorStoreManager(persist_directory=persist_directory)
        
        if not self.vs_manager.vectorstore_exists():
            raise FileNotFoundError(
                f"Vector store not found at {persist_directory}. "
                "Run 'python3 src/vector_store.py' first to create it."
            )
        
        self.vs_manager.load_vectorstore()
        
        # Initialize LLM if requested
        self.llm = None
        if use_llm:
            try:
                self.llm = LLMService(model=llm_model)
                print(f"🤖 LLM enabled: {llm_model}")
            except Exception as e:
                print(f"⚠️  LLM initialization failed: {e}")
                print("📝 Falling back to retrieval-only mode")
                self.use_llm = False
        
        print("✅ RAG System ready!")
        print(f"📊 Using top-{top_k} retrieval")
        if self.use_llm:
            print(f"🤖 LLM: Enabled ({llm_model})")
        else:
            print(f"📝 LLM: Disabled (retrieval-only)")
        print()
    
    def ask(self, question: str, verbose: bool = True) -> Dict:
        if verbose:
            print(f"❓ Question: {question}")
            print()
        
        # Retrieve
        results = self.vs_manager.similarity_search_with_score(question, k=self.top_k)
        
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
        
        # Generate answer
        if self.use_llm and self.llm:
            if verbose:
                print("🤖 Generating answer with LLM...")
            context_text = "\n\n---\n\n".join(contexts)
            answer = self.llm.generate(question, context=context_text)
            generation_method = "LLM"
        else:
            answer = self._create_retrieval_answer(question, contexts, sources)
            generation_method = "Retrieval"
        
        response = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "context": "\n\n---\n\n".join(contexts),
            "generation_method": generation_method
        }
        
        if verbose:
            self._print_response(response)
        
        return response
    
    def _create_retrieval_answer(self, question: str, contexts: List[str], sources: List[Dict]) -> str:
        answer_parts = [f"Based on the MLOps documentation, here's what I found:\n"]
        
        for i, (context, source) in enumerate(zip(contexts, sources), 1):
            paragraphs = [p.strip() for p in context.split('\n\n') if p.strip()]
            first_para = paragraphs[0] if paragraphs else context[:300]
            answer_parts.append(f"{i}. From {source['source']}:")
            answer_parts.append(f"   {first_para[:400]}...\n")
        
        return "\n".join(answer_parts)
    
    def _print_response(self, response: Dict):
        generation_icon = "🤖" if response['generation_method'] == "LLM" else "📝"
        
        print(f"{generation_icon} ANSWER ({response['generation_method']}):")
        print("=" * 60)
        print(response["answer"])
        print()
        
        print("📚 SOURCES:")
        print("=" * 60)
        for source in response["sources"]:
            print(f"{source['rank']}. {source['source']}")
            print(f"   Category: {source['category']}")
            print(f"   Relevance Score: {source['score']:.4f}")
            print()
    
    def interactive_mode(self):
        llm_status = "🤖 LLM Enabled" if self.use_llm else "📝 Retrieval-Only"
        
        print("="*60)
        print("🤖 ASK MLOPS - Interactive Mode")
        print(f"Status: {llm_status}")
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
    print("🧪 TESTING RAG WITH LLM")
    print("="*60)
    print()
    
    rag = AskMLOps(use_llm=True)
    
    test_questions = [
        "What is data drift?",
        "How do I monitor models in production?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}/{len(test_questions)}")
        print(f"{'='*60}\n")
        
        rag.ask(question, verbose=True)
        
        if i < len(test_questions):
            input("\nPress Enter to continue...")
    
    print("\n" + "="*60)
    print("🎉 Tests complete!")
    print("="*60)
    print("\n💡 To use interactive mode:")
    print("   python3 ask_mlops.py")
