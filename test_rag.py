#!/usr/bin/env python3
"""
Quick test of RAG system with predefined questions
"""

from src.rag_pipeline import AskMLOps


def test_rag():
    """Test RAG with various questions"""
    
    print("🧪 TESTING ASK MLOPS RAG SYSTEM")
    print("="*60)
    print()
    
    # Initialize
    rag = AskMLOps(top_k=3)
    
    # Test questions covering different topics
    questions = [
        "What is data drift and how do I detect it?",
        "How do I monitor models in production?",
        "Explain RAG architecture",
        "What is CI/CD for machine learning?",
        "How do I use Kubernetes for ML workloads?",
        "What metrics should I track for LLMs?"
    ]
    
    print(f"Running {len(questions)} test questions...")
    print()
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}/{len(questions)}")
        print(f"{'='*60}\n")
        
        response = rag.ask(question, verbose=True)
        
        # Verify response structure
        assert "answer" in response
        assert "sources" in response
        assert len(response["sources"]) > 0
        
        print(f"\n✅ Test {i} passed!")
        
        if i < len(questions):
            print("\n" + "-"*60)
    
    print("\n" + "="*60)
    print("🎉 ALL TESTS PASSED!")
    print("="*60)
    print()
    print("📊 Summary:")
    print(f"   - Questions tested: {len(questions)}")
    print(f"   - Top-K retrieval: {rag.top_k}")
    print(f"   - All retrievals successful: ✅")
    print()
    print("💡 To try your own questions:")
    print("   python3 ask_mlops.py")
    print("   or")
    print("   python3 ask_mlops.py 'your question here'")


if __name__ == "__main__":
    test_rag()
