#!/usr/bin/env python3
"""
Ask MLOps - Command Line Interface
Interactive Q&A system for MLOps documentation
"""

import sys
from src.rag_pipeline import AskMLOps


def main():
    """Main CLI entry point"""
    
    print()
    print("╔" + "═"*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  🚀 ASK MLOPS - RAG Q&A System".center(58) + "║")
    print("║" + "  MLOps Documentation Knowledge Base".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "═"*58 + "╝")
    print()
    
    try:
        # Initialize RAG system
        rag = AskMLOps()
        
        # Check for command line arguments
        if len(sys.argv) > 1:
            # Single question mode
            question = " ".join(sys.argv[1:])
            rag.ask(question, verbose=True)
        else:
            # Interactive mode
            rag.interactive_mode()
    
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print()
        print("💡 Solution: Create the vector store first:")
        print("   python3 src/vector_store.py")
        sys.exit(1)
    
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
