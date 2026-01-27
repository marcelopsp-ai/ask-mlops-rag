"""
Vector Store Manager - FREE VERSION
Uses HuggingFace embeddings (no API key needed!)
"""

import os
from typing import List, Optional
from pathlib import Path
from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from src.embeddings import HuggingFaceEmbeddingsWrapper


class VectorStoreManager:
    """Manage ChromaDB vector store with FREE embeddings"""
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "mlops_knowledge_base"
    ):
        """
        Initialize vector store manager
        
        Args:
            persist_directory: Directory to persist ChromaDB
            collection_name: Name of the collection
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        print("🆓 Using FREE HuggingFace embeddings - no API key needed!")
        self.embeddings = HuggingFaceEmbeddingsWrapper()
        
        self.vectorstore: Optional[Chroma] = None
        
        # Create persist directory if needed
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
    
    def create_vectorstore(self, documents: List[Document]) -> Chroma:
        """
        Create vector store from documents
        
        Args:
            documents: List of Document objects (chunks)
            
        Returns:
            Chroma vectorstore
        """
        print(f"\n🗄️  Creating vector store with {len(documents)} chunks...")
        print(f"📁 Persist directory: {self.persist_directory}")
        print(f"💰 Cost: $0.00 (FREE!)")
        
        # Create vectorstore
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name
        )
        
        print(f"✅ Vector store created with {len(documents)} embeddings")
        print(f"💾 Persisted to: {self.persist_directory}")
        
        return self.vectorstore
    
    def load_vectorstore(self) -> Chroma:
        """
        Load existing vector store from disk
        
        Returns:
            Chroma vectorstore
        """
        print(f"\n📂 Loading vector store from: {self.persist_directory}")
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        
        # Get collection count
        collection = self.vectorstore._collection
        count = collection.count()
        
        print(f"✅ Loaded vector store with {count} embeddings")
        
        return self.vectorstore
    
    def vectorstore_exists(self) -> bool:
        """Check if vector store already exists"""
        db_path = Path(self.persist_directory)
        return db_path.exists() and any(db_path.iterdir())
    
    def similarity_search(
        self,
        query: str,
        k: int = 3
    ) -> List[Document]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of most similar documents
        """
        if not self.vectorstore:
            raise ValueError("Vector store not loaded. Call load_vectorstore() first.")
        
        results = self.vectorstore.similarity_search(query, k=k)
        
        return results
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 3
    ) -> List[tuple[Document, float]]:
        """
        Search with similarity scores
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        if not self.vectorstore:
            raise ValueError("Vector store not loaded. Call load_vectorstore() first.")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        return results


if __name__ == "__main__":
    from src.document_loader import KnowledgeBaseLoader
    from src.text_splitter import MLOpsTextSplitter
    
    print("="*60)
    print("🗄️  VECTOR STORE SETUP (FREE VERSION)")
    print("="*60)
    
    # Initialize manager
    vs_manager = VectorStoreManager()
    
    # Check if vectorstore already exists
    if vs_manager.vectorstore_exists():
        print("\n⚠️  Vector store already exists!")
        print("Options:")
        print("  1. Delete data/chroma_db/ to rebuild")
        print("  2. Use load_vectorstore() to load existing")
        
        # Load existing
        vs_manager.load_vectorstore()
        
    else:
        print("\n📚 Building vector store from scratch...")
        
        # Load documents
        loader = KnowledgeBaseLoader()
        docs = loader.load_documents()
        
        # Split into chunks
        splitter = MLOpsTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        
        # Create vectorstore
        print(f"\n⏳ Creating embeddings locally (no API calls)...")
        print(f"💡 This will take 2-3 minutes on first run...")
        vectorstore = vs_manager.create_vectorstore(chunks)
    
    # Test search
    print("\n" + "="*60)
    print("🔍 TESTING SIMILARITY SEARCH")
    print("="*60)
    
    test_query = "What is data drift?"
    print(f"\nQuery: '{test_query}'")
    
    results = vs_manager.similarity_search_with_score(test_query, k=3)
    
    print(f"\n📊 Top 3 Results:")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n{i}. Score: {score:.4f}")
        print(f"   Source: {doc.metadata['source']}")
        print(f"   Preview: {doc.page_content[:150]}...")
    
    print("\n✅ Vector store working!")
    print("💰 Total cost: $0.00 (FREE!)")
