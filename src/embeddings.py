"""
Embeddings Manager - FREE VERSION
Uses HuggingFace Sentence Transformers (no API key needed!)
"""

from typing import List
from sentence_transformers import SentenceTransformer


class EmbeddingsManager:
    """Manage document embeddings using HuggingFace (FREE!)"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embeddings manager with local model
        
        Args:
            model_name: HuggingFace model name
                - all-MiniLM-L6-v2: Fast, lightweight (384 dims) ⭐ RECOMENDADO
                - all-mpnet-base-v2: Better quality (768 dims), slower
                - paraphrase-multilingual-MiniLM-L12-v2: Multilingual
        """
        print(f"📥 Loading model: {model_name}")
        print("⏳ First time? This will download ~90MB...")
        
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        print(f"🔢 Creating embeddings for {len(texts)} texts...")
        
        # Create embeddings (batch processing)
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32
        )
        
        # Convert to list of lists
        embeddings_list = [emb.tolist() for emb in embeddings]
        
        print(f"✅ Created {len(embeddings_list)} embeddings")
        
        return embeddings_list
    
    def embed_query(self, query: str) -> List[float]:
        """
        Create embedding for a query string
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        embedding = self.model.encode(query)
        return embedding.tolist()
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model"""
        return self.model.get_sentence_embedding_dimension()


# Compatibility wrapper for LangChain
class HuggingFaceEmbeddingsWrapper:
    """Wrapper to make our embeddings compatible with LangChain"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embeddings_manager = EmbeddingsManager(model_name=model_name)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings_manager.embed_documents(texts)
    
    def embed_query(self, query: str) -> List[float]:
        return self.embeddings_manager.embed_query(query)


if __name__ == "__main__":
    # Test embeddings
    print("="*60)
    print("🧪 TESTING FREE EMBEDDINGS (NO API KEY NEEDED!)")
    print("="*60)
    
    try:
        embeddings_mgr = EmbeddingsManager()
        
        # Test with sample text
        test_texts = [
            "What is data drift in machine learning?",
            "How do I monitor models in production?"
        ]
        
        print("\n" + "="*50)
        print("🧪 TESTING EMBEDDINGS")
        print("="*50)
        
        # Create embeddings
        vectors = embeddings_mgr.embed_documents(test_texts)
        
        print(f"\n📊 Embedding Statistics:")
        print(f"  - Number of vectors: {len(vectors)}")
        print(f"  - Vector dimension: {len(vectors[0])}")
        print(f"  - Model: {embeddings_mgr.model_name}")
        print(f"  - Cost: $0.00 (FREE!) 🎉")
        
        # Test query embedding
        query = "data drift detection"
        query_vector = embeddings_mgr.embed_query(query)
        print(f"\n🔍 Query embedding created: {len(query_vector)} dimensions")
        
        print("\n✅ Embeddings working correctly!")
        print("💡 No API key needed - runs 100% locally!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
