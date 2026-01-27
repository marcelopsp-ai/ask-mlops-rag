"""
Text Chunking Strategy
Splits documents into smaller chunks for better retrieval
"""

from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document


class MLOpsTextSplitter:
    """Custom text splitter optimized for MLOps documentation"""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize text splitter
        
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Overlap between chunks to preserve context
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",  # Paragraphs
                "\n",    # Lines
                ". ",    # Sentences
                " ",     # Words
                ""       # Characters
            ]
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        print(f"📄 Splitting {len(documents)} documents into chunks...")
        
        chunks = self.splitter.split_documents(documents)
        
        print(f"✅ Created {len(chunks)} chunks")
        print(f"📊 Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
        
        return chunks


if __name__ == "__main__":
    # Test the splitter
    from document_loader import KnowledgeBaseLoader
    
    # Load documents
    loader = KnowledgeBaseLoader()
    docs = loader.load_documents()
    
    # Split into chunks
    splitter = MLOpsTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    
    # Show example chunk
    print("\n" + "="*50)
    print("📝 EXAMPLE CHUNK")
    print("="*50)
    print(f"Source: {chunks[0].metadata['source']}")
    print(f"Category: {chunks[0].metadata['category']}")
    print(f"Length: {len(chunks[0].page_content)} chars")
    print(f"\nContent preview:")
    print(chunks[0].page_content[:300] + "...")
    
    print("\n✅ Text splitter working!")
