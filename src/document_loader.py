"""
Document Loader for MLOps Knowledge Base
Loads all .txt files from knowledge base directory
"""

from pathlib import Path
from typing import List
from langchain.docstore.document import Document


class KnowledgeBaseLoader:
    """Load documents from knowledge base directory"""
    
    def __init__(self, kb_path: str = "data/knowledge_base"):
        self.kb_path = Path(kb_path)
        
        if not self.kb_path.exists():
            raise FileNotFoundError(f"Knowledge base not found at: {self.kb_path}")
    
    def load_documents(self) -> List[Document]:
        """
        Load all .txt files from knowledge base
        
        Returns:
            List of LangChain Document objects
        """
        documents = []
        
        # Find all .txt files recursively
        txt_files = list(self.kb_path.rglob("*.txt"))
        
        print(f"📚 Found {len(txt_files)} documents in knowledge base")
        
        for txt_file in txt_files:
            try:
                # Read file content
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Extract source URL from first line if present
                lines = content.split('\n')
                source_url = ""
                text_content = content
                
                if lines[0].startswith("Source:"):
                    source_url = lines[0].replace("Source:", "").strip()
                    text_content = '\n'.join(lines[2:])  # Skip "Source:" and empty line
                
                # Create Document with metadata
                doc = Document(
                    page_content=text_content,
                    metadata={
                        "source": str(txt_file.relative_to(self.kb_path)),
                        "source_url": source_url,
                        "category": txt_file.parent.name,
                        "filename": txt_file.name
                    }
                )
                
                documents.append(doc)
                
            except Exception as e:
                print(f"⚠️  Failed to load {txt_file}: {e}")
                continue
        
        print(f"✅ Successfully loaded {len(documents)} documents")
        
        return documents
    
    def get_statistics(self, documents: List[Document]) -> dict:
        """Get statistics about loaded documents"""
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        categories = {}
        
        for doc in documents:
            cat = doc.metadata.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "avg_chars_per_doc": total_chars // len(documents) if documents else 0,
            "categories": categories
        }


if __name__ == "__main__":
    # Test the loader
    loader = KnowledgeBaseLoader()
    docs = loader.load_documents()
    
    stats = loader.get_statistics(docs)
    
    print("\n" + "="*50)
    print("📊 KNOWLEDGE BASE STATISTICS")
    print("="*50)
    print(f"Total documents: {stats['total_documents']}")
    print(f"Total characters: {stats['total_characters']:,}")
    print(f"Avg chars/doc: {stats['avg_chars_per_doc']:,}")
    print(f"\nDocuments by category:")
    for cat, count in stats['categories'].items():
        print(f"  - {cat}: {count} docs")
    
    print("\n✅ Document loader working!")
