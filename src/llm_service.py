"""
LLM Service - Local LLM using Ollama
FREE and runs completely offline!
"""

from typing import List, Optional
import ollama


class LLMService:
    """
    Local LLM service using Ollama
    """
    
    def __init__(
        self,
        model: str = "llama3.2:3b",
        temperature: float = 0.7,
        max_tokens: int = 500
    ):
        """
        Initialize LLM service
        
        Args:
            model: Ollama model name
            temperature: Creativity (0.0-1.0)
            max_tokens: Max response length
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Verify Ollama is running and model exists
        try:
            models = ollama.list()
            available_models = [m['name'] for m in models.get('models', [])]
            
            if model not in available_models:
                print(f"⚠️  Model '{model}' not found.")
                print(f"📥 Available models: {available_models}")
                print(f"💡 Run: ollama pull {model}")
                raise ValueError(f"Model {model} not available")
            
            print(f"✅ LLM initialized: {model}")
            print(f"🎛️  Temperature: {temperature}, Max tokens: {max_tokens}")
            
        except Exception as e:
            print(f"❌ Error connecting to Ollama: {e}")
            print("💡 Make sure Ollama is running: systemctl status ollama")
            raise
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None
    ) -> str:
        """
        Generate text using LLM
        
        Args:
            prompt: User prompt/question
            context: Optional context from retrieval
            
        Returns:
            Generated text
        """
        # Build full prompt
        if context:
            full_prompt = self._build_rag_prompt(prompt, context)
        else:
            full_prompt = prompt
        
        try:
            # Call Ollama
            response = ollama.generate(
                model=self.model,
                prompt=full_prompt,
                options={
                    'temperature': self.temperature,
                    'num_predict': self.max_tokens,
                }
            )
            
            return response['response'].strip()
            
        except Exception as e:
            print(f"❌ LLM generation error: {e}")
            return f"Error generating response: {e}"
    
    def _build_rag_prompt(self, question: str, context: str) -> str:
        """
        Build prompt for RAG
        
        Includes retrieved context and instructions
        """
        prompt = f"""You are a helpful MLOps assistant. Answer the question based on the provided context.

Context from MLOps documentation:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- Be concise and clear
- If the context doesn't contain the answer, say "I don't have enough information in the documentation to answer that."
- Use bullet points for lists
- Cite which documents you're referencing when relevant

Answer:"""
        
        return prompt
    
    def chat(
        self,
        messages: List[dict],
        context: Optional[str] = None
    ) -> str:
        """
        Chat mode (for future conversational RAG)
        
        Args:
            messages: List of message dicts [{"role": "user", "content": "..."}]
            context: Optional context
            
        Returns:
            Generated response
        """
        # For now, just use the last user message
        last_message = messages[-1]['content']
        return self.generate(last_message, context)


if __name__ == "__main__":
    # Test LLM service
    print("🧪 TESTING LLM SERVICE")
    print("="*60)
    
    try:
        llm = LLMService(model="llama3.2:3b")
        
        # Test 1: Simple generation
        print("\n📝 Test 1: Simple question")
        print("Generating... (this may take 5-10 seconds)")
        response = llm.generate("What is machine learning in one sentence?")
        print(f"Response: {response}")
        
        # Test 2: RAG-style with context
        print("\n📝 Test 2: RAG with context")
        context = """
        Data drift occurs when the statistical properties of input features 
        change over time. There are three types: feature drift, concept drift, 
        and label drift. You can detect it using KS tests.
        """
        
        print("Generating... (this may take 5-10 seconds)")
        response = llm.generate(
            "What is data drift?",
            context=context
        )
        print(f"Response: {response}")
        
        print("\n✅ LLM Service working!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
