"""
Complete RAG Pipeline with OpenRouter LLM
Retrieval-Augmented Generation for Airline Database
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever
from src.openrouter_llm import OpenRouterLLM

class RAGPipeline:
    """Complete RAG pipeline: Hybrid Retrieval + LLM Generation"""
    
    def __init__(self, llm_model='openai/gpt-5-nano', embedding_model=None):
        """
        Initialize RAG pipeline
        
        Args:
            llm_model: OpenRouter model name
                Options:
                - openai/gpt-5-nano (recommended, latest nano)
                - openai/gpt-4.1-nano (previous nano)
                - google/gemini-2.0-flash-lite-001 (gemini lite)
            embedding_model: Embedding model for retrieval (auto-detected if None)
        """
        print("\n" + "="*70)
        print("🚀 INITIALIZING RAG PIPELINE")
        print("="*70 + "\n")
        
        # Step 1: Connect to Neo4j
        print("Step 1/3: Connecting to Neo4j database...")
        self.kg = Neo4jConnector()
        self.kg.connect()
        print("  ✓ Connected to Neo4j")
        
        # Step 2: Auto-detect embedding model
        if embedding_model is None:
            print("\nStep 2/3: Detecting embedding model...")
            detect_query = """
            MATCH (f:Flight)
            WHERE f.embedding IS NOT NULL
            RETURN size(f.embedding) as dim, f.embedding_model as model
            LIMIT 1
            """
            result = self.kg.execute_query(detect_query)
            if result:
                dim = result[0]['dim']
                stored_model = result[0].get('model', '')
                embedding_model = stored_model if stored_model else (
                    'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
                )
                print(f"  ✓ Detected: {embedding_model} ({dim} dimensions)")
        
        # Initialize hybrid retriever
        print("\n  Loading hybrid retriever...")
        self.retriever = HybridRetriever(self.kg, model_name=embedding_model)
        print("  ✓ Hybrid retriever ready")
        
        # Step 3: Initialize LLM
        print(f"\nStep 3/3: Loading LLM ({llm_model})...")
        self.llm = OpenRouterLLM(model_name=llm_model)
        print("  ✓ LLM ready")
        
        self.llm_model = llm_model
        
        print("\n" + "="*70)
        print("✅ RAG PIPELINE READY!")
        print("="*70 + "\n")
    
    def query(self, user_question: str, verbose: bool = False, max_tokens: int = 800) -> dict:
        """
        Process user query end-to-end
        
        Args:
            user_question: User's natural language question
            verbose: Print intermediate steps
            max_tokens: Maximum response length
            
        Returns:
            Dict containing:
            - query: Original question
            - intent: Classified intent
            - retrieval_results: Full retrieval results
            - context: Formatted context
            - response: LLM-generated answer
            - model: Model name used
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Processing Query: {user_question}")
            print('='*70)
        
        # Step 1: Retrieve information
        if verbose:
            print("\n[Step 1/3] Retrieving from database...")
        
        retrieval_results = self.retriever.retrieve(user_question)
        
        if verbose:
            print(f"  ✓ Intent: {retrieval_results['intent']}")
            print(f"  ✓ Cypher results: {len(retrieval_results['cypher_results'])} items")
            print(f"  ✓ Used semantic search: {retrieval_results['used_semantic']}")
        
        # Step 2: Format context
        if verbose:
            print("\n[Step 2/3] Formatting context for LLM...")
        
        context = self.llm.format_context(retrieval_results)
        
        if verbose:
            print(f"  ✓ Context: {len(context)} characters")
        
        # Step 3: Generate response
        if verbose:
            print("\n[Step 3/3] Generating natural language response...")
        
        prompt = self.llm.build_prompt(user_question, context)
        system_message = self.llm.build_system_message()
        
        response = self.llm.generate_response(
            prompt,
            max_tokens=max_tokens,
            system_message=system_message
        )
        
        if verbose:
            print(f"  ✓ Response: {len(response)} characters")
        
        return {
            'query': user_question,
            'intent': retrieval_results['intent'],
            'retrieval_results': retrieval_results,
            'context': context,
            'response': response,
            'model': self.llm_model,
            'cypher_count': len(retrieval_results['cypher_results']),
            'used_semantic': retrieval_results['used_semantic']
        }
    
    def close(self):
        """Close database connection"""
        self.kg.close()
        print("\n✓ Pipeline closed")


def interactive_demo():
    """Interactive RAG demo with OpenRouter"""
    print("\n" + "="*70)
    print("✈️  AIRLINE RAG SYSTEM - PART 3 (OpenRouter)")
    print("="*70)
    print("\nFeatures:")
    print("  ✓ Part 1: Intent Classification & Entity Extraction")
    print("  ✓ Part 2: Hybrid Retrieval (Cypher + Semantic Search)")
    print("  ✓ Part 3: LLM Generation (GPT-5 Nano via OpenRouter)")
    print("="*70 + "\n")
    
    # Initialize pipeline
    try:
        pipeline = RAGPipeline(llm_model='google/gemini-2.0-flash-lite-001')
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        return
    except Exception as e:
        print(f"\n❌ Initialization error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n💡 Example queries:")
    print("  1. Which flights have the most delays?")
    print("  2. Show me comfortable long-haul options")
    print("  3. What's the food quality in Economy class?")
    print("  4. Which routes have the best customer experience?")
    print("  5. Find quick connections between major cities")
    print()
    
    try:
        while True:
            query = input("\n🔍 Your question (or 'quit'): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            # Process query
            result = pipeline.query(query, verbose=True)
            
            # Display response
            print("\n" + "="*70)
            print("🤖 ASSISTANT RESPONSE:")
            print("="*70)
            print(result['response'])
            print("="*70)
            
            # Show metadata
            print(f"\n📊 Metadata:")
            print(f"  Model: {result['model']}")
            print(f"  Intent: {result['intent']}")
            print(f"  Database results: {result['cypher_count']}")
            print(f"  Used semantic: {result['used_semantic']}")
    
    except KeyboardInterrupt:
        print("\n\n👋 Exiting...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        pipeline.close()


if __name__ == "__main__":
    interactive_demo()