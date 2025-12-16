"""
Compare Multiple LLM Models via OpenRouter
Tests GPT-4o-mini, Gemini Flash, and Claude Haiku
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever
from src.openrouter_llm import OpenRouterLLM
import time
import json

class ModelComparison:
    """Compare multiple OpenRouter models"""
    
    def __init__(self):
        """Initialize comparison environment"""
        print("\n" + "="*70)
        print("🔬 LLM MODEL COMPARISON (OpenRouter)")
        print("="*70 + "\n")
        
        # Connect to Neo4j
        print("Setting up environment...")
        self.kg = Neo4jConnector()
        self.kg.connect()
        
        # Auto-detect embedding model
        detect_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        RETURN size(f.embedding) as dim
        LIMIT 1
        """
        result = self.kg.execute_query(detect_query)
        if result:
            dim = result[0]['dim']
            embedding_model = 'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
        else:
            embedding_model = 'all-mpnet-base-v2'
        
        # Initialize retriever
        self.retriever = HybridRetriever(self.kg, model_name=embedding_model)
        print("✓ Environment ready\n")
        
        # Define models to compare
        self.models = {
            'GPT-5 Nano': {
                'id': 'openai/gpt-5-nano',
                'description': 'OpenAI GPT-5 Nano - Latest nano model',
                'cost_per_1m': 0.10
            },
            'GPT-4.1 Nano': {
                'id': 'openai/gpt-4.1-nano',
                'description': 'OpenAI GPT-4.1 Nano - Previous generation nano',
                'cost_per_1m': 0.08
            },
            'Gemini 2.0 Flash Lite': {
                'id': 'google/gemini-2.0-flash-lite-001',
                'description': 'Google Gemini 2.0 Flash Lite - Latest Gemini lite',
                'cost_per_1m': 0.05
            }
        }
        
        # Test queries
        self.test_queries = [
            "Which flights have the most delays?",
            "Show me comfortable long-haul flight options",
            "What's the food quality in Economy class?",
            "Which routes have the best customer experience?",
            "Find quick connections between major cities"
        ]
    
    def run_comparison(self, verbose=True):
        """
        Run comparison across all models
        
        Args:
            verbose: Print detailed results
            
        Returns:
            Dict with comparison results
        """
        results = {}
        
        for model_name, model_info in self.models.items():
            print(f"\n{'='*70}")
            print(f"Testing: {model_name}")
            print(f"Model ID: {model_info['id']}")
            print(f"Description: {model_info['description']}")
            print('='*70)
            
            try:
                # Initialize LLM
                llm = OpenRouterLLM(model_name=model_info['id'])
                
                model_results = []
                total_time = 0
                total_tokens = 0
                
                for i, query in enumerate(self.test_queries, 1):
                    if verbose:
                        print(f"\n[{i}/{len(self.test_queries)}] Query: {query}")
                    
                    # Retrieve context
                    retrieval_results = self.retriever.retrieve(query)
                    context = llm.format_context(retrieval_results)
                    prompt = llm.build_prompt(query, context)
                    system = llm.build_system_message()
                    
                    # Generate response
                    start_time = time.time()
                    response = llm.generate_response(
                        prompt,
                        max_tokens=300,
                        system_message=system
                    )
                    elapsed = time.time() - start_time
                    
                    # Estimate tokens (rough)
                    est_tokens = len(prompt.split()) + len(response.split())
                    
                    total_time += elapsed
                    total_tokens += est_tokens
                    
                    if verbose:
                        print(f"  Response time: {elapsed:.2f}s")
                        print(f"  Response length: {len(response)} chars")
                        print(f"  Response preview: {response[:100]}...")
                    
                    model_results.append({
                        'query': query,
                        'response': response,
                        'time': elapsed,
                        'tokens': est_tokens
                    })
                
                # Calculate stats
                avg_time = total_time / len(self.test_queries)
                est_cost = (total_tokens / 1_000_000) * model_info['cost_per_1m']
                
                results[model_name] = {
                    'model_id': model_info['id'],
                    'queries': model_results,
                    'total_time': total_time,
                    'avg_time': avg_time,
                    'total_tokens': total_tokens,
                    'estimated_cost': est_cost
                }
                
                print(f"\n{'='*70}")
                print(f"✓ {model_name} Complete")
                print(f"  Avg response time: {avg_time:.2f}s")
                print(f"  Total tokens: ~{total_tokens}")
                print(f"  Estimated cost: ${est_cost:.6f}")
                print('='*70)
                
            except Exception as e:
                print(f"\n✗ Error testing {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def display_summary(self, results):
        """Display comparison summary"""
        print("\n\n" + "="*70)
        print("📊 COMPARISON SUMMARY")
        print("="*70 + "\n")
        
        # Table header
        print(f"{'Model':<20} {'Avg Time':<12} {'Total Tokens':<15} {'Est. Cost':<12} {'Status'}")
        print("-" * 70)
        
        # Table rows
        for model_name, data in results.items():
            if 'error' in data:
                print(f"{model_name:<20} {'ERROR':<12} {'-':<15} {'-':<12} ✗")
            else:
                avg_time = f"{data['avg_time']:.2f}s"
                tokens = f"~{data['total_tokens']}"
                cost = f"${data['estimated_cost']:.6f}"
                print(f"{model_name:<20} {avg_time:<12} {tokens:<15} {cost:<12} ✓")
        
        print("\n" + "="*70)
        print("🏆 WINNER ANALYSIS")
        print("="*70 + "\n")
        
        # Find winners
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if valid_results:
            # Speed winner
            fastest = min(valid_results.items(), key=lambda x: x[1]['avg_time'])
            print(f"⚡ Fastest: {fastest[0]} ({fastest[1]['avg_time']:.2f}s average)")
            
            # Cost winner
            cheapest = min(valid_results.items(), key=lambda x: x[1]['estimated_cost'])
            print(f"💰 Cheapest: {cheapest[0]} (${cheapest[1]['estimated_cost']:.6f} total)")
            
            # Recommend based on balance
            print(f"\n💡 Recommendation:")
            print(f"   • Development: {cheapest[0]} (lowest cost)")
            print(f"   • Production: {fastest[0]} (fastest response)")
            print(f"   • Best Quality: Claude 3 Haiku (if available)")
        
        print("\n" + "="*70)
    
    def save_results(self, results, filename='model_comparison_results.json'):
        """Save results to JSON file"""
        filepath = Path(__file__).parent / filename
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to: {filepath}")
    
    def close(self):
        """Close connections"""
        self.kg.close()


def main():
    """Run model comparison"""
    print("\n" + "="*70)
    print("🚀 STARTING MODEL COMPARISON")
    print("="*70)
    print("\nThis will:")
    print("  1. Test 3 models: GPT-4o-mini, Gemini Flash, Claude Haiku")
    print("  2. Run 5 test queries per model")
    print("  3. Compare speed, cost, and quality")
    print("\nEstimated time: 2-3 minutes")
    print("Estimated cost: $0.001-0.003 (~$0.003 total)")
    print("="*70 + "\n")
    
    response = input("Continue? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return
    
    # Run comparison
    comparison = ModelComparison()
    
    try:
        results = comparison.run_comparison(verbose=True)
        comparison.display_summary(results)
        comparison.save_results(results)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        comparison.close()


if __name__ == "__main__":
    main()
