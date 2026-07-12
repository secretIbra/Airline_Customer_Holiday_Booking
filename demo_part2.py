#!/usr/bin/env python3
"""
Part 2 Demo: Hybrid Retrieval (Cypher + Embeddings)
"""

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever

def print_banner():
    print("\n" + "="*70)
    print("Airline Knowledge Graph - Part 2: Hybrid Retrieval")
    print("="*70)
    print("Combines Cypher queries with semantic search using embeddings")
    print("="*70 + "\n")

def main():
    print_banner()
    
    # Connect to Neo4j
    print("Connecting to Neo4j Aura...")
    kg = Neo4jConnector()
    kg.connect()
    
    # Auto-detect which embedding model was used
    print("Detecting embedding model...")
    detect_query = """
    MATCH (f:Flight)
    WHERE f.embedding IS NOT NULL AND f.embedding_model IS NOT NULL
    RETURN f.embedding_model as model, size(f.embedding) as dim
    LIMIT 1
    """
    result = kg.execute_query(detect_query)
    
    if result and result[0]['model']:
        model_name = result[0]['model']
        dim = result[0]['dim']
        print(f"✓ Found embeddings: {model_name} ({dim} dimensions)")
    else:
        # Fallback: detect by dimension
        dim_query = "MATCH (f:Flight) WHERE f.embedding IS NOT NULL RETURN size(f.embedding) as dim LIMIT 1"
        dim_result = kg.execute_query(dim_query)
        if dim_result:
            dim = dim_result[0]['dim']
            model_name = 'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
            print(f"✓ Detected {dim}-dim embeddings, using {model_name}")
        else:
            print("⚠️  No embeddings found!")
            print("Run: python scripts/generate_embeddings.py\n")
            kg.close()
            return
    
    # Initialize hybrid retriever with detected model
    print(f"Loading hybrid retriever with {model_name}...")
    retriever = HybridRetriever(kg, model_name=model_name)
    
    # Check embedding stats
    stats = retriever.semantic.get_embedding_stats()
    print(f"\nEmbedding Stats:")
    print(f"  Flights: {stats['flights']} embeddings")
    print(f"  Routes: {stats['routes']} embeddings")
    print(f"  Segments: {stats['segments']} embeddings\n")
    
    if sum(stats.values()) == 0:
        print("⚠️  No embeddings found!")
        print("Run: python scripts/generate_embeddings.py\n")
        return
    
    # Example queries
    example_queries = [
        "Find comfortable long-haul flights",
        "Which routes have the best customer experience?",
        "Show me premium travel options",
        "Flights with good food quality",
        "Quick connections between major cities",
    ]
    
    print("Example queries to try:")
    for i, q in enumerate(example_queries, 1):
        print(f"  {i}. {q}")
    print()
    
    # Interactive loop
    while True:
        query = input("🔍 Your question (or 'quit'): ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!\n")
            break
        
        if not query:
            continue
        
        print(f"\nProcessing: {query}")
        print("-" * 70)
        
        # Get hybrid results
        results = retriever.retrieve(query)
        
        # Format and display
        print(retriever.format_results(results))
    
    kg.close()

if __name__ == "__main__":
    main()