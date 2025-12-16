#!/usr/bin/env python3
"""
Embedding Model Comparison - Tests BOTH models and generates PDF report
Compares all-MiniLM-L6-v2 (384-dim) vs all-mpnet-base-v2 (768-dim)
"""

import sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))

from src.kg_connector import Neo4jConnector
from src.embedding_generator import EmbeddingGenerator
from src.semantic_search import SemanticSearch
import time

# Try to import reportlab for PDF generation
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠ reportlab not installed. PDF generation will be skipped.")

def test_model_quality(model_name, test_queries):
    """Test a model by generating temporary embeddings and searching"""
    print(f"\n{'='*70}")
    print(f"Testing Model: {model_name}")
    print(f"{'='*70}\n")
    
    kg = Neo4jConnector()
    kg.connect()
    
    # Step 1: Generate embeddings for this model
    print(f"Step 1/3: Generating embeddings with {model_name}...")
    generator = EmbeddingGenerator(kg, model_name=model_name)
    
    start = time.time()
    stats = generator.generate_all_embeddings()
    gen_time = time.time() - start
    
    print(f"✓ Generated {sum(stats.values())} embeddings in {gen_time:.1f}s")
    
    # Step 2: Load semantic search
    print(f"\nStep 2/3: Loading semantic search...")
    searcher = SemanticSearch(kg, model_name=model_name)
    
    # Step 3: Test queries
    print(f"\nStep 3/3: Testing {len(test_queries)} queries...")
    results = []
    
    for query in test_queries:
        print(f"\n  Query: {query}")
        
        start = time.time()
        search_results = searcher.search_all(query, top_k=3)
        query_time = time.time() - start
        
        # Get top similarities
        top_sims = []
        for category, items in search_results.items():
            if items:
                top_sims.append(items[0]['similarity'])
        
        avg_sim = sum(top_sims) / len(top_sims) if top_sims else 0
        
        print(f"  Time: {query_time:.2f}s | Top similarity: {avg_sim:.3f}")
        
        results.append({
            'query': query,
            'time': query_time,
            'similarity': avg_sim,
            'results': search_results
        })
    
    kg.close()
    
    return {
        'model': model_name,
        'generation_time': gen_time,
        'embedding_count': sum(stats.values()),
        'dimension': generator.embedding_dim,
        'results': results
    }

def main():
    print("\n" + "="*70)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("="*70)
    print("\nThis script will:")
    print("1. Generate embeddings with all-MiniLM-L6-v2 (384-dim)")
    print("2. Test search quality")
    print("3. Generate embeddings with all-mpnet-base-v2 (768-dim)")
    print("4. Test search quality")
    print("5. Compare results")
    print("\n⚠️  This will take 10-15 minutes total")
    print("="*70 + "\n")
    
    response = input("Continue? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return
    
    # Test queries
    test_queries = [
        "Find comfortable flights with good service",
        "Quick connections between cities",
        "Premium business travel experience",
        "Flights with minimal delays"
    ]
    
    # Test both models
    models = ['all-MiniLM-L6-v2', 'all-mpnet-base-v2']
    all_results = {}
    
    for model in models:
        try:
            results = test_model_quality(model, test_queries)
            all_results[model] = results
            print(f"\n✓ {model} testing complete!\n")
        except Exception as e:
            print(f"\n✗ Error testing {model}: {e}")
            import traceback
            traceback.print_exc()
    
    # Comparison
    if len(all_results) == 2:
        print("\n\n" + "="*70)
        print("DETAILED COMPARISON")
        print("="*70)
        
        for model, data in all_results.items():
            print(f"\n{model}:")
            print(f"  Dimension: {data['dimension']}")
            print(f"  Generation time: {data['generation_time']:.1f}s")
            print(f"  Embedding count: {data['embedding_count']}")
            
            avg_time = sum(r['time'] for r in data['results']) / len(data['results'])
            avg_sim = sum(r['similarity'] for r in data['results']) / len(data['results'])
            
            print(f"  Avg query time: {avg_time:.2f}s")
            print(f"  Avg similarity: {avg_sim:.3f}")
        
        # Winner determination
        print("\n" + "="*70)
        print("WINNER ANALYSIS")
        print("="*70)
        
        model1, model2 = models
        data1, data2 = all_results[model1], all_results[model2]
        
        avg_sim1 = sum(r['similarity'] for r in data1['results']) / len(data1['results'])
        avg_sim2 = sum(r['similarity'] for r in data2['results']) / len(data2['results'])
        
        avg_time1 = sum(r['time'] for r in data1['results']) / len(data1['results'])
        avg_time2 = sum(r['time'] for r in data2['results']) / len(data2['results'])
        
        print(f"\nSpeed Winner: {model1 if avg_time1 < avg_time2 else model2}")
        print(f"  {model1}: {avg_time1:.2f}s")
        print(f"  {model2}: {avg_time2:.2f}s")
        
        print(f"\nQuality Winner: {model1 if avg_sim1 > avg_sim2 else model2}")
        print(f"  {model1}: {avg_sim1:.3f}")
        print(f"  {model2}: {avg_sim2:.3f}")
        
        print("\n" + "="*70)
        print("RECOMMENDATION:")
        if avg_time1 < avg_time2 * 0.7 and avg_sim1 > avg_sim2 * 0.9:
            print(f"✓ Use {model1} - Much faster with similar quality")
        elif avg_sim2 > avg_sim1 * 1.1:
            print(f"✓ Use {model2} - Better quality worth the extra time")
        elif avg_time1 < avg_time2:
            print(f"✓ Use {model1} - Faster for production")
        else:
            print(f"✓ Use {model2} - Better quality for research")
        print("="*70 + "\n")

if __name__ == "__main__":
    main()