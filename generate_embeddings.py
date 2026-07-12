#!/usr/bin/env python3
"""
Generate embeddings for airline knowledge graph
Usage: python scripts/generate_embeddings.py --model all-MiniLM-L6-v2
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.kg_connector import Neo4jConnector
from src.embedding_generator import EmbeddingGenerator

def main():
    parser = argparse.ArgumentParser(description='Generate embeddings for KG')
    parser.add_argument('--model', 
                       default='all-MiniLM-L6-v2',
                       choices=['all-MiniLM-L6-v2', 'all-mpnet-base-v2'],
                       help='Embedding model to use')
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("Airline Knowledge Graph - Embedding Generation")
    print(f"{'='*70}\n")
    
    # Connect to Neo4j
    print("Connecting to Neo4j Aura...")
    kg = Neo4jConnector()
    kg.connect()
    
    # Initialize embedding generator
    generator = EmbeddingGenerator(kg, model_name=args.model)
    
    # Generate all embeddings
    stats = generator.generate_all_embeddings()
    
    # Close connection
    kg.close()
    
    print(f"✓ Complete! Generated {sum(stats.values())} total embeddings\n")

if __name__ == "__main__":
    main()