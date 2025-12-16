"""
Vector Store Module
Uses FAISS for fast semantic similarity search
"""

import faiss
import numpy as np
import pickle
import os


class VectorStore:
    """
    FAISS-based vector store for journey embeddings
    """
    
    def __init__(self, dimension=384):
        """
        Initialize vector store
        
        Args:
            dimension: Embedding dimension (384 for MiniLM, 768 for mpnet)
        """
        self.dimension = dimension
        self.index = None
        self.journeys = []  # Store journey data alongside embeddings
        self.journey_ids = []  # Store journey IDs
    
    def build_index(self, embeddings, journeys, journey_ids):
        """
        Build FAISS index from embeddings
        
        Args:
            embeddings: numpy array (n_samples x dimension)
            journeys: List of journey dictionaries
            journey_ids: List of journey IDs from Neo4j
        """
        print(f"Building FAISS index with {len(embeddings)} vectors...")
        
        # Create index
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Add vectors
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata
        self.journeys = journeys
        self.journey_ids = journey_ids
        
        print(f"✓ Index built successfully")
        print(f"  Total vectors: {self.index.ntotal}")
        print(f"  Dimension: {self.dimension}")
    
    def search(self, query_embedding, k=5):
        """
        Search for most similar journeys
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            
        Returns:
            List of tuples (journey, distance, journey_id)
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Search
        query_vector = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_vector, k)
        
        # Return results with metadata
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.journeys):  # Valid index
                results.append({
                    'journey': self.journeys[idx],
                    'journey_id': self.journey_ids[idx],
                    'distance': float(dist),
                    'similarity': 1 / (1 + float(dist))  # Convert distance to similarity
                })
        
        return results
    
    def save(self, filepath):
        """Save index and metadata to disk"""
        print(f"Saving vector store to {filepath}...")
        
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.index")
        
        # Save metadata
        with open(f"{filepath}.meta", 'wb') as f:
            pickle.dump({
                'journeys': self.journeys,
                'journey_ids': self.journey_ids,
                'dimension': self.dimension
            }, f)
        
        print("✓ Saved successfully")
    
    def load(self, filepath):
        """Load index and metadata from disk"""
        print(f"Loading vector store from {filepath}...")
        
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.index")
        
        # Load metadata
        with open(f"{filepath}.meta", 'rb') as f:
            meta = pickle.load(f)
            self.journeys = meta['journeys']
            self.journey_ids = meta['journey_ids']
            self.dimension = meta['dimension']
        
        print(f"✓ Loaded successfully ({self.index.ntotal} vectors)")


def test_vector_store():
    """Test the vector store"""
    print("="*70)
    print("TESTING VECTOR STORE")
    print("="*70)
    
    # Create sample embeddings
    n_samples = 100
    dimension = 384
    embeddings = np.random.randn(n_samples, dimension).astype('float32')
    
    # Create sample journeys
    journeys = [{'id': i, 'desc': f'Journey {i}'} for i in range(n_samples)]
    journey_ids = list(range(n_samples))
    
    # Build index
    store = VectorStore(dimension=dimension)
    store.build_index(embeddings, journeys, journey_ids)
    
    # Test search
    query = np.random.randn(dimension).astype('float32')
    results = store.search(query, k=5)
    
    print("\n" + "-"*70)
    print("Search Results:")
    print("-"*70)
    for i, result in enumerate(results, 1):
        print(f"{i}. Journey ID: {result['journey_id']}, "
              f"Distance: {result['distance']:.4f}, "
              f"Similarity: {result['similarity']:.4f}")
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_vector_store()
