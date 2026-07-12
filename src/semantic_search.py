"""
Semantic Search using Embeddings
Finds similar nodes using cosine similarity
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SemanticSearch:
    def __init__(self, kg_connector, model_name='all-MiniLM-L6-v2'):
        """
        Initialize semantic search
        
        Args:
            kg_connector: Neo4j connection handler
            model_name: Same model used for generating embeddings
        """
        self.kg = kg_connector
        self.model_name = model_name
        print(f"Loading model for semantic search: {model_name}")
        self.model = SentenceTransformer(model_name)
    
    def search_flights(self, query, top_k=5):
        """
        Search for similar flights using semantic similarity
        
        Args:
            query: Natural language query
            top_k: Number of results to return
            
        Returns:
            List of similar flights with scores
        """
        # Embed the query
        query_embedding = self.model.encode([query])[0]
        
        # Get all flight embeddings from Neo4j (with DISTINCT to avoid duplicates)
        cypher_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        WITH DISTINCT f.flight_number as flight_number, 
             f.embedding as embedding,
             f.embedding_description as description
        RETURN flight_number, embedding, description
        """
        
        results = self.kg.execute_query(cypher_query)
        
        if not results:
            return []
        
        # Calculate similarities
        flight_scores = []
        for record in results:
            node_embedding = np.array(record['embedding'])
            similarity = cosine_similarity(
                [query_embedding], 
                [node_embedding]
            )[0][0]
            
            flight_scores.append({
                'flight_number': record['flight_number'],
                'description': record['description'],
                'similarity': float(similarity)
            })
        
        # Sort by similarity and return top_k
        flight_scores.sort(key=lambda x: x['similarity'], reverse=True)
        return flight_scores[:top_k]
    
    def search_routes(self, query, top_k=5):
        """
        Search for similar routes using semantic similarity
        
        Args:
            query: Natural language query
            top_k: Number of results to return
            
        Returns:
            List of similar routes with scores
        """
        # Embed the query
        query_embedding = self.model.encode([query])[0]
        
        # Get all route embeddings from Neo4j (with DISTINCT)
        cypher_query = """
        MATCH (r:Route)
        WHERE r.embedding IS NOT NULL
        WITH DISTINCT r.origin as origin,
             r.destination as destination,
             r.embedding as embedding,
             r.embedding_description as description
        RETURN origin, destination, embedding, description
        """
        
        results = self.kg.execute_query(cypher_query)
        
        if not results:
            return []
        
        # Calculate similarities
        route_scores = []
        for record in results:
            node_embedding = np.array(record['embedding'])
            similarity = cosine_similarity(
                [query_embedding], 
                [node_embedding]
            )[0][0]
            
            route_scores.append({
                'route': f"{record['origin']}-{record['destination']}",
                'origin': record['origin'],
                'destination': record['destination'],
                'description': record['description'],
                'similarity': float(similarity)
            })
        
        # Sort by similarity and return top_k
        route_scores.sort(key=lambda x: x['similarity'], reverse=True)
        return route_scores[:top_k]
    
    def search_passenger_segments(self, query, top_k=5):
        """
        Search for similar passenger segments using semantic similarity
        
        Args:
            query: Natural language query
            top_k: Number of results to return
            
        Returns:
            List of similar segments with scores
        """
        # Embed the query
        query_embedding = self.model.encode([query])[0]
        
        # Get all segment embeddings from Neo4j
        cypher_query = """
        MATCH (s:PassengerSegment)
        WHERE s.embedding IS NOT NULL
        RETURN s.loyalty as loyalty,
               s.travel_class as travel_class,
               s.embedding as embedding,
               s.embedding_description as description
        """
        
        results = self.kg.execute_query(cypher_query)
        
        if not results:
            return []
        
        # Calculate similarities
        segment_scores = []
        for record in results:
            node_embedding = np.array(record['embedding'])
            similarity = cosine_similarity(
                [query_embedding], 
                [node_embedding]
            )[0][0]
            
            segment_scores.append({
                'loyalty': record['loyalty'],
                'travel_class': record['travel_class'],
                'description': record['description'],
                'similarity': float(similarity)
            })
        
        # Sort by similarity and return top_k
        segment_scores.sort(key=lambda x: x['similarity'], reverse=True)
        return segment_scores[:top_k]
    
    def search_all(self, query, top_k=5):
        """
        Search across all node types
        
        Args:
            query: Natural language query
            top_k: Results per node type
            
        Returns:
            Dictionary with results for each node type
        """
        # Only search node types that exist
        return {
            'flights': self.search_flights(query, top_k),
            'routes': self.search_routes(query, top_k),
            # Skip segments - not in database
        }
    
    def get_embedding_stats(self):
        """Get statistics about stored embeddings"""
        queries = {
            'flights': "MATCH (f:Flight) WHERE f.embedding IS NOT NULL RETURN count(DISTINCT f) as count",
            'routes': "MATCH (r:Route) WHERE r.embedding IS NOT NULL RETURN count(DISTINCT r) as count",
            'segments': "RETURN 0 as count"  # Not in database
        }
        
        stats = {}
        for node_type, query in queries.items():
            result = self.kg.execute_query(query)
            stats[node_type] = result[0]['count'] if result else 0
        
        return stats