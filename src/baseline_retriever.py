"""
Baseline Retrieval System
Combines intent classification, entity extraction, and Cypher queries
"""

from src.kg_connector import Neo4jConnector
from src.intent_classifier import IntentClassifier
from src.entity_extractor import EntityExtractor
from src.cypher_queries import CypherQueryBuilder
import json


class BaselineRetriever:
    """
    Baseline retrieval system using only Cypher queries
    """
    
    def __init__(self, neo4j_uri=None, neo4j_user=None, neo4j_password=None):
        """Initialize all components"""
        self.kg_connector = Neo4jConnector(neo4j_uri, neo4j_user, neo4j_password)
        self.intent_classifier = IntentClassifier()
        self.entity_extractor = EntityExtractor()
        self.query_builder = CypherQueryBuilder()
        
        # Connect to Neo4j
        self.kg_connector.connect()
    
    def retrieve(self, user_query, verbose=True):
        """
        Retrieve information from Knowledge Graph based on user query
        
        Args:
            user_query (str): User's question
            verbose (bool): Print intermediate steps
            
        Returns:
            dict: Retrieved results with metadata
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Processing Query: {user_query}")
            print(f"{'='*70}")
        
        # Step 1: Classify intent
        intent, confidence = self.intent_classifier.get_intent_with_confidence(user_query)
        if verbose:
            print(f"\n1. Intent Classification:")
            print(f"   Intent: {intent}")
            print(f"   Confidence: {confidence:.2f}")
        
        # Step 2: Extract entities
        entities = self.entity_extractor.extract_all(user_query)
        if verbose:
            print(f"\n2. Entity Extraction:")
            print(f"   Entities: {json.dumps(entities, indent=3)}")
        
        # Step 3: Build Cypher query
        cypher_query, parameters = self.query_builder.build_query(intent, entities)
        if verbose:
            print(f"\n3. Cypher Query:")
            print(f"   Query: {cypher_query[:150]}...")
            print(f"   Parameters: {parameters}")
        
        # Step 4: Execute query
        try:
            results = self.kg_connector.execute_query(cypher_query, parameters)
            if verbose:
                print(f"\n4. Query Results:")
                print(f"   Retrieved {len(results)} records")
        except Exception as e:
            print(f"\n✗ Query execution failed: {e}")
            results = []
        
        # Package results
        retrieval_result = {
            'query': user_query,
            'intent': intent,
            'intent_confidence': confidence,
            'entities': entities,
            'cypher_query': cypher_query,
            'parameters': parameters,
            'results': results,
            'result_count': len(results)
        }
        
        return retrieval_result
    
    def format_results(self, retrieval_result):
        """
        Format retrieval results for display
        
        Args:
            retrieval_result (dict): Results from retrieve()
            
        Returns:
            str: Formatted string
        """
        output = []
        output.append(f"\n{'='*70}")
        output.append(f"Query: {retrieval_result['query']}")
        output.append(f"Intent: {retrieval_result['intent']}")
        output.append(f"{'='*70}\n")
        
        if retrieval_result['result_count'] == 0:
            output.append("No results found.")
            return "\n".join(output)
        
        output.append(f"Found {retrieval_result['result_count']} results:\n")
        
        for i, result in enumerate(retrieval_result['results'][:10], 1):
            output.append(f"{i}. {json.dumps(result, indent=2)}")
            output.append("-" * 70)
        
        return "\n".join(output)
    
    def close(self):
        """Close connections"""
        self.kg_connector.close()


def test_baseline_retriever():
    """Test the baseline retriever with sample queries"""
    
    # Initialize retriever
    retriever = BaselineRetriever()
    
    # Test queries
    test_queries = [
        "Which flights have delays greater than 30 minutes?",
        "Show me the most popular routes",
        "What is the food satisfaction in Economy class?",
        "Find details for flight 1234",
        "Which aircraft have the best on-time performance?",
        "Show passenger satisfaction by loyalty level",
        "What are the average delays by route?",
        "Which routes have the highest satisfaction scores?",
    ]
    
    print("\n" + "="*70)
    print("BASELINE RETRIEVER TEST")
    print("="*70)
    
    for query in test_queries:
        result = retriever.retrieve(query, verbose=True)
        formatted = retriever.format_results(result)
        print(formatted)
        print("\n")
        input("Press Enter to continue to next query...")
    
    retriever.close()


if __name__ == "__main__":
    test_baseline_retriever()
