"""
Hybrid Retriever - Combines Cypher queries with semantic search
"""

from src.semantic_search import SemanticSearch

class HybridRetriever:
    def __init__(self, kg_connector, model_name='all-MiniLM-L6-v2'):
        """
        Initialize hybrid retriever
        
        Args:
            kg_connector: Neo4j connection handler
            model_name: Embedding model name
        """
        # Import here to avoid circular imports
        from src.intent_classifier import IntentClassifier
        from src.entity_extractor import EntityExtractor
        from src.cypher_queries import CypherQueryBuilder
        
        # Use shared components instead of creating BaselineRetriever
        self.kg = kg_connector
        self.intent_classifier = IntentClassifier()
        self.entity_extractor = EntityExtractor()
        self.query_builder = CypherQueryBuilder()
        self.semantic = SemanticSearch(kg_connector, model_name)
        
        # Define which intents benefit from semantic search
        self.semantic_intents = {
            'delay_analysis',      # "comfortable flights" → low delays
            'satisfaction_route',  # "best routes" → high satisfaction
            'food_quality',        # "good food" → high food scores
            'passenger_analysis',  # "premium experience" → First/Business
            'general_question'     # Exploratory queries
        }
    
    def retrieve(self, user_query):
        """
        Retrieve using hybrid approach
        
        Args:
            user_query: User's natural language question
            
        Returns:
            Dictionary with results from both methods
        """
        # 1. Classify intent
        intent = self.intent_classifier.classify(user_query)
        
        # 2. Extract entities
        entities = self.entity_extractor.extract_all(user_query)
        
        # 3. Build Cypher query
        cypher_query, params = self.query_builder.build_query(intent, entities)
        
        # 4. Execute Cypher query
        cypher_results = self.kg.execute_query(cypher_query, params)
        
        # 5. Get semantic results if beneficial
        semantic_results = None
        use_semantic = self._should_use_semantic(intent, entities, user_query)
        
        if use_semantic:
            semantic_results = self._get_semantic_results(user_query, intent)
        
        return {
            'intent': intent,
            'entities': entities,
            'cypher_query': cypher_query,
            'cypher_params': params,
            'cypher_results': cypher_results,
            'semantic_results': semantic_results,
            'used_semantic': use_semantic
        }
    
    def _should_use_semantic(self, intent, entities, query):
        """
        Decide if semantic search would be beneficial
        
        Args:
            intent: Classified intent
            entities: Extracted entities
            query: Original query
            
        Returns:
            Boolean indicating if semantic search should be used
        """
        # Always use semantic for exploratory/general questions
        if intent == 'general_question':
            return True
        
        # Use semantic for quality-related terms
        quality_terms = [
            'best', 'good', 'comfortable', 'premium', 'excellent',
            'worst', 'poor', 'bad', 'uncomfortable',
            'quick', 'fast', 'slow', 'efficient',
            'family', 'business', 'luxury', 'budget'
        ]
        
        if any(term in query.lower() for term in quality_terms):
            return True
        
        # Use semantic if few entities extracted (vague query)
        if not entities or len(entities) == 0:
            return True
        
        # Don't use semantic for very specific queries
        if entities.get('flight_numbers') or entities.get('threshold'):
            return False
        
        return intent in self.semantic_intents
    
    def _get_semantic_results(self, query, intent):
        """
        Get appropriate semantic results based on intent
        
        Args:
            query: User query
            intent: Classified intent
            
        Returns:
            Semantic search results
        """
        # For flight/delay related queries, search flights
        if intent in ['delay_analysis', 'flight_search', 'fleet_analysis']:
            return {
                'type': 'flights',
                'results': self.semantic.search_flights(query, top_k=5)
            }
        
        # For route/satisfaction queries, search routes
        elif intent in ['satisfaction_route', 'route_popularity', 'distance_analysis']:
            return {
                'type': 'routes',
                'results': self.semantic.search_routes(query, top_k=5)
            }
        
        # For passenger queries, search segments
        elif intent in ['passenger_analysis', 'class_comparison', 'food_quality']:
            return {
                'type': 'segments',
                'results': self.semantic.search_passenger_segments(query, top_k=5)
            }
        
        # For general questions, search everything
        else:
            return {
                'type': 'all',
                'results': self.semantic.search_all(query, top_k=3)
            }
    
    def format_results(self, retrieval_results):
        """
        Format hybrid results for display
        
        Args:
            retrieval_results: Results from retrieve()
            
        Returns:
            Formatted string
        """
        output = []
        output.append("\n" + "="*70)
        output.append(f"Query Intent: {retrieval_results['intent']}")
        output.append("="*70)
        
        # Show Cypher results
        output.append("\n📊 Cypher Query Results:")
        output.append("-" * 70)
        cypher_results = retrieval_results['cypher_results']
        
        if cypher_results:
            for i, result in enumerate(cypher_results[:5], 1):
                output.append(f"\n{i}. {result}")
        else:
            output.append("No results from Cypher query")
        
        # Show semantic results if available
        if retrieval_results['used_semantic'] and retrieval_results['semantic_results']:
            output.append("\n" + "="*70)
            output.append("🔍 Semantic Search Results:")
            output.append("-" * 70)
            
            semantic_data = retrieval_results['semantic_results']
            
            if semantic_data['type'] == 'all':
                # Show results from all types
                for node_type, results in semantic_data['results'].items():
                    if results:
                        output.append(f"\n{node_type.upper()}:")
                        for i, item in enumerate(results[:3], 1):
                            output.append(f"  {i}. {item['description']}")
                            output.append(f"     Similarity: {item['similarity']:.3f}")
            else:
                # Show results from specific type
                results = semantic_data['results']
                for i, item in enumerate(results, 1):
                    output.append(f"\n{i}. {item['description']}")
                    output.append(f"   Similarity: {item['similarity']:.3f}")
        
        output.append("\n" + "="*70 + "\n")
        return "\n".join(output)