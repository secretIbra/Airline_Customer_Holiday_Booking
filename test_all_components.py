#!/usr/bin/env python3
"""
Comprehensive Test Suite for Airline RAG Project
Tests all components individually
"""

import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_neo4j_connection():
    """Test 1: Neo4j Connection"""
    print("\n" + "="*70)
    print("TEST 1: Neo4j Connection")
    print("="*70)
    
    try:
        from src.kg_connector import Neo4jConnector
        
        kg = Neo4jConnector()
        kg.connect()
        
        # Test query
        result = kg.execute_query("MATCH (n) RETURN count(n) as total LIMIT 1")
        total = result[0]['total'] if result else 0
        
        print(f"✓ Connected successfully")
        print(f"✓ Total nodes in database: {total:,}")
        
        kg.close()
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_intent_classifier():
    """Test 2: Intent Classification"""
    print("\n" + "="*70)
    print("TEST 2: Intent Classifier")
    print("="*70)
    
    try:
        from src.intent_classifier import IntentClassifier
        
        classifier = IntentClassifier()
        
        test_cases = [
            ("Which flights have delays over 30 minutes?", "delay_analysis"),
            ("Find flights from ORD to LAX", "route_analysis"),
            ("Show me Economy class satisfaction", "food_analysis"),
            ("What is flight 1234?", "flight_search"),
            ("Find comfortable flights", "general_question"),
        ]
        
        passed = 0
        for query, expected in test_cases:
            intent = classifier.classify(query)
            status = "✓" if intent == expected else "✗"
            print(f"{status} '{query}'")
            print(f"  Expected: {expected}, Got: {intent}")
            if intent == expected:
                passed += 1
        
        print(f"\n✓ Passed {passed}/{len(test_cases)} tests")
        return passed == len(test_cases)
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_entity_extractor():
    """Test 3: Entity Extraction"""
    print("\n" + "="*70)
    print("TEST 3: Entity Extractor")
    print("="*70)
    
    try:
        from src.entity_extractor import EntityExtractor
        
        extractor = EntityExtractor()
        
        test_cases = [
            ("Flights from ORD to LAX", {'airports': ['ORD', 'LAX']}),
            ("Delays over 50 minutes", {'threshold': {'operator': 'greater_than', 'value': 50.0}}),
            ("Economy class passengers", {'passenger_class': 'economy'}),
            ("Flight 1234 details", {'flight_numbers': ['1234']}),
        ]
        
        passed = 0
        for query, expected_key in test_cases:
            entities = extractor.extract_all(query)
            key = list(expected_key.keys())[0]
            
            if key in entities:
                print(f"✓ '{query}'")
                print(f"  Found: {entities[key]}")
                passed += 1
            else:
                print(f"✗ '{query}'")
                print(f"  Expected key '{key}' not found")
                print(f"  Got: {entities}")
        
        print(f"\n✓ Passed {passed}/{len(test_cases)} tests")
        return passed == len(test_cases)
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_cypher_queries():
    """Test 4: Cypher Query Builder"""
    print("\n" + "="*70)
    print("TEST 4: Cypher Query Builder")
    print("="*70)
    
    try:
        from src.cypher_queries import CypherQueryBuilder
        
        builder = CypherQueryBuilder()
        
        test_cases = [
            ("delay_analysis", {}, "delay"),
            ("route_analysis", {'airports': ['ORD', 'LAX']}, "origin"),
            ("flight_search", {'flight_numbers': [42]}, "flight_number"),
        ]
        
        passed = 0
        for intent, entities, keyword in test_cases:
            query, params = builder.build_query(intent, entities)
            
            if keyword.lower() in query.lower():
                print(f"✓ Intent '{intent}' builds valid query")
                print(f"  Contains: '{keyword}'")
                passed += 1
            else:
                print(f"✗ Intent '{intent}' query missing '{keyword}'")
        
        print(f"\n✓ Passed {passed}/{len(test_cases)} tests")
        return passed == len(test_cases)
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_embeddings_exist():
    """Test 5: Embeddings in Database"""
    print("\n" + "="*70)
    print("TEST 5: Embeddings in Database")
    print("="*70)
    
    try:
        from src.kg_connector import Neo4jConnector
        
        kg = Neo4jConnector()
        kg.connect()
        
        # Check flights
        flight_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        RETURN count(f) as count, size(f.embedding) as dim, f.embedding_model as model
        LIMIT 1
        """
        result = kg.execute_query(flight_query)
        
        if result:
            print(f"✓ Flight embeddings: {result[0]['count']:,} nodes")
            print(f"  Dimension: {result[0]['dim']}")
            print(f"  Model: {result[0].get('model', 'Unknown')}")
        else:
            print("✗ No flight embeddings found")
            print("  Run: python scripts/generate_embeddings.py")
        
        # Check routes
        route_query = """
        MATCH (r:Route)
        WHERE r.embedding IS NOT NULL
        RETURN count(r) as count
        """
        result2 = kg.execute_query(route_query)
        
        if result2 and result2[0]['count'] > 0:
            print(f"✓ Route embeddings: {result2[0]['count']} nodes")
        else:
            print("⚠️  No route embeddings found")
        
        kg.close()
        return result is not None and result[0]['count'] > 0
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_semantic_search():
    """Test 6: Semantic Search"""
    print("\n" + "="*70)
    print("TEST 6: Semantic Search")
    print("="*70)
    
    try:
        from src.kg_connector import Neo4jConnector
        from src.semantic_search import SemanticSearch
        
        kg = Neo4jConnector()
        kg.connect()
        
        # Detect model
        detect_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        RETURN size(f.embedding) as dim
        LIMIT 1
        """
        result = kg.execute_query(detect_query)
        
        if not result:
            print("✗ No embeddings found")
            print("  Run: python scripts/generate_embeddings.py")
            kg.close()
            return False
        
        dim = result[0]['dim']
        model_name = 'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
        print(f"Using model: {model_name} ({dim} dimensions)")
        
        searcher = SemanticSearch(kg, model_name=model_name)
        
        # Test search
        results = searcher.search_flights("comfortable flights", top_k=3)
        
        if results and len(results) > 0:
            print(f"✓ Found {len(results)} similar flights")
            print(f"  Top result similarity: {results[0]['similarity']:.3f}")
            print(f"  Description: {results[0]['description'][:80]}...")
        else:
            print("✗ No search results")
        
        kg.close()
        return results is not None and len(results) > 0
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_hybrid_retriever():
    """Test 7: Hybrid Retriever"""
    print("\n" + "="*70)
    print("TEST 7: Hybrid Retriever")
    print("="*70)
    
    try:
        from src.kg_connector import Neo4jConnector
        from src.hybrid_retriever import HybridRetriever
        
        kg = Neo4jConnector()
        kg.connect()
        
        # Detect model
        detect_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        RETURN size(f.embedding) as dim
        LIMIT 1
        """
        result = kg.execute_query(detect_query)
        
        if not result:
            print("✗ No embeddings found")
            kg.close()
            return False
        
        dim = result[0]['dim']
        model_name = 'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
        
        retriever = HybridRetriever(kg, model_name=model_name)
        
        # Test query
        results = retriever.retrieve("Find comfortable flights")
        
        print(f"✓ Query executed successfully")
        print(f"  Intent: {results['intent']}")
        print(f"  Cypher results: {len(results['cypher_results'])}")
        print(f"  Used semantic: {results['used_semantic']}")
        
        if results['used_semantic'] and results['semantic_results']:
            sem_results = results['semantic_results']['results']
            print(f"  Semantic results: {len(sem_results)}")
        
        kg.close()
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_availability():
    """Test 8: Data Availability Check"""
    print("\n" + "="*70)
    print("TEST 8: Data Availability (ORD-LAX Route)")
    print("="*70)
    
    try:
        from src.kg_connector import Neo4jConnector
        
        kg = Neo4jConnector()
        kg.connect()
        
        # Check if ORD and LAX exist
        airport_query = """
        MATCH (a:Airport)
        WHERE a.station_code IN ['ORD', 'LAX']
        RETURN a.station_code as code
        """
        airports = kg.execute_query(airport_query)
        
        if len(airports) == 2:
            print(f"✓ Both ORD and LAX airports exist")
        else:
            print(f"✗ Missing airports: {[r['code'] for r in airports]}")
        
        # Check flights between ORD and LAX
        route_query = """
        MATCH (f:Flight)-[:DEPARTS_FROM]->(o:Airport {station_code: 'ORD'}),
              (f)-[:ARRIVES_AT]->(d:Airport {station_code: 'LAX'})
        RETURN count(f) as flight_count
        """
        result = kg.execute_query(route_query)
        
        if result and result[0]['flight_count'] > 0:
            print(f"✓ Found {result[0]['flight_count']} flights ORD→LAX")
        else:
            print(f"✗ No flights found ORD→LAX")
            
            # Check what routes DO exist
            all_routes = kg.execute_query("""
                MATCH (f:Flight)-[:DEPARTS_FROM]->(o:Airport),
                      (f)-[:ARRIVES_AT]->(d:Airport)
                RETURN DISTINCT o.station_code as origin, d.station_code as dest
                LIMIT 10
            """)
            print("  Sample routes that exist:")
            for r in all_routes[:5]:
                print(f"    {r['origin']}→{r['dest']}")
        
        kg.close()
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("AIRLINE RAG PROJECT - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("Neo4j Connection", test_neo4j_connection),
        ("Intent Classifier", test_intent_classifier),
        ("Entity Extractor", test_entity_extractor),
        ("Cypher Queries", test_cypher_queries),
        ("Embeddings Exist", test_embeddings_exist),
        ("Semantic Search", test_semantic_search),
        ("Hybrid Retriever", test_hybrid_retriever),
        ("Data Availability", test_data_availability),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n✗ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed_count = sum(1 for _, passed in results if passed)
    total = len(results)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    print(f"\n{passed_count}/{total} tests passed")
    print("="*70 + "\n")
    
    if passed_count == total:
        print("🎉 ALL TESTS PASSED!")
    else:
        print("⚠️  Some tests failed. Check output above for details.")

if __name__ == "__main__":
    main()
