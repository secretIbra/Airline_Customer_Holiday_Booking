"""
Test Script for Delay Query Fixes
Verifies that delay-related queries work correctly
"""

from src.intent_classifier import IntentClassifier
from src.entity_extractor import EntityExtractor
from src.cypher_queries import CypherQueryBuilder

print("="*70)
print("TESTING DELAY QUERY FIXES")
print("="*70)

classifier = IntentClassifier()
extractor = EntityExtractor()
builder = CypherQueryBuilder()

# Test cases
test_queries = [
    "Which flights have delays greater than 30 minutes?",
    "Which flights have the most delays?",
    "Show me the most delayed flights",
    "Find flights with delays over 50 minutes",
]

print("\n" + "="*70)
print("Intent Classification Tests")
print("="*70)

for query in test_queries:
    intent, confidence = classifier.get_intent_with_confidence(query)
    entities = extractor.extract_all(query)
    
    print(f"\nQuery: {query}")
    print(f"Intent: {intent} (confidence: {confidence:.2f})")
    print(f"Expected: delay_analysis")
    
    if intent == "delay_analysis":
        print("✓ CORRECT")
    else:
        print("✗ WRONG - Should be delay_analysis")
    
    print(f"Entities: {entities}")

print("\n" + "="*70)
print("Query Building Tests")
print("="*70)

# Test query 1: With threshold
query1 = "Which flights have delays greater than 30 minutes?"
intent1 = "delay_analysis"
entities1 = {'threshold': {'value': 30.0}}

cypher1, params1 = builder.build_query(intent1, entities1)

print(f"\nQuery: {query1}")
print(f"Cypher Query:\n{cypher1}")
print(f"Parameters: {params1}")
print("\nExpected: Should filter WHERE avg_delay > 30 and ORDER BY avg_delay DESC")

if "WHERE avg_delay > $threshold" in cypher1 and "ORDER BY avg_delay DESC" in cypher1:
    print("✓ CORRECT - Query filters and sorts properly")
else:
    print("✗ WRONG - Query missing filter or sort")

# Test query 2: Without threshold
query2 = "Which flights have the most delays?"
intent2 = "delay_analysis"
entities2 = {}

cypher2, params2 = builder.build_query(intent2, entities2)

print(f"\n\nQuery: {query2}")
print(f"Cypher Query:\n{cypher2}")
print(f"Parameters: {params2}")
print("\nExpected: Should ORDER BY avg_delay DESC, no threshold filter")

if "ORDER BY avg_delay DESC" in cypher2 and params2['threshold'] == 0:
    print("✓ CORRECT - Query sorts by delay")
else:
    print("✗ WRONG - Query not sorting properly")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("\nIf all tests show ✓ CORRECT, the fixes are working!")
print("\nNext: Run 'python demo_part1.py' and try:")
print('  - "Which flights have delays greater than 30 minutes?"')
print('  - "Which flights have the most delays?"')
print("\nExpected results:")
print("  - Intent: delay_analysis")
print("  - Results sorted by avg_delay DESC")
print("  - Only flights with delays > threshold shown")
print("="*70)
