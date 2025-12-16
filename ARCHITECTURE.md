# Part 1 - System Architecture

## 🏗️ System Flow

```
User Query
    ↓
┌─────────────────────────────────────────────────────┐
│         BASELINE RETRIEVER                          │
│                                                     │
│  1. Intent Classification                          │
│     User Query → Intent (10 types)                 │
│                                                     │
│  2. Entity Extraction                              │
│     User Query → Entities (airports, flights, etc.)│
│                                                     │
│  3. Query Building                                 │
│     Intent + Entities → Cypher Query               │
│                                                     │
│  4. Graph Retrieval                                │
│     Execute Cypher → Neo4j Results                 │
│                                                     │
│  5. Result Packaging                               │
│     Results + Metadata → Structured Output         │
└─────────────────────────────────────────────────────┘
    ↓
Retrieved Context (JSON)
```

---

## 📦 Components

### 1. Intent Classifier
```
Input:  "Which flights from ORD have delays?"
Output: {
  intent: "delay_analysis",
  confidence: 0.85
}
```

### 2. Entity Extractor
```
Input:  "Which flights from ORD have delays?"
Output: {
  airports: ["ORD"],
  threshold: {operator: "greater_than", value: 0}
}
```

### 3. Query Builder
```
Input:  intent="delay_analysis", entities={airports: ["ORD"]}
Output: {
  query: "MATCH (j:Journey)-[:ON]->(f:Flight)...",
  parameters: {threshold: 0}
}
```

### 4. Neo4j Connector
```
Input:  Cypher query + parameters
Output: [
  {flight: "1234", origin: "ORD", avg_delay: 45.2},
  {flight: "5678", origin: "ORD", avg_delay: 38.5}
]
```

---

## 🔄 Interaction Flow

```
┌──────────────┐
│     USER     │
└──────┬───────┘
       │ asks question
       ↓
┌──────────────────────┐
│  Intent Classifier   │ ← "What intent is this?"
└──────┬───────────────┘
       │ delay_analysis
       ↓
┌──────────────────────┐
│  Entity Extractor    │ ← "What entities are mentioned?"
└──────┬───────────────┘
       │ {airports: ["ORD"], threshold: 30}
       ↓
┌──────────────────────┐
│  Query Builder       │ ← "Build appropriate Cypher query"
└──────┬───────────────┘
       │ MATCH (j:Journey)...
       ↓
┌──────────────────────┐
│  Neo4j Connector     │ ← "Execute query"
└──────┬───────────────┘
       │ [{flight: "1234", delay: 45}...]
       ↓
┌──────────────────────┐
│ Result Formatter     │ ← "Format for display"
└──────┬───────────────┘
       │
       ↓
   Structured Output
```

---

## 🎯 Design Principles

### 1. Modularity
Each component is independent and testable:
- `intent_classifier.py` - standalone
- `entity_extractor.py` - standalone  
- `cypher_queries.py` - standalone
- `kg_connector.py` - standalone

### 2. Extensibility
Easy to add new features:
- New intent? Add to `intent_keywords` dict
- New entity type? Add extraction method
- New query? Add to `query_templates` dict

### 3. Error Handling
Graceful failures at each step:
- Connection errors → informative messages
- No results → empty list, not crash
- Invalid query → caught exception

### 4. Verbosity Control
```python
# Verbose mode for debugging
result = retriever.retrieve(query, verbose=True)

# Silent mode for production
result = retriever.retrieve(query, verbose=False)
```

---

## 📊 Data Flow Example

### Query: "Which Economy flights have delays over 30 minutes?"

**Step 1 - Intent:**
```json
{
  "intent": "delay_analysis",
  "confidence": 0.75
}
```

**Step 2 - Entities:**
```json
{
  "passenger_class": "Economy",
  "threshold": {
    "operator": "greater_than",
    "value": 30
  }
}
```

**Step 3 - Cypher Query:**
```cypher
MATCH (j:Journey {passenger_class: "Economy"})-[:ON]->(f:Flight)
WHERE j.arrival_delay_minutes > 30
RETURN f.flight_number, AVG(j.arrival_delay_minutes) as avg_delay
ORDER BY avg_delay DESC
LIMIT 10
```

**Step 4 - Results:**
```json
[
  {"flight_number": "1234", "avg_delay": 67.5},
  {"flight_number": "5678", "avg_delay": 52.3},
  {"flight_number": "9012", "avg_delay": 45.8}
]
```

---

## 🔧 Customization Points

### Add New Intent
```python
# in intent_classifier.py
self.intent_keywords["your_new_intent"] = [
    "keyword1", "keyword2", "keyword3"
]
```

### Add New Entity Type
```python
# in entity_extractor.py
def extract_new_entity(self, query):
    # Your extraction logic
    return extracted_value
```

### Add New Query Template
```python
# in cypher_queries.py
def _build_your_new_query(self, entities):
    query = """
    MATCH (n:Node)
    WHERE condition
    RETURN properties
    """
    return query, parameters
```

---

## ✅ Testing Strategy

### Unit Tests (Individual Components)
```bash
python src/intent_classifier.py    # Test intent classification
python src/entity_extractor.py     # Test entity extraction
python src/cypher_queries.py       # Test query building
python src/kg_connector.py         # Test Neo4j connection
```

### Integration Test (Full Pipeline)
```bash
python src/baseline_retriever.py   # Test complete flow
```

### System Test (Real Usage)
```bash
python demo_part1.py              # Interactive testing
```

---

## 📈 Performance Considerations

### Current Approach (Part 1)
- **Deterministic**: Same query → same results
- **Fast**: Direct database queries
- **Accurate**: Returns only exact matches
- **Limited**: Can't handle semantic similarity

### Coming in Part 2
- **Semantic**: Understanding meaning, not just keywords
- **Flexible**: Handle similar queries differently  
- **Hybrid**: Combine exact + semantic matching

---

## 🎓 Key Learnings

1. **Rule-based systems** work well for structured queries
2. **Entity extraction** greatly improves query precision
3. **Modular design** makes testing and debugging easier
4. **Good error handling** improves user experience
5. **Graph databases** excel at relationship queries

---

## 🚀 Next: Part 2

Part 2 will extend this baseline by adding:

1. **Embeddings**: Convert text to vectors
2. **Semantic Search**: Find similar journeys/flights
3. **FAISS Index**: Fast similarity search
4. **Hybrid Retrieval**: Combine Cypher + Embeddings
5. **Model Comparison**: Test 2 different embedding models

The baseline you built is the foundation!
