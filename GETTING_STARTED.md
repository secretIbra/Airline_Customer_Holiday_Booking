# 🚀 Getting Started with Part 1

## Quick Start (5 Minutes)

### 1. Update Neo4j Credentials
Open `src/kg_connector.py` and update lines 10-12:

```python
self.uri = "neo4j://localhost:7687"      # Your Neo4j URI
self.username = "neo4j"                   # Your username
self.password = "YOUR_ACTUAL_PASSWORD"    # Your password
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Test the System
```bash
python test_part1.py
```

You should see:
```
✓ Connected to Neo4j
✓ Test query successful
✓ All components loaded successfully!
```

### 4. Run the Demo
```bash
python demo_part1.py
```

Try these questions:
- "Which flights have the most delays?"
- "Show me the most popular routes"
- "What is the food satisfaction in Economy class?"

---

## Detailed Setup

### Prerequisites
- Python 3.8+
- Neo4j 5.x running locally
- Your Milestone 2 Airline KG loaded in Neo4j

### Installation Steps

**Step 1: Navigate to project**
```bash
cd airline_rag_project
```

**Step 2: Create virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Step 3: Install packages**
```bash
pip install -r requirements.txt
```

**Step 4: Configure Neo4j**

Option A - Edit source file:
```python
# In src/kg_connector.py
self.password = "your_actual_password"
```

Option B - Pass as parameter:
```python
retriever = BaselineRetriever(
    neo4j_password="your_password"
)
```

**Step 5: Verify Neo4j is running**
```bash
# Should show Neo4j is running
neo4j status
```

---

## Testing Each Component

### Test 1: Intent Classifier
```bash
python src/intent_classifier.py
```
**Expected:** Classifications for 6 sample queries

### Test 2: Entity Extractor
```bash
python src/entity_extractor.py
```
**Expected:** Extracted entities from 6 sample queries

### Test 3: Query Builder
```bash
python src/cypher_queries.py
```
**Expected:** 10 generated Cypher queries with parameters

### Test 4: Neo4j Connection
```bash
python src/kg_connector.py
```
**Expected:** 
```
✓ Connected to Neo4j successfully
✓ Connection test successful
```

### Test 5: Full System
```bash
python src/baseline_retriever.py
```
**Expected:** Retrieval results for 8 test queries

---

## Using the System Programmatically

### Simple Usage
```python
from src import BaselineRetriever

# Initialize
retriever = BaselineRetriever()

# Ask question
result = retriever.retrieve("Which flights have delays?")

# Print results
print(f"Found {result['result_count']} results")
print(f"Intent: {result['intent']}")
print(f"Entities: {result['entities']}")

for record in result['results'][:5]:
    print(record)

# Cleanup
retriever.close()
```

### Advanced Usage
```python
from src import (
    IntentClassifier,
    EntityExtractor,
    CypherQueryBuilder,
    Neo4jConnector
)

# Individual components
classifier = IntentClassifier()
extractor = EntityExtractor()
builder = CypherQueryBuilder()
connector = Neo4jConnector()

# Step by step
query = "Which Economy flights are delayed?"

intent, conf = classifier.get_intent_with_confidence(query)
entities = extractor.extract_all(query)
cypher, params = builder.build_query(intent, entities)

connector.connect()
results = connector.execute_query(cypher, params)
connector.close()

print(f"Results: {results}")
```

---

## Troubleshooting

### ❌ "Connection refused"
**Problem:** Can't connect to Neo4j

**Solutions:**
1. Check if Neo4j is running: `neo4j status`
2. Start Neo4j: `neo4j start`
3. Verify URI is correct (default: `neo4j://localhost:7687`)
4. Check firewall settings

### ❌ "Authentication failed"
**Problem:** Wrong credentials

**Solutions:**
1. Verify username/password in Neo4j Desktop
2. Default username is usually `neo4j`
3. Reset password if needed in Neo4j Desktop

### ❌ "No results found"
**Problem:** Queries return empty results

**Solutions:**
1. Check if your KG has data: `MATCH (n) RETURN count(n)`
2. Verify schema matches Milestone 2 requirements
3. Try simpler queries first
4. Check node/relationship labels are correct

### ❌ "Module not found"
**Problem:** Import errors

**Solutions:**
1. Make sure you're in the project directory
2. Install requirements: `pip install -r requirements.txt`
3. Check Python version: `python --version` (need 3.8+)

### ❌ "Results don't match expected output"
**Problem:** Different results from verification queries

**Solutions:**
1. Your data might be different - that's okay!
2. Verification queries are examples, not requirements
3. Focus on whether queries execute, not exact results

---

## Sample Queries for Each Intent

### Delay Analysis
- "Which flights have delays greater than 30 minutes?"
- "Show me the most delayed routes"
- "Find flights with minimal delays"

### Satisfaction Analysis
- "Which routes have the highest satisfaction?"
- "Show me poorly rated flights"
- "What are the satisfaction scores by route?"

### Route Analysis
- "What are the most popular routes?"
- "Find flights from ORD to LAX"
- "Show me all routes from ORD"

### Flight Search
- "Find flight 1234"
- "Show me all flights"
- "What are the details for flight 5678?"

### Food Analysis
- "What is the food satisfaction in Economy class?"
- "Compare food quality across classes"
- "Show food ratings by route"

### Class Analysis
- "Compare Economy and Business class"
- "What class has best satisfaction?"
- "Show performance by passenger class"

### Passenger Analysis
- "Show satisfaction by loyalty level"
- "How do Gold members rate their experience?"
- "What do Millennial passengers think?"

### Fleet Analysis
- "Which aircraft perform best?"
- "Show delays by aircraft type"
- "What's the most reliable aircraft?"

### Distance Analysis
- "Compare long haul vs short haul"
- "Show satisfaction by flight distance"
- "What's better for long flights?"

### General Questions
- "Show multi-leg journey statistics"
- "What are the overall trends?"
- "Give me a general overview"

---

## What to Expect

### ✅ Should Work
- Intent classification for airline questions
- Entity extraction (airports, classes, numbers)
- Cypher query generation
- Neo4j query execution
- Structured result retrieval

### ⚠️ Limitations (Part 1)
- Only exact keyword matching (no semantic understanding)
- Limited to predefined intents
- Can't handle complex natural language
- No learning from feedback

### 🚀 Coming in Part 2
- Semantic similarity search
- Embedding-based retrieval
- Better handling of varied phrasings
- Hybrid approach (rules + embeddings)

---

## File Structure Reference

```
airline_rag_project/
├── src/                          # Source code
│   ├── __init__.py              # Package init
│   ├── kg_connector.py          # ← UPDATE PASSWORD HERE
│   ├── intent_classifier.py     # Intent classification
│   ├── entity_extractor.py      # Entity extraction
│   ├── cypher_queries.py        # Query templates
│   └── baseline_retriever.py    # Main system
├── demo_part1.py                # ← RUN THIS for demo
├── test_part1.py                # ← RUN THIS first
├── requirements.txt             # Dependencies
├── config.txt                   # Config template
└── README_PART1.md             # Full documentation
```

---

## Next Steps

1. ✅ Complete Part 1 testing
2. ✅ Verify all 10 query types work
3. ✅ Try at least 20 different questions
4. 🔜 Move to Part 2 (Embeddings)
5. 🔜 Then Part 3 (LLM + UI)

---

## Need Help?

**Check these files:**
- `README_PART1.md` - Full documentation
- `ARCHITECTURE.md` - System design
- `PART1_SUMMARY.md` - What was built

**Common Issues:**
- Neo4j connection → Check credentials
- No results → Verify KG has data
- Import errors → Install requirements

---

## Success Criteria

Part 1 is working correctly when:
- ✅ All test scripts run without errors
- ✅ Demo accepts your questions
- ✅ At least 5 different query types return results
- ✅ You understand the system flow

**You're ready for Part 2!** 🎉
