# Airline RAG Project - Part 1: Baseline System

## ✅ Completed Components

This is the **baseline retrieval system** for the Airline GraphRAG project. It uses only Cypher queries to retrieve information from the Neo4j Knowledge Graph.

### What's Included:

1. **Neo4j Connector** (`src/kg_connector.py`)
   - Handles connection to Neo4j database
   - Executes Cypher queries
   - Returns structured results

2. **Intent Classifier** (`src/intent_classifier.py`)
   - Classifies user questions into 10 intents:
     - delay_analysis
     - satisfaction_analysis
     - route_analysis
     - flight_search
     - food_analysis
     - class_analysis
     - passenger_analysis
     - fleet_analysis
     - distance_analysis
     - general_question

3. **Entity Extractor** (`src/entity_extractor.py`)
   - Extracts airline-specific entities:
     - Airport codes (ORD, LAX, etc.)
     - Flight numbers
     - Passenger class (Economy, Business, First Class)
     - Loyalty levels (Gold, Silver, Platinum)
     - Generations (Millennial, Gen X, etc.)
     - Numeric thresholds (delays > 30 minutes)

4. **Cypher Query Builder** (`src/cypher_queries.py`)
   - **10 Different Query Templates** for various analyses:
     1. Delay Analysis - Flights with highest delays
     2. Satisfaction Analysis - Routes with best/worst satisfaction
     3. Route Analysis - Most popular routes
     4. Flight Search - Specific flight details
     5. Food Analysis - Food satisfaction by class
     6. Class Analysis - Performance by passenger class
     7. Passenger Analysis - By loyalty level/generation
     8. Fleet Analysis - Aircraft performance
     9. Distance Analysis - Long vs short haul
     10. Multi-leg Journey Analysis

5. **Baseline Retriever** (`src/baseline_retriever.py`)
   - Orchestrates all components
   - Pipeline: Query → Intent → Entities → Cypher → Results

---

## 🚀 Setup Instructions

### Step 1: Install Dependencies

```bash
cd airline_rag_project
pip install -r requirements.txt
```

### Step 2: Configure Neo4j Connection

Edit `src/kg_connector.py` and update your Neo4j credentials:

```python
self.uri = "neo4j://localhost:7687"
self.username = "neo4j"
self.password = "YOUR_PASSWORD_HERE"
```

Or pass them when initializing:

```python
retriever = BaselineRetriever(
    neo4j_uri="neo4j://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="your_password"
)
```

### Step 3: Make Sure Neo4j is Running

Ensure your Neo4j database from Milestone 2 is running with the Airline KG loaded.

---

## 🧪 Testing

### Test Individual Components:

```bash
# Test Neo4j connection
python src/kg_connector.py

# Test intent classifier
python src/intent_classifier.py

# Test entity extractor
python src/entity_extractor.py

# Test query builder
python src/cypher_queries.py

# Test full baseline system
python src/baseline_retriever.py
```

### Run Interactive Demo:

```bash
python demo_part1.py
```

---

## 📝 Sample Queries to Try

1. **Delay Analysis:**
   - "Which flights have delays greater than 30 minutes?"
   - "Show me the most delayed routes"

2. **Satisfaction Analysis:**
   - "Which routes have the highest satisfaction scores?"
   - "Show me poorly rated flights"

3. **Route Analysis:**
   - "What are the most popular routes?"
   - "Find flights from ORD to LAX"

4. **Class Analysis:**
   - "What is the food satisfaction in Economy class?"
   - "Compare satisfaction across all classes"

5. **Passenger Analysis:**
   - "Show satisfaction by loyalty level"
   - "How do Millennial passengers rate their experience?"

6. **Fleet Analysis:**
   - "Which aircraft have the best performance?"
   - "Show delays by aircraft type"

7. **Distance Analysis:**
   - "Compare long haul vs short haul satisfaction"
   - "Show performance by flight distance"

---

## 🏗️ Project Structure

```
airline_rag_project/
├── src/
│   ├── kg_connector.py          # Neo4j connection
│   ├── intent_classifier.py     # Intent classification
│   ├── entity_extractor.py      # Entity extraction
│   ├── cypher_queries.py        # 10 Cypher query templates
│   └── baseline_retriever.py    # Main retrieval system
├── demo_part1.py                # Interactive demo
├── requirements.txt             # Dependencies
└── README_PART1.md             # This file
```

---

## ✅ Part 1 Checklist

- [x] Project structure created
- [x] Neo4j connector implemented
- [x] Intent classifier (10 intents)
- [x] Entity extractor (airports, flights, classes, etc.)
- [x] 10 Cypher query templates
- [x] Baseline retriever system
- [x] Interactive demo
- [x] Documentation

---

## 🎯 What's Next?

**Part 2** will add:
- Embedding-based retrieval
- Semantic similarity search
- Comparison of 2 embedding models
- Hybrid retrieval (Cypher + Embeddings)

**Part 3** will add:
- LLM integration (HuggingFace)
- RAG pipeline
- Comparison of 3 LLMs
- Streamlit UI

---

## 🐛 Troubleshooting

### Connection Issues:
```python
# Test connection
from src.kg_connector import get_neo4j_connector
connector = get_neo4j_connector()
connector.test_connection()
```

### No Results Returned:
- Check if your Neo4j database has data
- Verify the schema matches Milestone 2 requirements
- Test with simpler queries first

### Import Errors:
```bash
# Make sure you're in the project directory
cd airline_rag_project

# Run with module syntax
python -m src.baseline_retriever
```

---

## 📚 Documentation

For detailed information about each component:

1. **Neo4j Connector:** See docstrings in `src/kg_connector.py`
2. **Intent Classification:** See `src/intent_classifier.py`
3. **Entity Extraction:** See `src/entity_extractor.py`
4. **Cypher Queries:** See `src/cypher_queries.py`
5. **Baseline System:** See `src/baseline_retriever.py`

---

## 🎉 Success Criteria

Part 1 is complete when:
- ✅ All components run without errors
- ✅ Intent classifier correctly identifies query types
- ✅ Entity extractor finds relevant entities
- ✅ Cypher queries return relevant results
- ✅ Demo runs interactively
- ✅ At least 10 different queries work correctly

---

**Ready for Part 2!** 🚀
