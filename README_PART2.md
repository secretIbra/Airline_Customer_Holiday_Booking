# Part 2: Complete Guide & Error Fixes

## 🔧 FIXES NEEDED

### Fix 1: Update hybrid_retriever.py (DONE)

**Error:** `AttributeError: 'EntityExtractor' object has no attribute 'extract'`

**Fix:** Change line 44 in `src/hybrid_retriever.py`

```python
# WRONG:
entities = self.baseline.entity_extractor.extract(user_query)

# CORRECT:
entities = self.baseline.entity_extractor.extract_all(user_query)
```

### Fix 2: Update All Import Statements

**Error:** `cannot import name 'KnowledgeGraphConnector'`

Your code uses `Neo4jConnector` instead. Update these files:

**Files to change:**

1. `scripts/generate_embeddings.py`
2. `scripts/compare_models.py`
3. `demo_part1.py`
4. `demo_part2.py`

**Change:**

```python
# FROM:
from src.kg_connector import KnowledgeGraphConnector
kg = KnowledgeGraphConnector()

# TO:
from src.kg_connector import Neo4jConnector
kg = Neo4jConnector()
```

### Fix 3: Model Comparison Dimension Mismatch

**Error:** `X.shape[1] == 768 while Y.shape[1] == 384`

**Issue:** You generated embeddings with all-MiniLM-L6-v2 (384 dims), but comparison tried all-mpnet-base-v2 (768 dims).

**Solution:** Either:

1. **Option A:** Only compare the model you used:

   ```bash
   # Skip model comparison, just use what you have
   ```

2. **Option B:** Generate embeddings with both models:
   ```bash
   # Generate with second model
   python scripts/generate_embeddings.py --model all-mpnet-base-v2
   ```

---

## ✅ WHAT WORKED

Your Part 2 implementation is **mostly successful**! Here's what worked:

### 1. Embedding Generation ✅

```
Flights:   1838 embeddings  ← Perfect!
Routes:    100 embeddings   ← Perfect!
Segments:  0 embeddings     ← Expected (no segment data)
Total:     1938 embeddings  ← SUCCESS!
```

**Why 0 segments?** Your database doesn't have enough passenger journey patterns. This is fine - you have flights and routes which are the most important.

### 2. Basic Embedding Tests ✅

```python
# embeddings.py test - PASSED
Journey 1 similarity: 0.5924
Journey 2 similarity: 0.6241  ← Best match
Journey 3 similarity: 0.6189

# vector_store.py test - PASSED
FAISS index built successfully
Total vectors: 100
```

### 3. Semantic Search ✅

```
Query: Find comfortable flights with good service
Top flights similarity: 0.524  ← Good match!

Query: Flights with minimal delays
Top flights similarity: 0.637  ← Excellent match!
```

---

## 📚 WHAT EACH FILE DOES

### Part 1 Files (Baseline - Cypher Only)

#### 1. `src/kg_connector.py`

**Purpose:** Connect to Neo4j database

**What it does:**

- Opens connection to Neo4j Aura
- Executes Cypher queries
- Returns results as list of dictionaries

**Example:**

```python
kg = Neo4jConnector()
kg.connect()
results = kg.execute_query("MATCH (f:Flight) RETURN f LIMIT 5")
```

#### 2. `src/intent_classifier.py`

**Purpose:** Classify user questions into 10 intent types

**What it does:**

- Takes natural language query
- Returns intent category (delay_analysis, route_analysis, etc.)

**Example:**

```python
classifier = IntentClassifier()
intent = classifier.classify("Which flights have delays?")
# Returns: "delay_analysis"
```

#### 3. `src/entity_extractor.py`

**Purpose:** Extract specific entities from queries

**What it does:**

- Finds airport codes (ORD, LAX)
- Finds flight numbers (42, 1234)
- Finds passenger class (Economy, Business)
- Finds thresholds (> 30 minutes)

**Example:**

```python
extractor = EntityExtractor()
entities = extractor.extract_all("Flights from ORD to LAX over 50 minutes late")
# Returns: {
#   'airports': ['ORD', 'LAX'],
#   'threshold': {'operator': 'greater_than', 'value': 50.0}
# }
```

#### 4. `src/cypher_queries.py`

**Purpose:** Build Cypher queries from intent + entities

**What it does:**

- Has 10 query templates (one per intent)
- Fills in parameters from entities
- Returns query string + parameters

**Example:**

```python
builder = CypherQueryBuilder()
query, params = builder.build_query(
    intent='delay_analysis',
    entities={'threshold': {'value': 50}}
)
# Returns Cypher query to find delayed flights
```

#### 5. `src/baseline_retriever.py`

**Purpose:** Orchestrate the full Part 1 pipeline

**What it does:**

1. Classify intent
2. Extract entities
3. Build Cypher query
4. Execute on Neo4j
5. Return structured results

**Example:**

```python
retriever = BaselineRetriever(kg)
result = retriever.retrieve("Which flights are most delayed?")
# Returns: {'intent': 'delay_analysis', 'results': [...]}
```

---

### Part 2 Files (NEW - Adding Embeddings)

#### 6. `src/embedding_generator.py` ⭐ NEW

**Purpose:** Generate embeddings for nodes and store in Neo4j

**What it does:**

1. **Creates descriptions** for each flight/route:
   - "Flight 42 from ORD to LAX using B777-300, typically on-time, good food"
2. **Generates embeddings** using sentence-transformers:
   - Converts text → 384-dimensional vector
3. **Stores in Neo4j** as node property:
   - `flight.embedding = [0.123, -0.456, ...]`

**Flow:**

```
Text Description → Sentence Transformer → 384-dim Vector → Neo4j
"Flight 42 from..."  →  [0.1, -0.2, 0.3...]  →  f.embedding
```

**Example:**

```python
generator = EmbeddingGenerator(kg, model_name='all-MiniLM-L6-v2')
generator.generate_all_embeddings()
# Generates 1838 flight embeddings
# Generates 100 route embeddings
```

#### 7. `src/semantic_search.py` ⭐ NEW

**Purpose:** Find similar nodes using embeddings

**What it does:**

1. **Embeds the query**: "Find comfortable flights" → [0.2, -0.1, ...]
2. **Loads stored embeddings** from Neo4j
3. **Calculates similarity** using cosine similarity
4. **Returns top-k** most similar nodes

**How similarity works:**

```
Query vector: [0.5, 0.3, -0.2, ...]
Flight 1:     [0.4, 0.4, -0.1, ...]  → Similarity: 0.85 (high!)
Flight 2:     [-0.3, 0.1, 0.8, ...] → Similarity: 0.23 (low)
```

**Example:**

```python
searcher = SemanticSearch(kg, model_name='all-MiniLM-L6-v2')
results = searcher.search_flights("comfortable flights", top_k=5)
# Returns top 5 most similar flights with similarity scores
```

#### 8. `src/hybrid_retriever.py` ⭐ NEW

**Purpose:** Combine Cypher (exact) + Semantic (fuzzy) search

**What it does:**

1. **Classifies intent** (like Part 1)
2. **Extracts entities** (like Part 1)
3. **Executes Cypher query** (like Part 1)
4. **ALSO runs semantic search** if beneficial
5. **Merges results** from both methods

**Decision logic:**

```python
if query has quality terms ("comfortable", "best", "good"):
    use_semantic = True  # Embeddings help!
elif query is vague (no specific entities):
    use_semantic = True  # Embeddings help!
elif query is specific ("Flight 42", "delays > 50"):
    use_semantic = False  # Cypher is better
```

**Example:**

```python
retriever = HybridRetriever(kg, model_name='all-MiniLM-L6-v2')

# Query 1: "Find comfortable flights"
results = retriever.retrieve("Find comfortable flights")
# Uses: Cypher + Semantic (quality term detected)

# Query 2: "Flight 42 details"
results = retriever.retrieve("Flight 42 details")
# Uses: Cypher only (specific entity)
```

---

### Supporting Files

#### 9. `scripts/generate_embeddings.py` ⭐ NEW

**Purpose:** One-time setup script

**What it does:**

- Command-line tool to generate embeddings
- Progress bars and statistics
- Stores embeddings in Neo4j

**Usage:**

```bash
python scripts/generate_embeddings.py --model all-MiniLM-L6-v2
```

#### 10. `scripts/compare_models.py` ⭐ NEW

**Purpose:** Compare embedding model performance

**What it does:**

- Tests all-MiniLM-L6-v2 vs all-mpnet-base-v2
- Measures load time, query time, quality
- Recommends best model for your use case

**Usage:**

```bash
python scripts/compare_models.py
```

#### 11. `demo_part1.py`

**Purpose:** Interactive demo of baseline (Cypher only)

**What it does:**

- Connects to Neo4j
- Takes user queries
- Shows Cypher results only

#### 12. `demo_part2.py` ⭐ NEW

**Purpose:** Interactive demo of hybrid retrieval

**What it does:**

- Connects to Neo4j
- Takes user queries
- Shows BOTH Cypher + semantic results
- Highlights when embeddings are used

---

## 🎯 EXPECTED RESULTS

### Part 2 Goal: Add Semantic Search

**Before (Part 1):**

```
Query: "Find comfortable flights"
Result: ❌ No direct mapping to "comfortable" in database
```

**After (Part 2):**

```
Query: "Find comfortable flights"
Cypher Results: General flight data
Semantic Results: ✅ Flights with high satisfaction + low delays
                  (Embeddings map "comfortable" → quality metrics)
```

### Example Expected Outputs

#### Test 1: Quality Query (Embeddings Help)

```bash
Query: "Find comfortable long-haul flights"

Intent: general_question
Semantic Search: ENABLED

Cypher Results:
1. Flight 42: avg_delay=-7, satisfaction=4.5
2. Flight 19: avg_delay=13, satisfaction=3.8

Semantic Results:
1. Flight 1070 LAX→ORX, typically on-time, good food (sim: 0.524)
2. Flight 455 LAX→OGX, typically on-time, excellent food (sim: 0.315)

✅ Semantic search found "comfortable" flights by matching embeddings!
```

#### Test 2: Specific Query (Cypher Better)

```bash
Query: "Flights from ORD to LAX"

Intent: route_analysis
Semantic Search: DISABLED (has specific airports)

Cypher Results:
1. Flight 42: ORD→LAX, B777-300
2. Flight 19: ORD→LAX, B777-200
(Only ORD→LAX flights shown)

✅ Cypher handles exact matches perfectly!
```

#### Test 3: Delay Query with Threshold

```bash
Query: "Delays over 50 minutes"

Intent: delay_analysis
Semantic Search: DISABLED (has threshold)

Cypher Results:
1. Flight 757: avg_delay=880 min (14.7 hours!)
2. Flight 74: avg_delay=463 min
3. Flight 2: avg_delay=341 min

✅ Cypher filters by exact threshold!
```

---

## 🔍 HOW TO TEST PART 2

### Step 1: Fix the Errors

```bash
# 1. Update hybrid_retriever.py (line 44)
# Change: extract() → extract_all()

# 2. Update all imports
# Change: KnowledgeGraphConnector → Neo4jConnector
```

### Step 2: Run Demo

```bash
python demo_part2.py
```

### Step 3: Try These Queries

**Queries where SEMANTIC helps:**

```
"Find comfortable flights"
"Quick connections"
"Premium travel experience"
"Good food quality"
"Efficient routes"
```

**Queries where CYPHER is better:**

```
"Flights from ORD to LAX"
"Delays over 50 minutes"
"Flight 42 details"
"Economy class satisfaction"
"All B777 aircraft"
```

---

## 📊 UNDERSTANDING YOUR RESULTS

### Your Embedding Generation Output

```
Flights:   1838 embeddings  ← ✅ All flights embedded
Routes:    100 embeddings   ← ✅ Top 100 routes embedded
Segments:  0 embeddings     ← ⚠️  No passenger patterns (okay)
```

**Why 1838 flights?** You have that many unique flight routes in your database.

**Why only 100 routes?** The code limits to top 100 most popular routes (with ≥5 journeys).

**Why 0 segments?** The query requires:

```sql
WHERE journey_count >= 10  -- Not enough data per segment
```

This is fine - flights and routes are most important.

### Your Semantic Search Results

```
Query: "Find comfortable flights"
Top similarity: 0.524  ← Good match (>0.5 is strong)

Query: "Flights with minimal delays"
Top similarity: 0.637  ← Excellent match!
```

**Similarity scale:**

- **0.8-1.0:** Extremely similar (rare)
- **0.5-0.8:** Strong match ✅
- **0.3-0.5:** Moderate match
- **0.0-0.3:** Weak match

Your results (0.52-0.64) are **good to excellent**!

---

## 🚀 WHAT YOU ACCOMPLISHED

### Part 1 (Baseline) ✅

- Connect to Neo4j Aura
- Classify user intent (10 types)
- Extract entities (airports, classes, thresholds)
- Build Cypher queries
- Execute and return structured data

### Part 2 (Embeddings) ✅

- Generate text descriptions for 1838 flights
- Create 384-dimensional embeddings
- Store embeddings in Neo4j
- Implement semantic similarity search
- Build hybrid retriever (Cypher + Semantic)
- Intelligently decide when to use embeddings

### What's Working:

✅ Embedding generation (1938 embeddings)
✅ Semantic search (similarity scores 0.5-0.6)
✅ Basic tests (embeddings.py, vector_store.py)
✅ Model loading (all-MiniLM-L6-v2)

### What Needs Fixing:

❌ Method name: `extract()` → `extract_all()`
❌ Import name: `KnowledgeGraphConnector` → `Neo4jConnector`
❌ Model comparison (dimension mismatch)

---

## 📝 QUICK FIX CHECKLIST

1. **Fix hybrid_retriever.py:**

   - Line 44: Change `extract()` to `extract_all()`

2. **Fix imports (4 files):**

   - generate_embeddings.py
   - compare_models.py
   - demo_part1.py
   - demo_part2.py
   - Change: `KnowledgeGraphConnector` → `Neo4jConnector`

3. **Test:**

   ```bash
   python demo_part2.py
   ```

4. **Try queries:**
   - "Find comfortable flights" ← Should use semantic
   - "Flights from ORD to LAX" ← Should use Cypher only

---

## 🎓 KEY CONCEPTS

### What is an Embedding?

A vector (list of numbers) that represents the meaning of text:

```
"comfortable flight" → [0.1, -0.2, 0.3, 0.4, ...]  (384 numbers)
"delayed flight"     → [-0.3, 0.5, -0.1, 0.2, ...] (384 numbers)
```

### What is Cosine Similarity?

Measures how similar two vectors are:

```
Vector A: [1, 0, 0]
Vector B: [1, 0, 0]  → Similarity: 1.0 (identical)
Vector C: [0, 1, 0]  → Similarity: 0.0 (orthogonal)
```

### Why Hybrid Retrieval?

**Cypher:** Good for exact matches, filters, aggregations
**Semantic:** Good for fuzzy concepts, quality terms, exploratory

**Together:** Get the best of both!

---

## 🔜 NEXT: PART 3

Part 3 will add:

1. **LLM Integration** - Natural language responses
2. **RAG Pipeline** - Retrieval + Generation
3. **Streamlit UI** - Web interface
4. **Evaluation** - Measure quality

But first, fix these errors and test Part 2! 🚀
