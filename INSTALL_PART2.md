# Part 2 Installation Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install sentence-transformers scikit-learn tqdm --break-system-packages
```

### 2. Generate Embeddings
```bash
cd /mnt/user-data/outputs/airline_rag_project
python scripts/generate_embeddings.py --model all-MiniLM-L6-v2
```

This will:
- Generate natural language descriptions for flights, routes, and passenger segments
- Create embeddings using sentence-transformers
- Store embeddings in Neo4j as node properties

### 3. Run Hybrid Demo
```bash
python demo_part2.py
```

## Alternative: Use Smaller Model

If disk space is limited:
```bash
# Use the smaller model (384 dimensions vs 768)
python scripts/generate_embeddings.py --model all-MiniLM-L6-v2
```

## Testing Semantic Search

### Test Queries That Benefit from Embeddings:
```
✓ "Find comfortable flights"
✓ "Quick connections"
✓ "Premium experience"
✓ "Good food quality"
✓ "Family-friendly options"
```

### Compare with Baseline:
```bash
# Exact match (Cypher is better)
Query: "Flights from ORD to LAX"
Cypher: Precise route filter
Semantic: May miss exact match

# Quality search (Embeddings are better)
Query: "Comfortable flights"
Cypher: No direct mapping
Semantic: Maps to low delays + high satisfaction
```

## Embedding Model Comparison

### Model 1: all-MiniLM-L6-v2
- **Dimensions:** 384
- **Speed:** Fast (~0.05s per query)
- **Size:** ~90MB
- **Use case:** Production, fast responses

### Model 2: all-mpnet-base-v2
- **Dimensions:** 768
- **Speed:** Slower (~0.15s per query)
- **Size:** ~420MB
- **Use case:** Higher quality, offline analysis

### Compare Models:
```bash
python scripts/compare_models.py
```

## Troubleshooting

### No embeddings found
```bash
# Generate embeddings first
python scripts/generate_embeddings.py
```

### Out of memory
```bash
# Use smaller batch size or model
export TOKENIZERS_PARALLELISM=false
python scripts/generate_embeddings.py --model all-MiniLM-L6-v2
```

### Neo4j connection error
```bash
# Check credentials in src/kg_connector.py
# Verify Neo4j Aura is running
```

## Architecture

### Node Embeddings Stored:
```
Flight nodes:
  - flight.embedding (list[float])
  - flight.embedding_description (string)
  - flight.embedding_model (string)

Route nodes:
  - route.embedding (list[float])
  - route.embedding_description (string)

PassengerSegment nodes:
  - segment.embedding (list[float])
  - segment.embedding_description (string)
```

### Hybrid Retrieval Logic:
```python
if query has quality terms ("best", "comfortable"):
    use_semantic = True
elif query is vague (no entities):
    use_semantic = True
elif query is specific (flight numbers, exact values):
    use_semantic = False
else:
    use_semantic = (intent in semantic_intents)
```

## Next Steps

After Part 2 works:
1. **Part 3:** Add LLM for natural language responses
2. **UI:** Build Streamlit interface
3. **Evaluation:** Compare retrieval methods
