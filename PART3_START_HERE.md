# Part 3: LLM Integration & UI - Complete Implementation Plan

## 🎯 What's Left to Do (Part 3)

Based on Milestone 3 requirements, here's what remains:

### ⏳ PENDING TASKS:

1. **LLM Integration** (3-4 hours)
2. **RAG Pipeline** (2-3 hours)  
3. **Compare 3 LLMs** (2 hours)
4. **Streamlit UI** (2-3 hours)
5. **Evaluation** (2 hours)

**Total: 11-14 hours**

---

## 🚀 LET'S START: Task 1 - LLM Integration

### Step 1: Choose Your LLM

**Recommended Options:**

| Model | Size | Speed | Quality | RAM Needed |
|-------|------|-------|---------|------------|
| **Flan-T5-base** | 250MB | Fast ⚡ | Good | 2GB ✓ Recommended |
| Flan-T5-large | 800MB | Medium | Better | 4GB |
| Llama-2-7B | 13GB | Slow | Best | 16GB |
| Mistral-7B | 13GB | Slow | Best | 16GB |

**For your laptop: Use Flan-T5-base** (fast, small, good enough)

---

### Step 2: Install Dependencies

```bash
pip install transformers torch streamlit --break-system-packages
```

---

### Step 3: Create LLM Handler

**File: `src/llm_handler.py`**

```python
"""
LLM Handler for generating natural language responses
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class LLMHandler:
    def __init__(self, model_name='google/flan-t5-base'):
        """
        Initialize LLM
        
        Args:
            model_name: HuggingFace model ID
        """
        print(f"Loading LLM: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        print(f"✓ LLM loaded successfully")
    
    def generate_response(self, prompt, max_length=512, temperature=0.7):
        """
        Generate response from prompt
        
        Args:
            prompt: Input prompt with context
            max_length: Maximum response length
            temperature: Sampling temperature (0.0-1.0)
            
        Returns:
            Generated text response
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            max_length=1024,
            truncation=True
        ).to(self.device)
        
        # Generate
        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            num_return_sequences=1
        )
        
        # Decode
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return response
    
    def format_context(self, retrieval_results):
        """
        Format retrieval results into context string
        
        Args:
            retrieval_results: Dict from hybrid retriever
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add Cypher results
        if retrieval_results.get('cypher_results'):
            context_parts.append("Database Results:")
            for i, result in enumerate(retrieval_results['cypher_results'][:3], 1):
                context_parts.append(f"{i}. {result}")
        
        # Add semantic results
        if retrieval_results.get('used_semantic') and retrieval_results.get('semantic_results'):
            sem_results = retrieval_results['semantic_results']
            
            if 'results' in sem_results:
                # Simple format (single category)
                context_parts.append("\nSimilar Items Found:")
                for item in sem_results['results'][:3]:
                    context_parts.append(f"- {item['description']} (similarity: {item['similarity']:.2f})")
            else:
                # Multi-category format
                for category, items in sem_results.items():
                    if category != 'results' and items:
                        context_parts.append(f"\nRelevant {category.title()}:")
                        for item in items[:2]:
                            context_parts.append(f"- {item['description']} (similarity: {item['similarity']:.2f})")
        
        return "\n".join(context_parts)
    
    def build_prompt(self, query, context):
        """
        Build prompt for LLM
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""You are an airline information assistant. Answer the user's question based on the provided database information.

Context from airline database:
{context}

User Question: {query}

Provide a clear, natural language answer based on the context above. If the context doesn't contain enough information, say so clearly.

Answer:"""
        
        return prompt


# Test function
def test_llm():
    """Test LLM handler"""
    print("\n" + "="*70)
    print("Testing LLM Handler")
    print("="*70 + "\n")
    
    handler = LLMHandler('google/flan-t5-base')
    
    # Test simple prompt
    test_prompt = "What is the capital of France?"
    print(f"Test prompt: {test_prompt}")
    response = handler.generate_response(test_prompt)
    print(f"Response: {response}\n")
    
    # Test with context
    mock_context = """Database Results:
1. {'flight': 42, 'aircraft': 'B777-300', 'avg_delay': -7.07}
2. {'flight': 19, 'aircraft': 'B777-200', 'avg_delay': 13.15}

Similar Items Found:
- Flight 2306 from ORX to SEX, typically on-time, good food (similarity: 0.46)"""
    
    test_query = "Which flights are most comfortable?"
    prompt = handler.build_prompt(test_query, mock_context)
    
    print(f"Test query: {test_query}")
    response = handler.generate_response(prompt)
    print(f"Response: {response}\n")
    
    print("✓ LLM handler test complete")


if __name__ == "__main__":
    test_llm()
```

**Test it:**
```bash
python src/llm_handler.py
```

**Expected Output:**
```
Loading LLM: google/flan-t5-base...
Using device: cpu
✓ LLM loaded successfully

Test prompt: What is the capital of France?
Response: Paris

Test query: Which flights are most comfortable?
Response: Flight 2306 from ORX to SEX is comfortable, typically on-time with good food.

✓ LLM handler test complete
```

---

### Step 4: Create RAG Pipeline

**File: `src/rag_pipeline.py`**

```python
"""
Complete RAG Pipeline: Retrieval → Generation
"""

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever
from src.llm_handler import LLMHandler

class RAGPipeline:
    def __init__(self, model_name='google/flan-t5-base', embedding_model='all-mpnet-base-v2'):
        """
        Initialize RAG pipeline
        
        Args:
            model_name: LLM model name
            embedding_model: Embedding model for retrieval
        """
        print("Initializing RAG Pipeline...")
        
        # Connect to Neo4j
        print("1/3: Connecting to Neo4j...")
        self.kg = Neo4jConnector()
        self.kg.connect()
        
        # Initialize hybrid retriever
        print("2/3: Loading hybrid retriever...")
        self.retriever = HybridRetriever(self.kg, model_name=embedding_model)
        
        # Initialize LLM
        print("3/3: Loading LLM...")
        self.llm = LLMHandler(model_name=model_name)
        
        print("✓ RAG Pipeline ready!\n")
    
    def query(self, user_question, verbose=False):
        """
        Process user query end-to-end
        
        Args:
            user_question: User's natural language question
            verbose: Print intermediate steps
            
        Returns:
            Dict with retrieval results and LLM response
        """
        if verbose:
            print(f"\nProcessing: {user_question}")
            print("-" * 70)
        
        # Step 1: Retrieve relevant information
        if verbose:
            print("\n[1/3] Retrieving information...")
        
        retrieval_results = self.retriever.retrieve(user_question)
        
        if verbose:
            print(f"  Intent: {retrieval_results['intent']}")
            print(f"  Cypher results: {len(retrieval_results['cypher_results'])}")
            print(f"  Used semantic: {retrieval_results['used_semantic']}")
        
        # Step 2: Format context
        if verbose:
            print("\n[2/3] Formatting context...")
        
        context = self.llm.format_context(retrieval_results)
        
        if verbose:
            print(f"  Context length: {len(context)} chars")
        
        # Step 3: Generate response
        if verbose:
            print("\n[3/3] Generating response...")
        
        prompt = self.llm.build_prompt(user_question, context)
        response = self.llm.generate_response(prompt)
        
        if verbose:
            print(f"  Response length: {len(response)} chars")
        
        return {
            'query': user_question,
            'intent': retrieval_results['intent'],
            'retrieval_results': retrieval_results,
            'context': context,
            'response': response
        }
    
    def close(self):
        """Close connections"""
        self.kg.close()


# Interactive demo
def demo():
    """Interactive RAG demo"""
    print("\n" + "="*70)
    print("Airline RAG System - Part 3: Complete Pipeline")
    print("="*70)
    print("\nThis combines:")
    print("  - Hybrid Retrieval (Cypher + Semantic)")
    print("  - LLM Generation (Flan-T5)")
    print("="*70 + "\n")
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    print("Example queries:")
    print("  1. Which flights have the most delays?")
    print("  2. Show me comfortable long-haul options")
    print("  3. What's the food quality in Economy class?")
    print("  4. Quick connections between major cities")
    print()
    
    try:
        while True:
            query = input("🔍 Your question (or 'quit'): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            # Process query
            result = pipeline.query(query, verbose=True)
            
            # Display response
            print("\n" + "="*70)
            print("🤖 ASSISTANT RESPONSE:")
            print("="*70)
            print(result['response'])
            print("="*70 + "\n")
    
    except KeyboardInterrupt:
        print("\n\nExiting...")
    finally:
        pipeline.close()


if __name__ == "__main__":
    demo()
```

**Test it:**
```bash
python src/rag_pipeline.py
```

---

### Step 5: Test End-to-End

**Try these queries:**

```
Query 1: "Which flights have the most delays?"

Expected Flow:
1. Retrieval: Finds top delayed flights (Flight 757: 880 min)
2. Context: Formats delay data
3. LLM: "Flight 757 has the most delays with 880 minutes..."

Query 2: "Show me comfortable flights"

Expected Flow:
1. Retrieval: Hybrid (Cypher + Semantic)
2. Context: Flights with good food, on-time
3. LLM: "Based on the data, Flight 2306 and Flight 530..."
```

---

## 📊 Next Steps After LLM Works

### Task 2: Compare 3 LLMs (Quick)

**File: `compare_llms.py`**

```python
from src.rag_pipeline import RAGPipeline
import time

models = [
    'google/flan-t5-base',
    'google/flan-t5-small',
    'google/flan-t5-large'
]

test_queries = [
    "Which flights have delays?",
    "Show me comfortable options",
    "What's the food quality?"
]

for model in models:
    print(f"\nTesting: {model}")
    pipeline = RAGPipeline(model_name=model)
    
    for query in test_queries:
        start = time.time()
        result = pipeline.query(query)
        elapsed = time.time() - start
        
        print(f"  {query[:30]}... | {elapsed:.2f}s | {len(result['response'])} chars")
    
    pipeline.close()
```

---

### Task 3: Streamlit UI

**File: `streamlit_app.py`**

```python
import streamlit as st
from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="Airline Assistant", page_icon="✈️")

st.title("✈️ Airline Knowledge Assistant")
st.markdown("Ask questions about flights, delays, routes, and more!")

# Initialize pipeline
@st.cache_resource
def load_pipeline():
    return RAGPipeline(model_name='google/flan-t5-base')

pipeline = load_pipeline()

# Chat interface
query = st.text_input("Your question:", placeholder="Which flights have the most delays?")

if st.button("Ask") and query:
    with st.spinner("Thinking..."):
        result = pipeline.query(query)
    
    # Display response
    st.markdown("### 🤖 Response:")
    st.success(result['response'])
    
    # Show details
    with st.expander("📊 Show retrieval details"):
        st.write(f"**Intent:** {result['intent']}")
        st.write(f"**Used semantic:** {result['retrieval_results']['used_semantic']}")
        st.write(f"**Cypher results:** {len(result['retrieval_results']['cypher_results'])}")
```

**Run it:**
```bash
streamlit run streamlit_app.py
```

---

## 🎯 Complete Implementation Checklist

### Phase 1: LLM Setup (2-3 hours)
- [ ] Install transformers, torch
- [ ] Create `src/llm_handler.py`
- [ ] Test LLM generation
- [ ] Create `src/rag_pipeline.py`
- [ ] Test end-to-end pipeline

### Phase 2: Comparison (1 hour)
- [ ] Create `compare_llms.py`
- [ ] Test 3 models
- [ ] Document results

### Phase 3: UI (2 hours)
- [ ] Create `streamlit_app.py`
- [ ] Add chat interface
- [ ] Add settings panel
- [ ] Test deployment

### Phase 4: Evaluation (1 hour)
- [ ] Create test queries
- [ ] Calculate metrics
- [ ] Generate report

---

## ⏱️ Timeline

**Day 1 (3-4 hours):**
- Morning: LLM handler (1 hour)
- Afternoon: RAG pipeline (2 hours)
- Test thoroughly (1 hour)

**Day 2 (3 hours):**
- Morning: Model comparison (1 hour)
- Afternoon: Streamlit UI (2 hours)

**Day 3 (1 hour):**
- Evaluation and documentation

---

## 🚀 START NOW: First Command

```bash
# Step 1: Install dependencies
pip install transformers torch streamlit --break-system-packages

# Step 2: Create LLM handler file
# (Copy the code from Step 3 above into src/llm_handler.py)

# Step 3: Test it
python src/llm_handler.py
```

**Expected first output:**
```
Loading LLM: google/flan-t5-base...
Downloading model... [may take 2-3 minutes first time]
✓ LLM loaded successfully

Test prompt: What is the capital of France?
Response: Paris
```

Once this works, you're ready for the RAG pipeline!
