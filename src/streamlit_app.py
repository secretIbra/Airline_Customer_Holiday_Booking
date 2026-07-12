"""
Streamlit Web UI - ULTIMATE VERSION
Features:
- 5 retrieval modes (Baseline+MiniLM, Baseline+MPNet, Baseline Only, MiniLM Only, MPNet Only)
- Short, simple answers (2-3 sentences)
- Semantic results only in details section
- Clean design (no yellow)
"""

import streamlit as st
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent))

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever
from src.openrouter_llm import OpenRouterLLM
from src.semantic_search import SemanticSearch

# Page config
st.set_page_config(
    page_title="Airline Assistant",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Clean design
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        color: #000000;
        padding: 1.2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #2196f3;
        font-size: 1.1rem;
    }
    .assistant-message {
        background-color: #f5f5f5;
        color: #000000;
        padding: 1.2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #4caf50;
        font-size: 1.05rem;
        line-height: 1.6;
    }
    .results-section {
        background-color: #fafafa;
        color: #000000;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        border: 1px solid #e0e0e0;
    }
    .metric-box {
        background-color: #e8eaf6;
        color: #000000;
        padding: 0.8rem;
        border-radius: 5px;
        text-align: center;
        margin: 0.3rem;
    }
    .thinking-message {
        background-color: #f0f0f0;
        color: #000000;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #9e9e9e;
        font-style: italic;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'current_model' not in st.session_state:
    st.session_state.current_model = 'google/gemini-2.0-flash-lite-001'
if 'retrieval_mode' not in st.session_state:
    st.session_state.retrieval_mode = 'Baseline + MPNet'
if 'kg' not in st.session_state:
    st.session_state.kg = None
if 'retriever' not in st.session_state:
    st.session_state.retriever = None


def get_current_embedding_dimension():
    """Get current embedding dimension from database"""
    try:
        if st.session_state.kg is None:
            kg = Neo4jConnector()
            kg.connect()
            st.session_state.kg = kg
        
        detect_query = """
        MATCH (f:Flight)
        WHERE f.embedding IS NOT NULL
        RETURN size(f.embedding) as dim
        LIMIT 1
        """
        result = st.session_state.kg.execute_query(detect_query)
        if result:
            return result[0]['dim']
        return None
    except:
        return None


def regenerate_embeddings(model_name, progress_callback=None):
    """Regenerate embeddings with progress tracking"""
    try:
        if st.session_state.kg is None:
            kg = Neo4jConnector()
            kg.connect()
            st.session_state.kg = kg
        
        from sentence_transformers import SentenceTransformer
        embedding_model = SentenceTransformer(model_name)
        
        if progress_callback:
            progress_callback(0.1, "Fetching flights...")
        
        flights_query = """
        MATCH (f:Flight)
        RETURN f.flight_number as flight_number, 
               f.embedding_description as description
        """
        flights = st.session_state.kg.execute_query(flights_query)
        
        total = len(flights)
        for i, flight in enumerate(flights):
            if flight['description']:
                embedding = embedding_model.encode(flight['description']).tolist()
                
                update_query = """
                MATCH (f:Flight {flight_number: $flight_number})
                SET f.embedding = $embedding,
                    f.embedding_model = $model
                """
                st.session_state.kg.execute_query(update_query, {
                    'flight_number': flight['flight_number'],
                    'embedding': embedding,
                    'model': model_name
                })
                
                if progress_callback and i % 10 == 0:
                    progress = 0.1 + (i / total) * 0.6
                    progress_callback(progress, f"Processing flights: {i}/{total}")
        
        if progress_callback:
            progress_callback(0.7, "Fetching routes...")
        
        routes_query = """
        MATCH (r:Route)
        RETURN r.origin as origin, r.destination as destination,
               r.embedding_description as description
        """
        routes = st.session_state.kg.execute_query(routes_query)
        
        for i, route in enumerate(routes):
            if route['description']:
                embedding = embedding_model.encode(route['description']).tolist()
                
                update_query = """
                MATCH (r:Route {origin: $origin, destination: $destination})
                SET r.embedding = $embedding,
                    r.embedding_model = $model
                """
                st.session_state.kg.execute_query(update_query, {
                    'origin': route['origin'],
                    'destination': route['destination'],
                    'embedding': embedding,
                    'model': model_name
                })
                
                if progress_callback and i % 5 == 0:
                    progress = 0.7 + (i / len(routes)) * 0.3
                    progress_callback(progress, f"Processing routes: {i}/{len(routes)}")
        
        if progress_callback:
            progress_callback(1.0, "Complete!")
        
        return True, f"Generated embeddings for {len(flights)} flights and {len(routes)} routes"
        
    except Exception as e:
        return False, f"Error: {str(e)}"


def initialize_pipeline(model_name, retrieval_mode):
    """Initialize RAG pipeline with specified retrieval mode"""
    try:
        if st.session_state.kg is None:
            kg = Neo4jConnector()
            kg.connect()
            st.session_state.kg = kg
        
        # Determine embedding model from retrieval mode
        if 'MiniLM' in retrieval_mode:
            embedding_model = 'all-MiniLM-L6-v2'
        else:
            embedding_model = 'all-mpnet-base-v2'
        
        # Always reinitialize retriever to ensure semantic_search is available
        retriever = HybridRetriever(st.session_state.kg, model_name=embedding_model)
        
        # Ensure semantic_search is initialized
        if not hasattr(retriever, 'semantic_search') or retriever.semantic_search is None:
            from src.semantic_search import SemanticSearch
            retriever.semantic_search = SemanticSearch(st.session_state.kg, model_name=embedding_model)
        
        st.session_state.retriever = retriever
        
        # Initialize LLM
        llm = OpenRouterLLM(model_name=model_name)
        
        return st.session_state.kg, st.session_state.retriever, llm, True
    except Exception as e:
        st.error(f"Initialization error: {e}")
        return None, None, None, False


def process_query_with_mode(query, retriever, llm, mode):
    """Process query with specific retrieval mode"""
    try:
        # Get retrieval results based on mode
        if mode == "Baseline Only":
            # Only use Cypher queries
            retrieval_results = retriever.retrieve(query)
            # Clear semantic results
            retrieval_results['used_semantic'] = False
            retrieval_results['semantic_results'] = {}
        
        elif mode in ["MiniLM Only", "MPNet Only"]:
            # Only use semantic search
            # Access semantic_search from retriever properly
            if hasattr(retriever, 'semantic_search') and retriever.semantic_search:
                semantic_only = retriever.semantic_search.search_all(query, top_k=5)
            else:
                # Initialize semantic search if not available
                from src.semantic_search import SemanticSearch
                embedding_model = 'all-MiniLM-L6-v2' if 'MiniLM' in mode else 'all-mpnet-base-v2'
                semantic_search = SemanticSearch(retriever.kg, model_name=embedding_model)
                semantic_only = semantic_search.search_all(query, top_k=5)
            
            retrieval_results = {
                'intent': 'semantic_only',
                'cypher_results': [],
                'cypher_query': 'N/A (Semantic-only mode)',
                'used_semantic': True,
                'semantic_results': semantic_only
            }
        
        else:  # Hybrid modes
            # Use both baseline and semantic
            retrieval_results = retriever.retrieve(query)
        
        # Format context
        context = llm.format_context(retrieval_results)
        
        # Generate response
        prompt = llm.build_prompt(query, context)
        system_message = llm.build_system_message()
        response = llm.generate_response(
            prompt,
            max_tokens=600,  # Increased for organized lists
            temperature=0.7,
            system_message=system_message
        )
        
        return {
            'response': response,
            'intent': retrieval_results['intent'],
            'cypher_results': retrieval_results['cypher_results'],
            'cypher_query': retrieval_results.get('cypher_query', 'N/A'),
            'used_semantic': retrieval_results['used_semantic'],
            'semantic_results': retrieval_results.get('semantic_results', {}),
            'context': context,
            'retrieval_mode': mode,
            'error': None
        }
    except Exception as e:
        import traceback
        return {
            'response': f"Error: {str(e)}",
            'intent': 'error',
            'cypher_results': [],
            'cypher_query': 'N/A',
            'used_semantic': False,
            'semantic_results': {},
            'context': '',
            'retrieval_mode': mode,
            'error': traceback.format_exc()
        }


# Sidebar
with st.sidebar:
    st.image("https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/2708.png", width=80)
    st.title("⚙️ Settings")
    
    # Detect current dimension
    current_dim = get_current_embedding_dimension()
    
    st.markdown("---")
    
    # LLM Model selection
    st.subheader("🤖 LLM Model")
    
    llm_model_options = {
        'Gemini 2.0 Flash Lite': 'google/gemini-2.0-flash-lite-001',
        'GPT-4.1 Nano': 'openai/gpt-4.1-nano',
        'Llama 3.1 8B': 'meta-llama/llama-3.1-8b-instruct'
    }
    
    current_llm_name = [k for k, v in llm_model_options.items() if v == st.session_state.current_model]
    current_llm_index = list(llm_model_options.keys()).index(current_llm_name[0]) if current_llm_name else 0
    
    selected_llm_name = st.selectbox(
        "Select LLM",
        options=list(llm_model_options.keys()),
        index=current_llm_index,
        key='llm_selector'
    )
    
    new_llm_id = llm_model_options[selected_llm_name]
    
    if new_llm_id != st.session_state.current_model:
        st.session_state.current_model = new_llm_id
        st.success(f"✓ Switched to {selected_llm_name}")
        st.rerun()
    
    st.markdown("---")
    
    # RETRIEVAL MODE SELECTION (5 options)
    st.subheader("🔍 Retrieval Mode")
    
    retrieval_options = [
        'Baseline + MPNet',
        'Baseline + MiniLM',
        'Baseline Only',
        'MPNet Only',
        'MiniLM Only'
    ]
    
    current_mode_index = retrieval_options.index(st.session_state.retrieval_mode) if st.session_state.retrieval_mode in retrieval_options else 0
    
    selected_mode = st.selectbox(
        "Select Retrieval Strategy",
        options=retrieval_options,
        index=current_mode_index,
        key='retrieval_selector',
        help="""
        - Baseline + MPNet: Hybrid (768-dim embeddings)
        - Baseline + MiniLM: Hybrid (384-dim embeddings)
        - Baseline Only: Cypher queries only
        - MPNet Only: Semantic search only (768-dim)
        - MiniLM Only: Semantic search only (384-dim)
        """
    )
    
    # Check if embedding regeneration needed
    needs_regen = False
    if current_dim:
        if 'MiniLM' in selected_mode and current_dim != 384:
            needs_regen = True
            required_model = 'all-MiniLM-L6-v2'
            st.warning(f"⚠️ **Dimension Mismatch!**\n\nCurrent: {current_dim}-dim\nRequired: 384-dim")
        elif 'MPNet' in selected_mode and current_dim != 768:
            needs_regen = True
            required_model = 'all-mpnet-base-v2'
            st.warning(f"⚠️ **Dimension Mismatch!**\n\nCurrent: {current_dim}-dim\nRequired: 768-dim")
        
        if needs_regen:
            if st.button("🔄 Regenerate Embeddings", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(value, text):
                    progress_bar.progress(value)
                    status_text.text(text)
                
                with st.spinner("Regenerating..."):
                    success, message = regenerate_embeddings(required_model, update_progress)
                
                if success:
                    st.success(f"✅ {message}")
                    st.session_state.retrieval_mode = selected_mode
                    st.session_state.retriever = None
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(f"❌ {message}")
    
    if selected_mode != st.session_state.retrieval_mode and not needs_regen:
        st.session_state.retrieval_mode = selected_mode
        st.session_state.retriever = None
        st.success(f"✓ Switched to {selected_mode}")
        st.rerun()
    
    st.markdown("---")
    
    # Example queries
    st.subheader("💡 Example Queries")
    
    example_queries = [
        "Which flights have the most delays?",
        "Show me comfortable long-haul options",
        "What's the food quality in Economy?",
        "Best routes for customer experience?",
        "Quick connections between cities"
    ]
    
    for i, example in enumerate(example_queries):
        if st.button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.example_query = example
    
    st.markdown("---")
    
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown(f"""
    ### ℹ️ System Info
    **LLM:** {selected_llm_name}
    **Retrieval:** {st.session_state.retrieval_mode}
    **Dimension:** {current_dim or '?'}
    """)


# Main content
st.markdown('<div class="main-header">✈️ Airline Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Ask questions about flights, delays, routes, and customer experience</p>", unsafe_allow_html=True)

# Initialize pipeline
kg, retriever, llm, success = initialize_pipeline(st.session_state.current_model, st.session_state.retrieval_mode)
if not success:
    st.error("❌ Failed to initialize. Check your OpenRouter API key!")
    st.stop()

st.markdown("---")

# Display chat history
if st.session_state.messages:
    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(f'<div class="user-message">👤 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
        
        elif msg["role"] == "thinking":
            st.markdown(f'<div class="thinking-message">🤔 Thinking...</div>', unsafe_allow_html=True)
        
        elif msg["role"] == "assistant":
            # Simple answer
            st.markdown(f'<div class="assistant-message">🤖 <b>Assistant:</b><br><br>{msg["content"]}</div>', unsafe_allow_html=True)
            
            if "metadata" in msg:
                meta = msg["metadata"]
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f'<div class="metric-box"><b>Retrieval</b><br>{meta.get("retrieval_mode", "N/A")}</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="metric-box"><b>DB Results</b><br>{len(meta["cypher_results"])}</div>', unsafe_allow_html=True)
                with col3:
                    semantic_text = "Yes" if meta["used_semantic"] else "No"
                    st.markdown(f'<div class="metric-box"><b>Semantic</b><br>{semantic_text}</div>', unsafe_allow_html=True)
                
                # Database results
                st.markdown('<div class="results-section">', unsafe_allow_html=True)
                st.markdown("**📊 Database Results:**")
                if meta["cypher_results"]:
                    for i, result in enumerate(meta["cypher_results"], 1):
                        items = []
                        for k, v in result.items():
                            if isinstance(v, float):
                                items.append(f"{k}: {v:.2f}")
                            else:
                                items.append(f"{k}: {v}")
                        st.text(f"{i}. {', '.join(items)}")
                else:
                    st.text("No database results (semantic-only mode)")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Semantic results (details only)
                if meta["used_semantic"] and meta["semantic_results"]:
                    st.markdown('<div class="results-section">', unsafe_allow_html=True)
                    st.markdown("**🔍 Semantic Results (Details):**")
                    
                    sem_results = meta["semantic_results"]
                    has_results = False
                    
                    if isinstance(sem_results, dict):
                        if 'flights' in sem_results and sem_results['flights']:
                            st.markdown("*Flights:*")
                            for i, item in enumerate(sem_results['flights'][:5], 1):
                                desc = item.get('description', 'N/A')
                                sim = item.get('similarity', 0)
                                st.text(f"{i}. {desc} (similarity: {sim:.3f})")
                            has_results = True
                        
                        if 'routes' in sem_results and sem_results['routes']:
                            st.markdown("*Routes:*")
                            for i, item in enumerate(sem_results['routes'][:5], 1):
                                desc = item.get('description', 'N/A')
                                sim = item.get('similarity', 0)
                                st.text(f"{i}. {desc} (similarity: {sim:.3f})")
                            has_results = True
                        
                        if 'results' in sem_results and isinstance(sem_results['results'], list) and sem_results['results']:
                            for i, item in enumerate(sem_results['results'][:5], 1):
                                desc = item.get('description', 'N/A')
                                sim = item.get('similarity', 0)
                                st.text(f"{i}. {desc} (similarity: {sim:.3f})")
                            has_results = True
                    
                    if not has_results:
                        st.text("No semantic results")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Technical details
                with st.expander("🔧 Technical Details"):
                    st.markdown("**Cypher Query:**")
                    cypher = meta.get("cypher_query", "N/A")
                    st.code(cypher, language="cypher")
                    
                    st.markdown("**Context Sent to LLM:**")
                    st.code(meta["context"], language="text")
        
        st.markdown("---")

# Handle input
if hasattr(st.session_state, 'example_query'):
    query = st.session_state.example_query
    delattr(st.session_state, 'example_query')
else:
    query = st.chat_input("💬 Ask about flights, delays, routes, or customer experience...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.messages.append({"role": "thinking", "content": ""})
    st.rerun()

if st.session_state.messages and st.session_state.messages[-1]["role"] == "thinking":
    st.session_state.messages.pop()
    user_msg = st.session_state.messages[-1]
    query = user_msg["content"]
    
    result = process_query_with_mode(query, retriever, llm, st.session_state.retrieval_mode)
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": result['response'],
        "metadata": {
            "intent": result['intent'],
            "cypher_results": result['cypher_results'],
            "cypher_query": result['cypher_query'],
            "used_semantic": result['used_semantic'],
            "semantic_results": result['semantic_results'],
            "context": result['context'],
            "retrieval_mode": result['retrieval_mode']
        }
    })
    
    if result.get('error'):
        with st.expander("⚠️ Debug"):
            st.code(result['error'])
    
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem; padding: 1rem;'>
    ✈️ Powered by Neo4j • OpenRouter • Streamlit
</div>
""", unsafe_allow_html=True)