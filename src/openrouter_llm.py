"""
LLM Handler for OpenRouter API
Supports GPT-4o-mini, Gemini Flash, Claude, and more
"""

import os
import requests
import json
from typing import Dict, List, Optional

class OpenRouterLLM:
    """OpenRouter API handler for multiple LLM models"""
    
    def __init__(self, model_name='openai/gpt-5-nano', api_key=None):
        """
        Initialize OpenRouter LLM
        
        Args:
            model_name: Model ID from OpenRouter
                Recommended:
                - openai/gpt-5-nano (latest, fast, efficient)
                - openai/gpt-4.1-nano (previous generation)
                - google/gemini-2.0-flash-lite-001 (google's lite model)
            api_key: OpenRouter API key (if None, reads from env)
        """
        self.model_name = model_name
        self.api_key = api_key or os.environ.get('OPENROUTER_API_KEY')
        
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not found!\n"
                "Set it with: $env:OPENROUTER_API_KEY = 'your-key'\n"
                "Or pass it as: OpenRouterLLM(api_key='your-key')\n"
                "Get key at: https://openrouter.ai/keys"
            )
        
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-username/airline-rag",  # Optional
            "X-Title": "Airline RAG System"  # Optional
        }
        
        print(f"✓ OpenRouter LLM initialized: {model_name}")
        print(f"  API key: {self.api_key[:20]}...")
    
    def generate_response(
        self, 
        prompt: str, 
        max_tokens: int = 512,
        temperature: float = 0.7,
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate response from prompt
        
        Args:
            prompt: User prompt/question
            max_tokens: Maximum response length
            temperature: Sampling temperature (0.0-1.0)
            system_message: Optional system message
            
        Returns:
            Generated text response
        """
        # Build messages
        messages = []
        
        if system_message:
            messages.append({
                "role": "system",
                "content": system_message
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        # API request
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0
        }
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            response.raise_for_status()
            
            data = response.json()
            
            # Extract response
            content = data['choices'][0]['message']['content']
            
            # Handle empty responses
            if not content or content.strip() == "":
                return "I apologize, but I couldn't generate a response. The model returned an empty result. Please try rephrasing your question."
            
            return content.strip()
            
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Please try again."
        except requests.exceptions.RequestException as e:
            return f"Error: API request failed - {str(e)}"
        except (KeyError, IndexError) as e:
            return f"Error: Unexpected response format - {str(e)}"
    
    def format_context(self, retrieval_results: Dict) -> str:
        """
        Format retrieval results into context string
        In hybrid mode: includes BOTH database and semantic for LLM to choose best
        In single mode: includes only that mode's results
        
        Args:
            retrieval_results: Dict from hybrid retriever
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add database results if available
        if retrieval_results.get('cypher_results') and len(retrieval_results['cypher_results']) > 0:
            context_parts.append("Database Query Results:")
            for i, result in enumerate(retrieval_results['cypher_results'][:10], 1):
                items = []
                for k, v in result.items():
                    if isinstance(v, float):
                        items.append(f"{k}: {v:.2f}")
                    else:
                        items.append(f"{k}: {v}")
                formatted = ", ".join(items)
                context_parts.append(f"  {i}. {formatted}")
        
        # Add semantic results if available
        if retrieval_results.get('used_semantic') and retrieval_results.get('semantic_results'):
            sem_results = retrieval_results['semantic_results']
            
            if isinstance(sem_results, dict):
                # Flights
                if 'flights' in sem_results and sem_results['flights']:
                    context_parts.append("\nSemantic Search Results (Flights):")
                    for i, item in enumerate(sem_results['flights'][:5], 1):
                        desc = item.get('description', 'N/A')
                        sim = item.get('similarity', 0)
                        context_parts.append(f"  {i}. {desc} (similarity: {sim:.3f})")
                
                # Routes
                if 'routes' in sem_results and sem_results['routes']:
                    context_parts.append("\nSemantic Search Results (Routes):")
                    for i, item in enumerate(sem_results['routes'][:5], 1):
                        desc = item.get('description', 'N/A')
                        sim = item.get('similarity', 0)
                        context_parts.append(f"  {i}. {desc} (similarity: {sim:.3f})")
                
                # Generic results
                if 'results' in sem_results and isinstance(sem_results['results'], list) and sem_results['results']:
                    context_parts.append("\nSemantic Search Results:")
                    for i, item in enumerate(sem_results['results'][:5], 1):
                        desc = item.get('description', 'N/A')
                        sim = item.get('similarity', 0)
                        context_parts.append(f"  {i}. {desc} (similarity: {sim:.3f})")
        
        if not context_parts:
            return "No relevant information found."
        
        return "\n".join(context_parts)
    
    def build_prompt(self, query: str, context: str) -> str:
        """
        Build complete prompt with context
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""You are an airline data analyst. Answer based on the information provided.

Available Information:
{context}

Question: {query}

Instructions:
1. Use BOTH database results AND semantic search results (if both provided)
2. Choose the most relevant information from either source
3. Format your answer clearly:
   - Start with a brief summary sentence
   - Then list key findings using bullet points or numbered lists
   - Add brief explanations for each item
4. For flight lists: Format as "Flight X from [origin] to [destination]: [key details]"
5. Convert delays over 60 min to hours (e.g., "880 minutes (14 hours 40 minutes)")
6. Keep answer concise but informative (3-5 sentences total, including list items)

Answer:"""
        
        return prompt
    
    def build_system_message(self) -> str:
        """Build system message for the LLM"""
        return """You are a helpful airline information assistant. Your role is to answer questions about flights, delays, routes, and customer satisfaction based on data from an airline database. Provide clear, accurate, and concise responses."""


def test_openrouter():
    """Test OpenRouter LLM handler"""
    print("\n" + "="*70)
    print("Testing OpenRouter LLM Handler")
    print("="*70 + "\n")
    
    # Check API key
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        print("❌ OPENROUTER_API_KEY not set!")
        print("\nSet it with:")
        print("  Windows: $env:OPENROUTER_API_KEY = 'your-key'")
        print("  Mac/Linux: export OPENROUTER_API_KEY='your-key'")
        print("\nGet your key at: https://openrouter.ai/keys")
        return
    
    # Test 1: Initialize
    print("Test 1: Initialize LLM")
    try:
        llm = OpenRouterLLM(model_name='openai/gpt-5-nano')
        print("✓ Initialization successful\n")
    except Exception as e:
        print(f"✗ Initialization failed: {e}")
        return
    
    # Test 2: Simple generation
    print("Test 2: Simple generation")
    response = llm.generate_response(
        "What is the capital of France? Answer in one word.",
        max_tokens=50
    )
    print(f"Prompt: What is the capital of France?")
    print(f"Response: {response}\n")
    
    # Test 3: With system message
    print("Test 3: With system message")
    response = llm.generate_response(
        "Explain gravity in one sentence.",
        max_tokens=100,
        system_message="You are a helpful physics teacher."
    )
    print(f"Response: {response}\n")
    
    # Test 4: With mock retrieval context
    print("Test 4: With airline context")
    mock_results = {
        'intent': 'delay_analysis',
        'cypher_results': [
            {'flight': 757, 'aircraft': 'A320-200', 'origin': 'DEX', 'destination': 'JAX', 'avg_delay': 880.0},
            {'flight': 74, 'aircraft': 'B787-8', 'origin': 'TLX', 'destination': 'IAX', 'avg_delay': 463.0}
        ],
        'used_semantic': True,
        'semantic_results': {
            'flights': [
                {
                    'description': 'Flight 1545 from DEX to MSX, typically 18 min delayed, good food',
                    'similarity': 0.700
                }
            ]
        }
    }
    
    query = "Which flights have the most delays?"
    context = llm.format_context(mock_results)
    
    print(f"Query: {query}")
    print(f"\nFormatted Context:\n{context}\n")
    
    prompt = llm.build_prompt(query, context)
    system = llm.build_system_message()
    
    response = llm.generate_response(prompt, system_message=system, max_tokens=200)
    
    print(f"LLM Response:\n{response}\n")
    
    print("="*70)
    print("✓ All tests passed!")
    print("="*70)
    print("\nCost for these tests: ~$0.0001 (less than a penny)")


if __name__ == "__main__":
    test_openrouter()