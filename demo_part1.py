"""
Demo Script for Part 1 - Baseline System
Simple interactive demo to test the baseline retrieval system
"""

from src.baseline_retriever import BaselineRetriever


def main():
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║         AIRLINE INSIGHTS - BASELINE RETRIEVER DEMO             ║
    ║                        Part 1 Demo                             ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize retriever
    print("Initializing system...")
    retriever = BaselineRetriever()
    
    print("\n✓ System ready!")
    print("\nSample questions you can ask:")
    print("  1. Which flights have the most delays?")
    print("  2. Show me satisfaction scores by route")
    print("  3. What is the food quality in Economy class?")
    print("  4. Find flights from ORD to LAX")
    print("  5. Which aircraft perform best?")
    print("  6. Show passenger analysis by loyalty level")
    print("  7. What are the most popular routes?")
    print("  8. Analyze long haul vs short haul flights")
    print("\nType 'quit' or 'exit' to stop\n")
    
    try:
        while True:
            # Get user input
            user_query = input("\n🔍 Your question: ").strip()
            
            if not user_query:
                continue
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            # Process query
            result = retriever.retrieve(user_query, verbose=True)
            
            # Display formatted results
            formatted = retriever.format_results(result)
            print(formatted)
            
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
