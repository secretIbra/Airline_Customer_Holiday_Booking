"""
Part 2: Embedding Module
Creates feature vector embeddings for airline journey data
"""

from sentence_transformers import SentenceTransformer
import numpy as np


class JourneyEmbedder:
    """
    Creates embeddings for Journey nodes by converting numerical features to text
    """
    
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize embedding model
        
        Args:
            model_name: HuggingFace model name
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def journey_to_text(self, journey):
        """
        Convert journey node properties to descriptive text
        
        Args:
            journey: Dictionary with journey properties
            
        Returns:
            str: Text description of journey
        """
        # Extract properties
        food_score = journey.get('food_satisfaction_score', 0)
        delay = journey.get('arrival_delay_minutes', 0)
        miles = journey.get('actual_flown_miles', 0)
        legs = journey.get('number_of_legs', 1)
        passenger_class = journey.get('passenger_class', 'Unknown')
        
        # Create descriptive text
        # Describe delay
        if delay > 30:
            delay_desc = f"significantly delayed by {delay} minutes"
        elif delay > 0:
            delay_desc = f"slightly delayed by {delay} minutes"
        elif delay < -15:
            delay_desc = f"arrived early by {abs(delay)} minutes"
        else:
            delay_desc = "arrived on time"
        
        # Describe food satisfaction
        if food_score >= 4.5:
            food_desc = "excellent food quality"
        elif food_score >= 3.5:
            food_desc = "good food quality"
        elif food_score >= 2.5:
            food_desc = "average food quality"
        else:
            food_desc = "poor food quality"
        
        # Describe distance
        if miles > 1500:
            distance_desc = f"long haul flight of {miles} miles"
        elif miles > 500:
            distance_desc = f"medium distance flight of {miles} miles"
        else:
            distance_desc = f"short haul flight of {miles} miles"
        
        # Describe complexity
        if legs > 1:
            legs_desc = f"multi-leg journey with {legs} connections"
        else:
            legs_desc = "direct flight"
        
        # Combine into natural text
        text = f"""
        Airline journey in {passenger_class} class. 
        This was a {distance_desc} with {legs_desc}. 
        The flight {delay_desc}. 
        Passengers rated the {food_desc} with a score of {food_score} out of 5.
        """.strip()
        
        return text
    
    def embed_journeys(self, journeys):
        """
        Create embeddings for multiple journeys
        
        Args:
            journeys: List of journey dictionaries
            
        Returns:
            numpy.ndarray: Matrix of embeddings (n_journeys x embedding_dim)
        """
        texts = [self.journey_to_text(j) for j in journeys]
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings
    
    def embed_query(self, query_text):
        """
        Create embedding for a search query
        
        Args:
            query_text: User's question
            
        Returns:
            numpy.ndarray: Query embedding vector
        """
        embedding = self.model.encode([query_text], convert_to_numpy=True)
        return embedding[0]


def test_embedder():
    """Test the embedder with sample journeys"""
    print("="*70)
    print("TESTING JOURNEY EMBEDDER")
    print("="*70)
    
    # Sample journeys
    sample_journeys = [
        {
            'food_satisfaction_score': 5.0,
            'arrival_delay_minutes': -20,
            'actual_flown_miles': 2500,
            'number_of_legs': 1,
            'passenger_class': 'Business'
        },
        {
            'food_satisfaction_score': 2.0,
            'arrival_delay_minutes': 120,
            'actual_flown_miles': 400,
            'number_of_legs': 2,
            'passenger_class': 'Economy'
        },
        {
            'food_satisfaction_score': 4.0,
            'arrival_delay_minutes': 5,
            'actual_flown_miles': 1200,
            'number_of_legs': 1,
            'passenger_class': 'Economy'
        }
    ]
    
    # Initialize embedder
    embedder = JourneyEmbedder()
    
    # Convert to text
    print("\n" + "-"*70)
    print("Journey Text Descriptions:")
    print("-"*70)
    for i, journey in enumerate(sample_journeys, 1):
        text = embedder.journey_to_text(journey)
        print(f"\nJourney {i}:")
        print(text)
    
    # Create embeddings
    print("\n" + "-"*70)
    print("Creating Embeddings...")
    print("-"*70)
    embeddings = embedder.embed_journeys(sample_journeys)
    print(f"✓ Created embeddings shape: {embeddings.shape}")
    print(f"  (3 journeys × {embeddings.shape[1]} dimensions)")
    
    # Test query embedding
    print("\n" + "-"*70)
    print("Query Embedding:")
    print("-"*70)
    query = "Find flights with excellent food and minimal delays"
    query_emb = embedder.embed_query(query)
    print(f"Query: {query}")
    print(f"✓ Query embedding shape: {query_emb.shape}")
    
    # Calculate similarity
    print("\n" + "-"*70)
    print("Similarity Scores:")
    print("-"*70)
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity([query_emb], embeddings)[0]
    
    for i, sim in enumerate(similarities, 1):
        print(f"Journey {i} similarity: {sim:.4f}")
    
    best_match = np.argmax(similarities) + 1
    print(f"\n✓ Best match: Journey {best_match}")
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_embedder()
