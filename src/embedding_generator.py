"""
Embedding Generator for Airline Knowledge Graph
Generates embeddings for key nodes and stores them in Neo4j
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

class EmbeddingGenerator:
    def __init__(self, kg_connector, model_name='all-MiniLM-L6-v2'):
        """
        Initialize embedding generator
        
        Args:
            kg_connector: Neo4j connection handler
            model_name: HuggingFace model name
        """
        self.kg = kg_connector
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def generate_flight_descriptions(self):
        """Generate text descriptions for flights"""
        query = """
        MATCH (f:Flight)-[:DEPARTS_FROM]->(origin:Airport),
              (f)-[:ARRIVES_AT]->(dest:Airport)
        OPTIONAL MATCH (j:Journey)-[:ON]->(f)
        WITH f, origin, dest,
             AVG(j.arrival_delay_minutes) as avg_delay,
             AVG(j.food_satisfaction_score) as avg_food,
             COUNT(j) as journey_count
        WHERE journey_count > 0
        RETURN f.flight_number as flight_number,
               origin.station_code as origin,
               dest.station_code as destination,
               f.fleet_type_description as aircraft,
               avg_delay,
               avg_food,
               journey_count
        """
        
        results = self.kg.execute_query(query)
        descriptions = []
        
        for record in results:
            # Create natural language description
            delay_desc = "on-time" if record['avg_delay'] < 5 else \
                        f"{abs(record['avg_delay']):.0f} min {'early' if record['avg_delay'] < 0 else 'delayed'}"
            
            food_desc = "excellent" if record['avg_food'] > 4 else \
                       "good" if record['avg_food'] > 3 else \
                       "average" if record['avg_food'] > 2 else "poor"
            
            desc = (
                f"Flight {record['flight_number']} from {record['origin']} to {record['destination']} "
                f"using {record['aircraft']} aircraft. "
                f"Typically {delay_desc}, with {food_desc} food quality. "
                f"Based on {record['journey_count']} flights."
            )
            
            descriptions.append({
                'flight_number': record['flight_number'],
                'description': desc,
                'metadata': {
                    'origin': record['origin'],
                    'destination': record['destination'],
                    'aircraft': record['aircraft']
                }
            })
        
        return descriptions
    
    def generate_route_descriptions(self):
        """Generate text descriptions for routes"""
        query = """
        MATCH (f:Flight)-[:DEPARTS_FROM]->(origin:Airport),
              (f)-[:ARRIVES_AT]->(dest:Airport),
              (j:Journey)-[:ON]->(f)
        WITH origin.station_code as origin,
             dest.station_code as destination,
             AVG(j.arrival_delay_minutes) as avg_delay,
             AVG(j.overall_satisfaction_score) as avg_satisfaction,
             COUNT(j) as journey_count
        WHERE journey_count >= 5
        RETURN origin, destination, avg_delay, avg_satisfaction, journey_count
        ORDER BY journey_count DESC
        LIMIT 100
        """
        
        results = self.kg.execute_query(query)
        descriptions = []
        
        for record in results:
            delay_desc = "punctual" if abs(record['avg_delay']) < 10 else \
                        f"{abs(record['avg_delay']):.0f} min {'early' if record['avg_delay'] < 0 else 'late'}"
            
            sat_desc = "excellent" if record['avg_satisfaction'] > 4 else \
                      "good" if record['avg_satisfaction'] > 3 else \
                      "average" if record['avg_satisfaction'] > 2 else "poor"
            
            desc = (
                f"Route from {record['origin']} to {record['destination']} "
                f"with {sat_desc} customer satisfaction. "
                f"Flights are typically {delay_desc}. "
                f"Popular route with {record['journey_count']} flights."
            )
            
            descriptions.append({
                'route': f"{record['origin']}-{record['destination']}",
                'description': desc,
                'metadata': {
                    'origin': record['origin'],
                    'destination': record['destination']
                }
            })
        
        return descriptions
    
    def generate_passenger_segment_descriptions(self):
        """Generate descriptions for passenger segments"""
        query = """
        MATCH (p:Passenger)-[:BOOKED]->(j:Journey)
        WITH p.loyalty_status as loyalty,
             p.passenger_class as travel_class,
             AVG(j.overall_satisfaction_score) as avg_satisfaction,
             AVG(j.food_satisfaction_score) as avg_food,
             COUNT(j) as journey_count
        WHERE journey_count >= 10
        RETURN loyalty, travel_class, avg_satisfaction, avg_food, journey_count
        """
        
        results = self.kg.execute_query(query)
        descriptions = []
        
        for record in results:
            loyalty = record['loyalty'] or "Non-elite"
            
            sat_desc = "highly satisfied" if record['avg_satisfaction'] > 4 else \
                      "satisfied" if record['avg_satisfaction'] > 3 else \
                      "moderately satisfied" if record['avg_satisfaction'] > 2 else \
                      "dissatisfied"
            
            desc = (
                f"{loyalty} passengers in {record['travel_class']} class "
                f"are {sat_desc} with their experience. "
                f"Average satisfaction score {record['avg_satisfaction']:.1f}/5, "
                f"food quality {record['avg_food']:.1f}/5. "
                f"Represents {record['journey_count']} journeys."
            )
            
            descriptions.append({
                'segment': f"{loyalty}-{record['travel_class']}",
                'description': desc,
                'metadata': {
                    'loyalty': loyalty,
                    'class': record['travel_class']
                }
            })
        
        return descriptions
    
    def embed_texts(self, texts):
        """Generate embeddings for list of texts"""
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embeddings
    
    def store_flight_embeddings(self):
        """Generate and store embeddings for flights"""
        print("\n=== Generating Flight Embeddings ===")
        flight_data = self.generate_flight_descriptions()
        print(f"Generated descriptions for {len(flight_data)} flights")
        
        texts = [item['description'] for item in flight_data]
        embeddings = self.embed_texts(texts)
        
        print("Storing embeddings in Neo4j...")
        for item, embedding in tqdm(zip(flight_data, embeddings), total=len(flight_data)):
            query = """
            MATCH (f:Flight {flight_number: $flight_number})
            SET f.embedding = $embedding,
                f.embedding_description = $description,
                f.embedding_model = $model
            """
            self.kg.execute_query(query, {
                'flight_number': item['flight_number'],
                'embedding': embedding.tolist(),
                'description': item['description'],
                'model': self.model_name
            })
        
        print(f"✓ Stored embeddings for {len(flight_data)} flights")
        return len(flight_data)
    
    def store_route_embeddings(self):
        """Generate and store embeddings for routes"""
        print("\n=== Generating Route Embeddings ===")
        route_data = self.generate_route_descriptions()
        print(f"Generated descriptions for {len(route_data)} routes")
        
        texts = [item['description'] for item in route_data]
        embeddings = self.embed_texts(texts)
        
        print("Storing embeddings in Neo4j...")
        # Create Route nodes if they don't exist
        for item, embedding in tqdm(zip(route_data, embeddings), total=len(route_data)):
            query = """
            MERGE (r:Route {
                origin: $origin,
                destination: $destination
            })
            SET r.embedding = $embedding,
                r.embedding_description = $description,
                r.embedding_model = $model
            """
            self.kg.execute_query(query, {
                'origin': item['metadata']['origin'],
                'destination': item['metadata']['destination'],
                'embedding': embedding.tolist(),
                'description': item['description'],
                'model': self.model_name
            })
        
        print(f"✓ Stored embeddings for {len(route_data)} routes")
        return len(route_data)
    
    def store_segment_embeddings(self):
        """Generate and store embeddings for passenger segments"""
        print("\n=== Generating Passenger Segment Embeddings ===")
        segment_data = self.generate_passenger_segment_descriptions()
        print(f"Generated descriptions for {len(segment_data)} segments")
        
        texts = [item['description'] for item in segment_data]
        embeddings = self.embed_texts(texts)
        
        print("Storing embeddings in Neo4j...")
        for item, embedding in tqdm(zip(segment_data, embeddings), total=len(segment_data)):
            query = """
            MERGE (s:PassengerSegment {
                loyalty: $loyalty,
                travel_class: $class
            })
            SET s.embedding = $embedding,
                s.embedding_description = $description,
                s.embedding_model = $model
            """
            self.kg.execute_query(query, {
                'loyalty': item['metadata']['loyalty'],
                'class': item['metadata']['class'],
                'embedding': embedding.tolist(),
                'description': item['description'],
                'model': self.model_name
            })
        
        print(f"✓ Stored embeddings for {len(segment_data)} segments")
        return len(segment_data)
    
    def generate_all_embeddings(self):
        """Generate embeddings for all node types"""
        print(f"\n{'='*60}")
        print(f"Generating Embeddings with Model: {self.model_name}")
        print(f"Embedding Dimension: {self.embedding_dim}")
        print(f"{'='*60}")
        
        stats = {
            'flights': self.store_flight_embeddings(),
            'routes': self.store_route_embeddings(),
            'segments': self.store_segment_embeddings()
        }
        
        print(f"\n{'='*60}")
        print("✓ Embedding Generation Complete")
        print(f"{'='*60}")
        print(f"Flights:   {stats['flights']} embeddings")
        print(f"Routes:    {stats['routes']} embeddings")
        print(f"Segments:  {stats['segments']} embeddings")
        print(f"Total:     {sum(stats.values())} embeddings")
        print(f"{'='*60}\n")
        
        return stats
