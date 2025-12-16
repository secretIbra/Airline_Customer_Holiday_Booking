"""
Cypher Query Templates for Airline Knowledge Graph
Contains 10+ query templates for different airline analysis tasks
"""


class CypherQueryBuilder:
    """
    Builds Cypher queries based on intent and extracted entities
    """
    
    def __init__(self):
        self.query_templates = {
            "delay_analysis": self._build_delay_queries,
            "satisfaction_analysis": self._build_satisfaction_queries,
            "route_analysis": self._build_route_queries,
            "flight_search": self._build_flight_queries,
            "food_analysis": self._build_food_queries,
            "class_analysis": self._build_class_queries,
            "passenger_analysis": self._build_passenger_queries,
            "fleet_analysis": self._build_fleet_queries,
            "distance_analysis": self._build_distance_queries,
            "general_question": self._build_general_queries
        }
    
    # Query 1: Delay Analysis - Flights with highest delays
    def _build_delay_queries(self, entities):
        """Build queries for delay analysis"""
        threshold = 0
        if entities.get('threshold'):
            threshold = entities['threshold']['value']
        
        query = """
        MATCH (j:Journey)-[:ON]->(f:Flight)-[:DEPARTS_FROM]->(origin:Airport),
              (f)-[:ARRIVES_AT]->(dest:Airport)
        WHERE j.arrival_delay_minutes > $threshold
        WITH f, origin, dest, 
             AVG(j.arrival_delay_minutes) as avg_delay,
             COUNT(j) as journey_count
        WHERE avg_delay > $threshold
        RETURN f.flight_number as flight,
               f.fleet_type_description as aircraft,
               origin.station_code as origin,
               dest.station_code as destination,
               avg_delay,
               journey_count
        ORDER BY avg_delay DESC
        LIMIT 10
        """
        
        parameters = {'threshold': threshold}
        return query, parameters
    
    # Query 2: Satisfaction Analysis - Routes with best/worst satisfaction
    def _build_satisfaction_queries(self, entities):
        """Build queries for satisfaction analysis"""
        
        query = """
        MATCH (j:Journey)-[:ON]->(f:Flight)-[:DEPARTS_FROM]->(origin:Airport),
              (f)-[:ARRIVES_AT]->(dest:Airport)
        RETURN origin.station_code as origin,
               dest.station_code as destination,
               AVG(j.food_satisfaction_score) as avg_food_satisfaction,
               AVG(j.arrival_delay_minutes) as avg_delay,
               COUNT(j) as journey_count
        ORDER BY avg_food_satisfaction DESC, avg_delay ASC
        LIMIT 10
        """
        
        return query, {}
    
    # Query 3: Route Analysis - Most popular routes
    def _build_route_queries(self, entities):
        """Build queries for route analysis"""
        
        # If specific airports mentioned
        if entities.get('airports') and len(entities['airports']) >= 2:
            origin = entities['airports'][0]
            dest = entities['airports'][1]
            
            query = """
            MATCH (f:Flight)-[:DEPARTS_FROM]->(origin:Airport {station_code: $origin}),
                  (f)-[:ARRIVES_AT]->(dest:Airport {station_code: $dest}),
                  (j:Journey)-[:ON]->(f)
            RETURN f.flight_number as flight,
                   f.fleet_type_description as aircraft,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   COUNT(j) as journey_count
            ORDER BY journey_count DESC
            LIMIT 10
            """
            parameters = {'origin': origin, 'dest': dest}
        else:
            # General route popularity
            query = """
            MATCH (f:Flight)-[:DEPARTS_FROM]->(origin:Airport),
                  (f)-[:ARRIVES_AT]->(dest:Airport)
            RETURN origin.station_code as origin,
                   dest.station_code as destination,
                   COUNT(DISTINCT f) as flight_count
            ORDER BY flight_count DESC
            LIMIT 10
            """
            parameters = {}
        
        return query, parameters
    
    # Query 4: Flight Search - Specific flight details
    def _build_flight_queries(self, entities):
        """Build queries for flight search"""
        
        if entities.get('flight_numbers'):
            flight_num = entities['flight_numbers'][0]
            query = """
            MATCH (f:Flight {flight_number: $flight_number})
            MATCH (f)-[:DEPARTS_FROM]->(origin:Airport)
            MATCH (f)-[:ARRIVES_AT]->(dest:Airport)
            MATCH (j:Journey)-[:ON]->(f)
            RETURN f.flight_number as flight,
                   f.fleet_type_description as aircraft,
                   origin.station_code as origin,
                   dest.station_code as destination,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   COUNT(j) as total_journeys
            """
            parameters = {'flight_number': flight_num}
        elif entities.get('airports') and len(entities['airports']) >= 2:
            # If airports provided, filter by route
            origin = entities['airports'][0]
            dest = entities['airports'][1]
            query = """
            MATCH (f:Flight)-[:DEPARTS_FROM]->(origin:Airport {station_code: $origin}),
                  (f)-[:ARRIVES_AT]->(dest:Airport {station_code: $dest}),
                  (j:Journey)-[:ON]->(f)
            RETURN f.flight_number as flight,
                   f.fleet_type_description as aircraft,
                   origin.station_code as origin,
                   dest.station_code as destination,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   COUNT(j) as journey_count
            ORDER BY journey_count DESC
            LIMIT 10
            """
            parameters = {'origin': origin, 'dest': dest}
        else:
            # Show all flights summary
            query = """
            MATCH (f:Flight)
            MATCH (j:Journey)-[:ON]->(f)
            RETURN f.flight_number as flight,
                   f.fleet_type_description as aircraft,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   COUNT(j) as journey_count
            ORDER BY journey_count DESC
            LIMIT 10
            """
            parameters = {}
        
        return query, parameters
    
    # Query 5: Food Analysis - Food satisfaction by class
    def _build_food_queries(self, entities):
        """Build queries for food satisfaction analysis"""
        
        if entities.get('passenger_class'):
            passenger_class = entities['passenger_class']
            query = """
            MATCH (j:Journey {passenger_class: $class})-[:ON]->(f:Flight)
            MATCH (f)-[:DEPARTS_FROM]->(origin:Airport)
            MATCH (f)-[:ARRIVES_AT]->(dest:Airport)
            RETURN origin.station_code as origin,
                   dest.station_code as destination,
                   AVG(j.food_satisfaction_score) as avg_food_score,
                   COUNT(j) as journey_count
            ORDER BY avg_food_score DESC
            LIMIT 10
            """
            parameters = {'class': passenger_class}
        else:
            # Food satisfaction by all classes
            query = """
            MATCH (j:Journey)-[:ON]->(f:Flight)
            RETURN j.passenger_class as class,
                   AVG(j.food_satisfaction_score) as avg_food_score,
                   COUNT(j) as journey_count
            ORDER BY avg_food_score DESC
            """
            parameters = {}
        
        return query, parameters
    
    # Query 6: Class Analysis - Performance by passenger class
    def _build_class_queries(self, entities):
        """Build queries for class-based analysis"""
        
        query = """
        MATCH (j:Journey)-[:ON]->(f:Flight)
        RETURN j.passenger_class as class,
               AVG(j.food_satisfaction_score) as avg_food,
               AVG(j.arrival_delay_minutes) as avg_delay,
               AVG(j.actual_flown_miles) as avg_miles,
               COUNT(j) as journey_count
        ORDER BY avg_food DESC, avg_delay ASC
        """
        
        return query, {}
    
    # Query 7: Passenger Analysis - By loyalty level
    def _build_passenger_queries(self, entities):
        """Build queries for passenger analysis"""
        
        if entities.get('loyalty_level'):
            loyalty = entities['loyalty_level']
            query = """
            MATCH (p:Passenger {loyalty_program_level: $loyalty})-[:TOOK]->(j:Journey)
            RETURN p.loyalty_program_level as loyalty_level,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   AVG(j.actual_flown_miles) as avg_miles,
                   COUNT(j) as journey_count
            """
            parameters = {'loyalty': loyalty}
        elif entities.get('generation'):
            generation = entities['generation']
            query = """
            MATCH (p:Passenger {generation: $generation})-[:TOOK]->(j:Journey)
            RETURN p.generation as generation,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   AVG(j.arrival_delay_minutes) as avg_delay,
                   COUNT(j) as journey_count
            """
            parameters = {'generation': generation}
        else:
            # General passenger stats by loyalty
            query = """
            MATCH (p:Passenger)-[:TOOK]->(j:Journey)
            RETURN p.loyalty_program_level as loyalty_level,
                   COUNT(DISTINCT p) as passenger_count,
                   AVG(j.food_satisfaction_score) as avg_satisfaction,
                   AVG(j.actual_flown_miles) as avg_miles
            ORDER BY passenger_count DESC
            """
            parameters = {}
        
        return query, parameters
    
    # Query 8: Fleet Analysis - Aircraft performance
    def _build_fleet_queries(self, entities):
        """Build queries for fleet/aircraft analysis"""
        
        query = """
        MATCH (j:Journey)-[:ON]->(f:Flight)
        RETURN f.fleet_type_description as aircraft,
               AVG(j.arrival_delay_minutes) as avg_delay,
               AVG(j.food_satisfaction_score) as avg_satisfaction,
               COUNT(j) as journey_count
        ORDER BY journey_count DESC
        LIMIT 10
        """
        
        return query, {}
    
    # Query 9: Distance Analysis - Long vs short haul
    def _build_distance_queries(self, entities):
        """Build queries for distance-based analysis"""
        
        query = """
        MATCH (j:Journey)-[:ON]->(f:Flight)
        WITH j,
             CASE 
                WHEN j.actual_flown_miles < 500 THEN 'Short Haul (<500mi)'
                WHEN j.actual_flown_miles < 1500 THEN 'Medium Haul (500-1500mi)'
                ELSE 'Long Haul (>1500mi)'
             END as distance_category
        RETURN distance_category,
               AVG(j.food_satisfaction_score) as avg_food_score,
               AVG(j.arrival_delay_minutes) as avg_delay,
               COUNT(j) as journey_count
        ORDER BY journey_count DESC
        """
        
        return query, {}
    
    # Query 10: General - Multi-leg journey analysis
    def _build_general_queries(self, entities):
        """Build general queries"""
        
        query = """
        MATCH (j:Journey)
        WHERE j.number_of_legs > 1
        RETURN j.number_of_legs as leg_count,
               AVG(j.food_satisfaction_score) as avg_food,
               AVG(j.arrival_delay_minutes) as avg_delay,
               COUNT(j) as journey_count
        ORDER BY leg_count DESC
        """
        
        return query, {}
    
    def build_query(self, intent, entities):
        """
        Build a Cypher query based on intent and entities
        
        Args:
            intent (str): Classified intent
            entities (dict): Extracted entities
            
        Returns:
            tuple: (query_string, parameters)
        """
        builder_func = self.query_templates.get(intent, self._build_general_queries)
        return builder_func(entities)


def build_cypher_query(intent, entities):
    """Convenience function"""
    builder = CypherQueryBuilder()
    return builder.build_query(intent, entities)


if __name__ == "__main__":
    # Test query building
    builder = CypherQueryBuilder()
    
    test_cases = [
        ("delay_analysis", {'threshold': {'value': 30}}),
        ("satisfaction_analysis", {}),
        ("route_analysis", {'airports': ['ORD', 'LAX']}),
        ("flight_search", {'flight_numbers': ['1234']}),
        ("food_analysis", {'passenger_class': 'Economy'}),
        ("class_analysis", {}),
        ("passenger_analysis", {'loyalty_level': 'Gold'}),
        ("fleet_analysis", {}),
        ("distance_analysis", {}),
        ("general_question", {}),
    ]
    
    print("Cypher Query Builder Tests:")
    print("=" * 70)
    for intent, entities in test_cases:
        query, params = builder.build_query(intent, entities)
        print(f"Intent: {intent}")
        print(f"Entities: {entities}")
        print(f"Query:\n{query[:200]}...")
        print(f"Parameters: {params}")
        print("-" * 70)