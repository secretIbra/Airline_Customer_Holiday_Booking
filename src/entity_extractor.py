"""
Entity Extractor for Airline Queries
Extracts relevant entities from user questions
"""

import re


class EntityExtractor:
    """
    Extracts airline-specific entities from user queries
    """
    
    def __init__(self):
        # Define valid passenger classes
        self.passenger_classes = ["economy", "business", "first class", "first"]
        
        # Define loyalty levels
        self.loyalty_levels = ["gold", "silver", "platinum", "bronze"]
        
        # Define generations
        self.generations = ["baby boomer", "gen x", "millennial", "gen z"]
    
    def extract_airports(self, query):
        """Extract airport codes (3 uppercase letters)"""
        # Pattern: 3 consecutive uppercase letters
        airports = re.findall(r'\b[A-Z]{3}\b', query)
        return list(set(airports))  # Remove duplicates
    
    def extract_flight_numbers(self, query):
        """Extract flight numbers"""
        # Pattern: "flight" followed by digits or just digits
        patterns = [
            r'flight\s+(\d+)',
            r'flight\s*#?\s*(\d+)',
            r'\b(\d{3,4})\b'  # 3-4 digit numbers might be flight numbers
        ]
        
        flight_numbers = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            flight_numbers.extend(matches)
        
        return list(set(flight_numbers))
    
    def extract_class(self, query):
        """Extract passenger class"""
        query_lower = query.lower()
        for cls in self.passenger_classes:
            if cls in query_lower:
                if cls == "first":
                    return "First Class"
                return cls.title()
        return None
    
    def extract_loyalty_level(self, query):
        """Extract loyalty program level"""
        query_lower = query.lower()
        for level in self.loyalty_levels:
            if level in query_lower:
                return level.title()
        return None
    
    def extract_generation(self, query):
        """Extract passenger generation"""
        query_lower = query.lower()
        for gen in self.generations:
            if gen in query_lower:
                return gen.title()
        return None
    
    def extract_numeric_values(self, query):
        """Extract numeric values (delays, scores, etc.)"""
        # Find all numbers in the query
        numbers = re.findall(r'\b\d+\.?\d*\b', query)
        return [float(n) for n in numbers]
    
    def extract_threshold(self, query):
        """Extract comparison thresholds (>, <, >=, <=)"""
        patterns = {
            'greater_than': [
                r'more than (\d+)', r'greater than (\d+)', r'> ?(\d+)', 
                r'above (\d+)', r'over (\d+)', r'exceeding (\d+)'
            ],
            'less_than': [
                r'less than (\d+)', r'fewer than (\d+)', r'< ?(\d+)', 
                r'below (\d+)', r'under (\d+)'
            ],
            'equal_to': [
                r'equal to (\d+)', r'exactly (\d+)', r'= ?(\d+)'
            ]
        }
        
        result = {}
        for comparison, pattern_list in patterns.items():
            for pattern in pattern_list:
                match = re.search(pattern, query.lower())
                if match:
                    result['operator'] = comparison
                    result['value'] = float(match.group(1))
                    return result
        
        return None
    
    def extract_all(self, query):
        """
        Extract all entities from query
        
        Returns:
            dict: Dictionary of all extracted entities
        """
        entities = {
            'airports': self.extract_airports(query),
            'flight_numbers': self.extract_flight_numbers(query),
            'passenger_class': self.extract_class(query),
            'loyalty_level': self.extract_loyalty_level(query),
            'generation': self.extract_generation(query),
            'numeric_values': self.extract_numeric_values(query),
            'threshold': self.extract_threshold(query)
        }
        
        # Remove None and empty values
        entities = {k: v for k, v in entities.items() if v}
        
        return entities


def extract_entities(user_query):
    """Convenience function for quick extraction"""
    extractor = EntityExtractor()
    return extractor.extract_all(user_query)


if __name__ == "__main__":
    # Test the extractor
    extractor = EntityExtractor()
    
    test_queries = [
        "Which flights from ORD to LAX have delays greater than 30 minutes?",
        "Show me Economy class satisfaction scores",
        "Find flight 1234 details",
        "What's the satisfaction for Millennial passengers?",
        "Show routes with delays less than 15 minutes",
        "Gold loyalty members in Business class",
    ]
    
    print("Entity Extraction Tests:")
    print("=" * 70)
    for query in test_queries:
        entities = extractor.extract_all(query)
        print(f"Query: {query}")
        print(f"Entities: {entities}")
        print("-" * 70)