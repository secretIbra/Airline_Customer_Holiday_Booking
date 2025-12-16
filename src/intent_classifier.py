"""
Intent Classifier for Airline Queries
Classifies user questions into predefined intents
"""


class IntentClassifier:
    """
    Simple rule-based intent classifier for airline queries
    """
    
    def __init__(self):
        # Define keywords for each intent
        self.intent_keywords = {
            "delay_analysis": [
                "delay", "late", "delayed", "on time", "punctual", 
                "arrival time", "departure time", "schedule",
                "delays", "most delays", "least delays", "longest delays",
                "shortest delays", "delayed flights", "over", "above"
            ],
            "satisfaction_analysis": [
                "satisfaction", "rating", "score", "feedback", 
                "happy", "unhappy", "satisfied", "dissatisfied"
            ],  
            "route_analysis": [
                "route", "routes", "from", "to", "connection", 
                "origin", "destination", "airports", "between"
            ],
            "flight_search": [
                "flight", "flights", "find flight", "show flight",
                "flight number"
            ],
            "food_analysis": [
                "food", "meal", "dining", "catering", "food quality"
            ],
            "class_analysis": [
                "economy", "business", "first class", "cabin", "class"
            ],
            "passenger_analysis": [
                "passenger", "passengers", "traveler", "travelers",
                "loyalty", "frequent flyer"
            ],
            "fleet_analysis": [
                "aircraft", "plane", "fleet", "airplane"
            ],
            "distance_analysis": [
                "miles", "distance", "long haul", "short haul", "haul",
                "long distance", "short distance"
            ],
            "general_question": []
        }
    
    def classify(self, user_query):
        """
        Classify user query into an intent

        Args:
            user_query (str): User's question

        Returns:
            str: Intent category
        """
        query_lower = user_query.lower()

        # Check for airports (3 uppercase letters)
        import re
        has_airports = bool(re.search(r'\b[A-Z]{3}\b', user_query))

        # Special case: route queries with from...to pattern and airports
        if has_airports and "from" in query_lower and ("to" in query_lower or "→" in user_query):
            return "route_analysis"

        # Special case: distance analysis (long haul, short haul) - HIGHEST PRIORITY
        # Check for both with and without hyphens, and also check for "long"+"haul" pattern
        if any(phrase in query_lower for phrase in ["long haul", "short haul", "long distance", "short distance", "long-haul", "short-haul"]):
            return "distance_analysis"
        # Also check if "long" or "short" is near "haul", "distance", or "flights"
        if ("long" in query_lower and any(word in query_lower for word in ["haul", "distance"])) or \
           ("short" in query_lower and any(word in query_lower for word in ["haul", "distance"])):
            return "distance_analysis"

        # Special case: food analysis - check before generic "flight" matches
        if any(word in query_lower for word in ["food", "meal", "dining", "catering"]):
            return "food_analysis"

        # Special case: satisfaction analysis - check before generic "flight" matches
        if any(word in query_lower for word in ["satisfaction", "rating", "score", "feedback"]):
            # Avoid conflict with food_quality or other specific analyses
            if "food" not in query_lower:
                return "satisfaction_analysis"

        # Special case: if query contains "delay" or "delayed", heavily favor delay_analysis
        if any(word in query_lower for word in ["delay", "delayed", "delays"]):
            # Check if it's truly about delays
            if any(word in query_lower for word in ["most", "highest", "longest", "greater", "more", "worst", "over", "above", "exceeding", "least"]):
                return "delay_analysis"

        # Count keyword matches for each intent
        intent_scores = {}
        for intent, keywords in self.intent_keywords.items():
            score = sum(1 for keyword in keywords if keyword in query_lower)
            intent_scores[intent] = score

        # Handle ties - give priority to more specific intents
        # Priority order: food_analysis > satisfaction_analysis > class_analysis > fleet_analysis > passenger_analysis > flight_search
        priority_order = [
            "food_analysis", "satisfaction_analysis", "distance_analysis",
            "delay_analysis", "class_analysis", "fleet_analysis",
            "passenger_analysis", "route_analysis", "flight_search"
        ]

        # Get max score
        max_score = max(intent_scores.values()) if intent_scores else 0

        # Get all intents with max score
        best_intents = [intent for intent, score in intent_scores.items() if score == max_score]

        # If tie, use priority order
        if len(best_intents) > 1:
            for priority_intent in priority_order:
                if priority_intent in best_intents:
                    return priority_intent

        # Get intent with highest score
        best_intent = max(intent_scores, key=intent_scores.get)
        best_score = intent_scores[best_intent]

        # If no keywords matched, return general_question
        if best_score == 0:
            return "general_question"

        return best_intent
    
    def get_intent_with_confidence(self, user_query):
        """
        Get intent with confidence score
        
        Returns:
            tuple: (intent, confidence_score)
        """
        query_lower = user_query.lower()
        
        intent_scores = {}
        for intent, keywords in self.intent_keywords.items():
            score = sum(1 for keyword in keywords if keyword in query_lower)
            intent_scores[intent] = score
        
        best_intent = max(intent_scores, key=intent_scores.get)
        best_score = intent_scores[best_intent]
        
        # Calculate confidence (simple heuristic)
        total_score = sum(intent_scores.values())
        confidence = best_score / total_score if total_score > 0 else 0
        
        if best_score == 0:
            return "general_question", 0.0
        
        return best_intent, confidence


def classify_intent(user_query):
    """Convenience function for quick classification"""
    classifier = IntentClassifier()
    return classifier.classify(user_query)


if __name__ == "__main__":
    # Test the classifier
    classifier = IntentClassifier()
    
    test_queries = [
        "Which flights have the most delays?",
        "Show me passenger satisfaction by route",
        "Find flights from ORD to LAX",
        "What is the food quality in Economy class?",
        "Which routes are most popular?",
        "Show me poorly rated flights",
    ]
    
    print("Intent Classification Tests:")
    print("=" * 60)
    for query in test_queries:
        intent, confidence = classifier.get_intent_with_confidence(query)
        print(f"Query: {query}")
        print(f"Intent: {intent} (confidence: {confidence:.2f})")
        print("-" * 60)