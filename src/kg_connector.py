"""
Neo4j Knowledge Graph Connector
Handles connection to Neo4j database
"""

from neo4j import GraphDatabase
import os

from dotenv import load_dotenv

load_dotenv()


class Neo4jConnector:
    def __init__(self, uri=None, username=None, password=None):
        """Initialize Neo4j connection from args or environment variables."""
        self.uri = uri or os.environ.get("NEO4J_URI")
        self.username = username or os.environ.get("NEO4J_USERNAME", "neo4j")
        self.password = password or os.environ.get("NEO4J_PASSWORD")
        self.driver = None

        if not self.uri or not self.password:
            raise ValueError(
                "Neo4j credentials not found. Set NEO4J_URI and NEO4J_PASSWORD "
                "in your environment or .env file."
            )

    def connect(self):
        """Establish connection to Neo4j"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password)
            )
            print("✓ Connected to Neo4j successfully")
            return True
        except Exception as e:
            print(f"✗ Failed to connect to Neo4j: {e}")
            return False

    def close(self):
        """Close the connection"""
        if self.driver:
            self.driver.close()
            print("✓ Neo4j connection closed")

    def execute_query(self, query, parameters=None):
        """Execute a Cypher query and return results"""
        if not self.driver:
            self.connect()

        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def test_connection(self):
        """Test if connection works by running a simple query"""
        try:
            result = self.execute_query("MATCH (n) RETURN count(n) as node_count LIMIT 1")
            print(f"✓ Connection test successful. Total nodes: {result[0]['node_count']}")
            return True
        except Exception as e:
            print(f"✗ Connection test failed: {e}")
            return False


def get_neo4j_connector():
    """Get a Neo4j connector instance"""
    connector = Neo4jConnector()
    connector.connect()
    return connector


if __name__ == "__main__":
    connector = get_neo4j_connector()
    connector.test_connection()
    connector.close()
