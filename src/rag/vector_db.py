"""
Vector Database Management for Medical Knowledge
Uses ChromaDB for storing and retrieving medical knowledge embeddings
"""

import chromadb
from chromadb.config import Settings
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorDatabase:
    """
    ChromaDB-based vector database for medical knowledge storage and retrieval
    """
    
    def __init__(self, persist_directory: str = "data/vector_db"):
        """
        Initialize ChromaDB vector database
        
        Args:
            persist_directory: Directory to persist the database
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection for medical knowledge
        self.collection = self.client.get_or_create_collection(
            name="medical_knowledge",
            metadata={"description": "Medical knowledge base for X-ray analysis"}
        )
        
        logger.info(f"Vector database initialized at: {self.persist_directory}")
        logger.info(f"Collection 'medical_knowledge' ready with {self.collection.count()} documents")
    
    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """
        Add documents to the vector database
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dictionaries
            ids: List of unique document IDs
        """
        try:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Added {len(documents)} documents to vector database")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def search(self, query: str, n_results: int = 5, filter_metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Search for relevant documents using semantic similarity
        
        Args:
            query: Search query text
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            Dictionary containing search results
        """
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = {
                'documents': results['documents'][0] if results['documents'] else [],
                'metadatas': results['metadatas'][0] if results['metadatas'] else [],
                'distances': results['distances'][0] if results['distances'] else [],
                'ids': results['ids'][0] if results['ids'] else []
            }
            
            logger.info(f"Found {len(formatted_results['documents'])} relevant documents for query")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching vector database: {e}")
            return {'documents': [], 'metadatas': [], 'distances': [], 'ids': []}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            return {
                'total_documents': count,
                'collection_name': self.collection.name,
                'persist_directory': str(self.persist_directory)
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'total_documents': 0, 'error': str(e)}
    
    def reset_collection(self):
        """
        Reset the collection (delete all documents)
        """
        try:
            self.client.delete_collection("medical_knowledge")
            self.collection = self.client.get_or_create_collection(
                name="medical_knowledge",
                metadata={"description": "Medical knowledge base for X-ray analysis"}
            )
            logger.info("Collection reset successfully")
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            raise


if __name__ == "__main__":
    # Test the vector database
    print("Testing Vector Database...")
    
    # Initialize database
    db = VectorDatabase()
    
    # Test adding documents
    test_docs = [
        "Pneumonia is an infection that inflames air sacs in one or both lungs.",
        "Normal chest X-rays show clear lung fields without consolidation or effusion.",
        "Chest X-ray findings in pneumonia include consolidation, air bronchograms, and pleural effusion."
    ]
    
    test_metadata = [
        {"source": "medical_textbook", "topic": "pneumonia", "type": "definition"},
        {"source": "radiology_guide", "topic": "normal_findings", "type": "description"},
        {"source": "clinical_guidelines", "topic": "pneumonia", "type": "diagnosis"}
    ]
    
    test_ids = ["doc_1", "doc_2", "doc_3"]
    
    # Add documents
    db.add_documents(test_docs, test_metadata, test_ids)
    
    # Test search
    results = db.search("What are the signs of pneumonia on chest X-ray?", n_results=2)
    print(f"Search results: {len(results['documents'])} documents found")
    for i, doc in enumerate(results['documents']):
        print(f"  {i+1}. {doc[:100]}...")
    
    # Get stats
    stats = db.get_collection_stats()
    print(f"Collection stats: {stats}")
    
    print("Vector database test completed!")
