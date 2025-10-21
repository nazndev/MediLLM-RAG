"""
Medical Knowledge Base for RAG System
Manages medical knowledge documents and provides sample data
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalKnowledgeBase:
    """
    Medical knowledge base with curated medical information for X-ray analysis
    """
    
    def __init__(self, knowledge_dir: str = "data/knowledge_base"):
        """
        Initialize medical knowledge base
        
        Args:
            knowledge_dir: Directory to store knowledge base files
        """
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        
        # Sample medical knowledge data
        self.sample_knowledge = self._get_sample_medical_knowledge()
        
        logger.info(f"Medical knowledge base initialized at: {self.knowledge_dir}")
    
    def _get_sample_medical_knowledge(self) -> List[Dict[str, Any]]:
        """
        Get sample medical knowledge for initial RAG setup
        
        Returns:
            List of medical knowledge documents
        """
        return [
            {
                "id": "pneumonia_definition",
                "content": "Pneumonia is an infection that inflames the air sacs in one or both lungs. The air sacs may fill with fluid or pus, causing cough with phlegm or pus, fever, chills, and difficulty breathing.",
                "metadata": {
                    "source": "medical_textbook",
                    "topic": "pneumonia",
                    "type": "definition",
                    "relevance": "high"
                }
            },
            {
                "id": "pneumonia_xray_findings",
                "content": "Chest X-ray findings in pneumonia typically include: 1) Consolidation or opacity in affected lung areas, 2) Air bronchograms (visible air-filled bronchi within consolidated lung tissue), 3) Pleural effusion in some cases, 4) Bilateral involvement in severe cases.",
                "metadata": {
                    "source": "radiology_guidelines",
                    "topic": "pneumonia",
                    "type": "imaging_findings",
                    "relevance": "high"
                }
            },
            {
                "id": "normal_chest_xray",
                "content": "A normal chest X-ray shows: 1) Clear lung fields bilaterally without consolidation, 2) Normal cardiac silhouette, 3) Clear costophrenic angles, 4) No pleural effusion, 5) Normal mediastinal structures, 6) No pneumothorax.",
                "metadata": {
                    "source": "radiology_textbook",
                    "topic": "normal_findings",
                    "type": "imaging_findings",
                    "relevance": "high"
                }
            },
            {
                "id": "chest_xray_anatomy",
                "content": "Key anatomical structures visible on chest X-ray include: lungs (left and right), heart and great vessels, mediastinum, pleura, ribs, spine, and diaphragm. Understanding normal anatomy is crucial for identifying abnormalities.",
                "metadata": {
                    "source": "anatomy_textbook",
                    "topic": "anatomy",
                    "type": "educational",
                    "relevance": "medium"
                }
            },
            {
                "id": "pneumonia_types",
                "content": "Types of pneumonia include: 1) Community-acquired pneumonia (CAP), 2) Hospital-acquired pneumonia (HAP), 3) Ventilator-associated pneumonia (VAP), 4) Aspiration pneumonia. Each type may have different imaging characteristics and clinical presentations.",
                "metadata": {
                    "source": "clinical_guidelines",
                    "topic": "pneumonia",
                    "type": "classification",
                    "relevance": "medium"
                }
            },
            {
                "id": "xray_interpretation_steps",
                "content": "Systematic approach to chest X-ray interpretation: 1) Check patient identification and date, 2) Assess image quality and positioning, 3) Examine lung fields for consolidation, masses, or effusions, 4) Evaluate cardiac silhouette, 5) Check for pneumothorax, 6) Review bones and soft tissues.",
                "metadata": {
                    "source": "radiology_manual",
                    "topic": "interpretation",
                    "type": "methodology",
                    "relevance": "high"
                }
            },
            {
                "id": "pneumonia_differential",
                "content": "Differential diagnosis for pneumonia-like findings on chest X-ray includes: pulmonary edema, pulmonary embolism, lung cancer, tuberculosis, fungal infections, and other inflammatory conditions. Clinical correlation is essential for accurate diagnosis.",
                "metadata": {
                    "source": "clinical_guidelines",
                    "topic": "differential_diagnosis",
                    "type": "clinical",
                    "relevance": "medium"
                }
            },
            {
                "id": "xray_quality_assessment",
                "content": "Chest X-ray quality assessment includes: 1) Adequate inspiration (6th rib anteriorly visible), 2) Proper positioning (scapulae outside lung fields), 3) Appropriate exposure (vertebral bodies visible through heart), 4) No rotation (equal distance from spine to clavicular heads).",
                "metadata": {
                    "source": "radiology_standards",
                    "topic": "quality_control",
                    "type": "technical",
                    "relevance": "medium"
                }
            },
            {
                "id": "pneumonia_complications",
                "content": "Complications of pneumonia visible on chest X-ray include: pleural effusion, empyema, lung abscess, ARDS (acute respiratory distress syndrome), and sepsis. Follow-up imaging may be needed to monitor resolution or detect complications.",
                "metadata": {
                    "source": "clinical_guidelines",
                    "topic": "pneumonia",
                    "type": "complications",
                    "relevance": "medium"
                }
            },
            {
                "id": "ai_medical_imaging",
                "content": "Artificial intelligence in medical imaging shows promise for detecting pneumonia, lung nodules, and other abnormalities. However, AI systems should be used as decision support tools, not as standalone diagnostic systems. Human radiologist oversight remains essential.",
                "metadata": {
                    "source": "ai_research",
                    "topic": "artificial_intelligence",
                    "type": "technology",
                    "relevance": "low"
                }
            }
        ]
    
    def get_all_knowledge(self) -> List[Dict[str, Any]]:
        """
        Get all medical knowledge documents
        
        Returns:
            List of all knowledge documents
        """
        return self.sample_knowledge
    
    def get_knowledge_by_topic(self, topic: str) -> List[Dict[str, Any]]:
        """
        Get knowledge documents filtered by topic
        
        Args:
            topic: Topic to filter by (e.g., 'pneumonia', 'normal_findings')
            
        Returns:
            List of filtered knowledge documents
        """
        return [doc for doc in self.sample_knowledge if doc['metadata']['topic'] == topic]
    
    def get_knowledge_by_type(self, doc_type: str) -> List[Dict[str, Any]]:
        """
        Get knowledge documents filtered by type
        
        Args:
            doc_type: Document type to filter by (e.g., 'imaging_findings', 'definition')
            
        Returns:
            List of filtered knowledge documents
        """
        return [doc for doc in self.sample_knowledge if doc['metadata']['type'] == doc_type]
    
    def search_knowledge(self, query: str) -> List[Dict[str, Any]]:
        """
        Simple text-based search in knowledge base
        
        Args:
            query: Search query
            
        Returns:
            List of relevant knowledge documents
        """
        query_lower = query.lower()
        relevant_docs = []
        
        for doc in self.sample_knowledge:
            # Check if query terms appear in content or metadata
            content_match = any(term in doc['content'].lower() for term in query_lower.split())
            topic_match = query_lower in doc['metadata']['topic'].lower()
            type_match = query_lower in doc['metadata']['type'].lower()
            
            if content_match or topic_match or type_match:
                relevant_docs.append(doc)
        
        return relevant_docs
    
    def save_knowledge_to_file(self, filename: str = "medical_knowledge.json"):
        """
        Save knowledge base to JSON file
        
        Args:
            filename: Name of the file to save to
        """
        filepath = self.knowledge_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.sample_knowledge, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Knowledge base saved to: {filepath}")
    
    def load_knowledge_from_file(self, filename: str = "medical_knowledge.json") -> bool:
        """
        Load knowledge base from JSON file
        
        Args:
            filename: Name of the file to load from
            
        Returns:
            True if loaded successfully, False otherwise
        """
        filepath = self.knowledge_dir / filename
        
        if not filepath.exists():
            logger.warning(f"Knowledge file not found: {filepath}")
            return False
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.sample_knowledge = json.load(f)
            
            logger.info(f"Knowledge base loaded from: {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error loading knowledge base: {e}")
            return False
    
    def add_knowledge_document(self, doc_id: str, content: str, metadata: Dict[str, Any]):
        """
        Add a new knowledge document
        
        Args:
            doc_id: Unique document identifier
            content: Document content
            metadata: Document metadata
        """
        new_doc = {
            "id": doc_id,
            "content": content,
            "metadata": metadata
        }
        
        # Check if document already exists
        existing_ids = [doc['id'] for doc in self.sample_knowledge]
        if doc_id in existing_ids:
            logger.warning(f"Document with ID '{doc_id}' already exists. Updating...")
            # Update existing document
            for i, doc in enumerate(self.sample_knowledge):
                if doc['id'] == doc_id:
                    self.sample_knowledge[i] = new_doc
                    break
        else:
            # Add new document
            self.sample_knowledge.append(new_doc)
        
        logger.info(f"Knowledge document '{doc_id}' added/updated")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base
        
        Returns:
            Dictionary with knowledge base statistics
        """
        topics = set(doc['metadata']['topic'] for doc in self.sample_knowledge)
        types = set(doc['metadata']['type'] for doc in self.sample_knowledge)
        sources = set(doc['metadata']['source'] for doc in self.sample_knowledge)
        
        return {
            'total_documents': len(self.sample_knowledge),
            'unique_topics': len(topics),
            'unique_types': len(types),
            'unique_sources': len(sources),
            'topics': list(topics),
            'types': list(types),
            'sources': list(sources)
        }


if __name__ == "__main__":
    # Test the knowledge base
    print("Testing Medical Knowledge Base...")
    
    # Initialize knowledge base
    kb = MedicalKnowledgeBase()
    
    # Get all knowledge
    all_docs = kb.get_all_knowledge()
    print(f"Total documents: {len(all_docs)}")
    
    # Test topic filtering
    pneumonia_docs = kb.get_knowledge_by_topic("pneumonia")
    print(f"Pneumonia documents: {len(pneumonia_docs)}")
    
    # Test type filtering
    imaging_docs = kb.get_knowledge_by_type("imaging_findings")
    print(f"Imaging findings documents: {len(imaging_docs)}")
    
    # Test search
    search_results = kb.search_knowledge("chest x-ray pneumonia")
    print(f"Search results for 'chest x-ray pneumonia': {len(search_results)}")
    
    # Get stats
    stats = kb.get_stats()
    print(f"Knowledge base stats: {stats}")
    
    # Save to file
    kb.save_knowledge_to_file()
    
    print("Medical knowledge base test completed!")
