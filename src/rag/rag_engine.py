"""
RAG Engine for MediLLM-RAG
Combines retrieval and generation for enhanced medical AI responses
Now with Agentic RAG capabilities for intelligent knowledge retrieval
"""

from typing import List, Dict, Any, Optional
import logging
from .vector_db import VectorDatabase
from .knowledge_base import MedicalKnowledgeBase
from .agentic_rag import AgenticRAG

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Retrieval-Augmented Generation engine for medical knowledge enhancement
    Now includes agentic capabilities for smarter knowledge retrieval
    """
    
    def __init__(self, vector_db_path: str = "data/vector_db", knowledge_dir: str = "data/knowledge_base", 
                 use_agentic_rag: bool = True):
        """
        Initialize RAG engine
        
        Args:
            vector_db_path: Path to vector database
            knowledge_dir: Path to knowledge base directory
            use_agentic_rag: Whether to use agentic RAG system
        """
        # Initialize components
        self.vector_db = VectorDatabase(vector_db_path)
        self.knowledge_base = MedicalKnowledgeBase(knowledge_dir)
        self.use_agentic_rag = use_agentic_rag
        
        # Initialize agentic RAG if enabled
        if use_agentic_rag:
            try:
                self.agentic_rag = AgenticRAG(vector_db_path, knowledge_dir)
                logger.info("✓ Agentic RAG System enabled")
            except Exception as e:
                logger.warning(f"Agentic RAG initialization failed: {e}. Using standard RAG.")
                self.use_agentic_rag = False
                self.agentic_rag = None
        else:
            self.agentic_rag = None
        
        # Initialize knowledge base in vector database
        self._initialize_knowledge_base()
        
        logger.info("RAG Engine initialized successfully")
    
    def _initialize_knowledge_base(self):
        """
        Initialize the vector database with medical knowledge
        """
        try:
            # Check if vector database is empty
            stats = self.vector_db.get_collection_stats()
            
            if stats['total_documents'] == 0:
                logger.info("Initializing vector database with medical knowledge...")
                
                # Get all knowledge documents
                knowledge_docs = self.knowledge_base.get_all_knowledge()
                
                # Prepare data for vector database
                documents = [doc['content'] for doc in knowledge_docs]
                metadatas = [doc['metadata'] for doc in knowledge_docs]
                ids = [doc['id'] for doc in knowledge_docs]
                
                # Add to vector database
                self.vector_db.add_documents(documents, metadatas, ids)
                
                logger.info(f"Added {len(knowledge_docs)} medical knowledge documents to vector database")
            else:
                logger.info(f"Vector database already contains {stats['total_documents']} documents")
                
        except Exception as e:
            logger.error(f"Error initializing knowledge base: {e}")
            raise
    
    def retrieve_relevant_context(self, query: str, n_results: int = 3, 
                                 filter_topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant medical context for a given query
        
        Args:
            query: User query or image analysis prompt
            n_results: Number of relevant documents to retrieve
            filter_topic: Optional topic filter (e.g., 'pneumonia', 'normal_findings')
            
        Returns:
            List of relevant context documents
        """
        try:
            # Prepare filter if topic specified
            filter_metadata = None
            if filter_topic:
                filter_metadata = {"topic": filter_topic}
            
            # Search vector database
            search_results = self.vector_db.search(
                query=query,
                n_results=n_results,
                filter_metadata=filter_metadata
            )
            
            # Format results
            context_docs = []
            for i, doc in enumerate(search_results['documents']):
                context_docs.append({
                    'content': doc,
                    'metadata': search_results['metadatas'][i],
                    'relevance_score': 1.0 - search_results['distances'][i],  # Convert distance to similarity
                    'id': search_results['ids'][i]
                })
            
            logger.info(f"Retrieved {len(context_docs)} relevant context documents")
            return context_docs
            
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return []
    
    def enhance_prompt_with_context(self, original_prompt: str, context_docs: List[Dict[str, Any]]) -> str:
        """
        Enhance the original prompt with retrieved medical context
        
        Args:
            original_prompt: Original user prompt
            context_docs: Retrieved context documents
            
        Returns:
            Enhanced prompt with medical context
        """
        if not context_docs:
            return original_prompt
        
        # Build context section
        context_section = "\n\n## Medical Knowledge Context (for reference):\n"
        
        for i, doc in enumerate(context_docs, 1):
            context_section += f"\n**{i}. {doc['metadata'].get('type', 'Medical Information').title()}:**\n"
            context_section += f"{doc['content']}\n"
            context_section += f"*Source: {doc['metadata'].get('source', 'Medical Knowledge Base')}*\n"
        
        # Combine original prompt with context
        enhanced_prompt = f"""{original_prompt}

{context_section}

## Instructions:
IMPORTANT: First, analyze the actual image you see and identify what type of X-ray it is (chest, leg, arm, skull, etc.).
Then, if the medical knowledge context above is relevant to this specific type of X-ray, use it to enhance your analysis.
If the context is NOT relevant to what you see in the image, IGNORE it and analyze the image based on what you actually observe.
Focus on accurately describing what anatomical structures are visible in THIS specific image."""
        
        return enhanced_prompt
    
    def rag_analyze(self, original_prompt: str, query_type: str = "general", 
                   n_context: int = 3, image_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Perform RAG-enhanced analysis
        
        Args:
            original_prompt: Original analysis prompt
            query_type: Type of query (e.g., 'pneumonia', 'normal', 'general')
            n_context: Number of context documents to retrieve
            image_metadata: Optional metadata about the image (for agentic RAG)
            
        Returns:
            Dictionary with enhanced prompt and context information
        """
        try:
            # Use Agentic RAG if enabled and image metadata provided
            if self.use_agentic_rag and self.agentic_rag and image_metadata:
                logger.info("Using Agentic RAG for intelligent knowledge retrieval")
                return self._agentic_rag_analyze(original_prompt, image_metadata, n_context)
            
            # Fallback to standard RAG
            logger.info("Using standard RAG")
            return self._standard_rag_analyze(original_prompt, query_type, n_context)
            
        except Exception as e:
            logger.error(f"Error in RAG analysis: {e}")
            return {
                'enhanced_prompt': original_prompt,
                'context_documents': [],
                'context_count': 0,
                'query_type': query_type,
                'rag_enabled': False,
                'error': str(e)
            }
    
    def _agentic_rag_analyze(self, original_prompt: str, image_metadata: Dict[str, Any], 
                            n_context: int = 3) -> Dict[str, Any]:
        """
        Perform agentic RAG analysis with intelligent knowledge retrieval
        
        Args:
            original_prompt: Original prompt
            image_metadata: Image metadata
            n_context: Number of context documents
            
        Returns:
            Enhanced analysis result
        """
        # Use agentic system to retrieve relevant knowledge
        knowledge_result = self.agentic_rag.retrieve_knowledge(
            prompt=original_prompt,
            image_metadata=image_metadata,
            max_sources=n_context
        )
        
        knowledge_sources = knowledge_result['knowledge_sources']
        xray_type = knowledge_result['xray_type']
        
        # Enhance prompt using agentic system
        enhanced_prompt = self.agentic_rag.enhance_prompt_with_knowledge(
            prompt=original_prompt,
            knowledge_sources=knowledge_sources,
            xray_type=xray_type
        )
        
        # Prepare result
        result = {
            'enhanced_prompt': enhanced_prompt,
            'context_documents': knowledge_sources,
            'context_count': len(knowledge_sources),
            'query_type': xray_type,
            'rag_enabled': True,
            'agentic_mode': True,
            'used_web_crawler': knowledge_result['used_web_crawler'],
            'agent_analysis': knowledge_result['agent_analysis']
        }
        
        logger.info(f"Agentic RAG completed: {xray_type} X-ray, {len(knowledge_sources)} sources, web_crawler: {knowledge_result['used_web_crawler']}")
        return result
    
    def _standard_rag_analyze(self, original_prompt: str, query_type: str, 
                             n_context: int) -> Dict[str, Any]:
        """
        Standard RAG analysis (original implementation)
        
        Args:
            original_prompt: Original prompt
            query_type: Query type
            n_context: Number of context documents
            
        Returns:
            Enhanced analysis result
        """
        # Determine topic filter based on query type
        topic_filter = None
        if query_type.lower() in ['pneumonia', 'abnormal']:
            topic_filter = 'pneumonia'
        elif query_type.lower() in ['normal', 'healthy']:
            topic_filter = 'normal_findings'
        
        # Retrieve relevant context
        context_docs = self.retrieve_relevant_context(
            query=original_prompt,
            n_results=n_context,
            filter_topic=topic_filter
        )
        
        # Enhance prompt with context
        enhanced_prompt = self.enhance_prompt_with_context(original_prompt, context_docs)
        
        # Prepare result
        result = {
            'enhanced_prompt': enhanced_prompt,
            'context_documents': context_docs,
            'context_count': len(context_docs),
            'query_type': query_type,
            'rag_enabled': True,
            'agentic_mode': False
        }
        
        logger.info(f"Standard RAG completed with {len(context_docs)} context documents")
        return result
    
    def get_rag_stats(self) -> Dict[str, Any]:
        """
        Get RAG system statistics
        
        Returns:
            Dictionary with RAG system statistics
        """
        try:
            vector_stats = self.vector_db.get_collection_stats()
            knowledge_stats = self.knowledge_base.get_stats()
            
            return {
                'vector_database': vector_stats,
                'knowledge_base': knowledge_stats,
                'rag_status': 'active'
            }
        except Exception as e:
            logger.error(f"Error getting RAG stats: {e}")
            return {'rag_status': 'error', 'error': str(e)}
    
    def add_medical_document(self, doc_id: str, content: str, metadata: Dict[str, Any]):
        """
        Add a new medical document to both knowledge base and vector database
        
        Args:
            doc_id: Unique document identifier
            content: Document content
            metadata: Document metadata
        """
        try:
            # Add to knowledge base
            self.knowledge_base.add_knowledge_document(doc_id, content, metadata)
            
            # Add to vector database
            self.vector_db.add_documents([content], [metadata], [doc_id])
            
            logger.info(f"Added medical document '{doc_id}' to RAG system")
            
        except Exception as e:
            logger.error(f"Error adding medical document: {e}")
            raise
    
    def reset_knowledge_base(self):
        """
        Reset the entire knowledge base and vector database
        """
        try:
            # Reset vector database
            self.vector_db.reset_collection()
            
            # Reinitialize with sample knowledge
            self._initialize_knowledge_base()
            
            logger.info("RAG knowledge base reset successfully")
            
        except Exception as e:
            logger.error(f"Error resetting knowledge base: {e}")
            raise


if __name__ == "__main__":
    # Test the RAG engine
    print("Testing RAG Engine...")
    
    # Initialize RAG engine
    rag = RAGEngine()
    
    # Test RAG analysis
    test_prompt = "Analyze this chest X-ray for signs of pneumonia"
    result = rag.rag_analyze(test_prompt, query_type="pneumonia")
    
    print(f"RAG Analysis Result:")
    print(f"  Context documents: {result['context_count']}")
    print(f"  RAG enabled: {result['rag_enabled']}")
    print(f"  Enhanced prompt length: {len(result['enhanced_prompt'])} characters")
    
    # Test context retrieval
    context_docs = rag.retrieve_relevant_context("chest X-ray normal findings", n_results=2)
    print(f"\nContext Retrieval Test:")
    print(f"  Retrieved {len(context_docs)} documents")
    for i, doc in enumerate(context_docs):
        print(f"  {i+1}. {doc['metadata']['topic']} - {doc['relevance_score']:.3f}")
    
    # Get stats
    stats = rag.get_rag_stats()
    print(f"\nRAG System Stats:")
    print(f"  Vector DB documents: {stats['vector_database']['total_documents']}")
    print(f"  Knowledge base documents: {stats['knowledge_base']['total_documents']}")
    
    print("RAG Engine test completed!")
