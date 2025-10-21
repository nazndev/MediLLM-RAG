"""
Agentic RAG System for Intelligent Medical Knowledge Retrieval
Makes autonomous decisions about what knowledge to retrieve based on context
"""

from typing import List, Dict, Any, Optional
import logging
from .web_crawler import MedicalWebCrawler
from .vector_db import VectorDatabase
from .knowledge_base import MedicalKnowledgeBase

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgenticRAG:
    """
    Agentic RAG system that makes intelligent decisions about knowledge retrieval
    """
    
    def __init__(self, vector_db_path: str = "data/vector_db", knowledge_dir: str = "data/knowledge_base"):
        """
        Initialize Agentic RAG system
        
        Args:
            vector_db_path: Path to vector database
            knowledge_dir: Path to knowledge base directory
        """
        # Initialize components
        self.vector_db = VectorDatabase(vector_db_path)
        self.knowledge_base = MedicalKnowledgeBase(knowledge_dir)
        self.web_crawler = MedicalWebCrawler(cache_enabled=True)
        
        # Agent decision thresholds
        self.relevance_threshold = 0.3  # Minimum relevance score to use context
        self.use_web_crawler_threshold = 0.2  # If local context is below this, try web
        
        logger.info("Agentic RAG System initialized")
    
    def analyze_query(self, prompt: str, image_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze the query and decide what knowledge to retrieve
        
        Args:
            prompt: User prompt/question
            image_metadata: Metadata about the image (type, aspect_ratio, etc.)
            
        Returns:
            Dictionary with analysis results and decisions
        """
        analysis = {
            'prompt': prompt,
            'image_type': image_metadata.get('type', 'unknown'),
            'confidence': 0.0,
            'recommended_topics': [],
            'use_local_kb': False,
            'use_web_crawler': False,
            'reasoning': []
        }
        
        # Step 1: Determine X-ray type from image metadata
        xray_type = self._determine_xray_type(image_metadata)
        analysis['xray_type'] = xray_type
        analysis['reasoning'].append(f"Identified as {xray_type} X-ray")
        
        # Step 2: Extract medical topics from prompt
        topics = self._extract_medical_topics(prompt, xray_type)
        analysis['recommended_topics'] = topics
        analysis['reasoning'].append(f"Extracted topics: {', '.join(topics)}")
        
        # Step 3: Check local knowledge base relevance
        local_relevance = self._check_local_kb_relevance(topics)
        analysis['local_kb_relevance'] = local_relevance
        
        if local_relevance > self.relevance_threshold:
            analysis['use_local_kb'] = True
            analysis['confidence'] = local_relevance
            analysis['reasoning'].append(f"Local KB has relevant content (score: {local_relevance:.2f})")
        else:
            analysis['reasoning'].append(f"Local KB relevance low (score: {local_relevance:.2f})")
        
        # Step 4: Decide if web crawling is needed
        if local_relevance < self.use_web_crawler_threshold and topics:
            analysis['use_web_crawler'] = True
            analysis['reasoning'].append("Will fetch additional knowledge from web")
        
        logger.info(f"Agent Analysis: {xray_type} X-ray, topics: {topics}, local_relevance: {local_relevance:.2f}")
        
        return analysis
    
    def retrieve_knowledge(self, prompt: str, image_metadata: Dict[str, Any], 
                          max_sources: int = 3) -> Dict[str, Any]:
        """
        Intelligently retrieve knowledge based on agent analysis
        
        Args:
            prompt: User prompt
            image_metadata: Image metadata
            max_sources: Maximum number of knowledge sources
            
        Returns:
            Retrieved knowledge with metadata
        """
        # Analyze what knowledge is needed
        analysis = self.analyze_query(prompt, image_metadata)
        
        all_knowledge = []
        
        # Retrieve from local knowledge base if relevant
        if analysis['use_local_kb']:
            local_docs = self._retrieve_from_local_kb(
                prompt, 
                analysis['recommended_topics'],
                max_results=max_sources
            )
            all_knowledge.extend(local_docs)
            logger.info(f"Retrieved {len(local_docs)} documents from local KB")
        
        # Fetch from web if needed
        if analysis['use_web_crawler'] and len(all_knowledge) < max_sources:
            web_docs = self._retrieve_from_web(
                analysis['recommended_topics'],
                max_sources=max_sources - len(all_knowledge)
            )
            all_knowledge.extend(web_docs)
            logger.info(f"Retrieved {len(web_docs)} documents from web")
        
        # Filter by relevance threshold
        relevant_knowledge = [
            doc for doc in all_knowledge 
            if doc.get('relevance_score', 0) > self.relevance_threshold
        ]
        
        return {
            'knowledge_sources': relevant_knowledge,
            'source_count': len(relevant_knowledge),
            'agent_analysis': analysis,
            'used_web_crawler': analysis['use_web_crawler'],
            'xray_type': analysis['xray_type']
        }
    
    def _determine_xray_type(self, image_metadata: Dict[str, Any]) -> str:
        """
        Determine X-ray type from image metadata
        
        Args:
            image_metadata: Image metadata
            
        Returns:
            X-ray type string
        """
        # Check explicit type
        if 'type' in image_metadata:
            return image_metadata['type']
        
        # Check aspect ratio hints
        aspect_ratio = image_metadata.get('aspect_ratio', 1.0)
        
        if 0.7 <= aspect_ratio <= 1.3:
            return 'chest'  # Square-ish
        elif aspect_ratio > 1.5 or aspect_ratio < 0.6:
            return 'limb_or_bone'  # Very wide or tall
        
        return 'unknown'
    
    def _extract_medical_topics(self, prompt: str, xray_type: str) -> List[str]:
        """
        Extract relevant medical topics from prompt and X-ray type
        
        Args:
            prompt: User prompt
            xray_type: Determined X-ray type
            
        Returns:
            List of medical topics
        """
        topics = []
        prompt_lower = prompt.lower()
        
        # Map X-ray types to topics
        type_topic_map = {
            'chest': ['chest', 'lung', 'thorax'],
            'limb_or_bone': ['bone', 'fracture', 'limb'],
            'bone': ['bone', 'fracture'],
            'leg': ['leg', 'bone', 'lower extremity'],
            'arm': ['arm', 'bone', 'upper extremity'],
            'foot': ['foot', 'ankle', 'bone'],
            'hand': ['hand', 'wrist', 'bone'],
            'skull': ['skull', 'cranial', 'head'],
            'spine': ['spine', 'vertebral', 'back']
        }
        
        # Add topics based on X-ray type
        if xray_type in type_topic_map:
            topics.extend(type_topic_map[xray_type])
        
        # Extract topics from prompt
        medical_keywords = {
            'pneumonia': 'pneumonia',
            'fracture': 'fracture',
            'break': 'fracture',
            'infection': 'infection',
            'arthritis': 'arthritis',
            'dislocation': 'dislocation',
            'abnormal': 'pathology',
            'normal': 'normal_findings',
            'consolidation': 'pneumonia',
            'effusion': 'effusion'
        }
        
        for keyword, topic in medical_keywords.items():
            if keyword in prompt_lower and topic not in topics:
                topics.append(topic)
        
        # Remove duplicates and return
        return list(set(topics))
    
    def _check_local_kb_relevance(self, topics: List[str]) -> float:
        """
        Check how relevant the local knowledge base is for these topics
        
        Args:
            topics: List of medical topics
            
        Returns:
            Relevance score (0-1)
        """
        if not topics:
            return 0.0
        
        # Get knowledge base stats
        stats = self.vector_db.get_collection_stats()
        total_docs = stats.get('total_documents', 0)
        
        if total_docs == 0:
            return 0.0
        
        # Check if topics are in knowledge base
        topic_matches = 0
        for topic in topics:
            # Quick search to see if topic exists
            try:
                results = self.vector_db.search(query=topic, n_results=1)
                if results and results.get('distances', [[1.0]])[0][0] < 0.5:
                    topic_matches += 1
            except:
                pass
        
        # Calculate relevance score
        relevance = topic_matches / len(topics)
        return relevance
    
    def _retrieve_from_local_kb(self, prompt: str, topics: List[str], 
                                max_results: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve knowledge from local knowledge base
        
        Args:
            prompt: User prompt
            topics: Relevant topics
            max_results: Maximum results to return
            
        Returns:
            List of knowledge documents
        """
        try:
            # Search vector database
            search_query = f"{prompt} {' '.join(topics)}"
            results = self.vector_db.search(query=search_query, n_results=max_results)
            
            # Format results
            documents = []
            for i, doc in enumerate(results['documents']):
                documents.append({
                    'content': doc,
                    'metadata': results['metadatas'][i],
                    'relevance_score': 1.0 - results['distances'][i],
                    'id': results['ids'][i],
                    'source': 'local_kb'
                })
            
            return documents
            
        except Exception as e:
            logger.error(f"Error retrieving from local KB: {e}")
            return []
    
    def _retrieve_from_web(self, topics: List[str], max_sources: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve knowledge from web using crawler
        
        Args:
            topics: Medical topics to search
            max_sources: Maximum sources to retrieve
            
        Returns:
            List of knowledge documents
        """
        all_docs = []
        
        for topic in topics[:max_sources]:
            try:
                web_results = self.web_crawler.search_medical_topic(topic, max_sources=1)
                
                # Format web results with relevance scores
                for result in web_results:
                    result['relevance_score'] = 0.7  # Web sources get moderate relevance
                    result['source'] = 'web_crawler'
                    all_docs.append(result)
                
            except Exception as e:
                logger.error(f"Error retrieving topic '{topic}' from web: {e}")
        
        return all_docs[:max_sources]
    
    def enhance_prompt_with_knowledge(self, prompt: str, knowledge_sources: List[Dict[str, Any]], 
                                     xray_type: str) -> str:
        """
        Enhance prompt with retrieved knowledge intelligently
        
        Args:
            prompt: Original prompt
            knowledge_sources: Retrieved knowledge
            xray_type: Type of X-ray
            
        Returns:
            Enhanced prompt
        """
        if not knowledge_sources:
            return prompt
        
        # Build context section
        context_section = f"\n\n## Medical Knowledge for {xray_type.replace('_', ' ').title()} X-ray Analysis:\n"
        
        for i, doc in enumerate(knowledge_sources, 1):
            source_name = doc.get('source', 'Medical Database')
            context_section += f"\n**Source {i} ({source_name}):**\n"
            context_section += f"{doc['content'][:500]}...\n"
        
        # Create enhanced prompt with context-aware instructions
        enhanced_prompt = f"""{prompt}

{context_section}

## Analysis Instructions:
You are analyzing a {xray_type.replace('_', ' ')} X-ray. Use the medical knowledge above ONLY if it's relevant to this specific type of X-ray. 
Prioritize what you actually see in the image over the provided context.
"""
        
        return enhanced_prompt
