"""
Web Crawler for Medical Knowledge Retrieval
Fetches relevant medical information from trusted sources using DuckDuckGo API
"""

import requests
from typing import List, Dict, Any, Optional
import logging
from bs4 import BeautifulSoup
import time
import hashlib

try:
    from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False
    logging.warning("duckduckgo-search not installed. Web search will use fallback mode.")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalWebCrawler:
    """
    Web crawler for fetching medical knowledge from trusted sources
    Uses DuckDuckGo API for intelligent search
    """
    
    def __init__(self, cache_enabled: bool = True):
        """
        Initialize medical web crawler
        
        Args:
            cache_enabled: Whether to cache fetched content
        """
        self.cache_enabled = cache_enabled
        self.cache = {}
        
        # Trusted medical domains for filtering search results
        self.trusted_domains = [
            'nih.gov',
            'who.int',
            'mayoclinic.org',
            'clevelandclinic.org',
            'hopkinsmedicine.org',
            'medlineplus.gov',
            'radiopaedia.org',
            'uptodate.com',
            'ncbi.nlm.nih.gov',
            'wikipedia.org'  # For general medical topics
        ]
        
        # User agent for requests
        self.headers = {
            'User-Agent': 'MediLLM-RAG Educational Research Bot 1.0'
        }
        
        # Check if DuckDuckGo search is available
        self.use_ddg = DDGS_AVAILABLE
        
        logger.info(f"Medical Web Crawler initialized (DuckDuckGo: {self.use_ddg})")
    
    def search_medical_topic(self, topic: str, max_sources: int = 3) -> List[Dict[str, Any]]:
        """
        Search for medical information about a specific topic using DuckDuckGo
        
        Args:
            topic: Medical topic to search (e.g., 'pneumonia', 'bone fracture')
            max_sources: Maximum number of sources to fetch
            
        Returns:
            List of fetched medical knowledge documents
        """
        results = []
        
        try:
            # Generate cache key
            cache_key = self._generate_cache_key(topic)
            
            # Check cache first
            if self.cache_enabled and cache_key in self.cache:
                logger.info(f"Retrieved '{topic}' from cache")
                return self.cache[cache_key]
            
            # Use DuckDuckGo search if available
            if self.use_ddg:
                ddg_results = self._search_with_duckduckgo(topic, max_sources)
                results.extend(ddg_results)
                logger.info(f"DuckDuckGo found {len(ddg_results)} results for '{topic}'")
            
            # If no results from DuckDuckGo or not available, use fallback
            if len(results) < max_sources:
                fallback_results = self._get_fallback_medical_content(topic)
                results.extend(fallback_results[:max_sources - len(results)])
                if fallback_results:
                    logger.info(f"Added {len(fallback_results)} fallback results for '{topic}'")
            
            # Cache results
            if self.cache_enabled:
                self.cache[cache_key] = results[:max_sources]
            
            logger.info(f"Retrieved {len(results[:max_sources])} total sources for topic: {topic}")
            return results[:max_sources]
            
        except Exception as e:
            logger.error(f"Error searching for topic '{topic}': {e}")
            # Return fallback on error
            return self._get_fallback_medical_content(topic)[:max_sources]
    
    def _search_with_duckduckgo(self, topic: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """
        Search medical information using DuckDuckGo API
        
        Args:
            topic: Medical topic to search
            max_results: Maximum number of results
            
        Returns:
            List of search results with content
        """
        if not self.use_ddg:
            return []
        
        results = []
        
        try:
            # Create search query optimized for medical content
            search_query = f"{topic} X-ray radiology medical"
            
            # Initialize DuckDuckGo search
            with DDGS() as ddgs:
                # Search for text results
                search_results = list(ddgs.text(
                    search_query,
                    max_results=max_results * 2  # Get extra to filter by domain
                ))
            
            # Filter and process results
            for result in search_results[:max_results * 2]:
                # Check if result is from trusted domain
                is_trusted = any(domain in result.get('href', '') for domain in self.trusted_domains)
                
                if is_trusted:
                    # Extract content
                    content = self._extract_content_from_url(result.get('href', ''))
                    
                    if content:
                        results.append({
                            'content': content,
                            'source': result.get('title', 'Medical Source'),
                            'url': result.get('href', ''),
                            'reliability': 'high' if any(d in result.get('href', '') for d in ['nih.gov', 'who.int', 'mayoclinic']) else 'medium',
                            'type': 'web_crawled',
                            'topic': topic.lower(),
                            'snippet': result.get('body', '')[:200]
                        })
                    else:
                        # If can't extract full content, use snippet
                        results.append({
                            'content': result.get('body', ''),
                            'source': result.get('title', 'Medical Source'),
                            'url': result.get('href', ''),
                            'reliability': 'medium',
                            'type': 'web_crawled',
                            'topic': topic.lower()
                        })
                    
                    if len(results) >= max_results:
                        break
            
            logger.info(f"DuckDuckGo search returned {len(results)} trusted results for '{topic}'")
            return results
            
        except Exception as e:
            logger.error(f"DuckDuckGo search failed for '{topic}': {e}")
            return []
    
    def _extract_content_from_url(self, url: str) -> Optional[str]:
        """
        Extract medical content from a URL
        
        Args:
            url: URL to extract content from
            
        Returns:
            Extracted content or None
        """
        try:
            # Make request with timeout
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Extract text from paragraphs
                paragraphs = soup.find_all('p', limit=5)
                content = '\n\n'.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                
                if content and len(content) > 100:
                    return content[:1500]  # Limit content length
            
            return None
            
        except Exception as e:
            logger.debug(f"Failed to extract content from {url}: {e}")
            return None
    
    def _get_fallback_medical_content(self, topic: str) -> List[Dict[str, Any]]:
        """
        Get fallback medical content for common topics
        This is a temporary solution - in production, implement real crawling
        
        Args:
            topic: Medical topic
            
        Returns:
            List of content dictionaries
        """
        topic_lower = topic.lower()
        
        # Expanded medical knowledge base
        fallback_knowledge = {
            'bone': [
                {
                    'content': """Bone X-rays (radiographs) are used to evaluate fractures, infections, arthritis, 
                    abnormal bone growths, and bone changes in metabolic conditions. Common findings include:
                    - Fractures: Visible breaks or cracks in the bone
                    - Dislocations: Misalignment of joints
                    - Bone spurs: Extra bone growth at joints
                    - Osteoporosis: Decreased bone density
                    - Osteomyelitis: Bone infection showing bone destruction""",
                    'source': 'Radiology Textbook - Bone Imaging',
                    'topic': 'bone',
                    'type': 'medical_reference'
                }
            ],
            'leg': [
                {
                    'content': """Lower extremity X-rays include imaging of the femur, tibia, fibula, ankle, and foot bones.
                    Common pathologies include:
                    - Tibial/fibular fractures: Common in trauma
                    - Ankle sprains: Soft tissue injury, may show avulsion fractures
                    - Stress fractures: Fine cracks from repetitive stress
                    - Joint effusions: Fluid in joint spaces
                    - Bone alignment: Assessment of proper bone positioning""",
                    'source': 'Orthopedic Radiology Guide',
                    'topic': 'bone',
                    'type': 'medical_reference'
                }
            ],
            'foot': [
                {
                    'content': """Foot and ankle X-rays evaluate the tarsal bones, metatarsals, and phalanges.
                    Key structures and findings:
                    - Metatarsals: Five long bones of the foot
                    - Phalanges: Toe bones (14 in total)
                    - Tarsal bones: Calcaneus, talus, navicular, cuboid, cuneiforms
                    - Common injuries: Jones fracture, Lisfranc injury, stress fractures
                    - Arthritis: Joint space narrowing, osteophytes""",
                    'source': 'Podiatric Radiology Manual',
                    'topic': 'bone',
                    'type': 'medical_reference'
                }
            ],
            'fracture': [
                {
                    'content': """Fracture classifications on X-ray:
                    - Simple/Closed: Bone broken but skin intact
                    - Compound/Open: Bone breaks through skin
                    - Transverse: Straight across the bone
                    - Oblique: Diagonal fracture line
                    - Spiral: Twisting fracture
                    - Comminuted: Bone shattered into multiple pieces
                    - Greenstick: Incomplete fracture (common in children)""",
                    'source': 'Trauma Radiology Handbook',
                    'topic': 'bone',
                    'type': 'medical_reference'
                }
            ],
            'chest': [
                {
                    'content': """Chest X-ray interpretation includes assessment of:
                    - Lung fields: For consolidation, masses, pneumothorax
                    - Heart size: Cardiothoracic ratio
                    - Mediastinum: For masses or widening
                    - Pleural spaces: For effusions or thickening
                    - Bones: Ribs, clavicles, vertebrae
                    - Soft tissues: For emphysema or masses""",
                    'source': 'Chest Radiology Textbook',
                    'topic': 'chest',
                    'type': 'medical_reference'
                }
            ],
            'pneumonia': [
                {
                    'content': """Pneumonia on chest X-ray typically shows:
                    - Consolidation: Opacification of air spaces
                    - Air bronchograms: Air-filled bronchi visible against consolidated lung
                    - Lobar pattern: Affects one or more lobes
                    - Interstitial pattern: Reticular or nodular opacities
                    - Pleural effusion: Fluid in pleural space (common complication)
                    - Distribution: Focal, multifocal, or diffuse""",
                    'source': 'Pulmonary Radiology Guide',
                    'topic': 'pneumonia',
                    'type': 'medical_reference'
                }
            ]
        }
        
        # Try exact match first
        if topic_lower in fallback_knowledge:
            return fallback_knowledge[topic_lower]
        
        # Try partial matches
        for key, content in fallback_knowledge.items():
            if key in topic_lower or topic_lower in key:
                return content
        
        return []
    
    def _generate_cache_key(self, topic: str) -> str:
        """
        Generate cache key for a topic
        
        Args:
            topic: Medical topic
            
        Returns:
            Cache key string
        """
        return hashlib.md5(topic.lower().encode()).hexdigest()
    
    def clear_cache(self):
        """Clear the crawler cache"""
        self.cache = {}
        logger.info("Crawler cache cleared")
