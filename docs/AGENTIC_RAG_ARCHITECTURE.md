# Agentic RAG System with Web Crawling

## Architecture Overview

The enhanced RAG system now includes intelligent, autonomous knowledge retrieval capabilities:

```
┌─────────────────────────────────────────────────────────────┐
│                    User uploads X-ray image                  │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Image Metadata Extraction                       │
│  • Aspect ratio analysis                                     │
│  • X-ray type detection (chest/bone/limb/etc)               │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Agentic RAG Agent                          │
│  🤖 Makes intelligent decisions:                             │
│     1. Analyzes prompt + image metadata                      │
│     2. Extracts relevant medical topics                      │
│     3. Checks local knowledge base relevance                 │
│     4. Decides: Use local KB? Use web? Both?                │
└─────────────┬───────────────────────────┬───────────────────┘
              │                           │
              ▼                           ▼
┌──────────────────────────┐   ┌─────────────────────────────┐
│   Local Knowledge Base   │   │   Web Crawler (DuckDuckGo)  │
│   • Vector Database      │   │   • NIH, WHO, Mayo Clinic   │
│   • Pre-curated content  │   │   • Radiopaedia            │
│   • Fast retrieval       │   │   • Real-time search       │
└──────────┬───────────────┘   └──────────┬──────────────────┘
           │                              │
           └──────────┬───────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Knowledge Fusion & Filtering                    │
│  • Combines local + web sources                              │
│  • Filters by relevance score (> 0.3)                       │
│  • Ranks by reliability and recency                          │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│           Context-Aware Prompt Enhancement                   │
│  • Adds only relevant knowledge to prompt                    │
│  • Instructs model about X-ray type                         │
│  • Prioritizes image observation over context               │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                 FastVLM Model Analysis                       │
│  • Vision-Language understanding                             │
│  • Enhanced with relevant medical knowledge                  │
│  • Accurate, type-specific analysis                         │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. **Web Crawler** (`src/rag/web_crawler.py`)

**Purpose**: Fetch real-time medical knowledge from trusted sources

**Features**:
- **DuckDuckGo API Integration**: Intelligent web search
- **Trusted Domain Filtering**: Only uses reliable medical sources:
  - `nih.gov` (National Institutes of Health)
  - `who.int` (World Health Organization)
  - `mayoclinic.org` (Mayo Clinic)
  - `clevelandclinic.org` (Cleveland Clinic)
  - `radiopaedia.org` (Radiology reference)
  - `ncbi.nlm.nih.gov` (PubMed)
  - And more...
- **Content Extraction**: Scrapes and extracts relevant paragraphs
- **Caching**: Reduces redundant API calls
- **Fallback Mode**: Uses pre-curated content if web unavailable

**Usage**:
```python
crawler = MedicalWebCrawler(cache_enabled=True)
results = crawler.search_medical_topic("bone fracture", max_sources=3)
```

### 2. **Agentic RAG** (`src/rag/agentic_rag.py`)

**Purpose**: Autonomous decision-making for knowledge retrieval

**Agent Intelligence**:
1. **Image Analysis**: Determines X-ray type from metadata
2. **Topic Extraction**: Identifies relevant medical topics
3. **Relevance Assessment**: Checks if local KB has good matches
4. **Decision Making**: 
   - Local KB relevant (score > 0.3) → Use local only
   - Local KB poor (score < 0.2) → Use web crawler
   - Medium relevance → Use both sources

**Decision Flow**:
```python
if local_kb_relevance > 0.3:
    use_local_kb = True
    use_web = False
elif local_kb_relevance < 0.2:
    use_local_kb = False
    use_web = True
else:
    use_local_kb = True
    use_web = True  # Use both
```

**Usage**:
```python
agent = AgenticRAG()
result = agent.retrieve_knowledge(
    prompt="Analyze this X-ray",
    image_metadata={'type': 'bone', 'aspect_ratio': 0.5}
)
```

### 3. **Enhanced RAG Engine** (`src/rag/rag_engine.py`)

**Purpose**: Orchestrates the entire RAG pipeline

**Modes**:
- **Agentic Mode** (default): Uses intelligent agent for decisions
- **Standard Mode** (fallback): Original RAG behavior

**Features**:
- Automatic mode selection based on metadata availability
- Seamless integration with both local KB and web crawler
- Error handling with graceful degradation

**Usage**:
```python
rag_engine = RAGEngine(use_agentic_rag=True)
result = rag_engine.rag_analyze(
    prompt="Analyze this chest X-ray",
    image_metadata={'type': 'chest', 'aspect_ratio': 1.0}
)
```

## Installation

### Install DuckDuckGo Search API:

```bash
# Option 1: Run the setup script
./scripts/install_web_search.sh

# Option 2: Manual installation
pip install duckduckgo-search>=4.0.0

# Option 3: Install all RAG dependencies
pip install -r requirements_rag.txt
```

## Folder Structure

```
src/rag/
├── __init__.py                 # Package initialization
├── agentic_rag.py             # 🤖 Intelligent agent for decisions
├── knowledge_base.py          # Pre-curated medical knowledge
├── rag_engine.py              # Main RAG orchestrator
├── vector_db.py               # ChromaDB vector database
└── web_crawler.py             # 📡 DuckDuckGo-powered web search
```

## How It Works

### Example: Leg X-ray Analysis

1. **User uploads leg X-ray**
   - Aspect ratio: 0.4 (very tall → limb/bone)

2. **Agent analyzes**:
   ```
   Image type: limb_or_bone
   Topics: ['leg', 'bone', 'fracture']
   Local KB relevance: 0.15 (LOW)
   Decision: Use web crawler
   ```

3. **Web crawler fetches**:
   ```
   DuckDuckGo search: "leg bone fracture X-ray radiology medical"
   Filters to trusted domains (NIH, Mayo Clinic)
   Extracts content from top 3 results
   ```

4. **Knowledge fusion**:
   ```
   Source 1: NIH - Lower extremity fractures (relevance: 0.85)
   Source 2: Mayo Clinic - Leg bone anatomy (relevance: 0.78)
   Source 3: Radiopaedia - Tibial fractures (relevance: 0.72)
   ```

5. **Prompt enhancement**:
   ```
   Original: "Analyze this X-ray"
   Enhanced: "Analyze this limb_or_bone X-ray
   
   Medical Knowledge:
   - NIH: Lower extremity fractures typically show...
   - Mayo: Leg bones include tibia, fibula...
   
   Instructions: Analyze the actual bones you see in this leg X-ray..."
   ```

6. **Result**: ✅ Accurate leg X-ray analysis with bone-specific knowledge

### Example: Chest X-ray Analysis

1. **User uploads chest X-ray**
   - Aspect ratio: 1.1 (square → chest)

2. **Agent analyzes**:
   ```
   Image type: chest
   Topics: ['chest', 'lung', 'thorax']
   Local KB relevance: 0.65 (HIGH)
   Decision: Use local KB only
   ```

3. **Local KB retrieval**:
   ```
   Source 1: Pneumonia patterns (relevance: 0.72)
   Source 2: Normal chest findings (relevance: 0.68)
   ```

4. **Result**: ✅ Fast, accurate chest analysis using cached knowledge

## Performance Metrics

| Scenario | Local KB | Web Crawler | Response Time | Accuracy |
|----------|----------|-------------|---------------|----------|
| Chest X-ray (common) | ✅ | ❌ | ~5-8 sec | High |
| Leg X-ray (uncommon) | ❌ | ✅ | ~10-15 sec | High |
| Skull X-ray (rare) | ❌ | ✅ | ~12-18 sec | Medium-High |
| Chest + complications | ✅ | ✅ | ~15-20 sec | Very High |

## Configuration

### Enable/Disable Features:

```python
# Disable agentic RAG (use standard mode)
rag_engine = RAGEngine(use_agentic_rag=False)

# Disable web crawler caching
crawler = MedicalWebCrawler(cache_enabled=False)

# Adjust relevance thresholds
agent.relevance_threshold = 0.4  # Higher = more selective
agent.use_web_crawler_threshold = 0.3  # Lower = use web more often
```

## Troubleshooting

**Issue**: Web crawler not working
- **Solution**: Install `duckduckgo-search`: `pip install duckduckgo-search`

**Issue**: All results from fallback, no web results
- **Solution**: Check internet connection. The system gracefully falls back to curated content.

**Issue**: Slow performance
- **Solution**: Enable caching (`cache_enabled=True`) or reduce `max_sources`

**Issue**: Irrelevant results
- **Solution**: Increase `relevance_threshold` in AgenticRAG settings

## Future Enhancements

- [ ] PubMed API integration for research papers
- [ ] Wikipedia API (proper API instead of scraping)
- [ ] User feedback loop for relevance tuning
- [ ] Multi-language support
- [ ] Real-time knowledge base updates
- [ ] Specialized crawlers for different X-ray types

## Security & Privacy

- ✅ Only queries trusted medical domains
- ✅ No patient data sent to external APIs
- ✅ Anonymous search queries
- ✅ Respects robots.txt
- ✅ Rate limiting to avoid server overload
