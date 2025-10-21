# MediLLM-RAG: X-Ray Analysis with Vision-Language Model

Advanced medical imaging analysis system combining Apple's FastVLM with Retrieval-Augmented Generation (RAG) for enhanced chest X-ray interpretation.

## 🚀 Quick Start

### Standard Mode (FastVLM only)
```bash
python -m apps.app_standard
```

### RAG-Enhanced Mode (FastVLM + Medical Knowledge)
```bash
python -m apps.app_rag
```

### Unified Mode (Both in one interface)
```bash
python -m apps.app_unified
```

## 📁 Project Structure

```
Xray-DataSet/
├── apps/                          # Web applications
│   ├── app_standard.py           # Standard FastVLM interface
│   ├── app_rag.py                # RAG-enhanced interface
│   └── app_unified.py            # Combined interface
│
├── models/                        # Model implementations
│   ├── model_template.py         # Standard FastVLM wrapper
│   └── model_template_rag.py     # RAG-enhanced model
│
├── src/                           # Core source code
│   └── rag/                      # RAG system components
│       ├── vector_db.py          # ChromaDB vector database
│       ├── knowledge_base.py     # Medical knowledge base
│       └── rag_engine.py         # RAG orchestration
│
├── utils/                         # Utility functions
│   └── dataset_loader.py         # Dataset loading utilities
│
├── scripts/                       # Shell scripts
│   ├── download_test_data.sh     # Download test dataset
│   ├── setup_rag.sh              # Setup RAG system
│   └── start.sh                  # Quick start script
│
├── tests/                         # Test files
│   └── test_rag.py               # RAG system tests
│
├── docs/                          # Documentation
│   ├── README.md                 # Main documentation
│   ├── RAG_README.md             # RAG-specific docs
│   ├── PROJECT_STATUS.md         # Project status
│   └── PROJECT_SUMMARY.md        # Project summary
│
├── data/                          # Data storage
│   ├── vector_db/                # Vector database storage
│   └── knowledge_base/           # Medical knowledge files
│
└── chest_xray_data/              # Test dataset
    └── test/                     # 582 test images
        ├── NORMAL/               # 171 normal X-rays
        └── PNEUMONIA/            # 411 pneumonia X-rays
```

## ✨ Features

### Standard Mode
- 🔬 Natural language X-ray analysis
- 🎯 Binary classification (NORMAL/ABNORMAL)
- 💬 Custom prompts for specific questions
- 📊 Confidence scoring

### RAG-Enhanced Mode
- 📚 Medical knowledge retrieval
- 🧠 Context-aware responses
- 📖 Source attribution
- 🎓 Improved accuracy with medical literature

### Unified Mode
- 🔄 Side-by-side comparison
- 📈 Performance comparison
- 🎛️ Mode switching
- 📊 Detailed analysis comparison

## 🛠️ Setup

### 1. Download Test Dataset
```bash
bash scripts/download_test_data.sh
```

### 2. Setup RAG System (Optional)
```bash
bash scripts/setup_rag.sh
```

### 3. Run Tests
```bash
python -m tests.test_rag
```

## 💻 Usage Examples

### Python API - Standard Model
```python
from models.model_template import XRayModel

# Initialize model
model = XRayModel()

# Analyze X-ray
analysis = model.analyze_xray(
    'xray.jpg',
    prompt='Describe any abnormalities'
)

# Classify
prediction, confidence, details = model.classify_xray('xray.jpg')
```

### Python API - RAG Model
```python
from models.model_template_rag import XRayModelRAG

# Initialize with RAG
model = XRayModelRAG(enable_rag=True)

# RAG-enhanced analysis
analysis = model.analyze_xray(
    'xray.jpg',
    prompt='Analyze for pneumonia',
    use_rag=True
)

# Get RAG stats
stats = model.get_rag_stats()
```

## 📊 Dataset

- **Source**: keremberke/chest-xray-classification (Hugging Face)
- **Test Set**: 582 images
  - NORMAL: 171 images (29.4%)
  - PNEUMONIA: 411 images (70.6%)
- **Format**: 640x640 RGB JPEG
- **Size**: ~21 MB

## 🤖 Models

### Apple FastVLM-0.5B
- **Type**: Vision-Language Model
- **Parameters**: ~0.8B
- **Architecture**: FastViTHD + Qwen2-0.5B
- **Capabilities**: Image understanding, visual QA, detailed reasoning

### RAG Enhancement
- **Vector DB**: ChromaDB
- **Embeddings**: Sentence transformers
- **Knowledge Base**: Medical literature (10+ documents)
- **Retrieval**: Semantic search with relevance scoring

## 📦 Dependencies

### Core
- Python 3.7+
- transformers
- torch
- gradio
- accelerate
- timm

### RAG-specific
- chromadb
- sentence-transformers
- langchain
- pypdf

See `requirements_rag.txt` for complete list.

## ⚠️ Disclaimer

**For Educational and Research Purposes Only**

- Not FDA approved or clinically validated
- General-purpose VLM, not medical-specific
- Should NOT replace professional medical diagnosis
- Always consult qualified healthcare professionals

## 📚 Documentation

- [Main Documentation](docs/README.md)
- [RAG System Guide](docs/RAG_README.md)
- [Project Status](docs/PROJECT_STATUS.md)
- [Project Summary](docs/PROJECT_SUMMARY.md)

## 🧪 Testing

```bash
# Test all RAG components
python -m tests.test_rag

# Test vector database
python -m src.rag.vector_db

# Test knowledge base
python -m src.rag.knowledge_base
```

## 🚀 Quick Commands

```bash
# Standard app
python -m apps.app_standard

# RAG app
python -m apps.app_rag

# Unified app
python -m apps.app_unified

# Run tests
python -m tests.test_rag

# Setup RAG
bash scripts/setup_rag.sh

# Download data
bash scripts/download_test_data.sh
```

## 📈 Project Status

- ✅ FastVLM Integration
- ✅ Web Interface
- ✅ RAG System
- ✅ Medical Knowledge Base
- ✅ Vector Database
- ✅ Test Suite
- 🔄 Phase 2: Enhanced RAG with web crawling (in progress)

## 👨‍💻 Development

**Course**: CSE596 - Advanced Topics  
**Institution**: NSU (North South University)  
**Date**: October 2025  
**Phase**: 2 (RAG Enhancement)

## 📄 License

Educational Use Only

---

**Last Updated**: October 21, 2025  
**Version**: 2.0 (RAG-Enhanced)
