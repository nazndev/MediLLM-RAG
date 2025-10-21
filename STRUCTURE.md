# Project Structure Documentation

## Overview

This document describes the new, properly organized structure of the MediLLM-RAG project. All imports have been updated to use the modular structure.

## Directory Structure

```
Xray-DataSet/                      # Project root
│
├── README.md                      # Main project documentation
├── requirements.txt               # Core Python dependencies
├── requirements_rag.txt           # RAG-specific dependencies
├── .gitignore                     # Git ignore rules
├── start.sh                       # Interactive launcher script
│
├── apps/                          # Web applications
│   ├── __init__.py
│   ├── app_standard.py           # Standard FastVLM web UI
│   ├── app_rag.py                # RAG-enhanced web UI
│   └── app_unified.py            # Unified interface (both modes)
│
├── models/                        # Model implementations
│   ├── __init__.py
│   ├── model_template.py         # Standard FastVLM wrapper
│   └── model_template_rag.py     # RAG-enhanced model wrapper
│
├── src/                           # Core source code
│   └── rag/                      # RAG system components
│       ├── __init__.py
│       ├── vector_db.py          # ChromaDB vector database
│       ├── knowledge_base.py     # Medical knowledge base
│       └── rag_engine.py         # RAG orchestration engine
│
├── utils/                         # Utility functions
│   ├── __init__.py
│   └── dataset_loader.py         # Dataset loading utilities
│
├── scripts/                       # Shell scripts
│   ├── download_test_data.sh     # Download chest X-ray test dataset
│   ├── setup_rag.sh              # Setup RAG system
│   └── start.sh                  # Legacy start script (moved to root)
│
├── tests/                         # Test files
│   ├── __init__.py
│   └── test_rag.py               # RAG system comprehensive tests
│
├── docs/                          # Documentation
│   ├── README.md                 # Original main documentation
│   ├── RAG_README.md             # RAG-specific documentation
│   ├── PROJECT_STATUS.md         # Current project status
│   └── PROJECT_SUMMARY.md        # Project summary
│
├── data/                          # Data storage (gitignored)
│   ├── vector_db/                # ChromaDB vector database storage
│   └── knowledge_base/           # Medical knowledge base files
│
└── chest_xray_data/              # Test dataset (gitignored)
    └── test/                     # 582 test images
        ├── NORMAL/               # 171 normal chest X-rays
        └── PNEUMONIA/            # 411 pneumonia chest X-rays
```

## Import Patterns

### From Apps

```python
# apps/app_standard.py, apps/app_rag.py, apps/app_unified.py
from models.model_template import XRayModel
from models.model_template_rag import XRayModelRAG
from utils.dataset_loader import load_test_dataset
```

### From Models

```python
# models/model_template.py, models/model_template_rag.py
from utils.dataset_loader import load_test_dataset  # When needed
from src.rag.rag_engine import RAGEngine            # In RAG model
from src.rag.vector_db import VectorDatabase        # In RAG model
```

### From Tests

```python
# tests/test_rag.py
from models.model_template_rag import XRayModelRAG
from utils.dataset_loader import load_test_dataset
from src.rag.vector_db import VectorDatabase
from src.rag.knowledge_base import MedicalKnowledgeBase
from src.rag.rag_engine import RAGEngine
```

### From Scripts (when importing)

```python
# When running Python from scripts
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.dataset_loader import load_test_dataset
```

## Running Applications

### Command Line

```bash
# From project root

# Standard app
python -m apps.app_standard

# RAG app
python -m apps.app_rag

# Unified app
python -m apps.app_unified

# Run tests
python -m tests.test_rag
```

### Using Start Script

```bash
# Interactive launcher
./start.sh

# Or from anywhere
bash start.sh
```

### Using Scripts

```bash
# Download dataset
bash scripts/download_test_data.sh

# Setup RAG
bash scripts/setup_rag.sh
```

## Module Organization

### apps/

Web applications using Gradio framework. Each app is self-contained and can run independently.

- **app_standard.py**: Basic FastVLM analysis without RAG
- **app_rag.py**: RAG-enhanced analysis with medical knowledge retrieval
- **app_unified.py**: Combined interface showing both modes side-by-side

### models/

Model wrapper classes that handle:
- Model loading and initialization
- Image preprocessing
- Inference
- Post-processing
- Classification logic

### src/rag/

RAG system components:
- **vector_db.py**: ChromaDB integration for semantic search
- **knowledge_base.py**: Medical literature and knowledge management
- **rag_engine.py**: Orchestration of retrieval and generation

### utils/

Shared utilities:
- **dataset_loader.py**: Load test dataset from chest_xray_data/

### tests/

Test suites:
- **test_rag.py**: Comprehensive testing of RAG components

### scripts/

Automation scripts:
- **download_test_data.sh**: Downloads test dataset from Hugging Face
- **setup_rag.sh**: Initializes RAG system (vector DB, knowledge base)

### docs/

All documentation files (markdown):
- Technical documentation
- User guides
- Project status and summaries

## Best Practices

### Adding New Modules

1. Place in appropriate directory based on function
2. Create `__init__.py` if creating new package
3. Use relative imports within package
4. Use absolute imports from root for cross-package

### Running Code

Always run from project root:
```bash
cd /path/to/Xray-DataSet
python -m apps.app_standard  # ✅ Correct
```

Not:
```bash
cd apps
python app_standard.py  # ❌ Wrong (imports will fail)
```

### Adding Dependencies

- Core dependencies → `requirements.txt`
- RAG-specific → `requirements_rag.txt`
- Document in relevant README

### Testing Changes

```bash
# Test imports
python -c "from models.model_template import XRayModel; print('✅ OK')"

# Test apps
python -m apps.app_standard  # Will launch Gradio

# Test RAG
python -m tests.test_rag
```

## Migration Notes

### What Changed

**Before** (flat structure):
```
app.py
model_template.py
use_test_dataset.py
```

**After** (modular structure):
```
apps/app_standard.py
models/model_template.py
utils/dataset_loader.py
```

### Import Changes

**Old**:
```python
from model_template import XRayModel
from use_test_dataset import load_test_dataset
```

**New**:
```python
from models.model_template import XRayModel
from utils.dataset_loader import load_test_dataset
```

### All Files Updated

- ✅ apps/app_standard.py
- ✅ apps/app_rag.py
- ✅ apps/app_unified.py
- ✅ models/model_template.py
- ✅ models/model_template_rag.py
- ✅ tests/test_rag.py

### No Breaking Changes

All existing functionality preserved:
- ✅ Standard FastVLM analysis
- ✅ RAG-enhanced analysis
- ✅ Unified interface
- ✅ Test suite
- ✅ Scripts

## Quick Reference

### Launch Apps

```bash
./start.sh                    # Interactive menu
python -m apps.app_standard  # Standard mode
python -m apps.app_rag       # RAG mode
python -m apps.app_unified   # Both modes
```

### Run Tests

```bash
python -m tests.test_rag     # Full RAG tests
```

### Setup

```bash
bash scripts/download_test_data.sh  # Get dataset
bash scripts/setup_rag.sh           # Setup RAG
```

### Development

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements_rag.txt

# Verify structure
ls -R apps/ models/ src/ utils/ tests/

# Test imports
python -c "from models.model_template import XRayModel"
python -c "from utils.dataset_loader import load_test_dataset"
```

---

**Structure Version**: 2.0  
**Last Updated**: October 21, 2025  
**Status**: ✅ Fully Migrated and Tested
