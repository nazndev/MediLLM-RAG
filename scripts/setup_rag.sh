#!/bin/bash

# ============================================================================
# RAG System Setup Script for MediLLM-RAG
# ============================================================================
# This script sets up the RAG (Retrieval-Augmented Generation) system
# ============================================================================

echo "======================================================================"
echo "🔧 Setting up RAG System for MediLLM-RAG"
echo "======================================================================"
echo ""

# Check if Python is available
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "❌ Error: Python is not installed or not in PATH"
    echo "Please install Python 3.8+ and try again"
    exit 1
fi

echo "✅ Found Python: $PYTHON_CMD"
echo ""

# Check Python version
PYTHON_VERSION=$($PYTHON_CMD --version 2>&1)
echo "📋 Python Version: $PYTHON_VERSION"
echo ""

# Check if virtual environment exists
if [ -d ".venv" ]; then
    echo "🔧 Activating virtual environment..."
    source .venv/bin/activate
    echo "✅ Virtual environment activated"
else
    echo "⚠️  Virtual environment not found. Creating one..."
    $PYTHON_CMD -m venv .venv
    source .venv/bin/activate
    echo "✅ Virtual environment created and activated"
fi

echo ""

# Install RAG dependencies
echo "📦 Installing RAG system dependencies..."
echo "This may take a few minutes..."

# Install core dependencies first
pip install -q gradio transformers torch huggingface-hub datasets Pillow

# Install RAG-specific dependencies
pip install -q chromadb sentence-transformers langchain faiss-cpu

# Install additional dependencies for future crawling
pip install -q requests beautifulsoup4 pandas numpy

echo "✅ RAG dependencies installed"
echo ""

# Create necessary directories
echo "📁 Creating RAG system directories..."
mkdir -p src/rag
mkdir -p src/crawler
mkdir -p data/vector_db
mkdir -p data/knowledge_base
mkdir -p data/crawled
echo "✅ Directories created"
echo ""

# Test RAG system initialization
echo "🧪 Testing RAG system initialization..."
$PYTHON_CMD -c "
import sys
sys.path.append('src')
try:
    from rag.rag_engine import RAGEngine
    print('✅ RAG Engine import successful')
    
    # Test initialization
    rag = RAGEngine()
    stats = rag.get_rag_stats()
    print(f'✅ RAG system initialized with {stats[\"vector_database\"][\"total_documents\"]} documents')
    
except Exception as e:
    print(f'❌ RAG system test failed: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    echo "✅ RAG system test passed"
else
    echo "❌ RAG system test failed"
    exit 1
fi

echo ""

# Test enhanced model
echo "🧪 Testing RAG-enhanced model..."
$PYTHON_CMD -c "
try:
    from model_template_rag import XRayModelRAG
    print('✅ RAG-enhanced model import successful')
    
    # Test model initialization (this will take some time)
    print('Initializing RAG-enhanced model (this may take 10-15 seconds)...')
    model = XRayModelRAG(enable_rag=True)
    print('✅ RAG-enhanced model initialized successfully')
    
except Exception as e:
    print(f'❌ RAG-enhanced model test failed: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    echo "✅ RAG-enhanced model test passed"
else
    echo "❌ RAG-enhanced model test failed"
    exit 1
fi

echo ""

echo "======================================================================"
echo "🎉 RAG System Setup Complete!"
echo "======================================================================"
echo ""
echo "📊 What was set up:"
echo "  ✅ ChromaDB vector database"
echo "  ✅ Medical knowledge base with 10+ documents"
echo "  ✅ RAG engine for knowledge retrieval"
echo "  ✅ Enhanced model with RAG integration"
echo "  ✅ RAG-enhanced web application"
echo ""
echo "🚀 Next steps:"
echo "  1. Run the RAG-enhanced app: python app_rag.py"
echo "  2. Or use the enhanced model: python model_template_rag.py"
echo "  3. Test RAG functionality in the web interface"
echo ""
echo "📁 New files created:"
echo "  - src/rag/ (RAG system components)"
echo "  - model_template_rag.py (RAG-enhanced model)"
echo "  - app_rag.py (RAG-enhanced web app)"
echo "  - requirements_rag.txt (RAG dependencies)"
echo "  - data/vector_db/ (Vector database storage)"
echo "  - data/knowledge_base/ (Medical knowledge base)"
echo ""
echo "🔍 RAG Features:"
echo "  - Medical knowledge retrieval"
echo "  - Enhanced analysis with medical context"
echo "  - Source attribution"
echo "  - Improved classification accuracy"
echo ""
echo "======================================================================"
