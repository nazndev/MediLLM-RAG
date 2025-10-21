#!/bin/bash

# ============================================================================
# MediLLM-RAG Application Startup Script
# ============================================================================
# This script sets up the environment and starts the X-Ray Analysis application
# ============================================================================

echo "======================================================================"
echo "🚀 Starting MediLLM-RAG: X-Ray Analysis Application"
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
    
    echo ""
    echo "📦 Installing required packages..."
    pip install -q gradio transformers torch huggingface-hub datasets Pillow
    echo "✅ Packages installed"
fi

echo ""

# Check if test dataset exists
if [ ! -d "chest_xray_data/test" ]; then
    echo "📥 Test dataset not found. Downloading..."
    if [ -f "download_test_data.sh" ]; then
        bash download_test_data.sh
    else
        echo "❌ Error: download_test_data.sh not found"
        exit 1
    fi
    echo "✅ Test dataset downloaded"
    echo ""
fi

# Check if required files exist
if [ ! -f "app.py" ]; then
    echo "❌ Error: app.py not found"
    exit 1
fi

if [ ! -f "model_template.py" ]; then
    echo "❌ Error: model_template.py not found"
    exit 1
fi

echo "✅ All required files found"
echo ""

# Start the application
echo "======================================================================"
echo "🎯 Starting X-Ray Analysis Web Application..."
echo "======================================================================"
echo ""
echo "📱 The application will be available at: http://127.0.0.1:7860"
echo "⏳ Loading the FastVLM model (this may take 10-15 seconds)..."
echo ""
echo "🛑 Press Ctrl+C to stop the application"
echo ""

# Check if port 7860 is in use and find alternative
PORT=7860
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "⚠️  Port $PORT is in use. Trying alternative ports..."
    for alt_port in 7861 7862 7863 7864 7865; do
        if ! lsof -Pi :$alt_port -sTCP:LISTEN -t >/dev/null 2>&1; then
            PORT=$alt_port
            echo "✅ Using port $PORT instead"
            break
        fi
    done
    export GRADIO_SERVER_PORT=$PORT
fi

# Run the application
$PYTHON_CMD app.py

echo ""
echo "======================================================================"
echo "👋 Application stopped. Thank you for using MediLLM-RAG!"
echo "======================================================================"
