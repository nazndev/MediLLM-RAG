#!/bin/bash
# Quick Start Script for MediLLM-RAG Project
# Provides easy access to all applications

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo "📦 Activating virtual environment..."
    source .venv/bin/activate
elif [ -d "venv" ]; then
    echo "📦 Activating virtual environment..."
    source venv/bin/activate
fi

# Detect Python command (python3 or python)
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "❌ Error: Python not found!"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

echo "=================================="
echo "  MediLLM-RAG Quick Start"
echo "=================================="
echo ""
echo "Select an option:"
echo ""
echo "Setup & Installation:"
echo "  1) Install Dependencies"
echo "  2) Setup RAG System"
echo "  3) Install Web Search (DuckDuckGo API)"
echo "  4) Download Test Dataset"
echo ""
echo "Run Applications:"
echo "  5) Standard App (No RAG)"
echo "  6) RAG App (With Medical Knowledge)"
echo "  7) Unified App (Compare Both)"
echo ""
echo "Testing & Verification:"
echo "  8) Run Tests"
echo "  9) Verify Installation"
echo ""
read -p "Enter choice [1-9]: " choice

case $choice in
    1)
        echo "📦 Installing Dependencies..."
        echo ""
        echo "Installing base requirements..."
        $PYTHON_CMD -m pip install -r requirements.txt
        echo ""
        echo "Installing RAG requirements..."
        $PYTHON_CMD -m pip install -r requirements_rag.txt
        echo ""
        echo "✅ All dependencies installed!"
        ;;
    2)
        echo "⚙️  Setting up RAG System..."
        bash scripts/setup_rag.sh
        ;;
    3)
        echo "🔍 Installing Web Search (DuckDuckGo API)..."
        bash scripts/install_web_search.sh
        ;;
    4)
        echo "📥 Downloading Test Dataset..."
        bash scripts/download_test_data.sh
        ;;
    5)
        echo "🚀 Launching Standard App (No RAG)..."
        $PYTHON_CMD -m apps.app_standard
        ;;
    6)
        echo "🚀 Launching RAG App (With Medical Knowledge)..."
        $PYTHON_CMD -m apps.app_rag
        ;;
    7)
        echo "🚀 Launching Unified App (Compare Both)..."
        $PYTHON_CMD -m apps.app_unified
        ;;
    8)
        echo "🧪 Running Tests..."
        $PYTHON_CMD -m tests.test_rag
        ;;
    9)
        echo "✅ Verifying Installation..."
        echo ""
        echo "Checking Python version..."
        $PYTHON_CMD --version
        echo ""
        echo "Checking installed packages..."
        $PYTHON_CMD -m pip list | grep -E "gradio|transformers|torch|chromadb|duckduckgo"
        echo ""
        echo "Checking RAG system..."
        if [ -d "data/vector_db" ]; then
            echo "✅ Vector database exists"
        else
            echo "❌ Vector database not found - run option 2 (Setup RAG System)"
        fi
        ;;
    *)
        echo "❌ Invalid choice. Please run again and select 1-9."
        exit 1
        ;;
esac
