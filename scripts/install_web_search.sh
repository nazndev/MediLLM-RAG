#!/bin/bash

# Setup script for installing DuckDuckGo search dependency
# Run this to enable web crawling capabilities

echo "=================================="
echo "Installing DuckDuckGo Search API"
echo "=================================="

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# Install duckduckgo-search
echo "Installing duckduckgo-search..."
pip install duckduckgo-search>=4.0.0

echo ""
echo "✅ DuckDuckGo Search API installed successfully!"
echo ""
echo "Now your RAG system can:"
echo "  🔍 Search medical information from trusted sources"
echo "  📡 Fetch real-time medical knowledge"
echo "  🌐 Access NIH, WHO, Mayo Clinic, and more"
echo ""
echo "The Agentic RAG will automatically use web search when needed."
echo "=================================="
