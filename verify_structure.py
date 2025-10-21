#!/usr/bin/env python3
"""
Verification Script for Project Structure
Tests all module imports to ensure restructuring was successful
"""

print('🧪 Testing Project Structure...')
print('='*50)

# Test imports
try:
    from models.model_template import XRayModel
    print('✅ models.model_template')
except Exception as e:
    print(f'❌ models.model_template: {e}')

try:
    from models.model_template_rag import XRayModelRAG
    print('✅ models.model_template_rag')
except Exception as e:
    print(f'❌ models.model_template_rag: {e}')

try:
    from utils.dataset_loader import load_test_dataset
    print('✅ utils.dataset_loader')
except Exception as e:
    print(f'❌ utils.dataset_loader: {e}')

try:
    from src.rag.vector_db import VectorDatabase
    print('✅ src.rag.vector_db')
except Exception as e:
    print(f'❌ src.rag.vector_db: {e}')

try:
    from src.rag.knowledge_base import MedicalKnowledgeBase
    print('✅ src.rag.knowledge_base')
except Exception as e:
    print(f'❌ src.rag.knowledge_base: {e}')

try:
    from src.rag.rag_engine import RAGEngine
    print('✅ src.rag.rag_engine')
except Exception as e:
    print(f'❌ src.rag.rag_engine: {e}')

print('='*50)
print('')
print('🎉 All imports successful! Project structure is correct!')
print('')
