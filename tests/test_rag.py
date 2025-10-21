#!/usr/bin/env python3
"""
Test Script for RAG System
Tests the RAG-enhanced X-ray analysis system
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_rag_components():
    """Test individual RAG components"""
    print("🧪 Testing RAG Components...")
    print("=" * 50)
    
    try:
        # Test vector database
        print("1. Testing Vector Database...")
        from rag.vector_db import VectorDatabase
        db = VectorDatabase()
        stats = db.get_collection_stats()
        print(f"   ✅ Vector DB: {stats['total_documents']} documents")
        
        # Test knowledge base
        print("2. Testing Medical Knowledge Base...")
        from rag.knowledge_base import MedicalKnowledgeBase
        kb = MedicalKnowledgeBase()
        kb_stats = kb.get_stats()
        print(f"   ✅ Knowledge Base: {kb_stats['total_documents']} documents")
        print(f"   📚 Topics: {', '.join(kb_stats['topics'])}")
        
        # Test RAG engine
        print("3. Testing RAG Engine...")
        from rag.rag_engine import RAGEngine
        rag = RAGEngine()
        rag_stats = rag.get_rag_stats()
        print(f"   ✅ RAG Engine: Active")
        print(f"   📊 Vector DB: {rag_stats['vector_database']['total_documents']} documents")
        
        # Test context retrieval
        print("4. Testing Context Retrieval...")
        context_docs = rag.retrieve_relevant_context("chest X-ray pneumonia signs", n_results=2)
        print(f"   ✅ Retrieved {len(context_docs)} relevant documents")
        for i, doc in enumerate(context_docs):
            print(f"      {i+1}. {doc['metadata']['topic']} (relevance: {doc['relevance_score']:.3f})")
        
        print("\n✅ All RAG components working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ RAG component test failed: {e}")
        return False

def test_rag_enhanced_model():
    """Test RAG-enhanced model"""
    print("\n🤖 Testing RAG-Enhanced Model...")
    print("=" * 50)
    
    try:
        from models.model_template_rag import XRayModelRAG
        
        print("Initializing RAG-enhanced model (this may take 10-15 seconds)...")
        model = XRayModelRAG(enable_rag=True)
        
        # Test RAG stats
        rag_stats = model.get_rag_stats()
        print(f"✅ Model initialized with RAG: {rag_stats.get('rag_status', 'unknown')}")
        
        # Test with sample data
        print("Testing with sample X-ray data...")
        from utils.dataset_loader import load_test_dataset
        test_dataset = load_test_dataset()
        
        if test_dataset:
            sample = test_dataset[0]
            image = sample['image']
            true_label = sample['label']
            
            print(f"Sample: {'NORMAL' if true_label == 0 else 'PNEUMONIA'}")
            
            # Test RAG-enhanced analysis
            print("Testing RAG-enhanced analysis...")
            analysis = model.analyze_xray(image, use_rag=True)
            print(f"✅ Analysis completed (length: {len(analysis)} chars)")
            
            # Test RAG-enhanced classification
            print("Testing RAG-enhanced classification...")
            prediction, confidence, analysis, rag_info = model.classify_xray(image, use_rag=True)
            print(f"✅ Classification: {'NORMAL' if prediction == 0 else 'ABNORMAL'} ({confidence:.1%})")
            print(f"   RAG Context: {rag_info.get('context_count', 0)} documents")
            
            print("\n✅ RAG-enhanced model working correctly!")
            return True
        else:
            print("⚠️  No test dataset available")
            return False
            
    except Exception as e:
        print(f"\n❌ RAG-enhanced model test failed: {e}")
        return False

def test_rag_vs_standard():
    """Compare RAG-enhanced vs standard analysis"""
    print("\n🔄 Comparing RAG vs Standard Analysis...")
    print("=" * 50)
    
    try:
        from models.model_template_rag import XRayModelRAG
        from utils.dataset_loader import load_test_dataset
        
        # Initialize model
        model = XRayModelRAG(enable_rag=True)
        test_dataset = load_test_dataset()
        
        if not test_dataset:
            print("⚠️  No test dataset available for comparison")
            return False
        
        sample = test_dataset[0]
        image = sample['image']
        
        # Test standard analysis
        print("1. Standard Analysis (no RAG)...")
        standard_analysis = model.analyze_xray(image, use_rag=False)
        print(f"   Length: {len(standard_analysis)} characters")
        
        # Test RAG-enhanced analysis
        print("2. RAG-Enhanced Analysis...")
        rag_analysis = model.analyze_xray(image, use_rag=True)
        print(f"   Length: {len(rag_analysis)} characters")
        
        # Compare lengths (RAG should be longer due to context)
        if len(rag_analysis) > len(standard_analysis):
            print("✅ RAG analysis is more detailed (as expected)")
        else:
            print("⚠️  RAG analysis not significantly longer")
        
        print("\n✅ RAG vs Standard comparison completed!")
        return True
        
    except Exception as e:
        print(f"\n❌ RAG vs Standard comparison failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 RAG System Test Suite")
    print("=" * 70)
    print("Testing the RAG-enhanced X-ray analysis system...")
    print("")
    
    # Run tests
    tests = [
        ("RAG Components", test_rag_components),
        ("RAG-Enhanced Model", test_rag_enhanced_model),
        ("RAG vs Standard", test_rag_vs_standard)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 TEST SUMMARY")
    print("=" * 70)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:.<50} {status}")
        if result:
            passed += 1
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! RAG system is ready to use.")
        print("\nNext steps:")
        print("  1. Run: python app_rag.py (for RAG-enhanced web interface)")
        print("  2. Run: python model_template_rag.py (for command-line testing)")
        print("  3. Test RAG functionality in the web interface")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        print("Make sure all dependencies are installed: pip install -r requirements_rag.txt")
    
    print("=" * 70)

if __name__ == "__main__":
    main()
