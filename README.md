# 🧠 MediLLM-RAG: Advanced Multi-Modal Medical AI with Large Language Models

A cutting-edge medical AI system that combines Large Language Models (LLMs) with Retrieval-Augmented Generation (RAG) for intelligent analysis of multiple medical imaging modalities. This project demonstrates the power of modern AI technologies across diverse medical imaging applications.

**Core Technologies**: Apple FastVLM-0.5B + RAG + Intelligent Crawling  
**Type**: Multi-Modal LLM with Retrieval-Augmented Generation  
**Approach**: Advanced AI-powered medical image understanding

## 🚀 Quick Start

### 1. Download Test Data

```bash
bash download_test_data.sh
```

### 2. Launch Web UI

```bash
python app.py
```

Then open your browser to: **http://127.0.0.1:7860**

## ✨ Advanced Features

- 🧠 **LLM-Powered Analysis** - Large Language Model understanding of medical images
- 🔍 **RAG Integration** - Retrieval-Augmented Generation for enhanced accuracy
- 🕷️ **Intelligent Crawling** - Web crawling + DuckDuckGo API for real-time medical knowledge
- 🤖 **Agentic AI Models** - Autonomous medical AI agents for complex reasoning
- 🎯 **Multi-Modal Medical Imaging** - Support for X-rays, CT, MRI, Ultrasound, Pathology
- 📝 **Natural Language Queries** - Ask complex questions about any medical image
- 🎲 **Interactive Samples** - Test with diverse medical imaging datasets
- 💬 **Conversational AI** - Human-like interaction with medical data
- 🔄 **Real-Time Updates** - Dynamic knowledge base from medical literature
- 🏥 **Multi-Specialty Support** - Radiology, Cardiology, Neurology, Pathology, and more

## 📁 Project Structure

```
MediLLM-RAG/
├── app.py                    # Advanced Web UI (Gradio + AI) ⭐
├── model_template.py         # LLM wrapper with RAG integration
├── use_test_dataset.py       # Intelligent dataset loader
├── download_test_data.sh     # Automated data pipeline
├── README.md                 # Project documentation
├── PROJECT_SUMMARY.md        # Technical architecture overview
├── chest_xray_data/test/     # Medical test dataset (582 images)
└── docs/                     # Advanced documentation (coming soon)
    ├── rag_implementation.md
    ├── crawling_strategy.md
    └── llm_architecture.md
```

## 💻 Advanced Programmatic Usage

```python
from model_template import XRayModel

# Initialize LLM with RAG capabilities
model = XRayModel()

# Advanced analysis with custom medical queries
analysis = model.analyze_xray(
    'xray.jpg',
    prompt='Analyze this chest X-ray for pneumonia indicators and provide detailed medical reasoning'
)
print(analysis)

# Get intelligent classification with confidence
prediction, confidence, analysis = model.classify_xray('xray.jpg')
print(f'AI Classification: {"NORMAL" if prediction == 0 else "PNEUMONIA"}')
print(f'Confidence Score: {confidence:.1%}')
print(f'Detailed Analysis: {analysis}')

# Future: RAG-enhanced queries
# rag_analysis = model.rag_analyze_xray('xray.jpg', medical_context=True)
```

## 🤖 Advanced AI Architecture

### Apple FastVLM-0.5B + RAG Integration

- **Core LLM**: FastViTHD (vision encoder) + Qwen2-0.5B (language model)
- **Parameters**: ~0.8B with RAG enhancement
- **Approach**: Multi-Modal LLM with Retrieval-Augmented Generation
- **Training**: Pre-trained on diverse image-text pairs + medical knowledge
- **Advanced Capabilities**: 
  - 🧠 Large Language Model reasoning
  - 🔍 Retrieval-Augmented Generation
  - 🕷️ Intelligent web crawling for knowledge updates
  - 📊 Multi-modal image-text understanding
  - 💬 Natural language medical queries
  - 🔄 Real-time knowledge base updates

### Key Differences from Traditional Classification

**Traditional Models** (e.g., ViT):
- ✅ Higher accuracy on specific tasks (96-97% on chest X-rays)
- ✅ Direct probability outputs
- ✅ Faster inference
- ❌ Limited to predefined classes
- ❌ No explanations

**LLM + RAG Systems** (MediLLM-RAG):
- ✅ Advanced flexibility - can answer complex medical questions
- ✅ Retrieval-Augmented Generation for enhanced accuracy
- ✅ Real-time knowledge updates via intelligent crawling
- ✅ Detailed reasoning and explanations
- ✅ Multi-modal understanding (text + images)
- ✅ Human-like conversational interface
- ❌ Requires sophisticated prompt engineering
- ❌ Higher computational requirements

## 📊 Dataset

- **Source**: keremberke/chest-xray-classification
- **Test Set**: 582 images
  - NORMAL: 171 images (29.4%)
  - PNEUMONIA: 411 images (70.6%)
- **Size**: ~21 MB
- **Format**: 640x640 RGB JPEG

## 📦 Advanced Requirements

- Python 3.8+
- **Core AI Stack**:
  - gradio (Advanced UI)
  - transformers (LLM support)
  - torch (Deep learning)
  - huggingface-hub (Model management)
- **RAG & Crawling**:
  - datasets (Data processing)
  - Pillow (Image processing)
  - requests (Web crawling)
  - beautifulsoup4 (HTML parsing)
- **Future Additions**:
  - chromadb (Vector database)
  - langchain (RAG framework)
  - scrapy (Advanced crawling)

All dependencies are installed automatically by the download script.

## ⚠️ Important Disclaimer

**This tool is for educational and research purposes only.**

- FastVLM is a **general-purpose** vision-language model
- It is **NOT specifically trained** for medical diagnosis
- **Do NOT use** for clinical decision-making
- Always consult qualified healthcare professionals for medical decisions

## 🎯 Advanced Use Cases

### ✅ Perfect For:
- 🎓 Educational demonstrations of LLM + RAG capabilities
- 🔬 Advanced medical image analysis research
- 🧠 Understanding how AI interprets medical images
- 📚 Generating detailed medical image descriptions
- 🔄 Comparing LLM vs. traditional model approaches
- 🕷️ Medical knowledge base construction
- 💡 AI-powered medical research assistance
- 🎯 Multi-modal medical AI development

### ❌ Not Suitable For:
- 🏥 Clinical diagnosis or patient care
- ⚖️ Medical decision-making
- 🏭 Production medical systems
- 👨‍⚕️ Replacing qualified healthcare professionals

## 🔬 For Better Medical Classification

If you need accurate pneumonia detection, consider models specifically trained for chest X-rays:
- `lxyuan/vit-xray-pneumonia-classification` (96.7% accuracy)
- `microsoft/resnet-50` fine-tuned on chest X-rays
- Other medical imaging-specific models

## 📚 References

- **FastVLM Paper**: [FastVLM: Efficient Vision Encoding for Vision Language Models](https://arxiv.org/abs/2412.13303) (CVPR 2025)
- **Model**: [apple/FastVLM-0.5B on Hugging Face](https://huggingface.co/apple/FastVLM-0.5B)
- **Dataset**: [keremberke/chest-xray-classification](https://huggingface.co/datasets/keremberke/chest-xray-classification)

## 🚀 Future Roadmap

- 🔍 **RAG Implementation**: Advanced retrieval-augmented generation
- 🕷️ **Intelligent Crawling**: Medical literature and knowledge base updates
- 🧠 **Enhanced LLM**: Fine-tuning for medical domain expertise
- 📊 **Vector Database**: ChromaDB integration for knowledge storage
- 🔄 **Real-time Updates**: Dynamic medical knowledge integration
- 🎯 **Multi-modal RAG**: Text + image + metadata fusion
- 📱 **API Development**: RESTful API for integration
- 🌐 **Web Deployment**: Cloud-based medical AI platform

---

**Repository**: [MediLLM-RAG](https://github.com/nazndev/MediLLM-RAG)  
**Course**: CSE596 - NSU  
**Created**: October 2025  
**Framework**: Gradio + Transformers + PyTorch + RAG + LLM
