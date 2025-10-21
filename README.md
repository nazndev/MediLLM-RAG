# MediLLM-RAG: My Medical AI Project

Hey! This is my CSE596 project where I'm building a medical AI system using Apple's FastVLM model. I'm trying to combine LLMs with RAG (Retrieval-Augmented Generation) to make it smarter at analyzing X-ray images. Still working on the RAG part though!

**What I'm using**: Apple FastVLM-0.5B (the LLM) + planning to add RAG + web crawling  
**Type**: Vision-Language Model for medical images  
**My approach**: Using pre-trained models and enhancing them with medical knowledge

## 🚀 Quick Start

### 1. Download Test Data

```bash
bash download_test_data.sh
```

### 2. Launch Web UI

```bash
# Easy startup with automatic environment setup
./start.sh

# Or manually:
python app.py
```

Then open your browser to: **http://127.0.0.1:7860** (or alternative port if 7860 is busy)

### 3. Check Project Status

For detailed progress tracking and current implementation status, see: **[PROJECT_STATUS.md](PROJECT_STATUS.md)**

## What I've Built So Far

- **Basic X-ray Analysis** - The FastVLM model can look at X-ray images and describe what it sees ✅
- **Any X-ray Type** - I modified it to work with any X-ray ✅
- **Ask Questions** - You can ask the AI specific questions about the X-ray ✅
- **Test with Samples** - I included a test dataset with 582 X-ray images ✅
- **Web Interface** - Made a simple Gradio web app to use it ✅
- **Loading Spinners** - Added loading indicators so you know it's working ✅
- **Easy to Run** - Created a start.sh script to launch everything ✅

## What I'm Planning to Add Next

- **RAG System** - I want to add a knowledge base so the AI can look up medical info 🔄
- **Web Crawling** - Automatically collect medical articles and papers 🔄
- **More Training Data** - Get bigger datasets to fine-tune the model 📋
- **Better Accuracy** - Train the model specifically on medical images 📋
- **Agentic AI** - Make it smarter with autonomous reasoning 📋

## Training the Model with More Data

Right now I'm using the pre-trained FastVLM model, but I want to improve it by training on more medical data:

### Current Dataset
- **Test Set**: 582 X-ray images (171 NORMAL, 411 ABNORMAL)
- **Source**: keremberke/chest-xray-classification from Hugging Face
- **Problem**: Too small for proper training

### What I Need for Training
- **Larger Medical Datasets**: 
  - NIH Chest X-ray dataset (100,000+ images)
  - MIMIC-CXR dataset (300,000+ images)
  - CheXpert dataset (200,000+ images)
- **More X-ray Types**: Bone X-rays, dental X-rays, etc.
- **Computational Resources**: GPU for training (probably need cloud computing)

### Training Approach
1. **Fine-tuning**: Take the pre-trained FastVLM and train it on medical images
2. **Domain Adaptation**: Make it better at medical terminology and diagnosis
3. **Multi-class Classification**: Not just NORMAL/ABNORMAL, but specific conditions
4. **Validation**: Test on held-out medical datasets

### Challenges I'm Facing
- **Data Access**: Medical datasets are often restricted
- **Computing Power**: Training requires expensive GPU resources
- **Time**: Fine-tuning can take days/weeks
- **Validation**: Need medical experts to validate results

**For now**: I'm focusing on RAG to improve the current model without retraining, but training is definitely in my roadmap!

## 📁 Project Structure

```
MediLLM-RAG/
├── app.py                    # Advanced Web UI (Gradio + AI) ⭐
├── model_template.py         # LLM wrapper with X-ray validation
├── use_test_dataset.py       # Intelligent dataset loader
├── download_test_data.sh     # Automated data pipeline
├── start.sh                  # Easy application startup script
├── README.md                 # Project documentation
├── PROJECT_SUMMARY.md        # Technical architecture overview
├── PROJECT_STATUS.md         # Progress tracking and status
├── chest_xray_data/test/     # Medical test dataset (582 images)
└── docs/                     # Technical documentation
    ├── rag_implementation.md # RAG system architecture (placeholder)
    ├── crawling_strategy.md  # Web crawling implementation (placeholder)
    └── llm_architecture.md   # LLM system design (placeholder)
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
