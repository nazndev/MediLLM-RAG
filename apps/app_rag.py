"""
X-Ray Analysis Web UI - RAG Mode (With Medical Knowledge)
Interactive interface for analyzing X-ray images with FastVLM + Medical Knowledge Retrieval
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import gradio as gr
from PIL import Image
from models.model_template_rag import XRayModelRAG
from utils.dataset_loader import load_test_dataset
import random
import os

# Initialize model with RAG
print("Loading FastVLM model with medical knowledge retrieval...")
model = XRayModelRAG(enable_rag=True)
print("✓ RAG model ready!\n")

# Load test dataset for samples
test_dataset = load_test_dataset()


def analyze_image_rag(image, custom_prompt=None, use_rag=True):
    """
    Analyze an X-ray image using FastVLM with optional RAG
    
    Args:
        image: PIL Image
        custom_prompt: Optional custom prompt for analysis
        use_rag: Whether to use medical knowledge retrieval
        
    Returns:
        str: Formatted analysis result
    """
    if image is None:
        return "Please upload an image"
    
    # Use custom prompt or default
    if custom_prompt and custom_prompt.strip():
        prompt = custom_prompt
    else:
        prompt = "Analyze this X-ray image. Describe any abnormalities or findings you observe. Explain your reasoning in detail."
    
    # Get analysis with or without RAG
    analysis = model.analyze_xray(image, prompt, use_rag=use_rag)
    
    # Format result
    rag_status = "With Medical Knowledge" if use_rag and model.enable_rag else "Standard"
    result = f"""
# 🔬 X-Ray Analysis ({rag_status})

## Model Response:
{analysis}

---

**Model**: Apple FastVLM-0.5B  
**Type**: Vision-Language Model  
**Mode**: {'RAG (Medical Knowledge Retrieval)' if use_rag and model.enable_rag else 'Standard Analysis'}  
**Approach**: Natural language image understanding {'with medical knowledge' if use_rag and model.enable_rag else 'without additional knowledge'}

⚠️ **Important**: This is a general-purpose vision-language model, not specifically trained for medical diagnosis. Always consult healthcare professionals for medical decisions.
"""
    
    return result


def analyze_with_loading_rag(image, custom_prompt=None, use_rag=True):
    """
    Analyze image with loading indicator and RAG enhancement
    
    Args:
        image: PIL Image
        custom_prompt: Optional custom prompt
        use_rag: Whether to use RAG enhancement
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    rag_text = "with medical knowledge retrieval" if use_rag and model.enable_rag else ""
    loading_html = f"""
    <div style="text-align: center; padding: 20px; background: #f0f8ff; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #3498db; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #2c3e50; font-weight: bold;">🤖 AI is analyzing your X-ray image {rag_text}...</p>
        <p style="color: #7f8c8d; font-size: 14px;">This may take 8-15 seconds</p>
    </div>
    <style>
        @keyframes spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
    </style>
    """
    
    # Get analysis
    result = analyze_image_rag(image, custom_prompt, use_rag)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


def classify_with_loading_rag(image, use_rag=True):
    """
    Classify image with loading indicator and RAG enhancement
    
    Args:
        image: PIL Image
        use_rag: Whether to use RAG enhancement
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    rag_text = "with medical knowledge retrieval" if use_rag and model.enable_rag else ""
    loading_html = f"""
    <div style="text-align: center; padding: 20px; background: #fff3cd; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #ffc107; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #856404; font-weight: bold;">🎯 AI is classifying your X-ray image {rag_text}...</p>
        <p style="color: #6c757d; font-size: 14px;">Analyzing for abnormalities</p>
    </div>
    <style>
        @keyframes spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
    </style>
    """
    
    # Get classification
    result = classify_image_rag(image, use_rag)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


def classify_image_rag(image, use_rag=True):
    """
    Classify X-ray as NORMAL or ABNORMAL with RAG enhancement
    
    Args:
        image: PIL Image
        use_rag: Whether to use RAG enhancement
        
    Returns:
        str: Classification result with analysis
    """
    if image is None:
        return "Please upload an image"
    
    # Get classification with or without RAG
    prediction, confidence, analysis, rag_info = model.classify_xray(image, use_rag=use_rag)
    class_name = "NORMAL" if prediction == 0 else "ABNORMAL"
    emoji = "✅" if prediction == 0 else "⚠️"
    
    # Format RAG information
    rag_status = "With Medical Knowledge" if use_rag and model.enable_rag else "Standard"
    rag_context_info = ""
    
    if use_rag and model.enable_rag and rag_info.get('context_count', 0) > 0:
        rag_context_info = f"\n**📚 Medical Knowledge Sources**: {rag_info['context_count']} relevant documents retrieved"
    
    result = f"""
# {emoji} Classification ({rag_status}): {class_name}

## Estimated Confidence: {confidence:.1%}
{rag_context_info}

## Full Analysis:
{analysis}

---

**Classification Approach**:
- The model analyzes the image using natural language understanding
- {'With medical knowledge retrieval (RAG)' if use_rag and model.enable_rag else 'Standard analysis without additional knowledge'}
- Extracts binary classification from the textual response
- Confidence is estimated (VLMs don't provide probability scores)

**Model**: Apple FastVLM-0.5B (Vision-Language Model)  
**Mode**: {'RAG (Medical Knowledge Retrieval)' if use_rag and model.enable_rag else 'Standard Analysis'}

⚠️ **Disclaimer**: This tool is for educational purposes only. Not for clinical use.
"""
    
    return result


def load_random_sample(class_type):
    """Load a random sample from the test dataset"""
    # Filter by class
    if class_type == "NORMAL":
        samples = [item for item in test_dataset if item['label'] == 0]
    else:
        samples = [item for item in test_dataset if item['label'] == 1]
    
    # Get random sample
    sample = random.choice(samples)
    return sample['image']


def get_rag_stats():
    """Get RAG system statistics"""
    stats = model.get_rag_stats()
    
    if stats.get('rag_status') == 'active':
        vector_stats = stats.get('vector_database', {})
        knowledge_stats = stats.get('knowledge_base', {})
        
        return f"""
## 📊 RAG System Statistics

**Vector Database**: {vector_stats.get('total_documents', 0)} medical documents  
**Knowledge Base**: {knowledge_stats.get('total_documents', 0)} knowledge entries  
**Status**: ✅ Active and Ready

**Topics Available**: {', '.join(knowledge_stats.get('topics', []))}  
**Document Types**: {', '.join(knowledge_stats.get('types', []))}
"""
    else:
        return """
## 📊 RAG System Statistics

**Status**: ⚠️ RAG system is not active  
**Reason**: RAG initialization failed or disabled

**Fallback**: Using standard FastVLM analysis without medical knowledge enhancement
"""


# Create Gradio interface
with gr.Blocks(title="X-Ray Analysis - RAG Mode", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 X-Ray Analysis - RAG Mode (With Medical Knowledge)
    
    Analyze X-ray images using FastVLM with medical knowledge retrieval.
    
    **Model**: apple/FastVLM-0.5B  
    **Type**: Vision-Language Model (VLM)  
    **RAG**: Retrieval-Augmented Generation enabled  
    **Capabilities**: Image understanding with medical knowledge integration
    """)
    
    with gr.Tab("📸 Image Analysis"):
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(
                    label="Upload X-Ray Image",
                    type="pil",
                    height=400
                )
                
                custom_prompt = gr.Textbox(
                    label="Custom Prompt (Optional)",
                    placeholder="e.g., 'Describe the visible abnormalities in this X-ray'",
                    lines=2
                )
                
                use_rag = gr.Checkbox(
                    label="Enable Medical Knowledge Retrieval",
                    value=True,
                    info="Use RAG to retrieve relevant medical knowledge"
                )
                
                with gr.Row():
                    analyze_btn = gr.Button("🔬 Analyze Image", variant="primary", size="lg")
                    clear_btn = gr.ClearButton([input_image, custom_prompt], value="🗑️ Clear")
                
                # Loading indicator
                loading_indicator = gr.HTML("", visible=False)
                
                gr.Markdown("### 📁 Try Sample Images:")
                with gr.Row():
                    normal_btn = gr.Button("Load NORMAL Sample", size="sm")
                    pneumonia_btn = gr.Button("Load PNEUMONIA Sample", size="sm")
            
            with gr.Column():
                analysis_output = gr.Markdown(label="Analysis Result")
        
        # Button actions
        analyze_btn.click(
            fn=analyze_with_loading_rag,
            inputs=[input_image, custom_prompt, use_rag],
            outputs=[loading_indicator, analysis_output]
        )
        
        normal_btn.click(
            fn=lambda: load_random_sample("NORMAL"),
            outputs=input_image
        )
        
        pneumonia_btn.click(
            fn=lambda: load_random_sample("PNEUMONIA"),
            outputs=input_image
        )
    
    with gr.Tab("🎯 Classification"):
        with gr.Row():
            with gr.Column():
                classify_input = gr.Image(
                    label="Upload X-Ray Image",
                    type="pil",
                    height=400
                )
                
                use_rag_classify = gr.Checkbox(
                    label="Enable Medical Knowledge Retrieval",
                    value=True,
                    info="Use RAG to retrieve relevant medical knowledge"
                )
                
                with gr.Row():
                    classify_btn = gr.Button("🎯 Classify Image", variant="primary", size="lg")
                    classify_clear = gr.ClearButton([classify_input], value="🗑️ Clear")
                
                # Loading indicator for classification
                classify_loading = gr.HTML("", visible=False)
                
                gr.Markdown("### 📁 Try Sample Images:")
                with gr.Row():
                    normal_btn2 = gr.Button("Load NORMAL Sample", size="sm")
                    pneumonia_btn2 = gr.Button("Load PNEUMONIA Sample", size="sm")
            
            with gr.Column():
                classify_output = gr.Markdown(label="Classification Result")
        
        # Button actions for classification tab
        classify_btn.click(
            fn=classify_with_loading_rag,
            inputs=[classify_input, use_rag_classify],
            outputs=[classify_loading, classify_output]
        )
        
        normal_btn2.click(
            fn=lambda: load_random_sample("NORMAL"),
            outputs=classify_input
        )
        
        pneumonia_btn2.click(
            fn=lambda: load_random_sample("PNEUMONIA"),
            outputs=classify_input
        )
    
    with gr.Tab("📊 RAG System Status"):
        with gr.Row():
            with gr.Column():
                refresh_stats_btn = gr.Button("🔄 Refresh Statistics", variant="secondary")
                rag_stats_output = gr.Markdown(get_rag_stats())
            
            with gr.Column():
                gr.Markdown("""
                ## 🔍 About RAG Enhancement
                
                **Retrieval-Augmented Generation (RAG)** enhances the FastVLM model by:
                
                - 📚 **Medical Knowledge Base**: Curated medical literature and guidelines
                - 🔍 **Semantic Search**: Finding relevant medical context for each query
                - 🧠 **Better Responses**: More accurate and detailed medical analysis
                - 📖 **Source Attribution**: References to medical knowledge sources
                
                **How it works**:
                1. Your query is analyzed to determine relevant medical topics
                2. The system searches a medical knowledge base for relevant information
                3. Retrieved medical context is combined with your original prompt
                4. The combined prompt is sent to the FastVLM model
                5. The model provides more informed and accurate responses
                
                **Benefits**:
                - ✅ More accurate medical terminology
                - ✅ Better understanding of medical conditions
                - ✅ Improved diagnostic reasoning
                - ✅ Source attribution for transparency
                """)
        
        # Refresh stats button action
        refresh_stats_btn.click(
            fn=get_rag_stats,
            outputs=rag_stats_output
        )
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This Application
        
        This application uses **Apple FastVLM-0.5B** with **RAG (Retrieval-Augmented Generation)**
        to provide more accurate and informed X-ray analysis.
        
        ### Model Information
        - **Model**: apple/FastVLM-0.5B
        - **Architecture**: FastViTHD + Qwen2-0.5B Language Model
        - **Type**: Vision-Language Model (VLM)
        - **Size**: ~0.8B parameters
        - **RAG**: Medical knowledge retrieval enabled
        
        ### RAG System Components
        
        **Vector Database**: ChromaDB for storing medical knowledge embeddings  
        **Knowledge Base**: Curated medical literature and guidelines  
        **Semantic Search**: Finding relevant medical context  
        **Context Integration**: Adding medical knowledge to prompts  
        
        ### How RAG Works
        
        **Standard Mode**: FastVLM analyzes images using pre-trained knowledge only
        
        **RAG Mode**: 
        1. Query analysis determines relevant medical topics
        2. Medical knowledge base is searched for relevant information
        3. Retrieved context is integrated into the analysis prompt
        4. FastVLM provides more informed responses with medical knowledge
        
        ### Dataset
        - **Source**: keremberke/chest-xray-classification  
        - **Test Set**: 582 images (171 NORMAL, 411 ABNORMAL)
        
        ### Important Disclaimer
        
        ⚠️ **This tool is for educational and research purposes only.**
        
        - FastVLM is a **general-purpose** vision-language model
        - RAG enhancement provides **additional medical context** but doesn't replace clinical expertise
        - It **should NOT** be used for clinical decision-making
        - Always consult qualified healthcare providers for medical decisions
        
        ### Recommended Use Cases
        
        ✅ **Good for**:
        - Educational demonstrations of RAG-enhanced VLM capabilities
        - Exploratory image analysis with medical knowledge integration
        - Understanding how AI interprets medical images with context
        - Comparing RAG-enhanced vs. standard model approaches
        
        ❌ **Not suitable for**:
        - Clinical diagnosis
        - Medical decision-making
        - Production medical systems
        
        ### For Better Medical Classification
        
        If you need accurate X-ray analysis, consider using models specifically
        trained for X-ray classification, such as:
        - lxyuan/vit-xray-pneumonia-classification
        - microsoft/swin-tiny-patch4-window7-224
        - Other medical imaging-specific models
        
        ---
        
        **Created**: October 2025  
        **Course**: CSE596 - NSU  
        **Framework**: Gradio + Transformers + PyTorch + RAG + ChromaDB
        """)

# Launch the app
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting X-Ray Analysis - RAG Mode (With Medical Knowledge)")
    print("="*70)
    # Get port from environment variable or use default
    port = int(os.environ.get('GRADIO_SERVER_PORT', 7860))
    
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=port,
        show_error=True,
        inbrowser=True
    )
