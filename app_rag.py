"""
Enhanced X-Ray Analysis Web UI with RAG Integration
Interactive interface for analyzing X-ray images with RAG-enhanced Vision-Language Model
"""

import gradio as gr
from PIL import Image
from model_template_rag import XRayModelRAG
from use_test_dataset import load_test_dataset
import random
import os

# Initialize model with RAG
print("Loading Apple FastVLM model with RAG enhancement...")
model = XRayModelRAG(enable_rag=True)
print("✓ RAG-enhanced model ready!\n")

# Load test dataset for samples
test_dataset = load_test_dataset()


def analyze_image_rag(image, custom_prompt=None, use_rag=True):
    """
    Analyze an X-ray image using RAG-enhanced FastVLM
    
    Args:
        image: PIL Image
        custom_prompt: Optional custom prompt for analysis
        use_rag: Whether to use RAG enhancement
        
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
    
    # Get RAG-enhanced analysis
    analysis = model.analyze_xray(image, prompt, use_rag=use_rag)
    
    # Format result
    rag_status = "RAG-Enhanced" if use_rag and model.enable_rag else "Standard"
    result = f"""
# 🔬 {rag_status} X-Ray Analysis

## Model Response:
{analysis}

---

**Model**: Apple FastVLM-0.5B  
**Type**: Vision-Language Model  
**Enhancement**: {'RAG (Retrieval-Augmented Generation)' if use_rag and model.enable_rag else 'Standard Analysis'}  
**Approach**: Natural language image understanding with {'medical knowledge retrieval' if use_rag and model.enable_rag else 'basic analysis'}

⚠️ **Important**: This is a general-purpose vision-language model enhanced with medical knowledge retrieval, not specifically trained for medical diagnosis. Always consult healthcare professionals for medical decisions.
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
    
    # Get RAG-enhanced classification
    prediction, confidence, analysis, rag_info = model.classify_xray(image, use_rag=use_rag)
    class_name = "NORMAL" if prediction == 0 else "ABNORMAL"
    emoji = "✅" if prediction == 0 else "⚠️"
    
    # Format RAG information
    rag_status = "RAG-Enhanced" if use_rag and model.enable_rag else "Standard"
    rag_context_info = ""
    
    if use_rag and model.enable_rag and rag_info.get('context_count', 0) > 0:
        rag_context_info = f"\n**📚 Medical Knowledge Sources**: {rag_info['context_count']} relevant documents retrieved"
    
    result = f"""
# {emoji} {rag_status} Classification: {class_name}

## Estimated Confidence: {confidence:.1%}
{rag_context_info}

## Full Analysis:
{analysis}

---

**Classification Approach**:
- The model analyzes the image using natural language understanding
- {'Enhanced with medical knowledge retrieval (RAG)' if use_rag and model.enable_rag else 'Standard analysis without knowledge enhancement'}
- Extracts binary classification from the textual response
- Confidence is estimated (VLMs don't provide probability scores)

**Model**: Apple FastVLM-0.5B (Vision-Language Model)  
**Enhancement**: {'RAG (Retrieval-Augmented Generation)' if use_rag and model.enable_rag else 'Standard Analysis'}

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
with gr.Blocks(title="X-Ray Analysis - FastVLM + RAG", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 X-Ray Analysis with Apple FastVLM + RAG
    
    Analyze X-ray images using a state-of-the-art Vision-Language Model enhanced with medical knowledge retrieval.
    
    **Model**: apple/FastVLM-0.5B  
    **Type**: Vision-Language Model (VLM)  
    **Enhancement**: RAG (Retrieval-Augmented Generation)  
    **Capabilities**: Image understanding with medical knowledge integration
    """)
    
    with gr.Tab("📸 RAG-Enhanced Analysis"):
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
                    label="Enable RAG Enhancement",
                    value=True,
                    info="Use medical knowledge retrieval for enhanced analysis"
                )
                
                with gr.Row():
                    analyze_btn = gr.Button("🔬 Analyze with RAG", variant="primary", size="lg")
                    clear_btn = gr.ClearButton([input_image, custom_prompt], value="🗑️ Clear")
                
                # Loading indicator
                loading_indicator = gr.HTML("", visible=False)
                
                gr.Markdown("### 📁 Try Sample Images:")
                with gr.Row():
                    normal_btn = gr.Button("Load NORMAL Sample", size="sm")
                    pneumonia_btn = gr.Button("Load PNEUMONIA Sample", size="sm")
            
            with gr.Column():
                analysis_output = gr.Markdown(label="RAG-Enhanced Analysis Result")
        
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
    
    with gr.Tab("🎯 RAG-Enhanced Classification"):
        with gr.Row():
            with gr.Column():
                classify_input = gr.Image(
                    label="Upload X-Ray Image",
                    type="pil",
                    height=400
                )
                
                use_rag_classify = gr.Checkbox(
                    label="Enable RAG Enhancement",
                    value=True,
                    info="Use medical knowledge retrieval for enhanced classification"
                )
                
                with gr.Row():
                    classify_btn = gr.Button("🎯 Classify with RAG", variant="primary", size="lg")
                    classify_clear = gr.ClearButton([classify_input], value="🗑️ Clear")
                
                # Loading indicator for classification
                classify_loading = gr.HTML("", visible=False)
                
                gr.Markdown("### 📁 Try Sample Images:")
                with gr.Row():
                    normal_btn2 = gr.Button("Load NORMAL Sample", size="sm")
                    pneumonia_btn2 = gr.Button("Load PNEUMONIA Sample", size="sm")
            
            with gr.Column():
                classify_output = gr.Markdown(label="RAG-Enhanced Classification Result")
        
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
                - 🧠 **Enhanced Responses**: More accurate and detailed medical analysis
                - 📖 **Source Attribution**: References to medical knowledge sources
                
                **How it works**:
                1. Your query is analyzed to determine relevant medical topics
                2. The system searches a medical knowledge base for relevant information
                3. Retrieved medical context is combined with your original prompt
                4. The enhanced prompt is sent to the FastVLM model
                5. The model provides more informed and accurate responses
                
                **Benefits**:
                - ✅ More accurate medical terminology
                - ✅ Better understanding of medical conditions
                - ✅ Enhanced diagnostic reasoning
                - ✅ Source attribution for transparency
                """)
        
        # Refresh stats button action
        refresh_stats_btn.click(
            fn=get_rag_stats,
            outputs=rag_stats_output
        )
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This RAG-Enhanced Application
        
        This application uses **Apple FastVLM-0.5B** enhanced with **RAG (Retrieval-Augmented Generation)**
        to provide more accurate and informed X-ray analysis.
        
        ### Model Information
        - **Model**: apple/FastVLM-0.5B
        - **Architecture**: FastViTHD + Qwen2-0.5B Language Model
        - **Type**: Vision-Language Model (VLM)
        - **Size**: ~0.8B parameters
        - **Enhancement**: RAG with medical knowledge retrieval
        
        ### RAG System Components
        
        **Vector Database**: ChromaDB for storing medical knowledge embeddings  
        **Knowledge Base**: Curated medical literature and guidelines  
        **Semantic Search**: Finding relevant medical context  
        **Context Integration**: Enhancing prompts with medical knowledge  
        
        ### How RAG Enhancement Works
        
        **Standard Analysis**: FastVLM analyzes images using pre-trained knowledge only
        
        **RAG-Enhanced Analysis**: 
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
    print("🚀 Starting RAG-Enhanced X-Ray Analysis Web UI")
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
