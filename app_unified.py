"""
Unified X-Ray Analysis Web UI
Combines standard FastVLM and RAG-enhanced analysis in a single interface
"""

import gradio as gr
from PIL import Image
import sys
from pathlib import Path

# Add src directory to path for RAG imports
sys.path.append(str(Path(__file__).parent / "src"))

# Import both models
from model_template import XRayModel
from model_template_rag import XRayModelRAG
from use_test_dataset import load_test_dataset
import random
import os

# Initialize both models
print("Loading X-Ray Analysis Models...")
print("=" * 50)

# Standard model
print("1. Loading Standard FastVLM model...")
standard_model = XRayModel()
print("✓ Standard model ready!")

# RAG-enhanced model
print("2. Loading RAG-enhanced FastVLM model...")
rag_model = XRayModelRAG(enable_rag=True)
print("✓ RAG-enhanced model ready!")

# Load test dataset
test_dataset = load_test_dataset()
print("✓ Test dataset loaded!")
print("=" * 50)


def analyze_image_unified(image, analysis_mode, custom_prompt=None):
    """
    Unified image analysis function that handles both standard and RAG modes
    
    Args:
        image: PIL Image
        analysis_mode: "Standard" or "RAG-Enhanced"
        custom_prompt: Optional custom prompt
        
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
    
    # Choose model based on analysis mode
    if analysis_mode == "RAG-Enhanced":
        model = rag_model
        use_rag = True
        mode_text = "RAG-Enhanced"
        enhancement_text = "with medical knowledge retrieval"
    else:
        model = standard_model
        use_rag = False
        mode_text = "Standard"
        enhancement_text = "basic analysis"
    
    # Get analysis
    if analysis_mode == "RAG-Enhanced":
        analysis = model.analyze_xray(image, prompt, use_rag=use_rag)
    else:
        analysis = model.analyze_xray(image, prompt)
    
    # Format result
    result = f"""
# 🔬 {mode_text} X-Ray Analysis

## Model Response:
{analysis}

---

**Model**: Apple FastVLM-0.5B  
**Type**: Vision-Language Model  
**Mode**: {mode_text} Analysis  
**Enhancement**: {'RAG (Retrieval-Augmented Generation)' if use_rag else 'Standard Analysis'}  
**Approach**: Natural language image understanding {enhancement_text}

⚠️ **Important**: This is a general-purpose vision-language model{' enhanced with medical knowledge retrieval' if use_rag else ''}, not specifically trained for medical diagnosis. Always consult healthcare professionals for medical decisions.
"""
    
    return result


def analyze_with_loading_unified(image, analysis_mode, custom_prompt=None):
    """
    Analyze image with loading indicator for unified interface
    
    Args:
        image: PIL Image
        analysis_mode: "Standard" or "RAG-Enhanced"
        custom_prompt: Optional custom prompt
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    mode_text = "RAG-Enhanced" if analysis_mode == "RAG-Enhanced" else "Standard"
    enhancement_text = "with medical knowledge retrieval" if analysis_mode == "RAG-Enhanced" else ""
    
    loading_html = f"""
    <div style="text-align: center; padding: 20px; background: #f0f8ff; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #3498db; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #2c3e50; font-weight: bold;">🤖 AI is analyzing your X-ray image {enhancement_text}...</p>
        <p style="color: #7f8c8d; font-size: 14px;">Mode: {mode_text} Analysis</p>
        <p style="color: #7f8c8d; font-size: 14px;">This may take 5-15 seconds</p>
    </div>
    <style>
        @keyframes spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
    </style>
    """
    
    # Get analysis
    result = analyze_image_unified(image, analysis_mode, custom_prompt)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


def classify_image_unified(image, analysis_mode):
    """
    Unified classification function for both standard and RAG modes
    
    Args:
        image: PIL Image
        analysis_mode: "Standard" or "RAG-Enhanced"
        
    Returns:
        str: Classification result with analysis
    """
    if image is None:
        return "Please upload an image"
    
    # Choose model based on analysis mode
    if analysis_mode == "RAG-Enhanced":
        model = rag_model
        use_rag = True
        mode_text = "RAG-Enhanced"
    else:
        model = standard_model
        use_rag = False
        mode_text = "Standard"
    
    # Get classification
    if analysis_mode == "RAG-Enhanced":
        prediction, confidence, analysis, rag_info = model.classify_xray(image, use_rag=use_rag)
        rag_context_info = ""
        if rag_info.get('context_count', 0) > 0:
            rag_context_info = f"\n**📚 Medical Knowledge Sources**: {rag_info['context_count']} relevant documents retrieved"
    else:
        prediction, confidence, analysis = model.classify_xray(image)
        rag_context_info = ""
    
    class_name = "NORMAL" if prediction == 0 else "ABNORMAL"
    emoji = "✅" if prediction == 0 else "⚠️"
    
    result = f"""
# {emoji} {mode_text} Classification: {class_name}

## Estimated Confidence: {confidence:.1%}
{rag_context_info}

## Full Analysis:
{analysis}

---

**Classification Approach**:
- The model analyzes the image using natural language understanding
- {'Enhanced with medical knowledge retrieval (RAG)' if use_rag else 'Standard analysis without knowledge enhancement'}
- Extracts binary classification from the textual response
- Confidence is estimated (VLMs don't provide probability scores)

**Model**: Apple FastVLM-0.5B (Vision-Language Model)  
**Mode**: {mode_text} Analysis  
**Enhancement**: {'RAG (Retrieval-Augmented Generation)' if use_rag else 'Standard Analysis'}

⚠️ **Disclaimer**: This tool is for educational purposes only. Not for clinical use.
"""
    
    return result


def classify_with_loading_unified(image, analysis_mode):
    """
    Classify image with loading indicator for unified interface
    
    Args:
        image: PIL Image
        analysis_mode: "Standard" or "RAG-Enhanced"
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    mode_text = "RAG-Enhanced" if analysis_mode == "RAG-Enhanced" else "Standard"
    enhancement_text = "with medical knowledge retrieval" if analysis_mode == "RAG-Enhanced" else ""
    
    loading_html = f"""
    <div style="text-align: center; padding: 20px; background: #fff3cd; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #ffc107; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #856404; font-weight: bold;">🎯 AI is classifying your X-ray image {enhancement_text}...</p>
        <p style="color: #6c757d; font-size: 14px;">Mode: {mode_text} Analysis</p>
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
    result = classify_image_unified(image, analysis_mode)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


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


def get_system_stats():
    """Get unified system statistics"""
    try:
        rag_stats = rag_model.get_rag_stats()
        
        if rag_stats.get('rag_status') == 'active':
            vector_stats = rag_stats.get('vector_database', {})
            knowledge_stats = rag_stats.get('knowledge_base', {})
            
            return f"""
## 📊 System Statistics

### Standard Model
**Status**: ✅ Active and Ready  
**Type**: Apple FastVLM-0.5B (Vision-Language Model)  
**Capabilities**: Basic X-ray analysis and classification

### RAG-Enhanced Model
**Status**: ✅ Active and Ready  
**Vector Database**: {vector_stats.get('total_documents', 0)} medical documents  
**Knowledge Base**: {knowledge_stats.get('total_documents', 0)} knowledge entries  
**Enhancement**: Medical knowledge retrieval active

### Knowledge Base Topics
**Available**: {', '.join(knowledge_stats.get('topics', []))}  
**Document Types**: {', '.join(knowledge_stats.get('types', []))}

### Test Dataset
**Total Images**: {len(test_dataset)}  
**NORMAL**: {len([item for item in test_dataset if item['label'] == 0])}  
**ABNORMAL**: {len([item for item in test_dataset if item['label'] == 1])}
"""
        else:
            return """
## 📊 System Statistics

### Standard Model
**Status**: ✅ Active and Ready  
**Type**: Apple FastVLM-0.5B (Vision-Language Model)

### RAG-Enhanced Model
**Status**: ⚠️ RAG system is not active  
**Fallback**: Using standard FastVLM analysis

### Test Dataset
**Total Images**: Available for testing
"""
    except Exception as e:
        return f"Error getting system stats: {e}"


# Create unified Gradio interface
with gr.Blocks(title="Unified X-Ray Analysis - FastVLM + RAG", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 Unified X-Ray Analysis System
    
    Analyze X-ray images using Apple FastVLM with optional RAG enhancement.
    Choose between Standard analysis or RAG-Enhanced analysis with medical knowledge retrieval.
    
    **Models**: Apple FastVLM-0.5B (Standard + RAG-Enhanced)  
    **Capabilities**: Image analysis, classification, and medical knowledge integration
    """)
    
    with gr.Tab("🔬 Image Analysis"):
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(
                    label="Upload X-Ray Image",
                    type="pil",
                    height=400
                )
                
                analysis_mode = gr.Radio(
                    choices=["Standard", "RAG-Enhanced"],
                    value="RAG-Enhanced",
                    label="Analysis Mode",
                    info="Choose between standard analysis or RAG-enhanced with medical knowledge"
                )
                
                custom_prompt = gr.Textbox(
                    label="Custom Prompt (Optional)",
                    placeholder="e.g., 'Describe the visible abnormalities in this X-ray'",
                    lines=2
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
            fn=analyze_with_loading_unified,
            inputs=[input_image, analysis_mode, custom_prompt],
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
                
                classify_mode = gr.Radio(
                    choices=["Standard", "RAG-Enhanced"],
                    value="RAG-Enhanced",
                    label="Classification Mode",
                    info="Choose between standard classification or RAG-enhanced with medical knowledge"
                )
                
                with gr.Row():
                    classify_btn = gr.Button("🎯 Classify", variant="primary", size="lg")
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
            fn=classify_with_loading_unified,
            inputs=[classify_input, classify_mode],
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
    
    with gr.Tab("📊 System Status"):
        with gr.Row():
            with gr.Column():
                refresh_stats_btn = gr.Button("🔄 Refresh Statistics", variant="secondary")
                system_stats_output = gr.Markdown(get_system_stats())
            
            with gr.Column():
                gr.Markdown("""
                ## 🔍 About This Unified System
                
                **This application combines two analysis modes:**
                
                ### Standard Analysis
                - Uses Apple FastVLM-0.5B directly
                - Basic image understanding and analysis
                - Faster processing (5-10 seconds)
                - General-purpose vision-language capabilities
                
                ### RAG-Enhanced Analysis
                - Combines FastVLM with medical knowledge retrieval
                - Enhanced with curated medical literature
                - More detailed and accurate responses
                - Source attribution for medical knowledge
                - Slightly slower processing (8-15 seconds)
                
                **How to Use:**
                1. Upload an X-ray image
                2. Choose your preferred analysis mode
                3. Optionally add a custom prompt
                4. Click analyze and compare results
                
                **Best Practices:**
                - Use RAG-Enhanced for detailed medical analysis
                - Use Standard for quick general analysis
                - Try both modes to see the difference
                - Use sample images for testing
                """)
        
        # Refresh stats button action
        refresh_stats_btn.click(
            fn=get_system_stats,
            outputs=system_stats_output
        )
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This Unified X-Ray Analysis System
        
        This application provides a unified interface for X-ray analysis using Apple FastVLM-0.5B
        with optional RAG (Retrieval-Augmented Generation) enhancement.
        
        ### Model Information
        - **Model**: apple/FastVLM-0.5B
        - **Architecture**: FastViTHD + Qwen2-0.5B Language Model
        - **Type**: Vision-Language Model (VLM)
        - **Size**: ~0.8B parameters
        - **Enhancement**: Optional RAG with medical knowledge retrieval
        
        ### Analysis Modes
        
        **Standard Mode**: 
        - Direct FastVLM analysis
        - General-purpose image understanding
        - Faster processing
        - Good for basic analysis
        
        **RAG-Enhanced Mode**:
        - FastVLM + medical knowledge retrieval
        - Enhanced with curated medical literature
        - More accurate medical terminology
        - Source attribution
        - Better for detailed medical analysis
        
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
        - Educational demonstrations of AI capabilities
        - Comparing standard vs RAG-enhanced analysis
        - Understanding how AI interprets medical images
        - Research and experimentation
        
        ❌ **Not suitable for**:
        - Clinical diagnosis
        - Medical decision-making
        - Production medical systems
        
        ---
        
        **Created**: October 2025  
        **Course**: CSE596 - NSU  
        **Framework**: Gradio + Transformers + PyTorch + RAG + ChromaDB
        """)

# Launch the unified app
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Unified X-Ray Analysis Web UI")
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
