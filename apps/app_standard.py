"""
X-Ray Analysis Web UI - Standard Mode (No RAG)
Interactive interface for analyzing X-ray images with FastVLM Vision-Language Model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import gradio as gr
from PIL import Image
from models.model_template import XRayModel
from utils.dataset_loader import load_test_dataset
import random
import os

# Initialize model
print("Loading Apple FastVLM model...")
model = XRayModel()
print("✓ Model ready!\n")

# Load test dataset for samples
test_dataset = load_test_dataset()


def analyze_image(image, custom_prompt=None):
    """
    Analyze an X-ray image using FastVLM
    
    Args:
        image: PIL Image
        custom_prompt: Optional custom prompt for analysis
        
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
    
    # Get analysis
    analysis = model.analyze_xray(image, prompt)
    
    # Format result
    result = f"""
# 🔬 X-Ray Analysis

## Model Response:
{analysis}

---

**Model**: Apple FastVLM-0.5B  
**Type**: Vision-Language Model  
**Approach**: Natural language image understanding

⚠️ **Important**: This is a general-purpose vision-language model, not specifically trained for medical diagnosis. Always consult healthcare professionals for medical decisions.
"""
    
    return result


def analyze_with_loading(image, custom_prompt=None):
    """
    Analyze image with loading indicator
    
    Args:
        image: PIL Image
        custom_prompt: Optional custom prompt
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    loading_html = """
    <div style="text-align: center; padding: 20px; background: #f0f8ff; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #3498db; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #2c3e50; font-weight: bold;">🤖 AI is analyzing your X-ray image...</p>
        <p style="color: #7f8c8d; font-size: 14px;">This may take 5-10 seconds</p>
    </div>
    <style>
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
    """
    
    # Get analysis
    result = analyze_image(image, custom_prompt)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


def classify_with_loading(image):
    """
    Classify image with loading indicator
    
    Args:
        image: PIL Image
        
    Returns:
        tuple: (loading_html, result)
    """
    if image is None:
        return "", "Please upload an image"
    
    # Show loading indicator
    loading_html = """
    <div style="text-align: center; padding: 20px; background: #fff3cd; border-radius: 10px; margin: 10px 0;">
        <div style="display: inline-block; width: 40px; height: 40px; border: 4px solid #f3f3f3; border-top: 4px solid #ffc107; border-radius: 50%; animation: spin 2s linear infinite;"></div>
        <p style="margin-top: 15px; color: #856404; font-weight: bold;">🎯 AI is classifying your X-ray image...</p>
        <p style="color: #6c757d; font-size: 14px;">Analyzing for abnormalities</p>
    </div>
    <style>
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
    """
    
    # Get classification
    result = classify_image(image)
    
    # Hide loading indicator
    loading_html = ""
    
    return loading_html, result


def classify_image(image):
    """
    Classify X-ray as NORMAL or ABNORMAL
    
    Args:
        image: PIL Image
        
    Returns:
        str: Classification result with analysis
    """
    if image is None:
        return "Please upload an image"
    
    # Get classification
    prediction, confidence, analysis = model.classify_xray(image)
    class_name = "NORMAL" if prediction == 0 else "ABNORMAL"
    emoji = "✅" if prediction == 0 else "⚠️"
    
    result = f"""
# {emoji} Classification: {class_name}

## Estimated Confidence: {confidence:.1%}

## Full Analysis:
{analysis}

---

**Classification Approach**:
- The model analyzes the image using natural language understanding
- Extracts binary classification from the textual response
- Confidence is estimated (VLMs don't provide probability scores)

**Model**: Apple FastVLM-0.5B (Vision-Language Model)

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


# Create Gradio interface
with gr.Blocks(title="X-Ray Analysis - Standard (No RAG)", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 X-Ray Analysis - Standard Mode (No RAG)
    
    Analyze X-ray images using FastVLM Vision-Language Model without medical knowledge retrieval.
    
    **Model**: apple/FastVLM-0.5B  
    **Type**: Vision-Language Model (VLM)  
    **Mode**: Standard (No RAG enhancement)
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
            fn=analyze_with_loading,
            inputs=[input_image, custom_prompt],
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
            fn=classify_with_loading,
            inputs=classify_input,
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
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This Application
        
        This application uses **Apple FastVLM-0.5B**, a state-of-the-art Vision-Language Model,
        to analyze X-ray images.
        
        ### Model Information
        - **Model**: apple/FastVLM-0.5B
        - **Architecture**: FastViTHD + Qwen2-0.5B Language Model
        - **Type**: Vision-Language Model (VLM)
        - **Size**: ~0.8B parameters
        - **Approach**: Natural language image understanding
        
        ### How It Works
        
        **Analysis Mode**: The model analyzes X-ray images and provides detailed descriptions
        in natural language, similar to how a radiologist might describe findings.
        
        **Classification Mode**: The model is prompted to classify images as NORMAL or ABNORMAL,
        then the response is parsed to extract a binary classification.
        
        ### Differences from Traditional Classification Models
        
        **Traditional Models (e.g., ViT for classification)**:
        - Trained specifically on labeled X-ray datasets
        - Output: Direct class probabilities (0.95 = 95% confidence)
        - Faster and more accurate for specific tasks
        
        **Vision-Language Models (FastVLM)**:
        - Pre-trained on diverse image-text pairs
        - Output: Natural language descriptions and reasoning
        - More flexible - can answer any question about the image
        - Better for exploratory analysis and detailed descriptions
        
        ### Dataset
        - **Source**: keremberke/chest-xray-classification  
        - **Test Set**: 582 images (171 NORMAL, 411 ABNORMAL)
        
        ### Important Disclaimer
        
        ⚠️ **This tool is for educational and research purposes only.**
        
        - FastVLM is a **general-purpose** vision-language model
        - It is **NOT specifically trained** for medical diagnosis
        - It **should NOT** be used for clinical decision-making
        - Always consult qualified healthcare providers for medical decisions
        
        ### Recommended Use Cases
        
        ✅ **Good for**:
        - Educational demonstrations of VLM capabilities
        - Exploratory image analysis
        - Understanding how VLMs interpret medical images
        - Comparing VLM vs. specialized model approaches
        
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
        **Framework**: Gradio + Transformers + PyTorch
        """)

# Launch the app
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting X-Ray Analysis - Standard Mode (No RAG)")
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
