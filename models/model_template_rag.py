"""
Enhanced X-Ray Analysis Model with RAG Integration
Combines Apple FastVLM with Retrieval-Augmented Generation for medical knowledge enhancement
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import re
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from src.rag.rag_engine import RAGEngine


class XRayModelRAG:
    """
    Enhanced X-Ray Analysis Model with RAG capabilities
    Combines Apple FastVLM with medical knowledge retrieval
    """
    
    def __init__(self, enable_rag: bool = True):
        """
        Initialize the FastVLM model with optional RAG enhancement
        
        Args:
            enable_rag: Whether to enable RAG functionality
        """
        self.model_name = "apple/FastVLM-0.5B"
        self.IMAGE_TOKEN_INDEX = -200  # Required by FastVLM
        self.enable_rag = enable_rag
        
        print(f"Loading model: {self.model_name}")
        print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        print(f"RAG Enhancement: {'Enabled' if enable_rag else 'Disabled'}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, 
            trust_remote_code=True
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Initialize RAG engine if enabled
        self.rag_engine = None
        if enable_rag:
            try:
                print("Initializing RAG engine...")
                self.rag_engine = RAGEngine()
                print("✓ RAG engine initialized successfully!")
            except Exception as e:
                print(f"⚠️  Warning: RAG initialization failed: {e}")
                print("Continuing without RAG enhancement...")
                self.enable_rag = False
        
        print(f"✓ Model loaded successfully!")
        print(f"  Type: FastVLM (Vision-Language Model)")
        print(f"  RAG Enhancement: {'Active' if self.enable_rag else 'Inactive'}")
        print(f"  Approach: Text generation with {'medical knowledge retrieval' if self.enable_rag else 'basic image analysis'}\n")
    
    def analyze_xray(self, image, prompt="Analyze this X-ray image. Describe any abnormalities or findings you observe. Explain your reasoning.", use_rag=True):
        """
        Analyze any X-ray image using FastVLM with optional RAG enhancement
        
        Args:
            image: PIL Image or path to image file
            prompt: Question/instruction for the model
            use_rag: Whether to use RAG enhancement (if available)
            
        Returns:
            str: Model's analysis of the image
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be PIL Image or file path")
        
        # Validate that this is an X-ray image
        if not self._is_xray_image(image):
            raise ValueError("Only X-ray images are supported. Please upload an X-ray image (chest, bone, dental, etc.).")
        
        # Enhance prompt with RAG if enabled and requested
        enhanced_prompt = prompt
        rag_context = None
        
        if self.enable_rag and use_rag and self.rag_engine:
            try:
                # Quick image type detection before RAG retrieval
                # This helps retrieve relevant context instead of defaulting to chest X-ray knowledge
                image_type_hint = self._quick_image_type_detection(image)
                
                # Prepare image metadata for agentic RAG
                image_metadata = {
                    'type': image_type_hint,
                    'aspect_ratio': image.size[0] / image.size[1],
                    'width': image.size[0],
                    'height': image.size[1]
                }
                
                # Determine query type for better context retrieval
                query_type = self._determine_query_type(prompt, image_type_hint)
                
                # Get RAG-enhanced prompt (will use agentic RAG if available)
                rag_result = self.rag_engine.rag_analyze(
                    prompt, 
                    query_type=query_type,
                    image_metadata=image_metadata
                )
                enhanced_prompt = rag_result['enhanced_prompt']
                rag_context = rag_result['context_documents']
                
                # Log RAG mode
                if rag_result.get('agentic_mode', False):
                    print(f"🤖 Agentic RAG: Retrieved {rag_result['context_count']} sources for {rag_result.get('query_type', 'unknown')} X-ray")
                    if rag_result.get('used_web_crawler', False):
                        print("   📡 Used web crawler for additional knowledge")
                else:
                    print(f"RAG Enhancement: Retrieved {rag_result['context_count']} relevant medical documents")
                
            except Exception as e:
                print(f"⚠️  RAG enhancement failed: {e}")
                print("Using original prompt without RAG enhancement...")
        
        # Build chat messages
        messages = [
            {"role": "user", "content": f"<image>\n{enhanced_prompt}"}
        ]
        
        # Render to string
        rendered = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        
        # Split around image token
        pre, post = rendered.split("<image>", 1)
        
        # Tokenize text around image
        pre_ids = self.tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids
        post_ids = self.tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
        
        # Insert image token
        img_tok = torch.tensor([[self.IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
        input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(self.model.device)
        attention_mask = torch.ones_like(input_ids, device=self.model.device)
        
        # Process image
        px = self.model.get_vision_tower().image_processor(images=image, return_tensors="pt")["pixel_values"]
        px = px.to(self.model.device, dtype=self.model.dtype)
        
        # Generate response
        with torch.no_grad():
            out = self.model.generate(
                inputs=input_ids,
                attention_mask=attention_mask,
                images=px,
                max_new_tokens=256,
                do_sample=False,
            )
        
        # Decode output
        response = self.tokenizer.decode(out[0], skip_special_tokens=True)
        
        # Extract just the assistant's response
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()
        
        # Add RAG context information if available
        if rag_context:
            response += self._format_rag_context(rag_context)
        
        return response
    
    def classify_xray(self, image, xray_type="chest", use_rag=True):
        """
        Classify X-ray image for abnormalities with RAG enhancement
        
        Args:
            image: PIL Image or path to image file
            xray_type: Type of X-ray (chest, bone, dental, etc.)
            use_rag: Whether to use RAG enhancement
            
        Returns:
            tuple: (prediction, confidence, analysis, rag_info)
                - prediction: 0 (NORMAL) or 1 (ABNORMAL)  
                - confidence: float (estimated from response)
                - analysis: str (full model response)
                - rag_info: dict (RAG context information)
        """
        # Get analysis from FastVLM based on X-ray type
        if xray_type.lower() == "chest":
            prompt = "Is this chest X-ray normal or does it show any abnormalities like pneumonia? Answer with NORMAL or ABNORMAL and explain briefly."
        elif xray_type.lower() == "bone":
            prompt = "Is this bone X-ray normal or does it show any abnormalities like fractures? Answer with NORMAL or ABNORMAL and explain briefly."
        elif xray_type.lower() == "dental":
            prompt = "Is this dental X-ray normal or does it show any abnormalities like cavities or infections? Answer with NORMAL or ABNORMAL and explain briefly."
        else:
            prompt = f"Is this {xray_type} X-ray normal or does it show any abnormalities? Answer with NORMAL or ABNORMAL and explain briefly."
        
        # Get RAG-enhanced analysis
        analysis = self.analyze_xray(image, prompt, use_rag=use_rag)
        
        # Extract RAG information if available
        rag_info = {}
        if self.enable_rag and use_rag and self.rag_engine:
            try:
                query_type = "pneumonia" if xray_type.lower() == "chest" else "general"
                rag_result = self.rag_engine.rag_analyze(prompt, query_type=query_type)
                rag_info = {
                    'context_count': rag_result['context_count'],
                    'rag_enabled': rag_result['rag_enabled'],
                    'context_documents': rag_result['context_documents']
                }
            except Exception as e:
                rag_info = {'error': str(e), 'rag_enabled': False}
        
        # Parse response for classification
        analysis_lower = analysis.lower()
        
        # Look for negative indicators (no abnormalities = normal)
        no_abnormalities = any(phrase in analysis_lower for phrase in [
            "no signs of",
            "no abnormalities",
            "appears to be normal",
            "normal x-ray",
            "no visible signs of",
            "no evidence of",
            "unremarkable",
            "normal findings"
        ])
        
        # Look for positive indicators (has abnormalities)
        has_abnormalities = any(phrase in analysis_lower for phrase in [
            "shows abnormalities",
            "signs of",
            "consistent with",
            "abnormal findings",
            "indicates",
            "evidence of",
            "suggests",
            "abnormal"
        ])
        
        # Determine prediction with RAG-enhanced confidence
        base_confidence = 0.75
        if self.enable_rag and use_rag and rag_info.get('context_count', 0) > 0:
            base_confidence += 0.1  # Boost confidence with RAG context
        
        if no_abnormalities and not has_abnormalities:
            prediction = 0  # NORMAL
            confidence = min(0.95, base_confidence + 0.1)
        elif has_abnormalities and not no_abnormalities:
            prediction = 1  # ABNORMAL
            confidence = min(0.95, base_confidence + 0.1)
        elif "normal" in analysis_lower and not has_abnormalities:
            prediction = 0
            confidence = base_confidence
        elif has_abnormalities:
            prediction = 1
            confidence = base_confidence
        else:
            # Uncertain - default to normal with low confidence
            prediction = 0
            confidence = 0.5
        
        return prediction, confidence, analysis, rag_info
    
    def _determine_query_type(self, prompt: str, image_type_hint: str = None) -> str:
        """
        Determine the query type for better RAG context retrieval
        
        Args:
            prompt: User prompt
            image_type_hint: Hint about image type from quick detection
            
        Returns:
            Query type string
        """
        prompt_lower = prompt.lower()
        
        # If we have a strong hint from image detection, use it
        if image_type_hint:
            if 'bone' in image_type_hint or 'limb' in image_type_hint:
                return 'bone'
            elif 'dental' in image_type_hint or 'tooth' in image_type_hint:
                return 'dental'
            elif 'chest' in image_type_hint or 'thorax' in image_type_hint:
                # Only use chest-specific queries if it's actually a chest X-ray
                if any(term in prompt_lower for term in ['pneumonia', 'infection', 'consolidation']):
                    return 'pneumonia'
                elif any(term in prompt_lower for term in ['normal', 'healthy', 'clear']):
                    return 'normal'
                else:
                    return 'general'
        
        # Fallback to prompt analysis
        if any(term in prompt_lower for term in ['pneumonia', 'infection', 'consolidation']):
            return 'pneumonia'
        elif any(term in prompt_lower for term in ['normal', 'healthy', 'clear']):
            return 'normal'
        elif any(term in prompt_lower for term in ['fracture', 'bone', 'break']):
            return 'bone'
        elif any(term in prompt_lower for term in ['dental', 'tooth', 'cavity']):
            return 'dental'
        else:
            return 'general'
    
    def _quick_image_type_detection(self, image) -> str:
        """
        Quick detection of X-ray type to help RAG retrieve relevant context
        Uses image aspect ratio and simple heuristics
        
        Args:
            image: PIL Image
            
        Returns:
            Image type hint (chest, bone, dental, limb, etc.)
        """
        width, height = image.size
        aspect_ratio = width / height
        
        # Simple heuristics based on typical X-ray dimensions
        # This is not perfect but helps avoid retrieving chest X-ray knowledge for limb X-rays
        if 0.7 <= aspect_ratio <= 1.3:
            # Square-ish images often chest X-rays
            return 'chest'
        elif aspect_ratio > 1.5 or aspect_ratio < 0.6:
            # Very wide or very tall images often limb/bone X-rays
            return 'bone_or_limb'
        else:
            return 'unknown'
    
    def _format_rag_context(self, context_docs: list) -> str:
        """
        Format RAG context information for display
        
        Args:
            context_docs: List of context documents
            
        Returns:
            Formatted context string
        """
        if not context_docs:
            return ""
        
        context_str = "\n\n---\n**📚 Medical Knowledge Sources:**\n"
        
        for i, doc in enumerate(context_docs[:3], 1):  # Show top 3 sources
            source = doc['metadata'].get('source', 'Medical Knowledge Base')
            topic = doc['metadata'].get('topic', 'Medical Information')
            relevance = doc.get('relevance_score', 0.0)
            
            context_str += f"{i}. **{topic.title()}** ({source}) - Relevance: {relevance:.2f}\n"
        
        context_str += "\n*This analysis was enhanced with medical knowledge retrieval.*"
        
        return context_str
    
    def _is_xray_image(self, image):
        """
        Validate if the uploaded image is an X-ray image
        
        Args:
            image: PIL Image
            
        Returns:
            bool: True if image appears to be an X-ray
        """
        # Convert to grayscale for analysis
        gray_image = image.convert('L')
        
        # Get image statistics
        width, height = gray_image.size
        pixels = list(gray_image.getdata())
        
        # X-ray characteristics:
        # 1. Typically grayscale/black and white
        # 2. High contrast between dark and light areas
        # 3. Specific aspect ratios (medical imaging standards)
        
        # Check if image is mostly grayscale (low color variance)
        if len(pixels) == 0:
            return False
            
        # Calculate contrast (standard deviation of pixel values)
        mean_pixel = sum(pixels) / len(pixels)
        variance = sum((pixel - mean_pixel) ** 2 for pixel in pixels) / len(pixels)
        contrast = variance ** 0.5
        
        # X-rays typically have high contrast
        is_high_contrast = contrast > 50
        
        # Check aspect ratio (medical X-rays have specific ratios)
        aspect_ratio = width / height
        is_medical_ratio = 0.5 <= aspect_ratio <= 2.0
        
        # Basic validation - can be enhanced with more sophisticated checks
        return is_high_contrast and is_medical_ratio
    
    def get_rag_stats(self) -> dict:
        """
        Get RAG system statistics
        
        Returns:
            Dictionary with RAG statistics
        """
        if self.enable_rag and self.rag_engine:
            return self.rag_engine.get_rag_stats()
        else:
            return {'rag_status': 'disabled'}
    
    def toggle_rag(self, enable: bool):
        """
        Toggle RAG functionality on/off
        
        Args:
            enable: Whether to enable RAG
        """
        if enable and not self.enable_rag:
            try:
                self.rag_engine = RAGEngine()
                self.enable_rag = True
                print("✓ RAG enhancement enabled")
            except Exception as e:
                print(f"⚠️  Failed to enable RAG: {e}")
        elif not enable and self.enable_rag:
            self.enable_rag = False
            print("RAG enhancement disabled")


if __name__ == "__main__":
    print("="*70)
    print("Enhanced X-Ray Analysis with RAG Integration")
    print("="*70 + "\n")
    
    # Initialize model with RAG
    print("Initializing FastVLM model with RAG enhancement...")
    model = XRayModelRAG(enable_rag=True)
    
    # Load test dataset
    print("Loading test dataset...")
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    from utils.dataset_loader import load_test_dataset
    test_dataset = load_test_dataset()
    
    print("\n" + "="*70)
    print("Example: RAG-Enhanced Image Analysis")
    print("="*70 + "\n")
    
    # Get first test image
    sample = test_dataset[0]
    image = sample['image']
    true_label = sample['label']
    
    print(f"True Label: {true_label} ({'NORMAL' if true_label == 0 else 'PNEUMONIA'})\n")
    
    # Analyze image with RAG
    print("RAG-Enhanced Analysis:")
    print("-" * 70)
    analysis = model.analyze_xray(image, use_rag=True)
    print(analysis)
    print("-" * 70)
    
    # Get RAG-enhanced classification
    prediction, confidence, analysis, rag_info = model.classify_xray(image, use_rag=True)
    print(f"\nRAG-Enhanced Classification:")
    print(f"  Prediction: {prediction} ({'NORMAL' if prediction == 0 else 'PNEUMONIA'})")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  RAG Context: {rag_info.get('context_count', 0)} documents")
    print(f"  Correct: {'✓ Yes' if prediction == true_label else '✗ No'}")
    
    # Get RAG stats
    rag_stats = model.get_rag_stats()
    print(f"\nRAG System Stats:")
    print(f"  Status: {rag_stats.get('rag_status', 'unknown')}")
    if 'vector_database' in rag_stats:
        print(f"  Knowledge Base: {rag_stats['vector_database']['total_documents']} documents")
    
    print("\n" + "="*70)
    print("Note: This system combines FastVLM with medical knowledge retrieval.")
    print("For medical diagnosis, always consult qualified healthcare professionals.")
    print("="*70)
