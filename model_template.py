"""
Chest X-Ray Analysis using Apple FastVLM
Vision-Language Model for analyzing medical images
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import re


class XRayModel:
    """
    Chest X-Ray Analysis Model using Apple FastVLM (Vision-Language Model)
    
    Model: apple/FastVLM-0.5B
    Task: Image analysis and description (VLM approach)
    Note: This is a general-purpose VLM, not specifically trained for medical diagnosis
    """
    
    def __init__(self):
        """Initialize the FastVLM model"""
        self.model_name = "apple/FastVLM-0.5B"
        self.IMAGE_TOKEN_INDEX = -200  # Required by FastVLM
        
        print(f"Loading model: {self.model_name}")
        print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        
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
        
        print(f"✓ Model loaded successfully!")
        print(f"  Type: FastVLM (Vision-Language Model)")
        print(f"  Approach: Text generation from image analysis\n")
    
    def analyze_xray(self, image, prompt="Analyze this chest X-ray image. Does it show signs of pneumonia or is it normal? Explain your reasoning."):
        """
        Analyze a chest X-ray image using FastVLM
        
        Args:
            image: PIL Image or path to image file
            prompt: Question/instruction for the model
            
        Returns:
            str: Model's analysis of the image
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be PIL Image or file path")
        
        # Build chat messages
        messages = [
            {"role": "user", "content": f"<image>\n{prompt}"}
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
        
        return response
    
    def classify_xray(self, image):
        """
        Classify chest X-ray as NORMAL or PNEUMONIA
        Uses FastVLM to analyze the image and extracts classification
        
        Args:
            image: PIL Image or path to image file
            
        Returns:
            tuple: (prediction, confidence, analysis)
                - prediction: 0 (NORMAL) or 1 (PNEUMONIA)  
                - confidence: float (estimated from response)
                - analysis: str (full model response)
        """
        # Get analysis from FastVLM
        prompt = "Is this chest X-ray normal or does it show pneumonia? Answer with NORMAL or PNEUMONIA and explain briefly."
        analysis = self.analyze_xray(image, prompt)
        
        # Parse response for classification
        analysis_lower = analysis.lower()
        
        # Look for negative indicators (no pneumonia = normal)
        no_pneumonia = any(phrase in analysis_lower for phrase in [
            "no signs of pneumonia",
            "no pneumonia",
            "not pneumonia",
            "does not show pneumonia",
            "appears to be normal",
            "normal chest x-ray",
            "no visible signs of pneumonia"
        ])
        
        # Look for positive indicators (has pneumonia)
        has_pneumonia = any(phrase in analysis_lower for phrase in [
            "shows pneumonia",
            "signs of pneumonia",
            "consistent with pneumonia",
            "pneumonia present",
            "indicates pneumonia"
        ])
        
        # Determine prediction
        if no_pneumonia and not has_pneumonia:
            prediction = 0  # NORMAL
            confidence = 0.85
        elif has_pneumonia and not no_pneumonia:
            prediction = 1  # PNEUMONIA
            confidence = 0.85
        elif "normal" in analysis_lower and not has_pneumonia:
            prediction = 0
            confidence = 0.8
        elif has_pneumonia:
            prediction = 1
            confidence = 0.75
        else:
            # Uncertain - default to normal with low confidence
            prediction = 0
            confidence = 0.5
        
        return prediction, confidence, analysis
    
    def predict_image(self, image_path):
        """
        Predict classification for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            tuple: (prediction, confidence)
        """
        prediction, confidence, _ = self.classify_xray(image_path)
        return prediction, confidence


if __name__ == "__main__":
    print("="*70)
    print("Chest X-Ray Analysis with Apple FastVLM")
    print("="*70 + "\n")
    
    # Initialize model
    print("Initializing FastVLM model...")
    model = XRayModel()
    
    # Load test dataset
    print("Loading test dataset...")
    from use_test_dataset import load_test_dataset
    test_dataset = load_test_dataset()
    
    print("\n" + "="*70)
    print("Example: Image Analysis")
    print("="*70 + "\n")
    
    # Get first test image
    sample = test_dataset[0]
    image = sample['image']
    true_label = sample['label']
    
    print(f"True Label: {true_label} ({'NORMAL' if true_label == 0 else 'PNEUMONIA'})\n")
    
    # Analyze image
    print("Model Analysis:")
    print("-" * 70)
    analysis = model.analyze_xray(image)
    print(analysis)
    print("-" * 70)
    
    # Get classification
    prediction, confidence, _ = model.classify_xray(image)
    print(f"\nExtracted Classification:")
    print(f"  Prediction: {prediction} ({'NORMAL' if prediction == 0 else 'PNEUMONIA'})")
    print(f"  Estimated Confidence: {confidence:.2%}")
    print(f"  Correct: {'✓ Yes' if prediction == true_label else '✗ No'}")
    
    print("\n" + "="*70)
    print("\nNote: FastVLM is a general-purpose vision-language model.")
    print("For medical diagnosis, use models specifically trained for chest X-rays.")
    print("="*70)
