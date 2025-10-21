"""
Load and Use Test Dataset - Chest X-Ray Classification
Dataset: keremberke/chest-xray-classification (Test split only)
Labels: 0 = NORMAL, 1 = PNEUMONIA
"""

from datasets import Dataset, Image
from pathlib import Path

def load_test_dataset():
    """Load the test dataset from local directory"""
    test_dir = Path("./chest_xray_data/test")
    
    if not test_dir.exists():
        print("❌ Test dataset not found!")
        print("Run './download_test_data.sh' or './quick_download_test.sh' first")
        return None
    
    # Create dataset from images
    data = {"image": [], "label": [], "image_path": []}
    label_map = {"NORMAL": 0, "PNEUMONIA": 1}
    
    for label_name, label_id in label_map.items():
        label_dir = test_dir / label_name
        if label_dir.exists():
            image_files = list(label_dir.glob("*.jpg")) + list(label_dir.glob("*.jpeg")) + list(label_dir.glob("*.png"))
            for img_path in image_files:
                data["image"].append(str(img_path))
                data["label"].append(label_id)
                data["image_path"].append(str(img_path))
    
    return Dataset.from_dict(data).cast_column("image", Image())

# ============================================================================
# Main execution - Load and display test dataset info
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("Loading Test Dataset")
    print("="*70)
    
    # Load test dataset
    test_dataset = load_test_dataset()
    
    if test_dataset is None:
        exit(1)
    
    # Statistics
    test_labels = test_dataset['label']
    normal_count = sum(1 for l in test_labels if l == 0)
    pneumonia_count = sum(1 for l in test_labels if l == 1)
    
    print(f"\n✓ Test dataset loaded: {len(test_dataset)} images")
    print(f"\n📊 Test Dataset Statistics:")
    print(f"  Total images: {len(test_dataset)}")
    print(f"  NORMAL (0): {normal_count} ({normal_count/len(test_dataset)*100:.1f}%)")
    print(f"  PNEUMONIA (1): {pneumonia_count} ({pneumonia_count/len(test_dataset)*100:.1f}%)")
    
    # Show first example
    print("\n" + "="*70)
    print("Example Usage:")
    print("="*70)
    
    sample = test_dataset[0]
    label_name = "NORMAL" if sample['label'] == 0 else "PNEUMONIA"
    
    print(f"\n# Access single example:")
    print(f"sample = test_dataset[0]")
    print(f"  Label: {sample['label']} ({label_name})")
    print(f"  Image: {sample['image']}")
    
    print(f"\n# Get all images and labels:")
    print(f"images = test_dataset['image']  # {len(test_dataset)} images")
    print(f"labels = test_dataset['label']  # {len(test_dataset)} labels")
    
    print(f"\n# Iterate through dataset:")
    print(f"for item in test_dataset:")
    print(f"    image = item['image']  # PIL Image")
    print(f"    label = item['label']  # 0 or 1")
    
    print("\n" + "="*70)
