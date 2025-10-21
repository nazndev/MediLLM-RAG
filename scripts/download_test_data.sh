#!/bin/bash

# ============================================================================
# Download Test Data Only - Chest X-Ray Classification Dataset
# ============================================================================
# This script downloads only the test split of the dataset
# Dataset: keremberke/chest-xray-classification
# ============================================================================

echo "======================================================================"
echo "Downloading Test Dataset Only"
echo "======================================================================"
echo "Dataset: keremberke/chest-xray-classification"
echo "Split: Test (582 images)"
echo "Labels: NORMAL (0), PNEUMONIA (1)"
echo "----------------------------------------------------------------------"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo ""
    echo "Activating virtual environment..."
    source .venv/bin/activate
else
    echo ""
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv .venv
    source .venv/bin/activate
fi

# Install required packages
echo ""
echo "Installing required packages..."
pip install -q datasets huggingface-hub Pillow

# Run the Python script to download test data
echo ""
echo "======================================================================"
echo "Downloading and extracting test data..."
echo "======================================================================"

python3 << 'EOF'
from huggingface_hub import hf_hub_download
from pathlib import Path
import zipfile

# Setup
data_dir = Path("./chest_xray_data")
data_dir.mkdir(exist_ok=True)
repo_id = "keremberke/chest-xray-classification"

# Download test split
print("\n📥 Downloading test.zip from Hugging Face...")
zip_path = hf_hub_download(
    repo_id=repo_id,
    filename="data/test.zip",
    repo_type="dataset"
)

# Extract
test_dir = data_dir / "test"
test_dir.mkdir(exist_ok=True)

print("📦 Extracting test images...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(test_dir)

# Count files
normal_dir = test_dir / "NORMAL"
pneumonia_dir = test_dir / "PNEUMONIA"

normal_count = len(list(normal_dir.glob("*.jpg"))) if normal_dir.exists() else 0
pneumonia_count = len(list(pneumonia_dir.glob("*.jpg"))) if pneumonia_dir.exists() else 0

print("\n" + "="*70)
print("✅ Test Dataset Downloaded Successfully!")
print("="*70)
print(f"\n📊 Statistics:")
print(f"  Total images: {normal_count + pneumonia_count}")
print(f"  NORMAL: {normal_count}")
print(f"  PNEUMONIA: {pneumonia_count}")
print(f"\n📁 Location: {test_dir}")
print(f"  - NORMAL images: {normal_dir}")
print(f"  - PNEUMONIA images: {pneumonia_dir}")
print("\n" + "="*70)
EOF

echo ""
echo "======================================================================"
echo "✅ Download Complete!"
echo "======================================================================"
echo ""
echo "Test data is now available at: ./chest_xray_data/test/"
echo ""
echo "Directory structure:"
echo "  chest_xray_data/"
echo "  └── test/"
echo "      ├── NORMAL/        (171 images)"
echo "      └── PNEUMONIA/     (411 images)"
echo ""
echo "Next steps:"
echo "  - Use use_test_dataset.py to load the test data"
echo "  - Or access images directly from chest_xray_data/test/"
echo ""
echo "======================================================================"
