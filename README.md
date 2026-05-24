# Efficient Semantic Segmentation for Pascal VOC

This project implements efficient semantic segmentation models for the Pascal VOC dataset, with a focus on lightweight architectures suitable for resource-constrained environments.

## 🚀 Features

- **Multiple Efficient Models**: Ultra-lightweight segmentation models (NanoSeg, ExtremeNanoSeg, UltraMicroSeg, etc.)
- **Comprehensive Evaluation**: Automated metrics tracking with Weights & Biases integration
- **Inference Pipeline**: Ready-to-use inference script with proper padding handling
- **Model Comparison**: Built-in tools to compare model efficiency and performance

## 📁 Project Structure

```
DL_mini_comp/
├── models/                    # Model architectures
│   ├── NanoSeg.py
│   ├── ExtremeNanoSeg.py
│   ├── UltraMicroSeg.py
│   └── ... (20+ models)
├── data_utils.py              # Dataset utilities
├── train.py                   # Training loop
├── train_utils.py              # Training utilities
├── main.py                    # Main training script
├── inference.py               # Inference script
├── evaluate_test.py           # Test evaluation
├── wandb_model_comparison.py  # Model comparison tool
└── VOC2012_train_val/         # Pascal VOC dataset
```

## 🛠️ Setup

### Prerequisites

- Python 3.14+
- PyTorch 2.10+
- CUDA (recommended for training)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd DL_mini_comp

# Install dependencies using uv (recommended)
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Dataset Setup

1. Download Pascal VOC 2012 dataset:
```bash
# Create data directory
mkdir -p VOC2012_train_val

# Download and extract dataset
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xf VOCtrainval_11-May-2012.tar -C VOC2012_train_val
```

2. Ensure the dataset structure:
```
VOC2012_train_val/
├── JPEGImages/
├── SegmentationClass/
└── SegmentationObject/
```

## 🏋️ Training Process

### Basic Training

The training process is controlled through configuration classes in `main.py`. Here's how to train a model:

```bash
# Train the default model (ExtremeNanoSegV2)
python main.py

# Or using uv
uv run main.py
```

### Training Configuration

Modify the `Config` class in `main.py` to customize training:

```python
class Config:
    DATA_DIR: str = "./VOC2012_train_val"
    IMG_SIZE: int = 300
    NUM_CLASSES: int = 21
    IGNORE_INDEX: int = 255
    BATCH_SIZE: int = 32
    EPOCHS: int = 200
    LEARNING_RATE: float = 4e-4
    WEIGHT_DECAY: float = 1e-2
    WANDB_PROJECT: str = "pascal-voc-efficient-seg"
    WANDB_RUN_NAME: str = f"{Model.__name__}_f1"
```

### Training Different Models

To train a different model, modify the import in `main.py`:

```python
# Available models:
from models import NanoSeg as Model                    # Ultra-lightweight
from models import ExtremeNanoSeg as Model            # Extreme efficiency
from models import UltraMicroSeg as Model             # Micro architecture
from models import UNetModel as Model                 # Classic U-Net
from models import MobileNetV3LRASPPModel as Model    # MobileNet-based
# ... and many more
```

### Training Process Details

1. **Initialization**: Model is created and moved to GPU/CPU
2. **Metrics Calculation**: FLOPs and parameters are computed
3. **W&B Logging**: Automatic experiment tracking
4. **Data Loading**: Pascal VOC dataset with augmentations
5. **Training Loop**: 
   - Uses FocalDiceLoss for training
   - BinaryClassDiceScore for evaluation
   - Learning rate scheduling
   - Validation visualization
6. **Model Saving**: Best model checkpoint saved automatically

### Key Training Features

- **Automatic Mixed Precision**: For faster training
- **Data Augmentation**: Random crops, flips, color jitter
- **Early Stopping**: Based on validation dice score
- **Visualization**: Sample predictions logged to W&B
- **Efficiency Metrics**: GFLOPs, parameters, memory usage

## 🔍 Running Inference

### Basic Inference

```bash
# Run inference on a directory of images
python inference.py --in_dir /path/to/test/images --out_dir /path/to/output/masks

# Using uv
uv run inference.py --in_dir /path/to/test/images --out_dir /path/to/output/masks
```

### Inference Parameters

```bash
python inference.py \
    --in_dir /path/to/test/images \      # Input directory with images
    --out_dir /path/to/output/masks \    # Output directory for masks
    --checkpoint models/weights/UNetModel.pth \  # Model checkpoint
    --img_size 300 \                      # Input image size
```

### Supported Image Formats

- JPG/JPEG
- PNG
- BMP
- TIFF

### Inference Process

1. **Image Preprocessing**:
   - Resize to maintain aspect ratio
   - Pad to square (300x300)
   - Normalize with ImageNet stats

2. **Model Inference**:
   - Load trained model with `switch_to_deploy()`
   - Run forward pass
   - Convert logits to class predictions

3. **Postprocessing**:
   - **Crop padding regions** (removes artifacts)
   - Resize to original image dimensions
   - Convert to binary mask (0/255)

4. **Output**:
   - Binary segmentation masks
   - Same filename as input (with .png extension)
   - Saved in specified output directory

### Example Usage

```bash
# Process test images
python inference.py \
    --in_dir ./test_images \
    --out_dir ./output_masks \
    --checkpoint models/weights/NanoSeg.pth

# Results:
# ./test_images/image1.jpg → ./output_masks/image1.png
# ./test_images/image2.png → ./output_masks/image2.png
```

## 📊 Model Evaluation & Comparison

### Compare All Models

```bash
# Fetch and compare all trained models from W&B
python wandb_model_comparison.py

# Using uv
uv run wandb_model_comparison.py
```

### Evaluate Single Model

```bash
# Evaluate on test set
python evaluate_test.py --checkpoint models/weights/YourModel.pth

# Using uv
uv run evaluate_test.py --checkpoint models/weights/YourModel.pth
```

### Model Metrics

The comparison tool provides:
- **Dice Score**: Segmentation accuracy
- **GFLOPs**: Computational cost
- **Parameters**: Model size
- **Efficiency Ratio**: Dice/GFLOPs
- **Training Config**: Learning rate, batch size, epochs

## 🎯 Model Selection Guide

| Model | Parameters | GFLOPs | Dice Score | Use Case |
|-------|------------|--------|------------|----------|
| NanoSeg | ~50K | 0.00002 | 0.52 | Ultra-lightweight devices |
| ExtremeNanoSeg | ~100K | 0.00006 | 0.47 | Edge AI, mobile |
| UltraMicroSeg | ~1.7K | 0.00095 | 0.66 | Real-time applications |
| UNetModel | ~31M | 0.098 | 0.74 | High accuracy needed |
| MobileNetV3LRASPP | ~2.2M | 0.071 | 0.71 | Balanced performance |

## 🔧 Advanced Usage

### Custom Training

Create your own training script:

```python
from models import YourModel as Model
from train import train

class CustomConfig:
    # Your custom configuration
    IMG_SIZE = 512
    BATCH_SIZE = 16
    # ... other parameters

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(num_classes=21)
    train(model, CustomConfig(), device)
```

### Knowledge Distillation

For training with teacher-student setup:

```bash
python train_kd.py --teacher_model UNetModel --student_model NanoSeg
```

### Batch Inference

For processing large datasets:

```bash
# Process with specific batch size
python inference.py \
    --in_dir ./large_dataset \
    --out_dir ./results \
    --batch_size 8 \
    --checkpoint models/weights/YourModel.pth
```

## 📝 Notes

- **GPU Recommended**: Training benefits significantly from GPU acceleration
- **Memory Usage**: Models range from 1KB to 30MB parameters
- **Inference Speed**: NanoSeg can run at >1000 FPS on modern GPUs
- **Dataset**: Pascal VOC 2012 with 21 classes (including background)
- **Input Size**: Default 300x300, configurable per model

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size in config
   - Use smaller image size
   - Enable gradient checkpointing

2. **Dataset Not Found**:
   - Ensure VOC2012_train_val directory exists
   - Check dataset structure matches requirements

3. **Checkpoint Loading Error**:
   - Verify model architecture matches checkpoint
   - Use `strict=False` in load_state_dict if needed

4. **Inference Artifacts**:
   - Ensure proper padding handling (fixed in latest version)
   - Check image preprocessing parameters

### Performance Tips

- Use `torch.backends.cudnn.benchmark = True` for consistent input sizes
- Enable mixed precision training for faster training
- Use appropriate batch size for your GPU memory
- Consider model quantization for deployment

## 📄 License

[Add your license information here]

## 🤝 Contributing

[Add contribution guidelines here]