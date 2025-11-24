# Landmark Detection Training & Inference Package

This repository contains the tools and scripts for training a landmark detection model using MobileNetV3 and performing inference using the trained model.

## Project Structure

- `train_mobilenetv3_landmarks.py`: Script to fine-tune a MobileNetV3 model on your landmark dataset.
- `image_detection_package/`: A Python package containing the predictor, services, and utilities for landmark detection.
  - `landmark_predictor.py`: Core class for loading the model and making predictions.
  - `qwen_vl_service.py`: Service for Qwen-VL integration (if applicable).
- `requirements.txt`: List of Python dependencies.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Training the Model

To train your own landmark detection model, follow these steps:

1.  **Prepare Dataset**:
    Create a directory named `landmark_data` (or specify another name via environment variable).
    Inside it, create two subdirectories: `train` and `val`.
    Inside `train` and `val`, create subfolders for each class (landmark name) and place your images there.

    Structure:
    ```
    landmark_data/
    ├── train/
    │   ├── landmark_A/
    │   │   ├── img1.jpg
    │   │   └── ...
    │   └── landmark_B/
    │       ├── img1.jpg
    │       └── ...
    └── val/
        ├── landmark_A/
        │   ├── img1.jpg
        │   └── ...
        └── landmark_B/
            ├── img1.jpg
            └── ...
    ```

2.  **Run Training**:
    Run the training script. You can optionally set the `LANDMARK_DATA_DIR` environment variable if your data is in a different location.

    ```bash
    # Default (looks for 'landmark_data' in current dir)
    python train_mobilenetv3_landmarks.py
    
    # Custom data directory (Linux/Mac)
    # export LANDMARK_DATA_DIR=path/to/your/data
    # python train_mobilenetv3_landmarks.py

    # Custom data directory (Windows CMD)
    # set LANDMARK_DATA_DIR=path\to\your\data
    # python train_mobilenetv3_landmarks.py
    ```

3.  **Output**:
    The script will save the best model to `best_landmark_model_finetuned.pt` by default.

## Inference / Usage

You can use the `image_detection_package` to make predictions using the trained model.

### Example

See `example_usage.py` for a complete example.

```python
from image_detection_package.landmark_predictor import LandmarkPredictor

# Initialize predictor (ensure the model file is in the package or specified path)
# By default, it looks for 'best_landmark_model_finetuned.pt' inside the package directory
# You may need to move your trained model there or update the path.
predictor = LandmarkPredictor(model_path='../best_landmark_model_finetuned.pt') 

# Predict a single image
result = predictor.predict_image('path/to/test_image.jpg')
predictor.print_prediction_result(result)
```

### Command Line Usage

The `landmark_predictor.py` can also be run directly:

```bash
python image_detection_package/landmark_predictor.py --image path/to/image.jpg
```

## Notes

- The training script uses `MobileNetV3 Large` and fine-tunes the last linear layer.
- Ensure you have CUDA enabled if you want to train on GPU.
