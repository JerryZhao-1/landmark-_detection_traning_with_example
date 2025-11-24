import os
import sys

# Add the current directory to sys.path to ensure we can import the package
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from image_detection_package.landmark_predictor import LandmarkPredictor

def main():
    # Path to the model file. 
    # If you just trained a model, it might be in the current directory as 'best_landmark_model_finetuned.pt'
    # The package expects the model to be relative to the predictor script or provided as an absolute path.
    # Here we assume the model is in the package directory for the example to work out-of-the-box 
    # if you copied the pre-trained model there.
    
    # If you want to use a newly trained model from the root:
    model_path = os.path.abspath('best_landmark_model_finetuned.pt')
    
    # Check if model exists in root, otherwise fall back to package default
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}, using default package model path...")
        model_path = 'best_landmark_model_finetuned.pt' # This is relative to landmark_predictor.py inside the package

    try:
        predictor = LandmarkPredictor(model_path=model_path)
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        print("Please ensure 'best_landmark_model_finetuned.pt' exists.")
        return

    # Test image path
    # We use the test image included in the package
    test_image_path = os.path.join('image_detection_package', 'test1.jpg')
    
    if not os.path.exists(test_image_path):
        print(f"Test image not found at {test_image_path}")
        return

    print(f"Predicting image: {test_image_path}")
    result = predictor.predict_image(test_image_path)
    
    predictor.print_prediction_result(result)

if __name__ == "__main__":
    main()
