# Add parent directory to path so we can import the package
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from image_detection_package import get_landmark
from image_detection_package import get_landmark_qwen

res = get_landmark(r"D:\2024-2025\Map\image_detection_package\test1.jpg")
print(res)  # {'success': True, 'landmark': '...'}


info = get_landmark_qwen(r"D:\2024-2025\Map\image_detection_package\test1.jpg", return_details=True)
print(info)