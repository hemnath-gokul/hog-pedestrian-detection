"""HOG + linear SVM pedestrian detection, implemented from scratch."""

from .detector import DetectorConfig, HOGPedestrianDetector
from .hog import HOGParams, hog_descriptor, hog_feature_map

__all__ = ["DetectorConfig", "HOGParams", "HOGPedestrianDetector", "hog_descriptor", "hog_feature_map"]
__version__ = "1.0.0"
