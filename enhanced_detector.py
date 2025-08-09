"""
Enhanced CPU-Optimized Real-Time Face Detection and Age/Gender Classification Pipeline

This module implements a high-performance face detection and classification system optimized
for CPU-only environments with the following features:
- OpenCV face detection with tracking between frames
- ONNX Runtime inference for age/gender classification
- Quantized model support with FP32 fallback
- Frame-level optimization and latency monitoring
"""

import cv2
import numpy as np
import time
import logging
import os
from typing import Optional, Tuple, List, Dict, Any
import onnxruntime as ort
import visual_config

# Import configuration for low light settings
try:
    import low_light_config as config
    DETECTION_CONFIDENCE_THRESHOLD = config.DETECTION_CONFIDENCE_THRESHOLD
    CLAHE_CLIP_LIMIT = config.CLAHE_CLIP_LIMIT
    CLAHE_TILE_SIZE = config.CLAHE_TILE_SIZE
    GAMMA_CORRECTION_DARK = config.GAMMA_CORRECTION_DARK
    GAMMA_CORRECTION_NORMAL = config.GAMMA_CORRECTION_NORMAL
    BRIGHTNESS_THRESHOLD_DARK = config.BRIGHTNESS_THRESHOLD_DARK
    BRIGHTNESS_THRESHOLD_NORMAL = config.BRIGHTNESS_THRESHOLD_NORMAL
    CAMERA_EXPOSURE = config.CAMERA_EXPOSURE
    CAMERA_GAIN = config.CAMERA_GAIN
    CAMERA_BRIGHTNESS = config.CAMERA_BRIGHTNESS
    CAMERA_CONTRAST = config.CAMERA_CONTRAST
    MIN_FACE_SIZE = config.MIN_FACE_SIZE
    MAX_FACE_SIZE = config.MAX_FACE_SIZE
    HAAR_MIN_NEIGHBORS = config.HAAR_MIN_NEIGHBORS
    HAAR_SCALE_FACTOR = config.HAAR_SCALE_FACTOR
except ImportError:
    # Fallback values if config file is not available
    DETECTION_CONFIDENCE_THRESHOLD = 0.3
    CLAHE_CLIP_LIMIT = 3.0
    CLAHE_TILE_SIZE = (8, 8)
    GAMMA_CORRECTION_DARK = 1.5
    GAMMA_CORRECTION_NORMAL = 1.2
    BRIGHTNESS_THRESHOLD_DARK = 50
    BRIGHTNESS_THRESHOLD_NORMAL = 80
    CAMERA_EXPOSURE = -4
    CAMERA_GAIN = 30
    CAMERA_BRIGHTNESS = 0.6
    CAMERA_CONTRAST = 0.7
    MIN_FACE_SIZE = 25
    MAX_FACE_SIZE = 300
    HAAR_MIN_NEIGHBORS = 3
    HAAR_SCALE_FACTOR = 1.05

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CPUOptimizedDetector:
    """
    CPU-optimized real-time face detection and age/gender classification pipeline.
    
    Features:
    - Efficient face detection with tracking
    - ONNX Runtime inference with quantization support
    - Frame-level performance optimization
    - Clean logging and latency monitoring
    """
    
    # Configuration constants
    DETECTION_INTERVAL = 4  # Run full detection every N frames
    MAX_FRAME_WIDTH = 400   # Downscale frames for detection
    FACE_INPUT_SIZE = 128   # Model input size (128 or 160)
    TRACKER_TYPE = 'CSRT'   # Tracker type: 'CSRT' or 'KCF'
    
    # Age bins for classification
    AGE_BINS = ['0-2', '4-6', '8-12', '15-20', '25-32', '38-43', '48-53', '60+']
    GENDER_LABELS = ['Male', 'Female']
    
    #Add emotion labels
    EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    def __init__(self, face_model_path: Optional[str] = None, age_gender_model_path: Optional[str] = None, emotion_model_path: Optional[str] = None):
        """
        Initialize the detector with model paths.
        
        Args:
            face_model_path: Path to face detection model directory
            age_gender_model_path: Path to age/gender ONNX model
            emotion_model_path: Path to emotion model (H5 or ONNX)
        """
        self.frame_count = 0
        self.face_trackers = []
        self.last_detection_time = 0
        self.tracking_enabled = True  # Will be set to False if trackers not available
        
        # Visual enhancement settings
        self.enhancement_enabled = True
        self.current_preset = 'normal'
        self.brightness_level = 1.0
        self.show_performance_info = True  # Control for performance display
        
        # Load visual configuration
        self.camera_config = visual_config.CAMERA_CONFIG.copy()
        self.enhancement_config = visual_config.ENHANCEMENT_CONFIG.copy()
        self.detection_config = visual_config.DETECTION_CONFIG.copy()
        self.display_config = visual_config.DISPLAY_CONFIG.copy()
        
        # Initialize face detection
        self.face_detector = self._load_face_detector(face_model_path)
        
        # Test if tracking is available
        self._test_tracking_availability()
        
        # Initialize age/gender model
        self.age_gender_session = self._load_age_gender_model(age_gender_model_path)
        
        # Initialize emotion model
        self.emotion_session = self._load_emotion_model(emotion_model_path)
        
        # Create CLAHE object for histogram equalization
        self.clahe = cv2.createCLAHE(
            clipLimit=self.enhancement_config['clahe_clip_limit'],
            tileGridSize=self.enhancement_config['clahe_grid_size']
        )
        
        logger.info(f"Detector initialized with detection interval: {self.DETECTION_INTERVAL}")
        logger.info(f"Frame downscale width: {self.MAX_FRAME_WIDTH}px")
        logger.info(f"Face input size: {self.FACE_INPUT_SIZE}x{self.FACE_INPUT_SIZE}")
        logger.info(f"Tracking enabled: {self.tracking_enabled}")
        logger.info(f"Enhancement enabled: {self.enhancement_enabled}")
        logger.info(f"Current lighting preset: {self.current_preset}")
        logger.info(f"Emotion model enabled: {self.emotion_session is not None}")
    
    def _test_tracking_availability(self):
        """
        Test if OpenCV tracking is available and set tracking_enabled flag.
        """
        try:
            # Create a small test image
            test_frame = np.zeros((100, 100, 3), dtype=np.uint8)
            test_bbox = (10, 10, 50, 50)
            
            # Try to create a tracker
            test_tracker = None
            try:
                # Try new API first
                if self.TRACKER_TYPE == 'CSRT':
                    test_tracker = cv2.legacy.TrackerCSRT_create()
                else:
                    test_tracker = cv2.legacy.TrackerKCF_create()
            except AttributeError:
                # Try old API
                if self.TRACKER_TYPE == 'CSRT':
                    test_tracker = cv2.TrackerCSRT_create()
                else:
                    test_tracker = cv2.TrackerKCF_create()
            
            if test_tracker is not None:
                success = test_tracker.init(test_frame, test_bbox)
                if success:
                    self.tracking_enabled = True
                    logger.info(f"Tracking available: {self.TRACKER_TYPE}")
                else:
                    self.tracking_enabled = False
                    logger.warning("Tracker initialization failed, disabling tracking")
            else:
                self.tracking_enabled = False
                
        except Exception as e:
            self.tracking_enabled = False
            logger.warning(f"Tracking not available: {e}")
            logger.info("Detection will run every frame (no tracking)")
    
    def _load_face_detector(self, model_path: str = None) -> cv2.dnn.Net:
        """
        Load OpenCV DNN face detector (Res10 SSD).
        
        Args:
            model_path: Path to model directory containing deploy.prototxt and .caffemodel
            
        Returns:
            Loaded face detection network
        """
        if model_path is None:
            model_path = "Model"
        
        # Use existing OpenCV face detector files
        prototxt_path = os.path.join(model_path, "opencv_face_detector.pbtxt")
        model_file_path = os.path.join(model_path, "opencv_face_detector_uint8.pb")
        
        if not os.path.exists(prototxt_path) or not os.path.exists(model_file_path):
            logger.warning("OpenCV face detector files not found, using Haar cascades as fallback")
            return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        try:
            net = cv2.dnn.readNetFromTensorflow(model_file_path, prototxt_path)
            logger.info("Loaded OpenCV DNN face detector")
            return net
        except Exception as e:
            logger.warning(f"Failed to load DNN face detector: {e}, using Haar cascades")
            return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    def _load_age_gender_model(self, model_path: str = None) -> Optional[ort.InferenceSession]:
        """
        Load ONNX age/gender classification model with quantization support.
        
        Args:
            model_path: Path to ONNX model file
            
        Returns:
            ONNX Runtime inference session or None if model not available
        """
        if model_path is None:
            # Try to find ONNX model in standard locations
            possible_paths = [
                "Model/onnx/age_gender_mobilenetv2_dummy.onnx",
                "Model/quantized/age_gender_mobilenetv2_dummy_int8.onnx",
                "Model/onnx/age_gender_mobilenetv2.onnx",
                "Model/quantized/age_gender_mobilenetv2_int8.onnx",
                "age_gender_model.onnx"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if model_path is None or not os.path.exists(model_path):
            logger.warning("ONNX age/gender model not found. Age/gender prediction disabled.")
            logger.info("To enable age/gender prediction, place a MobileNetV2 ONNX model at:")
            logger.info("  Model/onnx/age_gender_mobilenetv2.onnx (FP32)")
            logger.info("  Model/quantized/age_gender_mobilenetv2_int8.onnx (INT8)")
            return None
        
        try:
            # Try to load quantized model first
            if 'int8' in model_path.lower() or 'quantized' in model_path.lower():
                providers = ['CPUExecutionProvider']
                session = ort.InferenceSession(model_path, providers=providers)
                logger.info(f"Loaded quantized INT8 ONNX model: {model_path}")
            else:
                providers = ['CPUExecutionProvider']
                session = ort.InferenceSession(model_path, providers=providers)
                logger.info(f"Loaded FP32 ONNX model: {model_path}")
            
            return session
            
        except Exception as e:
            logger.error(f"Failed to load ONNX model {model_path}: {e}")
            return None
    
    def _load_emotion_model(self, model_path: str = None):
        """
        Load emotion classification model (H5 or ONNX format).
        
        Args:
            model_path: Path to emotion model file
            
        Returns:
            Loaded emotion model or None if model not available
        """
        if model_path is None:
            # Try to find emotion model in standard locations
            possible_paths = [
                "Model/emotion_model.h5",
                "Model/onnx/emotion_model.onnx",
                "Model/quantized/emotion_model_int8.onnx",
                "emotion_model.h5",
                "emotion_model.onnx"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if model_path is None or not os.path.exists(model_path):
            logger.warning("Emotion model not found. Emotion prediction disabled.")
            logger.info("To enable emotion prediction, place an emotion model at:")
            logger.info("  Model/emotion_model.h5 (TensorFlow/Keras)")
            logger.info("  Model/onnx/emotion_model.onnx (ONNX)")
            return None
        
        try:
            # Check if it's an ONNX model
            if model_path.endswith('.onnx'):
                import onnxruntime as ort
                providers = ['CPUExecutionProvider']
                session = ort.InferenceSession(model_path, providers=providers)
                logger.info(f"Loaded ONNX emotion model: {model_path}")
                return {'type': 'onnx', 'session': session}
            
            # Check if it's a TensorFlow/Keras model
            elif model_path.endswith('.h5'):
                try:
                    import tensorflow as tf
                    model = tf.keras.models.load_model(model_path)
                    logger.info(f"Loaded TensorFlow emotion model: {model_path}")
                    return {'type': 'tensorflow', 'model': model}
                except ImportError:
                    logger.error("TensorFlow not available for H5 model loading")
                    return None
            else:
                logger.warning(f"Unknown emotion model format: {model_path}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to load emotion model {model_path}: {e}")
            return None
    
    def _downscale_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Downscale frame for efficient detection while preserving aspect ratio.
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple of (downscaled_frame, scale_factor)
        """
        height, width = frame.shape[:2]
        
        if width <= self.MAX_FRAME_WIDTH:
            return frame, 1.0
        
        scale_factor = self.MAX_FRAME_WIDTH / width
        new_width = self.MAX_FRAME_WIDTH
        new_height = int(height * scale_factor)
        
        downscaled = cv2.resize(frame, (new_width, new_height))
        return downscaled, scale_factor
    
    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance frame for better visibility and face detection in low light.
        
        Args:
            frame: Input frame
            
        Returns:
            Enhanced frame
        """
        if not self.enhancement_enabled:
            return frame
        
        enhanced = frame.copy()
        
        # Apply gamma correction for brightness
        gamma = self.enhancement_config['gamma_correction'] * self.brightness_level
        if gamma != 1.0:
            gamma_table = np.array([((i / 255.0) ** gamma) * 255 
                                  for i in np.arange(0, 256)]).astype("uint8")
            enhanced = cv2.LUT(enhanced, gamma_table)
        
        # Apply brightness boost
        brightness_boost = self.enhancement_config['brightness_boost'] * self.brightness_level
        if brightness_boost > 0:
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.0, beta=brightness_boost)
        
        # Apply contrast boost
        contrast_boost = self.enhancement_config['contrast_boost']
        if contrast_boost != 1.0:
            enhanced = cv2.convertScaleAbs(enhanced, alpha=contrast_boost, beta=0)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        if self.enhancement_config['enable_clahe']:
            # Convert to LAB color space
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            # Apply CLAHE to L channel
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            # Convert back to BGR
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Apply denoising
        denoise_strength = self.enhancement_config['denoise_strength']
        if denoise_strength > 0:
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 
                                                     denoise_strength, denoise_strength, 7, 21)
        
        # Apply sharpening
        sharpen_strength = self.enhancement_config['sharpen_strength']
        if sharpen_strength > 0:
            kernel = np.array([[-1, -1, -1],
                             [-1, 9, -1],
                             [-1, -1, -1]]) * sharpen_strength
            enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced
    
    def apply_lighting_preset(self, preset_name: str):
        """
        Apply a lighting preset configuration.
        
        Args:
            preset_name: Name of the preset ('bright', 'normal', 'dark', 'very_dark')
        """
        if preset_name in visual_config.LIGHTING_PRESETS:
            preset = visual_config.LIGHTING_PRESETS[preset_name]
            
            # Update camera config
            self.camera_config.update(preset['camera'])
            
            # Update enhancement config
            self.enhancement_config.update(preset['enhancement'])
            
            # Recreate CLAHE with new settings
            self.clahe = cv2.createCLAHE(
                clipLimit=self.enhancement_config['clahe_clip_limit'],
                tileGridSize=self.enhancement_config['clahe_grid_size']
            )
            
            self.current_preset = preset_name
            logger.info(f"Applied lighting preset: {preset_name}")
        else:
            logger.warning(f"Unknown preset: {preset_name}")
    
    def adjust_brightness(self, delta: float):
        """
        Adjust brightness level.
        
        Args:
            delta: Change in brightness level (-0.5 to +0.5)
        """
        self.brightness_level = max(0.5, min(2.0, self.brightness_level + delta))
        logger.info(f"Brightness level: {self.brightness_level:.2f}")
    
    def _enhance_frame_for_detection(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance frame for better face detection in low light conditions.
        
        Args:
            frame: Input frame
            
        Returns:
            Enhanced frame
        """
        # Convert to LAB color space for better luminance control
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
        L = clahe.apply(L)
        
        # Merge channels and convert back to BGR
        enhanced = cv2.merge([L, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Additional brightness adjustment if the frame is too dark
        mean_brightness = np.mean(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))
        if mean_brightness < BRIGHTNESS_THRESHOLD_DARK:  # Very dark
            gamma = GAMMA_CORRECTION_DARK
            enhanced = np.power(enhanced / 255.0, 1.0 / gamma) * 255.0
            enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        elif mean_brightness < BRIGHTNESS_THRESHOLD_NORMAL:  # Somewhat dark
            gamma = GAMMA_CORRECTION_NORMAL
            enhanced = np.power(enhanced / 255.0, 1.0 / gamma) * 255.0
            enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced

    def _detect_faces_dnn(self, frame: np.ndarray, confidence_threshold: float = None) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using OpenCV DNN with enhanced preprocessing for low light.
        
        Args:
            frame: Input frame
            confidence_threshold: Minimum confidence for detection (uses config default if None)
            
        Returns:
            List of face bounding boxes as (x, y, width, height)
        """
        if confidence_threshold is None:
            confidence_threshold = DETECTION_CONFIDENCE_THRESHOLD
            
        height, width = frame.shape[:2]
        
        # Enhance frame for better detection in low light
        enhanced_frame = self._enhance_frame_for_detection(frame)
        
        # Create blob from enhanced frame with better preprocessing
        blob = cv2.dnn.blobFromImage(
            enhanced_frame, 
            1.0, 
            (300, 300), 
            [104, 117, 123],
            swapRB=False,
            crop=False
        )
        self.face_detector.setInput(blob)
        detections = self.face_detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * width)
                y1 = int(detections[0, 0, i, 4] * height)
                x2 = int(detections[0, 0, i, 5] * width)
                y2 = int(detections[0, 0, i, 6] * height)
                
                # Ensure coordinates are valid
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)
                
                # Only add faces with reasonable size
                w, h = x2 - x1, y2 - y1
                if w > MIN_FACE_SIZE and h > MIN_FACE_SIZE and w < MAX_FACE_SIZE and h < MAX_FACE_SIZE:
                    faces.append((x1, y1, w, h))
        
        return faces
    
    def _detect_faces_haar(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using Haar cascades with enhancement for low light conditions.
        
        Args:
            frame: Input frame
            
        Returns:
            List of face bounding boxes as (x, y, width, height)
        """
        # Enhance frame for better detection
        enhanced_frame = self._enhance_frame_for_detection(frame)
        gray = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2GRAY)
        
        # Use more sensitive parameters for dark conditions
        faces = self.face_detector.detectMultiScale(
            gray, 
            scaleFactor=HAAR_SCALE_FACTOR,     # Configurable scale factor
            minNeighbors=HAAR_MIN_NEIGHBORS,   # Configurable neighbors
            minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),     # Configurable minimum size
            maxSize=(MAX_FACE_SIZE, MAX_FACE_SIZE),     # Configurable maximum size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces.tolist() if len(faces) > 0 else []
    
    def _detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using the appropriate method.
        
        Args:
            frame: Input frame
            
        Returns:
            List of face bounding boxes as (x, y, width, height)
        """
        if isinstance(self.face_detector, cv2.dnn.Net):
            return self._detect_faces_dnn(frame)
        else:
            return self._detect_faces_haar(frame)
    
    def _create_tracker(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> cv2.Tracker:
        """
        Create and initialize a face tracker.
        
        Args:
            frame: Current frame
            bbox: Bounding box (x, y, width, height)
            
        Returns:
            Initialized tracker
        """
        try:
            # Try new API first (OpenCV 4.5.1+)
            if self.TRACKER_TYPE == 'CSRT':
                tracker = cv2.legacy.TrackerCSRT_create()
            else:  # KCF
                tracker = cv2.legacy.TrackerKCF_create()
        except AttributeError:
            try:
                # Try older API (OpenCV 4.0-4.5.0)
                if self.TRACKER_TYPE == 'CSRT':
                    tracker = cv2.TrackerCSRT_create()
                else:  # KCF
                    tracker = cv2.TrackerKCF_create()
            except AttributeError:
                # Fallback: use a simple tracker or disable tracking
                logger.warning(f"Tracker {self.TRACKER_TYPE} not available, disabling tracking")
                return None
        
        if tracker is not None:
            success = tracker.init(frame, bbox)
            if not success:
                logger.warning("Failed to initialize tracker")
                return None
        
        return tracker
    
    def _update_trackers(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Update existing face trackers and return updated bounding boxes.
        
        Args:
            frame: Current frame
            
        Returns:
            List of updated face bounding boxes
        """
        valid_trackers = []
        face_boxes = []
        
        for tracker in self.face_trackers:
            if tracker is None:
                continue
                
            try:
                success, bbox = tracker.update(frame)
                if success:
                    # Convert from float to int
                    x, y, w, h = [int(v) for v in bbox]
                    # Ensure positive dimensions
                    if w > 0 and h > 0:
                        face_boxes.append((x, y, w, h))
                        valid_trackers.append(tracker)
            except Exception as e:
                logger.debug(f"Tracker update failed: {e}")
                continue
        
        self.face_trackers = valid_trackers
        return face_boxes
    
    def _preprocess_face_for_classification(self, face_roi: np.ndarray) -> np.ndarray:
        """
        Preprocess face ROI for age/gender classification.
        
        Args:
            face_roi: Face region of interest
            
        Returns:
            Preprocessed face tensor in NCHW format
        """
        # Resize to model input size
        face_resized = cv2.resize(face_roi, (self.FACE_INPUT_SIZE, self.FACE_INPUT_SIZE))
        
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        face_normalized = face_rgb.astype(np.float32) / 255.0
        
        # Convert from HWC to CHW format (channels first)
        face_chw = np.transpose(face_normalized, (2, 0, 1))
        
        # Add batch dimension: (1, channels, height, width) - NCHW format
        face_tensor = np.expand_dims(face_chw, axis=0)
        
        return face_tensor
    
    def _predict_age_gender(self, face_roi: np.ndarray) -> Tuple[str, str, float]:
        """
        Predict age and gender from face ROI using ONNX model.
        
        Args:
            face_roi: Face region of interest
            
        Returns:
            Tuple of (predicted_age, predicted_gender, confidence)
        """
        if self.age_gender_session is None:
            return "Unknown", "Unknown", 0.0
        
        try:
            # Preprocess face
            face_tensor = self._preprocess_face_for_classification(face_roi)
            
            # Get input name
            input_name = self.age_gender_session.get_inputs()[0].name
            
            # Run inference
            start_time = time.time()
            outputs = self.age_gender_session.run(None, {input_name: face_tensor})
            inference_time = (time.time() - start_time) * 1000
            
            # Parse outputs (assuming two heads: age and gender)
            if len(outputs) >= 2:
                age_probs = outputs[0][0]  # First head: age
                gender_probs = outputs[1][0]  # Second head: gender
                
                # Get predictions
                age_idx = np.argmax(age_probs)
                gender_idx = np.argmax(gender_probs)
                
                predicted_age = self.AGE_BINS[age_idx] if age_idx < len(self.AGE_BINS) else "Unknown"
                predicted_gender = self.GENDER_LABELS[gender_idx] if gender_idx < len(self.GENDER_LABELS) else "Unknown"
                
                # Use gender confidence as overall confidence
                confidence = float(np.max(gender_probs))
                
                logger.debug(f"Age/Gender inference time: {inference_time:.1f}ms")
                return predicted_age, predicted_gender, confidence
            else:
                logger.warning("ONNX model output format not recognized")
                return "Unknown", "Unknown", 0.0
                
        except Exception as e:
            logger.error(f"Age/Gender prediction failed: {e}")
            return "Unknown", "Unknown", 0.0
    
    def _predict_emotion(self, face_roi: np.ndarray) -> Tuple[str, float]:
        """
        Predict emotion from face ROI using the loaded emotion model.
        
        Args:
            face_roi: Face region of interest
            
        Returns:
            Tuple of (predicted_emotion, confidence)
        """
        if self.emotion_session is None:
            return "Unknown", 0.0
        
        try:
            if self.emotion_session['type'] == 'tensorflow':
                # TensorFlow/Keras model preprocessing
                face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                face_resized = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_AREA)
                
                if np.sum([face_resized]) != 0:
                    # Normalize to [0, 1]
                    face_normalized = face_resized.astype('float') / 255.0
                    
                    # Add channel dimension for grayscale
                    face_expanded = np.expand_dims(face_normalized, axis=-1)
                    
                    # Add batch dimension
                    face_batch = np.expand_dims(face_expanded, axis=0)
                    
                    # Run prediction
                    start_time = time.time()
                    prediction = self.emotion_session['model'].predict(face_batch, verbose=0)[0]
                    inference_time = (time.time() - start_time) * 1000
                    
                    # Get prediction
                    emotion_idx = np.argmax(prediction)
                    confidence = float(np.max(prediction))
                    
                    predicted_emotion = self.EMOTION_LABELS[emotion_idx] if emotion_idx < len(self.EMOTION_LABELS) else "Unknown"
                    
                    logger.debug(f"Emotion inference time: {inference_time:.1f}ms")
                    return predicted_emotion, confidence
                else:
                    return "Unknown", 0.0
                    
            elif self.emotion_session['type'] == 'onnx':
                # ONNX model preprocessing (assuming RGB input like other models)
                face_resized = cv2.resize(face_roi, (48, 48))  # Typical emotion model input size
                face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                face_normalized = face_rgb.astype(np.float32) / 255.0
                
                # Convert to CHW format and add batch dimension
                face_chw = np.transpose(face_normalized, (2, 0, 1))
                face_tensor = np.expand_dims(face_chw, axis=0)
                
                # Get input name
                input_name = self.emotion_session['session'].get_inputs()[0].name
                
                # Run inference
                start_time = time.time()
                outputs = self.emotion_session['session'].run(None, {input_name: face_tensor})
                inference_time = (time.time() - start_time) * 1000
                
                # Parse output
                emotion_probs = outputs[0][0]
                emotion_idx = np.argmax(emotion_probs)
                confidence = float(np.max(emotion_probs))
                
                predicted_emotion = self.EMOTION_LABELS[emotion_idx] if emotion_idx < len(self.EMOTION_LABELS) else "Unknown"
                
                logger.debug(f"Emotion inference time: {inference_time:.1f}ms")
                return predicted_emotion, confidence
            else:
                return "Unknown", 0.0
                
        except Exception as e:
            logger.error(f"Emotion prediction failed: {e}")
            return "Unknown", 0.0
    
    def process_frame(self, frame: np.ndarray, enhance_for_display: bool = True, 
                     show_performance: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single frame for face detection and classification.
        
        Args:
            frame: Input frame
            enhance_for_display: Whether to enhance the display frame for better visibility
            show_performance: Whether to show performance information overlay
            
        Returns:
            Tuple of (processed_frame, frame_info)
        """
        start_time = time.time()
        frame_info = {
            'frame_count': self.frame_count,
            'faces_detected': 0,
            'detection_time': 0,
            'classification_time': 0,
            'total_time': 0,
            'fps': 0
        }
        
        # Downscale frame for detection
        detection_frame, scale_factor = self._downscale_frame(frame)
        
        # Decide whether to run full detection or use tracking
        run_detection = (
            (self.frame_count % self.DETECTION_INTERVAL == 0) or 
            len(self.face_trackers) == 0 or 
            not self.tracking_enabled
        )
        
        if run_detection:
            # Run full face detection
            detection_start = time.time()
            faces = self._detect_faces(detection_frame)
            detection_time = (time.time() - detection_start) * 1000
            
            # Scale face coordinates back to original frame size
            if scale_factor != 1.0:
                faces = [(int(x/scale_factor), int(y/scale_factor), 
                         int(w/scale_factor), int(h/scale_factor)) for x, y, w, h in faces]
            
            # Initialize new trackers (only if tracking is enabled)
            self.face_trackers = []
            if self.tracking_enabled:
                for face in faces:
                    tracker = self._create_tracker(frame, face)
                    if tracker is not None:
                        self.face_trackers.append(tracker)
            
            self.last_detection_time = detection_time
            frame_info['detection_time'] = detection_time
            
        else:
            # Update existing trackers
            faces = self._update_trackers(frame)
            frame_info['detection_time'] = self.last_detection_time
        
        # Process each detected face
        classification_start = time.time()
        
        # Enhance frame for display if requested
        if enhance_for_display:
            processed_frame = self._enhance_frame_for_detection(frame.copy())
        else:
            processed_frame = frame.copy()
        
        for i, (x, y, w, h) in enumerate(faces):
            # Ensure coordinates are within frame bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)
            
            if w > 0 and h > 0:
                # Extract face ROI from original frame (not enhanced) for classification
                face_roi = frame[y:y+h, x:x+w]
                
                # Predict age and gender
                age, gender, confidence = self._predict_age_gender(face_roi)
                
                # Predict emotion
                emotion, emotion_confidence = self._predict_emotion(face_roi)
                
                # Draw bounding box
                color = (0, 255, 0) if run_detection else (0, 255, 255)  # Green for detection, yellow for tracking
                cv2.rectangle(processed_frame, (x, y), (x+w, y+h), color, 2)
                
                # Position labels to avoid top area and ensure visibility
                frame_height = processed_frame.shape[0]
                
                # Try to place labels above the face, but if too close to top, place below
                if y > 120:  # If face is far enough from top (increased for emotion label)
                    label_y = y - 10
                    label_bg_top = label_y - 65  # Increased height for emotion label
                    label_bg_bottom = label_y + 5
                else:  # If face is too close to top, place labels below
                    label_y = y + h + 55  # Increased for emotion label
                    label_bg_top = label_y - 55  # Increased height for emotion label
                    label_bg_bottom = label_y + 10
                
                # Ensure labels don't go off bottom of frame
                if label_bg_bottom > frame_height - 60:  # Leave space for performance banner
                    label_y = y + h - 10
                    label_bg_top = label_y - 65  # Increased height for emotion label
                    label_bg_bottom = label_y + 5
                
                # Draw semi-transparent background for better text visibility
                label_width = max(250, len(f"Emotion: {emotion}") * 8)  # Increased width for emotion
                overlay = processed_frame.copy()
                cv2.rectangle(overlay, (x, label_bg_top), (x + label_width, label_bg_bottom), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, processed_frame, 0.3, 0, processed_frame)
                
                # Draw text with better spacing (now includes emotion)
                cv2.putText(processed_frame, f"Age: {age}", (x + 5, label_y - 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(processed_frame, f"Gender: {gender}", (x + 5, label_y - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(processed_frame, f"Emotion: {emotion}", (x + 5, label_y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2)  # Orange color for emotion
                
                if confidence > 0 or emotion_confidence > 0:
                    conf_text = f"AG:{confidence:.2f}" if confidence > 0 else ""
                    if emotion_confidence > 0:
                        if conf_text:
                            conf_text += f" E:{emotion_confidence:.2f}"
                        else:
                            conf_text = f"E:{emotion_confidence:.2f}"
                    cv2.putText(processed_frame, conf_text, (x + 5, label_y + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        classification_time = (time.time() - classification_start) * 1000
        total_time = (time.time() - start_time) * 1000
        
        # Update frame info
        frame_info['faces_detected'] = len(faces)
        frame_info['classification_time'] = classification_time
        frame_info['total_time'] = total_time
        frame_info['fps'] = 1000 / total_time if total_time > 0 else 0
        
        # Draw compact performance info at bottom of frame (if enabled)
        if show_performance:
            frame_height = processed_frame.shape[0]
            banner_height = 50
            banner_y = frame_height - banner_height
            
            # Create semi-transparent overlay for performance info
            overlay = processed_frame.copy()
            cv2.rectangle(overlay, (5, banner_y), (processed_frame.shape[1] - 5, frame_height - 5), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, processed_frame, 0.4, 0, processed_frame)
            
            # Compact info in single line
            compact_info = f"F:{self.frame_count} | Faces:{len(faces)} | FPS:{frame_info['fps']:.1f} | {'FULL' if run_detection else 'TRACK'} | {total_time:.0f}ms"
            if not self.tracking_enabled:
                compact_info = f"F:{self.frame_count} | Faces:{len(faces)} | FPS:{frame_info['fps']:.1f} | FULL (no track) | {total_time:.0f}ms"
            
            cv2.putText(processed_frame, compact_info, (10, banner_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        self.frame_count += 1
        return processed_frame, frame_info


class RealTimeProcessor:
    """
    Real-time video processing application using the CPUOptimizedDetector.
    """
    
    def __init__(self, video_source: int = 0, face_model_path: Optional[str] = None, 
                 age_gender_model_path: Optional[str] = None, emotion_model_path: Optional[str] = None, 
                 modify_camera_settings: bool = False):
        """
        Initialize the real-time processor.
        
        Args:
            video_source: Video source (0 for default camera)
            face_model_path: Path to face detection model
            age_gender_model_path: Path to age/gender ONNX model
            emotion_model_path: Path to emotion model
            modify_camera_settings: Whether to modify camera hardware settings (default: False)
        """
        self.detector = CPUOptimizedDetector(face_model_path, age_gender_model_path, emotion_model_path)
        self.cap = cv2.VideoCapture(video_source)
        self.modify_camera_settings = modify_camera_settings
        
        # Store original camera settings for restoration
        self.original_settings = {}
        if self.modify_camera_settings:
            # Store original settings before modifying
            self.original_settings = {
                'width': self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                'height': self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'auto_exposure': self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                'exposure': self.cap.get(cv2.CAP_PROP_EXPOSURE),
                'gain': self.cap.get(cv2.CAP_PROP_GAIN),
                'brightness': self.cap.get(cv2.CAP_PROP_BRIGHTNESS),
                'contrast': self.cap.get(cv2.CAP_PROP_CONTRAST)
            }
            
            # Set camera properties for better performance and low light handling
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Improve low light performance
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Reduce auto exposure
            self.cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)         # Increase exposure time
            self.cap.set(cv2.CAP_PROP_GAIN, CAMERA_GAIN)             # Increase gain for sensitivity
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, CAMERA_BRIGHTNESS)      # Increase brightness
            self.cap.set(cv2.CAP_PROP_CONTRAST, CAMERA_CONTRAST)        # Increase contrast
            
            logger.info("Camera settings modified for low light performance")
        else:
            logger.info("Camera settings left unchanged (modify_camera_settings=False)")
        
        # Performance tracking
        self.fps_history = []
        self.max_fps_history = 30
        
        # Display controls
        self.enhance_display = True
        self.show_performance_info = True  # Toggle for performance banner
        
        logger.info("Real-time processor initialized")
        logger.info(f"Camera resolution: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        logger.info("Controls: 'q' to quit, 'r' to reset trackers, 'e' to toggle enhancement, 'b' to adjust brightness, 'p' to toggle performance info")
    
    def run(self):
        """
        Run the real-time processing loop.
        """
        logger.info("Starting real-time processing. Press 'q' to quit.")
        logger.info("Controls: 'e' = toggle enhancement, 'r' = reset trackers, 'b' = brightness boost, 'p' = toggle performance info")
        
        brightness_boost = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Apply brightness boost if enabled
                if brightness_boost > 0:
                    frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=brightness_boost)
                
                # Process frame
                processed_frame, frame_info = self.detector.process_frame(
                    frame, self.enhance_display, self.show_performance_info)
                
                # Track FPS
                self.fps_history.append(frame_info['fps'])
                if len(self.fps_history) > self.max_fps_history:
                    self.fps_history.pop(0)
                
                # Add compact status indicators in corner
                status_y = processed_frame.shape[0] - 15
                status_text = f"Enh:{'ON' if self.enhance_display else 'OFF'}"
                if brightness_boost > 0:
                    status_text += f" Bright:+{brightness_boost}"
                
                # Small semi-transparent background for status
                text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                overlay = processed_frame.copy()
                cv2.rectangle(overlay, (processed_frame.shape[1] - text_size[0] - 10, status_y - 15), 
                            (processed_frame.shape[1] - 5, status_y + 5), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, processed_frame, 0.4, 0, processed_frame)
                
                cv2.putText(processed_frame, status_text, (processed_frame.shape[1] - text_size[0] - 5, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                
                # Log performance every 30 frames
                if frame_info['frame_count'] % 30 == 0:
                    avg_fps = np.mean(self.fps_history)
                    logger.info(f"Frame {frame_info['frame_count']}: "
                              f"Faces={frame_info['faces_detected']}, "
                              f"FPS={avg_fps:.1f}, "
                              f"Total={frame_info['total_time']:.1f}ms")
                
                # Display frame
                cv2.imshow("Enhanced Face Analysis - Age/Gender/Emotion Detection", processed_frame)
                
                # Check for quit and controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    # Reset trackers
                    self.detector.face_trackers = []
                    logger.info("Trackers reset")
                elif key == ord('e'):
                    # Toggle enhancement
                    self.enhance_display = not self.enhance_display
                    logger.info(f"Display enhancement: {'ON' if self.enhance_display else 'OFF'}")
                elif key == ord('b'):
                    # Cycle brightness boost
                    brightness_boost = (brightness_boost + 20) % 80
                    logger.info(f"Brightness boost: {brightness_boost}")
                elif key == ord('p'):
                    # Toggle performance info display
                    self.show_performance_info = not self.show_performance_info
                    logger.info(f"Performance info: {'ON' if self.show_performance_info else 'OFF'}")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources and restore original camera settings if they were modified."""
        # Restore original camera settings if they were modified
        if self.modify_camera_settings and self.original_settings:
            try:
                logger.info("Restoring original camera settings...")
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.original_settings['width'])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.original_settings['height'])
                self.cap.set(cv2.CAP_PROP_FPS, self.original_settings['fps'])
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self.original_settings['auto_exposure'])
                self.cap.set(cv2.CAP_PROP_EXPOSURE, self.original_settings['exposure'])
                self.cap.set(cv2.CAP_PROP_GAIN, self.original_settings['gain'])
                self.cap.set(cv2.CAP_PROP_BRIGHTNESS, self.original_settings['brightness'])
                self.cap.set(cv2.CAP_PROP_CONTRAST, self.original_settings['contrast'])
                logger.info("Original camera settings restored")
            except Exception as e:
                logger.warning(f"Failed to restore some camera settings: {e}")
        
        self.cap.release()
        cv2.destroyAllWindows()
        logger.info("Cleanup completed")


def main():
    """
    Main function to run the enhanced detector.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced CPU-Optimized Face Detection')
    parser.add_argument('--modify-camera', action='store_true', 
                       help='Allow the application to modify camera settings (default: False)')
    parser.add_argument('--camera-id', type=int, default=0,
                       help='Camera ID to use (default: 0)')
    
    args = parser.parse_args()
    
    # You can specify custom model paths here
    face_model_path = "Model"  # Directory containing OpenCV face detector files
    age_gender_model_path = None  # Will auto-detect ONNX model
    emotion_model_path = None  # Will auto-detect emotion model
    
    if not args.modify_camera:
        logger.info("Running in safe mode - camera settings will NOT be modified")
        logger.info("To enable camera optimization, use --modify-camera flag")
    else:
        logger.info("Camera settings will be optimized for low light detection")
        logger.info("Original settings will be restored on exit")
    
    try:
        processor = RealTimeProcessor(
            video_source=args.camera_id,
            face_model_path=face_model_path,
            age_gender_model_path=age_gender_model_path,
            emotion_model_path=emotion_model_path,
            modify_camera_settings=args.modify_camera
        )
        processor.run()
        
    except Exception as e:
        logger.error(f"Application error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
