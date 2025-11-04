import numpy as np
import io
import os
from typing import List, Union
import tensorflow as tf
from .config import MODEL, IDX2LABEL
from .schemas import PredictionResponse, PredictionsResponse

class ImageClassifier:
    """Class for image classification operations""" 
    def __init__(self, model=MODEL, idx2label=IDX2LABEL, target_size=(100, 100)):
        self.model = model
        self.idx2label = idx2label
        self.target_size = target_size
    
    def _preprocess_image(self, image_data: Union[str, bytes]) -> np.ndarray:
        """Process image for model inference"""
        try:
            if isinstance(image_data, str):
                # Load image from file path
                image = tf.keras.preprocessing.image.load_img(
                    image_data, 
                    target_size=self.target_size
                )
            else:
                # Load image from bytes
                image = tf.keras.preprocessing.image.load_img(
                    io.BytesIO(image_data),
                    target_size=self.target_size
                )
                
            # Convert to array and preprocess
            image_array = tf.keras.preprocessing.image.img_to_array(image)
            image_array = np.expand_dims(image_array, axis=0)
            image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
            return image_array
            
        except Exception as e:
            raise ValueError(f"Error preprocessing image: {str(e)}")
    
    def predict_batch(self, images_data: List[Union[str, bytes]]) -> PredictionsResponse:
        """Predict classes for multiple images in a batch"""
        if not images_data:
            raise ValueError("No images provided for prediction")
        
        # Get basenames for tracking
        basenames = []
        
        for i, img_data in enumerate(images_data):
            # Handle file path
            if isinstance(img_data, str) and os.path.exists(img_data):
                basenames.append(os.path.basename(img_data))
            # Handle raw bytes
            else:
                basenames.append(f"image_{i}")
                
        # Process all images
        preprocessed_images = []
        for img_data in images_data:
            preprocessed_images.append(self._preprocess_image(img_data))
        
        # Stack all images into a batch
        batch_images = np.vstack(preprocessed_images)
        
        # Get predictions
        predictions = self.model.predict(batch_images, verbose=0)
        
        # Get the predicted classes and scores
        predicted_class_indices = np.argmax(predictions, axis=-1)
        confidence_scores = [float(predictions[i][idx] * 100) for i, idx in enumerate(predicted_class_indices)]
        
        # Get class names
        predicted_class_names = [self.idx2label[idx] for idx in predicted_class_indices]
        
        # Create response objects with basenames
        prediction_responses = [
            PredictionResponse(
                base_name=basename,
                class_index=int(idx),
                class_name=name,
                confidence=round(score, 2),
            )
            for basename, idx, name, score in zip(basenames, predicted_class_indices, predicted_class_names, confidence_scores)
        ]
        
        return PredictionsResponse(predictions=prediction_responses)