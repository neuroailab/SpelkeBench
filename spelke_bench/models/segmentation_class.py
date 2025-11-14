from abc import ABC, abstractmethod


class SegmentationModel(ABC):
    """
    Abstract base class for SpelkeBench segmentation models.
    
    All models evaluated on SpelkeBench must inherit from this class
    and implement the required run_inference method.
    """
    
    def __init__(self):
        """Initialize the model with any required parameters."""
        pass
    
    @abstractmethod
    def run_inference(self, input_image, poke_point):
        """
        Perform segmentation based on a virtual poke point.
        
        Args:
            input_image (np.ndarray): RGB image of shape [H, W, 3] with values in [0, 255] range
            poke_point (tuple): (x, y) coordinates of the poke point where:
        
        Returns:
            np.ndarray: Binary segmentation mask of shape [H, W]
        """
        pass
    
    def get_all_segments(self, input_image, poke_point_list):
        """
        Get segmentation masks for multiple poke points.
        
        Args:
            input_image (np.ndarray): RGB image of shape [H, W, 3] in [0, 255] range
            poke_point_list (list): List of (x, y) tuples, each representing a poke point
        
        Returns:
            list: List of segmentation masks, one for each poke point
        """
        all_segments = []
        for poke_point in poke_point_list:
            segment = self.run_inference(input_image, poke_point)
            all_segments.append(segment)
        return all_segments