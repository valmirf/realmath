import cv2
import numpy as np

def rotate_image(image: np.ndarray) -> np.ndarray:
        if hasattr(image, '_getexif'):
            exif = image._getexif()
            if exif is not None:
                orientation = exif.get(274, 1)
                if orientation == 3:
                    image = np.rot90(image, 2)
                elif orientation == 6:
                    image = np.rot90(image, 3)
                elif orientation == 8:
                    image = np.rot90(image, 1)
        return image

def correct_chanels(image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return image