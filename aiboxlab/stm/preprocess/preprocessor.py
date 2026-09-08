import numpy as np
import cv2

from aiboxlab.stm.entities import Preprocessor

class PreprocessorV1(Preprocessor):

    def __init__(self) -> None:
        """
        Initializes an instance of the Yolov8 class.

        Args:
            model_path: Path to the ONNX model.
            confidence_thres: Confidence threshold for filtering detections.
            iou_thres: IoU (Intersection over Union) threshold for non-maximum suppression.
        """

    def __call__(self, input_images: np.ndarray | list[list[list[np.ndarray]]]) -> list[list[list[np.ndarray]]]:
        """This function preprocess the image before passing to the pipeline. For example, if the image have a orientation metadata, it will rotate it and if the image have a alpha channel, it will be converted to RGB"""
        output = []
        for input_image in input_images:
            corrected_chanels_image = self.correct_chanels(input_image)
            rotated_image = self.rotate_image(corrected_chanels_image)
            output.append(rotated_image)
        return output
        
        
    @staticmethod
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

    @staticmethod
    def correct_chanels(image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError(
                "O preprocessador recebeu None. "
                "A imagem não foi localizada ou não pôde ser decodificada."
            )

        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Esperado numpy.ndarray, recebido {type(image).__name__}."
            )

        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim != 3:
            raise ValueError(
                f"Formato de imagem inválido: shape={image.shape}."
            )

        channels = image.shape[2]

        if channels == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if channels == 3:
            return image

        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        raise ValueError(
            f"Quantidade de canais não suportada: {channels}."
        )

