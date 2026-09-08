import numpy as np
from aiboxlab.stm.loadModels import Model
from aiboxlab.stm.entities import Transcriptor, StructuredBoundingBoxes, StructuredImageViews
from aiboxlab.stm.returnClass import ModelInfos
import matplotlib.pyplot as plt
import cv2

class SingleTranscriptor(Transcriptor):

    def __init__(self, model_infos: ModelInfos, debug: bool = False) -> None:
        """
        Initializes an instance of the SAMTranscriptor class.

        Args:
            model_infos: Information about the model.
            debug: Whether to enable debug mode.
        """
        self.model = Model(model_infos)
        self.debug = debug

    def __call__(self, cropped_images_by_pages: tuple[StructuredImageViews,StructuredBoundingBoxes]) -> list[list[str]]:
        """Make a transcription of the input images."""
        results = []
        for page_idx, (cropped_images, _) in enumerate(cropped_images_by_pages):
            predictions = self.model(cropped_images)
            results.append(predictions)
            
            if self.debug:
                fig, axes = plt.subplots(1, len(cropped_images), figsize=(15, 5))
                fig.suptitle(f'Page {page_idx + 1}')
                if len(cropped_images) == 1:
                    axes = [axes]  # Make it iterable
                for idx, (ax, cropped_image, prediction) in enumerate(zip(axes, cropped_images, predictions)):
                    ax.imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
                    ax.axis('off')
                    ax.set_title(f'Prediction: {prediction}')
                plt.show()
        return results