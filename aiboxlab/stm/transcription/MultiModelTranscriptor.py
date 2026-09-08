import numpy as np
from aiboxlab.stm.loadModels import Model
from aiboxlab.stm.entities import Transcriptor, StructuredBoundingBoxes, StructuredImageViews, StructuredPipelineOutput
from aiboxlab.stm.returnClass import ModelInfos
import matplotlib.pyplot as plt
import cv2

class MultiModelTranscriptor(Transcriptor):

    def __init__(self, model_infos_list: list[ModelInfos], debug: bool = False) -> None:
        """
        Initializes an instance of the MultiModelTranscriptor class.

        Args:
            model_infos_list: List of information about the models.
            debug: Whether to enable debug mode.
        """
        self.models = [Model(model_infos) for model_infos in model_infos_list]
        self.debug = debug

    def __call__(self, cropped_images_by_pages: tuple[StructuredImageViews,StructuredBoundingBoxes]) -> StructuredPipelineOutput:
        """Make a transcription of the input images by their respective models. Each class should have its own specialized model."""
        results = []
        for page_idx, (cropped_images, bouding_boxes_infos) in enumerate(cropped_images_by_pages):
            page_result = []
            page_predictions = []
            for (cropped_image, bouding_box_info) in zip(cropped_images, bouding_boxes_infos):
                (_, label, _) = bouding_box_info
                print("IMAGE SHAPE: ", cropped_image.shape)
                # Check to see if the label number (index of the possible models) is valid
                if label >= len(self.models):
                    raise ValueError(f"Label {label} is out of the range of the models list.")
                model = self.models[label] #select the model based on the label
                prediction = model([cropped_image])[0]
                #add the prediction to the bouding_box_info tuple
                bouding_box_info = (bouding_box_info[0], bouding_box_info[1], bouding_box_info[2], prediction)
                page_result.append(bouding_box_info)
                page_predictions.append(prediction)
            results.append(page_result)
            
            if self.debug:
                fig, axes = plt.subplots(1, len(cropped_images), figsize=(15, 5))
                fig.suptitle(f'Page {page_idx + 1}')
                if len(cropped_images) == 1:
                    axes = [axes]  # Make it iterable
                for idx, (ax, cropped_image, prediction) in enumerate(zip(axes, cropped_images, page_predictions)):
                    ax.imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
                    ax.axis('off')
                    ax.set_title(f'Prediction: {prediction}')
                plt.show()
        return results