import numpy as np
from aiboxlab.stm.loadModels import DetectorModel
from aiboxlab.stm.entities import Detector, StructuredImageViews, StructuredBoundingBoxes
from aiboxlab.stm.returnClass import ModelInfos
from aiboxlab.stm.utils import crop_image_by_bounding_boxes

class Yolov9(Detector):

    def __init__(self, model_infos: ModelInfos, confidence_thres: float = 0.5, iou_thres: float = 0.5, debug: bool = False) -> None:
        """
        Initializes an instance of the Yolov8 class.

        Args:
            model_path: Path to the ONNX model.
            confidence_thres: Confidence threshold for filtering detections.
            iou_thres: IoU (Intersection over Union) threshold for non-maximum suppression.
        """
        # super().__init__(model_path)
        self.model = DetectorModel(model_infos)
        self.confidence_thres = confidence_thres
        self.iou_thres = iou_thres
        self.debug = debug

    def __call__(self, input_images: StructuredImageViews) -> tuple[StructuredImageViews,StructuredBoundingBoxes]:
        """Make prediction, returning a list of bounding boxes, scores, and class IDs."""
        results = []
        for input_image in input_images:
            bounding_boxes = self.get_bounding_boxes_yolo(input_image)
            cropped_images = self.crop_image_by_bounding_boxes(input_image, bounding_boxes)
            results.append((cropped_images, bounding_boxes))
        
        if self.debug:
            import matplotlib.pyplot as plt
            import cv2
            for page_idx, (cropped_images, bouding_boxes_infos) in enumerate(results):
                fig, axes = plt.subplots(1, len(cropped_images), figsize=(15, 5))
                fig.suptitle(f'DETECTION DEBUG Page {page_idx + 1}')
                for idx, (ax, cropped_image, bouding_box_info) in enumerate(zip(axes, cropped_images, bouding_boxes_infos)):
                    (_, label, confidence) = bouding_box_info
                    ax.imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
                    ax.axis('off')
                    ax.set_title(f'label: {label}, confidence: {confidence:.2f}')
                plt.show()
                
        return results

    def get_bounding_boxes_yolo(self, img):
        print("IMG SHAPE: ", img.shape)
        detections = self.model.model(img)
        confs = detections[0].boxes.conf
        classes = detections[0].boxes.cls
        boxes = detections[0].boxes.xyxy
        bounding_boxes = []
        for elem in zip(boxes, classes, confs):
            top_left = (int(elem[0][0]), int(elem[0][1]))
            bottom_right = (int(elem[0][2]), int(elem[0][3]))
            label = int(elem[1])
            conf = float(elem[2])
            # Filter low-confidence detections:
            if conf > self.confidence_thres:
                bounding_boxes.append(([top_left, bottom_right], label, conf))
        return bounding_boxes

    def crop_image_by_bounding_boxes(self, img, bounding_boxes):
        cropped_images = []
        for bounding_box in bounding_boxes:
            if len(bounding_box) != 0:
                cropped_image = img[bounding_box[0][0][1]:bounding_box[0][1][1], bounding_box[0][0][0]:bounding_box[0][1][0]]
                cropped_images.append(cropped_image)
        return cropped_images