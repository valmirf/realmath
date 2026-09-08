from ultralytics import YOLO

from aiboxlab.stm.scripts.YOLOesb.pipeline_inference import pipeline_inference
class YoloEnsemble:
    def __init__(self, weights1, config1, weights2, config2):
        self.model1 = YOLO(config1)
        if (weights1):
            self.model1 = YOLO(weights1)
        self.model2 = YOLO(config2)
        if (weights2):
            self.model2 = YOLO(weights2)

    def __call__(self, img):
        return pipeline_inference(img, self.model1, self.model2)
        

def loadYOLOesb(weights1, config1, weights2, config2):
    yolo = YoloEnsemble(weights1, config1, weights2, config2)
    return yolo