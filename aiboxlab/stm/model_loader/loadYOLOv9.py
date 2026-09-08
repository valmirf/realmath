from ultralytics import YOLO

def loadYOLOv9(weights, config):
    model = YOLO(config)
    model = YOLO(weights)
    return model