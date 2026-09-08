from ultralytics import YOLO

def loadYOLOv8(weights):
    model = YOLO(weights)
    return model