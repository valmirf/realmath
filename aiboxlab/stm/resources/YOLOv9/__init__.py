from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model infos para o detector YOLOv9
__yolov9_model_type = "YOLOv9"
__yolov9_ckpt = get_resource_path('resources/YOLOv9//best.pt')
__yolov9_config_path = get_resource_path('resources/YOLOv9/yolov10l.yaml')
YOLOV9_DETECTION_MODEL_INFOS = ModelInfos(modelType=__yolov9_model_type, ckpt=__yolov9_ckpt, configPath=__yolov9_config_path)