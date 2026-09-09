
from aiboxlab.stm import Pipeline, PreprocessorV1, Yolov9, SingleTranscriptor, MultiModelTranscriptor
from aiboxlab.stm.resources.YOLOv9 import YOLOV9_DETECTION_MODEL_INFOS
from aiboxlab.stm.resources.SAM import SAM_HORIZONTAL_MODEL_INFOS, SAM_VERTICAL_MODEL_INFOS, SAM_ISOLATED_MODEL_INFOS
from aiboxlab.stm.resources.SAN import SAN_MODEL_INFOS
from aiboxlab.stm.resources.CAN import CAN_MODEL_INFOS
from aiboxlab.stm.resources.COMER import COMER_MODEL_INFOS
from aiboxlab.stm.resources.BTTR import BTTR_MODEL_INFOS
import cv2

reader = Pipeline(
    PreprocessorV1(), # corrects image orientation if necessary

    Yolov9(YOLOV9_DETECTION_MODEL_INFOS, debug = False), # detects bounding boxes
    
    # SAM, SAM, SAM
    MultiModelTranscriptor([SAM_HORIZONTAL_MODEL_INFOS, SAM_VERTICAL_MODEL_INFOS, SAM_ISOLATED_MODEL_INFOS], debug = True), # transcribes text using three models specialized in horizontal, vertical and isolated equations
    
    #SAM, SAN, CAN
    # MultiModelTranscriptor([SAM_HORIZONTAL_MODEL_INFOS, SAN_MODEL_INFOS, CAN_MODEL_INFOS], debug = True), # transcribes text using three models specialized in horizontal, isolated and vertical equations
    
    #SAM
    # SingleTranscriptor(SAM_HORIZONTAL_MODEL_INFOS, debug = True), # transcribes text using a single model specialized in horizontal equations
    
    #SAN
    # SingleTranscriptor(SAN_MODEL_INFOS, debug = True) # transcribes text using a single model specialized in isolated equations

    #CAN
    # SingleTranscriptor(CAN_MODEL_INFOS, debug = True) # transcribes text using a single model specialized in isolated equations

    #COMER
    # SingleTranscriptor(COMER_MODEL_INFOS, debug = True) # transcribes text using a single model specialized in isolated equations
    
    #BTTR
    # SingleTranscriptor(BTTR_MODEL_INFOS, debug = True) # transcribes text using a single model specialized in isolated equations
)

images_paths = ['./image.png', './image2.png']
images = [cv2.imread(images_path) for images_path in images_paths]
results = reader(images)
print(results)
