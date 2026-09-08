from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model info for the CAN model for any type of equation
__can_model_type = "CAN"
__can_model_ckpt = get_resource_path('resources/CAN/CAN_7130685ca1fc6f0e77c2380d1579969d_WordRate-0.8876_ExpRate-0.7959_140.pth')
__can_model_dictPath = get_resource_path('resources/CAN/word.txt')
__can_model_configPath = get_resource_path('resources/CAN/config.yaml')
_can_model_resize = [150,150]

CAN_MODEL_INFOS = ModelInfos(modelType=__can_model_type,
                                ckpt=__can_model_ckpt,
                                dictPath=__can_model_dictPath,
                                configPath=__can_model_configPath,
                                resize=_can_model_resize)
