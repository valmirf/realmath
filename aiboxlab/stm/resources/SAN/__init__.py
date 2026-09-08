from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model info for the SAN model for any type of equation
__san_model_type = "SAN"
__san_model_ckpt = get_resource_path('resources/SAN/SAN_0aa9be3c8bf321ceadc6b043b726583a_64_0.75.pth')
__san_model_dictPath = get_resource_path('resources/SAN/word.txt')
__san_model_configPath = get_resource_path('resources/SAN/config.yaml')
_san_model_resize = [150,150]

SAN_MODEL_INFOS = ModelInfos(modelType=__san_model_type,
                                ckpt=__san_model_ckpt,
                                dictPath=__san_model_dictPath,
                                configPath=__san_model_configPath,
                                resize=_san_model_resize)