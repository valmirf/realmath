from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model info for the COMER model for any type of equation
__comer_model_type = "COMER"
__comer_model_ckpt = get_resource_path('resources/COMER/epoch=154-step=99509-val_ExpRate=0.8347.ckpt')
__comer_model_dictPath = get_resource_path('resources/COMER/dictionary.txt')
_comer_model_resize = [150,150]

COMER_MODEL_INFOS = ModelInfos(modelType=__comer_model_type, 
                               ckpt=__comer_model_ckpt, 
                               dictPath=__comer_model_dictPath, 
                               resize=_comer_model_resize)
