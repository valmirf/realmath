from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model infos para o modelo BTTR para qualquer tipo de equação
__bttr_model_type = "BTTR"
__bttr_model_ckpt = get_resource_path('resources/BTTR/epoch=44-step=119609-val_ExpRate=0.7878.ckpt')
__bttr_model_dictPath = get_resource_path('resources/BTTR/dictionary.txt')
_bttr_model_resize = [150,150]

BTTR_MODEL_INFOS = ModelInfos(modelType=__bttr_model_type,
                                ckpt=__bttr_model_ckpt,
                                dictPath=__bttr_model_dictPath,
                                resize=_bttr_model_resize)
