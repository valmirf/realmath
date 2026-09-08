from aiboxlab.stm.utils import get_resource_path
from aiboxlab.stm.returnClass import ModelInfos

# Model info for the SAM model for horizontal equations
__sam_horizontal_model_type = "SAM"
__sam_horizontal_model_ckpt = get_resource_path('resources/SAM/models/horizontal/SAM_6975778a33344d945017b5b7ecbc56e8_WordRate-0.9408_ExpRate-0.8222_220.pth')
__sam_horizontal_model_dictPath = get_resource_path('resources/SAM/models/horizontal/word_base_hibrida_sam.txt')
__sam_horizontal_model_matrixPath = get_resource_path('resources/SAM/models/horizontal/symbol_statistic_final_sem_teste.pkl')
__sam_horizontal_model_configPath = get_resource_path('resources/SAM/models/horizontal/config.yaml')
_sam_horizontal_model_resize = [150,150]

SAM_HORIZONTAL_MODEL_INFOS = ModelInfos(modelType=__sam_horizontal_model_type, 
                                        ckpt=__sam_horizontal_model_ckpt, 
                                        dictPath=__sam_horizontal_model_dictPath, 
                                        matrixPath=__sam_horizontal_model_matrixPath, 
                                        configPath=__sam_horizontal_model_configPath,
                                        resize=_sam_horizontal_model_resize)

# Model info for the SAM model for vertical equations
__sam_vertical_model_type = "SAM"
__sam_vertical_model_ckpt = get_resource_path('resources/SAM/models/vertical/SAM_81b91e66890434ad6413e962458ed9ba_WordRate-0.9408_ExpRate-0.8444_170.pth')
__sam_vertical_model_dictPath = get_resource_path('resources/SAM/models/vertical/word_base_hibrida_sam.txt')
__sam_vertical_model_matrixPath = get_resource_path('resources/SAM/models/vertical/symbol_statistic_final_sem_teste.pkl')
__sam_vertical_model_configPath = get_resource_path('resources/SAM/models/vertical/config.yaml')
_sam_vertical_model_resize = [150,150]

SAM_VERTICAL_MODEL_INFOS = ModelInfos(modelType=__sam_vertical_model_type, 
                                      ckpt=__sam_vertical_model_ckpt, 
                                      dictPath=__sam_vertical_model_dictPath, 
                                      matrixPath=__sam_vertical_model_matrixPath, 
                                      configPath=__sam_vertical_model_configPath,
                                      resize=_sam_vertical_model_resize)

# Model info for the SAM model for isolated equations
__sam_isolated_model_type = "SAM"
__sam_isolated_model_ckpt = get_resource_path('resources/SAM/models/isolated/SAM_6975778a33344d945017b5b7ecbc56e8_WordRate-0.9408_ExpRate-0.8222_220.pth')
__sam_isolated_model_dictPath = get_resource_path('resources/SAM/models/isolated/word_base_hibrida_sam.txt')
__sam_isolated_model_matrixPath = get_resource_path('resources/SAM/models/isolated/symbol_statistic_final_sem_teste.pkl')
__sam_isolated_model_configPath = get_resource_path('resources/SAM/models/isolated/config.yaml')
_sam_isolated_model_resize = [150,150]

SAM_ISOLATED_MODEL_INFOS = ModelInfos(modelType=__sam_isolated_model_type, 
                                      ckpt=__sam_isolated_model_ckpt, 
                                      dictPath=__sam_isolated_model_dictPath, 
                                      matrixPath=__sam_isolated_model_matrixPath, 
                                      configPath=__sam_isolated_model_configPath,
                                      resize=_sam_isolated_model_resize)
