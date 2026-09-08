from pathlib import Path
#from aiboxlab.stm.returnClass import ModelInfos
from aiboxlab.stm.resources.SAN import SAN_MODEL_INFOS
from aiboxlab.stm.resources.SAM import SAM_HORIZONTAL_MODEL_INFOS, SAM_VERTICAL_MODEL_INFOS, SAM_ISOLATED_MODEL_INFOS
from aiboxlab.stm.resources.COMER import COMER_MODEL_INFOS
from aiboxlab.stm.resources.CAN import CAN_MODEL_INFOS
from aiboxlab.stm.resources.BTTR import BTTR_MODEL_INFOS

def get_resource_path(resource_name: str) -> str:
    return str(Path(__file__).parent / resource_name)



