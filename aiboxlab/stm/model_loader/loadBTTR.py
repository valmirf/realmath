import torch
from aiboxlab.stm.scripts.BTTR.bttr.lit_bttr import LitBTTR
from aiboxlab.stm.scripts.BTTR.pipeline_inference import Make_inference as BttrInference

def LoadBttrModel(ckpt, dictPath, resize):
    # Load the model
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    bttrModel = LitBTTR.load_from_checkpoint(ckpt,map_location=torch.device(deviceName)).to(deviceName)
    bttrModel.set_resize(resize)
    return bttrModel


def getBttrInference():
    return BttrInference