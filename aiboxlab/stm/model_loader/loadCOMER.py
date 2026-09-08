import torch
from aiboxlab.stm.scripts.CoMER.comer.lit_comer import LitCoMER
from aiboxlab.stm.scripts.CoMER.comer.datamodule import vocab
from aiboxlab.stm.scripts.CoMER.pipeline_inference import Make_inference as ComerInference

def LoadComerModel(ckpt, dictPath, resize):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    vocab.set_new_dictionary(dictPath)
    comerModel = LitCoMER.load_from_checkpoint(ckpt,map_location=torch.device(deviceName)).to(deviceName)
    comerModel.set_resize(resize)
    comerModel.eval()
    return comerModel

def getComerInference():
    return ComerInference