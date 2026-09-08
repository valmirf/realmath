import torch
from aiboxlab.stm.scripts.CAN.utils import load_config, load_checkpoint
from aiboxlab.stm.scripts.CAN.dataset import Words
from aiboxlab.stm.scripts.CAN.models.infer_model import Inference
from aiboxlab.stm.scripts.CAN.pipeline_inference import Make_inference as CanInference

def LoadCanModel(ckpt, dictPath, configPath, resize):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'

    params = load_config(configPath)
    params['device'] = deviceName
    device = torch.device(deviceName)
    #read words lines
    with open(dictPath, 'r') as f:
        words_lines = f.readlines()
    words = Words(dictPath)
    params['word_num'] = len(words)
    params['words'] = words
    params['resize'] = resize

    if 'use_label_mask' not in params:
        params['use_label_mask'] = False
    canModel = Inference(params, draw_map=False, words_lines=words_lines)
    canModel = canModel.to(device)

    params['checkpoint'] = ckpt
    load_checkpoint(canModel, None, params['checkpoint'])
    canModel.eval()

    return canModel

def getCanInference():
    return CanInference