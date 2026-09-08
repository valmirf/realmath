import torch
import pickle as pkl
from aiboxlab.stm.scripts.SAM.utils import load_config, load_checkpoint
from aiboxlab.stm.scripts.SAM.dataset import Words
from aiboxlab.stm.scripts.SAM.models.backbone import Model 
from aiboxlab.stm.scripts.SAM.pipeline_inference import Make_inference as SamInference

def LoadSamModel(ckpt, dictPath, configPath, matrixPath, resize = None):

    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    params = load_config(configPath)

    params['device'] = deviceName
    device = torch.device(deviceName)

    params['matrix_path'] = matrixPath
    words = Words(dictPath)
    params['word_path'] = dictPath
    params['counting_decoder']['out_channel'] = params['word_num'] = len(words)
    params['words'] = words
    params['resize'] = resize

    if 'use_label_mask' not in params:
        params['use_label_mask'] = False
    
    samModel = Model(params)
    samModel = samModel.to(device)
    
    load_checkpoint(samModel, None, ckpt)
    samModel.eval()

    return samModel

def getSamInference():
    return SamInference

