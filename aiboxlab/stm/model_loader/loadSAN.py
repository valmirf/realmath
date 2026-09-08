import torch
from aiboxlab.stm.scripts.SAN.utils import load_config
from aiboxlab.stm.scripts.SAN.pipeline_inference import Make_inference as SanInference
from aiboxlab.stm.scripts.SAN.dataset import Words
from aiboxlab.stm.scripts.SAN.infer.Backbone import Backbone

def LoadSanModel(ckpt, dictPath, configPath, resize = None):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not configPath:
        raise ValueError("Arquivo de configuração não fornecido")

    """加载config文件"""
    params = load_config(configPath)


    device = torch.device(deviceName)
    # device = 'cpu'
    params['device'] = device

    #words = Words(params['word_path'])
    words = Words(dictPath)
    params['word_num'] = len(words)
    params['struct_num'] = 7
    params['words'] = words
    params['word_path'] = dictPath

    params['checkpoint'] = ckpt
    params['resize'] = resize

    sanModel = Backbone(params)
    sanModel = sanModel.to(device)

    # load_checkpoint(sanModel, None, params['checkpoint'])
    state = torch.load(params['checkpoint'], map_location=device)

    sanModel.load_state_dict(state['model'])

    sanModel.eval()
    return sanModel

def getSanInference():
    return SanInference