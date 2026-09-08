from PIL import Image
from torchvision.transforms import ToTensor
import torch
from .comer.datamodule import vocab
import cv2
from aiboxlab.stm.scripts.CoMER.comer.lit_comer import LitCoMER



def Make_inference(images,loadedModel: LitCoMER):

    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'

    latex_list_results = []
    
    for img in images:

        if (loadedModel.resize):
            img = cv2.resize(img, loadedModel.resize, interpolation=cv2.INTER_AREA)
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = Image.fromarray(img)
        img = ToTensor()(img)
        mask = torch.zeros_like(img, dtype=torch.bool)
        
        hyp = loadedModel.approximate_joint_search(img.unsqueeze(0).to(deviceName), mask.to(deviceName))[0]
        
        pred_latex = vocab.indices2label(hyp.seq)
        latex_list_results.append(pred_latex)
    

    return latex_list_results
