from PIL import Image
from torchvision.transforms import ToTensor
import torch
import cv2
import numpy as np
from .bttr.datamodule import vocab



def Make_inference(images,loadedModel):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    # img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_UNCHANGED)
    inference_results = []
    for image in images:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if (loadedModel.resize):
            img = cv2.resize(img, loadedModel.resize, interpolation=cv2.INTER_AREA)
            
        img = Image.fromarray(img)

        img = ToTensor()(img)
        # beam_size is a parameter we vary with optuna: can be 10 (default) or 5
        beam_size = 10

        # max_len and alpha we don't change: we use these fixed values
        max_len = 200
        alpha = 1.0

        mask = torch.zeros_like(img, dtype=torch.bool) # note here that I changed to bool (compared with CoMER and with the collate_fn function in datamodule.py)
        
        hyps = loadedModel.bttr.beam_search(img.unsqueeze(0).to(deviceName), mask.to(deviceName), beam_size, max_len)
        best_hyp = max(hyps, key=lambda h: h.score / (len(h) ** alpha))
        hyp = vocab.indices2label(best_hyp.seq)
        inference_results.append(hyp)

        
    return inference_results

