
import torch
# import pickle as pkl
import numpy as np
import cv2
from .dataset import Words
from aiboxlab.stm.scripts.CAN.models.infer_model import Inference

def Make_inference(images,loadedModel: Inference):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(deviceName)

    latex_list_results = []

    with torch.no_grad():

        for img in images:
            if loadedModel.resize:
                img = cv2.resize(img, (loadedModel.resize), interpolation=cv2.INTER_AREA)

            # Additional image processing to convert it to grayscale (shape = 1 channel) and pass to an array. Passing the original image to the model it would have a shape of [1,1,x,y,3] but the model expects a shape of [1,1,x,y], so there is a need to process the image before passing to the model.
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = np.array(img)
            img = img.squeeze()
            
            # Serializing the image to be able to pass to the model
            # img = pkl.dumps(img_np)
            # img = pkl.loads(img)

            img = torch.Tensor(img) / 255
            img = img.unsqueeze(0).unsqueeze(0)
            img = img.to(device)

            # The CAN model expects a tensor of labels, so it is necessary to convert any string to a tensor of labels
            input_labels = loadedModel.words.encode("")
            input_labels = torch.LongTensor(input_labels)
            input_labels = input_labels.unsqueeze(0).to(device)

            probs, _, mae, mse = loadedModel(img, input_labels, "CAN")

            prediction = loadedModel.words.decode(probs)
            prediction = prediction.replace(' eos', '')

            latex_list_results.append(prediction)
                
    return latex_list_results
