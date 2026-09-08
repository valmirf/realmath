
import cv2
# import argparse
import torch
from time import process_time
from aiboxlab.stm.scripts.SAN.infer.Backbone import Backbone
  

def Make_inference(images,loadedModel: Backbone):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(deviceName)

    def convert(nodeid, gtd_list):
        # print(gtd_list)
        isparent = False
        child_list = []
        for i in range(len(gtd_list)):
            if gtd_list[i][2] == nodeid:
                isparent = True
                child_list.append([gtd_list[i][0],gtd_list[i][1],gtd_list[i][3]])
        if not isparent:
            try:
                return [gtd_list[nodeid][0]]
            except IndexError:
                return ['\\vazio']
        else:
            if gtd_list[nodeid][0] == '\\frac':
                return_string = [gtd_list[nodeid][0]]
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Above':
                        return_string += ['{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Below':
                        return_string += ['{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Right':
                        return_string += convert(child_list[i][1], gtd_list)
                for i in range(len(child_list)):
                    if child_list[i][2] not in ['Right','Above','Below']:
                        return_string += ['illegal']
                        
            #TESTE--------------------------
            elif gtd_list[nodeid][0] == '\\overset':
                
                return_string = [gtd_list[nodeid][0]]
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Sup':
                        return_string += ['{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Below':
                        return_string += ['{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Right':
                        return_string += convert(child_list[i][1], gtd_list)
                for i in range(len(child_list)):
                    if child_list[i][2] not in ['Right','Sup','Below']:
                        return_string += ['illegal']
            #-------------------------------
            else:
                return_string = [gtd_list[nodeid][0]]
                for i in range(len(child_list)):
                    if child_list[i][2] in ['l_sup']:
                        return_string += ['['] + convert(child_list[i][1], gtd_list) + [']']
                for i in range(len(child_list)):
                    if child_list[i][2] == 'Inside':
                        return_string += ['{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] in ['Sub','Below']:
                        return_string += ['_','{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] in ['Sup','Above']:
                        return_string += ['^','{'] + convert(child_list[i][1], gtd_list) + ['}']
                for i in range(len(child_list)):
                    if child_list[i][2] in ['Right']:
                        return_string += convert(child_list[i][1], gtd_list)
            return return_string


    with torch.no_grad():
        inferences_awnser={}
        latex_list_results = []

            
        for image in images:

            img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            if loadedModel.resize:
                img = cv2.resize(img, (loadedModel.resize), interpolation=cv2.INTER_AREA)

            image = torch.Tensor(img) / 255
            image = image.unsqueeze(0).unsqueeze(0)

            image_mask = torch.ones(image.shape)
            image, image_mask = image.to(device), image_mask.to(device)

            # #Concatenando as imagens em um tensor 4D (batch, channel, height, width)
            # image = torch.cat(imgs_list, dim=0)
            # image_mask = torch.ones(image.shape)
            # image, image_mask = image.to(device), image_mask.to(device)

            prediction = loadedModel(image, image_mask)


            latex_list = convert(1, prediction)
            latex_string = ' '.join(latex_list)


            latex_list_results.append(latex_string)





    print("predictions: ", latex_list_results)
    return latex_list_results














