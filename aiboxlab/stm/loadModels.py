import os

import numpy as np

from aiboxlab.stm.returnClass import ModelInfos, YoloModelInfos
print(os.path.abspath(__file__))

class Model:
    #essa classe vai conter o modelo carregado (BTTR, COMER, SAN, CAN, SAM) e o método de inferência. A inicialização deve receber primeiramente qual é o modelo a ser carregado e depois os parâmetros necessários para carregá-lo
    def __init__(self, modelInfos: ModelInfos):
        self.modelType = modelInfos.modelType
        self.ckpt = modelInfos.ckpt
        self.configPath = modelInfos.configPath
        self.dictPath = modelInfos.dictPath
        self.matrixPath = modelInfos.matrixPath
        self.resize = modelInfos.resize

        if modelInfos.modelType == "BTTR":
            print("Carregando modelo BTTR")
            from aiboxlab.stm.model_loader.loadBTTR import LoadBttrModel, getBttrInference
            self.model = LoadBttrModel(ckpt=self.ckpt, dictPath=self.dictPath, resize= self.resize)
            self.inference = getBttrInference()
        elif modelInfos.modelType == "SAN":
            print("Carregando modelo SAN")
            from aiboxlab.stm.model_loader.loadSAN import LoadSanModel, getSanInference
            self.model = LoadSanModel(ckpt=self.ckpt,dictPath=self.dictPath,configPath= self.configPath, resize= self.resize)
            self.inference = getSanInference()
        elif modelInfos.modelType == "COMER":
            print("Carregando modelo CoMER")
            from aiboxlab.stm.model_loader.loadCOMER import LoadComerModel, getComerInference
            self.model = LoadComerModel(ckpt=self.ckpt, dictPath=self.dictPath, resize= self.resize)
            self.inference = getComerInference()
        elif modelInfos.modelType == "CAN":
            print("Carregando modelo CAN")
            from aiboxlab.stm.model_loader.loadCAN import LoadCanModel, getCanInference
            self.model = LoadCanModel(ckpt=self.ckpt,dictPath=self.dictPath,configPath= self.configPath, resize= self.resize)
            self.inference = getCanInference()
        elif modelInfos.modelType == "SAM":
            print("Carregando modelo SAM")
            from aiboxlab.stm.model_loader.loadSAM import LoadSamModel, getSamInference
            self.model = LoadSamModel(ckpt=self.ckpt,dictPath=self.dictPath,configPath= self.configPath, matrixPath= self.matrixPath, resize= self.resize)
            self.inference = getSamInference()
        else:
            raise ValueError("Modelo não reconhecido, os modelos disponíveis são: BTTR, SAN, SAM, COMER, CAN")
        
    def __call__(self, images: np.ndarray):
        return self.inference(images, loadedModel = self.model)
        

# Interface that loads 3 models, one specialized in each type of equation (isolated, vertical, horizontal)
class SpecializedModel:
    def __init__(self, isolado: ModelInfos, vertical: ModelInfos, horizontal: ModelInfos):
        if (isolado == None):
            raise ValueError("É necessário um modelo isolado")
        self.isolado = Model(isolado)

        if (vertical == None):
            self.vertical = self.isolado
        else:
            self.vertical = Model(vertical)

        if (horizontal == None):
            self.horizontal = self.isolado
        else:
            self.horizontal = Model(horizontal)
            
        self.models = {
            "isolado": self.isolado,
            "vertical": self.vertical,
            "horizontal": self.horizontal
        }
        self.dict = {
            "isolado": isolado.dictPath,
            "vertical": vertical.dictPath,
            "horizontal": horizontal.dictPath
        }
        self.resize = {
            "isolado": isolado.resize,
            "vertical": vertical.resize,
            "horizontal": horizontal.resize
        }

    # NOTE: This is the function that performs inference. Note that there is a ' '.join, this is done
    # because the return of each prediction is a list of results, but since in this case we are
    # passing only one image at a time, the list will have only one element, so a join is done to transform the list into a string
    def inference(self, images, labels):
        predictions = []
        for i in range(len(images)):
            if labels[i] == "isolado":
                predictions.append(" ".join(self.isolado.inference(images= [images[i]],
                                                                   loadedModel= self.isolado.model)))
            elif labels[i] == "vertical":
                predictions.append(" ".join(self.vertical.inference(images= [images[i]],
                                                                    loadedModel= self.vertical.model)))
            elif labels[i] == "horizontal":
                predictions.append(" ".join(self.horizontal.inference(images= [images[i]],
                                                                      loadedModel= self.horizontal.model)))
            else:
                raise ValueError("Classe não reconhecida, as classes disponíveis são: isolado, vertical, horizontal")
        return predictions
    
    def __call__(self, images: np.ndarray, labels: list):
        return self.inference(images, labels)


#Classe para o modelo de detecção (atualmente YOLOv8 e YOLOv9)
class DetectorModel:
    def __init__(self, detector: YoloModelInfos):
        if detector == None:
            raise ValueError("É necessário um modelo de detecção")
        
        if detector.modelType == "YOLOv8":
            from aiboxlab.stm.model_loader.loadYOLOv8 import loadYOLOv8
            self.model = loadYOLOv8(weights= detector.ckpt)
        elif detector.modelType == "YOLOv9":
            from aiboxlab.stm.model_loader.loadYOLOv9 import loadYOLOv9
            self.model = loadYOLOv9(weights= detector.ckpt, config = detector.configPath)
        elif detector.modelType == "YOLOesb":
            from aiboxlab.stm.model_loader.loadYOLOesb import loadYOLOesb
            self.model = loadYOLOesb(weights1= detector.ckpt, config1= detector.configPath, weights2= detector.ckpt2, config2= detector.configPath2)
        else:
            raise ValueError("Modelo não reconhecido, os modelos disponíveis são: YOLOv8, YOLOv9")

