import os
import cv2
import numpy as np
import torch
import random
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import matplotlib.pyplot as plt
from ensemble_boxes import *

from aiboxlab.stm.returnClass import Box, Boxes # pip install ensemble-boxes


def IoU(box1, box2):
    x1 = max(box1[0][0], box2[0][0])
    y1 = max(box1[0][1], box2[0][1])
    x2 = min(box1[1][0], box2[1][0])
    y2 = min(box1[1][1], box2[1][1])
    
    intersecao = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    
    area_box1 = (box1[1][0] - box1[0][0] + 1) * (box1[1][1] - box1[0][1] + 1)
    area_box2 = (box2[1][0] - box2[0][0] + 1) * (box2[1][1] - box2[0][1] + 1)
    
    uniao = area_box1 + area_box2 - intersecao
    
    iou = intersecao / uniao
    return iou

def detect_region(img, model, conf_thr=0.0):
    img = img.copy()
    detections = model.predict(img, verbose=False)
    img = np.ascontiguousarray(img)
    annotator = Annotator(img)
    bbs = []
    for r in detections:
        for box in r.boxes:
            b = box.xyxy[0]
            c = int(box.cls)

            if conf_thr > box.conf:
                continue
            
            tx1 = int(b[0])
            ty1 = int(b[1])
            tx2 = int(b[2])
            ty2 = int(b[3])

            bbs.append(((tx1, ty1), (tx2, ty2), float(box.conf)))
            annotator.box_label(b, f"{str(c)} {float(box.conf):.2}")

    return img, bbs

def draw_bbs(img, bbs, color):
    img = np.ascontiguousarray(img)
    annotator = Annotator(img)
    for num, bb in enumerate(bbs):
        b = torch.tensor([bb[0][0], bb[0][1], bb[1][0], bb[1][1]])
        #c = bb[2]
        #annotator.box_label(b, f"{str(c)}", color=(128, 0, 0))
        #cor = 128 if num % 2 == 0 else 10
        annotator.box_label(b, f"{float(bb[2]):.2}", color=color)
    return img

def get_ground_truth(path_file, height, width):
    reader = open(path_file, "r")
    lines = reader.readlines()
    reader.close()
    gt_regiao = []
    for line in lines:
        line.replace("\n", "")
        args = line.split(" ")
        label = int(args[0])
        norm_xc = float(args[1])
        norm_yc = float(args[2])
        norm_w = float(args[3])
        norm_h = float(args[4])
        un_h = int(norm_h * height)
        un_w = int(norm_w * width)
        un_x = int((norm_xc * width) - (un_w/2))
        un_y = int((norm_yc * height) - (un_h/2))
        ponto_min = (un_x, un_y)
        ponto_max = (un_x+un_w, un_y+un_h)
        gt_regiao.append((ponto_min, ponto_max, label))
    return gt_regiao


def pipeline_inference(img, modelc, modele):


    # # Load models:
    # modelc = YOLO("path/to/yolov9c.yaml")
    # modelc = YOLO("path/to/yolov9c/weights/best.pt")
    # modele = YOLO("path/to/yolov9e.yaml")
    # modele = YOLO("path/to/yolov9e/weights/best.pt")
    # path_imgs = "path/to/images/folder/"


    height, width = img.shape[:2]

    ground = 0
    all_bbs_c = [] # array of:  ((x1,y1), (x2,y2), conf)
    all_bbs_e = [] # array of:  ((x1,y1), (x2,y2), conf)

    # FULL PAGE INFERENCE:
    # This "for" was made to crop a full page into 4 parts to
    # perform detection on images similar to questions. In this case, the variables
    # "all_bbs_c" and "all_bbs_e" are the arrays of bounding boxes of each separate
    # yolov9 model.
    # for i in [(height)//4, (height*2)//4, (height*3)//4, height]:
    #     img_crop = img[ground:i,0:width]
        
    #     _, bbs_c = detect_region(img_crop, modelc, conf_thr=0.0)
    #     _, bbs_e = detect_region(img_crop, modele, conf_thr=0.0)

    #     new_bbs_c = []
    #     for bb in bbs_c:
    #         new = ((bb[0][0], bb[0][1] + ground), (bb[1][0], bb[1][1] + ground), bb[2])
    #         new_bbs_c.append(new)
    #     all_bbs_c += new_bbs_c

    #     new_bbs_e = []
    #     for bb in bbs_e:
    #         new = ((bb[0][0], bb[0][1] + ground), (bb[1][0], bb[1][1] + ground), bb[2])
    #         new_bbs_e.append(new)
    #     all_bbs_e += new_bbs_e
    #     ground = i - ((height//4)//4)

    # QUESTIONS INFERENCE:
    _, all_bbs_c = detect_region(img, modelc, conf_thr=0.0)
    _, all_bbs_e = detect_region(img, modele, conf_thr=0.0)




    # https://medium.com/inspiredbrilliance/object-detection-through-ensemble-of-models-fed015bc1ee0
    # ENSEMBLING (https://github.com/ZFTurbo/Weighted-Boxes-Fusion):
    scores_c = [bb[2] for bb in all_bbs_c]
    labels_c = [1 for bb in all_bbs_c]
    bboxes_c = [[bb[0][0]/width, bb[0][1]/height, bb[1][0]/width, bb[1][1]/height] for bb in all_bbs_c]
    
    scores_e = [bb[2] for bb in all_bbs_e]
    labels_e = [1 for bb in all_bbs_e]
    bboxes_e = [[bb[0][0]/width, bb[0][1]/height, bb[1][0]/width, bb[1][1]/height] for bb in all_bbs_e]
    
    weights = [1, 1]
    boxes_list = [bboxes_c, bboxes_e]
    scores_list = [scores_c, scores_e]
    labels_list = [labels_c, labels_e]

    iou_thr = 0.1
    skip_box_thr = 0.0001
    conf_thr = 0.45

    boxes_ensambled, scores, labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr
    )
    boxes_ensambled = [
        [bb[0]*width, bb[1]*height, bb[2]*width, bb[3]*height]
        for bb, sc in zip(boxes_ensambled, scores) if sc > conf_thr
    ]

    boxes_return = [Boxes(boxes= Box(xyxy= boxes_ensambled,conf= scores,cls= labels))]

    # # #Show:
    # img_ensambled = draw_bbs(img.copy(), boxes_ensambled, (0,0,128))

    # img_c = draw_bbs(img.copy(), all_bbs_c, (128,0,0))
    # img_e = draw_bbs(img.copy(), all_bbs_e, (0,0,0))
    # for i in [height//4, (height*2)//4, (height*3)//4, height]:
    #     cv2.line(img_c, (0, i), (width, i), (0,0,190), 3)
    #     cv2.line(img_e, (0, i), (width, i), (0,0,190), 3)
    #     cv2.line(img_ensambled, (0, i), (width, i), (0,0,190), 3)
    # img_c = cv2.resize(img_c, (600, 900))
    # img_e = cv2.resize(img_e, (600, 900))
    # img_ensambled = cv2.resize(img_ensambled, (600, 900))

    # hori = np.concatenate((img_c, img_e), axis=1)
    # hori = np.concatenate((hori, img_ensambled), axis=1)
    # hori = cv2.resize(hori, (1200, 800))
    # cv2.imshow("img", hori)
    # cv2.waitKey()

    return boxes_return