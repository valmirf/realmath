import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

def get_bounding_boxes_yolov8(img_path, model):
    detections = model(img_path)
    confs = detections[0].boxes.conf
    classes = detections[0].boxes.cls
    boxes = detections[0].boxes.xyxy
    conf_thr = 0.0
    bounding_boxes = []
    for elem in zip(boxes, classes, confs):
        top_left = (int(elem[0][0]), int(elem[0][1]))
        bottom_right = (int(elem[0][2]), int(elem[0][3]))
        label = str(int(elem[1]))
        conf = float(elem[2])
        # Convert int value labels to their corresponding classes:
        if label == "0":
            label = "horizontal"
        elif label == "1":
            label = "vertical"
        elif label == "2":
            label = "isolado"
        elif label == "3":
            label = "apagado"
        elif label == "4":
            label = "texto"
        # Filter low-confidence detections:
        if conf > conf_thr:
            bounding_boxes.append(([top_left, bottom_right], label, conf))
    return bounding_boxes

def plot_bounding_boxes(img: np.ndarray, bounding_boxes, predictions):
    # Load the image
    fig, ax = plt.subplots(1)
    ax.imshow(img)

    # Plot each bounding box
    for (box, label, conf), prediction in zip(bounding_boxes, predictions):
        (top_left, bottom_right) = box
        width = bottom_right[0] - top_left[0]
        height = bottom_right[1] - top_left[1]
        rect = patches.Rectangle(top_left, width, height, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        plt.text(top_left[0], top_left[1] - 100, f'{label}: {conf:.2f}', color='red', fontsize=12, weight='bold')
        plt.text(top_left[0], bottom_right[1] + 200, f'Prediction: {prediction}', color='blue', fontsize=12, weight='bold')

    plt.show()

def crop_image_by_bounding_boxes(img, bounding_boxes):
    cropped_images = []
    for bounding_box in bounding_boxes:
        if len(bounding_box) != 0:
            cropped_image = img[bounding_box[0][0][1]:bounding_box[0][1][1], bounding_box[0][0][0]:bounding_box[0][1][0]]
            cropped_images.append(cropped_image)
    return cropped_images

def fill_image_with_white(img, new_img_dimensions):
    # If the image is smaller than the new dimensions, fill with white, otherwise resize
    if img.shape[0] < new_img_dimensions[0] and img.shape[1] < new_img_dimensions[1]:
        # Create a white image with the new dimensions
        white_img = np.zeros((new_img_dimensions[0], new_img_dimensions[1], 3), np.uint8)
        white_img.fill(255)
        # Paste the original image in the top-left corner of the white image
        white_img[0:img.shape[0], 0:img.shape[1]] = img
        return white_img
    else:
        return cv2.resize(img, new_img_dimensions, interpolation=cv2.INTER_AREA)


def is_image_wide(img, aspect_threshold):
    # Check if the image is wide (aspect ratio >= aspect_threshold)
    aspect_ratio = img.shape[1]/img.shape[0]
    if aspect_ratio >= aspect_threshold:
        return True
    else:
        return False

def extract_date_from_path(path):
    "given a path with a date on the index 1 of the path, return the date"
    parts = path.split('/')
    date = parts[1]  # Index 1 corresponds to the second level in the path
    return date

def get_resource_path(resource_name: str) -> str:
    return str(Path(__file__).parent / resource_name)