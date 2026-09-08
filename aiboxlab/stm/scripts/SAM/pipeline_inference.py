import cv2
import torch
import os
import numpy as np
from aiboxlab.stm.scripts.SAM.models.backbone import Model 
from collections import defaultdict

from aiboxlab.stm.scripts.SAM.counting_utils import gen_counting_label

def list_txt_files(directory):
    """
    List all .txt files in the specified directory

    :param directory: Path to the directory to search
    :return: List of .txt files in the directory
    """
    return [f for f in os.listdir(directory) if f.endswith('.txt')]

def assign_files_to_classes(directory):
    """
    Assigns each file name in the .txt files to a corresponding class

    :param directory: Path to the directory containing the .txt files
    :return: Dictionary with class names as keys and list of file names as values
    """
    class_files = {}
    for file in list_txt_files(directory):
        class_name = os.path.splitext(file)[0]  # Class name is the file name without extension
        with open(os.path.join(directory, file), 'r') as f:
            file_names = [line.split('\t')[0] for line in f.readlines()]
            class_files[class_name] = file_names
    return class_files

def check_file_class(file_name, class_files):
    """
    Check which class a certain file belongs to

    :param file_name: The file name to check
    :param class_files: Dictionary with class names as keys and list of file names as values
    :return: The class name or None if the file doesn't belong to any class
    """
    # Remove the extension from the file name
    file_name_no_ext = os.path.splitext(file_name)[0]

    for class_name, files in class_files.items():
        # Create a new list containing file names without their extensions
        files_no_ext = [os.path.splitext(f)[0] for f in files]

        if file_name_no_ext in files_no_ext:
            return class_name

    return None

def calculate_balanced_rate(img_classes, hit_list):
    # Step 1: Count the instances for each class
    class_counts = defaultdict(int)
    class_hits = defaultdict(int)

    for class_name, hit in zip(img_classes, hit_list):
        class_counts[class_name] += 1
        class_hits[class_name] += hit

    # Step 2: Calculate the hit rate for each class
    class_rates = {
        class_name: hits / class_counts[class_name]
        for class_name, hits in class_hits.items()
    }

    # Step 3: Average the rates
    balanced_rate = sum(class_rates.values()) / len(class_rates)

    return balanced_rate, class_rates  # Return both individual class rates and the overall balanced rate

def gen_matrix(input_matrix, labels):
        (B, L), device = labels.shape, labels.device
        matrix = []
        for i in range(B):
            _L = []
            label = labels[i]
            for x in range(L):
                _T = []
                for y in range(L):
                    if x == y:
                        _T.append(1.)
                    else:
                        if label[x] == label[y] or label[x] == 0 or label[y] == 0:
                            _T.append(0.)
                        else:
                            _T.append(input_matrix[label[x], label[y]])
                _L.append(_T)
            matrix.append(_L)
        matrix = torch.tensor(matrix).to(device)
        return matrix.detach()

def Make_inference(images, loadedModel: Model):
    deviceName = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(deviceName)

    words = loadedModel.words
    # optimizer = getattr(torch.optim, params['optimizer'])(model.parameters(), lr=float(params['lr']),
    #                                                   eps=float(params['eps']), weight_decay=float(params['weight_decay']))
    latex_list_results = []
    with torch.no_grad():

       for img in images:
            if loadedModel.resize:
                img = cv2.resize(img, (loadedModel.resize), interpolation=cv2.INTER_AREA)

            # Additional image processing to convert it to grayscale (shape = 1 channel) and pass to an array. Passing the original image to the model it would have a shape of [1,1,x,y,3] but the model expects a shape of [1,1,x,y], so there is a need to process the image before passing to the model.
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # img = np.array(img)
            # img = img.squeeze()


            img = torch.Tensor(img) / 255
            img = img.unsqueeze(0).unsqueeze(0)
            img_mask = torch.ones(img.shape)
            img, img_mask = img.to(device=device), img_mask.to(device=device)
            
            labels = "0123456789012345678901234567890123456789"
            input_labels = labels
            labels = ' '.join(labels)
            
            input_labels = words.encode(input_labels)
            input_labels = torch.LongTensor(input_labels)
            input_labels = input_labels.unsqueeze(0)
            labels_mask = torch.ones(input_labels.shape)
            input_labels, labels_mask = input_labels.to(device=device), labels_mask.to(device=device)


            matrix = gen_matrix(loadedModel.matrix, input_labels)
            matrix = matrix.to(device=device)
            counting_labels = gen_counting_label(input_labels, loadedModel.channels, True)
            counting_labels = counting_labels.to(device=device)

            probs, _ = loadedModel(img, img_mask, input_labels, labels_mask, matrix=matrix, counting_labels=counting_labels, is_train=False)

            prediction = probs.argmax(-1)[0]
            prediction = words.decode(prediction)
            prediction = prediction.replace(' eos', '')

            latex_list_results.append(prediction)
    return latex_list_results

def find_checkpoint_file(dir_path):
    """
    Search for the first file ending with .pth or .ckpt in the given directory and its subdirectories.

    Parameters:
        dir_path (str): The path of the directory to search in.

    Returns:
        str or None: The path to the found file or None if no file is found.
    """
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            if file.endswith(".pth") or file.endswith(".ckpt"):
                return os.path.join(root, file)
    return None

def find_config_file(dir_path):
    """
    Search for the first file ending with .yaml in the given directory and its subdirectories.

    Parameters:
        dir_path (str): The path of the directory to search in.

    Returns:
        str or None: The path to the found file or None if no file is found.
    """
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            if file.endswith(".yaml"):
                return os.path.join(root, file)
    return None
