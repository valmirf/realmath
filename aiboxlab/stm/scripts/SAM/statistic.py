import os
import glob
import json
import numpy as np
import pickle as pkl
from tqdm import tqdm


statis = {}

# with open('../CAN/datasets/word_base_hibrida.txt') as f:
# with open('../CAN/datasets/word_hme7k.txt') as f:
# with open('word_hme7k_sam.txt') as f:
with open('datasets/word_base_hibrida_sam.txt') as f:
    chars = f.readlines()
chars = {chars[i].strip(): i for i in range(len(chars))}

subsamples = [200, 400, 600]

for hme7k in subsamples:
    for hme100k in subsamples:

        with open(f'../bases-de-dados/base_hibrida/optuna_alunos_2/train_val_test_split/train_{hme7k}hme7k_{hme100k}multi_labels.txt') as f:
        # with open('../bases-de-dados/base_hibrida/optuna_alunos/etapa3_horizontal_vertical/train_200HME7K_labels_review.txt') as f:
        # with open('../bases-de-dados/HME100K_sum_sub_7k/train_val_test_split/train_labels.txt') as f:
            lines = f.readlines()

        for line in tqdm(lines):

            if r'\sqrt [' in line:
                name, *symbols = line.split()
                tmp = []
                stack = []
                for i in range(len(symbols)):
                    if symbols[i] == r'\sqrt' and i + 1 < len(symbols) and symbols[i+1] == '[':
                        tmp.append(r'\sqrt')
                        stack.append(r'\sqrt')
                    elif symbols[i] == '[' and tmp[-1] == r'\sqrt':
                        continue
                    elif symbols[i] == ']' and len(tmp):
                        tmp.pop()
                    else:
                        stack.append(symbols[i])
                line = name + '\t' + ' '.join(stack)

            line = line.replace(' { ', ' ').replace(' } ', ' ').replace('^', '').replace('_', '')

            name, *symbols = line.split()
            symbols = list(set(symbols))

            for i in range(len(symbols)):
                item = symbols[i]
                if item =='\\':
                    print(line)
                if item not in statis:
                    statis[item] = {
                        'num': 1,
                        'chars': {}
                    }
                else:
                    statis[item]['num'] += 1

                for j in range(len(symbols)):
                    if symbols[j] == item:
                        continue
                    if symbols[j] not in statis[item]['chars']:
                        statis[item]['chars'][symbols[j]] = 1
                    else:
                        statis[item]['chars'][symbols[j]] += 1

        matrix = np.zeros((len(chars), len(chars)))

        for item in statis:
            for sym in statis[item]['chars']:
                matrix[chars[item]][chars[sym]] = statis[item]['chars'][sym]/statis[item]['num']

        for i in range(len(matrix)):
            for j in range(i):
                matrix[i][j] = matrix[j][i] = (matrix[i][j] + matrix[j][i]) / 2


        with open(f'datasets/symbol_statistic_{hme7k}hme7k_{hme100k}multi.json','w') as f:
        # with open('symbol_statistic_HME7K.json','w') as f:
            json.dump(statis, f, ensure_ascii=False)

        with open(f'datasets/symbol_statistic_{hme7k}hme7k_{hme100k}multi.pkl', 'wb') as f:
        # with open('symbol_statistic_HME7K.pkl', 'wb') as f:
            pkl.dump(matrix,f)
