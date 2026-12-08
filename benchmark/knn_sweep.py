from third_party import eval_knn_module
import numpy as np
import torch
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', '-p', type=str, required=True, help='Path to directory with backbones of the different epochs')
    parser.add_argument('--train_data_path', '-tr', type=str, required=True, help='Path to train data set')
    parser.add_argument('--test_data_path', '-te', type=str, required=True, help='Path to test data set')
    args = parser.parse_args()

    results = []
    epochs = range(1, 201)

    for epoch in epochs:
        eval_knn_module.run_knn(['--pretrained_weights', f'{args.path}/epoch_{epoch}_backbone_torchvision.pth', '--train_data_path', f'{args.train_data_path}', 
                        '--test_data_path', f'{args.test_data_path}', '--epoch', f'{epoch}'])
        torch.cuda.empty_cache()
        
        with open(f'intermediate_results/result_epoch_{epoch}.json') as f:
            result = json.load(f)['200']
        results.append(result)

    best_epoch = np.argmax(results) + 1
    print(f'Best epoch: {best_epoch}')


if __name__ == '__main__':
    main()