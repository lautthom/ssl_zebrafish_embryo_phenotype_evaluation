import torch
from torchvision.models import get_model
import argparse


def main():
    '''converts mmpretrain resnet50 model to torchvision backbone'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', '-m', type=str, required=True, help='path to model')
    args = parser.parse_args()

    mmpretrain_model = torch.load(args.model_path, weights_only=False)

    torchvision_model = get_model('resnet50', weights='IMAGENET1K_V1')
    torchvision_state_dict = torchvision_model.state_dict()

    for key_torchvision_backbone, key_mmpretrain_backbone in zip(torchvision_state_dict.keys(), mmpretrain_model['state_dict'].keys()):
        assert key_mmpretrain_backbone.split('.')[-1] == key_torchvision_backbone.split('.')[-1]
        torchvision_state_dict[key_torchvision_backbone] = mmpretrain_model['state_dict'][key_mmpretrain_backbone]

    torch.save(torchvision_state_dict, f'{args.model_path[:-4]}_torchvision.pth')


if __name__ == '__main__':
    main()