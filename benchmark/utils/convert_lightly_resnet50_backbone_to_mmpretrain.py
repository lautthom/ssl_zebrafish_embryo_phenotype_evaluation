import torch
import argparse


def main():
    '''converts lightly resnet50 backbone to mmpretrain backbone'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', '-m', type=str, required=True, help='path to model')
    args = parser.parse_args()

    lightly_model_state_dict = torch.load(args.model_path)

    mmpretrain_backbone = torch.load('work_dirs/simclr_resnet50_4xb1024-coslr-200e_embryonet_backbone.pth', weights_only=False)

    for key_mmpretrain_backbone, key_lightly in zip(mmpretrain_backbone['state_dict'].keys(), lightly_model_state_dict.keys()):
        assert key_mmpretrain_backbone.split('.')[-1] == key_lightly.split('.')[-1]
        mmpretrain_backbone['state_dict'][key_mmpretrain_backbone] = lightly_model_state_dict[key_lightly]

    torch.save(mmpretrain_backbone, f'{args.model_path[:-20]}mmpretrain_backbone.pth')


if __name__ == '__main__':
    main()