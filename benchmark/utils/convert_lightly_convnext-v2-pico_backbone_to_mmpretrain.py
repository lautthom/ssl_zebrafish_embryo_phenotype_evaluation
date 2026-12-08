import torch
import argparse


def main():
    '''converts lightly convnext-v2-pico backbone to mmpretrain backbone'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', '-m', type=str, required=True, help='path to model')
    args = parser.parse_args()

    lightly_model_state_dict = torch.load(args.model_path)

    mmpretrain_backbone = torch.load('work_dirs/simclr_convnext-v2-pico_4xb1024-coslr-200e_embryonet_backbone.pth', weights_only=False)

    for key_lightly in lightly_model_state_dict.keys():
        key_lightly_parts = key_lightly.split('.')
        if key_lightly.startswith('stem'):
            key_mmpretrain = f'downsample_layers.0.{key_lightly_parts[1]}.{key_lightly_parts[2]}'
        elif 'conv_dw' in key_lightly:
            key_mmpretrain = f'stages.{key_lightly_parts[1]}.{key_lightly_parts[3]}.depthwise_conv.{key_lightly_parts[5]}'
        elif 'norm' in key_lightly and 'stages' in key_lightly:
            key_mmpretrain = f'stages.{key_lightly_parts[1]}.{key_lightly_parts[3]}.norm.{key_lightly_parts[5]}'
        elif 'fc' in key_lightly:
            key_mmpretrain = f'stages.{key_lightly_parts[1]}.{key_lightly_parts[3]}.pointwise_conv{key_lightly_parts[5][-1]}.{key_lightly_parts[6]}'
        elif 'grn' in key_lightly:
            grn_param = 'gamma' if key_lightly_parts[6] == 'weight' else 'beta'
            key_mmpretrain = f'stages.{key_lightly_parts[1]}.{key_lightly_parts[3]}.grn.{grn_param}'
        elif 'downsample' in key_lightly:
            key_mmpretrain = f'downsample_layers.{key_lightly_parts[1]}.{key_lightly_parts[3]}.{key_lightly_parts[4]}'
        elif 'head' in key_lightly:
            key_mmpretrain = f'norm3.{key_lightly_parts[2]}'
        else:
            print(f'Unaccounted lighlty key: {key_lightly}')
        entry = lightly_model_state_dict[key_lightly]

        #remove additional dimensions from lightly weights if necessary
        if entry.shape != mmpretrain_backbone['state_dict'][key_mmpretrain].shape:
            entry = entry.squeeze()
        assert entry.shape == mmpretrain_backbone['state_dict'][key_mmpretrain].shape, f'''Shape mismatch for lightly key {key_lightly}: {entry.shape}, 
                                                                                        mmpretrain key {mmpretrain_backbone['state_dict'][key_mmpretrain].shape}'''
        mmpretrain_backbone['state_dict'][key_mmpretrain] = entry

    torch.save(mmpretrain_backbone, f'{args.model_path[:-20]}mmpretrain_backbone.pth')


if __name__ == '__main__':
    main()