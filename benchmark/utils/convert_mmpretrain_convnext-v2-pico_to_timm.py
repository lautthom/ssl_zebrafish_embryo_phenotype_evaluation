import torch
import timm
import argparse


def main():
    '''converts mmpretrain convnext-v2-pico model to timm backbone'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', '-m', type=str, required=True, help='path to model')
    args = parser.parse_args()

    mmpretrain_backbone = torch.load(args.model_path, weights_only=False)

    timm_backbone = timm.create_model(
                'convnextv2_pico',
                pretrained=False,
                num_classes=0,
                global_pool='avg'
            )

    timm_model_state_dict = timm_backbone.state_dict()

    for key_timm in timm_model_state_dict.keys():
        key_timm_parts = key_timm.split('.')
        if key_timm.startswith('stem'):
            key_mmpretrain = f'downsample_layers.0.{key_timm_parts[1]}.{key_timm_parts[2]}'
        elif 'conv_dw' in key_timm:
            key_mmpretrain = f'stages.{key_timm_parts[1]}.{key_timm_parts[3]}.depthwise_conv.{key_timm_parts[5]}'
        elif 'norm' in key_timm and 'stages' in key_timm:
            key_mmpretrain = f'stages.{key_timm_parts[1]}.{key_timm_parts[3]}.norm.{key_timm_parts[5]}'
        elif 'fc' in key_timm:
            key_mmpretrain = f'stages.{key_timm_parts[1]}.{key_timm_parts[3]}.pointwise_conv{key_timm_parts[5][-1]}.{key_timm_parts[6]}'
        elif 'grn' in key_timm:
            grn_param = 'gamma' if key_timm_parts[6] == 'weight' else 'beta'
            key_mmpretrain = f'stages.{key_timm_parts[1]}.{key_timm_parts[3]}.grn.{grn_param}'
        elif 'downsample' in key_timm:
            key_mmpretrain = f'downsample_layers.{key_timm_parts[1]}.{key_timm_parts[3]}.{key_timm_parts[4]}'
        elif 'head' in key_timm:
            key_mmpretrain = f'norm3.{key_timm_parts[2]}'
        else:
            print(f'Unaccounted lightly key: {key_timm}')
        entry = mmpretrain_backbone['state_dict'][key_mmpretrain]

        #remove additional dimensions from mmpretrain weights if necessary
        if entry.shape != timm_model_state_dict[key_timm].shape:
            entry = entry.unsqueeze(-1).unsqueeze(-1)
        assert entry.shape == timm_model_state_dict[key_timm].shape, f'''Shape mismatch for timm key {key_timm}: timm shape: {timm_model_state_dict[key_timm].shape}, mmpretrain shape: {entry.shape}'''
        
        timm_model_state_dict[key_timm] = entry

    timm_backbone.load_state_dict(timm_model_state_dict)

    torch.save(timm_model_state_dict, f'{args.model_path[:-12]}timm_backbone.pth')


if __name__ == '__main__':
    main()