import torch
from collections import OrderedDict
import argparse


def main():
    '''extracts backbone from given model path'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', '-m', type=str, required=True, help='path to model')
    parser.add_argument('--same_directory', '-d', type=bool, default=False, help='choose whether model should be saved in same directory')
    args = parser.parse_args()
 
    model = torch.load(args.model_path, weights_only=False)

    backbone_state_dict = OrderedDict()

    for entry in model['state_dict']:
        if entry.startswith('backbone'):
            backbone_state_dict[entry[9:]] = model['state_dict'][entry]

    model['state_dict'] = backbone_state_dict

    if args.same_directory:
        backbone_path = args.model_path.split('.')[0]
    else:
        backbone_path = '/'.join(args.model_path.split('/')[:-1])

    torch.save(model, f'{backbone_path}_backbone.pth')


if __name__ == '__main__':
    main()