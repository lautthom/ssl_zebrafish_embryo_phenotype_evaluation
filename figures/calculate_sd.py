import numpy as np


def main() -> None:
    '''Calculates mean and standard deviation for the different fine-tuning experiments. Results are used in label_efficiency.py'''
    supervised = np.array([[35.2, 46.5, 64.0, 80.4, 86.6],
                        [43.3, 62.0, 71.3, 84.3, 88.3],
                        [48.8, 66.5, 75.4, 85.9, 88.0],
                        [50.6, 65.6, 74.9, 85.1, 88.0],
                        [50.4, 66.7, 75.5, 87.5, 89.2]])
    ft_supervised = np.array([[30.6, 31.9, 76.3, 86.6, 88.0],
                        [29.6, 50.4, 78.6, 85.9, 88.5],
                        [21.1, 67.0, 71.4, 85.5, 89.5],
                        [np.nan, 66.1, 70.0, 79.1, 89.5],
                        [np.nan, 69.4, 80.5, 85.5, 87.3]])
    ft_swav_in1k = np.array([[57.9, 65.8, 74.6, 79.8, 81.7],
                        [58.8, 70.4, 77.5, 80.5, 84.5],
                        [58.6, 73.5, 78.2, 83.6, 85.1],
                        [63.5, 73.1, 78.2, 83.0, 87.8],
                        [55.3, 74.8, 79.9, 84.1, 86.7]])
    ft_swav_embryonet = np.array([[68.5, 76.8, 81.8, 87.8, 88.7],
                                [69.7, 76.7, 81.6, 88.0, 88.2],
                                [70.4, 77.6, 82.3, 87.6, 89.4],
                                [71.2, 78.0, 81.2, 88.3, 88.7],
                                [71.3, 78.0, 81.8, 88.3, 88.6]])
    ft_swav_in1k_embryonet = np.array([[64.8, 74.4, 80.3, 84.5, 87.3],
                                            [66.3, 78.2, 80.5, 85.1, 88.9],
                                            [67.6, 76.1, 81.0, 85.3, 89.6],
                                            [68.2, 77.7, 79.9, 84.1, 89.2],
                                            [67.1, 79.0, 80.2, 85.3, 89.4]])

    print(f"Supervised: mean={np.mean(supervised, axis=0)}, std={np.std(supervised, axis=0, ddof=1)}")
    print(f"FT Supervised: mean={np.nanmean(ft_supervised, axis=0)}, std={np.nanstd(ft_supervised, axis=0, ddof=1)}")
    print(f"FT SwAV IN1K: mean={np.mean(ft_swav_in1k, axis=0)}, std={np.std(ft_swav_in1k, axis=0, ddof=1)}")
    print(f"FT SwAV EmbryoNet: mean={np.mean(ft_swav_embryonet, axis=0)}, std={np.std(ft_swav_embryonet, axis=0, ddof=1)}")
    print(f"FT SwAV IN1K + EmbryoNet: mean={np.mean(ft_swav_in1k_embryonet, axis=0)}, std={np.std(ft_swav_in1k_embryonet, axis=0, ddof=1)}")


if __name__ == '__main__':
    main()