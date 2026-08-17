import numpy as np
import shutil
import os
Main_Dir = "E:\\EEG.Analysis_Deap\\NUMPY_FILES"
Folder="ALL BANDS\\4 Order Filter\\With Overlap\\3 Sec Segments"
channel_names = [
    'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
    'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz',
    'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
]

channel_map=np.array([
 [ 0,  0,   0,   0,   1,  2,  0,   0,  0],
 [ 0,  0,   0,   3,   4,  5,  0,   0,  0],
 [ 0,  0,   6,   0,   7,  0,  8,   0,  0],
 [ 0,  0,  29,   8,  30, 10,  11, 31,  0],
 [ 0,  0,   0,   12, 32, 13,  14,  0,  0],
 [ 0,  0,  15,   0,  16,  0,  17,  0,  0],
 [ 0,  0,  28,   18,  0,  19, 20,  0,  0],
 [ 0,  0,  21,   0,  22, 27,  23,  0,  0],
 [ 0,  0,  0,    24,  0, 25,  26,  0,  0]
 ])

all_sample_psd=np.load(f"{Main_Dir}\\PSD Features\\{Folder}\\ALL_Samples_PSD.npy")
def map_psd_to_grid(psd_data, channel_map):
    P, Q = channel_map.shape
    B = psd_data.shape[1]
    grid = np.zeros((P, Q, B))
    for row in range(P):
        for col in range(Q):
            ch_idx = channel_map[row, col]
            if ch_idx != 0:
                grid[row, col, :] = psd_data[ch_idx-1]
    return grid

mapped_all_samples = []
if not os.path.exists(f"{Main_Dir}\\Preprocessed Data\\4D Matrix\\{Folder}"):
    os.makedirs(f"{Main_Dir}\\Preprocessed Data\\4D Matrix\\{Folder}")
for sample_psd in all_sample_psd:  # shape: (32, 129)
    mapped_grid = map_psd_to_grid(sample_psd, channel_map)
    mapped_all_samples.append(mapped_grid)
    print(len(mapped_all_samples))
mapped_all_samples = np.array(mapped_all_samples,dtype=np.float32)
np.save("4D_Matrix_of_all_Samples.npy",mapped_all_samples)
shutil.move("4D_Matrix_of_all_Samples.npy",f"{Main_Dir}\\Preprocessed Data\\4D Matrix\\{Folder}")
print(mapped_all_samples.shape)  # shape: (Samples, 9, 9, 129)