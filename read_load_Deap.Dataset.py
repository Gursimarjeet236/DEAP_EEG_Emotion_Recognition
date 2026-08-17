import os
import numpy as np
import pandas as pd
import pickle
import gc
import shutil
Dir="E:\\EEG.Analysis_Deap"
if not os.path.exists(f"{Dir}\\NUMPY_FILES"):
    os.makedirs(f"{Dir}\\NUMPY_FILES")
    all_sub_data = []
    subjects_list = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32']
    for sub in subjects_list:
        path = f"E:\\EEG.Analysis_Deap\\RAW DEAP DATASET\\s{sub}.dat"
        x = pickle.load(open(path, 'rb'), encoding = 'latin1')
        sub_data = x['data']
        sub_eeg = sub_data[:, :32, :]  #indexing EEG signals from physiological data
        all_sub_data.append(sub_eeg)
        gc.collect()
    gc.collect()
    all_sub_data = np.array(all_sub_data)
    np.save("Deap_eeg_original.npy",all_sub_data)
    shutil.move("Deap_eeg_original.npy",f"{Dir}\\NUMPY_FILES")
loaded_data=np.load(f"{Dir}\\NUMPY_FILES\\Deap_eeg_original.npy")
print(loaded_data.shape)

