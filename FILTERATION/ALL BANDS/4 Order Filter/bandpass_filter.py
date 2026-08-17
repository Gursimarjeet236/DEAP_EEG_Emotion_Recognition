from scipy.signal import butter, filtfilt
import numpy as np
import os
import shutil
Main_Dir="E:\\EEG.Analysis_Deap\\NUMPY_FILES"
Dir="Filtered_Data"
# all_sub_data=np.load("Deap_eeg_3d.npy")
filtered_data=np.zeros((32,322560))
def bandpass_filter(data, lowcut=0.5, highcut=50.0, fs=128, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

if not os.path.exists(f"{Main_Dir}\\{Dir}\\ALL BANDS\\4 Order Filter"):
    os.makedirs(f"{Main_Dir}\\{Dir}\\ALL BANDS\\4 Order Filter")
    for idx,subjects in enumerate(os.listdir(f"{Main_Dir}\\Deap Dataset\\DATA")):
        data=np.load(f"{Main_Dir}\\Deap Dataset\\DATA\\{subjects}")
        data=data.reshape(32,40*8064)
        for ch in range(data.shape[0]):
            filtered_data[ch,:]=bandpass_filter(data[ch,:])
        np.save(f"sub{idx+1}.npy", filtered_data)
        shutil.move(f"sub{idx+1}.npy",f"{Main_Dir}\\{Dir}\\ALL BANDS\\4 Order Filter")
    print("Filteration Part Complete")
