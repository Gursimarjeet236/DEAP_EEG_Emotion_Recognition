from scipy.signal import welch
import numpy as np
import os 
import shutil
import zipfile
from io import BytesIO
Dir="Segmented Data"
Main_Dir = "E:/EEG.Analysis_Deap/NUMPY_FILES"
ZipFile="DELTA BAND.zip"
Folder="DELTA BAND/4 Order Filter/Without Overlap/5 Sec Segments"
All_sample_psd=[]
def extract_psd_all_samples(filtered_data, fs=128, nperseg=256):
    n_channels, _ , = filtered_data.shape
    psd_all = []
    freqs_all = None

    subject_psd = []
    for ch in range(n_channels):
        freqs_all, psd = welch(filtered_data[ch,:], fs=fs, nperseg=nperseg)
        subject_psd.append(psd)
    # All_sample_psd.append(subject_psd)
    psd_all = np.array(subject_psd) 
    return psd_all, freqs_all

if not os.path.exists(f"{Main_Dir}/PSD Features/{Folder}"):
    os.makedirs(f"{Main_Dir}/PSD Features/{Folder}")
    with zipfile.ZipFile(f"{Main_Dir}/{Dir}/{ZipFile}","r") as zip_ref:
        file_list = zip_ref.namelist()
        # for name in zip_ref.namelist():
        #     print(name)
        for subject_id in range(1,33):
            sid=f"sub{subject_id}"
            subject_files = [f for f in file_list if f"{Folder}/Subjects_Data/{sid}/" in f and f.endswith(".npy")]
            for file_name in subject_files:
                with zip_ref.open(file_name) as f:
                    data=np.load(BytesIO(f.read()))
                    data,freqs=extract_psd_all_samples(data)
                    All_sample_psd.append(data)
                    print(len(All_sample_psd))
    All_sample_psd=np.array(All_sample_psd).astype(np.float32)
    print(All_sample_psd.shape)
    np.save("ALL_Samples_PSD.npy",All_sample_psd)
    shutil.move("ALL_Samples_PSD.npy",f"{Main_Dir}\\PSD Features\\{Folder}")