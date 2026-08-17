import os
import numpy as np
import pickle
import shutil
Dir="E:\\EEG.Analysis_Deap"
if not os.path.exists(f"{Dir}\\NUMPY_FILES\\all_labels.npy"):
    all_sub_vadLabels=[]
    subjects_list = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32']
    for subj in subjects_list:
        file_path = os.path.join("E:\\EEG.Analysis_Deap\\RAW DEAP DATASET", f"s{subj}.dat")
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')

            labels = data['labels'][:, :4]  # shape (40, 4)
            all_sub_vadLabels.append(labels)
    np.save("all_labels.npy",all_sub_vadLabels)
    shutil.move("all_labels.npy",f"{Dir}\\NUMPY_FILES")
loaded_data=np.load(f"{Dir}\\NUMPY_FILES\\all_labels.npy")
print(loaded_data.shape)