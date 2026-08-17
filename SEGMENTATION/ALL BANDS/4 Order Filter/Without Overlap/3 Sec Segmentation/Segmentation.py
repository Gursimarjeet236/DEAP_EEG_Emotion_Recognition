import os 
import shutil
import numpy as np
# === CONFIGURATION ===
input_folder = "E:\\EEG.Analysis_Deap\\NUMPY_FILES"
output_root = "Segmented Data"
Dir="Deap Dataset\\Labels"
label_folders = {
    "Valence": os.path.join(input_folder, f"{Dir}\\Valence\\Subject_labels"),
    "Arousal": os.path.join(input_folder, f"{Dir}\\Arousal\\Subject_labels"),
    "Dominance": os.path.join(input_folder, f"{Dir}\\Dominance\\Subject_labels"),
    "Liking": os.path.join(input_folder, f"{Dir}\\Liking\\Subject_labels")
}

segment_length = 384 
stride=384
count=0
Folder_out="ALL BANDS\\4 Order Filter"
Folder_in="Without Overlap\\3 Sec Segments"
data_folder = os.path.join(f"{input_folder}\\{output_root}", f"{Folder_out}\\{Folder_in}\\Subjects_Data")
label_folder = os.path.join(f"{input_folder}\\{output_root}", f"{Folder_out}\\{Folder_in}\\Subjects_labels")

os.makedirs(data_folder, exist_ok=True)
os.makedirs(label_folder, exist_ok=True)

# === Loop Through All Subjects ===
for subject_id in range(1, 33):
    sid = f"sub{subject_id}"
    os.makedirs(f"{data_folder}\\{sid}")
    os.makedirs(f"{label_folder}\\{sid}")
    # === Load EEG data ===
    eeg_file = os.path.join(f"{input_folder}\\Filtered_Data\\{Folder_out}", f"{sid}.npy")
    if not os.path.exists(eeg_file):
        print(f"Missing EEG file: {eeg_file}")
        continue

    eeg_data = np.load(eeg_file)

    # === Load 4 separate label files and stack ===
    try:
        valence = np.load(os.path.join(label_folders["Valence"], f"subj_{subject_id:02d}_labels.npy"))
        arousal = np.load(os.path.join(label_folders["Arousal"], f"subj_{subject_id:02d}_labels.npy"))
        dominance = np.load(os.path.join(label_folders["Dominance"], f"subj_{subject_id:02d}_labels.npy"))
        liking = np.load(os.path.join(label_folders["Liking"], f"subj_{subject_id:02d}_labels.npy"))
    except FileNotFoundError as e:
        print(f"Missing label file: {e}")
        continue

    labels = np.stack([valence, arousal, dominance, liking], axis=1)  # shape: (40, 4)

    for i in range(0, eeg_data.shape[1] - segment_length + 1, stride):
        segment = eeg_data[:, i:i + segment_length]  # (32, 640)
        print(segment.shape)
        trial_index = i // 8064  # map back to trial
        np.save(f"S{count+1}.npy",segment)
        shutil.move(f"S{count+1}.npy",f"{data_folder}\\{sid}")
        segment_labels=labels[trial_index]
        print(segment_labels.shape)
        np.save(f"S{count+1}_labels.npy",segment_labels)
        shutil.move(f"S{count+1}_labels.npy",f"{label_folder}\\{sid}")
        count=count+1
        print(count)
print(f"✅ Segmentation Done")
