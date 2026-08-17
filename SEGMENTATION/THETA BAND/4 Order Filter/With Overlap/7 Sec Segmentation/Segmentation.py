import os
import numpy as np
# === CONFIGURATION ===
input_folder = "E:\\EEG.Analysis_Deap\\NUMPY_FILES"
output_root = "Segmented Data"
dir_labels = "Deap Dataset\\Labels"
label_folders = {
    "Valence": os.path.join(input_folder, f"{dir_labels}\\Valence\\Subject_labels"),
    "Arousal": os.path.join(input_folder, f"{dir_labels}\\Arousal\\Subject_labels"),
    "Dominance": os.path.join(input_folder, f"{dir_labels}\\Dominance\\Subject_labels"),
    "Liking": os.path.join(input_folder, f"{dir_labels}\\Liking\\Subject_labels")
}

segment_length = 896
stride = int(896*0.8)
count = 0
folder_out = "THETA BAND\\4 Order Filter"
folder_in = "With Overlap\\7 Sec Segments"
data_folder = os.path.join(f"{input_folder}\\{output_root}", f"{folder_out}\\{folder_in}\\Subjects_Data")
label_folder = os.path.join(f"{input_folder}\\{output_root}", f"{folder_out}\\{folder_in}\\Subjects_labels")

# === Loop Through All Subjects ===
for subject_id in range(1, 33):
    sid = f"sub{subject_id}"
    subject_data_dir = os.path.join(data_folder, sid)
    subject_label_dir = os.path.join(label_folder, sid)
    os.makedirs(subject_data_dir, exist_ok=True)
    os.makedirs(subject_label_dir, exist_ok=True)

    eeg_file = os.path.join(f"{input_folder}\\Filtered_Data\\{folder_out}", f"{sid}.npy")
    if not os.path.exists(eeg_file):
        print(f"❌ Missing EEG file: {eeg_file}")
        continue

    eeg_data = np.load(eeg_file)  # (32, 322560)

    try:
        valence = np.load(os.path.join(label_folders["Valence"], f"subj_{subject_id:02d}_labels.npy"))
        arousal = np.load(os.path.join(label_folders["Arousal"], f"subj_{subject_id:02d}_labels.npy"))
        dominance = np.load(os.path.join(label_folders["Dominance"], f"subj_{subject_id:02d}_labels.npy"))
        liking = np.load(os.path.join(label_folders["Liking"], f"subj_{subject_id:02d}_labels.npy"))
    except FileNotFoundError as e:
        print(f"❌ Missing label file: {e}")
        continue

    labels = np.stack([valence, arousal, dominance, liking], axis=1)  # (40, 4)

    for i in range(0, eeg_data.shape[1] - segment_length + 1, stride):
        segment = eeg_data[:, i:i + segment_length].astype(np.float32)  # (32, 640)
        trial_index = i // 8064
        segment_labels = labels[trial_index].astype(np.float32)

        # ✅ Direct save without intermediate file + move
        np.save(os.path.join(subject_data_dir, f"S{count+1}.npy"), segment)
        np.save(os.path.join(subject_label_dir, f"S{count+1}_labels.npy"), segment_labels)
        
        count += 1
        print(count)

print("✅ Segmentation and saving complete.")
