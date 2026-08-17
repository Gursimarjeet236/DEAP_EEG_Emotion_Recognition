import os
import numpy as np
import zipfile
import shutil

Main_Dir = "E:/EEG.Analysis_Deap/NUMPY_FILES"
label_root = "Segmented Data"
Folder = "ALPHA BAND/4 Order Filter/Without Overlap/7 Sec Segments"
zip_path = os.path.join(Main_Dir, label_root, "ALPHA BAND.zip")

# Output location for combined labels
save_folder = os.path.join(Main_Dir, "Preprocessed Data", "Labels", Folder)
os.makedirs(save_folder, exist_ok=True)

all_labels = []
count = 0

with zipfile.ZipFile(zip_path, 'r') as z:
    # Filter all label files in the ZIP that match the target folder structure
    label_files = [f for f in z.namelist() 
                   if f.startswith(f"{Folder}/Subjects_labels/") and f.endswith("_labels.npy")]
    
    for label_file in sorted(label_files):
        with z.open(label_file) as f:
            label = np.load(f)  # shape: (4,)
            all_labels.append(label)
            count += 1
            print(count)
            # print(f"{count}: Loaded -> {label_file}")

# Stack and binarize
all_labels = np.stack(all_labels)  # shape: (Samples, 4)
binary_labels = (all_labels >= 5).astype(np.float32)

# Save final label array
np.save("deap_all_Labels.npy", binary_labels)

# Move to final folder
shutil.move("deap_all_Labels.npy", os.path.join(save_folder, "deap_all_Labels.npy"))

print("✅ labels shape:", binary_labels.shape)
