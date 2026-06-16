import os
import shutil
import random

# --- CONFIGURATION ---
src_images = "/home/kevin/Documents/HITL/dataset/images"  # folder containing all your raw labeled images (.jpg / .png)
src_labels = "/home/kevin/Documents/HITL/dataset/labels"  # folder containing the YOLO polygon .txt files (one per image, same filename)
output_dir = "/home/kevin/Documents/HITL/DS"              # destination folder — must match the 'path' field in data.yaml

split_ratio = 0.8  # 80% for training
random.seed(42)    # Ensures reproducibility

# Create YOLO directory structure
for folder in ['train', 'val']:
    os.makedirs(os.path.join(output_dir, folder, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, folder, 'labels'), exist_ok=True)

# List all image files in the source directory
image_extensions = ('.jpg', '.jpeg', '.png')
image_files = [f for f in os.listdir(src_images) if f.lower().endswith(image_extensions)]
random.shuffle(image_files)

# Calculate split point
split_point = int(len(image_files) * split_ratio)
train_files = image_files[:split_point]
val_files = image_files[split_point:]

def copy_dataset_files(file_list, target_subset):
    for image_name in file_list:
        base_name, _ = os.path.splitext(image_name)
        
        # Copy Image (handles .jpg, .png, etc. dynamically)
        shutil.copy(os.path.join(src_images, image_name), 
                    os.path.join(output_dir, target_subset, 'images', image_name))
        
        # Copy Label
        label_name = base_name + ".txt"
        src_label_path = os.path.join(src_labels, label_name)
        
        # Only copy label if it exists (prevents crashes if an image lacks a label)
        if os.path.exists(src_label_path):
            shutil.copy(src_label_path, 
                        os.path.join(output_dir, target_subset, 'labels', label_name))

# Execute file copying
copy_dataset_files(train_files, 'train')
copy_dataset_files(val_files, 'val')

print(f"--- SPLIT COMPLETE ---")
print(f"Train: {len(train_files)} images")
print(f"Val: {len(val_files)} images")
print(f"Output Location: {output_dir}")
