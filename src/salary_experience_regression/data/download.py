import kagglehub
import os
import shutil
def download_and_save_data(dataset_name, target_dir = "data/raw"):
    path = kagglehub.dataset_download(dataset_name)
    data = {}
    os.makedirs(target_dir,exist_ok=True)
    for root,dirs,files in os.walk(path):
        for file in files:
            file_name,ext = os.path.splitext(file)
            if ext.lower() == ".csv":
                shutil.copy(
                  os.path.join(root,file),
                  os.path.join(target_dir,file) 
                )

    return target_dir