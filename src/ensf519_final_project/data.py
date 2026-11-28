from ensf519_final_project.utils import download_asl_dataset
import os

DATA_DIR = "./data/asl_alphabet"

# Check if the dataset exists, and download it if it doesn't
if not os.path.exists(os.path.join(DATA_DIR, "test.csv")):
    download_asl_dataset(DATA_DIR)

print("Dataset ready at:", DATA_DIR)