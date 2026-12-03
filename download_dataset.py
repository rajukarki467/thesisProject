import wfdb
import os 

# dataset directory 
DATA_DIR = "data/mitbih"

def download_mitbih_dataset():
    """
    Download the MIT-BIH Arrhythmia dataset from PhysioNet and save it to the specified directory.
    """
    # Create the data directory if it doesn't exist
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    print("Downloading MIT-BIH Arrhythmia Database...")
    # Download the dataset using wfdb
    wfdb.dl_database('mitdb', DATA_DIR)
    print(f"MIT-BIH Arrhythmia dataset downloaded to {DATA_DIR}")


if __name__ == "__main__":
    download_mitbih_dataset()
