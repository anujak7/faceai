import pandas as pd
import os

def make_metadata_remote(input_csv, output_csv, remote_root_path="/root/FORALLDATA/SEGMENTED_DATA_ROI"):
    df = pd.read_csv(input_csv)
    # The local paths look like c:\Users\USER\Desktop\DATAfoSEG\FORALLDATA\SEGMENTED_DATA_ROI\Acne\img_roi.jpg
    # We want to keep everything after \SEGMENTED_DATA_ROI\ and join with remote_root_path
    
    def transform_path(local_path):
        # Normalize slashes
        p = local_path.replace("\\", "/")
        marker = "/SEGMENTED_DATA_ROI/"
        if marker in p:
            relative_part = p.split(marker)[-1]
            return f"{remote_root_path}/{relative_part}"
        return local_path
        
    df['file_path'] = df['file_path'].apply(transform_path)
    df.to_csv(output_csv, index=False)
    print(f"Remote-ready metadata saved to {output_csv}")

if __name__ == "__main__":
    local_csv = r"c:\Users\USER\Desktop\DATAfoSEG\MODELBACKEND\data\metadata.csv"
    remote_csv = r"c:\Users\USER\Desktop\DATAfoSEG\MODELBACKEND\data\metadata_remote.csv"
    make_metadata_remote(local_csv, remote_csv)
