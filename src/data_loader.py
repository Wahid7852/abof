import pandas as pd
import glob
import os

class DataLoader:
    def __init__(self, base_path):
        self.base_path = base_path

    def load_csvs(self, folder_name):
        """Loads all CSVs from a specific folder pattern."""
        path_pattern = os.path.join(self.base_path, folder_name, "*.csv")
        files = glob.glob(path_pattern)
        
        if not files:
            print(f"No files found for pattern: {path_pattern}")
            return pd.DataFrame()

        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file)
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {file}: {e}")
        
        if dfs:
            return pd.concat(dfs, ignore_index=True)
        else:
            return pd.DataFrame()

    def load_all_datasets(self):
        """Loads enrolment, demographic, and biometric datasets."""
        datasets = {}
        
        # Enrolment
        print("Loading Enrolment Data...")
        enrolment_df = self.load_csvs("api_data_aadhar_enrolment")
        datasets['enrolment'] = enrolment_df
        
        # Demographic Update
        print("Loading Demographic Update Data...")
        demo_df = self.load_csvs("api_data_aadhar_demographic")
        datasets['demographic'] = demo_df
        
        # Biometric Update
        print("Loading Biometric Update Data...")
        bio_df = self.load_csvs("api_data_aadhar_biometric")
        datasets['biometric'] = bio_df
        
        return datasets
