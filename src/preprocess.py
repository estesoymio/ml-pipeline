import pandas as pd
import sys
import yaml
import os
#load parpipameters from params.yaml
params = yaml.safe_load(open("params.yaml"))['preprocess']
def preprocess(input_path, output_path):
    # Load the dataset
    df = pd.read_csv(input_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")
if __name__ == "__main__":
    preprocess(params['input'], params['output'])


