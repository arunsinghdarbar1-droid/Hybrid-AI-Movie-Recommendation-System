from pathlib import Path
import pandas as pd

def load_data(directory='data'):
    root = Path(directory)
    return pd.read_csv(root/'movies.csv'), pd.read_csv(root/'ratings.csv')
