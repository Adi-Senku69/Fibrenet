import pandas as pd
import numpy as np
from sklearn.utils import resample

# Load the existing dataset
file_path = 'data.csv'  # Replace with your file path
data = pd.read_csv(file_path)

# Separate the original data into features and target
features = data.iloc[:, :-1]
target = data.iloc[:, -1]

# Generate 1500 synthetic samples by resampling the original data
synthetic_features = resample(features, n_samples=1500, replace=True, random_state=42)
synthetic_target = resample(target, n_samples=1500, replace=True, random_state=42)

# Apply small Gaussian noise and ensure no negative values
noise_level = 0.05  # 5% noise level for synthetic variety
synthetic_features = synthetic_features.apply(lambda x: np.abs(x + np.random.normal(0, noise_level * x.std(), size=x.shape)))

# Combine synthetic features and target
synthetic_data = pd.concat([synthetic_features.reset_index(drop=True), synthetic_target.reset_index(drop=True)], axis=1)

# Save the synthetic dataset
synthetic_data.to_csv('synthetic_data.csv', index=False)

print("Synthetic dataset created and saved as 'synthetic_data.csv'")
