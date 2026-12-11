from pathlib import Path
import numpy as np

data_dir = Path.home() / "MLDatasets"

files = sorted(data_dir.glob("*.txt"))

print("Dataset directory:", data_dir)
print("Files found:", len(files))

for file in files:
    print("\nFile:", file.name)
    print("Size:", round(file.stat().st_size / (1024**2), 2), "MB")

    sample = np.loadtxt(file, max_rows=5, dtype=np.float32)

    print("Sample shape:", sample.shape)
    print("First few values:")
    print(sample[:, :8])