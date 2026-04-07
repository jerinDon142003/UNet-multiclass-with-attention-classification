import kagglehub

# Download latest version
path = kagglehub.dataset_download("tahsin/pancreasct-dataset")

print("Path to dataset files:", path)
