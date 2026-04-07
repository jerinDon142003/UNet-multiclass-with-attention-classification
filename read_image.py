import numpy as np
from PIL import Image

data = np.load("0002.npy")
data = (data * 255).astype(np.uint8)
data1 = np.load("00021.npy")


mask = np.argmax(data1, axis=-1)
print("Mask shape:", mask.shape)  # (512, 512)
print("Classes found:", np.unique(mask))

mask_vis = ((mask / 194) * 255).astype(np.uint8)

img = Image.fromarray(mask_vis)
img.save("000212.jpg")


# # Convert to single channel by taking argmax
# data = np.argmax(data, axis=-1)  # → (H, W)
# data = data.astype(np.uint8)

# img = Image.fromarray(data)
# img.save("mask.jpg")
