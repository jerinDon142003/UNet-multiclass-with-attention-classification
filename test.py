import numpy as np
import torch
from torch.utils.data import DataLoader
from model import UNET
from dataset import SegamentationDataset  # your dataset class
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNET()
model.to(device)

# 2️⃣ Load saved weights
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
print("Model loaded successfully!")


camvid_colors = np.array(
    [
        (128, 128, 128),
        (128, 0, 0),
        (192, 192, 128),
        (128, 64, 128),
        (0, 0, 192),
        (128, 128, 0),
        (192, 128, 128),
        (64, 64, 128),
        (64, 0, 128),
        (64, 64, 0),
        (0, 128, 192),
        (0, 0, 0),
        (0, 0, 0),
    ],
    dtype=np.uint8,
)

test_dataset = SegamentationDataset("test", "testannot")
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)


def visualize_prediction(model, fix, device):

    # Take one batch from validation
    images, masks = fix

    images = images.to(device)
    masks = masks.long().to(device)

    # This means don't calculate gradients.
    with torch.no_grad():
        # we predict the output
        outputs = model(images)
        # make the output into prob
        # we are using dim 1 is becuse in multi class sengmentation each channel give a prob
        # Each channel means if there are 12 channels and channel is in dim 1 that is dim 0= batch, dim 1= channel so
        preds = torch.argmax(outputs, dim=1)

    # Move to CPU for plotting
    # Permte is used to change the shape of the from 3, H, W to H, W, 3
    # Because matplotlib expects this format
    image = images[0].cpu().permute(1, 2, 0)
    # removes extra dimenstion that is (1, H, W) to (H, W)
    mask = masks[0].cpu().squeeze()
    pred = preds[0].cpu().squeeze()

    mask_np = mask.numpy()
    pred_np = pred.numpy()

    mask_color = camvid_colors[mask_np]
    pred_color = camvid_colors[pred_np]
    # Plot
    # [Image, Groud truth | Prediction]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))

    ax[0].imshow(image)
    ax[0].set_title("Image")
    ax[0].axis("off")

    ax[1].imshow(mask_color)
    ax[1].set_title("Ground Truth")
    ax[1].axis("off")

    ax[2].imshow(pred_color)
    ax[2].set_title("Prediction")
    ax[2].axis("off")

    plt.show()


data_iter = iter(test_loader)

while True:
    try:
        batch = next(data_iter)
        visualize_prediction(model, batch, device)
    except StopIteration:
        break
