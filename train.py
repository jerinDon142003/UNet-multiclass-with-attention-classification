def main():
    from model import UNET
    import torch.nn as nn
    from tqdm import tqdm
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    import torch.nn.functional as F

    # We use dataloader because it automatically create
    # ... shuffled batches from our datset efficiently for training
    from torch.utils.data import DataLoader

    import torch

    # This SegmentationDataset is imported from dataset file
    from dataset import SegamentationDataset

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
        ],
        dtype=np.uint8,
    )

    os.makedirs("Outputs", exist_ok=True)

    # SegamentationDataset() gives the path to the train_images and train_masks
    # What train_dataset does it get the numeric form of an image in the given index
    train_dataset = SegamentationDataset("train", "trainannot")
    # dataloader will pass some index value to train_dataset[0] and get the values
    # There contains 4 images of 3 channels for (RGB) and 4 images with 1 channel for mask image
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)

    # if we want to see weather it works we can use next(iter(train_loader)) which give us the first batch with 4 images
    # images, masks = next(iter(train_loader))
    # print(images.shape)
    # print(masks.shape)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNET().to(device)

    # This decide how wrong the model is
    criterion = nn.CrossEntropyLoss()

    # pred -> model raw output, target -> ground truth mask, smooth -> tiny number to avoid divion by zero
    # Dice loss is used in segmentation tasks to measure overlap between prediction and mask
    def dice_score(output, targets, smooth=1e-6):
        probs = torch.softmax(output, dim=1)

        targets_one_hot = F.one_hot(targets, num_classes=12)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        intersection = torch.sum(probs * targets_one_hot, dim=(2, 3))
        union = torch.sum(probs, dim=(2, 3)) + torch.sum(targets_one_hot, dim=(2, 3))

        dice = (2 * intersection + smooth) / (union + smooth)
        return dice.mean()

    def visualize_prediction(model, fix, device, epoch):
        # put model in evaluation mode this -> Dropout gets turned off.
        model.eval()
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
        image = images[0].cpu().permute(1, 2, 0).numpy()
        image = (image - image.min()) / (image.max() - image.min())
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

        save_path = f"Outputs/epoch_{epoch}.png"
        plt.savefig(save_path)
        plt.close()

    # Use the AdamW algorithm to update all model weight with
    # ... learning rate and apply small regualization
    adam_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    sgd_optimizer = torch.optim.SGD(
        model.parameters(), lr=5e-5, momentum=0.9, weight_decay=1e-4
    )
    optimizer = adam_optimizer
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=8, factor=0.5
    )

    start_epoch = 0

    if os.path.exists("checkpoint.pth"):
        checkpoint = torch.load("checkpoint.pth")

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])

        start_epoch = checkpoint["epoch"] + 1
        best_dice = checkpoint["best_dice"]

        print(f"Resuming epoch {start_epoch}")

    # Passing the validation image and validation mask location to get the data
    val_dataset = SegamentationDataset("val", "valannot")
    # This is used to create the DataLoader
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    fix = next(iter(val_loader))

    # Hyperparameters for training set
    num_epochs = 70
    # patience is used for early stopper if the model is not learning it will stop the epoch
    patience = 5
    counter = 0
    # best_dice is use t o save the best model
    best_dice = 0

    visualize_prediction(model, fix, device, epoch="before_training")

    # Training starts
    for epoch in range(start_epoch, num_epochs):
        if epoch == 50:
            print("Sweitching to SGD")
            optimizer = sgd_optimizer
        # This tells pytorch we are in training mode
        # randomly turns neurons off ( only in training) and updates running statistics
        model.train()

        # This store total loss for the epoch
        train_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]")

        for images, masks in loop:
            images = images.to(device)
            masks = masks.long().to(device)

            # This gives us the predicted image
            outputs = model(images)

            # binary cross entopry loss since we are using binary values as output
            # BCE focuses on pixel-level accuracy
            ce = criterion(outputs, masks)

            dice = dice_score(outputs, masks)
            dice_loss = 1 - dice
            # we are resetting gradients before computing new ones.
            # If we dont reset them, they keep adding up from previous batches.

            loss = 0.5 * ce + 0.5 * dice_loss

            optimizer.zero_grad()
            # This computes gradients which runs backpropagation.
            loss.backward()
            # Update model weights. It uses gradients calculated in .backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            # Update total loss in each iteration
            train_loss += loss.item()

            loop.set_postfix(loss=loss.item())

        # Average loss per batch
        train_loss /= len(train_loader)

        # Switch the model to evaluation mode
        model.eval()
        val_loss = 0
        dice_total = 0

        # This tells python do not calculate the gradients
        with torch.no_grad():
            # This itrates through val_batches
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.long().to(device)

                # Predict the output
                outputs = model(images)

                ce = criterion(outputs, masks)

                dice = dice_score(outputs, masks)

                dice_loss = 1 - dice
                loss = 0.5 * ce + 0.5 * dice_loss

                # update the val_loss and dice_total
                val_loss += loss.item()
                dice_total += dice.item()
                # To get the average dice score per batch

        val_dice = dice_total / len(val_loader)
        # Average validation loss
        val_loss /= len(val_loader)
        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]["lr"]
        optimizer_name = optimizer.__class__.__name__
        # This prints the information about the current epoch
        log_message = (
            f"Epoch {epoch+1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Val Loss={val_loss:.4f}, "
            f"Dice={val_dice:.4f}, "
            f"LR= {current_lr:.6f}, "
            f"Optimizer= {optimizer_name} "
        )
        print(log_message)

        with open("training_log.txt", "a") as f:
            f.write(log_message + "\n")

        visualize_prediction(model, fix, device, epoch)
        # To visualize the prediction we made
        if val_dice > best_dice:
            best_dice = val_dice
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
            visualize_prediction(model, fix, device, epoch="best_model")
        else:
            counter += 1

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_dice": best_dice,
        }

        torch.save(checkpoint, "checkpoint.pth")
        # Early stopper
        if epoch > 60 and counter >= patience:
            print("Early Stopping triggered.")
            break

    visualize_prediction(model, fix, device, epoch="final")


if __name__ == "__main__":
    main()
