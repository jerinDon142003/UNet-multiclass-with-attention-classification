import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, fx_in, fg_in, f_out):
        super().__init__()

        self.w_g = nn.Sequential(
            nn.Conv2d(fg_in, f_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_out),
        )

        self.w_x = nn.Sequential(
            nn.Conv2d(fx_in, f_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_out),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(f_out, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        g1 = self.w_g(g)
        x1 = self.w_x(x)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        #  This creates a normal convolutional layer with the specified parameters, followed by batch normalization and a ReLU activation function.
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                stride=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                stride=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNET(nn.Module):
    # Features is a list of the number of filters in each layer of the UNET architecture. The default values are [64, 128, 256, 512], which means that the first layer will have 64 filters, the second layer will have 128 filters, and so on.
    def __init__(self, in_channels=3, out_channels=12, features=[64, 128, 256, 512]):
        super().__init__()
        # nn.ModuleList() is a PyTorch list that can store a list of modules. It is used to store the downsampling and upsampling layers of the UNET architecture.
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.attentions = nn.ModuleList()

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            # During each iteration of the loop, a new DoubleConv module is created.
            # This is later stored inside the self.downs list.
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # The bottleneck is the part of the UNET architecture that connects the downsampling and upsampling paths.
        # It is a DoubleConv module that takes the output of the last downsampling layer and produces an output with twice the number of filters.
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feature in reversed(features):
            # Same as the downsampling path, a new DoubleConv module is created during each iteration of the loop.
            # Feature*2 is used because the output of the bottleneck has twice the number of filters as the last downsampling layer.
            # ConvTranspose2d is a PyTorch layer that performs transposed convolution, which is used for upsampling in the UNET architecture.
            # If we have a feature of 512, the output of the bottlenect will be 1024, and convtranspose2d will take 1024 as input and produce 512 as output,
            # ... which is the same number of filters as the last downsampling layer.
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )

            self.attentions.append(Attention(feature, feature, feature // 2))
            # Since we have skip connections in the UNET architecture, we need to concatenate the output of the upsampling layer with the corresponding output from the downsampling path.
            # for example if we have a feature of 512 in the upsampling path and concatenate it with the output of the downsampling path which also has 512 filters, we will have a total of 1024 filters.
            # To reduce the number of filters back to 512, we use a DoubleConv module that takes 1024 as input and produces 512 as output.
            self.ups.append(DoubleConv(feature * 2, feature))

        # The final convolutional layer is used to produce the output of the UNET architecture. It takes the output of the last upsampling layer and produces an output with the specified number of output channels (out_channels).
        # Since we are producing an output that contains two pixels (black and white), the out_channels is set to 1. If we were producing an output that contains three pixels (red, gree, and blue), the out_channels would be set to 3.
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # skip_connections is a list that will store the outputs of the downsampling layers, which will be used for the skip connections in the upsampling path.
        skip_connections = []
        # now self.downs is a list of the downsampling layers, and we
        for down in self.downs:
            # During each iteration of the loop, the input x is passed through the current downsampling layer (down), and the output is stored in the skip_connections list.
            # and x is updated to be the output of the current downsampling layer, which will be used as input for the next downsampling layer in the next iteration of the loop.
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        # Since we want to use the skip connections in the upsampling path, we need to reverse the order of the skip_connections list.
        # Because the first skip connection corresponds to the last downsampling layer, and the last skip connection corresponds to the first downsampling layer.
        skip_connections = skip_connections[::-1]

        # The reason why we have a step of 2 is because each decoder stage consists of two layers
        # 1. The first layer is a ConvTranspose2d layer that performs upsampling,
        # 2. The second layer is a DoubleConv layer that reduces the number of filters back to the original number of filters in the corresponding downsampling layer.
        for idx in range(0, len(self.ups), 2):
            # Here x is passed as an input this is similar to
            #  layer= self.ups[idx]
            #  x= layer(x)
            # and in this loop x= self.ups[idx](x) is calling ConvTranspose2d because idx points to those layers.
            # self.downs.append(DoubleConv(in_channels, feature)) the feature is the x what we pass here.
            x = self.ups[idx](x)

            # Since we are using skip connections, we need to concatenate the output of the upsampling layer with the corresponding output from the downsampling path.
            skip_connection = skip_connections[idx // 2]

            # conv= nn.Conv2d()

            # We do this because the output of the upsampling layer may not have the same spatial dimensions as the corresponding skip connection from the downsampling path.
            # This makes the height and width of the output of the upsampling layer match the height and width of the corresponding skip connection.
            if x.shape != skip_connection.shape:
                # resizing tool for tensors. It makes feature maps bigger or smaller. In U-Net, we use it to match skip connection sizes.
                x = nn.functional.interpolate(
                    x,
                    size=skip_connection.shape[
                        2:
                    ],  # This is saying that we need to take only the row size and col size not the batch or the channels
                    mode="bilinear",
                    align_corners=True,
                )

            """Attion gate"""
            attention = self.attentions[idx // 2]
            skip_connection = attention(skip_connection, x)

            # Here we concatenate the output of the upsampling layer (x) with the corresponding skip connection from the downsampling path (skip_connection) along the channel dimension (dim=1).
            # So that the height and width will be the same as the skip connection, but the number of channels or filters will be the sum of the number of channels in the upsampling layer and
            # ...the number of channels in the skip connection.
            # Here self.ups[idx+1] is calling the DoubleConv layer that reduces the number of filters back to the original number of filters in the corresponding downsampling layer.
            concat_skip = torch.cat((skip_connection, x), dim=1)

            x = self.ups[idx + 1](concat_skip)

        # Finally, the output of the last upsampling layer is passed through the final convolutional layer to produce the output of the UNET architecture.
        return self.final_conv(x)
