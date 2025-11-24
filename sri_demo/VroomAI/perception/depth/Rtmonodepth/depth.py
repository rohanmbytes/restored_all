import torch
import cv2
import torchvision
import os
import numpy as np
import matplotlib as mpl
import matplotlib.cm as cm
from collections import OrderedDict
from PIL import Image

MIN_DEPTH = 1e-3
MAX_DEPTH = 100
STEREO_SCALE_FACTOR = 5.4


class DepthEncoder(torch.nn.Module):
    def __init__(self):
        super(DepthEncoder, self).__init__()
        self.num_ch_enc = [64, 64, 128, 256]
        self.num_ch_enc_build = [64, 64, 128, 256]
        self.convs = torch.nn.ModuleList()

        self.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)

        self.relu = torch.nn.ReLU(inplace=True)

        for l, (ch_in, ch_out) in enumerate(zip(self.num_ch_enc_build[:-1], self.num_ch_enc_build[1:])):
            layer = torch.nn.Sequential(
                torch.nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=2, padding=1, bias=True),
                torch.nn.LeakyReLU(0.1, inplace=True),

                torch.nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
                torch.nn.LeakyReLU(0.1, inplace=True),

                torch.nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
                torch.nn.LeakyReLU(0.1, inplace=True)
            )
            self.convs.append(layer)

        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = []
        x = (x - 0.45) / 0.225
        x = self.conv1(x)
        x = self.relu(x)
        features.append(x)

        for conv in self.convs:
            x = conv(x)
            features.append(x)

        return features


class ConvBlock(torch.nn.Module):
    """Layer to perform a convolution followed by ELU"""
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.pad = torch.nn.ReflectionPad2d(1)
        self.conv = torch.nn.Conv2d(int(in_channels), int(out_channels), 3)
        self.nonlin = torch.nn.ELU(inplace=True)

    def forward(self, x):
        out = self.pad(x)
        out = self.conv(out)
        out = self.nonlin(out)
        return out

#rt nono depth
class Decoder(torch.nn.Module):
    def __init__(self, in_channels):
        super(Decoder, self).__init__()
        self.in_channels = in_channels

        self.conv1 = torch.nn.Conv2d(in_channels, 64, 3, 1, 1)
        self.conv2 = torch.nn.Conv2d(64, 32, 3, 1, 1)
        self.conv3 = torch.nn.Conv2d(32, 1, 3, 1, 1)
        self.relu = torch.nn.LeakyReLU(0.1, inplace=True)

        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))
        return out


class DepthDecoder(torch.nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), use_skips=True):
        super(DepthDecoder, self).__init__()

        self.use_skips = use_skips
        self.scales = scales

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = [16, 32, 64, 128, 256]

        # decoder
        self.convs = OrderedDict()
        for i in range(3, -1, -1):
            # upconv_0
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i == 1:
                num_ch_in += self.num_ch_enc[i - 1] #//2
            num_ch_out = self.num_ch_dec[i]

            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        for s in self.scales:
            self.convs[("dispconv", s)] = Decoder(self.num_ch_dec[s])

        self.decoder = torch.nn.ModuleList(list(self.convs.values()))
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}

        x = input_features[-1]  # 1/16
        for i in range(3, -1, -1):

            x = self.convs[("upconv", i, 0)](x)
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

            if self.use_skips and i > 1:
                x += input_features[i - 1]
            elif self.use_skips and i == 1:
                x = [x,input_features[i - 1]]
                x = torch.cat(x, 1)

            x = self.convs[("upconv", i, 1)](x)

            if i in self.scales:
                depth = self.sigmoid(self.convs[("dispconv", i)](x))
                self.outputs[("disp", i)] = depth

        return self.outputs


class DepthPredictor:
    def __init__(self, model_path, device="cuda"):
        """Initialize the depth predictor with pre-trained models."""
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        # model_path = "full/ms_640_192"
        # Load encoder
        encoder_path = os.path.join(model_path, "encoder.pth")
        print("-> Loading encoder from", encoder_path)
        self.encoder = DepthEncoder()
        loaded_dict_enc = torch.load(encoder_path, map_location=self.device)
        self.feed_height = loaded_dict_enc['height']
        self.feed_width = loaded_dict_enc['width']
        filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in self.encoder.state_dict()}
        self.encoder.load_state_dict(filtered_dict_enc)
        self.encoder.to(self.device)
        self.encoder.eval()
        self.colormapped_image = None
        # Load decoder
        depth_decoder_path = os.path.join(model_path, "depth.pth")
        print("-> Loading depth decoder from", depth_decoder_path)
        self.depth_decoder = DepthDecoder(num_ch_enc=self.encoder.num_ch_enc)
        loaded_dict = torch.load(depth_decoder_path, map_location=self.device)
        self.depth_decoder.load_state_dict(loaded_dict)
        self.depth_decoder.to(self.device)
        self.depth_decoder.eval()


    def disp_to_depth(self,disp, min_depth, max_depth):

      """
      Convert network's sigmoid output into depth prediction
      The formula for this conversion is given in the 'additional considerations'
      section of the paper.
      """
      min_disp = 1 / max_depth
      max_disp = 1 / min_depth
      scaled_disp = min_disp + (max_disp - min_disp) * disp
      depth = 1 / scaled_disp

      return scaled_disp, depth


    def predict_depth(self, cv2_image, pred_metric_depth=True):
        """
        Predict the depth for a given cv2 image.

        Args:
            cv2_image: Input image in cv2 format (H, W, 3).
            pred_metric_depth: Boolean, whether to predict metric depth.

        Returns:
            depth_output: The depth map as a numpy array.
            colormapped_image: Colormapped depth image for visualization.
        """
        # Convert cv2 image to PIL format and preprocess
        input_image = Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
        original_width, original_height = input_image.size

        # Resize the input image to match the dimensions required by the model
        # `self.feed_width` and `self.feed_height` are the model's input dimensions

        input_image = input_image.resize((self.feed_width, self.feed_height), Image.LANCZOS)
        # Convert the resized PIL image to a PyTorch tensor and add a batch dimension
        input_tensor = torchvision.transforms.ToTensor()(input_image).unsqueeze(0).to(self.device)
        print(self.feed_width)
        # Predict depth
        with torch.no_grad():
            features = self.encoder(input_tensor)
            outputs = self.depth_decoder(features)
            disp = outputs[("disp", 0)]
            # Resize the disparity map to the original image dimensions
            disp_resized = torch.nn.functional.interpolate(
                disp, (original_height, original_width), mode="bilinear", align_corners=False)

        # Process depth output
        # Convert the predicted disparity to depth using a predefined scaling function
        # `disp_to_depth` scales the disparity to a depth range based on the min and max depth

        scaled_disp, depth = self.disp_to_depth(disp, 0.1, 100)
        if pred_metric_depth:
            depth_output = STEREO_SCALE_FACTOR * depth.cpu().numpy().squeeze()
        else:
            depth_output = scaled_disp.cpu().numpy().squeeze()

        # Create a colormapped depth image for visualization
        disp_resized_np = disp_resized.squeeze().cpu().numpy()
        # Set the maximum disparity for normalization at the 95th percentile
        vmax = np.percentile(disp_resized_np, 95)
        normalizer = mpl.colors.Normalize(vmin=disp_resized_np.min(), vmax=vmax)
        mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
        # Apply the colormap and scale values back to 0-255 for visualization
        colormapped_image = (mapper.to_rgba(disp_resized_np)[:, :, :3] * 255).astype(np.uint8)

        return depth_output