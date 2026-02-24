import torch
import torch.nn as nn
import torchvision.models as models

# Arch 1
class CRNN(nn.Module):
    # Expected input: (B, 1, 32, 128)
    # Sequence features before LSTM: (B, 32, 1024) where 1024 = 512 * 2
    def __init__(self, num_classes):
        super(CRNN, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),   #(32, 1, 32, 128)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          #(32, 64, 16, 64)

            nn.Conv2d(64, 128, 3, 1, 1),  #(32, 128, 16, 64)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  #(32, 128, 8, 32)

            nn.Conv2d(128, 256, 3, 1, 1),  #(32, 256, 8, 32)
            nn.ReLU(),
            nn.BatchNorm2d(256),  #(32, 256, 8, 32)

            nn.Conv2d(256, 256, 3, 1, 1),  #(32, 256, 8, 32)
            nn.ReLU(),
            nn.MaxPool2d((2,1),(2,1)), #(32, 256, 4, 32)

            nn.Conv2d(256, 512, 3, 1, 1), #(32, 512, 4, 32)
            nn.ReLU(),
            nn.BatchNorm2d(512),

            nn.MaxPool2d((2,1),(2,1)) #(32, 512, 2, 32)
        )

        self.rnn = nn.LSTM(
            input_size=512 * 2,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            dropout=0.3,
            batch_first=True
        )

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.cnn(x)
        b, c, h, w = features.size()  # (B, 512, 2, 32)

        features = features.permute(0, 3, 1, 2)  # (B, 32, 512, 2)
        features = features.contiguous().view(b, w, c * h)  # (B, 32, 1024)

        seq, _ = self.rnn(features)  # (B, 32, 512)
        output = self.fc(seq)  # (B, 32, num_classes)

        return output.log_softmax(2)

# Arch 2 
class DCRNN(nn.Module):
    # Expected input: (B, 1, 32, 128)
    # CNN output before temporal mapping: (B, 256, 4, 32)
    def __init__(self, num_classes):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1,64,3,1,1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d((2,1)) # reduce only height
        )

        self.rnn = nn.LSTM(256,256,2,bidirectional=True,
                           batch_first=True,dropout=0.3)

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (B, 256, 4, 32)
        x = x.mean(2)  # (B, 256, 32)
        x = x.permute(0, 2, 1)  # (B, 32, 256)
        x, _ = self.rnn(x)  # (B, 32, 512)
        x = self.fc(x)  # (B, 32, num_classes)
        return x.log_softmax(2)

# Arch 3
class DEEPCRNN(nn.Module):
    # Typical input in this project: (B, 1, 32, 100)
    # For (H=32, W=100): CNN output is (B, 512, 1, 24), sequence length = 24
    def __init__(self, img_channel, img_height, img_width, num_class,
                 map_to_seq_hidden=64, rnn_hidden=256):

        super(DEEPCRNN, self).__init__()

        assert img_height % 16 == 0
        assert img_width % 4 == 0

        activation = nn.ReLU(inplace=True)

        # ---------------- CNN Backbone ----------------
        self.cnn = nn.Sequential()

        # Block 0
        self.cnn.add_module('conv0', nn.Conv2d(img_channel, 64, 3, 1, 1))
        self.cnn.add_module('relu0', activation)
        self.cnn.add_module('pooling0', nn.MaxPool2d(2, 2))

        # Block 1
        self.cnn.add_module('conv1', nn.Conv2d(64, 128, 3, 1, 1))
        self.cnn.add_module('relu1', activation)
        self.cnn.add_module('pooling1', nn.MaxPool2d(2, 2))

        # Block 2
        self.cnn.add_module('conv2', nn.Conv2d(128, 256, 3, 1, 1))
        self.cnn.add_module('relu2', activation)

        self.cnn.add_module('conv3', nn.Conv2d(256, 256, 3, 1, 1))
        self.cnn.add_module('relu3', activation)
        self.cnn.add_module('pooling2', nn.MaxPool2d((2, 1)))

        # Block 3
        self.cnn.add_module('conv4', nn.Conv2d(256, 512, 3, 1, 1))
        self.cnn.add_module('batchnorm4', nn.BatchNorm2d(512))
        self.cnn.add_module('relu4', activation)

        self.cnn.add_module('conv5', nn.Conv2d(512, 512, 3, 1, 1))
        self.cnn.add_module('batchnorm5', nn.BatchNorm2d(512))
        self.cnn.add_module('relu5', activation)
        self.cnn.add_module('pooling3', nn.MaxPool2d((2, 1)))

        # Final conv
        self.cnn.add_module('conv6', nn.Conv2d(512, 512, 2, 1, 0))
        self.cnn.add_module('relu6', activation)

        # Output feature dims
        self.output_channel = 512
        self.output_height = img_height // 16 - 1
        self.output_width = img_width // 4 - 1

        # Map to sequence
        self.map_to_seq = nn.Linear(
            self.output_channel * self.output_height,
            map_to_seq_hidden
        )

        # RNN
        self.rnn1 = nn.LSTM(map_to_seq_hidden, rnn_hidden, bidirectional=True)
        self.rnn2 = nn.LSTM(2 * rnn_hidden, rnn_hidden, bidirectional=True)

        # FC
        self.dense = nn.Linear(2 * rnn_hidden, num_class)

    def forward(self, x):
        features = self.cnn(x)
        b, c, h, w = features.size()  # (B, 512, 1, 24) when input is (B, 1, 32, 100)

        features = features.view(b, c * h, w)  # (B, 512, 24)
        features = features.permute(2, 0, 1)  # (seq_len, batch, feature)

        seq = self.map_to_seq(features)  # (24, B, map_to_seq_hidden)
        
        recurrent, _ = self.rnn1(seq)  # (24, B, 512)
        recurrent, _ = self.rnn2(recurrent)  # (24, B, 512)

        output = self.dense(recurrent)  # (24, B, num_class)

        # Here converting to (B, T, C) to maintain unfiorm conversion for every individual models
        return output.permute(1, 0, 2).log_softmax(2)  # (B, 24, num_class)
        
# Arch 4
class RESNETCRNN(nn.Module):
    # Expected input: (B, 1, 32, 128)
    # Backbone output: (B, 512, 8, 32), sequence length after pooling = 32
    def __init__(self, num_classes):
        super().__init__()

        # Load pretrained ResNet
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1
        )

        # Modify first conv to accept 1 channel
        old_weights = resnet.conv1.weight.data  # (64,3,7,7)

        resnet.conv1 = nn.Conv2d(
            1, 64,
            kernel_size=7,
            stride=(1,1),
            padding=3,
            bias=False
        )

        # Copy pretrained weights (RGB → grayscale)
        resnet.conv1.weight.data = old_weights.mean(dim=1, keepdim=True)

        # Remove maxpool to preserve width
        resnet.maxpool = nn.Identity()

        # Reduce width downsampling (8 → 4)
        resnet.layer4[0].conv1.stride = (1,1)
        resnet.layer4[0].downsample[0].stride = (1,1)

        self.cnn = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

        self.pool = nn.AdaptiveAvgPool2d((1, None))

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (B, 512, 8, 32) for input (B, 1, 32, 128)
        x = self.pool(x)  # (B, 512, 1, 32)
        x = x.squeeze(2)  # (B, 512, 32)
        x = x.permute(0, 2, 1)  # (B, 32, 512)
        x, _ = self.lstm(x)  # (B, 32, 512)
        x = self.fc(x)  # (B, 32, num_classes)
        return x.log_softmax(2)

# Arch 5

# SE BLOCK
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# Combined SE + RESNET
class ResNet18_SE_CRNN(nn.Module):
    # Expected input: (B, 1, 32, 128)
    # Backbone output: (B, 512, 8, 32), sequence length after height-mean = 32
    def __init__(self, num_classes) -> None:
        super().__init__()
        
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1
        )

        # Modify for grayscale
        old_weights = resnet.conv1.weight.data
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=1, padding=3, bias=False)
        resnet.conv1.weight.data = old_weights.mean(dim=1, keepdim=True)

        resnet.maxpool = nn.Identity()

        resnet.layer4[0].conv1.stride = (1,1)
        resnet.layer4[0].downsample[0].stride = (1,1)

        self.cnn = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

        self.se = SEBlock(512)
        # self.pool = nn.AdaptiveAvgPool2d((1, None))

        self.lstm = nn.LSTM(
            512,
            256,
            num_layers=2,
            bidirectional=True,
            dropout=0.3,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)        # (B, 512, 8, 32)
        x = self.se(x)
        # Here I removed pool beacuse I was not able to export model to ONNX weights
        x = x.mean(dim=2, keepdim=True)  # (B, 512, 1, 32)
        x = x.squeeze(2)  # (B, 512, 32)
        x = x.permute(0, 2, 1)   # (B, 32, 512)
        x, _ = self.lstm(x)  # (B, 32, 512)
        x = self.dropout(x)
        x = self.fc(x)  # (B, 32, num_classes)
        return x.log_softmax(2)
