import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm

from config import args
from utils import weights_init

if args.model == "lenet5":

    class Extractor(nn.Module):

        def __init__(self):
            super(Extractor, self).__init__()
            self.extractor = nn.Sequential(
                nn.Conv2d(args.image_channel, 6, 5),
                nn.AvgPool2d(2, 2),
                nn.Sigmoid(),
                nn.Conv2d(6, 16, 5),
                nn.AvgPool2d(2, 2),
                nn.Sigmoid(),
            )

        def forward(self, x):
            x = self.extractor(x)
            return x


    class Classifier(nn.Module):

        def __init__(self, class_num=10):
            super(Classifier, self).__init__()
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(16 * 5 * 5, 120),
                nn.Sigmoid(),
                nn.Linear(120, 84),
                nn.Sigmoid(),
                nn.Linear(84, class_num),
            )

        def forward(self, x):
            x = self.classifier(x)
            return x


    class Generator(nn.Module):

        def __init__(self):
            super(Generator, self).__init__()
            self.embedding = nn.Embedding(args.num_classes, args.num_classes)
            self.generator = nn.Sequential(
                nn.ConvTranspose2d(args.noise_dim + args.num_classes, 512, 2, 1, 0, bias=False),
                nn.BatchNorm2d(512),
                nn.LeakyReLU(0.2, inplace=True),
                nn.ConvTranspose2d(512, 256, 2, 1, 0, bias=False),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(0.2, inplace=True),
                nn.ConvTranspose2d(256, 128, 2, 1, 0, bias=False),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
                nn.ConvTranspose2d(128, args.feature_num * 1, 2, 1, 0, bias=False),
                nn.Sigmoid(),
            )
            self.apply(weights_init)

        def forward(self, z, y):
            y = self.embedding(y).unsqueeze(-1).unsqueeze(-1)
            zy = torch.cat([z, y], 1)
            return self.generator(zy)


    class Discriminator(nn.Module):

        def __init__(self):
            super(Discriminator, self).__init__()
            self.embedding = nn.Embedding(args.num_classes, args.num_classes)
            self.discriminator = nn.Sequential(
                spectral_norm(nn.Conv2d(args.feature_num + args.num_classes, 128, 2, 1, 0, bias=False)),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(128, 256, 2, 1, 0, bias=False)),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(256, 512, 2, 1, 0, bias=False)),
                nn.BatchNorm2d(512),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(512, 1, 2, 1, 0, bias=False)),
                nn.Sigmoid(),
            )
            self.apply(weights_init)

        def forward(self, f, y):
            y = self.embedding(y).unsqueeze(-1).unsqueeze(-1)
            y = y.expand(y.size(0), args.num_classes, args.feature_size, args.feature_size)
            fy = torch.cat([f, y], 1)
            return self.discriminator(fy).squeeze(-1).squeeze(-1)


elif args.model == "resnet20":

    def _conv3x3(cin, cout, stride=1):
        return nn.Conv2d(cin, cout, 3, stride, 1, bias=False)

    class BasicBlock(nn.Module):
        expansion = 1
        def __init__(self, in_planes, planes, stride):
            super().__init__()
            self.conv1 = _conv3x3(in_planes, planes, stride)
            self.bn1   = nn.BatchNorm2d(planes)
            self.conv2 = _conv3x3(planes, planes, 1)
            self.bn2   = nn.BatchNorm2d(planes)
            self.shortcut = nn.Sequential()
            if stride != 1 or in_planes != planes:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                    nn.BatchNorm2d(planes),
                )

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.bn2(self.conv2(out))
            out += self.shortcut(x)
            return F.relu(out, inplace=True)

    class Extractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_planes = 16
            self.conv1 = _conv3x3(3, 16, 1)
            self.bn1   = nn.BatchNorm2d(16)
            self.layer1 = self._make_layer(16, 3, 1)  # 32×32
            self.layer2 = self._make_layer(32, 3, 2)  # 16×16
            self.layer3 = self._make_layer(64, 3, 2)  # 8×8

        def _make_layer(self, planes, num_blocks, stride):
            strides = [stride] + [1]*(num_blocks-1)
            layers  = []
            for s in strides:
                layers.append(BasicBlock(self.in_planes, planes, s))
                self.in_planes = planes
            return nn.Sequential(*layers)

        def forward(self, x):
            x = F.relu(self.bn1(self.conv1(x)), inplace=True)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)  # [B,64,8,8]
            return x

    class Classifier(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.avgpool = nn.AdaptiveAvgPool2d(1)  # [B,64,1,1]
            self.fc      = nn.Linear(64, num_classes)

        def forward(self, x):
            x = self.avgpool(x).view(x.size(0), -1)
            return self.fc(x)

    class Generator(nn.Module):
        def __init__(self, noise_dim=100, num_classes=10):
            super().__init__()
            in_dim = noise_dim + num_classes  # 100 + 10
            self.net = nn.Sequential(
                nn.ConvTranspose2d(in_dim, 512, 4, 1, 0),  # 4×4
                nn.BatchNorm2d(512), nn.ReLU(True),
                nn.ConvTranspose2d(512, 256, 4, 2, 1),     # 8×8
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.Conv2d(256, 64, 3, 1, 1),               # 8×8
                nn.Tanh(),                                 # [-1,1]
            )
            self.apply(weights_init)

        def forward(self, z, y):
            y = F.one_hot(y, 10).float().unsqueeze(-1).unsqueeze(-1)  # [B,10,1,1]
            x = torch.cat([z, y], 1)  
            return self.net(x)        # [B,64,8,8]


    class Discriminator(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(64 + num_classes, 128, 3, 1, 1),
                nn.LeakyReLU(0.2, True),
                nn.Conv2d(128, 256, 3, 2, 1),   # 4×4
                nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
                nn.Conv2d(256, 512, 3, 2, 1),   # 2×2
                nn.BatchNorm2d(512), nn.LeakyReLU(0.2, True),
                nn.Conv2d(512, 1, 2, 1, 0),     # 1×1
                nn.Sigmoid(),
            )
            self.apply(weights_init)

        def forward(self, feat, y):
            y = F.one_hot(y, 10).float().unsqueeze(-1).unsqueeze(-1)   # [B,10,1,1]
            y = y.expand(-1, -1, feat.size(2), feat.size(3))           # broadcast → 8×8
            x = torch.cat([feat, y], 1)
            return self.net(x).view(-1, 1)  # [B, 1]



if __name__ == "__main__":
    x = torch.rand(64, 3, 224, 224)
    y = torch.randint(0, 10, (64,))
    z = torch.rand(64, 100, 1, 1)

    extractor = Extractor()
    classifier = Classifier()
    generator = Generator()
    discriminator = Discriminator()

    E = extractor(x)
    print("E", E.shape)
    G = generator(z, y)
    print("G", G.shape)
    ED = discriminator(E, y)
    print("ED", ED.shape)
    GD = discriminator(G, y)
    print("GD", GD.shape)
    EC = classifier(E)
    print("EC", EC.shape)
