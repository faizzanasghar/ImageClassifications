import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

CIFAR10_CLASS_EMOJIS = {
    'airplane': '✈️',
    'automobile': '🚗',
    'bird': '🐦',
    'cat': '🐱',
    'deer': '🦌',
    'dog': '🐶',
    'frog': '🐸',
    'horse': '🐴',
    'ship': '🚢',
    'truck': '🚚'
}

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class PlainBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_ch, out_ch, 1)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out


class ZeroPadShortcut(nn.Module):
    """Option-A shortcut: strided identity + zero-padded channels. No extra params."""
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.stride = stride
        self.pad_ch = out_ch - in_ch

    def forward(self, x):
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, 0, self.pad_ch))


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_ch, out_ch, 1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = ZeroPadShortcut(in_ch, out_ch, stride)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class CifarNet(nn.Module):
    def __init__(self, block, n, num_classes=10):
        super().__init__()
        self.in_ch = 16
        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.stage1 = self._make_stage(block, 16, n, stride=1)
        self.stage2 = self._make_stage(block, 32, n, stride=2)
        self.stage3 = self._make_stage(block, 64, n, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make_stage(self, block, out_ch, n, stride):
        strides = [stride] + [1] * (n - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_ch, out_ch, s))
            self.in_ch = out_ch
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)

    def forward_with_features(self, x):
        """Forward pass extracting intermediate stage feature maps."""
        features = {}
        out_stem = self.relu(self.bn1(self.conv1(x)))
        features['stem (16x32x32)'] = out_stem
        
        out_s1 = self.stage1(out_stem)
        features['stage1 (16x32x32)'] = out_s1
        
        out_s2 = self.stage2(out_s1)
        features['stage2 (32x16x16)'] = out_s2
        
        out_s3 = self.stage3(out_s2)
        features['stage3 (64x8x8)'] = out_s3
        
        out_pooled = self.avgpool(out_s3).flatten(1)
        logits = self.fc(out_pooled)
        return logits, features


def _make(block, depth, num_classes=10):
    return CifarNet(block, (depth - 2) // 6, num_classes)


MODEL_FNS = {
    "resnet20": lambda: _make(BasicBlock, 20),
    "plain20": lambda: _make(PlainBlock, 20),
}


def load_model(model_type="resnet20", checkpoint_path=None, device="cpu"):
    """
    Factory function to instantiate and load weights into ResNet-20 or Plain-20.
    """
    if model_type not in MODEL_FNS:
        raise ValueError(f"Unknown model type '{model_type}'. Choose from {list(MODEL_FNS.keys())}")

    model = MODEL_FNS[model_type]()
    
    if checkpoint_path is None:
        if model_type == "resnet20":
            if os.path.exists("best_resnet20.pt"):
                checkpoint_path = "best_resnet20.pt"
            elif os.path.exists("resnet20_cifar10.pth"):
                checkpoint_path = "resnet20_cifar10.pth"
        elif model_type == "plain20":
            checkpoint_path = "plain20_cifar10.pth"

    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            state_dict = checkpoint.state_dict()
        
        # Strip potential 'module.' prefix if trained with DataParallel
        cleaned_state_dict = {}
        for k, v in state_dict.items():
            key = k[7:] if k.startswith("module.") else k
            cleaned_state_dict[key] = v
            
        model.load_state_dict(cleaned_state_dict)
    
    model.to(device)
    model.eval()
    return model


def get_cifar10_transforms():
    """Standard CIFAR-10 evaluation preprocessing pipeline."""
    return T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
    ])


def predict_image(model, image: Image.Image, device="cpu"):
    """
    Runs model inference on a PIL Image and returns predictions and feature maps.
    """
    transform = get_cifar10_transforms()
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    tensor_img = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits, feature_maps = model.forward_with_features(tensor_img)
        probabilities = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        
    top_pred_idx = probabilities.argmax().item()
    top_class = CIFAR10_CLASSES[top_pred_idx]
    top_confidence = probabilities[top_pred_idx]
    
    class_probs = {CIFAR10_CLASSES[i]: float(probabilities[i]) for i in range(len(CIFAR10_CLASSES))}
    
    return {
        "top_class": top_class,
        "top_confidence": top_confidence,
        "top_pred_idx": top_pred_idx,
        "class_probs": class_probs,
        "feature_maps": feature_maps,
        "tensor_img": tensor_img
    }
