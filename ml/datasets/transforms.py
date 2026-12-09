from PIL import ImageOps
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights


WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1


def to_rgb(image):
    return ImageOps.exif_transpose(image).convert("RGB")


def build_evaluation_transform():
    return WEIGHTS.transforms()


def build_transforms():
    evaluation = build_evaluation_transform()
    training = transforms.Compose([
        transforms.RandomResizedCrop(
            evaluation.crop_size,
            scale=(0.8, 1.0),
            interpolation=evaluation.interpolation,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(evaluation.mean, evaluation.std),
    ])
    return training, evaluation
