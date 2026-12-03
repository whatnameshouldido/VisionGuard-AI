from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights


WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1


def build_transforms():
    evaluation = WEIGHTS.transforms()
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
