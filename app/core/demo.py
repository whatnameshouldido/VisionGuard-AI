import os


DEMO_DATABASE = "visionguard_demo"
DEMO_MAX_FILES = 3
DEMO_FILE_MIB = 5
DEMO_MAX_PIXELS = 20_000_000
DEMO_SESSION_IMAGES_PER_HOUR = 12
DEMO_TOTAL_IMAGES_PER_MINUTE = 60


def demo_enabled() -> bool:
    return os.environ.get("VISIONGUARD_DEMO_MODE") == "1"


def demo_key() -> str:
    value = os.environ.get("VISIONGUARD_DEMO_KEY", "")
    if len(value) < 32 or not value.isascii():
        raise RuntimeError("VISIONGUARD_DEMO_KEY must contain at least 32 ASCII characters.")
    return value
