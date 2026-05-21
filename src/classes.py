"""Canonical English class names for the 3-class baby cry dataset."""

CLASSES = ("hungry", "tired", "discomfort")

CLASS_LABELS = {
    "hungry": "Hungry",
    "tired": "Tired",
    "discomfort": "Discomfort",
}

LABEL_MAP_3CLASS = {"hungry": 0, "tired": 1, "discomfort": 2}

# Binary: hungry vs not_hungry (tired + discomfort)
LABEL_MAP_BINARY = {"hungry": 0, "tired": 1, "discomfort": 1}

BINARY_CLASS_NAMES = ("hungry", "not_hungry")
