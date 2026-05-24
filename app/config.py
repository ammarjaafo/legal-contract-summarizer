import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SUMMARIZATION_MODEL = "facebook/bart-large-cnn"

MAX_WORDS = 280
MAX_POINTS = 14
MAX_NEW_TOKENS = 55
MIN_LENGTH = 20
DEDUP_THRESHOLD = 0.80
