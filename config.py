"""Central configuration. Edit values here instead of inside the scripts."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset" / "raw"          # Plant___Disease/ image folders
SPLITS_DIR = ROOT_DIR / "dataset" / "splits"        # train/val/test CSV manifests
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DISEASE_INFO_PATH = ROOT_DIR / "data" / "disease_information.json"
CHECKPOINT_PATH = MODELS_DIR / "best_model.pt"
# If models/best_model.pt is missing at app start-up (e.g. on Hugging Face Spaces), it is
# downloaded from here. Upload best_model.pt to a GitHub release to use the default.
# Override with the MODEL_URL environment variable; set it to "" to turn this off.
MODEL_URL = "https://github.com/huzaifarahmanhimel/plant-disease-detection/releases/latest/download/best_model.pt"

# ---------------------------------------------------------------- dataset
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_SEPARATOR = "___"          # PlantVillage style: "Tomato___Late_blight"
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
NEAR_DUPLICATE_HAMMING = 4       # dHash distance treated as the same leaf photo
MIN_IMAGES_PER_CLASS = 10        # classes with fewer images are skipped
MAX_IMAGES_PER_CLASS = None      # e.g. 1500 to cap very large classes (None = all)

# ---------------------------------------------------------------- model
# Options: efficientnet_b0 (best balance), mobilenet_v3_large (fastest), resnet50 (heaviest)
MODEL_NAME = "efficientnet_b0"
PRETRAINED = True
IMAGE_SIZE = 224
DROPOUT = 0.3

# ---------------------------------------------------------------- training
SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 4
EPOCHS_HEAD = 3                  # stage 1: backbone frozen, train new head only
EPOCHS_FINETUNE = 12             # stage 2: whole network fine-tuned
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EARLY_STOPPING_PATIENCE = 4
BALANCE_STRATEGY = "sampler"     # "sampler", "class_weights" or "none"

# ---------------------------------------------------------------- prediction / safety
CONFIDENCE_THRESHOLD = 0.70      # below this -> "unable to confidently identify"
OOD_FEATURE_PERCENTILE = 99.0    # val-set percentile used for the feature-distance cut-off
OOD_ENERGY_PERCENTILE = 99.0     # val-set percentile used for the energy cut-off
                                 # lower them (e.g. 95) to reject more unknown images, at the
                                 # cost of rejecting more genuine leaves
BLUR_THRESHOLD = 40.0            # Laplacian variance below this = too blurry
MIN_IMAGE_SIDE = 64              # pixels
TOP_K = 3

NORMALIZE_MEAN = [0.485, 0.456, 0.406]   # ImageNet statistics
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------- language
# "bn" = Bangla (default), "en" = English. Interface text lives in src/i18n.py,
# disease text in data/disease_information.json. Override with --lang on app.py / predict.py.
LANGUAGE = "bn"

# ---------------------------------------------------------------- chatbot
# "Ask the plant doctor" tab. Picks its engine from environment variables:
#   XAI_API_KEY (or GROK_API_KEY) -> Grok (xAI)      ANTHROPIC_API_KEY -> Claude
#   neither                       -> offline bot that answers from disease_information.json
# Set CHATBOT_PROVIDER=grok|claude|offline to force one; CHATBOT_MODEL overrides the model.
GROK_MODEL = "grok-4.7"                       # see https://docs.x.ai/docs/models for current names
GROK_BASE_URL = "https://api.x.ai/v1"         # any OpenAI-compatible endpoint works (CHATBOT_BASE_URL)
CHATBOT_MODEL = "claude-haiku-5-5"            # used when the engine is Claude
CHATBOT_MAX_TOKENS = 700
CHATBOT_HISTORY_TURNS = 10           # past messages sent with each question
