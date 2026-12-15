"""Lightweight configuration settings for Smart-Traffic-AI (8GB RAM / CPU-friendly)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MODELS_DIR = PROJECT_ROOT / "models"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "traffic_history.db"

# Local YOLO weights paths (never auto-download at runtime)
CUSTOM_MODEL_PATH = MODELS_DIR / "indian_vehicles.pt"
EMERGENCY_MODEL_PATH = MODELS_DIR / "emergency_vehicles.pt"
ANPR_MODEL_PATH = MODELS_DIR / "license_plate.pt"
HELMET_MODEL_PATH = MODELS_DIR / "helmet.pt"
MODEL_PATH = MODELS_DIR / "yolov8n.pt"
PLATES_DIR = DATA_DIR / "plates"
EVIDENCE_DIR = DATA_DIR / "evidence"
OUTPUTS_DIR = DATA_DIR / "outputs"

# CPU-only inference & low-RAM video processing settings
DEVICE = "cpu"
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
MAX_INFER_WIDTH = 640
MAX_INFER_HEIGHT = 640
FRAME_SKIP = 2
YOLO_TRACK_CONFIDENCE = 0.25
CONFIDENCE_THRESHOLD = 0.32
JPEG_QUALITY = 75

# Virtual counting line (fraction of frame height from top)
COUNT_LINE_RATIO = 0.60

# Unified vehicle categories: Heavy Vehicles, Normal Vehicles, Bikes, Others + Ambulance
VEHICLE_CATEGORIES = (
    "heavy_vehicle",
    "normal_vehicle",
    "bike",
    "other",
    "ambulance",
)

VEHICLE_CATEGORY_LABELS = {
    "heavy_vehicle": "Heavy Vehicles",
    "normal_vehicle": "Normal Vehicles",
    "bike": "Bikes",
    "other": "Others",
    "ambulance": "Ambulances",
}

VEHICLE_BOX_LABELS = {
    "heavy_vehicle": "Heavy",
    "normal_vehicle": "Normal",
    "bike": "Bike",
    "other": "Other",
    "ambulance": "AMBULANCE",
}

CATEGORY_CONFIDENCE_THRESHOLDS = {
    "heavy_vehicle": 0.32,
    "normal_vehicle": 0.32,
    "bike": 0.25,
    "other": 0.25,
    "ambulance": 0.40,
}

# Explicit class-name aliases mapped from model.names into the unified categories
MODEL_LABEL_ALIASES = {
    # Heavy Vehicles
    "bus": "heavy_vehicle",
    "truck": "heavy_vehicle",
    "lorry": "heavy_vehicle",
    "tractor": "heavy_vehicle",
    "trailer": "heavy_vehicle",
    "mini_truck": "heavy_vehicle",
    "minitruck": "heavy_vehicle",
    "tanker": "heavy_vehicle",
    "dumper": "heavy_vehicle",
    "heavy_vehicle": "heavy_vehicle",
    "heavy vehicle": "heavy_vehicle",
    # Normal Vehicles
    "car": "normal_vehicle",
    "sedan": "normal_vehicle",
    "suv": "normal_vehicle",
    "hatchback": "normal_vehicle",
    "van": "normal_vehicle",
    "jeep": "normal_vehicle",
    "taxi": "normal_vehicle",
    "cab": "normal_vehicle",
    "mpv": "normal_vehicle",
    "passenger_car": "normal_vehicle",
    "normal_vehicle": "normal_vehicle",
    "normal vehicle": "normal_vehicle",
    # Bikes
    "motorcycle": "bike",
    "motorbike": "bike",
    "scooter": "bike",
    "two_wheeler": "bike",
    "two-wheeler": "bike",
    "bike": "bike",
    "moped": "bike",
    "scooty": "bike",
    # Others (cycles, three-wheelers, specialty/light utility vehicles)
    "bicycle": "other",
    "cycle": "other",
    "tricycle": "other",
    "auto_rickshaw": "other",
    "auto-rickshaw": "other",
    "autorickshaw": "other",
    "auto rickshaw": "other",
    "auto": "other",
    "rickshaw": "other",
    "three_wheeler": "other",
    "three-wheeler": "other",
    "tuk_tuk": "other",
    "tuktuk": "other",
    "e_rickshaw": "other",
    "e-rickshaw": "other",
    "tempo": "other",
    "cart": "other",
    "train": "other",
    "other": "other",
    "others": "other",
    # Special Category: Ambulance
    "ambulance": "ambulance",
    "emergency_ambulance": "ambulance",
}

# Standard COCO road-transport IDs mapped cleanly to unified categories
VEHICLE_CLASSES = {
    1: "other",
    2: "normal_vehicle",
    3: "bike",
    5: "heavy_vehicle",
    6: "other",
    7: "heavy_vehicle",
}

# Congestion thresholds based on smoothed active vehicles in frame
CONGESTION_LOW_MAX = 5
CONGESTION_MODERATE_MAX = 12
CONGESTION_SMOOTHING_WINDOW = 10

# Memory bounds for tracking & file uploads
STALE_TRACK_MAX_FRAMES = 60
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB chunks
MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024  # 200 MB cap
ALLOWED_VIDEO_EXTENSIONS = {".mp4"}

# Analytics & SQLite history settings
ANALYTICS_LOG_INTERVAL_SECONDS = 2.0
ANALYTICS_MAX_POINTS = 60

# Traffic Congestion Intelligence settings
CONGESTION_STOPPED_SPEED_PX_SEC = 14.0
CONGESTION_SCORE_SMOOTHING_WINDOW = 6
CONGESTION_ALERT_SCORE_THRESHOLD = 45
CONGESTION_RECOVERY_SCORE_THRESHOLD = 35
CONGESTION_EVENT_MIN_SECONDS = 3.0
CONGESTION_EVENTS_MAX_ROWS = 50

# Emergency Vehicle Priority & Ambulance Signage OCR settings
EMERGENCY_CATEGORIES = ("ambulance", "fire_truck", "police_vehicle")
EMERGENCY_CATEGORY_LABELS = {
    "ambulance": "Ambulance",
    "fire_truck": "Fire Truck",
    "police_vehicle": "Police Vehicle",
}
EMERGENCY_LABEL_ALIASES = {
    "ambulance": "ambulance",
    "emergency_ambulance": "ambulance",
    "fire_truck": "fire_truck",
    "fire-truck": "fire_truck",
    "firetruck": "fire_truck",
    "fire truck": "fire_truck",
    "fire_engine": "fire_truck",
    "fire engine": "fire_truck",
    "police": "police_vehicle",
    "police_car": "police_vehicle",
    "police-car": "police_vehicle",
    "police car": "police_vehicle",
    "police_vehicle": "police_vehicle",
    "police vehicle": "police_vehicle",
    "patrol_car": "police_vehicle",
}
EMERGENCY_CONFIDENCE_THRESHOLD = 0.50
EMERGENCY_ALERTS_MAX_ROWS = 50

AMBULANCE_OCR_MIN_BOX_WIDTH = 44
AMBULANCE_OCR_MIN_BOX_HEIGHT = 36
AMBULANCE_OCR_STEP_INTERVAL = 3
AMBULANCE_OCR_COOLDOWN_STEPS = 12
AMBULANCE_OCR_MAX_ATTEMPTS_PER_TRACK = 2
AMBULANCE_OCR_MIN_SCORE = 0.65
AMBULANCE_OCR_MATCH_RATIO = 0.80

# Adaptive Traffic Signal Optimization settings (Simulation Only)
SIGNAL_MIN_GREEN_SEC = 10
SIGNAL_MAX_GREEN_SEC = 45
SIGNAL_YELLOW_SEC = 3
SIGNAL_EMERGENCY_HOLD_SEC = 15
SIGNAL_HISTORY_MAX_ROWS = 50
SIGNAL_VEHICLE_WEIGHTS = {
    "heavy_vehicle": 2.5,
    "normal_vehicle": 1.0,
    "bike": 0.5,
    "other": 0.8,
    "ambulance": 3.0,
}

# Advisory Road Accident & Collision Detection settings
CAMERA_ID = "CAM-01 (Main Intersection)"
ACCIDENT_MIN_PRIOR_SPEED_PX_SEC = 45.0
ACCIDENT_STOPPED_SPEED_PX_SEC = 10.0
ACCIDENT_HEADING_CHANGE_DEG = 60.0
ACCIDENT_COLLISION_IOU_THRESHOLD = 0.18
ACCIDENT_PERSIST_SECONDS = 1.0
ACCIDENT_CONFIDENCE_THRESHOLD = 0.60
ACCIDENT_EVENTS_MAX_ROWS = 50

# Automatic Number Plate Recognition (Indian ANPR) settings
ANPR_MIN_BOX_WIDTH = 56
ANPR_MIN_BOX_HEIGHT = 40
ANPR_STEP_INTERVAL = 2
ANPR_COOLDOWN_STEPS = 8
ANPR_MAX_ATTEMPTS_PER_TRACK = 6
ANPR_MAX_CANDIDATES_PER_STEP = 2
ANPR_OCR_MIN_SCORE = 0.72
ANPR_PLATE_MODEL_CONF = 0.28
ANPR_PLATE_MODEL_IMGSZ = 320
ANPR_MIN_SHARPNESS_VAR = 25.0
ANPR_MIN_CROP_UPSCALE_W = 260
ANPR_MIN_CROP_UPSCALE_H = 90
ANPR_UNREADABLE_LABEL = "Unreadable"
ANPR_STATUSES = ("Recognized", "Unreadable")
ANPR_RECORDS_MAX_ROWS = 100
VALID_INDIAN_STATE_CODES = frozenset(
    {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TG", "TN", "TR", "TS", "UA", "UK", "UP", "WB",
    }
)

# Traffic Violation Detection settings (Advisory Only)
VIOLATION_TYPES = ("helmet", "triple_riding", "red_light", "wrong_way")
VIOLATION_TYPE_LABELS = {
    "helmet": "Helmet Violation",
    "triple_riding": "Triple Riding",
    "red_light": "Red Light / Stop Line",
    "wrong_way": "Wrong-Way Driving",
}
HELMET_LABEL_ALIASES = {
    "helmet": "with_helmet",
    "with_helmet": "with_helmet",
    "with-helmet": "with_helmet",
    "with helmet": "with_helmet",
    "no_helmet": "without_helmet",
    "no-helmet": "without_helmet",
    "no helmet": "without_helmet",
    "without_helmet": "without_helmet",
    "without-helmet": "without_helmet",
    "without helmet": "without_helmet",
}
HELMET_CONFIDENCE_THRESHOLD = 0.58
HELMET_MODEL_IMGSZ = 320
HELMET_MIN_HEAD_PX = 24
HELMET_PERSIST_FRAMES = 2
TRIPLE_RIDING_MIN_RIDERS = 3
TRIPLE_RIDING_PERSIST_FRAMES = 3
DEFAULT_STOP_LINE_ENABLED = False
DEFAULT_STOP_LINE_RATIO = 0.65
VIOLATIONS_MAX_ROWS = 100

# Wrong-Way Lane Direction Tracking settings (Disabled until configured)
WRONG_WAY_LAYOUTS = ("single_one_way", "split_vertical")
WRONG_WAY_DIRECTIONS = ("up", "down", "left", "right")
DEFAULT_WRONG_WAY_ENABLED = False
DEFAULT_WRONG_WAY_LAYOUT = "split_vertical"
DEFAULT_WRONG_WAY_PRIMARY_DIR = "down"
DEFAULT_WRONG_WAY_SECONDARY_DIR = "up"
DEFAULT_WRONG_WAY_SPLIT_RATIO = 0.50
WRONG_WAY_MIN_TRACK_UPDATES = 4
WRONG_WAY_MIN_DISPLACEMENT_PX = 28.0
WRONG_WAY_MIN_STEP_DISPLACEMENT_PX = 10.0
WRONG_WAY_OPPOSITE_COS_MAX = -0.55
WRONG_WAY_PERSIST_FRAMES = 3
VEHICLE_TRACKS_MAX_ROWS = 100
