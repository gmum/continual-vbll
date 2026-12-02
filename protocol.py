"""Fixed settings of our experiments"""

# Feature dimensions
CODE_DIM = 128
FOURIER_DIM = 128
LINEAR_DIM = CODE_DIM + FOURIER_DIM + 1
QUAD_DIM = CODE_DIM * (CODE_DIM + 1) // 2

# Feature construction
STD_FLOOR = 1e-4
BANDWIDTH_SAMPLE = 1024
BANDWIDTH_SEED = 63001
FOURIER_SEED = 63002

# Posterior and numerical certification
VARIANCE_MIN = 2.0**-14
VARIANCE_MAX = 1.0
KKT_LIMIT = 1e-5
BOUND_TOLERANCE = 1e-12

# Task-0 encoder
ENCODER_EPOCHS = 5
ENCODER_LR = 1e-3
ENCODER_BATCH = 128

# Dataset split and preprocessing
VALIDATION_FRACTION = 0.1
VALIDATION_SEED = 0
FASHION_MEAN = 0.2860
FASHION_STD = 0.3530
FASHION_PAIRS = tuple((2 * task, 2 * task + 1) for task in range(5))
EMNIST_PAIRS = tuple((2 * task, 2 * task + 1) for task in range(13))
DATASETS = ("fashion", "emnist")

# Optimizer settings: intentionally different for linear-only and quadratic fits.
QUADRATIC_SOLVER = dict(
    max_iterations=8000, gtol=1e-8, ftol=0.0,
    max_evaluations=1_000_000, newton_steps=100, conjugate_steps=50)
LINEAR_SOLVER = dict(
    max_iterations=2000, gtol=1e-8, ftol=1e-12,
    max_evaluations=200_000, newton_steps=100, conjugate_steps=2000)
ARMIJO = 1e-4
LINE_SEARCH_STEPS = 40
LOSS_DECREASE = 1e-10
