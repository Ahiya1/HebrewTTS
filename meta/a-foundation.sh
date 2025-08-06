#!/bin/bash
# Agent A Foundation Script

# Context window check
echo "=== CONTEXT USAGE CHECK ==="
echo "Estimated tokens: 50,000/150,000"

# Create project structure
mkdir -p hebrew-tts-minimal
cd hebrew-tts-minimal

# Create directory structure
mkdir -p data/{raw,processed,manifests}
mkdir -p models/{configs,checkpoints,scripts}
mkdir -p src/{preprocessing,training,inference}
mkdir -p deployment/{docker,railway}
mkdir -p tests
mkdir -p logs

# Create Python requirements files
cat > requirements-base.txt << 'EOF'
torch==2.1.0
torchaudio==2.1.0
numpy==1.24.3
librosa==0.10.1
soundfile==0.12.1
pydub==0.25.1
requests==2.31.0
tqdm==4.66.1
pandas==2.1.3
EOF

cat > requirements-dev.txt << 'EOF'
-r requirements-base.txt
pytest==7.4.3
black==23.11.0
flake8==6.1.0
jupyter==1.0.0
matplotlib==3.8.2
EOF

cat > requirements-railway.txt << 'EOF'
-r requirements-base.txt
fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
EOF

# Create configuration base
cat > src/config.py << 'EOF'
"""Configuration for Hebrew TTS on minimal compute"""
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Railway constraints
MAX_MEMORY_GB = 0.5  # 512MB on free tier
MAX_STORAGE_GB = 1.0  # 1GB persistent storage
CPU_CORES = 1  # Single core on Railway

# Audio settings
SAMPLE_RATE = 24000  # Fish Speech standard
MAX_DURATION = 10.0  # seconds per clip
MIN_DURATION = 0.5

# Hebrew specific
HEBREW_CHARS = set(chr(i) for i in range(0x0590, 0x05FF))
NIKUD_CHARS = set(chr(i) for i in range(0x05B0, 0x05C7))

# Model selection
TTS_MODEL = os.getenv("TTS_MODEL", "fish-speech")  # or "cosyvoice"
USE_LORA = True  # Always use LoRA for memory efficiency
EOF

# Create Docker base for Railway
cat > deployment/docker/Dockerfile.base << 'EOF'
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements-railway.txt .
RUN pip install --no-cache-dir -r requirements-railway.txt

# Set Railway environment
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

COPY . .

CMD ["python", "-m", "src.main"]
EOF

# Create basic Hebrew text utilities
cat > src/preprocessing/hebrew_utils.py << 'EOF'
"""Hebrew text processing utilities"""

def detect_nikud(text: str) -> bool:
    """Check if text contains Hebrew diacritical marks"""
    NIKUD_CHARS = set(chr(i) for i in range(0x05B0, 0x05C7))
    return any(c in NIKUD_CHARS for c in text)

def calculate_hebrew_ratio(text: str) -> float:
    """Calculate ratio of Hebrew characters in text"""
    HEBREW_CHARS = set(chr(i) for i in range(0x0590, 0x05FF))
    if not text:
        return 0.0
    hebrew_count = sum(1 for c in text if c in HEBREW_CHARS)
    return hebrew_count / len(text)

def is_valid_hebrew_sample(text: str, min_ratio: float = 0.5) -> bool:
    """Validate if text is primarily Hebrew"""
    return calculate_hebrew_ratio(text) >= min_ratio
EOF

# Create Railway deployment config
cat > railway.toml << 'EOF'
[build]
builder = "dockerfile"
dockerfilePath = "deployment/docker/Dockerfile.base"

[deploy]
startCommand = "python -m src.main"
healthcheckPath = "/health"
restartPolicyType = "never"

[environment]
TTS_MODEL = "fish-speech"
MAX_WORKERS = "1"
EOF

# Create test structure
cat > tests/test_hebrew_utils.py << 'EOF'
"""Tests for Hebrew utilities"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.hebrew_utils import detect_nikud, calculate_hebrew_ratio

def test_detect_nikud():
    assert detect_nikud("שָׁלוֹם") == True
    assert detect_nikud("שלום") == False
    
def test_hebrew_ratio():
    assert calculate_hebrew_ratio("שלום") > 0.9
    assert calculate_hebrew_ratio("Hello שלום") < 0.5
EOF

# Create README
cat > README.md << 'EOF'
# Hebrew TTS on Minimal Compute

Building a production-ready Hebrew Text-to-Speech model optimized for Railway deployment.

## Architecture
- Data Pipeline: SASPEECH dataset processing
- Model: Fish Speech with LoRA fine-tuning
- Deployment: Railway with Docker

## Quick Start
```bash
pip install -r requirements-dev.txt
python -m pytest tests/