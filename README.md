Assistive Voice Cloning for Speech-Impaired Patients
Python + Node project for evaluating dysarthric voice cloning (TORGO dataset) with standardized audio preprocessing and automated intelligibility/similarity metrics.

Prerequisites
Python 3.11 (tested on Windows 11, Python 3.11.9)

RAM: Loading XTTS-v2 on CPU requires ~4–5 GB of free RAM. Close heavy browser tabs if you hit DefaultCPUAllocator: not enough memory (or enable a Windows pagefile on a secondary drive).

FFmpeg: Not required for the current XTTS + metrics workflow on Windows (audio_io.py, metrics.py, and xtts_engine.py use soundfile and faster-whisper natively).

Setup (Windows PowerShell)
# 1. Create and activate a Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Install PyTorch (CPU) and prebuilt webrtcvad wheels (needed before resemblyzer)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install webrtcvad-wheels

# 3. Install base + Engine A (XTTS-v2) dependencies
pip install -r requirements-base.txt
pip install -r requirements-xtts.txt
(For an exact match to the verified working environment, use requirements-xtts.lock.txt. Engine B / requirements-modular.txt is currently on hold—install it in a separate venv when needed.)

# Redirecting Model Cache (Recommended)
XTTS-v2 (~1.88 GB) and Whisper base.en (~145 MB) download automatically on first run. To keep them off your C: drive, set persistent cache paths before running any scripts:

setx TTS_HOME "D:\model_cache\tts"
setx HF_HOME "D:\model_cache\huggingface"
(Restart your terminal after running setx, or set $env:TTS_HOME and $env:HF_HOME in the current session.)

# Audio Data Setup
Raw TORGO recordings are excluded from Git. Place .wav clips in data/torgo_raw/ using the <SPEAKER>_<id>.wav naming convention (e.g., M03_01.wav, MC01_01.wav), keeping the microphone type consistent across speakers (e.g., wav_headMic).

# Running the Project
1. Run Unit Tests
python -m pytest tests
All 24 tests (test_engine_switching.py, test_metrics.py, test_standardize.py) should pass.

2. Interactive Demo CLI
Standardizes reference clips (mono, 22,050 Hz, DC-removed, peak-normalized to -1 dBFS), loads XTTS-v2 once, and synthesizes sentences interactively:

python demo.py M03                  # uses all data/torgo_raw/M03_*.wav clips
python demo.py control_sample.wav   # or pass specific .wav file(s)
Inside the prompt, type /switch MC01 to swap speaker profiles without reloading the model, or q to quit.

Note on speed: CPU synthesis runs offline and is slower than real-time on long sentences (~3–5 s for short phrases, ~25–65 s for full sentences). Full multi-speaker experiment sweeps should be run on GPU (e.g., Kaggle T4).

3. Evaluate a Synthesized Clip (WER + Speaker Similarity)
Always pass the original, unprocessed TORGO clips to --ref-wav:

$refs = (Get-ChildItem data\torgo_raw\M03_*.wav).FullName
python -m python_service.evaluation.metrics `
  --wav data\synthesized\demo_M03_01.wav `
  --text "Hello, this is a test of the assistive voice cloning system." `
  --ref-wav $refs `
  --csv results\eval.csv
# Switching Engines
Engine A = xtts, Engine B = modular (on hold).

$env:VC_ENGINE = "xtts"
from python_service.cloning import get_engine
engine = get_engine("xtts")