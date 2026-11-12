"""All settings in one place. Everything here is frozen with the image; env vars override."""
import os
import tempfile
from pathlib import Path

# OPENAI_BASE_URL and OPENAI_API_KEY are read by the OpenAI SDK itself.
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "")
TIME_BUDGET_S = float(os.environ.get("TIME_BUDGET_S", 3600))  # whole run, all parts (hard limit 1 h; pipeline keeps 5 % reserve)
MAX_CODER_ROUNDS = int(os.environ.get("MAX_CODER_ROUNDS", 3))  # loop A: crash / params off
MAX_EYES_ROUNDS = int(os.environ.get("MAX_EYES_ROUNDS", 2))  # loop B: visual issues
CODER_MAX_CHAINS = int(os.environ.get("CODER_MAX_CHAINS", 6))  # attempts from scratch per part, while time is left
STAGED = os.environ.get("STAGED", "0") == "1"  # coder builds hull, bores, cuts, edges in turn instead of loops A/B
MAX_STAGE_ROUNDS = int(os.environ.get("MAX_STAGE_ROUNDS", 8))  # coder calls per part with STAGED=1
SCRIPT_TIMEOUT_S = 60 # one generated CadQuery script
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", 240))  # one LLM call; raise it with THINKING=1
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 8192))  # reply length cap per call
THINKING = os.environ.get("THINKING", "0") == "1"  # model reasoning for the coder only; slow, off by default
CODER_IMAGES = os.environ.get("CODER_IMAGES", "1") == "1"  # the coder sees the 8 views too; 0 = text only, to compare
MIN_STEP_S = 20 # do not start another LLM round with less time left for the part
IMAGE_PX = 768  # longest side of images sent to the VLM
WORK_DIR = Path(tempfile.gettempdir()) / "sphere"  # candidates and logs; only final .stp go to the output dir
# per part the model's best solid, its script and a picture, also when another solid is the output;
# not set = "<output dir>_model" beside the output dir, or WORK_DIR/model where that cannot be written
MODEL_OUT_DIR = os.environ.get("MODEL_OUT_DIR", "")
AGENT_LOG = os.environ.get("AGENT_LOG", "1") == "1"  # every model call -> <WORK_DIR>/<part>/agents.jsonl
