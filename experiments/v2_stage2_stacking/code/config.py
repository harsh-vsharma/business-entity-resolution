import os

ROOT = os.environ.get("ER_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
DATA_DIR = os.environ.get("ER_DATA_DIR", os.path.join(ROOT, "student_resource", "dataset"))
WORK_DIR = os.environ.get("ER_WORK_DIR", os.path.join(ROOT, "work"))
OUT_DIR = os.environ.get("ER_OUT_DIR", os.path.join(ROOT, "output"))
N_THREADS = int(os.environ.get("ER_THREADS", os.cpu_count() or 8))

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
