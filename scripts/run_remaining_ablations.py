import subprocess
import os
import time

from pathlib import Path

PYTHON = "/content/miniconda/envs/centerpoint/bin/python"
REPO = "/content/mmdetection3d"
CHECKPOINT = "/content/checkpoints/centerpoint.pth"

LOG_DIR = Path(
    "/content/drive/MyDrive/lidar_project/experiment_logs"
)

assert Path("/content/drive/MyDrive").exists(), \
    "Mount Google Drive first"

LOG_DIR.mkdir(parents=True, exist_ok=True)

experiments = [
    "E1_75",
    "E1_50",
    "E1_25",
    "E2A_75",
    "E2A_50",
    "E2A_25",
    "E2B_75",
    "E2B_25"
]

env = os.environ.copy()
env["PYTHONPATH"] = REPO

for i, experiment in enumerate(experiments, 1):

    print(f"\n[{i}/{len(experiments)}] Running {experiment}",
          flush=True)

    config = f"/content/ablation_configs/{experiment}.py"
    work_dir = f"/content/work_dirs/{experiment}"

    log_file = LOG_DIR / f"{experiment}.log"

    command = [
        PYTHON,
        "tools/test.py",
        config,
        CHECKPOINT,
        "--work-dir",
        work_dir
    ]

    start = time.perf_counter()

    with open(log_file, "w") as log:

        result = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT
        )

    elapsed = time.perf_counter() - start

    if result.returncode != 0:

        print("FAILED:", experiment)

        print(log_file.read_text()[-4000:])

        break

    print(
        f"Completed {experiment} "
        f"in {elapsed:.2f} seconds",
        flush=True
    )

    for line in log_file.read_text().splitlines():

        if line.startswith(("mAP:", "NDS:")):
            print(line)

print("\nExperiment execution finished.")