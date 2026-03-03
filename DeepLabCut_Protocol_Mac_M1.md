# DeepLabCut on Apple M1 Mac — Complete Protocol
**For: Rodent Pupil Tracking | CPU-only | No GUI required for analysis**

---

## PART 1 — One-Time Setup (Already Done ✅)

> Do this only once. Your environment is already set up.

### Step 1: Verify Conda is ARM64-native
```bash
conda info | grep platform
# Should show: platform : osx-arm64
```

### Step 2: Create the DLC conda environment
```bash
conda create -n dlc python=3.10 -y
conda activate dlc
```

### Step 3: Install pytables via conda (avoids build errors)
```bash
conda install -c conda-forge pytables -y
```

### Step 4: Install TensorFlow for Apple Silicon (CPU only)
```bash
pip install tensorflow-macos==2.12.0
```

### Step 5: Install DeepLabCut and all dependencies
```bash
pip install deeplabcut --no-deps

pip install dlclibrary filterpy "ruamel.yaml>=0.15.0" imgaug imageio-ffmpeg \
  "numba>=0.54" "matplotlib>=3.3,!=3.7.0,!=3.7.1,<3.9" networkx pandas \
  scikit-image scikit-learn statsmodels torch tqdm pyyaml "Pillow>=7.1" \
  tensorpack tf_slim
```

### Step 6: Pin numpy to the correct version
```bash
pip install "numpy==1.23.5"
```

### Step 7: Install napari + napari-deeplabcut (for GUI labeling)
```bash
pip install napari-deeplabcut
pip install PyQt6
pip install "numpy==1.23.5"   # pin again after napari installs
```

### Step 8: Verify everything works
```bash
python -c "
import numpy as np
import tables
import deeplabcut
print('numpy:', np.__version__)
print('tables:', tables.__version__)
print('DLC:', deeplabcut.__version__)
"
```
**Expected output:**
```
numpy: 1.23.5
tables: 3.10.1
DLC: 2.3.11
```

---

## PART 2 — Every Time You Open Terminal

> Do this at the start of every session before running any DLC code.

```bash
# 1. Activate your DLC environment
conda activate dlc

# 2. Pin numpy (other packages keep upgrading it — this is necessary!)
pip install "numpy==1.23.5" -q

# 3. Verify (optional but recommended)
python -c "import deeplabcut; print('DLC ready:', deeplabcut.__version__)"
```

---

## PART 3 — Full Workflow: New Project from Scratch

### 3.1 — Create a New Project

Edit the paths and names below, then run:

```bash
python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = deeplabcut.create_new_project(
    'your-project-name',         # e.g. 'pupil-tracking'
    'your-name',                 # e.g. 'yici'
    ['/path/to/your/video.avi'], # list of video file paths
    working_directory='/Users/yicizhang/Desktop',
    copy_videos=True
)
print("Config path:", config_path)
EOF
```

📁 This creates a folder on your Desktop:
```
your-project-name-yourname-YYYY-MM-DD/
├── config.yaml          ← edit this first!
├── videos/
├── labeled-data/
└── training-datasets/
```

### 3.2 — Edit config.yaml

Open the config file:
```bash
open /Users/yicizhang/Desktop/your-project-YYYY-MM-DD/config.yaml
```

Change these fields:
```yaml
bodyparts:
- pupil_top
- pupil_bottom
- pupil_left
- pupil_right

skeleton:
- - pupil_top
  - pupil_bottom
- - pupil_left
  - pupil_right

numframes2pick: 20
```

### 3.3 — Extract Frames for Labeling

```bash
python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = '/path/to/your/config.yaml'

deeplabcut.extract_frames(
    config_path,
    mode='automatic',
    algo='kmeans',
    userfeedback=False
)
print("Frames extracted!")
EOF
```

### 3.4 — Label Frames (GUI)

```bash
# Launch napari
napari
```

Inside napari:
1. **File → Open Folder** → navigate to `labeled-data/your-video-name/`
2. When asked for reader → choose **napari DeepLabCut**
3. **Plugins → napari-deeplabcut → Keypoint controls**
4. **File → Open File(s)** → select your `config.yaml`
5. Click each keypoint name on the right panel, then click on the image to place it
6. Use the slider at the bottom to move between frames
7. Press **Ctrl+S** to save when done

### 3.5 — Create Training Dataset

```bash
python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = '/path/to/your/config.yaml'
deeplabcut.create_training_dataset(config_path)
print("Training dataset ready!")
EOF
```

### 3.6 — Train the Network

⚠️ This takes **3–8 hours on CPU**. Do not close the terminal. Prevent Mac from sleeping.

```bash
python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = '/path/to/your/config.yaml'

deeplabcut.train_network(
    config_path,
    maxiters=50000,    # increase for better accuracy (e.g. 100000)
    displayiters=1000, # prints loss every 1000 steps
    saveiters=10000    # saves checkpoint every 10000 steps
)
print("Training done!")
EOF
```

Watch for the loss to decrease — this means the model is learning:
```
iteration: 1000  loss: 0.025
iteration: 10000 loss: 0.008
iteration: 50000 loss: 0.003  ← good!
```

### 3.7 — Evaluate + Analyze Videos

```bash
python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = '/path/to/your/config.yaml'
videos = ['/path/to/your/video.avi']

# Evaluate accuracy
deeplabcut.evaluate_network(config_path, plotting=False)

# Analyze video → produces a CSV with coordinates
deeplabcut.analyze_videos(
    config_path,
    videos,
    videotype='.avi',
    save_as_csv=True
)

# Create labeled video to visually check tracking
deeplabcut.create_labeled_video(config_path, videos, videotype='.avi')

print("Analysis done!")
EOF
```

---

## PART 4 — Analyzing MORE Videos (Existing Trained Model)

> Next time you have new videos, skip the labeling and training steps. Just do this:

```bash
conda activate dlc
pip install "numpy==1.23.5" -q

python << 'EOF'
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import deeplabcut

config_path = '/Users/yicizhang/Desktop/pupil-tracking-yici-2026-03-01/config.yaml'

# Add new video paths here
new_videos = [
    '/path/to/new_video1.avi',
    '/path/to/new_video2.avi',
]

deeplabcut.analyze_videos(
    config_path,
    new_videos,
    videotype='.avi',
    save_as_csv=True
)
print("Done!")
EOF
```

---

## PART 5 — Export Pupil Diameter Data

### 5.1 — Plot pupil diameter over time

```bash
python << 'EOF'
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob

csv_files = glob.glob('/path/to/videos/folder/*.csv')
df = pd.read_csv(csv_files[0], header=[1,2], index_col=0)

top_y    = df['pupil_top']['y'].values
bottom_y = df['pupil_bottom']['y'].values
left_x   = df['pupil_left']['x'].values
right_x  = df['pupil_right']['x'].values

vertical_diameter   = np.abs(bottom_y - top_y)
horizontal_diameter = np.abs(right_x - left_x)
avg_diameter        = (vertical_diameter + horizontal_diameter) / 2

fps  = 30
time = np.arange(len(avg_diameter)) / fps

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
axes[0].plot(time, vertical_diameter,   color='steelblue', linewidth=0.8)
axes[0].set_ylabel('Vertical Diameter (px)')
axes[1].plot(time, horizontal_diameter, color='coral',     linewidth=0.8)
axes[1].set_ylabel('Horizontal Diameter (px)')
axes[2].plot(time, avg_diameter,        color='purple',    linewidth=0.8)
axes[2].set_ylabel('Average Diameter (px)')
axes[2].set_xlabel('Time (seconds)')
plt.tight_layout()
plt.savefig('/Users/yicizhang/Desktop/pupil_dynamics.png', dpi=150)
plt.show()
EOF
```

### 5.2 — Export clean CSV with timestamps + diameter + confidence

```bash
python << 'EOF'
import pandas as pd
import numpy as np
import glob

csv_files = glob.glob('/path/to/videos/folder/*.csv')
df = pd.read_csv(csv_files[0], header=[1,2], index_col=0)

top_y    = df['pupil_top']['y'].values
bottom_y = df['pupil_bottom']['y'].values
left_x   = df['pupil_left']['x'].values
right_x  = df['pupil_right']['x'].values

vertical_diameter   = np.abs(bottom_y - top_y)
horizontal_diameter = np.abs(right_x - left_x)
avg_diameter        = (vertical_diameter + horizontal_diameter) / 2

avg_confidence = (df['pupil_top']['likelihood'].values +
                  df['pupil_bottom']['likelihood'].values +
                  df['pupil_left']['likelihood'].values +
                  df['pupil_right']['likelihood'].values) / 4

fps = 30
n   = len(avg_diameter)

out = pd.DataFrame({
    'frame':                  np.arange(n),
    'time_seconds':           np.arange(n) / fps,
    'vertical_diameter_px':   vertical_diameter,
    'horizontal_diameter_px': horizontal_diameter,
    'avg_diameter_px':        avg_diameter,
    'avg_confidence':         avg_confidence,
})
out.to_csv('/Users/yicizhang/Desktop/pupil_diameter_timeseries.csv', index=False)
print("Saved!")
EOF
```

---

## Quick Reference Cheatsheet

| Task | Command |
|---|---|
| Activate DLC | `conda activate dlc` |
| Fix numpy (run every session) | `pip install "numpy==1.23.5" -q` |
| Open labeling GUI | `napari` |
| Analyze new video | `deeplabcut.analyze_videos(config, [video], save_as_csv=True)` |
| Check DLC works | `python -c "import deeplabcut; print(deeplabcut.__version__)"` |

---

## Important Notes

- **Always** run `pip install "numpy==1.23.5" -q` at the start of every session — other packages keep upgrading numpy and break DLC
- **Never** close the terminal during training
- **Prevent Mac from sleeping** during training (System Settings → Battery)
- Your trained model lives in: `pupil-tracking-yici-2026-03-01/dlc-models/`
- Your config lives in: `pupil-tracking-yici-2026-03-01/config.yaml`
- Keep the project folder safe — it contains your labels and trained model!
