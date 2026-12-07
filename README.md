# Medical Image Analysis

One-on-one lectures in PyTorch and medical imaging, building up to a drift monitor for chest X-ray models
based on Microsoft's [MedImaging-ModelDriftMonitoring](https://github.com/microsoft/MedImaging-ModelDriftMonitoring)
(CheXstray).

**Contents**

1. [Lectures](#lectures)
2. [Folder structure](#folder-structure)
3. [Installation guide](#installation-guide)
4. [Live Share](#live-share)
5. [Lecture routine](#lecture-routine)
6. [Troubleshooting](#troubleshooting)

---

## Lectures

| # | Notebook | Topics |
|---|----------|--------|
| 1 | `lecture_01_python_tensors_regression.ipynb` | Python warm-up, tensors, autograd, linear regression, domain shift |
| 2 | `lecture_02_pytorch_fundamentals.ipynb` | Tensors in depth: creation, datatypes, operations, matrix multiplication |
| 3 | `lecture_03_pytorch_workflow.ipynb` | Reshaping, indexing, NumPy, GPUs, the PyTorch training workflow |
| 4 | `lecture_04_chestmnist_data.ipynb` | ChestMNIST: looking at the data, `Dataset` and `DataLoader` |
| 5 | `lecture_05_loss_and_training.ipynb` | Multi-label outputs, binary cross-entropy, the training loop |
| 6 | `lecture_06_auroc_and_scaling.ipynb` | AUROC, a reusable `fit()`/`evaluate()` recipe, CNN, pretrained DenseNet-121 |

---

## Folder structure

```
MedicalAnalysis/
│
├── lectures/                         ◆ in git
│   ├── lecture_01/
│   │   └── lecture_01_….ipynb        ◆ lecture notebook
│   ├── …
│   └── lecture_07/                   (from lecture 7 on)
│       ├── lecture_07_….ipynb        ◆ lecture notebook
│       ├── teacher.py                  live implementation by the teacher
│       ├── student.py                  live implementation by the student
│       └── snippets.py                 code shared during the lecture
│
├── assignments/                      ◆ in git: homework
│
├── utils/                              shared helpers, importable from any lecture folder
│   ├── data_loader.py                  load_images, ChestXrayDataset, make_loaders
│   ├── preprocessing.py                simulated drift: darker, low_contrast, noisy, flipped, patient_mix
│   ├── metrics.py                      mean_auroc, ecdf, ks_statistic, chi2_statistic
│   └── plotting.py                     show_grid, plot_distributions, plot_ecdfs
│
├── data/
│   ├── source/                         training-distribution data (chestmnist.npz)
│   └── target/                         shifted or new data for drift experiments
│
├── outputs/
│   ├── figures/
│   └── results/
│
├── .vscode/settings.json               VS Code: repo root on the Python path, notebook root
├── .vsls.json                          Live Share: which files are never shared
├── .gitignore                          git: which files are never committed
├── requirements.txt                    Python packages
└── README.md                         ◆ in git
```

**◆ = tracked in git.** Everything else stays on each computer.

What goes where:

```mermaid
flowchart LR
    subgraph GIT["GitHub (shared through git)"]
        L["lectures/**/*.ipynb"]
        A["assignments/"]
        R["README.md, requirements.txt, .gitignore"]
    end
    subgraph LS["Live Share only (seen during a lecture, never committed)"]
        T["teacher.py / student.py / snippets.py"]
        U["utils/"]
        O["outputs/"]
    end
    subgraph LOCAL["Never leaves the computer"]
        D["data/ (datasets)"]
        W["model weights (*.pt, *.pth)"]
        E[".env, credentials"]
        V["Python environment"]
    end
```

The rules live in two files:

| File | Controls | Rule |
|------|----------|------|
| `.gitignore` | what git commits | Whitelist: only `lectures/*/*.ipynb`, `assignments/`, `README.md`, `requirements.txt`, `.gitignore` |
| `.vsls.json` | what Live Share guests can open | `data/`, `*.npz`, `*.pt`, `*.pth`, `.env`, `.venv/` and `tutor_*.ipynb` are excluded |

Imports from `utils` work from anywhere in the repo, because each notebook walks up from its own folder to the
folder that contains `requirements.txt`:

```python
from utils.metrics import ks_statistic       # works in lectures/lecture_07/, assignments/, ...
```

---

## Installation guide

Do this once per computer. Steps 1 to 4 install tools; steps 5 to 7 set up this project.

```mermaid
flowchart LR
    A[1 Git] --> B[2 Miniconda] --> C[3 VS Code + extensions] --> D[4 GitHub account]
    D --> E[5 Clone repo] --> F[6 conda env + packages] --> G[7 Select kernel]
```

### 1. Git

- **Windows:** download from [git-scm.com/download/win](https://git-scm.com/download/win) and keep the default options.
- **macOS:** run `xcode-select --install` in Terminal, or `brew install git`.

Check: `git --version`

Set the name and email used for commits (same email as the GitHub account):

```bash
git config --global user.name "First Last"
git config --global user.email "name@example.com"
```

### 2. Miniconda

Download the installer from [docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html).

- **Windows:** "Just Me", default folder. Afterwards use the **Anaconda Prompt** from the Start menu for conda commands.
- **macOS:** pick the Apple Silicon (arm64) or Intel installer to match the Mac.

Check: `conda --version`

### 3. VS Code and extensions

Download from [code.visualstudio.com](https://code.visualstudio.com/), then install these extensions
(Extensions panel, `Ctrl+Shift+X` / `Cmd+Shift+X`):

| Extension | Publisher | Why |
|-----------|-----------|-----|
| Python | Microsoft | Python support, environment picker |
| Jupyter | Microsoft | Run `.ipynb` notebooks inside VS Code |
| Live Share | Microsoft | Share the editor during lectures |

### 4. GitHub account

Create one at [github.com](https://github.com) and send the username to the course owner to get access to the
repository. The first `git clone` or `git push` opens a browser window to sign in.

### 5. Clone the repository

Pick a folder for the course, then:

```bash
git clone <repo-url> MedicalAnalysis
cd MedicalAnalysis
```

### 6. Create the conda environment

In the Anaconda Prompt (Windows) or Terminal (macOS/Linux), from inside `MedicalAnalysis`:

```bash
conda create -n medanalysis python=3.11 -y
conda activate medanalysis
```

Install PyTorch first, so the GPU build is used where there is one:

```bash
# NVIDIA GPU (Windows/Linux): pick the CUDA version for the installed driver at
# https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# No NVIDIA GPU, or macOS (Apple Silicon uses the "mps" device automatically):
pip install torch torchvision
```

Then everything else:

```bash
pip install -r requirements.txt
```

Check that PyTorch works (`True` on an NVIDIA machine; `False` is expected on CPU and macOS):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Notes:

- conda keeps environments in its own folder (for example `C:\Users\<name>\miniconda3\envs\medanalysis`),
  outside the repo and outside OneDrive, so nothing large is synced or committed.
- The notebooks work on Python 3.10 and newer. Google Colab runs 3.12.
- Update packages later: `conda activate medanalysis`, then `pip install -U -r requirements.txt`.
- Start over: `conda env remove -n medanalysis`, then repeat this step.

### 7. Open the project in VS Code

1. **File > Open Folder** and choose `MedicalAnalysis` (the folder itself, not a lecture folder).
2. Open any notebook, click **Select Kernel** (top right) > **Python Environments** > **medanalysis**.
   If `medanalysis` is not listed, run `conda activate medanalysis` once in a terminal and reload the window
   (`Ctrl+Shift+P` > *Developer: Reload Window*).
3. Run the first cell. From lecture 4 on it downloads ChestMNIST (about 80 MB) into `data/source/` the first time.
   On Google Colab the notebooks use `/content/data` instead.

---

## Live Share

During a lecture both computers run their own code. Each side **hosts a read-only session** and **joins the other
as a guest**, so both can see each other's files and terminals, but nobody can type into or run anything on the
other computer.

```mermaid
flowchart LR
    subgraph T["Teacher's computer"]
        T1["VS Code window 1<br/>hosts read-only session"]
        T2["VS Code window 2<br/>guest in student's session"]
    end
    subgraph S["Student's computer"]
        S1["VS Code window 1<br/>hosts read-only session"]
        S2["VS Code window 2<br/>guest in teacher's session"]
    end
    T1 -- "link (view only)" --> S2
    S1 -- "link (view only)" --> T2
```

### Hosting a read-only session

1. Open the `MedicalAnalysis` folder in VS Code.
2. Click **Live Share** in the status bar (bottom left), or `Ctrl+Shift+P` > *Live Share: Start Read-Only
   Collaboration Session*. Sign in with GitHub or Microsoft the first time.
3. The invite link is copied to the clipboard. Send it over chat.
4. To share a terminal: Live Share panel > **Shared Terminals** > share as **Read-only**.

### Joining the other session

1. **File > New Window** (a second VS Code window, so the own project stays open in the first).
2. `Ctrl+Shift+P` > *Live Share: Join Collaboration Session* > paste the link.
3. The other computer's files appear in this window. Clicking into a file follows the host's cursor;
   the **Follow** button in the Live Share panel turns that on or off.

### What a guest can and cannot see

| Visible | Hidden (by `.vsls.json`) |
|---------|--------------------------|
| Notebooks, `.py` files, `utils/`, `outputs/` | `data/`, `*.npz` datasets |
| Shared terminals (read-only) | Model weights `*.pt`, `*.pth` |
| | `.env`, credentials, `.venv/` |
| | `tutor_*.ipynb` |

Live Share ignores `.gitignore` on purpose (`"gitignore": "none"` in `.vsls.json`), so live-coding files that are
not in git are still visible during a lecture.

---

## Lecture routine

```mermaid
flowchart LR
    A["Before<br/>git pull"] --> B["During<br/>Live Share both ways<br/>code in own file"] --> C["After<br/>commit + push<br/>assignment"]
```

1. **Before:** `git pull` to get the new lecture notebook.
2. **During:** start both Live Share sessions (above). Shared code goes into `snippets.py`, then gets copied
   into `student.py` or `teacher.py`.
3. **After:** commit and push the assignment:

```bash
git add assignments/
git commit -m "Lecture 7 assignment"
git push
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'medmnist'` (or `torch`) | The notebook is on the wrong kernel. **Select Kernel** > **medanalysis**. |
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | The CPU build got installed. `pip uninstall torch torchvision`, then reinstall with the CUDA `--index-url` from step 6. |
| `StopIteration` in the first cell | VS Code opened a subfolder. Open the `MedicalAnalysis` folder itself, so `requirements.txt` can be found. |
| `SyntaxError: f-string: unmatched '['` | Same quote type used inside an f-string, which needs Python 3.12. Use the other quote: `f"{d['key']}"`. |
| ChestMNIST download fails | Download `chestmnist.npz` from [zenodo.org/records/10519652](https://zenodo.org/records/10519652) and put it in `data/source/`. |
| `conda` not recognised (Windows) | Use the **Anaconda Prompt**, or run `conda init powershell` once and reopen the terminal. |
| Live Share guest cannot see a file | It is excluded in `.vsls.json` (data, weights, credentials), which is intended. |
