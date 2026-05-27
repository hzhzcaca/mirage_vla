# Data and model download guide

Complete inventory of what to download to actually train MIRAGE-VLA, by stage.

> All disk sizes verified May 2026. Sources:
> - PaliGemma: https://huggingface.co/google/paligemma-3b-pt-224
> - Open X-Embodiment: https://github.com/google-deepmind/open_x_embodiment (gs://gresearch/robotics)
> - LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
> - CALVIN: https://github.com/mees/calvin  + http://calvin.cs.uni-freiburg.de
> - DROID: https://droid-dataset.github.io  (gs://gresearch/robotics/droid)
> - SimplerEnv: https://github.com/simpler-env/SimplerEnv

---

## 1. Recommended sizing

| Profile | Disk | What you can do |
|---|---|---|
| **MINIMAL** (~30 GB) | PaliGemma + LIBERO + DROID-100 + viola | run the full pipeline end-to-end on toy data for debugging |
| **PAPER-GRADE** (~2.2 TB) | + Bridge + Fractal + TacoPlay + Berkeley-UR5 + Stanford-Hydra + Jaco | reproduce LIBERO/CALVIN results in Tables 1-2 of the paper |
| **FULL OPENVLA** (~5 TB) | + DROID full + Kuka + iamlab + austin_* + all OXE | matches the OpenVLA / π0 pretraining corpus exactly |

For a fresh checkout we recommend MINIMAL first to validate everything runs.

---

## 2. Master inventory

### Models (Hugging Face, gated)

| Repo | Used by | Size | Auth |
|---|---|---|---|
| `google/paligemma-3b-pt-224` | Stage 2/3 — main VLM backbone | 6 GB | accept license on HF |
| `google/paligemma2-3b-pt-224` | Stage 2/3 — drop-in upgrade (slightly better) | 6 GB | accept license |
| `facebook/dinov2-small` | Stage 1 — alternative frozen vision encoder | 90 MB | open |
| `facebook/dinov2-base`  | Stage 1 — better quality (use if you have GPU mem) | 350 MB | open |

```bash
huggingface-cli login                    # paste read token
export HF_HOME=/data/hf-cache            # avoid root-disk fill
huggingface-cli download google/paligemma-3b-pt-224 \
    --local-dir $HF_HOME/paligemma-3b-pt-224 --local-dir-use-symlinks False
```

### Open X-Embodiment (Stage 1)

All from anonymous GCS bucket `gs://gresearch/robotics/`. No GCP account needed.

| Dataset | Size | Robot | Used in `default_pretraining_mix` |
|---|---|---|---|
| `bridge_dataset` | 387 GB | WidowX | ✓ (weight 2.0) |
| `fractal20220817_data` (RT-1) | 110 GB | Everyday Robot | ✓ (weight 2.5) |
| `taco_play` | 47 GB | Franka | ✓ (weight 1.0) |
| `viola` | 2 GB | Franka | ✓ (weight 0.8) |
| `jaco_play` | 1 GB | Jaco | ✓ (weight 0.6) |
| `berkeley_autolab_ur5` | 76 GB | UR5 | ✓ (weight 0.5) |
| `stanford_hydra_dataset_converted_externally_to_rlds` | 72 GB | Franka | ✓ (weight 0.4) |
| `austin_buds_dataset_converted_externally_to_rlds` | 1.5 GB | Franka | ✓ (weight 0.3) |
| `austin_sirius_dataset_converted_externally_to_rlds` | 6 GB | Franka | ✓ (weight 0.3) |
| `iamlab_cmu_pickup_insert_converted_externally_to_rlds` | 50 GB | Franka | ✓ (weight 0.3) |
| `berkeley_fanuc_manipulation` | 8 GB | Fanuc | ✓ (weight 0.3) |
| `utokyo_xarm_bimanual_converted_externally_to_rlds` | 0.2 GB | xArm (bimanual) | ✓ (weight 0.5) |
| `kuka` | 778 GB | KUKA | ✓ (weight 0.4) |
| `cmu_stretch` | 0.7 GB | Stretch | ✓ (weight 0.3) |

```bash
export OXE_DIR=/data/oxe
mkdir -p $OXE_DIR
gsutil -m cp -r gs://gresearch/robotics/viola $OXE_DIR/
# repeat for each dataset, or use scripts/download_data.sh (below)
export TFDS_DATA_DIR=$OXE_DIR        # MIRAGE-VLA reads this env var
```

Notes:
- `gsutil -m` (multi-thread) saturates 200 MB/s on most clusters.
- Each dataset folder has the layout `dataset_name/0.1.0/<tfrecord-shards>` which TFDS auto-detects.

### LIBERO (Stage 2 + Stage 3 + eval)

LIBERO ships as a pip package containing the env, BDDL files, and initial states.
Demonstrations are a separate ~10 GB download.

```bash
# 1. install env + BDDL + init states (small)
pip install robosuite==1.4.1
pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"

# 2. download demonstrations (~10 GB total for all 4 suites)
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /tmp/libero_repo
cd /tmp/libero_repo
python benchmark_scripts/download_libero_datasets.py \
    --save-dir /data/libero --datasets all

# Or use the HuggingFace mirror (often faster + supports resume):
python benchmark_scripts/download_libero_datasets.py \
    --use-huggingface --save-dir /data/libero
```

The four suites:
| Suite | Tasks | Demos/task | Total size |
|---|---|---|---|
| `libero_spatial` | 10 | 50 | 2 GB |
| `libero_object`  | 10 | 50 | 2 GB |
| `libero_goal`    | 10 | 50 | 2 GB |
| `libero_100`     | 100 | 50 | 5 GB (LIBERO-90 + LIBERO-10) |

### DROID (Stage 1, optional)

Large-scale in-the-wild Franka data, 76k trajectories.

```bash
# Tiny debug subset (recommended first)
gsutil -m cp -r gs://gresearch/robotics/droid_100 /data/droid_100  # 2 GB

# Full RLDS
gsutil -m cp -r gs://gresearch/robotics/droid /data/droid          # 1.7 TB

# LeRobot-converted compact version (parquet, smaller)
huggingface-cli download IPEC-COMMUNITY/droid_lerobot \
    --repo-type dataset --local-dir /data/droid_lerobot            # ~400 GB
```

### CALVIN (eval, optional)

```bash
git clone --recurse-submodules https://github.com/mees/calvin.git /opt/calvin
cd /opt/calvin/dataset
sh download_data.sh D        # 1.3 GB debug
sh download_data.sh ABCD     # 600 GB (paper's main benchmark)

# Or the LeRobot-converted parquet (72 GB, much smaller):
huggingface-cli download fywang/calvin-task-ABCD-D-lerobot \
    --repo-type dataset --local-dir /data/calvin_lerobot
```

### SimplerEnv (eval, optional)

For Bridge / Fractal sim2real evaluation.

```bash
git clone https://github.com/simpler-env/SimplerEnv.git /opt/simpler_env
cd /opt/simpler_env && pip install -e .
```

### Human videos (optional, LAPA-style)

Only needed for the ablation that pretrains LAM on human videos via an IDM.

- **Something-Something V2** — 19 GB, gated, register at https://developer.qualcomm.com/software/ai-datasets/something-something
- **Ego4D** — 3,670 hours, license required at https://ego4d-data.org/#access
- **Any local .mp4 corpus** — `HumanVideoDataset` reads `*.mp4` from a folder

---

## 3. Recommended directory layout

```
/data/                          # big disk root
├── hf-cache/                   $HF_HOME
│   └── paligemma-3b-pt-224/
├── oxe/                        $TFDS_DATA_DIR
│   ├── bridge_dataset/0.1.0/
│   ├── fractal20220817_data/0.1.0/
│   ├── taco_play/0.1.0/
│   ├── viola/0.1.0/
│   ├── ...
│   └── manifest.json
├── libero/
│   ├── libero_spatial/
│   ├── libero_object/
│   ├── libero_goal/
│   └── libero_100/
├── droid_100/                  # tiny debug DROID
├── droid/                      # full DROID (if used)
├── calvin/                     # CALVIN (if used)
└── videos/                     # human videos (if used)
```

---

## 4. Configuration after download

Set these env vars (put them in `~/.bashrc` or your job script):

```bash
export HF_HOME=/data/hf-cache
export TFDS_DATA_DIR=/data/oxe
export LIBERO_DATA_DIR=/data/libero
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# for MuJoCo headless rendering used by LIBERO sim eval
export MUJOCO_GL=egl
```

Then update the configs:

```yaml
# configs/stage1_ddp.yaml
data:
  source: oxe_rlds
  shards_dir: ${oc.env:TFDS_DATA_DIR,/data/oxe}

# configs/stage2_paligemma.yaml
data:
  episodes_dir: ${oc.env:LIBERO_DATA_DIR,/data/libero}
vlm:
  model_name: google/paligemma-3b-pt-224     # HF auto-resolves via HF_HOME
```

---

## 5. Verification commands

After downloading, run these to confirm everything resolves:

```bash
# PaliGemma loadable?
python -c "from transformers import PaliGemmaForConditionalGeneration; \
           m = PaliGemmaForConditionalGeneration.from_pretrained('google/paligemma-3b-pt-224'); \
           print('PaliGemma OK', sum(p.numel() for p in m.parameters()) // 1_000_000, 'M params')"

# OXE TFDS discoverable?
python -c "import tensorflow_datasets as tfds, os; \
           b = tfds.builder('viola', data_dir=os.environ['TFDS_DATA_DIR']); \
           print('OXE viola episodes:', b.info.splits['train'].num_examples)"

# LIBERO env loads?
python -c "from libero.libero import benchmark; \
           d = benchmark.get_benchmark_dict(); \
           print('LIBERO suites:', list(d.keys()))"

# Run the smoke tests
pytest tests/ -v
```

If all four pass, you are ready to launch Stage-1 DDP training.
