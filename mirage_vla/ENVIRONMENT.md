# Environment setup

Three options below — pick one. The code is tested on **Python 3.10 / 3.11**,
CUDA 12.1, and Linux. macOS works for inference and unit tests (no LIBERO).

---

## Option A — `uv` (recommended; ~3× faster than pip)

`uv` is the modern Rust-based Python package manager from Astral. It resolves
the entire dep tree in seconds, ships a built-in venv, and is the easiest path
for a fresh checkout.

```bash
# 1. Install uv (one-time)
curl -LsSf https://astral.sh/uv/install.sh | sh
# or:  pipx install uv

# 2. Create a venv pinned to Python 3.10
cd mirage_vla
uv venv --python 3.10
source .venv/bin/activate

# 3. Install MIRAGE-VLA + core deps from pyproject.toml
uv pip install -e .

# 4. Optional extras
uv pip install -e ".[oxe]"          # for Open X-Embodiment data ingestion
uv pip install -e ".[quant]"        # bitsandbytes for 8-bit PaliGemma
uv pip install -e ".[libero]"       # robosuite (LIBERO sim)
uv pip install -e ".[dev]"          # pytest / black / ruff

# 5. LIBERO itself ships only via GitHub
uv pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"

# 6. (optional) lock the dep tree for reproducible builds
uv pip compile pyproject.toml -o requirements.lock
```

To redo everything from scratch later:
```bash
rm -rf .venv
uv venv --python 3.10 && source .venv/bin/activate
uv pip install -r requirements.lock
```

---

## Option B — `conda` / `mamba`

If you already have a CUDA-driver-pinned conda setup, this is the cleanest path
since PyTorch + CUDA come from the same channel.

```bash
# 1. Use mamba if available (much faster than vanilla conda)
mamba env create -f environment.yml
# or:  conda env create -f environment.yml

# 2. Activate
conda activate mirage

# 3. Install the local package
pip install -e .
```

If `mamba`/`conda` cannot resolve `pytorch-cuda=12.1` on your platform, swap it
in `environment.yml` for one of: `pytorch-cuda=11.8`, `pytorch-cuda=12.4`.

---

## Option C — plain `pip` (last resort)

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# Install PyTorch with CUDA first (pick your CUDA version on pytorch.org)
pip install torch==2.3.* torchvision==0.18.* --index-url https://download.pytorch.org/whl/cu121
# Then the rest
pip install -e ".[oxe,quant,libero,dev]"
pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"
```

---

## Verifying the install

```bash
# 1. Basic import + GPU check
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.device_count())"

# 2. PaliGemma availability (downloads ~6 GB the first time)
python -c "from transformers import PaliGemmaForConditionalGeneration; \
           m = PaliGemmaForConditionalGeneration.from_pretrained('google/paligemma-3b-pt-224'); \
           print('PaliGemma OK', sum(p.numel() for p in m.parameters()) // 1e6, 'M params')"

# 3. e3nn equivariance check
python -c "from e3nn.o3 import Irreps, Linear; \
           l = Linear(Irreps('1x0e+3x1o'), Irreps('4x0e+8x1o')); \
           print('e3nn OK')"

# 4. LIBERO (only if Option A/B + libero extras)
python -c "from libero.libero import benchmark; \
           d = benchmark.get_benchmark_dict(); \
           print('LIBERO suites:', list(d.keys()))"

# 5. Run the smoke tests
pytest tests/ -v
```

---

## Hugging Face credentials for PaliGemma

PaliGemma is a gated model. You need to:
1. Visit https://huggingface.co/google/paligemma-3b-pt-224 and accept the license.
2. `pip install huggingface_hub`
3. `huggingface-cli login` and paste your read token.

The model is then cached under `~/.cache/huggingface/hub/`. To avoid re-downloads
in compute clusters, set `HF_HOME=/shared/cache/hf` in your shell rc.

---

## Common gotchas

| Symptom | Fix |
|---|---|
| `OSError: libcuda.so.1: cannot open` | NVIDIA driver too old. Update or use `cu118` wheels. |
| `bitsandbytes` build fails | Wheels exist for cu118/cu121; pin to your driver. Or omit `[quant]`. |
| LIBERO MuJoCo render error in headless env | Run with `MUJOCO_GL=egl` or `osmesa`. |
| `e3nn` import slow on first call | Normal — it compiles tensor-product kernels lazily. Add `--cache-dir` to keep them. |
| `faiss` GPU build conflicts | Use `faiss-cpu`; manifold memory is small (<200k entries) and stays on CPU. |
| OXE / TFDS pulls 200 GB+ | Use sharded local copy and the `oxe_dataset.OXEDataset` parquet path. |
