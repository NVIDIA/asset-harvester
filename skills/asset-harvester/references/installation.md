# Asset Harvester — Installation, checkpoints, and secret handling

Reference detail moved out of `SKILL.md`. The headline steps live in
the parent skill's `## Instructions`; everything below is the long
form.

## Requirements

Long form of the `compatibility` field in `SKILL.md`:

- Linux + conda (Miniconda/Miniforge).
- Host Python >= 3.10, needed only to run `scripts/validate_setup.py`;
  `setup.sh` builds its own 3.10 env.
- NVIDIA driver >= 570 (CUDA 12.8). The CUDA toolkit 12.8 is installed
  by `setup.sh`.
- GCC 10-13 is advisory; `setup.sh` selects its own compiler.
- ~16 GB GPU VRAM. `--offload_model_to_cpu` lowers the lifting-stage
  peak only.
- The `nvidia/asset-harvester` checkpoints are public. HF_TOKEN plus
  license acceptance is needed only for gated resources: the NCore
  dataset, and the optional DINOv3, Llama Guard and SAM 3D Body models.
- Egress to github.com, huggingface.co, pypi.org, download.pytorch.org,
  and the configured conda channels.

## One-shot install (recommended, ~20 min)

Resolve the checkout explicitly. Do not rely on the current directory: the
skill's own instructions leave you in `skills/asset-harvester/`, where a
bare `git clone` would nest a second repository.

```bash
# Install Asset Harvester: clone or reuse the checkout, then run setup.sh
AH_DIR=                       # FILL IN: where the checkout is, or should go
: "${AH_DIR:?set AH_DIR}"

# Strong marker - these three only coexist in an Asset Harvester checkout.
is_asset_harvester() {
    [ -f "$1/setup.sh" ] && [ -f "$1/run_inference.py" ] &&
        [ -f "$1/asset_harvester/__init__.py" ]
}

if ! is_asset_harvester "$AH_DIR"; then
    [ -e "$AH_DIR" ] && { echo "$AH_DIR exists but is not an Asset Harvester checkout" >&2; exit 1; }
    git clone https://github.com/NVIDIA/asset-harvester.git "$AH_DIR"
    is_asset_harvester "$AH_DIR" || { echo "clone did not produce a valid checkout" >&2; exit 1; }
fi

# Guard the cd itself: if it fails, the shell stays in the previous directory
# and `bash setup.sh` below would run whatever setup.sh happens to be there.
cd -- "$AH_DIR" || exit 1

bash setup.sh                 # creates *or silently reuses* `asset-harvester`
conda activate asset-harvester
```

> **It reuses an existing env without asking.** If a conda env of the target
> name already exists, `setup.sh` logs `"already exists — reusing"` and then
> installs CUDA, PyTorch, gsplat, the runtime extras and `ruff` **into that
> env**, mutating whatever was there. Check first with `conda env list`, and
> pass a distinct `--env-name` if you do not want an existing env changed.

Optional flags: `bash setup.sh --env-name asset-harvester --python 3.10`.

`setup.sh` handles: git submodules, conda env creation,
`cuda-toolkit=12.8` install, nvcc host-compiler probing, PyTorch
2.10.0 CUDA wheels, a **source build of `gsplat` at the pinned
commit `b60e917c95afc449c5be33a634f1f457e116ff5e`**, editable
install of `asset-harvester` with its four runtime extras
(`ncore-parser`, `multiview_diffusion`, `tokengs`, `camera-estimator` —
note `post_training` is defined but **not** installed), and `ruff`.

## Manual install (when `setup.sh` is not usable)

Preinstall `gsplat` at the pinned commit **before** the editable
install — otherwise pip will resolve a wheel with the wrong CUDA ABI:

```bash
# Manual install of Asset Harvester and its pinned dependencies
pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 torchvision
pip install --no-cache-dir --no-build-isolation \
    "git+https://github.com/nerfstudio-project/gsplat.git@b60e917c95afc449c5be33a634f1f457e116ff5e"
pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
    -e ".[ncore-parser,multiview_diffusion,tokengs,camera-estimator]"
```

Sanity check the CUDA extension:

```bash
# Install validation: the gsplat CUDA extension that Gaussian lifting needs
python -c "from gsplat.cuda._backend import _C; print('gsplat CUDA ready')"
```

## Checkpoints

The `nvidia/asset-harvester` repo is public — this downloads anonymously,
no login required:

```bash
# Download the four Asset Harvester checkpoints (public repo)
pip install "huggingface_hub[cli]"
hf download nvidia/asset-harvester --local-dir checkpoints
```

Authenticate only for gated resources — the
`PhysicalAI-Autonomous-Vehicles-NCore` dataset, DINOv3, Llama Guard and
SAM 3D Body — each of which also needs its licence accepted on its own
HuggingFace page first:

```bash
# Only before downloading a gated resource listed above; the user enters
# their own token at the prompt (from https://huggingface.co/settings/tokens)
hf auth login
```

Result:

```text
checkpoints/
├── AH_multiview_diffusion.safetensors
├── AH_tokengs_lifting.safetensors
├── AH_camera_estimator.safetensors
└── AH_object_seg_jit.pt
```

## Verifying secrets safely

**Always verify prerequisites by running
[`scripts/validate_setup.py`](../scripts/validate_setup.py); never by
writing ad-hoc bash that interpolates `HF_TOKEN` values.** A common
one-liner combines `${HF_TOKEN:+yes}` with `${HF_TOKEN:-no}`; it leaks
the token, because `${VAR:-no}` falls back to "no" only when `VAR` is
empty — when set it expands to the value itself. Do not run it. If you
need a check outside the validator, use a length-only check, which never
echoes the value:

```bash
# Setup validation: is HF_TOKEN set? Prints "set (N chars)" or "missing",
# never the value
test -n "$HF_TOKEN" && echo "HF_TOKEN: set (${#HF_TOKEN} chars)" || echo "HF_TOKEN: missing"
```

Rotate any token you suspect was echoed at
<https://huggingface.co/settings/tokens>.
