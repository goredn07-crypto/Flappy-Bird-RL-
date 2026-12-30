# Flappy Bird RL — Dueling Double DQN + PER

A lightweight, modular PyTorch reinforcement learning project that trains an agent to play `FlappyBird-v0` (`flappy-bird-gymnasium`) using the **12-feature numeric observation space** (`use_lidar=False`) — no CNNs, fast on both CPU and CUDA GPUs.

## Highlights

- **Dueling Double DQN** (`12 → 128 → 128`, splitting into Value `V(s)` and Advantage `A(s, a)` heads):
  $$Q(s, a) = V(s) + A(s, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a')$$
- **Prioritized Experience Replay (PER)** backed by a 50,000-capacity SumTree + NumPy arrays (`p = |δ| + 10⁻⁵`, `α = 0.6`, importance-sampling `β: 0.4 → 1.0`).
- **Soft target updates** (`τ = 0.005` per learning step), Huber loss (`SmoothL1Loss`), and gradient norm clipping (`max_norm = 1.0`).
- **Optional reward shaping** (`--shaped-reward`): gap-centering smoothness bonus (`≤ +0.05`) + consecutive rapid-flap penalty (`-0.02`).
- **Deterministic evaluation** every 100 episodes across 20 fixed seeds (`seed=0..19`) with `ε = 0.0`, saving `checkpoints/best_eval_model.pt`.
- **Live Pygame Telemetry HUD** (`play.py`): displays live score, best score, `Q(glide)` vs `Q(flap)`, and a `FLAP TRIGGERED` indicator.
- **Minimalist B&W Intro Animation** (`intro/`): 30-second 16:9 Remotion/Cinetic motion graphic explaining the math.

## Project Structure

```text
.
├── agent.py              # Dueling DQN, SumTree PER buffer, DQNAgent
├── train.py              # Headless training, shaping, 20-seed eval, plotting
├── play.py               # Live greedy playback with Pygame telemetry HUD
├── requirements.txt      # Python dependencies
├── checkpoints/          # Saved model weights (.pt files ignored by git)
├── logs/
│   └── training_curve.png
├── intro/                # Cinetic/Remotion 30s B&W SVG math intro source
├── LICENSE
└── README.md
```

## Setup

### Using `uv` (recommended)

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Using `pip`

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(For NVIDIA GPU acceleration on Windows if default `torch` is CPU-only, install a CUDA build from PyTorch's index: `uv pip install --python .venv\Scripts\python.exe --reinstall torch --index-url https://download.pytorch.org/whl/cu126`.)*

## Training

```powershell
# Default: 3000 episodes, batch size 64
.venv\Scripts\python.exe train.py --episodes 3000 --batch-size 64

# Enable gap-centering + rapid-flap penalty reward shaping
.venv\Scripts\python.exe train.py --episodes 3000 --shaped-reward

# Resume from a checkpoint
.venv\Scripts\python.exe train.py --resume checkpoints/latest_model.pt --episodes 1000
```

Outputs saved during training:
- `checkpoints/best_model.pt` — best training pipe score or 50-episode rolling average
- `checkpoints/best_eval_model.pt` — best deterministic 20-seed evaluation (`seed=0..19`)
- `checkpoints/latest_model.pt` — saved every 250 episodes and at completion
- `logs/training_curve.png` — reward, pipe-score, and eval average plot

## Playback (Live Window + HUD)

```powershell
.venv\Scripts\python.exe play.py --model checkpoints/best_eval_model.pt --episodes 5
```

## Training Curve

![Training Curve](logs/training_curve.png)

## License

MIT — see [LICENSE](LICENSE).
