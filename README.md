# 🎯 **Double Pendulum Reinforcement Learning**


---
## 🎯 **Project Overview**

This project implements a **Reinforcement Learning agent** that learns to balance a **double inverted pendulum** - a classic control problem and a fundamental challenge in robotics. The agent applies forces to a cart to keep two connected poles balanced upright simultaneously.

### **The Challenge**
The double pendulum is a chaotic system that's notoriously difficult to control. Traditional control methods struggle, but RL agents can learn effective policies through trial and error.

### **What Makes This Special**
- ✅ **Custom Physics Environment** built with PyMunk
- ✅ **Two Reward Functions**: Baseline (simple) vs Shaped (engineered)
- ✅ **PPO Algorithm** from Stable-Baselines3
- ✅ **Full Docker Containerization** for reproducibility
- ✅ **Visual Performance GIFs** showing learning progress
- ✅ **Training Comparison Plots**

---

## 🏗️ **Architecture**

```
┌─────────────────────────────────────────────────────┐
│                    DOCKER CONTAINER                  │
│  ┌──────────────┐    ┌──────────────┐               │
│  │   train.py   │───▶│    PPO       │               │
│  │              │    │   Algorithm  │               │
│  └──────────────┘    └───────┬──────┘               │
│                              │                       │
│  ┌──────────────┐    ┌───────▼──────┐               │
│  │environment.py│◀───│  Step/Action │               │
│  │ (PyMunk)     │    │   Loop       │               │
│  └───────┬──────┘    └──────────────┘               │
│          │                                           │
│  ┌───────▼──────┐    ┌──────────────┐               │
│  │   pygame     │───▶│    GIFs &     │               │
│  │  Rendering   │    │  Evaluation   │               │
│  └──────────────┘    └──────────────┘               │
└─────────────────────────────────────────────────────┘
```

### **Workflow**
1. **Agent** observes state (cart position, angles, velocities)
2. **Agent** chooses action (force to apply)
3. **Environment** physics updates via PyMunk
4. **Reward** calculated based on performance
5. **PPO** updates policy to maximize future rewards
6. **Repeat** for 200,000 timesteps

---

## ✨ **Features**

### **🤖 Custom Gym Environment**
- **State Space**: (6 dimensions)
  - Cart position & velocity
  - Pole 1 angle & angular velocity
  - Pole 2 angle & angular velocity
- **Action Space**: Continuous force (-1 to 1, scaled to ±1000N)
- **Physics**: Realistic 2D physics with PyMunk

### **🏆 Two Reward Functions**

| Reward Type | Components | Purpose |
|-------------|------------|---------|
| **Baseline** | `cos(θ₁) + cos(θ₂)` | Simple upright bonus |
| **Shaped** | • Upright bonus<br>• Center penalty<br>• Velocity penalty<br>• Action penalty<br>• Stability bonus | Engineered for faster learning |

### **📊 Training Pipeline**
- PPO algorithm with tuned hyperparameters
- Automatic logging to CSV
- Model checkpointing
- Progress monitoring

### **🎥 Visualization**
- Real-time pygame rendering
- GIF generation of agent performance
- Before/after comparison

---

## 📦 **Prerequisites**

| Requirement | Version | Check Command |
|-------------|---------|---------------|
| **Docker** | 20.10+ | `docker --version` |
| **Docker Compose** | 2.0+ | `docker-compose --version` |
| **Python** (optional) | 3.9+ | `python --version` |
| **Git** | Any | `git --version` |

---

## 🚀 **Quick Start**

### **1. Clone the Repository**
```bash
git clone https://github.com/Kusubhavani/double-pendulum-rl.git
cd double-pendulum-rl
```

### **2. Build Docker Image**
```bash
docker-compose build
```

### **3. Train Baseline Model**
```bash
docker-compose run train-baseline
```
⏱️ Takes ~30-60 minutes for 200,000 timesteps

### **4. Train Shaped Model**
```bash
docker-compose run train-shaped
```

### **5. Generate GIFs**
```bash
# Generate initial random agent GIF
docker-compose run train-baseline python record_gifs.py

# Generate trained baseline GIF
docker-compose run train-baseline python -c "
from record_gifs import record_gif
record_gif('models/ppo_baseline_baseline.zip', 'media/agent_final_baseline.gif', episodes=2)
"
```

### **6. Compare Results**
```bash
docker-compose run plot
```

---

## 🎮 **Training**

### **Baseline Training**
```bash
docker-compose run train-baseline
```

**Expected Output:**
```
Using cpu device
Wrapping the env in a DummyVecEnv.

🚀 Starting training with baseline reward for 200000 timesteps
Observation space: Box(-inf, inf, (6,), float32)
Action space: Box(-1.0, 1.0, (1,), float32)
---------------------------------
| rollout/           |          |
|    ep_len_mean     | 200      |
|    ep_rew_mean     | 0.5      |
| time/              |          |
|    fps             | 100      |
|    iterations      | 1        |
|    time_elapsed    | 2        |
|    total_timesteps | 2048     |
---------------------------------
```

### **Shaped Training**
```bash
docker-compose run train-shaped
```

### **Custom Training Parameters**
```bash
docker-compose run train-baseline python train.py \
  --timesteps 50000 \
  --reward_type baseline \
  --save_path models/my_model
```

---

## 📊 **Evaluation**

### **Run Evaluation**
```bash
# Evaluate baseline model
docker-compose run evaluate-baseline

# Evaluate shaped model
docker-compose run evaluate
```

### **Generate Performance GIFs**
```bash
# Record agent performance as GIF
docker-compose run train-baseline python -c "
from record_gifs import record_gif
record_gif('models/ppo_baseline_baseline.zip', 'media/evaluation.gif', episodes=2)
"
```

---

## 📈 **Results**

### **Training Curves**
After training both models, generate comparison plot:
```bash
docker-compose run plot
```
Creates `reward_comparison.png` showing:
- 📉 Blue line: Baseline reward progress
- 📈 Green line: Shaped reward progress

### **Performance Comparison**

| Metric | Baseline Agent | Shaped Agent (Expected) |
|--------|---------------|------------------------|
| **Balance Time** | ~2-3 seconds | ~5-10 seconds |
| **Episode Reward** | ~50-100 | ~200-300 |
| **Stability** | Wobbly | Smooth |
| **Cart Control** | Drifts | Centered |

---

## 🖼️ **GIF Gallery**

### **Agent Progress Visualization**

| Stage | GIF | Description |
|-------|-----|-------------|
| **Initial** | `agent_initial.gif` | Random untrained agent - falls immediately |
| **Final Baseline** | `agent_final_baseline.gif` | Trained baseline - brief balance |
| **Final Shaped** | `agent_final_shaped.gif` | Trained shaped - extended balance |

### **View Your GIFs**
```bash
# Open media folder
explorer media
```

---

## 📁 **Project Structure**

```
double-pendulum-rl/
├── 📄 environment.py          # Custom Gym environment with PyMunk physics
├── 📄 train.py                # Training script with PPO
├── 📄 evaluate.py             # Evaluation and visualization
├── 📄 plot_results.py         # Generate comparison plots
├── 📄 record_gifs.py          # Create performance GIFs
├── 📄 requirements.txt        # Python dependencies
├── 🐳 Dockerfile               # Docker configuration
├── 🐳 docker-compose.yml       # Multi-service orchestration
├── 📁 models/                  # Trained models (created after training)
│   ├── ppo_initial.zip
│   ├── ppo_baseline_baseline.zip
│   └── ppo_shaped_shaped.zip
├── 📁 logs/                    # Training logs (CSV format)
│   └── baseline.monitor.csv
├── 📁 media/                   # Performance GIFs
│   ├── agent_initial.gif
│   └── agent_final_baseline.gif
└── 📄 reward_comparison.png    # Training comparison plot
```

---

## 🐳 **Docker Services**

| Service | Command | Purpose |
|---------|---------|---------|
| **train-baseline** | `docker-compose run train-baseline` | Train with simple reward |
| **train-shaped** | `docker-compose run train-shaped` | Train with engineered reward |
| **evaluate** | `docker-compose run evaluate` | View shaped model in action |
| **evaluate-baseline** | `docker-compose run evaluate-baseline` | View baseline model |
| **plot** | `docker-compose run plot` | Generate comparison graph |

---

## 🔧 **Troubleshooting**

### **Common Issues**

| Problem | Solution |
|---------|----------|
| **Build fails with package errors** | `docker-compose build --no-cache` |
| **Training too slow** | Reduce timesteps: `--timesteps 50000` |
| **No GUI for evaluation** | Use headless mode (automatic) |
| **Out of memory** | Restart Docker Desktop |
| **DNS errors** | Add DNS: `8.8.8.8` in Docker settings |

### **Docker Commands Cheat Sheet**
```bash
# Clean rebuild
docker-compose build --no-cache

# Remove all containers
docker-compose down

# View logs
docker-compose logs -f train-baseline

# Interactive shell
docker-compose run train-baseline /bin/bash
```

---

## 📊 **Sample Results**

After successful training, you should see:

### **Terminal Output**
```
✅ Model saved to: models/ppo_baseline_baseline.zip
✅ Model saved to: models/ppo_shaped_shaped.zip
✅ GIF saved: media/agent_initial.gif (250 frames)
✅ GIF saved: media/agent_final_baseline.gif (397 frames)
✅ Plot saved: reward_comparison.png
```

### **Files Created**
- 📁 `models/` - Trained policy networks
- 📁 `logs/` - Training metrics CSV
- 📁 `media/` - Performance visualization GIFs
- 📄 `reward_comparison.png` - Learning curve comparison

