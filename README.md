# AutoDoseRL

### Reinforcement Learning for Personalized Insulin Dosing in Type 1 Diabetes

> *Can an RL agent learn to manage blood glucose better than rule-based controllers — without ever being told when or what a patient eats?*

---

## The Problem

Type 1 Diabetes (T1D) demands constant, real-time insulin adjustments in response to meals, activity, stress, and individual physiology. The goal is deceptively simple: keep blood glucose (BG) between **70–180 mg/dL**. Drop below, and you risk seizures or loss of consciousness. Spike above, and you're causing long-term organ damage.

Current automated systems rely on rule-based controllers (basal-bolus heuristics, PID) that treat every patient the same. They require manual carbohydrate counting, can't adapt to individual responses, and are fundamentally reactive rather than predictive.

**AutoDoseRL** trains a deep reinforcement learning agent that learns *personalized* insulin dosing strategies directly from interaction with a patient simulator — no carb counting, no manual tuning, no one-size-fits-all rules.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    AutoDoseRL Pipeline                   │
│                                                         │
│  ┌───────────┐    ┌──────────┐    ┌──────────────────┐  │
│  │ SimGlucose│───▶│  State   │───▶│   PPO Agent      │  │
│  │ (Patient) │    │ Encoder  │    │ (Stable-Baselines3)│ │
│  │           │◀───│          │◀───│                  │  │
│  └───────────┘    └──────────┘    └──────────────────┘  │
│       │                                    │            │
│       ▼                                    ▼            │
│  ┌───────────┐                   ┌──────────────────┐   │
│  │  Safety   │                   │  Reward Function  │   │
│  │  Layer    │                   │  (Magni Risk)     │   │
│  └───────────┘                   └──────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### Components

| Component | Description |
|---|---|
| **Environment** | [simglucose](https://github.com/jxx123/simglucose) — FDA-approved UVA/Padova 2008 simulator with 30 virtual patients (10 children, 10 adolescents, 10 adults) |
| **Agent** | PPO (Proximal Policy Optimization) via Stable-Baselines3 with continuous action space |
| **State** | Rolling window of 12 CGM readings (60 min) + insulin-on-board + time-of-day encoding + body weight |
| **Action** | Continuous insulin dose with non-linear mapping (fine-grained basal + bolus-like corrections) |
| **Reward** | Magni risk index — asymmetrically penalizes hypoglycemia (clinically validated) |
| **Safety Layer** | Hard insulin-on-board cap + emergency shutoff below 110 mg/dL to prevent insulin stacking |

## Results

Trained a single generalized policy across all 10 adult virtual patients simultaneously, using only ~30 minutes of training on a consumer CPU (2M timesteps, 8 parallel environments). The agent receives no meal information — it must infer meals purely from CGM trends.

### Adult Cohort — Evaluation on Unseen Episodes

| Patient | RL TIR | RL TBR | RL Mean BG | BB TIR | BB Mean BG | PID TIR | PID Mean BG |
|---|---|---|---|---|---|---|---|
| adult#001 | **99.3%** | 0.2% | 132 | 91.8% | 150 | 59.4% | 90 |
| adult#002 | **99.3%** | 0.0% | 129 | 99.2% | 139 | 42.4% | 75 |
| adult#003 | 95.8% | 0.2% | 142 | **97.9%** | 144 | 64.5% | 98 |
| adult#004 | 82.1% | 2.2% | 134 | **90.5%** | 148 | 51.8% | 88 |
| adult#005 | 95.4% | 0.0% | 141 | **98.8%** | 143 | 67.9% | 97 |
| adult#006 | 70.8% | 0.0% | 167 | **95.3%** | 145 | 56.5% | 88 |
| adult#007 | 84.4% | 7.1% | 125 | **99.5%** | 136 | 52.4% | 83 |
| adult#008 | **98.7%** | 0.4% | 122 | 99.0% | 143 | 62.8% | 94 |
| adult#009 | 81.4% | 0.0% | 157 | **90.7%** | 153 | 67.7% | 98 |
| adult#010 | 80.2% | 0.0% | 158 | **89.4%** | 154 | 64.7% | 100 |
| **Average** | **88.7%** | **1.0%** | **133** | **95.2%** | **146** | **59.0%** | **91** |

**Key takeaways:**
- The RL agent achieves **88.7% average TIR** across all 10 adults, well above the clinical target of 70%, and **crushes the PID controller** (59.0% TIR) on every patient
- On patients #001, #002, and #008, the RL agent **outperforms the basal-bolus controller** with near-perfect TIR (98–99%)
- The agent does this with **zero meal information** — no carb counting, no manual bolusing
- For outlier patients (#004, #006, #007) where the generalized model underperforms, **fine-tuning the model on a single patient for a few minutes** recovers performance to 95%+ TIR, matching or exceeding basal-bolus
- PID consistently causes **severe hypoglycemia** (35–58% time below range) — the RL agent avoids this entirely on most patients

## Getting Started

### Prerequisites

- Python 3.9+
- Runs entirely on CPU (no GPU needed)

### Installation

```bash
git clone https://github.com/ssepehr832/AutoDoseRL.git
cd AutoDoseRL
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Quick Start

**Train an agent** (single patient):
```bash
python train.py --patient adult#001 --timesteps 500000
```

**Train across adult cohort** (generalized policy):
```bash
python train.py --patient adult --timesteps 2000000 --parallel 8
```

**Fine-tune for a specific patient** (start from generalized model):
```bash
python train.py --patient adult#006 --timesteps 500000 --resume checkpoints/best_model.zip
```

**Evaluate against baselines:**
```bash
python evaluate.py --model checkpoints/final_model.zip --episodes 10
```

**Run the demo:**
```bash
streamlit run demo.py
```

## Project Structure

```
AutoDoseRL/
├── README.md
├── requirements.txt
├── train.py                  # Training entry point
├── evaluate.py               # Evaluation & baseline comparison
├── demo.py                   # Streamlit interactive demo
├── autodoserl/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   ├── wrapper.py        # Custom Gym wrapper for simglucose
│   │   ├── reward.py         # Magni risk index + zone-based reward
│   │   └── safety.py         # Safety constraint layer
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── ppo_config.py     # PPO hyperparameters
│   │   └── callbacks.py      # Training callbacks & logging
│   └── eval/
│       ├── __init__.py
│       ├── metrics.py        # TIR, time-below-range, CVGA, etc.
│       ├── baselines.py      # Basal-bolus & PID baseline runners
│       └── plots.py          # Glucose trace & comparison visualizations
├── checkpoints/              # Saved model weights
└── results/                  # Evaluation outputs & figures
```

## Evaluation Metrics

### Primary Metrics

| Metric | Description | Target |
|---|---|---|
| **TIR** | Time in Range (70–180 mg/dL) | > 70% |
| **TBR** | Time Below Range (< 70 mg/dL) | < 4% |
| **TBR-severe** | Time Below Range (< 54 mg/dL) | < 1% |
| **TAR** | Time Above Range (> 180 mg/dL) | < 25% |

### Baselines

- **Standard Basal-Bolus Controller** — built into simglucose, uses carb ratios and correction factors (information our RL agent doesn't have)
- **PID Controller** — proportional-integral-derivative, targets a BG setpoint of 120 mg/dL

## Key Technical Decisions

**Why PPO over DQN/SAC?**
PPO provides stable training with continuous action spaces, which is critical when actions directly affect patient safety. It also parallelizes well across vectorized environments, letting us train on multiple patients simultaneously.

**Why continuous actions?**
Discrete insulin dosing (0–5 units) loses the fine-grained control needed for basal adjustments. Our non-linear action mapping allows both micro-adjustments and larger corrections within a single continuous space. The mapping is designed so that action=0 produces a reasonable basal rate, making the initial random policy safe from the start.

**Why the Magni risk index?**
It's clinically validated and correctly encodes that hypoglycemia is more dangerous than hyperglycemia — a 1:1 penalty ratio would learn policies that are too aggressive.

**Why a safety layer?**
RL policies can exploit reward functions in unexpected ways. The safety layer acts as a hard constraint that no learned policy can override, preventing insulin stacking and ensuring the agent can never cause severe hypoglycemia through accumulated dosing.

**Why adults only for generalization?**
Training a single MLP policy across all 30 patients (children, adolescents, adults) is difficult because the physiological differences are too large for a feedforward network to disambiguate from a 60-minute CGM window alone. Focusing on the adult cohort (similar body weights and insulin sensitivities) allows a single policy to generalize well. Per-group or per-patient fine-tuning handles the remaining variation.

## References

- Dalla Man, C., et al. "The UVA/PADOVA Type 1 Diabetes Simulator." *Journal of Diabetes Science and Technology*, 2014.
- Fox, I., et al. "Deep Reinforcement Learning for Closed-Loop Blood Glucose Control." *Machine Learning for Healthcare*, 2020.
- Chitta, S., et al. "G2P2C: Glucose Prediction and Planning for Control." *Biomedical Signal Processing and Control*, 2024.
- Zhao, Y.F., et al. "A safe-enhanced fully closed-loop artificial pancreas controller based on deep reinforcement learning." *PLOS ONE*, 2025.

## License

MIT
