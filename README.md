# Robust, Safety-Critical 2R2C PI-DRL Controller for Residential HVAC

This repository implements a Physics-Informed Deep Reinforcement Learning (PI-DRL) controller for residential HVAC systems with safety constraints. The controller uses a 2R2C (two-resistance, two-capacitance) thermal model with domain randomization for robustness.

## Overview

The system implements:
- **2R2C Thermal Model**: A physics-based building thermal dynamics model
- **Safety-Constrained DRL**: PPO algorithm with equipment lockout enforcement
- **Domain Randomization**: ±15% parameter variation during training for robustness
- **Price-Responsive Control**: Reduced heating during peak hours (16:00-21:00)
- **Baseline Comparison**: Traditional thermostat with deadband control

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python3 hvac_pidrl.py
```

The script will:
1. Download real building data from AMPds2 dataset
2. Train a PPO-based controller with domain randomization
3. Evaluate both baseline thermostat and PI-DRL controllers
4. Generate 7 figures and 4 tables in the `output/` directory

## Files

- `hvac_pidrl.py`: Main implementation script (complete pipeline)
- `requirements.txt`: Python dependencies
- `output/`: Generated figures and tables

## Output Files

### Figures
- `Figure_1_Micro_Dynamics.png`: 4-hour zoom showing temperature control and actions
- `Figure_2_Safety_Verification.png`: Histogram of ON-runtime durations (safety check)
- `Figure_3_Policy_Heatmap.png`: P(ON) vs hour-of-day and outdoor temperature
- `Figure_4_Multi_Objective_Radar.png`: Multi-objective comparison radar chart
- `Figure_5_Robustness.png`: Cost vs thermal resistance multiplier
- `Figure_6_Comfort_Distribution.png`: Indoor temperature distributions
- `Figure_7_Price_Response.png`: Average power by hour of day

### Tables
- `Table_1_System_Parameters.csv`: 2R2C model and PPO hyperparameters
- `Table_2_Performance_Summary.csv`: Total cost, energy, cycles, comfort metrics
- `Table_3_Grid_Impact.csv`: Peak vs off-peak power usage
- `Table_4_Safety_Shield_Activity.csv`: Lockout mask statistics

## Technical Details

### 2R2C Thermal Model
The building thermal dynamics are modeled using:
- Indoor air node (T_in) with capacitance C_in
- Thermal mass node (T_mass) with capacitance C_m
- Resistances R_i, R_w, R_o for heat transfer paths

```
dT_in/dt = (Q_im + Q_hvac) / C_in
dT_mass/dt = (Q_mo - Q_im) / C_m
```

### Safety Constraints
- **15-minute lockout**: HVAC cannot cycle faster than 15 minutes
- **Runtime protection**: Prevents premature shutoff
- **Offtime protection**: Prevents rapid restart

### Reward Function
```python
reward = comfort_reward - cost_penalty + preheat_bonus
```
- `comfort_reward`: +1 at setpoint, negative when outside comfort band
- `cost_penalty`: Energy cost weighted by TOU price (3x during peak)
- `preheat_bonus`: Small bonus for heating before peak hours

## Dataset

Uses the AMPds2 (Almanac of Minutely Power Dataset) which includes:
- Whole-house electricity (WHE)
- Heat pump electricity (HPE)
- Hourly climate data with outdoor temperature

## Requirements

- Python 3.8+
- NumPy, Pandas, Matplotlib, Seaborn
- Gymnasium
- Stable-Baselines3

## License

MIT License
