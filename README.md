# Robust, Safety-Critical 2R2C Physics-Informed Deep Reinforcement Learning (PI-DRL) Framework for Residential HVAC

A publication-ready implementation for Applied Energy (Elsevier) case study.

## Overview

This repository implements a Physics-Informed Deep Reinforcement Learning (PI-DRL) framework for residential HVAC control with:

- **2R2C Thermal Model**: Second-order thermal dynamics with indoor air and thermal mass nodes
- **Safety-Critical Control**: Hard constraints via action masking for compressor lockout (15-minute minimum ON/OFF times)
- **Domain Randomization**: Robust training with ±15% parameter variation
- **PPO-based Learning**: Proximal Policy Optimization with normalized observations and rewards
- **Time-of-Use Pricing**: Cost-aware control with peak/off-peak electricity pricing

## Key Results

| Metric | Baseline | PI-DRL | Improvement |
|--------|----------|--------|-------------|
| Total Cost | $1985.52 | $1283.64 | **35.3% reduction** |
| Total Discomfort | 196,013.95 | 4,202.82 | **97.9% reduction** |
| Total Energy | 14,015 kWh | 9,526 kWh | **32% reduction** |
| Peak Power | 4.00 kW | 2.27 kW | **43.2% reduction** |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the complete pipeline:

```bash
python3 pi_drl_hvac.py
```

This will:
1. Download real-world climate data from AMPds2 dataset
2. Preprocess and prepare the data
3. Train the PI-DRL agent using PPO
4. Evaluate both baseline thermostat and PI-DRL controller
5. Generate 7 publication-quality figures and 4 tables

## Output Files

### Figures (output/)
- `Figure_1_Micro_Dynamics.png` - 4-hour temperature and action comparison
- `Figure_2_Safety_Verification.png` - Compressor runtime histograms
- `Figure_3_Policy_Heatmap.png` - Learned policy visualization
- `Figure_4_Multi_Objective_Radar.png` - Multi-objective performance comparison
- `Figure_5_Robustness.png` - Sensitivity to thermal resistance variations
- `Figure_6_Comfort_Distribution.png` - Temperature distribution comparison
- `Figure_7_Price_Response.png` - Daily power profile vs TOU pricing

### Tables (output/)
- `Table_1_System_Parameters.csv` - Physical and PPO hyperparameters
- `Table_2_Performance_Summary.csv` - Performance metrics comparison
- `Table_3_Grid_Impact.csv` - Peak vs off-peak power analysis
- `Table_4_Safety_Shield_Activity.csv` - Safety layer statistics

## Technical Details

### 2R2C Thermal Model
The building thermal dynamics are modeled using a 2R2C (2-resistance, 2-capacitance) model:

```
C_in * dT_in/dt = (T_mass - T_in)/R_i + (T_out - T_in)/R_w + Q_hvac
C_m * dT_mass/dt = (T_in - T_mass)/R_i + (T_out - T_mass)/R_o
```

### Safety Layer
The safety layer implements hard constraints for HVAC compressor protection:
- Minimum 15 minutes ON time before switching OFF
- Minimum 15 minutes OFF time before switching ON
- Action masking during training and evaluation

### Reward Function
```
reward = -(λ_cost * cost + λ_discomfort * discomfort/10 + λ_penalty * penalty)
```

Where:
- `cost`: Electricity cost based on TOU pricing
- `discomfort`: Squared deviation from 21°C setpoint
- `penalty`: Hard penalty for violations outside 19.5-24.0°C comfort band

## Data Source

This implementation uses the AMPds2 dataset:
- Makonin, S., et al. "Electricity, water, and natural gas consumption of a residential house in Canada from 2012 to 2014." Scientific Data, 2016.
- Available at: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/FIE0S4

## Citation

If you use this code, please cite:
```
@article{pi_drl_hvac,
  title={Robust, Safety-Critical Physics-Informed Deep Reinforcement Learning for Residential HVAC Control},
  journal={Applied Energy},
  year={2024}
}
```

## License

MIT License
