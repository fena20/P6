#!/usr/bin/env python3
"""
Robust, Safety-Critical 2R2C PI-DRL Controller for Residential HVAC

This script implements a complete pipeline for training and evaluating
a safety-constrained deep reinforcement learning controller for HVAC systems.

Improvements:
- Normalized multi-term reward function
- Curriculum-based domain randomization training
- Better episode sampling with peak hour coverage
- Tuned PPO hyperparameters

Author: Energy Systems ML Research Team
"""

import os
import io
import zipfile
import warnings
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # 2R2C Model Parameters (nominal)
    'R_i': 0.005,       # Indoor-mass thermal resistance [K/W]
    'R_w': 0.010,       # Wall thermal resistance [K/W]
    'R_o': 0.002,       # Outdoor thermal resistance [K/W]
    'C_in': 500000.0,   # Indoor air thermal capacitance [J/K]
    'C_m': 2000000.0,   # Thermal mass capacitance [J/K]
    
    # HVAC Parameters
    'Q_hvac': 4000.0,   # Heating power [W] = 4.0 kW
    'Q_hvac_kw': 4.0,   # Heating power [kW]
    'dt': 60.0,         # Time step [s] = 1 minute
    
    # Comfort Parameters
    'T_setpoint': 21.0,     # Setpoint temperature [°C]
    'T_deadband': 1.5,      # Deadband [°C]
    'T_comfort_low': 19.5,  # Lower comfort bound [°C]
    'T_comfort_high': 24.0, # Upper comfort bound [°C]
    
    # Safety Parameters
    'lockout_time': 15,     # Lockout time [minutes]
    
    # Observation Noise
    'obs_noise_std': 0.1,   # Standard deviation of temperature observation noise
    
    # Reward Weights (normalized, configurable)
    # High discomfort weight to prioritize comfort, moderate cost penalty
    'w_cost': 1.0,          # Weight for normalized cost
    'w_disc': 10.0,         # Weight for normalized discomfort (high priority)
    'w_switch': 0.2,        # Weight for switching penalty
    'w_peak': 0.5,          # Weight for peak hour energy penalty
    
    # Normalization scales for reward components
    'cost_scale': 0.01,     # Typical cost per step ~0.01$
    'disc_scale': 0.5,      # Lower scale = higher penalty for discomfort
    'peak_scale': 0.01,     # Typical peak energy penalty
    
    # Training Parameters
    'episode_days': 7,              # Days per training episode
    'domain_rand_factor': 0.15,     # ±15% parameter randomization (final phase)
    'train_timesteps_phase1': 200000,  # Phase 1: no randomization
    'train_timesteps_phase2': 100000,  # Phase 2: 10% randomization
    'train_timesteps_phase3': 100000,  # Phase 3: 15% randomization
    
    # PPO Hyperparameters (tuned for HVAC control)
    'ppo_learning_rate': 1e-4,      # Reduced from 3e-4
    'ppo_n_steps': 2048,
    'ppo_batch_size': 64,
    'ppo_n_epochs': 10,
    'ppo_gamma': 0.99,              # Discount factor
    'ppo_gae_lambda': 0.95,         # GAE lambda
    'ppo_clip_range': 0.15,         # Reduced from 0.2
    'ppo_ent_coef': 0.02,           # Entropy coefficient (increased for exploration)
    
    # TOU Pricing
    'price_peak': 0.30,     # Peak price [$/kWh]
    'price_offpeak': 0.10,  # Off-peak price [$/kWh]
    'peak_start': 16,       # Peak start hour
    'peak_end': 21,         # Peak end hour
}


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

def download_and_load_data() -> pd.DataFrame:
    """Download and preprocess the HVAC dataset."""
    print("=" * 60)
    print("STEP 1: DATA DOWNLOAD AND PREPROCESSING")
    print("=" * 60)
    
    url = "https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip"
    print(f"Downloading data from: {url}")
    
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    
    print("Download complete. Extracting files...")
    
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        file_list = z.namelist()
        print(f"Found {len(file_list)} files in archive")
        
        whe_data = None
        hpe_data = None
        climate_data = None
        
        for fname in file_list:
            if 'Electricity_WHE' in fname and fname.endswith('.csv'):
                with z.open(fname) as f:
                    whe_data = pd.read_csv(f)
                print(f"Loaded {fname}: {len(whe_data)} rows")
            elif 'Electricity_HPE' in fname and fname.endswith('.csv'):
                with z.open(fname) as f:
                    hpe_data = pd.read_csv(f)
                print(f"Loaded {fname}: {len(hpe_data)} rows")
            elif 'Climate_Hourly' in fname and fname.endswith('.csv'):
                with z.open(fname) as f:
                    climate_data = pd.read_csv(f)
                print(f"Loaded {fname}: {len(climate_data)} rows")
    
    if whe_data is None or hpe_data is None or climate_data is None:
        raise ValueError("Could not find required data files in archive")
    
    print("\nProcessing timestamps...")
    
    if 'unix_ts' in whe_data.columns:
        whe_data['timestamp'] = pd.to_datetime(whe_data['unix_ts'], unit='s')
    else:
        ts_cols = [c for c in whe_data.columns if 'time' in c.lower() or 'date' in c.lower()]
        whe_data['timestamp'] = pd.to_datetime(whe_data[ts_cols[0]])
    
    if 'unix_ts' in hpe_data.columns:
        hpe_data['timestamp'] = pd.to_datetime(hpe_data['unix_ts'], unit='s')
    else:
        ts_cols = [c for c in hpe_data.columns if 'time' in c.lower() or 'date' in c.lower()]
        hpe_data['timestamp'] = pd.to_datetime(hpe_data[ts_cols[0]])
    
    if 'Date/Time' in climate_data.columns:
        climate_data['timestamp'] = pd.to_datetime(climate_data['Date/Time'])
    else:
        ts_cols = [c for c in climate_data.columns if 'time' in c.lower() or 'date' in c.lower()]
        climate_data['timestamp'] = pd.to_datetime(climate_data[ts_cols[0]])
    
    whe_data.set_index('timestamp', inplace=True)
    hpe_data.set_index('timestamp', inplace=True)
    climate_data.set_index('timestamp', inplace=True)
    
    whe_data = whe_data.sort_index()
    hpe_data = hpe_data.sort_index()
    climate_data = climate_data.sort_index()
    
    print("Resampling climate data to 1-minute resolution...")
    climate_1min = climate_data.resample('1min').interpolate(method='time')
    
    temp_cols = [c for c in climate_1min.columns if 'temp' in c.lower() and 'dew' not in c.lower()]
    if temp_cols:
        temp_col = temp_cols[0]
    else:
        numeric_cols = climate_1min.select_dtypes(include=[np.number]).columns
        temp_col = numeric_cols[0] if len(numeric_cols) > 0 else climate_1min.columns[0]
    
    climate_1min = climate_1min[[temp_col]].rename(columns={temp_col: 'T_out'})
    
    print("Processing power data...")
    
    if 'P' in whe_data.columns:
        whe_1min = whe_data[['P']].rename(columns={'P': 'Power_WHE'})
    else:
        power_cols = whe_data.select_dtypes(include=[np.number]).columns
        whe_1min = whe_data[[power_cols[0]]].rename(columns={power_cols[0]: 'Power_WHE'})
    
    if 'P' in hpe_data.columns:
        hpe_1min = hpe_data[['P']].rename(columns={'P': 'Power_HPE'})
    else:
        power_cols = hpe_data.select_dtypes(include=[np.number]).columns
        hpe_1min = hpe_data[[power_cols[0]]].rename(columns={power_cols[0]: 'Power_HPE'})
    
    whe_1min = whe_1min.resample('1min').mean()
    hpe_1min = hpe_1min.resample('1min').mean()
    
    print("Merging datasets...")
    data = climate_1min.join(whe_1min, how='inner').join(hpe_1min, how='inner')
    data = data.dropna()
    
    print(f"Merged data shape: {data.shape}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    
    print("\nAdding TOU pricing...")
    data['hour'] = data.index.hour
    data['Price'] = np.where(
        (data['hour'] >= CONFIG['peak_start']) & (data['hour'] < CONFIG['peak_end']),
        CONFIG['price_peak'],
        CONFIG['price_offpeak']
    )
    
    data['time_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
    data['time_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
    
    if data['T_out'].mean() > 100:
        if data['T_out'].mean() > 200:
            data['T_out'] = data['T_out'] - 273.15
        else:
            data['T_out'] = (data['T_out'] - 32) * 5/9
    
    print(f"T_out range: {data['T_out'].min():.1f}°C to {data['T_out'].max():.1f}°C")
    print(f"T_out mean: {data['T_out'].mean():.1f}°C")
    
    return data


def split_data(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically into training (80%) and testing (20%)."""
    n = len(data)
    train_end = int(0.8 * n)
    
    train_data = data.iloc[:train_end].copy()
    test_data = data.iloc[train_end:].copy()
    
    print(f"\nData split:")
    print(f"  Training: {len(train_data)} samples ({train_data.index.min()} to {train_data.index.max()})")
    print(f"  Testing: {len(test_data)} samples ({test_data.index.min()} to {test_data.index.max()})")
    
    return train_data, test_data


# =============================================================================
# 2R2C THERMAL MODEL ENVIRONMENT WITH IMPROVED REWARD
# =============================================================================

class SafetyHVACEnv(gym.Env):
    """
    Safety-constrained 2R2C HVAC environment with:
    - Domain randomization (curriculum-based)
    - Normalized multi-term reward
    - Better episode sampling with peak hour coverage
    
    State: [T_in_obs, T_out, T_mass, Price, time_sin, time_cos]
    Action: {0: OFF, 1: ON}
    """
    
    metadata = {'render_modes': []}
    
    def __init__(
        self,
        data: pd.DataFrame,
        config: Dict,
        is_training: bool = True,
        randomization_scale: float = 0.15,
    ):
        super().__init__()
        
        self.data = data.reset_index(drop=True)
        self.config = config
        self.is_training = is_training
        self.randomization_scale = randomization_scale if is_training else 0.0
        
        # Observation space: 6 state features
        self.observation_space = spaces.Box(
            low=np.array([-3, -3, -3, -1, -1, -1], dtype=np.float32),
            high=np.array([3, 3, 3, 2, 1, 1], dtype=np.float32),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)
        
        # Initialize nominal parameters
        self.nominal_params = {
            'R_i': config['R_i'],
            'R_w': config['R_w'],
            'R_o': config['R_o'],
            'C_in': config['C_in'],
            'C_m': config['C_m'],
        }
        
        # Reward weights
        self.w_cost = config.get('w_cost', 1.0)
        self.w_disc = config.get('w_disc', 1.0)
        self.w_switch = config.get('w_switch', 0.2)
        self.w_peak = config.get('w_peak', 1.0)
        
        self.cost_scale = config.get('cost_scale', 0.01)
        self.disc_scale = config.get('disc_scale', 5.0)
        self.peak_scale = config.get('peak_scale', 0.01)
        
        # Safety mask statistics
        self.mask_stats = {
            'total_steps': 0,
            'masked_off': 0,
            'masked_on': 0,
        }
        
        # Episode tracking
        self.episode_length = config['episode_days'] * 24 * 60
        
        self._precompute_peak_indices()
        self.reset()
    
    def _precompute_peak_indices(self):
        """Pre-compute valid start indices that include peak hours."""
        self.valid_start_indices = []
        peak_start = self.config['peak_start']
        peak_end = self.config['peak_end']
        
        max_start = len(self.data) - self.episode_length - 1
        if max_start <= 0:
            self.valid_start_indices = [0]
            return
        
        for start_idx in range(0, max_start, 100):
            end_idx = min(start_idx + self.episode_length, len(self.data))
            window_hours = self.data.iloc[start_idx:end_idx]['hour'].values
            has_peak = np.any((window_hours >= peak_start) & (window_hours < peak_end))
            if has_peak:
                self.valid_start_indices.append(start_idx)
        
        if not self.valid_start_indices:
            self.valid_start_indices = list(range(0, max_start, 1000))
    
    def _randomize_parameters(self):
        """Apply domain randomization to thermal parameters with curriculum."""
        scale = self.randomization_scale
        
        if scale > 0:
            low = 1.0 - scale
            high = 1.0 + scale
            self.params = {
                'R_i': self.nominal_params['R_i'] * np.random.uniform(low, high),
                'R_w': self.nominal_params['R_w'] * np.random.uniform(low, high),
                'R_o': self.nominal_params['R_o'] * np.random.uniform(low, high),
                'C_in': self.nominal_params['C_in'] * np.random.uniform(low, high),
                'C_m': self.nominal_params['C_m'] * np.random.uniform(low, high),
            }
        else:
            self.params = self.nominal_params.copy()
    
    def _get_obs(self) -> np.ndarray:
        """Get current observation with noise on T_in."""
        noise = np.random.normal(0, self.config['obs_noise_std'])
        T_in_obs = self.T_in + noise
        
        row = self.data.iloc[self.current_idx]
        
        T_in_norm = (T_in_obs - 20.0) / 10.0
        T_out_norm = (row['T_out'] - 10.0) / 20.0
        T_mass_norm = (self.T_mass - 15.0) / 15.0
        price_norm = (row['Price'] - 0.1) / 0.2
        
        return np.array([
            T_in_norm,
            T_out_norm,
            T_mass_norm,
            price_norm,
            row['time_sin'],
            row['time_cos'],
        ], dtype=np.float32)
    
    def reset(self, seed=None, options=None):
        """Reset environment for new episode."""
        super().reset(seed=seed)
        
        self._randomize_parameters()
        
        if self.is_training and self.valid_start_indices:
            self.start_idx = np.random.choice(self.valid_start_indices)
            jitter = np.random.randint(-50, 50)
            self.start_idx = max(0, min(self.start_idx + jitter, len(self.data) - self.episode_length - 1))
        else:
            self.start_idx = 0
        
        self.current_idx = self.start_idx
        self.steps_in_episode = 0
        
        T_out_init = self.data.iloc[self.current_idx]['T_out']
        if self.is_training:
            self.T_in = self.config['T_setpoint'] + np.random.uniform(-1.0, 1.0)
        else:
            self.T_in = self.config['T_setpoint']
        
        self.T_mass = 0.7 * self.T_in + 0.3 * T_out_init
        
        # Safety counters
        self.runtime = self.config['lockout_time']
        self.offtime = self.config['lockout_time']
        self.last_action = 0
        self.prev_action = 0
        
        return self._get_obs(), {}
    
    def _apply_safety_mask(self, action: int) -> Tuple[int, bool]:
        """Apply safety lockout constraints."""
        was_masked = False
        masked_action = action
        
        # If currently ON and trying to turn OFF, check runtime
        if self.last_action == 1 and action == 0:
            if self.runtime < self.config['lockout_time']:
                masked_action = 1
                was_masked = True
                self.mask_stats['masked_off'] += 1
        
        # If currently OFF and trying to turn ON, check offtime
        if self.last_action == 0 and action == 1:
            if self.offtime < self.config['lockout_time']:
                masked_action = 0
                was_masked = True
                self.mask_stats['masked_on'] += 1
        
        self.mask_stats['total_steps'] += 1
        
        return masked_action, was_masked
    
    def _update_thermal_state(self, Q_hvac: float):
        """Update 2R2C thermal model using Euler integration."""
        row = self.data.iloc[self.current_idx]
        T_out = row['T_out']
        
        dt = self.config['dt']
        R_i = self.params['R_i']
        R_w = self.params['R_w']
        R_o = self.params['R_o']
        C_in = self.params['C_in']
        C_m = self.params['C_m']
        
        Q_im = (self.T_mass - self.T_in) / R_i
        Q_mo = (T_out - self.T_mass) / (R_w + R_o)
        
        dT_in = (Q_im + Q_hvac) / C_in
        dT_mass = (Q_mo - Q_im) / C_m
        
        self.T_in += dT_in * dt
        self.T_mass += dT_mass * dt
        
        self.T_in = np.clip(self.T_in, -10, 40)
        self.T_mass = np.clip(self.T_mass, -20, 40)
    
    def step(self, action: int):
        """Execute one environment step with normalized reward."""
        # Apply safety mask
        masked_action, was_masked = self._apply_safety_mask(action)
        
        # Get current data
        row = self.data.iloc[self.current_idx]
        current_hour = row['hour']
        price_t = row['Price']
        
        # Calculate heating power
        Q_hvac = masked_action * self.config['Q_hvac']
        
        # Update thermal state
        self._update_thermal_state(Q_hvac)
        
        # Update safety counters
        if masked_action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.offtime += 1
            self.runtime = 0
        
        # =====================================================================
        # NORMALIZED MULTI-TERM REWARD CALCULATION
        # =====================================================================
        dt_hours = 1.0 / 60.0
        Q_hvac_kw = self.config['Q_hvac_kw']
        
        T_low = self.config['T_comfort_low']
        T_high = self.config['T_comfort_high']
        T_set = self.config['T_setpoint']
        
        # 1. Energy cost
        power_kw = masked_action * Q_hvac_kw
        energy_kwh = power_kw * dt_hours
        instant_cost = energy_kwh * price_t
        
        # 2. Discomfort (squared deviation from setpoint)
        disc_raw = (self.T_in - T_set) ** 2 * dt_hours
        
        # 3. Switching penalty
        switch_raw = 1.0 if masked_action != self.prev_action else 0.0
        
        # 4. Peak hour penalty
        is_peak = 1.0 if (self.config['peak_start'] <= current_hour < self.config['peak_end']) else 0.0
        peak_penalty_raw = is_peak * energy_kwh
        
        # Normalize each term to O(1)
        cost_norm = instant_cost / self.cost_scale
        disc_norm = disc_raw / self.disc_scale
        switch_norm = switch_raw
        peak_norm = peak_penalty_raw / self.peak_scale
        
        # Simple but effective reward structure:
        # Large positive reward for comfort, moderate penalty for cost/energy
        
        # Comfort reward/penalty
        if T_low <= self.T_in <= T_high:
            # In comfort band: positive reward
            comfort_reward = 2.0
            # Extra for being close to setpoint
            dist_to_set = abs(self.T_in - T_set)
            if dist_to_set < 1.0:
                comfort_reward += 1.0
        else:
            # Outside comfort band: strong penalty proportional to violation
            violation = max(T_low - self.T_in, self.T_in - T_high, 0)
            comfort_reward = -5.0 - violation * 2.0
        
        # Energy/cost penalty (much smaller scale than comfort)
        cost_penalty = self.w_cost * cost_norm * 0.1
        switch_penalty = self.w_switch * switch_norm * 0.1
        peak_penalty = self.w_peak * peak_norm * 0.1
        
        reward = comfort_reward - cost_penalty - switch_penalty - peak_penalty
        
        # Record discomfort for logging
        discomfort = (self.T_in - self.config['T_setpoint']) ** 2
        
        # Update previous action and last_action
        self.prev_action = masked_action
        self.last_action = masked_action
        
        # Advance time
        self.current_idx += 1
        self.steps_in_episode += 1
        
        # Check termination
        if self.is_training:
            terminated = self.steps_in_episode >= self.episode_length
        else:
            terminated = self.current_idx >= len(self.data) - 1
        
        truncated = False
        
        info = {
            'T_in': self.T_in,
            'T_out': row['T_out'],
            'T_mass': self.T_mass,
            'action': masked_action,
            'original_action': action,
            'was_masked': was_masked,
            'power_kw': power_kw,
            'cost': instant_cost,
            'discomfort': discomfort,
            'price': price_t,
            'hour': current_hour,
        }
        
        return self._get_obs(), reward, terminated, truncated, info


# =============================================================================
# BASELINE THERMOSTAT CONTROLLER
# =============================================================================

class BaselineThermostat:
    """Rule-based thermostat with deadband and lockout constraints."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.setpoint = config['T_setpoint']
        self.deadband = config['T_deadband']
        self.lockout_time = config['lockout_time']
        
        self.runtime = self.lockout_time
        self.offtime = self.lockout_time
        self.last_action = 0
    
    def reset(self):
        """Reset controller state."""
        self.runtime = self.lockout_time
        self.offtime = self.lockout_time
        self.last_action = 0
    
    def get_action(self, T_in: float) -> int:
        """Get thermostat action based on temperature."""
        if T_in > self.setpoint + self.deadband:
            desired_action = 0
        elif T_in < self.setpoint - self.deadband:
            desired_action = 1
        else:
            desired_action = self.last_action
        
        if self.last_action == 1 and desired_action == 0:
            if self.runtime < self.lockout_time:
                desired_action = 1
        
        if self.last_action == 0 and desired_action == 1:
            if self.offtime < self.lockout_time:
                desired_action = 0
        
        if desired_action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.offtime += 1
            self.runtime = 0
        
        self.last_action = desired_action
        
        return desired_action


# =============================================================================
# TRAINING CALLBACK
# =============================================================================

class TrainingCallback(BaseCallback):
    """Callback for tracking training progress."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
    
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        if self.verbose:
            print(f"Rollout complete, timesteps: {self.num_timesteps}")


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_controller(
    env: SafetyHVACEnv,
    controller: Any,
    controller_name: str,
    use_model: bool = False
) -> Dict:
    """Evaluate a controller on the environment."""
    print(f"\nEvaluating {controller_name}...")
    
    obs, _ = env.reset()
    
    if not use_model:
        controller.reset()
    
    results = {
        'T_in': [],
        'T_out': [],
        'T_mass': [],
        'actions': [],
        'power_kw': [],
        'costs': [],
        'discomfort': [],
        'prices': [],
        'was_masked': [],
        'runtimes': [],
    }
    
    total_cost = 0
    total_discomfort = 0
    total_energy = 0
    current_runtime = 0
    
    done = False
    step = 0
    
    while not done:
        if use_model:
            action, _ = controller.predict(obs, deterministic=True)
            action = int(action)
        else:
            action = controller.get_action(env.T_in)
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        results['T_in'].append(info['T_in'])
        results['T_out'].append(info['T_out'])
        results['T_mass'].append(info['T_mass'])
        results['actions'].append(info['action'])
        results['power_kw'].append(info['power_kw'])
        results['costs'].append(info['cost'])
        results['discomfort'].append(info['discomfort'])
        results['prices'].append(info['price'])
        results['was_masked'].append(info['was_masked'])
        
        if info['action'] == 1:
            current_runtime += 1
        else:
            if current_runtime > 0:
                results['runtimes'].append(current_runtime)
            current_runtime = 0
        
        total_cost += info['cost']
        total_discomfort += info['discomfort']
        total_energy += info['power_kw'] * (env.config['dt'] / 3600)
        
        step += 1
        
        if step % 10000 == 0:
            print(f"  Step {step}, T_in: {info['T_in']:.1f}°C, Action: {info['action']}")
    
    if current_runtime > 0:
        results['runtimes'].append(current_runtime)
    
    for key in ['T_in', 'T_out', 'T_mass', 'actions', 'power_kw', 'costs', 'discomfort', 'prices', 'was_masked']:
        results[key] = np.array(results[key])
    
    results['total_cost'] = total_cost
    results['total_discomfort'] = total_discomfort
    results['total_energy'] = total_energy
    results['total_cycles'] = len(results['runtimes'])
    results['peak_power'] = results['power_kw'].max()
    
    peak_mask = results['prices'] == CONFIG['price_peak']
    results['avg_power_peak'] = results['power_kw'][peak_mask].mean() if peak_mask.any() else 0
    results['avg_power_offpeak'] = results['power_kw'][~peak_mask].mean() if (~peak_mask).any() else 0
    
    in_comfort = (results['T_in'] >= CONFIG['T_comfort_low']) & (results['T_in'] <= CONFIG['T_comfort_high'])
    results['comfort_percentage'] = in_comfort.mean() * 100
    
    print(f"  Total cost: ${total_cost:.2f}")
    print(f"  Total energy: {total_energy:.1f} kWh")
    print(f"  Total cycles: {results['total_cycles']}")
    print(f"  Comfort band percentage: {results['comfort_percentage']:.1f}%")
    print(f"  T_in range: {results['T_in'].min():.1f}°C to {results['T_in'].max():.1f}°C")
    
    return results


def evaluate_robustness(
    test_data: pd.DataFrame,
    model: PPO,
    config: Dict,
    r_multipliers: List[float]
) -> Dict[str, List[float]]:
    """Evaluate controllers under different thermal resistance multipliers."""
    print("\n" + "=" * 60)
    print("ROBUSTNESS EVALUATION")
    print("=" * 60)
    
    results = {
        'r_multiplier': r_multipliers,
        'baseline_cost': [],
        'pidrl_cost': [],
    }
    
    for r_mult in r_multipliers:
        print(f"\nR-multiplier: {r_mult}")
        
        robust_config = config.copy()
        robust_config['R_i'] = config['R_i'] * r_mult
        robust_config['R_w'] = config['R_w'] * r_mult
        robust_config['R_o'] = config['R_o'] * r_mult
        
        baseline_controller = BaselineThermostat(robust_config)
        env_baseline = SafetyHVACEnv(test_data, robust_config, is_training=False, randomization_scale=0.0)
        baseline_results = evaluate_controller(env_baseline, baseline_controller, "Baseline", use_model=False)
        results['baseline_cost'].append(baseline_results['total_cost'])
        
        env_pidrl = SafetyHVACEnv(test_data, robust_config, is_training=False, randomization_scale=0.0)
        pidrl_results = evaluate_controller(env_pidrl, model, "PI-DRL", use_model=True)
        results['pidrl_cost'].append(pidrl_results['total_cost'])
    
    return results


def generate_policy_heatmap_data(model: PPO, config: Dict) -> np.ndarray:
    """Generate heatmap data showing P(ON) vs (hour, T_out)."""
    hours = np.arange(24)
    T_outs = np.linspace(-10, 30, 41)
    
    heatmap = np.zeros((len(T_outs), len(hours)))
    
    for i, T_out in enumerate(T_outs):
        for j, hour in enumerate(hours):
            time_sin = np.sin(2 * np.pi * hour / 24)
            time_cos = np.cos(2 * np.pi * hour / 24)
            
            if config['peak_start'] <= hour < config['peak_end']:
                price = config['price_peak']
            else:
                price = config['price_offpeak']
            
            p_on_sum = 0
            n_samples = 20
            
            for T_in in np.linspace(18, 24, n_samples):
                T_in_norm = (T_in - 20.0) / 10.0
                T_out_norm = (T_out - 10.0) / 20.0
                T_mass = 0.7 * T_in + 0.3 * T_out
                T_mass_norm = (T_mass - 15.0) / 15.0
                price_norm = (price - 0.1) / 0.2
                
                obs = np.array([T_in_norm, T_out_norm, T_mass_norm, price_norm, time_sin, time_cos], dtype=np.float32)
                action, _ = model.predict(obs, deterministic=False)
                p_on_sum += int(action)
            
            heatmap[i, j] = p_on_sum / n_samples
    
    return heatmap, hours, T_outs


# =============================================================================
# FIGURE GENERATION
# =============================================================================

def generate_figures(
    baseline_results: Dict,
    pidrl_results: Dict,
    robustness_results: Dict,
    policy_heatmap: np.ndarray,
    hours: np.ndarray,
    T_outs: np.ndarray,
    output_dir: str
):
    """Generate all required figures."""
    print("\n" + "=" * 60)
    print("GENERATING FIGURES")
    print("=" * 60)
    
    # Figure 1: Micro Dynamics
    print("Generating Figure 1: Micro Dynamics...")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    start_idx = len(baseline_results['T_in']) // 4
    end_idx = start_idx + 240
    time_range = np.arange(end_idx - start_idx)
    
    ax1 = axes[0]
    ax1.plot(time_range, baseline_results['T_in'][start_idx:end_idx], 'b-', label='Baseline', linewidth=1.5)
    ax1.plot(time_range, pidrl_results['T_in'][start_idx:end_idx], 'r-', label='PI-DRL', linewidth=1.5)
    ax1.axhline(y=CONFIG['T_setpoint'], color='g', linestyle='--', label='Setpoint', linewidth=1)
    ax1.axhline(y=CONFIG['T_comfort_low'], color='orange', linestyle=':', label='Comfort Band', linewidth=1)
    ax1.axhline(y=CONFIG['T_comfort_high'], color='orange', linestyle=':', linewidth=1)
    ax1.fill_between(time_range, CONFIG['T_comfort_low'], CONFIG['T_comfort_high'], alpha=0.2, color='green')
    ax1.set_ylabel('Indoor Temperature (°C)', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.set_title('Micro Dynamics: 4-Hour Window', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.step(time_range, baseline_results['actions'][start_idx:end_idx], 'b-', where='post', label='Baseline', alpha=0.7)
    ax2.step(time_range, pidrl_results['actions'][start_idx:end_idx] + 0.05, 'r-', where='post', label='PI-DRL', alpha=0.7)
    ax2.set_xlabel('Time (minutes)', fontsize=12)
    ax2.set_ylabel('Action (0=OFF, 1=ON)', fontsize=12)
    ax2.set_yticks([0, 1])
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_1_Micro_Dynamics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Safety Verification
    print("Generating Figure 2: Safety Verification...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    max_rt = max(max(baseline_results['runtimes']) if baseline_results['runtimes'] else 60,
                 max(pidrl_results['runtimes']) if pidrl_results['runtimes'] else 60)
    bins = np.arange(0, min(max_rt + 5, 120), 1)
    
    ax1 = axes[0]
    ax1.hist(baseline_results['runtimes'], bins=bins, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(x=CONFIG['lockout_time'], color='red', linestyle='--', linewidth=2, label=f'Lockout ({CONFIG["lockout_time"]} min)')
    ax1.set_xlabel('ON Runtime Duration (minutes)', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Baseline Thermostat', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    if len(pidrl_results['runtimes']) > 0:
        ax2.hist(pidrl_results['runtimes'], bins=bins, alpha=0.7, color='red', edgecolor='black')
    ax2.axvline(x=CONFIG['lockout_time'], color='red', linestyle='--', linewidth=2, label=f'Lockout ({CONFIG["lockout_time"]} min)')
    
    pidrl_violations = sum(1 for r in pidrl_results['runtimes'] if r < CONFIG['lockout_time'])
    ax2.set_xlabel('ON Runtime Duration (minutes)', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title(f'PI-DRL (Violations < 15min: {pidrl_violations})', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_2_Safety_Verification.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Policy Heatmap
    print("Generating Figure 3: Policy Heatmap...")
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(policy_heatmap, aspect='auto', origin='lower',
                   extent=[0, 24, T_outs[0], T_outs[-1]], cmap='RdYlBu_r')
    
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Outdoor Temperature (°C)', fontsize=12)
    ax.set_title('PI-DRL Policy: P(ON) vs Hour and Outdoor Temperature', fontsize=14)
    ax.axvspan(CONFIG['peak_start'], CONFIG['peak_end'], alpha=0.2, color='red', label='Peak Hours')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('P(ON)', fontsize=12)
    ax.set_xticks(range(0, 25, 2))
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_3_Policy_Heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 4: Multi-Objective Radar Chart
    print("Generating Figure 4: Multi-Objective Radar Chart...")
    
    metrics = ['Cost', 'Comfort', 'Peak Load', 'Cycles', 'Energy']
    
    baseline_raw = [baseline_results['total_cost'], baseline_results['total_discomfort'],
                    baseline_results['peak_power'], baseline_results['total_cycles'], baseline_results['total_energy']]
    pidrl_raw = [pidrl_results['total_cost'], pidrl_results['total_discomfort'],
                 pidrl_results['peak_power'], pidrl_results['total_cycles'], pidrl_results['total_energy']]
    
    max_vals = [max(b, p) for b, p in zip(baseline_raw, pidrl_raw)]
    min_vals = [min(b, p) for b, p in zip(baseline_raw, pidrl_raw)]
    
    def normalize(vals, max_v, min_v):
        result = []
        for v, mx, mn in zip(vals, max_v, min_v):
            if mx == mn:
                result.append(0.5)
            else:
                result.append(1 - (v - mn) / (mx - mn))
        return result
    
    baseline_norm = normalize(baseline_raw, max_vals, min_vals)
    pidrl_norm = normalize(pidrl_raw, max_vals, min_vals)
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    baseline_norm += baseline_norm[:1]
    pidrl_norm += pidrl_norm[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    ax.plot(angles, baseline_norm, 'b-', linewidth=2, label='Baseline')
    ax.fill(angles, baseline_norm, 'b', alpha=0.25)
    ax.plot(angles, pidrl_norm, 'r-', linewidth=2, label='PI-DRL')
    ax.fill(angles, pidrl_norm, 'r', alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.set_title('Multi-Objective Performance Comparison\n(Higher = Better)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_4_Multi_Objective_Radar.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 5: Robustness
    print("Generating Figure 5: Robustness...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(robustness_results['r_multiplier'], robustness_results['baseline_cost'], 'b-o', linewidth=2, markersize=8, label='Baseline')
    ax.plot(robustness_results['r_multiplier'], robustness_results['pidrl_cost'], 'r-s', linewidth=2, markersize=8, label='PI-DRL')
    ax.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='Nominal')
    ax.set_xlabel('R-Multiplier', fontsize=12)
    ax.set_ylabel('Total Cost ($)', fontsize=12)
    ax.set_title('Robustness Analysis: Cost vs Thermal Resistance Variation', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_5_Robustness.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 6: Comfort Distribution
    print("Generating Figure 6: Comfort Distribution...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    parts = ax.violinplot([baseline_results['T_in'], pidrl_results['T_in']], positions=[1, 2], showmeans=True, showmedians=True)
    colors = ['blue', 'red']
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.6)
    
    ax.axhline(y=CONFIG['T_comfort_low'], color='orange', linestyle='--', linewidth=2, label='Comfort Band')
    ax.axhline(y=CONFIG['T_comfort_high'], color='orange', linestyle='--', linewidth=2)
    ax.axhline(y=CONFIG['T_setpoint'], color='green', linestyle='-', linewidth=2, label='Setpoint')
    ax.fill_between([0.5, 2.5], CONFIG['T_comfort_low'], CONFIG['T_comfort_high'], alpha=0.2, color='green')
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Baseline', 'PI-DRL'], fontsize=12)
    ax.set_ylabel('Indoor Temperature (°C)', fontsize=12)
    ax.set_title('Indoor Temperature Distribution', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_6_Comfort_Distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 7: Price Response
    print("Generating Figure 7: Price Response...")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    n_steps = len(baseline_results['power_kw'])
    hours_data = np.tile(np.arange(24), n_steps // 24 + 1)[:n_steps]
    
    baseline_hourly = pd.DataFrame({'hour': hours_data, 'power': baseline_results['power_kw']}).groupby('hour')['power'].mean()
    pidrl_hourly = pd.DataFrame({'hour': hours_data, 'power': pidrl_results['power_kw']}).groupby('hour')['power'].mean()
    
    hours_plot = np.arange(24)
    ax.bar(hours_plot - 0.2, baseline_hourly.reindex(hours_plot, fill_value=0), width=0.4, label='Baseline', color='blue', alpha=0.7)
    ax.bar(hours_plot + 0.2, pidrl_hourly.reindex(hours_plot, fill_value=0), width=0.4, label='PI-DRL', color='red', alpha=0.7)
    ax.axvspan(CONFIG['peak_start'] - 0.5, CONFIG['peak_end'] - 0.5, alpha=0.2, color='yellow', label='Peak Hours')
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Average Power (kW)', fontsize=12)
    ax.set_title('Average Power Consumption by Hour of Day', fontsize=14)
    ax.set_xticks(range(24))
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_7_Price_Response.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All figures generated successfully!")


# =============================================================================
# TABLE GENERATION
# =============================================================================

def generate_tables(baseline_results, pidrl_results, train_env, test_env_pidrl, config, output_dir):
    """Generate all required tables."""
    print("\n" + "=" * 60)
    print("GENERATING TABLES")
    print("=" * 60)
    
    # Table 1: System Parameters
    print("Generating Table 1: System Parameters...")
    params_data = {
        'Parameter': [
            'R_i (Indoor-Mass Resistance)', 'R_w (Wall Resistance)', 'R_o (Outdoor Resistance)',
            'C_in (Indoor Capacitance)', 'C_m (Mass Capacitance)', 'Q_hvac (Heating Power)',
            'Lockout Time', 'Setpoint', 'Deadband', 'Comfort Band Low', 'Comfort Band High',
            'PPO Learning Rate', 'PPO N Steps', 'PPO Batch Size', 'PPO N Epochs',
            'PPO Gamma', 'PPO GAE Lambda', 'PPO Clip Range', 'PPO Entropy Coef',
            'W_cost', 'W_disc', 'W_switch', 'W_peak', 'Domain Randomization Factor',
        ],
        'Value': [
            f"{config['R_i']:.4f} K/W", f"{config['R_w']:.4f} K/W", f"{config['R_o']:.4f} K/W",
            f"{config['C_in']:.0f} J/K", f"{config['C_m']:.0f} J/K", f"{config['Q_hvac']:.0f} W",
            f"{config['lockout_time']} min", f"{config['T_setpoint']}°C", f"±{config['T_deadband']}°C",
            f"{config['T_comfort_low']}°C", f"{config['T_comfort_high']}°C",
            f"{config['ppo_learning_rate']}", f"{config['ppo_n_steps']}", f"{config['ppo_batch_size']}",
            f"{config['ppo_n_epochs']}", f"{config['ppo_gamma']}", f"{config['ppo_gae_lambda']}",
            f"{config['ppo_clip_range']}", f"{config['ppo_ent_coef']}",
            f"{config['w_cost']}", f"{config['w_disc']}", f"{config['w_switch']}", f"{config['w_peak']}",
            f"±{config['domain_rand_factor'] * 100}%",
        ]
    }
    pd.DataFrame(params_data).to_csv(os.path.join(output_dir, 'Table_1_System_Parameters.csv'), index=False)
    
    # Table 2: Performance Summary
    print("Generating Table 2: Performance Summary...")
    perf_data = {
        'Controller': ['Baseline', 'PI-DRL'],
        'Total Cost ($)': [f"{baseline_results['total_cost']:.2f}", f"{pidrl_results['total_cost']:.2f}"],
        'Total Discomfort': [f"{baseline_results['total_discomfort']:.2f}", f"{pidrl_results['total_discomfort']:.2f}"],
        'Total Cycles': [baseline_results['total_cycles'], pidrl_results['total_cycles']],
        'Total Energy (kWh)': [f"{baseline_results['total_energy']:.2f}", f"{pidrl_results['total_energy']:.2f}"],
        'Comfort Band %': [f"{baseline_results['comfort_percentage']:.1f}%", f"{pidrl_results['comfort_percentage']:.1f}%"],
        'Mean T_in (°C)': [f"{baseline_results['T_in'].mean():.2f}", f"{pidrl_results['T_in'].mean():.2f}"],
    }
    pd.DataFrame(perf_data).to_csv(os.path.join(output_dir, 'Table_2_Performance_Summary.csv'), index=False)
    
    # Table 3: Grid Impact
    print("Generating Table 3: Grid Impact...")
    peak_reduction = 0
    if baseline_results['avg_power_peak'] > 0:
        peak_reduction = (1 - pidrl_results['avg_power_peak'] / baseline_results['avg_power_peak']) * 100
    
    grid_data = {
        'Controller': ['Baseline', 'PI-DRL'],
        'Avg Power Peak (kW)': [f"{baseline_results['avg_power_peak']:.3f}", f"{pidrl_results['avg_power_peak']:.3f}"],
        'Avg Power Off-Peak (kW)': [f"{baseline_results['avg_power_offpeak']:.3f}", f"{pidrl_results['avg_power_offpeak']:.3f}"],
        'Peak Power Reduction (%)': ['-', f"{peak_reduction:.1f}%"],
    }
    pd.DataFrame(grid_data).to_csv(os.path.join(output_dir, 'Table_3_Grid_Impact.csv'), index=False)
    
    # Table 4: Safety Shield Activity
    print("Generating Table 4: Safety Shield Activity...")
    train_stats = train_env.mask_stats
    test_stats = test_env_pidrl.mask_stats
    
    safety_data = {
        'Phase': ['Training', 'Testing'],
        'Total Timesteps': [train_stats['total_steps'], test_stats['total_steps']],
        'Masked OFF Actions': [train_stats['masked_off'], test_stats['masked_off']],
        'Masked ON Actions': [train_stats['masked_on'], test_stats['masked_on']],
        'Mask Active (%)': [
            f"{(train_stats['masked_off'] + train_stats['masked_on']) / max(1, train_stats['total_steps']) * 100:.2f}%",
            f"{(test_stats['masked_off'] + test_stats['masked_on']) / max(1, test_stats['total_steps']) * 100:.2f}%"
        ],
    }
    pd.DataFrame(safety_data).to_csv(os.path.join(output_dir, 'Table_4_Safety_Shield_Activity.csv'), index=False)
    
    print("All tables generated successfully!")


# =============================================================================
# CURRICULUM TRAINING FUNCTION
# =============================================================================

def train_with_curriculum(train_data: pd.DataFrame, config: Dict, output_dir: str) -> PPO:
    """Train PPO with curriculum-based domain randomization."""
    print("\n" + "=" * 60)
    print("CURRICULUM-BASED PI-DRL TRAINING")
    print("=" * 60)
    
    phases = [
        {'scale': 0.0, 'timesteps': config['train_timesteps_phase1'], 'name': 'Phase 1 (Nominal)'},
        {'scale': 0.10, 'timesteps': config['train_timesteps_phase2'], 'name': 'Phase 2 (±10%)'},
        {'scale': 0.15, 'timesteps': config['train_timesteps_phase3'], 'name': 'Phase 3 (±15%)'},
    ]
    
    model = None
    
    for phase in phases:
        print(f"\n{'='*40}")
        print(f"{phase['name']}: Training for {phase['timesteps']} timesteps")
        print(f"Randomization scale: {phase['scale']*100:.0f}%")
        print(f"{'='*40}")
        
        def make_env(scale=phase['scale']):
            return SafetyHVACEnv(train_data, config, is_training=True, randomization_scale=scale)
        
        vec_env = DummyVecEnv([make_env])
        
        if model is None:
            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=config['ppo_learning_rate'],
                n_steps=config['ppo_n_steps'],
                batch_size=config['ppo_batch_size'],
                n_epochs=config['ppo_n_epochs'],
                gamma=config['ppo_gamma'],
                gae_lambda=config['ppo_gae_lambda'],
                clip_range=config['ppo_clip_range'],
                ent_coef=config['ppo_ent_coef'],
                verbose=1,
                seed=42,
            )
        else:
            model.set_env(vec_env)
        
        callback = TrainingCallback(verbose=1)
        model.learn(total_timesteps=phase['timesteps'], callback=callback, progress_bar=False, reset_num_timesteps=False)
        
        print(f"{phase['name']} complete!")
    
    model.save(os.path.join(output_dir, "ppo_hvac_model"))
    print(f"\nModel saved to {output_dir}/ppo_hvac_model.zip")
    
    return model, vec_env.envs[0]


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    """Main execution pipeline."""
    print("\n" + "=" * 80)
    print("ROBUST, SAFETY-CRITICAL 2R2C PI-DRL CONTROLLER FOR RESIDENTIAL HVAC")
    print("(Improved with Normalized Rewards, Curriculum Training & Tuned PPO)")
    print("=" * 80)
    
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}/")
    
    # Step 1: Download and preprocess data
    data = download_and_load_data()
    train_data, test_data = split_data(data)
    
    # Step 2: Create test environments
    print("\n" + "=" * 60)
    print("STEP 2: CREATING ENVIRONMENTS")
    print("=" * 60)
    
    test_env_baseline = SafetyHVACEnv(test_data, CONFIG, is_training=False, randomization_scale=0.0)
    test_env_pidrl = SafetyHVACEnv(test_data, CONFIG, is_training=False, randomization_scale=0.0)
    
    print(f"Training data: {len(train_data)} timesteps")
    print(f"Testing data: {len(test_data)} timesteps")
    
    # Step 3: Train PI-DRL Controller with curriculum
    model, train_env_final = train_with_curriculum(train_data, CONFIG, output_dir)
    
    # Step 4: Evaluate Controllers
    print("\n" + "=" * 60)
    print("STEP 4: EVALUATING CONTROLLERS ON TEST SET")
    print("=" * 60)
    
    baseline = BaselineThermostat(CONFIG)
    baseline_results = evaluate_controller(test_env_baseline, baseline, "Baseline Thermostat", use_model=False)
    pidrl_results = evaluate_controller(test_env_pidrl, model, "PI-DRL (PPO)", use_model=True)
    
    # Step 5: Robustness Analysis
    r_multipliers = [0.8, 0.9, 1.0, 1.1, 1.2]
    robustness_results = evaluate_robustness(test_data, model, CONFIG, r_multipliers)
    
    # Step 6: Generate Policy Heatmap Data
    print("\n" + "=" * 60)
    print("GENERATING POLICY HEATMAP DATA")
    print("=" * 60)
    policy_heatmap, hours, T_outs = generate_policy_heatmap_data(model, CONFIG)
    
    # Step 7: Generate Figures
    generate_figures(baseline_results, pidrl_results, robustness_results, policy_heatmap, hours, T_outs, output_dir)
    
    # Step 8: Generate Tables
    generate_tables(baseline_results, pidrl_results, train_env_final, test_env_pidrl, CONFIG, output_dir)
    
    # Final Summary
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    
    print("\nGenerated Outputs:")
    print("-" * 40)
    for f in sorted(os.listdir(output_dir)):
        filepath = os.path.join(output_dir, f)
        size = os.path.getsize(filepath)
        print(f"  {f} ({size:,} bytes)")
    
    print("\nPerformance Comparison Summary:")
    print("-" * 55)
    print(f"{'Metric':<25} {'Baseline':>15} {'PI-DRL':>15}")
    print("-" * 55)
    print(f"{'Total Cost ($)':<25} {baseline_results['total_cost']:>15.2f} {pidrl_results['total_cost']:>15.2f}")
    print(f"{'Total Energy (kWh)':<25} {baseline_results['total_energy']:>15.2f} {pidrl_results['total_energy']:>15.2f}")
    print(f"{'Total Cycles':<25} {baseline_results['total_cycles']:>15} {pidrl_results['total_cycles']:>15}")
    print(f"{'Comfort Band %':<25} {baseline_results['comfort_percentage']:>14.1f}% {pidrl_results['comfort_percentage']:>14.1f}%")
    print(f"{'Mean T_in (°C)':<25} {baseline_results['T_in'].mean():>15.2f} {pidrl_results['T_in'].mean():>15.2f}")
    print(f"{'Avg Power Peak (kW)':<25} {baseline_results['avg_power_peak']:>15.3f} {pidrl_results['avg_power_peak']:>15.3f}")
    
    # Verify all outputs exist
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    
    expected_files = [
        'Figure_1_Micro_Dynamics.png', 'Figure_2_Safety_Verification.png', 'Figure_3_Policy_Heatmap.png',
        'Figure_4_Multi_Objective_Radar.png', 'Figure_5_Robustness.png', 'Figure_6_Comfort_Distribution.png',
        'Figure_7_Price_Response.png', 'Table_1_System_Parameters.csv', 'Table_2_Performance_Summary.csv',
        'Table_3_Grid_Impact.csv', 'Table_4_Safety_Shield_Activity.csv',
    ]
    
    all_exist = True
    for f in expected_files:
        filepath = os.path.join(output_dir, f)
        if os.path.exists(filepath):
            print(f"  ✓ {f}")
        else:
            print(f"  ✗ {f} - MISSING!")
            all_exist = False
    
    if all_exist:
        print("\n✓ All required outputs generated successfully!")
    else:
        print("\n✗ Some outputs are missing!")
    
    return baseline_results, pidrl_results


if __name__ == "__main__":
    baseline_results, pidrl_results = main()
