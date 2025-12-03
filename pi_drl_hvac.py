#!/usr/bin/env python3
"""
Robust, Safety-Critical 2R2C Physics-Informed Deep Reinforcement Learning (PI-DRL)
Framework for Residential HVAC Control

A publication-ready implementation for Applied Energy (Elsevier) case study.

Author: Research Implementation
License: MIT
"""

import os
import io
import zipfile
import warnings
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import random

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

import requests

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# =============================================================================
# GLOBAL CONSTANTS AND HYPERPARAMETERS
# =============================================================================

# Random seeds for reproducibility
RANDOM_SEED = 42

# Physical parameters (2R2C model) - Nominal values
# Units: R in K/kW, C in kJ/K
# Parameters tuned for realistic cycling behavior in heating mode
R_I_NOM = 1.0      # Internal resistance (air-to-mass) [K/kW]
R_W_NOM = 8.0      # Wall/window resistance (air-to-outdoor) [K/kW] - high insulation
R_O_NOM = 10.0     # Outer resistance (mass-to-outdoor) [K/kW]
C_IN_NOM = 1000.0  # Indoor air thermal capacity [kJ/K]
C_M_NOM = 20000.0  # Thermal mass capacity [kJ/K] - heavy mass for cycling

# HVAC system parameters
Q_HVAC_NOMINAL = 4.0  # Heating capacity [kW]
LOCKOUT_TIME = 15     # Minimum ON/OFF time [minutes]

# Comfort parameters
T_SETPOINT = 21.0     # Setpoint temperature [°C]
T_DEADBAND = 1.5      # Deadband [°C]
T_COMFORT_MIN = 19.5  # Comfort zone minimum [°C]
T_COMFORT_MAX = 24.0  # Comfort zone maximum [°C]

# Time-of-Use pricing [$/kWh]
PRICE_PEAK = 0.30
PRICE_OFFPEAK = 0.10
PEAK_START_HOUR = 16
PEAK_END_HOUR = 21

# Reward weights (scaled for stable training)
LAMBDA_COST = 10.0         # Cost weight (normalized)
LAMBDA_DISCOMFORT = 1.0    # Discomfort weight 
LAMBDA_PENALTY = 5.0       # Hard violation penalty

# Sensor noise standard deviation
SENSOR_NOISE_STD = 0.1

# Training parameters
EPISODE_LENGTH_DAYS = 7
TOTAL_TIMESTEPS = 500000  # Reduced for faster execution
DOMAIN_RANDOMIZATION_RANGE = 0.15  # ±15%

# PPO hyperparameters
PPO_LEARNING_RATE = 3e-4
PPO_GAMMA = 0.99
PPO_N_STEPS = 2048
PPO_BATCH_SIZE = 64
PPO_N_EPOCHS = 10
PPO_CLIP_RANGE = 0.2
PPO_ENT_COEF = 0.01

# Simulation time step
DT_SECONDS = 60  # 1 minute
DT_HOURS = DT_SECONDS / 3600.0

# Data URL
DATA_URL = "https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip"

# Output directory
OUTPUT_DIR = "output"


def set_seeds(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


def setup_plotting_style():
    """Setup matplotlib style for publication-quality figures."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    sns.set_palette("deep")


# =============================================================================
# DATA PIPELINE
# =============================================================================

@dataclass
class HVACData:
    """Container for processed HVAC data."""
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    full_df: pd.DataFrame


def download_and_extract_data() -> Dict[str, pd.DataFrame]:
    """Download and extract data from GitHub repository."""
    print("Downloading dataset from GitHub...")
    
    response = requests.get(DATA_URL, stream=True, timeout=120)
    response.raise_for_status()
    
    zip_buffer = io.BytesIO(response.content)
    
    dataframes = {}
    with zipfile.ZipFile(zip_buffer, 'r') as zf:
        file_list = zf.namelist()
        print(f"Files in archive: {file_list}")
        
        for filename in file_list:
            if filename.endswith('.csv'):
                with zf.open(filename) as f:
                    df = pd.read_csv(f)
                    # Extract base filename without path
                    base_name = os.path.basename(filename)
                    dataframes[base_name] = df
                    print(f"Loaded {base_name}: {len(df)} rows")
    
    return dataframes


def preprocess_data(dataframes: Dict[str, pd.DataFrame]) -> HVACData:
    """Preprocess and merge data sources."""
    print("\nPreprocessing data...")
    
    # Look for hourly weather data specifically
    climate_df = None
    
    for name, df in dataframes.items():
        name_lower = name.lower()
        if 'hourlyweather' in name_lower or 'climate_hourly' in name_lower:
            climate_df = df.copy()
            print(f"Found hourly weather data: {name}")
            break
    
    if climate_df is None:
        for name, df in dataframes.items():
            name_lower = name.lower()
            if 'climate' in name_lower and 'normal' not in name_lower:
                climate_df = df.copy()
                print(f"Found climate data: {name}")
                break
    
    if climate_df is None:
        raise ValueError("Could not find climate data in the downloaded files")
    
    print(f"\nClimate data columns: {climate_df.columns.tolist()}")
    
    # Find timestamp column - look for Date/Time or similar
    timestamp_col = None
    for col in climate_df.columns:
        col_lower = col.lower()
        if 'date/time' in col_lower or 'datetime' in col_lower:
            timestamp_col = col
            break
    
    if timestamp_col is None:
        for col in climate_df.columns:
            col_lower = col.lower()
            if 'time' in col_lower or 'date' in col_lower:
                timestamp_col = col
                break
    
    if timestamp_col is None:
        timestamp_col = climate_df.columns[0]
    
    # Find temperature column - specifically look for 'Temp (C)' not flags
    temp_col = None
    for col in climate_df.columns:
        col_lower = col.lower()
        # Look for temperature column but not flag columns
        if 'temp' in col_lower and '(c)' in col_lower and 'flag' not in col_lower and 'dew' not in col_lower:
            temp_col = col
            break
    
    if temp_col is None:
        # Fallback: look for any temp column without flag
        for col in climate_df.columns:
            col_lower = col.lower()
            if 'temp' in col_lower and 'flag' not in col_lower and 'dew' not in col_lower:
                temp_col = col
                break
    
    if temp_col is None:
        raise ValueError("Could not find temperature column in climate data")
    
    print(f"Using timestamp column: {timestamp_col}")
    print(f"Using temperature column: {temp_col}")
    
    # Process climate data
    climate_df[timestamp_col] = pd.to_datetime(climate_df[timestamp_col], errors='coerce')
    climate_df = climate_df.dropna(subset=[timestamp_col])
    climate_df = climate_df.set_index(timestamp_col)
    climate_df = climate_df.sort_index()
    
    # Get temperature data and convert to numeric
    climate_df = climate_df[[temp_col]].copy()
    climate_df = climate_df.rename(columns={temp_col: 'T_out'})
    climate_df['T_out'] = pd.to_numeric(climate_df['T_out'], errors='coerce')
    climate_df = climate_df.dropna()
    
    print(f"Climate data before resampling: {len(climate_df)} rows")
    print(f"T_out range: {climate_df['T_out'].min():.1f}°C to {climate_df['T_out'].max():.1f}°C")
    
    if len(climate_df) == 0:
        raise ValueError("No valid climate data after processing")
    
    # Ensure index is a proper DatetimeIndex
    if not isinstance(climate_df.index, pd.DatetimeIndex):
        climate_df.index = pd.DatetimeIndex(climate_df.index)
    
    # Resample to 1-minute resolution
    print("Resampling climate data to 1-minute resolution...")
    climate_1min = climate_df.resample('1min').interpolate(method='time')
    climate_1min = climate_1min.dropna()
    
    print(f"Climate data after resampling: {len(climate_1min)} rows")
    print(f"Date range: {climate_1min.index.min()} to {climate_1min.index.max()}")
    
    if len(climate_1min) == 0:
        raise ValueError("No valid climate data after resampling")
    
    # Create Time-of-Use price signal
    climate_1min['Price'] = climate_1min.index.hour.map(
        lambda h: PRICE_PEAK if PEAK_START_HOUR <= h < PEAK_END_HOUR else PRICE_OFFPEAK
    )
    
    # Add time features
    hour_of_day = climate_1min.index.hour + climate_1min.index.minute / 60.0
    climate_1min['time_sin'] = np.sin(2 * np.pi * hour_of_day / 24.0)
    climate_1min['time_cos'] = np.cos(2 * np.pi * hour_of_day / 24.0)
    
    # Remove any remaining NaN values
    climate_1min = climate_1min.dropna()
    
    # Train/test split - use middle portion for testing to get varied seasons
    # This ensures test set includes transitional weather (spring/fall)
    n_total = len(climate_1min)
    n_test = int(0.2 * n_total)
    
    # Use middle 20% for testing (covers fall season), rest for training
    test_start = int(0.4 * n_total)
    test_end = test_start + n_test
    
    test_df = climate_1min.iloc[test_start:test_end].copy()
    train_df = pd.concat([
        climate_1min.iloc[:test_start],
        climate_1min.iloc[test_end:]
    ]).copy()
    
    print(f"\nTrain set: {len(train_df)} timesteps ({len(train_df)/(60*24):.1f} days)")
    print(f"Test set: {len(test_df)} timesteps ({len(test_df)/(60*24):.1f} days)")
    print(f"Test set T_out range: {test_df['T_out'].min():.1f}°C to {test_df['T_out'].max():.1f}°C")
    
    return HVACData(train_df=train_df, test_df=test_df, full_df=climate_1min)


# =============================================================================
# 2R2C THERMAL MODEL
# =============================================================================

class ThermalModel2R2C:
    """Second-order 2R2C thermal model for building simulation."""
    
    def __init__(
        self,
        R_i: float = R_I_NOM,
        R_w: float = R_W_NOM,
        R_o: float = R_O_NOM,
        C_in: float = C_IN_NOM,
        C_m: float = C_M_NOM,
        dt: float = DT_SECONDS
    ):
        """
        Initialize thermal model.
        
        Args:
            R_i: Internal resistance (air-to-mass) [K/kW]
            R_w: Wall/window resistance (air-to-outdoor) [K/kW]
            R_o: Outer resistance (mass-to-outdoor) [K/kW]
            C_in: Indoor air thermal capacity [kJ/K]
            C_m: Thermal mass capacity [kJ/K]
            dt: Time step [seconds]
        """
        self.R_i = R_i
        self.R_w = R_w
        self.R_o = R_o
        self.C_in = C_in
        self.C_m = C_m
        self.dt = dt  # seconds
        
    def step(
        self,
        T_in: float,
        T_mass: float,
        T_out: float,
        Q_hvac: float
    ) -> Tuple[float, float]:
        """
        Perform one time step of the thermal model.
        
        The 2R2C model equations:
        C_in * dT_in/dt = (T_mass - T_in)/R_i + (T_out - T_in)/R_w + Q_hvac
        C_m * dT_mass/dt = (T_in - T_mass)/R_i + (T_out - T_mass)/R_o
        
        Args:
            T_in: Current indoor temperature [°C]
            T_mass: Current thermal mass temperature [°C]
            T_out: Outdoor temperature [°C]
            Q_hvac: HVAC heating power [kW]
            
        Returns:
            Tuple of (new T_in, new T_mass)
        """
        # Heat flows [kW]
        Q_im = (T_mass - T_in) / self.R_i      # Mass to air
        Q_iw = (T_out - T_in) / self.R_w       # Outdoor to air through wall
        Q_mo = (T_out - T_mass) / self.R_o     # Outdoor to mass
        Q_mi = (T_in - T_mass) / self.R_i      # Air to mass
        
        # Temperature derivatives [K/s]
        dT_in_dt = (Q_im + Q_iw + Q_hvac) / self.C_in  # kW / (kJ/K) = K/s
        dT_mass_dt = (Q_mi + Q_mo) / self.C_m
        
        # Forward Euler integration
        T_in_new = T_in + dT_in_dt * self.dt
        T_mass_new = T_mass + dT_mass_dt * self.dt
        
        return T_in_new, T_mass_new


# =============================================================================
# GYMNASIUM ENVIRONMENT WITH SAFETY LAYER
# =============================================================================

class SafetyHVACEnv(gym.Env):
    """
    Custom Gymnasium environment for HVAC control with 2R2C physics
    and safety constraints (compressor lockout).
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        data_df: pd.DataFrame,
        episode_length_minutes: int = EPISODE_LENGTH_DAYS * 24 * 60,
        randomize_physics: bool = True,
        randomize_start: bool = True,
        is_training: bool = True
    ):
        """
        Initialize the HVAC environment.
        
        Args:
            data_df: DataFrame with T_out, Price, time_sin, time_cos
            episode_length_minutes: Length of each episode in minutes
            randomize_physics: Whether to apply domain randomization
            randomize_start: Whether to randomly sample starting point
            is_training: Training mode flag
        """
        super().__init__()
        
        self.data_df = data_df.reset_index(drop=True)
        self.n_timesteps = len(self.data_df)
        self.episode_length = min(episode_length_minutes, self.n_timesteps)
        self.randomize_physics = randomize_physics
        self.randomize_start = randomize_start
        self.is_training = is_training
        
        # Action space: 0 = OFF, 1 = ON
        self.action_space = spaces.Discrete(2)
        
        # Observation space: [T_in_norm, T_out_norm, T_mass_norm, Price_norm, time_sin, time_cos]
        # All normalized to roughly [-2, 2] range
        self.observation_space = spaces.Box(
            low=np.array([-3, -3, -3, -2, -1, -1], dtype=np.float32),
            high=np.array([3, 3, 3, 2, 1, 1], dtype=np.float32),
            dtype=np.float32
        )
        
        # Initialize state variables
        self._reset_state()
        
        # Safety tracking
        self.total_on_blocked = 0
        self.total_off_blocked = 0
        self.total_steps = 0
        
    def _reset_state(self):
        """Reset internal state variables."""
        self.current_step = 0
        self.episode_start_idx = 0
        
        # Thermal model with nominal or randomized parameters
        self._init_thermal_model()
        
        # Temperature states
        self.T_in_true = T_SETPOINT  # Start at setpoint
        self.T_mass = T_SETPOINT
        
        # HVAC state
        self.hvac_on = False
        self.runtime = 0  # Minutes since switched ON
        self.offtime = LOCKOUT_TIME  # Start with offtime satisfied
        
        # Tracking
        self.prev_action = 0
        
    def _init_thermal_model(self):
        """Initialize thermal model with optional domain randomization."""
        if self.randomize_physics and self.is_training:
            # Apply ±15% randomization
            factor = 1.0 + DOMAIN_RANDOMIZATION_RANGE
            R_i = R_I_NOM * np.random.uniform(1/factor, factor)
            R_w = R_W_NOM * np.random.uniform(1/factor, factor)
            R_o = R_O_NOM * np.random.uniform(1/factor, factor)
            C_in = C_IN_NOM * np.random.uniform(1/factor, factor)
            C_m = C_M_NOM * np.random.uniform(1/factor, factor)
        else:
            R_i, R_w, R_o = R_I_NOM, R_W_NOM, R_O_NOM
            C_in, C_m = C_IN_NOM, C_M_NOM
            
        self.thermal_model = ThermalModel2R2C(R_i, R_w, R_o, C_in, C_m)
        
    def set_r_multiplier(self, multiplier: float):
        """Set R-value multiplier for robustness testing."""
        self.thermal_model = ThermalModel2R2C(
            R_i=R_I_NOM * multiplier,
            R_w=R_W_NOM * multiplier,
            R_o=R_O_NOM * multiplier,
            C_in=C_IN_NOM,
            C_m=C_M_NOM
        )
    
    def reset(self, seed=None, options=None):
        """Reset the environment."""
        super().reset(seed=seed)
        
        if self.randomize_start and self.is_training:
            # Random starting point (ensure full episode fits)
            max_start = max(0, self.n_timesteps - self.episode_length - 1)
            self.episode_start_idx = np.random.randint(0, max_start + 1) if max_start > 0 else 0
        else:
            self.episode_start_idx = 0
            
        self._reset_state()
        
        # Set initial temperature based on outdoor temperature
        T_out_init = self.data_df.iloc[self.episode_start_idx]['T_out']
        # Initialize indoor temp between outdoor and setpoint
        self.T_in_true = 0.7 * T_SETPOINT + 0.3 * T_out_init
        self.T_mass = self.T_in_true
        
        return self._get_observation(), {}
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation with sensor noise and normalization."""
        idx = self.episode_start_idx + self.current_step
        idx = min(idx, self.n_timesteps - 1)
        
        row = self.data_df.iloc[idx]
        
        # Add sensor noise to indoor temperature
        T_in_obs = self.T_in_true + np.random.normal(0, SENSOR_NOISE_STD)
        
        # Normalize observations to roughly [-1, 1] range for stable training
        # Temperature normalization: (T - 20) / 15 maps ~5-35°C to ~[-1, 1]
        obs = np.array([
            (T_in_obs - 20.0) / 15.0,
            (row['T_out'] - 10.0) / 20.0,  # Outdoor temp (centered around 10)
            (self.T_mass - 20.0) / 15.0,
            (row['Price'] - 0.2) / 0.1,    # Price: maps 0.1-0.3 to [-1, 1]
            row['time_sin'],               # Already in [-1, 1]
            row['time_cos']                # Already in [-1, 1]
        ], dtype=np.float32)
        
        return obs
    
    def _apply_safety_mask(self, action: int) -> Tuple[int, bool, str]:
        """
        Apply safety layer to mask invalid actions.
        
        Returns:
            Tuple of (masked_action, was_masked, mask_type)
        """
        was_masked = False
        mask_type = ""
        
        if action == 1 and not self.hvac_on:
            # Trying to turn ON
            if self.offtime < LOCKOUT_TIME:
                action = 0  # Block ON
                was_masked = True
                mask_type = "on_blocked"
                self.total_on_blocked += 1
                
        elif action == 0 and self.hvac_on:
            # Trying to turn OFF
            if self.runtime < LOCKOUT_TIME:
                action = 1  # Block OFF
                was_masked = True
                mask_type = "off_blocked"
                self.total_off_blocked += 1
                
        return action, was_masked, mask_type
    
    def step(self, action: int):
        """Execute one environment step."""
        self.total_steps += 1
        
        # Apply safety mask
        action, was_masked, mask_type = self._apply_safety_mask(action)
        
        # Get current data
        idx = self.episode_start_idx + self.current_step
        idx = min(idx, self.n_timesteps - 1)
        row = self.data_df.iloc[idx]
        
        T_out = row['T_out']
        price = row['Price']
        
        # Update HVAC state and timers
        if action == 1:
            if not self.hvac_on:
                self.hvac_on = True
                self.runtime = 0
            self.runtime += 1
            self.offtime = 0
            Q_hvac = Q_HVAC_NOMINAL
        else:
            if self.hvac_on:
                self.hvac_on = False
                self.offtime = 0
            self.offtime += 1
            self.runtime = 0
            Q_hvac = 0.0
        
        # Update thermal model
        self.T_in_true, self.T_mass = self.thermal_model.step(
            self.T_in_true, self.T_mass, T_out, Q_hvac
        )
        
        # Calculate reward components
        power_kw = action * Q_HVAC_NOMINAL
        cost_t = power_kw * price * DT_HOURS  # $/timestep
        
        # Discomfort: squared deviation from setpoint, normalized
        temp_deviation = self.T_in_true - T_SETPOINT
        discomfort_t = temp_deviation ** 2
        
        # Comfort band penalty (hard constraint)
        penalty_t = 0.0
        if self.T_in_true < T_COMFORT_MIN or self.T_in_true > T_COMFORT_MAX:
            penalty_t = 1.0
        
        # Total reward (scaled for stable training)
        # cost_t is typically ~0.001-0.02, discomfort_t ~0-25, penalty_t 0 or 1
        reward = -(
            LAMBDA_COST * cost_t +           # ~0.01-0.2
            LAMBDA_DISCOMFORT * discomfort_t / 10.0 +  # ~0-2.5 (normalized)
            LAMBDA_PENALTY * penalty_t       # 0 or 5
        )
        
        # Check termination
        self.current_step += 1
        terminated = (self.current_step >= self.episode_length)
        truncated = (self.episode_start_idx + self.current_step >= self.n_timesteps)
        
        # Info dict
        info = {
            'T_in_true': self.T_in_true,
            'T_mass': self.T_mass,
            'T_out': T_out,
            'power_kw': power_kw,
            'price': price,
            'cost': cost_t,
            'discomfort': discomfort_t,
            'penalty': penalty_t,
            'action': action,
            'was_masked': was_masked,
            'mask_type': mask_type,
            'hvac_on': self.hvac_on,
            'runtime': self.runtime,
            'offtime': self.offtime,
        }
        
        self.prev_action = action
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def get_action_mask(self) -> np.ndarray:
        """Get action mask for PPO (True = valid action)."""
        mask = np.ones(2, dtype=bool)
        
        if not self.hvac_on and self.offtime < LOCKOUT_TIME:
            mask[1] = False  # Cannot turn ON
        if self.hvac_on and self.runtime < LOCKOUT_TIME:
            mask[0] = False  # Cannot turn OFF
            
        return mask


class MaskedPPOCallback(BaseCallback):
    """Callback for tracking training progress."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        if len(self.model.ep_info_buffer) > 0:
            ep_info = self.model.ep_info_buffer[-1]
            if 'r' in ep_info:
                self.episode_rewards.append(ep_info['r'])
            if 'l' in ep_info:
                self.episode_lengths.append(ep_info['l'])


# =============================================================================
# BASELINE THERMOSTAT CONTROLLER
# =============================================================================

class BaselineThermostat:
    """Dead-band thermostat controller with lockout constraints."""
    
    def __init__(
        self,
        setpoint: float = T_SETPOINT,
        deadband: float = T_DEADBAND,
        lockout_time: int = LOCKOUT_TIME
    ):
        self.setpoint = setpoint
        self.deadband = deadband
        self.lockout_time = lockout_time
        self.upper_bound = setpoint + deadband
        self.lower_bound = setpoint - deadband
        
        # State
        self.hvac_on = False
        self.runtime = 0
        self.offtime = lockout_time  # Start satisfied
        
    def reset(self):
        """Reset controller state."""
        self.hvac_on = False
        self.runtime = 0
        self.offtime = self.lockout_time
        
    def get_action(self, T_in: float) -> Tuple[int, bool, str]:
        """
        Get thermostat action based on temperature.
        
        Returns:
            Tuple of (action, was_masked, mask_type)
        """
        # Determine desired action based on temperature
        if T_in > self.upper_bound:
            desired_action = 0  # Turn OFF
        elif T_in < self.lower_bound:
            desired_action = 1  # Turn ON
        else:
            # Keep current state
            desired_action = 1 if self.hvac_on else 0
        
        # Apply lockout constraints
        was_masked = False
        mask_type = ""
        
        if desired_action == 1 and not self.hvac_on:
            if self.offtime < self.lockout_time:
                desired_action = 0
                was_masked = True
                mask_type = "on_blocked"
        elif desired_action == 0 and self.hvac_on:
            if self.runtime < self.lockout_time:
                desired_action = 1
                was_masked = True
                mask_type = "off_blocked"
        
        return desired_action, was_masked, mask_type
    
    def update_state(self, action: int):
        """Update internal state after action."""
        if action == 1:
            if not self.hvac_on:
                self.hvac_on = True
                self.runtime = 0
            self.runtime += 1
            self.offtime = 0
        else:
            if self.hvac_on:
                self.hvac_on = False
                self.offtime = 0
            self.offtime += 1
            self.runtime = 0


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_controller(
    env: SafetyHVACEnv,
    policy,
    is_rl: bool = True,
    use_full_horizon: bool = True
) -> Dict[str, Any]:
    """
    Evaluate a controller over the environment.
    
    Args:
        env: HVAC environment
        policy: Either PPO model or BaselineThermostat
        is_rl: Whether policy is RL model
        use_full_horizon: Whether to run full horizon
        
    Returns:
        Dictionary of evaluation results
    """
    results = {
        'T_in': [],
        'T_mass': [],
        'T_out': [],
        'actions': [],
        'power_kw': [],
        'price': [],
        'cost': [],
        'timestamps': [],
        'hour_of_day': [],
        'was_masked': [],
        'mask_type': [],
        'runtime_history': [],
    }
    
    obs, _ = env.reset()
    
    if not is_rl:
        policy.reset()
    
    done = False
    step_count = 0
    max_steps = env.n_timesteps if use_full_horizon else env.episode_length
    
    on_blocked = 0
    off_blocked = 0
    
    # Track ON cycles
    cycle_runtimes = []
    current_runtime = 0
    was_on = False
    
    while not done and step_count < max_steps:
        if is_rl:
            action, _ = policy.predict(obs, deterministic=True)
            action = int(action)
        else:
            T_in_noisy = obs[0]
            action, was_masked, mask_type = policy.get_action(T_in_noisy)
            policy.update_state(action)
            if was_masked:
                if mask_type == "on_blocked":
                    on_blocked += 1
                elif mask_type == "off_blocked":
                    off_blocked += 1
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Track cycles
        if info['action'] == 1:
            current_runtime += 1
            was_on = True
        else:
            if was_on and current_runtime > 0:
                cycle_runtimes.append(current_runtime)
            current_runtime = 0
            was_on = False
        
        # Record results
        results['T_in'].append(info['T_in_true'])
        results['T_mass'].append(info['T_mass'])
        results['T_out'].append(info['T_out'])
        results['actions'].append(info['action'])
        results['power_kw'].append(info['power_kw'])
        results['price'].append(info['price'])
        results['cost'].append(info['cost'])
        results['was_masked'].append(info['was_masked'])
        results['mask_type'].append(info['mask_type'])
        
        # Compute hour of day from time features
        idx = env.episode_start_idx + step_count
        if idx < len(env.data_df):
            row = env.data_df.iloc[idx]
            # Use time features to recover hour
            time_sin = row['time_sin']
            time_cos = row['time_cos']
            # Recover hour from sin/cos using arctan2
            hour_rad = np.arctan2(time_sin, time_cos)
            hour = hour_rad * 24 / (2 * np.pi)
            if hour < 0:
                hour += 24
        else:
            hour = 0
        results['hour_of_day'].append(hour)
        
        if is_rl:
            if info['was_masked']:
                if info['mask_type'] == "on_blocked":
                    on_blocked += 1
                elif info['mask_type'] == "off_blocked":
                    off_blocked += 1
        
        step_count += 1
    
    # Add final cycle if ended while ON
    if was_on and current_runtime > 0:
        cycle_runtimes.append(current_runtime)
    
    results['cycle_runtimes'] = cycle_runtimes
    results['on_blocked'] = on_blocked
    results['off_blocked'] = off_blocked
    results['total_steps'] = step_count
    
    # Compute summary metrics
    results['T_in'] = np.array(results['T_in'])
    results['actions'] = np.array(results['actions'])
    results['power_kw'] = np.array(results['power_kw'])
    results['price'] = np.array(results['price'])
    results['cost'] = np.array(results['cost'])
    results['hour_of_day'] = np.array(results['hour_of_day'])
    
    # Total cost
    results['total_cost'] = np.sum(results['cost'])
    
    # Total discomfort
    results['total_discomfort'] = np.sum((results['T_in'] - T_SETPOINT) ** 2) * DT_HOURS
    
    # Total cycles (ON→OFF transitions)
    results['total_cycles'] = len(cycle_runtimes)
    
    # Total energy [kWh]
    results['total_energy'] = np.sum(results['power_kw']) * DT_HOURS
    
    # Peak load (max power over 1-hour averaging)
    if len(results['power_kw']) >= 60:
        hourly_power = np.convolve(results['power_kw'], np.ones(60)/60, mode='valid')
        results['peak_load'] = np.max(hourly_power) if len(hourly_power) > 0 else np.max(results['power_kw'])
    else:
        results['peak_load'] = np.max(results['power_kw'])
    
    return results


def evaluate_robustness(
    env: SafetyHVACEnv,
    baseline: BaselineThermostat,
    ppo_model: PPO,
    r_multipliers: List[float]
) -> Dict[str, List[float]]:
    """Evaluate controllers across different R-value multipliers."""
    results = {
        'r_multiplier': r_multipliers,
        'baseline_cost': [],
        'pidrl_cost': [],
    }
    
    for mult in r_multipliers:
        print(f"  Testing R-multiplier = {mult:.1f}")
        
        # Set R-multiplier
        env.set_r_multiplier(mult)
        
        # Evaluate baseline
        baseline_results = evaluate_controller(env, baseline, is_rl=False)
        results['baseline_cost'].append(baseline_results['total_cost'])
        
        # Evaluate PI-DRL
        env.reset()
        pidrl_results = evaluate_controller(env, ppo_model, is_rl=True)
        results['pidrl_cost'].append(pidrl_results['total_cost'])
        
    # Reset to nominal
    env.set_r_multiplier(1.0)
    
    return results


# =============================================================================
# FIGURE GENERATION FUNCTIONS
# =============================================================================

def plot_figure_1_micro_dynamics(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Figure 1: Micro-Dynamics (4-hour zoom)."""
    setup_plotting_style()
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    
    # Select 4-hour window (240 minutes)
    window_start = min(len(baseline_results['T_in']) // 4, 1000)
    window_end = window_start + 240
    
    time_minutes = np.arange(window_end - window_start)
    time_hours = time_minutes / 60.0
    
    T_in_baseline = baseline_results['T_in'][window_start:window_end]
    T_in_pidrl = pidrl_results['T_in'][window_start:window_end]
    actions_baseline = baseline_results['actions'][window_start:window_end]
    actions_pidrl = pidrl_results['actions'][window_start:window_end]
    
    # Top subplot: Temperature
    ax1 = axes[0]
    ax1.fill_between(time_hours, T_SETPOINT - T_DEADBAND, T_SETPOINT + T_DEADBAND,
                     alpha=0.2, color='green', label='Comfort Zone')
    ax1.axhline(y=T_SETPOINT, color='gray', linestyle='--', linewidth=1, label='Setpoint')
    ax1.plot(time_hours, T_in_baseline, 'b-', linewidth=1.5, label='Baseline', alpha=0.8)
    ax1.plot(time_hours, T_in_pidrl, 'r-', linewidth=1.5, label='PI-DRL', alpha=0.8)
    ax1.set_ylabel('Indoor Temperature [°C]')
    ax1.legend(loc='upper right', ncol=2)
    ax1.set_ylim([T_COMFORT_MIN - 1, T_COMFORT_MAX + 1])
    ax1.set_title('(a) Temperature Dynamics')
    
    # Bottom subplot: Actions
    ax2 = axes[1]
    ax2.step(time_hours, actions_baseline + 0.02, 'b-', linewidth=1.5, 
             where='post', label='Baseline', alpha=0.8)
    ax2.step(time_hours, actions_pidrl - 0.02, 'r-', linewidth=1.5,
             where='post', label='PI-DRL', alpha=0.8)
    ax2.set_xlabel('Time [hours]')
    ax2.set_ylabel('HVAC Action')
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['OFF', 'ON'])
    ax2.legend(loc='upper right')
    ax2.set_title('(b) HVAC Actions')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_2_safety_verification(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Figure 2: Safety Verification (Compressor Runtime Histogram)."""
    setup_plotting_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Baseline histogram
    ax1 = axes[0]
    runtimes_baseline = baseline_results['cycle_runtimes']
    if len(runtimes_baseline) > 0:
        bins = np.arange(0, max(runtimes_baseline) + 5, 2)
        ax1.hist(runtimes_baseline, bins=bins, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(x=LOCKOUT_TIME, color='red', linestyle='--', linewidth=2, 
                label=f'Lockout ({LOCKOUT_TIME} min)')
    ax1.set_xlabel('Cycle Runtime [minutes]')
    ax1.set_ylabel('Frequency')
    ax1.set_title('(a) Baseline Thermostat')
    ax1.legend()
    
    # PI-DRL histogram
    ax2 = axes[1]
    runtimes_pidrl = pidrl_results['cycle_runtimes']
    if len(runtimes_pidrl) > 0:
        bins = np.arange(0, max(runtimes_pidrl) + 5, 2)
        ax2.hist(runtimes_pidrl, bins=bins, color='indianred', edgecolor='black', alpha=0.7)
    ax2.axvline(x=LOCKOUT_TIME, color='red', linestyle='--', linewidth=2,
                label=f'Lockout ({LOCKOUT_TIME} min)')
    ax2.set_xlabel('Cycle Runtime [minutes]')
    ax2.set_ylabel('Frequency')
    ax2.set_title('(b) PI-DRL Controller')
    ax2.legend()
    
    # Check for violations
    baseline_violations = sum(1 for r in runtimes_baseline if r < LOCKOUT_TIME)
    pidrl_violations = sum(1 for r in runtimes_pidrl if r < LOCKOUT_TIME)
    
    ax1.text(0.95, 0.95, f'Violations: {baseline_violations}', 
             transform=ax1.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax2.text(0.95, 0.95, f'Violations: {pidrl_violations}',
             transform=ax2.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_3_policy_heatmap(
    ppo_model: PPO,
    data_df: pd.DataFrame,
    output_path: str
):
    """Figure 3: Policy Heatmap (Explainable Policy)."""
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Define grid
    hours = np.arange(0, 24, 0.5)
    T_out_min = max(data_df['T_out'].min(), -10)
    T_out_max = min(data_df['T_out'].max(), 35)
    T_outs = np.linspace(T_out_min, T_out_max, 30)
    
    P_on = np.zeros((len(T_outs), len(hours)))
    
    for i, T_out in enumerate(T_outs):
        for j, hour in enumerate(hours):
            # Create observation
            # Price based on TOU
            price = PRICE_PEAK if PEAK_START_HOUR <= hour < PEAK_END_HOUR else PRICE_OFFPEAK
            time_sin = np.sin(2 * np.pi * hour / 24.0)
            time_cos = np.cos(2 * np.pi * hour / 24.0)
            
            # Use setpoint for T_in and T_mass (normalized like in the environment)
            obs = np.array([
                (T_SETPOINT - 20.0) / 15.0,    # T_in normalized
                (T_out - 10.0) / 20.0,          # T_out normalized
                (T_SETPOINT - 20.0) / 15.0,    # T_mass normalized
                (price - 0.2) / 0.1,            # Price normalized
                time_sin,
                time_cos
            ], dtype=np.float32)
            
            # Run multiple times to estimate P(ON) via sampling
            n_samples = 30
            on_count = 0
            for _ in range(n_samples):
                action, _ = ppo_model.predict(obs, deterministic=False)
                if action == 1:
                    on_count += 1
            P_on[i, j] = on_count / n_samples
    
    # Plot heatmap
    im = ax.imshow(P_on, aspect='auto', origin='lower', cmap='RdYlBu_r',
                   extent=[0, 24, T_out_min, T_out_max], vmin=0, vmax=1)
    
    # Shade peak hours
    ax.axvspan(PEAK_START_HOUR, PEAK_END_HOUR, alpha=0.2, color='yellow', 
               label='Peak Price Window')
    
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Outdoor Temperature [°C]')
    ax.set_title('PI-DRL Policy: Probability of Heating ON')
    
    cbar = plt.colorbar(im, ax=ax, label='P(ON)')
    
    # Add peak hour annotation
    ax.axvline(x=PEAK_START_HOUR, color='orange', linestyle='--', alpha=0.5)
    ax.axvline(x=PEAK_END_HOUR, color='orange', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_4_radar_chart(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Figure 4: Multi-Objective Radar Chart."""
    setup_plotting_style()
    
    # Metrics (lower is better for all)
    metrics = ['Cost', 'Discomfort', 'Peak Load', 'Cycles', 'Energy']
    
    baseline_values = [
        baseline_results['total_cost'],
        baseline_results['total_discomfort'],
        baseline_results['peak_load'],
        baseline_results['total_cycles'],
        baseline_results['total_energy'],
    ]
    
    pidrl_values = [
        pidrl_results['total_cost'],
        pidrl_results['total_discomfort'],
        pidrl_results['peak_load'],
        pidrl_results['total_cycles'],
        pidrl_results['total_energy'],
    ]
    
    # Normalize (higher = better)
    normalized_baseline = []
    normalized_pidrl = []
    
    for b, p in zip(baseline_values, pidrl_values):
        x_max = max(b, p)
        x_min = min(b, p)
        eps = 1e-6
        
        # score = (x_max - x) / (x_max - x_min + eps)
        normalized_baseline.append((x_max - b) / (x_max - x_min + eps))
        normalized_pidrl.append((x_max - p) / (x_max - x_min + eps))
    
    # Radar chart
    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon
    
    normalized_baseline += normalized_baseline[:1]
    normalized_pidrl += normalized_pidrl[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    ax.plot(angles, normalized_baseline, 'b-o', linewidth=2, label='Baseline', markersize=8)
    ax.fill(angles, normalized_baseline, 'b', alpha=0.1)
    
    ax.plot(angles, normalized_pidrl, 'r-o', linewidth=2, label='PI-DRL', markersize=8)
    ax.fill(angles, normalized_pidrl, 'r', alpha=0.1)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.1)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
    ax.set_title('Multi-Objective Performance Comparison\n(Higher = Better)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_5_robustness(
    robustness_results: Dict,
    output_path: str
):
    """Figure 5: Robustness / Sensitivity vs R-value Multiplier."""
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    r_mult = robustness_results['r_multiplier']
    baseline_cost = robustness_results['baseline_cost']
    pidrl_cost = robustness_results['pidrl_cost']
    
    ax.plot(r_mult, baseline_cost, 'b-o', linewidth=2, markersize=8, label='Baseline')
    ax.plot(r_mult, pidrl_cost, 'r-s', linewidth=2, markersize=8, label='PI-DRL')
    
    ax.axvline(x=1.0, color='gray', linestyle='--', linewidth=1.5, label='Nominal')
    
    ax.set_xlabel('R-Value Multiplier')
    ax.set_ylabel('Total Cost [$]')
    ax.set_title('Controller Robustness to Thermal Resistance Variations')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_6_comfort_distribution(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Figure 6: Comfort Distribution (Split Violin Plot)."""
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Prepare data
    T_baseline = baseline_results['T_in']
    T_pidrl = pidrl_results['T_in']
    
    data = pd.DataFrame({
        'Temperature': np.concatenate([T_baseline, T_pidrl]),
        'Controller': ['Baseline'] * len(T_baseline) + ['PI-DRL'] * len(T_pidrl)
    })
    
    # Violin plot
    parts = ax.violinplot([T_baseline, T_pidrl], positions=[0, 1], showmeans=True, showmedians=True)
    
    # Color the violins
    colors = ['steelblue', 'indianred']
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    
    # Shade comfort zone
    ax.axhspan(T_COMFORT_MIN, T_COMFORT_MAX, alpha=0.2, color='green', label='Comfort Zone')
    ax.axhline(y=T_SETPOINT, color='gray', linestyle='--', linewidth=1.5, label='Setpoint')
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Baseline', 'PI-DRL'])
    ax.set_ylabel('Indoor Temperature [°C]')
    ax.set_title('Temperature Distribution Comparison')
    ax.legend(loc='upper right')
    
    # Add statistics
    stats_baseline = f"μ={np.mean(T_baseline):.2f}, σ={np.std(T_baseline):.2f}"
    stats_pidrl = f"μ={np.mean(T_pidrl):.2f}, σ={np.std(T_pidrl):.2f}"
    
    ax.text(0, ax.get_ylim()[0] + 0.5, stats_baseline, ha='center', fontsize=9)
    ax.text(1, ax.get_ylim()[0] + 0.5, stats_pidrl, ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_7_price_response(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Figure 7: Price Response - Average Power Profile."""
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Compute hourly averages
    hours = np.arange(24)
    
    baseline_hourly = []
    pidrl_hourly = []
    
    for h in hours:
        # Find indices for this hour
        mask_baseline = (baseline_results['hour_of_day'].astype(int) == h)
        mask_pidrl = (pidrl_results['hour_of_day'].astype(int) == h)
        
        if np.sum(mask_baseline) > 0:
            baseline_hourly.append(np.mean(baseline_results['power_kw'][mask_baseline]))
        else:
            baseline_hourly.append(0)
            
        if np.sum(mask_pidrl) > 0:
            pidrl_hourly.append(np.mean(pidrl_results['power_kw'][mask_pidrl]))
        else:
            pidrl_hourly.append(0)
    
    # Plot
    ax.fill_between([PEAK_START_HOUR, PEAK_END_HOUR], 0, Q_HVAC_NOMINAL,
                    alpha=0.2, color='yellow', label='Peak Price Window')
    
    ax.plot(hours, baseline_hourly, 'b-o', linewidth=2, markersize=6, label='Baseline')
    ax.plot(hours, pidrl_hourly, 'r-s', linewidth=2, markersize=6, label='PI-DRL')
    
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Average Power [kW]')
    ax.set_title('Daily Power Consumption Profile')
    ax.set_xlim(0, 23)
    ax.set_ylim(0, Q_HVAC_NOMINAL + 0.5)
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# =============================================================================
# TABLE GENERATION FUNCTIONS
# =============================================================================

def create_table_1_parameters(output_path: str):
    """Table 1: System Parameters & Hyperparameters."""
    data = {
        'Category': [
            'Physical', 'Physical', 'Physical', 'Physical', 'Physical',
            'HVAC', 'HVAC',
            'Comfort', 'Comfort', 'Comfort',
            'PPO', 'PPO', 'PPO', 'PPO', 'PPO', 'PPO',
            'Reward', 'Reward', 'Reward',
        ],
        'Parameter': [
            'R_i (Internal Resistance)', 'R_w (Wall Resistance)', 'R_o (Outer Resistance)',
            'C_in (Air Capacity)', 'C_m (Mass Capacity)',
            'Q_hvac (Heating Capacity)', 'Lockout Time',
            'T_setpoint', 'Deadband', 'Comfort Range',
            'Learning Rate', 'Gamma', 'N_steps', 'Batch Size', 'N_epochs', 'Clip Range',
            'λ_cost', 'λ_discomfort', 'λ_penalty',
        ],
        'Value': [
            f'{R_I_NOM} K/kW', f'{R_W_NOM} K/kW', f'{R_O_NOM} K/kW',
            f'{C_IN_NOM} kJ/K', f'{C_M_NOM} kJ/K',
            f'{Q_HVAC_NOMINAL} kW', f'{LOCKOUT_TIME} min',
            f'{T_SETPOINT} °C', f'±{T_DEADBAND} °C', f'{T_COMFORT_MIN}-{T_COMFORT_MAX} °C',
            str(PPO_LEARNING_RATE), str(PPO_GAMMA), str(PPO_N_STEPS), 
            str(PPO_BATCH_SIZE), str(PPO_N_EPOCHS), str(PPO_CLIP_RANGE),
            str(LAMBDA_COST), str(LAMBDA_DISCOMFORT), str(LAMBDA_PENALTY),
        ],
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    return df


def create_table_2_performance(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Table 2: Performance Summary."""
    data = {
        'Model': ['Baseline', 'PI-DRL'],
        'Total Cost [$]': [
            f"{baseline_results['total_cost']:.2f}",
            f"{pidrl_results['total_cost']:.2f}"
        ],
        'Total Discomfort': [
            f"{baseline_results['total_discomfort']:.2f}",
            f"{pidrl_results['total_discomfort']:.2f}"
        ],
        'Total Cycles': [
            baseline_results['total_cycles'],
            pidrl_results['total_cycles']
        ],
        'Total Energy [kWh]': [
            f"{baseline_results['total_energy']:.2f}",
            f"{pidrl_results['total_energy']:.2f}"
        ],
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    return df


def create_table_3_grid_impact(
    baseline_results: Dict,
    pidrl_results: Dict,
    output_path: str
):
    """Table 3: Grid Impact (Peak vs Off-Peak)."""
    # Compute peak/off-peak averages
    hours = baseline_results['hour_of_day'].astype(int)
    
    peak_mask = (hours >= PEAK_START_HOUR) & (hours < PEAK_END_HOUR)
    offpeak_mask = ~peak_mask
    
    baseline_peak_power = np.mean(baseline_results['power_kw'][peak_mask]) if np.sum(peak_mask) > 0 else 0
    baseline_offpeak_power = np.mean(baseline_results['power_kw'][offpeak_mask]) if np.sum(offpeak_mask) > 0 else 0
    
    pidrl_peak_power = np.mean(pidrl_results['power_kw'][peak_mask]) if np.sum(peak_mask) > 0 else 0
    pidrl_offpeak_power = np.mean(pidrl_results['power_kw'][offpeak_mask]) if np.sum(offpeak_mask) > 0 else 0
    
    # Compute reduction
    if baseline_peak_power > 0:
        peak_reduction = (baseline_peak_power - pidrl_peak_power) / baseline_peak_power * 100
    else:
        peak_reduction = 0
    
    data = {
        'Model': ['Baseline', 'PI-DRL', 'Reduction (%)'],
        'Avg Peak Power [kW]': [
            f"{baseline_peak_power:.3f}",
            f"{pidrl_peak_power:.3f}",
            f"{peak_reduction:.1f}%"
        ],
        'Avg Off-Peak Power [kW]': [
            f"{baseline_offpeak_power:.3f}",
            f"{pidrl_offpeak_power:.3f}",
            "N/A"
        ],
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    return df


def create_table_4_safety_shield(
    baseline_results: Dict,
    pidrl_results: Dict,
    training_stats: Dict,
    output_path: str
):
    """Table 4: Safety Shield Activity / Masked Actions."""
    data = {
        'Phase': ['Training (PI-DRL)', 'Testing (Baseline)', 'Testing (PI-DRL)'],
        'Total Timesteps': [
            training_stats.get('total_steps', 'N/A'),
            baseline_results['total_steps'],
            pidrl_results['total_steps']
        ],
        'ON→OFF Blocked': [
            training_stats.get('off_blocked', 'N/A'),
            baseline_results['off_blocked'],
            pidrl_results['off_blocked']
        ],
        'OFF→ON Blocked': [
            training_stats.get('on_blocked', 'N/A'),
            baseline_results['on_blocked'],
            pidrl_results['on_blocked']
        ],
        'Mask Active (%)': [
            f"{training_stats.get('mask_pct', 0):.2f}%",
            f"{(baseline_results['on_blocked'] + baseline_results['off_blocked']) / max(1, baseline_results['total_steps']) * 100:.2f}%",
            f"{(pidrl_results['on_blocked'] + pidrl_results['off_blocked']) / max(1, pidrl_results['total_steps']) * 100:.2f}%"
        ],
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    return df


# =============================================================================
# MAIN TRAINING AND EVALUATION PIPELINE
# =============================================================================

def main():
    """Main execution pipeline."""
    print("=" * 70)
    print("PI-DRL HVAC Control Framework")
    print("Physics-Informed Deep Reinforcement Learning for Residential HVAC")
    print("=" * 70)
    
    # Set seeds
    set_seeds(RANDOM_SEED)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}/")
    
    # ==========================================================================
    # STEP 1: DATA PIPELINE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: Data Pipeline")
    print("=" * 70)
    
    try:
        dataframes = download_and_extract_data()
        hvac_data = preprocess_data(dataframes)
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Creating synthetic data for demonstration...")
        hvac_data = create_synthetic_data()
    
    # ==========================================================================
    # STEP 2: CREATE ENVIRONMENTS
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Creating Environments")
    print("=" * 70)
    
    # Training environment (with domain randomization)
    train_env = SafetyHVACEnv(
        data_df=hvac_data.train_df,
        episode_length_minutes=EPISODE_LENGTH_DAYS * 24 * 60,
        randomize_physics=True,
        randomize_start=True,
        is_training=True
    )
    
    # Test environment (fixed nominal parameters)
    test_env = SafetyHVACEnv(
        data_df=hvac_data.test_df,
        episode_length_minutes=len(hvac_data.test_df),
        randomize_physics=False,
        randomize_start=False,
        is_training=False
    )
    
    print(f"Training episodes: ~{len(hvac_data.train_df) // (EPISODE_LENGTH_DAYS * 24 * 60)} possible")
    print(f"Test horizon: {len(hvac_data.test_df)} timesteps")
    
    # ==========================================================================
    # STEP 3: TRAIN PI-DRL AGENT (PPO)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Training PI-DRL Agent (PPO)")
    print("=" * 70)
    
    # Wrap environment for stable-baselines3
    vec_env = DummyVecEnv([lambda: train_env])
    
    # Initialize PPO
    ppo_model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=PPO_LEARNING_RATE,
        gamma=PPO_GAMMA,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        clip_range=PPO_CLIP_RANGE,
        ent_coef=PPO_ENT_COEF,
        verbose=1,
        seed=RANDOM_SEED,
    )
    
    # Training callback
    callback = MaskedPPOCallback()
    
    print(f"\nTraining for {TOTAL_TIMESTEPS:,} timesteps...")
    print("This may take a few minutes...")
    
    ppo_model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callback,
        progress_bar=True
    )
    
    # Collect training statistics
    training_stats = {
        'total_steps': train_env.total_steps,
        'on_blocked': train_env.total_on_blocked,
        'off_blocked': train_env.total_off_blocked,
        'mask_pct': (train_env.total_on_blocked + train_env.total_off_blocked) / 
                    max(1, train_env.total_steps) * 100
    }
    
    print(f"\nTraining completed!")
    print(f"  Total steps: {training_stats['total_steps']:,}")
    print(f"  ON blocked: {training_stats['on_blocked']:,}")
    print(f"  OFF blocked: {training_stats['off_blocked']:,}")
    
    # ==========================================================================
    # STEP 4: EVALUATE CONTROLLERS
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Evaluating Controllers")
    print("=" * 70)
    
    # Baseline thermostat
    baseline = BaselineThermostat()
    
    print("\nEvaluating Baseline Thermostat...")
    test_env.reset()
    baseline_results = evaluate_controller(test_env, baseline, is_rl=False, use_full_horizon=True)
    
    print("Evaluating PI-DRL Agent...")
    test_env.reset()
    pidrl_results = evaluate_controller(test_env, ppo_model, is_rl=True, use_full_horizon=True)
    
    # Print summary
    print("\n" + "-" * 50)
    print("EVALUATION SUMMARY")
    print("-" * 50)
    print(f"{'Metric':<25} {'Baseline':>15} {'PI-DRL':>15}")
    print("-" * 50)
    print(f"{'Total Cost [$]':<25} {baseline_results['total_cost']:>15.2f} {pidrl_results['total_cost']:>15.2f}")
    print(f"{'Total Discomfort':<25} {baseline_results['total_discomfort']:>15.2f} {pidrl_results['total_discomfort']:>15.2f}")
    print(f"{'Total Cycles':<25} {baseline_results['total_cycles']:>15d} {pidrl_results['total_cycles']:>15d}")
    print(f"{'Total Energy [kWh]':<25} {baseline_results['total_energy']:>15.2f} {pidrl_results['total_energy']:>15.2f}")
    print(f"{'Peak Load [kW]':<25} {baseline_results['peak_load']:>15.2f} {pidrl_results['peak_load']:>15.2f}")
    print("-" * 50)
    
    # ==========================================================================
    # STEP 5: ROBUSTNESS ANALYSIS
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: Robustness Analysis")
    print("=" * 70)
    
    r_multipliers = [0.8, 0.9, 1.0, 1.1, 1.2]
    print(f"Testing R-multipliers: {r_multipliers}")
    
    robustness_results = evaluate_robustness(test_env, baseline, ppo_model, r_multipliers)
    
    # ==========================================================================
    # STEP 6: GENERATE FIGURES
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: Generating Figures")
    print("=" * 70)
    
    plot_figure_1_micro_dynamics(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Figure_1_Micro_Dynamics.png")
    )
    
    plot_figure_2_safety_verification(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Figure_2_Safety_Verification.png")
    )
    
    plot_figure_3_policy_heatmap(
        ppo_model, hvac_data.test_df,
        os.path.join(OUTPUT_DIR, "Figure_3_Policy_Heatmap.png")
    )
    
    plot_figure_4_radar_chart(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Figure_4_Multi_Objective_Radar.png")
    )
    
    plot_figure_5_robustness(
        robustness_results,
        os.path.join(OUTPUT_DIR, "Figure_5_Robustness.png")
    )
    
    plot_figure_6_comfort_distribution(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Figure_6_Comfort_Distribution.png")
    )
    
    plot_figure_7_price_response(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Figure_7_Price_Response.png")
    )
    
    # ==========================================================================
    # STEP 7: GENERATE TABLES
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 7: Generating Tables")
    print("=" * 70)
    
    create_table_1_parameters(
        os.path.join(OUTPUT_DIR, "Table_1_System_Parameters.csv")
    )
    
    create_table_2_performance(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Table_2_Performance_Summary.csv")
    )
    
    create_table_3_grid_impact(
        baseline_results, pidrl_results,
        os.path.join(OUTPUT_DIR, "Table_3_Grid_Impact.csv")
    )
    
    create_table_4_safety_shield(
        baseline_results, pidrl_results, training_stats,
        os.path.join(OUTPUT_DIR, "Table_4_Safety_Shield_Activity.csv")
    )
    
    # ==========================================================================
    # STEP 8: FINAL SUMMARY
    # ==========================================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nFigures:")
    for i in range(1, 8):
        print(f"  - Figure_{i}_*.png")
    print("\nTables:")
    for i in range(1, 5):
        print(f"  - Table_{i}_*.csv")
    
    # Print key comparison metrics
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)
    
    cost_reduction = (baseline_results['total_cost'] - pidrl_results['total_cost']) / baseline_results['total_cost'] * 100
    cycle_reduction = (baseline_results['total_cycles'] - pidrl_results['total_cycles']) / max(1, baseline_results['total_cycles']) * 100
    
    print(f"\nPI-DRL vs Baseline:")
    print(f"  Cost Reduction: {cost_reduction:.1f}%")
    print(f"  Cycle Reduction: {cycle_reduction:.1f}%")
    print(f"  Safety Violations (PI-DRL): {sum(1 for r in pidrl_results['cycle_runtimes'] if r < LOCKOUT_TIME)}")
    
    return {
        'baseline_results': baseline_results,
        'pidrl_results': pidrl_results,
        'robustness_results': robustness_results,
        'training_stats': training_stats,
    }


def create_synthetic_data() -> HVACData:
    """Create synthetic data for demonstration if real data fails to load."""
    print("Generating synthetic climate data...")
    
    # Generate 30 days of data at 1-minute resolution
    n_days = 30
    n_minutes = n_days * 24 * 60
    
    timestamps = pd.date_range(
        start='2023-01-01',
        periods=n_minutes,
        freq='1min'
    )
    
    # Outdoor temperature: daily cycle + noise
    hour_of_day = np.array(timestamps.hour + timestamps.minute / 60.0)
    
    # Base temperature with seasonal and daily variation
    T_out_base = 5.0  # Winter baseline
    T_out_daily = 5.0 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)  # Daily cycle
    T_out_noise = np.random.normal(0, 2, n_minutes)  # Random noise
    T_out = T_out_base + T_out_daily + T_out_noise
    
    # Create DataFrame with proper DatetimeIndex
    df = pd.DataFrame({
        'T_out': T_out,
    }, index=timestamps)
    
    # Add price signal
    df['Price'] = df.index.hour.map(
        lambda h: PRICE_PEAK if PEAK_START_HOUR <= h < PEAK_END_HOUR else PRICE_OFFPEAK
    )
    
    # Add time features
    df['time_sin'] = np.sin(2 * np.pi * hour_of_day / 24.0)
    df['time_cos'] = np.cos(2 * np.pi * hour_of_day / 24.0)
    
    # Also store hour info for evaluation
    df['hour'] = df.index.hour + df.index.minute / 60.0
    
    # Split
    n_train = int(0.8 * len(df))
    train_df = df.iloc[:n_train].copy()
    test_df = df.iloc[n_train:].copy()
    
    print(f"Synthetic data: {len(train_df)} train, {len(test_df)} test timesteps")
    print(f"T_out range: {df['T_out'].min():.1f}°C to {df['T_out'].max():.1f}°C")
    
    return HVACData(train_df=train_df, test_df=test_df, full_df=df)


if __name__ == "__main__":
    results = main()
