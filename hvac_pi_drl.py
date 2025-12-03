"""
Robust, Safety-Critical 2R2C Physics-Informed Deep Reinforcement Learning (PI-DRL) 
Framework for Residential HVAC Control

This script implements a complete PI-DRL framework for HVAC control using:
- 2R2C thermal model with domain randomization
- PPO agent with safety layer (15-min lockout)
- Baseline thermostat controller
- Comprehensive evaluation suite for Applied Energy publication
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
import zipfile
import io
import requests
import os
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Gymnasium imports
import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import Env

# Stable Baselines3 imports
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
import random
random.seed(RANDOM_SEED)

# ============================================================================
# PHYSICAL PARAMETERS (Nominal Values)
# ============================================================================
R_i_nom = 0.05  # Thermal resistance between indoor air and mass [°C/kW]
R_w_nom = 0.10  # Thermal resistance between indoor and outdoor [°C/kW]
R_o_nom = 0.15  # Thermal resistance between mass and outdoor [°C/kW]
C_in_nom = 0.5  # Thermal capacitance of indoor air [kWh/°C]
C_m_nom = 2.0   # Thermal capacitance of thermal mass [kWh/°C]

# HVAC Parameters
Q_hvac_nom = 4.0  # Nominal heating capacity [kW]
T_set = 21.0      # Setpoint temperature [°C]
T_deadband = 1.5  # Deadband [°C]
T_comfort_min = 19.5  # Minimum comfort temperature [°C]
T_comfort_max = 24.0  # Maximum comfort temperature [°C]

# Safety Constraints
LOCKOUT_TIME_MIN = 15  # Minimum ON/OFF time [minutes]

# Time Step
DT_MINUTES = 1  # Time step [minutes]
DT_HOURS = DT_MINUTES / 60.0  # Time step [hours]
DT_SECONDS = DT_MINUTES * 60  # Time step [seconds]

# Reward Weights
LAMBDA_COST = 1.0
LAMBDA_DISCOMFORT = 50.0
LAMBDA_PENALTY = 10.0

# PPO Hyperparameters
PPO_LEARNING_RATE = 3e-4
PPO_GAMMA = 0.99
PPO_BATCH_SIZE = 64
PPO_N_STEPS = 2048
PPO_CLIP_RANGE = 0.2
PPO_N_EPOCHS = 10
PPO_TOTAL_TIMESTEPS = 1_000_000

# Domain Randomization
RANDOMIZATION_RANGE = 0.15  # ±15% variation

# Sensor Noise
SENSOR_NOISE_STD = 0.1  # Standard deviation of sensor noise [°C]

# Plotting Style
try:
    plt.style.use('seaborn-v0_8')
except:
    try:
        plt.style.use('seaborn')
    except:
        plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# ============================================================================
# DATA PIPELINE
# ============================================================================

def download_and_extract_data(url: str) -> Dict[str, pd.DataFrame]:
    """
    Download and extract data from zip file.
    
    Args:
        url: URL to zip file
        
    Returns:
        Dictionary mapping filename to DataFrame
    """
    print("Downloading data...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    print("Extracting data...")
    zip_data = io.BytesIO(response.content)
    dataframes = {}
    
    with zipfile.ZipFile(zip_data, 'r') as zip_ref:
        for filename in zip_ref.namelist():
            if filename.endswith('.csv'):
                print(f"  Loading {filename}...")
                csv_data = zip_ref.read(filename)
                df = pd.read_csv(io.BytesIO(csv_data))
                # Store with just the filename (not full path)
                key = os.path.basename(filename)
                dataframes[key] = df
    
    return dataframes

def preprocess_data(dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Preprocess and merge dataframes.
    
    Args:
        dataframes: Dictionary of dataframes
        
    Returns:
        Merged and preprocessed dataframe
    """
    print("Preprocessing data...")
    
    # Load required dataframes
    df_elec_whe = dataframes.get('Electricity_WHE.csv')
    df_elec_hpe = dataframes.get('Electricity_HPE.csv')
    df_climate = dataframes.get('Climate_Hourly.csv')
    
    if df_elec_whe is None or df_climate is None:
        raise ValueError("Required CSV files not found in dataset")
    
    # Process climate data - identify timestamp column
    climate_cols = df_climate.columns.tolist()
    timestamp_col = None
    for col in climate_cols:
        if 'time' in col.lower() or 'date' in col.lower() or 'timestamp' in col.lower():
            timestamp_col = col
            break
    
    if timestamp_col is None:
        # Try to infer datetime from first column
        timestamp_col = climate_cols[0]
    
    # Convert timestamp to datetime
    df_climate[timestamp_col] = pd.to_datetime(df_climate[timestamp_col])
    df_climate = df_climate.set_index(timestamp_col)
    
    # Identify temperature column
    temp_col = None
    for col in df_climate.columns:
        if 'temp' in col.lower() or 'temperature' in col.lower() or 't_out' in col.lower():
            temp_col = col
            break
    
    if temp_col is None:
        # Use first numeric column
        temp_col = df_climate.select_dtypes(include=[np.number]).columns[0]
    
    # Resample climate to 1-minute resolution
    print("  Resampling climate data to 1-minute resolution...")
    df_climate_1min = df_climate.resample('1min').interpolate(method='time')
    df_climate_1min = df_climate_1min.rename(columns={temp_col: 'T_out'})
    
    # Process electricity data - identify timestamp column
    elec_cols = df_elec_whe.columns.tolist()
    timestamp_col_elec = None
    for col in elec_cols:
        if 'time' in col.lower() or 'date' in col.lower() or 'timestamp' in col.lower():
            timestamp_col_elec = col
            break
    
    if timestamp_col_elec is None:
        timestamp_col_elec = elec_cols[0]
    
    df_elec_whe[timestamp_col_elec] = pd.to_datetime(df_elec_whe[timestamp_col_elec])
    df_elec_whe = df_elec_whe.set_index(timestamp_col_elec)
    
    # Identify power column
    power_col = None
    for col in df_elec_whe.columns:
        if 'power' in col.lower() or 'elec' in col.lower() or 'kw' in col.lower():
            power_col = col
            break
    
    if power_col is None:
        power_col = df_elec_whe.select_dtypes(include=[np.number]).columns[0]
    
    df_elec_whe = df_elec_whe.rename(columns={power_col: 'Power_WHE'})
    
    # Merge dataframes on time index
    print("  Merging dataframes...")
    df_merged = pd.merge(
        df_climate_1min[['T_out']],
        df_elec_whe[['Power_WHE']],
        left_index=True,
        right_index=True,
        how='outer'
    )
    
    # Forward fill missing values
    df_merged = df_merged.fillna(method='ffill').fillna(method='bfill')
    
    # Create time-of-use price signal
    print("  Creating TOU price signal...")
    df_merged['hour'] = df_merged.index.hour + df_merged.index.minute / 60.0
    df_merged['Price'] = df_merged['hour'].apply(
        lambda h: 0.30 if 16 <= h < 21 else 0.10
    )
    
    # Create time features
    print("  Creating time features...")
    df_merged['time_sin'] = np.sin(2 * np.pi * df_merged['hour'] / 24.0)
    df_merged['time_cos'] = np.cos(2 * np.pi * df_merged['hour'] / 24.0)
    
    # Remove rows with NaN
    df_merged = df_merged.dropna()
    
    print(f"  Final dataset shape: {df_merged.shape}")
    print(f"  Time range: {df_merged.index.min()} to {df_merged.index.max()}")
    
    return df_merged

def train_test_split(df: pd.DataFrame, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically into train and test sets.
    
    Args:
        df: Input dataframe
        train_ratio: Ratio of training data
        
    Returns:
        Tuple of (train_df, test_df)
    """
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Train set: {len(train_df)} samples ({train_df.index.min()} to {train_df.index.max()})")
    print(f"Test set: {len(test_df)} samples ({test_df.index.min()} to {test_df.index.max()})")
    
    return train_df, test_df

# ============================================================================
# 2R2C THERMAL MODEL
# ============================================================================

class ThermalModel2R2C:
    """
    2R2C thermal model for building dynamics.
    
    State: [T_in, T_mass]
    Inputs: T_out, Q_hvac
    """
    
    def __init__(self, R_i: float, R_w: float, R_o: float, 
                 C_in: float, C_m: float):
        """
        Initialize 2R2C model.
        
        Args:
            R_i: Resistance between indoor air and mass [°C/kW]
            R_w: Resistance between indoor and outdoor [°C/kW]
            R_o: Resistance between mass and outdoor [°C/kW]
            C_in: Capacitance of indoor air [kWh/°C]
            C_m: Capacitance of thermal mass [kWh/°C]
        """
        self.R_i = R_i
        self.R_w = R_w
        self.R_o = R_o
        self.C_in = C_in
        self.C_m = C_m
        
        # Precompute inverse capacitances
        self.C_in_inv = 1.0 / C_in
        self.C_m_inv = 1.0 / C_m
    
    def step(self, T_in: float, T_mass: float, T_out: float, 
             Q_hvac: float, dt_hours: float) -> Tuple[float, float]:
        """
        Step the thermal model forward.
        
        Args:
            T_in: Current indoor temperature [°C]
            T_mass: Current mass temperature [°C]
            T_out: Outdoor temperature [°C]
            Q_hvac: HVAC heating power [kW] (positive = heating)
            dt_hours: Time step [hours]
            
        Returns:
            Tuple of (T_in_new, T_mass_new)
        """
        # Rate of change equations for 2R2C model
        # dT_in/dt = (T_mass - T_in) / (R_i * C_in) + (T_out - T_in) / (R_w * C_in) + Q_hvac / C_in
        dT_in_dt = (
            (T_mass - T_in) / (self.R_i * self.C_in) +
            (T_out - T_in) / (self.R_w * self.C_in) +
            Q_hvac * self.C_in_inv
        )
        
        # dT_mass/dt = (T_in - T_mass) / (R_i * C_m) + (T_out - T_mass) / (R_o * C_m)
        dT_mass_dt = (
            (T_in - T_mass) / (self.R_i * self.C_m) +
            (T_out - T_mass) / (self.R_o * self.C_m)
        )
        
        # Forward Euler integration
        T_in_new = T_in + dT_in_dt * dt_hours
        T_mass_new = T_mass + dT_mass_dt * dt_hours
        
        return T_in_new, T_mass_new

# ============================================================================
# GYMNASIUM ENVIRONMENT
# ============================================================================

class SafetyHVACEnv(gym.Env):
    """
    Safety-critical HVAC control environment with 2R2C thermal model.
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, df: pd.DataFrame, randomize_physics: bool = True,
                 episode_length_days: int = 7):
        """
        Initialize environment.
        
        Args:
            df: DataFrame with columns: T_out, Price, time_sin, time_cos
            randomize_physics: Whether to randomize physical parameters
            episode_length_days: Length of episode in days
        """
        super().__init__()
        
        self.df = df.reset_index()
        self.randomize_physics = randomize_physics
        self.episode_length_days = episode_length_days
        self.episode_length_minutes = episode_length_days * 24 * 60
        
        # Observation space: [T_in_obs, T_out, T_mass, Price, time_sin, time_cos]
        self.observation_space = spaces.Box(
            low=np.array([-10.0, -20.0, -10.0, 0.0, -1.0, -1.0]),
            high=np.array([35.0, 40.0, 35.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # Action space: {0: OFF, 1: ON}
        self.action_space = spaces.Discrete(2)
        
        # Initialize thermal model with nominal parameters
        self.thermal_model = ThermalModel2R2C(
            R_i_nom, R_w_nom, R_o_nom, C_in_nom, C_m_nom
        )
        
        # State variables
        self.current_idx = 0
        self.T_in_true = T_set  # Start at setpoint
        self.T_mass = T_set     # Start at setpoint
        self.current_action = 0
        self.runtime = 0  # Minutes since last ON
        self.offtime = 0  # Minutes since last OFF
        
        # Episode tracking
        self.episode_start_idx = 0
        self.episode_step = 0
        
        # Statistics
        self.stats = {
            'masked_off_blocked': 0,
            'masked_on_blocked': 0,
            'total_steps': 0
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Reset environment for new episode.
        """
        super().reset(seed=seed)
        
        # Sample random window from data (or start from beginning for testing)
        if self.randomize_physics:
            max_start_idx = len(self.df) - self.episode_length_minutes
            if max_start_idx <= 0:
                max_start_idx = 0
            self.episode_start_idx = np.random.randint(0, max_start_idx + 1)
        else:
            # For testing, start from beginning
            self.episode_start_idx = 0
        
        self.current_idx = self.episode_start_idx
        self.episode_step = 0
        
        # Randomize physical parameters if enabled
        if self.randomize_physics:
            R_i = R_i_nom * np.random.uniform(1 - RANDOMIZATION_RANGE, 1 + RANDOMIZATION_RANGE)
            R_w = R_w_nom * np.random.uniform(1 - RANDOMIZATION_RANGE, 1 + RANDOMIZATION_RANGE)
            R_o = R_o_nom * np.random.uniform(1 - RANDOMIZATION_RANGE, 1 + RANDOMIZATION_RANGE)
            C_in = C_in_nom * np.random.uniform(1 - RANDOMIZATION_RANGE, 1 + RANDOMIZATION_RANGE)
            C_m = C_m_nom * np.random.uniform(1 - RANDOMIZATION_RANGE, 1 + RANDOMIZATION_RANGE)
            
            self.thermal_model = ThermalModel2R2C(R_i, R_w, R_o, C_in, C_m)
        else:
            # Use nominal parameters
            self.thermal_model = ThermalModel2R2C(
                R_i_nom, R_w_nom, R_o_nom, C_in_nom, C_m_nom
            )
        
        # Initialize state
        self.T_in_true = T_set
        self.T_mass = T_set
        self.current_action = 0
        self.runtime = 0
        self.offtime = 0
        
        # Get initial observation
        obs = self._get_observation()
        
        return obs, {}
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation with sensor noise.
        """
        # Add sensor noise to true temperature
        T_in_obs = self.T_in_true + np.random.normal(0, SENSOR_NOISE_STD)
        
        # Get current environmental conditions
        row = self.df.iloc[self.current_idx]
        T_out = row['T_out']
        Price = row['Price']
        time_sin = row['time_sin']
        time_cos = row['time_cos']
        
        obs = np.array([
            T_in_obs,
            T_out,
            self.T_mass,
            Price,
            time_sin,
            time_cos
        ], dtype=np.float32)
        
        return obs
    
    def _apply_safety_mask(self, action: int) -> Tuple[int, bool, str]:
        """
        Apply safety mask to action.
        
        Returns:
            Tuple of (masked_action, was_masked, mask_type)
        """
        was_masked = False
        mask_type = None
        
        # Update runtime/offtime counters
        if self.current_action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.offtime += 1
            self.runtime = 0
        
        # Apply lockout constraints
        if action == 0 and self.current_action == 1:  # Trying to turn OFF
            if self.runtime < LOCKOUT_TIME_MIN:
                action = 1  # Force ON
                was_masked = True
                mask_type = 'off_blocked'
                self.stats['masked_off_blocked'] += 1
        
        if action == 1 and self.current_action == 0:  # Trying to turn ON
            if self.offtime < LOCKOUT_TIME_MIN:
                action = 0  # Force OFF
                was_masked = True
                mask_type = 'on_blocked'
                self.stats['masked_on_blocked'] += 1
        
        return action, was_masked, mask_type
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Step environment forward.
        """
        # Apply safety mask
        action, was_masked, mask_type = self._apply_safety_mask(action)
        self.current_action = action
        
        # Get current environmental conditions
        row = self.df.iloc[self.current_idx]
        T_out = row['T_out']
        Price = row['Price']
        
        # Compute HVAC power
        Q_hvac = Q_hvac_nom if action == 1 else 0.0
        
        # Step thermal model
        self.T_in_true, self.T_mass = self.thermal_model.step(
            self.T_in_true, self.T_mass, T_out, Q_hvac, DT_HOURS
        )
        
        # Compute reward
        power_kw = Q_hvac
        cost_t = power_kw * Price * DT_HOURS
        
        discomfort_t = (self.T_in_true - T_set) ** 2
        
        penalty_t = 0.0
        if self.T_in_true < T_comfort_min or self.T_in_true > T_comfort_max:
            penalty_t = 1.0
        
        reward = -(
            LAMBDA_COST * cost_t +
            LAMBDA_DISCOMFORT * discomfort_t +
            LAMBDA_PENALTY * penalty_t
        )
        
        # Update step counter
        self.current_idx += 1
        self.episode_step += 1
        self.stats['total_steps'] += 1
        
        # Check termination
        terminated = False
        truncated = False
        
        if self.episode_step >= self.episode_length_minutes:
            terminated = True
        
        if self.current_idx >= len(self.df):
            truncated = True
        
        # Get next observation
        if not terminated and not truncated:
            obs = self._get_observation()
        else:
            obs = self._get_observation()  # Still return observation
        
        # Info dict
        info = {
            'T_in_true': self.T_in_true,
            'T_mass': self.T_mass,
            'T_out': T_out,
            'power_kw': power_kw,
            'price': Price,
            'cost': cost_t,
            'discomfort': discomfort_t,
            'penalty': penalty_t,
            'was_masked': was_masked,
            'mask_type': mask_type,
            'runtime': self.runtime,
            'offtime': self.offtime
        }
        
        return obs, reward, terminated, truncated, info

# ============================================================================
# BASELINE CONTROLLER
# ============================================================================

class BaselineThermostat:
    """
    Baseline thermostat controller with deadband and lockout.
    """
    
    def __init__(self, T_set: float = T_set, deadband: float = T_deadband):
        """
        Initialize thermostat.
        
        Args:
            T_set: Setpoint temperature [°C]
            deadband: Deadband [°C]
        """
        self.T_set = T_set
        self.deadband = deadband
        self.T_min = T_set - deadband
        self.T_max = T_set + deadband
        
        self.current_action = 0
        self.runtime = 0
        self.offtime = 0
    
    def reset(self):
        """Reset controller state."""
        self.current_action = 0
        self.runtime = 0
        self.offtime = 0
    
    def get_action(self, T_in: float) -> int:
        """
        Get action based on current temperature.
        
        Args:
            T_in: Current indoor temperature [°C]
            
        Returns:
            Action: 0 (OFF) or 1 (ON)
        """
        # Update runtime/offtime
        if self.current_action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.offtime += 1
            self.runtime = 0
        
        # Thermostat logic
        if T_in > self.T_max:
            desired_action = 0  # Turn OFF
        elif T_in < self.T_min:
            desired_action = 1  # Turn ON
        else:
            desired_action = self.current_action  # Keep current
        
        # Apply lockout constraints
        if desired_action == 0 and self.current_action == 1:
            if self.runtime < LOCKOUT_TIME_MIN:
                desired_action = 1  # Force ON
        
        if desired_action == 1 and self.current_action == 0:
            if self.offtime < LOCKOUT_TIME_MIN:
                desired_action = 0  # Force OFF
        
        self.current_action = desired_action
        return desired_action

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_controller(env: SafetyHVACEnv, controller, df_eval: pd.DataFrame, 
                        custom_thermal_params: Optional[Dict] = None) -> Dict:
    """
    Evaluate a controller on the environment.
    
    Args:
        env: Environment instance (not used, but kept for compatibility)
        controller: Controller (baseline or RL agent)
        df_eval: Evaluation dataframe
        
    Returns:
        Dictionary with evaluation metrics and trajectories
    """
    # Create a fresh environment instance for evaluation
    env_eval = SafetyHVACEnv(df_eval, randomize_physics=False, episode_length_days=365)
    env_eval.episode_length_minutes = len(df_eval)
    
    obs, _ = env_eval.reset()
    
    # Apply custom thermal parameters if provided
    if custom_thermal_params is not None:
        if 'R_i' in custom_thermal_params:
            env_eval.thermal_model.R_i = custom_thermal_params['R_i']
        if 'R_w' in custom_thermal_params:
            env_eval.thermal_model.R_w = custom_thermal_params['R_w']
        if 'R_o' in custom_thermal_params:
            env_eval.thermal_model.R_o = custom_thermal_params['R_o']
        if 'C_in' in custom_thermal_params:
            env_eval.thermal_model.C_in = custom_thermal_params['C_in']
            env_eval.thermal_model.C_in_inv = 1.0 / custom_thermal_params['C_in']
        if 'C_m' in custom_thermal_params:
            env_eval.thermal_model.C_m = custom_thermal_params['C_m']
            env_eval.thermal_model.C_m_inv = 1.0 / custom_thermal_params['C_m']
    
    # Initialize controller
    if hasattr(controller, 'reset'):
        controller.reset()
    
    # Storage
    trajectories = {
        'T_in': [],
        'T_mass': [],
        'T_out': [],
        'actions': [],
        'power': [],
        'price': [],
        'cost': [],
        'discomfort': [],
        'time': []
    }
    
    total_cost = 0.0
    total_discomfort = 0.0
    total_energy = 0.0
    cycles = 0
    prev_action = None
    
    # Track safety mask statistics
    masked_off_blocked = 0
    masked_on_blocked = 0
    
    step = 0
    done = False
    
    while not done and step < len(df_eval):
        # Get action from controller
        if hasattr(controller, 'predict'):
            # RL agent
            action, _ = controller.predict(obs, deterministic=True)
        else:
            # Baseline controller
            T_in_obs = obs[0]
            action = controller.get_action(T_in_obs)
        
        # Step environment
        obs, reward, terminated, truncated, info = env_eval.step(action)
        
        # Track safety mask statistics
        if info.get('was_masked', False):
            if info.get('mask_type') == 'off_blocked':
                masked_off_blocked += 1
            elif info.get('mask_type') == 'on_blocked':
                masked_on_blocked += 1
        
        # Store data
        trajectories['T_in'].append(info['T_in_true'])
        trajectories['T_mass'].append(info['T_mass'])
        trajectories['T_out'].append(info['T_out'])
        trajectories['actions'].append(action)
        trajectories['power'].append(info['power_kw'])
        trajectories['price'].append(info['price'])
        trajectories['cost'].append(info['cost'])
        trajectories['discomfort'].append(info['discomfort'])
        if step < len(df_eval):
            trajectories['time'].append(df_eval.index[step])
        else:
            trajectories['time'].append(None)
        
        # Accumulate metrics
        total_cost += info['cost']
        total_discomfort += info['discomfort'] * DT_HOURS
        total_energy += info['power_kw'] * DT_HOURS
        
        # Count cycles
        if prev_action is not None and action != prev_action:
            if prev_action == 1 and action == 0:
                cycles += 1
        prev_action = action
        
        step += 1
        done = terminated or truncated
    
    # T_out is already stored correctly from info dict
    
    # Compute peak load (1-hour average)
    power_array = np.array(trajectories['power'])
    # Reshape to hourly averages
    n_hours = len(power_array) // 60
    if n_hours > 0:
        power_hourly = power_array[:n_hours * 60].reshape(n_hours, 60).mean(axis=1)
        peak_load = power_hourly.max()
    else:
        peak_load = power_array.max()
    
    metrics = {
        'total_cost': total_cost,
        'total_discomfort': total_discomfort,
        'total_energy': total_energy,
        'total_cycles': cycles,
        'peak_load': peak_load,
        'trajectories': trajectories,
        'masked_off_blocked': masked_off_blocked,
        'masked_on_blocked': masked_on_blocked,
        'total_steps': step
    }
    
    return metrics

# ============================================================================
# FIGURE GENERATION
# ============================================================================

def create_output_folder():
    """Create output folder if it doesn't exist."""
    os.makedirs('output', exist_ok=True)

def figure_1_micro_dynamics(baseline_metrics: Dict, pi_drl_metrics: Dict, 
                            test_df: pd.DataFrame):
    """
    Fig 1: Micro-dynamics (4-hour zoom).
    """
    print("Generating Figure 1: Micro-Dynamics...")
    
    # Find a 4-hour window in test data (e.g., first 4 hours)
    window_hours = 4
    window_minutes = window_hours * 60
    
    baseline_traj = baseline_metrics['trajectories']
    pi_drl_traj = pi_drl_metrics['trajectories']
    
    # Get time indices
    times = baseline_traj['time'][:window_minutes]
    if not times or (times[0] is None and len(times) > 0):
        # Use index numbers if timestamps not available
        times = range(min(window_minutes, len(baseline_traj['time'])))
    elif isinstance(times[0], pd.Timestamp):
        # Convert timestamps to hours from start
        start_time = times[0]
        times = [(t - start_time).total_seconds() / 3600.0 for t in times]
    else:
        times = list(range(min(window_minutes, len(baseline_traj['time']))))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Top subplot: Temperatures
    ax1.plot(times, baseline_traj['T_in'][:window_minutes], 
             label='Baseline', linewidth=2, color='blue')
    ax1.plot(times, pi_drl_traj['T_in'][:window_minutes], 
             label='PI-DRL', linewidth=2, color='red', linestyle='--')
    ax1.axhline(y=T_set, color='green', linestyle=':', linewidth=2, label=f'Setpoint ({T_set}°C)')
    ax1.axhspan(T_set - T_deadband, T_set + T_deadband, 
                alpha=0.2, color='green', label='Deadband')
    ax1.set_ylabel('Indoor Temperature [°C]', fontsize=12)
    ax1.set_title('Micro-Dynamics: Temperature Response', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Bottom subplot: Actions
    ax2.plot(times, baseline_traj['actions'][:window_minutes], 
             label='Baseline', linewidth=2, color='blue', drawstyle='steps-post')
    ax2.plot(times, pi_drl_traj['actions'][:window_minutes], 
             label='PI-DRL', linewidth=2, color='red', linestyle='--', drawstyle='steps-post')
    ax2.set_ylabel('HVAC Action', fontsize=12)
    ax2.set_xlabel('Time', fontsize=12)
    ax2.set_ylim([-0.1, 1.1])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['OFF', 'ON'])
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_1_Micro_Dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_1_Micro_Dynamics.png")

def figure_2_safety_verification(baseline_metrics: Dict, pi_drl_metrics: Dict):
    """
    Fig 2: Safety verification (compressor runtime histogram).
    """
    print("Generating Figure 2: Safety Verification...")
    
    def compute_runtimes(actions: List[int]) -> List[int]:
        """Compute runtime for each ON cycle."""
        runtimes = []
        current_runtime = 0
        in_cycle = False
        
        for action in actions:
            if action == 1:
                if not in_cycle:
                    in_cycle = True
                    current_runtime = 1
                else:
                    current_runtime += 1
            else:
                if in_cycle:
                    runtimes.append(current_runtime)
                    in_cycle = False
                    current_runtime = 0
        
        # Handle case where cycle ends at end of episode
        if in_cycle:
            runtimes.append(current_runtime)
        
        return runtimes
    
    baseline_runtimes = compute_runtimes(baseline_metrics['trajectories']['actions'])
    pi_drl_runtimes = compute_runtimes(pi_drl_metrics['trajectories']['actions'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Baseline histogram
    ax1.hist(baseline_runtimes, bins=30, color='blue', alpha=0.7, edgecolor='black')
    ax1.axvline(x=LOCKOUT_TIME_MIN, color='red', linestyle='--', linewidth=2, 
                label=f'Lockout ({LOCKOUT_TIME_MIN} min)')
    ax1.set_xlabel('Runtime [minutes]', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Baseline: Compressor Runtime Distribution', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # PI-DRL histogram
    ax2.hist(pi_drl_runtimes, bins=30, color='red', alpha=0.7, edgecolor='black')
    ax2.axvline(x=LOCKOUT_TIME_MIN, color='red', linestyle='--', linewidth=2, 
                label=f'Lockout ({LOCKOUT_TIME_MIN} min)')
    ax2.set_xlabel('Runtime [minutes]', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('PI-DRL: Compressor Runtime Distribution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_2_Safety_Verification.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_2_Safety_Verification.png")

def figure_3_policy_heatmap(pi_drl_agent, test_df: pd.DataFrame):
    """
    Fig 3: Policy heatmap (explainable policy).
    """
    print("Generating Figure 3: Policy Heatmap...")
    
    # Create grid
    hours = np.arange(0, 24, 1)
    T_out_min = test_df['T_out'].min()
    T_out_max = test_df['T_out'].max()
    T_out_range = np.linspace(T_out_min, T_out_max, 50)
    
    # Representative values
    T_in_rep = T_set
    T_mass_rep = T_set
    Price_rep_peak = 0.30
    Price_rep_offpeak = 0.10
    
    # Compute policy probabilities
    prob_on = np.zeros((len(T_out_range), len(hours)))
    
    for i, T_out in enumerate(T_out_range):
        for j, hour in enumerate(hours):
            # Determine price based on hour
            if 16 <= hour < 21:
                Price = Price_rep_peak
            else:
                Price = Price_rep_offpeak
            
            time_sin = np.sin(2 * np.pi * hour / 24.0)
            time_cos = np.cos(2 * np.pi * hour / 24.0)
            
            # Create observation
            obs = np.array([T_in_rep, T_out, T_mass_rep, Price, time_sin, time_cos], 
                          dtype=np.float32)
            
            # Get action probability from policy
            try:
                # Use the policy's action distribution
                obs_tensor = pi_drl_agent.policy.obs_to_tensor(obs)[0]
                dist = pi_drl_agent.policy.get_distribution(obs_tensor)
                if hasattr(dist, 'distribution'):
                    probs = dist.distribution.probs
                    if len(probs.shape) > 1:
                        prob_on[i, j] = probs[0, 1].item()  # Probability of action=1
                    else:
                        prob_on[i, j] = probs[1].item()
                else:
                    # Fallback: sample multiple times
                    actions = []
                    for _ in range(100):
                        action, _ = pi_drl_agent.predict(obs, deterministic=False)
                        actions.append(action)
                    prob_on[i, j] = np.mean(actions)
            except Exception as e:
                # Fallback: use predict with deterministic=False multiple times
                actions = []
                for _ in range(100):
                    action, _ = pi_drl_agent.predict(obs, deterministic=False)
                    actions.append(action)
                prob_on[i, j] = np.mean(actions)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(prob_on, aspect='auto', origin='lower', cmap='RdYlBu_r',
                   extent=[hours[0], hours[-1], T_out_min, T_out_max])
    
    # Shade peak price window
    ax.axvspan(16, 21, alpha=0.3, color='yellow', label='Peak Price Window')
    
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Outdoor Temperature [°C]', fontsize=12)
    ax.set_title('PI-DRL Policy Heatmap: P(ON) vs Hour and Outdoor Temperature', 
                 fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('P(ON)', fontsize=12)
    
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_3_Policy_Heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_3_Policy_Heatmap.png")

def figure_4_multi_objective_radar(baseline_metrics: Dict, pi_drl_metrics: Dict):
    """
    Fig 4: Multi-objective radar chart.
    """
    print("Generating Figure 4: Multi-Objective Radar Chart...")
    
    # Extract metrics
    metrics_baseline = {
        'Cost': baseline_metrics['total_cost'],
        'Discomfort': baseline_metrics['total_discomfort'],
        'Peak Load': baseline_metrics['peak_load'],
        'Cycles': baseline_metrics['total_cycles'],
        'Energy': baseline_metrics['total_energy']
    }
    
    metrics_pi_drl = {
        'Cost': pi_drl_metrics['total_cost'],
        'Discomfort': pi_drl_metrics['total_discomfort'],
        'Peak Load': pi_drl_metrics['peak_load'],
        'Cycles': pi_drl_metrics['total_cycles'],
        'Energy': pi_drl_metrics['total_energy']
    }
    
    # Normalize metrics (higher is better)
    all_values = {k: [metrics_baseline[k], metrics_pi_drl[k]] for k in metrics_baseline}
    
    normalized_baseline = {}
    normalized_pi_drl = {}
    
    for metric, values in all_values.items():
        v_min = min(values)
        v_max = max(values)
        if v_max == v_min:
            normalized_baseline[metric] = 0.5
            normalized_pi_drl[metric] = 0.5
        else:
            # For "smaller is better" metrics, invert
            normalized_baseline[metric] = (v_max - metrics_baseline[metric]) / (v_max - v_min + 1e-10)
            normalized_pi_drl[metric] = (v_max - metrics_pi_drl[metric]) / (v_max - v_min + 1e-10)
    
    # Create radar chart
    categories = list(metrics_baseline.keys())
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    values_baseline = [normalized_baseline[cat] for cat in categories]
    values_baseline += values_baseline[:1]
    
    values_pi_drl = [normalized_pi_drl[cat] for cat in categories]
    values_pi_drl += values_pi_drl[:1]
    
    ax.plot(angles, values_baseline, 'o-', linewidth=2, label='Baseline', color='blue')
    ax.fill(angles, values_baseline, alpha=0.25, color='blue')
    
    ax.plot(angles, values_pi_drl, 'o-', linewidth=2, label='PI-DRL', color='red')
    ax.fill(angles, values_pi_drl, alpha=0.25, color='red')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim([0, 1])
    ax.set_title('Multi-Objective Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('output/Figure_4_Multi_Objective_Radar.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_4_Multi_Objective_Radar.png")

def figure_5_robustness(baseline_metrics_nom: Dict, pi_drl_metrics_nom: Dict,
                       test_df: pd.DataFrame, pi_drl_agent):
    """
    Fig 5: Robustness vs R-value multiplier.
    """
    print("Generating Figure 5: Robustness Analysis...")
    
    R_multipliers = [0.8, 0.9, 1.0, 1.1, 1.2]
    
    baseline_costs = []
    pi_drl_costs = []
    
    for R_mult in R_multipliers:
        # Create custom thermal parameters with scaled resistances
        custom_params = {
            'R_i': R_i_nom * R_mult,
            'R_w': R_w_nom * R_mult,
            'R_o': R_o_nom * R_mult
        }
        
        # Evaluate baseline with custom parameters
        baseline = BaselineThermostat()
        baseline_metrics = evaluate_controller(None, baseline, test_df, custom_thermal_params=custom_params)
        baseline_costs.append(baseline_metrics['total_cost'])
        
        # Evaluate PI-DRL with custom parameters
        pi_drl_metrics = evaluate_controller(None, pi_drl_agent, test_df, custom_thermal_params=custom_params)
        pi_drl_costs.append(pi_drl_metrics['total_cost'])
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(R_multipliers, baseline_costs, 'o-', linewidth=2, markersize=8, 
            label='Baseline', color='blue')
    ax.plot(R_multipliers, pi_drl_costs, 's-', linewidth=2, markersize=8, 
            label='PI-DRL', color='red')
    ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, 
               label='Nominal (1.0)')
    
    ax.set_xlabel('R-Value Multiplier', fontsize=12)
    ax.set_ylabel('Total Cost [$]', fontsize=12)
    ax.set_title('Robustness Analysis: Cost vs Thermal Resistance Multiplier', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_5_Robustness.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_5_Robustness.png")

def figure_6_comfort_distribution(baseline_metrics: Dict, pi_drl_metrics: Dict):
    """
    Fig 6: Comfort distribution (split violin plot).
    """
    print("Generating Figure 6: Comfort Distribution...")
    
    baseline_temps = baseline_metrics['trajectories']['T_in']
    pi_drl_temps = pi_drl_metrics['trajectories']['T_in']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create data for violin plot
    data = [baseline_temps, pi_drl_temps]
    positions = [1, 2]
    labels = ['Baseline', 'PI-DRL']
    
    parts = ax.violinplot(data, positions=positions, widths=0.6, 
                         showmeans=True, showmedians=True)
    
    # Customize violins
    for pc in parts['bodies']:
        pc.set_facecolor('lightblue')
        pc.set_alpha(0.7)
    
    # Shade comfort zone
    ax.axhspan(T_comfort_min, T_set + T_deadband, alpha=0.2, color='green', 
               label='Comfort Zone')
    ax.axhline(y=T_set, color='green', linestyle='--', linewidth=2, 
               label=f'Setpoint ({T_set}°C)')
    
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Indoor Temperature [°C]', fontsize=12)
    ax.set_title('Comfort Distribution: Indoor Temperature Histogram', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('output/Figure_6_Comfort_Distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_6_Comfort_Distribution.png")

def figure_7_price_response(baseline_metrics: Dict, pi_drl_metrics: Dict, test_df: pd.DataFrame):
    """
    Fig 7: Price response - average power profile.
    """
    print("Generating Figure 7: Price Response...")
    
    baseline_power = np.array(baseline_metrics['trajectories']['power'])
    pi_drl_power = np.array(pi_drl_metrics['trajectories']['power'])
    
    # Get hours from test_df
    hours = test_df.index.hour + test_df.index.minute / 60.0
    hours = hours[:len(baseline_power)]
    
    # Compute average power per hour
    hours_int = np.floor(hours).astype(int)
    unique_hours = np.arange(0, 24)
    
    baseline_avg_power = []
    pi_drl_avg_power = []
    
    for h in unique_hours:
        mask = hours_int == h
        if np.any(mask):
            baseline_avg_power.append(np.mean(baseline_power[mask]))
            pi_drl_avg_power.append(np.mean(pi_drl_power[mask]))
        else:
            baseline_avg_power.append(0.0)
            pi_drl_avg_power.append(0.0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(unique_hours, baseline_avg_power, 'o-', linewidth=2, markersize=6, 
            label='Baseline', color='blue')
    ax.plot(unique_hours, pi_drl_avg_power, 's-', linewidth=2, markersize=6, 
            label='PI-DRL', color='red')
    
    # Shade peak price window
    ax.axvspan(16, 21, alpha=0.3, color='yellow', label='Peak Price Window')
    
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Average Power [kW]', fontsize=12)
    ax.set_title('Price Response: Average Power Profile vs Hour of Day', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_7_Price_Response.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved to output/Figure_7_Price_Response.png")

# ============================================================================
# TABLE GENERATION
# ============================================================================

def table_1_system_parameters():
    """
    Table 1: System parameters and hyperparameters.
    """
    print("Generating Table 1: System Parameters...")
    
    data = {
        'Parameter': [
            'R_i [°C/kW]', 'R_w [°C/kW]', 'R_o [°C/kW]',
            'C_in [kWh/°C]', 'C_m [kWh/°C]',
            'Q_hvac [kW]', 'T_set [°C]', 'T_deadband [°C]',
            'T_comfort_min [°C]', 'T_comfort_max [°C]',
            'Lockout Time [min]',
            'PPO Learning Rate', 'PPO Gamma', 'PPO Batch Size',
            'PPO N Steps', 'PPO Clip Range', 'PPO N Epochs',
            'Lambda Cost', 'Lambda Discomfort', 'Lambda Penalty',
            'Sensor Noise Std [°C]', 'Randomization Range'
        ],
        'Value': [
            R_i_nom, R_w_nom, R_o_nom,
            C_in_nom, C_m_nom,
            Q_hvac_nom, T_set, T_deadband,
            T_comfort_min, T_comfort_max,
            LOCKOUT_TIME_MIN,
            PPO_LEARNING_RATE, PPO_GAMMA, PPO_BATCH_SIZE,
            PPO_N_STEPS, PPO_CLIP_RANGE, PPO_N_EPOCHS,
            LAMBDA_COST, LAMBDA_DISCOMFORT, LAMBDA_PENALTY,
            SENSOR_NOISE_STD, RANDOMIZATION_RANGE
        ]
    }
    
    df = pd.DataFrame(data)
    df.to_csv('output/Table_1_System_Parameters.csv', index=False)
    print("  Saved to output/Table_1_System_Parameters.csv")

def table_2_performance_summary(baseline_metrics: Dict, pi_drl_metrics: Dict):
    """
    Table 2: Performance summary.
    """
    print("Generating Table 2: Performance Summary...")
    
    data = {
        'Model': ['Baseline', 'PI-DRL'],
        'Total Cost [$]': [baseline_metrics['total_cost'], pi_drl_metrics['total_cost']],
        'Total Discomfort': [baseline_metrics['total_discomfort'], pi_drl_metrics['total_discomfort']],
        'Total Cycles': [baseline_metrics['total_cycles'], pi_drl_metrics['total_cycles']],
        'Total Energy [kWh]': [baseline_metrics['total_energy'], pi_drl_metrics['total_energy']]
    }
    
    df = pd.DataFrame(data)
    df.to_csv('output/Table_2_Performance_Summary.csv', index=False)
    print("  Saved to output/Table_2_Performance_Summary.csv")
    
    # Print to console
    print("\n" + "="*60)
    print("PERFORMANCE SUMMARY")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60 + "\n")

def table_3_grid_impact(baseline_metrics: Dict, pi_drl_metrics: Dict, test_df: pd.DataFrame):
    """
    Table 3: Grid impact (peak vs off-peak).
    """
    print("Generating Table 3: Grid Impact...")
    
    baseline_power = np.array(baseline_metrics['trajectories']['power'])
    pi_drl_power = np.array(pi_drl_metrics['trajectories']['power'])
    
    # Get hours
    hours = test_df.index.hour + test_df.index.minute / 60.0
    hours = hours[:len(baseline_power)]
    
    # Peak hours: 16-21
    peak_mask = (hours >= 16) & (hours < 21)
    offpeak_mask = ~peak_mask
    
    baseline_peak_avg = np.mean(baseline_power[peak_mask]) if np.any(peak_mask) else 0.0
    baseline_offpeak_avg = np.mean(baseline_power[offpeak_mask]) if np.any(offpeak_mask) else 0.0
    
    pi_drl_peak_avg = np.mean(pi_drl_power[peak_mask]) if np.any(peak_mask) else 0.0
    pi_drl_offpeak_avg = np.mean(pi_drl_power[offpeak_mask]) if np.any(offpeak_mask) else 0.0
    
    peak_reduction_pct = ((baseline_peak_avg - pi_drl_peak_avg) / baseline_peak_avg * 100) if baseline_peak_avg > 0 else 0.0
    
    data = {
        'Metric': [
            'Average Power - Peak Hours (16-21) [kW]',
            'Average Power - Off-Peak Hours [kW]',
            'Peak Reduction (%)'
        ],
        'Baseline': [
            baseline_peak_avg,
            baseline_offpeak_avg,
            '-'
        ],
        'PI-DRL': [
            pi_drl_peak_avg,
            pi_drl_offpeak_avg,
            f'{peak_reduction_pct:.2f}%'
        ]
    }
    
    df = pd.DataFrame(data)
    df.to_csv('output/Table_3_Grid_Impact.csv', index=False)
    print("  Saved to output/Table_3_Grid_Impact.csv")
    
    # Print to console
    print("\n" + "="*60)
    print("GRID IMPACT")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60 + "\n")

def table_4_safety_shield_activity(env_train: SafetyHVACEnv, env_test: SafetyHVACEnv, 
                                   baseline_metrics: Dict, pi_drl_metrics: Dict):
    """
    Table 4: Safety shield activity.
    """
    print("Generating Table 4: Safety Shield Activity...")
    
    # Training stats (from training environment)
    train_total_steps = env_train.stats['total_steps']
    train_off_blocked = env_train.stats['masked_off_blocked']
    train_on_blocked = env_train.stats['masked_on_blocked']
    train_mask_active_pct = ((train_off_blocked + train_on_blocked) / train_total_steps * 100) if train_total_steps > 0 else 0.0
    
    # Testing stats (from PI-DRL evaluation - baseline doesn't use safety mask in same way)
    test_total_steps = pi_drl_metrics.get('total_steps', len(pi_drl_metrics['trajectories']['actions']))
    test_off_blocked = pi_drl_metrics.get('masked_off_blocked', 0)
    test_on_blocked = pi_drl_metrics.get('masked_on_blocked', 0)
    test_mask_active_pct = ((test_off_blocked + test_on_blocked) / test_total_steps * 100) if test_total_steps > 0 else 0.0
    
    data = {
        'Phase': ['Training', 'Testing'],
        'Total Timesteps': [train_total_steps, test_total_steps],
        'ON→OFF Blocked': [train_off_blocked, test_off_blocked],
        'OFF→ON Blocked': [train_on_blocked, test_on_blocked],
        'Mask Active (%)': [f'{train_mask_active_pct:.2f}%', f'{test_mask_active_pct:.2f}%']
    }
    
    df = pd.DataFrame(data)
    df.to_csv('output/Table_4_Safety_Shield_Activity.csv', index=False)
    print("  Saved to output/Table_4_Safety_Shield_Activity.csv")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("Robust, Safety-Critical 2R2C Physics-Informed Deep Reinforcement Learning")
    print("Framework for Residential HVAC Control")
    print("="*80)
    print()
    
    # Create output folder
    create_output_folder()
    
    # Step 1: Download and preprocess data
    print("\n" + "="*80)
    print("STEP 1: DATA PIPELINE")
    print("="*80)
    data_url = "https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip"
    dataframes = download_and_extract_data(data_url)
    df_merged = preprocess_data(dataframes)
    train_df, test_df = train_test_split(df_merged, train_ratio=0.8)
    
    # Step 2: Create environments
    print("\n" + "="*80)
    print("STEP 2: ENVIRONMENT SETUP")
    print("="*80)
    env_train = SafetyHVACEnv(train_df, randomize_physics=True, episode_length_days=7)
    env_test = SafetyHVACEnv(test_df, randomize_physics=False, episode_length_days=365)
    
    # Step 3: Train PI-DRL agent
    print("\n" + "="*80)
    print("STEP 3: TRAINING PI-DRL AGENT")
    print("="*80)
    print(f"Training PPO agent for {PPO_TOTAL_TIMESTEPS} timesteps...")
    
    # Create vectorized environment for training
    def make_env():
        return SafetyHVACEnv(train_df, randomize_physics=True, episode_length_days=7)
    
    vec_env = make_vec_env(make_env, n_envs=1)
    
    # Create PPO agent
    pi_drl_agent = PPO(
        'MlpPolicy',
        vec_env,
        learning_rate=PPO_LEARNING_RATE,
        gamma=PPO_GAMMA,
        batch_size=PPO_BATCH_SIZE,
        n_steps=PPO_N_STEPS,
        clip_range=PPO_CLIP_RANGE,
        n_epochs=PPO_N_EPOCHS,
        verbose=1,
        seed=RANDOM_SEED
    )
    
    # Train
    pi_drl_agent.learn(total_timesteps=PPO_TOTAL_TIMESTEPS, progress_bar=True)
    print("Training completed!")
    
    # Step 4: Evaluate baseline
    print("\n" + "="*80)
    print("STEP 4: EVALUATING BASELINE CONTROLLER")
    print("="*80)
    baseline = BaselineThermostat()
    baseline_metrics = evaluate_controller(env_test, baseline, test_df)
    
    # Step 5: Evaluate PI-DRL
    print("\n" + "="*80)
    print("STEP 5: EVALUATING PI-DRL AGENT")
    print("="*80)
    pi_drl_metrics = evaluate_controller(env_test, pi_drl_agent, test_df)
    
    # Step 6: Generate tables
    print("\n" + "="*80)
    print("STEP 6: GENERATING TABLES")
    print("="*80)
    table_1_system_parameters()
    table_2_performance_summary(baseline_metrics, pi_drl_metrics)
    table_3_grid_impact(baseline_metrics, pi_drl_metrics, test_df)
    table_4_safety_shield_activity(env_train, env_test, baseline_metrics, pi_drl_metrics)
    
    # Step 7: Generate figures
    print("\n" + "="*80)
    print("STEP 7: GENERATING FIGURES")
    print("="*80)
    figure_1_micro_dynamics(baseline_metrics, pi_drl_metrics, test_df)
    figure_2_safety_verification(baseline_metrics, pi_drl_metrics)
    figure_3_policy_heatmap(pi_drl_agent, test_df)
    figure_4_multi_objective_radar(baseline_metrics, pi_drl_metrics)
    
    # For robustness analysis, need to evaluate with different R multipliers
    baseline_metrics_nom = evaluate_controller(env_test, baseline, test_df)
    pi_drl_metrics_nom = evaluate_controller(env_test, pi_drl_agent, test_df)
    figure_5_robustness(baseline_metrics_nom, pi_drl_metrics_nom, test_df, pi_drl_agent)
    
    figure_6_comfort_distribution(baseline_metrics, pi_drl_metrics)
    figure_7_price_response(baseline_metrics, pi_drl_metrics, test_df)
    
    print("\n" + "="*80)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nOutputs saved to: output/")
    print("  - 7 figures (PNG, 300 dpi)")
    print("  - 4 tables (CSV)")
    print()
