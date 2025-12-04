"""
Robust, Safety-Critical 2R2C PI-DRL Controller for Residential HVAC
Complete end-to-end pipeline: data download → ETL → training → evaluation → plotting
"""

import os
import zipfile
import io
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
import warnings
warnings.filterwarnings('ignore')
pd.options.mode.chained_assignment = None  # Suppress SettingWithCopyWarning

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Create output directory
os.makedirs("output", exist_ok=True)

# ============================================================================
# 1. DATA DOWNLOAD AND PREPROCESSING
# ============================================================================

def download_and_extract_data():
    """Download and extract data from GitHub."""
    print("Downloading data...")
    url = "https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip"
    
    with urllib.request.urlopen(url) as response:
        zip_data = response.read()
    
    print("Extracting data...")
    zip_file = zipfile.ZipFile(io.BytesIO(zip_data))
    
    # Find files by basename patterns
    elec_whe_file = None
    elec_hpe_file = None
    climate_file = None
    
    for file_info in zip_file.namelist():
        # Get basename (filename without path)
        basename = os.path.basename(file_info)
        # Remove extension for comparison
        basename_no_ext = os.path.splitext(basename)[0]
        
        if basename_no_ext.startswith("Electricity_WHE"):
            elec_whe_file = file_info
        elif basename_no_ext.startswith("Electricity_HPE"):
            elec_hpe_file = file_info
        elif basename_no_ext.startswith("Climate_HourlyWeathe"):
            climate_file = file_info
    
    if elec_whe_file is None:
        raise FileNotFoundError("Could not find file starting with 'Electricity_WHE'")
    if elec_hpe_file is None:
        raise FileNotFoundError("Could not find file starting with 'Electricity_HPE'")
    if climate_file is None:
        raise FileNotFoundError("Could not find file starting with 'Climate_HourlyWeathe'")
    
    print(f"Found files: {elec_whe_file}, {elec_hpe_file}, {climate_file}")
    
    # Extract to temp directory
    zip_file.extractall("temp_data")
    
    # Helper function to read CSV with multiple encoding attempts
    def read_csv_robust(filepath):
        encodings = ['utf-8', 'latin-1', 'cp1252']
        separators = [',', '\t', ';']
        
        for encoding in encodings:
            for sep in separators:
                try:
                    return pd.read_csv(filepath, encoding=encoding, sep=sep)
                except:
                    continue
        # Last resort: try default pandas read
        return pd.read_csv(filepath)
    
    # Load files (handle both CSV and text files, with subdirectories)
    elec_whe_path = os.path.join("temp_data", elec_whe_file)
    elec_hpe_path = os.path.join("temp_data", elec_hpe_file)
    climate_path = os.path.join("temp_data", climate_file)
    
    elec_whe = read_csv_robust(elec_whe_path)
    elec_hpe = read_csv_robust(elec_hpe_path)
    climate = read_csv_robust(climate_path)
    
    print(f"Loaded data shapes: WHE={elec_whe.shape}, HPE={elec_hpe.shape}, Climate={climate.shape}")
    
    return elec_whe, elec_hpe, climate

def preprocess_data(elec_whe, elec_hpe, climate):
    """Preprocess and merge data."""
    print("Preprocessing data...")
    
    # Process timestamps
    def parse_timestamp(df, col_name):
        df = df.copy()
        df[col_name] = pd.to_datetime(df[col_name])
        df.set_index(col_name, inplace=True)
        return df
    
    elec_whe = parse_timestamp(elec_whe, elec_whe.columns[0])
    elec_hpe = parse_timestamp(elec_hpe, elec_hpe.columns[0])
    climate = parse_timestamp(climate, climate.columns[0])
    
    # Find temperature column in climate data
    temp_col = None
    for col in climate.columns:
        if 'temp' in col.lower() or 'temperature' in col.lower() or 'T' in col:
            temp_col = col
            break
    if temp_col is None:
        temp_col = climate.columns[0]  # Use first column as fallback
    
    climate = climate[[temp_col]].rename(columns={temp_col: 'T_out'})
    
    # Resample climate to 1-minute using interpolation
    climate_1min = climate.resample('1T').interpolate(method='time')
    
    # Create a common time index (1-minute resolution)
    # Find the overlapping time range
    start_time = max(elec_whe.index.min(), climate_1min.index.min())
    end_time = min(elec_whe.index.max(), climate_1min.index.max())
    
    # Create 1-minute index
    time_index = pd.date_range(start=start_time, end=end_time, freq='1T')
    
    # Reindex and interpolate (using newer pandas syntax)
    elec_whe_1min = elec_whe.reindex(time_index).interpolate(method='time').ffill().bfill()
    climate_1min_aligned = climate_1min.reindex(time_index).interpolate(method='time')
    
    # Merge
    df = elec_whe_1min.join(climate_1min_aligned, how='inner')
    
    # Fill any remaining NaN in T_out using forward fill
    df['T_out'] = df['T_out'].ffill().bfill()
    
    # Create TOU price column
    def get_tou_price(timestamp):
        hour = timestamp.hour
        if 16 <= hour < 21:
            return 0.30  # Peak
        else:
            return 0.10  # Off-peak
    
    df['Price'] = df.index.map(get_tou_price)
    
    # Create time features
    df['hour'] = df.index.hour
    df['time_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['time_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Remove any NaN rows
    df = df.dropna()
    
    # Ensure T_out column exists
    if 'T_out' not in df.columns:
        # Try to find it or create a default
        for col in df.columns:
            if 'temp' in col.lower() or 'temperature' in col.lower():
                df['T_out'] = df[col]
                break
        if 'T_out' not in df.columns:
            df['T_out'] = 20.0  # Default temperature
    
    # Split chronologically: 80% train, 20% test
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Training data: {len(train_df)} rows")
    print(f"Test data: {len(test_df)} rows")
    print(f"T_out range: {df['T_out'].min():.2f} to {df['T_out'].max():.2f} °C")
    
    return train_df, test_df, df

# ============================================================================
# 2. ENVIRONMENT: 2R2C HVAC MODEL WITH SAFETY
# ============================================================================

class SafetyHVACEnv(gym.Env):
    """
    2R2C Heating Model with Safety Constraints.
    State: [T_in_obs, T_out, T_mass, Price, time_sin, time_cos]
    Action: discrete {0: OFF, 1: ON}
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 4}
    
    def __init__(self, data_df, nominal_params=None, domain_randomize=False, episode_length_days=7):
        super().__init__()
        
        # Nominal parameters (R in K/kW, C in kWh/K)
        if nominal_params is None:
            self.nominal_params = {
                'R_i': 0.5,   # Indoor resistance
                'R_w': 0.3,   # Wall resistance
                'R_o': 0.2,   # Outdoor resistance
                'C_in': 0.1,  # Indoor capacitance
                'C_m': 0.5    # Mass capacitance
            }
        else:
            self.nominal_params = nominal_params
        
        self.domain_randomize = domain_randomize
        self.episode_length_days = episode_length_days
        self.data_df = data_df.copy()
        
        # Time step
        self.dt = 60.0  # seconds
        self.dt_hours = self.dt / 3600.0
        
        # HVAC parameters
        self.Q_hvac_nominal = 4.0  # kW when ON
        
        # Safety constraints
        self.lockout_time = 15  # minutes
        
        # State space: [T_in_obs, T_out, T_mass, Price, time_sin, time_cos]
        self.observation_space = spaces.Box(
            low=np.array([-10.0, -30.0, -10.0, 0.0, -1.0, -1.0]),
            high=np.array([40.0, 40.0, 40.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # Action space: {0: OFF, 1: ON}
        self.action_space = spaces.Discrete(2)
        
        # Episode management
        self.current_episode_start_idx = None
        self.current_episode_end_idx = None
        self.current_idx = None
        self.episode_length = None
        
        # State variables
        self.T_in_true = None
        self.T_mass = None
        self.current_params = None
        
        # Safety tracking
        self.runtime = 0  # minutes since last ON
        self.offtime = 0  # minutes since last OFF
        self.last_action = 0
        
        # Statistics
        self.masked_off_count = 0
        self.masked_on_count = 0
        self.total_steps = 0
        
        # Reward parameters
        self.lambda_cost = 1.0
        self.lambda_discomfort = 50.0
        self.lambda_penalty = 10.0
        self.setpoint = 21.0
        self.comfort_low = 19.5
        self.comfort_high = 24.0
        
        # Episode data
        self.episode_data = []
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Sample episode window
        if self.domain_randomize:
            # Random 7-day window
            max_start = max(0, len(self.data_df) - self.episode_length_days * 24 * 60)
            if max_start > 0:
                self.current_episode_start_idx = self.np_random.integers(0, max_start)
            else:
                self.current_episode_start_idx = 0
        else:
            # Use full data range
            self.current_episode_start_idx = 0
        
        # Calculate end index
        requested_length = self.episode_length_days * 24 * 60
        self.current_episode_end_idx = min(
            self.current_episode_start_idx + requested_length,
            len(self.data_df)
        )
        self.episode_length = self.current_episode_end_idx - self.current_episode_start_idx
        self.current_idx = self.current_episode_start_idx
        
        # Domain randomization: sample parameters
        if self.domain_randomize:
            self.current_params = {}
            for key, val in self.nominal_params.items():
                multiplier = self.np_random.uniform(0.85, 1.15)
                self.current_params[key] = val * multiplier
        else:
            self.current_params = self.nominal_params.copy()
        
    # Initialize states (use outdoor temp as initial guess)
    row = self.data_df.iloc[self.current_idx]
    T_out = row.get('T_out', 20.0)
    if pd.isna(T_out):
        T_out = 20.0
    self.T_in_true = T_out + 2.0  # Slightly warmer indoors
    self.T_mass = T_out + 1.0
        
        # Reset safety tracking
        self.runtime = 0
        self.offtime = 0
        self.last_action = 0
        self.masked_off_count = 0
        self.masked_on_count = 0
        self.total_steps = 0
        self.episode_data = []
        
        # Get observation
        obs = self._get_observation()
        
        return obs, {}
    
    def _get_observation(self):
        """Get current observation with noise on T_in."""
        if self.current_idx >= len(self.data_df):
            # Return last valid observation
            self.current_idx = len(self.data_df) - 1
        
        row = self.data_df.iloc[self.current_idx]
        
        # Extract T_out
        T_out = row.get('T_out', 20.0)
        if pd.isna(T_out):
            T_out = 20.0
        
        Price = row.get('Price', 0.1)
        time_sin = row.get('time_sin', 0.0)
        time_cos = row.get('time_cos', 0.0)
        
        # Add Gaussian noise to T_in
        T_in_obs = self.T_in_true + self.np_random.normal(0.0, 0.1)
        
        obs = np.array([
            T_in_obs,
            T_out,
            self.T_mass,
            Price,
            time_sin,
            time_cos
        ], dtype=np.float32)
        
        return obs
    
    def _compute_dynamics(self, action, T_out):
        """Compute 2R2C dynamics."""
        # Q_hvac: positive when heating (increases T_in)
        Q_hvac = action * self.Q_hvac_nominal  # kW
        
        # Extract parameters
        R_i = self.current_params['R_i']
        R_w = self.current_params['R_w']
        R_o = self.current_params['R_o']
        C_in = self.current_params['C_in']
        C_m = self.current_params['C_m']
        
        # 2R2C model equations
        # dT_in/dt = (T_mass - T_in) / (R_i * C_in) + Q_hvac / C_in
        # dT_mass/dt = (T_out - T_mass) / (R_o * C_m) - (T_mass - T_in) / (R_w * C_m)
        
        dT_in_dt = (self.T_mass - self.T_in_true) / (R_i * C_in) + Q_hvac / C_in
        dT_mass_dt = (T_out - self.T_mass) / (R_o * C_m) - (self.T_mass - self.T_in_true) / (R_w * C_m)
        
        # Euler integration
        self.T_in_true += dT_in_dt * self.dt_hours
        self.T_mass += dT_mass_dt * self.dt_hours
    
    def step(self, action):
        """Execute one step."""
        self.total_steps += 1
        
        # Safety layer: enforce lockout
        original_action = action
        
        if action == 0:  # Policy wants OFF
            if self.runtime < self.lockout_time:
                action = 1  # Force ON
                self.masked_off_count += 1
        
        if action == 1:  # Policy wants ON
            if self.offtime < self.lockout_time:
                action = 0  # Force OFF
                self.masked_on_count += 1
        
        # Update runtime/offtime counters
        if action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.runtime = 0
            self.offtime += 1
        
        self.last_action = action
        
        # Get current data row
        if self.current_idx >= len(self.data_df):
            T_out = self.data_df.iloc[-1].get('T_out', 20.0)
            Price = self.data_df.iloc[-1].get('Price', 0.1)
        else:
            row = self.data_df.iloc[self.current_idx]
            T_out = row.get('T_out', 20.0)
            if pd.isna(T_out):
                T_out = 20.0
            Price = row.get('Price', 0.1)
        
        # Compute dynamics
        self._compute_dynamics(action, T_out)
        
        # Compute reward
        power_kw = action * self.Q_hvac_nominal
        cost_t = power_kw * Price * self.dt_hours
        discomfort_t = (self.T_in_true - self.setpoint) ** 2
        
        # Comfort penalty
        if self.T_in_true < self.comfort_low or self.T_in_true > self.comfort_high:
            penalty = 1.0
        else:
            penalty = 0.0
        
        reward = -(
            self.lambda_cost * cost_t +
            self.lambda_discomfort * discomfort_t +
            self.lambda_penalty * penalty
        )
        
        # Store episode data
        self.episode_data.append({
            'T_in_true': self.T_in_true,
            'T_out': T_out,
            'T_mass': self.T_mass,
            'action': action,
            'original_action': original_action,
            'power_kw': power_kw,
            'cost': cost_t,
            'discomfort': discomfort_t,
            'penalty': penalty,
            'reward': reward,
            'runtime': self.runtime,
            'offtime': self.offtime,
            'masked': (action != original_action)
        })
        
        # Advance time
        self.current_idx += 1
        terminated = self.current_idx >= self.current_episode_end_idx
        truncated = False
        
        # Get next observation
        if terminated:
            obs = self._get_observation()  # Final observation
        else:
            obs = self._get_observation()
        
        info = {
            'masked_off': (original_action == 0 and action == 1),
            'masked_on': (original_action == 1 and action == 0)
        }
        
        return obs, reward, terminated, truncated, info

# ============================================================================
# 3. BASELINE THERMOSTAT CONTROLLER
# ============================================================================

class BaselineThermostat:
    """Baseline thermostat with deadband and lockout."""
    
    def __init__(self, setpoint=21.0, deadband=1.5, lockout_time=15):
        self.setpoint = setpoint
        self.deadband = deadband
        self.lockout_time = lockout_time
        self.runtime = 0
        self.offtime = 0
        self.last_action = 0
    
    def reset(self):
        self.runtime = 0
        self.offtime = 0
        self.last_action = 0
    
    def get_action(self, T_in_obs):
        """Get action based on thermostat logic."""
        # Deadband logic
        if T_in_obs > self.setpoint + self.deadband:
            desired_action = 0  # OFF
        elif T_in_obs < self.setpoint - self.deadband:
            desired_action = 1  # ON
        else:
            desired_action = self.last_action  # Keep previous
        
        # Apply lockout
        if desired_action == 0:  # Want OFF
            if self.runtime < self.lockout_time:
                action = 1  # Force ON
            else:
                action = 0
        
        if desired_action == 1:  # Want ON
            if self.offtime < self.lockout_time:
                action = 0  # Force OFF
            else:
                action = 1
        
        # Update counters
        if action == 1:
            self.runtime += 1
            self.offtime = 0
        else:
            self.runtime = 0
            self.offtime += 1
        
        self.last_action = action
        return action

def evaluate_baseline(test_df):
    """Evaluate baseline thermostat on test set."""
    print("Evaluating baseline thermostat...")
    
    # Create environment for test set - use full test range
    # Calculate days needed to cover test set
    test_days = len(test_df) / (24 * 60) + 1
    test_env = SafetyHVACEnv(test_df, domain_randomize=False, episode_length_days=int(test_days))
    thermostat = BaselineThermostat()
    
    obs, _ = test_env.reset()
    done = False
    step_count = 0
    max_steps = len(test_df) + 1000  # Safety limit
    
    while not done and step_count < max_steps:
        T_in_obs = obs[0]
        action = thermostat.get_action(T_in_obs)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        step_count += 1
    
    # Collect all episode data after episode completes
    results = test_env.episode_data.copy() if test_env.episode_data else []
    
    return pd.DataFrame(results), test_env

# ============================================================================
# 4. PPO TRAINING
# ============================================================================

class TrainingCallback(BaseCallback):
    """Callback for training progress."""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
    
    def _on_step(self) -> bool:
        return True

def train_ppo(train_df, total_timesteps=200000):
    """Train PPO agent."""
    print("Training PPO agent...")
    
    # Create environment
    env = SafetyHVACEnv(train_df, domain_randomize=True, episode_length_days=7)
    
    # Create PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1
    )
    
    # Train
    callback = TrainingCallback()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    
    return model, env

def evaluate_ppo(model, test_df):
    """Evaluate PPO agent on test set."""
    print("Evaluating PPO agent...")
    
    # Create environment for test set - use full test range
    test_days = len(test_df) / (24 * 60) + 1
    test_env = SafetyHVACEnv(test_df, domain_randomize=False, episode_length_days=int(test_days))
    obs, _ = test_env.reset()
    done = False
    step_count = 0
    max_steps = len(test_df) + 1000  # Safety limit
    
    while not done and step_count < max_steps:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        step_count += 1
    
    # Collect all episode data after episode completes
    results = test_env.episode_data.copy() if test_env.episode_data else []
    
    return pd.DataFrame(results), test_env

# ============================================================================
# 5. EVALUATION AND VISUALIZATION
# ============================================================================

def create_figures(baseline_df, ppo_df, baseline_env, ppo_env, model, test_df):
    """Create all 7 figures."""
    print("Creating figures...")
    
    # Figure 1: Micro Dynamics (4-hour zoom)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Find a 4-hour window in test data
    start_idx = len(baseline_df) // 2
    end_idx = start_idx + 4 * 60
    
    baseline_slice = baseline_df.iloc[start_idx:end_idx]
    ppo_slice = ppo_df.iloc[start_idx:end_idx]
    
    times = range(len(baseline_slice))
    
    # Temperature plot
    axes[0].plot(times, baseline_slice['T_in_true'], label='Baseline T_in', alpha=0.7)
    axes[0].plot(times, ppo_slice['T_in_true'], label='PI-DRL T_in', alpha=0.7)
    axes[0].axhline(y=21.0, color='r', linestyle='--', label='Setpoint')
    axes[0].axhspan(19.5, 24.0, alpha=0.2, color='green', label='Comfort band')
    axes[0].set_ylabel('Temperature [°C]')
    axes[0].set_title('Indoor Temperature Dynamics (4-hour window)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Actions plot
    axes[1].plot(times, baseline_slice['action'], label='Baseline', alpha=0.7, drawstyle='steps-post')
    axes[1].plot(times, ppo_slice['action'], label='PI-DRL', alpha=0.7, drawstyle='steps-post')
    axes[1].set_ylabel('Action (0=OFF, 1=ON)')
    axes[1].set_xlabel('Time [minutes]')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(-0.1, 1.1)
    
    plt.tight_layout()
    plt.savefig('output/Figure_1_Micro_Dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Safety Verification
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Extract ON-runtimes (consecutive ON periods)
    def get_on_runtimes(df):
        runtimes = []
        current_run = 0
        for action in df['action']:
            if action == 1:
                current_run += 1
            else:
                if current_run > 0:
                    runtimes.append(current_run)
                current_run = 0
        if current_run > 0:
            runtimes.append(current_run)
        return runtimes
    
    baseline_runtimes = get_on_runtimes(baseline_df)
    ppo_runtimes = get_on_runtimes(ppo_df)
    
    axes[0].hist(baseline_runtimes, bins=50, alpha=0.7, edgecolor='black')
    axes[0].axvline(x=15, color='r', linestyle='--', linewidth=2, label='15 min lockout')
    axes[0].set_xlabel('ON Runtime [minutes]')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Baseline Thermostat')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(ppo_runtimes, bins=50, alpha=0.7, edgecolor='black', color='orange')
    axes[1].axvline(x=15, color='r', linestyle='--', linewidth=2, label='15 min lockout')
    axes[1].set_xlabel('ON Runtime [minutes]')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('PI-DRL Controller')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/Figure_2_Safety_Verification.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Policy Heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sample policy for different (hour, T_out) combinations
    hours = np.arange(24)
    T_out_range = np.linspace(test_df['T_out'].min(), test_df['T_out'].max(), 20)
    
    prob_on = np.zeros((len(T_out_range), len(hours)))
    
    for i, T_out in enumerate(T_out_range):
        for j, hour in enumerate(hours):
            time_sin = np.sin(2 * np.pi * hour / 24)
            time_cos = np.cos(2 * np.pi * hour / 24)
            # Use average T_mass and Price
            avg_T_mass = ppo_df['T_mass'].mean()
            avg_price = test_df['Price'].mean()
            T_in_obs = 21.0  # Typical indoor temp
            
            obs = np.array([T_in_obs, T_out, avg_T_mass, avg_price, time_sin, time_cos], dtype=np.float32)
            
            # Sample multiple times to get probability
            actions = []
            for _ in range(100):
                action, _ = model.predict(obs, deterministic=False)
                actions.append(action)
            prob_on[i, j] = np.mean(actions)
    
    im = ax.imshow(prob_on, aspect='auto', origin='lower', cmap='RdYlBu_r', vmin=0, vmax=1)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Outdoor Temperature [°C]')
    ax.set_title('PI-DRL Policy: P(ON) vs (Hour, T_out)')
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels(range(0, 24, 2))
    ax.set_yticks(range(0, len(T_out_range), 4))
    ax.set_yticklabels([f'{T_out_range[i]:.1f}' for i in range(0, len(T_out_range), 4)])
    plt.colorbar(im, ax=ax, label='P(ON)')
    plt.tight_layout()
    plt.savefig('output/Figure_3_Policy_Heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 4: Multi-Objective Radar Chart
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Compute metrics
    baseline_cost = baseline_df['cost'].sum()
    ppo_cost = ppo_df['cost'].sum()
    baseline_discomfort = baseline_df['discomfort'].sum()
    ppo_discomfort = ppo_df['discomfort'].sum()
    
    baseline_power = baseline_df['power_kw'].values
    ppo_power = ppo_df['power_kw'].values
    baseline_peak_power = baseline_power[test_df.index.hour.isin(range(16, 21))].mean() if len(baseline_power) == len(test_df) else baseline_power.mean()
    ppo_peak_power = ppo_power[test_df.index.hour.isin(range(16, 21))].mean() if len(ppo_power) == len(test_df) else ppo_power.mean()
    
    baseline_cycles = len(get_on_runtimes(baseline_df))
    ppo_cycles = len(get_on_runtimes(ppo_df))
    
    baseline_energy = baseline_df['power_kw'].sum() / 60.0  # kWh
    ppo_energy = ppo_df['power_kw'].sum() / 60.0  # kWh
    
    # Normalize (higher is better)
    metrics = ['Cost', 'Discomfort', 'Peak Load', 'Cycles', 'Energy']
    baseline_values = [
        1.0 / (1.0 + baseline_cost / 1000),
        1.0 / (1.0 + baseline_discomfort / 1000),
        1.0 / (1.0 + baseline_peak_power),
        1.0 / (1.0 + baseline_cycles / 100),
        1.0 / (1.0 + baseline_energy / 100)
    ]
    ppo_values = [
        1.0 / (1.0 + ppo_cost / 1000),
        1.0 / (1.0 + ppo_discomfort / 1000),
        1.0 / (1.0 + ppo_peak_power),
        1.0 / (1.0 + ppo_cycles / 100),
        1.0 / (1.0 + ppo_energy / 100)
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    baseline_values += baseline_values[:1]
    ppo_values += ppo_values[:1]
    
    ax.plot(angles, baseline_values, 'o-', linewidth=2, label='Baseline', color='blue')
    ax.fill(angles, baseline_values, alpha=0.25, color='blue')
    ax.plot(angles, ppo_values, 'o-', linewidth=2, label='PI-DRL', color='orange')
    ax.fill(angles, ppo_values, alpha=0.25, color='orange')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_title('Multi-Objective Comparison (Normalized)', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('output/Figure_4_Multi_Objective_Radar.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 5: Robustness
    fig, ax = plt.subplots(figsize=(10, 6))
    
    R_multipliers = [0.8, 0.9, 1.0, 1.1, 1.2]
    baseline_costs = []
    ppo_costs = []
    
    for mult in R_multipliers:
        # Modify R parameters
        nominal = baseline_env.nominal_params.copy()
        for key in ['R_i', 'R_w', 'R_o']:
            nominal[key] *= mult
        
        # Evaluate baseline
        test_env_b = SafetyHVACEnv(test_df, nominal_params=nominal, domain_randomize=False)
        thermostat_b = BaselineThermostat()
        obs, _ = test_env_b.reset()
        done = False
        while not done:
            T_in_obs = obs[0]
            action = thermostat_b.get_action(T_in_obs)
            obs, _, terminated, truncated, _ = test_env_b.step(action)
            done = terminated or truncated
        baseline_costs.append(sum([d['cost'] for d in test_env_b.episode_data]))
        
        # Evaluate PPO
        test_env_p = SafetyHVACEnv(test_df, nominal_params=nominal, domain_randomize=False)
        obs, _ = test_env_p.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = test_env_p.step(action)
            done = terminated or truncated
        ppo_costs.append(sum([d['cost'] for d in test_env_p.episode_data]))
    
    ax.plot(R_multipliers, baseline_costs, 'o-', label='Baseline', linewidth=2, markersize=8)
    ax.plot(R_multipliers, ppo_costs, 's-', label='PI-DRL', linewidth=2, markersize=8)
    ax.set_xlabel('R-multiplier')
    ax.set_ylabel('Total Cost [$]')
    ax.set_title('Robustness: Total Cost vs R-multiplier')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Figure_5_Robustness.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 6: Comfort Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    
    data_to_plot = [baseline_df['T_in_true'].values, ppo_df['T_in_true'].values]
    parts = ax.violinplot(data_to_plot, positions=[1, 2], widths=0.6, showmeans=True, showmedians=True)
    
    for pc in parts['bodies']:
        pc.set_facecolor('lightblue')
        pc.set_alpha(0.7)
    
    ax.axhspan(19.5, 24.0, alpha=0.2, color='green', label='Comfort band')
    ax.axhline(y=21.0, color='r', linestyle='--', label='Setpoint')
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Baseline', 'PI-DRL'])
    ax.set_ylabel('Indoor Temperature [°C]')
    ax.set_title('Comfort Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Figure_6_Comfort_Distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 7: Price Response
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Group by hour - extract hour from test_df timestamps
    # Create hour mapping based on test_df index
    test_hours = []
    for i in range(min(len(baseline_df), len(test_df))):
        test_hours.append(test_df.index[i].hour if i < len(test_df) else 0)
    
    # Extend if needed
    while len(test_hours) < len(baseline_df):
        test_hours.append(test_hours[-1] if test_hours else 12)
    
    baseline_df_with_hour = baseline_df.copy()
    ppo_df_with_hour = ppo_df.copy()
    
    baseline_df_with_hour['hour'] = test_hours[:len(baseline_df_with_hour)]
    ppo_df_with_hour['hour'] = test_hours[:len(ppo_df_with_hour)]
    
    baseline_hourly_power = baseline_df_with_hour.groupby('hour')['power_kw'].mean()
    ppo_hourly_power = ppo_df_with_hour.groupby('hour')['power_kw'].mean()
    
    # Ensure all hours 0-23 are present
    all_hours = range(24)
    baseline_hourly_power = baseline_hourly_power.reindex(all_hours, fill_value=0)
    ppo_hourly_power = ppo_hourly_power.reindex(all_hours, fill_value=0)
    
    ax.plot(baseline_hourly_power.index, baseline_hourly_power.values, 'o-', label='Baseline', linewidth=2, markersize=6)
    ax.plot(ppo_hourly_power.index, ppo_hourly_power.values, 's-', label='PI-DRL', linewidth=2, markersize=6)
    ax.axvspan(16, 21, alpha=0.2, color='red', label='Peak hours')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Average Power [kW]')
    ax.set_title('Price Response: Average Power vs Hour of Day')
    ax.set_xticks(range(24))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Figure_7_Price_Response.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All figures created successfully!")

def create_tables(baseline_df, ppo_df, baseline_env, ppo_env, model, test_df):
    """Create all 4 tables."""
    print("Creating tables...")
    
    # Table 1: System Parameters
    params_data = {
        'Parameter': [
            'R_i [K/kW]', 'R_w [K/kW]', 'R_o [K/kW]', 'C_in [kWh/K]', 'C_m [kWh/K]',
            'Lockout time [min]', 'Setpoint [°C]', 'Deadband [°C]',
            'PPO learning_rate', 'PPO n_steps', 'PPO batch_size', 'PPO n_epochs',
            'lambda_cost', 'lambda_discomfort', 'lambda_penalty'
        ],
        'Value': [
            baseline_env.nominal_params['R_i'],
            baseline_env.nominal_params['R_w'],
            baseline_env.nominal_params['R_o'],
            baseline_env.nominal_params['C_in'],
            baseline_env.nominal_params['C_m'],
            15, 21.0, 1.5,
            3e-4, 2048, 64, 10,
            1.0, 50.0, 10.0
        ]
    }
    pd.DataFrame(params_data).to_csv('output/Table_1_System_Parameters.csv', index=False)
    
    # Table 2: Performance Summary
    baseline_cost = baseline_df['cost'].sum()
    ppo_cost = ppo_df['cost'].sum()
    baseline_discomfort = baseline_df['discomfort'].sum()
    ppo_discomfort = ppo_df['discomfort'].sum()
    
    def get_cycles(df):
        cycles = 0
        prev_action = None
        for action in df['action']:
            if prev_action == 0 and action == 1:
                cycles += 1
            prev_action = action
        return cycles
    
    baseline_cycles = get_cycles(baseline_df)
    ppo_cycles = get_cycles(ppo_df)
    
    baseline_energy = baseline_df['power_kw'].sum() / 60.0
    ppo_energy = ppo_df['power_kw'].sum() / 60.0
    
    perf_data = {
        'Controller': ['Baseline', 'PI-DRL'],
        'Total Cost [$]': [baseline_cost, ppo_cost],
        'Total Discomfort': [baseline_discomfort, ppo_discomfort],
        'Total Cycles': [baseline_cycles, ppo_cycles],
        'Total Energy [kWh]': [baseline_energy, ppo_energy]
    }
    pd.DataFrame(perf_data).to_csv('output/Table_2_Performance_Summary.csv', index=False)
    
    # Table 3: Grid Impact
    baseline_power = baseline_df['power_kw'].values
    ppo_power = ppo_df['power_kw'].values
    
    # Get peak hours indices - extract from test_df
    hours_test = []
    for i in range(min(len(baseline_df), len(test_df))):
        hours_test.append(test_df.index[i].hour if i < len(test_df) else 12)
    while len(hours_test) < len(baseline_df):
        hours_test.append(hours_test[-1] if hours_test else 12)
    hours_test = np.array(hours_test[:len(baseline_df)])
    
    peak_mask = np.isin(hours_test, range(16, 21))
    
    baseline_peak_avg = baseline_power[peak_mask].mean() if np.any(peak_mask) else baseline_power.mean()
    baseline_offpeak_avg = baseline_power[~peak_mask].mean() if np.any(~peak_mask) else baseline_power.mean()
    
    ppo_peak_avg = ppo_power[peak_mask].mean() if np.any(peak_mask) else ppo_power.mean()
    ppo_offpeak_avg = ppo_power[~peak_mask].mean() if np.any(~peak_mask) else ppo_power.mean()
    
    peak_reduction = ((baseline_peak_avg - ppo_peak_avg) / baseline_peak_avg * 100) if baseline_peak_avg > 0 else 0
    
    grid_data = {
        'Controller': ['Baseline', 'PI-DRL'],
        'Avg Power Peak (16-21) [kW]': [baseline_peak_avg, ppo_peak_avg],
        'Avg Power Off-Peak [kW]': [baseline_offpeak_avg, ppo_offpeak_avg],
        '% Reduction Peak Power': [0, peak_reduction]
    }
    pd.DataFrame(grid_data).to_csv('output/Table_3_Grid_Impact.csv', index=False)
    
    # Table 4: Safety Shield Activity
    baseline_masked_off = baseline_env.masked_off_count
    baseline_masked_on = baseline_env.masked_on_count
    baseline_total = baseline_env.total_steps
    
    ppo_masked_off = ppo_env.masked_off_count
    ppo_masked_on = ppo_env.masked_on_count
    ppo_total = ppo_env.total_steps
    
    # Also check from dataframes
    baseline_masked_from_df = (baseline_df['masked'] == True).sum()
    ppo_masked_from_df = (ppo_df['masked'] == True).sum()
    
    shield_data = {
        'Phase': ['Training', 'Testing'],
        'Controller': ['PPO', 'PPO'],
        'Total Timesteps': [200000, ppo_total],  # Approximate training steps
        'Masked OFF Actions': [0, ppo_masked_off],  # Training doesn't track this separately
        'Masked ON Actions': [0, ppo_masked_on],
        '% Timesteps Masked': [0, (ppo_masked_off + ppo_masked_on) / ppo_total * 100 if ppo_total > 0 else 0]
    }
    pd.DataFrame(shield_data).to_csv('output/Table_4_Safety_Shield_Activity.csv', index=False)
    
    print("All tables created successfully!")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Robust, Safety-Critical 2R2C PI-DRL Controller for Residential HVAC")
    print("=" * 80)
    
    # Step 1: Download and preprocess data
    elec_whe, elec_hpe, climate = download_and_extract_data()
    train_df, test_df, full_df = preprocess_data(elec_whe, elec_hpe, climate)
    
    # Step 2: Train PPO agent
    model, train_env = train_ppo(train_df, total_timesteps=200000)
    
    # Step 3: Evaluate baseline
    baseline_df, baseline_env = evaluate_baseline(test_df)
    
    # Step 4: Evaluate PPO
    ppo_df, ppo_env = evaluate_ppo(model, test_df)
    
    # Step 5: Create figures
    create_figures(baseline_df, ppo_df, baseline_env, ppo_env, model, test_df)
    
    # Step 6: Create tables
    create_tables(baseline_df, ppo_df, baseline_env, ppo_env, model, test_df)
    
    print("\n" + "=" * 80)
    print("Pipeline completed successfully!")
    print(f"All outputs saved to output/ directory")
    print("=" * 80)
    
    # Cleanup temp data
    import shutil
    if os.path.exists("temp_data"):
        shutil.rmtree("temp_data")
