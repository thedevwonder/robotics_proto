import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

# 1. Create the environment
train_env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    reward_shaping=True, # Recommended for faster SAC convergence
    control_freq=20,
)

def make_eval_env():
    """Separate env with on-screen MuJoCo viewer; training env keeps has_renderer=False."""
    e = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=True,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
    )
    w = GymWrapper(e)
    w.render_mode = "human"
    return w

# 2. Wrap the environment to be Gym-compatible
train_env = GymWrapper(train_env)
train_env = DummyVecEnv([lambda: train_env]) # Vectorize for stable-baselines3

# 3. Define the SAC agent
model = SAC(
    "MlpPolicy",
    train_env,
    verbose=1,
    learning_rate=1e-3,
    buffer_size=100000,
    batch_size=512, # Best results often with larger batch sizes
    tau=0.005,
    gamma=0.99,
)

# 4. Train the agent
model.learn(total_timesteps=100000)

# 5. Evaluate and Visualize
eval_env = DummyVecEnv([make_eval_env])
obs = eval_env.reset()
for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, info = eval_env.step(action)
    eval_env.render()
    if done:
        obs = eval_env.reset()
