from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from env import ChessEnv

def mask_fn(env):
    return env.get_action_mask()
env = ChessEnv()
env = ActionMasker(env, mask_fn)

model = MaskablePPO(
    "MlpPolicy",
    env,
    verbose=1
)

checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./models/",
    name_prefix="chess_ppo"
)

model.learn(
    total_timesteps=5000000,
    callback=checkpoint_callback
)

model = MaskablePPO(
    "MlpPolicy",
    env,
    verbose=1
)
model.save("chess_masked_reward_v4")