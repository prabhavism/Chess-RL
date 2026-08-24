from stable_baselines3 import PPO
from env import ChessEnv

model = PPO.load("chess_ppo")

env = ChessEnv()

obs, _ = env.reset()

done = False

while not done:

    action, _ = model.predict(obs)

    obs, reward, terminated, truncated, _ = env.step(action)

    done = terminated or truncated

print(env.board)
print("Reward:", reward)