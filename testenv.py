from env import ChessEnv

env = ChessEnv()

obs, _ = env.reset()

print(obs.shape)

print(env.observation_space)

print(env.action_space)