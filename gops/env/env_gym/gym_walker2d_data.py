import gym
from typing import Tuple
from gym.core import ObsType, ActType
    
def env_creator(**kwargs):
    try:
        env = gym.make("Walker2d-v3")
        return env
    except:
        raise ModuleNotFoundError(
            "Warning:  mujoco, mujoco-py and MSVC are not installed properly"
        )


if __name__ == "__main__":
    env = env_creator()
    env.reset()
    from PIL import Image
    for i in range(100):
        a = env.action_space.sample()
        env.step(a)
        # rgb_array
        rgb_array = env.render(mode="rgb_array")
        img = Image.fromarray(rgb_array)
        img.save(f"tmp_files/img_{i}.png")
