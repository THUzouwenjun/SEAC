import gym
import gops.env.env_gym.d4rl

def env_creator(**kwargs):
    try:
        return gym.make("maze2d-multi-v4")
    except:
        raise ModuleNotFoundError(
            "Warning:  mujoco, mujoco-py and MSVC are not installed properly"
        )

if __name__ == "__main__":
    env = env_creator()
    env.reset()
    from PIL import Image
    for i in range(100):
        a = [1, 0]
        s, r, done, _ = env.step(a)
        print(s)
        # rgb_array
        rgb_array = env.render(mode="rgb_array")
        img = Image.fromarray(rgb_array)
        img.save(f"tmp_files/img_{i}.png")
