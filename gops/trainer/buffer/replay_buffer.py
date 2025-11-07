import numpy as np
import sys
import torch
from gops.utils.common_utils import set_seed

__all__ = ["ReplayBuffer"]


def combined_shape(length: int, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


class ReplayBuffer:
    """
    Implementation of replay buffer with uniform sampling probability.
    """

    def __init__(self, index=0, **kwargs):
        set_seed(kwargs["trainer"], kwargs["seed"], index + 100)
        self.obsv_dim = kwargs["obsv_dim"]
        self.act_dim = kwargs["action_dim"]
        self.max_size = kwargs["buffer_max_size"]
        self.device = kwargs["device"]
        self.buf = {
            "obs": np.zeros(
                combined_shape(self.max_size, self.obsv_dim), dtype=np.float32
            ),
            "obs2": np.zeros(
                combined_shape(self.max_size, self.obsv_dim), dtype=np.float32
            ),
            "act": np.zeros(
                combined_shape(self.max_size, self.act_dim), dtype=np.float32
            ),
            "rew": np.zeros(self.max_size, dtype=np.float32),
            "done": np.zeros(self.max_size, dtype=np.float32),
            "logp": np.zeros(self.max_size, dtype=np.float32),
            "priority": torch.zeros(self.max_size, dtype=torch.float32, device=self.device),
        }
        self.additional_info = kwargs["additional_info"]
        for k, v in self.additional_info.items():
            if isinstance(v, dict):
                self.buf[k] = np.zeros(
                    combined_shape(self.max_size, v["shape"]), dtype=v["dtype"]
                )
                self.buf["next_" + k] = np.zeros(
                    combined_shape(self.max_size, v["shape"]), dtype=v["dtype"]
                )
            else:
                self.buf[k] = v.get_zero_state(self.max_size)
                self.buf["next_" + k] = v.get_zero_state(self.max_size)
        self.ptr, self.size, = (
            0,
            0,
        )
        self.max_priority = 1.0
        self.done_rate = 0.0 # the recent done rate
        self.done_rate_lr = 0.01 # the learning rate of done rate

    def __len__(self):
        return self.size

    def __get_RAM__(self):
        return int(sys.getsizeof(self.buf)) * self.size / (self.max_size * 1000000)

    def store(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        done: bool,
        info: dict,
        next_obs: np.ndarray,
        next_info: dict,
        logp: np.ndarray,
    ) -> None:
        self.buf["obs"][self.ptr] = obs
        self.buf["obs2"][self.ptr] = next_obs
        self.buf["act"][self.ptr] = act
        self.buf["rew"][self.ptr] = rew
        self.buf["done"][self.ptr] = done
        self.buf["logp"][self.ptr] = logp
        self.buf["priority"][self.ptr] = self.max_priority
        for k in self.additional_info.keys():
            self.buf[k][self.ptr] = info[k]
            self.buf["next_" + k][self.ptr] = next_info[k]
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def add_batch(self, samples: list) -> None:
        list(map(lambda sample: self.store(*sample), samples))
        # update done rate
        batch_done_rate = np.sum([sample[3] for sample in samples]) / len(samples)
        self.done_rate = self.done_rate * (1 - self.done_rate_lr) + batch_done_rate * self.done_rate_lr
        avg_reward = np.mean([sample[2] for sample in samples])
        return self.done_rate, avg_reward

    def sample_batch(self, batch_size: int) -> dict:
        self.idxes = np.random.randint(0, self.size, size=batch_size)
        batch = {}
        for k, v in self.buf.items():
            if isinstance(v, np.ndarray):
                batch[k] = torch.as_tensor(v[self.idxes], dtype=torch.float32, device=self.device)
            elif isinstance(v, torch.Tensor):
                batch[k] = v[self.idxes]
            else:
                batch[k] = v.array2tensor(v[self.idxes], device=self.device)
        return batch
