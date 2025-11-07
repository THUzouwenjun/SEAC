from typing import List

from gops.trainer.sampler.base import BaseSampler, Experience


class OffSampler(BaseSampler):
    def __init__(
        self, 
        sample_batch_size,
        index=0, 
        noise_params=None,
        **kwargs
    ):
        super().__init__(
            sample_batch_size,
            index, 
            noise_params,
            **kwargs
        )
    
    def _sample(self, uniform=False) -> List[Experience]:
        batch_data = []
        for _ in range(self.horizon):
            experiences = self._step(uniform)
            batch_data.extend(experiences)
        return batch_data