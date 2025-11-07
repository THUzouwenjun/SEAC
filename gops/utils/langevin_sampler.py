import torch
import inspect
import numpy as np
import torch.nn as nn

class LangevinSampler(nn.Module):
    def __init__(self, energy_fn=None, score_fn=None, neg_eng=False, device='cpu'):
        super(LangevinSampler, self).__init__()
        self.energy_fn = None
        self.device = device
        self.temperature = 1.0
        if energy_fn is not None:
            self.set_energy_function(energy_fn, neg_eng)
        if score_fn is not None:
            self.set_score_function(score_fn)
        self.act_lim_high = None
        self.act_lim_low = None
    
    def set_temperature(self, temperature):
        assert temperature > 0, "Temperature must be greater than 0"
        self.temperature = temperature

    def set_action_limit(self, act_lim_high, act_lim_low):
        if isinstance(act_lim_high, np.ndarray):
            self.act_lim_high = torch.from_numpy(act_lim_high).to(dtype=torch.float32, device=self.device)
        else:
            self.act_lim_high = act_lim_high.clone().detach().to(dtype=torch.float32, device=self.device)

        if isinstance(act_lim_low, np.ndarray):
            self.act_lim_low = torch.from_numpy(act_lim_low).to(dtype=torch.float32, device=self.device)
        else:
            self.act_lim_low = act_lim_low.clone().detach().to(dtype=torch.float32, device=self.device)

    def set_score_function(self, score_fn):
        if not callable(score_fn):
            raise ValueError("score_fn must be callable")
        
        sig = inspect.signature(score_fn)
        num_parameters = len(sig.parameters)
        if num_parameters != 2:
            raise ValueError(f"score_fn must take two argument, but it takes {num_parameters}")
        
        self.score_fn = score_fn

    def set_energy_function(self, energy_fn: torch.nn.Module, neg_eng=False, eng_scale=1.0):
        if not callable(energy_fn):
            raise ValueError("energy_fn must be callable")
        
        sig = inspect.signature(energy_fn)
        num_parameters = len(sig.parameters)
        if num_parameters != 2:
            Warning(f"energy_fn must take two argument, but it takes {num_parameters}")
        
        self.energy_fn = energy_fn

        def wrapped_energy_fn(state, action):
            if neg_eng:
                return -eng_scale * energy_fn(state, action)
            else:
                return eng_scale * energy_fn(state, action)
    
        self.energy_fn = wrapped_energy_fn

        def energy_sum_fn(state, action):
            return self.energy_fn(state, action).sum()

        self.batched_grad_fn = torch.vmap(
            torch.func.grad(energy_sum_fn), randomness='different'
        )

    def set_device(self, device):
        self.device = device

    def uniform_initial_action(self, batch_size):
        return torch.rand(batch_size, self.act_lim_high.shape[0], device=self.device) * (self.act_lim_high - self.act_lim_low) + self.act_lim_low
    
    def cal_grad(self, state, action, use_score_fn=False, scale=1.0):
        if not use_score_fn:
            action.requires_grad = True
            energy = self.energy_fn(state, action)
            energy = energy.sum()
            energy.backward()
            grad = action.grad
        else:
            with torch.no_grad():
                grad = -self.score_fn(state, action)
        
        return scale * grad

    def forward(
            self,
            state:torch.Tensor,
            T =20,
            T_sr=5,
            use_score_fn=False,
            alpha: torch.Tensor=None,
            grad_scale: torch.Tensor=1.0,
            grad_upper_bound=None,
            need_info=False,
            N_vbr=1
            ):

        batch_size = state.shape[0]
        state = state.repeat(N_vbr, 1)  # [batch_size * N_vbr, state_dim]
        action = self.uniform_initial_action(batch_size*N_vbr)  # [batch_size * N_vbr, action_dim]
        action_dim = action.shape[1]

        if need_info:
            action_chain = torch.zeros(T+1, batch_size, action_dim, device=self.device)
            action_chain[0] = action[0:batch_size].detach()
        else:
            action_chain = None

        step_sizes = torch.linspace(np.log(1.0), np.log(0.1), T, device=self.device)
        step_sizes = torch.exp(step_sizes)

        for ite in range(T):
            # Compute the gradient of the energy function
            grad = self.cal_grad(state, action, use_score_fn=use_score_fn) * grad_scale  # [batch_size * N_vbr, action_dim]
            if grad_upper_bound is not None:
                grad = torch.clamp(grad, -grad_upper_bound, grad_upper_bound)
            
            kappa = 1 / (torch.abs(grad) + 0.1) if (ite < T_sr) else 1

            with torch.no_grad():
                # Proposed new action
                z = torch.randn((N_vbr*batch_size, action_dim), device=self.device)
                proposed_action = action - step_sizes[ite] * grad * kappa + z * torch.sqrt(step_sizes[ite] * 2 * alpha)

                # Check if the proposed action is within the limits
                within_limits = torch.logical_and(proposed_action <= self.act_lim_high, proposed_action >= self.act_lim_low)

                # Update action only if within limits
                action = torch.where(within_limits, proposed_action, action)

                # Store the action
                if need_info:
                    action_chain[ite+1] = action[0:batch_size].detach()
        
        with torch.no_grad():
            infos = {
                'action_chain': action_chain,
                }
            
            if N_vbr>1:
                energy = self.energy_fn(state, action)
                energy = energy.view(N_vbr, batch_size)
                final_actions_relative_probs = torch.softmax(-energy/alpha, dim=0)
                resampled_idx = torch.multinomial(final_actions_relative_probs.T, num_samples=1).squeeze()
                action_resampled = action[resampled_idx * batch_size + torch.arange(batch_size, device=self.device)]
                
                infos['state_repeatd'] = state   # [batch_size * N_vbr,  state_dim]
                infos['final_actions'] = action  # [batch_size * N_vbr, action_dim]
                infos['final_actions_relative_probs'] = final_actions_relative_probs  # [N_vbr, batch_size]
                
            else:
                action_resampled = action

        return action_resampled.detach(), infos
    


