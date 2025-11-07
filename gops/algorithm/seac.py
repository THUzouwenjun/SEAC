__all__=["ApproxContainer","SEAC"]

import time
from copy import deepcopy
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.optim import Adam

from gops.algorithm.base import AlgorithmBase, ApprBase
from gops.create_pkg.create_apprfunc import create_apprfunc
from gops.utils.tensorboard_setup import tb_tags
from gops.utils.gops_typing import DataDict
from gops.utils.common_utils import get_apprfunc_dict
from gops.utils.langevin_sampler import LangevinSampler
from gops.utils.entropy_estimator import EntropyEstimator
# Uncomment the following line for potential speed-up on Ampere GPUs and later.
# torch.set_float32_matmul_precision('high')

class ApproxContainer(ApprBase):
    """Approximate function container for SEAC.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.device = kwargs["device"]
        # create q networks
        self.q_args = get_apprfunc_dict("value", kwargs["value_func_type"], **kwargs)
        self.q1: nn.Module = create_apprfunc(**self.q_args).to(self.device)
        self.q2: nn.Module = create_apprfunc(**self.q_args).to(self.device)
        self.q1_target = deepcopy(self.q1)
        self.q2_target = deepcopy(self.q2)

        # create score network
        self.score_args = deepcopy(self.q_args)
        self.score_args["name"] = "ScoreFunc"
        self.score: nn.Module = create_apprfunc(**self.score_args).to(self.device)
        self.score_upperbound = kwargs.get("score_upperbound", 2.0)
        self.T = kwargs.get("T", 10)
        self.T_sr = kwargs.get("T_sr", 5)

        # set target network gradients
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

        # create entropy coefficient
        self.log_alpha = nn.Parameter(torch.tensor(1, dtype=torch.float32, device=self.device))
        self.score_norm = nn.Parameter(torch.tensor(1, dtype=torch.float32, device=self.device))

        # create optimizers
        self.final_lr_decay = kwargs["final_lr_decay"]
        self.max_iteration = kwargs["max_iteration"]
        self.N_vbr = kwargs.get("N_vbr", 1)
        self.action_num_for_eval = kwargs.get("action_num_for_eval", 32)

        self.q1_optimizer = Adam(self.q1.parameters(), lr=kwargs["value_learning_rate"])
        self.q2_optimizer = Adam(self.q2.parameters(), lr=kwargs["value_learning_rate"])
        self.score_optimizer = Adam(self.score.parameters(), lr=kwargs["score_learning_rate"])
        self.alpha_optimizer = Adam([self.log_alpha], lr=kwargs["alpha_learning_rate"] * kwargs["delay_update"])
        
        # ExponentialLR decay
        gamma = self.final_lr_decay ** (1 / self.max_iteration)
        self.q1_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.q1_optimizer, gamma=gamma)
        self.q2_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.q2_optimizer, gamma=gamma)
        self.score_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.score_optimizer, gamma=gamma)

        # create langevin sampler
        self.langevin_sampler = LangevinSampler(energy_fn=self.compute_q_values, neg_eng=True, device=self.device)
        self.langevin_sampler.set_score_function(self.score)
        self.langevin_sampler.set_action_limit(
            self.q_args["act_high_lim"], self.q_args["act_low_lim"]
        )
        # For PyTorch 2.0+, you can uncomment the following line to compile the sampler for a significant speed-up.
        # self.langevin_sampler = torch.compile(self.langevin_sampler)
        self.act_high_lim = torch.tensor(self.q_args["act_high_lim"], dtype=torch.float32, device=self.device)
        self.act_low_lim = torch.tensor(self.q_args["act_low_lim"], dtype=torch.float32, device=self.device)
        self.action_dim = self.q_args["act_dim"]

    def _q_evaluate(self, obs, act, qnet):
        StochaQ = qnet(obs, act)
        mean, std = StochaQ[..., 0], StochaQ[..., -1]
        return mean, std
    
    def compute_action(self, state, deterministic=False, return_info=False, train=False):
        state = state.to(self.device)
        alpha = self.log_alpha.exp().detach()
        grad_scale = 1/(self.score_norm.data + 0.1)
        if deterministic:
            assert state.shape[0] == 1, "Deterministic action only supports batch size of 1"
            states = state.repeat(self.action_num_for_eval, 1)
            actions, sample_infos = self.langevin_sampler.forward(
                state=states, 
                T=self.T, 
                T_sr=self.T_sr,
                use_score_fn=True, 
                alpha=alpha/5, 
                grad_scale=grad_scale
            )
            if self.action_num_for_eval == 1:
                return actions
            q = self.compute_q_values(states, actions)
            action = actions[q.argmax()].unsqueeze(0)
            return action
        else:  
            actions, sample_infos = self.langevin_sampler.forward(
                state=state, 
                T=self.T,
                T_sr=self.T_sr,
                use_score_fn=True, 
                need_info=train, 
                N_vbr=self.N_vbr, 
                alpha=alpha, 
                grad_scale=grad_scale
            )
            log_prob = torch.zeros(actions.shape[0], 1)  # Not implemented in SEAC

            if return_info:
                return actions, log_prob, sample_infos
            else:
                return actions, log_prob

    def compute_q_values(self, state, action, std=False):
        state = state.to(self.device)
        action = action.to(self.device)
        q1, std1 = self._q_evaluate(state, action, self.q1)
        q2, std2 = self._q_evaluate(state, action, self.q2)
        if std:
            return torch.min(q1, q2), (std1 + std2) / 2
        return torch.min(q1, q2)

class SEAC(AlgorithmBase):

    def __init__(self, index=0, **kwargs):
        super().__init__(index, **kwargs)
        self.networks = ApproxContainer(**kwargs)
        self.gamma = kwargs["gamma"]
        self.tau = kwargs["tau"]
        self.target_entropy = torch.tensor(-kwargs["action_dim"] * 0.9, dtype=torch.float32, device=self.networks.device)
        self.auto_alpha = kwargs["auto_alpha"]
        self.alpha = kwargs.get("alpha", 0.2)
        self.delay_update = kwargs["delay_update"]
        self.iteration = 0
        self.mean_std1 = torch.tensor(1.0, dtype=torch.float32, device=self.networks.device)
        self.mean_std2 = torch.tensor(1.0, dtype=torch.float32, device=self.networks.device)
        self.tau_b = kwargs.get("tau_b", self.tau)
        self.loss_score_mini_batch_size = 16
        self.loss_score = 0
        self.score_upperbound = kwargs.get("score_upperbound", 2.0)
        self.N_vbr = kwargs.get("N_vbr", 1)
        self.entropy_estimator = EntropyEstimator(n_components=5, covariance_type="diag")
        self.entropy_estimated = kwargs["action_dim"]
        # Delay for entropy estimation. A prime number is chosen as the default 
        # to avoid aliasing effects with other periodic operations (e.g., logging, sampling),
        # which helps in smoothing the computational load over iterations.
        self.entropy_estimation_delay = 101
        self.entropy_estimation_batch_size = 200  # M in paper
        self.alg_time_avg = 0
        
    @property
    def adjustable_parameters(self):
        return (
            "gamma",
            "tau",
            "auto_alpha",
            "alpha",
            "delay_update",
        )

    def local_update(self, data: DataDict, iteration: int) -> dict:
        start_time = time.time()
        self.iteration = iteration
        tb_info = self.__compute_gradient(data, iteration)
        self.__update(iteration)
        
        # update alg_time
        alg_time = (time.time() - start_time) * 1000 if iteration > 0 else 0  # the first iteration is not counted
        self.alg_time_avg = 0.999 * self.alg_time_avg + 0.001 * alg_time
        tb_info[tb_tags["alg_time"]] = self.alg_time_avg
        return tb_info

    def __get_alpha(self, requires_grad: bool = False):
        if self.auto_alpha:
            alpha = self.networks.log_alpha.exp()
            if requires_grad:
                return alpha
            else:
                return alpha.detach()
        else:
            return self.alpha
    
    def __estimate_entropy(self, data: DataDict):
        obs = data["obs"]
        obs_single = obs[0].unsqueeze(0)  # [1, obs_dim]
        obs_repeated = obs_single.repeat(self.entropy_estimation_batch_size, 1)  # [e_batch_size, obs_dim]
        actions, _, _ = self.networks.compute_action(obs_repeated, deterministic=False, return_info=True)
        entropy_estimated = self.entropy_estimator.estimate(actions)
        self.entropy_estimated = 0.95 * self.entropy_estimated + 0.05 * entropy_estimated

    def __compute_gradient(self, data: DataDict, iteration: int = 0):
        obs, obs2 = data["obs"], data["obs2"]
        new_act2, _, sample_infos = self.networks.compute_action(obs2, deterministic=False, return_info=True, train=True)
            
        # estimate entropy
        if iteration % self.entropy_estimation_delay == 0:
            self.__estimate_entropy(data)

        data.update({
            "new_act2": new_act2, 
            "sample_infos": sample_infos,
            })

        # compute q loss
        self.networks.q1_optimizer.zero_grad()
        self.networks.q2_optimizer.zero_grad()
        loss_q, q1, q2, std1, std2, min_std1, min_std2 = self.__compute_loss_q(data)
        loss_q.backward()

        if iteration % self.delay_update == 0:

            for p in self.networks.q1.parameters():
                p.requires_grad = False
            for p in self.networks.q2.parameters():
                p.requires_grad = False

            # compute score loss
            self.networks.score_optimizer.zero_grad()
            loss_score = self.__compute_loss_score(data)
            self.loss_score = loss_score.item()
            loss_score.backward()

            for p in self.networks.q1.parameters():
                p.requires_grad = True
            for p in self.networks.q2.parameters():
                p.requires_grad = True

            self.networks.alpha_optimizer.zero_grad()
            if self.auto_alpha and self.__get_alpha():
                loss_alpha = self.__compute_loss_alpha()
                loss_alpha.backward()

        tb_info = {
            "SEAC/critic_avg_q1-RL iter": q1.item(),
            "SEAC/critic_avg_std1-RL iter": std1.item(),
            "SEAC/norm_score-RL iter": self.networks.score_norm.item(),
            tb_tags["loss_actor"]: self.loss_score,
            tb_tags["loss_critic"]: loss_q.item(),
            "SEAC/entropy-est iter": self.entropy_estimated,
            "SEAC/alpha-RL iter": self.__get_alpha(),
        }
        
        if self.N_vbr > 1:
            final_actions_relative_probs = sample_infos["final_actions_relative_probs"]  # [N_vbr, batch_size]
            max_prob = final_actions_relative_probs.max(dim=0)[0]  # [batch_size]
            avg_max_prob = max_prob.mean()
            tb_info["SEAC/max_resample_prob"] = avg_max_prob.item()

        return tb_info

    def __q_evaluate(self, obs, act, qnet):
        StochaQ = qnet(obs, act)
        mean, std = StochaQ[..., 0], StochaQ[..., -1]
        normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
        z = normal.sample()
        z = torch.clamp(z, -3, 3)
        q_value = mean + torch.mul(z, std)
        return mean, std, q_value

    # For PyTorch 2.0+, you can uncomment the following line to compile the sampler for a significant speed-up.
    # @torch.compile
    def __compute_loss_q(self, data: DataDict):
        obs, act, rew, obs2, done = (
            data["obs"],
            data["act"],
            data["rew"],
            data["obs2"],
            data["done"],
        )
        act2 = data["new_act2"]

        q1, q1_std, _ = self.__q_evaluate(obs, act, self.networks.q1)
        q2, q2_std, _ = self.__q_evaluate(obs, act, self.networks.q2)

        with torch.no_grad():
            self.mean_std1 = (1 - self.tau_b) * self.mean_std1 + self.tau_b * torch.mean(q1_std.detach())
            self.mean_std2 = (1 - self.tau_b) * self.mean_std2 + self.tau_b * torch.mean(q2_std.detach())

            q1_next, std1_next, q1_next_sample = self.__q_evaluate(
                obs2, act2, self.networks.q1_target
            )
            q2_next, std2_next, q2_next_sample = self.__q_evaluate(
                obs2, act2, self.networks.q2_target
            )

            q_next = torch.min(q1_next, q2_next)
            
            q_next_sample = torch.where(q1_next < q2_next, q1_next_sample, q2_next_sample)

            target_q1, target_q1_sample_bounded = self.__compute_target_q(
                rew,
                done,
                q1.detach(),
                self.mean_std1.detach(),
                q_next.detach(),
                q_next_sample.detach(),
            )
            
            target_q2, target_q2_sample_bounded = self.__compute_target_q(
                rew,
                done,
                q2.detach(),
                self.mean_std2.detach(),
                q_next.detach(),
                q_next_sample.detach(),
            )

            q1_std_detach = torch.clamp(q1_std, min=0.).detach()
            q2_std_detach = torch.clamp(q2_std, min=0.).detach()
            bias = 0.1

            ratio1 = (torch.pow(self.mean_std1, 2) / (torch.pow(q1_std_detach, 2) + bias)).clamp(min=0.1, max=10)
            ratio2 = (torch.pow(self.mean_std2, 2) / (torch.pow(q2_std_detach, 2) + bias)).clamp(min=0.1, max=10)

        q1_loss = torch.mean(
            ratio1 * (
                - (target_q1 - q1).detach() * q1
                - q1_std * (torch.pow(q1.detach() - target_q1_sample_bounded, 2) - q1_std_detach.pow(2)) / (q1_std_detach + bias)
            )
        )

        q2_loss = torch.mean(
            ratio2 * (
                - (target_q2 - q2).detach() * q2
                - q2_std * (torch.pow(q2.detach() - target_q2_sample_bounded, 2) - q2_std_detach.pow(2)) / (q2_std_detach + bias)
            )
        )

        return q1_loss+q2_loss, q1.detach().mean(), q2.detach().mean(), q1_std.detach().mean(), q2_std.detach().mean(), q1_std.min().detach(), q2_std.min().detach()

    def __compute_target_q(self, r, done, q, q_std, q_next, q_next_sample):
        target_q = r + (1 - done) * self.gamma * q_next
        target_q_sample = r + (1 - done) * self.gamma * q_next_sample
        td_bound = 3 * q_std
        difference = torch.clamp(target_q_sample - q, -td_bound, td_bound)
        target_q_bound = q + difference
        return target_q.detach(), target_q_bound.detach()
    
    # For PyTorch 2.0+, you can uncomment the following line to compile the sampler for a significant speed-up.
    # @torch.compile
    def __compute_loss_score(self, data: DataDict):
        obs, act, obs2 = data["obs"], data["act"], data["obs2"]
        with torch.no_grad():
            action_chain = data["sample_infos"]["action_chain"]  # [chain_length, batch_size, act_dim]
            chain_length = action_chain.shape[0]
            action_chain = action_chain.view(-1, action_chain.shape[-1])  # [chain_length * batch_size, act_dim]
            obs2_repeated = obs2.repeat(chain_length, 1)  # [chain_length * batch_size, obs_dim]
            
            obs_all = obs2_repeated
            act_all = action_chain
            
            uni_sample_num = self.loss_score_mini_batch_size - chain_length
            if uni_sample_num > 0:
                obs_repeated = obs.repeat(uni_sample_num, 1)
                batch_size = obs.shape[0]
                action_uni = torch.rand(uni_sample_num * batch_size, act.shape[1], device=self.networks.device) * (self.networks.act_high_lim - self.networks.act_low_lim) + self.networks.act_low_lim
                
                obs_all = torch.concat([obs2_repeated, obs_repeated], dim=0)
                act_all = torch.concat([action_chain, action_uni], dim=0)

        act_all.requires_grad_(True)
        q = self.networks.compute_q_values(obs_all, act_all)
        q.sum().backward()
        score = act_all.grad.detach()
        score_pred = self.networks.score(obs_all, act_all)

        with torch.no_grad():
            score = torch.clamp(score, -self.score_upperbound, self.score_upperbound)  # [batch_size, act_dim]
            score_norm = torch.mean(torch.abs(score))
            self.networks.score_norm.data = 0.99 * self.networks.score_norm.data + 0.01 * score_norm
            
        delta_score = (score_pred - score) / (torch.abs(score) + 0.1)
        loss_score = torch.mean(torch.square(delta_score))
        return loss_score

    # For PyTorch 2.0+, you can uncomment the following line to compile the sampler for a significant speed-up.
    # @torch.compile
    def __compute_loss_alpha(self, ):
        loss_alpha = (
            -self.networks.log_alpha * (self.target_entropy - self.entropy_estimated)
        )
        return loss_alpha

    def __update(self, iteration: int):
        # update parameters
        self.networks.q1_optimizer.step()
        self.networks.q2_optimizer.step()

        if iteration % self.delay_update == 0:
            if self.auto_alpha:
                self.networks.alpha_optimizer.step()

            self.networks.score_optimizer.step()
            
            with torch.no_grad():
                for p, p_targ in zip(
                    self.networks.q1.parameters(), self.networks.q1_target.parameters()
                ):
                    p_targ.data.mul_(1 - self.tau)
                    p_targ.data.add_((self.tau) * p.data)
                for p, p_targ in zip(
                    self.networks.q2.parameters(), self.networks.q2_target.parameters()
                ):
                    p_targ.data.mul_(1 - self.tau)
                    p_targ.data.add_((self.tau) * p.data)

        # udpate lr
        self.networks.q1_lr_scheduler.step()
        self.networks.q2_lr_scheduler.step()
        self.networks.score_lr_scheduler.step()