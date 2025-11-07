__all__ = ["OffSerialTrainer"]

from cmath import inf
import os
import time
import ray
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from gops.utils.common_utils import ModuleOnDevice
from gops.utils.parallel_task_manager import TaskPool
from gops.utils.tensorboard_setup import add_scalars, tb_tags

class OffSerialTrainer:
    def __init__(self, alg, sampler, buffer, evaluator, **kwargs):
        self.alg = alg
        self.sampler = sampler
        self.buffer = buffer
        self.per_flag = kwargs["buffer_name"] == "prioritized_replay_buffer"
        self.evaluator = evaluator

        # create center network
        self.networks = self.alg.networks

        # create evaluation tasks
        self.evluate_tasks = TaskPool()
        self.last_eval_iteration = 0

        # create sampler tasks
        self.sampler_tasks = TaskPool()
        self.last_sampler_network_update_iteration = 0
        self.sampler_network_update_interval = kwargs.get("sampler_network_update_interval", 50)
        self.last_sampler_save_iteration = -1

        # initialize center network
        if kwargs["ini_network_dir"] is not None:
            self.networks.load_state_dict(torch.load(kwargs["ini_network_dir"]))

        self.replay_batch_size = kwargs["replay_batch_size"]
        self.max_iteration = kwargs["max_iteration"]
        self.sample_interval = kwargs.get("sample_interval", 1)
        self.log_save_interval = kwargs["log_save_interval"]
        self.apprfunc_save_interval = kwargs["apprfunc_save_interval"]
        self.eval_interval = kwargs["eval_interval"]
        self.best_tar = -inf
        self.save_folder = kwargs["save_folder"]
        self.iteration = 0

        self.writer = SummaryWriter(log_dir=self.save_folder, flush_secs=20)
        # flush tensorboard at the beginning
        add_scalars(
            {tb_tags["alg_time"]: 0, tb_tags["sampler_time"]: 0}, self.writer, 0
        )
        self.writer.flush()

        # pre sampling
        while self.buffer.size < kwargs["buffer_warm_size"]:
            samples, _ = ray.get(self.sampler.sample.remote(uniform=True))
            self.buffer.add_batch(samples)

        self.start_time = time.time()
        self.sampler_samples = None
        self.sampler_tb_dict = None
        self.total_time = 0

    def step(self):
        step_start_time = time.time()

        # sampling
        if self.iteration % self.sample_interval == 0:
            with torch.no_grad():
                if self.sampler_tasks.count == 0:
                    # There is no sampling task, add one.
                    self._add_sample_task()

        # replay
        replay_start_time = time.time()
        replay_samples = self.buffer.sample_batch(self.replay_batch_size)
        replay_end_time = time.time()
        
        # learning
        alg_tb_dict = self.alg.local_update(replay_samples, self.iteration)

        # sampling
        if self.iteration % self.sample_interval == 0:
            with torch.no_grad():
                while self.sampler_tasks.completed_num == 0:
                    # There is no completed sampling task, wait.
                    time.sleep(0.001)
                # Sampling task is completed, get samples and add another one.
                objID = next(self.sampler_tasks.completed())[1]
                sampler_samples, sampler_tb_dict = ray.get(objID)
                self._add_sample_task()
                done_rate, avg_reward = self.buffer.add_batch(sampler_samples)
                sampler_tb_dict["Sampler/done_rate"] = done_rate
                sampler_tb_dict["Sampler/avg_reward"] = avg_reward
                if (self.iteration - self.last_sampler_save_iteration) >= self.log_save_interval:
                    add_scalars(sampler_tb_dict, self.writer, step=self.iteration)
                    self.last_sampler_save_iteration = self.iteration

        # log
        if self.iteration % self.log_save_interval == 0:
            add_scalars(alg_tb_dict, self.writer, step=self.iteration)

        # evaluate
        if self.iteration - self.last_eval_iteration >= self.eval_interval or self.iteration == 0 or self.iteration == self.max_iteration:
            if self.evluate_tasks.count == 0:
                # There is no evaluation task, add one.
                self._add_eval_task()
            elif self.evluate_tasks.completed_num == 1:
                # Evaluation tasks is completed, log data and add another one.
                self.record_eval()
                self._add_eval_task()
            
            if self.iteration == self.max_iteration:
                if self.evluate_tasks.count != 0:
                    # Evaluation tasks is not completed, wait.
                    tqdm.write("Waiting for evaluation task to complete ...")
                    while self.evluate_tasks.completed_num == 0:
                        time.sleep(0.001)
                    self.record_eval()
                
                if self.last_eval_iteration < self.max_iteration:
                    tqdm.write("Adding evaluation task for the last iteration ...")
                    self._add_eval_task()
                    while self.evluate_tasks.completed_num == 0:
                        time.sleep(0.001)
                    tqdm.write("Evaluation task for the last iteration is completed.")
                    self.record_eval()
                    tqdm.write("Evaluation is finished!")

        # save
        if self.iteration % self.apprfunc_save_interval == 0:
            self.save_apprfunc()

        if self.iteration % 43 == 0:
            self.writer.add_scalar(
                tb_tags["replay_time"],
                (replay_end_time - replay_start_time) * 1000,
                self.iteration,
            )
            self.writer.add_scalar(
                tb_tags["step_time"],
                (time.time() - step_start_time) * 1000,
                self.iteration,
            )
    
    def record_eval(self, ):
        eval_ite = self.last_eval_iteration
        objID = next(self.evluate_tasks.completed())[1]
        total_avg_return, avg_episode_length = ray.get(objID)

        if (
            total_avg_return >= self.best_tar
            and self.iteration >= self.max_iteration / 5
        ):
            self.best_tar = total_avg_return
            tqdm.write("Best return = {}!".format(str(self.best_tar)))

            for filename in os.listdir(self.save_folder + "/apprfunc/"):
                if filename.endswith("_opt.pkl"):
                    os.remove(self.save_folder + "/apprfunc/" + filename)

            torch.save(
                self.networks.state_dict(),
                self.save_folder
                + "/apprfunc/apprfunc_{}_opt.pkl".format(eval_ite),
            )

        self.writer.add_scalar(
            tb_tags["Buffer RAM of RL iteration"],
            self.buffer.__get_RAM__(),
            eval_ite,
        )
        self.writer.add_scalar(
            tb_tags["TAR of RL iteration"], total_avg_return, eval_ite
        )
        self.writer.add_scalar(
            tb_tags["AEL of RL iteration"], avg_episode_length, eval_ite
        )
        self.writer.add_scalar(
            tb_tags["TAR of replay samples"],
            total_avg_return,
            eval_ite * self.replay_batch_size,
        )
        self.writer.add_scalar(
            tb_tags["TAR of total time"],
            total_avg_return,
            int(time.time() - self.start_time),
        )
        self.writer.add_scalar(
            tb_tags["TAR of collected samples"],
            total_avg_return,
            ray.get(self.sampler.get_total_sample_number.remote()),
        )
            
    def train(self):
        for _ in tqdm(range(self.max_iteration+1), desc="Training Progress", dynamic_ncols=True):
            self.step()
            self.iteration += 1

        print("Training is finished!")
        self.iteration = self.max_iteration
        self.save_apprfunc()
        self.writer.flush()

    def save_apprfunc(self):
        torch.save(
            self.networks.state_dict(),
            self.save_folder + "/apprfunc/apprfunc_{}.pkl".format(self.iteration),
        )

    def _add_eval_task(self):
        with torch.no_grad():
            with ModuleOnDevice(self.networks, "cpu"):
                self.evaluator.load_state_dict.remote(self.networks.state_dict())
            self.evluate_tasks.add(
                self.evaluator,
                self.evaluator.run_evaluation.remote(self.iteration)
            )
        self.last_eval_iteration = self.iteration
    
    def _add_sample_task(self):
        with torch.no_grad():
            if (self.iteration - self.last_sampler_network_update_iteration) >= self.sampler_network_update_interval:
                self.last_sampler_network_update_iteration = self.iteration
                self.sampler.load_state_dict.remote(self.networks.state_dict())
            self.sampler_tasks.add(
                self.sampler,
                self.sampler.sample.remote()
            )