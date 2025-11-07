import copy
import datetime
import json
import os
import torch
import warnings
import ray

from functools import reduce
from gops.utils.common_utils import change_type, seed_everything

def init_args(env, **args):
    if args["enable_cuda"]:
        if torch.cuda.is_available():
            args["device"] = f'cuda:0'
            args["use_gpu"] = True
        else:
            warning_msg = "cuda is not available, use CPU instead"
            warnings.warn(warning_msg)
            args["device"] = "cpu"
            args["use_gpu"] = False
    else:
        args["device"] = "cpu"
        args["use_gpu"] = False

    # sampler
    if args["trainer"] == "on_sync_trainer":
        args["batch_size_per_sampler"] = (
            args["sample_batch_size"] // args["num_samplers"]
        )
        if args["sample_batch_size"] % args["num_samplers"] != 0:
            args["sample_batch_size"] = (
                args["batch_size_per_sampler"] * args["num_samplers"]
            )
            error_msg = (
                "sample_batch_size can not be exact divided by the number of samplers!"
            )
            raise ValueError(error_msg)
    else:
        args["batch_size_per_sampler"] = args["sample_batch_size"]

    # observation dimension
    if len(env.observation_space.shape) == 1:
        args["obsv_dim"] = env.observation_space.shape[0]
    else:
        args["obsv_dim"] = env.observation_space.shape

    print("env.action_space", env.action_space)
    if args["action_type"] == "continu":
        # get dimension of continuous action or num of discrete action
        args["action_dim"] = (
            env.action_space.shape[0]
            if len(env.action_space.shape) == 1
            else env.action_space.shape
        )
        args["action_high_limit"] = env.action_space.high.astype("float32")
        args["action_low_limit"] = env.action_space.low.astype("float32")
    elif hasattr(env.action_space, "n"):
        args["action_dim"] = 1
        args["action_num"] = env.action_space.n
        args["is_multi_discrete"] = False
        if args["noise_params"] is not None:
            args["noise_params"]["action_num"] = args["action_num"]
    elif hasattr(env.action_space, "nvec"):
        args["is_multi_discrete"] = True
        args["action_dim"] = len(env.action_space.nvec)
        # action_num is the number of combinations of all actions
        args["action_num"] = reduce(lambda x, y: x * y, env.action_space.nvec)
        args["action_shape"] = env.action_space.nvec.tolist()

    if hasattr(env, "constraint_dim"):
        args["constraint_dim"] = env.constraint_dim

    if hasattr(env, "additional_info"):
        args["additional_info"] = env.additional_info
    else:
        args["additional_info"] = {}

    # Start a new local Ray instance
    # This is necessary since all training scripts use evaluator, which uses ray.
    ray.init(address="local", num_cpus=8)

    if hasattr(args, "value_func_type") and args["value_func_type"] == "CNN_SHARED":
        if hasattr(args, "policy_func_type"):
            assert (
                args["value_func_type"] == args["policy_func_type"]
            ), "The function type of both value and policy should be CNN_SHARED"
            assert (
                args["value_conv_type"] == args["policy_conv_type"]
            ), "The conv type of value and policy should be the same"
        args["cnn_shared"] = True
        args["feature_func_name"] = "Feature"
        args["feature_func_type"] = "CNN_SHARED"
        args["conv_type"] = args["value_conv_type"]
    else:
        args["cnn_shared"] = False

    # Create save arguments
    if args["save_folder"] is None:
        dir_path = os.path.dirname(__file__)
        dir_path = os.path.dirname(dir_path)
        dir_path = os.path.dirname(dir_path)
        args["save_folder"] = os.path.join(
            dir_path + "/results/",
            args["env_id"],
            args["algorithm"],
            datetime.datetime.now().strftime("%y%m%d-%H%M%S"),
        )
        suffix = args.get("suffix", "")
        if suffix != "":
            args["save_folder"] += "-" + args["suffix"]
    os.makedirs(args["save_folder"], exist_ok=True)
    os.makedirs(args["save_folder"] + "/apprfunc", exist_ok=True)
    os.makedirs(args["save_folder"] + "/evaluator", exist_ok=True)

    # set random seed
    seed = args.get("seed", None)
    args["seed"] = seed_everything(seed)
    print("Set global seed to {}".format(args["seed"]))
    with open(args["save_folder"] + "/config.json", "w", encoding="utf-8") as f:
        json.dump(change_type(copy.deepcopy(args)), f, ensure_ascii=False, indent=4)
    return args
