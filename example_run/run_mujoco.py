from gops.sys_simulator.sys_run import PolicyRunner

algrithm = "SEAC"
env_id = "gym_halfcheetah"
folder = "250606-183856-example"
ite = "1500000"

runner = PolicyRunner(
    log_policy_dir_list=["results/" + env_id + "/" + algrithm + "/" + folder],
    trained_policy_iteration_list=[ite],
    is_init_info=False,
    save_render=True,
    legend_list=[algrithm + "/" + folder + "/" + ite],
    use_opt=False, # Use MPC for comparison, not implemented yet
    dt=0.1,
    random_seed = False,
)

runner.run()
