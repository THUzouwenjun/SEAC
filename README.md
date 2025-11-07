## Installation
**Requirements:**
1. Linux (Windows is not tested)
2. Python 3.6 or higher (Python 3.8 recommended)
3. Installation path must use English characters

**Installation Steps:**
```bash
# Navigate to the directory containing this README.md
cd SEAC

# Create Conda environment (using Mamba for faster dependency resolution)
conda install mamba -n base -c conda-forge
mamba env create -f gops_environment.yml  # Use gops_environment_cn.yml for mainland China mirrors
conda activate gops

# Install PyTorch, highly recommended to use the GPU version for better performance.
# Install appropriate version for your system/GPU from https://pytorch.org/

# Install MuJoCo 210
# Download from: https://github.com/google-deepmind/mujoco/releases/tag/2.1.0 
# Example for Ubuntu: mujoco210-linux-x86_64.tar.gz

tar -zxvf mujoco210-linux-x86_64.tar.gz -C ~/.mujoco
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin' >> ~/.bashrc
source ~/.bashrc

pip install -e .
```

## Quick Start
**Example: Running Score-Enhanced Actor-Critic (SEAC) on MuJoCo**

## Train Policy
Run the following commands to train policies for different environments:
```bash
python example_train/seac_mujoco_offserial.py --env_id gym_halfcheetah
python example_train/seac_mujoco_offserial.py --env_id gym_ant
python example_train/seac_mujoco_offserial.py --env_id gym_inverteddoublependulum
python example_train/seac_mujoco_offserial.py --env_id gym_walker2d --repeat_num 2
python example_train/seac_mujoco_offserial.py --env_id gym_hopper --repeat_num 2
python example_train/seac_mujoco_offserial.py --env_id gym_humanoid --final_lr_decay 0.1
```
Adjustable parameters are located in `example_train/seac_mujoco_offserial.py` under the `# special parameters` section.

For PyTorch 2.0+, you can uncomment the lines containing `torch.compile` in `gops/algorithm/seac.py` to enable compilation optimization, which significantly boosts training speed.

Training results will be saved in the `results/<env_id>/SEAC/` directory.

## Test Trained Policy
To test the trained policy, run:
```bash
python example_run/run_mujoco.py
```
Make sure to modify the `env_id` parameter to match the environment used during training, and update the `folder` path to point to the directory where the training results are stored.

**Validation Scripts:**
1. GMM entropy estimation error:
   ```bash
   python example_run/test_entropy_estimation_GMM.py
   ```
2. Langevin dynamics and value-based resampling on 2D bimodal distribution:
   ```bash
   python example_run/test_bimodal_Langevin.py
   ```