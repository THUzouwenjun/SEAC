import torch
import numpy as np
from matplotlib import pyplot as plt
from gops.utils.gmm_energy_fn import GMM
from gops.utils.langevin_sampler import LangevinSampler
from matplotlib.ticker import MultipleLocator
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import os
from matplotlib.font_manager import FontProperties
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# seed
seed = 2
torch.manual_seed(seed)
np.random.seed(seed)

# --- Global Font Settings ---
GLOBAL_FONT_SIZE = 30 # Uniformly control all font sizes

# Global font size
plt.rcParams.update({'font.size': GLOBAL_FONT_SIZE})


# Define the parameters of the two normal distributions
mu1_params = torch.tensor([-1.0, -1.0])
mu2_params = torch.tensor([1.0, 1.0])
sigma1_param = 0.25
sigma2_param = 0.25
weight1_param = 9
weight2_param = 1
# Instantiate the GMM
mixed_gauss = GMM(mu1_params, sigma1_param, weight1_param, mu2_params, sigma2_param, weight2_param)

# Define the action space
act_high_val = 2.0
act_low_val = -2.0
action_limit_low_arr = np.array([act_low_val, act_low_val])
action_limit_high_arr = np.array([act_high_val, act_high_val])

# Generate grid point actions in the range [-2, 2] - increase grid density for a smoother imshow effect
grid_density = 300 # Increased from 100 to 300
action1_grid_np = np.linspace(act_low_val, act_high_val, grid_density)
action2_grid_np = np.linspace(act_low_val, act_high_val, grid_density)
action1_mesh_np, action2_mesh_np = np.meshgrid(action1_grid_np, action2_grid_np)
action_flat_np = np.concatenate([action1_mesh_np.reshape(-1, 1), action2_mesh_np.reshape(-1, 1)], axis=1)
action_flat_torch = torch.tensor(action_flat_np, dtype=torch.float32)

# Calculate energy
energy_values_torch = -mixed_gauss.energy_function(None, action_flat_torch)

# Sample directly from the Gaussian distribution
samples_gmm = mixed_gauss.sample(1000)

eng_scale = 0.1
alpha_val = torch.tensor(1.0) * eng_scale

# Langevin sampler
sampler = LangevinSampler()
sampler.set_energy_function(mixed_gauss.energy_function, eng_scale=eng_scale)
sampler.set_action_limit(act_lim_high=action_limit_high_arr, act_lim_low=action_limit_low_arr)

state_langevin_init = torch.zeros(1000, 1)  # Assuming the state dimension handled by LangevinSampler

samples_Langevin_5, infos_5 = sampler.forward(
    T=5,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=1,
)

samples_Langevin_10, infos_10 = sampler.forward(
    T=10,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=1,
)

samples_Langevin_20, infos_20 = sampler.forward(
    T=20,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=1,
)

samples_Langevin_100, infos_100 = sampler.forward(
    T=100,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=1,
)

samples_Langevin_5_resampled, infos_5_resampled = sampler.forward(
    T=5,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=8,
)

samples_Langevin_10_resampled, infos_10_resampled = sampler.forward(
    T=10,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=8,
)

samples_Langevin_20_resampled, infos_20_resampled = sampler.forward(
    T=20,
    T_sr=0,
    state=state_langevin_init.clone(),
    alpha=alpha_val,
    N_vbr=8,
)

# --- Visualization Code ---

class GMMVisHelper:
    """
    Gaussian Mixture Model visualization helper class.
    Used to calculate the probability of a given sample belonging to a Gaussian component and perform assignment.
    """
    def __init__(self, mu1_tensor, sigma1_val, mu2_tensor, sigma2_val):
        self.mu1 = mu1_tensor
        self.sigma1 = sigma1_val
        self.dist1 = torch.distributions.MultivariateNormal(self.mu1, torch.eye(len(self.mu1)) * self.sigma1**2)
        self.mu2 = mu2_tensor
        self.sigma2 = sigma2_val
        self.dist2 = torch.distributions.MultivariateNormal(self.mu2, torch.eye(len(self.mu2)) * self.sigma2**2)

    def get_component_log_probs(self, samples_tensor):
        if not isinstance(samples_tensor, torch.Tensor):
            samples_tensor = torch.tensor(samples_tensor, dtype=torch.float32)
        if samples_tensor.ndim == 1:
            samples_tensor = samples_tensor.unsqueeze(0)
        if samples_tensor.shape[0] == 0:
            return torch.tensor([]), torch.tensor([])
        log_prob_g1 = self.dist1.log_prob(samples_tensor)
        log_prob_g2 = self.dist2.log_prob(samples_tensor)
        return log_prob_g1, log_prob_g2

    def assign_to_component(self, samples_tensor):
        if not isinstance(samples_tensor, torch.Tensor):
            samples_tensor = torch.tensor(samples_tensor, dtype=torch.float32)
        if samples_tensor.ndim == 1:
            samples_tensor = samples_tensor.unsqueeze(0)
        if samples_tensor.shape[0] == 0:
            return torch.tensor([], dtype=torch.long)
        log_prob_g1, log_prob_g2 = self.get_component_log_probs(samples_tensor)
        assignments = torch.zeros(samples_tensor.shape[0], dtype=torch.long)
        assignments[log_prob_g2 > log_prob_g1] = 1
        return assignments

def plot_samples_with_histograms_cn(samples_tensor, assignments_tensor,
                                      energy_contour_data_tuple,
                                      save_filename_str,
                                      color_scheme_str='blue'): # Added color_scheme_str parameter, defaults to 'blue'
    samples_numpy = samples_tensor.numpy()
    assignments_numpy = assignments_tensor.numpy()

    _, _, energy_val_np_original = energy_contour_data_tuple

    act_limit_low = action1_grid_np.min()
    act_limit_high = action1_grid_np.max()

    # --- Select color scheme based on color_scheme_str ---
    if color_scheme_str == 'red':
        scatter_points_color = '#DC143C'    # Crimson
        right_hist_color_hex   = '#F08080'  # LightCoral
    elif color_scheme_str == 'orange':
        scatter_points_color = '#FFA500'    # Orange
        right_hist_color_hex   = '#FFDAB9'  # PeachPuff
    elif color_scheme_str == 'green':
        scatter_points_color = '#228B22'    # ForestGreen
        right_hist_color_hex   = "#91E491"  # LightGreen
    else: # Default to blue (original scheme)
        scatter_points_color = '#007ACC'    # Standard blue (Azure)
        right_hist_color_hex   = '#6CB4EE'  # Sky Blue
    # --- End of color scheme selection ---

    fig = plt.figure(figsize=(7.5, 7.5))
    gs = gridspec.GridSpec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4),
                           left=0.1, right=0.9, bottom=0.1, top=0.9,
                           wspace=0, hspace=0)

    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_marginal_y = fig.add_subplot(gs[1, 1], sharey=ax_scatter)

    plt.setp(ax_marginal_y.get_xticklabels(), visible=False)
    plt.setp(ax_marginal_y.get_yticklabels(), visible=False)
    ax_marginal_y.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False) # Hide x-ticks as well for marginal_y
    ax_marginal_y.tick_params(axis='y', which='both', left=False, right=False, labelleft=False) # Hide y-ticks

    cmap_energy = 'Greys_r'
    contour_alpha = 0.0

    epsilon = 1e-9
    abs_energy_val_np = np.abs(energy_val_np_original)
    log_abs_energy_val_np = np.sqrt(abs_energy_val_np + epsilon)


    energy_image_data = log_abs_energy_val_np.reshape((grid_density, grid_density))

    ax_scatter.imshow(energy_image_data,
                      cmap=cmap_energy,
                      alpha=contour_alpha,
                      interpolation='gaussian',
                      extent=[act_limit_low, act_limit_high, act_limit_low, act_limit_high],
                      origin='lower',
                      aspect='equal')


    ax_scatter.scatter(samples_numpy[:, 0], samples_numpy[:, 1], s=10, c=scatter_points_color, alpha=1.0)

    ax_scatter.set_xlim(act_limit_low, act_limit_high)
    ax_scatter.set_ylim(act_limit_low, act_limit_high)
    ax_scatter.xaxis.set_major_locator(MultipleLocator(1))
    ax_scatter.yaxis.set_major_locator(MultipleLocator(1))

    ax_scatter.tick_params(axis='both', which='major', labelsize=GLOBAL_FONT_SIZE * 0.8)

    tnr_font_ticks = FontProperties(size=GLOBAL_FONT_SIZE * 0.8)
    for xtick_label in ax_scatter.get_xticklabels():
        xtick_label.set_fontproperties(tnr_font_ticks)
    for ytick_label in ax_scatter.get_yticklabels():
        ytick_label.set_fontproperties(tnr_font_ticks)

    hist_bins_np = np.linspace(act_limit_low, act_limit_high, 3) # Defines 2 bins: [-2,0] and [0,2]
    samples_c1_np = samples_numpy[assignments_numpy == 0] # Samples assigned to component 1 (mu1, typically bottom-left)
    samples_c2_np = samples_numpy[assignments_numpy == 1] # Samples assigned to component 2 (mu2, typically top-right)

    total_samples_count = len(samples_numpy)
    prop_c1 = len(samples_c1_np) / total_samples_count if total_samples_count > 0 else 0
    prop_c2 = len(samples_c2_np) / total_samples_count if total_samples_count > 0 else 0

    if total_samples_count > 0:
        data_y_hist_list = []
        if len(samples_c1_np) > 0: data_y_hist_list.append(samples_c1_np[:, 1])
        else: data_y_hist_list.append(np.array([])) # Empty array if no samples
        if len(samples_c2_np) > 0: data_y_hist_list.append(samples_c2_np[:, 1])
        else: data_y_hist_list.append(np.array([])) # Empty array if no samples


        # Plot the histogram for y-values
        ax_marginal_y.hist(data_y_hist_list,
                           bins=hist_bins_np, orientation='horizontal', stacked=True,
                           color=[right_hist_color_hex, right_hist_color_hex],
                           density=True, rwidth=0.9)

        # --- BEGIN MODIFICATION: Add percentage text to marginal histogram ---
        text_prop_c1 = f"{prop_c1*100:.1f}%" # Percentage for mode 1
        text_prop_c2 = f"{prop_c2*100:.1f}%" # Percentage for mode 2

        # Y-positions for text (vertical centers of the two main histogram bins)
        # Mode 1 (associated with mu1_params, e.g., bottom-left) corresponds to lower y-values.
        # Its y-values (around -1) will primarily be in the first bin: (hist_bins_np[0] to hist_bins_np[1])
        y_pos_text_mode1 = (hist_bins_np[0] + hist_bins_np[1]) / 2.0 # Center of the lower bin

        # Mode 2 (associated with mu2_params, e.g., top-right) corresponds to higher y-values.
        # Its y-values (around 1) will primarily be in the second bin: (hist_bins_np[1] to hist_bins_np[2])
        y_pos_text_mode2 = (hist_bins_np[1] + hist_bins_np[2]) / 2.0 # Center of the upper bin

        # X-position for text: place it towards the right of the marginal histogram plot area.
        # Query current xlim of the marginal axis *after* histogram is plotted.
        current_xlim_marginal_y = ax_marginal_y.get_xlim()
        # Position text at 95% of the width from the left, making it appear on the right.
        x_text_pos_marginal_y = current_xlim_marginal_y[0] + \
                                (current_xlim_marginal_y[1] - current_xlim_marginal_y[0]) * 0.95

        # Add text for prop_c1 (Mode 1 percentage)
        ax_marginal_y.text(x_text_pos_marginal_y, y_pos_text_mode1, text_prop_c1,
                           color='black',
                           ha='right',  # Horizontal alignment: right edge of text at x_text_pos
                           va='center', # Vertical alignment: center of text at y_pos
                           fontsize=GLOBAL_FONT_SIZE * 0.75) # Slightly smaller font for annotation

        # Add text for prop_c2 (Mode 2 percentage)
        ax_marginal_y.text(x_text_pos_marginal_y, y_pos_text_mode2, text_prop_c2,
                           color='black',
                           ha='right',  # Horizontal alignment
                           va='center', # Vertical alignment
                           fontsize=GLOBAL_FONT_SIZE * 0.75)
        # --- END MODIFICATION ---

    if not os.path.exists('figures'):
        os.makedirs('figures')
        print("Created 'figures' directory.")

    fig.savefig(save_filename_str, bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)
    print(f"Saved image: {save_filename_str}")


# --- Execute plotting ---
gmm_vis_helper = GMMVisHelper(mu1_params, sigma1_param, mu2_params, sigma2_param)
energy_contour_data_for_plot = (action1_mesh_np, action2_mesh_np, energy_values_torch.numpy())

os.makedirs('figures', exist_ok=True)  # Ensure the 'figures' directory exists

assignments_gmm_direct = gmm_vis_helper.assign_to_component(samples_gmm)
plot_samples_with_histograms_cn(samples_gmm, assignments_gmm_direct,
                                  energy_contour_data_for_plot,
                                  'figures/plot_gmm_direct.pdf',
                                  color_scheme_str='red') # Use red for samples_gmm

assignments_Langevin_20 = gmm_vis_helper.assign_to_component(samples_Langevin_20)
plot_samples_with_histograms_cn(samples_Langevin_20, assignments_Langevin_20,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_20.pdf',
                                  color_scheme_str='green') # Use green for samples_Langevin

assignments_Langevin_10 = gmm_vis_helper.assign_to_component(samples_Langevin_10)
plot_samples_with_histograms_cn(samples_Langevin_10, assignments_Langevin_10,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_10.pdf',
                                  color_scheme_str='green') # Use green for samples_Langevin

assignments_Langevin_5 = gmm_vis_helper.assign_to_component(samples_Langevin_5)
plot_samples_with_histograms_cn(samples_Langevin_5, assignments_Langevin_5,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_5.pdf',
                                  color_scheme_str='green') # Use green for samples_Langevin

assignments_Langevin_100 = gmm_vis_helper.assign_to_component(samples_Langevin_100)
plot_samples_with_histograms_cn(samples_Langevin_100, assignments_Langevin_100,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_100.pdf',
                                  color_scheme_str='green') # Use green for samples_Langevin

assignments_Langevin_5_resampled = gmm_vis_helper.assign_to_component(samples_Langevin_5_resampled)
plot_samples_with_histograms_cn(samples_Langevin_5_resampled, assignments_Langevin_5_resampled,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_5_resampled.pdf',
                                  color_scheme_str='blue') # Keep blue for samples_Langevin_resampled

assignments_Langevin_10_resampled = gmm_vis_helper.assign_to_component(samples_Langevin_10_resampled)
plot_samples_with_histograms_cn(samples_Langevin_10_resampled, assignments_Langevin_10_resampled,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_10_resampled.pdf',
                                  color_scheme_str='blue') # Keep blue for samples_Langevin_resampled

assignments_Langevin_20_resampled = gmm_vis_helper.assign_to_component(samples_Langevin_20_resampled)
plot_samples_with_histograms_cn(samples_Langevin_20_resampled, assignments_Langevin_20_resampled,
                                  energy_contour_data_for_plot,
                                  'figures/plot_langevin_20_resampled.pdf',
                                  color_scheme_str='blue') # Keep blue for samples_Langevin_resampled

print("All images have been saved in the 'figures' directory.")