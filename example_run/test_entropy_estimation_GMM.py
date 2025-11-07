import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky # For GT GMM setup

# Global constant for numerical stability
EPSILON = 1e-9

def get_gt_gmm_params_new(n_components, D):
    """
    Generates parameters for the base GMM (before Tanh transformation)
    with full covariance matrices.
    - Means: Uniformly distributed in the range [-2.5, 2.5] for each dimension.
    - Covariances: Full covariance matrices with variances between 0.1 and 0.25,
                   and random correlations.
    """
    # Means and weights same as before
    means = np.random.uniform(-2.5, 2.5, size=(n_components, D))
    weights = np.random.dirichlet(np.ones(n_components))
    weights /= np.sum(weights)
    
    # Generate full covariance matrices
    covariances = np.zeros((n_components, D, D))
    
    for i in range(n_components):
        # 1. Generate random eigenvalues (variances) in desired range
        eigenvalues = np.random.uniform(0.1, 0.25, size=D) #** 2
        
        # 2. Generate random orthogonal matrix for eigenvectors
        random_matrix = np.random.randn(D, D)
        Q, _ = np.linalg.qr(random_matrix)  # QR decomposition for orthogonality
        
        # 3. Construct positive definite covariance matrix
        cov_matrix = Q @ np.diag(eigenvalues) @ Q.T
        
        # 4. Add small diagonal noise for numerical stability
        cov_matrix += np.eye(D) * 1e-6
        
        covariances[i] = cov_matrix
        
    return {
        'means_': means,
        'covariances_': covariances,  # Full covariance matrices
        'weights_': weights,
        'covariance_type': 'full'     # Updated covariance type
    }

def fit_gmm_and_estimate_entropy_new(samples_y, n_components_estimate, covariance_type_estimate='diag', random_state_gmm_fit=None):
    """
    Fits a GMM to the (potentially transformed) samples_y and estimates entropy.
    Uses the fitted GMM's score_samples method.
    """
    gmm_estimator = GaussianMixture(
        n_components=n_components_estimate,
        covariance_type=covariance_type_estimate,
        random_state=random_state_gmm_fit,
        n_init=10,
        max_iter=200,
        tol=1e-4,
        reg_covar=1e-6
    )
    gmm_estimator.fit(samples_y)
    log_prob_estimate = gmm_estimator.score_samples(samples_y)
    estimated_entropy = -np.mean(log_prob_estimate)
    return estimated_entropy, gmm_estimator

def run_single_trial(n_gt_components, D, n_estimate_components, B_samples_per_trial, estimator_cov_type='full'):
    """
    Runs a single trial of the entropy estimation experiment.
    Returns the error (estimated_entropy - true_entropy) and the true_entropy_Y. # MODIFIED: Return true_entropy_Y
    """
    gt_x_params = get_gt_gmm_params_new(n_gt_components, D)
    
    gmm_x_gt = GaussianMixture(
        n_components=n_gt_components,
        covariance_type=gt_x_params['covariance_type']
    )
    gmm_x_gt.weights_ = gt_x_params['weights_']
    gmm_x_gt.means_ = gt_x_params['means_']
    gmm_x_gt.covariances_ = gt_x_params['covariances_'] 

    if gmm_x_gt.covariance_type == 'diag':
        gmm_x_gt.precisions_cholesky_ = 1. / np.sqrt(gmm_x_gt.covariances_ + EPSILON)
    else: 
        gmm_x_gt.precisions_cholesky_ = _compute_precision_cholesky(
            gmm_x_gt.covariances_, gmm_x_gt.covariance_type
        )

    samples_x, _ = gmm_x_gt.sample(B_samples_per_trial)
    samples_y = np.tanh(samples_x)

    samples_y_clipped = np.clip(samples_y, -1 + EPSILON, 1 - EPSILON)
    samples_x_reconstructed_for_true_H = np.arctanh(samples_y_clipped)
    log_prob_X_at_reconstructed = gmm_x_gt.score_samples(samples_x_reconstructed_for_true_H)
    log_det_jacobian_inv_y = np.sum(-np.log(1 - samples_y_clipped**2 + EPSILON), axis=1)
    log_prob_Y = log_prob_X_at_reconstructed + log_det_jacobian_inv_y
    true_entropy_Y = -np.mean(log_prob_Y)

    estimated_entropy_Y, _ = fit_gmm_and_estimate_entropy_new(
        samples_y, 
        n_estimate_components,
        covariance_type_estimate=estimator_cov_type,
        random_state_gmm_fit=None 
    )
    
    error = (estimated_entropy_Y - true_entropy_Y) / D
    return error, true_entropy_Y # MODIFIED: Return true_entropy_Y

def plot_error_vs_dimension(
    mean_errors_data, 
    std_errors_data,
    D_dimensions_options, 
    estimate_n_components_options,
    B_SAMPLES_PER_TRIAL_plot,
    num_gt_configs_per_point, 
    global_font_size=14 
):
    """
    Plots the average entropy estimation error vs. data dimension,
    adhering to the original script's styling.
    """
    axis_label_fontsize = global_font_size
    tick_label_fontsize = global_font_size * 0.85
    title_fontsize = global_font_size * 1.1 
    legend_text_fontsize = global_font_size * 0.9
    legend_title_fontsize = global_font_size 
    figure_title_fontsize = global_font_size * 1.2

    tick_label_fontsize = max(6, tick_label_fontsize)
    legend_text_fontsize = max(6, legend_text_fontsize)
    
    fig, ax = plt.subplots(figsize=(10, 7)) # Single plot
    
    # Original color scheme
    colors = plt.cm.plasma(np.linspace(0.85, 0.0, len(estimate_n_components_options)))

    for k_idx, n_est in enumerate(estimate_n_components_options):
        mean_errors_for_estimator = mean_errors_data[n_est]
        std_errors_for_estimator = std_errors_data[n_est]
        
        ax.errorbar(D_dimensions_options, mean_errors_for_estimator, 
                    yerr=std_errors_for_estimator, 
                    marker='o', # Original marker
                    linestyle='-', # Original linestyle
                    linewidth=2, # Original linewidth
                    label=f'K={n_est}', 
                    color=colors[k_idx], 
                    capsize=3, # Original capsize
                    alpha=1.0) # Original alpha for main line (error bars have default alpha)

    ax.set_xlabel("Data Dimension (D)", fontsize=axis_label_fontsize)
    ax.set_ylabel("Relative Entropy Estimation Error", fontsize=axis_label_fontsize)
    
    legend = ax.legend(title="Estimator", title_fontsize=legend_title_fontsize, fontsize=legend_text_fontsize, loc='best')
    
    # Original grid style
    ax.grid(True, which="both", ls="-", alpha=0.6) 
    ax.set_xticks(D_dimensions_options) 
    
    ax.tick_params(axis='x', labelsize=tick_label_fontsize)
    ax.tick_params(axis='y', labelsize=tick_label_fontsize)
    
    fig.tight_layout(rect=[0, 0.03, 1, 0.93]) 
    
    os.makedirs('figures', exist_ok=True)
    filename = f"figures/entropy_error_vs_dimension.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nSummary plot saved to {filename}")
    plt.show()

def run_main_experiment():
    """
    Main function to orchestrate the entire experiment and plotting according to new requirements.
    """
    D_DIMENSIONS_OPTIONS = [1, 5, 10, 15, 20]
    GT_COMPONENT_DISTRIBUTION = {1: 30, 2: 10, 3: 5, 4: 5, 5: 0} # Small test: {1:2, 2:1}
    NUM_GT_CONFIGS_PER_POINT = sum(GT_COMPONENT_DISTRIBUTION.values())
    ESTIMATE_N_COMPONENTS_OPTIONS = range(3, 10, 2)
    B_SAMPLES_PER_TRIAL = 200
    MASTER_SEED = 42
    np.random.seed(MASTER_SEED)
    ESTIMATOR_COVARIANCE_TYPE = 'diag'  # 'diag' or 'full'

    print(f"Starting Modified Entropy Estimation Experiment...")
    print(f"Data Dimensions (D): {D_DIMENSIONS_OPTIONS}")
    print(f"GT Component Distribution for each (D, K_est) point: {GT_COMPONENT_DISTRIBUTION} (Total {NUM_GT_CONFIGS_PER_POINT} GTs)")
    print(f"Estimator Components (K_est): {list(ESTIMATE_N_COMPONENTS_OPTIONS)}")
    print(f"Samples per GT GMM trial: {B_SAMPLES_PER_TRIAL}")
    print(f"Estimator GMM covariance type: {ESTIMATOR_COVARIANCE_TYPE}\n")

    mean_errors_plot_data = {n_est: [] for n_est in ESTIMATE_N_COMPONENTS_OPTIONS}
    std_errors_plot_data  = {n_est: [] for n_est in ESTIMATE_N_COMPONENTS_OPTIONS}

    for D_val in D_DIMENSIONS_OPTIONS:
        print(f"\nProcessing Dimension D = {D_val}...")
        errors_for_current_D_and_estimators = {n_est: [] for n_est in ESTIMATE_N_COMPONENTS_OPTIONS}
        all_true_entropies_for_D = [] # ADDED: List to store all true entropies for current D

        for n_gt_actual, num_times in GT_COMPONENT_DISTRIBUTION.items():
            print(f"  D={D_val}, GT_config: {n_gt_actual} comps, starting {num_times} instances...")
            for i in range(num_times):
                # Simple progress update within the loop for num_times
                if (i + 1) % max(1, num_times // 2) == 0 and num_times > 1 : # Print progress for longer runs
                    print(f"    Instance {i+1}/{num_times} for GT {n_gt_actual} comps...")
                for n_est in ESTIMATE_N_COMPONENTS_OPTIONS:
                    # MODIFIED: Capture true_entropy_Y
                    error, current_true_entropy_Y = run_single_trial(
                        n_gt_components=n_gt_actual, 
                        D=D_val, 
                        n_estimate_components=n_est, 
                        B_samples_per_trial=B_SAMPLES_PER_TRIAL,
                        estimator_cov_type=ESTIMATOR_COVARIANCE_TYPE
                    )
                    errors_for_current_D_and_estimators[n_est].append(error)
                    all_true_entropies_for_D.append(current_true_entropy_Y) # ADDED: Store true_entropy_Y
        
        # ADDED: Calculate and print average GT entropy for the current dimension D_val
        if all_true_entropies_for_D: # Ensure list is not empty
            mean_true_entropy_for_D = np.mean(all_true_entropies_for_D)
            print(f"  Average GT Entropy for D = {D_val}: {mean_true_entropy_for_D:.4f} (calculated from {len(all_true_entropies_for_D)} GT instances)")
        else:
            print(f"  No GT entropy values collected for D = {D_val} to calculate average.")

        print(f"  Aggregating results for D = {D_val}:")
        for n_est in ESTIMATE_N_COMPONENTS_OPTIONS:
            collected_errors = errors_for_current_D_and_estimators[n_est]
            if len(collected_errors) != NUM_GT_CONFIGS_PER_POINT:
                print(f"    Warning: For D={D_val}, K_est={n_est}, expected {NUM_GT_CONFIGS_PER_POINT} errors, got {len(collected_errors)}")

            mean_err = np.mean(collected_errors) if collected_errors else np.nan # Handle empty list
            std_err = np.std(collected_errors) if collected_errors else np.nan # Handle empty list
            
            mean_errors_plot_data[n_est].append(mean_err)
            std_errors_plot_data[n_est].append(std_err)
            print(f"    Estimator K_est={n_est}: Avg Error over {NUM_GT_CONFIGS_PER_POINT} GTs = {mean_err:.4f} (Std = {std_err:.4f})")
    
    print("\nExperiment data collection complete.")

    plot_error_vs_dimension(
        mean_errors_plot_data,
        std_errors_plot_data,
        D_DIMENSIONS_OPTIONS,
        list(ESTIMATE_N_COMPONENTS_OPTIONS),
        B_SAMPLES_PER_TRIAL_plot=B_SAMPLES_PER_TRIAL,
        num_gt_configs_per_point=NUM_GT_CONFIGS_PER_POINT,
        global_font_size=16 
    )
    
    print("\nExperiment finished.")

if __name__ == '__main__':
    run_main_experiment()
