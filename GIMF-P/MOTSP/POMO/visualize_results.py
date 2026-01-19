#!/usr/bin/env python3
"""
Visualization script for MOTSP model test results.
Creates publication-quality figures suitable for top-tier CS conferences.

Usage:
    python visualize_results.py --input test_results/results_test_*.json
    python visualize_results.py --input results_test.json results_train.json --compare
    python visualize_results.py --training_curve --tb_dirs result/exp1/tensorboard result/exp2/tensorboard
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator, MultipleLocator
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Try to import tensorboard for training curve visualization
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("Warning: tensorboard not installed. Training curve visualization will not be available.")

# ============================================================================
# Publication-quality style settings
# ============================================================================

# Use a clean, professional style
plt.style.use('seaborn-v0_8-whitegrid')

# Color palette - soft, professional colors suitable for publications
COLORS = {
    'baseline': '#6C8EBF',      # Soft blue
    'basemap': '#82B366',       # Soft green  
    'baseline_dark': '#4A6A9E', # Darker blue for emphasis
    'basemap_dark': '#5A9346',  # Darker green for emphasis
    'gray': '#808080',          # Gray for reference
    'light_gray': '#E0E0E0',    # Light gray for backgrounds
}

# Alternative color schemes for different visualization needs
COLOR_SCHEMES = {
    'default': ['#6C8EBF', '#82B366', '#D79B00', '#B85450', '#9673A6'],
    'cool': ['#4E79A7', '#59A14F', '#76B7B2', '#EDC948', '#B07AA1'],
    'warm': ['#E15759', '#F28E2B', '#FFBE7D', '#59A14F', '#4E79A7'],
    'pastel': ['#AEC7E8', '#98DF8A', '#FFBB78', '#FF9896', '#C5B0D5'],
}

# Font settings for publication
FONT_SETTINGS = {
    'family': 'serif',
    'size': {
        'title': 14,
        'axis_label': 12,
        'tick': 10,
        'legend': 10,
        'annotation': 9,
    }
}

def setup_publication_style():
    """Setup matplotlib style for publication-quality figures."""
    plt.rcParams.update({
        # Font settings
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'font.size': FONT_SETTINGS['size']['tick'],
        
        # Axes settings
        'axes.titlesize': FONT_SETTINGS['size']['title'],
        'axes.labelsize': FONT_SETTINGS['size']['axis_label'],
        'axes.linewidth': 1.0,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#333333',
        'axes.spines.top': False,
        'axes.spines.right': False,
        
        # Tick settings
        'xtick.labelsize': FONT_SETTINGS['size']['tick'],
        'ytick.labelsize': FONT_SETTINGS['size']['tick'],
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        
        # Legend settings
        'legend.fontsize': FONT_SETTINGS['size']['legend'],
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '#CCCCCC',
        
        # Grid settings
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        
        # Figure settings
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })


def load_results(filepath):
    """Load test results from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_city_from_dataset(dataset_name):
    """Extract city name from dataset name like 'hangzhou_loc_30.283276_120.065850'."""
    if '_loc_' in dataset_name:
        return dataset_name.split('_loc_')[0].capitalize()
    return dataset_name


def aggregate_by_city(results):
    """Aggregate results by city."""
    city_results = {}
    for config_name, config_results in results.items():
        city_results[config_name] = {}
        for dataset_name, metrics in config_results.items():
            city = extract_city_from_dataset(dataset_name)
            if city not in city_results[config_name]:
                city_results[config_name][city] = {
                    'gaps': [],
                    'model_distances': [],
                    'optimal_distances': [],
                }
            city_results[config_name][city]['gaps'].extend(metrics['gaps'])
            city_results[config_name][city]['model_distances'].extend(metrics['model_distances'])
            city_results[config_name][city]['optimal_distances'].extend(metrics['optimal_distances'])
    
    # Calculate statistics
    for config_name in city_results:
        for city in city_results[config_name]:
            data = city_results[config_name][city]
            data['gap_mean'] = np.mean(data['gaps'])
            data['gap_std'] = np.std(data['gaps'])
            data['gap_median'] = np.median(data['gaps'])
            data['num_samples'] = len(data['gaps'])
    
    return city_results


def plot_city_comparison_bar(data, output_path, model_configs):
    """
    Create a grouped bar chart comparing models across cities.
    
    This is the main comparison figure showing performance by city.
    """
    setup_publication_style()
    
    results = data['results']
    city_results = aggregate_by_city(results)
    
    # Get config names and cities
    config_names = list(city_results.keys())
    cities = list(city_results[config_names[0]].keys())
    cities_sorted = sorted(cities)  # Sort alphabetically
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))
    
    n_cities = len(cities_sorted)
    n_models = len(config_names)
    bar_width = 0.35
    x = np.arange(n_cities)
    
    # Define model display names and colors
    model_display = {}
    colors = []
    for i, config_name in enumerate(config_names):
        if 'no_basemap' in config_name or 'baseline' in config_name:
            model_display[config_name] = 'Baseline (Point Only)'
            colors.append(COLORS['baseline'])
        else:
            model_display[config_name] = 'GIMF (Point + Road Network)'
            colors.append(COLORS['basemap'])
    
    # Plot bars
    for i, config_name in enumerate(config_names):
        gaps = [city_results[config_name][city]['gap_mean'] for city in cities_sorted]
        stds = [city_results[config_name][city]['gap_std'] for city in cities_sorted]
        
        offset = (i - n_models/2 + 0.5) * bar_width
        bars = ax.bar(x + offset, gaps, bar_width, 
                     label=model_display[config_name],
                     color=colors[i],
                     edgecolor='white',
                     linewidth=0.5,
                     yerr=stds,
                     capsize=3,
                     error_kw={'linewidth': 1, 'capthick': 1, 'ecolor': '#666666'})
    
    # Customize axes
    ax.set_xlabel('City', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_ylabel('Optimality Gap (%)', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_xticks(x)
    ax.set_xticklabels(cities_sorted, fontsize=FONT_SETTINGS['size']['tick'])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    
    # Add grid
    ax.yaxis.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Legend
    ax.legend(loc='upper right', frameon=True, framealpha=0.95,
             fontsize=FONT_SETTINGS['size']['legend'])
    
    # Set y-axis to start from 0
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_gap_distribution(data, output_path, model_configs):
    """
    Create violin plots showing the distribution of optimality gaps.
    """
    setup_publication_style()
    
    results = data['results']
    config_names = list(results.keys())
    
    # Collect all gaps for each model
    all_gaps = {}
    for config_name in config_names:
        all_gaps[config_name] = []
        for dataset_name, metrics in results[config_name].items():
            all_gaps[config_name].extend(metrics['gaps'])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Prepare data for violin plot
    positions = np.arange(len(config_names))
    violin_data = [np.array(all_gaps[config]) for config in config_names]
    
    # Define colors
    colors = []
    labels = []
    for config_name in config_names:
        if 'no_basemap' in config_name or 'baseline' in config_name:
            colors.append(COLORS['baseline'])
            labels.append('Baseline')
        else:
            colors.append(COLORS['basemap'])
            labels.append('GIMF')
    
    # Create violin plot
    parts = ax.violinplot(violin_data, positions=positions, 
                         showmeans=True, showmedians=True, showextrema=False)
    
    # Customize violin colors
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
        pc.set_edgecolor(colors[i])
    
    parts['cmeans'].set_color('#333333')
    parts['cmeans'].set_linewidth(2)
    parts['cmedians'].set_color('#666666')
    parts['cmedians'].set_linewidth(1.5)
    parts['cmedians'].set_linestyle('--')
    
    # Add box plots inside
    bp = ax.boxplot(violin_data, positions=positions, widths=0.15,
                   patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor('white')
        patch.set_alpha(0.8)
        patch.set_edgecolor(colors[i])
    for element in ['whiskers', 'caps']:
        for i, item in enumerate(bp[element]):
            item.set_color(colors[i // 2])
    for median in bp['medians']:
        median.set_color('#333333')
    
    # Customize axes
    ax.set_xlabel('Model', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_ylabel('Optimality Gap (%)', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=FONT_SETTINGS['size']['tick'])
    
    # Add grid
    ax.yaxis.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Add statistics annotation
    for i, (config_name, gaps) in enumerate(zip(config_names, violin_data)):
        mean_gap = np.mean(gaps)
        ax.annotate(f'μ={mean_gap:.2f}%', 
                   xy=(i, mean_gap), 
                   xytext=(i + 0.3, mean_gap + 1),
                   fontsize=FONT_SETTINGS['size']['annotation'],
                   ha='left', va='bottom',
                   arrowprops=dict(arrowstyle='-', color='#666666', lw=0.5))
    
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_improvement_heatmap(data, output_path, model_configs):
    """
    Create a heatmap showing improvement of GIMF over baseline for each location.
    """
    setup_publication_style()
    
    results = data['results']
    config_names = list(results.keys())
    
    # Find baseline and GIMF configs
    baseline_config = None
    gimf_config = None
    for config in config_names:
        if 'no_basemap' in config or 'baseline' in config:
            baseline_config = config
        else:
            gimf_config = config
    
    if not baseline_config or not gimf_config:
        print("Warning: Need both baseline and GIMF models for improvement heatmap")
        return
    
    # Calculate improvements by city and location
    city_results = aggregate_by_city(results)
    cities = sorted(city_results[baseline_config].keys())
    
    # Create improvement data
    improvements = []
    city_labels = []
    for city in cities:
        baseline_gap = city_results[baseline_config][city]['gap_mean']
        gimf_gap = city_results[gimf_config][city]['gap_mean']
        improvement = baseline_gap - gimf_gap  # Positive means GIMF is better
        improvements.append(improvement)
        city_labels.append(city)
    
    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    
    y_pos = np.arange(len(cities))
    colors_bar = [COLORS['basemap'] if imp > 0 else COLORS['baseline'] for imp in improvements]
    
    bars = ax.barh(y_pos, improvements, color=colors_bar, edgecolor='white', linewidth=0.5)
    
    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, improvements)):
        width = bar.get_width()
        label_x = width + 0.1 if width >= 0 else width - 0.1
        ha = 'left' if width >= 0 else 'right'
        ax.text(label_x, bar.get_y() + bar.get_height()/2,
               f'{imp:+.2f}%', va='center', ha=ha,
               fontsize=FONT_SETTINGS['size']['annotation'],
               color='#333333')
    
    # Add vertical line at 0
    ax.axvline(x=0, color='#666666', linestyle='-', linewidth=1)
    
    # Customize axes
    ax.set_yticks(y_pos)
    ax.set_yticklabels(city_labels, fontsize=FONT_SETTINGS['size']['tick'])
    ax.set_xlabel('Gap Reduction (Baseline - GIMF) [%]', 
                 fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_ylabel('City', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    
    # Add annotation
    ax.annotate('← Baseline Better | GIMF Better →', 
               xy=(0.5, -0.12), xycoords='axes fraction',
               ha='center', va='top',
               fontsize=FONT_SETTINGS['size']['annotation'],
               color='#666666')
    
    # Grid
    ax.xaxis.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_overall_summary(data, output_path, model_configs):
    """
    Create a summary figure with overall statistics.
    """
    setup_publication_style()
    
    results = data['results']
    config_names = list(results.keys())
    
    # Calculate overall statistics
    stats = {}
    for config_name in config_names:
        all_gaps = []
        for dataset_name, metrics in results[config_name].items():
            all_gaps.extend(metrics['gaps'])
        
        stats[config_name] = {
            'mean': np.mean(all_gaps),
            'std': np.std(all_gaps),
            'median': np.median(all_gaps),
            'min': np.min(all_gaps),
            'max': np.max(all_gaps),
            'q25': np.percentile(all_gaps, 25),
            'q75': np.percentile(all_gaps, 75),
        }
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Left: Bar chart with error bars
    ax1 = axes[0]
    x_pos = np.arange(len(config_names))
    means = [stats[c]['mean'] for c in config_names]
    stds = [stats[c]['std'] for c in config_names]
    
    colors = []
    labels = []
    for config_name in config_names:
        if 'no_basemap' in config_name or 'baseline' in config_name:
            colors.append(COLORS['baseline'])
            labels.append('Baseline')
        else:
            colors.append(COLORS['basemap'])
            labels.append('GIMF')
    
    bars = ax1.bar(x_pos, means, yerr=stds, capsize=5,
                   color=colors, edgecolor='white', linewidth=1,
                   error_kw={'linewidth': 1.5, 'capthick': 1.5, 'ecolor': '#333333'})
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3,
                f'{mean:.2f}%', ha='center', va='bottom',
                fontsize=FONT_SETTINGS['size']['annotation'], fontweight='bold')
    
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=FONT_SETTINGS['size']['tick'])
    ax1.set_ylabel('Average Optimality Gap (%)', 
                  fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax1.set_title('(a) Overall Performance', fontsize=FONT_SETTINGS['size']['title'])
    ax1.yaxis.grid(True, alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.set_ylim(bottom=0)
    
    # Right: Statistics table as text
    ax2 = axes[1]
    ax2.axis('off')
    
    # Create table data
    table_data = [['Metric'] + labels]
    metrics_to_show = [
        ('Mean Gap (%)', 'mean'),
        ('Std Dev (%)', 'std'),
        ('Median (%)', 'median'),
        ('Min (%)', 'min'),
        ('Max (%)', 'max'),
        ('25th Percentile (%)', 'q25'),
        ('75th Percentile (%)', 'q75'),
    ]
    
    for metric_name, key in metrics_to_show:
        row = [metric_name]
        for config_name in config_names:
            row.append(f'{stats[config_name][key]:.2f}')
        table_data.append(row)
    
    # Create table
    table = ax2.table(cellText=table_data[1:],
                     colLabels=table_data[0],
                     cellLoc='center',
                     loc='center',
                     colColours=['#E8E8E8'] * len(table_data[0]))
    
    table.auto_set_font_size(False)
    table.set_fontsize(FONT_SETTINGS['size']['tick'])
    table.scale(1.2, 1.5)
    
    # Style header row
    for i in range(len(table_data[0])):
        table[(0, i)].set_text_props(fontweight='bold')
        table[(0, i)].set_facecolor('#D0D0D0')
    
    ax2.set_title('(b) Detailed Statistics', fontsize=FONT_SETTINGS['size']['title'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Saved: {output_path}")


# ============================================================================
# Training Convergence Curve Visualization
# ============================================================================

def load_tensorboard_scalar(tb_dir, tag='Train/Score_Obj1'):
    """
    Load scalar data from tensorboard event files.
    
    Args:
        tb_dir: Path to tensorboard directory containing event files
        tag: Scalar tag to extract (default: 'Train/Score_Obj1')
    
    Returns:
        steps: numpy array of step numbers
        values: numpy array of scalar values
    """
    if not HAS_TENSORBOARD:
        raise ImportError("tensorboard package is required for training curve visualization")
    
    ea = EventAccumulator(str(tb_dir))
    ea.Reload()
    
    tags = ea.Tags()
    if tag not in tags.get('scalars', []):
        available = tags.get('scalars', [])
        raise ValueError(f"Tag '{tag}' not found. Available tags: {available}")
    
    scalars = ea.Scalars(tag)
    steps = np.array([s.step for s in scalars])
    values = np.array([s.value for s in scalars])
    
    return steps, values


def smooth_curve(values, weight=0.6):
    """
    Apply exponential moving average smoothing to curve.
    
    Args:
        values: numpy array of values
        weight: smoothing weight (0-1, higher = smoother)
    
    Returns:
        smoothed values
    """
    smoothed = np.zeros_like(values)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = weight * smoothed[i-1] + (1 - weight) * values[i]
    return smoothed


def plot_training_convergence(tb_dirs, labels=None, output_path=None, 
                               tag='Train/Score_Obj1', smooth_weight=0.85,
                               title=None, ylabel='Tour Length',
                               figsize=(5.5, 4), show_raw=True,
                               show_improvement=True):
    """
    Plot training convergence curves from tensorboard logs.
    Creates publication-quality figure suitable for top-tier conferences.
    
    Args:
        tb_dirs: List of tensorboard directory paths
        labels: List of labels for each curve (auto-generated if None)
        output_path: Path to save figure (default: figures/training_convergence.pdf)
        tag: Tensorboard scalar tag to plot
        smooth_weight: Smoothing weight for EMA (0-1)
        title: Figure title (optional)
        ylabel: Y-axis label
        figsize: Figure size tuple
        show_raw: Whether to show raw (unsmoothed) data as background
        show_improvement: Whether to show improvement annotation
    """
    setup_publication_style()
    
    # Update font settings for publication
    plt.rcParams.update({
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 11,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
    })
    
    # Define colors - professional, distinguishable colors
    # Use colorblind-friendly palette
    curve_colors = [
        '#D62728',  # Red - for baseline (more distinct)
        '#1F77B4',  # Blue - for GIMF
        '#2CA02C',  # Green
        '#FF7F0E',  # Orange
        '#9467BD',  # Purple
        '#17BECF',  # Cyan
    ]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Load and plot each curve
    all_data = []
    for i, tb_dir in enumerate(tb_dirs):
        steps, values = load_tensorboard_scalar(tb_dir, tag)
        
        # Auto-generate label if not provided
        if labels is None or i >= len(labels):
            # Extract meaningful name from directory path
            dir_name = Path(tb_dir).parent.name if Path(tb_dir).name == 'tensorboard' else Path(tb_dir).name
            if 'no_basemap' in dir_name:
                label = 'Baseline (Point Only)'
            elif 'ch2' in dir_name or 'basemap' in dir_name:
                label = 'GIMF (Point + Road Network)'
            else:
                label = f'Model {i+1}'
        else:
            label = labels[i]
        
        color = curve_colors[i % len(curve_colors)]
        
        # Store data
        all_data.append({
            'steps': steps,
            'values': values,
            'label': label,
            'color': color
        })
    
    # Sort by final value (better model last for visual clarity)
    all_data.sort(key=lambda x: x['values'][-1], reverse=True)
    
    # Plot curves
    for i, data in enumerate(all_data):
        steps = data['steps']
        values = data['values']
        label = data['label']
        color = data['color']
        
        # Smooth the curve
        smoothed = smooth_curve(values, smooth_weight)
        data['smoothed'] = smoothed  # Store for later use
        
        # Plot raw data as light background
        if show_raw:
            ax.plot(steps, values, color=color, alpha=0.12, linewidth=0.6)
        
        # Plot smoothed curve
        ax.plot(steps, smoothed, color=color, linewidth=2.2, 
                label=label, zorder=10-i)
        
        # Add final value annotation
        final_val = smoothed[-1]
        ax.annotate(f'{final_val:.3f}', 
                   xy=(steps[-1], final_val),
                   xytext=(6, 0),
                   textcoords='offset points',
                   fontsize=9,
                   fontweight='bold',
                   color=color,
                   va='center')
    
    # Add improvement annotation between curves if there are 2 curves
    if show_improvement and len(all_data) == 2:
        # Find the gap at the end
        final_epoch = min(all_data[0]['steps'][-1], all_data[1]['steps'][-1])
        final_idx_0 = np.where(all_data[0]['steps'] == final_epoch)[0][0]
        final_idx_1 = np.where(all_data[1]['steps'] == final_epoch)[0][0]
        
        val_0 = all_data[0]['smoothed'][final_idx_0]  # Baseline (worse)
        val_1 = all_data[1]['smoothed'][final_idx_1]  # GIMF (better)
        
        gap = val_0 - val_1
        gap_pct = (gap / val_0) * 100
        
        # Draw a double-headed arrow between the curves at epoch ~150
        mid_epoch = int(final_epoch * 0.75)
        mid_idx_0 = np.argmin(np.abs(all_data[0]['steps'] - mid_epoch))
        mid_idx_1 = np.argmin(np.abs(all_data[1]['steps'] - mid_epoch))
        
        y_top = all_data[0]['smoothed'][mid_idx_0]
        y_bottom = all_data[1]['smoothed'][mid_idx_1]
        
        # Add vertical line with annotation
        ax.annotate('', xy=(mid_epoch, y_bottom), xytext=(mid_epoch, y_top),
                   arrowprops=dict(arrowstyle='<->', color='#444444', 
                                 lw=1.2, shrinkA=2, shrinkB=2))
        
        # Add gap text
        mid_y = (y_top + y_bottom) / 2
        ax.annotate(f'Gap: {gap:.3f}\n({gap_pct:.1f}%)', 
                   xy=(mid_epoch, mid_y),
                   xytext=(10, 0),
                   textcoords='offset points',
                   fontsize=8,
                   color='#333333',
                   va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor='#CCCCCC', alpha=0.9))
    
    # Customize axes
    ax.set_xlabel('Epoch', fontsize=12, fontweight='medium')
    ax.set_ylabel(ylabel + r' $\downarrow$', fontsize=12, fontweight='medium')
    
    if title:
        ax.set_title(title, fontsize=13, fontweight='medium', pad=10)
    
    # Set axis limits
    ax.set_xlim(0, max(d['steps'][-1] for d in all_data) * 1.12)  # Extra space for annotation
    
    # Y-axis: set range with some padding
    all_values = np.concatenate([d['values'] for d in all_data])
    y_min, y_max = np.min(all_values), np.max(all_values)
    y_range = y_max - y_min
    ax.set_ylim(y_min - 0.03 * y_range, y_max + 0.05 * y_range)
    
    # Grid - subtle horizontal lines only
    ax.yaxis.grid(True, alpha=0.25, linestyle='-', linewidth=0.5)
    ax.xaxis.grid(True, alpha=0.12, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # X-axis ticks
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.xaxis.set_minor_locator(MultipleLocator(25))
    
    # Legend - professional styling, positioned at upper right
    legend = ax.legend(loc='upper right', 
                      frameon=True, 
                      framealpha=0.95,
                      edgecolor='#CCCCCC',
                      fontsize=9,
                      borderpad=0.6,
                      handlelength=2.0,
                      labelspacing=0.5)
    legend.get_frame().set_linewidth(0.5)
    
    plt.tight_layout()
    
    # Save figure
    if output_path is None:
        output_path = Path('figures') / 'training_convergence.pdf'
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save both PDF and PNG
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    
    # Also save PNG version
    png_path = output_path.with_suffix('.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"✓ Saved: {png_path}")
    
    plt.close()
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Training Convergence Summary")
    print("=" * 60)
    for data in all_data:
        smoothed = smooth_curve(data['values'], smooth_weight)
        print(f"\n{data['label']}:")
        print(f"  Initial: {data['values'][0]:.4f}")
        print(f"  Final:   {smoothed[-1]:.4f}")
        print(f"  Improvement: {data['values'][0] - smoothed[-1]:.4f} ({(data['values'][0] - smoothed[-1])/data['values'][0]*100:.2f}%)")


def plot_training_convergence_dual(tb_dirs, labels=None, output_path=None,
                                    tags=None, smooth_weight=0.85,
                                    figsize=(10, 4.5)):
    """
    Plot training convergence with dual y-axes or subplots for multiple metrics.
    Creates publication-quality figure with both Score and Loss curves.
    
    Args:
        tb_dirs: List of tensorboard directory paths
        labels: List of labels for each experiment
        output_path: Path to save figure
        tags: List of tags to plot (default: ['Train/Score_Obj1', 'Train/Loss'])
        smooth_weight: Smoothing weight for EMA
        figsize: Figure size tuple
    """
    setup_publication_style()
    
    if tags is None:
        tags = ['Train/Score_Obj1', 'Train/Loss']
    
    # Define colors
    curve_colors = [
        '#E15759',  # Coral red - for baseline
        '#4E79A7',  # Deep blue - for GIMF
    ]
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    tag_labels = {
        'Train/Score_Obj1': ('Tour Length', '(a) Tour Length'),
        'Train/Loss': ('Loss', '(b) Training Loss'),
    }
    
    for ax_idx, tag in enumerate(tags):
        ax = axes[ax_idx]
        
        for i, tb_dir in enumerate(tb_dirs):
            try:
                steps, values = load_tensorboard_scalar(tb_dir, tag)
            except ValueError:
                continue
            
            # Auto-generate label
            if labels is None or i >= len(labels):
                dir_name = Path(tb_dir).parent.name if Path(tb_dir).name == 'tensorboard' else Path(tb_dir).name
                if 'no_basemap' in dir_name:
                    label = 'Baseline'
                elif 'ch2' in dir_name or 'basemap' in dir_name:
                    label = 'GIMF'
                else:
                    label = f'Model {i+1}'
            else:
                label = labels[i]
            
            color = curve_colors[i % len(curve_colors)]
            
            # Smooth and plot
            smoothed = smooth_curve(values, smooth_weight)
            ax.plot(steps, values, color=color, alpha=0.15, linewidth=0.8)
            ax.plot(steps, smoothed, color=color, linewidth=2.0, label=label)
        
        # Customize axes
        ax.set_xlabel('Epoch', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
        ylabel, title = tag_labels.get(tag, (tag, tag))
        ax.set_ylabel(ylabel, fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
        ax.set_title(title, fontsize=FONT_SETTINGS['size']['title'], fontweight='medium')
        
        # Grid
        ax.yaxis.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Legend only on first subplot
        if ax_idx == 0:
            ax.legend(loc='upper right', frameon=True, framealpha=0.95,
                     fontsize=FONT_SETTINGS['size']['legend'])
    
    plt.tight_layout()
    
    # Save
    if output_path is None:
        output_path = Path('figures') / 'training_convergence_dual.pdf'
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    
    png_path = output_path.with_suffix('.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"✓ Saved: {png_path}")
    
    plt.close()


# ============================================================================
# Test Set Comparison Visualization
# ============================================================================

def plot_train_test_comparison(train_data, test_data, output_path):
    """
    Compare performance on training set vs test set (generalization analysis).
    """
    setup_publication_style()
    
    # Aggregate by model
    def get_overall_gap(data):
        results = data['results']
        stats = {}
        for config_name, config_results in results.items():
            all_gaps = []
            for metrics in config_results.values():
                all_gaps.extend(metrics['gaps'])
            stats[config_name] = np.mean(all_gaps)
        return stats
    
    train_stats = get_overall_gap(train_data)
    test_stats = get_overall_gap(test_data)
    
    config_names = list(train_stats.keys())
    
    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    
    x = np.arange(len(config_names))
    bar_width = 0.35
    
    # Determine labels and colors
    labels = []
    colors_model = []
    for config_name in config_names:
        if 'no_basemap' in config_name or 'baseline' in config_name:
            labels.append('Baseline')
            colors_model.append(COLORS['baseline'])
        else:
            labels.append('GIMF')
            colors_model.append(COLORS['basemap'])
    
    train_gaps = [train_stats[c] for c in config_names]
    test_gaps = [test_stats[c] for c in config_names]
    
    # Plot bars
    bars1 = ax.bar(x - bar_width/2, train_gaps, bar_width, 
                   label='Training Set', color=[c + '99' for c in colors_model],  # Lighter
                   edgecolor='white', linewidth=1)
    bars2 = ax.bar(x + bar_width/2, test_gaps, bar_width,
                   label='Test Set', color=colors_model,
                   edgecolor='white', linewidth=1)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.2,
                   f'{height:.2f}%', ha='center', va='bottom',
                   fontsize=FONT_SETTINGS['size']['annotation'])
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SETTINGS['size']['tick'])
    ax.set_ylabel('Average Optimality Gap (%)', 
                 fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.set_xlabel('Model', fontsize=FONT_SETTINGS['size']['axis_label'], fontweight='medium')
    ax.legend(loc='upper right', fontsize=FONT_SETTINGS['size']['legend'])
    
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    
    # Add title
    ax.set_title('Generalization: Training Set vs Test Set Performance', 
                fontsize=FONT_SETTINGS['size']['title'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Saved: {output_path}")


def generate_all_visualizations(input_file, output_dir):
    """Generate all visualization figures from a single results file."""
    data = load_results(input_file)
    model_configs = data.get('model_configs', {})
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get base name from input file
    base_name = Path(input_file).stem
    
    print(f"\nGenerating visualizations for: {input_file}")
    print(f"Output directory: {output_dir}")
    print("-" * 50)
    
    # Generate all plots
    plot_city_comparison_bar(data, output_dir / f"{base_name}_city_comparison.pdf", model_configs)
    plot_city_comparison_bar(data, output_dir / f"{base_name}_city_comparison.png", model_configs)
    
    plot_gap_distribution(data, output_dir / f"{base_name}_gap_distribution.pdf", model_configs)
    plot_gap_distribution(data, output_dir / f"{base_name}_gap_distribution.png", model_configs)
    
    plot_improvement_heatmap(data, output_dir / f"{base_name}_improvement.pdf", model_configs)
    plot_improvement_heatmap(data, output_dir / f"{base_name}_improvement.png", model_configs)
    
    plot_overall_summary(data, output_dir / f"{base_name}_summary.pdf", model_configs)
    plot_overall_summary(data, output_dir / f"{base_name}_summary.png", model_configs)
    
    print("-" * 50)
    print(f"✓ All visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-quality visualizations for MOTSP test results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate visualizations for a single results file
  python visualize_results.py --input test_results/results_test_20260119.json
  
  # Compare training and test set results
  python visualize_results.py --input results_train.json results_test.json --compare
  
  # Specify output directory
  python visualize_results.py --input results.json --output_dir figures/
  
  # Plot training convergence curves from tensorboard logs
  python visualize_results.py --training_curve \\
      --tb_dirs result/exp1/tensorboard result/exp2/tensorboard \\
      --labels "Baseline" "GIMF"
  
  # Plot training curves with custom settings
  python visualize_results.py --training_curve \\
      --tb_dirs result/baseline/tensorboard result/gimf/tensorboard \\
      --tag Train/Score_Obj1 --smooth 0.9 --output figures/convergence.pdf
        """
    )
    
    parser.add_argument('--input', type=str, nargs='+',
                        help='Path(s) to results JSON file(s)')
    parser.add_argument('--output_dir', type=str, default='figures',
                        help='Output directory for figures (default: figures)')
    parser.add_argument('--compare', action='store_true',
                        help='Compare training vs test results (requires 2 input files)')
    
    # Training curve arguments
    parser.add_argument('--training_curve', action='store_true',
                        help='Plot training convergence curves from tensorboard logs')
    parser.add_argument('--tb_dirs', type=str, nargs='+',
                        help='Paths to tensorboard directories')
    parser.add_argument('--labels', type=str, nargs='+',
                        help='Labels for each training curve')
    parser.add_argument('--tag', type=str, default='Train/Score_Obj1',
                        help='Tensorboard scalar tag to plot (default: Train/Score_Obj1)')
    parser.add_argument('--smooth', type=float, default=0.85,
                        help='Smoothing weight for EMA (0-1, default: 0.85)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for training curve figure')
    parser.add_argument('--dual', action='store_true',
                        help='Plot dual metrics (Score and Loss) in subplots')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Handle training curve visualization
    if args.training_curve:
        if not args.tb_dirs:
            print("Error: --tb_dirs required for --training_curve")
            return
        
        if not HAS_TENSORBOARD:
            print("Error: tensorboard package is required. Install with: pip install tensorboard")
            return
        
        output_path = args.output if args.output else output_dir / 'training_convergence.pdf'
        
        if args.dual:
            plot_training_convergence_dual(
                tb_dirs=args.tb_dirs,
                labels=args.labels,
                output_path=output_path,
                smooth_weight=args.smooth,
            )
        else:
            plot_training_convergence(
                tb_dirs=args.tb_dirs,
                labels=args.labels,
                output_path=output_path,
                tag=args.tag,
                smooth_weight=args.smooth,
            )
        return
    
    # Handle test results visualization
    if not args.input:
        print("Error: --input required for test results visualization")
        print("       Use --training_curve for training convergence plots")
        return
    
    if args.compare and len(args.input) == 2:
        # Load both files and create comparison
        data1 = load_results(args.input[0])
        data2 = load_results(args.input[1])
        
        # Determine which is train and which is test
        if 'train' in args.input[0].lower():
            train_data, test_data = data1, data2
        else:
            train_data, test_data = data2, data1
        
        plot_train_test_comparison(train_data, test_data, 
                                   output_dir / "train_test_comparison.pdf")
        plot_train_test_comparison(train_data, test_data,
                                   output_dir / "train_test_comparison.png")
        
        # Also generate individual visualizations
        for input_file in args.input:
            generate_all_visualizations(input_file, output_dir)
    else:
        # Generate visualizations for each input file
        for input_file in args.input:
            generate_all_visualizations(input_file, output_dir)


if __name__ == "__main__":
    main()
