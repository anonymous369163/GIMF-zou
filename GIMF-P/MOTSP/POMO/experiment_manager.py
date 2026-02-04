#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment Manager for ALBEF Edge Pretraining
Manages experiment tracking in Excel with the following format:
- Each row = one parameter
- Each column = one experiment
- Description column after Parameter column
- Performance metrics at the bottom

Supports automatic parameter extraction from bash scripts.
"""

import os
import re
import pandas as pd
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import argparse
import json


# Parameter definitions with descriptions and categories
# Note: This is a minimal set of core parameters. Additional parameters from
# bash scripts or args are automatically detected and categorized.
PARAM_DEFINITIONS = {
    # Training basics
    "distributed": {"desc": "Distributed training flag", "category": "Training"},
    "epochs": {"desc": "Total training epochs", "category": "Training"},
    "batch_size": {"desc": "Batch size per GPU", "category": "Training"},
    "lr": {"desc": "Learning rate", "category": "Training"},
    "weight_decay": {"desc": "Weight decay for optimizer", "category": "Training"},
    "clip_grad": {"desc": "Gradient clipping value", "category": "Training"},
    "seed": {"desc": "Random seed", "category": "Training"},
    
    # Image processing
    "img_size": {"desc": "Input image size (pixels)", "category": "Image Processing"},
    "roi_size": {"desc": "ROI window size per node", "category": "Image Processing"},
    "patch_size": {"desc": "Patch size for embedding", "category": "Image Processing"},
    "fmap_size": {"desc": "Feature map size", "category": "Image Processing"},
    "roi_grid_size": {"desc": "ROI sampling grid size (7=49 patches)", "category": "Image Processing"},
    
    # Loss weights
    "lambda_reg": {"desc": "Weight for regression loss", "category": "Loss Weights"},
    "lambda_cls": {"desc": "Weight for classification loss", "category": "Loss Weights"},
    "lambda_cons": {"desc": "Weight for consistency loss", "category": "Loss Weights"},
    
    # Dataset
    "dataset_root": {"desc": "Dataset root directory", "category": "Dataset"},
    "npz_suffix": {"desc": "NPZ file suffix", "category": "Dataset"},
    "problem_size": {"desc": "TSP problem size (number of nodes)", "category": "Dataset"},
    "regions": {"desc": "Training regions", "category": "Dataset"},
    "num_batches_per_epoch": {"desc": "Number of batches per epoch", "category": "Dataset"},
    
    # Validation and saving
    "val_interval": {"desc": "Validation interval (epochs)", "category": "Validation"},
    "val_batches": {"desc": "Number of validation batches", "category": "Validation"},
    "save_dir": {"desc": "Model save directory", "category": "Validation"},
}

# Performance metrics definitions (appear at the bottom)
PERFORMANCE_METRICS = {
    "best_val_loss": {"desc": "Best validation loss", "category": "Performance"},
    "best_epoch": {"desc": "Best epoch number", "category": "Performance"},
    "final_train_loss": {"desc": "Final training loss", "category": "Performance"},
    "training_time_hours": {"desc": "Total training time (hours)", "category": "Performance"},
    "status": {"desc": "Experiment status (running/completed/failed)", "category": "Performance"},
}

# Category order for organizing rows
CATEGORY_ORDER = [
    "Training", "Architecture", "Image Processing", "Feature Processing",
    "SatDINO", "Directional Head", "Loss Weights", "Ranking Loss",
    "FMoW", "Dataset", "Validation", "Performance"
]

EXCEL_PATH = os.path.join(os.path.dirname(__file__), "experiment_tracking.xlsx")


def parse_bash_script(script_path: str) -> dict:
    """
    Parse a bash script and extract command-line arguments.
    
    Supports formats:
    - --param value
    - --param=value
    - Multi-line commands with backslash continuation
    
    Args:
        script_path: Path to the bash script file
        
    Returns:
        Dictionary of parameter names (without --) to their values
    """
    if not os.path.exists(script_path):
        print(f"Warning: Script file not found: {script_path}")
        return {}
    
    with open(script_path, 'r') as f:
        content = f.read()
    
    # Remove comments (but preserve content in quotes)
    lines = content.split('\n')
    clean_lines = []
    for line in lines:
        # Skip pure comment lines
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        # Remove inline comments (but be careful with # in strings)
        # Simple approach: remove # that's not inside quotes
        clean_lines.append(line)
    
    content = '\n'.join(clean_lines)
    
    # Join lines with backslash continuation
    content = re.sub(r'\\\s*\n\s*', ' ', content)
    
    params = {}
    
    # Pattern 1: --param=value
    pattern1 = r'--([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([^\s\\]+)'
    for match in re.finditer(pattern1, content):
        param_name = match.group(1)
        value = match.group(2).strip('"\'')
        params[param_name] = _parse_value(value)
    
    # Pattern 2: --param value (value can be quoted or unquoted)
    # This pattern handles: --param value, --param "value", --param 'value'
    pattern2 = r'--([a-zA-Z_][a-zA-Z0-9_]*)\s+(?!--)([^\s\\-][^\s\\]*|"[^"]*"|\'[^\']*\')'
    for match in re.finditer(pattern2, content):
        param_name = match.group(1)
        value = match.group(2).strip('"\'')
        params[param_name] = _parse_value(value)
    
    # Filter out torchrun/launcher parameters and shell variables
    excluded_params = {
        'nproc_per_node', 'master_port', 'master_addr', 'nnodes', 
        'node_rank', 'rdzv_backend', 'rdzv_endpoint', 'rdzv_id'
    }
    
    filtered_params = {}
    for key, value in params.items():
        # Skip excluded params
        if key in excluded_params:
            continue
        # Skip values that are shell variables (contain $)
        if isinstance(value, str) and '$' in value:
            continue
        filtered_params[key] = value
    
    return filtered_params


def _parse_value(value_str: str):
    """
    Parse a string value and convert to appropriate type.
    
    Handles:
    - Integers: "123" -> 123
    - Floats: "1.5", "1e-4" -> float
    - Booleans: "true"/"false"/"1"/"0" -> bool (for flag-like values)
    - Strings: everything else
    """
    value_str = str(value_str).strip()
    
    # Try integer
    try:
        if '.' not in value_str and 'e' not in value_str.lower():
            return int(value_str)
    except ValueError:
        pass
    
    # Try float (including scientific notation)
    try:
        return float(value_str)
    except ValueError:
        pass
    
    # Return as string
    return value_str


def categorize_param(param_name: str) -> str:
    """
    Automatically categorize a parameter based on its name.
    
    Returns a category string for organizing parameters in the Excel.
    """
    param_lower = param_name.lower()
    
    # Training basics
    if param_lower in ['epochs', 'batch_size', 'lr', 'learning_rate', 'weight_decay', 
                       'clip_grad', 'seed', 'distributed', 'local_rank', 'debug', 'gpu']:
        return "Training"
    
    # Directional head (check before Architecture to properly categorize use_directional_head)
    if 'directional' in param_lower:
        return "Directional Head"
    
    # SatDINO specific (check before Architecture)
    if 'satdino' in param_lower:
        return "SatDINO"
    
    # FMoW specific (check before Dataset to catch fmow_batch_size etc)
    if 'fmow' in param_lower:
        return "FMoW"
    
    # Architecture
    if any(x in param_lower for x in ['layers', 'heads', 'dim', 'hidden', 'embed', 
                                       'attn', 'attention', 'dropout', 'model_type',
                                       'num_bins', 'topk']):
        return "Architecture"
    
    # Ranking/Pairwise loss specific (check before Loss Weights)
    if any(x in param_lower for x in ['ranking', 'pairwise', 'margin', 'temperature', 'epsilon', 'delta']):
        return "Ranking Loss"
    
    # Loss weights and functions
    if any(x in param_lower for x in ['lambda', 'loss', 'weight']) and param_lower != 'weight_decay':
        return "Loss Weights"
    
    # Image/ROI processing
    if any(x in param_lower for x in ['img', 'image', 'roi', 'patch', 'fmap']):
        return "Image Processing"
    
    # Contrastive learning
    if any(x in param_lower for x in ['contrastive', 'cons', 'itc', 'tau']):
        return "Contrastive"
    
    # Memory related
    if 'mem' in param_lower:
        return "Memory"
    
    # Feature processing
    if any(x in param_lower for x in ['feature', 'instance_norm']):
        return "Feature Processing"
    
    # Validation and saving (check before Dataset)
    if any(x in param_lower for x in ['val_interval', 'val_batches', 'val_seen', 'save_dir']):
        return "Validation"
    
    # Dataset
    if any(x in param_lower for x in ['dataset', 'root', 'regions', 'npz', 'problem_size', 
                                       'batches', 'samples', 'maps', 'size', 'edges']):
        return "Dataset"
    
    # Default
    return "Other"


# Extended category order (includes auto-detected categories)
EXTENDED_CATEGORY_ORDER = [
    "Training", "Architecture", "Image Processing", "Feature Processing",
    "SatDINO", "Directional Head", "Graph",
    "Loss Weights", "Ranking Loss", "Contrastive", "Memory",
    "FMoW", "Dataset", "Validation",
    "Other", "Performance"
]


def get_ordered_params():
    """Get parameters ordered by category."""
    # Combine params and metrics
    all_items = {**PARAM_DEFINITIONS, **PERFORMANCE_METRICS}
    
    ordered = []
    for category in CATEGORY_ORDER:
        for param, info in all_items.items():
            if info["category"] == category:
                ordered.append(param)
    return ordered


def create_new_excel():
    """Create a new experiment tracking Excel file."""
    ordered_params = get_ordered_params()
    all_items = {**PARAM_DEFINITIONS, **PERFORMANCE_METRICS}
    
    data = {
        "Parameter": ordered_params,
        "Description": [all_items[p]["desc"] for p in ordered_params],
    }
    
    df = pd.DataFrame(data)
    
    with pd.ExcelWriter(EXCEL_PATH, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Experiments', index=False)
        
        # Format the worksheet
        ws = writer.sheets['Experiments']
        _format_worksheet(ws, df)
    
    print(f"Created new experiment tracking file: {EXCEL_PATH}")
    return df


def _format_worksheet(ws, df):
    """Apply formatting to worksheet."""
    # Header style
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    
    # Category colors
    category_colors = {
        "Training": "E2EFDA",
        "Architecture": "FFF2CC",
        "Graph": "DEEBF7",
        "Image Processing": "FCE4D6",
        "Contrastive": "E2F0D9",
        "Contrastive Sampling": "D9EAD3",
        "Memory Curriculum": "F4CCCC",
        "Memory Loss": "EAD1DC",
        "Loss Weights": "D0E0E3",
        "Dataset": "CFE2F3",
        "Validation": "FFF2CC",
        "Performance": "D5A6BD",
    }
    
    # Format header row
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')
    
    # Format data rows with category colors
    all_items = {**PARAM_DEFINITIONS, **PERFORMANCE_METRICS}
    ordered_params = get_ordered_params()
    
    for row_idx, param in enumerate(ordered_params, start=2):
        category = all_items[param]["category"]
        color = category_colors.get(category, "FFFFFF")
        fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
        
        # Apply to first two columns (Parameter and Description)
        ws.cell(row=row_idx, column=1).fill = fill
        ws.cell(row=row_idx, column=2).fill = fill
    
    # Adjust column widths
    ws.column_dimensions['A'].width = 25
    ws.column_dimensions['B'].width = 45
    
    # Add borders
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=ws.max_column):
        for cell in row:
            cell.border = thin_border


def add_experiment(run_id: str, config: dict, notes: str = "", script_path: str = None):
    """
    Add a new experiment column to the Excel file.
    
    Args:
        run_id: TensorBoard run ID (e.g., "20260129_163312")
        config: Dictionary of configuration parameters
        notes: Optional notes for this experiment
        script_path: Optional path to bash script for automatic parameter extraction
    """
    # If script_path provided, extract parameters from bash script
    if script_path:
        script_params = parse_bash_script(script_path)
        # Merge: config takes precedence over script_params
        merged_config = {**script_params, **config}
        config = merged_config
    
    # Create Excel if it doesn't exist
    if not os.path.exists(EXCEL_PATH):
        create_new_excel()
    
    # Load existing workbook
    wb = load_workbook(EXCEL_PATH)
    ws = wb.active
    
    # Get current parameters from Excel
    existing_params = []
    for row in range(2, ws.max_row + 1):
        param_name = ws.cell(row=row, column=1).value
        if param_name:
            existing_params.append(param_name)
    
    # Find new parameters that need to be added
    all_known_params = set(PARAM_DEFINITIONS.keys()) | set(PERFORMANCE_METRICS.keys())
    new_params = []
    for param in config.keys():
        if param not in existing_params and param not in all_known_params:
            new_params.append(param)
    
    # Add new parameter rows if needed
    if new_params:
        _add_new_param_rows(ws, wb, new_params, existing_params)
        # Refresh existing_params after adding
        existing_params = []
        for row in range(2, ws.max_row + 1):
            param_name = ws.cell(row=row, column=1).value
            if param_name:
                existing_params.append(param_name)
    
    # Find the next available column
    next_col = ws.max_column + 1
    
    # Column header with run_id
    col_header = f"Exp_{run_id}"
    ws.cell(row=1, column=next_col, value=col_header)
    
    # Header style
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    ws.cell(row=1, column=next_col).fill = header_fill
    ws.cell(row=1, column=next_col).font = header_font
    ws.cell(row=1, column=next_col).alignment = Alignment(horizontal='center')
    
    # Build param->row mapping
    param_to_row = {}
    for row in range(2, ws.max_row + 1):
        param_name = ws.cell(row=row, column=1).value
        if param_name:
            param_to_row[param_name] = row
    
    # Category colors (extended)
    category_colors = {
        "Training": "E2EFDA",
        "Architecture": "FFF2CC",
        "Graph": "DEEBF7",
        "Image Processing": "FCE4D6",
        "Feature Processing": "FBE5D6",
        "Contrastive": "E2F0D9",
        "Contrastive Sampling": "D9EAD3",
        "Memory Curriculum": "F4CCCC",
        "Memory Loss": "EAD1DC",
        "Memory": "F4CCCC",
        "Loss Weights": "D0E0E3",
        "Ranking Loss": "C9DAF8",
        "Dataset": "CFE2F3",
        "Validation": "FFF2CC",
        "Performance": "D5A6BD",
        "SatDINO": "D9D2E9",
        "FMoW": "B6D7A8",
        "Directional Head": "FFD966",
        "Other": "F3F3F3",
    }
    
    # Fill in parameter values
    all_items = {**PARAM_DEFINITIONS, **PERFORMANCE_METRICS}
    
    for row_idx in range(2, ws.max_row + 1):
        param = ws.cell(row=row_idx, column=1).value
        if not param:
            continue
            
        value = config.get(param, "")
        
        # Special handling for performance metrics - mark as "running" initially
        if param == "status":
            value = "running"
        elif param in PERFORMANCE_METRICS:
            value = ""  # Performance metrics filled in later
        
        ws.cell(row=row_idx, column=next_col, value=value)
        
        # Get category for coloring
        if param in all_items:
            category = all_items[param]["category"]
        else:
            category = categorize_param(param)
        
        color = category_colors.get(category, "FFFFFF")
        fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
        ws.cell(row=row_idx, column=next_col).fill = fill
        
        # Add border
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        ws.cell(row=row_idx, column=next_col).border = thin_border
    
    # Adjust column width
    ws.column_dimensions[ws.cell(row=1, column=next_col).column_letter].width = 18
    
    wb.save(EXCEL_PATH)
    print(f"Added experiment {col_header} to {EXCEL_PATH}")
    
    return col_header


def _add_new_param_rows(ws, wb, new_params: list, existing_params: list):
    """
    Add new parameter rows to the worksheet.
    
    New parameters are inserted before the Performance section,
    grouped by their auto-detected category.
    """
    # Find where Performance section starts
    performance_start_row = None
    for row in range(2, ws.max_row + 1):
        param = ws.cell(row=row, column=1).value
        if param in PERFORMANCE_METRICS:
            performance_start_row = row
            break
    
    if performance_start_row is None:
        # No performance section, append at end
        insert_row = ws.max_row + 1
    else:
        insert_row = performance_start_row
    
    # Category colors
    category_colors = {
        "Training": "E2EFDA",
        "Architecture": "FFF2CC",
        "Graph": "DEEBF7",
        "Image Processing": "FCE4D6",
        "Feature Processing": "FBE5D6",
        "Contrastive": "E2F0D9",
        "Memory": "F4CCCC",
        "Loss Weights": "D0E0E3",
        "Ranking Loss": "C9DAF8",
        "Dataset": "CFE2F3",
        "Validation": "FFF2CC",
        "SatDINO": "D9D2E9",
        "FMoW": "B6D7A8",
        "Directional Head": "FFD966",
        "Other": "F3F3F3",
    }
    
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    
    # Group new params by category and sort
    params_by_category = {}
    for param in new_params:
        category = categorize_param(param)
        if category not in params_by_category:
            params_by_category[category] = []
        params_by_category[category].append(param)
    
    # Insert rows for each category
    rows_inserted = 0
    for category in EXTENDED_CATEGORY_ORDER:
        if category in params_by_category:
            for param in sorted(params_by_category[category]):
                # Insert a new row
                ws.insert_rows(insert_row + rows_inserted)
                
                # Set parameter name
                cell_param = ws.cell(row=insert_row + rows_inserted, column=1, value=param)
                
                # Set auto-generated description
                desc = f"Auto-detected: {category}"
                cell_desc = ws.cell(row=insert_row + rows_inserted, column=2, value=desc)
                
                # Apply styling
                color = category_colors.get(category, "F3F3F3")
                fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
                cell_param.fill = fill
                cell_desc.fill = fill
                cell_param.border = thin_border
                cell_desc.border = thin_border
                
                rows_inserted += 1
    
    print(f"Added {rows_inserted} new parameter rows to Excel")


def update_experiment_metrics(run_id: str, metrics: dict):
    """
    Update performance metrics for an experiment.
    
    Args:
        run_id: TensorBoard run ID (e.g., "20260129_163312")
        metrics: Dictionary of performance metrics
    """
    if not os.path.exists(EXCEL_PATH):
        print(f"Warning: Excel file {EXCEL_PATH} not found")
        return
    
    wb = load_workbook(EXCEL_PATH)
    ws = wb.active
    
    # Find the column with this run_id
    col_header = f"Exp_{run_id}"
    target_col = None
    
    for col in range(3, ws.max_column + 1):  # Start from column 3 (after Parameter, Description)
        if ws.cell(row=1, column=col).value == col_header:
            target_col = col
            break
    
    if target_col is None:
        print(f"Warning: Experiment {col_header} not found in Excel")
        return
    
    # Update metrics
    ordered_params = get_ordered_params()
    for row_idx, param in enumerate(ordered_params, start=2):
        if param in metrics:
            ws.cell(row=row_idx, column=target_col, value=metrics[param])
    
    wb.save(EXCEL_PATH)
    print(f"Updated metrics for {col_header} in {EXCEL_PATH}")


def get_experiment_column(run_id: str):
    """Get the column index for an experiment."""
    if not os.path.exists(EXCEL_PATH):
        return None
    
    wb = load_workbook(EXCEL_PATH, read_only=True)
    ws = wb.active
    
    col_header = f"Exp_{run_id}"
    for col in range(3, ws.max_column + 1):
        if ws.cell(row=1, column=col).value == col_header:
            return col
    return None


def list_experiments():
    """List all experiments in the Excel file."""
    if not os.path.exists(EXCEL_PATH):
        print("No experiment tracking file found.")
        return []
    
    wb = load_workbook(EXCEL_PATH, read_only=True)
    ws = wb.active
    
    experiments = []
    for col in range(3, ws.max_column + 1):
        exp_name = ws.cell(row=1, column=col).value
        if exp_name:
            experiments.append(exp_name)
    
    print(f"Found {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp}")
    
    return experiments


def main():
    parser = argparse.ArgumentParser(description="Experiment Manager")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Create new Excel
    create_parser = subparsers.add_parser("create", help="Create new experiment tracking file")
    
    # Add experiment
    add_parser = subparsers.add_parser("add", help="Add a new experiment")
    add_parser.add_argument("--run_id", required=True, help="TensorBoard run ID")
    add_parser.add_argument("--config", required=True, help="JSON config file or JSON string")
    add_parser.add_argument("--notes", default="", help="Notes for this experiment")
    
    # Update metrics
    update_parser = subparsers.add_parser("update", help="Update experiment metrics")
    update_parser.add_argument("--run_id", required=True, help="TensorBoard run ID")
    update_parser.add_argument("--metrics", required=True, help="JSON metrics string")
    
    # List experiments
    list_parser = subparsers.add_parser("list", help="List all experiments")
    
    args = parser.parse_args()
    
    if args.command == "create":
        create_new_excel()
    elif args.command == "add":
        # Parse config
        if os.path.exists(args.config):
            with open(args.config, 'r') as f:
                config = json.load(f)
        else:
            config = json.loads(args.config)
        add_experiment(args.run_id, config, args.notes)
    elif args.command == "update":
        metrics = json.loads(args.metrics)
        update_experiment_metrics(args.run_id, metrics)
    elif args.command == "list":
        list_experiments()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
