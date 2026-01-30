#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment Manager for ALBEF Edge Pretraining
Manages experiment tracking in Excel with the following format:
- Each row = one parameter
- Each column = one experiment
- Description column after Parameter column
- Performance metrics at the bottom
"""

import os
import pandas as pd
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import argparse
import json


# Parameter definitions with descriptions and categories
PARAM_DEFINITIONS = {
    # Training basics
    "distributed": {"desc": "Distributed training flag", "category": "Training"},
    "epochs": {"desc": "Total training epochs", "category": "Training"},
    "batch_size": {"desc": "Batch size per GPU", "category": "Training"},
    "lr": {"desc": "Learning rate", "category": "Training"},
    "weight_decay": {"desc": "Weight decay for optimizer", "category": "Training"},
    "clip_grad": {"desc": "Gradient clipping value", "category": "Training"},
    
    # Graph structure
    "graph_k": {"desc": "K neighbors for KNN graph", "category": "Graph"},
    "itc_tau": {"desc": "Temperature for ITC loss", "category": "Contrastive"},
    
    # Memory curriculum
    "mem_p_start": {"desc": "Memory curriculum start probability", "category": "Memory Curriculum"},
    "mem_p_end": {"desc": "Memory curriculum end probability", "category": "Memory Curriculum"},
    "mem_final_ratio": {"desc": "Final ratio for memory curriculum", "category": "Memory Curriculum"},
    "mem_warmup_epochs": {"desc": "Warmup epochs for memory curriculum", "category": "Memory Curriculum"},
    "mem_bins": {"desc": "Number of bins for memory prediction", "category": "Memory Curriculum"},
    
    # Loss weights
    "lambda_itc": {"desc": "Weight for ITC loss", "category": "Loss Weights"},
    "lambda_mem": {"desc": "Weight for memory loss", "category": "Loss Weights"},
    
    # Model architecture
    "fusion_layers": {"desc": "Number of fusion transformer layers", "category": "Architecture"},
    "fusion_heads": {"desc": "Number of attention heads in fusion", "category": "Architecture"},
    "pure_img_layers": {"desc": "Number of pure image encoder layers", "category": "Architecture"},
    
    # Image processing
    "img_size": {"desc": "Input image size (pixels)", "category": "Image Processing"},
    "basemap_roi_k": {"desc": "ROI kernel size for basemap", "category": "Image Processing"},
    "basemap_roi_embed": {"desc": "ROI embedding method (cnn/linear)", "category": "Image Processing"},
    "basemap_roi_cnn_hidden": {"desc": "CNN hidden dimension for ROI embed", "category": "Image Processing"},
    "basemap_roi_cnn_pool_size": {"desc": "Pool size for ROI CNN", "category": "Image Processing"},
    
    # Contrastive sampling
    "k_near": {"desc": "Number of near neighbors for sampling", "category": "Contrastive Sampling"},
    "k_far": {"desc": "Number of far neighbors for sampling", "category": "Contrastive Sampling"},
    "k_hard": {"desc": "Number of hard negatives for sampling", "category": "Contrastive Sampling"},
    
    # Memory classification/ranking
    "use_mem_reg": {"desc": "Use memory regression", "category": "Memory Loss"},
    "use_mem_cls": {"desc": "Use memory classification", "category": "Memory Loss"},
    "lambda_mem_cls": {"desc": "Weight for memory classification loss", "category": "Memory Loss"},
    "use_mem_ranking": {"desc": "Use memory ranking loss", "category": "Memory Loss"},
    "lambda_mem_ranking": {"desc": "Weight for memory ranking loss", "category": "Memory Loss"},
    "ranking_margin": {"desc": "Margin for ranking loss", "category": "Memory Loss"},
    "ranking_pairs": {"desc": "Number of ranking pairs", "category": "Memory Loss"},
    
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
    "best_val_itc_loss": {"desc": "Best validation ITC loss", "category": "Performance"},
    "best_val_mem_loss": {"desc": "Best validation MEM loss", "category": "Performance"},
    "best_val_mem_rank_acc": {"desc": "Best validation MEM ranking accuracy", "category": "Performance"},
    "best_epoch": {"desc": "Best epoch number", "category": "Performance"},
    "final_train_loss": {"desc": "Final training loss", "category": "Performance"},
    "final_train_mem_rank_acc": {"desc": "Final training MEM ranking accuracy", "category": "Performance"},
    "training_time_hours": {"desc": "Total training time (hours)", "category": "Performance"},
    "status": {"desc": "Experiment status (running/completed/failed)", "category": "Performance"},
}

# Category order for organizing rows
CATEGORY_ORDER = [
    "Training", "Architecture", "Graph", "Image Processing",
    "Contrastive", "Contrastive Sampling", "Memory Curriculum",
    "Memory Loss", "Loss Weights", "Dataset", "Validation",
    "Performance"
]

EXCEL_PATH = os.path.join(os.path.dirname(__file__), "experiment_tracking.xlsx")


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


def add_experiment(run_id: str, config: dict, notes: str = ""):
    """
    Add a new experiment column to the Excel file.
    
    Args:
        run_id: TensorBoard run ID (e.g., "20260129_163312")
        config: Dictionary of configuration parameters
        notes: Optional notes for this experiment
    """
    # Create Excel if it doesn't exist
    if not os.path.exists(EXCEL_PATH):
        create_new_excel()
    
    # Load existing workbook
    wb = load_workbook(EXCEL_PATH)
    ws = wb.active
    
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
    
    # Fill in parameter values
    ordered_params = get_ordered_params()
    all_items = {**PARAM_DEFINITIONS, **PERFORMANCE_METRICS}
    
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
    
    for row_idx, param in enumerate(ordered_params, start=2):
        value = config.get(param, "")
        
        # Special handling for performance metrics - mark as "running" initially
        if param == "status":
            value = "running"
        elif param in PERFORMANCE_METRICS:
            value = ""  # Performance metrics filled in later
        
        ws.cell(row=row_idx, column=next_col, value=value)
        
        # Apply category color
        category = all_items[param]["category"]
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
