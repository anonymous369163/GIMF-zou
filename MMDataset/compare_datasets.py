#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dataset Comparison Tool

Compare two dataset directories to find differences in:
1. Directory structure (missing/extra folders)
2. File structure (missing/extra files)
3. File content (for .npz, .npy, .tif, .png files)

Usage:
    python compare_datasets.py --dir1 <path1> --dir2 <path2> [--output report.txt]
"""

import os
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from datetime import datetime


def get_file_hash(filepath, chunk_size=8192):
    """Calculate MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        return f"ERROR: {e}"


def get_relative_paths(root_dir):
    """Get all relative file paths in a directory."""
    paths = set()
    root = Path(root_dir)
    for filepath in root.rglob('*'):
        if filepath.is_file():
            paths.add(str(filepath.relative_to(root)))
    return paths


def get_directory_structure(root_dir):
    """Get all relative directory paths in a directory."""
    paths = set()
    root = Path(root_dir)
    for dirpath in root.rglob('*'):
        if dirpath.is_dir():
            paths.add(str(dirpath.relative_to(root)))
    return paths


def compare_npz_files(file1, file2):
    """Compare two .npz files in detail."""
    differences = []
    try:
        data1 = np.load(file1, allow_pickle=True)
        data2 = np.load(file2, allow_pickle=True)
        
        keys1 = set(data1.keys())
        keys2 = set(data2.keys())
        
        # Check for missing keys
        only_in_1 = keys1 - keys2
        only_in_2 = keys2 - keys1
        
        if only_in_1:
            differences.append(f"  Keys only in file1: {only_in_1}")
        if only_in_2:
            differences.append(f"  Keys only in file2: {only_in_2}")
        
        # Compare common keys
        common_keys = keys1 & keys2
        for key in sorted(common_keys):
            arr1 = data1[key]
            arr2 = data2[key]
            
            # Check shape
            if hasattr(arr1, 'shape') and hasattr(arr2, 'shape'):
                if arr1.shape != arr2.shape:
                    differences.append(f"  Key '{key}': shape mismatch - {arr1.shape} vs {arr2.shape}")
                else:
                    # Handle different dtypes
                    if arr1.dtype == np.object_ or arr2.dtype == np.object_:
                        # Object arrays (strings, etc.)
                        if not np.array_equal(arr1, arr2):
                            differences.append(f"  Key '{key}': values differ (object dtype)")
                    elif np.issubdtype(arr1.dtype, np.number) and np.issubdtype(arr2.dtype, np.number):
                        # Numeric arrays
                        if not np.allclose(arr1, arr2, rtol=1e-5, atol=1e-8, equal_nan=True):
                            diff = np.abs(arr1.astype(np.float64) - arr2.astype(np.float64))
                            max_diff = np.max(diff)
                            mean_diff = np.mean(diff)
                            differences.append(f"  Key '{key}': values differ - max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
                    elif arr1.dtype == np.bool_ or arr2.dtype == np.bool_:
                        # Boolean arrays
                        if not np.array_equal(arr1, arr2):
                            n_diff = np.sum(arr1 != arr2)
                            differences.append(f"  Key '{key}': {n_diff} boolean values differ")
                    else:
                        # Other types
                        if not np.array_equal(arr1, arr2):
                            differences.append(f"  Key '{key}': values differ (dtype={arr1.dtype})")
            else:
                if not np.array_equal(arr1, arr2):
                    differences.append(f"  Key '{key}': values differ (non-array)")
        
        data1.close()
        data2.close()
        
    except Exception as e:
        differences.append(f"  Error comparing files: {e}")
    
    return differences


def compare_npy_files(file1, file2):
    """Compare two .npy files in detail."""
    differences = []
    try:
        arr1 = np.load(file1, allow_pickle=True)
        arr2 = np.load(file2, allow_pickle=True)
        
        # Check shape
        if hasattr(arr1, 'shape') and hasattr(arr2, 'shape'):
            if arr1.shape != arr2.shape:
                differences.append(f"  Shape mismatch: {arr1.shape} vs {arr2.shape}")
            elif not np.allclose(arr1, arr2, rtol=1e-5, atol=1e-8, equal_nan=True):
                diff = np.abs(arr1 - arr2)
                max_diff = np.max(diff)
                mean_diff = np.mean(diff)
                differences.append(f"  Values differ: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
        else:
            if not np.array_equal(arr1, arr2):
                differences.append(f"  Values differ (non-numeric or object array)")
                
    except Exception as e:
        differences.append(f"  Error comparing files: {e}")
    
    return differences


def format_size(size_bytes):
    """Format file size in human readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def compare_datasets(dir1, dir2, output_file=None, compare_content=True):
    """
    Compare two dataset directories.
    
    Args:
        dir1: Path to first dataset directory
        dir2: Path to second dataset directory
        output_file: Optional path to save the report
        compare_content: Whether to compare file contents (slower but more thorough)
    
    Returns:
        dict with comparison results
    """
    results = {
        'dir1': dir1,
        'dir2': dir2,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'summary': {},
        'details': []
    }
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("Dataset Comparison Report")
    report_lines.append("=" * 80)
    report_lines.append(f"Directory 1: {dir1}")
    report_lines.append(f"Directory 2: {dir2}")
    report_lines.append(f"Timestamp: {results['timestamp']}")
    report_lines.append("")
    
    # Get file and directory structures
    print("Scanning directory 1...")
    files1 = get_relative_paths(dir1)
    dirs1 = get_directory_structure(dir1)
    
    print("Scanning directory 2...")
    files2 = get_relative_paths(dir2)
    dirs2 = get_directory_structure(dir2)
    
    # Compare directory structure
    report_lines.append("-" * 80)
    report_lines.append("DIRECTORY STRUCTURE COMPARISON")
    report_lines.append("-" * 80)
    
    only_in_dir1_dirs = sorted(dirs1 - dirs2)
    only_in_dir2_dirs = sorted(dirs2 - dirs1)
    common_dirs = sorted(dirs1 & dirs2)
    
    results['summary']['dirs_only_in_dir1'] = len(only_in_dir1_dirs)
    results['summary']['dirs_only_in_dir2'] = len(only_in_dir2_dirs)
    results['summary']['common_dirs'] = len(common_dirs)
    
    report_lines.append(f"\nDirectories only in dir1 ({len(only_in_dir1_dirs)}):")
    for d in only_in_dir1_dirs[:20]:  # Limit output
        report_lines.append(f"  + {d}")
    if len(only_in_dir1_dirs) > 20:
        report_lines.append(f"  ... and {len(only_in_dir1_dirs) - 20} more")
    
    report_lines.append(f"\nDirectories only in dir2 ({len(only_in_dir2_dirs)}):")
    for d in only_in_dir2_dirs[:20]:
        report_lines.append(f"  + {d}")
    if len(only_in_dir2_dirs) > 20:
        report_lines.append(f"  ... and {len(only_in_dir2_dirs) - 20} more")
    
    report_lines.append(f"\nCommon directories: {len(common_dirs)}")
    
    # Compare file structure
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("FILE STRUCTURE COMPARISON")
    report_lines.append("-" * 80)
    
    only_in_dir1_files = sorted(files1 - files2)
    only_in_dir2_files = sorted(files2 - files1)
    common_files = sorted(files1 & files2)
    
    results['summary']['files_only_in_dir1'] = len(only_in_dir1_files)
    results['summary']['files_only_in_dir2'] = len(only_in_dir2_files)
    results['summary']['common_files'] = len(common_files)
    
    # Group files by type
    def group_by_extension(files):
        groups = defaultdict(list)
        for f in files:
            ext = Path(f).suffix.lower()
            groups[ext].append(f)
        return groups
    
    report_lines.append(f"\nFiles only in dir1 ({len(only_in_dir1_files)}):")
    groups1 = group_by_extension(only_in_dir1_files)
    for ext, files in sorted(groups1.items()):
        report_lines.append(f"\n  [{ext or 'no extension'}] ({len(files)} files):")
        for f in files[:10]:
            size = os.path.getsize(os.path.join(dir1, f))
            report_lines.append(f"    + {f} ({format_size(size)})")
        if len(files) > 10:
            report_lines.append(f"    ... and {len(files) - 10} more")
    
    report_lines.append(f"\nFiles only in dir2 ({len(only_in_dir2_files)}):")
    groups2 = group_by_extension(only_in_dir2_files)
    for ext, files in sorted(groups2.items()):
        report_lines.append(f"\n  [{ext or 'no extension'}] ({len(files)} files):")
        for f in files[:10]:
            size = os.path.getsize(os.path.join(dir2, f))
            report_lines.append(f"    + {f} ({format_size(size)})")
        if len(files) > 10:
            report_lines.append(f"    ... and {len(files) - 10} more")
    
    report_lines.append(f"\nCommon files: {len(common_files)}")
    
    # Compare content of common files
    if compare_content and common_files:
        report_lines.append("")
        report_lines.append("-" * 80)
        report_lines.append("FILE CONTENT COMPARISON")
        report_lines.append("-" * 80)
        
        identical_files = []
        different_files = []
        content_details = []
        
        print(f"\nComparing {len(common_files)} common files...")
        for i, rel_path in enumerate(common_files):
            if (i + 1) % 50 == 0:
                print(f"  Progress: {i + 1}/{len(common_files)}")
            
            file1 = os.path.join(dir1, rel_path)
            file2 = os.path.join(dir2, rel_path)
            
            # First check file sizes
            size1 = os.path.getsize(file1)
            size2 = os.path.getsize(file2)
            
            if size1 != size2:
                different_files.append(rel_path)
                content_details.append({
                    'file': rel_path,
                    'reason': f"Size differs: {format_size(size1)} vs {format_size(size2)}",
                    'details': []
                })
                continue
            
            # For numpy files, do detailed comparison
            ext = Path(rel_path).suffix.lower()
            
            if ext == '.npz':
                diffs = compare_npz_files(file1, file2)
                if diffs:
                    different_files.append(rel_path)
                    content_details.append({
                        'file': rel_path,
                        'reason': 'Content differs',
                        'details': diffs
                    })
                else:
                    identical_files.append(rel_path)
            elif ext == '.npy':
                diffs = compare_npy_files(file1, file2)
                if diffs:
                    different_files.append(rel_path)
                    content_details.append({
                        'file': rel_path,
                        'reason': 'Content differs',
                        'details': diffs
                    })
                else:
                    identical_files.append(rel_path)
            else:
                # For other files, compare hash
                hash1 = get_file_hash(file1)
                hash2 = get_file_hash(file2)
                
                if hash1 == hash2:
                    identical_files.append(rel_path)
                else:
                    different_files.append(rel_path)
                    content_details.append({
                        'file': rel_path,
                        'reason': 'Hash differs (binary content different)',
                        'details': []
                    })
        
        results['summary']['identical_files'] = len(identical_files)
        results['summary']['different_files'] = len(different_files)
        results['details'] = content_details
        
        report_lines.append(f"\nIdentical files: {len(identical_files)}")
        report_lines.append(f"Different files: {len(different_files)}")
        
        if different_files:
            report_lines.append(f"\nFiles with different content:")
            for detail in content_details:
                report_lines.append(f"\n  * {detail['file']}")
                report_lines.append(f"    Reason: {detail['reason']}")
                for d in detail['details']:
                    report_lines.append(f"    {d}")
    
    # Summary
    report_lines.append("")
    report_lines.append("=" * 80)
    report_lines.append("SUMMARY")
    report_lines.append("=" * 80)
    report_lines.append(f"Directories only in dir1: {results['summary'].get('dirs_only_in_dir1', 0)}")
    report_lines.append(f"Directories only in dir2: {results['summary'].get('dirs_only_in_dir2', 0)}")
    report_lines.append(f"Common directories: {results['summary'].get('common_dirs', 0)}")
    report_lines.append(f"Files only in dir1: {results['summary'].get('files_only_in_dir1', 0)}")
    report_lines.append(f"Files only in dir2: {results['summary'].get('files_only_in_dir2', 0)}")
    report_lines.append(f"Common files: {results['summary'].get('common_files', 0)}")
    
    if compare_content:
        report_lines.append(f"Identical files: {results['summary'].get('identical_files', 0)}")
        report_lines.append(f"Different files: {results['summary'].get('different_files', 0)}")
    
    # Conclusion
    report_lines.append("")
    is_identical = (
        results['summary'].get('dirs_only_in_dir1', 0) == 0 and
        results['summary'].get('dirs_only_in_dir2', 0) == 0 and
        results['summary'].get('files_only_in_dir1', 0) == 0 and
        results['summary'].get('files_only_in_dir2', 0) == 0 and
        results['summary'].get('different_files', 0) == 0
    )
    
    if is_identical:
        report_lines.append("CONCLUSION: The two datasets are IDENTICAL")
    else:
        report_lines.append("CONCLUSION: The two datasets are DIFFERENT")
    
    report_lines.append("=" * 80)
    
    # Print report
    report = "\n".join(report_lines)
    print("\n" + report)
    
    # Save report if output file specified
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nReport saved to: {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Compare two dataset directories')
    parser.add_argument('--dir1', type=str, required=True, help='Path to first dataset directory')
    parser.add_argument('--dir2', type=str, required=True, help='Path to second dataset directory')
    parser.add_argument('--output', type=str, default=None, help='Output file path for the report')
    parser.add_argument('--no-content', action='store_true', help='Skip content comparison (faster)')
    
    args = parser.parse_args()
    
    # Validate directories
    if not os.path.isdir(args.dir1):
        print(f"Error: Directory does not exist: {args.dir1}")
        return 1
    
    if not os.path.isdir(args.dir2):
        print(f"Error: Directory does not exist: {args.dir2}")
        return 1
    
    compare_datasets(
        args.dir1,
        args.dir2,
        output_file=args.output,
        compare_content=not args.no_content
    )
    
    return 0


if __name__ == '__main__':
    exit(main())
