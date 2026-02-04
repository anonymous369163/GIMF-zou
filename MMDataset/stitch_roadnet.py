#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stitch road network images from city subfolders into a complete city map.

The city folder contains 16 subfolders (4x4 grid) named as:
    {index}_{lat}_{lon}_{distance}
    
The index determines the position:
    - index % 4 = column (0-3, from west to east)
    - index // 4 = row (0-3, from north to south)

Each subfolder contains:
    roadnet_{lat}_{lon}_{distance}_z16.png
"""

import os
import re
import glob
import argparse
from PIL import Image
import numpy as np


def get_subfolder_info(folder_name):
    """
    Parse subfolder name to get index and coordinates.
    
    Args:
        folder_name: e.g., "00_29.639547_106.430019_3000.0"
    
    Returns:
        dict with index, lat, lon, distance
    """
    parts = folder_name.split('_')
    if len(parts) >= 4:
        return {
            'index': int(parts[0]),
            'lat': float(parts[1]),
            'lon': float(parts[2]),
            'distance': parts[3]
        }
    return None


def find_roadnet_image(subfolder_path):
    """
    Find the roadnet PNG image in a subfolder.
    
    Args:
        subfolder_path: Path to the subfolder
    
    Returns:
        Path to the roadnet image or None
    """
    pattern = os.path.join(subfolder_path, 'roadnet_*.png')
    files = glob.glob(pattern)
    return files[0] if files else None


def stitch_city_roadnet(city_folder, output_path=None, grid_size=4, show_info=True):
    """
    Stitch all roadnet images from a city folder into one complete image.
    
    Args:
        city_folder: Path to the city folder (e.g., "29.558731_106.522964")
        output_path: Path for output image. If None, saves in city folder.
        grid_size: Grid dimension (default 4 for 4x4 = 16 subfolders)
        show_info: Whether to print progress information
    
    Returns:
        Path to the stitched image
    """
    city_folder = os.path.abspath(city_folder)
    city_name = os.path.basename(city_folder)
    
    if show_info:
        print(f"Processing city: {city_name}")
        print(f"City folder: {city_folder}")
    
    # Find all subfolders
    subfolders = []
    for item in os.listdir(city_folder):
        item_path = os.path.join(city_folder, item)
        if os.path.isdir(item_path):
            info = get_subfolder_info(item)
            if info is not None:
                info['path'] = item_path
                info['name'] = item
                subfolders.append(info)
    
    if not subfolders:
        raise ValueError(f"No valid subfolders found in {city_folder}")
    
    # Sort by index
    subfolders.sort(key=lambda x: x['index'])
    
    if show_info:
        print(f"Found {len(subfolders)} subfolders")
    
    # Determine grid size from data if not standard
    max_index = max(sf['index'] for sf in subfolders)
    actual_grid_size = int(np.ceil(np.sqrt(max_index + 1)))
    if actual_grid_size != grid_size:
        if show_info:
            print(f"Adjusting grid size from {grid_size} to {actual_grid_size}")
        grid_size = actual_grid_size
    
    # Load first image to get dimensions
    first_image_path = find_roadnet_image(subfolders[0]['path'])
    if first_image_path is None:
        raise ValueError(f"No roadnet image found in {subfolders[0]['path']}")
    
    with Image.open(first_image_path) as img:
        tile_width, tile_height = img.size
        mode = img.mode
    
    if show_info:
        print(f"Tile size: {tile_width} x {tile_height} pixels")
        print(f"Grid size: {grid_size} x {grid_size}")
        print(f"Output size: {tile_width * grid_size} x {tile_height * grid_size} pixels")
    
    # Create output image
    output_width = tile_width * grid_size
    output_height = tile_height * grid_size
    
    # Use RGBA mode for transparency support, or RGB otherwise
    if mode in ['RGBA', 'LA', 'PA']:
        output_image = Image.new('RGBA', (output_width, output_height), (0, 0, 0, 255))
    else:
        output_image = Image.new('RGB', (output_width, output_height), (0, 0, 0))
    
    # Stitch images
    for sf in subfolders:
        idx = sf['index']
        row = idx // grid_size
        col = idx % grid_size
        
        roadnet_path = find_roadnet_image(sf['path'])
        if roadnet_path is None:
            if show_info:
                print(f"  Warning: No roadnet image in {sf['name']}, skipping")
            continue
        
        if show_info:
            print(f"  Processing [{idx:02d}] row={row}, col={col}: {os.path.basename(roadnet_path)}")
        
        with Image.open(roadnet_path) as tile:
            # Convert to output mode if necessary
            if tile.mode != output_image.mode:
                tile = tile.convert(output_image.mode)
            
            # Calculate paste position
            x = col * tile_width
            y = row * tile_height
            
            output_image.paste(tile, (x, y))
    
    # Generate output path
    if output_path is None:
        output_path = os.path.join(city_folder, f"stitched_roadnet_{city_name}.png")
    
    # Save output image
    output_image.save(output_path, 'PNG')
    
    if show_info:
        print(f"\nStitched image saved to: {output_path}")
        print(f"Image size: {output_width} x {output_height} pixels")
    
    return output_path


def stitch_all_cities(dataset_folder, output_folder=None):
    """
    Stitch roadnet images for all cities in the dataset folder.
    
    Args:
        dataset_folder: Path to Gen_dataset folder
        output_folder: Folder to save all stitched images. If None, saves in each city folder.
    """
    dataset_folder = os.path.abspath(dataset_folder)
    
    # Find all city folders (folders with lat_lon format name)
    city_pattern = re.compile(r'^\d+\.\d+_\d+\.\d+$')
    
    cities = []
    for item in os.listdir(dataset_folder):
        item_path = os.path.join(dataset_folder, item)
        if os.path.isdir(item_path) and city_pattern.match(item):
            cities.append(item_path)
    
    print(f"Found {len(cities)} cities in {dataset_folder}")
    
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    
    results = []
    for city_path in sorted(cities):
        try:
            city_name = os.path.basename(city_path)
            if output_folder:
                output_path = os.path.join(output_folder, f"stitched_roadnet_{city_name}.png")
            else:
                output_path = None
            
            result = stitch_city_roadnet(city_path, output_path)
            results.append((city_name, result, None))
        except Exception as e:
            print(f"Error processing {city_path}: {e}")
            results.append((os.path.basename(city_path), None, str(e)))
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Stitch road network images into a complete city map'
    )
    parser.add_argument(
        'city_folder',
        help='Path to city folder (e.g., MMDataset/Gen_dataset/29.558731_106.522964)'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output image path (default: saves in city folder)'
    )
    parser.add_argument(
        '--grid-size',
        type=int,
        default=4,
        help='Grid size (default: 4 for 4x4 grid)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all cities in the dataset folder'
    )
    
    args = parser.parse_args()
    
    if args.all:
        # Process all cities
        stitch_all_cities(args.city_folder, args.output)
    else:
        # Process single city
        stitch_city_roadnet(args.city_folder, args.output, args.grid_size)


if __name__ == '__main__':
    main()
