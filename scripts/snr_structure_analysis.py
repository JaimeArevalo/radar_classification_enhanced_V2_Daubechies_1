#!/usr/bin/env python3
"""
SNR Structure Analysis for RadComOta2.45GHz.hdf5 Dataset

This script analyzes the HDF5 dataset to understand how SNR information is encoded
in the dataset keys and extracts all unique SNR levels.
"""

import h5py
import numpy as np
import pandas as pd
import logging
import os
import re
from collections import defaultdict, Counter
import json

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

def analyze_snr_structure(dataset_path):
    """
    Analyze the SNR structure of the HDF5 dataset
    
    Args:
        dataset_path (str): Path to the HDF5 dataset
        
    Returns:
        dict: Analysis results
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Analyzing SNR structure in: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset file not found: {dataset_path}")
        return None
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # Get all keys
            all_keys = list(f.keys())
            total_samples = len(all_keys)
            logger.info(f"Total samples in dataset: {total_samples}")
            
            # Analyze key structure
            key_patterns = defaultdict(list)
            snr_values = []
            signal_types = set()
            modulation_types = set()
            
            # Collect all unique values from each position in the tuple
            position_values = defaultdict(set)
            
            # Analyze first 1000 keys for comprehensive analysis
            for key in all_keys[:1000]:
                # Store the key for pattern analysis
                key_patterns[str(type(key))].append(key)
                
                # Analyze tuple structure for string keys
                if isinstance(key, str) and '(' in key and ')' in key:
                    try:
                        import ast
                        key_tuple = ast.literal_eval(key)
                        
                        # Store values from each position
                        for i, element in enumerate(key_tuple):
                            position_values[f'position_{i}'].add(element)
                        
                        # Extract modulation and signal type
                        if len(key_tuple) >= 2:
                            modulation_types.add(key_tuple[0])
                            signal_types.add(key_tuple[1])
                        
                        # The fourth element (index 3) seems to be the SNR index
                        if len(key_tuple) >= 4:
                            snr_index = key_tuple[3]
                            if snr_index.isdigit():
                                snr_values.append(int(snr_index))
                        
                    except Exception as e:
                        logger.warning(f"Error parsing key {key}: {e}")
            
            # Find unique SNR values
            unique_snr = sorted(list(set(snr_values)))
            unique_signals = sorted(list(signal_types))
            unique_modulations = sorted(list(modulation_types))
            
            # Create SNR mapping based on the pattern we found
            snr_mapping = {}
            if unique_snr:
                # The values seem to be indices, not actual SNR values
                # We need to map them to actual SNR values
                logger.info(f"Found SNR indices: {unique_snr}")
                logger.info(f"Range: {min(unique_snr)} to {max(unique_snr)}")
                
                # Assume these are indices that map to SNR values
                # Let's create a mapping based on the expected range
                expected_snr_range = list(range(-20, 19, 2))  # -20 to 18 dB in steps of 2
                
                # Create mapping from index to SNR
                for snr_index in unique_snr:
                    if snr_index < len(expected_snr_range):
                        snr_mapping[snr_index] = expected_snr_range[snr_index]
                    else:
                        # If index is out of range, use modulo
                        mapped_index = snr_index % len(expected_snr_range)
                        snr_mapping[snr_index] = expected_snr_range[mapped_index]
            
            # Analyze position patterns
            position_analysis = {}
            for position, values in position_values.items():
                position_analysis[position] = {
                    'unique_count': len(values),
                    'sample_values': sorted(list(values))[:10],
                    'value_types': [type(v).__name__ for v in values]
                }
            
            results = {
                'total_samples': total_samples,
                'key_patterns': {
                    k: {'count': len(v), 'examples': v[:5]} 
                    for k, v in key_patterns.items()
                },
                'unique_snr_codes': unique_snr,
                'unique_signal_types': unique_signals,
                'unique_modulation_types': unique_modulations,
                'snr_mapping': snr_mapping,
                'expected_snr_range': list(range(-20, 19, 2)),
                'sample_keys': all_keys[:10],
                'position_analysis': position_analysis
            }
            
            logger.info(f"Analysis complete. Found {len(unique_snr)} unique SNR indices")
            logger.info(f"Found {len(unique_signals)} signal types")
            logger.info(f"Found {len(unique_modulations)} modulation types")
            
            return results
            
    except Exception as e:
        logger.error(f"Error analyzing dataset: {str(e)}")
        return None

def extract_snr_from_key(key):
    """
    Extract SNR information from dataset key
    
    Args:
        key: Dataset key (could be string, tuple, or other format)
        
    Returns:
        dict: SNR information or None if not found
    """
    try:
        # Handle different key formats
        if isinstance(key, tuple):
            # Key is a tuple, try to extract SNR from elements
            for element in key:
                if isinstance(element, (int, float)):
                    # This might be SNR
                    return {
                        'snr': float(element),
                        'signal_type': '_'.join(str(x) for x in key if isinstance(x, str))
                    }
                elif isinstance(element, str) and 'SNR' in element.upper():
                    # Extract SNR from string
                    snr_match = re.search(r'(\d+)', element)
                    if snr_match:
                        return {
                            'snr': float(snr_match.group(1)),
                            'signal_type': '_'.join(str(x) for x in key if isinstance(x, str) and 'SNR' not in x.upper())
                        }
        
        elif isinstance(key, str):
            # Key is a string, try to extract SNR
            if '(' in key and ')' in key:
                # Try to parse as tuple string
                try:
                    import ast
                    key_tuple = ast.literal_eval(key)
                    return extract_snr_from_key(key_tuple)
                except:
                    pass
            
            # Look for SNR pattern in string
            snr_match = re.search(r'SNR[_-]?(\d+)', key, re.IGNORECASE)
            if snr_match:
                return {
                    'snr': float(snr_match.group(1)),
                    'signal_type': key.replace(snr_match.group(0), '').strip('_')
                }
            
            # Look for numeric patterns that might be SNR
            numbers = re.findall(r'\d+', key)
            if numbers:
                # Assume the last number might be SNR
                potential_snr = float(numbers[-1])
                if -25 <= potential_snr <= 25:  # Reasonable SNR range
                    return {
                        'snr': potential_snr,
                        'signal_type': key.replace(numbers[-1], '').strip('_')
                    }
        
        return None
        
    except Exception as e:
        logging.getLogger(__name__).warning(f"Error extracting SNR from key {key}: {e}")
        return None

def analyze_tuple_structure(key):
    """
    Analyze tuple structure to understand SNR encoding
    
    Args:
        key (str): String representation of tuple
        
    Returns:
        dict: Analysis of tuple structure
    """
    try:
        import ast
        key_tuple = ast.literal_eval(key)
        
        # Analyze each element
        analysis = {
            'modulation': key_tuple[0] if len(key_tuple) > 0 else None,
            'signal_type': key_tuple[1] if len(key_tuple) > 1 else None,
            'element_3': key_tuple[2] if len(key_tuple) > 2 else None,
            'element_4': key_tuple[3] if len(key_tuple) > 3 else None,
            'all_elements': key_tuple
        }
        
        # Try to identify SNR from different positions
        for i, element in enumerate(key_tuple):
            if isinstance(element, str) and element.isdigit():
                # This might be SNR
                snr_value = int(element)
                if -25 <= snr_value <= 25:  # Reasonable SNR range
                    analysis['potential_snr'] = {
                        'value': snr_value,
                        'position': i
                    }
        
        return analysis
        
    except Exception as e:
        logging.getLogger(__name__).warning(f"Error analyzing tuple structure: {e}")
        return None

def save_analysis_results(results, output_dir):
    """
    Save analysis results to files
    
    Args:
        results (dict): Analysis results
        output_dir (str): Output directory
    """
    logger = logging.getLogger(__name__)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON results
    json_path = os.path.join(output_dir, 'snr_analysis.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Analysis results saved to: {json_path}")
    
    # Save SNR mapping as CSV
    if results['snr_mapping']:
        snr_df = pd.DataFrame([
            {'snr_index': code, 'snr_dB': snr_dB}
            for code, snr_dB in results['snr_mapping'].items()
        ])
        csv_path = os.path.join(output_dir, 'snr_mapping.csv')
        snr_df.to_csv(csv_path, index=False)
        logger.info(f"SNR mapping saved to: {csv_path}")
    
    # Save summary report
    report_path = os.path.join(output_dir, 'snr_summary.txt')
    with open(report_path, 'w') as f:
        f.write("SNR STRUCTURE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset: RadComOta2.45GHz.hdf5\n")
        f.write(f"Total samples: {results['total_samples']}\n\n")
        
        f.write("KEY PATTERNS:\n")
        for pattern_type, info in results['key_patterns'].items():
            f.write(f"- {pattern_type}: {info['count']} keys\n")
            f.write(f"  Examples: {info['examples'][:3]}\n\n")
        
        f.write("POSITION ANALYSIS:\n")
        for position, info in results['position_analysis'].items():
            f.write(f"- {position}: {info['unique_count']} unique values\n")
            f.write(f"  Sample values: {info['sample_values'][:5]}\n")
            f.write(f"  Value types: {info['value_types']}\n\n")
        
        f.write("SNR ANALYSIS:\n")
        f.write(f"- Unique SNR indices found: {len(results['unique_snr_codes'])}\n")
        f.write(f"- SNR indices: {results['unique_snr_codes'][:10]}...\n")
        f.write(f"- Expected SNR range: {results['expected_snr_range']}\n\n")
        
        f.write("SIGNAL TYPES:\n")
        for signal_type in results['unique_signal_types']:
            f.write(f"- {signal_type}\n")
        f.write("\n")
        
        f.write("MODULATION TYPES:\n")
        for mod_type in results['unique_modulation_types']:
            f.write(f"- {mod_type}\n")
        f.write("\n")
        
        f.write("SNR MAPPING:\n")
        for code, snr_dB in results['snr_mapping'].items():
            f.write(f"- Index {code} -> {snr_dB} dB\n")
    
    logger.info(f"Summary report saved to: {report_path}")

def main():
    """Main function"""
    logger = setup_logging()
    
    # Dataset path
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    
    logger.info("Starting SNR structure analysis...")
    
    # Analyze dataset
    results = analyze_snr_structure(dataset_path)
    
    if results:
        # Save results
        output_dir = "results/snr_analysis"
        save_analysis_results(results, output_dir)
        
        # Print summary
        logger.info("=" * 50)
        logger.info("ANALYSIS SUMMARY:")
        logger.info(f"Total samples: {results['total_samples']}")
        logger.info(f"Unique SNR indices: {len(results['unique_snr_codes'])}")
        logger.info(f"Signal types: {len(results['unique_signal_types'])}")
        logger.info(f"Modulation types: {len(results['unique_modulation_types'])}")
        logger.info(f"SNR mapping created: {len(results['snr_mapping'])} mappings")
        logger.info("=" * 50)
        
        return 0
    else:
        logger.error("Analysis failed")
        return 1

if __name__ == "__main__":
    exit(main()) 