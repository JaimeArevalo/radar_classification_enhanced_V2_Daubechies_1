#!/usr/bin/env python3
"""
SNR Analysis Pipeline

This script runs the complete SNR analysis pipeline:
1. Analyze SNR structure of the dataset
2. Evaluate model performance at different SNR levels
3. Generate reports and visualizations
"""

import os
import sys
import logging
import time
import subprocess

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

def run_command(command, description):
    """
    Run a command and log the result
    
    Args:
        command (str): Command to run
        description (str): Description of what the command does
        
    Returns:
        bool: True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Running: {description}")
    logger.info(f"Command: {command}")
    
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            check=True
        )
        logger.info(f"✓ {description} completed successfully")
        if result.stdout:
            logger.info(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed")
        logger.error(f"Error: {e.stderr}")
        return False

def main():
    """Main function"""
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("SNR ANALYSIS PIPELINE")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Step 1: Analyze SNR structure
    logger.info("\nSTEP 1: Analyzing SNR structure of dataset...")
    success = run_command(
        "python scripts/snr_structure_analysis.py",
        "SNR structure analysis"
    )
    
    if not success:
        logger.error("SNR structure analysis failed. Exiting.")
        return 1
    
    # Step 2: Evaluate model performance at different SNR levels
    logger.info("\nSTEP 2: Evaluating model performance at different SNR levels...")
    success = run_command(
        "python scripts/evaluate_model_snr.py",
        "SNR model evaluation"
    )
    
    if not success:
        logger.error("SNR model evaluation failed. Exiting.")
        return 1
    
    # Step 3: Generate summary
    logger.info("\nSTEP 3: Generating final summary...")
    
    # Check if output files exist
    output_files = [
        "results/snr_analysis/snr_performance.csv",
        "results/snr_analysis/snr_vs_accuracy.png",
        "results/snr_analysis/snr_summary.txt",
        "results/snr_analysis/latex_table.txt"
    ]
    
    logger.info("Generated output files:")
    for file_path in output_files:
        if os.path.exists(file_path):
            logger.info(f"✓ {file_path}")
        else:
            logger.warning(f"✗ {file_path} (not found)")
    
    # Calculate execution time
    execution_time = time.time() - start_time
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info(f"Total execution time: {execution_time:.2f} seconds")
    logger.info("=" * 60)
    
    logger.info("\nOUTPUT SUMMARY:")
    logger.info("- SNR performance CSV: results/snr_analysis/snr_performance.csv")
    logger.info("- SNR vs Accuracy plot: results/snr_analysis/snr_vs_accuracy.png")
    logger.info("- Summary report: results/snr_analysis/snr_summary.txt")
    logger.info("- LaTeX table: results/snr_analysis/latex_table.txt")
    
    return 0

if __name__ == "__main__":
    exit(main()) 