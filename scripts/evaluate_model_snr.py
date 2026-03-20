#!/usr/bin/env python3
"""
SNR Model Evaluator

This script evaluates the trained model on different SNR levels and generates
performance reports and visualizations.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import tensorflow as tf
from tensorflow import keras

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir="results/snr_analysis"):
        """
        Initialize SNR evaluator
        
        Args:
            model_path (str): Path to trained model
            dataset_path (str): Path to dataset
            output_dir (str): Output directory for results
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load model
        self.model = self._load_model()
        
        # Initialize data loader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            combine_am=True
        )
        
        # SNR levels to evaluate (only available levels in steps of 2 dB)
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
    def _load_model(self):
        """Load the trained model"""
        try:
            model = keras.models.load_model(self.model_path)
            self.logger.info(f"Model loaded from {self.model_path}")
            return model
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evaluate model performance at a specific SNR level
        
        Args:
            snr_level (int): SNR level in dB
            max_samples_per_class (int): Maximum samples per class to evaluate
            
        Returns:
            dict: Evaluation results
        """
        self.logger.info(f"Evaluating SNR level: {snr_level} dB")
        
        try:
            # Load data for this SNR level
            X, y, snr_info = self.data_loader.load_data_by_snr(
                snr_level, 
                max_samples_per_class=max_samples_per_class
            )
            
            if len(X) == 0:
                self.logger.warning(f"No samples found for SNR {snr_level} dB")
                return None
            
            # Encode labels
            label_encoder = self.data_loader.label_encoder
            # Fit the label encoder if not already fitted
            if not hasattr(label_encoder, 'classes_') or label_encoder.classes_ is None:
                label_encoder.fit(y)
            y_encoded = label_encoder.transform(y)
            
            # Log class information
            unique_classes = np.unique(y)
            unique_encoded = np.unique(y_encoded)
            self.logger.info(f"Classes found: {unique_classes}")
            self.logger.info(f"Encoded classes: {unique_encoded}")
            self.logger.info(f"Label encoder classes: {label_encoder.classes_}")
            
            # Make predictions
            predictions = self.model.predict(X, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(y_encoded, y_pred)
            
            # Calculate precision, recall, f1 for each class
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted'
            )
            
            # Calculate loss (avoid evaluation if labels are out of range)
            try:
                loss = self.model.evaluate(X, y_encoded, verbose=0)[0]
            except Exception as e:
                self.logger.warning(f"Could not calculate loss: {e}")
                loss = 0.0
            
            # Calculate per-class metrics for AM signals specifically
            am_metrics = self._calculate_am_metrics(y_encoded, y_pred, label_encoder)
            
            results = {
                'snr_level': snr_level,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'loss': loss,
                'num_samples': len(X),
                'am_accuracy': am_metrics['accuracy'],
                'am_precision': am_metrics['precision'],
                'am_recall': am_metrics['recall'],
                'am_f1': am_metrics['f1']
            }
            
            self.logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, Loss: {loss:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error evaluating SNR {snr_level}: {e}")
            return None
    
    def _calculate_am_metrics(self, y_true, y_pred, label_encoder):
        """
        Calculate metrics specifically for AM signals
        
        Args:
            y_true (numpy.ndarray): True labels
            y_pred (numpy.ndarray): Predicted labels
            label_encoder: Label encoder
            
        Returns:
            dict: AM-specific metrics
        """
        try:
            # Find AM_combined class index
            am_class_name = 'AM_combined'
            if am_class_name in label_encoder.classes_:
                am_class_idx = label_encoder.transform([am_class_name])[0]
                
                # Create binary labels for AM vs non-AM
                y_true_binary = (y_true == am_class_idx).astype(int)
                y_pred_binary = (y_pred == am_class_idx).astype(int)
                
                # Calculate metrics
                accuracy = accuracy_score(y_true_binary, y_pred_binary)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_true_binary, y_pred_binary, average='binary'
                )
                
                return {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
            else:
                return {
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0
                }
        except Exception as e:
            self.logger.warning(f"Error calculating AM metrics: {e}")
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
    
    def evaluate_all_snr_levels(self):
        """
        Evaluate model on all SNR levels
        
        Returns:
            list: List of evaluation results
        """
        self.logger.info("Starting evaluation on all SNR levels...")
        
        results = []
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            if result:
                results.append(result)
        
        return results
    
    def save_results(self, results):
        """
        Save evaluation results to files
        
        Args:
            results (list): List of evaluation results
        """
        # Save as CSV
        df = pd.DataFrame(results)
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Results saved to: {csv_path}")
        
        # Save as JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        self.logger.info(f"Results saved to: {json_path}")
        
        # Create LaTeX table
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        self._create_latex_table(results, latex_path)
        
        # Create summary report
        summary_path = os.path.join(self.output_dir, 'snr_summary.txt')
        self._create_summary_report(results, summary_path)
        
        return df
    
    def _create_latex_table(self, results, output_path):
        """
        Create LaTeX table for paper
        
        Args:
            results (list): Evaluation results
            output_path (str): Output file path
        """
        with open(output_path, 'w') as f:
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Model Performance at Different SNR Levels}\n")
            f.write("\\label{tab:snr_performance}\n")
            f.write("\\begin{tabular}{|c|c|c|c|c|c|}\n")
            f.write("\\hline\n")
            f.write("SNR (dB) & Accuracy & Precision & Recall & F1-Score & Loss \\\\\n")
            f.write("\\hline\n")
            
            for result in results:
                f.write(f"{result['snr_level']} & "
                       f"{result['accuracy']:.3f} & "
                       f"{result['precision']:.3f} & "
                       f"{result['recall']:.3f} & "
                       f"{result['f1']:.3f} & "
                       f"{result['loss']:.3f} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        self.logger.info(f"LaTeX table saved to: {output_path}")
    
    def _create_summary_report(self, results, output_path):
        """
        Create summary report
        
        Args:
            results (list): Evaluation results
            output_path (str): Output file path
        """
        with open(output_path, 'w') as f:
            f.write("SNR PERFORMANCE EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("MODEL INFORMATION:\n")
            f.write(f"- Model path: {self.model_path}\n")
            f.write(f"- Dataset: {self.dataset_path}\n")
            f.write(f"- Evaluation date: {pd.Timestamp.now()}\n\n")
            
            f.write("EVALUATION RESULTS:\n")
            f.write("-" * 30 + "\n")
            
            for result in results:
                f.write(f"SNR {result['snr_level']} dB:\n")
                f.write(f"  - Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"  - Precision: {result['precision']:.4f}\n")
                f.write(f"  - Recall: {result['recall']:.4f}\n")
                f.write(f"  - F1-Score: {result['f1']:.4f}\n")
                f.write(f"  - Loss: {result['loss']:.4f}\n")
                f.write(f"  - Samples: {result['num_samples']}\n")
                f.write(f"  - AM Accuracy: {result['am_accuracy']:.4f}\n")
                f.write(f"  - AM Precision: {result['am_precision']:.4f}\n")
                f.write(f"  - AM Recall: {result['am_recall']:.4f}\n")
                f.write(f"  - AM F1: {result['am_f1']:.4f}\n\n")
            
            # Calculate averages
            avg_accuracy = np.mean([r['accuracy'] for r in results])
            avg_precision = np.mean([r['precision'] for r in results])
            avg_recall = np.mean([r['recall'] for r in results])
            avg_f1 = np.mean([r['f1'] for r in results])
            avg_loss = np.mean([r['loss'] for r in results])
            
            f.write("AVERAGE PERFORMANCE:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Average Accuracy: {avg_accuracy:.4f}\n")
            f.write(f"Average Precision: {avg_precision:.4f}\n")
            f.write(f"Average Recall: {avg_recall:.4f}\n")
            f.write(f"Average F1-Score: {avg_f1:.4f}\n")
            f.write(f"Average Loss: {avg_loss:.4f}\n\n")
            
            # Find best and worst SNR levels
            best_snr = max(results, key=lambda x: x['accuracy'])
            worst_snr = min(results, key=lambda x: x['accuracy'])
            
            f.write("PERFORMANCE ANALYSIS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Best SNR Level: {best_snr['snr_level']} dB (Accuracy: {best_snr['accuracy']:.4f})\n")
            f.write(f"Worst SNR Level: {worst_snr['snr_level']} dB (Accuracy: {worst_snr['accuracy']:.4f})\n")
            f.write(f"Performance Range: {best_snr['accuracy'] - worst_snr['accuracy']:.4f}\n")
        
        self.logger.info(f"Summary report saved to: {output_path}")
    
    def create_plots(self, results):
        """
        Create performance plots
        
        Args:
            results (list): Evaluation results
        """
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        snr_levels = [r['snr_level'] for r in results]
        accuracy = [r['accuracy'] for r in results]
        precision = [r['precision'] for r in results]
        recall = [r['recall'] for r in results]
        f1 = [r['f1'] for r in results]
        loss = [r['loss'] for r in results]
        am_accuracy = [r['am_accuracy'] for r in results]
        
        # Plot 1: SNR vs Accuracy
        ax1.plot(snr_levels, accuracy, 'o-', linewidth=2, markersize=8, label='Overall Accuracy')
        ax1.plot(snr_levels, am_accuracy, 's-', linewidth=2, markersize=8, label='AM Accuracy')
        ax1.set_xlabel('SNR (dB)')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy vs SNR')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: SNR vs Metrics
        ax2.plot(snr_levels, precision, 'o-', label='Precision', linewidth=2, markersize=8)
        ax2.plot(snr_levels, recall, 's-', label='Recall', linewidth=2, markersize=8)
        ax2.plot(snr_levels, f1, '^-', label='F1-Score', linewidth=2, markersize=8)
        ax2.set_xlabel('SNR (dB)')
        ax2.set_ylabel('Score')
        ax2.set_title('Precision, Recall, and F1-Score vs SNR')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: SNR vs Loss
        ax3.plot(snr_levels, loss, 'o-', color='red', linewidth=2, markersize=8)
        ax3.set_xlabel('SNR (dB)')
        ax3.set_ylabel('Loss')
        ax3.set_title('Model Loss vs SNR')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Bar chart of accuracy at each SNR
        bars = ax4.bar(snr_levels, accuracy, alpha=0.7, color='skyblue', edgecolor='navy')
        ax4.set_xlabel('SNR (dB)')
        ax4.set_ylabel('Accuracy')
        ax4.set_title('Accuracy Distribution Across SNR Levels')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracy):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"Plot saved to: {plot_path}")
        
        plt.show()

def main():
    """Main function"""
    logger = setup_logging()
    
    # Configuration
    model_path = "results/models/final_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Starting SNR evaluation...")
    
    try:
        # Initialize evaluator
        evaluator = SNREvaluator(model_path, dataset_path, output_dir)
        
        # Evaluate all SNR levels
        results = evaluator.evaluate_all_snr_levels()
        
        if results:
            # Save results
            df = evaluator.save_results(results)
            
            # Create plots
            evaluator.create_plots(results)
            
            # Print summary
            logger.info("=" * 50)
            logger.info("EVALUATION SUMMARY:")
            for result in results:
                logger.info(f"SNR {result['snr_level']} dB: Accuracy={result['accuracy']:.4f}, Loss={result['loss']:.4f}")
            
            avg_accuracy = np.mean([r['accuracy'] for r in results])
            logger.info(f"Average Accuracy: {avg_accuracy:.4f}")
            logger.info("=" * 50)
            
            return 0
        else:
            logger.error("No results obtained from evaluation")
            return 1
            
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return 1

if __name__ == "__main__":
    exit(main()) 