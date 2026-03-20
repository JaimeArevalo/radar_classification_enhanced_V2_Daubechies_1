import h5py
import numpy as np
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import scipy.signal
import pywt

class DataLoader:
    def __init__(self, train_dataset_path, test_dataset_path=None, data_percentage=1.0, 
                 stratified=True, samples_per_class=25, combine_am=True, random_state=42):
        """
        Initialize DataLoader with separate train and test datasets
        
        Args:
            train_dataset_path (str): Path to training HDF5 dataset
            test_dataset_path (str): Path to testing HDF5 dataset (if None, will split train_dataset)
            data_percentage (float): Percentage of data to use (0.0 to 1.0)
            stratified (bool): Whether to use stratified sampling
            samples_per_class (int): Number of samples per class to select
            combine_am (bool): Whether to combine AM-related modulations (AM-DSB, AM-SSB, ASK) into one class
            random_state (int): Random seed for reproducibility
        """
        self.train_dataset_path = train_dataset_path
        self.test_dataset_path = test_dataset_path
        self.data_percentage = data_percentage
        self.stratified = stratified
        self.samples_per_class = samples_per_class
        self.combine_am = combine_am
        self.random_state = random_state
        
        # Initialize data containers
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_train_encoded = None
        self.y_test_encoded = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        
        # SNR mapping (based on analysis)
        self.snr_mapping = self._create_snr_mapping()
        
        # Configure logging
        self.logger = logging.getLogger('src.data_loader')
    
    def _create_snr_mapping(self):
        """
        Create SNR mapping based on the dataset structure analysis
        
        Returns:
            dict: Mapping from index to SNR value in dB
        """
        # Expected SNR range: -20 to 18 dB in steps of 2 dB
        expected_snr_range = list(range(-20, 19, 2))  # [-20, -18, -16, ..., 16, 18]
        
        # Create mapping for any index using modulo
        snr_mapping = {}
        for index in range(2000):  # Support up to 2000 indices
            mapped_index = index % len(expected_snr_range)
            snr_mapping[index] = expected_snr_range[mapped_index]
        
        return snr_mapping
    
    def get_available_snr_levels(self):
        """
        Get list of available SNR levels in the dataset
        
        Returns:
            list: Available SNR levels in dB
        """
        return sorted(list(set(self.snr_mapping.values())))
    
    def _extract_snr_from_key(self, key):
        """
        Extract SNR information from dataset key
        
        Args:
            key (str): Dataset key
            
        Returns:
            dict: SNR information or None if not found
        """
        try:
            if isinstance(key, str) and '(' in key and ')' in key:
                import ast
                key_tuple = ast.literal_eval(key)
                
                # The fourth element (index 3) is the SNR index
                if len(key_tuple) >= 4:
                    snr_index = key_tuple[3]
                    if snr_index.isdigit():
                        snr_index = int(snr_index)
                        snr_dB = self.snr_mapping.get(snr_index, None)
                        return {
                            'snr_index': snr_index,
                            'snr_dB': snr_dB,
                            'modulation': key_tuple[0],
                            'signal_type': key_tuple[1]
                        }
        except Exception as e:
            self.logger.warning(f"Error extracting SNR from key {key}: {e}")
        
        return None
    
    def load_data_by_snr(self, snr_level, max_samples_per_class=100):
        """
        Load data for a specific SNR level
        
        Args:
            snr_level (int): SNR level in dB (e.g., -10, 0, 10)
            max_samples_per_class (int): Maximum samples per class to load
            
        Returns:
            tuple: (X, y, snr_info) - Features, labels, and SNR information
        """
        self.logger.info(f"Loading data for SNR level: {snr_level} dB")
        
        if snr_level not in self.get_available_snr_levels():
            raise ValueError(f"SNR level {snr_level} dB not available. Available levels: {self.get_available_snr_levels()}")
        
        try:
            with h5py.File(self.train_dataset_path, 'r') as f:
                all_keys = list(f.keys())
                
                # Find keys that match the SNR level
                matching_keys = []
                for key in all_keys:
                    snr_info = self._extract_snr_from_key(key)
                    if snr_info and snr_info['snr_dB'] == snr_level:
                        matching_keys.append((key, snr_info))
                
                self.logger.info(f"Found {len(matching_keys)} samples for SNR {snr_level} dB")
                
                # Group by signal type
                signal_groups = {}
                for key, snr_info in matching_keys:
                    signal_type = snr_info['signal_type']
                    if signal_type not in signal_groups:
                        signal_groups[signal_type] = []
                    signal_groups[signal_type].append((key, snr_info))
                
                # Load samples per class
                X_selected = []
                y_selected = []
                snr_info_selected = []
                
                for signal_type, samples in signal_groups.items():
                    # Limit samples per class
                    if len(samples) > max_samples_per_class:
                        np.random.seed(self.random_state)
                        selected_indices = np.random.choice(len(samples), max_samples_per_class, replace=False)
                        samples = [samples[i] for i in selected_indices]
                    
                    for key, snr_info in samples:
                        signal = f[key][()]
                        processed_signal = self._process_signal(signal)
                        X_selected.append(processed_signal)
                        y_selected.append(signal_type)
                        snr_info_selected.append(snr_info)
                
                X = np.array(X_selected)
                y = np.array(y_selected)
                
                # Group AM signals if requested
                if self.combine_am:
                    y = self._group_modulations(y)
                
                self.logger.info(f"Loaded {len(X)} samples for SNR {snr_level} dB")
                
                return X, y, snr_info_selected
                
        except Exception as e:
            self.logger.error(f"Error loading data for SNR {snr_level}: {str(e)}")
            raise
    
    def _group_modulations(self, labels):
        """
        Group AM signals if combine_am is True
        
        Args:
            labels (numpy.ndarray): Original labels
            
        Returns:
            numpy.ndarray: Modified labels with grouped AM signals
        """
        if not self.combine_am:
            return labels
            
        # Create a copy of labels to modify
        new_labels = labels.copy()
        
        # Define AM-related signal types
        am_types = ['AM-DSB', 'AM-SSB', 'ASK']
        
        # Identify AM-related indices
        for i, label in enumerate(new_labels):
            for am_type in am_types:
                if am_type in label:
                    new_labels[i] = 'AM_combined'
                    break
        
        return new_labels
    
    def _process_signal(self, signal):
        """
        Process a single signal with normalization, spectrogram, wavelet, and frequency features.
        
        Args:
            signal (numpy.ndarray): Raw signal data
        
        Returns:
            numpy.ndarray: Feature vector (spectrogram + wavelet + frequency)
        """
        # Ensure signal is a numpy array
        if np.isscalar(signal):
            signal = np.array([signal])
        
        # Normalize signal
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        
        # Spectrogram
        f, t, Sxx = scipy.signal.spectrogram(signal.squeeze(), nperseg=64, noverlap=32)
        Sxx = np.abs(Sxx)
        Sxx = (Sxx - np.mean(Sxx)) / (np.std(Sxx) + 1e-8)
        Sxx = Sxx[..., np.newaxis]  # (freq, time, 1)
        
        # Wavelet features (Daubechies 1, level 3)
        coeffs = pywt.wavedec(signal.squeeze(), 'db1', level=3)
        wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
        
        # Frequency: FFT and statistics
        fft_vals = np.abs(np.fft.fft(signal.squeeze()))
        fft_vals = fft_vals[:len(fft_vals) // 2]  # Only positive frequencies
        fft_stats = np.array([
            np.mean(fft_vals),
            np.std(fft_vals),
            np.max(fft_vals),
            np.median(fft_vals),
            np.sum(fft_vals > 0.5 * np.max(fft_vals)),  # Number of high peaks
            np.sum(fft_vals),
        ])
        
        # Concatenate everything into a single feature vector
        # Flatten spectrogram
        spec_flat = Sxx.flatten()
        features = np.concatenate([spec_flat, wavelet_feats, fft_stats])
        
        return features

    def _load_from_hdf5(self, file_path):
        """
        Load data from an HDF5 file
        
        Args:
            file_path (str): Path to HDF5 file
            
        Returns:
            tuple: (X, y) - Features and labels
        """
        self.logger.info(f"Loading data from {file_path}")
        
        try:
            with h5py.File(file_path, 'r') as f:
                # Get all keys
                all_keys = list(f.keys())
                total_samples = len(all_keys)
                self.logger.info(f"Total samples in the HDF5 file: {total_samples}")
                
                # Calculate samples to use (31.7% of total)
                samples_to_use = int(total_samples * 0.317)
                samples_per_class = samples_to_use // 7  # Assuming 7 classes
                self.logger.info(f"Using {samples_to_use} samples ({samples_per_class} per class)")
                
                # Group keys by signal type
                class_map = {}
                for k in all_keys:
                    # Extract signal type from key
                    if isinstance(k, tuple) or (isinstance(k, str) and ('(' in k)):
                        # Convert string tuple to actual tuple if necessary
                        if isinstance(k, str):
                            import ast
                            try:
                                k_tuple = ast.literal_eval(k)
                            except:
                                self.logger.warning(f"Could not parse key: {k}")
                                continue
                        else:
                            k_tuple = k
                        signal_type = f"{k_tuple[0]}_{k_tuple[1]}"
                    else:
                        signal_type = k
                        
                    if signal_type not in class_map:
                        class_map[signal_type] = []
                        
                    class_map[signal_type].append(k)
                
                # Select samples per class
                X_selected = []
                y_selected = []
                
                for signal_type, key_list in class_map.items():
                    # Select samples_per_class samples per class
                    if len(key_list) > 0:
                        # Use deterministic random selection
                        np.random.seed(self.random_state)
                        selected_keys = np.random.choice(
                            key_list, 
                            size=min(len(key_list), samples_per_class), 
                            replace=False
                        )
                        
                        for k in selected_keys:
                            signal = f[k][()]
                            processed_signal = self._process_signal(signal)
                            X_selected.append(processed_signal)
                            y_selected.append(signal_type)
                
                X = np.array(X_selected)
                y = np.array(y_selected)
                
                # Group AM signals if requested
                y = self._group_modulations(y)
                
                # Log class distribution
                unique, counts = np.unique(y, return_counts=True)
                self.logger.info(f"Class distribution: {dict(zip(unique, counts))}")
                
                return X, y
                
        except Exception as e:
            self.logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def load_data(self):
        """
        Load and preprocess data from HDF5 files
        
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Load training data
        X, y = self._load_from_hdf5(self.train_dataset_path)
        
        # Save class names
        self.class_names = np.unique(y)
        
        # First split: 70% train, 30% temp
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=0.3,  # 30% for temp
            random_state=self.random_state,
            stratify=y if self.stratified else None
        )
        
        # Second split: 50-50 of the 30% to get 15-15 for val and test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,  # 50% of the 30% = 15% of total
            random_state=self.random_state,
            stratify=y_temp if self.stratified else None
        )
        
        # Store data in class attributes
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        # Encode labels
        self.y_train_encoded = self.label_encoder.fit_transform(y_train)
        self.y_val_encoded = self.label_encoder.transform(y_val)
        self.y_test_encoded = self.label_encoder.transform(y_test)
        
        # Log the shapes
        self.logger.info("Splitting data into train, validation and test sets")
        self.logger.info(f"X_train shape: {X_train.shape}")
        self.logger.info(f"X_val shape: {X_val.shape}")
        self.logger.info(f"X_test shape: {X_test.shape}")
        self.logger.info(f"Number of classes: {len(self.class_names)}")
        self.logger.info(f"Class names: {self.class_names}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def get_class_names(self):
        """
        Get list of class names
        
        Returns:
            list: Class names
        """
        return self.class_names