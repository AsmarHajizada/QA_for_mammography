"""
INbreast Dataset Preprocessing Quality Assessment

This module implements comprehensive quality assessment for mammography dataset preprocessing,
specifically designed for evaluating DICOM→PNG conversion quality and preprocessing pipeline
effectiveness for generative AI model training.

UPDATE: Now properly handles MLO and CC view differentiation
- MLO (Mediolateral Oblique) views: Identified by "ML" in filename
- CC (Craniocaudal) views: Identified by "CC" in filename
- Separate quality assessments for each view type
- View-specific quality metrics and thresholds

Research Focus:
- Input Data Quality Audit for breast cancer image generation
- Dataset Curation and preprocessing pipeline validation  
- Cross-dataset compatibility analysis
- Medical image quality preservation during conversion
- View-specific quality assessment (MLO vs CC)

Medical Standards Reference:
- Follows established medical image quality assessment protocols
- Based on diagnostic imaging quality standards
- Incorporates artifact detection for medical imaging
- Ensures preservation of clinically relevant features
- Accounts for anatomical differences between MLO and CC views

"""

import os
import json
import numpy as np
import pandas as pd
import pydicom
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from skimage import filters, metrics
import warnings
from PIL import Image
warnings.filterwarnings('ignore')


@dataclass
class PreprocessingQualityMetrics:
    """
    Comprehensive preprocessing quality metrics for medical image dataset preparation
    Now includes view-specific assessment
    """
    source_dicom_path: str
    converted_image_path: str = ""
    mammography_view: str = ""  # "MLO", "CC", or "UNKNOWN"
    laterality: str = ""  # "L", "R", or "UNKNOWN"
    file_size_dicom: int = 0
    file_size_converted: int = 0
    conversion_ratio: float = 0.0
    
    # Image metadata preservation
    dicom_metadata_preserved: float = 0.0  # Fraction of critical metadata preserved
    bit_depth_original: int = 0
    bit_depth_converted: int = 0
    pixel_spacing_preserved: bool = False
    view_info_preserved: bool = False
    
    # Conversion fidelity metrics
    pixel_value_correlation: float = 0.0  # Correlation between original and converted
    dynamic_range_preservation: float = 0.0  
    histogram_similarity: float = 0.0  
    structural_similarity: float = 0.0  # SSIM between original and converted
    
    # Artifact detection and quality
    conversion_artifacts: float = 0.0  # Artifacts introduced during conversion
    noise_level_change: float = 0.0  
    edge_preservation: float = 0.0  
    texture_preservation: float = 0.0  
    
    # Medical image specific quality
    diagnostic_feature_preservation: float = 0.0  
    contrast_preservation: float = 0.0  
    roi_quality: float = 0.0  
    background_handling: float = 0.0  
    
    # View-specific quality metrics
    view_specific_quality: float = 0.0  
    anatomical_structure_preservation: float = 0.0  
    positioning_artifact_score: float = 0.0  
    
    patch_extraction_quality: float = 0.0  
    normalization_consistency: float = 0.0  
    training_suitability: float = 0.0  
    
    # Cross-dataset compatibility
    preprocessing_standardization: float = 0.0  
    format_compatibility: float = 0.0  
    
    # Overall quality scores
    conversion_quality_score: float = 0.0  
    preprocessing_quality_score: float = 0.0  
    dataset_readiness_score: float = 0.0  


class INbreastPreprocessingQualityAssessment:
    """
    Comprehensive preprocessing quality assessment for INbreast dataset
    Now with view-aware processing for MLO and CC images
    """
    
    def __init__(self, 
                 dicom_path: str, 
                 converted_path: str = None,
                 output_path: str = "preprocessing_quality_assessment"):
        """
        Initialize preprocessing quality assessment framework
        
        Args:
            dicom_path: Path to original DICOM files
            converted_path: Path to converted/preprocessed images (optional)
            output_path: Path for output reports and analysis
        """
        self.dicom_path = Path(dicom_path)
        self.converted_path = Path(converted_path) if converted_path else None
        self.output_path = Path(output_path)
        self.output_path.mkdir(exist_ok=True)
        
        self.quality_results = []
        self.processing_pipeline_documentation = {}
        
        # view quality thresholds
        self.view_quality_thresholds = {
            'MLO': {
                'min_contrast': 0.15,  # MLO typically has higher contrast due to positioning
                'expected_aspect_ratio': (1.2, 1.8),  # MLO images are typically taller
                'texture_complexity_min': 0.3  # MLO shows more breast tissue variety
            },
            'CC': {
                'min_contrast': 0.12,  # CC may have slightly lower contrast
                'expected_aspect_ratio': (0.8, 1.3),  # CC images are more square-like
                'texture_complexity_min': 0.25  # CC shows different tissue patterns
            }
        }
        
        
    def identify_mammography_view(self, filename: str, dicom_metadata: Dict = None) -> Tuple[str, str]:
        """
        Identify mammography view (MLO/CC) and laterality (L/R) from filename and metadata
        
        Args:
            filename: Name of the file
            dicom_metadata: DICOM metadata dictionary
            
        Returns:
            Tuple of (view, laterality)
        """
        filename_upper = filename.upper()
        
        # Extract view information
        view = "UNKNOWN"
        if "ML" in filename_upper or "MLO" in filename_upper:
            view = "MLO"
        elif "CC" in filename_upper:
            view = "CC"
        
        # Extract laterality
        laterality = "UNKNOWN"
        if "_L" in filename_upper or "_LEFT" in filename_upper or filename_upper.endswith("L.DCM"):
            laterality = "L"
        elif "_R" in filename_upper or "_RIGHT" in filename_upper or filename_upper.endswith("R.DCM"):
            laterality = "R"
        
        # get view information from DICOM metadata if available
        if dicom_metadata:
            dicom_view = dicom_metadata.get('view_position', '')
            dicom_laterality = dicom_metadata.get('image_laterality', '')
            
            if dicom_view and view == "UNKNOWN":
                if "MLO" in dicom_view.upper() or "ML" in dicom_view.upper():
                    view = "MLO"
                elif "CC" in dicom_view.upper():
                    view = "CC"
            
            if dicom_laterality and laterality == "UNKNOWN":
                if dicom_laterality.upper() in ['L', 'LEFT']:
                    laterality = "L"
                elif dicom_laterality.upper() in ['R', 'RIGHT']:
                    laterality = "R"
        
        return view, laterality
    
    def load_dicom_with_metadata(self, dicom_file: str) -> Tuple[np.ndarray, pydicom.Dataset, Dict]:
        """
        Load DICOM file and extract comprehensive metadata for quality assessment
        """
        try:
            ds = pydicom.dcmread(dicom_file)
            image = ds.pixel_array.astype(np.float32)
            
            # Extract metadata for preprocessing validation
            metadata = {
                'file_size': os.path.getsize(dicom_file),
                'image_shape': image.shape,
                'pixel_spacing': getattr(ds, 'PixelSpacing', None),
                'bits_stored': getattr(ds, 'BitsStored', None),
                'bits_allocated': getattr(ds, 'BitsAllocated', None),
                'photometric_interpretation': getattr(ds, 'PhotometricInterpretation', None),
                'view_position': getattr(ds, 'ViewPosition', None),
                'image_laterality': getattr(ds, 'ImageLaterality', None),
                'manufacturer': getattr(ds, 'Manufacturer', None),
                'study_date': getattr(ds, 'StudyDate', None),
                'acquisition_date': getattr(ds, 'AcquisitionDate', None),
                'window_center': getattr(ds, 'WindowCenter', None),
                'window_width': getattr(ds, 'WindowWidth', None),
                'rescale_intercept': getattr(ds, 'RescaleIntercept', None),
                'rescale_slope': getattr(ds, 'RescaleSlope', None)
            }
            
            return image, ds, metadata
            
        except Exception as e:
            print(f"Error loading DICOM {dicom_file}: {e}")
            return None, None, None
    
    def load_converted_image(self, converted_file: str) -> Tuple[np.ndarray, Dict]:
        """
        Load converted image and extract metadata
        """
        try:
            if converted_file.lower().endswith('.png'):
                image = np.array(Image.open(converted_file))
                if len(image.shape) == 3:  # RGB
                    image = np.mean(image, axis=2)  # Convert to grayscale
            else:
                image = np.array(Image.open(converted_file))
            
            image = image.astype(np.float32)
            
            metadata = {
                'file_size': os.path.getsize(converted_file),
                'image_shape': image.shape,
                'bit_depth': image.dtype,
                'pixel_range': (image.min(), image.max()),
                'file_format': Path(converted_file).suffix
            }
            
            return image, metadata
            
        except Exception as e:
            print(f"Error loading converted image {converted_file}: {e}")
            return None, None
    
    def assess_view_specific_quality(self, image: np.ndarray, view: str, laterality: str) -> Dict[str, float]:
        """
        Assess quality metrics specific to MLO or CC mammographic views
        
        Args:
            image: Preprocessed image array
            view: "MLO", "CC", or "UNKNOWN"
            laterality: "L", "R", or "UNKNOWN"
            
        Returns:
            Dictionary of view-specific quality metrics
        """
        try:
            if view not in ['MLO', 'CC']:
                return {
                    'view_specific_quality': 0.5,
                    'anatomical_structure_preservation': 0.5,
                    'positioning_artifact_score': 0.5
                }
            
            img_norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
            h, w = img_norm.shape
            
            thresholds = self.view_quality_thresholds[view]
            
            aspect_ratio = h / w
            expected_aspect = thresholds['expected_aspect_ratio']
            aspect_score = 1.0 if expected_aspect[0] <= aspect_ratio <= expected_aspect[1] else 0.5
            
            contrast = np.std(img_norm)
            contrast_score = 1.0 if contrast >= thresholds['min_contrast'] else contrast / thresholds['min_contrast']
            
            if view == "MLO":
                # MLO should show pectoral muscle (typically in upper portion)
                upper_region = img_norm[:h//3, :]
                pectoral_muscle_intensity = np.mean(upper_region)
                
                # breast tissue visibility (central and lower regions)
                central_region = img_norm[h//3:2*h//3, w//4:3*w//4]
                breast_tissue_contrast = np.std(central_region)
                
                anatomical_score = min(1.0, (pectoral_muscle_intensity * 2 + breast_tissue_contrast * 3) / 2)
                
            elif view == "CC":
                # CC should show nipple region and bilateral breast tissue
                central_region = img_norm[h//4:3*h//4, w//4:3*w//4]
                nipple_region_contrast = np.std(central_region)
                
                # Check for bilateral tissue representation
                left_half = img_norm[:, :w//2]
                right_half = img_norm[:, w//2:]
                bilateral_balance = 1 - abs(np.mean(left_half) - np.mean(right_half))
                
                anatomical_score = min(1.0, (nipple_region_contrast + bilateral_balance) / 2)
            
            # Check for positioning-related issues
            edge_intensity = np.mean([
                np.mean(img_norm[0, :]),  # Top edge
                np.mean(img_norm[-1, :]),  # Bottom edge
                np.mean(img_norm[:, 0]),  # Left edge
                np.mean(img_norm[:, -1])  # Right edge
            ])
            
            # Check for excessive background (indicating poor positioning)
            background_threshold = np.percentile(img_norm, 5)
            background_area = np.sum(img_norm <= background_threshold) / (h * w)
            
            positioning_score = 1.0 - min(1.0, edge_intensity + background_area * 2)
            positioning_score = max(0.0, positioning_score)
            
            # Calculate local binary pattern for texture analysis
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(img_norm, 8, 1, method='uniform')
            texture_complexity = np.std(lbp) / 10  # Normalize
            
            texture_score = 1.0 if texture_complexity >= thresholds['texture_complexity_min'] else texture_complexity / thresholds['texture_complexity_min']
            
            view_specific_quality = np.mean([aspect_score, contrast_score, texture_score])
            
            return {
                'view_specific_quality': view_specific_quality,
                'anatomical_structure_preservation': anatomical_score,
                'positioning_artifact_score': positioning_score
            }
            
        except Exception as e:
            print(f"Error in view-specific quality assessment: {e}")
            return {
                'view_specific_quality': 0.5,
                'anatomical_structure_preservation': 0.5,
                'positioning_artifact_score': 0.5
            }
    
    def assess_conversion_fidelity(self, original: np.ndarray, converted: np.ndarray) -> Dict[str, float]:
        """
        Assess fidelity of DICOM→PNG conversion using medical image quality metrics
        """
        try:
            # Normalize both images to same range for comparison
            orig_norm = (original - original.min()) / (original.max() - original.min() + 1e-8)
            conv_norm = (converted - converted.min()) / (converted.max() - converted.min() + 1e-8)
            
            if orig_norm.shape != conv_norm.shape:
                from skimage.transform import resize
                conv_norm = resize(conv_norm, orig_norm.shape, preserve_range=True)
            
            # 1. Pixel-level correlation
            pixel_correlation = np.corrcoef(orig_norm.flatten(), conv_norm.flatten())[0, 1]
            pixel_correlation = max(0, pixel_correlation) if not np.isnan(pixel_correlation) else 0
            
            # 2. Structural Similarity Index (SSIM) 
            ssim_score = metrics.structural_similarity(orig_norm, conv_norm, data_range=1.0)
            
            # 3. Histogram similarity using correlation
            hist_orig, _ = np.histogram(orig_norm, bins=256, range=(0, 1))
            hist_conv, _ = np.histogram(conv_norm, bins=256, range=(0, 1))
            hist_correlation = np.corrcoef(hist_orig, hist_conv)[0, 1]
            hist_correlation = max(0, hist_correlation) if not np.isnan(hist_correlation) else 0
            
            # 4. Dynamic range preservation
            orig_range = original.max() - original.min()
            conv_range = converted.max() - converted.min()
            range_preservation = min(conv_range / (orig_range + 1e-8), 1.0)
            
            # 5. Edge preservation 
            orig_edges = filters.sobel(orig_norm)
            conv_edges = filters.sobel(conv_norm)
            edge_correlation = np.corrcoef(orig_edges.flatten(), conv_edges.flatten())[0, 1]
            edge_preservation = max(0, edge_correlation) if not np.isnan(edge_correlation) else 0
            
            # 6. Texture preservation 
            from skimage.feature import local_binary_pattern
            orig_lbp = local_binary_pattern(orig_norm, 8, 1, method='uniform')
            conv_lbp = local_binary_pattern(conv_norm, 8, 1, method='uniform')
            texture_correlation = np.corrcoef(orig_lbp.flatten(), conv_lbp.flatten())[0, 1]
            texture_preservation = max(0, texture_correlation) if not np.isnan(texture_correlation) else 0
            
            return {
                'pixel_value_correlation': pixel_correlation,
                'structural_similarity': ssim_score,
                'histogram_similarity': hist_correlation,
                'dynamic_range_preservation': range_preservation,
                'edge_preservation': edge_preservation,
                'texture_preservation': texture_preservation
            }
            
        except Exception as e:
            print(f"Error in conversion fidelity assessment: {e}")
            return {
                'pixel_value_correlation': 0.0,
                'structural_similarity': 0.0,
                'histogram_similarity': 0.0,
                'dynamic_range_preservation': 0.0,
                'edge_preservation': 0.0,
                'texture_preservation': 0.0
            }
    
    def detect_conversion_artifacts(self, original: np.ndarray, converted: np.ndarray) -> float:
        """
        Detect artifacts introduced during conversion process
        """
        try:
            orig_norm = (original - original.min()) / (original.max() - original.min() + 1e-8)
            conv_norm = (converted - converted.min()) / (converted.max() - converted.min() + 1e-8)
            
            if orig_norm.shape != conv_norm.shape:
                from skimage.transform import resize
                conv_norm = resize(conv_norm, orig_norm.shape, preserve_range=True)
            
            diff_image = np.abs(orig_norm - conv_norm)
            
            # 1. High-frequency artifacts
            high_freq_diff = filters.sobel(diff_image)
            high_freq_artifacts = np.mean(high_freq_diff)
            
            # 2. Blocking artifacts detect 8x8 blocking patterns
            h, w = diff_image.shape
            block_variance = []
            for i in range(0, h-8, 8):
                for j in range(0, w-8, 8):
                    block = diff_image[i:i+8, j:j+8]
                    block_variance.append(np.var(block))
            
            blocking_artifacts = np.std(block_variance) if block_variance else 0
            
            # 3. Noise pattern changes
            orig_noise = np.std(orig_norm - filters.gaussian(orig_norm, sigma=1))
            conv_noise = np.std(conv_norm - filters.gaussian(conv_norm, sigma=1))
            noise_change = abs(orig_noise - conv_noise)
            
            # Combine artifact measures 
            artifact_score = (high_freq_artifacts + blocking_artifacts + noise_change) / 3
            
            quality_score = max(0, 1 - artifact_score * 10)
            
            return quality_score
            
        except Exception as e:
            print(f"Error in artifact detection: {e}")
            return 0.5
    
    def assess_medical_feature_preservation(self, original: np.ndarray, converted: np.ndarray) -> Dict[str, float]:
        """
        Assess preservation of medically relevant features
        """
        try:
            orig_norm = (original - original.min()) / (original.max() - original.min() + 1e-8)
            conv_norm = (converted - converted.min()) / (converted.max() - converted.min() + 1e-8)
            
            if orig_norm.shape != conv_norm.shape:
                from skimage.transform import resize
                conv_norm = resize(conv_norm, orig_norm.shape, preserve_range=True)
            
            # 1. Contrast preservation 
            orig_contrast = np.std(orig_norm)
            conv_contrast = np.std(conv_norm)
            contrast_preservation = min(conv_contrast / (orig_contrast + 1e-8), 1.0)
            
            # 2. Fine detail preservation (for calcifications)
            orig_details = filters.gaussian(orig_norm, sigma=0.5) - filters.gaussian(orig_norm, sigma=2)
            conv_details = filters.gaussian(conv_norm, sigma=0.5) - filters.gaussian(conv_norm, sigma=2)
            detail_correlation = np.corrcoef(orig_details.flatten(), conv_details.flatten())[0, 1]
            detail_preservation = max(0, detail_correlation) if not np.isnan(detail_correlation) else 0
            
            # 3. Background handling 
            orig_bg_mask = orig_norm < np.percentile(orig_norm, 10)
            conv_bg_mask = conv_norm < np.percentile(conv_norm, 10)
            
            orig_bg_std = np.std(orig_norm[orig_bg_mask])
            conv_bg_std = np.std(conv_norm[conv_bg_mask])
            background_consistency = 1 - abs(orig_bg_std - conv_bg_std)
            background_consistency = max(0, background_consistency)
            
            # 4. ROI quality assessment, focus on central region
            h, w = orig_norm.shape
            roi_orig = orig_norm[h//4:3*h//4, w//4:3*w//4]
            roi_conv = conv_norm[h//4:3*h//4, w//4:3*w//4]
            
            roi_ssim = metrics.structural_similarity(roi_orig, roi_conv, data_range=1.0)
            
            return {
                'contrast_preservation': contrast_preservation,
                'diagnostic_feature_preservation': detail_preservation,
                'background_handling': background_consistency,
                'roi_quality': roi_ssim
            }
            
        except Exception as e:
            print(f"Error in medical feature assessment: {e}")
            return {
                'contrast_preservation': 0.5,
                'diagnostic_feature_preservation': 0.5,
                'background_handling': 0.5,
                'roi_quality': 0.5
            }
    
    def assess_metadata_preservation(self, dicom_metadata: Dict, converted_metadata: Dict) -> float:
        """
        Assess how well critical metadata is preserved during conversion
        """
        critical_fields = [
            'image_shape', 'pixel_spacing', 'bits_stored', 
            'view_position', 'image_laterality'
        ]
        
        preserved_count = 0
        total_count = 0
        
        for field in critical_fields:
            total_count += 1
            if field in dicom_metadata and dicom_metadata[field] is not None:
                # shape should be preserved
                if field == 'image_shape':
                    if (dicom_metadata[field] == converted_metadata.get('image_shape') or 
                        dicom_metadata[field][:2] == converted_metadata.get('image_shape', (0,0))[:2]):
                        preserved_count += 1
                else:
                    preserved_count += 0.5  
        
        return preserved_count / total_count if total_count > 0 else 0
    
    def assess_generation_readiness(self, image: np.ndarray, metadata: Dict) -> Dict[str, float]:
        """
        Assess readiness for generative AI model training
        """
        try:
            # 1. Patch extraction quality
            patch_size = 256
            h, w = image.shape
            if h >= patch_size and w >= patch_size:
                patches = []
                for i in range(0, min(h-patch_size, 512), patch_size//2):
                    for j in range(0, min(w-patch_size, 512), patch_size//2):
                        patch = image[i:i+patch_size, j:j+patch_size]
                        patches.append(patch)
                
                if patches:
                    # Assess patch quality consistency
                    patch_stds = [np.std(p) for p in patches]
                    patch_means = [np.mean(p) for p in patches]
                    
                    std_consistency = 1 - (np.std(patch_stds) / (np.mean(patch_stds) + 1e-8))
                    mean_consistency = 1 - (np.std(patch_means) / (np.mean(patch_means) + 1e-8))
                    
                    patch_quality = (std_consistency + mean_consistency) / 2
                else:
                    patch_quality = 0.5
            else:
                patch_quality = 0.2  # Too small for patch extraction
            
            # 2. Normalization consistency
            # Check if image values are in reasonable range
            img_min, img_max = image.min(), image.max()
            if img_min >= 0 and img_max <= 1:
                norm_score = 1.0  # Well normalized
            elif img_min >= 0 and img_max <= 255:
                norm_score = 0.8  # Standard 8-bit range
            else:
                norm_score = 0.5  # May need renormalization
            
            # 3. Training suitability
            detail_score = np.std(image)  # Higher std indicates more detail
            contrast_score = (img_max - img_min) / (img_max + img_min + 1e-8)
            
            training_suitability = min(1.0, (detail_score + contrast_score) / 2)
            
            return {
                'patch_extraction_quality': patch_quality,
                'normalization_consistency': norm_score,
                'training_suitability': training_suitability
            }
            
        except Exception as e:
            print(f"Error in generation readiness assessment: {e}")
            return {
                'patch_extraction_quality': 0.5,
                'normalization_consistency': 0.5,
                'training_suitability': 0.5
            }
    
    def assess_preprocessing_standardization(self, image: np.ndarray, metadata: Dict) -> float:
        """
        Assess how well the preprocessing follows standardization for cross-dataset compatibility
        """
        standardization_score = 0.0
        criteria_count = 0
        
        # 1. Standard image format
        criteria_count += 1
        if metadata.get('file_format', '').lower() in ['.png', '.jpg', '.jpeg']:
            standardization_score += 1
        elif metadata.get('file_format', '').lower() in ['.tiff', '.tif']:
            standardization_score += 0.8
        else:
            standardization_score += 0.3
        
        # 2. Reasonable image size
        criteria_count += 1
        h, w = image.shape
        if 512 <= min(h, w) <= 4096:
            standardization_score += 1
        elif 256 <= min(h, w) < 512:
            standardization_score += 0.7
        else:
            standardization_score += 0.3
        
        # 3. Proper value range
        criteria_count += 1
        img_min, img_max = image.min(), image.max()
        if 0 <= img_min and img_max <= 1:
            standardization_score += 1
        elif 0 <= img_min and img_max <= 255:
            standardization_score += 0.8
        else:
            standardization_score += 0.3
        
        # 4. No obvious artifacts
        criteria_count += 1
        if not np.any(np.isnan(image)) and not np.any(np.isinf(image)):
            standardization_score += 1
        else:
            standardization_score += 0
        
        return standardization_score / criteria_count if criteria_count > 0 else 0
    
    def assess_single_file_pair(self, dicom_file: str, converted_file: str = None) -> PreprocessingQualityMetrics:
        """
        Assess preprocessing quality for a single DICOM→converted file pair
        Now includes view-specific assessment
        """
        try:
            original_image, dicom_ds, dicom_metadata = self.load_dicom_with_metadata(dicom_file)
            if original_image is None:
                return None
            
            # Identify mammography view and laterality
            filename = Path(dicom_file).name
            view, laterality = self.identify_mammography_view(filename, dicom_metadata)
            
            # Initialize metrics
            metrics = PreprocessingQualityMetrics(source_dicom_path=str(dicom_file))
            metrics.mammography_view = view
            metrics.laterality = laterality
            metrics.file_size_dicom = dicom_metadata['file_size']
            metrics.bit_depth_original = dicom_metadata.get('bits_stored', 0)
            
            # assess conversion quality
            if converted_file and os.path.exists(converted_file):
                converted_image, converted_metadata = self.load_converted_image(converted_file)
                if converted_image is not None:
                    metrics.converted_image_path = str(converted_file)
                    metrics.file_size_converted = converted_metadata['file_size']
                    metrics.conversion_ratio = metrics.file_size_converted / (metrics.file_size_dicom + 1e-8)
                    
                    fidelity_metrics = self.assess_conversion_fidelity(original_image, converted_image)
                    metrics.pixel_value_correlation = fidelity_metrics['pixel_value_correlation']
                    metrics.structural_similarity = fidelity_metrics['structural_similarity']
                    metrics.histogram_similarity = fidelity_metrics['histogram_similarity']
                    metrics.dynamic_range_preservation = fidelity_metrics['dynamic_range_preservation']
                    metrics.edge_preservation = fidelity_metrics['edge_preservation']
                    metrics.texture_preservation = fidelity_metrics['texture_preservation']
                    
                    # Assess artifacts
                    metrics.conversion_artifacts = self.detect_conversion_artifacts(original_image, converted_image)
                    
                    # Assess medical features
                    medical_metrics = self.assess_medical_feature_preservation(original_image, converted_image)
                    metrics.diagnostic_feature_preservation = medical_metrics['diagnostic_feature_preservation']
                    metrics.contrast_preservation = medical_metrics['contrast_preservation']
                    metrics.roi_quality = medical_metrics['roi_quality']
                    metrics.background_handling = medical_metrics['background_handling']
                    
                    view_metrics = self.assess_view_specific_quality(converted_image, view, laterality)
                    metrics.view_specific_quality = view_metrics['view_specific_quality']
                    metrics.anatomical_structure_preservation = view_metrics['anatomical_structure_preservation']
                    metrics.positioning_artifact_score = view_metrics['positioning_artifact_score']
                    
                    metrics.dicom_metadata_preserved = self.assess_metadata_preservation(dicom_metadata, converted_metadata)
                    
                    generation_metrics = self.assess_generation_readiness(converted_image, converted_metadata)
                    metrics.patch_extraction_quality = generation_metrics['patch_extraction_quality']
                    metrics.normalization_consistency = generation_metrics['normalization_consistency']
                    metrics.training_suitability = generation_metrics['training_suitability']
                    
                    # assess standardization
                    metrics.preprocessing_standardization = self.assess_preprocessing_standardization(converted_image, converted_metadata)
                    
                    # calculate overall scores 
                    metrics.conversion_quality_score = np.mean([
                        metrics.pixel_value_correlation,
                        metrics.structural_similarity,
                        metrics.edge_preservation,
                        metrics.conversion_artifacts
                    ])
                    
                    metrics.preprocessing_quality_score = np.mean([
                        metrics.conversion_quality_score,
                        metrics.diagnostic_feature_preservation,
                        metrics.contrast_preservation,
                        metrics.view_specific_quality,
                        metrics.dicom_metadata_preserved
                    ])
                    
                    metrics.dataset_readiness_score = np.mean([
                        metrics.preprocessing_quality_score,
                        metrics.patch_extraction_quality,
                        metrics.training_suitability,
                        metrics.anatomical_structure_preservation,
                        metrics.preprocessing_standardization
                    ])
            
            else:
                # Assess original DICOM quality only
                generation_metrics = self.assess_generation_readiness(original_image, dicom_metadata)
                metrics.patch_extraction_quality = generation_metrics['patch_extraction_quality']
                metrics.training_suitability = generation_metrics['training_suitability']
                
                # Assess view-specific quality on original image
                view_metrics = self.assess_view_specific_quality(original_image, view, laterality)
                metrics.view_specific_quality = view_metrics['view_specific_quality']
                metrics.anatomical_structure_preservation = view_metrics['anatomical_structure_preservation']
                metrics.positioning_artifact_score = view_metrics['positioning_artifact_score']
                
                # Basic quality assessment of original
                metrics.preprocessing_quality_score = np.mean([
                    0.7,  # default for DICOM
                    metrics.view_specific_quality
                ])
                metrics.dataset_readiness_score = np.mean([
                    metrics.preprocessing_quality_score,
                    metrics.patch_extraction_quality,
                    metrics.training_suitability,
                    metrics.anatomical_structure_preservation
                ])
            
            return metrics
            
        except Exception as e:
            print(f"Error assessing file pair {dicom_file}: {e}")
            return None
    
    def process_dataset(self, max_files: int = None) -> pd.DataFrame:
        """
        Process entire INbreast dataset for preprocessing quality assessment
        Now includes view-specific processing and reporting
        """
        results = []
        
        dicom_files = list(self.dicom_path.glob("*.dcm"))
        if max_files:
            dicom_files = dicom_files[:max_files]
        
        print(f"Processing {len(dicom_files)} DICOM files for preprocessing quality assessment...")
        print("Analyzing MLO and CC views separately for mammography-specific quality metrics...")
        
        view_counts = {'MLO': 0, 'CC': 0, 'UNKNOWN': 0}
        
        for i, dicom_file in enumerate(dicom_files):
            if i % 20 == 0:
                print(f"Processing {i+1}/{len(dicom_files)}: {dicom_file.name}")
            
            converted_file = None
            if self.converted_path:
                base_name = dicom_file.stem
                for ext in ['.png', '.jpg', '.jpeg', '.tiff']:
                    potential_file = self.converted_path / f"{base_name}{ext}"
                    if potential_file.exists():
                        converted_file = str(potential_file)
                        break
            
            # Assess quality
            metrics = self.assess_single_file_pair(str(dicom_file), converted_file)
            if metrics:
                result = asdict(metrics)
                result['filename'] = dicom_file.name
                results.append(result)
                
                view_counts[metrics.mammography_view] += 1
        
        df = pd.DataFrame(results)
        
        print(f"\nView Distribution:")
        print(f"  MLO views: {view_counts['MLO']}")
        print(f"  CC views: {view_counts['CC']}")
        print(f"  Unknown views: {view_counts['UNKNOWN']}")
        
        output_file = self.output_path / "inbreast_preprocessing_quality_results.csv"
        df.to_csv(output_file, index=False)
        print(f"Results saved to {output_file}")
        
        return df
    
    def generate_view_specific_analysis(self, results_df: pd.DataFrame):
        """
        Generate view-specific analysis comparing MLO vs CC quality metrics
        """
        output_dir = self.output_path
        
        mlo_results = results_df[results_df['mammography_view'] == 'MLO']
        cc_results = results_df[results_df['mammography_view'] == 'CC']
        
        if len(mlo_results) == 0 or len(cc_results) == 0:
            print("Warning: Missing MLO or CC views for comparison analysis")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('MLO vs CC View Quality Comparison', fontsize=16)
        
        comparison_metrics = [
            'view_specific_quality',
            'anatomical_structure_preservation', 
            'contrast_preservation',
            'training_suitability',
            'conversion_quality_score',
            'dataset_readiness_score'
        ]
        
        for i, metric in enumerate(comparison_metrics):
            row = i // 3
            col = i % 3
            
            if metric in mlo_results.columns and metric in cc_results.columns:
                mlo_data = mlo_results[metric].dropna()
                cc_data = cc_results[metric].dropna()
                
                axes[row, col].hist(mlo_data, bins=15, alpha=0.7, label='MLO', color='blue', density=True)
                axes[row, col].hist(cc_data, bins=15, alpha=0.7, label='CC', color='red', density=True)
                axes[row, col].set_title(f'{metric.replace("_", " ").title()}')
                axes[row, col].set_xlabel('Quality Score')
                axes[row, col].set_ylabel('Density')
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "mlo_vs_cc_quality_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Statistical comparison
        comparison_stats = {}
        for metric in comparison_metrics:
            if metric in mlo_results.columns and metric in cc_results.columns:
                mlo_data = mlo_results[metric].dropna()
                cc_data = cc_results[metric].dropna()
                
                if len(mlo_data) > 0 and len(cc_data) > 0:
                    from scipy import stats as scipy_stats
                    
                    t_stat, p_value = scipy_stats.ttest_ind(mlo_data, cc_data)
                    
                    comparison_stats[metric] = {
                        'mlo_mean': float(mlo_data.mean()),
                        'mlo_std': float(mlo_data.std()),
                        'cc_mean': float(cc_data.mean()),
                        'cc_std': float(cc_data.std()),
                        't_statistic': float(t_stat),
                        'p_value': float(p_value),
                        'significant_difference': bool(p_value < 0.05)
                    }
        
        stats_file = output_dir / "mlo_cc_statistical_comparison.json"
        with open(stats_file, 'w') as f:
            json.dump(comparison_stats, f, indent=2)
        
        return comparison_stats
    
    def generate_quality_report(self, results_df: pd.DataFrame):
        """
        Generate comprehensive preprocessing quality assessment report
        Now includes view-specific analysis
        """
        output_dir = self.output_path
        
        view_stats = self.generate_view_specific_analysis(results_df)
        
        fig, axes = plt.subplots(4, 3, figsize=(18, 20))
        fig.suptitle('INbreast Dataset Preprocessing Quality Assessment - View-Aware Analysis', fontsize=16)
        
        # Row 1: View Distribution and Overall Quality
        view_counts = results_df['mammography_view'].value_counts()
        axes[0, 0].pie(view_counts.values, labels=view_counts.index, autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('View Distribution')
        
        if 'conversion_quality_score' in results_df.columns:
            axes[0, 1].hist(results_df['conversion_quality_score'].dropna(), bins=20, alpha=0.7, color='blue')
            axes[0, 1].set_title('Overall Conversion Quality')
            axes[0, 1].set_xlabel('Quality Score')
            axes[0, 1].set_ylabel('Frequency')
        
        if 'dataset_readiness_score' in results_df.columns:
            axes[0, 2].hist(results_df['dataset_readiness_score'].dropna(), bins=20, alpha=0.7, color='green')
            axes[0, 2].set_title('Dataset Readiness Score')
            axes[0, 2].set_xlabel('Readiness Score')
            axes[0, 2].set_ylabel('Frequency')
        
        # Row 2: Conversion Quality Metrics
        if 'structural_similarity' in results_df.columns:
            axes[1, 0].hist(results_df['structural_similarity'].dropna(), bins=20, alpha=0.7, color='orange')
            axes[1, 0].set_title('Structural Similarity (SSIM)')
            axes[1, 0].set_xlabel('SSIM Score')
            axes[1, 0].set_ylabel('Frequency')
        
        if 'pixel_value_correlation' in results_df.columns:
            axes[1, 1].hist(results_df['pixel_value_correlation'].dropna(), bins=20, alpha=0.7, color='purple')
            axes[1, 1].set_title('Pixel Value Correlation')
            axes[1, 1].set_xlabel('Correlation')
            axes[1, 1].set_ylabel('Frequency')
        
        if 'edge_preservation' in results_df.columns:
            axes[1, 2].hist(results_df['edge_preservation'].dropna(), bins=20, alpha=0.7, color='brown')
            axes[1, 2].set_title('Edge Preservation')
            axes[1, 2].set_xlabel('Preservation Score')
            axes[1, 2].set_ylabel('Frequency')
        
        # Row 3: Medical Quality Metrics
        if 'diagnostic_feature_preservation' in results_df.columns:
            axes[2, 0].hist(results_df['diagnostic_feature_preservation'].dropna(), bins=20, alpha=0.7, color='red')
            axes[2, 0].set_title('Diagnostic Feature Preservation')
            axes[2, 0].set_xlabel('Preservation Score')
            axes[2, 0].set_ylabel('Frequency')
        
        if 'contrast_preservation' in results_df.columns:
            axes[2, 1].hist(results_df['contrast_preservation'].dropna(), bins=20, alpha=0.7, color='cyan')
            axes[2, 1].set_title('Contrast Preservation')
            axes[2, 1].set_xlabel('Preservation Score')
            axes[2, 1].set_ylabel('Frequency')
        
        if 'conversion_artifacts' in results_df.columns:
            axes[2, 2].hist(results_df['conversion_artifacts'].dropna(), bins=20, alpha=0.7, color='magenta')
            axes[2, 2].set_title('Conversion Artifacts (Higher=Better)')
            axes[2, 2].set_xlabel('Artifact Score')
            axes[2, 2].set_ylabel('Frequency')
        
        # Row 4: View-Specific Quality Metrics
        if 'view_specific_quality' in results_df.columns:
            axes[3, 0].hist(results_df['view_specific_quality'].dropna(), bins=20, alpha=0.7, color='gold')
            axes[3, 0].set_title('View-Specific Quality')
            axes[3, 0].set_xlabel('Quality Score')
            axes[3, 0].set_ylabel('Frequency')
        
        if 'anatomical_structure_preservation' in results_df.columns:
            axes[3, 1].hist(results_df['anatomical_structure_preservation'].dropna(), bins=20, alpha=0.7, color='lime')
            axes[3, 1].set_title('Anatomical Structure Preservation')
            axes[3, 1].set_xlabel('Preservation Score')
            axes[3, 1].set_ylabel('Frequency')
        
        if 'training_suitability' in results_df.columns:
            axes[3, 2].hist(results_df['training_suitability'].dropna(), bins=20, alpha=0.7, color='pink')
            axes[3, 2].set_title('Training Suitability')
            axes[3, 2].set_xlabel('Suitability Score')
            axes[3, 2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(output_dir / "preprocessing_quality_distributions_view_aware.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Quality correlation heatmap (including view-specific metrics)
        quality_metrics = [
            'conversion_quality_score', 'preprocessing_quality_score', 'dataset_readiness_score',
            'structural_similarity', 'pixel_value_correlation', 'diagnostic_feature_preservation',
            'contrast_preservation', 'training_suitability', 'preprocessing_standardization',
            'view_specific_quality', 'anatomical_structure_preservation', 'positioning_artifact_score'
        ]
        
        available_metrics = [m for m in quality_metrics if m in results_df.columns]
        if len(available_metrics) > 1:
            correlation_matrix = results_df[available_metrics].corr()
            
            plt.figure(figsize=(14, 12))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
            plt.title('Preprocessing Quality Metrics Correlation Matrix (View-Aware)')
            plt.tight_layout()
            plt.savefig(output_dir / "quality_metrics_correlation_view_aware.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        with open(output_dir / "inbreast_preprocessing_quality_report_view_aware.txt", 'w') as f:
            f.write("INbreast Dataset Preprocessing Quality Assessment Report (View-Aware)\n")
            f.write("="*80 + "\n\n")
            
            f.write("Research Objective: Data Curation and Quality Assessment for Breast Cancer Image Generation\n")
            f.write("Focus: DICOM→PNG conversion quality and preprocessing pipeline validation\n")
            f.write("Medical Standards: Diagnostic imaging quality preservation\n")
            f.write("NEW: View-specific assessment for MLO and CC mammographic projections\n\n")
            
            f.write(f"Dataset Overview:\n")
            f.write(f"Total files processed: {len(results_df)}\n")
            f.write(f"Files with conversion data: {len(results_df[results_df['converted_image_path'] != ''])}\n")
            f.write(f"DICOM-only assessments: {len(results_df[results_df['converted_image_path'] == ''])}\n\n")
            
            view_counts = results_df['mammography_view'].value_counts()
            f.write("Mammographic View Distribution:\n")
            for view, count in view_counts.items():
                percentage = (count / len(results_df)) * 100
                f.write(f"  {view} views: {count} ({percentage:.1f}%)\n")
            f.write("\n")
            
            if 'laterality' in results_df.columns:
                laterality_counts = results_df['laterality'].value_counts()
                f.write("Laterality Distribution:\n")
                for laterality, count in laterality_counts.items():
                    percentage = (count / len(results_df)) * 100
                    f.write(f"  {laterality}: {count} ({percentage:.1f}%)\n")
                f.write("\n")
            
            if view_stats:
                f.write("MLO vs CC Quality Comparison:\n")
                f.write("-" * 40 + "\n")
                
                for metric, stats in view_stats.items():
                    f.write(f"\n{metric.replace('_', ' ').title()}:\n")
                    f.write(f"  MLO: {stats['mlo_mean']:.3f} ± {stats['mlo_std']:.3f}\n")
                    f.write(f"  CC:  {stats['cc_mean']:.3f} ± {stats['cc_std']:.3f}\n")
                    
                    if stats['significant_difference']:
                        f.write(f"  *** Significant difference (p={stats['p_value']:.3f}) ***\n")
                    else:
                        f.write(f"  No significant difference (p={stats['p_value']:.3f})\n")
                
                f.write("\n")
            
            if 'conversion_quality_score' in results_df.columns:
                conversion_data = results_df['conversion_quality_score'].dropna()
                if len(conversion_data) > 0:
                    f.write("DICOM→PNG Conversion Quality Analysis:\n")
                    f.write(f"Mean conversion quality: {conversion_data.mean():.3f}\n")
                    f.write(f"Std conversion quality: {conversion_data.std():.3f}\n")
                    f.write(f"Min conversion quality: {conversion_data.min():.3f}\n")
                    f.write(f"Max conversion quality: {conversion_data.max():.3f}\n\n")
                    
                    # Quality categories
                    excellent = len(conversion_data[conversion_data >= 0.9])
                    good = len(conversion_data[(conversion_data >= 0.7) & (conversion_data < 0.9)])
                    fair = len(conversion_data[(conversion_data >= 0.5) & (conversion_data < 0.7)])
                    poor = len(conversion_data[conversion_data < 0.5])
                    
                    f.write("Conversion Quality Distribution:\n")
                    f.write(f"Excellent (≥0.9): {excellent} ({excellent/len(conversion_data)*100:.1f}%)\n")
                    f.write(f"Good (0.7-0.9): {good} ({good/len(conversion_data)*100:.1f}%)\n")
                    f.write(f"Fair (0.5-0.7): {fair} ({fair/len(conversion_data)*100:.1f}%)\n")
                    f.write(f"Poor (<0.5): {poor} ({poor/len(conversion_data)*100:.1f}%)\n\n")
            
            if 'view_specific_quality' in results_df.columns:
                view_quality_data = results_df['view_specific_quality'].dropna()
                anatomical_data = results_df['anatomical_structure_preservation'].dropna()
                
                if len(view_quality_data) > 0:
                    f.write("View-Specific Quality Analysis:\n")
                    f.write(f"Mean view-specific quality: {view_quality_data.mean():.3f}\n")
                    f.write(f"Mean anatomical preservation: {anatomical_data.mean():.3f}\n")
                    
                    for view in ['MLO', 'CC']:
                        view_subset = results_df[results_df['mammography_view'] == view]
                        if len(view_subset) > 0:
                            view_quality_subset = view_subset['view_specific_quality'].dropna()
                            if len(view_quality_subset) > 0:
                                f.write(f"{view} view quality: {view_quality_subset.mean():.3f} ± {view_quality_subset.std():.3f}\n")
                    
                    view_excellent = len(view_quality_data[view_quality_data >= 0.8])
                    f.write(f"Excellent view-specific quality (≥0.8): {view_excellent}/{len(view_quality_data)} ({view_excellent/len(view_quality_data)*100:.1f}%)\n\n")
            
            if 'diagnostic_feature_preservation' in results_df.columns:
                diag_data = results_df['diagnostic_feature_preservation'].dropna()
                contrast_data = results_df['contrast_preservation'].dropna()
                
                if len(diag_data) > 0:
                    f.write("Medical Quality Preservation Analysis:\n")
                    f.write(f"Mean diagnostic feature preservation: {diag_data.mean():.3f}\n")
                    f.write(f"Mean contrast preservation: {contrast_data.mean():.3f}\n")
                    f.write(f"Features well preserved (≥0.8): {len(diag_data[diag_data >= 0.8])}/{len(diag_data)} ({len(diag_data[diag_data >= 0.8])/len(diag_data)*100:.1f}%)\n")
                    f.write(f"Contrast well preserved (≥0.8): {len(contrast_data[contrast_data >= 0.8])}/{len(contrast_data)} ({len(contrast_data[contrast_data >= 0.8])/len(contrast_data)*100:.1f}%)\n\n")
            
            if 'dataset_readiness_score' in results_df.columns:
                readiness_data = results_df['dataset_readiness_score'].dropna()
                training_data = results_df['training_suitability'].dropna()
                
                if len(readiness_data) > 0:
                    f.write("Dataset Readiness for AI Training:\n")
                    f.write(f"Mean dataset readiness: {readiness_data.mean():.3f}\n")
                    f.write(f"Mean training suitability: {training_data.mean():.3f}\n")
                    
                    ready_for_training = len(readiness_data[readiness_data >= 0.7])
                    f.write(f"Files ready for training (≥0.7): {ready_for_training}/{len(readiness_data)} ({ready_for_training/len(readiness_data)*100:.1f}%)\n")
                    
                    excellent_training = len(training_data[training_data >= 0.8])
                    f.write(f"Excellent training quality (≥0.8): {excellent_training}/{len(training_data)} ({excellent_training/len(training_data)*100:.1f}%)\n\n")
            
            if 'file_size_dicom' in results_df.columns:
                dicom_sizes = results_df['file_size_dicom'] / (1024*1024)  # Convert to MB
                f.write("File Size Analysis:\n")
                f.write(f"Mean DICOM size: {dicom_sizes.mean():.2f} MB\n")
                f.write(f"DICOM size range: {dicom_sizes.min():.2f} - {dicom_sizes.max():.2f} MB\n")
                
                if 'file_size_converted' in results_df.columns:
                    converted_sizes = results_df[results_df['file_size_converted'] > 0]['file_size_converted'] / (1024*1024)
                    if len(converted_sizes) > 0:
                        f.write(f"Mean converted size: {converted_sizes.mean():.2f} MB\n")
                        f.write(f"Average compression ratio: {results_df['conversion_ratio'].mean():.2f}\n")
                f.write("\n")
            
            f.write("View-Specific Preprocessing Issues:\n")
            
            for view in ['MLO', 'CC']:
                view_subset = results_df[results_df['mammography_view'] == view]
                if len(view_subset) > 0:
                    f.write(f"\n{view} View Issues:\n")
                    
                    if 'view_specific_quality' in view_subset.columns:
                        low_view_quality = view_subset[view_subset['view_specific_quality'] < 0.5]
                        if len(low_view_quality) > 0:
                            f.write(f"  ⚠ {len(low_view_quality)} {view} files with poor view-specific quality (<0.5)\n")
                    
                    # Poor anatomical preservation
                    if 'anatomical_structure_preservation' in view_subset.columns:
                        poor_anatomy = view_subset[view_subset['anatomical_structure_preservation'] < 0.6]
                        if len(poor_anatomy) > 0:
                            f.write(f"  ⚠ {len(poor_anatomy)} {view} files with poor anatomical preservation (<0.6)\n")
                    
                    # Positioning artifacts
                    if 'positioning_artifact_score' in view_subset.columns:
                        positioning_issues = view_subset[view_subset['positioning_artifact_score'] < 0.5]
                        if len(positioning_issues) > 0:
                            f.write(f"  ⚠ {len(positioning_issues)} {view} files with positioning artifacts (<0.5)\n")
            
            f.write("\n")
            
            f.write("View-Aware Recommendations for Dataset Improvement:\n")
            f.write("1. View-Specific Preprocessing Optimization:\n")
            
            if view_stats:
                for metric, stats in view_stats.items():
                    if stats['significant_difference']:
                        if stats['mlo_mean'] > stats['cc_mean']:
                            f.write(f"   - CC views need improvement in {metric.replace('_', ' ')}\n")
                        else:
                            f.write(f"   - MLO views need improvement in {metric.replace('_', ' ')}\n")
            
            f.write("\n5. Dataset Curation by View:\n")
            if 'dataset_readiness_score' in results_df.columns:
                mlo_ready = len(results_df[(results_df['mammography_view'] == 'MLO') & (results_df['dataset_readiness_score'] >= 0.7)])
                cc_ready = len(results_df[(results_df['mammography_view'] == 'CC') & (results_df['dataset_readiness_score'] >= 0.7)])
                f.write(f"   - Include {mlo_ready} high-quality MLO files in training set\n")
                f.write(f"   - Include {cc_ready} high-quality CC files in training set\n")
            
        print(f"Quality report generated in {output_dir}")
    
    def create_view_aware_filtered_dataset_list(self, results_df: pd.DataFrame, 
                                               quality_threshold: float = 0.7) -> Dict[str, List[str]]:
        """
        Create filtered dataset lists based on quality thresholds and view types for research use
        """
        filtered_lists = {
            'mlo_high_quality_training': [],
            'mlo_medium_quality_validation': [],
            'mlo_low_quality_exclude': [],
            'cc_high_quality_training': [],
            'cc_medium_quality_validation': [],
            'cc_low_quality_exclude': [],
            'unknown_view_files': [],
            'preprocessing_issues': []
        }
        
        for _, row in results_df.iterrows():
            filename = row['filename']
            view = row.get('mammography_view', 'UNKNOWN')
            readiness_score = row.get('dataset_readiness_score', 0)
            view_quality = row.get('view_specific_quality', 0)
            
            combined_score = (readiness_score + view_quality) / 2
            
            if view == 'MLO':
                if combined_score >= 0.8:
                    filtered_lists['mlo_high_quality_training'].append(filename)
                elif combined_score >= quality_threshold:
                    filtered_lists['mlo_medium_quality_validation'].append(filename)
                elif combined_score >= 0.4:
                    filtered_lists['mlo_low_quality_exclude'].append(filename)
                else:
                    filtered_lists['preprocessing_issues'].append(filename)
            elif view == 'CC':
                if combined_score >= 0.8:
                    filtered_lists['cc_high_quality_training'].append(filename)
                elif combined_score >= quality_threshold:
                    filtered_lists['cc_medium_quality_validation'].append(filename)
                elif combined_score >= 0.4:
                    filtered_lists['cc_low_quality_exclude'].append(filename)
                else:
                    filtered_lists['preprocessing_issues'].append(filename)
            else:
                filtered_lists['unknown_view_files'].append(filename)
        
        output_dir = self.output_path
        for list_name, file_list in filtered_lists.items():
            list_file = output_dir / f"{list_name}_files.txt"
            with open(list_file, 'w') as f:
                for filename in file_list:
                    f.write(f"{filename}\n")
        
        summary_file = output_dir / "view_aware_dataset_curation_summary.json"
        summary = {
            'total_files': len(results_df),
            'mlo_high_quality_count': len(filtered_lists['mlo_high_quality_training']),
            'mlo_medium_quality_count': len(filtered_lists['mlo_medium_quality_validation']),
            'mlo_low_quality_count': len(filtered_lists['mlo_low_quality_exclude']),
            'cc_high_quality_count': len(filtered_lists['cc_high_quality_training']),
            'cc_medium_quality_count': len(filtered_lists['cc_medium_quality_validation']),
            'cc_low_quality_count': len(filtered_lists['cc_low_quality_exclude']),
            'unknown_view_count': len(filtered_lists['unknown_view_files']),
            'preprocessing_issues_count': len(filtered_lists['preprocessing_issues']),
            'quality_threshold_used': quality_threshold,
            'recommended_mlo_training_set_size': len(filtered_lists['mlo_high_quality_training']),
            'recommended_cc_training_set_size': len(filtered_lists['cc_high_quality_training']),
            'total_recommended_training_size': len(filtered_lists['mlo_high_quality_training']) + len(filtered_lists['cc_high_quality_training']),
            'mlo_cc_balance_ratio': len(filtered_lists['mlo_high_quality_training']) / (len(filtered_lists['cc_high_quality_training']) + 1e-8)
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        mlo_total = len(filtered_lists['mlo_high_quality_training']) + len(filtered_lists['mlo_medium_quality_validation'])
        cc_total = len(filtered_lists['cc_high_quality_training']) + len(filtered_lists['cc_medium_quality_validation'])
        
        if mlo_total > 0 and cc_total > 0:
            balance_ratio = min(mlo_total, cc_total) / max(mlo_total, cc_total)
            print(f"  MLO/CC balance ratio: {balance_ratio:.2f} (1.0 = perfect balance)")
            
            if balance_ratio < 0.8:
                print(f"  ⚠ Warning: Unbalanced MLO/CC representation. Consider adjusting quality thresholds.")
        
        return filtered_lists


if __name__ == "__main__":
    assessor = INbreastPreprocessingQualityAssessment(
        dicom_path="/Users/asmar/Projects/Research_Inbreast/INbreast Release 1.0/AllDICOMs",
        converted_path="/Users/asmar/Projects/Research_Inbreast/INbreast Release 1.0/AllPNGs",  # Optional
        output_path="inbreast_preprocessing_assessment_view_aware"
    )
    
    results_df = assessor.process_dataset(max_files=500)  # Limit for testing
    
    assessor.generate_quality_report(results_df)
    
    filtered_datasets = assessor.create_view_aware_filtered_dataset_list(results_df, quality_threshold=0.7)
    
    print(f"\nView-Aware Dataset Quality Assessment Complete!")
    print(f"Total files analyzed: {len(results_df)}")
    
    view_counts = results_df['mammography_view'].value_counts()
    print(f"View distribution:")
    for view, count in view_counts.items():
        print(f"  {view}: {count} files ({count/len(results_df)*100:.1f}%)")
    
    if 'conversion_quality_score' in results_df.columns:
        avg_conversion = results_df['conversion_quality_score'].mean()
        print(f"Average conversion quality: {avg_conversion:.3f}")
    
    if 'view_specific_quality' in results_df.columns:
        avg_view_quality = results_df['view_specific_quality'].mean()
        print(f"Average view-specific quality: {avg_view_quality:.3f}")
        
        for view in ['MLO', 'CC']:
            view_subset = results_df[results_df['mammography_view'] == view]
            if len(view_subset) > 0:
                view_quality = view_subset['view_specific_quality'].mean()
                print(f"Average {view} quality: {view_quality:.3f}")
    
    if 'dataset_readiness_score' in results_df.columns:
        avg_readiness = results_df['dataset_readiness_score'].mean()
        print(f"Average dataset readiness: {avg_readiness:.3f}")
        
        ready_count = len(results_df[results_df['dataset_readiness_score'] >= 0.7])
        print(f"Files ready for training: {ready_count}/{len(results_df)} ({ready_count/len(results_df)*100:.1f}%)")
    