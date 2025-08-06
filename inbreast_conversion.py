"""
INbreast DICOM to PNG Converter
===============================

This module converts INbreast DICOM files to PNG format for preprocessing quality assessment.
Part of the research project for evaluating DICOM→PNG conversion quality and preprocessing 
pipeline effectiveness for generative AI model training.

Research Focus:
- DICOM→PNG conversion pipeline implementation
- Conversion quality preservation assessment
- Preprocessing pipeline validation
- Cross-dataset compatibility preparation

"""

import os
import numpy as np
import pandas as pd
import pydicom
from pathlib import Path
from PIL import Image
import cv2
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class INbreastDICOMConverter:
    """
    DICOM to PNG converter for INbreast dataset with quality preservation focus
    """
    
    def __init__(self, dicom_path: str, output_path: str, preserve_bit_depth: bool = True):
        """
        Initialize INbreast DICOM converter
        
        Args:
            dicom_path: Path to INbreast DICOM files
            output_path: Path for converted PNG files
            preserve_bit_depth: Whether to preserve original bit depth in conversion
        """
        self.dicom_path = Path(dicom_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.preserve_bit_depth = preserve_bit_depth
        
        self.conversion_log = []
        self.conversion_stats = {
            'total_files': 0,
            'successful_conversions': 0,
            'failed_conversions': 0,
            'view_counts': {'MLO': 0, 'CC': 0, 'Unknown': 0}
        }
        
        print("INbreast DICOM→PNG Converter Initialized")
        print("Research Focus: Conversion quality assessment for preprocessing pipeline")
        
    def identify_view_from_filename(self, filename: str) -> Tuple[str, str]:
        """
        Identify mammography view and laterality from INbreast filename
        """
        filename_upper = filename.upper()
        
        # Extract view information
        view = "Unknown"
        if "ML" in filename_upper or "MLO" in filename_upper:
            view = "MLO"
        elif "CC" in filename_upper:
            view = "CC"
        
        # Extract laterality
        laterality = "Unknown"
        if "_L" in filename_upper or "_LEFT" in filename_upper:
            laterality = "L"
        elif "_R" in filename_upper or "_RIGHT" in filename_upper:
            laterality = "R"
        
        return view, laterality
    
    def load_and_preprocess_dicom(self, dicom_file: str) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """
        Load DICOM file and extract metadata for conversion
        """
        try:
            # Load DICOM
            ds = pydicom.dcmread(dicom_file)
            image = ds.pixel_array.astype(np.float64)
            
            # Handle photometric interpretation
            if hasattr(ds, 'PhotometricInterpretation'):
                if ds.PhotometricInterpretation == 'MONOCHROME1':
                    # Invert for MONOCHROME1 (dark is high value)
                    image = np.max(image) - image
            
            # Extract conversion metadata
            metadata = {
                'original_shape': image.shape,
                'original_dtype': str(image.dtype),
                'bits_stored': getattr(ds, 'BitsStored', None),
                'bits_allocated': getattr(ds, 'BitsAllocated', None),
                'pixel_spacing': getattr(ds, 'PixelSpacing', None),
                'photometric_interpretation': getattr(ds, 'PhotometricInterpretation', None),
                'rescale_intercept': getattr(ds, 'RescaleIntercept', 0),
                'rescale_slope': getattr(ds, 'RescaleSlope', 1),
                'window_center': getattr(ds, 'WindowCenter', None),
                'window_width': getattr(ds, 'WindowWidth', None),
                'view_position': getattr(ds, 'ViewPosition', None),
                'image_laterality': getattr(ds, 'ImageLaterality', None),
                'manufacturer': getattr(ds, 'Manufacturer', None)
            }
            
            return image, metadata
            
        except Exception as e:
            print(f"Error loading DICOM {dicom_file}: {e}")
            return None, None
    
    def normalize_image_for_conversion(self, image: np.ndarray, metadata: dict, 
                                     method: str = 'full_range') -> np.ndarray:
        """
        Normalize image for PNG conversion while preserving medical information
        
        Args:
            image: Raw DICOM pixel array
            metadata: DICOM metadata
            method: Normalization method ('full_range', 'window_level', 'percentile')
        """
        if method == 'window_level' and metadata.get('window_center') and metadata.get('window_width'):
            # Use DICOM window/level settings
            center = float(metadata['window_center'][0] if isinstance(metadata['window_center'], list) 
                          else metadata['window_center'])
            width = float(metadata['window_width'][0] if isinstance(metadata['window_width'], list) 
                         else metadata['window_width'])
            
            lower = center - width / 2
            upper = center + width / 2
            
            # Apply window/level
            image_normalized = np.clip((image - lower) / (upper - lower), 0, 1)
            
        elif method == 'percentile':
            # Use percentile normalization (robust to outliers)
            p1, p99 = np.percentile(image, [1, 99])
            image_normalized = np.clip((image - p1) / (p99 - p1), 0, 1)
            
        else:  # 'full_range'
            # Full range normalization
            image_min, image_max = image.min(), image.max()
            if image_max > image_min:
                image_normalized = (image - image_min) / (image_max - image_min)
            else:
                image_normalized = np.zeros_like(image)
        
        return image_normalized
    
    def convert_to_png(self, image: np.ndarray, output_file: str, 
                      bit_depth: int = 16) -> bool:
        """
        Convert normalized image to PNG format
        
        Args:
            image: Normalized image (0-1 range)
            output_file: Output PNG file path
            bit_depth: PNG bit depth (8 or 16)
        """
        try:
            if bit_depth == 16:
                # Convert to 16-bit PNG for maximum quality preservation
                image_16bit = (image * 65535).astype(np.uint16)
                
                # Save using PIL for 16-bit PNG support
                pil_image = Image.fromarray(image_16bit, mode='I;16')
                pil_image.save(output_file, 'PNG')
                
            else:  # 8-bit
                # Convert to 8-bit PNG
                image_8bit = (image * 255).astype(np.uint8)
                
                # Save using PIL
                pil_image = Image.fromarray(image_8bit, mode='L')
                pil_image.save(output_file, 'PNG')
            
            return True
            
        except Exception as e:
            print(f"Error saving PNG {output_file}: {e}")
            return False
    
    def convert_single_dicom(self, dicom_file: str, normalization_method: str = 'full_range') -> dict:
        """
        Convert a single DICOM file to PNG and return conversion info
        """
        try:
            # Extract filename information
            dicom_path = Path(dicom_file)
            view, laterality = self.identify_view_from_filename(dicom_path.name)
            
            # Create output filename
            output_filename = dicom_path.stem + '.png'
            output_file = self.output_path / output_filename
            
            # Load DICOM
            image, metadata = self.load_and_preprocess_dicom(dicom_file)
            if image is None:
                return {
                    'filename': dicom_path.name,
                    'status': 'failed',
                    'error': 'Failed to load DICOM',
                    'view': view,
                    'laterality': laterality
                }
            
            # Normalize image
            normalized_image = self.normalize_image_for_conversion(image, metadata, normalization_method)
            
            # Determine bit depth for conversion
            original_bits = metadata.get('bits_stored', 16)
            png_bit_depth = 16 if self.preserve_bit_depth and original_bits > 8 else 8
            
            # Convert to PNG
            success = self.convert_to_png(normalized_image, str(output_file), png_bit_depth)
            
            if success:
                conversion_info = {
                    'filename': dicom_path.name,
                    'output_filename': output_filename,
                    'status': 'success',
                    'view': view,
                    'laterality': laterality,
                    'original_shape': metadata['original_shape'],
                    'original_bits': original_bits,
                    'png_bit_depth': png_bit_depth,
                    'normalization_method': normalization_method,
                    'file_size_dicom': os.path.getsize(dicom_file),
                    'file_size_png': os.path.getsize(output_file),
                    'compression_ratio': os.path.getsize(output_file) / os.path.getsize(dicom_file),
                    'metadata_preserved': {
                        'pixel_spacing': metadata.get('pixel_spacing'),
                        'view_position': metadata.get('view_position'),
                        'manufacturer': metadata.get('manufacturer')
                    }
                }
                
                self.conversion_stats['successful_conversions'] += 1
                self.conversion_stats['view_counts'][view] += 1
                
                return conversion_info
            else:
                return {
                    'filename': dicom_path.name,
                    'status': 'failed',
                    'error': 'PNG conversion failed',
                    'view': view,
                    'laterality': laterality
                }
                
        except Exception as e:
            print(f"Error converting {dicom_file}: {e}")
            return {
                'filename': Path(dicom_file).name,
                'status': 'failed',
                'error': str(e),
                'view': 'Unknown',
                'laterality': 'Unknown'
            }
    
    def convert_dataset(self, normalization_method: str = 'full_range', 
                       max_files: int = None) -> pd.DataFrame:
        """
        Convert entire INbreast dataset from DICOM to PNG
        
        Args:
            normalization_method: 'full_range', 'window_level', or 'percentile'
            max_files: Maximum number of files to convert (None for all)
        """
        # Find all DICOM files
        dicom_files = list(self.dicom_path.glob("*.dcm"))
        if max_files:
            dicom_files = dicom_files[:max_files]
        
        self.conversion_stats['total_files'] = len(dicom_files)
        
        print(f"Converting {len(dicom_files)} INbreast DICOM files to PNG...")
        print(f"Output directory: {self.output_path}")
        print(f"Normalization method: {normalization_method}")
        print(f"Bit depth preservation: {self.preserve_bit_depth}")
        
        conversion_results = []
        
        for i, dicom_file in enumerate(dicom_files):
            if i % 50 == 0:
                print(f"Converting {i+1}/{len(dicom_files)}: {dicom_file.name}")
            
            result = self.convert_single_dicom(str(dicom_file), normalization_method)
            conversion_results.append(result)
            self.conversion_log.append(result)
            
            if result['status'] == 'failed':
                self.conversion_stats['failed_conversions'] += 1
        
        results_df = pd.DataFrame(conversion_results)
        
        log_file = self.output_path / "inbreast_conversion_log.csv"
        results_df.to_csv(log_file, index=False)
        
        self.print_conversion_summary()
        
        return results_df
    
    def print_conversion_summary(self):
        """Print conversion summary statistics"""
        stats = self.conversion_stats
        
        print(f"\n" + "="*60)
        print(f"INbreast DICOM→PNG Conversion Summary")
        print(f"="*60)
        print(f"Total files processed: {stats['total_files']}")
        print(f"Successful conversions: {stats['successful_conversions']}")
        print(f"Failed conversions: {stats['failed_conversions']}")
        print(f"Success rate: {stats['successful_conversions']/stats['total_files']*100:.1f}%")
        
        for view, count in stats['view_counts'].items():
            print(f"  {view}: {count} files")
        
        if self.conversion_log:
            successful_conversions = [c for c in self.conversion_log if c['status'] == 'success']
            if successful_conversions:
                compression_ratios = [c['compression_ratio'] for c in successful_conversions 
                                    if 'compression_ratio' in c]
                if compression_ratios:
                    avg_compression = sum(compression_ratios) / len(compression_ratios)
                    print(f"\nFile Size Analysis:")
                    print(f"Average compression ratio: {avg_compression:.3f}")
                
                bit_depths = [c['png_bit_depth'] for c in successful_conversions 
                             if 'png_bit_depth' in c]
                if bit_depths:
                    print(f"PNG bit depths used: {set(bit_depths)}")
        
        print(f"\nOutput directory: {self.output_path}")
        print(f"Conversion log saved: {self.output_path}/inbreast_conversion_log.csv")
    
    def create_conversion_report(self, results_df: pd.DataFrame):
        report_file = self.output_path / "inbreast_conversion_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("INbreast DICOM→PNG Conversion Quality Report\n")
            f.write("="*55 + "\n\n")
            
            f.write("Research Objective: DICOM→PNG conversion for preprocessing quality assessment\n")
            f.write("Dataset: INbreast mammography database\n")
            f.write("Conversion Focus: Medical quality preservation during format conversion\n\n")
            
            successful = results_df[results_df['status'] == 'success']
            failed = results_df[results_df['status'] == 'failed']
            
            f.write(f"Conversion Statistics:\n")
            f.write(f"Total files: {len(results_df)}\n")
            f.write(f"Successful: {len(successful)} ({len(successful)/len(results_df)*100:.1f}%)\n")
            f.write(f"Failed: {len(failed)} ({len(failed)/len(results_df)*100:.1f}%)\n\n")
            
            if len(successful) > 0:
                view_counts = successful['view'].value_counts()
                f.write(f"View Distribution:\n")
                for view, count in view_counts.items():
                    f.write(f"  {view}: {count} files\n")
                f.write("\n")
                
                if 'file_size_dicom' in successful.columns and 'file_size_png' in successful.columns:
                    avg_dicom_size = successful['file_size_dicom'].mean() / (1024*1024)  # MB
                    avg_png_size = successful['file_size_png'].mean() / (1024*1024)  # MB
                    avg_compression = successful['compression_ratio'].mean()
                    
                    f.write(f"File Size Analysis:\n")
                    f.write(f"Average DICOM size: {avg_dicom_size:.2f} MB\n")
                    f.write(f"Average PNG size: {avg_png_size:.2f} MB\n")
                    f.write(f"Average compression ratio: {avg_compression:.3f}\n\n")
                
                # Bit depth analysis
                if 'png_bit_depth' in successful.columns:
                    bit_depth_counts = successful['png_bit_depth'].value_counts()
                    f.write(f"PNG Bit Depth Distribution:\n")
                    for depth, count in bit_depth_counts.items():
                        f.write(f"  {depth}-bit: {count} files\n")
                    f.write("\n")
            
            if len(failed) > 0:
                f.write(f"Failed Conversions Analysis:\n")
                error_counts = failed['error'].value_counts()
                for error, count in error_counts.items():
                    f.write(f"  {error}: {count} files\n")
                f.write("\n")
            
        
        print(f"Detailed conversion report saved: {report_file}")


def convert_inbreast_dataset(dicom_path: str, output_path: str, 
                           normalization_method: str = 'full_range',
                           preserve_bit_depth: bool = True,
                           max_files: int = None) -> pd.DataFrame:
    """
    Convenience function to convert INbreast dataset
    
    Args:
        dicom_path: Path to INbreast DICOM files
        output_path: Output path for PNG files
        normalization_method: 'full_range', 'window_level', or 'percentile'
        preserve_bit_depth: Whether to preserve original bit depth
        max_files: Maximum files to convert (None for all)
    
    Returns:
        DataFrame with conversion results
    """
    converter = INbreastDICOMConverter(dicom_path, output_path, preserve_bit_depth)
    results_df = converter.convert_dataset(normalization_method, max_files)
    converter.create_conversion_report(results_df)
    
    return results_df


if __name__ == "__main__":
    print("="*60)
    print("INbreast DICOM→PNG Conversion for Research Project")
    print("="*60)
    
    dicom_path = "/Users/asmar/Projects/Research_Inbreast/INbreast Release 1.0/AllDICOMs"
    output_path = "/Users/asmar/Projects/Research_Inbreast/INbreast Release 1.0/AllPNGs"
    
    results_df = convert_inbreast_dataset(
        dicom_path=dicom_path,
        output_path=output_path,
        normalization_method='full_range',  # Preserves full dynamic range
        preserve_bit_depth=True,            # Use 16-bit PNG for quality
        max_files=None                      # Convert all files
    )
    
    print(f"\nConversion completed!")