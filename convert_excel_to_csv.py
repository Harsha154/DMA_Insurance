#!/usr/bin/env python3
"""
Convert Excel file to CSV format
"""

import pandas as pd
import os

def convert_excel_to_csv():
    """Convert the Excel file to CSV format."""
    
    # Input and output file paths
    excel_file = "dataset_original-description_of_all_features_included_in_training_and_tetsing__1_.xlsx"
    csv_file = "dataset_feature_descriptions.csv"
    
    print(f"Converting {excel_file} to {csv_file}...")
    
    try:
        # Read the Excel file
        # Try to read all sheets first
        excel_data = pd.read_excel(excel_file, sheet_name=None)
        
        print(f"Found {len(excel_data)} sheet(s) in the Excel file:")
        for sheet_name in excel_data.keys():
            print(f"  - {sheet_name}")
        
        # If multiple sheets, let's see what's in each one
        for sheet_name, df in excel_data.items():
            print(f"\nSheet: {sheet_name}")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print("First few rows:")
            print(df.head())
            print("-" * 50)
            
            # Save each sheet as a separate CSV
            sheet_csv_file = f"dataset_feature_descriptions_{sheet_name}.csv"
            df.to_csv(sheet_csv_file, index=False)
            print(f"Saved {sheet_name} to {sheet_csv_file}")
        
        # Also save the first sheet as the main CSV
        first_sheet = list(excel_data.keys())[0]
        main_df = excel_data[first_sheet]
        main_df.to_csv(csv_file, index=False)
        print(f"\nMain CSV file saved as: {csv_file}")
        
        return True
        
    except Exception as e:
        print(f"Error converting Excel file: {e}")
        return False

if __name__ == "__main__":
    convert_excel_to_csv()
