
"""
Data Loading Module
Responsible for loading and initial inspection of the shopping data
"""

import pandas as pd
import os

def load_data(file_path):
    """
    Load the shopping trends CSV file
    
    Args:
        file_path: Path to the CSV file
    
    Returns:
        pandas DataFrame
    """
    print("📂 Loading data...")
    
    # Check if file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Load the data
    df = pd.read_csv(file_path)
    
    print(f"✅ Data loaded successfully!")
    print(f"   Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Columns: {', '.join(df.columns.tolist())}")
    
    return df

def get_basic_info(df):
    """
    Get basic information about the dataset
    
    Args:
        df: DataFrame
    
    Returns:
        Dictionary with basic info
    """
    info = {
        'total_customers': df['Customer ID'].nunique(),
        'age_range': f"{df['Age'].min()} - {df['Age'].max()}",
        'avg_age': round(df['Age'].mean(), 1),
        'avg_purchase': round(df['Purchase Amount (USD)'].mean(), 2),
        'avg_rating': round(df['Review Rating'].mean(), 2),
        'categories': df['Category'].nunique(),
        'locations': df['Location'].nunique()
    }
    
    return info

# Test the module
if __name__ == "__main__":
    # Quick test
    df = load_data("../data/raw/shopping_trends.csv")
    info = get_basic_info(df)
    print("\n📊 Dataset Overview:")
    for key, value in info.items():
        print(f"   {key}: {value}")