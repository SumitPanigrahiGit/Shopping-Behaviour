#!/usr/bin/env python
"""
Main script to run the complete shopper behavior analysis
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import modules
from data_loader import load_data, get_basic_info
from preprocessor import DataPreprocessor
from segmenter import CustomerSegmenter
from persona_generator import PersonaGenerator
from insights_engine import InsightsEngine
from visualizer import Visualizer

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        'data/processed',
        'models',
        'outputs/visualizations',
        'outputs/reports'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")

def main():
    """Main execution function"""
    
    print("\n" + "="*80)
    print("🛍 SHOPPER BEHAVIOR ANALYSIS PIPELINE")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    # Create directories
    create_directories()
    
    # Step 1: Load Data
    print("\n" + "-"*40)
    print("STEP 1: LOADING DATA")
    print("-"*40)
    
    df = load_data('data/raw/shopping_trends.csv')
    basic_info = get_basic_info(df)
    
    print("\n📊 Dataset Overview:")
    for key, value in basic_info.items():
        print(f"   • {key}: {value}")
    
    # Step 2: Preprocess Data
    print("\n" + "-"*40)
    print("STEP 2: PREPROCESSING DATA")
    print("-"*40)
    
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df)
    df_feat = preprocessor.create_features(df_clean)
    X_scaled, features = preprocessor.prepare_ml_features(df_feat)
    
    # Save preprocessor
    preprocessor.save_preprocessor('models/preprocessor.pkl')
    
    # Step 3: Segment Customers
    print("\n" + "-"*40)
    print("STEP 3: SEGMENTING CUSTOMERS")
    print("-"*40)
    
    segmenter = CustomerSegmenter(n_segments=5)
    
    # Find optimal k
    optimal_k = segmenter.find_optimal_k(X_scaled, max_k=8)
    
    # Use optimal k (or force 5 for consistency)
    segmenter.n_segments = 5
    df_segmented = segmenter.fit(X_scaled, df_clean)
    df_segmented, segment_profiles = segmenter.name_segments(df_segmented)
    
    # Save model
    segmenter.save_model('models/kmeans_model.pkl')
    
    # Save segmented data
    df_segmented.to_csv('data/processed/analyzed_data.csv', index=False)
    segment_profiles.to_csv('data/processed/segment_profiles.csv')
    
    print("\n📈 Segment Profiles:")
    print(segment_profiles.to_string())
    
    # Step 4: Generate Personas
    print("\n" + "-"*40)
    print("STEP 4: GENERATING CUSTOMER PERSONAS")
    print("-"*40)
    
    persona_gen = PersonaGenerator()
    personas, behaviors = persona_gen.generate_all_personas(df_segmented, segment_profiles)
    persona_gen.save_personas(personas, 'outputs/reports/segment_descriptions.txt')
    
    # Step 5: Generate Insights
    print("\n" + "-"*40)
    print("STEP 5: GENERATING BUSINESS INSIGHTS")
    print("-"*40)
    
    insights_engine = InsightsEngine()
    report = insights_engine.generate_business_insights_report(df_segmented)
    insights_engine.save_insights(report, 'outputs/reports/marketing_insights')
    
    # Step 6: Create Visualizations
    print("\n" + "-"*40)
    print("STEP 6: CREATING VISUALIZATIONS")
    print("-"*40)
    
    viz = Visualizer()
    viz.create_all_visualizations(df_segmented, 'outputs/visualizations/')
    
    # Final Summary
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n📁 Output files:")
    print("   • data/processed/analyzed_data.csv - Data with segment labels")
    print("   • data/processed/segment_profiles.csv - Segment characteristics")
    print("   • models/kmeans_model.pkl - Trained segmentation model")
    print("   • models/preprocessor.pkl - Data preprocessor")
    print("   • outputs/reports/segment_descriptions.txt - Customer personas")
    print("   • outputs/reports/marketing_insights_*.csv - Insights and recommendations")
    print("   • outputs/visualizations/ - All charts and graphs")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()