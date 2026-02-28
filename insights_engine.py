"""
Insights Engine Module
Generates business insights and recommendations from the analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime

class InsightsEngine:
    def __init__(self):
        self.insights = []
        
    def generate_category_affinity(self, df_segmented):
        """
        Generate category affinity matrix
        """
        print("📊 Calculating category affinities...")
        
        # Create cross-tabulation
        affinity = pd.crosstab(
            df_segmented['Segment_Name'], 
            df_segmented['Category'],
            normalize='index'
        ) * 100
        
        # Round for readability
        affinity = affinity.round(1)
        
        print("✅ Category affinity calculated")
        return affinity
    
    def generate_seasonal_patterns(self, df_segmented):
        """
        Analyze seasonal shopping patterns by segment
        """
        print("🍂 Analyzing seasonal patterns...")
        
        seasonal = pd.crosstab(
            df_segmented['Segment_Name'],
            df_segmented['Season'],
            values=df_segmented['Purchase Amount (USD)'],
            aggfunc='mean'
        ).round(2)
        
        return seasonal
    
    def generate_color_preferences(self, df_segmented):
        """
        Analyze color preferences by segment
        """
        print("🎨 Analyzing color preferences...")
        
        # Get top 3 colors per segment
        color_prefs = {}
        
        for segment in df_segmented['Segment_Name'].unique():
            segment_df = df_segmented[df_segmented['Segment_Name'] == segment]
            top_colors = segment_df['Color'].value_counts().head(3)
            color_prefs[segment] = top_colors
        
        return color_prefs
    
    def generate_payment_insights(self, df_segmented):
        """
        Analyze payment method preferences
        """
        print("💳 Analyzing payment preferences...")
        
        payment_by_segment = pd.crosstab(
            df_segmented['Segment_Name'],
            df_segmented['Payment Method'],
            normalize='index'
        ) * 100
        
        return payment_by_segment.round(1)
    
    def generate_marketing_recommendations(self, df_segmented, affinity, seasonal, color_prefs):
        """
        Generate actionable marketing recommendations
        """
        print("📝 Generating marketing recommendations...")
        
        recommendations = []
        
        for segment in df_segmented['Segment_Name'].unique():
            segment_df = df_segmented[df_segmented['Segment_Name'] == segment]
            
            # Get segment characteristics
            top_category = affinity.loc[segment].idxmax()
            top_category_pct = affinity.loc[segment].max()
            
            top_season = seasonal.loc[segment].idxmax()
            top_season_spend = seasonal.loc[segment].max()
            
            top_colors = color_prefs[segment]
            avg_spend = segment_df['Purchase Amount (USD)'].mean()
            discount_usage = (segment_df['Discount Applied'] == 'Yes').mean() * 100
            
            # Generate recommendations based on characteristics
            recs = []
            
            # Category recommendations
            recs.append(f"Focus on {top_category} products (preferred by {top_category_pct:.1f}% of this segment)")
            
            # Seasonal recommendations
            recs.append(f"Plan major campaigns around {top_season} season (avg spend ${top_season_spend:.2f})")
            
            # Color recommendations
            colors_text = ', '.join([f"{color}" for color in top_colors.index[:2]])
            recs.append(f"Feature products in {colors_text} colors")
            
            # Discount strategy
            if discount_usage > 50:
                recs.append("Offer frequent discounts and promo codes")
            elif discount_usage > 20:
                recs.append("Provide occasional discounts for special occasions")
            else:
                recs.append("Focus on value proposition rather than discounts")
            
            # Email marketing
            if 'Weekly' in segment_df['Frequency of Purchases'].mode().values:
                recs.append("Send weekly newsletters with new arrivals")
            elif 'Monthly' in segment_df['Frequency of Purchases'].mode().values:
                recs.append("Send monthly curated collections")
            else:
                recs.append("Send seasonal campaign emails")
            
            # Bundle recommendations
            if avg_spend < 50:
                recs.append("Create product bundles to increase average order value")
            else:
                recs.append("Highlight premium products and exclusive collections")
            
            recommendations.append({
                'Segment': segment,
                'Size': len(segment_df),
                'Avg Spend': f"${avg_spend:.2f}",
                'Top Category': top_category,
                'Top Season': top_season,
                'Top Colors': ', '.join(top_colors.index[:2]),
                'Discount Usage': f"{discount_usage:.1f}%",
                'Key Recommendations': recs[:3]  # Top 3 recommendations
            })
        
        return pd.DataFrame(recommendations)
    
    def generate_business_insights_report(self, df_segmented):
        """
        Generate a comprehensive business insights report
        """
        print("\n" + "="*80)
        print("📊 GENERATING BUSINESS INSIGHTS REPORT")
        print("="*80)
        
        # Calculate affinities
        affinity = self.generate_category_affinity(df_segmented)
        seasonal = self.generate_seasonal_patterns(df_segmented)
        color_prefs = self.generate_color_preferences(df_segmented)
        payment_insights = self.generate_payment_insights(df_segmented)
        recommendations_df = self.generate_marketing_recommendations(
            df_segmented, affinity, seasonal, color_prefs
        )
        
        # Overall statistics
        total_customers = len(df_segmented)
        total_revenue = df_segmented['Purchase Amount (USD)'].sum()
        avg_rating = df_segmented['Review Rating'].mean()
        
        report = {
            'overall_stats': {
                'total_customers': total_customers,
                'total_revenue': total_revenue,
                'avg_purchase': df_segmented['Purchase Amount (USD)'].mean(),
                'avg_rating': avg_rating,
                'subscription_rate': (df_segmented['Subscription Status'] == 'Yes').mean() * 100
            },
            'affinity_matrix': affinity,
            'seasonal_patterns': seasonal,
            'color_preferences': color_prefs,
            'payment_insights': payment_insights,
            'recommendations': recommendations_df
        }
        
        return report
    
    def save_insights(self, report, filepath):
        """
        Save insights to files
        """
        # Save affinity matrix
        report['affinity_matrix'].to_csv(f"{filepath}_affinity.csv")
        
        # Save seasonal patterns
        report['seasonal_patterns'].to_csv(f"{filepath}_seasonal.csv")
        
        # Save payment insights
        report['payment_insights'].to_csv(f"{filepath}_payment.csv")
        
        # Save recommendations
        report['recommendations'].to_csv(f"{filepath}_recommendations.csv", index=False)
        
        # Save text report
        with open(f"{filepath}_report.txt", 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("SHOPPER BEHAVIOR ANALYSIS - BUSINESS INSIGHTS REPORT\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n\n")
            
            # Overall statistics
            f.write("📊 OVERALL STATISTICS\n")
            f.write("-"*40 + "\n")
            f.write(f"Total Customers: {report['overall_stats']['total_customers']}\n")
            f.write(f"Total Revenue: ${report['overall_stats']['total_revenue']:,.2f}\n")
            f.write(f"Average Purchase: ${report['overall_stats']['avg_purchase']:.2f}\n")
            f.write(f"Average Rating: {report['overall_stats']['avg_rating']:.2f}/5.0\n")
            f.write(f"Subscription Rate: {report['overall_stats']['subscription_rate']:.1f}%\n\n")
            
            # Segment recommendations
            f.write("🎯 SEGMENT RECOMMENDATIONS\n")
            f.write("-"*40 + "\n")
            for _, row in report['recommendations'].iterrows():
                f.write(f"\n{row['Segment']} (Size: {row['Size']} customers)\n")
                f.write(f"  • Avg Spend: {row['Avg Spend']}\n")
                f.write(f"  • Top Category: {row['Top Category']}\n")
                f.write(f"  • Top Season: {row['Top Season']}\n")
                f.write(f"  • Top Colors: {row['Top Colors']}\n")
                f.write(f"  • Key Recommendations:\n")
                for i, rec in enumerate(row['Key Recommendations'], 1):
                    f.write(f"    {i}. {rec}\n")
                f.write("\n")
        
        print(f"💾 Insights saved to {filepath}_*.csv and {filepath}_report.txt")

# Test the module
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import DataPreprocessor
    from segmenter import CustomerSegmenter
    
    # Load data
    df = load_data("../data/raw/shopping_trends.csv")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df)
    
    # Load model
    segmenter = CustomerSegmenter()
    segmenter.load_model("../models/kmeans_model.pkl")
    
    # Prepare features
    df_feat = preprocessor.create_features(df_clean)
    X_scaled, _ = preprocessor.prepare_ml_features(df_feat)
    
    # Get segments
    df_segmented = segmenter.fit(X_scaled, df_clean)
    df_segmented, profiles = segmenter.name_segments(df_segmented)
    
    # Generate insights
    insights_engine = InsightsEngine()
    report = insights_engine.generate_business_insights_report(df_segmented)
    insights_engine.save_insights(report, "../outputs/marketing_insights")