"""
Visualizer Module
Creates professional visualizations for the analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class Visualizer:
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        plt.style.use(style)
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#D4A5A5']
        
    def plot_segment_distribution(self, df_segmented, save_path=None):
        """
        Plot distribution of customers across segments
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Pie chart
        segment_counts = df_segmented['Segment_Name'].value_counts()
        axes[0].pie(segment_counts.values, labels=segment_counts.index, 
                   autopct='%1.1f%%', colors=self.colors)
        axes[0].set_title('Customer Distribution by Segment', fontsize=14, fontweight='bold')
        
        # Bar chart
        bars = axes[1].bar(segment_counts.index, segment_counts.values, color=self.colors)
        axes[1].set_title('Number of Customers by Segment', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Segment')
        axes[1].set_ylabel('Number of Customers')
        axes[1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved to {save_path}")
        
        plt.show()
    
    def plot_purchase_analysis(self, df_segmented, save_path=None):
        """
        Plot purchase amount analysis by segment
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Box plot
        df_segmented.boxplot(column='Purchase Amount (USD)', by='Segment_Name', 
                            ax=axes[0,0], rot=45)
        axes[0,0].set_title('Purchase Amount Distribution by Segment', fontweight='bold')
        axes[0,0].set_xlabel('Segment')
        axes[0,0].set_ylabel('Purchase Amount (USD)')
        
        # Bar plot of average purchase
        avg_purchase = df_segmented.groupby('Segment_Name')['Purchase Amount (USD)'].mean().sort_values()
        bars = axes[0,1].barh(avg_purchase.index, avg_purchase.values, color=self.colors)
        axes[0,1].set_title('Average Purchase Amount by Segment', fontweight='bold')
        axes[0,1].set_xlabel('Average Purchase Amount (USD)')
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            axes[0,1].text(width + 1, bar.get_y() + bar.get_height()/2,
                          f'${width:.1f}', ha='left', va='center')
        
        # Purchase vs Previous Purchases scatter
        for i, segment in enumerate(df_segmented['Segment_Name'].unique()):
            segment_data = df_segmented[df_segmented['Segment_Name'] == segment]
            axes[1,0].scatter(segment_data['Previous Purchases'], 
                             segment_data['Purchase Amount (USD)'],
                             alpha=0.5, label=segment, color=self.colors[i % len(self.colors)])
        
        axes[1,0].set_title('Purchase Amount vs Previous Purchases', fontweight='bold')
        axes[1,0].set_xlabel('Previous Purchases')
        axes[1,0].set_ylabel('Purchase Amount (USD)')
        axes[1,0].legend(loc='upper right', fontsize=8)
        
        # Violin plot
        data_to_plot = [df_segmented[df_segmented['Segment_Name'] == seg]['Purchase Amount (USD)'].values 
                        for seg in df_segmented['Segment_Name'].unique()]
        parts = axes[1,1].violinplot(data_to_plot, showmeans=True, showmedians=True)
        axes[1,1].set_title('Purchase Amount Distribution (Violin Plot)', fontweight='bold')
        axes[1,1].set_xlabel('Segment')
        axes[1,1].set_ylabel('Purchase Amount (USD)')
        axes[1,1].set_xticks(np.arange(1, len(df_segmented['Segment_Name'].unique()) + 1))
        axes[1,1].set_xticklabels(df_segmented['Segment_Name'].unique(), rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_category_heatmap(self, df_segmented, save_path=None):
        """
        Plot category affinity heatmap
        """
        # Create cross-tabulation
        category_affinity = pd.crosstab(
            df_segmented['Segment_Name'], 
            df_segmented['Category'],
            normalize='index'
        ) * 100
        
        plt.figure(figsize=(14, 8))
        
        # Create heatmap
        sns.heatmap(category_affinity, annot=True, fmt='.1f', 
                   cmap='YlOrRd', linewidths=0.5, cbar_kws={'label': 'Percentage (%)'})
        
        plt.title('Category Affinity by Segment (%)', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Product Category', fontsize=12)
        plt.ylabel('Customer Segment', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved to {save_path}")
        
        plt.show()
        
        return category_affinity
    
    def plot_seasonal_patterns(self, df_segmented, save_path=None):
        """
        Plot seasonal shopping patterns
        """
        # Calculate average spend by season and segment
        seasonal = pd.crosstab(
            df_segmented['Segment_Name'],
            df_segmented['Season'],
            values=df_segmented['Purchase Amount (USD)'],
            aggfunc='mean'
        ).round(2)
        
        plt.figure(figsize=(14, 8))
        
        # Create grouped bar chart
        seasonal.plot(kind='bar', ax=plt.gca(), color=self.colors[:4])
        plt.title('Average Purchase Amount by Season and Segment', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Customer Segment', fontsize=12)
        plt.ylabel('Average Purchase Amount (USD)', fontsize=12)
        plt.legend(title='Season', bbox_to_anchor=(1.05, 1))
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return seasonal
    
    def plot_age_analysis(self, df_segmented, save_path=None):
        """
        Plot age analysis by segment
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram of age distribution
        for i, segment in enumerate(df_segmented['Segment_Name'].unique()):
            segment_data = df_segmented[df_segmented['Segment_Name'] == segment]
            axes[0].hist(segment_data['Age'], alpha=0.6, label=segment, 
                        bins=15, color=self.colors[i % len(self.colors)])
        
        axes[0].set_title('Age Distribution by Segment', fontweight='bold')
        axes[0].set_xlabel('Age')
        axes[0].set_ylabel('Frequency')
        axes[0].legend(loc='upper right', fontsize=8)
        axes[0].grid(True, alpha=0.3)
        
        # Box plot of age by segment
        df_segmented.boxplot(column='Age', by='Segment_Name', ax=axes[1])
        axes[1].set_title('Age Distribution by Segment', fontweight='bold')
        axes[1].set_xlabel('Segment')
        axes[1].set_ylabel('Age')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.suptitle('')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_review_analysis(self, df_segmented, save_path=None):
        """
        Plot review rating analysis
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Average rating by segment
        avg_ratings = df_segmented.groupby('Segment_Name')['Review Rating'].mean().sort_values()
        bars = axes[0].barh(avg_ratings.index, avg_ratings.values, color=self.colors)
        axes[0].set_title('Average Review Rating by Segment', fontweight='bold')
        axes[0].set_xlabel('Average Rating (out of 5)')
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            axes[0].text(width + 0.05, bar.get_y() + bar.get_height()/2,
                        f'{width:.2f}', ha='left', va='center')
        
        # Rating distribution
        for i, segment in enumerate(df_segmented['Segment_Name'].unique()):
            segment_data = df_segmented[df_segmented['Segment_Name'] == segment]
            axes[1].hist(segment_data['Review Rating'], alpha=0.6, 
                        label=segment, bins=10, color=self.colors[i % len(self.colors)])
        
        axes[1].set_title('Review Rating Distribution by Segment', fontweight='bold')
        axes[1].set_xlabel('Review Rating')
        axes[1].set_ylabel('Frequency')
        axes[1].legend(loc='upper left', fontsize=8)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_interactive_dashboard(self, df_segmented):
        """
        Create an interactive dashboard using Plotly
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Customer Segments Distribution', 
                           'Average Purchase by Segment',
                           'Category Preferences Heatmap',
                           'Age Distribution by Segment'),
            specs=[[{'type': 'pie'}, {'type': 'bar'}],
                   [{'type': 'heatmap'}, {'type': 'histogram'}]]
        )
        
        # 1. Pie chart for segment distribution
        segment_counts = df_segmented['Segment_Name'].value_counts()
        fig.add_trace(
            go.Pie(labels=segment_counts.index, values=segment_counts.values,
                   marker=dict(colors=self.colors)),
            row=1, col=1
        )
        
        # 2. Bar chart for average purchase
        avg_purchase = df_segmented.groupby('Segment_Name')['Purchase Amount (USD)'].mean()
        fig.add_trace(
            go.Bar(x=avg_purchase.index, y=avg_purchase.values,
                   marker_color=self.colors[:len(avg_purchase)]),
            row=1, col=2
        )
        
        # 3. Heatmap for category preferences
        category_affinity = pd.crosstab(
            df_segmented['Segment_Name'], 
            df_segmented['Category'],
            normalize='index'
        ) * 100
        
        fig.add_trace(
            go.Heatmap(z=category_affinity.values,
                      x=category_affinity.columns,
                      y=category_affinity.index,
                      colorscale='YlOrRd',
                      text=category_affinity.values.round(1),
                      texttemplate='%{text}',
                      textfont={"size": 10},
                      colorbar=dict(title="%")),
            row=2, col=1
        )
        
        # 4. Histogram for age distribution
        for segment in df_segmented['Segment_Name'].unique():
            segment_data = df_segmented[df_segmented['Segment_Name'] == segment]
            fig.add_trace(
                go.Histogram(x=segment_data['Age'], name=segment,
                            opacity=0.6, marker_color=self.colors[list(segment_counts.index).index(segment)]),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Shopper Behavior Analysis Dashboard",
            showlegend=True,
            height=900,
            width=1200,
            title_font_size=20,
            title_font_family="Arial"
        )
        
        fig.update_xaxes(title_text="Segment", row=1, col=2)
        fig.update_yaxes(title_text="Average Purchase (USD)", row=1, col=2)
        fig.update_xaxes(title_text="Age", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        fig.show()
        
        return fig
    
    def create_all_visualizations(self, df_segmented, output_dir="../outputs/visualizations/"):
        """
        Create all visualizations and save them
        """
        print("🎨 Creating all visualizations...")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Plot and save each visualization
        self.plot_segment_distribution(df_segmented, f"{output_dir}segment_distribution.png")
        self.plot_purchase_analysis(df_segmented, f"{output_dir}purchase_analysis.png")
        self.plot_category_heatmap(df_segmented, f"{output_dir}category_heatmap.png")
        self.plot_seasonal_patterns(df_segmented, f"{output_dir}seasonal_patterns.png")
        self.plot_age_analysis(df_segmented, f"{output_dir}age_analysis.png")
        self.plot_review_analysis(df_segmented, f"{output_dir}review_analysis.png")
        
        # Create interactive dashboard (doesn't save, just displays)
        self.plot_interactive_dashboard(df_segmented)
        
        print(f"✅ All visualizations saved to {output_dir}")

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
    
    # Create visualizations
    viz = Visualizer()
    viz.create_all_visualizations(df_segmented)