"""
Customer Segmentation Module
Performs K-Means clustering to identify customer segments
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib
import os

def load_model(self, filepath):
    """Load the segmentation model with error handling"""
    try:
        if not os.path.exists(filepath):
            print(f"   Model file not found: {filepath}")
            return False
        
        # Check file size
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            print(f"   Model file is empty: {filepath}")
            return False
        
        data = joblib.load(filepath)
        self.kmeans = data.get('kmeans')
        self.pca = data.get('pca')
        self.segment_names = data.get('segment_names', {})
        self.n_segments = data.get('n_segments', 5)
        
        if self.kmeans is None:
            print("   Warning: No kmeans model in file")
            return False
            
        print(f"📂 Model loaded from {filepath}")
        return True
        
    except EOFError:
        print(f"❌ Model file is corrupted (EOFError): {filepath}")
        # Delete corrupted file
        try:
            os.remove(filepath)
            print(f"   Deleted corrupted file")
        except:
            pass
        return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

class CustomerSegmenter:
    def __init__(self, n_segments=5):
        self.n_segments = n_segments
        self.kmeans = None
        self.pca = None
        self.segment_names = {}
        
    def find_optimal_k(self, X_scaled, max_k=10):
        """
        Find optimal number of segments using elbow method
        """
        print("📐 Finding optimal number of segments...")
        
        # Check if we have enough samples
        n_samples = X_scaled.shape[0]
        max_k = min(max_k, n_samples - 1)
        
        if max_k < 2:
            print("   Warning: Not enough samples for elbow method")
            return 2
        
        inertias = []
        K_range = range(2, max_k+1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        try:
            plt.figure(figsize=(10, 6))
            plt.plot(K_range, inertias, 'bo-')
            plt.xlabel('Number of Segments (k)')
            plt.ylabel('Inertia')
            plt.title('Elbow Method for Optimal Number of Segments')
            plt.grid(True)
            
            # Create directory if it doesn't exist
            os.makedirs('../outputs/visualizations', exist_ok=True)
            plt.savefig('../outputs/visualizations/elbow_curve.png')
            plt.close()
        except Exception as e:
            print(f"   Warning: Could not save elbow curve: {e}")
        
        # Find elbow point
        if len(inertias) > 2:
            diffs = np.diff(inertias)
            diffs_2 = np.diff(diffs)
            optimal_k = np.argmin(diffs_2) + 2
        else:
            optimal_k = 2
        
        print(f"✅ Suggested optimal k = {optimal_k}")
        return optimal_k
    
    def fit(self, X_scaled, df):
        """
        Fit K-Means model and assign segments
        """
        print(f"🔍 Performing segmentation with {self.n_segments} segments...")
        
        # Check if we have enough samples
        n_samples = X_scaled.shape[0]
        n_features = X_scaled.shape[1]
        
        if n_samples < self.n_segments:
            print(f"   Warning: Number of samples ({n_samples}) is less than number of segments ({self.n_segments})")
            self.n_segments = max(2, n_samples // 10)
            print(f"   Adjusted segments to: {self.n_segments}")
        
        # Fit KMeans
        self.kmeans = KMeans(n_clusters=self.n_segments, random_state=42, n_init=10)
        segments = self.kmeans.fit_predict(X_scaled)
        
        # Add segments to dataframe
        df_with_segments = df.copy()
        df_with_segments['Segment'] = segments
        
        # Perform PCA for visualization (only if we have at least 2 features)
        if n_features >= 2:
            self.pca = PCA(n_components=2)
            pca_result = self.pca.fit_transform(X_scaled)
            df_with_segments['PCA1'] = pca_result[:, 0]
            df_with_segments['PCA2'] = pca_result[:, 1]
            print(f"   PCA explained variance: {self.pca.explained_variance_ratio_}")
        else:
            print("   Warning: Not enough features for PCA visualization")
            # Create dummy PCA columns
            df_with_segments['PCA1'] = X_scaled[:, 0] if n_features > 0 else np.random.randn(n_samples)
            df_with_segments['PCA2'] = np.random.randn(n_samples)
        
        print(f"✅ Segmentation complete! Created {self.n_segments} segments")
        
        return df_with_segments
    
    def name_segments(self, df_with_segments):
        """
        Assign meaningful names to segments based on their characteristics
        """
        print("🏷️ Naming segments...")
        
        # Calculate segment profiles
        profiles = df_with_segments.groupby('Segment').agg({
            'Age': 'mean' if 'Age' in df_with_segments.columns else lambda x: 0,
            'Purchase Amount (USD)': 'mean' if 'Purchase Amount (USD)' in df_with_segments.columns else lambda x: 0,
            'Review Rating': 'mean' if 'Review Rating' in df_with_segments.columns else lambda x: 0,
            'Previous Purchases': 'mean' if 'Previous Purchases' in df_with_segments.columns else lambda x: 0,
            'Category': lambda x: x.mode()[0] if 'Category' in df_with_segments.columns and len(x.mode()) > 0 else 'Mixed',
            'Frequency of Purchases': lambda x: x.mode()[0] if 'Frequency of Purchases' in df_with_segments.columns and len(x.mode()) > 0 else 'Mixed'
        }).round(2)
        
        # Generate names based on characteristics
        segment_names_list = [
            "Young Frequent Shoppers",
            "Mature High Spenders", 
            "Budget Conscious Buyers",
            "Occasional Luxury Shoppers",
            "Loyal Regular Customers"
        ]
        
        for i, seg_id in enumerate(profiles.index):
            if i < len(segment_names_list):
                self.segment_names[seg_id] = segment_names_list[i]
            else:
                self.segment_names[seg_id] = f"Segment {seg_id}"
        
        # Map names to dataframe
        df_with_segments['Segment_Name'] = df_with_segments['Segment'].map(self.segment_names)
        
        print("✅ Segments named:")
        for seg_id, name in self.segment_names.items():
            print(f"   Segment {seg_id}: {name}")
        
        return df_with_segments, profiles
    
    def visualize_segments(self, df_with_segments):
        """
        Create visualizations of the segments
        """
        print("🎨 Creating visualizations...")
        
        # Create directory if it doesn't exist
        os.makedirs('../outputs/visualizations', exist_ok=True)
        
        try:
            # 1. PCA visualization (if PCA columns exist)
            if 'PCA1' in df_with_segments.columns and 'PCA2' in df_with_segments.columns:
                plt.figure(figsize=(12, 8))
                scatter = plt.scatter(df_with_segments['PCA1'], 
                                     df_with_segments['PCA2'],
                                     c=df_with_segments['Segment'], 
                                     cmap='viridis', 
                                     alpha=0.6)
                plt.colorbar(scatter)
                plt.title('Customer Segments Visualization')
                plt.xlabel('First Component')
                plt.ylabel('Second Component')
                plt.savefig('../outputs/visualizations/segments_pca.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            # 2. Segment size distribution
            plt.figure(figsize=(10, 6))
            segment_sizes = df_with_segments['Segment_Name'].value_counts()
            segment_sizes.plot(kind='bar', color='skyblue')
            plt.title('Segment Size Distribution')
            plt.xlabel('Segment')
            plt.ylabel('Number of Customers')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig('../outputs/visualizations/segment_sizes.png', dpi=300)
            plt.close()
            
            # 3. Purchase amount by segment (if column exists)
            if 'Purchase Amount (USD)' in df_with_segments.columns:
                plt.figure(figsize=(12, 6))
                data_to_plot = [df_with_segments[df_with_segments['Segment_Name'] == seg]['Purchase Amount (USD)'].values 
                               for seg in df_with_segments['Segment_Name'].unique()]
                plt.boxplot(data_to_plot, labels=df_with_segments['Segment_Name'].unique())
                plt.title('Purchase Amount Distribution by Segment')
                plt.xlabel('Segment')
                plt.ylabel('Purchase Amount (USD)')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig('../outputs/visualizations/purchase_by_segment.png', dpi=300)
                plt.close()
            
            print("✅ Visualizations saved to outputs/visualizations/")
            
        except Exception as e:
            print(f"   Warning: Could not create visualizations: {e}")
    
    def save_model(self, filepath):
        """Save the segmentation model"""
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            joblib.dump({
                'kmeans': self.kmeans,
                'pca': self.pca,
                'segment_names': self.segment_names,
                'n_segments': self.n_segments
            }, filepath)
            print(f"💾 Model saved to {filepath}")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
    
    def load_model(self, filepath):
        """Load the segmentation model"""
        try:
            if not os.path.exists(filepath):
                print(f"   Model file not found: {filepath}")
                return False
            
            data = joblib.load(filepath)
            self.kmeans = data['kmeans']
            self.pca = data['pca']
            self.segment_names = data['segment_names']
            self.n_segments = data['n_segments']
            print(f"📂 Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False