import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

print("=" * 60)
print("🤖 TRAINING REAL ML MODEL")
print("=" * 60)

# Load your actual data
try:
    df = pd.read_csv('data/raw/shopping_trends.csv')
    print(f"✅ Loaded {len(df)} records")
except:
    print("❌ Could not load data")
    exit()

# Prepare features for ML
print("\n📊 Preparing features...")

# Select numerical features
features = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']

# Check which features exist
available_features = [f for f in features if f in df.columns]
print(f"Using features: {available_features}")

if len(available_features) < 2:
    print("❌ Not enough features for ML")
    exit()

# Prepare data
X = df[available_features].copy()

# Handle missing values
X = X.fillna(X.mean())

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train K-Means model
print("\n🎯 Training K-Means model...")
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
segments = kmeans.fit_predict(X_scaled)

# Add segments to dataframe
df['Segment'] = segments

# Calculate segment profiles
print("\n📈 Segment Profiles:")
profiles = df.groupby('Segment')[available_features].mean()
print(profiles)

# Save the model
os.makedirs('models', exist_ok=True)
joblib.dump({
    'kmeans': kmeans,
    'scaler': scaler,
    'features': available_features
}, 'models/real_kmeans_model.pkl')

print("\n✅ REAL ML Model saved to models/real_kmeans_model.pkl")