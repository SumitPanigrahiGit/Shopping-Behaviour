import pandas as pd
import numpy as np
import os

print("📝 Creating sample shopping data...")

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 1000

# Generate sample data
data = {
    'Customer ID': range(1, n_samples + 1),
    'Age': np.random.randint(18, 70, n_samples),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'Item Purchased': np.random.choice(['T-shirt', 'Jeans', 'Shoes', 'Dress', 'Jacket', 'Hat', 'Sweater'], n_samples),
    'Category': np.random.choice(['Clothing', 'Footwear', 'Accessories', 'Outerwear'], n_samples),
    'Purchase Amount (USD)': np.round(np.random.uniform(20, 200, n_samples), 2),
    'Location': np.random.choice(['New York', 'California', 'Texas', 'Florida', 'Illinois'], n_samples),
    'Size': np.random.choice(['S', 'M', 'L', 'XL'], n_samples),
    'Color': np.random.choice(['Red', 'Blue', 'Black', 'White', 'Green', 'Yellow'], n_samples),
    'Season': np.random.choice(['Spring', 'Summer', 'Fall', 'Winter'], n_samples),
    'Review Rating': np.round(np.random.uniform(2.5, 5.0, n_samples), 1),
    'Subscription Status': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
    'Payment Method': np.random.choice(['Credit Card', 'PayPal', 'Debit Card', 'Cash'], n_samples),
    'Shipping Type': np.random.choice(['Standard', 'Express', 'Free Shipping'], n_samples),
    'Discount Applied': np.random.choice(['Yes', 'No'], n_samples, p=[0.4, 0.6]),
    'Promo Code Used': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
    'Previous Purchases': np.random.randint(0, 50, n_samples),
    'Preferred Payment Method': np.random.choice(['Credit Card', 'PayPal', 'Debit Card', 'Cash'], n_samples),
    'Frequency of Purchases': np.random.choice(['Weekly', 'Monthly', 'Quarterly', 'Annually'], n_samples)
}

# Create DataFrame
df = pd.DataFrame(data)

# Save to file
os.makedirs('data/raw', exist_ok=True)
output_path = 'data/raw/shopping_trends.csv'
df.to_csv(output_path, index=False)

print(f"✅ Created sample data with {n_samples} records")
print(f"   Saved to: {output_path}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nColumns: {list(df.columns)}")