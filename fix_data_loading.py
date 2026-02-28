import pandas as pd
import os

print("=" * 60)
print("🔍 DATA LOADING DIAGNOSTIC")
print("=" * 60)

# Check if file exists
data_path = 'data/raw/shopping_trends.csv'
print(f"\nChecking file: {data_path}")

if os.path.exists(data_path):
    file_size = os.path.getsize(data_path)
    print(f"✅ File exists! Size: {file_size} bytes")
    
    # Try to read the file
    try:
        df = pd.read_csv(data_path)
        print(f"\n✅ Successfully read CSV!")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst 2 rows:")
        print(df.head(2))
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        
        # Try with different encodings
        try:
            df = pd.read_csv(data_path, encoding='utf-8')
            print("✅ Read with UTF-8 encoding")
        except:
            try:
                df = pd.read_csv(data_path, encoding='latin1')
                print("✅ Read with latin1 encoding")
            except:
                try:
                    df = pd.read_csv(data_path, encoding='cp1252')
                    print("✅ Read with cp1252 encoding")
                except Exception as e2:
                    print(f"❌ All encodings failed: {e2}")
else:
    print(f"❌ File not found at: {data_path}")
    
    # List files in data/raw directory
    if os.path.exists('data/raw'):
        print("\nFiles in data/raw directory:")
        for f in os.listdir('data/raw'):
            print(f"  - {f}")
    else:
        print("\nCreating data/raw directory...")
        os.makedirs('data/raw', exist_ok=True)
        print("✅ Created. Please place your shopping_trends.csv file here.")

print("\n" + "=" * 60)