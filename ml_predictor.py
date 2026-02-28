import pandas as pd
import numpy as np
import joblib
import os

class MLPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.features = None
        
    def load_model(self):
        """Load the trained ML model"""
        model_path = 'models/real_kmeans_model.pkl'
        if os.path.exists(model_path):
            data = joblib.load(model_path)
            self.model = data['kmeans']
            self.scaler = data['scaler']
            self.features = data['features']
            return True
        return False
    
    def predict_segment(self, customer_data):
        """Predict segment for a new customer"""
        if self.model is None:
            return "No Model Available"
        
        # Prepare features
        features = []
        for feat in self.features:
            if feat in customer_data:
                features.append(customer_data[feat])
            else:
                features.append(0)
        
        # Scale and predict
        features_scaled = self.scaler.transform([features])
        segment = self.model.predict(features_scaled)[0]
        
        # Map to segment name
        segment_names = {
            0: "Budget Conscious",
            1: "Regular Spenders",
            2: "Premium Shoppers",
            3: "Occasional Buyers",
            4: "Loyal Customers"
        }
        
        return segment_names.get(segment, f"Segment {segment}")

# Test it
if __name__ == "__main__":
    predictor = MLPredictor()
    if predictor.load_model():
        print("✅ Model loaded!")
        
        # Test prediction
        test_customer = {
            'Age': 35,
            'Purchase Amount (USD)': 75.50,
            'Review Rating': 4.2,
            'Previous Purchases': 15
        }
        
        segment = predictor.predict_segment(test_customer)
        print(f"🎯 Predicted segment: {segment}")
    else:
        print("❌ No model found. Run train_ml_model.py first")