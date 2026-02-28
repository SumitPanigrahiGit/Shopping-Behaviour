"""
Persona Generator Module
Uses GenAI (template-based) to create customer personas
"""

import pandas as pd
import numpy as np
from datetime import datetime

class PersonaGenerator:
    def __init__(self):
        self.persona_templates = {
            'Young Frequent High Spenders': """
                👤 **PERSONA: {name}**
                
                **Demographics:**
                • Age: {age} (Young Adult)
                • Location: {location}
                • Segment: {segment}
                
                **Shopping Profile:**
                • Average Spend: ${avg_spend:.0f} per purchase
                • Shopping Frequency: {frequency}
                • Preferred Category: {category}
                • Favorite Colors: {colors}
                
                **Personality:**
                {name} is a fashion-forward, tech-savvy young professional who loves 
                keeping up with the latest trends. They shop frequently and aren't 
                afraid to spend on quality items that make them stand out.
                
                **Shopping Habits:**
                • Prefers shopping during {season} season
                • Usually pays with {payment}
                • {discount_behavior} use discount codes
                • {review_behavior} leave reviews
                
                **Marketing Recommendations:**
                • Send weekly trend alerts and new arrivals
                • Highlight limited edition items in {category}
                • Create Instagram-worthy product photos
                • Offer early access to seasonal collections
                • Partner with influencers they follow
            """,
            
            'Mature Regular Medium Spenders': """
                👤 **PERSONA: {name}**
                
                **Demographics:**
                • Age: {age} (Mature Adult)
                • Location: {location}
                • Segment: {segment}
                
                **Shopping Profile:**
                • Average Spend: ${avg_spend:.0f} per purchase
                • Shopping Frequency: {frequency}
                • Preferred Category: {category}
                • Favorite Colors: {colors}
                
                **Personality:**
                {name} is a practical, value-conscious shopper who appreciates quality 
                and reliability. They have established preferences and know what they 
                want, shopping regularly but thoughtfully.
                
                **Shopping Habits:**
                • Prefers shopping during {season} season
                • Usually pays with {payment}
                • {discount_behavior} use discount codes
                • {review_behavior} leave reviews
                
                **Marketing Recommendations:**
                • Send monthly curated collections
                • Emphasize product quality and durability
                • Offer loyalty rewards for repeat purchases
                • Provide detailed product specifications
                • Create email newsletters with practical style tips
            """,
            
            'Mid-Age Occasional Budget Shoppers': """
                👤 **PERSONA: {name}**
                
                **Demographics:**
                • Age: {age} (Mid-Age Adult)
                • Location: {location}
                • Segment: {segment}
                
                **Shopping Profile:**
                • Average Spend: ${avg_spend:.0f} per purchase
                • Shopping Frequency: {frequency}
                • Preferred Category: {category}
                • Favorite Colors: {colors}
                
                **Personality:**
                {name} is a budget-conscious shopper who waits for the right moments 
                to make purchases. They're practical, plan ahead, and look for the 
                best value for their money.
                
                **Shopping Habits:**
                • Prefers shopping during {season} season
                • Usually pays with {payment}
                • {discount_behavior} use discount codes
                • {review_behavior} leave reviews
                
                **Marketing Recommendations:**
                • Send sale alerts and discount notifications
                • Create bundle deals to increase order value
                • Offer free shipping thresholds
                • Highlight budget-friendly options in {category}
                • Send seasonal clearance announcements
            """
        }
        
        self.names_pool = [
            "Alex", "Jordan", "Casey", "Riley", "Morgan", "Taylor",
            "Sarah", "Michael", "Emma", "James", "Lisa", "David",
            "Maria", "John", "Priya", "Raj", "Wei", "Carlos"
        ]
    
    def analyze_segment_behavior(self, df_segmented, segment_name):
        """
        Analyze detailed behavior for a segment
        """
        segment_df = df_segmented[df_segmented['Segment_Name'] == segment_name]
        
        # Get top categories
        top_cats = segment_df['Category'].value_counts().head(3)
        
        # Get top colors
        top_colors = segment_df['Color'].value_counts().head(3)
        
        # Get top seasons
        top_seasons = segment_df['Season'].value_counts().head(2)
        
        # Get payment preference
        top_payment = segment_df['Payment Method'].mode()[0] if len(segment_df['Payment Method'].mode()) > 0 else "Various"
        
        # Get discount behavior
        discount_rate = (segment_df['Discount Applied'] == 'Yes').mean() * 100
        
        # Get review behavior
        review_rate = 100  # All have ratings in this dataset
        avg_rating = segment_df['Review Rating'].mean()
        
        # Get locations
        top_locations = segment_df['Location'].value_counts().head(3)
        
        return {
            'top_categories': top_cats,
            'top_colors': top_colors,
            'top_seasons': top_seasons,
            'top_payment': top_payment,
            'discount_rate': discount_rate,
            'avg_rating': avg_rating,
            'top_locations': top_locations,
            'segment_size': len(segment_df)
        }
    
    def generate_persona(self, df_segmented, segment_name, segment_profile):
        """
        Generate a persona for a specific segment
        """
        print(f"🎭 Generating persona for {segment_name}...")
        
        # Analyze segment behavior
        behavior = self.analyze_segment_behavior(df_segmented, segment_name)
        
        # Select appropriate template
        if 'Young' in segment_name and 'High' in segment_name:
            template_key = 'Young Frequent High Spenders'
        elif 'Mature' in segment_name:
            template_key = 'Mature Regular Medium Spenders'
        else:
            template_key = 'Mid-Age Occasional Budget Shoppers'
        
        template = self.persona_templates.get(template_key, self.persona_templates['Mid-Age Occasional Budget Shoppers'])
        
        # Pick a random name
        import random
        name = random.choice(self.names_pool)
        
        # Format colors
        colors = ', '.join(behavior['top_colors'].index[:2]) if len(behavior['top_colors']) > 0 else "Various"
        
        # Format discount behavior
        if behavior['discount_rate'] > 50:
            discount_behavior = "Always looks for and"
        elif behavior['discount_rate'] > 20:
            discount_behavior = "Sometimes"
        else:
            discount_behavior = "Rarely"
        
        # Format review behavior
        if behavior['avg_rating'] > 4.0:
            review_behavior = "Often leaves positive"
        elif behavior['avg_rating'] > 3.0:
            review_behavior = "Sometimes leaves"
        else:
            review_behavior = "Rarely leaves"
        
        # Get location
        location = behavior['top_locations'].index[0] if len(behavior['top_locations']) > 0 else "Various"
        
        # Fill template
        persona = template.format(
            name=name,
            age=int(segment_profile['Age']),
            location=location,
            segment=segment_name,
            avg_spend=segment_profile['Purchase Amount (USD)'],
            frequency=segment_profile['Frequency of Purchases'],
            category=behavior['top_categories'].index[0] if len(behavior['top_categories']) > 0 else "Mixed",
            colors=colors,
            season=behavior['top_seasons'].index[0] if len(behavior['top_seasons']) > 0 else "All",
            payment=behavior['top_payment'],
            discount_behavior=discount_behavior,
            review_behavior=review_behavior
        )
        
        return persona, behavior
    
    def generate_all_personas(self, df_segmented, segment_profiles):
        """
        Generate personas for all segments
        """
        all_personas = {}
        all_behaviors = {}
        
        print("\n" + "="*80)
        print("🎭 GENERATING CUSTOMER PERSONAS")
        print("="*80)
        
        for segment_name in df_segmented['Segment_Name'].unique():
            profile = segment_profiles[segment_profiles.index == 
                                       df_segmented[df_segmented['Segment_Name'] == segment_name]['Segment'].iloc[0]]
            
            if len(profile) > 0:
                persona, behavior = self.generate_persona(df_segmented, segment_name, profile.iloc[0])
                all_personas[segment_name] = persona
                all_behaviors[segment_name] = behavior
                
                print(f"\n{persona}")
                print("-"*80)
        
        return all_personas, all_behaviors
    
    def save_personas(self, personas, filepath):
        """
        Save personas to a text file
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("CUSTOMER PERSONAS REPORT\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n\n")
            
            for segment, persona in personas.items():
                f.write(persona)
                f.write("\n" + "="*80 + "\n\n")
        
        print(f"💾 Personas saved to {filepath}")

# Test the module
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import DataPreprocessor
    from segmenter import CustomerSegmenter
    import joblib
    
    # Load segmented data
    df = load_data("../data/raw/shopping_trends.csv")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df)
    
    # Load model and segment
    segmenter = CustomerSegmenter()
    segmenter.load_model("../models/kmeans_model.pkl")
    
    # Prepare features
    df_feat = preprocessor.create_features(df_clean)
    X_scaled, _ = preprocessor.prepare_ml_features(df_feat)
    
    # Get segments
    df_segmented = segmenter.fit(X_scaled, df_clean)
    df_segmented, profiles = segmenter.name_segments(df_segmented)
    
    # Generate personas
    persona_gen = PersonaGenerator()
    personas, behaviors = persona_gen.generate_all_personas(df_segmented, profiles)
    
    # Save personas
    persona_gen.save_personas(personas, "../outputs/segment_descriptions.txt")