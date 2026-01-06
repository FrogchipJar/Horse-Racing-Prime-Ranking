from model_training import model, features, cat_cols, encoder, df # [Assume 'model', 'features', 'cat_cols', 'encoder' and 'df' are already loaded from training block]
import pandas as pd
import os

# 1. Load Horse Names
try:
    horses_df = pd.read_csv(os.path.join("honse", "horses.csv"))
    id_to_name = dict(zip(horses_df.horse_id, horses_df.horse_name))
except FileNotFoundError:
    print("Warning: 'horses.csv' not found. Names will be missing.")
    id_to_name = {}

def best_horses():
    while True:
        u_loc = input("Enter Location (HK / SG): ").strip().upper()
        u_surf = input("Enter Surface (Turf / Poly / Grass / Dirt): ").strip().capitalize()
        u_dist = input("Enter Distance (e.g. 1200, 1600, 2000): ").strip()

        if not u_dist.isdigit():
            print("Error: Distance must be a number.")
            continue

        # Run the simulation
        top_horses = generate_all_time_leaderboard(u_loc, u_surf, u_dist)
        
        print(f"\nTOP 15 HORSES FOR {u_loc}  {u_surf}  {u_dist}m:")
        print(top_horses.to_string(index=False))
        
        if input("\nRun another simulation? (y/n): ").lower() != 'y':
            break
        

def generate_all_time_leaderboard(target_location, target_surface, target_distance):
    """
    Ranks EVERY horse in history by simulating a race where 
    they are all at their peak performance rating.
    """
    
    print(f"\n--- Simulating Race: {target_location} / {target_surface} / {target_distance}m ---")

    # 2. Get the "Prime" version of every horse
    # Sort by rating (descending) and keep the first occurrence (Peak Rating)
    all_horses_peak = (
        df.sort_values(by="rating", ascending=False)
          .drop_duplicates(subset=["horse_id"])
          .copy()
    )
    
    # 3. Set Standardized "Phantom" Conditions based on inputs
    all_horses_peak["distance"] = float(target_distance)
    all_horses_peak["race_location"] = target_location
    all_horses_peak["track"] = target_surface
    
    # Defaults for fairness
    all_horses_peak["course"] = "A"      
    all_horses_peak["going"] = "GOOD"    
    all_horses_peak["race_class"] = 1    
    all_horses_peak["draw"] = 7          
    all_horses_peak["actual_weight"] = 126 
    all_horses_peak["field_size"] = 14   
    
    # 4. Sanitize Text Columns before Encoding
    all_horses_peak[cat_cols] = all_horses_peak[cat_cols].fillna("Unknown")
    all_horses_peak[cat_cols] = all_horses_peak[cat_cols].astype(str)

    # 5. Encode
    all_horses_peak[cat_cols] = encoder.transform(all_horses_peak[cat_cols])
    
    # 6. Predict
    all_horses_peak["model_score"] = model.predict(all_horses_peak[features])
    
    # 7. Map Names & Format Leaderboard
    leaderboard = all_horses_peak[["horse_id", "rating", "model_score"]].copy()
    
    # Map the name using the dictionary
    leaderboard["horse_name"] = leaderboard["horse_id"].map(id_to_name).fillna("Unknown Name")
    
    # Sort by model score (Highest = Winner)
    leaderboard = leaderboard.sort_values("model_score", ascending=False)
    
    # Reorder columns for readability
    return leaderboard[["horse_name", "horse_id", "rating", "model_score"]].head(15)