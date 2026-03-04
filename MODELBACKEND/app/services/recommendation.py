def get_recommendations(disease: str, severity: str, age: str, gender: str):
    recommendations = []
    
    if disease == "Acne":
        recommendations = ["Salicylic Acid Cleanser", "Benzoyl Peroxide Gel", "Non-comedogenic Moisturizer"]
    elif disease == "Hyperpigmentation":
        recommendations = ["Vitamin C Serum", "Niacinamide 10%", "Alpha Arbutin"]
    elif disease == "Eczema/Dermatitis":
        recommendations = ["Ceramide Moisturizer", "Colloidal Oatmeal Cream", "Fragrance-free Cleanser"]
    elif disease == "Rosacea":
        recommendations = ["Azelaic Acid", "Gentle Soothing Serum", "Green Tinted Primer"]
    elif disease == "Fungal Infection":
        recommendations = ["Ketoconazole Cream", "Antifungal Wash", "Keep area dry"]
    elif disease == "Normal Skin":
        recommendations = ["Hydrating Cleanser", "Daily Moisturizer", "Broad Spectrum SPF 50"]
    else:
        recommendations = ["Gentle Cleansing", "Daily Sunscreen", "Dermatologist Consultation"]
        
    # Append SPF for all except fungal
    if "Sunscreen" not in " ".join(recommendations):
        recommendations.append("Mineral Sunscreen SPF 50")
        
    return recommendations
