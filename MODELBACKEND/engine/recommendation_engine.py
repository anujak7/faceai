def get_recommendations(disease, severity, age_group, gender):
    """
    Rule-based recommendation engine for personalized dermatology products.
    Inputs:
    - disease: str
    - severity: str (Mild, Moderate, Severe)
    - age_group: str (0-12, 13-19, 20-30, 31-40, 41-50, 50+)
    - gender: str (Male, Female)
    """
    recommendations = []
    
    if disease == "Acne":
        if severity == "Mild":
             recommendations = ["Salicylic Acid Cleanser", "Oil-Free Moisturizer", "Zinc Supplement"]
        elif severity == "Moderate":
             recommendations = ["Benzoyl Peroxide Gel", "Niacinamide Serum", "Non-Comedogenic Sunscreen"]
        else: # Severe
             recommendations = ["Adapalene/Retinoid (Consult Dermatologist)", "Professional Chemical Peel", "Hydrating Barrier Cream"]

    elif disease == "Hyperpigmentation" or disease == "Melasma" or disease == "Dark Spots":
        if "30" in age_group or "40" in age_group or "50" in age_group:
             recommendations = ["Vitamin C Serum", "SPF 50+ Sunscreen", "Retinol Night Cream"]
        else:
             recommendations = ["Tranexamic Acid", "Alpha Arbutin", "Mineral Sunscreen"]

    elif disease == "Eczema/Dermatitis":
        recommendations = ["Ceramide-Rich Cream", "Oatmeal-based Cleanser", "Avoid Harsh Fragrances"]

    elif disease == "Rosacea":
        recommendations = ["Azelaic Acid", "Centella Asiatica (Cica) Cream", "Gentle Soothing Mist"]
    
    elif disease == "Normal Skin":
        recommendations = ["Hyaluronic Acid", "Daily Lightweight SPF", "Maintenance Cleanser"]
        
    else:
        recommendations = ["Broad Spectrum Sunscreen", "Hydrating Face Wash"]

    return {
        "disease": disease,
        "severity": severity,
        "age_group": age_group,
        "gender": gender,
        "recommended_products": recommendations
    }

if __name__ == "__main__":
    # Test
    res = get_recommendations("Acne", "Mild", "13-19", "Female")
    print(res)
