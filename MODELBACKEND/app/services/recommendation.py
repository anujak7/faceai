def get_recommendations(disease: str, severity: str, age: str, gender: str):
    recommendations = []
    
    if disease == "Acne/Rosacea":
        recommendations = ["Benzoyl Peroxide / Azelaic Acid", "Gentle Cleanser", "Non-comedogenic Moisturizer"]
    elif disease == "Benign Lesion":
        recommendations = ["Monitor for changes", "Routine Dermatologist checkup", "Annual Skin Exam"]
    elif disease == "Eczema/Dermatitis":
        recommendations = ["Ceramide Moisturizer", "Colloidal Oatmeal Cream", "Fragrance-free Cleanser"]
    elif disease == "Fungal Infection":
        recommendations = ["Ketoconazole / Clotrimazole Cream", "Keep area dry", "Antifungal Wash"]
    elif disease == "Malignant Lesion":
        recommendations = ["URGENT: Dermatologist Consultation", "Biopsy suggested", "Avoid sun exposure"]
    elif disease == "Normal Skin":
        recommendations = ["Hydrating Cleanser", "Daily Moisturizer", "Broad Spectrum SPF 50"]
    elif disease == "Pigmentation Disorder":
        recommendations = ["Vitamin C Serum", "Niacinamide 10%", "Alpha Arbutin"]
    elif disease == "Psoriasis/Lichen Planus":
        recommendations = ["Salicylic Acid solution", "Coal Tar shampoo/cream", "Hydrating Ointment"]
    elif disease == "Viral Infection":
        recommendations = ["Antiviral topical cream", "Avoid touching/spreading", "Medical Consultation"]
    else:
        recommendations = ["Gentle Cleansing", "Daily Sunscreen", "Dermatologist Consultation"]
        
    # Append SPF for all except fungal
    if "Sunscreen" not in " ".join(recommendations):
        recommendations.append("Mineral Sunscreen SPF 50")
        
    return recommendations
