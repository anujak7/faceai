# Professional Medical Classification for Dermatology AI
# Grouping 100+ raw folders into 8 core clinical categories

CLASS_GROUPS = {
    "ACNE_ROSACEA": [
        "Acne", "Acne_Vulgaris", "acne0_1024", "acne1_1024", "acne2_1024", "acne3_1024",
        "Rosacea", "Acne and Rosacea Photos", "Perioral_Dermatitis", "Rhinophyma", "Pseudorhinophyma"
    ],
    "ECZEMA_DERMATITIS": [
        "Eczema", "Eczema Photos", "Eczemaa", "eksim", "Atopic Dermatitis Photos", 
        "1. Eczema 1677", "3. Atopic Dermatitis - 1.25k", "Seborrheic_Dermatitis", 
        "Allergic_Contact_Dermatitis", "Infantile_Atopic_Dermatitis", "Dermatitis",
        "Exanthems and Drug Eruptions", "Drug_Eruption", "Factitial_Dermatitis", "Exfoliative_Erythroderma"
    ],
    "FUNGAL_INFECTION": [
        "Tinea Ringworm Candidiasis and other Fungal Infections", "Tinea_Faciale", 
        "panu", "Onychomycosis", "Candidiasis", "Pityrosporum_Folliculitis", 
        "Nail Fungus and other Nail Disease"
    ],
    "VIRAL_INFECTION": [
        "Warts Molluscum and other Viral Infections", "10. Warts Molluscum and other Viral Infections - 2103",
        "Herpes", "herpes", "Herpes HPV and other STDs Photos", "Herpes_Simplex_Virus",
        "Molluscum_Contagiosum"
    ],
    "PIGMENTATION_DISORDER": [
        "Melasma", "Vitiligo", "Light Diseases and Disorders of Pigmentation", 
        "Actinic_solar_Damage(Pigmentation)", "Dermatosis_Papulosa_Nigra", "Hypopigmentation"
    ],
    "MALIGNANT_LESION": [
        "Melanoma Skin Cancer Nevi and Moles", "2. Melanoma 15.75k", 
        "4. Basal Cell Carcinoma (BCC) 3323", "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
        "Lentigo_Maligna_Melanoma", "Squamous Cell Carcinoma"
    ],
    "BENIGN_LESION": [
        "Seborrheic Keratoses and other Benign Tumors", "8. Seborrheic Keratoses and other Benign Tumors - 1.8k", 
        "6. Benign Keratosis-like Lesions (BKL) 2624", "Nevi", "Compound_Nevus", "Congenital_Nevus", 
        "Junction_Nevus", "Blue_Nevus", "Epidermal_Nevus"
    ],
    "PSORIASIS_LICHEN": [
        "Psoriasis pictures Lichen Planus and related diseases", 
        "7. Psoriasis pictures Lichen Planus and related diseases - 2k", "Inverse_Psoriasis"
    ],
    "NORMAL_SKIN": [
        "celeba_hq_256", "Normal_Skin", "Healthy"
    ]
}

# Mapping ID to Name for UI
ID_TO_CLASS = {i: name for i, name in enumerate(sorted(CLASS_GROUPS.keys()))}
CLASS_TO_ID = {name: i for i, name in ID_TO_CLASS.items()}
