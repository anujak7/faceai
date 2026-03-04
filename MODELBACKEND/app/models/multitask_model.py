import torch
import torch.nn as nn
import timm

class MultiTaskFaceModel(nn.Module):
    def __init__(self, num_diseases=8, num_age_groups=6, pretrained=True):
        super(MultiTaskFaceModel, self).__init__()
        
        # 1. Shared Backbone: EfficientNet-B4
        self.backbone = timm.create_model('efficientnet_b4', pretrained=pretrained, num_classes=0, global_pool='')
        
        # Get the number of output channels from EfficientNet-B4
        # For B4, the feature dimension is 1792
        self.num_features = 1792 
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 2. Disease Classification Head
        self.disease_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_diseases)  # Output: 8 classes
        )
        
        # 3. Age Group Classification Head
        self.age_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_age_groups) # Output: 6 groups
        )
        
        # 4. Gender Classification Head
        self.gender_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1) # Binary classification
        )

    def forward(self, x):
        # Shared feature extraction
        features = self.backbone(x)
        features = self.global_pool(features)
        
        # Task specific outputs
        disease_logits = self.disease_head(features)
        age_logits = self.age_head(features)
        gender_prob = self.gender_head(features)
        
        return {
            "disease": disease_logits,
            "age": age_logits,
            "gender": gender_prob
        }

if __name__ == "__main__":
    # Test with a dummy input
    model = MultiTaskFaceModel()
    dummy_input = torch.randn(1, 3, 512, 512)
    output = model(dummy_input)
    print("Disease shape:", output["disease"].shape)
    print("Age shape:", output["age"].shape)
    print("Gender shape:", output["gender"].shape)
