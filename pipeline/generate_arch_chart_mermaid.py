import base64
import json
import requests
from pathlib import Path

def generate_mermaid_flowchart(output_path="c:/Users/USER/Desktop/DATAfoSEG/pipeline/Face_ROI_Architecture.jpg"):
    # Mermaid graph definition
    graph = """
    flowchart TD
    classDef input fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1,font-weight:bold
    classDef process fill:#F5F5F5,stroke:#9E9E9E,stroke-width:1px
    classDef gate fill:#FFEBEE,stroke:#D32F2F,stroke-width:2px,color:#B71C1C,font-weight:bold,shape:rhombus
    classDef extract fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20
    classDef output fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#E65100,font-weight:bold
    classDef discard fill:#EEEEEE,stroke:#757575,stroke-dasharray: 5 5

    A([RAW_UNSEGMENT_DATA<br>Unorganized Folders])

    subgraph step1 [Step 1: Deep Data Audit & Pre-Validation]
        B1(Multi-Threaded Scanner)
        B2(Hash Calculation MD5)
        B3(Base Metadata Check)
        B4(Laplacian Variance / Blur)
        B5(Image Brightness / Contrast)
        
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph step2 [Step 2: Medical-Grade Quality Gates]
        C1{Resolution Check<br>>= 224x224}
        C2{Blur Threshold<br>Var >= 50}
        C3{Brightness Threshold<br>40 <= Mean <= 240}
        
        C1 -->|Pass| C2
        C2 -->|Pass| C3
    end

    subgraph step3 [Step 3: Face ROI Extraction]
        D1(RetinaFace Detection<br>Primary)
        D2(MediaPipe Fallback<br>Secondary)
        D3{Face Count Validation<br>Reject 0 or >1}
        D4(Tight ROI Crop<br>Forehead to Chin)
        D5(Aspect-Preserving Resize<br>512x512)
        
        D1 -->|Fail/No Face| D2
        D1 -->|Success| D3
        D2 -->|Detect| D3
        D3 -->|Exactly 1 Face| D4
        D4 --> D5
    end

    subgraph step4 [Step 4: Output Generation]
        E1[(SEGMENTED_DATA_ROI/)]
        E2[(REPORTS/)]
    end

    R((Discarded / Left in RAW))

    class A input
    class B1,B2,B3,B4,B5 process
    class C1,C2,C3 gate
    class D1,D2,D3,D4,D5 extract
    class E1,E2 output
    class R discard

    A --> B1
    B5 --> C1
    
    C3 -->|Pass| D1
    
    C1 -.->|Fail| R
    C2 -.->|Fail| R
    C3 -.->|Fail| R
    D3 -.->|Invalid Count| R

    D5 ====> E1
    D5 -.->|Log Success| E2
    R -.->|Log Rejection| E2
    """

    # Create the payload for Mermaid.ink
    payload = {
        "code": graph,
        "mermaid": {
            "theme": "default",
            "fontFamily": "arial"
        }
    }
    
    # Base64 encode the JSON payload
    json_string = json.dumps(payload)
    base64_string = base64.urlsafe_b64encode(json_string.encode('utf-8')).decode('utf-8')
    
    # Mermaid.ink URL for JPEG output
    url = f"https://mermaid.ink/img/{base64_string}?type=jpeg"
    
    print("Requesting flowchart generation via Mermaid API...")
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            print(f"Success! Flowchart saved to: {output_path}")
        else:
            print(f"Failed. Status Code: {response.status_code}")
            print(response.text)
    except Exception as e:
         print(f"Error: {e}")

if __name__ == "__main__":
    generate_mermaid_flowchart()
