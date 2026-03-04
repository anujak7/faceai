from graphviz import Digraph
from pathlib import Path

def create_flowchart(output_path="c:/Users/USER/Desktop/DATAfoSEG/pipeline/Face_ROI_Architecture"):
    dot = Digraph('Face_ROI_Pipeline', comment='Professional Face ROI Extraction Architecture')
    dot.attr(rankdir='TB', size='12,12', dpi='300', fontname='Arial')

    # Define nodes with styles
    dot.attr('node', shape='box', style='filled', fillcolor='#E3F2FD', fontname='Arial', fontsize='12')
    
    # 1. Input Phase
    dot.node('A', 'RAW_UNSEGMENT_DATA\n(Unorganized Datasets)')
    
    # 2. Data Audit & Pre-validation
    with dot.subgraph(name='cluster_audit') as c:
        c.attr(style='rounded,dashed', color='#1565C0', label='Step 1: Deep Data Audit & Pre-Validation', fontname='Arial', fontsize='14', fontcolor='#1565C0')
        c.node('B1', 'Multi-Threaded Scanner\n(Recursively find JPG/PNG)')
        c.node('B2', 'Hash Calculation (MD5)\nRemove exact duplicates')
        c.node('B3', 'Base Metadata Check\n(Is Image Corrupt?)')
        c.node('B4', 'Laplacian Variance\n(Blur Calculation)')
        c.node('B5', 'Image Brightness/Contrast\n(Lighting calculation)')
        c.edge('B1', 'B2')
        c.edge('B2', 'B3')
        c.edge('B3', 'B4')
        c.edge('B4', 'B5')

    # 3. Quality Gates
    with dot.subgraph(name='cluster_gates') as c:
        c.attr(style='rounded', color='#D32F2F', label='Step 2: Medical-Grade Quality Gates', fontname='Arial', fontsize='14', fontcolor='#D32F2F')
        c.node('C1', 'Resolution Check\n(>= 224x224)', shape='diamond', fillcolor='#FFCDD2')
        c.node('C2', 'Blur Threshold\n(Variance >= 50)', shape='diamond', fillcolor='#FFCDD2')
        c.node('C3', 'Brightness Threshold\n(40 <= Mean <= 240)', shape='diamond', fillcolor='#FFCDD2')
        c.edge('C1', 'C2')
        c.edge('C2', 'C3')

    # 4. Face ROI Extraction
    with dot.subgraph(name='cluster_extraction') as c:
        c.attr(style='rounded,filled', color='#388E3C', fillcolor='#F1F8E9', label='Step 3: Face ROI Extraction', fontname='Arial', fontsize='14', fontcolor='#2E7D32')
        c.node('D1', 'RetinaFace Detection\n(Primary - High Accuracy)')
        c.node('D2', 'MediaPipe Fallback\n(Secondary - Edge Cases)')
        c.node('D3', 'Face Count Validation\n(Reject 0 or >1 faces)', shape='diamond', fillcolor='#C8E6C9')
        c.node('D4', 'Tight ROI Crop\n(Forehead to Chin, Cheeks)')
        c.node('D5', 'Aspect-Preserving Resize\n(512x512 Standard)')
        
        c.edge('D1', 'D3', label='Success', fontcolor='green')
        c.edge('D1', 'D2', label='Fail/No Face', fontcolor='red')
        c.edge('D2', 'D3', label='Detect')
        c.edge('D3', 'D4', label='Exactly 1 Face')
        c.edge('D4', 'D5')

    # 5. Output
    with dot.subgraph(name='cluster_output') as c:
        c.attr(style='rounded', color='#F57C00', label='Step 4: Output Generation', fontname='Arial', fontsize='14', fontcolor='#E65100')
        c.node('E1', 'SEGMENTED_DATA_ROI/\n(Pristine Face Crops)', shape='folder', fillcolor='#FFF3E0')
        c.node('E2', 'REPORTS/\n(roi_summary.csv / .json)', shape='folder', fillcolor='#FFF3E0')
    
    # Rejections
    dot.node('R', 'Discarded /\nLeft in RAW Folder', shape='ellipse', style='filled', fillcolor='#EEEEEE', fontcolor='#757575')

    # Main Flow Connections
    dot.edge('A', 'B1')
    dot.edge('B5', 'C1')
    
    # Gate Failures
    dot.edge('C3', 'D1', label='Pass', fontcolor='green')
    dot.edge('C1', 'R', color='red', style='dashed')
    dot.edge('C2', 'R', color='red', style='dashed')
    dot.edge('C3', 'R', color='red', style='dashed')
    
    # Extraction Failures
    dot.edge('D3', 'R', label='Invalid Count', color='red', style='dashed')
    
    # Extraction Success
    dot.edge('D5', 'E1')
    dot.edge('D5', 'E2', style='dashed', label='Log Success')
    dot.edge('R', 'E2', style='dashed', label='Log Rejection (w/ Reason)')

    # Render as JPEG
    dot.render(output_path, format='jpg', cleanup=True)
    print(f"Flowchart generated successfully at {output_path}.jpg")

if __name__ == "__main__":
    create_flowchart()
