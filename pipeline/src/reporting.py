import json
import pandas as pd
from pathlib import Path
import time

def generate_audit_report(metrics_list, reports_dir):
    """
    Generates a CSV report from a list of audit metric dictionaries.
    """
    if not metrics_list:
        return None
        
    df = pd.DataFrame(metrics_list)
    out_csv = Path(reports_dir) / "data_audit_report.csv"
    df.to_csv(out_csv, index=False)
    
    # Save a quick summary json
    summary = {
        "total_images": len(df),
        "corrupted_images": int(df["is_corrupt"].sum()),
        "average_width": float(df["width"].mean()),
        "average_height": float(df["height"].mean()),
        "average_blur": float(df["blur_score"].mean()),
        "average_brightness": float(df["mean_brightness"].mean())
    }
    
    with open(Path(reports_dir) / "data_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
    return out_csv

def update_processing_log(log_data, reports_dir):
    """
    Appends processing results incrementally or manages an active session log.
    log_data is a dict containing processing statistics.
    """
    log_file = Path(reports_dir) / "processing_log.json"
    
    if log_file.exists():
        with open(log_file, "r") as f:
            try:
                data = json.load(f)
            except:
                data = []
    else:
        data = []
        
    data.append(log_data)
    
    with open(log_file, "w") as f:
        json.dump(data, f, indent=4)

def generate_roi_report(results_list, audit_stats_list, start_time, reports_dir):
    """
    Generates the final comprehensive ROI validation report for the pipeline.
    """
    df = pd.DataFrame(results_list)
    
    # Total time taken
    total_time = time.time() - start_time
    avg_time = total_time / len(df) if len(df) > 0 else 0
    
    # Aggregations
    total_scanned = len(audit_stats_list)
    total_valid_roi = int(df["success"].sum())
    total_salvaged = int(df["is_enhanced"].sum()) if "is_enhanced" in df.columns else 0
    total_rejected = total_scanned - total_valid_roi
    
    # Rejection Breakdown
    rejection_reasons = df[df["success"] == False]["reject_reason"].value_counts().to_dict()

    final_summary = {
        "total_raw_images_scanned": total_scanned,
        "total_valid_face_roi_saved": total_valid_roi,
        "total_salvaged_from_lighting": total_salvaged,
        "total_rejected": total_rejected,
        "roi_retention_percentage": round((total_valid_roi / total_scanned) * 100, 2) if total_scanned > 0 else 0,
        "rejection_breakdown": rejection_reasons,
        "processing_time_total_seconds": round(total_time, 2),
        "processing_time_per_image_seconds": round(avg_time, 2),
    }

    if total_valid_roi > 0:
        success_df = df[df["success"] == True]
        if "original_class" in success_df.columns:
            folder_stats_after = success_df.groupby("original_class").size().to_dict()
            
            audit_df = pd.DataFrame(audit_stats_list)
            folder_stats_before = audit_df.groupby("original_class").size().to_dict()
            
            folder_retention = {}
            for k, before_val in folder_stats_before.items():
                after_val = folder_stats_after.get(k, 0)
                folder_retention[k] = {
                    "before": before_val,
                    "after": after_val,
                    "retention_rate": round((after_val / before_val) * 100, 2) if before_val > 0 else 0
                }
            
            final_summary["folder_wise_retention"] = folder_retention

    with open(Path(reports_dir) / "roi_summary.json", "w") as f:
        json.dump(final_summary, f, indent=4)
        
    df.to_csv(Path(reports_dir) / "roi_summary.csv", index=False)
    
    return final_summary
