"""
HackerRank Orchestrate — Message Notification Router
Main Entry Point
"""

import os
import sys
import pandas as pd

# Add repo root to sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from code.media_processor import enrich_messages_with_media
from code.context_builder import ContextBuilder
from code.router_engine import NotificationRouter

def run_pipeline(dataset_dir=None, output_path=None):
    if dataset_dir is None:
        dataset_dir = os.path.join(REPO_ROOT, "dataset")
    if output_path is None:
        output_path = os.path.join(dataset_dir, "output.csv")

    print(f"Loading input dataset from {dataset_dir}...")
    messages_path = os.path.join(dataset_dir, "messages.csv")
    if not os.path.exists(messages_path):
        raise FileNotFoundError(f"Input messages file not found: {messages_path}")

    messages = pd.read_csv(messages_path)
    print(f"Loaded {len(messages)} messages for routing.")

    print("Enriching messages with multimodal media context...")
    messages_enriched = enrich_messages_with_media(messages, dataset_dir)

    print("Building contextual feature maps and evidence index...")
    cb = ContextBuilder(dataset_dir)
    router = NotificationRouter(cb)

    results = []
    print("Routing messages...")
    for idx, row in messages_enriched.iterrows():
        full_text = str(row.get('full_text', ''))
        pred = router.route_message(row, full_text)
        
        results.append({
            'message_id': row['message_id'],
            'action': pred['action'],
            'message_type': pred['message_type'],
            'reason': pred['reason'],
            'confidence': round(float(pred['confidence']), 2),
            'evidence_message_ids': pred['evidence_message_ids']
        })

    output_df = pd.DataFrame(results)

    # Re-order columns strictly according to project contract
    required_cols = ['message_id', 'action', 'message_type', 'reason', 'confidence', 'evidence_message_ids']
    output_df = output_df[required_cols]

    # Save to dataset/output.csv
    output_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

    # Also save to root output.csv if different
    root_output = os.path.join(REPO_ROOT, "output.csv")
    if root_output != output_path:
        output_df.to_csv(root_output, index=False)
        print(f"Copy saved to top-level {root_output}")

    # Print summary statistics
    print("\nRouting Summary:")
    print("Action Breakdown:")
    print(output_df['action'].value_counts())
    print("\nMessage Type Breakdown:")
    print(output_df['message_type'].value_counts())
    print(f"\nTotal Processed: {len(output_df)} rows.")

    return output_df

if __name__ == "__main__":
    run_pipeline()
