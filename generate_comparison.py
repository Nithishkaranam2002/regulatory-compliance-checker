import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

results_dir = 'results'

model_files = {
    'BERT': 'metrics_bert-base-uncased.json',
    'RoBERTa': 'metrics_roberta-base.json',
    'Legal-BERT': 'metrics_nlpaueb_legal-bert-base-uncased.json'
}

all_metrics = {}

print("Loading metrics...\n")
for model_name, filename in model_files.items():
    filepath = os.path.join(results_dir, filename)
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            all_metrics[model_name] = json.load(f)
        print(f"✓ Loaded {model_name}")
    else:
        print(f"✗ Missing {filename}")

with open(f'{results_dir}/metrics.json', 'w') as f:
    json.dump(all_metrics, f, indent=4)
print(f"\n✓ Saved combined metrics to {results_dir}/metrics.json")

df = pd.DataFrame(all_metrics).T
df.to_csv(f'{results_dir}/comparison_table.csv')
print(f"✓ Saved comparison table to {results_dir}/comparison_table.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar', ax=axes[0], width=0.8)
axes[0].set_title('Classification Metrics Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_xlabel('Model', fontsize=12)
axes[0].legend(['Accuracy', 'Precision', 'Recall', 'F1-Score'], loc='lower right')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
axes[0].grid(axis='y', alpha=0.3)
axes[0].set_ylim([0, 1])

for container in axes[0].containers:
    axes[0].bar_label(container, fmt='%.3f', fontsize=8)

df[['roc_auc']].plot(kind='bar', ax=axes[1], color='green', width=0.6)
axes[1].set_title('ROC-AUC Score Comparison', fontsize=14, fontweight='bold')
axes[1].set_ylabel('ROC-AUC Score', fontsize=12)
axes[1].set_xlabel('Model', fontsize=12)
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
axes[1].grid(axis='y', alpha=0.3)
axes[1].set_ylim([0, 1])

for container in axes[1].containers:
    axes[1].bar_label(container, fmt='%.3f', fontsize=10)

plt.tight_layout()
plt.savefig(f'{results_dir}/metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Saved metrics comparison to {results_dir}/metrics_comparison.png")

print("\n" + "="*60)
print("All comparison files generated successfully!")
print("="*60)
print(f"\nCheck the '{results_dir}/' folder for:")
print("  - metrics.json")
print("  - comparison_table.csv")
print("  - metrics_comparison.png")
print("  - confusion_matrix_*.png (already exist)")