A Transformer-Based Multi-Class Classification System for Legal Clauses
1. Introduction
This project presents an end-to-end natural language processing (NLP) system designed to classify legal and contractual clauses into predefined compliance categories. The objective is to explore how transformer-based language models can automate compliance review processes by identifying clause types within legal documents. The system leverages modern pretrained language models—BERT, RoBERTa, and Legal-BERT—and evaluates their relative performance on a standardized legal dataset.
The project demonstrates dataset preprocessing, tokenization, fine-tuning of transformer architectures, generation of evaluation metrics, model comparison, and prediction on unseen text.


2. Project Structure
regulatory-compliance-checker/
│
├── data/
│   └── ledgar_clauses.csv                 # Preprocessed dataset used for training
│
├── models/                                 # Fine-tuned model checkpoints
│   ├── bert-base-uncased/
│   ├── roberta-base/
│   └── legal-bert-base/
│
├── results/
│   ├── metrics_*.json                      # Evaluation metrics for each model
│   ├── predictions_*.csv                   # Predictions on test set
│   ├── confusion_matrix_*.png              # Confusion matrices
│   ├── metrics_comparison.png              # Model comparison visualization
│   └── comparison_table.csv                # Aggregate performance table
│
├── src/
│   ├── data_preprocessing.py               # Dataset loading and preprocessing
│   ├── train.py                            # Model training pipeline
│   ├── evaluate.py                         # Evaluation script
│   ├── predict.py                          # Inference script for new clauses
│   ├── fix_roc.py                          # Multi-class ROC-AUC correction
│   └── generate_comparison.py              # Comparative analysis of all models
│
├── main.py                                 # Main controller script for all modes
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation



3. Dependencies and Environment Setup
The project requires Python 3.12+ and uses uv for virtual environment management.
3.1 Create and activate environment
uv venv
source .venv/bin/activate
3.2 Install required packages
uv pip install -r requirements.txt
If additional packages are needed:
uv pip install torch transformers datasets pandas scikit-learn matplotlib seaborn tqdm
All dependencies are specified in the project’s requirements.txt.

4. Dataset
The system uses the LEDGAR dataset from the LexGLUE benchmark, a legal NLP dataset containing contract clauses labeled into over 80 categories. The dataset is automatically downloaded and preprocessed using the preprocessing script.
To generate the processed dataset:
python main.py --mode prep
This command downloads LEDGAR, extracts the relevant fields, and creates data/ledgar_clauses.csv.

5. Model Training
Three transformer models were fine-tuned for multi-class classification:
BERT Base Uncased
RoBERTa Base
Legal-BERT (nlpaueb/legal-bert-base-uncased)
To train all models:
python main.py --mode train
Training includes dataset tokenization, batching, optimization, validation, and checkpoint saving. Training outputs are stored in the models/ and results/ directories.


6. Evaluation
Model performance is assessed using:
Accuracy
Precision
Recall
F1-Score
ROC-AUC (macro average for multi-class)
Evaluate all models:
python main.py --mode eval
The evaluation script reads all metrics_*.json files and prints a structured summary.


7. ROC-AUC Adjustment for Multi-Class Classification
Since ROC-AUC computation for multi-class problems is non-trivial, especially with one-vs-rest schemes, missing values (NaN) may occur during evaluation. A correction utility is provided:
python fix_roc.py
After correction, reevaluate:
python src/evaluate.py

8. Comparative Analysis
To generate consolidated comparisons across all models, including tables and visual plots:
python generate_comparison.py
Outputs include:
metrics.json
comparison_table.csv
metrics_comparison.png
These files summarize each model’s relative performance and support the final analysis.

9. Inference on New Legal Clauses
The system can classify any input clause into one of the predefined categories.
9.1 Using the main controller
python main.py --mode predict --text "Example contract clause..."
9.2 Using the prediction script directly
python src/predict.py
The script outputs:
predicted label ID
predicted label name
probability distribution across classes
model used for inference

10. Findings and Outcomes
Through this project, the following outcomes are demonstrated:
Legal-BERT outperforms general-purpose models (BERT, RoBERTa) due to domain-specific pretraining
Multi-class classification over legal clauses is feasible and yields reliable accuracy
The system provides a replicable and modular pipeline for legal-text analysis
Fine-tuned models can support downstream compliance automation tasks
This project establishes a foundational framework for automated legal analysis and can be extended for document summarization, risk assessment, or policy compliance verification.



11. Conclusion
The Regulatory Compliance Checker represents a complete academic experiment in transformer-based legal text classification. It demonstrates the integration of dataset preparation, model fine-tuning, evaluation, comparative analysis, and prediction capabilities. The pipeline is modular, reproducible, and suitable for further research or extension into production-level compliance tools.


12. References
Chalkidis, I., et al. "LexGLUE: A Benchmark Dataset for Legal Language Understanding."
Devlin, J., et al. "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding."
Liu, Y., et al. "RoBERTa: A Robustly Optimized BERT Pretraining Approach."
Nikolakopoulos, A., et al. “Legal-BERT: The Muppets Straight Out of Law School.”
HuggingFace Transformers documentation


How to Run This Project
The instructions below assume you are in the root folder of the project:
regulatory-compliance-checker/
1. Create and activate a virtual environment
Using uv (recommended):
uv venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows (PowerShell)
Or with plain Python:
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows (PowerShell)
2. Install dependencies
uv pip install -r requirements.txt
# or
pip install -r requirements.txt
This installs all libraries required for preprocessing, training, evaluation, and prediction.
3. Prepare the dataset
This step downloads the LEDGAR dataset (LexGLUE) and creates a processed CSV file:
python main.py --mode prep
After this command, you should see:
data/ledgar_clauses.csv
4. Train the models
This command fine-tunes the three transformer models (BERT, RoBERTa, Legal-BERT) on the training split and evaluates them on the validation split:
python main.py --mode train
After training, you should see:
Model checkpoints in models/
Metrics and predictions in results/
Confusion matrices in results/confusion_matrix_*.png
5. Evaluate the trained models
To print a summary of the metrics (accuracy, precision, recall, F1, ROC–AUC) for all models:
python main.py --mode eval
# or equivalently:
python src/evaluate.py
This reads the metrics_*.json files in results/ and prints a concise report.
6. (Optional) Fix and finalize ROC–AUC values
If ROC–AUC was initially stored as NaN, run:
python fix_roc.py
python src/evaluate.py
This fills in valid multi-class ROC–AUC values and reprints the metrics.
7. Generate comparison plots and tables
To create an aggregated comparison of all models:
python generate_comparison.py
This produces:
results/metrics.json
results/comparison_table.csv
results/metrics_comparison.png
8. Run inference on a new clause (prediction)
To classify a new legal clause using the best model (Legal-BERT):
python main.py --mode predict --text "This agreement shall remain valid..."
The output includes:
the input text
predicted label ID
predicted label name
probability distribution over classes
model used for prediction


