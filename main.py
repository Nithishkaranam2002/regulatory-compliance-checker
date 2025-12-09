import argparse

from src.data_preprocessing import build_processed_csv
from src.train import train_all
from src.evaluate import evaluate_models
from src.predict import predict_clause


def main():
    parser = argparse.ArgumentParser(description="Regulatory Compliance Checker")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["prep", "train", "eval", "predict"],
        required=True,
        help="What to run: data prep, training, evaluation, or prediction.",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Clause text for prediction when --mode predict is used.",
    )
    args = parser.parse_args()

    if args.mode == "prep":
        build_processed_csv()
    elif args.mode == "train":
        train_all()
    elif args.mode == "eval":
        evaluate_models()
    elif args.mode == "predict":
        if not args.text:
            raise ValueError("Please provide --text when using --mode predict.")
        result = predict_clause(args.text)
        print(result)


if __name__ == "__main__":
    main()
