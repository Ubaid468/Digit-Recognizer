"""Entry point: python main.py train | python main.py predict IMAGE"""
import argparse

from src.predict import predict
from src.train import train


def main():
    parser = argparse.ArgumentParser(description="Handwritten digit recognizer")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="compare models and save the best")
    p = sub.add_parser("predict", help="classify a digit image")
    p.add_argument("image")
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        print(f"Predicted digit: {predict(args.image)}")


if __name__ == "__main__":
    main()
