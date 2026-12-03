"""Point d'entrée CLI du pipeline ML.

Exemples :
    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate
    python3 main.py --predict
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Churn ML pipeline")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument(
        "--predict", action="store_true", help="Predict on the test set"
    )
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    # Si --prepare : prépare les données
    if args.prepare:
        prepare_data()
        print("Data prepared.")

    # Si --train : prépare, entraîne et sauvegarde le modèle
    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    # Si --evaluate : prépare les données, charge et évalue le modèle
    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    # Si --predict : prédit sur le jeu de test avec le modèle sauvegardé
    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        predictions = predict(x_test)
        print(f"Predictions (first 10): {predictions[:10].tolist()}")

    # Si --save : entraîne et sauvegarde le modèle
    if args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    # Si --load : charge le modèle sauvegardé
    if args.load:
        load_model()


if __name__ == "__main__":
    main()
