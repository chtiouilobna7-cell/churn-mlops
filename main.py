import argparse
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data()
    print("Données prêtes :", x_train.shape, x_test.shape)

    model = None
    if args.train:
        model = train_model(x_train, y_train)
    if args.evaluate:
        if model is None:
            model = load_model()
        evaluate_model(model, x_test, y_test)
    if args.save:
        if model is None:
            model = train_model(x_train, y_train)
        save_model(model)


if __name__ == "__main__":
    main()
