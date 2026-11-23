import argparse
from model_pipeline import (prepare_data, train_model, save_model,
                            load_model, evaluate_model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True,
                        choices=["prepare", "train", "evaluate", "all"])
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data()

    if args.step == "prepare":
        print("Train :", x_train.shape, "Test :", x_test.shape)

    elif args.step == "train":
        model = train_model(x_train, y_train)
        save_model(model)

    elif args.step == "evaluate":
        model = load_model()
        evaluate_model(model, x_test, y_test)

    elif args.step == "all":
        model = train_model(x_train, y_train)
        save_model(model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
