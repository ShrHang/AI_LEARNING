from data import load_cifar10, make_train_val_loaders
from model import SimpleCNN


def main():
    trainset = load_cifar10()
    testset = load_cifar10(train=False)
    train_loader, val_loader = make_train_val_loaders(trainset)

    img, label = trainset[0]
    print(type(trainset))
    print(img.shape)
    print(label)
    print(trainset.classes)

    print(len(train_loader.dataset), len(val_loader.dataset), len(testset))
    images, labels = next(iter(train_loader))
    print(images.shape, labels.shape)
    return images, labels


if __name__ == "__main__":
    images, labels = main()
    model = SimpleCNN()
    scores = model(images)
    print(scores.shape)
