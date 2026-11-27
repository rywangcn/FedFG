from collections import Counter

import torch
import numpy as np
import torchvision.datasets as datasets
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torch.utils.data import Subset, ConcatDataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
import os
from config import args, logger


class CustomDataset(Dataset):

    def __init__(self, dataset, transform):
        super(CustomDataset, self).__init__()
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image = self.dataset[idx][0]
        image = self.transform(image)
        label = self.dataset[idx][1]
        return image, label


def print_data_distribution(train_data, val_data, test_data):
    text = "train data: "
    train_label = Counter([data[1] for data in train_data])
    for j in range(args.num_classes):
        text += str("%2d:%-4d," % (j, train_label[j]))
    logger.info(text)
    text = "val   data: "
    val_label = Counter([data[1] for data in val_data])
    for j in range(args.num_classes):
        text += str("%2d:%-4d," % (j, val_label[j]))
    logger.info(text)
    text = "test  data: "
    test_label = Counter([data[1] for data in test_data])
    for j in range(args.num_classes):
        text += str("%2d:%-4d," % (j, test_label[j]))
    logger.info(text)


def dirichlet_split(labels: np.ndarray, n_clients: int, alpha: float):
    num_classes = len(np.unique(labels))
    class_indices = {c: np.where(labels == c)[0] for c in range(num_classes)}
    for c in class_indices:
        np.random.shuffle(class_indices[c])

    client_indices = [[] for _ in range(n_clients)]

    for c in range(num_classes):
        idx_c = class_indices[c]
        n_c = len(idx_c)
        proportions = np.random.dirichlet([alpha] * n_clients)
        cnts = (proportions * n_c).astype(int)

        for _ in range(n_c - cnts.sum()):
            cnts[np.argmax(proportions)] += 1

        start = 0
        for cid, cnt in enumerate(cnts):
            if cnt > 0:
                client_indices[cid].extend(idx_c[start:start + cnt])
            start += cnt

    for cid in range(n_clients):
        np.random.shuffle(client_indices[cid])

    return client_indices


def _iid_split_indices(total_size: int, n_clients: int, rng: np.random.Generator = None):
    if rng is None:
        rng = np.random.default_rng()
    idx = rng.permutation(total_size)
    per = total_size // n_clients
    splits = []
    for i in range(n_clients):
        start = per * i
        end = per * (i + 1) if i < n_clients - 1 else total_size
        splits.append(idx[start:end])
    return splits


class FMNIST():

    def __init__(self):
        pass

    def data_partition(self):

        train_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        test_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        trainset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=True, download=True, transform=train_transform
        )
        testset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=False, download=True, transform=test_transform
        )

        self.trainsets = []
        self.valsets = []
        self.testsets = []

        train_splits = _iid_split_indices(len(trainset), args.n_clients)

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        half = test_size // 2
        val_pool = test_idx[:half]
        test_pool = test_idx[half:]

        val_splits = _iid_split_indices(len(val_pool), args.n_clients)
        test_splits = _iid_split_indices(len(test_pool), args.n_clients)

        for i in range(args.n_clients):
            train_data = Subset(trainset, train_splits[i])
            val_data = Subset(testset, val_pool[val_splits[i]])
            test_data = Subset(testset, test_pool[test_splits[i]])

            self.trainsets.append(train_data)
            self.valsets.append(val_data)
            self.testsets.append(test_data)

            logger.info("client id:%2d" % (i))
            print_data_distribution(train_data, val_data, test_data)

        return self.trainsets, self.valsets, self.testsets


class FMNIST_noniid:
    def __init__(self, alpha: float = 0.5, seed: int = args.seed):
        self.alpha = alpha
        self.seed = seed
        assert self.alpha > 0, "Dirichlet alpha > 0"

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def data_partition(self):
        train_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        test_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        trainset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=True, download=True, transform=train_tf
        )
        testset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=False, download=True, transform=test_tf
        )

        labels_np = np.array(trainset.targets)
        client_train_ids = dirichlet_split(labels_np, args.n_clients, self.alpha)
        self.trainsets = [Subset(trainset, ids) for ids in client_train_ids]

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        split = int(test_size / args.n_clients / 2)

        self.valsets, self.testsets = [], []
        for i in range(args.n_clients):
            val_idx = test_idx[split * i: split * (i + 1)]
            tst_idx = test_idx[split * (i + args.n_clients):
                               split * (i + 1 + args.n_clients)]

            self.valsets.append(Subset(testset, val_idx))
            self.testsets.append(Subset(testset, tst_idx))

            logger.info(f"client id:{i:2d} (FMNIST α={self.alpha})")
            print_data_distribution(self.trainsets[i],
                                    self.valsets[i],
                                    self.testsets[i])

        return self.trainsets, self.valsets, self.testsets


class FMNIST_enoniid:
    def __init__(self, alpha: float = 0.2, seed: int = args.seed):
        self.alpha = alpha
        self.seed = seed
        assert self.alpha > 0, "Dirichlet alpha > 0"

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def data_partition(self):
        train_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        test_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        trainset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=True, download=True, transform=train_tf
        )
        testset = datasets.FashionMNIST(
            root=os.path.join(args.data_dir, "fmnist"),
            train=False, download=True, transform=test_tf
        )

        labels_np = np.array(trainset.targets)
        client_train_ids = dirichlet_split(labels_np, args.n_clients, self.alpha)
        self.trainsets = [Subset(trainset, ids) for ids in client_train_ids]

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        split = int(test_size / args.n_clients / 2)

        self.valsets, self.testsets = [], []
        for i in range(args.n_clients):
            val_idx = test_idx[split * i: split * (i + 1)]
            tst_idx = test_idx[split * (i + args.n_clients):
                               split * (i + 1 + args.n_clients)]

            self.valsets.append(Subset(testset, val_idx))
            self.testsets.append(Subset(testset, tst_idx))

            logger.info(f"client id:{i:2d} (FMNIST α={self.alpha})")
            print_data_distribution(self.trainsets[i],
                                    self.valsets[i],
                                    self.testsets[i])

        return self.trainsets, self.valsets, self.testsets


class MNIST():

    def __init__(self):
        pass

    def data_partition(self):
        train_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        test_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        trainset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=True, download=True, transform=train_transform
        )
        testset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=False, download=True, transform=test_transform
        )

        self.trainsets = []
        self.valsets = []
        self.testsets = []

        train_splits = _iid_split_indices(len(trainset), args.n_clients)

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        half = test_size // 2
        val_pool = test_idx[:half]
        test_pool = test_idx[half:]

        val_splits = _iid_split_indices(len(val_pool), args.n_clients)
        test_splits = _iid_split_indices(len(test_pool), args.n_clients)

        for i in range(args.n_clients):
            train_data = Subset(trainset, train_splits[i])
            val_data = Subset(testset, val_pool[val_splits[i]])
            test_data = Subset(testset, test_pool[test_splits[i]])

            self.trainsets.append(train_data)
            self.valsets.append(val_data)
            self.testsets.append(test_data)

            logger.info("client id:%2d" % (i))
            print_data_distribution(train_data, val_data, test_data)

        return self.trainsets, self.valsets, self.testsets


class MNIST_noniid:
    def __init__(self, alpha: float = 0.5, seed: int = args.seed):
        self.alpha = alpha
        self.seed = seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def data_partition(self):
        train_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        test_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        trainset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=True, download=True, transform=train_tf
        )
        testset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=False, download=True, transform=test_tf
        )

        label_np = np.array(trainset.targets)
        client_train_ids = dirichlet_split(label_np, args.n_clients, self.alpha)
        self.trainsets = [Subset(trainset, ids) for ids in client_train_ids]

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        split = int(test_size / args.n_clients / 2)

        self.valsets, self.testsets = [], []
        for i in range(args.n_clients):
            val_idx = test_idx[split * i: split * (i + 1)]
            tst_idx = test_idx[split * (i + args.n_clients):
                               split * (i + 1 + args.n_clients)]
            self.valsets.append(Subset(testset, val_idx))
            self.testsets.append(Subset(testset, tst_idx))

            logger.info(f"client id:{i:2d} (MNIST α={self.alpha})")
            print_data_distribution(self.trainsets[i],
                                    self.valsets[i],
                                    self.testsets[i])

        return self.trainsets, self.valsets, self.testsets


class MNIST_enoniid:
    def __init__(self, alpha: float = 0.2, seed: int = args.seed):
        self.alpha = alpha
        self.seed = seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def data_partition(self):
        train_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        test_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        trainset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=True, download=True, transform=train_tf
        )
        testset = datasets.MNIST(
            root=os.path.join(args.data_dir, "mnist"),
            train=False, download=True, transform=test_tf
        )

        label_np = np.array(trainset.targets)
        client_train_ids = dirichlet_split(label_np, args.n_clients, self.alpha)
        self.trainsets = [Subset(trainset, ids) for ids in client_train_ids]

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        split = int(test_size / args.n_clients / 2)

        self.valsets, self.testsets = [], []
        for i in range(args.n_clients):
            val_idx = test_idx[split * i: split * (i + 1)]
            tst_idx = test_idx[split * (i + args.n_clients):
                               split * (i + 1 + args.n_clients)]
            self.valsets.append(Subset(testset, val_idx))
            self.testsets.append(Subset(testset, tst_idx))

            logger.info(f"client id:{i:2d} (MNIST α={self.alpha})")
            print_data_distribution(self.trainsets[i],
                                    self.valsets[i],
                                    self.testsets[i])

        return self.trainsets, self.valsets, self.testsets


class Cifar():
    def __init__(self):
        pass

    def data_partition(self):

        train_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        test_transform = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        trainset = datasets.CIFAR10(
            root=os.path.join(args.data_dir, "cifar"),
            train=True, download=True, transform=train_transform
        )
        testset = datasets.CIFAR10(
            root=os.path.join(args.data_dir, "cifar"),
            train=False, download=True, transform=test_transform
        )

        self.trainsets = []
        self.valsets = []
        self.testsets = []

        train_splits = _iid_split_indices(len(trainset), args.n_clients)

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        half = test_size // 2
        val_pool = test_idx[:half]
        test_pool = test_idx[half:]

        val_splits = _iid_split_indices(len(val_pool), args.n_clients)
        test_splits = _iid_split_indices(len(test_pool), args.n_clients)

        for i in range(args.n_clients):
            train_data = Subset(trainset, train_splits[i])
            val_data = Subset(testset, val_pool[val_splits[i]])
            test_data = Subset(testset, test_pool[test_splits[i]])

            self.trainsets.append(train_data)
            self.valsets.append(val_data)
            self.testsets.append(test_data)

            logger.info("client id:%2d" % (i))
            print_data_distribution(train_data, val_data, test_data)

        return self.trainsets, self.valsets, self.testsets


class Cifar_noniid:
    def __init__(self, alpha: float = 0.5, seed: int = args.seed):
        self.alpha = alpha
        self.seed = seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def data_partition(self):
        train_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        test_tf = transforms.Compose([
            transforms.Resize([args.image_size, args.image_size]),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        trainset = datasets.CIFAR10(
            root=os.path.join(args.data_dir, "cifar"),
            train=True, download=True, transform=train_tf
        )
        testset = datasets.CIFAR10(
            root=os.path.join(args.data_dir, "cifar"),
            train=False, download=True, transform=test_tf
        )

        label_np = np.array(trainset.targets)
        client_train_ids = dirichlet_split(label_np, args.n_clients, self.alpha)
        self.trainsets = [Subset(trainset, ids) for ids in client_train_ids]

        test_size = len(testset)
        test_idx = np.random.permutation(test_size)
        split = int(test_size / args.n_clients / 2)

        self.valsets, self.testsets = [], []
        for i in range(args.n_clients):
            val_idx = test_idx[split * i: split * (i + 1)]
            tst_idx = test_idx[split * (i + args.n_clients):
                               split * (i + 1 + args.n_clients)]
            self.valsets.append(Subset(testset, val_idx))
            self.testsets.append(Subset(testset, tst_idx))

            logger.info(f"client id:{i:2d} (CIFAR α={self.alpha})")
            print_data_distribution(self.trainsets[i],
                                    self.valsets[i],
                                    self.testsets[i])

        return self.trainsets, self.valsets, self.testsets


if __name__ == "__main__":
    fmnist = FMNIST()
    fmnist.data_partition()
