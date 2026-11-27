from dataset import *
from utils import set_seed
# import copy

if args.algorithm == 'fedavg':
    from clients.fedavg import Client
    from servers.fedavg import Server
elif args.algorithm == 'fedfg':
    from clients.fedfg import Client
    from servers.fedfg import Server
elif args.algorithm == 'trimmedmean':
    from clients.fedavg import Client
    from servers.trimmedmean import Server
elif args.algorithm == 'median':
    from clients.fedavg import Client
    from servers.median import Server
elif args.algorithm == 'geometric':
    from clients.fedavg import Client
    from servers.geometric import Server
elif args.algorithm == 'foolsgold':
    from clients.fedavg import Client
    from servers.foolsgold import Server


def main():
    logger.info("#" * 100)
    logger.info(str(args))
    set_seed(args.seed)

    # create dataset
    logger.info("Clients' Data Partition")
    if args.dataset == "fmnist":
        dataset = FMNIST()
    elif args.dataset == "fmnistnoniid":
        dataset = FMNIST_noniid()
    elif args.dataset == "mnist":
        dataset = MNIST()
    elif args.dataset == "mnistnoniid":
        dataset = MNIST_noniid()
    elif args.dataset == "cifar":
        dataset = Cifar()
    elif args.dataset == "cifarnoniid":
        dataset = Cifar_noniid()
    elif args.dataset == "eefmnistnoniid":
        dataset = FMNIST_enoniid()
    elif args.dataset == "eemnistnoniid":
        dataset = MNIST_enoniid()

    # create clients and server
    if args.algorithm == 'trimmedmean':
        trainsets, valsets, testsets = dataset.data_partition()
        clients = []
        for i in range(args.n_clients):
            client = Client(i, trainsets[i], valsets[i], testsets[i])
            clients.append(client)
        server = Server(clients, args.attack_ratio)

    else:
        trainsets, valsets, testsets = dataset.data_partition()
        clients = []
        for i in range(args.n_clients):
            client = Client(i, trainsets[i], valsets[i], testsets[i])
            clients.append(client)
        server = Server(clients)

    #########################################################################################################################
    afterlocal_val_accs = [0.] * args.n_clients
    current_test_accs = [0.] * args.n_clients
    current_val_accs = [0.] * args.n_clients
    # best_test_accs = [0.] * args.n_clients
    best_round = -1
    avg_test_acc = 0
    avg_val_acc = 0
    best_test_acc = 0
    best_val_acc = 0

    if args.attack_type != 'none':
        num_attackers = int(args.n_clients * args.attack_ratio)
    else:
        num_attackers = 0
    num_benign_clients = args.n_clients - num_attackers

    # federated learning process
    current_round = 0
    while True:
        logger.info("** Communication Round:[%2d] Start! **" % current_round)

        for i in range(args.n_clients):
            clients[i].local_train(current_round)

        for i in range(args.n_clients):
            afterlocal_val_accs[i] = clients[i].local_val()

        # round val result
        logger.info("communication round:%2d, after local train result:" % current_round)
        for i in range(args.n_clients):
            logger.info("client:%2d, val acc:%2.6f" % (i, afterlocal_val_accs[i]))

        if num_benign_clients > 0:
            benign_val_acc = sum(afterlocal_val_accs[num_attackers:]) / num_benign_clients
            logger.info("For benign clients, average val acc: %.6f" % (benign_val_acc))


        # communication
        if args.algorithm == "fedavg"or args.algorithm == "trimmedmean" or args.algorithm == "median" or args.algorithm == "geometric" or args.algorithm == "foolsgold":
            server.receive(["extractor", "classifier"])
            server.send(["extractor", "classifier"])

        elif args.algorithm == "fedfg":
            server.receive(["generator", "classifier"])
            server.global_aggregate(current_round)
            server.send(["generator", "classifier"])



        for i in range(args.n_clients):
            current_test_accs[i] = clients[i].local_test()
            current_val_accs[i] = clients[i].local_val()

        if num_benign_clients > 0:
            avg_test_acc = sum(current_test_accs[num_attackers:]) / num_benign_clients
            avg_val_acc = sum(current_val_accs[num_attackers:]) / num_benign_clients

        if args.attack_type == 'none' or current_round >= args.attack_start_round:
            if avg_test_acc > best_test_acc:
                best_test_acc = avg_test_acc
                best_round = current_round
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc


        # round test result
        logger.info("communication round:%2d, after global aggregate result:" % current_round)
        for i in range(args.n_clients):
                logger.info("client:%2d, test acc:%2.6f" % (i, current_test_accs[i]))

        logger.info("For benign clients, best epoch:%2d, average best test acc : %.6f, average current test acc : %.6f, average best val acc : %.6f, average current val acc : %.6f" % (best_round, best_test_acc, avg_test_acc, best_val_acc, avg_val_acc))

        current_round += 1
        if current_round >= 100:   # 200
            break

    # final result
    logger.info("** Federated Learning Finish! **")


if __name__ == "__main__":
    main()
