import argparse
import datetime
import logging
import os

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument('--algorithm', type=str, default="fedavg",
                    choices=["fedavg", "fedcg", "fedfg", "trimmedmean", "median", "geometric", "foolsgold", "ganfilter", "ppfl"])
parser.add_argument('--dataset', type=str, default="fmnist",
                    choices=["fmnist", "fmnistnoniid", "eefmnistnoniid", "mnist", "mnistnoniid", "eemnistnoniid", "cifar", "cifarnoniid"])
parser.add_argument('--model', type=str, default="lenet5", choices=["lenet5", "resnet20"])
parser.add_argument('--distance', type=str, default="mse", choices=["none", "mse", "cos"])
parser.add_argument('--seed', type=int, default=10, help='seed for initializing training')
parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training')
parser.add_argument('--lr', type=float, default=1e-3, help="learning rate for optimizer")
parser.add_argument('--weight_decay', type=float, default=1e-3, help="weight decay for optimizer")
parser.add_argument('--noise_dim', type=int, default=100, help="the noise dim for the generator input")
parser.add_argument('--n_clients', type=int, default=10, help="the number of clients")

parser.add_argument('--num_classes', type=int, default=10, help='num for classes')
parser.add_argument('--image_channel', type=int, default=3, help="channel for images")
parser.add_argument('--image_size', type=int, default=32, help='size for images')

parser.add_argument('--local_epoch', type=int, default=10,
                    help="the epochs for clients' local task training")
parser.add_argument('--gan_epoch', type=int, default=10,
                    help="the epochs for clients' local gan training")
parser.add_argument('--flow_epoch', type=int, default=10,
                    help="the epochs for clients' local flow matching training")
parser.add_argument('--global_epoch', type=int, default=10, help="the epochs for server's training")
parser.add_argument('--global_iter_per_epoch', type=int, default=100,
                    help="the number of iteration per epoch for server training")
parser.add_argument('--add_noise', dest='add_noise', action='store_true', default=False,
                    help="whether adding noise to image")
parser.add_argument('--noise_std', type=float, default=1., help="std for gaussian noise added to image")
parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
parser.add_argument('--data_dir', type=str, default="./data/", help="Data directory path")

parser.add_argument('--debug', action='store_true', help='enable debug output')

parser.add_argument('--attack_type', type=str, default="none",
                    choices=["none", "sign_flipping", "ipm", "mpaf"])
parser.add_argument('--attack_ratio', type=float, default=0.2)
parser.add_argument('--attack_start_round', type=int, default=20, help="The communication round to start attacks from")
parser.add_argument('--attack_noise_scale', type=float, default=0.1)
parser.add_argument('--gradient_scale_factor', type=int, default=1000)
parser.add_argument('--kappa', type=float, default=0.05)





# args = parser.parse_args()
args = parser.parse_known_args()[0]
current_time = datetime.datetime.now().strftime("%Y-%m-%d-%H:%M-%S")
# args.name = args.name + '-%s' % current_time

if args.dataset == "fmnist" or args.dataset == "mnist" or args.dataset == "fmnistnoniid" or args.dataset == "mnistnoniid" or args.dataset == "eefmnistnoniid" or args.dataset == "eemnistnoniid":
    args.image_channel = 1
    args.num_classes = 10
elif args.dataset == "cifar" or args.dataset == "cifarnoniid":
    args.num_classes = 10

if args.model == "lenet5":
    # extractor input size [1*32*32]
    args.image_size = 32
    # extractor ouput size [16*5*5]
    args.feature_num = 16
    args.feature_size = 5
elif args.model == "resnet20":
    # extractor input size [3*32*32]
    args.image_size = 32
    # extractor ouput size [64*8*8]
    args.feature_num = 64
    args.feature_size = 8

if args.algorithm == "fedcg" or "fedfg":
    args.name = args.algorithm + '_' + args.dataset + str(
        args.n_clients) + '_' + args.model + '_' + args.distance + '_' + str(args.seed)
else:
    args.name = args.algorithm + '_' + args.dataset + str(args.n_clients) + '_' + args.model + '_' + str(args.seed)

if args.attack_type == "none":
    args.dir = 'results/' + args.attack_type + '/bs' + str(args.batch_size) + 'lr' + str(args.lr) + 'wd' + str(args.weight_decay)
else:
    args.dir = 'results/' + 'attack_at' + str(args.attack_start_round) + '/' + args.attack_type + str(args.attack_ratio) + '/bs' + str(args.batch_size) + 'lr' + str(args.lr) + 'wd' + str(args.weight_decay)

args.checkpoint_dir = os.path.join(args.dir, args.name, 'checkpoint')
os.makedirs(args.checkpoint_dir, exist_ok=True)

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
fileHandler = logging.FileHandler(os.path.join(args.dir, args.name, 'log.txt'), mode='a')
fileHandler.setLevel(logging.INFO)
consoleHandler = logging.StreamHandler()
consoleHandler.setLevel(logging.INFO)
formatter = logging.Formatter('[%(asctime)s] {%(filename)s:%(lineno)d} %(levelname)s - %(message)s',
                              datefmt='%Y-%m-%d %H:%M:%S')
consoleHandler.setFormatter(formatter)
fileHandler.setFormatter(formatter)
logger.addHandler(fileHandler)
logger.addHandler(consoleHandler)
if torch.cuda.is_available():
    torch.cuda.set_device(args.gpu)
