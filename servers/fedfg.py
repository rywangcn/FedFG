import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config   import args, logger, device
from models   import Classifier
from FMmodels import Generator
from utils    import set_seed, add_gaussian_noise


class Server:

    def __init__(self, clients):
        self.clients = clients

        sizes = np.array([c.train_size for c in clients], dtype=float)
        self.avgweights = sizes / sizes.sum()
        logger.info("client avg_weights: %s", self.avgweights.tolist())

        self.aggregation_weights_G = self.avgweights.copy()
        self.aggregation_weights_C = self.avgweights.copy()
        self.last_round_acc_weights = None

        self._init_global_net()

    def _init_global_net(self):
        set_seed(args.seed)
        self.global_net = nn.ModuleDict({
            "generator":  Generator(),
            "classifier": Classifier(),
        })
        self._freeze(["generator", "classifier"], True)
        self.GC_opt = optim.Adam(
            [{"params": self.global_net[m].parameters()}
             for m in ["generator", "classifier"]],
            lr=args.lr
        )
        self.global_net.to(device)

        self.CE  = nn.CrossEntropyLoss().to(device)
        self.KLD = nn.KLDivLoss(reduction="batchmean").to(device)

    def _freeze(self, modules, flag: bool):
        for m in modules:
            for p in self.global_net[m].parameters():
                p.requires_grad = not flag
            self.global_net[m].eval() if flag else self.global_net[m].train()

    def receive(self, models):
        gen_params = [c.net["generator"].state_dict() for c in self.clients]
        cls_params = [c.net["classifier"].state_dict() for c in self.clients]

        merged = {}
        for k in gen_params[0]:
            merged[k] = sum(w * p[k] for w, p in zip(self.aggregation_weights_G,
                                                     gen_params))
        self.global_net["generator"].load_state_dict(merged)

        merged = {}
        for k in cls_params[0]:
            merged[k] = sum(w * p[k] for w, p in zip(self.aggregation_weights_C,
                                                     cls_params))
        self.global_net["classifier"].load_state_dict(merged)

    def send(self, models):
        for m in models:
            g_param = self.global_net[m].state_dict()
            for c in self.clients:
                c.net[m].load_state_dict(g_param)

    @torch.no_grad()
    def _agg_acc_real(self):
        correct = total = 0
        for c in self.clients:
            for x, y in c.valloader:
                if args.add_noise:
                    x = add_gaussian_noise(x, 0., c.noise_std)
                x, y = x.to(device), y.to(device)
                feat = c.net["extractor"](x)
                pred = self.global_net["classifier"](feat)
                correct += (pred.argmax(1) == y).float().sum()
                total   += y.size(0)
        return (correct / total).item()

    @torch.no_grad()
    def _agg_acc_synth(self, batches=100):
        correct = total = 0
        for _ in range(batches):
            y = torch.randint(0, args.num_classes, (args.batch_size,),
                              device=device)
            feat = self.global_net["generator"].sample(args.batch_size, y,
                                                       device)
            pred = self.global_net["classifier"](feat)
            correct += (pred.argmax(1) == y).float().sum()
            total   += y.size(0)
        return (correct / total).item()

    @staticmethod
    def _hellinger(p, q):
        return torch.sqrt(((torch.sqrt(p) - torch.sqrt(q)) ** 2).sum(-1)) \
               / math.sqrt(2)

    @torch.no_grad()
    def _pairwise_distance(self, batches=100):
        n = len(self.clients)
        dist_sum = torch.zeros(n, n, device=device)

        for _ in range(batches):
            y = torch.randint(0, args.num_classes, (args.batch_size,),
                              device=device)
            feat = self.global_net["generator"].sample(args.batch_size, y,
                                                       device)

            probs = []
            for c in self.clients:
                logits = c.net["classifier"](feat.detach())
                probs.append(torch.softmax(logits, -1))
            probs = torch.stack(probs)

            for i in range(n):
                for j in range(i, n):
                    d = self._hellinger(probs[i], probs[j]).mean()
                    dist_sum[i, j] += d
                    if i != j:
                        dist_sum[j, i] += d

        return (dist_sum / batches).mean(-1)

    def global_aggregate(self, current_round=None):
        set_seed(args.seed)
        logger.info("Server aggregation start ...")

        acc_scores = []
        with torch.no_grad():
            for c in self.clients:
                correct = total = 0
                for _ in range(100):
                    y = torch.randint(0, args.num_classes, (args.batch_size,),
                                      device=device)
                    feat = self.global_net["generator"].sample(args.batch_size,
                                                               y, device)
                    pred = c.net["classifier"](feat)
                    correct += (pred.argmax(1) == y).float().sum()
                    total   += y.size(0)
                acc_scores.append((correct / total).item())
        acc_scores = np.array(acc_scores)
        acc_weights = acc_scores.copy()
        acc_weights /= acc_weights.sum() + 1e-9
        logger.info("Acc-weights : %s", acc_weights.tolist())

        outlier_scores = self._pairwise_distance()
        outlier_np = outlier_scores.cpu().numpy()
        num_clients = len(self.clients)

        median = np.median(outlier_np)
        mad    = np.median(np.abs(outlier_np - median)) + 1e-6
        threshold = median + 3 * 1.4826 * mad

        malicious_idx = set(np.where(outlier_np > threshold)[0])
        logger.info("Outlier scores : %s", outlier_np.tolist())
        logger.info("Median=%.4f  MAD=%.4f  threshold=%.4f",
                    median, mad, threshold)

        low_acc_idx = set(np.where(acc_weights < args.kappa)[0])
        if len(low_acc_idx):
            logger.info("Low-ACC (<0.05) clients idx : %s",
                        sorted(low_acc_idx))
        malicious_idx |= low_acc_idx

        benign_idx = [i for i in range(num_clients)
                    if i not in malicious_idx]

        if len(benign_idx) == 0:
            logger.warning("All clients filtered! keeping only non-low-ACC.")
            malicious_idx = low_acc_idx.copy()
            benign_idx    = [i for i in range(num_clients)
                            if i not in low_acc_idx]

            if len(benign_idx) == 0:
                logger.warning("Still no benign client after removing low-ACC, fall back to FedAvg.")
                benign_idx    = list(range(num_clients))
                malicious_idx = set()

        logger.info("Detected malicious idx : %s", sorted(malicious_idx))
        logger.info("Benign   clients idx   : %s", benign_idx)

        acc_weights_benign = acc_weights[benign_idx]
        acc_weights_benign /= acc_weights_benign.sum() + 1e-9

        full_weight_G = np.zeros(num_clients)
        full_weight_C = np.zeros(num_clients)
        full_weight_G[benign_idx] = acc_weights_benign
        full_weight_C[benign_idx] = acc_weights_benign

        benign_clients = [self.clients[i] for i in benign_idx]
        benign_w       = acc_weights_benign

        gen_params = [c.net["generator"].state_dict() for c in benign_clients]
        merged = {k: sum(w * p[k] for w, p in zip(benign_w, gen_params))
                  for k in gen_params[0]}
        self.global_net["generator"].load_state_dict(merged)

        cls_params = [c.net["classifier"].state_dict() for c in benign_clients]
        merged = {k: sum(w * p[k] for w, p in zip(benign_w, cls_params))
                  for k in cls_params[0]}
        self.global_net["classifier"].load_state_dict(merged)

        self.aggregation_weights_G = full_weight_G
        self.aggregation_weights_C = full_weight_C
        self.last_round_acc_weights = acc_weights.copy()

        real_acc  = self._agg_acc_real()
        synth_acc = self._agg_acc_synth()
        logger.info("After aggregation - real ACC:  %.4f | synth ACC: %.4f",
                    real_acc, synth_acc)
