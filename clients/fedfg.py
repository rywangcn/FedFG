import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import copy
import random
from typing import List

from config import args, logger, device
from models import Extractor, Classifier
from FMmodels import Generator
from utils import AvgMeter, set_seed, add_gaussian_noise


def apply_sign_flipping_gradients(client):
    for p in client.net["classifier"].parameters():
        if p.grad is not None:
            p.grad.data.mul_(-1)


def ipm_forge(client, global_before: List[torch.Tensor]):
    with torch.no_grad():
        for p_layer, w_g in zip(client.net["classifier"].parameters(), global_before):
            w_new = p_layer.data
            p_layer.data.copy_(6.0 * w_g - 5.0 * w_new)


class _MPAF:
    base_state = None

    @staticmethod
    def init_base_state():
        if _MPAF.base_state is None:
            logger.info("[MPAF] Initialising global base model w′")
            base_net = nn.ModuleDict({
                "extractor": Extractor(),
                "classifier": Classifier()
            })
            _MPAF.base_state = copy.deepcopy(base_net.state_dict())


def mpaf_forge(client):
    _MPAF.init_base_state()
    lam = args.gradient_scale_factor

    forged_state = {}
    cur_state   = client.net.state_dict()
    base_state  = _MPAF.base_state

    for k, cur in cur_state.items():
        if not torch.is_floating_point(cur):
            forged_state[k] = cur.clone()
            continue

        if k in base_state:
            base = base_state[k].to(device)
            forged_state[k] = cur + lam * (base - cur)
        else:
            forged_state[k] = cur.clone()

    client.net.load_state_dict(forged_state, strict=True)
    logger.info(f"[MPAF] Client {client.id:02d} forged (λ={lam:g})")


class Client:

    def __init__(self, client_id, trainset, valset, testset):
        set_seed(args.seed)
        self.id = client_id
        self.trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                                      num_workers=0, pin_memory=True)
        self.valloader = DataLoader(valset, batch_size=args.batch_size * 10, shuffle=False,
                                    num_workers=0, pin_memory=False)
        self.testloader = DataLoader(testset, batch_size=args.batch_size * 10, shuffle=False,
                                     num_workers=0, pin_memory=False)

        self.train_size, self.val_size, self.test_size = len(trainset), len(valset), len(testset)
        logger.info("client:%2d, train:%4d, val:%4d, test:%4d",
                    self.id, self.train_size, self.val_size, self.test_size)

        self.init_net()

    def get_params(self, keys):
        return [{"params": self.net[k].parameters()} for k in keys]

    def frozen_net(self, keys, frozen=True):
        for k in keys:
            for p in self.net[k].parameters():
                p.requires_grad = not frozen
            self.net[k].eval() if frozen else self.net[k].train()

    def init_net(self):
        self.net = nn.ModuleDict({
            "extractor": Extractor(),
            "classifier": Classifier(),
            "generator": Generator()
        }).to(device)

        self.frozen_net(["extractor", "classifier", "generator"], True)

        self.EC_optimizer = optim.Adam(self.get_params(["extractor", "classifier"]),
                                       lr=args.lr, weight_decay=args.weight_decay)
        self.G_optimizer = optim.Adam(self.get_params(["generator"]),
                                      lr=args.lr, betas=(0.5, 0.999))

        self.CE_criterion = nn.CrossEntropyLoss().to(device)

    @torch.no_grad()
    def local_val(self):
        c, t = 0, 0
        for x, y in self.valloader:
            x, y = x.to(device), y.to(device)
            c += (self.net["classifier"](self.net["extractor"](x)).argmax(1) == y).sum()
            t += y.size(0)
        return (c / t).item()

    @torch.no_grad()
    def local_test(self):
        c, t = 0, 0
        for x, y in self.testloader:
            x, y = x.to(device), y.to(device)
            c += (self.net["classifier"](self.net["extractor"](x)).argmax(1) == y).sum()
            t += y.size(0)
        return (c / t).item()

    @torch.no_grad()
    def compute_fm_acc(self, n_batch=100):
        c, t = 0, 0
        for _ in range(n_batch):
            y = torch.randint(0, args.num_classes, (args.batch_size,), device=device)
            feat = self.net["generator"].sample(args.batch_size, y, device)
            c += (self.net["classifier"](feat).argmax(1) == y).sum()
            t += y.size(0)
        return (c / t).item()

    def local_train(self, current_round):
        set_seed(args.seed)
        attack = args.attack_type.lower()
        n_att = int(args.n_clients * args.attack_ratio) if attack != 'none' else 0
        is_adv = self.id < n_att and current_round >= args.attack_start_round
        logger.info("Client %2d  round %3d  malicious:%s", self.id, current_round, is_adv)

        if is_adv and attack == "mpaf":
            mpaf_forge(self)
            logger.info(f"Client:[{self.id:2d}]  val_acc(after forge):{self.local_val():.6f}")
            return

        global_snapshot = [p.data.clone() for p in self.net["classifier"].parameters()]

        for epoch in range(args.local_epoch):
            self.frozen_net(["extractor", "classifier"], False)
            meter = AvgMeter()

            for x, y in self.trainloader:
                x, y = x.to(device), y.to(device)
                self.EC_optimizer.zero_grad()
                logits = self.net["classifier"](self.net["extractor"](x))
                loss = self.CE_criterion(logits, y)
                loss.backward()

                if is_adv and attack == 'sign_flipping':
                    apply_sign_flipping_gradients(self)

                self.EC_optimizer.step()
                meter.update(loss.item())

            self.frozen_net(["extractor", "classifier"], True)

        if is_adv and attack == 'ipm':
            ipm_forge(self, global_snapshot)
            logger.info(f"[IPM] Client {self.id:02d} forged. val_acc≈{self.local_val():.4f}")

        logger.info("Client[%2d] | EC_loss %.4f | EC_acc %.4f",
                        self.id, meter.get(), self.local_val())

        for epoch in range(args.flow_epoch):
            self.frozen_net(["generator"], False)
            meter = AvgMeter()

            for x, y in self.trainloader:
                x, y = x.to(device), y.to(device)
                self.G_optimizer.zero_grad()
                real_feat = self.net["extractor"](x).detach()
                loss = self.net["generator"].compute_loss(real_feat, y)
                loss.backward()
                self.G_optimizer.step()
                meter.update(loss.item())

            self.frozen_net(["generator"], True)

        logger.info("Client[%2d] | FM_loss %.4f | FM_acc %.4f",
                        self.id, meter.get(), self.compute_fm_acc())
