import copy
import math
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import args, logger, device
from models import Extractor, Classifier
from utils import AvgMeter, set_seed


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
    current_state = client.net.state_dict()
    base_state = _MPAF.base_state

    for k in current_state.keys():
        cur = current_state[k]
        base = base_state[k].to(device)

        if not torch.is_floating_point(cur):
            forged_state[k] = cur.clone()
            continue

        forged_state[k] = cur + lam * (base - cur)

    client.net.load_state_dict(forged_state)
    logger.info(f"[MPAF] Client {client.id:02d} forged (λ={lam:g})")


class Client:

    def __init__(self, client_id, trainset, valset, testset):
        set_seed(args.seed)
        self.id = client_id

        self.trainloader = DataLoader(
            trainset, batch_size=args.batch_size, shuffle=True,
            num_workers=0, pin_memory=True
        )
        self.valloader = DataLoader(
            valset, batch_size=args.batch_size * 10, shuffle=False,
            num_workers=0, pin_memory=False
        )
        self.testloader = DataLoader(
            testset, batch_size=args.batch_size * 10, shuffle=False,
            num_workers=0, pin_memory=False
        )

        self.train_size = len(trainset)
        self.val_size = len(valset)
        self.test_size = len(testset)

        logger.info("client:%2d, train_size:%4d, val_size:%4d, test_size:%4d",
                    self.id, self.train_size, self.val_size, self.test_size)

        self.init_net()

    def get_params(self, models):
        return [{"params": self.net[m].parameters()} for m in models]

    def frozen_net(self, models, frozen: bool):
        for m in models:
            for p in self.net[m].parameters():
                p.requires_grad = not frozen
            self.net[m].eval() if frozen else self.net[m].train()

    def init_net(self):
        self.net = nn.ModuleDict({
            "extractor": Extractor(),
            "classifier": Classifier()
        }).to(device)

        self.frozen_net(["extractor", "classifier"], True)
        self.EC_optimizer = optim.Adam(
            self.get_params(["extractor", "classifier"]),
            lr=args.lr, weight_decay=args.weight_decay
        )
        self.CE_criterion = nn.CrossEntropyLoss().to(device)

    @torch.no_grad()
    def local_val(self):
        correct = total = 0
        self.net.eval()
        for x, y in self.valloader:
            x, y = x.to(device), y.to(device)
            logits = self.net["classifier"](self.net["extractor"](x))
            correct += (logits.argmax(1) == y).sum()
            total += y.size(0)
        return (correct / total).item()

    @torch.no_grad()
    def local_test(self):
        correct = total = 0
        self.net.eval()
        for x, y in self.testloader:
            x, y = x.to(device), y.to(device)
            logits = self.net["classifier"](self.net["extractor"](x))
            correct += (logits.argmax(1) == y).sum()
            total += y.size(0)
        return (correct / total).item()

    def local_train(self, current_round):
        logger.info(f"Training Client {self.id:02d} (round {current_round})")
        atk = args.attack_type
        num_attackers = int(args.n_clients * args.attack_ratio) if atk != "none" else 0
        is_adv = self.id < num_attackers and current_round >= args.attack_start_round

        if is_adv and atk == "mpaf":
            mpaf_forge(self)
            logger.info(f"Client:[{self.id:2d}]  val_acc(after forge):{self.local_val():.6f}")
            return

        global_snapshot = [p.data.clone() for p in self.net["classifier"].parameters()]

        self.frozen_net(["extractor", "classifier"], False)
        loss_meter = AvgMeter()

        for _epoch in range(args.local_epoch):
            for x, y in self.trainloader:
                x, y = x.to(device), y.to(device)
                self.EC_optimizer.zero_grad()

                feat = self.net["extractor"](x)
                logits = self.net["classifier"](feat)
                loss = self.CE_criterion(logits, y)
                loss.backward()

                if is_adv and atk == "sign_flipping":
                    apply_sign_flipping_gradients(self)

                self.EC_optimizer.step()
                loss_meter.update(loss.item())

        self.frozen_net(["extractor", "classifier"], True)

        if is_adv and atk == "ipm":
            ipm_forge(self, global_snapshot)
            logger.info(f"[IPM] Client {self.id:02d} forged.")

        logger.info(f"Client:[{self.id:2d}]  EC_loss:{loss_meter.get():.6f}  EC_val_acc:{self.local_val():.6f}")
