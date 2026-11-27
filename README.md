
[![arXiv](https://img.shields.io/badge/arXiv-2503.15842-b31b1b.svg)](https://arxiv.org/abs/2603.27986)

**This is the official implementation of the paper "[FedFG: Privacy-Preserving and Robust Federated Learning via Flow-Matching Generation](https://arxiv.org/abs/2603.27986)".**

## FedFG
Our code is based on Python version 3.9 and PyTorch version 2.6.0. You can run FedFG with the following command:

```
python main.py --algorithm="fedfg" --dataset="fmnist" --model="lenet5" --attack_type="sign_flipping" --attack_ratio=0.2 --n_clients=10
```


## Citing This Repository

Please cite our paper if you find this repo useful in your work:

```
@misc{wang2026fedfgprivacypreservingrobustfederated,
      title={FedFG: Privacy-Preserving and Robust Federated Learning via Flow-Matching Generation}, 
      author={Ruiyang Wang and Rong Pan and Zhengan Yao},
      year={2026},
      eprint={2603.27986},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2603.27986}, 
}
```


## Acknowledgement

We would like to thank the authors for releasing the public repository: [FedCG](https://github.com/yankang18/FedCG)

## Contact

Please feel free to contact via email (wangry25@mail2.sysu.edu.cn) if you have any questions.
