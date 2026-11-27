import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
from torchcfm import ConditionalFlowMatcher
from torchcfm.conditional_flow_matching import pad_t_like_x
import math

from config import args

if args.model == "lenet5":

    class Generator(nn.Module):
        def __init__(
            self,
            num_classes: int = args.num_classes,
            noise_dim:   int = args.noise_dim,
            ode_method:  str = "dopri5",
            atol: float = 1e-5,
            rtol: float = 1e-3,
        ):
            super().__init__()
            self.noise_dim = noise_dim


            self.noise_to_feature = nn.Sequential(
                nn.Linear(noise_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 16 * 5 * 5),
                nn.Tanh(),
            )

            self.embedding = nn.Embedding(num_classes, num_classes)

            def conv_block(cin, cout):
                return nn.Sequential(
                    nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.LeakyReLU(0.2, inplace=True),
                )

            in_channels = 16 + num_classes + 1      
            self.velocity_net = nn.Sequential(
                conv_block(in_channels, 512),
                conv_block(512, 256),
                conv_block(256, 128),
                nn.Conv2d(128, 16, 3, 1, 1, bias=False),
                nn.Sigmoid(),
            )


            self.flow_matcher = ConditionalFlowMatcher(sigma=0.0)


            self.ode_method, self.atol, self.rtol = ode_method, atol, rtol

        def _time_embed(self, t, x):
            return pad_t_like_x(t, x).expand(-1, -1, x.size(2), x.size(3))

        def _to_feature(self, z):
            if z.dim() == 2: 
                z = self.noise_to_feature(z).view(-1, 16, 5, 5)
            else:
                z = z
            return z

        def forward(self, z, y, t=None):
            x = self._to_feature(z)
            y = self.embedding(y).view(y.size(0), -1, 1, 1).expand(-1, -1, 5, 5)

            if t is None:                               
                return self._ode_solve(x, y)
            else:                                          
                t_emb = self._time_embed(t, x)
                return self.velocity_net(torch.cat([x, y, t_emb], dim=1))

        # ------------------------------- ODE --------------------------------- #
        def _ode_solve(self, x0, y_embed):
            def ode_func(t, x):
                t_emb = self._time_embed(t.repeat(x.size(0)), x)
                return self.velocity_net(torch.cat([x, y_embed, t_emb], dim=1))

            t_span = torch.tensor([0.0, 1.0], device=x0.device)
            x1 = odeint(
                ode_func,
                x0,
                t_span,
                method=self.ode_method,
                atol=self.atol,
                rtol=self.rtol,
            )[-1]
            return x1

        def compute_loss(self, target, labels):
            t = torch.rand(target.size(0), device=target.device)  
            x0 = torch.randn_like(target)

            _, x_t, u_t = self.flow_matcher.sample_location_and_conditional_flow(
                x0=x0, x1=target, t=t
            )

            v_t = self.forward(x_t, labels, t)
            return F.mse_loss(v_t, u_t)

        @torch.no_grad()
        def sample(self, num_samples, labels, device=None):
            # z = torch.randn(num_samples, 16, 5, 5, device=device)
            z = torch.randn(num_samples, self.noise_dim, device=device)
            self.eval()
            return self.forward(z, labels)                  # t=None


elif args.model == "resnet20":
    
    class SinusoidalPositionalEmbeddings(nn.Module):

        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, time):
            device = time.device
            half_dim = self.dim // 2
            embeddings = math.log(10000) / (half_dim - 1)
            embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
            embeddings = time[:, None] * embeddings[None, :]
            embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
            return embeddings

    class ResBlock(nn.Module):
        def __init__(self, in_channels, out_channels, dropout=0.1):
            super().__init__()
            self.norm1 = nn.BatchNorm2d(in_channels)
            self.act1 = nn.LeakyReLU(0.2, inplace=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
            self.norm2 = nn.BatchNorm2d(out_channels)
            self.act2 = nn.LeakyReLU(0.2, inplace=True)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
            
            if in_channels != out_channels:
                self.shortcut = nn.Conv2d(in_channels, out_channels, 1, 1, 0)
            else:
                self.shortcut = nn.Identity()

        def forward(self, x):
            h = self.conv1(self.act1(self.norm1(x)))
            h = self.conv2(self.act2(self.norm2(h)))
            return h + self.shortcut(x)

    class Generator(nn.Module):
        def __init__(
            self,
            num_classes: int = 10,
            noise_dim:   int = 100,
            ode_method:  str = "dopri5",
            atol: float = 1e-5,
            rtol: float = 1e-3,
        ):
            super().__init__()
            self.noise_dim = noise_dim
            self.feature_dim = 64  
            self.spatial_size = 8  


            self.noise_to_feature = nn.Sequential(
                nn.Linear(noise_dim, self.feature_dim * self.spatial_size * self.spatial_size),
                nn.LeakyReLU(0.2),
            )

            time_dim = 64
            self.time_mlp = nn.Sequential(
                SinusoidalPositionalEmbeddings(time_dim),
                nn.Linear(time_dim, time_dim),
                nn.LeakyReLU(0.2)
            )
            
            self.label_emb = nn.Embedding(num_classes, time_dim)

            in_channels = self.feature_dim + time_dim + time_dim 
            
            self.head = nn.Conv2d(in_channels, 128, 3, 1, 1)

            self.body = nn.Sequential(
                ResBlock(128, 256),
                ResBlock(256, 256),
                ResBlock(256, 256),
                ResBlock(256, 128),
            )

            self.tail = nn.Sequential(
                nn.BatchNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(128, self.feature_dim, 3, 1, 1)
            )

            self.flow_matcher = ConditionalFlowMatcher(sigma=0.0)
            self.ode_method, self.atol, self.rtol = ode_method, atol, rtol

        def _to_feature(self, z):
            if z.dim() == 2:  
                z = self.noise_to_feature(z)
                z = z.view(-1, self.feature_dim, self.spatial_size, self.spatial_size)
            return z

        def _get_cond_embedding(self, t, y, batch_size, h, w):
            # Time: [B] -> [B, time_dim]
            if t.dim() == 0: t = t.repeat(batch_size)
            t_emb = self.time_mlp(t) 
            
            # Label: [B] -> [B, time_dim]
            y_emb = self.label_emb(y)
            
            # Broadcast to [B, time_dim, H, W]
            t_emb = t_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            y_emb = y_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            
            return t_emb, y_emb


        def forward(self, z, y, t=None):
            x = self._to_feature(z) # [B, 64, 8, 8]
            
            if t is None: 
                return self._ode_solve(x, y)
            else:    
                t_emb, y_emb = self._get_cond_embedding(t, y, x.size(0), x.size(2), x.size(3))
                
                net_in = torch.cat([x, t_emb, y_emb], dim=1)
                
                out = self.head(net_in)
                out = self.body(out)
                out = self.tail(out)
                return out

        def _ode_solve(self, x0, y_labels):

            def ode_func(t, x):
                t_emb, y_emb = self._get_cond_embedding(t, y_labels, x.size(0), x.size(2), x.size(3))
                net_in = torch.cat([x, t_emb, y_emb], dim=1)
                
                out = self.head(net_in)
                out = self.body(out)
                out = self.tail(out)
                return out

            t_span = torch.tensor([0.0, 1.0], device=x0.device)
            x1 = odeint(
                ode_func, x0, t_span,
                method=self.ode_method,
                atol=self.atol, rtol=self.rtol
            )[-1]
            return x1

        def compute_loss(self, target, labels):
            # target: [B, 64, 8, 8] (Real Features)
            t  = torch.rand(target.size(0), device=target.device)
            x0 = torch.randn_like(target) # Gaussian Noise

            _, x_t, u_t = self.flow_matcher.sample_location_and_conditional_flow(
                x0=x0, x1=target, t=t
            )

            v_t = self.forward(x_t, labels, t)
            
            # MSE Loss
            return F.mse_loss(v_t, u_t)

        @torch.no_grad()
        def sample(self, num_samples, labels, device=None):
            z = torch.randn(num_samples, self.noise_dim, device=device)
            self.eval()
            return self.forward(z, labels)
