'''
* @author: EmpyreanMoon
*
* @create: 2025-01-02 15:40
*
* @description: The overview of k2VAE
'''

import torch.nn as nn
import torch
import math
from torch.distributions import Normal

from probts.model.nn.prob.k2VAE.koopman import KPLayer, KPLayerApprox, MLP,KoopmanNN
from probts.model.nn.prob.k2VAE.kalman import KalmanFilter,KalmanNN
from probts.model.nn.prob.k2VAE.auxiliarynet import Transformer as AuxiliaryNet
from probts.model.nn.prob.k2VAE.RevIN import RevIN
from einops import rearrange
import torch.nn.functional as F
class estimatenoise(nn.Module):

    def __init__(self,  latent_size,lags=1, num_layers=3, hidden_dim=64, compress_dim=10):
        super().__init__()
        self.lags = lags
        self.latent_size = latent_size
        self.gs = nn.ModuleList([MLP2(input_dim=compress_dim + 1, hidden_dim=hidden_dim,
                                      output_dim=1, num_layers=num_layers) for _ in
                                 range(latent_size)]) if latent_size > 100 else nn.ModuleList(
            [MLP2(input_dim=lags * latent_size + 1, hidden_dim=hidden_dim,
                  output_dim=1, num_layers=num_layers) for _ in range(latent_size)])
        print('input_dim',lags * latent_size + 1)

        self.compress = nn.Linear(lags * latent_size, compress_dim)
        self.compress_dim = compress_dim
        # self.fc = MLP(input_dim=embedding_dim,hidden_dim=hidden_dim, output_dim=hidden_dim, num_layers=2)

    def forward(self, x, mask=None):
        batch_size, lags_and_length, x_dim = x.shape
        length = lags_and_length - self.lags
        # batch_x: (batch_size, lags+length, x_dim) -> (batch_size, length, lags+1, x_dim)
        batch_x = x.unfold(dimension=1, size=self.lags +
                                             1, step=1).transpose(2, 3)
        batch_x = batch_x.reshape(-1, self.lags + 1, x_dim)
        batch_x_lags = batch_x[:, :-1]  # (batch_size x length, lags, x_dim)
        batch_x_t = batch_x[:, -1]  # (batch_size*length, x_dim)
        # (batch_size*length, lags*x_dim)

        batch_x_lags = batch_x_lags.reshape(-1, self.lags * x_dim)
        if x.shape[-1] > 100:
            batch_x_lags = self.compress(batch_x_lags)
        residuals = []
        for i in range(self.latent_size):
            # (batch_size x length, hidden_dim + lags*x_dim + 1)

            if mask is not None:
                batch_inputs = torch.cat(
                    (batch_x_lags * mask[i], batch_x_t[:, i:i + 1]), dim=-1)
            else:
                batch_inputs = torch.cat(
                    (batch_x_lags, batch_x_t[:, i:i + 1]), dim=-1)

            residual = self.gs[i](batch_inputs)  # (batch_size x length, 1)


            residuals.append(residual)
        residuals = torch.cat(residuals, dim=-1)
        residuals = residuals.reshape(batch_size, length, x_dim)

        return residuals

class k2VAE(nn.Module):
    def __init__(self, config):
        super(k2VAE, self).__init__()
        self.config = config
        self.input_len = config.seq_len
        self.pred_len = config.pred_len
        self.patch_len = config.patch_len
        self.multistep = config.multistep
        self.dynamic_dim = config.dynamic_dim
        self.hidden_layers = config.hidden_layers
        self.hidden_dim = config.hidden_dim
        self.enc_in = config.n_vars
        use_new_koopman = False
        self.freq = math.ceil(self.input_len / self.patch_len)  # patch number of input
        self.step = math.ceil(self.pred_len / self.patch_len)  # patch number of output
        self.padding_len = self.patch_len * self.freq - self.input_len

        if use_new_koopman:
            self.koopman = KoopmanNN(config.dynamic_dim)

        else:# Approximate mulitstep K by KPLayerApprox when pred_len is large
            self.koopman = KPLayerApprox(config.dynamic_dim, config.init_koopman) if self.multistep else KPLayer(
                config.dynamic_dim, config.init_koopman
            )

        if use_new_koopman:
            self.kalman = KalmanNN(state_dim=self.dynamic_dim)

        else:
            self.kalman = KalmanFilter(state_dim=self.dynamic_dim, init=config.init_kalman)

        print(f"[Init] Koopman module: {self.koopman.__class__.__name__}")
        print(f"[Init] Kalman module: {self.kalman.__class__.__name__}")

        self.auxiliary = AuxiliaryNet(self.config)

        self.encoder = MLP(f_in=self.patch_len * self.enc_in, f_out=self.dynamic_dim, activation='relu',
                           hidden_dim=self.hidden_dim, hidden_layers=self.hidden_layers)
        self.decoder_mu = MLP(f_in=self.dynamic_dim, f_out=self.patch_len * self.enc_in, activation='relu',
                              hidden_dim=self.hidden_dim, hidden_layers=self.hidden_layers)
        self.decoder_sigma = MLP(f_in=self.dynamic_dim, f_out=self.patch_len * self.enc_in, activation='relu',
                                 hidden_dim=self.hidden_dim, hidden_layers=self.hidden_layers)
        self.revin = RevIN(self.enc_in)

    def encode(self, x):
        B, L, C = x.shape
        # print('x shape:',x.shape)# for stsf traffic 64,24,963
        x = self.revin(x, 'norm')

        res = torch.cat((x[:, L - self.padding_len:, :], x), dim=1)
        # print('z_pad_1 shape: ',res.shape)
        res = res.chunk(self.freq, dim=1)  # F x B P C, P means seg_len

        res = torch.stack(res, dim=1).reshape(B, self.freq, -1)  # B F PC
        # print('z_pad shape:',res.shape)# for stsf traffic 64,3,7704
        res = self.encoder(res)  # B F H
        # print('z shape:',res.shape)# for stsf traffic 64,3,128

        x_rec, Y = self.koopman(res, self.step)  # B F H, B S H


        x_residual = res - x_rec

        # print('y shape : ',Y.shape)# for stsf traffic 64,3,128
        residual = self.auxiliary(x_residual)

        pred, dist = self.kalman(res[:, -1, :], residual, Y)
        pred = pred + residual

        # print('pred shape :',pred.shape)# for stsf traffic 64,3,128
        return x_rec, pred, dist

    def decode(self, x_rec, x_pred):
        B, L, C = x_rec.shape
        x_rec = self.decoder_mu(x_rec)  # B F PC
        x_rec = x_rec.reshape(B, self.freq, self.patch_len, self.enc_in)
        x_rec = x_rec.reshape(B, -1, self.enc_in)[:, :self.input_len, :]  # B L C

        x_pred_mu = self.decoder_mu(x_pred)  # B S PC
        x_pred_mu = x_pred_mu.reshape(B, self.step, self.patch_len, self.enc_in)
        x_pred_mu = x_pred_mu.reshape(B, -1, self.enc_in)[:, :self.pred_len, :]  # B S C

        x_pred_sigma = self.decoder_sigma(x_pred)  # B S PC
        x_pred_sigma = x_pred_sigma.reshape(B, self.step, self.patch_len, self.enc_in)
        x_pred_sigma = x_pred_sigma.reshape(B, -1, self.enc_in)[:, :self.pred_len, :]  # B S C

        x_rec = self.revin(x_rec, 'denorm')
        x_pred_mu = self.revin(x_pred_mu, 'denorm')
        x_pred_sigma = self.revin(x_pred_sigma, 'denorm')

        dist = Normal(loc=x_pred_mu, scale=F.softplus(x_pred_sigma) + 1e-6)
        return x_rec, dist

    def forward(self, x):
        x_rec, pred, prior_dist = self.encode(x)
        pred = pred + prior_dist.rsample()
        x_rec, post_dist = self.decode(x_rec, pred)

        return x_rec, prior_dist, post_dist

    @torch.no_grad()
    def sample(self, x, num_samples):
        x_rec, pred, _ = self.encode(x)
        dist_list = []
        sample_list = []
        for i in range(self.config.sample_schedule):
            t = pred + torch.randn_like(pred).to(x.device)
            _, post_dist = self.decode(x_rec, t)
            dist_list.append(post_dist)

        cnt = 0
        k = num_samples // self.config.sample_schedule
        for id, dist in enumerate(dist_list):
            sample_num = k if id < self.config.sample_schedule - 1 else num_samples - cnt
            samples = dist.rsample(sample_shape=(sample_num,))
            sample_list.append(samples)
            cnt += sample_num

        if num_samples == self.config.sample_schedule:
            sample_list = [dist.loc.unsqueeze(0) for dist in dist_list]

        return torch.concat(sample_list, dim=0)
