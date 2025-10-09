import os
import torch
import torch.nn as nn


device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

class VariationalEncoder(nn.Module):
    def __init__(self, latent_dims):  
        super(VariationalEncoder, self).__init__()

        self.model_file = os.path.join('autoencoder/model', 'var_encoder_model.pth')
        self.device = device

        self.encoder_layer1 = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2),  # 79, 39
            nn.LeakyReLU())

        self.encoder_layer2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 40, 20
            nn.BatchNorm2d(64),
            nn.LeakyReLU())

        self.encoder_layer3 = nn.Sequential(
            nn.Conv2d(64, 128, 4, stride=2),  # 19, 9
            nn.LeakyReLU())

        self.encoder_layer4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2),  # 9, 4
            nn.BatchNorm2d(256),
            nn.LeakyReLU())

        self.linear = nn.Sequential(
            nn.Linear(9*4*256, 1024),
            nn.LeakyReLU())

        self.mu = nn.Linear(1024, latent_dims)
        self.logvar = nn.Linear(1024, latent_dims)
        self.kl = 0

    def forward(self, x):
        x = x.to(self.device)
        x = self.encoder_layer1(x)
        x = self.encoder_layer2(x)
        x = self.encoder_layer3(x)
        x = self.encoder_layer4(x)
        x = torch.flatten(x, start_dim=1)
        x = self.linear(x)
        
        mu =  self.mu(x)
        logvar = self.logvar(x)
        sigma = torch.exp(0.5*logvar)
        eps = torch.randn_like(mu)
        z = mu + sigma*eps
        self.kl = 0.5*torch.sum(mu**2 + sigma**2 - 1.0 - 2.0*torch.log(sigma), dim=1)
        return z

    def save(self):
        model_dir = os.path.dirname(self.model_file) or '.'
        os.makedirs(model_dir, exist_ok=True)

        cpu_state = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save(cpu_state, self.model_file)

    def load(self):
        state = torch.load(self.model_file, map_location=self.device)
        self.load_state_dict(state)
        self.to(self.device)