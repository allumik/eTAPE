import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from torch.utils.data import Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore")

def initialize_weight(m):
    """
    Applies Xavier uniform initialization to linear layers and sets biases to zero.
    """
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight.data)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)

class eTAPE(nn.Module):
    """
    eTAPE model architecture updated with TemporalVAE components.
    Includes BatchNorm, LeakyReLU, and deep regression heads.
    """
    def __init__(self, input_dim, n_cell_types, latent_dim=64, hidden_dims=None):
        super(eTAPE, self).__init__()
        self.name = 'eTAPE_Temporal'
        self.state = 'train_sc'  # 'train_sc' or 'train_bulk'
        self.input_dim = input_dim
        self.n_cell_types = n_cell_types
        self.latent_dim = latent_dim
        
        # Logging history
        self.loss_history = {
            'sc_recon': [], 'sc_kld': [], 'sc_cls': [], 'sc_regr': [],
            'bulk_recon': [], 'bulk_prop': [], 'bulk_regr': [], 'bulk_kld': []
        }

        if hidden_dims is None:
            hidden_dims = [input_dim, 256, 128, 64]

        # --- 1. Single-Cell Encoder (TemporalVAE Style) ---
        # First layer: Linear -> BN -> Tanh
        modules = []
        modules.append(nn.Sequential(
            nn.Linear(input_dim, hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.Tanh()
        ))
        
        # Subsequent layers: Linear -> BN -> LeakyReLU
        # hidden_dims example: [Input, 256, 128, 64]
        # range handles indices 1 to 2 -> mapping 256->128, 128->64
        for i in range(1, len(hidden_dims) - 1):
            modules.append(nn.Sequential(
                nn.Linear(hidden_dims[i], hidden_dims[i+1]),
                nn.BatchNorm1d(hidden_dims[i+1]),
                nn.LeakyReLU()
            ))

        self.sc_encoder = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1], self.latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], self.latent_dim)

        # --- 2. Single-Cell Decoder (TemporalVAE Style) ---
        # Reverse dimensions: [64, 128, 256, Input]
        rev_dims = list(reversed(hidden_dims))
        decoder_modules = []
        
        self.decoder_input = nn.Linear(self.latent_dim, rev_dims[0]) # Map z to 64

        # Layers: Linear -> BN -> LeakyReLU
        for i in range(len(rev_dims) - 2): # Process up to 256
            decoder_modules.append(nn.Sequential(
                nn.Linear(rev_dims[i], rev_dims[i+1]),
                nn.BatchNorm1d(rev_dims[i+1]),
                nn.LeakyReLU()
            ))
        self.sc_decoder_body = nn.Sequential(*decoder_modules)
        
        # Final Layer: Linear -> Tanh (Output is Gene Expression)
        # Note: Input data should be scaled appropriately for Tanh output (-1 to 1 or similar)
        self.final_layer = nn.Sequential(
            nn.Linear(rev_dims[-2], rev_dims[-1]),
            nn.Tanh() 
        )

        # --- 3. Auxiliary Heads ---
        
        # A. Cell Type Classifier (Preserved from eTAPE for cell type separation)
        self.sc_classifier = nn.Linear(self.latent_dim, self.n_cell_types)

        # B. Stage/Time Regressor (TemporalVAE "clf_decoder" Style)
        # Deep architecture for better temporal recovery
        reg_hidden = hidden_dims[-1] # 64
        self.reg_input = nn.Linear(self.latent_dim, reg_hidden)
        self.sc_regressor = nn.Sequential(
            nn.Linear(reg_hidden, reg_hidden),
            nn.BatchNorm1d(reg_hidden),
            nn.LeakyReLU(),
            nn.Linear(reg_hidden, 32),
            nn.BatchNorm1d(32),
            nn.Tanh(),
            nn.Linear(32, 2) # Output: Sin, Cos
        )

        # --- 4. Bulk Deconvolution Components ---
        # Maps Bulk Expression -> Proportions & Per-Cell-Type Latents
        self.bulk_encoder_shared = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Proportions Head
        self.bulk_prop_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_cell_types) # Logits
        )

        # Per-Cell-Type Latent Head: (Batch, N_CellTypes * LatentDim)
        self.bulk_latent_head = nn.Linear(256, self.n_cell_types * self.latent_dim)

        self.apply(initialize_weight)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def decode_sc(self, z):
        h = self.decoder_input(z)
        h = self.sc_decoder_body(h)
        return self.final_layer(h)

    def forward_sc(self, x):
        """Forward pass for Single-Cell VAE."""
        h = self.sc_encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        z = self.reparameterize(mu, log_var)
        
        x_recon = self.decode_sc(z)
        
        # Auxiliary Tasks
        cls_logits = self.sc_classifier(z)
        
        reg_h = self.reg_input(z)
        regr_pred = self.sc_regressor(reg_h)
        
        return x_recon, cls_logits, regr_pred, mu, log_var

    def forward_bulk(self, x):
        """Forward pass for Bulk Deconvolution."""
        h = self.bulk_encoder_shared(x)
        
        # 1. Proportions
        prop_logits = self.bulk_prop_head(h)
        prop_softmax = F.softmax(prop_logits, dim=1)
        
        # 2. Per-cell-type latent codes
        z_per_type_flat = self.bulk_latent_head(h)
        z_per_type = z_per_type_flat.view(-1, self.n_cell_types, self.latent_dim)
        
        # 3. Reconstruct Bulk via SC Decoder
        # Reshape to treat each cell type in the batch as a single cell
        z_flat = z_per_type.view(-1, self.latent_dim)
        x_recon_per_type_flat = self.decode_sc(z_flat)
        x_recon_per_type = x_recon_per_type_flat.view(-1, self.n_cell_types, self.input_dim)
        
        # Weighted sum of profiles
        x_recon_bulk = torch.sum(x_recon_per_type * prop_softmax.unsqueeze(2), dim=1)
        
        # 4. Predict Stage per Cell Type
        reg_h_flat = self.reg_input(z_flat)
        regr_pred_per_type_flat = self.sc_regressor(reg_h_flat)
        regr_pred_per_type = regr_pred_per_type_flat.view(-1, self.n_cell_types, 2)

        return x_recon_bulk, prop_logits, prop_softmax, regr_pred_per_type, z_per_type

    def forward(self, x, mode='sc'):
        if mode == 'sc':
            return self.forward_sc(x)
        elif mode == 'bulk':
            return self.forward_bulk(x)
        else:
            raise ValueError("Invalid mode. Choose 'sc' or 'bulk'.")

class CustomDataset(Dataset):
    def __init__(self, X, Y=None, C=None, mode='sc'):
        self.X = X
        self.Y = Y # Cell Type Labels (SC) or Proportions (Bulk)
        self.C = C # Stage Targets (SC) or Stage Targets per Cell Type (Bulk)
        self.mode = mode

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        x = torch.from_numpy(self.X[index]).float().to(device)
        
        if self.Y is not None:
            y = torch.from_numpy(self.Y[index]).float().to(device)
        else:
            y = torch.zeros(1).to(device)

        if self.C is not None:
            c = torch.from_numpy(self.C[index]).float().to(device)
        else:
            c = torch.zeros(1).to(device)

        return x, y, c