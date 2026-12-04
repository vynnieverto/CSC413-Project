import torch
import torch.nn as nn


class TTC_Delay_LSTM(nn.Module):
    def __init__(
            self, 
            num_stations: int           = 75, 
            num_codes: int              = 5, 
            hidden_size: int            = 64, 
            station_embedding_dim: int  = 16, 
            code_embedding_dim: int     = 8, 
            num_classes: int            = 5, 
            num_other_features: int     = 4,
            dropout: float              = 0.2
            ):

        # Initialize model and map stations and codes to respective embeddings
        super().__init__()
        self.station_embedding = nn.Embedding(num_stations, station_embedding_dim)
        self.code_embedding = nn.Embedding(num_codes, code_embedding_dim)
        self.emb_drop = nn.Dropout(dropout)

        # Transform and normalize input features
        input_size = station_embedding_dim + code_embedding_dim + num_other_features
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, input_size),
            nn.LayerNorm(input_size),
            nn.ReLU(),
        )

        # (Multi-layer) LSTM
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers=2, 
            batch_first=True,
            dropout=dropout
        )

        # Aggregate representations between the last hidden state, mean pool, and max pool
        repr_size = hidden_size * 3
        self.category_head = nn.Sequential(
            nn.LayerNorm(repr_size),
            nn.Dropout(dropout),
            nn.Linear(repr_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )
        self.time_head = nn.Sequential(
            nn.LayerNorm(repr_size + num_classes),
            nn.Dropout(dropout),
            nn.Linear(repr_size + num_classes, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )


    def forward(self, station_ids, code_ids, other_features):
        stations = self.station_embedding(station_ids)
        codes = self.code_embedding(code_ids)

        x = self.emb_drop(torch.cat([stations, codes, other_features], dim=-1))
        x = self.input_proj(x)

        # Run through LSTM layer
        out, (h_n, _) = self.lstm(x)

        # Get last hidden state, mean pool, and max pool
        last_h  = h_n[-1]
        mean_h  = out.mean(dim=1)
        max_h   = out.max(dim=1).values
        feat = torch.cat([last_h, mean_h, max_h], dim=-1)

        # Compute logits for code category
        category_logits = self.category_head(feat)

        # Predict gap time in log-minutes
        temp = torch.cat([feat, torch.softmax(category_logits, dim=-1)], dim=-1)
        predicted_log_time = self.time_head(temp).squeeze(-1)

        return category_logits, predicted_log_time