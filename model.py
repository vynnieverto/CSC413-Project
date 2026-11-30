import torch
import torch.nn as nn


class TTC_Delay_LSTM(nn.Module):
    def __init__(self, num_stations: int = 75, num_codes: int = 5, hidden_size: int = 64, 
                 station_embedding_dim: int = 16, code_embedding_dim: int = 8, 
                 num_classes: int = 5, num_other_features: int = 4):
        super().__init__()
        self.station_embedding = nn.Embedding(num_stations, station_embedding_dim)
        self.code_embedding = nn.Embedding(num_codes, code_embedding_dim)

        input_size = station_embedding_dim + code_embedding_dim + num_other_features
        self.lstm = nn.LSTM(input_size, hidden_size, 1, batch_first=True)

        self.category_head = nn.Linear(hidden_size, num_classes)
        self.time_head = nn.Linear(hidden_size, 1)



    def forward(self, station_ids, code_ids, other_features):
        stations = self.station_embedding(station_ids)
        codes = self.code_embedding(code_ids)
        # squash inputs together
        x = torch.cat([stations, codes, other_features], dim=-1)
        _, (h_n, _) = self.lstm(x)
        final_hidden = h_n[-1]
        category_logits = self.category_head(final_hidden)
        predicted_log_time = self.time_head(final_hidden).squeeze(-1)
        return category_logits, predicted_log_time



