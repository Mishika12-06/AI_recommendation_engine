import torch
import torch.nn as nn
import numpy as np
import pickle

# 1. Beha2Vec Architecture (Same as Colab)
class Beha2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(Beha2Vec, self).__init__()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, 64, batch_first=True)
        self.fc = nn.Linear(64, 32)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        out = self.fc(hidden[-1])
        return out

# 2. FlowBoost logic for next action
def predict_next_action(last_event_name, mapping, transition_matrix):
    id_to_event = {i: name for i, name in enumerate(mapping)}
    if last_event_name not in mapping:
        return "Unknown Event"
    
    # Get index from mapping
    event_id = list(mapping).index(last_event_name)
    probabilities = transition_matrix[event_id]
    next_event_id = np.argmax(probabilities)
    
    return id_to_event.get(next_event_id, "End of Session")

# 3. RL Thompson Sampling Strategy
strategies = [
    "Push a '10% Discount Code'", 
    "Show 'Similar Products'", 
    "Show 'Best Sellers'", 
    "Show 'New Arrivals'"
]

def get_rl_recommendation(alpha, beta):
    sampled_values = [np.random.beta(alpha[i], beta[i]) for i in range(len(strategies))]
    best_strategy_idx = np.argmax(sampled_values)
    return strategies[best_strategy_idx], best_strategy_idx