import torch # PyTorch è la libreria principale per il deep learning in Python
from torch import nn # nn è il modulo di PyTorch che contiene le classi per costruire reti neurali
from collections import deque # deque è una struttura dati che permette di aggiungere e rimuovere elementi da entrambe le estremità in modo efficiente
import random # random è il modulo di Python per generare numeri casuali e selezionare elementi casuali da una sequenza

# Rete Q del DQN: due strati intermedi da 64 neuroni con ReLU
# e uno strato finale che produce un valore Q per ogni azione.
class QNetwork(nn.Module):

    def __init__(self, observations, actions):
        super(QNetwork, self).__init__()

        self.fc1 = nn.Linear(observations,64)
        self.fc2 = nn.Linear(64,64)
        self.fc3 = nn.Linear(64,actions)
        self.relu= nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

# Funzione per selezionare un'azione secondo la politica epsilon-greedy:
# 1. con probabilità epsilon sceglie un'azione casuale
# 2. con probabilità 1-epsilon sceglie l'azione con il valore Q massimo.
def select_action(network,observation,epsilon,n_actions,device):

    if torch.rand(1).item() < epsilon:
        return torch.randint(0,n_actions,(1,)).item()

    else:
        with torch.no_grad():
            return network(torch.as_tensor(observation,dtype=torch.float32).to(device)).argmax().item()


# ReplayBuffer conserva le esperienze passate dell'agente per riutilizzarle.
# Durante l'addestramento estrae batch casuali, riducendo la correlazione
# tra esperienze consecutive e favorendo la stabilità dell'apprendimento.
class ReplayBuffer:

    # Funzione per inizializzare il replay buffer con una dimensione massima specificata.
    def __init__(self,buffer_size):
        self.memory = deque(maxlen = buffer_size)

    # Funzione per aggiungere un'esperienza al replay buffer.
    def add(self, observation, action, reward, next_observation, terminated):
        self.memory.append((observation.copy(), action, reward, next_observation.copy(), terminated))

    # Funzione per campionare un batch di esperienze dal replay buffer.
    # Restituisce un batch di tuple (osservazione, azione, ricompensa, prossima osservazione, terminato).
    def sample(self,batch_size):
        return random.sample(list(self.memory), batch_size)

    # Funzione per ottenere la lunghezza del replay buffer.
    def __len__(self):
        return len(self.memory)


def update_network(network, target_network, buffer, optimizer, batch_size, gamma, device):

    if len(buffer) < batch_size:
        return

    # Campiona un batch di esperienze dal replay buffer
    batch = buffer.sample(batch_size)

    # Estrae le componenti del batch
    observation, actions, rewards, next_observations, terminateds = zip(*batch)

    # Converte le componenti del batch in tensori PyTorch e li sposta sul dispositivo specificato (CPU o GPU).
    observation = torch.as_tensor(observation, dtype=torch.float32).to(device)
    actions = torch.as_tensor(actions, dtype=torch.int64).unsqueeze(-1).to(device)
    rewards = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(-1).to(device)
    next_observations = torch.as_tensor(next_observations, dtype=torch.float32).to(device)
    terminateds = torch.as_tensor(terminateds, dtype=torch.float32).unsqueeze(-1).to(device)

    # Calcola i valori Q correnti per le azioni selezionate
    q_values = network(observation).gather(1,actions)

    # Calcola i valori Q target per le prossime osservazioni usando la rete target
    with torch.no_grad():
        next_q_values = target_network(next_observations).max(1)[0].unsqueeze(-1)
        target_q_values = rewards + (gamma * next_q_values * (1-terminateds))

    loss = nn.functional.mse_loss(q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()