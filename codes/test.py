'''
Authors:
Andrea Rescigno
Mattia Lamberti
Pietro Zappullo 
Matteo Piscopo
'''

import numpy as np
import torch
import logging
from client import Client, STATE_DIMENSION
from ddpg import DDPG
from utils.noise import OrnsteinUhlenbeckActionNoise
from action_space import ActionSpace
from reward_calculator import Reward  # Import the Rewardclass
import argparse
from server import *
from PlayerInterface import PlayerInterface
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)
# Configura il logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#iperparametri
gamma = 0.99
tau = 0.001
hidden_size = (400, 300)

STATE_DIMENSION = 14 #numero di stati che passiamo alla rete
ACTION_SPACE = 2 #numero di azioni che passiamo alla rete

# Inizializzazione dell'agente DDPG
agent = DDPG(gamma, tau, hidden_size, STATE_DIMENSION, ACTION_SPACE)

'''
La seguente funzione, inizializza le classi Player, Reward e l'Action_space relativa al player.
Inizialmente vengono prese le posizioni dei joint neutrali. Nel momento in cui la partita è in corso
e il punteggio cambia (uno dei due fa punto), viene stampato il reward del relativo episodio e il risultato dello stesso.
Viene poi creata l'area di un quadrato davanti la racchetta e quando la palline entrerà in quest'area, la rete neurale inizierà 
a giocare. 
Successivamente, avendo la rete al suo interno la tanh, le azioni devono essere normalizzate nell'intervallo dei joint.
Quando la pallina sarà fuori dall'area, allora la classe player giocherà e sceglierà la posizione e i giunti del robot.
'''
def run(cli):
    max_timesteps = int(1e7)

    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    Player = PlayerInterface()
    rew = Reward()
    action_space = ActionSpace()  

    timestep = 0
    episode = 0
    reward_ep = 0

    old_state =cli.get_state()
    j = get_neutral_joint_position()
    while timestep < max_timesteps:
        state = cli.get_state()
        bx, by, bz=state[17:20]
        px, py, pz=state[11:14]
        if old_state[28] == 1: 
            reward, hit, results = rew.calculate_reward(state)
            reward_ep += reward
            if results[0]:
                logger.info(f"Episodio N:{episode}: Somma Reward: {reward_ep}")
                logger.info(f"Risultato: {state[35]} {state[34]} ")

                reward_ep = 0
                episode += 1
                timestep = state[36]
            elif np.abs(np.sqrt(bx**2 + by**2+ bz**2) - (np.sqrt((px**2 + py**2 + pz**2))) < 0.1 and np.abs(bx-px) < 0.25 and np.abs(by-py) < 0.25 and np.abs(bz-pz) < 0.25):
                j = Player.update(state)
                actions = agent.calc_action(torch.Tensor(state[9:23]))
                j2 = np.zeros(11)
                j2[9] += actions[0]
                j2[10] += actions[1]
                j2=action_space.normalized_action(j2)
                j[9] += j2[9]
                j[10] += j2[10]
                cli.send_joints(j)
            else:
                j = Player.update(state)
                cli.send_joints(j)
        old_state = state

'''
Nel main configuriamo i parametri che è possibile passare da terminale:
1. --load_model caricherà il modello
2. --load_buffer caricherà il buffer
'''
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_model', action='store_true', help=' carica modello')
    parser.add_argument('--load_buffer', action='store_true', help=' carica buffer')
    args=parser.parse_args()
    
    load_model = args.load_model   
    load_buffer = args.load_buffer 

    checkpoint_path = None

    if load_model:
        agent.load_checkpoint(checkpoint_path, load_buffer)

    name = 'DDPG Client'
    host = 'localhost'
    cli = Client(name, host)
    run(cli)


if __name__ == '__main__':
    main()