'''
Authors:
Andrea Rescigno
Mattia Lamberti
Pietro Zappullo 
Matteo Piscopo
'''

import math
import numpy as np
import torch
import random
import time
import sys
import logging
from client import Client, JOINTS, STATE_DIMENSION
from ddpg import DDPG
from utils.noise import OrnsteinUhlenbeckActionNoise
from utils.replay_memory import ReplayMemory, Transition
from action_space import ActionSpace
from reward_calculator import RewardCalculator  
from PlayerInterface import PlayerInterface
import argparse
from server import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

'''
La seguente funzione, inizializza le classi Player, Reward e l'Action_space relativa al player.

'''
def run(cli):
    
    gamma = 0.99
    tau = 0.001
    replay_size = int(5000)
    batch_size = 64
    
    
    hidden_size = (400, 300)
    max_timesteps = int(1e7)
    noise_stddev = 0.7
    mu = 0
    sigma = 0.2

    negative_rew = 0
    positive_rew = 0


    parser = argparse.ArgumentParser()
    parser.add_argument('--load_model', action='store_true', help=' carica modello')
    parser.add_argument('--load_buffer', action='store_true', help=' carica buffer')
    parser.add_argument('--no_buffer', action='store_false', help=' buffer non salvato')
    args=parser.parse_args()
    
    load_model = args.load_model             
    load_buffer = args.load_buffer    
    save_buffer = args.no_buffer 
    
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    checkpoint_path = None 
    
    Player = PlayerInterface()
    rew = RewardCalculator()
    action_space = ActionSpace()  
    count_push=0
    STATE_DIMENSION= 14
    ACTION_SPACE= 2
    ou_noise = OrnsteinUhlenbeckActionNoise(mu=np.zeros(ACTION_SPACE), sigma=noise_stddev * np.ones(ACTION_SPACE))
    
    agent = DDPG(gamma, tau, hidden_size, STATE_DIMENSION,ACTION_SPACE)
    if load_model:
        _, mem = agent.load_checkpoint(checkpoint_path,load_buffer)
        if mem == None:
            mem = ReplayMemory(replay_size)
    else:
        mem = ReplayMemory(replay_size)

    

    print(mem.capacity)
    # Training
    timestep = 0
    episode = 0
    episode_reward = 0

    var_perc=0.1

    transitions=[]
    transition=[]
    end = False  
    old_state =cli.get_state()
    j = get_neutral_joint_position()

    '''
    While di training. Il ciclo continuerà per un determinato numero di timesteps. Se la partita è in corso e la palla 
    è stata colpita, l'episodio finisce e vengono salvate le ultime transizioni utili del braccio robotico. Adesso, in base 
    al tipo di reward (positiva o negativa), viene eseguito un conteggio e salviamo nel replay buffer le transizioni salvate.
    Nel caso in cui la pallina non sia stata colpita ma il risultato è comunque cambiato, abbiamo un reward negativo. Anche se la
    palla non è stata colpita, andiamo comunque a salvare le transizioni perché sono quelle dove il robot poteva colpire la palla, ma
    non lo ha fatto, pushandole successivamente nel replay buffer.
    Viene poi creata l'area di un quadrato davanti alla racchetta e quando la palline entrerà in quest'area, la rete neurale inizierà 
    a giocare. Quest'ultimo step avverrà quando il risultato non è cambiato e la pallina non è stata colpita, in quanto in queste condizioni 
    la pallina non è ancora arrivata al nostro robot.
    Nel momento in cui la nostra rete giocherà, ogni 10 episodi verrà introdotto il noise che porterà il robot ad esplorare nuove azioni.
    Le azioni verranno poi calcolate e inviate al robot.
    Una volta che il batch si è riempito, verranno aggiornati i pesi della rete.
    '''
    while timestep < max_timesteps:
        state = cli.get_state()
        bx,by,bz=state[17:20]
        px, py, pz = state[11:14]
        if old_state[28] == 1: 
            reward, hit, results = rew.calculate_reward(state)
            if hit:
                final_reward=reward
                end = True
                if len(transitions)>=1:
                    transition = transitions[-1] #prende ultima transizione della lista perchè è ultima in cui ha giocato
                    transition[4] = final_reward # sostituiamo il reward perchè la ricompensa dell'ultima azione è se l'ha messa dentro al campo o no
                    transition[2] = True #  visto che salviamo una sola transizione per episodio l'ultima deve essere per forza true ovvero che porta a stato terminale
                    if (reward <= 0 and (positive_rew >= (positive_rew+negative_rew) * 0.3) ) or reward > 0 :
                        if reward > 0:
                            positive_rew += 1
                        else:
                            negative_rew += 1
                        mem.push(torch.Tensor([transition[0]]).to(device), torch.Tensor([transition[1]]).to(device),
                                torch.Tensor([transition[2]]).to(device),
                                torch.Tensor([transition[3]]).to(device), torch.Tensor([transition[4]]).to(device))
                        count_push+=1

                episode_reward=final_reward
                logger.info(f"Numero episodi: {episode}\nReward: {episode_reward}, positive: {positive_rew}, negative: {negative_rew}\n Score: {state[35]} {state[34]}")
                
                episode_reward = 0
                episode += 1
                timestep = state[36]
                ou_noise.reset()
                
            elif results[0]:
                if not end:

                    final_reward=-130
                    if len(transitions) >= 1:
                        transition_dist_min= transitions[0]
                        ball_player_dist_min= np.abs(np.sqrt(transition_dist_min[0][8]**2 + transition_dist_min[0][9] **2 + transition_dist_min[0][10]**2) - (np.sqrt(transition_dist_min[0][2]**2 +  transition_dist_min[0][3] **2 + transition_dist_min[0][4]**2)))
                        for transition in transitions:
                            transition[4] = final_reward
                            current_distance=np.abs(np.sqrt(transition[0][8]**2 + transition[0][9] **2 + transition[0][10]**2) - (np.sqrt(transition[0][2]**2 +  transition[0][3] **2 + transition[0][4]**2)))
                            if current_distance < ball_player_dist_min:
                                ball_player_dist_min= current_distance
                                transition_dist_min=transition

                        if positive_rew >= (positive_rew+negative_rew) * 0.3 :
                            negative_rew += 1
                            mem.push(torch.Tensor([transition_dist_min[0]]).to(device), torch.Tensor([transition_dist_min[1]]).to(device),
                                     torch.Tensor([transition_dist_min[2]]).to(device),
                                     torch.Tensor([transition_dist_min[3]]).to(device), torch.Tensor([transition_dist_min[4]]).to(device))
                            count_push += 1
                            logger.info(f"Numero episodi: {episode}\nReward: {episode_reward}, positive: {positive_rew}, negative: {negative_rew}\n Score: {state[35]} {state[34]}")

                    episode_reward = final_reward

                    transitions = []
                    logger.info(f"Numero episodi: {episode}\nReward: {episode_reward}, positive: {positive_rew}, negative: {negative_rew}\n Score: {state[35]} {state[34]}")

                    end = False # resetta il flag
                    episode_reward = 0
                    episode += 1
                    timestep = state[36]
                    ou_noise.reset()
                    
                else:
                    end = False

            elif (np.abs(np.sqrt(bx**2 + by**2 + bz**2) - (np.sqrt(px**2 + py**2 + pz**2))) < 0.1
                  and np.abs(bx-px) < 0.25 and np.abs(by-py) < 0.25 and np.abs(bz-pz) < 0.25):
                transition=[old_state[9:23], j[9:], False, state[9:23], reward]
                transitions.append(transition)
                print(f'{transition[4]} transizione reward, episodio: {episode}')
                
                j = Player.update(state)
                if episode % 4 == 0 and episode!= 0:
                    actions = agent.calc_action(torch.Tensor(state[9:23]),ou_noise)
                    print('noise')
                else:
                    actions = agent.calc_action(torch.Tensor(state[9:23]))
                j2 = np.zeros(11)
                j2[9] += actions[0]
                j2[10] += actions[1]
                j2=action_space.normalized_action(j2)
                j[9] += j2[9]
                j[10] += j2[10]
                cli.send_joints(j)
            else:
                j=Player.update(state)
                cli.send_joints(j)

        elif count_push >= 30 and len(mem)>64:
            for _ in range(150):
                transitions = mem.sample(batch_size)
                batch = Transition(*zip(*transitions))
                agent.update_params(batch)
                print("Aggiornamento pesi")
            agent.save_checkpoint(state[36], mem, save_buffer)
            count_push=0
            if var_perc != 0.3:
                var_perc+=0.1
            else:
                var_perc= 0.1
        old_state = state



def main():
    name = 'DDPG Client'
    host = 'localhost'
    cli = Client(name, host)
    run(cli)


if __name__ == '__main__':
    main()
