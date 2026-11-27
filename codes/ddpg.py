#La classe DDPG implementa il metodo Deep Deterministic Policy Gradient (DDPG), un algoritmo di apprendimento automatico basato su reti neurali per problemi di controllo
#e robotica. Questo approccio è particolarmente efficace nei casi in cui l'azione da eseguire è continua e non discreta, come nel caso di movimenti di roboti
import gc
import logging
import os

import numpy as np
import torch

import torch.nn.functional as F
from torch.optim import Adam

import action_space
from utils.nets import Actor, Critic
from action_space import ActionSpace

logger = logging.getLogger('ddpg')
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

# if gpu is to be used
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  #determinare se è disponibile una GPU (cuda) per l'esecuzione. Se presente, imposta il dispositivo su cuda

#Questa funzione esegue un aggiornamento "molto morbido" dei parametri tra la rete target e la rete source. 
#L'idea principale è quella di combinare i vecchi parametri della rete target con i nuovi parametri della rete source
#Valori di tau vicini a 0 fanno sì che l'aggiornamento sia molto lieve, mentre valori vicini a 1 fanno sì che l'aggiornamento sia quasi completo.
def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

#tutti i parametri della rete target vengono semplicemente sovrascritti dai corrispondenti parametri della rete source. 
#Questo metodo è più brusco e diretto, ma può causare problemi se l'aggiornamento è troppo rapido o se la rete source non è ancora sufficientemente stabile
def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


class DDPG(object):

    def __init__(self, gamma, tau, hidden_size, num_inputs, action_space, checkpoint_dir=None):
        """
        Deep Deterministic Policy Gradient
        Read the detail about it here:
        https://arxiv.org/abs/1509.02971

        Arguments:
            gamma:          Discount factor
            tau:            Update factor for the actor and the critic
            hidden_size:    Number of units in the hidden layers of the actor and critic. Must be of length 2.
            num_inputs:     Size of the input states
            action_space:   The action space of the used environment. Used to clip the actions and 
                            to distinguish the number of outputs
            checkpoint_dir: Path as String to the directory to save the networks. 
                            If None then "./models/" will be used
        """

        self.gamma = gamma
        self.tau = tau
        self.action_space = action_space

        # Define the actor
        self.actor = Actor(hidden_size, num_inputs, self.action_space).to(device)
        self.actor_target = Actor(hidden_size, num_inputs, self.action_space).to(device)

        # Define the critic
        self.critic = Critic(hidden_size, num_inputs, self.action_space).to(device)
        self.critic_target = Critic(hidden_size, num_inputs, self.action_space).to(device)

        # Define the optimizers for both networks
        self.actor_optimizer = Adam(self.actor.parameters(),
                                    lr=1e-4)  # optimizer for the actor network
        self.critic_optimizer = Adam(self.critic.parameters(),
                                     lr=1e-3,
                                     weight_decay=1e-2
                                     )  # optimizer for the critic network

        # Make sure both targets are with the same weight
        hard_update(self.actor_target, self.actor)
        hard_update(self.critic_target, self.critic)

        # Set the directory to save the models
        if checkpoint_dir is None:
            self.checkpoint_dir = "./models/"
        else:
            self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        logger.info('Saving all checkpoints to {}'.format(self.checkpoint_dir))

    def calc_action(self, state, action_noise=None):
        """
        Evaluates the action to perform in a given state

        Arguments:
            state:          State to perform the action on in the env. 
                            Used to evaluate the action.
            action_noise:   If not None, the noise to apply on the evaluated action
        """
        x = state.to(device) #Lo stato di ingresso viene prima convertito nel dispositivo corretto (GPU o CPU)

        # Get the continous action value to perform in the env
        self.actor.eval()  # Sets the actor in evaluation mode
         #L'attore, che è una rete neurale responsabile della scelta delle azioni, viene impostato in modalità di valutazione con self.actor.eval(). 
        #Questo perché durante la fase di valutazione, l'attore dovrebbe produrre previsioni basate sui suoi parametri correnti senza apportare alcun cambiamento 
        #ai suoi pesi interni. Successivamente, l'attore valuta lo stato di ingresso per produrre un valore di azione continuo, mu.
        mu = self.actor(x)
        self.actor.train()  # Sets the actor in training mode
        mu = mu.detach()
        # mu = self.action_space.normalized_action(mu)

        # During training we add noise for exploration
        if action_noise is not None:
            noise = torch.Tensor(action_noise.noise()).to(device)
            mu += noise

        # Clip the output according to the action space of the env

        mu = mu.clamp(min = -1, max = 1) #mu rappresenta il valore dell'azione continuo che l'attore (una rete neurale) sta suggerendo di eseguire in un dato stato.

        return mu

    #Questo metodo prende un batch di dati di esperienza e utilizza questi dati per aggiornare i parametri delle reti dell'agente, ovvero l'attore e il critico
    def update_params(self, batch):
        """
        Updates the parameters/networks of the agent according to the given batch.
        This means we ...
            1. Compute the targets
            2. Update the Q-function/critic by one step of gradient descent
            3. Update the policy/actor by one step of gradient ascent
            4. Update the target networks through a soft update

        Arguments:
            batch:  Batch to perform the training of the parameters
        """
        # Get tensors from the batch
        state_batch = torch.cat(batch.state).to(device)
        action_batch = torch.cat(batch.action).to(device)
        reward_batch = torch.cat(batch.reward).to(device)
        done_batch = torch.cat(batch.done).to(device)
        next_state_batch = torch.cat(batch.next_state).to(device)

        # Get the actions and the state values to compute the targets
        next_action_batch = self.actor_target(next_state_batch)
        next_state_action_values = self.critic_target(next_state_batch, next_action_batch.detach())

        # Compute the target
        reward_batch = reward_batch.unsqueeze(1)
        done_batch = done_batch.unsqueeze(1)
        expected_values = reward_batch + (1.0 - done_batch) * self.gamma * next_state_action_values

        # TODO: Clipping the expected values here?
        # expected_value = torch.clamp(expected_value, min_value, max_value)

        # Update the critic network
        self.critic_optimizer.zero_grad()
        state_action_batch = self.critic(state_batch, action_batch)
        value_loss = F.mse_loss(state_action_batch, expected_values.detach())
        value_loss.backward()
        self.critic_optimizer.step()

        # Update the actor network
        self.actor_optimizer.zero_grad()
        policy_loss = -self.critic(state_batch, self.actor(state_batch))
        policy_loss = policy_loss.mean()
        policy_loss.backward()
        self.actor_optimizer.step()

        # Update the target networks
        soft_update(self.actor_target, self.actor, self.tau)
        soft_update(self.critic_target, self.critic, self.tau)

        return value_loss.item(), policy_loss.item()

    #responsabile del salvataggio dello stato corrente dell'agente DDPG, inclusi i pesi delle reti neurali (attore e critico, sia nella versione source che target)
    #gli ottimizzatori, e il buffer di riproduzione
    def save_checkpoint(self, last_timestep, replay_buffer, save_buffer = False ):
        #Si costruisce il nome del file di checkpoint concatenando il percorso del directory di salvataggio (self.checkpoint_dir)
        #con un prefisso che include l'ultimo timestep di allenamento (last_timestep)

        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)
        if not os.path.exists(self.checkpoint_dir) and (save_buffer == True) :
            os.makedirs(self.checkpoint_dir + '/buffer')

        checkpoint_model_name = self.checkpoint_dir + '/ep_{}.pth.tar'.format(last_timestep)

        logger.info('Saving checkpoint...')
        checkpoint_model = {
            'last_timestep': last_timestep,
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }
        logger.info('Saving model at timestep {}...'.format(last_timestep))
        torch.save(checkpoint_model, checkpoint_model_name)
        gc.collect()
        logger.info('Saved model at timestep {} to {}'.format(last_timestep, self.checkpoint_dir))
        if save_buffer == True:
            checkpoint_buffer_name = self.checkpoint_dir + '/buffer/ep_{}.pth.tar'.format(last_timestep)
            checkpoint_buffer = {
                'replay_buffer': replay_buffer
            }
            logger.info('Saving buffer at timestep {}...'.format(last_timestep))
            torch.save(checkpoint_buffer, checkpoint_buffer_name)
            gc.collect()
            logger.info('Saved buffer at timestep {} to {}'.format(last_timestep, self.checkpoint_dir ))

    #progettato per trovare e restituire il percorso del file più recentemente creato nel directory di checkpoint dell'agente
    def get_path_of_latest_file(self):
        """
        Returns the latest created file in 'checkpoint_dir'
        """
        files = [file for file in os.listdir(self.checkpoint_dir) if (file.endswith(".pt") or file.endswith(".tar"))]
        filepaths = [os.path.join(self.checkpoint_dir, file) for file in files]
        last_file = max(filepaths, key=os.path.getctime)
        return os.path.abspath(last_file)

    # è progettato per caricare lo stato di un agente DDPG da un file di checkpoint, consentendo così di riprendere l'allenamento da un punto precedente
    def load_checkpoint(self, checkpoint_path=None, load_buffer=False):
        """
        Saving the networks and all parameters from a given path. If the given path is None
        then the latest saved file in 'checkpoint_dir' will be used.

        Arguments:
        checkpoint_path:    File to load the model from
        load_buffer:      Flag to load buffer
        """

        if checkpoint_path is None:
            checkpoint_path = self.get_path_of_latest_file()

        if os.path.isfile(checkpoint_path):
            logger.info("Loading checkpoint...({})".format(checkpoint_path))
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

            checkpoint = torch.load(checkpoint_path, map_location=device)
            start_timestep = checkpoint['last_timestep'] + 1
            self.actor.load_state_dict(checkpoint['actor'])
            self.critic.load_state_dict(checkpoint['critic'])
            self.actor_target.load_state_dict(checkpoint['actor_target'])
            self.critic_target.load_state_dict(checkpoint['critic_target'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])

            if load_buffer:
                buffer_path = os.path.join(self.checkpoint_dir, 'buffer',
                                           'ep_{}.pth.tar'.format(checkpoint['last_timestep']))
                if os.path.isfile(buffer_path):
                    buffer_checkpoint = torch.load(buffer_path, map_location=device)
                    replay_buffer = buffer_checkpoint['replay_buffer']
                    logger.info('Loaded buffer from {}'.format(buffer_path))
                else:
                    logger.warning('Buffer file not found at {}'.format(buffer_path))
                    replay_buffer = None
            else:
                replay_buffer = None

            gc.collect()
            logger.info('Loaded model at timestep {} from {}'.format(start_timestep, checkpoint_path))
            return start_timestep, replay_buffer
        else:
            raise OSError('Checkpoint not found at {}'.format(checkpoint_path))

    def set_eval(self):
        """
        Sets the model in evaluation mode

        """
        self.actor.eval()
        self.critic.eval()
        self.actor_target.eval()
        self.critic_target.eval()

    def set_train(self):
        """
        Sets the model in training mode

        """
        self.actor.train()
        self.critic.train()
        self.actor_target.train()
        self.critic_target.train()

    def get_network(self, name):
        if name == 'Actor':
            return self.actor
        elif name == 'Critic':
            return self.critic
        else:
            raise NameError('name \'{}\' is not defined as a network'.format(name))
