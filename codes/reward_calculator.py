'''
Authors:
Andrea Rescigno
Mattia Lamberti
Pietro Zappullo 
Matteo Piscopo
'''

import math


class Reward:
    def __init__(self):
        self.my_score = 0
        self.opponent_score = 0
        self.in_progress = 0
        self.vy = 0
        self.last_vy = 0

    def traiettoria(self, state, target_z=0.05):
        bx, by, bz = state[17:20]
        vx, vy, vz = state[20:23]
        g = 9.81  # Accelerazione gravitazionale

        # Risolviamo l'equazione quadratica per trovare il tempo t in cui z(t) = target_z
        a = -0.5 * g
        b = vz
        c = bz - target_z

        # Calcoliamo il discriminante
        discriminante = b ** 2 - 4 * a * c

        if discriminante < 0:
            # La pallina non raggiunge mai z = target_z
            return 10.0, 10.0 # ipotizziamo che la butta lontana

        # Calcoliamo i tempi possibili
        t1 = (-b + math.sqrt(discriminante)) / (2 * a)
        t2 = (-b - math.sqrt(discriminante)) / (2 * a)

        # Prendiamo il tempo positivo
        t = max(t1, t2) #tempo in cui la pallina raggiunge l'altezza target_z

        if t < 0:
            # Entrambi i tempi sono negativi, la pallina non raggiunge mai z = target_z
            return 10.0, 10.0 # ipotizziamo che la butta lontana
        
        #condizione per un reward non positivo quando facciamo punto ma è l'avversario a colpire la rete
        if vy != 0:
            t_barrier = (1.2-by)/vy 
            if 0 <= t_barrier <= t:
                z_barrier = bz + vz * t_barrier - 0.5 * g * t_barrier ** 2
                if z_barrier < 0.12:
                    return 0.35, 1.0

        # Calcoliamo le posizioni x e y in cui la pallina raggiunge z = target_z
        x = bx + vx * t
        y = by + vy * t

        return x, y

    def calculate_reward(self, state):
        
        in_progress = state[28]
        bx = state[17]
        by = state[18]  
        bz = state[19]  
        px = state[11]
        py = state[12]  
        pz = state[13]  
        vy = state[21]
        my_score = state[34]
        opponent_score = state[35]
        ball_in_your_half = state[29]  

        results = (False, False) #primo paramentro: indicatore cambio risultato; secondo parametro: indicatore punto nostro o avversario
        reward = 0.0
        end_ep = False  # fine episodio perché palla colpita
        

        # Check if the paddle has touched the ball by checking for a significant change in velocity
        if in_progress == 1 and self.last_vy < 0 and vy > 0:
            # Prevedi la traiettoria della palla
            predicted_x, predicted_y = self.traiettoria(state)
            #condizione per un reward positivo se la palla viene tirata entro questi parametri
            if -0.6 < predicted_x < 0.6 and 1.4 < predicted_y < 2.3:
                reward = 100.0
            else:
                reward = -100.0
            end_ep = True

        # Penalizza in base alla distanza tra racchetta e palla
        if in_progress == 1:
            reward -= abs(bx - px) / 10  # Penalizza in base alla distanza tra racchetta e palla (su asse x)
            reward -= abs(bz - pz) / 10  # Penalizza in base alla distanza tra racchetta e palla (su asse z)

            if ball_in_your_half == 1:  # Penalizza in base alla distanza sull'asse y solo se la palla è nel proprio campo
                reward -= abs(by - py) / 10

        self.last_vy = vy

        #condizioni per l'aggiornamento del risultato
        if my_score > self.my_score:
            self.my_score = my_score
            results = (True, True)
        elif opponent_score > self.opponent_score:
            self.opponent_score = opponent_score
            results = (True, False)

        return reward, end_ep, results