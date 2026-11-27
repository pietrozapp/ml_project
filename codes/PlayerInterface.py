'''
Authors:
Andrea Rescigno
Mattia Lamberti
Pietro Zappullo 
Matteo Piscopo
'''

from server import AutoPlayerInterface
import math

TABLE_LENGTH=2.4
DT=1.0/50

'''
classe figlia dell'autoplayerinterface del server in cui andiamo a modificare e ridefinire le funzioni di init, choose_stance e 
choose_position
'''

class PlayerInterface(AutoPlayerInterface):

    '''
    ridefiniamo le make_stance per adattarle al nostro caso d'uso:
    1. la prima entra in gioco per i colpi nel momento in cui inizia lo scambio;
    2. la seconda viene utilizzata per i colpi bassi
    3. la terza viene utilizzata per i colpi alti
    4. la quarta viene usata nel caso in cui la palla si trovi nei pressi della rete
    '''

    def __init__(self):
        super().__init__()
        self.stance=[
                self.make_stance(0.3, 0, -2, 3.3, 1.5),
                self.make_stance(0.3, -0.9, 1.8, 1, -0.37),
                self.make_stance(0.3, 0, -2, 3.7, -0.2),
                self.make_stance(0.3, 3, -1.3, -1.8, -0.2)]
        
        self.chosen_stance=0
        
    '''
    ridefiniamo la choose_stance, la quale si occupa della scelta dei giunti per i vari casi d'uso
    '''
    def choose_stance(self, state): 
        px, py, pz=state[11:14]
        bx, by, bz=state[17:20]
        vx, vy, vz=state[20:23]

        d=0.05
        g=9.81
        netz=0.5
        minz=bz
        touched=False
        
        '''
        reset del braccio ogni qualvolta inizia un punto
        '''
        if ((state[18]==0 and state[20]==0) or (state[18]==2 and state[20]==0)):
            self.chosen_stance=2
            print("Stance 2")

        while by>-0.5 and bz>0.0:
            by+=vy*d
            bz+=vz*d
            vz-=g*d
            minz=min(minz,bz)
            if 0.0 < by:
                netz = bz
        
        '''
        variabile che rileva l'inizio dello scambio
        '''
        if state[33]:
            touched=True

        '''
        serie di condizioni che usufruiscono dei vari stance:
        1. condizione per rilevare la palla nei pressi della rete
        2. condizione che rileva l'inizio dello scambio
        3. condizione per i colpi bassi
        4. condizione per i colpi alti
        '''
        if by>0.20 and by<0.30 and touched:
            self.chosen_stance=3
            print("Stance 3")
        elif touched:
            self.chosen_stance=0
            print("Palla tocca campo avversario, stance 0")
        elif netz<=0.35 or by>0.70:
            if vy < -3.5:
                self.chosen_stance=1
                print("Stance 1")
        elif minz>0.35:
            self.chosen_stance=2
            print("Stance 2")

    '''
    ridefiniamo la funzione choose_position per i nostri casi d'uso
    '''
    def choose_position(self, state, jp):
        px, py, pz=state[11:14]
        bx, by, bz=state[17:20]
        vx, vy, vz=state[20:23]
        dist=math.hypot(px-bx, py-by, pz-bz)
        vel=math.hypot(vx, vy, vz)
        if state[27] or vel<0.05:
            jp[1]=bx
            return
        extra_y=0.0
        d=0.05
        g=9.81
        byy = by
        bzz = bz
        netz=0.5
        minz=bz
        vzz=vz
        while vz>0 or bz+d*vz>=pz:
            bx+=d*vx
            by+=d*vy
            bz+=d*vz
            vz-=d*g
            minz=min(minz,bz)
            if 0.0 < by:
                netz = bz
        '''
        condizione per l'avanzamento del robot nel caso di colpi bassi
        '''
        if netz<=0.35 or by>0.70:
            extra_y=1
        
        while byy > -0.5 and bzz>0.0:
            byy += vy * d
            bzz += bz * d
            vzz -= g * d
            minz = min(minz, bzz)
        '''
        condizione per lo spostamento del robot nel momento in cui la palla cadrà fuori dal tavolo,
        altrimenti resta nella posizione corrente
        '''
        if not state[30] and byy<-0.1 and state[18]<0.2:
            jp[1] = -bx-0.3
        else:
            jp[1]=bx
        
        dy=py-state[0]
        jp[0]=by-dy+extra_y
        jp[10]-=(bx*0.3+vx*0.01)