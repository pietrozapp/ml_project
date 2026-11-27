'''
Authors:
Andrea Rescigno
Mattia Lamberti
Pietro Zappullo 
Matteo Piscopo
'''
import numpy as np
import math
import torch

class ActionSpace:
    def __init__(self):
        self.low = np.array(
            [-0.3, -0.8, -math.pi, -math.pi / 2, -math.pi, -3 * math.pi / 4, -math.pi, -3 * math.pi / 4, -math.pi,
             -math.pi/2.5, 0])
        self.high = np.array(
            [-0.3, 0.8, math.pi, math.pi / 2, math.pi, 3 * math.pi / 4, math.pi, 3 * math.pi / 4, math.pi,
             3*math.pi/4, 0])

    def normalized_action(self, action):
        action = (action + 1) / 2  # [-1, 1] => [0, 1]
        action = action * (self.high - self.low) + self.low
        return action

    def reverse_normalized_action(self, action):
        action = (action - self.low) / (self.high - self.low)
        action = action * 2 - 1
        return action
