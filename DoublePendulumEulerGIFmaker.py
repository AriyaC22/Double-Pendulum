import matplotlib.pyplot as plt
import matplotlib.animation as ani
import numpy as np

from collections import deque
from matplotlib.animation import PillowWriter


'''Constants'''
L1:float = 0.5 #Length of rod1 (m)
L2:float = 1 #Length of rod2 (m)
M1:float = 1 #Mass of bob1 (kg)
M2:float = 1 #Mass of bob2 (kg)
G:float = 9.81 #Acceleration due to gravity (m/s/s)
DT:float = 0.001 #Small time interval to calcuate over (s)

RUNTIME:int = 30 #Time interval to calculate for (s)  
FPS:int = 20 #FPS of the animation
TRAIL_TIME = 3  #Length of time before trail begins to fade (s)

A1 = (M1+M2)*(L1**2)
A2 = M2*(L2**2)
ANIM_DT = 1/FPS
FRAME_SKIP = int(ANIM_DT / DT)
TRAIL_LEN = int(TRAIL_TIME / (DT * FRAME_SKIP))

'''Initial variables'''
ang1:float = 60 #Intial angle of pendulum 1 (deg)
ang2:float = 20 #Intial angle of pendulum 2 (deg)
vel1:float = 0 #Intial linear velocity of bob 1 (m/s)
vel2:float = 0 #Intial linear velocity of bob 2 (m/s)

'''State variable'''
state:list[float]  = [np.deg2rad(ang1), np.deg2rad(ang2), vel1/L1, vel2/L2] #[theta_1, theta_2, omega_1, omega_2]

def GetStatePlus1(dt:float, state:list[float]):
    '''This will take in a state and the change in time dt and return the state, time dt forward.\n
    Note for debugging:\n- 0: theta_1,\n- 1:theta_2,\n- 2:omega_1,\n- 3:omega_2\n'''
    newState = [0.0, 0.0, 0.0, 0.0]

    newState[0] = GetNextTheta1(state[0], state[2], dt)
    newState[1] = GetNextTheta2(state[1], state[3], dt)
    newState[2] = GetNextOmega1(state, dt)
    newState[3] = GetNextOmega2(state, dt)

    return newState

def GetNextTheta1(theta1:float, omega1:float, dt:float) -> float:
    '''Return the next angle from theta 1.'''
    angle = theta1 + (omega1 * dt)
    return angle

def GetNextTheta2(theta2:float, omega2:float, dt:float) -> float:
    '''Return the next angle from theta 2.'''
    angle = theta2 + (omega2 * dt)
    return angle

def GetNextOmega1(state, dt) -> float:
    '''Return the next angular velocity from omega 1.'''
    omega = state[2] + (GetOmegaDot1(state) * dt)
    return omega

def GetNextOmega2(state, dt) -> float:
    '''Return the next angular velocity from omega 2.'''
    omega = state[3] + (GetOmegaDot2(state) * dt)
    return omega

def GetOmegaDot1(state) -> float: 
    '''Returns Omega dot 1 using the formula (C2*B - C1*A2)/(A1*A2 - B*B)'''
    return ((C2(state) * B(state)) - (C1(state) * A2)) / ((A1 * A2) - (B(state)**2))

def GetOmegaDot2(state) -> float: 
    '''Returns Omega dot 2 using the formula (C1*B - C2*A1)/(A1*A2 - B*B)'''
    return ((C1(state) * B(state)) - (C2(state) * A1)) / ((A1 * A2) - (B(state)**2))

def B(state:list[float]) -> float:
    '''This function provides 1 of 3 variables in the ODE equation for deriving both omega dot 1 and omega dot 2.'''
    t1, t2, _, _ = state 
    return M2 * L1 * L2 * np.cos(t1-t2)

def C1(state:list[float]) -> float:
    '''This function provides 1 of 3 variables in the ODE equation for deriving omega dot 1.''' 
    t1, t2, o1, o2 = state
    return (M2 * L1 * L2 * o1 * o2 * np.sin(t1-t2)) + (G * (M1+M2) * L1 * np.sin(t1)) + (-1 * M2 * L1 * L2 * (o1 - o2) * o2 * np.sin(t1 - t2))

def C2(state:list[float]) -> float:
    '''This function provides 1 of 3 variables in the ODE equation for deriving omega dot 2.'''
    t1, t2, o1, o2 = state
    return (-1 * M2 * L1 * L2 * o1 * o2 * np.sin(t1-t2)) + (G * M2 * L2 * np.sin(t2)) + (-1 * M2 * L1 * L2 * (o1 - o2) * o1 * np.sin(t1 - t2))



def GetCartesian(state:list[float]) -> tuple[float, float, float, float]:
    '''Given a state, will proviode the positions of bob 1 and 2 in cartessian coordinates.'''
    x1 = L1 * np.sin(state[0])
    y1 = -L1 * np.cos(state[0])

    x2 = L2 * np.sin(state[1]) + x1
    y2 = -L2 * np.cos(state[1]) + y1

    return x1, y1, x2, y2

def animation(i):
    '''Provides an iterable function which will display each frame in the animation given the fram index i.'''
    x1, y1, x2, y2 = cartPath[i]

    # pendulum rods
    plotx = [0, x1, x2]
    ploty = [0, y1, y2]
    line.set_data(plotx, ploty)

    # update trails
    trail1_x.append(x1)
    trail1_y.append(y1)
    trail2_x.append(x2)
    trail2_y.append(y2)

    trail1.set_data(trail1_x, trail1_y)
    trail2.set_data(trail2_x, trail2_y)

    text.set_text(timePlate % (i * DT))

    return line, trail1, trail2, text


'''Predetermined Path'''
statePath = [state]
cartPath = [GetCartesian(statePath[-1])]
numFrames = round(RUNTIME/DT)

trail1_x = deque(maxlen=TRAIL_LEN)
trail1_y = deque(maxlen=TRAIL_LEN)

trail2_x = deque(maxlen=TRAIL_LEN)
trail2_y = deque(maxlen=TRAIL_LEN)

for _ in range(numFrames):
    nextState = GetStatePlus1(DT, statePath[-1])
    statePath.append(nextState)

    nextCart = GetCartesian(nextState)
    cartPath.append(nextCart)


'''Animation code'''
window = plt.figure(figsize=(5,5))
fig = window.add_subplot(autoscale_on=False, xlim=(-(L1+L2), (L1+L2)), ylim=(-(L1+L2), L1))
fig.set_aspect('equal')
#fig.grid()

line, = fig.plot([], [], 'o-', lw=2)
trail1, = fig.plot([], [], '-', lw=1, color='tab:blue', alpha=0.6)
trail2, = fig.plot([], [], '-', lw=1, color='tab:red', alpha=0.6)
timePlate = 'time = %.2fs'
text = fig.text(0.05, 0.9, '', transform=fig.transAxes)

animate = ani.FuncAnimation(window, animation, frames=range(0, numFrames, FRAME_SKIP), blit=True, interval=ANIM_DT * 1000)

writer = PillowWriter(fps=FPS)

animate.save("double_pendulum.gif", writer=writer)

plt.show()