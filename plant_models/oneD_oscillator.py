import numpy as np
from plant_models.plant_model import Dynamics
from scipy.integrate import solve_ivp
import jax                     
import jax.numpy as jnp
from diffrax import diffeqsolve, ODETerm, Tsit5, SaveAt
jax.config.update("jax_enable_x64", True)

m = [0.25, 0.1] 

#Damper parameters
d = [0.5, 0.5, 0.5]
F_c = [0.5,0.5,0.5]
v0 = 0.01

#Spring parameters
a = [1., 1., 1.]
b = [1., 1., 1.]
c = [0., 0., 0.]


class oneD_oscillator(Dynamics):
    def __init__(self, initial_state, 
                dt = 0.02, m = m, d = d, F_c = F_c, v0 = v0, a = a, b = b, c=c, 
                qx = 0.00000, qy = 0.00000, output_scale = 1./0.2,
                u_lim = np.array([1.]), type='DT'):
        
        super().__init__(initial_state)
        self.qx = qx
        self.qy = qy
        self.u_lim = u_lim
        self.type = type
        self.dt = dt
        self.params = [m, d, F_c, v0, a, b, c]
        self.output_scale = output_scale
        self.nx_plant = 4
        self.nu_plant = 1
        self.ny_plant = 1
        self.C = np.array([[1,0, 0, 0],[0,0, 1, 0]])
        self.eq_state = np.array([0., 0., 0., 0.])

    def dynamics(self, x, u):
        m, d_v, F_c, v0, a, b, c = self.params
        u_scaled = 10.*u
        final_state = silverbox_integrate_step(x, u_scaled, [m, d_v, F_c, v0, a, b, c, self.dt])
        return np.array(final_state) 
    
    def output(self, x, u):
        pos_2 = x[2]
        y2 = self.output_scale*pos_2
        return np.array([y2])

@jax.jit
def smooth_sign_jax(v, v0):
    return jnp.tanh(v / v0)

@jax.jit
def silverbox_dynamics_jax(t, x, args):
    params, u = args
    m, d_v, F_c, v0, a, b, c, dt = params
    pos_1, vel_1, pos_2, vel_2 = x

    delta_x = pos_1-pos_2
    delta_xdot = vel_1-vel_2

    spring_1 = a[0]*pos_1+b[0]*pos_1**3+c[0]*pos_1**5
    damper_1 = d_v[0]*vel_1+F_c[0]*smooth_sign_jax(vel_1, v0)

    spring_2 = a[1]*delta_x+b[1]*delta_x**3+c[1]*delta_x**5
    damper_2 = d_v[1]*delta_xdot+F_c[1]*smooth_sign_jax(delta_xdot, v0)

    spring_3 = a[2]*pos_2+b[2]*pos_2**3+c[2]*pos_2**5
    damper_3 = d_v[2]*vel_2+F_c[2]*smooth_sign_jax(vel_2, v0)

    F1 = u[0]-spring_1-damper_1-spring_2-damper_2
    F2 = -spring_3-damper_3+spring_2+damper_2

    dx0 = vel_1
    dx1 = F1 / m[0]
    dx2 = vel_2
    dx3 = F2 / m[1]
    
    return jnp.array([dx0, dx1, dx2, dx3])

@jax.jit
def silverbox_integrate_step(x, u, params):
    m, d_v, F_c, v0, a, b, c, dt = params
    args = (params, u)
    term = ODETerm(silverbox_dynamics_jax)
    solver = Tsit5()
    
    t0 = 0.
    t1 = dt
    
    sol = diffeqsolve(
        term,
        solver,
        t0=t0,
        t1=t1,
        dt0=dt/1000,
        y0=x,
        args=args,
        saveat=SaveAt(ts=[t1]),
    )
    return sol.ys[0]
    
    
    