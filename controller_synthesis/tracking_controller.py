import sys
import os
base_dir = os.path.dirname(os.path.dirname(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)
from imports import *
from qLPV_model import qLPV_model
from utils.qLPV_BFR import qLPV_BFR

#Load model
current_directory = Path(__file__).parent.parent
file_path = current_directory / "identification_results_reviews/oneD_oscillator/dataset.pkl"
with open(file_path, 'rb') as f:
    dataset = pickle.load(f)
    
file_path = current_directory / "identification_results_reviews/oneD_oscillator/concurrent_SysID_no.pkl"
with open(file_path, 'rb') as f:
    models = pickle.load(f)

#Extract system
system = dataset['system']
nx_plant = system.nx_plant
x_eq_plant = system.eq_state

model_LPV_concur = models['model_LPV_concur']
RCI_dict = models['RCI_dict']
only_px = models['only_px']
activation_func = models['activation_func']
kappa = models['kappa']
w_hat = models['w_hat']
eps_w = models['eps_w']
constraints = dataset['constraints']    
HY = constraints['HY']
hY = constraints['hY']
HU = constraints['HU']
hU = constraints['hU']
dt = system.dt
hY_tight = hY-(HY@w_hat+kappa*np.abs(HY)@eps_w)
Y_set = Polytope(A=HY, b=hY)
Y_vert = Y_set.V
nY_vert = Y_vert.shape[0]

#Extract model parameters
[A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj] = model_LPV_concur 
nx = A.shape[1]
nq = A.shape[0]
nu = B.shape[2]
ny = C.shape[0]
nH = Whid.shape[1]+1

LPV_model = {'A': A, 'B': B, 'C': C, 'L': L, 'Win': Win, 'bin': bin, 'Whid': Whid, 'bhid': bhid, 'Wout': Wout, 'bout': bout}
Ys_train = dataset['Ys_train']
Us_train = dataset['Us_train']
Ys_test = dataset['Ys_test']
Us_test = dataset['Us_test']
Ys_observer = dataset['Ys_observer']
Us_observer = dataset['Us_observer']
sizes = models['sizes']
print('nx, nq, nth, nH:', sizes)

BFR_train, x0_train, _ = qLPV_BFR(LPV_model, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
BFR_test, x0_test, _ = qLPV_BFR(LPV_model, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
BFR_observer, x0_observer, _ = qLPV_BFR(LPV_model, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
print('BFR train:', BFR_train)
print('BFR test:', BFR_test)
print('BFR observer:', BFR_observer)

#Extract RCI model
F = RCI_dict['F']
V = RCI_dict['V']
E = RCI_dict['E']
m_bar = len(V)
m = F.shape[0]
U = []
for i in range(m_bar):
    UU = np.zeros((nu,nu*m_bar))
    UU[:,i*nu:(i+1)*nu] = np.eye(nu)
    U.append(UU)
U = np.array(U)
V_mean = np.mean(V,axis=0)

d_vecs = np.zeros((0,m))
for i in range(nq):
    d_vecs = np.vstack((d_vecs, F@L[i]@w_hat+kappa*np.abs(F@L[i])@eps_w))

#Recompute r(Theta)
if 0:
    Mr = 50
    opti = ca.Opti()
    def activation_casadi(x):
        return x / (1 + ca.exp(-x))

    def parameter_casadi(x, u):
        if only_px == False:
            z = ca.vertcat(x, u)
        else:
            z = x
        p = ca.DM.ones(1)
        for i in range(nq-1):
            post_linear = Win[i] @ z + bin[i]
            post_activation = activation_casadi(post_linear)
            for j in range(nH-1): 
                post_linear = Whid[i][j] @ post_activation + bhid[i][j]
                post_activation = activation_casadi(post_linear)
            post_linear = ca.reshape(Wout[i], (1, -1)) @ post_activation + bout[i]
            p = ca.vertcat(p, ca.exp(post_linear))  # Append the exponential of the output
        p = p / ca.sum1(p)
        return p

    cost = 0.
    x_models = opti.variable(nx*2,Mr+1)
    u_models = opti.variable(nu*2,Mr)
    z_RCI = opti.variable(m)
    v_RCI = opti.variable(nu*m_bar)
    for i in range(2):
        x_model = x_models[i*nx:(i+1)*nx,:]
        u_model = u_models[i*nu:(i+1)*nu,:]
        opti.subject_to(x_model[:,0]==np.zeros((nx,)))
        for t in range(Mr):
            p_current = parameter_casadi(x_model[:,t], u_model[:,t])
            A_current = A[0]*p_current[0]
            B_current = B[0]*p_current[0]
            for j in range(1,nq):
                A_current = A_current + A[j]*p_current[j]
                B_current = B_current + B[j]*p_current[j]
            x_next = A_current@x_model[:,t]+B_current@u_model[:,t]
            vector = F@x_next-z_RCI
            opti.subject_to(vector<=0)
            vector = HU@u_model[:,t]-hU
            opti.subject_to(vector<=0)
            x_model[:,t+1] = x_next
            error = Y_vert[i]-C@x_model[:,t]
            cost = cost+ca.dot(error,error)

    #RCI parameters
    vector = E@z_RCI
    opti.subject_to(vector<=0)
    for j in range(m_bar):
        for i in range(nq):
            vector = F@(A[i]@V[j]@z_RCI+B[i]@U[j]@v_RCI)+F@L[i]@w_hat+kappa*np.abs(F@L[i])@eps_w-z_RCI
            opti.subject_to(vector<=0)
        vector = HU@U[j]@v_RCI-hU
        opti.subject_to(vector<=0)
        vector = HY@C@V[j]@z_RCI-hY_tight
        opti.subject_to(vector<=0)

    opti.minimize(cost)
    opts = {
    'ipopt.print_level': 0,
    'print_time': 0,
    'ipopt.hessian_approximation': 'limited-memory',  # <--- This enables L-BFGS
    'ipopt.mu_strategy': 'adaptive',                  # Often helps with L-BFGS
    'ipopt.tol': 1e-9
    }
    opti.solver('ipopt', opts)
    sol = opti.solve()
    x_models = sol.value(x_models)
    u_models = sol.value(u_models)
    z_RCI = sol.value(z_RCI)
    v_RCI = sol.value(v_RCI)
    r_theta = sol.value(cost)
    print('r_theta:', r_theta)










#Build simulation model
if activation_func == 1:
    activation = nn.swish
elif activation_func == 2:
    activation = nn.relu
elif activation_func == 3:
    @jax.jit
    def activation(x):
        return nn.elu(x)
elif activation_func == 4:
    activation = nn.sigmoid
elif activation_func == 5:
    @jax.jit
    def activation(x):
        return jnp.tanh(x/0.1)

@jax.jit
def parameter_fcn(x,u):
    if only_px==0:
        z = jnp.hstack((x,u))
    else:
        z = x
    p = jnp.array([0.])
    for i in range(nq - 1):
        post_linear = Win[i] @ z + bin[i]
        post_activation = activation(post_linear)
        for j in range(nH - 1):
            post_linear = Whid[i][j] @ post_activation + 0.*bhid[i][j]
            post_activation = activation(post_linear)
        post_linear = Wout[i] @ post_activation + bout[i]
        p = jnp.hstack((p, post_linear))
    p = p - jnp.max(p)
    p = jnp.exp(p)
    p = p / jnp.sum(p)
    return p

@jax.jit
def state_fcn(x,u):
    p = parameter_fcn(x,u)
    A_tot = jnp.zeros((nx,nx))  
    B_tot = jnp.zeros((nx,nu))
    for i in range(nq):
        A_tot += A[i]*p[i]
        B_tot += B[i]*p[i]
    return A_tot@x+B_tot@u

@jax.jit
def state_fcn_obsv(x,z):
    u = z[:nu]
    y = z[nu:]
    p = parameter_fcn(x,u)
    A_tot = A[0]*p[0]
    B_tot = B[0]*p[0]
    L_tot = L[0]*p[0]
    for i in range(1,nq):
        A_tot += A[i]*p[i]
        B_tot += B[i]*p[i]
        L_tot += L[i]*p[i]
    return A_tot@x+B_tot@u+L_tot@(y-C@x)

@jax.jit
def output_fcn(x,u):
    return C@x

#Build tracking controller with dynamic RCI
opti = ca.Opti()

if activation_func==1:
    def activation_casadi(x):
        return x / (1 + ca.exp(-x))
else:
    def activation_casadi(x):
        return ca.tanh(x/0.1)

def parameter_casadi(x, u):
    if only_px == False:
        z = ca.vertcat(x, u)
    else:
        z = x
    p = ca.DM.ones(1)
    for i in range(nq-1):
        post_linear = Win[i] @ z + bin[i]
        post_activation = activation_casadi(post_linear)
        for j in range(nH-1): 
            post_linear = Whid[i][j] @ post_activation + bhid[i][j]
            post_activation = activation_casadi(post_linear)
        post_linear = ca.reshape(Wout[i], (1, -1)) @ post_activation + bout[i]
        p = ca.vertcat(p, ca.exp(post_linear))  # Append the exponential of the output
    p = p / ca.sum1(p)
    return p

x0_model = opti.parameter(nx)
y0_plant = opti.parameter(ny)
y_reference = opti.parameter(ny)
u0_model = opti.variable(nu)
vector = HU@u0_model-hU
opti.subject_to(vector<=0)
p_current = parameter_casadi(x0_model, u0_model)
A_current = A[0]*p_current[0]
B_current = B[0]*p_current[0]
L_current = L[0]*p_current[0]
for j in range(1,nq):
    A_current = A_current + A[j]*p_current[j]
    B_current = B_current + B[j]*p_current[j]
    L_current = L_current + L[j]*p_current[j]
x_next = A_current@x0_model + B_current@u0_model + L_current@(y0_plant-C@x0_model)
y_next = C@x_next
error = y_reference-y_next
cost = ca.dot(error,error)+0.00*ca.dot(u0_model,u0_model)

#RCI parameters
z_RCI = opti.variable(m)
v_RCI = opti.variable(nu*m_bar)
vector = F@x_next-z_RCI
opti.subject_to(vector<=0)
vector = E@z_RCI
opti.subject_to(vector<=0)
cost2 = 0.
for j in range(m_bar):
    for i in range(nq):
        vector = F@(A[i]@V[j]@z_RCI+B[i]@U[j]@v_RCI)+F@L[i]@w_hat+kappa*np.abs(F@L[i])@eps_w-z_RCI
        opti.subject_to(vector<=0)
    vector = HU@U[j]@v_RCI-hU
    opti.subject_to(vector<=0)
    vector = HY@C@V[j]@z_RCI-hY_tight
    opti.subject_to(vector<=0)
    error = V[j]@z_RCI-V_mean@z_RCI
    cost2 = cost2 + ca.dot(error,error)

#Make open loop trajectory inside the set
NM = 1
if 0:
    x_traj_OL = opti.variable(nx,NM+1)
    u_traj_OL = opti.variable(nu,NM)
    opti.subject_to(x_traj_OL[:,0]==x_next)
    for t in range(NM):
        yt = C@x_traj_OL[:,t]
        error = y_reference-yt
        cost = cost+ca.dot(error,error)
        vector = HU@u_traj_OL[:,t]-hU
        opti.subject_to(vector<=0)
        vector = F@x_traj_OL[:,t]-z_RCI
        opti.subject_to(vector<=0)
        pc = parameter_casadi(x_traj_OL[:,t], u_traj_OL[:,t])
        A_current = A[0]*pc[0]
        B_current = B[0]*pc[0]
        for j in range(1,nq):
            A_current = A_current + A[j]*pc[j]
            B_current = B_current + B[j]*pc[j]
        opti.subject_to(x_traj_OL[:,t+1]==A_current@x_traj_OL[:,t]+B_current@u_traj_OL[:,t])

opti.minimize(cost)
opts = {'ipopt.print_level': 0, 'print_time': 0}
opti.solver('ipopt', opts)

if 0:
    ######################
    n_sim_steps = 1000
    x_model = np.zeros((n_sim_steps,nx))
    y_model = np.zeros((n_sim_steps-1,))
    u_model = np.zeros((n_sim_steps-1,))
    p_model = np.zeros((n_sim_steps-1,nq))
    p_casadi = np.zeros((n_sim_steps-1,nq))
    x_casadi = np.zeros((n_sim_steps,nx,NM+1))

    x_plant = np.zeros((n_sim_steps,nx_plant))
    y_plant = np.zeros((n_sim_steps-1,))
    x_plant[0] = x_eq_plant
    system.initial_state = x_plant[0]
    y_ref = np.zeros((n_sim_steps,))
    w_measured = np.zeros((n_sim_steps-1,))

    tube_rci = np.zeros((n_sim_steps-1,m))

    for t in range(n_sim_steps-1):
        if t<100:
            y_ref[t] = Y_vert[0,0]
        elif t<200:
            y_ref[t] = Y_vert[1,0]
        elif t<300:
            y_ref[t] = -1.5
        elif t<400:
            y_ref[t] = 2.
        elif t<500:
            y_ref[t] = 2.5
        elif t<600:
            y_ref[t] = -2.
        elif t<700:
            y_ref[t] = -1.
        elif t<800:
            y_ref[t] = -0.
        elif t<900:
            y_ref[t] = -1.5
        else:
            y_ref[t] = 2.
        
        y_plant[t] = system.output(x_plant[t],0.)
        y_model[t] = C[0]@x_model[t]
        w_measured[t] = y_plant[t]-y_model[t]
        
        #Solve MPC
        if 1:
            opti.set_value(x0_model, x_model[t])
            opti.set_value(y0_plant, y_plant[t])
            opti.set_value(y_reference, y_ref[t])
            sol = opti.solve()
            u_model[t] = sol.value(u0_model)
            tube_rci[t] = sol.value(z_RCI)
            p_casadi[t] = sol.value(p_current)
            #x_casadi[t] = sol.value(x_traj_OL)
        else:
            u_model[t] = u_traj[t]

        #Apply to model and plant
        p_model[t] = np.array(parameter_fcn(x_model[t],u_model[t]))
        x_model[t+1] = state_fcn_obsv(x_model[t],np.hstack((u_model[t],y_plant[t])))
        x_plant[t+1] = system.dynamics(x_plant[t],np.array([u_model[t]]))
        print(t,y_ref[t],y_plant[t],y_model[t],u_model[t])
        
    sets_rci = []
    for t in range(n_sim_steps-1):
        sets_rci.append(Polytope(A=F,b=tube_rci[t]))

    import pickle

    # 1. Create a dictionary to hold all variables you want to save
    sim_data = {
        'n_sim_steps': n_sim_steps,
        'x_model': x_model,
        'y_model': y_model,
        'u_model': u_model,
        'p_model': p_model,
        'p_casadi': p_casadi,
        'x_plant': x_plant,
        'y_plant': y_plant,
        'y_ref': y_ref,
        'w_measured': w_measured,
        'tube_rci': tube_rci,
        'sets_rci': sets_rci  # This saves the list of Polytope objects
    }

    # 2. Save to a file (using 'wb' for write-binary)
    filename = 'mpc_simulation_results.pkl'
    with open(filename, 'wb') as f:
        pickle.dump(sim_data, f)
else:
    filename = 'mpc_simulation_results.pkl'
    with open(filename, 'rb') as f:
        sim_data = pickle.load(f)
    n_sim_steps = sim_data['n_sim_steps']
    x_model = sim_data['x_model']
    y_model = sim_data['y_model']
    u_model = sim_data['u_model']
    p_model = sim_data['p_model']
    p_casadi = sim_data['p_casadi']
    x_plant = sim_data['x_plant']
    y_plant = sim_data['y_plant']
    y_ref = sim_data['y_ref']
    w_measured = sim_data['w_measured']
    tube_rci = sim_data['tube_rci']
    sets_rci = sim_data['sets_rci']



sets_12 = []
sets_13 = []
robust_y_bounds = []
sets_V = np.zeros((0,nx))
for t in range(n_sim_steps-1):
    sets_12.append(sets_rci[t].projection(project_away_dim = [2]))
    sets_13.append(sets_rci[t].projection(project_away_dim = [1]))
    V_RCI_set = sets_rci[t].V
    sets_V = np.vstack((sets_V, V_RCI_set))
    y_local = np.zeros((0,))
    for j in range(len(V_RCI_set)):
        y_local = np.hstack((y_local, C[0]@V_RCI_set[j].T))
    robust_y_bounds.append(np.array([np.min(y_local), np.max(y_local)]))
robust_y_bounds = np.array(robust_y_bounds)
sets_V = np.array(sets_V)
filename = 'vertices.pkl'
V_d = {'V': sets_V,'z':x_model}
with open(filename, 'wb') as f:
    pickle.dump(V_d, f)
with open(filename, 'rb') as f:
    sets_Vr = pickle.load(f)
print(sets_Vr['V'])
print(sets_Vr['z'])
pause


RCI_hull = Polytope(V=sets_V)
print(RCI_hull.A)
print(RCI_hull.b)
pause


plt.rcParams.update({
    "text.usetex": True,             # Use external LaTeX renderer
    "font.family": "sans-serif",     # Use sans-serif fonts instead of serif
    "font.size": 18,                 # Base font size
    "axes.labelsize": 18,            # Axis label size
    "axes.titlesize": 18,            # Title size
    "xtick.labelsize": 14,           # X-tick label size
    "ytick.labelsize": 14,           # Y-tick label size
    "legend.fontsize": 14            # Legend font size
})

fig, ((ax1,ax2)) = plt.subplots(2,1,figsize=(10,8))
ax1.plot(dt*np.arange(n_sim_steps),y_ref,'r--')
ax1.plot(dt*np.arange(n_sim_steps-1),y_plant,'g')
ax1.plot(dt*np.arange(n_sim_steps-1),y_model,'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*hY[0],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*-hY[1],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*hY_tight[0],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*-hY_tight[1],'k--')
ax2.plot(dt*np.arange(n_sim_steps-1),u_model,'k')
ax1.grid()
ax2.grid()
ax1.set_xlim(0,dt*(n_sim_steps))
ax2.set_xlim(0,dt*(n_sim_steps))
plt.tight_layout()
#plt.savefig('sim_plot_1.pdf', format='pdf', bbox_inches='tight')
plt.show()

fig, ax3 = plt.subplots(1,1,figsize=(10,8))
ax3.remove()
ax3 = fig.add_subplot(1, 3, 3, projection='3d')
RCI_hull.plot(ax=ax3,patch_args={'alpha':0.2,'facecolor':'y','edgecolor':'b'})
ax3.plot(x_model[:,0],x_model[:,1],x_model[:,2],'k')
ax3.grid()
ax3.view_init(elev=30, azim=-45)
ax3.dist = 10
plt.tight_layout()
#plt.savefig('sim_plot.pdf', format='pdf', bbox_inches='tight')
plt.show()


fig, ((ax1,ax2,ax3,ax4),(ax5,ax6,ax7,ax8)) = plt.subplots(2,4)
ax1.plot(dt*np.arange(n_sim_steps),y_ref,'r--')
ax1.plot(dt*np.arange(n_sim_steps-1),y_plant,'g')
ax1.plot(dt*np.arange(n_sim_steps-1),y_model,'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*hY[0],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*-hY[1],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*hY_tight[0],'k--')
ax1.plot(dt*np.arange(n_sim_steps),np.ones((n_sim_steps,))*-hY_tight[1],'k--')

ax2.plot(x_plant[:,0],'r--')
ax2.plot(x_plant[:,2],'g--')
ax8.plot(x_plant[:,1],'r--')
ax8.plot(x_plant[:,3],'g--')



    

ax5.plot(w_measured,'g')
ax5.plot(np.ones((n_sim_steps,))*(w_hat[0]+kappa*eps_w[0]),'k--')
ax5.plot(np.ones((n_sim_steps,))*(w_hat[0]-kappa*eps_w[0]),'k--')
ax6.plot(u_model,'r')
ax7.plot(p_model[:,0],'r')
ax7.plot(p_model[:,1],'g')
ax7.plot(p_model[:,2],'b')
ax7.plot(p_casadi[:,0],'k--')
ax7.plot(p_casadi[:,1],'k--')
ax7.plot(p_casadi[:,2],'k--')

plt.show()

