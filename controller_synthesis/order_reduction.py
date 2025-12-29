import sys
import os
base_dir = os.path.dirname(os.path.dirname(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)
from imports import *
from qLPV_model import qLPV_model
from utils.qLPV_BFR import qLPV_BFR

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


#Load model
current_directory = Path(__file__).parent.parent
file_path = current_directory / "identification_results_reviews/twoT/dataset.pkl"
with open(file_path, 'rb') as f:
    dataset = pickle.load(f)

Ys_train = dataset['Ys_train']
Us_train = dataset['Us_train']
Ys_test = dataset['Ys_test']
Us_test = dataset['Us_test']
N_train = len(Ys_train)
N_test = len(Ys_test)

file_path = current_directory / "identification_results_reviews/twoT/model_8.pkl"
with open(file_path, 'rb') as f:
    models = pickle.load(f)

#Extract system
model_LPV = models['model_LPV']
only_px = models['only_px']
activation_func = models['activation_func']

#Extract model parameters
A = model_LPV['A']
B = model_LPV['B']
C = model_LPV['C']
Win = model_LPV['Win']
bin = model_LPV['bin']
Whid = model_LPV['Whid']
bhid = model_LPV['bhid']
Wout = model_LPV['Wout']
bout = model_LPV['bout']
nx = A.shape[1]
nq = A.shape[0]
nu = B.shape[2]
ny = C.shape[0]
nH = Whid.shape[1]+1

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
            post_linear = Whid[i][j] @ post_activation + bhid[i][j]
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
def output_fcn(x,u):
    return C@x

@jax.jit
def simulator_fcn(x,u):
    p = parameter_fcn(x,u)
    y_curr = output_fcn(x,u)
    x_next = state_fcn(x,u)
    return x_next, jnp.hstack((x,p.reshape(-1)))

simulator = partial(simulator_fcn)
train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
xp_train = np.array(jax.lax.scan(simulator, x0_train, Us_train)[1])
x_train = xp_train[:,:nx]
p_train = xp_train[:,nx:]

plt.figure(figsize=(8, 3)) # Optional: Set a nice aspect ratio

plt.plot(p_train[:,0], 'r', label='$p_1$')
plt.plot(p_train[:,1], 'g', label='$p_2$')
plt.plot(p_train[:,2], 'b', label='$p_3$')
plt.plot(p_train[:,3], 'r--', label='$p_4$')
plt.plot(p_train[:,4], 'g--', label='$p_5$')
plt.plot(p_train[:,5], 'b--', label='$p_6$')

plt.autoscale(enable=True, axis='x', tight=True)
plt.ylim(0.05, 0.35)
plt.tight_layout()
plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), 
           ncol=6, frameon=False, columnspacing=1.0)

plt.grid(True, linestyle=':', alpha=0.6) 
#plt.savefig('p_plot.pdf', format='pdf', bbox_inches='tight')

plt.show()

plt.show()
y_train = np.array(jax.vmap(output_fcn,in_axes=(0,0))(x_train,Us_train))
test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
xp_test = np.array(jax.lax.scan(simulator, x0_test, Us_test)[1])
x_test = xp_test[:,:nx]
p_test = xp_test[:,nx:]
y_test = np.array(jax.vmap(output_fcn,in_axes=(0,0))(x_test,Us_test))

print('Train BFR original:', train_BFR)
print('Test BFR original:', test_BFR)

@jax.jit
def get_At(p):
    A_tot = A[0]*p[0]
    for i in range(1,nq):
        A_tot += A[i]*p[i]
    return A_tot

@jax.jit
def get_Bt(p):
    B_tot = B[0]*p[0]
    for i in range(1,nq):
        B_tot += B[i]*p[i]
    return B_tot

Ats = np.array(jax.vmap(get_At,in_axes=(0))(p_train))
Bts = np.array(jax.vmap(get_Bt,in_axes=(0))(p_train))

@jax.jit
def get_qt(x,u):
    if only_px==0:
        z = jnp.hstack((x,u))
    else:
        z = x
    p = jnp.array([0.])
    for i in range(nq - 1):
        post_linear = Win[i] @ z + bin[i]
        post_activation = activation(post_linear)
        for j in range(nH - 1):
            post_linear = Whid[i][j] @ post_activation + bhid[i][j]
            post_activation = activation(post_linear)
        post_linear = Wout[i] @ post_activation
        p = jnp.hstack((p, post_linear))
    return jnp.exp(p)

q_train = np.array(jax.vmap(get_qt,in_axes=(0,0))(x_train,Us_train))
p_nn_recon = q_train*np.hstack((1.,np.exp(bout)))
p_recon = p_nn_recon/np.sum(p_nn_recon,axis=1).reshape(-1,1)
print(q_train)

plt.figure(figsize=(4, 2)) # Optional: Set a nice aspect ratio

#plt.plot(q_train[:,1], 'r', label='$q_1$')
plt.plot(q_train[:,2], 'g', label='$q_2$')
plt.plot(q_train[:,3], 'b', label='$q_3$')
plt.plot(q_train[:,4], 'k', label='$q_4$')
plt.plot(q_train[:,5], 'y', label='$q_5$')

plt.autoscale(enable=True, axis='x', tight=True)
plt.tight_layout()
plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), 
           ncol=6, frameon=False, columnspacing=1.0)

plt.grid(True, linestyle=':', alpha=0.6) 
plt.savefig('q_plot_2.pdf', format='pdf', bbox_inches='tight')

plt.show()


q_mean = np.mean(q_train,axis=0)
dq = q_train-q_mean
q_variance = np.var(dq,axis=0)
print('q variance:', q_variance)

q_max = np.max(q_train,axis=0)
q_min = np.min(q_train,axis=0)
q_range = q_max-q_min
print('q max:', q_max)
print('q min:', q_min)
print('q range:', q_range)

p_mean = np.mean(p_train,axis=0)
dp = p_train-p_mean
p_variance = np.var(dp,axis=0)
print('p variance:', p_variance)
p_max = np.max(p_train,axis=0)
p_min = np.min(p_train,axis=0)
p_range = p_max-p_min
print('p max:', p_max)
print('p min:', p_min)
print('p range:', p_range)


Wout_norm = np.linalg.norm(Wout,axis=0)
print('Wout:', Wout_norm)

#Check indices to remove here
order_min_to_max = np.argsort(q_variance) #First will always be 0 since its fixed
indices_to_remove = order_min_to_max[1:6]
print('Indices to remove:', indices_to_remove)
np_tilde = nq-len(indices_to_remove)
remaining_indices = np.delete(np.arange(nq), indices_to_remove)
q_train_reduced = np.delete(q_train, indices_to_remove, axis=1)


#Save remaining parameters
Win_new = Win[remaining_indices[1:]-1].copy()
bin_new = bin[remaining_indices[1:]-1].copy()
Whid_new = Whid[remaining_indices[1:]-1].copy()
bhid_new = bhid[remaining_indices[1:]-1].copy()
Wout_new = Wout[remaining_indices[1:]-1].copy()
bout_new = bout[remaining_indices[1:]-1].copy()


#Get reduced matrices
opti = ca.Opti()
A_tilde = opti.variable(nx*np_tilde,nx)
B_tilde = opti.variable(nx*np_tilde,nu)
b_tilde = opti.variable(np_tilde)
opti.subject_to(b_tilde[0]==1.)
opti.subject_to(b_tilde>=0.00001)
error = 0.
for t in range(N_train):
    lhs_sum = 0.
    rhs_sum = 0.
    for i in range(np_tilde):
        lhs_sum = lhs_sum+b_tilde[i]*q_train_reduced[t,i]*np.hstack((Ats[t],Bts[t]))
        A_tilde_loc = A_tilde[i*nx:(i+1)*nx,:]
        B_tilde_loc = B_tilde[i*nx:(i+1)*nx,:]
        rhs_sum = rhs_sum+q_train_reduced[t,i]*ca.horzcat(A_tilde_loc,B_tilde_loc)
        opti.set_initial(A_tilde_loc, A[remaining_indices[i]])
        opti.set_initial(B_tilde_loc, B[remaining_indices[i]])
    difference = lhs_sum-rhs_sum
    error = error+ca.sum1(ca.sum2(difference**2))
opti.minimize(error)
opts = {'ipopt.print_level': 5, 'print_time': 0}
opti.solver('ipopt', opts)
sol = opti.solve()
A_tilde = sol.value(A_tilde)
B_tilde = sol.value(B_tilde)
b_tilde = sol.value(b_tilde)
A_new = []
B_new = []
for i in range(np_tilde):
    A_new.append(A_tilde[i*nx:(i+1)*nx,:]/b_tilde[i])
    if nu>1:
        B_new.append(B_tilde[i*nx:(i+1)*nx,:]/b_tilde[i])
    else:
        B_new.append(np.reshape(B_tilde[i*nx:(i+1)*nx],(nx,1))/b_tilde[i])
A_new = np.array(A_new)
B_new = np.array(B_new)
AB_mods = np.zeros((np_tilde,))
for i in range(np_tilde):
    AB_mods[i] = np.sum(np.abs(A_new[i]-A[remaining_indices[i]])) + np.sum(np.abs(B_new[i]-B[remaining_indices[i]]))
print('Modifications to A and B:', AB_mods)
bout_new = np.log(b_tilde)[1:]


@jax.jit
def parameter_fcn_new(x,u):
    if only_px==0:
        z = jnp.hstack((x,u))
    else:
        z = x
    p = jnp.array([0.])
    for i in range(np_tilde - 1):
        post_linear = Win_new[i] @ z + bin_new[i]
        post_activation = activation(post_linear)
        for j in range(nH - 1):
            post_linear = Whid_new[i][j] @ post_activation + bhid_new[i][j]
            post_activation = activation(post_linear)
        post_linear = Wout_new[i] @ post_activation + bout_new[i]
        p = jnp.hstack((p, post_linear))
    p = p - jnp.max(p)
    p = jnp.exp(p)
    p = p / jnp.sum(p)
    return p

@jax.jit
def state_fcn_new(x,u):
    p = parameter_fcn_new(x,u)
    A_tot = jnp.zeros((nx,nx))  
    B_tot = jnp.zeros((nx,nu))
    for i in range(np_tilde):
        A_tot += A_new[i]*p[i]
        B_tot += B_new[i]*p[i]
    return A_tot@x+B_tot@u


@jax.jit
def simulator_fcn_new(x,u):
    p = parameter_fcn_new(x,u)
    x_next = state_fcn_new(x,u)
    return x_next, jnp.hstack((x,p.reshape(-1)))

simulator_new = partial(simulator_fcn_new)
xp_train_new = np.array(jax.lax.scan(simulator_new, x0_train, Us_train)[1]) #Use same initial condition for both models
x_train_new = xp_train_new[:,:nx]
p_train_new = xp_train_new[:,nx:]
xp_test_new = np.array(jax.lax.scan(simulator_new, x0_test, Us_test)[1]) #Use same initial condition for both models
x_test_new = xp_test_new[:,:nx]
p_test_new = xp_test_new[:,nx:]

#Identify C matrix
opti = ca.Opti()
C_new = opti.variable(ny,nx)
error = 0.
for t in range(N_train):
    difference = C_new@x_train_new[t]-Ys_train[t]
    error = error+ca.dot(difference,difference)
opti.minimize(error)
opts = {'ipopt.print_level': 5, 'print_time': 0}
opti.solver('ipopt', opts)
sol = opti.solve()
C_new = np.array([sol.value(C_new)])

fig, ((ax1,ax2),(ax3,ax4)) = plt.subplots(2,2)
ax1.plot(x_train,'r')
ax1.plot(x_train_new,'k--')
ax2.plot(p_train,'r')
ax2.plot(p_train_new,'k--')

@jax.jit
def output_fcn_new(x,u):
    return C_new@x

model_LPV_new = {'A': A_new, 'B': B_new, 'L': np.zeros((np_tilde,nx,ny)), 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
train_BFR_new, x0_train_new, _ = qLPV_BFR(model_LPV_new, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
xp_train_new = np.array(jax.lax.scan(simulator_new, x0_train_new, Us_train)[1])
x_train_new = xp_train_new[:,:nx]
p_train_new = xp_train_new[:,nx:]
ax1.plot(x_train_new,'m--')
ax2.plot(p_train_new,'m--')
y_train_new = np.array(jax.vmap(output_fcn_new,in_axes=(0,0))(x_train_new,Us_train))
test_BFR_new, x0_test_new, _ = qLPV_BFR(model_LPV_new, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
xp_test_new = np.array(jax.lax.scan(simulator_new, x0_test_new, Us_test)[1])
x_test_new = xp_test[:,:nx]
p_test_new = xp_test_new[:,nx:]
y_test_new = np.array(jax.vmap(output_fcn_new,in_axes=(0,0))(x_test_new,Us_test))

print(x0_train,x0_train_new)
#y_train_new = np.array(jax.vmap(output_fcn_new,in_axes=(0,0))(x_train_new,Us_train))
#y_test_new = np.array(jax.vmap(output_fcn_new,in_axes=(0,0))(x_test_new,Us_test))


RMSE_train = np.sqrt(np.sum((Ys_train-y_train)**2))/len(Ys_train)
RMSE_test = np.sqrt(np.sum((Ys_test-y_test)**2))/len(Ys_test)
RMSE_train_new = np.sqrt(np.sum((Ys_train-y_train_new)**2))/len(Ys_train)
RMSE_test_new = np.sqrt(np.sum((Ys_test-y_test_new)**2))/len(Ys_test)

print('Remaining indices:', remaining_indices)
print('Train RMSE:', RMSE_train)
print('Test RMSE:', RMSE_test)
print('Train RMSE new:', RMSE_train_new)
print('Test RMSE new:', RMSE_test_new)
print('Train BFR:', train_BFR)
print('Test BFR:', test_BFR)
print('Train BFR new:', train_BFR_new)
print('Test BFR new:', test_BFR_new)



ax3.plot(Ys_train,'g')
ax3.plot(y_train,'r')
ax3.plot(y_train_new,'k--')
ax4.plot(Ys_test,'g')
ax4.plot(y_test,'r')
ax4.plot(y_test_new,'k--')
plt.show()
