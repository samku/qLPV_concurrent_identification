from imports import *
from utils.qLPV_BFR import qLPV_BFR
from utils.BFGS_solver import bfgs_solver

def initialization(dataset, sizes, kappa, id_params, only_px = False, activation_func = 1, only_SysID = False):
    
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

    #Extract data
    Y_train = dataset['Y_train']
    Y_test = dataset['Y_test']
    Ys_train = dataset['Ys_train']
    Us_train = dataset['Us_train']
    if only_SysID == False:
        Ys_observer = dataset['Ys_observer']
        Us_observer = dataset['Us_observer']
        Zs_observer = np.hstack((Us_observer,Ys_observer))
    Ys_test = dataset['Ys_test']
    Us_test = dataset['Us_test']
    ny = Ys_train.shape[1]
    nu = Us_train.shape[1]
    nx = sizes[0]
    nq = sizes[1]
    nth = sizes[2]
    nH = sizes[3]
    if only_SysID == False:
        constraints = dataset['constraints']    
        HY = constraints['HY']
        hY = constraints['hY']
        HU = constraints['HU']
        hU = constraints['hU']

    # Optimization params
    iprint = id_params['iprint']
    memory = id_params['memory']
    adam_epochs = id_params['adam_epochs']
    lbfgs_epochs = id_params['lbfgs_epochs']
    train_x0 = id_params['train_x0']
    use_man_bfgs = id_params['use_man_bfgs']

    kappa_p = id_params['kappa_p']
    kappa_l2 = id_params['kappa_l2']

    jax.config.update("jax_enable_x64", True)

    #Extract sizes
    print('Identifying model with nx:', nx, 'nq:', nq, 'nth:', nth, 'nH:', nH)

    # Define the optimization variables
    key = jax.random.PRNGKey(42)
    key1, key2, key3 = jax.random.split(key, num=3)
    A = 0.0001*jax.random.normal(key1, (nq,nx,nx))
    B = 0.0001*jax.random.normal(key2, (nq,nx,nu))
    C = 0.0001*jax.random.normal(key2, (ny,nx))
    if only_px==False:
        Win = 0.001*jax.random.normal(key1, (nq-1, nth, nx+nu))
    else:
        Win = 0.001*jax.random.normal(key1, (nq-1, nth, nx))
    bin = 0.001*jax.random.normal(key2, (nq-1, nth))
    Whid = 0.001*jax.random.normal(key3, (nq-1, nH-1, nth, nth))
    bhid = 0.001*jax.random.normal(key1, (nq-1, nH-1, nth))
    Wout1 = jnp.abs(0.001*jax.random.normal(key2, (nq-1, nth)))
    Wout2 = jnp.abs(0.001*jax.random.normal(key2, (nq-1, nth)))
    bout = 0.001*jax.random.normal(key3, (nq-1, ))
    x0 = 0.001*jax.random.normal(key3, (nx,))
    Wout = Wout1-Wout2
    


    model_LPV = {'A': np.array(A), 'B': np.array(B), 'L': np.zeros((nq,nx,ny)), 'C': np.array(C), 'Win': np.array(Win), 'bin': np.array(bin), 'Whid': np.array(Whid), 'bhid': np.array(bhid), 'Wout': np.array(Wout), 'bout': np.array(bout)}

    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('LTI train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('LTI observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('LTI test BFR:', test_BFR)
    

    @jax.jit
    def parameter_fcn(x,u,Win,bin,Whid,bhid,Wout1,Wout2,bout):
        Wout = Wout1-Wout2
        if only_px==False:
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
    def state_fcn(x,u,params):
        A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout = params
        p = parameter_fcn(x,u,Win,bin,Whid,bhid,Wout1,Wout2,bout)
        A_tot = jnp.zeros((nx,nx))  
        B_tot = jnp.zeros((nx,nu))
        for i in range(nq):
            A_tot += A[i]*p[i]
            B_tot += B[i]*p[i]
        return A_tot@x+B_tot@u
    
    @jax.jit
    def output_fcn(x,u,params):
        A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout = params
        return C@x

    @jax.jit
    def SS_forward_output(x, u, params):
        A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout = params
        y_current = output_fcn(x, u, params)
        x_next = state_fcn(x, u, params)
        return x_next, y_current
    
    print('nx np nH L:',nx,nq,nH,kappa_p)

    @jax.jit
    def custom_regularization(params_x0,hack): 
        params_model = params_x0[:-1]
        x0 = params_x0[-1]
        simulator = partial(SS_forward_output, params=params_model)
        Y_hat = jax.lax.scan(simulator, x0, Us_train)[1]
        error = Ys_train-Y_hat
        prediction_cost = jnp.sum(error**2)/len(Ys_train)

        A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout, x0 = params_x0

        gp_lasso = 0.
        for i in range(nq-1):
            gp_lasso = gp_lasso+jnp.linalg.norm(Wout1[i]+Wout2[i], ord=2)

        L2_cost = 0.
        for i in range(len(params)):
            L2_cost = L2_cost + jnp.sum((params[i])**2)

        return prediction_cost+kappa_p*gp_lasso+kappa_l2*L2_cost
    
    params=[A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout, x0]

    print(custom_regularization(params,0))

    lb = []
    ub = []
    non_neg_indices = {7, 8}
    for i in range(len(params)):
        if i in non_neg_indices:
            bound = np.full_like(params[i], 1e-16) 
        else:
            bound = np.full_like(params[i], -np.inf)
        lb.append(bound)
        bound = np.full_like(params[i], 1e16)
        ub.append(bound)

    @jax.jit
    def state_fcn_fake(x,u,params):
        return jnp.zeros((nx,))

    @jax.jit
    def output_fcn_fake(x,u,params):
        return jnp.zeros((ny,))

    @jax.jit
    def loss_function_fake(Y,Y_hat):
        return 0.

    model = Model(nx, ny, nu, state_fcn=state_fcn_fake, output_fcn=output_fcn_fake, Ts=1)
    model.init(params=[A, B, C, Win, bin, Whid, bhid, Wout1, Wout2, bout, x0])
    model.loss(rho_th=0., train_x0 = False, custom_regularization=custom_regularization, output_loss=loss_function_fake)  
    model.optimization(adam_eta=0.001, adam_epochs=adam_epochs, lbfgs_epochs=lbfgs_epochs, memory=memory, iprint=iprint, params_min=lb, params_max=ub)
    model.fit(Ys_train, Us_train)
    identified_params = model.params
    A_new = np.array(model.params[0])
    B_new = np.array(model.params[1])
    C_new = np.array(model.params[2])
    Win_new = np.array(model.params[3])
    bin_new = np.array(model.params[4])
    Whid_new = np.array(model.params[5])
    bhid_new = np.array(model.params[6])
    Wout1_new = np.array(model.params[7])
    Wout2_new = np.array(model.params[8])
    bout_new = np.array(model.params[9])
    x0_new = np.array(model.params[10])
    L_new = np.zeros((nq,nx,ny))

    print('CR:',custom_regularization(identified_params,0))

    gp_lasso = 0.
    for i in range(nq-1):
        gp_lasso += jnp.linalg.norm(Wout1_new[i]+Wout2_new[i], ord=2)
    print('GP Lasso:', gp_lasso)

    Wout_new = Wout1_new-Wout2_new

    intermediate_parameters = [A_new, B_new, L_new, C_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new]
    model_LPV = {'A': A_new, 'B': B_new, 'L': L_new, 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('Intermediate observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate test BFR:', train_BFR)


    print('Wout:', Wout_new)
    print('Wout1:', Wout1_new)
    print('Wout2:', Wout2_new)
    model_LPV = {'A': A_new, 'B': B_new, 'L': np.zeros((nq,nx,ny)), 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}

    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('Init observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init test BFR:', test_BFR)


    RCI_dict = {}

    return model_LPV, RCI_dict