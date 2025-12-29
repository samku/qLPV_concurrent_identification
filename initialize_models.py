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
    kappa_x = id_params['kappa_x']
    kappa_rci = id_params['kappa_rci']
    kappa_l2 = id_params['kappa_l2']
    N_MPC = id_params['N_MPC']

    jax.config.update("jax_enable_x64", True)

    #Extract sizes
    print('Identifying model with nx:', nx, 'nq:', nq, 'nth:', nth, 'nH:', nH)
    if 1:
        model = LinearModel(nx, ny, nu, feedthrough=False)
        model.loss(rho_x0=0.000, rho_th=0.000, train_x0=True)
        model.optimization(adam_eta=0.001, adam_epochs=1000, lbfgs_epochs=1000)
        model.fit(Ys_train, Us_train)
        A_LTI, B_LTI, C_LTI, D_LTI = model.ssdata()
        A_LTI = np.array(A_LTI.copy())
        B_LTI = np.array(B_LTI.copy())
        C_LTI = np.array(C_LTI.copy())


    #Hardcoded $\tilde{F}$ matrix
    #For 2D, can select number of facets of template
    #Similar to A One-step Approach to Computing a Polytopic Robust Positively Invariant Set, P.Trodden
    m = 4
    if nx == 2:
        angle = 2*np.pi/m
        F = np.array([]).reshape(0, nx)
        for i in range(m):
            row_add = [[np.cos(i*angle), np.sin((i)*angle)]]
            F = np.concatenate((F, row_add), axis=0)
    else:
        F = np.vstack((np.eye(nx), -np.eye(nx)))
    
    m = F.shape[0]
    y0 = np.ones(m,)

    if 0:
        vertices_simplex = np.vstack((np.eye(nx), -0.5*np.ones((1,nx))))
        simplex_set = Polytope(V = vertices_simplex)
        F = simplex_set.A
        y0 = simplex_set.b
        m = F.shape[0]

    X_template = Polytope(A = F, b = y0)
    Xt_vert = X_template.V
    m_bar = len(Xt_vert)
    print('Identifying RCI set with ', m, ' faces and ', m_bar, ' vertices')

    # Define the optimization variables
    key = jax.random.PRNGKey(10)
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
    Wout = jnp.abs(0.001*jax.random.normal(key2, (nq-1, nth)))
    bout = 0.001*jax.random.normal(key3, (nq-1, ))
    u_init = 0.001*jax.random.normal(key3, (m_bar,nu))

    if 0:
        for i in range(nq):
            A = A.at[i].set(jnp.array(A_LTI))
            B = B.at[i].set(jnp.array(B_LTI))
        C = jnp.array(C_LTI)

    model_LPV = {'A': np.array(A), 'B': np.array(B), 'L': np.zeros((nq,nx,ny)), 'C': np.array(C), 'Win': np.array(Win), 'bin': np.array(bin), 'Whid': np.array(Whid), 'bhid': np.array(bhid), 'Wout': np.array(Wout), 'bout': np.array(bout)}

    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('LTI train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('LTI observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('LTI test BFR:', test_BFR)
    

    @jax.jit
    def parameter_fcn(x,u,Win,bin,Whid,bhid,Wout,bout):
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
        A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init = params
        p = parameter_fcn(x,u,Win,bin,Whid,bhid,Wout,bout)
        A_tot = jnp.zeros((nx,nx))  
        B_tot = jnp.zeros((nx,nu))
        for i in range(nq):
            A_tot += A[i]*p[i]
            B_tot += B[i]*p[i]
        return A_tot@x+B_tot@u
    
    @jax.jit
    def output_fcn(x,u,params):
        A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init = params
        return C@x

    @jax.jit
    def SS_forward_output(x, u, params):
        A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init = params
        y_current = output_fcn(x, u, params)
        x_next = state_fcn(x, u, params)
        return x_next, y_current
    
    @jax.jit
    def custom_regularization_RCI(params,x0): 
        custom_R = 0.
        A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init = params
        simulator_observer = partial(SS_forward_output, params=params)
        Y_hat_observer = jax.lax.scan(simulator_observer, jnp.zeros((nx,)), Us_observer)[1]
        error_observer = Ys_observer-Y_hat_observer
        smooth = 0.01
        max_smooth = smooth*jnp.log(jnp.sum(jnp.exp(error_observer/smooth), axis=0))
        min_smooth = -smooth*jnp.log(jnp.sum(jnp.exp(-error_observer/smooth), axis=0))
        w0 = (max_smooth+min_smooth)/2
        epsw = (max_smooth-min_smooth)/2


        hY_tight = hY - (HY @ w0 + kappa*np.abs(HY) @ epsw)
        for i in range(m_bar):
            for j in range(nq):
                vector = F@(A[j]@Xt_vert[i]+B[j]@u_init[i])-y0
                custom_R = custom_R+kappa_rci*jnp.sum(jnp.maximum(vector,0)**2)
            vector = HU@u_init[i]-hU
            custom_R = custom_R+kappa_rci*jnp.sum(jnp.maximum(vector,0)**2)
            vector = HY@C@Xt_vert[i]-hY_tight
            custom_R = custom_R+kappa_rci*jnp.sum(jnp.maximum(vector,0)**2)

        L2_cost = 0.
        for i in range(len(params)):
            L2_cost = L2_cost + jnp.sum((params[i])**2)
        custom_R = custom_R+kappa_l2*L2_cost

        A_mean = jnp.mean(A, axis=0)
        B_mean = jnp.mean(B, axis=0)
        deviation = 0.
        for i in range(nq):
            dA = A-A_mean
            dB = B-B_mean
            deviation = deviation+jnp.sum(dA**2)+jnp.sum(dB**2)

        return custom_R+1.*deviation

    @jax.jit
    def custom_regularization_sysID(params,x0): 
        custom_R = 0.
        A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init = params

        if kappa_p>0.:
            gp_lasso = 0.
            for i in range(nq-1):
                gp_lasso += kappa_p*jnp.linalg.norm(Wout[i], ord=2)
            custom_R = gp_lasso

        L2_cost = 0.
        for i in range(len(params)):
            L2_cost = L2_cost + jnp.sum((params[i])**2)
        custom_R = custom_R+kappa_l2*L2_cost

        return custom_R

    if only_SysID:
        @jax.jit
        def custom_regularization(params,x0):
            return custom_regularization_sysID(params,x0)
    else:
        @jax.jit
        def custom_regularization(params,x0):
            return custom_regularization_RCI(params,x0)
    
    print('nx np nH L:',nx,nq,nH,kappa_p)
 
    #Pass to optimizer
    model = Model(nx, ny, nu, state_fcn=state_fcn, output_fcn=output_fcn, Ts=1)
    model.init(params=[A, B, C, Win, bin, Whid, bhid, Wout, bout, u_init])
    model.loss(rho_th=0., train_x0 = train_x0, custom_regularization=custom_regularization)  
    model.optimization(adam_eta=0.001, adam_epochs=adam_epochs, lbfgs_epochs=lbfgs_epochs, memory=memory, iprint=iprint)
    model.fit(Ys_train, Us_train)
    identified_params = model.params
    A_new = np.array(model.params[0].copy())
    B_new = np.array(model.params[1].copy())
    C_new = np.array(model.params[2].copy())
    Win_new = np.array(model.params[3].copy())
    bin_new = np.array(model.params[4].copy())
    Whid_new = np.array(model.params[5].copy())
    bhid_new = np.array(model.params[6].copy())
    Wout_new = np.array(model.params[7].copy())
    bout_new = np.array(model.params[8].copy())
    u_init_new = np.array(model.params[9].copy())
    L_new = np.zeros((nq,nx,ny))

    intermediate_parameters = [A_new, B_new, L_new, C_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new]
    model_LPV = {'A': A_new, 'B': B_new, 'L': L_new, 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('Intermediate observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate test BFR:', test_BFR)


    if use_man_bfgs:
        identified_params_intermediate = identified_params.copy()
        identified_params_intermediate.append(x0_train)
        @jax.jit
        def cost_man_bfgs(params):
            x0_train_update = params[-1]
            remaining_params = params[:-1]
            #Compute prediction cost
            simulator_plant = partial(SS_forward_output, params=remaining_params)
            Y_hat_plant = jax.lax.scan(simulator_plant, x0_train_update, Us_train)[1]
            prediction_cost = jnp.sum((Ys_train-Y_hat_plant)**2)/len(Ys_train)

            #From before
            regularization_cost = custom_regularization(remaining_params, 0.)

            return prediction_cost+regularization_cost

        identified_params_updated, cost_history = bfgs_solver(cost_man_bfgs, identified_params_intermediate.copy(), maxiter=4000, print_interval=100)
        A_new = np.array(identified_params_updated[0])
        B_new = np.array(identified_params_updated[1])
        C_new = np.array(identified_params_updated[2])
        Win_new = np.array(identified_params_updated[3])
        bin_new = np.array(identified_params_updated[4])
        Whid_new = np.array(identified_params_updated[5])
        bhid_new = np.array(identified_params_updated[6])
        Wout_new = np.array(identified_params_updated[7])
        bout_new = np.array(identified_params_updated[8])
        u_init_new = np.array(identified_params_updated[9])
        x0_train_new = np.array(identified_params_updated[10])

    #print('Wout:', Wout_new)
    model_LPV = {'A': A_new, 'B': B_new, 'L': np.zeros((nq,nx,ny)), 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}

    train_BFR, x0_train, _ = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init train BFR:', train_BFR)
    if only_SysID == False:
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('Init observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init test BFR:', test_BFR)


    if only_SysID == False:
        
        #Extract disturbance set
        params_sys = [A_new, B_new, C_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new, u_init_new]
        simulator = partial(SS_forward_output, params=params_sys)
        Y_hat_observer = jax.lax.scan(simulator, jnp.zeros((nx,)), Us_observer)[1]
        error_observer = Ys_observer-Y_hat_observer
        max_error_observer = np.max(error_observer,axis=0)
        min_error_observer = np.min(error_observer,axis=0)
        w0 = 0.5*(max_error_observer+min_error_observer)
        epsw = 0.5*(max_error_observer-min_error_observer)


        #Build RCI set
        hY_tight = hY - (HY @ w0 + kappa*np.abs(HY) @ epsw)
        Y_set = Polytope(A = HY, b = hY)
        Y_vert = Y_set.V
        mY = len(Y_vert)
        print('Original hY:', hY)
        print('Tightened hY:', hY_tight)


        #Compute rotation matrix
        A_mean = np.mean(A_new, axis=0)
        B_mean = np.mean(B_new, axis=0)
    
        opti = ca.Opti()
        WM_init = opti.variable(nx,nx)
        WMinv_init = ca.inv(WM_init)
        opti.set_initial(WM_init, np.eye(nx))
        uRCI_init = opti.variable(m_bar,nu)

        for k in range(m_bar):
            for i in range(nq):
                vector = F @ (WMinv_init @ (A_new[i] @ WM_init @ Xt_vert[k] + B_new[i] @ uRCI_init[k]))-y0
                opti.subject_to(vector <= 0)
            vector = HY @ C_new @ WM_init @ Xt_vert[k] - hY_tight
            opti.subject_to(vector <= 0)
            vector = HU @ uRCI_init[k] - hU
            opti.subject_to(vector <= 0)

        #Size
        #Two indiv trajectories
        cost = 0.
        x_traj = opti.variable(mY*(N_MPC+1), nx)
        u_traj = opti.variable(mY*N_MPC, nu)
        for i in range(mY):
            x_traj_loc = x_traj[(N_MPC+1)*i:(N_MPC+1)*(i+1),:].T
            u_traj_loc = u_traj[N_MPC*i:N_MPC*(i+1),:].T
            opti.subject_to(x_traj_loc[:,0]==np.zeros((nx)))
            for t in range(N_MPC):
                opti.subject_to(x_traj_loc[:,t+1]==A_mean@x_traj_loc[:,t]+B_mean@u_traj_loc[:,t])
                opti.subject_to(F@WMinv_init@x_traj_loc[:,t]<=y0)
                opti.subject_to(HU@u_traj_loc[:,t]<=hU)
                vector = C_new@x_traj_loc[:,t]-Y_vert[i]
                cost = cost+ca.dot(vector,vector)
            opti.subject_to(F@WMinv_init@x_traj_loc[:,N_MPC]<=y0)
            vector = C_new@x_traj_loc[:,N_MPC]-Y_vert[i]
            cost = cost+ca.dot(vector,vector)

        opti.minimize(cost)
        opti.solver('ipopt')
        sol = opti.solve()
        WM = sol.value(WM_init)
        WMinv = sol.value(WMinv_init)
        uRCI = sol.value(uRCI_init)
        x_traj = sol.value(x_traj)
        u_traj = sol.value(u_traj)
        if nu==1:
            uRCI = np.reshape(uRCI, (m_bar,1))
            u_traj = np.reshape(u_traj, (mY*N_MPC, nu))
        cost = sol.value(cost)
        print('Rotation matrix:', WM)
        
        #Construct vertex maps and configuration constraints
        F = F @ WMinv
        #Vertex maps
        V = [] 
        all_combinations = list(combinations(range(m), nx))
        for i in range(m_bar): #Keep index of input and state the same
            for j in range(len(all_combinations)):
                id_loc = np.array(all_combinations[j])
                V_test = F[id_loc]
                h_test = y0[id_loc]
                if np.linalg.norm(V_test @ WM @ Xt_vert[i] - h_test , np.inf)<=1e-5:
                    ones_mat = np.zeros((nx,m))
                    for k in range(nx):
                        ones_mat[k, id_loc[k]] = 1
                    V.append(np.linalg.inv(V_test) @ ones_mat)

        E = np.array([]).reshape(0, m) #Configuration constraints
        for k in range(m_bar):
            local_mat = F @ V[k] - np.eye(m)
            for j in range(m):
                E = np.concatenate((E, [local_mat[j]]), axis = 0)
        cc_cone = Polytope(A = E, b = np.zeros((E.shape[0],)))
        E_reduced = cc_cone.A
        E = E_reduced.copy()

        if nx==2:
            fig, ax = plt.subplots(1,1)
            Polytope(A=F, b=y0).plot(ax=ax)
            ax.plot(x_traj[:,0],x_traj[:,1],'ko')
            plt.show()

        RCI_dict = {}
        RCI_dict['F'] = F   
        RCI_dict['V'] = V
        RCI_dict['E'] = E
        RCI_dict['yRCI'] = y0
        RCI_dict['uRCI'] = uRCI
        RCI_dict['u_traj'] = u_traj
        RCI_dict['cost'] = sol.value(cost)
        RCI_dict['W'] = np.vstack((w0, epsw))
    else:
        RCI_dict = {}

    return model_LPV, RCI_dict