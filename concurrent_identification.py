from imports import *
from utils.qLPV_BFR import qLPV_BFR

def concurrent_identification(dataset,models,id_params):
    
    system = dataset['system']
    y_scaler = dataset['y_scaler']
    u_scaler = dataset['u_scaler']

    #Extract from modelset
    model_LPV = models['model_LPV']
    RCI_dict = models['RCI_dict']
    sizes = models['sizes']
    only_px = models['only_px']
    kappa = models['kappa']
    activation_func = models['activation_func']
    N_MPC = models['N_MPC'] 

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
    Ys_train = dataset['Ys_train']
    Us_train = dataset['Us_train']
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
    constraints = dataset['constraints']    
    HY = constraints['HY']
    hY = constraints['hY']
    mY = HY.shape[0]
    Y_set = Polytope(A=HY,b=hY)
    Y_vert = Y_set.V
    vY = len(Y_vert)
    HU = constraints['HU']
    hU = constraints['hU']
    mU = HU.shape[0]

    # Optimization params
    adam_epochs = id_params['adam_epochs']
    lbfgs_epochs = id_params['lbfgs_epochs']
    iprint = id_params['iprint']
    memory = id_params['memory']
    use_man_bfgs = id_params['use_man_bfgs']
    train_x0 = id_params['train_x0']
    kappa_rci = id_params['kappa_rci']
    kappa_l2 = id_params['kappa_l2']
    regularization_QP = id_params['regularization_QP']
    kappa_constraint = id_params['kappa_constraint']

    print('Kappa RCI:', kappa_rci, 'Kappa:', kappa)
    
    #RCI model
    F = RCI_dict['F']
    E = RCI_dict['E']
    V = np.array(RCI_dict['V'])
    m = F.shape[0]
    m_bar = len(V)
    nE = E.shape[0]
    uRCI_prev = RCI_dict['uRCI']
    u_traj_prev = RCI_dict['u_traj']
    qRCI_prev = np.ones((m,))


    jax.config.update("jax_enable_x64", True)

    # Define the optimization variables
    A = jnp.array(model_LPV['A'].copy())
    B = jnp.array(model_LPV['B'].copy())
    C = jnp.array(model_LPV['C'].copy())
    L = jnp.zeros((nq, nx, ny))
    Win = jnp.array(model_LPV['Win'].copy())
    bin = jnp.array(model_LPV['bin'].copy())
    Whid = jnp.array(model_LPV['Whid'].copy())
    bhid = jnp.array(model_LPV['bhid'].copy())
    Wout = jnp.array(model_LPV['Wout'].copy())
    bout = jnp.array(model_LPV['bout'].copy())
    uRCI = jnp.array(uRCI_prev)
    qRCI = jnp.array(qRCI_prev)
    u_traj = jnp.array(u_traj_prev)

    #Simulation functions
    @jax.jit
    def parameter_fcn(x,u,Win,bin,Whid,bhid,Wout,bout):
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
    def state_fcn(x,u,params):
        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        p = parameter_fcn(x,u,Win,bin,Whid,bhid,Wout,bout)
        A_tot = A[0]*p[0]
        B_tot = B[0]*p[0]
        for i in range(1,nq):
            A_tot += A[i]*p[i]
            B_tot += B[i]*p[i]
        return A_tot@x+B_tot@u
    
    @jax.jit
    def state_fcn_obsv(x,z,params):
        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        u = z[:nu]
        y = z[nu:]
        p = parameter_fcn(x,u,Win,bin,Whid,bhid,Wout,bout)
        A_tot = A[0]*p[0]
        B_tot = B[0]*p[0]
        L_tot = L[0]*p[0]
        for i in range(1,nq):
            A_tot += A[i]*p[i]
            B_tot += B[i]*p[i]
            L_tot += L[i]*p[i]
        return A_tot@x+B_tot@u+L_tot@(y-C@x)
    
    @jax.jit
    def output_fcn(x,u,params):
        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        return C@x
    
    @jax.jit
    def SS_forward(x, u, params):
        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        y_current = output_fcn(x, u, params)
        x_next = state_fcn(x, u, params).reshape(-1)
        return x_next, jnp.hstack((x,y_current))
    
    @jax.jit
    def SS_forward_output(x, z, params):
        #This is on the observer
        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        y_current = output_fcn(x, z, params)
        x_next = state_fcn_obsv(x, z, params).reshape(-1)
        return x_next, jnp.hstack((x,y_current))

    @jax.jit
    def polytope_member(x,lhs,rhs):
        return lhs@x-rhs

    @jax.jit
    def evaluate_r(params):

        A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj = params
        #Extract disturbance set parameters
        simulator = partial(SS_forward_output, params=params)
        xy_hat_observer = jax.lax.scan(simulator, jnp.zeros((nx,)), Zs_observer)[1]
        y_hat_observer = xy_hat_observer[:,nx:]
        error = Ys_observer-y_hat_observer
        smooth = 0.01
        max_smooth = smooth*jnp.log(jnp.sum(jnp.exp(error/smooth), axis=0))
        min_smooth = -smooth*jnp.log(jnp.sum(jnp.exp(-error/smooth), axis=0))
        w_hat = (max_smooth+min_smooth)/2
        eps_w = (max_smooth-min_smooth)/2
        
        #Build d vectors
        d_vecs = jnp.zeros((0,m))
        for i in range(nq):
            d_vecs = jnp.vstack((d_vecs, F@L[i]@w_hat+kappa*jnp.abs(F@L[i])@eps_w))

        #Simulate mean qLPV system from origin
        simulator_qLPV = partial(SS_forward, params=params)
        
        #Simulation
        cost = 0.
        constraint = 0.
        for i in range(vY):
            u_piece = u_traj[i*N_MPC:(i+1)*N_MPC,:]
            x_init_state = jnp.zeros((nx,))
            x_init_state, xy_qLPV = jax.lax.scan(simulator_qLPV, x_init_state, u_piece)
            x_qLPV = xy_qLPV[:,:nx]
            y_qLPV = xy_qLPV[:,nx:]
            y_target = jnp.tile(Y_vert[i],(N_MPC,1))
            error = y_qLPV-y_target
            cost = cost+jnp.sum(error**2)
            violation = jax.vmap(polytope_member,in_axes=(0,None,None))(x_qLPV,F,qRCI).reshape(-1,)
            constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
            violation = jax.vmap(polytope_member,in_axes=(0,None,None))(u_piece,HU,hU).reshape(-1,)
            constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
        
        #RCI
        violation = polytope_member(qRCI, E, jnp.zeros((E.shape[0],)))
        constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
        violation = jax.vmap(polytope_member,in_axes=(0,None,None))(uRCI,HU,hU).reshape(-1,)
        constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
        hY_tight = hY-(HY@w_hat+kappa*jnp.abs(HY)@eps_w)
        for j in range(m_bar):
            violation = polytope_member(qRCI,HY@C@V[j],hY_tight).reshape(-1,)
            constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
            for i in range(nq):
                violation = polytope_member(jnp.hstack((qRCI,uRCI[j])),jnp.hstack((F@A[i]@V[j]-jnp.eye(m), F@B[i])),-d_vecs[i]).reshape(-1,)
                constraint = constraint+jnp.sum(jnp.maximum(violation,0.)**2)
        
        return cost, constraint, w_hat, eps_w

    params_original = [A, B, C, L, Win, bin, Whid, bhid, Wout, bout, uRCI, qRCI, u_traj]  

    fig, (ax1,ax2,ax3) = plt.subplots(1,3)
    ax2.plot(np.ones(N_MPC,)*Y_vert[0],'k--')
    ax2.plot(np.ones(N_MPC,)*Y_vert[1],'k--')
    RCI_set = Polytope(A=F,b=qRCI)
    if nx==2:
        RCI_set.plot(ax=ax1,patch_args={'alpha':0.2,'color':'r'})
    simulator_qLPV = partial(SS_forward, params=params_original)

    for i in range(vY):
        u_piece = u_traj[i*N_MPC:(i+1)*N_MPC,:]
        x_init_qLPV = jnp.zeros((nx,))
        x_init_qLPV, xy_qLPV = jax.lax.scan(simulator_qLPV, x_init_qLPV, u_piece)
        x_qLPV = xy_qLPV[:,:nx]
        y_qLPV = xy_qLPV[:,nx:]
        ax1.plot(x_qLPV[:,0],x_qLPV[:,1],'r--')
        if i==0:
            ax2.plot(y_qLPV[:,0],'ro',alpha=0.3)
        else:
            ax2.plot(y_qLPV[:,0],'r--',alpha=0.3)
        scheduling = jax.vmap(parameter_fcn,in_axes=(0,0,None,None,None,None,None,None))(x_qLPV,u_piece,Win, bin, Whid, bhid, Wout, bout)
        for j in range(nq):
            ax3.plot(scheduling[:,j],'r')
        entropy = -jnp.sum(scheduling*jnp.log(scheduling))/len(u_piece)
        print('Entropy:', entropy)
    plt.pause(0.1)

      
    model_LPV = {'A': np.array(A), 'B': np.array(B), 'L': np.array(L), 'C': np.array(C), 'Win': np.array(Win), 'bin': np.array(bin), 'Whid': np.array(Whid), 'bhid': np.array(bhid), 'Wout': np.array(Wout), 'bout': np.array(bout)}
    print('-------------------------------')
    train_BFR, _, cost_train = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init train BFR:', train_BFR, cost_train)
    observer_BFR, _, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
    print('Init observer BFR:', observer_BFR)
    test_BFR, _, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Init test BFR:', test_BFR)
    cost, constraint, w_hat, eps_w = evaluate_r(params_original)
    print('RCI cost init:', cost)
    print('Constraint cost init:', constraint)
    print('eps_w init:', eps_w)
    print('w_hat init:', w_hat)
    A_mean = np.mean(A, axis=0)
    B_mean = np.mean(B, axis=0)
    L_mean = np.mean(L, axis=0)
    deviation = 0.
    for i in range(nq):
        dA = A-A_mean
        dB = B-B_mean
        dL = L-L_mean
        deviation = deviation+np.sum(dA**2)+np.sum(dB**2)+jnp.sum(dL**2)
    print('Deviation init:', deviation)
    print('-------------------------------')

    @jax.jit
    def state_fcn_fake(x,u,params):
        return jnp.zeros((nx,))

    @jax.jit
    def output_fcn_fake(x,u,params):
        return jnp.zeros((ny,))
    
    @jax.jit
    def total_cost_fake(Yhat, Y):
        return 0.

    @jax.jit
    def custom_regularization(params,x0):       
        simulator = partial(SS_forward, params=params)
        xy_hat = jax.lax.scan(simulator, jnp.zeros((nx,)), Us_train)[1]
        x_hat = xy_hat[:,:nx]
        y_hat = xy_hat[:,nx:]
        prediction_cost = jnp.sum((Ys_train-y_hat)**2)/len(Ys_train)

        if kappa_rci>0:
            RCI_cost, constraint_cost, w_hat, eps_w = evaluate_r(params)
        else:
            RCI_cost = 0.
            constraint_cost = 0.
            w_hat = 0.
            eps_w = 0.

        l2_loss = 0.
        for i in range(len(params)):
            l2_loss = l2_loss + jnp.sum((params[i])**2)

        return prediction_cost+kappa_rci*RCI_cost+kappa_l2*l2_loss+kappa_constraint*constraint_cost

    custom_regularization(params_original,0)

    #Pass to optimizer
    model = Model(nx, ny, nu, state_fcn=state_fcn_fake, output_fcn=output_fcn_fake, Ts=1)
    model.init(params=params_original)
    model.loss(rho_th=0., train_x0 = train_x0, output_loss=total_cost_fake, custom_regularization=custom_regularization)  
    model.optimization(adam_eta=0.00001, adam_epochs=adam_epochs, lbfgs_epochs=lbfgs_epochs, memory=memory, iprint=iprint)
    model.fit(Ys_train, Us_train)
    A_new = np.array(model.params[0].copy())
    B_new = np.array(model.params[1].copy())
    C_new = np.array(model.params[2].copy())
    L_new = np.array(model.params[3].copy())
    Win_new = np.array(model.params[4].copy())
    bin_new = np.array(model.params[5].copy())
    Whid_new = np.array(model.params[6].copy())
    bhid_new = np.array(model.params[7].copy())
    Wout_new = np.array(model.params[8].copy())
    bout_new = np.array(model.params[9].copy())
    uRCI_new = np.array(model.params[10].copy())
    qRCI_new = np.array(model.params[11].copy())
    u_traj_new = np.array(model.params[12].copy())
    intermediate_parameters = [A_new, B_new, C_new, L_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new, uRCI_new, qRCI_new, u_traj_new]

    RCI_set = Polytope(A=F,b=qRCI_new)
    if nx==2:
        RCI_set.plot(ax=ax1,patch_args={'alpha':0.2,'color':'g'})
    simulator_qLPV = partial(SS_forward, params=intermediate_parameters)
    for i in range(vY):
        u_piece = u_traj_new[i*N_MPC:(i+1)*N_MPC,:]
        x_init_qLPV = jnp.zeros((nx,))
        x_init_qLPV, xy_qLPV = jax.lax.scan(simulator_qLPV, x_init_qLPV, u_piece)
        x_qLPV = xy_qLPV[:,:nx]
        y_qLPV = xy_qLPV[:,nx:]
        ax1.plot(x_qLPV[:,0],x_qLPV[:,1],'g--')
        if i==0:
            ax2.plot(y_qLPV[:,0],'go',alpha=0.3)
        else:
            ax2.plot(y_qLPV[:,0],'g--',alpha=0.3)
        scheduling = jax.vmap(parameter_fcn,in_axes=(0,0,None,None,None,None,None,None))(x_qLPV,u_piece,Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new)
        for j in range(nq):
            ax3.plot(scheduling[:,j],'g')
        entropy = -jnp.sum(scheduling*jnp.log(scheduling))/len(u_piece)
        print('Entropy:', entropy)
        
    plt.pause(0.1)

    
    model_LPV = {'A': A_new, 'B': B_new, 'L': L_new, 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
    print('-------------------------------')
    train_BFR, x0_train, cost_train = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate train BFR:', train_BFR, cost_train)
    observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
    print('Intermediate observer BFR:', observer_BFR)
    test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
    print('Intermediate test BFR:', test_BFR)
    cost, constraint, w_hat, eps_w = evaluate_r(intermediate_parameters)
    print('RCI cost intermediate:', cost)
    print('Constraint cost intermediate:', constraint)
    print('eps_w intermediate:', eps_w)
    print('w_hat intermediate:', w_hat)
    A_mean = np.mean(A_new, axis=0)
    B_mean = np.mean(B_new, axis=0)
    L_mean = np.mean(L_new, axis=0)
    deviation = 0.
    for i in range(nq):
        dA = A_new-A_mean
        dB = B_new-B_mean
        dL = L_new-L_mean
        deviation = deviation+np.sum(dA**2)+np.sum(dB**2)+np.sum(dL**2)
    print('Deviation intermediate:', deviation)
    print('-------------------------------')
    
    model_parameters = intermediate_parameters.copy()
    if use_man_bfgs:
        @jax.jit
        def cost_man_bfgs(params):
            total_cost = custom_regularization(params, 0.)
            #Assuming initial state is 0
            return total_cost

        from utils.BFGS_solver import bfgs_solver
        start_time = time.time()
        identified_params_updated, cost_history = bfgs_solver(cost_man_bfgs,model_parameters.copy(), maxiter=10000, print_interval=100)
        end_time = time.time()
        print(f"Execution time: {end_time - start_time:.4f} seconds")

        A_new = np.array(identified_params_updated[0].copy())
        B_new = np.array(identified_params_updated[1].copy())
        C_new = np.array(identified_params_updated[2].copy())
        L_new = np.array(identified_params_updated[3].copy())
        Win_new = np.array(identified_params_updated[4].copy())
        bin_new = np.array(identified_params_updated[5].copy())
        Whid_new = np.array(identified_params_updated[6].copy())
        bhid_new = np.array(identified_params_updated[7].copy())
        Wout_new = np.array(identified_params_updated[8].copy())
        bout_new = np.array(identified_params_updated[9].copy())
        uRCI_new = np.array(identified_params_updated[10].copy())
        qRCI_new = np.array(identified_params_updated[11].copy())
        u_traj_new = np.array(identified_params_updated[12].copy())
        final_parameters = [A_new, B_new, C_new, L_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new, uRCI_new, qRCI_new, u_traj_new]

        RCI_set = Polytope(A=F,b=qRCI_new)
        if nx==2:
            RCI_set.plot(ax=ax1,patch_args={'alpha':0.2,'color':'b'})
        simulator_qLPV = partial(SS_forward, params=final_parameters)
        for i in range(vY):
            u_piece = u_traj_new[i*N_MPC:(i+1)*N_MPC,:]
            x_init_qLPV = jnp.zeros((nx,))
            x_init_qLPV, xy_qLPV = jax.lax.scan(simulator_qLPV, x_init_qLPV, u_piece)
            x_qLPV = xy_qLPV[:,:nx]
            y_qLPV = xy_qLPV[:,nx:]
            ax1.plot(x_qLPV[:,0],x_qLPV[:,1],'b--')
            if i==0:
                ax2.plot(y_qLPV[:,0],'bo',alpha=0.3)
            else:
                ax2.plot(y_qLPV[:,0],'b--',alpha=0.3)
            scheduling = jax.vmap(parameter_fcn,in_axes=(0,0,None,None,None,None,None,None))(x_qLPV,u_piece,Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new)
            for j in range(nq):
                ax3.plot(scheduling[:,j],'b')
            entropy = -jnp.sum(scheduling*jnp.log(scheduling))/len(u_piece)
            print('Entropy:', entropy)
        
        model_LPV = {'A': A_new, 'B': B_new, 'L': L_new, 'C': C_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
        train_BFR, x0_train, cost_train = qLPV_BFR(model_LPV, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
        print('-------------------------------')
        print('Final train BFR:', train_BFR, cost_train)
        observer_BFR, x0_observer, _ = qLPV_BFR(model_LPV, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('Final observer BFR:', observer_BFR)
        test_BFR, x0_test, _ = qLPV_BFR(model_LPV, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
        print('Final test BFR:', test_BFR)
        cost, constraint, w_hat, eps_w = evaluate_r(final_parameters)
        print('RCI cost Final:', cost)
        print('Constraint cost Final:', constraint)
        print('eps_w Final:', eps_w)
        print('w_hat Final:', w_hat)
        A_mean = np.mean(A_new, axis=0)
        B_mean = np.mean(B_new, axis=0)
        L_mean = np.mean(L_new, axis=0)
        deviation = 0.
        for i in range(nq):
            dA = A_new-A_mean
            dB = B_new-B_mean
            dL = L_new-L_mean
            deviation = deviation+np.sum(dA**2)+np.sum(dB**2)+np.sum(dL**2)
        print('Deviation Final:', deviation)
        print('-------------------------------')
        plt.show()
    else:
        final_parameters = model_parameters


    return final_parameters, w_hat, eps_w





    



