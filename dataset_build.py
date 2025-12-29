from imports import *
from utils.generate_file_path import generate_file_path
from utils.get_multisine import get_multisine

current_directory = Path(__file__).parent

def generate_dataset(system, N_train, N_test, N_observer, scale_data, folder_name, file_name, overwrite_data):
    #Data generation
    file_path = generate_file_path(folder_name, file_name, current_directory)
    if not file_path.exists() or overwrite_data:
        print('Generating dataset...')
        nu = system.nu_plant
        eq_state = system.eq_state
        
        fig, (ax1,ax2) = plt.subplots(2,1,figsize=(10,10))
        #Training data
        system.state = eq_state
        U_sine = get_multisine(N_train, system.nu_plant, system.u_lim, dt=system.dt, f_min=0.01, f_max_percent=0.8, type='odd')
        U_rand = -system.u_lim + 2.*np.random.rand(N_train, system.nu_plant) * np.array(system.u_lim)
        U_tot = U_sine+U_rand
        U_tot = np.clip(U_tot, -system.u_lim, system.u_lim)
        Y_tot = system.simulate(U_tot)
        U_train = U_tot[:N_train,:]
        Y_train = Y_tot[:N_train,:]
        ny = Y_train.shape[1]

        #Observer data
        system.state = eq_state
        U_sine = get_multisine(N_observer, system.nu_plant, system.u_lim, dt=system.dt, f_min=0.01, f_max_percent=0.8, type='odd')
        U_rand = -system.u_lim + 2.*np.random.rand(N_observer, system.nu_plant) * np.array(system.u_lim)
        U_tot = U_sine+U_rand
        U_tot = np.clip(U_tot, -system.u_lim, system.u_lim)
        Y_tot = system.simulate(U_tot)
        Y_tot = Y_tot[:-1,:]
        U_observer = U_tot[:N_observer,:]
        Y_observer = Y_tot[:N_observer,:]

        #Testing data
        system.state = eq_state
        U_sine = get_multisine(N_test, system.nu_plant, system.u_lim, dt=system.dt, f_min=0.01, f_max_percent=0.4, type='odd')
        U_rand = -system.u_lim + 2.*np.random.rand(N_test, system.nu_plant) * np.array(system.u_lim)
        U_tot = 0.1*U_sine+U_rand
        U_tot = np.clip(U_tot, -system.u_lim, system.u_lim)
        Y_tot = system.simulate(U_tot)
        U_test = U_tot[:N_test,:]
        Y_test = Y_tot[:N_test,:]

        #Scale data
        if scale_data == True:
            _, ymean, ygain = standard_scale(Y_train)
            _, umean, ugain = standard_scale(U_train)
        else:
            ymean = np.zeros((ny))
            ygain = np.ones((ny))
            umean = np.zeros((nu))
            ugain = np.ones((nu))
        Ys_train = (Y_train-ymean)*ygain
        Us_train = (U_train-umean)*ugain
        Ys_test = (Y_test-ymean)*ygain
        Us_test = (U_test-umean)*ugain
        Us_observer = (U_observer-umean)*ugain
        Ys_observer = (Y_observer-ymean)*ygain
        print(Ys_train)
        pause
   
        ax1.plot(Ys_train,'r')
        ax1.plot(Ys_test,'g')
        ax1.plot(Ys_observer,'b')
        ax2.plot(Us_train,'r')
        ax2.plot(Us_test,'g')
        ax2.plot(Us_observer,'b')
        plt.show()
 
        
        #Build constraints as box of inputs and convex hull of outputs
        u_lim_model = (system.u_lim-umean)*ugain
        HU = np.vstack((np.eye(nu),-np.eye(nu)))
        hU = np.hstack((u_lim_model,u_lim_model))
 
        #Compute box outside
        y_max = np.max(Ys_test,axis=0)
        y_min = np.min(Ys_test,axis=0)
        HY = np.vstack((np.eye(ny), -np.eye(ny)))
        hY = 0.9*np.hstack((y_max,-y_min))
        Y_s2 = Polytope(A = HY, b = hY)

        if ny==2:  
            fig, ax = plt.subplots(1,1)
            Y_s2.plot(ax=ax)
            ax.scatter(Ys_test[:,0],Ys_test[:,1],c='g')
            ax.scatter(Ys_train[:,0],Ys_train[:,1],c='r',marker='x')
            plt.show()
            
    
        constraints = {'HU': HU, 'hU': hU, 'HY': HY, 'hY': hY}
        Y_vert = Polytope(A = HY, b = hY)

        #Build dataset
        dataset = {}
        dataset['system'] = system
        dataset['U_train'] = U_train
        dataset['Y_train'] = Y_train
        dataset['U_test'] = U_test
        dataset['Y_test'] = Y_test
        dataset['u_scaler'] = np.array([umean, ugain])
        dataset['y_scaler'] = np.array([ymean, ygain])
        dataset['Us_train'] = Us_train
        dataset['Ys_train'] = Ys_train
        dataset['Us_test'] = Us_test
        dataset['Ys_test'] = Ys_test
        dataset['Us_observer'] = Us_observer
        dataset['Ys_observer'] = Ys_observer
        dataset['constraints'] = constraints

        #Save dataset
        with open(file_path, 'wb') as f:
            pickle.dump(dataset, f)
        print('Dataset saved to ', file_path)
    else:
        with open(file_path, 'rb') as f:
            dataset = pickle.load(f)

    return dataset
    
