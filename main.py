from imports import *
current_directory = Path(__file__).parent
from utils.generate_file_path import generate_file_path
from dataset_build import generate_dataset
from initialize_models import initialization
from concurrent_identification import concurrent_identification
#from p_group_lasso import initialization

#Generate/Load dataset
from plant_models.trigonometric import trigonometric
from plant_models.ethylene_reactor import ethylene_reactor
from plant_models.twoD_oscillator import twoD_oscillator
from plant_models.oneD_oscillator import oneD_oscillator
from plant_models.uncontrollable_modes import uncontrollable_modes
system = oneD_oscillator(initial_state=np.zeros(4))

np.random.seed(42)
folder_name = 'oneD_oscillator'
file_name = 'dataset'
overwrite_data = True

N_train = 100
N_test = 100
N_observer = 100
scale_data = False
dataset = generate_dataset(system, N_train, N_test, N_observer, scale_data, folder_name, file_name, overwrite_data) 

#Initialization
file_name = 'SysID_model'
only_SysID = True
overwrite_data = True
file_path = generate_file_path(folder_name, file_name, current_directory)
if not file_path.exists() or overwrite_data:
    use_init_LTI = False
    nx = 2 #State dimension
    nq = 1 #Number of parameters
    nth = 1 #Number of neurons in each layer
    nH = 1 #Number of activation layers
    sizes = (nx, nq, nth, nH)

    activation_func = 1 #Swish, relu, elu, sigmoid, tanh(x/0.01)
    only_px = True #0 if p(x,u), 1 if p(x) for scheduling function
    kappa = 1.1 #Disturbance set inflation factor
    
    id_params = {'adam_epochs': 1000, 'lbfgs_epochs': 5000, 'iprint': 100, 'memory': 100, 'use_man_bfgs': True,
                'train_x0': True, 'N_MPC': 50, 'kappa_p': 0., 'kappa_x': 0., 'kappa_rci': 10., 'kappa_l2': 0.000}

    model_LPV, RCI_dict = initialization(dataset, sizes, kappa, id_params, only_px = only_px, activation_func = activation_func, only_SysID = only_SysID)

    models = {}
    models['model_LPV'] = model_LPV
    models['RCI_dict'] = RCI_dict
    models['sizes'] = sizes
    models['only_px'] = only_px
    models['activation_func'] = activation_func
    models['kappa'] = kappa
    models['N_MPC'] = id_params['N_MPC']

    #Save dataset
    with open(file_path, 'wb') as f:
        pickle.dump(models, f)
    print('Initial models saved to ', file_path)
else:
    with open(file_path, 'rb') as f:
        models = pickle.load(f)
        LPV_model = models['model_LPV']
        print(LPV_model['Wout'])
        Ys_train = dataset['Ys_train']
        Us_train = dataset['Us_train']
        Ys_test = dataset['Ys_test']
        Us_test = dataset['Us_test']
        Ys_observer = dataset['Ys_observer']
        Us_observer = dataset['Us_observer']
        only_px = models['only_px']
        activation_func = models['activation_func']
        sizes = models['sizes']
        print('nx, nq, nth, nH:', sizes)
        from utils.qLPV_BFR import qLPV_BFR
        BFR_train, x0_train, _ = qLPV_BFR(LPV_model, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
        BFR_test, x0_test, _ = qLPV_BFR(LPV_model, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
        BFR_observer, x0_observer, _ = qLPV_BFR(LPV_model, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
        print('BFR train:', BFR_train)
        print('BFR test:', BFR_test)
        print('BFR observer:', BFR_observer)


#Concurrent identification
if not only_SysID:
    file_name = 'concurrent_SysID'
    overwrite_data = True
    file_path = generate_file_path(folder_name, file_name, current_directory)
    if (not file_path.exists() or overwrite_data):
        models['N_MPC'] = 50
        id_params = {'adam_epochs': 5000, 'lbfgs_epochs': 0, 'iprint': 100, 'memory': 50, 'use_man_bfgs': True, 'train_x0': False, 
                'kappa_rci': 0.0001, 'kappa_l2': 0.000001, 'regularization_QP': 0.000, 'kappa_constraint': 1000.}
        final_parameters, w_hat, eps_w = concurrent_identification(dataset,models,id_params)

        models['model_LPV_concur'] = final_parameters
        models['w_hat'] = w_hat
        models['eps_w'] = eps_w

        #Save dataset
        with open(file_path, 'wb') as f:
            pickle.dump(models, f)
        print('Concurrent identification saved to ', file_path)
    else:
        with open(file_path, 'rb') as f:
            models = pickle.load(f)
            [A_new, B_new, C_new, L_new, Win_new, bin_new, Whid_new, bhid_new, Wout_new, bout_new, uRCI_new, qRCI_new, u_traj_new] = models['model_LPV_concur']
            LPV_model = {'A': A_new, 'B': B_new, 'C': C_new, 'L': L_new, 'Win': Win_new, 'bin': bin_new, 'Whid': Whid_new, 'bhid': bhid_new, 'Wout': Wout_new, 'bout': bout_new}
            Ys_train = dataset['Ys_train']
            Us_train = dataset['Us_train']
            Ys_test = dataset['Ys_test']
            Us_test = dataset['Us_test']
            Ys_observer = dataset['Ys_observer']
            Us_observer = dataset['Us_observer']
            only_px = models['only_px']
            activation_func = models['activation_func']
            sizes = models['sizes']
            print('nx, nq, nth, nH:', sizes)
            from utils.qLPV_BFR import qLPV_BFR
            BFR_train, x0_train, _ = qLPV_BFR(LPV_model, Us_train, Ys_train, only_px = only_px, observer = False, activation_func = activation_func)
            BFR_test, x0_test, _ = qLPV_BFR(LPV_model, Us_test, Ys_test, only_px = only_px, observer = False, activation_func = activation_func)
            BFR_observer, x0_observer, _ = qLPV_BFR(LPV_model, Us_observer, Ys_observer, only_px = only_px, observer = True, activation_func = activation_func)
            print('BFR train:', BFR_train)
            print('BFR test:', BFR_test)
            print('BFR observer:', BFR_observer)

