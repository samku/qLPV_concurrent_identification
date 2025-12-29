from imports import *
from jax.flatten_util import ravel_pytree

def bfgs_solver(f,x0,maxiter=200,print_interval=200):
        jax.config.update("jax_enable_x64", True)
        # wrap and flatten the pytree
        x_flat, unravel = ravel_pytree(x0)
        num_vars = x_flat.shape[0]

        @jax.jit
        def f_flat(x_vec):
            x_tree = unravel(x_vec)
            return f(x_tree)

        grad_f = jax.jit(jax.grad(f_flat))
        
        # PDIP solver
        x = np.array([x_flat])
        hessian_inv = 1*np.eye(num_vars)
        c1 = 0.0001
        c2 = 0.9999
        cost_history = []
        converged = False
        k = 0
        while converged == False:
            f_curr = f_flat(x[-1])
            cost_history.append(f_curr)
            grad_f_curr = grad_f(x[-1])
            p_curr = -hessian_inv@grad_f_curr

            alpha_bar = 1.
            satisfied_1 = False
            satisfied_2 = False
            found = False
            counter = 0
            while found == False:
                f_next = f_flat(x[-1]+alpha_bar*p_curr)
                grad_f_next = grad_f(x[-1]+alpha_bar*p_curr)
                satisfied_1 = f_next<=f_curr+c1*alpha_bar*np.dot(grad_f_curr,p_curr)
                satisfied_2 = np.dot(grad_f_next,p_curr)-c2*np.dot(grad_f_curr,p_curr)
                if satisfied_1 and satisfied_2>=0:
                    found = True
                    sk = alpha_bar*p_curr
                    yk = grad_f_next-grad_f_curr
                    curvature = np.dot(yk,sk)
                    delta = (1e-9)*np.dot(yk,yk)
                    #Powell trick
                    if curvature>=delta:
                        stilde_k = sk
                    else:
                        mu = (delta-np.dot(yk,sk))/np.dot(yk,yk)
                        stilde_k = sk+mu*yk
                    rhok = 1./(np.dot(yk,stilde_k))
                    hessian_inv = (np.eye(num_vars)-rhok*np.outer(stilde_k,yk))@hessian_inv@(np.eye(num_vars)-rhok*np.outer(yk,stilde_k))+rhok*np.outer(stilde_k,stilde_k)
                    hessian_inv = 0.5*(hessian_inv+hessian_inv.T)+1e-3*np.eye(num_vars)
                else:
                    alpha_bar = 0.5*alpha_bar
                    counter = counter+1
                    if counter>100:
                        converged = True
                        found = True
                        curvature = 0.
            x = np.vstack((x, x[-1]+alpha_bar*p_curr))        
            if k%print_interval==0:
                print('Iteration:', k, 'Alpha:', alpha_bar, 'f:', f_curr, 'nabla_f:', np.linalg.norm(grad_f_curr), 'Wolfe (>=0):', satisfied_2, 'Curvature:', curvature)
            k = k+1
            if k>maxiter:
                converged = True

        # reconstruct pytree
        return unravel(x[-1]), cost_history