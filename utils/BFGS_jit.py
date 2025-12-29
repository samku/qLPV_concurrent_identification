import jax
import jax.numpy as jnp
from jax import lax
from jax.flatten_util import ravel_pytree
import numpy as np

# We add print_interval to the arguments
def bfgs_solver(f, x0, maxiter=200, print_interval=20):
    jax.config.update("jax_enable_x64", True)
    
    x_flat, unravel = ravel_pytree(x0)
    num_vars = x_flat.shape[0]

    def f_flat(x_vec):
        return f(unravel(x_vec))

    grad_f = jax.grad(f_flat)

    # --- Line Search (Unchanged) ---
    def line_search(x_curr, p, f_curr, g_curr):
        c1, c2 = 0.0001, 0.9999
        init_ls = (1.0, False, 0)

        def ls_cond(val):
            _, found, count = val
            return jnp.logical_and(jnp.logical_not(found), count < 100)

        def ls_body(val):
            alpha, found, count = val
            x_next = x_curr + alpha * p
            f_next = f_flat(x_next)
            g_next = grad_f(x_next)
            
            s1 = f_next <= f_curr + c1 * alpha * jnp.dot(g_curr, p)
            s2 = jnp.dot(g_next, p) >= c2 * jnp.dot(g_curr, p)
            success = jnp.logical_and(s1, s2)
            
            new_alpha = jnp.where(success, alpha, alpha * 0.5)
            return (new_alpha, success, count + 1)

        final_alpha, _, _ = lax.while_loop(ls_cond, ls_body, init_ls)
        return final_alpha

    # --- Step Function with Printing ---
    def step_fn(state_tuple):
        k, x, f_curr, g_curr, H_inv, converged = state_tuple
        
        # ---------------------------------------------------------
        # PRINT LOGIC
        # ---------------------------------------------------------
        def print_callback():
            # REMOVE the :.6f and :.6e
            # Just use plain brackets {} or {name}
            jax.debug.print(
                "Iter: {k} | f: {f} | |grad|: {g}", 
                k=k, 
                f=f_curr, 
                g=jnp.linalg.norm(g_curr)
            )
            return None

        def no_print():
            return None

        # Execute print_callback only if k % print_interval == 0
        jax.lax.cond(k % print_interval == 0, print_callback, no_print)
        # ---------------------------------------------------------

        # Normal BFGS Logic...
        p = -H_inv @ g_curr
        alpha = line_search(x, p, f_curr, g_curr)
        
        s = alpha * p
        x_next = x + s
        f_next = f_flat(x_next)
        g_next = grad_f(x_next)
        y = g_next - g_curr
        
        # Powell Trick
        curvature = jnp.dot(y, s)
        delta = 1e-9 * jnp.dot(y, y)
        mu = (delta - curvature) / jnp.dot(y, y)
        use_powell = curvature < delta
        s_tilde = jnp.where(use_powell, s + mu * y, s)
        
        # Hessian Update
        rho = 1.0 / jnp.dot(y, s_tilde)
        I = jnp.eye(num_vars)
        term1 = I - rho * jnp.outer(s_tilde, y)
        term2 = I - rho * jnp.outer(y, s_tilde)
        H_new = term1 @ H_inv @ term2 + (rho * jnp.outer(s_tilde, s_tilde))
        H_new = 0.5 * (H_new + H_new.T)
        
        is_converged = jnp.linalg.norm(g_next) < 1e-5

        return (k + 1, x_next, f_next, g_next, H_new, is_converged)

    def cond_fn(state_tuple):
        k, _, _, _, _, converged = state_tuple
        return jnp.logical_and(k < maxiter, jnp.logical_not(converged))

    init_val = (
        0, 
        x_flat, 
        f_flat(x_flat), 
        grad_f(x_flat), 
        jnp.eye(num_vars), 
        False
    )
    
    final_state = lax.while_loop(cond_fn, step_fn, init_val)
    
    final_x = final_state[1]
    final_f = final_state[2]
    
    return unravel(final_x), final_f

# --- How to Run ---
# We treat 'print_interval' as static so JAX knows the modulo constant at compile time.
# jit_solver = jax.jit(bfgs_solver, static_argnames=['f', 'maxiter', 'print_interval'])

# # This will now print to your console while running on the GPU!
# res, cost = jit_solver(my_cost_func, x0)